"""Read why an ordinary execution drive is still in use (#3790, #4443).

Preview and maintenance selection memoize compact facts, never the answers, per
pass; a process hold named by the pass's one read of every owner's launches is
asked of the family alone before it keeps a drive.
The mover makes a fresh proof after publication; under Q it compares addressed
witnesses, not history or the process table, the rows last, under a barrier.
A witness of the family itself that moved holds the drive. The installation's
process ledger, ownership set and pending copies are moved by every launch and
exit anywhere, so when only they moved they are read once more: saying of this
family what its proof read, they moved for others, and a launch elsewhere keeps
no drive. When they say more of it, or cannot say, the mover leaves Q and proves
the family again, a bounded number of times (``Overtaken``). What an execution
address of the family holds is read again only once a stamp there moved,
whichever of the family's drives a pass moves. A launch of the
family that a move's read names and the pass's read did not was first seen
after the pass's read, so it may have written since the files were saved (a
read cannot tell when): it holds the drive for the next pass, which publishes
again. So does any read taken before this process's one import of inherited
records ended: until then the ownership set does not name what an older
release left running.
"""
from __future__ import annotations

from collections import defaultdict
import contextlib
import json
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from ouroboros.store import StoreBusy, StoreError, open_store
from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result, resolve_task_lineage, validate_task_id
from ouroboros.task_store import (process_scope_outcomes, signatures, tree_facts, underived_tree_rows,
                                 underived_tree_unchanged)

RELATED_ACTIVE = "related_work_active"
RELATED_UNKNOWN = "related_work_unreadable"
CONTINUE_PENDING = "continuation_pending"
PROCESS_LIVE = "owner_processes_live"
PROCESS_PENDING = "task_process_exit_unconfirmed"
PROCESS_UNKNOWN = "task_process_custody_unreadable"
# A start request of the work is still open without an answer and could still have written here
# (#6952): named as its own hold, not as generic related work — nothing of the work runs. Past its
# bounded settle the start names no hold (#6952), and the finished work's folders leave.
OPEN_START_UNANSWERED = "open_start_unanswered"
HOLDS = frozenset({RELATED_ACTIVE, OPEN_START_UNANSWERED, RELATED_UNKNOWN, CONTINUE_PENDING, PROCESS_LIVE, PROCESS_PENDING, PROCESS_UNKNOWN})
# Not a hold class: under a move's proof only installation-wide process carriers moved, and what they name now does
# not clear the family (``DriveUse.sources_changed``), so it is proven again. Beside PROCESS_PENDING it is the
# ``detail`` of a move that no bounded renewal carried past them.
SHARED_MOVED = "shared_process_carriers_moved"
LAUNCH_READS = 3  # reads of the custody union one move proof takes for one that no carrier moved under
MOVE_PROOFS = 3  # proofs one move takes while other work overtakes them (``Overtaken``)
_NO_LAUNCH: frozenset = frozenset()

_LINEAGE = ("root_task_id", "parent_task_id", "delegation_role", "original_task_id", "timeout_retry_from")


def _lineage(task, row):
    return resolve_task_lineage(task, metadata=row.get("metadata"), **{key: row.get(key) for key in _LINEAGE})


def _unlinked_helper(task, lineage):
    """Old role-only rows name no outside work; the role is not a missing ancestor."""
    return (lineage["delegation_role"] == "subagent" and lineage["root_task_id"] == task
            and not any(lineage[key] for key in ("parent_task_id", "original_task_id", "timeout_retry_from")))


def _ended_at(row):
    from ouroboros.retention import task_result_timestamp
    from ouroboros.terminal_time import terminal_time_fact

    occurred = terminal_time_fact(row)["occurred_at"]
    return task_result_timestamp({"ts": occurred} if occurred else row, 0.0)


@dataclass
class _TaskUse:
    row: dict  # signed lineage, bindings and ownership controls, never the answer
    stamp: tuple
    terminal: bool
    post_work: bool
    artifacts_open: bool
    ended: float
    denied: set
    scope_pending: bool
    drives: tuple[Path, ...]


def _load(root, task):
    from ouroboros.headless_status import ARTIFACT_TERMINAL_STATUSES
    from ouroboros.obligations import review_collection_pending
    from ouroboros.owner_mailbox import settled_mailbox_cleanup_allowed
    from ouroboros.plan_record import reply_pending
    from ouroboros.process_scope import task_scope_terminal_evidence
    from ouroboros.task_custody import child_drive_candidates
    from supervisor.task_ownership import settlement_control_fields

    row, stamp = load_task_result(root, task, strict=True, signed=True)
    if row is None:
        return None
    fields = {key: row[key] for key in (*_LINEAGE, "status", "continued_by", "continuation_admission",
                                        "superseded_by", "retry_task_id", "supersedes_task_id") if key in row}
    fields.update(settlement_control_fields(row))
    meta = row.get("metadata")
    if isinstance(meta, dict):
        # Legacy admission keeps the exact binding under metadata; unrelated task input is large.
        fields["metadata"] = {key: meta[key] for key in _LINEAGE if key in meta}
        if isinstance(hint := meta.get("continuation"), dict):
            fields["metadata"]["continuation"] = {key: hint[key] for key in ("admission", "predecessor_task_id") if key in hint}
    terminal = task_scope_terminal_evidence(row)
    # Status is judged separately: a proven superseded attempt may still owe real post-work.
    mailbox_fields = {key: row.get(key) for key in ("root_phase_checkpoint", "child_ref_promotion")}
    post_work = (not settled_mailbox_cleanup_allowed({**mailbox_fields, "status": "completed"})
                 or review_collection_pending(row) or reply_pending(row.get("plan_record")))
    artifact = row.get("artifact_status")
    scope = row.get("process_scope")
    return _TaskUse(fields, stamp, terminal, post_work, bool(artifact and artifact not in ARTIFACT_TERMINAL_STATUSES),
                    _ended_at(row) if terminal else 0.0, denied_members(scope), _scope_pending(scope),
                    tuple(child_drive_candidates(row)))


def _scope_stamp(source):
    """A filesystem path, or an importer's (drive, task id) before the store exists."""
    try:
        if isinstance(source, tuple):
            from ouroboros.store_import import legacy_result_lstat

            info = legacy_result_lstat(*source)
        else:
            info = source.lstat()
            if source.name == "current.sqlite-wal" and info.st_size == 0 and stat.S_ISREG(info.st_mode):
                return None  # an empty WAL can appear or vanish when our own connection closes
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_dev, info.st_mode, info.st_mtime_ns, info.st_ctime_ns, info.st_size


def _scope_hold(root, task, stamps):
    from ouroboros.process_scope import TASK_SCOPE_PREFIX, is_scope_name, task_scope_path

    path = task_scope_path(root, task)
    stamp = _scope_stamp(path)
    if stamps.setdefault(path, stamp) != stamp:
        return PROCESS_PENDING  # another read in this same proof must not overwrite the first witness
    if stamp is None:
        return ""
    if not stat.S_ISREG(stamp[2]):
        return PROCESS_UNKNOWN
    try:
        scope = json.loads(path.read_bytes())
    except FileNotFoundError:
        return PROCESS_PENDING  # the existing reap may have retired it while we read
    marker = scope.get("marker") if isinstance(scope, dict) else None
    if (not isinstance(marker, str) or not marker.startswith(TASK_SCOPE_PREFIX) or not is_scope_name(marker)
            or scope.get("task_id") != task):
        return PROCESS_UNKNOWN
    # A crash after the scope sweep's tombstone may leave the file. The outcome
    # was recorded before this transition; denied births still need their own read.
    state = (scope.get("cleanup") or {}).get("state")
    if state == "done":
        return ""
    return PROCESS_LIVE if state == "kept" else PROCESS_PENDING


def denied_members(outcome):
    """The ``(pid, birth)`` of each process whose signal the system denied: final for its task's scope, no proof of its end."""
    from ouroboros.process_scope import UNVERIFIED_DENIED

    if not outcome or outcome.get("marker_role") != "task":
        return set()
    return {(int(fact["pid"]), fact["birth"]) for fact in outcome.get("unverified") or ()
            if fact.get("reason") == UNVERIFIED_DENIED}


def _scope_pending(outcome):
    from ouroboros.process_scope import COVERAGE_UNSUPPORTED

    return bool(outcome and outcome.get("marker_role") == "task" and outcome.get("settled") is not True
                and outcome.get("coverage") != COVERAGE_UNSUPPORTED)


def denied_hold(members):
    """What such processes hold, read now: "" once each is gone or its pid is another's. Without any, nothing is read."""
    from ouroboros.process_census import IDENTITY_ABSENT, IDENTITY_ALIVE, IDENTITY_ZOMBIE, canonical_birth, read_identities

    if not members:
        return ""
    identities = read_identities(pid for pid, _birth in members)
    pending = False
    for pid, birth in members:
        fact = identities.get(pid)
        if fact is not None and fact.state in (IDENTITY_ABSENT, IDENTITY_ZOMBIE):
            continue
        if fact is None or fact.state != IDENTITY_ALIVE or not fact.birth or not birth:
            pending = True
        elif canonical_birth(fact.birth) == canonical_birth(birth):
            return PROCESS_LIVE  # final signal outcome is not physical end
    return PROCESS_PENDING if pending else ""


def execution_scope_witness(drive, occupants):
    """Proof of the same logical scope outcomes across this mover's own WAL checkpoint."""
    from ouroboros.store import store_path

    def identity():
        stamp = _scope_stamp(store_path(drive))
        if stamp is not None and not stat.S_ISREG(stamp[2]):
            raise ValueError("invalid execution store")
        return stamp[:2] if stamp is not None else None

    original = identity()
    revision, rows = process_scope_outcomes(drive, occupants)
    denied = frozenset(pair for row in rows for pair in denied_members(row))
    return (original, revision, denied, any(map(_scope_pending, rows))) if identity() == original else None


def _execution_store_paths(drive):
    from ouroboros.store import store_path

    path = store_path(drive)
    return path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-journal")


def _annotation(row):
    return (row.get("metadata") or {}).get("continuation") or {}


def _receipt(row):
    return row.get("continuation_admission") or _annotation(row).get("admission")


def _claim(row, task):
    from ouroboros.owner_continue import continued_by_binding

    binding = continued_by_binding(row)
    if (not binding or binding.get("predecessor_task_id", task) != task
            or binding.get("action_nonce") != row["continued_by"].get("action_nonce")
            or row["continued_by"].get("state") not in {"bound", "admitted"}):
        raise ValueError("unverified Continue claim")
    return binding


def _admitted(task, row, successor, next_row):
    """Use the admission owner for receipts; old admitted claims need the matching hint back."""
    from supervisor.continuation_admission import _durable_admission

    if _claim(row, task)["successor_task_id"] != successor or not _lineage(successor, next_row)["is_root_task"]:
        raise ValueError("unverified Continue successor")
    if receipt := _receipt(next_row):
        return _durable_admission(row, {"continuation_admission": receipt}, task) is not None
    return row["continued_by"]["state"] == "admitted" and _annotation(next_row).get("predecessor_task_id") == task


@dataclass
class Use:
    reason: str = ""
    ended: float = 0.0
    related: bool = False
    trees: set[str] = field(default_factory=set)
    stamps: dict = field(default_factory=dict)
    scopes: dict = field(default_factory=dict)
    shared: set = field(default_factory=set)  # of ``scopes``: the installation-wide carriers any task's launch moves
    execution_store: tuple | None = None


class _LaunchUse(NamedTuple):
    holds: dict
    stamps: dict
    common: set
    inputs: dict
    ledgers: dict
    evaluated: set
    named: dict  # {owner: {(id, birth): the launch rows and ownership records that name it in this read, whole}}
    importing: bool  # taken while this process's import of inherited records ran: the set did not name them yet


class DriveUse:
    def __init__(self, root, live, *, before_publish=False, moving=False, stop=None):
        from supervisor import queue

        self.root, self.live = Path(root).resolve(strict=False), live
        self.before_publish, self.moving = before_publish, moving
        self.stop = stop
        self.families: dict[str, Use] = {}
        self.rows: dict[str, _TaskUse | None] = {}
        self._facts: dict[str, _TaskUse] = {}  # compact memo, never the result bodies
        self._alive = {}
        # A pass in a process of its own asks the one that serves the queue (``drive_pass.QueueServer`` is its probe).
        self.server = live if hasattr(live, "family") else None
        self.queue = self.server or (queue if queue.owns_live_queue(root) else None)
        self._outside = {}  # stamps of the rows beyond a family that the server's probe read for it
        self._queue_cache = None
        self._launches = {}
        self._known = None  # a move's probe: the pass's read, whichever of its caches a family's own read replaces
        self._drive_ledgers = {}
        self._scope_reads = {}
        self._quiet = [None, {}]  # moves: the family last proven, and {address: (its owners, stamps)} where nothing held
        self._named = {}  # a move's probe: {task: what the custody union its proof rests on names it with}
        self._first = {}  # {drive: the first proof of its move}: a later one never forgets what it has seen
        self._underived = None
        self._underived_read = False
        self._ownership = None

    def for_move(self):
        # Re-select membership and liveness after publication. Compact row
        # facts can cross this boundary only on matching store signatures.
        from supervisor.queue_transitions import task_settlement_liveness
        from supervisor.task_ownership import TaskOwnershipRead

        probe = DriveUse(self.root, self.live, moving=True, stop=self.stop)
        probe._facts, probe._launches, probe._drive_ledgers = self._facts, self._launches, self._drive_ledgers
        probe._known = self._launches.get("read")
        probe._scope_reads, probe._underived = self._scope_reads, self._underived
        probe._quiet, probe._first = self._quiet, self._first
        if probe.queue is not None and self.live is task_settlement_liveness:
            probe._ownership = TaskOwnershipRead(self.root, signed_result=probe._ownership_row)
        return probe

    def _ownership_row(self, task):
        fact = self._row(task)
        return (fact.row, fact.stamp) if fact is not None else (None, None)

    def liveness(self, task, family=()):
        if task not in self._alive:
            if self.server is not None:  # one question for all of them, with the signed rows read here
                rows = {name: self._ownership_row(name) for name in {task, *family} if name not in self._alive}
                alive, outside = self.server.family(rows)
                self._alive.update(alive)
                self._outside = {**outside, **self._outside}  # the first reading stands: another since then moved the row
            else:
                self._alive[task] = (self.live(task, ownership=self._ownership) if self._ownership is not None
                                     else self.live(task))
        return self._alive[task]

    def _importing(self):
        from ouroboros.owned_shutdown import inherited_import_running

        return inherited_import_running() if self.server is None else self.server.importing

    def _checkpoint(self):
        if self.stop is not None and self.stop():
            raise _Hold("generation_closed")

    def _reuse_rows(self, tasks):
        if not self.moving:
            return
        cached = (set(tasks) & self._facts.keys()) - self.rows.keys()
        for task, stamp in signatures(self.root, cached).items():
            fact = self._facts[task]
            if fact.stamp == stamp:
                self.rows[task] = fact

    def _row(self, task):
        task = validate_task_id(task)
        if task not in self.rows:
            self._reuse_rows((task,))
            if task not in self.rows:
                self.rows[task] = fact = _load(self.root, task)
                if fact is not None:
                    self._facts[task] = fact
        return self.rows[task]

    def _queued(self, use, *, fresh=False):
        if self.queue is None:
            return False  # the explicit caller's probe supplies liveness
        if self.server is not None:
            return self.server.queued(use.trees, use.stamps, fresh)
        from supervisor import task_reaper, workers
        from supervisor.queue_publication import queue_revision
        from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight

        q = self.queue
        with q._queue_lock:
            stamp = queue_revision(), len(q.PENDING), len(q.RUNNING)
            if fresh or self._queue_cache is None or self._queue_cache[0] != stamp:
                rows = [*q.PENDING, *(meta.get("task") for meta in q.RUNNING.values())]
                names = {key for row in rows if isinstance(row, dict) for key in (
                    row.get("id"), row.get("parent_task_id"), row.get("root_task_id")) if key}
                self._queue_cache = stamp, names
            names = self._queue_cache[1]
            if (use.trees & names or not use.stamps.keys().isdisjoint(names)
                    or any(w.busy_task_id in use.stamps for w in workers.WORKERS.values())
                    or any(workers.direct_chat_turn(task) is not None or fresh and post_task_synthesis_in_flight(self.root, task)
                           for task in use.stamps)):
                return True
            with q._reap_queue.mutex:
                return any(isinstance(job, dict) and job.get("task_id") in use.stamps
                           for job in (*q._reap_queue.queue, *task_reaper._deferred_reap_jobs))

    def _tree(self, logical):
        """Select indexed descendants and prove each physical retry edge, not a shared root name."""
        from ouroboros.delegate_shared import confirmed_retry_successor

        if not self._underived_read:
            self._checkpoint()
            self._underived = underived_tree_rows(self.root, self._underived)
            self._underived_read = True
        selected = tree_facts(self.root, logical, descendants=True, underived=self._underived)
        if selected.unresolved:
            # An addressed bad row can carry this tree's indexed root without
            # proving a link. The mover's signature selection sees it too.
            raise _Hold(RELATED_UNKNOWN)
        self._reuse_rows({logical, *selected.members})

        def load(task):
            return found.row if (found := self._row(task)) is not None else None

        seen, task = {}, logical
        while task not in seen:
            row = load(task)
            if not row:
                raise ValueError("missing retry root")
            lineage = _lineage(task, row)
            if not (lineage["is_root_task"] or task == logical and _unlinked_helper(task, lineage)
                    and not any(row.get(key) for key in ("superseded_by", "retry_task_id", "supersedes_task_id"))):
                raise ValueError("missing or unverified retry root")
            seen[task] = None
            if not row.get("superseded_by") and row.get("retry_task_id") in (None, "", task):
                return selected.members, list(seen)
            if (row["status"] not in _TRULY_TERMINAL_STATUSES | {"interrupted"}
                    or not (task := confirmed_retry_successor(task, row, load))):
                raise ValueError("unverified retry edge")
        raise ValueError("cyclic retry edge")

    def _neighbors(self, task, row, tree):
        """Continue both ways, never grouping a task on a metadata-only assertion."""
        if row.get("continued_by"):
            successor = _claim(row, task)["successor_task_id"]
            fact = self._row(successor)
            if fact is None or not _admitted(task, row, successor, fact.row):
                raise _Hold(CONTINUE_PENDING)
            next_tree = _lineage(successor, fact.row)["root_task_id"]
            if next_tree != successor or next_tree == tree:
                raise ValueError("invalid Continue successor root")
            yield next_tree
        receipt = _receipt(row)
        predecessor = ((receipt.get("binding") or {}).get("predecessor_task_id") if receipt
                       else _annotation(row).get("predecessor_task_id"))
        if not predecessor:
            if receipt:
                raise ValueError("missing Continue predecessor")
            return
        prior = self._row(predecessor)
        if not receipt and (prior is None or (prior.row.get("continued_by") or {}).get("successor_task_id") != task):
            return  # a bare hint cannot create an edge
        if prior is None or not _lineage(predecessor, prior.row)["is_root_task"]:
            raise ValueError("unverified Continue predecessor")
        if not _admitted(predecessor, prior.row, task, row):
            raise _Hold(CONTINUE_PENDING)
        yield _lineage(predecessor, prior.row)["root_task_id"]

    def _retired_child(self, task, members, retired):
        """Retire work, not the physical rows: every retry must link back in this tree."""
        seen = set()
        while task not in seen:
            fact = self._row(task)
            if fact is not None and (fact.terminal or task in retired):
                retired.update(seen)
                return True
            if fact is None or fact.row["status"] != "interrupted":
                return False
            row = fact.row
            successor = row.get("superseded_by")
            if not successor or row.get("retry_task_id") != successor or successor not in members:
                return False
            following = self._row(successor)
            if following is None or any(following.row.get(key) != task for key in (
                    "supersedes_task_id", "original_task_id", "timeout_retry_from")):
                return False
            source, target = _lineage(task, row), _lineage(successor, following.row)
            if (source["is_root_task"] or target["is_root_task"] or not source["parent_task_id"]
                    or any(source[key] != target[key] for key in ("root_task_id", "parent_task_id", "delegation_role"))):
                return False
            seen.add(task)
            task = successor
        return False

    def _family(self, logical):
        from ouroboros.delegate_custody_current import START_OPEN, work_open

        use, pending = Use(), [logical]
        try:
            while pending:
                tree = pending.pop()
                if tree in use.trees:
                    continue
                use.trees.add(tree)
                members, episodes = self._tree(tree)
                retired = set(episodes[:-1])
                # Visit the known root attempts, then likely nonterminals before settled siblings.
                # Status just orders strict reads; it is not terminal evidence on its own.
                ordered = sorted(members, key=lambda task: members[task]["status"] in _TRULY_TERMINAL_STATUSES)
                for task in dict.fromkeys((*reversed(episodes), *ordered)):
                    if (fact := self._row(task)) is None:
                        raise _Hold(RELATED_UNKNOWN)
                    use.stamps[task] = fact.stamp
                    use.ended = max(use.ended, fact.ended)
                    # Phase A can adopt a finished occupant. Do not make two
                    # split drives wait for each other's publication before either may publish.
                    if (not fact.terminal and task not in retired and not self._retired_child(task, members, retired)
                            or fact.post_work
                            or fact.artifacts_open and not self.before_publish):
                        raise _Hold(RELATED_ACTIVE)
                for task in episodes:
                    pending.extend(self._neighbors(task, self._row(task).row, tree))
            if self._queued(use):
                raise _Hold(RELATED_ACTIVE)
            if self.queue is None or self.moving:
                for task in use.stamps:  # same proof, whichever drive discovered this family
                    alive = self.liveness(task, use.stamps)
                    if alive is not False:
                        raise _Hold(RELATED_ACTIVE if alive else RELATED_UNKNOWN)
            if (hold := work_open(self.root, use.trees, use.stamps)) != "":
                raise _Hold(OPEN_START_UNANSWERED if hold == START_OPEN else RELATED_ACTIVE)
            use.related = len(use.stamps) > 1
            use.reason = self._processes(use)
        except _Hold as hold:
            use.reason = str(hold)
        self.families.update(dict.fromkeys(use.trees, use))
        return use

    def _read_launches(self, owners=None):
        """Read the existing custody union once; remember the inputs each owner actually used.
        ``owners`` (a move's family) are the only tasks whose launches and records are then observed."""
        from ouroboros.launch_custody import read_custody, retained_processes

        stamps, common, ledgers = {}, set(), {}
        importing = self._importing()  # asked before any carrier is read

        def watch(*paths, shared=False):
            for path in paths:
                if path not in stamps:
                    stamps[path] = _scope_stamp(path)
            if shared:
                common.update(paths)

        inputs = defaultdict(set)

        def owned_path(owner, path):
            watch(path)
            inputs[owner].add(path)

        self._checkpoint()
        custody = read_custody(self.root, every_drive=True, watch=watch, ledger_reads=ledgers,
                               checkpoint=self._checkpoint, owners=owners)
        found = retained_processes(self.root, custody, matches=lambda owner, _root: owners is None or str(owner) in owners,
                                   watch=owned_path, checkpoint=self._checkpoint)
        return _LaunchUse(_process_holds(found), stamps, common, inputs, ledgers, {id(row) for row in custody.rows},
                          _launches_named(custody, owners), importing)

    def _launch_sample(self, use):
        """The custody union this proof may use, and why no read of it stood (``""`` when one did).

        Selection reads it once for the pass and takes it as it is, unless it names a hold for this family. That
        one read observed every owner's processes together, before the pass's first drive: by this drive's turn
        the launch may be over, and a process of another task that could not be read leaves every launch of that
        census unknown. A hold is therefore asked of the family alone: for selection by one more read, taken as
        it is. A move may rest on the pass's read only while it names no such hold and every carrier it used
        keeps the identity stamped before it was read: under Q a move observes no process (``sources_changed``).
        Otherwise the move reads again, for this family alone and away from the pass's caches: the next drive
        still finds them, and no earlier verdict about a process crosses into the new read. A read some carrier
        moved under is not current however alike its answer, because stamps taken after it would also cover a
        launch registered behind the reader; it is taken again, ``LAUNCH_READS`` in all. The last one comes back
        with ``PROCESS_PENDING`` when a carrier of the family kept moving and with ``SHARED_MOVED`` when only
        installation-wide ones did.

        The drive's files were published after the pass's read and before any read a move takes. A launch of
        the family that such a read names and the pass's read did not was first seen in between: it may have
        written into the drive since the files were saved (a read cannot tell when), and once it has ended it
        leaves no hold of its own. That read answers ``PROCESS_PENDING``; the next pass names the launch from its
        start and publishes what the drive holds then. One probe proves every work of a drive in turn, so the
        measure is the pass's read the probe was given (``for_move``), not a cache a work's own read replaces.

        Until this process's one import of inherited records has ended (``owned_shutdown.inherited_import_running``,
        asked before the carriers are read), the ownership set does not name what an older release left running,
        and a record that import indexes can be stopped and gone again before any read names it. A read taken
        meanwhile answers ``PROCESS_PENDING`` for every family: the pass's read for the whole pass, also once the
        import has ended, and a move's own read for that move. A process that starts no import is not affected.
        """
        launches = self._launches.get("read")
        if launches is None and not self.moving:
            launches = self._launches["read"] = self._read_launches()
            self._drive_ledgers.clear()  # which rows the union covered may have changed
        known, reads = (self._known if self.moving else launches), 0
        if known is not None and known.importing:
            return known, PROCESS_PENDING  # the pass's read is older than what the start's import indexes
        if launches is not None and any(launches.holds.get(task) for task in use.stamps):
            launches = None  # the pass's read may clear a family, never keep one
        if not self.moving:
            if launches is None:
                launches = self._read_launches(use.stamps)
            return launches, PROCESS_PENDING if launches.importing else ""
        while True:
            if launches is None:
                self._launches, self._drive_ledgers = {}, {}  # this probe's own from here on, never the pass's
                launches, reads = self._read_launches(use.stamps), reads + 1
                if launches.importing or known is not None and _first_seen(launches.named, known.named, use.stamps):
                    return launches, PROCESS_PENDING
            # Other ledgers are rechecked only for the work that their ownership rows name.
            paths = launches.common.union(*(launches.inputs.get(task, ()) for task in use.stamps))
            moved = {path for path in paths if _scope_stamp(path) != launches.stamps[path]}
            if not moved:
                use.scopes.update((path, launches.stamps[path]) for path in paths)
                use.shared.update(launches.common)
                self._named.update((task, launches.named.get(task, {})) for task in use.stamps)
                return launches, ""
            if reads == LAUNCH_READS:
                return launches, SHARED_MOVED if moved <= launches.common else PROCESS_PENDING
            launches = None

    def _execution_ledger(self, drive, owners, use):
        """The addressed ledger may be the only recorder of an ordinary launch (#4443)."""
        from ouroboros.launch_custody import LaunchCustody, retained_processes
        from ouroboros.process_custody import _read_ledger_strict, ledger_path

        self._checkpoint()
        path = ledger_path(drive)
        stamp = _scope_stamp(path)
        if use.scopes.setdefault(path, stamp) != stamp:
            return PROCESS_PENDING  # do not overwrite an earlier part of the same proof
        if stamp is None:
            return ""
        if not stat.S_ISREG(stamp[2]):
            return PROCESS_UNKNOWN
        cached = self._drive_ledgers.get(path)
        if cached is None or cached[0] != stamp:
            launches = self._launches.get("read")
            if launches is not None and drive in launches.ledgers and stamp == launches.stamps.get(path):
                readable, by_key = launches.ledgers[drive]
                rows = [row for row in by_key.values() if id(row) not in launches.evaluated]
            else:
                readable, rows = _read_ledger_strict(drive)
            selected = LaunchCustody(readable, rows, {}, set(), "", b"", [])
            found = retained_processes(self.root, selected, matches=lambda *_: True, checkpoint=self._checkpoint)
            self._drive_ledgers[path] = cached = stamp, _process_holds(found)
        return _strongest(cached[1].get(task, "") for task in owners)

    def _execution_processes(self, drive, owners, use, *, ledger_owners=None):
        """The other half of a member's scope, at the one execution address we know.

        Read its marker before its saved outcome (the writer saves the outcome
        before retiring the marker). Reuse the compact SQL projection only on
        matching source stamps; a fresh move still observes the saved births.
        """
        from ouroboros.process_scope import task_scopes_dir

        # A ledger row already names its owner, even for older launches
        # recorded where another member ran. A store/marker read needs its address.
        holds = [self._execution_ledger(drive, owners if ledger_owners is None else ledger_owners, use)]
        scope_dir = task_scopes_dir(drive)
        stamp = _scope_stamp(scope_dir)
        if use.scopes.setdefault(scope_dir, stamp) != stamp:
            return PROCESS_PENDING, None  # also catch a marker created and retired between file reads
        if stamp is not None:  # no folder, no file in it: one that comes makes the folder
            holds.extend(_scope_hold(drive, task, use.scopes) for task in sorted(owners))
        if reason := _strongest(holds):
            return reason, None
        key = drive, frozenset(owners)
        database, wal, journal = _execution_store_paths(drive)
        stamps = {path: _scope_stamp(path) for path in (database, wal, journal)}
        if stamps[database] is None:
            # Empty CURRENT is not proof if old task files or a store import
            # appeared since the read. Look only at these owners' addresses.
            stamps[database.parent] = _scope_stamp(database.parent)
            for task in sorted(owners):
                stamps[drive, task] = _scope_stamp((drive, task))
        if any(use.scopes.setdefault(path, stamp) != stamp for path, stamp in stamps.items()):
            return PROCESS_PENDING, None
        cached = self._scope_reads.get(key)
        if cached is None or cached[0] != stamps:
            witness = execution_scope_witness(drive, owners)
            if reason := (PROCESS_PENDING if witness is None else process_sources_changed(stamps)):
                return reason, None
            self._scope_reads[key] = cached = stamps, witness
        witness = cached[1]
        return _strongest((denied_hold(witness[2]), PROCESS_PENDING if witness[3] else "")), witness

    def _processes(self, use):
        # A scope is retired only AFTER its result records the outcome. Row stamps are
        # checked after these reads, so a newly saved denied identity cannot fall between them.
        try:
            from ouroboros.task_custody import child_layout_owner

            if self.moving and self._quiet[0] != use.stamps.keys():
                self._quiet[:] = set(use.stamps), {}
            denied, addresses, holds = set(), defaultdict(set), []
            for task in use.stamps:
                self._checkpoint()
                holds.append(_scope_hold(self.root, task, use.scopes))
                fact = self._row(task)
                denied.update(fact.denied)
                if fact.scope_pending:
                    holds.append(PROCESS_PENDING)
                for path in fact.drives:
                    if not path.is_absolute():
                        continue
                    # A remembered address was its own resolved path: a link put on its way since leads to other stamps.
                    drive = path if self.moving and path in self._quiet[1] else path.resolve(strict=False)
                    owner = (child_layout_owner(drive.relative_to(self.root).parts) if self.root in drive.parents else "")
                    if owner in use.stamps:
                        addresses[drive].update((owner, task))  # physical retries can share their predecessor's store
            holds.append(denied_hold(denied))
            launches, overtaken = self._launch_sample(use)
            holds.extend(launches.holds.get(task, "") for task in use.stamps)
            if overtaken:  # no off-Q read stood; what the last one says this family holds is still said
                return _strongest((*holds, overtaken))
            holds.extend(self._at_address(drive, owners, use) for drive, owners in sorted(addresses.items()))
            return _strongest(holds)
        except _Hold as hold:
            return str(hold)
        except StoreBusy:
            raise
        except (OSError, ValueError, TypeError, AttributeError, KeyError, StoreError):
            return PROCESS_UNKNOWN

    def _at_address(self, drive, owners, use):
        """What one execution address of the family holds. A move takes an earlier move's reading, where nothing held,
        while its stamps stand; its own last check under Q compares them like any others."""
        known, hold = self._quiet[1].get(drive) if self.moving else None, ""
        if known is None or known[0] != owners or process_sources_changed(known[1]):
            read = Use(stamps=use.stamps)
            known = owners, read.scopes
            if _scope_stamp(drive) is None:  # it left: nothing beneath to read, and what comes to stand there moves this proof
                read.scopes[drive] = None
            else:
                hold = self._execution_processes(drive, owners, read, ledger_owners=use.stamps)[0]
            if self.moving and not hold:
                self._quiet[1][drive] = known
        moved = {path for path, stamp in known[1].items() if use.scopes.setdefault(path, stamp) != stamp}
        return hold or (PROCESS_PENDING if moved else "")

    def _target_processes(self, drive, occupants, proof):
        try:
            why, proof.execution_store = self._execution_processes(drive, occupants, proof)
            if why:
                return Use(reason=why)
            # D08 drains/checkpoints this store after the off-Q read. Its
            # logical witness and drained stamp are rechecked by the mover.
            # The other stores' untouched physical stamps stay in the proof.
            for path in _execution_store_paths(drive):
                proof.scopes.pop(path)
            # What this move published was read before its first proof: a file of the family's, or this store, written
            # since that proof holds as it would at its own last check, whatever sent the move back for another.
            first = self._first.setdefault(drive, proof) if self.moving else proof
            if first.execution_store != proof.execution_store or any(
                    proof.scopes.get(path) != stamp for path, stamp in first.scopes.items() if path not in first.shared):
                return Use(reason=PROCESS_PENDING)
            if self.moving and self.server is not None:
                self.server.about_to_move(occupants, proof)
            return proof
        except (OSError, ValueError, TypeError, AttributeError, KeyError, StoreError) as exc:
            return Use(reason="store_busy" if isinstance(exc, StoreBusy) else PROCESS_UNKNOWN)

    def observe_refusal(self, drive, task, stamp):
        """A signed, never-dispatched refusal excepts its preparation, not its own custody checks."""
        from ouroboros.delegate_custody_current import START_OPEN, work_open

        try:
            if (fact := self._row(task)) is None or fact.stamp != stamp:
                return Use(reason="canonical_changed")
            proof = Use(stamps={task: stamp})
            if self._queued(proof):
                return Use(reason=RELATED_ACTIVE)
            if (hold := work_open(self.root, (), proof.stamps)) != "":  # named as the hold it is, wherever it is met
                return Use(reason=OPEN_START_UNANSWERED if hold == START_OPEN else RELATED_ACTIVE)
            if why := self._processes(proof):
                return Use(reason=why)
            return self._target_processes(drive, (task,), proof)
        except (OSError, ValueError, TypeError, AttributeError, KeyError, StoreError) as exc:
            return Use(reason="store_busy" if isinstance(exc, StoreBusy) else RELATED_UNKNOWN)

    def observe(self, drive, occupants):
        """One drive's gate; during selection never retain full result bodies in the pass."""
        proof, seen = Use(), set()
        if not self.moving:
            self._first.pop(drive, None)  # a new attempt publishes from what it finds now
        try:
            self._reuse_rows(occupants)
            # Establish each occupant's own read separately, before a family's read can
            # encounter that same damaged row and call it an unreadable relative.
            for task in occupants:
                try:
                    self._row(task)
                except StoreBusy:
                    raise
                except (OSError, ValueError, TypeError, AttributeError, KeyError, StoreError):
                    return Use(reason="task_result_unreadable")
            for task in occupants:
                if (fact := self._row(task)) is None or not fact.terminal:
                    return Use(reason="canonical_not_settled")
                if fact.post_work or fact.artifacts_open and not self.before_publish:
                    return Use(reason="post_work_open")
                if self.queue is None or self.moving:
                    if (alive := self.liveness(task)) is not False:
                        return Use(reason="liveness_unknown" if alive is None else "task_live")
                lineage = _lineage(task, fact.row)
                logical = lineage["root_task_id"]
                if parent := lineage["parent_task_id"]:
                    previous = self._row(parent)
                    if previous is None:
                        return Use(reason=RELATED_UNKNOWN)
                    if logical == task:
                        logical = _lineage(parent, previous.row)["root_task_id"]
                if logical in seen:
                    continue
                family = self.families.get(logical)
                if family is None:
                    family = self._family(logical)
                if family.reason:
                    return family
                seen.update(family.trees)
                proof.ended = max(proof.ended, family.ended)
                proof.related |= family.related
                if self.moving:
                    proof.trees.update(family.trees)
                    proof.stamps.update(family.stamps)
                    moved = {path for path, stamp in family.scopes.items() if proof.scopes.setdefault(path, stamp) != stamp}
                    if moved:  # between the reads of two families of this one drive
                        return Use(reason=SHARED_MOVED if moved <= family.shared else PROCESS_PENDING)
                    proof.shared.update(family.shared)
            if self.moving and (set(occupants) - proof.stamps.keys()):
                return Use(reason=RELATED_UNKNOWN)
            return self._target_processes(drive, occupants, proof) if drive != self.root else proof
        except StoreBusy:
            return Use(reason="store_busy")
        except _Hold as hold:
            return Use(reason=str(hold))
        except (OSError, ValueError, TypeError, AttributeError, KeyError, StoreError):
            return Use(reason=RELATED_UNKNOWN)

    def sources_changed(self, proof):
        """``process_sources_changed`` for this proof, under Q. The installation-wide carriers move with every launch
        anywhere, every few seconds on a busy installation, and their identity cannot say whose it was. Moved alone,
        they are read once more, files only. Saying of these works what the proof read, word for word, they moved for
        others. A launch the pass's read did not name holds, as one that a read off Q names does. More said of a known
        one (what a stop still owes, a member it found), or carriers that cannot say (unreadable, the start's import
        still running, moved again as they were read), are the next proof's to judge."""
        from ouroboros.launch_custody import read_custody

        hold, stamps = process_sources_changed(proof.scopes, proof.shared), {}
        if hold != SHARED_MOVED or self._importing():
            return hold
        try:
            custody = read_custody(self.root, every_drive=True, owners=proof.stamps,
                                   watch=lambda *paths, shared=False: stamps.update((path, _scope_stamp(path)) for path in paths))
            named = _launches_named(custody, proof.stamps)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            return hold
        if _first_seen(named, self._named if self._known is None else self._known.named, proof.stamps):
            return PROCESS_PENDING  # said here, before anything that asks for another proof: by then it can be gone
        ours, others = ({launch for owner, launches in named.items() if (owner in proof.stamps) is mine for launch, _birth in launches}
                        for mine in (True, False))
        if (not custody.readable or custody.blind or custody.damaged - (others - ours)
                or process_sources_changed(stamps)
                or any(said - self._named.get(task, {}).get(launch, _NO_LAUNCH)
                       for task in proof.stamps for launch, said in named.get(task, {}).items())):
            return hold
        proof.scopes.update((path, stamps[path]) for path in proof.shared)  # as they were last read
        return ""

    def recheck(self, proof, txn):
        """Under Q, the occupants' locks and the store barrier: only addressed canonical facts. A Continue binds a work
        by one write of its row, so the barrier serializes the two: its write is met here, or lands after the move."""
        from ouroboros.delegate_custody_current import START_OPEN, work_open

        if self._queued(proof, fresh=True):
            return RELATED_ACTIVE
        if (self._underived_read and not underived_tree_unchanged(txn, self._underived)
                or signatures(self.root, proof.stamps, tree_ids=proof.trees, txn=txn) != proof.stamps):
            return "canonical_changed"
        if beyond := self._outside if self._ownership is None else self._ownership.stamps:
            # Review control links can address outside the family; a row read there before the family named it counts as read.
            extra = [task for task, stamp in beyond.items() if task not in proof.stamps or proof.stamps[task] != stamp]
            latest = signatures(self.root, extra, txn=txn)
            if any(latest.get(task) != beyond[task] for task in extra):
                return "canonical_changed"
        if (hold := work_open(self.root, proof.trees, proof.stamps, transaction=txn)) != "":
            # The same open start is named the same however this move meets it (#6952).
            return OPEN_START_UNANSWERED if hold == START_OPEN else RELATED_ACTIVE
        if process_sources_changed({path: proof.scopes[path] for path in proof.shared}):
            raise Overtaken(SHARED_MOVED)  # since ``sources_changed``, while the rows were read
        return ""


class Overtaken(Exception):
    """Other work moved something between a move's proof and its last check: a launch, a copy's record, the canonical
    store another writer held for an instant. The text is the reason the drive stays when no proof is left."""


def renewed(move):
    """``move``, a fresh proof and its barrier, again after other work overtook it: it has left Q and every lock by then.
    What moved of the family's own, or of the drive's own store, is never asked again here: the files this move
    published were read before it."""
    for left in reversed(range(MOVE_PROOFS)):
        try:
            return move()
        except Overtaken:
            if not left:
                raise


@contextlib.contextmanager
def barrier(root):
    """The canonical store held for a move's last check, at once or not at all."""
    with contextlib.ExitStack() as held:
        try:
            txn = held.enter_context(open_store(root, write=True, wait_sec=0, barrier=True))
        except StoreBusy as busy:
            raise Overtaken("store_busy") from busy
        yield txn


def process_sources_changed(stamps, shared=()):
    """Only addressed file identities here; a move never observes processes under Q. A moved carrier of the
    family holds. When only installation-wide ones moved (``shared``) the answer is ``SHARED_MOVED``."""
    try:
        moved = {path for path, stamp in stamps.items() if _scope_stamp(path) != stamp}
    except OSError:
        return PROCESS_UNKNOWN
    return "" if not moved else SHARED_MOVED if moved.issubset(shared) else PROCESS_PENDING


def execution_store_hold(drive, occupants, proof):
    """At the mover's own census, off Q: the drive's store still attests the scope outcomes the proof read."""
    try:
        return "" if execution_scope_witness(drive, occupants) == proof.execution_store else PROCESS_PENDING
    except StoreBusy:
        raise
    except (OSError, ValueError, TypeError, AttributeError, KeyError, StoreError):
        return PROCESS_UNKNOWN


class _Hold(Exception):
    """A typed unresolved dependency of this use observation."""


_PROCESS_REASONS = {"": "", "pending": PROCESS_PENDING, "live": PROCESS_LIVE, "unreadable": PROCESS_UNKNOWN}
# Weakest first. ``SHARED_MOVED`` ranks below every hold: what a read says the family holds is said before "again".
_PROCESS_ORDER = {reason: rank for rank, reason in enumerate(("", SHARED_MOVED, *list(_PROCESS_REASONS.values())[1:]))}


def _launches_named(custody, owners=None):
    """{task: {(id, birth): the rows and records that name it by this launch in this read, whole}}. The birth is all that
    was measured of the process, since an unmarked row's id is its PID, which a later one can be given; whole, since
    what a stop still owes, or a member it found, comes to stand beside an unchanged id, as does a ledger that could
    not be read. With ``owners`` other works' launches are told by id and birth alone."""
    from ouroboros.process_custody import custody_record_id

    def whole(value):
        return json.dumps(value, sort_keys=True, default=str)

    named = defaultdict(lambda: defaultdict(set))
    for row in custody.rows:
        if owner := str(row.get("owner_task") or ""):
            said = named[owner][custody_record_id(row), whole([row.get("fingerprint"), row.get("kernel_birth")])]
            if owners is None or owner in owners:
                said.add(whole([row, id(row) in custody.unknown]))
    for entry in custody.records:
        if owner := str(entry.get("owner_task") or entry.get("task_id") or ""):
            said = named[owner][str(entry.get("record_id") or ""), str(entry.get("birth") or "")]
            if owners is None or owner in owners:
                said.add(whole(entry))
    return named


def _first_seen(named, before, tasks):
    """Whether a read names one of these works by a launch that an earlier one did not."""
    return any(named.get(task, {}).keys() - before.get(task, {}).keys() for task in tasks)


def _strongest(reasons):
    return max(reasons, key=_PROCESS_ORDER.__getitem__, default="")


def _process_holds(observations):
    holds = {}
    for owner, _pid, state in observations:
        holds[owner] = _strongest((holds.get(owner, ""), _PROCESS_REASONS[state]))
    return holds
