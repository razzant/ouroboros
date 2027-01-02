"""One tree's writer census, its durable facts read once per change of the tree's own rows (only the rows that moved).

The settle pass, Pause and Resume (``conflicting_writers``) all ask the same store the same question about one
tree. They share this memo. It holds INPUTS, never verdicts: the member rows' custody fields and each member's run
observation, keyed by the row sequences that produced them. Every blocker is still derived per call from these
inputs plus what no revision can name (the queue, a process that exited, a receiver's owner, a tool's
effect), so a hit never answers with a stale physical fact. The model requests are read fresh by the
caller: their read IS their revision. The display and the roster (``model_handoffs``) name those requests alone and
take no census: only the retirement each send's receiver may have (``_retirements``).

The revision is read BEFORE its facts, so a write landing between the two leaves newer facts under an
older key and only costs the next reader a re-read; it can never serve older facts under a newer key.
Nothing that failed to read is kept: unknown stays unknown and is asked again.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import logging
import pathlib
import threading
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

from ouroboros.utils import machine_json
from ouroboros.work_stop import held_for_release, pause_marker

log = logging.getLogger(__name__)

# What a census reads from a member's document; a held row keeps these, never the body it was decoded from.
_DRIVE_FIELDS = ("drive_root", "child_drive_root", "headless_child_drive_root")
MEMBER_FIELDS = (*_DRIVE_FIELDS, "metadata", "launch_handoffs", "merge_receipts", "retired_model_consumers", "review_operations",
                 "accepted_predecessor_starts")  # ``delegate_resume.CARRIED``: a Continue's accepted start
# What a census reads from an observed run.
RUN_FIELDS = ("run_id", "invocation_id", "review_owned", "state", "stop_outcome", "source", "independent_review",
              "ordinary_start", "resume_decisions")
# A physical memory bound, never a judgment: an evicted tree is read again by whoever asks next.
MEMO_TREES = 256

_LOCK = threading.Lock()
_MEMO: "collections.OrderedDict[Tuple[str, str], _Facts]" = collections.OrderedDict()


class Revision(NamedTuple):
    members: tuple  # the tree's rows and their signatures, the tree's custody tasks, its requests
    runs: Dict[str, tuple]  # per asked id: its runs' sequences and its open requests


class _Facts:
    __slots__ = ("key", "links", "tree_ids", "tree_error", "rows", "unresolved", "census_error", "observations")

    def __init__(self, key: Any, links: frozenset) -> None:
        self.key, self.links = key, links
        self.tree_ids: List[str] = []
        self.tree_error = ""
        self.rows: Dict[str, dict] = {}
        self.unresolved: Dict[str, dict] = {}
        self.census_error = ""
        self.observations: Dict[str, tuple] = {}


class WriterFacts:
    """The durable half of one census: what ``conflicting_writers`` reads."""

    def __init__(self, root: pathlib.Path, facts: _Facts, revision: Optional[Revision]) -> None:
        self._root, self._facts, self._revision = root, facts, revision

    tree_ids = property(lambda self: self._facts.tree_ids)
    tree_error = property(lambda self: self._facts.tree_error)
    rows = property(lambda self: self._facts.rows)
    unresolved = property(lambda self: self._facts.unresolved)
    census_error = property(lambda self: self._facts.census_error)

    def observed(self, member: str) -> Dict[str, Any]:
        """``member``'s open runs as a census reads them; a custody store that cannot answer is not kept."""
        from ouroboros.budget_pause import observe_task_runs

        key = self._revision.runs.get(member) if self._revision is not None else None
        held = self._facts.observations.get(member)
        if key is not None and held is not None and held[0] == key:
            return held[1]
        full = observe_task_runs(self._root, member, reason="continuation_writer_check", request_stop=False)
        observed = {"custody_read": full.get("custody_read"),
                    "runs": [{name: run.get(name) for name in RUN_FIELDS} for run in full.get("runs") or []
                             if isinstance(run, dict)]}
        if key is not None and observed["custody_read"] == "ok":
            self._facts.observations[member] = (key, observed)
        return observed


def read_revision(root: pathlib.Path, tree: str, asked: Iterable[str] = ()) -> Optional[Revision]:
    """One read transaction naming everything a census of ``tree`` would read from the current store, without
    decoding a body. ``None`` for a store below the hot-fact columns: no memo, the census reads as before."""
    from ouroboros import task_store
    from ouroboros.delegate_custody_current import _LEGACY_TREE, _TREE, _selected
    from ouroboros.store_hot_facts import VERSION, tree_requests

    with task_store.open_store(root, write=False) as txn:
        if int(txn.meta("schema_version") or VERSION) < VERSION:
            return None
        # Each row by its store signature (``task_store.signature``): a row deleted and written again restarts
        # its sequence, and a writer that stamps the time (``write_task_result``) moves the signature.
        rows = sorted((row["task_id"], (row["write_seq"], row["updated_at"])) for row in txn.conn.execute(
            "SELECT task_id,write_seq,updated_at FROM tasks WHERE root_task_id=? UNION ALL SELECT task_id,write_seq,"
            "updated_at FROM tasks INDEXED BY tasks_underived_root WHERE root_task_id IS NULL", (tree,)))
        where, params = _selected(txn, _TREE, _LEGACY_TREE, (tree, tree))
        custody = sorted({row["task_id"] for row in txn.conn.execute(
            f"SELECT DISTINCT task_id FROM custody_runs WHERE {where}", params)})
        requested = tree_requests(txn, tree, refused=True)
        ids = sorted({tree, *map(str, asked), *custody, *(task_id for task_id, _seq in rows),
                      *(str((facts.get("request") or {}).get("task_id") or "") for _n, _i, facts in requested)} - {""})
        selected = json.dumps(ids)
        runs: Dict[str, list] = {task_id: [] for task_id in ids}
        for row in txn.conn.execute("SELECT task_id,run_id,write_seq FROM custody_runs "
                                    "WHERE task_id IN (SELECT value FROM json_each(?))", (selected,)):
            runs[row["task_id"]].append((row["run_id"], row["write_seq"]))
        opened: Dict[str, list] = {task_id: [] for task_id in ids}
        for row in txn.conn.execute(
                "SELECT id,facts,CAST(json_extract(facts,'$.request.task_id') AS TEXT) AS owner FROM obligations "
                "WHERE set_name='custody_open' AND CAST(json_extract(facts,'$.request.task_id') AS TEXT) "
                "IN (SELECT value FROM json_each(?))", (selected,)):
            opened[row["owner"]].append((row["id"], _digest(row["facts"])))
    tree_part = (tuple(rows), tuple(custody), tuple((name, identity, _digest(machine_json(facts)))
                                                    for name, identity, facts in requested))
    return Revision(tree_part, {task_id: (tuple(sorted(runs[task_id])), tuple(sorted(opened[task_id])))
                                for task_id in ids})


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _read_facts(root: pathlib.Path, tree: str, linked: Iterable[str], key: Any,
                held: Optional[_Facts] = None) -> _Facts:
    """Each source answers on its own: a failed body census still leaves custody and queue members observed.
    ``held`` (this tree's previous clean census) offers each row it read with the store signature of the revision
    it was read after; ``tree_member_results`` keeps the rows whose signature still stands when it reads the members,
    so one member's write decodes that member alone, not the whole tree again."""
    from ouroboros.delegate_custody_current import tree_task_ids
    from ouroboros.owner_pause import tree_member_results

    links = frozenset(map(str, linked))
    facts = _Facts(key, links)
    known: Dict[str, tuple] = {}
    if held is not None and key is not None:  # a held census was always read under a revision
        signed = dict(held.key[0])
        known = {task_id: (signed[task_id], row) for task_id, row in held.rows.items() if task_id in signed}
    try:
        # A member whose result has been collected can still own a remote start.
        facts.tree_ids = list(tree_task_ids(root, tree))  # the store answers or raises
    except Exception as exc:
        facts.tree_error = str(exc)[:200] or type(exc).__name__
    try:
        census = tree_member_results(root, tree, linked={*links, *facts.tree_ids}, known=known)
        for task_id, row in census.members.items():
            kept = {name: row[name] for name in MEMBER_FIELDS if name in row and name != "metadata"}
            # child_drive_candidates reads both locations; keep only addresses, not a task's metadata.
            if isinstance(meta := row.get("metadata"), dict):
                kept["metadata"] = {name: meta[name] for name in _DRIVE_FIELDS if name in meta}
            facts.rows[task_id] = kept
        facts.unresolved = dict(census.unresolved)
    except Exception as exc:
        facts.census_error = str(exc)[:200] or type(exc).__name__
    return facts


def writer_facts(custody_root: Any, tree: str, *, linked: Optional[Iterable[str]] = None) -> WriterFacts:
    """The durable facts of ``tree``, from the memo while its rows stand. ``linked``: the ids the caller's queue
    and model requests tie to this tree. It only decides whether a DAMAGED row is this tree's (``task_store._tied``),
    so it keys the memo only when such a row exists; a reader that names none takes any record of this revision."""
    root, tree = pathlib.Path(custody_root), str(tree)
    asked = frozenset(map(str, linked)) if linked is not None else None
    try:
        revision = read_revision(root, tree, asked or ())
    except Exception:
        log.debug("Tree revision of %s unreadable; its census reads every source", tree, exc_info=True)
        revision = None
    key = (str(root), tree)
    with _LOCK:
        held = _MEMO.get(key)
        if held is not None:
            _MEMO.move_to_end(key)
    if (held is not None and revision is not None and held.key == revision.members
            and (asked is None or not held.unresolved or asked == held.links)):
        return WriterFacts(root, held, revision)
    facts = _read_facts(root, tree, asked or (), revision.members if revision is not None else None, held)
    if revision is not None and not facts.tree_error and not facts.census_error:
        with _LOCK:
            _MEMO[key] = facts
            _MEMO.move_to_end(key)
            while len(_MEMO) > MEMO_TREES:
                _MEMO.popitem(last=False)
    return WriterFacts(root, facts, revision)


def member_result_loader(custody_root: Any, tree: str) -> Any:
    """A ``result_loader`` for the review readers right after a census: the rows it just read, else the
    member's own strict read. A row a census kept is never the whole document, only what those readers use."""
    from ouroboros.task_results import load_task_result

    root = pathlib.Path(custody_root)
    with _LOCK:
        held = _MEMO.get((str(root), str(tree)))
    rows = held.rows if held is not None else {}

    def load(task_id: str) -> dict:
        return rows[task_id] if task_id in rows else load_task_result(root, task_id, strict=True) or {}

    return load


# The ONE explicit purpose that may leave an independent review out of the
# writer census: the owner's Continue. Every other consumer (Pause, money,
# sleep, restart) keeps the whole observation; an exact Resume reads it whole
# and leaves the same reviews out of its own wait (``budget_resume``).
CONTINUE_PURPOSE = "owner_continue"


def _released_under_owner_fence(task: Any, fence_id: str, durable_selected: Any, custody_root: Any) -> bool:
    """Whether ``task`` was already resumed under this owner Pause's fence.

    A member selected under the fence it is being censused for is independent
    work released from the Pause: its queued or running state, and its own
    custody, must not hold a sibling's Resume or the tree's. The signals are
    the queue carriers (a grant handoff or a selection naming the fence) and
    the durable record (``selected_members`` for a warm child, or the saved
    pause's grant naming the fence). An unreadable durable record proves
    nothing, so it never releases a member on its own.
    """
    if not isinstance(task, dict) or not fence_id:
        return False
    if str(task.get("id") or "") in durable_selected:
        return True
    handoff = task.get("_budget_pause_resume")
    if isinstance(handoff, dict) and str(handoff.get("owner_pause_fence_id") or "") == fence_id:
        return True
    selection = task.get("_resume_selection")
    if isinstance(selection, dict) and str(selection.get("fence_id") or "") == fence_id:
        return True
    try:
        from ouroboros.budget_pause import budget_fence_selected
        if budget_fence_selected(task, {"fence_id": fence_id}):
            return True
    except Exception:
        pass
    try:
        from ouroboros.budget_pause import saved_budget_pause
        from ouroboros.task_results import load_task_result
        saved = saved_budget_pause(load_task_result(custody_root, str(task.get("id") or ""), strict=True) or {})
        grant = saved.get("grant") if isinstance(saved.get("grant"), dict) else {}
        if (str(grant.get("owner_pause_fence_id") or "") == fence_id and grant.get("grant_id")
                and not grant.get("revoked_at") and saved.get("state") in {"resume_granted", "resumed"}):
            return True
    except Exception:
        pass
    return False


def conflicting_writers(q: Any, predecessor: str, *, drive_root: Any = None, owner_pause_fence_id: str = "",
                        purpose: str = "", gaps: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, Any]]:
    """Observe all retained tree custody, regardless of the member's lifecycle.

    Queue authority is copied briefly; custody observations never cancel runs.
    Unknown files or unbound starts keep the same Continue action held. Each
    source answers on its own: a failed body census still leaves the queue,
    custody and model-request members observed. A member whose own record is
    unreadable holds as ``member_record_unreadable``; ``gaps`` receives the rows
    the census could tie to no tree (``tree_member_results``), never a writer,
    and only once every link source answered: until then such a row holds too.
    ``owner_pause_fence_id`` is the owner Pause's own census: a queued admitted
    dispatch that only that exact accepted Pause's latch holds, or a member its own
    stop holds for a Resume (``held_for_release``), is not running work (its
    earlier effects are still observed below). Continue never passes
    it: that row would dispatch again once the Pause is resumed. Callers pass the
    root's closed fence they just read; while its queue latch is not projected
    (``latch_pending``, or a park that could not read it) that durable fence alone
    refuses every launch of the tree, so it stands in for the latch. The answered
    predecessor's own late phase is custody too while it runs or its state is
    unreadable; a Pause ends it at once and saves nothing that could write again.
    ``purpose=CONTINUE_PURPOSE`` is the owner's Continue (#1572): a delegated
    run or unbound start the observation projects as ``independent_review``
    (a review surface registered it and it has no candidate-apply possibility),
    and a model attempt under a reviewer slot's (or skill review's) custody
    attribution, read the predecessor's work but cannot write it, so they do
    not hold the Continue; a legitimately running
    panel still finishes and attaches its verdict. Missing or unknown
    provenance, ordinary delegations, author research copies, author model
    attempts, tool/process/merge/executor custody and unreadable custody keep
    holding. An accepted remote job whose local response ended, or a retained raised send with no receiver,
    is not a writer even with unresolved cost. All consumers use the same classification.
    The empty default is the complete census for every other consumer.
    """
    from supervisor.queue_transitions import budget_pause_fact, queued_admitted_dispatch

    custody_root = pathlib.Path(drive_root or q.DRIVE_ROOT)
    for_continue = purpose == CONTINUE_PURPOSE
    blockers: List[Dict[str, Any]] = []
    members = {predecessor}
    from supervisor.owner_pause_control import warm_paused_member

    with q._queue_lock:
        running = [(str(tid), dict(meta.get("task") or {}),
                    warm_paused_member(meta) if owner_pause_fence_id else False)
                   for tid, meta in q.RUNNING.items() if isinstance(meta, dict)]
        pending = [dict(task) for task in q.PENDING if isinstance(task, dict)]
        fences = {root: dict(row) for root, row in q.BUDGET_ROOT_FENCES.items() if isinstance(row, dict)}
    latch = fences.get(predecessor) or {}
    if owner_pause_fence_id and not latch:
        latch = fences[predecessor] = {"root_task_id": predecessor, "fence_id": str(owner_pause_fence_id),
                                       "cause": "owner_pause", "status": "paused"}
    owner_latched = bool(owner_pause_fence_id and latch.get("cause") == "owner_pause"
                         and str(latch.get("status") or "") in {"active", "paused"}
                         and str(latch.get("fence_id") or "") == str(owner_pause_fence_id))
    # Members already resumed under this fence are released from it: their
    # queued/running state and their own custody are independent work, never
    # unfinished effects of the Pause a sibling or the tree's Resume waits on.
    selected_ids: set = set()
    if owner_latched:
        try:
            from ouroboros.owner_pause import read_fence
            durable_fence = read_fence(custody_root, predecessor) or {}
        except Exception:
            durable_fence = {}
        durable_selected = (set(durable_fence.get("selected_members") or {})
                            if str(durable_fence.get("fence_id") or "") == str(owner_pause_fence_id) else set())
        for _tid, _task, _warm in running:
            if str(_task.get("root_task_id") or _tid) == predecessor and _released_under_owner_fence(
                    _task, str(owner_pause_fence_id), durable_selected, custody_root):
                selected_ids.add(str(_tid))
        for _task in pending:
            if str(_task.get("root_task_id") or _task.get("id") or "") == predecessor and _released_under_owner_fence(
                    _task, str(owner_pause_fence_id), durable_selected, custody_root):
                selected_ids.add(str(_task.get("id") or ""))
    for task_id, task, warm in running:
        if str(task.get("root_task_id") or task_id) == predecessor:
            if task_id in selected_ids:
                continue
            members.add(task_id)
            if warm:
                continue  # saved warm under the owner's Pause: its stack waits, it writes nothing
            blockers.append({"kind": "running_member", "task_id": task_id})
    from ouroboros.post_task_checkpoint import late_phase_state

    late = late_phase_state(custody_root, predecessor)
    if late:
        blockers.append({"kind": f"late_phase_{late}", "task_id": predecessor})
    for task in pending:
        tid = str(task.get("id") or "")
        if str(task.get("root_task_id") or tid) == predecessor:
            if tid in selected_ids:
                continue
            members.add(tid)
            if owner_latched and (queued_admitted_dispatch(task) or held_for_release(task)):
                continue
            if budget_pause_fact(task, fences) is None or (task.get("admitted_dispatch") == "possible"
                                                   and not pause_marker(task)):
                blockers.append({"kind": "dispatchable_member", "task_id": tid})
    links_known = True  # a damaged row is called unlinked only once every link source answered
    try:
        from ouroboros.owner_pause import tree_model_custody
        model_members, attempts = tree_model_custody(custody_root, predecessor)
    except Exception as exc:
        model_members, attempts, links_known = set(), [], False
        blockers.append({"kind": "attempt_custody_unreadable", "detail": str(exc)[:200] or type(exc).__name__})
    # The tree's durable facts come from the one memo; what depends on the moment is derived below.
    facts = writer_facts(custody_root, predecessor, linked=members | model_members)
    members = (members | set(facts.tree_ids)) - selected_ids
    if facts.tree_error:
        links_known = False
        blockers.append({"kind": "tree_census_unreadable", "detail": facts.tree_error})
    try:
        if facts.census_error:
            raise ValueError(facts.census_error)
        from ouroboros.tool_custody import retained_tool_custody
        for task_id, row in facts.rows.items():
            if task_id in selected_ids:
                continue
            members.add(task_id)
            # A blocker carries its claim outward: the held row stays this census's own.
            try:
                blockers.extend(retained_tool_custody(custody_root, task_id, copy.deepcopy(row)))
            except Exception as exc:
                blockers.append({"kind": "member_record_unreadable", "task_id": task_id, "detail": str(exc)[:200]})
        for task_id, fact in facts.unresolved.items():
            if task_id in selected_ids:
                continue
            if fact["linked"] or not links_known:  # its runs and processes are still observed by id below
                members.add(task_id)
                blockers.append({"kind": "member_record_unreadable", "task_id": task_id, "detail": fact["reason"]})
            elif gaps is not None:
                gaps.append({"task_id": task_id, "reason": fact["reason"]})
    except Exception as exc:
        blockers.append({"kind": "tree_census_unreadable", "detail": str(exc)[:200]})
    for member in sorted(members):
        try:
            observed = facts.observed(member)
        except Exception:
            observed = {}  # this member's custody read failed
        if observed.get("custody_read") != "ok":
            blockers.append({"kind": "custody_unreadable", "task_id": member})
        else:
            blockers.extend({"kind": "delegated_run", "task_id": member,
                             "run_id": str(run.get("run_id") or ""),
                             "invocation_id": str(run.get("invocation_id") or ""),
                             # The owner Pause's consumers read it; Continue's hold does not.
                             "review_owned": bool(run.get("review_owned")),
                             **{k: run[k] for k in ("ordinary_start", "resume_decisions") if run.get(k)},
                             # The observer's own facts (#1721): running, or a start/stop outcome unknown.
                             **{key: str(run.get(key) or "") for key in ("state", "stop_outcome", "source")}}
                            for run in observed.get("runs") or [] if isinstance(run, dict)
                            and not (for_continue and run.get("independent_review") is True))
    if carried := (facts.rows.get(predecessor) or {}).get("accepted_predecessor_starts"):
        # The exact earlier-episode start this root accepted is its custody too, never its tree's members or processes.
        from ouroboros.delegate_resume import carried_start_writers
        blockers.extend(carried_start_writers(custody_root, carried, unbound=for_continue))
    try:
        from ouroboros.launch_custody import unconfirmed_process_blocker, unsettled_rows
        from ouroboros.tool_custody import task_process_blockers
        blockers.extend(task_process_blockers(custody_root, members))
        process_gaps = []
        for row, state in unsettled_rows(custody_root, members, gaps=process_gaps, member_rows=facts.rows):
            pid = int(row.get("pid") or 0)
            blockers.append({"kind": "owned_process", "task_id": row.get("owner_task"), "pid": pid}
                            if state == "live" else
                            {**unconfirmed_process_blocker(row, state), "task_id": row.get("owner_task")})
        blockers.extend({"kind": "process_custody_unreadable", "detail": gap} for gap in process_gaps)
    except Exception as exc:
        blockers.append({"kind": "process_custody_unreadable", "detail": str(exc)[:200]})
    blockers.extend(b for b in model_handoffs(custody_root, predecessor, member_results=facts.rows,
                                   for_continue=for_continue, attempts=attempts)
                    if str(b.get("task_id") or "") not in selected_ids)
    return blockers


def _model_handoff(attempt, member_results, for_continue):
    from ouroboros.local_custody_repair import ended_unbound_model_request, receiver_reason, retired_unbound_send

    if attempt.get("state") not in {"dispatched", "unresolved"}:
        return None
    if attempt["state"] == "unresolved" and attempt.get("local_response_ended") is True:
        return None  # Job receipt returned or unbound video send raised; tool claims are checked separately.
    consumer = attempt.get("local_answer_consumer_id")
    retirements = member_results.get(str(attempt.get("task_id") or ""), {}).get("retired_model_consumers") or {}
    retired = retirements.get(consumer) if consumer else None
    if (isinstance(retired, dict) and retired.get("retired_at")
            and type(attempt.get("local_answer_task_attempt")) is int
            and retired.get("task_attempt") == attempt["local_answer_task_attempt"]):
        return None
    if ended_unbound_model_request(attempt) or retired_unbound_send(attempt, retirements):
        return None
    # Only the review substrate's per-slot attribution proves a read-only send.
    # The owner Pause shows it finishing; Continue does not wait for its reader.
    review_owned = bool(attempt.get("review_slot_id") or attempt.get("review_skill"))
    if for_continue and review_owned:
        return None
    return {"kind": "model_handoff", "attempt_id": attempt.get("attempt_id"), "task_id": attempt.get("task_id"),
            "review_owned": review_owned, "reason": receiver_reason(attempt)}


def _retirements(custody_root: Any, attempts: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """What ``_model_handoff`` asks of the senders' records, by sender: the retirement each send's receiver may have
    under its own key (its consumer, or the attempt of an unbound send: ``local_custody_repair``), one addressed read
    for the sends of any number of trees. A row that is no JSON retires nothing: its send stays named."""
    from ouroboros.local_custody_repair import UNBOUND_KEY
    from ouroboros.store import open_store
    from ouroboros.store_capture import capture

    keys = sorted({(str(attempt.get("task_id") or ""),
                    str(attempt.get("local_answer_consumer_id") or f"{UNBOUND_KEY}{attempt.get('attempt_id')}"))
                   for attempt in attempts})
    if not keys:
        return {}
    with open_store(pathlib.Path(custody_root), write=False) as txn:
        captured = capture(txn.conn, "SELECT h.task_id, h.op_id, h.facts FROM json_each(?) AS sent CROSS JOIN "
                           "task_handoffs AS h ON h.task_id=json_extract(sent.value,'$[0]') "
                           "AND h.op_id=json_extract(sent.value,'$[1]') "
                           "WHERE h.kind='retired_model_consumers' AND json_valid(h.facts)",
                           (json.dumps(keys),), ("task_id", "op_id", "facts"))
    senders: Dict[str, Dict[str, Any]] = {}
    for task_id, op_id, facts in captured.tuples():
        senders.setdefault(task_id, {"retired_model_consumers": {}})["retired_model_consumers"][op_id] = json.loads(facts)
    return senders


def model_handoffs(custody_root, predecessor, *, member_results=None, for_continue=False, attempts=None):
    """One tree's unresolved model recipients, for admission and display. Never repairs. ``attempts``: the caller's sends
    in flight (``None``: read here). ``member_results``: an admission's own census rows (``None``: a display, which reads
    its sends' retirements alone, so a retired send of a damaged or misfiled record is over for it, not for admission)."""
    blockers = []
    try:
        from ouroboros.owner_pause import tree_model_custody
        if attempts is None:
            _links, attempts = tree_model_custody(custody_root, predecessor)
        if member_results is None:
            member_results = _retirements(custody_root, attempts)
        for attempt in attempts:
            try:
                if blocker := _model_handoff(attempt, member_results, for_continue):
                    blockers.append(blocker)
            except Exception as exc:
                blockers.append({"kind": "attempt_custody_unreadable", "task_id": attempt.get("task_id"),
                                 "detail": str(exc)[:200]})
    except Exception as exc:
        blockers.append({"kind": "attempt_custody_unreadable", "detail": str(exc)[:200]})
    return blockers


def trees_model_handoffs(custody_root: Any, roots: Any) -> Dict[str, List[Dict[str, Any]]]:
    """``model_handoffs`` of many trees over ONE read of their dispatched/unresolved attempts, the only states
    it names, and one of those attempts' retirements: the display reader's seam over every paused root. No tree's
    members are read. A selective data or capture-size failure splits the read within the same display acquisition
    deadline, which the read of the retirements also keeps. An outage leaves unobserved trees unknown and keeps
    completed answers. Admission still reads its own census."""
    from ouroboros.owner_pause import ModelHandoffDataError, trees_model_requests
    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from ouroboros.store import acquisition_deadline
    from ouroboros.store_access import acquisition_until

    roots = list(dict.fromkeys(map(str, roots)))
    if not roots:
        return {}
    answers: Dict[str, List[Dict[str, Any]]] = {}
    deadline = acquisition_deadline(USAGE_DISPLAY_LOCK_TIMEOUT_SEC)

    def unreadable(exc: Exception, proved: bool = False) -> List[Dict[str, Any]]:
        # ``revision_covered`` (internal, consumed by the display): the read proved the failure is this one
        # root's stored rows, so the answer of the same revision cannot change; a busy or lost read has no flag.
        return [{"kind": "attempt_custody_unreadable", "detail": str(exc)[:200],
                 **({"revision_covered": True} if proved else {})}]

    def observe(selected: List[str]) -> None:
        try:
            attempts = trees_model_requests(custody_root, selected, allow_stale=True)
        except ModelHandoffDataError as exc:
            if len(selected) == 1:
                answers[selected[0]] = unreadable(exc, exc.revision_covered)
                return
            middle = len(selected) // 2
            observe(selected[:middle])
            observe(selected[middle:])
        else:
            answers.update((root, []) for root in selected if not attempts.get(root))  # nothing sent: answered
            sent = {root: attempts[root] for root in selected if root not in answers}
            retired = _retirements(custody_root, [attempt for sends in sent.values() for attempt in sends])
            for root, sends in sent.items():
                answers[root] = model_handoffs(custody_root, root, member_results=retired, attempts=sends)

    try:
        with acquisition_until(deadline):
            observe(roots)
    except Exception as exc:
        answers.update((root, unreadable(exc)) for root in roots if root not in answers)
    return answers


_RUNNING_KINDS = frozenset({"running_member", "dispatchable_member", "late_phase_running", "owned_process"})


def only_running_writers(blockers: Any) -> bool:
    """Whether every blocker a census named is a positively observed running writer (#1721).

    Only then is "wait for it or stop it" true advice. An unbound start, an
    unknown stop, an outstanding model send or unreadable custody is reported as
    that fact, also beside a running writer: Stop may end spending without
    settling it, and only new facts do.
    """
    rows = list(blockers or ())
    return bool(rows) and all(isinstance(b, dict) and (
        b.get("kind") in _RUNNING_KINDS or b.get("kind") == "delegated_run" and b.get("state") == "running")
        for b in rows)


def writers_unsettled_refusal(blockers: Any) -> Dict[str, Any]:
    """A held Continue's Resume refusal (#1721): the whole census, which the UI reduces
    to a few facts and a truthful remainder count, and wait-or-stop advice only when
    every one of its rows is a running writer."""
    rows = list(blockers or ())
    return {"ok": False, "error": "predecessor_writers_unsettled", "blockers": rows,
            **({"action": "wait_or_stop_the_previous_work"} if only_running_writers(rows) else {})}


def forget(custody_root: Any = None) -> None:
    """Drop what is held (one data root's, or all): a store replaced under this process."""
    with _LOCK:
        if custody_root is None:
            _MEMO.clear()
            return
        for key in [key for key in _MEMO if key[0] == str(pathlib.Path(custody_root))]:
            del _MEMO[key]
