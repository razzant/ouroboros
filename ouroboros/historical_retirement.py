"""The one historical walk: old finished reviewer threads archived and released, then host-minted registrations retired.

Owner choice (razzant/ouroboros#1180 with #2821, 08.11.2026): no reviewer-specific cleaner and no schedule. One
visible pass per installation does what the ordinary ``runtime_retirement`` step (``review_thread_retention``) never
does for material older than its activation, and then retires the engine project registrations Ouroboros minted for
its own one-shot folders before minted roots declared ``scope.ephemeral`` (``delegate_registration_policy``).

Threads first. Every settled task holding a review-owned custody run (``delegate_result_taken._settled``: a settled
row, or an ``interrupted`` one whose retry's effective result is) is asked, in task-id order from the record's
``cursor``, by the step's own per-task duty with ``historical`` set (``_Pass.task``): the same tree, custody,
continuation and Keep proofs, the same complete verified archive in the task's ``source_handles/delegated_activity``
before any bound release, the same held records. Only the activation cutoff is lifted. ``_ask`` uses the release's own
attribution to count once across crashes and retries. Waiting tasks are asked until done; releasing their thread loses
native continuity (Continue starts fresh), while the archive stays readable offline.

The strict project list and the custody project ids discover candidates. One bounded-read observation supplies a
candidate's runs, pending requests and retirement duty. Minted folder and registration creation are separate proofs:
an adopter's binding is not ownership. Only original, unreleased ownership authorizes release at the root and
store its creator's receipt names (never the list's current name or a local respelling; no receipt keeps
the registration). A waiting task defers it.
An addressed read confirms the binding outside the route lock; the bound decision writes the ``shared`` intent and
both marks in one transaction under the gates. Only the owning store's bound receipt can prove release or absence.
``_reconcile`` owns lost answers and never sends an older id-only DELETE again. The final list counts removed ids
still listed. All changes concern engine registrations; files stay.

``done_at`` ends discovery; deferred projects still wait for their tasks and are reported as such. ``owed`` governs
maintenance activation and follow-up; ``deliver_receipt`` reports the walk once in Main after a completed child pass.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

from ouroboros import maintenance_jobs, store
from ouroboros.delegate_registration_policy import (PROJECT_HAS_THREADS, REGISTRATION_STORE_BUSY, engine_facts,
                                                    moved_ownership, registration_gates, registration_store_busy,
                                                    send_release, workspace_use_basis)
from ouroboros.delegate_workspace_hold import close_windows, open_windows
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

WALK = "historical_walk"  # the runtime_retirement job row's field
NOTICE = "historical_retirement_notice"  # the walk's one-time receipt in the owner's chat (``notice_receipts``)
_COUNTED = ("retained", "accepted", "refused", "abandoned", "unknown")
_BUSY_LIMIT = 2  # attempts to acquire local gates before reporting busy; no removal was sent
# This walk's own release, sent and not yet answered: ``historical`` is its bound release, repeated only from the
# saved ``shared`` intent (never on the mark alone), ``historical_walk`` an older id-only DELETE, only read.
_WALK_LANES = ("historical", "historical_walk")


def _open_work(record: Dict[str, Any]) -> bool:
    """Work still owed: admitted tasks, deferred projects, an unresolved intent or the removal's readback."""
    return bool(record.get("waiting") or record.get("deferred") or record.get("pending") or record.get("removed_ids"))


def owed(row: Dict[str, Any]) -> bool:
    """Whether the job ROW shows the step activated and this walk open or still owing work it admitted."""
    from ouroboros.review_thread_retention import JOB_FIELD

    state = row.get(JOB_FIELD) if isinstance(row.get(JOB_FIELD), dict) else {}
    record = row.get(WALK) if isinstance(row.get(WALK), dict) else {}
    return bool(state.get("activated_at")) and (not record.get("done_at") or _open_work(record))


def empty_walk(root: Any) -> Dict[str, Any]:
    """The field the step's first pass writes with its activation when custody holds no run: nothing is older than
    this code, so the walk is over before it begins (``{}`` otherwise, an unreadable probe included)."""
    from ouroboros.delegate_custody_current import has_runs

    try:
        return {} if has_runs(root) else {WALK: {**_copy({}), "done_at": utc_now_iso()}}
    except Exception:
        return {}


def walk(run: Any, row: Dict[str, Any]) -> Dict[str, Any]:
    """One pass of the walk after the step's own tasks (``run`` is ``review_thread_retention._Pass``, ``row`` the job
    row it read): the job-row fields to write in the step's transaction, ``{}`` when nothing changed. Never raises."""
    from ouroboros.review_thread_retention import JOB_FIELD

    state = row.get(JOB_FIELD) if isinstance(row.get(JOB_FIELD), dict) else {}
    prior = row.get(WALK) if isinstance(row.get(WALK), dict) else {}
    if not state.get("activated_at") or (prior.get("done_at") and not _open_work(prior)):
        return {}
    record = _copy(prior)
    try:
        _waiting(run, record)
        if not record.get("done_at") and not record.get("threads_done_at"):
            _threads(run, record)
        if record.get("threads_done_at") and not run.stopped:
            _registrations(run, record)
    except _CheckpointUnconfirmed:
        run.hold("historical_checkpoint_unconfirmed")
        return {}  # never replace a possibly newer durable WALK with this pass's local record
    except Exception as exc:  # what it already did stays recorded; the rest waits for the step's next pass
        run.report["errors"].append(f"historical walk: {type(exc).__name__}: {exc}"[:300])
        log.warning("The historical walk failed; it stays open for the step's next pass", exc_info=True)
    if record == prior:
        return {}
    if record.get("done_at") and not prior.get("done_at") and receipt(record):
        run.report["observed"].append({WALK: receipt(record)})
    return {WALK: record}


def _copy(record: Dict[str, Any]) -> Dict[str, Any]:
    import copy

    out = copy.deepcopy(record)
    out.setdefault("threads", {key: 0 for key in _COUNTED})
    out.setdefault("waiting", [])
    out.setdefault("task_holds", {})
    return out


# ---- threads -------------------------------------------------------------------------------------------------


def _walk_states(root: Any, task_id: str) -> Dict[str, str]:
    """``{operation id: state}`` of the releases this walk made, as the task's own records say: ``historical`` on the
    record, written before any request. Read before the ask: what an ordinary pass settled counts, and a settled
    record the ask's fresh bind then replaces is still counted."""
    from ouroboros.review_thread_retention import RELEASES
    from ouroboros.task_store import read_document

    releases = (read_document(root, task_id) or {}).get(RELEASES)
    return {str(item["operation_id"]): str(item.get("state") or "")
            for item in (releases.values() if isinstance(releases, dict) else ())
            if isinstance(item, dict) and item.get("operation_id") and item.get("historical")}


def _ask(run: Any, record: Dict[str, Any], task_id: str) -> str:
    """The step's per-task thread duty with the cutoff lifted; its counts and holds land on ``record``. A settled
    outcome is counted from the task's own release records: an operation this walk made (``historical`` on the record,
    written before any request) that no persisted pass counted, whoever settled it and whenever: a pass whose job
    row was lost re-asks its tasks, and a task still waiting keeps its counted operations (``counted``). A bound
    operation is no acceptance, and an ordinary pass's release is not this walk's."""
    from ouroboros.review_thread_retention import SETTLED, WAIT

    before = {key: int(run.report.get(key) or 0) for key in _COUNTED}
    holds = dict(run.report["holds"])
    credited = set((record.get("counted") or {}).get(task_id) or ())
    states: Dict[str, str] = {}
    run.walk_states = {}  # what this ask settles; never another task's or an earlier ask's
    try:
        states = _walk_states(run.root, task_id)
        verdict = run.task(task_id, historical=True)
    except Exception as exc:  # one unreadable task never stops the walk: it waits
        run.report["errors"].append(f"{task_id}: {type(exc).__name__}: {exc}"[:300])
        log.warning("The historical walk could not ask task %s", task_id, exc_info=True)
        verdict = WAIT
    counts = record["threads"]
    for key in ("retained", "unknown"):
        counts[key] = int(counts.get(key) or 0) + int(run.report.get(key) or 0) - before[key]
    for operation, state in {**states, **run.walk_states}.items():
        if state in SETTLED and operation not in credited:
            counts[state] = int(counts.get(state) or 0) + 1
            credited.add(operation)
    named = sorted(reason for reason, count in run.report["holds"].items() if count > holds.get(reason, 0))
    run.report["holds"] = holds  # its holds stand on the walk's record: the step's report counts each task once
    if named:
        record["task_holds"][task_id] = named
    else:
        record["task_holds"].pop(task_id, None)
    waiting = [task for task in record["waiting"] if task != task_id]
    record["waiting"] = sorted(waiting + [task_id]) if verdict == WAIT else waiting
    counted = dict(record.get("counted") or {})  # only a task still waiting can be asked again
    if verdict == WAIT and credited:
        counted[task_id] = sorted(credited)
    else:
        counted.pop(task_id, None)
    if counted:
        record["counted"] = counted
    else:
        record.pop("counted", None)
    return verdict


def _ready(run: Any) -> bool:
    """Whether a tree can be proven over now and the engine can be asked about threads at all."""
    if run.stopped or run.stop():
        run.stopped = True
        return False
    return run.census() is not None and not run.usable()


def _waiting(run: Any, record: Dict[str, Any]) -> None:
    for task_id in list(record["waiting"]):
        if not _ready(run):
            return
        _ask(run, record, task_id)


def _threads(run: Any, record: Dict[str, Any]) -> None:
    from ouroboros.delegate_custody_current import historical_review_task_ids
    from ouroboros.delegate_result_taken import _settled

    cursor = str(record.get("cursor") or "")
    owners = historical_review_task_ids(run.root)
    for task_id in sorted(task for task in _settled(run.root, owners) if task > cursor):
        if not _ready(run):
            return
        record["threads"]["asked"] = int(record["threads"].get("asked") or 0) + 1
        _ask(run, record, task_id)
        record["cursor"] = task_id
        if run.stopped:
            return
    record["threads_done_at"] = utc_now_iso()


# ---- registrations -------------------------------------------------------------------------------------------


def _minted(root: str, data_root: Any) -> bool:
    """Proof that Ouroboros minted the folder: its data-root shape, or its own private-copy record, read."""
    from ouroboros.delegate_registration_policy import minted_shape
    from ouroboros.private_copy_read import checkout_registration

    try:
        return minted_shape(root, data_root) or checkout_registration(root, data_root) == "registered"
    except (OSError, ValueError):
        return False


def _recorded_roots(data_root: Any, rows: List[Any], store_id: str) -> Optional[Tuple[set, set]]:
    """Return separately the folders named by uses (compared as recorded keys) and the roots their creators' receipts
    name exactly as the engine recorded them; unreadable evidence is not empty."""
    from ouroboros.delegate_invocation import read as read_invocation
    from ouroboros.delegate_pending import request_body
    from ouroboros.delegate_registration_policy import recorded_workspace_key
    from ouroboros.execution_domain import registration_engine

    roots, created_roots = set(), set()
    for row in rows:
        original = row.request_event
        if not isinstance(original, dict) or not isinstance(row.project_resolution, dict):
            return None
        origin = row.project_resolution or original.get("project_resolution") or {}
        try:
            # STARTED carries a copy of the first request. Older rows can use its addressed invocation instead.
            if original and (original.get("invocation_id") != row.invocation_id or original.get("project_id") != row.project_id):
                return None
            if not original and row.invocation_id and not (origin.get("registration_root")
                    and origin.get("registration_store_id") and (isinstance(origin.get("registration_created"), bool)
                    or origin.get("creator_invocation") == row.invocation_id)):
                original = read_invocation(data_root, row.invocation_id, lambda _root, event: event)
                if (not original or original.get("state") != "started" or original.get("run_id") != row.run_id
                        or original.get("project_id") != row.project_id):
                    return None
                origin = origin or original.get("project_resolution") or {}
            if origin and registration_engine(origin) != registration_engine(row):
                return None
            if origin.get("registration_store_id") and origin["registration_store_id"] != store_id:
                return None
            folder = origin.get("registration_root") if origin.get("registration_store_id") else None
            bound = isinstance(folder, str) and bool(folder)
            if not bound and original:
                body = request_body(data_root, original)
                if not isinstance(body, dict):
                    return None
                scope = body.get("scope")
                if isinstance(scope, dict) and scope.get("kind") == "project" and not scope.get("ephemeral"):
                    folder = scope.get("root")
        except Exception:
            return None
        if not isinstance(folder, str) or not folder:
            continue
        roots.add(recorded_workspace_key(folder))  # a recorded root may spell the same folder in another case
        if row.registration_outcome not in ("", "kept"):
            continue  # an earlier release (or confirmed absence) ended the old authority
        created = origin.get("registration_created")
        creator = created is None and row.invocation_id and origin.get("creator_invocation") == row.invocation_id
        legacy_owner = created is None and original and original.get("project_owned") is True
        # Only the registration's own receipt binds its creator to a store and a root. A handshake or run receipt,
        # the engine's current list or a local respelling cannot.
        if bound and (created is True or creator or legacy_owner):
            created_roots.add(folder)
    return roots, created_roots


def _creator_root(recorded: Optional[Tuple[set, set]]) -> str:
    """The one root the creators' receipts name, exactly: the address of the walk's bound read and release ("" for
    none or more than one, which keeps the registration)."""
    return next(iter(recorded[1])) if recorded is not None and len(recorded[1]) == 1 else ""


def _hold(run, project, address, recorded, rows, engine, store_id, tasks, *, pending, workspace_continuable, census, ownership, kind):
    """Outside the route lock: prove the addressed registration and the end of its task lines."""
    from ouroboros.delegate_registration_policy import observe_continuable, recorded_workspace_key
    from ouroboros.execution_domain import same_engine
    from ouroboros.owner_keep import OWNER_KEEP, is_kept
    from ouroboros.subagent_worktrees import _task_proven_over

    if not store_id or any(str(row.daemon_store_id or "") != store_id or not same_engine(engine, row) for row in rows):
        return "held", "store_unproven"
    if recorded is None:
        return "held", "custody_unreadable"
    # Uses, receipt and listing must name the same recorded folder (case variants compare equal); another root is kept unasked.
    named = recorded[0] | ({recorded_workspace_key(address)} if address else set())
    if named and named != {recorded_workspace_key(str(project.get("root") or ""))}:
        return "held", "root_mismatch"
    if not address or not _minted(address, run.root):
        return "held", "ownership_unproven"
    if pending:
        return kind, "run_unsettled"
    if not tasks:
        return "held", "ownership_unproven"
    if any(is_kept(run.root, task) for task in tasks):
        return kind, OWNER_KEEP
    if any(not _task_proven_over(task, run.root, run.live) for task in tasks):
        return kind, "task_not_proven_over"
    if census is None:
        return "held", "census_unknown"
    if workspace_continuable or any(observe_continuable(run.root, row, census, ownership, reprove=True) for row in rows):
        return kind, "continuable"
    return None


class _CheckpointUnconfirmed(RuntimeError):
    """Only the next durable read can say which walk record survived."""


@contextmanager
def _checkpoint_write():
    try:
        yield
    except store.StoreError as exc:
        if getattr(exc, "rollback_confirmed", getattr(exc.__cause__, "rollback_confirmed", None)) is False:
            raise _CheckpointUnconfirmed from exc
        raise


def _intend(run: Any, record: Dict[str, Any], pending: Dict[str, Any]) -> None:
    """Save the pending release's addressed answer before changing the pass's copy."""
    from ouroboros.maintenance_retirement import JOB
    with _checkpoint_write():
        maintenance_jobs.record(run.root, JOB, **{WALK: {**record, "pending": pending}})
    record["pending"] = pending


def _mapped(step: Any, *, repeat: bool = False, sending: bool = True) -> Any:
    """One step of the walk's bound release (``mark_release`` under the workspace lock, ``send_release`` after it),
    its refusals read as the walk's outcomes."""
    from ouroboros.delegate_registration_policy import REMOVAL_CONFLICTS
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        return step()
    except ClaudexorUnavailable as exc:
        if exc.status_code == 409 and exc.code in REMOVAL_CONFLICTS:
            return "kept", exc.code
        if exc.status_code == 409 and exc.code == "store_mismatch":
            # Another store's refusal settles a first request only; a repeat's answer belongs to the store
            # that took it, and its intent waits for that store's return.
            return ("unknown", "store_changed") if repeat else ("held", exc.code)
        if exc.status_code == 409 and exc.code == "project_root_mismatch":
            return "held", exc.code
        return "unknown", exc.code
    except Exception as exc:  # includes transport TimeoutError after the intent, distinct from a busy local lock
        if not sending:
            raise  # a local write failure is not an unknown network answer
        return "unknown", str(exc)


def _conditional(pending: Any) -> bool:
    """Whether a saved intent proves its first request was the conditional bound release: ``_intend`` wrote ``shared``
    with the whole address before anything left. An older walk's id-only DELETE, or an intent without that address,
    proves nothing about what was sent: it is read, never sent again."""
    return (isinstance(pending, dict) and pending.get("shared") is True
            and all(isinstance(pending.get(key), str) and pending[key] for key in ("project_id", "store_id", "root")))


def _repeats(record: Dict[str, Any], project: Dict[str, Any], facts: dict, lane: str) -> bool:
    """Whether the walk's own unanswered release may go again: its ``historical`` mark and a saved intent that proves a
    bound release of exactly this store, id and root. The mark alone proves nothing; anything else is only read."""
    pending = record.get("pending")
    return (lane == "historical" and _conditional(pending) and pending["project_id"] == str(project["id"])
            and pending["root"] == str(project["root"]) and pending["store_id"] == facts.get("daemon_store_id")
            and pending.get("engine_ref") == facts.get("engine_ref"))


def _answered(pending: Dict[str, Any]) -> Optional[Tuple[str, Any]]:
    """The definite answer a saved intent holds, its bound receipt (``None``: none; the earlier id-only protocol saved
    none), whatever the engine serves now."""
    from ouroboros.gateways.claudexor_maintenance import registration_receipt_matches

    observed = pending.get("outcome")
    states = {"removed": "released", "absent": "absent", "gone_after_unknown": "absent"}
    if (isinstance(observed, list) and len(observed) == 2 and isinstance(observed[0], str) and observed[0] in states
            and registration_receipt_matches(observed[1], str(pending.get("project_id") or ""), pending.get("store_id"),
                                             pending.get("root"), (states[observed[0]],))):
        return observed[0], observed[1]
    return None


def _retire(run: Any, record: Dict[str, Any], engine: Any, facts: dict, project: Dict[str, Any]) -> Tuple[str, Any]:
    """A bound release's own answer ends it; other outcomes leave its saved intent open and end this pass."""
    from ouroboros.delegate_custody_current import removal_status

    outcome = _attempt(run, record, engine, facts, project)
    if outcome[0] == "unknown":
        return outcome
    lane, _ = removal_status(run.root, str(project["id"]), facts)
    return ("unknown", outcome[1]) if _repeats(record, project, facts, lane) else outcome


_UNREAD = object()  # ``_decide``: the binding's addressed read has not been made yet


def _attempt(run: Any, record: Dict[str, Any], engine: Any, facts: dict, project: Dict[str, Any]) -> Tuple[str, Any]:
    """The project lock spans the attempt; task proofs, body reads and engine comparisons leave the route free.
    The last route hold rechecks their addresses and revisions before marking; Keep spans the send."""
    from ouroboros.delegate_custody_current import (
        flush_outbox, registration_membership_changed, registration_observation, registration_owner_matches,
        registration_run_stamps, registration_unchanged, removal_status,
    )
    from ouroboros.delegate_custody_usage import (
        LockRefused, project_preparing, project_retirement_lock, registration_lock_acquired,
    )
    from ouroboros.delegate_registration_policy import registration_hold_after_movement
    from ouroboros.delegate_workspace_hold import (
        MOVED, ROUNDS, Bodies, FolderView, HistoricalWindow, ask_folders, judged, matched, unasked, workspace_lock,
    )
    from ouroboros.execution_domain import may_share_registration
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.claudexor_maintenance import bound_registration_supported
    from ouroboros.owner_keep import OWNER_KEEP
    from ouroboros.task_store import signatures

    project_id = str(project["id"])
    store_id = facts.get("daemon_store_id", "")
    if not store_id:
        return "held", "store_unproven"
    answers: Dict[Any, bool] = {}
    classifications: Dict[Any, str] = {}
    bodies, durable = Bodies(shared=False), set()  # history never fills the shared cache
    binding: Any = _UNREAD
    try:
        prior = registration_run_stamps(run.root, project_id)
        with registration_lock_acquired(project_retirement_lock(run.root, project_id, engine=engine)) as taken:
            if not taken:
                return "busy", "project_lock"
            if engine_facts(engine) != facts:
                return "held", "store_changed"
            lane, _ = removal_status(run.root, project_id, facts)
            if lane == "custody_kept":
                return "kept", PROJECT_HAS_THREADS
            if lane and lane not in _WALK_LANES:
                return "held", "engine_unanswered"
            named, requests, owed, stamp = registration_observation(run.root, project_id, facts)
            now = [row for row in named.values() if may_share_registration(row, facts)]
            direct_tasks = {task for row in now for task in (row.task_id, row.root_task_id) if task}
            waiting = direct_tasks.intersection(record["waiting"])
            bound = bool(now) and all(row.daemon_store_id == store_id for row in now)
            window = HistoricalWindow(project_id)
            if bound and not waiting:
                owned = any(row.project_owned for row in now)
                if not owned and any(row.project_persistent for row in now):
                    return "held", "persistent"
                if owned or owed:
                    return "held", "custody_owned"
            if registration_membership_changed(prior, stamp, (row.run_id for row in now)):
                if waiting:
                    return "deferred", sorted(waiting)
                return ("workspace_wait" if project_id in (record.get("deferred") or {}) else "held"), "custody_changed"
            if not bound:
                return "held", "store_unproven"
            recorded = _recorded_roots(run.root, now, store_id)
            address = _creator_root(recorded)
            direct_pending = any(may_share_registration(row, facts) for row in requests) or any(
                not row.settled for row in now)
            creator = next((row.run_id for row in now if registration_owner_matches(row, project_id, facts, address)), "")
            ordinary = address and (creator or (owed or {}).get("registration_root") == address)
            view = FolderView(run.root, project_id, address, facts, window=window, bodies=bodies, durable=durable)
            for _ in range(ROUNDS + 1):
                view.live_task_ids = run.census()
                try:
                    view.observe()
                    with registration_lock_acquired(workspace_lock(run.root, facts)) as taken, store.acquisition_budget(0):
                        if not taken:
                            return "busy", "project_lock"
                        uses = view.final()
                        preparing = project_preparing(run.root, project_id, facts)
                except ValueError:
                    return "workspace_wait", "custody_unreadable"
                if bodies.cold or uses is MOVED:
                    bodies.read(run.root)
                    continue
                missing = uses is not None and unasked(uses, answers)
                if not missing:
                    direct, related = {}, {}
                    census = run.census()
                    live, workspace_tasks = (True, set()) if uses is None else judged(
                        run.root, uses, answers, live_task_ids=census, historical=True, ownership=related)
                    tasks = direct_tasks | workspace_tasks
                    if linked := tasks.intersection(record["waiting"]):
                        return "deferred", sorted(linked)
                    task_stamps = signatures(run.root, tasks)
                    # End the walk on a task-line hold only after ruling out every other project's folder use.
                    kind = "workspace_wait" if (live or workspace_tasks or window.remembered or window.more
                                                or window.order_gap) else "held"
                    if held := _hold(run, project, address, recorded, now, engine, store_id, tasks, census=census,
                                     ownership=direct, pending=preparing or direct_pending or (live and not workspace_tasks),
                                     kind=kind, workspace_continuable=live and bool(workspace_tasks)):
                        if held[0] == "held" and not registration_unchanged(run.root, project_id, facts, stamp):
                            break  # a proof from the first read (a start closed since): reread direct users
                        if held[0] != "held" and uses is not None and (window.more or window.order_gap):
                            window.confirm(uses, classifications)  # the wait still reads on, a page per pass
                            if not window.unconfirmed:
                                window.advance(run.root)
                        return held
                    if binding is not _UNREAD:
                        basis = workspace_use_basis(uses)
                        with registration_gates(run.root, tasks, direct, related) as (why, _, free_line):
                            if why:
                                return (kind if why == OWNER_KEEP else "busy"), why
                            lock = workspace_lock(run.root, facts, timeout_sec=0)
                            with registration_lock_acquired(lock) as taken, store.acquisition_budget(0):
                                if not taken:
                                    return "workspace_wait", "workspace_busy"
                                final = view.final()
                                if final is None:
                                    return "workspace_wait", "run_unsettled"
                                if final is MOVED or bodies.cold or workspace_use_basis(final) != basis:
                                    continue
                                if not registration_unchanged(run.root, project_id, facts, stamp):
                                    break  # reread direct users after both final gates have gone
                                if project_preparing(run.root, project_id, facts):
                                    return kind, "run_unsettled"
                                if removal_status(run.root, project_id, facts)[0] != lane:
                                    return "held", "engine_unanswered"
                                # A document changed, not necessarily its Continue or Keep authority.
                                if any(moved_ownership(run.root, {
                                    **{task: task_stamps.get(task) for task in direct_tasks}, **direct}, {
                                    **{task: task_stamps.get(task) for task in workspace_tasks}, **related})):
                                    continue  # re-prove ownership after leaving both final gates
                                window.confirm(final, classifications)
                                decided = _decide(run, record, engine, facts, project_id, address, binding, lane, window)
                            free_line()
                            if isinstance(decided, tuple):
                                return decided
                            if "answered" in decided:
                                flush_outbox(run.root)
                                return decided["answered"]
                            outcome = _mapped(lambda: send_release(run.root, engine, project_id, facts,
                                registration_root=address, lane="historical", pending=decided["pending"]),
                                repeat=lane in _WALK_LANES)
                            if outcome[0] in ("removed", "absent", "gone_after_unknown"):
                                _intend(run, record, {**record["pending"], "outcome": list(outcome)})
                                _finish_removal(run, project_id, facts, address)
                            return outcome
                if binding is _UNREAD:
                    try:
                        binding = (engine.bound_registration(project_id, store_id, address)
                                   if bound_registration_supported(engine) else None)
                    except ClaudexorUnavailable as exc:
                        binding = exc
                if missing:
                    verdicts = {}
                    ask_folders(engine, project_id, address, facts, uses, answers, exhaustive=True,
                                classifications=verdicts)
                    classifications.update(verdicts)
                    if ordinary:
                        if not matched(run.root, project_id, address, facts, verdicts, creator_run_id=creator):
                            return "workspace_wait", "custody_unreadable"
                    else:
                        window.remember(run.root, verdicts, durable)
            else:
                return "workspace_wait", "run_unsettled"
            return registration_hold_after_movement(run.root, project_id, facts, now)
    except (store.StoreError, TimeoutError) as exc:
        if (record.get("pending") or {}).get("project_id") == project_id:
            return "unknown", "custody_unreadable"  # saved intent, possible effect: reconcile first
        return "workspace_wait", REGISTRATION_STORE_BUSY if registration_store_busy(exc) else "custody_unreadable"
    except LockRefused:  # a lock the system refused: nothing was sent, and never a busy one
        return "held", "project_lock_refused"


def _decide(run, record, engine, facts, project_id, address, binding, lane, window):
    """Under the final route hold: settle a definite answer, checkpoint a proved page or mark the bound release."""
    from ouroboros.delegate_registration_policy import ANSWERED_BY_OWN_STORE, mark_release, removal_answered
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.maintenance_retirement import JOB
    repeat = lane in _WALK_LANES
    if engine_facts(engine) != facts:
        return "held", "store_changed"
    if binding is None:
        return "held", "registration_unproven"
    if isinstance(binding, ClaudexorUnavailable):
        if repeat and binding.status_code == 409 and binding.code in ANSWERED_BY_OWN_STORE:
            removal_answered(run.root, project_id, facts, address, "")  # its own store's answer
            return {"answered": ("held", binding.code)}
        if repeat and binding.status_code == 409 and binding.code == "store_mismatch":
            return "unknown", "store_changed"  # another base answers nothing: the intent waits
        return "held", binding.code
    if binding["state"] == "absent":  # invalidate earlier admissions that saw this id
        removal_answered(run.root, project_id, facts, address, "")
        return {"answered": ("gone_after_unknown" if repeat else "absent", binding)}
    if repeat and not _repeats(record, {"id": project_id, "root": address}, facts, lane):
        return "held", "engine_unanswered"  # an older release, or one no saved intent proves: only read
    if window.unconfirmed:
        return "workspace_wait", "workspace_unconfirmed"
    if window.order_gap or window.more:
        reason = "workspace_order_unproven" if window.order_gap else "workspace_observations_pending"
        return "workspace_wait", reason if window.advance(run.root) else "workspace_unconfirmed"
    intent = {"project_id": project_id, "root": address, "store_id": facts["daemon_store_id"], "shared": True,
              **({"engine_ref": facts["engine_ref"]} if "engine_ref" in facts else {})}
    with _checkpoint_write():
        marked = _mapped(lambda: mark_release(run.root, engine, project_id, facts, registration_root=binding["root"],
            lane="historical", offered=True, checkpoint=lambda txn: maintenance_jobs.record_in(
                txn, JOB, **{WALK: {**record, "pending": intent}})), repeat=repeat, sending=False)
    if isinstance(marked[0], str):  # refused before anything left: the walk's outcome
        if marked[0] == "unknown" and (record.get("pending") or {}).get("project_id") != project_id:
            return "workspace_wait", "store_changed" if marked[1] == "registration_store_changed" else marked[1]
        return marked
    if marked[0] == ("held", REGISTRATION_STORE_BUSY):
        return "workspace_wait", REGISTRATION_STORE_BUSY
    if marked[0] is not None:  # nothing to send (an engine that cannot bind the release)
        return marked[0]
    record["pending"] = intent
    return {"pending": marked[1]}


def _apply(run: Any, record: Dict[str, Any], project: Dict[str, Any], outcome: Tuple[str, Any], *,
           main: bool) -> bool:
    """Record one outcome; False ends this pass at the project (its answer is owed to the next one)."""
    project_id = str(project["id"])
    kind, detail = outcome
    retry = record.get("retry") if isinstance(record.get("retry"), dict) else {}
    if kind == "unknown":  # the intent stays until a definite answer: a readback, or the same release repeated
        run.hold("historical_release_unanswered")
        return False
    if kind == "workspace_wait":
        run.hold(detail)
        # No session wait to intersect; revisit directly next pass, without restarting the rest of the list.
        record.setdefault("deferred", {})[project_id] = []
        record.setdefault("deferred_roots", {})[project_id] = str(project.get("root") or "")
        record.setdefault("workspace_waits", {})[project_id] = detail
        if main:
            record["project_cursor"] = project_id
        return True
    if kind == "busy":
        if project_id in (record.get("deferred") or {}):
            run.hold(detail)  # an open comparison is not discharged by the local lock budget
            return False
        attempts = (int(retry.get("attempts") or 0) if retry.get("project_id") == project_id else 0) + 1
        record["retry"] = {"project_id": project_id, "attempts": attempts}
        if attempts < _BUSY_LIMIT:
            return False  # nothing was sent
        kind, detail = "held", "busy"
    prior, record = record, dict(record)
    observed = None
    if retry.get("project_id") == project_id:
        record.pop("retry", None)
    intent = record.get("pending", {})
    if intent.get("project_id") == project_id:
        record.pop("pending", None)
        intent = {key: value for key, value in intent.items() if key not in ("outcome", "shared")}
    else:
        intent = {}
    deferred = record["deferred"] = dict(record.get("deferred") or {})
    roots = record["deferred_roots"] = dict(record.get("deferred_roots") or {})
    waits = record["workspace_waits"] = dict(record.get("workspace_waits") or {})
    waits.pop(project_id, None)
    if kind == "deferred":
        deferred[project_id] = detail
        roots[project_id] = str(project.get("root") or "")
    else:
        deferred.pop(project_id, None)
        roots.pop(project_id, None)
        counts = record["registrations"] = dict(record["registrations"])
        counts["candidates"] = int(counts.get("candidates") or 0) + 1
        if kind in ("removed", "absent", "gone_after_unknown"):
            counts[kind] = int(counts.get(kind) or 0) + 1
            if kind == "removed":
                record["removed_ids"] = [*(record.get("removed_ids") or []), project_id]
        else:
            name = "kept" if kind == "kept" else "held"
            bucket = counts[name] = dict(counts.get(name) or {})
            bucket[detail] = int(bucket.get(detail) or 0) + 1
        observed = {"historical_registration": {
            "project_id": project_id, "root": str(project.get("root") or ""), "outcome": kind,
            **({"intent": intent} if intent else {}),
            **({"receipt": detail} if isinstance(detail, dict) else {"code": detail} if detail else {})}}
    if main:
        record["project_cursor"] = project_id
    if kind != "deferred" and not _close_windows(run, record, [project_id]):
        return False
    prior.clear()
    prior.update(record)
    if observed:
        run.report["observed"].append(observed)
    return True


def _close_windows(run, record, project_ids) -> bool:
    """End these windows with ``record``, the decision that ends them. False: an ordinary duty could not keep a match
    of theirs; nothing ended or was recorded, and the next pass decides again."""
    from ouroboros.maintenance_retirement import JOB
    with _checkpoint_write():
        closed = close_windows(run.root, project_ids,
                               lambda txn: maintenance_jobs.record_in(txn, JOB, **{WALK: record}))
    if not closed:
        run.hold("custody_unreadable")
    return closed


def _finish_removal(run, project_id, facts, folder):
    from ouroboros.delegate_custody_current import flush_outbox, removal_status
    from ouroboros.delegate_registration_policy import removal_answered

    lane, _ = removal_status(run.root, project_id, facts)
    removal_answered(run.root, project_id, facts, folder, "" if lane in _WALK_LANES else None)
    flush_outbox(run.root)


def _reconcile(run: Any, record: Dict[str, Any], listing: Dict[str, Dict[str, Any]], engine: Any, listed_by: dict) -> bool:
    """Read back an unanswered request in the same store; a listed project never proves non-execution. Absent ends
    it as gone after an unknown request and a confirmed 409 (a dead binding) as held. Only a ``shared`` intent goes
    again, through ``_retire`` and from its saved address, and only while the served base is the one that took it
    and the engine offers the bound operations: otherwise, like an unread one, it waits for the next pass, its
    cursor and ``done_at`` with it. An older intent is only read: present or unreadable, it ends as held."""
    pending = record.get("pending") if isinstance(record.get("pending"), dict) else None
    if not pending:
        return True
    project_id = str(pending.get("project_id") or "")
    main = project_id not in (record.get("deferred") or {})
    conditional = _conditional(pending)
    project = ({"id": project_id, "root": str(pending["root"])} if conditional  # the address it saved, not the list's
               else listing.get(project_id) or {"id": project_id, "root": str(pending.get("root") or "")})
    from ouroboros.delegate_custody_current import flush_outbox, mark_removal, removal_status
    from ouroboros.delegate_custody_usage import project_retirement_lock
    from ouroboros.delegate_registration_policy import ANSWERED_BY_OWN_STORE, removal_answered
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.claudexor_maintenance import bound_registration_supported

    store_id, folder = pending.get("store_id"), pending.get("root")
    original = {"daemon_store_id": store_id if isinstance(store_id, str) else "",
                **({"engine_ref": pending["engine_ref"]} if "engine_ref" in pending else {})}
    with project_retirement_lock(run.root, project_id, engine=original):
        same = bool(pending.get("project_id") == project_id and original["daemon_store_id"]
                    and original == listed_by == engine_facts(engine))
        answer = _answered(pending)
        why, present = "store_changed", None  # present: what a bound read answered (None: none could be asked)
        if same and answer is None:
            why = "engine_unanswered"
            try:
                if folder and bound_registration_supported(engine):
                    reply = engine.bound_registration(project_id, original["daemon_store_id"], folder)
                    present = reply["state"] != "absent"
                    if not present:
                        answer = ("gone_after_unknown", reply)
                        _intend(run, record, {**pending, "outcome": list(answer)})
            except ClaudexorUnavailable as exc:
                if exc.status_code == 409 and exc.code == "store_mismatch":
                    return _apply(run, record, project, ("unknown", "store_changed"), main=main)  # another base: no answer
                if not (exc.status_code == 409 and exc.code in ANSWERED_BY_OWN_STORE):  # unread: read again next pass
                    return _apply(run, record, project, ("unknown", exc.code), main=main)
                removal_answered(run.root, project_id, original, folder, "")  # its own store: dead for the first request too
                flush_outbox(run.root)
                return _apply(run, record, project, ("held", "root_changed"), main=main)
        if answer is not None:
            _finish_removal(run, project_id, original, folder)
            return _apply(run, record, project, answer, main=main)
        if conditional and present is None:  # no addressed answer: its base or the bound operations are away
            return _apply(run, record, project, ("unknown", why), main=main)
        # Carry the older walk’s unresolved intent beyond its one-shot summary, as the lane that is only read.
        lane, _ = removal_status(run.root, project_id, original)
        if lane == "historical_walk" or (lane == "store_unproven" and not store_id):
            mark_removal(run.root, project_id, original, "historical_walk")
        if not conditional:
            return _apply(run, record, project, ("held", why), main=main)
    # Still present: the same bound release again, only after the same proofs under the same locks.
    return _apply(run, record, project, _retire(run, record, engine, listed_by, project), main=main)


def _reconcile_saved(run: Any, record: Dict[str, Any]) -> bool:
    """Read a conditional intent by its saved address before discovery; only a possible repeat observes custody.
    An older id-only intent still needs the listing. A hold cannot settle a conditional intent or resume discovery."""
    if not _conditional(record.get("pending")):
        return True
    if run.stopped or run.stop():
        run.stopped = True
        return False
    if run.census() is None:
        return False  # no task can be proven over now: the read waits for the next pass
    engine = run.engine()
    if engine is None:
        run.hold("historical_engine_unavailable")
        return False
    reconciled = _reconcile(run, record, {}, engine, engine_facts(engine))
    return reconciled and not record.get("pending")


def _settled(record: Dict[str, Any]) -> bool:
    """A finished walk with no work this pass can read: nothing unresolved, and every deferred project still
    waits for its sessions (the saved release below may settle the last open work mid-pass)."""
    return bool(record.get("done_at") and not (record.get("pending") or record.get("removed_ids")) and all(
        set(tasks) & set(record["waiting"]) for tasks in (record.get("deferred") or {}).values()))


def _finish_discovery(run, record):
    finished = {**record, "done_at": utc_now_iso()}  # it owes only its deferred candidates: the other windows end
    if _close_windows(run, finished, open_windows(run.root) - (record.get("deferred") or {}).keys()):
        record.update(finished)  # with no window to close, the maintenance pass's final save owns this checkpoint


def _registrations(run: Any, record: Dict[str, Any]) -> None:
    from ouroboros.delegate_custody_current import registration_project_ids

    if isinstance(record.get("pending"), dict) and not _reconcile_saved(run, record):
        return
    if _settled(record):  # every deferred project still waits; no further custody or list read
        return
    discover = not record.get("done_at")
    project_ids = registration_project_ids(run.root) if discover else set()
    if not (project_ids or record.get("pending") or record.get("deferred") or record.get("removed_ids")):
        _finish_discovery(run, record)
        return
    if run.stopped or run.stop():
        run.stopped = True
        return
    if run.census() is None:
        return  # no task can be proven over now
    engine = run.engine()
    reader = getattr(engine, "project_registrations", None)
    if engine is None:
        run.hold("historical_engine_unavailable")
        return
    listed_by = engine_facts(engine)
    waiting = set(record["waiting"])
    deferred = sorted(pid for pid, tasks in (record.get("deferred") or {}).items() if not set(tasks) & waiting)
    roots = record.get("deferred_roots") or {}
    listing = {}
    if discover or record.get("pending") or any(not roots.get(pid) for pid in deferred):
        try:
            listing = {str(row["id"]): row for row in reader()}
        except Exception:  # unreadable or malformed: it proves no project's absence
            run.hold("historical_projects_unread")
            log.info("The historical walk could not read the engine's projects", exc_info=True)
            return
    record.setdefault("registrations", {"candidates": 0, "removed": 0, "absent": 0, "kept": {}, "held": {}})
    if listed_by != engine_facts(engine):
        run.hold("historical_projects_unread")
        return
    if not _reconcile(run, record, listing, engine, listed_by):
        return
    for project_id in deferred:
        if run.stop():
            run.stopped = True
            return
        if (root := roots.get(project_id)):
            project = {"id": project_id, "root": root}
        else:
            project = listing.get(project_id)  # a checkpoint written by an older body had only the id
        outcome = ("held", "not_listed") if project is None else _retire(run, record, engine, listed_by, project)
        if not _apply(run, record, project or {"id": project_id}, outcome, main=False):
            return
    if discover:
        cursor = str(record.get("project_cursor") or "")
        for project_id in sorted(pid for pid in listing if pid > cursor and pid in project_ids):
            if run.stop():
                run.stopped = True
                return
            if not _apply(run, record, listing[project_id],
                          _retire(run, record, engine, listed_by, listing[project_id]), main=True):
                return
        _finish_discovery(run, record)
    _readback(run, record, reader)


def _readback(run: Any, record: Dict[str, Any], reader: Any) -> None:
    """Read the list once more after this pass removed something: a removal still listed is counted, never hidden."""
    removed = record.get("removed_ids") or []
    if not removed:
        return
    try:
        listed = {str(row["id"]) for row in reader()}
    except Exception:
        run.hold("historical_projects_unread")
        return  # the next pass reads it back
    counts = record["registrations"]
    counts["listed_after_removal"] = int(counts.get("listed_after_removal") or 0) + sum(
        1 for project_id in removed if project_id in listed)
    record.pop("removed_ids", None)


# ---- the receipt ---------------------------------------------------------------------------------------------


def _number(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}" + ("" if count == 1 else "s")


_REASONS = {"ownership_unproven": "Ouroboros could not prove it registered them",
            "registration_unproven": "the engine cannot confirm their registration",
            "store_unproven": "their runs are not bound to this engine store",
            "root_mismatch": "their recorded folder differs from the engine's",
            "root_changed": "their folder changed after a lost answer", "store_changed": "the engine store changed",
            "custody_unreadable": "their run records could not be read",
            "persistent": "they are your own projects", "owner_keep": "you keep their tasks",
            "task_not_proven_over": "their tasks are not proven over", "run_unsettled": "a run of theirs is not settled",
            "continuable": "their work can still be continued", "custody_changed": "their registration's users changed",
            "custody_recheck": "a run record changed and needs checking again",
            "census_unknown": "the task queue could not be read", "engine_unanswered": "their removal is unconfirmed",
            "busy": "their tasks stayed busy", "project_lock_refused": "the system refused their registration lock",
            "custody_owned": "the ordinary cleanup still owns them",
            "project_has_threads": "they still hold sessions", "project_has_active_run": "a run is active there",
            "workspace_observations_pending": "more workspace uses need checking",
            "workspace_order_unproven": "more earlier starts without a recorded order need checking",
            "workspace_unconfirmed": "the engine has not confirmed a workspace's identity",
            "workspace_busy": "an overlapping start or release is using the workspace lock",
            "registration_unconfirmed": "an earlier release still holds the binding",
            "registration_store_busy": "the local store is busy"}


def _why(buckets: Dict[str, Any]) -> str:
    return ", ".join(f"{n:,} because {_REASONS.get(code, f'of {code}')}" for code, n in sorted(buckets.items()) if n)


def receipt(record: Dict[str, Any]) -> str:
    """The owner's one message about the finished walk; ``""`` when it met nothing to tell."""
    threads = record.get("threads") if isinstance(record.get("threads"), dict) else {}
    regs = record.get("registrations") if isinstance(record.get("registrations"), dict) else {}
    accepted, waiting = _number(threads.get("accepted")), len(record.get("waiting") or [])
    held = sum(1 for task in record.get("task_holds") or {} if task not in (record.get("waiting") or []))
    removed, absent = _number(regs.get("removed")), _number(regs.get("absent"))
    lost = _number(regs.get("gone_after_unknown"))
    deferred = list((record.get("deferred") or {}).values())
    session_waits = sum(bool(tasks) for tasks in deferred)
    workspace_waits = len(deferred) - session_waits
    kept = {code: _number(n) for code, n in (regs.get("kept") or {}).items()}
    stays = {code: _number(n) for code, n in (regs.get("held") or {}).items()}
    unconfirmed = stays.pop("not_listed", 0)  # presence was never confirmed: no retention is claimed for it
    clauses = []
    if accepted:
        clauses.append(f"{_plural(accepted, 'finished reviewer session')} {'was' if accepted == 1 else 'were'} archived "
                       "in their tasks, verified and released by the engine; the archive stays readable, but those "
                       "reviewers' native session memory cannot be resumed")
    if waiting:
        clauses.append(f"{_plural(waiting, 'task')} with sessions {'waits' if waiting == 1 else 'wait'} for work that is "
                       f"not over and {'is' if waiting == 1 else 'are'} released when it ends")
    if held:
        clauses.append(f"sessions of {_plural(held, 'task')} stay as they are (kept, incomplete or unprovable; "
                       "their reasons are on each task)")
    if removed:
        clauses.append(f"{_plural(removed, 'engine project')} Ouroboros had registered for its own temporary folders "
                       f"{'was' if removed == 1 else 'were'} removed through the engine, which kept their artifacts")
    if absent:
        clauses.append(f"{_plural(absent, 'such project')} {'was' if absent == 1 else 'were'} already gone")
    if lost:
        clauses.append(f"{_plural(lost, 'project')} disappeared after a request whose answer was lost, so whether "
                       "that request removed it is unknown")
    if session_waits:
        clauses.append(f"{_plural(session_waits, 'project')} {'waits' if session_waits == 1 else 'wait'} until its sessions' "
                       "release settles and is not cleaned up yet")
    if workspace_waits:
        reasons: Dict[str, int] = {}
        for code in (record.get("workspace_waits") or {}).values():
            reasons[code] = reasons.get(code, 0) + 1
        extra = f" ({_why(reasons)})" if reasons else ""
        clauses.append(f"{_plural(workspace_waits, 'project')} still {'waits' if workspace_waits == 1 else 'wait'} "
                       f"for workspace-use checks{extra}")
    if sum(kept.values()):
        clauses.append(f"the engine kept {_plural(sum(kept.values()), 'project')} ({_why(kept)})")
    if sum(stays.values()):
        clauses.append(f"{_plural(sum(stays.values()), 'project')} stay registered ({_why(stays)})")
    if unconfirmed:
        clauses.append(f"the registrations of {_plural(unconfirmed, 'project')} could not be confirmed")
    if _number(regs.get("listed_after_removal")):
        clauses.append(f"{_plural(regs['listed_after_removal'], 'removed project')} still appeared in the engine's list")
    if not clauses:
        return ""
    return "One-time cleanup of earlier reviewer sessions and engine projects: " + "; ".join(clauses) + "."


def deliver_receipt(root: Any) -> None:
    """After a maintenance child run (``MaintenanceChild._run``, never after Stop or Panic): the finished walk's
    receipt in the owner's chat, once, never raising (``delegate_result_taken.deliver_receipt``'s rule; each send
    site names its own notice type): nothing is sent while no owner chat is bound or the dialogue cannot answer,
    and a walk that met nothing says nothing."""
    try:
        from ouroboros.maintenance_retirement import JOB
        from ouroboros.notice_receipts import recorded
        from supervisor import message_bus
        from supervisor.state import control_value, load_state

        record = (maintenance_jobs.job(root, JOB) or {}).get(WALK)
        text = receipt(record) if isinstance(record, dict) and record.get("done_at") else ""
        known, owner_chat = control_value(load_state(), "owner_chat_id") if text else (False, None)
        if known and owner_chat and not recorded(root, int(owner_chat), NOTICE):
            message_bus.send_with_budget(int(owner_chat), text, role="system", system_type=NOTICE,
                                         require_write=True, ensure_record_boundary=True)
    except Exception:
        log.debug("The historical walk's receipt waits for a later maintenance child run", exc_info=True)
