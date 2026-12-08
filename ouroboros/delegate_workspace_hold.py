"""An execution workspace's hold on another project's temporary engine registration of its folder.

ARCHITECTURE §10 invariant 18: workspace use holds, never owns. A start for project P that runs its files in a folder
Q (``execution.workspaceRoot``) holds the release of a temporary registration X of another project while the engine
may name Q as X's folder: from P's preparation, before the engine has the command, through a START whose answer is
unknown, to its live run. A start in another folder R holds nothing. Only the engine tells them apart, in its own
domain: the addressed read of X (``GET /v2/projects/:id/registration`` bound by ``expectedStoreId`` and
``expectedRoot``, with ``candidate`` set to the folder exactly as the start sends it) answers ``candidateMatch``.
``same`` holds; ``different``, or X ``absent``, frees; anything else holds: ``unknown``, no field from an engine that
ignores the query, a refusal or a failed read. A folder equal to X's recorded root holds without a read. The host
never resolves a folder on its own filesystem, lists the engine's projects or registers a root to learn an address;
the answer decides this hold only, is never authority, permission or a route, and never rides a START.

One lock per engine route (``workspace_lock``) orders what meets here, each observation published durably before its
side lets the lock go: a preparation's hold (its folder and start written beside its process-held lock), a START's
claim, the owed duty of a temporary registration being created, and a bound release with the folder mark it sets
before it leaves and keeps until its answer (``FOLDER`` and X's exact recorded root). Its holds are short and local:
the engine is asked only once the lock went, except by the request that may create a registration, and no holder waits
for another lock (#4365). A release reads the holds, asks about each folder, then rereads under its last hold, asking
again about any use read after its question, and marks. A preparation publishes its hold under the hold that read the
unanswered releases, only once none of them may concern its folder: it asks outside the lock, waits for the lock of a
registration the engine does not rule out, and reads them again; a start's claim asks again. Whichever hold comes
first, the later one sees it.

A run that ended still holds through its task line's Continue and its task's Keep gate, found by addressed reads only:
the custody set, the live census, the recoverable handles, the registration's exact recorded root, and the uses its
owed duty keeps (``workspace_uses``, and one ``custody_registration_uses`` row per linked START), which last exactly as
long as that duty. Both sides write them under the lock: a START's claim names the duties alive on its engine
(``registration_links``) and its START_REQUESTED adds its invocation to each in the same commit; a duty's creation
records the live uses it observed before its possibly-creating request, under the one hold that writes the duty
(``creation_fence``); unable to observe, it sends nothing. Neither asks the engine; the release does, for each use it
finds, and gates the Keep of every related ended user. Each run the engine matched to the folder becomes one more uses
row (``matched``) unless a durable read finds it anyway, so that answer outlives the spelling it was asked about and the
passing reads that found it. An unreadable preparation note is recorded as unknown and holds that one registration. A use that ended before a registration existed never met it: its next
start prepares again.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os

log = logging.getLogger(__name__)

FOLDER = "workspace:"  # a removal mark keyed by a registration's exact recorded root while its release is unanswered
FREE = ("different", "absent")  # the only answers that free a folder; every other one holds it
UNKNOWN = "unknown"  # an owed duty's use no observation could name: it holds that registration
UNCONFIRMED = "The release of this folder's registration is still unconfirmed. Nothing was sent."


def request_workspace(body) -> str:
    """The execution folder a start body names, exactly as sent (``execution.workspaceRoot``); "" for none."""
    execution = body.get("execution") if isinstance(body, dict) else None
    root = execution.get("workspaceRoot") if isinstance(execution, dict) else None
    return root if isinstance(root, str) else ""


def start_workspace(body, execution_root="", thread_folder="") -> str:
    """The one fact of the folder a start's work runs in, as its preparation, its claim (``registration_workspace``)
    and every later reader take it: the body's ``execution.workspaceRoot``, else the recorded execution root (a
    private copy, a direct or in-place folder), else the folder of the thread it is bound to (the plan thread's copy,
    or the engine's ``thread.repoRoot``), which a thread turn's body never carries. The body is never changed."""
    return request_workspace(body) or str(execution_root or "") or str(thread_folder or "")


def workspace_lock(drive, engine):
    """The engine route's one lock over workspace holds, recorded starts' claims and registration releases. Every
    hold is short and local: nothing under it asks the engine or waits for another lock, except the request that may
    create a temporary registration and the duty it records (``creation_fence``). Its file names the function holding
    it."""
    from ouroboros.delegate_custody_usage import project_retirement_lock

    return project_retirement_lock(drive, FOLDER, engine=engine)


ARRIVALS_SEC = 20.0  # how long a start keeps asking about releases that keep arriving: the fence's own wait


def acquired(stack, lock, why):
    """Enter ``lock`` on ``stack`` before anything is sent: a busy acquisition refuses typed (a first start
    definitely never ran); a lock the system refuses does too, never as busy; a timeout of what runs under it later
    is that operation's own outcome."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        return stack.enter_context(lock)
    except TimeoutError as exc:
        refusal = ClaudexorUnavailable("registration_busy", f"{why}: {exc}. Nothing was sent.")
        refusal.registration_claim_refused = True
        raise refusal from exc
    except OSError as exc:
        refusal = ClaudexorUnavailable("registration_unconfirmed", f"{why}: {exc}. Nothing was sent.")
        refusal.registration_claim_refused = True
        raise refusal from exc


def folder_release(drive, registration_root, engine) -> str:
    """The registration whose bound release of this exact recorded root is unanswered on this engine ("": none)."""
    from ouroboros.delegate_custody_current import removal_status

    return removal_status(drive, FOLDER + registration_root, engine)[0] if registration_root else ""


def mark_folder_release(drive, registration_root, engine, project_id) -> None:
    """Set (``project_id``) or end ("") the folder mark of a bound release of this exact recorded root."""
    from ouroboros.delegate_custody_current import mark_removal

    mark_removal(drive, FOLDER + registration_root, engine, project_id)


def candidate_answer(gateway, project_id, store_id, registration_root, folder) -> str:
    """The engine's word on ``folder`` beside registration ``project_id`` bound by store and root: ``same``,
    ``different``, ``absent`` (no such registration now) or ``unknown`` (a failure is never a negation)."""
    return "same" if folder == registration_root else _bound_answer(gateway, project_id, store_id, registration_root, folder)


def _bound_answer(gateway, project_id, store_id, registration_root, folder) -> str:
    from ouroboros.gateways.claudexor_maintenance import bound_registration_supported, candidate_match

    try:
        if not (project_id and store_id and registration_root and folder and bound_registration_supported(gateway)):
            return "unknown"
        reply = gateway.bound_registration(project_id, store_id, registration_root, candidate=folder)
    except Exception:
        log.debug("The engine did not compare a workspace with registration %s", project_id, exc_info=True)
        return "unknown"
    return "absent" if reply["state"] == "absent" else candidate_match(reply)


def unanswered_releases(drive, engine) -> list:
    """``(recorded root, project id, store)`` of each bound release on this engine whose answer is still owed."""
    from ouroboros import store
    from ouroboros.delegate_custody_current import _REMOVALS
    from ouroboros.execution_domain import registration_engine

    route, store_id = registration_engine(engine)
    with store.open_store(drive, write=False) as txn:
        rows = txn.set_rows(_REMOVALS)
    return [(mark[len(FOLDER):], project_id, mark_store)
            for (mark, mark_route), marks in ((json.loads(group), marks) for group, marks in rows.items())
            if mark_route == route and mark.startswith(FOLDER)
            for mark_store, project_id in marks.items()
            if project_id and (not store_id or mark_store in (store_id, ""))]


def fence_refusal(drive, gateway, folder, engine) -> tuple:
    """Outside ``workspace_lock``: why a START's claim in ``folder`` is refused, ``(code, detail)``, else ``()``. Each
    unanswered release on its engine is asked about the folder; ``different`` or ``absent`` frees it. ``same`` or
    any other word waits for that registration's own lock (``_released``), then reads the mark again: gone, the claim
    goes on; still there, the engine is asked once more (its record may be gone, the release's answer lost), and only
    a word that still does not free it refuses ``registration_unconfirmed``. The lock not had in time is
    ``registration_busy``."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    for mark in unanswered_releases(drive, engine):
        if _answer(gateway, mark, folder) in FREE:
            continue
        try:
            _released(drive, engine, mark)
        except ClaudexorUnavailable as refusal:
            return refusal.code, str(refusal)
        if mark in unanswered_releases(drive, engine) and _answer(gateway, mark, folder, recheck=True) not in FREE:
            return "registration_unconfirmed", UNCONFIRMED
    return ()


def prepare_workspace_use(drive, gateway, folder, engine, invocation_id, preparation) -> None:
    """Hold ``folder`` for a start being prepared; the hold ends with ``preparation``, after the START row took it
    over. Each hold of ``workspace_lock`` reads the unanswered releases on its engine, locally: none, or only ones
    answered free for this folder, and the same hold publishes the preparation. Otherwise no preparation: once the
    lock went the engine is asked about the folder beside each release not yet answered, and ``same`` or any other
    word waits for that registration's own lock outside the fence and asks once more on the next round
    (``_released``): a word that still does not free it is ``registration_unconfirmed``, the lock not had in time
    ``registration_busy`` for this folder only. New releases answered free never refuse by their count: a release
    pass marks its registrations one after another; only releases still arriving after ``ARRIVALS_SEC`` refuse. A
    refusal publishes nothing: nothing is looked up, registered, claimed or sent."""
    import time

    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if preparation is None or not folder:
        return
    answers, waited = {}, set()  # per release mark: the engine's word on this folder, asked after reading the mark
    deadline = time.monotonic() + ARRIVALS_SEC
    while True:
        with contextlib.ExitStack() as fence:
            acquired(fence, workspace_lock(drive, engine), "Could not enter the workspace fence")
            marks = unanswered_releases(drive, engine)
            if all(answers.get(mark) in FREE for mark in marks):
                acquired(preparation, _preparing(drive, folder, engine, invocation_id),
                         "Could not hold the workspace preparation")
                return
        new_marks = [mark for mark in marks if mark not in answers and mark not in waited]
        for mark in marks:
            if mark in waited and mark not in answers:
                answers[mark] = _answer(gateway, mark, folder, recheck=True)
                if answers[mark] not in FREE:
                    refusal = ClaudexorUnavailable("registration_unconfirmed", UNCONFIRMED)
                    refusal.registration_claim_refused = True
                    raise refusal
        if new_marks and (answers or waited) and time.monotonic() > deadline:
            break
        for mark in new_marks:  # outside the fence: the engine's word on each release read under it, asked once
            answers[mark] = _answer(gateway, mark, folder)
        for mark in [mark for mark in marks if answers[mark] not in FREE]:
            _released(drive, engine, mark)
            waited.add(mark)
            del answers[mark]  # asked again if its mark still stands
    refusal = ClaudexorUnavailable("registration_busy", "Releases of registrations on this engine keep arriving. "
                                   "Nothing was sent.")
    refusal.registration_claim_refused = True
    raise refusal


def _answer(gateway, mark, folder, *, recheck=False) -> str:
    root, project_id, store_id = mark
    if recheck and root == folder:
        # Exact equality described the old folder, not whether its registration survived the release.
        return _bound_answer(gateway, project_id, store_id, root, folder)
    return candidate_answer(gateway, project_id, store_id, root, folder)


def _released(drive, engine, mark) -> None:
    """Outside ``workspace_lock``: wait for the lock of the registration a release mark names (its release keeps it
    until its answer is recorded) and let it go at once. Busy (``TimeoutError``) or a lock the system refused: a
    typed refusal, nothing sent."""
    from ouroboros.delegate_custody_usage import project_retirement_lock
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        with project_retirement_lock(drive, mark[1], engine=engine):
            pass
    except OSError as exc:
        busy = isinstance(exc, TimeoutError)
        refusal = ClaudexorUnavailable("registration_busy" if busy else "registration_unconfirmed",
                                       f"The release of this folder's registration is in progress: {exc}. "
                                       "Nothing was sent.")
        refusal.registration_claim_refused = True
        raise refusal from exc


@contextlib.contextmanager
def creation_fence(drive, engine, invocation_id):
    """Enter immediately before a possibly creating POST, after preparation and any legacy root lock and lookup.
    Yield the live uses on this engine route, across stores, omitting this preparation; hold the route lock through
    the POST and creation duty. Busy or unobservable is typed and sends no POST, without losing a known adoption."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    with contextlib.ExitStack() as fence:
        acquired(fence, workspace_lock(drive, engine), "Could not enter the workspace fence")
        try:
            route = {**engine, "store_identity_unproven": True}  # every store of the route: the new one is not known
            uses = [use for use in _live_uses(drive, None, route) if use != {"invocation_id": invocation_id}]
        except Exception as exc:  # unknown is never none: the request that may create waits
            refusal = ClaudexorUnavailable("registration_unconfirmed", f"The live uses of this folder could not be "
                                           f"read: {type(exc).__name__}. Nothing was sent.")
            refusal.registration_claim_refused = True
            raise refusal from exc

        yield uses


def _bucket(drive, engine):
    from ouroboros.delegate_custody_usage import _project_lock_path

    return _project_lock_path(drive, FOLDER, engine).with_suffix(".preparing")


@contextlib.contextmanager
def _preparing(drive, folder, engine, invocation_id):
    """A process-held preparation (taken under ``workspace_lock``): its lock and a note naming its folder and start.
    Each preparation owns its own pair (a nonce beside the start's digest): two preparations of one start, a retry
    racing its original, hold and release only their own."""
    import uuid

    from ouroboros.delegate_custody_usage import LockRefused, _preparation_store, _require_project_lock
    from ouroboros.platform_layer import release_exclusive_file_lock

    bucket = _bucket(drive, engine)
    token = hashlib.sha256(invocation_id.encode('utf-8')).hexdigest()[:24]
    name = f"{_preparation_store(engine)}-{token}-{uuid.uuid4().hex[:16]}"
    lock, note = bucket / f"{name}.lock", bucket / f"{name}.folder"
    try:
        bucket.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps({"folder": folder, "invocation_id": invocation_id}), encoding="utf-8")  # before the hold
    except OSError as exc:
        raise LockRefused(exc.errno or 0, f"workspace preparation note unavailable: {exc.strerror or str(exc)}") from exc
    try:
        fd = _require_project_lock(lock, 0, purpose="workspace preparation")
        try:
            yield
        finally:
            release_exclusive_file_lock(lock, fd)
    finally:
        _reap(note)  # the lock, not the note, establishes live use


def _prepared(drive, engine) -> list:
    """Under ``workspace_lock``: ``(folder, start)`` of this engine's live preparations (``(None, {})``: one whose note
    is unreadable). A preparation that ended or whose process died leaves nothing behind it here."""
    return [(folder, start) for _name, folder, start in _preparations(drive, engine)]


def _preparations(drive, engine) -> list:
    """``_prepared`` with each preparation's own name (``(name, folder, start)``): one instance of a use."""
    from ouroboros.delegate_custody_usage import _preparation_store, _take_project_lock
    from ouroboros.platform_layer import release_exclusive_file_lock

    bucket, store = _bucket(drive, engine), _preparation_store(engine)
    uses, ended = [], set()
    for lock in sorted(bucket.glob("*.lock")):
        if store != "unbound" and lock.name.split("-", 1)[0] not in (store, "unbound"):
            continue
        fd = _take_project_lock(lock, 0)  # taken only once its preparer released it or was proven dead
        if fd is None:
            try:
                note = json.loads(lock.with_suffix(".folder").read_text(encoding="utf-8"))
                uses.append((lock.stem, str(note["folder"]), {"invocation_id": str(note.get("invocation_id") or "")}))
            except (OSError, ValueError, KeyError, TypeError):
                uses.append((lock.stem, None, {}))
            continue
        release_exclusive_file_lock(lock, fd)
        ended.add(lock.with_suffix(".folder"))
    for note in bucket.glob("*.folder"):  # its preparation ended, or its preparer died before taking the lock
        if note in ended or not note.with_suffix(".lock").exists():
            _reap(note)
    return uses


def _reap(note) -> None:
    """Remove the note of a preparation proven over (its lock released, taken by a scan or never made). A removal the
    system refuses is logged and left for a later scan: the note holds nothing then and decides no start."""
    try:
        note.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Could not remove workspace preparation note %s (errno %s); left for the hold scan",
                    note.name, exc.errno)


def _live_rows(txn, project_id) -> tuple:
    """Inside one read: the pending STARTs' request facts and the rows custody holds, of every other project
    (``None``: of every project, before the registration has an id)."""
    from ouroboros.delegate_custody_current import HELD, HELD_WHERE

    if project_id is None:
        pending = txn.conn.execute("SELECT facts FROM obligations WHERE set_name='custody_open' AND id LIKE 'invocation:%'")
        return [json.loads(row["facts"])["request"] for row in pending], txn.custody_raw_rows(HELD_WHERE, (HELD,))
    pending = [json.loads(row["facts"])["request"] for row in txn.conn.execute(
        "SELECT facts FROM obligations WHERE set_name='custody_open' AND id LIKE 'invocation:%' AND CASE "
        "WHEN json_valid(facts) THEN json_extract(facts, '$.request.project_id') IS NOT ? ELSE 1 END", (project_id,))]
    return pending, txn.custody_raw_rows(f"{HELD_WHERE} AND project_id IS NOT ?", (HELD, project_id))


def _alive_duties(drive, engine) -> list:
    """The owed keys of the temporary registrations alive on this engine (the host's own duties): a few rows."""
    from ouroboros import store
    from ouroboros.delegate_custody_current import OWED
    from ouroboros.execution_domain import may_share_registration

    with store.open_store(drive, write=False) as txn:
        duties = txn.set_rows(OWED)
    return sorted(key for key, duty in duties.items() if may_share_registration(duty, engine))


@contextlib.contextmanager
def start_fence(drive, payload):
    """Around the durable claim of a START with an explicit folder: ``workspace_lock``, under which the claim names
    the temporary registrations alive on its engine (``registration_links``). Its START_REQUESTED adds its invocation
    to each one's owed uses in the same commit (``delegate_custody_current._owed_updates``). A busy lock refuses
    the claim typed: nothing is recorded or sent. Any claim does so, one without a registration of its own included."""
    if not payload.get("registration_workspace"):
        yield
        return
    with contextlib.ExitStack() as fence:
        acquired(fence, workspace_lock(drive, payload), "Could not enter the workspace fence")
        payload["registration_links"] = _alive_duties(drive, payload)
        yield


def _live_uses(drive, project_id, engine) -> list:
    from ouroboros import store
    from ouroboros.delegate_custody_current import _decode
    from ouroboros.execution_domain import may_share_registration

    uses = [start if folder is not None else {UNKNOWN: "preparation_unreadable"} for folder, start in _prepared(drive, engine)]
    with store.open_store(drive, write=False) as txn:
        pending, rows = _live_rows(txn, project_id)
    # Only a START that recorded no folder of its own ("") names none; an older one may (``_recorded_folders``), and
    # its body is read by the release that asks about it, never here under the route lock.
    uses += [{"invocation_id": str(request.get("invocation_id") or "")} for request in pending
             if may_share_registration(request, engine) and request.get("registration_workspace") != ""]
    uses += [{"run_id": run_id} for run_id, row in ((run_id, json.loads(raw)) for run_id, raw in rows.items())
             if may_share_registration(row, engine) and not _decode(row).settled
             and (row.get("request_event") or {}).get("registration_workspace") != ""]
    return [use for index, use in enumerate(uses) if use not in uses[:index]]


# Historical candidates lack ordinary registrations' linked uses. A cursor on the existing STARTED facts
# bridges the off-lock questions, even across a parked wait; starting a run never writes to these windows.
HISTORICAL_WINDOWS = "historical_registration_windows"
_BINDING = "!"  # a disjoint id range from the run keys' JSON strings
_STARTS_PER_PAGE = 64


def _window_range(project_id):
    prefix = json.dumps(project_id)
    return prefix + "\n", prefix + "\x0b"


def _start_page(txn, after, limit):
    """Two index seeks so paging through equal ordinals needn't step over earlier run ids. No post-key filter
    before LIMIT: even a burst on an unrelated route or on this very registration costs at most a page."""
    from ouroboros.store_hot_facts import CUSTODY_START_ORDER as order

    select = (f"SELECT {order},run_id,facts FROM custody_runs INDEXED BY custody_started_order"
              f" WHERE {order} IS NOT NULL AND ")
    rows = (txn.conn.execute(select + f"{order}=? AND run_id>? ORDER BY run_id LIMIT ?", (*after, limit)).fetchall()
            if after[0] else [])  # zero starts the ordered walk, not the separate unordered tranche
    if len(rows) < limit:
        rows += txn.conn.execute(select + f"{order}>? ORDER BY {order},run_id LIMIT ?",
                                 (after[0], limit - len(rows))).fetchall()
    return rows


def _unordered(txn, engine, project_id, limit, *, after=(0, "")):
    """Starts with no comparable order that may share the registration of ``engine`` (``may_share_registration``):
    its route's in its store or an unknown one, and any whose facts settle no route (``store_hot_facts``'
    ``CUSTODY_START_ROUTE`` and ``_STORE``). A cursor here orders the scan, never the runs' admission. Exact own
    users in the first bucket are read by the registration snapshot, not by this page. Unknowns stay candidates."""
    from ouroboros.execution_domain import registration_engine
    from ouroboros.store_hot_facts import CUSTODY_START_ORDER as order, CUSTODY_START_ROUTE as route
    from ouroboros.store_hot_facts import CUSTODY_UNORDERED_KEY as key, CUSTODY_UNORDERED_STORE as store

    name, store_id = registration_engine(engine)
    if not store_id:
        raise ValueError("an unbound registration cannot tell another store's unordered starts from its own")
    own = "o" if name is None else "s:" + name
    select = (f"SELECT ?,{key},run_id,facts FROM custody_runs INDEXED BY custody_started_unordered "
              f"WHERE {order}=0 AND {route}=? AND {store}=? AND {key}>?")
    rows = []
    for bucket, (lane, identity) in enumerate(((own, store_id), (own, ""), ("", ""))):
        if bucket < after[0] or len(rows) == limit:
            continue
        lower = after[1] if bucket == after[0] else ""
        params = (bucket, lane, identity)
        if bucket == 0:
            prefix = txn.conn.execute("SELECT json_quote(?)", (project_id,)).fetchone()[0]
            if lower < prefix + "\n":
                rows += txn.conn.execute(f"{select} AND {key}<? ORDER BY {key} LIMIT ?",
                                         (*params, lower, prefix + "\n", limit - len(rows))).fetchall()
            lower = max(lower, prefix + "\x0b")
        if len(rows) < limit:
            rows += txn.conn.execute(f"{select} ORDER BY {key} LIMIT ?",
                                     (*params, lower, limit - len(rows))).fetchall()
    return rows


class HistoricalWindow:
    """One candidate's durable cursor and the addresses it keeps: every run its first observation saw, and each run
    the engine has matched to the binding's folder (``remember``). Its unexamined page stays put on a hold."""

    def __init__(self, project_id):
        self.project_id = project_id
        self.key = _BINDING + project_id
        self.more = self.order_gap = self.unconfirmed = False
        self.confirmed, self.examined, self.kept = set(), set(), set()

    def read(self, txn, registration_root, engine, seen):
        """``seen``: every row of another project this hold already read (custody's held set, the live tasks' runs,
        addressed uses)."""
        from ouroboros.execution_domain import may_share_registration

        binding = {**engine, "root": registration_root}
        self.record = txn.get_row(HISTORICAL_WINDOWS, self.key)
        if self.record is not None and self.record["binding"] != binding:
            raise ValueError("the historical observation names a different binding")
        if self.record is None:
            for run_id, raw in seen.items():
                if may_share_registration(json.loads(raw), engine):
                    # Settled or not, it can leave those reads (it settles, its patch is resolved, its task ends)
                    # before the engine's answer or while its Keep or Continue still holds.
                    self._keep(txn, run_id)
            # The legacy creation receipt proves the binding, not when it began. A creator's STARTED is after
            # its registration and cannot exclude a user that settled before that event or the first walk.
            self.record = {"binding": binding, "after": [0, ""]}
            txn.put_row(HISTORICAL_WINDOWS, self.key, self.record)
        lo, hi = _window_range(self.project_id)
        facts = {key[len(lo):]: json.loads(raw) for key, raw in txn.conn.execute(
            "SELECT id,facts FROM obligations WHERE set_name=? AND id>=? AND id<?", (HISTORICAL_WINDOWS, lo, hi))}
        keys = facts.keys()
        retained = _named_rows(txn, [(run_id, None) for run_id in keys], self.project_id)
        if retained.keys() != keys:
            raise ValueError("a run named by the historical observation could not be read")
        page = _start_page(txn, self.record["after"], _STARTS_PER_PAGE + 1)
        self.more = len(page) > _STARTS_PER_PAGE
        page = page[:_STARTS_PER_PAGE]
        self.next = list(page[-1][:2]) if page else self.record["after"]
        self.page = {run_id for _, run_id, _ in page}
        legacy = self._legacy_page(txn, engine)
        self.legacy = legacy.keys()
        self.confirmed = {run_id for run_id, fact in facts.items() if fact.get("same") is True}
        self.kept = set(keys)
        self.examined = keys | self.page | self.legacy
        return {**retained, **legacy, **{run_id: raw for _, run_id, raw in page
                              if json.loads(raw).get("project_id") != self.project_id}}

    def _legacy_page(self, txn, engine):
        from ouroboros.store_hot_facts import CUSTODY_UNORDERED_REVISION

        revision = txn.meta(CUSTODY_UNORDERED_REVISION)
        after = self.record.get("unordered_after", (0, "")) if self.record.get("unordered_revision") == revision else (0, "")
        legacy = _unordered(txn, engine, self.project_id, _STARTS_PER_PAGE + 1, after=after)
        self.order_gap = len(legacy) > _STARTS_PER_PAGE
        legacy = legacy[:_STARTS_PER_PAGE]
        self.legacy_next = {"unordered_revision": revision,
                            "unordered_after": list(legacy[-1][:2]) if self.order_gap else [3, ""]}
        return {run_id: raw for _, _, run_id, raw in legacy}

    def _keep(self, txn, run_id, *, same=False):
        txn.put_row(HISTORICAL_WINDOWS, _window_range(self.project_id)[0] + run_id, {"same": True} if same else {})

    def remember(self, drive, verdicts, durable=frozenset()) -> None:
        """Outside the route lock, right after the engine's word and before another round or a wait: keep each run
        whose folder it matched to the binding's (``same``), so a later answer about that spelling, or a page that no
        longer shows the run, never frees what was observed there. Only a run at the exact root that another durable
        read finds anyway (``durable``: the exact-folder index or these addresses) needs no row."""
        from ouroboros import store

        matched = {instance[4:] for (instance, folder), verdict in verdicts.items() if verdict == "same"
                   and instance.startswith("run:")
                   and not (folder == self.record["binding"]["root"] and instance[4:] in durable)} - self.confirmed
        if matched:
            with store.open_store(drive, write=True) as txn:
                if txn.get_row(HISTORICAL_WINDOWS, self.key) != self.record:
                    raise ValueError("the historical observation moved during comparison")
                for run_id in matched:
                    self._keep(txn, run_id, same=True)
            self.confirmed |= matched

    def confirm(self, uses, classifications):
        """Under the last hold: whether an examined run's folder is still inconclusive, which never lets the cursor
        pass (a match without a task whose Keep could hold it included)."""
        self.unconfirmed = False
        for instance, folder, ended in uses:
            if not instance.startswith("run:") or instance[4:] not in self.examined:
                continue
            verdict = classifications.get((instance, folder))
            if (verdict == "same" and ended is not None and not ended.task_id) or verdict not in (*FREE, "same"):
                self.unconfirmed = True

    def advance(self, drive):
        """Checkpoint only an answered page whose confirmed users already stand in the window."""
        from ouroboros import store

        with store.open_store(drive, write=True, wait_sec=0.0) as txn:
            if txn.get_row(HISTORICAL_WINDOWS, self.key) != self.record:
                return False
            txn.put_row(HISTORICAL_WINDOWS, self.key, {**self.record, "after": self.next, **self.legacy_next})
        return True


def close_window_in(txn, project_id) -> bool:
    """Close with the walk's terminal record and cursor, never while it still owes the candidate a decision."""
    key = _BINDING + project_id
    if txn.get_row(HISTORICAL_WINDOWS, key) is None:
        return False
    txn.delete_row(HISTORICAL_WINDOWS, key)
    txn.conn.execute("DELETE FROM obligations WHERE set_name=? AND id>=? AND id<?",
                     (HISTORICAL_WINDOWS, *_window_range(project_id)))
    return True


def close_orphan_windows_in(txn, deferred) -> bool:
    """A crashed pass can leave a window on a candidate no longer listed. A completed discovery owes only its
    explicitly deferred candidates; abandon the rest without treating their absence as a release. Return whether
    anything closed so the caller can checkpoint the decision in the same transaction."""
    rows = txn.conn.execute("SELECT id FROM obligations WHERE set_name=? AND id>=? AND id<?",
                            (HISTORICAL_WINDOWS, _BINDING, '"')).fetchall()
    closed = False
    for row in rows:
        if (project_id := row[0][len(_BINDING):]) not in deferred and close_window_in(txn, project_id):
            closed = True
    return closed


# A release's questions about its folder's uses: read under short holds of ``workspace_lock``, asked once it went.
ROUNDS = 3  # rounds of questions a release spends on uses that keep arriving before it holds instead


def folder_uses(drive, project_id, registration_root, engine, *, live_task_ids=None, recoverable_handles=(),
                window=None, bodies=None, durable=None):
    """Under ``workspace_lock``, local reads only: ``(instance, folder, ended)`` of every use of another project that
    may run in this registration's folder (``ended``: its settled entry; ``None``: a live use), each instance named by
    its own record (a preparation's note, a START's invocation, a run). ``None``: an unknown use in the owed duty,
    which holds outright. A preparation, a pending or unknown START and a live run hold unless the engine rules their
    folder out; a run that ended holds through its Continue (and its task's Keep gate) unless the engine rules its
    folder out, once one of the addressed reads in the module's description finds it. A run the engine has matched to
    the folder (kept by the owed duty, ``matched``, or by the historical ``window``) stands at the registration's root,
    whatever its spelling names now. ``bodies``: an older request's body is named here and read once the lock went.
    ``durable`` (a set) gains each run a durable read finds whatever its answer: the exact-folder index, the owed duty's
    own uses or the window's addresses, never a passing one (custody's held set, the census, a handle, a page)."""
    from ouroboros import store
    from ouroboros.delegate_custody_current import linked_uses, owed_key
    from ouroboros.execution_domain import may_share_registration
    from ouroboros.store_hot_facts import CUSTODY_WORKSPACE, CUSTODY_WORKSPACE_UNDERIVED, WORKSPACE_VERSION

    if not registration_root:
        return []
    uses = [("preparation:" + name, folder, None) for name, folder, _start in _preparations(drive, engine)]
    # A historical snapshot must never wait for a writer while it owns the route lock.
    with store.open_store(drive, write=window is not None, wait_sec=0.0 if window else store.STORE_WAIT_SEC) as txn:
        pending, rows = _live_rows(txn, project_id)
        met = linked_uses(txn, owed_key(project_id, engine))
        if any(not isinstance(use, dict) or UNKNOWN in use for use in met):
            return None
        named = [(use.get("run_id"), use.get("invocation_id")) for use in met]
        matched_runs = {use.get("run_id") for use in met if use.get("same") is True}
        addressed, linked = {run for run, _ in named if run}, {iid for _, iid in named if iid}
        rows.update(_named_rows(txn, named + [(run, iid) for _task, run, iid in recoverable_handles], project_id))
        if live_task_ids:
            rows.update(txn.custody_raw_rows("task_id IN (SELECT value FROM json_each(?)) AND project_id IS NOT ?",
                                             (json.dumps(sorted(live_task_ids)), project_id)))
        if window is not None:  # what this hold read so far is what a first observation keeps
            rows.update(window.read(txn, registration_root, engine, rows))
            matched_runs |= window.confirmed
            addressed |= window.kept
        if int(txn.meta("schema_version") or 1) >= WORKSPACE_VERSION:  # the projected column and its partial indexes
            at_root = {row[0]: row[1] for row in txn.conn.execute(
                "SELECT run_id, facts FROM custody_runs INDEXED BY custody_workspace "
                "WHERE registration_workspace<>'' AND registration_workspace=? AND project_id IS NOT ? "
                "UNION ALL SELECT run_id, facts FROM custody_runs INDEXED BY custody_workspace_underived "
                f"WHERE {CUSTODY_WORKSPACE_UNDERIVED} AND ({CUSTODY_WORKSPACE})=? AND project_id IS NOT ?",
                (registration_root, project_id) * 2)}
        else:  # a drive this boot has not migrated yet: a passive read runs no DDL, so one raw scan of that drive
            at_root = txn.custody_raw_rows(f"project_id IS NOT ? AND ({CUSTODY_WORKSPACE})=?",
                                           (project_id, registration_root))
    for request in pending:
        if may_share_registration(request, engine):
            instance = "invocation:" + str(request.get("invocation_id") or "")
            uses.extend((instance, folder, None) for folder in _recorded_folders(drive, request, request, bodies))
    for run_id, raw in {**rows, **at_root}.items():
        row, exact = json.loads(raw), run_id in at_root or run_id in matched_runs
        if durable is not None and (run_id in at_root or run_id in addressed or row.get("invocation_id") in linked):
            durable.add(run_id)
        uses.extend(run_uses(drive, run_id, row, engine, registration_root if exact else None,
                             window=window, bodies=bodies))
    return uses


def _named_rows(txn, named, project_id) -> dict:
    """Inside one read: the custody rows of other projects that ``named`` ``(run id, invocation id)`` pairs address,
    one indexed read per column whatever their number (a duty's linked uses, the recoverable handles); a partial index
    serves only a query that spells its predicate, so ``invocation_id<>''`` is written out. Empty ids address none."""
    rows = {}
    for where, values in (("run_id", {run for run, _ in named}),
                          ("invocation_id<>'' AND invocation_id", {iid for _, iid in named})):
        values = sorted(value for value in values if isinstance(value, str) and value)
        if values:
            rows.update(txn.custody_raw_rows(f"{where} IN (SELECT value FROM json_each(?)) AND project_id IS NOT ?",
                                             (json.dumps(values), project_id)))
    return rows


def run_uses(drive, run_id, row, engine, at_root=None, *, window=None, bodies=None) -> list:
    """A custody row's uses (``folder_uses``): its recorded folders, or ``at_root`` when found at the root itself. A
    run the historical walk examines whose records name no request at all is an unknown use there."""
    from ouroboros.delegate_custody_current import _decode
    from ouroboros.execution_domain import may_share_registration

    if not may_share_registration(row, engine):
        return []
    entry = _decode(row)
    request = row.get("request_event") or {}
    folders = [at_root] if at_root else _recorded_folders(drive, row, request, bodies)
    if not folders and window and run_id in window.examined and request.get("registration_workspace") != "":
        folders = [None]
    return [("run:" + run_id, folder, entry if entry.settled else None) for folder in folders]


def _live_first(uses):
    return sorted(uses, key=lambda use: use[2] is not None)  # what holds outright is asked first


def unasked(uses, answers) -> bool:
    """Whether a use read since the last question still waits for the engine's word on its folder."""
    return any(folder is not None and (instance, folder) not in answers for instance, folder, _ended in uses)


def ask_folders(gateway, project_id, registration_root, engine, uses, answers, *, exhaustive=False,
                classifications=None) -> bool:
    """Outside ``workspace_lock``: the engine's word on each folder not yet asked for a use read before the question,
    once per folder for every such use, recorded in ``answers`` per use (``(instance, folder)``: whether it frees it)
    and in ``classifications`` as said. An answered use keeps its own answer: a later word about its spelling, asked
    for another use read later, never changes it. True when a live use holds (an unreadable folder, or one the engine
    does not rule out); unless ``exhaustive`` (a caller that needs every answer), the first such use ends the
    questions."""
    from ouroboros.execution_domain import registration_engine

    store_id, holds = registration_engine(engine)[1], False
    for instance, folder, ended in _live_first(uses):
        if folder is not None and (instance, folder) not in answers:
            verdict = candidate_answer(gateway, project_id, store_id, registration_root, folder)
            keys = [(other, same) for other, same, _ in uses if same == folder and (other, same) not in answers]
            answers.update(dict.fromkeys(keys, verdict in FREE))
            if classifications is not None:
                classifications.update(dict.fromkeys(keys, verdict))
        holds = holds or (ended is None and (folder is None or not answers[(instance, folder)]))
        if holds and not exhaustive:
            return True
    return holds


def matched(drive, project_id, registration_root, engine, verdicts, durable=frozenset()) -> bool:
    """Outside ``workspace_lock``, right after the engine's word and before another round or a hold: keep in the owed
    duty each run whose folder the engine matched to this registration (``same``), so that a later sweep holds the run
    at the registration's root whatever its spelling names then, and after it left the reads that found it
    (``folder_uses``). Only a run at the exact root that a durable read finds anyway (``durable``) needs no row. One
    uses row per run, closed with the duty (``delegate_custody_current.USE_MATCHED``); a registration without an owed
    row keeps none. Whether nothing is left unkept."""
    from ouroboros import delegate_custody as custody
    from ouroboros import store
    from ouroboros.delegate_custody_current import OWED, USE_MATCHED, owed_key

    runs = sorted({instance[4:] for (instance, folder), verdict in verdicts.items() if verdict == "same"
                   and instance.startswith("run:") and not (folder == registration_root and instance[4:] in durable)})
    if not runs:
        return True
    with store.open_store(drive, write=False) as txn:
        if txn.get_row(OWED, owed_key(project_id, engine)) is None:
            return True
    return custody.emit(drive, USE_MATCHED, {"project_id": project_id, **engine, "matched_runs": runs})


def judged(drive, uses, answers, *, live_task_ids=None, recoverable_handles=(), historical=False) -> tuple:
    """Under ``workspace_lock``, every use asked: ``(True, set())`` when one may run in the registration's folder, else
    ``(False, tasks)``: the ended users whose Keep gates the release also holds. The historical walk also names a
    settled user whose Continue holds, so it can park its observation with the matching address retained."""
    from ouroboros.delegate_continuation import still_continuable

    tasks = set()
    for instance, folder, ended in _live_first(uses):
        if folder is not None and answers[(instance, folder)]:
            continue
        if ended is None:
            return True, set()
        if still_continuable(drive, ended, live_task_ids, recoverable_handles=recoverable_handles):
            return True, {ended.task_id} if historical and ended.task_id else set()
        if ended.task_id:  # every related ended user: its gate decides Keep at the release, a late one included
            tasks.add(ended.task_id)
    return False, tasks


_COLD = object()  # ``Bodies.get``: a body named under the route lock and not read yet
_BODY_FACTS: dict = {}  # ``Bodies``: (resolved drive, a body's source) -> what it says about its folders


class Bodies:
    """What the bodies of older START requests say about their folders (``_body_facts``), needed by a hold of
    ``workspace_lock`` and never read under it: named under the hold by their source (the request's content address
    and held heads), read once the lock went (``read``), and reused on reentry while that source stays the same. No body
    itself is kept; ``None``: a body that cannot be read.

    A body read once says the same for as long as its source names it, so what it said is kept for the process
    (``_BODY_FACTS``, per drive) and every later decision's ``read`` opens no file for it. Growth: one pair of short
    strings per older START body that a live folder decision met, never an unreadable one (it is read again at the
    next decision); the population only shrinks (a new start records ``registration_workspace`` and names no body);
    removed with the process. ``shared=False`` (the historical walk, which can name far more bodies than the live
    held set) neither reads from that memory nor adds to it."""

    def __init__(self, *, shared: bool = True):
        self.cold, self._read, self._shared = {}, {}, shared

    def get(self, request):
        key = json.dumps([request.get(key) for key in ("task_id", "request_ref", "held_heads", "held_heads_inline")],
                         sort_keys=True)
        if key not in self._read:
            self.cold[key] = request
        return self._read.get(key, _COLD)

    def read(self, drive) -> None:
        from ouroboros.delegate_pending import request_body

        root = os.path.realpath(drive)
        for key, request in self.cold.items():
            facts = _BODY_FACTS.get((root, key)) if self._shared else None
            if facts is None:
                try:
                    facts = _body_facts(request_body(drive, request))
                except Exception:  # unreadable now: unknown for this release, never a non-use
                    log.debug("A start's request body could not be read", exc_info=True)
                if facts is not None and self._shared:
                    _BODY_FACTS[(root, key)] = facts
            self._read[key] = facts
        self.cold.clear()


def _body_facts(body):
    """What a START's body says about where its work ran, and nothing else of it: ``(its execution folder, its scope
    root)``, "" for what it does not name; ``None``: no body."""
    if not isinstance(body, dict):
        return None
    scope = body.get("scope")
    root = scope.get("root") if isinstance(scope, dict) else ""
    return request_workspace(body), root if isinstance(root, str) else ""


def _recorded_folders(drive, row, request, bodies=None) -> list:
    """The folders a use's records name for its work: the one its START recorded (``registration_workspace``; "": none
    beside its own scope), else what its producer would have recorded from an older START's envelope
    (``start_workspace``): the row's or body's execution folder, else the scope root it ran in. A start without an
    execution folder runs in ``scope.root``; a thread is made on its first start's scope root and never retargets, and
    each turn names the thread's own workspace as its execution (a plan's private copy, a writable seat's clone).
    ``[None]``: a recorded body that cannot be read now, which no answer can rule out (a missing source proves no
    non-use); a row that records no request names only its execution root. ``bodies`` keeps the read of a body out of a
    hold of the route lock (``Bodies``); without it, it is read here."""
    from ouroboros.delegate_pending import request_body

    if (captured := request.get("registration_workspace")) is not None:
        return [captured] if captured else []
    folders = list(dict.fromkeys(root for root in (row.get("execution_root"), request.get("execution_root")) if root))
    if folders and (request.get("request_shape") or {}).get("execution") is False:
        return folders  # its body names no other folder
    body = request.get("request")
    if isinstance(body, dict) and body:
        facts = _body_facts(body)
    elif not request.get("request_ref"):
        return folders
    else:
        facts = _body_facts(request_body(drive, request)) if bodies is None else bodies.get(request)
        if not isinstance(facts, tuple):
            return [None]
    workspace, root = facts
    if workspace or folders:
        return folders + [workspace] if workspace and workspace not in folders else folders
    return [root] if root else [None]
