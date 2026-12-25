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
for another lock (#4365). A release observes its folder's uses outside the lock in short reads and asks about each
folder; under its last hold it reads by id only what may have moved since (``FolderView``) and marks once each use it
read was asked about. A preparation publishes its hold under the hold that read the
unanswered releases, only once none of them may concern its folder: it asks outside the lock, waits for the lock of a
registration the engine does not rule out, and reads them again; a start's claim asks again. Whichever hold comes
first, the later one sees it.

A run that ended still holds through its task line's Continue and its task's Keep gate. Discovery uses
the custody set, the live census, the recoverable handles, the registration's exact recorded root, and the uses its
owed duty keeps (``workspace_uses``, and one ``custody_registration_uses`` row per linked START), which last exactly as
long as that duty. Both sides write them under the lock: a START's claim names the duties alive on its engine
(``registration_links``) and its START_REQUESTED adds its invocation to each in the same commit; a duty's creation
records the live uses it observed before its possibly-creating request, under the one hold that writes the duty
(``creation_fence``); unable to observe, it sends nothing. Neither asks the engine; the release does, for each use it
finds, and gates the Keep of every related ended user. Each run the engine matched to the folder, and each pending
START (its run once bound), becomes one more uses row (``matched``) unless a durable read finds it anyway; one answer
is kept in one transaction. A preparation's positive answer follows its exact invocation (that live
preparation, then the START whose folder the claim records unchanged), not a later use of the spelling.
A START that never started names no run and holds nothing by it. An unreadable preparation note is recorded as
unknown and holds that one registration.
A use that ended before creation prepares again on its next start. Without creation-time links, neither an old
creator nor the historical walk can date the binding; both page the START index (``HistoricalWindow``).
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


def workspace_lock(drive, engine, *, timeout_sec=None):
    """The engine route's one lock over workspace holds, recorded starts' claims and registration releases. Every
    hold is short and local: nothing under it asks the engine or waits for another lock, except the request that may
    create a temporary registration and the duty it records (``creation_fence``). Its file names the function holding
    it."""
    from ouroboros.delegate_custody_usage import project_retirement_lock

    options = {} if timeout_sec is None else {"timeout_sec": timeout_sec}
    return project_retirement_lock(drive, FOLDER, engine=engine, **options)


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
    from ouroboros.delegate_custody_current import defer_outbox
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    with defer_outbox(), contextlib.ExitStack() as fence:
        acquired(fence, workspace_lock(drive, engine), "Could not enter the workspace fence")
        try:
            route = {**engine, "store_identity_unproven": True}  # every store of the route: the new one is not known
            uses = [use for use in _live_uses(drive, route) if use != {"invocation_id": invocation_id}]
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


def _pending_requests(txn, project_id) -> list:
    """Inside a read: the pending STARTs' request facts, of every other project (``None``: of every project)."""
    pending = "SELECT facts FROM obligations WHERE set_name='custody_open' AND id LIKE 'invocation:%'"
    rows = txn.conn.execute(pending) if project_id is None else txn.conn.execute(
        pending + " AND CASE WHEN json_valid(facts) THEN json_extract(facts, '$.request.project_id') IS NOT ? "
        "ELSE 1 END", (project_id,))
    return [json.loads(row["facts"])["request"] for row in rows]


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


def _live_uses(drive, engine) -> list:
    """Creation has no project id yet: read pending and live uses across the route."""
    from ouroboros import store
    from ouroboros.delegate_custody_current import HELD, HELD_WHERE, _decode
    from ouroboros.execution_domain import may_share_registration

    uses = [start if folder is not None else {UNKNOWN: "preparation_unreadable"} for folder, start in _prepared(drive, engine)]
    with store.open_store(drive, write=False) as txn:
        pending, rows = _pending_requests(txn, None), txn.custody_raw_rows(HELD_WHERE, (HELD,))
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
    before LIMIT: even a burst on an unrelated route or on this very registration costs at most a page. Each row is
    ``(order, run id, project)``, its project read beside the index."""
    from ouroboros.store_hot_facts import CUSTODY_START_ORDER as order

    select = (f"SELECT {order},run_id,project_id FROM custody_runs"
              f" INDEXED BY custody_started_order WHERE {order} IS NOT NULL AND ")
    rows = (txn.conn.execute(select + f"{order}=? AND run_id>? ORDER BY run_id LIMIT ?", (*after, limit)).fetchall()
            if after[0] else [])  # zero starts the ordered walk, not the separate unordered tranche
    if len(rows) < limit:
        rows += txn.conn.execute(select + f"{order}>? ORDER BY {order},run_id LIMIT ?",
                                 (after[0], limit - len(rows))).fetchall()
    return rows


def _unordered(txn, engine, project_id, limit, *, after=(0, "")):
    """Starts with no comparable order that may share the registration of ``engine`` (``may_share_registration``):
    its route's in its store or an unknown one, and any whose facts settle no route (``store_hot_facts``'
    ``CUSTODY_START_ROUTE`` and ``_STORE``), each ``(bucket, key, run id)``. A cursor here orders the scan, never the
    runs' admission. Exact own users in the first bucket are read by the registration snapshot, not by this page.
    Unknowns stay candidates."""
    from ouroboros.execution_domain import registration_engine
    from ouroboros.store_hot_facts import CUSTODY_START_ORDER as order, CUSTODY_START_ROUTE as route
    from ouroboros.store_hot_facts import CUSTODY_UNORDERED_KEY as key, CUSTODY_UNORDERED_STORE as store

    name, store_id = registration_engine(engine)
    if not store_id:
        raise ValueError("an unbound registration cannot tell another store's unordered starts from its own")
    own = "o" if name is None else "s:" + name
    select = (f"SELECT ?,{key},run_id FROM custody_runs INDEXED BY "
              f"custody_started_unordered WHERE {order}=0 AND {route}=? AND {store}=? AND {key}>?")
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
    """START pages for a binding without creation coverage. The historical walk keeps its first observation and
    matches here. Ordinary custody of a legacy creator keeps only its cursor at the empty suffix of that binding's
    uses (every use has an address); ``matched`` owns its positive evidence. A cursor is never ownership."""

    def __init__(self, project_id, *, legacy_creator=""):
        self.project_id = project_id
        self.key, self.set_name = _BINDING + project_id, HISTORICAL_WINDOWS
        self.legacy_creator = legacy_creator
        self.record = None  # its durable row as this walk read or wrote it
        self.more = self.order_gap = self.unconfirmed = False
        self.confirmed, self.examined, self.kept, self.remembered = set(), set(), set(), set()

    def open(self, drive, registration_root, engine, seen):
        """Outside the route lock, before the window's runs are read (``FolderView.observe``): its record, or its
        first observation, keeping ``seen``: the runs of another project that observation read that may share this
        registration. Settled or not, each can leave those reads (it settles, its patch is resolved, its task ends)
        before the engine's answer or while its Keep or Continue still holds. Written in short writes of at most
        ``_FACTS_PER_READ`` addresses under a record still ``opening``: a pass that ends midway keeps what it wrote and
        the next one adds its own observation before the record stands."""
        from ouroboros import store

        binding = {**engine, "root": registration_root}
        if self.legacy_creator:
            from ouroboros.delegate_custody_current import _USES, _use_range, owed_key

            self.key, self.set_name = _use_range(owed_key(self.project_id, engine))[0], _USES
            with store.open_store(drive, write=False) as txn:
                self._original = txn.get_row(self.set_name, self.key)
                self._basis = {"binding": binding, "creator": self.legacy_creator, "generation": txn.meta("freeze_utc")}
            saved = self._original or {}
            self.record = (saved if all(saved.get(key) == value for key, value in self._basis.items())
                           else {**self._basis, "after": [0, ""]})
            return
        # A resumed walk usually needs no writer. The first write rechecks any missing or partial window.
        with store.open_store(drive, write=False) as txn:
            saved = txn.get_row(HISTORICAL_WINDOWS, self.key)
        if saved and saved["binding"] == binding and not saved.get("opening"):
            self.record = saved
            return
        seen = list(seen)
        for start in [*range(0, len(seen), _FACTS_PER_READ), None]:  # None: the last write, the whole record
            with store.open_store(drive, write=True) as txn:
                self.record = txn.get_row(HISTORICAL_WINDOWS, self.key)
                if self.record is not None and self.record["binding"] != binding:
                    raise ValueError("the historical observation names a different binding")
                if self.record is not None and not self.record.get("opening"):
                    return
                for run_id in seen[start:start + _FACTS_PER_READ] if start is not None else ():
                    self._keep(txn, run_id)
                # The legacy creation receipt proves the binding, not when it began. A creator's STARTED is after
                # its registration and cannot exclude a user that settled before that event or the first walk.
                self.record = {"binding": binding, "after": [0, ""], **({"opening": True} if start is not None else {})}
                txn.put_row(HISTORICAL_WINDOWS, self.key, self.record)

    def read(self, drive):
        """Outside the route lock, before each observation's read of its sources: the addresses the window keeps, in
        short reads (``_pages``), each a run of another project, or a matched START standing for its run once bound
        (``_runs_named``; none while unbound or never started). A record changed since it was read is an error; an
        address whose run no longer reads is found by the facts read that follows (``FolderView.observe``)."""
        if self.legacy_creator:
            return  # ordinary linked uses already carry the positive evidence
        addresses = _pages(drive, HISTORICAL_WINDOWS, *_window_range(self.project_id), record=(self.key, self.record))
        starts = {key for key in addresses if key.startswith("invocation:")}
        bound = set(_runs_named(drive, [(None, key[len("invocation:"):]) for key in starts], self.project_id))
        self.remembered = {key for key, facts in addresses.items() if facts.get("same") is True}
        self.kept, self.confirmed = (addresses.keys() - starts) | bound, (self.remembered - starts) | bound

    def unchanged(self, txn):
        stored = txn.get_row(self.set_name, self.key)
        if self.legacy_creator:
            return stored == self._original and txn.meta("freeze_utc") == self._basis["generation"]
        return stored == self.record

    def members(self, txn, engine) -> list:
        """Inside a read, by id alone: the runs the window names now (its addresses, ``read`` before it, the unordered
        page after its cursor, then its unexamined page's runs of other projects), setting what ``confirm`` and
        ``advance`` read. A record changed since it was read is an error."""
        if not self.unchanged(txn):
            raise ValueError("the historical observation moved")
        page = _start_page(txn, self.record["after"], _STARTS_PER_PAGE + 1)
        self.more = len(page) > _STARTS_PER_PAGE
        page = page[:_STARTS_PER_PAGE]
        self.next = list(page[-1][:2]) if page else self.record["after"]
        self.page = {run_id for _, run_id, _ in page}
        self.legacy = self._legacy_page(txn, engine)
        self.examined = self.kept | self.page | set(self.legacy)
        return list(dict.fromkeys([*sorted(self.kept), *self.legacy,
                                   *(run_id for _, run_id, project in page if project != self.project_id)]))

    def _legacy_page(self, txn, engine):
        from ouroboros.store_hot_facts import CUSTODY_UNORDERED_REVISION

        revision = txn.meta(CUSTODY_UNORDERED_REVISION)
        after = self.record.get("unordered_after", (0, "")) if self.record.get("unordered_revision") == revision else (0, "")
        legacy = _unordered(txn, engine, self.project_id, _STARTS_PER_PAGE + 1, after=after)
        self.order_gap = len(legacy) > _STARTS_PER_PAGE
        legacy = legacy[:_STARTS_PER_PAGE]
        self.legacy_next = {"unordered_revision": revision,
                            "unordered_after": list(legacy[-1][:2]) if self.order_gap else [3, ""]}
        return [run_id for _, _, run_id in legacy]

    def _keep(self, txn, address, *, same=False):
        txn.put_row(HISTORICAL_WINDOWS, _window_range(self.project_id)[0] + address, {"same": True} if same else {})

    def remember(self, drive, verdicts, durable=frozenset()) -> None:
        """Outside the route lock, right after the engine's word and before another round or a wait: keep each run,
        and each pending START, whose folder it matched to the binding's (``same``, ``_same``), so a later answer about
        that spelling, or a page that no longer shows the run, never frees what was observed there. Another
        project's START at the exact root is kept too: closed unsent, it leaves no run, and only ``remembered`` says
        that project used the folder. One answer can match every run that used a spelling: keep all its addresses in
        one transaction."""
        from ouroboros import store

        matched = sorted({instance[4:] if instance.startswith("run:") else instance for instance in
                          _same(verdicts, self.record["binding"]["root"], durable, starts=True)} - self.remembered)
        if not matched:
            return
        with store.open_store(drive, write=True) as txn:
            if txn.get_row(HISTORICAL_WINDOWS, self.key) != self.record:
                raise store.StoreError("the historical observation moved during comparison")
            for address in matched:
                self._keep(txn, address, same=True)
        self.remembered.update(matched)
        self.confirmed.update(address for address in matched if not address.startswith("invocation:"))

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
        """Checkpoint only an answered page whose confirmed users already stand in the window or the ordinary uses."""
        from ouroboros import store
        from ouroboros.delegate_custody_current import _decode, registration_owner_matches

        next_page = {**self.record, "after": self.next, **self.legacy_next}
        if self.legacy_creator and next_page == self._original:
            return True  # an unchanged cursor has nothing to publish; final still checks its binding
        with store.open_store(drive, write=True, wait_sec=0.0) as txn:
            if not self.unchanged(txn):
                return False
            if self.legacy_creator:
                row, binding = txn.custody_row(self.legacy_creator), self.record["binding"]
                if not row or not registration_owner_matches(_decode(row), self.project_id, binding, binding["root"]):
                    return False
            txn.put_row(self.set_name, self.key, next_page)
        if self.legacy_creator:
            self._original = self.record = next_page
        return True

    def handoff(self, drive) -> bool:
        """Off the route lock, before an ordinary release looks for uses and before the window ends: a walk with no
        proven owner, and older writers, kept matched runs and STARTs only here. Each goes, as addressed, to the
        ordinary owner of the window's OWN route, store and root (its owed duty or its older creator's bound run),
        whatever engine is served now. Without that owner nothing ordinary can release the binding, and no other one
        gains a match. False: one could not be kept now, and it stays here."""
        from ouroboros import store
        from ouroboros.delegate_custody_current import registration_observation, registration_owner_matches

        try:
            with store.open_store(drive, write=False) as txn:
                record = txn.get_row(HISTORICAL_WINDOWS, self.key)
            if record is None:
                return True
            # A window that ends between these reads was handed over first, and the walk opens no other for its
            # project (``close_windows``): every address read here belongs to this record's binding.
            same = {address if address.startswith("invocation:") else "run:" + address for address, row in
                    _pages(drive, HISTORICAL_WINDOWS, *_window_range(self.project_id)).items()
                    if row.get("same") is True}
            if not same:
                return True
            engine = dict(record["binding"])
            folder = engine.pop("root")
            rows, _requests, owed, _stamp = registration_observation(drive, self.project_id, engine)
            creator = next((row.run_id for row in rows.values()
                            if registration_owner_matches(row, self.project_id, engine, folder)), "")
            if not creator and (owed or {}).get("registration_root") != folder:
                return True
            return _record_matches(drive, self.project_id, folder, engine, same, creator)
        except store.StoreError:
            log.warning("Historical matches of project %s wait for a later pass", self.project_id, exc_info=True)
            return False


def open_windows(drive) -> set:
    """The project ids with a window: a crashed pass can leave one on a candidate no longer listed."""
    from ouroboros import store

    with store.open_store(drive, write=False) as txn:
        rows = txn.conn.execute("SELECT id FROM obligations WHERE set_name=? AND id>=? AND id<?",
                                (HISTORICAL_WINDOWS, _BINDING, '"')).fetchall()
    return {row[0][len(_BINDING):] for row in rows}


def close_window_in(txn, project_id) -> bool:
    """Close with the walk's terminal record and cursor, never while it still owes the candidate a decision, and only
    from ``close_windows``, which handed its matches over."""
    key = _BINDING + project_id
    if txn.get_row(HISTORICAL_WINDOWS, key) is None:
        return False
    txn.delete_row(HISTORICAL_WINDOWS, key)
    txn.conn.execute("DELETE FROM obligations WHERE set_name=? AND id>=? AND id<?",
                     (HISTORICAL_WINDOWS, *_window_range(project_id)))
    return True


def close_windows(drive, project_ids, checkpoint) -> bool:
    """The one way the walk ends a window, whatever decided its candidate or left it unlisted: its matches are handed
    over first, then the windows end in one write with ``checkpoint(txn)``, the walk's record of that decision (not
    called when none was open). False: a match could not be kept; nothing ended, and the next pass decides again."""
    from ouroboros import store

    if not all(HistoricalWindow(project_id).handoff(drive) for project_id in project_ids):
        return False
    with store.open_store(drive, write=True) as txn:
        closed = [close_window_in(txn, project_id) for project_id in project_ids]
        if any(closed):
            checkpoint(txn)
    return True


# A release's questions about its folder's uses: observed outside ``workspace_lock`` in short reads, asked once it
# went, and under its last hold read again only where they may have moved (``FolderView``).
ROUNDS = 3  # rounds of questions a release spends on uses that keep arriving before it holds instead
_FACTS_PER_READ = 64  # custody rows one read of an observation fetches, and the most its last hold reads
_IDS_PER_READ = 1024  # ids or addresses one read of an observation pages outside the lock
MOVED = object()  # ``FolderView.final``: more moved than its hold reads; the release observes again outside the lock


class FolderView:
    """One release's read of its folder's uses: ``(instance, folder, ended)`` of every use of another project that may
    run in the registration's folder (``ended``: its settled entry; ``None``: a live use), each instance named by its
    own record (a preparation's note, a START's invocation, a run). A preparation, a pending or unknown START and a live
    run hold unless the engine rules their folder out; a run that ended holds through its Continue (and its task's Keep
    gate) unless the engine rules its folder out, once an addressed read in the module's description finds it. A run
    or pending START the engine matched to the folder (kept by the owed duty, ``matched``, or by the historical
    ``window``) stands at the registration's root, whatever its spelling names now, and so does the START's run, by
    its invocation even before a read resolves it. ``durable`` (a set) gains each run a durable read finds whatever its
    answer: the exact-folder index, the owed duty's own uses or the window's addresses, never a passing one (custody's
    held set, the census, a handle, a page); and ``invocation:<id>`` of each START such a read will find by its run once
    bound (one the duty links or matched, or one recording that exact folder). ``bodies``: an older request's body is
    named and read once the reads closed.

    Split at the route lock to page the duty's history and the window's addresses. Current sets still cost their ids.
    ``observe``, outside the lock, reads the watermarks and the duty's row, then pages the duty's uses and the window's
    addresses and resolves them to runs (``_pages``, ``_runs_named``), and the runs at the exact root that no projected
    column names (``_legacy_at_root``; old creators page starts instead), then current sources by id in one read
    (held set, census, handles, exact-folder index, window page) and new run facts in reads of
    ``_FACTS_PER_READ`` rows: a rollback journal holds every COMMIT behind an open read, and a page is decoded once its
    read closed. Every run of another project started since the first observation is a use too
    (``CUSTODY_START_ORDER``), and so is every run an observation of this release found, whatever current read still
    finds it, so the observations leave no gap a start could use and end in. ``final``, under the last hold, reads no
    link, address or unprojected folder again: a link or an address gains a run only by a START (pending, or started
    since) or by this release's own match, and an older writer's unordered row moves ``custody_unordered_revision``.
    It reads the current sets by id (the held set, the census, the handles, the exact folder's projected index, the
    pending STARTs, the duty's own row) and the facts of the runs new to them or started since the last observation
    (only a STARTED writes a run's folders, store and route), at most ``_FACTS_PER_READ``: else ``MOVED``, what it
    found kept for the next observation. A run already read keeps its facts: nothing else that changes in it frees it
    (it settles, custody holds it again), and its Continue and Keep are read afresh where they decide. A moved
    revision, a changed duty row, or custody appended to on a drive without the start order, also makes the hold read
    nothing more (``MOVED``). An unknown use in the owed duty holds outright: ``None`` from either half."""

    def __init__(self, drive, project_id, registration_root, engine, *, live_task_ids=None, recoverable_handles=(),
                 window=None, bodies=None, durable=None):
        self.drive, self.project_id, self.root, self.engine = drive, project_id, registration_root, engine
        self.live_task_ids, self.handles = live_task_ids, tuple(recoverable_handles)
        self.window, self.bodies, self.durable = window, bodies, durable
        self.rows, self._uses = {}, {}  # run id -> its facts as last read; -> (how its uses were named, the uses)
        self.members, self.pending, self.at_root = {}, [], []
        self.matched_runs, self.matched_invocations = set(), set()  # what the engine matched: at the root
        self._marks = self._duty = None  # ``_watermarks`` read before the last observation; the duty's row it read
        self._since, self._started = None, set()  # the first observation's custody ordinal; the runs started after it
        self._legacy = []  # the last observation's runs at the root that no projected column names
        self.unknown = False  # the last observation met an unknown use in the owed duty: it holds outright

    def observe(self):
        """Outside ``workspace_lock``: catch up with the uses in short reads; the uses (None: an unknown use in the
        owed duty). A cold body named on the way is read here too."""
        from ouroboros import store
        from ouroboros.delegate_custody_current import OWED, owed_key
        from ouroboros.execution_domain import may_share_registration

        if not self.root:
            return []
        with store.open_store(self.drive, write=False) as txn:
            marks, self._duty = _watermarks(txn), txn.get_row(OWED, owed_key(self.project_id, self.engine))
        found = self._linked()
        self.unknown = found is None
        if self.unknown:
            return None
        linked, self.matched_runs, self.matched_invocations = found
        if self.window is None or not self.window.legacy_creator:
            self._legacy = _legacy_at_root(self.drive, self.root, self.project_id)
        while True:
            if self.window is not None and self.window.record is not None:
                self.window.read(self.drive)
            with store.open_store(self.drive, write=False) as txn:
                members, self.pending = self._found(txn, linked)
                started = _started_since(txn, self._since, self.project_id) if self._since is not None else set()
                restarted = _started_since(txn, self._marks[0], self.project_id) if self._marks else set()
            self._started |= started or set()
            members = dict.fromkeys([*self.members, *members, *sorted(self._started - members.keys())])
            stale = members.keys() - self.rows.keys()
            if self._marks:  # a drive without the start order, or an older writer's change: read every run again
                stale |= (members.keys() & restarted if restarted is not None and marks[1] == self._marks[1]
                          else members.keys())
            stale = sorted(stale)
            for start in range(0, len(stale), _FACTS_PER_READ):
                self._take(_read_facts(self.drive, stale[start:start + _FACTS_PER_READ]))
            self.members = members
            if self.window is not None and self.window.kept - self.rows.keys():
                raise ValueError("a run named by the historical observation could not be read")
            if self.window is None or self.window.record is not None:
                break
            self.window.open(self.drive, self.root, self.engine, [  # its first observation keeps what this one read
                run_id for run_id in self._addressed
                if run_id in self.rows and may_share_registration(self.rows[run_id], self.engine)])
        self._marks = marks
        if self._since is None:
            self._since = marks[0]
        if self.window is not None:
            self.window.examined |= self._started
        uses = self._derive()
        if self.bodies is not None and self.bodies.cold:
            self.bodies.read(self.drive)
            uses = self._derive()
        return uses

    def final(self):
        """Under the last hold of ``workspace_lock``, after ``observe``: the uses as they stand now (None: an unknown
        use in the owed duty), read again where they may have moved; ``MOVED``: observe again first."""
        from ouroboros import store
        from ouroboros.delegate_custody_current import OWED, owed_key

        if not self.root:
            return []
        if self.unknown:
            return None
        if self._marks is None:
            return MOVED
        # A live preparation of a START the engine matched stands at the root, as that START and its run do
        # (``_derive``); an unreadable note (``None``) and any other preparation keep their own question.
        uses = [(f"preparation:{name}:{iid}", self.root if folder and iid and iid in self.matched_invocations
                 else folder, None) for name, folder, start in _preparations(self.drive, self.engine)
                for iid in [start.get("invocation_id", "")]]
        # A historical snapshot must never wait for a writer while it owns the route lock.
        with store.open_store(self.drive, write=False,
                              wait_sec=0.0 if self.window is not None else store.STORE_WAIT_SEC) as txn:
            marks, duty = _watermarks(txn), txn.get_row(OWED, owed_key(self.project_id, self.engine))
            if any(not isinstance(use, dict) or UNKNOWN in use for use in (duty or {}).get("workspace_uses") or ()):
                return None
            if marks[1] != self._marks[1] or duty != self._duty:
                return MOVED
            if self.window is not None and not self.window.unchanged(txn):
                return MOVED
            started = _started_since(txn, self._marks[0], self.project_id, bounded=True)
            if started is MOVED:
                return MOVED
            if started is None:  # no start order on this drive: only custody untouched since shows that none started
                if marks[0] != self._marks[0]:
                    return MOVED
                started = set()
            current = [*self._current(txn), *self.at_root]
            moved = sorted((set(current) - self.members.keys()) | started)
            self._started |= started  # kept for the next observation, whatever this hold reads
            self.members = dict.fromkeys([*self.members, *current, *moved])
            if self.window is not None:
                self.window.examined |= started
            if len(moved) > _FACTS_PER_READ:
                return MOVED
            self._take(_facts(txn, moved))
            self.pending = _pending_requests(txn, self.project_id)
        return uses + self._derive(final=True)

    def _linked(self):
        """Outside the lock, in short reads: ``(runs, matched runs, matched STARTs)``, the runs the owed duty's uses
        address (those its creation met, then each START linked to it and each run or START the engine matched, its run
        once bound), those of its matches and the invocations it matched; ``None``: an unknown use, which holds
        outright."""
        from ouroboros.delegate_custody_current import _USES, _use_range, owed_key

        linked = _pages(self.drive, _USES, *_use_range(owed_key(self.project_id, self.engine)))
        linked.pop("", None)  # an empty suffix is the legacy coverage cursor, not a use
        uses = [*((self._duty or {}).get("workspace_uses") or ()), *linked.values()]
        if any(not isinstance(use, dict) or UNKNOWN in use for use in uses):
            return None
        uses = [use for use in uses if use.get("registration_root", self.root) == self.root]
        named = [(use.get("run_id"), use.get("invocation_id")) for use in uses]
        if self.durable is not None:  # a linked or matched START's run is found by its invocation once bound
            self.durable.update("invocation:" + iid for _run, iid in named if isinstance(iid, str) and iid)
        same = [pair for pair, use in zip(named, uses) if use.get("same") is True]
        matched_runs = set(_runs_named(self.drive, same, self.project_id))
        if any(rid and rid not in matched_runs for rid, _iid in same):
            return None  # a confirmed run without readable custody is not a proved non-use
        return (_runs_named(self.drive, named, self.project_id), matched_runs,
                {iid for _run, iid in same if isinstance(iid, str) and iid})

    def _found(self, txn, linked):
        """Inside one read, by id alone: ``(members, pending)``, every run of another project the addressed reads find
        (in the order they read them) and the pending STARTs' request facts. ``durable`` gains each run a durable read
        finds."""
        self._addressed = self._current(txn, linked)  # what a first observation keeps
        window = []
        if self.window is not None and self.window.record is not None:
            window = self.window.members(txn, self.engine)
            self.matched_runs |= self.window.confirmed
            self.matched_invocations |= {key[len("invocation:"):] for key in self.window.remembered
                                         if key.startswith("invocation:")}
            linked = [*linked, *sorted(self.window.kept)]
        if self.durable is not None:
            self.durable.update(linked)
        return dict.fromkeys([*self._addressed, *window, *self.at_root]), _pending_requests(txn, self.project_id)

    def _current(self, txn, linked=()):
        """Inside a read, by id alone: the runs of other projects custody's held set, ``linked``, the handles and the
        census find, in that order; ``at_root`` becomes those at the exact folder (a durable read): its projected
        index, and the last observation's unprojected ones."""
        from ouroboros.delegate_custody_current import HELD, HELD_WHERE

        held = sorted(_ids(txn, f"SELECT run_id FROM custody_runs WHERE {HELD_WHERE} AND project_id IS NOT ?",
                           (HELD, self.project_id)))
        named = [*linked, *_named_ids(txn, [(run, iid) for _task, run, iid in self.handles], self.project_id)]
        census = sorted(_ids(txn, "SELECT run_id FROM custody_runs WHERE task_id IN (SELECT value FROM json_each(?)) "
                                  "AND project_id IS NOT ?", (json.dumps(sorted(self.live_task_ids)), self.project_id))
                        ) if self.live_task_ids else []
        self.at_root = list(dict.fromkeys([*_at_root(txn, self.root, self.project_id), *self._legacy]))
        if self.durable is not None:
            self.durable.update(self.at_root)
        return list(dict.fromkeys([*held, *named, *census]))

    def _take(self, raw):
        for run_id, facts in raw.items():
            self.rows[run_id] = json.loads(facts)
            self._uses.pop(run_id, None)

    def _derive(self, *, final=False):
        """The uses of the pending STARTs and of the members read, each run's own named again only when read again, or
        found otherwise; outside the lock also when a body it named may have been read since. A START or run the
        engine matched stands at the registration's root, but a run this release matched by its own answer about the
        run's recorded folder keeps that use: its answer stands, and a use at the root would be asked once more."""
        from ouroboros.execution_domain import may_share_registration

        uses = []
        for request in self.pending:
            if may_share_registration(request, self.engine):
                invocation_id = str(request.get("invocation_id") or "")
                if invocation_id and self.durable is not None and request.get("registration_workspace") == self.root:
                    self.durable.add("invocation:" + invocation_id)  # its run is indexed at the exact folder
                uses.extend(("invocation:" + invocation_id, folder, None) for folder in (
                    [self.root] if invocation_id and invocation_id in self.matched_invocations
                    else _recorded_folders(self.drive, request, request, self.bodies)))
        at_root = set(self.at_root)
        for run_id in self.members:
            if run_id not in self.rows:
                continue  # it left custody before this view read it
            # A matched START's run, also one bound after the link was resolved (found by its start, not by the link).
            how = (run_id in at_root or run_id in self.matched_runs
                   or str(self.rows[run_id].get("invocation_id") or "") in self.matched_invocations,
                   self.window is not None and run_id in self.window.examined)
            known = self._uses.get(run_id)
            if known is not None and how[0] and not known[0][0]:  # matched by this release's own answer: it stands
                how = (False, how[1])
            if known is None or known[0] != how or not final and any(folder is None for _, folder, _ in known[1]):
                known = self._uses[run_id] = (how, run_uses(self.drive, run_id, self.rows[run_id], self.engine,
                                                            self.root if how[0] else None, window=self.window,
                                                            bodies=self.bodies))
            uses.extend(known[1])
        return uses


def _watermarks(txn) -> tuple:
    """Inside a read, what a later read compares to learn what moved since: the last custody ordinal (every custody
    event raises it, and a STARTED after it orders its run above it) and the unordered revision (``store_hot_facts``)."""
    from ouroboros.delegate_invocation import ORDINAL
    from ouroboros.store_hot_facts import CUSTODY_UNORDERED_REVISION

    return int(txn.meta(ORDINAL) or 0), txn.meta(CUSTODY_UNORDERED_REVISION)


def _started_since(txn, mark, project_id, *, bounded=False):
    """From the order index, other projects' runs started after ``mark``; ``None`` if the index does not exist.
    Under the route lock bound the seek before filtering: a burst from any project moves the whole read off-lock."""
    from ouroboros.store_hot_facts import CUSTODY_START_ORDER as order
    from ouroboros.store_hot_facts import CUSTODY_START_VERSION

    if int(txn.meta("schema_version") or 1) < CUSTODY_START_VERSION:
        return None
    select = f"FROM custody_runs INDEXED BY custody_started_order WHERE {order} IS NOT NULL AND {order}>?"
    if bounded:
        rows = txn.conn.execute(f"SELECT run_id,project_id {select} ORDER BY {order},run_id LIMIT ?",
                                (mark, _FACTS_PER_READ + 1)).fetchall()
        return MOVED if len(rows) > _FACTS_PER_READ else {run_id for run_id, project in rows if project != project_id}
    return _ids(txn, f"SELECT run_id {select} AND project_id IS NOT ?", (mark, project_id))


def _at_root(txn, registration_root, project_id) -> list:
    """Inside a read, by its projected index alone: the runs of other projects whose recorded folder is the
    registration's exact root (``_legacy_at_root`` finds those whose folder no projected column names)."""
    from ouroboros.store_hot_facts import WORKSPACE_VERSION

    if int(txn.meta("schema_version") or 1) < WORKSPACE_VERSION:  # no projected column yet
        return []
    return _id_list(txn, "SELECT run_id FROM custody_runs INDEXED BY custody_workspace WHERE registration_workspace<>'' "
                         "AND registration_workspace=? AND project_id IS NOT ?", (registration_root, project_id))


def _legacy_at_root(drive, registration_root, project_id) -> list:
    """Outside the route lock: the runs of other projects at the registration's exact root whose folder no projected
    column names (an older writer's row, one its backfill has not reached, every row of a drive this boot has not
    migrated: a passive read runs no DDL), each one's folder evaluated from its facts in reads of
    ``_FACTS_PER_READ`` rows, as many as a read of facts fetches. A row an older writer adds or changes after it is
    unordered (``custody_unordered_revision``) or started since; a backfill only moves a row to the projected index
    ``_at_root`` reads after this."""
    from ouroboros import store
    from ouroboros.store_capture import capture
    from ouroboros.store_hot_facts import CUSTODY_WORKSPACE, CUSTODY_WORKSPACE_UNDERIVED, WORKSPACE_VERSION

    found, bound, after = [], ">=", ""
    while True:
        with store.open_store(drive, write=False) as txn:
            source = (f"custody_runs INDEXED BY custody_workspace_underived WHERE {CUSTODY_WORKSPACE_UNDERIVED} AND"
                      if int(txn.meta("schema_version") or 1) >= WORKSPACE_VERSION else "custody_runs WHERE")
            page = capture(txn.conn, f"SELECT run_id,({CUSTODY_WORKSPACE})=? AND project_id IS NOT ? AS hit FROM (SELECT "
                                     f"run_id,project_id,facts FROM {source} run_id{bound}? ORDER BY run_id LIMIT ?)",
                           (registration_root, project_id, after, _FACTS_PER_READ), ("run_id", "hit"))
        rows = page.tuples()
        found += [run_id for run_id, hit in rows if hit]
        if len(rows) < _FACTS_PER_READ:
            return found
        bound, after = ">", max(run_id for run_id, _ in rows)


def _pages(drive, set_name, lo, hi, *, record=None) -> dict:
    """Outside the route lock: the rows of ``set_name`` keyed from ``lo`` up to ``hi``, by the rest of their key, in
    reads of ``_IDS_PER_READ`` rows, each decoded once its read closed. ``record`` ``(key, row)``: a row each read finds
    unchanged, else the walk moved."""
    from ouroboros import store
    from ouroboros.store_capture import capture

    found, bound, after = {}, ">=", lo
    while True:
        with store.open_store(drive, write=False) as txn:
            if record is not None and txn.get_row(set_name, record[0]) != record[1]:
                raise ValueError("the historical observation moved")
            page = capture(txn.conn, f"SELECT id,facts FROM obligations WHERE set_name=? AND id{bound}? AND id<? "
                                     "ORDER BY id LIMIT ?", (set_name, after, hi, _IDS_PER_READ), ("id", "facts"))
        rows = page.tuples()
        found.update((key[len(lo):], json.loads(facts)) for key, facts in rows)
        if len(rows) < _IDS_PER_READ:
            return found
        bound, after = ">", max(key for key, _ in rows)


def _runs_named(drive, named, project_id) -> list:
    """Outside the route lock: ``_named_ids`` in reads of ``_IDS_PER_READ`` pairs."""
    from ouroboros import store

    named, runs = list(named), {}
    for start in range(0, len(named), _IDS_PER_READ):
        with store.open_store(drive, write=False) as txn:
            runs.update(dict.fromkeys(_named_ids(txn, named[start:start + _IDS_PER_READ], project_id)))
    return list(runs)


def _id_list(txn, select, params=()) -> list:
    """Inside a read: the run ids ``select`` names in its order, in one step whatever their number (no row stepped by
    itself)."""
    return json.loads(txn.conn.execute(f"SELECT json_group_array(run_id) FROM ({select})", params).fetchone()[0])


def _ids(txn, select, params=()) -> set:
    return set(_id_list(txn, select, params))


def _named_ids(txn, named, project_id) -> list:
    """Inside one read: the runs of other projects that ``named`` ``(run id, invocation id)`` pairs address, those a run
    id names first, one indexed read per column whatever their number (a duty's links, the recoverable handles); a
    partial index serves only a query that spells its predicate, so ``invocation_id<>''`` is written out. Empty ids
    address none."""
    ids = {}
    for where, values in (("run_id", {run for run, _ in named}),
                          ("invocation_id<>'' AND invocation_id", {iid for _, iid in named})):
        values = sorted(value for value in values if isinstance(value, str) and value)
        if values:
            ids.update(dict.fromkeys(sorted(_ids(
                txn, f"SELECT run_id FROM custody_runs WHERE {where} IN (SELECT value FROM json_each(?)) "
                     "AND project_id IS NOT ?", (json.dumps(values), project_id)))))
    return list(ids)


def _facts(txn, run_ids) -> dict:
    """Inside a read: the custody facts of ``run_ids`` as stored, in their order, in one step."""
    run_ids = list(run_ids)
    if not run_ids:
        return {}
    found = dict(json.loads(txn.conn.execute(
        "SELECT json_group_array(json_array(run_id,facts)) FROM custody_runs WHERE run_id IN "
        "(SELECT value FROM json_each(?))", (json.dumps(run_ids),)).fetchone()[0]))
    return {run_id: found[run_id] for run_id in run_ids if run_id in found}


def _read_facts(drive, run_ids) -> dict:
    """One short read of an observation (``FolderView.observe``): the facts of at most ``_FACTS_PER_READ`` runs."""
    from ouroboros import store

    with store.open_store(drive, write=False) as txn:
        return _facts(txn, run_ids)


def run_uses(drive, run_id, row, engine, at_root=None, *, window=None, bodies=None) -> list:
    """A custody row's uses (``FolderView``): its recorded folders, or ``at_root`` when found at the root itself. A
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


def _same(verdicts, registration_root, durable, *, starts=False) -> set:
    """The runs (``run:<id>``) and pending STARTs (``invocation:<id>``) the engine matched to the registration's folder
    (``same``), but those a durable read finds anyway at the exact root: a run ``durable`` names, or a START whose
    ``invocation:<id>`` it names (linked, matched, or recording that folder for its run). An older START naming the
    root only in a referenced body is kept: no index finds its run. A preparation keeps its own question by nonce;
    on ``same`` only, retain its invocation (the claim records the same workspace, and a retry cannot retarget it).
    ``starts`` (the walk's window): every matched pending START is kept, at the exact root too (``_pending_requests``
    reads other projects' only); closed unsent it leaves no run an index finds, and the walk still knows another
    project used the folder. A preparation note names no project, so one at the exact root is never kept here."""
    same = set()
    for (instance, folder), verdict in verdicts.items():
        if verdict != "same":
            continue
        kind, _, key = instance.partition(":")
        if kind == "preparation":
            _, _, invocation = key.partition(":")
            if invocation and folder != registration_root:  # a fresh claim at the exact root is already indexed
                same.add("invocation:" + invocation)
        elif key and kind == "invocation" and starts:
            same.add(instance)
        elif key and kind in ("run", "invocation") and not (
                folder == registration_root and (key if kind == "run" else instance) in durable):
            same.add(instance)
    return same


def matched(drive, project_id, registration_root, engine, verdicts, durable=frozenset(), *, creator_run_id="") -> bool:
    """Outside the route lock, keep each confirmed use on the ordinary duty: its OWED row or its older
    bound creator's run. The registration reducer revalidates that proof in the same write. A later sweep sees the
    match at the registration's root (a pending START's run once bound), even after its spelling moves."""
    return _record_matches(drive, project_id, registration_root, engine,
                           _same(verdicts, registration_root, durable), creator_run_id)


def _record_matches(drive, project_id, registration_root, engine, same, creator_run_id):
    """Check for existing matches in short reads, then keep all new addresses in one custody event."""
    from ouroboros import delegate_custody as custody, store
    from ouroboros.delegate_custody_current import _USES, USE_MATCHED, owed_key

    def kept(use):
        return (use is not None and use.get("same") is True
                and use.get("registration_root", registration_root) == registration_root)

    prefix, same, new = owed_key(project_id, engine) + "\n", sorted(same), []
    for start in range(0, len(same), _FACTS_PER_READ):
        with store.open_store(drive, write=False) as txn:
            new += [name for name in same[start:start + _FACTS_PER_READ] if not kept(txn.get_row(_USES, prefix + name))]
    return not new or custody.emit(drive, USE_MATCHED, {
        "project_id": project_id, "registration_root": registration_root, "run_id": creator_run_id, **engine,
        **{field: [name.partition(":")[2] for name in new if name.startswith(kind + ":")]
           for field, kind in (("matched_runs", "run"), ("matched_invocations", "invocation"))}})


def judged(drive, uses, answers, *, live_task_ids=None, recoverable_handles=(), historical=False,
           ownership=None) -> tuple:
    """Every use asked: ``(True, set())`` when one may run here, else ``(False, tasks)`` names Keep gates. Release
    prepares the related users' signed Continue observations before taking any task gate or the final route hold."""
    from ouroboros.delegate_registration_policy import observe_continuable

    ownership = {} if ownership is None else ownership
    tasks = set()
    for instance, folder, ended in _live_first(uses):
        if folder is not None and answers[(instance, folder)]:
            continue
        if ended is None:
            return True, set()
        if observe_continuable(drive, ended, live_task_ids, ownership, recoverable_handles=recoverable_handles,
                               workspace_only=True):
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
