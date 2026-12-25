"""Task-event SSE: legacy sorted replay and additive physical-cursor streaming.

The existing ``gateway.tasks`` exports remain the route and injection surface.
Both transports share current result/lineage projections and all five sources;
v2 owns only read positions, never event persistence or task state.

``progress`` and ``chat`` are the dialogue store's streams (``state/dialog.sqlite``):
a task tree's rows are indexed probes over its identifiers (``dialogue_store.task_rows``),
never a scan of other rooms' history; the v1 ``line`` is the row's durable position
among every stored object of its stream (``dialogue_positions``). ``events``, ``tools``
and ``supervisor`` stay rotated files read by byte offset.

v2 cursor: one coordinate per root and source -- a dialogue stream's chain coordinate
(the byte offset the row has in the frozen archive plus the rows appended since) or a
file chain's byte offset over archive plus live -- valid while archives stay immutable
and retained. Only an explicit ``created_at`` on the task result bounds a file scan and
lets the cursor step over a not-yet-imported archive segment that predates the task
(API admission stamps it for generated ids). A pending segment the task may have rows
in is disclosed once (``history_gap`` ``still_importing``) and never crossed, so no row
is skipped; skipped archive bytes still count in the offset.

A budgeted v2 pass checks its clock at fully processed row boundaries. After
``_PASS_SLICE_SEC`` without a frame, a ``cursor_checkpoint`` carries its progress;
a blocked read can delay that boundary. The pass reads until the later of the
request deadline and one slice after it began. Spending that budget ends the
request with a checkpoint and no ``task_result``; a result follows only a pass
that reached every source's pinned end. The client resumes with that cursor.
Legacy replay filters each file as it parses it, holding matches rather than the
whole chain's records.

Following a terminal result reads through the observed progress prefix before
emitting completion. Bounded requests resume while a physical predecessor is
still owned, including when its write temporarily excludes dialogue reads.
On one legacy connection, a merge keeps newly observed dialogue coordinates
even below the last emitted rank. Integer cursors cannot identify retroactive
insertions that were already present when a new connection began.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import pathlib
import time
from contextlib import contextmanager
from itertools import chain
from multiprocessing.managers import RemoteError
from typing import Any, Dict, List, Optional, Tuple

from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

from ouroboros import dialogue_store as ds
from ouroboros.dialogue_import import coverage as dialogue_coverage, pending_segments
from ouroboros.dialogue_positions import ordinals_of, skipped_between
from ouroboros.dialogue_retry import DialogueRoot, dialogue_root
from ouroboros.gateway._helpers import coerce_int, request_drive_root, run_sync_to_completion
from ouroboros.gateway.logs import replica_key
from ouroboros.headless import ARTIFACT_STATUS_FINALIZING, ARTIFACT_STATUS_PENDING
from ouroboros.outcomes import public_task_result
from ouroboros.task_results import load_task_result, validate_task_id
from ouroboros.task_status import FINAL_STATUSES
from ouroboros.store import StoreBusy, StoreError, busy
from ouroboros.task_store import task_facts
from ouroboros.gateway.contracts import TaskEventsRequest
from ouroboros.gateway.schema import validate_ingress
from ouroboros.utils import json_dumps_utf8, jsonl_chain_handles


def _tasks_namespace():
    """``ouroboros.gateway.tasks``, resolved at CALL time (late-bound seam).

    Long-standing monkeypatch pins patch this code's collaborators on the
    module it lived in before the size-gate split: test_perf_budgets patches
    ``gateway.tasks._read_live_jsonl_entries``; test_task_events_sse patches
    ``gateway.tasks.load_effective_task_result`` and
    ``gateway.tasks.read_json_dict``. ``tasks.py`` binds those names (its own
    imports plus re-exports from here), so resolving them through that
    namespace keeps every existing pin effective while unpatched runs reach
    the exact same functions. The import is deferred to call time because
    ``tasks.py`` imports this module for its re-exports (module-load cycle).
    """
    from ouroboros.gateway import tasks

    return tasks


_LOG_SOURCES = (
    ("progress", ("logs", "progress.jsonl")),
    ("chat", ("logs", "chat.jsonl")),
    ("events", ("logs", "events.jsonl")),
    ("tools", ("logs", "tools.jsonl")),
    ("supervisor", ("logs", "supervisor.jsonl")),
)
_DIALOGUE_SOURCES = frozenset(ds.STREAMS)  # read from the store; the other sources are rotated files
_DIALOGUE_BATCH = 200  # rows per probe page: one short read transaction, never the whole stream
_TASK_COLUMNS = ("task_id", "parent_task_id", "root_task_id", "subagent_task_id")
# The longest a v2 pass reads without a frame, and the least read budget of one request: well
# inside the CLI's 40 s socket timeout, so a scan of unrelated rows never reads as a dead server.
_PASS_SLICE_SEC = 10.0
_FOLLOW_POLL_SEC = 0.5
_PROGRESS_POLL_SEC = 0.05


class _ProgressReadPending(RuntimeError):
    """A following read could not acquire dialogue during an observed progress write."""


def _terminal_row(event: Dict[str, Any]) -> bool:
    if str(event.get("type") or "") != "task_result":
        return False
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    return str(data.get("status") or "").lower() in FINAL_STATUSES


async def api_task_events(request: Request) -> StreamingResponse:
    try:
        task_id = validate_task_id(request.path_params.get("task_id"))
    except ValueError as exc:
        message = str(exc)
        async def _bad_id():
            yield _sse({"type": "error", "error": message, "seq": 1}, event_id=1)
        return StreamingResponse(_bad_id(), media_type="text/event-stream", status_code=400)
    if getattr(request, "method", "GET") == "POST":
        return await _api_task_events_v2(request, task_id)
    cursor = max(0, coerce_int(request.query_params.get("cursor"), 0))
    wait_sec = max(0, min(coerce_int(request.query_params.get("wait"), 30), 120))
    drive_root = request_drive_root(request)
    if not load_task_result(drive_root, task_id):
        async def _missing():
            yield _sse({"type": "error", "error": "task not found", "task_id": task_id, "seq": 1}, event_id=1)
        return StreamingResponse(_missing(), media_type="text/event-stream", status_code=404)

    async def _legacy_events():
        # Replay ranks are snapshot-relative; appended dialogue seen on this
        # connection has physical proof even if its timestamp sorts earlier.
        nonlocal cursor
        deadline = time.monotonic() + wait_sec
        follower = _TaskEventFollower(drive_root, task_id)
        tail_key = None
        need_full = True
        while True:
            # Keep the last consumed cut, not the poll's updated positions:
            # another row can commit after the poll pins EOF and before re-merge.
            dialogue_cut = follower.dialogue_cut()
            previous_ids = follower.task_filter_ids
            rows, advanced = ([], False) if need_full else await asyncio.to_thread(follower.poll, following=wait_sec > 0)
            interleaved = tail_key is not None and any(
                row["source"] not in _DIALOGUE_SOURCES and _event_sort_key(row) <= tail_key for row in rows)
            replay = need_full or interleaved or follower.filter_grew
            if replay:
                rows = await asyncio.to_thread(follower.full_merge, following=wait_sec > 0)
                need_full = False
                pending = [row for row in rows
                           if follower.after_legacy_cut(row, cursor, dialogue_cut, previous_ids)]
            else:
                pending = rows
            if rows:
                tail_key = max(tail_key or (), _event_sort_key(rows[-1]))
            for notice in follower.take_notices():
                yield _sse({**notice, "seq": cursor}, event_id=cursor)
            emitted_final = False
            for index, event in enumerate(pending):
                event.pop("_dialogue_seq", None)
                if _terminal_row(event):
                    if wait_sec or emitted_final:
                        continue  # a follower sends completion only after catching up the prefix
                    event["data"] = await follower.materialized_result() or event["data"]
                    emitted_final = True
                advance = max(cursor + 1, event.get("seq", 0))
                if replay:
                    # An observed backdated row can sit inside the consumed rank.
                    # Emit it even if no new rank is available before the next
                    # unread frame (or the end of the merge).
                    next_rank = pending[index + 1]["seq"] if index + 1 < len(pending) else len(rows) + 1
                    advance = min(advance, next_rank - 1)
                cursor = max(cursor, advance)
                yield _sse({**event, "seq": cursor}, event_id=cursor)
            if emitted_final:
                break
            # Recompute the terminal projection only when something moved: log
            # offsets advanced, new roots joined, or the queue snapshot changed.
            if not replay and (advanced or follower.queue_snapshot_changed()):
                suppress_before = follower.suppress_task_done
                await asyncio.to_thread(follower.refresh_result)
                if follower.suppress_task_done != suppress_before:
                    # The task_done suppression window opened/closed: which rows
                    # exist in the merge changed, so re-merge before continuing.
                    need_full = True
                    continue
            if follower.result_is_final():
                if wait_sec > 0:
                    if not replay:
                        await asyncio.to_thread(follower.capture_progress_cut)
                    if await follower.wait_for_progress(deadline):
                        yield ": heartbeat\n\n"
                        break
                    dialogue, _ = await asyncio.to_thread(follower._read_chains, dialogue_only=True, following=True)
                    for notice in follower.take_notices():
                        yield _sse({**notice, "seq": cursor}, event_id=cursor)
                    # Apply the integer cursor only to the replay, never to a
                    # physically new row captured after its pinned bounds.
                    for row in dialogue:
                        row.pop("_dialogue_seq", None)
                        cursor += 1
                        yield _sse({**row, "seq": cursor}, event_id=cursor)
                result = await follower.materialized_result()
                if result:
                    cursor += 1
                    yield _sse({"source": "task_result", "line": 0, "ts": str(result.get("ts") or ""),
                                "type": "task_result", "task_id": task_id, "data": result, "seq": cursor},
                               event_id=cursor)
                break
            if time.monotonic() >= deadline:
                yield ": heartbeat\n\n"
                break
            await asyncio.sleep(_FOLLOW_POLL_SEC)

    async def _stream():
        try:
            async for frame in _legacy_events():
                yield frame
        except _ProgressReadPending:
            yield ": heartbeat\n\n"  # no new rank; the CLI resumes from its last event
        except (OSError, ValueError, StoreError) as exc:
            yield _sse({"type": "error", "task_id": task_id, "seq": cursor + 1,
                        "error": str(exc), "reason": "history_unavailable"}, event_id=cursor + 1)

    return StreamingResponse(_stream(), media_type="text/event-stream")


# Live logs that the supervisor rotates into archive/<prefix>_<ts>.jsonl
# (supervisor/state.rotate_jsonl_log_if_needed). Every source served here rotates.
_ROTATED_LOG_PREFIXES = {source: source for source, _parts in _LOG_SOURCES}


def _event_sort_key(item: Dict[str, Any]) -> tuple:
    return (str(item.get("ts") or ""), str(item.get("source") or ""), int(item.get("line") or 0))


def _rank_replay(rows: List[Dict[str, Any]]) -> None:
    rows.sort(key=_event_sort_key)
    for rank, row in enumerate(rows, 1):
        row["seq"] = rank


def _compact_ts_stamp(ts: str) -> str:
    """ISO-ish timestamp -> archive-stamp form (YYYYMMDDTHHMMSS), or "" if unusable."""
    stamp = ts.strip().replace("-", "").replace(":", "")
    return stamp[:15] if len(stamp) >= 15 and stamp[8:9] == "T" else ""


def _archive_stamp_predates(name: str, prefix: str, floor: str) -> bool:
    """True when ``<prefix>_<stamp>[_N].jsonl`` was rotated strictly before ``floor``."""
    stamp = name[len(prefix) + 1:].split(".", 1)[0].split("_", 1)[0]
    return len(stamp) == 15 and stamp < floor


def _read_live_jsonl_entries(path: pathlib.Path, offset: int) -> tuple[List[Dict[str, Any]], int, Optional[int]]:
    """Parse COMPLETE JSONL lines from byte ``offset``; returns (entries, new_offset, ino).

    A torn final line (a concurrent append caught mid-write) is left unconsumed so
    the next read starts exactly at its first byte — unlike a naive full read, no
    row is ever half-parsed and then skipped forever."""
    try:
        with path.open("rb") as handle:
            stat = os.fstat(handle.fileno())
            if offset:
                handle.seek(offset)
            data = handle.read()
    except OSError:
        return [], offset, None
    cut = data.rfind(b"\n")
    if cut < 0:
        return [], offset, stat.st_ino
    chunk = data[: cut + 1]
    entries: List[Dict[str, Any]] = []
    for raw in chunk.splitlines():
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries, offset + len(chunk), stat.st_ino


class _TaskEventFollower:
    """Byte-offset follow state for one ``/api/tasks/{id}/events`` stream.

    ``full_merge`` performs the complete archive-aware scan (also serving as the
    public ``iter_task_events``) while rebuilding per-(root, source) chain state:
    consumed archive names, the live-file byte offset/inode, and the running
    parsed-line count that keeps (ts, source, line) ordering identical between
    incremental reads and a re-merge. ``poll`` then reads only appended bytes,
    re-discovers late-spawned child roots every tick (their logs join at offset
    0), and heals a mid-stream rotation by reading the newest archive's suffix
    beyond the old offset before continuing on the new live file at offset 0.
    All effective-result reads here are status/cost projections
    (``materialize_artifacts=False``) — the SSE loop must never copy artifacts
    or make disposition/sha claims on a 0.5s tick. The single sanctioned
    exception lives in the stream's emit loop, not here: the terminal
    ``task_result`` emission performs one materializing read (see
    ``api_task_events``)."""

    def __init__(self, drive_root: pathlib.Path, task_id: str) -> None:
        self.drive_root = pathlib.Path(drive_root)
        self.task_id = task_id
        self.task_filter_ids = frozenset({task_id})
        self.roots: List[pathlib.Path] = []
        self.logs: Dict[tuple, Dict[str, Any]] = {}
        self.result: Dict[str, Any] = {}
        self.suppress_task_done = False
        self.filter_grew = False
        self.replicas: set = set()  # REPLICA_RULE rows already emitted on this connection, by natural key
        self._queue_snapshot_mtime: Any = None
        # A lineage notice is raised when the store cannot answer the lineage query (a
        # migration window); it clears once the query answers again. The last answered
        # lineage survives a replay rebuild so an outage never narrows a live stream.
        self._lineage_unavailable = False
        self._lineage_notice: Optional[dict] = None
        self._lineage_proof: Optional[tuple] = None
        # A dialogue stream whose archive import has not covered this root yet: its rows below the
        # frontier are unknown, which the stream says once per (root, source), never "no rows".
        self._import_notices: Dict[tuple, dict] = {}
        self._import_noted: set = set()
        # Only an explicit creation fact may bound the scan. Legacy ``ts`` can
        # describe finalization and must never hide earlier task history.
        raw = load_task_result(self.drive_root, task_id) or {}
        self._created_floor = _compact_ts_stamp(str(raw.get("created_at") or ""))
        self._progress_roots: frozenset[DialogueRoot] = frozenset()
        self._progress_keys: frozenset[str] = frozenset()
        self._progress_queue = None
        self._bus_cut = 0
        self._retry_cut: int | None = None
        self._progress_gap = False

    def refresh_result(self) -> None:
        self.result = _tasks_namespace().load_effective_task_result(
            self.drive_root, self.task_id, materialize_artifacts=False
        )
        self.suppress_task_done = _is_workspace_result(self.result) and str(
            self.result.get("artifact_status") or ""
        ).lower() in {ARTIFACT_STATUS_PENDING, ARTIFACT_STATUS_FINALIZING}

    def result_is_final(self) -> bool:
        return str(self.result.get("status") or "").lower() in FINAL_STATUSES

    def capture_progress_cut(self) -> None:
        """Attach to this serving process's existing bus, never start a Manager for a read."""
        from supervisor.workers import EventBusLost, get_event_q

        # Resolve once in the read thread; polling compares keys without touching a path.
        self._progress_roots = frozenset(dialogue_root(root) for root in self.roots)
        self._progress_keys = frozenset(root.key for root in self._progress_roots)
        self._progress_queue, self._retry_cut = None, None
        try:
            bus = get_event_q(create=False)
        except EventBusLost:
            self._progress_gap = True
            return
        except RuntimeError:  # boot without an attached bus, or its shutdown
            return
        if observe := getattr(bus, "pending_progress_cut", None):
            try:
                self._bus_cut, pending = observe(self.task_filter_ids)
            except (OSError, EOFError, RemoteError):
                self._progress_gap = True
            else:
                self._progress_queue = observe if pending else None

    def _progress_pending(self, *, physical_only: bool = False) -> bool:
        from ouroboros.dialogue_retry import pending_across
        from supervisor.progress_writer import physical_pending_for

        ids = self.task_filter_ids
        if self._progress_queue is not None:
            try:
                if self._progress_queue(ids, self._bus_cut)[1]:
                    return True
            except (OSError, EOFError, RemoteError):
                self._progress_gap = True
            self._progress_queue = None  # an observed empty prefix cannot be taken or restored again
        if self._retry_cut is None and any(physical_pending_for(root, ids) for root in self._progress_roots):
            return True
        # Transfer to retry precedes retirement of the slot/batch. Freeze the
        # retry prefix after that transfer; inspect the shared buffer once.
        ticket = pending_across(self._progress_keys, ids, through=self._retry_cut, in_flight_only=physical_only)
        if self._retry_cut is None and not physical_only:
            self._retry_cut = ticket
        return bool(ticket)

    async def wait_for_progress(self, deadline: float) -> bool:
        """Return True at expiry only while a live predecessor can still finish."""
        while time.monotonic() < deadline:
            if not await asyncio.to_thread(self._progress_pending):
                return False
            if (remaining := deadline - time.monotonic()) > 0:
                # Only the in-memory retry prefix remains once its cut is pinned.
                # Do not rescan that buffer at the live bus/slot cadence.
                poll = _PROGRESS_POLL_SEC if self._retry_cut is None else _FOLLOW_POLL_SEC
                await asyncio.sleep(min(remaining, poll))
        return await asyncio.to_thread(self._progress_pending, physical_only=True)

    async def materialized_result(self) -> Dict[str, Any]:
        return public_task_result(await run_sync_to_completion(
            _tasks_namespace().load_effective_task_result, self.drive_root, self.task_id))

    def queue_snapshot_changed(self) -> bool:
        try:
            mtime = (self.drive_root / "state" / "queue.alive").stat().st_mtime_ns
        except OSError:
            mtime = None
        changed = mtime != self._queue_snapshot_mtime
        self._queue_snapshot_mtime = mtime
        return changed

    def _discover_roots(self) -> bool:
        """Rebuild the filter from the store's current lineage facts (one query).

        Results are written with lineage before enqueue. Discovery is a read-only
        projection, never result/schema authority. The last answered lineage is the
        follower's proof: while the store cannot answer, that proof stands (through a
        replay rebuild too) and the gap is disclosed once; a follower without proof
        reads the roots its own result names.
        """
        candidates = [self.drive_root]
        child = str(self.result.get("child_drive_root") or self.result.get("headless_child_drive_root") or "").strip()
        if child:
            candidates.append(pathlib.Path(child))
        try:
            facts = task_facts(self.drive_root, where="delegation_role='subagent' AND (parent_task_id=? OR root_task_id=?)",
                               params=(self.task_id, self.task_id))
        except StoreError:
            if not self._lineage_unavailable:
                self._lineage_notice = {"type": "history_gap", "source": "task_result",
                    "task_id": self.task_id, "reason": "lineage_incomplete",
                    "data": {"store_unavailable": True}}
            self._lineage_unavailable = True
            if self._lineage_proof is not None:
                ids, roots = self._lineage_proof[0], list(self._lineage_proof[1])
            else:
                ids, roots = frozenset({self.task_id}), sorted(set(candidates), key=str)
        else:
            if self._lineage_unavailable:
                self._lineage_notice = None
            self._lineage_unavailable = False
            bindings = {child_id: row["child_drive_root"] or row["headless_child_drive_root"] for child_id, row in facts.items()}
            ids = frozenset({self.task_id, *bindings})
            candidates.extend(pathlib.Path(child_root) for child_root in bindings.values() if child_root)
            roots = sorted(set(candidates), key=str)
            self._lineage_proof = (ids, tuple(roots))
        changed = ids != self.task_filter_ids or roots != self.roots
        self.filter_grew = self.filter_grew or changed
        self.task_filter_ids, self.roots = ids, roots
        return changed

    def _log_state(self, root: pathlib.Path, source: str) -> Dict[str, Any]:
        key = (str(root), source)
        state = self.logs.get(key)
        if state is None:
            state = {"archives": [], "offset": 0, "ino": None, "lines": 0, "after": -1}
            self.logs[key] = state
        return state

    def dialogue_cut(self) -> dict[tuple, int]:
        return {key: state["after"] for key, state in self.logs.items() if key[1] in _DIALOGUE_SOURCES}

    def after_legacy_cut(self, row: dict, rank: int, cut: dict[tuple, int], previous_ids: frozenset[str]) -> bool:
        if cut and "_dialogue_seq" in row:
            # A newly discovered lineage can also make older stored rows visible.
            return (row["_dialogue_seq"] > cut.get((row["root"], row["source"]), -1)
                    or not self._matches(row["data"], task_ids=previous_ids))
        return row["seq"] > rank

    def take_notices(self) -> List[dict]:
        """The read diagnostics raised since the last take: the lineage gap, then each dialogue
        stream whose archive import is incomplete for a root (once per root and source)."""
        notices = [self._lineage_notice] if self._lineage_notice is not None else []
        self._lineage_notice = None
        notices.extend(self._import_notices.values())
        self._import_notices = {}
        if self._progress_gap:
            notices.append({"type": "history_gap", "source": "progress", "task_id": self.task_id,
                            "reason": "progress_observation_unavailable"})
            self._progress_gap = False
        return notices

    def _note_import(self, root: pathlib.Path, source: str) -> None:
        """Disclose once that ``source`` of ``root`` is still importing (or holds a segment that
        never will be): the merge below the frontier is incomplete, not empty."""
        key = (str(root), source)
        facts = dialogue_coverage(root, source)
        if facts["imported"]:
            self._import_noted.discard(key)
            return
        if key not in self._import_noted:
            self._import_noted.add(key)
            self._import_notices[key] = {
                "type": "history_gap", "source": source, "root": str(root), "task_id": self.task_id,
                "reason": "segment_unimportable" if facts["mismatch"] and not facts["pending"] else "still_importing",
                "data": {"pending": facts["pending"], "mismatch": facts["mismatch"]}}

    def _read_dialogue_delta(self, root: pathlib.Path, source: str,
                             before: int | None) -> List[Tuple[Dict[str, Any], Optional[int], int]]:
        """The task tree's rows stored in one dialogue stream after the recorded coordinate, with
        each row's ``line`` (its durable ordinal + 1; None while the archive import has not settled
        the counts, which ``_note_import`` discloses). Indexed probes, one statement per column, paged."""
        state = self._log_state(root, source)
        rows: List[ds.Row] = []
        after = int(state["after"])
        while True:
            page = ds.task_rows(root, self.task_filter_ids, stream=source, after=after, before=before,
                                limit=_DIALOGUE_BATCH)
            rows.extend(page)
            if len(page) < _DIALOGUE_BATCH:
                break
            after = page[-1].seq
        if rows:
            state["after"] = rows[-1].seq
        self._note_import(root, source)
        try:
            ordinals = ordinals_of(root, source, [row.seq for row in rows]) if rows else {}
        except StoreError:  # the counts below the cutover are not settled: no number is better than a guess
            ordinals = {}
        return [(row.row, ordinals[row.seq].ordinal + 1 if row.seq in ordinals else None, row.seq)
                for row in ds.whole_rows(root, rows)]

    def _read_chain_rows(self, root: pathlib.Path, source: str, parts: tuple,
                         before: int | None = None) -> Tuple[List[Dict[str, Any]], bool]:
        """The lineage's rows appended to one (root, source) chain since the recorded state, and
        whether anything was consumed: a dialogue stream's rows after the recorded coordinate (with
        their lines), or a file chain's bytes, filtered file by file as each is parsed so a replay
        holds matching rows, never every record of the chain; the line count still counts them all.

        Fresh state (a late-discovered log) naturally degenerates to reading the
        whole chain: every archive is "new" and the live offset is 0."""
        if source in _DIALOGUE_SOURCES:
            following = before is not None
            with self._dialogue_read(root, following):
                entries = self._read_dialogue_delta(root, source, before)
            return self._entries_to_rows(root, source, entries, coordinates=following), bool(entries)
        state = self._log_state(root, source)
        live = root.joinpath(*parts)
        prefix = _ROTATED_LOG_PREFIXES.get(source)
        rows: List[Dict[str, Any]] = []
        consumed = False
        if prefix:
            try:
                archive_paths = sorted(
                    (root / "archive").glob(f"{prefix}_*.jsonl"), key=lambda p: p.name
                )
            except OSError:
                archive_paths = []
            if self._created_floor:
                # An archive rotated before the watched task existed cannot
                # contain its rows (an archive's rows predate its rotation
                # stamp), so skip it: bounds the per-tick/merge archive work to
                # the task's lifetime instead of O(system age). Removes no
                # matching rows and touches no cursor positions by construction.
                archive_paths = [
                    path for path in archive_paths
                    if not _archive_stamp_predates(path.name, prefix, self._created_floor)
                ]
            known = set(state["archives"])
            new_archives = [p for p in archive_paths if p.name not in known]
            if new_archives:
                # Rotation: the previous live content now lives in the newest
                # archive(s). Read the first new archive beyond the consumed live
                # offset (or the offset stashed when the inode flip was observed
                # before the archive became visible), the rest fully, then
                # continue on the new live file from 0.
                had_stash = "rotated_offset" in state
                start = state.pop("rotated_offset", state["offset"])
                for index, path in enumerate(new_archives):
                    got, _, _ = _tasks_namespace()._read_live_jsonl_entries(path, start if index == 0 else 0)
                    rows.extend(self._entries_to_rows(root, source, got))
                    consumed = consumed or bool(got)
                    state["archives"].append(path.name)
                if not (had_stash and len(new_archives) == 1):
                    # No stash: offset/ino still describe the OLD live file (now
                    # the archive), so restart on the new live file from 0.
                    # With a consumed stash and exactly one new archive, the
                    # recorded offset/ino already track the NEW live file the
                    # follower partially consumed on the stash tick — resetting
                    # to 0 would re-emit those rows (P2 review, fix 2).
                    state["offset"] = 0
                    state["ino"] = None
        try:
            live_stat = live.stat()
        except OSError:
            return rows, consumed
        if (state["ino"] is not None and live_stat.st_ino != state["ino"]) or (
            live_stat.st_size < state["offset"]
        ):
            # Live file replaced/shrank but its archive is not visible yet: stash
            # the consumed offset for the archive suffix and restart on the new
            # live file. (Any resulting duplicate rows sort at-or-before the
            # emitted tail, which forces a full re-merge — the honest fallback.)
            if prefix and "rotated_offset" not in state:
                state["rotated_offset"] = state["offset"]
            state["offset"] = 0
        got, new_offset, ino = _tasks_namespace()._read_live_jsonl_entries(live, state["offset"])
        state["offset"], state["ino"] = new_offset, ino
        rows.extend(self._entries_to_rows(root, source, got))
        return rows, consumed or bool(got)

    def _entries_to_rows(self, root: pathlib.Path, source: str, entries: List[Any], *,
                         coordinates: bool = False) -> List[Dict[str, Any]]:
        """Events for the entries that match the lineage filter: a file chain's entries are
        numbered as they are consumed; a dialogue row carries its own ``line`` (or none)."""
        state = self._log_state(root, source)
        rows: List[Dict[str, Any]] = []
        for item in entries:
            if source in _DIALOGUE_SOURCES:
                entry, line, coordinate = item
            else:
                state["lines"] += 1
                entry, line, coordinate = item, state["lines"], None
            if not self._matches(entry):
                continue
            event = _event_from_log_entry(source, line or 0, entry, root)
            if line is None:
                event.pop("line")  # unknown while the archive import settles the counts (disclosed once)
            if coordinates:
                event["_dialogue_seq"] = coordinate  # private to the following legacy merge
            if self.suppress_task_done and event.get("type") == "task_done":
                continue
            if (key := replica_key(entry)) is not None:
                if key in self.replicas:
                    continue
                self.replicas.add(key)
            rows.append(event)
        return rows

    def _matches(self, entry: dict, *, task_ids: frozenset[str] | None = None) -> bool:
        ids = self.task_filter_ids if task_ids is None else task_ids
        return (str(entry.get("task_id") or "") in ids
                or str(entry.get("subagent_task_id") or "") in ids
                or str(entry.get("parent_task_id") or "") == self.task_id
                or str(entry.get("root_task_id") or "") == self.task_id)

    def full_merge(self, *, following: bool = False) -> List[Dict[str, Any]]:
        """Full archive-aware merge; rebuilds ALL follow state from scratch."""
        self.logs = {}
        self.roots = []
        self.replicas = set()
        self.task_filter_ids = frozenset({self.task_id})
        # The process-local stat memo survives a connection/replay rebuild.
        # A replay rebuilds log positions, not the live follower's prior proof.
        self.refresh_result()
        self.queue_snapshot_changed()
        self._discover_roots()
        if following and self.result_is_final():
            self.capture_progress_cut()
        rows, _ = self._read_chains(following=following)
        if self.result:
            rows.append({
                "source": "task_result",
                "line": 0,
                "ts": str(self.result.get("ts") or ""),
                "type": "task_result",
                "task_id": self.task_id,
                "data": public_task_result(self.result),
            })
        _rank_replay(rows)
        self.filter_grew = False  # the merge above read every consumed byte anew
        return rows

    def poll(self, *, following: bool = False) -> tuple[List[Dict[str, Any]], bool]:
        """One follow tick: (new rows sorted by (ts, source, line), advanced?)."""
        changed = self._discover_roots()
        rows, advanced = self._read_chains(following=following)
        rows.sort(key=_event_sort_key)
        return rows, advanced or changed

    @contextmanager
    def _dialogue_read(self, root: pathlib.Path, following: bool):
        try:
            yield
        except StoreBusy as exc:
            # Enforced rollback journals can exclude readers through SQLite
            # itself. A generic StoreBusy or a body/commit failure is not proof.
            # Check physical ownership, not a queued offer or idle retry debt.
            if (following and exc.reason == "contention" and getattr(exc, "store_phase", None) == "acquire"
                    and (exc.lock_name == ds.LOCK_NAME
                         or (exc.lock_name is None and busy(exc.__cause__, exact=True)))):
                from ouroboros.dialogue_retry import pending_across
                from supervisor.progress_writer import physical_pending_for

                bound = dialogue_root(root)
                ids = self.task_filter_ids
                if (physical_pending_for(bound, ids)
                        or pending_across(frozenset({bound.key}), ids, in_flight_only=True)):
                    raise _ProgressReadPending from exc
            raise

    def _following_end(self, root: pathlib.Path, source: str) -> int:
        with self._dialogue_read(root, True):
            return ds.stream_end(root, source)

    def _chat_bounds(self, following: bool) -> dict[pathlib.Path, int]:
        # A newly committed chat answer must not enter a pass whose earlier
        # progress read has already pinned its end, including across roots.
        return {root: self._following_end(root, "chat") for root in self.roots} if following else {}

    def _read_chains(self, *, dialogue_only: bool = False, following: bool = False) -> tuple[List[Dict[str, Any]], bool]:
        rows, consumed = [], False
        chat_bounds = self._chat_bounds(following)
        for root, sources in self._scan_order(following):
            for source, parts in sources:
                if not dialogue_only or source in _DIALOGUE_SOURCES:
                    end = chat_bounds.get(root) if source == "chat" else (
                        self._following_end(root, source) if following and source == "progress" else None)
                    batch, advanced = self._read_chain_rows(root, source, parts, end)
                    rows.extend(batch)
                    consumed |= advanced
        return rows, consumed

    def _scan_order(self, following: bool):
        if not following:
            return ((root, _LOG_SOURCES) for root in self.roots)
        files = tuple(item for item in _LOG_SOURCES if item[0] not in _DIALOGUE_SOURCES)
        return chain(((root, (item,)) for item in _LOG_SOURCES if item[0] in _DIALOGUE_SOURCES for root in self.roots),
                     ((root, files) for root in self.roots))


def _cursor_input(value: Any) -> Dict[str, Any]:
    """Validate only the versioned transport; paths never select read authority."""
    if value is None:
        return {"v": 2, "seq": 0, "view": "", "positions": {}}
    if value["v"] != 2 or value["seq"] < 0:
        raise ValueError("cursor version or sequence is invalid")
    if not value["view"]:
        raise ValueError("cursor view or positions is invalid")
    for root, sources in value["positions"].items():
        if not isinstance(root, str) or not isinstance(sources, dict):
            raise ValueError("cursor root positions must be objects")
        if any(source not in _ROTATED_LOG_PREFIXES or type(offset) is not int or offset < 0
               for source, offset in sources.items()):
            raise ValueError("cursor source position is invalid")
    return value


class _TaskEventCursorFollower(_TaskEventFollower):
    """Physical append positions over immutable archives plus the live file.

    Positions count the complete chain, independently of creation-floor skips.
    No timestamp sorting or history-sized event batches occur on this path.
    Archives must remain immutable and retained: a shorter/unreadable chain
    refuses continuation. Manual prefix removal masked by new appended bytes
    cannot be detected by this offset protocol and is outside its guarantee.
    """

    def __init__(self, drive_root: pathlib.Path, task_id: str, cursor: dict, *, following: bool = False) -> None:
        super().__init__(drive_root, task_id)
        self.seq = cursor["seq"]
        self.view = cursor["view"]
        self.following = following
        self.positions = {root: dict(sources) for root, sources in cursor["positions"].items()}
        # The current pass's read budget (a ``time.monotonic`` instant; None reads each pass whole,
        # without slice checkpoints), whether the last pass reached every source's pinned end before
        # that budget ran out, and when this request last sent a frame.
        self.pass_deadline: Optional[float] = None
        self.pass_complete = True
        self._last_frame = time.monotonic()

    def checkpoint(self) -> dict:
        return {"v": 2, "seq": self.seq, "view": self.view,
                "positions": {root: dict(sources) for root, sources in self.positions.items()}}

    def envelope(self, event: dict, *, identity: str = "", delivery: bool = True) -> dict:
        if delivery:
            self.seq += 1
        self._last_frame = time.monotonic()  # every envelope becomes one frame of the stream
        return {**event, "seq": self.seq, "event_id": identity, "cursor": self.checkpoint()}

    def checkpoint_event(self) -> dict:
        return self.envelope({"type": "cursor_checkpoint", "task_id": self.task_id}, delivery=False)

    def _slice_frame(self) -> Optional[dict]:
        """At a fully processed row boundary of a budgeted pass: the checkpoint owed after a slice
        without a frame, or the one that ends the pass because its budget is spent, which turns
        ``pass_complete`` False; None when the pass reads on silently."""
        if self.pass_deadline is None:
            return None
        now = time.monotonic()
        if now >= self.pass_deadline:
            self.pass_complete = False
        elif now - self._last_frame < _PASS_SLICE_SEC:
            return None
        return self.checkpoint_event()

    def refresh_view(self) -> Optional[dict]:
        self.refresh_result()
        self._discover_roots()
        facts = {"task_id": self.task_id, "task_ids": sorted(self.task_filter_ids),
                 "roots": [str(root) for root in self.roots],
                 "suppress_task_done": self.suppress_task_done, "creation_floor": self._created_floor}
        view = hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
        expected = {str(root): {source: 0 for source, _parts in _LOG_SOURCES} for root in self.roots}
        changed = bool(self.view) and view != self.view
        if not self.view or changed:
            self.positions = expected
        elif (set(self.positions) != set(expected)
              or any(set(self.positions[root]) != set(sources) for root, sources in expected.items())):
            raise ValueError("cursor positions do not cover this view")
        self.view = view
        if changed:
            return self.envelope({"type": "cursor_replay", "task_id": self.task_id,
                                  "reason": "view_changed"}, delivery=False)
        return None

    def read_events(self, *, dialogue_only: bool = False):
        """Close each bounded read before yielding its rows and per-row cursors.

        The buffer is at most 64 KiB plus one complete line. A single large
        JSONL record keeps its existing support; history is never one batch.
        Each source's logical EOF is pinned for this pass; later appends wait
        for the next pass so a busy source cannot starve the rest of the view.
        A budgeted pass checks its clock after each bounded read (``_slice_frame``),
        so it can stop there, but only after it has made that read's progress.
        """
        self.pass_complete = True
        for notice in self.take_notices():
            yield self.envelope(notice, delivery=False)
        skipped = False  # a skipped replica's position, which only a frame carries to the client
        chat_bounds = self._chat_bounds(self.following)
        for root, sources in self._scan_order(self.following):
            for source, parts in sources:
                if source in _DIALOGUE_SOURCES:
                    with self._dialogue_read(root, self.following):
                        end = chat_bounds.get(root) if source == "chat" else None
                        yield from self._read_dialogue_events(root, source, end)
                    if not self.pass_complete:
                        return
                    continue
                if dialogue_only:
                    continue
                live = root.joinpath(*parts)
                position = self.positions[str(root)][source]
                snapshot: dict = {}
                if position == 0 and self._created_floor:
                    # Skip the known pre-birth prefix by the sizes this pass captures, not by
                    # a walk of its own; ``sequential`` opens none of the old archives.
                    with jsonl_chain_handles(live, strict=True, snapshot=snapshot, sequential=True):
                        for path, stat, _was_live in snapshot["entries"]:
                            if not _archive_stamp_predates(path.name, source, self._created_floor):
                                break
                            position += stat.st_size
                    self.positions[str(root)][source] = position
                while not snapshot or position < snapshot["total"]:
                    before = position
                    with jsonl_chain_handles(live, strict=True, start_offset=position,
                                             snapshot=snapshot) as handles:
                        end_position = snapshot["total"]
                        if not handles:
                            break
                        path, handle = handles[0]
                        remaining = os.fstat(handle.fileno()).st_size - handle.tell()
                        snapshot_cut = remaining > end_position - position
                        remaining = min(remaining, end_position - position)
                        if (path != live and self._created_floor
                                and _archive_stamp_predates(path.name, source, self._created_floor)):
                            position += remaining
                            self.positions[str(root)][source] = position
                            continue
                        data = handle.read(min(64 * 1024, remaining))
                        if data and not data.endswith(b"\n") and len(data) < remaining:
                            data += handle.readline(remaining - len(data))
                    for raw in io.BytesIO(data):
                        if not raw.endswith(b"\n") and (path == live or snapshot_cut):
                            break  # an append still owns this unfinished row
                        row_start = position
                        position += len(raw)
                        self.positions[str(root)][source] = position
                        identity = json.dumps([str(root), source, row_start], separators=(",", ":"))
                        try:
                            if not raw.endswith(b"\n"):
                                raise ValueError("incomplete_archive_line")
                            if not raw.strip():
                                continue
                            entry = json.loads(raw.decode("utf-8"))
                            if not isinstance(entry, dict):
                                raise ValueError("non_object_line")
                        except (ValueError, UnicodeDecodeError):
                            yield self.envelope({"type": "history_gap", "source": source,
                                "root": str(root), "task_id": self.task_id,
                                "reason": "invalid_archive_line" if path != live else "invalid_jsonl_line"},
                                identity=identity, delivery=False)
                            continue
                        if not self._matches(entry):
                            continue
                        event = _event_from_log_entry(source, 0, entry, root)
                        # Legacy ``line`` counts parsed rows. A resumed byte
                        # reader cannot reconstruct that count without replay.
                        event.pop("line")
                        if self.suppress_task_done and event["type"] == "task_done":
                            continue
                        if (key := replica_key(entry)) is not None:  # one per connection; a cursor resumed between
                            if key in self.replicas:                   # the two copies' frames shows both (disclosed)
                                skipped = True
                                continue
                            self.replicas.add(key)
                        skipped = False
                        yield self.envelope(event, identity=identity)
                    if position == before:
                        break
                    if (frame := self._slice_frame()) is not None:
                        yield frame
                        if not self.pass_complete:
                            return
        if skipped:  # a cut in the idle window after the pass would otherwise re-read the copy it skipped
            yield self.checkpoint_event()

    def _read_dialogue_events(self, root: pathlib.Path, source: str, end: int | None = None):
        """One pass over a dialogue stream from the cursor's coordinate: the task tree's rows and
        the lines the import skipped, in coordinate order, each moving the position to its exact
        end. The pass ends at the stream's end pinned when it began, so later appends wait for
        the next pass, or at the archive import's frontier: a pending segment that may hold the
        task's rows is disclosed once and never crossed (a segment proven to predate the task's
        creation holds none and is stepped over), so no row is ever skipped."""
        key = str(root)
        position = self.positions[key][source]
        if end is None:
            end = ds.stream_end(root, source)
        if position > end:
            raise ValueError("cursor position is beyond the dialogue stream")
        bound, waiting = end, False
        for segment in pending_segments(root):
            if segment["stream"] != source or int(segment["base"]) + int(segment["size"]) <= position:
                continue
            if self._created_floor and _archive_stamp_predates(segment["name"], source, self._created_floor):
                continue  # rotated before the task existed: none of its rows; the probes find nothing there
            bound, waiting = min(bound, max(position, int(segment["base"]))), True
            break
        if waiting and (key, source) not in self._import_noted:
            self._import_noted.add((key, source))
            yield self.envelope({"type": "history_gap", "source": source, "root": key, "task_id": self.task_id,
                                 "reason": "still_importing"}, delivery=False)
        elif not waiting:
            self._import_noted.discard((key, source))
        if bound > position and ds.range_coverage(root, source, lower=position, upper=bound)["mismatch"]:
            yield self.envelope({"type": "history_gap", "source": source, "root": key, "task_id": self.task_id,
                                 "reason": "segment_unimportable"}, delivery=False)
        keys = [(column, task) for task in sorted(self.task_filter_ids) for column in _TASK_COLUMNS]
        skipped = list(skipped_between(root, source, position, bound)) if bound > position else []
        lower = position
        while lower < bound:
            rows = ds.probe_rows(root, source, keys, lower=lower, before=bound, limit=_DIALOGUE_BATCH, newest_first=False)
            for row in ds.whole_rows(root, rows):
                while skipped and skipped[0].seq < row.seq:
                    gap = skipped.pop(0)
                    self.positions[key][source] = gap.end
                    yield self.envelope({"type": "history_gap", "source": source, "root": key, "task_id": self.task_id,
                                         "reason": "invalid_archive_line"},
                                        identity=json.dumps([key, source, gap.seq], separators=(",", ":")), delivery=False)
                self.positions[key][source] = row.end
                entry = row.row
                if not self._matches(entry):
                    continue
                event = _event_from_log_entry(source, 0, entry, root)
                event.pop("line")  # v2 rows carry a coordinate identity, never a count
                if self.suppress_task_done and event["type"] == "task_done":
                    continue
                yield self.envelope(event, identity=json.dumps([key, source, row.seq], separators=(",", ":")))
            if len(rows) < _DIALOGUE_BATCH:
                break
            lower = rows[-1].seq + 1
            if (frame := self._slice_frame()) is not None:  # positions sit at the page's last row
                yield frame
                if not self.pass_complete:
                    return
        for gap in skipped:
            self.positions[key][source] = gap.end
            yield self.envelope({"type": "history_gap", "source": source, "root": key, "task_id": self.task_id,
                                 "reason": "invalid_archive_line"},
                                identity=json.dumps([key, source, gap.seq], separators=(",", ":")), delivery=False)
        self.positions[key][source] = bound


async def _api_task_events_v2(request: Request, task_id: str):
    try:
        body = await request.json()
        if errors := validate_ingress(body, TaskEventsRequest):
            return JSONResponse({"error": f"invalid request body: {errors[0]}",
                                 "schema_errors": errors[:8]}, status_code=400)
        cursor = _cursor_input(body.get("cursor"))
        wait = body.get("wait", 30)
        if type(wait) is not int or not 0 <= wait <= 120:
            raise ValueError("wait must be an integer from 0 to 120 seconds")
    except (ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    drive_root = request_drive_root(request)
    if not load_task_result(drive_root, task_id):
        return JSONResponse({"error": "task not found", "task_id": task_id}, status_code=404)
    follower = _TaskEventCursorFollower(drive_root, task_id, cursor, following=wait > 0)

    async def stream():
        deadline = time.monotonic() + wait
        first = True
        after_progress = False
        try:
            while True:
                replay = await asyncio.to_thread(follower.refresh_view)
                if replay:
                    yield _sse(replay, event_id=follower.seq)
                follower.pass_deadline = max(deadline, time.monotonic() + _PASS_SLICE_SEC)
                terminal = follower.result_is_final()
                catchup = after_progress and terminal and not replay
                if terminal and wait > 0 and not catchup:
                    await asyncio.to_thread(follower.capture_progress_cut)
                rows = follower.read_events(dialogue_only=True) if catchup else follower.read_events()
                try:
                    while True:
                        event = await run_sync_to_completion(next, rows, None)
                        if event is None:
                            break
                        yield _sse(event, event_id=event["seq"])
                finally:
                    rows.close()
                if not follower.pass_complete:
                    break  # its checkpoint ended the request: a result waits for a whole pass
                if terminal and wait > 0 and not catchup:
                    if await follower.wait_for_progress(deadline):
                        yield _sse(follower.checkpoint_event(), event_id=follower.seq)
                        break
                    # The whole publication may have occurred between the two
                    # reads. Catch up even when neither sees a pending slot.
                    after_progress = True
                    continue
                after_progress = False
                if first or terminal:
                    result = (await follower.materialized_result() if terminal
                              else public_task_result(follower.result))
                    event = follower.envelope({"source": "task_result", "type": "task_result",
                        "task_id": task_id, "data": result})
                    # Synthetic result snapshots have no log identity. They are
                    # always consumed, including the fresh terminal materialization.
                    yield _sse(event, event_id=follower.seq)
                    first = False
                if terminal:
                    break
                if time.monotonic() >= deadline:
                    yield _sse(follower.checkpoint_event(), event_id=follower.seq)
                    break
                await asyncio.sleep(_FOLLOW_POLL_SEC)
        except _ProgressReadPending:
            yield _sse(follower.checkpoint_event(), event_id=follower.seq)
        except (OSError, ValueError, StoreError) as exc:
            event = follower.envelope({"type": "error", "task_id": task_id,
                "error": str(exc), "reason": "cursor_unavailable"}, delivery=False)
            yield _sse(event, event_id=follower.seq)

    return StreamingResponse(stream(), media_type="text/event-stream")


def iter_task_events(drive_root: pathlib.Path, task_id: str) -> List[Dict[str, Any]]:
    """Return synthesized replayable events for a task from the dialogue store and the file logs.

    The dialogue streams answer the task tree's rows by indexed probe; each rotated file log's
    ``archive/<prefix>_*.jsonl`` chain is read oldest-first before the live file, so a rotation
    never erases replay history. Also the SSE initial-replay/re-merge path."""
    return _TaskEventFollower(drive_root, task_id).full_merge()


def _event_from_log_entry(source: str, line_no: int, entry: Dict[str, Any], root: pathlib.Path) -> Dict[str, Any]:
    event_type = str(entry.get("type") or source)
    if source == "progress":
        event_type = "progress"
    elif source == "chat":
        event_type = "message"
    elif source == "tools":
        # A call's start and wait-ended rows keep their own type (#1316): only the
        # settlement is a "tool_call" event, so a replay counts each call once.
        event_type = event_type if event_type in {"tool_call_started", "tool_call_timeout"} else "tool_call"
    data = dict(entry)
    data = public_task_result(
        data,
        include_outcome_axes=any(key in data for key in ("status", "outcome_axes", "result_status", "loop_outcome")),
    )
    return {
        "source": source,
        "line": line_no,
        "ts": str(entry.get("ts") or ""),
        "type": event_type,
        "task_id": str(entry.get("task_id") or ""),
        "root": str(root),
        "data": data,
    }


def _is_workspace_result(result: Dict[str, Any]) -> bool:
    return bool(str(result.get("workspace_root") or "").strip() or str(result.get("workspace_mode") or "").strip())


def _sse(event: Dict[str, Any], *, event_id: int) -> str:
    payload = json_dumps_utf8(event, ensure_ascii=False)
    return f"id: {event_id}\nevent: task_event\ndata: {payload}\n\n"


__all__ = ["api_task_events", "iter_task_events"]
