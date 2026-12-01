"""A small Windows time lens for the live-call ledger writes (#3715), with a safe reader for this one G14/G48 job.

It measures, on the unchanged product, only what the diagnostic names:

* ``live_usage.reserve_live_response`` and ``live_usage.settle_live_response``
  -- the synchronous call-loop reservation and settlement;
* ``live_usage.settle_connection_usage`` -- the background connection
  recording, which the ledger's own writer thread runs;
* ``live_usage.check_live_budget`` -- the control loop's periodic budget
  read, wrapped so it stands apart from other outside work and can be
  compared with reserve and settle; the write acquire's ``BEGIN IMMEDIATE``
  now names its own ``BEGIN_IMMEDIATE`` bucket, apart from a plain ``BEGIN``;
* ``ConversationHost.checkpoint``, every boundary under its own name and
  its execution role (``host.checkpoint:ready:loop`` on the call event
  loop, ``host.checkpoint:ready:worker`` inside an ``asyncio.to_thread``
  offload), so 'ready' is never glued to the others and the call loop's
  inline checkpoints stay apart from the mailbox-drain and teardown
  offloads (v2 merged them under one label and their times hid each other);
* ``ConversationHost.response_done`` -- the synchronous call-loop work
  between settle and checkpoint, which v2 left outside every segment (the
  opening-turn density write included);

and for each of those segments the inclusive wall time of every outermost
call of that label on its thread, plus the class and duration of every SQL
statement attributed to the innermost segment open on the calling thread.
Wall times can overlap across labels or threads; do not add them. The read transaction's
snapshot acquisition -- the read lock wait, which ``store.transaction``
takes on its first SELECT after a plain ``BEGIN``, not on the BEGIN -- is
kept in its own ``SELECT_SNAPSHOT`` bucket, so a slow acquire can not hide
inside the body's ordinary SELECT work (v2 mixed them).

Each segment's thread breakdown is a fact, not a name: a row is ``loop``
only when a running event loop is in that thread at record time; the
product's dedicated writer threads are identified by the pool names that
are their identity by construction (``call-connection-ledger_0`` and its
already-normalized ``call-connection-ledger`` both denote the ledger).

The lens writes a start and a measurement snapshot to each worker's own fsynced
journal. A snapshot from fixture teardown is not a pytest verdict. The public
reader pairs these snapshots with the existing pytest controller's safe reports
(incremental when its final export is missing), and keeps incomplete nodes
unknown. A worker reaching session finish also writes its per-site acquire/body/
commit / call-chain table. No worker publishes directly.

Between the two, a worker's heartbeat thread appends a small ``partial``
snapshot of the open node at a slow fixed interval. A partial is not a
completed call's duration: its walls were still growing when it was taken,
and the full teardown measurement always wins over it. One heartbeat row
per interval keeps no measurer I/O on the SQL hot path, and the measurer's
own bookkeeping is outside every measured wall.

The heartbeat's own journal write may be slow -- an fsync is not free -- so
it never happens under the counters' lock. Each row is assembled as a
detached snapshot under that lock and written after the lock is released; a
second lock serializes the journal file alone. A slow journal therefore
delays no counter and no measured statement.

The second phase does not import the lens. Its serial pytest runs through
safe_test, whose live display is redirected to runner-only files. The reader
extracts only the three authored marker shapes from safe_test's canonical child
stdout.bin and reads the phase's own pytest evidence for outcomes, start and
finish markers, and the last reported phase. Missing markers prove no absence
of execution. Nothing replays a command or prints raw streams, JUnit,
assertion messages, arbitrary labels or runner paths.

No ``store_timing.metered()`` is used. A nested meter moves the active
ContextVar and splits the transaction record between the outer and the inner
scope: this lens keeps no private meter at all -- its per-segment buckets
come from an explicit thread-local stack, counts only add, and a nested
segment simply takes precedence for the statements inside it.

One boundary is inherent to wrapping attributes on the defining module: a
caller that resolved its reference at import time (a frozen ``from``-import)
would bypass the lens. The product's real call sites all resolve at call
time -- function-level imports inside ``ConversationHost.response_started``
and ``response_done``, the ledger writer's own module-global
``settle_connection_usage``, and method dispatch for ``checkpoint`` and
``response_done`` -- which is exactly what the lens is built for; the
record's ``wrapped`` list makes visible what was wrapped, and the segment
rows make visible what was seen.

The snapshot-probe marker is keyed by (thread, connection id) and lives for
the run: a connection freed and a new one allocated at the same address
would inherit its marker. In the measured paths each connection lives for
the whole test, so this stays a boundary, not a defect.

The module imports without pytest installed, and ``python tests/ci_diag3715.py``
runs a short synthetic self-check of that arithmetic on fake objects -- no
product import, no database, no repetition of the original experiments.

The manual workflow at .github/workflows/ci.yml owns the two phase invocations.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

try:  # the module stays importable without pytest, for the local self-check
    import pytest
except ImportError:  # pragma: no cover - exercised only by the self-check
    pytest = None  # type: ignore[assignment]

ENV_NODES = "OURO_DIAG_3715_NODES"
ENV_RECORD = "OURO_DIAG_3715_REPORT"
ENV_PARTIAL_SEC = "OURO_DIAG_3715_PARTIAL_SEC"
OUTSIDE = "outside"
SNAPSHOT = "SELECT_SNAPSHOT"

#: The SQL statement classes this lens names. Only the leading keyword of a
#: statement (and, when it is BEGIN, the one word IMMEDIATE after it) is
#: ever read; the statement itself is discarded unread.
SQL_CLASSES = (
    "SELECT", "INSERT", "UPDATE", "DELETE", "REPLACE", "BEGIN", "COMMIT",
    "ROLLBACK", "PRAGMA", "CREATE", "DROP", "ALTER", "WITH", "ANALYZE", "VACUUM",
)

#: The measured segments: (module, attribute, fixed label or None). ``None``
#: builds the label per call, so ``checkpoint('ready')`` on the call loop is
#: reported apart from the same boundary inside an offload (v2 glued them
#: all into one segment).
SEGMENTS: Tuple[Tuple[str, str, Optional[str]], ...] = (
    ("ouroboros.live_usage", "reserve_live_response", "live_usage.reserve_live_response"),
    ("ouroboros.live_usage", "settle_live_response", "live_usage.settle_live_response"),
    ("ouroboros.live_usage", "settle_connection_usage", "live_usage.settle_connection_usage"),
    ("ouroboros.live_usage", "check_live_budget", "live_usage.check_live_budget"),
    ("ouroboros.live_conversation", "ConversationHost.checkpoint", None),
    ("ouroboros.live_conversation", "ConversationHost.response_done", "host.response_done"),
)

#: The thread roles a segment row can carry. They are facts recorded at call
#: time -- ``loop`` only with a running event loop in that thread -- never
#: thread-name classes; the public reader accepts no other key.
THREAD_ROLES: Tuple[str, ...] = ("main", "loop", "worker", "ledger", "transcript")

#: The modules whose ``sqlite3.Connection`` subclasses are the product's own
#: connections. ``store.counted_connect`` builds every connection, the usage
#: store included, from ``store._StoreConnection``.
CONNECTION_MODULES = ("ouroboros.store", "ouroboros.usage_store")

_selected: Optional[Set[str]] = None
_node_id = ""  # the open test's node id, "" between tests
_nodes: Dict[str, Dict[str, Any]] = {}
_wrapped: Dict[str, List[str]] = {"segments": [], "connections": []}
_local = threading.local()
_lock = threading.Lock()  # counters and the detached snapshots within this worker
#: Serializes this worker's journal writes alone. It is deliberately not
#: ``_lock``: a journal write (an fsync) must never hold the counters'
#: lock, or the diagnostic would delay the very code it measures.
_journal_lock = threading.Lock()
#: (thread id, connection id) -> the last statement's (class, IMMEDIATE),
#: held for the run: the read snapshot is taken on the first SELECT after a
#: plain BEGIN (``store.transaction``), so that SELECT is the probe.
_last_begin: Dict[Tuple[int, int], Tuple[str, bool]] = {}


def selected_nodes() -> Set[str]:
    """The node ids this run measures; empty means the lens stays inert."""
    global _selected
    if _selected is None:
        raw = os.environ.get(ENV_NODES, "")
        parts = [part.strip() for chunk in raw.splitlines() for part in chunk.split()]
        _selected = {part for part in parts if part}
    return _selected


def sql_head(sql: Any) -> Tuple[str, bool]:
    """(the statement's class, whether it began ``BEGIN IMMEDIATE``).

    The statement's text is read only for its first word and, when that is
    BEGIN, the one word after it; everything else is dropped unread.
    """
    try:
        parts = str(sql).strip().split(None, 2)
    except Exception:
        return ("OTHER", False)
    if not parts:
        return ("OTHER", False)
    word = parts[0].upper()
    if word not in SQL_CLASSES:
        return ("OTHER", False)
    return (word, len(parts) > 1 and parts[1].upper() == "IMMEDIATE")


def sql_class(sql: Any) -> str:
    """The class of a SQL statement: its leading keyword, or ``OTHER``."""
    return sql_head(sql)[0]


def _boundary_name(value: Any) -> str:
    """A checkpoint boundary reduced to a short static token, never data."""
    if value is None:
        return "unknown"
    try:
        text = str(value)
    except Exception:
        return "unknown"
    kept = "".join(char if char.isalnum() or char in "-_" else "" for char in text[:24])
    return kept or "unknown"


def _on_event_loop() -> bool:
    """True when this thread is inside a running event loop."""
    try:
        return asyncio.get_running_loop() is not None
    except Exception:
        return False


def _segment_thread_role() -> str:
    """The calling thread's role, by fact rather than by name.

    A running event loop in this thread is the loop role, whatever the
    thread is called: the default executor names its threads ``asyncio_N``
    whether or not a loop runs in them, so the name alone proves nothing.
    The dedicated writer threads are identified by the pool names that are
    their identity by construction (``call-connection-ledger_0`` and the
    normalized ``call-connection-ledger`` both denote the ledger writer).
    Everything else without a loop is worker work -- an offload -- with
    the main thread named as such.
    """
    if _on_event_loop():
        return "loop"
    name = threading.current_thread().name
    if name == "MainThread":
        return "main"
    if name.startswith(("live-usage", "live-ledger", "usage-ledger", "call-connection-ledger")):
        return "ledger"
    if name in ("call-wire-journal", "run-transcript", "live-transcript"):
        return "transcript"
    return "worker"


def checkpoint_label(*args: Any, **kwargs: Any) -> str:
    """``host.checkpoint:<boundary>:<loop|worker>``: each boundary and each
    execution role under its own name."""
    boundary = args[1] if len(args) > 1 else kwargs.get("boundary")
    role = "loop" if _on_event_loop() else "worker"
    return f"host.checkpoint:{_boundary_name(boundary)}:{role}"


def _stack() -> List[str]:
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = []
        _local.stack = stack
    return stack


def _state(nodeid: str) -> Dict[str, Any]:
    """The node's mutable state. Callers hold ``_lock``."""
    state = _nodes.get(nodeid)
    if state is None:
        state = {"segments": {}}
        _nodes[nodeid] = state
    return state


def _new_segment() -> Dict[str, Any]:
    return {"calls": 0, "total_s": 0.0, "max_s": 0.0, "threads": {}, "sql": {}}


def _record_segment(label: str, elapsed: float) -> None:
    """One measured call: its wall time added to the open node's segment.

    Counts only add -- nothing is overwritten. A segment's wall time includes
    nested measured calls; statements are attributed to the innermost segment
    open on the calling thread. The thread key is the recorded role, a fact.
    """
    if not _node_id:
        return
    thread = _segment_thread_role()
    with _lock:
        segment = _state(_node_id)["segments"].setdefault(label, _new_segment())
        segment["calls"] += 1
        segment["total_s"] += elapsed
        segment["max_s"] = max(segment["max_s"], elapsed)
        segment["threads"][thread] = segment["threads"].get(thread, 0.0) + elapsed


def _record_statement(label: str, kind: str, head: str, immediate: bool,
                      elapsed: float, snapshot: bool) -> None:
    """One SQL statement's class and duration, added to the open node.

    The statement's class and its one IMMEDIATE word arrive here already
    read by ``sql_head``; nothing else of the statement ever reaches this
    function's storage. ``snapshot`` moves the one SELECT that acquires the
    read transaction's snapshot out of the plain SELECT bucket, and a write
    acquire's ``BEGIN IMMEDIATE`` lands in ``BEGIN_IMMEDIATE``, apart from
    a plain ``BEGIN``.
    """
    if not _node_id:
        return
    with _lock:
        segment = _state(_node_id)["segments"].setdefault(label, _new_segment())
        name = f"{kind}.{SNAPSHOT if snapshot else 'BEGIN_IMMEDIATE' if head == 'BEGIN' and immediate else head}"
        bucket = segment["sql"].setdefault(name, {"count": 0, "total_s": 0.0, "max_s": 0.0})
        bucket["count"] += 1
        bucket["total_s"] += elapsed
        bucket["max_s"] = max(bucket["max_s"], elapsed)


def make_wrapper(original: Any, label: Any) -> Any:
    """A wrapper timing one call of ``original`` under ``label``.

    ``label`` is a fixed string or a callable receiving the call's arguments
    (the checkpoint's boundary and role name its own segment).
    """
    fixed = label if isinstance(label, str) else None

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        name = fixed or label(*args, **kwargs)  # type: ignore[operator]
        stack = _stack()
        # Host-to-view dispatch re-enters response_done on the same thread.
        # Keep the nesting for SQL attribution, but time that label only once.
        started = None if name in stack else time.perf_counter()
        stack.append(name)
        try:
            return original(*args, **kwargs)
        finally:
            stack.pop()
            if started is not None:
                _record_segment(name, time.perf_counter() - started)

    wrapper.__name__ = getattr(original, "__name__", "measured")
    wrapper.__doc__ = getattr(original, "__doc__", None)
    wrapper._diag3715 = True  # type: ignore[attr-defined]
    return wrapper


def make_execute_wrapper(base: Any) -> Any:
    """A wrapper timing every SQL statement of a connection class.

    Only the statement's class and duration are kept; the statement's text
    is dropped at once, except the two leading words when the first is BEGIN
    (the second says whether the acquire is IMMEDIATE, and a BEGIN IMMEDIATE
    names its own bucket). The first SELECT
    after a plain BEGIN is the read transaction's snapshot acquisition --
    the read lock wait, which ``store.transaction`` takes on that SELECT,
    not on the BEGIN -- so it lands in ``SELECT_SNAPSHOT`` instead of hiding
    a slow acquire inside the body's ordinary SELECT bucket.
    """

    def execute(self: Any, sql: Any, *args: Any, **kwargs: Any) -> Any:
        stack = getattr(_local, "stack", None)
        label = stack[-1] if stack else OUTSIDE
        head, immediate = sql_head(sql)
        snapshot = False
        with _lock:
            key = (threading.get_ident(), id(self))
            if head == "SELECT" and _last_begin.get(key) == ("BEGIN", False):
                snapshot = True
            _last_begin[key] = (head, immediate)
        started = time.perf_counter()
        try:
            return base(self, sql, *args, **kwargs)
        finally:
            try:
                _record_statement(label, getattr(self, "_store_kind", None) or "other",
                                  head, immediate, time.perf_counter() - started, snapshot)
            except Exception:
                pass

    execute._diag3715 = True  # type: ignore[attr-defined]
    execute.__name__ = "execute"
    return execute


def install(patcher: Any) -> None:
    """Wrap the measured segments and the product's connection classes.

    The ``patcher`` is pytest's ``monkeypatch`` (or the self-check's stub):
    everything is undone with the test, and what was actually wrapped is
    recorded, so an unwrapped segment shows in the record instead of
    silently producing no data.
    """
    wrapped_segments: List[str] = []
    wrapped_connections: List[str] = []
    for module_name, attribute, label in SEGMENTS:
        try:
            module = __import__(module_name, fromlist=["*"])
            owner: Any = module
            name = attribute
            if "." in attribute:  # an attribute of a class, not a module
                class_name, name = attribute.split(".", 1)
                owner = getattr(module, class_name, None)
                if owner is None:
                    continue
            original = getattr(owner, name, None)
            if original is None or getattr(original, "_diag3715", False):
                continue
            patcher.setattr(owner, name, make_wrapper(original, label or checkpoint_label), raising=False)
            wrapped_segments.append(f"{module_name}.{attribute}")
        except Exception:
            continue
    for module_name in CONNECTION_MODULES:
        try:
            module = __import__(module_name, fromlist=["*"])
        except Exception:
            continue
        for name, value in list(vars(module).items()):
            try:
                is_conn = isinstance(value, type) and issubclass(value, sqlite3.Connection) \
                    and value is not sqlite3.Connection and not value.__module__.startswith("sqlite3")
            except Exception:
                continue
            if not is_conn:
                continue
            original = getattr(value, "execute", None)
            if original is None or getattr(original, "_diag3715", False):
                continue
            try:
                patcher.setattr(value, "execute", make_execute_wrapper(original), raising=False)
                wrapped_connections.append(f"{module_name}.{name}")
            except Exception:
                continue
    with _lock:  # the heartbeat reads this between tests; it never sees a torn list
        _wrapped["segments"] = wrapped_segments
        _wrapped["connections"] = wrapped_connections


def _rounded(value: Any) -> Any:
    return round(value, 6) if isinstance(value, float) else value


def _segment_projection(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The record's per-segment rows. Callers hold ``_lock``."""
    segments = []
    for label in sorted(state["segments"]):
        segment = state["segments"][label]
        segments.append({
            "label": label,
            "calls": segment["calls"],
            "total_s": _rounded(segment["total_s"]),
            "max_s": _rounded(segment["max_s"]),
            "threads": {name: _rounded(value) for name, value in sorted(segment["threads"].items())},
            "sql": {name: {key: _rounded(value) for key, value in sorted(row.items())}
                    for name, row in sorted(segment["sql"].items())},
        })
    return segments


def _write_row(worker: str, row: Dict[str, Any]) -> None:
    """One fsynced line in this worker's journal; an interrupted last line is not evidence.

    The row arrives already detached from the counters' state, so the fsync
    may take its time: it holds the journal's own lock, never the counters'
    lock, and it writes one whole line at a time.
    """
    path = os.environ.get(ENV_RECORD)
    if not path:
        return
    try:
        with _journal_lock:
            with open(f"{path}.{worker}.jsonl", "a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
    except OSError:
        pass  # A diagnostic gap must not replace pytest's outcome.


def _append_marker(worker: str, nodeid: str, observed: bool) -> None:
    """Write only to this worker's journal; an interrupted last line is not evidence.

    The row is assembled under the counters' lock and written after that
    lock is released: the journal's fsync must not delay the counters.
    """
    with _lock:
        row = {"nodeid": nodeid, "event": "measurement" if observed else "start"}
        if observed:
            row["segments"] = _segment_projection(_state(nodeid))
            row["wrapped"] = {key: list(values) for key, values in _wrapped.items()}
    _write_row(worker, row)


#: One heartbeat thread per worker process, stopped at session finish. Its
#: interval is slow and fixed: one row per interval keeps no measurer I/O
#: on the SQL hot path, and none of its bookkeeping lands inside a wall the
#: lens measures (each elapsed time is taken before the lock, not after it).
_partial: Dict[str, Any] = {"thread": None, "stop": None}


def _partial_interval() -> float:
    """The heartbeat interval in seconds, from the environment or 30."""
    try:
        value = float(os.environ.get(ENV_PARTIAL_SEC, "30"))
    except (TypeError, ValueError):
        value = 30.0
    return value if value > 0 else 30.0


def _open_node(nodeid: str) -> None:
    """Stamp when this node's measurement opened, so a partial can state its age."""
    with _lock:
        _state(nodeid)["opened"] = time.perf_counter()


def _append_partial(worker: str) -> None:
    """One heartbeat snapshot of the open node, labeled ``partial``.

    A partial exists so a node killed mid-flight -- a timed-out step, a
    killed worker -- still leaves a small snapshot of safe measurements in
    its worker's journal. It is never a completed call's duration: its
    walls were still growing when it was taken, and the full teardown
    measurement always wins over it in the public reader.

    The snapshot is detached under the counters' lock and written after
    that lock is released, so a slow journal write delays neither a
    counter nor a measured statement.
    """
    with _lock:
        node = _node_id
        if not node:
            return
        state = _state(node)
        opened = state.get("opened")
        row = {"nodeid": node, "event": "partial",
               "age_s": _rounded(time.perf_counter() - opened) if opened else None,
               "segments": _segment_projection(state),
               "wrapped": {key: list(values) for key, values in _wrapped.items()}}
    _write_row(worker, row)


def _heartbeat_loop(worker: str) -> None:
    stop = _partial["stop"]
    interval = _partial_interval()
    while stop is not None and not stop.wait(interval):
        _append_partial(worker)


def _start_heartbeat(worker: str) -> None:
    if _partial["thread"] is not None:
        return
    _partial["stop"] = threading.Event()
    thread = threading.Thread(target=_heartbeat_loop, args=(worker,),
                              name="diag3715-partial", daemon=True)
    _partial["thread"] = thread
    thread.start()


def _stop_heartbeat() -> None:
    thread, stop = _partial["thread"], _partial["stop"]
    _partial["thread"], _partial["stop"] = None, None
    if thread is None:
        return
    if stop is not None:
        stop.set()
    thread.join(timeout=2.0)


def _sites() -> Dict[str, List[Dict[str, Any]]]:
    """The product's own per-site lock table, drained from this process.

    A site name is the statically known ``module:function:line`` of the frame
    that opened the transaction -- a place, never a value. Draining is the
    product's own mechanism and resets the table.
    """
    sites: Dict[str, List[Dict[str, Any]]] = {}
    try:
        from ouroboros import store_timing
        table = store_timing.drain_sites()
    except Exception:
        return sites
    for kind, sides in (table or {}).items():
        for side, rows in sides.items():
            for row in rows:
                sites.setdefault(kind, []).append({
                    "side": side,
                    "site": row.get("site", ""),
                    "count": row.get("count", 0),
                    "failed": row.get("failed", 0),
                    "refused": row.get("refused", 0),
                    "total_s": _rounded(row.get("total_sec", 0.0)),
                    "max_s": _rounded(row.get("max_sec", 0.0)),
                    "acquire_s": _rounded(row.get("acquire_sec", 0.0)),
                    "commit_s": _rounded(row.get("commit_sec", 0.0)),
                    "cpu_s": _rounded(row.get("cpu_sec", 0.0)),
                    "chains": [{"chain": chain.get("chain", ""), "count": chain.get("count", 0),
                                "total_s": _rounded(chain.get("total_sec", 0.0))}
                               for chain in (row.get("chains") or [])[:3]],
                })
    return sites


def _worker(config: Any) -> str:
    return getattr(config, "workerinput", {}).get("workerid") or "main"


if pytest is not None:  # exercised by pytest, not the stdlib public reader

    @pytest.fixture(autouse=True)
    def _diag3715_lens(request: Any, monkeypatch: Any) -> Any:
        global _node_id
        nodeid = request.node.nodeid
        if nodeid not in selected_nodes():
            yield
            return
        worker = _worker(request.config)
        _open_node(nodeid)
        _node_id = nodeid
        _append_marker(worker, nodeid, observed=False)
        _start_heartbeat(worker)
        try:
            install(monkeypatch)
        except Exception:
            pass
        try:
            yield
        finally:
            _node_id = ""
            _append_marker(worker, nodeid, observed=True)

    def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
        _stop_heartbeat()
        path = os.environ.get(ENV_RECORD)
        worker = _worker(session.config)
        if not path or (worker == "main" and session.config.getoption("numprocesses", 0)):
            return  # The xdist controller has no worker measurements.
        try:
            from tests.ci_verdicts import write_json
            write_json(Path(f"{path}.{worker}.json"), _sites())
        except OSError:
            pass


G14_NODES = (
    "tests/test_live_stack.py::test_full_stack_languages_barge_in_mail_sharing_attention_and_real_tool[gemini-True]",
    "tests/test_live_stack.py::test_full_stack_languages_barge_in_mail_sharing_attention_and_real_tool[gemini-False]",
    "tests/test_live_stack.py::test_captions_beyond_a_peers_control_bound_keep_the_call_and_their_whole_words[grok]",
    "tests/test_live_tool_continuity_stack.py::test_a_dropped_connection_returns_live_while_its_tool_runs[gemini-sequential]",
    "tests/test_live_tool_continuity_stack.py::test_a_dropped_connection_returns_live_while_its_tool_runs[grok-prepared]",
)
G48_NODES = (
    "tests/test_storage_free_safety.py::test_a_file_whose_bytes_differ_from_its_clean_form_stays",
    "tests/test_storage_free_safety.py::test_a_file_whose_bytes_equal_its_clean_form_goes_under_the_same_attributes",
    "tests/test_workspace_preparation.py::test_closed_generation_callback_never_admits_or_touches_its_successor",
)
G48_MARKERS = ((4412, "crlf.txt"), (4412, "lf.txt"), (3868, None))
WORKERS = ("gw0", "gw1", "gw2", "gw3")
OUTCOMES = ("passed", "failed", "skipped")
MISSING = "observation unavailable"
STORE_KINDS = ("current", "dialog", "usage", "other")
LABELS = {label for _, _, label in SEGMENTS if label} | {OUTSIDE} | {
    f"host.checkpoint:{boundary}:{role}"
    for boundary in ("ready", "pre_effect", "post_batch", "closing", "closed", "final", "teardown", "unknown")
    for role in ("loop", "worker")
}
WRAPPED_SEGMENTS = {f"{module}.{attribute}" for module, attribute, _ in SEGMENTS}
WRAPPED_CONNECTIONS = {f"{module}._StoreConnection" for module in CONNECTION_MODULES}
SQL_LABELS = {f"{kind}.{head}" for kind in STORE_KINDS
              for head in (*SQL_CLASSES, "BEGIN_IMMEDIATE", SNAPSHOT, "OTHER")}


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _dict_rows(value: Any):
    return (row for row in (value if isinstance(value, list) else ()) if isinstance(row, dict))


def _int(value: Any) -> Optional[int]:
    return value if type(value) is int and 0 <= value < 2**128 else None


def _seconds(value: Any) -> Any:
    return _rounded(value) if type(value) in (int, float) and 0 <= value <= 10**9 and math.isfinite(value) else None


def _read_rows(path: Path, prefix: bytes = b""):
    """A complete line is the unit of recovery, including after a killed producer."""
    try:
        with path.open("rb") as stream:
            for line in stream:
                if prefix:
                    # With -s and -q pytest can leave progress marks on the
                    # same line as the next test's otherwise complete probe.
                    line = line.lstrip(b".sFxXE")
                if not line.endswith(b"\n") or not line.startswith(prefix):
                    continue
                try:
                    row = json.loads(line[len(prefix):])
                except (ValueError, UnicodeError):
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        pass


def _read_object(path: Path) -> dict:
    try:
        return _as_dict(json.loads(path.read_bytes()))
    except (OSError, ValueError):
        return {}


def _phase_evidence(evidence: Path, *, lifecycle: bool) -> tuple[list[dict], list[dict]]:
    # This repo helper is stdlib-only (also under python -I -S).
    from tests.ci_verdicts import final, journal_rows, valid
    data, error = final(evidence)
    journal = (journal_rows(evidence) or []) if error or lifecycle else []
    reports = ([row for row in journal if row.get("event") == "report" and valid(row)]
               if error else data["reports"])
    return reports, journal


def _verdict(reports: list[dict]) -> tuple[str, Any]:
    """A complete pytest phase chain, not a green call without its teardown."""
    phases = {}
    for row in reports:
        phase, outcome = row.get("phase"), row.get("outcome")
        if phase == "crash":
            return "worker_crash", None
        if row.get("is_subtest"):
            continue
        if phase in ("setup", "call", "teardown") and outcome in OUTCOMES:
            if phase in phases:
                return "unknown", None
            phases[phase] = row
    setup, call, teardown = (phases.get(phase, {}) for phase in ("setup", "call", "teardown"))
    call_time = _seconds(call.get("duration_seconds"))
    if not setup or not teardown or (setup["outcome"] == "passed" and not call):
        return "unknown", call_time
    if "failed" in (setup["outcome"], teardown["outcome"]):
        return "error", call_time
    if call.get("outcome") == "failed" or any(r.get("is_subtest") and r.get("outcome") == "failed" for r in reports):
        return "failed", call_time
    if any(r.get("outcome") == "skipped" for r in (setup, call, teardown)):
        xfail = call.get("outcome") == "skipped" and call.get("wasxfail") is not None
        return ("xfailed" if xfail else "skipped"), call_time
    return ("xpassed" if call.get("wasxfail") is not None else "passed"), call_time


def _subset_numbers(row: dict, counts: tuple[str, ...], times: tuple[str, ...]) -> dict:
    return {**{k: _int(row.get(k)) for k in counts}, **{k: _seconds(row.get(k)) for k in times}}


def _chain_role(name: str) -> str:
    """A store_timing chain actor's role, from its thread-name class only.

    A saved chain keeps the thread's name class, never a running-loop fact:
    an ``asyncio``-named thread may be the call's event loop or an executor
    offload, unknown from the name, so it is marked ``asyncio_name`` rather
    than guessed. ``call-connection-ledger_0`` and the already-normalized
    ``call-connection-ledger`` both denote the ledger writer.
    """
    if name == "MainThread":
        return "main"
    if re.fullmatch(r"asyncio(?:_[0-9]+)?", name):
        return "asyncio_name"
    if name.startswith(("live-usage", "live-ledger", "usage-ledger", "call-connection-ledger")):
        return "ledger"
    if name in ("call-wire-journal", "run-transcript", "live-transcript"):
        return "transcript"
    return "other"


def _measurement(row: dict) -> dict:
    segments = []
    for item in _dict_rows(row.get("segments")):
        label = item.get("label")
        if not isinstance(label, str) or label not in LABELS:
            continue
        threads: dict[str, float] = {}
        for role, value in _as_dict(item.get("threads")).items():
            if role in THREAD_ROLES and (duration := _seconds(value)) is not None:
                threads[role] = threads.get(role, 0) + duration
        segments.append({"label": label, **_subset_numbers(item, ("calls",), ("total_s", "max_s")),
                         "threads": {role: _rounded(value) for role, value in threads.items()},
                         "sql": {key: _subset_numbers(value, ("count",), ("total_s", "max_s"))
                                 for key, value in _as_dict(item.get("sql")).items()
                                 if key in SQL_LABELS and isinstance(value, dict)}})
    wrapped = _as_dict(row.get("wrapped"))
    return {"segments": segments,
            "wrapped": {key: [value for value in wrapped.get(key, []) if isinstance(value, str) and value in names]
                        for key, names in (("segments", WRAPPED_SEGMENTS), ("connections", WRAPPED_CONNECTIONS))
                        if isinstance(wrapped.get(key), list)}}


def _partial_age(row: dict) -> Optional[float]:
    """A partial's validated node age, or None when the row carries none.

    An absent or unusable age stays absent: a partial is never aged to zero.
    """
    return _seconds(row.get("age_s"))


def _latest_partial(candidates: List[Tuple[str, dict, Optional[float]]]) -> Optional[Tuple[str, dict, Optional[float]]]:
    """The partial with the greatest validated age among its candidates.

    A candidate without a valid age never displaces one that has one; two
    such candidates keep the first, and neither is reported as age zero.
    """
    best: Optional[Tuple[str, dict, Optional[float]]] = None
    for candidate in candidates:
        if best is None:
            best = candidate
            continue
        age, best_age = candidate[2], best[2]
        if age is not None and (best_age is None or age >= best_age):
            best = candidate
    return best


_CODE_NAME = r"[A-Za-z_][A-Za-z_0-9]{0,63}"
_SITE = re.compile(rf"(?:ouroboros|tests|supervisor)(?:\.{_CODE_NAME}){{0,5}}:(?:{_CODE_NAME}|<lambda>|<module>|<listcomp>|<genexpr>|<dictcomp>|<setcomp>):[0-9]{{1,6}}")
_CALLER = re.compile(rf"{_CODE_NAME}:(?:{_CODE_NAME}|<lambda>|<module>|<listcomp>|<genexpr>|<dictcomp>|<setcomp>)")


def _safe_sites(data: dict) -> list[dict]:
    rows = []
    for kind in STORE_KINDS:
        for item in _dict_rows(data.get(kind)):
            site, side = item.get("site"), item.get("side")
            if not (isinstance(site, str) and _SITE.fullmatch(site) and side in ("read", "write")):
                continue
            chains = []
            for piece in _dict_rows(item.get("chains")):
                chain = piece.get("chain")
                if isinstance(chain, str):
                    actor, _, callers = chain.partition(": ")
                    parts = callers.split(" < ") if callers else []
                    if len(parts) <= 8 and all(_CALLER.fullmatch(part) for part in parts):
                        chains.append({"role": _chain_role(actor), "callers": parts,
                                       **_subset_numbers(piece, ("count",), ("total_s",))})
            rows.append({"kind": kind, "site": site, "side": side, "chains": chains,
                         **_subset_numbers(item, ("count", "failed", "refused"),
                                           ("total_s", "max_s", "acquire_s", "commit_s", "cpu_s"))})
    return rows


_REASONS = ("capture_unproven", "checkout_missing", "no_unique_work", "capture_holds", "changed",
            "not_proven_over", "record_busy", "record_unreadable", "liveness_unknown", "task_live",
            "owner_keep", "owner_paused", "custody_held", "retained_process_environment")


def _clean_probe(row: dict) -> dict:
    proof = _as_dict(row.get("proof"))
    return {"issue": 4412, "sample": row["sample"],
            "capture_ready": row["capture_ready"] if type(row.get("capture_ready")) is bool else None,
            "proof": ({"remove": proof.get("remove") if type(proof.get("remove")) is bool else None,
                       "keep_branch": proof.get("keep_branch") if type(proof.get("keep_branch")) is bool else None,
                       "reason": proof["reason"] if proof.get("reason") in _REASONS else None} if proof else None),
            "hold": row["hold"] if row.get("hold") in _REASONS else None,
            "removed": _int(row.get("removed")), "kept": _int(row.get("kept"))}


def _generation_probe(row: dict) -> dict:
    markers = _as_dict(row.get("task_markers"))
    records = []
    for item in _dict_rows(row.get("records")):
        task = item.get("task")
        if task not in ("old2", "new2"):
            continue
        # Fixture-owned relative basenames only; registry names add a 12-hex path digest.
        leaf = rf"(?:body_)?{task}(?:[-_][0-9a-f]{{4,32}})?"
        basename, copy, identity = (item.get(k) for k in ("record", "copy", "identity"))
        records.append({"task": task,
                        "record": basename if isinstance(basename, str) and re.fullmatch(leaf + r"-[0-9a-f]{12}\.json", basename) else None,
                        "copy": copy if isinstance(copy, str) and re.fullmatch(r"(?:copies\.noindex/)?" + leaf, copy) else None,
                        "identity": identity if isinstance(identity, list) and len(identity) == 2
                        and all(_int(value) is not None for value in identity) else None})
    return {"issue": 3868, "readable_records": _int(row.get("readable_records")), "records": records,
            "task_markers": {task: markers[task] if markers.get(task) in ("old", "new", "unknown") else "unknown"
                             for task in ("old2", "new2")}}


def _g48_probes(path: Path) -> dict:
    found: dict = {}
    for row in _read_rows(path, b"G47_G48_DIAG "):
        key = (row.get("issue"), row.get("sample"))
        if type(key[0]) is not int or key not in G48_MARKERS:
            continue
        if key in found:
            found[key] = MISSING  # Multiple observations cannot settle this one-attempt receipt.
        elif key[0] == 4412 and {"proof", "hold", "capture_ready", "kept", "removed"} <= row.keys():
            found[key] = _clean_probe(row)
        elif key[0] == 3868 and isinstance(row.get("records"), list) and isinstance(row.get("task_markers"), dict):
            found[key] = _generation_probe(row)
    return found


def _exit_code(path: Path) -> Optional[int]:
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None
    return int(text) if re.fullmatch(r"[0-9]{1,10}", text) else None


def _public_summary(root: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    g14, g48 = root / "g14", root / "g48"
    for tag, directory, key in (("#3715", g14, "PHASE3715_OUTCOME"), ("G48", g48, "PHASEG48_OUTCOME")):
        token = os.environ.get(key)
        outcome = token if token in ("success", "failure", "cancelled", "skipped") else "unknown"
        code = _exit_code(directory / "exit")
        print(f"{tag} Actions outcome={outcome}, exit={code if code is not None else 'unknown (no exit receipt)'}")
    observations, starts, partials = {}, {}, {}
    for worker in WORKERS:
        for row in _read_rows(g14 / f"lens.{worker}.jsonl"):
            node = row.get("nodeid")
            if node not in G14_NODES:
                continue
            event = row.get("event")
            if event == "start":
                starts.setdefault(node, []).append(worker)
            elif event == "measurement":
                facts = _measurement(row)
                observations[node] = (MISSING if node in observations or not facts["segments"]
                                      else {"worker": worker, **facts})
            elif event == "partial":
                partials.setdefault(node, []).append((worker, row, _partial_age(row)))
    # The teardown measurement wins over every partial; a partial observation
    # exists only for a node that never reached one (killed or still running).
    for node, candidates in partials.items():
        latest = _latest_partial(candidates)
        if latest is None or node in observations:
            continue
        worker, row, age = latest
        observations[node] = {"worker": worker, "partial": True, "age_s": age, **_measurement(row)}
    # One safe_test invocation under this fresh phase directory. Read its
    # canonical child stdout even if the live display did not drain on a kill.
    captures = list((g48 / "safe-test").glob("run-*/command-*/stdout.bin"))
    probes = _g48_probes(captures[0]) if len(captures) == 1 else {}
    print("#3715 elapsed time is inclusive: do not add wall times across segments or threads. "
          "SQL is attributed to the innermost segment.")
    print("#3715 a partial observation (partial: true) is a heartbeat snapshot of a node with "
          "no teardown measurement (killed or still running): its walls were still growing "
          "when it was taken, never a completed call's duration; the teardown measurement "
          "always wins over it. age_s is the node's age at that snapshot (null when the row "
          "carries none, never zero).")
    print("#3715 segment thread roles are facts (loop = a running event loop in that thread); "
          "store_timing chain roles are thread-name classes: asyncio_name says only the name "
          "class, which the call loop and executor offloads share -- unknown from the name.")
    for tag, directory, nodes, facts, keys in (("#3715", g14, G14_NODES, observations, G14_NODES),
                                               ("G48", g48, G48_NODES, probes, G48_MARKERS)):
        reports, journal = _phase_evidence(directory / "pytest", lifecycle=tag == "G48")
        for node, key in zip(nodes, keys):
            node_reports = [row for row in reports if row.get("nodeid") == node]
            status, call = _verdict(node_reports)
            row = {"nodeid": node, "outcome": status, "call_s": call, "observation": facts.get(key, MISSING)}
            if tag == "#3715":
                row["workers_seen_start"] = starts.get(node, [])
            else:
                events = [entry.get("event") for entry in journal if entry.get("nodeid") == node]
                row["start_observed"] = True if "start" in events else None
                row["finish_observed"] = True if "finish" in events else None
                row["last_reported_phase"] = node_reports[-1]["phase"] if node_reports else None
            print(tag, json.dumps(row, allow_nan=False))
    for worker in WORKERS:
        sites = _safe_sites(_read_object(g14 / f"lens.{worker}.json"))
        print("#3715 lock sites", json.dumps({"worker": worker, "sites": sites or MISSING}, allow_nan=False))


def _selfcheck() -> int:
    """A short synthetic check of the lens's own arithmetic, on fake objects.

    No product import, no database, no pytest: it feeds the primitives fake
    objects, asserts the accounting and assembles one record. Any failure
    raises; success prints one line.
    """
    global _node_id, _selected
    _node_id = "test_synthetic::a"

    # A SQL statement is reduced to its class (and, for BEGIN, its one
    # IMMEDIATE word), and never stored as text.
    assert sql_head("SELECT 1 FROM meta") == ("SELECT", False)
    assert sql_head("BEGIN IMMEDIATE") == ("BEGIN", True)
    assert sql_head("  begin ") == ("BEGIN", False)
    assert sql_class("SELECT 1 FROM meta") == "SELECT"
    assert sql_class("  insert into t values (5)") == "INSERT"
    assert sql_class("BEGIN IMMEDIATE") == "BEGIN"
    assert sql_class("") == "OTHER" and sql_class(None) == "OTHER"

    # A boundary becomes a short static token, never data.
    assert _boundary_name("ready") == "ready"
    assert _boundary_name("a b?c") == "abc"
    assert _boundary_name(None) == "unknown"

    # Segment accounting: counts add across calls, maxima grow, no overwrite.
    calls = {"n": 0}

    def slow():
        calls["n"] += 1
        return "done"

    wrapped = make_wrapper(slow, "live_usage.reserve_live_response")
    assert wrapped() == "done" and wrapped() == "done" and calls["n"] == 2
    segment = _state("test_synthetic::a")["segments"]["live_usage.reserve_live_response"]
    assert segment["calls"] == 2 and 0.0 <= segment["max_s"] <= segment["total_s"]

    # The checkpoint's boundary and execution role name its own segment:
    # off the event loop it is a worker, inside a running loop it is the
    # loop (v2 merged the two under one label).
    host = type("Host", (), {"checkpoint": lambda self, boundary: None})()
    wrapped = make_wrapper(type(host).checkpoint, checkpoint_label)
    wrapped(host, "ready")
    wrapped(host, "closing")
    assert "host.checkpoint:ready:worker" in _state("test_synthetic::a")["segments"]
    assert "host.checkpoint:closing:worker" in _state("test_synthetic::a")["segments"]

    async def on_loop():
        wrapped(host, "ready")

    asyncio.run(on_loop())
    assert "host.checkpoint:ready:loop" in _state("test_synthetic::a")["segments"]
    # Thread roles are facts, not names: a thread named like the loop thread
    # ("asyncio_7", the same name class) without a running loop is worker
    # work, and the loop role exists only inside a running loop. The same
    # name never decides the role.
    segments = _state("test_synthetic::a")["segments"]
    assert segments["host.checkpoint:ready:worker"]["threads"].keys() == {"main"}
    named = threading.Thread(target=make_wrapper(lambda: None, "role.probe"), name="asyncio_7")
    named.start()
    named.join()
    assert segments["role.probe"]["threads"].keys() == {"worker"}
    assert segments["host.checkpoint:ready:loop"]["threads"].keys() == {"loop"}

    # response_done is one of the wrapped segments (v2 left it unmeasured).
    assert ("ouroboros.live_conversation", "ConversationHost.response_done",
            "host.response_done") in SEGMENTS
    # The periodic budget read is its own wrapped segment, apart from other
    # outside work, so it can be compared with reserve and settle.
    assert ("ouroboros.live_usage", "check_live_budget",
            "live_usage.check_live_budget") in SEGMENTS

    # Connection statements: class and store kind buckets, count only adds,
    # and the read transaction's snapshot SELECT lands in its own bucket,
    # apart from both the write acquire (BEGIN IMMEDIATE) and the body SELECTs.
    class FakeConnection:
        _store_kind = "usage"

        def execute(self, sql, *args, **kwargs):
            return "row"

    patcher = type("Patcher", (), {"setattr": staticmethod(
        lambda obj, name, value, raising=True: setattr(obj, name, value))})()
    conn = FakeConnection()
    patcher.setattr(FakeConnection, "execute", make_execute_wrapper(FakeConnection.execute),
                    raising=False)
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("UPDATE t SET x = 1")
    conn.execute("COMMIT")
    conn.execute("BEGIN")
    conn.execute("SELECT 1 FROM meta LIMIT 1")  # the snapshot probe
    conn.execute("SELECT 2 FROM t")              # a plain body SELECT
    sql = _state("test_synthetic::a")["segments"][OUTSIDE]["sql"]
    # Added, not overwritten (v1's bug); a write acquire's BEGIN IMMEDIATE
    # names its own bucket, apart from a plain BEGIN.
    assert sql["usage.BEGIN_IMMEDIATE"]["count"] == 1
    assert sql["usage.BEGIN"]["count"] == 1
    assert sql["usage.UPDATE"]["count"] == 1 and sql["usage.COMMIT"]["count"] == 1
    assert sql["usage.SELECT_SNAPSHOT"]["count"] == 1
    assert sql["usage.SELECT"]["count"] == 1

    # Nested segments: the innermost takes the statements, the outer its wall.
    def inner_call():
        conn.execute("SELECT 2")

    inner = make_wrapper(inner_call, "live_usage.settle_live_response")

    def outer_call():
        conn.execute("UPDATE t SET x = 1")
        inner()

    outer = make_wrapper(outer_call, "host.checkpoint:nesting:worker")
    outer()
    segs = _state("test_synthetic::a")["segments"]
    assert segs["live_usage.settle_live_response"]["sql"]["usage.SELECT"]["count"] == 1
    assert segs["host.checkpoint:nesting:worker"]["sql"]["usage.UPDATE"]["count"] == 1
    assert segs["host.checkpoint:nesting:worker"]["calls"] == 1
    assert segs["live_usage.settle_live_response"]["calls"] == 1

    # Concurrent recorders keep exact counts under the module lock (the
    # product reaches them from several thread groups at once).
    import concurrent.futures

    hammer_calls = {"n": 0}

    def hammer():
        hammer_calls["n"] += 1

    hammer_wrapped = make_wrapper(hammer, "hammer.segment")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: hammer_wrapped(), range(400)))
    assert _state("test_synthetic::a")["segments"]["hammer.segment"]["calls"] == 400
    assert hammer_calls["n"] == 400

    # A snapshot is neither a test outcome nor a controller-wide worker file.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        marker_path = Path(tmp) / "lens"
        os.environ[ENV_RECORD] = str(marker_path)
        try:
            _append_marker("gw0", "test_synthetic::a", observed=False)
            _append_marker("gw0", "test_synthetic::a", observed=True)
            _append_marker("gw1", "test_synthetic::b", observed=False)
            lines = list(_read_rows(Path(f"{marker_path}.gw0.jsonl")))
            assert len(list(_read_rows(Path(f"{marker_path}.gw1.jsonl")))) == 1
        finally:
            del os.environ[ENV_RECORD]
    assert [row["event"] for row in lines] == ["start", "measurement"]
    assert "status" not in lines[1] and "segments" in lines[1]
    text = json.dumps(lines)
    # Statement text forms (BEGIN IMMEDIATE with the space) must never appear;
    # the underscored BEGIN_IMMEDIATE is a class label, not statement text.
    assert not any(word in text for word in ("VALUES", "SELECT 1", "FROM meta", "BEGIN IMMEDIATE"))

    # The heartbeat: a partial snapshot of an open node is fsynced while the
    # node runs, so a killed node leaves it behind. At a break the surviving
    # observation is the partial, explicitly not a completed call's duration.
    with tempfile.TemporaryDirectory() as tmp:
        marker_path = Path(tmp) / "lens"
        os.environ[ENV_RECORD] = str(marker_path)
        os.environ[ENV_PARTIAL_SEC] = "0.05"
        try:
            for node, unfinished in (("test_synthetic::open", False),
                                     ("test_synthetic::killed", True)):
                _open_node(node)
                _node_id = node
                _append_marker("gw0", node, observed=False)
                _start_heartbeat("gw0")
                make_wrapper(lambda: None, "live_usage.check_live_budget")()  # a measured call before the wait
                make_wrapper(time.sleep, "live_usage.check_live_budget")(0.6)
                _stop_heartbeat()
                _node_id = ""
                if not unfinished:
                    _append_marker("gw0", node, observed=True)
            rows = {node: [row for row in _read_rows(Path(f"{marker_path}.gw0.jsonl"))
                            if row.get("nodeid") == node]
                    for node in ("test_synthetic::open", "test_synthetic::killed")}
        finally:
            _stop_heartbeat()
            _node_id = ""
            del os.environ[ENV_PARTIAL_SEC]
            del os.environ[ENV_RECORD]
    opened = [row["event"] for row in rows["test_synthetic::open"]]
    assert opened[0] == "start" and opened[-1] == "measurement"
    assert "partial" in opened  # a mid-flight snapshot exists before the teardown
    killed_events = [row["event"] for row in rows["test_synthetic::killed"]]
    assert killed_events[0] == "start" and killed_events[-1] == "partial"  # при обрыве видна именно partial
    assert "measurement" not in killed_events
    partials = [row for row in rows["test_synthetic::killed"] if row["event"] == "partial"]
    assert partials and all(row.get("age_s") is not None and "segments" in row for row in partials)

    # A partial's age is validated: an absent or unusable age stays absent
    # and is never reported as zero.
    assert _partial_age({"age_s": 2.5}) == 2.5
    assert _partial_age({"age_s": None}) is None
    assert _partial_age({}) is None
    assert _partial_age({"age_s": -1.0}) is None
    assert _partial_age({"age_s": "3"}) is None
    # The greatest validated age wins; a row without one never displaces a
    # row that has one, and two rows without one keep the first.
    assert _latest_partial([("gw0", {}, None), ("gw0", {}, 1.5)])[2] == 1.5
    assert _latest_partial([("gw0", {}, 1.5), ("gw0", {}, None)])[2] == 1.5
    assert _latest_partial([("gw0", {}, None), ("gw1", {}, None)])[0] == "gw0"
    assert _latest_partial([]) is None

    # A slow journal write must not hold the counters' lock. The heartbeat's
    # fsync may be slow, and the code under measurement may not wait for it:
    # the snapshot is detached under the lock and written after it.
    with tempfile.TemporaryDirectory() as tmp:
        marker_path = Path(tmp) / "lens"
        os.environ[ENV_RECORD] = str(marker_path)
        release = threading.Event()
        entered = threading.Event()
        original_write = globals()["_write_row"]

        def slow_write(worker: str, row: Dict[str, Any]) -> None:
            entered.set()
            release.wait(5.0)
            original_write(worker, row)

        globals()["_write_row"] = slow_write
        node = "test_synthetic::slow-journal"
        try:
            _open_node(node)
            _node_id = node
            writer = threading.Thread(target=_append_partial, args=("gw0",))
            writer.start()
            assert entered.wait(5.0), "the journal write never started"
            counted = threading.Event()

            def count_a_call() -> None:
                _record_segment("live_usage.check_live_budget", 0.001)
                counted.set()

            counter = threading.Thread(target=count_a_call)
            counter.start()
            assert counted.wait(2.0), "the counters' lock was held by the journal write"
            release.set()
            writer.join(timeout=5.0)
            counter.join(timeout=5.0)
        finally:
            release.set()
            globals()["_write_row"] = original_write
            _node_id = ""
            del os.environ[ENV_RECORD]
        written = list(_read_rows(Path(f"{marker_path}.gw0.jsonl")))
        assert len(written) == 1 and written[0].get("event") == "partial"
        assert isinstance(written[0].get("age_s"), float)

    print("DIAG3715 selfcheck: ok")
    return 0


if __name__ == "__main__":
    action, *args = sys.argv[1:] or ["selfcheck"]
    if action == "nodes" and len(args) == 1:
        nodes = {"g14": G14_NODES, "g48": G48_NODES}[args[0]]
        sys.stdout.buffer.write(("\n".join(nodes) + "\n").encode("ascii"))
    elif action == "summary" and len(args) == 1:
        _public_summary(Path(args[0]))
    elif action == "selfcheck" and not args:
        raise SystemExit(_selfcheck())
    else:
        raise SystemExit("expected nodes g14|g48, summary DIR, or no argument (self-check)")
