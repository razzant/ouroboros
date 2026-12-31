"""The one instance of its memory view a plan holds, and the short job that captures it.

A plan's readers have always read the capture as its canonical JSON gives it back (``memory_view.snapshot_json``:
plain data, sorted, tuples as lists). ``frames`` cuts that JSON at the view's fields and at the elements of its tuple
fields. ``view_of`` makes the held instance and its fingerprint from the frames as they pass, so no text of the whole
view is built: at a long history that text is the largest object of a start, and one astral character anywhere in it
widens all of it to four bytes a character.

A capture reads the chronicle index and the open rows of every room: work whose cost grows with the installation's
history (``maintenance``'s rule), and what a long-lived interpreter allocates for it never returns to the system.
So a pool worker (``JOBS_SINCE``) has ``held_view`` capture in a child that lives for that one read: the same
``capture_memory_view``, its frames down a pipe of its own (nothing the child prints can enter it), nothing on disk.
The child takes its task's record, says it is born, and reads once it is told to: one byte, sent under the owner's
Pause's own exclusion with the grant the task's own row carries: a start is built before its loop takes that grant, so
the return of a sleeper and of a resumed task read through their job while their fence still stands, and a Pause without
such a grant, or a new one pressed meanwhile, leaves the job told nothing. One that was told nothing or cannot be born
(it could not start, this process's own source changed on disk since it started) leaves the capture to this process,
named in the log and on the build's receipt; a nested capture is this process's own from the start. A child that was told to read and did not deliver the whole view
loses the attempt (``ViewJobFailed``, with the child's own reason): nothing it sent is used and no second capture
follows, since what killed it would meet this process next. The server's inline turns, tools and tests capture in
their own process. Emergency Stop reaches the job through ``stop_jobs``, and from
then on this process neither starts a job nor captures itself; every other door ends the job with its worker's tree,
and the job ends itself on every platform once its worker's end of the pipe is gone.
"""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import json
import logging
import os
import pathlib
import subprocess
import sys
import threading
import time
from typing import Any, Iterable, Iterator, Optional, Tuple

from ouroboros import memory_view as mv
from ouroboros.recorded_text import recorded_json

log = logging.getLogger(__name__)

# ``(field, its canonical JSON)``; a tuple field is ``(field, None)``, then one frame an element, in order.
Frame = Tuple[str, Optional[str]]


def frames(snapshot: mv.MemoryViewSnapshot) -> Iterator[Frame]:
    top = mv.canonical_fields(snapshot)
    for name in sorted(top):
        if name in mv._TUPLES:
            yield name, None
            for element in top[name]:
                yield name, mv.canonical_json(element)
        else:
            yield name, mv.canonical_json(top[name])


def joined(framed: Iterable[Frame]) -> Iterator[str]:
    """The pieces whose concatenation is ``snapshot_json`` of the framed view, byte for byte."""
    listed, elements, fields = None, 0, 0
    for name, text in framed:
        if name == listed and text is not None:
            if elements:
                yield ","
            yield text  # itself, never a joined copy: one conversation can be most of the view
            elements += 1
            continue
        head = ("]" if listed is not None else "") + ("," if fields else "{") + json.dumps(name) + ":"
        listed, elements, fields = (name if text is None else None), 0, fields + 1
        yield head
        yield "[" if text is None else text
    yield ("]" if listed is not None else "") + ("}" if fields else "{}")


def view_of(framed: Iterable[Frame], sequence: Optional[int] = None) -> mv.MemoryViewSnapshot:
    """The view these frames hold, as their JSON reads, with its fingerprint (``view_sha256``) taken on the way.
    ``sequence`` is the capture's journal boundary, which rides beside the view and is in no frame."""
    data: dict = {}

    def taken() -> Iterator[Frame]:
        for name, text in framed:
            if text is None:
                data[name] = []
            elif name in mv._TUPLES:
                data[name].append(json.loads(text))
            else:
                data[name] = json.loads(text)
            yield name, text

    digest = hashlib.sha256()
    for piece in joined(taken()):
        digest.update(piece.encode("utf-8"))
    view = view_from_plain(data, sequence)
    object.__setattr__(view, "_sha256", digest.hexdigest())  # a non-field attribute, as the view's prices are
    return view


def view_from_plain(data: dict, sequence: Optional[int] = None) -> mv.MemoryViewSnapshot:
    """The view plain data holds (a parsed ``snapshot_json``, or the frames of one)."""
    data.pop("candidates", None)  # a saved view from before candidates stopped being produced
    data["spec"] = mv.ViewSpec(**data["spec"])
    for name in mv._TUPLES:
        data[name] = tuple(data.get(name) or ())
    return mv.MemoryViewSnapshot(**data, chronicle_sequence=sequence)


def canonical_view(snapshot: mv.MemoryViewSnapshot) -> mv.MemoryViewSnapshot:
    """The instance a plan holds of a captured view (``ContextCore.memory_view``)."""
    return view_of(frames(snapshot), snapshot.chronicle_sequence)


def view_sha256(snapshot: mv.MemoryViewSnapshot) -> str:
    """sha256 of the view's canonical JSON as UTF-8, taken once for this snapshot object."""
    held = snapshot.__dict__.get("_sha256")
    if held is None:
        digest = hashlib.sha256()
        for piece in joined(frames(snapshot)):
            digest.update(piece.encode("utf-8"))
        held = digest.hexdigest()
        object.__setattr__(snapshot, "_sha256", held)
    return held


def core_fingerprint(payload: dict, snapshot: Optional[mv.MemoryViewSnapshot]) -> str:
    """sha256 of a context core's payload with its view named by the view's own fingerprint ("" without a view), which
    was taken as the view was parsed: writing a long history out once more is the largest memory of a start."""
    named = {**payload, "memory_view_sha256": "" if snapshot is None else view_sha256(snapshot)}
    return hashlib.sha256(recorded_json(named, sort_keys=True).encode("utf-8")).hexdigest()


# --- the job ---------------------------------------------------------------------------------------

JOBS_SINCE: Optional[float] = None  # when this pool worker began (``worker_process.worker_main``); None: no jobs here
LAST_JOB: dict = {}  # this turn's job, once it ended: its peak size, seconds, processor seconds, for the worker's report
_jobs: set = set()  # the jobs this process waits for now (a worker runs one task: one)
_ENTRY = ("-m", "ouroboros.memory_view_job")  # the job's program, after its interpreter
_EXIT_SEC = 5.0  # a job that delivered its whole view gets this long to exit by itself before its tree is ended
_stopped = False  # Emergency Stop asked this process's jobs to end: from then on it reads nothing
_turn_owner = ""  # the id of the row this worker was handed: its jobs' custody owner while that turn runs
_turn_beat: Any = None  # sends that row's heartbeat now: called as its job ends, which frees the room charged for it


class ViewJobFailed(RuntimeError):
    """A view job began its read and did not deliver the whole view. The attempt is lost as a dead worker's is
    (``attempt_lost``: while the queue still owes it a retry no terminal is written, ``worker_chat_lane.attempt_lost``,
    as when the same read died inside the worker). ``stopped``: Emergency Stop ended it, which is no end of the
    task's own on any attempt."""

    attempt_lost = True
    stopped = False


class _NotBorn(Exception):
    """No job read anything: the capture is this process's."""


def stop_jobs(*, request_only: bool = False) -> list:
    """Emergency Stop's request to the jobs this process waits for (``worker_process.request_worker_owned_stops``);
    one published after it is asked to end as it is published (``_published``)."""
    from ouroboros.platform_layer import request_process_tree_kill

    global _stopped
    _stopped = True
    return [request_process_tree_kill(proc) for proc in _jobs.copy() if proc.poll() is None]


def _published(proc: subprocess.Popen) -> None:
    _jobs.add(proc)
    if _stopped:
        from ouroboros.platform_layer import request_process_tree_kill

        request_process_tree_kill(proc)


def bind_turn(task_id: Any, beat: Any = None) -> None:
    """A turn begins in this worker: ``task_id`` is the row it was handed, which the supervisor counts as living
    (a retried Presence turn builds under another, physical id that no reaper knows); ``beat`` sends a heartbeat of
    that row."""
    global _turn_owner, _turn_beat
    _turn_owner, _turn_beat = str(task_id or ""), beat


def release_turn() -> None:
    """A pool worker's turn ended: the story a tool of that turn captured here (``memory_view.capture_story`` keeps the
    last one for reuse within a process) goes with it, and so does what only the turn's own cycles still hold (its
    context, catalog copy and plan refer to each other; a build rests the collector). The server keeps its own. Its job
    is forgotten: a beat of the next turn names a job only once that turn's own has ended."""
    global _turn_owner, _turn_beat
    _turn_owner, _turn_beat = "", None
    LAST_JOB.clear()
    if JOBS_SINCE is not None:
        mv._STORIES.clear()
        gc.collect()


def _captured(root: Any, task: dict, spec: mv.ViewSpec, rendered: Optional[list]) -> mv.MemoryViewSnapshot:
    """One capture as a plan's view starts from it: a default child's holds the story level its parent carried
    (``story_floor``), which every start walk of that view reads (``memory_floor.inherited_pairs``)."""
    snapshot = mv.capture_memory_view(root, task, spec, rendered=rendered)
    if spec.role == "child" and spec.story and task.get("story_floor"):  # an integrating focus holds the whole (P1)
        from ouroboros.memory_floor import carried_story_floor

        snapshot = dataclasses.replace(snapshot, story_floor=carried_story_floor(task["story_floor"]))
    return snapshot


def held_view(root: Any, task: dict, spec: mv.ViewSpec, *, rendered: Optional[list] = None) -> mv.MemoryViewSnapshot:
    """The view a plan holds for ``spec``, captured once: by a job where this process starts them, else here."""
    why = _here(root)
    if why is None:
        try:
            return _from_job(root, task, spec, rendered)
        except _NotBorn as exc:
            why = str(exc)
        except ViewJobFailed as lost:
            lost.stopped = _stopped
            raise
    if _stopped:  # Emergency Stop: this worker goes next and reads nothing in a job's place
        lost = ViewJobFailed(f"the memory view of task {task.get('id')} was stopped")
        lost.stopped = True
        raise lost
    if why:
        log.warning("memory view of task %s captured in this process: %s", task.get("id"), why)
    view = canonical_view(_captured(root, task, spec, rendered))
    if why:
        object.__setattr__(view, "_job", {"captured_here": why})  # for this build's receipt
    return view


def _here(root: Any) -> Optional[str]:
    """Why this process captures itself ("": it is no pool worker, or the capture is nested in another's state and
    reads that state); None where a job may."""
    from ouroboros.chronicle_store import ChronicleStore

    if JOBS_SINCE is None or _stopped or ChronicleStore(root)._pinned() is not None:
        return ""
    for name, module in list(sys.modules.items()):
        # A skill's staged code is no source of the job's: it loads none (``extension_import_staging._module_key``).
        core = name.startswith(("ouroboros.", "supervisor.")) and not name.startswith("ouroboros._extensions.")
        path = getattr(module, "__file__", None) if core else None
        try:
            if path and os.stat(path).st_mtime > JOBS_SINCE:
                return f"{name} changed on disk since this process started"
        except OSError:
            return f"{name} is no longer readable on disk"
    return None


def _member(root: Any, task: dict) -> Any:
    """The task as the owner's Pause reads a member of a tree (``owner_pause._member_coordinates``)."""
    from types import SimpleNamespace

    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return SimpleNamespace(task_id=str(task.get("id") or ""), task_metadata=meta, drive_root=root,
                           root_task_id=str(task.get("root_task_id") or ""),
                           budget_drive_root=task.get("budget_drive_root"))


def _from_job(root: Any, task: dict, spec: mv.ViewSpec, rendered: Optional[list]) -> mv.MemoryViewSnapshot:
    from ouroboros import context_timing, owner_pause, store_bindings
    from ouroboros.platform_layer import kill_process_tree
    from ouroboros.process_custody import current_custody_session_id, lifeline_parent_env, spawn_supervised
    from ouroboros.process_logging import relayed_child_output
    from ouroboros.query_data_sql import child_interpreter
    from ouroboros.settings_integrity import runtime_environ

    try:
        request = json.dumps({"task": task, "spec": dataclasses.asdict(spec)}).encode("utf-8") + b"\n"
    except (TypeError, ValueError) as exc:
        raise _NotBorn("its task record is not plain data") from exc
    LAST_JOB.clear()  # while this one runs, no beat says that it ended
    repo, started = pathlib.Path(__file__).resolve().parents[1], time.monotonic()
    env = runtime_environ()  # this task's settings, as the capture here would read them
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(repo), **lifeline_parent_env())
    if not sys.dont_write_bytecode:  # a worker that caches its bytecode in its data dir's prefix: its job reads the
        del env["PYTHONDONTWRITEBYTECODE"]  # same prefix and caches there what the worker never imported itself
    held: list = []  # the job, once it exists: published before any custody write
    whole = False

    def published(proc: subprocess.Popen) -> None:
        held.append(proc)
        _published(proc)

    try:
        try:  # its stderr joins this process's relay (where one runs); its stdout is the protocol
            with relayed_child_output() as diagnostics:
                proc = spawn_supervised(
                    [child_interpreter(env), *_ENTRY, current_custody_session_id(), str(root),
                     "held" if store_bindings.last_known(root) else "none"],
                    drive_root=pathlib.Path(root), purpose="memory_view", scope="task",
                    owner_task_id=_turn_owner or str(task.get("id") or ""), cwd=str(repo), env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, on_spawn=published,
                    **({} if diagnostics is None else {"stderr": diagnostics}))
        except Exception as exc:  # no relay, no process, a refused root or launch, no custody row: nothing was read
            raise _NotBorn(f"its job could not start ({type(exc).__name__}: {exc})") from exc
        try:  # its record first, under no lock (a large one waits for its reader); a job that ended at birth
            proc.stdin.write(request)  # says why on its own line, read next
            proc.stdin.flush()
        except OSError:  # its record did not reach it: a job still waiting for one ends at this closing
            with contextlib.suppress(OSError):
                proc.stdin.close()
        born = proc.stdout.readline()  # no allowance: a start takes what the machine's load makes it take
        if born != b"R\n" or _stopped:
            said = born[2:].decode("utf-8", "replace").strip() if born.startswith(b"N ") else ""
            raise _NotBorn(said or f"its job did not come to its read (exit {proc.poll()})")
        try:  # the read starts at this command: one byte into an emptied pipe, sent under the owner's Pause's own
            with owner_pause.launch_admission(  # exclusion with the grant this task's own row carries, or not at all
                    _member(root, task), root_resume=task.get("_budget_pause_resume")):
                proc.stdin.write(b"\n")
                proc.stdin.flush()  # held open: its closing is how the job learns this process is gone
        except Exception as exc:
            raise _NotBorn(f"its job was not told to read ({type(exc).__name__}: {exc})") from exc
        ended: dict = {}
        try:
            head = _line(proc, b"H")
            view = view_of(_received(proc, ended), head["sequence"])
        except (ValueError, UnicodeError, KeyError, TypeError, AttributeError) as exc:
            raise ViewJobFailed(f"the memory view job of task {task.get('id')} sent what is no view "
                                f"({type(exc).__name__}: {exc})") from exc
        if ended.get("sha256") != view_sha256(view):
            raise ViewJobFailed(f"the memory view job of task {task.get('id')} delivered a view that is not whole")
        whole = True
    finally:
        for proc in held:
            _jobs.discard(proc)
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close() if pipe is not None else None
                except OSError:
                    pass
            try:
                proc.wait(timeout=_EXIT_SEC if whole else 0)  # a whole view's job leaves by itself
            except subprocess.TimeoutExpired:
                kill_process_tree(proc)
                proc.wait()
    if rendered is not None:
        rendered[:] = head["rendered"]
    context_timing.join_window(head["window"])
    LAST_JOB.update(peak_bytes=ended.get("peak_bytes"), seconds=round(time.monotonic() - started, 3),
                    cpu_seconds=ended.get("cpu_seconds"))  # far under ``seconds``: it waited, for a processor or the disk
    object.__setattr__(view, "_job", dict(LAST_JOB))  # for this build's receipt (``context._record_memory_view``)
    if _turn_beat is not None:  # now, not at the next tick: many a helper has made its first Main call by then
        _turn_beat()
    return view


def _line(proc: subprocess.Popen, kind: bytes) -> dict:
    """The job's next control line of ``kind`` (``\\t<kind>\\t<json>``); its own failure line (``X``) or anything else
    is its failure, named as far as it named it. Never waits for the job: ``_from_job`` ends what is left of it."""
    line = proc.stdout.readline()
    while line == b"\n":  # the bare line a failing job puts before its ``X``
        line = proc.stdout.readline()
    if line.startswith(b"\t" + kind + b"\t") and line.endswith(b"\n"):
        return json.loads(line[3:])
    said = json.loads(line[3:]).get("error", "") if line.startswith(b"\tX\t") and line.endswith(b"\n") else ""
    raise ViewJobFailed(f"the memory view job ended before its view was whole ({said or f'exit {proc.poll()}'})")


def _received(proc: subprocess.Popen, ended: dict) -> Iterator[Frame]:
    for line in proc.stdout:
        if not line.endswith(b"\n"):
            break
        if line == b"\n":
            continue
        if line.startswith(b"\tZ\t"):
            ended.update(json.loads(line[3:]))
            return
        if line.startswith(b"\tX\t"):  # its own failure while it sent its view
            raise ViewJobFailed("the memory view job ended before its view was whole "
                                f"({json.loads(line[3:]).get('error', '')})")
        name, tab, text = line[:-1].partition(b"\t")
        yield name.decode("ascii"), text.decode("utf-8") if tab else None
    raise ViewJobFailed(f"the memory view job ended before its view was whole (exit {proc.poll()})")


def main() -> None:
    """The job: ``python -m ouroboros.memory_view_job <custody session> <data root> <held|none>``."""
    out = os.fdopen(os.dup(1), "wb")  # the protocol's own descriptor
    os.dup2(2, 1)  # whatever anything prints to stdout is a diagnostic, never a frame
    from ouroboros import context_timing, platform_darwin_abi, store, store_bindings

    platform_darwin_abi.go_before_ordinary_work(platform_darwin_abi.BEHIND_THE_SERVER)  # beside the worker that waits
    from ouroboros.process_custody import adopt_session_id, start_parent_lifeline
    from ouroboros.observability import SecretRedactingLogFilter
    from ouroboros.process_logging import utc_log_formatter

    handler = logging.StreamHandler()  # its records as its worker's read: dated, named, secrets masked
    handler.setFormatter(utc_log_formatter())
    handler.addFilter(SecretRedactingLogFilter())
    logging.getLogger().addHandler(handler)
    adopt_session_id(sys.argv[1])
    start_parent_lifeline(label="memory_view")
    root = sys.argv[2]

    def line(kind: bytes, facts: dict) -> None:
        out.write(b"\t" + kind + b"\t" + recorded_json(facts).encode("utf-8") + b"\n")

    try:  # a display falls back to the bindings map its own process last read: a new process reads one, waiting
        store_bindings.projection(root)
    except store.StoreError as exc:
        if sys.argv[3] == "held":  # the worker holds a map this process could not read
            out.write(f"N the task bindings did not answer a new process ({type(exc).__name__})\n".encode("utf-8"))
            out.flush()
            return
    request = sys.stdin.buffer.readline()
    if not request:
        return  # the worker went before it asked: nothing was read
    out.write(b"R\n")  # its record is here: its worker's command will find an emptied pipe
    out.flush()
    if not sys.stdin.buffer.readline():
        return  # no command: the worker went, or the owner's Pause met it; nothing was read
    threading.Thread(target=_end_with_worker, daemon=True).start()
    request, rendered = json.loads(request), []
    def sent(snapshot: mv.MemoryViewSnapshot) -> Iterator[Frame]:
        for name, text in frames(snapshot):
            # Encoded before any of it is written: a text that has no bytes is named by its failure, not by a cut frame.
            out.writelines((name.encode("ascii"), *((b"\t", text.encode("utf-8")) if text is not None else ()), b"\n"))
            yield name, text

    try:
        with context_timing.collector_rests(), context_timing.measured_sections():
            spec = mv.ViewSpec(**request["spec"])
            if spec.other_conversations and sys.platform == "darwin":
                context_timing.timed("memory_view.index_ahead", _index_ahead, root)
            snapshot = _captured(root, request["task"], spec, rendered)
            window = context_timing.section_spans()
        line(b"H", {"sequence": snapshot.chronicle_sequence, "rendered": rendered, "window": window})
        digest = hashlib.sha256()
        for piece in joined(sent(snapshot)):
            digest.update(piece.encode("utf-8"))
        line(b"Z", {"sha256": digest.hexdigest(), "peak_bytes": _own_peak(),
                    "cpu_seconds": round(time.process_time(), 3)})
    except BaseException as exc:  # its own failure, in the read or the sending, named to its worker
        out.write(b"\n")  # ends a frame it may have been cut in
        line(b"X", {"error": f"{type(exc).__name__}: {exc}"[:500]})
        out.flush()
        raise
    out.flush()
    os._exit(0)  # its view is sent and nothing is owed: a large heap is not torn down object by object


def _index_ahead(root: Any) -> None:
    """macOS: a view of all rooms reads most of the chronicle's index, a page here and a page there, and the system can
    drop the pages of a file nobody holds open once other programs open many files. So the job first reads the whole
    index once, in order, and holds it open for its life; the capture then finds the pages in memory. The descriptor is
    never closed: closing one would drop the locks SQLite takes on the same file in this process. The capture needs none
    of it: where there is no index yet, or it cannot be read, the capture goes on as it always did."""
    from ouroboros.chronicle_store import ChronicleStore

    try:
        held, piece = os.open(ChronicleStore(root).index_path, os.O_RDONLY), bytearray(1 << 20)
        while os.readv(held, [piece]):
            pass
    except FileNotFoundError:  # nothing was ever written, or the capture will make it
        pass
    except OSError as exc:
        log.warning("The chronicle's index was not read ahead: %s", exc)


def _end_with_worker() -> None:
    """The job's lifeline on every platform: its worker holds the other end of its stdin for as long as it wants the
    view, so that end's closing (the view taken, or the worker gone) ends this process at once."""
    try:
        sys.stdin.buffer.read(1)
    finally:
        os._exit(0)


def _own_peak() -> Optional[int]:
    """This job's largest size, read once its view is sent; the job lives for one read, so its lifetime is that read.
    macOS: the footprint's own high-water mark (compressed pages included). Elsewhere the larger of its size now
    (``update_generation_facts._rss``) and the stdlib's peak resident size; where neither has a peak (Windows), its
    size now."""
    from ouroboros.update_generation_facts import _footprint, _rss

    try:
        if sys.platform == "darwin":
            return _footprint(peak=True)
    except (OSError, AttributeError):
        pass
    sizes = [_rss()[0] or 0]
    try:
        import resource

        sizes.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    except (ImportError, OSError):
        pass
    return max(sizes) or None


if __name__ == "__main__":
    main()
