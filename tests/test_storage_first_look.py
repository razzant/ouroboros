"""A count's first look and its unfinished attempt: early sizes that never change the count, never read as its shares,
and never stand in for a saved count (storage module docstring)."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import queue
import stat
import subprocess
import sys
import threading
import time

import pytest

from ouroboros import storage
from ouroboros.platform_layer import subprocess_new_group_kwargs
from ouroboros.storage import StorageCounter, load_attempt, load_saved, measure, save_count
from tests.test_storage_dashboard_backend import REPO, _join, _table, _write
from tests.test_storage_deleted_folders import UNLISTABLE, _child_env, _deleted

ATTEMPT = storage.ATTEMPT_FILE
WHOLE = 5.0  # a turn no place of these small trees outlasts: every place finishes its look
_TIMES = {"started_at", "finished_at", "duration_seconds", "volume", "observed_at", "measured_at"}


def _tree(tmp_path):
    """A data folder with what a count must keep exact: a file linked from two places, a place nested in another,
    an unreadable folder, a deleted Project's folder inside a place and one outside every place."""
    data, program, worktrees = tmp_path / "data", tmp_path / "program", tmp_path / "data" / "worktrees"
    projects, gone = tmp_path / "work" / "projects", tmp_path / "elsewhere" / "gone"
    for index in range(600):
        _write(data / "observability" / "calls" / f"c{index}.json", 100 + index)
    shared = _write(data / "observability" / "shared.bin", 64 * 1024)
    _write(data / "archive" / "own.bin", 5_000)
    os.link(shared, data / "archive" / "shared.bin")  # counted once in the count, by its first place
    _write(data / "state" / "db.sqlite", 9_000)
    _write(data / "state" / "locked" / "inside.bin", 10)
    _write(worktrees / "copy" / "file.py", 700)  # the configured worktree root, nested in the data folder
    _write(projects / "inside" / "notes.md", 800)  # a deleted Project's folder inside project_folders
    _write(gone / "big.bin", 3_000)
    _write(program / "app.py", 300)
    _deleted(data, "inside", projects / "inside")
    _deleted(data, "gone", gone)
    table = _table(data, REPO_DIR=str(program), get_subagent_worktree_root=str(worktrees),
                   get_subagent_projects_root=str(projects))
    return data, table


@contextlib.contextmanager
def _unreadable(folder):
    folder.chmod(0)
    try:
        yield
    finally:
        folder.chmod(stat.S_IRWXU)


def _stable(value):
    """The record without the facts of when it ran: what two counts of one tree must share."""
    if isinstance(value, dict):
        return {key: _stable(item) for key, item in value.items() if key not in _TIMES}
    if isinstance(value, list):
        return [_stable(item) for item in value]
    return value


def _run(data, table, monkeypatch, turn, **kwargs):
    monkeypatch.setattr(storage, "_GLANCE_TURN", turn)
    lines = []
    return measure(data, places=table, progress=lines.append, sleep=lambda _s: None, **kwargs), lines


def _rows(lines, key):
    return {row["name"]: row for row in (lines[-1][key] if lines else [])}


def _place(record, place_id):
    return next(place for place in record["places"] if place["id"] == place_id)


def _plain_table(data, tmp_path):
    return _table(data, REPO_DIR=str(tmp_path / "absent-program"))


@UNLISTABLE
def test_the_first_look_leaves_the_count_exactly_as_it_was(tmp_path, monkeypatch):
    data, table = _tree(tmp_path)
    with _unreadable(data / "state" / "locked"):
        without, _plain = _run(data, table, monkeypatch, 0.0)  # each turn spent before its first root
        record, lines = _run(data, table, monkeypatch, WHOLE)
    assert _stable(record) == _stable(without)
    assert record["unreadable"] == 1 and record["deleted_projects"]["state"] == "counted"
    assert {row["state"] for row in record["deleted_projects"]["folders"]} == {"measured"}
    order = [row["id"] for row in table]
    looked = [line["current"] for line in lines if line["place"] == storage.GLANCE_PHASE]
    assert looked == order, "every place is named once, in order, as its one turn starts"
    assert set(_rows(lines, "glance")) == set(order), "a small tree's places all finish their turn"
    assert all(line["places_done"] == 0 and line["bytes"] == 0 and line["done"] == []
               for line in lines if line["place"] == storage.GLANCE_PHASE), "nothing is counted during the look"
    assert all(line["basis"] == record["basis"] for line in lines)


@UNLISTABLE
def test_a_first_look_row_is_its_folder_alone_never_its_share_of_the_count(tmp_path, monkeypatch):
    data, table = _tree(tmp_path)
    with _unreadable(data / "state" / "locked"):
        record, lines = _run(data, table, monkeypatch, WHOLE)
    glance, done = _rows(lines, "glance"), _rows(lines, "done")  # the last line: the outside folders' walk
    shared = os.stat(data / "observability" / "shared.bin")
    shared_bytes = (shared.st_blocks * 512) if record["basis"] == "allocated" else shared.st_size
    archives = next(place for place in record["places"] if place["id"] == "archives")
    assert done["archives"]["bytes"] == archives["bytes"], "the count gives the linked file to its first place"
    assert glance["archives"]["bytes"] == archives["bytes"] + shared_bytes, "the look counts it in both places"
    assert glance["archives"]["files"] == archives["files"] + 1
    # An unreadable folder keeps the place's known size and says it is a floor, in the look and in the count alike.
    state = _place(record, "app_state")
    assert glance["app_state"] == done["app_state"] == {"name": "app_state", "bytes": state["bytes"],
                                                        "files": state["files"], "unreadable": 1}
    # The nested worktree root is its own place in the look as in the count; the data folder's rest skips it.
    assert glance["working_copies"] == done["working_copies"] and glance["working_copies"]["files"] == 1
    assert glance["data_other"] == done["data_other"]
    assert set(glance) == {row["id"] for row in table}, "a small tree's places all finish their turn"


def test_the_file_the_server_keeps_while_the_count_runs_is_never_counted(tmp_path, monkeypatch):
    """The server rewrites ATTEMPT_FILE as a running count's rows change: the look and the count pass over it and the
    copies an atomic write makes beside it, any writer's, so a count reads an unchanged tree as it did without them."""
    data = tmp_path / "data"
    _write(data / "state" / "db.sqlite", 9_000)
    _write(data / "state" / f"{ATTEMPT.name}.old", 700)  # another name beside it is counted
    table = _plain_table(data, tmp_path)
    before, looked = _run(data, table, monkeypatch, WHOLE)
    _write(data / ATTEMPT, 5_000)
    _write(data / "state" / f".{ATTEMPT.name}.tmp.4243.1.0a1b2c3d", 5_000)  # utils._atomic_overwrite's copy
    record, lines = _run(data, table, monkeypatch, WHOLE)
    assert _stable(record) == _stable(before) and _place(record, "app_state")["files"] == 2
    assert _rows(lines, "glance")["app_state"] == _rows(looked, "glance")["app_state"]


def test_a_look_its_turn_ends_gives_what_it_read_as_a_floor_and_nothing_when_it_read_nothing(tmp_path, monkeypatch):
    """A place whose turn ends mid-walk answers the files it read, marked ``partial``; one whose turn ended before it
    read a file has no row, never zero; one that finished, even empty, is a plain row; an undecided one has none."""
    data = tmp_path / "data"
    for index in range(2):
        _write(data / "observability" / f"slow{index}.bin", 10)  # one read, then the turn is over
        _write(data / "task_results" / f"slow-refused{index}.bin", 10)  # one refused, then the turn is over
    (data / "archive").mkdir()  # present and empty: a truthful zero
    unknown = {"id": "project_folders", "group": "work", "roots": [], "undecided": "Choose the project folder"}
    table = [row if row["id"] != "project_folders" else unknown for row in _plain_table(data, tmp_path)]
    now, real = [0.0], storage._listing_stat

    def slow_disk(entry, directory_fd):
        if entry.name.startswith("slow"):
            now[0] += 1.0  # longer than a turn
            if "refused" in entry.name:
                raise PermissionError(13, "Permission denied", entry.name)
        return real(entry, directory_fd)

    monkeypatch.setattr(storage, "_listing_stat", slow_disk)
    monkeypatch.setattr(storage, "_GLANCE_TURN", 0.5)
    lines = []
    record = measure(data, places=table, progress=lines.append, clock=lambda: now[0], sleep=lambda _s: None)
    glance = _rows(lines, "glance")
    assert glance["model_calls"] == {"name": "model_calls", "bytes": _place(record, "model_calls")["bytes"] // 2,
                                     "files": 1, "unreadable": 0, "partial": True}, "what it read by then"
    assert "task_results" not in glance and "project_folders" not in glance, "unknown, never zero"
    assert glance["archives"] == {"name": "archives", "bytes": 0, "files": 0, "unreadable": 0}
    assert [name for name, row in glance.items() if "partial" in row] == ["model_calls"]
    assert _place(record, "model_calls")["files"] == 2 and _place(record, "task_results")["unreadable"] == 2


def test_a_refused_entry_ends_a_spent_turn_as_a_read_one_does(tmp_path, monkeypatch):
    """The turn's end is checked before every entry, read or refused (one blocking call is never interrupted): five
    entries of task_results taking 13 virtual seconds each cost the look one of them, so archives still gets its turn
    and the count starts after it. Checked only after a ``stat`` that succeeded, the refusals would hold it for five."""
    data = tmp_path / "data"
    for index in range(5):
        _write(data / "task_results" / f"slow{index}.bin", 10)
    _write(data / "archive" / "a.bin", 20)
    table = _plain_table(data, tmp_path)
    real, now, turn_of_the_module = storage._listing_stat, [0.0], storage._GLANCE_TURN

    def run(turn, refused):
        def slow_disk(entry, directory_fd):
            if entry.name.startswith("slow"):
                now[0] += 13.0
                if refused:
                    raise PermissionError(13, "Permission denied", entry.name)
            return real(entry, directory_fd)

        monkeypatch.setattr(storage, "_listing_stat", slow_disk)
        monkeypatch.setattr(storage, "_GLANCE_TURN", turn)
        now[0], lines, started = 0.0, [], {}

        def progress(facts):
            lines.append(facts)
            started.setdefault(facts["current"] if facts["place"] == storage.GLANCE_PHASE else "count", now[0])

        record = measure(data, places=table, progress=progress, clock=lambda: now[0], sleep=lambda _s: None)
        return record, _rows(lines, "glance"), started

    for refused in (True, False):
        record, glance, started = run(turn_of_the_module, refused)
        assert started["archives"] == started["count"] == 13.0, "one blocking call, then the turn is over"
        assert ("task_results" in glance) is not refused and glance["archives"]["files"] == 1
        assert _place(record, "task_results")["unreadable"] == (5 if refused else 0)
        assert _stable(record) == _stable(run(0.0, refused)[0]), "the count is the same with or without the look"


def test_a_turn_ends_between_roots_so_an_empty_one_costs_only_its_open(tmp_path, monkeypatch):
    """Seven empty roots, each open taking a virtual second: the half-second turn ends after the first, not the
    seventh, and the count starts then."""
    data = tmp_path / "data"
    roots = [(os.path.realpath(data), (f"scratch{index}",)) for index in range(7)]
    for index in range(7):
        (data / f"scratch{index}").mkdir(parents=True)
    now, real, started = [0.0], storage._open_root, []

    def slow_open(base, parts):
        now[0] += 1.0
        return real(base, parts)

    monkeypatch.setattr(storage, "_open_root", slow_open)
    monkeypatch.setattr(storage, "_GLANCE_TURN", 0.5)
    record = measure(data, places=[{"id": "session_scratch", "group": "temporary", "roots": roots}],
                     progress=lambda facts: facts["place"] == storage.GLANCE_PHASE or started.append(now[0]),
                     clock=lambda: now[0], sleep=lambda _s: None)
    assert started[0] == 1.0, "one open, then the turn is over"
    assert _place(record, "session_scratch")["bytes"] == 0 and now[0] == 8.0, "the count opens all seven"


def test_every_look_row_is_sent_before_the_registered_folders_are_read(tmp_path, monkeypatch):
    """``read_folders`` stats every deleted Project's folder, which a hung mount can hold: after the look, and only
    once every row the look made is sent, the last place's too, under no place and with nothing counted yet."""
    data, program = tmp_path / "data", tmp_path / "program"
    _write(data / "observability" / "a.bin", 10)
    _write(program / "app.py", 300)  # the place looked at last
    lines, sent, real = [], [], storage.read_folders

    def read(*args):
        sent.append(list(lines))
        return real(*args)

    monkeypatch.setattr(storage, "read_folders", read)
    monkeypatch.setattr(storage, "_GLANCE_TURN", WHOLE)
    measure(data, places=_table(data, REPO_DIR=str(program)), progress=lines.append, sleep=lambda _s: None)
    looked = [line["current"] for line in lines if line["place"] == storage.GLANCE_PHASE]
    assert len(sent) == 1 and [line["current"] for line in sent[0] if line["place"] == storage.GLANCE_PHASE] == looked
    last = sent[0][-1]
    assert [row["name"] for row in last["glance"]] == looked and looked[-1] == "program", "every row, the last too"
    assert last["glance"][-1]["files"] == 1 and last["glance"][-1]["bytes"] > 0
    assert (last["place"], last["places_done"], last["bytes"], last["files"], last["done"]) == ("", 0, 0, 0, [])


def test_a_place_folder_made_while_the_count_runs_counts_once_in_its_place(tmp_path, monkeypatch):
    """A log rotator makes ``archive/`` after the roots were resolved: its path is archives' still, so the rest of the
    data folder passes over it and its file is counted once."""
    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    monkeypatch.setattr(storage, "_GLANCE_TURN", WHOLE)

    def rotate(facts):
        if facts["place"] == storage.GLANCE_PHASE and facts["current"] == "task_results":
            _write(data / "archive" / "journal.1", 880_000)

    record = measure(data, places=_plain_table(data, tmp_path), progress=rotate, sleep=lambda _s: None)
    assert _place(record, "archives")["files"] == 1 and _place(record, "data_other")["files"] == 0
    assert record["files"] == 2


@UNLISTABLE
def test_a_place_the_count_cannot_read_loses_its_first_look_row(tmp_path, monkeypatch):
    """Looked at, then unreadable to the count: the saved count will say unknown, so no earlier look stands as its
    size."""
    data = tmp_path / "data"
    _write(data / "archive" / "a.bin", 20)
    folder, lines = data / "archive", []

    def progress(facts):
        lines.append(facts)
        if facts["place"] == "archives":
            folder.chmod(0)  # access changed as the count reached it

    monkeypatch.setattr(storage, "_GLANCE_TURN", WHOLE)
    try:
        record = measure(data, places=_plain_table(data, tmp_path), progress=progress, sleep=lambda _s: None)
    finally:
        folder.chmod(stat.S_IRWXU)
    assert any("archives" in {row["name"] for row in line["glance"]} for line in lines), "it was looked at"
    assert _place(record, "archives")["bytes"] is None
    assert "archives" not in _rows(lines, "glance") and "archives" not in _rows(lines, "done")


@UNLISTABLE
@pytest.mark.parametrize("last", ["read", "unreadable"])
def test_the_last_place_is_sent_as_counted_before_the_count_is_saved(tmp_path, monkeypatch, last):
    """A save the disk refuses ends the count after its walk, and the server keeps the rows of the last line it read:
    that line holds the last place as the count measured it, or without its look when the count could not read it."""
    data, program, lines = tmp_path / "data", tmp_path / "program", []
    _write(data / "observability" / "a.bin", 10)
    _write(program / "app.py", 300)  # the place counted last

    def progress(facts):
        lines.append(facts)
        if last == "unreadable" and facts["place"] == "program":
            program.chmod(0)

    monkeypatch.setattr(storage, "_GLANCE_TURN", WHOLE)
    try:
        record = measure(data, places=_table(data, REPO_DIR=str(program)), progress=progress, sleep=lambda _s: None)
    finally:
        program.chmod(stat.S_IRWXU)
    kept = storage._attempt(lines[-1])  # what the server keeps when the save that follows is refused
    assert (lines[-1]["place"], lines[-1]["places_done"]) == ("", len(record["places"]))
    if last == "read":
        assert {"name": "program", "bytes": _place(record, "program")["bytes"], "files": 1, "unreadable": 0} in kept["done"]
    else:
        assert _place(record, "program")["bytes"] is None
        assert "program" not in {row["name"] for row in kept["glance"] + kept["done"]}, "no look stands as its size"


def test_a_place_whose_folder_another_place_holds_has_no_first_look(tmp_path, monkeypatch):
    data, shared = tmp_path / "data", tmp_path / "work" / "shared"
    _write(data / "observability" / "a.bin", 10)
    _write(shared / "repo" / "a.py", 500)
    table = _table(data, REPO_DIR=str(tmp_path / "absent-program"), get_subagent_projects_root=str(shared),
                   get_subagent_worktree_root=str(shared))  # two settings naming one folder
    record, lines = _run(data, table, monkeypatch, WHOLE)
    glance, done = _rows(lines, "glance"), _rows(lines, "done")
    assert glance["project_folders"]["files"] == 1 and _place(record, "project_folders")["files"] == 1
    assert "working_copies" not in glance, "its folder on its own is project_folders' row, never an empty one"
    assert done["working_copies"]["bytes"] == 0, "its share of the count is what the first place left it, as before"


def test_a_place_two_of_whose_roots_are_one_folder_keeps_its_look(tmp_path, monkeypatch):
    data = tmp_path / "data"
    _write(data / "memory" / "note.md", 40)
    try:
        (data / "skills").symlink_to(data / "memory", target_is_directory=True)  # its own two roots, one folder
    except OSError:
        pytest.skip("this system makes no folder link")
    record, lines = _run(data, _plain_table(data, tmp_path), monkeypatch, WHOLE)
    assert _rows(lines, "glance")["memory_skills"]["files"] == 1 == _place(record, "memory_skills")["files"]


# ---- the server: what it keeps of an unfinished count ---------------------------------------


class _Child:
    """A count child the test speaks for: ``say`` hands its owner one line, ``end`` closes its output; lines said
    before a kill are still read, as from a pipe."""

    def __init__(self, args):
        self.pid, self.stdout, self.args, self.code = 4243, self, tuple(args), None
        self._lines, self._killed = queue.Queue(), threading.Event()

    def say(self, line):
        self._lines.put(json.dumps(line).encode() + b"\n")

    def end(self, code):
        self.code = code
        self._lines.put(b"")

    def readline(self, _limit=0):
        while True:
            with contextlib.suppress(queue.Empty):
                return self._lines.get(timeout=0.01)
            if self._killed.is_set():
                return b""

    def close(self):
        pass

    def wait(self):
        return -9 if self._killed.is_set() else self.code

    def poll(self):
        return self.wait() if self._killed.is_set() or self.code is not None else None

    def kill(self):
        self._killed.set()


def _spawned(monkeypatch):
    children = []

    def spawn(_data_root, _repo_dir, _purpose, *, args=(), **_kwargs):
        children.append(_Child(args))
        return children[-1]

    monkeypatch.setattr("ouroboros.startup_historical_audit.spawn_maintenance_job", spawn)
    return children


def _counter(request):
    """A server's count owner, its count stopped and joined however the test ends."""
    counter = StorageCounter()
    request.addfinalizer(lambda: (counter.cancel(), _join(counter)))
    return counter


def _until(ready, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not ready():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def _progress(**facts):
    return {"event": "progress", "started_at": "the child's own clock", "place": "archives", "current": "",
            "places_done": 0, "places_total": 13, "bytes": 0, "files": 0, "done": [], "glance": [],
            "basis": "allocated", **facts}


def _saved_count(data, tmp_path, **changes):
    record = {**measure(data, places=_plain_table(data, tmp_path), sleep=lambda _s: None), **changes}
    save_count(data, record)
    return record


def test_an_unfinished_count_stays_beside_the_saved_count_it_followed_until_its_places_stand(tmp_path, monkeypatch):
    """The server keeps a running count's rows, on disk too for the next server, under the start it admitted and the
    saved count it followed; Stop leaves them, the next count removes them, a count whose places stand retires them."""
    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    earlier = _saved_count(data, tmp_path)
    children, counter = _spawned(monkeypatch), StorageCounter()
    assert counter.start(data, REPO)
    _until(lambda: children)
    started_at = counter.projection(data)["counting"]["started_at"]
    assert children[0].args == ("--started-at", started_at), "the child counts under the start its owner admitted"
    children[0].say(_progress())
    _until(lambda: counter.projection(data)["counting"]["place"] == "archives")
    assert not (data / ATTEMPT).exists(), "nothing measured yet: nothing kept"
    look = {"name": "archives", "bytes": 4096, "files": 1, "unreadable": 0, "partial": True}
    children[0].say(_progress(glance=[look]))
    _until(lambda: (data / ATTEMPT).exists())
    kept = {"started_at": started_at, "basis": "allocated", "glance": [look], "done": []}
    assert json.loads((data / ATTEMPT).read_text(encoding="utf-8")) == {
        "_schema_version": storage.SCHEMA_VERSION, **kept, "after": earlier["started_at"]}
    assert counter.projection(data)["attempt"] is None, "a running count answers for itself"
    assert counter.cancel() is True
    _join(counter)
    stopped = counter.projection(data)
    assert stopped["error"]["stopped"] is True and stopped["attempt"] == kept
    assert stopped["count"]["finished_at"] == earlier["finished_at"], "the saved count stands as it was"
    assert StorageCounter().projection(data)["attempt"] == kept, "the next server reads what this one kept"

    assert counter.start(data, REPO)
    _until(lambda: len(children) == 2)
    assert not (data / ATTEMPT).exists() and counter.projection(data)["attempt"] is None, "nothing is resumed"
    started_at = counter.projection(data)["counting"]["started_at"]
    children[1].say(_progress(glance=[look]))
    _until(lambda: (data / ATTEMPT).exists())
    save_count(data, {**earlier, "started_at": started_at})  # its places stand; then an outside folder fails it
    children[1].say({"status": "failed", "message": "The count failed: OSError."})
    children[1].end(1)
    _join(counter)
    failed = counter.projection(data)
    assert failed["error"]["message"] == "The count failed: OSError." and failed["count"]["started_at"] == started_at
    assert failed["attempt"] is None and not (data / ATTEMPT).exists()


def _disk(monkeypatch, full):
    """``atomic_write_json`` refusing while FULL[0] is true, as a full disk; each refusal noted in FULL[1:]."""
    real = storage.atomic_write_json

    def write(path, value, *args, **kwargs):
        if full[0]:
            full.append(path)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, value, *args, **kwargs)

    monkeypatch.setattr(storage, "atomic_write_json", write)
    return full


def test_rows_the_disk_refuses_answer_through_stop_on_this_server_saying_a_restart_loses_them(tmp_path, monkeypatch,
                                                                                            caplog, request):
    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    _disk(monkeypatch, [True])
    caplog.set_level(logging.WARNING, logger="ouroboros.storage")
    children, counter = _spawned(monkeypatch), _counter(request)
    assert counter.start(data, REPO)
    _until(lambda: children)
    started_at = counter.projection(data)["counting"]["started_at"]
    done = {"name": "engine", "bytes": 8192, "files": 2, "unreadable": 0}
    children[0].say(_progress(place="task_results", basis="logical", done=[done]))
    _until(lambda: counter.projection(data)["counting"].get("kept") is False)  # live, beside the rows
    assert counter.projection(data)["counting"]["done"] == [done]
    children[0].say(_progress(place="archives", basis="logical", done=[done]))  # refused again: logged once
    assert counter.cancel() is True
    _join(counter)
    stopped = counter.projection(data)
    assert stopped["error"]["stopped"] is True
    assert stopped["attempt"] == {"started_at": started_at, "basis": "logical", "glance": [], "done": [done],
                                  "kept": False}
    assert not (data / ATTEMPT).exists() and caplog.text.count("could not be kept on disk") == 1
    assert StorageCounter().projection(data)["attempt"] is None, "a restart loses what the disk refused, never more"


@pytest.mark.parametrize("taken_by", ["the next line", "the end of the count"])
def test_rows_a_full_disk_takes_once_it_has_room_lose_their_warning_and_outlive_a_restart(tmp_path, monkeypatch,
                                                                                         taken_by, request):
    """One refusal, then room: the next write takes the rows, a progress line's or the count's end (Stop with no line
    after the refusal), never a page read's."""
    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    full = _disk(monkeypatch, [True])
    children, counter = _spawned(monkeypatch), _counter(request)
    assert counter.start(data, REPO)
    _until(lambda: children)
    started_at = counter.projection(data)["counting"]["started_at"]
    look = {"name": "archives", "bytes": 4096, "files": 1, "unreadable": 0}
    children[0].say(_progress(glance=[look]))
    _until(lambda: counter.projection(data)["counting"].get("kept") is False)
    full[0] = False
    assert counter.projection(data)["counting"]["kept"] is False and not (data / ATTEMPT).exists(), "no read writes"
    if taken_by == "the next line":
        children[0].say(_progress(glance=[look], current="memory"))
        _until(lambda: "kept" not in counter.projection(data)["counting"])
        assert (data / ATTEMPT).exists()
    assert counter.cancel() is True
    _join(counter)
    kept = {"started_at": started_at, "basis": "allocated", "glance": [look], "done": []}
    assert counter.projection(data)["attempt"] == kept, "no warning once the disk took them"
    assert StorageCounter().projection(data)["attempt"] == kept, "a restart finds them"
    assert len(full) == 2, "refused once"


@pytest.mark.parametrize("removal", ["taken", "refused"])
def test_rows_the_disk_refuses_take_the_older_rows_on_it_with_them(tmp_path, monkeypatch, request, removal):
    """Kept once, then refused: the file's older rows go with the refusal, so a restart shows none, never those as the
    count's last; a disk that refuses their removal too keeps them, and a restart shows the last rows it took."""
    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    full = _disk(monkeypatch, [False])
    children, counter = _spawned(monkeypatch), _counter(request)
    assert counter.start(data, REPO)
    _until(lambda: children)
    look = {"name": "archives", "bytes": 4096, "files": 1, "unreadable": 0}
    children[0].say(_progress(glance=[look]))
    _until(lambda: (data / ATTEMPT).exists())
    full[0], real_unlink = True, type(data).unlink

    def unlink(path, *args, **kwargs):  # a read-only disk: neither the write nor the removal takes
        if path.name == ATTEMPT.name:
            raise OSError(errno.EROFS, "Read-only file system")
        return real_unlink(path, *args, **kwargs)

    if removal == "refused":
        monkeypatch.setattr(type(data), "unlink", unlink)
    done = {"name": "model_calls", "bytes": 8192, "files": 2, "unreadable": 0}
    children[0].say(_progress(glance=[look], done=[done]))
    _until(lambda: len(full) > 1)
    assert counter.cancel() is True
    _join(counter)
    restart = StorageCounter().projection(data)["attempt"]
    if removal == "refused":
        assert restart["glance"] == [look] and restart["done"] == [], "the last rows the disk took"
    else:
        assert not (data / ATTEMPT).exists() and restart is None, "never the older"
    stopped = counter.projection(data)["attempt"]
    assert stopped["done"] == [done] and stopped["glance"] == [look] and stopped["kept"] is False


def test_an_unfinished_count_answers_by_the_saved_count_it_followed_whatever_the_clocks_say(tmp_path, monkeypatch):
    """A clock set back between counts: the stopped one started "before" the saved count it followed and still stands
    beside it; a later saved count retires it even if its clock reads earlier still. Identity decides, never order."""
    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    record = _saved_count(data, tmp_path, started_at="2026-12-11T12:00:00+00:00")
    monkeypatch.setattr(storage, "utc_now_iso", lambda: "2026-12-11T11:59:00+00:00")
    children, counter = _spawned(monkeypatch), StorageCounter()
    assert counter.start(data, REPO)
    _until(lambda: children)
    children[0].say(_progress(glance=[{"name": "archives", "bytes": 0, "files": 0, "unreadable": 0}]))
    _until(lambda: (data / ATTEMPT).exists())
    assert counter.cancel() is True
    _join(counter)
    shown = StorageCounter().projection(data)["attempt"]
    assert shown is not None and shown["started_at"] == "2026-12-11T11:59:00+00:00"
    save_count(data, {**record, "started_at": "2026-12-11T11:00:00+00:00"})
    assert StorageCounter().projection(data)["attempt"] is None, "the count it followed is no longer the saved one"


def test_a_page_read_across_a_counts_end_never_answers_idle_beside_the_older_count(tmp_path, monkeypatch):
    """The state is read before the saved file, which a count writes before it ends: a read the end overtakes answers
    the count as running (the page polls on) or, once ended, beside the count it saved; never idle with the older."""
    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    earlier = _saved_count(data, tmp_path)
    children, counter = _spawned(monkeypatch), StorageCounter()
    assert counter.start(data, REPO)
    _until(lambda: children)
    started_at, real = counter.projection(data)["counting"]["started_at"], counter.saved

    def read_then_the_count_ends(data_root):
        found = real(data_root)  # the file as this read found it
        if children[0].code is None:
            save_count(data, {**earlier, "started_at": started_at})
            children[0].say({"status": "finished"})
            children[0].end(0)
            _join(counter)
        return found

    monkeypatch.setattr(counter, "saved", read_then_the_count_ends)
    page = counter.projection(data)
    assert page["counting"] is not None or page["count"]["started_at"] == started_at
    after = counter.projection(data)
    assert after["counting"] is None and after["count"]["started_at"] == started_at
    assert "crossed" not in page and "crossed" not in after, "an end alone admits no count"


def test_a_page_read_as_a_count_starts_never_shows_its_rows_as_an_unfinished_count(tmp_path, monkeypatch, request):
    """No count here yet, so a read takes the last server's file; a count admitted meanwhile writes its own rows
    there. That answer says it crossed the start and holds no count's state, never those rows in a stopped count's
    place; the page's next poll shows the count."""
    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    earlier = _saved_count(data, tmp_path)
    children, counter = _spawned(monkeypatch), _counter(request)
    look = {"name": "archives", "bytes": 4096, "files": 1, "unreadable": 0}

    def a_count_starts_meanwhile(data_root, latest):
        if not children:
            assert counter.start(data, REPO)
            _until(lambda: children)
            children[0].say(_progress(glance=[look]))
            _until(lambda: (data / ATTEMPT).exists())  # its rows, where the read below finds them
        return load_attempt(data_root, latest)

    monkeypatch.setattr(storage, "load_attempt", a_count_starts_meanwhile)
    crossed = counter.projection(data, count_token=earlier["finished_at"])
    assert crossed["crossed"] is True
    assert crossed["counting"] is None and crossed["attempt"] is None and crossed["error"] is None
    running = counter.projection(data, count_token=earlier["finished_at"])
    assert running["counting"]["glance"] == [look] and running["attempt"] is None and "crossed" not in running


def test_a_page_read_as_a_count_starts_and_ends_never_keeps_the_stopped_one_beside_it(tmp_path, monkeypatch, request):
    """A stopped count's rows and its error, taken just before the next count is admitted, then the file that count
    saved: the answer carries neither beside the newer count and says it crossed; the next poll finds that count at
    rest."""
    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    earlier = _saved_count(data, tmp_path)
    children, counter = _spawned(monkeypatch), _counter(request)
    assert counter.start(data, REPO)
    _until(lambda: children)
    children[0].say(_progress(glance=[{"name": "archives", "bytes": 4096, "files": 1, "unreadable": 0}]))
    _until(lambda: (data / ATTEMPT).exists())
    assert counter.cancel() is True
    _join(counter)
    stopped, real = counter.projection(data), counter.saved
    assert stopped["attempt"] is not None and stopped["error"]["stopped"] is True

    def the_next_count_runs_meanwhile(data_root):
        if threading.current_thread() is threading.main_thread() and len(children) == 1:
            assert counter.start(data, REPO)
            _until(lambda: len(children) == 2)
            save_count(data, {**earlier, "started_at": children[1].args[1]})
            children[1].say({"status": "finished"})
            children[1].end(0)
            _join(counter)
        return real(data_root)

    monkeypatch.setattr(counter, "saved", the_next_count_runs_meanwhile)
    page = counter.projection(data)
    assert page["count"]["started_at"] == children[1].args[1] and page["crossed"] is True
    assert page["attempt"] is None and page["error"] is None, "nothing of the stopped count beside the newer one"
    rest = counter.projection(data)
    assert rest["count"]["started_at"] == children[1].args[1] and "crossed" not in rest
    assert rest["counting"] is None and rest["attempt"] is None and rest["error"] is None


@pytest.mark.parametrize("slow", ["free", "removers"])
def test_a_count_admitted_as_the_slower_facts_are_read_makes_that_answer_cross(tmp_path, monkeypatch, request, slow):
    """The tray and the removers are read after the count's state, the engine's answer within seconds: another tab's
    Measure admitted meanwhile makes this answer cross too, never an idle one after which the page stops polling."""
    from ouroboros import storage_free, storage_removers

    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    children, counter = _spawned(monkeypatch), _counter(request)
    owner, name = (storage_free.free, "projection") if slow == "free" else (storage_removers, "place_removers")
    real = getattr(owner, name)

    def read_as_a_count_is_admitted(*args, **kwargs):
        if not children:
            assert counter.start(data, REPO)
            _until(lambda: children)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, read_as_a_count_is_admitted)
    page = counter.projection(data)
    assert page["crossed"] is True and page["counting"] is page["error"] is page["attempt"] is None
    assert counter.projection(data)["counting"]["started_at"] == children[0].args[1], "the next poll shows the count"


@pytest.mark.parametrize("fate", ["runs", "stopped", "finished"])
def test_a_poll_across_one_counts_end_and_the_next_ones_start_says_so_and_the_next_poll_is_whole(
        tmp_path, monkeypatch, request, fate):
    """A page polls a running count; while it reads the saved file, that count saves and ends, and the next one is
    admitted, then runs, is stopped or finishes. The answer says it crossed and holds no count's state, so the page
    polls on; its next poll shows the new count as it stands, beside the count it followed or its own."""
    data = tmp_path / "data"
    _write(data / "observability" / "a.bin", 10)
    earlier = _saved_count(data, tmp_path)
    children, counter = _spawned(monkeypatch), _counter(request)
    assert counter.start(data, REPO)
    _until(lambda: children)
    first, real = counter.projection(data)["counting"]["started_at"], counter.saved
    look = {"name": "archives", "bytes": 8192, "files": 1, "unreadable": 0}

    def one_count_ends_and_the_next_starts_meanwhile(data_root):
        found = real(data_root)  # the file as this read found it: the earlier count
        if threading.current_thread() is threading.main_thread() and len(children) == 1:
            save_count(data, {**earlier, "started_at": first, "finished_at": "2026-12-11T13:00:00+00:00"})
            children[0].say({"status": "finished"})
            children[0].end(0)
            _join(counter)
            assert counter.start(data, REPO)
            _until(lambda: len(children) == 2)
            children[1].say(_progress(glance=[look]))
            _until(lambda: (data / ATTEMPT).exists())
            if fate == "stopped":
                assert counter.cancel() is True
            elif fate == "finished":
                save_count(data, {**earlier, "started_at": children[1].args[1], "finished_at": "2026-12-11T14:00:00Z"})
                children[1].say({"status": "finished"})
                children[1].end(0)
            if fate != "runs":
                _join(counter)
        return found

    monkeypatch.setattr(counter, "saved", one_count_ends_and_the_next_starts_meanwhile)
    crossed = counter.projection(data, count_token=earlier["finished_at"])
    assert crossed["crossed"] is True
    assert crossed["counting"] is None and crossed["error"] is None and crossed["attempt"] is None
    after = counter.projection(data, count_token=earlier["finished_at"])
    assert "crossed" not in after
    if fate == "runs":
        assert after["counting"]["glance"] == [look] and after["error"] is None and after["attempt"] is None
    elif fate == "stopped":
        assert after["counting"] is None and after["error"]["stopped"] is True and after["attempt"]["glance"] == [look]
    else:
        assert after["counting"] is None and after["error"] is None and after["attempt"] is None
    assert after["count"]["started_at"] == (children[1].args[1] if fate == "finished" else first)


@pytest.mark.parametrize("change", [
    {"_schema_version": 2}, {"basis": None}, {"basis": "blocks"}, {"started_at": 7}, {"glance": [], "done": []},
    {"after": "2026-12-11T09:00:00+00:00"},
])
def test_an_attempt_file_that_is_not_sizes_or_followed_another_count_shows_nothing(tmp_path, change):
    data = tmp_path / "data"
    row = {"name": "archives", "bytes": 4096, "files": 1, "unreadable": 0}
    raw = {"_schema_version": storage.SCHEMA_VERSION, "started_at": "2026-12-11T10:00:00+00:00", "basis": "logical",
           "glance": [row], "done": [], "after": None, **change}
    _write(data / ATTEMPT, 0).write_text(json.dumps(raw), encoding="utf-8")
    assert load_attempt(data, None) is None


def test_an_attempt_keeps_only_rows_that_are_sizes(tmp_path):
    data = tmp_path / "data"
    good = {"name": "archives", "bytes": 4096, "files": 1, "unreadable": 2}
    bad = [{"name": "a", "bytes": -1, "files": 1, "unreadable": 0}, {"name": "c", "bytes": 1, "files": 1},
           {"name": "b", "bytes": True, "files": 1, "unreadable": 0},
           {"name": 4, "bytes": 1, "files": 1, "unreadable": 0}, "row"]
    before = "2026-12-11T09:00:00+00:00"
    raw = {"_schema_version": storage.SCHEMA_VERSION, "started_at": "2026-12-11T10:00:00+00:00", "basis": "logical",
           "glance": [*bad, {**good, "extra": "dropped", "partial": True}, {**good, "name": "engine", "partial": 1}],
           "done": bad, "after": before}
    _write(data / ATTEMPT, 0).write_text(json.dumps(raw), encoding="utf-8")
    assert load_attempt(data, {"started_at": before}) == {
        "started_at": raw["started_at"], "basis": "logical", "glance": [{**good, "partial": True}, {**good, "name": "engine"}],
        "done": []}
    assert load_attempt(data, None) is None, "it followed a saved count"
    assert load_attempt(data, {"started_at": raw["started_at"]}) is None, "the count that kept it saved its places"
    del raw["after"]
    (data / ATTEMPT).write_text(json.dumps(raw), encoding="utf-8")
    assert load_attempt(data, {"started_at": before}) is None, "a file that names no count it followed"


_HELD_IN_A_PLACE = """
import os, pathlib, sys, time
from ouroboros import storage

real, gate = storage._walk_roots, pathlib.Path(os.environ["FIRST_LOOK_GATE"])

def held(roots, walk, named=()):
    if walk.place == "archives" and walk.until is None:  # the count's own walk of that place, after the look
        gate.touch()
        time.sleep(600)
    return real(roots, walk, named)

storage._walk_roots = held
sys.exit(storage.main(sys.argv[1:]))
"""


def test_stop_and_a_restart_leave_what_the_count_measured_beside_the_saved_count(tmp_path, monkeypatch):
    """The real child and owner: Stop while the count walks a place, before its places are saved."""
    base, data = tmp_path, tmp_path / "data"
    (base / "program").mkdir()
    _write(data / "observability" / "a.bin", 10)
    _write(data / "archive" / "b.bin", 20)
    earlier = measure(data, places=_table(data, REPO_DIR=str(base / "program")), sleep=lambda _s: None)
    save_count(data, earlier)
    gate, env = base / "place-walk-reached", _child_env(data, base, FIRST_LOOK_GATE=str(base / "place-walk-reached"))

    def spawn(data_root, _repo_dir, _purpose, *, args=(), **_kwargs):
        return subprocess.Popen([sys.executable, "-c", _HELD_IN_A_PLACE, "--data-root", str(data_root), *args],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, cwd=str(REPO),
                                **subprocess_new_group_kwargs())

    monkeypatch.setattr("ouroboros.startup_historical_audit.spawn_maintenance_job", spawn)
    counter = StorageCounter()
    try:
        assert counter.start(data, REPO) is True
        deadline = time.monotonic() + 90
        while not gate.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gate.exists(), "the child reached the count's walk of archives"
        running = counter.projection(data)
        assert running["attempt"] is None, "a running count answers for itself"
        assert counter.cancel() is True
    finally:
        counter.cancel()  # a failure above never leaves the held child sleeping
        _join(counter)
    stopped = counter.projection(data)
    assert stopped["counting"] is None and stopped["error"]["stopped"] is True
    assert stopped["count"]["finished_at"] == earlier["finished_at"], "the saved count stands as it was"
    shown = stopped["attempt"]
    assert shown == load_attempt(data, load_saved(data)["latest"]) and shown is not None
    assert shown["started_at"] == running["counting"]["started_at"], "one start, live and kept"
    assert [row["name"] for row in shown["done"]] == ["model_calls", "engine", "task_results"], "what it finished"
    assert {"model_calls", "archives"} <= {row["name"] for row in shown["glance"]}, "and what it looked at first"
    restarted = StorageCounter().projection(data)  # a server restart: no error is held, the file still answers
    assert restarted["error"] is None and restarted["attempt"] == shown
