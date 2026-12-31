"""Finished records are compressed in place: the one floor (``artifact_storage.compression_outcome``) and the
maintenance child's paced ``record_compression`` job over terminal evidence, finished reviewer seat homes and
the rotated logs' segments an earlier server generation's walk recorded closed.

Real APFS proofs run on macOS and skip elsewhere; the job's choices (which files, when, where it resumes)
are proven on every platform through a recording outcome.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import stat
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import artifact_storage, maintenance, maintenance_jobs, record_compression as job

darwin = pytest.mark.skipif(sys.platform != "darwin", reason="real APFS transparent compression")
TEXT = b"The finished record keeps every byte; only its allocation changes.\n"


def _write(path: pathlib.Path, raw: bytes = TEXT * 4096) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


def _identity(path: pathlib.Path):
    raw = path.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


@pytest.fixture
def data(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    return root


@pytest.fixture
def fake_darwin(monkeypatch):
    """The macOS path on any platform, with a writer that must not run unless a test allows it."""
    calls = []

    def write(path, temporary, before):
        calls.append(temporary)
        raise AssertionError("the floor should have kept this file before any rewrite")

    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(artifact_storage, "_write_compressed", write)
    monkeypatch.setattr(artifact_storage, "_clone_lives", lambda path: False)
    return calls


# ---- the floor -------------------------------------------------------------------------------

@darwin
def test_real_apfs_keeps_size_bytes_and_sha_while_allocation_drops(tmp_path):
    path = _write(tmp_path / "record.log", TEXT * 16384)
    os.chmod(path, 0o640)
    before, identity = os.lstat(path), _identity(path)
    assert artifact_storage.compression_outcome(path) == "compressed"
    after = os.lstat(path)
    assert _identity(path) == identity and after.st_size == before.st_size
    assert after.st_flags & stat.UF_COMPRESSED and after.st_blocks < before.st_blocks // 2
    assert (after.st_mtime_ns, stat.S_IMODE(after.st_mode)) == (before.st_mtime_ns, 0o640)
    assert artifact_storage.compression_outcome(path) == "compressed_already", "a second pass rewrites nothing"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["record.log"]


@darwin
def test_real_apfs_keeps_a_file_while_a_full_clone_lives_and_compresses_it_once_the_clone_is_gone(tmp_path):
    source = _write(tmp_path / "source.log")
    assert artifact_storage.clone_file(source, tmp_path / "clone.log")
    assert os.lstat(source).st_nlink == 1, "a clone is invisible to nlink"
    # Before macOS 14 the volume counts no clones: the mark then keeps the file either way, as unknown.
    counted = artifact_storage._extended_attribute(source, 0x1000, "I")
    kept, freed = ("shared", "compressed") if counted else ("share_unknown", "share_unknown")
    assert artifact_storage.compression_outcome(source) == kept
    assert artifact_storage.clone_file(source, tmp_path / "second.log")
    os.unlink(tmp_path / "clone.log")
    assert artifact_storage.compression_outcome(source) == kept, "one full clone left is still one"
    os.unlink(tmp_path / "second.log")  # APFS leaves the may-share mark on the survivor
    assert artifact_storage.compression_outcome(source) == freed, "a mark without a living clone keeps nothing"
    grown = _write(tmp_path / "grown.log")
    assert artifact_storage.clone_file(grown, tmp_path / "earlier.log")
    with open(grown, "ab") as writer:  # a log copied mid-write: the two have diverged
        writer.write(TEXT * 4096)
    assert artifact_storage.compression_outcome(grown) == freed and (tmp_path / "earlier.log").read_bytes() == TEXT * 4096
    assert artifact_storage.compression_outcome(_write(tmp_path / "private.log")) == "compressed"


def test_a_once_cloned_file_is_shared_only_while_the_volume_counts_another_full_clone(monkeypatch):
    """Where the count is not answered (before macOS 14, a volume that returns none) the mark keeps the file, as unknown."""
    answers, asked = {}, []
    monkeypatch.setattr(artifact_storage, "_extended_attribute",
                        lambda path, attribute, layout: asked.append(attribute) or answers.get(attribute))
    flags, clones = 0x200, 0x1000
    assert artifact_storage._clone_lives("file") is None, "no extended flags: the volume does not say"
    answers[flags] = 0x10
    assert artifact_storage._clone_lives("file") is False and clones not in asked, "never cloned: the count is not asked"
    assert artifact_storage._may_share("file") is False
    answers[flags] = 0x41
    assert artifact_storage._clone_lives("file") is True and clones not in asked, "every block shared: a full clone lives"
    answers[flags] = 0x1
    assert artifact_storage._clone_lives("file") is None, "marked and no count answered: unknown, kept"
    answers[clones] = 0
    assert artifact_storage._clone_lives("file") is None, "no such count: unknown, kept"
    answers[clones] = 2
    assert artifact_storage._clone_lives("file") is True
    answers[clones] = 1
    assert artifact_storage._clone_lives("file") is False, "marked once, no full clone left"
    assert artifact_storage._may_share("file") is True, "the mark stays: it proves a clone was made, never that one lives"


def test_each_floor_guard_keeps_its_file_before_any_rewrite(tmp_path, fake_darwin, monkeypatch):
    small = _write(tmp_path / "small.log", b"x" * (artifact_storage.FLOOR_BYTES - 1))
    linked = _write(tmp_path / "linked.log")
    os.link(linked, tmp_path / "second-name.log")
    noise = _write(tmp_path / "noise.bin", os.urandom(4 * artifact_storage.FLOOR_BYTES))
    folder = tmp_path / "folder"
    folder.mkdir()
    assert artifact_storage.compression_outcome(small) == "small"
    assert artifact_storage.compression_outcome(linked) == "linked"
    assert artifact_storage.compression_outcome(noise) == "incompressible"
    assert artifact_storage.compression_outcome(folder) == "not_regular"
    plain = _write(tmp_path / "plain.log")
    monkeypatch.setattr(artifact_storage, "_clone_lives", lambda path: True)
    assert artifact_storage.compression_outcome(plain) == "shared"
    monkeypatch.setattr(artifact_storage, "_clone_lives", lambda path: None)
    assert artifact_storage.compression_outcome(plain) == "share_unknown", "unknown sharing is kept"
    monkeypatch.setattr(artifact_storage, "_clone_lives", lambda path: False)
    monkeypatch.setattr(artifact_storage.shutil, "disk_usage", lambda path: SimpleNamespace(free=1024))
    assert artifact_storage.compression_outcome(plain) == "low_space"
    assert fake_darwin == [], "no guard reached the writer"
    assert {item.name for item in tmp_path.iterdir()} == {
        "small.log", "linked.log", "second-name.log", "noise.bin", "folder", "plain.log"}


def test_ntfs_keeps_a_read_only_file_and_linux_is_unsupported(tmp_path, monkeypatch):
    info = SimpleNamespace(st_mode=stat.S_IFREG | 0o444, st_size=1 << 20, st_nlink=1, st_flags=0,
                           st_file_attributes=stat.FILE_ATTRIBUTE_READONLY)
    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="win32"))
    assert artifact_storage._floor(_write(tmp_path / "evidence.log"), info) == "read_only"
    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="linux"))
    assert artifact_storage.compression_supported() is False
    assert artifact_storage.compression_outcome(tmp_path / "evidence.log") == "unsupported"


def test_the_compression_sibling_carries_its_own_tag_inside_the_atomic_signature(tmp_path, monkeypatch):
    """One helper owns the tag: the sibling the macOS path writes is the job's own to reap, and still the
    atomic signature ``temp_sweep`` reaps where it walks."""
    from ouroboros import temp_sweep

    written = []

    def write(path, temporary, before):
        written.append(temporary)
        raise OSError("killed mid-copy")

    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(artifact_storage, "_write_compressed", write)
    monkeypatch.setattr(artifact_storage, "_clone_lives", lambda path: False)
    assert artifact_storage.compression_outcome(_write(tmp_path / "out.log")) == "failed"
    [sibling] = written
    assert sibling.parent == tmp_path and ".out.log.decmpfs.tmp." in sibling.name
    assert artifact_storage.is_compression_sibling(sibling.name) and temp_sweep.is_atomic_temp(sibling.name)
    assert not artifact_storage.is_compression_sibling(".out.log.tmp.4242.17.0a1b2c3d"), "another writer's"


def test_a_dataless_file_is_kept_by_its_lstat_before_any_read(tmp_path, fake_darwin, monkeypatch):
    """An evicted (File Provider) file would be downloaded by the first read: the one lstat decides, so
    the job neither reads it nor spends its budget on it."""
    from ouroboros import artifacts

    path, real = _write(tmp_path / "evicted.log"), os.lstat

    class Evicted:
        # <sys/stat.h> SF_DATALESS on the Darwin stat this fakes; a Windows stat has no st_flags at all.
        st_flags = property(lambda self: getattr(real(path), "st_flags", 0) | 0x40000000)

        def __getattr__(self, name):
            return getattr(real(path), name)

    monkeypatch.setattr(os, "lstat", lambda target, *a, **k: Evicted() if pathlib.Path(target) == path else real(target, *a, **k))
    monkeypatch.setattr(artifacts, "stream_artifact_file", lambda *a, **k: pytest.fail("a dataless file was read"))
    assert artifact_storage.compression_outcome(path) == "dataless" and "dataless" in artifact_storage.STAT_SKIPS
    assert fake_darwin == [], "nor rewritten"


@darwin
def test_a_writer_during_the_ownership_question_keeps_its_bytes(data, tmp_path):
    """The ownership question reads the store and may wait, so it comes before the last look at the
    original: the test writer appending through its open stream meanwhile is seen there and wins (A-F2)."""
    from ouroboros.task_results import write_task_result
    from ouroboros.test_evidence import EVIDENCE_POINTER, FileOutput

    parent = data / "task_results" / "artifacts" / "done" / "source_handles" / "test-evidence"
    (tmp_path / EVIDENCE_POINTER).write_text(str(parent), encoding="utf-8")
    output, tail = FileOutput(tmp_path, "pytest"), b"written while the owner was asked\n"
    path = output.root / "stdout.bin"
    try:
        output.stdout.write(TEXT * 4096)
        original = path.read_bytes()
        write_task_result(data, "done", "completed")

        def owned():
            output.stdout.write(tail)
            return job._settled(data, ["done"])["done"]

        assert artifact_storage.compression_outcome(path, owned=owned) == "changed"
    finally:
        output.close()
    assert path.read_bytes() == original + tail and not os.lstat(path).st_flags & stat.UF_COMPRESSED
    assert sorted(item.name for item in path.parent.iterdir()) == ["stderr.bin", "stdout.bin"], "no sibling left"


@darwin
def test_an_append_during_compression_keeps_the_writers_bytes(tmp_path, monkeypatch):
    path = _write(tmp_path / "growing.log")
    real = artifact_storage._write_compressed

    def write_then_append(*args):
        result = real(*args)
        with open(path, "ab") as writer:
            writer.write(b"appended while the sibling was written\n")
        return result

    monkeypatch.setattr(artifact_storage, "_write_compressed", write_then_append)
    inode = os.lstat(path).st_ino
    assert artifact_storage.compression_outcome(path) == "changed"
    assert path.read_bytes().endswith(b"appended while the sibling was written\n") and os.lstat(path).st_ino == inode
    assert sorted(item.name for item in tmp_path.iterdir()) == ["growing.log"], "the sibling is gone"


@darwin
def test_a_lost_owner_keeps_the_original(tmp_path):
    path = _write(tmp_path / "evidence.log")
    inode, asked = os.lstat(path).st_ino, []
    assert artifact_storage.compression_outcome(path, owned=lambda: asked.append(1) or False) == "not_owned"
    assert asked == [1] and os.lstat(path).st_ino == inode and not os.lstat(path).st_flags & stat.UF_COMPRESSED
    assert sorted(item.name for item in tmp_path.iterdir()) == ["evidence.log"]


# ---- the job --------------------------------------------------------------------------------

def _evidence(data, task_id, *, status="completed", live_files=True):
    from ouroboros.task_results import write_task_result

    write_task_result(data, task_id, status)
    base = data / "task_results" / "artifacts" / task_id
    files = {"evidence": _write(base / "delegated_runs" / "run-1" / "evidence" / "files" / "out.log"),
             "generation": _write(base / "delegated_runs" / "run-1" / "evidence-abc" / "summary.json"),
             "test": _write(base / "source_handles" / "test-evidence" / "run-1" / "stdout.bin")}
    if live_files:
        files.update(other=_write(base / "report.html"),
                     lock=_write(base / "delegated_runs" / "run-1" / "disposition.lock"),
                     pending=_write(base / "delegated_runs" / "run-1" / ".evidence-x.pending" / "f.log"),
                     git=_write(base / "delegated_runs" / "run-1" / "evidence" / ".git" / "objects" / "pack"),
                     checkpoint=_write(base / "source_handles" / "context_checkpoints" / "c.json"))
    return files


def _seat(data, task_id, operation, *, area=False):
    from ouroboros import review_checking

    home = review_checking.seat_dir(data, task_id, operation)
    (home / "checking.json").parent.mkdir(parents=True, exist_ok=True)
    (home / "checking.json").write_text(json.dumps({"schema": 1, "task_id": task_id, "operation_id": operation}),
                                        encoding="utf-8")
    files = {"evidence": _write(home / "evidence" / "files" / "venv.bin"),
             "test": _write(home / ".test-evidence" / "run" / "out.log")}
    if area:
        files["area"] = _write(home / "area.noindex" / "big.log")
    return home, files


class _Offers(list):
    """What the floor was offered, as (path, owned); ``serials`` holds each path's serial scope too."""

    def __init__(self) -> None:
        super().__init__()
        self.serials = {}


@pytest.fixture
def recorded(monkeypatch):
    """Every path offered to the floor, answered ``compressed`` without touching it."""
    seen = _Offers()

    def outcome(path, owned=None, serial=None):
        seen.append((pathlib.Path(path), owned))
        seen.serials[pathlib.Path(path)] = serial
        return "compressed"

    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: True)
    monkeypatch.setattr(artifact_storage, "compression_outcome", outcome)
    monkeypatch.setattr(job, "_queue_live", lambda root: (lambda task_id: task_id == "seat-live"))
    return seen


def _run(data):
    return maintenance.run_job(data, job.JOB, should_stop=lambda: False)


def test_the_job_offers_only_finished_records_never_a_copy_or_git(data, recorded):
    done = _evidence(data, "done")
    live = _evidence(data, "live", status="running", live_files=False)
    offered_home, offered = _seat(data, "done", "op-1")
    _copy_home, with_copy = _seat(data, "done", "op-2", area=True)
    _live_home, of_live = _seat(data, "seat-live", "op-1")
    assert _run(data)["state"] == "done"
    paths = {path for path, _owned in recorded}
    assert paths == {done["evidence"], done["generation"], done["test"], offered["evidence"], offered["test"]}
    assert not paths & {*live.values(), *with_copy.values(), *of_live.values()}
    owned = {path: check for path, check in recorded}
    assert owned[done["evidence"]] is not None and owned[done["evidence"]]() is True, "the row is asked again"
    assert owned[offered["evidence"]] is None, "a home is held by its seat lock instead"
    row = maintenance_jobs.job(data, job.JOB)
    assert row["waiting"] == {"evidence": [], "seats": sorted(home.name for home in (_copy_home, _live_home))}
    assert _run(data) is None, "a second look at unchanged inputs is at rest"


def test_evidence_files_ask_their_own_task_serial_and_the_other_planes_still_run(data, recorded, monkeypatch):
    import contextlib
    from ouroboros import task_custody

    asked = []
    monkeypatch.setattr(task_custody, "task_custody_lock", lambda root, task_id, **kw: (
        asked.append((pathlib.Path(root).resolve(), task_id, kw)) or contextlib.nullcontext(True)))
    first, second = _evidence(data, "first", live_files=False), _evidence(data, "second", live_files=False)
    _home, seat = _seat(data, "first", "op-1")
    assert _run(data)["state"] == "done"
    for task_id, files in (("first", first), ("second", second)):
        for path in files.values():
            asked.clear()
            with recorded.serials[path]() as held:
                assert held is True
            assert asked == [(data.resolve(), task_id, {"timeout_sec": 0})], "its own task's scope, never another's"
    assert set(seat.values()) <= set(recorded.serials), "the seat plane is still offered its files"


@pytest.mark.parametrize("place", ["task", "a folder in it", "seat"])
def test_the_folder_of_a_test_run_that_still_goes_is_passed_by(data, recorded, monkeypatch, place):
    """Somebody may start a run in the kept copy of an ended task or of a reviewer. It is no process of that task, and
    on macOS what it writes after a replacement would go to a file that has no name any more."""
    import subprocess
    from ouroboros.task_results import write_task_result

    files = _evidence(data, "done", live_files=False)
    home, _ = _seat(data, "done", "op-1")
    folder = {"task": files["test"].parents[1], "a folder in it": files["test"].parents[1] / "again",
              "seat": home / ".test-evidence"}[place]
    plane, key = ("seats", home.name) if place == "seat" else ("evidence", "done")
    ended = subprocess.Popen([sys.executable, "-c", ""])
    ended.wait()
    alive, dead = (json.dumps({"supervisor_pid": pid}).encode() for pid in (os.getpid(), ended.pid))
    streams = {}
    for name, record in (("going", alive), ("going-unreadable", b"{"), ("killed", dead), ("other", b"{}")):
        _write(folder / name / "owner.json", record)
        streams[name] = _write(folder / name / "command-1" / "stdout.bin")
    monkeypatch.setattr(job, "FILES_PER_RUN", 1)  # every pass is resumed often: the wait outlives that

    def offered():
        recorded.clear()
        while _run(data)["state"] == "pending":
            pass
        return {path for path, _owned in recorded}

    first = offered()
    assert not first & {streams["going"], streams["going-unreadable"]}, "what they write would be lost"
    assert {streams["killed"], streams["other"], files["evidence"]} <= first, "the rest is over"
    assert maintenance_jobs.job(data, job.JOB)["waiting"][plane] == [key]
    for name in ("going", "going-unreadable"):
        _write(folder / name / "result.json", b"{}")  # written once its streams are closed
    write_task_result(data, "another", "completed")  # the next pass
    assert {streams["going"], streams["going-unreadable"]} <= offered()
    assert maintenance_jobs.job(data, job.JOB)["waiting"][plane] == []


def test_a_file_that_waits_for_room_is_asked_for_once_a_pass(data, recorded, monkeypatch):
    """A nearly full disk has no room to rewrite the largest files, the ones worth most once it has. Asked again in
    every run of a pass, a few of them would keep it from ever ending, and the logs from being looked at."""
    from ouroboros.task_results import write_task_result

    files, homes, answers = set(), [], artifact_storage.compression_outcome
    for task_id in ("a", "b", "c"):
        files |= set(_evidence(data, task_id, live_files=False).values())
        home, kept = _seat(data, task_id, "op-1")
        files |= set(kept.values())
        homes.append(home.name)
    monkeypatch.setattr(artifact_storage, "compression_outcome", lambda *_args, **_kw: "low_space")
    monkeypatch.setattr(job, "BYTES_PER_RUN", len(files) * artifact_storage.FLOOR_BYTES)

    def whole_pass():
        for _ in range(2 * len(files)):
            if _run(data)["state"] == "done":
                return maintenance_jobs.job(data, job.JOB)["waiting"]
        raise AssertionError("the pass asks for the same files again and again")

    waiting = {"evidence": ["a", "b", "c"], "seats": sorted(homes)}
    assert _run(data)["state"] == "done", "what one block decides costs one block"
    assert maintenance_jobs.job(data, job.JOB)["waiting"] == waiting
    monkeypatch.setattr(job, "FILES_PER_RUN", 1)
    write_task_result(data, "other", "completed")  # the next pass
    assert whole_pass() == waiting
    monkeypatch.setattr(artifact_storage, "compression_outcome", answers)
    write_task_result(data, "another", "completed")
    assert whole_pass() == {"evidence": [], "seats": []} and {path for path, _owned in recorded} == files


def test_new_terminal_writes_make_the_job_due_and_only_their_records_are_read(data, recorded):
    from ouroboros.task_results import write_task_result

    _evidence(data, "first")
    late = _evidence(data, "late", status="running", live_files=False)
    _run(data)
    assert not job.due(data, maintenance_jobs.job(data, job.JOB), {}, False)
    recorded.clear()
    write_task_result(data, "late", "completed")
    assert job.due(data, maintenance_jobs.job(data, job.JOB), {}, False), "a terminal write arrived"
    _run(data)
    assert {path for path, _owned in recorded} == {late["evidence"], late["generation"], late["test"]}
    assert not job.due(data, maintenance_jobs.job(data, job.JOB), {}, False)


@pytest.mark.parametrize("budget, two_files", [("FILES_PER_RUN", 2), ("BYTES_PER_RUN", len(TEXT) * 4096 + 1)])
def test_the_budget_and_a_stop_leave_a_cursor_and_every_file_is_offered_once(data, recorded, monkeypatch, budget, two_files):
    files = [*_evidence(data, "a", live_files=False).values(), *_evidence(data, "b", live_files=False).values()]
    monkeypatch.setattr(job, budget, two_files)
    outcomes = []
    while (outcome := _run(data)) is not None:
        outcomes.append(outcome["state"])
        row = maintenance_jobs.job(data, job.JOB)
        assert (row["cursor"] is None) == (outcome["state"] == "done")
    assert outcomes == ["pending", "pending", "done"]
    assert sorted(path for path, _owned in recorded) == sorted(files), "each file once, none skipped"
    recorded.clear()
    from ouroboros.task_results import write_task_result

    write_task_result(data, "c", "completed")  # a new pass; a stop after the first file keeps its place
    extra = _evidence(data, "c", live_files=False)
    calls = iter([False, True])
    assert maintenance.run_job(data, job.JOB, should_stop=lambda: next(calls, True))["state"] == "pending"
    assert maintenance_jobs.job(data, job.JOB)["owed"]["evidence"] == ["c"]
    monkeypatch.setattr(job, budget, 1 << 30)
    assert _run(data)["state"] == "done"
    assert sorted(path for path, _owned in recorded) == sorted(extra.values())


def test_a_killed_runs_own_sibling_is_reaped_and_another_temporary_is_left(data, recorded):
    files = _evidence(data, "done", live_files=False)
    home, _ = _seat(data, "done", "op-1")
    own = [_write(artifact_storage.compression_sibling(files["evidence"])),
           _write(artifact_storage.compression_sibling(home / "evidence" / "files" / "venv.bin")),
           _write(artifact_storage.compression_sibling(files["evidence"].parents[4] / "workspace.patch"))]
    foreign = _write(files["evidence"].with_name(".result.json.tmp.4242.17.0a1b2c3d"))  # another writer's
    keep = _write(files["evidence"].with_name(".notes.tmp.backup"))  # not the signature: an ordinary record
    outcome = _run(data)
    assert outcome["state"] == "done" and not any(path.exists() for path in own)
    offered = {path for path, _owned in recorded}
    assert not offered & {*own, foreign} and foreign.exists(), "another writer's temporary: neither a record nor ours"
    assert keep in offered and maintenance_jobs.job(data, job.JOB)["last"]["reaped"] == 3


def test_a_copy_that_is_still_being_written_is_no_leftover(data, recorded):
    """A memory export can be saved after its task's answer; its writer holds the task's custody meanwhile."""
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.task_results import write_task_result

    files = _evidence(data, "done", live_files=False)
    unfinished = _write(artifact_storage.compression_sibling(files["evidence"].parents[4] / "memory_export.json"))
    with task_custody_lock(data, "done") as held:
        assert held
        _run(data)
    assert unfinished.exists() and maintenance_jobs.job(data, job.JOB)["last"]["reaped"] == 0
    write_task_result(data, "done", "completed")  # the next pass
    _run(data)
    assert not unfinished.exists() and maintenance_jobs.job(data, job.JOB)["last"]["reaped"] == 1


def test_published_evidence_named_like_a_temporary_is_neither_offered_nor_reaped(data, recorded):
    """The real seat capture names and hashes a retained file whose name looks like an atomic temporary
    (A-F1): it is a record, kept as it is; only the job's own siblings are ever reaped."""
    from ouroboros import review_checking
    from ouroboros.task_results import write_task_result

    home = review_checking.seat_dir(data, "done", "op")
    home.mkdir(parents=True)
    (home / "checking.json").write_text(json.dumps({"schema": 1, "task_id": "done", "operation_id": "op",
                                                    "source": {"kind": "workspace"}}), encoding="utf-8")
    source = _write(home / "area.noindex" / ".review-evidence" / ".recovered.log.tmp.4242.17.0a1b2c3d")
    original = source.read_bytes()
    capture = review_checking.capture_seat_evidence(data, "done", "op")
    assert capture["status"] == "retained", capture
    [named] = capture["named_evidence"]
    retained = home / "evidence" / "files" / named["path"]
    assert retained.read_bytes() == original and not (home / "area.noindex").exists()
    write_task_result(data, "done", "completed")
    assert _run(data)["state"] == "done"
    assert retained.read_bytes() == original and retained not in {path for path, _owned in recorded}
    assert maintenance_jobs.job(data, job.JOB)["last"]["reaped"] == 0


def test_a_held_seat_lock_keeps_the_home_waiting_until_it_is_free(data, recorded):
    from ouroboros.review_checking import _seat_locked
    from ouroboros.task_results import write_task_result

    home, files = _seat(data, "done", "op-1")
    write_task_result(data, "done", "completed")
    with _seat_locked(home) as held:
        assert held
        _run(data)
    assert not recorded and maintenance_jobs.job(data, job.JOB)["waiting"]["seats"] == [home.name]
    write_task_result(data, "other", "completed")  # the next pass: the waiting home is looked at again
    _run(data)
    assert {path for path, _owned in recorded} == {files["evidence"], files["test"]}
    assert maintenance_jobs.job(data, job.JOB)["waiting"]["seats"] == []


@pytest.mark.parametrize("layout", ["thread", "successor"])
def test_a_home_whose_copy_another_home_keeps_is_compressed_in_place_under_that_homes_lock(data, recorded, layout):
    """A thread's copy, and one handed to a successor, keep their receipt in the home of the operation they name.
    The owner's removal leaves that home alone while the copy lives; compressing it changes no path and no byte the
    receipt is read by, so the job does not wait for the copy. It does wait for a worker at the home that keeps the
    copy: that home's lock, never this home's own, serializes every writer of this evidence."""
    from ouroboros import review_checking, review_checking_prune
    from ouroboros.task_results import write_task_result

    write_task_result(data, "done", "completed")
    home, files = _seat(data, "done", "turn")
    pointer, keeper = (({"thread_seat": "plan:critic"}, "thread:plan:critic") if layout == "thread"
                       else ({"held_home": "stopped"}, "stopped"))
    (home / "checking.json").write_text(json.dumps({"schema": 1, "task_id": "done", "operation_id": "turn", **pointer}),
                                        encoding="utf-8")
    keeper = review_checking.seat_dir(data, "done", keeper)  # its copy is present and names the turn
    _write(keeper / "area.noindex" / "big.log")
    (keeper / "checking.json").write_text(json.dumps(
        {"schema": 1, "task_id": "done", "operation_id": "turn", **pointer} if layout == "thread" else
        {"schema": 1, "task_id": "done", "operation_id": "stopped", "holder_operation_id": "turn"}), encoding="utf-8")
    removal = {found.name: verdict for found, verdict, _task in review_checking_prune.finished_seat_homes(
        data, lambda _task_id: False, lambda: False)}
    assert removal == {home.name: "in_use", keeper.name: "in_use"}, "Storage -> Free keeps both"
    with review_checking._seat_locked(keeper) as held:
        assert held
        _run(data)
    assert not recorded and maintenance_jobs.job(data, job.JOB)["waiting"]["seats"] == sorted([home.name, keeper.name])
    write_task_result(data, "other", "completed")  # the next pass
    _run(data)
    assert {path for path, _owned in recorded} == {files["evidence"], files["test"]}
    assert maintenance_jobs.job(data, job.JOB)["waiting"]["seats"] == [keeper.name]


def test_an_unreadable_listing_fails_the_run_and_marks_nothing_covered(data, recorded, monkeypatch):
    _evidence(data, "done", live_files=False)
    real, refused = os.scandir, data / "task_results" / "artifacts"

    def scandir(path="."):
        if pathlib.Path(path) == refused:
            raise PermissionError(13, "listing refused")
        return real(path)

    monkeypatch.setattr(maintenance, "JOBS", {job.JOB: maintenance.JOBS[job.JOB]})
    monkeypatch.setattr(os, "scandir", scandir)
    assert maintenance.run(data)["status"] == "failed"
    row = maintenance_jobs.job(data, job.JOB)
    assert row.get("counter") is None and row.get("state") != "done", "the backlog is still owed"
    assert row["last_error"]["class"] == "PermissionError" and not recorded
    monkeypatch.setattr(os, "scandir", real)
    assert _run(data)["state"] == "done" and len(recorded) == 3


def test_a_folder_that_cannot_be_listed_is_counted_and_the_walk_goes_on(data, recorded, monkeypatch):
    """A-F3: never taken for an empty folder, never a block on the rest; its task's next terminal write
    brings it back."""
    from ouroboros.task_results import write_task_result

    files = _evidence(data, "done", live_files=False)
    real, refused = os.scandir, files["test"].parent

    def scandir(path="."):
        if pathlib.Path(path) == refused:
            raise PermissionError(13, "listing refused")
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    assert _run(data)["state"] == "done"
    assert maintenance_jobs.job(data, job.JOB)["last"]["skipped"] == {"unreadable": 1}
    assert {path for path, _owned in recorded} == {files["evidence"], files["generation"]}, "the rest is walked"
    monkeypatch.setattr(os, "scandir", real)
    recorded.clear()
    write_task_result(data, "done", "completed")
    assert _run(data)["state"] == "done" and files["test"] in {path for path, _owned in recorded}


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="POSIX search permission; root reads everything")
def test_a_task_folder_nobody_can_search_never_parks_the_backlog(data, recorded):
    """The presence probe that cannot look keeps the task a candidate: the walk counts it unreadable and
    the tasks after it are compressed in the same pass (R2-1)."""
    _evidence(data, "a-unreadable", live_files=False)
    later = _evidence(data, "b-readable", live_files=False)
    locked = data / "task_results" / "artifacts" / "a-unreadable"
    locked.chmod(0)
    try:
        outcome = _run(data)
        row = maintenance_jobs.job(data, job.JOB)
    finally:
        locked.chmod(0o755)
    assert outcome["state"] == "done" and "last_error" not in row
    assert {path for path, _owned in recorded} == set(later.values())
    assert row["last"]["skipped"] == {"unreadable": 1}


def test_a_task_written_terminal_again_is_walked_from_its_start(data, recorded, monkeypatch):
    """A-F4: a later pass stopped inside a task keeps its cursor only while the task is not written again."""
    from ouroboros.task_results import write_task_result

    write_task_result(data, "seed", "completed")
    assert _run(data)["state"] == "done"  # the backlog is behind: later passes read the terminal writes
    base = data / "task_results" / "artifacts" / "done" / "source_handles" / "test-evidence" / "run"
    a, z = _write(base / "a.log"), _write(base / "z.log")
    write_task_result(data, "done", "completed")
    monkeypatch.setattr(job, "FILES_PER_RUN", 1)
    assert _run(data)["state"] == "pending" and [path for path, _owned in recorded] == [a]
    added = _write(base / "0-new.log")  # late evidence sorting before the cursor
    write_task_result(data, "done", "completed", result="late evidence published")
    while _run(data) is not None:
        pass
    assert {added, z} <= {path for path, _owned in recorded}


def test_the_cursors_task_written_again_never_drops_the_tasks_still_owed(data, recorded, monkeypatch):
    """A later pass stopped at the first file of B, its cursor still in A: A written terminal again is
    walked again in its place among the writes, and B, owed, is still compressed."""
    from ouroboros.task_results import write_task_result

    write_task_result(data, "seed", "completed")
    assert _run(data)["state"] == "done"
    _evidence(data, "a", live_files=False)
    owed = _evidence(data, "b", live_files=False)
    monkeypatch.setattr(job, "FILES_PER_RUN", 3)
    assert _run(data)["state"] == "pending"
    row = maintenance_jobs.job(data, job.JOB)
    assert row["cursor"]["key"] == "a" and row["owed"]["evidence"] == ["b"]
    write_task_result(data, "a", "completed", result="written again")
    recorded.clear()
    monkeypatch.setattr(job, "FILES_PER_RUN", 100)
    while _run(data) is not None:
        pass
    assert set(owed.values()) <= {path for path, _owned in recorded}


def test_a_seat_home_changed_since_the_pass_stopped_in_it_is_walked_from_its_start(data, recorded, monkeypatch):
    """The seat-plane twin of A-F4: a later pass stopped inside a home keeps its cursor only while the home
    is unchanged since the pass that stopped there."""
    from ouroboros.task_results import write_task_result

    from ouroboros import review_checking

    write_task_result(data, "seed", "completed")
    assert _run(data)["state"] == "done"  # the backlog is behind: later passes read the homes changed since
    home = review_checking.seat_dir(data, "done", "op-1")
    home.mkdir(parents=True)
    (home / "checking.json").write_text(json.dumps({"schema": 1, "task_id": "done", "operation_id": "op-1"}),
                                        encoding="utf-8")
    (home / ".lock").touch()  # a real home's seat lock file exists from its first preparation
    first, _last = _write(home / "evidence" / "files" / "a.bin"), _write(home / "evidence" / "files" / "z.bin")
    write_task_result(data, "done", "completed")
    monkeypatch.setattr(job, "FILES_PER_RUN", 1)
    assert _run(data)["state"] == "pending" and [path for path, _owned in recorded] == [first]
    assert maintenance_jobs.job(data, job.JOB)["cursor"]["key"] == home.name
    added = _write(home / ".test-evidence" / "late" / "out.log")  # a new folder, sorting before the cursor
    monkeypatch.setattr(job, "FILES_PER_RUN", 100)
    while _run(data) is not None:
        pass
    assert added in {path for path, _owned in recorded}


def test_a_task_closing_mid_backlog_below_the_cursor_is_compressed_by_the_next_pass(data, recorded, monkeypatch):
    """O-F4: the backlog records the terminal counter it began at, so what closed meanwhile is read next."""
    _evidence(data, "m", live_files=False)
    _evidence(data, "z", live_files=False)
    monkeypatch.setattr(job, "FILES_PER_RUN", 2)
    assert _run(data)["state"] == "pending" and maintenance_jobs.job(data, job.JOB)["cursor"]["key"] == "m"
    late = _evidence(data, "b", live_files=False)  # turns terminal now; its name sorts before the cursor
    while _run(data) is not None:
        pass
    assert set(late.values()) <= {path for path, _owned in recorded}


def test_a_backlog_whose_cursor_folder_is_gone_resumes_at_the_next_name(data, recorded, monkeypatch):
    import shutil

    _evidence(data, "a", live_files=False)
    _evidence(data, "b", live_files=False)
    later = _evidence(data, "c", live_files=False)
    monkeypatch.setattr(job, "FILES_PER_RUN", 4)
    assert _run(data)["state"] == "pending" and maintenance_jobs.job(data, job.JOB)["cursor"]["key"] == "b"
    shutil.rmtree(data / "task_results" / "artifacts" / "b")
    recorded.clear()
    monkeypatch.setattr(job, "FILES_PER_RUN", 100)
    assert _run(data)["state"] == "done"
    assert {path for path, _owned in recorded} == set(later.values()), "a is not walked again"


def test_evidence_waits_until_its_task_is_proven_over(data, recorded, monkeypatch):
    """O-F1a: a terminal task whose lineage still runs keeps its files untouched and waits; the next pass
    after the process is gone compresses them."""
    from ouroboros import body_candidate
    from ouroboros.task_results import write_task_result

    files = _evidence(data, "done", live_files=False)
    lineage = [4242]  # a test process of the task, still writing its output
    monkeypatch.setattr(body_candidate, "live_lineage_processes", lambda root, task_id: list(lineage))
    assert _run(data)["state"] == "done"
    assert not recorded and maintenance_jobs.job(data, job.JOB)["waiting"]["evidence"] == ["done"]
    lineage.clear()
    write_task_result(data, "other", "completed")  # the next pass asks again
    _run(data)
    assert {path for path, _owned in recorded} == set(files.values())
    assert maintenance_jobs.job(data, job.JOB)["waiting"]["evidence"] == []


def test_totals_are_kept_per_plane_and_shown_under_their_own_place(data, recorded):
    from ouroboros import storage_removers

    _segment(data, "events_20261101T000000.jsonl")
    _walk(data)  # records the segment closed; nothing else to compress yet
    _evidence(data, "done", live_files=False)
    _seat(data, "done", "op-1")
    _walk(data)  # the next server generation: the new evidence, the new seat home and the recorded segment
    totals = maintenance_jobs.job(data, job.JOB)["totals"]
    assert {plane: total["compressed"] for plane, total in totals.items()} == {"evidence": 3, "seats": 2, "logs": 1}
    found = storage_removers.place_removers(data, engine=False)
    shown = {place: next(fact for fact in found[place] if fact["id"] == job.JOB)["compressed"]
             for place in ("task_results", "app_state", "archives")}
    assert shown == {"task_results": 3, "app_state": 2, "archives": 1}, "never one job-wide total under two places"


def test_a_supported_run_clears_another_platforms_unsupported(data, recorded, monkeypatch):
    from ouroboros import storage_removers

    _evidence(data, "done", live_files=False)
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: False)
    monkeypatch.setattr(job, "sys", SimpleNamespace(platform="linux"))  # the data folder came from Linux
    assert _run(data) == {"state": "done", "items": 0}
    assert maintenance_jobs.job(data, job.JOB)["unsupported"] == "linux"
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: True)
    monkeypatch.setattr(job, "sys", sys)
    assert _run(data)["items"] == 3 and "unsupported" not in maintenance_jobs.job(data, job.JOB)
    [fact] = [fact for fact in storage_removers.place_removers(data, engine=False)["task_results"] if fact["id"] == job.JOB]
    assert fact["state"] == "done" and fact["compressed"] == 3


def test_another_platforms_unsupported_clears_without_waiting_for_a_task(data, recorded, monkeypatch):
    """A folder that ran on macOS, then once on Linux, is due on macOS again at once: its Storage line is not
    "not supported" until some task finishes."""
    _evidence(data, "done", live_files=False)
    assert _run(data)["state"] == "done"
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: False)
    monkeypatch.setattr(job, "sys", SimpleNamespace(platform="linux"))
    assert _run(data) == {"state": "done", "items": 0}
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: True)
    monkeypatch.setattr(job, "sys", sys)
    assert job.due(data, maintenance_jobs.job(data, job.JOB), {}, False), "no terminal write is needed"
    assert _run(data)["state"] == "done" and "unsupported" not in maintenance_jobs.job(data, job.JOB)
    assert _run(data) is None, "and then at rest"


def test_the_maintenance_child_keeps_only_its_cpu_nice_and_the_count_child_its_process_tier(monkeypatch):
    """The maintenance child's other jobs (a capture the server waits for, packing, imports) keep the
    standard disk tier and download an evicted input; only the compression job lowers its own thread's."""
    from ouroboros import storage

    niced, taken = [], []
    monkeypatch.setattr(storage, "utility_io", lambda **kw: taken.append(kw) or (lambda: None))
    # Only the child's view of a POSIX host: a global os.name would make pathlib build PosixPaths on Windows.
    posix = SimpleNamespace(name="posix", nice=lambda increment: niced.append(increment) or 0)
    monkeypatch.setattr(maintenance, "os", posix)
    maintenance._lower_priority()
    assert niced == [10] and taken == [], "no disk policy for the whole child"
    monkeypatch.setattr(storage, "sys", SimpleNamespace(platform="darwin"))
    assert storage._lower_io_priority() == "utility" and taken == [{}], "the count child: its process, one helper"


@darwin
def test_a_compression_run_lowers_its_own_threads_disk_tier_and_puts_it_back(data, recorded, monkeypatch):
    """Read back from the kernel: utility tier and dataless files off on the job's thread during its run,
    the thread's own policies after it, the process's untouched throughout."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)

    def policies():  # (thread disk, thread dataless, process disk, process dataless)
        return tuple(libc.getiopolicy_np(kind, scope) for scope in (1, 0) for kind in (0, 3))

    before, during = policies(), []
    floor = artifact_storage.compression_outcome
    monkeypatch.setattr(artifact_storage, "compression_outcome",
                        lambda path, **kw: during.append(policies()) or floor(path, **kw))
    _evidence(data, "done", live_files=False)
    assert _run(data)["items"] == 3
    assert set(during) == {(4, 1, *before[2:])}, "utility tier and no download, this thread alone"
    assert policies() == before, "put back after the run"


def test_a_run_that_throws_still_puts_its_threads_disk_tier_back(data, recorded, monkeypatch):
    from ouroboros import storage

    events = []
    monkeypatch.setattr(storage, "utility_io", lambda **kw: events.append(("lowered", kw)) or (lambda: events.append("restored")))

    def broken(path, **_kw):
        events.append("floor")
        raise RuntimeError("the floor failed")

    monkeypatch.setattr(artifact_storage, "compression_outcome", broken)
    _evidence(data, "done", live_files=False)
    with pytest.raises(RuntimeError):
        _run(data)
    assert events == [("lowered", {"thread": True}), "floor", "restored"]


def test_unsupported_platforms_record_it_once_and_walk_nothing(data, monkeypatch):
    _evidence(data, "done", live_files=False)
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: False)
    monkeypatch.setattr(artifact_storage, "compression_outcome", lambda *a, **k: pytest.fail("walked"))
    assert job.JOB in maintenance.due(data)
    assert _run(data) == {"state": "done", "items": 0}
    assert maintenance_jobs.job(data, job.JOB)["unsupported"] == sys.platform
    assert job.JOB not in maintenance.due(data) and _run(data) is None


def test_an_unsupported_run_drops_another_platforms_log_holds(data, recorded, monkeypatch):
    """Data moved from a host that held log segments to one that compresses nothing: the held segments wait for
    no start there, so the Archives line says the verdict, never the earlier hold."""
    from ouroboros import storage_removers

    _segment(data, "events_20261101T000000.jsonl")
    _walk(data)
    assert _held(data) == [("closed_set_unrecorded", 1)], "the supported host's first walk holds the segment"
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: False)
    assert _run(data) == {"state": "done", "items": 0}
    row = _row(data)
    assert row["unsupported"] == sys.platform and "holds" not in row
    [fact] = [fact for fact in storage_removers.place_removers(data, engine=False)["archives"] if fact["id"] == job.JOB]
    assert fact["state"] == "unsupported" and "holds" not in fact


@darwin
def test_real_compression_of_terminal_evidence_and_a_finished_seat_home(data, monkeypatch):
    monkeypatch.setattr(job, "_queue_live", lambda root: (lambda task_id: False))
    done = _evidence(data, "done")
    home, seat = _seat(data, "done", "op-1")
    linked = _write(seat["evidence"].with_name("linked.bin"))
    os.link(linked, home / "outside-name.bin")
    identities = {path: _identity(path) for path in (*done.values(), *seat.values(), linked)}
    outcome = _run(data)
    assert outcome["state"] == "done" and outcome["items"] == 5
    for path, identity in identities.items():
        assert _identity(path) == identity, path
    compressed = {path for path in identities if os.lstat(path).st_flags & stat.UF_COMPRESSED}
    assert compressed == {done["evidence"], done["generation"], done["test"], seat["evidence"], seat["test"]}
    row = maintenance_jobs.job(data, job.JOB)
    assert {plane: total["compressed"] for plane, total in row["totals"].items()} == {"evidence": 3, "seats": 2, "logs": 0}
    assert all(row["totals"][plane]["saved_bytes"] > 0 for plane in ("evidence", "seats")) and row["last"]["skipped"] == {}
    assert _run(data) is None


def test_a_finished_calls_wire_journal_is_compressed_and_only_that_file(data, recorded):
    """The owner's 28.10 answer 5B: the call wire journal stays whole under the shared finished-record machinery."""
    from ouroboros.task_results import write_task_result

    for task_id, status in (("call-done", "completed"), ("call-live", "running")):
        write_task_result(data, task_id, status)
    done = data / "task_results" / "artifacts" / "call-done"
    journal = _write(done / job.WIRE_JOURNAL)
    deeper = _write(done / "source_handles" / job.WIRE_JOURNAL)  # the name elsewhere in the folder is not the journal
    (done / "nested" / job.WIRE_JOURNAL).mkdir(parents=True)  # nor is a folder of that name
    live = _write(data / "task_results" / "artifacts" / "call-live" / job.WIRE_JOURNAL)
    assert _run(data)["state"] == "done"
    paths = {path for path, _owned in recorded}
    assert journal in paths and not paths & {deeper, live}


# ---- retained task sources: tool results and delegated activity --------------------------------------

def _sources(data, task_id, *, status="completed"):
    from ouroboros.task_results import write_task_result

    write_task_result(data, task_id, status)
    base = data / "task_results" / "artifacts" / task_id / "source_handles"
    return {"result": _write(base / "tool_results" / f"call-{task_id}-{'a' * 64}.txt"),
            "activity": _write(base / "delegated_activity" / f"run-1-5-{'b' * 64}.jsonl")}


def _rest_row(data, **facts):
    """The row a body from before this coverage left: no ``coverage`` fact, its position earned by the old scope."""
    row = {"state": "done", "cursor": None, "owed": {"evidence": [], "seats": []}, "began": None,
           "waiting": {"evidence": [], "seats": []}, "counter": job._counter(data), "since": time.time() + 3600}
    maintenance_jobs.record(data, job.JOB, **{**row, **facts})


def test_finished_task_sources_are_offered_and_their_neighbours_are_not(data, recorded):
    """A task holding nothing but retained sources is a candidate; working material beside them stays out."""
    only = _sources(data, "only-sources")
    live = _sources(data, "live", status="running")
    base = data / "task_results" / "artifacts" / "only-sources" / "source_handles"
    kept = [_write(base / "context_checkpoints" / "c.json"), _write(base / "working" / "working_checkpoint-a1.json"),
            _write(base / "review_inputs" / "request-1" / "input.txt")]
    assert _run(data)["state"] == "done"
    offered = {path for path, _owned in recorded}
    assert offered == set(only.values()) and not offered & {*live.values(), *kept}
    assert maintenance_jobs.job(data, job.JOB)["coverage"] == job.COVERAGE


def test_what_a_finished_works_end_saved_is_offered_at_the_top_and_in_a_later_save(data, recorded):
    """A task holding only one of them is a candidate too; what stands beside them, or deeper, is not asked."""
    from ouroboros.task_results import write_task_result

    saved = []
    for task_id, name in (("patch", "workspace.patch"), ("memory", "memory_export.json"), ("again", "captures/1f/workspace.patch")):
        write_task_result(data, task_id, "completed")
        saved.append(_write(data / "task_results" / "artifacts" / task_id / name))
    write_task_result(data, "live", "running")
    base = data / "task_results" / "artifacts" / "patch"
    others = [_write(base.parent / "live" / "workspace.patch"), *(_write(base / name) for name in (
        "result.zip", "workspace_patch.json", "captures/1f/result.zip", "captures/workspace.patch",
        "captures/1f/files/workspace.patch", "attachments/workspace.patch"))]
    assert _run(data)["state"] == "done"
    offered = {path for path, _owned in recorded}
    assert offered == set(saved) and not offered & set(others)
    small = _write(base.parent / "small" / "workspace.patch", b"small").parent
    assert job._has_evidence(saved[0].parent) and not job._has_evidence(small), "a small one asks for no proof of its task"
    assert not any(job.in_scope(data, path) for path in (*saved, *others[1:])), "a helper's inputs get clones of these"


def test_a_pass_finished_under_the_old_scope_walks_the_old_terminal_backlog_once(data, recorded):
    """No terminal write will ever name these tasks again, and no change this seat home: the coverage fact alone
    makes the job due, and a record the old floor kept is asked once more."""
    from ouroboros.task_results import write_task_result

    old = _sources(data, "old-terminal")
    _home, seat = _seat(data, "done", "op-1")
    write_task_result(data, "done", "completed")
    _rest_row(data)
    row = maintenance_jobs.job(data, job.JOB)
    assert job.due(data, row, {}, False), "the old scope's counter is no proof for the wider one"
    assert _run(data)["state"] == "done"
    assert {path for path, _owned in recorded} == {*old.values(), *seat.values()}
    assert maintenance_jobs.job(data, job.JOB)["counter"] == job._counter(data)
    assert _run(data) is None, "and then at rest"


def test_an_old_backlog_stopped_partway_starts_again_below_its_cursor(data, recorded, monkeypatch):
    """The old pass already walked ``a`` under the old scope: its cursor at ``m`` would pass it by for good."""
    below, at, above = _sources(data, "a"), _sources(data, "m"), _sources(data, "z")
    counter = job._counter(data)
    _rest_row(data, state="pending", counter=None, since=None, began={"counter": counter, "at": time.time()},
              cursor={"plane": "evidence", "key": "m", "path": ["source_handles", "tool_results", "z"]})
    monkeypatch.setattr(job, "FILES_PER_RUN", 2)
    states = []
    while (outcome := _run(data)) is not None:
        states.append(outcome["state"])
    assert states == ["pending", "pending", "done"], "the budget still paces the widened pass"
    offered = [path for path, _owned in recorded]
    assert sorted(offered) == sorted([*below.values(), *at.values(), *above.values()]), "each file once"


def test_widened_backlog_uses_its_own_start_facts_without_an_extra_pass(data, recorded):
    _sources(data, "old-terminal")
    stale_counter = job._counter(data)
    _rest_row(data, state="pending", counter=None, since=None,
              began={"counter": stale_counter, "at": 1.0},
              cursor={"plane": "evidence", "key": "m", "path": []})
    _sources(data, "new-terminal")
    started = time.time()
    assert _run(data)["state"] == "done"
    row = maintenance_jobs.job(data, job.JOB)
    assert row["counter"] == job._counter(data)
    assert row["since"] >= started
    assert _run(data) is None, "the completed wider pass must rest without another stat-only scan"


def test_a_stop_inside_the_new_coverage_resumes_at_its_cursor_and_keeps_the_old_counter_from_counting(
        data, recorded, monkeypatch):
    """A stopped first run leaves no old counter that a later reader could take for a covered pass."""
    files = [*_sources(data, "a").values(), *_sources(data, "b").values()]
    _rest_row(data)
    calls = iter([False, True])
    assert maintenance.run_job(data, job.JOB, should_stop=lambda: next(calls, True))["state"] == "pending"
    row = maintenance_jobs.job(data, job.JOB)
    assert row["counter"] is None and row["coverage"] == job.COVERAGE and row["cursor"]["key"] == "a"
    assert job.due(data, row, {}, False)
    assert _run(data)["state"] == "done"
    assert sorted(path for path, _owned in recorded) == sorted(files), "each file once, none lost at the stop"


def test_a_seat_home_owed_by_the_old_pass_survives_the_restart(data, recorded, monkeypatch):
    """An old later pass stopped among the seat homes: the new coverage walks every home again, this one among them."""
    from ouroboros.task_results import write_task_result

    home, files = _seat(data, "done", "op-1")
    write_task_result(data, "done", "completed")
    _sources(data, "a")
    _sources(data, "b")
    _rest_row(data, state="pending", cursor={"plane": "seats", "key": home.name, "path": []},
              owed={"evidence": [], "seats": [home.name]})
    monkeypatch.setattr(job, "FILES_PER_RUN", 1)
    assert _run(data)["state"] == "pending"
    row = maintenance_jobs.job(data, job.JOB)
    assert (row["since"], row["owed"]["seats"]) == (None, []), "a stop in the evidence plane leaves the homes' backlog owed"
    monkeypatch.setattr(job, "FILES_PER_RUN", 100)
    while _run(data) is not None:
        pass
    assert set(files.values()) <= {path for path, _owned in recorded}


def test_a_failed_listing_leaves_the_old_position_and_the_coverage_still_owed(data, recorded, monkeypatch):
    old = _sources(data, "old-terminal")
    _rest_row(data)
    counter = maintenance_jobs.job(data, job.JOB)["counter"]
    real, refused = os.scandir, data / "task_results" / "artifacts"

    def scandir(path="."):
        if pathlib.Path(path) == refused:
            raise PermissionError(13, "listing refused")
        return real(path)

    monkeypatch.setattr(maintenance, "JOBS", {job.JOB: maintenance.JOBS[job.JOB]})
    monkeypatch.setattr(os, "scandir", scandir)
    assert maintenance.run(data)["status"] == "failed"
    row = maintenance_jobs.job(data, job.JOB)
    assert "coverage" not in row and row["counter"] == counter and row["last_error"]["class"] == "PermissionError"
    assert job.due(data, row, {}, False) and not recorded, "never marked covered by a read that did not happen"
    monkeypatch.setattr(os, "scandir", real)
    assert _run(data)["state"] == "done" and {path for path, _owned in recorded} == set(old.values())


def test_the_old_backlog_is_recorded_as_owed_on_no_platform_that_cannot_compress(data, monkeypatch):
    _sources(data, "old-terminal")
    _rest_row(data, unsupported=sys.platform)
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: False)
    monkeypatch.setattr(artifact_storage, "compression_outcome", lambda *a, **k: pytest.fail("walked"))
    assert not job.due(data, maintenance_jobs.job(data, job.JOB), {}, False)
    assert _run(data) is None and "coverage" not in maintenance_jobs.job(data, job.JOB)


@darwin
def test_real_compression_keeps_what_every_reader_of_a_retained_source_reads(data, monkeypatch):
    """The path, ref, size and sha256 a reader was handed before compression still answer after it, through
    the verifying reader and the address scan delegated activity uses; a clone and a small file stay plain."""
    from ouroboros import artifacts, delegate_activity

    monkeypatch.setattr(job, "_queue_live", lambda root: (lambda task_id: False))
    from ouroboros.task_results import write_task_result

    write_task_result(data, "old-terminal", "completed")
    raw, small = TEXT * 4096, b"short\n"
    refs = {category: artifacts.store_actor_source_bytes(
        data, "old-terminal", category=category, source_id="run-1-5", data=raw, extension="jsonl")
        for category in ("tool_results", "delegated_activity")}
    tiny = artifacts.store_actor_source_bytes(
        data, "old-terminal", category="tool_results", source_id="tiny", data=small, extension="txt")
    base = data / "task_results" / "artifacts" / "old-terminal"
    source = artifacts.store_actor_source_bytes(
        data, "old-terminal", category="tool_results", source_id="cloned", data=raw + b"!", extension="txt")
    assert artifact_storage.clone_file(base / source["path"], data / "peer.txt")
    ctx = SimpleNamespace(drive_root=data)
    addressed = delegate_activity._retained_sources(ctx, "old-terminal", "run")
    _rest_row(data)
    assert _run(data)["state"] == "done"
    for ref in refs.values():
        info = os.lstat(base / ref["path"])
        assert info.st_flags & stat.UF_COMPRESSED and info.st_size == ref["size"] == len(raw)
        assert artifacts.read_actor_source_bytes(data, "old-terminal", ref) == raw
    assert delegate_activity._retained_sources(ctx, "old-terminal", "run") == addressed
    assert artifacts.read_actor_source_bytes(data, "old-terminal", tiny) == small
    assert not os.lstat(base / tiny["path"]).st_flags & stat.UF_COMPRESSED, "under the floor"
    assert not os.lstat(base / source["path"]).st_flags & stat.UF_COMPRESSED, "a shared file is never unshared"
    row = maintenance_jobs.job(data, job.JOB)
    kept = "shared" if artifact_storage._extended_attribute(base / source["path"], 0x1000, "I") else "share_unknown"
    assert row["last"]["skipped"] == {kept: 1} and row["totals"]["evidence"]["compressed"] == 2


# ---- in_scope: the places a pass looks, asked by a copier before it clones (#2945) ------------------------------

def test_in_scope_names_by_place_exactly_what_a_pass_offers_whatever_its_task_state(data, recorded):
    """``delegate_readonly_inputs`` streams what this names: an APFS clone keeps the source ``shared`` while it lives."""
    done = _evidence(data, "done")
    sources = _sources(data, "done-sources")
    _home, seat = _seat(data, "done", "op-1")
    journal = _write(data / "task_results" / "artifacts" / "done" / job.WIRE_JOURNAL, b"{}\n")  # small today; it grows
    assert _run(data)["state"] == "done"
    offered = {path for path, _owned in recorded}
    finished = [*done.values(), *sources.values(), *seat.values(), journal]
    assert {path for path in finished if job.in_scope(data, path)} == offered, "exactly what a pass offers"
    # By place, not state: a live task's records and a home still holding its copy are named before they are offered.
    live = _evidence(data, "live", status="running", live_files=False)
    _copy_home, held = _seat(data, "live", "op-2", area=True)
    assert all(job.in_scope(data, path) for path in (*live.values(), held["evidence"], held["test"]))
    publishing = journal.parent / "source_handles" / "tool_results" / ".call-x.txt.tmp.1.2.abcdef12"
    assert job.in_scope(data, publishing), "a record being published there is one by its place"
    headless = data / "state" / "headless_tasks" / "h" / "data" / "task_results" / "artifacts" / "h"
    for path in (held["area"], data / "task_drives" / "done" / "notes.log", data / "task_results" / "artifacts" / "done",
                 headless / "source_handles" / "tool_results" / "x.txt",  # no pass walks a child drive
                 journal.parent / "source_handles" / "delegated_readonly_inputs" / "inv" / "inputs" / "x.log",
                 data.parent / "elsewhere" / "task_results" / "artifacts" / "x" / job.WIRE_JOURNAL):
        assert not job.in_scope(data, path), path
    if sys.platform != "win32":  # a directory link without Windows' privilege
        alias = data.parent / "alias"
        alias.symlink_to(data, target_is_directory=True)
        assert job.in_scope(data, alias / done["test"].relative_to(data)), "the place is the resolved one"


# ---- the log plane: the rotated logs' closed segments, offered once an earlier generation's walk recorded them ---

_CONFIRMED = {"errors": [], "unresolved": [], "prior_workers_ended": True}  # the report of a recovery whose PID check passed


def _segment(data, name, raw: bytes = TEXT * 4096) -> pathlib.Path:
    return _write(data / "archive" / name, raw)


def _start(data, report=_CONFIRMED) -> str:
    """A server start: its ``startup_recovery`` record with REPORT's verdict. Returns the new generation."""
    from ouroboros import maintenance_retirement

    maintenance_retirement.record_startup(data, gaps=False, report=report)
    return job._generation(job._startup(data))


def _walk(data, report=_CONFIRMED) -> str:
    """One server generation: its start, then the job's whole run under it."""
    generation = _start(data, report)
    assert _run(data)["state"] == "done"
    return generation


def _row(data):
    return maintenance_jobs.job(data, job.JOB) or {}


def _held(data):
    return [(hold["class"], hold["count"]) for hold in _row(data).get("holds") or ()]


def test_the_log_plane_offers_only_what_an_earlier_generations_walk_recorded_closed(data, recorded):
    """A reader may hold this generation's once-live file by inode, so a walk offers only the segments a walk
    under an earlier generation listed closed, and ends by recording what it lists for the generations after it.
    The live log, a subfolder of ``archive/`` and a name the rotator never writes are never listed."""
    closed = [_segment(data, name) for name in (
        "events_20261101T000000.jsonl", "events_20261101T000000_1.jsonl", "tools_20261101T120000.jsonl",
        "task_reflections_20261102T000000.jsonl")]
    never = [_write(data / "logs" / "events.jsonl"), _segment(data, "usage_ledger/segment_ep1.jsonl"),
             _segment(data, "rescue/events_20261101T000000.jsonl"), _segment(data, "consciousness_observations.jsonl"),
             _segment(data, "events_20261101T000000.jsonl.xz"), _segment(data, "events_notes.jsonl")]
    first = _walk(data)
    assert not recorded and _held(data) == [("closed_set_unrecorded", len(closed))], "no earlier walk recorded them"
    assert _row(data)["witness"] == {"generation": first, "chains": {
        "events": ["events_20261101T000000_1.jsonl", 2], "tools": ["tools_20261101T120000.jsonl", 1],
        "task_reflections": ["task_reflections_20261102T000000.jsonl", 1]}}, "a walk that ends records what it listed"
    during = [_segment(data, "events_20261112T000000.jsonl"), _segment(data, "supervisor_20261112T000000.jsonl")]
    assert _run(data) is None, "at rest for the rest of the generation"
    second = _walk(data)
    assert {path for path, _owned in recorded} == set(closed), "what the first walk listed; the rest waits a start more"
    assert all(owned is None for _path, owned in recorded), "a closed segment has no owner to ask"
    row = _row(data)
    assert row["totals"]["logs"]["compressed"] == len(closed) and "holds" not in row
    assert row["waiting"] == {"evidence": [], "seats": []}, "a log segment waits for no task"
    assert row["witness"]["generation"] == second and row["witness"]["chains"]["events"] == [during[0].name, 3]
    recorded.clear()
    _walk(data)
    offered = {path for path, _owned in recorded}
    assert offered == {*closed, *during} and not offered & set(never)


def test_no_witness_or_the_serving_generations_own_offers_nothing_and_holds(data, recorded):
    """Only an earlier generation's record proves a segment was closed before the serving one began: without a
    start there is no walk, a first walk has nothing to stand on, and a witness recorded under the serving
    generation itself is no proof. The next start offers what the walk recorded."""
    closed = [_segment(data, "events_20261101T000000.jsonl"), _segment(data, "tools_20261101T000000.jsonl")]
    assert _run(data)["state"] == "done" and not recorded and "witness" not in _row(data), "no server start: no walk"
    serving = _walk(data)
    assert not recorded and _held(data) == [("closed_set_unrecorded", 2)]
    assert _row(data)["witness"]["generation"] == serving
    maintenance_jobs.record(data, job.JOB, generation="another")  # the walk is owed again under the same generation
    assert _run(data)["state"] == "done" and not recorded, "the serving generation's own witness is no earlier one's"
    assert _held(data) == [("closed_set_unrecorded", 2)] and _row(data)["generation"] == serving
    _walk(data)
    assert {path for path, _owned in recorded} == set(closed) and "holds" not in _row(data)


def test_an_unreadable_archive_ends_the_log_walk_and_keeps_the_other_planes(data, recorded, monkeypatch):
    """A folder the walk cannot list is counted, never taken for empty, and never the reason the evidence and seat
    planes lose what the same run did: their positions are recorded and the plane rests until the next start."""
    _evidence(data, "done", live_files=False)
    _segment(data, "events_20261101T000000.jsonl")
    _start(data)
    real, refused = os.scandir, data / "archive"

    def scandir(path="."):
        if pathlib.Path(path) == refused:
            raise PermissionError(13, "listing refused")
        return real(path)

    with monkeypatch.context() as unreadable:
        unreadable.setattr(os, "scandir", scandir)
        assert _run(data)["state"] == "done"
    row = _row(data)
    assert row["totals"]["evidence"]["compressed"] == 3 and row["last"]["skipped"].get("unreadable") == 1
    assert "witness" not in row and _run(data) is None, "no record, and no new look under this generation"
    _walk(data)
    assert "witness" in _row(data), "the next start lists the folder again"


def test_a_start_during_the_walk_names_its_record_after_that_start(data, recorded, monkeypatch):
    """A server start while the walk runs may have a reader that holds, by inode, a segment the walk then lists
    closed (live when that start's reader began, rotated after): the record names the generation current at its
    write, so that start's generation offers none of it, and the next start's walk does."""
    _start(data)
    seats, started = job._Run.seats, {}

    def a_start_before_the_logs(run):
        owed = seats(run)
        started["generation"] = _start(data)
        started["segment"] = _segment(data, "events_20261112T000000.jsonl")  # that start's live log, rotated
        return owed

    with monkeypatch.context() as race:
        race.setattr(job._Run, "seats", a_start_before_the_logs)
        assert _run(data)["state"] == "done"
    row = _row(data)
    assert row["witness"]["generation"] == row["generation"] == started["generation"]
    assert _run(data) is None and not recorded, "the start the walk ended under offers nothing it listed"
    _walk(data)
    assert [path for path, _owned in recorded] == [started["segment"]], "the next start's walk offers it"


def test_a_name_no_newer_than_the_witness_that_appears_later_holds_its_chain(data, recorded):
    """The right to a segment is the names a walk recorded, not a time: one sorting at or before the witness that
    appears afterwards (the clock stepped back) may be the serving generation's, so its whole chain waits, as a
    typed hold beside Archives alone and with no released count."""
    from ouroboros import storage_removers

    events = [_segment(data, "events_20261101T000000.jsonl"), _segment(data, "events_20261103T000000.jsonl")]
    tools = _segment(data, "tools_20261101T000000.jsonl")
    _walk(data)
    late = _segment(data, "events_20261102T000000.jsonl")
    _walk(data)
    assert {path for path, _owned in recorded} == {tools}, "a chain whose count stands is offered"
    row = _row(data)
    assert _held(data) == [("closed_set_changed", 3)]
    assert row["holds"][0]["example"] == events[0].name and row["holds"][0]["since"]
    found = storage_removers.place_removers(data, engine=False)
    facts = {place: next(fact for fact in found[place] if fact["id"] == job.JOB)
             for place in ("task_results", "app_state", "archives")}
    assert facts["archives"]["holds"] == row["holds"] and facts["archives"]["held"] == 3
    assert facts["archives"]["compressed"] == 1 and "released" not in facts["archives"], "no count kept: none said"
    assert not any("holds" in facts[place] for place in ("task_results", "app_state")), "the log plane's hold"
    assert _run(data) is None, "a held chain is no reason to run again under this generation"
    recorded.clear()
    _walk(data)
    assert {path for path, _owned in recorded} == {*events, late, tools}, "the walk that held it recorded it anew"
    assert "holds" not in _row(data), "nothing held: the field is gone"


@pytest.mark.parametrize("report", [{"errors": ["prior_worker_ownership_unconfirmed"]},
                                    {"errors": ["startup_ownership_unconfirmed: OSError"]}, None,
                                    {"errors": ["store_not_published"]}, {"errors": [], "unresolved": []}])
def test_unconfirmed_prior_workers_hold_the_plane_until_a_start_confirms_them(data, recorded, report):
    """A worker of the last generation that may still run can hold a log by inode: under a start that could
    not confirm they ended (or has no report) the plane compresses nothing and says so; a confirmed start offers."""
    closed = [_segment(data, "events_20261101T000000.jsonl"), _segment(data, "tools_20261101T000000.jsonl")]
    _walk(data)
    _walk(data, report)
    assert not recorded and _held(data) == [("prior_workers_unconfirmed", 2)]
    assert _run(data) is None, "the hold is a fact of this generation, not a reason to look again"
    _walk(data)
    assert {path for path, _owned in recorded} == set(closed) and "holds" not in _row(data)


def test_the_log_plane_is_due_once_a_server_generation_and_nothing_else_wakes_it(data, recorded):
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import append_jsonl

    def due():
        return job.due(data, _row(data), {}, False)

    first = _segment(data, "events_20261101T000000.jsonl")
    _walk(data)
    _walk(data)
    assert [path for path, _owned in recorded] == [first]
    assert not due(), "the same generation after a walk that ended"
    rotated = _segment(data, "events_20261112T000000.jsonl")  # a rotation under this generation
    append_jsonl(data / "logs" / "events.jsonl", {"type": "unrelated"})
    maintenance_jobs.record(data, "temp_sweep", state="done")  # another job's write moves the store
    assert not due(), "neither a rotation nor an unrelated write wakes the job"
    recorded.clear()
    write_task_result(data, "other", "completed")  # the evidence plane's own wake
    assert _run(data)["state"] == "done" and not recorded, "a run for another plane does not walk the logs again"
    _start(data)
    assert due(), "a new server generation"
    assert _run(data)["state"] == "done" and {path for path, _owned in recorded} == {first}
    assert not due()
    recorded.clear()
    _walk(data)
    assert {path for path, _owned in recorded} == {first, rotated}, "closed after a record: one start more"


def test_the_log_plane_keeps_the_jobs_budget_and_cursor_and_reaps_its_own_sibling(data, recorded, monkeypatch):
    closed = [_segment(data, name) for name in (
        "events_20261101T000000.jsonl", "events_20261101T000001.jsonl", "tools_20261101T000000.jsonl")]
    earlier = _walk(data)
    own = _write(artifact_storage.compression_sibling(closed[0]))  # a killed run's leftover: temp_sweep never walks here
    foreign = _segment(data, ".events_20261101T000000.jsonl.tmp.4242.17.0a1b2c3d")  # another writer's temporary
    serving = _start(data)
    monkeypatch.setattr(job, "FILES_PER_RUN", 1)
    states = []
    while (outcome := _run(data)) is not None:
        states.append(outcome["state"])
        row = _row(data)
        assert (row["cursor"] or {"plane": "logs"})["plane"] == "logs" and (row["cursor"] is None) == (outcome["state"] == "done")
        ended = serving if outcome["state"] == "done" else earlier
        assert (row["generation"], row["witness"]["generation"]) == (ended, ended), "both move when the walk ends"
    assert states == ["pending", "pending", "done"]
    assert [path for path, _owned in recorded] == sorted(closed), "each segment once, in name order"
    assert not own.exists() and foreign.exists(), "only this job's own interrupted sibling is reaped"


def test_a_file_kept_without_a_read_costs_no_read_budget_and_is_still_counted(data, monkeypatch):
    """A segment a living copy shares is decided by the volume's answer alone: the files behind it are read in the same run."""
    closed = [_segment(data, f"events_20261101T00000{index}.jsonl") for index in range(4)]
    monkeypatch.setattr(artifact_storage, "compression_supported", lambda: True)
    monkeypatch.setattr(artifact_storage, "compression_outcome", lambda path, owned=None, serial=None: (
        "compressed" if pathlib.Path(path) == closed[-1] else "shared"))
    monkeypatch.setattr(job, "_queue_live", lambda root: (lambda task_id: False))
    _walk(data)
    _start(data)
    monkeypatch.setattr(job, "FILES_PER_RUN", 1)
    assert _run(data)["state"] == "done", "three shared segments took none of the one read"
    row = _row(data)
    assert row["last"]["skipped"] == {"shared": 3} and row["totals"]["logs"]["compressed"] == 1
    monkeypatch.setattr(artifact_storage, "compression_outcome", lambda path, owned=None, serial=None: "failed")
    _start(data)
    assert _run(data)["state"] == "pending", "a file that was read takes the run's budget"


@darwin
def test_real_compression_of_a_closed_segment_keeps_what_the_chain_readers_read(data):
    """A closed segment compressed in place is a new inode under the same name, bytes, size and mtime: the chain's
    length and offsets, a snapshot captured before the compression and a fresh one all read the same bytes; the
    segment closed after the record, the live log and a subfolder's file keep their inode. A hold counts only
    what is still uncompressed."""
    from ouroboros.jsonl_tail import JsonlChainSnapshot
    from ouroboros.utils import jsonl_archive_segments

    def rows(tag):
        return b"".join(json.dumps({"type": tag, "n": index, "text": "record " * 40}).encode("utf-8") + b"\n"
                        for index in range(400))

    live = _write(data / "logs" / "events.jsonl", rows("live"))
    closed = [_segment(data, "events_20261101T000000.jsonl", rows("first")),
              _segment(data, "events_20261102T000000.jsonl", rows("second"))]
    nested = _segment(data, "usage_ledger/segment_ep1.jsonl")
    _walk(data)
    assert _held(data) == [("closed_set_unrecorded", 2)] and not any(
        os.lstat(path).st_flags & stat.UF_COMPRESSED for path in closed), "recorded, not yet offered"
    during = _segment(data, "events_20261112T000000.jsonl", rows("third"))
    seen = {path: (os.lstat(path).st_ino, os.lstat(path).st_mtime_ns, _identity(path))
            for path in (*closed, during, live, nested)}
    before = JsonlChainSnapshot(live)
    whole, ends, names = before._read(0, before.upper), list(before.ends), jsonl_archive_segments(live)
    assert names == [*closed, during] and before.upper == sum(len(path.read_bytes()) for path in (*closed, during, live))

    _start(data)
    assert _run(data) == {"state": "done", "items": 2}
    for path, (inode, mtime, identity) in seen.items():
        now = os.lstat(path)
        assert (_identity(path), now.st_mtime_ns) == (identity, mtime), path
        assert bool(now.st_flags & stat.UF_COMPRESSED) == (path in closed), path
        assert (now.st_ino != inode) == (path in closed), "only what was compressed is another inode"
    row = _row(data)
    assert row["totals"]["logs"]["compressed"] == 2 and row["totals"]["logs"]["saved_bytes"] > 0 and "holds" not in row

    after = JsonlChainSnapshot(live)
    assert (after.upper, list(after.ends), jsonl_archive_segments(live)) == (before.upper, ends, names)
    assert after._read(0, after.upper) == whole == before._read(0, before.upper), "the earlier snapshot still reads"
    inside, across = 1000, ends[0] - 500  # an address inside the first segment, one crossing into the second
    for start, length in ((inside, 5000), (across, 2000)):
        assert after._read(start, start + length) == whole[start:start + length] == before._read(start, start + length)
    assert _run(data) is None
    _walk(data, None)  # a start that cannot confirm the last workers: all three are in the record, one is still plain
    assert _held(data) == [("prior_workers_unconfirmed", 1)]
