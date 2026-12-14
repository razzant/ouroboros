"""Bytecode mirrors under ``state/pycache.noindex`` retire when their source directory is gone.

Under ``PYTHONPYCACHEPREFIX`` CPython writes ``<prefix>/<source directory>/<name>.<tag>.pyc`` (the
drive stripped on Windows), so the mirror names its source: the ``bytecode`` step of the
``runtime_retirement`` job removes a mirror whose source is gone everywhere it could be, keeps every
other one, and owes the rest of a run past its unlink budget to the next run. Inside a present
mirror, another CPython's bytecode goes once older than the GC retention.
"""
from __future__ import annotations

import ctypes
import errno
import importlib.util
import os
import pathlib
import re
import stat
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import maintenance_jobs, maintenance_retirement as retirement

_LIVE = sys.implementation.cache_tag
_OTHER = "cpython-39"  # earlier than the supported test interpreters (3.10+)
cpython_only = pytest.mark.skipif(not re.fullmatch(r"cpython-[0-9]+", str(_LIVE or "")),
                                  reason="this interpreter writes no numeric CPython cache tag")


@pytest.fixture
def data(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "state" / "pycache.noindex").mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    return root


def _compiled(data, source_file: pathlib.Path) -> pathlib.Path:
    """Where CPython itself puts SOURCE_FILE's bytecode under this data root's prefix."""
    saved = sys.pycache_prefix
    sys.pycache_prefix = str(data / "state" / "pycache.noindex")
    try:
        cached = pathlib.Path(importlib.util.cache_from_source(str(source_file)))
    finally:
        sys.pycache_prefix = saved
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"\x00" * 64)
    return cached


def _old(path: pathlib.Path) -> pathlib.Path:
    """PATH written and dated a day past the GC retention term."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 16)
    stamp = time.time() - (retirement.get_gc_retention_days() + 1) * 86400
    os.utime(path, (stamp, stamp))
    return path


def _tree(base: pathlib.Path, *modules: str) -> list:
    """Source files under BASE and their mirrors' files, one per module path."""
    files = []
    for module in modules:
        path = base / module
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n", encoding="utf-8")
        files.append(path)
    return files


def test_a_gone_source_loses_its_mirror_whole_and_a_live_one_stays(data, tmp_path):
    live = _tree(tmp_path / "live", "pkg/a.py", "pkg/sub/b.py")
    gone = _tree(tmp_path / "gone", "pkg/a.py", "pkg/sub/b.py")
    live_pyc = [_compiled(data, path) for path in live]
    gone_pyc = [_compiled(data, path) for path in gone]
    import shutil

    shutil.rmtree(tmp_path / "gone")
    report = retirement.prune_stale_bytecode(data)
    assert all(path.exists() for path in live_pyc), "a live source keeps every mirror file"
    assert not any(path.exists() for path in gone_pyc)
    mirror = gone_pyc[0].parents[1]  # the mirror of <tmp>/gone
    assert not mirror.exists() and mirror.parent.is_dir(), "the gone source's mirror went whole, its parent stays"
    assert report["removed"] == 1 and report["errors"] == 0 and "next_due" not in report
    again = retirement.prune_stale_bytecode(data)
    assert (again["removed"], again["unlinked"]) == (0, 0), "a second run removes nothing"
    assert all(path.exists() for path in live_pyc)


def test_a_vanished_subdirectory_under_a_live_tree_goes_alone(data, tmp_path):
    files = _tree(tmp_path / "src", "top.py", "keep/a.py", "drop/b.py", "drop/deeper/c.py")
    compiled = {path.relative_to(tmp_path / "src").as_posix(): _compiled(data, path) for path in files}
    import shutil

    shutil.rmtree(tmp_path / "src" / "drop")
    report = retirement.prune_stale_bytecode(data)
    assert compiled["top.py"].exists() and compiled["keep/a.py"].exists()
    assert not compiled["drop/b.py"].parent.exists(), "only the vanished subtree's mirror went"
    assert report["removed"] == 1


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="POSIX search permission; root reads through it")
def test_an_unreadable_source_keeps_its_mirror(data, tmp_path):
    [source] = _tree(tmp_path / "locked" / "inner", "pkg/a.py")
    pyc = _compiled(data, source)
    other = _old(pyc.with_name(f"a.{_OTHER}.pyc"))  # another CPython's, aged: its mirror is never read
    (tmp_path / "locked").chmod(0o000)  # the source can no longer be asked: unknown, never gone
    try:
        report = retirement.prune_stale_bytecode(data)
    finally:
        (tmp_path / "locked").chmod(0o755)
    assert pyc.exists() and other.exists() and report["removed"] == report["unlinked"] == 0 and report["unknown"] >= 1


def test_the_budget_leaves_the_rest_owed_and_the_next_run_finishes(data, tmp_path):
    gone = _tree(tmp_path / "gone", *(f"pkg{index}/m{n}.py" for index in range(3) for n in range(4)))
    pyc = [_compiled(data, path) for path in gone]
    import shutil

    shutil.rmtree(tmp_path / "gone")
    first = retirement.prune_stale_bytecode(data, budget=5)
    assert first["unlinked"] == 5 and first["next_due"] is not None, "the rest is owed through next_due"
    assert any(path.exists() for path in pyc)
    second = retirement.prune_stale_bytecode(data)
    assert not any(path.exists() for path in pyc) and "next_due" not in second
    assert not (data / "state" / "pycache.noindex" / str(tmp_path / "gone").lstrip(os.sep)).exists()



def test_a_legacy_tree_an_older_body_wrote_again_goes_whole_within_the_budget(data, tmp_path, monkeypatch):
    [source] = _tree(tmp_path / "live", "pkg/a.py")
    live = _compiled(data, source)
    legacy = data / "state" / "pycache" / "Applications" / "Ouroboros.app"
    legacy.mkdir(parents=True)
    for n in range(6):
        (legacy / f"m{n}.cpython-310.pyc").write_bytes(b"\x00")
    monkeypatch.setattr(sys, "pycache_prefix", str(data / "state" / "pycache.noindex"))
    first = retirement.prune_stale_bytecode(data, budget=4)
    assert first["unlinked"] == 4 and first["next_due"] is not None and legacy.exists(), "the budget holds"
    second = retirement.prune_stale_bytecode(data)
    assert not (data / "state" / "pycache").exists() and second["removed"] == 1, "the old pruner never looked there"
    assert live.exists(), "the current prefix keeps every live mirror"
    legacy.mkdir(parents=True)
    (legacy / "own.cpython-310.pyc").write_bytes(b"\x00")
    monkeypatch.setattr(sys, "pycache_prefix", str(data / "state" / "pycache"))  # an older launcher's process
    assert retirement.prune_stale_bytecode(data)["unlinked"] == 0 and (legacy / "own.cpython-310.pyc").exists()

def test_a_worker_writing_into_a_live_mirror_loses_nothing(data, tmp_path):
    [source] = _tree(tmp_path / "live", "pkg/a.py")
    mirror = _compiled(data, source).parent
    written, wrote, stop = [], threading.Event(), threading.Event()

    def worker():
        index = 0
        while not stop.is_set():
            path = mirror / f"w{index}.cpython-310.pyc"
            path.write_bytes(b"\x00")
            written.append(path)
            wrote.set()
            index += 1
            stop.wait(0.001)  # bound fixture growth while the streaming walker runs

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert wrote.wait(5)
        reports = [retirement.prune_stale_bytecode(data) for _ in range(20)]
    finally:
        stop.set()
        thread.join()
    assert written and all(path.exists() for path in written)
    assert all(report["removed"] == report["unlinked"] == report["errors"] == 0 for report in reports)


def test_userbase_and_links_are_never_touched(data, tmp_path):
    userbase = data / "state" / "python-userbase" / "lib" / "site.py"
    userbase.parent.mkdir(parents=True)
    userbase.write_text("real dependency\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.pyc").write_bytes(b"\x00")
    [source] = _tree(tmp_path / "gone", "pkg/a.py")
    pyc = _compiled(data, source)
    os.symlink(outside, pyc.parent / "link", target_is_directory=True)
    import shutil

    shutil.rmtree(tmp_path / "gone")
    report = retirement.prune_stale_bytecode(data)
    assert userbase.read_text(encoding="utf-8") == "real dependency\n"
    assert (outside / "keep.pyc").exists() and (pyc.parent / "link").is_symlink(), "a link is never followed or removed"
    assert not pyc.exists() and report["removed"] == 0 and report["errors"] == 0, "the folder holding the link stays"
    prefix = data / "state" / "pycache.noindex"
    prefix.rename(prefix.with_name("real-pycache"))
    os.symlink(prefix.with_name("real-pycache"), prefix, target_is_directory=True)
    assert retirement.prune_stale_bytecode(data)["unlinked"] == 0, "a linked prefix is not walked"


@cpython_only
def test_another_cpythons_bytecode_in_a_present_mirror_goes_once_aged_and_no_other_name_does(
        data, tmp_path, monkeypatch):
    """#3592: in a mirror whose source is present only a regular ``<name>.cpython-<N>[.opt-1|.opt-2].pyc`` of an earlier
    CPython goes, once older than the GC retention. This interpreter's tags (optimized too), pytest's rewrite cache,
    malformed or other tags, a link, the user base and a young file stay; the young one owes no deadline of its own and
    goes on a natural pass once past its term."""
    [source] = _tree(tmp_path / "live", "pkg/a.py")
    mirror = _compiled(data, source).parent
    old = [_old(mirror / f"a.{_OTHER}{opt}.pyc") for opt in ("", ".opt-1", ".opt-2")]
    kept = [_old(mirror / name) for name in (
        f"a.{_LIVE}.pyc", f"a.{_LIVE}.opt-1.pyc", f"a.{_LIVE}.opt-2.pyc", f"a.{_LIVE}-pytest-8.3.4.pyc",
        f"a.{_OTHER}-pytest-8.3.4.pyc", f"a.{_OTHER}.opt-3.pyc", f"a.{_OTHER}t.pyc", f"a.{_OTHER}.pyc.tmp",
        f".{_OTHER}.pyc", "a.cpython-3x.pyc", "a.cpython-３１０.pyc", "a.cpython-309.pyc",
        "a.cpython-399.pyc", "a.pypy310.pyc", "a.pyc")]
    young = mirror / f"b.{_OTHER}.pyc"
    young.write_bytes(b"\x00")
    target = _old(tmp_path / "outside" / f"t.{_OTHER}.pyc")
    link = mirror / f"linked.{_OTHER}.pyc"
    link.symlink_to(target)
    userbase = _old(data / "state" / "python-userbase" / "lib" / f"site.{_OTHER}.pyc")
    report = retirement.prune_stale_bytecode(data)
    assert (report["unlinked"], report["removed"], report["errors"]) == (len(old), 0, 0), report
    assert "next_due" not in report, "a young file owes no deadline of its own"
    assert not any(path.exists() for path in old)
    assert all(path.exists() for path in kept) and young.exists() and userbase.exists()
    assert link.is_symlink() and target.exists(), "a link is neither followed nor removed"
    assert retirement.prune_stale_bytecode(data)["unlinked"] == 0, "a second run removes nothing"
    older = young.stat().st_mtime - 2 * 86400
    os.utime(young, (older,) * 2)
    assert retirement.prune_stale_bytecode(data, retention_days=1)["unlinked"] == 1 and not young.exists()
    young.write_bytes(b"\x00")  # the ordinary job still uses the shared default
    later = young.stat().st_mtime + retirement.get_gc_retention_days() * 86400 + 1
    monkeypatch.setattr(retirement, "time", SimpleNamespace(time=lambda: later))
    assert retirement.prune_stale_bytecode(data)["unlinked"] == 1 and not young.exists()
    assert all(path.exists() for path in kept) and link.is_symlink()


@cpython_only
def test_old_tags_and_gone_mirrors_share_one_budget_and_the_rest_is_owed(data, tmp_path):
    """#3592: unlinks of another CPython's files, a gone mirror's files and its directories draw on one budget; a run
    that spends it owes the rest through ``next_due`` and the next run finishes."""
    import shutil

    [source] = _tree(tmp_path / "live", "pkg/a.py")
    mirror = _compiled(data, source).parent
    old = [_old(mirror / f"m{n}.{_OTHER}.pyc") for n in range(5)]
    gone = [_compiled(data, path) for path in _tree(tmp_path / "gone", "pkg/a.py", "pkg/b.py")]
    shutil.rmtree(tmp_path / "gone")
    first = retirement.prune_stale_bytecode(data, budget=6)
    assert (first["unlinked"], first["errors"]) == (6, 0) and first["next_due"] is not None
    assert not all(path.exists() for path in gone) and not all(path.exists() for path in old)
    second = retirement.prune_stale_bytecode(data)
    assert second["unlinked"] == 3 and "next_due" not in second and first["removed"] + second["removed"] == 1
    assert not any(path.exists() for path in [*gone, *old]) and (mirror / f"a.{_LIVE}.pyc").exists()


@cpython_only
@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="POSIX write permission; root writes through it")
def test_an_old_tag_that_cannot_be_unlinked_is_counted_and_stays(data, tmp_path):
    [source] = _tree(tmp_path / "live", "pkg/a.py")
    mirror = _compiled(data, source).parent
    stuck = _old(mirror / f"a.{_OTHER}.pyc")
    mirror.chmod(0o555)  # the file may be read, never unlinked
    try:
        report = retirement.prune_stale_bytecode(data)
    finally:
        mirror.chmod(0o755)
    assert (report["errors"], report["unlinked"]) == (1, 0) and "next_due" not in report and stuck.exists()


@pytest.mark.parametrize("tag, unlinked", [(None, 0), ("pypy310", 0), ("cpython-313t", 0), ("cpython", 0),
                                           ("cpython-３１０", 0), ("cpython-39", 0), ("cpython-310", 0), ("cpython-312", 1)])
def test_only_a_numeric_cpython_interpreter_judges_another_tag_old(data, tmp_path, monkeypatch, tag, unlinked):
    """#3592: an interpreter without a numeric CPython cache tag calls no tag old; one with it spares its own."""
    [source] = _tree(tmp_path / "live", "pkg/a.py")
    old = _old(_compiled(data, source).with_name("old.cpython-310.pyc"))
    future = _old(old.with_name("newer.cpython-313.pyc"))
    monkeypatch.setattr(retirement, "sys", SimpleNamespace(platform=sys.platform,
                                                           implementation=SimpleNamespace(cache_tag=tag)))
    report = retirement.prune_stale_bytecode(data)
    assert (report["unlinked"], report["errors"], old.exists()) == (unlinked, 0, not unlinked)
    assert future.exists()


@pytest.mark.parametrize('blocked', ['state', 'current_prefix', 'legacy_prefix'])
def test_bytecode_does_not_scan_a_reparse_prefix_or_its_parent(data, tmp_path, monkeypatch, blocked):
    [source] = _tree(tmp_path / 'live', 'pkg/a.py')
    current = _old(_compiled(data, source).with_name(f'a.{_OTHER}.pyc'))
    state = data / 'state'
    legacy = _old(state / 'pycache' / f'a.{_OTHER}.pyc')
    anchor = {'state': state, 'current_prefix': state / 'pycache.noindex', 'legacy_prefix': legacy.parent}[blocked]
    real_lstat, real_scandir = os.lstat, os.scandir
    asked = []

    def lstat(path, *args, **kw):
        result = real_lstat(path, *args, **kw)
        if os.fspath(path) == os.fspath(anchor):
            asked.append(path)
            return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return result

    def scandir(path):
        assert not pathlib.Path(path).is_relative_to(anchor), f'walk reached reparse boundary: {path}'
        return real_scandir(path)

    monkeypatch.setattr(os, 'lstat', lstat)
    monkeypatch.setattr(os, 'scandir', scandir)
    monkeypatch.setattr(retirement, 'sys', SimpleNamespace(platform=sys.platform,
                        implementation=SimpleNamespace(cache_tag='cpython-399')))
    report = retirement.prune_stale_bytecode(data)
    assert asked, f'reparse boundary was never checked: {anchor}'
    assert report['errors'] == 0
    assert not report.get('incomplete'), 'a known reparse point is intentionally out of scope'
    assert report['unknown'] == (blocked == 'state')
    assert legacy.exists() == (blocked != 'current_prefix')
    assert current.exists() == (blocked != 'legacy_prefix')


def test_windows_mirrors_are_stale_only_when_missing_on_every_drive(data, tmp_path):
    """CPython strips the drive, so ``<prefix>/proj/pkg`` is the mirror of ``X:\\proj\\pkg`` for any X."""
    drives = [tmp_path / "C", tmp_path / "D", tmp_path / "E"]
    for drive in drives:
        drive.mkdir()
    (drives[1] / "proj" / "pkg").mkdir(parents=True)
    mirror = data / "state" / "pycache.noindex" / "proj" / "pkg"
    mirror.mkdir(parents=True)
    (mirror / "a.cpython-310.pyc").write_bytes(b"\x00")
    assert retirement.prune_stale_bytecode(data, sources=drives)["removed"] == 0, "one drive has it: kept"
    import shutil

    shutil.rmtree(drives[1] / "proj")
    (drives[2] / "proj").mkdir()
    if sys.platform != "win32" and getattr(os, "geteuid", lambda: 1)() != 0:
        (drives[2] / "proj").chmod(0o000)  # one drive cannot answer for proj/pkg: unknown keeps it
        try:
            assert retirement.prune_stale_bytecode(data, sources=drives)["removed"] == 0 and mirror.exists()
        finally:
            (drives[2] / "proj").chmod(0o755)
    shutil.rmtree(drives[2] / "proj")
    assert retirement.prune_stale_bytecode(data, sources=drives)["removed"] == 1 and not mirror.exists()
    report = retirement.prune_stale_bytecode(data, sources=[])
    assert report["unknown"] == 0 and not report.get("incomplete"), "an empty prefix needs no source lookup"
    mirror.mkdir(parents=True)
    (mirror / "a.cpython-310.pyc").write_bytes(b"\x00")
    report = retirement.prune_stale_bytecode(data, sources=[])
    assert mirror.exists() and report["removed"] == 0, "no drive answering proves no absence"
    assert report["unknown"] == 1 and report["incomplete"] and "next_due" not in report


def test_windows_drive_list_comes_from_the_system_and_each_root_is_asked_once(monkeypatch):
    asked = []
    monkeypatch.setattr(retirement, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(retirement, "_answers", lambda root: asked.append(root) or root != "Q:\\")
    monkeypatch.setattr(os, "listdrives", lambda: ["C:\\", "Q:\\"], raising=False)
    assert retirement._source_roots() == ["C:\\"] and asked == ["C:\\", "Q:\\"]
    monkeypatch.delattr(os, "listdrives", raising=False)
    asked.clear()
    kernel32 = SimpleNamespace(GetLogicalDrives=lambda: 0b101)  # A: and C: only, never a probe of B:..Z:
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel32), raising=False)
    assert retirement._source_roots() == ["A:\\", "C:\\"] and asked == ["A:\\", "C:\\"]
    monkeypatch.setattr(retirement, "sys", SimpleNamespace(platform="linux"))
    assert retirement._source_roots() == [os.sep]


def test_a_drive_refusing_its_root_is_still_a_place_a_source_can_be(data, tmp_path, monkeypatch):
    """A refused drive root is there (the per-mirror access rule keeps what it may hold); only an absent
    one (no media, a lost share) is dropped, so another drive's absence never retires a live mirror."""
    drives = [tmp_path / "C", tmp_path / "D"]
    for drive in drives:
        drive.mkdir()
    (drives[1] / "project").mkdir()
    mirror = data / "state" / "pycache.noindex" / "project"
    mirror.mkdir()
    (mirror / "m.cpython-310.pyc").write_bytes(b"\x00")
    monkeypatch.setattr(retirement, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(os, "listdrives", lambda: [str(drive) for drive in drives], raising=False)
    real = os.stat

    def refused(path, *args, **kwargs):
        if pathlib.Path(path) == drives[1]:
            raise PermissionError(13, "access to the drive root refused")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", refused)
    assert retirement.prune_stale_bytecode(data)["removed"] == 0 and mirror.exists()
    assert retirement._answers(str(tmp_path / "Q")) is False, "an absent root is no place a source can be"

    # Windows can list an empty drive before stat of its root returns EINVAL (not ENOENT).
    def empty_media(path, *args, **kwargs):
        if pathlib.Path(path).is_relative_to(drives[1]):
            raise OSError(errno.EINVAL, "no media")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", empty_media)
    assert retirement.prune_stale_bytecode(data)["removed"] == 1 and not mirror.exists()


@pytest.mark.parametrize("prefix", [retirement.BYTECODE, retirement.LEGACY_BYTECODE], ids=["current", "legacy"])
def test_a_step_stopped_at_its_budget_is_owed_on_a_clock_that_has_not_ticked(data, tmp_path, monkeypatch, prefix):
    """The step owes its rest at ``time.time()``; Windows' clock ticks every 15.6 ms on Python 3.10, so the next read
    can return the same instant. A partial pass is also not evidence that a previous bytecode fault is gone."""
    retirement.record_startup(data, gaps=True)
    maintenance_jobs.record(data, retirement.JOB, state="failed", errors=["bytecode"])
    mirror = data / "state" / prefix / "gone"
    mirror.mkdir(parents=True)
    for n in range(4):
        (mirror / f"m{n}.pyc").write_bytes(b"\x00")
    monkeypatch.setattr(retirement, "sys", SimpleNamespace(pycache_prefix=None, implementation=sys.implementation))
    monkeypatch.setattr(retirement, "_source_roots", lambda: [str(tmp_path)])
    monkeypatch.setattr(retirement, "BYTECODE_UNLINKS_PER_RUN", 2)
    instant = retirement.time.time()
    monkeypatch.setattr(retirement, "time", SimpleNamespace(time=lambda: instant))
    assert retirement.run(data, lambda: False)["state"] == "failed"
    row = maintenance_jobs.job(data, retirement.JOB) or {}
    assert row["errors"] == ["bytecode"] and len(list(mirror.iterdir())) == 2
    assert row["next_due"] == instant and retirement.due(data, row, {}, False), "the rest is owed at its own instant"
    monkeypatch.setattr(retirement, "BYTECODE_UNLINKS_PER_RUN", 20)
    assert retirement.run(data, lambda: False)["state"] == "done"
    row = maintenance_jobs.job(data, retirement.JOB) or {}
    assert not mirror.exists() and row["errors"] == [] and row["next_due"] is None


@pytest.mark.parametrize("operation", ["lstat", "scandir", "stat", "_link", "no_roots"])
def test_incomplete_bytecode_read_keeps_the_previous_error_without_a_wake(data, tmp_path, monkeypatch, operation):
    state = data / "state"
    prefix, source = state / retirement.BYTECODE, tmp_path / "pkg"
    mirror = prefix / source.name
    mirror.mkdir()
    source.mkdir()
    monkeypatch.setattr(retirement, "_source_roots", lambda: [tmp_path])
    retirement.record_startup(data, gaps=True)
    maintenance_jobs.record(data, retirement.JOB, state="failed", errors=["bytecode"])

    with monkeypatch.context() as denied:
        if operation == "no_roots":
            denied.setattr(retirement, "_source_roots", lambda: [])
        else:
            target = {"lstat": state, "scandir": prefix, "stat": source, "_link": mirror}[operation]
            original = getattr(retirement if operation == "_link" else os, operation)

            def refuse(path, *args, **kwargs):
                if pathlib.Path(getattr(path, "path", path)) == target:
                    raise PermissionError(errno.EACCES, "read refused", str(target))
                return original(path, *args, **kwargs)

            if operation == "_link":
                denied.setattr(retirement, operation, refuse)
            else:
                denied.setattr(retirement, "os", SimpleNamespace(**{**vars(os), operation: refuse}))
        report = retirement.prune_stale_bytecode(data)
        assert report["unknown"] == 1 and report["incomplete"] and "next_due" not in report
        assert retirement.run(data, lambda: False)["state"] == "failed"
    assert mirror.is_dir()
    row = maintenance_jobs.job(data, retirement.JOB)
    assert row["errors"] == ["bytecode"] and row.get("next_due") is None
    assert not retirement.due(data, row, {}, False)

    retirement.artifact_changed(data, immediate=True)  # an existing producer's wake, not a read retry
    assert retirement.due(data, maintenance_jobs.job(data, retirement.JOB), {}, False)
    assert retirement.run(data, lambda: False)["state"] == "done"
    row = maintenance_jobs.job(data, retirement.JOB)
    assert row["errors"] == [] and row["next_due"] is None


def test_the_step_runs_in_the_job_and_a_source_removal_makes_it_due(data, tmp_path, monkeypatch):
    """Each pass that unlinked files logs one ``runtime_retirement`` event, a pass stopped at its budget inside one
    mirror (``unlinked`` without ``removed``) included (#3239); a closed gate's hold with nothing to remove logs none."""
    import json

    from ouroboros import task_custody, worktree_removal

    retirement.record_startup(data, gaps=True)
    pyc = [_compiled(data, path) for path in _tree(tmp_path / "gone", *(f"pkg/m{n}.py" for n in range(4)))][0]
    import shutil

    shutil.rmtree(tmp_path / "gone")
    monkeypatch.setattr(retirement, "BYTECODE_UNLINKS_PER_RUN", 2)

    def row():
        return maintenance_jobs.job(data, retirement.JOB) or {}

    def retirements():
        journal = data / "logs" / "events.jsonl"
        rows = journal.read_text(encoding="utf-8").splitlines() if journal.exists() else []
        return [event for event in map(json.loads, rows) if event.get("type") == "runtime_retirement"]

    assert retirement.run(data, lambda: False)["state"] == "done"
    assert row()["next_due"] is not None and retirement.due(data, row(), {}, False), "the rest is owed: due again"
    [event] = retirements()
    assert event["reports"]["bytecode"]["unlinked"] == 2 and event["reports"]["bytecode"]["removed"] == 0
    assert event["errors"] == []
    monkeypatch.setattr(retirement, "BYTECODE_UNLINKS_PER_RUN", 10_000)
    retirement.run(data, lambda: False)
    assert not pyc.parent.exists() and row()["next_due"] is None
    assert not retirement.due(data, row(), {}, False), "nothing owed: at rest"
    assert len(retirements()) == 2
    worktree_removal.retired({"path": str(tmp_path / "copy")}, data)
    assert retirement.due(data, row(), {}, False), "a retired copy makes the step due at once"
    retirement.run(data, lambda: False)  # owed, held at the gate, nothing left to remove
    assert not retirement.due(data, row(), {}, False)
    assert len(retirements()) == 2
    trash = data / "state" / "custody_trash" / "drive-1"
    trash.mkdir(parents=True)
    assert task_custody.remove_custody_trash(data)["removed"] == 1
    assert retirement.due(data, row(), {}, False), "a removed drive makes the step due at once"
