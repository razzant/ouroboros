"""Panic's saved input (#5015, round 1): its writer, boot's emptying, the hard exit's waits, the data folder.

Every write here is a real one in the test's own data folder; no stop runs and no process is signalled.
"""
from __future__ import annotations

import os
import stat
import threading
from types import SimpleNamespace

import pytest

from ouroboros import installation_stop, server_control, utils
from ouroboros.installation_stop import extinguish_input, panic_input, write_panic_input


def _flag(root):
    return root / "state" / "panic_stop.flag"


def _join_publications():
    for thread in threading.enumerate():
        if thread.name == "panic-input":
            thread.join(10)
            assert not thread.is_alive()


def test_an_older_read_only_flag_never_fails_a_new_input(tmp_path):
    """R5: the new file is owner-writable whatever an older flag's mode, so one read-only flag never makes every
    later Panic unconfirmed."""
    flag = _flag(tmp_path)
    flag.parent.mkdir()
    flag.write_bytes(b"panic")
    flag.chmod(0o444)
    write_panic_input(tmp_path)
    write_panic_input(tmp_path)
    assert flag.read_bytes() == b"panic" and flag.stat().st_mode & stat.S_IWUSR


@pytest.mark.parametrize("holds", [b"panic", b""])
def test_the_confirmation_is_bound_to_what_the_name_holds(tmp_path, monkeypatch, holds):
    """R5: another publisher's file took the name between this write's rename and its check. The confirmation reads
    the file now at the name (Panic's: flushed with its folder) and fails on anything else: a file this write flushed
    and that no longer holds the name confirms nothing."""
    real_sync, replaced, placed = utils.fsync_folder, [], []

    def other_publisher(folder):
        if not replaced:
            replaced.append(folder)
            other = folder / "other-publisher"
            other.write_bytes(holds)
            os.replace(other, folder / "panic_stop.flag")
        real_sync(folder)

    monkeypatch.setattr(utils, "fsync_folder", other_publisher)
    if holds:
        write_panic_input(tmp_path, placed=lambda: placed.append(True))
    else:
        with pytest.raises(OSError):
            write_panic_input(tmp_path, placed=lambda: placed.append(True))
    assert placed == [True] and replaced and _flag(tmp_path).read_bytes() == holds


def test_two_concurrent_publishers_both_confirm(tmp_path, monkeypatch):
    """R5: the bridge and a server door publish at once; whichever file ends at the name, both confirm it."""
    real_sync, barrier, met, errors = utils.fsync_folder, threading.Barrier(2), set(), []

    def meet(folder):
        if threading.get_ident() not in met:
            met.add(threading.get_ident())
            barrier.wait(10)  # both renamed and flushed their own file before either checks the name
        real_sync(folder)

    def publish():
        try:
            write_panic_input(tmp_path)
        except Exception as exc:  # reported below
            errors.append(exc)

    monkeypatch.setattr(utils, "fsync_folder", meet)
    publishers = [threading.Thread(target=publish, name=f"fixture-publisher-{n}") for n in range(2)]
    for publisher in publishers:
        publisher.start()
    for publisher in publishers:
        publisher.join(15)
    assert not errors and not any(publisher.is_alive() for publisher in publishers)
    assert _flag(tmp_path).read_bytes() == b"panic" and panic_input(tmp_path)


def test_the_windows_shape_closes_renames_and_confirms_through_the_name(tmp_path, monkeypatch):
    """R5, Windows simulated: no open file is renamed. The writer closes its file, replaces an older read-only flag
    (Windows replaces none such) and confirms through a writable handle on the name, making a read-only file there
    writable for it."""
    monkeypatch.setattr(installation_stop, "_WINDOWS", True)
    flag = _flag(tmp_path)
    flag.parent.mkdir()
    flag.write_bytes(b"panic")
    flag.chmod(0o444)
    write_panic_input(tmp_path, placed=lambda: flag.chmod(0o444))  # read-only again before the confirmation
    assert flag.read_bytes() == b"panic" and flag.stat().st_mode & stat.S_IWUSR


def _zero_identity(result):
    fields = {name: getattr(result, name) for name in dir(result) if name.startswith("st_")}
    return SimpleNamespace(**{**fields, "st_dev": 0, "st_ino": 0})


@pytest.mark.parametrize("shape", ["hard_link", "zero_identity", "other_identity"])
def test_boot_empties_only_the_singly_linked_file_its_receipt_names(tmp_path, monkeypatch, shape):
    """R6: emptying in place needs a regular, singly linked file with a real identity, the one its receipt names.
    Anything ambiguous keeps reading Panic, as a standing Panic would, until it is removed."""
    write_panic_input(tmp_path)
    flag = _flag(tmp_path)
    if shape == "hard_link":
        os.link(flag, tmp_path / "another-name")  # the same file under a second name: its content is not ours alone
    with monkeypatch.context() as m:
        if shape == "zero_identity":  # a filesystem that gives no device or inode: nothing tells two files apart
            real_lstat, real_fstat = os.lstat, os.fstat
            m.setattr(os, "lstat", lambda path, *a, **kw: _zero_identity(real_lstat(path, *a, **kw)))
            m.setattr(os, "fstat", lambda fd: _zero_identity(real_fstat(fd)))
        received = panic_input(tmp_path)
        if shape == "other_identity":
            received = {**received, "mtime_ns": received["mtime_ns"] + 1}
        extinguish_input(tmp_path, received)
    assert flag.read_bytes() == b"panic"
    if shape == "hard_link":
        assert (tmp_path / "another-name").read_bytes() == b"panic"
    write_panic_input(tmp_path)  # control: the plain case still empties
    extinguish_input(tmp_path, panic_input(tmp_path))
    assert flag.read_bytes() == b""


def test_the_exits_second_write_starts_beside_a_hung_first(tmp_path, monkeypatch):
    """R7: while the early write has not placed the name, the hard exit starts its own write at once beside it, never
    only after the first ends; whichever places the name first ends the wait."""
    real, calls, entered, release = installation_stop.write_panic_input, [], threading.Event(), threading.Event()

    def writer(root, placed=None):
        calls.append(root)
        if len(calls) == 1:
            entered.set()
            assert release.wait(10)  # the early write, stuck before its rename (a hung disk)
        real(root, placed=placed)

    monkeypatch.setattr(installation_stop, "write_panic_input", writer)
    server_control.publish_panic_input(tmp_path)
    try:
        assert entered.wait(5)
        assert server_control._panic_input_saved(tmp_path) is True
        assert len(calls) == 2 and _flag(tmp_path).read_bytes() == b"panic"
    finally:
        release.set()
        _join_publications()


def test_every_spelling_of_one_data_folder_names_one_publication_and_one_hold(tmp_path):
    """R8: a link, a ``..`` or the real path of one data folder key one publication and one held input."""
    real = tmp_path / "real"
    (real / "state").mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    dotted = real / "state" / ".."
    try:
        server_control.publish_panic_input(link)
        assert server_control.panic_input_written(5, dotted) is True  # confirmed through another spelling
    finally:
        _join_publications()
    assert _flag(real).read_bytes() == b"panic" and len(server_control._PANIC_INPUTS) == 1
    installation_stop.hold_input(link, {"inode": 1})
    assert installation_stop.held_input(real) == installation_stop.held_input(dotted) == {"inode": 1}


def test_the_door_publishes_where_the_server_was_started_never_a_later_resolution(tmp_path, monkeypatch):
    """R8: the ingress captures its server's data folder once; a later resolution (another folder) is not where the
    stop the doors confirm is saved."""
    from ouroboros import config

    started, later = tmp_path / "started", tmp_path / "later"
    resolved = [started]
    monkeypatch.setattr(config, "resolve_data_dir", lambda: resolved[0])
    door = server_control.PanicIngress(lambda: None)
    resolved[0] = later
    try:
        assert door.request("/panic") is True
        assert server_control.panic_input_written(5, started) is True
    finally:
        _join_publications()
        for thread in threading.enumerate():
            if thread.name == "panic-ingress":
                thread.join(5)
    assert _flag(started).read_bytes() == b"panic" and not _flag(later).exists()


class _Clock:
    """The exit's clock: what it would wait for, recorded instead of slept."""

    def __init__(self):
        self.now, self.slept = 100.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.now += seconds


class _Flush:
    def __init__(self, landed):
        self.landed, self.waited = landed, []

    def wait(self, timeout=None):
        self.waited.append(timeout)
        return self.landed

    def is_set(self):
        return self.landed


@pytest.mark.parametrize(("asking", "landed", "answered_ago", "waited", "slept"), [
    (1, False, None, [0.3], []),  # an acknowledgement waits on a hung flush: the exit gives it 0.3 s, never longer
    (1, True, None, [0.3], [0.1]),  # its flush landed: 0.1 s for the reply to be written
    (0, True, 0.04, [], [0.06]),  # just answered: the rest of its 0.1 s
    (0, True, 5.0, [], []),  # answered long ago, or nobody asked: no wait at all
])
def test_the_exit_drains_only_a_waiting_acknowledgement(tmp_path, monkeypatch, asking, landed, answered_ago,
                                                        waited, slept):
    """R9: after the placement wait, the exit waits at most 0.3 s for a flush an acknowledgement waits on, then at
    most 0.1 s for its reply; with nobody waiting it exits at once. A hung flush still exits."""
    clock, flush = _Clock(), _Flush(landed)
    publication = server_control._PanicInput()
    publication.done, publication.asking = flush, asking
    publication.answered = 0.0 if answered_ago is None else clock.now - answered_ago
    server_control._PANIC_INPUTS[server_control.panic_root(tmp_path)] = publication
    monkeypatch.setattr(server_control, "time", clock)
    server_control._drain_acknowledgements(tmp_path)
    assert flush.waited == waited and clock.slept == slept
    server_control._PANIC_INPUTS.clear()
    server_control._drain_acknowledgements(tmp_path)  # no publication: nothing to drain
    assert clock.slept == slept
