"""Panic's saved input (#5015, rounds 1 to 4): its writer, boot's emptying, the hard exit's waits, the data folder.

Every write here is a real one in the test's own data folder; no stop runs and no process is signalled.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import stat
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import installation_stop, server_control, utils
from ouroboros.installation_stop import extinguish_input, panic_input, write_panic_input


def _flag(root):
    return root / "state" / "panic_stop.flag"


# Windows renames nothing onto a file a handle holds open: during its folder flush the confirmation holds the name.
_POSIX_RACE = pytest.mark.skipif(os.name == "nt", reason="Windows refuses a rename onto a name a handle holds open")
# A saved input's confirmation returns once it is flushed; on a loaded machine that flush can take seconds (r5b).
_FLUSHED_SEC = 30


def _join_publications():
    for thread in threading.enumerate():
        if thread.name == "panic-input":
            thread.join(10)
            assert not thread.is_alive()


@pytest.mark.skipif(os.name == "nt", reason="Windows replaces no read-only file: there the input is unconfirmed (F8)")
def test_an_older_read_only_flag_never_fails_a_new_input(tmp_path):
    """R5, POSIX: a rename replaces a file of any mode and the new one is owner-writable, so one read-only flag never
    makes every later Panic unconfirmed."""
    flag = _flag(tmp_path)
    flag.parent.mkdir()
    flag.write_bytes(b"panic")
    flag.chmod(0o444)
    write_panic_input(tmp_path)
    write_panic_input(tmp_path)
    assert flag.read_bytes() == b"panic" and flag.stat().st_mode & stat.S_IWUSR


@pytest.mark.parametrize("when", ["placed", pytest.param("flush", marks=_POSIX_RACE)])
@pytest.mark.parametrize("holds", [b"panic", b""])
def test_the_confirmation_is_bound_to_what_the_name_holds(tmp_path, monkeypatch, holds, when):
    """R5: another publisher's file took the name between this write's rename and its check: as soon as the rename
    placed this write's file, or during its folder flush (POSIX). The confirmation reads the file now at the name
    (Panic's: flushed with its folder) and fails on anything else: a file this write flushed and that no longer holds
    the name confirms nothing."""
    real_sync, replaced, placed = utils.fsync_folder, [], []

    def other_publisher(folder):
        if not replaced:
            replaced.append(folder)
            other = folder / "other-publisher"
            other.write_bytes(holds)
            os.replace(other, folder / "panic_stop.flag")

    def flushing(folder):
        if when == "flush":
            other_publisher(folder)
        real_sync(folder)

    def placing():
        placed.append(True)
        if when == "placed":
            other_publisher(_flag(tmp_path).parent)

    monkeypatch.setattr(utils, "fsync_folder", flushing)
    if holds:
        write_panic_input(tmp_path, placed=placing)
    else:
        with pytest.raises(OSError):
            write_panic_input(tmp_path, placed=placing)
    assert placed == [True] and replaced and _flag(tmp_path).read_bytes() == holds


@_POSIX_RACE  # the first publisher's confirmation holds the name while the barrier waits for the second's rename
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
    """R5, Windows simulated: no open file is renamed. The writer closes its file, replaces an older flag and confirms
    through a writable handle on the name."""
    _windows_shape(monkeypatch)
    flag, real_open, real_close, real_replace = _flag(tmp_path), os.open, os.close, os.replace
    opened, open_at_rename, confirming = {}, [], []

    def tracked_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened[fd] = os.path.basename(os.fspath(path))
        if opened[fd] == flag.name:
            confirming.append(flags & (os.O_RDONLY | os.O_WRONLY | os.O_RDWR))
        return fd

    def tracked_close(fd):
        opened.pop(fd, None)
        real_close(fd)

    def tracked_replace(src, dst, **kwargs):
        open_at_rename.append([held for held in opened.values() if held.startswith(f".{flag.name}")])
        real_replace(src, dst, **kwargs)

    flag.parent.mkdir()
    flag.write_bytes(b"older")
    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(os, "close", tracked_close)
    monkeypatch.setattr(os, "replace", tracked_replace)
    write_panic_input(tmp_path)
    assert open_at_rename == [[]] and confirming == [os.O_RDWR] and flag.read_bytes() == b"panic"


def _stat_with(result, **changed):
    """A stat result's own fields, some of them as another filesystem or system would report them."""
    fields = {name: getattr(result, name) for name in dir(result) if name.startswith("st_")}
    return SimpleNamespace(**{**fields, **changed})


def _zero_identity(result):
    return _stat_with(result, st_dev=0, st_ino=0)


def _windows_shape(monkeypatch):
    monkeypatch.setattr(installation_stop, "_WINDOWS", True)
    monkeypatch.setattr(installation_stop, "_NOFOLLOW", 0)  # Windows has no O_NOFOLLOW


@_POSIX_RACE  # its rename lands during the folder flush, while the confirmation holds the name
@pytest.mark.parametrize("windows", [False, True])
def test_a_name_replaced_after_the_held_flush_is_never_confirmed(tmp_path, monkeypatch, windows):
    """W1 (Astra's race): the confirmation flushed the file it read, then an empty file took the name before the
    check. Success is only for the flushed file still at the name: the moved name is read again, holds no input, and
    the write is unconfirmed. POSIX: another publisher's Panic first took the name from this write's own file."""
    real_sync, swaps = utils.fsync_folder, [b"panic", b""] if not windows else [b""]
    if windows:
        _windows_shape(monkeypatch)

    def replace_after_flush(folder):
        real_sync(folder)
        if swaps:
            other = folder / f"other-{len(swaps)}"
            other.write_bytes(swaps.pop(0))
            os.replace(other, folder / "panic_stop.flag")

    monkeypatch.setattr(utils, "fsync_folder", replace_after_flush)
    placed = []
    with pytest.raises(OSError):
        write_panic_input(tmp_path, placed=lambda: placed.append(True))
    assert placed == [True] and not swaps and _flag(tmp_path).read_bytes() == b""


@pytest.mark.parametrize("windows", [False, True])
def test_a_filesystem_without_identities_leaves_the_input_unconfirmed(tmp_path, monkeypatch, windows):
    """W1: a zero device and inode (some FUSE, SMB, Windows volumes) bind no name to the file flushed; the input is
    placed, its durability unconfirmed."""
    if windows:
        _windows_shape(monkeypatch)
    real_lstat, real_fstat = os.lstat, os.fstat
    with monkeypatch.context() as m:
        m.setattr(os, "lstat", lambda path, *a, **kw: _zero_identity(real_lstat(path, *a, **kw)))
        m.setattr(os, "fstat", lambda fd: _zero_identity(real_fstat(fd)))
        with pytest.raises(OSError):
            write_panic_input(tmp_path)
    assert _flag(tmp_path).read_bytes() == b"panic"


def test_the_windows_shape_never_changes_or_confirms_through_a_link(tmp_path, monkeypatch):
    """W1, Windows simulated (no O_NOFOLLOW): an older flag that is a link to a read-only file is replaced, never
    made writable; a link that takes the name after the rename is refused, its target untouched."""
    _windows_shape(monkeypatch)
    target, flag = tmp_path / "elsewhere", _flag(tmp_path)
    target.write_bytes(b"panic")
    target.chmod(0o444)
    flag.parent.mkdir()
    try:
        flag.symlink_to(target)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    write_panic_input(tmp_path)  # the rename replaces the link itself
    assert not flag.is_symlink() and flag.read_bytes() == b"panic"
    assert not target.stat().st_mode & stat.S_IWUSR

    def link_after_rename():
        flag.unlink()
        flag.symlink_to(target)

    with pytest.raises(OSError):
        write_panic_input(tmp_path, placed=link_after_rename)
    assert flag.is_symlink() and not target.stat().st_mode & stat.S_IWUSR


def test_a_transient_windows_sharing_violation_is_retried_until_saved(tmp_path, monkeypatch):
    """W1, Windows simulated: a scanner or the exit's second writer holds the file for a moment. The confirmation
    retries with backoff inside its bound, as ``replace_atomic`` does, instead of one immediate retry."""
    _windows_shape(monkeypatch)
    real_open, refused, flag = os.open, [], _flag(tmp_path)

    def sharing_violation(path, flags, *args, **kwargs):
        if os.fspath(path) == os.fspath(flag) and flags & os.O_RDWR and len(refused) < 3:
            refused.append(flags)
            raise PermissionError(errno.EACCES, "sharing violation (simulated)", os.fspath(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", sharing_violation)
    write_panic_input(tmp_path)
    assert len(refused) == 3 and flag.read_bytes() == b"panic"


@pytest.mark.parametrize("windows", [False, True])
def test_a_write_that_makes_no_progress_fails_instead_of_spinning(tmp_path, monkeypatch, windows):
    """W1: ``os.write`` answering 0 is an error, never a silent retry of the same bytes; nothing takes the name and
    no temporary file stays. #5015 X7, Windows simulated: it deletes no open file, so the writer closes it first."""
    real_write, real_open, real_close, real_unlink, stalled, held = os.write, os.open, os.close, os.unlink, [], {}

    def no_progress(fd, data):
        if bytes(data) == b"panic" and len(stalled) < 3:
            stalled.append(fd)
            return 0
        return real_write(fd, data)

    def tracked_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        held[fd] = os.fspath(path)
        return fd

    def tracked_close(fd):
        held.pop(fd, None)
        real_close(fd)

    def windows_unlink(path, *args, **kwargs):
        if os.fspath(path) in held.values():
            raise PermissionError(errno.EACCES, "the file is open (Windows, simulated)", os.fspath(path))
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "write", no_progress)
    if windows:
        _windows_shape(monkeypatch)
        monkeypatch.setattr(os, "open", tracked_open)
        monkeypatch.setattr(os, "close", tracked_close)
        monkeypatch.setattr(os, "unlink", windows_unlink)
    with pytest.raises(OSError):
        write_panic_input(tmp_path)
    assert len(stalled) == 1 and not list((tmp_path / "state").iterdir())


def _read_only_at_the_name(flag, *, names=1):
    """A read-only file at the input's name, held by ``names`` names; returns them."""
    flag.parent.mkdir(exist_ok=True)
    if flag.exists():
        flag.unlink()
    flag.write_bytes(b"panic")
    held = [flag, *(flag.with_name(f"other-name-{n}") for n in range(1, names))]
    for other in held[1:]:
        os.link(flag, other)
    flag.chmod(0o444)
    return held


@pytest.mark.parametrize("names", [1, 2])
@pytest.mark.parametrize("when", ["older", "placed"])
def test_the_windows_shape_never_changes_a_read_only_file_at_the_name(tmp_path, monkeypatch, when, names):
    """#5015 F8 (Astra; X7 before it), Windows simulated: the read-only attribute is changed by name only there, so a
    link that took the name since the writer's look would be followed, and every other name of the file changes with
    it. The writer changes none: a read-only file at the name, older than the write or placed after its rename, leaves
    the input unconfirmed at once (no retry helps it), as it was, and no temporary file stays."""
    _windows_shape(monkeypatch)
    flag, held, changed, slept = _flag(tmp_path), [], [], []
    if when == "older":
        held = _read_only_at_the_name(flag, names=names)
    real_chmod, placing = os.chmod, []

    def placed():
        placing.append(True)
        if when == "placed":
            held.extend(_read_only_at_the_name(flag, names=names))
        placing.clear()

    def chmod(path, mode, *args, **kwargs):
        if not placing:
            changed.append(path)
        real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", chmod)
    monkeypatch.setattr(installation_stop.time, "sleep", slept.append)
    with pytest.raises(OSError) as refused:
        write_panic_input(tmp_path, placed=placed)
    assert refused.value.errno == errno.EROFS and not isinstance(refused.value, PermissionError)
    assert changed == [] and slept == []
    assert len(held) == names and sorted(flag.parent.iterdir()) == sorted(held)
    assert all(name.read_bytes() == b"panic" and not name.stat().st_mode & stat.S_IWUSR for name in held)


def test_a_read_only_flag_leaves_the_press_unconfirmed_and_the_stop_runs(tmp_path, monkeypatch):
    """#5015 F8, at the door: on Windows a read-only file at the name makes this Panic unconfirmed until someone removes
    it. The press is accepted and its stop runs at once, the door's confirmation and the exit's own last write both
    answer "not saved" without spending their bounds, and the file is as it was."""
    import time

    _windows_shape(monkeypatch)
    flag, stopped, started = _flag(tmp_path), threading.Event(), time.monotonic()
    _read_only_at_the_name(flag)
    bridge = SimpleNamespace(panic=server_control.PanicIngress(stopped.set, tmp_path))
    try:
        assert server_control.request_panic(bridge, "/panic", data_dir=tmp_path) is True and stopped.wait(5)
        assert server_control.panic_input_written(30, tmp_path) is False
        assert server_control._panic_input_saved(tmp_path) is False
        assert time.monotonic() - started < 10  # answered by the refusal, never by the bound
    finally:
        _join_publications()
        _join_ingress()
    assert flag.read_bytes() == b"panic" and not flag.stat().st_mode & stat.S_IWUSR


@pytest.mark.parametrize("shape", ["hard_link", "zero_identity", "other_identity", "reparse"])
def test_boot_empties_only_the_singly_linked_file_its_receipt_names(tmp_path, monkeypatch, shape):
    """R6: emptying in place needs a regular, singly linked file with a real identity, the one its receipt names.
    Anything ambiguous keeps reading Panic, as a standing Panic would, until it is removed. ``reparse``: a Windows
    reparse point reports a regular file's mode, so its attribute is what tells it apart (Carbon R4-3)."""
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
        if shape == "reparse":
            real_lstat = os.lstat
            m.setattr(os, "lstat", lambda path, *a, **kw: _stat_with(
                real_lstat(path, *a, **kw), st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT))
        assert extinguish_input(tmp_path, received) is False
    assert flag.read_bytes() == b"panic"
    if shape == "hard_link":
        assert (tmp_path / "another-name").read_bytes() == b"panic"
    write_panic_input(tmp_path)  # control: the plain case still empties
    assert extinguish_input(tmp_path, panic_input(tmp_path)) is True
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
    """R8: a link, a ``..`` or the real path of one data folder, each pinned before serving (as the server pins its
    folders), key one publication and one held input."""
    real = tmp_path / "real"
    (real / "state").mkdir(parents=True)
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    dotted = real / "state" / ".."
    for spelling in (link, dotted):
        server_control.pin_panic_root(spelling)
    try:
        server_control.publish_panic_input(link)
        assert server_control.panic_input_written(_FLUSHED_SEC, dotted) is True  # confirmed through another spelling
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
        assert server_control.panic_input_written(_FLUSHED_SEC, started) is True
    finally:
        _join_publications()
        for thread in threading.enumerate():
            if thread.name == "panic-ingress":
                thread.join(5)
    assert _flag(started).read_bytes() == b"panic" and not _flag(later).exists()


def _join_ingress():
    for thread in threading.enumerate():
        if thread.name in ("panic-ingress", "panic-source"):
            thread.join(5)


def test_a_press_latches_its_stop_before_the_data_folder_is_walked(tmp_path, monkeypatch):
    """W2: the bridge-less startup door is built on the press itself. With the disk hung (resolving the folder
    blocks), the stop still latches at once; nothing resolves or examines the folder before the latch. Spied: the
    folder's resolution and the direct ``os`` look-ups; the writer's later disk work is the publication thread's."""
    release, stopped, seen, answer = threading.Event(), threading.Event(), [], []
    real = {"realpath": os.path.realpath, "lstat": os.lstat, "stat": os.stat, "open": os.open}

    def spy(name, block=False):
        def look(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)) and os.fspath(path).startswith(os.fspath(tmp_path)):
                seen.append((name, server_control._restart_stop_requested))
                if block:
                    release.wait(10)  # a hung mount
            return real[name](path, *args, **kwargs)
        return look

    monkeypatch.setattr(os.path, "realpath", spy("realpath", block=True))
    for name in ("lstat", "stat", "open"):
        monkeypatch.setattr(os, name, spy(name))
    press = threading.Thread(target=lambda: answer.append(server_control.request_panic(
        None, "/panic", startup_owner_command=lambda *_a, **_k: stopped.set, data_dir=tmp_path)),
        name="fixture-press", daemon=True)
    try:
        press.start()
        assert stopped.wait(5) and server_control._restart_stop_requested  # latched with the disk hung
        press.join(5)
        assert answer == [True]
        assert all(latched for _name, latched in seen), seen  # every look at the folder followed the latch
    finally:
        release.set()
        press.join(10)
        _join_publications()
        _join_ingress()


@pytest.mark.parametrize("runner", ["thread", "caller"])
def test_the_bridge_door_writes_confirms_and_stops_in_the_presss_own_folder(tmp_path, monkeypatch, runner):
    """W2 (Carbon C-1), F4 (Astra): an embedded Host Service or a custom drive root passes its folder through the
    bridge's door, which writes there and nowhere else; that is what the door confirms, and its stop gets that folder,
    not the one the door was built for. A press that names none, or the door's own, calls the stop as it was bound.
    ``caller``: no thread starts for the stop, so the press itself runs it."""
    server_folder, door_folder, stops = tmp_path / "server", tmp_path / "door", []
    door = server_control.PanicIngress(lambda *folder: stops.append(folder), server_folder)
    if runner == "caller":
        real_start = threading.Thread.start

        def start(thread):
            if thread.name == "panic-ingress":
                raise RuntimeError("can't start new thread (simulated)")
            real_start(thread)

        monkeypatch.setattr(threading.Thread, "start", start)
    try:
        assert server_control.request_panic(SimpleNamespace(panic=door), "/panic", data_dir=door_folder) is True
        assert server_control.panic_input_written(_FLUSHED_SEC, door_folder) is True
        _join_ingress()
        assert stops == [(door_folder,)] and not _flag(server_folder).exists()
        assert door.request("/panic") is True and door.request("/panic", data_dir=server_folder) is True
        assert server_control.panic_input_written(_FLUSHED_SEC, server_folder) is True
        _join_ingress()
    finally:
        _join_publications()
        _join_ingress()
    assert stops[1:] == [(), ()] and _flag(door_folder).read_bytes() == b"panic"


@pytest.mark.parametrize("door", ["bridge", "startup"])
def test_the_servers_doors_and_their_stop_keep_one_data_folder(tmp_path, monkeypatch, door):
    """X4 (round 3, Astra; Carbon C3-2), F4 (round 4, Astra): the server's own wiring, the dialogue's bridge door the
    lifespan binds to its drive root and the startup callback a door reaches before any bridge, hands the stop
    (``_startup_owner_command`` to ``_execute_panic_stop``) the folder the press named, here another one than the
    bridge was built for. The coordinator's own write, its confirmation, its drain and its last settings write (the
    controls turned Off) stay there: nothing of them lands in the bridge's folder, and the process's configured one
    keeps its controls. Only the coordinator's body is a stand-in that runs its real last steps; no stop runs and no
    process is signalled."""
    import server
    from supervisor import events, message_bus
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_state_authority import _prior

    started, built, custom, stops = tmp_path / "started", tmp_path / "built", tmp_path / "custom", []
    _queue, state, _workers = _install_queue(started, monkeypatch)
    state.save_state(_prior())
    for folder in (built, custom):
        (folder / "state").mkdir(parents=True)
        (folder / "state/state.json").write_text(json.dumps(_prior()), encoding="utf-8")

    def coordinator(_consciousness, _kill_workers, *, data_dir, panic_exit_code, log):
        stops.append(data_dir)
        server_control.publish_panic_input(data_dir)
        assert server_control._panic_input_saved(data_dir) is True  # the real coordinator's last write attempts
        server_control._persist_panic_controls(data_dir)
        stops.append("saved")

    monkeypatch.setattr(server, "DATA_DIR", started)
    monkeypatch.setattr(server, "_execute_panic_stop_impl", coordinator)
    monkeypatch.setattr(server, "_dialogue_bridge", None)
    monkeypatch.setattr(server, "BOOT", SimpleNamespace(dialogue_ready=lambda: None))
    monkeypatch.setattr(server, "_initialize_runtime_state", lambda *_a, **_k: None)
    monkeypatch.setattr(message_bus, "LocalChatBridge", lambda _settings: SimpleNamespace())
    monkeypatch.setattr(message_bus, "init", lambda **_kw: None)
    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: None)
    monkeypatch.setattr(utils, "set_log_sink", lambda _sink: None)
    monkeypatch.setattr(events, "make_server_log_sink", lambda *_a: None)
    try:
        if door == "bridge":
            accepted = server_control.request_panic(server._open_dialogue({}, drive_root=built), "/panic",
                                                    data_dir=custom)
        else:
            accepted = server_control.request_panic(None, "/panic", data_dir=custom,
                                                    startup_owner_command=server._startup_owner_command)
        assert accepted is True and server_control.panic_input_written(_FLUSHED_SEC, custom) is True
        _join_ingress()  # the stop ran on its own thread
    finally:
        _join_publications()
        _join_ingress()
    assert stops == [custom, "saved"], stops
    assert _flag(custom).read_bytes() == b"panic" and not _flag(started).exists() and not _flag(built).exists()
    consciousness = {folder.name: json.loads((folder / "state/state.json").read_text(encoding="utf-8"))[
        "bg_consciousness_enabled"] for folder in (started, built, custom)}
    assert consciousness == {"started": True, "built": True, "custom": False}


@pytest.mark.parametrize("queue_at", ["third", "link"])
@pytest.mark.parametrize("door", ["bridge", "startup"])
def test_a_repointed_data_folder_link_moves_no_stop_write_off_the_pinned_folder(tmp_path, monkeypatch, door, queue_at):
    """A-R5-4 (Astra, round 5): the server pins its data folder's real path at admission. A link spelling of it,
    repointed afterwards, moves nothing of the stop. The server's door, its own folder unnamed (the default branch),
    gives the real coordinator that spelling; the coordinator's custody calls, its controls write, its campaign close,
    its disclosure, its source evidence and its input all land in the pinned folder, and the folder the link names
    now is never touched, whether the process's queue is a third folder or the link itself (round 5b, R5-4 (a)).
    Every owner is a recorder and the hard exit returns: no stop runs and no process is signalled."""
    import pathlib

    import server
    from supervisor import events, message_bus
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_state_authority import _prior

    pinned, other, link, folders, exits = tmp_path / "pinned", tmp_path / "other", tmp_path / "data", [], []
    for folder in (pinned, other):
        (folder / "state").mkdir(parents=True)
        (folder / "state/state.json").write_text(json.dumps(_prior()), encoding="utf-8")
        (folder / "state/evolution_campaign.json").write_text(json.dumps({"id": folder.name, "status": "active"}),
                                                               encoding="utf-8")
    try:
        link.symlink_to(pinned, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    if queue_at == "third":
        _queue, state, _workers = _install_queue(tmp_path / "process", monkeypatch)  # the queue: a third folder
        state.save_state(_prior())
    else:
        _install_queue(link, monkeypatch)
    server_control.pin_panic_root(link)  # the server's admission (``server_entrypoint.admit_data_root``)
    link.unlink()
    link.symlink_to(other, target_is_directory=True)  # repointed after admission, before the press
    untouched = {path: path.read_bytes() for path in other.rglob("*") if path.is_file()}

    def owner(name):
        return lambda *args, **_kwargs: folders.extend((name, pathlib.Path(arg)) for arg in args[:1]) or []

    for target, name in (("ouroboros.workspace_executor.kill_all_foreground", "executors"),
                         ("ouroboros.tools.services.kill_all_services", "services"),
                         ("ouroboros.launch_custody.panic_stop_kept", "kept"),
                         ("ouroboros.process_scope.panic_scope_census", "census"),
                         ("ouroboros.process_custody.stop_ledgered_processes", "retained-daemon"),
                         ("ouroboros.peer_ssh.panic_stop_peer_ssh", "peer-ssh"),
                         ("ouroboros.tools.shell.kill_all_tracked_subprocesses", "commands"),
                         ("ouroboros.extension_companion.panic_kill_all", "companions")):
        monkeypatch.setattr(target, owner(name))
    monkeypatch.setattr(server_control, "_remote_panic_step", owner("remote"))
    for target in ("ouroboros.startup_historical_audit.audit.stop", "ouroboros.maintenance.child.stop",
                   "ouroboros.storage_free.free.stop"):
        monkeypatch.setattr(target, lambda: None)
    monkeypatch.setattr("ouroboros.local_model.get_manager", lambda **_kw: None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.get_owned_daemon", lambda **_kw: None)  # its settlement fails
    monkeypatch.setattr("ouroboros.execution_domain.panic_scope", lambda: None)
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])
    monkeypatch.setattr(server_control.os, "_exit", exits.append)
    monkeypatch.setattr(server, "DATA_DIR", link)
    monkeypatch.setattr(server, "_consciousness", None)
    monkeypatch.setattr(server, "_dialogue_bridge", None)
    monkeypatch.setattr(server, "BOOT", SimpleNamespace(dialogue_ready=lambda: None))
    monkeypatch.setattr(server, "_initialize_runtime_state", lambda *_a, **_k: None)
    monkeypatch.setattr(message_bus, "LocalChatBridge", lambda _settings: SimpleNamespace())
    monkeypatch.setattr(message_bus, "init", lambda **_kw: None)
    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: None)
    monkeypatch.setattr(utils, "set_log_sink", lambda _sink: None)
    monkeypatch.setattr(events, "make_server_log_sink", lambda *_a: None)
    before = set(threading.enumerate())
    try:
        if door == "bridge":
            accepted = server_control.request_panic(server._open_dialogue({}), "/panic")
        else:
            accepted = server_control.request_panic(None, "/panic", data_dir=link,
                                                    startup_owner_command=server._startup_owner_command)
        assert accepted is True
    finally:
        for _round in range(2):  # the door's threads, then those its coordinator started
            for thread in set(threading.enumerate()) - before:
                if thread.name.startswith("panic-"):
                    for _attempt in range(500):  # enumerate() also lists a thread whose start() has not returned:
                        with contextlib.suppress(RuntimeError):  # join() refuses it until it runs
                            thread.join(10)
                            break
                        time.sleep(0.02)
                    assert not thread.is_alive(), thread.name
    real = pathlib.Path(os.path.realpath(pinned))
    assert exits == [server.PANIC_EXIT_CODE]
    assert {name for name, _folder in folders} >= {"executors", "services", "kept", "census", "retained-daemon",
                                                   "peer-ssh", "remote"}, folders
    assert {folder for _name, folder in folders} == {real}, folders
    assert json.loads((pinned / "state/state.json").read_text(encoding="utf-8"))["bg_consciousness_enabled"] is False
    assert json.loads((pinned / "state/evolution_campaign.json").read_text(encoding="utf-8"))["status"] == "stopped"
    assert "process_stop_unconfirmed" in (pinned / "logs/supervisor.jsonl").read_text(encoding="utf-8")
    assert _flag(pinned).read_bytes() == b"panic"
    assert {path: path.read_bytes() for path in other.rglob("*") if path.is_file()} == untouched


def test_a_repointed_link_moves_no_evolution_campaign_write_off_the_pinned_folder(tmp_path, monkeypatch):
    """R5-4 (a) (Astra, round 5b): the server's queue is its data folder as spelled, a link. Repointed after
    admission, Panic's controls (the coordinator's own call, with the folder it pinned) record the evolution stop
    intent and close the campaign in the pinned folder; the campaign the link names now is never written."""
    import pathlib

    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_state_authority import _prior

    pinned, other, link = tmp_path / "pinned", tmp_path / "other", tmp_path / "data"
    for folder in (pinned, other):
        (folder / "state").mkdir(parents=True)
        (folder / "state/state.json").write_text(json.dumps(_prior()), encoding="utf-8")
        (folder / "state/evolution_campaign.json").write_text(json.dumps({"id": folder.name, "status": "active"}),
                                                               encoding="utf-8")
    try:
        link.symlink_to(pinned, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    _install_queue(link, monkeypatch)  # queue.DRIVE_ROOT and state's folder: the link, as the server spells it
    folder = server_control.pin_panic_root(link)  # the server's admission (``server_entrypoint.admit_data_root``)
    link.unlink()
    link.symlink_to(other, target_is_directory=True)  # repointed after admission, before the press
    untouched = {path: path.read_bytes() for path in other.rglob("*") if path.is_file()}
    server_control._persist_panic_controls(pathlib.Path(folder))
    campaign = json.loads((pinned / "state/evolution_campaign.json").read_text(encoding="utf-8"))
    assert campaign["status"] == "stopped", "Panic closed a campaign off the folder pinned at admission"
    assert campaign["stop_intent"]["source"] == "panic" and campaign["completion_reason"] == "panic stop"
    assert {path: path.read_bytes() for path in other.rglob("*") if path.is_file()} == untouched


@pytest.mark.skipif(os.name == "nt", reason="Windows resolves '..' lexically: link\\.. is the link's own folder")
def test_a_link_dotdot_spelling_writes_and_confirms_the_folder_the_kernel_resolves(tmp_path):
    """W2 (Astra): for the kernel ``link/..`` is the link target's parent; lexically it is the link's own folder.
    Pinned once as spelled, it keys, writes and confirms the kernel's folder; the lexical folder is never saved."""
    kernel, lexical = tmp_path / "a", tmp_path / "b"
    (kernel / "real").mkdir(parents=True)
    lexical.mkdir()
    link = lexical / "link"
    try:
        link.symlink_to(kernel / "real", target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")
    spelled = link / ".."
    pin = getattr(server_control, "pin_panic_root", server_control.panic_root)  # fd44eb7b resolved at a first look
    for spelling in (spelled, kernel, lexical):
        pin(spelling)
    try:
        server_control.publish_panic_input(spelled)
        assert server_control.panic_input_written(_FLUSHED_SEC, spelled) is True
        assert server_control.panic_input_written(_FLUSHED_SEC, kernel) is True
        assert server_control.panic_input_written(0.2, lexical) is False
    finally:
        _join_publications()
    assert _flag(kernel).read_bytes() == b"panic" and not _flag(lexical).exists()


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
