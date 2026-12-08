"""Panic's installation input and its single durable receipt, not task authority.

Launchers keep writing ``panic``. Boot translates that input into work stops and
disabled controls, then acknowledges it in the existing controls store
(``panic_ingress_receipt``) and empties that very file; a failed stop or controls
write keeps the input. A failed emptying cannot apply the same input twice;
rewriting the file is a new input, regardless of age.

An accepted Panic publishes its input at once (``write_panic_input``): the name
holds it before the stop ends, so a process killed after the acknowledgement
still leaves it for the next start (#5015). Nothing removes or rewrites the name:
boot empties only the file its receipt names, through the descriptor it checked,
so a newer input written by any process is never touched. Boot acknowledges only
the input its queue restore held work by (``held_input``). Every reader applies
one rule to the file's bytes (``panic_input``).
"""
from __future__ import annotations

import contextlib
import os
import errno
import json
import pathlib
import stat
import threading
import time
import uuid
from typing import Any
from pathlib import Path

PANIC_RECEIPT = "panic_ingress_receipt"
_HELD: dict = {}  # a data folder's real path -> the unreceived input its queue restore held work by ({} for none)
_WINDOWS = os.name == "nt"
_BINARY = getattr(os, "O_BINARY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_CHMOD_NOFOLLOW = {"follow_symlinks": False} if os.chmod in os.supports_follow_symlinks else {}
_CONFIRM_SEC = 2.0  # the writer's bound on confirming the name: the hard exit's own wait (PANIC_INPUT_BOUND_SEC)


def confirm_absent(path: Any) -> None:
    """After ``FileNotFoundError`` on ``path``, return only when it is really absent.

    POSIX types a non-directory where a directory belongs as ENOTDIR; Windows reports
    ERROR_PATH_NOT_FOUND, indistinguishable from a missing parent. A present entry
    after the failed operation is unknown. Only missing entries below a directory
    prove absence; a dangling link or an unexaminable ancestor cannot prove it."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(errno.EEXIST, "path present after failed read", str(path))
    for ancestor in pathlib.Path(path).parents:
        try:
            mode = os.stat(ancestor).st_mode
        except FileNotFoundError:
            try:
                os.lstat(ancestor)  # stat alone also reports a dangling link as ENOENT
            except FileNotFoundError:
                continue
            raise
        if not stat.S_ISDIR(mode):
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(ancestor))
        return
    raise FileNotFoundError(errno.ENOENT, "no directory ancestor confirmed", str(path))


def panic_input_path(root) -> Path:
    """The one name Panic's input is published at, under a data folder; this module alone spells it."""
    return Path(root) / "state" / "panic_stop.flag"


def panic_input(root) -> dict:
    """The Panic input's identity, ``{}`` for none: Panic exactly when the file's bytes, stripped, are ``panic``. The
    one rule of every reader (launcher gates and carried mark, boot door and receipt); any other content, an emptied
    file included, is none. A read error other than a confirmed absence raises (``installation_panic`` and the
    launcher's gates fail closed on it)."""
    path = panic_input_path(root)
    try:
        os.lstat(path)
        with path.open("rb") as stream:
            content = stream.read().strip()
            held = os.fstat(stream.fileno())
    except FileNotFoundError:
        confirm_absent(path)
        return {}
    return _identity(held) if content == b"panic" else {}


def _identity(stat) -> dict:
    return {"dev": stat.st_dev, "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "size": stat.st_size}


def panic_received(root, identity: dict, *, strict: bool = False) -> bool:
    """Whether the controls store's receipt names ``identity``. A receipt its recovery left awaiting confirmation
    (``_recovery.unconfirmed``, as ``supervisor.state.control_value`` reads it) names nothing: unknown, so a strict
    read raises and any other reads it as not received, the input still Panic (#5015)."""
    try:
        with (Path(root) / "state" / "state.json").open(encoding="utf-8") as stream:
            state = json.load(stream)
    except (OSError, ValueError):
        if strict:
            raise
        return False
    if strict and not isinstance(state, dict):
        raise ValueError("Panic receipt state is not an object")
    recovery = state.get("_recovery") if isinstance(state, dict) else None
    if isinstance(recovery, dict) and PANIC_RECEIPT in (recovery.get("unconfirmed") or ()):
        if strict:
            raise ValueError("Panic receipt awaits confirmation after a recovered state")
        return False
    return bool(identity and isinstance(state, dict) and state.get(PANIC_RECEIPT) == identity)


def receipt_names(root, identity: dict) -> bool:
    """``panic_received`` for a classification that must not guess (the launcher's gates): a controls store confirmed
    absent names no receipt; any other read or parse failure raises, unknown, never "not received" (#5015)."""
    try:
        return panic_received(root, identity, strict=True)
    except FileNotFoundError:
        confirm_absent(Path(root) / "state" / "state.json")
        return False


def installation_panic(root, *, strict: bool = False, strict_receipt: bool = False) -> bool:
    """Installation gates keep their veto; only passive observers opt into strict receipt reads."""
    try:
        identity = panic_input(root)
        if not identity:
            return False
        return not (panic_received(root, identity, strict=True) if strict_receipt else panic_received(root, identity))
    except (OSError, UnicodeError):
        if strict or strict_receipt:
            raise
        return True


def door_input(root):
    """One look for a boot door: the unreceived input's identity, ``{}`` for none, ``None`` for one that cannot be
    read (still Panic for the door, never acknowledged by that look)."""
    try:
        identity = panic_input(root)
        return identity if identity and not panic_received(root, identity) else {}
    except (OSError, UnicodeError):
        return None


def hold_input(root, identity) -> None:
    """Record what this process's queue restore held work by (``door_input``); ``None`` forgets it. Keyed by the
    folder's real path (boot-time disk reads only), so any spelling of one data folder names one record."""
    key = os.path.realpath(os.fspath(root))
    if identity is None:
        _HELD.pop(key, None)
    else:
        _HELD[key] = identity


def held_input(root):
    """The input this process's last queue restore held work by: ``{}`` for none, ``None`` when no restore of this
    process held work by any (none ran, it failed, read an unreadable snapshot, or work was already pending)."""
    return _HELD.get(os.path.realpath(os.fspath(root)))


def extinguish_input(root, identity: dict) -> bool:
    """Empty the input file in place when it is the regular, singly linked file ``identity`` names (a non-zero device
    and inode), read through the descriptor that empties it: a newer input that replaced the name meanwhile is a
    different file and is never touched. Any other entry is never written through: a link (its target is not this
    input's), a file another name also holds (``st_nlink`` above 1), an identity its filesystem cannot give (a zero
    inode or device), one this process may not open for writing. Its receipt then stays logical only and the file
    keeps reading Panic to raw readers, as a standing Panic would, until it is removed. A hard link another process
    adds after this check shares the file and so its emptying. An empty file is no input to any reader since
    81fd6932, the Android shell included; bodies before it read an empty file as Panic until it is removed
    (docs/PERSISTENCE.md). True when this call emptied it; never raises."""
    path = panic_input_path(root)
    try:
        entry = os.lstat(path)
        if not _regular(entry):  # a Windows reparse point reports a regular file's mode too
            return False
        fd = os.open(path, os.O_RDWR | _BINARY | _NOFOLLOW)
    except OSError:  # gone, a link since its look (ELOOP), or not ours to write: never followed or forced
        return False
    try:
        held = os.fstat(fd)
        if (identity and held.st_dev and held.st_ino and held.st_nlink == 1 and stat.S_ISREG(held.st_mode)
                and (held.st_dev, held.st_ino) == (entry.st_dev, entry.st_ino) and _identity(held) == identity):
            os.ftruncate(fd, 0)
            return True
    except OSError:  # an input that cannot be emptied stays as it is: its receipt is logical only
        pass
    finally:
        os.close(fd)
    return False


def write_panic_input(root, placed=None, *, within: float = _CONFIRM_SEC) -> None:
    """Publish Panic's input and confirm it durable; raises when it cannot be confirmed: durability unknown (the name
    may well hold the input; only its flush is not proven), never a proof that the input is absent.

    A new file (mode 0o644, whatever an older flag's) takes the name by an atomic rename at once; ``placed`` runs
    then, before any flush, so nothing that waits for the name waits for the disk. Saved means one regular file with a
    non-zero device and inode, written by this call or read as ``panic``, flushed through a descriptor held open
    through its folder's flush, and still at the name after that flush (``_confirm_named_input``). POSIX keeps its
    written descriptor; when the name moved meanwhile (another publisher), and always on Windows, which renames no
    open file, the file now at the name is checked and flushed that way, again while the name keeps moving, for at
    most ``within`` seconds. Unconfirmed: a zero identity (some FUSE, SMB and Windows volumes: nothing binds the
    name to the flushed file), a name holding anything else, a link or a non-regular file.

    Limits: macOS ``fsync`` is not ``F_FULLFSYNC``. Windows syncs no folder, and a POSIX filesystem refusing a
    folder ``fsync`` (EINVAL, ENOSYS, ENOTSUP) is not synced either (``fsync_folder``): there the confirmation
    stands on the file's own flush. A power loss can still leave the name empty or missing: before the
    confirmation, or after it when another publisher's rename, not yet flushed, replaced the confirmed file."""
    from ouroboros.utils import assert_test_data_path, fsync_folder, replace_atomic

    deadline = time.monotonic() + max(0.0, within)
    path = panic_input_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_test_data_path(path)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o644)
    try:
        try:
            view = memoryview(b"panic")
            while view:
                written = os.write(fd, view)
                if written <= 0:  # no progress: an error, never a silent spin
                    raise OSError(errno.EIO, "writing Panic's input made no progress", str(temp))
                view = view[written:]
            if _WINDOWS:
                os.close(fd)
                fd = -1
                with contextlib.suppress(OSError):  # an older read-only flag: Windows replaces no such file
                    _writable(path, os.lstat(path))
            replace_atomic(temp, path)
        except BaseException:
            if fd >= 0:  # closed first: Windows deletes no open file, so the temp file would stay (#5015)
                with contextlib.suppress(OSError):
                    os.close(fd)
                fd = -1
            with contextlib.suppress(OSError):
                os.unlink(temp)
            raise
        if placed is not None:
            placed()
        if fd >= 0:
            os.fsync(fd)
            fsync_folder(path.parent)
            if _holds(path, os.fstat(fd)):
                return  # the very file this call flushed holds the name
        _confirm_named_input(path, deadline)
    finally:
        if fd >= 0:
            os.close(fd)


def _regular(entry) -> bool:
    """A regular file's own entry: no link and no Windows reparse point (``lstat``)."""
    reparse = getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    return stat.S_ISREG(entry.st_mode) and not reparse


def _holds(path: Path, held) -> bool:
    """Whether the name holds the regular file ``held`` (a descriptor's ``fstat``). A zero device or inode binds no
    name to its file: that raises, unconfirmed (the input stays placed)."""
    if not (held.st_dev and held.st_ino):
        raise OSError(errno.EIO, "Panic's input has no identity to bind its name to", str(path))
    named = os.lstat(path)
    return _regular(named) and (named.st_dev, named.st_ino) == (held.st_dev, held.st_ino)


def _writable(path: Path, entry) -> None:
    """Windows: make the regular file ``entry`` (the name's own ``lstat``) writable, only when it is read-only; a
    link or reparse point is never changed or followed. A file another name also holds (``st_nlink`` above 1) is
    never changed either: Windows changes a file's attribute, every name's, by any of its names (#5015)."""
    if _regular(entry) and not entry.st_mode & stat.S_IWRITE:
        if entry.st_nlink > 1:
            raise OSError(errno.EMLINK, "Panic's input name shares its file with another name", str(path))
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE, **_CHMOD_NOFOLLOW)


def _confirm_named_input(path: Path, deadline: float) -> None:
    """Confirm the file now at the name (another publisher's, or this one's reopened on Windows) until ``deadline``:
    a name that moved during an attempt is confirmed again, and a Windows ``PermissionError`` (a sharing violation, a
    scanner, the exit's second writer) retried with backoff, as ``replace_atomic`` does. Anything else raises."""
    delay = 0.002
    while True:
        try:
            if _flushed_at_name(path):
                return
            failure = OSError(errno.EAGAIN, "the name kept moving while Panic's input was confirmed", str(path))
        except PermissionError as exc:
            if not _WINDOWS:
                raise
            failure = exc
        if time.monotonic() + delay > deadline:
            raise failure
        time.sleep(delay)
        delay = min(delay * 2, 0.1)


def _flushed_at_name(path: Path) -> bool:
    """One attempt: open the file at the name, never through a link; require a regular file with a non-zero
    identity whose bytes read ``panic``; flush it through that descriptor, then its folder, with the descriptor still
    open; True when the name still holds that file afterwards, False when the name moved meanwhile."""
    from ouroboros.utils import fsync_folder

    if _WINDOWS:  # no O_NOFOLLOW: the name's own entry is examined before anything opens or changes it
        entry = os.lstat(path)
        if not _regular(entry):
            raise OSError(errno.ELOOP, "the name is not a regular file", str(path))
        _writable(path, entry)  # another publisher's read-only file: Windows flushes only a writable handle
        fd = os.open(path, os.O_RDWR | _BINARY)
    else:  # non-blocking: a FIFO at the name is refused below, never waited on
        fd = os.open(path, os.O_RDONLY | _NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode) or not (held.st_dev and held.st_ino):
            raise OSError(errno.EIO, "the name does not hold a regular file with an identity", str(path))
        if _WINDOWS and (held.st_dev, held.st_ino) != (entry.st_dev, entry.st_ino):
            return False  # the name moved between its look and the open
        chunks = []
        while chunk := os.read(fd, 65536):
            chunks.append(chunk)
        if b"".join(chunks).strip() != b"panic":
            raise OSError(errno.EIO, "the name does not hold Panic's input", str(path))
        os.fsync(fd)
        fsync_folder(path.parent)
        return _holds(path, held)
    finally:
        os.close(fd)


if __name__ == "__main__":  # Android's installation gate, before any product import
    import sys
    try:
        pending = installation_panic(sys.argv[1])
    except Exception:
        sys.exit(2)  # the shell falls back to the file
    if pending:
        sys.exit(0)
    print("no-panic", flush=True)  # an explicit absence: exit 1 alone is also how the shell's entry fails (#5015)
    sys.exit(1)
