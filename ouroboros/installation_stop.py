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
import uuid
from typing import Any
from pathlib import Path

PANIC_RECEIPT = "panic_ingress_receipt"
_HELD: dict = {}  # a data folder's real path -> the unreceived input its queue restore held work by ({} for none)
_WINDOWS = os.name == "nt"
_BINARY = getattr(os, "O_BINARY", 0)
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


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


def panic_input(root) -> dict:
    """The Panic input's identity, ``{}`` for none: Panic exactly when the file's bytes, stripped, are ``panic``. The
    one rule of every reader (launcher gates and carried mark, boot door and receipt); any other content, an emptied
    file included, is none. A read error other than a confirmed absence raises (``installation_panic`` and the
    launcher's gates fail closed on it)."""
    path = Path(root) / "state" / "panic_stop.flag"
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
    try:
        with (Path(root) / "state" / "state.json").open(encoding="utf-8") as stream:
            state = json.load(stream)
    except (OSError, ValueError):
        if strict:
            raise
        return False
    if strict and not isinstance(state, dict):
        raise ValueError("Panic receipt state is not an object")
    return bool(identity and isinstance(state, dict) and state.get(PANIC_RECEIPT) == identity)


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


def extinguish_input(root, identity: dict) -> None:
    """Empty the input file in place when it is the regular, singly linked file ``identity`` names (a non-zero device
    and inode), read through the descriptor that empties it: a newer input that replaced the name meanwhile is a
    different file and is never touched. Any other entry is never written through: a link (its target is not this
    input's), a file another name also holds (``st_nlink`` above 1), an identity its filesystem cannot give (a zero
    inode or device), one this process may not open for writing. Its receipt then stays logical only and the file
    keeps reading Panic to raw readers, as a standing Panic would, until it is removed. An empty file is no input to
    any reader since 81fd6932, the Android shell included; bodies before it read an empty file as Panic until it is
    removed (docs/PERSISTENCE.md)."""
    path = Path(root) / "state" / "panic_stop.flag"
    try:
        entry = os.lstat(path)
        if not stat.S_ISREG(entry.st_mode):
            return
        fd = os.open(path, os.O_RDWR | _BINARY | _NOFOLLOW)
    except OSError:  # gone, a link since its look (ELOOP), or not ours to write: never followed or forced
        return
    try:
        held = os.fstat(fd)
        if (identity and held.st_dev and held.st_ino and held.st_nlink == 1 and stat.S_ISREG(held.st_mode)
                and (held.st_dev, held.st_ino) == (entry.st_dev, entry.st_ino) and _identity(held) == identity):
            os.ftruncate(fd, 0)
    finally:
        os.close(fd)


def write_panic_input(root, placed=None) -> None:
    """Publish Panic's input and confirm it durable; raises when it cannot be confirmed.

    A new file (mode 0o644, whatever an older flag's) takes the name by an atomic rename at once; ``placed`` runs
    then, before any flush, so nothing that waits for the name waits for the disk. The confirmation is bound to what
    the name durably holds: the very file this call wrote, flushed through its own descriptor with its folder and
    still at the name, or else the file another publisher put there meanwhile, read as ``panic`` and flushed the same
    way. Windows renames no open file: it closes first and confirms through the name. Limits: macOS ``fsync`` is not
    ``F_FULLFSYNC`` and a Windows folder cannot be synced, and a power loss before the confirmation can leave the
    name empty or missing (no input to the next start)."""
    from ouroboros.utils import assert_test_data_path, fsync_folder, replace_atomic

    path = Path(root) / "state" / "panic_stop.flag"
    path.parent.mkdir(parents=True, exist_ok=True)
    assert_test_data_path(path)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY | _NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o644)
    try:
        try:
            view = memoryview(b"panic")
            while view:
                view = view[os.write(fd, view):]
            if _WINDOWS:
                os.close(fd)
                fd = -1
                with contextlib.suppress(OSError):  # an older read-only flag: Windows replaces no such file
                    if not os.stat(path).st_mode & stat.S_IWRITE:
                        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
            replace_atomic(temp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temp)
            raise
        if placed is not None:
            placed()
        if fd >= 0:
            os.fsync(fd)
            fsync_folder(path.parent)
            own, named = os.fstat(fd), os.lstat(path)
            if (named.st_dev, named.st_ino) == (own.st_dev, own.st_ino):
                return  # the very file this call flushed holds the name
        _confirm_named_input(path)
    finally:
        if fd >= 0:
            os.close(fd)


def _confirm_named_input(path: Path) -> None:
    """Confirm the file now at the name (another publisher's, or this one's reopened on Windows): a regular file
    reading ``panic``, flushed with its folder. A link is never followed; anything else raises."""
    from ouroboros.utils import fsync_folder

    flags = os.O_RDWR | _BINARY if _WINDOWS else os.O_RDONLY | _NOFOLLOW  # Windows flushes only a writable handle
    try:
        fd = os.open(path, flags)
    except PermissionError:
        if not _WINDOWS:
            raise
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)  # another publisher's read-only file
        fd = os.open(path, flags)
    try:
        chunks = []
        while chunk := os.read(fd, 65536):
            chunks.append(chunk)
        if not stat.S_ISREG(os.fstat(fd).st_mode) or b"".join(chunks).strip() != b"panic":
            raise OSError(errno.EIO, "the name does not hold Panic's input", str(path))
        os.fsync(fd)
    finally:
        os.close(fd)
    fsync_folder(path.parent)


if __name__ == "__main__":  # Android's installation gate, before any product import
    import sys
    try:
        pending = installation_panic(sys.argv[1])
    except Exception:
        sys.exit(2)  # the shell falls back to the file; 1 means an explicit absence
    sys.exit(0 if pending else 1)
