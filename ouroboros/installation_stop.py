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
the input its queue restore held work by (``held_input``).
"""
from __future__ import annotations

import os
import errno
import json
import pathlib
import stat
from typing import Any
from pathlib import Path

PANIC_RECEIPT = "panic_ingress_receipt"
_HELD: dict = {}  # data folder -> the unreceived input this process's queue restore held work by ({} for none)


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
    path = Path(root) / "state" / "panic_stop.flag"
    try:
        os.lstat(path)
        with path.open("r", encoding="utf-8") as stream:
            content = stream.read().strip()
            stat = os.fstat(stream.fileno())
    except FileNotFoundError:
        confirm_absent(path)
        return {}
    if content != "panic":
        return {}
    return _identity(stat)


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
    """Record what this process's queue restore held work by (``door_input``); ``None`` forgets it."""
    key = os.path.abspath(os.fspath(root))
    if identity is None:
        _HELD.pop(key, None)
    else:
        _HELD[key] = identity


def held_input(root):
    """The input this process's last queue restore held work by: ``{}`` for none, ``None`` when no restore of this
    process held work by any (none ran, it failed, or work was already pending)."""
    return _HELD.get(os.path.abspath(os.fspath(root)))


def extinguish_input(root, identity: dict) -> None:
    """Empty the input file in place when it is the regular file ``identity`` names, read through the descriptor that
    empties it: a newer input that replaced the name meanwhile is a different file and is never touched, and an empty
    file is no input to any reader (the Android shell and older launchers included). Any other entry, a link above
    all, is never written through: its target is not this input's, as the old removal never touched it, and its
    receipt stays logical only, so raw readers still read Panic there."""
    path = Path(root) / "state" / "panic_stop.flag"
    try:
        entry = os.lstat(path)
        if not stat.S_ISREG(entry.st_mode):
            return
        fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return
    except OSError as exc:
        if exc.errno == errno.ELOOP:  # the name became a link after its look: never followed
            return
        raise
    try:
        held = os.fstat(fd)
        if identity and (held.st_dev, held.st_ino) == (entry.st_dev, entry.st_ino) and _identity(held) == identity:
            os.ftruncate(fd, 0)
    finally:
        os.close(fd)


def write_panic_input(root, placed=None) -> None:
    """Publish Panic's input: the name holds it at once by an atomic replace, then it is flushed with its folder (a
    no-op where a folder cannot be synced). ``placed`` runs once the name holds it, before the flush. Raises when a
    step fails."""
    from ouroboros.utils import fsync_folder, write_bytes_atomic

    path = Path(root) / "state" / "panic_stop.flag"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, b"panic")
    if placed is not None:
        placed()
    fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    try:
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
