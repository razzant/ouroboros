"""Native atomic publication without replacement, and exchange of two existing names.

Used for Project registry commits when a concurrently returned original must win,
for ownership of the compatible POSIX writer name, for Reset's set-aside of projects,
for publishing a cloned Project and for a task file placed under a name no entry has
(``publish_exclusive``). A missing primitive is reported here (``UNAVAILABLE_ERRNOS``),
never emulated; each caller owns what it may do instead on such a volume. A person's own
file must land on any volume they chose: ``publish_new`` is that decision, once.
"""
from __future__ import annotations

import errno
import functools
import os
import pathlib
import sys

from ouroboros.utils import assert_test_data_path

# What ``rename_exclusive`` raises where the system or volume has no native no-replace rename
# (an unsupported flag reads as EINVAL on Linux); a caller decides what it may do instead.
UNAVAILABLE_ERRNOS = frozenset({errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL})


@functools.lru_cache(maxsize=1)
def _native_rename():
    import ctypes

    path, fd, flags = ctypes.c_char_p, ctypes.c_int, ctypes.c_uint
    if sys.platform == "darwin":
        name, args = "renamex_np", (path, path, flags)
    elif sys.platform.startswith("linux"):
        name, args = "renameat2", (fd, path, fd, path, flags)
    else:
        return None
    rename = getattr(ctypes.CDLL(None, use_errno=True), name, None)
    if rename is not None:
        rename.argtypes, rename.restype = args, ctypes.c_int
    return rename


def rename_exclusive(src: pathlib.Path, dst: pathlib.Path, *, exchange=False) -> None:
    """Publish only to a missing name, or exchange two existing names atomically."""
    assert_test_data_path(src)
    assert_test_data_path(dst)
    if os.name == "nt" and not exchange:
        os.rename(src, dst)
        return
    import ctypes

    rename = _native_rename()
    if rename is None:
        raise OSError(errno.ENOTSUP, "Exclusive rename unavailable")
    a, b = os.fsencode(src), os.fsencode(dst)
    if sys.platform == "darwin":
        result = rename(a, b, 2 if exchange else 4)  # RENAME_SWAP / RENAME_EXCL
    else:
        result = rename(-100, a, -100, b, 2 if exchange else 1)  # AT_FDCWD, RENAME_EXCHANGE / NOREPLACE
    if result:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dst))


class LinkRefused(PermissionError):
    """A hard link refused with EPERM where the exclusive rename is unavailable too (``publish_exclusive``): nothing
    was placed, and ``strerror`` names both refusals. EPERM does not prove that no other writer or policy holds the
    name, so this is no leave to replace it."""


def publish_exclusive(temporary: pathlib.Path, target: pathlib.Path) -> str:
    """Give ``temporary``'s bytes the name ``target`` only while no entry has it (``FileExistsError`` otherwise): a hard
    link, else (a volume without links: ``winerror`` 1 or 50 on a Windows FAT or exFAT one) an exclusive rename, each
    the platform's own (Windows ``os.rename``). "" once placed. A POSIX volume that refuses both as unsupported
    (``UNAVAILABLE_ERRNOS``: a Mac's exFAT, some network mounts) places nothing and answers why: a rename over a name
    found free could replace bytes another writer (``write_file``) put there in that instant, and each caller decides
    what it may do instead. A link refused with EPERM, a ``PermissionError`` a file's flags or a policy answer too,
    proves no such volume: the exclusive rename may still place the bytes, and where it is unavailable as well nothing
    is placed and ``LinkRefused`` (that ``PermissionError``) names both refusals. Every other failure raises. A task's
    two publishers of immutable names place through it (``delegate_folder_results._claim``, an immutable
    ``artifacts.copy_file_to_task_artifacts``): neither replaces an entry another writer made first under a name it
    takes. Where this answers why it placed nothing, the folder publisher places nothing, and an immutable copy
    replaces as every copy did before, promising no writer its file; on ``LinkRefused`` both place nothing: the folder
    publisher keeps the result in its capture, and the copy fails, replacing nothing."""
    def name(exc: OSError) -> str:
        return errno.errorcode.get(getattr(exc, "errno", None) or 0, type(exc).__name__)

    try:
        os.link(temporary, target)
        return ""
    except FileExistsError:
        raise
    except OSError as exc:
        if exc.errno not in {errno.EOPNOTSUPP, errno.ENOTSUP, errno.EPERM, errno.EXDEV, errno.ENOSYS} \
                and getattr(exc, "winerror", None) not in (1, 50):  # a bad name stays its own error (winerror 123)
            raise
        linked, refused = name(exc), (exc if exc.errno == errno.EPERM else None)
    try:
        rename_exclusive(temporary, target)
        return ""
    except OSError as exc:
        if exc.errno == errno.EEXIST or isinstance(exc, FileExistsError):
            raise FileExistsError(errno.EEXIST, "taken", str(target)) from exc
        why = f"neither a hard link ({linked}) nor an exclusive rename ({name(exc)})"
        if refused is not None and exc.errno in UNAVAILABLE_ERRNOS:  # never read as leave to replace
            raise LinkRefused(refused.errno, why, str(target)) from exc
        if os.name == "nt" or exc.errno not in UNAVAILABLE_ERRNOS:
            raise
        return why


def publish_new(staged: pathlib.Path, target: pathlib.Path, *, link: bool = True) -> None:
    """Give ``staged``'s bytes the name ``target`` when no entry has it (``FileExistsError`` otherwise), on any volume.
    One that refuses hard links and an exclusive rename, each in its own words (a USB stick's exFAT on a Mac, network
    mounts, shared storage), takes a plain rename over a name just seen free: only a writer in that very instant could
    be replaced there, and what truly cannot be placed fails in that rename. The caller removes ``staged``, which a hard
    link leaves behind; without ``link`` it is only renamed: a folder takes no link, and Windows removes no second name of
    a read-only file."""
    try:
        if not (publish_exclusive if link else rename_exclusive)(staged, target):
            return
    except FileExistsError:
        raise
    except OSError:
        pass
    if os.path.lexists(target):
        raise FileExistsError(errno.EEXIST, "taken", str(target))
    os.rename(staged, target)
