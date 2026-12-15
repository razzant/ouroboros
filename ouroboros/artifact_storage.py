"""Lossless filesystem storage for artifacts. Clone-on-copy gives a new inode sharing blocks where it
can give one (macOS APFS ``clonefile(2)``, Linux ``FICLONE`` on Btrfs and reflink-enabled XFS); any
other platform, filesystem or volume boundary answers ``False`` and the caller streams a copy as before.
Never a hard link: an in-place write to the source would change the stored result, while a clone
diverges at the first write to either side. ``clone_or_copy2`` is ``shutil.copy2`` over it, for a folder
that is read rather than kept: APFS leaves a clone's may-share mark on the source too, even after its peer
is gone, so the floor asks a marked file whether a full clone still lives (``_clone_lives``) and the mark
alone decides only where the system cannot say. Where compression is supported, read-only lineage staging streams
in-scope records until compressed;
other copy callers keep their own policy. Transparent compression keeps the one floor its callers share
(``compression_outcome``: the patch writers and the ``record_compression`` maintenance job). The platform
calls are function-local under ``sys.platform`` guards (docs/development/10-platform-abstraction-rule.md
names this module's exception)."""
from __future__ import annotations

import contextlib
import errno
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import zlib
from contextlib import nullcontext
from hashlib import sha256
from typing import Any, Callable, Dict, Optional

from ouroboros.platform_file_rename import publish_exclusive
from ouroboros.temp_sweep import atomic_temp_path as temporary_sibling, is_atomic_temp
from ouroboros.utils import file_identity

_FICLONE = 0x40049409  # _IOW(0x94, 9, int), <linux/fs.h>
FLOOR_BYTES = 64 * 1024  # under it a file gains little and costs one rewrite (decmpfs blocks, FSEvents)
_BLOCK = 4096  # one allocation block: the least a compression must save
# What one lstat decides for good about a file as it stands: a paced pass neither reads nor counts these.
STAT_SKIPS = ("not_regular", "dataless", "small", "linked", "compressed_already")
# What is decided without reading the file (that lstat, or one more question to the volume): a paced pass
# counts the last three, and none of these is part of what it may read in one run.
UNREAD_SKIPS = (*STAT_SKIPS, "shared", "share_unknown", "read_only")
_SIBLING_TAG = "decmpfs"  # the compression sibling's own tag inside the atomic signature
_SF_DATALESS = 0x40000000  # <sys/stat.h>: an evicted (File Provider) file; reading it would download it
_UTILITY_DISK = ("/usr/sbin/taskpolicy", "-d", "utility")  # a program run at the utility disk tier (macOS)
_REFUSES_TIMES = stat.UF_IMMUTABLE | stat.UF_APPEND | stat.SF_IMMUTABLE | stat.SF_APPEND


def clone_file(source: pathlib.Path, destination: pathlib.Path) -> bool:
    """Make DESTINATION (which must not exist) a block-sharing clone of SOURCE; ``False`` when this
    platform or filesystem cannot, with nothing left at DESTINATION, so the caller copies instead.
    Only a regular file is cloned: a directory would be cloned whole and a FIFO's open would block,
    so anything else is left to the streamed copy's own typed refusal. Nor is one whose flags refuse
    new times (immutable, append-only): ``clonefile`` carries them, and such a clone also refuses its
    mode, its rename and its own removal. The clone's times are its
    own: ``clonefile`` copies the source's, and a temporary that looks as old as the result it copies
    would be reaped as a hard kill's orphan by the temp sweep's age guard while the copy is in flight."""
    source, destination = pathlib.Path(source), pathlib.Path(destination)
    try:
        info = os.stat(source)
        if not stat.S_ISREG(info.st_mode) or getattr(info, "st_flags", 0) & _REFUSES_TIMES:
            return False
        if sys.platform == "darwin":
            cloned = _clonefile(source, destination)
        elif sys.platform.startswith("linux"):
            cloned = _ficlone(source, destination)
        else:
            return False
    except OSError:
        return False
    if cloned:
        with contextlib.suppress(OSError):  # the clone stands either way; the caller sets the published times
            os.utime(destination)
    return cloned


def clone_or_copy2(source: Any, destination: Any) -> Any:
    """``shutil.copy2`` (bytes, mode, times; a ``copytree`` copy function) as a clone where ``clone_file`` can
    make one, ``copy2`` itself otherwise, its refusals included. Its ACL is the destination's inherited one,
    as with ``copy2`` (the clone passes no ``CLONE_ACL``). Unlike macOS ``copy2`` it keeps the source's
    compression and extended attributes, which no reader here looks at. A source whose flags refuse new
    times (immutable, append-only) gets no clone (``clone_file``), so ``copy2`` answers for it."""
    if clone_file(source, destination):
        shutil.copystat(source, destination)
        return destination
    return shutil.copy2(source, destination)


def _clonefile(source: pathlib.Path, destination: pathlib.Path) -> bool:
    import ctypes

    try:
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    except (OSError, AttributeError):
        return False
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clonefile.restype = ctypes.c_int
    # A refusal (another volume, a non-APFS filesystem, an unreadable source) leaves no file behind:
    # the streamed copy then succeeds or reports the real fault with its own message.
    return clonefile(os.fsencode(source), os.fsencode(destination), 0) == 0


def _ficlone(source: pathlib.Path, destination: pathlib.Path) -> bool:
    import fcntl

    try:
        # Non-blocking open: a FIFO swapped in since the regular-file check never parks this thread.
        reader = os.open(source, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        if not stat.S_ISREG(os.fstat(reader).st_mode):
            return False
        with open(destination, "xb") as writer:
            try:
                fcntl.ioctl(writer.fileno(), _FICLONE, reader)
                return True
            except OSError:
                pass
    except OSError:
        return False
    finally:
        os.close(reader)
    destination.unlink(missing_ok=True)  # the empty file of a refused clone
    return False


def compression_sibling(path: pathlib.Path) -> pathlib.Path:
    """The sibling ``_compress_macos`` writes: ``.{name}.decmpfs.tmp.<pid>.<tid>.<uuid>``, the atomic
    signature under this module's own tag, so ``temp_sweep`` still reaps it where it walks."""
    return temporary_sibling(path, tag=_SIBLING_TAG)


def is_compression_sibling(name: str) -> bool:
    """A name ``compression_sibling`` made: the only temporaries the ``record_compression`` job reaps
    (any other atomic-signature name is another writer's, or a record that merely looks like one)."""
    return is_atomic_temp(name) and name.rsplit(".tmp.", 1)[0].endswith("." + _SIBLING_TAG)


def compression_supported() -> bool:
    """Transparent compression exists here: decmpfs on macOS, NTFS on Windows. Linux, Docker and Colab
    keep ordinary files: Btrfs needs its compression attribute BEFORE the data write."""
    return sys.platform in ("darwin", "win32")


def compress_in_place(path: pathlib.Path, *, owned: Optional[Callable[[], bool]] = None) -> bool:
    """Best-effort transparent compression (``compression_outcome``): True when PATH is now compressed.
    A refusal is only a missed space saving, never a failed patch publication."""
    return compression_outcome(path, owned=owned) == "compressed"


def compression_outcome(path: pathlib.Path, *, owned: Optional[Callable[[], bool]] = None,
                        background: bool = False, serial: Optional[Callable[[], Any]] = None) -> str:
    """Compress PATH in place, logical size, bytes and sha256 preserved, or say why it stayed: the one
    floor every caller shares. ``unsupported`` off macOS and Windows; one ``lstat`` decides
    ``not_regular``, ``dataless`` (macOS: evicted, a read would download it), ``small`` (under 64 KiB),
    ``linked`` (another name shares the inode) and ``compressed_already``; macOS keeps a file a living
    full clone shares its blocks with (``shared``, ``_clone_lives``;
    ``share_unknown`` when the volume does not say: compressing a shared file would unshare it), Windows
    a read-only one (``read_only``: its file control needs a writable handle); a first 64 KiB block zlib
    cannot shrink by one allocation block is ``incompressible``; free space below the file's size is
    ``low_space``. macOS hashes, writes a ``ditto --hfsCompression`` sibling (``compression_sibling``;
    BACKGROUND, the ``record_compression`` job's, runs it at the utility disk tier through ``taskpolicy``),
    verifies and fsyncs it, takes SERIAL (a context yielding whether it holds the record's owner lock, the task's
    custody lock the owner's Storage release shares; else ``busy``) around asking OWNED (else ``not_owned``), the
    re-stat of the original (device, inode, size, mtime: else ``changed``) and the replace, then syncs the folder (``store.fsync_directory``); NTFS
    asks OWNED, compresses in place through its file control and verifies the bytes after. Anything else is
    ``failed``, the original untouched."""
    path = pathlib.Path(path)
    if not compression_supported():
        return "unsupported"
    try:
        before = os.lstat(path)
        reason = _floor(path, before)
        if reason:
            return reason
        if sys.platform == "darwin":
            return _compress_macos(path, before, owned, background, serial)
        return _compress_ntfs(path, owned)
    except (OSError, subprocess.SubprocessError):
        return "failed"


def is_compressed(info: os.stat_result) -> bool:
    """The file's current transparent-compression flag, from one already obtained stat result."""
    return bool(getattr(info, "st_flags", 0) & stat.UF_COMPRESSED
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_COMPRESSED)


def _floor(path: pathlib.Path, info: os.stat_result) -> str:
    """Why PATH stays as it is before any rewrite, or ``""``."""
    if not stat.S_ISREG(info.st_mode):
        return "not_regular"
    if getattr(info, "st_flags", 0) & _SF_DATALESS:
        return "dataless"
    if info.st_size < FLOOR_BYTES:
        return "small"
    if info.st_nlink != 1:
        return "linked"
    attributes = getattr(info, "st_file_attributes", 0)
    if is_compressed(info):
        return "compressed_already"
    if sys.platform == "darwin":
        shared = _clone_lives(path)
        if shared is not False:
            return "share_unknown" if shared is None else "shared"
    elif attributes & stat.FILE_ATTRIBUTE_READONLY:
        return "read_only"
    with open(path, "rb") as source:
        block = source.read(FLOOR_BYTES)
    if len(zlib.compress(block, 1)) + _BLOCK > len(block):
        return "incompressible"
    if shutil.disk_usage(path.parent).free < info.st_size:
        return "low_space"
    return ""


def _may_share(path: pathlib.Path) -> Optional[bool]:
    """macOS: whether PATH carries the mark of a clone (``EF_MAY_SHARE_BLOCKS``, which ``nlink`` cannot see);
    None when the volume does not say. The mark says the file was cloned once: it stays on the survivor
    after its peer is gone, so it proves a clone was made, never that one lives (``_clone_lives``)."""
    flags = _extended_attribute(path, 0x200, "Q")  # ATTR_CMNEXT_EXT_FLAGS
    return None if flags is None else bool(flags & 0x1)


def _clone_lives(path: pathlib.Path) -> Optional[bool]:
    """macOS: whether a clone holds all of PATH's blocks now; None when the volume does not say. A marked
    file (``_may_share``) is shared while ``EF_SHARES_ALL_BLOCKS`` is set or the volume counts another full
    clone (``ATTR_CMNEXT_CLONE_REFCNT``, itself included), and unknown where the count is not answered
    (before macOS 14) or is no such number: the mark then keeps the file as before. A count of one is not
    shared here: no peer is left, or the two have diverged (one of them written since, a log copied
    mid-write) and share only what stayed equal, which can be nearly all of it. Compressing such a file
    loses no byte; the disk then keeps both forms of the common part until the peer goes."""
    flags = _extended_attribute(path, 0x200, "Q")  # ATTR_CMNEXT_EXT_FLAGS
    if flags is None:
        return None
    if not flags & 0x1:  # EF_MAY_SHARE_BLOCKS, <sys/stat.h>
        return False
    if flags & 0x40:  # EF_SHARES_ALL_BLOCKS
        return True
    clones = _extended_attribute(path, 0x1000, "I")  # ATTR_CMNEXT_CLONE_REFCNT
    return None if not clones else clones > 1


def _extended_attribute(path: pathlib.Path, attribute: int, layout: str) -> Optional[int]:
    """One extended common attribute of PATH (``getattrlist`` under ``FSOPT_ATTR_CMN_EXTENDED``, never
    through a link); None when the call fails or the volume returns no such attribute. Asked one at a
    time: a system that does not know an attribute may refuse the whole request."""
    import ctypes
    import struct

    class AttrList(ctypes.Structure):  # <sys/attr.h> struct attrlist
        _fields_ = [("bitmapcount", ctypes.c_ushort), ("reserved", ctypes.c_uint16), ("commonattr", ctypes.c_uint32),
                    ("volattr", ctypes.c_uint32), ("dirattr", ctypes.c_uint32), ("fileattr", ctypes.c_uint32),
                    ("forkattr", ctypes.c_uint32)]

    try:
        getattrlist = ctypes.CDLL(None, use_errno=True).getattrlist
    except (OSError, AttributeError):
        return None
    getattrlist.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32)
    getattrlist.restype = ctypes.c_int
    # ATTR_CMN_RETURNED_ATTRS, then the attribute (forkattr under FSOPT_ATTR_CMN_EXTENDED), FSOPT_NOFOLLOW.
    request, answer = AttrList(5, 0, 0x80000000, 0, 0, 0, attribute), ctypes.create_string_buffer(64)
    if getattrlist(os.fsencode(path), ctypes.byref(request), answer, ctypes.sizeof(answer), 0x1 | 0x20) != 0:
        return None
    if not struct.unpack_from("=5I", answer.raw, 4)[4] & attribute:  # the volume returned no such attribute
        return None
    return struct.unpack_from("=" + layout, answer.raw, 24)[0]


def _compress_macos(path: pathlib.Path, before: os.stat_result, owned: Optional[Callable[[], bool]],
                    background: bool = False, serial: Optional[Callable[[], Any]] = None) -> str:
    from ouroboros.config import ARTIFACT_COMPRESSION_TIMEOUT_SEC
    from ouroboros.store import fsync_directory

    expected = stream_artifact_file(path)
    temporary = compression_sibling(path)  # a hard kill's leftover is reaped (own tag), never a deliverable
    try:
        subprocess.run(
            [*(_UTILITY_DISK if background else ()), "/usr/bin/ditto", "--hfsCompression", str(path), str(temporary)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=ARTIFACT_COMPRESSION_TIMEOUT_SEC,
        )
        stream_artifact_file(temporary, expected=expected)
        if not getattr(os.lstat(temporary), "st_flags", 0) & stat.UF_COMPRESSED:
            return "incompressible"
        # A record may already be someone's synced copy (an archive whose original was let go): its verified
        # replacement reaches the disk before it takes the name, as the record's own writer synced it.
        reader = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(reader)
        finally:
            os.close(reader)
        # The last look and the replace share the release's lock: a file released after the hash never returns.
        with (serial() if serial is not None else contextlib.nullcontext(True)) as held:
            if not held:
                return "busy"
            if owned is not None and not owned():  # it may wait on the store: before the last look, never after
                return "not_owned"
            now = os.lstat(path)
            if (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns) != (
                    before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
                return "changed"  # a writer touched it since (or the owner released it): its state wins
            os.replace(temporary, path)
        fsync_directory(path.parent)  # and its new entry, where the platform syncs a directory
        return "compressed"
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _compress_ntfs(path: pathlib.Path, owned: Optional[Callable[[], bool]]) -> str:
    import ctypes
    from ctypes import wintypes
    import msvcrt

    expected = stream_artifact_file(path)
    if owned is not None and not owned():
        return "not_owned"
    control = ctypes.WinDLL("kernel32", use_last_error=True).DeviceIoControl
    control.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                        wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID)
    control.restype = wintypes.BOOL
    mode, returned = ctypes.c_ushort(1), wintypes.DWORD()  # COMPRESSION_FORMAT_DEFAULT
    with path.open("r+b") as source:
        done = bool(control(msvcrt.get_osfhandle(source.fileno()), 0x9C040,  # FSCTL_SET_COMPRESSION
                            ctypes.byref(mode), ctypes.sizeof(mode), None, 0, ctypes.byref(returned), None))
    if not done:
        return "failed"
    stream_artifact_file(path, expected=expected)  # the filesystem compressed in place: the bytes are unchanged
    return "compressed"


class ArtifactIdentityError(OSError):
    """Stable captured identity mismatch after a complete, unchanged file read."""
    def __init__(self, message: str, *, source_path: Any, source_stamp: tuple):
        super().__init__(message)
        self.source_path, self.source_stamp = source_path, source_stamp


def stream_artifact_file(path: Any, sink: Any = None, *, expected: Any = None) -> Dict[str, Any]:
    """Hash/copy regular bytes in bounded chunks; prove descriptor/path stability
    through EOF and ``expected`` identity before publication. Missing/changing bytes
    fail. Borrowed binary regular handles (completed spools included) read from zero,
    stay open and prove only their descriptor; network/pipe streams are not inputs.
    """
    source_path = pathlib.Path(path) if isinstance(path, (str, os.PathLike)) else None
    digest, size = sha256(), 0
    from ouroboros.store import open_for_read  # a held store file keeps its locks (no new descriptor to close)

    # Reject pipes/devices before opening: the descriptor check alone comes too
    # late for a FIFO with no writer. Keep the post-open checks for path changes.
    if source_path is not None and not stat.S_ISREG(source_path.stat().st_mode):
        raise OSError(f"artifact source is not a regular file: {path}")
    with open_for_read(source_path) if source_path is not None else nullcontext(path) as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise OSError(f"artifact source is not a regular file: {path}")
        if not isinstance(handle.read(0), bytes):
            raise OSError("artifact source must be a binary file")
        handle.seek(0)
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if sink is not None:
                sink.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if size > before.st_size:
                raise OSError(f"artifact source size changed during read: {path}")
        if (file_identity(before) != file_identity(os.fstat(handle.fileno()))
                or (source_path is not None and file_identity(before) != file_identity(source_path.stat()))):
            raise OSError(f"artifact source changed during read: {path}")
    result = {"size": size, "sha256": digest.hexdigest()}
    if size != before.st_size:
        raise OSError(f"artifact source size changed during read: {path}")
    expected = expected if isinstance(expected, dict) else {}
    if expected.get("immutable") and (not isinstance(expected.get("size"), int) or not expected.get("sha256")):
        raise ArtifactIdentityError(f"immutable artifact is missing its capture identity: {path}",
                                    source_path=source_path, source_stamp=file_identity(before))
    for key in ("size", "sha256"):
        if expected.get(key) not in (None, "") and expected[key] != result[key]:
            raise ArtifactIdentityError(f"artifact source failed {key} verification: {path}",
                                        source_path=source_path, source_stamp=file_identity(before))
    return result


def _check_copy_space(directory: pathlib.Path, minimum: int, remaining: int, phase: str) -> None:
    # A directory still being created will live on its nearest existing ancestor's volume.
    measured_at = directory
    try:
        while True:
            try:
                measured_at.stat()
                free = shutil.disk_usage(measured_at).free
                break
            except FileNotFoundError:
                if measured_at == measured_at.parent:
                    raise
                measured_at = measured_at.parent
    except OSError as exc:
        raise OSError(f"Could not measure the byte shortfall on the destination volume at {directory}: {exc}") from exc
    missing = minimum + remaining - free
    if missing > 0:
        location = str(directory) if measured_at == directory else f"{directory} (measured at {measured_at})"
        raise OSError(f"Destination volume at {location} is short by {missing} bytes {phase} "
                      f"the helper input copy (including its {minimum}-byte reserve)")


def copy_enospc_error(directory: pathlib.Path, minimum: int, remaining: int | None, cause: OSError) -> OSError:
    """Explain a failed write using the space and logical bytes still owed before cleanup."""
    if remaining is not None:
        try:
            _check_copy_space(directory, minimum, remaining, "during")
        except OSError as exc:
            return OSError(f"{exc} (write failed: {cause})")
    return OSError(f"Destination volume at {directory} ran out of space during the helper input copy. "
                   f"The byte shortfall could not be measured: {cause}")


def discard_copy_temporary(path: pathlib.Path, owned: os.stat_result | None) -> None:
    """Remove an owned copy sibling, including a read-only file on Windows."""
    if owned is None or not owned.st_ino:
        return
    try:
        if not os.path.samestat(owned, path.lstat()):
            return
    except FileNotFoundError:
        return
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        info = path.lstat()
        if (not os.path.samestat(owned, info) or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1 or info.st_mode & stat.S_IWRITE):
            raise
        path.chmod(stat.S_IMODE(info.st_mode) | stat.S_IWRITE)
        path.unlink(missing_ok=True)


class _ReservedCopy:
    """Measure at the write directory and account for this copy's flushed bytes."""

    def __init__(self, directory: pathlib.Path, minimum: int, size: int | None):
        if not isinstance(size, int) or size < 0:
            raise ValueError("A reserved helper input copy requires a verified byte count")
        self.directory = directory.resolve()
        self.minimum = minimum
        self.size = self.remaining = size

    def check(self, phase: str, next_bytes: int = 0) -> None:
        _check_copy_space(self.directory, self.minimum, max(self.remaining, next_bytes), phase)

    def write(self, chunk: bytes) -> None:
        self.check("during", len(chunk))
        self.sink.write(chunk)
        self.sink.flush()
        self.remaining -= len(chunk)


def copy_artifact_file(source: Any, destination: pathlib.Path, *, expected: Any = None, clone: bool = True,
                       mode: Optional[int] = None, exclusive: bool = False, min_free_bytes: int = 0) -> Dict[str, Any]:
    """Publish a verified file copy atomically; preserve any prior bytes on failure. Inside a
    ``task_custody.publication_fence`` a closed generation starts no copy. A block-sharing clone
    (``artifact_storage``) is taken where the filesystem gives one, its own bytes verified; else streamed
    in bounded chunks. ``clone=False`` always streams (a file a later compression must find unshared). An
    int ``mode`` stands in for ``shutil.copystat``: these permission bits and the copy's own times, never the
    source's; a clone keeps only harmless flags and extended attributes (compression included), as
    ``clone_or_copy2``'s does, since an immutable or append-only source is never cloned. ``exclusive`` gives the copy
    ``destination`` only while no entry has it (``FileExistsError`` otherwise: ``publish_exclusive``). A volume with
    neither replaces as every copy did before, promising no writer its file; a folder result is never placed on one.
    A positive ``min_free_bytes`` checks free capacity around a clone or against remaining logical
    bytes during a stream. The samples do not reserve blocks against other writers."""
    source_path, destination = (pathlib.Path(source) if isinstance(source, (str, os.PathLike)) else None), pathlib.Path(destination)
    if source_path is not None and not destination.is_symlink() and source_path.resolve(strict=False) == destination.resolve(strict=False):
        return stream_artifact_file(source, expected=expected)
    from ouroboros.task_custody import fence_publication  # task_custody imports this module (record_compression)

    fence_publication()
    reserve = _ReservedCopy(destination.parent, min_free_bytes, (expected or {}).get("size")) if min_free_bytes else None
    from ouroboros.store import is_sqlite_file, is_wal_index  # a store file streams: a clone opens and closes it

    try_clone = clone and source_path is not None and not is_sqlite_file(source_path) and not is_wal_index(source_path)
    temporary = owned = None
    if reserve is not None:
        if try_clone:
            reserve.remaining = 0
        reserve.check("before")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = temporary_sibling(destination)
        if try_clone and clone_file(source_path, temporary):
            if reserve is not None:
                owned = temporary.lstat()
            try:
                measured = stream_artifact_file(temporary, expected=expected)
            except ArtifactIdentityError:
                # Retention watches the source's stable failure, never a disposable clone's inode.
                stream_artifact_file(source_path, expected=expected)
                raise
        else:
            if reserve is not None and try_clone:
                reserve.remaining = reserve.size
                reserve.check("before")
            with temporary.open("xb") as sink:
                if reserve is not None:
                    owned = os.fstat(sink.fileno())
                    reserve.sink = sink
                measured = stream_artifact_file(source, reserve or sink, expected=expected)
        if reserve is not None:
            reserve.check("during")
        if mode is not None:
            os.chmod(temporary, mode)  # a clone carries the source's mode; the clone seam set its own times
        elif source_path is not None:
            shutil.copystat(source_path, temporary)
        if not exclusive or publish_exclusive(temporary, destination):
            temporary.replace(destination)
        return measured
    except OSError as exc:
        if reserve is not None and exc.errno == errno.ENOSPC:
            remaining = reserve.remaining
            if temporary is not None and remaining:
                try:
                    remaining = max(0, reserve.size - temporary.stat().st_size)
                except FileNotFoundError:
                    pass
                except OSError:
                    remaining = None
            raise copy_enospc_error(reserve.directory, reserve.minimum, remaining, exc) from exc
        raise
    finally:
        if temporary is not None:
            if reserve is not None and not exclusive:
                discard_copy_temporary(temporary, owned)
            else:
                temporary.unlink(missing_ok=True)
