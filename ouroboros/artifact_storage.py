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
import logging
import os
import pathlib
import shutil
import stat
import sys
import zlib
from contextlib import nullcontext
from hashlib import sha256
from typing import Any, Callable, Dict, Iterable, Optional

from ouroboros.platform_file_rename import publish_exclusive, rename_exclusive
from ouroboros.temp_sweep import atomic_temp_path as temporary_sibling
from ouroboros.temp_sweep import is_atomic_temp
from ouroboros.utils import file_identity

log = logging.getLogger(__name__)

_FICLONE = 0x40049409  # _IOW(0x94, 9, int), <linux/fs.h>
_COPY_CHUNK = 1 << 20
FLOOR_BYTES = 64 * 1024  # under it a file gains little and costs one rewrite (decmpfs blocks, FSEvents)
_BLOCK = 4096  # one allocation block: the least a compression must save
_ZERO_BLOCK = bytes(_BLOCK)
# What one lstat decides for good about a file as it stands: a paced pass neither reads nor counts these.
STAT_SKIPS = ("not_regular", "dataless", "small", "linked", "compressed_already")
# What is decided without reading the file (that lstat, or one more question to the volume): a paced pass
# counts the last three, and none of these is part of what it may read in one run.
UNREAD_SKIPS = (*STAT_SKIPS, "shared", "share_unknown", "read_only")
FIRST_BLOCK_SKIPS = ("incompressible", "low_space")  # decided after one block; a later outcome read the whole file, as a rule
_SIBLING_TAG = "decmpfs"  # the compression sibling's own tag inside the atomic signature
_SF_DATALESS = 0x40000000  # <sys/stat.h>: an evicted (File Provider) file; reading it would download it
_REFUSES_TIMES = stat.UF_IMMUTABLE | stat.UF_APPEND | stat.SF_IMMUTABLE | stat.SF_APPEND


def clone_file(source: pathlib.Path, destination: pathlib.Path) -> bool:
    """Make a block-sharing clone of SOURCE at a vacant DESTINATION. On refusal return ``False``
    without leaving a temporary of our own or removing another writer's entry. If cleanup of our
    incomplete clone fails, raise the cleanup error instead of trying a streamed copy into that name.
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
        cloned = sys.platform == "darwin" and _clonefile(source, destination)
    except OSError:
        return False
    if sys.platform.startswith("linux"):
        cloned = _ficlone(source, destination)  # a failed cleanup must stop copy fallback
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


def share_identical(path: pathlib.Path, identity: Dict[str, Any], candidates: Iterable[pathlib.Path],
                    staging: pathlib.Path) -> bool:
    """Put a clone of an equal file in the place of PATH, whose measured ``size`` and ``sha256`` are IDENTITY: two results
    with the same bytes then take the disk once, and each keeps a whole file of its own, to change or remove alone. The
    first candidate of that size is the one compared (never one that is still uncompressed where PATH is not). Its clone waits in STAGING, a swept folder of the same volume where
    nobody looks for results, until its own bytes were read against IDENTITY. PATH stays as it was written on a volume
    that makes no clones and on any refusal."""
    for candidate in candidates:
        try:
            found = candidate.lstat()
        except OSError:
            continue
        if (stat.S_ISREG(found.st_mode) and found.st_size == identity["size"]
                and (is_compressed(found) or not is_compressed(path.lstat()))):
            break
    else:
        return False
    temporary, owned = temporary_sibling(staging / path.name), None
    try:
        if not clone_file(candidate, temporary):
            return False
        owned = temporary.lstat()
        if stream_artifact_file(temporary)["sha256"] != identity["sha256"]:
            return False
        shutil.copymode(path, temporary)
        temporary.replace(path)
        return True
    except OSError:
        return False  # gone or unreadable meanwhile: PATH has the bytes already
    finally:
        unlink_owned_temp(temporary, owned, failed=True)


def _clonefile(source: pathlib.Path, destination: pathlib.Path, flags: int = 0) -> bool:
    import ctypes

    try:
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    except (OSError, AttributeError):
        return False
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clonefile.restype = ctypes.c_int
    # A refusal (another volume, a non-APFS filesystem, an unreadable source) leaves no file behind:
    # the streamed copy then succeeds or reports the real fault with its own message.
    return clonefile(os.fsencode(source), os.fsencode(destination), flags) == 0


def _ficlone(source: pathlib.Path, destination: pathlib.Path) -> bool:
    import fcntl

    try:
        # Non-blocking open: a FIFO swapped in since the regular-file check never parks this thread.
        reader = os.open(source, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return False
    owned, cloned = None, False
    failed = False
    try:
        try:
            if not stat.S_ISREG(os.fstat(reader).st_mode):
                return False
            with open(destination, "xb") as writer:
                owned = os.fstat(writer.fileno())
                fcntl.ioctl(writer.fileno(), _FICLONE, reader)
        except OSError:
            return False
        finally:
            os.close(reader)
        cloned = True
        return True
    except BaseException:
        failed = True
        raise
    finally:
        if not cloned:
            unlink_owned_temp(destination, owned, failed=failed)


def unlink_owned_temp(path: pathlib.Path, owned: Optional[os.stat_result], *, failed: bool) -> None:
    """Discard only our temporary. Log removal errors when this attempt is already failing."""
    if owned is None or not owned.st_ino:
        return
    try:
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(path.lstat(), owned):
                try:
                    path.unlink()
                except PermissionError:
                    if sys.platform != "win32":
                        raise
                    now = path.lstat()
                    if not os.path.samestat(now, owned):
                        return  # the failed unlink did not license touching a different entry
                    if (not stat.S_ISREG(now.st_mode) or now.st_nlink != 1 or now.st_mode & stat.S_IWRITE
                            or getattr(now, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                        raise
                    path.chmod(stat.S_IMODE(now.st_mode) | stat.S_IWRITE)
                    if os.path.samestat(path.lstat(), owned):
                        path.unlink()
    except OSError:
        if not failed:
            raise
        log.warning("Could not remove copy temporary at %s", path, exc_info=True)


def compression_sibling(path: pathlib.Path) -> pathlib.Path:
    """The sibling ``_compress_macos`` writes: ``.{name}.decmpfs.tmp.<pid>.<tid>.<uuid>``, the atomic
    signature under this module's own tag, so ``temp_sweep`` still reaps it where it walks."""
    return temporary_sibling(path, tag=_SIBLING_TAG)


def is_compression_sibling(name: str) -> bool:
    """A name ``compression_sibling`` made: the only temporaries the ``record_compression`` job reaps
    (any other atomic-signature name is another writer's, or a record that merely looks like one)."""
    return is_atomic_temp(name) and name.rsplit(".tmp.", 1)[0].endswith("." + _SIBLING_TAG)


def compression_sibling_of(name: str) -> str:
    """The name of the file whose compression sibling NAME is, or ``""``."""
    return name.rsplit(".tmp.", 1)[0][1:-len(_SIBLING_TAG) - 1] if is_compression_sibling(name) else ""


def compression_supported() -> bool:
    """Transparent compression exists here: decmpfs on macOS, NTFS on Windows. Linux, Docker and Colab
    keep ordinary files: Btrfs needs its compression attribute BEFORE the data write."""
    return sys.platform in ("darwin", "win32")


def compress_in_place(path: pathlib.Path, *, owned: Optional[Callable[[], bool]] = None) -> bool:
    """Best-effort transparent compression (``compression_outcome``): True when PATH is now compressed.
    A refusal is only a missed space saving, never a failed patch publication."""
    return compression_outcome(path, owned=owned) == "compressed"


def compression_outcome(path: pathlib.Path, *, owned: Optional[Callable[[], bool]] = None,
                        serial: Optional[Callable[[], Any]] = None) -> str:
    """Compress PATH in place, logical size, bytes and sha256 preserved, or say why it stayed: the one
    floor every caller shares. ``unsupported`` off macOS and Windows; one ``lstat`` decides
    ``not_regular``, ``dataless`` (macOS: evicted, a read would download it), ``small`` (under 64 KiB),
    ``linked`` (another name shares the inode) and ``compressed_already``; macOS keeps a file a living
    full clone shares its blocks with (``shared``, ``_clone_lives``;
    ``share_unknown`` when the volume does not say: compressing a shared file would unshare it), Windows
    a read-only one (``read_only``: its file control needs a writable handle); a first 64 KiB block zlib
    cannot shrink by one allocation block is ``incompressible``; free space below the file's size is
    ``low_space``. macOS writes a compressed sibling while it hashes (``compression_sibling``,
    ``_write_compressed``: nothing gained by the whole is ``no_gain``), reads it back against that hash, fsyncs it, takes SERIAL (a context yielding whether it
    holds the record's owner lock, the task's custody lock the owner's Storage release shares; else ``busy``)
    around asking OWNED (else ``not_owned``), the re-stat of the original (``file_identity``: else
    ``changed``) and the replace, then syncs the folder (``store.fsync_directory``); NTFS asks OWNED, compresses
    in place through its file control and verifies the bytes after. Anything else is ``failed``, the original
    untouched."""
    path = pathlib.Path(path)
    if not compression_supported():
        return "unsupported"
    try:
        before = os.lstat(path)
        reason = _floor(path, before)
        if reason:
            return reason
        if sys.platform == "darwin":
            return _compress_macos(path, before, owned, serial)
        return _compress_ntfs(path, owned)
    except OSError:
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


def _write_compressed(path: pathlib.Path, temporary: pathlib.Path, before: os.stat_result) -> Optional[Dict[str, Any]]:
    """Write PATH (BEFORE: its stat) to a vacant TEMPORARY as a file macOS compresses transparently, with PATH's mode,
    times, ACL and extended attributes: LZFSE blocks of 64 KiB in the resource fork, behind a table of where each one
    ends, and the ``com.apple.decmpfs`` attribute that names this form (type 12) and the size. The system reads such
    a file as PATH's own bytes. Returns their size and sha256, or None where nothing is gained: the blocks do not
    shrink, or PATH has a resource fork of its own. Written here because ``ditto --hfsCompression`` leaves any file
    over 512 MiB plain, with exit 0 and no word, so the largest results stayed uncompressed for good."""
    import ctypes
    import struct

    system, codec = ctypes.CDLL(None, use_errno=True), ctypes.CDLL("/usr/lib/libcompression.dylib")
    source, target, lzfse = os.fsencode(path), os.fsencode(temporary), 0x801  # COMPRESSION_LZFSE, <compression.h>
    system.getxattr.restype = ctypes.c_ssize_t
    if (own := system.getxattr(source, b"com.apple.ResourceFork", None, ctypes.c_size_t(0), 0, 0x1)) > 0:  # NOFOLLOW
        return None
    if own < 0 and ctypes.get_errno() != errno.ENOATTR:  # not "it has none": what it has would be lost
        raise OSError(ctypes.get_errno(), "the file's resource fork could not be asked for", str(path))
    encode = codec.compression_encode_buffer
    encode.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int)
    encode.restype = codec.compression_encode_scratch_buffer_size.restype = ctypes.c_size_t
    scratch = ctypes.create_string_buffer(codec.compression_encode_scratch_buffer_size(lzfse))
    packed = ctypes.create_string_buffer(FLOOR_BYTES)
    ends = [4 * (-(-before.st_size // FLOOR_BYTES) + 1)]  # the table stands first: its own end, then each block's

    class Blocks:
        @staticmethod
        def write(chunk: bytes) -> None:
            for at in range(0, len(chunk), FLOOR_BYTES):
                block = chunk[at:at + FLOOR_BYTES]
                size = encode(packed, len(block) - 1, block, len(block), scratch, lzfse)  # 0: it does not shrink
                fork.write(memoryview(packed)[:size] if size else b"\xff" + block)  # 0xff: a block kept as it is
                ends.append(ends[-1] + (size or len(block) + 1))

    with open(temporary, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as made:
        # COPYFILE_ACL | COPYFILE_XATTR, first: it clears the attributes that stand on the target.
        if system.copyfile(source, target, None, 0x1 | 0x4) != 0:
            raise OSError(ctypes.get_errno(), "the file's attributes could not be copied", str(path))
        with open(os.path.join(temporary, "..namedfork", "rsrc"), "wb", buffering=1 << 20) as fork:  # not a write a block
            fork.seek(ends[0])
            measured = stream_artifact_file(path, Blocks)
            if ends[-1] + _BLOCK > min(before.st_size, before.st_blocks * 512) or ends[-1] > 0xFFFFFFFF:
                return None  # a file with holes takes less than its size, and the table's numbers have 32 bits
            fork.seek(0)
            fork.write(struct.pack(f"<{len(ends)}I", *ends))
            fork.flush()
            os.fsync(fork.fileno())  # a fork is a stream of its own: syncing the file does not promise it
        header = struct.pack("<4sIQ", b"fpmc", 12, before.st_size)
        if system.fsetxattr(made.fileno(), b"com.apple.decmpfs", header, ctypes.c_size_t(len(header)), 0, 0x20) != 0:
            raise OSError(ctypes.get_errno(), "the volume takes no compressed file", str(path))  # XATTR_SHOWCOMPRESSION
    os.chflags(temporary, stat.UF_COMPRESSED | before.st_flags & (stat.UF_HIDDEN | stat.UF_NODUMP))
    os.chmod(temporary, stat.S_IMODE(before.st_mode))
    os.utime(temporary, ns=(before.st_atime_ns, before.st_mtime_ns))  # last: the flag itself moves the time
    return measured


def _compress_macos(path: pathlib.Path, before: os.stat_result, owned: Optional[Callable[[], bool]],
                    serial: Optional[Callable[[], Any]] = None) -> str:
    from ouroboros.store import fsync_directory

    temporary = compression_sibling(path)  # a hard kill's leftover is reaped (own tag), never a deliverable
    try:
        expected = _write_compressed(path, temporary, before)
        if expected is None:
            return "no_gain"
        stream_artifact_file(temporary, expected=expected)  # as every reader will: through the system's own expansion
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
            if file_identity(os.lstat(path)) != file_identity(before):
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


_NO_SPACE = frozenset(code for code in (errno.ENOSPC, getattr(errno, "EDQUOT", None)) if code is not None)


class CopySpaceError(OSError):
    """A copy's destination refused space, would cross the floor, or could not be measured; keep any OS errno."""

    def __init__(self, detail: str, code: Optional[int] = None) -> None:
        super().__init__(detail)
        self.errno = code


class FreeSpaceFloor:
    """Sample the destination before each new file, between bounded batches of data, and before publishing the
    completed copy. A sample reserves nothing. A floor of 0 skips probes, but still names destination space errors."""

    def __init__(self, directory: Any, floor: int, note: str = "") -> None:
        self.directory, self.floor, self.note = pathlib.Path(directory), floor, note
        self.remaining = 0

    def check(self, pending: int = 0) -> None:
        """Refuse unless ``pending`` more bytes of data still leave the floor free, on a fresh sample."""
        if self.floor <= 0:
            return
        try:
            free = shutil.disk_usage(self.directory).free
        except OSError as exc:
            raise CopySpaceError(f"the free space at {self.directory} could not be read to keep its {self.floor}-byte "
                                 f"floor ({exc}){self.note}", exc.errno) from exc
        if free - pending < self.floor:
            step = f"the next data write needs up to {pending} bytes; " if pending else ""
            raise CopySpaceError(f"{self.directory} has {free} bytes free; {step}"
                                 f"{self.floor + pending - free} bytes short of its {self.floor}-byte floor{self.note}")
        self.remaining = min(free - self.floor, _COPY_CHUNK)

    def refusal(self, exc: OSError) -> Optional[CopySpaceError]:
        """Interpret an error from a known destination operation only, never a source read or spool."""
        if isinstance(exc, CopySpaceError) or exc.errno not in _NO_SPACE:
            return None
        detail = f"{self.directory}: the destination rejected the copy ({exc.strerror or exc})"
        if self.floor > 0:
            try:
                free = shutil.disk_usage(self.directory).free
            except OSError:
                detail += "; free space could not be read"
            else:
                detail += f"; the volume reports {free} bytes free"
                if free < self.floor:
                    detail += f", {self.floor - free} bytes below its {self.floor}-byte floor"
        return CopySpaceError(f"{detail}; additional space needed is unknown{self.note}", exc.errno)

    @contextlib.contextmanager
    def destination(self):
        try:
            yield
        except OSError as exc:
            if (refusal := self.refusal(exc)) is not None:
                raise refusal from exc
            raise

    @contextlib.contextmanager
    def open_new(self, path: pathlib.Path):
        """Open and close the destination separately so source failures cannot be attributed to it."""
        with self.destination():
            handle = path.open("xb")
        try:
            yield handle
        except BaseException:
            try:
                handle.close()
            except OSError:
                log.warning("Could not close failed copy at %s", path, exc_info=True)
            raise
        else:
            with self.destination():
                handle.close()


class _GuardedWrites:
    """Meter forward-only writes to a fresh file; a seek advances the offset without charging a hole."""

    def __init__(self, handle: Any, guard: FreeSpaceFloor) -> None:
        self.handle, self.guard = handle, guard
        self.offset = self.charged_end = 0

    def seek(self, offset: int, whence: int) -> int:
        self.offset = self.handle.seek(offset, whence)
        return self.offset

    def write(self, data: Any) -> int:
        if not data:
            return 0
        guard = self.guard
        # With forward-only writes, only the last charged block can overlap this write.
        first = max(self.offset // _BLOCK, self.charged_end)
        end = self.offset + len(data)
        block_end = (end + _BLOCK - 1) // _BLOCK
        need = (block_end - first) * _BLOCK
        if need and need > guard.remaining:
            self.handle.flush()  # buffered bytes must be visible in the fresh sample
            guard.check(need)
        written = self.handle.write(data)
        guard.remaining -= need
        self.offset, self.charged_end = end, block_end
        return written


def _write_sparse_chunk(sink, chunk: bytes) -> bool:
    """Write a chunk to a new file, skipping runs of zero blocks. True ends in a hole."""
    if _ZERO_BLOCK not in chunk and chunk != _ZERO_BLOCK[:len(chunk)]:
        sink.write(chunk)
        return False
    if chunk.count(b"\0") == len(chunk):
        sink.seek(len(chunk), os.SEEK_CUR)
        return True

    view = memoryview(chunk)
    data_at = written_to = 0
    for offset in range(0, len(chunk), _BLOCK):
        end = min(offset + _BLOCK, len(chunk))
        if chunk.startswith(_ZERO_BLOCK[:end - offset], offset):
            if data_at < offset:
                if data_at > written_to:
                    sink.seek(data_at - written_to, os.SEEK_CUR)
                # Don't pad the last write before a hole. APFS may preallocate the
                # following range after a block-sized write, even past a seek.
                tail = chunk[max(data_at, offset - _BLOCK):offset]
                written_to = offset - (len(tail) - len(tail.rstrip(b"\0")))
                sink.write(view[data_at:written_to])
            data_at = end
    if data_at > written_to:
        sink.seek(data_at - written_to, os.SEEK_CUR)
    if data_at < len(chunk):
        sink.write(view[data_at:])
    return data_at == len(chunk)


class _SparseFileSink:
    def __init__(self, handle, guard: Optional[FreeSpaceFloor]):
        self.guard = guard
        self.handle = _GuardedWrites(handle, guard) if guard is not None and guard.floor else handle
        self.name = handle.name
        self.trailing_hole = False

    def write(self, chunk: bytes) -> int:
        try:
            if os.name == "posix":
                self.trailing_hole = _write_sparse_chunk(self.handle, chunk)
            else:
                return self.handle.write(chunk)
        except OSError as exc:
            if self.guard is not None and (refusal := self.guard.refusal(exc)) is not None:
                raise refusal from exc
            raise
        return len(chunk)


@contextlib.contextmanager
def sparse_file_sink(handle, guard: Optional[FreeSpaceFloor] = None):
    """Write logical bytes to a fresh, empty binary file, skipping zero blocks on POSIX.

    The caller owns the file. Guarded callers check before open/clone and again after close and verification,
    before publishing; this sink meters only data, not holes or a clone's shared blocks.
    """
    if os.name != "posix" and guard is None:
        yield handle
        return
    sink = _SparseFileSink(handle, guard)
    yield sink
    if sink.trailing_hole:
        with guard.destination() if guard is not None else nullcontext():
            handle.truncate()  # seeking through the last hole leaves EOF at the last write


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
        for chunk in iter(lambda: handle.read(_COPY_CHUNK), b""):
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


def copy_artifact_file(source: Any, destination: pathlib.Path, *, expected: Any = None, clone: bool = True,
                       mode: Optional[int] = None, exclusive: bool = False,
                       guard: Optional[FreeSpaceFloor] = None) -> Dict[str, Any]:
    """Publish a verified file copy atomically; preserve any prior bytes on failure. Inside a
    ``task_custody.publication_fence`` a closed generation starts no copy. A block-sharing clone
    (``artifact_storage``) is taken where the filesystem gives one, its own bytes verified; else streamed
    in bounded chunks, skipping zero blocks on POSIX while hashing their logical zeros. ``clone=False``
    always streams (a file a later compression must find unshared). An
    int ``mode`` stands in for ``shutil.copystat``: these permission bits and the copy's own times, never the
    source's; a clone keeps only harmless flags and extended attributes (compression included), as
    ``clone_or_copy2``'s does, since an immutable or append-only source is never cloned. ``exclusive`` gives the copy
    ``destination`` only while no entry has it (``FileExistsError`` otherwise: ``publish_exclusive``). A volume with
    neither replaces as every copy did before, promising no writer its file; a folder result is never placed on one.
    A ``guard`` keeps its free-space floor before the copy, under its streamed data and after it, a clone's too."""
    source_path, destination = (pathlib.Path(source) if isinstance(source, (str, os.PathLike)) else None), pathlib.Path(destination)
    if source_path is not None and not destination.is_symlink() and source_path.resolve(strict=False) == destination.resolve(strict=False):
        return stream_artifact_file(source, expected=expected)
    from ouroboros.task_custody import fence_publication  # task_custody imports this module (record_compression)

    fence_publication()
    temporary = temporary_sibling(destination)  # the atomic signature the temp sweep reaps after a hard kill
    from ouroboros.store import is_sqlite_file, is_wal_index  # a store file streams: a clone opens and closes it

    owned = None
    failed = False
    try:
        with guard.destination() if guard is not None else nullcontext():
            destination.parent.mkdir(parents=True, exist_ok=True)
        if guard is not None:
            guard.check()
        if (clone and source_path is not None and not is_sqlite_file(source_path) and not is_wal_index(source_path)
                and clone_file(source_path, temporary)):
            owned = temporary.lstat()
            try:
                measured = stream_artifact_file(temporary, expected=expected)
            except ArtifactIdentityError:
                # Retention watches the source's stable failure, never a disposable clone's inode.
                stream_artifact_file(source_path, expected=expected)
                raise
        else:
            with (guard.open_new(temporary) if guard is not None else temporary.open("xb")) as sink:
                owned = os.fstat(sink.fileno())
                with sparse_file_sink(sink, guard) as output:
                    measured = stream_artifact_file(source, output, expected=expected)
        if mode is None and source_path is not None:
            shutil.copystat(source_path, temporary)
        with guard.destination() if guard is not None else nullcontext():
            if mode is not None:
                os.chmod(temporary, mode)  # a clone carries the source's mode; the clone seam set its own times
            if guard is not None:
                guard.check()
            if exclusive and sys.platform == "win32" and not temporary.stat().st_mode & stat.S_IWRITE:
                # A hard link shares the read-only attribute. Use no-replace rename so cleanup needn't change it.
                rename_exclusive(temporary, destination)
            elif not exclusive or publish_exclusive(temporary, destination):
                temporary.replace(destination)
        return measured
    except BaseException:
        failed = True
        raise
    finally:
        unlink_owned_temp(temporary, owned, failed=failed)
