"""Lossless filesystem storage for artifacts. Clone-on-copy gives a new inode sharing blocks where it
can give one (macOS APFS ``clonefile(2)``, Linux ``FICLONE`` on Btrfs and reflink-enabled XFS); any
other platform, filesystem or volume boundary answers ``False`` and the caller streams a copy as before.
Never a hard link: an in-place write to the source would change the stored result, while a clone
diverges at the first write to either side. ``clone_bytes`` stands in for a streamed write (bytes alone, its
caller verifies them; ``private_clones`` until then). ``clone_or_copy2`` is ``shutil.copy2`` over it, for a folder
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
import time
import zlib
from typing import Any, Callable, Optional

from ouroboros.temp_sweep import atomic_temp_path as temporary_sibling, is_atomic_temp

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
_XATTR_NOFOLLOW = 0x0001  # <sys/xattr.h>
_PROVENANCE = b"com.apple.provenance"  # the system's own mark on what a process writes, a streamed copy included
_UF_SETTABLE = 0x0000FFFF  # <sys/stat.h>: the flags a file's owner may change (hidden, tracked, no-dump...)
_ACL_TYPE_EXTENDED = 0x00000100  # <sys/acl.h>: the macOS ACL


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


def clone_supported() -> bool:
    """Whether ``clone_bytes`` clones here and a capture clones an unchanged source (``private_clones``): macOS, where
    APFS ``clonefile`` clones a file by name, never opening it, and Linux, where ``FICLONE`` reads a descriptor of the
    source, so a capture's helper process opens it (``_FirstClones``); a source's entry is checked through its held
    folder (``confined_files``). Windows holds none: there a caller streams its copy without opening, statting or
    staging anything for a clone."""
    from ouroboros.confined_files import POSIX_CONFINED

    return POSIX_CONFINED and (sys.platform == "darwin" or sys.platform.startswith("linux"))


def clone_bytes(source: pathlib.Path, destination: pathlib.Path, mode: int) -> bool:
    """DESTINATION (which must not exist) as a clone of SOURCE's bytes alone, as a streamed write there leaves them:
    permission bits MODE, its own times, the ACL its folder passes on (no ``CLONE_ACL``), and none of SOURCE's
    extended attributes, its resource fork included, or of the flags a file's owner sets, such as hidden (macOS keeps
    ``com.apple.provenance``, the system's mark on what this process writes; a compressed file keeps its flag and its
    own storage, which is never listed, so its data stays whole). ``False``, with nothing left at DESTINATION, where
    ``clone_supported`` says no, ``clone_file`` cannot clone or an attribute or flag will not go; for a SOURCE whose
    entry in its held folder (read never through a link) is no regular file, is evicted (a read would download it)
    or has a name ending in ``-shm``, which may be a WAL index (telling one, ``store.is_wal_index``, reads its
    sibling's header); and for a clone that is no regular file, is evicted or holds a SQLite database: these
    stream. On macOS SOURCE itself is never opened here, so no descriptor of a store file is closed under its locks
    (sqlite.org howtocorrupt §2.2), a live WAL index reached by another name (a hard link) included: ``clonefile``
    clones it by name, and every check of its bytes reads the clone, a new file no connection of this process holds
    (``_plain_clone``). Linux ``FICLONE`` opens SOURCE here, so there SOURCE is a file this process made (a capture's
    private clone): a folder's file is cloned in the capture's helper process (``private_clones``).
    ``artifacts.copy_artifact_file`` keeps a source's metadata, as a copy of its callers' own files should; this
    stands for an engine's stream of a run's file, so the clone and that stream leave the same file."""
    from ouroboros.confined_files import ConfinedDirectory

    if not clone_supported():
        return False
    source = pathlib.Path(source)
    try:
        with ConfinedDirectory(source.parent, search_only=True) as folder:
            info = os.stat(source.name, dir_fd=folder.handle, follow_symlinks=False)
        if (not stat.S_ISREG(info.st_mode) or getattr(info, "st_flags", 0) & _SF_DATALESS
                or source.name[-4:].casefold() == "-shm" or not clone_file(source, destination)):
            return False
    except OSError:
        return False
    try:
        os.chmod(destination, mode)  # first: a macOS clone is born with SOURCE's mode
        if not _plain_clone(destination):
            raise OSError("the clone is no regular file's bytes, or a SQLite database's")
        if sys.platform == "darwin":
            _drop_extended_attributes(destination)
            flags = getattr(os.lstat(destination), "st_flags", 0)  # clonefile copies them; a streamed write has none
            if flags & _UF_SETTABLE & ~stat.UF_COMPRESSED:
                os.lchflags(destination, (flags & ~_UF_SETTABLE) | (flags & stat.UF_COMPRESSED))
    except OSError:
        destination.unlink(missing_ok=True)
        return False
    return True


def _plain_clone(path: pathlib.Path) -> bool:
    """Whether the clone at PATH is a regular file, not evicted, that holds no SQLite database. Opened non-blocking and
    never through a link; it is a file this process made, so closing its descriptor releases no store's lock."""
    reader = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(reader)
        return (stat.S_ISREG(info.st_mode) and not getattr(info, "st_flags", 0) & _SF_DATALESS
                and os.pread(reader, 16, 0) != b"SQLite format 3\x00")
    finally:
        os.close(reader)


def clone_privately(source: pathlib.Path, destination: pathlib.Path) -> bool:
    """macOS: ``clone_bytes`` at mode 0600 with no access-control entry in force, for bytes not yet verified (a
    capture's first clone, ``private_clones``); ``False`` elsewhere and where DESTINATION's folder carries an ACL (a
    clone made there inherits its entries, a mode leaves them in force). Until it returns, the clone has SOURCE's
    mode: only a folder no other user may enter keeps those bytes from them at birth."""
    try:
        if sys.platform != "darwin" or _carries_acl(destination.parent):
            return False
    except OSError:
        return False
    return clone_bytes(source, destination, 0o600)


# Linux FICLONE refusals that hold for every file between the same two devices: the filesystem cannot clone, or not
# across them. A capture asks its helper no more between those devices; any other refusal is that file's own.
_CLONE_UNSUPPORTED = frozenset({errno.EOPNOTSUPP, errno.ENOTSUP, errno.EXDEV, errno.ENOTTY, errno.ENOSYS})
# The capture helper's program (``_FirstClones``), run ``-I -S``: standard library only, so that process imports no part
# of Ouroboros and holds no store or lock. A request line is a source's and its clone's names as hex of their bytes;
# the source is opened non-blocking and never through a link, the clone made 0600 under a new name. The answer is 0 for
# a clone or the refusal's errno, and a refused clone is removed. EOF on its input ends it.
_CLONE_WORKER = rf"""
import errno, fcntl, os, stat, sys
for line in sys.stdin.buffer:
    source, clone = (bytes.fromhex(part.decode("ascii")) for part in line.split())
    try:
        reader = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            code = 0 if stat.S_ISREG(os.fstat(reader).st_mode) else errno.EINVAL
            if not code:
                writer = os.open(clone, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
                try:
                    fcntl.ioctl(writer, {_FICLONE}, reader)
                except OSError as exc:
                    code = exc.errno or errno.EIO
                finally:
                    os.close(writer)
                if code:
                    os.unlink(clone)
        finally:
            os.close(reader)
    except OSError as exc:
        code = exc.errno or errno.EIO
    sys.stdout.buffer.write(b"%d\n" % code)
    sys.stdout.buffer.flush()
"""


@contextlib.contextmanager
def private_clones():
    """A capture's first clones for its context, a callable with ``clone_privately``'s contract: None where none is
    made (``clone_supported``); ``clone_privately`` on macOS; on Linux ``_FirstClones``, whose helper the context
    ends. A call that raises may leave that helper writing into DESTINATION's folder, which its caller then keeps."""
    if not clone_supported():
        yield None
    elif sys.platform == "darwin":
        yield clone_privately
    else:
        first = _FirstClones()
        try:
            yield first
        finally:
            first.end()


class _FirstClones:
    """Linux: a capture's first clones, made in one helper process (``_CLONE_WORKER``) started at the first request and
    ended with the capture. ``FICLONE`` reads a descriptor of its source, and closing a descriptor of a file drops every
    POSIX lock this process holds on it: a folder's file may be another name of a live WAL index whose read marks a
    connection here holds (a hard link, a bind mount; sqlite.org howtocorrupt §2.2), so this process never opens one.
    It reads only the source entry's device and checks the clone, a file the helper made (``_plain_clone``). A
    ``-shm`` name is never asked, nor two devices after a refusal that holds for every file between them
    (``_CLONE_UNSUPPORTED``). No answer within ``ARTIFACT_CLONE_REPLY_SEC`` of a request (its write to a helper that
    does not read included), an exit or a failed start ends the helper, killed and then waited for with no bound
    before its clone is removed (an end that fails raises, and the capture's context ends it again); the rest of the
    capture streams."""

    def __init__(self):
        self.process, self.failed, self.unsupported = None, False, set()

    def __call__(self, source: pathlib.Path, destination: pathlib.Path) -> bool:
        source, destination = pathlib.Path(source), pathlib.Path(destination)
        if self.failed or source.name[-4:].casefold() == "-shm":
            return False
        try:
            devices = (os.lstat(source).st_dev, os.lstat(destination.parent).st_dev)
        except OSError:
            return False
        if devices in self.unsupported:
            return False
        try:
            answer = self._ask(source, destination)
        except BaseException as exc:
            self.failed = True
            self.end()  # first: the helper may still write into DESTINATION until its end
            if not isinstance(exc, Exception):
                raise
            answer = None
        if answer in _CLONE_UNSUPPORTED:
            self.unsupported.add(devices)
        if answer == 0:
            try:
                os.chmod(destination, 0o600)  # exactly, whatever this process's umask left of the helper's 0600
                if _plain_clone(destination):
                    return True
            except OSError:
                pass
        with contextlib.suppress(OSError):  # the helper is past this request or ended
            destination.unlink(missing_ok=True)
        return False

    def _ask(self, source: pathlib.Path, destination: pathlib.Path) -> int:
        import selectors

        from ouroboros.runtime_limits import ARTIFACT_CLONE_REPLY_SEC

        if self.process is None:
            if getattr(sys, "frozen", False):  # a frozen launcher's executable is no Python (launcher_bootstrap)
                raise OSError("no interpreter for the clone helper")
            self.process = subprocess.Popen([sys.executable, "-I", "-S", "-c", _CLONE_WORKER], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            os.set_blocking(self.process.stdin.fileno(), False)  # a request longer than its pipe waits within the bound
        request = b"%s %s\n" % tuple(os.fsencode(path).hex().encode() for path in (source, destination))
        answer, deadline = b"", time.monotonic() + ARTIFACT_CLONE_REPLY_SEC
        with selectors.DefaultSelector() as channel:  # one bound for request and answer; no FD_SETSIZE ceiling
            channel.register(self.process.stdin, selectors.EVENT_WRITE)
            channel.register(self.process.stdout, selectors.EVENT_READ)
            while not answer.endswith(b"\n"):
                ready = channel.select(max(0.0, deadline - time.monotonic()))
                if not ready:
                    raise TimeoutError("the clone helper gave no answer in time")
                for key, _events in ready:
                    if key.fileobj is self.process.stdin:  # a write that finds no room raises: the capture streams
                        request = request[os.write(key.fd, request):]
                        if not request:
                            channel.unregister(self.process.stdin)
                    elif chunk := os.read(key.fd, 16):
                        answer += chunk
                    else:
                        raise EOFError("the clone helper exited")
        return int(answer)

    def end(self) -> None:
        """Kill the helper, idle between requests or past an answer, and wait for its end with no bound; it is
        forgotten only once ended, so an interrupted wait is waited for again at the capture's end."""
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            process, self.process = self.process, None
            with contextlib.suppress(OSError):  # a request it never read
                process.stdin.close()
            process.stdout.close()


def _carries_acl(path: pathlib.Path) -> bool:
    """macOS: whether PATH carries an access-control list (``acl_get_link_np`` answers ENOENT for none)."""
    import ctypes
    import errno

    libc = ctypes.CDLL(None, use_errno=True)
    get_acl, free_acl = libc.acl_get_link_np, libc.acl_free
    get_acl.argtypes, get_acl.restype = (ctypes.c_char_p, ctypes.c_int), ctypes.c_void_p
    free_acl.argtypes = (ctypes.c_void_p,)
    acl = get_acl(os.fsencode(path), _ACL_TYPE_EXTENDED)
    if acl:
        free_acl(acl)
        return True
    if ctypes.get_errno() == errno.ENOENT:
        return False
    raise OSError(ctypes.get_errno(), "the folder's access-control list could not be read", str(path))


def _drop_extended_attributes(path: pathlib.Path) -> None:
    """macOS: remove every extended attribute ``listxattr`` names on PATH but ``com.apple.provenance``. Without
    ``XATTR_SHOWCOMPRESSION`` the listing leaves out a compressed file's ``com.apple.decmpfs`` and resource fork.
    A listing or a removal the system refuses raises."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    listxattr, removexattr = libc.listxattr, libc.removexattr
    listxattr.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int)
    listxattr.restype = ctypes.c_ssize_t
    removexattr.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    removexattr.restype = ctypes.c_int
    name = os.fsencode(path)
    size = listxattr(name, None, 0, _XATTR_NOFOLLOW)
    names = ctypes.create_string_buffer(max(size, 1))
    if size < 0 or (size and listxattr(name, names, size, _XATTR_NOFOLLOW) != size):
        raise OSError(ctypes.get_errno(), "the clone's extended attributes could not be listed", str(path))
    for attribute in names.raw[:size].split(b"\0"):
        if attribute and attribute != _PROVENANCE and removexattr(name, attribute, _XATTR_NOFOLLOW) != 0:
            raise OSError(ctypes.get_errno(), "an extended attribute of the clone would not go", str(path))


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
    from ouroboros.artifacts import stream_artifact_file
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

    from ouroboros.artifacts import stream_artifact_file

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
