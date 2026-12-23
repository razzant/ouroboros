"""Stdlib-only environment boundary for local pytest, preflight and UI servers.

May be loaded by file path before importing the package. These are disposable
filesystem defaults, not an OS sandbox. Tests can still explicitly select their
own synthetic roots. No dependency installation happens here.
"""
from __future__ import annotations

import ast
import os
import shutil
import sys
import tempfile
from pathlib import Path


class TestDiskSpaceError(RuntimeError):
    """A test launch cannot establish the requested available disk space."""


def require_test_disk_space(role: str, path: Path, minimum: int) -> None:
    """Check the filesystem serving an allocated test path, once."""
    if not minimum:
        return
    message = f"SAFE_TEST_DISK_SPACE {role} {path}: required {minimum} bytes"
    try:
        available = shutil.disk_usage(path).free
    except OSError as exc:
        raise TestDiskSpaceError(f"{message}, available unknown ({exc})") from exc
    if available < minimum:
        raise TestDiskSpaceError(f"{message}, available {available} bytes")


def _short_temp_platform() -> bool:
    return sys.platform == "darwin" or sys.platform.startswith("linux")


def default_temp_parent() -> Path:
    """A short root keeps nested multiprocessing sockets inside AF_UNIX's path limit (104 bytes
    on macOS, 108 on Linux): rooted in an inherited, already nested TMPDIR, a nested forkserver
    or manager address outgrew it (#2110). Other platforms keep their temporary directory.

    The former parent of a new top-level gate and launcher-less safe_test root, which now start from
    ``bulky_temp_parent()`` and fall back here; the parent of commit-admission roots and the slot ledger.
    New task-owned kept preflight containers have an ownership record; unrecorded roots still have only
    the OS's temp cleaners."""
    return Path("/tmp") if _short_temp_platform() else Path(tempfile.gettempdir())


def session_scratch_parent() -> Path:
    """Where a writable session's recorded scratch (``workspace_preflight._session_scratch``) lives:
    ``/var/tmp`` on macOS and Linux, four bytes longer than ``default_temp_parent()`` and still
    inside the socket bound (a nested ``w/`` layout binds at 97 of 104 bytes under
    ``/private/var/tmp``), outside the macOS ``/tmp`` cleaners and usually on disk where Linux keeps
    ``/tmp`` in memory (not always: a host may mount ``/var/tmp`` as tmpfs too, which ``disk_alternate``
    reads before a bulky gate goes there). Host release follows its holder, not age; system policy can
    still age ``/var/tmp`` (see PERSISTENCE).
    Other platforms keep their temporary directory."""
    return Path("/var/tmp") if _short_temp_platform() else Path(tempfile.gettempdir())


def temp_parents() -> tuple[Path, ...]:
    """The two short parents a test scratch container may sit under, resolved: ``default_temp_parent()`` and
    ``session_scratch_parent()``. A record is judged by this fixed pair, never by re-reading a mount (#5072)."""
    return tuple(dict.fromkeys(parent.resolve() for parent in (default_temp_parent(), session_scratch_parent())))


# Linux filesystems whose files live in memory, and local disk filesystems a bulky gate checkout may use instead.
MEMORY_FILESYSTEMS = frozenset({"tmpfs", "ramfs"})
DISK_FILESYSTEMS = frozenset({"ext2", "ext3", "ext4", "xfs", "btrfs", "f2fs", "bcachefs", "jfs", "reiserfs", "zfs"})
# The usual peak of one bulky run (PERSISTENCE "Outside the data root": 0.3-0.5 GiB): a disk alternate with less
# free for an unprivileged writer when it is chosen keeps the former parent. A reading, never a reservation.
BULKY_PEAK_BYTES = 1 << 29


def _mount_id(path) -> int:
    """The mount ID of the directory PATH opens to in this process (Linux ``/proc/self/fdinfo``'s ``mnt_id``):
    the mount that actually serves it, whatever a mount table's paths say about stacked or hidden mounts."""
    descriptor = os.open(path, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        with open(f"/proc/self/fdinfo/{descriptor}", encoding="ascii") as stream:
            return int(next(line.split()[1] for line in stream if line.startswith("mnt_id:")))
    finally:
        os.close(descriptor)


def mount_facts(mount_id: int, mountinfo: str):
    """``(fstype, options)`` of the mount MOUNT_ID in MOUNTINFO, the text of ``/proc/<pid>/mountinfo``: the line
    whose first field is that ID, its per-mount and superblock options joined (a bind of one filesystem may add
    ``ro`` or ``noexec`` of its own). None when no line parses with that ID."""
    for line in mountinfo.splitlines():
        fields = line.split(" ")
        try:
            dash = fields.index("-", 6)
            if int(fields[0]) == mount_id:
                return fields[dash + 1], frozenset(fields[5].split(",")) | frozenset(fields[dash + 3].split(","))
        except (ValueError, IndexError):
            continue
    return None


def disk_alternate(primary: Path, alternate: Path, mountinfo: str):
    """ALTERNATE when PRIMARY is served by a memory filesystem and ALTERNATE by a local disk one
    (``DISK_FILESYSTEMS``; overlay, network and unknown types are not judged), each judged by the mount its opened
    directory reports (``_mount_id``), mounted read-write without ``noexec``, a directory this process may write
    and enter, outside Git, short (its resolved path, in bytes, leaves the room ``SOCKET_LAYOUT`` needs below it:
    25 bytes on Linux; ``/var/tmp`` linked to a long path fails) and with ``BULKY_PEAK_BYTES`` free to an
    unprivileged writer (``statvfs``); else None (the caller keeps PRIMARY). Reads only; anything unknown is None."""
    try:
        primary, alternate = Path(os.path.realpath(primary)), Path(os.path.realpath(alternate))
        if len(os.fsencode(str(alternate))) > SUN_PATH - 1 - len(SOCKET_LAYOUT):
            return None
        held, other = mount_facts(_mount_id(primary), mountinfo), mount_facts(_mount_id(alternate), mountinfo)
        if held is None or other is None or held[0] not in MEMORY_FILESYSTEMS or other[0] not in DISK_FILESYSTEMS:
            return None
        if {"ro", "noexec"} & other[1] or not os.access(alternate, os.W_OK | os.X_OK):
            return None
        if git_ancestor(alternate) is not None:
            return None
        room = os.statvfs(alternate)
        if room.f_bavail * room.f_frsize < BULKY_PEAK_BYTES:
            return None
    except (OSError, ValueError, RuntimeError, AttributeError, StopIteration):  # no O_PATH, fdinfo or mnt_id
        return None
    return alternate


def bulky_temp_parent(*, mountinfo=None) -> Path:
    """Where NEW bulky test scratch goes: a top-level gate (``gate_root``) and a ``scripts/safe_test.py`` run without
    ``--temp-parent``. ``default_temp_parent()``, except on Linux when that is ``/tmp`` on a memory filesystem
    (tmpfs/ramfs) and ``session_scratch_parent()`` qualifies by ``disk_alternate`` as read from this process's
    ``/proc/self/mountinfo`` at the mount each opened directory reports (its own mount namespace, so a
    service's private ``/tmp`` counts, and a ``/var/tmp`` hidden under a later ``/var`` mount does not): then a gate's
    candidate checkout fills disk rather than the service's memory (#5072). Decided once per allocation
    (``bulky_temp_dir``); release names the issued path, and ``temp_parents()`` holds both. An outer owner
    (``OUROBOROS_TEST_TEMP_ROOT``), an explicit ``--temp-parent``, the slot ledger and the temp a process
    inherits are not this choice."""
    primary = default_temp_parent()
    if not sys.platform.startswith("linux") or primary != Path("/tmp"):
        return primary
    if mountinfo is None:
        try:
            with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as stream:
                mountinfo = stream.read()
        except OSError:
            return primary
    return disk_alternate(primary, session_scratch_parent(), mountinfo) or primary


def bulky_temp_dir(prefix: str, suffix: str = "", *, repo=None) -> Path:
    """A fresh ``mkdtemp`` for new bulky scratch under ``bulky_temp_parent()``, resolved. When that is the automatic
    disk alternate and its allocation fails (full, over quota: ``os.access`` cannot tell), the former viable
    ``default_temp_parent()``; only this allocation is retried, never a path a caller chose or a tree in use.
    ``repo`` (``scripts/safe_test.py``'s; a gate passes none) judges each parent before anything is made there
    (``disposable_parent_problem``): a refused bulky parent yields to the former, a refused former is never the
    fallback, both refused raise ``OSError``."""
    primary, chosen = default_temp_parent(), bulky_temp_parent()
    if repo is not None:
        if disposable_parent_problem(chosen, repo):
            chosen = primary
            if problem := disposable_parent_problem(primary, repo):
                raise OSError(f"the default temp parent {primary} {problem}")
        elif chosen != primary and disposable_parent_problem(primary, repo):
            primary = chosen  # never retry in a refused former parent
    try:
        made = tempfile.mkdtemp(prefix=prefix, suffix=suffix, dir=chosen)
    except OSError:
        if chosen == primary:
            raise
        made = tempfile.mkdtemp(prefix=prefix, suffix=suffix, dir=primary)
    return Path(made).resolve()  # a failure from here on is the caller's, with this one directory made


def git_ancestor(path: Path):
    """The nearest directory at or above ``path`` that Git would treat as a checkout.

    safe_test refuses a disposable parent with one; delegated-session facts name the same refusal."""
    for directory in (path, *path.parents):
        if (directory / ".git").exists():
            return directory
    return None


def disposable_parent_problem(parent, repo) -> str:
    """Why a disposable root may not be made under PARENT for the checkout at REPO, "" when it may: inside that
    checkout (a ``git`` started in the root walks up into the operator's source), or any enclosing Git working
    tree. Read before anything is made in PARENT, for each place a launcher may write (``scripts/safe_test.py``)."""
    parent, repo = Path(parent).resolve(), Path(repo).resolve()
    if parent == repo or repo in parent.parents:
        return "must be outside the repository working tree"
    ancestor = git_ancestor(parent)
    return f"must not be inside a Git working tree ({ancestor})" if ancestor is not None else ""


# A strict socket consumer (#4093) refuses a socket below any directory others may write, which ``/var/tmp`` is,
# sticky or not. A full in-place run's NEW scratch is therefore one unambiguously named child of the physical home,
# ``<home>/.obs-<8 chars>`` (``session_scratch_allocation.prepare_session_scratch``, made atomically 0700 by ``mkdtemp``, so no
# shared parent is ever published or judged), when the home qualifies (``private_scratch_problem``).
PRIVATE_SCRATCH_PREFIX = ".obs-"
SUN_PATH = 104 if sys.platform == "darwin" else 108  # AF_UNIX path bytes, the NUL included
# The deepest real nested manager socket below the home: ``/.obs-<8>/w`` (16 B), safe_test's ``/ob-<8>.noindex``
# (20 B, ``scripts/safe_test.py``), pytest's ``/p<8>/tmp`` (14 B, ``tests/conftest.py``), and CPython's
# ``/pymp-<8>/listener-<8>`` (32 B): 82 bytes total, so AF_UNIX's final bind limit (``SUN_PATH - 1``) leaves at most
# 21 bytes for the home on macOS (104) and 25 on Linux (108). Separately, CPython on macOS can enforce its own
# stricter ``TMPDIR`` check in ``multiprocessing`` and fall back to another temp dir below the raw AF_UNIX limit.
SOCKET_LAYOUT = "/.obs-12345678/w/ob-12345678.noindex/p12345678/tmp/pymp-12345678/listener-12345678"

# Known OS-managed path families a private home must not sit under: the shared temp cleaners
# (``/tmp``, systemd-tmpfiles ``/var/tmp``), the per-user runtime services (Linux ``/run``, with
# ``/run/user/<uid>`` under it; ``/var/run`` its usual physical alias) and macOS's per-user temp
# trees (``/var/folders``), plus the absolute folders this process's ``OS_TEMP_VARIABLES`` name. Judged
# component-wise on the given and symlink-resolved spelling of both sides, then by bounded directory
# identity (``st_dev``, ``st_ino``) across those already-selected existing roots and ancestors so a
# case-insensitive volume alias is also caught while distinct directories on case-sensitive volumes stay
# separate; ``/`` is never a family. The variables only veto a NEW placement: no record's release depends on
# them. There is no general mount/ACL judgment, and a home under some other site-local ephemeral mount is
# judged by its chain alone (a residual).
OS_EPHEMERAL_ROOTS = (Path("/tmp"), Path("/var/tmp"), Path("/run"), Path("/var/run"), Path("/var/folders"))
OS_TEMP_VARIABLES = ("TMPDIR", "TEMP", "TMP", "XDG_RUNTIME_DIR")


def ephemeral_ancestor(path) -> str:
    """Why PATH is, or sits under, a known OS-managed root (``OS_EPHEMERAL_ROOTS``) or an absolute folder this
    process's ``OS_TEMP_VARIABLES`` name, whether matched lexically (including symlink aliases) or by bounded
    directory identity (``st_dev``, ``st_ino``) among existing selected roots and ancestors (covering
    case-insensitive volume aliases without conflating distinct directories on case-sensitive volumes), else "":
    a private home there would be cleaned with the OS's own temp state. Reads only (containment by path
    components, never a string prefix: a ``/tmporary`` is no OS root); ordinary ``OSError`` on stat returns a
    refusal so callers keep shared fallback; nothing is created, made writable or promised here, and ``/`` is
    never a family."""
    try:
        named = [("the OS-managed root", root) for root in OS_EPHEMERAL_ROOTS]
        for variable in OS_TEMP_VARIABLES:
            value = os.environ.get(variable, "")
            if os.path.isabs(value):  # a relative or empty value names no folder to judge
                named.append((f"${variable}", Path(value)))
        resolved_named = [(label, root, Path(os.path.realpath(root))) for label, root in named]
        families = [(label, spelling) for label, root, resolved in resolved_named for spelling in (root, resolved)]
        spellings = (Path(path), Path(os.path.realpath(path)))
    except (OSError, RuntimeError, ValueError):  # a path that cannot even be resolved names no family
        return f"{path} cannot be resolved to judge its OS-managed family"
    for spelling in spellings:
        for label, root in families:
            if root != root.parent and (root == spelling or root in spelling.parents):
                return f"{spelling} is {'' if root == spelling else 'under '}{label} {root}"
    root_ids: dict[tuple[int, int], tuple[str, Path]] = {}
    for label, root, resolved in resolved_named:
        if root == root.parent or resolved == resolved.parent:
            continue
        try:
            info = os.stat(root)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            return f"{root} cannot be read ({type(exc).__name__})"
        if (info.st_mode & 0o170000) == 0o040000 and info.st_ino:
            root_ids.setdefault((info.st_dev, info.st_ino), (label, root))
    if root_ids:
        seen_dirs: set[Path] = set()
        for spelling in (spellings[0],) if spellings[0] == spellings[1] else spellings:
            for directory in (spelling, *spelling.parents):
                if directory == directory.parent or directory in seen_dirs:
                    continue
                seen_dirs.add(directory)
                try:
                    info = os.stat(directory)
                except (FileNotFoundError, NotADirectoryError):
                    continue
                except OSError as exc:
                    return f"{directory} cannot be read ({type(exc).__name__})"
                if (info.st_mode & 0o170000) == 0o040000 and (match := root_ids.get((info.st_dev, info.st_ino))):
                    label, root = match
                    return f"{spelling} is {'' if directory == spelling else 'under '}{label} {root}"
    return ""


def _own_uid() -> int:
    return os.geteuid() if hasattr(os, "geteuid") else -1  # a private home exists only where users have one


def private_scratch_home() -> Path | None:
    """The physical home (HOME honoured) on macOS and Linux, else None. A name only, never judged or made here."""
    home = os.path.expanduser("~") if _short_temp_platform() else ""
    try:
        return Path(home).resolve() if os.path.isabs(home) else None
    except (OSError, RuntimeError):
        return None


def unsafe_ancestor(path, *, absent_ok: bool = True) -> str:
    """Why an existing component from PATH up to ``/`` fails the POSIX owner/mode check for a private ancestor, nearest
    first, else "": each must be a real directory owned by root or this user with no group or other write bit (a
    sticky bit does not excuse). ACLs, mount options and effective access are not examined. A component that does not
    exist is skipped, a leaf not made yet, unless ABSENT_OK is False. Reads only."""
    for directory in (Path(path), *Path(path).parents):
        try:
            seen = os.lstat(directory)
        except FileNotFoundError:
            if absent_ok:
                continue
            return f"{directory} does not exist"
        except OSError as exc:
            return f"{directory} cannot be read ({type(exc).__name__})"
        if (seen.st_mode & 0o170000) != 0o040000 or seen.st_uid not in (0, _own_uid()) or seen.st_mode & 0o022:
            return f"{directory} is not a directory only root or you can write"
    return ""


def issued_scratch_problem(scratch) -> str:
    """Why the ISSUED SCRATCH (``<home>/.obs-<id>/w``) fails the POSIX owner/mode check now, else "": the chain from
    ``/`` through the scratch itself is read as it exists, its container and ``w`` included (``unsafe_ancestor``
    without an absent leaf). A missing, linked, foreign, group/other-writable or unreadable component is the
    problem; a read that failed claims nothing."""
    return f"{scratch} is not an absolute path" if not os.path.isabs(scratch) else unsafe_ancestor(scratch, absent_ok=False)


def private_scratch_problem(home) -> str:
    """Why a NEW private scratch may not be made under HOME, or "" when it may; reads only, nothing is created.
    (f) HOME round-trips strict UTF-8 (no surrogate-escaped filesystem bytes); (d) the deepest nested socket fits
    under AF_UNIX's limit, counted in BYTES; (e) no known OS-managed ephemeral family (``ephemeral_ancestor``);
    (a) no Git ancestor; (b) every existing component from HOME to ``/`` passes ``unsafe_ancestor``. A failed read
    of any is the problem, never an escaped error."""
    room = SUN_PATH - 1 - len(SOCKET_LAYOUT)
    if home is None or home == home.parent:
        return "no home directory"
    text = str(home)
    try:
        encoded = os.fsencode(text)
        if encoded != text.encode("utf-8") or encoded.decode("utf-8") != text:
            return "home path cannot round-trip strict UTF-8"
    except UnicodeError:
        return "home path cannot round-trip strict UTF-8"
    if (size := len(encoded)) > room:
        return f"{home} is {size} bytes, over the {room} a nested socket leaves"
    if problem := ephemeral_ancestor(home):
        return problem
    try:
        ancestor = git_ancestor(home)
    except OSError as exc:  # Python 3.10 ``Path.exists`` raises on an unreadable directory
        return f"{home} cannot be read ({type(exc).__name__})"
    if ancestor is not None:
        return f"{home} is inside the Git working tree {ancestor}"
    return unsafe_ancestor(home)


def settings_keys() -> set[str]:
    """Read the settings vocabulary without importing the settings runtime."""
    keys = set()
    for name in ("settings_defaults.py", "update_channels.py"):
        tree = ast.parse(Path(__file__).with_name(name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                keys.update(key.value for key in node.keys
                            if isinstance(key, ast.Constant) and isinstance(key.value, str)
                            and key.value.isupper())
    return keys


def scrub_environment(source, *, keep=()) -> dict[str, str]:
    """Drop owner configuration, credentials and process/import overrides.

    The caller names any test controls it wants to retain. Containment membership
    (OURO_PROC_CONTAINER_*) is deliberately inherited by every descendant.
    """
    projected = settings_keys()
    suffixes = ("_API_KEY", "_TOKEN", "_PASSWORD", "_CREDENTIALS", "_SECRET")
    prefixes = ("OUROBOROS_", "GH_", "GIT_", "PYTEST_", "PYTHON", "UV_", "PIP_")
    return {key: value for key, value in source.items()
            if key in keep or not (key.startswith(prefixes) or key.endswith(suffixes)
                                  or key in projected or key in {"NODE_OPTIONS", "VIRTUAL_ENV", "PLAYWRIGHT_NODEJS_PATH"})}


# Launch descriptors: launchd/XPC session ids, PyInstaller bootloader state and the
# shell's location/session bookkeeping. They change with every launch and configure
# nothing a test may rely on, so the hermetic gate neither passes nor fingerprints
# them (a durable test receipt must survive a Restart); every other key stays.
LAUNCH_ONLY_PREFIXES = ("XPC_", "_PYI_")
LAUNCH_ONLY_KEYS = frozenset({"PWD", "OLDPWD", "SHLVL", "_", "TERM_SESSION_ID", "SECURITYSESSIONID",
                              "LaunchInstanceID", "LAUNCHINSTANCEID"})


def without_launch_descriptors(env: dict) -> dict[str, str]:
    return {key: value for key, value in env.items()
            if key not in LAUNCH_ONLY_KEYS and not key.startswith(LAUNCH_ONLY_PREFIXES)}


# A disposable tree whose processes were not PROVEN gone keeps this file at its
# top. Every enclosing cleanup layer (candidate checkout, pytest session root,
# safe_test launcher) leaves the folder that contains one (``retained_folders``):
# retention is in place, so a surviving process never loses the directory it writes into.
RETENTION_MARKER = "OUROBOROS_RETAINED.txt"
SCRATCH_MARKER = "OUROBOROS_TEST_SCRATCH.txt"
SHARED_BY_THE_RUN = "shared test "  # opens the owner's line of what one session leaves for the next (tests/_worlds.py)
# Logical ownership is outside the workspace handed to a session or a top-level gate.
SCRATCH_CONTAINER_MARKER = ".ouroboros-scratch"
PREFLIGHT_OWNER_MARKER = ".ouroboros-preflight-owner.json"
SCRATCH_WORKSPACE = "w"


def new_scratch_identity(container) -> dict:
    """Identity issued only by a fresh allocator; never infer a nonce from an existing folder."""
    return {"schema_version": 2, "path": str(container), "nonce": os.urandom(16).hex()}


def write_scratch_marker(container, nonce) -> None:
    """Publish a new local allocation's marker, before any workspace is handed out."""
    _stage_scratch(Path(container), (nonce + "\n").encode("ascii"))


def _stage_scratch(container: Path, nonce: bytes | None = None, *, preflight_owner: bytes | None = None) -> dict | None:
    """Write the session marker, or issue a new gate's markers and workspace when no nonce was supplied."""
    gate = nonce is None
    undo = [container.rmdir] if gate else []  # Only a fresh, empty gate container may go.
    try:
        identity = new_scratch_identity(container) if gate else None
        if identity is not None:
            nonce = (identity["nonce"] + "\n").encode("ascii")
        markers = {container / SCRATCH_CONTAINER_MARKER: nonce}
        if gate:
            markers[container / PREFLIGHT_OWNER_MARKER] = preflight_owner or f'{{"pid": {os.getpid()}}}\n'.encode("utf-8")
        for marker, contents in markers.items():
            with marker.open("xb") as stream:
                undo.append(marker.unlink)  # A refused exclusive create owns no file to unlink.
                stream.write(contents)
                stream.flush()
                os.fsync(stream.fileno())
        if gate:
            (container / SCRATCH_WORKSPACE).mkdir()
    except OSError:
        for remove in reversed(undo):
            try:
                remove()
            except OSError:
                pass  # Best effort: preserve the original preparation error.
        raise
    return identity


# Explicit diagnostic destinations accepted by existing test producers. They
# carry output paths, not provider/configuration or test-selection authority.
DIAGNOSTIC_OUTPUT_KEYS = (
    "OUROBOROS_UI_EVIDENCE_DIR", "OUROBOROS_BROWSER_EVIDENCE_OUT",
    "OUROBOROS_UI_EVIDENCE_OUT", "HISTORY_UI_EVIDENCE_DIR",
    "OUROBOROS_UI_SCREENSHOT_DIR", "OUROBOROS_PUBLICATION_SCREENSHOTS", "OUROBOROS_CONTAINER_EVIDENCE",
    "OUROBOROS_UI_SHOTS", "OUROBOROS_UI_SMOKE_SHOT_DIR", "QUIZ_BROWSER_EVIDENCE",
)
# Where a run writes, not what it tests: never part of a reusable proof identity.
OUTPUT_LOCATION_KEYS = ("OUROBOROS_TEST_TEMP_ROOT", "OUROBOROS_TEST_EVIDENCE_ROOT", "OUROBOROS_TEST_DURATIONS",
                        *DIAGNOSTIC_OUTPUT_KEYS)


def declare_scratch(root, role: str, *, owner: str = "") -> None:
    """A fresh producer declares its tree disposable state it made: purpose, never liveness, deletion
    authority or a promise that the contents come back byte for byte.
    ``owner``: a one-line fact naming what it was made for (``copy_environments`` reads it)."""
    if role not in {"pytest-session", "pytest-basetemp", "body-process", "process-temp", "bytecode-prefix"}:
        raise ValueError(f"unknown test scratch role: {role}")
    with (Path(root) / SCRATCH_MARKER).open("x", encoding="utf-8") as stream:
        stream.write(role + "\n" + (owner.strip() + "\n" if owner else ""))


def retain_tree(root, reason: str) -> bool:
    """Mark ``root`` retained; False when the marker could not be written, or when a declaration above ``root`` whose
    metadata cannot be read kept this nested retention from being published to it."""
    try:
        with (Path(root) / RETENTION_MARKER).open("a", encoding="utf-8") as stream:
            stream.write(reason.rstrip() + "\n")
        # A quiescent body environment may have recorded an empty walk. Publish
        # this nested retention to its addressed declaration before returning: an
        # ordinary local declaration file only, a link's target another tree's (#5072).
        for parent in Path(root).resolve().parents:
            declaration = parent / SCRATCH_MARKER
            if not _declared_scratch(declaration):
                continue  # absent or a link: no declaration of this run's to touch
            try:
                os.utime(declaration, None)
            except FileNotFoundError:
                continue
    except OSError:
        return False  # an unreadable declaration too: not published, so never reported as published
    return True


def retention_markers(root) -> list[Path]:
    """Markers beneath ``root``, one ``os.walk`` that never goes through a link (``_linked``: a symlink, or a
    Windows junction, which ``os.walk`` would enter; its folders are another tree's). A subtree that cannot be
    walked, or a folder whose kind cannot be read, counts as one."""
    found: list[Path] = []
    for directory, dirs, files in os.walk(
            root, followlinks=False,
            onerror=lambda error: found.append(Path(error.filename or root))):
        if RETENTION_MARKER in files:
            found.append(Path(directory) / RETENTION_MARKER)
        entered = []
        for name in dirs:
            try:
                if not _linked(os.path.join(directory, name)):
                    entered.append(name)
            except OSError:
                found.append(Path(directory) / name)
        dirs[:] = entered
    return found


def marker_text(found) -> str:
    """What a marker says; a subtree that could not be walked has no words of its own."""
    try:
        return Path(found).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return "retention marker or unreadable subtree"


def _test_depth(root: Path, parts) -> int:
    """How many of PARTS (a folder's, below ROOT) name its test's folder: 3 in a declared pytest basetemp
    (``b<N>/t/<test>``), 4 in an xdist worker's own (``b<N>/t/popen-gw<K>/<test>``), else 1 (ROOT's direct child)."""
    try:
        declaration = root / parts[0] / SCRATCH_MARKER
        if not _declared_scratch(declaration):
            return 1  # a linked or unreadable declaration is not this tree's to read
        with declaration.open(encoding="utf-8") as stream:
            if stream.readline().strip() != "pytest-basetemp":
                return 1
    except (IndexError, OSError, UnicodeError):
        return 1
    return 4 if parts[2:3] and parts[2].startswith("popen-") else 3


def _kept_folder(root: Path, folder: Path) -> Path:
    """The folder retention at ``folder`` keeps: its test's folder in a declared pytest basetemp, else the direct
    child of ``root`` (``_test_depth``). Never deeper: a test's processes work anywhere in its folder."""
    parts = folder.relative_to(root).parts
    return root.joinpath(*parts[:_test_depth(root, parts)])


def _selected_children(folder, marker):
    """The test folders a child marker in FOLDER names, spelled from FOLDER as given, or None when it is not one
    readable narrow hold: each line a child line (``selected_child_reason``) whose name is one real folder there,
    never a link or a path. Any other line (ordinary text, an older format, a second kind of hold in the same
    marker) keeps the whole folder."""
    if marker is None:
        return None
    folder, children = Path(folder), set()
    for line in marker_text(marker).split("\n"):
        name, end, _destination = line[len(SELECTED_CHILD_REASON):].partition("/")
        if not line.startswith(SELECTED_CHILD_REASON) or not end or name in ("", ".", "..") or not name.isprintable():
            return None
        child = folder / name
        try:
            if child.parent != folder or _linked(child) or not os.path.isdir(child):
                return None
        except OSError:
            return None
        children.add(child)
    return children or None


def retained_folders(root) -> dict[Path, list[Path]]:
    """``{kept folder: [markers or unreadable subtrees]}`` beneath a run root: a marker keeps only its own
    folder (``_kept_folder``; a child marker in a basetemp keeps the test folders it names), and one at the top
    of ``root`` all of it (then ``root`` is a key)."""
    root, kept = Path(root), {}
    for found in retention_markers(root):
        marker = found if found.name == RETENTION_MARKER else None
        folder = found.parent if found.name == RETENTION_MARKER else found
        children = _selected_children(folder, marker)
        if children:
            for child in children:
                kept.setdefault(child, []).append(found)
        else:
            kept.setdefault(_kept_folder(root, folder), []).append(found)
    return kept


def kept_facts(kept) -> list[dict]:
    """``retained_folders`` as a record: each kept path with each marker's line for it, the one naming that folder
    in a child marker, else the first."""
    facts = []
    for folder, markers in kept.items():
        named = SELECTED_CHILD_REASON + folder.name + "/"
        facts.append({"path": str(folder), "reasons": [
            next((line for line in lines if line.startswith(named)), lines[0])
            for lines in (marker_text(found).split("\n") for found in markers)]})
    return facts


def release_except_retained(root, kept, remove, *, declared_only=False) -> list[str]:
    """Remove what ``root`` holds beyond ``kept`` (``retained_folders``); the removed paths.

    The caller proved its run's processes gone. ``remove`` takes a directory tree; links (``_linked``: a
    symlink or a Windows junction) go as links, never entered, never read for a declaration. ``declared_only``
    leaves direct children no scratch declaration names (``_declared_scratch``, an ordinary local file only):
    unknown command data, a link for a declaration among them, and a direct child that is only on the way to a
    deeper hold (what a hold beneath it protects gives no authority over its neighbours, #5072). The folders
    on the way to a kept one stay, declared as they were, a link among them as it is; inside a declared child
    the narrow release goes on. A declaration whose metadata cannot be read raises ``OSError`` there: an
    unconfirmed declaration is no permission to release, and the release stops."""
    released: list[str] = []
    passed = {parent for folder in kept for parent in folder.parents}

    def release(directory: Path, top: bool) -> None:
        for entry in list(os.scandir(directory)):
            path = Path(entry.path)
            if path in kept or entry.name in (SCRATCH_MARKER, RETENTION_MARKER):
                continue
            linked = _linked(path)
            is_dir = not linked and entry.is_dir(follow_symlinks=False)
            if top and declared_only and not (is_dir and _declared_scratch(path / SCRATCH_MARKER)):
                continue  # unknown command data or a linked declaration: nothing below it is this run's to release
            if path in passed:
                if is_dir:
                    release(path, False)
                continue
            if is_dir:
                remove(path)
            else:
                os.unlink(path)  # a file, or a link itself: where it leads is not this run's
            released.append(str(path))

    if Path(root) not in kept:
        release(Path(root), True)
    return released


def _retention_identity(path):
    try:
        seen = path.lstat()
        return [seen.st_dev, seen.st_ino, seen.st_mode, seen.st_size, seen.st_mtime_ns, seen.st_ctime_ns]
    except FileNotFoundError:
        return None
    except OSError:
        return "unreadable"


def scratch_retention(root, *, previous=None, classify=False) -> dict:
    """One walk per quiescent tree; later checks read only its recorded witness.

    A declaration states purpose, not absence of nested retained readers.
    Unclassified/changed trees stay retained until an unlocked classification;
    undeclared legacy trees and unreadable subtrees never certify deletion.
    """
    root = Path(root)
    observed = {"root": _retention_identity(root),
                "declaration": _retention_identity(root / SCRATCH_MARKER)}
    empty = {**observed, "marker": "", "identity": None, "retained": False}
    if observed["root"] is None:
        return empty
    marker = root / RETENTION_MARKER
    identity = _retention_identity(marker)
    if identity is not None:
        return {**observed, "marker": RETENTION_MARKER, "identity": identity, "retained": True}
    if isinstance(previous, dict) and all(previous.get(key) == value for key, value in observed.items()):
        relative = previous.get("marker")
        if isinstance(relative, str) and isinstance(previous.get("retained"), bool) and (
                not relative or previous.get("identity") is not None
                and _retention_identity(root / relative) == previous["identity"]):
            return previous
    try:
        declared = _declared_scratch(root / SCRATCH_MARKER)
    except OSError:
        declared = False  # unconfirmed: no permission to release, whatever a walk would find
    if (not classify or observed["root"] == "unreadable" or observed["declaration"] in (None, "unreadable")
            or root.is_symlink() or not root.is_dir() or not declared):
        return {**empty, "retained": True}
    markers = retention_markers(root)
    if not markers:
        return empty
    marker = markers[0]
    return {**observed, "marker": str(marker.relative_to(root)),
            "identity": _retention_identity(marker), "retained": True}


# The first words of a plain hold ``retain_selected_output`` writes: an explicit output's, not a process's; the
# destination follows as spelled, on one line (``one_line``).
SELECTED_OUTPUT_REASON = "explicit diagnostics remain inside scratch: "
# The first words of a child marker's line, a kind of its own before any spelled word: it sits in the folder holding
# a test's folder (its declared pytest basetemp, an undeclared one inside the run, or an outer test's basetemp
# outside the run) and names that one entry as the folder lists it, so healthy siblings still go
# (``selected_child_reason``). No plain hold, free text such as ``child=report`` or an older format reads as one; any
# other line, an unreadable marker or a name that is not one real folder there keeps the whole folder
# (``_selected_children``).
SELECTED_CHILD_REASON = "explicit diagnostics keep the test folder "


def one_line(text) -> str:
    """TEXT as one marker line: each character a reader could break a line at or choke on (``str.splitlines``'
    separators, NUL and other controls, a lone surrogate) written as its Python escape; a printable path, its
    backslashes included, is unchanged."""
    return "".join(char if char.isprintable() else repr(char)[1:-1] for char in str(text))


def selected_child_reason(child, destination) -> str:
    """A child marker's line: CHILD's name as its folder lists it (no folder name holds ``/``), then ``/ for`` and
    DESTINATION on one line. ``ValueError`` for a name no such line can carry."""
    name = Path(child).name
    if name in ("", ".", "..") or not name.isprintable():
        raise ValueError(f"no child marker names {name!r}")
    return f"{SELECTED_CHILD_REASON}{name}/ for {one_line(destination)}"


def _identity(path) -> tuple[int, int]:
    seen = os.stat(path)
    return seen.st_dev, seen.st_ino


def _within(place_id, folder: Path):
    """FOLDER's parts below the folder whose identity is PLACE_ID (``()`` for that folder itself), or None when
    neither it nor an ancestor is that folder. By identity, so every spelling of one folder is placed alike: another
    case on a case-insensitive volume, a linked ``/tmp``, a junction's ``\\\\?\\`` target."""
    for depth, place in enumerate((folder, *folder.parents)):
        if _identity(place) == place_id:
            return folder.parts[len(folder.parts) - depth:]
    return None


def _linked(path) -> bool:
    """Whether PATH, by its own lstat, is a link the OS follows by name: a symlink, or a Windows junction or other
    name-surrogate reparse point (``delegate_named_evidence._linked_stat``); a deduplicated or cloud file is the
    entry it is, and ``readlink`` refuses it. Absent: no link."""
    try:
        seen = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return _name_surrogate(seen)


def _name_surrogate(seen) -> bool:
    """Whether one ``os.lstat`` result SEEN is a link the OS follows by name, the one rule ``_linked`` and
    ``_declared_scratch`` share: a symlink, or a Windows junction or other name-surrogate reparse point
    (``delegate_named_evidence._linked_stat``); a deduplicated or cloud file is the entry it is."""
    return seen.st_mode & 0o170000 == 0o120000 or bool(  # S_IFLNK
        getattr(seen, "st_file_attributes", 0) & 0x400 and getattr(seen, "st_reparse_tag", 0) & 0x20000000)


def _declared_scratch(path) -> bool:
    """Whether PATH names one ordinary local scratch declaration (``SCRATCH_MARKER``) to read, count or update, by a
    single lstat of its own: an absent name, a link (``_linked``: a symlink, or a Windows junction, whose target is
    another tree's) and any other special point are no declaration of this tree's, and never permission to release
    (#5072). Metadata that cannot be read is no answer at all: the ``OSError`` reaches the caller, so
    ``retain_tree`` does not report a publication it could not make and no check reads an unreadable declaration
    as an absent one."""
    try:
        seen = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False  # absent: no such name here
    if _name_surrogate(seen):
        return False  # where it leads is another tree's
    return seen.st_mode & 0o170000 == 0o100000  # S_IFREG: one ordinary local file, and nothing else


def _walk(spelled: Path):
    """``(resolved, passed)`` for SPELLED as the OS reads it, a step at a time: each link read where it sits, a chain
    of them included, and each ``..`` from the folder it leaves (Windows has already collapsed those by name,
    ``retain_selected_output``). A component not there yet is read as written: nothing below it can be a link.
    ``passed``: those folders, which a reader of SPELLED needs besides where it ends. ``RuntimeError`` on a loop."""
    resolved, pending, passed, hops = Path(spelled.anchor), list(spelled.parts[1:]), [], 0
    while pending:
        name = pending.pop(0)
        if name in ("", "."):
            continue
        if name == "..":
            passed.append(resolved)
            resolved = resolved.parent
            continue
        step = resolved / name
        if not _linked(step):
            resolved = step
            continue
        hops += 1
        if hops > 40:
            raise RuntimeError(f"too many links on the way to {spelled}")
        passed.append(resolved)
        text = Path(os.readlink(step))
        resolved, pending = (Path(text.anchor), [*text.parts[1:], *pending]) if text.is_absolute() else (
            resolved, [*text.parts, *pending])
    return resolved, passed


def _entry(folder: Path, place_id):
    """FOLDER's own name for its one real directory whose identity is PLACE_ID, as FOLDER lists it; None for none,
    several, or a name no marker line can carry."""
    names = []
    with os.scandir(folder) as entries:
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False) and _identity(entry.path) == place_id:
                    names.append(entry.name)
            except FileNotFoundError:
                continue  # a sibling going meanwhile
    return names[0] if len(names) == 1 and names[0].isprintable() else None


def _selected_marks(root: Path, spelled: Path, active) -> dict:
    """``{folder: None, or the one entry it names}``: the markers ``retain_selected_output`` writes for SPELLED."""
    root_id = _identity(root)
    active_id = _identity(active) if active is not None else None
    away = active_id if active is not None and _within(root_id, active) is None else None
    end, passed = _walk(spelled)  # an existing destination is walked itself: a link there is read too
    report = _identity(end) if os.path.isdir(end) else None  # a report folder: all it holds goes with it
    if report == root_id:
        return {root: None}  # the run root itself selected
    marks = {}
    for index, folder in enumerate((end.parent, *passed)):  # first the folder holding what it reaches
        while not os.path.isdir(folder) and folder != folder.parent:
            folder = folder.parent
        if report is not None and _within(report, folder) is not None:
            continue
        parts = _within(root_id, folder)
        if parts is None:  # outside the run: only the outer test's folder, held from its basetemp
            if away is not None and active.parent not in marks and (
                    report == away or _within(away, folder) is not None):
                marks[active.parent] = _entry(active.parent, away)
            continue
        places = [root.joinpath(*parts[:depth]) for depth in range(1, len(parts) + 1)]
        if not parts or any(os.path.lexists(place / ".git") for place in places):
            return {root: None}  # ROOT itself, or a folder in a checkout below it (a gate's candidate)
        folder, named = places[-1], None
        if not index and report is not None and len(parts) == _test_depth(root, parts) - 1:
            named = _entry(folder, report)  # the report is a test's own folder: named, not the whole basetemp
        elif not index and active_id is not None and report == active_id:
            named = _entry(folder, active_id)  # ACTIVE itself, under a basetemp no declaration names
        marks[folder] = None if folder in marks else named  # a folder on the way keeps all it holds
    return marks


def retain_selected_output(root, destination, *, active="") -> tuple[str, ...]:
    """Keep an explicitly selected output DESTINATION (a report folder or file its producer writes later) that a
    reader of its spelling reaches through the run root ROOT, or through ACTIVE, the shared run's active test folder
    when it lies outside ROOT (an outer session's explicit ``--basetemp`` elsewhere,
    ``tests/_test_folders.shared_active_folder``); the folders marked, none when it enters neither. A marker goes
    into the folder holding what DESTINATION reaches (the nearest existing folder above it, or the folder of its
    target) and into each folder where the spelling's way takes a link or ``..`` (``_walk``), never into the report
    or anything in it; nothing is made at DESTINATION. In ROOT every layer that judges by what a folder holds then
    keeps it: a test's own folder when the report is in it, whatever its basetemp (its passed siblings still go at
    their teardown), else the direct child of ROOT holding it (``retained_folders``); an existing test folder that
    is the report is held from its declared basetemp by a child marker naming it (``selected_child_reason``), and
    from a basetemp inside ROOT that no declaration names when it is ACTIVE. ACTIVE, holding the report or being it,
    is held so from its own basetemp, never by a file inside it. Inside is judged by directory identity, so every
    spelling of a folder counts; links and ``..`` elsewhere hold nothing. ROOT itself, every sibling with it, when
    such a folder is ROOT or in a checkout below it (a gate's candidate), or when the way cannot be read; also for
    a folder that cannot take its marker. A plain reason starts with ``SELECTED_OUTPUT_REASON``, a child marker's
    with ``SELECTED_CHILD_REASON``, each with the destination on one line (``one_line``); a test that needs the
    report only until its end gives the session a run of its own (``owned_process_temp``), so nothing is kept.
    ``OSError`` when any holder can be marked neither itself nor through the root: success is told only when all
    are held."""
    root = Path(root).resolve()
    try:
        # Windows collapses ``..`` by name before it opens anything; POSIX takes each from the folder it reaches.
        spelled = Path(os.path.abspath(destination)) if os.name == "nt" else Path(destination).absolute()
        marks = _selected_marks(root, spelled, Path(active) if active else None)
    except (OSError, RuntimeError, ValueError):
        marks = {root: None}
    plain, marked, bare = SELECTED_OUTPUT_REASON + one_line(destination), set(), []
    for folder, named in sorted(marks.items()):
        reason = plain if named is None else selected_child_reason(folder / named, destination)
        if retain_tree(folder, reason):
            marked.add(folder)
        elif root in marked or retain_tree(root, plain):
            marked.add(root)
        else:
            bare.append(folder)
    if bare and root not in marked:
        raise OSError(f"cannot retain selected diagnostic destination: {sorted(bare)}")
    return tuple(str(folder) for folder in sorted(marked))


def retain_diagnostic_outputs(root, env, *, cwd=None) -> None:
    """An explicit output inside this owner's scratch keeps that tree, not a dangling path: the whole root, which
    holds every such key at once, because a gate's direct children include its candidate checkout, where no marker
    may go. A pytest session's own selected destination is narrower (``retain_selected_output``)."""
    root = Path(root).resolve()
    child_cwd = Path(cwd or Path.cwd())
    for key in DIAGNOSTIC_OUTPUT_KEYS:
        value = env.get(key)
        if value and (child_cwd / value).resolve().is_relative_to(root):
            if not retain_tree(root, f"explicit diagnostic destination inside scratch: {key}"):
                raise OSError(f"cannot retain selected diagnostic destination: {root}")
            return


def owned_process_temp():
    """A fresh declared temp for one real process tree, directly beneath the run's owner root.

    TMPDIR decides where a child's multiprocessing listens, and AF_UNIX caps that path (104 bytes on
    macOS, 108 on Linux; on macOS, CPython multiprocessing can also reject a long TMPDIR and fall back
    to another temp dir below the raw AF_UNIX bind limit). A case's descriptive tmp_path is too deep, so only its temp moves here: HOME, settings and
    data stay in the case. The owner OUROBOROS_TEST_TEMP_ROOT names (safe_test, the commit gate)
    releases it with its run once every process is proven gone, never at a case's stop or restart.
    An explicit long --temp-parent stays the caller's choice and fails where a socket does not fit.
    None without that owner: bare pytest's ambient temp is nobody's to vouch for.
    """
    owner = os.environ.get("OUROBOROS_TEST_TEMP_ROOT")
    if not owner:
        return None
    temp = Path(tempfile.mkdtemp(prefix="c", dir=owner))
    declare_scratch(temp, "process-temp")
    return temp


def gate_root(*, evidence=None, preflight_owner: bytes | None = None) -> Path:
    """One gate run's fresh root. A gate a test run starts lives beneath that run's owner, whose release
    covers what it leaves, and short: the deepest listener stays inside AF_UNIX's limit. A top-level
    gate has the same ``obs-*`` container and outside marker as session scratch; its per-run evidence
    carries the issued identity to ``test_evidence.finish_gate``, never a later read of an unknown folder.
    Debug retention holds the root before anything runs (a test's folder goes unless its root is held)."""
    if (root := owned_process_temp()) is not None:
        root = root.resolve()  # its outer owner already holds and releases the entire allocation
    else:  # its former parent as ever, whatever Git tree holds it; the disk alternate only outside Git (disk_alternate)
        container = bulky_temp_dir("obs-preflight-")
        identity = _stage_scratch(container, preflight_owner=preflight_owner)
        root = container / SCRATCH_WORKSPACE
        if evidence is not None:
            evidence["scratch_ownership"] = identity
    if os.environ.get("OUROBOROS_PREFLIGHT_KEEP") == "1":
        retain_tree(root, "explicit preflight debug retention")
    return root


def bundled_git_paths(env) -> dict[str, str]:
    """The app's macOS/Linux Git (``git-standalone``, ouroboros/git_selection.py) first on ``env``'s PATH looks for
    its helpers and templates under ``/`` unless told; scrubbing every ``GIT_*`` must not take those two away."""
    for folder in env.get("PATH", "").split(os.pathsep):
        git = Path(folder) / "git"
        if folder and git.is_file() and os.access(git, os.X_OK):  # the Git a bare ``git`` runs
            root = git.resolve().parent.parent
            if root.name != "git-standalone" or not (root / "libexec" / "git-core").is_dir():
                return {}  # the person's Git knows its own paths
            return {"GIT_EXEC_PATH": str(root / "libexec" / "git-core"),
                    "GIT_TEMPLATE_DIR": str(root / "share" / "git-core" / "templates")}
    return {}  # none, or Windows: MinGit finds its own tree


def isolated_environment(root: Path, repo: Path, *, source=None, keep=(), create=True,
                         process_temp=None) -> dict[str, str]:
    """Create all writable defaults beneath a caller-owned disposable directory.

    ``process_temp``, the caller's own (``owned_process_temp``), replaces only the temporary directories."""
    root, repo = Path(root).resolve(), Path(repo).resolve()
    temp = root / "tmp" if process_temp is None else Path(process_temp).resolve()
    env = scrub_environment(os.environ if source is None else source, keep=keep)
    paths = {
        "HOME": root / "home", "USERPROFILE": root / "home",
        "OUROBOROS_APP_ROOT": root / "app",
        "OUROBOROS_DATA_DIR": root / "data",
        "OUROBOROS_SUBAGENT_PROJECTS_ROOT": root / "projects",
        "OUROBOROS_SUBAGENT_WORKTREE_ROOT": root / "worktrees",
        "OUROBOROS_DELIVERABLES_ROOT": root / "Deliverables",
        "OUROBOROS_BENCH_RUNS_ROOT": root / "bench_runs",
        "PYTHONPYCACHEPREFIX": root / "pycache.noindex", "PYTHONUSERBASE": root / "userbase",
        "XDG_CACHE_HOME": root / "cache", "XDG_CONFIG_HOME": root / "config",
        "XDG_DATA_HOME": root / "xdg-data", "XDG_STATE_HOME": root / "xdg-state",
        "APPDATA": root / "config", "LOCALAPPDATA": root / "cache",
        "TMPDIR": temp, "TEMP": temp, "TMP": temp,
        # Chromium on macOS ignores TMPDIR for initial download staging.
        "MAC_CHROMIUM_TMPDIR": temp,
        "PYTEST_DEBUG_TEMPROOT": temp,
        "UV_CACHE_DIR": root / "cache" / "uv",
        "UV_PYTHON_INSTALL_DIR": root / "python",
        "PIP_CACHE_DIR": root / "cache" / "pip",
    }
    for key, path in paths.items():
        if create:
            path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update({
        "OUROBOROS_REPO_DIR": str(repo),
        "OUROBOROS_SETTINGS_PATH": str(root / "data" / "settings.json"),
        "OUROBOROS_PYTEST_ACTIVE": "1",
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        # No PYTHONUTF8 / PYTHONIOENCODING: forcing UTF-8 mode on every test and
        # commit-gate child would hide the cp1252 bugs Windows CI exists to catch.
        "LC_ALL": "C", "LANG": "C",
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_OPTIONAL_LOCKS": "0",
        # A git started in a process temp outside ``root`` stops there too.
        "GIT_CEILING_DIRECTORIES": os.pathsep.join(dict.fromkeys((str(root), str(temp.parent)))),
        "PIP_REQUIRE_VIRTUALENV": "true",
        **bundled_git_paths(env),
    })
    return env


EVIDENCE_POINTER = "OUROBOROS_TEST_EVIDENCE.txt"  # in a test owner's root from before its first process to its end
MANAGED_PACKAGES = "managed-packages"  # beneath a commit gate's root: the base of its copy of the managed packages


def active_managed_user_base(startup_site) -> str:
    """Recognize a gate copy using the caller's already initialized site, or None under isolated startup.

    The early environment helper never loads site or asks it to initialize a path. Only a real gate user site
    already on this process's import path can carry its base to an ordinary child.
    """
    if sys.flags.no_site or getattr(startup_site, "ENABLE_USER_SITE", None) is not True:
        return ""
    base, user_site = startup_site.USER_BASE, startup_site.USER_SITE
    if not isinstance(base, str) or not os.path.isabs(base) or os.path.basename(base) != MANAGED_PACKAGES:
        return ""
    if not isinstance(user_site, str) or not os.path.isabs(user_site):
        return ""
    physical = os.path.normcase(os.path.realpath(base)) == os.path.normcase(os.path.normpath(base))
    owned = os.path.isfile(os.path.join(os.path.dirname(base), EVIDENCE_POINTER))
    return base if physical and owned and os.path.abspath(user_site) in sys.path else ""
