"""Session scratch custody: who holds each recorded scratch directory, why, and since when.

A writable session's short scratch (``workspace_preflight._session_scratch``, an ``obs-*`` directory
under one of ``scratch_parents()``, or a full in-place run's ``.obs-*`` child of the physical home) is owned through one ownership record,
``session_scratch_owners/<key>/scratch.json``, kept beside its holder: a task's drive for the
scratch its snapshot or in-place starts reuse, a reviewer seat's home for the seat's own. The
holder's end releases the scratch, through the custody trash, whose remover deletes it off the
serving process; nothing scans the temp root, follows a link or sweeps by age. A scratch its
producer marked retained (``test_environment.RETENTION_MARKER``) keeps its record as a visible
hold, ``producer_retained``, in its own trash entry until the marker is gone; a kept service's
declared outputs there no complete capture consumed hold it the same way (``kept_service_capture_owed``),
and so does a finished child's own scratch while its parent line still waits on its result (``parent_hold``);
new records name an ``obs-*`` container with an ordinary nonce marker beside its empty ``w/`` workspace.
This module owns identity and shared directory checks (allocation: ``session_scratch_allocation``, called directly by ``workspace_preflight._session_scratch``); ``workspace_preflight`` serializes preparation and runs the
release over finished tasks (``release_finished_scratch``, on the server's copy-retirement pass).
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import stat
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros import work_domain
from ouroboros.test_environment import SCRATCH_CONTAINER_MARKER as SCRATCH_MARKER, SCRATCH_WORKSPACE

log = logging.getLogger(__name__)

# The hold a producer's retention marker puts on a scratch: the marker's own words are its example.
PRODUCER_RETAINED = "producer_retained"
# A real container whose nonce (or legacy device/inode) cannot be confirmed (``ScratchIdentityMismatch``).
IDENTITY_UNVERIFIED = "identity_unverified"
# A seat-keyed record (``review_session_preparation.seat_service_directories``) is held by its seat's copy.
SEAT_OPEN = "seat_open"
# A finished child's scratch while its recorded parent line lives without deciding its current result (``parent_hold``).
PARENT_DECISION_PENDING = "parent_decision_pending"
# Whether that parent line still lives could not be read: held, never presumed over.
PARENT_UNREADABLE = "parent_unreadable"
# A visible acceptance time alone is pending. The second field attests the intent was synced.
RELEASE_ACCEPTED = "release_accepted_at"
RELEASE_SYNCED = "release_synced"
OWNER_UNPROVEN = "owner_unproven"
# The holders a record may sit beside; ``trash`` and ``staging`` are the handoff on its way out.
HOLDERS = ("task", "seat", "trash", "staging")


def scratch_parents() -> Tuple[pathlib.Path, ...]:
    """The parents a recorded scratch may sit under: the session parent and the host's default
    temp parent that records made before ``session_scratch_parent`` existed still name."""
    from ouroboros.test_environment import temp_parents

    parents = list(temp_parents())
    try:  # a managed session's scratch is the work domain's, under its staging root (``workspace_preflight``)
        parents.append(pathlib.Path(work_domain.staging_path("scratch")))
    except work_domain.WorkDomainRefused:
        pass
    return tuple(dict.fromkeys(parents))


def _overlaps(path: pathlib.Path, execution: pathlib.Path) -> bool:
    return path == execution or path in execution.parents or execution in path.parents


class ScratchPlaceRefused(ValueError):
    """The place itself is unfit: a Git working tree, the execution tree, a link. The words name it and nothing else."""


def _owned_directory(base: Any, parts: Tuple[str, ...], execution: pathlib.Path) -> pathlib.Path:
    """``base``/``parts`` as real directories, each made empty when missing and never reached through
    a link, outside every Git working tree and apart from the execution tree, or ``ValueError``. An unfit
    place is refused before anything is made there, so a repeated call leaves nothing behind."""
    from ouroboros.test_environment import git_ancestor

    if not str(base or "").strip():
        raise ValueError("no host root to hold it")
    path = pathlib.Path(base).resolve()  # the host's own root is trusted; nothing below it may be a link
    for part in parts:
        if pathlib.Path(part).name != part or part in ("", ".", ".."):
            raise ValueError(f"unsafe folder name {part!r}")
    place = path.joinpath(*parts)
    if (ancestor := git_ancestor(place)) is not None:
        raise ScratchPlaceRefused(f"{place} is inside the Git working tree {ancestor}")
    if _overlaps(place, execution):
        raise ScratchPlaceRefused(f"{place} overlaps the execution tree {execution}")
    path.mkdir(parents=True, exist_ok=True)
    for part in parts:
        path = path / part
        try:
            os.mkdir(path)
        except FileExistsError:
            pass
        if not stat.S_ISDIR(os.lstat(path).st_mode):  # a link, even to a folder, is never granted
            raise ScratchPlaceRefused(f"{path} is not a real directory")
    return path


def work_session_scratch(execution: pathlib.Path) -> pathlib.Path:
    """A managed session's scratch (``workspace_preflight._session_scratch``): a new ``obs-*`` folder under
    ``<staging_root>/scratch``, made by the work domain itself (an existing name refuses, as ``mkdtemp`` would
    retry), apart from the execution tree."""
    import secrets

    parent = pathlib.Path(work_domain.staging_path("scratch"))
    work_domain.make_dirs(parent, mode=0o755)
    for _attempt in range(8):
        path = parent / f"obs-{secrets.token_hex(4)}"
        if _overlaps(path, execution):
            raise ValueError(f"{path} overlaps the execution tree {execution}")
        try:
            work_domain.make_dir(path, mode=0o755)
        except work_domain.WorkDomainUnsettled:
            raise  # an unconfirmed allocation is not an available name to retry
        except OSError:
            continue
        if work_domain.kind(path) != "dir":
            raise ValueError(f"{path} is not a real directory")
        return path
    raise OSError(f"no new session scratch could be made under {parent}")


def work_download_caches(execution: pathlib.Path) -> List[pathlib.Path]:
    """A managed session's shared download caches (``uv``, ``pip``, ``npm``) under the staging root's package
    downloads folder, made by the work domain: the service's own data root is never one the work engine is handed."""
    from ouroboros.workspace_preflight import _CACHE_VARIABLES, PACKAGE_DOWNLOADS_DIRNAME

    caches = []
    for name, _variable in _CACHE_VARIABLES:
        path = pathlib.Path(work_domain.staging_path(PACKAGE_DOWNLOADS_DIRNAME, name))
        if _overlaps(path, execution):
            raise ValueError(f"{path} overlaps the execution tree {execution}")
        work_domain.make_dirs(path)
        caches.append(path)
    return caches


class ScratchIdentityMismatch(ValueError):
    """A valid record names a real allowed container, but its identity cannot be confirmed.

    Legacy records compare device/inode; schema 2 requires its nonce marker, with no inode fallback.
    """

    def __init__(self, record: pathlib.Path, path: pathlib.Path, recorded: Any, found: Any, *, basis: str = "dev, ino"):
        self.record, self.path, self.recorded, self.found = record, path, recorded, found
        self.basis = basis
        kind = "" if basis == "dev, ino" else f"{basis} "
        super().__init__(f"{path} is not the recorded scratch directory: recorded {kind}identity {recorded}, found {found}"
                         f" ({record})")


def _scratch_record(record: pathlib.Path) -> Dict[str, Any]:
    if record.is_symlink():
        raise ValueError(f"{record} is not a real ownership record")
    try:
        return json.loads(record.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise OSError(f"scratch ownership record vanished before it was read: {record}") from None


def _marker_matches(path: pathlib.Path, nonce: str) -> str:
    """Empty when the regular nofollow marker contains exactly this nonce, else the observed problem.

    Both paths use existing confined opens: a work path descends from its mapping's anchor, never the
    link/permission fallback of ``work_domain.read_bytes``. Size and read are bounded to the marker's 33 bytes.
    """
    from ouroboros.confined_files import open_regular_file

    expected = (nonce + "\n").encode("ascii")
    marker = path / SCRATCH_MARKER
    try:
        with contextlib.ExitStack() as held:
            spelling = work_domain.work_spelling(marker)
            if spelling:
                directory, name = held.enter_context(work_domain._confined_parent(spelling))
                stream, seen = directory.open(name)
            else:
                stream, seen = open_regular_file(path, SCRATCH_MARKER)
            with stream:
                if seen.st_size != len(expected):
                    return "wrong size"
                return "" if stream.read(len(expected) + 1) == expected else "different nonce"
    except OSError as exc:
        return f"unreadable ({type(exc).__name__})"


def private_home_child(path: pathlib.Path) -> bool:
    """Exactly ``<current physical home>/.obs-<8 chars>`` as ``mkdtemp`` names it. The current home is read each time
    (a changed HOME holds the record), and ``/`` is never a parent a record may name."""
    from ouroboros.test_environment import PRIVATE_SCRATCH_PREFIX, private_scratch_home

    if re.fullmatch(re.escape(PRIVATE_SCRATCH_PREFIX) + "[a-z0-9_]{8}", path.name) is None:
        return False
    home = private_scratch_home()
    return home is not None and home != home.parent and path.parent == home


def _container_named(path: pathlib.Path, version: int) -> bool:
    """A home child (``private_home_child``) of schema 2 only, else an ``obs-*`` child of a fixed parent (any schema):
    a legacy device/inode record never names the home, and the home is no generic parent."""
    if version == 2 and private_home_child(path):  # first: an unrelated shared-parent lookup cannot obstruct it
        return True
    return path.parent in scratch_parents() and path.name.startswith("obs-")


def _recorded_scratch(record: pathlib.Path, row: Dict[str, Any]) -> pathlib.Path:
    if not isinstance(row["path"], str):
        raise ValueError(f"{record} records no scratch path")
    path = pathlib.Path(row["path"])
    version = row.get("schema_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError(f"{record} has an unknown scratch schema")
    recorded = row.get("nonce") if version == 2 else row["identity"]
    if version == 2:
        if not (isinstance(recorded, str) and len(recorded) == 32
                and all(part in "0123456789abcdef" for part in recorded)):
            raise ValueError(f"{record} records no scratch nonce")
    elif not (isinstance(recorded, list) and len(recorded) == 2 and all(type(part) is int for part in recorded)):
        raise ValueError(f"{record} records no scratch path and device/inode identity")
    if not _container_named(path, version):
        raise ValueError(f"{record} does not name a session scratch directory")
    seen = work_domain.lstat(path)  # a missing temporary directory is a gap, never silently re-created
    if not stat.S_ISDIR(seen.st_mode) or (version == 2 and getattr(seen, "st_file_attributes", 0) & 0x400):
        raise ValueError(f"{path} is not the recorded scratch directory")
    if version == 2:
        problem = _marker_matches(path, recorded)
        if problem:
            raise ScratchIdentityMismatch(record, path, recorded, problem, basis="marker")
    elif not _legacy_identity_matches(seen, recorded, parent_dev=work_domain.lstat(path.parent).st_dev):
        raise ScratchIdentityMismatch(record, path, recorded, [seen.st_dev, seen.st_ino])
    return path


def _legacy_identity_matches(
    seen: Any, recorded: List[int], *,
    windows: bool = os.name == "nt", darwin: bool = sys.platform == "darwin",
    parent_dev: Optional[int] = None,
) -> bool:
    """A schema-1 ``[st_dev, st_ino]``. Accepts Windows 32-bit serial widening and macOS APFS
    reboot minor-device shifts when ``st_ino``, ``parent.st_dev`` and major device match."""
    if [seen.st_dev, seen.st_ino] == recorded:
        return True
    if windows and [seen.st_dev & 0xFFFFFFFF, seen.st_ino] == [recorded[0] & 0xFFFFFFFF, recorded[1]]:
        return True
    major = getattr(os, "major", lambda dev: (dev >> 24) & 0xFF)
    return bool(
        darwin and parent_dev is not None and seen.st_ino == recorded[1]
        and seen.st_dev == parent_dev and major(seen.st_dev) == major(recorded[0])
    )


def recorded_scratch(record: pathlib.Path) -> pathlib.Path:
    """Read-only identity check returning the recorded container, never its granted workspace.

    Invalid records/paths raise ``ValueError``, unreadable records ``OSError``, a real container with
    unverified identity ``ScratchIdentityMismatch``. Only a missing container raises ``FileNotFoundError``:
    a missing/linked/special/oversized nonce marker never means the container is absent. No record or marker
    is repaired, touched or upgraded, even when a legacy record still matches.
    """
    return _recorded_scratch(record, _scratch_record(record))


def _workspace(container: pathlib.Path, mode: int = 0o777) -> pathlib.Path:
    """The empty workspace on allocation (MODE, less the umask), or the same real workspace on reuse; no link/junction is granted."""
    path = container / SCRATCH_WORKSPACE
    try:
        seen = work_domain.lstat(path)
    except FileNotFoundError:
        if work_domain.is_work(path):
            work_domain.make_dir(path)
        else:
            path.mkdir(mode=mode)
            if mode != 0o777:
                path.chmod(mode)  # the umask may only clear bits of a private mode; make it exact
        seen = work_domain.lstat(path)
    if not stat.S_ISDIR(seen.st_mode) or getattr(seen, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"{path} is not a real scratch workspace")
    return path


def identity_hold(record: pathlib.Path, exc: ScratchIdentityMismatch) -> Dict[str, Any]:
    """The ``identity_unverified`` hold on an unconfirmed marker or legacy device/inode: the scratch
    and its record stay as they are (another run may still use that directory), since the record's time.
    The example leads with what a bounded hold note must keep: the scratch, both identities, then the
    record's key (its holder entry is renamed by the handoff; ``scratch_records`` names the file)."""
    since = None
    with contextlib.suppress(OSError):
        since = record.lstat().st_mtime
    example = f"{exc.path} [{exc.basis}] {exc.recorded} != {exc.found}; record {record.parent.name}"
    return {"class": IDENTITY_UNVERIFIED, "example": example, "since": since,
            "recorded_identity": exc.recorded, "found_identity": exc.found}


def has_record(owner: pathlib.Path) -> bool:
    """Whether the ownership folder OWNER holds its ``scratch.json``. Only an absent one is an uncompleted
    preparation: one that cannot be looked at is ``OSError``, never absent (a forced removal of its folder
    would delete it unread)."""
    try:
        os.lstat(owner / "scratch.json")
    except FileNotFoundError:
        return False
    return True


def owner_records(holder: pathlib.Path) -> Iterator[pathlib.Path]:
    """The ownership folders of HOLDER (a drive or a seat home): each a real directory under its
    ``session_scratch_owners/``; a link anywhere in that layout, or an owner that is not a directory,
    is ``OSError`` (nothing is read through it). A folder without ``scratch.json`` is an uncompleted
    preparation and is skipped (``has_record``)."""
    from ouroboros.workspace_preflight import SESSION_SCRATCH_DIRNAME

    if holder.is_symlink():
        raise OSError(f"linked scratch ownership drive: {holder}")
    owners = holder / SESSION_SCRATCH_DIRNAME
    if owners.is_symlink():
        raise OSError(f"linked scratch ownership directory: {owners}")
    if not owners.is_dir():
        return
    for owner in sorted(owners.iterdir()):
        if owner.is_symlink() or not owner.is_dir():
            raise OSError(f"invalid scratch owner: {owner}")
        if has_record(owner):
            yield owner


def _nested_drives(drive: pathlib.Path) -> Iterator[pathlib.Path]:
    """The existing child layouts inside a drive (never arbitrary folders): ``task_drives/<id>`` and
    ``state/headless_tasks/<id>/data``, each a real directory reached through no link."""
    for relative, suffix in (("task_drives", ()), ("state/headless_tasks", ("data",))):
        children = drive / relative
        if (children.is_dir() and not children.is_symlink()
                and all(not parent.is_symlink() for parent in children.parents
                        if parent != drive and drive in parent.parents)):
            for child in sorted(children.iterdir()):
                nested = child.joinpath(*suffix)
                if child.is_dir() and not child.is_symlink() and nested.is_dir() and not nested.is_symlink():
                    yield nested


def retention_hold(path: pathlib.Path) -> Optional[Dict[str, Any]]:
    """The ``producer_retained`` hold on a scratch, or None: the first marker beneath it names the
    reason (its first line; an unreadable subtree counts as one), and when it was written."""
    from ouroboros.test_environment import RETENTION_MARKER, retention_markers

    if work_domain.is_work(path):  # walked by held descriptors, its marker read confined; an unlistable folder holds
        markers: List[pathlib.Path] = []
        for folder, _dirs, files in work_domain.walk(path, onerror=lambda exc: markers.append(pathlib.Path(exc.filename))):
            if RETENTION_MARKER in files:
                markers.append(pathlib.Path(folder) / RETENTION_MARKER)
    else:
        markers = retention_markers(path)
    if not markers:
        return None
    marker, reason, since = markers[0], "unreadable subtree", None
    with contextlib.suppress(OSError):
        since = work_domain.lstat(marker).st_mtime
    if work_domain.kind(marker) == "file":
        with contextlib.suppress(OSError, UnicodeError):
            reason = (work_domain.read_text(marker).strip().splitlines() or ["retained"])[0]
    return {"class": PRODUCER_RETAINED, "example": f"{path}: {reason}", "since": since}


def _capture_owed_hold(record: pathlib.Path, path: pathlib.Path, owed: Any) -> Optional[Dict[str, Any]]:
    """The ``kept_service_capture_owed`` hold on a scratch holding a kept launch's declared outputs no complete capture
    consumed, since its record's time, or None; ``owed`` is the pass's one selection (``owed_declarations``)."""
    from ouroboros.tools.kept_service_outputs import owed_output_hold

    why = owed_output_hold(None, path, owed=owed) if owed else ""
    if not why:
        return None
    since = None
    with contextlib.suppress(OSError):
        since = record.lstat().st_mtime
    return {"class": why, "example": f"{path}: a kept service's output capture or its receipt is pending", "since": since}


def scratch_capture_owed(owner: pathlib.Path, owed: Any) -> str:
    """Why the scratch OWNER's record names may not be released yet: ``kept_service_capture_owed`` while it holds a
    kept launch's uncaptured declared outputs, else ``""`` (an unreadable record names nothing here; the trash pass
    keeps it). ``owed``: the pass's one selection, so a pass over many records reads the declarations once."""
    if not owed:
        return ""
    try:
        path = str(json.loads((owner / "scratch.json").read_text(encoding="utf-8"))["path"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    from ouroboros.tools.kept_service_outputs import owed_output_hold

    return owed_output_hold(None, path, owed=owed)


def release_session_scratch(drive: pathlib.Path, *, owed: Any = (), task_id: str = "",
                            accept: Optional[Callable[[str, pathlib.Path], str]] = None) -> List[Dict[str, Any]]:
    """Release recorded scratch under retired DRIVE custody, including nested child layouts.
    ``task_custody.remove_custody_trash`` passes its ``owed`` selection to every trash entry, even single-record handoffs.
    Return visible holds with ``owner`` (record folder) and ``path``: kept outputs awaiting capture (``_capture_owed_hold``),
    producer markers (``retention_hold``, #2708), a task still held by ``accept(task, record)`` at release, or an
    unconfirmed container identity (``identity_hold`` keeps both the container and its markers untouched).
    Each held task-keyed row carries its holder's ``task_id`` (TASK_ID for DRIVE, the nested layout's own otherwise);
    seat-keyed rows omit it. The caller keeps held records while the others are released. Unreadable or malformed
    records, foreign, linked or non-directory paths and incomplete removal raise ``OSError``: the entry and pointer
    wait for the next pass. No temp-root scan, link following or independent sweeper."""
    from ouroboros.force_remove import force_rmtree
    from ouroboros.session_scratch_removal import remove_nonce_container
    from ouroboros.workspace_preflight import SEAT_SCRATCH_KEY_PREFIX

    retained: List[Dict[str, Any]] = []
    for owner in owner_records(drive):
        since = None
        record = owner / "scratch.json"
        keyed = {"task_id": task_id} if task_id and not owner.name.startswith(SEAT_SCRATCH_KEY_PREFIX) else {}
        try:
            row = _scratch_record(record)
            path = _recorded_scratch(record, row)
        except FileNotFoundError:  # a prior pass, or a person, already removed this scratch (never the record)
            continue
        except ScratchIdentityMismatch as exc:  # ownership unproven: kept, and so is its record, never deleted
            retained.append({**identity_hold(record, exc), **keyed, "owner": owner, "path": str(exc.path)})
            continue
        except (ValueError, KeyError, TypeError) as exc:
            raise OSError(f"invalid scratch ownership record: {record}") from exc
        hold = _capture_owed_hold(record, path, owed) or retention_hold(path)
        if hold is None and keyed and accept is not None:
            why = accept(task_id, record)
            if why:
                with contextlib.suppress(OSError):
                    since = record.lstat().st_mtime
                hold = {"class": why, "example": f"{path}: scratch release held ({why})",
                        "since": since}
        if hold is not None:
            retained.append({**hold, **keyed, "owner": owner, "path": str(path)})  # another's to keep: never deleted here
            continue
        if row.get("schema_version") == 2:
            remove_nonce_container(path, SCRATCH_MARKER, verify=lambda: _recorded_scratch(record, row))
        elif work_domain.is_work(path):
            work_domain.remove_tree(path)
        else:
            force_rmtree(path)
        if work_domain.lexists(path):
            raise OSError(f"session scratch removal incomplete: {path}")
    for nested in _nested_drives(drive):
        retained += release_session_scratch(nested, owed=owed, task_id=_layout_task(drive, nested), accept=accept)
    return retained


def _layout_task(drive: pathlib.Path, nested: pathlib.Path) -> str:
    """The task a nested child layout belongs to: ``task_drives/<id>`` or ``state/headless_tasks/<id>/data``."""
    return nested.name if nested.parent == drive / "task_drives" else nested.parent.name


def entry_task_id(name: str) -> str:
    """The task a custody trash or staging entry name carries: ``<id>+scratch-<token>`` (a released record's)
    or ``<id>-<token>`` (a moved drive's; a seat home's carries its home name instead)."""
    from ouroboros.workspace_preflight import _RELEASE_MARK

    return name.split(_RELEASE_MARK, 1)[0] if _RELEASE_MARK in name else name.rsplit("-", 1)[0]


def release_finalized(row: Dict[str, Any]) -> bool:
    return bool(row.get(RELEASE_ACCEPTED)) and row.get(RELEASE_SYNCED) is True


def release_trash_entry(data_root: Any, entry: pathlib.Path, *, owed: Any = None,
                        reads: Any = None, live: Any = None, members: Any = None) -> Tuple[bool, List[Dict[str, Any]]]:
    """Release the scratch one custody trash ENTRY's records name (its ``data/`` and nested layouts too) and
    hand each record whose scratch stays (owed a capture, a retention marker's, its parent line's, or an
    ``identity_unverified`` one: only its record file moves, never the scratch) to an entry of its own
    (``workspace_preflight._retire_record``; a task-keyed one's carries its own task) unless ENTRY is such
    a handoff already, which then stays: ``(stays, the retained rows)``. Every failure raises, so
    ``task_custody.remove_custody_trash`` keeps the entry and every record still in it; a failed handoff
    carries the retained rows (``retained``), whose scratch stands whether its record moved or not.
    ``owed``: the pass's one selection (``owed_declarations``); read here when the caller passes none. A
    child’s deletion is accepted through ``_accept_child_release`` before bytes go. READS, LIVE and
    MEMBERS share the pass’s queue snapshot and preliminary parent proofs; final checks are fresh.
    This runs in the maintenance child, without the supervisor’s maps."""
    from ouroboros.tools.kept_service_outputs import owed_declarations
    from ouroboros.workspace_preflight import _RELEASE_MARK, _retire_record

    selection = owed_declarations(data_root) if owed is None else owed

    reads, members, live = _trash_read_view(data_root, reads=reads, live=live, members=members)
    task_id, retained = entry_task_id(entry.name), []

    def accept(task: str, record: pathlib.Path) -> str:
        return _accept_child_release(data_root, task, record, live, reads=reads, members=members)

    if entry.is_dir() and not entry.is_symlink():
        retained = release_session_scratch(entry, owed=selection, task_id=task_id, accept=accept)
        if (entry / "data").is_dir() and not (entry / "data").is_symlink():
            retained += release_session_scratch(entry / "data", owed=selection, task_id=task_id, accept=accept)
    stays = bool(retained) and _RELEASE_MARK in entry.name
    try:
        for row in [] if stays else retained:
            from ouroboros.task_custody import task_custody_lock

            own = row.get("task_id") or task_id
            # Handoff keeps ownership: serialize relocation with Keep's refreshed inventory.
            lock = (task_custody_lock(data_root, own) if row.get("task_id") and child_parent(data_root, own)
                    else contextlib.nullcontext(True))
            with lock as locked:
                if not locked or not _retire_record(pathlib.Path(data_root), own, row["owner"]):
                    raise OSError(f"retained scratch record not handed on: {row['owner']}")
    except Exception as exc:
        exc.retained = retained  # an earlier record may already sit in its own entry, unseen by this pass
        raise
    return stays, retained


def release_seat_scratch(data_root: Any, task_id: str, home: pathlib.Path) -> Dict[str, Any]:
    """Hand the scratch records a seat home holds to the custody trash: the seat's copy is released
    (its run ended, on the seat's own proof), so the scratch it served is over too, whatever the
    seat's task is doing (#2706) and whether that task exists (#2707). Called under the seat lock
    by the two places that release the copy. ``{"released": [owners], "errors": [...]}``; a record
    whose handoff fails stays in the home and is released when the home is read again without its
    copy (``review_checking_prune``) or retires whole into the trash (``remove_custody_trash``)."""
    from ouroboros.workspace_preflight import SESSION_SCRATCH_DIRNAME, _retire_record

    root, report = pathlib.Path(data_root), {"released": [], "errors": []}
    try:
        owners = list(owner_records(home))
    except OSError as exc:
        report["errors"].append(f"{home.name}: {type(exc).__name__}: {exc}")
        return report
    for owner in owners:
        try:
            if _retire_record(root, task_id, owner):
                report["released"].append(str(owner))
        except OSError as exc:
            log.warning("Seat scratch record %s was not released", owner, exc_info=True)
            report["errors"].append(f"{owner}: {type(exc).__name__}: {exc}")
    with contextlib.suppress(OSError):
        (home / SESSION_SCRATCH_DIRNAME).rmdir()  # empty once every record went; a survivor keeps it
    return report


def seat_hold(data_root: Any, key: str) -> str:
    """Why a seat-keyed record (``seat-<home>``) still holds its scratch: ``seat_open`` while the
    seat's copy is present (a run may still execute there), ``""`` once the copy was released or
    the home is gone, the seat's own proof. Records made before seats held their own records sit in
    task drives and are judged this way by ``workspace_preflight.release_finished_scratch``."""
    from ouroboros.review_checking import _checking_area_present
    from ouroboros.unindexed import unindexed
    from ouroboros.workspace_preflight import SEAT_SCRATCH_KEY_PREFIX

    home = pathlib.Path(data_root) / "state" / "review_checkouts" / "seats" / key[len(SEAT_SCRATCH_KEY_PREFIX):]
    if not home.is_dir() or home.is_symlink():
        return ""
    return SEAT_OPEN if _checking_area_present(unindexed(home, "area")) else ""


def _run_hold(root: pathlib.Path, task_id: str, *, wait: bool = True) -> str:
    """One task's canonical run and pending-start facts; an unknown read is not closure."""
    from ouroboros.delegate_custody_current import task_snapshot
    from ouroboros.store import STORE_WAIT_SEC

    try:
        held = task_snapshot(root, task_id, wait_sec=STORE_WAIT_SEC if wait else 0)
        return "run_open" if held["pending"] or any(not run.settled for run in held["runs"].values()) else ""
    except Exception:
        return "custody_unreadable"


def task_hold(data_root: Any, task_id: str, live: Any) -> str:
    """Why a task still holds its snapshot or in-place scratch, ``""`` when it is proven over and no
    delegated run or pending start is open. The decision is ``subagent_worktrees._task_proven_over`` and
    ``_run_hold``; the typed word names which of their facts failed
    (the order they read them in): ``task_not_terminal``, ``task_live``, ``liveness_unknown``,
    ``store_busy`` (the probe met a contended store: this task's hold, never the pass's end),
    ``owner_processes_live``, ``run_open``, ``custody_unreadable``."""
    from ouroboros.body_candidate import _recorded_terminal
    from ouroboros.store import StoreBusy
    from ouroboros.subagent_worktrees import _task_proven_over

    root = pathlib.Path(data_root)
    if not _task_proven_over(task_id, root, live):
        if not _recorded_terminal(task_id, root):
            return "task_not_terminal"
        try:
            probe = live(task_id) if live is not None else None
        except StoreBusy:
            return "store_busy"
        return "task_live" if probe is True else "liveness_unknown" if probe is not False else "owner_processes_live"
    return _run_hold(root, task_id)


def snapshot_probe(data_root: Any, *, reads: Any) -> Callable[[str], Optional[bool]]:
    """A trash pass has no supervisor maps. Only a fresh published census proves absence."""
    from ouroboros.task_status import _snapshot_is_stale

    try:
        snapshot = reads.queue_snapshot(data_root)
        if snapshot.get("_snapshot_missing") or snapshot.get("_snapshot_invalid"):
            return lambda _task: None
        members = {str(row.get("id") or row.get("task_id") or (row.get("task") or {}).get("id") or "")
                   for lane in ("running", "pending") for row in snapshot.get(lane) or () if isinstance(row, dict)}
    except Exception:
        return lambda _task: None
    return lambda task: None if _snapshot_is_stale(snapshot) else task in members


def _trash_read_view(data_root: Any, *, reads: Any = None, live: Any = None,
                     members: Any = None) -> Tuple[Any, Any, Callable[[str], Optional[bool]]]:
    """A trash pass's one shared read view ``(reads, members, live)``; supplied parts stay as given."""
    from ouroboros.task_reads import TaskReads

    reads = reads if reads is not None else TaskReads(data_root)
    members = members if members is not None else {}
    return reads, members, live if live is not None else snapshot_probe(data_root, reads=reads)


def _line_member_open(root: pathlib.Path, member: str, live: Any, *, reads: Any = None,
                      check_processes: bool = True) -> str:
    """Why a line member is not over: terminal, local liveness and delegated custody must all close.

    Open task, process, run or pending start: ``parent_decision_pending``. Absent/unreadable row
    (including a verified successor not written yet), unknown liveness or unreadable custody: ``parent_unreadable``.
    The locked recheck uses the prior process proof but rereads custody without waiting for the store."""
    from ouroboros.body_candidate import _recorded_terminal
    from ouroboros.subagent_worktrees import _task_proven_over
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import FINAL_STATUSES, effective_task_result

    try:
        record = load_task_result(root, member, strict=True)
        if not record:
            return PARENT_UNREADABLE  # a recorded parent the store does not hold proves no end
        if live(member) is True:
            return PARENT_DECISION_PENDING  # a positive census already holds; no queue projection needed
        if effective_task_result(root, record, materialize_artifacts=False, reads=reads).get("status") not in FINAL_STATUSES:
            return PARENT_DECISION_PENDING
        over = _task_proven_over(member, root, live) if check_processes else False
        probe = False if over else live(member)
        if not check_processes and probe is False:
            over = _recorded_terminal(member, root)  # process closure was proved before custody
        if over:
            why = _run_hold(root, member, wait=check_processes)
            return {"": "", "run_open": PARENT_DECISION_PENDING, "custody_unreadable": PARENT_UNREADABLE}[why]
    except Exception:
        return PARENT_UNREADABLE
    return PARENT_UNREADABLE if probe is None else PARENT_DECISION_PENDING


def parent_hold(data_root: Any, task_id: str, live: Any, *, reads: Any = None,
                members: Any = None, basis: Optional[List[str]] = None, _check_processes: bool = True) -> str:
    """The full physical result supplies BASIS: its release decision or the closed parent line.
    If the decision is unreadable, the child's cancellation cannot substitute for it. Acceptance
    rechecks the same basis under custody locks, reusing process proofs without taking Q."""
    from ouroboros.task_results import load_task_result, validate_task_id
    from ouroboros.task_status import effective_task_result
    from ouroboros.tools.join_ledger import (
        _child_disposition_lineage, _child_disposition_state, _current_child_result_disposition,
    )

    root = pathlib.Path(data_root)
    try:
        validate_task_id(task_id)
    except ValueError:
        return ""  # not a task (a seat home's trash entry): nothing records a parent
    try:
        record = load_task_result(root, task_id, strict=True)
        parent = _child_disposition_lineage(record)[1] if record else ""
        if not parent or parent == task_id:
            return ""
        result = effective_task_result(root, record)
        exact = _current_child_result_disposition(result)
        if (exact or (not result.get("child_result_disposition_read_status")
                      and _child_disposition_state(result))) in ("integrated", "irrelevant", "cancelled"):
            physical = str(result.get("task_id") or result.get("id") or "")
            if not physical:
                return PARENT_UNREADABLE
            if basis is not None:
                basis.extend(("disposition", physical))
            return ""
    except Exception:
        return PARENT_UNREADABLE
    return line_hold(root, parent, live, reads=reads, members=members, basis=basis, check_processes=_check_processes)


def line_hold(data_root: Any, parent: str, live: Any, *, reads: Any = None, members: Any = None,
              basis: Optional[List[str]] = None, check_processes: bool = True) -> str:
    """Why PARENT's line is not over: the parent and every Continue successor must be proven over, delegated runs and
    pending starts included; unreadable holds. BASIS receives ``("line", *chain)``; MEMBERS keeps each member's answer
    for one pass. ``check_processes`` false: the recheck under custody, reusing the earlier process proofs."""
    from ouroboros.review_thread_retention import _continued_roots

    root = pathlib.Path(data_root)
    successors = _continued_roots(root, parent)
    if successors is None:
        return PARENT_UNREADABLE
    chain = [parent, *(name for name, _document in successors)]
    if basis is not None:
        basis.extend(("line", *chain))
    for member in chain:
        if members is not None and member in members:
            why = members[member]
        else:
            why = _line_member_open(root, member, live, reads=reads, check_processes=check_processes)
            if members is not None:
                members[member] = why
        if why:
            return why
    return ""


def child_parent(data_root: Any, task_id: str) -> str:
    """The recorded parent only, no status projection or inferred root; unreadable raises."""
    from ouroboros.task_results import load_task_result, validate_task_id
    from ouroboros.tools.join_ledger import _child_disposition_lineage

    try:
        validate_task_id(task_id)
    except ValueError:
        return ""
    row = load_task_result(data_root, task_id, strict=True)
    parent = _child_disposition_lineage(row)[1] if row else ""
    return parent if parent != task_id else ""


def _sync_release_record(record: pathlib.Path) -> None:
    """Sync a record rename, retrying a failed folder sync once. A lasting failure keeps the scratch.
    ``utils.fsync_folder`` defines the file-only durability limit where directory sync is unsupported."""
    from ouroboros.utils import fsync_folder

    for attempt in (0, 1):
        try:
            fsync_folder(record.parent)
            return
        except OSError:
            if attempt:
                raise


def _accept_child_release(root: Any, task: str, record: pathlib.Path, live: Any, *, reads: Any, members: Any) -> str:
    """End child ownership under the locks shared with Keep, dispositions and Continue. Handoff
    alone leaves it owned. Recheck the release basis under custody after the process census;
    if it changed, retry with the new locks next pass. A failed intent sync never skips that recheck.
    Once confirmed, the acceptance is irreversible; sync its record before off-lock deletion.
    Root and seat handoffs otherwise keep their own retirement contracts.
    """
    from ouroboros.owner_keep import is_kept
    from ouroboros.store import acquisition_budget
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.utils import atomic_write_json, utc_now_iso
    from ouroboros.workspace_preflight import handoff_owner_unproven

    try:
        row = _scratch_record(record)
        if handoff_owner_unproven(record, task):
            return OWNER_UNPROVEN
        if release_finalized(row):
            _sync_release_record(record)  # the proof's rename may not yet have reached disk
            return ""
        if not child_parent(root, task):
            return ""
        basis: List[str] = []
        why = parent_hold(root, task, live, reads=reads, members=members, basis=basis)
        if why:
            return why
        if not basis:
            return PARENT_UNREADABLE
        with acquisition_budget(0), contextlib.ExitStack() as held:
            for member in sorted({task, basis[-1]}):
                if not held.enter_context(task_custody_lock(root, member, timeout_sec=0)):
                    return "busy"
            if is_kept(root, task):
                return "owner_keep"
            current: List[str] = []
            why = parent_hold(root, task, live, basis=current, _check_processes=False)
            if why or current != basis:
                return why or PARENT_DECISION_PENDING
            intent = {**_scratch_record(record), RELEASE_ACCEPTED: utc_now_iso(), RELEASE_SYNCED: False}
            atomic_write_json(record, intent, fsync=True)
            _sync_release_record(record)
            atomic_write_json(record, {**intent, RELEASE_SYNCED: True}, fsync=True)
            _sync_release_record(record)  # neither rename can be lost before deletion starts
        return ""
    except Exception:
        return PARENT_UNREADABLE


def _iso(stamp: Optional[float]) -> str:
    return datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat(timespec="seconds") if stamp else ""


def aggregate_holds(rows: List[Tuple[str, str, Optional[float]]]) -> List[Dict[str, Any]]:
    """``[{class, count, example, since}]`` from ``(class, example, since_timestamp)`` rows, one per
    class in name order: the first example, cut to the engine's bound as ``maintenance_jobs.Holds`` cuts a
    note (a producer's marker line can be any length), and the earliest since (the engine's ``GcHold``
    shape, which the maintenance job rows, Storage and the mind's ``storage`` fact render alike)."""
    from ouroboros.maintenance_jobs import HOLD_EXAMPLE_CHARS

    holds: Dict[str, Dict[str, Any]] = {}
    for kind, example, since in rows:
        hold = holds.setdefault(kind, {"class": kind, "count": 0, "example": str(example or "")[:HOLD_EXAMPLE_CHARS],
                                       "since": since})
        hold["count"] += 1
        if since is not None and (hold["since"] is None or since < hold["since"]):
            hold["since"] = since
    return [{**hold, "since": _iso(hold["since"])} for _kind, hold in sorted(holds.items())]


def _handoff_holders(root: pathlib.Path) -> Iterator[Tuple[str, str, pathlib.Path]]:
    """Trash/staging records, including each nested drive's own task; unreadable listings raise."""
    from ouroboros.task_custody import _STAGING_DIR, _TRASH_DIR

    def drives(holder: pathlib.Path, task: str) -> Iterator[Tuple[str, pathlib.Path]]:
        yield task, holder
        for nested in _nested_drives(holder):
            yield from drives(nested, _layout_task(holder, nested))

    for kind, folder in (("trash", root / _TRASH_DIR), ("staging", root / _STAGING_DIR)):
        if folder.is_symlink() or not folder.is_dir():
            continue
        for entry in sorted(folder.iterdir()):
            if entry.is_dir() and not entry.is_symlink():
                for task, holder in drives(entry, entry_task_id(entry.name)):
                    yield kind, task, holder
                data = entry / "data"
                if data.is_dir() and not data.is_symlink():
                    for task, holder in drives(data, entry_task_id(entry.name)):
                        yield kind, task, holder


def child_handoff_records(root: pathlib.Path, task: str) -> Iterator[pathlib.Path]:
    """A child's handoffs for Keep, no seats or roots and no inferred ancestry.

    Read again under that child's custody lock: a handoff may move between inventory and Keep.
    Only a confirmed acceptance ends ownership; do not attribute a direct handoff by name alone.
    """
    from ouroboros.workspace_preflight import SEAT_SCRATCH_KEY_PREFIX, handoff_owner_unproven

    if not child_parent(root, task):
        return
    for _kind, own, holder in _handoff_holders(root):
        if own == task:
            for owner in owner_records(holder):
                record = owner / "scratch.json"
                if (not owner.name.startswith(SEAT_SCRATCH_KEY_PREFIX)
                        and not handoff_owner_unproven(record, task)):
                    yield record


def _holders(root: pathlib.Path) -> Iterator[Tuple[str, str, pathlib.Path]]:
    """``(holder kind, task id, drive or home)`` for every place a record may sit, through no link."""
    def listing(folder: pathlib.Path) -> List[pathlib.Path]:
        try:
            return sorted(entry for entry in folder.iterdir() if entry.is_dir() and not entry.is_symlink()) \
                if folder.is_dir() and not folder.is_symlink() else []
        except OSError:
            return []

    for drive in listing(root / "task_drives"):
        yield "task", drive.name, drive
    for child in listing(root / "state" / "headless_tasks"):
        if (child / "data").is_dir() and not (child / "data").is_symlink():
            for drive in listing(child / "data" / "task_drives"):
                yield "task", drive.name, drive
    for home in listing(root / "state" / "review_checkouts" / "seats"):
        if not home.name.startswith("."):
            with contextlib.suppress(OSError, ValueError, AttributeError):
                marker = json.loads((home / "checking.json").read_text(encoding="utf-8"))
                yield "seat", str(marker.get("task_id") or ""), home
    with contextlib.suppress(OSError):
        yield from _handoff_holders(root)


def scratch_records(data_root: Any, live: Any = None, *, include_holds: bool = True) -> List[Dict[str, Any]]:
    """Every session scratch ownership record of the install, for Storage's ``session_scratch`` place:
    ``holder`` (one of ``HOLDERS``), ``task_id``, ``key``, ``record`` (the file), ``path`` (the scratch,
    validated as ``recorded_scratch`` does: ``valid`` False and ``problem`` when it names a foreign
    path, an unconfirmed identity or a link; ``missing`` when the container is gone), ``hold`` (the typed
    reason it is kept: ``task_hold`` then ``parent_hold`` words (all unaccepted trash/staging records:
    its parent hold and child Keep), ``owner_unproven`` (unbound handoff), ``seat_open``, ``owner_keep``, ``producer_retained``,
    ``identity_unverified`` with ``recorded_identity``/``found_identity``, never ``valid``, any holder;
    ``""`` when its release is due or under way) and ``since`` (ISO, the record's time, or the
    marker's for a producer hold). ``live`` is the supervisor's liveness probe; without one a task's
    liveness reads unknown. Records only, no temp-root scan; an unreadable holder or record is one row.
    ``include_holds=False`` validates paths for counting without reading holder/retention proofs."""
    from ouroboros.owner_keep import is_kept
    from ouroboros.task_reads import TaskReads
    from ouroboros.tools.kept_service_outputs import owed_declarations, owed_output_hold
    from ouroboros.workspace_preflight import SEAT_SCRATCH_KEY_PREFIX, handoff_owner_unproven

    root, rows, task_holds, queue, members = pathlib.Path(data_root), [], {}, [], {}
    reads = TaskReads(root)
    owed = owed_declarations(root) if include_holds else ()  # one read for every record of this view
    for kind, task_id, holder in _holders(root):
        try:
            owners = list(owner_records(holder))
        except OSError as exc:
            rows.append({"holder": kind, "task_id": task_id, "key": "", "record": str(holder), "path": "",
                         "valid": False, "missing": False, "problem": f"{type(exc).__name__}: {exc}",
                         "hold": "", "since": ""})
            continue
        for owner in owners:
            record, row = owner / "scratch.json", {"holder": kind, "task_id": task_id, "key": owner.name}
            row.update(record=str(record), path="", valid=True, missing=False, problem="", hold="")
            with contextlib.suppress(OSError):
                row["since"] = _iso(record.lstat().st_mtime)
            row.setdefault("since", "")
            try:
                path = recorded_scratch(record)
            except FileNotFoundError:
                row.update(missing=True)
                with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                    row["path"] = str(json.loads(record.read_text(encoding="utf-8"))["path"])
                rows.append(row)
                continue
            except ScratchIdentityMismatch as exc:  # never counted or offered: its ownership is unproven
                hold = identity_hold(record, exc)
                row.update(valid=False, problem=f"{type(exc).__name__}: {exc}", path=str(exc.path), hold=hold["class"],
                           example=hold["example"], recorded_identity=exc.recorded, found_identity=exc.found)
                rows.append(row)
                continue
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row.update(valid=False, problem=f"{type(exc).__name__}: {exc}")
                rows.append(row)
                continue
            row["path"] = str(path)
            if not include_holds:
                rows.append(row)
                continue
            hold = retention_hold(path) if kind in ("trash", "staging") else None
            if hold is not None:
                row.update(hold=hold["class"], since=_iso(hold["since"]) or row["since"], example=hold["example"])
            elif kind == "seat":
                row["hold"] = seat_hold(root, owner.name)
            elif kind == "task":
                if owner.name.startswith(SEAT_SCRATCH_KEY_PREFIX):
                    row["hold"] = seat_hold(root, owner.name)
                else:
                    if task_id not in task_holds:
                        task_holds[task_id] = task_hold(root, task_id, live) or parent_hold(
                            root, task_id, live, reads=reads, members=members)
                    row["hold"] = task_holds[task_id]
            elif (kind in ("trash", "staging")
                  and not owner.name.startswith(SEAT_SCRATCH_KEY_PREFIX)):
                try:
                    recorded = _scratch_record(record)
                    if handoff_owner_unproven(record, task_id):
                        row["hold"] = OWNER_UNPROVEN
                    elif not release_finalized(recorded):
                        if ("trash", task_id) not in task_holds:
                            queue = queue or [snapshot_probe(root, reads=reads)]
                            task_holds[("trash", task_id)] = (
                                "owner_keep" if child_parent(root, task_id) and is_kept(root, task_id)
                                else parent_hold(root, task_id, queue[0], reads=reads, members=members))
                        row["hold"] = task_holds[("trash", task_id)]
                except Exception:
                    row["hold"] = PARENT_UNREADABLE
            if kind in ("task", "seat") and not row["hold"] and task_id and is_kept(root, task_id):
                row["hold"] = "owner_keep"
            if owed and not row["hold"]:
                row["hold"] = owed_output_hold(root, path, owed=owed)
            rows.append(row)
    return rows


__all__ = [
    "HOLDERS",
    "IDENTITY_UNVERIFIED",
    "OWNER_UNPROVEN",
    "PARENT_DECISION_PENDING",
    "PARENT_UNREADABLE",
    "PRODUCER_RETAINED",
    "ScratchIdentityMismatch",
    "SEAT_OPEN",
    "aggregate_holds",
    "entry_task_id",
    "child_parent",
    "child_handoff_records",
    "RELEASE_ACCEPTED",
    "has_record",
    "identity_hold",
    "owner_records",
    "parent_hold",
    "recorded_scratch",
    "release_finalized",
    "release_seat_scratch",
    "release_session_scratch",
    "release_trash_entry",
    "retention_hold",
    "scratch_capture_owed",
    "scratch_records",
    "seat_hold",
    "snapshot_probe",
    "task_hold",
]


def recorded_scratch_roots(data_root: Any) -> List[str]:
    """The scratch directories the install's records name and that exist, each once: the roots of the
    counted Storage place ``session_scratch`` (``storage.PLACES``). Records that are invalid or whose
    directory is gone name no root (``scratch_records`` reports them); no temp-root scan."""
    roots: List[str] = []
    for row in scratch_records(data_root, include_holds=False):
        if row["valid"] and not row["missing"] and row["path"] and row["path"] not in roots:
            roots.append(row["path"])
    return roots
