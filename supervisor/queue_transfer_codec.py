"""Canonical queue bytes, sealed receipts and stable file observations for both switch directions."""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ouroboros import queue_observation as observation
from ouroboros.confined_files import confined_directory, open_regular_file
from ouroboros.installation_stop import confirm_absent
from ouroboros.shared_values import SHARED_KEY, token_digest
from ouroboros.utils import file_identity, machine_json
from supervisor.work_stop_migration import FORMAT_KEY

_SNAPSHOT, _DISPATCH, _ALIVE = "queue_snapshot.json", "queue_dispatch.json", "queue.alive"
_INPUTS = (_SNAPSHOT, _ALIVE, _DISPATCH)


def _require(ok, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _encoded(value) -> bytes:
    """Type-sensitive comparison, including True vs 1, independent of object key order."""
    try:
        return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")
    except (TypeError, ValueError, RecursionError, OverflowError):
        raise ValueError("invalid queue transfer data") from None


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate queue key")
    return obj


def _number(text: str) -> float:
    value = float(text)
    _require(math.isfinite(value), "non-finite number")
    return value


def _object(raw: bytes) -> dict:
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_float=_number, parse_constant=_number)
        _require(isinstance(result, dict), "not an object")
        return result
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("unreadable queue transfer document") from None


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.strip() == value


def expand_snapshot(doc):
    """The table has one encoding throughout. Only 7.10 published the demand forecast."""
    _require(not observation.queue_form(doc) and "_queue_alive" not in doc, "invalid saved queue")
    _require((doc.get(FORMAT_KEY) == 2) == (SHARED_KEY in doc), "wrong queue reference grammar")
    if SHARED_KEY in doc:
        used = Counter(key for _, _, item in observation.shared_value_slots(doc) if (key := token_digest(item)))
        shared = doc[SHARED_KEY]
        _require(shared.keys() == used.keys(), "invalid shared queue references")
        for digest, value in shared.items():
            if "project_demand" in doc:
                # v7.10.0 queue_publication._digest sorted every nested object,
                # but _share_replicated kept the first value in its original order.
                text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                _require(used[digest] > 1 and isinstance(value, (str, list, dict))
                         and len(value if isinstance(value, str) else text) >= 1024, "invalid shared queue value")
            else:
                text = machine_json(value)
            _require(_digest(text.encode("utf-8")) == digest, "invalid shared queue address")
    observation.expand_shared(doc)
    _require(not observation._unaddressable_task(doc), "unaddressable saved task")


def _plain_dir(path: Path, *, private=False) -> tuple:
    info = path.lstat()
    _require(stat.S_ISDIR(info.st_mode) and not getattr(info, "st_reparse_tag", 0), "invalid queue directory")
    if private and os.name == "nt":
        from ouroboros.platform_tcp_owner import verify_windows_owned_path
        verify_windows_owned_path(path)
    elif private:
        _require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700, "unsafe queue packet mode")
    return info.st_dev, info.st_ino


def _revision(info: os.stat_result) -> tuple:
    # Compare lstat to lstat and fstat to fstat. Across them even the width of
    # the Windows volume serial can differ (CPython 3.12+).
    return (*file_identity(info), info.st_ctime_ns, info.st_mode, info.st_nlink, info.st_uid, info.st_gid)


@contextmanager
def _held(path: Path):
    """Keep the named file, or its absence, accountable until the whole observation ends."""
    try:
        entry = path.lstat()
    except FileNotFoundError:
        confirm_absent(path)
        yield None
        confirm_absent(path)
        return
    _require(stat.S_ISREG(entry.st_mode) and entry.st_nlink == 1, "invalid queue file identity")
    with confined_directory(path.parent.parent, (path.parent.name,), search_only=True) as directory:
        named = directory.identity(path.name)
        # This open also gives Windows' READ_CONTROL for owner and DACL verification.
        handle, info = open_regular_file(path.parent, path.name)
        with handle:
            _require(info.st_nlink == 1 and named == directory.identity(held=handle), "queue file replaced")
            yield handle, info, directory
            _require(_revision(info) == _revision(os.fstat(handle.fileno()))
                     and _revision(entry) == _revision(path.lstat()) and named == directory.identity(path.name),
                     "queue inputs changed during observation")


def _read(path: Path, *, private=False, batch: ExitStack | None = None, sync=False) -> tuple[bytes | None, dict | None]:
    """A single read or one of a bounded set whose names must still hold after the last read."""
    with ExitStack() as single:
        opened = (batch if batch is not None else single).enter_context(_held(path))
        if opened is None:
            return None, None
        handle, info, directory = opened
        mode = stat.S_IMODE(info.st_mode)
        if private:
            if os.name == "nt":
                from ouroboros.platform_tcp_owner import verify_windows_private_handle
                verify_windows_private_handle(handle.fileno())
            else:
                _require(info.st_uid == os.geteuid() and mode == 0o600, "unsafe queue copy mode")
        rights = {}
        if os.name == "nt":
            from ouroboros.platform_tcp_owner import windows_stored_file_security
            owner, dacl = windows_stored_file_security(handle.fileno())
            rights = {"owner": _digest(owner), "dacl": _digest(dacl) if dacl is not None else None}
        raw = handle.read()
        _require(len(raw) == info.st_size, "queue file changed during read")
        if sync:
            if os.name == "nt":  # FlushFileBuffers requires a write handle
                with path.open("r+b") as writable:
                    _require(directory.identity(held=handle) == directory.identity(held=writable), "queue original changed")
                    os.fsync(writable.fileno())
            else:
                os.fsync(handle.fileno())
    return raw, {"sha256": _digest(raw), "size": len(raw), "mode": mode, "uid": info.st_uid, **rights,
                 "gid": info.st_gid, "inode": info.st_ino, "mtime_ns": info.st_mtime_ns}


def _checked(raw):
    _require(raw is not None, "missing queue return receipt")
    data = _object(raw)
    digest = data.pop("sha256", None)
    _require(_digest(_encoded(data)) == digest, "damaged queue return receipt")
    return data


def _sealed(**data):
    return _encoded({**data, "sha256": _digest(_encoded(data))})
