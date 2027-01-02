"""Shared low-level utilities with no ouroboros.* imports."""

from __future__ import annotations

import contextlib
import datetime as _dt
import errno
import hashlib
import io
import json
import logging
import os
import pathlib
import re as _re
import threading
import time
import unicodedata
import uuid
from bisect import bisect_right
from collections import deque
from collections.abc import Iterable, Iterator
from itertools import accumulate
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

_log_sink: Optional[Callable[[Dict[str, Any]], None]] = None


def set_log_sink(fn: Optional[Callable[[Dict[str, Any]], None]]) -> None:
    global _log_sink
    _log_sink = fn


def has_log_sink() -> bool:
    """Whether this process registered a sink, not a delivery acknowledgement."""
    return _log_sink is not None


def utc_now_iso(timespec: str = "auto") -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec=timespec)


# Worker processes set OUROBOROS_IN_WORKER=1 before importing the agent stack.
WORKER_PROCESS_ENV = "OUROBOROS_IN_WORKER"


def in_worker_process() -> bool:
    """Return True inside a supervisor worker process (a process fact: ownership, lifelines, custody)."""
    return os.environ.get(WORKER_PROCESS_ENV) == "1"


# The spawner's transport policy for a child: "1" forbids asking the OS for proxies, on every HTTP client the child
# creates; it takes the environment's alone. It is the fork-safety rule — the macOS
# ``_scproxy.get_proxies`` -> ``SCDynamicStoreCopyProxies`` lookup crashes (SIGSEGV) on the child side of a
# multi-threaded fork — stated by the parent for a child it forked on macOS; every other child keeps the server's own
# policy, so a conversation carried by a worker reaches the model the way the server would (owner decision 1A, trap 1).
# Its name must not end in ``_PROXY``: Python takes such a variable for a proxy and then never asks the system for one.
TRANSPORT_NO_PROXY_ENV = "OUROBOROS_PROXY_LOOKUP_FORBIDDEN"


def transport_no_proxy() -> bool:
    """Whether this process must avoid OS proxy lookup: the spawner's explicit fact, else the legacy
    worker default for a child that received none."""
    stated = os.environ.get(TRANSPORT_NO_PROXY_ENV)
    if stated in ("0", "1"):
        return stated == "1"
    return in_worker_process()


def emit_log_event(
    event_queue: Any,
    payload: Dict[str, Any],
    *,
    blocking: bool = False,
    log_label: str = "live log",
) -> None:
    """Best-effort log_event publish; blocking preserves critical live logs."""
    if event_queue is None:
        return
    try:
        envelope = {"type": "log_event", "data": dict(payload)}
        if blocking:
            event_queue.put(envelope)
        else:
            event_queue.put_nowait(envelope)
    except Exception:
        log.debug("Failed to emit %s event", log_label, exc_info=True)


def emit_cognitive_operation_event(
    event_queue: Any,
    *,
    task_id: str,
    operation_id: str,
    phase: str,
    kind: str,
    task_attempt: Any = None,
    lease_until: Optional[float] = None,
    **payload: Any,
) -> None:
    """Publish one typed lifecycle fact for a live cognitive operation.

    This is deliberately a direct worker event, rather than a UI ``log_event``
    envelope. Work leases spare the idle rail; display-only wait marks classify
    reply preparation without granting that exemption. Deadlines, budgets,
    cancellation and the task ceiling stay independent. Omit ``lease_until``
    so the supervisor derives a bounded ceiling from the task it owns.
    """
    if event_queue is None:
        return
    try:
        event = {
            "type": "cognitive_operation",
            "task_id": str(task_id or ""),
            "operation_id": str(operation_id or ""),
            "phase": str(phase or ""),
            "kind": str(kind or ""),
            "ts": utc_now_iso(),  # The supervisor dates progress by the producer's clock.
            **payload,
        }
        if task_attempt is not None:
            event["task_attempt"] = task_attempt
        if lease_until is not None:
            event["lease_until"] = float(lease_until)
        if event["phase"].strip().lower() == "started":
            event_queue.put(event)
        else:
            event_queue.put_nowait(event)
    except Exception:
        log.debug("Failed to emit cognitive operation event", exc_info=True)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def jsonl_generation_signature(path: pathlib.Path) -> dict:
    """Identity signature of a JSONL log generation: first-line hash + size.

    SSOT shared by the chat-log consolidation writer (consolidator) and the
    memory reader so a rotation/rewrite is detected identically on both sides.
    """
    path = pathlib.Path(path)
    if not path.exists():
        return {}
    try:
        stat = path.stat()
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            first = next((line.strip() for line in handle if line.strip()), "")
        return {
            "first_line_sha256": hashlib.sha256(first.encode("utf-8", errors="replace")).hexdigest(),
            "size": int(stat.st_size),
        }
    except OSError:
        return {}

def read_text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def resolve_path_allow_missing(path: pathlib.Path) -> Optional[pathlib.Path]:
    """Resolve a path while allowing a missing tail but rejecting unusable ancestry.

    Python 3.13 changed ``Path.resolve(strict=False)`` so a symlink loop no longer
    raises and instead returns a partially resolved path. Probe strict resolution
    first to keep loops, unreadable parents, and non-directory ancestors typed as
    unusable; only an ordinary missing component earns the allow-missing fallback.
    """
    try:
        return pathlib.Path(path).resolve(strict=True)
    except FileNotFoundError:
        try:
            return pathlib.Path(path).resolve(strict=False)
        except (OSError, ValueError, RuntimeError, TypeError):
            return None
    except (OSError, ValueError, RuntimeError, TypeError):
        return None


def write_text(path: pathlib.Path, content: str) -> None:
    # Full-file overwrite -> atomic (temp-sibling + os.replace), so a crash mid-write never
    # leaves a truncated file (G, v6.39). Strictly safer for every caller of this overwrite
    # helper; APPEND paths do their own thing and never route here.
    write_text_atomic(pathlib.Path(path), content)


# Windows sharing-violation retry bound: os.replace over a file that another
# thread/process holds open (CPython opens files WITHOUT FILE_SHARE_DELETE)
# raises PermissionError (winerror 5/32) even though the reader is transient —
# e.g. the skill-review heartbeat replacing review_job.json while a poller
# reads it. ~10 attempts with doubling backoff ≈ 0.5s total, then the original
# PermissionError is raised honestly.
_REPLACE_RETRY_ATTEMPTS = 10
_REPLACE_RETRY_INITIAL_DELAY_SEC = 0.002
_REPLACE_RETRY_MAX_DELAY_SEC = 0.1


def replace_atomic(
    src: pathlib.Path | str, dst: pathlib.Path | str, *,
    precondition: Callable[[], bool] | None = None, publication=None,
) -> bool:
    """``os.replace`` with a bounded retry on Windows sharing violations.

    Retries ONLY on PermissionError, which POSIX rename(2) never raises for an
    open destination — so POSIX behavior is byte-identical (one syscall, no
    sleeps). After the bound is exhausted the last PermissionError propagates
    unchanged; every other exception propagates immediately.

    ``precondition`` is asked immediately before EVERY attempt, retries
    included: a proof taken before a refused attempt is stale by the next one
    (the monetary ledger swap re-proves lock ownership and its snapshot here,
    CPL4-C6). A ``False`` answer leaves ``dst`` untouched and returns False,
    ``src`` left for the caller to remove; True once replaced.
    """
    delay = _REPLACE_RETRY_INITIAL_DELAY_SEC
    for attempt in range(_REPLACE_RETRY_ATTEMPTS):
        if precondition is not None and not precondition():
            return False
        try:
            if publication is None:
                os.replace(src, dst)
            else:
                publication(os.replace, src, dst)  # a refused rename sleeps outside the tree's handoff
            return True
        except PermissionError:
            if attempt == _REPLACE_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, _REPLACE_RETRY_MAX_DELAY_SEC)


def read_text_across_replace(path: pathlib.Path | str, *, encoding: str = "utf-8",
                             deadline: float | None = None) -> str:
    """The reader's side of ``replace_atomic``'s race, under the same bound.

    Windows denies an open that meets another thread's replace of the same file
    (PermissionError) although both versions are intact. POSIX has no such race:
    its PermissionError is a real answer and propagates unchanged after the bound.
    ``deadline`` (a ``time.monotonic()`` absolute) is a caller's own supervision
    budget capping the denial path: once no budget remains, the pending
    PermissionError surfaces instead of sleeping past the caller's cutoff.
    """
    delay = _REPLACE_RETRY_INITIAL_DELAY_SEC
    for attempt in range(_REPLACE_RETRY_ATTEMPTS):
        try:
            return pathlib.Path(path).read_text(encoding=encoding)
        except PermissionError:
            if attempt == _REPLACE_RETRY_ATTEMPTS - 1:
                raise
            pause = delay if deadline is None else min(delay, deadline - time.monotonic())
            if pause <= 0:
                raise  # the caller's own cutoff ends the wait; the denial surfaces
            time.sleep(pause)
            delay = min(delay * 2, _REPLACE_RETRY_MAX_DELAY_SEC)


def _atomic_overwrite(path: pathlib.Path, write_temp: Callable[[pathlib.Path], None], *,
                      publication=None, attest: bool = False) -> Optional[os.stat_result]:
    """Run ``write_temp`` against a sibling file, then atomically replace ``path``.

    A crash (SIGKILL / power loss) between the temp create and the replace leaves the
    EXISTING file fully intact — never a half-written/truncated file (G, v6.39). The temp
    name carries the ``.tmp.<pid>.<tid>.<uuid>`` atomic signature so the stale-temp sweep
    (`sweep_stale_temp_files`) reclaims an orphaned temp. Shared SSOT for every full-file
    overwrite.

    The existing file's permission bits and owner are PRESERVED across the replace (os.replace
    creates a new inode, so without this a tracked executable script would lose its +x, and a
    container that runs as root would take a person's 0600 file away from them);
    a brand-new file defaults to the platform mode (0644 minus umask).

    Note: a symlink at ``path`` is REPLACED with a regular file (os.replace acts on the
    link, not its target). This is intentional and confinement-preserving — writing
    THROUGH a symlink could escape the caller's allowed root — so the write always lands
    inside ``path``'s directory rather than wherever a link points.

    The pytest live-data guard here covers every caller (RES-14b)."""
    from ouroboros.temp_sweep import atomic_temp_path
    path = pathlib.Path(path)
    assert_test_data_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = os.stat(path)
    except OSError:
        existing = None  # new file -> keep the platform default
    tmp = atomic_temp_path(path)
    try:
        write_temp(tmp)
        if existing is not None:
            with contextlib.suppress(OSError, AttributeError):  # Windows has no chown; only root gives a file to another,
                os.chown(tmp, -1, existing.st_gid)              # a member keeps it with its group
                os.chown(tmp, existing.st_uid, -1)
            with contextlib.suppress(OSError):  # after the owner, whose change clears the special bits 0o7777 keeps
                os.chmod(tmp, existing.st_mode & 0o7777)
        staged = None
        if attest:
            with contextlib.suppress(OSError):
                staged = tmp.lstat()
        replace_atomic(tmp, path, **({"publication": publication} if publication else {}))
        return staged
    except Exception:
        with contextlib.suppress(OSError):  # Windows deletes no read-only file, and it may have taken that mode above
            os.chmod(tmp, 0o600)
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _write_fd_fully(fd: int, data: bytes, target: pathlib.Path) -> None:
    """Finish short writes before a rename or an append acknowledgement."""
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if not 0 < written <= len(view):
            raise OSError(f"short write to {target}")
        view = view[written:]


def write_bytes_atomic(path: pathlib.Path, content: bytes, *, fsync: bool = False,
                       attest: bool = False, publication=None) -> Optional[os.stat_result]:
    """Atomically overwrite ``path`` with exact bytes.

    A crash leaves the complete old or new file; ``fsync`` is opt-in, so power-loss
    durability is not promised, and appends are a separate non-atomic contract.
    No newline translation. With `attest`, return the staging stat if available. Device, inode, size and mtime survive
    publication; rename can change ctime. `publication(replace, staged, path)` makes each attempt at the rename.
    """

    def _write(tmp: pathlib.Path) -> None:
        if not fsync:
            tmp.write_bytes(content)
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        fd = os.open(str(tmp), flags, 0o644)
        try:
            _write_fd_fully(fd, content, tmp)
            os.fsync(fd)
        finally:
            os.close(fd)

    return _atomic_overwrite(path, _write, publication=publication, attest=attest)


def write_owner_only_bytes(path: pathlib.Path, content: bytes, *, landing: str = "") -> None:
    """Atomically and durably replace ``path`` with exact bytes only the current user may read or write.

    The sibling temporary is created exclusively at 0600, and on Windows its DACL is protected to its
    owner (``platform_layer.restrict_to_owner``), before any byte lands: no window shows the content
    under a wider mode, and an existing file's mode is never carried over (unlike ``write_bytes_atomic``).
    ``landing`` names that temporary ``.<name>.tmp.<landing>`` for a caller that must find exactly it after a
    stop between its creation and the replace (``peer_link_store``); without it the name is unique per call."""
    from ouroboros import platform_layer
    path = pathlib.Path(path)
    assert_test_data_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if landing and not all(ch.isalnum() or ch in "-_" for ch in landing):
        raise ValueError("landing must be letters, digits, '-' or '_'")
    tmp = path.with_name(f".{path.name}.tmp.{landing}" if landing else
                         f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        try:
            if platform_layer.IS_WINDOWS:
                platform_layer.restrict_to_owner(str(tmp))
            _write_fd_fully(fd, content, tmp)
            os.fsync(fd)
        finally:
            os.close(fd)
        replace_atomic(tmp, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


# What fsync of a folder's descriptor may answer where the filesystem cannot sync a folder at all (some
# network and FUSE mounts); EROFS stays a failure: ext4 and btrfs answer it after a disk error.
_FOLDER_SYNC_UNSUPPORTED = frozenset({errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP})


def fsync_folder(path: pathlib.Path) -> None:
    """Sync a folder's entries for a caller about to remove the only other copy of what they name.

    Any other failure raises, so that caller keeps its original; ``store.fsync_directory`` is the
    best-effort sync that never raises. Where a folder cannot be synced at all (Windows, or a filesystem
    answering as above), file-level durability is the limit and nothing raises."""
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _FOLDER_SYNC_UNSUPPORTED:
            raise
    finally:
        os.close(fd)


def write_text_atomic(path: pathlib.Path, content: str, *, fsync: bool = False, publication=None) -> None:
    """Atomically overwrite ``path`` with ``content`` encoded UTF-8, BYTE-EXACT: the newlines the caller
    wrote are the newlines on disk on every platform — the contract of durable JSON state (``atomic_write_json``),
    receipts, run manifests, projection files and the agent's own file writes/edits, which round-trip source
    text that Python reads back with universal newlines."""
    write_bytes_atomic(pathlib.Path(path), content.encode("utf-8"), fsync=fsync, publication=publication)


_POSIX_SURROGATE_RE = _re.compile(r"[\udc80-\udcff]")


def json_dumps_utf8(value: Any, *, _surrogates=_POSIX_SURROGATE_RE, **kwargs: Any) -> str:
    """Keep POSIX name bytes in structured JSON, not in its UTF-8 carrier.

    Escape after serialization so a literal backslash sequence remains distinct.
    Leave valid Unicode and the encoder's formatting intact. Other lone surrogates
    still fail at a strict UTF-8 boundary; this is not a prose encoder.
    """
    text = json.dumps(value, **kwargs)
    return text if text.isascii() else _surrogates.sub(lambda match: f"\\u{ord(match[0]):04x}", text)


def path_for_prose(path: str) -> str:
    """Use an exact JSON string literal for POSIX byte names and names with a C0 control character in UTF-8 prose.

    Reserve the opening quote for that literal, so a real name cannot mimic it; a tab, CR or LF stays one line.
    Ordinary paths keep their spelling; filesystem lookups use the original value.
    """
    return json_dumps_utf8(path, ensure_ascii=False) if path.startswith('"') or _re.search(r"[\x00-\x1f\udc80-\udcff]", path) else path


def machine_json(payload: Any) -> str:
    """The one compact text of machine JSON: state files, the current store's task bodies and every row
    ``append_jsonl`` writes (a row keeps each value; only the separators' spaces are not written)."""
    return json_dumps_utf8(payload, ensure_ascii=False, separators=(",", ":"))


def atomic_write_json(path: pathlib.Path, payload: Any, *, trailing_newline: bool = False,
                      fsync: bool = False) -> None:
    """Atomically persist ``machine_json``; keep settings.json human-readable."""
    content = json.dumps(payload, ensure_ascii=False, indent=2) if pathlib.Path(path).name == "settings.json" else machine_json(payload)
    if trailing_newline:
        content += "\n"
    write_text_atomic(pathlib.Path(path), content, fsync=fsync)


class JsonDamaged(OSError, ValueError):
    """An existing file was read and holds no JSON object: cut, edited by hand, or emptied by a power loss. Both kinds
    of error, so a caller's handler for a store it cannot use and its handler for a wrong document each meet it."""


def read_json_strict(path: pathlib.Path, *, anew: bool = False) -> Optional[Dict[str, Any]]:
    """The JSON object in ``path``, read afresh; None only where there is proven to be no file: a link whose volume is
    away is one that was not read. A read that fails raises its own ``OSError``: the file may be whole, and the next try
    may read it. A file that holds no object raises ``JsonDamaged``; for a record that then starts ``anew`` it is none."""
    try:  # only Windows refuses a reader during a replace; elsewhere a refusal is an answer, and waiting changes nothing
        data = json.loads(read_text_across_replace(path) if os.name == "nt" else pathlib.Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"a JSON {type(data).__name__}, not an object")
        return data
    except FileNotFoundError:
        from ouroboros.installation_stop import confirm_absent

        confirm_absent(path)
        return None
    except ValueError as exc:  # neither UTF-8 nor JSON nor an object
        damaged = JsonDamaged(f"{path} is damaged: {exc}")
        if not anew:
            raise damaged from exc
        log.warning("%s; it starts anew", damaged)
        return None


def read_json_dict(path: pathlib.Path) -> Optional[Dict[str, Any]]:
    """``read_json_strict`` for a reader that only shows: ``None`` covers absent and unreadable alike, so nothing
    is decided by it and nothing written from it."""
    try:
        return read_json_strict(path)
    except OSError:
        log.warning("Failed to parse JSON file %s", path, exc_info=True)
        return None


# path -> (file identity, object, parse error, its bytes while racy): one entry per path in use
_JSON_SNAPSHOTS: Dict[str, tuple] = {}
# A filesystem clock bound, not a policy: a coarse file clock (FAT's two seconds, HFS+ seconds,
# Linux's jiffy, Windows' tick) can give a later write the same stamp, so a file changed this
# recently when it was read is compared byte for byte at the next read (the racy-git rule).
_RACY_NS = 2_000_000_000


def change_stamp_ns(st: Any, *, windows: bool = os.name == "nt") -> int:
    """``st_ctime_ns`` as every stat call reports it. On Windows CPython 3.12+ ``os.fstat`` gives the
    change time there and ``os.stat``/``lstat``/``scandir`` the creation time (``st_birthtime_ns``)."""
    return getattr(st, "st_birthtime_ns", st.st_ctime_ns) if windows else st.st_ctime_ns


def file_identity(st: Any) -> tuple:
    """What every write changes: a rename-replace is a new inode, an in-place write a new change
    time (which no ``utime`` sets back on POSIX; Windows reports creation time)."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, change_stamp_ns(st))


def json_snapshot(path: pathlib.Path, *, strict: bool = False) -> Optional[Dict[str, Any]]:
    """The JSON object at ``path``, parsed once per file identity and shared: no reader mutates it.

    For read-mostly state its writers replace by rename (``atomic_write_json``); a writer reads
    its own fresh copy (``read_json_strict``). ``None`` when absent. A malformed or non-object
    document is ``None``, with ``strict`` a ``ValueError`` (also once a lenient read remembered
    it); an unreadable file, a link whose volume is away among them, is ``None``, with ``strict``
    its ``OSError``, never remembered.
    A file changed within ``_RACY_NS`` of its read is read again and parsed only if its bytes moved.
    """
    key = str(path)
    try:
        held = _JSON_SNAPSHOTS.get(key)
        if held is None or held[3] is not None or held[0] != file_identity(os.stat(key)):
            started = time.time_ns()
            with open(key, "rb") as handle:  # the identity and the bytes come from one open file
                info, raw = os.fstat(handle.fileno()), handle.read()
            if held is not None and held[3] == raw:
                data, error = held[1], held[2]
            else:
                try:
                    data, error = json.loads(raw.decode("utf-8")), None
                except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError alike
                    data, error = None, exc
                if error is None and not isinstance(data, dict):
                    data, error = None, ValueError(f"not a JSON object but {type(data).__name__}")
                if error is not None:
                    log.warning("Failed to parse JSON file %s: %s", key, error)
            racy = max(info.st_mtime_ns, info.st_ctime_ns) >= started - _RACY_NS
            held = _JSON_SNAPSHOTS[key] = (file_identity(info), data, error, raw if racy else None)
    except FileNotFoundError:
        if strict:
            from ouroboros.installation_stop import confirm_absent

            confirm_absent(path)
        return None
    except OSError:
        if strict:
            raise
        log.warning("Failed to read JSON file %s", key, exc_info=True)
        return None
    if strict and held[2] is not None:
        raise ValueError(f"{key} holds no readable JSON object: {held[2]}") from held[2]
    return held[1]


@contextlib.contextmanager
def json_update_lock(path: pathlib.Path, *, timeout_sec: float = 4.0, stale_sec: float = 90.0) -> Iterator[None]:
    """Hold the sidecar ``<file>.lock`` that serializes the locked writers of the JSON file ``path``.

    Never the file itself, whose inode each atomic write replaces. ``update_json_locked`` holds it
    around its read-modify-write; a store with its own load and save holds it around those. Raises
    ``TimeoutError`` past ``timeout_sec``: proceeding unlocked would reopen the lost update.
    """
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    path = pathlib.Path(path)
    lock_path = path.with_name(path.name + ".lock")
    lock_fd = acquire_exclusive_file_lock(
        lock_path, timeout_sec=timeout_sec, stale_sec=stale_sec, owner_aware_stale=True,
    )
    if lock_fd is None:
        raise TimeoutError(f"could not acquire {lock_path} within {timeout_sec}s")
    try:
        yield
    finally:
        release_exclusive_file_lock(lock_path, lock_fd)


def update_json_locked(
    path: pathlib.Path,
    mutator: Any,
    *,
    timeout_sec: float = 4.0,
    stale_sec: float = 90.0,
    strict_existing_dict: bool = True,
    reject_existing_empty_dict: bool = False,
    after_write: Any = None,
    publication: Any = None,
) -> Dict[str, Any]:
    """Locked read-modify-write of a durable JSON dict file.

    Acquires the sidecar ``<file>.lock`` (``json_update_lock``), re-reads the CURRENT on-disk JSON
    inside the lock (so the mutator always sees the latest state, closing the
    lost-update window of unlocked load→merge→write sequences), applies
    ``mutator(current) -> dict | None`` (``None`` aborts: the file is left
    unchanged and the pre-mutation snapshot is returned), atomically writes
    the result, and releases the lock.

    Raises ``TimeoutError`` on lock timeout — proceeding unlocked would
    silently reintroduce the exact lost-update class this helper removes.
    Nor is anything written after a read that failed: only an absent store is new, else
    ``read_json_strict``'s error comes before the mutator and the bytes stay.
    ``strict_existing_dict=False``: a record whose next entry is worth more than a damaged past
    starts anew when it is damaged, never when it was merely not read.
    ``reject_existing_empty_dict``: only absence may initialize a new schema, an empty object not.
    """
    path = pathlib.Path(path)
    with json_update_lock(path, timeout_sec=timeout_sec, stale_sec=stale_sec):
        current = read_json_strict(path, anew=not strict_existing_dict)
        existed, current = current is not None, current or {}
        if reject_existing_empty_dict and existed and not current:
            raise ValueError("update_json_locked: existing empty JSON object has no schema")
        updated = mutator(current)
        if updated is None:
            return current
        if publication is None:
            atomic_write_json(path, updated)
        else:
            # The full payload and the writer lock are ready before ordering the one public rename.
            data = machine_json(updated).encode("utf-8")
            _atomic_overwrite(path, lambda tmp: tmp.write_bytes(data), publication=publication)
        if after_write is not None:
            after_write(updated)  # still under the writer lock; a crash leaves extra debt
        return updated


def jsonl_append_lock_path(path: pathlib.Path) -> pathlib.Path:
    """Sidecar lock path shared by ``append_jsonl`` writers and log rotation."""
    path_hash = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
    return path.parent / f".append_jsonl_{path_hash}.lock"


def assert_test_data_path(path: pathlib.Path) -> None:
    """Fail closed when pytest resolves a writer into the live data tree.

    Lives here (the no-ouroboros-imports leaf) so the whole durable-write
    surface guards the same roots from two seams: ``append_jsonl`` below for
    appends, and ``_atomic_overwrite`` above for every full-file replace
    (``supervisor.state.atomic_write_text`` included, which also calls it
    directly). The jsonl side was the unguarded half that let the issue #455
    supervisor.jsonl leak land silently. Outside pytest this is one env read.
    """
    if os.environ.get("OUROBOROS_PYTEST_ACTIVE") != "1":
        return
    if os.environ.get("OUROBOROS_ALLOW_LIVE_DATA_TESTS") == "1":
        return
    # ``expanduser``, not ``Path.home()``: this guards the tree of the operator
    # RUNNING pytest, which the environment fixes. A suite that redirects
    # ``Path.home`` into its own tmp dir is hermetic by construction, and reading
    # the patched attribute made those writes look live; redirecting ``$HOME``
    # itself still moves the guard, as the hermetic subprocess pin needs.
    roots = {pathlib.Path(os.path.expanduser("~")) / "Ouroboros" / "data"}
    configured = str(os.environ.get("OUROBOROS_TEST_LIVE_DATA_ROOT") or "").strip()
    if configured:
        roots.add(pathlib.Path(configured))
    target = pathlib.Path(path).resolve(strict=False)
    for root in roots:
        try:
            target.relative_to(root.resolve(strict=False))
        except ValueError:
            continue
        raise RuntimeError(f"PYTEST_LIVE_DATA_WRITE_BLOCKED: {target}")


def _open_jsonl_append(path: pathlib.Path) -> int | io.FileIO:
    """Retry only acquisition of a byte-exact append handle."""
    attempts_per_path = 3
    for attempt in range(2 * attempts_per_path):
        try:
            if attempt < attempts_per_path:
                return os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o644)
            return path.open("ab", buffering=0)
        except OSError:
            if attempt == 2 * attempts_per_path - 1:
                raise
            retry = attempt % attempts_per_path
            if retry < attempts_per_path - 1:
                time.sleep(0.01 * (2 ** retry))


def _blank_half_row(path: pathlib.Path, fd: int, start: int, data: bytes) -> None:
    """Make a blank line of the part of ``data`` a failed append left at ``start``: over half a row a strict reader refuses
    the whole file from then on, a blank line every reader skips. Nothing else changes, not even the file's length: no other
    writer's row and no reader's place is touched. A row that lacks only its line end is whole, and stays."""
    with contextlib.suppress(OSError), path.open("r+b") as stream:
        landed = os.lseek(fd, 0, os.SEEK_CUR) - start  # an append leaves the descriptor behind its own last byte
        stream.seek(start)
        if (0 < landed < len(data) - 1 and os.path.samestat(os.fstat(fd), os.fstat(stream.fileno()))  # not replaced since
                and stream.read(landed) == data[:landed]):
            stream.seek(start)
            stream.write(_re.sub(rb"[^\n]", b" ", data[:landed - 1]) + b"\n")


def append_jsonl(
    path: pathlib.Path, obj: Dict[str, Any], *, ensure_record_boundary: bool = False,
    require_lock: bool = False, lock_timeout_sec: float = 2.0, live: bool = True, lock_held: bool = False,
    outcome: Optional[Dict[str, Any]] = None, record_integrity: bool = False,
) -> bool:
    """Append a JSON object as a line to a JSONL file (concurrent-safe).

    ``ensure_record_boundary`` separates an unfinished line without changing its bytes.
    Both lanes wait for a live holder. On refusal, only the lane without ``require_lock``
    appends unlocked. ``lock_timeout_sec=0`` gives shutdown callers one attempt without a wait, and
    ``lock_held`` borrows the caller's hold for a read-and-append transaction.
    Runtime logs stream to the sink after confirmation; their dedicated live owners
    suppress duplicates and durable replicas pass ``live=False``.

    ``True`` confirms the full write, handle close and return from releasing any owned
    lock. ``False`` is unconfirmed and logged; some or all bytes may be present.
    Only opens are retried. In ``outcome``, ``write_attempted`` flips from false to true just
    before the write. Only a refused required lock sets ``lock_refusal``.

    ``record_integrity`` is for a receipt that gates deleting a unique file: an unlocked
    writer can still append while we hold the sidecar lock, so on either lane the row is
    confirmed only when the journal end on the ACTUAL append descriptor matches the size
    the boundary read saw before the write and grew by exactly this row's bytes after it
    (including a prepended boundary newline). Anything else is unconfirmed, never retried.
    """
    if outcome is not None:
        outcome["write_attempted"] = False
        outcome.pop("lock_refusal", None)
    if not isinstance(path, pathlib.Path):
        raise TypeError(f"append_jsonl: path must be pathlib.Path, got {type(path).__name__}")
    assert_test_data_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (machine_json(obj) + "\n").encode("utf-8")

    from ouroboros import platform_layer, platform_lock_stamp

    lock_path = jsonl_append_lock_path(path)
    try:
        started = time.monotonic() if require_lock else 0.0
        lock_fd = None if lock_held else platform_layer.acquire_exclusive_file_lock(
            lock_path, timeout_sec=lock_timeout_sec, stale_sec=10.0, poll_sec=0.01, owner_aware_stale=True,
        )
        if require_lock and lock_fd is None and not lock_held:
            detail = (f"waited {time.monotonic() - started:.3f}s, "
                      f"stamp_pid={platform_lock_stamp.stamped_pid(lock_path)}")
            if outcome is not None:
                outcome["lock_refusal"] = f"required lock unavailable ({detail})"
            log.warning("append_jsonl: required lock unavailable for %s (%s)", path, detail)
            return False
        try:
            seen_size = 0
            if ensure_record_boundary or record_integrity:
                with contextlib.suppress(FileNotFoundError):
                    seen_size = path.stat().st_size
            if ensure_record_boundary and seen_size:
                with path.open("rb") as existing:
                    existing.seek(-1, os.SEEK_END)
                    last_byte = existing.read(1)
                if len(last_byte) != 1:
                    raise OSError("record boundary changed while reading")
                if last_byte != b"\n":
                    data = b"\n" + data
            handle = _open_jsonl_append(path)
            try:
                fd = handle if isinstance(handle, int) else handle.fileno()
                start = os.fstat(fd).st_size
                if record_integrity and start != seen_size:
                    raise OSError("record integrity: another writer appended before this row")
                if outcome is not None:
                    outcome["write_attempted"] = True
                try:
                    _write_fd_fully(fd, data, path)
                except OSError:
                    _blank_half_row(path, fd, start, data)
                    raise
                if record_integrity and os.fstat(fd).st_size != start + len(data):
                    raise OSError("record integrity: this row is not contiguous at the journal end")
            finally:
                if isinstance(handle, int):
                    os.close(handle)
                else:
                    handle.close()
        finally:
            if lock_fd is not None:
                platform_layer.release_exclusive_file_lock(lock_path, lock_fd)
    except Exception:
        log.warning("append_jsonl: write not confirmed for %s", path, exc_info=True)
        return False

    # Chat has its own channel; state/memory/receipt streams have no live log feed.
    if (live and _log_sink is not None and path.parent.name == "logs"
            and path.suffix == ".jsonl" and path.name != "chat.jsonl"):
        try:
            _log_sink(obj)
        except Exception:
            pass
    return True


def jsonl_window(handle: Any, size: int, tail_bytes: Optional[int] = None) -> bytes:
    """The whole lines of the last ``tail_bytes`` of a ``size``-byte file in ONE read (no per-block GIL hand-off)."""
    if tail_bytes is None or size <= tail_bytes:
        return handle.read(size)
    handle.seek(size - tail_bytes - 1)
    data = handle.read(tail_bytes + 1)
    return data[data.find(b"\n") + 1:] if b"\n" in data else b""


def iter_jsonl_objects(
    path: pathlib.Path,
    max_entries: Optional[int] = None,
    tail_bytes: Optional[int] = None,
    dict_only: bool = True,
    gap_reasons: Optional[set[str]] = None,
    _handle: Any = None,  # Internal borrowed stream; its caller owns closing.
) -> Iterator[Any]:
    """Yield parseable JSONL entries; max_entries applies to raw tail lines; a tail is one read."""
    path = pathlib.Path(path)
    if (max_entries is not None and max_entries <= 0) or (tail_bytes is not None and tail_bytes <= 0):
        return
    try:
        with (contextlib.nullcontext(_handle) if _handle is not None else path.open("rb")) as handle:
            if tail_bytes is not None:
                handle = io.BytesIO(jsonl_window(handle, os.fstat(handle.fileno()).st_size
                                                 if _handle is None else path.stat().st_size, tail_bytes))
            if max_entries:
                # Keep one raw sentinel so callers can distinguish an exact
                # bounded tail from a suffix. Parsed-object counts cannot prove
                # that: blank, malformed, non-dict, or undecodable raw rows are
                # deliberately skipped below.
                lines = deque(handle, maxlen=max_entries + 1)
                if len(lines) > max_entries:
                    if gap_reasons is not None:
                        gap_reasons.add("max_entries_truncated")
                    lines.popleft()
            else:
                lines = handle
            for raw in lines:
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError:
                    if gap_reasons is not None:
                        gap_reasons.add("unreadable_bytes")
                    line = raw.decode("utf-8", errors="replace")
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    if gap_reasons is not None:
                        gap_reasons.add("malformed_jsonl")
                    continue
                if not dict_only or isinstance(entry, dict):
                    yield entry
                elif gap_reasons is not None:
                    gap_reasons.add("invalid_jsonl_row")
    except FileNotFoundError:
        if _handle is not None:
            raise


class JsonlChainUnreadable(OSError):
    """A rotated JSONL chain could not be enumerated or opened IN FULL.

    Authority readers (money, custody) pass ``strict=True`` so an unreadable
    ``archive/`` directory or segment is a TYPED incomplete view instead of an
    empty one — the lenient default answers "this store never rotated" for
    both, which is how a permission error silently under-counts a ledger.
    Fail-soft readers (UI tails, context backfill, boot probes) keep the
    lenient default: a missing segment degrades their window, it decides
    nothing.
    """


def jsonl_archive_segments(
    path: pathlib.Path, *, strict: bool = False,
) -> List[pathlib.Path]:
    """Rotated archive segments for a ``logs/<name>.jsonl`` store, oldest first.

    ``rotate_jsonl_log_if_needed`` renames the live file to
    ``archive/<stem>_<ts>[_<n>].jsonl`` beside the ``logs/`` directory;
    lexicographic name order is chronological by construction (the rotator's
    ``_<n>`` collision suffix sorts after ``<ts>.jsonl``). A store that never
    rotated yields an empty list.

    Enumeration is an explicit ``scandir``: ``Path.glob`` SWALLOWS a
    ``PermissionError`` on the archive directory and yields nothing, so the
    former ``except OSError`` never saw the very failure that matters. With
    ``strict`` an unreadable directory raises :class:`JsonlChainUnreadable`;
    an absent one is still positively empty on both paths.
    """
    path = pathlib.Path(path)
    prefix = f"{path.stem}_"
    try:
        with os.scandir(path.parent.parent / "archive") as entries:
            return sorted(pathlib.Path(entry.path) for entry in entries
                          if entry.name.startswith(prefix) and entry.name.endswith(".jsonl") and entry.is_file())
    except OSError as exc:
        if strict and not isinstance(exc, FileNotFoundError):
            raise JsonlChainUnreadable(f"cannot enumerate the rotated archive of {path}: {exc}") from exc
        return []


_CLOSED_SEGMENTS: Dict[Any, tuple] = {}  # chain path + IO policy -> (live/directory identity, closed segments)


def _closed_segments(path: pathlib.Path, live_stat: Any, *, strict: bool,
                     listing: Optional[Callable] = None, stat: Optional[Callable] = None,
                     directory_revision: Optional[tuple] = None) -> List[Tuple[pathlib.Path, Any]]:
    """A chain's rotated segments with their stats, oldest first, without the live file's alias; a complete
    listing is reused while the live inode and ``archive/``'s mtime hold, the newest archive re-stat'ed; once either
    moves, names are listed again and only that newest, the names not captured before and a kept stat naming the live
    inode are stat'ed. A reused stat is the one taken when its name was first listed: its size is exact (a closed
    segment's bytes never change; compression keeps them), its identity may predate a re-identification in place (macOS
    compression: a new file + ``os.replace``), so a consumer that compares physical identity verifies with ``fstat``.
    Confined readers supply the held directory's revision and IO seams; their cache key cannot reuse an ordinary
    path-based capture. Both use this existing per-chain metadata cache, never a body cache."""
    inspect = stat or pathlib.Path.stat
    cache_name = str(path) if directory_revision is None else (str(path), "confined")
    live = live_stat and (live_stat.st_dev, live_stat.st_ino)
    try:  # without a live file the archive is not stat'ed (the boot's cost contract)
        key = live and (live, os.stat(path.parent.parent / "archive").st_mtime_ns if directory_revision is None
                        else directory_revision)
    except OSError:  # no ``archive/`` yet: nothing to reuse, and the first rotation may put this live file into it now
        key = None
    if (cached := key and _CLOSED_SEGMENTS.get(cache_name)) and cached[0] == key:
        with contextlib.suppress(OSError):
            return [*cached[1][:-1], *((segment, inspect(segment)) for segment, _stat in cached[1][-1:])]
    try:  # a listing that failed or skipped anything is never reused
        segments = (listing or jsonl_archive_segments)(path, strict=True)
    except JsonlChainUnreadable:
        if strict:
            raise
        return []
    # kept stats, never the last newest; one naming the live inode may be this reader's own renamed file: re-stat'ed
    known = {name: seen for name, seen in cached[1][:-1] if (seen.st_dev, seen.st_ino) != live} if cached else {}
    complete, closed = True, []
    for segment in segments:
        try:
            observed = known.get(segment) or inspect(segment)
        except OSError as exc:
            if strict and not isinstance(exc, FileNotFoundError):
                raise JsonlChainUnreadable(f"cannot stat {segment}: {exc}") from exc
            complete = False
            continue
        if (observed.st_dev, observed.st_ino) != live:
            closed.append((segment, observed))
    if key is not None and complete:
        _CLOSED_SEGMENTS[cache_name] = (key, tuple(closed))
    return closed


@contextlib.contextmanager
def jsonl_chain_handles(
    path: pathlib.Path, *, strict: bool = False,
    start_offset: Optional[int] = None,
    snapshot: Optional[Dict[str, Any]] = None,
    sequential: bool = False,
    open_file: Optional[Callable] = None,
    closed_segments: Optional[Callable] = None,
) -> Iterator[Iterable[Tuple[pathlib.Path, Any]]]:
    """Open binary handles for a rotated JSONL chain; the context closes them all
    on exit, including failed setup, caller errors and early returns.

    By default yield the list of every ``(path, handle)`` in archive filename
    order, with the initially opened live generation last. Open live BEFORE
    enumeration; device/inode identity excludes its renamed archive alias after
    rotation. On Windows that open handle can prevent the rotator's rename. This
    is not an atomic content snapshot, a JSON-row deduplicator, or an event-time sort.

    ``sequential`` yields the same pairs lazily: each archive opens when reached
    and closes when the caller moves on, so a whole-chain pass holds the live
    handle pinned at entry plus one archive, whatever the chain's length.

    ``start_offset`` counts bytes across the captured chain lengths, skipping
    consumed segments without opening them and seeking within selected ones.
    The captured EOF yields no handles; an offset beyond it always raises
    ``JsonlChainUnreadable``, even when ``strict`` is false.

    ``snapshot`` is a caller-owned dict for ONE source (another path raises
    ``ValueError``) and ONE logical pass. An empty dict captures paths, stat
    identities, cumulative ends and total once; a call selects at most one segment
    at the requested offset, the only archive open beside the pinned live handle.
    Never populate it from client paths. Without it, every call discovers a fresh
    remaining whole chain. If the captured live generation rotated between calls,
    locate its inode in the archive and retain that path in the same snapshot.

    With ``start_offset`` or ``snapshot``, capture a prefix ending at the
    pinned live generation. Later rotations wait for the next pass, so the
    cursor never counts past unread bytes. An unpositioned whole-chain read
    can include newer archives from the same listing.

    ``open_file`` and ``closed_segments`` are server-owned confined IO seams
    (binary handle; oldest-first path/stat pairs). They must be supplied together
    on every read of that snapshot; neither accepts client paths as authority.

    Captured lengths do NOT cap a handle's reads: an appending file is read to its
    EOF at read time and can expose bytes beyond the captured total. A ``snapshot``
    caller must limit reads to that total and start a fresh snapshot for the next
    pass; the cursor follower owns this EOF limit and unfinished-line handling.

    Missing live files and entries lost before discovery stat are benign.
    Enumeration, stat, open and seek failures raise ``JsonlChainUnreadable``
    in strict mode; lenient mode skips them. With ``sequential``, failures
    opening or seeking individual archives surface during iteration.
    With an offset, a selected segment shorter than its captured size is such a
    failure; a required segment lost after the snapshot is not empty history.
    A caller's read errors on a yielded handle propagate as the original I/O errors.
    """
    path = pathlib.Path(path)
    opener = open_file or (lambda member: member.open("rb"))
    segments = closed_segments or _closed_segments
    state = snapshot if snapshot is not None else {}

    def listed() -> Iterable[Tuple[pathlib.Path, Any]]:  # the archive's names now, through the caller's seam
        return closed_segments(path, None, strict=strict) if closed_segments else (
            (member, None) for member in jsonl_archive_segments(path, strict=strict))

    with contextlib.ExitStack() as stack:
        live_handle = live_stat = None  # a handle pinned by this call is the captured live generation itself
        if not state:
            try:
                live_handle = stack.enter_context(opener(path))
                live_stat = os.fstat(live_handle.fileno())
            except OSError as exc:
                if strict and not isinstance(exc, FileNotFoundError):
                    raise JsonlChainUnreadable(f"cannot open or stat {path}: {exc}") from exc
            closed, current = segments(path, live_stat, strict=strict), None
            if closed and (snapshot is not None or start_offset is not None):
                try:  # what the live name holds now; a confined reader asks by its own open, never by the path
                    with opener(path) if open_file else contextlib.nullcontext() as again:
                        current = os.fstat(again.fileno()) if again else os.stat(path)
                except OSError as exc:
                    if open_file and strict and not isinstance(exc, FileNotFoundError):
                        raise JsonlChainUnreadable(f"cannot open or stat {path}: {exc}") from exc
                if live_stat is None or current is None or not os.path.samestat(current, live_stat):
                    # The opened file has rotated since, or there was none to open: the listing may hold newer
                    # generations, and may miss one of two renamed while it ran. One begun now has every older
                    # name, so the first it adds (the opened file's alias, a missed one) ends the prefix.
                    captured = {member for member, _stat in closed}
                    gap = next((member for member, _stat in listed() if member not in captured), None)
                    closed = [pair for pair in closed if gap is None or pair[0] < gap]
            entries = [[name, stat, False] for name, stat in closed]
            if live_stat is not None:
                entries.append([path, live_stat, True])
            ends = list(accumulate(stat.st_size for _name, stat, _live in entries))
            state.update(path=path, entries=entries, ends=ends, total=ends[-1] if ends else 0)
        if state["path"] != path:
            raise ValueError("chain pass belongs to a different source")
        entries, ends = state["entries"], state["ends"]
        if start_offset is not None and start_offset > state["total"]:
            raise JsonlChainUnreadable(f"shortened or missing chain at {path}")
        first = bisect_right(ends, start_offset) if start_offset is not None else 0
        stop = min(len(entries), first + 1) if snapshot is not None else len(entries)

        def followed(entry: List[Any], owner: contextlib.ExitStack) -> Any:
            """The captured live generation reopened by a later call: under its kept name, else by inode in the archive."""
            with contextlib.suppress(FileNotFoundError):
                handle = owner.enter_context(opener(entry[0]))
                if os.path.samestat(os.fstat(handle.fileno()), entry[1]):
                    return handle
                handle.close()
            for candidate, stat in listed():
                with contextlib.suppress(FileNotFoundError):
                    if os.path.samestat(stat or candidate.stat(), entry[1]):
                        entry[0] = candidate
                        break
            else:
                raise JsonlChainUnreadable(f"original live generation missing at {path}")
            return owner.enter_context(opener(entry[0]))

        def pairs() -> Iterator[Tuple[pathlib.Path, Any]]:
            for index in range(first, stop):
                entry = entries[index]
                with contextlib.ExitStack() if sequential else contextlib.nullcontext(stack) as owner:
                    try:
                        if entry[2]:  # the live generation
                            handle = live_handle if live_handle is not None else followed(entry, owner)
                        else:
                            handle = owner.enter_context(opener(entry[0]))
                        if start_offset is not None:
                            if os.fstat(handle.fileno()).st_size < entry[1].st_size:
                                raise JsonlChainUnreadable(f"shortened chain segment {entry[0]}")
                            handle.seek(max(0, start_offset - (ends[index - 1] if index else 0)))
                    except OSError as exc:
                        if strict:
                            raise JsonlChainUnreadable(f"cannot read {entry[0]}: {exc}") from exc
                        continue
                    yield entry[0], handle

        yield stack.enter_context(contextlib.closing(pairs())) if sequential else list(pairs())


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------

def safe_relpath(p: str) -> str:
    """Normalize relative paths and reject traversal/NUL/control-char payloads."""
    p = normalized_path_text(p).lstrip("/")
    if ".." in pathlib.PurePosixPath(p).parts:
        raise ValueError("Path traversal is not allowed.")
    return p


def normalized_path_text(p: str) -> str:
    """The character refusal and separator spelling ``safe_relpath`` applies before its
    traversal rule; a caller that judges ``..`` by the resolved location reuses only this."""
    if not isinstance(p, str):
        raise ValueError("Path must be a string.")
    for ch in p:
        if ch == "\x00":
            raise ValueError("Path contains NUL byte.")
        if ord(ch) < 0x20 and ch not in ("\t", "\n", "\r"):
            raise ValueError(
                f"Path contains control character U+{ord(ch):04X}."
            )
    return p.replace("\\", "/")

def truncate_for_log(s: str, max_chars: int = 4000) -> str:
    if len(s) <= max_chars:
        return s
    return s[: max_chars // 2] + "\n...\n" + s[-max_chars // 2:]


def error_fields(exc: Any, tb: str = "", max_chars: int = 2000) -> Dict[str, str]:
    """``error``, and ``traceback`` where one is given, of a log row about ``exc``: masked before the cut."""
    mask = sanitize_tool_result_for_log
    with contextlib.suppress(Exception):  # after a broken self-edit: a row masked by the rules alone, never no row
        from ouroboros.redaction import mask_for_log as mask
    return {"error": mask(repr(exc)), **({"traceback": truncate_for_log(mask(tb), max_chars)} if tb else {})}


def short(s: Any, n: int = 120) -> str:
    t = str(s or "")
    return t[:n] + "..." if len(t) > n else t


def one_line(text: Any) -> str:
    """Somebody else's words as one line of data: control and format characters, line breaks and bidirectional overrides
    among them, become spaces, and a run of spaces one."""
    return " ".join("".join(" " if unicodedata.category(char)[0] == "C" else char for char in str(text or "")).split())


# Issue #7051: a whitespace-delimited run that carries a path separator or a
# double underscore is a path or file name, not prose — its underscores and
# asterisks are the author's characters, never emphasis markup.
# ``strip_markdown`` holds each such token aside behind an inert placeholder,
# runs the marker rules over the rest, and restores the tokens verbatim, so
# ``src/__init__.py`` survives whole while ``**bold**`` and ``_em_`` outside
# it still strip.
_HELD_TOKEN_OPEN = "\ue000"
_HELD_TOKEN_CLOSE = "\ue001"
_HELD_TOKEN_RE = _re.compile("\ue000(\\d+)\ue001")


def _hold_path_tokens(text: str) -> Tuple[str, List[str]]:
    """Replace every path/file-name token with a placeholder; return the text
    and the held tokens in placeholder order."""
    held: List[str] = []

    def hold(match: Any) -> str:
        token = match.group(0)
        if "/" in token or "\\" in token or "__" in token:
            held.append(token)
            return f"{_HELD_TOKEN_OPEN}{len(held) - 1}{_HELD_TOKEN_CLOSE}"
        return token

    return _re.sub(r"[^\s`]+", hold, text), held


def _restore_held_tokens(text: str, held: List[str]) -> str:
    if not held:
        return text
    return _HELD_TOKEN_RE.sub(lambda m: held[int(m.group(1))] if int(m.group(1)) < len(held) else m.group(0), text)


def strip_markdown(text: str) -> str:
    """Best-effort markdown-to-plain-text projection.

    Shared SSOT for every plain-text projection of markdown-shaped output: the
    Project lifecycle excerpt producer and the read-side normalization of old
    persisted lifecycle rows. Live chat delivery does NOT strip — text rides
    verbatim and plain rendering is the client's decision (system rows without
    ``markdown: true``). Line-anchored patterns (headings, list bullets) only
    match while newlines still exist, so callers must strip BEFORE flattening
    whitespace.

    A whitespace-delimited token that carries a path separator (``/`` or
    ``\\``) or a double underscore is a path or file name, not prose: its
    underscores and asterisks are the author's characters, never emphasis
    markup (#7051). Such a token is held aside for the marker rules and
    restored verbatim, so ``src/__init__.py`` survives whole while ordinary
    emphasis outside it still strips.
    """
    text, held_path_tokens = _hold_path_tokens(text)
    text = _re.sub(r"```[^\n]*\n([\s\S]*?)```", r"\1", text)
    text = _re.sub(r"`([^`]+)`", r"\1", text)
    text = _re.sub(r"\*\*\*(.+?)\*\*\*", r"\1", text)
    text = _re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = _re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", text)
    text = _re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)
    text = _re.sub(r"~~(.+?)~~", r"\1", text)
    text = _re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = _re.sub(r"^#{1,6}\s+", "", text, flags=_re.MULTILINE)
    text = _re.sub(r"^[\*\-]\s+", "• ", text, flags=_re.MULTILINE)
    text = text.replace("**", "").replace("__", "").replace("~~", "")
    text = text.replace("`", "")
    return _restore_held_tokens(text, held_path_tokens)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (chars/4 heuristic)."""
    return max(1, (len(str(text or "")) + 3) // 4)


def extract_trailing_json_object(
    text: str,
    *,
    duplicate_flag_keys: tuple = (),
) -> tuple[str, Optional[Dict[str, Any]], bool]:
    """Split ``text`` into ``(prose_prefix, trailing_dict_or_None, duplicate_flag)``.

    Decodes the last complete JSON object via ``raw_decode`` anchored at a
    ``{`` scanned from the end. The object counts as TRAILING only when
    nothing but whitespace and/or one closing markdown fence follows it — an
    object with prose after it is quoted material, never a directive, and the
    whole call returns ``(text, None, False)``. Whole-text JSON yields an
    empty prefix; a dangling opening fence is trimmed off the prefix so a
    fenced object behaves like a bare one. Any duplicate key invalidates the
    object (``None``, mirroring the loop's strict parser) while the boolean
    reports whether a key from ``duplicate_flag_keys`` was the duplicate, so
    protocol-repair intent survives the failed parse. Deliberately does NOT
    scan for any specific key: key-scanning extraction has misfired on
    answers that merely quote a protocol example (see
    review_verdict_extraction's whole-text rationale).
    """
    raw = str(text or "")
    # The trailing object, if any, ends at the last non-whitespace/non-fence
    # character, which must be ``}``. Establishing that up front is O(tail) and
    # keeps every ordinary code-bearing answer (prose, a trailing ``;``, a run
    # of ``{``) off the expensive path entirely — the earlier per-``{``
    # raw_decode walk was O(n * braces) and hit ~10s on a forced-finalization
    # rail carrying a large code answer.
    end_limit = len(raw)
    for _ in range(4):
        # Walk back over trailing whitespace WITHOUT slicing (a slice per
        # fence iteration would be O(n * fences)), then peel one trailing
        # markdown fence so a `{...}` closed by ``` or ```\n``` is still
        # trailing. More than a few stacked fences is pathological output —
        # degrade to prose rather than keep peeling.
        while end_limit > 0 and raw[end_limit - 1] in " \t\r\n":
            end_limit -= 1
        if raw.endswith("```", 0, end_limit):
            end_limit -= 3
            continue
        break
    if end_limit <= 0 or raw[end_limit - 1] != "}":
        return raw, None, False

    # A forward, string-aware pass locating the outermost object whose close
    # sits at end_limit. The primary pass starts at 0; an unmatched ``{`` or
    # ``"`` in the PROSE prefix corrupts its state (prose is not JSON), so on
    # failure the scan retries from a bounded set of later anchors — the last
    # few line-starting ``{`` positions, where a real trailing directive
    # begins. Each retry is O(tail-from-anchor); the anchor count is a small
    # constant, so the pathological many-brace answer stays fast.
    def _scan(start: int) -> int:
        depth = 0
        in_str = False
        esc = False
        cand_start = -1
        found = -1
        for i in range(start, end_limit):
            c = raw[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                if depth == 0:
                    cand_start = i
                depth += 1
            elif c == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and i == end_limit - 1:
                        found = cand_start
        return found

    obj_start = _scan(0)
    if obj_start < 0:
        anchors: List[int] = []
        pos = raw.rfind("\n{", 0, end_limit)
        while pos != -1 and len(anchors) < 8:
            anchors.append(pos + 1)
            pos = raw.rfind("\n{", 0, pos)
        for anchor in anchors:  # rightmost first: the innermost plausible start
            obj_start = _scan(anchor)
            if obj_start >= 0:
                break
    if obj_start < 0:
        return raw, None, False

    prefix = raw[:obj_start]
    trimmed = prefix.rstrip()
    cut = trimmed.rfind("\n")
    if trimmed[cut + 1:].startswith("```"):
        prefix = trimmed[:cut] if cut != -1 else ""
    duplicate_flagged = False
    duplicate_any = False

    def _unique_object(pairs: List[tuple]) -> Dict[str, Any]:
        nonlocal duplicate_flagged, duplicate_any
        result: Dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                duplicate_any = True
                if key in duplicate_flag_keys:
                    duplicate_flagged = True
                raise ValueError(f"duplicate key: {key}")
            result[key] = item
        return result

    try:
        parsed = json.loads(raw[obj_start:end_limit], object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        # A deeply nested body raises RecursionError out of the C decoder; on
        # the last-resort finalization rail that must degrade, not propagate.
        parsed = None
    if not isinstance(parsed, dict):
        parsed = None
    if parsed is None and not duplicate_any:
        # Contract: non-directive text comes back WHOLE. A structurally
        # balanced tail that fails to parse (single-quoted pseudo-JSON, a bare
        # word) is prose, and returning the truncated prefix here would hand a
        # future caller a silent tail loss. ANY duplicate-key rejection keeps
        # the split: that tail IS a strict-parser-refused directive shape, and
        # protocol-repair intent needs the prefix/tail boundary.
        return raw, None, False
    return prefix, parsed, duplicate_flagged


def run_cmd(
    cmd: List[str],
    cwd: Optional[pathlib.Path] = None,
    timeout: Optional[float] = None,
) -> str:
    # Tool output is PARSED (git error signatures, porcelain text), so it must not
    # depend on the operator's locale: a Russian-locale git answers «метка … уже
    # существует» where the code and its tests match "already exists".
    from ouroboros.git_observation import host_git_env
    from ouroboros.work_domain import run  # a command in a work folder runs as the work domain, never here

    res = run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
              env=host_git_env(), timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n\nSTDOUT:\n{res.stdout}\n\nSTDERR:\n{res.stderr}"
        )
    return res.stdout.strip()

def get_git_info(repo_dir: pathlib.Path) -> tuple[str, str]:
    """Branch and commit if known. In a package, only the commit the installer recorded."""
    from ouroboros.launch_roots import packaged_body, packaged_commit

    if packaged_body(repo_dir):
        return "", packaged_commit(repo_dir)

    def read_head(args: List[str], label: str) -> str:
        try:
            return run_cmd(["git", "rev-parse", *args, "HEAD"], cwd=repo_dir, timeout=2)
        except Exception:
            log.debug("Failed to get git %s", label, exc_info=True)
            return ""

    return read_head(["--abbrev-ref"], "branch"), read_head([], "SHA")

def sanitize_task_for_event(
    task: Dict[str, Any], drive_logs: pathlib.Path, threshold: int = 4000,
) -> Dict[str, Any]:
    """Sanitize task event logs while persisting full oversized text."""
    from ouroboros.recorded_text import sha256_recorded

    try:
        sanitized = task.copy()

        keys_to_strip = [k for k in sanitized.keys() if k.endswith("_base64")]
        for key in keys_to_strip:
            value = sanitized.pop(key)
            sanitized[f"{key}_present"] = True
            if isinstance(value, str):
                sanitized[f"{key}_len"] = len(value)

        # The origin text duplicates the canonical chat row; EVERY event copy —
        # top-level AND the metadata mirror a direct turn carries — is capped like
        # ``text`` (the durable full copy lives on the binding/record).
        origin_text = sanitized.get("origin_message_text")
        if isinstance(origin_text, str) and len(origin_text) > threshold:
            sanitized["origin_message_text"] = truncate_for_log(origin_text, threshold)
        metadata = sanitized.get("metadata")
        if isinstance(metadata, dict):
            nested = metadata.get("origin_message_text")
            if isinstance(nested, str) and len(nested) > threshold:
                metadata = dict(metadata)
                metadata["origin_message_text"] = truncate_for_log(nested, threshold)
                sanitized["metadata"] = metadata

        # A wake's delivery forms and row addresses (``consciousness_wake.bind_wake_observation``) grow with its
        # window; the task document and the stored source keep them, an event copy keeps only their sizes.
        wake = metadata.get("wake_observation") if isinstance(metadata, dict) else None
        if isinstance(wake, dict):
            bodies = {key for key, value in wake.items()
                      if key.endswith(("_text", "_rows", "_in_fallback")) and isinstance(value, (str, list))}
            kept = {key: value for key, value in wake.items() if key not in bodies}
            metadata = {**metadata, "wake_observation": {**kept, **{f"{key}_len": len(wake[key]) for key in bodies}}}
            sanitized["metadata"] = metadata

        # The event needs one contract; the live task keeps both mirrors.
        contract = sanitized.get("task_contract")
        if isinstance(metadata, dict) and contract and metadata.get("task_contract") == contract:
            sanitized["metadata"] = {key: value for key, value in metadata.items() if key != "task_contract"}

        text = task.get("text")
        if not isinstance(text, str):
            return sanitized

        text_len = len(text)
        text_hash = sha256_recorded(text)
        sanitized["text_len"] = text_len
        sanitized["text_sha256"] = text_hash

        if text_len > threshold:
            sanitized["text"] = truncate_for_log(text, threshold)
            sanitized["text_truncated"] = True
            try:
                task_id = task.get("id")
                filename = f"task_{task_id}.txt" if task_id else f"task_{text_hash[:12]}.txt"
                full_path = drive_logs / "tasks" / filename
                write_text(full_path, text)
                sanitized["text_full_path"] = f"tasks/{filename}"
            except Exception:
                log.debug("Failed to persist full task text to Drive during sanitization", exc_info=True)
        else:
            sanitized["text_truncated"] = False

        return sanitized
    except Exception:
        return dict(task) if isinstance(task, dict) else task  # a copy: the start record rebinds fields of the task


def count_routing_lists(event_task: Dict[str, Any]) -> Dict[str, Any]:
    """The event copy of a task whose start record already holds its routing lists whole (``agent``): each list
    of a decision turn's routing facts (``server_routing_context._decision_turn_metadata``: Main's manifest, a
    Project room's manifest, this chat's live roots) becomes its length ``<name>_len``; every other fact stays."""
    metadata = event_task.get("metadata") if isinstance(event_task, dict) else None
    counted = {}
    for key in ("main_routing_manifest", "project_routing_manifest", "current_chat"):
        if isinstance(metadata, dict) and isinstance(metadata.get(key), dict):
            counted[key] = {(f"{name}_len" if isinstance(value, list) else name):
                            (len(value) if isinstance(value, list) else value) for name, value in metadata[key].items()}
    return {**event_task, "metadata": {**metadata, **counted}} if counted else event_task


_SECRET_KEYS = frozenset([
    "token", "api_key", "apikey", "authorization", "secret", "password", "passwd", "passphrase",
])

_SECRET_PATTERNS = _re.compile(
    r'ghp_[A-Za-z0-9]{30,}'       # GitHub personal access token
    r'|gh[ousr]_[A-Za-z0-9]{30,}' # GitHub OAuth/user/server/refresh tokens
    r'|github_pat_[A-Za-z0-9_]{30,}'  # GitHub fine-grained personal access token
    r'|AKIA[0-9A-Z]{16}'          # AWS access key id
    r'|sk_live_[A-Za-z0-9]{24,}'  # Stripe live secret key
    r'|sk_test_[A-Za-z0-9]{24,}'  # Stripe test secret key
    r'|sk-ant-[A-Za-z0-9_\-]{30,}' # Anthropic API key
    r'|sk-or-[A-Za-z0-9\-]{30,}'  # OpenRouter API key
    r'|sk-proj-[A-Za-z0-9_\-]{30,}'  # OpenAI project key
    r'|sk-svcacct-[A-Za-z0-9_\-]{30,}'  # OpenAI service account key
    r'|sk-admin-[A-Za-z0-9_\-]{30,}'  # OpenAI admin key
    r'|gsk_[A-Za-z0-9]{30,}'      # Groq API key
    r'|sk-[A-Za-z0-9]{40,}'       # OpenAI API key
    r'|(?:(?<=bot)|\b)[0-9]{8,}:[A-Za-z0-9_\-]{20,}\b'  # Telegram bot token (digits:secret; matches the /bot<id>:<secret>/ URL form — no \b exists between 'bot' and a digit)
    r'|' + (OUROBOROS_INVITE_PATTERN := r'\bouroboros-invite:[123]:[A-Za-z0-9_\-]{16,}')  # shared with secret_masking
)
_SECRET_URL_CREDENTIAL_RE = _re.compile(
    r'(?i)\b(?:postgres|postgresql|mysql|mariadb|mongodb(?:\+srv)?|redis)://[^/\s:@]+:[^/\s@]+@'
)
_SECRET_KEY_NAME_RE = _re.compile(
    r'(?i)^(?:'
    r'token|access_token|refresh_token|auth_token|secret|secret_key|password|passwd|passphrase|authorization|'
    r'api[_-]?key|database_url|db_url|ouroboros_network_password|aws_access_key_id|aws_secret_access_key|stripe_secret_key|'
    r'[a-z0-9_-]+(?:[_-](?:token|secret|password|passwd|passphrase|api[_-]?key))'
    r')$'
)


def _secret_key_name(key: str) -> bool:
    raw = str(key or "").strip()
    snake = raw.lower() if raw.upper() == raw else _re.sub(r"(?<!^)(?=[A-Z])", "_", raw).lower()
    normalized = _re.sub(r"[^a-z0-9]+", "_", snake).strip("_")
    return bool(_SECRET_KEY_NAME_RE.match(normalized))


CREDENTIAL_HEADER_NAMES = frozenset({
    "authorization",
    "proxy-authorization",
    "api-key",
    "x-api-key",
    "x-goog-api-key",
    "anthropic-api-key",
    "openai-api-key",
    "cookie",
    "x-ouroboros-link",  # a linked Ouroboros's key, ``<link_id>.<secret>`` (peer_links)
    "x-ouroboros-invite",  # a one-time invitation token (peer_links)
})


def is_secret_key_name(key: Any) -> bool:
    """Public credential-name classifier shared by durable identity builders."""
    return _secret_key_name(str(key or ""))


def is_credential_header_name(key: Any) -> bool:
    """Whether a header is authentication state rather than route capability."""
    normalized = str(key or "").strip().lower()
    return normalized in CREDENTIAL_HEADER_NAMES or is_secret_key_name(normalized)


def sanitize_tool_result_for_log(result: str, *, walk=None, strict: bool = False) -> str:
    """Redact potential secrets before a public or durable projection. ``walk`` — an internal
    ``secret_masking.MaskWalk`` — keeps the selected Settings values' occurrences in view while these same rules and the
    same projection run; None is the established behaviour, byte for byte.

    ``strict`` is the durable diagnostic caller's own choice, not a mode of the rules: a projection that errors or does
    not answer with a text raises ``secret_masking.MaskingFailed`` (which carries a fixed sentence, never the text or
    its cause) instead of returning what the last completed step produced — a mask that cannot complete withholds
    rather than passes anything on. With no ``walk`` and no failure this is the same rule sequence, byte for byte."""
    if not isinstance(result, str):
        if strict:
            from ouroboros.secret_masking import MaskingFailed

            raise MaskingFailed("the conventional redactor was handed a non-text")
        return result
    from ouroboros.secret_masking import MaskingFailed, redact_pem_private_keys

    replace = walk.substitute if walk is not None else (lambda pattern, repl, text: pattern.sub(repl, text))
    redacted = replace(_SECRET_PATTERNS, "***REDACTED***", redact_pem_private_keys(result, walk=walk))
    redacted = replace(_SECRET_URL_CREDENTIAL_RE,
                       lambda match: match.group(0).split("://", 1)[0] + "://***REDACTED***@", redacted)
    try:
        from ouroboros.observability import redact_projection

        projected = redact_projection(redacted, walk=walk).value
    except MaskingFailed:
        raise  # a walk's refusal is never a licence to show or store the text it could not mask
    except Exception:
        if walk is not None or strict:
            raise MaskingFailed("the conventional redactor did not complete") from None
        log.debug("Failed to run observability redactor for tool result", exc_info=True)
    else:
        if isinstance(projected, str):
            return projected
        if strict:
            raise MaskingFailed("the conventional redactor did not answer with a text")
    return redacted


def sanitize_tool_args_for_log(
    fn_name: str, args: Dict[str, Any], threshold: int = 3000,
) -> Dict[str, Any]:
    """Sanitize tool arguments for logging: redact secrets, truncate large fields."""

    def _sanitize_value(key: str, value: Any, depth: int) -> Any:
        if depth > 3:
            return {"_depth_limit": True}
        if key.lower() in _SECRET_KEYS:
            return "*** REDACTED ***"
        if isinstance(value, str):
            if len(value) > threshold:
                return f"<TRUNCATED:{key}:{len(value)}ch:sha={sha256_text(value)[:12]}>"
            return value
        if isinstance(value, dict):
            return {k: _sanitize_value(k, v, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            sanitized = [_sanitize_value(key, item, depth + 1) for item in value[:50]]
            if len(value) > 50:
                sanitized.append({"_truncated": f"... {len(value) - 50} more items"})
            return sanitized
        try:
            json.dumps(value, ensure_ascii=False)
            return value
        except (TypeError, ValueError):
            log.debug("Failed to JSON serialize value in sanitize_tool_args", exc_info=True)
            return {"_repr": sanitize_tool_result_for_log(repr(value))}

    try:
        from ouroboros.redaction import redact_call_projection

        # Redact with the complete nested key context and the tool's own field rules before limiting
        # depth, list length or field size; a value alone loses DB_PASSWORD's (or a form fill's) meaning.
        projected = redact_call_projection(args, tool=fn_name).value
        return {k: _sanitize_value(k, v, 0) for k, v in projected.items()}
    except Exception:
        log.debug("Failed to sanitize tool arguments for logging", exc_info=True)
        return {"_error": "sanitization_failed"}


def truncate_review_artifact(text: str | None, limit: int = 4000) -> str:
    """Return a display-safe preview with explicit OMISSION NOTE, never silent clipping.

    A cut that saves fewer characters than its own omission marker is pure
    damage (the historical 60-char trace caps produced markers LONGER than the
    text they destroyed), so the marker length is the truncation floor: below
    it the text passes through whole (v6.70.0 owner-facing honesty invariant,
    docs/DEVELOPMENT.md "No silent truncation")."""
    text = str(text or "")
    if len(text) <= limit:
        return text
    marker = f"\n⚠️ OMISSION NOTE: truncated at {limit} chars; original length {len(text)}"
    if len(text) - limit <= len(marker):
        return text
    return text[:limit] + marker


def truncate_within_limit(text: str | None, limit: int) -> str:
    """A STRICT disclosed bound: the result NEVER exceeds ``limit`` characters,
    with the omission marker INSIDE the budget.

    For fields whose limit is a hard wire/prompt budget rather than a display
    preference. ``truncate_review_artifact``'s anti-waste floor deliberately lets
    a small overflow pass through whole and appends its marker BEYOND the limit —
    right for logs and previews, wrong for a bounded field: a 4050-char
    assignment field rode through at 4050 against a 4000 budget (sol #9 probe),
    and a 50k harness-authored header rode a "bounded" projection to 3x the tool
    budget. Disclosure survives — the marker states the cut and the original
    length — but the budget wins. A limit too small to hold the marker returns a
    bare prefix: at that scale the marker WOULD BE the content."""
    text = str(text or "")
    if len(text) <= limit:
        return text
    marker = f"\n⚠️ OMISSION NOTE: truncated at {limit} chars; original length {len(text)}"
    if limit <= len(marker):
        return text[:max(0, limit)]
    return text[: limit - len(marker)] + marker
