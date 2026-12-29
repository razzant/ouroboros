"""Keeps the private record of model calls: a small manifest each, the content stored by hash.

The JSONL logs stay UI/API-friendly and compact. Full decision-affecting
payloads live here as content-addressed bodies plus small call manifests that
point to them: a task's bodies in its private call container, a taskless
scope's as local private gzip blobs.
"""

from __future__ import annotations

import copy
import contextvars
from contextlib import contextmanager, nullcontext, suppress
import gzip
import hashlib
import logging
import json
import os
import pathlib
import re
import sqlite3
import stat
import uuid
import zlib
from typing import Any, Callable, Container, Dict, List, Optional, Tuple

from ouroboros import call_cards
from ouroboros.finalization_timing import (  # noqa: F401 — compatibility exports
    emit_finalization_timing, mark_last_answer, stamp_finalization_enqueue,
    task_timing, task_timing_scope, timed_phase, without_finalization_timing,
)
from ouroboros.redaction import RedactionResult, mask_for_log, projected_text, redact_call_record, redact_projection
from ouroboros.utils import (
    atomic_write_json,
    extract_trailing_json_object,
    replace_atomic,
    utc_now_iso,
)


OBSERVABILITY_DIR = "observability"
SCHEMA_VERSION = 1
_PRIVATE_FILE_MODE = 0o600
_PRIVATE_DIR_MODE = 0o700
_PROMOTION_MEMO = contextvars.ContextVar("child_ref_promotion_memo", default=None)
#: Call scopes that are no task (``openrouter_cost``, ``llm_stream``, ``review_substrate``): their bodies stay loose.
_TASKLESS_SCOPES = frozenset({"llm", "review"})
_REFUSED_CONTAINERS: set = set()  # the call containers whose refused write this process already logged
log = logging.getLogger(__name__)


@contextmanager
def child_ref_promotion_scope():
    """One copy/retry owns its memo; nested closure reads share it, jobs do not."""
    if _PROMOTION_MEMO.get() is not None:
        yield
        return
    token = _PROMOTION_MEMO.set({})
    try:
        yield
    finally:
        _PROMOTION_MEMO.reset(token)


def new_execution_id() -> str:
    return f"exec_{uuid.uuid4().hex}"


def new_call_id(prefix: str, unique: str = "") -> str:
    """``<prefix>_<32 hex>``; a 32-hex ``unique`` (a tool invocation id) is that suffix, so
    the record of one invocation has one address its readers can derive (#1376)."""
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", str(prefix or "call")).strip("_").lower()
    safe = safe or "call"
    return f"{safe}_{unique if re.fullmatch(r'[0-9a-f]{32}', str(unique)) else uuid.uuid4().hex}"


def _observability_dir(drive_root: pathlib.Path) -> pathlib.Path:
    """The drive's observability root as its writers spell it; a pure read creates nothing."""
    base = pathlib.Path(drive_root)
    if not base.is_absolute():
        raise ValueError("observability drive_root must be an absolute path")
    return (base / OBSERVABILITY_DIR).resolve(strict=False)


def _observability_root(drive_root: pathlib.Path) -> pathlib.Path:
    root = _observability_dir(drive_root)
    root.mkdir(parents=True, exist_ok=True)
    _chmod_private_dir(root)
    return root


def posix_private_modes_supported() -> bool:
    """Return true when chmod-style private modes are meaningful to assert."""

    return os.name == "posix"


def _chmod_private_dir(path: pathlib.Path) -> None:
    _chmod_private(path, _PRIVATE_DIR_MODE)


def _chmod_private(path: pathlib.Path, mode: int = _PRIVATE_FILE_MODE) -> None:
    """A right mode is only looked at: setting it again is a write that locks the path, and ``blobs/`` serves all works."""
    with suppress(OSError):
        if stat.S_IMODE(path.stat().st_mode) != mode:
            os.chmod(path, mode)


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")


def _held_gzip(path: pathlib.Path, size: int) -> bytes | None:
    from ouroboros.evidence_packs import read_loose_gzip

    with suppress(OSError, ValueError, EOFError, zlib.error):
        if stat.S_ISREG(path.lstat().st_mode):
            return read_loose_gzip(path, max_bytes=size)
    return None


def _publish_blob_file(path: pathlib.Path, raw: bytes) -> bool:
    """Publish private gzip-1 atomically, verifying reuse or a replace race. True when this call stored the bytes."""
    from ouroboros.task_custody import fence_publication

    held = _held_gzip(path, len(raw)) == raw
    fence_publication()
    stored = False
    if not held:
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            with gzip.open(tmp, "wb", compresslevel=1) as fh:
                fh.write(raw)
            _chmod_private(tmp)
            replace_atomic(tmp, path)
            stored = True
        except Exception:
            with suppress(OSError):
                tmp.unlink()
            # Windows can refuse a replace even though a concurrent writer published the same bytes.
            if _held_gzip(path, len(raw)) != raw:
                raise
    _chmod_private(path)
    return stored


def call_body_name(sha256: str, kind: str, *, shared: bool = False) -> str:
    """The name of a call body: ``<sha256>.<kind>``, a request view's skeleton ``<sha256>.json.shared``. Its loose
    file is ``observability/blobs/<name>.gz``; its row in the task's private call container is the name itself (raw
    bytes: the container compresses)."""
    return f"{sha256}.{kind}{'.shared' if shared else ''}"


def _call_task(task_id: Any) -> str:
    """The task whose private call container keeps a call's bodies, or ``""`` for a scope that is no task
    (``"llm"``, ``"review"``, ``system:ui_translation``): such bodies stay loose files."""
    from ouroboros.task_results import validate_task_id

    if str(task_id or "") in _TASKLESS_SCOPES:
        return ""
    try:
        return validate_task_id(task_id)
    except ValueError:
        return ""


def _store_bodies(drive_root: pathlib.Path, task_id: Any, bodies: Dict[str, bytes], *, source_id: str = "",
                  views=(), parts=None, section=nullcontext, container_only=False) -> tuple[set, bool, set]:
    """Return (new body names, used loose storage, reused whole digests). Taskless writes and refused transactions
    use gzip unless promotion requires a private row. There, a verified whole replaces its skeleton and unneeded
    parts. ``views`` gives (digest, kind, size, part digests); prune staged ``parts`` only after success."""
    from ouroboros.task_custody import PublicationClosed, fence_publication

    if not bodies:
        return set(), False, set()
    fence_publication()
    if task := _call_task(task_id):
        from ouroboros import task_source_store as tss

        container = tss.call_container_path(drive_root, task)
        try:
            _observability_root(drive_root)
            container.parent.mkdir(parents=True, exist_ok=True)
            _chmod_private_dir(container.parent)
            stored = tss.put_sources(drive_root, task, [
                {"path": name, "data": raw, "category": tss.OBSERVABILITY_BLOB_CATEGORY, "source_id": source_id}
                for name, raw in bodies.items()], container_path=container, section=section)
            _chmod_private(container)
            return {row["path"] for row in stored if row["stored_delta"]}, False, set()
        except (sqlite3.Error, OSError, tss.SourceContainerError) as exc:
            if container_only or isinstance(exc, PublicationClosed):
                raise
            fence_publication()  # a failed lock/write may finish after the generation closed
            if str(container) not in _REFUSED_CONTAINERS:
                _REFUSED_CONTAINERS.add(str(container))
                log.warning("Call container %s refused a write (%s: %s); the bodies of its calls are written as "
                            "loose files until it takes them again", container, type(exc).__name__, exc)
    elif container_only:
        raise ValueError("a private call row needs a real task")
    with section("blobs.loose"):
        directory = _observability_dir(drive_root) / "blobs"
        reused, keep_parts, skip = set(), set(), set()
        for digest, kind, size, members in views:
            whole = _held_gzip(path := directory / f"{call_body_name(digest, kind)}.gz", size)
            if whole is not None and len(whole) == size and hashlib.sha256(whole).hexdigest() == digest:
                fence_publication()
                _chmod_private(path)
                reused.add(digest)
                skip.add(call_body_name(digest, kind, shared=True))
            else:
                keep_parts.update(members)
        unused = parts.keys() - keep_parts if parts else ()
        skip.update(call_body_name(digest, "json") for digest in unused)
        fence_publication()
        if pending := [name for name in bodies if name not in skip]:  # no mkdir when the volume is full and all bodies are held
            _observability_root(drive_root)
            directory.mkdir(parents=True, exist_ok=True)
        _chmod_private_dir(directory)
        written = {name for name in pending if _publish_blob_file(directory / f"{name}.gz", bodies[name])}
        for digest in unused:
            del parts[digest]
        return written, True, reused


def _blob_ref(drive_root: pathlib.Path, digest: str, kind: str, size: int, task_id: Any = "", *,
              shared: bool = False, stored_loose: bool = False) -> Dict[str, Any]:
    """Keep the canonical loose address even when a task container holds the body (``compressed_size`` 0)."""
    directory = _observability_dir(drive_root) / "blobs"
    path = directory / f"{call_body_name(digest, kind)}.gz"
    size_on_disk = (directory / f"{call_body_name(digest, kind, shared=shared)}.gz").stat().st_size if stored_loose else 0
    task = _call_task(task_id)
    return {"sha256": digest, "path": str(path), "kind": kind, "encoding": "gzip", "size": size,
            "compressed_size": size_on_disk, **({"task_id": task} if task else {})}


def _view_body(payload: Any, bodies: Dict[str, bytes], parts: Dict[str, Dict[str, Any]], task_id: Any,
               views: dict | None, *, declared: Container[str] = ()) -> Tuple[str, int, bool]:
    """Stage a whole JSON body or a request view's skeleton and manifest parts (``shared_values``). Its ref
    describes the exact whole; already declared parts are referenced without staging their bodies again."""
    from ouroboros.shared_values import tokenize

    if views is None or (tokenized := tokenize(payload, _json_bytes)) is None:
        raw = _json_bytes(payload)
        digest = hashlib.sha256(raw).hexdigest()
        bodies[call_body_name(digest, "json")] = raw
        return digest, len(raw), False
    digest, size = tokenized.whole_digest()
    views[digest] = (digest, "json", size, tuple(tokenized.parts))
    task = _call_task(task_id)
    for key, raw in tokenized.parts.items():
        if key not in parts and key not in declared:
            bodies[call_body_name(key, "json")] = raw
            parts[key] = {"sha256": key, "kind": "json", "encoding": "gzip", "size": len(raw),
                          **({"task_id": task} if task else {})}
    bodies[call_body_name(digest, "json", shared=True)] = tokenized.skeleton
    return digest, size, True


def _count_new_parts(stored: set, parts: Dict[str, Dict[str, Any]]) -> None:
    """Parts stored for the first time count as the measured window's ``new_parts`` (``context_timing.counted``)."""
    from ouroboros.context_timing import counted

    for digest, ref in parts.items():
        if call_body_name(digest, "json") in stored:
            counted("new_parts", int(ref["size"]), key=digest)


def write_blob_bytes(drive_root: pathlib.Path, raw: bytes, *, kind: str = "json", task_id: Any = "") -> Dict[str, Any]:
    """Persist exact bytes as a content-addressed body: the one CAS write (``_store_bodies``)."""
    digest = hashlib.sha256(raw).hexdigest()
    _, loose, _ = _store_bodies(drive_root, task_id, {call_body_name(digest, kind): raw})
    return _blob_ref(drive_root, digest, kind, len(raw), task_id, stored_loose=loose)


def write_blob(drive_root: pathlib.Path, payload: Any, *, kind: str = "json", task_id: Any = "") -> Dict[str, Any]:
    """Persist a full private payload as a content-addressed body (a real task's in its call container)."""
    raw = _json_bytes(payload) if kind == "json" else str(payload).encode("utf-8", errors="replace")
    return write_blob_bytes(drive_root, raw, kind=kind, task_id=task_id)


def write_parts(drive_root: pathlib.Path, parts: Dict[str, bytes], *, task_id: Any = "") -> Dict[str, Dict[str, Any]]:
    """Store shared elements (``shared_values``) as the bodies of their bytes, each keyed by its sha256 as the
    tokenizer computed it, in one write (a real task's in one container transaction); bytes stored for the first time
    count as the window's ``new_parts`` (``context_timing.counted``). Returns each part's ref as a manifest lists it;
    no existence proof survives this operation."""
    task = _call_task(task_id)
    refs = {digest: {"sha256": digest, "kind": "json", "encoding": "gzip", "size": len(raw),
                     **({"task_id": task} if task else {})} for digest, raw in parts.items()}
    stored, _, _ = _store_bodies(drive_root, task_id, {call_body_name(digest, "json"): raw for digest, raw in parts.items()})
    _count_new_parts(stored, refs)
    return refs


def write_shared_blob(drive_root: pathlib.Path, payload: Any, parts: Dict[str, Dict[str, Any]], *,
                      task_id: Any = "") -> Dict[str, Any]:
    """``write_blob`` for a request view (``_view_body``): its skeleton and the parts it introduces in one write."""
    bodies, added, views = {}, {}, {}
    digest, size, shared = _view_body(payload, bodies, added, task_id, views, declared=parts)
    stored, loose, reused = _store_bodies(drive_root, task_id, bodies, views=views.values(), parts=added)
    ref = _blob_ref(drive_root, digest, "json", size, task_id, shared=shared and digest not in reused, stored_loose=loose)
    _count_new_parts(stored, added)
    parts.update(added)
    return ref


#: Record families whose documents are request views: a task's transcript and tool schemas, repeated
#: by every call of the task. Their elements are stored once (``write_shared_blob``); every other
#: record (tool calls, responses, reviews) is written whole.
SHARED_ELEMENT_CALL_TYPES = frozenset({"llm_request", "physical_llm_candidate", "llm_claudexor_request"})
#: One tool call's own records, whose arguments are masked as a call (``redaction.redact_call_record``).
TOOL_CALL_TYPES = frozenset({"tool_dispatch", "tool_call", "tool_timeout"})
#: (drive root, task) -> (the parts a manifest of this process listed, their redaction facts: ``redaction.part_fact``)
_TASK_PARTS: Dict[Tuple[str, str], Tuple[set, dict]] = {}
_TASK_PARTS_TASKS = 16  # tasks this process remembers; forgetting one costs a fuller manifest and its parts' scans again


def task_parts(drive_root: pathlib.Path, task_id: str) -> Tuple[set, dict]:
    """What this process knows of a task's parts: the ones a manifest listed and their redaction facts, which the
    request records and the working checkpoint share (a part either one met is not scanned again)."""
    key = (str(drive_root), str(task_id))
    known = _TASK_PARTS.get(key)
    if known is None:
        while len(_TASK_PARTS) >= _TASK_PARTS_TASKS:
            del _TASK_PARTS[next(iter(_TASK_PARTS))]
        known = _TASK_PARTS[key] = (set(), {})
    return known


def read_blob_ref(
    drive_root: pathlib.Path,
    ref: Dict[str, Any],
    *,
    expected_kind: str = "json",
    max_bytes: int | None = None,
    raw_bytes: bool = False,
    admit: Callable[[pathlib.Path], None] | None = None,
    task_id: str | None = None,
    wait_container: bool = False,
    prefer_loose: bool = False,
) -> Any:
    """Read and verify a content-addressed blob in task containers, loose files or packs.
    Retained child roots named by the ref are considered too. Only ``max_bytes`` allows a ref without
    a recorded size; ``raw_bytes`` returns verified bytes. ``admit`` sees each physical file before
    it is opened. ``prefer_loose`` chooses loose files first for admitted task reads;
    ``wait_container`` takes precedence and opts into a bounded first container read."""
    from ouroboros.evidence_packs import blob_bytes, blob_ref_fields

    _sha256, kind, size = blob_ref_fields(ref)
    if size < 0 and max_bytes is None:
        raise ValueError("observability blob ref has no valid size")
    raw = blob_bytes(drive_root, ref, expected_kind=expected_kind, max_bytes=max_bytes, admit=admit, task_id=task_id,
                     prefer_loose=prefer_loose, **({"wait_container": True} if wait_container else {}))
    if raw_bytes:
        return raw
    return json.loads(raw.decode("utf-8")) if kind == "json" else raw.decode("utf-8", errors="replace")


def container_blob_bytes(
    root: pathlib.Path,
    ref: Dict[str, Any],
    *,
    expected_kind: str | None = None,
    max_bytes: int | None = None,
    admit: Callable[[pathlib.Path], None] | None = None,
    task_id: str | None = None,
    _skeleton_out: list[bytes] | None = None,
    _confine_loose: bool = False,
) -> Optional[bytes]:
    """The verified bytes of a body held in its task's private call container at ``root``, or ``None`` when there is
    no such container or row. The task is ``task_id``, else the ref's own ``task_id``. ``admit`` sees the container
    before it is opened; what it raises propagates. ``expected_kind`` and ``max_bytes`` are honoured, and the bytes
    verified against the ref's sha256 and size, as ``evidence_packs.blob_bytes`` honours and verifies them for a loose
    file. A request view's skeleton is spliced with its parts read from the same container, in one read; a part the
    container lacks is read loose or packed (``evidence_packs.blob_bytes`` without the task: this container is not
    opened again; a walk's part cache answers a part it already read), and one nothing holds raises
    ``FileNotFoundError``. ``_skeleton_out`` receives the actual skeleton only after the whole verifies."""
    from ouroboros import task_source_store as tss
    from ouroboros.evidence_packs import EvidenceCorrupt, blob_ref_fields, shared_part_reader
    from ouroboros.shared_values import splice_chunks

    sha256, kind, size = blob_ref_fields(ref)
    if expected_kind is not None and kind != expected_kind:
        raise ValueError("observability blob ref has an unexpected kind or encoding")
    if max_bytes is not None and size > max_bytes:
        raise ValueError("blob exceeds byte limit")
    task = _call_task(task_id or ref.get("task_id"))
    if not task:
        return None
    container = tss.call_container_path(root, task)
    if admit is not None:
        try:
            container.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        admit(container)
    with tss._ro_conn(root, task, container, txn=True) as (conn, _path, _rel):
        if conn is None:
            return None

        def row(name: str, limit: int | None) -> Optional[bytes]:
            snapshot = tss._read_snapshot_chunks(conn, name, include_retired=False)
            try:
                return None if snapshot is None else tss._snapshot_bytes(snapshot, name, max_bytes=limit)
            except tss.SourceSizeExceeded as exc:
                raise ValueError("blob exceeds byte limit") from exc
            except ValueError as exc:
                raise EvidenceCorrupt(f"evidence_corrupt: call body {name} failed verification") from exc

        raw, skeleton = row(call_body_name(sha256, kind), max_bytes), None
        if raw is None and kind == "json":
            skeleton = row(call_body_name(sha256, kind, shared=True), None)
            if skeleton is not None:
                fallback = shared_part_reader(root, max_bytes=max_bytes, admit=admit, task_id=task,
                                              inside_container=True, _confine_loose=_confine_loose)

                def part(digest: str) -> bytes:
                    found = row(call_body_name(digest, "json"), max_bytes)
                    return fallback(digest) if found is None else found

                raw = splice_chunks((skeleton,), part, limit=max_bytes, context=f"view {sha256[:12]}")
    if raw is None:
        return None
    if size not in (-1, len(raw)) or hashlib.sha256(raw).hexdigest() != sha256:
        raise EvidenceCorrupt("evidence_corrupt: observability blob ref failed size or sha256 verification")
    if _skeleton_out is not None and skeleton is not None:
        _skeleton_out.append(skeleton)
    return raw


def container_parts(root: pathlib.Path, task_id: Any, digests: List[str], *,
                    limit: int = 8 << 20) -> Tuple[Dict[str, Optional[bytes]], int]:
    """``(found, covered)``: of the first ``covered`` positions in ``digests`` (repeats included), ``found`` maps each
    digest read to the bytes of its direct ``<digest>.json`` row in ``task_id``'s private call container (pieces, row
    and requested sha256 verified), else ``None``, all in one transaction that never waits and stops before a part that
    would carry it past ``limit`` bytes (the first is always read). A part without such a row or a busy or unreadable
    container gives no verdict: the caller reads that part alone (``evidence_packs.blob_bytes``), whose typed outcome
    stands at its own position. Callers must already allow the private SQLite container; no admission runs here."""
    from ouroboros import task_source_store as tss
    from ouroboros.store import acquisition_budget

    found: Dict[str, Optional[bytes]] = {}
    task = _call_task(task_id) if digests else ""
    if not task:
        return found, len(digests)
    container, held, covered = tss.call_container_path(root, task), 0, 0
    try:
        with acquisition_budget(0), tss._ro_conn(root, task, container, txn=True) as (conn, _path, _rel):
            for digest in digests if conn is not None else ():
                if digest not in found:
                    name = call_body_name(digest, "json")
                    snapshot = tss._read_snapshot_chunks(conn, name, include_retired=False)
                    if snapshot is not None and covered and held + snapshot[0] > limit:
                        return found, covered
                    found[digest] = None
                    if snapshot is not None and snapshot[1] == digest:
                        try:
                            found[digest] = tss._snapshot_bytes(snapshot, name, max_bytes=snapshot[0])
                            held += snapshot[0]
                        except ValueError:  # this row failed verification: the part's own read names it
                            pass
                covered += 1
    except (sqlite3.Error, OSError, ValueError):  # busy, locked or unreadable now: nothing waited
        pass
    return found, len(digests)


def export_call_bodies_for_older_body(drive: Any, target_kind: str, report: Dict[str, Any]) -> None:
    """The private call containers' share of the export at a version switch (``store_switch._export_drive``): a body
    that reads call bodies only as loose files (``BEFORE_CONTAINERS``, ``STEP_1``) gets them back as private gzip
    files at their names under ``observability/blobs/`` of their own drive. On a child drive that is every body (an
    older body settles and removes the drive without knowing its call containers); on the root, the bodies of the
    tasks that are not over (``task_source_export._task_over``). A loose file holding the same bytes is kept, a
    differing one replaced; no row is deleted; a container that cannot be read or written is recorded in
    ``report["skipped_containers"]`` and the rest go on. A ``CURRENT`` body reads the containers: nothing is written."""
    from ouroboros import task_source_export as tse, task_source_store as tss

    if target_kind == tse.CURRENT:
        return
    drive = pathlib.Path(drive)
    folder = _observability_dir(drive) / "call_containers"
    try:
        containers = sorted(folder.glob("*.sqlite"))
    except OSError as exc:
        report.setdefault("skipped_containers", []).append(tse._skip_record("", folder, exc))
        return
    for container in containers:
        task = container.stem
        try:
            child = tss._child_drive_target(tss.container_path_for_task(drive, task)) is not None
            if not child and tse._task_over(drive, task):
                continue
            for row in tss.list_sources(drive, task, category=tss.OBSERVABILITY_BLOB_CATEGORY,
                                        container_path=container):
                raw = tss.get_source_bytes(drive, task, row["path"], container_path=container)
                if raw is None:
                    continue
                target = _observability_root(drive) / "blobs" / f"{row['path']}.gz"
                target.parent.mkdir(exist_ok=True)
                _chmod_private_dir(target.parent)
                if _publish_blob_file(target, raw):
                    report["call_bodies"] = report.get("call_bodies", 0) + 1
                    report["bytes"] = report.get("bytes", 0) + len(raw)
        except (sqlite3.Error, OSError, ValueError) as exc:
            report.setdefault("skipped_containers", []).append(tse._skip_record(task, container, exc))


def _ref_path(drive_root: pathlib.Path, ref: dict, relative: pathlib.Path, task_id: str = "") -> pathlib.Path:
    """Use an exact canonical locator only when the recorded locator is missing.

    Existing out-of-scope files and corrupt bytes never get a second candidate.
    A retired alias must still spell the same store suffix; no disk search.
    ``relative`` is the physical (sanitized) suffix; ``task_id`` the call's exact owner.
    The caller verifies the captured digest and identity after resolution.
    """
    base = pathlib.Path(drive_root)
    root = _observability_dir(base)
    local = root.joinpath(relative)
    original = pathlib.Path(str(ref.get("path") or ""))
    suffix = (OBSERVABILITY_DIR, *relative.parts)
    try:
        path = original.resolve(strict=True)
    except FileNotFoundError:
        if not original.is_absolute() or original.parts[-len(suffix):] != suffix:
            raise ValueError("observability ref points outside its drive")
        path = local.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        from ouroboros.source_retention import retained_child_root

        if path.parts[-len(suffix):] != suffix:
            raise ValueError("observability ref points outside its drive") from exc
        child = pathlib.Path(*path.parts[:-len(suffix)])
        task_id = task_id or (relative.parts[1] if relative.parts[0] == "calls" else "")
        if not retained_child_root(base, child, task_id):
            # A captured old locator may name a retired reader root. Only an
            # already-held exact CAS object may resolve it locally; never read
            # the foreign path. Manifest versions have their own digest reader.
            if relative.parts[0] != "blobs" or not local.is_file():
                raise ValueError("observability ref points outside its drive") from exc
            path = local
    return path


def _blob_ref_path(drive_root: pathlib.Path, ref: dict) -> pathlib.Path:
    digest, kind = str(ref.get("sha256") or ""), str(ref.get("kind") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or kind not in {"json", "txt", "bin"}:
        raise ValueError("observability blob ref has no valid sha256 or kind")
    blob_relative = pathlib.Path("blobs") / f"{digest}.{kind}.gz"
    root = (pathlib.Path(drive_root) / OBSERVABILITY_DIR).resolve(strict=False)
    local = root / blob_relative
    if local.is_file():
        resolved = local.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError("observability ref points outside its drive")
        return resolved
    return _ref_path(drive_root, ref, blob_relative)


def read_call_manifest_ref(
    drive_root: pathlib.Path,
    ref: dict,
    *,
    task_id: str,
    admit: Callable[[pathlib.Path], None] | None = None,
    max_bytes: int | None = None,
    call_types: Tuple[str, ...] | None = None,
    with_raw: bool = False,
    prefer_loose: bool = False,
    loose_only: bool = False,
) -> dict | tuple[bytes, dict]:
    """Read one exact task/call manifest, including a retired store alias.

    Admission checks logical version addresses and physical copies; its refusals propagate. Filesystem EACCES
    becomes a path-free OSError. ``loose_only`` skips the lookup in containers and by version, ``prefer_loose`` orders
    it. Reads can be byte/family-bounded; ``with_raw`` also returns verified bytes without rereading or reserialization.
    """
    call_id = str(ref.get("call_id") or "")
    # System scopes (system:ui_translation, system:update_letter) use the
    # same writer, whose filename is sanitized but whose identity stays exact.
    safe_task = call_manifest_path(drive_root, str(task_id), call_id).parent.name
    if not call_id or not task_id or any(re.fullmatch(r"[A-Za-z0-9_.-]+", value) is None
                          or value in {".", ".."} for value in (safe_task, call_id)):
        raise ValueError("observability call manifest task/call identity mismatch")
    expected_sha = str(ref.get("sha256") or "")
    if not expected_sha:
        raise ValueError("observability call manifest ref has no sha256")
    admission_refused = False

    def admitted(target: pathlib.Path) -> None:  # marks admit's own refusal, here and in the version fallback
        nonlocal admission_refused
        try:
            if admit is not None:
                admit(target)
        except PermissionError:
            admission_refused = True
            raise

    try:
        path = _ref_path(drive_root, ref, pathlib.Path("calls") / safe_task / f"{call_id}.json", str(task_id))
        admitted(path)
        raw = call_cards.file_bytes(path, max_bytes)
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError("observability call manifest ref failed sha256 verification")
    except (OSError, ValueError) as original_error:
        raw, failure, absent = None, original_error, isinstance(original_error, FileNotFoundError)
        def moved() -> bytes:  # the card at this very address, in its finished task's container
            own = call_manifest_path(drive_root, str(task_id), call_id)
            found = call_cards.moved(own, max_bytes=max_bytes, admit=admitted, again=absent)
            if found is None or hashlib.sha256(found).hexdigest() != expected_sha:
                raise FileNotFoundError(own)
            admitted(own)
            return found

        def version() -> bytes:
            from ouroboros.evidence_packs import blob_bytes
            from ouroboros.source_retention import manifest_version_ref

            admitted(pathlib.Path((kept := manifest_version_ref(pathlib.Path(drive_root), expected_sha))["path"]))
            return blob_bytes(drive_root, kept, expected_kind="txt", max_bytes=max_bytes, task_id=str(task_id),
                              admit=admitted if admit is not None else None, prefer_loose=prefer_loose)

        for place in () if admission_refused or loose_only else (version, moved) if prefer_loose else (moved, version):
            try:
                if raw is None and not admission_refused:
                    raw = place()
            except (OSError, ValueError, sqlite3.Error) as exc:  # the other place may hold it still
                if not isinstance(exc, FileNotFoundError) and (admission_refused or failure is original_error):
                    failure = exc
        if raw is None:
            if isinstance(failure, PermissionError) and not admission_refused:
                # One message argument: OSError(errno.EACCES, ...) would construct a PermissionError again.
                raise OSError("observability call manifest is unreadable now: PermissionError") from failure
            raise failure
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict) or str(manifest.get("task_id") or "") != str(task_id) or str(manifest.get("call_id") or "") != call_id:
        raise ValueError("observability call manifest task/call identity mismatch")
    if call_types is not None and str(manifest.get("call_type") or "") not in frozenset(call_types):
        raise ValueError("observability call manifest family mismatch")
    return (raw, manifest) if with_raw else manifest


class ObservabilityPromotionSourceError(ValueError):
    """A child observability ref cannot be verified for canonical promotion."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = str(reason)


def _promotion_source_error(exc: Exception) -> ObservabilityPromotionSourceError:
    message = str(exc)
    if isinstance(exc, FileNotFoundError):
        reason = "source_missing"
    elif "size or sha256 verification" in message:
        reason = "digest_mismatch"
    elif "outside its drive" in message:
        reason = "invalid_scope"
    elif (
        "unexpected kind or encoding" in message
        or "no valid size" in message
        or "no sha256" in message
    ):
        reason = "invalid_ref"
    else:
        reason = "source_unreadable"
    return ObservabilityPromotionSourceError(reason, message or type(exc).__name__)


def _retain_single_ref(source_drive_root, canonical_drive_root, ref, *, task_id="observability"):
    from ouroboros.source_retention import retain_tree

    state = {"schema_version": 1, "status": "complete", "promoted_ref_count": 0,
             "promoted_source_handle_count": 0, "pending_refs": [], "unavailable_refs": []}
    with child_ref_promotion_scope():
        retained = retain_tree(ref, canonical_drive_root, source_drive_root, task_id, state)
    if state["unavailable_refs"]:
        reason = state["unavailable_refs"][0].get("reason", "source_unreadable")
        raise ObservabilityPromotionSourceError(reason, reason)
    if state["pending_refs"]:
        raise OSError(state["pending_refs"][0].get("reason", "source retention incomplete"))
    return retained


def promote_call_manifest_ref(source_drive_root, canonical_drive_root, ref, *, task_id):
    """Retain the exact manifest version and its marked call-id projection."""
    return _retain_single_ref(source_drive_root, canonical_drive_root, ref, task_id=task_id)


def promote_task_source_ref(source_drive_root, canonical_drive_root, ref, *, task_id):
    """Retain an actor source and its owned closure before publishing its address."""
    return _retain_single_ref(source_drive_root, canonical_drive_root, ref, task_id=task_id)


# A tuple in written order, never a set: every process walks these fields in the
# same order (a frozenset of str follows the per-process hash seed).
_PUBLISHED_CHILD_REF_FIELDS = (
    "trace_refs",
    "loop_outcome",
    "review_evidence",
    "review_projection",
    "completion_observations",
    "owner_wait",
    "verification_ledger",
    "root_phase_checkpoint",
    "plan_review_state",
    "plan_record",
    "artifacts",
    "artifact_bundle",
    "task_contract", "attachment_manifest", "attachment_manifest_ref",
)
_SOURCE_HANDLES_SUBDIR = "source_handles"
_TASK_SOURCE_MARKERS = ("FULL_RESULT_SOURCE_JSON=", "PRODUCER_RESULT_SOURCE_JSON=")
_SERVICE_REF_TOOLS = frozenset({"service_logs", "stop_service"})
# Host carriers written by process_tool_results and persist_call. Payloads and
# tool arguments are data, even when they contain a valid reference shape.
TOOL_SOURCE_REF_FIELDS = ("result_source_ref", "producer_source_ref")
CALL_SOURCE_REF_FIELDS = ("manifest_ref", "redacted_projection_ref")


def _promotion_fact(ref: Any, reason: str = "") -> Dict[str, Any]:
    item = ref if isinstance(ref, dict) else {}
    fact = {
        key: item[key]
        for key in ("kind", "call_id", "sha256", "size", "path", "owner_task_id", "source_error_type")
        if item.get(key) not in (None, "")
    }
    if reason:
        fact["reason"] = str(reason)
    return fact


def _append_promotion_fact(rows: List[Dict[str, Any]], fact: Dict[str, Any]) -> None:
    identity = json.dumps(fact, ensure_ascii=False, sort_keys=True, default=str)
    if all(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) != identity for row in rows):
        rows.append(fact)


def _typed_unavailable_ref(ref: Any, reason: str) -> Dict[str, Any]:
    item = ref if isinstance(ref, dict) else {}
    return {
        "availability": "unavailable",
        "reason": str(reason),
        "source": "child_task_storage",
        **{
            key: item[key]
            for key in ("kind", "call_id", "sha256", "size", "encoding", "root")
            if item.get(key) not in (None, "")
        },
    }


def restore_recorded_task_source_gaps(value: Any, promotion: Any, owner_task_id: str) -> Any:
    """Give a legacy path-less task_source gap the address its own row recorded.

    Retention once replaced whole ``task_source`` carriers with the
    ``_typed_unavailable_ref`` shape while the promotion fact kept the path. A gap
    regains its compact handle only when this owner's ``unavailable_refs`` record
    exactly one relative path for its sha256 and size; the ordinary reader then
    verifies the bytes. Nothing is guessed, scanned or written here, and ``value``
    itself returns when the row records no candidate path.
    """
    facts = promotion.get("unavailable_refs") if isinstance(promotion, dict) else None
    recorded: Dict[tuple, set] = {}
    for fact in facts if isinstance(facts, list) else ():
        try:
            if (fact.get("kind") == "task_source" and fact.get("sha256") and fact.get("path")
                    and str(fact.get("owner_task_id") or "") == str(owner_task_id)
                    and not pathlib.PurePosixPath(str(fact["path"])).is_absolute()):
                recorded.setdefault((str(fact["sha256"]), int(fact["size"])), set()).add(str(fact["path"]))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue  # a malformed fact records no address
    if not recorded:
        return value

    def restore(item: Any) -> Any:
        if isinstance(item, list):
            return [restore(child) for child in item]
        if not isinstance(item, dict):
            return item
        if (item.get("kind") != "task_source" or item.get("availability") != "unavailable"
                or item.get("source") != "child_task_storage" or item.get("path")):
            return {key: restore(child) for key, child in item.items()}
        try:
            paths = recorded.get((str(item.get("sha256") or ""), int(item["size"])), set())
        except (KeyError, TypeError, ValueError):
            paths = set()
        if len(paths) != 1:
            return item  # no recorded path, or several: the gap stays a gap
        return {"kind": "task_source", "root": item.get("root") or "artifact_store",
                "path": next(iter(paths)), "size": int(item["size"]), "sha256": item["sha256"]}

    return restore(value)


def _is_blob_ref(value: Any) -> bool:
    return bool(
        isinstance(value, dict)
        and value.get("path")
        and value.get("sha256")
        and value.get("kind") in {"json", "txt"}
        and value.get("encoding") == "gzip"
    )


def _is_manifest_ref(value: Any) -> bool:
    return bool(
        isinstance(value, dict)
        and value.get("path")
        and value.get("sha256")
        and value.get("call_id")
        and str(value.get("path") or "").endswith(".json")
    )


def _is_task_source_ref(value: Any) -> bool:
    return bool(isinstance(value, dict) and value.get("kind") == "task_source"
                and value.get("availability") != "unavailable")


def _task_source_failure_reason(exc: Exception) -> str:
    message = str(exc)
    if isinstance(exc, FileNotFoundError):
        return "source_missing"
    if "size verification" in message or "sha256 verification" in message:
        return "digest_mismatch"
    if "escapes" in message or "symlink" in message:
        return "invalid_scope"
    if isinstance(exc, (TypeError, ValueError)):
        return "invalid_ref"
    return "source_unreadable"


def _promote_task_source_ref(parent_root, child_root, task_id, ref, state):
    """The source graph owner keeps captured bytes separate from placement."""
    from ouroboros.source_retention import active_walk, retain_tree

    walk = active_walk()
    return walk.reference(ref, task_id) if walk is not None else retain_tree(
        ref, parent_root, child_root, task_id, state)


def _promote_known_observability_ref(parent_root, child_root, task_id, ref, state, *, carrier="metadata"):
    from ouroboros.source_retention import active_walk, retain_tree

    walk = active_walk()
    return walk.reference(ref, task_id, carrier) if walk is not None else retain_tree(
        ref, parent_root, child_root, task_id, state, carrier=carrier)


def _rewrite_service_result(
    text: str,
    parent_root: pathlib.Path,
    child_root: pathlib.Path,
    task_id: str,
    state: Dict[str, Any],
) -> str:
    start = str(text).find("{")
    if start < 0:
        return text
    prefix, encoded = str(text)[:start], str(text)[start:]
    try:
        parsed = json.loads(encoded)
    except (TypeError, ValueError):
        return text
    if not isinstance(parsed, dict):
        return text
    # services.py owns only these log carriers; tail/error text is process data.
    for carrier in (parsed, parsed.get("log_finalization")):
        if isinstance(carrier, dict) and _is_blob_ref(carrier.get("full_log_ref")):
            carrier["full_log_ref"] = _promote_known_observability_ref(
                parent_root, child_root, task_id, carrier["full_log_ref"], state, carrier="response_ref")
    from ouroboros.source_retention import active_walk
    walk = active_walk()
    return text if walk is not None and walk.discovering else prefix + json.dumps(parsed, ensure_ascii=False, indent=2)


def _retain_task_source_markers(
    text: str,
    parent_root: pathlib.Path,
    child_root: pathlib.Path,
    task_id: str,
    state: Dict[str, Any],
    *, tool_call_id: str,
) -> str:
    """Retain only the host tool envelope's own call-bound result sources.

    The text returns byte-identical: a marker carries the reference exactly as
    its producer wrote it (spacing, key order, line ending), never re-serialized.
    """
    for line in str(text).splitlines(keepends=True):
        body = line.rstrip("\r\n")
        marker = next((prefix for prefix in _TASK_SOURCE_MARKERS if body.startswith(prefix)), None)
        if marker is None:
            continue
        try:
            ref = json.loads(body[len(marker):])
        except (TypeError, ValueError):
            continue
        # Text alone is not authority. The enclosing host tool message binds
        # this envelope to the source writer's exact task/call identity. A
        # marker quoted by another call, user, assistant or argument is data.
        source_id = tool_call_id + (".producer" if marker == "PRODUCER_RESULT_SOURCE_JSON=" else "")
        source_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id).strip("._")[:160]
        if (_is_task_source_ref(ref) and tool_call_id
                and ref.get("path") == f"source_handles/tool_results/{source_id}-{ref.get('sha256')}.txt"):
            _promote_task_source_ref(parent_root, child_root, task_id, ref, state)
    return text


def _rewrite_service_payload(
    payload: Any,
    parent_root: pathlib.Path,
    child_root: pathlib.Path,
    task_id: str,
    state: Dict[str, Any],
    *, carrier: str = "metadata",
) -> Any:
    if not isinstance(payload, dict):
        return payload
    rewritten = copy.deepcopy(payload)
    if carrier == 'metadata' and str(rewritten.get("tool") or "") in _SERVICE_REF_TOOLS and isinstance(
        rewritten.get("result"), str
    ):
        rewritten["result"] = _rewrite_service_result(
            rewritten["result"], parent_root, child_root, task_id, state,
        )
    return _rewrite_child_ref_tree(rewritten, parent_root, child_root, task_id, state, carrier=carrier)


def _rewrite_child_ref_tree(
    value: Any,
    parent_root: pathlib.Path,
    child_root: pathlib.Path,
    task_id: str,
    state: Dict[str, Any],
    *, carrier: str = "metadata",
) -> Any:
    from ouroboros.source_retention import active_walk, retain_tree

    if active_walk() is None:
        return retain_tree(value, parent_root, child_root, task_id, state, carrier=carrier)
    from ouroboros.review_source_closure import retain_contract, source_carrier, source_owner

    if not carrier:
        return value  # Artifact placement has its own owner; no implicit JSON closure.
    if carrier in {"metadata", "response_ref"} and (_is_blob_ref(value) or _is_manifest_ref(value)):
        return _promote_known_observability_ref(parent_root, child_root, task_id, value, state, carrier=carrier)
    if carrier == "metadata" and _is_task_source_ref(value):
        return _promote_task_source_ref(parent_root, child_root, task_id, value, state)
    if isinstance(value, dict):
        if carrier == "message" and value.get("role") == "tool" and isinstance(value.get("content"), str):
            return {**value, "content": _retain_task_source_markers(value["content"], parent_root,
                child_root, task_id, state, tool_call_id=str(value.get("tool_call_id") or ""))}
        if carrier == "contract":
            original = value.get("attachment_manifest_ref")
            if _is_task_source_ref(original):
                _promote_task_source_ref(parent_root, child_root, task_id, original, state)
            placed = retain_contract(value, child_root, parent_root, task_id, state)
            if not active_walk().discovering:
                value = placed  # Only the mutable request projection rebinds addresses.
        return {
            key: _rewrite_child_ref_tree(item, parent_root, child_root,
                source_owner(key, item, task_id, carrier=carrier, root=parent_root), state, carrier=role)
            if (role := source_carrier(value, key, carrier)) else item
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_rewrite_child_ref_tree(item, parent_root, child_root, task_id, state, carrier=carrier)
                for item in value]
    return value


def promote_child_task_refs(
    parent_drive_root: pathlib.Path,
    child_drive_root: pathlib.Path,
    task_id: str,
    child_result: Dict[str, Any],
    *, retry_only: bool = False,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Promote the bounded, task-owned ref closure published by child copy-back."""
    with child_ref_promotion_scope():
        parent_root = pathlib.Path(parent_drive_root)
        child_root = pathlib.Path(child_drive_root)
        rewritten = copy.deepcopy(child_result)
        state: Dict[str, Any] = {
            "schema_version": 1,
            "status": "complete",
            "promoted_ref_count": 0,
            "promoted_source_handle_count": 0,
            "pending_refs": [],
            "unavailable_refs": [],
        }
        from ouroboros.artifacts import promote_task_attachment_refs
        pending_inputs = any(row.get("kind") == "task_attachment" for row in
                             (child_result.get("child_ref_promotion") or {}).get("pending_refs", []) if isinstance(row, dict))
        initially_deferred = any(row.get("kind") == "history_retention_deferred"
                                 and row.get("reason") == "background_history_retention" for row in
                                 (child_result.get("child_ref_promotion") or {}).get("pending_refs", []) if isinstance(row, dict))
        if not retry_only or pending_inputs or initially_deferred:
            promote_task_attachment_refs(parent_root, child_root, task_id, rewritten, state)
        from ouroboros.history_retention import carry_raw_evidence
        carry_raw_evidence(parent_root, child_root, task_id, state)
        for key in _PUBLISHED_CHILD_REF_FIELDS:
            if key in {"task_contract", "attachment_manifest", "attachment_manifest_ref"}:
                continue  # Input JSON and its file closure have one attachment-aware owner.
            if key in rewritten:
                from ouroboros.review_source_closure import source_carrier

                # A legacy gap regains the address its own facts recorded; the walk verifies the bytes.
                rewritten[key] = _rewrite_child_ref_tree(
                    restore_recorded_task_source_gaps(rewritten[key], child_result.get("child_ref_promotion"), task_id),
                    parent_root, child_root, task_id, state,
                    carrier=source_carrier(rewritten, key, 'task_result'),
                )
        artifacts = rewritten.get("artifacts")
        if isinstance(artifacts, list):
            from ouroboros.headless import _copy_child_artifacts_to_parent
            from ouroboros.workspace_capture_result import rebuild_artifact_bundle

            # A retry takes the rows whose copy failed, a lost file's too: it may stand there again.
            selected = [row for row in artifacts if isinstance(row, dict) and (
                not retry_only or initially_deferred or row.get("copy_status") == "failed")]
            if selected:
                copied = _copy_child_artifacts_to_parent(parent_root, task_id, child_root, selected, promotion=state)
                iterator = iter(copied)
                rewritten["artifacts"] = ([next(iterator) if row in selected else row for row in artifacts]
                                          if retry_only else copied)
                rewritten["artifact_bundle"] = rebuild_artifact_bundle(rewritten)
        from ouroboros.source_retention import retention_walk

        with retention_walk(parent_root, child_root, state) as walk:
            walk.inventory(task_id)
        if state["pending_refs"]:
            state["status"] = "incomplete"
        return rewritten, state


def promote_child_task_ref_patch(
    parent_drive_root: pathlib.Path,
    child_drive_root: pathlib.Path,
    task_id: str,
    canonical_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Return only ref-bearing canonical fields for a pending retry write."""

    rewritten, state = promote_child_task_refs(
        parent_drive_root,
        child_drive_root,
        task_id,
        canonical_result, retry_only=True,
    )
    patch = {
        key: rewritten[key]
        for key in _PUBLISHED_CHILD_REF_FIELDS
        if key in rewritten
    }
    patch["child_ref_promotion"] = state
    if rewritten.get("metadata") != canonical_result.get("metadata"):
        patch["metadata"] = rewritten["metadata"]
    return patch


def call_manifest_directory(drive_root: pathlib.Path, task_id: str) -> pathlib.Path:
    """Physical call address, not ownership: distinct task ids can share this directory."""
    root = pathlib.Path(drive_root)
    if not root.is_absolute():
        raise ValueError("observability drive_root must be an absolute path")
    safe_task = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task_id or "unknown")).strip("_") or "unknown"
    if safe_task in {".", ".."}:
        raise ValueError("observability task has no valid call directory")
    return root / OBSERVABILITY_DIR / "calls" / safe_task


def call_inventory_mtime(directory: pathlib.Path) -> Optional[int]:
    """Cheap inventory witness: a link or failed lookup cannot certify an empty directory."""
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(f"not a call inventory directory: {directory}")
    return info.st_mtime_ns


def call_manifest_path(drive_root: pathlib.Path, task_id: str, call_id: str) -> pathlib.Path:
    """The shared address of a known call; resolving it creates nothing."""
    safe_call = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(call_id)).strip("_")
    return call_manifest_directory(drive_root, task_id) / f"{safe_call}.json"


def read_call_manifest(drive_root: pathlib.Path, *, task_id: str, call_id: str) -> tuple:
    """Read the current manifest and its exact identity without opening the body."""
    path = call_manifest_path(drive_root, task_id, call_id)
    store = pathlib.Path("calls", path.parent.name, path.name)
    try:
        raw = (path := _ref_path(drive_root, {"path": str(path)}, store, task_id)).read_bytes()
    except FileNotFoundError:
        if (raw := call_cards.moved(path)) is None:
            from ouroboros.source_retention import retained_task_roots

            path = next((candidate for child in retained_task_roots(drive_root, task_id)
                         if (candidate := call_manifest_path(child, task_id, call_id)).is_file()), path)
            raw = (path := _ref_path(drive_root, {"path": str(path)}, store, task_id)).read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get("task_id") != task_id or manifest.get("call_id") != call_id:
        raise ValueError("observability call identity mismatch")
    return manifest, {"call_id": call_id, "manifest_ref": {"path": str(path), "call_id": call_id,
           "sha256": hashlib.sha256(raw).hexdigest()}, "redacted_projection_ref": manifest.get("redacted_projection_ref"),
           "full_payload_redacted": manifest.get("full_payload_redacted", True)}


def read_call_payload(drive_root: pathlib.Path, *, task_id: str, call_id: str, wait_container: bool = False) -> tuple:
    """Verify a call's body and restore equal send history; opt in to waiting only for container writes."""
    manifest, ref = read_call_manifest(drive_root, task_id=task_id, call_id=call_id)
    full_ref = manifest.get("full_payload_ref")
    wait = wait_container and isinstance(full_ref, dict) and type(size := full_ref.get("compressed_size")) is int and size == 0
    try:
        payload = read_blob_ref(drive_root, full_ref, task_id=task_id, **({"wait_container": True} if wait else {}))
    except FileNotFoundError as exc:
        exc.call_manifest_present = True  # the body's absence must not be mistaken for this call's absence
        raise
    if manifest.get("call_type") == "llm_request" and isinstance(payload, dict) and "messages" in payload:
        payload.setdefault("send_messages", payload["messages"])
    return manifest, payload, ref


def write_call_manifest(
    drive_root: pathlib.Path,
    *,
    task_id: str,
    call_id: str,
    manifest: Dict[str, Any],
    create_only: bool = False,
) -> Dict[str, Any]:
    """Write the small per-call manifest with refs into the private ledger: one atomic replace that waits on no
    lock (the evidence packer keeps every ref a manifest names readable, loose or packed: docs/PERSISTENCE.md,
    evidence pack row). In a measured window the write is the section ``<call type>.manifest_write``."""
    from ouroboros.context_timing import timed

    path = call_manifest_path(drive_root, task_id, call_id or new_call_id("call"))
    safe_call = path.stem
    _observability_root(pathlib.Path(drive_root))
    path.parent.mkdir(parents=True, exist_ok=True)
    _chmod_private_dir(path.parent.parent)
    _chmod_private_dir(path.parent)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "task_id": str(task_id or ""),
        "call_id": safe_call,
        **dict(manifest or {}),
    }
    kind = str(payload.get("call_type") or "manifest")
    timed(f"{kind}.manifest_write", _publish_new_call_manifest if create_only else atomic_write_json,
          path, payload, trailing_newline=True)
    _chmod_private(path)
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        digest = hashlib.sha256(_json_bytes(payload)).hexdigest()
    if payload.get("producer_complete") and payload.get("surface") == "plan_review":
        from ouroboros.plan_collection_job import producer_published
        producer_published(drive_root, [str(task_id), safe_call, digest])
    return {
        "path": str(path),
        "call_id": safe_call,
        "sha256": digest,
    }


class CallManifestPublicationUnsupported(OSError):
    """This volume reported that neither atomic create-only primitive is supported."""


def _publish_new_call_manifest(path, payload, *, trailing_newline):
    """Promotion's empty slot may be claimed by a different logical task in the same directory."""
    from ouroboros.platform_file_rename import UNAVAILABLE_ERRNOS, publish_exclusive, rename_exclusive
    from ouroboros.task_custody import fence_publication
    from ouroboros.temp_sweep import atomic_temp_path
    from ouroboros.utils import assert_test_data_path, machine_json

    assert_test_data_path(path)
    staged = atomic_temp_path(path)
    try:
        # Written once: a name nobody else has needs no replacement of its own, only the publication below.
        staged.write_bytes((machine_json(payload) + ("\n" if trailing_newline else "")).encode("utf-8"))
        _chmod_private(staged)
        fence_publication()
        try:
            rename_exclusive(staged, path)
        except OSError as exc:
            if exc.errno not in UNAVAILABLE_ERRNOS:
                raise
            if why := publish_exclusive(staged, path):
                raise CallManifestPublicationUnsupported(f"No atomic create-only call manifest publication: {why}")
    finally:
        staged.unlink(missing_ok=True)


def update_call_manifest_metadata(
    drive_root: pathlib.Path, *, task_id: str, call_id: str, metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge receipt facts into an existing manifest without reopening its payload."""
    path = call_manifest_path(drive_root, task_id, call_id)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return write_call_manifest(drive_root, task_id=task_id, call_id=call_id,
                               manifest={**manifest, **metadata})


def persist_call(
    drive_root: pathlib.Path,
    *,
    task_id: str,
    call_id: str,
    call_type: str,
    payload: Dict[str, Any],
    manifest: Dict[str, Any] | None = None,
    keep_raw: Optional[bool] = None,
    finalize_manifest: Optional[Callable[["RedactionResult"], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Persist the payload and return refs plus a redacted projection.

    ``finalize_manifest`` receives the exact :class:`RedactionResult` of this
    CAS write and returns additional manifest entries — the seam the
    ``model_send_seal`` builder uses to disclose the redaction instances that
    actually fired, without re-running redaction (CPL-5).

    By default the AUTHORITATIVE blob (``full_payload_ref``) is the REDACTED value:
    secret VALUES are masked while structure, paths, model route, and all non-secret
    text/reasoning are preserved (P1 reconstructibility), except explicit native
    reasoning custody whose projection retains only type/order/size/digest metadata.
    ``full_payload_redacted=True`` declares this honestly; the ``redaction`` manifest
    lists every rule that fired. A request view (``SHARED_ELEMENT_CALL_TYPES``) stores
    its repeated elements once (``_view_body``); its manifest lists the parts
    it introduced (``shared_parts``) and its refs keep the whole's identity. Every body of
    the call is stored in one write before the manifest (``_store_bodies``: a real task's
    in one transaction of its private call container). Set
    ``OUROBOROS_OBSERVABILITY_KEEP_RAW=1`` for a trusted local debug session to persist
    the raw payload instead (``full_payload_redacted=False``). ``keep_raw=True``
    forces that existing private raw-plus-projection path for an authoritative
    checkpoint; ``None`` preserves the environment/default behavior.
    """

    from ouroboros.anthropic_native_custody import observability_custody_projection
    from ouroboros.context_timing import round_section, timed

    shared = call_type in SHARED_ELEMENT_CALL_TYPES
    listed, facts = task_parts(drive_root, task_id)
    public = observability_custody_projection(payload)
    redacted = timed(f"{call_type}.redact", lambda: redact_call_record(public) if call_type in TOOL_CALL_TYPES
                     else redact_projection(public, facts=facts if shared else None))
    effective_keep_raw = keep_raw if keep_raw is not None else (
        os.environ.get("OUROBOROS_OBSERVABILITY_KEEP_RAW", "").strip().lower() in ("1", "true", "yes", "on"))
    # A request view stores each element once; a public view names only public parts, because its
    # parts are the bytes of the redacted value (an element redaction changes is a different part).
    parts: Dict[str, Dict[str, Any]] = {}

    def store() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        bodies, views = {}, {} if shared else None
        full = _view_body(payload if effective_keep_raw else redacted.value, bodies, parts, task_id, views)
        projection = _view_body(redacted.value, bodies, parts, task_id, views) if effective_keep_raw else full
        stored, loose, reused = _store_bodies(drive_root, task_id, bodies, source_id=str(call_id or ""),
                                             views=views.values() if views else (), parts=parts, section=round_section)
        _count_new_parts(stored, parts)

        def ref(body):
            digest, size, is_shared = body
            return _blob_ref(drive_root, digest, "json", size, task_id,
                             shared=is_shared and digest not in reused, stored_loose=loose)

        full_ref = ref(full)
        return full_ref, ref(projection) if projection != full else full_ref

    full_ref, projection_ref = timed(f"{call_type}.blobs", store)
    redaction = redacted.manifest()
    full_redacted = not effective_keep_raw
    new_parts = [ref for digest, ref in parts.items() if digest not in listed]
    manifest_ref = write_call_manifest(
        drive_root,
        task_id=task_id,
        call_id=call_id,
        manifest={
            "call_type": call_type,
            "full_payload_ref": full_ref,
            "full_payload_redacted": full_redacted,
            "full_payload_custody": (
                "private_unredacted_cas"
                if effective_keep_raw else "redacted_projection_cas"
            ),
            "redacted_projection_ref": projection_ref,
            "redaction": redaction,
            # The parts this task's views use that no earlier manifest of this process listed: the
            # packer and the keep-set reach a part through any manifest of the task.
            **({"shared_parts": new_parts} if new_parts else {}),
            **dict(manifest or {}),
            **(finalize_manifest(redacted) if finalize_manifest is not None else {}),
        },
    )
    listed.update(parts)
    return {
        "call_id": call_id,
        "redacted_projection_ref": projection_ref,
        "full_payload_redacted": full_redacted,
        "manifest_ref": manifest_ref,
        "redaction": redaction,
    }


def persist_physical_candidate(
    drive_root: pathlib.Path,
    *,
    task_id: str,
    attempt_id: str,
    candidate: Dict[str, Any],
    candidate_facts: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist one sealed post-transform candidate (home: ``model_send_seal``).

    Kept as a thin compatibility name on the historical import surface; the
    CPL-5 module owns the seal-bearing implementation over this module's
    ``persist_call``.
    """
    from ouroboros.model_send_seal import persist_physical_candidate as _persist

    return _persist(
        drive_root,
        task_id=task_id,
        attempt_id=attempt_id,
        candidate=candidate,
        candidate_facts=candidate_facts,
    )


def latest_llm_response_text(drive_root: pathlib.Path, task_id: str) -> str:
    """Best-effort salvage of the last persisted assistant text for a task, or the answer its ``finish_task`` call gave.

    Used by the supervisor kill path: when a worker is hard-killed at the
    deadline, every LLM round was already persisted as an ``llm_*_response``
    call, so the latest assistant content can be surfaced in the terminal
    result instead of returning emptiness. Returns "" when nothing usable
    exists. Reads the authoritative payload blob — redacted by default (secret
    VALUES masked; cognitive/answer text preserved per P1), or raw under
    OUROBOROS_OBSERVABILITY_KEEP_RAW. A response whose bytes cannot be located now
    (``EvidenceUnavailable``) ends the search with "": it may hold the latest text, and an
    older one is never passed off as the last.
    """
    if not task_id:
        return ""
    # Scan ALL manifests, newest first: long tool-driven tasks legitimately
    # have dozens of newest responses with empty assistant content (tool-call
    # rounds), and the salvage must still reach the older real text. Manifests
    # are tiny JSON files; blobs are read only until the first non-empty hit.
    for name, raw in call_cards.newest(call_manifest_directory(drive_root, task_id), "llm_*_response.json"):
        if raw is None:
            return ""
        try:
            manifest = json.loads(raw)
            if not isinstance(manifest, dict) or (manifest.get("task_id"), f"{manifest.get('call_id')}.json") != (task_id, name):
                continue  # The physical folder is not a task identity.
            from ouroboros.evidence_packs import EvidenceUnavailable, blob_bytes
            try:
                payload = json.loads(blob_bytes(drive_root, manifest.get("full_payload_ref"), task_id=str(task_id)
                                                ).decode("utf-8", errors="replace"))
            except EvidenceUnavailable:
                return ""
            except (OSError, ValueError):
                continue
            message = payload.get("message") if isinstance(payload, dict) else None
            usage = payload.get("usage") if isinstance(payload, dict) else None
            from ouroboros._usage_response import CONTENT_REFUSAL_FINISH_REASONS, response_finish_reason
            if (str(response_finish_reason(usage, message)[1] or "").strip().lower() in CONTENT_REFUSAL_FINISH_REASONS
                    or payload.get("status") == "failed" or isinstance((usage or {}).get("provider_error"), dict)):
                continue  # never resurrect rejected refusal/error bytes as host_salvage
            from ouroboros.loop_completion_schema import answer_in_finish_call
            if (answer := answer_in_finish_call(message)) != "":
                return answer or ""  # it chose to say nothing, and no older text speaks for it
            content = message.get("content") if isinstance(message, dict) else None
            text = str(content or "").strip()
            if not text or _is_delivery_control_payload(text):
                continue
            # Lockstep with the loop's trailing-object parse: salvage prose only, never a trailing protocol object.
            prose, parsed, duplicate_key = extract_trailing_json_object(
                text, duplicate_flag_keys=("delivery_control", "full_answer"),
            )
            if duplicate_key or (isinstance(parsed, dict) and "delivery_control" in parsed):
                if prose.strip():
                    return prose.rstrip()
                continue
            return text
        except Exception:
            continue
    return ""


def strip_protocol_fence(text: str) -> str:
    """Strip ONE whole-body markdown fence, returning the trimmed inner body.

    Shared normalization for every delivery-control protocol reader (the loop
    resolvers and the salvage predicate below): a fenced protocol object is
    still the protocol object. Anything short of a single fence spanning the
    whole body is returned stripped but otherwise unchanged.
    """
    body = str(text or "").strip()
    if body.startswith("```"):
        first_break = body.find("\n")
        if first_break != -1 and body.endswith("```"):
            return body[first_break + 1:-3].strip()
    return body


def _is_delivery_control_payload(text: str) -> bool:
    """Whether persisted assistant text is the delivery-control PROTOCOL object.

    S3 (RST-05/RAW-001): while the loop's delivery-control latch is armed the
    model's persisted response is legitimately ``{"delivery_control": ...}``
    machine protocol, not prose. A hard kill between response persistence and
    loop-side resolution used to let raw-salvage promote that JSON into the
    owner-facing terminal result. This is a STRUCTURAL typed-protocol check
    (exact JSON object carrying the protocol key, optionally in one markdown
    fence) — never semantic prose classification: a MIXED prose+object answer
    stays salvageable here (this predicate has no latch knowledge; embedded-
    object containment belongs to the loop's latch-gated resolvers). Matching
    payloads stay forensic evidence in the observability store; they are
    simply not answers.
    """
    body = strip_protocol_fence(text)
    if not (body.startswith("{") and body.endswith("}")):
        return False
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return False
    return isinstance(payload, dict) and "delivery_control" in payload


SALVAGED_OUTPUT_NOTE_LIMIT = 4000
SALVAGED_OUTPUT_DIR = "salvaged"


def _salvage_copy_paths(root: pathlib.Path, task_id: str, *, undelivered: bool = False) -> tuple:
    folder = _observability_dir(root) / SALVAGED_OUTPUT_DIR
    suffix = ".undelivered" if undelivered else ""
    # Lowercase digest distinguishes case even on insensitive volumes; '+' cannot appear in a legacy name.
    owner = hashlib.sha256(task_id.encode("utf-8")).hexdigest()
    legacy = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id + suffix).strip("_")
    return folder / f"id+{owner}{suffix}.txt", folder / f"{legacy}.txt"


def undelivered_copy_paths(root: pathlib.Path, task_id: str) -> tuple:
    """Address an exhausted delivery separately from a task literally named ``<id>.undelivered``."""
    return _salvage_copy_paths(root, task_id, undelivered=True)


def _preserve_output(path: pathlib.Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    _chmod_private_dir(path.parent.parent)
    _chmod_private_dir(path.parent)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_bytes(str(text).encode("utf-8"))  # bytes: text mode would write each "\n" as "\r\n" on Windows
        _chmod_private(tmp)
        replace_atomic(tmp, path)
        _chmod_private(path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return str(path)


def preserve_salvaged_output(preserve_root: pathlib.Path, task_id: str, text: str) -> str:
    """Keep the full draft in durable observability, beyond removal of the execution drive."""
    return _preserve_output(_salvage_copy_paths(preserve_root, task_id)[0], text) if task_id and text else ""


def preserve_undelivered_output(preserve_root: pathlib.Path, task_id: str, text: str) -> str:
    """Keep the full exhausted delivery, independently of any salvage for the same task."""
    return _preserve_output(undelivered_copy_paths(preserve_root, task_id)[0], text) if task_id and text else ""


def salvage_for_delivery(root: pathlib.Path, task_id: str, delivery_id: str) -> tuple[str, str]:
    """Read the copy whose exact bytes match the registered draft ID, without reading call history."""
    from ouroboros.confined_files import open_regular_file
    from supervisor.terminal_delivery import delivery_id_for

    if not re.fullmatch(rf"final:{re.escape(task_id)}:[0-9a-f]{{16}}", delivery_id):
        return "", ""
    for candidate in _salvage_copy_paths(root, task_id):
        try:
            native, _ = open_regular_file(candidate.parent, candidate.name)
            with native:
                text = native.read().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if text and delivery_id_for(task_id, text) == delivery_id:
            return str(candidate), text
    return "", ""


def preserved_salvage_path(preserve_root: pathlib.Path, task_id: str) -> str:
    """Find a draft without writing. A legacy bare filename proves neither identity nor bytes."""
    if not task_id:
        return ""
    from ouroboros.confined_files import open_regular_file
    from ouroboros.store_connections import StoreError
    from ouroboros.task_results import load_task_result

    path, legacy = _salvage_copy_paths(preserve_root, task_id)
    try:
        if path.is_file() and not path.is_symlink():
            return str(path)
        if not legacy.is_file():
            return ""
        row = load_task_result(preserve_root, task_id, strict=True) or {}
        text = (row.get("result") if row.get("task_id") == task_id and row.get("terminal_origin") == "host_salvage"
                and row.get("terminal_salvage_path") == str(legacy) and not row.get("finalization_recovery") else None)
        # An ordinary producer keeps its full result. Otherwise corroborate from the exact owner's call history,
        # never an old Stop receipt that may itself have obtained its digest by reopening this ambiguous filename.
        text = text or latest_llm_response_text(preserve_root, task_id)
        if text:
            expected = text.encode("utf-8")
            native, info = open_regular_file(legacy.parent, legacy.name)
            with native:
                if info.st_size == len(expected) and native.read(len(expected) + 1) == expected:
                    return str(legacy)
    except (OSError, ValueError, sqlite3.Error, StoreError):
        pass
    return ""


def salvaged_output_note(
    drive_root: pathlib.Path,
    task_id: str,
    *,
    preserve_root: pathlib.Path | None = None,
) -> str:
    """Terminal-result suffix carrying the last persisted assistant text, or "".
    SSOT for every supervisor path that ends a task the task did not end itself
    (timeout kill, owner/agent cancellation). Those paths also DELETE the drive
    the text lives on, so a path that skips the salvage does not merely omit
    progress — it destroys the only copy (BIBLE P1). Keeping the note in one
    place is what makes "did this terminal path rescue the partial result?" a
    single answerable question instead of a per-call-site habit.
    The note itself is a bounded preview, but a truncated preview of a copy the
    caller is about to delete is not a rescue: when the preview loses content,
    the full text is preserved under ``preserve_root`` (the CANONICAL drive,
    which outlives the child drive) and the note points at that copy. If no
    durable copy can be made, the note carries the whole text — the terminal
    result is then the only copy there is, and it must be complete.
    """
    from ouroboros.utils import truncate_review_artifact
    try:
        salvaged = latest_llm_response_text(pathlib.Path(drive_root), str(task_id))
    except Exception:
        return ""
    if not salvaged:
        return ""
    # Selection is task-wide; the stopping attempt need not have written this text.
    label = ("Last persisted intermediate model message for this task (salvaged best-effort, unreviewed; "
             "may be from an earlier attempt; not a final answer")
    preview = truncate_review_artifact(salvaged, SALVAGED_OUTPUT_NOTE_LIMIT)
    if preview == salvaged:
        return f"\n\n{label}):\n" + salvaged
    if preserve_root is not None:
        try:
            full_path = preserve_salvaged_output(pathlib.Path(preserve_root), str(task_id), salvaged)
        except Exception:
            full_path = ""
        if full_path:
            return (f"\n\n{label}; "
                    f"full copy preserved at {full_path}):\n" + preview)
    return f"\n\n{label}):\n" + salvaged


class SecretRedactingLogFilter(logging.Filter):
    """Mask the keys saved in Settings and secret-shaped values in all a log record says: message, exception and stack.
    Logging itself would add the last two after this filter, so the exception is turned into its cached text here, where
    every formatter finds it; ``exc_info`` stays live for an error tracker. A rule that fails costs no log line."""
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if record.exc_info and not record.exc_text:
                record.exc_text = logging.Formatter().formatException(record.exc_info)
            for name, text in (("msg", record.getMessage()), ("exc_text", record.exc_text), ("stack_info", record.stack_info)):
                if text and (redacted := mask_for_log(text, projected_text)) != text:
                    setattr(record, name, redacted)
                    if name == "msg":
                        record.args = ()
        except Exception:
            pass
        return True


# The child-ref promotion retry lives in its owner, child_promotion_retry; its callers import it from here. Imported
# last: that module reaches source_retention and the stores, which may import this module back.
from ouroboros.child_promotion_retry import (  # noqa: E402,F401
    _has_pending_ref_promotion, retry_pending_child_ref_promotions,
)
