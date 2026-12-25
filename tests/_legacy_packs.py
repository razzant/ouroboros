"""Evidence packs as the retired XZ writer left them on disk, for the tests of the readers that keep serving them.

Nothing in the product writes a pack any more: the archives under ``observability/packs/`` are frozen, and every
reader (``evidence_packs.blob_bytes``, ``handle_bytes``, the index and its builder, ``unpack_evidence.py``) keeps
reading the ones an earlier body wrote. This module writes the same files in the same format, so a reader test
starts from the state a pass of that writer left: a ``<task>[.<generation>].xz`` pack (checkpoint handles first,
then blobs smallest first, one XZ stream per frame of ``evidence_packs.XZ_FRAME_BYTES`` raw bytes, CRC64, preset 1,
dictionary ``dict_size_for(raw_total)``), its ``.members.json`` sidecar, the index rows of the pack, the unpacker
beside them, and the loose copies (gzip blobs, view placements, loose checkpoint files, container checkpoint rows)
gone. Its output was proven byte-identical to the retired writer's on the same inputs (pack bytes, sidecar but its
``created_at``, index rows): the storage step 2 cross-version check.
"""
from __future__ import annotations

import hashlib
import json
import lzma
import os
import pathlib
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ouroboros import evidence_packs as packs
from ouroboros import store
from ouroboros.evidence_xz import FRAME_KEY
from ouroboros.utils import utc_now_iso

CHECKPOINT_FOLDER = packs.CHECKPOINTS_REL


def as_an_earlier_body_wrote_it(drive):
    """The drive's call bodies as a body before private call containers left them: loose files only (the export a
    switch to such a body writes), no call container. Its legacy loose and packed promotion paths stay supported.
    Only such a drive is what the retired writer packed: it took loose files, never a call container's rows."""
    import shutil

    from ouroboros import observability, task_source_export as tse

    report = {}
    observability.export_call_bodies_for_older_body(drive, tse.STEP_1, report)
    assert not report.get("skipped_containers"), report
    if (drive / "observability" / "call_containers").exists():  # a drive with no task body has none
        shutil.rmtree(drive / "observability" / "call_containers")


def _ordered(members: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Checkpoint handles first in the order given (the sidecar's prefix rule), then blobs by size, sha256, kind."""
    return sorted(members, key=lambda m: (0, 0, "", "") if m["kind"] == packs.CHECKPOINT
                  else (1, int(m["size"]), m["sha256"], m["kind"]))


def member(data: bytes, kind: str = "json", *, path: str = "") -> Dict[str, Any]:
    """One member for ``write_pack``: a blob of ``kind`` (``json``, ``txt``, ``bin``), or with ``path`` a checkpoint
    handle (``source_handles/context_checkpoints/<name>-<sha256>.<ext>``)."""
    found = {"sha256": hashlib.sha256(data).hexdigest(), "kind": packs.CHECKPOINT if path else kind,
             "size": len(data), "data": bytes(data)}
    return {**found, "path": path} if path else found


def write_pack(root: Any, task_id: str, generation: int,
               members: Iterable[Dict[str, Any]]) -> Tuple[pathlib.Path, Dict[str, Any]]:
    """Write one generation: each member a dict with ``sha256``, ``kind``, ``size``, ``data`` (its exact bytes) and,
    for a checkpoint handle, ``path``. Returns the pack's path and its sidecar. Indexes nothing (``index``)."""
    root, directory = pathlib.Path(root), packs.packs_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    pack_path = directory / packs.pack_name(task_id, generation)
    sidecar_path = directory / packs.sidecar_name(task_id, generation)
    if pack_path.exists() or sidecar_path.exists():
        raise FileExistsError(f"evidence pack generation already occupied: {pack_path.name}")
    members = _ordered(members)
    raw_total = sum(int(m["size"]) for m in members)
    dict_size = packs.dict_size_for(raw_total)

    def new_compressor():
        return lzma.LZMACompressor(format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64,
                                   filters=[{"id": lzma.FILTER_LZMA2, "preset": packs.PRESET, "dict_size": dict_size}])

    compressor, frames, chunks = new_compressor(), [[0, 0]], []
    offset, packed_total, recorded = 0, 0, []
    for member in members:
        raw = bytes(member["data"])
        if len(raw) != int(member["size"]) or hashlib.sha256(raw).hexdigest() != member["sha256"]:
            raise ValueError(f"member {member['sha256'][:12]} of {task_id} does not match its bytes")
        prefix = offset - frames[-1][0]
        if raw and prefix and prefix + len(raw) > packs.XZ_FRAME_BYTES:
            chunks.append(compressor.flush())
            packed_total += len(chunks[-1])
            frames.append([offset, packed_total])
            compressor = new_compressor()
        chunks.append(compressor.compress(raw))
        packed_total += len(chunks[-1])
        recorded.append({**{key: member[key] for key in ("sha256", "kind", "size", "path") if key in member},
                         "offset": offset})
        offset += len(raw)
    chunks.append(compressor.flush())
    data = b"".join(chunks)
    sidecar = {"task_id": str(task_id), "generation": int(generation), "format_version": packs.FORMAT_VERSION,
               "codec": packs.CODEC, "preset": packs.PRESET, "dict_size": dict_size, "raw_total": raw_total,
               "packed_total": len(data), "pack_sha256": hashlib.sha256(data).hexdigest(), "created_at": utc_now_iso(),
               "members": recorded}
    if len(frames) > 1:
        sidecar[FRAME_KEY] = frames
    pack_path.write_bytes(data)
    with open(sidecar_path, "x", encoding="utf-8") as handle:
        json.dump(sidecar, handle, ensure_ascii=False, indent=1)
    return pack_path, sidecar


def index(root: Any, pack_path: pathlib.Path, sidecar: Dict[str, Any]) -> None:
    """The pack's rows in ``root``'s index, verified now, as the writer recorded each pack it published; a root
    without an index gets one built from every sidecar (``evidence_packs.ensure_index``)."""
    root = pathlib.Path(root)
    if not (packs.packs_dir(root) / packs.INDEX_NAME).exists():
        packs.ensure_index(root)
        return
    with packs.open_index(root, write=True) as conn:
        packs._index_rows(conn, pack_path, {**sidecar, "verified_at": utc_now_iso()})


def next_generation(root: Any, task_id: str) -> int:
    """The first generation after the task's newest whose two names are both free."""
    directory = packs.packs_dir(root)
    taken = [int(json.loads((directory / name).read_text(encoding="utf-8"))["generation"])
             for name in packs._task_sidecar_names(root, task_id)]
    generation = 1 + max(taken, default=0)
    while (directory / packs.pack_name(task_id, generation)).exists() or \
            (directory / packs.sidecar_name(task_id, generation)).exists():
        generation += 1
    return generation


def _manifest_refs(root: pathlib.Path, task_id: str) -> List[Tuple[str, str, int]]:
    """``(kind, sha256, size)`` of every blob the task's call manifests reference, first appearance first (manifests
    by their ``created_at``, else their file time)."""
    from ouroboros.deadline_utils import parse_deadline_ts

    out: List[Tuple[str, str, int]] = []
    seen: set = set()
    directory = root / "observability" / "calls" / str(task_id)
    manifests = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else ():
        if path.name.startswith("."):
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        created = parse_deadline_ts(value.get("created_at")) if isinstance(value, dict) else None
        manifests.append((created.timestamp() if created else path.stat().st_mtime_ns / 1e9, path.name, value))

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            try:
                sha256, kind, size = packs.blob_ref_fields(value)
            except ValueError:
                for item in value.values():
                    walk(item)
                return
            if size >= 0 and (kind, sha256) not in seen:
                seen.add((kind, sha256))
                out.append((kind, sha256, size))
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for _, _, value in sorted(manifests, key=lambda item: item[:2]):
        walk(value)
    return out


def task_members(root: Any, task_id: str) -> List[Dict[str, Any]]:
    """What a pass packed for one task: its checkpoint handles (loose files by name, then container rows), saved
    states excepted, and the blobs its call manifests reference that some place still holds, each with its bytes
    and ``loose``: the copies the pass removed once the pack was indexed."""
    from ouroboros import task_source_store as tss, task_source_views as tsv
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.saved_state_retirement import worked_copy

    root = pathlib.Path(root)
    members, seen = [], set()
    folder = task_artifact_dir_path(root, task_id, create=False).joinpath(*CHECKPOINT_FOLDER.parts)
    for path in sorted(folder.iterdir()) if folder.is_dir() else ():
        stem = path.name.rsplit("-", 1)[-1].split(".", 1)[0]
        if path.is_file() and not path.is_symlink() and len(stem) == 64 and not stem.strip("0123456789abcdef") \
                and worked_copy(CHECKPOINT_FOLDER.name, path.name) is None:
            seen.add(path.name)
            data = path.read_bytes()
            members.append({"sha256": stem, "kind": packs.CHECKPOINT, "size": len(data), "data": data,
                            "path": (CHECKPOINT_FOLDER / path.name).as_posix(), "loose": [path]})
    if tss.container_path_for_task(root, task_id).is_file():
        retired = tsv.retired_keys(root, task_id)
        for row in tss.list_sources(root, task_id, category=CHECKPOINT_FOLDER.name):
            parts = pathlib.PurePosixPath(row["path"]).parts
            if len(parts) != 3 or parts[2] in seen or tsv.row_retired(retired, row["path"], row["sha256"]) \
                    or worked_copy(CHECKPOINT_FOLDER.name, parts[2]) is not None:
                continue
            data = tss.get_source_bytes(root, task_id, row["path"])
            members.append({"sha256": row["sha256"], "kind": packs.CHECKPOINT, "size": int(row["size"]), "data": data,
                            "path": row["path"], "row": row["path"]})
    for kind, sha256, size in _manifest_refs(root, task_id):
        loose = root / "observability" / "blobs" / f"{sha256}.{kind}.gz"
        placement = packs.shared_placement_path(root, sha256) if kind == "json" else loose
        try:
            data = packs.blob_bytes(root, {"sha256": sha256, "kind": kind, "encoding": "gzip", "size": size})
        except FileNotFoundError:
            continue  # a reference no place holds: counted missing, never packed
        members.append({"sha256": sha256, "kind": kind, "size": size, "data": data,
                        "loose": [path for path in (loose, placement) if path.is_file()]})
    return members


def pack_task(root: Any, task_id: str, *, keep: Iterable[str] = ()) -> Optional[Dict[str, Any]]:
    """Pack one task as a pass did: its members that no generation of it holds yet into the next generation,
    indexed, then its loose copies removed (a blob whose sha256 is in ``keep``, one a live task still referenced,
    stays loose). Returns the new sidecar, ``None`` when nothing was left to pack."""
    from tests._source_store_helpers import delete_retained_source

    root = pathlib.Path(root)
    directory = packs.packs_dir(root)
    held = {(m["kind"], m["sha256"], str(m.get("path") or ""))
            for name in packs._task_sidecar_names(root, task_id)
            for m in json.loads((directory / name).read_text(encoding="utf-8"))["members"]}
    members = task_members(root, task_id)
    fresh = [m for m in members if (m["kind"], m["sha256"], str(m.get("path") or "")) not in held]
    if not fresh:
        return None
    pack_path, sidecar = write_pack(root, task_id, next_generation(root, task_id), fresh)
    index(root, pack_path, sidecar)
    packs.write_unpacker(root)
    keep = set(keep)
    for member in members:
        if member["kind"] != packs.CHECKPOINT and member["sha256"] in keep:
            continue
        for path in member.get("loose") or ():
            path.unlink(missing_ok=True)
        if member.get("row"):
            delete_retained_source(root, task_id, member["row"])
    return sidecar


def settled_tasks(root: Any) -> List[str]:
    """Tasks a pass picked: a settled row with no review or council pending, that has evidence on disk."""
    from ouroboros.task_status import SETTLED_STATUSES

    root = pathlib.Path(root)
    names = set()
    for folder in (root / "observability" / "calls", root / "task_results" / "artifacts"):
        if folder.is_dir():
            names.update(entry.name for entry in os.scandir(folder)
                         if entry.is_dir() and not entry.name.startswith("."))
    if not store.store_path(root).is_file():
        return []
    with store.open_store(root, write=False) as txn:
        rows = {task_id: txn.conn.execute("SELECT status, review_collection_pending, plan_collection_pending "
                                          "FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
                for task_id in sorted(names)}
    return [task_id for task_id, row in rows.items()
            if row is not None and str(row[0] or "") in SETTLED_STATUSES and not row[1] and not row[2]]


def pack_settled(root: Any) -> Dict[str, int]:
    """One pass over ``root``: every settled task's evidence packed (``pack_task``); a blob a live task's calls
    still reference stays loose. ``packed``: generations written."""
    root = pathlib.Path(root)
    tasks = settled_tasks(root)
    live_refs = set()
    for folder in (root / "observability" / "calls").glob("*") if (root / "observability" / "calls").is_dir() else ():
        if folder.name not in tasks:
            live_refs.update(sha for _, sha, _ in _manifest_refs(root, folder.name))
    packed = sum(pack_task(root, task_id, keep=live_refs) is not None for task_id in tasks)
    return {"packed": packed, "examined": len(tasks)}
