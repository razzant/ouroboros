"""Encode one rolling checkpoint and publish its exact public-safe CAS parts.

The checkpoint owns boundaries and recovery; this writer owns just the physical
representation. Repeated observation/inspection copies, including fold capsules,
need not run the sorted JSON encoder again when the ordered redaction identity is
unchanged. The checkpoint format, reader and boundary ordering are unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

WORKING_SHARED_FORMAT = "working_shared_v1"  # the rolling file: a skeleton over CAS parts (``shared_values``)
WORKING_PARTS_CALL_TYPE = "working_parts"  # the per-attempt manifest listing the parts the checkpoint names


def _working_parts_call_ids(task_id: str, attempt: int) -> tuple[str, str]:
    legacy = f"working-a{attempt}"
    return f"{legacy}-{hashlib.sha256(task_id.encode('utf-8')).hexdigest()}", legacy


def _working_parts_seed(root: Path, task_id: str, attempt: int, call_id: str, legacy: str) -> dict:
    """The call directory can be shared by different task ids. An old slot is only a seed, never a write target."""
    from ouroboros.observability import call_manifest_path

    for name in (call_id, legacy):
        path = call_manifest_path(root, task_id, name)
        try:
            if path.is_symlink():
                raise ValueError("linked working-parts manifest")
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except ValueError:
            if name == call_id:
                raise  # do not replace unreadable data at the exact address
            return {}
        if (isinstance(manifest, dict) and (manifest.get("task_id"), manifest.get("call_id"),
                manifest.get("call_type"), manifest.get("task_attempt")) == (task_id, name, WORKING_PARTS_CALL_TYPE, attempt)
                and type(manifest.get("task_attempt")) is int):
            return manifest
        if name == call_id:
            raise ValueError("working-parts manifest identity mismatch")
    return {}


def _list_working_parts(ctx: Any, root: Path, parts: Dict[str, bytes]) -> int:
    """Write the parts new to this attempt into the task's call container and list them in the attempt's manifest.

    A later state dropping a part leaves it listed. The task-qualified manifest (or a matching
    legacy seed) restores the union once per process. A part counts as listed only once a manifest
    naming it lands, so a failed write is retried by the next save. Returns the number of parts written.
    """
    from ouroboros.evidence_packs import blob_ref_fields
    from ouroboros.observability import write_call_manifest, write_parts

    task_id = str(ctx.task_id)
    attempt = int(getattr(ctx, "task_attempt", None) or 1)
    call_id, legacy = _working_parts_call_ids(task_id, attempt)
    scope = (root, task_id, attempt)
    listed = getattr(ctx, "_working_parts_listed", None)
    if listed is None or getattr(ctx, "_working_parts_scope", None) != scope:
        manifest = _working_parts_seed(root, task_id, attempt, call_id, legacy)
        listed = {}
        for ref in manifest.get("shared_parts") or []:
            try:
                digest, kind, size = blob_ref_fields(ref)
            except ValueError:
                continue
            if kind == "json" and size >= 0 and ref.get("task_id") in (None, task_id):
                listed[digest] = ref  # untagged legacy parts are content-addressed loose/packed blobs
        ctx._working_parts_created_at = manifest.get("created_at")
        ctx._working_parts_scope = scope
        ctx._working_parts_listed = listed
    new = {digest: raw for digest, raw in parts.items() if digest not in listed
           or int(listed[digest]["size"]) != len(raw)}
    if not new:
        return 0
    union = dict(listed)
    union.update(write_parts(root, new, task_id=task_id))
    created_at = getattr(ctx, "_working_parts_created_at", None)
    write_call_manifest(root, task_id=task_id, call_id=call_id, manifest={
        "call_type": WORKING_PARTS_CALL_TYPE, "task_attempt": attempt, "shared_parts": list(union.values()),
        **({"created_at": created_at} if created_at else {})})
    ctx._working_parts_listed = union
    return len(new)


# Every canonical bytes object held within the save is already a tokenizer part.
# Only this much extra survives the save in a worker; no disk state or verdict is cached here.
_REUSE_BYTES = 2 << 20
_REUSE_MIN_BYTES = 4 << 10


def _json_string_keys(value: Any) -> bool:
    """The ordered JSON determines sorted bytes only with actual string keys.

    For example Python's integer and string keys can emit identical ordered
    JSON but sort differently. Keep those and custom containers on the cold path.
    """
    pending = [iter((value,))]
    while pending:
        for item in pending[-1]:
            kind = type(item)
            if kind is dict:
                if any(type(key) is not str for key in item):
                    return False
                pending.append(iter(item.values()))
                break
            if kind is list or kind is tuple:
                pending.append(iter(item))
                break
            if item is not None and kind not in (str, bool, int, float):
                return False
        else:
            pending.pop()
    return True


def encode_working(ctx: Any, root: Path, state: dict, encode: Any) -> tuple:
    """Return file bytes, expanded length and newly listed count without changing their format."""
    from ouroboros.observability import _json_bytes, task_parts
    from ouroboros.redaction import _keyed_part_fact
    from ouroboros.shared_values import tokenize

    task_id = str(ctx.task_id)
    scope = (root, task_id, int(getattr(ctx, "task_attempt", None) or 1))
    previous_scope, previous = getattr(ctx, "_working_part_encodings", (None, {}))
    if previous_scope != scope:
        previous = {}
    facts = task_parts(root, task_id)[1]
    encoded = {}

    def part_bytes(element):
        checked = _keyed_part_fact(element, facts)
        if checked is None or checked[1][0] is not None:
            return None  # private, opaque or custody-projected: exactly the old inline path
        key, _, size = checked
        reusable = size >= _REUSE_MIN_BYTES and _json_string_keys(element)
        raw = (encoded.get(key) or previous.get(key)) if reusable else None
        if raw is None:
            try:
                raw = _json_bytes(element)
            except TypeError:  # mixed key types have no sorted form
                return None
        if reusable:
            encoded[key] = raw
        return raw

    tokenized = tokenize(state, encode, part_bytes=part_bytes)
    kept, room = {}, _REUSE_BYTES
    if tokenized is not None:
        for key, raw in encoded.items():
            if len(raw) <= room:
                kept[key] = raw
                room -= len(raw)
    ctx._working_part_encodings = scope, kept
    if tokenized is None:
        data = encode(state)
        return data, len(data), 0
    written = _list_working_parts(ctx, root, tokenized.parts)
    data = encode({"format": WORKING_SHARED_FORMAT, "state": None}).replace(b"null", tokenized.skeleton, 1)
    return data, sum(map(len, tokenized.segments())), written
