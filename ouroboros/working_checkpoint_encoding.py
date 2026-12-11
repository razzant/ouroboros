"""Encode one rolling checkpoint and publish its exact public-safe CAS parts.

The checkpoint owns boundaries and recovery; this writer owns just the physical
representation. Repeated observation/inspection copies, including fold capsules,
need not run the sorted JSON encoder again when the ordered redaction identity is
unchanged. The reader, persisted identities and boundary ordering are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

WORKING_SHARED_FORMAT = "working_shared_v1"  # the rolling file: a skeleton over CAS parts (``shared_values``)
WORKING_PARTS_CALL_TYPE = "working_parts"  # the per-attempt manifest listing the parts the checkpoint names


def _list_working_parts(ctx: Any, root: Path, parts: Dict[str, bytes]) -> int:
    """Write the parts new to this attempt into the task's call container and list them in the attempt's manifest.

    The manifest holds the union of every part this attempt's checkpoints ever named (a part a
    later state drops is still a listed blob the packer retires with the task, never an orphan);
    the union is seeded from the manifest on disk once per process, so a resumed attempt keeps
    the earlier listings. A part counts as listed only once a manifest naming it landed, so a
    failed write is written again by the next save. Returns the number of parts written.
    """
    from ouroboros.observability import call_manifest_path, write_call_manifest, write_parts

    task_id = str(ctx.task_id)
    attempt = int(getattr(ctx, "task_attempt", None) or 1)
    call_id = f"working-a{attempt}"
    listed = getattr(ctx, "_working_parts_listed", None)
    created_at = None
    if listed is None:
        path = call_manifest_path(root, task_id, call_id)
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            manifest = {}
        created_at = manifest.get("created_at")
        listed = {ref["sha256"]: ref for ref in manifest.get("shared_parts") or [] if isinstance(ref, dict)}
        ctx._working_parts_created_at = created_at
        ctx._working_parts_listed = listed
    new = {digest: raw for digest, raw in parts.items() if digest not in listed}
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
