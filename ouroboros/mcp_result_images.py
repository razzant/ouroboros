"""MCP protocol binary results: exact response custody, task files and image attachment.

A confirmed MCP response holding a protocol image (``ImageContent`` data, or an
``EmbeddedResource`` blob whose mimeType is image/*) leaves the transport as
``ReturnedResult``, which also carries its SDK value (never in meta, text or repr); every
other response stays the plain adapted result, except an ``EmbeddedResource`` blob also enters
this path. ``project_returned`` keeps the complete response once as an exact task source, writes
each decodable image as its own task file and each decodable ``EmbeddedResource`` blob as a
registered task artifact. Text parts, structured content and non-binary fields remain visible;
each binary field becomes a marker naming its saved file, plus one host note names the source.
Any other value keeps the ordinary projection byte for byte. Configured secrets are masked in
data, never inside base64 (a short secret can occur there, and masking it would corrupt the
bytes) and never in the protocol's own
vocabulary: field names, the ``type`` discriminator and the media type that opens a ``mimeType``
stay exact, so a secret that spells one cannot reclassify the payload. Fields a server adds, maps
such as ``_meta``, MIME parameters and all other text are data and are masked. Each image file
keeps its exact decoded bytes; the shared image loader alone decides, when it is viewed, whether
and how they are shown. When the source cannot be kept, an image's sole payload stays inline with
the gap named and no image is offered. An ``EmbeddedResource`` blob never reaches the model as
base64: without a task store (no owning task, retention or projection failed) it is described by
its approximate size and the reason, its URI and the error bit kept as data, nothing fetched.
Projection never changes the call's status, and a fault in it is a named gap, so a completed
remote call never reads as a retryable failure.

These sources live in the task's store on the canonical data root from the start, like
delegated outputs in the same plane: write-once by digest, they outlive a child's execution
drive, and the retention walk that transfers a child's sources does not follow them. Printed
readers are absolute, so one address holds before and after retirement for the task, a later
attempt and its parent; dispatch and the common image loader still decide who may open it.
A blob's artifact is a deliverable like any tool's, in the execution store (``ctx.drive_root``)
every lifecycle reader lists; a split drive also gets the canonical twin it prints, which
settlement finds held instead of copying (``_saved_resource``). It is one even when the call only
read a file: result review counts it as produced work, unlike an owner's attachment (an input),
and later ``read_file``/``read_archive``/``list_files`` of it produce nothing more.

Only host metadata offers image attachment: ``mcp_response_source`` with ``mcp_image_owner``, the
calling context's [task, attempt], minted on a successful call. Remote text, ``_meta``,
URIs, paths and tool-name spellings grant nothing and are never followed.
``loop_tool_execution.process_tool_results`` calls ``attach_returned_images`` on its staged
batch history, through the reader ``view_image`` uses, for at most the owner mode's image
floor per result (``context_images.image_floor``); the other images stay files
(``source_only``). ``settle_returned_images`` then records each attached block's final state
in that history (a later image of the batch may have evicted it) and adds one host note.

Adapted from razzant/ouroboros#1401 ``mcp_result_images.py`` (Andrei Kaznacheev, 55ab6a7b;
Ouroboros, 4384d057): its task-owned Chrome projection, generalized to every configured
server. A Chrome adapter keeps its lease, session and post-state checks and composes
``project_returned`` on its returned value; a refused post-state becomes an error result,
which keeps the source and attaches nothing.
"""
from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import json
import logging
import mimetypes
import pathlib
import re
from types import SimpleNamespace
from typing import Any, Optional

from ouroboros.tools.tool_result import ToolResult

log = logging.getLogger(__name__)

_RETAINED = "kept exactly in the retained response"
# A media type's own RFC 6838 tokens; parameters after it are free text.
_MEDIA_TYPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}")


@dataclasses.dataclass(frozen=True)
class ReturnedResult(ToolResult):
    """An adapted transport result and its binary-bearing SDK value, for projection only."""

    returned: Any = dataclasses.field(default=None, repr=False, compare=False)


def with_returned(result: ToolResult, raw: Any, *, keep_raw: bool = False) -> ToolResult:
    """Keep the SDK value for binary projection or a private structured reader."""
    try:
        if not keep_raw and not any(_is_image(part) or _is_resource_blob(part)
                                   for part in (_part(item) for item in getattr(raw, "content", None) or [])):
            return result
    except Exception:  # noqa: BLE001 - the remote call is complete; the ordinary result still holds its answer
        log.warning("MCP response could not be inspected for binary content; the ordinary projection is used", exc_info=True)
        return result
    return ReturnedResult(**{item.name: getattr(result, item.name) for item in dataclasses.fields(ToolResult)},
                          returned=raw)


def _owner(ctx: Any) -> Optional[list]:
    """The calling context's [task, attempt]; None for a context that owns no task."""
    from ouroboros.task_results import validate_task_id

    try:
        task = validate_task_id(getattr(ctx, "task_id", None))
    except ValueError:
        return None
    attempt = getattr(ctx, "task_attempt", None)
    return [task, str(1 if attempt in (None, "") else attempt)]


def _binary_field(part: Any) -> Optional[tuple]:
    """(container, field) of a serialized content part's protocol binary field."""
    if not isinstance(part, dict):
        return None
    if part.get("type") in {"image", "audio"} and isinstance(part.get("data"), str):
        return part, "data"
    resource = part.get("resource")
    if part.get("type") == "resource" and isinstance(resource, dict) and isinstance(resource.get("blob"), str):
        return resource, "blob"
    return None


def _is_image(part: Any) -> bool:
    found = _binary_field(part)
    return found is not None and (part["type"] == "image"
                                  or str(found[0].get("mimeType") or "").lower().startswith("image/"))


def _is_resource_blob(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "resource" and _binary_field(part) is not None


def _masked(value: Any, cfg: Any) -> Any:
    """Configured secrets masked in every string and key, the MCP result policy."""
    from ouroboros.mcp_schema import _redact_error_text

    if isinstance(value, str):
        return _redact_error_text(value, cfg)
    if isinstance(value, list):
        return [_masked(item, cfg) for item in value]
    if isinstance(value, dict):
        return {_masked(key, cfg): _masked(item, cfg) for key, item in value.items()}
    return value


def _protocol_view(value: Any, model: Any, cfg: Any, binary: Any = None) -> Any:
    """``value``, the JSON of SDK object ``model``, with configured secrets masked in its data.

    A model's field names, its ``type`` and the media type opening its ``mimeType`` are protocol
    vocabulary and stay exact; its protocol binary field stays exact, or becomes ``binary``. Fields
    outside the model's schema, plain maps, MIME parameters and all other strings are masked."""
    found = _binary_field(value)

    def view(node: Any, source: Any) -> Any:
        if not isinstance(node, dict) or isinstance(source, dict):
            return _masked(node, cfg)
        fields = getattr(type(source), "model_fields", None)
        schema = {field.alias or name: name for name, field in fields.items()} if fields else {key: key for key in node}
        out = {}
        for key, item in node.items():
            name = schema.get(key)
            if found is not None and node is found[0] and key == found[1]:
                out[key] = item if binary is None else binary
            elif name is None:
                out[_masked(key, cfg)] = _masked(item, cfg)
            elif name == "type" and isinstance(item, str):
                out[key] = item
            elif name == "mimeType" and isinstance(item, str) and (head := _MEDIA_TYPE.match(item)):
                out[key] = head.group(0) + _masked(item[head.end():], cfg)
            else:
                out[key] = view(item, getattr(source, name, None))
        return out

    return view(value, model)


def _part(item: Any) -> dict:
    """The ordinary JSON view of one content part, with SDK annotations made JSON-safe."""
    from ouroboros.mcp_schema import _serialize_content_part

    part = _serialize_content_part(item)
    dump = getattr(part.get("annotations"), "model_dump", None)
    if callable(dump):
        part["annotations"] = dump(mode="json", by_alias=True, exclude_none=True)
    return part


def _response_bytes(raw: Any, parts: list, cfg: Any) -> bytes:
    """The complete returned value as canonical JSON, through ``_protocol_view``: data masked,
    protocol vocabulary and binary fields exact."""
    payload = None
    dump = getattr(raw, "model_dump", None)
    if callable(dump):
        try:
            payload = dump(mode="json", by_alias=True)
        except (TypeError, ValueError):
            payload = None
    if not isinstance(payload, dict):
        payload = {"content": parts, "isError": bool(getattr(raw, "isError", False) or getattr(raw, "is_error", False)),
                   "structuredContent": getattr(raw, "structuredContent", None)}
    items = list(getattr(raw, "content", None) or [])
    content = [_protocol_view(part, items[index] if index < len(items) else None, cfg)
               for index, part in enumerate(payload.get("content") or [])]
    rest = _protocol_view({key: value for key, value in payload.items() if key != "content"}, raw, cfg)
    return json.dumps({**rest, "content": content}, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _saved_image(drive_root: pathlib.Path, task_id: str, source: dict, index: int, part: dict) -> dict:
    """Decode one protocol image into its own task file: ``{path, size}`` or ``{gap}``. The exact
    bytes are kept whatever their format; the shared image loader decides when they are viewed."""
    from ouroboros.artifacts import store_actor_source_bytes, task_artifact_dir_path
    from ouroboros.image_preparation import image_mime

    container, field = _binary_field(part)
    try:
        data = base64.b64decode("".join(container[field].split()), validate=True)
    except ValueError as exc:
        return {"gap": f"image data is not valid base64 ({exc})"}
    mime = image_mime(data)  # names the file only; an unknown signature keeps a generic suffix
    try:
        ref = store_actor_source_bytes(drive_root, task_id, category="tool_results",
                                       source_id=f"mcp-{source['sha256'][:16]}.content-{index}",
                                       data=data, extension=mime.split("/")[-1] if mime else "image")
    except Exception as exc:  # noqa: BLE001 - the exact bytes stay in the retained response
        return {"gap": f"image file not saved ({type(exc).__name__})"}
    return {"path": task_artifact_dir_path(drive_root, task_id) / ref["path"], "size": len(data)}


def _saved_resource(drive: pathlib.Path, canonical: pathlib.Path, task_id: str, source: dict, index: int,
                    part: dict) -> dict:
    """Register decoded blob bytes under a host-generated name in the execution store ``drive`` and, for a split
    drive, the same immutable bytes under that name in the ``canonical`` store, as ``send_file`` does: the printed
    canonical path outlives the drive like the sources beside it. The URI is never read."""
    from ouroboros.artifacts import store_task_artifact_bytes, task_artifact_dir_path

    container, field = _binary_field(part)
    try:
        data = base64.b64decode("".join(container[field].split()), validate=True)
    except ValueError as exc:
        return {"gap": f"resource data is not valid base64 ({exc})"}
    media_type = str(container.get("mimeType") or "").split(";", 1)[0].strip().lower()
    suffix = mimetypes.guess_extension(media_type, strict=False) or ".bin"
    if not re.fullmatch(r"\.[a-zA-Z0-9]{1,12}", suffix):
        suffix = ".bin"
    digest = hashlib.sha256(data).hexdigest()
    name = f"mcp-{source['sha256'][:16]}-content-{index}-{digest}{suffix}"
    try:
        ref = store_task_artifact_bytes(drive, task_id, name, data, kind="mcp_resource")
    except Exception as exc:  # noqa: BLE001 - the exact base64 remains in the retained response
        return {"gap": f"resource artifact not saved ({type(exc).__name__})"}
    saved = {"path": task_artifact_dir_path(drive, task_id) / ref["path"], "size": len(data), "sha256": ref["sha256"]}
    if canonical != drive:
        try:
            store_task_artifact_bytes(canonical, task_id, name, data, kind="mcp_resource")
            saved["path"] = task_artifact_dir_path(canonical, task_id) / ref["path"]
        except Exception as exc:  # noqa: BLE001 - the execution copy stands; the drive's custody adopts it on settling
            log.warning("MCP resource artifact has no canonical copy; its execution path is shown", exc_info=True)
            saved["note"] = (f"canonical copy not saved ({type(exc).__name__}): this execution-drive path lasts until "
                             "the drive retires; the task's durable artifact row then names the copy kept")
    return saved


def project_returned(adapted: ToolResult, raw: Any, ctx: Any, cfg: Any, tool_name: str) -> Optional[ToolResult]:
    """``adapted`` retained and projected for ``ctx``'s task when ``raw`` holds a protocol
    image or embedded blob; ``None`` keeps the ordinary projection."""
    from ouroboros.artifacts import store_actor_source_bytes, task_artifact_dir_path
    from ouroboros.mcp_schema import _model_facing_result, _redact_error_text
    from ouroboros.tool_access import canonical_data_root

    owner = _owner(ctx)
    try:
        items = list(getattr(raw, "content", None) or []) if raw is not None else []
        parts = [_part(item) for item in items]
    except Exception:  # noqa: BLE001 - the ordinary projection still carries the complete response
        log.warning("MCP binary projection unavailable; the ordinary projection is used", exc_info=True)
        return None
    if not any(_is_image(part) or _is_resource_blob(part) for part in parts):
        return None
    try:
        if owner is None:
            raise LookupError("no task owns this call")
        root, drive = canonical_data_root(ctx), pathlib.Path(getattr(ctx, "drive_root")).resolve(strict=False)
    except Exception as exc:  # noqa: BLE001 - nowhere to keep the bytes: images stay ordinary, blobs described
        if owner is not None:
            log.warning("MCP binary projection has no task store; nothing is retained", exc_info=True)
        if not any(_is_resource_blob(part) for part in parts):
            return None
        why = str(exc) if owner is None else f"its task store is unavailable ({type(exc).__name__})"
        return _withheld_result(adapted, raw, items, parts, cfg, tool_name, why)
    source, meta = None, {}
    try:
        source = store_actor_source_bytes(root, owner[0], category="tool_results",
                                          source_id=f"mcp_{cfg.id}__{tool_name}.response",
                                          data=_response_bytes(raw, parts, cfg), extension="json")
        note = (f"MCP response retained exactly: read_file(path={str(task_artifact_dir_path(root, owner[0]) / source['path'])!r}); "
                f"{source['size']} bytes, sha256 {source['sha256']}.")
        meta["mcp_response_source"] = source
    except Exception as exc:  # noqa: BLE001 - an image's sole payload then stays inline; a blob is described
        note = (f"MCP response retention failed ({type(exc).__name__}): its images stay inline above, its embedded "
                "resource blobs are described, not shown, and no binary file or automatic image attachment is offered.")
        meta["mcp_response_retention_gap"] = type(exc).__name__
    try:
        producer = _model_facing_result(cfg, tool_name, _projected_body(
            adapted, raw, items, parts, source, owner, root, cfg, deliverables=drive,
            withheld=f"response retention failed ({meta.get('mcp_response_retention_gap')})"))
        if source is not None and adapted.status == "ok" and any(_is_image(part) for part in parts):
            meta["mcp_image_owner"] = owner
    except Exception as exc:  # noqa: BLE001 - the remote call is complete: a named gap, never a failure or a resend
        log.warning("MCP binary projection failed after the remote call", exc_info=True)
        if any(_is_resource_blob(part) for part in parts):
            withheld = (f"its projection failed ({type(exc).__name__}); "
                        + (_RETAINED if source is not None else "response retention failed"))
            producer = _model_facing_result(cfg, tool_name, _withheld_body(adapted, raw, items, parts, cfg, withheld))
        else:
            producer = _model_facing_result(cfg, tool_name, _redact_error_text(adapted.text, cfg))
        note += (f" Its projection failed ({type(exc).__name__}): the ordinary result stays above, embedded "
                 "resource blobs described, and no image is attached automatically.")
        meta["mcp_response_projection_gap"] = type(exc).__name__
    return ToolResult(status=adapted.status, code=adapted.code, text=f"{producer}\n\n{note}",
                      meta={**adapted.meta, **meta}, producer_text=producer, host_annotations=(note,))


def _withheld(container: dict, field: str, why: str) -> str:
    """An embedded resource's blob described, never shown: its decoded size from the base64 length alone."""
    text = "".join(str(container[field]).split())
    size = len(text) * 3 // 4 - (2 if text.endswith("==") else 1 if text.endswith("=") else 0)
    return f"[binary resource, about {max(size, 0)} bytes, not shown: {why}]"


def _withheld_body(adapted: ToolResult, raw: Any, items: list, parts: list, cfg: Any, why: str) -> str:
    """The ordinary rendering with each embedded resource blob described (``_withheld``); a rendering that fails
    still never falls back to the raw base64, only to the error bit and a count."""
    try:
        return _projected_body(adapted, raw, items, parts, None, None, None, cfg, withheld=why)
    except Exception as exc:  # noqa: BLE001 - nothing of the payload is shown then
        count = sum(1 for part in parts if _is_resource_blob(part))
        body = f"(an MCP result with {count} embedded binary resource(s), not shown: {why}; rendering failed: {type(exc).__name__})"
        return f"⚠️ MCP_TOOL_ERROR: {body}" if adapted.status == "error" else body


def _withheld_result(adapted: ToolResult, raw: Any, items: list, parts: list, cfg: Any, tool_name: str,
                     why: str) -> ToolResult:
    """A result whose blobs have nowhere to be kept: its text, URIs and error bit as the server gave them, each
    embedded resource blob described and its bytes not retained; images stay as the ordinary projection has them."""
    from ouroboros.mcp_schema import _model_facing_result

    producer = _model_facing_result(cfg, tool_name, _withheld_body(adapted, raw, items, parts, cfg, why))
    note = (f"MCP embedded resource bytes were not retained ({why}); each is described above, never shown, "
            "and its URI is data, not fetched.")
    return ToolResult(status=adapted.status, code=adapted.code, text=f"{producer}\n\n{note}",
                      meta={**adapted.meta, "mcp_resource_gap": why}, producer_text=producer, host_annotations=(note,))


def _projected_body(adapted: ToolResult, raw: Any, items: list, parts: list, source: Optional[dict],
                    owner: Optional[list], root: Optional[pathlib.Path], cfg: Any, *, withheld: str = "",
                    deliverables: Optional[pathlib.Path] = None) -> str:
    """The ordinary rendering with each binary field a marker; exact, unmasked, without a source, except an
    embedded resource blob, which is described (``withheld``: why) and never inlined. Images are sources under
    ``root``; a blob is a deliverable of the execution store ``deliverables`` (``_saved_resource``)."""
    from ouroboros.mcp_schema import _content_part_text, _redact_error_text, _stringify_call_result

    shown = []
    for index, (item, part) in enumerate(zip(items, parts)):
        found = _binary_field(part)
        if found is None:
            shown.append(SimpleNamespace(text=_redact_error_text(_content_part_text(item), cfg)))
            continue
        if source is None:
            binary = _withheld(*found, withheld) if _is_resource_blob(part) else found[0][found[1]]
        elif _is_image(part):
            saved = _saved_image(root, owner[0], source, index, part)
            binary = (f"[image data, {saved['size']} bytes, retained as {saved['path']}]"
                      if "path" in saved else f"[{saved['gap']}; {_RETAINED}]")
            if _is_resource_blob(part):
                resource = _saved_resource(deliverables, root, owner[0], source, index, part)
                binary += (f" [task artifact {resource['path']}; sha256 {resource['sha256']}]"
                           if "path" in resource else f" [{resource['gap']}; {_RETAINED}]")
                binary += f" [{resource['note']}]" if "note" in resource else ""
        elif _is_resource_blob(part):
            saved = _saved_resource(deliverables, root, owner[0], source, index, part)
            binary = (f"[binary resource, {saved['size']} bytes, task artifact {saved['path']}; "
                      f"sha256 {saved['sha256']}]" if "path" in saved
                      else f"[{saved['gap']}; {_RETAINED}]") + (f" [{saved['note']}]" if "note" in saved else "")
        else:
            binary = f"[binary data {_RETAINED}]"
        shown.append(SimpleNamespace(text=json.dumps(_protocol_view(part, item, cfg, binary), ensure_ascii=False)))
    return _stringify_call_result(SimpleNamespace(
        content=shown, isError=adapted.status == "error",
        structuredContent=_masked(getattr(raw, "structuredContent", None), cfg)))


def attach_returned_images(ctx: Any, result: ToolResult, staged_messages: Optional[list]) -> dict:
    """Attach a successful result's retained images to the staged history, up to the image floor.

    ``ctx`` is the original task context, never a staging copy: it must be the stamped
    task attempt and it receives the eviction stamp. An unreadable or unverified source is
    a gap; nothing attaches and nothing runs again."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_images import image_floor
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.tools.vision import attach_local_image_to_context

    observation: dict = {"status": "unavailable", "items": [], "_blocks": []}
    owner = _owner(ctx)
    if owner is None or list(result.meta.get("mcp_image_owner") or ()) != owner:
        observation["note"] = "the retained images belong to another task attempt"
        return observation
    source = dict(result.meta.get("mcp_response_source") or {})
    try:
        root = canonical_data_root(ctx)
        payload = json.loads(read_actor_source_bytes(root, owner[0], source))
        staged = ctx
        if staged_messages is not None:
            staged = copy.copy(ctx)
            staged.messages = staged_messages  # never rebind the shared live context
        keep = image_floor(getattr(getattr(ctx, "context_fit_plan", None), "preferred_mode", "max"))[0]
        for index, part in enumerate(payload.get("content") or []):
            if not _is_image(part):
                continue
            item = {"content_index": index, "status": "unavailable"}
            observation["items"].append(item)
            saved = _saved_image(root, owner[0], source, index, part)
            if "gap" in saved:
                item["note"] = saved["gap"]
            elif len(observation["_blocks"]) >= keep:
                item.update(status="source_only", path=str(saved["path"]))
            else:
                ok, message = attach_local_image_to_context(staged, str(saved["path"]), stamp=ctx, observation=item)
                if ok:
                    item["status"] = "attached"
                    observation["_blocks"].append((item, staged.messages[-1]["content"][-1]))
                else:
                    item["note"] = message
    except Exception as exc:  # noqa: BLE001 - a gap, never a failed call or a re-run
        observation["note"] = f"retained response unavailable ({type(exc).__name__}: {exc})"
    return observation


def settle_returned_images(rows: list, observations: list, history: list) -> None:
    """Record each attached block's final state in the staged ``history`` and note it on its row."""
    live = {id(block) for row in history if isinstance(row.get("content"), list) for block in row["content"]}
    for row, observation in zip(rows, observations):
        blocks = observation.pop("_blocks", None) if isinstance(observation, dict) else None
        if blocks is None:
            continue
        for item, block in blocks:
            if id(block) not in live:
                item.update(status="evicted", note="a later image of this batch replaced it; its placeholder names the file")
        states = [item["status"] for item in observation["items"]]
        observation["status"] = ("attached" if states and set(states) == {"attached"}
                                 else "partial" if "attached" in states else "unavailable")
        summary: dict = {"status": observation["status"]}
        for item in observation["items"]:
            entry = {str(item["content_index"]): item["note"]} if item.get("note") else item["content_index"]
            summary.setdefault(item["status"], []).append(entry)
        if observation.get("note"):
            summary["note"] = observation["note"]
        typed = row["tool_result"]
        note = "Host image attachment: " + json.dumps(summary, ensure_ascii=False)
        text = f"{typed.text}\n\n{note}"
        row.update(result=text, tool_result=dataclasses.replace(
            typed, text=text, producer_text=typed.producer_text if typed.producer_text is not None else typed.text,
            host_annotations=typed.host_annotations + (note,)))
