"""Explicit local media for the current model, as durable tool-result references.

The tool reads locally and publishes no bytes or new model call. The batch keeps
the references beside its exact text. The ordinary send prepares only what its
bound recipient and wire can carry; the receipt of that send owns delivery.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import sys
from typing import Any

from ouroboros.chat_uploads import ORIGINAL_SCAN_BYTES, original_media
from ouroboros.tools.media import _page_spans, _resolve_local_file, _select_pages
from ouroboros.tools.tool_catalog import ToolEntry
from ouroboros.tools.tool_result import (
    TOOL_MEDIA_REFS_KEY, ToolResult, _MAX_META_BYTES, _publish_tool_result, completed_local_read,
)
from ouroboros.tools.vision_media import MEDIA_MAX_BYTES, MEDIA_REF_KEY, _no_form, _occurrence, attachment_reference
from ouroboros.tools.vision_media_recipient import (
    ADMITTED_TO_KEY, media_consent_refusal, media_recipient_witness, row_admitted_to, target_wire_without_media,
)

log = logging.getLogger(__name__)

_MAX_FILES = 16  # one existing video read can yield sixteen frames
CUT_RECORD = ".cut_source.json"  # beside the files one call cut, by that call: what they were cut from


def result_media_facts(result: dict) -> dict:
    """Only a settled, host-owned local read can name media references."""
    typed = result.get("tool_result")
    if result.get("fn_name") != "view_media" or result.get("is_error") or not isinstance(typed, ToolResult) or typed.status != "ok":
        return {}
    refs = typed.meta.get(TOOL_MEDIA_REFS_KEY)
    return {TOOL_MEDIA_REFS_KEY: refs} if refs else {}


def is_cut_path(ctx: Any, path: pathlib.Path) -> bool:
    return _artifact_family(ctx, path) in {"video_frames", "pdf_pages"}


def record_cut(ctx: Any, folder: pathlib.Path, facts: dict) -> None:
    """Leave beside the files a call cut what they were cut from (``cut_source``), before their address is returned."""
    from ouroboros.utils import atomic_write_json

    origin = facts.get("input_origin") or {}
    owner = origin.get("owner_file") if origin else _managed_attachment(ctx, pathlib.Path(facts["source_path"]))
    try:
        atomic_write_json(folder / CUT_RECORD, {**facts, "owner_file": bool(owner)})
    except OSError:  # without it a frame or a page is an ordinary picture, and any other part is cut again
        log.warning("The cut's source record was not written in %s", folder, exc_info=True)


def cut_source(path: Any, digest: str = "") -> dict:
    """The root identity and coverage of a cut, by the record beside it; {} when there is none to read, or when it is
    not of these bytes (``digest``). Nothing reopens the source."""
    path = pathlib.Path(path)
    try:
        cut = json.loads((path.parent / CUT_RECORD).read_text(encoding="utf-8"))
        coverage, file = _coverage(cut, path.name)
        if not file or not file["sha256"] or digest and digest != file["sha256"]:
            return {}
        origin, zero = cut.get("input_origin") or {}, file.get("zero_sec")
        if file is cut.get("sound_file"):
            zero = file["range_sec"][0]
        if origin and coverage.get("pages"):
            coverage = pdf_cut_coverage(origin, coverage["pages"], cut["pages_total"])
        elif origin:
            coverage = _shift_coverage(coverage, origin)
            zero = None if zero is None else round(zero + origin["zero_sec"], 6)
        if coverage.get("times_sec") == [None]:  # no time tells this still from another one: its file does
            coverage["output"] = f"{path.parent.name}/{path.name}"
        return {"source_path": origin.get("source_path", cut["source_path"]),
                "source_sha256": origin.get("source_sha256", cut["source_sha256"]),
                "access": "sample", "coverage": coverage, "sample_sha256": file["sha256"],
                **({"owner_file": True} if cut.get("owner_file") else {}),
                **({"zero_sec": zero} if zero is not None else {})}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def media_cut_source(ctx: Any, path: pathlib.Path, digest: str = "") -> dict:
    """``cut_source`` of a WAV, MP4 or PDF. Unlike a picture it keeps its source's recipient, so one written by our
    tools whose record is missing or of other bytes is refused, not taken for a file of its own."""
    source = cut_source(path, digest)
    if not source and is_cut_path(ctx, path):
        raise ValueError("The local cut has no source record of these bytes. Extract it again in this work.")
    return source


def picture_source(block: dict) -> dict:
    """``cut_source`` of the frame or page a picture part (or ``vlm_query``'s payload) shows; {} for any other."""
    path = block.get("_admitted_path") or block.get("_source_path") or block.get("input_path")
    digest = block.get("_source_sha256") or block.get("source_sha256")
    return cut_source(path, str(digest)) if path and digest else {}


def unshared_picture(blocks: Any, model: str, role: str) -> str:
    """Why ``model``'s server engine gets no frame or page of the owner's file among ``blocks``: its connection has no
    Media sharing (``media_consent_refusal``). "" for any other picture and any other route."""
    why = media_consent_refusal(model, role) if model else ""
    return why if why and any(picture_source(block).get("owner_file") for block in blocks) else ""


def pdf_cut_coverage(origin: dict, pages: str, total: int) -> dict:
    """Translate the child PDF's one-based positions through its parent's ordered page selection."""
    if not origin:
        return {"pages": pages, "of": total}
    parent = origin["coverage"]
    root_total = parent.get("of")
    if not root_total or not parent.get("pages"):
        raise ValueError("The local PDF cut's page map is unavailable.")
    mapping, past, bad = _select_pages(parent["pages"], root_total)
    positions, extra, refused = _select_pages(pages, total)
    if len(mapping) != total or past or bad or extra or refused:
        raise ValueError("The local PDF cut's page map differs from its pages.")
    return {"pages": _page_spans([mapping[position - 1] for position in positions]), "of": root_total}


def _track_spans(coverage: dict) -> dict:
    """Read either partitioned coverage or an older record with overlapping tracks."""
    if "track_spans" in coverage:
        return coverage["track_spans"]
    spans = {}
    for piece in coverage.get("pieces", [coverage]):
        for track in ("picture", "sound"):
            if not piece.get(track):
                continue
            intervals = spans.setdefault(track, [])
            if "from_sec" in piece:
                intervals.append((piece["from_sec"], piece["to_sec"]))
    return spans


def _track_coverage(spans: dict) -> dict:
    """Partition one clip at measured boundaries. Without both bounds we cannot claim a track plays alone."""
    if not all(spans.values()):
        # Keep any known limits for later cuts even when the receipt can only name the tracks.
        return {"picture": "picture" in spans, "sound": "sound" in spans,
                **({"track_spans": spans} if any(spans.values()) else {})}
    edges = sorted({at for intervals in spans.values() for span in intervals for at in span})
    pieces = []
    for start, end in zip(edges, edges[1:]):
        tracks = {track: any(low <= start and end <= high for low, high in spans.get(track, ()))
                  for track in ("picture", "sound")}
        if not any(tracks.values()):
            continue
        if pieces and pieces[-1]["to_sec"] == start and all(pieces[-1][k] == v for k, v in tracks.items()):
            pieces[-1]["to_sec"] = end
        else:
            pieces.append({"from_sec": start, "to_sec": end, **tracks})
    return {"pieces": pieces} if len(pieces) > 1 else (pieces[0] if pieces else {})


def _shift_coverage(coverage: dict, origin: dict) -> dict:
    """Move a subclip's times into the original recording without credit past a known track end."""
    zero = origin.get("zero_sec")
    if zero is None:
        raise ValueError("The previous clip's start in the source recording could not be verified.")
    parent = _track_spans(origin["coverage"])
    if "times_sec" in coverage:
        bounds = parent.get("picture", ())
        times = [round(at + zero, 6) if at is not None else None for at in coverage["times_sec"]]
        if bounds or "picture" not in parent:
            times = [at if at is not None and any(first <= at < last for first, last in bounds) else None for at in times]
        return {**coverage, "times_sec": times}
    shifted = {}
    for track, intervals in _track_spans(coverage).items():
        if track not in parent:
            continue
        if not intervals or not parent[track]:
            shifted[track] = []
        for start, end in intervals:
            for first, last in parent[track]:
                low, high = max(first, round(start + zero, 6)), min(last, round(end + zero, 6))
                if low < high:
                    shifted.setdefault(track, []).append((low, high))
    return _track_coverage(shifted)


def _coverage(cut: dict, name: str) -> tuple[dict, dict]:
    for file in cut.get("files", []):
        if file.get("file") == name:
            return {"pages": file.get("pages") or cut.get("delivered"), "of": cut.get("pages_total")}, file
    for frame in cut.get("frames", []):
        if frame.get("file") == name:  # one chosen still at its own time (unknown stays None)
            return {"times_sec": [frame.get("pts_sec")], "frames": 1, "picture": True, "sound": False}, frame
    sound, clip = cut.get("sound_file") or {}, cut.get("clip_file") or {}
    if sound.get("file") == name:
        start, end = sound["range_sec"]
        return {"from_sec": start, "to_sec": end, "sound": True, "picture": False}, sound
    if clip.get("file") == name:
        tracks = ("picture", "sound") if clip.get("sound") else ("picture",)
        return _track_coverage({track: [span] if (span := clip.get(f"{track}_range_sec")) else []
                                for track in tracks}), clip
    return {}, {}


def _data_roots(ctx: Any, path: pathlib.Path) -> set[pathlib.Path]:
    from ouroboros.task_custody import child_layout_owner
    from ouroboros.tool_access import profile_readable_root_paths
    from ouroboros.tool_access_paths import optional_canonical_data_root

    roots = {root for label, root in profile_readable_root_paths(ctx) if label == "runtime_data"}
    if canonical := optional_canonical_data_root(ctx):
        roots.add(canonical)
    if drive := getattr(ctx, "drive_root", None):
        roots.add(pathlib.Path(drive).resolve())
    # A retained reference can outlive its producing child. Recognize only the
    # host's own drive layouts under known data roots, never arbitrary suffixes.
    for root in tuple(roots):
        if not path.is_relative_to(root):
            continue
        tail = path.relative_to(root).parts
        while tail:
            prefix = tuple(part.casefold() for part in tail[:4])
            width = next((n for n in (2, 4) if child_layout_owner(prefix[:n])), 0)
            if not width:
                break
            root, tail = root.joinpath(*tail[:width]), tail[width:]
            roots.add(root)
    return roots


def _artifact_family(ctx: Any, path: pathlib.Path) -> str:
    for root in _data_roots(ctx, path):
        store = root / "task_results" / "artifacts"
        if path.is_relative_to(store) and len(parts := path.relative_to(store).parts) >= 3:
            return parts[1].casefold()
    return ""


def _managed_attachment(ctx: Any, path: pathlib.Path) -> bool:
    """An attachment's storage address can survive its row; it grants no new recipient."""
    from ouroboros.artifacts import _ATTACHMENTS_SUBDIR, _CHAT_MEDIA_SUBDIR
    from ouroboros.chat_uploads import uploads_dir

    if any(path.is_relative_to(uploads_dir(root)) for root in _data_roots(ctx, path)):
        return True
    return _artifact_family(ctx, path) in {_ATTACHMENTS_SUBDIR, _CHAT_MEDIA_SUBDIR}


def _held_rows(ctx: Any, path: pathlib.Path) -> list:
    """What the one task whose store holds the staged copy at ``path`` recorded of it: the rows of its input manifest
    and of its later letters' and answers', else the owner row it was staged from (``_sent_rows``, which a saved upload
    itself asks too). By that exact owner and address, never by a file's own name, equal bytes or what a room said."""
    from ouroboros.artifacts import _ATTACHMENTS_SUBDIR, resolve_attachment_manifest
    from ouroboros.chat_uploads import uploads_dir
    from ouroboros.delegate_documents import task_contract
    from ouroboros.owner_mailbox import owner_attachment_manifest
    from ouroboros.task_results import load_task_result
    from ouroboros.tool_access import canonical_data_root

    for root in _data_roots(ctx, path):
        if path.parent == uploads_dir(root):
            return _sent_rows(ctx, None, path.name)
        store = root / "task_results" / "artifacts"
        if path.is_relative_to(store):
            holder, *inside = path.relative_to(store).parts
            record = None if holder == str(getattr(ctx, "task_id", "") or "") else (
                load_task_result(canonical_data_root(ctx), holder, strict=True) or {})
            contract = task_contract(ctx) if record is None else record.get("task_contract")
            rows = [row for row in (*resolve_attachment_manifest(root, holder, contract),
                                    *owner_attachment_manifest(root, holder, answers=True))
                    if row["status"] == "staged" and row.get("relpath") == "/".join(inside)]
            return rows or (_sent_rows(ctx, record, inside[-1]) if inside[:1] == [_ATTACHMENTS_SUBDIR] else [])
    return []


def _sent_rows(ctx: Any, record: dict | None, name: str) -> list:
    """The owner rows a file no manifest names came from, each with the word of its own acceptance: a held or quoted row
    of the task that keeps the copy (``record``; None: this one), else, for this one, a row among my human's words for
    its work (a helper's birth stages those). ``name`` is the saved upload's id, unique to one accepted file."""
    from ouroboros.artifacts import _safe_attachment_name
    from ouroboros.chat_chain import resolve_row
    from ouroboros.chat_uploads import row_attachments, upload_id
    from ouroboros.owner_relay import _words_identity
    from ouroboros.owner_words import work_words
    from ouroboros.tool_access import canonical_data_root

    root = canonical_data_root(ctx)

    def named(refs: Any) -> list:
        return [ref for ref in refs or ()
                if (uid := upload_id(ref.get("upload"))) and name in (uid, _safe_attachment_name(uid))]

    def sent(row: dict) -> list:
        return [{**row_admitted_to(row), "size": ref.get("size"), "sha256": ref.get("sha256")}
                for ref in named(row_attachments(row, row.get("_owner_source_root") or root))]

    held = getattr(ctx, "_held_owner_messages", None) if record is None else record.get("held_owner_messages")
    rows = [ref for row in (held or {}).values() if isinstance(row, dict) for ref in sent(row)]
    if rows or record is not None:
        return rows
    for said in work_words(ctx)[0]:  # by value and without the acceptance: only its stored row says that
        address = said.get("address") or _words_identity(said)
        if named(said.get("attachments")) and isinstance(address, str) and address.startswith("row:"):
            rows += sent(resolve_row(said.get("_owner_source_root") or root, address)[0] or {})
    return rows


def _withheld(ref: dict, pin: dict | None, cut: bool) -> str:
    """Why this one record of an owner's file does not let it, or a WAV, MP4 or PDF ``cut`` from it, go to ``pin``
    (None: to the owner's chosen Vision); "" when it does: only to the recipient its Send confirmed."""
    if route := ref.get("route") or {}:
        word = "none" if "none" in route else media_recipient_witness({"key": route.get("key")})
    else:
        word = str(ref.get(ADMITTED_TO_KEY) or "") if cut else ""
    if word == "none":
        return str(route.get("none") or "its Send recorded that no recipient gets it")
    if not word:
        return "no recipient was confirmed for it when it was sent"
    if pin is None or word == media_recipient_witness({"key": pin["key"]}):
        return ""
    return "it was attached for another model, connection or account"


def owner_original(ctx: Any, path: pathlib.Path, pin: dict | None = None, *, cut: bool = False) -> dict | None:
    """Reuse the owner's existing recipient and byte identity, never mint a new one for their original. A WAV, MP4 or
    PDF ``cut`` from it also goes where the copy's own Send let it (``vision_media_recipient.admitted_to``), read from
    this transcript's reference or, where none names the copy, from the records of the work that holds it. Every record
    of the copy must let it (``_withheld``), and without one nothing goes, whoever asks. Without a ``pin`` separate
    Vision asks; its own choice and consent are judged apart. A frame or a page is a picture and never asks."""
    related = []
    for row in getattr(ctx, "messages", None) or ():
        blocks = row.get("content") if isinstance(row, dict) else None
        if not isinstance(blocks, list) or row.get("role") == "tool":
            continue
        for block in blocks:
            ref = block.get(MEDIA_REF_KEY) if isinstance(block, dict) else None
            if isinstance(ref, dict) and ref.get("path") == str(path):
                related.append(ref)
    if not related:
        if not _managed_attachment(ctx, path):
            return None
        related = _held_rows(ctx, path) if cut else []
    why = next(filter(None, (_withheld(r, pin, cut) for r in related)), "") if related else (
        "no record of its Send was found here")
    if why:
        raise ValueError(f"The owner attachment has no confirmed grant to this recipient: {why}. "
                         "Ask the owner to attach it here.")
    if any((r.get("size"), r.get("sha256")) != (related[0].get("size"), related[0].get("sha256")) for r in related):
        raise ValueError("Multiple captured versions have this path. Ask for a new attachment to identify the intended file.")
    return related[-1]


def _fresh_reference(path: pathlib.Path, pin: dict | None, room: int) -> dict:
    from ouroboros.image_preparation import image_mime

    with path.open("rb") as handle:
        head = handle.read(64)
        if mime := image_mime(head):
            handle.seek(0)
            raw = handle.read(room + 1)
            if len(raw) > room:
                raise ValueError("It exceeds the remaining local media byte budget.")
            return {"type": "text", "text": f"[Tool image: {path.name}]", MEDIA_REF_KEY: {
                "path": str(path), "name": path.name, "mime": mime, "kind": "image", "size": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(), "route": None}}
    ref = attachment_reference(path, path.name, admitted=pin)
    if not ref or MEDIA_REF_KEY not in ref or ref[MEDIA_REF_KEY].get("unsent"):
        raise ValueError("No inline form for this file. For video or PDF, extract the frames, audio or pages you need.")
    return ref


def _local_path(ctx: Any, text: str) -> pathlib.Path:
    """The one file ``text`` names through the shared path guard; ``_room_for`` judges its size."""
    path, failure = _resolve_local_file(ctx, text, max_bytes=sys.maxsize)
    if path is None:
        raise ValueError(failure)
    return path


def _room_for(path: pathlib.Path, pin: dict | None, taken: dict) -> int:
    """What the send budget leaves this file, from its first bytes and size: one the recipient's wire has no form for,
    or one over that, is neither read whole nor counted. ``taken`` counts each MIME type apart: only the send knows
    which of them the engine declares (``vision_media``), so a file it will leave out takes no room here from one it
    can carry. The send itself holds the bound over all types, in the caller's order."""
    from ouroboros.image_preparation import image_mime

    with path.open("rb") as handle:
        head = handle.read(ORIGINAL_SCAN_BYTES)
    mime, kind, container = original_media(head, path.name)
    room = MEDIA_MAX_BYTES - taken.get(mime or image_mime(head[:64]), 0)
    if container:
        why = "No inline form for this file"
    elif kind and not pin:
        why = "No active model recipient was confirmed for a video, audio or PDF"
    elif kind and (lane := pin.get("lane")):  # ours, not a wire of the model's name
        why = f"Our {lane} lane carries no video, audio or PDF"
    elif kind and (wire := target_wire_without_media(pin["model"], kind, mime)):
        why = _no_form(wire)
    elif (size := path.stat().st_size) > room:
        why = f"It exceeds the remaining local media byte budget ({size} bytes, {room} left)"
    else:
        return room
    raise ValueError(f"{why}. For video or PDF, extract the frames, audio or pages you need.")


def source_account(ref: dict, seen: dict, accounts: dict) -> tuple[str, str]:
    """Bind all reads to the root bytes and destination key. A Reply's task id and the model's display name
    need not survive renewal. Older checkpoints hashed the whole route, including for cuts made before renewal."""
    source, route = ref.get("tool_source") or {}, ref["route"]
    root = {"path": source.get("source_path", ref["path"]), "sha256": source.get("source_sha256", ref["sha256"])}
    key = {"key": route["key"]}
    identity = _occurrence({**root, "route": key})
    for candidate in (identity, _occurrence({**root, "route": route}),
                      _occurrence({**root, "route": {**key, "model": route.get("model")}})):
        if account := (seen.get(candidate) or {}).get("account") or accounts.get(candidate):
            return identity, account
    return identity, ""


def _read_reference(ctx: Any, path: pathlib.Path, pin: dict | None, taken: dict) -> dict:
    """``pin``: the confirmed recipient, our own lane, which carries no original, or None. Only a video, audio or PDF
    is bound to it: a picture goes with every send as an attached photo does (``vision_routing``)."""
    from ouroboros.image_preparation import image_mime

    with path.open("rb") as handle:
        picture = bool(image_mime(handle.read(64)))
    source = cut_source(path) if picture else media_cut_source(ctx, path)
    if picture and not source and _managed_attachment(ctx, path):
        raise ValueError("Use view_image for a staged image in your own context.")
    room, owner = _room_for(path, pin, taken), None
    if not picture:
        source_path = pathlib.Path(source["source_path"]) if source else path
        owner = owner_original(ctx, source_path, pin, cut=bool(source))
        if source and owner and source["source_sha256"] != owner.get("sha256"):
            raise ValueError("The derived file's source does not match the granted attachment bytes.")
    if owner and not source:
        if owner.get("unsent"):
            raise ValueError("No inline form for this attachment. For video or PDF, extract the frames, audio or pages you need.")
        block = {"type": "text", "text": f"[Tool file: {path.name}]", MEDIA_REF_KEY: dict(owner)}
    else:
        block = _fresh_reference(path, pin, room)
    ref = block[MEDIA_REF_KEY]
    if ref["size"] > room:
        raise ValueError("It exceeds the remaining local media byte budget.")
    if source and source["sample_sha256"] != ref["sha256"]:  # kept host-only beside the source's, for dedupe
        if not picture:
            raise ValueError("The derived file changed since the local cut was produced.")
        source = {}  # another picture was written there: an ordinary one
    ref["tool_source"] = ({key: value for key, value in source.items() if key != "zero_sec"} if source else
                          {"source_path": str(path), "source_sha256": ref["sha256"], "access": "read"})
    return block


def vision_cut_source(ctx: Any, path: pathlib.Path, digest: str) -> dict:
    """The source of a WAV, MP4 or PDF cut that separate Vision was asked about. Vision has its own owner-approved
    recipient; the cut still owes its root's byte identity and, of an owner attachment, a record of its Send that lets
    it go (``owner_original``)."""
    source = media_cut_source(ctx, path, digest)
    if source and (owner := owner_original(ctx, pathlib.Path(source["source_path"]), cut=True)):
        if source["source_sha256"] != owner.get("sha256"):
            raise ValueError("The derived file's source does not match the granted attachment bytes.")
    return source


def _current_recipient(ctx: Any) -> dict | None:
    from ouroboros.llm_helper_window import recipient_scope
    from ouroboros.llm_routing import resolve_target
    from ouroboros.tools.vision_media_recipient import media_route_key

    call = getattr(ctx, "_current_llm_call_meta", None) or {}
    model = str(getattr(ctx, "active_model", "") or "")
    if not model or call.get("model") != model:
        return None
    if isinstance(pin := call.get("media_recipient"), dict) and pin.get("model") == model and pin.get("key"):
        return pin  # a transport can supply a more precise, already-answered recipient (e.g. CX profile)
    capture = getattr(ctx, "_usable_main_capture", None)
    context = getattr(capture, "physical_context", None)
    if not (capture and getattr(capture, "state", None) == "settled" and
            call.get("physical_attempt_id") == getattr(capture, "attempt_id", None) and
            context is not None and getattr(context, "recipient", "")):
        return None
    try:
        target = resolve_target(model)
        if target.get("provider") == "claudexor" or context.recipient != recipient_scope(target):
            return None  # only its reply naming who answered publishes a Claudexor recipient (``accepted_recipient``)
        key = media_route_key(model, target)
    except (OSError, ValueError, RuntimeError, KeyError):
        return None
    return {"model": model, "key": key} if key else None


def _own_lane(ctx: Any) -> dict | None:
    """The acting model's lane when it is one of our own, whose wire has no part for a video, audio or PDF."""
    from ouroboros.vision_image_limits import own_lane_without_media

    model = str(getattr(ctx, "active_model", "") or "")
    lane = own_lane_without_media(model, getattr(ctx, "active_use_local", None)) if model else ""
    return {"model": model, "lane": lane} if lane else None


@completed_local_read
def _view_media(ctx: Any, paths: list[str]) -> str:
    """Load no bytes into history; an original is stamped with the last answering recipient, a picture with none."""
    messages = getattr(ctx, "messages", None)
    refs, notes, seen, taken = [], [], set(), {}
    if not isinstance(paths, list) or not 0 < len(paths) <= _MAX_FILES or any(
        not isinstance(path, str) or not path.strip() or "://" in path or "\x00" in path for path in paths
    ):
        notes.append(f"Provide between 1 and {_MAX_FILES} local file paths, without URLs.")
    elif not isinstance(messages, list):
        notes.append("No active conversation to carry the media.")
    else:
        pin = _own_lane(ctx) or _current_recipient(ctx)
        for path in paths:
            try:
                file = _local_path(ctx, path)
                if file in seen:  # by its path, never by its bytes: an equal file elsewhere is a read of its own
                    notes.append(f"{path}: the same file as above.")
                    continue
                seen.add(file)
                block = _read_reference(ctx, file, pin, taken)
            except (OSError, ValueError, RuntimeError) as exc:
                notes.append(f"{path}: {exc}")
                continue
            if len(json.dumps({TOOL_MEDIA_REFS_KEY: [*refs, block]}, ensure_ascii=True,
                              separators=(",", ":"))) > _MAX_META_BYTES - 64:  # local read completion stamp
                notes.append(f"{path}: file reference did not fit the tool result. Ask for it in a separate call.")
                continue
            refs.append(block)
            ref = block[MEDIA_REF_KEY]
            taken[ref["mime"]] = taken.get(ref["mime"], 0) + ref["size"]
    if refs:
        notes.insert(0, f"Prepared {len(refs)} local media reference(s). Use only the parts your next input actually "
                        "carries. Where a part is missing, use a local extract or ask the chosen Vision model.")
    return _publish_tool_result(ctx, ToolResult(status="ok" if refs else "error", code="OK" if refs else "VLM_ERROR",
        text="\n".join(notes), meta={TOOL_MEDIA_REFS_KEY: refs} if refs else {}))


def expand_tool_media(messages: list) -> list:
    """Only the send copy expands a tool row; its canonical text keeps its digest."""
    if not any(isinstance(row, dict) and TOOL_MEDIA_REFS_KEY in row for row in messages):
        return messages
    out = []
    for row in messages:
        if not isinstance(row, dict) or TOOL_MEDIA_REFS_KEY not in row:
            out.append(row)
            continue
        clean = {k: v for k, v in row.items() if k != TOOL_MEDIA_REFS_KEY}
        if row.get("role") == "tool" and (refs := row.get(TOOL_MEDIA_REFS_KEY)) and isinstance(content := row.get("content"), str):
            clean["content"] = [{"type": "text", "text": content}, *refs]
        out.append(clean)
    return out


def view_media_entry() -> ToolEntry:
    return ToolEntry(name="view_media", handler=_view_media, timeout_sec=30, safety_policy="skip", schema={
        "name": "view_media",
        "description": "Read local media by exact path into your next input if the route accepts it. For staged images "
                       "use view_image; for separate Vision use vlm_query; for local cuts use extract_pdf_text or "
                       "extract_video_frames. Omissions are named.",
        "parameters": {"type": "object", "properties": {"paths": {"type": "array", "minItems": 1,
            "maxItems": _MAX_FILES, "items": {"type": "string"}, "description": "Local paths in the desired order."}},
            "required": ["paths"], "additionalProperties": False},
    })
