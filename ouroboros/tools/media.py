"""Media tools: extract_pdf_text / ocr_pdf (PDF text layer, pages as files) + extract_video_frames + youtube_transcript.

All are lightweight and DEPENDENCY-OPTIONAL: each returns a typed `⚠️ *_UNAVAILABLE`
string instead of raising when its optional dependency or data is absent, so a missing
dep degrades gracefully rather than burning rounds. The PDF readers (one handler;
`ocr_pdf` is the historical name and does not OCR) reuse the view_image local-file trust
boundary and can write chosen pages as pictures or a smaller PDF; `youtube_transcript` is
web-gated like web_search (`registry._WEB_TOOLS`). `extract_video_frames` cuts frames, sound and
clips out of a recording (``video_window``) with the `ffmpeg` it finds, else returns typed
`EXTRACT_VIDEO_FRAMES_UNAVAILABLE`. Files any of them cuts go to a new directory per call. `read_archive`
lists a ZIP or reads one member's text through read_file's own admission (``archive_reader``: nothing
is extracted).
"""
from __future__ import annotations

import hashlib
import html as _html
import io
import json as _json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from typing import BinaryIO, Dict, List

from ouroboros.attachment_access_rows import bounded
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read

_OCR_PDF_MAX_BYTES = 25 * 1024 * 1024  # the text layer's limit, which browser downloads also state
_PDF_FILES_MAX_BYTES = 100 * 1024 * 1024  # pages as files: the app's own upload limit, so a long scan passes
_OCR_PDF_MAX_PAGES = 50
_OCR_PDF_MAX_CHARS = 200_000
_PDF_PICTURES = 10  # pages one call pictures unless max_pages says otherwise
_PDF_PICTURE_SIDE = 2000
_PDF_FILES_TIMEOUT_SEC = 100
_YT_HTTP_TIMEOUT_SEC = 30
_YT_MAX_CHARS = 200_000
_YT_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; OuroborosMedia/1.0)"}
_VIDEO_MAX_BYTES = 512 * 1024 * 1024
_VIDEO_MAX_FRAMES = 16
_VIDEO_FRAME_TIMEOUT_SEC = 120


def _relative_candidates(ctx: ToolContext, text: str, raw: pathlib.Path) -> tuple[List[pathlib.Path], str]:
    """Where a relative media path may live, in order, or a refusal when nothing can be named.

    It means the active workspace (read_file's default root), as for view_image; a file
    missing there never falls through to uploads, the serving checkout, the home or a
    parent's roots. The one compatibility address is the staged-attachment manifest's
    ``attachments/<name>``: after the workspace, it also names that file in this task's
    own artifact_store (``read_file(root='artifact_store', path='attachments/<name>')``).
    """
    from ouroboros.artifacts import _ATTACHMENTS_SUBDIR

    candidates: List[pathlib.Path] = []
    no_workspace = ""
    try:
        from ouroboros.tools.registry import active_repo_dir_for

        candidates.append(pathlib.Path(active_repo_dir_for(ctx)).expanduser() / raw)
    except Exception as exc:  # noqa: BLE001 — the caller sees why no workspace could be named
        no_workspace = str(exc) or type(exc).__name__
    if len(raw.parts) == 2 and raw.parts[0] == _ATTACHMENTS_SUBDIR and raw.parts[1] != "..":
        try:
            from ouroboros.tool_access import resource_root_path

            candidates.append(pathlib.Path(resource_root_path(ctx, "artifact_store")) / raw)
        except Exception:  # noqa: BLE001 — no artifact store, no compatibility address
            pass
    if not candidates:
        return [], (
            f"⚠️ TOOL_ARG_ERROR: relative path {text!r} has no active workspace to resolve against: "
            f"{no_workspace}. Name the file by its absolute path."
        )
    return [c.resolve(strict=False) for c in candidates], ""


def _resolve_local_file(ctx: ToolContext, path: str, *, max_bytes: int) -> tuple[pathlib.Path | None, str]:
    """Resolve a local file path through the SAME trust boundary as view_image/read_file:
    it must sit under an allowed file root, or where read_file reaches outside the home (``reads_outside_roots``),
    and pass the protected-artifact read guard.
    An absolute or ``~`` path is the file it names; a relative one follows
    ``_relative_candidates``. Returns (path, "") on success or (None, error_message)."""
    from ouroboros.tools.vision import _allowed_file_roots, _read_file_parity_block
    from ouroboros.tool_access import path_is_relative_to
    from ouroboros.tools.core_file_tools import reads_outside_roots

    text = str(path or "").strip()
    if not text:
        return None, "⚠️ TOOL_ARG_ERROR: `path` is required."
    raw = pathlib.Path(text).expanduser()
    if raw.is_absolute():
        candidates = [raw.resolve(strict=False)]
    else:
        candidates, refusal = _relative_candidates(ctx, text, raw)
        if refusal:
            return None, refusal
    roots = _allowed_file_roots(ctx)
    confined = [c for c in candidates if any(c == r or path_is_relative_to(c, r) for r in roots)]
    confined = confined or [c for c in candidates if reads_outside_roots(ctx, c)]  # resolved, as view_image asks it
    if not confined:
        return None, (
            f"⚠️ PATH_BLOCKED: {text} is outside the allowed file roots "
            "(uploads / active workspace / artifact store / task drive)."
        )
    fp = next((c for c in confined if c.is_file()), confined[0])
    # SC-6: the SAME per-path rules read_file applies on the matrix-derived roots
    # (user_files confinement and the
    # project-store guard) — shared with view_image/vlm_query so root admission
    # never out-reaches read_file here either.
    parity_block = _read_file_parity_block(ctx, fp)
    if parity_block:
        return None, parity_block
    try:
        from ouroboros.protected_artifacts import block_reason_for_path

        reason = block_reason_for_path(ctx, fp, "read_bytes")
        if reason:
            return None, f"⚠️ PATH_BLOCKED: {reason}"
    except Exception:  # noqa: BLE001 — guard is best-effort; the root check above is the floor
        pass
    if not fp.exists() or not fp.is_file():
        where = "" if raw.is_absolute() else f" (resolved: {' or '.join(str(c) for c in confined)})"
        return None, f"⚠️ FILE_NOT_FOUND: {text}{where}"
    if fp.stat().st_size > max_bytes:
        return None, f"⚠️ FILE_TOO_LARGE: {fp.stat().st_size} bytes (max {max_bytes})."
    return fp, ""


def _output_folder(ctx: ToolContext, kind: str, stem: str) -> tuple[pathlib.Path | None, str | None]:
    """A new directory for one call's derived files, so repeating a call never overwrites what an earlier one
    returned, and its address inside the task's artifact store. A native review episode cuts into its own scratch,
    removed when it ends (``review_native_episode``): the reviewed task's store holds that task's deliverables. Every
    other caller keeps its files as its task's derived output. (None, why) when nothing may be written: the episode's
    scratch is gone, never re-created for a call that outlived it, or ``kind`` is a link leading out of the store."""
    from ouroboros.tool_access import path_is_relative_to, resource_root_path

    scratch = (getattr(ctx, "task_metadata", None) or {}).get("native_episode_scratch")
    store = pathlib.Path(scratch) if scratch else resource_root_path(ctx, "artifact_store")
    root, prefix = (store / kind).resolve(strict=False), re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:60] or kind
    if not path_is_relative_to(root, store):
        return None, f"{kind} is a link leading out of {'the review scratch' if scratch else 'the artifact store'}"
    try:
        root.mkdir(parents=not scratch, exist_ok=True)
        folder = pathlib.Path(tempfile.mkdtemp(prefix=f"{prefix}_", dir=root))
    except FileNotFoundError:
        if not scratch:
            raise
        return None, "the review episode this call belongs to has ended and its scratch is gone"
    return folder, None if scratch else f"{kind}/{folder.name}"


def _published(ctx: ToolContext, key: str, facts: dict, text: str) -> str:
    """The reply with its facts beside it as ``meta[key]``, which the app reads. A result's metadata is bounded: rows
    that do not fit leave it from the end of the longest list, counted in ``<list>_omitted``. Page numbers still too
    long then keep their first ones: the facts' own lists before the read's receipt, which names every page while it
    fits and else counts ``more``. The text keeps all, and the work's own row of this call keeps what was cut: every
    file's place beside the files (``view_media.record_cut``), the whole receipt (``ToolResult.whole_receipt``)."""
    shown = dict(facts)
    if origin := facts.get("input_origin"):
        shown["input_origin"] = {**origin, "coverage": dict(origin["coverage"])}
    meta, whole = {key: shown}, None
    if key == "pdf_view" and facts.get("output") == "text" and facts.get("delivered"):
        from ouroboros.tools.view_media import pdf_cut_coverage

        # A text result is evidence only if the answering request later carries the complete exchange. Writing a
        # smaller PDF or images does not itself deliver those bytes (view_media supplies their receipt after send).
        origin = facts.get("input_origin") or facts
        whole = {
            "source_path": origin["source_path"], "source_sha256": origin["source_sha256"],
            "access": "read", "by": "main", "coverage": pdf_cut_coverage(
                facts.get("input_origin") or {}, facts["delivered"], facts["pages_total"]),
        }
        meta["attachment_delivered"] = {**whole, "coverage": dict(whole["coverage"])}
    while len(_json.dumps(meta)) > 7000:
        longest = max((name for name, rows in shown.items() if isinstance(rows, list) and rows), default="",
                      key=lambda name: len(_json.dumps(shown[name])))
        if not longest:
            break
        shown[longest] = shown[longest][:-1]
        shown[f"{longest}_omitted"] = shown.get(f"{longest}_omitted", 0) + 1
    for holder, name, left in (
            ((shown.get("input_origin") or {}).get("coverage") or {}, "pages", "more"),
            (shown, "delivered", "delivered_omitted"), (shown, "without_text", "without_text_omitted"),
            ((meta.get("attachment_delivered") or {}).get("coverage") or {}, "pages", "more")):
        if len(_json.dumps(meta)) > 7000 and holder.get(name):
            cut = bounded({"pages": holder[name]})
            holder[name] = cut["pages"]
            if "more" in cut:
                holder[left] = cut["more"]
    if len(_json.dumps(meta)) > 7000:
        meta = {}
    return _publish_tool_result(ctx, ToolResult(
        status="ok", code="OK", text=text, meta=meta,
        whole_receipt=whole if whole != meta.get("attachment_delivered") else None))


def _read_once(fp: pathlib.Path, sink: BinaryIO, max_bytes: int) -> str:
    """Pour an admitted file into ``sink`` in one read and return the sha256 of what went there, so everything cut
    afterwards is of the bytes the digest names. A managed work folder's file is read as its domain reads it."""
    from ouroboros import work_domain

    if work_domain.is_work(fp):
        seen = work_domain.measure(fp, sink)
        if seen["size"] > max_bytes:
            raise ValueError("it grew past the limit while it was read")
        return seen["sha256"]
    digest, size = hashlib.sha256(), 0
    with fp.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                raise ValueError("it grew past the limit while it was read")
            digest.update(chunk)
            sink.write(chunk)
    return digest.hexdigest()


def _verified_input_origin(ctx: ToolContext, path: pathlib.Path, digest: str) -> dict:
    from ouroboros.tools.view_media import media_cut_source

    return media_cut_source(ctx, path, digest)


def _written_sha256(path: pathlib.Path) -> str:
    """The sha256 of a file this call has written and closed, so a later read can be matched to these bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as written:
        while chunk := written.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _page_spans(numbers: List[int]) -> str:
    """``[1, 2, 3, 7]`` -> ``"1-3,7"``: the same spelling ``pages`` accepts."""
    spans: List[List[int]] = []
    for number in numbers:
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def _select_pages(spec: str, total: int) -> tuple[List[int], str, str]:
    """1-based inclusive ``pages`` ('3', '2-5', '7-', '1,4-6') -> (in-range pages, spans past the end, error)."""
    if not str(spec or "").strip():
        return list(range(1, total + 1)), "", ""
    wanted: set[int] = set()
    beyond: List[str] = []
    for part in filter(None, re.split(r"[,\s]+", re.sub(r"\s*-\s*", "-", str(spec).strip()))):
        match = re.fullmatch(r"(\d+)?(-)?(\d+)?", part)
        if not match or not (match.group(1) or match.group(3)):
            return [], "", f"pages must look like '3', '2-5', '7-' or '1,4-6' (1-based); got {spec!r}."
        first = int(match.group(1) or 1)
        last = int(match.group(3)) if match.group(3) else (max(total, first) if match.group(2) else first)
        if first < 1 or last < first:
            return [], "", f"page range {part!r} is empty or below page 1."
        wanted.update(range(first, min(last, total) + 1))  # bounded by the document, never by the spec
        if last > total:
            low = max(first, total + 1)
            beyond.append(str(low) if low == last else f"{low}-{last}")
    return sorted(wanted), ",".join(beyond), ""


def _counted(numbers: List[int]) -> str:
    return f"{len(numbers)} page(s) {_page_spans(numbers)}"


# What draws a page or a note on it. The rest of a page's entries lead to other pages (links, article threads, form
# fields' other widgets), and pypdf clones whatever an entry leads to.
_PAGE_DRAWN = {"/Type", "/Contents", "/MediaBox", "/CropBox", "/BleedBox", "/TrimBox", "/ArtBox", "/Rotate", "/UserUnit",
               "/Group"}
_NOTE_DRAWN = {"/Type", "/Subtype", "/Rect", "/AP", "/AS", "/F", "/OC", "/Contents", "/C", "/IC", "/CA", "/Border", "/BS",
               "/BE", "/QuadPoints", "/InkList", "/L", "/LE", "/Vertices", "/DA", "/DS", "/RC", "/Q", "/RD"}


def _cut_pdf(reader, numbers: List[int]):
    """The chosen pages as a ``PdfWriter`` without the links, bookmarks, threads and form fields that lead to other
    pages. Generators often give every page one common resource dictionary, so each page and form keeps the resources
    whose names its content mentions (in a comment or string too); a note's appearance keeps its own, and the layer
    list stays whole. A trim, not a redaction. Content that cannot be read raises."""
    from pypdf import PdfWriter
    from pypdf.generic import ArrayObject, DictionaryObject, NameObject, StreamObject

    writer, forms = PdfWriter(), {}

    def without(part, kept=frozenset(), *dropped) -> list:  # pypdf's spelling of "not at this level"
        return [item for key in part if (key not in kept if kept else key in dropped) for item in (1, key)]

    def named(resources, content: bytes):
        tokens = set(re.findall(rb"/[^\x00\t\n\f\r ()<>\[\]{}/%]+", content))
        names = {NameObject.read_from_stream(io.BytesIO(token + b" "), None) for token in tokens}
        own = DictionaryObject()
        for kind, table in resources.get_object().items():
            if isinstance(table := table.get_object(), DictionaryObject):
                own[NameObject(kind)] = DictionaryObject(
                    {NameObject(name): carried(value, resources) for name, value in table.items()
                     if name in names or name.startswith("/Default")})  # default colour spaces apply unnamed
        return own

    def carried(value, outer):
        part = value.get_object()
        if not (isinstance(part, StreamObject) and part.get("/Subtype") == "/Form"):
            return value.clone(writer)
        if id(part) not in forms:
            forms[id(part)] = form = part.clone(writer, False, without(part, frozenset(), "/Resources", "/PieceInfo"))
            form[NameObject("/Resources")] = named(part.get("/Resources", outer), part.get_data())
        return forms[id(part)].indirect_reference

    for number in numbers:
        page, content = reader.pages[number - 1], None
        if (content := page.get_contents()) is not None:
            content = content.get_data()
        resources = named(page.get("/Resources", DictionaryObject()), content or b"")
        notes = ArrayObject()
        for note in page.get("/Annots") or ():
            note = note.get_object()
            if isinstance(note, DictionaryObject) and note.get("/Subtype") not in ("/Link", "/Popup"):
                notes.append(note.clone(writer, True, without(note, _NOTE_DRAWN)).indirect_reference)
        cut = writer.add_page(page, without(page, _PAGE_DRAWN))
        cut[NameObject("/Resources")] = resources
        if notes:
            cut[NameObject("/Annots")] = notes
    if layers := reader.root_object.get("/OCProperties"):  # which layers are switched off
        writer.root_object[NameObject("/OCProperties")] = layers.clone(writer)
    return writer


def _page_picture(source: pathlib.Path, reader, number: int, out: pathlib.Path, deadline: float) -> str:
    """Write one page as a JPEG with what this computer already has: poppler's pdftoppm, macOS's own sips, else the
    largest picture the page itself draws, which is a scan's whole content. Returns what the file leaves out."""
    from ouroboros.tools.shell import _tracked_subprocess_run

    def made(command: List[str]) -> bool:
        done = _tracked_subprocess_run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       timeout=max(1, deadline - time.monotonic()))
        return done.returncode == 0 and out.exists() and out.stat().st_size > 0

    if (poppler := shutil.which("pdftoppm")) and made(
            [poppler, "-f", str(number), "-l", str(number), "-singlefile", "-scale-to", str(_PDF_PICTURE_SIDE), "-jpeg",
             "-jpegopt", "quality=90", str(source), str(out.with_suffix(""))]):
        return ""
    if sys.platform == "darwin":
        cut = _cut_pdf(reader, [number])
        page = cut.pages[0]
        page.scale_by(_PDF_PICTURE_SIDE / max(float(page.cropbox.width), float(page.cropbox.height), 1))
        single = source.with_name(f"page_{number}.pdf")
        cut.write(str(single))
        if made(["/usr/bin/sips", "-s", "format", "jpeg", "-s", "formatOptions", "90", str(single), "--out", str(out)]):
            return ""
    out.unlink(missing_ok=True)
    # A resource dictionary shared by the pages lists all their pictures; pypdf marks those this page's content draws
    # (by name, or inline). One drawn through a form is not counted.
    page = reader.pages[number - 1]
    drawn = [page.images[key] for key in page.images.keys() if isinstance(key, str)]
    pictures = [item.image for item in drawn if item.is_displayed and item.image is not None]
    if not pictures:
        raise ValueError("nothing here can picture a PDF page (poppler's pdftoppm, or sips on a Mac), and the page "
                         "itself draws no picture")
    picture = max(pictures, key=lambda image: image.width * image.height).convert("RGB")
    picture.thumbnail((_PDF_PICTURE_SIDE, _PDF_PICTURE_SIDE))
    picture.save(out, "JPEG", quality=90)
    return "the largest picture it draws, not the whole page: what is laid over or beside it is missing"


def _pdf_files(ctx: ToolContext, fp: pathlib.Path, data: io.BytesIO, reader, wanted: List[int],
               facts: dict) -> tuple[str, int, bool]:
    """The wanted pages as files of one new directory: a JPEG each, or one smaller PDF. Returns the reply's lead, how many
    pages were reached (none when nothing may be written) and whether any gave a file; those that gave none are named in
    ``facts["gaps"]``. A review episode's scratch has no address, so ``facts["folder"]`` stays None there."""
    from ouroboros.tools.view_media import record_cut

    out_dir, address = _output_folder(ctx, "pdf_pages", fp.stem)
    if out_dir is None:
        return f"⚠️ OCR_PDF_UNAVAILABLE: {address}; no pages were written.", 0, False
    facts["folder"] = address
    spans, reached, told = _page_spans(wanted), len(wanted), {}  # told: what to say -> the pages it is about
    if facts["output"] == "pdf":
        name = f"pages_{spans.replace(',', '_') if len(spans) <= 60 else 'selected'}.pdf"
        try:
            _cut_pdf(reader, wanted).write(str(out_dir / name))
            facts["files"].append({"file": name, "pages": spans, "sha256": _written_sha256(out_dir / name)})
        except Exception as exc:  # noqa: BLE001 — pypdf raises many classes on malformed objects
            (out_dir / name).unlink(missing_ok=True)
            told[f"could not be separated from the document ({type(exc).__name__}); try output=\"images\""] = wanted
    else:
        deadline = time.monotonic() + _PDF_FILES_TIMEOUT_SEC
        with tempfile.TemporaryDirectory(prefix="ouro-pdf-") as scratch:
            source = pathlib.Path(scratch) / "source.pdf"
            source.write_bytes(data.getbuffer())  # the bytes the digest is of, whatever the original becomes
            for reached, number in enumerate(wanted, 1):
                out = out_dir / f"page_{number:04d}.jpg"
                try:
                    note = _page_picture(source, reader, number, out, deadline)
                    facts["files"].append({"file": out.name, "pages": str(number), "sha256": _written_sha256(out)})
                except Exception as exc:  # noqa: BLE001 — one bad page must not sink the others
                    out.unlink(missing_ok=True)
                    note = f"no picture: {str(exc)[:200] if isinstance(exc, ValueError) else type(exc).__name__}"
                if note:
                    told.setdefault(note, []).append(number)
                if time.monotonic() > deadline:
                    break
    facts["gaps"] += [f"{_counted(numbers)}: {note}" for note, numbers in told.items()]
    if not facts["files"]:
        out_dir.rmdir()
        return "⚠️ OCR_PDF_UNAVAILABLE: no page could be written.", reached, False
    if facts["output"] == "pdf":
        facts["delivered"], what = spans, "one smaller PDF: what those pages draw, without links, bookmarks or form logic"
    else:
        facts["delivered"], what = _page_spans([int(row["pages"]) for row in facts["files"]]), "JPEG pictures"
    record_cut(ctx, out_dir, facts)
    paths = "\n".join(str(out_dir / row["file"]) for row in facts["files"])
    return (f"Page(s) {facts['delivered']} of {facts['pages_total']} of {fp.name} as {what}, in {out_dir} (a new "
            f"directory for this call; earlier ones are kept):\n{paths}"), reached, True


def _ocr_pdf(ctx: ToolContext, path: str = "", max_pages: int = 0, pages: str = "", start_char: int = 0,
             output: str = "text") -> str:
    """Extract the embedded TEXT layer of selected PDF pages (shared by ocr_pdf and
    extract_pdf_text), or write them as files with ``output`` "images" or "pdf" (``_pdf_files``). This is not OCR: a
    page without a text layer is a named gap whose content was not read, and a selection with no text at all is the
    typed OCR_PDF_SCANNED_UNAVAILABLE notice; both name output="images", which shows such a page. Every page the
    result does not deliver is named; a partly delivered page can resume with ``pages`` and ``start_char``. Reuses the
    view_image local-file trust boundary."""
    if output not in ("text", "images", "pdf"):
        return f"⚠️ TOOL_ARG_ERROR: output must be 'text', 'images' or 'pdf'; got {output!r}."
    largest = _OCR_PDF_MAX_BYTES if output == "text" else _PDF_FILES_MAX_BYTES
    fp, err = _resolve_local_file(ctx, path, max_bytes=largest)
    if err:
        return err
    try:
        from pypdf import PdfReader
    except Exception:  # noqa: BLE001
        return "⚠️ OCR_PDF_UNAVAILABLE: the 'pypdf' dependency is not installed in this build."
    try:
        data = io.BytesIO()
        sha256 = _read_once(fp, data, largest)
        origin = _verified_input_origin(ctx, fp, sha256)
    except (OSError, ValueError) as exc:
        return f"⚠️ OCR_PDF_UNAVAILABLE: could not verify the input: {exc}."
    try:
        reader = PdfReader(data)
        all_pages = list(reader.pages)
    except Exception as exc:  # noqa: BLE001
        return f"⚠️ OCR_PDF_UNAVAILABLE: could not parse PDF ({type(exc).__name__})."
    total = len(all_pages)
    if not total:
        return "⚠️ OCR_PDF_UNAVAILABLE: the PDF has no pages."
    selected, past_end, problem = _select_pages(pages, total)
    if type(start_char) is not int or start_char < 0 or (start_char and (len(selected) != 1 or output != "text")):
        return ("⚠️ TOOL_ARG_ERROR: start_char must be nonnegative and a nonzero offset requires exactly one selected page "
                "read as text.")
    if problem or not selected:
        return f"⚠️ TOOL_ARG_ERROR: {problem or f'pages {past_end} are past the last page ({total}).'}"
    if origin:
        from ouroboros.tools.view_media import pdf_cut_coverage

        try:
            pdf_cut_coverage(origin, "1", total)
        except ValueError as exc:
            return f"⚠️ OCR_PDF_UNAVAILABLE: {exc}"
    cap = _PDF_PICTURES if output == "images" else _OCR_PDF_MAX_PAGES
    try:
        cap = int(max_pages) if int(max_pages or 0) > 0 else cap
    except (TypeError, ValueError):
        pass
    facts = {"source": fp.name, "source_path": str(fp), "source_sha256": sha256, "pages_total": total,
             "output": output, "delivered": "", "without_text": "", "folder": None, "files": [], "gaps": []}
    if origin:
        facts["input_origin"] = origin
    if output == "text":
        lead, attempted, read = _pdf_text(all_pages, selected[:cap], start_char, facts)
        limit = f"the {_OCR_PDF_MAX_CHARS}-char cap"
    else:
        lead, attempted, read = _pdf_files(ctx, fp, data, reader, selected[:cap], facts)
        limit = f"the {_PDF_FILES_TIMEOUT_SEC} s limit"
    if not attempted:
        return lead  # nothing may be written, or the offset is past its page: there is no gap to tell
    gaps = facts["gaps"]
    if unread := selected[attempted:]:
        why = " and ".join(([f"max_pages={cap}"] if len(selected) > cap else [])
                           + ([limit] if attempted < min(cap, len(selected)) else []))
        gaps.append(f"{_counted(unread)}: requested but not read ({why}); continue with pages=\"{_page_spans(unread)}\"")
    if outside := sorted(set(range(1, total + 1)) - set(selected)):
        gaps.append(f"{_counted(outside)}: not requested")
    if past_end:
        gaps.append(f"page(s) {past_end}: requested past the last page ({total})")
    reply = lead + (("\n\nGaps:\n" + "\n".join(f"- {gap}" for gap in gaps)) if gaps else "")
    return _published(ctx, "pdf_view", facts, reply) if read else reply


def _pdf_text(all_pages: list, wanted: List[int], start_char: int, facts: dict) -> tuple[str, int, bool]:
    """The wanted pages' text layer, how many pages were attempted and whether any was read; the rest goes to ``facts``."""
    sections: List[str] = []
    delivered: List[int] = []
    empty: List[int] = []
    failed: Dict[str, List[int]] = {}  # exception class -> pages: every failing page stays named
    budget, cut_in, next_char, total = _OCR_PDF_MAX_CHARS, 0, 0, facts["pages_total"]
    attempted = 0
    for number in wanted:
        if budget <= 0:
            break
        attempted += 1
        try:  # one bad page must not sink the whole extraction
            text = all_pages[number - 1].extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            failed.setdefault(type(exc).__name__, []).append(number)
            continue
        if not text.strip():
            empty.append(number)
            continue
        if start_char > len(text):
            return (f"⚠️ TOOL_ARG_ERROR: start_char={start_char} is past page {number}'s {len(text)} extracted "
                    "characters."), 0, False
        total_chars = len(text)
        text = text[start_char:]
        if len(text) > budget:
            text, cut_in, next_char = text[:budget], number, start_char + budget
        budget -= len(text)
        if text:
            delivered.append(number)
        range_note = f"Characters [{start_char}:{start_char + len(text)}) of {total_chars} extracted characters."
        if start_char:
            range_note += f" Prefix [0:{start_char}) omitted from this view."
        if not text:
            range_note += " Empty end-of-page slice; no new characters delivered."
        sections.append(f"{range_note}\n--- page {number} ---\n{text}")
    facts["delivered"], facts["without_text"] = _page_spans(delivered), _page_spans(empty)
    gaps: List[str] = facts["gaps"]
    if cut_in:
        gaps.append(f"page {cut_in}: text cut at the {_OCR_PDF_MAX_CHARS}-char cap; the rest of this page is not delivered; "
                    f"continue with pages=\"{cut_in}\", start_char={next_char}")
    if empty and delivered:
        gaps.append(f"{_counted(empty)}: no text layer (scanned/image-only?); this tool reads only that layer (no OCR), "
                    "so their content was not read")
    if empty:
        gaps.append(f"to see what such a page shows: output=\"images\", pages=\"{_page_spans(empty)}\"")
    gaps += [f"{_counted(numbers)}: extraction failed ({kind})" for kind, numbers in failed.items()]
    if delivered:
        return (f"PDF text layer of {facts['source']} (embedded text, not OCR): page(s) {_page_spans(delivered)} of "
                f"{total} delivered.\n\n" + "\n\n".join(sections)), attempted, True
    if sections:  # an offset at EOF is useful information, but no page has delivered any text
        return (f"PDF text layer of {facts['source']}: no text delivered in this range.\n\n" + "\n\n".join(sections)), attempted, True
    if empty:
        return (f"⚠️ OCR_PDF_SCANNED_UNAVAILABLE: no extractable text layer on {_counted(empty)} of {total} "
                "(likely scanned/image-only). This tool reads the embedded text layer only; it does not OCR, "
                "so their content was not read."), attempted, False
    return (f"⚠️ OCR_PDF_UNAVAILABLE: text extraction failed on each of the {_counted(wanted[:attempted])} "
            f"attempted (of {total}); no text was delivered."), attempted, False


def _youtube_video_id(url: str) -> str:
    """Best-effort extraction of an 11-char YouTube video id from a URL or a bare id."""
    text = str(url or "").strip()
    if not text:
        return ""
    if re.fullmatch(r"[0-9A-Za-z_-]{11}", text):
        return text
    for pat in (r"[?&]v=([0-9A-Za-z_-]{11})", r"youtu\.be/([0-9A-Za-z_-]{11})", r"/(?:embed|shorts|v)/([0-9A-Za-z_-]{11})"):
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return ""


def _extract_json_array(text: str, key: str) -> str | None:
    """Depth-balanced extraction of the JSON array assigned to `"key":[ ... ]` (handles
    nested arrays like a caption track's `name.runs`, which a non-greedy regex would split)."""
    idx = text.find(f'"{key}":[')
    if idx < 0:
        return None
    start = text.find("[", idx)
    depth = 0
    for j in range(start, len(text)):
        c = text[j]
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return text[start : j + 1]
    return None


def _youtube_transcript(ctx: ToolContext, url: str = "", lang: str = "en") -> str:
    """Fetch a YouTube video's caption transcript (timed-text) over plain HTTP. Web-gated
    like web_search (registry._WEB_TOOLS). Returns `⚠️ YOUTUBE_TRANSCRIPT_UNAVAILABLE` when
    captions are absent or the (unofficial, no-SLA) endpoint shape changes — never raises."""
    vid = _youtube_video_id(url)
    if not vid:
        return "⚠️ TOOL_ARG_ERROR (youtube_transcript): provide a YouTube URL or 11-char video id."
    try:
        import requests
    except Exception:  # noqa: BLE001
        return "⚠️ YOUTUBE_TRANSCRIPT_UNAVAILABLE: the 'requests' dependency is not installed."
    try:
        watch = requests.get(f"https://www.youtube.com/watch?v={vid}", headers=_YT_HEADERS, timeout=_YT_HTTP_TIMEOUT_SEC)
        watch.raise_for_status()
        raw = _extract_json_array(watch.text, "captionTracks")
        if not raw:
            return "⚠️ YOUTUBE_TRANSCRIPT_UNAVAILABLE: no caption tracks for this video."
        tracks = _json.loads(raw)
        if not isinstance(tracks, list) or not tracks:
            return "⚠️ YOUTUBE_TRANSCRIPT_UNAVAILABLE: no caption tracks for this video."
        chosen = next((t for t in tracks if isinstance(t, dict) and str(t.get("languageCode") or "").startswith(str(lang or "en"))), tracks[0])
        base_url = str(chosen.get("baseUrl") or "")
        if not base_url:
            return "⚠️ YOUTUBE_TRANSCRIPT_UNAVAILABLE: caption track has no fetch URL."
        xml = requests.get(base_url, headers=_YT_HEADERS, timeout=_YT_HTTP_TIMEOUT_SEC).text
        parts = re.findall(r"<text[^>]*>(.*?)</text>", xml, flags=re.DOTALL)
        text = _html.unescape(re.sub(r"<[^>]+>", "", "\n".join(parts))).strip()
        if not text:
            return "⚠️ YOUTUBE_TRANSCRIPT_UNAVAILABLE: the caption track was empty."
        note = "" if len(text) <= _YT_MAX_CHARS else "\n[disclosed: transcript truncated]"
        return f"YouTube transcript ({vid}, lang={chosen.get('languageCode') or '?'}):\n\n{text[:_YT_MAX_CHARS]}{note}"
    except Exception as exc:  # noqa: BLE001 — unofficial endpoint; fail soft + typed
        return f"⚠️ YOUTUBE_TRANSCRIPT_UNAVAILABLE: fetch failed ({type(exc).__name__})."


def _resolve_ffmpeg() -> str | None:
    """ffmpeg resolver chain (v6.56.0): an ffmpeg binary BESIDE the current
    interpreter (venv/bundled bin — benchmark servers often start without
    `activate`, so a venv-installed ffmpeg never reaches PATH) → the
    imageio-ffmpeg wheel binary (the Terminal-Bench agent-prefix install) →
    plain PATH lookup. Returns None when no candidate exists."""
    interpreter, name = pathlib.Path(sys.executable), "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    # A venv's python is often a link: its own bin is where the link stands, the base interpreter's is where it leads.
    for folder in (interpreter.parent, interpreter.resolve(strict=False).parent):
        try:
            if (folder / name).exists() and os.access(folder / name, os.X_OK):
                return str(folder / name)
        except OSError:
            pass
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        exe = str(imageio_ffmpeg.get_ffmpeg_exe() or "")
        if exe:
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _extract_video_frames(ctx: ToolContext, path: str = "", timestamps: str = "", max_frames: int = 0,
                          start_seconds: float | None = None, end_seconds: float | None = None, audio: bool = False,
                          clip: bool = False) -> str:
    """Cut frames, an interval's sound or the interval as a clip out of a local recording (``video_window.cut``), for
    whichever model acts. Without ffmpeg the typed notice names the run_script workaround, and view_image after it,
    only to a caller that may call each (``arg_feedback.repair_call_available``)."""
    from ouroboros.tools import video_window
    from ouroboros.tools.arg_feedback import repair_call_available
    from ouroboros.tools.view_media import record_cut

    ffmpeg = _resolve_ffmpeg()
    if not ffmpeg:
        return (
            "⚠️ EXTRACT_VIDEO_FRAMES_UNAVAILABLE: no ffmpeg found (venv/bundled bin, imageio-ffmpeg, or PATH)."
            + (" Workaround: extract frames yourself with python+cv2 (`cv2.VideoCapture` + `cv2.imwrite`) via "
               "run_script" + (", then inspect the saved frames with view_image."
                               if repair_call_available(ctx, "view_image") else ".")
               if repair_call_available(ctx, "run_script") else "")
        )
    fp, err = _resolve_local_file(ctx, path, max_bytes=_VIDEO_MAX_BYTES)
    if err:
        return err
    moments = [part for part in re.split(r"[,\s]+", str(timestamps or "")) if part]
    try:
        count = int(max_frames or len(moments) or 5)
    except (TypeError, ValueError):
        count = 5
    try:
        start, end = video_window.parse_bounds(start_seconds, end_seconds)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR: {exc}"
    deadline = time.monotonic() + _VIDEO_FRAME_TIMEOUT_SEC
    handle, name = tempfile.mkstemp(prefix="ouro-video-", suffix=fp.suffix)  # every pass sees the bytes of one read
    copy = pathlib.Path(name)
    try:
        try:
            with os.fdopen(handle, "wb") as sink:
                sha256 = _read_once(fp, sink, _VIDEO_MAX_BYTES)
            origin = _verified_input_origin(ctx, fp, sha256)
            if origin and "zero_sec" not in origin:
                raise ValueError("the previous clip's start in the source recording could not be verified")
        except (OSError, ValueError) as exc:
            return f"⚠️ EXTRACT_VIDEO_FRAMES_UNAVAILABLE: the recording could not be read: {exc}"
        out_dir, folder = _output_folder(ctx, "video_frames", fp.stem)
        if out_dir is None:
            return f"⚠️ EXTRACT_VIDEO_FRAMES_UNAVAILABLE: {folder}; no frames were written."
        facts = video_window.cut(ffmpeg, copy, out_dir, video_window.Ask(
            moments, max(1, min(_VIDEO_MAX_FRAMES, count)), start, end, audio is True, clip is True), deadline)
    finally:
        copy.unlink(missing_ok=True)
    rows = [row for row in (*facts["frames"], facts["sound_file"], facts["clip_file"]) if row]
    if not rows:
        out_dir.rmdir()  # nothing was produced: leave no empty per-call directory behind
        reasons = "; ".join(gap.rstrip(".") for gap in facts["gaps"])
        return f"⚠️ EXTRACT_VIDEO_FRAMES_UNAVAILABLE: {reasons or 'no frame starts in the asked time'}"
    for row in rows:
        row["sha256"] = _written_sha256(out_dir / row["file"])
    facts = {"source": fp.name, "source_path": str(fp), "source_sha256": sha256, "folder": folder, **facts,
             **({"input_origin": origin} if origin else {})}
    record_cut(ctx, out_dir, facts)
    written = [out_dir / row["file"] for row in rows]
    return _published(
        ctx, "media_cut", facts,
        f"Extracted {'video frame(s)' if facts['frames'] else 'the parts below'} into {out_dir} (a new directory for this "
        "call; earlier extractions are kept):\n"
        + "\n".join(map(str, written)) + "\n\n" + video_window.describe(fp.name, facts))


def _pdf_text_schema(name: str, lead: str) -> dict:
    """ocr_pdf (historical name) and extract_pdf_text share one handler and contract."""
    return {
        "name": name,
        "description": (
            lead + " Reports gaps; resume with pages and start_char. Text layer, not OCR "
            "(OCR_PDF_SCANNED_UNAVAILABLE for scans). Save pages, even scans, as images or pdf."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Local PDF path: relative to the active workspace, or absolute where read_file reaches. A staged attachments/<name> also resolves in this task's artifact store."},
                "pages": {"type": "string", "description": "Optional 1-based pages, e.g. '3', '2-5', '7-' or '1,4-6'. Default: all pages up to max_pages."},
                "start_char": {"type": "integer", "minimum": 0, "default": 0, "description": "Resume at this character of one selected page's extracted text. A nonzero offset requires pages selecting exactly one page."},
                "max_pages": {"type": "integer", "description": f"Cap pages read from the selection (default {_OCR_PDF_MAX_PAGES}, as pictures {_PDF_PICTURES}; pages past it are named)."},
                "output": {"type": "string", "enum": ["text", "images", "pdf"], "default": "text", "description": "'text': the text layer, for files up to 25 MiB. 'images': each chosen page as a JPEG (scans, tables, figures, layout). 'pdf': the pages as one smaller PDF without links, bookmarks or forms; shared resources and layer names may remain (no redaction). Both take files up to 100 MiB and write into a new directory under artifact_store/pdf_pages; the reply gives the paths."},
            },
            "required": ["path"],
        },
    }


@completed_local_read
def _read_archive(ctx: ToolContext, path: str = "", root: str = "", entry: int = 0, member: str = "",
                  offset: int = 0, start_byte: int = 0, encoding: str = "utf-8", bucket: str = "",
                  skill_name: str = "") -> str:
    """List a ZIP archive, or read one member's text, after read_file's own admission of the file (its
    roots and skill_payload selectors, Presence ceiling, runtime-data and protected-path rules);
    ``archive_reader`` extracts nothing. A member read publishes its own ``archive_member_view`` identity,
    never read_file's ``read_view``."""
    from ouroboros.archive_reader import listing, member_text
    from ouroboros.tools.core_file_tools import read_admission
    from ouroboros.tools.tool_resolution import _root_containing_absolute_path

    text = str(path or "").strip()
    if not text:
        return "⚠️ TOOL_ARG_ERROR: `path` is required."
    if any(type(value) is not int or value < 0 for value in (entry, offset, start_byte)):
        return "⚠️ TOOL_ARG_ERROR: entry, offset and start_byte must be nonnegative integers."
    chosen = str(root or "").strip() or _root_containing_absolute_path(ctx, "read_file", text) or "active_workspace"
    normalized, binding, refusal = read_admission(ctx, chosen, text, bucket=str(bucket or ""),
                                                  skill_name=str(skill_name or ""))
    if refusal is not None:
        return _publish_tool_result(ctx, refusal) if isinstance(refusal, ToolResult) else refusal
    target, label = pathlib.Path(binding.target_path), f"{normalized}:{text}"
    from ouroboros import work_domain
    if not work_domain.is_work(target) and not target.is_file():
        return f"⚠️ FILE_NOT_FOUND: {label} (resolved: {target})"
    with _archive_read_path(target) as archive_path:
        if not entry and not member:
            return listing(archive_path, label, offset=offset)
        rendered, identity = member_text(archive_path, label, entry=entry, member=str(member or ""),
                                         start_byte=start_byte, encoding=str(encoding or "utf-8"))
    if identity is None:
        return rendered
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=rendered,
                                                meta={"archive_member_view": identity}))


@contextmanager
def _archive_read_path(target: pathlib.Path):
    """Give archive_reader a stable snapshot when the admitted file belongs to the work domain.

    The service must never open a work-domain pathname itself: a work-side symlink could otherwise redirect
    ``ZipFile`` to a service-only file. ``measure`` reads through the confined descriptor, or resolves a link in
    the work domain itself. Bounds, member reads and hashing then use one service-owned byte snapshot. This
    costs O(archive size) disk and I/O; the file is closed before ZipFile opens it (also on Windows).
    """
    from ouroboros import work_domain

    if not work_domain.is_work(target):
        yield target
        return
    with tempfile.TemporaryDirectory(prefix="ouroboros-archive-") as folder:
        snapshot = pathlib.Path(folder) / "archive.zip"
        with snapshot.open("wb") as sink:
            work_domain.measure(target, sink=sink)
        yield snapshot


_READ_ARCHIVE_SCHEMA = {
    "name": "read_archive",
    "description": (
        "List a ZIP archive's entries, or read one member's text, without extracting anything to disk: names "
        "inside (absolute, '..', symlinks) stay text. The listing pages 200 entries and names folders, "
        "archives inside (listed, not opened), encrypted members and compression it does not decode; a member "
        "read returns up to 200,000 decompressed bytes and the start_byte that continues it. ZIP only for now."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "The ZIP file, as read_file's path."},
            "root": {"type": "string", "description": (
                "As read_file's root (default active_workspace; an absolute path selects the root holding it). "
                "A staged attachment is root='artifact_store', path='attachments/<name>'.")},
            "entry": {"type": "integer", "minimum": 0, "description": "Read this member, by its number in the listing."},
            "member": {"type": "string", "description": "Or read the member with exactly this name as listed."},
            "offset": {"type": "integer", "minimum": 0, "description": "Listing: start after this many entries."},
            "start_byte": {"type": "integer", "minimum": 0,
                           "description": "Member read: resume at this byte of the member, as a cut read names."},
            "encoding": {"type": "string", "description": "Member read: its text encoding (default utf-8, e.g. cp1251)."},
            "bucket": {"type": "string", "description": "As read_file's: required only for root=skill_payload."},
            "skill_name": {"type": "string", "description": "As read_file's: required only for root=skill_payload."},
        },
        "required": ["path"],
    },
}


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry(name="ocr_pdf", schema=_pdf_text_schema("ocr_pdf", (
            "Extract the embedded text layer of a local PDF (historical alias of "
            "extract_pdf_text).")), handler=_ocr_pdf, timeout_sec=120, alias_for="extract_pdf_text"),
        # ocr_pdf's read-only skip lives in safety.TOOL_POLICY; one declaration per tool, never both.
        ToolEntry(name="extract_pdf_text", schema=_pdf_text_schema(
            "extract_pdf_text", "Extract the embedded text layer of a local PDF."),
            handler=_ocr_pdf, timeout_sec=120, safety_policy="skip"),
        ToolEntry(name="read_archive", schema=_READ_ARCHIVE_SCHEMA, handler=_read_archive, timeout_sec=120,
                  safety_policy="skip"),
        ToolEntry(
            name="youtube_transcript",
            schema={
                "name": "youtube_transcript",
                "description": (
                    "Fetch a YouTube video's caption track as text by URL or video id; captions contain no visual evidence. Returns the "
                    "transcript text, or a typed YOUTUBE_TRANSCRIPT_UNAVAILABLE notice when the video has "
                    "no captions. Requires web access."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "YouTube URL or 11-char video id."},
                        "lang": {"type": "string", "description": "Preferred caption language code prefix (default 'en'); falls back to the first available track."},
                    },
                    "required": ["url"],
                },
            },
            handler=_youtube_transcript,
            timeout_sec=90,
        ),
        ToolEntry(
            name="extract_video_frames",
            schema={
                "name": "extract_video_frames",
                "description": (
                    "Sample real frames at stated times (overview, interval or named moments), or cut sound or an MP4 "
                    "from a local recording with ffmpeg. Returns JPEG/WAV/MP4 paths and gaps under a fresh "
                    "artifact_store/video_frames folder (review: own scratch). Prefer these frames to player screenshots "
                    "or transcripts. EXTRACT_VIDEO_FRAMES_UNAVAILABLE when no cut is possible."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Local recording (video or sound): relative to the active workspace, or absolute where read_file reaches. A staged attachments/<name> also resolves in this task's artifact store."},
                        "timestamps": {"type": "string", "description": "Comma/space-separated seconds: the first frame at or after each. Without them, the first frame of each of max_frames equal parts of the interval or of the whole recording; a short event between them stays unseen, so look again at a narrower interval."},
                        "max_frames": {"type": "integer", "description": f"Frames to cut (default 5 or one per timestamp, hard cap {_VIDEO_MAX_FRAMES})."},
                        "start_seconds": {"type": "number", "description": "Interval start, in seconds from the recording's start (default: its start)."},
                        "end_seconds": {"type": "number", "description": "Interval end, not included (default: the recording's end)."},
                        "audio": {"type": "boolean", "description": "Also write the interval's sound as a WAV, up to 600 s a call. A recording without a picture gives its sound unasked."},
                        "clip": {"type": "boolean", "description": "Also write the interval as an MP4 with its sound, up to 120 s a call, for a model that takes video."},
                    },
                    "required": ["path"],
                },
            },
            handler=_extract_video_frames,
            timeout_sec=_VIDEO_FRAME_TIMEOUT_SEC + 10,
        ),
    ]
