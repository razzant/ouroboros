"""File browser API endpoints extracted from server.py."""

from __future__ import annotations

import codecs
import errno
import functools
import logging
import mimetypes
import os
import pathlib
import re
import shutil
from contextlib import suppress
from typing import Any
from urllib.parse import quote

log = logging.getLogger(__name__)

import anyio.to_thread
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from ouroboros import chat_uploads, store
from ouroboros.force_remove import force_rmtree
from ouroboros.gateway._helpers import json_error, run_sync_to_completion
from ouroboros.peer_link_store import is_secret_file, may_be_secret_file
from ouroboros.platform_file_rename import publish_new
from ouroboros.platform_layer import pid_is_alive
from ouroboros.server_auth import is_loopback_host
from ouroboros.temp_sweep import atomic_temp_path
from ouroboros.utils import replace_atomic, safe_relpath, write_text_atomic
from ouroboros.contracts.skill_payload_policy import (
    is_skill_control_plane_path as _policy_is_skill_control_plane_path,
    is_skill_owner_state_alias,
    is_skill_owner_state_target as _policy_is_skill_owner_state_target,
)

_FILE_BROWSER_MAX_DIR_ENTRIES = 500
_FILE_BROWSER_MAX_READ_BYTES = 256 * 1024
_FILE_BROWSER_MAX_PREVIEW_CHARS = 120_000
_FILE_BROWSER_UPLOAD_CHUNK_SIZE = 1024 * 1024
_FILE_BROWSER_MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_IMAGE_PREVIEW_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"}
_PDF_PREVIEW_EXTENSIONS = {".pdf"}
_TEXT_PREVIEW_EXTENSIONS = {
    ".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".yml", ".yaml",
    ".js", ".css", ".html", ".ts", ".tsx", ".jsx", ".ini", ".cfg",
    ".sh", ".zsh", ".bash", ".ps1", ".env", ".xml", ".csv",
}


def _is_skill_owner_state_target(target: pathlib.Path) -> bool:
    from ouroboros import config as _cfg

    data_root = pathlib.Path(_cfg.DATA_DIR).resolve(strict=False)
    return _policy_is_skill_owner_state_target(target, data_root)


class FileBrowserPayloadTooLarge(ValueError):
    """Upload exceeded the configured limit."""


def _request_is_local(request: Request) -> bool:
    host = request.client.host if request.client else None
    return is_loopback_host(host)


def _configured_root() -> pathlib.Path | None:
    """The folder the owner chose for Files, resolved whether or not it is there now; None when none is chosen."""
    raw = (os.environ.get("OUROBOROS_FILE_BROWSER_DEFAULT", "") or "").strip()
    return pathlib.Path(os.path.expanduser(os.path.expandvars(raw))).resolve() if raw else None


def _get_file_browser_root(request: Request) -> pathlib.Path:
    root_dir = _configured_root()
    if root_dir is None:
        if _request_is_local(request):
            return pathlib.Path.home().resolve()
        raise ValueError(
            "OUROBOROS_FILE_BROWSER_DEFAULT must point to an existing directory "
            "when the server is accessed over network."
        )
    if not root_dir.is_dir():  # an unplugged disk: another folder in its place would answer to the same paths
        raise ValueError(f"The Files folder is not available: {root_dir}. Connect it and press Refresh, or change "
                         "OUROBOROS_FILE_BROWSER_DEFAULT (settings.json or the environment) and restart.")
    return root_dir


def download_url_for_local_file(abs_path: pathlib.Path | str) -> str:
    """Return a loopback ``/api/files/download`` URL for a local file that lives
    inside the file-browser root, else ``""``.

    Request-less companion to ``_get_file_browser_root`` (used by chat file
    delivery, which has no HTTP request in hand). The path is resolved first so
    a symlink whose target escapes the root cannot leak. The returned URL uses a
    root-relative, URL-quoted path because ``_resolve_target`` lstrips a leading
    ``/`` (an absolute ``path=`` would resolve under the root, not to the file).
    """
    root = _configured_root() or pathlib.Path.home().resolve()
    try:
        rel = pathlib.Path(abs_path).expanduser().resolve(strict=False).relative_to(root)
    except (ValueError, OSError):
        return ""
    return "/api/files/download?path=" + quote(rel.as_posix())


def resolve_task_file_reference(drive_root: Any, task_id: str, ref: Any) -> pathlib.Path:
    """Resolve a captured document under its actual task, with exact byte identity."""
    from ouroboros.artifacts import artifact_store_path_block_reason, stream_artifact_file, task_artifact_dir_path

    if not isinstance(ref, dict) or ref.get("kind") != "task_artifact" or ref.get("root") != "artifact_store" or ref.get("task_id") != task_id:
        raise ValueError("document reference has no matching task owner")
    name = str(ref.get("path") or "")
    if not name or pathlib.PurePosixPath(name).name != name or "\\" in name or artifact_store_path_block_reason(pathlib.Path(name)):
        raise ValueError("document reference has an invalid artifact name")
    root = task_artifact_dir_path(drive_root, task_id).resolve(strict=False)
    path = root / name
    if path.is_symlink() or not path.resolve(strict=False).is_relative_to(root):
        raise ValueError("document reference escapes its task owner")
    if type(ref.get("size")) is not int or not isinstance(ref.get("sha256"), str) or len(ref["sha256"]) != 64:
        raise ValueError("document reference has no captured byte identity")
    stream_artifact_file(path, expected=ref)
    return path


def _resolve_target(request: Request, rel_path: str) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """The entry at ``rel_path`` under the root, spelled exactly as ``list`` gave it: a space at either end of a name
    and, outside Windows, a backslash are its letters, never trimmed or read as a separator onto a neighbour."""
    root_dir = _get_file_browser_root(request)
    rel = safe_relpath(rel_path or ".")
    requested = root_dir / (rel if os.name == "nt" else (rel_path or ".").lstrip("/"))
    try:
        requested.relative_to(root_dir)
    except ValueError as exc:
        raise ValueError("Path escapes file browser root.") from exc
    resolved = requested.resolve(strict=False)
    # Symlink containment: the lexical check above cannot see where a link
    # POINTS. Every endpoint operates within the configured root, so a path
    # whose resolution leaves the root (e.g. root/link -> /etc) is rejected
    # outright — including symlinks themselves (deleting such a link via the
    # API is intentionally blocked rather than special-cased).
    try:
        resolved.relative_to(root_dir)
    except ValueError as exc:
        raise ValueError("Path escapes file browser root (symlink target outside root).") from exc
    return root_dir, requested, resolved


def _is_owner_only_settings_file(target: pathlib.Path) -> bool:
    """Settings and the named deployment policy, including symlink and hardlink aliases, are control files."""
    from ouroboros import config as _cfg
    from ouroboros.deployment_policy import POLICY_ENV
    from ouroboros.settings_launch_inputs import settings_control_path

    return settings_control_path(target, _cfg.SETTINGS_PATH, policy_path=os.environ.get(POLICY_ENV, "").strip()) is not None


def _is_owner_only_file(target: pathlib.Path) -> bool:
    if _is_owner_only_settings_file(target):
        return True
    if _is_skill_owner_state_target(target):
        return True
    from ouroboros import config as _cfg
    data_root = pathlib.Path(_cfg.DATA_DIR).resolve(strict=False)
    if is_skill_owner_state_alias(target, data_root):
        return True
    return is_secret_file(target, data_root)  # peer state (peer_link_store): never through Files


def _contains_owner_only_file(target: pathlib.Path) -> bool:
    if _is_owner_only_file(target):
        return True
    if not target.is_dir():
        return False
    try:
        for child in target.rglob("*"):
            if _is_owner_only_file(child):
                return True
    except OSError:
        return False
    return False


def _is_skill_control_plane_api_target(target: pathlib.Path) -> bool:
    """Apply skill control-plane guard to direct Files API mutations."""
    try:
        from ouroboros.config import DATA_DIR

        data_root = pathlib.Path(DATA_DIR).resolve(strict=False)
        return _policy_is_skill_control_plane_path(pathlib.Path(target), data_root)
    except Exception:
        log.debug("control-plane guard probe failed in file_browser_api", exc_info=True)
        return False


def _contains_skill_control_plane_file(target: pathlib.Path) -> bool:
    """Recursive control-plane guard for directory delete/transfer."""
    if _is_skill_control_plane_api_target(target):
        return True
    if not target.is_dir():
        return False
    try:
        for child in target.rglob("*"):
            if _is_skill_control_plane_api_target(child):
                return True
    except OSError:
        return False
    return False


_CONTROL_PLANE_FILES_API_ERROR = JSONResponse(
    {
        "error": (
            "Refusing to modify skill provenance / launcher seed marker "
            "(.clawhub.json, .ouroboroshub.json, .self_authored.json, "
            "SKILL.openclaw.md, .seed-origin). "
            "Use marketplace Uninstall/Update flows or edit user-authored payload files instead."
        ),
    },
    status_code=400,
)


def _managed_extension_error(*targets: Any) -> "JSONResponse | None":
    """A deployment's required package, or a second package of its name, is never changed here."""
    from ouroboros.deployment_extensions import subtree_refusal

    for target in targets:
        if target is not None and (refusal := subtree_refusal(target)):
            return JSONResponse({"error": refusal, "code": "managed_by_deployment"}, status_code=403)
    return None


# The one 409 of the writers whose target exists (mkdir, transfer, upload). ``error`` keeps each route's own sentence
# for clients that read only it; ``code`` and ``name`` let a client say its own words around the name (CLIENT_CONTRACT §10).
PATH_ALREADY_EXISTS = "path_already_exists"
FILE_CHANGED = "file_changed"


def _path_exists_error(message: str, name: str) -> JSONResponse:
    return JSONResponse({"error": message, "code": PATH_ALREADY_EXISTS, "name": name}, status_code=409)


# Match tools/core.py guard wording across mutation surfaces.
_OWNER_ONLY_FILES_API_ERROR = JSONResponse(
    {
        "error": (
            "settings.json and skill review/enablement/grant/provenance state "
            "cannot be modified through the Files API. Owner-controlled values "
            "(OUROBOROS_RUNTIME_MODE, credentials, A2A bind/expose, review "
            "enforcement) are not agent-mutable. Stop the agent, edit "
            "~/Ouroboros/data/settings.json directly, then restart."
        ),
    },
    status_code=403,
)


def _format_path(root_dir: pathlib.Path, rel_path: str) -> str:
    rel = rel_path or "."
    return str(root_dir) if rel in {"", "."} else str(root_dir / rel)


def _read_prefix(path: pathlib.Path, limit: int) -> bytes:
    return store.read_file_bytes(path, limit=limit)


def _exact_text(raw: bytes, *, whole: bool) -> str | None:
    """The UTF-8 text these bytes are, or None when a byte of them is not (a NUL marks no text at all). A sample cut
    short (not ``whole``) may end inside a letter: that letter is left out, never held against the file."""
    try:
        return None if b"\x00" in raw else codecs.getincrementaldecoder("utf-8")().decode(raw, final=whole)
    except UnicodeDecodeError:
        return None


def _guess_text_file(path: pathlib.Path) -> bool:
    if path.suffix.lower() in _TEXT_PREVIEW_EXTENSIONS:
        return True
    try:
        sample = _read_prefix(path, 4096)
    except Exception:
        return False
    return _exact_text(sample, whole=len(sample) < 4096) is not None


def _file_response(target: pathlib.Path, *, filename: str | None = None, media_type: str | None = None) -> Response:
    """A SQLite file is streamed through store.iter_file_bytes, whose descriptor never closes under
    a store connection of this process, and a WAL index is refused before anything opens it; any
    other file keeps FileResponse (length, ranges, HEAD)."""
    try:
        store.refuse_wal_index(target)
    except store.WalIndexRefused as exc:
        return json_error(str(exc), status=403)
    if os.name == "nt" or not store.is_sqlite_file(target):  # Windows locks belong to their handle
        return FileResponse(str(target), filename=filename, media_type=media_type)
    # Marked as a stored file in every case, so the text filter never re-encodes the database bytes.
    disposition = f"attachment; filename*=utf-8''{quote(filename)}" if filename else "inline"
    headers = {"Content-Disposition": disposition}
    return StreamingResponse(store.iter_file_bytes(target), media_type=media_type or "application/octet-stream",
                             headers=headers)


def _sanitize_upload_filename(filename: str) -> str:
    """The name a new entry gets. A control sign, a line break too, becomes a space: most could be named by no later request."""
    raw = re.sub(r"[\x00-\x1f\x7f]+", " ", filename or "").replace("\\", "/").strip()
    name = pathlib.PurePosixPath(raw).name.strip()
    if not name or name in {".", ".."}:
        raise ValueError("Invalid filename.")
    if "/" in name:
        raise ValueError("Filenames must not contain path separators.")
    return name


def _guess_media_type(path: pathlib.Path) -> str:
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _copy_bytes(source: pathlib.Path, destination: pathlib.Path) -> None:
    if source.is_dir():
        # A WAL index stays behind: the copy's first open rebuilds its own from the copied log.
        shutil.copytree(source, destination, symlinks=True, copy_function=store.copy_file_bytes,
                        ignore=lambda folder, names: [name for name in names
                                                      if store.is_wal_index(pathlib.Path(folder) / name)])
    else:
        store.copy_file_bytes(source, destination)


def _discard(copy: pathlib.Path) -> None:
    """A copy takes over what keeps its source from being removed: the lock of a Mac, the read-only mark of Windows."""
    with suppress(OSError):
        for path in (copy, *copy.rglob("*")) if hasattr(os, "chflags") else ():
            os.chflags(path, 0, follow_symlinks=False)
    force_rmtree(copy)  # of a file it takes the mark alone
    with suppress(OSError):
        copy.unlink()


# The hidden name a copy grows under (``atomic_temp_path`` with this tag), and in it the pid of the program that makes it.
_COPYING = re.compile(r"\..*\.copy\.tmp\.([0-9]+)\.[0-9]+\.[0-9a-f]{8}", re.DOTALL)


def _copy_path(source: pathlib.Path, destination: pathlib.Path) -> None:
    """The copy takes its name when it is whole: a program closed in the middle leaves no half that looks like all of it.
    What it leaves instead, under the hidden name, the next copy into that folder removes."""
    if source.is_symlink():
        destination.symlink_to(os.readlink(source), target_is_directory=source.is_dir())
        return
    with suppress(OSError, OverflowError):  # a folder that takes files but lists none; a number that is no pid
        for left in destination.parent.iterdir():
            made = _COPYING.fullmatch(left.name)
            if made and (int(made[1]) == os.getpid() or not pid_is_alive(int(made[1]))):  # changes go one at a time
                _discard(left)
    staged = atomic_temp_path(destination, tag="copy")
    with suppress(OSError):
        try:
            _copy_bytes(source, staged)
            replace_atomic(staged, destination, publication=lambda _replace, *ends: publish_new(*ends, link=False))
            return
        finally:
            _discard(staged)
    # Its name was taken meanwhile; or a file cannot be read, a path is too long for Windows, the folder is locked, or
    # Windows keeps its name while a program reads in it. Then straight under the name, as ever: what can be copied stands,
    # and the error tells the rest.
    if os.path.lexists(destination):
        raise FileExistsError(errno.EEXIST, "taken", str(destination))
    _copy_bytes(source, destination)


def _relative_path(root_dir: pathlib.Path, path: pathlib.Path) -> str:
    return path.relative_to(root_dir).as_posix() or "."


def _landed(root_dir: pathlib.Path, place: pathlib.Path, **more: Any) -> JSONResponse:
    rel = _relative_path(root_dir, place)
    return JSONResponse({"ok": True, "path": rel, "display_path": _format_path(root_dir, rel), "name": place.name, **more})


def _file_preview_payload(
    root_dir: pathlib.Path,
    target: pathlib.Path,
    rel: str,
    size: int,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "root_path": str(root_dir),
        "path": rel,
        "display_path": _format_path(root_dir, rel),
        "name": target.name,
        "size": size,
        "is_text": False,
        "is_image": False,
        "is_pdf": False,
        "content": "",
        "truncated": False,
    }
    payload.update(extras or {})
    return payload


# Every Files route does its disk work in a thread: a big folder takes minutes, a lost network drive never answers, and all
# windows, Telegram and a page's Panic share the server's one loop. The threads are Starlette's (a plain ``def`` endpoint
# runs in one), not the few of asyncio's pool, where most other routes wait. Changes still go one at a time, as they did on
# the loop: two moves to one name, or an upload into a folder being copied, would lose a file. A waiting one holds no thread.
_CHANGES = anyio.CapacityLimiter(1)


def _change(act: Any) -> Any:
    """The route of one change: its JSON body is read on the loop, the change is made in a thread, in its turn."""

    @functools.wraps(act)
    async def route(request: Request) -> Response:
        try:
            payload = await request.json()
        except Exception:
            return json_error("Invalid JSON payload.", status=400)
        return await anyio.to_thread.run_sync(act, request, payload, limiter=_CHANGES)
    return route


def api_files_list(request: Request) -> JSONResponse:
    rel_path = request.query_params.get("path") or "."
    # The browser's filter, matched before the cap below cuts the list: a folder longer than its list is searched whole.
    needle = (request.query_params.get("filter") or "").strip().lower()
    try:
        root_dir, target, resolved = _resolve_target(request, rel_path)
        if not target.exists():
            return JSONResponse({"error": f"Path not found: {rel_path}"}, status_code=404)
        if not target.is_dir():
            return JSONResponse({"error": f"Not a directory: {rel_path}"}, status_code=400)

        entries: list[dict[str, Any]] = []
        from ouroboros import config as _cfg
        data_root, rows = pathlib.Path(_cfg.DATA_DIR).resolve(strict=False), []
        for entry in (path for path in target.iterdir() if needle in path.name.lower()):
            # Never peer state (only a row that can be is resolved), nor such a row the resolver failed on.
            with suppress(OSError, RuntimeError):
                if not (may_be_secret_file(entry, resolved) and is_secret_file(entry, data_root)):
                    rows.append(entry)
        # The folder's own entries before its hidden (dot) ones, folders first in each, sorted before the cap below cuts
        # the list, so a home full of dot folders still lists its Desktop and Documents (the browser keeps this order).
        visible_entries = sorted(rows, key=lambda p: (p.name.startswith("."), not p.is_dir(), p.name.lower()))
        for entry in visible_entries:
            if len(entries) >= _FILE_BROWSER_MAX_DIR_ENTRIES:
                break
            if not entry.is_relative_to(root_dir):
                continue
            item: dict[str, Any] = {
                "name": entry.name,
                "path": _relative_path(root_dir, entry),
                "type": "dir" if entry.is_dir() else "file",
                "is_symlink": entry.is_symlink(),
            }
            if entry.is_file():
                try:
                    item["size"] = int(entry.stat().st_size)
                except Exception:
                    item["size"] = None
            entries.append(item)

        target_rel = _relative_path(root_dir, target)
        parts = [] if target_rel == "." else [part for part in target_rel.split("/") if part]
        breadcrumb = [{"name": str(root_dir), "path": "."}] + [
            {"name": part, "path": "/".join(parts[:depth + 1])} for depth, part in enumerate(parts)]
        parent_path = "/".join(parts[:-1]) or "."

        return JSONResponse({
            "root_path": str(root_dir),
            "path": target_rel,
            "display_path": _format_path(root_dir, target_rel),
            "parent_path": parent_path,
            "breadcrumb": breadcrumb,
            "entries": entries,
            "truncated": len(visible_entries) > len(entries) or len(entries) >= _FILE_BROWSER_MAX_DIR_ENTRIES,
            "filter": needle,
            "default_path": ".",
            "default_display_path": str(root_dir),
        })
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except Exception as exc:
        return json_error(str(exc), status=500)


def api_files_read(request: Request) -> JSONResponse:
    rel_path = request.query_params.get("path", "")
    try:
        if not rel_path:
            return json_error("Missing path.", status=400)
        root_dir, _requested, target = _resolve_target(request, rel_path)
        if not target.exists():
            return JSONResponse({"error": f"Path not found: {rel_path}"}, status_code=404)
        if not target.is_file():
            return JSONResponse({"error": f"Not a file: {rel_path}"}, status_code=400)
        if _is_owner_only_file(target):
            return json_error("Owner-only state is not readable from Files.", status=403)
        store.refuse_wal_index(target)  # 403 below, before any reader opens it

        size = int(target.stat().st_size)
        rel = _relative_path(root_dir, target)
        if target.suffix.lower() in _IMAGE_PREVIEW_EXTENSIONS:
            encoded_rel = quote(rel, safe="/")
            return JSONResponse(_file_preview_payload(
                root_dir, target, rel, size,
                {
                    "is_image": True,
                    "media_type": _guess_media_type(target),
                    "content_url": f"/api/files/content?path={encoded_rel}",
                },
            ))
        if target.suffix.lower() in _PDF_PREVIEW_EXTENSIONS:
            encoded_rel = quote(rel, safe="/")
            return JSONResponse(_file_preview_payload(
                root_dir, target, rel, size,
                {
                    "is_pdf": True,
                    "media_type": "application/pdf",
                    "content_url": f"/api/files/content?path={encoded_rel}",
                },
            ))
        if not _guess_text_file(target):
            return JSONResponse(_file_preview_payload(root_dir, target, rel, size))

        raw = _read_prefix(target, _FILE_BROWSER_MAX_READ_BYTES + 1)
        whole, raw = len(raw) <= _FILE_BROWSER_MAX_READ_BYTES, raw[:_FILE_BROWSER_MAX_READ_BYTES]
        exact = _exact_text(raw, whole=whole)
        text = raw.decode("utf-8", errors="replace") if exact is None else exact
        # Why this text is not the file's own and must never be written back over it. ``truncated`` says so to every
        # client, one that does not read ``read_only`` included.
        read_only = [why for why, holds in (("size", not whole or len(text) > _FILE_BROWSER_MAX_PREVIEW_CHARS),
                                            ("encoding", exact is None)) if holds]
        return JSONResponse(_file_preview_payload(
            root_dir, target, rel, size,
            {"is_text": True, "content": text[:_FILE_BROWSER_MAX_PREVIEW_CHARS], "truncated": bool(read_only),
             "read_only": read_only},
        ))
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except store.WalIndexRefused as exc:
        return json_error(str(exc), status=403)
    except Exception as exc:
        return json_error(str(exc), status=500)


_UPLOAD_GONE = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EMLINK, errno.EINVAL, errno.EISDIR})


def _open_chat_upload(upload: str) -> tuple[Any, os.stat_result, str, str]:
    handle, observed = chat_uploads.open_upload(upload)
    try:
        mime, kind = chat_uploads.detect_media(handle.read(64), upload[33:])
        handle.seek(0)
    except BaseException:
        handle.close()
        raise
    return handle, observed, mime, kind


async def _serve_chat_upload(request: Request) -> Response:
    """``?upload=<stored id>``: one owner chat attachment, independent of the Files root.

    The same authentication as every API route; read through the confined open
    (no link, FIFO or device; Windows by handle proof) and streamed from that one
    descriptor with GET/HEAD and a single Range. Only bytes that prove an image,
    video or audio type are inline; everything else (HTML, SVG, PDF, unknown) is
    an ``application/octet-stream`` download. Always ``nosniff``, private cache,
    a sandboxing CSP and same-origin resource policy.
    """
    params = request.query_params
    upload = chat_uploads.upload_id(params.get("upload"))
    if len(params.getlist("upload")) != 1 or "path" in params:
        return json_error("upload must be the only file selector", status=400)
    if not upload:
        return json_error("Invalid upload id.", status=400)
    try:
        handle, observed, mime, kind = await run_sync_to_completion(_open_chat_upload, upload)
    except OSError as exc:
        if exc.errno is None or exc.errno in _UPLOAD_GONE:
            return json_error("Attachment is missing or is not a regular file.", status=404,
                              reason_code="upload_unavailable")
        return json_error("Attachment could not be read.", status=503, reason_code="upload_unreadable")
    from ouroboros.gateway.task_archive import DescriptorResponse

    name = upload[33:]
    inline = kind in {"image", "video", "audio"}
    quoted = quote(name)
    disposition = "inline" if inline else "attachment"
    disposition += f"; filename*=utf-8''{quoted}" if quoted != name else f'; filename="{name}"'
    headers = {"content-disposition": disposition, "x-content-type-options": "nosniff",
               "cache-control": "private, max-age=86400", "cross-origin-resource-policy": "same-origin",
               "content-security-policy": "sandbox" if inline else "default-src 'none'; sandbox"}
    return DescriptorResponse(handle, name, observed, media_type=mime if inline else "application/octet-stream",
                              headers=headers)


async def api_files_download(request: Request) -> Response:
    if "upload" in request.query_params:
        # A separate early authority: chat attachments never depend on the Files root.
        return await _serve_chat_upload(request)
    return await run_in_threadpool(_file_of_root, request, shown=False)


def api_files_content(request: Request) -> Response:
    return _file_of_root(request, shown=True)


def _file_of_root(request: Request, *, shown: bool) -> Response:
    """One file of the Files root, to show in the page or to save under its own name."""
    rel_path = request.query_params.get("path", "")
    try:
        if not rel_path:
            return json_error("Missing path.", status=400)
        _, _requested, target = _resolve_target(request, rel_path)
        if not target.exists():
            return JSONResponse({"error": f"Path not found: {rel_path}"}, status_code=404)
        if not target.is_file():
            return JSONResponse({"error": f"Not a file: {rel_path}"}, status_code=400)
        if _is_owner_only_file(target):
            return json_error(f"Owner-only state cannot be {'served' if shown else 'downloaded'}.", status=403)
        return _file_response(target, **({"media_type": _guess_media_type(target)} if shown else {"filename": target.name}))
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except Exception as exc:
        return json_error(str(exc), status=500)


class _FileChanged(Exception):
    """Someone else saved the file since the text this save began from was read."""


def _holds(path: pathlib.Path, *texts: str) -> bool:
    """Whether the file is one of these texts, byte for byte and whole."""
    wanted = {text.encode("utf-8") for text in texts}
    return _read_prefix(path, max(map(len, wanted)) + 1) in wanted


@_change
def api_files_write(request: Request, payload: Any) -> JSONResponse:
    try:
        rel_path = str(payload.get("path") or "")
        if not rel_path:
            return json_error("Missing path.", status=400)
        if "content" not in payload:
            return json_error("Missing content.", status=400)

        root_dir, target, resolved = _resolve_target(request, rel_path)
        if _contains_owner_only_file(target):
            return _OWNER_ONLY_FILES_API_ERROR
        if _contains_skill_control_plane_file(target):
            return _CONTROL_PLANE_FILES_API_ERROR
        if (managed := _managed_extension_error(target)) is not None:
            return managed
        created = not target.exists()
        if created:
            if not payload.get("create"):
                return JSONResponse({"error": f"Path not found: {rel_path}"}, status_code=404)
            if not target.parent.exists():
                return JSONResponse({"error": f"Parent directory not found: {target.parent}"}, status_code=404)
            if not target.parent.is_dir():
                return json_error("Parent path is not a directory.", status=400)
        elif not target.is_file():
            return JSONResponse({"error": f"Not a file: {rel_path}"}, status_code=400)
        elif target.suffix.lower() in _IMAGE_PREVIEW_EXTENSIONS or not _guess_text_file(target):
            return json_error("Only text files can be edited in the browser.", status=400)
        content, expected = str(payload.get("content")), payload.get("expected")

        def land(replace: Any, staged: Any, place: Any) -> None:
            # The last look before the rename, and before each retry Windows needs while a program holds the file. The new
            # text there already is this same save, its answer lost.
            if not created and expected is not None and not _holds(resolved, str(expected), content):
                raise _FileChanged
            replace(staged, place)

        # The text as sent, its line endings included; the file a link names, so the link and the file's mode stay. A link
        # that names no file gives its place to the new one.
        write_text_atomic(target if created else resolved, content, publication=land)
        return _landed(root_dir, target, size=int(target.stat().st_size), **({"created": True} if created else {}))
    except _FileChanged:
        return JSONResponse({"error": f"File was changed since it was read: {target.name}", "code": FILE_CHANGED,
                             "name": target.name}, status_code=409)
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except Exception as exc:
        return json_error(str(exc), status=500)


@_change
def api_files_mkdir(request: Request, payload: Any) -> JSONResponse:
    try:
        rel_dir = str(payload.get("path") or ".")
        name = _sanitize_upload_filename(str(payload.get("name") or ""))
        root_dir, target_dir, _ = _resolve_target(request, rel_dir)
        if not target_dir.exists():
            return JSONResponse({"error": f"Path not found: {rel_dir}"}, status_code=404)
        if not target_dir.is_dir():
            return JSONResponse({"error": f"Not a directory: {rel_dir}"}, status_code=400)

        destination = target_dir / name
        if _is_owner_only_file(destination):
            return _OWNER_ONLY_FILES_API_ERROR
        if _is_skill_control_plane_api_target(destination):
            return _CONTROL_PLANE_FILES_API_ERROR
        if (managed := _managed_extension_error(destination)) is not None:
            return managed
        if os.path.lexists(destination):
            return _path_exists_error(f"Path already exists: {name}", name)
        destination.mkdir(parents=False, exist_ok=False)
        return _landed(root_dir, destination, type="dir")
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except Exception as exc:
        return json_error(str(exc), status=500)


@_change
def api_files_delete(request: Request, payload: Any) -> JSONResponse:
    try:
        rel_path = str(payload.get("path") or "")
        if not rel_path:
            return json_error("Missing path.", status=400)

        root_dir, target, _ = _resolve_target(request, rel_path)
        if target == root_dir:
            return json_error("Refusing to delete the configured root directory.", status=400)
        if _contains_owner_only_file(target):
            return _OWNER_ONLY_FILES_API_ERROR
        if _contains_skill_control_plane_file(target):
            return _CONTROL_PLANE_FILES_API_ERROR
        if (managed := _managed_extension_error(target)) is not None:
            return managed
        if not os.path.lexists(target):  # a link that leads nowhere is still the entry that was listed
            return JSONResponse({"error": f"Path not found: {rel_path}"}, status_code=404)
        # Judged once: what the person agreed to lose is what goes. Of a link only the link goes, whatever was agreed.
        kind = "symlink" if target.is_symlink() else "dir" if target.is_dir() else "file"
        if kind != "symlink" and payload.get("type") not in (None, kind):
            return json_error("Nothing was deleted: this entry is no longer what the list showed.", status=409)
        if kind == "file" and not target.is_file():
            return JSONResponse({"error": f"Unsupported path type: {rel_path}"}, status_code=400)

        rel = _relative_path(root_dir, target)
        if kind == "dir":
            shutil.rmtree(target)
        else:
            target.unlink()
        return JSONResponse({"ok": True, "path": rel, "type": kind})
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except Exception as exc:
        return json_error(str(exc), status=500)


@_change
def api_files_transfer(request: Request, payload: Any) -> JSONResponse:
    try:
        source_rel = str(payload.get("source_path") or "")
        dest_rel = str(payload.get("destination_dir") or ".")
        mode = str(payload.get("mode") or "copy").strip().lower()
        if not source_rel:
            return json_error("Missing source_path.", status=400)
        if mode not in {"copy", "move"}:
            return json_error("Invalid mode. Expected copy or move.", status=400)

        root_dir, source, _ = _resolve_target(request, source_rel)
        _, dest_dir, _ = _resolve_target(request, dest_rel)
        if source == root_dir:
            return json_error("Refusing to move or copy the configured root directory.", status=400)
        # Refuse source or destination owner-only state paths.
        if _contains_owner_only_file(source):
            return _OWNER_ONLY_FILES_API_ERROR
        if _contains_skill_control_plane_file(source):
            return _CONTROL_PLANE_FILES_API_ERROR
        destination_check = dest_dir / source.name
        if (managed := _managed_extension_error(source if mode == "move" else None, destination_check)) is not None:
            return managed
        if _is_owner_only_file(destination_check):
            return _OWNER_ONLY_FILES_API_ERROR
        if _is_skill_control_plane_api_target(destination_check):
            return _CONTROL_PLANE_FILES_API_ERROR
        if source.is_dir():
            try:
                for child in source.rglob("*"):
                    projected = destination_check / child.relative_to(source)
                    if _is_owner_only_file(projected):
                        return _OWNER_ONLY_FILES_API_ERROR
                    if _is_skill_control_plane_api_target(projected):
                        return _CONTROL_PLANE_FILES_API_ERROR
                    if child.is_symlink():
                        try:
                            resolved = child.resolve(strict=True)
                        except OSError:
                            continue
                        if resolved.is_dir():
                            for linked_child in resolved.rglob("*"):
                                if _is_owner_only_file(projected / linked_child.relative_to(resolved)):
                                    return _OWNER_ONLY_FILES_API_ERROR
                                if _is_skill_control_plane_api_target(projected / linked_child.relative_to(resolved)):
                                    return _CONTROL_PLANE_FILES_API_ERROR
            except OSError:
                pass
        if not source.exists():
            return JSONResponse({"error": f"Path not found: {source_rel}"}, status_code=404)
        if not dest_dir.exists():
            return JSONResponse({"error": f"Path not found: {dest_rel}"}, status_code=404)
        if not dest_dir.is_dir():
            return JSONResponse({"error": f"Not a directory: {dest_rel}"}, status_code=400)

        destination = dest_dir / source.name
        if os.path.lexists(destination):  # a link that leads nowhere has the name too
            return _path_exists_error(f"Path already exists: {destination.name}", destination.name)
        if not destination.is_relative_to(root_dir):
            return json_error("Destination escapes file browser root.", status=400)
        if source.is_dir() and not source.is_symlink() and destination.is_relative_to(source):
            return json_error("Cannot move or copy a directory into itself.", status=400)

        if mode == "move":
            shutil.move(str(source), str(destination))
        else:
            try:
                _copy_path(source, destination)
            except FileExistsError:  # taken while the copy was under way
                return _path_exists_error(f"Path already exists: {destination.name}", destination.name)
        return _landed(root_dir, destination, mode=mode, type="dir" if destination.is_dir() else "file")
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except store.WalIndexRefused as exc:
        return json_error(str(exc), status=403)
    except Exception as exc:
        return json_error(str(exc), status=500)


async def api_files_upload(request: Request) -> Response:
    try:
        form = await request.form()
    except Exception as exc:
        return json_error(str(exc), status=400 if isinstance(exc, ValueError) else 500)
    return await anyio.to_thread.run_sync(_upload, request, form, limiter=_CHANGES)


def _upload(request: Request, form: Any) -> JSONResponse:
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        return json_error("Missing file upload.", status=400)
    try:
        rel_dir = str(form.get("path") or ".")
        root_dir, target_dir, _ = _resolve_target(request, rel_dir)
        if not target_dir.exists():
            return JSONResponse({"error": f"Path not found: {rel_dir}"}, status_code=404)
        if not target_dir.is_dir():
            return JSONResponse({"error": f"Not a directory: {rel_dir}"}, status_code=400)

        filename = _sanitize_upload_filename(str(form.get("name") or upload.filename or ""))
        destination = target_dir / filename
        # Upload destinations can clobber existing owner-only files.
        if _is_owner_only_file(destination):
            return _OWNER_ONLY_FILES_API_ERROR
        if _is_skill_control_plane_api_target(destination):
            return _CONTROL_PLANE_FILES_API_ERROR
        if (managed := _managed_extension_error(destination)) is not None:
            return managed
        if os.path.lexists(destination):
            return _path_exists_error(f"File already exists: {filename}", filename)

        tmp_destination = atomic_temp_path(destination)  # this upload's alone
        bytes_written = 0
        try:
            with tmp_destination.open("xb") as handle:
                while chunk := upload.file.read(_FILE_BROWSER_UPLOAD_CHUNK_SIZE):
                    bytes_written += len(chunk)
                    if bytes_written > _FILE_BROWSER_MAX_UPLOAD_BYTES:
                        raise FileBrowserPayloadTooLarge(
                            f"The file is larger than {_FILE_BROWSER_MAX_UPLOAD_BYTES // 1024 ** 2} MB."
                        )
                    handle.write(chunk)
            publish_new(tmp_destination, destination)
        except FileExistsError:  # taken while the bytes were arriving
            return _path_exists_error(f"File already exists: {filename}", filename)
        finally:
            with suppress(OSError):
                tmp_destination.unlink()

        return _landed(root_dir, destination, size=bytes_written)
    except FileBrowserPayloadTooLarge as exc:
        return json_error(str(exc), status=413)
    except ValueError as exc:
        return json_error(str(exc), status=400)
    except Exception as exc:
        return json_error(str(exc), status=500)
    finally:
        upload.file.close()


def file_browser_routes() -> list[Route]:
    return [
        Route("/api/files/list", endpoint=api_files_list),
        Route("/api/files/read", endpoint=api_files_read),
        Route("/api/files/content", endpoint=api_files_content),
        Route("/api/files/write", endpoint=api_files_write, methods=["POST"]),
        Route("/api/files/mkdir", endpoint=api_files_mkdir, methods=["POST"]),
        Route("/api/files/delete", endpoint=api_files_delete, methods=["POST"]),
        Route("/api/files/transfer", endpoint=api_files_transfer, methods=["POST"]),
        Route("/api/files/download", endpoint=api_files_download),
        Route("/api/files/upload", endpoint=api_files_upload, methods=["POST"]),
    ]


def store_chat_upload(
    source: pathlib.Path, display_name: str = "", *, data_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Copy an already-local file into ``data/uploads`` as a chat upload.

    The Host Service owns source confinement; the shared store (``chat_uploads``)
    owns naming, stable byte capture and atomic publication. Returns the Path.
    """
    source = pathlib.Path(source)
    return _store_chat_upload(source, display_name or source.name, data_dir=data_dir)[0]


def _store_chat_upload(source: Any, display_name: str, *, data_dir=None, pending: bool = False):
    """Store a confined path or completed borrowed multipart spool: ``(path, measured ref)``."""
    return chat_uploads.store_upload(source, display_name, data_dir=data_dir, pending=pending)


async def api_chat_upload(request: Request) -> JSONResponse:
    """Upload a chat attachment to data/uploads/ with a unique name."""
    # Multipart files spool to disk in Starlette; copy them in bounded chunks.
    # File custody is independent of downstream transport and prompt limits.
    try:
        form = await request.form()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"Upload failed: {exc}"}, status_code=400)

    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        return JSONResponse({"ok": False, "error": "No valid file field"}, status_code=400)

    safe_base = chat_uploads.safe_upload_name(getattr(upload, "filename", "") or "upload")
    def copy_and_close():
        # The worker owns the completed spool through copy AND close. Cleanup
        # cannot itself be cancelled at an async thread-pool checkpoint.
        try:
            return _store_chat_upload(upload.file, safe_base, pending=True)
        finally:
            upload.file.close()

    dest, ref = await run_sync_to_completion(copy_and_close)

    # ``mime`` keeps its extension meaning (the model-input rail reads it); the
    # byte-proven kind and the one attachment view are the display facts.
    mime = mimetypes.guess_type(safe_base)[0] or "application/octet-stream"
    return JSONResponse({
        "ok": True,
        "filename": dest.name,
        "display_name": safe_base,
        "path": str(dest),
        "size": ref["size"],
        "sha256": ref["sha256"],
        "mime": mime,
        "view": chat_uploads.attachment_view(ref),
    })


async def api_chat_upload_delete(request: Request) -> JSONResponse:
    """Delete a composer upload that no message has accepted (the failed-send cleanup).

    An accepted original, another source's upload, or one stored before this
    process started is refused (409) and kept: see ``chat_uploads`` pending guard.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)

    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object"}, status_code=400)

    filename = str(body.get("filename", "")).strip()
    if not filename:
        return JSONResponse({"ok": False, "error": "Missing filename"}, status_code=400)

    safe_name = os.path.basename(filename)
    if not safe_name or safe_name != filename or safe_name in {".", ".."} or "\\" in filename:
        return JSONResponse({"ok": False, "error": "Invalid filename"}, status_code=400)

    outcome = await run_sync_to_completion(chat_uploads.delete_pending_upload, safe_name)
    if outcome == "missing":
        return JSONResponse({"ok": False, "error": "File not found"}, status_code=404)
    if outcome == "accepted":
        return JSONResponse({"ok": False, "error": "Attachment is not a pending upload; it is kept"},
                            status_code=409)
    return JSONResponse({"ok": True, "filename": safe_name})
