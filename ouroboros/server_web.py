"""One generation's selected interface and optional complete setup/login views.

``OUROBOROS_UI_DIR`` selects ``/`` and ``/static``; a directory may also provide
``onboarding.html`` and ``auth/index.html``. Its ``auth/`` is a public login asset
bundle. Missing optional pages fall back whole-page: the builtin wizard's graph
under ``/onboarding/static`` and the optional author kit always remain builtin.
Empty selects builtin, ``none`` serves no main interface, and a trusted directory
is published as-is. ``ServedUI.apply`` pins the choice once per server generation,
together with the public interface configuration that ``GET /api/ui/config`` answers.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import mimetypes
import os
import pathlib
import re
import secrets
import stat
import threading
import zlib
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, NamedTuple
from urllib.parse import parse_qsl, quote

import anyio.to_thread
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware import Middleware
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from starlette.routing import Mount
from starlette.staticfiles import NotModifiedResponse, StaticFiles

log = logging.getLogger(__name__)

UI_DIR_SETTING = "OUROBOROS_UI_DIR"
# Launch variables a hosted interface reads through ``GET /api/ui/config``; no stored setting carries this prefix.
UI_PUBLIC_PREFIX = "OUROBOROS_UI_PUBLIC_"
# Response-only ownership marker of the builtin index (never written into web/index.html):
# a page carrying it was served by the core itself and follows that core's served-UI facts.
UI_OWNER_MARKER = '<meta name="ouroboros-ui-owner" content="core">'
# Response-only too: the installation's appearance scope, which web/theme.js reads before any style.
APPEARANCE_SCOPE_META = "ouroboros-appearance-scope"
# Response-only too: the data profile the builtin index's saved chat preview belongs to
# (web/modules/chat_preview.js). Never the installation alone: the same installation serves
# another profile after an owner Reset, and its rooms must open on their canonical history.
CHAT_PREVIEW_SCOPE_META = "ouroboros-chat-preview-scope"
TELEGRAM_MINIAPP_HEADER = "X-Ouroboros-Telegram-MiniApp"
# The Telegram bridge's word that it keeps BUILTIN_VERSIONED_CACHE (skills/telegram/scripts/sidecar.py): a Mini App
# index names its files by version only with it, since a bridge that turns that value into no-store would make
# every opening download every file.
TELEGRAM_STATIC_VERSIONS_HEADER = "X-Ouroboros-Telegram-Static-Versions"
_NO_STORE = {"Cache-Control": "no-store"}
BUILTIN_STATIC_CACHE = b"private, no-cache, must-revalidate"
# A builtin /static GET whose ``v`` is the file's current version: the address names the bytes, so they are kept.
BUILTIN_VERSIONED_CACHE = b"private, max-age=31536000, immutable"
_GZIP_TYPES = frozenset({"application/json", "text/javascript", "application/javascript", "text/css", "text/plain",
                         "image/svg+xml"})
_GZIP_MIN_BYTES = 1024
_WINDOWS = os.name == "nt"  # Starlette 1.11.2's own test before it refuses a colon in a static path
_GZIP_THREAD_BYTES = 128 * 1024
_NO_MAIN_UI_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Ouroboros</title></head>
<body><h1>No main interface is served here</h1>
<p>This Ouroboros core runs with <code>OUROBOROS_UI_DIR=none</code>: its interface is hosted
separately. The core still answers <code>/api</code>, <code>/ws</code>, <code>/auth</code> and
<code>/onboarding</code>.</p></body></html>"""


def resolve_web_dir(repo_dir: pathlib.Path) -> pathlib.Path:
    repo_web_dir = repo_dir / "web"
    if repo_web_dir.exists():
        return repo_web_dir

    spec = importlib.util.find_spec("web")
    origin = getattr(spec, "origin", None) if spec else None
    if origin:
        package_dir = pathlib.Path(origin).resolve().parent
        if package_dir.exists():
            return package_dir

    return repo_web_dir


def read_author_kit_assets(repo_dir: pathlib.Path) -> dict[str, str]:
    """Read the installed portable controls for an opt-in author page.

    Extension handlers pass ``request.app.state.repo_dir`` so in-process and
    isolated route workers read the same serving tree. Authors return these
    texts through their own route or embed them in their HTML; this helper
    creates no endpoint, cache, state or authentication exception. Read at
    mount, not registration, so a new page receives the installed UI source.
    The kit is the core's builtin tree whatever ``OUROBOROS_UI_DIR`` selects.
    """
    web_dir = resolve_web_dir(pathlib.Path(repo_dir))
    return {
        "css": (web_dir / "ui.css").read_text(encoding="utf-8"),
        "javascript": (web_dir / "modules" / "ui_primitives.js").read_text(encoding="utf-8"),
    }


_STATIC_REF = re.compile(r'\b(src|href)="/static/([^"?#]+)"')  # the index's own tags naming a /static file
_VERSION = re.compile(r"[0-9a-f]{12}")
# Every interface mount answers a requested .js or .mjs, in any case, as a script, whatever the host maps it to:
# Windows can map .js to text/plain, and a browser then refuses the page's whole module graph.
_SCRIPT_TYPE = "text/javascript"
_SCRIPT_MARK = _SCRIPT_TYPE.encode("ascii") + b"\0"  # hashed first into a script's version and its ETag


def _script(path: str) -> bool:
    return path.lower().endswith((".js", ".mjs"))


def _content_version(rel: str, data: bytes) -> str:
    """``rel``'s version: 12 hex of SHA-256 over its bytes, a script's over its type first, so no address a browser
    kept while a host labelled scripts otherwise is ever named again."""
    digest = hashlib.sha256(_SCRIPT_MARK if _script(rel) else b"")
    digest.update(data)
    return digest.hexdigest()[:12]


def _held(scope, tag: str) -> bool:
    """The browser holds ``tag``: its ``If-None-Match`` names it, weak (gzip) or strong. A date alone is no proof:
    it went out with every earlier type of the file."""
    asked = ",".join(Headers(scope=scope).getlist("if-none-match"))
    return tag in (item.strip().removeprefix("W/") for item in asked.split(","))


def _signature(found: os.stat_result) -> tuple[int, int, int, int]:
    return found.st_mtime_ns, found.st_size, found.st_ctime_ns, found.st_ino


class ProgramVersions:
    """The builtin program files named by their content (``_content_version``).

    The builtin index maps every ``.js`` of the tree (``tests/`` and ``node_modules`` aside) and stamps the
    files its own tags name. A ``/static`` GET whose ``v`` names the file's bytes gets exactly those bytes, read
    once and proven by their own digest, kept without asking again: a file written while it is asked for is
    never kept under a version it no longer has. For the index a digest is remembered per relative path while
    the file's stat signature holds (modification and change times, size, inode: a same-size write that
    restores the modification time still moves the change time, except on Windows, where that time is the
    creation time). The memory never outgrows the tree: each index pass keeps only the files it named. Reads
    and digests run off the event loop; index requests made while a pass runs share it."""

    def __init__(self, root: pathlib.Path):
        self._tree = root
        self._lock = threading.Lock()
        self._known: dict[str, tuple[tuple[int, int, int, int], str]] = {}
        self._pass: asyncio.Task | None = None

    @property
    def _root(self) -> str:
        """The tree where it points now: one reached through a link that moves follows it, as a /static GET does.
        Each index pass and each kept answer resolve it once."""
        return os.path.realpath(self._tree)

    def version(self, rel: str, root: str) -> str:
        """``rel``'s version under ``root`` (the tree as its pass resolved it), ``""`` unless it is a regular file
        inside the tree that held still while it was read. Blocking: call it off the event loop."""
        try:
            path = os.path.realpath(os.path.join(root, rel))
            if os.path.commonpath([path, root]) != root:
                return ""
            found = os.stat(path)
            if not stat.S_ISREG(found.st_mode):
                return ""
            with self._lock:
                known = self._known.get(rel)
            if known and known[0] == _signature(found):
                return known[1]
            with open(path, "rb") as file:
                digest = _content_version(rel, file.read())
            if _signature(os.stat(path)) != _signature(found):
                return ""  # written while read: no version until it holds still
        except (OSError, ValueError):
            return ""
        with self._lock:
            self._known[rel] = (_signature(found), digest)
        return digest

    def _pass_versions(self, named: frozenset[str]) -> dict[str, str]:
        root, rels = self._root, set(named)
        for folder, dirs, files in os.walk(root):
            here = pathlib.PurePath(os.path.relpath(folder, root))
            dirs[:] = [name for name in dirs if name != "node_modules" and (here.parts or name != "tests")]
            rels.update((here / name).as_posix() for name in files if name.endswith(".js"))
        versions = {}
        for rel in sorted(rels):
            if version := self.version(rel, root):
                versions[rel] = version
        with self._lock:  # what this pass did not name leaves the memory
            self._known = {rel: entry for rel, entry in self._known.items() if rel in versions}
        return versions

    async def index(self, html: str) -> str:
        """``html`` naming each program file by its version: ``?v=`` on its own ``/static`` tags and one import
        map with the exact address of every program ``.js``, never a prefix (a prefix key maps an address it
        already mapped again, and that module runs twice). Without ``</head>`` the page stays as it is."""
        if "</head>" not in html:
            return html
        loop = asyncio.get_running_loop()
        shared = self._pass
        if shared is None or shared.done() or shared.get_loop() is not loop:
            named = frozenset(rel for _attribute, rel in _STATIC_REF.findall(html))
            shared = self._pass = loop.create_task(anyio.to_thread.run_sync(self._pass_versions, named))
        versions = await asyncio.shield(shared)

        def stamp(match: re.Match) -> str:
            version = versions.get(match[2])
            return f'{match[1]}="/static/{match[2]}?v={version}"' if version else match[0]

        imports = {f"/static/{quote(rel)}": f"/static/{quote(rel)}?v={version}"
                   for rel, version in versions.items() if rel.endswith(".js")}
        mapping = json.dumps({"imports": imports}, separators=(",", ":")).replace("<", "\\u003c")
        return _STATIC_REF.sub(stamp, html).replace("</head>", f'<script type="importmap">{mapping}</script></head>', 1)

    def kept(self, rel: str, wanted: str) -> bytes | None:
        """``rel``'s bytes when they are version ``wanted``, else ``None``: one read, proven by its own digest,
        never by a remembered fact. Blocking: call it off the event loop."""
        try:
            root = self._root
            path = os.path.realpath(os.path.join(root, rel))
            if os.path.commonpath([path, root]) != root or not os.path.isfile(path):
                return None
            with open(path, "rb") as file:
                data = file.read()
        except (OSError, ValueError):
            return None
        return data if _content_version(rel, data) == wanted else None

    async def answer(self, scope, static: StaticFiles) -> Response | None:
        """A GET whose ``v`` names the bytes of the file ``static`` serves for it: those bytes (a 304 when the
        browser already holds them), kept without asking again. ``None`` for any other request."""
        if scope.get("method") != "GET":
            return None
        wanted = dict(parse_qsl(scope.get("query_string", b"").decode("latin-1"))).get("v", "")
        if not _VERSION.fullmatch(wanted):
            return None
        rel = pathlib.PurePath(static.get_path(scope)).as_posix()
        data = await anyio.to_thread.run_sync(self.kept, rel, wanted)
        if data is None:
            return None
        headers = {"Cache-Control": BUILTIN_VERSIONED_CACHE.decode("ascii"), "ETag": f'"{wanted}"'}
        if _held(scope, headers["ETag"]):
            return Response(status_code=304, headers=headers)
        media_type = _SCRIPT_TYPE if _script(rel) else mimetypes.guess_type(rel)[0] or "text/plain"
        return Response(data, media_type=media_type, headers=headers)


class _InterfaceFiles(StaticFiles):
    """StaticFiles answering a requested script as a script from the start (HEAD, a range and each part of a
    multipart range too), under an ETag that folds that type in. A tag or date that went out with another type for
    the file earns no 304, which would keep the copy the browser refused; only the current typed tag does."""

    def file_response(self, full_path, stat_result, scope, status_code=200):
        if not _script(self.get_path(scope)):
            return super().file_response(full_path, stat_result, scope, status_code)
        response = FileResponse(full_path, status_code=status_code, stat_result=stat_result, media_type=_SCRIPT_TYPE)
        tag = f'"{hashlib.sha256(_SCRIPT_MARK + response.headers["etag"].encode("latin-1")).hexdigest()[:32]}"'
        response.headers["etag"] = tag
        return NotModifiedResponse(response.headers) if _held(scope, tag) else response


class NoCacheStaticFiles:
    """Wrap StaticFiles so every answer is revalidated (ETag, 304) before reuse, a script as a script.

    The builtin tree says ``private`` too: the Telegram proxy keeps exactly that answer and turns
    any other into ``no-store``, so a selected directory's files are never kept on the phone. With
    ``versions`` (the builtin ``/static`` mount only), a GET whose ``v`` names the file's bytes is answered
    by ``ProgramVersions.answer`` with ``BUILTIN_VERSIONED_CACHE`` instead.

    On Windows a colon in the path names an NTFS alternate data stream or a drive, never a file of the tree, so
    such a path is answered 404 before any branch reads, as Starlette 1.11.2's ``lookup_path`` answers it
    (GHSA-x93w-7jmp-whwp): Python 3.10's Starlette 1.6.0 lacks the rule, and ``ProgramVersions.answer`` reads
    before Starlette's lookup on any version."""

    def __init__(self, *, cache_control: bytes = b"no-cache, must-revalidate",
                 versions: ProgramVersions | None = None, **kwargs):
        self._app = _InterfaceFiles(**kwargs)
        self._cache_control = cache_control
        self._versions = versions

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        if _WINDOWS and ":" in self._app.get_path(scope):
            await PlainTextResponse("Not Found", status_code=404)(scope, receive, send)
            return
        kept = await self._versions.answer(scope, self._app) if self._versions is not None else None
        if kept is not None:
            await kept(scope, receive, send)
            return

        async def send_with_no_cache(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"cache-control"]
                headers.append((b"cache-control", self._cache_control))
                message = {**message, "headers": headers}
            await send(message)

        await self._app(scope, receive, send_with_no_cache)


def _accepts_gzip(headers: Headers) -> bool:
    """A ``gzip`` token in any ``Accept-Encoding`` line, any case, whose weight is not zero (RFC 9110 12.5.3)."""
    for item in ",".join(headers.getlist("accept-encoding")).split(","):
        name, _, params = item.partition(";")
        if name.strip().lower() == "gzip":
            pairs = (param.partition("=") for param in params.split(";"))
            weight = next((value for key, _, value in pairs if key.strip().lower() == "q"), "1")
            try:
                if float(weight) > 0:
                    return True
            except ValueError:
                pass  # an unreadable weight refuses this token; a later one may still accept
    return False


_GZIP_PAGE = "ouroboros_gzip_page"  # the ASGI scope key of ``gzip_page``


def gzip_page(request) -> None:
    """Let ``GzipText`` compress this request's ``text/html`` answer. Only the builtin index opts in: it reflects
    no request input, while the sign-in page reflects ``next``, so HTML is never compressed for its type alone."""
    request.scope[_GZIP_PAGE] = True


class GzipText:
    """gzip a GET's 200 text answer of 1 KiB or more for a client that accepts it, as nginx does: the
    compressed variant's ETag turns weak (a 304 answering that weak form repeats it) and its ``Accept-Ranges``
    goes, and every 200 of such a type and every 304 says ``Vary: Accept-Encoding``. HEAD, sockets, event streams and other types, downloads
    (``Content-Disposition``), encoded bodies and stored files outside the interface's own trees (an answer
    offering ``Accept-Ranges``) pass untouched; HTML only from a page that opted in (``gzip_page``). A declared
    length decides the threshold, else the first chunk; a streamed body is flushed per chunk, so compression
    never holds back what was sent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "GET":
            await self.app(scope, receive, send)
            return
        request = Headers(scope=scope)
        wants = _accepts_gzip(request)
        validators = {tag.strip() for tag in ",".join(request.getlist("if-none-match")).split(",")}
        interface_file = str(scope.get("path") or "").startswith(tuple(p + "/" for p in ServedUI.STATIC_PREFIXES))
        start: dict | None = None
        gzip: Any = None

        async def deflate(data: bytes, last: bool) -> bytes:
            def run() -> bytes:
                return gzip.compress(data) + gzip.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)
            return await anyio.to_thread.run_sync(run) if len(data) > _GZIP_THREAD_BYTES else run()

        async def send_gzip(message):
            nonlocal start, gzip
            kind = message["type"]
            if kind == "http.response.start":
                headers = Headers(raw=message["headers"])
                media = headers.get("content-type", "").partition(";")[0].strip().lower()
                eligible = (message["status"] == 200 and "content-encoding" not in headers
                            and "content-disposition" not in headers
                            and (interface_file or "accept-ranges" not in headers)
                            and (media in _GZIP_TYPES or (media == "text/html" and scope.get(_GZIP_PAGE) is True)))
                if eligible or message["status"] == 304:
                    # Edited as a copy, never the response object's own header list.
                    edit = MutableHeaders(raw=list(message["headers"]))
                    edit.add_vary_header("Accept-Encoding")
                    message = {**message, "headers": edit.raw}
                    etag = edit.get("etag", "")
                    if message["status"] == 304 and etag[:2] != "W/" and "W/" + etag in validators:
                        edit["ETag"] = "W/" + etag  # the stored gzip variant is revalidated by its own weak form
                    length = headers.get("content-length", "")
                    if eligible and wants and not (length.isdigit() and int(length) < _GZIP_MIN_BYTES):
                        start = message  # held until the first body: a single message gets its own length
                        return
            elif kind == "http.response.pathsend" and start is not None:
                start, held = None, start
                await send(held)
            elif kind == "http.response.body" and gzip is not None:
                message = {**message, "body": await deflate(message.get("body", b""), not message.get("more_body"))}
            elif kind == "http.response.body" and start is not None:
                body, more = message.get("body", b""), message.get("more_body", False)
                start, held = None, start
                edit = MutableHeaders(raw=held["headers"])
                if "content-length" in edit or len(body) >= _GZIP_MIN_BYTES:
                    gzip = zlib.compressobj(6, zlib.DEFLATED, 31)
                    edit["Content-Encoding"] = "gzip"
                    del edit["Content-Length"]
                    del edit["Accept-Ranges"]
                    etag = edit.get("etag", "")
                    if etag and not etag.startswith("W/"):
                        edit["ETag"] = "W/" + etag
                    message = {**message, "body": await deflate(body, not more)}
                    if not more:
                        edit["Content-Length"] = str(len(message["body"]))
                await send(held)
            await send(message)

        await self.app(scope, receive, send_gzip)


TEXT_COMPRESSION = [Middleware(GzipText)]


def appearance_scope(drive_root: Any) -> str:
    """The installation's appearance scope: a digest of its own identity, the same on every port and
    another for every other installation (a copied or moved data root is one). ``""`` until the
    identity is minted, then kept through a record that fails to read again. Logical separation,
    never a secret: the browser keeps the choice in a cookie of this name, which reaches every
    server on that host."""
    from ouroboros.install_identity import recorded_id

    identity = recorded_id(drive_root) if drive_root else ""
    return hashlib.sha256(f"ouroboros appearance scope\0{identity}".encode()).hexdigest()[:16] if identity else ""


def data_profile_scope(drive_root: Any) -> str:
    """The data profile's browser-visible scope: a digest of the confirmed initialization identity.

    The profile identity is the pair the current state copy and its completed witness both name: the
    ``initialization_id`` of a readable primary state proven by ``authority_reason``. A Reset mints a
    new identity, so the same installation opens cold instead of painting the previous profile's text
    into a room that merely reuses its number; a backup-only state, a pending or missing witness, a
    mismatch and an unreadable pair are no proof, and ``""`` means no scope is proven. A digest, never
    a secret; both records already exist, so no file and no new identifier is created, and it is read
    once per serving generation (``ServedUI.apply``), never per request, socket, frame or poll.

    Both consumers share this one digest: the builtin index's saved-preview meta
    (``web/modules/chat_preview.js``) and the serving connection's live admission scope
    (``gateway/ws.py``), so a page's claim and the host's proof compare as the same value.
    """
    if not drive_root:
        return ""
    try:
        from supervisor.state import CURRENT_QUALITIES, read_state

        current = read_state(drive_root)
        identity = str(current.values.get("initialization_id") or "") if current.source == "primary" else ""
        if current.quality not in CURRENT_QUALITIES or not identity:
            return ""
        return hashlib.sha256(f"ouroboros chat preview scope\0{identity}".encode()).hexdigest()[:16]
    except Exception:  # an optional response fact never takes the interface down: no proof, so cold
        log.warning("the data profile scope could not be read; the builtin index opens cold", exc_info=True)
        return ""


def chat_preview_scope(drive_root: Any) -> str:
    """The saved chat preview's scope; the same digest as :func:`data_profile_scope`."""
    return data_profile_scope(drive_root)


def _generation_profile_scope(drive_root: Any) -> str:
    """This serving generation's ONE data-profile scope, decided once at admission
    (``ServedUI.apply``, after the data root is admitted) and frozen for the generation.

    The confirmed current initialization evidence is reused as the durable digest, so a normal
    same-profile restart serves the same scope and its pages, sockets and queued frames stay.
    When no identity can be durable (a fresh root, a resetting door, an unreadable pair), a
    positive scope for THIS serving generation only is minted in memory: never written to a
    cache or file, never inferred from an old identity, and never changed after boot while
    sockets live. A digest, never a secret and never auth; no unproven value is promoted to a
    match. Read once per generation — never per index request, socket or frame (#3294).
    """
    if not drive_root:
        return ""
    return data_profile_scope(drive_root) or secrets.token_hex(8)


def _core_owned(html: str, facts: str = "") -> str:
    """Stamp the ownership marker and the response's other ``facts`` first in ``<head>`` (browsers hoist a leading meta there)."""
    if "<head>" in html:
        return html.replace("<head>", "<head>" + UI_OWNER_MARKER + facts, 1)
    return UI_OWNER_MARKER + facts + html


def make_index_page(web_dir: pathlib.Path, head=None, versions: ProgramVersions | None = None):
    """The builtin index: core-owned, so marked and never cached across a selection change.
    ``head(request)`` names the response's further leading metas (the appearance and saved-preview scopes).
    ``versions`` names its program files by their content, and the page is then compressed; a Telegram Mini
    App's bridge must say it keeps versioned files (an older or locally edited copy would store none)."""
    async def index_page(_request) -> HTMLResponse:
        index = web_dir / "index.html"
        if index.exists():
            html = index.read_bytes().decode("utf-8")  # the checkout's exact bytes, line endings included
            telegram = _request.headers.get(TELEGRAM_MINIAPP_HEADER) == "1"
            if telegram:
                # The authenticated sidecar proxy already stamps this presentation
                # hint. Bootstrap navigates to this document, so it needs its own SDK.
                html = html.replace("<html", '<html data-ouroboros-host="telegram"', 1)
                html = html.replace("<head>", '<head><script async src="https://telegram.org/js/telegram-web-app.js"></script>', 1)
            if versions is not None:
                gzip_page(_request)  # every bridge relays compressed bodies raw
                if not telegram or _request.headers.get(TELEGRAM_STATIC_VERSIONS_HEADER) == "1":
                    try:
                        html = await versions.index(html)
                    except Exception:  # an optional response fact never takes the interface down
                        log.warning("the builtin index's program versions could not be read; it is served without them",
                                    exc_info=True)
            return HTMLResponse(_core_owned(html, head(_request) if head else ""), headers=_NO_STORE)
        return HTMLResponse("<html><body><h1>Ouroboros — web/ not found</h1></body></html>", status_code=404)

    return index_page


class UiSelection(NamedTuple):
    """One generation's applied main interface: what ``/`` and ``/static`` serve."""

    source: str  # "builtin" | "directory" | "none"
    root: pathlib.Path | None = None  # the served tree; None when no main interface is served
    error: str = ""  # why a requested directory was not applied (the builtin interface serves)

    def state(self) -> dict[str, str]:
        """``StateResponse.served_ui`` but the builtin revision: the applied source, not the request or a digest."""
        return {"source": self.source, **({"error": self.error} if self.error else {})}


def _same_or_inside(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(root)
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def select_ui(value: Any, builtin_dir: pathlib.Path, *, protected: tuple[pathlib.Path, ...] = ()) -> UiSelection:
    """Resolve one ``OUROBOROS_UI_DIR`` value to the interface that is actually served.

    An explicit ``none`` is honored as given. A directory that cannot serve, or whose
    publication would expose the core's own data or source tree, leaves the builtin
    interface in place with the reason; a directory that physically is the builtin
    tree is the builtin interface. The directory itself is trusted, not sandboxed.
    """
    text = str(value or "").strip()
    builtin = UiSelection("builtin", builtin_dir)
    if not text:
        return builtin
    if text.lower() == "none":
        return UiSelection("none")

    def refused(reason: str) -> UiSelection:
        return builtin._replace(error=f"{UI_DIR_SETTING} {text!r} was not applied: {reason}")

    path = pathlib.Path(text).expanduser()
    if not path.is_absolute():
        return refused("expected an absolute directory, 'none' or an empty value")
    try:
        root = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        return refused(f"the directory cannot be resolved ({type(exc).__name__})")
    if not root.is_dir():
        return refused(f"{root} is not a directory")
    try:
        if os.path.samefile(root, builtin_dir):
            return builtin
    except OSError:
        pass
    if not (root / "index.html").is_file():
        return refused(f"{root} has no index.html")
    for owned in protected:
        if _same_or_inside(owned, root):
            return refused(f"{root} contains the core's own tree {owned}, which /static would publish")
    return UiSelection("directory", root)


def public_ui_config(environ: Mapping[str, str]) -> dict[str, str]:
    """``{NAME: value}`` for each ``OUROBOROS_UI_PUBLIC_<NAME>`` variable of ``environ``.

    The exact prefix is removed once; the rest of the name and the whole value stay as given,
    empty values included, and the bare prefix names nothing. Every user of the interface reads
    the result, so a secret never belongs there."""
    cut = len(UI_PUBLIC_PREFIX)
    return {name[cut:]: value for name, value in environ.items() if name.startswith(UI_PUBLIC_PREFIX) and name[cut:]}


def _public_config_snapshot(environ: Mapping[str, str] | None) -> Mapping[str, str]:
    """One generation's ``public_ui_config``, read once from ``environ`` (the process environment by default)."""
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK

    with SETTINGS_ENV_LOCK:  # one consistent copy, never one torn by a settings projection
        source = dict(os.environ if environ is None else environ)
    return MappingProxyType(public_ui_config(source))


class _Generation(NamedTuple):
    selection: UiSelection
    static: Any  # the ASGI app serving /static, None without a main interface
    auth_static: Any = None  # the selected directory's intentionally public auth/ bundle
    drive_root: Any = None  # whose installation identity names the appearance scope
    profile_scope: str = ""  # this generation's frozen data-profile scope (_generation_profile_scope)
    public_config: Mapping[str, str] = MappingProxyType({})  # read-only; never in ``selection.state()`` or a log


class ServedUI:
    """The main interface of this server generation, served at ``/`` and ``/static``.

    Routes are built at import with the builtin selection; the lifespan applies the
    saved choice once. One immutable generation record answers serving, the builtin
    marker and ``StateResponse.served_ui`` together, so they never disagree.
    """

    def __init__(self, repo_dir: pathlib.Path):
        self.repo_dir = pathlib.Path(repo_dir)
        self.builtin_dir = resolve_web_dir(self.repo_dir)
        self.builtin_dir.mkdir(parents=True, exist_ok=True)
        self._builtin_static = NoCacheStaticFiles(directory=str(self.builtin_dir), cache_control=BUILTIN_STATIC_CACHE)
        versions = ProgramVersions(self.builtin_dir)  # /static and the index; /onboarding/static revalidates
        self._builtin_main = NoCacheStaticFiles(directory=str(self.builtin_dir), cache_control=BUILTIN_STATIC_CACHE,
                                                versions=versions)
        self._builtin_page = make_index_page(
            self.builtin_dir,
            head=lambda request: self.appearance_meta(request.headers) + self.chat_preview_meta(), versions=versions)
        self._current = _Generation(UiSelection("builtin", self.builtin_dir), self._builtin_main)

    @property
    def selection(self) -> UiSelection:
        return self._current.selection

    def serving_profile_scope(self) -> str:
        """This serving generation's frozen data-profile scope; ``""`` only before ``apply`` on a rootless app."""
        return self._current.profile_scope

    def public_config(self) -> dict[str, str]:
        """A copy of this generation's public interface configuration; empty before ``apply``."""
        return dict(self._current.public_config)

    def appearance_meta(self, headers: Mapping[str, str]) -> str:
        """The appearance scope's meta for a builtin entry page (``/``, ``/onboarding``, the network login form), else ``""``.

        Offered only while this generation serves the builtin interface, so every page of one origin keeps the
        choice in one place, and never to the Telegram Mini App: its proxy origin does not move with the port, and
        its connecting page reads that origin's own store."""
        current = self._current
        if current.selection.source != "builtin" or headers.get(TELEGRAM_MINIAPP_HEADER) == "1":
            return ""
        scope = appearance_scope(current.drive_root)
        return f'<meta name="{APPEARANCE_SCOPE_META}" content="{scope}">' if scope else ""

    # The interface's own file trees, the only stored files ``GzipText`` compresses.
    STATIC_PREFIXES = ("/onboarding/static", "/static")

    def chat_preview_meta(self) -> str:
        """The builtin index's saved-preview scope, else ``""``.

        Only the chat document needs it, so ``/onboarding`` and the network login form keep the
        appearance fact alone. The scope is this generation's ONE frozen value, decided at admission
        and never re-read per request, so the index, the socket bootstrap and the history response
        all name the same digest; a rootless app that never applied a generation proves none.
        """
        current = self._current
        if current.selection.source != "builtin":
            return ""
        scope = current.profile_scope
        return f'<meta name="{CHAT_PREVIEW_SCOPE_META}" content="{scope}">' if scope else ""

    def mounts(self) -> list[Mount]:
        """Public selected login assets, builtin recovery resources, then selected main assets."""
        onboarding, main = self.STATIC_PREFIXES
        return [
            Mount("/auth", app=self.auth_assets, name="auth_assets"),
            Mount(onboarding, app=self._builtin_static, name="onboarding_static"),
            Mount(main, app=self.static, name="static"),
        ]

    def apply(self, app: Any, settings: Mapping[str, Any], *, environ: Mapping[str, str] | None = None) -> UiSelection:
        """Apply this generation's saved or environment choice and attach it to ``app.state``.

        The public interface configuration is read here as well, once and whatever the selection:
        from ``environ``, by default the process environment after the settings projection."""
        from ouroboros.config import SETTINGS_PATH
        from ouroboros.server_process import record_applied_restart_settings

        requested = str(settings.get(UI_DIR_SETTING) or "")
        drive_root = getattr(getattr(app, "state", None), "drive_root", None)
        profile_scope = _generation_profile_scope(drive_root)  # once per generation, at admission
        public_config = _public_config_snapshot(environ)
        try:
            owned = (drive_root, self.repo_dir, pathlib.Path(SETTINGS_PATH).parent)  # data, source, credentials
            protected = tuple(pathlib.Path(p).resolve() for p in owned if p)
            selection = select_ui(requested, self.builtin_dir, protected=protected)
            static = None
            auth_static = None
            if selection.source == "builtin":
                static = self._builtin_main
            elif selection.source == "directory":
                static = NoCacheStaticFiles(directory=str(selection.root))
                auth_static = NoCacheStaticFiles(directory=str(selection.root / "auth"), check_dir=False)
        except Exception as exc:  # the core, its API and its controls start whatever the selection
            selection = UiSelection("builtin", self.builtin_dir,
                                    f"{UI_DIR_SETTING} {requested!r} was not applied: {type(exc).__name__}: {exc}")
            static = self._builtin_main
            auth_static = None
        self._current = _Generation(selection, static, auth_static, drive_root, profile_scope, public_config)
        app.state.served_ui = self
        record_applied_restart_settings({UI_DIR_SETTING: requested})
        if selection.error:
            log.error("%s; serving the builtin interface", selection.error)
        else:
            log.info("Main interface: %s%s", selection.source,
                     f" ({selection.root})" if selection.source == "directory" else "")
        return selection

    def custom_page(self, relative_path: str) -> str | None:
        """Read an optional whole page from the applied directory, never from saved intent.

        The two callers name onboarding.html or auth/index.html. Read before sending
        headers so a known read failure can still choose a complete builtin page.
        Missing is ordinary; unreadable or invalid UTF-8 is a diagnosed fallback.
        """
        selection = self._current.selection
        if selection.source != "directory":
            return None
        path = selection.root / relative_path
        try:
            return path.read_bytes().decode("utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError) as exc:
            log.warning("Could not read selected interface page %s; using builtin: %s", path, exc)
            return None

    async def auth_assets(self, scope, receive, send):
        """Serve only the selected login bundle; login/logout are reserved for the auth gate."""
        current = self._current
        app = current.auth_static
        if app is None or not (current.selection.root / "auth").is_dir():
            app = PlainTextResponse("Not Found", status_code=404)
        await app(scope, receive, send)

    async def index_page(self, request):
        current = self._current
        if current.selection.source == "builtin":
            return await self._builtin_page(request)
        if current.selection.source == "directory":
            index = current.selection.root / "index.html"
            if index.is_file():
                return FileResponse(str(index), media_type="text/html", headers=_NO_STORE)
            return HTMLResponse("<html><body><h1>The selected interface has no index.html</h1></body></html>",
                                status_code=404, headers=_NO_STORE)
        return HTMLResponse(_NO_MAIN_UI_PAGE, status_code=404, headers=_NO_STORE)

    async def static(self, scope, receive, send):
        app = self._current.static
        if app is None:
            app = PlainTextResponse("Not Found", status_code=404)
        await app(scope, receive, send)


async def api_ui_config(request) -> Response:
    """``GET /api/ui/config``: the snapshot ``ServedUI.apply`` took (``UiPublicConfigResponse``), ``{}`` before one.

    The request selects nothing, its query included, and nothing is written. The standard serializer
    escapes every non-ASCII character, so a host's name or value that is not valid Unicode (a lone
    surrogate) arrives exactly instead of failing the answer."""
    served_ui = getattr(getattr(getattr(request, "app", None), "state", None), "served_ui", None)
    values = served_ui.public_config() if served_ui is not None else {}
    return Response(json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode("ascii"),
                    media_type="application/json", headers=_NO_STORE)
