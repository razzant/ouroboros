"""Minimal auth gate for non-localhost browser/server access.

The gate holds a password only as its digest, the one a session is signed over, and keeps the last answer it heard in
``state/network_password.digest``. Settings that cannot be read are no answer, so that last one stays in force.

The gate runs on the ASGI loop for every HTTP and WebSocket scope, so nothing it does there waits for the disk: a
password in the environment needs no read at all, a settings read, the first read or creation of the session key
and the rendering of a sign-in page (a selected interface's own page, or the builtin form with its inlined assets
and the installation's appearance scope) run on the gate's own reader thread (``_SettingsReader``), and each
scope's fresh resolution takes effect in order (``NetworkAuthGate._resolve``). While such a read waits, open
sockets, heartbeats and Panic go on.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import functools
import hashlib
import hmac
import html
import ipaddress
import logging
import os
import pathlib
import queue
import re
import secrets
import threading
import time
import weakref
from http.cookies import SimpleCookie
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlencode

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ouroboros.browser_boundary import CROSS_ORIGIN_CODE, browser_request_refused
from ouroboros.secret_masking import strip_masked_secrets
from ouroboros.settings_integrity import NETWORK_PASSWORD_KEY, read_settings_json_strict
from ouroboros.standalone_page import themed_page
from ouroboros.utils import write_owner_only_bytes

if TYPE_CHECKING:
    from ouroboros.server_web import ServedUI

log = logging.getLogger(__name__)

AUTH_COOKIE_NAME = "ouroboros_auth"
# The widget frame bridge is static host code a route page loads from its opaque frame, which carries no session.
_PUBLIC_HTTP_PATHS = {"/api/health", "/auth/login", "/auth/logout", "/api/widget-bridge.js", "/auth/mcp-client.json"}
_NO_STORE = {"Cache-Control": "no-store"}


def resolve_network_password(env_value: str | None, settings_loader) -> str:
    """The resolution order, pure: a non-blank environment value wins, else the settings value, else the empty
    password. A loader that cannot read its document raises: that is no answer, never "no password"."""
    return (env_value or "").strip() or str(settings_loader().get(NETWORK_PASSWORD_KEY, "") or "").strip()


def _saved_password() -> dict:
    """The one key the gate asks of the settings document, read alone: without a password this runs for every request.
    A present document that cannot be read raises ``SettingsDocumentUnknown``."""
    from ouroboros import config

    saved = read_settings_json_strict(config.SETTINGS_PATH, behind_writer=True) or {}
    return strip_masked_secrets({NETWORK_PASSWORD_KEY: saved.get(NETWORK_PASSWORD_KEY)},
                                known_setting_keys=config.SETTINGS_DEFAULTS)


def get_configured_network_password() -> str:
    return resolve_network_password(os.environ.get(NETWORK_PASSWORD_KEY, ""), _saved_password)


def password_digest(password: str) -> str:
    """What the gate keeps and compares in a password's place, ``""`` for none."""
    return hashlib.sha256(f"ouroboros-auth\0{password}".encode("utf-8", "surrogatepass")).hexdigest() if password else ""


def _answer_path() -> pathlib.Path:
    from ouroboros import config as _cfg

    return pathlib.Path(_cfg.DATA_DIR) / "state" / "network_password.digest"


def _kept_answer() -> str | None:
    """The answer the gate last kept: a digest, ``""`` for no password, None where it cannot say. Before any was kept
    the session key is the only trace of an earlier version: it made one for a sign-in form that was sent, or for a
    browser that brought an old session, and none for a password only programs send."""
    path = _answer_path()
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None if path.with_name("auth_secret.key").exists() else ""
    except (OSError, ValueError):
        return None
    return "" if text == "none" else text if re.fullmatch(r"[0-9a-f]{64}", text) else None


def _keep_answer(digest: str) -> None:
    """``none`` is written too: what is not said here, the session key would say for it, and it may appear later."""
    path = _answer_path()
    try:
        if not path.exists() or _kept_answer() != digest:
            write_owner_only_bytes(path, f"{digest or 'none'}\n".encode())
    except OSError:
        log.warning("The network sign-in could not keep its last answer in %s", path, exc_info=True)


def password_in_force(heard: str | None = None, *, keep: bool = True,
                      inferred: bool = False) -> tuple[str | None, Exception | None]:
    """The digest a visitor from the network must prove, ``""`` where there is no password, None where nothing says; and
    the failure where the settings were not read for it. An answer that was read is kept where it is not the one
    ``heard``, or where that one was ``inferred`` while the settings could not be read.

    While the settings cannot be read the last answer decides, the one this server ``heard`` or an earlier one kept:
    who is signed in stays in, the same password signs in, an install that had none keeps its open door. None is the
    first start of this version where a password was in use."""
    try:
        digest = password_digest(get_configured_network_password())
    except Exception as exc:
        return (_kept_answer() if heard is None else heard), exc
    if keep and (inferred or digest != heard):
        _keep_answer(digest)
    return digest, None


def _say_unread(failure: Exception) -> None:
    log.warning("The settings could not be read: sign-in from the network goes by what was known before", exc_info=failure)


# Said on the sign-in page and at the start of a server that knows of a password and not which.
SIGN_IN_CLOSED = ("Ouroboros could not read its settings, so nobody can sign in from the network. Repair or restore "
                  "settings.json in its data folder, or start Ouroboros with OUROBOROS_NETWORK_PASSWORD set.")


class _SettingsReader:
    """The gate's own reader thread: the settings document and the session key are read (or the key created) and the
    sign-in pages rendered here, one at a time in the order asked, never on the ASGI loop and never behind the loop's
    shared handler pool. One daemon thread per process, started by the first read: an interpreter exit never waits
    for it."""

    def __init__(self) -> None:
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, read) -> concurrent.futures.Future:
        """Queue ``read``; RuntimeError when no thread can start (an exhausted process, an interpreter stopping)."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        with self._lock:
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="auth-gate-reader", daemon=True)
                thread.start()
                self._thread = thread
        self._jobs.put((future, read))
        return future

    def _run(self) -> None:
        while True:
            future, read = self._jobs.get()
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(read())
                except BaseException as exc:  # one read's failure is its caller's; the reader goes on
                    future.set_exception(exc)


_READER = _SettingsReader()


async def _off_loop(read):
    """``read()`` on the gate's reader thread; where no thread can start, on the loop as it always was."""
    try:
        future = _READER.submit(read)
    except RuntimeError:
        return read()
    return await asyncio.wrap_future(future)


def is_loopback_host(host: str | None) -> bool:
    text = (host or "").strip().lower()
    if not text:
        return False
    # Normalize bracketed IPv6 literals (e.g. "[::1]" → "::1") so ipaddress can parse them.
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if text in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(text.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


# The neighbour door (``GET /api/recall``, ``gateway/recall.py``) serves a program on this computer only: the
# accepted connection's own peer is a numeric loopback address and nothing relayed the request. The peer is read
# from the raw scope before uvicorn's proxy-header processing can rewrite the client (``recall_serving_app``).
RECALL_PATH = "/api/recall"
RECALL_PEER = "ouroboros.recall_peer"  # scope key: True only when ``recall_serving_app`` admitted the raw peer
RECALL_CLOSED = {"error": "GET /api/recall serves only a program on this computer: a direct connection from a "
                          "loopback address without Forwarded, X-Forwarded-* or X-Real-IP headers.",
                 "code": "recall_peer_closed"}


def recall_peer_admitted(scope: Scope) -> bool:
    """True when the scope's transport peer is a numeric IPv4 or IPv6 loopback address (an IPv4-mapped literal
    by its mapped address; a name such as ``localhost`` is not a peer) and no forwarding header is present: a
    reverse proxy or tunnel on this computer relays someone else, it is not a local tool."""
    client = scope.get("client")
    try:
        address = ipaddress.ip_address(str(client[0]) if client else "")
    except ValueError:
        return False
    if not (getattr(address, "ipv4_mapped", None) or address).is_loopback:
        return False
    names = [bytes(name).lower() for name, _value in scope.get("headers") or []]
    return not any(name in (b"forwarded", b"x-real-ip") or name.startswith(b"x-forwarded-") for name in names)


class _RecallPeerGate:
    """Outermost: records the raw peer's admission for the door and closes a door request it does not admit,
    before any parsing, gate or handler; every other request passes unchanged to ``app``."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            scope[RECALL_PEER] = recall_peer_admitted(scope)
            if not scope[RECALL_PEER] and (scope.get("path") or "").rstrip("/") == RECALL_PATH:
                await JSONResponse(RECALL_CLOSED, status_code=403, headers=_NO_STORE)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def recall_serving_app(app: ASGIApp) -> dict:
    """The ``uvicorn.Config`` arguments that serve ``app``: uvicorn's own proxy-header middleware moves inside the
    recall peer gate, with the trusted addresses uvicorn would use (``FORWARDED_ALLOW_IPS``, else 127.0.0.1), so
    every other route keeps its forwarded scheme and client."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    trusted = os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1")
    return {"app": _RecallPeerGate(ProxyHeadersMiddleware(app, trusted_hosts=trusted)), "proxy_headers": False}


def validate_network_auth_configuration(bind_host: str) -> str | None:
    return None


def get_network_auth_startup_warning(bind_host: str, *, shown: bool = False) -> str | None:
    """Asked at every start, so the answer is kept before anybody visits. ``shown``: Settings only shows it again."""
    if is_loopback_host(bind_host):
        return None
    digest, unread = password_in_force(keep=not shown)
    if unread is not None and not shown:
        _say_unread(unread)
    if digest:
        return None
    if digest is None:
        return SIGN_IN_CLOSED
    if unread is not None:
        return ("Ouroboros could not read its settings and has no record of a network password, so anybody who can reach "
                "this server can open it without one until the settings are read.")
    return (
        "Server is binding to a non-loopback host without OUROBOROS_NETWORK_PASSWORD. "
        "Access will stay open to the network until a password is configured."
    )


def _headers_map(scope: Scope) -> dict[str, str]:
    return {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in scope.get("headers", [])
    }


# Sessions expire; a leaked cookie is no longer a permanent credential.
_AUTH_SESSION_TTL_SEC = 30 * 24 * 3600
_auth_secret_cache: bytes | None = None
_auth_secret_lock = threading.Lock()


def _auth_secret() -> bytes:
    """Server-side random HMAC key, persisted across restarts (0600).

    The old cookie was a bare ``sha256(password)`` — deterministic, never
    expiring, and forgeable by anyone who ever saw it. Sessions are now
    HMAC-signed with this key, so they cannot be minted without server state
    and they die with the key file (one re-login after key loss is accepted).
    Concurrent first uses read or create ONE key; the gate brings it into
    memory off the ASGI loop (``_session_key``) before a scope needs it.
    """
    global _auth_secret_cache
    if _auth_secret_cache:
        return _auth_secret_cache
    with _auth_secret_lock:
        if _auth_secret_cache:
            return _auth_secret_cache
        try:
            from ouroboros import config as _cfg

            path = pathlib.Path(_cfg.DATA_DIR) / "state" / "auth_secret.key"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                text = path.read_text(encoding="utf-8").strip()
                if text:
                    _auth_secret_cache = bytes.fromhex(text)
                    return _auth_secret_cache
            secret = secrets.token_hex(32)
            path.write_text(secret + "\n", encoding="utf-8")
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            _auth_secret_cache = bytes.fromhex(secret)
        except Exception:
            # No durable key (read-only data dir): fall back to a process-lifetime
            # key — sessions survive within the run and re-login after restart.
            _auth_secret_cache = secrets.token_bytes(32)
        return _auth_secret_cache


async def _session_key() -> None:
    """Before a cookie is verified or a session minted: a key not yet in memory is read or created off the loop.
    A scope without a cookie that could be a session (``_cookie_issued``) or a login never touches it."""
    if not _auth_secret_cache:
        await _off_loop(_auth_secret)


def _session_value(digest: str, issued_at: int | None = None) -> str:
    issued = int(issued_at if issued_at is not None else time.time())
    signature = hmac.new(
        _auth_secret(), f"{issued}\0{digest}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"{issued}.{signature}"


def _cookie_issued(cookie_val: str) -> int | None:
    """When a cookie whose shape and age could make it a session was issued, else None: the half of the check
    that needs no key, so a malformed, expired or future cookie is refused without one."""
    issued_text, sep, _signature = (cookie_val or "").partition(".")
    if not sep:
        return None
    try:
        issued = int(issued_text)
    except (TypeError, ValueError):
        return None
    now = time.time()
    if issued > now + 300 or now - issued > _AUTH_SESSION_TTL_SEC:
        return None
    return issued


def _cookie_session_valid(cookie_val: str, digest: str | None) -> bool:
    issued = _cookie_issued(cookie_val)
    return bool(digest) and issued is not None and hmac.compare_digest(
        cookie_val.encode("utf-8", "replace"), _session_value(digest, issued).encode())


def _proves(candidate: str, digest: str | None) -> bool:
    return bool(candidate and digest) and hmac.compare_digest(password_digest(candidate), digest)


def _cookie_value(scope: Scope, cookie_name: str) -> str:
    cookie_header = _headers_map(scope).get("cookie", "")
    if not cookie_header:
        return ""
    jar = SimpleCookie()
    jar.load(cookie_header)
    morsel = jar.get(cookie_name)
    return morsel.value if morsel else ""


def _typed(value: str) -> str:
    """A header's text as its sender wrote it: the bytes read as latin-1 are UTF-8 wherever they can be."""
    try:
        return value.encode("latin-1").decode("utf-8")
    except ValueError:
        return value


def _candidate_password(scope: Scope) -> str:
    headers = _headers_map(scope)
    direct = _typed(headers.get("x-ouroboros-password", "")).strip()
    if direct:
        return direct

    auth = _typed(headers.get("authorization", "")).strip()
    if not auth:
        return ""
    scheme, _, rest = auth.partition(" ")
    if scheme.lower() == "bearer":
        return rest.strip()
    if scheme.lower() == "basic":
        try:
            decoded = base64.b64decode(rest).decode("utf-8")
        except Exception:
            return ""
        _, _, password = decoded.partition(":")
        return password if password else decoded
    return ""


def _is_authenticated(scope: Scope, digest: str | None) -> bool:
    cookie_val = _cookie_value(scope, AUTH_COOKIE_NAME)
    return bool(cookie_val) and _cookie_session_valid(cookie_val, digest) or _proves(_candidate_password(scope), digest)


def _scope_client_host(scope: Scope) -> str | None:
    client = scope.get("client")
    if not client:
        return None
    return client[0]


def _request_wants_html(scope: Scope) -> bool:
    if scope.get("method", "GET").upper() != "GET":
        return False
    headers = _headers_map(scope)
    accept = headers.get("accept", "")
    path = scope.get("path", "")
    return path == "/" or "text/html" in accept


def _build_next_url(scope: Scope) -> str:
    raw_path = scope.get("path", "/") or "/"
    query_string = scope.get("query_string", b"")
    if not query_string:
        return raw_path
    return f"{raw_path}?{query_string.decode('latin-1')}"


def _sanitize_next_url(value: str) -> str:
    """The same-origin path a login returns to, else ``/``. A separately hosted interface sends
    its own page here; browsers read a backslash as a slash and drop tabs and newlines, so
    ``/\\host`` or ``/<TAB>/host`` would otherwise leave the origin once the session exists."""
    text = (value or "").strip()
    if not text.startswith("/") or text.startswith("//") or "\\" in text:
        return "/"
    if any(ch in text for ch in ('"', "'", "<", ">")) or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return "/"
    return text


# The form's own layout on the interface's tokens; each has a system-colour fallback (standalone_page).
_LOGIN_CSS = """
body { margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
  background: var(--bg-primary, Canvas); color: var(--text-primary, CanvasText); font-family: var(--font-sans, system-ui); }
.gate { box-sizing: border-box; width: min(360px, calc(100% - 32px)); padding: 24px; border-radius: var(--radius-object);
  background: var(--surface-object); box-shadow: var(--elev-rest); }
.gate h1 { margin: 0 0 8px; font-size: var(--type-page, 24px); font-weight: 600; line-height: var(--line-title); }
.gate p { margin: 0 0 16px; color: var(--text-secondary); font-size: var(--type-body); line-height: var(--line-body); }
.gate label { color: var(--text-primary); font-size: var(--type-body); }
.gate .btn { width: 100%; margin-top: 16px; text-decoration: none; }
.gate .gate-error { margin: 12px 0 0; color: var(--status-error-fg); }
"""


def _builtin_web_dir(served_ui: ServedUI | None) -> pathlib.Path:
    """The builtin interface tree, whatever ``OUROBOROS_UI_DIR`` selects: the builtin form wears only its files."""
    if served_ui is not None:
        return served_ui.builtin_dir
    from ouroboros.server_web import resolve_web_dir

    return resolve_web_dir(pathlib.Path(__file__).resolve().parents[1])


# Every sign-out (GET or POST /auth/logout) and every ended or refused session reaches the builtin form before the
# interface can run again: it takes this browser's saved conversation text, every key of web/modules/chat_preview.js
# PREVIEW_FAMILY (its record PREVIEW_KEY first, as that module's own eraser does), and nothing else the browser keeps.
# A selected interface's own sign-in page owns its storage.
_END_OF_SESSION_SCRIPT = ('try{var s=localStorage,k=[],i;s.removeItem("ouroboros.chat-preview.v1");'
                          'for(i=s.length;i--;)k.push(s.key(i));'
                          'for(i=k.length;i--;)if(String(k[i]).indexOf("ouroboros.chat-preview.")===0)s.removeItem(k[i])}'
                          'catch(e){}')


def _login_page(next_url: str, error: str = "", web_dir: pathlib.Path | None = None, head: str = "") -> str:
    """The builtin form. It answers before any asset behind the gate may load, so it inlines the builtin
    appearance owner and tokens: this browser's saved Light / Dark / System choice, else the device's. While no
    password could be checked (``SIGN_IN_CLOSED``) it says so in the form's place, with a way to ask again."""
    safe_next = html.escape(_sanitize_next_url(next_url), quote=True)
    error_html = f'\n  <p class="gate-error" role="alert">{html.escape(error)}</p>' if error else ""
    form = f"""<div class="gate">
  <h1>Ouroboros</h1>
  <p role="alert">{html.escape(error)}</p>
  <a class="btn btn-primary" href="{safe_next}">Try again</a>
</div>
<script>{_END_OF_SESSION_SCRIPT}</script>""" if error == SIGN_IN_CLOSED else f"""<form class="gate" method="post" action="/auth/login">
  <h1>Ouroboros</h1>
  <p>This server is exposed beyond localhost. Enter the network password to continue.</p>
  <input type="hidden" name="next" value="{safe_next}">
  <div class="ui-field">
    <label for="password">Password</label>
    <input id="password" class="ui-control" name="password" type="password" autofocus required>
  </div>
  <button type="submit" class="btn btn-primary">Unlock</button>{error_html}
</form>
<script>{_END_OF_SESSION_SCRIPT}</script>"""
    return themed_page(web_dir or _builtin_web_dir(None), "Ouroboros Login", form, _LOGIN_CSS, head)


def _sign_in_page(served_ui: ServedUI | None, headers, next_url: str, error: str = "", *,
                  selected: bool = True) -> tuple[str | None, str]:
    """On the gate's reader (``_off_loop``): the selected interface's own sign-in page when ``selected`` asks for it
    and one exists, else ``(None, form)``: the builtin form wearing the installation's appearance scope, which it
    names as the interface's own pages do. Every file and identity read for the page happens here."""
    page = served_ui.custom_page("auth/index.html") if selected and served_ui is not None else None
    if page is not None:
        return page, ""
    head = served_ui.appearance_meta(headers) if served_ui is not None else ""
    return None, _login_page(next_url, error, _builtin_web_dir(served_ui), head)


async def _handle_login(scope: Scope, receive: Receive, send: Send, digest: str | None,
                        served_ui: ServedUI | None = None) -> None:
    """``digest`` None: the page and every attempt say why nobody can sign in now."""
    request = Request(scope, receive)
    closed = SIGN_IN_CLOSED if digest is None else ""
    if request.method == "GET":
        page, form = await _off_loop(functools.partial(
            _sign_in_page, served_ui, request.headers, request.query_params.get("next", "/"), closed,
            selected=not closed and request.query_params.get("builtin") != "1"))  # only the builtin page says why
        await HTMLResponse(page if page is not None else form, headers=_NO_STORE)(scope, receive, send)
        return
    if request.method != "POST":
        response = JSONResponse({"error": "Method not allowed."}, status_code=405)
        await response(scope, receive, send)
        return

    content_type = request.headers.get("content-type", "")
    next_url = "/"
    submitted = ""
    is_json = "application/json" in content_type
    if is_json:
        payload = await request.json()
        submitted = str(payload.get("password", "") or "")
        next_url = _sanitize_next_url(str(payload.get("next", "/") or "/"))
    else:
        form = await request.form()
        submitted = str(form.get("password", "") or "")
        next_url = _sanitize_next_url(str(form.get("next", "/") or "/"))

    if not _proves(submitted, digest):
        error = closed or "Invalid password."
        if is_json:
            response = JSONResponse({"error": error}, status_code=401)
        else:
            _page, form = await _off_loop(functools.partial(_sign_in_page, served_ui, request.headers, next_url,
                                                             error, selected=False))
            response = HTMLResponse(form, status_code=401, headers=_NO_STORE)
        await response(scope, receive, send)
        return

    if is_json:
        response = JSONResponse({"ok": True, "next": next_url}, status_code=200)
    else:
        response = RedirectResponse(next_url, status_code=303)
    # Secure only when actually served over TLS: setting it on plain-http LAN
    # would make the browser drop the cookie and lock the user in a login loop.
    response.set_cookie(
        AUTH_COOKIE_NAME,
        _session_value(digest),
        max_age=_AUTH_SESSION_TTL_SEC,
        httponly=True,
        samesite="lax",
        secure=str(scope.get("scheme") or "").lower() in {"https", "wss"},
    )
    await response(scope, receive, send)


async def _handle_logout(scope: Scope, receive: Receive, send: Send) -> None:
    next_url = "/"
    if scope.get("method", "GET").upper() == "POST":
        request = Request(scope, receive)
        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            payload = await request.json()
            next_url = _sanitize_next_url(str(payload.get("next", "/") or "/"))
        else:
            form = await request.form()
            next_url = _sanitize_next_url(str(form.get("next", "/") or "/"))
    else:
        params = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        next_url = _sanitize_next_url((params.get("next") or ["/"])[0])

    response = RedirectResponse(next_url, status_code=303)
    response.delete_cookie(AUTH_COOKIE_NAME)
    await response(scope, receive, send)


def _peer_path() -> re.Pattern[str]:
    """A linked Ouroboros reaches its letter verbs and nothing else: create, status, its Stop's state-only read,
    result, cancel."""
    from ouroboros.gateway.peer_contracts import LETTER_ID_CHARS

    return re.compile(rf"/api/letters(?:/{LETTER_ID_CHARS}(?:/state|/result|/cancel)?)?")


_PEER_PATH = _peer_path()
_CHANNEL_PATH = "/api/letters/channel"
_INVITE_PATH = "/api/peer-links/introduce"
# On the main HTTP port, a link or invitation header counts only on a direct connection from this computer,
# the raw-peer rule of the neighbour door (``recall_peer_admitted``); cross-machine links use the POSIX letters door.
_PEER_NOT_DIRECT = "letters and introductions are answered only over a direct connection from this computer"


def is_peer_letter_route(method: str, path: str, *, door_only: bool = False) -> bool:
    """Whether ``(method, path)`` is one of the link-authenticated peer letter routes.

    ``POST /api/letters/channel`` is admitted only on the dedicated letters door (``door_only=True``),
    never on the main port. ``GET``/``HEAD /api/letters/channel`` still address a letter whose id is ``channel``.
    """
    if path == _CHANNEL_PATH and method.upper() == "POST":
        return door_only
    return bool(_PEER_PATH.fullmatch(path))


# Which door a peer request came through (``scope[PEER_DOOR_KEY]``): the main port, the plain letters door (POSIX
# socket or Windows loopback port) or the v3 TLS door. A link is admitted only at the doors its row uses, by its
# (invitation version, transport, channel role); rows written before versions existed are a url link (1) or, as a
# channel without door certificates, a v2 one. Any other shape is admitted nowhere.
PEER_DOOR_KEY = "ouroboros_peer_door"
PEER_DOORS = ("main", "uds_plain", "uds_tls", "win_plain", "win_tls")
_ADMISSION = {(1, "url", ""): frozenset({"main"}),
              (2, "channel", "opener"): frozenset({"uds_plain", "win_plain"}),
              (2, "channel", "receiver"): frozenset({"uds_plain"}),
              (3, "channel", "opener"): frozenset({"uds_tls", "win_tls"}),
              (3, "channel", "receiver"): frozenset({"uds_tls", "win_tls"})}


def peer_admission(row: Any) -> tuple[int, str, str] | None:
    """The (version, transport, role) of a link row, or of the receiver row an invitation would create; ``None`` when
    no door admits that shape."""
    if not isinstance(row, dict):
        return None
    transport, role = row.get("transport") or "url", row.get("channel_role") or ""
    version = row.get("invite_version")
    certs = bool(row.get("peer_door_cert_sha256") or row.get("own_door_cert_sha256"))
    if version is None:
        version = 1 if transport == "url" else 0 if certs else 2
    elif type(version) is not int or (certs and version != 3):
        return None
    shape = (version, str(transport), str(role))
    return shape if shape in _ADMISSION else None


def peer_door_admits(admission: Any, door: str) -> bool:
    return isinstance(admission, tuple) and door in _ADMISSION.get(admission, ())


def _peer_refusal(code: str, status: int, detail: str = "") -> JSONResponse:
    return JSONResponse({"error": code, "refusal_code": code, **({"detail": detail} if detail else {})},
                        status_code=status, headers=_NO_STORE)


async def authenticate_peer_scope(
    scope: Scope,
    receive: Receive,
    send: Send,
    *,
    app: ASGIApp,
    root: pathlib.Path,
    require_direct: bool,
    door_only: bool,
    door: str = "",
) -> bool:
    """Shared peer authentication gate for both the main port and the dedicated letters doors.

    When ``door_only`` is True (dedicated Unix-socket letters door), there is NO owner branch: every
    request without a valid link key or invitation token, every WebSocket, and every non-letter path
    is refused regardless of network password or owner cookies. When ``door_only`` is False (main port),
    requests carrying neither peer header return False for the normal owner flow, and peer headers
    require a direct local connection (``require_direct``). ``door`` (one of ``PEER_DOORS``; by default the main
    port or the plain door) is stamped on the scope, and a link key counts only at a door its link uses.
    """
    from ouroboros import peer_link_store, peer_links

    door = door or ("main" if not door_only else "win_plain" if require_direct else "uds_plain")
    scope[PEER_DOOR_KEY] = door
    headers = _headers_map(scope)
    presented, invite = headers.get("x-ouroboros-link"), headers.get("x-ouroboros-invite")
    path = (scope.get("path") or "/").rstrip("/") or "/"
    method = str(scope.get("method") or "").upper()
    if scope["type"] == "websocket":
        if door_only or presented is not None or invite is not None:
            await send({"type": "websocket.close", "code": 4403})
            return True
        return False
    if presented is None and invite is None:
        if not door_only:
            return False
        if path == _INVITE_PATH and method == "POST":
            await _peer_refusal("invite_unknown", 401, "an invitation token is required")(scope, receive, send)
        elif is_peer_letter_route(method, path, door_only=door_only):
            await _peer_refusal("link_unknown", 401, "a link key is required")(scope, receive, send)
        else:
            await _peer_refusal("peer_route_forbidden", 403,
                                "this door accepts only peer letters and introductions")(scope, receive, send)
        return True
    if require_direct and not recall_peer_admitted(scope):
        await _peer_refusal("peer_route_forbidden", 403, _PEER_NOT_DIRECT)(scope, receive, send)
        return True
    if presented is None:
        if path != _INVITE_PATH or method != "POST":
            await _peer_refusal("peer_route_forbidden", 403)(scope, receive, send)
            return True
        scope["ouroboros_caller"] = {"kind": "invite", "door_only": bool(door_only), "door": door}
        await app(scope, receive, send)
        return True
    try:
        caller = await asyncio.to_thread(peer_links.authenticate, root, presented)
    except peer_link_store.PeerLinkError as exc:
        if method not in {"GET", "HEAD"}:
            from ouroboros.peer_letters import audit

            link_id = presented.strip().partition(".")[0][:64]
            await asyncio.to_thread(audit, root, "peer_letter_refused", refusal_code=exc.code, link_id=link_id,
                                    path=path)
        await _peer_refusal(exc.code, exc.status)(scope, receive, send)
        return True
    admitted = peer_door_admits(caller.get("admission"), door)
    if not admitted or not is_peer_letter_route(method, path, door_only=door_only):
        if method not in {"GET", "HEAD"}:  # a refused read leaves no row, as above
            from ouroboros.peer_letters import audit

            await asyncio.to_thread(audit, root, "peer_letter_refused", refusal_code="peer_route_forbidden",
                                    link_id=caller["link_id"], place_id=caller["place_id"], path=path)
        await _peer_refusal("peer_route_forbidden", 403, "" if admitted else "this link does not use this door")(
            scope, receive, send)
        return True
    scope["ouroboros_caller"] = caller
    await app(scope, receive, send)
    return True


class NetworkAuthGate:
    """Require a password for non-localhost access only when configured."""

    def _drive_root(self) -> pathlib.Path:
        app = self.app
        for _depth in range(4):  # the wrapped Starlette app keeps the drive root on its state (server.py)
            root = getattr(getattr(app, "state", None), "drive_root", None)
            if root is not None:
                return pathlib.Path(root)
            app = getattr(app, "app", None)
        from ouroboros import config as _cfg

        return pathlib.Path(_cfg.DATA_DIR)

    async def classify_caller(self, scope: Scope, receive: Receive, send: Send) -> bool:
        """Delegate peer-header requests to ``authenticate_peer_scope`` on a direct local connection."""
        return await authenticate_peer_scope(
            scope, receive, send, app=self.app, root=self._drive_root(),
            require_direct=True, door_only=False, door="main",
        )

    def __init__(self, app: ASGIApp, *, served_ui: ServedUI | None = None):
        from ouroboros.gateway.widget_assets import WidgetAssetLeases

        self.app = app
        self.served_ui = served_ui
        self.widget_assets = WidgetAssetLeases()
        self._order: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # event loop -> its resolution lock
        self._answer: str | None = None  # the last answer heard
        self._unread: Exception | None = None  # why it was not read this time; said once, when it begins

    async def _resolve(self) -> str | None:
        """The answer this scope is judged by (``password_in_force``), also the widget-asset epoch, resolved fresh
        for every scope.

        A non-blank environment value wins with no read (``resolve_network_password``), so nothing waits for it;
        the environment is read once, so the value that chose this path is the one applied (a settings save that
        clears it meanwhile cannot send a settings read onto the loop). Otherwise the settings document is read on
        the gate's reader thread while the loop goes on serving. One resolution at a time takes effect, in arrival
        order, under the serving loop's lock and together with the epoch it implies: an older read never lands
        after a newer one, so the lease epoch never goes back. The reader keeps a changed answer in the same order."""
        loop = asyncio.get_running_loop()
        lock = self._order.get(loop)
        if lock is None:
            lock = self._order[loop] = asyncio.Lock()
        async with lock:
            env = os.environ.get(NETWORK_PASSWORD_KEY, "").strip()
            if env:
                digest, unread = password_digest(env), None
                if digest != self._answer:
                    with contextlib.suppress(RuntimeError):  # no thread can start: the next change is kept instead
                        _READER.submit(functools.partial(_keep_answer, digest))
            else:
                digest, unread = await _off_loop(functools.partial(password_in_force, self._answer, inferred=self._unread is not None))
                if unread is not None and self._unread is None:
                    _say_unread(unread)
            self._answer, self._unread = digest, unread
            self.widget_assets.password_changed(digest or "")
        return digest

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        digest = await self._resolve()
        from ouroboros.gateway.widget_assets import (ASSET_PREFIX, RESOURCE_PREFIX, widget_asset_response,
                                                     widget_resource_response)

        scope["widget_asset_leases"] = self.widget_assets
        scope["widget_asset_epoch"] = digest or ""
        cookie = _cookie_value(scope, AUTH_COOKIE_NAME)
        if cookie and _cookie_issued(cookie) is not None:
            await _session_key()
        owner = cookie if cookie and _cookie_session_valid(cookie, digest) else _candidate_password(scope) or "local"
        scope["widget_asset_owner"] = hashlib.sha256(owner.encode()).hexdigest()
        active = digest != "" and not is_loopback_host(_scope_client_host(scope))
        path = scope.get("path", "") or "/"
        if scope["type"] == "http" and path == "/api/widgets/asset-leases":
            scope["widget_asset_admission"] = self.widget_assets.admit(scope["widget_asset_owner"])
        if scope["type"] == "http" and path.startswith(ASSET_PREFIX):
            response = await widget_asset_response(Request(scope, receive), self.widget_assets)
            await response(scope, receive, send)
            return
        if scope["type"] == "http" and path.startswith(RESOURCE_PREFIX):
            # The route lease is this request's whole authority: no session, boundary or password applies.
            await widget_resource_response(scope, receive, send, self.widget_assets, self.app)
            return
        # The browser boundary comes before every handler, the login form and the password check.
        if browser_request_refused(scope):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 4403})
            else:
                await JSONResponse({"error": "Requests from another site's page are not accepted.",
                                    "code": CROSS_ORIGIN_CODE}, status_code=403)(scope, receive, send)
            return
        if await self.classify_caller(scope, receive, send):
            return
        if scope["type"] == "http" and path in {"/auth/login", "/auth/logout"}:
            # These names belong to the gate even when it is inactive: a selected
            # asset named login/logout must not become a different operation.
            if not active:
                await PlainTextResponse("Not Found", status_code=404)(scope, receive, send)
            elif path == "/auth/login":
                if scope.get("method") == "POST":  # a right password mints a session
                    await _session_key()
                await _handle_login(scope, receive, send, digest, self.served_ui)
            else:
                self.widget_assets.revoke_owner(scope["widget_asset_owner"])
                await _handle_logout(scope, receive, send)
            return

        if not active:
            await self.app(scope, receive, send)
            return

        if scope["type"] == "http" and (path in _PUBLIC_HTTP_PATHS or (
                (path == "/auth" or path.startswith("/auth/")) and scope.get("method") in {"GET", "HEAD"})):
            await self.app(scope, receive, send)
            return

        if _is_authenticated(scope, digest):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401})
            return

        if _request_wants_html(scope):
            request = Request(scope)
            builtin_setup = path == "/onboarding" and request.query_params.get("builtin") == "1"
            next_url = _sanitize_next_url(_build_next_url(scope))
            custom, form = await _off_loop(functools.partial(
                _sign_in_page, self.served_ui, request.headers, next_url, SIGN_IN_CLOSED if digest is None else "",
                selected=digest is not None and not builtin_setup))
            if custom is not None:
                response = RedirectResponse("/auth/login?" + urlencode({"next": next_url}), status_code=303,
                                            headers=_NO_STORE)
            else:
                response = HTMLResponse(form, status_code=401, headers=_NO_STORE)
        else:
            response = JSONResponse({"error": SIGN_IN_CLOSED if digest is None else "Authentication required."},
                                    status_code=401)
        await response(scope, receive, send)
