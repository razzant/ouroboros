"""Gateway transport and wire projections for the terminal's ordinary room client.

The terminal uses an origin, never an HTTP or WebSocket redirect. A recorded local server uses the CLI's existing
binding checks; an explicitly named endpoint without that local proof must show the same profile in WS and history
before reconnect can reuse a view. None of these client observations is a server-side grant.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import mimetypes
import re
import ssl
import threading
import urllib.parse
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

SURFACE = {"ua": "Ouroboros terminal"}
HISTORY_QUOTA = {"n_human": 15, "n_progress": 12}
STORED = {"chat", "photo", "video", "document", "links", "quiz", "card"}
ATTACHMENTS = {"photo", "video", "document"}
OUTBOUND_MEDIA = ATTACHMENTS | {"links"}
ANSWERABLE = {"open", "expired_terminal"}
UPLOAD_PATH = "/api/chat/upload"
TERMINAL_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ud800-\udfff]")


def room_attachment_recipient(state: dict, room: Any) -> dict:
    """The already observed recipient of this room, as the common chat frame spells it.

    Absent room or older gateway: keep sending words and files without an original-recipient claim.
    The server compares this witness against its own choice at acceptance; it cannot select a route.
    """
    if room.project_id:
        saved = next((row for row in rows(state.get("projects")) if row.get("id") == room.project_id
                      and chat_id(row.get("chat_id")) == room.chat_id), None)
    else:
        saved = state.get("main_chat")
    if not isinstance(saved, dict):
        return {}
    choice = mapping(saved.get("model_choice"))
    if choice.get("kind") == "model":
        route, kind = choice, "model"
    elif not choice or choice.get("kind") == "main":
        route, kind = mapping(state.get("main_route")), "main"
    else:
        return {}
    model, local = route.get("model"), route.get("use_local") is True
    words = mapping(state.get("media_recipients"))
    witness = words.get(f"{model}|{int(local)}|{kind}")
    if not witness and not any(str(key).endswith(("|main", "|model")) for key in words):
        witness = words.get(f"{model}|{int(local)}")  # an older host types no word: its one word is the name's
    return {"model": model, "use_local": local, "witness": witness} if model and witness else {}


@dataclass(frozen=True)
class Upload:
    attachment: dict
    origin: str
    binding: dict | None


class WireError(RuntimeError):
    def __init__(self, message: str, status: int = 0, payload: dict | None = None):
        super().__init__(message)
        self.status = status
        self.payload = payload or {}


class WrongProfile(WireError):
    """No ordinary read can safely establish the selected profile on this socket."""


class Unbound(WireError):
    """The local installation has no verified address, distinct from a bound listener not serving yet."""


def endpoint(base_url: str) -> urllib.parse.SplitResult:
    """A session addresses an HTTP(S) origin, not a path, query or URL-embedded credential."""
    if TERMINAL_UNSAFE.search(base_url) or any(c.isspace() for c in base_url):
        raise ValueError("Give an HTTP or HTTPS server address without spaces or control characters.")
    parsed = urllib.parse.urlsplit(base_url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment or parsed.port == 0):
        raise ValueError("Give an HTTP or HTTPS server address without a path, query or credentials.")
    return parsed


def installed_owner_client() -> Any:
    """The live main binding of the configured installation, independent of any port hint."""
    from ouroboros import cli_local_http
    from ouroboros.cli import ConnectionCLIError

    binding = cli_local_http.main_binding()
    if binding.get("host") not in (cli_local_http.LOOPBACK, "0.0.0.0"):
        raise ConnectionCLIError("This installation's main server does not listen on IPv4 loopback.")
    return cli_local_http.LocalOwnerClient(binding)


def origin(value: str) -> str:
    try:
        if any(mark in value for mark in ("?", "#", "\\")):
            raise ValueError("not an origin")
        parts = endpoint(value)
    except ValueError:
        raise WireError("Use the server's HTTP(S) origin, without a path, credentials, query, or fragment.") from None
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def _refusal(status: int, body: Any, fallback: str) -> WireError:
    body = mapping(body)
    if status in (401, 403):
        return WireError("The server did not admit this client. Open that address in the app or browser to sign in.",
                         status, body)
    if 300 <= status < 400:
        return WireError("The server redirects this request. Use the correct server origin or open it in the browser.",
                         status)
    return WireError(str(body.get("message") or body.get("error") or fallback), status, body)


def _gateway_object(body: Any, status: int = 0) -> dict:
    if not isinstance(body, dict):
        raise WireError("The server did not return a gateway JSON object.", status)
    return body


def _object(response: Any) -> dict:
    status = response.status_code
    try:
        body = response.json()
    except ValueError:
        body = None
    if status >= 300:
        raise _refusal(status, body, f"HTTP {status}")
    return _gateway_object(body, status)


def assert_health(body: dict) -> None:
    if body.get("status") != "ok" or not isinstance(body.get("abi_version"), str) or not body["abi_version"]:
        raise WireError("This address did not identify itself as an Ouroboros gateway.")
    if mapping(body.get("boot")).get("phase") == "failed":
        raise WireError(f"Ouroboros did not finish starting: {mapping(body['boot']).get('error') or 'see the app'}")


_T = TypeVar("_T")


async def detachable_io(fn: Callable[..., _T], *args: Any) -> _T:
    """One synchronous binding/socket operation; it must not keep the editor process alive on detach."""
    work: Future[_T] = Future()

    def run() -> None:
        if work.set_running_or_notify_cancel():
            try:
                work.set_result(fn(*args))
            except BaseException as exc:
                work.set_exception(exc)

    threading.Thread(target=run, name="terminal-checked-io", daemon=True).start()
    return await asyncio.wrap_future(work)


class WriteNotStarted(asyncio.CancelledError):
    """The cancellation won the checked write handoff; no request was sent."""


async def detachable_write(fn: Callable[[Callable[[], None]], _T], unconfirmed: Callable[[], None]) -> _T:
    """Let cancellation win until the checked connection is about to write; after that a receipt may be lost."""
    handoff: Future[None] = Future()

    def before_send() -> None:
        if not handoff.set_running_or_notify_cancel():
            raise WireError("The terminal stopped waiting before this request was sent.")

    try:
        return await detachable_io(fn, before_send)
    except asyncio.CancelledError:
        if handoff.cancel():
            raise WriteNotStarted from None
        unconfirmed()
        raise


@contextlib.contextmanager
def _multipart(path: Path, url: str, allowed: Callable[[], bool]):
    """The blocking file and encoder stay together; only the transport consumes chunks."""
    import httpx

    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    with path.open("rb") as handle:
        request = httpx.Request("POST", url + UPLOAD_PATH, files={"file": (path.name, handle, mime)})

        def body() -> Iterator[bytes]:
            for chunk in request.stream:
                if not allowed():
                    raise WireError("Upload interrupted after the room connection changed")
                yield chunk

        yield mime, dict(request.headers), body()


class Gateway:
    """A single HTTP origin, its optional checked local binding, and the ordinary WebSocket."""

    def __init__(self, url: str, local: bool = False):
        self.base_url = origin(url)
        self.local = local
        self.tls = ssl.create_default_context()
        self.http: Any = None
        self.unconfirmed_writes = 0

    def _bound(self) -> Any:
        from ouroboros.cli import ConnectionCLIError
        from ouroboros.cli_local_http import LOOPBACK

        parts = urllib.parse.urlsplit(self.base_url)
        if parts.scheme != "http" or parts.hostname != LOOPBACK or parts.port is None:
            raise WireError("This address is not the recorded local installation.")
        try:
            client = installed_owner_client()
        except ConnectionCLIError as exc:
            raise Unbound(str(exc)) from exc
        if client.binding["port"] != parts.port:
            raise WrongProfile(f"This installation no longer owns the recorded address; it is now at {client.base_url}. "
                               "Exit and reopen the terminal using the new address or without a URL override.")
        return client

    @contextlib.contextmanager
    def _local_request(self, *, timeout: float, installation: bool = False):
        from ouroboros.cli import CLIError

        try:
            client = installed_owner_client() if installation else self._bound()
            client.timeout = timeout
            yield client
        except CLIError as exc:
            raise _refusal(getattr(exc, "status_code", 0), getattr(exc, "payload", None), str(exc)) from exc

    def request(self, method: str, path: str, body: Any = None, *, before_send: Callable[[], None] | None = None) -> dict:
        """The synchronous room chooser's existing ``client.request`` seam."""
        if self.local:
            with self._local_request(timeout=10 if method == "GET" else 30) as client:
                if before_send is not None:
                    client.before_send = before_send
                return _gateway_object(client.request(method, path, body))
        import httpx

        try:
            with httpx.Client(verify=self.tls, trust_env=False, follow_redirects=False) as client:
                return _object(client.request(method, self.base_url + path, json=body, timeout=10))
        except httpx.RequestError as exc:
            raise WireError(str(exc)) from exc

    async def __aenter__(self) -> Gateway:
        import httpx

        self.http = httpx.AsyncClient(verify=self.tls, trust_env=False, follow_redirects=False, timeout=10)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.http.aclose()

    async def call(self, method: str, path: str, body: Any = None) -> dict:
        read = method in ("GET", "HEAD", "OPTIONS")
        if self.local:
            if read:
                return await detachable_io(self.request, method, path, body)
            return await detachable_write(lambda check: self.request(method, path, body, before_send=check),
                                          self._write_unconfirmed)
        import httpx

        try:
            return _object(await self.http.request(method, self.base_url + path, json=body))
        except asyncio.CancelledError:
            if not read:
                self._write_unconfirmed()
            raise
        except httpx.RequestError as exc:
            raise WireError(str(exc)) from exc

    def _write_unconfirmed(self) -> None:
        self.unconfirmed_writes += 1

    def _upload_local(self, path: Path, url: str, allowed: Callable[[], bool]) -> tuple[dict, dict, str]:
        with self._local_request(timeout=30) as client:
            def check_origin() -> None:
                if client.base_url != url or not allowed():
                    raise WrongProfile("The room connection changed before upload.")

            check_origin()
            # Use httpx solely as a multipart encoder. The socket that actually writes the file
            # must pass the same accepted-peer check as every other local request.
            with _multipart(path, url, allowed) as (mime, headers, body):
                check_origin()
                client.before_send = check_origin
                row = client.request_body("POST", UPLOAD_PATH, body, headers)
                return _gateway_object(row), client.binding, mime

    async def _upload_explicit(self, path: Path, url: str, allowed: Callable[[], bool]) -> tuple[dict, str]:
        import httpx

        def parts():
            if not allowed():
                raise WrongProfile("The room connection changed before upload.")
            with _multipart(path, url, allowed) as (mime, headers, body):
                yield mime, headers
                yield from body

        stream, lock = parts(), threading.Lock()

        def take():
            with lock:
                return next(stream, None)

        def close():
            with lock:
                stream.close()

        async def content():
            while (chunk := await detachable_io(take)) is not None:
                if not allowed():
                    raise WireError("Upload interrupted after the room connection changed")
                yield chunk

        try:
            mime, headers = await detachable_io(take)
            if not allowed():
                raise WrongProfile("The room connection changed before upload.")
            return _object(await self.http.post(url + UPLOAD_PATH, timeout=30,
                                                headers=headers, content=content())), mime
        except httpx.RequestError as exc:
            raise WireError(str(exc)) from exc
        finally:
            # Cancel the network await immediately; don't join a file read or close on a stalled mount.
            threading.Thread(target=close, name="terminal-upload-close", daemon=True).start()

    async def upload(self, path: Path, allowed: Callable[[], bool]) -> Upload:
        url, binding = self.base_url, None
        waiting = True

        def still_allowed() -> bool:
            return waiting and self.base_url == url and allowed()

        try:
            if self.local:
                row, binding, mime = await detachable_io(self._upload_local, path, url, still_allowed)
            else:
                row, mime = await self._upload_explicit(path, url, still_allowed)
        finally:
            waiting = False
        if row.get("ok") is not True or not isinstance(row.get("filename"), str) or not row["filename"]:
            raise WireError("The server did not confirm a stored upload.")
        return Upload({"filename": row["filename"], "display_name": row.get("display_name") or path.name,
                       "mime": row.get("mime") or mime}, url, binding)

    async def delete_upload(self, upload: Upload, allowed: Callable[[], bool], *, timeout: float) -> dict:
        """One DELETE on the upload's origin, with the original local binding if available."""
        from httpx import RequestError

        body = {"filename": upload.attachment["filename"]}
        waiting = True

        def check_origin() -> None:
            if not waiting or self.base_url != upload.origin or not allowed():
                raise WrongProfile("The original server connection is no longer confirmed.")

        def delete_local() -> dict:
            check_origin()
            with self._local_request(timeout=timeout) as client:
                if client.base_url != upload.origin or client.binding != upload.binding:
                    raise WrongProfile("The local server binding changed after upload.")
                check_origin()
                client.before_send = check_origin
                return _gateway_object(client.request("DELETE", UPLOAD_PATH, body))

        try:
            if self.local:
                return await detachable_io(delete_local)
            check_origin()
            return _object(await self.http.request("DELETE", upload.origin + UPLOAD_PATH, json=body, timeout=timeout))
        except RequestError as exc:
            raise WireError(str(exc)) from exc
        finally:
            waiting = False

    @contextlib.asynccontextmanager
    async def socket(self):
        import socket

        from websockets.asyncio.client import connect

        class DirectConnect(connect):
            def process_redirect(self, exc):
                return exc  # the HTTP/WS origins must stay the same, even before the first frame

        parts = urllib.parse.urlsplit(self.base_url)
        secure = parts.scheme == "https"
        url = urllib.parse.urlunsplit(("wss" if secure else "ws", parts.netloc, "/ws", "", ""))
        options = {"ssl": self.tls} if secure else {}
        sock = None
        try:
            if self.local:
                from ouroboros.cli_local_http import check_accepted

                client = await detachable_io(self._bound)
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.setblocking(False)
                await asyncio.wait_for(asyncio.get_running_loop().sock_connect(sock, ("127.0.0.1", parts.port)), 5)
                await detachable_io(check_accepted, sock, client.binding)
                options["sock"] = sock
            # Chat media frames can contain originals larger than websockets' 1 MiB default.
            async with DirectConnect(url, proxy=None, open_timeout=8, close_timeout=1, max_size=None, **options) as ws:
                yield ws
        finally:
            if sock is not None:
                sock.close()

    async def panic(self, ws: Any, *, installation: bool = False) -> bool | None:
        """Choose one lane before attempting Panic; never retry a socket send via HTTP.

        ``None`` means this socket's independent receive loop may still receive a receipt. An implicit cold
        launch can use the current installation binding before the session has pinned its origin.
        """
        from websockets.protocol import State

        command = {"cmd": "/panic", "client_surface": SURFACE}

        async def send_on_socket() -> bool:
            if ws.state is not State.OPEN or ws.transport.get_write_buffer_size() > 0:
                return False
            await ws.send(json.dumps({"type": "command", **command}))
            return True

        if ws is not None and await asyncio.wait_for(send_on_socket(), 5):
            return None
        if not self.local:
            return False

        def post() -> bool:
            with self._local_request(timeout=5, installation=installation and ws is None) as client:
                reply = client.request("POST", "/api/command", command)
                return isinstance(reply, dict) and reply.get("persisted") is True

        # A local disconnect doesn't put Panic behind occupied ordinary request threads.
        return await asyncio.wait_for(detachable_io(post), 5)


def mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def rows(value: Any) -> list[dict]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def chat_id(value: Any) -> int | None:
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal() and 0 < len(value) <= 19:
        return int(value) or None
    return None


def row_address(row: dict) -> str:
    address = row.get("row_address") or (row.get("source_row_address") if row.get("origin_projected") else None)
    return address if isinstance(address, str) else ""


def physical_room(row: dict) -> int | None:
    """A saved row's address names its written room, even when it is shown elsewhere."""
    address = row_address(row)
    if address.startswith("row:"):
        return chat_id(address[4:].partition("@")[0])
    return chat_id(row.get("chat_id"))


def visible(frame: dict, room: int) -> bool:
    written = chat_id(frame.get("chat_id"))
    if written is None and frame.get("chat_id") is not None:
        return False  # an explicit hidden or synthetic chat never joins an ordinary transcript
    others = frame.get("also_rooms")
    return ((isinstance(others, list) and any(chat_id(member) == room for member in others))
            or (written == room and not history_wakeup(frame, room)))


def history_wakeup(frame: dict, room: int) -> bool:
    """A Telegram frame may name a physical chat. Let the selected history decide its membership."""
    written = chat_id(frame.get("chat_id"))
    if written in (None, 1) or room not in (1, written):
        return False
    if frame.get("role") == "user":
        return frame.get("source") == "skill:telegram" and frame.get("type") in ("chat", "photo")
    if frame.get("role") != "assistant" or frame.get("is_progress") or frame.get("system_type"):
        return False
    # answer_reference stamps physical Telegram text; cards and the bus's media frames do not carry
    # that fact. project_thread is only a reservation at the written number, even when it collides with Telegram.
    kind = frame.get("type")
    return kind in OUTBOUND_MEDIA or kind == "card" or (kind == "chat" and chat_id(frame.get("logical_room_chat_id")) == 1)


def words(row: dict) -> str:
    notice = mapping(row.get("notice"))
    text = (notice.get("line") or notice.get("phrase") or row.get("text", row.get("content")) or "")
    return str(text) + ("\n" + str(notice["instruction"]) if notice.get("instruction") else "")


def as_history(frame: dict) -> dict:
    kind = frame.get("type")
    row = {**frame, "text": frame.get("content", "")}
    if kind != "chat":
        row["msg_type"] = kind  # saved text has no delivery kind; typed attachments, cards and questions do
    if kind == "quiz":
        row["quiz"] = frame
    if frame.get("stored_history_id"):
        row["history_id"] = frame["stored_history_id"]
    if frame.get("row_client_message_id") and frame.get("role") != "user":
        row["client_message_id"] = frame["row_client_message_id"]
    return row


def question(row: dict) -> dict:
    stored = mapping(row.get("quiz"))
    if stored:
        quiz = {**stored, "task_id": row.get("task_id") or stored.get("task_id")}
        # A native live frame carries `question`; the saved card's question is its outer text.
        # Answer/closure replay evidence has no question text of its own.
        if row.get("msg_type") == "quiz" and row.get("type") != "quiz" and row.get("text"):
            quiz["question"] = row["text"]
        return quiz
    if row.get("quiz_id") and row.get("system_type") == "project_question_pointer":
        return {**row, "state": row.get("quiz_state"), "options": option_rows(row)}
    return {}


def option_rows(block: dict) -> list[dict]:
    options = block.get("options")
    if not isinstance(options, list):
        return []
    details = block.get("option_details")
    return [item if isinstance(item, dict) else {
        "label": str(item), "recommended": i == block.get("recommended_index"),
        "detail": details[i] if isinstance(details, list) and i < len(details) else "",
    } for i, item in enumerate(options)]


def row_keys(row: dict, room: int) -> tuple[list[tuple], tuple | None]:
    """History identities first; compare the contract's live twins only within their address room."""
    home = physical_room(row) or room
    keys = [("h", home, row.get("history_id"), row.get("ts"))] if row.get("history_id") else []
    if address := row_address(row):
        keys.append(("row", address))
    if row.get("system_type") == "project_completion_summary" and row.get("delivery_id"):
        keys.append(("completion", row["delivery_id"]))  # one outbox delivery, including different observed appends
    cmid = row.get("client_message_id")
    if cmid and row.get("role") == "user":
        # Imports can reuse an owner client ID. A legacy echo shares its row's time,
        # but its correlation can never override two known persisted identities.
        return keys, (home, cmid, row.get("ts"))
    if cmid and row.get("row_client_message_id"):
        keys.append(("m", home, cmid))
    quiz = question(row)
    card = mapping(row.get("card"))
    if quiz.get("quiz_id"):
        keys.append(("q", row.get("system_type"), quiz.get("task_id"), quiz["quiz_id"]))
    elif card.get("card_id"):
        keys.append(("card", card["card_id"]))
    elif row.get("msg_type") in OUTBOUND_MEDIA:
        keys.append((row["msg_type"], home, row.get("task_id"), row.get("ts")))
    else:
        # Hash the displayed row's text, not its transport wrapper or its correlation to some other message.
        digest = hashlib.sha256(str(row.get("text", "")).encode("utf-8", "surrogatepass")).digest()
        keys.append(("text", home, row.get("ts"), row.get("task_id") or "", row.get("role"),
                     row.get("system_type") or "", row.get("source") or "", bool(row.get("is_progress")), digest))
    return keys, None


def row_seen(seen: set[tuple], identity: tuple[list[tuple], tuple | None], *, remember: bool = False) -> bool:
    keys, echo = identity
    known = not seen.isdisjoint(keys)
    if echo is not None:
        correlation, provisional = ("echo", *echo), ("legacy_echo", *echo)
        known |= (provisional if keys else correlation) in seen
        if remember:
            seen.add(correlation)
            if keys:
                seen.discard(provisional)  # the saved address adopts the earlier legacy echo once
            elif not known:
                seen.add(provisional)
    if remember:
        seen.update(keys)
    return known


def history_path(room: int, *, cursor: str = "", older: bool = False, reason: str = "open") -> str:
    query = {"chat_id": room, "reason": reason, **HISTORY_QUOTA}
    if cursor:
        query.update(cursor=cursor, mode="older" if older else "after")
    return "/api/chat/history?" + urllib.parse.urlencode(query)


def task_path(task: str) -> str:
    return "/api/tasks/" + urllib.parse.quote(task, safe="")
