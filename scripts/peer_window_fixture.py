"""Shared loopback-only plumbing for the peer journeys: link setup, guest door, a free port, the runner refusal and
one safe failure line for the runner's log."""
from __future__ import annotations

import contextlib
import dataclasses
import socket
import threading
import traceback
from collections.abc import Iterator, Mapping
from pathlib import Path
from urllib.parse import urlsplit

VISITOR = "198.51.100.23"  # TEST-NET-2, so the core's password gate does not see loopback
_FORWARDING = {"connection", "keep-alive", "x-forwarded-for", "x-forwarded-proto", "x-forwarded-host", "x-real-ip",
               "forwarded"}


def link(inviter: Path, accepter: Path, *, inviter_url: str, accepter_url: str,
         inviter_calls: str, accepter_calls: str) -> tuple[dict, dict]:
    """Real invitation and confirmation on both roots; replace only the introduction's network hop."""
    from ouroboros import peer_link_store, peer_links
    from ouroboros.install_identity import acting_as

    with acting_as(inviter):
        invite = peer_links.create_invite(inviter, own_url=inviter_url, label=inviter_calls, own_label="", note="",
                                          may_start=False)

    def introduce(url: str, token: str, body: dict, *, channel_path: str = "") -> dict:
        assert url.rstrip("/") == inviter_url and not channel_path
        with acting_as(inviter):
            return peer_links.introduce(inviter, token, body)

    hop, peer_links._post_introduce = peer_links._post_introduce, introduce
    try:
        with acting_as(accepter):
            view = peer_links.accept_invite(accepter, invite["invite"], own_url=accepter_url, label=accepter_calls,
                                            own_label="", may_start=False)
    finally:
        peer_links._post_introduce = hop
    link_id = view["link_id"]
    with acting_as(inviter):
        other = peer_link_store.read_registry(inviter)["links"][link_id]
    assert view["code"] == other["code"]
    for root in (inviter, accepter):
        with acting_as(root):
            confirmed = peer_links.confirm(root, link_id)
            assert confirmed["code_check"] == "confirmed" and not confirmed["revoked_at"]
            assert confirmed["peer"] == {"mine": True, "may_start": False}
    return view, other


def failure_line(step: str, exc: BaseException) -> str:
    """One safe line for the runner's log: the stage, the error class and the traceback's file:line places, never a
    message, a value or a local."""
    places = " ".join(f"{Path(frame.f_code.co_filename).name}:{line}" for frame, line in
                      traceback.walk_tb(exc.__traceback__))
    return f"FAIL [{step}] {type(exc).__name__}" + (f" at {places}" if places else "")


_SYSTEMS = {"darwin": "macOS", "win32": "Windows", "linux": "Linux"}


def runner_refusal(system: str, environ: Mapping[str, str], disposable: bool, *, wanted: str) -> str:
    """Why this run may not open its window here, else ``""``: the wanted system, on a machine thrown away after the
    run (a hosted runner says so with ``CI=true``; another disposable machine passes ``--disposable-runner``)."""
    if system != wanted:
        return f"This check opens a real {_SYSTEMS[wanted]} window: run it on {_SYSTEMS[wanted]}."
    if disposable or any(str(environ.get(name, "")).strip().lower() == "true" for name in ("CI", "GITHUB_ACTIONS")):
        return ""
    return ("This check opens a real window, starts two installations and leaves browser data behind: run it on a "
            "disposable runner (CI=true there) or say it is one with --disposable-runner.")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@dataclasses.dataclass
class ResponseHold:
    """One real reply paused before any bytes reach the visitor."""

    ready: threading.Event = dataclasses.field(default_factory=threading.Event)
    release: threading.Event = dataclasses.field(default_factory=threading.Event)
    expired: threading.Event = dataclasses.field(default_factory=threading.Event)
    record: dict | None = None


class Door:
    """Forward to one loopback core, identifying one LAN visitor; no headers or body are recorded.

    Plain HTTP closes after one reply; upgraded WebSockets carry both directions. Request/status observations
    are separate from UI assertions. No target is taken from a request's headers or URL.
    """

    def __init__(self, port: int) -> None:
        self.port, self.records = port, []
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        self._held: set[socket.socket] = set()
        self._lock = threading.Lock()
        self._armed_response: tuple[tuple[str, str], ResponseHold] | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._accept, name="peer-window-door", daemon=True)
        self._thread.start()

    @contextlib.contextmanager
    def hold_response(self, method: str, path: str) -> Iterator[ResponseHold]:
        """Arm once for the next METHOD PATH request, without modifying its request or reply; its reply is paused
        before any bytes reach the visitor until it is released."""
        hold, armed = ResponseHold(), (method.upper(), path)
        with self._lock:
            if self._closed or self._armed_response is not None:
                raise RuntimeError("cannot arm the peer-window response hold")
            self._armed_response = (armed, hold)
        try:
            yield hold
        finally:
            hold.release.set()
            with self._lock:
                if self._armed_response is not None and self._armed_response[1] is hold:
                    self._armed_response = None

    def _hold(self, sock: socket.socket) -> socket.socket:
        with self._lock:
            if self._closed:
                sock.close()
                raise OSError("peer-window door is closed")
            self._held.add(sock)
        return sock

    def _drop(self, sock: socket.socket | None) -> None:
        if sock is not None:
            with self._lock:
                self._held.discard(sock)
            with contextlib.suppress(OSError):
                sock.close()

    def _accept(self) -> None:
        while True:
            try:
                client = self._hold(self._listener.accept()[0])
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        upstream = None
        try:
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = client.recv(65536)
                if not chunk or len(head) > 65536:
                    return
                head += chunk
            head, _, rest = head.partition(b"\r\n\r\n")
            line, *fields = head.decode("latin-1").split("\r\n")
            method, target = (line.split(" ") + ["", ""])[:2]
            upgrade = any(field.lower().startswith("upgrade:") and "websocket" in field.lower() for field in fields)
            kept = [field for field in fields if field and (field.split(":", 1)[0].strip().lower() not in _FORWARDING
                                                            or (upgrade and field.lower().startswith("connection:")))]
            kept += [f"X-Forwarded-For: {VISITOR}", "X-Forwarded-Proto: http"]
            if not upgrade:
                kept.append("Connection: close")
            parts = urlsplit(target)
            record = {"method": method, "path": parts.path, "query": parts.query[:160], "websocket": upgrade,
                      "status": None}
            hold = None
            with self._lock:
                armed = self._armed_response
                if armed and armed[0] == (method, parts.path):
                    self._armed_response, hold = None, armed[1]
                    hold.record = record
            self.records.append(record)
            try:
                upstream = self._hold(socket.create_connection(("127.0.0.1", self.port), timeout=10))
            except OSError:
                record["status"] = 502
                client.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
            upstream.settimeout(None)
            upstream.sendall(("\r\n".join([line, *kept]) + "\r\n\r\n").encode("latin-1") + rest)
            threading.Thread(target=self._pump, args=(client, upstream), daemon=True).start()
            self._pump(upstream, client, record, hold)
        except OSError:
            pass
        finally:
            self._drop(client)
            self._drop(upstream)

    @staticmethod
    def _pump(source: socket.socket, sink: socket.socket, record: dict | None = None,
              hold: ResponseHold | None = None) -> None:
        first = b""
        try:
            while chunk := source.recv(65536):
                if hold is not None:
                    hold.ready.set()
                    if not hold.release.wait(60):
                        hold.expired.set()
                        return  # fail the witness rather than silently releasing the response
                    hold = None
                if record is not None:
                    line, end, _ = (first + chunk).partition(b"\r\n")
                    if end or len(line) > 512:
                        if end and line.startswith(b"HTTP/"):
                            with contextlib.suppress(IndexError, ValueError):
                                record["status"] = int(line.split(b" ", 2)[1])
                        record = None
                    else:
                        first = line
                sink.sendall(chunk)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                sink.shutdown(socket.SHUT_WR)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            held = tuple(self._held)
        for sock in (self._listener, *held):
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            sock.close()
        self._thread.join(5)
        if self._thread.is_alive():
            raise RuntimeError("peer-window door listener did not stop")
