"""Shared, loopback-only link setup and guest door for the native and browser peer journeys."""
from __future__ import annotations

import contextlib
import dataclasses
import socket
import threading
from collections.abc import Iterator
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


@dataclasses.dataclass
class LoginHold:
    """One real login reply paused before any bytes reach the visitor."""

    ready: threading.Event = dataclasses.field(default_factory=threading.Event)
    release: threading.Event = dataclasses.field(default_factory=threading.Event)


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
        self._login_hold: LoginHold | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._accept, name="peer-window-door", daemon=True)
        self._thread.start()

    @contextlib.contextmanager
    def hold_login_response(self) -> Iterator[LoginHold]:
        """Arm once for the next POST /auth/login, without modifying its request or reply."""
        hold = LoginHold()
        with self._lock:
            if self._closed or self._login_hold is not None:
                raise RuntimeError("cannot arm the peer-window login hold")
            self._login_hold = hold
        try:
            yield hold
        finally:
            hold.release.set()
            with self._lock:
                if self._login_hold is hold:
                    self._login_hold = None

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
            if method == "POST" and parts.path == "/auth/login":
                with self._lock:
                    hold, self._login_hold = self._login_hold, None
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
              hold: LoginHold | None = None) -> None:
        first = b""
        try:
            while chunk := source.recv(65536):
                if hold is not None:
                    hold.ready.set()
                    if not hold.release.wait(60):
                        return  # the journey will report a failed login, never silently release it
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
