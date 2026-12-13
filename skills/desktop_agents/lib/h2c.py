"""A minimal HTTP/2 prior-knowledge client for one unary Connect call over a local Unix socket (stdlib only).

The Cursor agent-host daemon speaks Connect over HTTP/2 only; Python's stdlib has no HTTP/2 client. This sends
one request per connection: the preface, our SETTINGS (a large window so a reply never stalls), one HEADERS frame
of literal never-indexed fields, the UTF-8 JSON body in DATA frames of at most 16 384 bytes (the frame size every peer
accepts before its SETTINGS arrive), then reads frames until the stream ends. A body larger than the peer's initial
65 535-byte window is refused before connecting (``PayloadTooLarge``), since this client never waits for a
WINDOW_UPDATE. Response headers are
read only for ``:status`` (static-table index or a literal of three digits, Huffman or plain); Connect also puts
an error's ``code`` in its JSON body, which the caller checks either way.
"""
from __future__ import annotations

import errno
import json
import socket
import struct
from typing import Any, Optional

_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
_DATA, _HEADERS, _RST, _SETTINGS, _PING, _GOAWAY, _WINDOW, _CONT = 0, 1, 3, 4, 6, 7, 8, 9
_END_STREAM, _END_HEADERS, _ACK, _PADDED, _PRIORITY = 0x1, 0x4, 0x1, 0x8, 0x20
_STATUS_INDEX = {8: 200, 9: 204, 10: 206, 11: 304, 12: 400, 13: 404, 14: 500}
# RFC 7541 Huffman codes of the ten digits: enough to read a ``:status`` literal.
_DIGIT_CODES = {(0x0, 5): "0", (0x1, 5): "1", (0x2, 5): "2", (0x19, 6): "3", (0x1a, 6): "4", (0x1b, 6): "5",
                (0x1c, 6): "6", (0x1d, 6): "7", (0x1e, 6): "8", (0x1f, 6): "9"}
_WINDOW_SIZE = 1 << 30
MAX_FRAME = 16384
MAX_BODY = 65535


class H2Error(Exception):
    """The daemon could not be reached or answered outside HTTP/2 framing. ``sent``: the request had left this
    process, so its effect is unknown (never resend it); False only for a connection that never opened, whose own
    ``OSError`` is the cause (``EAFNOSUPPORT`` without Unix sockets). ``denied``: the operating system refused this
    user access to the socket (a refusal of rights, not an absent daemon)."""

    def __init__(self, message: str, *, sent: bool = True, denied: bool = False) -> None:
        super().__init__(message)
        self.sent = sent
        self.denied = denied


class PayloadTooLarge(ValueError):
    """The request body exceeds what one unflow-controlled request can carry; nothing was sent."""


def _int(value: int, prefix_bits: int, first: int = 0) -> bytes:
    limit = (1 << prefix_bits) - 1
    if value < limit:
        return bytes([first | value])
    out, value = bytearray([first | limit]), value - limit
    while value >= 128:
        out.append((value % 128) + 128)
        value //= 128
    out.append(value)
    return bytes(out)


def _literal(name: str, value: str) -> bytes:
    raw_name, raw_value = name.encode(), value.encode()
    return b"\x10" + _int(len(raw_name), 7) + raw_name + _int(len(raw_value), 7) + raw_value


def _frame(kind: int, flags: int, stream: int, payload: bytes = b"") -> bytes:
    return struct.pack(">I", len(payload))[1:] + bytes([kind, flags]) + struct.pack(">I", stream) + payload


def _huffman_digits(data: bytes) -> Optional[str]:
    bits = "".join(f"{byte:08b}" for byte in data)
    out, pos = "", 0
    while pos < len(bits):
        for width in (5, 6):
            chunk = bits[pos:pos + width]
            if len(chunk) == width and (int(chunk, 2), width) in _DIGIT_CODES:
                out += _DIGIT_CODES[(int(chunk, 2), width)]
                pos += width
                break
        else:
            return out if set(bits[pos:]) <= {"1"} and len(bits) - pos < 8 else None
    return out


def _status(block: bytes) -> int:
    """``:status`` of a header block whose first field is it (servers send it first); 0 when unreadable."""
    if not block:
        return 0
    first = block[0]
    if first & 0x80:
        return _STATUS_INDEX.get(first & 0x7F, 0)
    prefix = 6 if first & 0x40 else 4
    if first & ((1 << prefix) - 1) not in _STATUS_INDEX or len(block) < 2:
        return 0
    huffman, length = bool(block[1] & 0x80), block[1] & 0x7F
    raw = block[2:2 + length]
    text = _huffman_digits(raw) if huffman else raw.decode("ascii", "replace")
    return int(text) if text and text.isdigit() else 0


def unary(sock_path: str, service_method: str, body: dict, *, timeout: float = 10.0) -> tuple[int, Any]:
    """POST one Connect JSON request; ``(http_status, parsed_json_or_raw_text)``. Raises H2Error (``sent`` says
    whether the request had left) or ``OSError``/``socket.timeout`` after sending, whose effect is unknown."""
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    if len(payload) > MAX_BODY:
        raise PayloadTooLarge(f"request body is {len(payload)} bytes; at most {MAX_BODY} fit one request")
    if not hasattr(socket, "AF_UNIX"):
        raise H2Error("Unix sockets are unavailable on this platform", sent=False) \
            from OSError(errno.EAFNOSUPPORT, "no AF_UNIX")
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(timeout)
    try:
        try:
            conn.connect(sock_path)
        except OSError as exc:
            raise H2Error(f"cannot connect: {exc}", sent=False, denied=isinstance(exc, PermissionError)) from exc
        settings = struct.pack(">HI", 0x4, _WINDOW_SIZE) + struct.pack(">HI", 0x2, 0)
        block = b"".join(_literal(n, v) for n, v in (
            (":method", "POST"), (":scheme", "http"), (":authority", "localhost"),
            (":path", f"/{service_method}"), ("content-type", "application/json"),
            ("connect-protocol-version", "1"), ("content-length", str(len(payload)))))
        conn.sendall(_PREFACE + _frame(_SETTINGS, 0, 0, settings)
                     + _frame(_WINDOW, 0, 0, struct.pack(">I", _WINDOW_SIZE - 65535))
                     + _frame(_HEADERS, _END_HEADERS, 1, block) + data_frames(payload))
        return _read_response(conn)
    finally:
        conn.close()


def data_frames(payload: bytes, stream: int = 1) -> bytes:
    """The body as DATA frames of at most MAX_FRAME bytes, END_STREAM on the last."""
    chunks = [payload[i:i + MAX_FRAME] for i in range(0, len(payload), MAX_FRAME)] or [b""]
    return b"".join(_frame(_DATA, _END_STREAM if i == len(chunks) - 1 else 0, stream, chunk)
                    for i, chunk in enumerate(chunks))


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise H2Error("connection closed mid-frame")
        data += chunk
    return data


def _read_response(conn: socket.socket) -> tuple[int, Any]:
    status, body, headers = 0, b"", b""
    while True:
        head = _recv_exact(conn, 9)
        length, kind, flags = int.from_bytes(head[:3], "big"), head[3], head[4]
        stream = int.from_bytes(head[5:9], "big") & 0x7FFFFFFF
        payload = _recv_exact(conn, length) if length else b""
        if kind == _SETTINGS and not flags & _ACK:
            conn.sendall(_frame(_SETTINGS, _ACK, 0))
        elif kind == _PING and not flags & _ACK:
            conn.sendall(_frame(_PING, _ACK, 0, payload))
        elif kind == _GOAWAY and not body and not status:
            raise H2Error("daemon refused the connection (GOAWAY)")
        elif stream == 1 and kind in (_HEADERS, _CONT):
            if kind == _HEADERS:
                pad = payload[0] if flags & _PADDED else 0
                start = (1 if flags & _PADDED else 0) + (5 if flags & _PRIORITY else 0)
                payload = payload[start:len(payload) - pad]
            headers += payload
            if flags & _END_HEADERS and not status:
                status = _status(headers)
            if flags & _END_HEADERS:
                headers = b""
            if flags & _END_STREAM:
                break
        elif stream == 1 and kind == _DATA:
            pad = payload[0] if flags & _PADDED else 0
            body += payload[(1 if flags & _PADDED else 0):len(payload) - pad]
            if flags & _END_STREAM:
                break
        elif stream == 1 and kind == _RST:
            raise H2Error("stream reset by daemon")
    text = body.decode("utf-8", "replace")
    try:
        return status, json.loads(text) if text else {}
    except ValueError:
        return status, text
