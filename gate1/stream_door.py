#!/usr/bin/env python3
"""Gate 1 (P10): an HTTP door served by uvicorn the way the product serves its letters door.

  stream_door.py --label L --ready-file F (--tcp 127.0.0.1 | --uds PATH) [--cert C --key K]

TCP: a 127.0.0.1:0 socket with SO_EXCLUSIVEADDRUSE (Windows), as peer_door binds it. UDS: directory 0700,
socket 0600. With --cert/--key the same app is served over TLS (uvicorn ssl_certfile/ssl_keyfile).
uvicorn.Config mirrors ouroboros/peer_door.py (log_config=None, proxy_headers=False); log_level is
`trace` only so connection events can be counted.

Every connection gets a number in the protocol object (`accepts` counts TCP accepts, before any TLS
handshake; `made` counts connections handed to HTTP, after the handshake). The number is put into the
ASGI scope, so each response names the connection it travelled on:
  POST /api/letters/door-hello   raw first request of the plaintext variant -> {"conn", "nonce"}
  GET  /api/letters/hello        first request of the TLS variant -> {"conn"}
  POST /api/letters/echo-sha     -> {"conn", "len", "sha256"} of the body
  GET  /api/letters/stats        counters and the request log
"""
import argparse
import asyncio
import hashlib
import itertools
import json
import logging
import os
import socket
import ssl
import sys
import time

import uvicorn

STATS = {"accepts": 0, "made": 0, "lost": 0, "requests": [], "log_events": {}, "handshake_log": 0}
KEEP = []  # the original Windows listener stays open while uvicorn serves its duplicate
_IDS = itertools.count(1)
SO_EXCLUSIVEADDRUSE = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)


def counting_protocol():
    """httptools protocol subclass that numbers connections; None when uvicorn's internals differ."""
    try:
        from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    except Exception:
        return None

    class CountingHttpTools(HttpToolsProtocol):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.gate1_conn = next(_IDS)
            STATS["accepts"] += 1

        def connection_made(self, transport):
            STATS["made"] += 1
            super().connection_made(transport)

        def connection_lost(self, exc):
            STATS["lost"] += 1
            super().connection_lost(exc)

        def on_message_begin(self):
            super().on_message_begin()
            try:
                self.scope["gate1_conn"] = self.gate1_conn
            except Exception:
                pass

    return CountingHttpTools


class EventCounter(logging.Handler):
    """Counts uvicorn/asyncio log events by message (connection made/lost, handshake failures)."""

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return
        key = ("connection made" if "connection made" in msg else "connection lost" if "connection lost" in msg
               else "ssl handshake" if "handshake" in msg.lower() else None)
        if key:
            STATS["log_events"][key] = STATS["log_events"].get(key, 0) + 1
            if key == "ssl handshake":
                STATS["handshake_log"] += 1


async def read_body(receive) -> bytes:
    chunks = []
    while True:
        message = await receive()
        if message["type"] == "http.request":
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                return b"".join(chunks)
        elif message["type"] == "http.disconnect":
            return b"".join(chunks)


def make_app(label: str):
    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        body = await read_body(receive)
        conn = scope.get("gate1_conn")
        client = scope.get("client")
        path = scope.get("path")
        STATS["requests"].append({"conn": conn, "path": path, "method": scope.get("method"), "len": len(body),
                                  "client": list(client) if client else None, "scheme": scope.get("scheme"),
                                  "t": round(time.time(), 3)})
        status, payload = 200, {"door": label, "conn": conn, "client": list(client) if client else None,
                                "scheme": scope.get("scheme")}
        if path == "/api/letters/door-hello":
            try:
                payload["nonce"] = json.loads(body.decode("utf-8") or "{}").get("nonce")
            except ValueError:
                payload["nonce"] = None
        elif path == "/api/letters/hello":
            pass
        elif path == "/api/letters/echo-sha":
            payload.update(len=len(body), sha256=hashlib.sha256(body).hexdigest())
        elif path == "/api/letters/stats":
            payload.update(STATS, protocol=PROTOCOL_NAME)
        else:
            status, payload = 404, {"error": "unknown path", "conn": conn}
        data = json.dumps(payload).encode("utf-8")
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]})
        await send({"type": "http.response.body", "body": data})

    return app


PROTOCOL_NAME = "auto"


def bind(args) -> socket.socket:
    if args.uds:
        directory = os.path.dirname(args.uds)
        os.makedirs(directory, mode=0o700, exist_ok=True)
        os.chmod(directory, 0o700)
        if os.path.exists(args.uds):
            os.unlink(args.uds)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            s.bind(args.uds)
        finally:
            os.umask(old)
    else:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if SO_EXCLUSIVEADDRUSE is not None:
            s.setsockopt(socket.SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1)
        s.bind((args.tcp, 0))
    # Run 1: on WSL1 a second listen() on an already-listening AF_UNIX socket fails with EADDRINUSE, and
    # asyncio's create_server (inside uvicorn) always calls listen(). The UDS socket is therefore left
    # unlistened here; uvicorn listens it once. (ouroboros/peer_door.py listens first: harmless on Linux,
    # fatal on WSL1. The TCP listener keeps its listen: Windows tolerates the repeat and peer_door needs it.)
    if not args.uds:
        s.listen(128)
    return s


async def serve(args) -> None:
    global PROTOCOL_NAME
    sock = bind(args)
    proto = counting_protocol()
    PROTOCOL_NAME = proto.__name__ if proto else "auto (connection numbers unavailable)"
    handler = EventCounter()
    for name in ("uvicorn.error", "asyncio"):
        logging.getLogger(name).addHandler(handler)
    logging.getLogger("asyncio").setLevel(logging.DEBUG)
    kwargs = dict(log_level="trace", log_config=None, proxy_headers=False, lifespan="off", access_log=False,
                  http=proto or "auto", interface="asgi3")
    if args.cert:
        kwargs.update(ssl_certfile=args.cert, ssl_keyfile=args.key)
    config = uvicorn.Config(make_app(args.label), **kwargs)
    if args.cert:
        config.load()
        config.ssl.minimum_version = ssl.TLSVersion.TLSv1_3  # PLAN-INBOUND.md §2.1 server context
    server = uvicorn.Server(config)
    # peer_door.py hands uvicorn a duplicate of the Windows TCP listener and keeps the original (uvicorn closes
    # the sockets it served); the POSIX door socket is served itself.
    serve_sock = sock.dup() if (os.name == "nt" and not args.uds) else sock
    KEEP.append(sock)

    async def announce():
        while not server.started:
            await asyncio.sleep(0.05)
        info = {"pid": os.getpid(), "label": args.label, "tls": bool(args.cert), "protocol": PROTOCOL_NAME,
                "uvicorn": uvicorn.__version__, "served_duplicate": serve_sock is not sock,
                "server_min_tls": config.ssl.minimum_version.name if args.cert else None}
        if args.uds:
            info["uds"] = args.uds
        else:
            info["port"] = sock.getsockname()[1]
        tmp = args.ready_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(info, f)
        os.replace(tmp, args.ready_file)
        print(json.dumps(info), flush=True)

    asyncio.get_running_loop().create_task(announce())
    await server.serve(sockets=[serve_sock])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--ready-file", required=True)
    ap.add_argument("--tcp")
    ap.add_argument("--uds")
    ap.add_argument("--cert")
    ap.add_argument("--key")
    args = ap.parse_args()
    if bool(args.tcp) == bool(args.uds):
        ap.error("exactly one of --tcp and --uds")
    asyncio.run(serve(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
