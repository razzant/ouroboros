#!/usr/bin/env python3
"""Gate 0 Linux door: a tiny HTTP server on a Unix socket, like the Ouroboros letters door.

The directory is 0700 and the socket 0600, both owned by the user running this script
(the SSH user `peer` inside WSL). GET answers `linux-door`; POST echoes the request body,
so a 1 MiB round trip can be checked byte for byte.

Opt-in nested-return mode (G0-c), enabled by `--callback`: a GET that carries the header
`X-Gate0-Callback: <dir>/r-<...>.sock` makes the handler, while the Windows client still waits,
call the Windows door back over that -R Unix socket (GET /callback) and only then reply, with
JSON {"answer": "linux-door", "callback": {"status", "body", "ms"} or {"error"}}. Only r-*
sockets inside the door's own directory are accepted.

Usage: python3 linux_door.py /tmp/obgate/door.sock [--callback]
"""
import http.server
import json
import os
import socket
import socketserver
import sys
import time

PATH = sys.argv[1]
DIRECTORY = os.path.dirname(PATH)
CALLBACK = "--callback" in sys.argv[2:]


def call_back(sock_path):
    """GET /callback on the Windows door through the -R socket; 3 s budget, like a return check."""
    if os.path.dirname(sock_path) != DIRECTORY or not os.path.basename(sock_path).startswith("r-"):
        return {"error": "refused: not an r-* socket in the door directory"}
    t0 = time.monotonic()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(3)
            s.connect(sock_path)
            s.sendall(b"GET /callback HTTP/1.0\r\nHost: peer.localhost\r\n\r\n")
            data = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        status = int(head.split()[1]) if len(head.split()) > 1 else None
        return {"status": status, "body": body.decode("utf-8", "replace")[:200],
                "ms": round((time.monotonic() - t0) * 1000, 1)}
    except (OSError, ValueError) as e:
        return {"error": f"{type(e).__name__}: {e}", "ms": round((time.monotonic() - t0) * 1000, 1)}


class Handler(http.server.BaseHTTPRequestHandler):
    def address_string(self):
        # A Unix-socket client has no address; the stock version would fail on ''[0].
        return "unix"

    def log_message(self, fmt, *args):
        sys.stderr.write("linux-door: " + (fmt % args) + "\n")

    def _reply(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        target = self.headers.get("X-Gate0-Callback")
        if CALLBACK and target:
            result = {"answer": "linux-door", "callback": call_back(target)}
            self._reply(json.dumps(result).encode())
            return
        self._reply(b"linux-door")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self._reply(self.rfile.read(length))


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    os.makedirs(DIRECTORY, mode=0o700, exist_ok=True)
    os.chmod(DIRECTORY, 0o700)
    if os.path.exists(PATH):
        os.unlink(PATH)
    previous = os.umask(0o177)  # the socket file is created 0600
    server = Server(PATH, Handler)
    os.umask(previous)
    os.chmod(PATH, 0o600)
    print("ready", PATH, "callback" if CALLBACK else "", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
