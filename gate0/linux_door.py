#!/usr/bin/env python3
"""Gate 0 Linux door: a tiny HTTP server on a Unix socket, like the Ouroboros letters door.

The directory is 0700 and the socket 0600, both owned by the user running this script
(the SSH user `peer` inside WSL). GET answers `linux-door`; POST echoes the request body,
so a 1 MiB round trip can be checked byte for byte.

Usage: python3 linux_door.py /tmp/obgate/door.sock
"""
import http.server
import os
import socketserver
import sys

PATH = sys.argv[1]
DIRECTORY = os.path.dirname(PATH)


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
    print("ready", PATH, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
