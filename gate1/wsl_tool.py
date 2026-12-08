#!/usr/bin/env python3
"""Gate 1 helper inside WSL (standard library only; runs as the Linux user `opener`).

  wsl_tool.py door PATH LABEL       HTTP door on a Unix socket (directory 0700, socket 0600): any request
                                    is answered with LABEL; a silent connection is held open
  wsl_tool.py hold TARGET SECONDS   connect, print {"connected": ...}, hold until EOF or SECONDS
  wsl_tool.py send TARGET B64 [S]   connect, send the bytes, print the reply (until EOF or S idle seconds)
  wsl_tool.py get TARGET            one HTTP GET, print the status and body

TARGET is a Unix socket path or HOST:PORT (WSL1 shares the Windows loopback). Output: one JSON line.
"""
import base64
import json
import os
import socket
import sys
import threading
import time


def connect(target: str, timeout: float = 10.0) -> socket.socket:
    if target.startswith("/"):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect(target)
    else:
        host, _, port = target.rpartition(":")
        s = socket.create_connection((host, int(port)), timeout=timeout)
    return s


def emit(obj) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def door(path: str, label: str) -> None:
    directory = os.path.dirname(path)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    os.chmod(directory, 0o700)
    if os.path.exists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    try:
        srv.bind(path)
    finally:
        os.umask(old)
    srv.listen(64)
    emit({"door": path, "label": label, "pid": os.getpid()})
    body = label.encode()

    def serve(conn):
        data = b""
        try:
            while b"\r\n\r\n" not in data and len(data) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                data += chunk
            head = data.split(b"\r\n\r\n", 1)[0].decode("latin-1")
            length = 0
            for line in head.split("\r\n")[1:]:
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1].strip() or 0)
            rest = data.split(b"\r\n\r\n", 1)[1]
            while len(rest) < length:
                chunk = conn.recv(min(65536, length - len(rest)))
                if not chunk:
                    break
                rest += chunk
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))
        except OSError:
            pass
        finally:
            conn.close()

    while True:
        conn, _ = srv.accept()
        threading.Thread(target=serve, args=(conn,), daemon=True).start()


def hold(target: str, seconds: float) -> None:
    t0 = time.monotonic()
    try:
        s = connect(target)
    except OSError as e:
        emit({"connected": False, "error": f"{type(e).__name__}: {e}"})
        return
    emit({"connected": True, "ms": round((time.monotonic() - t0) * 1000, 1)})
    s.settimeout(0.5)
    received = b""
    while time.monotonic() - t0 < seconds:
        try:
            chunk = s.recv(4096)
        except socket.timeout:
            continue
        except OSError as e:
            emit({"closed": "error", "error": str(e), "after_s": round(time.monotonic() - t0, 3)})
            return
        if not chunk:
            emit({"closed": "eof", "after_s": round(time.monotonic() - t0, 3),
                  "received_b64": base64.b64encode(received[:512]).decode()})
            return
        received += chunk
    emit({"closed": "timeout", "received_b64": base64.b64encode(received[:512]).decode()})


def send(target: str, payload_b64: str, idle: float = 3.0) -> None:
    t0 = time.monotonic()
    try:
        s = connect(target)
    except OSError as e:
        emit({"connected": False, "error": f"{type(e).__name__}: {e}"})
        return
    out = {"connected": True}
    try:
        s.sendall(base64.b64decode(payload_b64))
        s.settimeout(idle)
        reply = b""
        while True:
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                out["ended"] = "idle"
                break
            if not chunk:
                out["ended"] = "eof"
                break
            reply += chunk
        out["reply_b64"] = base64.b64encode(reply[:4096]).decode()
        out["reply_len"] = len(reply)
    except OSError as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["ms"] = round((time.monotonic() - t0) * 1000, 1)
    emit(out)


def get(target: str) -> None:
    send(target, base64.b64encode(b"GET / HTTP/1.1\r\nHost: gate1\r\nConnection: close\r\n\r\n").decode(), 5.0)


def main() -> int:
    cmd = sys.argv[1]
    if cmd == "door":
        door(sys.argv[2], sys.argv[3])
    elif cmd == "hold":
        hold(sys.argv[2], float(sys.argv[3]))
    elif cmd == "send":
        send(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 3.0)
    elif cmd == "get":
        get(sys.argv[2])
    else:
        emit({"error": f"unknown command {cmd}"})
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
