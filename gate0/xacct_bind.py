#!/usr/bin/env python3
"""Gate 0 G0-d helper: bind attempts on loopback ports that another process already holds.

probe_ext.py runs this once as a temporary second Windows account (CreateProcessWithLogonW or
LogonUserW + CreateProcessWithTokenW) and once as the runner account, for comparison. It never
keeps a port: every socket is closed right after bind (+ listen) succeeds or fails.

Usage: python -I xacct_bind.py OUT.json NAME=PORT [NAME=PORT ...]
Writes {"user": ..., "pid": ..., "targets": {NAME: {VARIANT: {ok, winerror, errno, error}}}}.
"""
import ctypes
import json
import os
import socket
import sys

SO_EXCLUSIVEADDRUSE = getattr(socket, "SO_EXCLUSIVEADDRUSE", ~socket.SO_REUSEADDR)  # -5 on Windows
VARIANTS = (("plain@127.0.0.1", "127.0.0.1", None),
            ("SO_REUSEADDR@127.0.0.1", "127.0.0.1", socket.SO_REUSEADDR),
            ("SO_EXCLUSIVEADDRUSE@127.0.0.1", "127.0.0.1", SO_EXCLUSIVEADDRUSE),
            ("plain@0.0.0.0", "0.0.0.0", None),
            ("SO_REUSEADDR@0.0.0.0", "0.0.0.0", socket.SO_REUSEADDR))


def attempt(host, port, option):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if option is not None:
            s.setsockopt(socket.SOL_SOCKET, option, 1)
        s.bind((host, port))
        try:
            s.listen(1)
            listened = True
        except OSError as e:
            listened = f"listen failed: winerror={getattr(e, 'winerror', None)} {e}"
        return {"ok": True, "listen": listened}
    except OSError as e:
        return {"ok": False, "winerror": getattr(e, "winerror", None), "errno": e.errno, "error": str(e)[:200]}
    finally:
        s.close()


def user_name():
    try:
        buf = ctypes.create_unicode_buffer(256)
        size = ctypes.c_uint32(256)
        if ctypes.WinDLL("advapi32").GetUserNameW(buf, ctypes.byref(size)):
            return buf.value
    except (AttributeError, OSError):
        pass
    return os.environ.get("USERNAME")


def main():
    out = sys.argv[1]
    result = {"user": user_name(), "pid": os.getpid(), "targets": {}}
    for item in sys.argv[2:]:
        name, _, port = item.partition("=")
        result["targets"][name] = {"port": int(port)}
        for label, host, option in VARIANTS:
            result["targets"][name][label] = attempt(host, int(port), option)
    text = json.dumps(result, indent=2)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
