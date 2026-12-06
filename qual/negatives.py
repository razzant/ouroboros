"""Negative controls of PLAN.md §5 that need a second local Windows account or a hostile SSH config.

The second account is created with a random password (never written to the report), runs small Python
helpers through CreateProcessWithLogonW (the method Gate 0 G0-d proved on windows-2022/2025) and is
deleted afterwards. Helpers write JSON into a shared scratch folder the coordinator reads.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import secrets
import shutil
import subprocess
import sys
import time
from ctypes import wintypes

HELPER = r'''
import json, os, socket, sys, time
mode, out = sys.argv[1], sys.argv[2]
res = {"user": os.environ.get("USERNAME"), "mode": mode}
if mode == "read":
    for p in sys.argv[3:]:
        try:
            with open(p, "rb") as fh:
                res[p] = {"ok": True, "bytes": len(fh.read())}
        except OSError as e:
            res[p] = {"ok": False, "winerror": getattr(e, "winerror", None), "error": str(e)[:160]}
elif mode == "bind":
    port = int(sys.argv[3]); res["binds"] = {}
    for name, host, opt in (("plain", "127.0.0.1", None), ("reuse", "127.0.0.1", socket.SO_REUSEADDR),
                            ("wild", "0.0.0.0", None), ("wild_reuse", "0.0.0.0", socket.SO_REUSEADDR)):
        s = socket.socket()
        try:
            if opt is not None:
                s.setsockopt(socket.SOL_SOCKET, opt, 1)
            s.bind((host, port)); s.listen(1); res["binds"][name] = "BOUND"
        except OSError as e:
            res["binds"][name] = f"refused {getattr(e, 'winerror', None)}"
        finally:
            s.close()
elif mode == "squat":
    port, seconds = int(sys.argv[3]), float(sys.argv[4]); res["bound"] = None; total = 0; conns = 0
    s = socket.socket()
    for host, opt in (("127.0.0.1", socket.SO_REUSEADDR), ("0.0.0.0", socket.SO_REUSEADDR), ("127.0.0.1", None)):
        try:
            s = socket.socket()
            if opt is not None:
                s.setsockopt(socket.SOL_SOCKET, opt, 1)
            s.bind((host, port)); s.listen(16); res["bound"] = f"{host} reuse={opt is not None}"; break
        except OSError as e:
            res.setdefault("bind_errors", []).append(f"{host}: {getattr(e, 'winerror', None)}")
    if res["bound"]:
        open(out + ".ready", "w").close()
        s.settimeout(0.5); end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                c, _ = s.accept(); conns += 1; c.settimeout(1.0)
                try:
                    while True:
                        d = c.recv(65536)
                        if not d: break
                        total += len(d)
                except OSError:
                    pass
                c.close()
            except OSError:
                pass
    res.update(connections=conns, bytes=total)
elif mode == "door":
    port = int(sys.argv[3]); res["requests"] = {}
    for name, headers in (("host_ip", {"Host": f"127.0.0.1:{port}"}), ("host_peer", {"Host": f"peer.localhost:{port}"}),
                          ("origin", {"Host": "peer.localhost", "Origin": "http://evil.local"}),
                          ("xff", {"Host": "peer.localhost", "X-Forwarded-For": "127.0.0.1"})):
        try:
            c = socket.create_connection(("127.0.0.1", port), timeout=5)
            req = "GET /api/letters/x HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items())
            c.sendall((req + "Connection: close\r\n\r\n").encode()); data = b""
            try:
                while len(data) < 4096:
                    d = c.recv(4096)
                    if not d: break
                    data += d
            except OSError as e:
                data += f"[recv error {getattr(e, 'winerror', None)}]".encode()
            c.close(); res["requests"][name] = data.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        except OSError as e:
            res["requests"][name] = f"connect refused {getattr(e, 'winerror', None)}"
json.dump(res, open(out, "w"))
'''


class _SI(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class _PI(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE), ("dwProcessId", wintypes.DWORD),
                ("dwThreadId", wintypes.DWORD)]


class Account:
    """A temporary non-admin local account; ``start`` runs a helper as it (CreateProcessWithLogonW)."""

    def __init__(self) -> None:
        self.user = "oq" + secrets.token_hex(3)
        self._pw = "Aa1!" + secrets.token_urlsafe(8)[:10]
        self.shared = pathlib.Path((os.environ.get("SystemDrive") or "C:") + "\\") / f"qual-neg-{secrets.token_hex(3)}"
        self.adv = ctypes.WinDLL("advapi32", use_last_error=True)
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    def __enter__(self) -> "Account":
        made = subprocess.run(["net", "user", self.user, self._pw, "/add"], capture_output=True, text=True)
        if made.returncode != 0:
            raise RuntimeError(f"net user /add failed: {made.stdout[-200:]}{made.stderr[-200:]}".replace(self._pw, "***"))
        self.shared.mkdir()
        (self.shared / "helper.py").write_text(HELPER, encoding="utf-8")
        subprocess.run(["icacls", str(self.shared), "/grant", f"{self.user}:(OI)(CI)M"], capture_output=True)
        return self

    def __exit__(self, *_exc) -> None:
        subprocess.run(["net", "user", self.user, "/delete"], capture_output=True)
        shutil.rmtree(self.shared, ignore_errors=True)

    def start(self, *args: str):
        out = self.shared / f"{args[0]}-{secrets.token_hex(2)}.json"
        cmd = subprocess.list2cmdline([sys.executable, "-I", str(self.shared / "helper.py"), args[0], str(out), *args[1:]])
        si, pi = _SI(), _PI()
        si.cb = ctypes.sizeof(si)
        ok = self.adv.CreateProcessWithLogonW(self.user, ".", self._pw, 1, None, ctypes.create_unicode_buffer(cmd),
                                              0x00000010 | 0x00000400, None, str(self.shared),
                                              ctypes.byref(si), ctypes.byref(pi))
        if not ok:
            raise RuntimeError(f"CreateProcessWithLogonW failed: winerror {ctypes.get_last_error()}")
        return pi, out

    def wait(self, started, timeout: float = 120) -> dict:
        pi, out = started
        self.k32.WaitForSingleObject(pi.hProcess, int(timeout * 1000))
        self.k32.CloseHandle(pi.hThread)
        self.k32.CloseHandle(pi.hProcess)
        try:
            return json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {"error": f"no helper result: {exc}"}

    def run(self, *args: str, timeout: float = 120) -> dict:
        return self.wait(self.start(*args), timeout)


def second_account(run) -> dict:
    ev: dict = {}
    info = run.win.info()
    data = pathlib.Path(info["data_dir"])
    descriptor = next(data.joinpath("state", "peer").glob("l-*.json"))
    p1 = int(json.loads(descriptor.read_text(encoding="utf-8"))["port"])
    door_port = _door_port(run)
    secrets_files = [str(descriptor)] + [str(p) for p in data.rglob("token.json")][:3]
    with Account() as acct:
        ev["read"] = acct.run("read", *secrets_files)
        assert all(not v.get("ok") for k, v in ev["read"].items() if k not in ("user", "mode")), ev["read"]
        ev["bind_door"] = acct.run("bind", str(door_port))
        assert all(not str(v).startswith("BOUND") for v in ev["bind_door"]["binds"].values()), ev["bind_door"]
        ev["door_requests"] = acct.run("door", str(door_port))
        assert all(not str(v).startswith("HTTP/1.1 2") for v in ev["door_requests"]["requests"].values()), ev
        squat = acct.start("squat", str(p1), "90")
        ready = pathlib.Path(str(squat[1]) + ".ready")
        deadline = time.monotonic() + 30
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        ev["squat_ready"] = ready.exists()
        sent = []
        if ready.exists():
            for i in range(5):
                note = f"Synthetic note during a co-bound -L listener #{i} [N1]"
                run.win.script("send_note", place_id=run.place_win, text=note, final=f"N1-{i}")
                out = run.win.run_task(f"Send note {i} [N1]", timeout=300)
                sent.append(str((out.get("stored") or {}).get("result") or "")[:200])
        ev["sends"] = sent
        ev["squatter"] = acct.wait(squat, timeout=120)
        assert ev["squatter"].get("bytes", 0) == 0, f"the co-bound listener received bytes: {ev['squatter']}"
    return ev


def _door_port(run) -> int:
    """The Windows door's port, read from the owned ssh.exe's ``-R <sock>:127.0.0.1:<door_port>``."""
    import re

    from coordinator import owned_ssh

    for proc in owned_ssh(run.link16):
        if m := re.search(r"-R\s+\S+:127\.0\.0\.1:(\d+)", str(proc.get("CommandLine") or "")):
            return int(m[1])
    raise AssertionError("the Windows door port is not discoverable from the owned ssh.exe")


def config_forwards(run) -> dict:
    """An alias that carries LocalForward must be refused before any ssh.exe opens the forward port."""
    cfg = pathlib.Path(os.environ["USERPROFILE"]) / ".ssh" / "config"
    original = cfg.read_text(encoding="utf-8")
    hostile = ("\nHost qualfwd\n  HostName 127.0.0.1\n  Port 2222\n  User ouro\n"
               "  LocalForward 19999 127.0.0.1:8765\n")
    try:
        cfg.write_text(original + hostile, encoding="utf-8")
        res = run.win.api_status("POST", "/api/peer-links/connect-ssh", {
            "ssh_alias": "qualfwd", "may_start": False, "remote_may_start": False, "label": "fwd", "own_label": "w"})
        listening = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                                    "(Get-NetTCPConnection -LocalPort 19999 -State Listen -ErrorAction "
                                    "SilentlyContinue | Measure-Object).Count"], capture_output=True, text=True)
        ev = {"status": res.get("status"), "body": res.get("body") or res, "port_19999_listeners": listening.stdout.strip()}
        assert "ssh_config_forwards" in json.dumps(ev["body"]), ev
        assert ev["port_19999_listeners"] in ("0", ""), ev
        return ev
    finally:
        cfg.write_text(original, encoding="utf-8")
