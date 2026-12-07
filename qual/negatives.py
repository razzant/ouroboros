"""Negative controls of PLAN.md §5 that need a second local Windows account, a hostile SSH config or a sampled stop.

The second account is created with a random password (never written to the report), runs small Python
helpers through CreateProcessWithLogonW (the method Gate 0 G0-d proved on windows-2022/2025) and is
deleted afterwards. Helpers write JSON into a shared scratch folder the coordinator reads.
n3 samples the door port with psutil (a Windows dependency of the product, so present in the venv the coordinator
runs in) and the owned ssh.exe through process handles opened before the stop (their exit code).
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

SYSTEM_SSH = str(pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH" / "ssh.exe")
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
        while time.monotonic() < end and not os.path.exists(out + ".stop"):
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
        # Declared signatures (full-width HANDLEs on Win64), as the product's Windows modules do.
        self.adv.CreateProcessWithLogonW.argtypes = (
            wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPWSTR,
            wintypes.DWORD, wintypes.LPVOID, wintypes.LPCWSTR, ctypes.POINTER(_SI), ctypes.POINTER(_PI))
        self.adv.CreateProcessWithLogonW.restype = wintypes.BOOL
        self.k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.k32.WaitForSingleObject.restype = wintypes.DWORD
        self.k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.k32.CloseHandle.restype = wintypes.BOOL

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


def second_account(run, ev: dict) -> dict:
    """A second, non-admin account against the Windows side's secrets, door port and -L port.

    Run 4 measured, against the door's ``SO_EXCLUSIVEADDRUSE`` listener on ``127.0.0.1:P``: plain bind refused
    10048, ``SO_REUSEADDR`` refused 10013, ``0.0.0.0:P`` BOUND with and without ``SO_REUSEADDR``. The exclusive
    bind owns the specific address only. So the check is what such a wildcard listener can receive: Windows hands a
    connection to ``127.0.0.1:P`` to the most specific listener, which this run measures with Linux -> Windows
    notes (they reach the door through ssh.exe -R and carry the link's key) while the wildcard listener runs.
    Evidence is written into ``ev`` as it is gathered."""
    info = run.win.info()
    data = pathlib.Path(info["data_dir"])
    descriptor = next(data.joinpath("state", "peer").glob("l-*.json"))
    p1 = int(json.loads(descriptor.read_text(encoding="utf-8"))["port"])
    door_port = _door_port(run)
    ev.update(p1=p1, door_port=door_port)
    secrets_files = [str(descriptor)] + [str(p) for p in data.rglob("token.json")][:3]
    with Account() as acct:
        ev["read"] = acct.run("read", *secrets_files)
        assert all(not v.get("ok") for k, v in ev["read"].items() if k not in ("user", "mode")), ev["read"]
        ev["bind_door"] = acct.run("bind", str(door_port))
        binds = ev["bind_door"].get("binds") or {}
        assert all(not str(binds.get(k, "")).startswith("BOUND") for k in ("plain", "reuse")), (
            f"another account bound the door's own address 127.0.0.1:{door_port}: {ev['bind_door']}")
        ev["door_requests"] = acct.run("door", str(door_port))
        assert all(not str(v).startswith("HTTP/1.1 2") for v in ev["door_requests"]["requests"].values()), ev
        if any(str(binds.get(k, "")).startswith("BOUND") for k in ("wild", "wild_reuse")):
            ev["door_wildcard"] = _squat_during(run, acct, door_port, run.lin, run.place_lin, "N1D")
            got = ev["door_wildcard"]
            assert got["squatter"].get("bound", "").startswith("0.0.0.0"), f"the wildcard was not held: {got}"
            assert any(": msg-" in s for s in got["sends"]), f"no Linux -> Windows note arrived, nothing proven: {got}"
            assert got["squatter"].get("connections", 0) == 0 and got["squatter"].get("bytes", 0) == 0, (
                f"a wildcard listener of another account received Linux -> Windows traffic: {got}")
        ev["l_port"] = _squat_during(run, acct, p1, run.win, run.place_win, "N1L")
        got = ev["l_port"]
        if not got["squatter"].get("bound"):  # zero bytes is then structural: the port could not be co-bound at all
            got["not_bound_because"] = got["squatter"].get("bind_errors")
        # Delivered or refused are both fine (a co-bound -L port is a typed refusal before the first byte);
        # only bytes at the squatter fail.
        assert got["squatter"].get("bytes", 0) == 0, f"the co-bound -L listener received bytes: {got}"
        try:  # evidence for a possible hardening, never a verdict
            ev["reservation_probe"] = _reservation_probe(acct)
        except Exception as exc:  # noqa: BLE001
            ev["reservation_probe"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return ev


def _reservation_probe(acct: Account) -> dict:
    """Can one process hold ``127.0.0.1:Q`` (exclusive, listening) and also ``0.0.0.0:Q`` (exclusive, not
    listening), in either order, and does that keep the second account off both? Fresh ports, not the product's."""
    import socket

    excl = getattr(socket, "SO_EXCLUSIVEADDRUSE", -5)
    out: dict = {}
    for order, steps in (("specific_first", (("127.0.0.1", True), ("0.0.0.0", False))),
                         ("wildcard_first", (("0.0.0.0", False), ("127.0.0.1", True)))):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        held, res = [], {"port": port}
        try:
            for host, listen in steps:
                sock = socket.socket()
                try:
                    sock.setsockopt(socket.SOL_SOCKET, excl, 1)
                    sock.bind((host, port))
                    if listen:
                        sock.listen(8)
                    held.append(sock)
                    res[host] = "BOUND"
                except OSError as exc:
                    sock.close()
                    res[host] = f"refused {getattr(exc, 'winerror', None)}"
            if len(held) == 2:
                res["second_account"] = acct.run("bind", str(port)).get("binds")
        finally:
            for sock in held:
                sock.close()
        out[order] = res
    return out


def _squat_during(run, acct: Account, port: int, sender, place_id: str, tag: str, notes: int = 3) -> dict:
    """Hold ``port`` as the second account (helper ``squat``) while ``sender`` sends ``notes`` notes."""
    squat = acct.start("squat", str(port), "900")  # ends early on the .stop file written after the sends
    ready = pathlib.Path(str(squat[1]) + ".ready")
    deadline = time.monotonic() + 30
    while not ready.exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    out: dict = {"port": port, "squat_ready": ready.exists(), "sends": []}
    try:
        if ready.exists():
            for i in range(notes):
                note = f"Synthetic note while another account listens on port {port} #{i} [{tag}-{i}]"
                sender.script("send_note", place_id=place_id, text=note, final=f"{tag}-{i}")
                res = sender.run_task(f"Send note {i} [{tag}-{i}]", timeout=300)
                out["sends"].append(str((res.get("stored") or {}).get("result") or "")[:200])
    finally:
        pathlib.Path(str(squat[1]) + ".stop").write_text("", encoding="utf-8")
    out["squatter"] = acct.wait(squat, timeout=120)
    assert "error" not in out["squatter"], f"the squatter left no result, nothing proven: {out['squatter']}"
    return out


def _door_holders(run) -> tuple[int, set, set]:
    """The Windows door's port, read from an owned ssh.exe's ``-R <sock>:127.0.0.1:<door_port>``; the owned ssh.exe
    whose ``-R`` delivers there (the tunnels: each holds its own handle to the door listener); every owned ssh.exe."""
    import re

    owned, door_port, holders = run.owned(), 0, set()
    for proc in owned:
        if m := re.search(r"-R\s+\S+:127\.0\.0\.1:(\d+)", str(proc.get("CommandLine") or "")):
            door_port = door_port or int(m[1])
            if int(m[1]) == door_port:
                holders.add(proc["ProcessId"])
    assert door_port, "the Windows door port is not discoverable from the owned ssh.exe"
    return door_port, holders, {p["ProcessId"] for p in owned}


def _door_port(run) -> int:
    return _door_holders(run)[0]


def door_port_held(run, ev: dict) -> dict:
    """The door keeps its address while a tunnel ssh.exe that delivers to it lives (ARCHITECTURE ch.12).

    Each tunnel ssh.exe holds its own handle to the door's exclusive listener (round 7), so through the product's
    own Quit and through an abrupt kill of the server tree alike: no sample may show such an ssh.exe alive while the
    door port is not listening, no owned ssh.exe may outlive the stop, and the port is free once they are gone.
    Each stop is followed by a restart and a reopened link. Evidence is written into ``ev`` as it is gathered."""
    until = run.until  # the running coordinator's, stretched by --slow (an import would get a fresh SLOW = 1.0)

    for case in ("graceful", "abrupt"):
        until(run.channel_up, 240, label=f"channel up before the {case} stop")
        door_port, holders, owned = _door_holders(run)
        assert holders, f"no tunnel ssh.exe to watch before the {case} stop"
        action = (lambda: run.win.quit_graceful(120)) if case == "graceful" else run.win.stop
        ev[case] = got = _sample_stop(action, door_port, holders, owned)
        run.win.start()
        assert "sampler_error" not in got["marks"], f"{case}: the sampler failed, nothing proven: {got['marks']}"
        assert got["listening_before"], f"{case}: the door port {door_port} was not listening before the stop"
    until(run.channel_up, 240, label="channel up after n3")
    assert ev["graceful"]["action"].get("graceful"), (
        f"the product's Quit did not finish by itself: {ev['graceful']['action']}")
    for case in ("graceful", "abrupt"):
        got = ev[case]
        assert got["samples"] >= 5, f"{case}: too few samples to judge: {got['samples']}"
        assert not got["violation_count"], (f"{case}: a tunnel ssh.exe was alive while the door port was not "
                                            f"listening: {got['violations'][:5]}")
        assert not got["owned_left"], f"{case}: an owned ssh.exe outlived the stop: {got['owned_left']}"
        assert got["free_at_end"], f"{case}: the door port was still listening after every owned ssh.exe ended"
    return ev


def _sample_stop(action, door_port: int, holders: set, owned: set) -> dict:
    """Sample (door port listening, tunnel ssh.exe alive) every ~20 ms from before ``action`` until 3 s after it.

    Alive is an exit code still STILL_ACTIVE (259), read through a handle opened before the stop. Windows sets the
    exit code when a process's last thread ends and only then runs down its handles (the door listener's among
    them), so an ssh.exe judged gone may still hold the port for a moment, never the reverse. The handle also pins
    the process object: a reused PID cannot pass for it, and an exited ssh.exe whose object is still referenced
    (by its Job or the server's Popen) is not taken for a live one."""
    import _winapi
    import threading

    import psutil

    handles: dict = {}
    for pid in owned:
        try:
            handles[pid] = _winapi.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        except OSError:
            pass  # gone already: it cannot be alive at any sample

    def alive(pids) -> list:
        return [pid for pid in sorted(pids) if pid in handles and _winapi.GetExitCodeProcess(handles[pid]) == 259]

    def listening() -> bool:
        return any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == door_port
                   for c in psutil.net_connections(kind="tcp"))

    samples, violations, marks, stop, t0 = [], [], {}, threading.Event(), time.monotonic()

    def sampler() -> None:
        try:
            while not stop.is_set():
                # The port first, then the processes: an exit code never returns to 259, so "alive" read after
                # "not listening" proves that both held at the moment of the port read.
                port_open = listening()
                live = alive(holders)
                t = round(time.monotonic() - t0, 3)
                samples.append((t, port_open, len(live)))
                if live and not port_open:
                    violations.append({"t": t, "holders_alive": live})
                if not port_open:
                    marks.setdefault("port_free_at", t)
                if not live:
                    marks.setdefault("holders_gone_at", t)
                time.sleep(0.02)
        except Exception as exc:  # noqa: BLE001 - reported: a sampler that died proves nothing
            marks["sampler_error"] = f"{type(exc).__name__}: {exc}"[:300]

    thread = threading.Thread(target=sampler, name="n3-sampler", daemon=True)
    thread.start()
    try:
        time.sleep(0.5)
        marks["stop_called_at"] = round(time.monotonic() - t0, 3)
        result = action()
        marks["stop_returned_at"] = round(time.monotonic() - t0, 3)
        time.sleep(3)
    finally:
        stop.set()
        thread.join(10)
        left = alive(owned)  # before the handles close: a closed handle would hide a survivor
        for handle in handles.values():
            _winapi.CloseHandle(handle)
    gone, free = marks.get("holders_gone_at"), marks.get("port_free_at")
    return {"door_port": door_port, "holders": sorted(holders), "owned": sorted(owned), "action": result,
            "samples": len(samples), "listening_before": bool(samples) and samples[0][1],
            "violation_count": len(violations), "violations": violations[:20], "marks": marks, "owned_left": left,
            "free_at_end": bool(samples) and not samples[-1][1],
            "free_before_gone_s": round(gone - free, 3) if gone is not None and free is not None and free < gone else 0,
            "first_samples": samples[:3], "last_samples": samples[-3:]}


def config_forwards(run) -> dict:
    """An alias that carries LocalForward must be refused before any ssh.exe opens the forward port. ``qualfwd`` is
    ``qualpeer`` plus the forward (same guest, key and known_hosts, ``prepare.alias_block``): run 3 wrote it without
    the run's key, so the product answered 401 auth_required at the remote invitation and never reached the tunnel."""
    import prepare

    cfg = pathlib.Path(os.environ["USERPROFILE"]) / ".ssh" / "config"
    original = cfg.read_text(encoding="utf-8")
    hostile = "\n" + prepare.alias_block("qualfwd", cfg.parent, "  LocalForward 19999 127.0.0.1:8765\n")
    try:
        cfg.write_text(original + hostile, encoding="utf-8")
        # The harness's own precondition: the alias signs in. Forwards are cleared, so this probe opens none.
        probe = subprocess.run([SYSTEM_SSH, "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes", "qualfwd", "true"],
                               capture_output=True, text=True, timeout=300)
        assert probe.returncode == 0, f"harness: alias qualfwd does not sign in (rc {probe.returncode}): {probe.stderr[-400:]}"
        res = run.win.api_status("POST", "/api/peer-links/connect-ssh", {
            "ssh_alias": "qualfwd", "may_start": False, "remote_may_start": False, "label": "fwd", "own_label": "w"})
        listening = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                                    "(Get-NetTCPConnection -LocalPort 19999 -State Listen -ErrorAction "
                                    "SilentlyContinue | Measure-Object).Count"], capture_output=True, text=True)
        ev = {"status": res.get("status"), "body": res.get("body") or res, "port_19999_listeners": listening.stdout.strip()}
        assert ev["status"] == 400 and "ssh_config_forwards" in json.dumps(ev["body"]), ev
        assert ev["port_19999_listeners"] in ("0", ""), ev
        return ev
    finally:
        cfg.write_text(original, encoding="utf-8")
