"""Negative controls of PLAN.md §5 that need a second local Windows account, a hostile SSH config or a sampled stop.

The second account is created with a random password (never written to the report), runs small Python
helpers through CreateProcessWithLogonW (the method Gate 0 G0-d proved on windows-2022/2025) and is
deleted afterwards. Helpers write JSON into a shared scratch folder the coordinator reads.
n3 samples the door's exact address 127.0.0.1:P with psutil (a Windows dependency of the product, so present in the
venv the coordinator runs in) and the owned ssh.exe through process handles opened before the stop (their exit code).
Its ``held`` stop keeps the tunnels' Job open through a handle duplicated from the server, so the tunnel ssh.exe
outlive the killed server for as long as the harness needs. The server's Job handles are found in ntdll's system
handle listing (``NtQuerySystemInformation`` class 64, SystemExtendedHandleInformation: outside the SDK documentation,
stable since Windows XP and what Process Explorer and handle.exe read); only Job handles are duplicated.
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import re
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
elif mode == "wild":  # only the wildcard 0.0.0.0:P; logs every connection it accepts and the marker line it read
    port, seconds = int(sys.argv[3]), float(sys.argv[4]); res["bound"] = None; res["accepted"] = []; total = 0
    for opt in (None, socket.SO_REUSEADDR):
        s = socket.socket()
        try:
            if opt is not None:
                s.setsockopt(socket.SOL_SOCKET, opt, 1)
            s.bind(("0.0.0.0", port)); s.listen(16); res["bound"] = f"0.0.0.0 reuse={opt is not None}"; break
        except OSError as e:
            s.close(); res.setdefault("bind_errors", []).append(f"reuse={opt is not None}: {getattr(e, 'winerror', None)}")
    if res["bound"]:  # .ready names the pid that issued the bind: the interpreter itself, behind any venv launcher
        res["pid"] = os.getpid()
        log = open(out + ".accepts", "w", encoding="utf-8")  # one JSON event per line, flushed as it happens

        def note(**event):
            log.write(json.dumps(event) + "\n"); log.flush()

        note(event="bound", t=time.monotonic(), pid=res["pid"], bound=res["bound"],
             clock=time.get_clock_info("monotonic").implementation)
        with open(out + ".ready.tmp", "w") as fh:
            fh.write(str(res["pid"]))
        os.replace(out + ".ready.tmp", out + ".ready")
        s.settimeout(0.2); end = time.monotonic() + seconds; stopping = None
        while time.monotonic() < end and (stopping is None or time.monotonic() < stopping):
            if stopping is None and os.path.exists(out + ".stop"):
                stopping = time.monotonic() + 1.0  # what is already queued is still accepted
            try:
                c, addr = s.accept()
            except OSError:
                continue
            t = time.monotonic()
            try:
                local = list(c.getsockname()[:2])
            except OSError:
                local = None
            # The sender's marker line (the harness's _probe), read for up to 5 s; the accept is logged with what
            # was read, ``t`` still the moment of the accept.
            data = b""; c.settimeout(0.2); until = time.monotonic() + 5.0
            while b"\n" not in data and len(data) < 256 and time.monotonic() < until:
                try:
                    d = c.recv(256 - len(data))
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not d: break
                data += d
            note(event="accept", t=t, peer=[addr[0], addr[1]], local=local,
                 data=data.split(b"\n")[0].strip().decode("ascii", "replace")[:128])
            res["accepted"].append(addr[1]); total += len(data)
            c.close()
        s.close()
        note(event="end", t=time.monotonic(), accepted=len(res["accepted"]))
        log.close()
    res["bytes"] = total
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
    Evidence is written into ``ev`` as it is gathered.

    It needs the channel up, as n3 and s7 do: in run 8 the channel was down when N1 started and the bare read of
    the channel's descriptor raised StopIteration, which named nothing."""
    run.until(run.channel_up, 240, label="channel up before N1")
    info = run.win.info()
    data = pathlib.Path(info["data_dir"])
    descriptors = sorted(data.joinpath("state", "peer").glob("l-*.json"))
    assert descriptors, f"the channel shows up, yet {data / 'state' / 'peer'} holds no channel descriptor l-*.json"
    descriptor = descriptors[0]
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
    """The door keeps its exact address 127.0.0.1:P while a tunnel ssh.exe that delivers to it lives (ARCHITECTURE
    ch.12); a 0.0.0.0:P row belongs to someone else and never counts.

    Each tunnel ssh.exe inherits its own handle to the door's exclusive listener (an explicit handle list, round 8).
    Three stops, each followed by a restart and a reopened link: the product's own Quit, an abrupt kill of the server,
    and ``held``, the same kill while the harness keeps the tunnels' Job open so that they outlive the server.
    Judged fail-closed (round 12): PASS needs a positive record of every element, and a missing record, an error or an
    unexpected owner fails with its reason. In each stop every sample must read the table and show 127.0.0.1:P as the
    door's own: exactly one LISTEN row, under the server's PID (Windows keeps the creator's PID on the row, even after
    it died: QUAL-7 read the killed server's PID there twice while its tunnel lived), pinned by a handle opened before
    the stop; or no row, with every holder's exit proven by its signalled handle (``_sample_stop``). No owned ssh.exe
    may outlive the stop, and the address is free once they are gone. After the server died, ``held`` also proves that
    the address stays the door's own for as long as the holders live and no longer, and that a second account's
    listener on 0.0.0.0:P, bound after the kill, receives no connection made to 127.0.0.1:P meanwhile but does receive
    the control made once they are gone, each recognised by its own marker in the helper's record (``_judge_held``).
    Round 17b: Windows closes a terminating ssh.exe's handles before it signals its process object. In the abrupt
    stop, a sample with no row while a holder looks alive is therefore tolerated, but only inside the teardown window
    ``_judge_teardown`` defines: the server already signalled, no LISTEN row of any owner on port P, and every such
    holder signalled within 0.25 s. Such samples are recorded under ``abrupt.teardown_window``. One whose window is
    unobserved makes n3 NOT PROVEN, never PASS. The graceful and held stops are judged as before.
    Evidence is written into ``ev`` as it is gathered."""
    until = run.until  # the running coordinator's, stretched by --slow (an import would get a fresh SLOW = 1.0)

    for case in ("graceful", "abrupt", "held"):
        until(run.channel_up, 240, label=f"channel up before the {case} stop")
        door_port, holders, owned = _door_holders(run)
        assert holders, f"no tunnel ssh.exe to watch before the {case} stop"
        try:
            if case == "held":
                ev[case] = {"window": (window := {})}  # kept if the window fails half way
                ev[case] = got = _held_stop(run, door_port, holders, owned, window)
            else:
                server_pid = _server_pid(run)
                action = (lambda: run.win.quit_graceful(120)) if case == "graceful" else run.win.stop
                ev[case] = got = _sample_stop(action, door_port, holders, owned, server_pid=server_pid,
                                              teardown=case == "abrupt")
        finally:
            run.win.start()  # a no-op for a server that is still up; s7 needs it either way
        assert "sampler_error" not in got["marks"], f"{case}: the sampler failed, nothing proven: {got['marks']}"
        assert got["listening_before"], f"{case}: 127.0.0.1:{door_port} was not proven listening before the stop"
    until(run.channel_up, 240, label="channel up after n3")
    _judge_stops(run, ev)
    return ev


def _judge_stops(run, ev: dict) -> None:
    """``door_port_held``'s verdict on the three stops' records once all three ran (round 17b moved it here unchanged,
    plus the teardown window's NOT PROVEN, so a saved record can be judged again by the same code)."""
    assert ev["graceful"]["action"].get("graceful"), (
        f"the product's Quit did not finish by itself: {ev['graceful']['action']}")
    for case in ("graceful", "abrupt", "held"):
        got, port = ev[case], ev[case]["door_port"]
        assert not got["handle_errors"], (
            f"{case}: no handle to PID(s) the proof needs, so the row's owner or their exit is not proven: "
            f"{got['handle_errors']}")
        assert got["samples"] >= 5, f"{case}: too few samples to judge: {got['samples']}"
        assert not got["violation_count"], (
            f"{case}: {got['violation_count']} violation(s): 127.0.0.1:{port} not proven the door's own (a failed "
            f"table read, a row of a PID other than the server's {got['server_pid']}, a holder's state unknown, no row "
            f"while a tunnel ssh.exe lived, or a row back after it was free): {got['violations'][:5]}")
        assert not got["owned_left"], (
            f"{case}: an owned ssh.exe outlived the stop or its end is not proven: {got['owned_left']}")
        assert got["free_at_end"], f"{case}: 127.0.0.1:{port} still listened after every owned ssh.exe ended"
    _judge_held(ev["held"])
    # Last: a failure anywhere above outranks an unproven sample. Without a teardown_window nothing was tolerated, so
    # every such sample was counted as a violation above.
    window = ev["abrupt"].get("teardown_window")
    if isinstance(window, dict) and window.get("unproven"):
        unproven = json.dumps(window["unproven"], default=str)[:1200]
        raise _not_proven(run, "abrupt: sample(s) with no 127.0.0.1 row while a tunnel looked alive whose teardown "
                               f"window is not proven (_judge_teardown): {unproven}")


_MARKER_RE = {"probe": re.compile(r"N3-PROBE-[0-9a-f]{16}"), "control": re.compile(r"N3-CONTROL-[0-9a-f]{16}")}


def _need(ok, why: str, evidence=None) -> None:
    """One element of ``held``'s proof (``_judge_held``): fails with what was not proven and the record it read."""
    if not ok:
        raise AssertionError(f"held: {why}"
                             + ("" if evidence is None else f": {json.dumps(evidence, default=str)[:700]}"))


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _pid(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _door_rows_exact(rows, server_pid: int) -> bool:
    """``rows`` show exactly one 127.0.0.1:P LISTEN row, and it is the server's."""
    return isinstance(rows, list) and [r for r in rows if isinstance(r, list) and r[:1] == ["127.0.0.1"]] == [
        ["127.0.0.1", server_pid]]


def _judge_held(got: dict) -> None:
    """The claims only ``held`` can make (``door_port_held``), judged fail-closed: each element needs its own positive
    record, and a missing, unreadable or unexpected one fails with its reason.

    Exact owners. The handles this harness opened before the kill (``_JobHold``, ``_sample_stop``) pin the server's PID
    and each holder's, so no other process can carry them. Windows keeps a socket's creator on its rows (QUAL-7 read
    the killed server's PID on 127.0.0.1:P twice while its tunnel lived), so every table read of the window must show
    exactly one 127.0.0.1:P LISTEN row, the server's. The row of the probe connection's other end, read while it was
    open, must carry the server's PID or a holder's of this link (Windows does not document which of them a connection
    still queued at the listener carries); PID 0, 4, another PID or no row proves nothing.
    Markers. The probe and the control each send their own random line, and the second account's helper logs the line
    it read from every connection it accepted (``HELPER`` ``wild``). Its record must show exactly one accept, carrying
    the control's marker, and no probe marker; its end must count that one accept; and its events must stand in the
    window's order: the server's death, the helper's bind, the probe, the release, the holders' end, 127.0.0.1:P free,
    the control, the control's accept, the helper's end. The sampler (``_sample_stop``) adds every ~20 ms around all
    of it."""
    w = got.get("window") if isinstance(got, dict) else None
    _need(isinstance(w, dict), "no record of the window, nothing proven", got)
    port, server, holders = got.get("door_port"), w.get("server_pid"), got.get("holders")
    _need(_pid(port) and _pid(server) and isinstance(holders, list) and holders and all(_pid(h) for h in holders),
          "the door port, the server's PID or this link's holders are not recorded",
          {"door_port": port, "server_pid": server, "holders": holders})
    holders = sorted(holders)
    door = {server, *holders}
    # Pinned PIDs: a handle to each, opened before the kill.
    handled = got.get("handled")
    _need(got.get("handle_errors") == [] and isinstance(handled, list) and door <= set(handled),
          f"the server's PID or a holder's is not pinned by a handle opened before the kill (needed {sorted(door)})",
          {"handled": handled, "handle_errors": got.get("handle_errors")})
    _need(w.get("holders_in_held_jobs") == holders, "the held Jobs do not hold exactly this link's holders",
          {"holders_in_held_jobs": w.get("holders_in_held_jobs"), "holders": holders})
    # The server died; the holders lived through the probe (an exit is never undone: alive after it, alive at it).
    for key in ("server_exit_code", "server_exit_code_after_probe"):
        _need(isinstance(w.get(key), int) and w.get(key) != 259, f"the server's death is not proven ({key})",
              w.get(key))
    for key in ("holders_alive_after_kill", "holders_alive_after_probe"):
        _need(w.get(key) == holders, f"not every holder {holders} was proven alive ({key})", w.get(key))
    _need(_door_rows_exact(w.get("rows_after_kill"), server),
          f"after the kill, 127.0.0.1:{port} was not exactly one LISTEN row of the server {server}",
          w.get("rows_after_kill"))
    # The second account's listener, admitted once by the stored wait (_await_wildcard).
    wait = w.get("squatter_wait") if isinstance(w.get("squatter_wait"), dict) else {}
    pid = wait.get("pid")
    _need(wait.get("ready") is True and _pid(pid) and _num(wait.get("after_s")) and _num(wait.get("timeout_s"))
          and wait["after_s"] < wait["timeout_s"] and ["0.0.0.0", pid] in (wait.get("rows") or []),
          f"the second account's 0.0.0.0:{port} was not confirmed (its .ready pid and that pid's LISTEN row) before "
          f"the wait's deadline, so no probe proves anything", wait)
    _need(_door_rows_exact(wait.get("rows"), server),
          f"in the table that admitted the probe, 127.0.0.1:{port} was not exactly one LISTEN row of the server",
          wait.get("rows"))
    # The markers, one per connection.
    markers = w.get("markers") if isinstance(w.get("markers"), dict) else {}
    pm, cm = markers.get("probe"), markers.get("control")
    _need(isinstance(pm, str) and _MARKER_RE["probe"].fullmatch(pm) and isinstance(cm, str)
          and _MARKER_RE["control"].fullmatch(cm), "the probe's and the control's own markers are not recorded",
          markers)
    # The probe: connected, its marker handed over, the table read while it was open.
    probe = w.get("probe") if isinstance(w.get("probe"), dict) else {}
    _need(probe.get("connected") is True and probe.get("marker") == pm and probe.get("sent") is True
          and _num(probe.get("t0")) and _pid(probe.get("client_port")),
          f"the probe to 127.0.0.1:{port} did not connect and send its own marker", probe)
    _need(_door_rows_exact(probe.get("rows"), server) and ["0.0.0.0", pid] in probe["rows"],
          f"in the table read while the probe was open, 127.0.0.1:{port} was not exactly one LISTEN row of the "
          f"server, or the second account's 0.0.0.0:{port} row of pid {pid} was missing", probe.get("rows"))
    conn = probe.get("conn")
    pids = [r[1] for r in conn if isinstance(r, list) and len(r) == 2] if isinstance(conn, list) else []
    _need(pids and len(pids) == len(conn) and all(_pid(p) and p in door for p in pids),
          f"the probe connection's other end is not attributed to the door: its row must carry the server's PID "
          f"{server} or a holder's {holders} (PID 0, 4, another PID or no row proves nothing)", conn)
    w["probe_acceptor"] = f"door: PID {sorted(set(pids))}"
    # The release: the holders' end, 127.0.0.1:P free within 5 s of it (as measured), then the control.
    released, gone, free = w.get("released_t"), w.get("holders_gone_t"), w.get("free_t")
    _need(_num(released) and _num(gone) and _num(free), f"the release, the holders' end or the release of "
          f"127.0.0.1:{port} is not recorded", {"released_t": released, "holders_gone_t": gone, "free_t": free})
    _need(isinstance(w.get("released"), list) and w["released"] and all(x is True for x in w["released"]),
          "the held Jobs were not ended (TerminateJobObject)", w.get("released"))
    measured = free - gone  # as measured, never rounded (R10-astra F1)
    _need(measured <= 5, f"127.0.0.1:{port} did not go within 5 s of the tunnels ({measured!r} s)",
          {"holders_gone_t": gone, "free_t": free})
    after = w.get("rows_after_release")
    _need(isinstance(after, list) and not [r for r in after if isinstance(r, list) and r[:1] == ["127.0.0.1"]],
          f"127.0.0.1:{port} still listened after the release", after)
    control = w.get("control") if isinstance(w.get("control"), dict) else {}
    _need(control.get("connected") is True and control.get("marker") == cm and control.get("sent") is True
          and _num(control.get("t0")) and _pid(control.get("client_port")),
          f"the control to 127.0.0.1:{port} did not connect and send its own marker", control)
    # The second account's own record (HELPER ``wild``, read by _read_accepts).
    log = w.get("squatter_log")
    events = log.get("events") if isinstance(log, dict) and "error" not in log else None
    _need(isinstance(events, list) and events and all(isinstance(e, dict) for e in events),
          "the second account's own record of what it accepted is missing or unreadable, nothing proven", log)
    kinds = [e.get("event") for e in events]
    _need(kinds[0] == "bound" and kinds[-1] == "end" and kinds.count("bound") == 1 and kinds.count("end") == 1,
          "the second account's record does not run from one bind to one end", kinds)
    bound, end = events[0], events[-1]
    _need(bound.get("pid") == pid and str(bound.get("bound") or "").startswith("0.0.0.0")
          and isinstance(w.get("clock"), str) and bound.get("clock") == w["clock"],
          f"the record's bind is not the .ready pid {pid}'s on 0.0.0.0:{port}, on the harness's clock "
          f"{w.get('clock')!r}", bound)
    times = [e.get("t") for e in events]
    _need(all(_num(t) for t in times) and times == sorted(times), "the record's times are not in order", times)
    accepts = [e for e in events if e.get("event") == "accept"]
    _need(end.get("accepted") == len(accepts),
          f"the record's end counts {end.get('accepted')!r} accepts, its lines {len(accepts)}", end)
    seen_probe = [e for e in accepts if "N3-PROBE-" in str(e.get("data"))]
    _need(not seen_probe, f"the second account read a probe's marker: it received a connection made to "
          f"127.0.0.1:{port} while the tunnels lived", seen_probe)
    _need(len(accepts) == 1 and accepts[0].get("data") == cm,
          "the second account did not accept exactly one connection, the one carrying the control's marker", accepts)
    taken = accepts[0]
    _need(taken.get("peer") == ["127.0.0.1", control["client_port"]] and taken.get("local") == ["127.0.0.1", port],
          "the control's accept does not show the control's own addresses", taken)
    # The window's order, on the one monotonic clock. Non-decreasing: every step follows the one before it in this
    # program or in the helper, or is the reply to it, and two readings may share a tick. Python 3.12's
    # time.monotonic() on Windows is GetTickCount64 (about 15.6 ms ticks; QueryPerformanceCounter from 3.13), and
    # QUAL-7 read the holders' end in the release's tick (holders_gone_s 0.0). Which connection an accept is, is
    # proven by its marker and addresses above; the order proves when.
    chain = [("the server's death", w.get("killed_t")), ("the helper's bind", bound["t"]), ("the probe", probe["t0"]),
             ("the release", released), ("the holders' end", gone), (f"127.0.0.1:{port} free", free),
             ("the control", control["t0"]), ("the control's accept", taken["t"]), ("the helper's end", end["t"])]
    _need(all(_num(t) for _name, t in chain) and all(a[1] <= b[1] for a, b in zip(chain, chain[1:])),
          "the window's events are not in order (death <= bind <= probe <= release <= holders' end <= free <= "
          "control <= its accept <= the helper's end)", chain)
    squatter = w.get("squatter") if isinstance(w.get("squatter"), dict) else {}
    _need(str(squatter.get("bound") or "").startswith("0.0.0.0") and squatter.get("pid") == pid
          and squatter.get("accepted") == [control["client_port"]],
          "the helper's result disagrees with its own record (its bind, pid or the one accepted connection)", squatter)


def _held_stop(run, door_port: int, holders: set, owned: set, window: dict) -> dict:
    """The abrupt kill while the tunnels' Job is held open (``door_port_held``): the window after the server's death
    is the harness's to measure, then it ends the Job itself (kill-on-close semantics, same as the product's).
    ``window`` is filled as facts arrive."""
    server_pid = _server_pid(run)
    window["server_pid"] = server_pid
    with Account() as acct, _JobHold(server_pid, holders) as hold:
        window.update(held_jobs=len(hold.jobs), holders_in_held_jobs=sorted(hold.covered))
        assert hold.covered == set(holders), (f"harness: the tunnels' Job could not be held open (holders "
                                              f"{sorted(holders)}, held {sorted(hold.covered)})")

        def during(alive) -> None:  # ``alive`` raises when a holder's state is unknown (``_sample_stop``)
            window["server_exit_code"] = hold.server_exit_code(wait=30)
            window["killed_t"] = time.monotonic()  # the server's death has been read by now (judged with its code)
            window["rows_after_kill"] = _listen_rows(door_port)
            window["holders_alive_after_kill"] = alive(holders)
            # The helper runs this interpreter too; its times are comparable only on the same clock (judged).
            window["clock"] = time.get_clock_info("monotonic").implementation
            # Each connection carries its own random line; the judge recognises them in the helper's record by it.
            window["markers"] = markers = {"probe": f"N3-PROBE-{secrets.token_hex(8)}",
                                           "control": f"N3-CONTROL-{secrets.token_hex(8)}"}
            squat = acct.start("wild", str(door_port), "300")
            try:  # the helper is stopped and its result and record read whatever the wait raises
                # Decided once: nothing below reads .ready again, so a helper ready after the deadline admits no probe.
                window["squatter_wait"] = wait = _await_wildcard(pathlib.Path(str(squat[1]) + ".ready"), door_port)
                # Without the second account's wildcard listener the probe proves nothing; the judge fails it.
                window["probe"] = (_probe(door_port, marker=markers["probe"], read_table=True) if wait["ready"]
                                   else {"skipped": wait["reason"]})
                time.sleep(2)  # a connection the squatter could take is taken by now: it polls every 0.2 s
                window["holders_alive_after_probe"] = alive(holders)
                window["server_exit_code_after_probe"] = hold.server_exit_code()
                window["released_t"] = released = time.monotonic()
                window["released"] = hold.release()
                window["holders_gone_t"] = gone = _first_true(lambda: not alive(holders), 20)
                window["free_t"] = free = _first_true(
                    lambda: not any(ip == "127.0.0.1" for ip, _pid in _listen_rows(door_port)), 10)
                # Shown; the judge takes free_t - holders_gone_t itself, unrounded (R10-astra F1).
                window["holders_gone_s"] = None if gone is None else round(gone - released, 3)
                window["row_gone_after_holders_s"] = None if gone is None or free is None else round(free - gone, 3)
                window["rows_after_release"] = _listen_rows(door_port)
                window["control"] = _probe(door_port, marker=markers["control"])
                time.sleep(1)
            finally:
                pathlib.Path(str(squat[1]) + ".stop").write_text("", encoding="utf-8")
                window["squatter"] = acct.wait(squat, timeout=60)
                window["squatter_log"] = _read_accepts(pathlib.Path(str(squat[1]) + ".accepts"))

        got = _sample_stop(run.win.stop, door_port, holders, owned, server_pid=server_pid, during=during)
    got["window"] = window
    return got


def _server_pid(run) -> int:
    """The Windows server's PID: the creator Windows keeps on the door's LISTEN row."""
    info = run.win.info()
    pid = info.get("server_pid")
    assert isinstance(pid, int) and pid > 0, (
        f"harness: the Windows side names no server PID (server_pid={pid!r}, phase={info.get('phase')!r})")
    return pid


def _read_accepts(path: pathlib.Path) -> dict:
    """The ``wild`` helper's own record (``HELPER``): one JSON event per line, ``bound`` first (its pid, address and
    clock), an ``accept`` for each connection it accepted (peer and local address, the marker line it read as
    ``data``), ``end`` once the listener closed (how many it accepted). ``{"error": ...}`` if the file is missing or a
    line is not such an event, so the judge fails it."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}

    def address(value) -> bool:
        return (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)
                and not isinstance(value[1], bool))

    shapes = {"bound": lambda e: (_pid(e.get("pid")) and isinstance(e.get("bound"), str)
                                  and isinstance(e.get("clock"), str)),
              "accept": lambda e: address(e.get("peer")) and (e.get("local") is None or address(e["local"]))
              and isinstance(e.get("data"), str),
              "end": lambda e: isinstance(e.get("accepted"), int) and not isinstance(e["accepted"], bool)}
    events: list = []
    for n, line in enumerate(lines, 1):
        try:
            event = json.loads(line)
            ok = (isinstance(event, dict) and event.get("event") in shapes and _num(event.get("t"))
                  and shapes[event["event"]](event))
        except ValueError:
            ok = False
        if not ok:
            return {"error": f"line {n} is not a helper event: {line[:200]!r}", "events": events}
        events.append(event)
    return {"events": events}


def _await_wildcard(ready: pathlib.Path, door_port: int, timeout: float = 60) -> dict:
    """Wait up to ``timeout`` s for the second account's ``wild`` helper (``_held_stop``) and decide once.

    Ready: the pid its ``.ready`` names and that pid's 0.0.0.0:P LISTEN row were both read before a clock reading still
    under the deadline, so both reads precede the deadline. A reading at or past the deadline ends the wait as a
    failure with its reason, even when the reads just before it saw both. Nothing reads ``.ready`` afterwards, so a
    helper that becomes ready later admits no probe. ``rows`` is the table of the last read, the one that admits it."""
    start = time.monotonic()
    deadline = start + timeout
    while True:
        pid = _ready_pid(ready)
        rows = _listen_rows(door_port) if pid is not None else []
        seen = time.monotonic()  # after the reads
        confirmed = pid is not None and ["0.0.0.0", pid] in rows
        out = {"ready": confirmed and seen < deadline, "timeout_s": timeout, "after_s": seen - start, "pid": pid,
               "rows": rows}
        if out["ready"]:
            return out
        if seen >= deadline:
            if pid is None:
                why = "the helper wrote no .ready with its pid"
            elif confirmed:
                why = f"the .ready pid {pid} and its 0.0.0.0:{door_port} LISTEN row were read only by {seen - start:.3f} s"
            else:
                why = f"the .ready pid {pid} had no 0.0.0.0:{door_port} LISTEN row"
            out["reason"] = f"expired after {timeout:g} s: {why}"
            return out
        time.sleep(0.2)


def _ready_pid(ready: pathlib.Path):
    """The pid a helper wrote (atomically) into its ``.ready`` file; ``None`` when it never became ready."""
    try:
        return int(ready.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _first_true(pred, timeout: float):
    """The monotonic time ``pred`` first held, polled every 50 ms; ``None`` if it never did within ``timeout``."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return time.monotonic()
        time.sleep(0.05)
    return None


def _listen_rows(door_port: int, conns=None) -> list:
    """``[address, pid]`` of every LISTEN row on ``door_port``; Windows keeps a socket's creator as its pid."""
    import psutil

    conns = psutil.net_connections(kind="tcp") if conns is None else conns
    return [[c.laddr.ip, c.pid] for c in conns
            if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == door_port]


def _probe(port: int, marker: str, read_table: bool = False) -> dict:
    """One connection to 127.0.0.1:``port`` from a client port bound first, carrying its own ``marker`` line: a
    listener that accepts it logs that line (``HELPER`` ``wild``), and the judge recognises the connection by it.
    ``t0`` is the clock just before it connects. With ``read_table`` the TCP table is read while the connection is
    open and before the marker is sent (``_probe_table``); an error there is raised, so n3 fails. ``sent`` is True
    once the whole line was handed to the connection."""
    import socket

    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        out: dict = {"client_port": sock.getsockname()[1], "marker": marker, "sent": False}
        sock.settimeout(5)
        out["t0"] = time.monotonic()
        try:
            sock.connect(("127.0.0.1", port))
            out["connected"] = True
        except OSError as exc:
            out.update(connected=False, error=f"{type(exc).__name__}: {exc}"[:200])
            return out
        if read_table:
            out.update(_probe_table(port, out["client_port"]))
        try:
            sock.sendall(marker.encode("ascii") + b"\r\n")
            out["sent"] = True
        except OSError as exc:
            out["send_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out
    finally:
        sock.close()


def _probe_table(port: int, client_port: int) -> dict:
    """One TCP table read while the probe's connection is open: the LISTEN rows on ``port`` (``rows``) and
    ``[status, pid]`` of each row of the connection's other end, 127.0.0.1:``port`` to 127.0.0.1:``client_port``
    (``conn``), the end a listener's queue or an accepting process holds."""
    import psutil

    conns = psutil.net_connections(kind="tcp")
    other_end = [[c.status, c.pid] for c in conns
                 if c.laddr and c.raddr and tuple(c.laddr[:2]) == ("127.0.0.1", port)
                 and tuple(c.raddr[:2]) == ("127.0.0.1", client_port)]
    return {"rows": _listen_rows(port, conns), "conn": other_end, "prober_pid": os.getpid()}


class _HandleEntry(ctypes.Structure):  # SYSTEM_HANDLE_TABLE_ENTRY_INFO_EX
    _fields_ = [("Object", ctypes.c_void_p), ("UniqueProcessId", ctypes.c_size_t), ("HandleValue", ctypes.c_size_t),
                ("GrantedAccess", wintypes.ULONG), ("CreatorBackTraceIndex", wintypes.USHORT),
                ("ObjectTypeIndex", wintypes.USHORT), ("HandleAttributes", wintypes.ULONG), ("Reserved", wintypes.ULONG)]


def _system_handles() -> list:
    """Every open handle on this machine: ``NtQuerySystemInformation(SystemExtendedHandleInformation = 64)``."""
    nt = ctypes.WinDLL("ntdll")
    nt.NtQuerySystemInformation.argtypes = (wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG,
                                            ctypes.POINTER(wintypes.ULONG))
    nt.NtQuerySystemInformation.restype = ctypes.c_long
    size = 1 << 22
    while True:
        buf, need = ctypes.create_string_buffer(size), wintypes.ULONG(0)
        status = nt.NtQuerySystemInformation(64, buf, size, ctypes.byref(need)) & 0xFFFFFFFF
        if status == 0:
            break
        if status != 0xC0000004 or size >= 1 << 29:  # STATUS_INFO_LENGTH_MISMATCH asks for a larger buffer
            raise OSError(f"NtQuerySystemInformation(SystemExtendedHandleInformation) failed: 0x{status:08x}")
        size = max(size * 2, need.value + (1 << 20))
    count = ctypes.c_size_t.from_buffer(buf).value
    return list((_HandleEntry * count).from_buffer(buf, 2 * ctypes.sizeof(ctypes.c_size_t)))


class _JobHold:
    """This process's own handles to the server's Jobs that contain ``holders`` (the product's kill-on-close Jobs),
    duplicated before the server is killed: those Jobs, and the ssh.exe in them, outlive it until ``release``. Any
    other Job of the server is closed again at once, so nothing else outlives it."""

    def __init__(self, server_pid: int, holders: set) -> None:
        self.server_pid, self.holders = server_pid, set(holders)
        self.jobs: list = []
        self.covered: set = set()
        self.server = None
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
        self.k32.CreateJobObjectW.restype = wintypes.HANDLE
        self.k32.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))
        self.k32.IsProcessInJob.restype = wintypes.BOOL
        self.k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        self.k32.TerminateJobObject.restype = wintypes.BOOL

    def __enter__(self) -> "_JobHold":
        import _winapi

        # PROCESS_DUP_HANDLE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
        self.server = _winapi.OpenProcess(0x0040 | 0x1000 | 0x00100000, False, self.server_pid)
        members: dict = {}
        try:
            probe = self.k32.CreateJobObjectW(None, None)  # its row in the listing names the Job object type
            if not probe:
                raise OSError(f"harness: CreateJobObjectW failed: winerror {ctypes.get_last_error()}")
            try:
                handles = _system_handles()
                job_type = [e.ObjectTypeIndex for e in handles
                            if e.UniqueProcessId == os.getpid() and e.HandleValue == probe]
            finally:
                _winapi.CloseHandle(probe)
            assert job_type, "harness: the Job object type is not in the handle listing"
            for pid in self.holders:
                try:
                    members[pid] = _winapi.OpenProcess(0x1000, False, pid)
                except OSError:
                    pass
            me = _winapi.GetCurrentProcess()
            for entry in handles:
                if entry.UniqueProcessId != self.server_pid or entry.ObjectTypeIndex != job_type[0]:
                    continue
                try:
                    job = _winapi.DuplicateHandle(self.server, entry.HandleValue, me, 0, False, 2)  # SAME_ACCESS
                except OSError:
                    continue
                inside = {pid for pid, proc in members.items() if self._contains(job, proc)}
                if inside:
                    self.jobs.append(job)
                    self.covered |= inside
                else:
                    _winapi.CloseHandle(job)
        except BaseException:
            self.__exit__()
            raise
        finally:
            for proc in members.values():
                _winapi.CloseHandle(proc)
        return self

    def _contains(self, job, proc) -> bool:
        inside = wintypes.BOOL(0)
        return bool(self.k32.IsProcessInJob(proc, job, ctypes.byref(inside))) and bool(inside.value)

    def server_exit_code(self, wait: float = 0):
        """The server's exit code (259 while it runs), after waiting up to ``wait`` seconds for it to end."""
        import _winapi

        if self.server is None:
            return None
        if wait:
            _winapi.WaitForSingleObject(self.server, int(wait * 1000))
        return _winapi.GetExitCodeProcess(self.server)

    def release(self) -> list:
        """Close the held Job handles, once. After the server died they are the last ones, so the Jobs end with their
        ssh.exe (kill-on-close; TerminateJobObject first makes it explicit). While the server still runs (a failure
        before the kill) its own handles keep the Jobs and nothing of the product ends."""
        import _winapi

        server_gone = self.server is not None and _winapi.GetExitCodeProcess(self.server) != 259
        done = []
        for job in self.jobs:
            if server_gone:
                ok = bool(self.k32.TerminateJobObject(job, 1))
                done.append(ok or f"TerminateJobObject failed: winerror {ctypes.get_last_error()}")
            _winapi.CloseHandle(job)
        self.jobs = []
        return done

    def __exit__(self, *_exc) -> None:
        import _winapi

        self.release()
        if self.server is not None:
            _winapi.CloseHandle(self.server)
            self.server = None


TEARDOWN_LIMIT_S = 0.25  # round 17b: how soon after a tolerated sample every holder it saw alive must be signalled


class _JobProbe(_JobHold):
    """``_JobHold``'s reading only, for the abrupt stop's ``job`` facts: the duplicated Job handles are closed again
    while the server still runs and are never used to end a Job, so the kill-on-close teardown stays the product's.
    Bound to the real ``_JobHold`` when this module loads (a simulation's stand-in for ``_JobHold`` is not used)."""

    def release(self) -> list:
        import _winapi

        for job in self.jobs:
            _winapi.CloseHandle(job)
        self.jobs = []
        return []


def _job_membership(server_pid: int, holders: set) -> dict:
    """Facts, never judged (round 17b): which tunnels sit in a Job the server holds a handle to, read before the abrupt
    kill. An error is recorded as such."""
    try:
        with _JobProbe(server_pid, holders) as probe:
            return {"jobs": len(probe.jobs), "holders_in_jobs": sorted(probe.covered),
                    "holders_outside": sorted(set(holders) - probe.covered)}
    except Exception as exc:  # noqa: BLE001 - facts only
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _not_proven(run, why: str) -> AssertionError:
    """The running coordinator's ``NotProven`` (its scenario then reads NOT-PROVEN, never PASS), taken from ``run``'s
    own module: the coordinator runs as ``__main__``, and an import would load a second copy whose class its
    ``scenario`` does not catch (the reason ``door_port_held`` uses ``run.until``). Without it, a plain failure."""
    module = sys.modules.get(type(run).__module__)
    cls, prefix = getattr(module, "NotProven", None), getattr(module, "NOT_PROVEN", "NOT PROVEN: ")
    if not (isinstance(cls, type) and issubclass(cls, AssertionError)):
        cls = AssertionError
    return cls(f"{prefix}{why}")


def _judge_teardown(candidates: list, server: dict, holders: dict, *, door_port: int, server_pid: int,
                    limit: float = TEARDOWN_LIMIT_S, resolution: float = 0.0) -> tuple:
    """Round 17b (QUAL-16 n3 abrupt): the abrupt kill's teardown window. Windows closes a terminating process's
    handles before it signals its process object (MSDN, Terminating a Process). The server's death closes its
    kill-on-close Job, which kills the tunnels; their inherited listener handles close, and their process objects
    are signalled only afterwards. A sample can therefore find no 127.0.0.1:P row while a holder still looks alive.

    ``candidates`` are the abrupt stop's samples whose only violation was that: no 127.0.0.1:P row while holder(s)
    were alive. Each one is tolerated only if all three hold:
      (i) the server's process object read signalled just before that sample's table read (``server`` state
          ``exited``: a signalled object never returns to unsignalled, so it had terminated at the read);
      (ii) the table showed no LISTEN row of any owner on port P at all, so no ``0.0.0.0:P`` and no foreign row;
      (iii) every holder alive at that sample was read signalled at most ``limit`` seconds after the sample's table
          read, taking the end of the read that saw it signalled.
    A condition proven false makes the sample a violation, as before round 17b. A condition left unobserved
    (unknown server state, a holder's end not seen within the limit and not proven later either) makes it unproven,
    never tolerated. ``server`` and ``holders[pid]`` hold the sampler's observations, which are unrounded seconds
    since the sampler started: ``last_alive_at`` is the start of the last read that saw the object unsignalled, and
    ``exit_seen_at`` is the end of the first read that saw it signalled. A time read from ``time.monotonic()`` can
    trail the true time by up to its ``resolution``: about 15.6 ms with Python 3.12 on Windows, and QUAL-16's
    sample times are multiples of it. A difference of two readings is therefore exact only to within one
    ``resolution``. (iii) holds when the difference plus ``resolution`` is within ``limit``. It is proven false
    when the difference minus ``resolution`` exceeds ``limit``. Otherwise it is unproven. Returns
    ``(violations, tolerated, unproven)``."""
    failed, tolerated, unproven = [], [], []

    def r(x):
        return round(x, 3) if _num(x) else x

    for c in candidates:
        t, rows, live = c.get("t"), c.get("rows"), list(c.get("holders_alive") or [])
        bad, unseen, ended = [], [], {}
        if not _num(t):
            unseen.append("the sample's time is missing")
            t = None
        srv = c.get("server")
        if srv == "alive":
            bad.append(f"(i) the server {server_pid} was still running at the sample (its process object unsignalled "
                       f"in the read ending at {r((c.get('server_read') or [None, None])[1])} s)")
        elif srv != "exited":
            unseen.append(f"(i) the server {server_pid}'s process object was not observed at the sample "
                          f"(state {srv!r})")
        if not isinstance(rows, list):
            unseen.append("(ii) the sample's table read is missing")
        elif rows:
            bad.append(f"(ii) port {door_port} had LISTEN row(s) {rows} at the sample")
        for pid in live:
            seen = holders.get(pid) or {}
            gone, last = seen.get("exit_seen_at"), seen.get("last_alive_at")
            if t is not None and _num(gone) and gone - t + resolution <= limit:
                ended[pid] = r(gone - t)
            elif t is not None and _num(last) and last - t - resolution > limit:
                bad.append(f"(iii) tunnel ssh.exe {pid} was still alive {r(last - t)} s after the sample "
                           f"(limit {limit} s, clock resolution {resolution} s)")
            else:
                unseen.append(f"(iii) tunnel ssh.exe {pid}'s end was not observed within {limit} s of the sample "
                              f"(last seen alive at {r(last)} s, first seen signalled at {r(gone)} s)")
        entry = {"t": c.get("t"), "rows": rows, "holders_alive": live, "server": srv,
                 "server_read": [r(x) for x in (c.get("server_read") or [])],
                 "holders_read": [r(x) for x in (c.get("holders_read") or [])], "holders_signalled_after_s": ended}
        if bad:
            failed.append({"t": c.get("t"), "holders_alive": live, "rows": rows,
                           "why": f"no 127.0.0.1:{door_port} row while tunnel ssh.exe {live} lived, outside the "
                                  f"abrupt stop's teardown window: " + "; ".join(bad)})
        elif unseen:
            unproven.append({**entry, "why": "; ".join(unseen)})
        else:
            tolerated.append(entry)
    return failed, tolerated, unproven


def _sample_stop(action, door_port: int, holders: set, owned: set, *, server_pid: int, during=None,
                 teardown: bool = False) -> dict:
    """Sample 127.0.0.1:P's LISTEN rows and the tunnels' state every ~20 ms from before ``action`` until 3 s after it,
    and after ``during(alive)`` when given (``held``'s window). Fail-closed (round 12): a sample must positively show
    the door's own address, and whatever it cannot read is a violation.

    Handles: one to each PID the proof needs (the server and every owned ssh.exe), opened before the stop with
    PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE. A handle pins its process object, so a reused PID cannot pass for
    it. An ``OpenProcess`` failure is a violation (``handle_errors``): that PID's exit or ownership cannot be proven.
    A process is alive while its handle is not signalled (``WaitForSingleObject(h, 0)`` answers WAIT_TIMEOUT) and has
    exited once it is (WAIT_OBJECT_0); a failed wait leaves it unknown, and ``alive`` raises rather than guess. Windows
    closes a terminating process's handles (the door listener's among them) before it signals the process object
    (MSDN, Terminating a Process). So a holder can look alive for a moment after its listener closed: QUAL-16's abrupt
    kill read no row at 0.531 s while tunnel 6056 was signalled at 0.562 s. Round 12's docstring said the reverse,
    which was wrong.

    A sample violates when the table read fails; when 127.0.0.1:P has LISTEN rows other than exactly one of the
    server's PID (Windows keeps the creator's PID on the row, even after it died), or that PID has no handle; when a
    holder's state is unknown; when no such row exists while a holder is alive; or when the row is back after a sample
    found it free. Listening is the exact 127.0.0.1:P row: another account may hold 0.0.0.0:P beside it (run 4), and
    that row is not the door's.

    ``teardown`` (the abrupt stop only, round 17b): before the stop it records the tunnels' Job membership
    (``_job_membership``, facts). Each sample reads the server's process object before the table, and records when
    each object was last seen unsignalled and first seen signalled. A sample whose only violation is no row while a
    holder lived goes to ``_judge_teardown``. ``teardown_window`` keeps the samples it tolerated, those it left
    unproven, and the observations, all with their timings. The graceful and held stops run without it, as before."""
    import _winapi
    import threading

    job = _job_membership(server_pid, holders) if teardown else None
    handles: dict = {}
    handle_errors: list = []
    for pid in sorted({server_pid, *owned}):
        try:
            handles[pid] = _winapi.OpenProcess(0x1000 | 0x00100000, False, pid)
        except OSError as exc:
            handle_errors.append({"pid": pid, "error": f"{type(exc).__name__}: {exc}"[:200]})

    def state(pid) -> str:
        """``alive`` (handle not signalled), ``exited`` (signalled) or ``unknown`` (no handle, or the wait failed)."""
        handle = handles.get(pid)
        if handle is None:
            return "unknown"
        try:
            got = _winapi.WaitForSingleObject(handle, 0)
        except OSError:
            return "unknown"
        return "alive" if got == 0x102 else "exited" if got == 0 else "unknown"

    def alive(pids) -> list:
        """The PIDs among ``pids`` proven alive; raises when one's state is unknown, so nothing is concluded from it."""
        states = {pid: state(pid) for pid in sorted(pids)}
        unknown = [pid for pid, s in states.items() if s == "unknown"]
        if unknown:
            raise RuntimeError(f"harness: the state of PID {unknown} is unknown (no handle, or the wait on it failed)")
        return [pid for pid, s in states.items() if s == "alive"]

    samples, marks, stop, t0 = [], {}, threading.Event(), time.monotonic()
    violations = [{"t": None, "why": f"no handle to PID {e['pid']}: {e['error']}"} for e in handle_errors]
    candidates: list = []  # teardown: samples whose only violation is no row while a holder lived
    server_seen: dict = {"last_alive_at": None, "exit_seen_at": None}
    holders_seen: dict = {pid: {"last_alive_at": None, "exit_seen_at": None} for pid in sorted(holders)}

    def seen(record: dict, got: str, read_from: float, read_to: float) -> None:
        """Unrounded seconds since ``t0``: the last read that found the object unsignalled (its start) and the first
        that found it signalled (its end)."""
        if got == "alive":
            record["last_alive_at"] = read_from
        elif got == "exited" and record["exit_seen_at"] is None:
            record["exit_seen_at"] = read_to

    def sampler() -> None:
        try:
            while not stop.is_set():
                if teardown:  # the server's object before the table: "exited" here holds at the table read too
                    server_from = time.monotonic() - t0
                    server_state = state(server_pid)
                    server_to = time.monotonic() - t0
                    seen(server_seen, server_state, server_from, server_to)
                t = round(time.monotonic() - t0, 3)
                # The port first, then the processes: a signalled process never returns to unsignalled, so "alive"
                # read after "not listening" proves that both held at the moment of the port read.
                try:
                    rows = _listen_rows(door_port)
                except Exception as exc:  # noqa: BLE001 - a sample that could not read the table proves nothing
                    violations.append({"t": t, "why": f"the TCP table read failed: {type(exc).__name__}: {exc}"[:300]})
                    samples.append((t, None, None))
                    time.sleep(0.02)
                    continue
                exact = [pid for ip, pid in rows if ip == "127.0.0.1"]
                holders_from = time.monotonic() - t0
                states = {pid: state(pid) for pid in sorted(holders)}
                if teardown:
                    holders_to = time.monotonic() - t0
                    for pid, got in states.items():
                        seen(holders_seen[pid], got, holders_from, holders_to)
                live = [pid for pid, s in states.items() if s == "alive"]
                unknown = [pid for pid, s in states.items() if s == "unknown"]
                port_open = bool(exact)
                why = []
                if port_open and exact != [server_pid]:
                    why.append(f"127.0.0.1:{door_port} LISTEN row(s) of PID {exact}, not exactly one of the server's "
                               f"{server_pid}")
                elif port_open and server_pid not in handles:
                    why.append(f"the row's owner {server_pid} is not pinned by a handle")
                if unknown:
                    why.append(f"the state of holder(s) {unknown} is unknown")
                if live and not port_open:
                    why.append(f"no 127.0.0.1:{door_port} row while tunnel ssh.exe {live} lived")
                if port_open and "port_free_at" in marks:
                    why.append(f"127.0.0.1:{door_port} listened again after it was free at {marks['port_free_at']} s")
                samples.append((t, port_open, len(live)))
                if why and teardown and live and not port_open and not unknown:  # why is exactly the no-row reason
                    candidates.append({"t": t, "rows": rows, "holders_alive": live, "server": server_state,
                                       "server_read": [server_from, server_to],
                                       "holders_read": [holders_from, holders_to]})
                elif why:
                    violations.append({"t": t, "holders_alive": live, "rows": rows, "why": "; ".join(why)})
                if not port_open:
                    marks.setdefault("port_free_at", t)
                    marks.setdefault("rows_when_free", rows)
                if not live and not unknown:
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
        if during is not None:
            during(alive)
            marks["window_closed_at"] = round(time.monotonic() - t0, 3)
        time.sleep(3)
    finally:
        stop.set()
        thread.join(10)
        if thread.is_alive():
            marks["sampler_error"] = "the sampler did not stop within 10 s"
        left = [pid for pid in sorted(owned) if state(pid) != "exited"]  # before the handles close; unknown counts
        for handle in handles.values():
            _winapi.CloseHandle(handle)
    window = None
    if teardown:  # judged once the sampler ended: (iii) needs the reads after each sample
        resolution = time.get_clock_info("monotonic").resolution
        failed, tolerated, unproven = _judge_teardown(candidates, server_seen, holders_seen, door_port=door_port,
                                                      server_pid=server_pid, resolution=resolution)
        violations.extend(failed)
        violations.sort(key=lambda v: (v.get("t") is not None, v.get("t") or 0))  # handle errors first, then by time

        def rounded(record: dict) -> dict:
            return {k: (round(v, 3) if _num(v) else v) for k, v in record.items()}

        window = {"limit_s": TEARDOWN_LIMIT_S, "clock_resolution_s": resolution, "tolerated": tolerated,
                  "unproven": unproven,
                  "outside": len(failed), "server": rounded(server_seen),
                  "holders": {str(pid): rounded(v) for pid, v in holders_seen.items()}, "job": job}
    gone, free = marks.get("holders_gone_at"), marks.get("port_free_at")
    return {**({"teardown_window": window} if teardown else {}),
            "door_port": door_port, "holders": sorted(holders), "owned": sorted(owned), "action": result,
            "server_pid": server_pid, "door_pids": [server_pid], "handled": sorted(handles),
            "handle_errors": handle_errors, "samples": len(samples),
            "listening_before": bool(samples) and samples[0][1] is True,
            "violation_count": len(violations), "violations": violations[:20], "marks": marks, "owned_left": left,
            "free_at_end": bool(samples) and samples[-1][1] is False,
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
