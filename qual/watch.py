#!/usr/bin/env python3
"""Wait for the qualification sides and keep the job log readable while waiting (both jobs use it).

``wait``: polls every ``--info NAME=URL`` (side.py ``/info``) each ``--poll`` seconds until all report ``up``.
Every ``--every`` seconds, and at once on any failure, it prints each side's phase, uptime, time in its
current phase, error and server output, the tail of each ``--tail NAME=PATH`` file, whether each
``--pid NAME=PID`` still lives and what each ``--port NAME=HOST:PORT`` answers (an SSH banner, a refusal, a
reset). ``--budget NAME:PHASE=SECONDS`` bounds one phase of one side: PHASE is a prefix of the phase name,
lower case, with ``-`` for each space (``starting-the-server``); ``unreachable`` is the phase of a side whose
``/info`` does not answer; the longest matching prefix applies. Exit 0: all up; 2: a side reported phase
``failed`` or a watched process is gone; 3: timeout; 4: a side stayed in one phase longer than its budget.

``copy``: ``--file SRC=DST`` copies without waiting, reading with sharing (QEMU keeps its serial log open for
writing, which made run 1's ``Copy-Item`` skip it; Python's ``open`` shares read and write on Windows).

Standard library only; nothing here touches a process it did not get by PID from the workflow.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import sys
import time
import urllib.request

_T0 = time.monotonic()


def say(text: str) -> None:
    print(f"[watch {time.strftime('%H:%M:%S', time.gmtime())}Z +{time.monotonic() - _T0:.0f}s] {text}", flush=True)


def pairs(values: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for value in values or []:
        name, sep, rest = value.partition("=")
        if not sep or not name or not rest:
            raise SystemExit(f"expected NAME=VALUE, got {value!r}")
        out.append((name, rest))
    return out


def tail(path: str, size: int) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            total = fh.tell()
            fh.seek(max(0, total - size))
            return f"({total} bytes)\n" + fh.read().decode("utf-8", "replace")
    except OSError as exc:
        return f"<unreadable: {exc!r}>"


def alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)  # POSIX: signal 0 only checks; on Windows os.kill would terminate, hence ctypes below
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    k32.CloseHandle.restype = wintypes.BOOL
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # access denied: it exists; invalid parameter: it is gone
    try:
        code = wintypes.DWORD()
        return bool(k32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def probe_port(spec: str) -> str:
    host, _, port = spec.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=5) as sock:
            sock.settimeout(15)
            try:
                data = sock.recv(200)
            except OSError as exc:
                return f"connected, then {type(exc).__name__}: {exc}"
            return f"connected; first bytes {data[:100]!r}" if data else "connected; closed without a byte"
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"


def get_info(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read() or b"{}")
    except Exception as exc:  # noqa: BLE001 - reported, polled again
        return {"unreachable": f"{type(exc).__name__}: {exc}"}


def budgets(values: list[str] | None) -> list[tuple[str, str, float]]:
    out = []
    for value in values or []:
        name, sep, rest = value.partition(":")
        phase, eq, seconds = rest.rpartition("=")
        try:
            limit = float(seconds)
        except ValueError:
            limit = 0.0
        if not (sep and eq and name and phase) or limit <= 0:
            raise SystemExit(f"expected NAME:PHASE=SECONDS, got {value!r}")
        out.append((name, phase.lower(), limit))
    return out


def phase_of(info: dict) -> str:
    return "unreachable" if "unreachable" in info else str(info.get("phase"))


def budget_for(rules: list[tuple[str, str, float]], name: str, phase: str) -> tuple[str, float] | None:
    key = "-".join(phase.lower().split())
    hits = [(prefix, seconds) for side, prefix, seconds in rules if side == name and key.startswith(prefix)]
    return max(hits, key=lambda hit: len(hit[0])) if hits else None


def line_for(name: str, info: dict, held: float | None = None) -> str:
    in_phase = "" if held is None else f" in_phase={held:.0f}s"
    if "unreachable" in info:
        return f"{name}: unreachable ({info['unreachable'][:160]}){in_phase}"
    return (f"{name}: phase={info.get('phase')} up={info.get('up')} uptime={info.get('uptime_s')}s "
            f"pid={info.get('pid')} calls={info.get('calls')}{in_phase}")


def report(args, infos: dict, why: str, held: dict | None = None) -> None:
    print(f"::group::qual watch: {why}", flush=True)
    for name, info in infos.items():
        say(line_for(name, info, (held or {}).get(name)))
        if info.get("error"):
            say(f"{name} error:\n{info['error'][:6000]}")
        if info.get("server_output_tail"):
            say(f"{name} server output (tail):\n{info['server_output_tail'][-2500:]}")
    for name, pid in pairs(args.pid):
        say(f"process {name} pid {pid}: {'alive' if alive(int(pid)) else 'GONE'}")
    for name, spec in pairs(args.port):
        say(f"port {name} {spec}: {probe_port(spec)}")
    for name, path in pairs(args.tail):
        say(f"tail {name} {path} {tail(path, args.tail_bytes)}")
    print("::endgroup::", flush=True)


def wait(args) -> int:
    infos: dict = {}
    rules = budgets(args.budget)
    entered: dict[str, tuple[str, float]] = {}  # side -> (phase, monotonic time it was first seen in it)
    next_report, start, last_line, last_said = 0.0, time.monotonic(), "", 0.0
    while True:
        infos = {name: get_info(url) for name, url in pairs(args.info)}
        now = time.monotonic()
        elapsed = now - start
        for n, i in infos.items():
            if entered.get(n, ("", 0.0))[0] != phase_of(i):
                entered[n] = (phase_of(i), now)
        held = {n: now - since for n, (_, since) in entered.items()}
        over = [f"{n} in phase {p!r} for {held[n]:.1f}s, over its budget {b[1]:.0f}s ({n}:{b[0]})"
                for n, (p, _) in entered.items() if (b := budget_for(rules, n, p)) and held[n] > b[1]]
        failed = [n for n, i in infos.items() if i.get("phase") == "failed"]
        gone = [n for n, pid in pairs(args.pid) if not alive(int(pid))]
        up = bool(infos) and all(i.get("up") for i in infos.values())
        line = " | ".join(line_for(n, i).split(" uptime=")[0] for n, i in infos.items())
        if line != last_line or elapsed - last_said >= 60:  # a change at once, otherwise once a minute
            say(" | ".join(line_for(n, i, held.get(n)) for n, i in infos.items()))
            last_line, last_said = line, elapsed
        if up:
            report(args, infos, f"all up after {elapsed:.0f}s", held)
            return 0
        if failed or gone:
            report(args, infos, f"FAILED: phase failed {failed}, process gone {gone}", held)
            return 2
        if over:
            report(args, infos, "PHASE OVER BUDGET: " + "; ".join(over), held)
            return 4
        if elapsed >= args.timeout:
            report(args, infos, f"TIMEOUT after {elapsed:.0f}s", held)
            return 3
        if elapsed >= next_report:
            report(args, infos, f"still waiting ({elapsed:.0f}s)", held)
            next_report = elapsed + args.every
        time.sleep(args.poll)


def copy(args) -> int:
    for src, dst in pairs(args.file):
        target = pathlib.Path(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(src, "rb") as fin, open(target, "wb") as fout:
                while chunk := fin.read(1 << 20):
                    fout.write(chunk)
            say(f"copied {src} -> {dst} ({target.stat().st_size} bytes)")
        except OSError as exc:
            say(f"could not copy {src}: {exc!r}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("wait", "copy"))
    ap.add_argument("--info", action="append", help="NAME=URL of a side's /info")
    ap.add_argument("--tail", action="append", help="NAME=PATH printed on every report")
    ap.add_argument("--pid", action="append", help="NAME=PID that must stay alive while waiting")
    ap.add_argument("--port", action="append", help="NAME=HOST:PORT probed on every report")
    ap.add_argument("--budget", action="append", help="NAME:PHASE=SECONDS, the longest NAME may stay in that phase")
    ap.add_argument("--file", action="append", help="copy: SRC=DST")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--every", type=float, default=240)
    ap.add_argument("--poll", type=float, default=15)
    ap.add_argument("--tail-bytes", type=int, default=3000)
    args = ap.parse_args()
    return wait(args) if args.mode == "wait" else copy(args)


if __name__ == "__main__":
    sys.exit(main())
