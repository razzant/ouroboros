#!/usr/bin/env python3
"""Wait until every side's ``/info`` says it is up.

Prints phase changes and which side failed. It never prints a side's error text or server output and reads no log
file. ``--budget NAME:PHASE=SECONDS`` bounds one phase of one side (PHASE is a prefix of the phase name,
lower case, ``-`` for a space; ``unreachable`` is a side whose ``/info`` does not answer). Exit 0: all up; 2: a side
failed or a watched process is gone; 3: timeout; 4: a phase over its budget.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request


def say(text: str) -> None:
    print(f"[wait {time.strftime('%H:%M:%S', time.gmtime())}Z] {text}", flush=True)


def pairs(values: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for value in values or []:
        name, sep, rest = value.partition("=")
        if not sep or not name or not rest:
            raise SystemExit(f"expected NAME=VALUE, got {value!r}")
        out.append((name, rest))
    return out


def alive(pid: int) -> bool:
    if os.name != "nt":
        raise SystemExit("--pid is used on the Windows runner only")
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


def get_info(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read() or b"{}")
    except Exception as exc:  # noqa: BLE001 - polled again
        return {"phase": "unreachable", "error": "", "why": type(exc).__name__}


def budgets(values: list[str] | None) -> list[tuple[str, str, float]]:
    out = []
    for value in values or []:
        name, sep, rest = value.partition(":")
        phase, eq, seconds = rest.rpartition("=")
        if not (sep and eq and name and phase):
            raise SystemExit(f"expected NAME:PHASE=SECONDS, got {value!r}")
        out.append((name, phase.lower(), float(seconds)))
    return out


def budget_for(rules: list, name: str, phase: str) -> float | None:
    key = "-".join(phase.lower().split())
    hits = [(prefix, seconds) for side, prefix, seconds in rules if side == name and key.startswith(prefix)]
    return max(hits, key=lambda hit: len(hit[0]))[1] if hits else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", action="append", required=True, help="NAME=URL of a side's /info")
    ap.add_argument("--pid", action="append", help="NAME=PID that must stay alive while waiting")
    ap.add_argument("--budget", action="append", help="NAME:PHASE=SECONDS")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--poll", type=float, default=15)
    args = ap.parse_args()
    rules, entered, start = budgets(args.budget), {}, time.monotonic()
    while True:
        infos = {name: get_info(url) for name, url in pairs(args.info)}
        now = time.monotonic()
        for name, info in infos.items():
            phase = str(info.get("phase"))
            if entered.get(name, ("", 0.0))[0] != phase:
                entered[name] = (phase, now)
                say(f"{name}: {phase.split(' (')[0]}")
        if all(info.get("up") for info in infos.values()):
            say(f"all up after {now - start:.0f}s")
            return 0
        failed = [name for name, info in infos.items() if info.get("phase") == "failed"]
        gone = [name for name, pid in pairs(args.pid) if not alive(int(pid))]
        if failed or gone:
            say(f"stopped waiting; failed: {failed}; processes gone: {gone}")
            return 2
        for name, (phase, since) in entered.items():
            limit = budget_for(rules, name, phase)
            if limit and now - since > limit:
                say(f"{name} stayed in {phase.split(' (')[0]!r} over {limit:.0f}s")
                return 4
        if now - start >= args.timeout:
            say(f"timeout after {now - start:.0f}s")
            return 3
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
