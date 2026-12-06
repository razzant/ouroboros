#!/usr/bin/env python3
"""Gate 0 extension: checks G0-a..G0-h of PLAN.md §2 plus G0-i (environment bisection).

probe_windows.py imports this module and calls init(<its own module>) before the checks run, so
these checks share its helpers (run, brief, wait_legs, ...) and its Ctx without importing
__main__ a second time. They run after Q1..Q7. Every check is one section of report.json and
sets `facts`, a few decision-relevant values that summarize.py shows. A check that raises is
recorded as `error`; the next check still runs. EXTENSION.md explains each section.

Windows only (ctypes.WinDLL, ssh.exe). Not for workstations: it writes %USERPROFILE%\\.ssh\\config,
known_hosts and an include file (all restored at the end), enables the ssh-agent service and
creates, then deletes, a temporary local account.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import re
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

P = None  # probe_windows as loaded (normally __main__); set by init()


def init(module) -> None:
    global P
    P = module


HERE = Path(__file__).resolve().parent
SP_DIR = "/tmp/obgate sp"                   # remote door directory WITH A SPACE (G0-a)
SP_DOOR = SP_DIR + "/door.sock"
ALIAS = "gate0-peer"                        # Host alias in the synthetic %USERPROFILE%\.ssh\config
INCLUDE_NAME = "gate0_fwd_include.conf"     # included from that config (G0-f)
NOSTREAM_PORT = 2223                        # second sshd with AllowStreamLocalForwarding no (G0-h)
CREATE_SUSPENDED = 0x00000004
OK_CMD = "/bin/sh -c 'printf ok'"
# PLAN.md §2 row 7: the candidate case-insensitive allowlist for ssh.exe's environment.
PLAN_ALLOWLIST = ("SYSTEMROOT", "PROGRAMDATA", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HOMEDRIVE",
                  "HOMEPATH", "SYSTEMDRIVE", "COMSPEC", "TEMP", "TMP", "PATH", "SSH_AUTH_SOCK", "USERNAME")
Q6_MINIMAL = ("SystemRoot", "PATH", "USERPROFILE", "TEMP", "TMP")  # failed in the first run
# ssh stderr lines that announce or refuse forwards (VERBOSE and debug1 wording).
FWD_LINE_RE = re.compile(r"forward|listen|streamlocal|Local connections|Remote connections|"
                         r"Allocated port|bind|channel_setup|open failed|administratively", re.I)
SECRETISH = re.compile(r"TOKEN|SECRET|PASSW|CREDENTIAL|_KEY$|^KEY", re.I)


# ----------------------------------------------------------------------------- argv like the product

def opts(*items: str) -> list:
    return [tok for item in items for tok in ("-o", item)]


def foreground(session: str) -> tuple:
    """peer_ssh_argv._foreground_opts: IgnoreUnknown first, so older clients skip the newer options."""
    return ("IgnoreUnknown=ForkAfterAuthentication,SessionType,RemoteCommand", "ForkAfterAuthentication=no",
            f"SessionType={session}", "RemoteCommand=none", "RequestTTY=no")


# PLAN.md §3 WP3 build_windows_tunnel_argv: ExitOnForwardFailure=no, no StreamLocalBindUnlink.
TUNNEL_OPTS = ("ClearAllForwardings=no", "ExitOnForwardFailure=no", "LogLevel=VERBOSE", "ControlMaster=no",
               "ControlPath=none", "ControlPersist=no", "ForwardAgent=no", "ForwardX11=no", "Tunnel=no",
               "PermitLocalCommand=no", "BatchMode=yes", "StrictHostKeyChecking=yes", "ConnectTimeout=10",
               "ServerAliveInterval=15", "ServerAliveCountMax=3")
# peer_ssh_argv.build_oneshot_command_argv (allow_identity_agent=True).
ONESHOT_OPTS = ("ControlMaster=no", "ControlPath=none", "ControlPersist=no", "ClearAllForwardings=yes",
                "ForwardAgent=no", "ForwardX11=no", "Tunnel=no", "PermitLocalCommand=no", "BatchMode=yes",
                "StrictHostKeyChecking=yes", "ConnectTimeout=10")


def dest(ctx, alias: str = ALIAS) -> list:
    """The destination tokens. Normally just the alias from %USERPROFILE%\\.ssh\\config; if that config
    could not be set up, gate0-peer falls back to Q2's explicit -F/-i/-p form (recorded as env/alias mode)."""
    if getattr(ctx, "user_cfg_ok", False):
        return [alias]
    if alias != ALIAS:
        raise P.Skip(f"alias {alias} needs the synthetic user config (see section g0_setup)")
    s = ctx.ssh
    return [*s.cfg, "-i", str(s.key), "-o", f"UserKnownHostsFile={s.known_hosts}", "-p", str(P.SSH_PORT),
            "peer@127.0.0.1"]


def alias_mode(ctx) -> str:
    return "user config alias" if getattr(ctx, "user_cfg_ok", False) else "fallback: explicit -F/-i/-p"


def tunnel_argv(ctx, p1: int, door_sock: str, r_sock: str, *, alias: str = ALIAS, front=(), extra=()) -> list:
    return [str(ctx.ssh.exe), *front, "-N", "-T", *opts(*foreground("none"), *TUNNEL_OPTS, *extra),
            "-L", f"127.0.0.1:{p1}:{door_sock}", "-R", f"{r_sock}:127.0.0.1:{ctx.win_door.port}",
            *dest(ctx, alias)]


def oneshot_argv(ctx, remote_command: str, *, alias: str = ALIAS, front=(), extra=()) -> list:
    return [str(ctx.ssh.exe), *front, *opts(*foreground("default"), *ONESHOT_OPTS, *extra),
            *dest(ctx, alias), "--", remote_command]


def remote_cli_cmd(subargs) -> str:
    """Verbatim copy of impl/ouroboros/ouroboros/peer_ssh_manager.py::_remote_cli_cmd (lines 73-87)."""
    if not subargs or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in subargs):
        raise ValueError("remote CLI arguments must be non-empty strings without NUL bytes")
    quoted = " ".join(shlex.quote(arg) for arg in subargs)
    inner = (
        'PATH="$HOME/.local/bin:$HOME/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; '
        'if command -v ouroboros >/dev/null 2>&1; then BIN="$(command -v ouroboros)"; '
        'elif [ -x "$HOME/Ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/.venv/bin/ouroboros"; '
        'elif [ -x "$HOME/ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/ouroboros/.venv/bin/ouroboros"; '
        'elif [ -x "$HOME/Ouroboros/venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/venv/bin/ouroboros"; '
        'else echo "ouroboros_cli_not_found" >&2; exit 127; fi; '
        f'exec "$BIN" {quoted}'
    )
    return f"/bin/sh -c {shlex.quote(inner)}"


def r_session_path(directory: str) -> str:
    """A fresh -R socket name shaped like the product's r-<link16>-<session12>.sock."""
    return f"{directory}/r-{os.urandom(8).hex()}-{os.urandom(6).hex()}.sock"


# ----------------------------------------------------------------------------- small helpers

def scrub_env(names, source: dict | None = None) -> dict:
    """Case-insensitive allowlist over os.environ (whose keys Python upper-cases on Windows)."""
    src = dict(os.environ) if source is None else source
    wanted = {n.upper() for n in names}
    return {k: v for k, v in src.items() if k.upper() in wanted}


def env_for(ctx) -> dict:
    return dict(getattr(ctx, "prod_env", None) or os.environ)


def env_name(ctx) -> str:
    return getattr(ctx, "prod_env_name", None) or "full"


def safe_values(env: dict, names) -> dict:
    return {k: ("<redacted>" if SECRETISH.search(k) else env.get(k)) for k in names}


def log_lines(proc) -> list:
    path = getattr(proc, "gate0_log", None)
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines() if path else []
    except OSError:
        return []


def fwd_lines(lines) -> list:
    return [line[:300] for line in lines if FWD_LINE_RE.search(line)][:60]


def head_lines(text: str, n: int = 8) -> list:
    return [line.strip()[:300] for line in (text or "").splitlines() if line.strip()][:n]


def wait_auth(proc, timeout: float = 15.0) -> dict:
    """Until ssh.exe logs `Authenticated to` (VERBOSE level) or exits."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if any("Authenticated to" in line for line in log_lines(proc)):
            return {"authenticated": True, "seconds": round(time.monotonic() - t0, 2)}
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    return {"authenticated": False, "seconds": round(time.monotonic() - t0, 2), "exit_code": proc.poll()}


def l_probe(p1: int, *, path: str = "/", headers: dict | None = None, timeout: float = 4.0) -> dict:
    """One HTTP GET from Windows to 127.0.0.1:<p1> (the -L listener)."""
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{p1}{path}", headers=headers or {})
        with P.OPENER.open(req, timeout=timeout) as r:
            body = r.read()
            status = r.status
        return {"answered": True, "status": status, "answer": P.dec(body)[:400], "ms": P.ms(time.monotonic() - t0)}
    except Exception as e:
        return {"answered": False, "error": f"{type(e).__name__}: {e}"[:300], "ms": P.ms(time.monotonic() - t0)}


def r_probe(ctx, r_sock: str) -> dict:
    """One curl inside WSL over the -R socket to the Windows door."""
    r = ctx.wsl.run(f"curl -sS --max-time 3 --unix-socket {shlex.quote(r_sock)} http://x/", user="peer", timeout=20)
    return {"answered": r["rc"] == 0, "answer": r["stdout"].strip()[:100], "error": P.first_line(r["stderr"])}


def trial(fn, env: dict) -> dict:
    """One one-shot `printf ok` login with a given environment."""
    r = fn(env)
    ok = r["rc"] == 0 and r["stdout"].strip() == "ok"
    return {"ok": ok, "rc": r["rc"], "seconds": r["seconds"], "stderr_head": head_lines(r["stderr"], 6),
            **({"error": r["error"]} if r.get("error") else {})}


def leg_txt(legs: dict) -> str:
    return f"-L {P.ok_txt(legs.get('l_leg'))}, -R {P.ok_txt(legs.get('r_leg'))}"


def need_user_cfg(ctx) -> None:
    if not getattr(ctx, "user_cfg_ok", False):
        raise P.Skip("the synthetic %USERPROFILE%\\.ssh\\config is not usable (see section g0_setup)")


def need_sp_door(ctx) -> None:
    if not getattr(ctx, "sp_door_ok", False):
        raise P.Skip("the Linux door in the spaced directory is not running (see section g0_setup)")


# ----------------------------------------------------------------------------- Win32 via ctypes

U32, HANDLE = ctypes.c_uint32, ctypes.c_void_p
PROCESS_TERMINATE, PROCESS_SET_QUOTA, PROCESS_SUSPEND_RESUME = 0x0001, 0x0100, 0x0800
PROCESS_QUERY_LIMITED_INFORMATION, SYNCHRONIZE = 0x1000, 0x00100000
THREAD_SUSPEND_RESUME = 0x0002
TH32CS_SNAPPROCESS, TH32CS_SNAPTHREAD = 0x2, 0x4
WAIT_TIMEOUT = 0x102
TCP_TABLE_OWNER_PID_LISTENER, TCP_TABLE_OWNER_PID_CONNECTIONS = 3, 4
ERROR_INSUFFICIENT_BUFFER = 122
TCP_STATES = {1: "CLOSED", 2: "LISTEN", 3: "SYN_SENT", 4: "SYN_RCVD", 5: "ESTABLISHED", 6: "FIN_WAIT1",
              7: "FIN_WAIT2", 8: "CLOSE_WAIT", 9: "CLOSING", 10: "LAST_ACK", 11: "TIME_WAIT", 12: "DELETE_TCB"}
SO_EXCLUSIVEADDRUSE = getattr(socket, "SO_EXCLUSIVEADDRUSE", ~socket.SO_REUSEADDR)


class MIB_TCPROW_OWNER_PID(ctypes.Structure):
    _fields_ = [(n, U32) for n in ("dwState", "dwLocalAddr", "dwLocalPort", "dwRemoteAddr", "dwRemotePort",
                                   "dwOwningPid")]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", U32), ("cntUsage", U32), ("th32ProcessID", U32), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", U32), ("cntThreads", U32), ("th32ParentProcessID", U32),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", U32), ("szExeFile", ctypes.c_wchar * 260)]


class THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", U32), ("cntUsage", U32), ("th32ThreadID", U32), ("th32OwnerProcessID", U32),
                ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long), ("dwFlags", U32)]


class JOBOBJECT_BASIC_PROCESS_ID_LIST(ctypes.Structure):
    _fields_ = [("NumberOfAssignedProcesses", U32), ("NumberOfProcessIdsInList", U32),
                ("ProcessIdList", ctypes.c_size_t * 64)]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", U32), ("lpReserved", ctypes.c_wchar_p), ("lpDesktop", ctypes.c_wchar_p),
                ("lpTitle", ctypes.c_wchar_p), ("dwX", U32), ("dwY", U32), ("dwXSize", U32), ("dwYSize", U32),
                ("dwXCountChars", U32), ("dwYCountChars", U32), ("dwFillAttribute", U32), ("dwFlags", U32),
                ("wShowWindow", ctypes.c_uint16), ("cbReserved2", ctypes.c_uint16), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", HANDLE), ("hStdOutput", HANDLE), ("hStdError", HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", HANDLE), ("hThread", HANDLE), ("dwProcessId", U32), ("dwThreadId", U32)]


class Win:
    """Prototypes of every Win32 call the extension makes (64-bit handles need explicit restypes)."""

    def __init__(self):
        k = self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        a = self.adv = ctypes.WinDLL("advapi32", use_last_error=True)
        i = self.iph = ctypes.WinDLL("iphlpapi", use_last_error=True)
        n = self.nt = ctypes.WinDLL("ntdll")
        B, W, PU32 = ctypes.c_int, ctypes.c_wchar_p, ctypes.POINTER(U32)
        PU64 = ctypes.POINTER(ctypes.c_uint64)
        PSI, PPI = ctypes.POINTER(STARTUPINFOW), ctypes.POINTER(PROCESS_INFORMATION)
        for lib, name, argtypes, restype in (
                (k, "OpenProcess", [U32, B, U32], HANDLE),
                (k, "CloseHandle", [HANDLE], B),
                (k, "GetCurrentProcess", [], HANDLE),
                (k, "IsProcessInJob", [HANDLE, HANDLE, ctypes.POINTER(B)], B),
                (k, "CreateJobObjectW", [HANDLE, W], HANDLE),
                (k, "SetInformationJobObject", [HANDLE, B, HANDLE, U32], B),
                (k, "QueryInformationJobObject", [HANDLE, B, HANDLE, U32, PU32], B),
                (k, "AssignProcessToJobObject", [HANDLE, HANDLE], B),
                (k, "TerminateProcess", [HANDLE, ctypes.c_uint], B),
                (k, "WaitForSingleObject", [HANDLE, U32], U32),
                (k, "GetExitCodeProcess", [HANDLE, PU32], B),
                (k, "GetProcessTimes", [HANDLE, PU64, PU64, PU64, PU64], B),
                (k, "QueryFullProcessImageNameW", [HANDLE, U32, W, PU32], B),
                (k, "CreateToolhelp32Snapshot", [U32, U32], HANDLE),
                (k, "Process32FirstW", [HANDLE, ctypes.POINTER(PROCESSENTRY32W)], B),
                (k, "Process32NextW", [HANDLE, ctypes.POINTER(PROCESSENTRY32W)], B),
                (k, "Thread32First", [HANDLE, ctypes.POINTER(THREADENTRY32)], B),
                (k, "Thread32Next", [HANDLE, ctypes.POINTER(THREADENTRY32)], B),
                (k, "OpenThread", [U32, B, U32], HANDLE),
                (k, "ResumeThread", [HANDLE], U32),
                (i, "GetExtendedTcpTable", [HANDLE, PU32, B, U32, B, U32], U32),
                (n, "NtResumeProcess", [HANDLE], ctypes.c_long),
                (a, "CreateProcessWithLogonW", [W, W, W, U32, W, W, U32, HANDLE, W, PSI, PPI], B),
                (a, "LogonUserW", [W, W, W, U32, U32, ctypes.POINTER(HANDLE)], B),
                (a, "CreateProcessWithTokenW", [HANDLE, U32, W, W, U32, HANDLE, W, PSI, PPI], B)):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = argtypes, restype


_WIN = None


def win() -> Win:
    global _WIN
    if _WIN is None:
        _WIN = Win()
    return _WIN


def winerr() -> str:
    return f"winerror {ctypes.get_last_error()}"


def tcp_rows(kind: int) -> list:
    """GetExtendedTcpTable(AF_INET, kind): every IPv4 TCP row with its owning PID."""
    w, size = win(), U32(0)
    w.iph.GetExtendedTcpTable(None, ctypes.byref(size), 0, socket.AF_INET, kind, 0)
    for _ in range(8):
        buf = ctypes.create_string_buffer(size.value + 8192)
        size = U32(len(buf))
        rc = w.iph.GetExtendedTcpTable(buf, ctypes.byref(size), 0, socket.AF_INET, kind, 0)
        if rc == 0:
            break
        if rc != ERROR_INSUFFICIENT_BUFFER:
            raise OSError(f"GetExtendedTcpTable returned {rc}")
    else:
        raise OSError("GetExtendedTcpTable: the table kept growing")
    count = U32.from_buffer(buf).value
    rows = (MIB_TCPROW_OWNER_PID * count).from_buffer(buf, 4)

    def addr(value):  # stored in network byte order
        return socket.inet_ntoa(int(value).to_bytes(4, "little"))

    return [{"state": TCP_STATES.get(r.dwState, r.dwState), "laddr": addr(r.dwLocalAddr),
             "lport": socket.ntohs(r.dwLocalPort & 0xFFFF), "raddr": addr(r.dwRemoteAddr),
             "rport": socket.ntohs(r.dwRemotePort & 0xFFFF), "pid": int(r.dwOwningPid)} for r in rows]


def filetime_utc(ft: int) -> str:
    return (dt.datetime(1601, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(microseconds=ft // 10)).isoformat()


def proc_info(pid: int) -> dict:
    """Image path and creation time (GetProcessTimes) of a PID."""
    w = win()
    h = w.k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
    if not h:
        return {"pid": pid, "open_error": winerr()}
    try:
        out = {"pid": pid}
        times = [ctypes.c_uint64() for _ in range(4)]
        if w.k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
            out["creation_filetime"] = times[0].value
            out["creation_utc"] = filetime_utc(times[0].value)
        else:
            out["times_error"] = winerr()
        buf, n = ctypes.create_unicode_buffer(1024), U32(1024)
        if w.k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
            out["image"] = buf.value
        return out
    finally:
        w.k32.CloseHandle(h)


def processes() -> list:
    """(pid, parent pid, exe name) of every process (Toolhelp snapshot)."""
    w = win()
    snap = w.k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return []
    out = []
    try:
        e = PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = w.k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            out.append((int(e.th32ProcessID), int(e.th32ParentProcessID), e.szExeFile))
            ok = w.k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        w.k32.CloseHandle(snap)
    return out


def descendants(pid: int) -> list:
    procs, found, frontier = processes(), {}, [pid]
    while frontier:
        parent = frontier.pop()
        for child, ppid, exe in procs:
            if ppid == parent and child != pid and child not in found:
                found[child] = {"pid": child, "ppid": ppid, "exe": exe}
                frontier.append(child)
    return list(found.values())


def pid_alive(pid: int) -> bool:
    w = win()
    h = w.k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
    if not h:
        return False
    try:
        return w.k32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
    finally:
        w.k32.CloseHandle(h)


def in_job(h, job=None):
    r = ctypes.c_int(0)
    if not win().k32.IsProcessInJob(h, job, ctypes.byref(r)):
        return winerr()
    return bool(r.value)


def make_kill_job():
    """A Job with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE only (no BREAKAWAY_OK, no SILENT_BREAKAWAY_OK)."""
    w = win()
    job = w.k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(f"CreateJobObjectW: {winerr()}")
    info = P.JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = P.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not w.k32.SetInformationJobObject(job, P.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(info),
                                         ctypes.sizeof(info)):
        err = winerr()
        w.k32.CloseHandle(job)
        raise OSError(f"SetInformationJobObject: {err}")
    return job


def job_pids(job):
    lst = JOBOBJECT_BASIC_PROCESS_ID_LIST()
    if not win().k32.QueryInformationJobObject(job, 3, ctypes.byref(lst), ctypes.sizeof(lst), None):
        return winerr()  # 3 = JobObjectBasicProcessIdList
    return [int(lst.ProcessIdList[i]) for i in range(min(lst.NumberOfProcessIdsInList, 64))]


def resume(h, pid: int) -> dict:
    """NtResumeProcess on the whole process; if that fails, ResumeThread on each of its threads."""
    w = win()
    status = w.nt.NtResumeProcess(h)
    if status == 0:
        return {"method": "NtResumeProcess", "ok": True}
    res = {"method": "ResumeThread", "NtResumeProcess_status": hex(status & 0xFFFFFFFF), "threads": []}
    snap = w.k32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    try:
        t = THREADENTRY32()
        t.dwSize = ctypes.sizeof(t)
        ok = w.k32.Thread32First(snap, ctypes.byref(t))
        while ok:
            if t.th32OwnerProcessID == pid:
                ht = w.k32.OpenThread(THREAD_SUSPEND_RESUME, 0, t.th32ThreadID)
                prev = w.k32.ResumeThread(ht) if ht else None
                res["threads"].append({"tid": int(t.th32ThreadID), "previous_suspend_count": prev})
                if ht:
                    w.k32.CloseHandle(ht)
            ok = w.k32.Thread32Next(snap, ctypes.byref(t))
    finally:
        w.k32.CloseHandle(snap)
    res["ok"] = any(isinstance(x["previous_suspend_count"], int) and 0 < x["previous_suspend_count"] < 0xFFFFFFFF
                    for x in res["threads"])
    return res


def connect_ok(port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


# ----------------------------------------------------------------------------- g0_setup

def g0_setup(sec: dict, ctx, args) -> None:
    """Not a plan question: what G0-a..G0-i share. (1) A second Linux door in a directory whose name has
    a space, in the opt-in nested-callback mode of G0-c. (2) A synthetic %USERPROFILE%\\.ssh\\config with
    Host aliases for the WSL sshd, a pre-seeded %USERPROFILE%\\.ssh\\known_hosts (StrictHostKeyChecking=yes
    works without accept-new) and the include file of G0-f. Existing files are restored in teardown."""
    P.need_ready(ctx)
    ctx.user_cfg_ok = ctx.sp_door_ok = False
    ctx.prod_env, ctx.prod_env_name = None, "full"

    # (1) Linux door at "/tmp/obgate sp/door.sock", --callback mode.
    with open(ctx.logs / "linux_door_sp.log", "wb") as f:
        ctx.sp_door_proc = ctx.wsl.popen(f"exec python3 -u /opt/gate0/linux_door.py {shlex.quote(SP_DOOR)} --callback\n",
                                         "peer", stdout=f, stderr=subprocess.STDOUT)
    t0, answer = time.monotonic(), None
    while answer is None and time.monotonic() - t0 < 30 and ctx.sp_door_proc.poll() is None:
        r = ctx.wsl.run(f"curl -sS --max-time 2 --unix-socket {shlex.quote(SP_DOOR)} http://x/", user="peer", timeout=20)
        if r["rc"] == 0:
            answer = r["stdout"].strip()
        else:
            time.sleep(0.3)
    ctx.sp_door_ok = answer == "linux-door"
    sec["spaced_door"] = {"path": SP_DOOR, "answer": answer, "seconds": round(time.monotonic() - t0, 2),
                          "stat": P.stat_paths(ctx, SP_DIR, SP_DOOR), "log": "logs/linux_door_sp.log"}
    fake = ctx.wsl.run("ls -l /home/peer/.local/bin/ouroboros 2>&1; /home/peer/.local/bin/ouroboros 'a b' 2>&1",
                       user="peer")
    sec["fake_ouroboros_cli"] = fake["stdout"].strip()[:300]

    # (2) Synthetic user SSH configuration.
    hk = ctx.wsl.run("cat /etc/ssh/ssh_host_*_key.pub")
    keys = [line.split()[:2] for line in hk["stdout"].splitlines() if len(line.split()) >= 2]
    sec["host_key_types"] = [k[0] for k in keys]
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    sshdir = home / ".ssh"
    sec["user_ssh_dir"] = str(sshdir)
    sshdir.mkdir(exist_ok=True)
    ctx.user_ssh_files = {}
    for name in ("config", "known_hosts", INCLUDE_NAME):
        p = sshdir / name
        ctx.user_ssh_files[str(p)] = p.read_bytes() if p.exists() else None
    sec["preexisting"] = {Path(p).name: data is not None for p, data in ctx.user_ssh_files.items()}
    sec["default_identity_files_present"] = [n for n in ("id_rsa", "id_ecdsa", "id_ecdsa_sk", "id_ed25519",
                                                         "id_ed25519_sk", "id_dsa") if (sshdir / n).exists()]
    kh = [f"[127.0.0.1]:{port} {t} {k}" for port in (P.SSH_PORT, NOSTREAM_PORT) for t, k in keys]
    (sshdir / "known_hosts").write_bytes(("\n".join(kh) + "\n").encode("ascii"))

    fp = ctx.fwd_ports = {n: P.free_port() for n in ("lf_tcp", "lf_unix", "rf_tcp", "df", "inc_lf", "inc_df", "match_rf")}
    p2 = ctx.win_door.port
    key = ctx.key.as_posix()  # forward slashes: ssh_config treats some backslash sequences as escapes

    def block(host, port, identity=True, extra=()):
        out = [f"Host {host}", "  HostName 127.0.0.1", f"  Port {port}", "  User peer", "  ConnectTimeout 20"]
        if identity:
            out += [f'  IdentityFile "{key}"', "  IdentitiesOnly yes"]
        return out + [f"  {e}" for e in extra] + [""]

    ctx.cfg_forwards = {
        "gate0-fwd-all": [f"LocalForward 127.0.0.1:{fp['lf_tcp']} 127.0.0.1:{P.SSH_PORT}",
                          f"LocalForward 127.0.0.1:{fp['lf_unix']} {P.DOOR_SOCK}",
                          f"RemoteForward {P.DOOR_DIR}/r-cfg.sock 127.0.0.1:{p2}",
                          f"RemoteForward 127.0.0.1:{fp['rf_tcp']} 127.0.0.1:{p2}",
                          f"DynamicForward 127.0.0.1:{fp['df']}"],
        "gate0-fwd-include": [f"LocalForward 127.0.0.1:{fp['inc_lf']} 127.0.0.1:{P.SSH_PORT}",
                              f"DynamicForward 127.0.0.1:{fp['inc_df']}"],
        "gate0-fwd-match": [f"RemoteForward 127.0.0.1:{fp['match_rf']} 127.0.0.1:{p2}"],
    }
    cfg = (["# Gate 0 synthetic SSH config (probe_ext.py); the original is restored at the end of the run.", ""]
           + block(ALIAS, P.SSH_PORT)
           + block("gate0-target", P.SSH_PORT)                  # G0-e: destination behind -J gate0-peer
           + block("gate0-agent", P.SSH_PORT, identity=False)   # G0-b: only an agent key can log in
           + block("gate0-nostream", NOSTREAM_PORT)             # G0-h: sshd with AllowStreamLocalForwarding no
           + block("gate0-fwd-all", P.SSH_PORT, extra=ctx.cfg_forwards["gate0-fwd-all"])
           + block("gate0-fwd-include", P.SSH_PORT, extra=[f"Include {INCLUDE_NAME}"])
           + ["Match originalhost gate0-fwd-match", *[f"  {e}" for e in ctx.cfg_forwards["gate0-fwd-match"]], ""]
           + block("gate0-fwd-match", P.SSH_PORT))
    (sshdir / "config").write_bytes(("\n".join(cfg) + "\n").encode("ascii"))
    (sshdir / INCLUDE_NAME).write_bytes(("\n".join(ctx.cfg_forwards["gate0-fwd-include"]) + "\n").encode("ascii"))
    shutil.copyfile(sshdir / "config", ctx.logs / "user_ssh_config.txt")
    shutil.copyfile(sshdir / "known_hosts", ctx.logs / "user_known_hosts.txt")
    sec["files"] = {"config": "logs/user_ssh_config.txt", "known_hosts": "logs/user_known_hosts.txt"}
    sec["config_acl"] = P.run(["icacls", sshdir / "config"])["stdout"].strip()[:1500]

    # Sanity login through the alias with the full environment.
    ctx.user_cfg_ok = True
    r = P.run(oneshot_argv(ctx, OK_CMD), timeout=60)
    ok = r["rc"] == 0 and r["stdout"].strip() == "ok"
    sec["alias_login_full_env"] = {"ok": ok, **P.brief(r)}
    if not ok and "permissions" in r["stderr"].lower():
        # Win32-OpenSSH refuses a config that others may write: leave only the user and SYSTEM.
        user = os.environ.get("USERNAME", "")
        for name in ("config", "known_hosts", INCLUDE_NAME):
            P.run(["icacls", sshdir / name, "/inheritance:r", "/grant:r", f"{user}:F", "/grant:r", "SYSTEM:F"])
        r = P.run(oneshot_argv(ctx, OK_CMD), timeout=60)
        ok = r["rc"] == 0 and r["stdout"].strip() == "ok"
        sec["alias_login_after_acl_fix"] = {"ok": ok, **P.brief(r)}
    ctx.user_cfg_ok = ok
    sec["facts"] = {"alias_login_ok": ok, "spaced_door_ok": ctx.sp_door_ok, "host_keys": len(keys)}
    sec["summary"] = (f"spaced door '{SP_DOOR}' {'answers' if ctx.sp_door_ok else 'DOWN'}; alias {ALIAS} via "
                      f"{sshdir}\\config login {'ok' if ok else 'FAILS: ' + P.first_line(r['stderr'])}")


# ----------------------------------------------------------------------------- G0-i

class _Budget(Exception):
    pass


def bisect_env(fn, full: dict, max_trials: int = 110, max_seconds: float = 300.0) -> dict:
    """Greedy chunked removal from the full environment down to a set where removing any single
    variable breaks the login. Variables of the plan allowlist are tried last."""
    plan = {a.upper() for a in PLAN_ALLOWLIST}
    current = sorted(full, key=lambda k: (k.upper() in plan, k.upper()))
    t0, trials, failures = time.monotonic(), [], {}

    def test(names, removed) -> bool:
        if len(trials) >= max_trials or time.monotonic() - t0 > max_seconds:
            raise _Budget
        t = trial(fn, {k: full[k] for k in names})
        trials.append({"n": len(names), "removed": removed[:10] + ([f"+{len(removed) - 10} more"] if len(removed) > 10 else []),
                       "ok": t["ok"], "rc": t["rc"]})
        if not t["ok"]:
            why = next((line for line in t["stderr_head"] if not line.startswith("debug")), f"rc={t['rc']}")
            f = failures.setdefault(why, {"count": 0, "example_removed": removed[:10], "stderr_head": t["stderr_head"]})
            f["count"] += 1
        return t["ok"]

    res = {"start_count": len(current)}
    try:
        chunk = max(1, len(current) // 2)
        while True:
            i = 0
            while i < len(current):
                removed, rest = current[i:i + chunk], current[:i] + current[i + chunk:]
                if rest and test(rest, removed):
                    current = rest
                else:
                    i += chunk
            if chunk == 1:
                break
            chunk = max(1, chunk // 2)
        changed = True  # 1-minimal: repeat single removals until none succeeds
        while changed:
            changed = False
            for k in list(current):
                if test([c for c in current if c != k], [k]):
                    current.remove(k)
                    changed = True
        res["each_single_removal_fails"] = True
        res["verified_twice"] = test(current, []) and test(current, [])
    except _Budget:
        res["budget_exhausted"] = True
    res.update(minimal=sorted(current), minimal_values=safe_values(full, sorted(current)), trials_count=len(trials),
               seconds=round(time.monotonic() - t0, 1), trials=trials, failure_stderr=failures)
    return res


def g0i_env_bisect(sec: dict, ctx, args) -> None:
    """G0-i (PLAN §2 row 7, Q6 follow-up): which variables ssh.exe needs beyond {PATH, SystemRoot, TEMP, TMP,
    USERPROFILE}. Tests the plan's candidate allowlist with -F NUL and with the default user config, then
    bisects from the full environment to a minimal working set for both shapes. Sets the environment the
    later G0 checks use (ctx.prod_env)."""
    P.need_ready(ctx)
    full = dict(os.environ)
    upper = {k.upper() for k in full}
    sec["full_count"] = len(full)
    sec["plan_allowlist_present"] = sorted(k for k in full if k.upper() in set(PLAN_ALLOWLIST))
    sec["plan_allowlist_absent"] = [a for a in PLAN_ALLOWLIST if a not in upper]
    sec["plan_allowlist_values"] = safe_values(full, sec["plan_allowlist_present"])
    shapes = {"F_NUL": lambda env: P.run(ctx.ssh.argv(remote_cmd=OK_CMD), timeout=45, env=env)}
    if getattr(ctx, "user_cfg_ok", False):
        shapes["default_config"] = lambda env: P.run(oneshot_argv(ctx, OK_CMD), timeout=45, env=env)
    else:
        sec["default_config"] = "skipped: the synthetic user config is not usable"
    for shape, fn in shapes.items():
        out = sec[shape] = {}
        out["full"] = trial(fn, full)
        out["plan_allowlist"] = trial(fn, scrub_env(PLAN_ALLOWLIST))
        out["q6_minimal_mixed_case"] = trial(fn, {k: os.environ[k] for k in Q6_MINIMAL if k in os.environ})
        out["q6_minimal_upper_case"] = trial(fn, scrub_env(Q6_MINIMAL))
        if out["full"]["ok"]:
            out["bisect"] = bisect_env(fn, full)
            minimal = out["bisect"]["minimal"]
            out["plan_allowlist_plus_minimal"] = trial(fn, scrub_env(PLAN_ALLOWLIST + tuple(minimal)))

    # The environment later checks use: the plan allowlist if it works with the default config,
    # else the plan allowlist plus the bisected minimum, else the full environment.
    dc = sec.get("default_config") if isinstance(sec.get("default_config"), dict) else {}
    extra = tuple((dc.get("bisect") or {}).get("minimal") or ())
    extra += tuple((sec["F_NUL"].get("bisect") or {}).get("minimal") or ())
    if dc.get("plan_allowlist", {}).get("ok"):
        ctx.prod_env, ctx.prod_env_name = scrub_env(PLAN_ALLOWLIST), "plan_allowlist"
    elif dc.get("plan_allowlist_plus_minimal", {}).get("ok"):
        ctx.prod_env, ctx.prod_env_name = scrub_env(PLAN_ALLOWLIST + extra), "plan_allowlist+bisect_minimum"
    else:
        ctx.prod_env, ctx.prod_env_name = None, "full"
    recommended = sorted({a.upper() for a in PLAN_ALLOWLIST} | {k.upper() for k in extra})
    sec["recommended_allowlist"] = recommended
    sec["env_for_later_checks"] = {"name": ctx.prod_env_name, "variables": sorted(ctx.prod_env) if ctx.prod_env else "all"}

    def t(shape, key):
        v = sec.get(shape, {}) if isinstance(sec.get(shape), dict) else {}
        return v.get(key, {}).get("ok") if isinstance(v.get(key), dict) else None

    sec["facts"] = {
        "plan_allowlist_F_NUL_ok": t("F_NUL", "plan_allowlist"),
        "plan_allowlist_default_config_ok": t("default_config", "plan_allowlist"),
        "q6_minimal_F_NUL_ok": t("F_NUL", "q6_minimal_upper_case"),
        "minimal_F_NUL": (sec["F_NUL"].get("bisect") or {}).get("minimal"),
        "minimal_default_config": (dc.get("bisect") or {}).get("minimal"),
        "env_for_later_checks": ctx.prod_env_name,
    }
    f = sec["facts"]
    sec["summary"] = (f"plan allowlist: -F NUL {f['plan_allowlist_F_NUL_ok']}, default config "
                      f"{f['plan_allowlist_default_config_ok']}; minimal set -F NUL {f['minimal_F_NUL']}, default config "
                      f"{f['minimal_default_config']}; later checks use env '{ctx.prod_env_name}'")


# ----------------------------------------------------------------------------- G0-a

def g0a_production_argv(sec: dict, ctx, args) -> None:
    """G0-a (PLAN §2 rows 1 and 3): the product's exact tunnel argv (ExitOnForwardFailure=no, LogLevel=VERBOSE,
    StrictHostKeyChecking=yes against the pre-seeded default known_hosts, IgnoreUnknown first, no
    StreamLocalBindUnlink) with a host alias from the default user config, a remote door directory with a
    space and an r-<16hex>-<12hex>.sock name. Do both legs work, and which stderr lines announce the
    forwards at VERBOSE (the product's level) and at debug1 (-v)?"""
    P.need_ready(ctx)
    need_sp_door(ctx)
    sec["alias_mode"], sec["env_used"] = alias_mode(ctx), env_name(ctx)
    variants = {}
    for label, front in (("verbose", ()), ("debug1", ("-v",))):
        p1, r_sock = P.free_port(), r_session_path(SP_DIR)
        argv = tunnel_argv(ctx, p1, SP_DOOR, r_sock, front=front)
        v = variants[label] = {"argv": argv, "windows_command_line": subprocess.list2cmdline(argv), "p1": p1,
                               "r_sock": r_sock, "ssh_log": f"logs/ssh-g0a-{label}.log"}
        t0 = time.monotonic()
        proc = ctx.spawn_ssh(argv, f"g0a-{label}", env=env_for(ctx))
        v["legs"] = P.wait_legs(ctx, proc, p1, r_sock, t0)
        if label == "verbose":
            v["stat"] = P.stat_paths(ctx, SP_DIR, SP_DOOR, r_sock)
            v["post_1mib_windows_to_linux"] = (P.post_from_windows(p1) if v["legs"]["l_leg"]["ok"]
                                               else "skipped: -L leg down")
            v["post_1mib_linux_to_windows"] = (P.post_from_linux(ctx, r_sock) if v["legs"]["r_leg"]["ok"]
                                               else "skipped: -R leg down")
        time.sleep(0.5)
        v["alive_after"] = proc.poll() is None
        v["sshd_log"] = ctx.sshd_log.since(t0, r"Accepted|streamlocal|forward|error|fatal", limit=20)
        P.kill_and_wait(proc)
        lines = log_lines(proc)
        v["stderr_line_count"] = len(lines)
        v["forward_lines"] = fwd_lines(lines)
        v["stderr_all_lines" if label == "verbose" else "stderr_first_lines"] = [x[:300] for x in lines[:150]]
    sec["variants"] = variants
    vb, d1 = variants["verbose"], variants["debug1"]
    sec["facts"] = {"l_leg_ok": vb["legs"]["l_leg"]["ok"], "r_leg_ok": vb["legs"]["r_leg"]["ok"],
                    "both_seconds": vb["legs"].get("both_seconds"), "alive": vb["alive_after"],
                    "post_1mib_both": P.ok_txt(vb["post_1mib_windows_to_linux"]) == P.ok_txt(vb["post_1mib_linux_to_windows"]) == "ok",
                    "forward_lines_verbose": len(vb["forward_lines"]), "forward_lines_debug1": len(d1["forward_lines"]),
                    "alias_mode": sec["alias_mode"], "env": sec["env_used"]}
    sec["summary"] = (f"production argv via {sec['alias_mode']}, env {sec['env_used']}, spaced dir: {leg_txt(vb['legs'])} "
                      f"(both {vb['legs'].get('both_seconds')} s), 1 MiB both ways "
                      f"{'ok' if sec['facts']['post_1mib_both'] else 'FAIL'}; forward-announcing stderr lines: "
                      f"VERBOSE {len(vb['forward_lines'])}, debug1 {len(d1['forward_lines'])}")


# ----------------------------------------------------------------------------- G0-b

def g0b_default_config_agent(sec: dict, ctx, args) -> None:
    """G0-b (PLAN §2 row 7): under the scrubbed case-insensitive environment, does ssh.exe find
    %USERPROFILE%\\.ssh\\config, %USERPROFILE%\\.ssh\\known_hosts and the openssh-ssh-agent named pipe?
    Each sub-result is recorded on its own; failures are data."""
    P.need_ready(ctx)
    need_user_cfg(ctx)
    envs = {"full": dict(os.environ), "plan_allowlist": scrub_env(PLAN_ALLOWLIST)}
    if ctx.prod_env and env_name(ctx) not in envs:
        envs[env_name(ctx)] = dict(ctx.prod_env)
    cfg = sec["config_and_known_hosts"] = {}
    for name, env in envs.items():
        r = P.run(oneshot_argv(ctx, OK_CMD, front=("-v",)), timeout=60, env=env)
        lines = r["stderr"].splitlines()
        cfg[name] = {"ok": r["rc"] == 0 and r["stdout"].strip() == "ok", "rc": r["rc"],
                     "config_lines": [x[:300] for x in lines if "configuration data" in x or "Applying options" in x][:10],
                     "known_hosts_lines": [x[:300] for x in lines if re.search(r"known_hosts|Found key|load_hostkeys|Host key", x)][:10],
                     "identity_lines": [x[:300] for x in lines if re.search(r"identity file|Offering|Authenticated|agent", x, re.I)][:10],
                     "stderr_tail": P.clip("\n".join(lines[-8:]), 1500)}
    # Negative control: an empty UserKnownHostsFile must fail, which proves the default file was used.
    empty = ctx.tmp / "g0b_empty_known_hosts"
    empty.write_bytes(b"")
    r = P.run(oneshot_argv(ctx, OK_CMD, extra=(f"UserKnownHostsFile={empty}",)), timeout=60, env=envs["plan_allowlist"])
    sec["known_hosts_negative_control"] = {"failed_as_expected": r["rc"] != 0, "rc": r["rc"],
                                           "stderr_head": head_lines(r["stderr"])}

    # ssh-agent: service, ssh-add over the default pipe, login with no IdentityFile (alias gate0-agent).
    agent = sec["agent"] = {}
    ps = ("$s = Get-Service ssh-agent -ErrorAction Stop; "
          "[pscustomobject]@{Status=[string]$s.Status; StartType=[string]$s.StartType} | ConvertTo-Json -Compress")

    def service(cmd):
        r = P.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd], timeout=120)
        try:
            return json.loads(r["stdout"].strip().splitlines()[-1])
        except (ValueError, IndexError):
            return P.brief(r)

    agent["service_before"] = service(ps)
    agent["service_after_enable_start"] = service("Set-Service ssh-agent -StartupType Manual -ErrorAction Stop; "
                                                  "Start-Service ssh-agent -ErrorAction Stop; " + ps)
    try:
        agent["pipe_listed"] = "openssh-ssh-agent" in os.listdir("\\\\.\\pipe\\")
    except OSError as e:
        agent["pipe_listed"] = f"{type(e).__name__}: {e}"
    ssh_add = ctx.ssh.exe.with_name("ssh-add.exe")
    plan_env = envs["plan_allowlist"]
    ctx.agent_used = True
    agent["ssh_add_key_plan_env"] = P.brief(P.run([ssh_add, ctx.key], timeout=30, env=plan_env), 600)
    agent["ssh_add_list_plan_env"] = P.brief(P.run([ssh_add, "-l"], timeout=30, env=plan_env), 600)
    sock_env = dict(plan_env, SSH_AUTH_SOCK=r"\\.\pipe\openssh-ssh-agent")
    for label, env, extra in (("login_plan_env", plan_env, ()), ("login_full_env", envs["full"], ()),
                              ("login_explicit_SSH_AUTH_SOCK", sock_env, ()),
                              ("negative_IdentityAgent_none", plan_env, ("IdentityAgent=none",))):
        r = P.run(oneshot_argv(ctx, OK_CMD, alias="gate0-agent", front=("-v",), extra=extra), timeout=60, env=env)
        lines = r["stderr"].splitlines()
        agent[label] = {"ok": r["rc"] == 0 and r["stdout"].strip() == "ok", "rc": r["rc"],
                        "agent_lines": [x[:300] for x in lines if re.search(r"agent|Offering|Server accepts|Authenticated|identity", x, re.I)][:12],
                        "stderr_tail": P.clip("\n".join(lines[-6:]), 1200)}
    P.run([ssh_add, "-D"], timeout=30, env=plan_env)

    started = agent["service_after_enable_start"]
    sec["facts"] = {f"config+known_hosts[{k}]": v["ok"] for k, v in cfg.items()}
    sec["facts"].update(known_hosts_negative_control=sec["known_hosts_negative_control"]["failed_as_expected"],
                        agent_service=started.get("Status", "unreadable") if isinstance(started, dict) else None,
                        ssh_add_ok=agent["ssh_add_key_plan_env"].get("rc") == 0,
                        agent_login_plan_env=agent["login_plan_env"]["ok"],
                        agent_negative_control=not agent["negative_IdentityAgent_none"]["ok"])
    sec["summary"] = "; ".join(f"{k}={v}" for k, v in sec["facts"].items())


# ----------------------------------------------------------------------------- G0-c

def g0c_nested_return(sec: dict, ctx, args) -> None:
    """G0-c (PLAN §2 row 1): a Windows request through -L makes the Linux door call the Windows door back
    over the -R socket before it replies (like check_channel(request_return=True)); budget 3 s. Then more
    requests on the same tunnel, plain and nested."""
    P.need_ready(ctx)
    need_sp_door(ctx)
    p1, r_sock = P.free_port(), r_session_path(SP_DIR)
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(tunnel_argv(ctx, p1, SP_DOOR, r_sock), "g0c", env=env_for(ctx))
    legs = sec["legs"] = P.wait_legs(ctx, proc, p1, r_sock, t0)
    sec.update(p1=p1, r_sock=r_sock, env_used=env_name(ctx))
    if not (legs["l_leg"]["ok"] and legs["r_leg"]["ok"]):
        sec["facts"] = {"legs_up": False}
        sec["summary"] = f"tunnel not fully up ({leg_txt(legs)}); nested check not run"
        return
    seen = len(ctx.win_door.requests)
    reqs = []
    for i, kind in enumerate(("nested", "plain", "nested", "nested", "plain")):
        headers = {"X-Gate0-Callback": r_sock} if kind == "nested" else {}
        res = l_probe(p1, path="/nested" if kind == "nested" else "/", headers=headers, timeout=10)
        res.update(seq=i + 1, kind=kind)
        if kind == "nested":
            try:
                res["door_reply"] = json.loads(res.get("answer") or "")
            except ValueError:
                res["door_reply"] = None
            cb = (res["door_reply"] or {}).get("callback") or {}
            res["ok"] = cb.get("status") == 200 and cb.get("body") == "windows-door" and res["ms"] <= 3000
        else:
            res["ok"] = res.get("answer") == "linux-door"
        reqs.append(res)
    sec["requests"] = reqs
    sec["windows_door_requests"] = [{"path": r["path"], "client": r["client"]} for r in ctx.win_door.requests[seen:]]
    nested = [r for r in reqs if r["kind"] == "nested"]
    sec["facts"] = {"legs_up": True, "nested_all_ok_within_3s": all(r["ok"] for r in nested),
                    "second_request_ok": reqs[1]["ok"], "all_ok": all(r["ok"] for r in reqs),
                    "nested_ms": [r["ms"] for r in nested],
                    "callback_ms": [((r.get("door_reply") or {}).get("callback") or {}).get("ms") for r in nested],
                    "ssh_alive": proc.poll() is None}
    f = sec["facts"]
    sec["summary"] = (f"nested callbacks ok within 3 s: {f['nested_all_ok_within_3s']} (total ms {f['nested_ms']}, "
                      f"callback ms {f['callback_ms']}); second request ok: {f['second_request_ok']}; all 5 ok: {f['all_ok']}")


# ----------------------------------------------------------------------------- G0-d

def run_as_user(user: str, password: str, cmdline: str, cwd: str, timeout: float = 90.0) -> dict:
    """Starts cmdline as another local account: CreateProcessWithLogonW, else LogonUserW (interactive,
    batch, network) + CreateProcessWithTokenW. Returns every attempt with its winerror or exit code."""
    w, attempts = win(), {}
    flags = 0x00000010 | 0x00000400  # CREATE_NEW_CONSOLE | CREATE_UNICODE_ENVIRONMENT (documented for both APIs)

    def finish(pi) -> dict:
        rc = w.k32.WaitForSingleObject(pi.hProcess, int(timeout * 1000))
        if rc == WAIT_TIMEOUT:
            w.k32.TerminateProcess(pi.hProcess, 1)
        code = U32(0)
        w.k32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
        w.k32.CloseHandle(pi.hThread)
        w.k32.CloseHandle(pi.hProcess)
        return {"started": True, "pid": int(pi.dwProcessId), "timed_out": rc == WAIT_TIMEOUT, "exit_code": int(code.value)}

    si, pi = STARTUPINFOW(), PROCESS_INFORMATION()
    si.cb = ctypes.sizeof(si)
    ok = w.adv.CreateProcessWithLogonW(user, ".", password, 1, None, ctypes.create_unicode_buffer(cmdline), flags,
                                       None, cwd, ctypes.byref(si), ctypes.byref(pi))  # 1 = LOGON_WITH_PROFILE
    attempts["CreateProcessWithLogonW"] = finish(pi) if ok else {"started": False, "error": winerr()}
    if attempts["CreateProcessWithLogonW"].get("exit_code") == 0:
        return attempts
    for logon_type, lname in ((2, "interactive"), (4, "batch"), (3, "network")):
        token = HANDLE()
        if not w.adv.LogonUserW(user, ".", password, logon_type, 0, ctypes.byref(token)):
            attempts[f"LogonUserW_{lname}"] = {"ok": False, "error": winerr()}
            continue
        try:
            si, pi = STARTUPINFOW(), PROCESS_INFORMATION()
            si.cb = ctypes.sizeof(si)
            ok = w.adv.CreateProcessWithTokenW(token, 0, None, ctypes.create_unicode_buffer(cmdline), flags, None, cwd,
                                               ctypes.byref(si), ctypes.byref(pi))
            attempts[f"CreateProcessWithTokenW_{lname}"] = finish(pi) if ok else {"started": False, "error": winerr()}
        finally:
            w.k32.CloseHandle(token)
        if attempts[f"CreateProcessWithTokenW_{lname}"].get("exit_code") == 0:
            break
    return attempts


def delete_account(user: str) -> dict:
    res = {"net_user_delete": P.brief(P.run(["net", "user", user, "/delete"], timeout=60), 300)}
    res["profile_cleanup"] = P.brief(P.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                                            f"Get-CimInstance Win32_UserProfile | Where-Object {{ $_.LocalPath -like '*\\{user}' }}"
                                            " | Remove-CimInstance -ErrorAction SilentlyContinue"], timeout=120), 300)
    return res


def second_account_binds(ctx, targets: dict) -> dict:
    """Creates a temporary local account with a random password (never recorded), runs xacct_bind.py as
    that account and as the runner account, deletes the account."""
    user = "g0b" + secrets.token_hex(3)
    password = "Aa1!" + secrets.token_urlsafe(8)[:10]  # 14 characters: net user prompts above 14
    res = {"user": user, "targets": targets}

    def scrub(obj):
        return json.loads(json.dumps(obj, default=str).replace(password, "***"))

    shared = Path((os.environ.get("SystemDrive") or "C:") + "\\") / f"gate0-xacct-{secrets.token_hex(3)}"
    target_args = [f"{k}={v}" for k, v in targets.items()]
    try:
        created = P.run(["net", "user", user, password, "/add"], timeout=60)
        res["create"] = scrub(P.brief(created, 600))
        if created["rc"] != 0:  # fallback: New-LocalUser, password via the environment, not the command line
            ps = ("$p = ConvertTo-SecureString $env:GATE0_PW -AsPlainText -Force; "
                  f"New-LocalUser -Name {user} -Password $p -AccountNeverExpires -PasswordNeverExpires | Out-Null; "
                  f"Add-LocalGroupMember -Group Users -Member {user}")
            r = P.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=120,
                      env=dict(os.environ, GATE0_PW=password))
            res["create_fallback_New_LocalUser"] = scrub(P.brief(r, 600))
            if r["rc"] != 0:
                return res
        ctx.xacct_user = user
        shared.mkdir()
        helper = shared / "xacct_bind.py"
        shutil.copyfile(HERE / "xacct_bind.py", helper)
        res["grant"] = P.brief(P.run(["icacls", shared, "/grant", f"{user}:(OI)(CI)M"], timeout=60), 300)
        out_other, out_same = shared / "other.json", shared / "same.json"
        cmdline = subprocess.list2cmdline([sys.executable, "-I", str(helper), str(out_other), *target_args])
        res["launch"] = scrub(run_as_user(user, password, cmdline, str(shared)))
        try:
            res["as_second_account"] = json.loads(out_other.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            res["as_second_account"] = f"no result: {type(e).__name__}: {e}"
        same = P.run([sys.executable, "-I", helper, out_same, *target_args], timeout=60)
        try:
            res["as_runner_account"] = json.loads(out_same.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            res["as_runner_account"] = f"no result: {type(e).__name__}: {e}; {P.brief(same, 300)}"
    finally:
        if getattr(ctx, "xacct_user", None) == user or "create" in res:
            res["delete"] = delete_account(user)
            ctx.xacct_user = None
        shutil.rmtree(shared, ignore_errors=True)
    return scrub(res)


def g0d_tcp_attribution(sec: dict, ctx, args) -> None:
    """G0-d (PLAN §2 row 6): GetExtendedTcpTable attribution. -L: every LISTEN row on 127.0.0.1:<P1> and the
    server-side ESTABLISHED row of a client connection (PID, lag until it appears). -R: the PID owning the
    client-side row (ephemeral -> 127.0.0.1:<P2>) when Linux connects through r-*.sock. Creation times via
    GetProcessTimes. Then a second local account tries to bind <P1> (held by ssh.exe) and <P3> (held by this
    process with SO_EXCLUSIVEADDRUSE)."""
    P.need_ready(ctx)
    need_sp_door(ctx)
    p1, r_sock = P.free_port(), r_session_path(SP_DIR)
    spawn_wall = time.time()
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(tunnel_argv(ctx, p1, SP_DOOR, r_sock), "g0d", env=env_for(ctx))
    legs = sec["legs"] = P.wait_legs(ctx, proc, p1, r_sock, t0)
    ssh_pid = proc.pid
    info = sec["ssh_process"] = proc_info(ssh_pid)
    if "creation_filetime" in info:
        unix = (info["creation_filetime"] - 116444736000000000) / 1e7
        info["creation_minus_popen_ms"] = round((unix - spawn_wall) * 1000, 1)
    sec.update(p1=p1, p2=ctx.win_door.port, ssh_pid=ssh_pid, probe_pid=os.getpid(), env_used=env_name(ctx))

    # -L: LISTEN rows on P1 (any address).
    listen = [r for r in tcp_rows(TCP_TABLE_OWNER_PID_LISTENER) if r["lport"] == p1]
    sec["l_listen_rows"] = [dict(r, is_ssh=r["pid"] == ssh_pid) for r in listen]
    sec["l_listen_all_ssh"] = bool(listen) and all(r["pid"] == ssh_pid for r in listen)

    # -L: server-side ESTABLISHED row for each of 5 client connections.
    samples = []
    for _ in range(5):
        s = socket.create_connection(("127.0.0.1", p1), timeout=5)
        t_conn = time.perf_counter()
        eph = s.getsockname()[1]
        server_row = client_row = None
        polls = 0
        while time.perf_counter() - t_conn < 1.0:
            rows = tcp_rows(TCP_TABLE_OWNER_PID_CONNECTIONS)
            polls += 1
            server_row = next((r for r in rows if r["laddr"] == "127.0.0.1" and r["lport"] == p1
                               and r["raddr"] == "127.0.0.1" and r["rport"] == eph), None)
            client_row = next((r for r in rows if r["lport"] == eph and r["rport"] == p1), None)
            if server_row:
                break
            time.sleep(0.002)
        lag = round((time.perf_counter() - t_conn) * 1000, 2)
        try:
            s.settimeout(5)
            s.sendall(b"GET / HTTP/1.0\r\nHost: peer.localhost\r\n\r\n")
            data = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
            answer = P.dec(data.partition(b"\r\n\r\n")[2])[:40]
        except OSError as e:
            answer = f"{type(e).__name__}: {e}"
        finally:
            s.close()
        samples.append({"client_port": eph, "server_row": server_row, "server_row_is_ssh": bool(server_row) and server_row["pid"] == ssh_pid,
                        "lag_ms": lag if server_row else None, "polls": polls,
                        "client_row_pid": client_row["pid"] if client_row else None, "answer": answer})
    sec["l_established"] = samples

    # -R: the Windows door looks up the client-side row of each incoming connection.
    door_port = ctx.win_door.port

    def inspect(client_address):
        host, port = client_address[0], client_address[1]
        t_in = time.perf_counter()
        row = None
        while time.perf_counter() - t_in < 0.25 and row is None:
            row = next((r for r in tcp_rows(TCP_TABLE_OWNER_PID_CONNECTIONS) if r["lport"] == port
                        and r["rport"] == door_port and r["laddr"] == host), None)
        return {"client": [host, port], "row": row, "lag_ms": round((time.perf_counter() - t_in) * 1000, 2),
                "pid_is_ssh": bool(row) and row["pid"] == ssh_pid,
                "process": proc_info(row["pid"]) if row else None}

    seen = len(ctx.win_door.requests)
    ctx.win_door.inspect = inspect
    try:
        sec["r_curl"] = [r_probe(ctx, r_sock) for _ in range(3)]
    finally:
        ctx.win_door.inspect = None
    sec["r_inspections"] = [r.get("inspect") or r.get("inspect_error") for r in ctx.win_door.requests[seen:]]
    insp = [x for x in sec["r_inspections"] if isinstance(x, dict)]
    sec["r_client_pid_is_ssh_all"] = bool(insp) and all(x["pid_is_ssh"] for x in insp)

    # Second local account: co-bind attempts while ssh.exe holds P1 and this process holds P3 exclusively.
    excl = socket.socket()
    excl.setsockopt(socket.SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1)
    excl.bind(("127.0.0.1", 0))
    excl.listen(4)
    p3 = excl.getsockname()[1]
    try:
        sec["second_account"] = second_account_binds(ctx, {"P1_ssh_L_listener": p1, "P3_exclusive_python": p3,
                                                           "P2_windows_door_httpserver": door_port})
    finally:
        excl.close()
    sec["ssh_alive_after"] = proc.poll() is None
    sec["l_listen_rows_after"] = [dict(r, is_ssh=r["pid"] == ssh_pid)
                                  for r in tcp_rows(TCP_TABLE_OWNER_PID_LISTENER) if r["lport"] == p1]

    def bind_txt(who, target, variant):
        v = ((sec["second_account"].get(who) or {}) if isinstance(sec["second_account"].get(who), dict) else {})
        r = (v.get("targets") or {}).get(target, {}).get(variant)
        return None if r is None else ("BOUND" if r.get("ok") else f"refused {r.get('winerror')}")

    lags = [x["lag_ms"] for x in samples if x["lag_ms"] is not None]
    sec["facts"] = {"legs": leg_txt(legs), "l_listen_all_ssh": sec["l_listen_all_ssh"],
                    "l_listen_pids": sorted({r["pid"] for r in listen}),
                    "l_established_all_ssh": all(x["server_row_is_ssh"] for x in samples),
                    "l_established_lag_ms_max": max(lags) if lags else None,
                    "r_client_pid_is_ssh_all": sec["r_client_pid_is_ssh_all"],
                    "xacct_P1_plain": bind_txt("as_second_account", "P1_ssh_L_listener", "plain@127.0.0.1"),
                    "xacct_P1_reuseaddr": bind_txt("as_second_account", "P1_ssh_L_listener", "SO_REUSEADDR@127.0.0.1"),
                    "xacct_P1_wildcard": bind_txt("as_second_account", "P1_ssh_L_listener", "plain@0.0.0.0"),
                    "xacct_P3_plain": bind_txt("as_second_account", "P3_exclusive_python", "plain@127.0.0.1"),
                    "xacct_P3_reuseaddr": bind_txt("as_second_account", "P3_exclusive_python", "SO_REUSEADDR@127.0.0.1"),
                    "same_account_P1_reuseaddr": bind_txt("as_runner_account", "P1_ssh_L_listener", "SO_REUSEADDR@127.0.0.1")}
    f = sec["facts"]
    sec["summary"] = (f"-L LISTEN pids {f['l_listen_pids']} all ssh={f['l_listen_all_ssh']}; ESTABLISHED all ssh="
                      f"{f['l_established_all_ssh']} (max lag {f['l_established_lag_ms_max']} ms); -R client pid is ssh="
                      f"{f['r_client_pid_is_ssh_all']}; 2nd account on P1: plain {f['xacct_P1_plain']}, reuseaddr "
                      f"{f['xacct_P1_reuseaddr']}, 0.0.0.0 {f['xacct_P1_wildcard']}; on exclusive P3: plain {f['xacct_P3_plain']}")


# ----------------------------------------------------------------------------- G0-e

def suspended_case(ctx, label: str, *, alias: str = ALIAS, front=()) -> dict:
    """CREATE_SUSPENDED -> kill-on-close Job -> resume -> tunnel up -> CloseHandle(job): ssh.exe and every
    descendant gone? Mirrors the product's on_spawn hook; a failed assignment kills the suspended process."""
    w = win()
    base = P.settle_sessions(ctx)
    p1, r_sock = P.free_port(), r_session_path(SP_DIR)
    argv = tunnel_argv(ctx, p1, SP_DOOR, r_sock, alias=alias, front=front)
    res = {"argv": argv}
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(argv, label, env=env_for(ctx), creationflags=CREATE_SUSPENDED)
    h = w.k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_SUSPEND_RESUME |
                          PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, 0, proc.pid)
    if not h:
        res["open_process"] = winerr()
        return res
    try:
        res["in_any_job_before_assign"] = in_job(h)
        time.sleep(1.0)
        res["p1_listening_while_suspended"] = connect_ok(p1)
        res["sshd_connections_while_suspended"] = ctx.sshd_log.since(t0, r"Connection from", limit=5)
        try:
            job = make_kill_job()
        except OSError as e:  # the product would refuse here; never resume an uncontained ssh.exe
            res["make_job"] = str(e)
            res["terminated_suspended"] = bool(w.k32.TerminateProcess(h, 1))
            return res
        assigned = bool(w.k32.AssignProcessToJobObject(job, h))
        res["assign"] = True if assigned else winerr()
        if not assigned:
            res["terminated_suspended"] = bool(w.k32.TerminateProcess(h, 1))
            w.k32.CloseHandle(job)
            return res
        res["in_new_job_after_assign"] = in_job(h, job)
        res["resume"] = resume(h, proc.pid)
        res["legs"] = P.wait_legs(ctx, proc, p1, r_sock, t0, timeout=30)
        time.sleep(0.5)
        tree = res["descendants_before_close"] = [dict(d, process=proc_info(d["pid"])) for d in descendants(proc.pid)]
        res["job_pids_before_close"] = job_pids(job)
        res["peer_sshd_before_close"] = P.count(ctx, P.PEER_SSHD)
        t_close = time.monotonic()
        res["close_job_handle"] = bool(w.k32.CloseHandle(job))
        try:
            res["ssh_exit"] = {"exited": True, "exit_code": proc.wait(15), "ms_after_close": P.ms(time.monotonic() - t_close)}
        except subprocess.TimeoutExpired:
            res["ssh_exit"] = {"exited": False}
        gone = {}
        deadline = time.monotonic() + 10
        pending = [d["pid"] for d in tree]
        while pending and time.monotonic() < deadline:
            for pid in list(pending):
                if not pid_alive(pid):
                    gone[pid] = P.ms(time.monotonic() - t_close)
                    pending.remove(pid)
            time.sleep(0.05)
        res["descendants_gone_ms"] = gone
        res["descendants_still_alive"] = pending
        res["server_sessions"] = P.poll_until(ctx, P.PEER_SSHD, base if isinstance(base, int) else 0, t_close, 30)
        res["ssh_stderr_tail"] = P.read_log(proc, 1500)
        return res
    finally:
        w.k32.CloseHandle(h)


def g0e_suspended_job(sec: dict, ctx, args) -> None:
    """G0-e (PLAN §2 row 8): from a parent that is already inside a Job, spawn ssh.exe CREATE_SUSPENDED,
    assign it to a kill-on-close Job (no breakaway), resume it, check the tunnel, close the Job handle; once
    directly and once with -J gate0-peer to alias gate0-target, so ssh.exe has a ProxyJump child. Also:
    a suspended, never-resumed ssh.exe must not reach sshd."""
    P.need_ready(ctx)
    need_sp_door(ctx)
    w = win()
    me = w.k32.GetCurrentProcess()
    sec["parent_in_job"] = in_job(me)
    if sec["parent_in_job"] is False:  # make the nested condition true: an outer job without limits
        ctx.outer_job = w.k32.CreateJobObjectW(None, None)
        sec["parent_outer_job_created"] = bool(ctx.outer_job and w.k32.AssignProcessToJobObject(ctx.outer_job, me))
        sec["parent_in_job_now"] = in_job(me)
    sec["env_used"], sec["alias_mode"] = env_name(ctx), alias_mode(ctx)
    for name, kwargs in (("direct", {}), ("proxyjump", {"alias": "gate0-target", "front": ("-J", ALIAS)})):
        try:
            sec[name] = suspended_case(ctx, f"g0e-{name}", **kwargs)
        except P.Skip as e:
            sec[name] = {"skipped": str(e)}
        except Exception as e:
            sec[name] = {"error": f"{type(e).__name__}: {e}"}
        ctx.kill_ssh()

    # A suspended ssh.exe that is terminated before resume never connects.
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(tunnel_argv(ctx, P.free_port(), SP_DOOR, r_session_path(SP_DIR)), "g0e-never-resumed",
                         env=env_for(ctx), creationflags=CREATE_SUSPENDED)
    time.sleep(2.0)
    conns = ctx.sshd_log.since(t0, r"Connection from", limit=5)
    sec["never_resumed"] = {"sshd_connection_lines": conns, "kill": P.kill_and_wait(proc)}

    def case_facts(c):
        if not isinstance(c, dict):
            return {"ran": False, "why": c}
        if "legs" not in c:
            why = c.get("skipped") or c.get("error") or c.get("make_job") or c.get("open_process") or c.get("assign")
            return {"ran": False, "why": why}
        return {"in_job_before": c.get("in_any_job_before_assign"), "assign": c.get("assign"),
                "in_new_job": c.get("in_new_job_after_assign"), "resume": c["resume"].get("method") if c["resume"].get("ok") else "FAILED",
                "legs": leg_txt(c["legs"]), "children": [d["exe"] for d in c["descendants_before_close"]],
                "ssh_exit_ms": c["ssh_exit"].get("ms_after_close"), "children_alive_after": c["descendants_still_alive"],
                "server_sessions": P.gone_txt(c["server_sessions"])}

    sec["facts"] = {"parent_in_job": sec["parent_in_job"], "direct": case_facts(sec["direct"]),
                    "proxyjump": case_facts(sec["proxyjump"]), "never_resumed_connected": bool(conns)}
    d, j = sec["facts"]["direct"], sec["facts"]["proxyjump"]
    sec["summary"] = (f"parent in job {sec['parent_in_job']}; direct: {d}; proxyjump: {j}; "
                      f"never-resumed ssh connected: {bool(conns)}")


# ----------------------------------------------------------------------------- G0-f

def g0f_ssh_G(sec: dict, ctx, args) -> None:
    """G0-f (PLAN §2 row 5): `ssh -G <alias>` (the product's build_ssh_config_dump_argv) for aliases whose
    config adds LocalForward/RemoteForward/DynamicForward directly, through Include, and through Match.
    Then the live audit: the production tunnel argv against gate0-fwd-all, which forward lines does stderr
    show at VERBOSE and at debug1, and do the config forwards really open (ClearAllForwardings=no)?"""
    P.need_ready(ctx)
    need_user_cfg(ctx)
    env = env_for(ctx)
    sec["env_used"] = env_name(ctx)
    sec["expected_forwards"] = ctx.cfg_forwards
    aliases = sec["aliases"] = {}
    for alias in (ALIAS, "gate0-fwd-all", "gate0-fwd-include", "gate0-fwd-match"):
        argv = [str(ctx.ssh.exe), "-G", "-o", "BatchMode=yes", alias]
        r = P.run(argv, timeout=30, env=env)
        lines = r["stdout"].splitlines()
        aliases[alias] = {"argv": argv, "rc": r["rc"], "line_count": len(lines),
                          "forward_lines": [x for x in lines if x.split(" ", 1)[0] in ("localforward", "remoteforward", "dynamicforward")],
                          "clearallforwardings": next((x for x in lines if x.startswith("clearallforwardings")), None),
                          "stderr": P.clip(r["stderr"].strip(), 800)}
    r = P.run([str(ctx.ssh.exe), "-G", "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes", "gate0-fwd-all"], timeout=30, env=env)
    sec["fwd_all_with_ClearAllForwardings_yes"] = {
        "rc": r["rc"], "forward_lines": [x for x in r["stdout"].splitlines()
                                         if x.split(" ", 1)[0] in ("localforward", "remoteforward", "dynamicforward")],
        "clearallforwardings": next((x for x in r["stdout"].splitlines() if x.startswith("clearallforwardings")), None)}

    live = sec["live_audit"] = {}
    if getattr(ctx, "sp_door_ok", False):
        fp = ctx.fwd_ports
        for label, front in (("verbose", ()), ("debug1", ("-v",))):
            ctx.wsl.run(f"rm -f {P.DOOR_DIR}/r-cfg.sock")
            p1, r_sock = P.free_port(), r_session_path(SP_DIR)
            proc = ctx.spawn_ssh(tunnel_argv(ctx, p1, SP_DOOR, r_sock, alias="gate0-fwd-all", front=front),
                                 f"g0f-live-{label}", env=env)
            auth = wait_auth(proc, 20)
            time.sleep(2.5)
            v = live[label] = {"auth": auth, "alive": proc.poll() is None,
                               "config_ports_listening": {k: connect_ok(fp[k]) for k in ("lf_tcp", "lf_unix", "df")},
                               "cli_l_leg": l_probe(p1)}
            P.kill_and_wait(proc)
            v["forward_lines"] = fwd_lines(log_lines(proc))
    else:
        live["skipped"] = "spaced door not running"

    def n(alias):
        return len(aliases[alias]["forward_lines"])

    sec["facts"] = {"clean_alias_forward_lines": n(ALIAS), "fwd_all": f"{n('gate0-fwd-all')}/5",
                    "include": f"{n('gate0-fwd-include')}/2", "match": f"{n('gate0-fwd-match')}/1",
                    "rc_all_zero": all(a["rc"] == 0 for a in aliases.values()),
                    "live_verbose_forward_lines": len(live.get("verbose", {}).get("forward_lines", [])),
                    "live_debug1_forward_lines": len(live.get("debug1", {}).get("forward_lines", [])),
                    "config_forwards_opened": live.get("verbose", {}).get("config_ports_listening")}
    f = sec["facts"]
    sec["summary"] = (f"ssh -G forward lines: clean {f['clean_alias_forward_lines']}, direct {f['fwd_all']}, Include "
                      f"{f['include']}, Match {f['match']}, exit codes all 0: {f['rc_all_zero']}; live audit lines "
                      f"VERBOSE {f['live_verbose_forward_lines']}, debug1 {f['live_debug1_forward_lines']}; config "
                      f"forwards opened: {f['config_forwards_opened']}")


# ----------------------------------------------------------------------------- G0-g

G0G_CASES = {
    "invite_remote": ["link", "invite", "--remote", "--json"],
    "spaces_quotes_shell": ["link", "show", "id with  two spaces", "it's", '"double"', "$HOME `id` $(id) ;|&<>*?~ #x"],
    "json_argument": ["link", "confirm", '{"code": "123 456", "note": "it\'s \\"quoted\\"", "list": [1, 2], "u": "\\u00e9"}', "--json"],
    "backslashes": ["link", "x", "C:\\path\\", 'a\\"b', "trailing\\\\", "\\\\server\\share"],
    "percent_and_bang": ["link", "x", "%PATH%", "!USERNAME!", "^caret", "100%"],
    "tab_and_newline": ["link", "x", "a\tb", "line1\nline2"],
    "non_ascii": ["link", "x", "Grüße — 日本語"],
}


def g0g_remote_cli(sec: dict, ctx, args) -> None:
    """G0-g (PLAN §2 row 9): the literal remote command of the product's _remote_cli_cmd, given as one argv
    element after `--` (build_oneshot_command_argv), turned into a Windows command line by subprocess
    (list2cmdline), parsed by ssh.exe, sent to sshd and run by the remote /bin/sh. The remote stand-in
    `ouroboros` prints the argv it received as JSON; does it equal the input exactly?"""
    P.need_ready(ctx)
    sec["env_used"], sec["alias_mode"] = env_name(ctx), alias_mode(ctx)
    cases = sec["cases"] = {}
    for name, subargs in G0G_CASES.items():
        cmd = remote_cli_cmd(subargs)
        argv = oneshot_argv(ctx, cmd)
        r = P.run(argv, timeout=60, env=env_for(ctx))
        received = None
        for line in reversed(r["stdout"].strip().splitlines()):
            try:
                received = json.loads(line)
                break
            except ValueError:
                continue
        cases[name] = {"subargs": subargs, "remote_command": cmd, "windows_command_line_tail":
                       subprocess.list2cmdline(argv)[-(len(cmd) + 200):], "rc": r["rc"], "received": received,
                       "match": received == subargs, "stdout": P.clip(r["stdout"].strip(), 800),
                       "stderr": P.clip(r["stderr"].strip(), 800)}
    sec["facts"] = {name: c["match"] for name, c in cases.items()}
    bad = [n for n, ok in sec["facts"].items() if not ok]
    sec["summary"] = (f"{len(cases) - len(bad)}/{len(cases)} argv round trips exact"
                      + (f"; mismatched: {', '.join(bad)}" if bad else ""))


# ----------------------------------------------------------------------------- G0-h

class Squatter:
    """Another listener on 127.0.0.1:<port> (plain or SO_EXCLUSIVEADDRUSE) answering `squatter`."""

    def __init__(self, exclusive: bool):
        self.sock = socket.socket()
        if exclusive:
            self.sock.setsockopt(socket.SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port, self.hits = self.sock.getsockname()[1], 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            self.hits += 1
            try:
                conn.settimeout(2)
                conn.recv(4096)
                conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 8\r\n\r\nsquatter")
            except OSError:
                pass
            finally:
                conn.close()

    def close(self):
        self.sock.close()


def negative_run(ctx, label: str, argv: list, *, p1: int | None, r_sock: str | None, sshd_log=None) -> dict:
    """Runs one production-argv ssh.exe in a broken situation: does it exit (code) or stay alive
    (ExitOnForwardFailure=no), what exactly does stderr say, does -L still answer, does -R?"""
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(argv, label, env=env_for(ctx))
    res = {"argv": argv, "auth": wait_auth(proc, 15)}
    if proc.poll() is None:
        time.sleep(2.0)  # replies to the -R global request and the -L listener setup
    res["alive_after_auth_plus_2s"] = proc.poll() is None
    res["exit_code"] = proc.poll()
    if p1:
        res["l_leg"] = l_probe(p1)
        res["l_leg_is_linux_door"] = res["l_leg"].get("answer") == "linux-door"
    if r_sock:
        res["r_leg"] = P.socket_state(ctx, r_sock)
    time.sleep(0.5)
    if proc.poll() is None:
        P.kill_and_wait(proc)
    lines = log_lines(proc)
    res["stderr_lines"] = [x[:300] for x in lines[:80]]
    res["warning_lines"] = [x[:300] for x in lines if re.search(r"warn|error|fail|refus|denied|prohibit|"
                                                              r"verification|cannot|could not|in use", x, re.I)][:20]
    res["sshd_log"] = (sshd_log or ctx.sshd_log).since(t0, P.FWD_RE + r"|Connection from|Accepted|refused|denied", limit=15)
    return res


def start_nostream_sshd(ctx) -> dict:
    """A second sshd on 127.0.0.1:2223 with AllowStreamLocalForwarding no (command-line -o only)."""
    script = (f"mkdir -p -m 0755 /run/sshd\nexec /usr/sbin/sshd -D -e -p {NOSTREAM_PORT} "
              "-o AllowStreamLocalForwarding=no -o PidFile=none\n")
    ctx.nostream_sshd_proc = ctx.wsl.popen(script, "root", stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    ctx.nostream_sshd_log = P.LineLog(ctx.nostream_sshd_proc.stderr, ctx.logs / "sshd-2223.log",
                                      "sshd -p 2223 AllowStreamLocalForwarding=no")
    t0, banner = time.monotonic(), None
    while time.monotonic() - t0 < 30 and ctx.nostream_sshd_proc.poll() is None and not banner:
        try:
            with socket.create_connection(("127.0.0.1", NOSTREAM_PORT), timeout=3) as s:
                s.settimeout(5)
                banner = s.recv(200).decode("ascii", "replace").strip() or None
        except OSError:
            time.sleep(0.3)
    eff = ctx.wsl.run(f"/usr/sbin/sshd -T -p {NOSTREAM_PORT} -o AllowStreamLocalForwarding=no "
                      "-C user=peer,host=localhost,addr=127.0.0.1 2>&1 | grep -i allowstreamlocalforwarding")
    return {"banner": banner, "seconds": round(time.monotonic() - t0, 2), "effective": eff["stdout"].strip(),
            "exit_code": ctx.nostream_sshd_proc.poll(), "log": "logs/sshd-2223.log"}


def g0h_negatives(sec: dict, ctx, args) -> None:
    """G0-h (PLAN §2 rows 2 and 3): exact stderr of the production argv (ExitOnForwardFailure=no) when sshd
    forbids stream-local forwarding, the remote door directory is absent, the door is down (stale socket /
    no socket), local P1 is taken (plain and exclusive squatter), the host key is unknown or changed, and a
    same-session re-rise after kill reuses the r-*.sock path."""
    P.need_ready(ctx)
    need_user_cfg(ctx)
    sec["env_used"] = env_name(ctx)
    sc = sec["scenarios"] = {}
    stale_dir, absent_dir = "/tmp/gate0-stale", "/tmp/gate0-absent"

    def scenario(name, fn):
        log_t0 = time.monotonic()
        try:
            sc[name] = fn()
        except P.Skip as e:
            sc[name] = {"skipped": str(e)}
        except Exception as e:
            sc[name] = {"error": f"{type(e).__name__}: {e}"}
        sc[name]["seconds"] = round(time.monotonic() - log_t0, 1)
        ctx.kill_ssh()

    def simple(name, *, door, r_dir, alias=ALIAS, extra=(), sshd_log=None, p1=None):
        p1 = p1 or P.free_port()
        r_sock = r_session_path(r_dir)
        return negative_run(ctx, f"g0h-{name}", tunnel_argv(ctx, p1, door, r_sock, alias=alias, extra=extra),
                            p1=p1, r_sock=r_sock, sshd_log=sshd_log)

    def streamlocal_disabled():
        started = start_nostream_sshd(ctx)
        if not started["banner"]:
            return {"sshd_2223": started, "skipped": "second sshd did not answer"}
        res = simple("streamlocal-disabled", door=SP_DOOR, r_dir=SP_DIR, alias="gate0-nostream",
                     sshd_log=ctx.nostream_sshd_log)
        res["sshd_2223"] = started
        return res

    def door_down_stale():
        made = ctx.wsl.run(f"rm -rf {stale_dir}; mkdir -m 700 {stale_dir} && python3 -c \"import socket; "
                           f"s=socket.socket(socket.AF_UNIX); s.bind('{stale_dir}/door.sock'); s.close()\" && "
                           f"stat -c '%a %U %F' {stale_dir}/door.sock", user="peer")
        res = simple("door-down-stale", door=f"{stale_dir}/door.sock", r_dir=stale_dir)
        res["stale_socket"] = made["stdout"].strip() or P.first_line(made["stderr"])
        return res

    def p1_taken(exclusive):
        def fn():
            sq = Squatter(exclusive)
            try:
                res = simple("p1-taken-" + ("exclusive" if exclusive else "plain"), door=SP_DOOR, r_dir=SP_DIR, p1=sq.port)
                try:
                    res["listen_rows_on_p1"] = [r for r in tcp_rows(TCP_TABLE_OWNER_PID_LISTENER) if r["lport"] == sq.port]
                except OSError as e:
                    res["listen_rows_on_p1"] = str(e)
                res["squatter_hits"] = sq.hits
                return res
            finally:
                sq.close()
        return fn

    def host_key(kind):
        def fn():
            khf = ctx.tmp / f"g0h_known_hosts_{kind}"
            if kind == "unknown":
                khf.write_bytes(b"")
            else:  # a different, valid ed25519 key for the same [host]:port
                other = ctx.tmp / "g0h_other_hostkey"
                if not other.exists():
                    P.run([ctx.ssh.exe.with_name("ssh-keygen.exe"), "-q", "-t", "ed25519", "-N", "", "-f", other], timeout=60)
                pub = other.with_name(other.name + ".pub").read_text(encoding="ascii").split()
                khf.write_bytes(f"[127.0.0.1]:{P.SSH_PORT} {pub[0]} {pub[1]}\n".encode("ascii"))
            return simple(f"hostkey-{kind}", door=SP_DOOR, r_dir=SP_DIR,
                          extra=(f"UserKnownHostsFile={khf}", f"GlobalKnownHostsFile={khf}"))
        return fn

    def rerise():
        p1, r_sock = P.free_port(), r_session_path(SP_DIR)
        argv = tunnel_argv(ctx, p1, SP_DOOR, r_sock)
        t0 = time.monotonic()
        first = ctx.spawn_ssh(argv, "g0h-rerise-first", env=env_for(ctx))
        legs = P.wait_legs(ctx, first, p1, r_sock, t0)
        killed = P.kill_and_wait(first)
        time.sleep(1.0)  # let sshd end the old session; the r-*.sock file stays
        res = negative_run(ctx, "g0h-rerise-second", argv, p1=p1, r_sock=r_sock)
        res.update(first_legs=leg_txt(legs), first_kill=killed, same_p1_and_r_sock=True)
        return res

    ctx.wsl.run(f"rm -rf {absent_dir}")
    scenario("streamlocal_disabled", streamlocal_disabled)
    scenario("remote_dir_absent", lambda: simple("remote-dir-absent", door=f"{absent_dir}/door.sock", r_dir=absent_dir))
    scenario("door_down_stale_socket", door_down_stale)
    scenario("door_down_path_absent", lambda: simple("door-down-absent", door=f"{stale_dir}/absent.sock", r_dir=stale_dir))
    scenario("p1_taken_plain_listener", p1_taken(False))
    scenario("p1_taken_exclusive_listener", p1_taken(True))
    scenario("unknown_host_key", host_key("unknown"))
    scenario("changed_host_key", host_key("changed"))
    scenario("same_session_rerise_after_kill", rerise)
    p = getattr(ctx, "nostream_sshd_proc", None)
    if p is not None and p.poll() is None:
        p.kill()
        ctx.wsl.run(f"pkill -f 'sshd -D -e -p {NOSTREAM_PORT}'; true")

    def fact(s):
        if "error" in s or "skipped" in s:
            return s.get("error") or s.get("skipped")
        state = "alive" if s.get("alive_after_auth_plus_2s") else f"exit {s.get('exit_code')}"
        l_txt = "linux-door" if s.get("l_leg_is_linux_door") else (s.get("l_leg") or {}).get("answer") or "no answer"
        return f"{state}; -L {str(l_txt)[:20]}; '{(s.get('warning_lines') or [''])[0][:140]}'"

    sec["facts"] = {name: fact(s) for name, s in sc.items()}
    sec["summary"] = " | ".join(f"{k}: {v}" for k, v in sec["facts"].items())


# ----------------------------------------------------------------------------- driver hooks

CHECKS = (("g0_setup", g0_setup), ("g0i_env_bisect", g0i_env_bisect), ("g0a_production_argv", g0a_production_argv),
          ("g0b_default_config_agent", g0b_default_config_agent), ("g0c_nested_return", g0c_nested_return),
          ("g0d_tcp_attribution", g0d_tcp_attribution), ("g0e_suspended_job", g0e_suspended_job),
          ("g0f_ssh_G", g0f_ssh_G), ("g0g_remote_cli", g0g_remote_cli), ("g0h_negatives", g0h_negatives))


def teardown(ctx) -> None:
    """Restores %USERPROFILE%\\.ssh files, stops the extra door and sshd, clears agent keys and deletes the
    temporary account if a crashed G0-d left it."""
    for attr in ("sp_door_proc", "nostream_sshd_proc"):
        p = getattr(ctx, attr, None)
        if p is not None and p.poll() is None:
            p.kill()
    if getattr(ctx, "agent_used", False) and ctx.ssh is not None:
        P.run([ctx.ssh.exe.with_name("ssh-add.exe"), "-D"], timeout=30)
    for path, data in (getattr(ctx, "user_ssh_files", None) or {}).items():
        try:
            if data is None:
                Path(path).unlink(missing_ok=True)
            else:
                Path(path).write_bytes(data)
        except OSError as e:
            P.log(f"could not restore {path}: {e}")
    if getattr(ctx, "xacct_user", None):
        delete_account(ctx.xacct_user)
        ctx.xacct_user = None
