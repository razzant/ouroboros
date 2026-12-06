#!/usr/bin/env python3
"""Gate 0 probe: Win32-OpenSSH forwarding facts for native Windows peers.

Runs on a GitHub-hosted Windows runner (.github/workflows/windows-peer-gate0.yml). The
Linux peer is the WSL distribution installed by Vampire/setup-wsl. This script provisions
it (linux_setup.sh), runs sshd on 127.0.0.1:2222 and a Unix-socket HTTP door inside it
(linux_door.py), serves a TCP door on Windows, and answers Q1..Q7 of BRIEF-gate0.md.
After Q7 it runs the extension checks G0-a..G0-i of probe_ext.py (see EXTENSION.md).
Every question is one section of <out>/report.json; a check that fails records its error
and the next check still runs.

Not for workstations: it installs packages into WSL and starts sshd there; the extension
also writes %USERPROFILE%\\.ssh\\config (restored at the end) and creates a temporary local account.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import datetime as dt
import hashlib
import http.server
import json
import os
import platform
import queue
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import probe_ext  # G0-a..G0-i; same directory, which is sys.path[0] when this file is the script

HERE = Path(__file__).resolve().parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
DEVNULL, PIPE = subprocess.DEVNULL, subprocess.PIPE
SYSTEM32_SSH = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
SSH_PORT = 2222
DOOR_DIR = "/tmp/obgate"
DOOR_SOCK = DOOR_DIR + "/door.sock"
MIB = 1024 * 1024
PEER_SSHD = "pgrep -c -u peer sshd || true"  # one sshd process runs as `peer` per live session
# sshd (LogLevel DEBUG1) lines that mark the end of a client connection.
END_RE = (r"Connection (closed|reset)|Disconnected from|Read error|Received disconnect|"
          r"Close session|session_close|do_cleanup|Timeout, client")
# sshd lines that explain how a remote (-R) forward request went.
FWD_RE = r"error|fatal|bind|listen|forward|streamlocal|in use"
WSL_ENV = dict(os.environ, WSL_UTF8="1")  # newer wsl.exe then prints its own messages as UTF-8
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback: never a proxy
LOG_FILE: Path | None = None


# ----------------------------------------------------------------------------- helpers

def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def ms(seconds: float) -> int:
    return int(round(seconds * 1000))


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def dec(data) -> str:
    """Decodes child output; wsl.exe may answer in UTF-16LE."""
    if not data:
        return ""
    if isinstance(data, str):
        return data
    if data.count(b"\x00") > len(data) // 4:
        return data.decode("utf-16-le", "replace").replace("\ufeff", "")
    return data.decode("utf-8", "replace")


def clip(text, limit: int = 2000) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + f" ...[{len(text) - limit} more chars]"


def first_line(text, limit: int = 160) -> str:
    """First meaningful line of a message, skipping `ssh -v` debug lines."""
    for line in (text or "").splitlines():
        line = line.strip()
        if line and not line.startswith("debug"):
            return line[:limit]
    return ""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_kv(text: str) -> dict:
    out = {}
    for line in (text or "").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def run(argv, *, timeout: float = 60.0, input: bytes | None = None, env: dict | None = None) -> dict:
    """Runs a child to completion: hidden window, no console input, output captured."""
    t0 = time.monotonic()
    res = {"rc": None, "stdout": "", "stderr": "", "timed_out": False}
    try:
        p = subprocess.run([str(a) for a in argv], input=input,
                           stdin=None if input is not None else DEVNULL,
                           capture_output=True, timeout=timeout, env=env, creationflags=NO_WINDOW)
        res.update(rc=p.returncode, stdout=dec(p.stdout), stderr=dec(p.stderr))
    except subprocess.TimeoutExpired as e:
        res.update(timed_out=True, stdout=dec(e.stdout), stderr=dec(e.stderr))
    except (OSError, ValueError) as e:
        res["error"] = f"{type(e).__name__}: {e}"
    res["seconds"] = round(time.monotonic() - t0, 3)
    return res


def brief(res: dict, limit: int = 1500) -> dict:
    """The part of a run() result that goes into the report."""
    out = {k: res[k] for k in ("rc", "timed_out", "seconds", "error") if k in res}
    out["stdout"] = clip(res.get("stdout", "").strip(), limit)
    out["stderr"] = clip(res.get("stderr", "").strip(), limit)
    return out


def read_lf(path: Path) -> str:
    """A script for Linux with LF line endings, whatever git's autocrlf did on checkout."""
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def read_log(proc, limit: int = 2000) -> str:
    """The end of a child's stderr log: with `ssh -v` the decisive error follows many debug lines."""
    path = getattr(proc, "gate0_log", None)
    if path is None or not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text if len(text) <= limit else f"[...{len(text) - limit} chars before] " + text[-limit:]


def kill_and_wait(proc) -> dict:
    """TerminateProcess (Popen.kill) and the time until the process is really gone."""
    t0 = time.monotonic()
    proc.kill()
    try:
        return {"exit_code": proc.wait(15), "ms_to_exit": ms(time.monotonic() - t0)}
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "ms_to_exit": None}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def try_bind(port: int) -> dict:
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))
        return {"ok": True}
    except OSError as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def http_get(port: int, timeout: float = 3.0) -> bytes:
    with OPENER.open(f"http://127.0.0.1:{port}/", timeout=timeout) as r:
        return r.read()


def http_post(port: int, body: bytes, timeout: float = 120.0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/echo", data=body, method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    with OPENER.open(req, timeout=timeout) as r:
        return r.status, r.read()


def ok_txt(item) -> str:
    return "ok" if isinstance(item, dict) and item.get("ok") else "FAIL"


def gone_txt(poll) -> str:
    if not isinstance(poll, dict):
        return "?"
    if poll.get("gone"):
        lo, hi = poll["gone_between_ms"]
        return f"gone within {lo}-{hi} ms"
    return "still there at timeout"


# ----------------------------------------------------------------------------- state

class Skip(Exception):
    """A check that cannot run because an earlier step failed."""


class Report:
    """report.json, rewritten after every check so a crash keeps what was learned."""

    def __init__(self, out: Path, runner: str):
        self.path = out / "report.json"
        self.data = {"schema": "windows-peer-gate0/2", "runner": runner,
                     "started_utc": now_utc(), "sections": {}}

    def section(self, name: str) -> dict:
        return self.data["sections"].setdefault(name, {})

    def save(self) -> None:
        """Never raises: a scanner briefly holding the file must not stop the remaining checks."""
        text = json.dumps(self.data, indent=2, ensure_ascii=False, default=str)
        tmp = self.path.with_suffix(".tmp")
        for _ in range(10):
            try:
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, self.path)
                return
            except OSError as e:
                problem = e
                time.sleep(0.3)
        log(f"could not save report.json: {problem}")


class LineLog:
    """Reads a child's stderr line by line, keeps arrival times and mirrors it to a file.
    Used for `sshd -D -e`, so server events can be timed against ssh.exe events."""

    def __init__(self, stream, path: Path, label: str):
        self.lines = []
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        threading.Thread(target=self._pump, args=(stream, path, label), daemon=True).start()

    def _pump(self, stream, path: Path, label: str) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"--- {label}, started {now_utc()}; seconds since start, then the line\n")
            for raw in iter(stream.readline, b""):
                t = time.monotonic()
                text = dec(raw).rstrip()
                with self.lock:
                    self.lines.append((t, text))
                f.write(f"{t - self.t0:9.3f} {text}\n")
                f.flush()

    def since(self, t_ref: float, pattern: str = "", limit: int = 30) -> list:
        with self.lock:
            items = [(t, s) for t, s in self.lines if t >= t_ref]
        if pattern:
            items = [(t, s) for t, s in items if re.search(pattern, s)]
        return [{"ms": ms(t - t_ref), "line": s[:300]} for t, s in items[:limit]]


class Wsl:
    """Runs bash scripts inside the WSL distribution. A script travels on stdin (`bash -s`),
    so no Windows command-line quoting is involved."""
    PREFIX = "cd /; export PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C.UTF-8\n"

    def __init__(self, distro_args: list):
        self.distro_args = distro_args

    def argv(self, user: str) -> list:
        return ["wsl.exe", *self.distro_args, "-u", user, "-e", "bash", "-s"]

    def run(self, script: str, user: str = "root", timeout: float = 60.0) -> dict:
        return run(self.argv(user), input=(self.PREFIX + script).encode(), timeout=timeout, env=WSL_ENV)

    def popen(self, script: str, user: str, stdout, stderr) -> subprocess.Popen:
        """A long-running Linux process (sshd, the door), attached to its wsl.exe for the whole run."""
        p = subprocess.Popen(self.argv(user), stdin=PIPE, stdout=stdout, stderr=stderr,
                             env=WSL_ENV, creationflags=NO_WINDOW)
        p.stdin.write((self.PREFIX + script).encode())
        p.stdin.close()
        return p


class Ssh:
    """Command lines for one ssh.exe binary, with the options the brief requires on every call."""

    def __init__(self, exe: Path, key: Path, known_hosts: Path, cfg: list):
        self.exe, self.key, self.known_hosts, self.cfg = exe, key, known_hosts, cfg

    def argv(self, *extra: str, remote_cmd: str | None = None, verbose: bool = False) -> list:
        argv = [str(self.exe), *self.cfg, "-i", str(self.key),
                "-o", f"UserKnownHostsFile={self.known_hosts}",
                "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=20", "-p", str(SSH_PORT)]
        if verbose:
            argv.append("-v")
        argv += [*extra, "peer@127.0.0.1"]
        if remote_cmd:
            argv.append(remote_cmd)
        return argv


class WinDoor:
    """HTTP door on 127.0.0.1:<P2> on Windows: GET answers `windows-door`; POST echoes the body and
    remembers its sha256, so a Linux-to-Windows round trip can be checked on both ends.
    Every request is noted in `requests` (path, client address); if `inspect` is set (G0-d), it is
    called with the client address before the reply, while the connection is still open."""

    def __init__(self):
        received = self.received = []
        self.requests = []
        self.inspect = None
        door = self

        def note(handler) -> None:
            entry = {"t": time.monotonic(), "path": handler.path, "client": list(handler.client_address)}
            if door.inspect is not None:
                try:
                    entry["inspect"] = door.inspect(handler.client_address)
                except Exception as e:  # attribution is data; the door must still answer
                    entry["inspect_error"] = f"{type(e).__name__}: {e}"
            door.requests.append(entry)

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                log("windows-door: " + (fmt % args))

            def _reply(self, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                note(self)
                self._reply(b"windows-door")

            def do_POST(self):
                note(self)
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                received.append(sha(body))
                self._reply(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


class Ctx:
    """Shared state: temp files, the Linux peer, both doors and every ssh.exe this run started."""

    def __init__(self, out: Path):
        self.logs = out / "logs"
        self.tmp = self.key = self.known_hosts = self.empty_config = None
        self.wsl = self.ssh = self.win_door = None
        self.sshd_proc = self.sshd_log = self.door_proc = None
        self.ready = False
        self.baseline = None  # sshd processes of `peer` before Q2's session
        self.handover = None  # (Q2's live ssh.exe, its -L port), killed on purpose in Q3
        self.procs = []

    def spawn_ssh(self, argv, label: str, stdin=DEVNULL, stdout=DEVNULL, env: dict | None = None,
                  creationflags: int = 0) -> subprocess.Popen:
        """Starts ssh.exe hidden (CREATE_NO_WINDOW, plus any extra flags such as CREATE_SUSPENDED);
        its stderr goes to logs/ssh-<label>.log. env=None inherits the probe's environment."""
        path = self.logs / f"ssh-{label}.log"
        with open(path, "wb") as err:
            p = subprocess.Popen([str(a) for a in argv], stdin=stdin, stdout=stdout, stderr=err,
                                 env=env, creationflags=NO_WINDOW | creationflags)
        p.gate0_log = path
        self.procs.append(p)
        return p

    def kill_ssh(self, keep=None) -> None:
        for p in self.procs:
            if p is not keep and p.poll() is None:
                kill_and_wait(p)
        self.procs = [p for p in self.procs if p is keep]


def need_ready(ctx: Ctx) -> None:
    if not ctx.ready:
        raise Skip("the Linux peer or the key login is not ready (see section setup)")


# ----------------------------------------------------------------------------- Linux-side probes

def count(ctx: Ctx, script: str):
    """Runs a script inside WSL that prints one number."""
    r = ctx.wsl.run(script, timeout=30)
    try:
        return int(r["stdout"].split()[-1])
    except (IndexError, ValueError):
        return None


def settle_sessions(ctx: Ctx, timeout: float = 15.0):
    """Waits until `peer` has no SSH session left (earlier one-shot sessions may still be closing)."""
    deadline = time.monotonic() + timeout
    n = count(ctx, PEER_SSHD)
    while n not in (0, None) and time.monotonic() < deadline:
        time.sleep(0.3)
        n = count(ctx, PEER_SSHD)
    return n


def poll_until(ctx: Ctx, script: str, target: int, t_ref: float, timeout: float) -> dict:
    """Re-counts until the count is <= target. gone_between_ms brackets the moment in ms after t_ref:
    start of the last check that still saw it .. end of the first check that did not."""
    samples, last_seen = [], 0
    deadline = time.monotonic() + timeout
    while True:
        t_call = time.monotonic()
        n = count(ctx, script)
        samples.append([ms(t_call - t_ref), n])
        if n is not None and n <= target:
            return {"gone": True, "gone_between_ms": [last_seen, ms(time.monotonic() - t_ref)],
                    "samples": samples[-15:]}
        last_seen = ms(t_call - t_ref)
        if time.monotonic() > deadline:
            return {"gone": False, "last_count": n, "samples": samples[-15:]}
        time.sleep(0.1)


def stat_paths(ctx: Ctx, *paths: str) -> dict:
    """Mode, owner and type of paths inside WSL, e.g. {'/tmp/obgate/r-a.sock': '600 peer:peer socket'}."""
    quoted = " ".join(shlex.quote(p) for p in paths)
    r = ctx.wsl.run(f"for p in {quoted}; do echo \"$p=$(stat -c '%a %U:%G %F' \"$p\" 2>&1)\"; done")
    return parse_kv(r["stdout"]) or brief(r)


def socket_state(ctx: Ctx, path: str) -> dict:
    """Whether a Unix socket file exists inside WSL and whether anything still answers on it."""
    q = shlex.quote(path)
    r = ctx.wsl.run(
        f"if [ -S {q} ]; then echo exists=yes; echo \"stat=$(stat -c '%a %U:%G' {q})\"; "
        f"else echo exists=no; fi\n"
        f"if err=$(curl -sS --max-time 3 --unix-socket {q} http://x/ 2>&1 >/dev/null); "
        f"then echo connect=ok; else echo \"connect=fail: $err\"; fi\n")
    return parse_kv(r["stdout"]) or brief(r)


def fwd_argv(ctx: Ctx, p1: int, r_sock: str, verbose: bool = True) -> list:
    """The candidate Windows design: one foreground ssh.exe per link carrying both CLI forwards."""
    return ctx.ssh.argv("-N", "-T", "-o", "ExitOnForwardFailure=yes", "-o", "ClearAllForwardings=no",
                        "-o", "ServerAliveInterval=15", "-L", f"127.0.0.1:{p1}:{DOOR_SOCK}",
                        "-R", f"{r_sock}:127.0.0.1:{ctx.win_door.port}", verbose=verbose)


def wait_legs(ctx: Ctx, proc, p1: int, r_sock: str, t0: float, timeout: float = 40.0) -> dict:
    """Polls both forwards of one ssh.exe until each answers once. Seconds count from t0 (ssh.exe
    start). Resolution: about 0.1 s for -L, one wsl.exe round trip for -R."""
    res = {"l_leg": {"ok": False}, "r_leg": {"ok": False}}
    deadline = time.monotonic() + timeout

    def poll_l():  # Windows: GET http://127.0.0.1:<P1>/ must reach the Linux door
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                body = http_get(p1, timeout=3)
                res["l_leg"] = {"ok": body == b"linux-door", "answer": dec(body)[:60],
                                "seconds": round(time.monotonic() - t0, 3)}
                return
            except Exception as e:  # not listening yet, or the remote socket refused
                res["l_leg"]["last_error"] = f"{type(e).__name__}: {e}"[:300]
            time.sleep(0.1)

    def poll_r():  # WSL: curl over the -R socket must reach the Windows door
        while time.monotonic() < deadline and proc.poll() is None:
            r = ctx.wsl.run(f"curl -sS --max-time 3 --unix-socket {shlex.quote(r_sock)} http://x/",
                            user="peer", timeout=20)
            if r["rc"] == 0:
                res["r_leg"] = {"ok": r["stdout"].strip() == "windows-door", "answer": r["stdout"].strip()[:60],
                                "seconds": round(time.monotonic() - t0, 3)}
                return
            res["r_leg"]["last_error"] = clip((r["stderr"] or r.get("error") or "").strip(), 300)
            time.sleep(0.2)

    threads = [threading.Thread(target=poll_l, daemon=True), threading.Thread(target=poll_r, daemon=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout + 30)
    l_leg, r_leg = res["l_leg"], res["r_leg"]
    res["both_seconds"] = max(l_leg["seconds"], r_leg["seconds"]) if l_leg["ok"] and r_leg["ok"] else None
    res["ssh_exit_code"] = proc.poll()
    if proc.poll() is not None:
        res["ssh_stderr"] = read_log(proc)
    return res


def post_from_windows(p1: int) -> dict:
    """1 MiB POST from Windows through -L to the Linux door, which echoes it back."""
    body = os.urandom(MIB)
    t0 = time.monotonic()
    try:
        status, back = http_post(p1, body)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return {"ok": status == 200 and back == body, "status": status, "bytes_back": len(back),
            "sent_sha256": sha(body), "back_sha256": sha(back), "seconds": round(time.monotonic() - t0, 3)}


def post_from_linux(ctx: Ctx, r_sock: str) -> dict:
    """1 MiB POST from inside WSL through -R to the Windows door, which echoes it back. The hash is
    compared at three points: sent by curl, received by the Windows door, returned to curl."""
    seen = len(ctx.win_door.received)
    script = (
        'f=$(mktemp); r=$(mktemp)\n'
        f'head -c {MIB} /dev/urandom > "$f"\n'
        'echo "sent_sha256=$(sha256sum < "$f" | cut -d" " -f1)"\n'
        f'echo "curl=$(curl -sS --max-time 120 --unix-socket {shlex.quote(r_sock)} -H Expect: '
        '-H Content-Type:application/octet-stream --data-binary @"$f" -o "$r" '
        "-w '%{http_code} %{time_total}s %{size_download}B' http://x/echo 2>&1)\"\n"
        'echo "back_sha256=$(sha256sum < "$r" | cut -d" " -f1)"\n'
        'rm -f "$f" "$r"\n')
    r = ctx.wsl.run(script, user="peer", timeout=180)
    kv = parse_kv(r["stdout"])
    kv["windows_door_sha256"] = ctx.win_door.received[seen] if len(ctx.win_door.received) > seen else None
    kv["ok"] = bool(kv.get("sent_sha256")) and kv.get("sent_sha256") == kv.get("back_sha256") == kv["windows_door_sha256"]
    if not kv["ok"]:
        kv["raw"] = brief(r)
    return kv


# ----------------------------------------------------------------------------- setup

def start_sshd(ctx: Ctx, sec: dict, extra: str) -> None:
    """sshd in the foreground inside WSL (`sshd -D -e`), so its log reaches us line by line."""
    if ctx.sshd_proc is not None:  # restart: stop ours first
        ctx.wsl.run("pkill -x sshd; sleep 1; true", timeout=30)
        if ctx.sshd_proc.poll() is None:
            ctx.sshd_proc.kill()
    label = "sshd -D -e" + extra
    ctx.sshd_proc = ctx.wsl.popen(f"mkdir -p -m 0755 /run/sshd\nexec /usr/sbin/sshd -D -e{extra}\n", "root",
                                  stdout=DEVNULL, stderr=PIPE)
    ctx.sshd_log = LineLog(ctx.sshd_proc.stderr, ctx.logs / "sshd.log", label)
    t0, banner = time.monotonic(), None
    while time.monotonic() - t0 < 60 and ctx.sshd_proc.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1", SSH_PORT), timeout=3) as s:
                s.settimeout(5)
                banner = s.recv(200).decode("ascii", "replace").strip() or None
        except OSError:
            pass
        if banner:
            break
        time.sleep(0.3)
    sec.setdefault("sshd_starts", []).append({"command": label, "banner": banner,
                                              "seconds": round(time.monotonic() - t0, 2),
                                              "exit_code": ctx.sshd_proc.poll()})
    if banner is None:
        # A port inside a range Windows reserved (WSL1 binds on the Windows stack) fails with EACCES.
        sec["excluded_tcp_port_ranges"] = brief(run(["netsh", "interface", "ipv4", "show",
                                                     "excludedportrange", "protocol=tcp"]))
        raise RuntimeError("sshd did not answer on 127.0.0.1:2222 (see logs/sshd.log)")


def config_trials(ctx: Ctx, exe: Path) -> dict:
    """One-shot logins with -F NUL (the brief's choice), -F none (OpenSSH's documented "read no
    config" value, recorded for comparison) and an explicit empty file (the brief's fallback)."""
    trials = {}
    for label, cfg in (("F_NUL", ["-F", "NUL"]), ("F_none", ["-F", "none"]),
                       ("F_empty_file", ["-F", str(ctx.empty_config)])):
        r = run(Ssh(exe, ctx.key, ctx.known_hosts, cfg).argv(remote_cmd="/bin/sh -c 'printf ok'"), timeout=60)
        trials[label] = {"cfg": cfg, "ok": r["rc"] == 0 and r["stdout"].strip() == "ok", **brief(r)}
    return trials


def setup(sec: dict, ctx: Ctx, args) -> None:
    """Not a question: key pair, Linux peer (packages, user, sshd, door), Windows door, -F choice."""
    sec["setup_wsl_step_outcome"] = args.wsl_setup_outcome
    ctx.tmp = Path(tempfile.mkdtemp(prefix="gate0-", dir=os.environ.get("RUNNER_TEMP") or None))
    ctx.key, ctx.known_hosts = ctx.tmp / "id_ed25519", ctx.tmp / "known_hosts"
    ctx.empty_config = ctx.tmp / "empty_ssh_config"
    ctx.empty_config.write_bytes(b"")
    exe = SYSTEM32_SSH if SYSTEM32_SSH.is_file() else Path(shutil.which("ssh") or SYSTEM32_SSH)
    sec["ssh_exe"] = str(exe)

    # ed25519 key without passphrase, made by the Windows ssh-keygen in the job's temp dir.
    keygen = exe.with_name("ssh-keygen.exe")
    made = run([keygen, "-q", "-t", "ed25519", "-N", "", "-C", "gate0-probe", "-f", ctx.key], timeout=60)
    key = sec["key"] = {"keygen": brief(made)}
    if made["rc"] != 0:
        raise RuntimeError("ssh-keygen failed")
    # Win32-OpenSSH ignores a private key that other accounts may read: keep only the runner account.
    key["acl_before"] = run(["icacls", ctx.key])["stdout"].strip()
    key["acl_change"] = brief(run(["icacls", ctx.key, "/inheritance:r", "/grant:r",
                                   os.environ.get("USERNAME", "") + ":F"]))
    key["acl_after"] = run(["icacls", ctx.key])["stdout"].strip()
    pub = ctx.key.with_name(ctx.key.name + ".pub")
    key["fingerprint"] = run([keygen, "-l", "-f", pub])["stdout"].strip()
    pubkey = pub.read_text(encoding="ascii").strip()

    # The distribution setup-wsl registered. Its WSL name is not documented, so look it up.
    listed = run(["wsl.exe", "--list", "--quiet"], timeout=120, env=WSL_ENV)
    names = [n.strip() for n in listed["stdout"].replace("\x00", "").splitlines() if n.strip()]
    want = args.distro.lower()
    chosen = next((n for n in names if n.lower() == want), None) or next(
        (n for n in names if "ubuntu" in n.lower() and want.rsplit("-", 1)[-1] in n), None)
    sec["wsl"] = {"names": names, "chosen": chosen, "list_quiet": brief(listed),
                  "list_verbose": brief(run(["wsl.exe", "--list", "--verbose"], timeout=60, env=WSL_ENV)),
                  "wsl_version_output": brief(run(["wsl.exe", "--version"], timeout=60, env=WSL_ENV))}
    ctx.wsl = Wsl(["-d", chosen] if chosen else [])  # no -d means the default distribution

    # Packages, user `peer` with our public key, sshd config and the door script (as root).
    door_b64 = base64.b64encode((HERE / "linux_door.py").read_bytes().replace(b"\r\n", b"\n")).decode("ascii")
    script = f"GATE0_PUBKEY={shlex.quote(pubkey)}\nGATE0_DOOR_B64={door_b64}\n" + read_lf(HERE / "linux_setup.sh")
    prov = ctx.wsl.run(script, timeout=600)
    (ctx.logs / "linux_setup.log").write_text(
        f"{prov['stdout']}\n--- stderr ---\n{prov['stderr']}\n{prov.get('error', '')}\n", encoding="utf-8")
    sec["provision"] = {"rc": prov["rc"], "seconds": prov["seconds"], "timed_out": prov["timed_out"],
                        "error": prov.get("error"), "log": "logs/linux_setup.log",
                        "tail": clip("\n".join((prov["stdout"] + "\n" + prov["stderr"]).strip().splitlines()[-25:]), 3000)}
    if prov["rc"] != 0:
        raise RuntimeError(f"linux_setup.sh failed (rc={prov['rc']}); see logs/linux_setup.log")

    # Facts about the Linux side that the brief asks for.
    facts = ctx.wsl.run('echo "uname_a=$(uname -a)"\n'
                        'echo "kernel=$(uname -r)"\n'
                        'echo "ssh_version=$(ssh -V 2>&1)"\n'
                        '. /etc/os-release; echo "os_pretty=$PRETTY_NAME"; echo "os_version_id=$VERSION_ID"\n'
                        'echo "python3=$(python3 --version 2>&1)"\n'
                        'echo "curl=$(curl --version 2>&1 | head -n1)"\n')
    lx = sec["linux"] = parse_kv(facts["stdout"]) or brief(facts)
    kernel = lx.get("kernel", "")
    lx["observed_wsl_version"] = 1 if "Microsoft" in kernel else (2 if "microsoft" in kernel.lower() else None)
    # sshd -T, like sshd -t, wants /run/sshd; /run does not survive a restart of the WSL instance.
    eff = ctx.wsl.run("mkdir -p -m 0755 /run/sshd\n/usr/sbin/sshd -T -C user=peer,host=localhost,addr=127.0.0.1 2>&1")
    (ctx.logs / "sshd-T.txt").write_text(eff["stdout"], encoding="utf-8")
    values = dict(line.split(" ", 1) for line in eff["stdout"].splitlines() if " " in line)
    sec["sshd_effective"] = {k: values.get(k) for k in (
        "port", "listenaddress", "allowstreamlocalforwarding", "streamlocalbindunlink", "streamlocalbindmask",
        "allowtcpforwarding", "disableforwarding", "usepam", "clientaliveinterval", "clientalivecountmax",
        "tcpkeepalive", "maxsessions", "loglevel")}

    start_sshd(ctx, sec, "")

    # Linux door: runs as peer on /tmp/obgate/door.sock (directory 0700, socket 0600).
    with open(ctx.logs / "linux_door.log", "wb") as door_log:
        ctx.door_proc = ctx.wsl.popen(f"exec python3 -u /opt/gate0/linux_door.py {DOOR_SOCK}\n", "peer",
                                      stdout=door_log, stderr=subprocess.STDOUT)
    t0, answer = time.monotonic(), None
    while answer is None and time.monotonic() - t0 < 30 and ctx.door_proc.poll() is None:
        r = ctx.wsl.run(f"curl -sS --max-time 2 --unix-socket {DOOR_SOCK} http://x/", user="peer", timeout=20)
        if r["rc"] == 0:
            answer = r["stdout"].strip()
        else:
            time.sleep(0.3)
    sec["linux_door"] = {"answer": answer, "seconds": round(time.monotonic() - t0, 2),
                         "stat": stat_paths(ctx, DOOR_DIR, DOOR_SOCK)}
    if answer != "linux-door":
        raise RuntimeError("the Linux door did not answer (see logs/linux_door.log)")

    # Windows door on 127.0.0.1:<P2>.
    ctx.win_door = WinDoor()
    sec["windows_door"] = {"port": ctx.win_door.port, "self_test": dec(http_get(ctx.win_door.port))}

    trials = sec["config_trials"] = config_trials(ctx, exe)
    if not any(t["ok"] for t in trials.values()):
        # Key login failed with the distro's sshd defaults. Retry once with PAM off to tell a WSL/PAM
        # problem from a client problem; the report says which sshd configuration the checks used.
        start_sshd(ctx, sec, " -o UsePAM=no")
        sec["sshd_fallback_usepam_no"] = True
        trials = sec["config_trials_usepam_no"] = config_trials(ctx, exe)
    used = next((label for label in ("F_NUL", "F_empty_file", "F_none") if trials[label]["ok"]), None)
    sec["config_used"] = used
    if used is None:
        raise RuntimeError("ssh.exe could not log in to the Linux peer (see config_trials)")
    ctx.ssh = Ssh(exe, ctx.key, ctx.known_hosts, trials[used]["cfg"])
    ctx.ready = True

    eff_v = sec["sshd_effective"]
    sec["summary"] = (f"WSL{lx.get('observed_wsl_version')} {lx.get('os_pretty')} ({kernel}), "
                      f"{lx.get('ssh_version')}; AllowStreamLocalForwarding={eff_v.get('allowstreamlocalforwarding')}, "
                      f"StreamLocalBindUnlink={eff_v.get('streamlocalbindunlink')}; key login ok with "
                      f"{' '.join(ctx.ssh.cfg)}; -F NUL {'works' if trials['F_NUL']['ok'] else 'fails'}"
                      + ("; sshd needed UsePAM=no" if sec.get("sshd_fallback_usepam_no") else ""))


# ----------------------------------------------------------------------------- Q1..Q7

def q1_inventory(sec: dict, ctx: Ctx, args) -> None:
    """Q1: which ssh.exe a process finds and its version, the OpenSSH capability state, and the two
    POSIX features that Windows Python lacks (socket.AF_UNIX, os.getuid)."""
    def version(exe):
        r = run([exe, "-V"], timeout=30)  # ssh -V prints to stderr
        return (r["stderr"] or r["stdout"]).strip() or brief(r)

    on_path = shutil.which("ssh")
    sec["path_ssh"] = {"path": on_path, "version": version(on_path) if on_path else None}
    sec["system32_ssh"] = {"path": str(SYSTEM32_SSH), "exists": SYSTEM32_SSH.is_file(),
                           "version": version(SYSTEM32_SSH) if SYSTEM32_SSH.is_file() else None}
    sec["path_dirs_with_ssh_exe"] = [d for d in os.environ.get("PATH", "").split(os.pathsep)
                                     if d and os.path.isfile(os.path.join(d, "ssh.exe"))]
    sec["other_ssh"] = {p: version(p) for p in (r"C:\Program Files\OpenSSH\ssh.exe",
                                                r"C:\Program Files\Git\usr\bin\ssh.exe") if os.path.isfile(p)}
    cap = run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
               "Get-WindowsCapability -Online -Name 'OpenSSH*' | "
               "Select-Object Name, @{Name='State'; Expression={[string]$_.State}} | ConvertTo-Json -Compress"],
              timeout=300)
    try:
        sec["capability"] = json.loads(cap["stdout"])
    except ValueError:
        sec["capability"] = brief(cap)
    sec["python"] = {"version": sys.version, "executable": sys.executable, "platform": platform.platform(),
                     "socket_AF_UNIX": hasattr(socket, "AF_UNIX"), "os_getuid": hasattr(os, "getuid")}

    caps = sec["capability"] if isinstance(sec["capability"], list) else [sec["capability"]]
    caps_txt = ", ".join(f"{c.get('Name')}={c.get('State')}" for c in caps
                         if isinstance(c, dict) and "Name" in c) or "unreadable"
    sec["summary"] = (f"PATH ssh: {on_path} ({first_line(str(sec['path_ssh']['version']))}); "
                      f"System32: {first_line(str(sec['system32_ssh']['version']))}; capability: {caps_txt}; "
                      f"AF_UNIX={sec['python']['socket_AF_UNIX']}, getuid={sec['python']['os_getuid']}")


def q2_mixed_forwarding(sec: dict, ctx: Ctx, args) -> None:
    """Q2: one ssh.exe carrying both CLI forwards of the candidate design: -L Windows TCP loopback ->
    Linux Unix socket (the Linux door) and -R Linux Unix socket -> Windows TCP loopback (the Windows
    door). Do both legs answer and how fast, what mode/owner does the -R socket get, do 1 MiB bodies
    survive both ways?"""
    need_ready(ctx)
    p1, r_a = free_port(), DOOR_DIR + "/r-a.sock"
    sec["peer_sessions_before"] = ctx.baseline = settle_sessions(ctx)
    argv = fwd_argv(ctx, p1, r_a)
    sec.update(argv=argv, p1=p1, p2=ctx.win_door.port, ssh_log="logs/ssh-q2.log")
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(argv, "q2")
    legs = sec["legs"] = wait_legs(ctx, proc, p1, r_a, t0)
    sec["sshd_log"] = ctx.sshd_log.since(t0, r"Accepted|streamlocal|forward", limit=15)
    sec["stat"] = stat_paths(ctx, DOOR_DIR, DOOR_SOCK, r_a)
    sec["post_1mib_windows_to_linux"] = post_from_windows(p1) if legs["l_leg"]["ok"] else "skipped: -L leg down"
    sec["post_1mib_linux_to_windows"] = post_from_linux(ctx, r_a) if legs["r_leg"]["ok"] else "skipped: -R leg down"
    sec["ssh_running_after"] = proc.poll() is None
    if proc.poll() is None:
        ctx.handover = (proc, p1)  # Q3 kills exactly this process

    l_leg, r_leg = legs["l_leg"], legs["r_leg"]
    sec["summary"] = (f"-L {ok_txt(l_leg)} at {l_leg.get('seconds')} s, -R {ok_txt(r_leg)} at {r_leg.get('seconds')} s "
                      f"(both {legs.get('both_seconds')} s); r-a.sock {sec['stat'].get(r_a, '?')}; 1 MiB "
                      f"Windows->Linux {ok_txt(sec['post_1mib_windows_to_linux'])}, "
                      f"Linux->Windows {ok_txt(sec['post_1mib_linux_to_windows'])}")


def restart_r_only(ctx: Ctx, r_sock: str, extra: list, label: str, wait: float = 15.0) -> dict:
    """ssh.exe with only `-R r_sock:127.0.0.1:<P2>` and ExitOnForwardFailure=yes: does it exit, with
    what message, and if it keeps running, does the forward really reach the Windows door?"""
    settle_sessions(ctx)
    argv = ctx.ssh.argv("-N", "-T", "-o", "ExitOnForwardFailure=yes", *extra,
                        "-R", f"{r_sock}:127.0.0.1:{ctx.win_door.port}")
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(argv, label)
    try:
        rc = proc.wait(wait)
    except subprocess.TimeoutExpired:
        rc = None
    res = {"extra_options": extra, "exit_code": rc, "seconds": round(time.monotonic() - t0, 2)}
    if rc is None:
        r = ctx.wsl.run(f"curl -sS --max-time 3 --unix-socket {shlex.quote(r_sock)} http://x/",
                        user="peer", timeout=20)
        res["still_running"] = True
        res["r_leg_answer"] = r["stdout"].strip() or first_line(r["stderr"])
        kill_and_wait(proc)
    res["stderr"] = read_log(proc, 1500)
    res["sshd_log"] = ctx.sshd_log.since(t0, FWD_RE, limit=12)
    return res


def new_path(ctx: Ctx, r_sock: str, label: str) -> dict:
    """A reconnect on a fresh -R path and a fresh -L port, as a per-session socket name would do."""
    settle_sessions(ctx)
    p1, t0 = free_port(), time.monotonic()
    proc = ctx.spawn_ssh(fwd_argv(ctx, p1, r_sock), label)
    res = wait_legs(ctx, proc, p1, r_sock, t0)
    res["stat"] = stat_paths(ctx, r_sock)
    kill_and_wait(proc)
    return res


def q3_drop_reconnect(sec: dict, ctx: Ctx, args) -> None:
    """Q3: kill ssh.exe. Does r-a.sock stay on Linux, does the server session end and how fast, and can
    a new ssh.exe bind the same -R path, a new path, or the same path with the client option
    StreamLocalBindUnlink=yes?"""
    need_ready(ctx)
    r_a = DOOR_DIR + "/r-a.sock"
    if ctx.handover:
        (proc, p1), ctx.handover = ctx.handover, None
        sec["session"] = "the live ssh.exe from Q2"
    else:  # Q2 left no live session: start an equivalent one on a clean path
        ctx.wsl.run(f"rm -f {r_a}")
        ctx.baseline = settle_sessions(ctx)
        p1 = free_port()
        proc = ctx.spawn_ssh(fwd_argv(ctx, p1, r_a), "q3-initial")
        sec["session"] = {"started_here": True, "legs": wait_legs(ctx, proc, p1, r_a, time.monotonic())}
    base = ctx.baseline if isinstance(ctx.baseline, int) else 0
    sec["before_kill"] = {"peer_sshd": count(ctx, PEER_SSHD), "r_a": socket_state(ctx, r_a)}
    t_kill = time.monotonic()
    sec["kill"] = kill_and_wait(proc)
    sec["server_session_pgrep"] = poll_until(ctx, PEER_SSHD, base, t_kill, 30)
    sec["server_session_log"] = ctx.sshd_log.since(t_kill, END_RE)
    sec["r_a_after_kill"] = socket_state(ctx, r_a)
    sec["p1_rebind_after_kill"] = try_bind(p1)
    sec["restart_same_path"] = restart_r_only(ctx, r_a, [], "q3-same-path")
    sec["restart_new_path_r_b"] = new_path(ctx, DOOR_DIR + "/r-b.sock", "q3-new-path")
    sec["restart_same_path_client_StreamLocalBindUnlink_yes"] = restart_r_only(
        ctx, r_a, ["-o", "StreamLocalBindUnlink=yes"], "q3-same-path-unlink")

    after, same = sec["r_a_after_kill"], sec["restart_same_path"]
    unlink, fresh = sec["restart_same_path_client_StreamLocalBindUnlink_yes"], sec["restart_new_path_r_b"]
    sec["summary"] = (f"r-a.sock after kill: exists={after.get('exists')}, connect={str(after.get('connect'))[:40]}; "
                      f"server session {gone_txt(sec['server_session_pgrep'])}; same path: exit {same.get('exit_code')} "
                      f"'{first_line(same.get('stderr'))}'; new path r-b: -L {ok_txt(fresh.get('l_leg'))}, "
                      f"-R {ok_txt(fresh.get('r_leg'))}; same path + client StreamLocalBindUnlink=yes: "
                      f"exit {unlink.get('exit_code')} '{first_line(unlink.get('stderr'))}'")


def q4_controlmaster(sec: dict, ctx: Ctx, args) -> None:
    """Q4: ControlMaster on Windows. Try to hold a master with ControlMaster=auto + ControlPath, reach it
    with `-O check`, and run a one-shot command with the same options; record the exact messages.
    A different ssh.exe found first on PATH (for example Git's) is tried too, for information."""
    need_ready(ctx)
    binaries = {"system32": ctx.ssh.exe}
    on_path = shutil.which("ssh")
    if on_path and os.path.normcase(os.path.abspath(on_path)) != os.path.normcase(os.path.abspath(str(ctx.ssh.exe))):
        binaries["path_ssh"] = Path(on_path)
    for label, exe in binaries.items():
        cfg = ctx.ssh.cfg if label == "system32" else ["-F", str(ctx.empty_config)]
        ssh = Ssh(exe, ctx.key, ctx.known_hosts, cfg)
        cp = ctx.tmp / f"cm-{label}"
        mux = ["-o", "ControlMaster=auto", "-o", f"ControlPath={cp}"]
        res = sec[label] = {"exe": str(exe), "control_path": str(cp)}
        master = ctx.spawn_ssh(ssh.argv("-N", "-T", *mux), f"q4-master-{label}")
        try:
            rc = master.wait(8)
        except subprocess.TimeoutExpired:
            rc = None
        # lexists, not exists: os.stat may fail on a Windows AF_UNIX socket file (a reparse point).
        res["master"] = {"exit_code": rc, "running_after_8s": rc is None, "control_path_exists": os.path.lexists(cp)}
        res["check"] = brief(run(ssh.argv("-O", "check", "-o", f"ControlPath={cp}"), timeout=20))
        res["oneshot_with_auto"] = brief(run(ssh.argv(*mux, remote_cmd="/bin/sh -c 'printf ok'"), timeout=30))
        kill_and_wait(master)
        res["master"]["stderr"] = read_log(master, 1500)

    m, c = sec["system32"]["master"], sec["system32"]["check"]
    state = "still running after 8 s" if m["running_after_8s"] else f"exit {m['exit_code']}"
    sec["summary"] = (f"master {state}: '{first_line(m.get('stderr'))}'; -O check exit {c.get('rc')}: "
                      f"'{first_line(c.get('stderr'))}'; one-shot with ControlMaster=auto exit "
                      f"{sec['system32']['oneshot_with_auto'].get('rc')}")


def q5_stdio(sec: dict, ctx: Ctx, args) -> None:
    """Q5: the fallback transport, stdio over `ssh -T host <command>`. A remote python echo loop gets
    200 lines from a writer thread while a reader thread collects the echoes; they go in lockstep, so
    each round trip is measured on its own. Then ssh.exe is killed: is the remote process gone within
    5 s?"""
    need_ready(ctx)
    marker = "gate0-q5-" + os.urandom(4).hex()
    remote = f"exec python3 -u -c 'import sys,os; [os.write(1, l) for l in sys.stdin.buffer]' {marker}"
    argv = ctx.ssh.argv("-T", remote_cmd=remote)
    sec.update(argv=argv, marker=marker, ssh_log="logs/ssh-q5.log")
    # The only ssh.exe started with stdin=PIPE: here stdin/stdout are the channel itself.
    proc = ctx.spawn_ssh(argv, "q5", stdin=PIPE, stdout=PIPE)
    echoes = queue.Queue()
    rtts, mismatched, problems = [], [], []

    def reader():
        for raw in iter(proc.stdout.readline, b""):
            echoes.put((time.monotonic(), raw))
        echoes.put((time.monotonic(), None))  # EOF

    def writer():
        try:
            t_start = time.monotonic()
            proc.stdin.write(b"warmup\n")
            proc.stdin.flush()
            t_echo, raw = echoes.get(timeout=45)
            if raw != b"warmup\n":
                problems.append(f"warm-up echo was {raw!r}")
                return
            sec["first_echo_seconds"] = round(t_echo - t_start, 3)  # includes connect and login
            for i in range(200):
                line = f"{i:03d} {marker} {'x' * 40}\n".encode()
                t_send = time.monotonic()
                proc.stdin.write(line)
                proc.stdin.flush()
                t_echo, raw = echoes.get(timeout=15)
                if raw is None:
                    problems.append(f"EOF after {i} lines")
                    return
                rtts.append((t_echo - t_send) * 1000)
                if raw != line:
                    mismatched.append(i)
        except queue.Empty:
            problems.append(f"no echo within the timeout after {len(rtts)} lines")
        except OSError as e:
            problems.append(f"write failed after {len(rtts)} lines: {e}")

    threading.Thread(target=reader, daemon=True).start()
    w = threading.Thread(target=writer, daemon=True)
    w.start()
    w.join(400)
    sec.update(lines_echoed=len(rtts), mismatched_lines=mismatched[:20], problems=problems)
    if rtts:
        s = sorted(rtts)
        sec["rtt_ms"] = {"median": round(statistics.median(s), 2), "p90": round(s[min(len(s) - 1, int(0.9 * len(s)))], 2),
                         "min": round(s[0], 2), "max": round(s[-1], 2)}

    sec["remote_processes_before_kill"] = ctx.wsl.run(f"pgrep -af {marker} || true")["stdout"].strip()
    t_kill = time.monotonic()
    sec["kill"] = kill_and_wait(proc)
    gone = sec["remote_after_kill"] = poll_until(ctx, f"pgrep -c -f {marker} || true", 0, t_kill, 15)
    sec["remote_gone_within_5s"] = bool(gone["gone"] and gone["gone_between_ms"][1] <= 5000)
    sec["server_log_after_kill"] = ctx.sshd_log.since(t_kill, END_RE)
    sec["ssh_stderr"] = read_log(proc, 1500)

    extra = f", {len(mismatched)} mismatched" if mismatched else ""
    sec["summary"] = (f"{len(rtts)}/200 echoed{extra}, median RTT {sec.get('rtt_ms', {}).get('median')} ms, "
                      f"first echo {sec.get('first_echo_seconds')} s; remote python {gone_txt(gone)} "
                      f"(within 5 s: {sec['remote_gone_within_5s']})" + (f"; {problems[0]}" if problems else ""))


def q6_environment(sec: dict, ctx: Ctx, args) -> None:
    """Q6: which environment ssh.exe needs for a one-shot command: the full environment, an empty one,
    and only SystemRoot, PATH, USERPROFILE, TEMP, TMP."""
    need_ready(ctx)
    argv = ctx.ssh.argv(remote_cmd="/bin/sh -c 'printf ok'")
    minimal = {k: os.environ[k] for k in ("SystemRoot", "PATH", "USERPROFILE", "TEMP", "TMP") if k in os.environ}
    parts = []
    for name, env in (("full", dict(os.environ)), ("empty", {}), ("minimal", minimal)):
        r = run(argv, timeout=60, env=env)
        ok = r["rc"] == 0 and r["stdout"].strip() == "ok"
        sec[name] = {"variables": len(env) if name == "full" else sorted(env), "ok": ok, **brief(r)}
        why = "" if ok else " '" + first_line(r["stderr"] or r.get("error", "")) + "'"
        parts.append(f"{name}: exit {r['rc']}{why}")
    sec["summary"] = "; ".join(parts)


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [("ReadOperationCount", ctypes.c_uint64), ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64), ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64), ("OtherTransferCount", ctypes.c_uint64)]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):  # 144 bytes on x64
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9  # JobObjectExtendedLimitInformation
PROCESS_SET_QUOTA, PROCESS_TERMINATE, PROCESS_QUERY_LIMITED_INFORMATION = 0x0100, 0x0001, 0x1000


def kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, flag = ctypes.c_void_p, ctypes.c_int
    for name, argtypes, restype in (
            ("CreateJobObjectW", [handle, ctypes.c_wchar_p], handle),
            ("SetInformationJobObject", [handle, ctypes.c_int, handle, ctypes.c_uint32], flag),
            ("OpenProcess", [ctypes.c_uint32, flag, ctypes.c_uint32], handle),
            ("IsProcessInJob", [handle, handle, ctypes.POINTER(flag)], flag),
            ("AssignProcessToJobObject", [handle, handle], flag),
            ("CloseHandle", [handle], flag)):
        fn = getattr(k32, name)
        fn.argtypes, fn.restype = argtypes, restype
    return k32


def q7_job_object(sec: dict, ctx: Ctx, args) -> None:
    """Q7: custody by a Windows Job object. A running forwarding ssh.exe is put into a job with
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE and the only job handle is closed: does ssh.exe exit, and does
    the server session end?"""
    need_ready(ctx)
    k32 = kernel32()

    def last_error() -> str:
        return f"winerror {ctypes.get_last_error()}"

    r_c, p1 = DOOR_DIR + "/r-c.sock", free_port()
    base = settle_sessions(ctx)
    t0 = time.monotonic()
    proc = ctx.spawn_ssh(fwd_argv(ctx, p1, r_c), "q7")
    sec["legs_before"] = wait_legs(ctx, proc, p1, r_c, t0)

    job = k32.CreateJobObjectW(None, None)
    sec["create_job"] = True if job else last_error()
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    sec["set_kill_on_job_close"] = bool(k32.SetInformationJobObject(
        job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(info), ctypes.sizeof(info))) or last_error()
    hproc = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION, 0, proc.pid)
    in_job = ctypes.c_int(0)
    if hproc and k32.IsProcessInJob(hproc, None, ctypes.byref(in_job)):
        sec["ssh_already_in_a_job"] = bool(in_job.value)  # e.g. the runner's job; nested jobs are allowed
    sec["assign"] = bool(hproc and k32.AssignProcessToJobObject(job, hproc)) or last_error()
    if hproc:
        k32.CloseHandle(hproc)
    t_close = time.monotonic()
    sec["close_job_handle"] = bool(k32.CloseHandle(job)) if job else "no job"
    try:
        sec["ssh_exit"] = {"exited": True, "exit_code": proc.wait(15), "ms_after_close": ms(time.monotonic() - t_close)}
    except subprocess.TimeoutExpired:
        sec["ssh_exit"] = {"exited": False}
    sec["server_session_pgrep"] = poll_until(ctx, PEER_SSHD, base if isinstance(base, int) else 0, t_close, 30)
    sec["server_session_log"] = ctx.sshd_log.since(t_close, END_RE)
    sec["r_c_after"] = socket_state(ctx, r_c)

    ex = sec["ssh_exit"]
    exited = f"exited {ex['ms_after_close']} ms after CloseHandle (exit {ex['exit_code']})" if ex["exited"] else "did NOT exit"
    sec["summary"] = (f"legs before: -L {ok_txt(sec['legs_before']['l_leg'])}, -R {ok_txt(sec['legs_before']['r_leg'])}; "
                      f"assign {sec['assign']}; ssh.exe {exited}; server session {gone_txt(sec['server_session_pgrep'])}; "
                      f"r-c.sock exists={sec['r_c_after'].get('exists')}")


# ----------------------------------------------------------------------------- driver

def run_check(report: Report, ctx: Ctx, name: str, fn, args) -> None:
    """Runs one check. Whatever happens, its section is saved and its ssh.exe processes are stopped."""
    sec = report.section(name)
    log(f"=== {name}")
    t0 = time.monotonic()
    try:
        fn(sec, ctx, args)
        sec.setdefault("status", "done")
    except Skip as e:
        sec.update(status="skipped", reason=str(e))
    except Exception as e:  # a failing check must not stop the next one
        sec.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    finally:
        sec["seconds"] = round(time.monotonic() - t0, 2)
        ctx.kill_ssh(keep=ctx.handover[0] if ctx.handover else None)
        report.save()
        note = sec.get("summary") or sec.get("reason") or sec.get("error") or ""
        log(f"    {name}: {sec.get('status')}: {clip(str(note), 400)}")


def teardown(ctx: Ctx) -> None:
    """Stops what this run started; the runner VM is discarded afterwards anyway."""
    ctx.kill_ssh()
    try:  # extension state: user SSH files, extra door/sshd, agent keys, temporary account
        probe_ext.teardown(ctx)
    except Exception as e:
        log(f"probe_ext teardown: {type(e).__name__}: {e}")
    if ctx.handover:
        kill_and_wait(ctx.handover[0])
        ctx.handover = None
    for p in (ctx.door_proc, ctx.sshd_proc):
        if p is not None and p.poll() is None:
            p.kill()
    if ctx.wsl is not None and (ctx.door_proc or ctx.sshd_proc):
        ctx.wsl.run("pkill -x sshd; pkill -f linux_door.py; true", timeout=30)


CHECKS = (("q1_inventory", q1_inventory), ("setup", setup), ("q2_mixed_forwarding", q2_mixed_forwarding),
          ("q3_drop_reconnect", q3_drop_reconnect), ("q4_controlmaster", q4_controlmaster),
          ("q5_stdio", q5_stdio), ("q6_environment", q6_environment), ("q7_job_object", q7_job_object),
          *probe_ext.CHECKS)


def main() -> int:
    global LOG_FILE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runner", default=os.environ.get("ImageOS", "unknown"))
    ap.add_argument("--out", default="gate0-out")
    ap.add_argument("--distro", default="Ubuntu-24.04")
    ap.add_argument("--wsl-version", default="1")
    ap.add_argument("--wsl-setup-outcome", default="unknown")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    LOG_FILE = out / "logs" / "probe.log"
    report = Report(out, args.runner)
    report.data["inputs"] = {"distribution": args.distro, "wsl_version_requested": args.wsl_version,
                             "setup_wsl_outcome": args.wsl_setup_outcome}
    report.data["environment"] = {k: os.environ.get(k) for k in (
        "ImageOS", "ImageVersion", "RUNNER_OS", "RUNNER_ARCH", "GITHUB_RUN_ID", "GITHUB_SHA", "USERNAME")}
    report.save()
    ctx = Ctx(out)
    probe_ext.init(sys.modules[__name__])  # the extension reuses this module's helpers and state
    try:
        for name, fn in CHECKS:
            run_check(report, ctx, name, fn, args)
    finally:
        teardown(ctx)
        report.data["finished_utc"] = now_utc()
        report.save()
    # Exit 1 only if the Linux peer never became usable: then Q2..Q7 hold no facts.
    return 0 if ctx.ready else 1


if __name__ == "__main__":
    sys.exit(main())
