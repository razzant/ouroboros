#!/usr/bin/env python3
"""Gate 1 orchestrator library: probe records, child processes, WSL and SSH clients, the sshd service,
actors under other identities and secret scrubbing. Used by probe_gate1.py and the probes_*.py modules,
all running as the runner account A (elevated).

Verdicts: PASS (expectation met), FAIL (expectation violated: a fact the plan must handle), INFO (a fact
without a pass/fail expectation), NOT_PROVEN (the observation is missing or the instrument's positive
control did not see what it had to see). A record's verdict is FAIL if any check failed, else NOT_PROVEN if
any check lacks its observation, else PASS if any check passed, else INFO.
"""
from __future__ import annotations

import base64
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import socket
import struct
import subprocess
import time
import traceback
import winreg
from pathlib import Path

import g1win

GATE1 = Path(r"C:\gate1")
CODE_DIR = GATE1 / "code"
BUNDLE_BIN = GATE1 / "bundle" / "bin"
WORK = GATE1 / "work"
SSH_DIR = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH"
SSH_EXE, SSHD_EXE, KEYGEN_EXE = SSH_DIR / "ssh.exe", SSH_DIR / "sshd.exe", SSH_DIR / "ssh-keygen.exe"
PD_SSH = Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "ssh"
SSHD_CONFIG, SSHD_LOG = PD_SSH / "sshd_config", PD_SSH / "logs" / "sshd.log"
ADMIN_KEYS = PD_SSH / "administrators_authorized_keys"
OPENSSH_REG = r"SOFTWARE\OpenSSH"
NO_WINDOW = 0x08000000
DEVNULL, PIPE = subprocess.DEVNULL, subprocess.PIPE
WSL_ENV = dict(os.environ, WSL_UTF8="1")
SECRETS: list = []
PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)
ALLOCATED_RE = re.compile(r"Allocated port (\d+) for remote forward")
LOG_FILE: Path | None = None


# ----------------------------------------------------------------------------- basics

def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def scrub_text(text: str) -> str:
    for s in SECRETS:
        if s:
            text = text.replace(s, "<scrubbed>")
    return PRIVATE_KEY_RE.sub("<private key material scrubbed>", text)


def scrub(obj):
    return json.loads(scrub_text(json.dumps(obj, default=str, ensure_ascii=False)))


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {scrub_text(str(msg))}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def dec(data) -> str:
    """Child output as text; wsl.exe may answer in UTF-16LE."""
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


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(argv, *, timeout: float = 60.0, input: bytes | None = None, env=None, cwd=None, raw: bool = False) -> dict:
    """A child to completion: hidden window, output captured; never raises."""
    t0 = time.monotonic()
    res = {"rc": None, "stdout": b"" if raw else "", "stderr": "", "timed_out": False}
    try:
        p = subprocess.run([str(a) for a in argv], input=input, stdin=None if input is not None else DEVNULL,
                           capture_output=True, timeout=timeout, env=env, cwd=cwd, creationflags=NO_WINDOW)
        res.update(rc=p.returncode, stdout=p.stdout if raw else dec(p.stdout), stderr=dec(p.stderr))
    except subprocess.TimeoutExpired as e:
        res.update(timed_out=True, stdout=(e.stdout or b"") if raw else dec(e.stdout), stderr=dec(e.stderr))
    except (OSError, ValueError) as e:
        res["error"] = f"{type(e).__name__}: {e}"
    res["seconds"] = round(time.monotonic() - t0, 3)
    return res


def brief(res: dict, limit: int = 1500) -> dict:
    out = {k: res[k] for k in ("rc", "timed_out", "seconds", "error") if k in res}
    for key in ("stdout", "stderr"):
        value = res.get(key, "")
        out[key] = clip((dec(value) if isinstance(value, bytes) else value).strip(), limit)
    return out


def ps(script: str, timeout: float = 60.0, exe: str = "powershell.exe") -> dict:
    return run([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
               timeout=timeout)


def ps_json(script: str, timeout: float = 60.0):
    """A PowerShell expression converted to JSON; the parsed value or {"error": ...}."""
    r = ps(f"$ProgressPreference='SilentlyContinue'; ({script}) | ConvertTo-Json -Depth 4 -Compress", timeout)
    try:
        return json.loads(r["stdout"]) if r["stdout"].strip() else None
    except ValueError:
        return {"error": brief(r, 800)}


def write_json(path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def wait_json(path, timeout: float, poll: float = 0.1):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        data = read_json(path)
        if data is not None:
            return data
        time.sleep(poll)
    return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def connect(port: int, host: str = "127.0.0.1", timeout: float = 5.0) -> socket.socket:
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    s = socket.socket(fam, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect((host, int(port)))
    return s


def abort_close(s: socket.socket) -> None:
    """Close with RST (SO_LINGER 0): no TIME_WAIT row piles up in the table during long trial series."""
    try:  # Winsock: struct linger { u_short l_onoff; u_short l_linger; }
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("<HH", 1, 0))
    except OSError:
        pass
    try:
        s.close()
    except OSError:
        pass


def http_exchange(port: int, payload: bytes, host: str = "127.0.0.1", timeout: float = 10.0) -> dict:
    t0 = time.monotonic()
    try:
        s = connect(port, host, timeout)
    except OSError as e:
        return {"connected": False, "error": f"{type(e).__name__}: {e}"}
    out = {"connected": True}
    try:
        s.sendall(payload)
        reply = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            reply += chunk
        out.update(reply_len=len(reply), reply_head=reply[:200].decode("latin-1"))
        out["body"] = reply.partition(b"\r\n\r\n")[2][:200].decode("latin-1")
    except OSError as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        s.close()
    out["ms"] = round((time.monotonic() - t0) * 1000, 1)
    return out


# ----------------------------------------------------------------------------- records

class Record:
    """One probe's JSON record, rewritten after every change (a crash or timeout keeps what was learned)."""

    def __init__(self, probe: str, title: str, expectation: str, out_dir: Path):
        self.path = Path(out_dir) / f"{probe}.json"
        self.t0 = time.monotonic()
        self.checks: dict = {}
        self.data = {"probe": probe, "title": title, "expectation": expectation, "verdict": "NOT_PROVEN",
                     "completed": False, "error": None, "started_utc": now(), "seconds": None, "checks": [],
                     "observations": {}, "table_reads": {"combined": g1win.TABLE_READ,
                                                         "product": g1win.PRODUCT_READ}}
        self.save()

    def declare(self, cid: str, expect: str) -> None:
        """A check whose observation must come; until it does the check is NOT_PROVEN."""
        self.checks.setdefault(cid, {"id": cid, "expect": expect, "verdict": "NOT_PROVEN",
                                     "observed": "no observation was made"})
        self.save()

    def check(self, cid: str, verdict, observed, expect: str | None = None) -> str:
        """verdict: PASS/FAIL/INFO/NOT_PROVEN, or True (PASS), False (FAIL), None (NOT_PROVEN)."""
        if verdict is True:
            verdict = "PASS"
        elif verdict is False:
            verdict = "FAIL"
        elif verdict is None:
            verdict = "NOT_PROVEN"
        item = self.checks.setdefault(cid, {"id": cid, "expect": expect or ""})
        if expect:
            item["expect"] = expect
        item.update(verdict=verdict, observed=observed)
        self.save()
        return verdict

    def info(self, cid: str, observed, expect: str = "fact, no expectation") -> str:
        return self.check(cid, "INFO", observed, expect)

    def obs(self, key: str, value) -> None:
        self.data["observations"][key] = value
        self.save()

    def note(self, key: str, value) -> None:
        self.data["observations"].setdefault("notes", {})[key] = value
        self.save()

    @contextlib.contextmanager
    def step(self, name: str):
        """A sub-step: an exception is recorded under errors and the probe continues with the next step."""
        try:
            yield
        except Exception as e:  # noqa: BLE001 - one failing step must not hide the others
            errs = self.data["observations"].setdefault("errors", {})
            errs[name] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
            log(f"step {name}: {type(e).__name__}: {e}")
            self.save()

    def finish(self, error: str | None = None) -> dict:
        verdicts = [c["verdict"] for c in self.checks.values()]
        self.data["verdict"] = ("FAIL" if "FAIL" in verdicts else "NOT_PROVEN" if "NOT_PROVEN" in verdicts
                                else "PASS" if "PASS" in verdicts else "INFO" if verdicts else "NOT_PROVEN")
        if error:
            self.data["error"] = error
            self.data["completed"] = False
        else:
            self.data["completed"] = True
        self.data["seconds"] = round(time.monotonic() - self.t0, 1)
        self.save()
        return self.data

    def save(self) -> None:
        self.data["checks"] = list(self.checks.values())
        text = scrub_text(json.dumps(self.data, indent=1, default=str, ensure_ascii=False))
        tmp = self.path.with_suffix(".tmp")
        for _ in range(10):
            try:
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, self.path)
                return
            except OSError:
                time.sleep(0.2)


# ----------------------------------------------------------------------------- WSL (the Linux opener)

class Wsl:
    """bash scripts inside the WSL1 distribution, sent on stdin (no Windows command-line quoting)."""
    PREFIX = "cd /; export PATH=/usr/sbin:/usr/bin:/sbin:/bin LC_ALL=C.UTF-8\n"
    SSH_OPTS = ("-F /dev/null -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=/tmp/gate1/known_hosts "
                "-o IdentitiesOnly=yes -i /home/opener/.ssh/id_gate1 -o ConnectTimeout=10 -o ServerAliveInterval=0")

    def __init__(self, distro: str | None):
        self.args = ["-d", distro] if distro else []

    def argv(self, user: str) -> list:
        return ["wsl.exe", *self.args, "-u", user, "-e", "bash", "-s"]

    def run(self, script: str, user: str = "root", timeout: float = 60.0) -> dict:
        return run(self.argv(user), input=(self.PREFIX + script).encode(), timeout=timeout, env=WSL_ENV)

    def popen(self, script: str, user: str, log_path: Path) -> subprocess.Popen:
        f = open(log_path, "ab")
        p = subprocess.Popen(self.argv(user), stdin=PIPE, stdout=f, stderr=subprocess.STDOUT, env=WSL_ENV,
                             creationflags=NO_WINDOW)
        p.stdin.write((self.PREFIX + script).encode())
        p.stdin.close()
        p.gate1_log = log_path
        return p

    def ssh(self, user: str, command: str | None, stdin: bytes = b"", opts: str = "", timeout: float = 60.0,
            port: int = 22) -> dict:
        """One ssh from the opener: the command string travels base64-encoded, so the remote side receives
        exactly `command`; stdout comes back as raw bytes."""
        cmd_part = '"$GATE1_CMD"' if command is not None else ""
        script = (f"GATE1_CMD=$(printf '%s' '{base64.b64encode((command or '').encode()).decode()}' | base64 -d)\n"
                  f"printf '%s' '{base64.b64encode(stdin).decode()}' | base64 -d > /tmp/gate1/stdin.$$\n"
                  f"ssh {self.SSH_OPTS} -p {port} {opts} {user}@127.0.0.1 {cmd_part} < /tmp/gate1/stdin.$$ "
                  f"> /tmp/gate1/out.$$ 2> /tmp/gate1/err.$$\nrc=$?\n"
                  "printf 'GATE1_RC=%s\\nGATE1_OUT_B64=%s\\nGATE1_ERR_B64=%s\\n' \"$rc\" "
                  "\"$(base64 -w0 < /tmp/gate1/out.$$)\" \"$(base64 -w0 < /tmp/gate1/err.$$)\"\n"
                  "rm -f /tmp/gate1/stdin.$$ /tmp/gate1/out.$$ /tmp/gate1/err.$$\n")
        r = self.run(script, user="opener", timeout=timeout)
        kv = parse_kv(r["stdout"])
        out = {"rc": int(kv["GATE1_RC"]) if kv.get("GATE1_RC", "").lstrip("-").isdigit() else None,
               "stdout_bytes": base64.b64decode(kv.get("GATE1_OUT_B64", "") or b""),
               "stderr": dec(base64.b64decode(kv.get("GATE1_ERR_B64", "") or b"")), "seconds": r["seconds"],
               "timed_out": r["timed_out"]}
        if r.get("error") or (out["rc"] is None and not r["timed_out"]):
            out["wsl"] = brief(r, 800)
        return out

    def kill_tag(self, tag: str) -> dict:
        return brief(self.run(f"pkill -KILL -f -- '{tag}'; echo rc=$?", timeout=30), 200)

    def pids_tag(self, tag: str) -> list:
        r = self.run(f"pgrep -f -- '{tag}' || true", timeout=30)
        return [int(x) for x in r["stdout"].split() if x.isdigit()]


def parse_kv(text: str) -> dict:
    out = {}
    for line in (text or "").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


class WslTunnel:
    """A long-running `ssh -N` from the opener with forwards; its own -v log in /tmp/gate1/<tag>.log (the tag
    is in argv, so pkill -f finds exactly this client)."""

    def __init__(self, wsl: Wsl, tag: str, user: str, forwards: str, logs: Path, verbose: bool = True,
                 extra: str = ""):
        self.wsl, self.tag, self.user = wsl, tag, user
        self.remote_log = f"/tmp/gate1/{tag}.log"
        v = "-v" if verbose else ""
        script = (f"rm -f {self.remote_log}; exec ssh {Wsl.SSH_OPTS} {v} -E {self.remote_log} -N -T "
                  f"-o ExitOnForwardFailure=yes {extra} {forwards} {user}@127.0.0.1")
        self.proc = wsl.popen(script, "opener", logs / f"wsl-{tag}.out")
        self.t_start = time.monotonic()

    def log_text(self) -> str:
        return self.wsl.run(f"cat {self.remote_log} 2>/dev/null", user="opener", timeout=30)["stdout"]

    def allocated_port(self, timeout: float = 20.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            m = ALLOCATED_RE.search(self.log_text())
            if m:
                return int(m.group(1))
            if self.proc.poll() is not None:
                return None
            time.sleep(0.3)
        return None

    def linux_pids(self) -> list:
        return self.wsl.pids_tag(self.remote_log)

    def kill(self) -> dict:
        res = self.wsl.kill_tag(self.remote_log)
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return res


# ----------------------------------------------------------------------------- the sshd service

class Sshd:
    def status(self) -> dict:
        r = ps_json("Get-Service sshd | Select-Object Status,StartType,Name")
        return r if isinstance(r, dict) else {"raw": r}

    def listening(self) -> list:
        snap = g1win.tcp_snapshot()
        return [r for r in g1win.listeners(snap, 22)]

    def wait_listening(self, timeout: float = 60.0) -> float | None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.listening():
                return round(time.monotonic() - t0, 3)
            time.sleep(0.2)
        return None

    def restart(self, timeout: float = 90.0) -> dict:
        t0 = time.monotonic()
        r = ps("Restart-Service sshd -Force -ErrorAction Stop", timeout=timeout)
        out = {"restart": brief(r, 600), "listening_after_s": self.wait_listening(30)}
        out["seconds"] = round(time.monotonic() - t0, 3)
        return out

    def stop(self) -> dict:
        return brief(ps("Stop-Service sshd -Force -ErrorAction Stop", timeout=90), 600)

    def start(self) -> dict:
        r = brief(ps("Start-Service sshd -ErrorAction Stop", timeout=90), 600)
        r["listening_after_s"] = self.wait_listening(30)
        return r

    def config(self) -> str:
        return SSHD_CONFIG.read_text(encoding="utf-8", errors="replace")

    def write_config(self, text: str) -> None:
        SSHD_CONFIG.write_text(text, encoding="utf-8", newline="")

    def with_global_lines(self, lines: list, base: str | None = None) -> str:
        """sshd_config with lines inserted before the first Match block (global scope)."""
        text = base if base is not None else self.config()
        nl = "\r\n" if "\r\n" in text else "\n"
        parts = text.split(nl)
        idx = next((i for i, line in enumerate(parts) if line.strip().lower().startswith("match ")), len(parts))
        return nl.join(parts[:idx] + [f"# gate1 {now()}"] + lines + parts[idx:])

    def effective(self, user: str | None = None) -> dict:
        args = [str(SSHD_EXE), "-T"]
        if user:
            args += ["-C", f"user={user},host=localhost,addr=127.0.0.1"]
        r = run(args, timeout=30)
        conf = {}
        for line in r["stdout"].splitlines():
            key, _, value = line.partition(" ")
            if key:
                conf.setdefault(key.lower(), []).append(value)
        return {"rc": r["rc"], "stderr": clip(r["stderr"], 600), "config": {k: v if len(v) > 1 else v[0]
                                                                              for k, v in conf.items()}}

    def log_mark(self) -> int:
        try:
            return SSHD_LOG.stat().st_size
        except OSError:
            return 0

    def log_since(self, mark: int, pattern: str | None = None, limit: int = 200) -> list:
        try:
            with open(SSHD_LOG, "rb") as f:
                f.seek(mark)
                text = f.read().decode("utf-8", "replace")
        except OSError as e:
            return [f"<sshd log unreadable: {e}>"]
        lines = [scrub_text(x.rstrip()) for x in text.splitlines() if x.strip()]
        if pattern:
            lines = [x for x in lines if re.search(pattern, x, re.I)]
        return lines[-limit:]

    @staticmethod
    def get_default_shell():
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, OPENSSH_REG) as key:
                return winreg.QueryValueEx(key, "DefaultShell")[0]
        except OSError:
            return None

    @staticmethod
    def set_default_shell(path: str | None) -> None:
        with winreg.CreateKeyEx(winreg.HKEY_LOCAL_MACHINE, OPENSSH_REG, 0, winreg.KEY_ALL_ACCESS) as key:
            if path is None:
                try:
                    winreg.DeleteValue(key, "DefaultShell")
                except FileNotFoundError:
                    pass
            else:
                winreg.SetValueEx(key, "DefaultShell", 0, winreg.REG_SZ, path)


def sshd_processes() -> list:
    """Every sshd*.exe process: PID, parent, image, creation, user (WTS) (the session layout of P1/P2)."""
    nt = {p["pid"]: p for p in g1win.nt_processes()}
    try:
        users = {p["pid"]: p for p in g1win.wts_processes()}
    except OSError:
        users = {}
    out = []
    for pid, p in nt.items():
        if p["image"].lower().startswith("sshd"):
            item = dict(p, user=(users.get(pid) or {}).get("user"), user_sid=(users.get(pid) or {}).get("user_sid"))
            item["cmdline"] = clip(g1win.process_cmdline(pid), 300)
            out.append(item)
    return sorted(out, key=lambda x: x["creation_filetime"])


# ----------------------------------------------------------------------------- Windows ssh.exe as A

def win_ssh_argv(user: str, key: str, known_hosts: str, *, command: str | None = None, extra=(), port: int = 22,
                 verbose: bool = False) -> list:
    argv = [str(SSH_EXE), "-F", "none", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={known_hosts}", "-o", "IdentitiesOnly=yes", "-o", "ConnectTimeout=10",
            "-i", key, "-p", str(port), *extra]
    if verbose:
        argv.append("-v")
    if command is not None:
        argv.append("-T")
    argv.append(f"{user}@127.0.0.1")
    if command is not None:
        argv.append(command)
    return argv


def win_ssh(state: dict, command: str, stdin: bytes = b"", *, user: str | None = None, key: str | None = None,
            extra=(), timeout: float = 60.0, verbose: bool = False, port: int = 22) -> dict:
    argv = win_ssh_argv(user or state["A"]["name"], key or state["A"]["key"], state["A"]["known_hosts"],
                        command=command, extra=extra, verbose=verbose, port=port)
    r = run(argv, input=stdin, timeout=timeout, raw=True)
    return {"rc": r["rc"], "stdout_bytes": r["stdout"] or b"", "stderr": r["stderr"], "seconds": r["seconds"],
            "timed_out": r["timed_out"], **({"error": r["error"]} if r.get("error") else {})}


class WinTunnel:
    """A long-running ssh.exe -N as A (the probe's own account), stderr to a file."""

    def __init__(self, state: dict, tag: str, forwards: list, logs: Path, verbose: bool = True, user=None, key=None,
                 extra=()):
        self.err_path = logs / f"winssh-{tag}.err"
        argv = win_ssh_argv(user or state["A"]["name"], key or state["A"]["key"], state["A"]["known_hosts"],
                            extra=["-N", "-o", "ExitOnForwardFailure=yes", *extra, *forwards], verbose=verbose)
        self.err = open(self.err_path, "wb")
        self.proc = subprocess.Popen(argv, stdin=DEVNULL, stdout=DEVNULL, stderr=self.err, creationflags=NO_WINDOW)
        self.pid = self.proc.pid
        self.birth = g1win.birth(self.pid)
        self.t_start = time.monotonic()

    def text(self) -> str:
        try:
            return self.err_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def allocated_port(self, timeout: float = 20.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            m = ALLOCATED_RE.search(self.text())
            if m:
                return int(m.group(1))
            if self.proc.poll() is not None:
                return None
            time.sleep(0.2)
        return None

    def kill(self) -> dict:
        t0 = time.monotonic()
        self.proc.kill()
        try:
            code = self.proc.wait(15)
        except subprocess.TimeoutExpired:
            code = None
        self.err.close()
        return {"exit_code": code, "ms_to_exit": round((time.monotonic() - t0) * 1000, 1)}


# ----------------------------------------------------------------------------- actors (other identities)

class ActorRun:
    def __init__(self, launched, paths: dict, acct: str, task: str, job):
        self.launched, self.paths, self.acct, self.task = launched, paths, acct, task
        if job is not None and launched.h:
            self.job_assign = g1win.assign_to_job(job, launched.h)

    @property
    def pid(self) -> int:
        return self.launched.pid

    def ready(self, timeout: float = 30.0):
        return wait_json(self.paths["ready"], timeout)

    def stop(self, timeout: float = 20.0) -> dict:
        Path(self.paths["stop"]).write_text("stop", encoding="utf-8")
        code = self.launched.wait(timeout)
        if code is None:
            self.launched.kill()
            code = self.launched.wait(5)
        return self.result(code)

    def wait(self, timeout: float) -> dict:
        code = self.launched.wait(timeout)
        if code is None:
            self.launched.kill()
            self.launched.wait(5)
            res = self.result(None)
            res["timed_out"] = True
            return res
        return self.result(code)

    def result(self, code) -> dict:
        res = read_json(self.paths["result"], {}) or {"error": "no result file"}
        res["exit_code"] = code
        res["launch"] = self.launched.method
        facts = getattr(self, "launch_facts", None)
        if facts:
            res["launch_facts"] = facts
        if isinstance(code, int) and code >= 0xC0000000:
            res["exit_status"] = f"0x{code:08X}"
        self.launched.close()
        return scrub(res)


class PreconditionError(OSError):
    """A probe precondition of the setup is missing (an account that was not created, a launch that failed)."""


class Actors:
    """Runs actor.py tasks as B or C (CreateProcessWithLogonW), as A at medium integrity (filtered token) or as
    A elevated (a plain child). Passwords live only in this object; ARGS files never contain them."""

    def __init__(self, state: dict, passwords: dict, job=None):
        self.state, self.passwords, self.job, self.n = state, passwords, job, 0
        self.python = state["python"]

    def _paths(self, acct: str, task: str) -> dict:
        self.n += 1
        base = WORK / acct / f"{task}-{os.getpid()}-{self.n}"
        return {k: str(base) + suffix for k, suffix in (("args", ".args.json"), ("result", ".result.json"),
                                                         ("ready", ".ready.json"), ("stop", ".stop"))}

    def start(self, acct: str, task: str, args: dict, deadline_s: float = 120.0) -> ActorRun:
        paths = self._paths(acct, task)
        for k in ("result", "ready", "stop"):
            with contextlib.suppress(OSError):
                os.remove(paths[k])
        args = dict(args, ready_file=paths["ready"], stop_file=paths["stop"], deadline_s=deadline_s)
        write_json(paths["args"], args)
        cmdline = f'"{self.python}" -I "{CODE_DIR / "actor.py"}" {task} "{paths["args"]}" "{paths["result"]}"'
        cwd = str(WORK / acct)
        if acct in ("B", "C"):
            if not (self.state.get(acct) or {}).get("sid"):
                raise PreconditionError(f"account {acct} was not created (see setup.account_{acct})")
            try:
                launched = g1win.launch_with_logon(self.state[acct]["name"], self.passwords[acct], cmdline, cwd)
            except OSError as e:
                raise PreconditionError(f"launch as {acct} failed: {e}") from e
        elif acct == "Am":
            try:
                launched, facts = g1win.launch_medium(cmdline, cwd)
            except OSError as e:
                raise PreconditionError(f"launch as A at medium integrity failed: {e}") from e
            run = ActorRun(launched, paths, acct, task, self.job)
            run.launch_facts = {k: v for k, v in facts.items() if k != "token"} | {
                "token_integrity": (facts.get("token") or {}).get("integrity")}
            return run
        else:
            p = subprocess.Popen(cmdline, cwd=cwd, creationflags=NO_WINDOW, stdin=DEVNULL, stdout=DEVNULL,
                                 stderr=DEVNULL)
            launched = _PopenLaunched(p)
        return ActorRun(launched, paths, acct, task, self.job)

    def run(self, acct: str, task: str, args: dict, timeout: float = 120.0) -> dict:
        try:
            return self.start(acct, task, args, deadline_s=timeout).wait(timeout + 10)
        except OSError as e:
            return {"error": f"launch failed: {e}", "acct": acct, "task": task}


class _PopenLaunched:
    method = "subprocess (elevated A)"

    def __init__(self, p: subprocess.Popen):
        self.p, self.pid = p, p.pid
        self.h = int(p._handle) if hasattr(p, "_handle") else None

    def wait(self, timeout_s: float):
        try:
            return self.p.wait(timeout_s)
        except subprocess.TimeoutExpired:
            return None

    def kill(self):
        self.p.kill()

    def close(self):
        pass


# ----------------------------------------------------------------------------- table helpers

def server_row_pid(snap: dict, port: int, client_port: int):
    row = g1win.find_row(snap, "ESTABLISHED", lport=port, rport=client_port, raddr="127.0.0.1")
    return row["pid"] if row else None


def first_read_visibility(port: int, expected_pid: int, trials: int, *, host: str = "127.0.0.1",
                          product: bool = True, cap_s: float = 0.25, payload: bytes = b"") -> dict:
    """N connects to host:port; after each connect() returns, ONE read decides "first-read visible" (the
    server-side ESTABLISHED row exists and is owned by expected_pid); a miss is re-read until visible or cap_s.
    product=True reads the product's way (two IPv4 reads), else the combined read."""
    misses, wrong_owner, never, times, errors = 0, 0, 0, [], 0
    examples = []
    for i in range(trials):
        try:
            s = connect(port, host, 5.0)
        except OSError as e:
            errors += 1
            if len(examples) < 5:
                examples.append({"i": i, "connect_error": str(e)[:120]})
            continue
        try:
            cport = s.getsockname()[1]
            t0 = time.monotonic()
            seen, first = None, True
            while True:
                if product:
                    owner = g1win.product_established_owner(g1win.product_rows(), ("127.0.0.1", port),
                                                            ("127.0.0.1", cport))
                else:
                    owner = server_row_pid(g1win.tcp_snapshot(), port, cport)
                if owner == expected_pid:
                    seen = time.monotonic() - t0
                    break
                if first:
                    misses += 1
                    if owner is not None:
                        wrong_owner += 1
                    if len(examples) < 5:
                        examples.append({"i": i, "first_owner": owner})
                first = False
                if time.monotonic() - t0 > cap_s:
                    never += 1
                    break
                time.sleep(0.002)
            if seen is not None:
                times.append(seen)
            if payload:
                with contextlib.suppress(OSError):
                    s.sendall(payload)
        finally:
            abort_close(s)
    times.sort()

    def pct(p):
        return round(times[min(len(times) - 1, int(p * len(times)))] * 1000, 2) if times else None

    return {"trials": trials, "first_read_misses": misses, "misses_with_other_owner": wrong_owner,
            "never_visible_within_cap": never, "connect_errors": errors, "visible": len(times),
            "ms_p50": pct(0.5), "ms_p99": pct(0.99), "ms_max": round(times[-1] * 1000, 2) if times else None,
            "read": g1win.PRODUCT_READ if product else g1win.TABLE_READ, "examples": examples}


def tree_diff(before: list, after: list) -> dict:
    b = {x["path"]: x for x in before}
    a = {x["path"]: x for x in after}
    return {"created": [a[p] for p in a if p not in b],
            "deleted": [p for p in b if p not in a],
            "modified": [a[p] for p in a if p in b and (a[p].get("mtime_ns"), a[p].get("size"))
                         != (b[p].get("mtime_ns"), b[p].get("size"))]}


def kill_user_processes(user: str) -> dict:
    return brief(run(["taskkill.exe", "/F", "/T", "/FI", f"USERNAME eq {user}"], timeout=60), 400)


def cli_json(stdout: bytes):
    """The cli_probe JSON line out of a session's stdout (shells may add banners or CRLF)."""
    text = stdout.decode("utf-8", "replace")
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and '"cli":"gate1-cli-probe"' in line.replace(" ", ""):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def rand_tag(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(3)}"
