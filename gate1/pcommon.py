#!/usr/bin/env python3
"""Gate 1: pieces shared by the probe bodies (probes_sessions, probes_ports, probes_streams).

WinDoor     a loopback listener of the probe process: the Windows-side door D (or a -R target)
wsl_door    an HTTP door on a Unix socket inside WSL, the opener's door behind -R
Session     one SSH session with -L/-R forwards, opened from the WSL opener or from Windows ssh.exe
readers     what the elevated probe, A at medium integrity, B and C see in the TCP tables
cli calls   the stand-in `ouroboros` CLI through SSH and the summary of its JSON line

Every helper returns raw observations; deciding PASS/FAIL stays in the probe bodies.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import threading
import time

import g1lib as L
import g1win

WSL_TOOL = "/opt/gate1/wsl_tool.py"
WSL_VENV_PY = "/opt/gate1/venv/bin/python"
SO_EXCLUSIVEADDRUSE = getattr(socket, "SO_EXCLUSIVEADDRUSE", ~socket.SO_REUSEADDR)
BEARER_PREFIX = "GATE1-BEARER-"  # synthetic test secret; never a real credential
PAD_SHA = hashlib.sha256((("gate1-cli-pad-0123456789abcdef-" * 100)[:2600]).encode("ascii")).hexdigest()
STDIN_OBJ = {"letter": "Привет, Мультибрейн: проверка ✓", "n": 1, "nested": {"emoji": "🧪", "ascii": "plain"},
             "list": [1, 2, 3], "quote": "a \"b\" & c | d > e"}
STDIN_BYTES = json.dumps(STDIN_OBJ, ensure_ascii=False).encode("utf-8")
STDIN_PARSED_SHA = hashlib.sha256(json.dumps(STDIN_OBJ, sort_keys=True, ensure_ascii=True,
                                             separators=(",", ":")).encode("ascii")).hexdigest()


def bearer() -> str:
    return BEARER_PREFIX + secrets.token_hex(8)


def bearer_request(token: str | None = None) -> bytes:
    token = token or bearer()
    return (b"GET /api/letters/probe HTTP/1.1\r\nHost: gate1\r\nAuthorization: Bearer %s\r\n"
            b"Connection: close\r\n\r\n" % token.encode("ascii"))


# ----------------------------------------------------------------------------- doors

class WinDoor:
    """A loopback listener of this probe process (the Windows door D, or a -R target). Each accepted
    connection is recorded (peer port, time, bytes, whether a synthetic bearer arrived); an HTTP request is
    answered with the label; a silent connection is held until the peer closes or hold_s passes."""

    def __init__(self, label: str, exclusive: bool = True, hold_s: float = 120.0, host: str = "127.0.0.1",
                 port: int = 0):
        self.label, self.hold_s = label, hold_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if exclusive:
            self.sock.setsockopt(socket.SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1)
        self.sock.bind((host, port))
        self.sock.listen(256)
        self.port = self.sock.getsockname()[1]
        self.exclusive = exclusive
        self.accepted: list = []
        self.closed = False
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        self.sock.settimeout(0.2)
        while not self.closed:
            try:
                conn, peer = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            entry = {"peer_port": peer[1], "t": time.monotonic(), "t_utc": L.now()}
            with self.lock:
                self.accepted.append(entry)
            threading.Thread(target=self._serve, args=(conn, entry), daemon=True).start()

    def _serve(self, conn, entry) -> None:
        data = b""
        try:
            conn.settimeout(self.hold_s)
            while b"\r\n\r\n" not in data and len(data) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            entry["received_len"] = len(data)
            entry["bearer_seen"] = BEARER_PREFIX.encode() in data
            if b"\r\n\r\n" in data:
                body = self.label.encode()
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s"
                             % (len(body), body))
                entry["answered"] = True
        except OSError as e:
            entry["error"] = f"{type(e).__name__}: {e}"[:120]
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def count(self) -> int:
        with self.lock:
            return len(self.accepted)

    def since(self, n: int) -> list:
        with self.lock:
            return [dict(e) for e in self.accepted[n:]]

    def close(self) -> None:
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass


def wsl_door(ctx, tag: str, label: str):
    """wsl_tool door on /tmp/gate1/<tag>.sock as opener. Returns (path, Popen, ready)."""
    path = f"/tmp/gate1/{tag}.sock"
    proc = ctx.wsl.popen(f"exec python3 {WSL_TOOL} door {path} {label}", "opener", ctx.logs / f"wsl-door-{tag}.out")
    for _ in range(40):
        r = ctx.wsl.run(f"test -S {path} && echo ready", user="opener", timeout=20)
        if "ready" in r["stdout"]:
            return path, proc, True
        if proc.poll() is not None:
            break
        time.sleep(0.25)
    return path, proc, False


def stop_wsl_door(ctx, path: str, proc) -> dict:
    res = ctx.wsl.kill_tag(path)
    try:
        proc.wait(10)
    except Exception:  # noqa: BLE001
        proc.kill()
    return res


# ----------------------------------------------------------------------------- tables

def wait_listen(port: int, timeout: float = 20.0) -> tuple:
    """(sorted PIDs, rows) of the LISTEN rows on port once any appears, else ([], [])."""
    end = time.monotonic() + timeout
    while True:
        snap = g1win.tcp_snapshot()
        rows = g1win.listeners(snap, port)
        if rows:
            return sorted({r["pid"] for r in rows}), rows
        if time.monotonic() > end:
            return [], []
        time.sleep(0.1)


def wait_no_listen(port: int, timeout: float = 60.0):
    """ms until no LISTEN row remains on port, or None."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if not g1win.listeners(g1win.tcp_snapshot(), port):
            return round((time.monotonic() - t0) * 1000, 1)
        time.sleep(0.05)
    return None


def server_owner(port: int, client_port: int, timeout: float = 1.0):
    """Owner of the server-side ESTABLISHED row (127.0.0.1:port <- 127.0.0.1:client_port), combined read."""
    end = time.monotonic() + timeout
    while True:
        pid = L.server_row_pid(g1win.tcp_snapshot(), port, client_port)
        if pid is not None or time.monotonic() > end:
            return pid
        time.sleep(0.01)


def sshd_service_pid():
    r = L.ps("(Get-CimInstance Win32_Service | Where-Object Name -eq 'sshd').ProcessId", 60)
    value = r["stdout"].strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def describe_pids(pids) -> dict:
    """The elevated view of PIDs: image, parent, creation, session, WTS user, token user/integrity, cmdline."""
    pids = sorted({int(p) for p in pids if p})
    try:
        nt = {p["pid"]: p for p in g1win.nt_processes(set(pids))}
    except OSError:
        nt = {}
    try:
        wts = {p["pid"]: p for p in g1win.wts_processes(set(pids))}
    except OSError:
        wts = {}
    out = {}
    for pid in pids:
        facts = g1win.process_facts(pid, token=True, cmdline=True)
        n, tok = nt.get(pid) or {}, facts.get("token") or {}
        out[str(pid)] = {"image": n.get("image") or facts.get("image"), "image_path": facts.get("image"),
                         "ppid": n.get("ppid"), "creation_filetime": n.get("creation_filetime"),
                         "creation_utc": n.get("creation_utc"), "session": n.get("session"),
                         "wts_user": (wts.get(pid) or {}).get("user"), "token_user": tok.get("user"),
                         "token_integrity": tok.get("integrity"), "elevated": tok.get("elevated"),
                         "elevation_type": tok.get("elevation_type"), "open": facts.get("open"),
                         "cmdline": facts.get("cmdline")}
    return out


def account_matches(user_text, account_name: str) -> bool:
    return bool(user_text) and str(user_text).split("\\")[-1].lower() == account_name.lower()


def elevated_view(ports, pids) -> dict:
    """The probe's own (elevated) read, with the same shape and positive control as actor observe."""
    ctl = socket.socket()
    ctl.bind(("127.0.0.1", 0))
    ctl.listen(1)
    try:
        snap = g1win.tcp_snapshot()
        cport = ctl.getsockname()[1]
        me = os.getpid()
        control = [r for r in snap["rows"] if r["state"] == "LISTEN" and r["lport"] == cport]
        table = {"read": snap["read"], "t_utc": snap["t_utc"], "ms": snap["ms"],
                 "rows": g1win.rows_on_port(snap, *ports), "control_seen": any(r["pid"] == me for r in control)}
        procs = {}
        for pid in sorted({int(p) for p in pids if p}):
            procs[str(pid)] = g1win.process_facts(pid, token=True)
        return {"identity": {"pid": me, "token": g1win.own_token_facts()}, "table": table, "open_process": procs}
    finally:
        ctl.close()


def read_as(ctx, acct: str, ports, pids, timeout: float = 90.0) -> dict:
    """actor observe as acct (Am = A at medium integrity, B, C)."""
    return ctx.actors.run(acct, "observe", {"ports": [int(p) for p in ports if p],
                                            "pids": [int(p) for p in pids if p]}, timeout=timeout)


def judge_reader(view: dict, expect_rows: list, pids) -> dict:
    """What one reader saw. expect_rows: [{"what", "state", "lport", "rport"?, "pid"}]. 'control_seen' False
    means the reader's own positive control row was missing (its silence proves nothing)."""
    table = (view or {}).get("table") or {}
    rows = table.get("rows") or []
    out = {"control_seen": table.get("control_seen"), "read": table.get("read"), "error": (view or {}).get("error"),
           "rows": [], "processes": {}}
    for e in expect_rows:
        hit = [r for r in rows if r["state"] == e["state"] and r["lport"] == e["lport"]
               and (e.get("rport") is None or r["rport"] == e["rport"])]
        out["rows"].append({"what": e["what"], "expected_pid": e["pid"], "seen_pids": sorted({r["pid"] for r in hit}),
                            "ok": bool(hit) and all(r["pid"] == e["pid"] for r in hit)})
    procs = (view or {}).get("open_process") or {}
    for pid in sorted({int(p) for p in pids if p}):
        f = procs.get(str(pid)) or {}
        tok = f.get("token") or {}
        out["processes"][str(pid)] = {"open": f.get("open"), "creation_filetime": f.get("creation_filetime"),
                                      "token_user": tok.get("user"), "token_integrity": tok.get("integrity"),
                                      "token_error": f.get("token_error")}
    return out


# ----------------------------------------------------------------------------- SSH sessions with forwards

class Session:
    """One SSH session to account `acct` with an optional -L (127.0.0.1:lp -> 127.0.0.1:dport) and an optional
    -R (<rbind>:0 -> rtarget). via='wsl': the Linux opener in WSL (rtarget a Unix socket there); via='win':
    Windows ssh.exe run by the probe as A with the key kA (rtarget host:port on Windows)."""

    def __init__(self, ctx, key: str, acct: str, *, lp=None, dport=None, rtarget=None, via: str = "wsl",
                 rbind: str = "127.0.0.1", generation: int = 1, verbose: bool = True, extra_wsl: str = "",
                 extra_win=()):
        self.ctx, self.key, self.acct, self.via, self.generation = ctx, key, acct, via, generation
        self.user = ctx.state[acct]["name"]
        self.tag = L.rand_tag(f"g1-{key}")
        self.lp, self.dport, self.rtarget, self.rbind = lp, dport, rtarget, rbind
        fw = []
        if lp:
            fw += ["-L", f"127.0.0.1:{lp}:127.0.0.1:{dport}"]
        if rtarget:
            fw += ["-R", f"{rbind}:0:{rtarget}"]
        self.forwards = fw
        self.t0 = time.monotonic()
        if via == "wsl":
            self.tunnel = L.WslTunnel(ctx.wsl, self.tag, self.user, " ".join(fw), ctx.logs, verbose=verbose,
                                      extra=extra_wsl)
        else:
            self.tunnel = L.WinTunnel(ctx.state, self.tag, fw, ctx.logs, verbose=verbose, user=self.user,
                                      extra=list(extra_win))
        self.R = None
        self.listener_pids: list = []

    def start(self, timeout: float = 25.0) -> dict:
        """Waits for the allocated -R port (or the -L listener) and the R listener row."""
        out = {"key": self.key, "account": self.acct, "user": self.user, "via": self.via,
               "generation": self.generation, "forwards": self.forwards}
        if self.rtarget:
            self.R = self.tunnel.allocated_port(timeout)
            out["R"] = self.R
            out["allocated_after_s"] = round(time.monotonic() - self.t0, 2)
            if self.R:
                self.listener_pids, rows = wait_listen(self.R, 10)
                out["R_listener_rows"] = rows
        if self.lp:
            pids, rows = wait_listen(self.lp, timeout)
            out["LP_listener_rows"] = rows
        out["client_alive"] = self.alive()
        out["announcer"] = self.announcer()
        return out

    @property
    def listener_pid(self):
        return self.listener_pids[0] if len(self.listener_pids) == 1 else None

    def alive(self) -> bool:
        return self.tunnel.proc.poll() is None

    def announcer(self) -> dict:
        """The side that announces R: the ssh client (Linux PIDs for WSL; Windows PID and birth for ssh.exe)."""
        if self.via == "wsl":
            return {"side": "WSL ssh client (Linux PIDs)", "linux_pids": self.tunnel.linux_pids()}
        return {"side": "Windows ssh.exe", "pid": self.tunnel.pid, "birth": self.tunnel.birth}

    def log_text(self) -> str:
        return self.tunnel.log_text() if self.via == "wsl" else self.tunnel.text()

    def kill(self) -> dict:
        return self.tunnel.kill()


def connect_through_L(lp: int, door: WinDoor, timeout: float = 10.0) -> tuple:
    """Connect to the opener's -L listener and wait until the door accepted the forwarded connection.
    Returns (socket or None, door entry or None, connector row or None, error text)."""
    n = door.count()
    try:
        s = L.connect(lp, timeout=timeout)
    except OSError as e:
        return None, None, None, f"{type(e).__name__}: {e}"
    end = time.monotonic() + timeout
    entry = None
    while time.monotonic() < end:
        new = door.since(n)
        if new:
            entry = new[0]
            break
        time.sleep(0.02)
    row = None
    if entry:
        for _ in range(50):
            row = g1win.find_row(g1win.tcp_snapshot(), "ESTABLISHED", lport=entry["peer_port"], rport=door.port,
                                 raddr="127.0.0.1")
            if row:
                break
            time.sleep(0.02)
    return s, entry, row, None if entry else "the door saw no forwarded connection"


def connect_R(R: int, timeout: float = 5.0) -> tuple:
    """Connect to 127.0.0.1:R; returns (socket or None, client port, server-row owner, error)."""
    try:
        s = L.connect(R, timeout=timeout)
    except OSError as e:
        return None, None, None, f"{type(e).__name__}: {e}"
    cport = s.getsockname()[1]
    return s, cport, server_owner(R, cport, 1.0), None


def close_all(socks) -> None:
    for s in socks:
        if s is not None:
            try:
                s.close()
            except OSError:
                pass


# ----------------------------------------------------------------------------- the CLI through SSH

def cli_summary(cli):
    if not isinstance(cli, dict):
        return None
    tok = cli.get("token") or {}
    out = {"argv": cli.get("argv"), "pid": cli.get("pid"), "exit_code": cli.get("exit_code"),
           "token": {k: tok.get(k) for k in ("user", "owner", "integrity", "elevated", "elevation_type",
                                             "administrators_group", "token_session")},
           "env": cli.get("env"), "code_pages": cli.get("code_pages"),
           "pad_ok": hashlib.sha256(str(cli.get("pad", "")).encode("ascii", "replace")).hexdigest() == PAD_SHA,
           "parents": [p.get("exe") for p in (cli.get("parents") or [])]}
    if isinstance(cli.get("stdin"), dict):
        st = cli["stdin"]
        out["stdin"] = {k: st.get(k) for k in ("length", "sha256", "parsed_sha", "parsed_sha_utf8_sig", "utf8_ok",
                                              "json_ok", "json_error", "bom", "eof", "head_hex")}
    if isinstance(cli.get("admin"), dict):
        out["admin"] = {k: cli["admin"].get(k) for k in ("CheckTokenMembership_Administrators", "IsUserAnAdmin")}
    for key in ("identity", "p8", "utf8_label"):
        if key in cli:
            out[key] = cli[key]
    return out


def _result(r: dict) -> dict:
    raw = r.get("stdout_bytes") or b""
    cli = L.cli_json(raw)
    return {"rc": r.get("rc"), "cli": cli_summary(cli), "stdout_len": len(raw),
            "stdout_head": raw[:240].decode("utf-8", "replace"), "stderr": L.clip(r.get("stderr", ""), 700),
            "seconds": r.get("seconds"), "timed_out": r.get("timed_out"),
            **({"error": r["error"]} if r.get("error") else {}), **({"wsl": r["wsl"]} if r.get("wsl") else {})}


def cli_wsl(ctx, acct: str, command: str, stdin: bytes = b"", timeout: float = 60.0) -> dict:
    return _result(ctx.wsl.ssh(ctx.state[acct]["name"], command, stdin=stdin, timeout=timeout))


def cli_win(ctx, acct: str, command: str, stdin: bytes = b"", timeout: float = 60.0, key: str | None = None) -> dict:
    return _result(L.win_ssh(ctx.state, command, stdin, user=ctx.state[acct]["name"], key=key, timeout=timeout))


def stdin_intact(res: dict, raw: bytes = STDIN_BYTES) -> dict:
    """Did the CLI receive exactly the JSON bytes (sha), or at least the same JSON value (parsed sha)?"""
    st = ((res or {}).get("cli") or {}).get("stdin") or {}
    return {"bytes_equal": st.get("sha256") == hashlib.sha256(raw).hexdigest(),
            "value_equal": st.get("parsed_sha") == STDIN_PARSED_SHA,
            "value_equal_ignoring_bom": st.get("parsed_sha_utf8_sig") == STDIN_PARSED_SHA,
            "bom": st.get("bom"), "length": st.get("length"), "expected_length": len(raw)}


def run_deadline(seconds: float):
    """A closure telling whether a probe-internal time budget is spent."""
    end = time.monotonic() + seconds
    return lambda: time.monotonic() > end
