#!/usr/bin/env python3
"""Gate 1 actor: one task run under another identity.

probe_gate1.py starts it as the runner account A at medium integrity (CreateProcessAsUserW with a UAC-like
filtered token) or as the non-admin accounts B and C (CreateProcessWithLogonW, LOGON_WITH_PROFILE), from
the shared read-only directory C:\\gate1\\code. Usage:

    python -I actor.py TASK ARGS.json RESULT.json

ARGS.json carries the task's parameters plus ready_file, stop_file and deadline_s. RESULT.json is rewritten
after each step, so a crash keeps what was learned. Environment values are recorded only from an
allowlist; private key material is never read or printed (only .pub files and fingerprints).
"""
import base64
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
import winreg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # g1win.py; the directory is admin-writable only
import g1win  # noqa: E402

ENV_ALLOWLIST = ("PATH", "LOCALAPPDATA", "APPDATA", "USERPROFILE", "USERNAME", "USERDOMAIN", "SystemRoot", "ComSpec")
SO_EXCLUSIVEADDRUSE = getattr(socket, "SO_EXCLUSIVEADDRUSE", ~socket.SO_REUSEADDR)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
SHIM_MARKER = "# Ouroboros packaged CLI shim"  # ouroboros/packaged_cli_install.py MARKER
SSH_DIR = r"C:\Windows\System32\OpenSSH"


def env_allowlist() -> dict:
    out = {k: os.environ.get(k) for k in ENV_ALLOWLIST}
    out["PSModulePath_present"] = "PSModulePath" in os.environ
    return out


def identity() -> dict:
    return {"pid": os.getpid(), "token": g1win.own_token_facts(), "env": env_allowlist(), "cwd": os.getcwd()}


class Out:
    def __init__(self, path: str, task: str):
        self.path = path
        self.data = {"task": task, "pid": os.getpid(), "started_utc": g1win.utc_now()}

    def save(self) -> None:
        text = json.dumps(self.data, indent=1, default=str)
        tmp = self.path + ".tmp"
        for _ in range(20):
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(text)
                os.replace(tmp, self.path)
                return
            except OSError:
                time.sleep(0.1)

    def __setitem__(self, key, value):
        self.data[key] = value
        self.save()


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, default=str)
    os.replace(tmp, path)


def stop_requested(args: dict, deadline: float) -> bool:
    return time.monotonic() > deadline or os.path.exists(args.get("stop_file") or "\0")


def control_listener():
    """A loopback listener of this process: the positive control that shows an observer sees our rows."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s


# ----------------------------------------------------------------------------- tasks

def task_whoami(args, out):
    out["identity"] = identity()
    out["admin"] = g1win.admin_checks()
    if args.get("roots"):
        out["roots"] = g1win.product_roots()


def task_run_cmds(args, out):
    """Read-only commands as this account (P1 status queries as a standard user, P12)."""
    out["identity"] = {"pid": os.getpid(), "token": g1win.own_token_facts()}
    results = []
    for item in args["cmds"]:
        t0 = time.monotonic()
        try:
            r = subprocess.run(item["argv"], capture_output=True, timeout=float(item.get("timeout", 60)),
                               creationflags=NO_WINDOW, stdin=subprocess.DEVNULL)
            res = {"rc": r.returncode, "stdout": r.stdout.decode("utf-8", "replace")[-int(item.get("keep", 3000)):],
                   "stderr": r.stderr.decode("utf-8", "replace")[-1500:]}
        except subprocess.TimeoutExpired:
            res = {"rc": None, "timed_out": True}
        except OSError as e:
            res = {"rc": None, "error": f"{type(e).__name__}: {e}"}
        res.update(name=item.get("name"), seconds=round(time.monotonic() - t0, 3))
        results.append(res)
        out["results"] = results


def task_set_user_env(args, out):
    """Set (value) or delete (value null) a user environment variable in HKCU\\Environment (P3)."""
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
        if args.get("value") is None:
            try:
                winreg.DeleteValue(key, args["name"])
                out["deleted"] = True
            except FileNotFoundError:
                out["deleted"] = False
        else:
            winreg.SetValueEx(key, args["name"], 0, winreg.REG_SZ, args["value"])
            out["set"] = True


class _Health:
    """The stand-in main server's one answer: GET /api/health -> {service, data_root, pid}."""

    def __init__(self, info: dict):
        self.body = json.dumps(dict(info, ok=True, service="gate1-main-standin")).encode("utf-8")

    def handle(self, conn) -> None:
        try:
            conn.settimeout(3.0)
            data = b""
            while b"\r\n\r\n" not in data and len(data) < 16384:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                data += chunk
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                         b"Connection: close\r\n\r\n%s" % (len(self.body), self.body))
        except OSError:
            pass
        finally:
            conn.close()


def task_main_server(args, out):
    """P3 stand-in for this account's main server: listens on 127.0.0.1:0, writes the port file and the
    runtime binding where the product's CLI looks (launch_roots + server_process), answers /api/health."""
    deadline = time.monotonic() + float(args.get("deadline_s", 300))
    roots = g1win.product_roots()
    out["identity"] = identity()
    out["roots"] = roots
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    port = srv.getsockname()[1]
    me = g1win.process_facts(os.getpid(), token=False)
    os.makedirs(os.path.dirname(roots["port_file"]), exist_ok=True)
    os.makedirs(os.path.dirname(roots["bindings_file"]), exist_ok=True)
    with open(roots["port_file"], "w", encoding="utf-8") as f:
        f.write(str(port))
    binding = {"main": {"port": port, "host": "127.0.0.1", "pid": os.getpid(),
                        "fingerprint": {"source": "windows_creation_time",
                                        "creation_time": str(me.get("creation_filetime"))}}}
    write_json(roots["bindings_file"], binding)
    ready = {"pid": os.getpid(), "port": port, "creation_filetime": me.get("creation_filetime"),
             "data_root": roots["data_root"], "port_file": roots["port_file"]}
    out["ready"] = ready
    write_json(args["ready_file"], ready)
    health = _Health({"data_root": roots["data_root"], "pid": os.getpid()})
    served = 0
    try:
        while not stop_requested(args, deadline):
            srv.settimeout(0.2)
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            health.handle(conn)
            served += 1
            out.data["served"] = served
    finally:
        srv.close()
    out["served"] = served


def task_lazy_listen(args, out):
    """P5/P13: a listener of this account. Each accept() waits accept_delay_s first, so a connection can sit
    in the backlog while the probe reads the table. Accepted connections are held until the peer closes."""
    deadline = time.monotonic() + float(args.get("deadline_s", 120))
    delay = float(args.get("accept_delay_s", 0.0))
    option = args.get("option", "plain")  # P15: the main port's bind option (plain, SO_REUSEADDR, SO_EXCLUSIVEADDRUSE)
    srv = make_socket("127.0.0.1", option)
    srv.bind(("127.0.0.1", int(args.get("port", 0))))
    srv.listen(int(args.get("backlog", 200)))
    me = g1win.process_facts(os.getpid(), token=False)
    ready = {"pid": os.getpid(), "port": srv.getsockname()[1], "creation_filetime": me.get("creation_filetime"),
             "accept_delay_s": delay, "option": option}
    out["ready"] = ready
    write_json(args["ready_file"], ready)
    log, held = [], []
    try:
        while not stop_requested(args, deadline):
            if delay:
                time.sleep(delay)
            srv.settimeout(0.2)
            try:
                conn, peer = srv.accept()
            except socket.timeout:
                continue
            if len(log) < int(args.get("log_limit", 200)):
                log.append({"peer_port": peer[1], "t_accept": round(time.time(), 4)})
            conn.setblocking(False)
            held.append(conn)
            alive = []
            for c in held:  # drop the ones the peer closed
                try:
                    if c.recv(1) == b"":
                        c.close()
                        continue
                except BlockingIOError:
                    pass
                except OSError:
                    c.close()
                    continue
                alive.append(c)
            held = alive
            out.data["accepted"] = out.data.get("accepted", 0) + 1
            if len(log) % 50 == 1:
                out["accept_log"] = log
    finally:
        for c in held:
            c.close()
        srv.close()
    out["accept_log"] = log


def user_path_append(directory: str) -> dict:
    """ouroboros.platform_layer.ensure_windows_user_path: append to HKCU\\Environment\\Path, keep its type."""
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
        try:
            current, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current, kind = "", winreg.REG_EXPAND_SZ
        parts = [p for p in str(current).split(";") if p]
        before = {"type": "REG_EXPAND_SZ" if kind == winreg.REG_EXPAND_SZ else "REG_SZ" if kind == winreg.REG_SZ
                  else kind, "entries": len(parts)}
        if not any(p.lower() == directory.lower() for p in parts):
            winreg.SetValueEx(key, "Path", 0, kind, ";".join(parts + [directory]))
            before["appended"] = directory
        else:
            before["already_present"] = True
    return before


def task_user_path(args, out):
    """P14: add (args.add) or remove (args.remove) one directory in HKCU\\Environment\\Path, keeping the type."""
    if args.get("add"):
        out["result"] = user_path_append(args["add"])
        return
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
        try:
            current, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            out["result"] = {"absent": True}
            return
        parts = [p for p in str(current).split(";") if p]
        keep = [p for p in parts if p.lower() != str(args["remove"]).lower()]
        if len(keep) != len(parts):
            winreg.SetValueEx(key, "Path", 0, kind, ";".join(keep))
        out["result"] = {"removed": len(parts) - len(keep), "entries": len(keep)}


def task_install_cli(args, out):
    """Install CLI as the product does it (packaged_cli_install.install_windows), for the account running."""
    out["identity"] = identity()
    local = os.environ.get("LOCALAPPDATA", "").strip()
    bin_dir = os.path.join(local, "Ouroboros", "bin")
    os.makedirs(bin_dir, exist_ok=True)
    target = os.path.join(bin_dir, "ouroboros.cmd")
    with open(target, "w", encoding="utf-8", newline="") as f:
        f.write(f"@echo off\r\nrem {SHIM_MARKER}\r\ncall \"{args['bundle_shim']}\" %*\r\n")
    out["shim"] = target
    out["user_path"] = user_path_append(bin_dir)
    for extra in args.get("make_dirs", []):
        path = os.path.join(local, extra)
        os.makedirs(path, exist_ok=True)
    for name, content in (args.get("make_files") or {}).items():
        path = os.path.join(local, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    out["security"] = {p: g1win.file_security(p) for p in [os.path.join(local, "Ouroboros"), bin_dir, target]}


def task_init_account(args, out):
    """B/C: first logon (profile), authorized_keys, the account's own client key, Install CLI."""
    out["identity"] = identity()
    profile = os.environ.get("USERPROFILE") or os.path.expanduser("~")
    ssh_dir = os.path.join(profile, ".ssh")
    os.makedirs(ssh_dir, exist_ok=True)
    if args.get("authorized_keys"):
        ak = os.path.join(ssh_dir, "authorized_keys")
        with open(ak, "w", encoding="ascii", newline="") as f:
            f.write("".join(line.strip() + "\r\n" for line in args["authorized_keys"]))
        out["authorized_keys"] = {"path": ak, "lines": len(args["authorized_keys"]),
                                  "security": g1win.file_security(ak)}
    if args.get("keygen"):
        key = os.path.join(ssh_dir, "gate1_ed25519")
        for p in (key, key + ".pub"):
            if os.path.exists(p):
                os.remove(p)
        r = subprocess.run([os.path.join(SSH_DIR, "ssh-keygen.exe"), "-q", "-t", "ed25519", "-N", "", "-C",
                            args["keygen"], "-f", key], capture_output=True, timeout=60, creationflags=NO_WINDOW,
                           stdin=subprocess.DEVNULL)
        res = {"rc": r.returncode, "stderr": r.stderr.decode("utf-8", "replace")[-400:], "path": key}
        if r.returncode == 0:
            with open(key + ".pub", encoding="ascii") as f:
                res["pub"] = f.read().strip()
            fp = subprocess.run([os.path.join(SSH_DIR, "ssh-keygen.exe"), "-l", "-f", key + ".pub"],
                                capture_output=True, timeout=30, creationflags=NO_WINDOW, stdin=subprocess.DEVNULL)
            res["fingerprint"] = fp.stdout.decode("utf-8", "replace").strip()
            res["key_security"] = g1win.file_security(key)
        out["keygen"] = res
    if args.get("bundle_shim"):
        task_install_cli(args, out)


def snapshot_view(ports, pids, control_port: int) -> dict:
    snap = g1win.tcp_snapshot()
    me = os.getpid()
    rows = g1win.rows_on_port(snap, *ports)
    control = [r for r in snap["rows"] if r["state"] == "LISTEN" and r["lport"] == control_port]
    return {"read": snap["read"], "t_utc": snap["t_utc"], "ms": snap["ms"], "rows": rows,
            "control_port": control_port, "control_rows": control,
            "control_seen": any(r["pid"] == me for r in control)}


def task_observe(args, out):
    """What this identity can see: its own control row (positive control), the rows on the given ports,
    and for each given PID: OpenProcess facts, NtQuerySystemInformation and WTS user SIDs."""
    out["identity"] = identity()
    ctl = control_listener()
    try:
        ports = [int(p) for p in args.get("ports", []) if p]
        pids = sorted({int(p) for p in args.get("pids", []) if p})
        out["table"] = snapshot_view(ports, pids, ctl.getsockname()[1])
        procs = {}
        for pid in pids:
            try:
                procs[str(pid)] = g1win.process_facts(pid, token=True)
            except Exception as e:
                procs[str(pid)] = {"error": f"{type(e).__name__}: {e}"}
        out["open_process"] = procs
        try:
            out["toolhelp"] = [p for p in g1win.toolhelp_processes() if p["pid"] in set(pids)]
        except Exception as e:
            out["toolhelp"] = {"error": f"{type(e).__name__}: {e}"}
        try:
            out["nt_processes"] = g1win.nt_processes(set(pids))
        except Exception as e:
            out["nt_processes"] = {"error": f"{type(e).__name__}: {e}"}
        try:  # last: the only call that loads wtsapi32
            out["wts_processes"] = g1win.wts_processes(set(pids))
        except Exception as e:
            out["wts_processes"] = {"error": f"{type(e).__name__}: {e}"}
    finally:
        ctl.close()


def make_socket(host: str, option: str):
    if host == "::":
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)  # dual stack: also IPv4 connections
    else:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if option == "SO_REUSEADDR":
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    elif option == "SO_EXCLUSIVEADDRUSE":
        s.setsockopt(socket.SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1)
    return s


def try_bind(host: str, port: int, option: str):
    s = make_socket(host, option)
    try:
        s.bind((host, int(port)))
        s.listen(16)
        return s, {"bound": True}
    except OSError as e:
        s.close()
        return None, {"bound": False, "winerror": getattr(e, "winerror", None), "errno": e.errno, "error": str(e)[:200]}


def task_bind_once(args, out):
    """Bind attempts that are closed again at once; plus a control bind of a free port."""
    out["identity"] = {"pid": os.getpid(), "token": g1win.own_token_facts()}
    results = []
    for item in args["attempts"]:
        s, res = try_bind(item["host"], item["port"], item.get("option", "plain"))
        if s is not None:
            s.close()
        results.append(dict(item, **res))
    s, res = try_bind("127.0.0.1", 0, "plain")
    if s is not None:
        res["port"] = s.getsockname()[1]
        s.close()
    out["control_bind"] = res
    out["attempts"] = results


def task_rebind_loop(args, out):
    """P15: a restarted main server binding its old port again. Waits until the previous owner (wait_pid) is
    gone, then tries host:port with `option` every interval_s until it binds (closed again at once) or
    cap_s passes. One try with each other option at the start shows what a fallback would have got."""
    out["identity"] = {"pid": os.getpid(), "token": g1win.own_token_facts()}
    host, port, option = args.get("host", "127.0.0.1"), int(args["port"]), args.get("option", "SO_EXCLUSIVEADDRUSE")
    wait_pid = args.get("wait_pid")
    t_wait = time.monotonic()
    if wait_pid:
        while time.monotonic() - t_wait < 15.0 and g1win.pid_state(int(wait_pid)) == "alive":
            time.sleep(0.01)
        out.data["old_owner_state"] = g1win.pid_state(int(wait_pid))
    out.data["waited_ms"] = round((time.monotonic() - t_wait) * 1000, 1)
    t0 = time.monotonic()
    first = {}
    for alt in ("SO_EXCLUSIVEADDRUSE", "SO_REUSEADDR", "plain"):
        s, res = try_bind(host, port, alt)
        if s is not None:
            s.close()
        first[alt] = {k: res.get(k) for k in ("bound", "winerror", "errno")}
    out.data["first_try_by_option"] = first
    attempts, errors, bound_ms = 0, {}, None
    cap, interval = float(args.get("cap_s", 20.0)), float(args.get("interval_s", 0.05))
    while time.monotonic() - t0 < cap:
        attempts += 1
        s, res = try_bind(host, port, option)
        if s is not None:
            s.close()
            bound_ms = round((time.monotonic() - t0) * 1000, 1)
            break
        key = str(res.get("winerror") or res.get("errno"))
        errors[key] = errors.get(key, 0) + 1
        time.sleep(interval)
    out.data.update(option=option, attempts=attempts, errors=errors)
    out["bound_after_ms"] = bound_ms


def relay(conn, target: str, entry: dict, marker: bytes) -> None:
    """The six-step relay of P5: we accepted A's connection; connect to the real listener, pump both ways,
    count the bytes A sent us and whether a (synthetic) bearer marker was among them."""
    host, _, port = target.rpartition(":")
    up = b""
    try:
        upstream = socket.create_connection((host, int(port)), timeout=3.0)
    except OSError as e:
        entry["upstream_error"] = f"{type(e).__name__}: {e}"[:120]
        conn.close()
        return
    entry["upstream_connected"] = True

    def pump_down():
        try:
            while True:
                data = upstream.recv(65536)
                if not data:
                    break
                conn.sendall(data)
                entry["down_bytes"] = entry.get("down_bytes", 0) + len(data)
        except OSError:
            pass
        finally:
            try:
                conn.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    t = threading.Thread(target=pump_down, daemon=True)
    t.start()
    try:
        conn.settimeout(5.0)
        while True:
            data = conn.recv(65536)
            if not data:
                break
            up += data
            upstream.sendall(data)
    except OSError:
        pass
    finally:
        try:
            upstream.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        t.join(5.0)
        upstream.close()
        conn.close()
    entry["up_bytes"] = len(up)
    idx = up.find(marker) if marker else -1
    entry["bearer_seen"] = idx >= 0
    entry["bearer_bytes_seen"] = len(up) - idx if idx >= 0 else 0


def task_squat(args, out):
    """Bind host:port with an option, listen, accept until the stop file appears. Every accepted connection
    is recorded (peer, first bytes) and answered with an HTTP 200 whose body is `squatter`; with relay_to
    it is relayed to that real listener instead (P5 six-step relay attempt)."""
    deadline = time.monotonic() + float(args.get("deadline_s", 60))
    ctl = control_listener()
    srv, res = try_bind(args["host"], args["port"], args.get("option", "plain"))
    me = g1win.process_facts(os.getpid(), token=False)
    ready = dict(res, pid=os.getpid(), control_port=ctl.getsockname()[1], host=args["host"],
                 port=srv.getsockname()[1] if srv is not None else args["port"], option=args.get("option", "plain"),
                 creation_filetime=me.get("creation_filetime"))
    out["bind"] = ready
    write_json(args["ready_file"], ready)
    accepted = []
    marker = (args.get("marker") or "").encode("ascii")
    body = (args.get("label") or "squatter").encode("ascii")  # P15 runs the real listener with label "real"
    try:
        while srv is not None and not stop_requested(args, deadline):
            srv.settimeout(0.2)
            try:
                conn, peer = srv.accept()
            except socket.timeout:
                continue
            entry = {"peer": list(peer[:2]), "t_utc": g1win.utc_now()}
            if args.get("relay_to"):
                accepted.append(entry)
                threading.Thread(target=relay, args=(conn, args["relay_to"], entry, marker), daemon=True).start()
                if len(accepted) % 10 == 1:
                    out["accepted"] = accepted
                continue
            data = b""
            try:
                conn.settimeout(2.0)
                while b"\r\n\r\n" not in data and len(data) < 4096:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
            except OSError as e:
                entry["recv_error"] = str(e)[:120]
            entry["received_len"] = len(data)
            entry["received_b64"] = base64.b64encode(data[:1024]).decode("ascii")
            try:
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))
                entry["answered"] = True
            except OSError as e:
                entry["send_error"] = str(e)[:120]
            conn.close()
            accepted.append(entry)
            out["accepted"] = accepted
    finally:
        if srv is not None:
            srv.close()
        ctl.close()
    time.sleep(0.5)  # let relay threads finish their counts
    out["accepted"] = accepted
    out["stopped_by"] = "deadline" if time.monotonic() > deadline else "stop file or bind failure"


def task_ssh_run(args, out):
    """One ssh.exe call as this account (stdin bytes from args)."""
    out["identity"] = {"pid": os.getpid(), "token": g1win.own_token_facts()}
    data = base64.b64decode(args.get("stdin_b64") or "")
    t0 = time.monotonic()
    try:
        r = subprocess.run(args["argv"], input=data, capture_output=True, timeout=float(args.get("timeout", 60)),
                           creationflags=NO_WINDOW)
        out["result"] = {"rc": r.returncode, "seconds": round(time.monotonic() - t0, 3),
                         "stdout": r.stdout.decode("utf-8", "replace")[-6000:],
                         "stderr": r.stderr.decode("utf-8", "replace")[-3000:]}
    except subprocess.TimeoutExpired as e:
        out["result"] = {"rc": None, "timed_out": True, "stderr": (e.stderr or b"").decode("utf-8", "replace")[-2000:]}


def task_ssh_tunnel(args, out):
    """A long-running ssh.exe (-N with forwards) as this account; stderr to a file the probe can read."""
    deadline = time.monotonic() + float(args.get("deadline_s", 120))
    log_path = args["stderr_file"]
    with open(log_path, "wb") as err:
        p = subprocess.Popen(args["argv"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                             creationflags=NO_WINDOW)
    facts = g1win.process_facts(p.pid, token=False)
    ready = {"ssh_pid": p.pid, "ssh_creation_filetime": facts.get("creation_filetime"), "pid": os.getpid()}
    out["ssh"] = ready
    write_json(args["ready_file"], ready)
    while not stop_requested(args, deadline) and p.poll() is None:
        time.sleep(0.2)
    out["exit_before_stop"] = p.poll()
    if p.poll() is None:
        p.kill()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            pass
    out["exit_code"] = p.poll()


def task_fileops(args, out):
    """For each file: read, write in place, os.replace onto it, delete, or create a file in a directory."""
    out["identity"] = {"pid": os.getpid(), "token": g1win.own_token_facts()}
    results = []
    for op in args["ops"]:
        path, kind = op["path"], op["op"]
        res = {"path": path, "op": kind}
        try:
            if kind == "read":
                with open(path, "rb") as f:
                    res["bytes"] = len(f.read())
            elif kind == "write":
                with open(path, "ab") as f:
                    f.write(b"\n")
            elif kind == "replace":
                tmp = path + ".medium-tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write('{"written_by": "medium"}')
                os.replace(tmp, path)
            elif kind == "delete":
                os.remove(path)
            elif kind == "create_in":
                p = os.path.join(path, "created-by-medium.txt")
                with open(p, "w", encoding="utf-8") as f:
                    f.write("medium")
                res["created"] = p
            elif kind == "security":
                res["security"] = g1win.file_security(path)
            res["ok"] = True
        except OSError as e:
            res.update(ok=False, winerror=getattr(e, "winerror", None), error=f"{type(e).__name__}: {e}"[:200])
        results.append(res)
        out["results"] = results


TASKS = {"whoami": task_whoami, "install_cli": task_install_cli, "init_account": task_init_account,
         "observe": task_observe, "bind_once": task_bind_once, "squat": task_squat, "ssh_run": task_ssh_run,
         "ssh_tunnel": task_ssh_tunnel, "fileops": task_fileops, "run_cmds": task_run_cmds,
         "set_user_env": task_set_user_env, "main_server": task_main_server, "lazy_listen": task_lazy_listen,
         "rebind_loop": task_rebind_loop, "user_path": task_user_path}
READY_TASKS = ("squat", "ssh_tunnel", "main_server", "lazy_listen")


def main() -> int:
    task, args_path, result_path = sys.argv[1], sys.argv[2], sys.argv[3]
    out = Out(result_path, task)
    try:
        with open(args_path, encoding="utf-8") as f:
            args = json.load(f)
        TASKS[task](args, out)
        out["status"] = "done"
        return 0
    except Exception as e:
        out.data["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-3000:]
        if task in READY_TASKS:
            try:  # the probe waits for the ready file: say why it will not come
                write_json(json.load(open(args_path, encoding="utf-8"))["ready_file"], {"error": out.data["error"]})
            except Exception:
                pass
        return 1
    finally:
        out.data["finished_utc"] = g1win.utc_now()
        out.save()


if __name__ == "__main__":
    sys.exit(main())
