import json
import os
import pathlib
import signal
import socket
import sys
import threading
import time

STATE_FILE = pathlib.Path(os.environ["FAKE_SSH_STATE_FILE"])
LOG_FILE = pathlib.Path(os.environ["FAKE_SSH_LOG_FILE"])

def load_state():
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))

def record_call(kind, extra=None):
    row = {"ts": time.time(), "pid": os.getpid(), "kind": kind, "argv": sys.argv[1:]}
    if extra:
        row.update(extra)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")

def parse_args(argv):
    opts, fw_l, fw_r, pos = [], [], [], []
    ctl_path = ctl_cmd = cfg = None
    no_cmd = verbose = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            pos.extend(argv[i + 1:])
            break
        if arg == "-N":
            no_cmd = True
            i += 1
        elif arg == "-v":
            verbose = True
            i += 1
        elif arg in ("-o", "-S", "-F", "-O", "-L", "-R"):
            val = argv[i + 1]
            if arg == "-o":
                opts.append(val)
                if val.startswith("ControlPath="):
                    ctl_path = val.split("=", 1)[1]
                if val.lower() == "loglevel=verbose":
                    verbose = True
            elif arg == "-S":
                ctl_path = val
            elif arg == "-F":
                cfg = val
            elif arg == "-O":
                ctl_cmd = val
            elif arg == "-L":
                fw_l.append(val)
            elif arg == "-R":
                fw_r.append(val)
            i += 2
        else:
            pos.append(arg)
            i += 1
    return {"opts": opts, "forwards_l": fw_l, "forwards_r": fw_r, "ctl_path": ctl_path,
            "ctl_cmd": ctl_cmd, "config_file": cfg, "no_cmd": no_cmd, "verbose": verbose, "positionals": pos}

def relay_stream(src, dst):
    try:
        while True:
            data = src.recv(4096)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass

def start_unix_proxy(listen_path, target_path, mode):
    p = pathlib.Path(listen_path)
    if p.exists() or p.is_symlink():
        p.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(p))
    os.chmod(p, 0o600)
    srv.listen(16)

    def accept_loop():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            if mode == "close_immediately":
                sys.stderr.write("channel 1: open failed: connect failed: open failed\n")
                sys.stderr.flush()
                conn.close()
                continue
            try:
                up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                up.connect(target_path)
            except OSError:
                sys.stderr.write("channel 1: open failed: connect failed: open failed\n")
                sys.stderr.flush()
                conn.close()
                continue
            threading.Thread(target=relay_stream, args=(conn, up), daemon=True).start()
            threading.Thread(target=relay_stream, args=(up, conn), daemon=True).start()

    threading.Thread(target=accept_loop, daemon=True).start()
    return srv

def run_master(parsed):
    st = load_state()
    record_call("master")
    mode = st.get("master_mode", "ok")
    if mode == "hang_startup":
        time.sleep(30)
        sys.exit(255)
    if mode != "ok":
        sys.stderr.write(st.get("master_stderr", "Permission denied (publickey).") + "\n")
        sys.stderr.flush()
        sys.exit(int(st.get("master_rc", 255)))

    ctl_file = pathlib.Path(parsed["ctl_path"])
    if ctl_file.exists() or ctl_file.is_symlink():
        ctl_file.unlink()
    ctl_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ctl_srv.bind(str(ctl_file))
    os.chmod(ctl_file, 0o600)
    ctl_srv.listen(16)
    stop_ev = threading.Event()
    proxies = []

    auto_exit = st.get("master_exit_after_sec")
    if auto_exit is not None:
        def _drop():
            time.sleep(float(auto_exit))
            sys.stderr.write(st.get("drop_stderr", "Connection to host closed by remote host.") + "\n")
            sys.stderr.flush()
            stop_ev.set()
            ctl_srv.close()
        threading.Thread(target=_drop, daemon=True).start()

    def _sig(_s, _f):
        for srv in proxies:
            srv.close()
        ctl_srv.close()
        os._exit(255)

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    while not stop_ev.is_set():
        try:
            conn, _ = ctl_srv.accept()
        except OSError:
            break
        try:
            req = json.loads(conn.recv(8192).decode("utf-8", "replace") or "{}")
            cur = load_state()
            act = req.get("action")
            if act == "check":
                chk = cur.get("check_mode", "ok")
                if chk == "hang":
                    time.sleep(30)
                elif chk == "fail":
                    conn.sendall(json.dumps({"rc": 255, "stderr": "Master check failed"}).encode("utf-8"))
                else:
                    conn.sendall(json.dumps({"rc": 0, "stderr": f"Master running (pid={os.getpid()})\n"}).encode("utf-8"))
            elif act == "exit":
                conn.sendall(json.dumps({"rc": 0, "stderr": "Exit request sent.\n"}).encode("utf-8"))
                stop_ev.set()
                ctl_srv.close()
            elif act == "simulate_drop":
                sys.stderr.write(cur.get("drop_stderr", "Connection to host closed by remote host.") + "\n")
                sys.stderr.flush()
                conn.sendall(json.dumps({"rc": 0}).encode("utf-8"))
                conn.close()
                for srv in proxies:
                    srv.close()
                ctl_srv.close()
                os._exit(int(cur.get("exit_rc", 255)))
            elif act == "forward":
                fmode = cur.get("forward_mode", "ok")
                if fmode == "disabled":
                    err = "mux_client_forward: forwarding request failed: remote port forwarding failed for listen path"
                    if req.get("verbose"):
                        sys.stderr.write("debug1: Remote: Server has disabled streamlocal forwarding.\n")
                        sys.stderr.flush()
                        err = "debug1: Remote: Server has disabled streamlocal forwarding.\n" + err
                    conn.sendall(json.dumps({"rc": 255, "stderr": err + "\n"}).encode("utf-8"))
                elif fmode == "occupied_once":
                    cur["forward_mode"] = "ok"
                    STATE_FILE.write_text(json.dumps(cur), encoding="utf-8")
                    err = "Error: remote port forwarding failed for listen path " + ",".join(req.get("forwards_r", []))
                    conn.sendall(json.dumps({"rc": 255, "stderr": err + "\n"}).encode("utf-8"))
                else:
                    lmode = cur.get("l_proxy_mode", "ok")
                    for spec in req.get("forwards_l", []):
                        l_src, l_dst = spec.split(":", 1)
                        proxies.append(start_unix_proxy(l_src, l_dst, lmode))
                    for spec in req.get("forwards_r", []):
                        r_src, r_dst = spec.split(":", 1)
                        proxies.append(start_unix_proxy(r_src, r_dst, "ok"))
                    conn.sendall(json.dumps({"rc": 0, "stderr": ""}).encode("utf-8"))
            elif act == "exec":
                if cur.get("cmd_mode") == "hang":
                    time.sleep(30)
                conn.sendall(json.dumps({
                    "rc": int(cur.get("cmd_rc", 0)),
                    "stdout": cur.get("cmd_stdout", "REMOTE_OK:" + req.get("cmd", "") + "\n"),
                    "stderr": cur.get("cmd_stderr", ""),
                }).encode("utf-8"))
        finally:
            conn.close()

    for srv in proxies:
        srv.close()
    sys.exit(int(load_state().get("exit_rc", 255)))

def send_mux(ctl_path, payload):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(ctl_path)
        sock.sendall(json.dumps(payload).encode("utf-8"))
        chunks = []
        while True:
            part = sock.recv(8192)
            if not part:
                break
            chunks.append(part)
    except OSError as exc:
        sys.stderr.write(f"Control socket connect({ctl_path}): {exc}\n")
        sys.exit(255)
    finally:
        sock.close()
    if not chunks:
        sys.stderr.write("mux_client_request_session: read from master failed: Broken pipe\n")
        sys.exit(255)
    return json.loads(b"".join(chunks).decode("utf-8"))

def main():
    parsed = parse_args(sys.argv[1:])
    opts_map = dict(item.split("=", 1) for item in parsed["opts"] if "=" in item)
    if opts_map.get("ControlMaster") == "yes" and parsed["no_cmd"]:
        run_master(parsed)
        return
    if parsed["ctl_cmd"] in ("check", "exit", "forward"):
        record_call(f"mux_{parsed['ctl_cmd']}")
        resp = send_mux(parsed["ctl_path"], {
            "action": parsed["ctl_cmd"], "verbose": parsed["verbose"],
            "forwards_l": parsed["forwards_l"], "forwards_r": parsed["forwards_r"],
        })
        if resp.get("stderr"):
            sys.stderr.write(resp["stderr"])
        sys.exit(int(resp.get("rc", 0)))
    cmd_str = " ".join(parsed["positionals"][1:])
    if parsed["ctl_path"] and parsed["ctl_path"] != "none":
        record_call("mux_exec", {"cmd": cmd_str})
        resp = send_mux(parsed["ctl_path"], {"action": "exec", "cmd": cmd_str})
        sys.stdout.write(resp.get("stdout", ""))
        sys.stderr.write(resp.get("stderr", ""))
        sys.exit(int(resp.get("rc", 0)))
    record_call("oneshot_exec", {"cmd": cmd_str})
    st = load_state()
    if st.get("cmd_mode") == "hang":
        time.sleep(30)
    sys.stdout.write(st.get("cmd_stdout", "ONESHOT_OK:" + cmd_str + "\n"))
    sys.stderr.write(st.get("cmd_stderr", ""))
    sys.exit(int(st.get("cmd_rc", 0)))

if __name__ == "__main__":
    main()
