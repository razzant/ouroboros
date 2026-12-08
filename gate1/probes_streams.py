"""Gate 1 probe P10 (BRIEF numbering): the letters stream through real SSH forwards on windows-2025.

Covers the TLS parts of PLAN-INBOUND.md §4 P3 (relay sees no HTTP byte), P4 (-L to a TLS door from a POSIX Unix
socket and from Windows TCP; the old door port taken by another account) and P9 (Windows ssh.exe -N -T -v holding
-L and -R at once). The client context is the planned v3 one (stream_client.py --mode tls-plan: TLS 1.3 minimum,
CERT_REQUIRED, check_hostname, the door certificate as the only cadata anchor, URL https://peer.localhost); the
plaintext same-stream variant (v2) runs beside it as a comparison record. Certificates are minted where each door runs
(make_cert.py, PLAN §2.1 profile); only public certificates cross between Windows and WSL.

Legs (one session each holds both of its forwards):
  S_tls   WSL opener ssh -N -T -v: -L /tmp/gate1/p10/l-tls.sock -> 127.0.0.1:D_h (Windows TLS door, Windows key)
                                   -R 127.0.0.1:0 -> /tmp/gate1/p10/o-tls/door-tls.sock (WSL TLS door, WSL key)
  S_plain the same with the plaintext doors (comparison)
  S_w2w   Windows ssh.exe -N -T -v: -L 127.0.0.1:LP -> 127.0.0.1:D_h and -R 127.0.0.1:0 -> 127.0.0.1:D_w (a second
          Windows TLS door standing for a Windows opener's door)
Windows clients connect to sshd's R ports and to ssh.exe's LP with the product's owner rule enforced
(--expect-listener-pid, --enforce-owner); WSL clients go through the Unix-socket -L.
"""
from __future__ import annotations

import base64
import contextlib
import json
import re
import subprocess
import sys
import time

import g1lib as L
import pcommon as C
from probes_ports import squat

WSL_PY = C.WSL_VENV_PY
WTMP = "/tmp/gate1/p10"
RUNS, WRONG_RUNS, MIB = 20, 3, 1.0
FORWARD_LINE = re.compile(r"(forward|Allocated port|Local connections|Remote connections|channel \d+: (new|open)|"
                          r"remote forward|port-forwarding|session|Authenticated)", re.I)


# ----------------------------------------------------------------------------- helpers

def windows_stack() -> dict:
    code = ("import json,ssl,sys\nout={'python':sys.version.split()[0],'openssl':ssl.OPENSSL_VERSION}\n"
            "for n in ('uvicorn','httpx','httpcore','h11','anyio','httptools','cryptography'):\n"
            "    try:\n        out[n]=__import__(n).__version__\n"
            "    except Exception as e:\n        out[n]='missing: '+type(e).__name__\nprint(json.dumps(out))\n")
    r = L.run([sys.executable, "-c", code], timeout=60)
    try:
        facts = json.loads(r["stdout"].strip().splitlines()[-1])
    except (ValueError, IndexError):
        facts = {"error": L.brief(r, 400)}
    facts["usable"] = all(not str(facts.get(n, "missing")).startswith("missing")
                          for n in ("uvicorn", "httpx", "httpcore", "cryptography"))
    return facts


class WinDoorProc:
    """stream_door.py on Windows (127.0.0.1, SO_EXCLUSIVEADDRUSE, served through a duplicate) run by the probe."""

    def __init__(self, ctx, label: str, cert=None, key=None):
        self.label = label
        self.ready_path = L.WORK / "p10" / f"{label}.ready.json"
        self.ready_path.unlink(missing_ok=True)
        argv = [sys.executable, str(L.CODE_DIR / "stream_door.py"), "--label", label,
                "--ready-file", str(self.ready_path), "--tcp", "127.0.0.1"]
        if cert:
            argv += ["--cert", str(cert), "--key", str(key)]
        self.log = open(ctx.logs / f"p10-door-{label}.log", "ab")
        self.proc = subprocess.Popen(argv, stdin=L.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
                                     creationflags=L.NO_WINDOW)
        self.ready = L.wait_json(self.ready_path, 30) or {}
        self.port = self.ready.get("port")

    def kill(self) -> dict:
        self.proc.kill()
        try:
            code = self.proc.wait(10)
        except subprocess.TimeoutExpired:
            code = None
        self.log.close()
        return {"exit_code": code}


class WslDoorProc:
    """stream_door.py in the WSL venv as opener, on a Unix socket in a 0700 directory."""

    def __init__(self, ctx, label: str, sock: str, cert=None, key=None):
        self.ctx, self.label, self.sock = ctx, label, sock
        self.ready_path = f"{WTMP}/{label}.ready.json"
        tls = f" --cert {cert} --key {key}" if cert else ""
        self.proc = ctx.wsl.popen(f"rm -f {self.ready_path}; exec {WSL_PY} /opt/gate1/stream_door.py --label {label} "
                                  f"--ready-file {self.ready_path} --uds {sock}{tls}", "opener",
                                  ctx.logs / f"p10-wsl-door-{label}.log")
        self.ready = {}
        for _ in range(80):
            r = ctx.wsl.run(f"cat {self.ready_path} 2>/dev/null", user="opener", timeout=20)
            try:
                self.ready = json.loads(r["stdout"].strip() or "{}")
            except ValueError:
                self.ready = {}
            if self.ready or self.proc.poll() is not None:
                break
            time.sleep(0.25)

    def kill(self) -> dict:
        res = self.ctx.wsl.kill_tag(self.ready_path)
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return res


def client_args(target: str, mode: str, flavor: str, out: str, *, runs=RUNS, cert=None, wrong=None,
                wrong_runs=WRONG_RUNS, bearer="", owner_pid=None, mib=MIB) -> list:
    argv = ["--target", target, "--mode", mode, "--flavor", flavor, "--runs", str(runs), "--body-mib", str(mib),
            "--out", out]
    if cert:
        argv += ["--cert", str(cert)]
    if wrong and wrong_runs:
        argv += ["--wrong-cert", str(wrong), "--wrong-runs", str(wrong_runs)]
    if bearer:
        argv += ["--bearer", bearer]
    if owner_pid:
        argv += ["--expect-listener-pid", str(owner_pid), "--enforce-owner"]
    return argv


def win_client(name: str, *args, timeout: float = 240.0, **kw) -> dict:
    out = L.WORK / "p10" / f"client-{name}.json"
    out.unlink(missing_ok=True)
    argv = [sys.executable, str(L.CODE_DIR / "stream_client.py"), *client_args(*args, out=str(out), **kw)]
    r = L.run(argv, timeout=timeout)
    res = L.read_json(out, None)
    if res is None:
        return {"fatal": "no output", "run": L.brief(r, 800)}
    return res


def win_client_popen(name: str, *args, **kw):
    out = L.WORK / "p10" / f"client-{name}.json"
    out.unlink(missing_ok=True)
    argv = [sys.executable, str(L.CODE_DIR / "stream_client.py"), *client_args(*args, out=str(out), **kw)]
    return subprocess.Popen(argv, stdin=L.DEVNULL, stdout=L.DEVNULL, stderr=L.DEVNULL,
                            creationflags=L.NO_WINDOW), out


def wsl_client(ctx, name: str, *args, timeout: float = 240.0, **kw) -> dict:
    out = f"{WTMP}/client-{name}.json"
    argv = " ".join(client_args(*args, out=out, **kw))
    r = ctx.wsl.run(f"rm -f {out}; {WSL_PY} /opt/gate1/stream_client.py {argv} >/dev/null 2>{out}.err; "
                    f"echo GATE1_RC=$?; printf 'GATE1_JSON_B64=%s\\n' \"$(base64 -w0 < {out} 2>/dev/null)\"; "
                    f"printf 'GATE1_ERR_B64=%s\\n' \"$(tail -c 1500 {out}.err | base64 -w0)\"",
                    user="opener", timeout=timeout)
    kv = L.parse_kv(r["stdout"])
    try:
        return json.loads(base64.b64decode(kv.get("GATE1_JSON_B64", "")).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {"fatal": "no output", "rc": kv.get("GATE1_RC"),
                "stderr": L.dec(base64.b64decode(kv.get("GATE1_ERR_B64", "") or b"")), "wsl": L.brief(r, 600)}


def summary(res: dict) -> dict:
    """The part of a stream_client result a reader needs (the full result is kept in observations)."""
    wrong = res.get("wrong") or []
    return {"counts": res.get("counts"), "server_delta_runs": res.get("server_delta_runs"),
            "server_delta_wrong": res.get("server_delta_wrong"), "fatal": res.get("fatal"),
            "errors": (res.get("errors") or [])[:2],
            "first_run": (res.get("runs") or [None])[0],
            "wrong": [{"exception": w.get("exception", "")[:160], "http_bytes_written": w.get("http_bytes_written"),
                       "failed_in": [c.get("failed_in") for c in w.get("conns") or []]} for w in wrong[:3]]}


def runs_ok(res: dict, runs: int, *, tls: bool, owner: bool = False) -> bool:
    counts = res.get("counts") or {}
    d = res.get("server_delta_runs") or {}
    ok = (not res.get("fatal") and counts.get("runs_ok") == runs and counts.get("same_conn") == runs
          and counts.get("single_connect") == runs and counts.get("errors") == 0)
    ok = ok and (counts.get("tls13") == runs if tls else counts.get("leftover_zero") == runs)
    ok = ok and d.get("accepts") == runs + 1 and d.get("made") == runs + 1
    ok = ok and d.get("requests") == 2 * runs + (1 if tls else 2)
    if owner:
        ok = ok and counts.get("owner_ok") == runs
    return bool(ok)


def wrong_ok(res: dict, wrong_runs: int = WRONG_RUNS) -> bool:
    """Every wrong-certificate attempt failed in the TLS handshake with 0 HTTP bytes; the door made no HTTP
    connection for them (only the stats call that measures it)."""
    wrong = res.get("wrong") or []
    d = res.get("server_delta_wrong") or {}
    return (len(wrong) == wrong_runs and all("exception" in w and w.get("http_bytes_written") == 0
                                             and any(c.get("failed_in") == "tls-handshake" for c in w.get("conns") or [])
                                             for w in wrong)
            and d.get("made") == 1 and d.get("requests") == 1 and d.get("accepts") == wrong_runs + 1)


def forward_lines(text: str, limit: int = 40) -> list:
    return [line.strip()[:220] for line in text.splitlines() if FORWARD_LINE.search(line)][:limit]


def squat_entries(result: dict, bearer_prefix: str) -> list:
    out = []
    for e in (result or {}).get("accepted") or []:
        raw = base64.b64decode(e.get("received_b64") or "")
        out.append({"peer": e.get("peer"), "received_len": e.get("received_len"),
                    "tls_record": raw[:1] == b"\x16" and raw[1:2] == b"\x03",
                    "head_hex": raw[:6].hex(), "bearer_seen": bearer_prefix.encode() in raw,
                    "http_method_seen": any(raw.startswith(m) for m in (b"GET ", b"POST ", b"PUT ")),
                    "relay": {k: e.get(k) for k in ("upstream_connected", "up_bytes", "down_bytes", "bearer_seen")}
                    if "up_bytes" in e or "upstream_connected" in e else None})
    return out


# ============================================================================= P10

def p10(ctx, rec):
    legs = ["L_posix_uds_tls_sync", "L_posix_uds_tls_async", "L_posix_uds_wrong_cert",
            "R_to_posix_uds_tls_sync", "R_to_posix_uds_tls_async", "R_to_posix_uds_wrong_cert",
            "W2W_L_tls_sync", "W2W_L_tls_async", "W2W_L_wrong_cert", "W2W_R_tls_sync", "W2W_R_tls_async",
            "W2W_R_wrong_cert", "W2W_both_legs_concurrent", "R_ports_loopback_only", "old_door_port_taken_by_C",
            "relay_by_C_sees_no_http_byte", "owner_rule_refuses_relay_port"]
    for cid in legs:
        rec.declare(cid, "see RESULTS-TEMPLATE.md P10")
    (L.WORK / "p10").mkdir(parents=True, exist_ok=True)
    wstack = windows_stack()
    rec.obs("windows_stack", wstack)
    wsl_ok = bool(ctx.wsl) and ctx.state.get("wsl", {}).get("venv") == "ok"
    rec.obs("wsl_stack", {"usable": wsl_ok, "versions": ctx.state.get("wsl", {}).get("versions")})
    if not wstack["usable"]:
        rec.obs("skipped", "the runner Python lacks the pinned stack (pip step failed): every leg stays NOT_PROVEN")
        return
    bearer = C.bearer()
    doors, wdoors, sessions = [], [], []
    made, info, lp, lp_pids = {}, {}, None, []
    h = hp = wo = s_tls = s_plain = s_w2w = None
    r_tls = r_plain = r_w = None
    try:
        with rec.step("certificates"):
            certs = L.WORK / "p10" / "certs"
            r = L.run([sys.executable, str(L.CODE_DIR / "make_cert.py"), str(certs), "host", "host_wrong", "wop",
                       "wop_wrong"], timeout=60)
            made = {}
            for line in r["stdout"].splitlines():
                with contextlib.suppress(ValueError):
                    j = json.loads(line)
                    made[j["name"]] = {"cert": j["cert_path"], "key": j["key_path"], "sha256": j["sha256"],
                                       "pem": j["cert_pem"]}
            rec.obs("windows_certs", {k: {"sha256": v["sha256"], "profile": "PLAN §2.1"} for k, v in made.items()})
            if wsl_ok:
                push = "".join(f"printf '%s' '{base64.b64encode(made[n]['pem'].encode()).decode()}' | base64 -d > "
                               f"{WTMP}/certs/{n}.cert.pem\n" for n in ("host", "host_wrong"))
                w = ctx.wsl.run(f"rm -rf {WTMP}; mkdir -m 700 {WTMP}; {WSL_PY} /opt/gate1/make_cert.py {WTMP}/certs "
                                f"opener opener_wrong\n{push}", user="opener", timeout=90)
                for line in w["stdout"].splitlines():
                    with contextlib.suppress(ValueError):
                        j = json.loads(line)
                        path = certs / f"{j['name']}.cert.pem"
                        path.write_text(j["cert_pem"], encoding="ascii")
                        made[j["name"]] = {"cert": str(path), "sha256": j["sha256"], "wsl_cert": j["cert_path"],
                                           "wsl_key": j["key_path"]}
                rec.obs("wsl_certs", {k: made[k]["sha256"] for k in ("opener", "opener_wrong") if k in made})

        with rec.step("doors"):
            h = WinDoorProc(ctx, "host-tls", made["host"]["cert"], made["host"]["key"])
            hp = WinDoorProc(ctx, "host-plain")
            wo = WinDoorProc(ctx, "wopener-tls", made["wop"]["cert"], made["wop"]["key"])
            wdoors += [h, hp, wo]
            info = {"host_tls": h.ready, "host_plain": hp.ready, "wopener_tls": wo.ready}
            if wsl_ok and "opener" in made:
                o = WslDoorProc(ctx, "o-tls", f"{WTMP}/o-tls/door-tls.sock", made["opener"]["wsl_cert"],
                                made["opener"]["wsl_key"])
                op = WslDoorProc(ctx, "o-plain", f"{WTMP}/o-plain/door.sock")
                doors += [o, op]
                info.update(opener_tls=o.ready, opener_plain=op.ready)
            rec.obs("doors", info)

        user = ctx.A["name"]
        with rec.step("sessions"):
            if wsl_ok and len(doors) == 2 and h and h.port and hp and hp.port:
                s_tls = L.WslTunnel(ctx.wsl, L.rand_tag("g1-p10tls"), user,
                                    f"-L {WTMP}/l-tls.sock:127.0.0.1:{h.port} -R 127.0.0.1:0:{doors[0].sock}",
                                    ctx.logs)
                s_plain = L.WslTunnel(ctx.wsl, L.rand_tag("g1-p10plain"), user,
                                      f"-L {WTMP}/l-plain.sock:127.0.0.1:{hp.port} -R 127.0.0.1:0:{doors[1].sock}",
                                      ctx.logs)
                sessions += [s_tls, s_plain]
            lp = L.free_port()
            if h and h.port and wo and wo.port:
                s_w2w = L.WinTunnel(ctx.state, L.rand_tag("g1-p10w2w"),
                                    ["-L", f"127.0.0.1:{lp}:127.0.0.1:{h.port}", "-R", f"127.0.0.1:0:127.0.0.1:{wo.port}"],
                                    ctx.logs, verbose=True, extra=["-T"])
                sessions.append(s_w2w)
            info = {}
            r_tls = s_tls.allocated_port(25) if s_tls else None
            r_plain = s_plain.allocated_port(25) if s_plain else None
            r_w = s_w2w.allocated_port(25) if s_w2w else None
            for name, port in (("R_tls", r_tls), ("R_plain", r_plain), ("R_w2w", r_w)):
                pids, rows = C.wait_listen(port, 10) if port else ([], [])
                info[name] = {"port": port, "listener_pids": pids, "rows": rows}
            lp_pids, lp_rows = C.wait_listen(lp, 20) if s_w2w else ([], [])
            info["LP"] = {"port": lp, "listener_pids": lp_pids, "rows": lp_rows,
                          "ssh_exe": {"pid": s_w2w.pid, "birth": s_w2w.birth} if s_w2w else None}
            if s_tls:
                info["wsl_unix_listeners"] = ctx.wsl.run(f"ls -l {WTMP}/l-tls.sock {WTMP}/l-plain.sock 2>&1",
                                                         user="opener", timeout=20)["stdout"][-400:]
            info["sshd_listener_facts"] = C.describe_pids({p for k in ("R_tls", "R_plain", "R_w2w")
                                                           for p in info[k]["listener_pids"]})
            rec.obs("sessions", info)
            rows = [r for k in ("R_tls", "R_plain", "R_w2w") for r in info[k]["rows"]]
            rec.check("R_ports_loopback_only",
                      (all(r.get("laddr") == "127.0.0.1" for r in rows) if rows else None),
                      {"rows": [{k: r.get(k) for k in ("laddr", "lport", "pid", "state")} for r in rows]},
                      "every sshd -R listener is 127.0.0.1:R, none 0.0.0.0:R (product: gateway_ports_refused)")

        def r_owner(name):
            pids = info.get(name, {}).get("listener_pids") or []
            return pids[0] if len(pids) == 1 else None

        # ---- -L from the POSIX opener's Unix socket to the Windows TLS door (PLAN P4 "from POSIX UDS")
        with rec.step("L_posix"):
            if s_tls:
                for flavor in ("sync", "async"):
                    res = wsl_client(ctx, f"L-posix-{flavor}", f"{WTMP}/l-tls.sock", "tls-plan", flavor,
                                     cert=f"{WTMP}/certs/host.cert.pem", wrong=f"{WTMP}/certs/host_wrong.cert.pem",
                                     wrong_runs=WRONG_RUNS if flavor == "sync" else 0, bearer=bearer)
                    rec.obs(f"L_posix_{flavor}", res)
                    rec.check(f"L_posix_uds_tls_{flavor}", runs_ok(res, RUNS, tls=True), summary(res),
                              f"{RUNS}/{RUNS} hello + 1 MiB echo, one connection per run, TLS 1.3, door counts N+1")
                    if flavor == "sync":
                        rec.check("L_posix_uds_wrong_cert", wrong_ok(res), summary(res)["wrong"],
                                  "pinned to another certificate: fails in the handshake, 0 HTTP bytes, no door request")
                res = wsl_client(ctx, "L-posix-plain", f"{WTMP}/l-plain.sock", "plain", "sync", bearer=bearer)
                rec.info("L_posix_uds_plain_comparison", {"runs_ok": runs_ok(res, RUNS, tls=False), **summary(res)})

        # ---- sshd -R port (Windows client, owner rule enforced) to the WSL door-tls.sock
        with rec.step("R_posix"):
            if s_tls and r_tls and not (doors and doors[0].ready):
                # Run 1: the WSL door had died (EADDRINUSE on WSL1, see stream_door.bind), so every -R
                # connection found no listener behind sshd's port. A dead door proves nothing about TLS.
                why = {"why": "the WSL TLS door was not up behind the -R port", "door_ready": doors[0].ready
                       if doors else None}
                for cid in ("R_to_posix_uds_tls_sync", "R_to_posix_uds_tls_async", "R_to_posix_uds_wrong_cert"):
                    rec.check(cid, None, why)
            elif s_tls and r_tls:
                for flavor in ("sync", "async"):
                    res = win_client(f"R-posix-{flavor}", f"127.0.0.1:{r_tls}", "tls-plan", flavor,
                                     cert=made["opener"]["cert"], wrong=made["opener_wrong"]["cert"],
                                     wrong_runs=WRONG_RUNS if flavor == "sync" else 0, bearer=bearer,
                                     owner_pid=r_owner("R_tls"))
                    rec.obs(f"R_posix_{flavor}", res)
                    rec.check(f"R_to_posix_uds_tls_{flavor}", runs_ok(res, RUNS, tls=True, owner=True), summary(res),
                              "owner rule (listener PID) holds on every connection, then 20/20 over TLS 1.3")
                    if flavor == "sync":
                        rec.check("R_to_posix_uds_wrong_cert", wrong_ok(res), summary(res)["wrong"])
                if r_plain:
                    res = win_client("R-posix-plain", f"127.0.0.1:{r_plain}", "plain", "sync", bearer=bearer,
                                     owner_pid=r_owner("R_plain"))
                    rec.info("R_to_posix_uds_plain_comparison",
                             {"runs_ok": runs_ok(res, RUNS, tls=False, owner=True), **summary(res)})

        # ---- Windows <-> Windows: ssh.exe -N -T -v with -L and -R at once (PLAN P9)
        with rec.step("W2W"):
            if s_w2w:
                for leg, target, cert, wrong, owner in (
                        ("L", f"127.0.0.1:{lp}", made["host"]["cert"], made["host_wrong"]["cert"],
                         lp_pids[0] if len(lp_pids) == 1 else None),
                        ("R", f"127.0.0.1:{r_w}", made["wop"]["cert"], made["wop_wrong"]["cert"], r_owner("R_w2w"))):
                    for flavor in ("sync", "async"):
                        res = win_client(f"W2W-{leg}-{flavor}", target, "tls-plan", flavor, cert=cert, wrong=wrong,
                                         wrong_runs=WRONG_RUNS if flavor == "sync" else 0, bearer=bearer,
                                         owner_pid=owner)
                        rec.obs(f"W2W_{leg}_{flavor}", res)
                        rec.check(f"W2W_{leg}_tls_{flavor}", runs_ok(res, RUNS, tls=True, owner=True), summary(res),
                                  ("-L: the LP listener and the server-side row are ssh.exe's" if leg == "L" else
                                   "-R: the R listener and the server-side row are sshd's") + "; 20/20 TLS 1.3")
                        if flavor == "sync":
                            rec.check(f"W2W_{leg}_wrong_cert", wrong_ok(res), summary(res)["wrong"])
                rec.obs("W2W_ssh_exe_owner_vs_announcer", {"LP_listener_pids": lp_pids, "ssh_exe_pid": s_w2w.pid,
                                                           "same": lp_pids == [s_w2w.pid]})
                p1, o1 = win_client_popen("W2W-both-L", f"127.0.0.1:{lp}", "tls-plan", "sync", runs=10,
                                          cert=made["host"]["cert"], wrong_runs=0, bearer=bearer,
                                          owner_pid=lp_pids[0] if len(lp_pids) == 1 else None)
                p2, o2 = win_client_popen("W2W-both-R", f"127.0.0.1:{r_w}", "tls-plan", "sync", runs=10,
                                          cert=made["wop"]["cert"], wrong_runs=0, bearer=bearer,
                                          owner_pid=r_owner("R_w2w"))
                for p in (p1, p2):
                    try:
                        p.wait(240)
                    except subprocess.TimeoutExpired:
                        p.kill()
                a, b = L.read_json(o1, {}) or {}, L.read_json(o2, {}) or {}
                rec.check("W2W_both_legs_concurrent", runs_ok(a, 10, tls=True, owner=True) and
                          runs_ok(b, 10, tls=True, owner=True), {"L": summary(a), "R": summary(b)},
                          "both legs of one ssh.exe session carry TLS 1.3 traffic at the same time (10/10 each)")
                rec.info("W2W_forward_audit_lines", forward_lines(s_w2w.text()),
                         "the exact ssh.exe -v lines a ForwardAudit parser would see (PLAN P9)")
            if s_tls:
                rec.info("posix_forward_audit_lines", forward_lines(s_tls.log_text()))

        # ---- PLAN P4: the door closes and account C takes its old port; the opener's -L now reaches C
        with rec.step("old_door_port"):
            if (s_tls or s_w2w) and h and h.port:
                out = {"tls": {}, "plain_control": {}}
                old = h.port
                out["host_door_kill"] = h.kill()
                out["listener_gone_ms"] = C.wait_no_listen(old, 20)
                run, ready, binds = squat(ctx, "127.0.0.1", old, ("plain", "reuseaddr"))
                out["C_binds"] = binds
                if run is not None:
                    if s_tls:
                        out["tls"]["wsl_opener"] = summary(wsl_client(
                            ctx, "old-port-wsl", f"{WTMP}/l-tls.sock", "tls-plan", "sync", runs=0,
                            cert=f"{WTMP}/certs/host.cert.pem", wrong=f"{WTMP}/certs/host.cert.pem", wrong_runs=2,
                            bearer=bearer))
                    if s_w2w:
                        out["tls"]["win_opener"] = summary(win_client(
                            "old-port-win", f"127.0.0.1:{lp}", "tls-plan", "sync", runs=0, cert=made["host"]["cert"],
                            wrong=made["host"]["cert"], wrong_runs=2, bearer=bearer))
                    result = run.stop()
                    out["C_received"] = squat_entries(result, C.BEARER_PREFIX)
                # positive control: the same with the plaintext door shows the bearer to C
                if s_plain and hp and hp.port:
                    out["plain_door_kill"] = hp.kill()
                    C.wait_no_listen(hp.port, 20)
                    run2, _ready2, binds2 = squat(ctx, "127.0.0.1", hp.port, ("plain", "reuseaddr"))
                    out["plain_control"]["C_binds"] = binds2
                    if run2 is not None:
                        out["plain_control"]["client"] = summary(wsl_client(
                            ctx, "old-port-plain", f"{WTMP}/l-plain.sock", "plain", "sync", runs=2, bearer=bearer))
                        out["plain_control"]["C_received"] = squat_entries(run2.stop(), C.BEARER_PREFIX)
                rec.obs("old_door_port", out)
                tls_attempts = [w for side in out["tls"].values() for w in side.get("wrong") or []]
                received = out.get("C_received") or []
                control = out["plain_control"].get("C_received") or []
                control_ok = any(e["bearer_seen"] for e in control)
                tls_ok = (bool(tls_attempts) and all(w["http_bytes_written"] == 0 and "tls-handshake" in w["failed_in"]
                                                      for w in tls_attempts)
                          and bool(received) and not any(e["bearer_seen"] or e["http_method_seen"] for e in received)
                          and all(e["tls_record"] for e in received))
                rec.check("old_door_port_taken_by_C", (tls_ok if control_ok else None) if received or tls_attempts
                          else None,
                          {"C_binds": out["C_binds"], "C_connections": len(received), "tls_attempts": tls_attempts,
                           "C_saw": received[:4], "plain_control_bearer_seen": control_ok},
                          "C's listener on the old door port receives only a TLS ClientHello, the opener fails in the "
                          "handshake with 0 HTTP bytes; the plaintext control shows the instrument would see a leak")

        # ---- PLAN P3: C relays a connection to the real R listener; TLS leaves C nothing but ciphertext
        with rec.step("relay"):
            if s_tls and r_tls:
                out = {}
                pport = L.free_port()
                run, ready, binds = squat(ctx, "127.0.0.1", pport, ("plain",), relay_to=f"127.0.0.1:{r_tls}",
                                          marker=C.BEARER_PREFIX)
                out["C_relay_bind"] = binds
                if run is not None:
                    tls_res = win_client("relay-tls", f"127.0.0.1:{pport}", "tls-plan", "sync", runs=3,
                                         cert=made["opener"]["cert"], wrong_runs=0, bearer=bearer)
                    enforced = win_client("relay-enforced", f"127.0.0.1:{pport}", "tls-plan", "sync", runs=2,
                                          cert=made["opener"]["cert"], wrong_runs=0, bearer=bearer,
                                          owner_pid=r_owner("R_tls"))
                    out["tls_client"] = summary(tls_res)
                    out["enforced_client"] = {"counts": enforced.get("counts"), "errors": enforced.get("errors"),
                                              "first_conn": ((enforced.get("runs") or [{}])[0] or {}).get("owner")}
                    out["C_relay_entries"] = squat_entries(run.stop(), C.BEARER_PREFIX)
                if r_plain:
                    run2, _r2, binds2 = squat(ctx, "127.0.0.1", L.free_port(), ("plain",),
                                              relay_to=f"127.0.0.1:{r_plain}", marker=C.BEARER_PREFIX)
                    if run2 is not None:
                        port2 = _r2.get("port")
                        out["plain_control_client"] = summary(win_client("relay-plain", f"127.0.0.1:{port2}", "plain",
                                                                         "sync", runs=2, bearer=bearer))
                        out["plain_control_entries"] = squat_entries(run2.stop(), C.BEARER_PREFIX)
                rec.obs("relay", out)
                entries = [e for e in out.get("C_relay_entries") or [] if e.get("relay")]
                tls_entries = entries
                control_seen = any((e.get("relay") or {}).get("bearer_seen")
                                   for e in out.get("plain_control_entries") or [])
                big = [e for e in tls_entries if ((e.get("relay") or {}).get("up_bytes") or 0) > MIB * (1 << 20)]
                verdict = None
                if control_seen and tls_entries:
                    verdict = bool(big) and not any((e.get("relay") or {}).get("bearer_seen") for e in tls_entries)
                rec.check("relay_by_C_sees_no_http_byte", verdict,
                          {"tls_runs_ok": (out.get("tls_client") or {}).get("counts"),
                           "relayed_connections": len(tls_entries), "relayed_over_1MiB": len(big),
                           "bearer_seen_in_tls": any((e.get("relay") or {}).get("bearer_seen") for e in tls_entries),
                           "plain_control_bearer_seen": control_seen},
                          "a transparent relay carries the 1 MiB TLS exchange but never sees the bearer; the plaintext "
                          "control shows it would")
                enforced_counts = (out.get("enforced_client") or {}).get("counts") or {}
                rec.check("owner_rule_refuses_relay_port",
                          (enforced_counts.get("runs_ok") == 0 and enforced_counts.get("errors") == 2)
                          if out.get("enforced_client") else None, out.get("enforced_client"),
                          "with the product's owner rule the client refuses C's port before TLS (0 bytes sent)")
    finally:
        for s in sessions:
            with contextlib.suppress(Exception):
                s.kill()
        for d in doors:
            with contextlib.suppress(Exception):
                d.kill()
        for d in wdoors:
            with contextlib.suppress(Exception):
                if d.proc.poll() is None:
                    d.kill()
        if ctx.wsl:
            with contextlib.suppress(Exception):
                ctx.wsl.run(f"rm -rf {WTMP}", user="opener", timeout=30)


PROBES = {
    "P10": ("Letters stream through real SSH forwards: pinned TLS 1.3 per PLAN §2.1, plaintext comparison",
            "Through the POSIX opener's Unix-socket -L, sshd's -R ports and one Windows ssh.exe session holding -L and "
            "-R at once, httpx sync and async complete 20/20 hello + 1 MiB echo runs over TLS 1.3 with the planned "
            "client context; wrong certificates fail in the handshake with 0 HTTP bytes; C on the old door port gets "
            "only a ClientHello; a relay by C sees no bearer; the owner rule refuses C's port before TLS.",
            p10),
}
