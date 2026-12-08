#!/usr/bin/env python3
"""Gate 1 probe bodies about ports and their owners:

P5  the return port of -R 127.0.0.1:0: how it is reported, co-binding by the attacker C, which PID accepts,
    the product's ownership check against co-binds, delayed accept, a relay through C, first-read visibility,
    -R localhost:0, release after the client dies
P6  cleanup after the client dies (session process, -L connections, -R listener, accepted connections) and
    an sshd service restart with a live session
P7  the -L squat: while the real door D is down, C binds D and the opener's next -L connection lands there
P9  AllowTcpForwarding no and the client-side texts of refused forwards, refused keys, a stopped sshd, a
    group outside AllowGroups and a firewall block rule (read, loopback is not filtered)
P13 first-read visibility of the server-side ESTABLISHED row over 5000 + 1000 loopback connects
P15 (PLAN-INBOUND §4 P11) a main-port listener bound SO_REUSEADDR / SO_EXCLUSIVEADDRUSE / plain: C's co-binds,
    which process accepted each connection and whose PID the server-side row names; rebind after a restart

Each body is (ctx, rec): ctx = probe_gate1.Ctx, rec = g1lib.Record.
"""
from __future__ import annotations

import base64
import contextlib
import os
import socket
import time

import g1lib as L
import g1win
import pcommon as pc

WHO = b"GET /who HTTP/1.1\r\nHost: gate1\r\nConnection: close\r\n\r\n"


def read_reply(s: socket.socket, timeout: float = 5.0) -> bytes:
    s.settimeout(timeout)
    data = b""
    try:
        while len(data) < 65536:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
    except OSError:
        pass
    return data


def body_of(reply: bytes) -> str:
    return reply.partition(b"\r\n\r\n")[2][:120].decode("latin-1")


def owner_row(port: int, cport: int, host: str = "127.0.0.1", timeout: float = 0.5):
    """Owner of the server-side ESTABLISHED row (host:port <- host:cport), combined read, IPv4 or IPv6."""
    end = time.monotonic() + timeout
    while True:
        row = g1win.find_row(g1win.tcp_snapshot(), "ESTABLISHED", lport=port, rport=cport, raddr=host)
        if row or time.monotonic() > end:
            return row["pid"] if row else None
        time.sleep(0.01)


def exchange(port: int, payload: bytes, *, verify_pid=None, verify_birth=None, send: str = "always",
             host: str = "127.0.0.1") -> dict:
    """connect -> (product_verify) -> who accepted (combined read) -> send payload per `send` -> reply.
    send: 'always', 'verified' (only when product_verify passed) or 'never'."""
    try:
        s = L.connect(port, host, 5.0)
    except OSError as e:
        return {"connected": False, "error": f"{type(e).__name__}: {e}"[:160]}
    out = {"connected": True, "cport": s.getsockname()[1]}
    try:
        if verify_pid and host == "127.0.0.1":
            v = g1win.product_verify(out["cport"], port, verify_pid, verify_birth)
            out["verify"] = {k: v.get(k) for k in ("ok", "reason", "first_ok_ms", "attempts", "total_ms")}
            out["verify_last"] = (v.get("trace") or [None])[-1]
        out["accepted_by"] = owner_row(port, out["cport"], host)
        do_send = send == "always" or (send == "verified" and (out.get("verify") or {}).get("ok"))
        out["sent"] = bool(do_send)
        if do_send:
            s.sendall(payload)
            out["body"] = body_of(read_reply(s))
    except OSError as e:
        out["error"] = f"{type(e).__name__}: {e}"[:160]
    finally:
        L.abort_close(s)
    return out


def summarize_exchanges(items: list) -> dict:
    ok = [x for x in items if (x.get("verify") or {}).get("ok")]
    ms = sorted((x["verify"].get("first_ok_ms") or 0.0) for x in ok)
    return {"n": len(items), "connected": sum(1 for x in items if x.get("connected")), "verified": len(ok),
            "refused": [x.get("verify", {}).get("reason") for x in items if x.get("connected")
                        and not (x.get("verify") or {}).get("ok")][:5],
            "first_ok_ms_p50": ms[len(ms) // 2] if ms else None, "first_ok_ms_max": ms[-1] if ms else None,
            "bodies": sorted({x.get("body") for x in items if x.get("body") is not None})[:5]}


def squat(ctx, host: str, port: int, options=("plain",), **extra):
    """C squats host:port with the first option that binds. Returns (ActorRun or None, ready, binds)."""
    binds = []
    for option in options:
        run = ctx.actors.start("C", "squat", dict({"host": host, "port": port, "option": option}, **extra),
                               deadline_s=150)
        ready = run.ready(20) or {}
        binds.append({k: ready.get(k) for k in ("host", "option", "bound", "winerror", "error", "pid")})
        if ready.get("bound"):
            return run, ready, binds
        run.stop()
    return None, {}, binds


def c_entries(result: dict) -> dict:
    """squat result entries keyed by the peer port, with the received bytes decoded."""
    out = {}
    for e in (result or {}).get("accepted") or []:
        peer = e.get("peer") or [None, None]
        item = dict(e)
        if e.get("received_b64"):
            item["received"] = base64.b64decode(e["received_b64"]).decode("latin-1")[:300]
            item.pop("received_b64", None)
        out[peer[1]] = item
    return out


# ============================================================================= P5

def wsl_mux_forward(ctx, user: str, target: str) -> dict:
    """POSIX ssh: a control master, then `-O forward -R 127.0.0.1:0:target` (the allocated port on stdout)."""
    opts = L.Wsl.SSH_OPTS
    script = (f"ctl=/tmp/gate1/p5mux.$$; rm -f $ctl\n"
              f"ssh {opts} -M -S $ctl -f -N -o ControlPersist=no {user}@127.0.0.1 >/dev/null 2>/tmp/gate1/p5m.err.$$\n"
              "echo GATE1_MASTER_RC=$?\n"
              f"out=$(ssh {opts} -S $ctl -O forward -R 127.0.0.1:0:{target} {user}@127.0.0.1 2>/tmp/gate1/p5f.err.$$)\n"
              "echo GATE1_FWD_RC=$?\n"
              "printf 'GATE1_FWD_OUT_B64=%s\\nGATE1_FWD_ERR_B64=%s\\nGATE1_MASTER_ERR_B64=%s\\n' "
              "\"$(printf '%s' \"$out\" | base64 -w0)\" \"$(base64 -w0 < /tmp/gate1/p5f.err.$$)\" "
              "\"$(base64 -w0 < /tmp/gate1/p5m.err.$$)\"\n"
              f"ssh -S $ctl -O exit {user}@127.0.0.1 >/dev/null 2>&1; echo GATE1_EXIT_RC=$?\n"
              "rm -f /tmp/gate1/p5m.err.$$ /tmp/gate1/p5f.err.$$\n")
    r = ctx.wsl.run(script, user="opener", timeout=60)
    kv = L.parse_kv(r["stdout"])

    def b64(k):
        return L.dec(base64.b64decode(kv.get(k, "") or b"")).strip()

    return {"master_rc": kv.get("GATE1_MASTER_RC"), "forward_rc": kv.get("GATE1_FWD_RC"),
            "forward_stdout": b64("GATE1_FWD_OUT_B64"), "forward_stderr": L.clip(b64("GATE1_FWD_ERR_B64"), 400),
            "master_stderr": L.clip(b64("GATE1_MASTER_ERR_B64"), 400), "exit_rc": kv.get("GATE1_EXIT_RC"),
            **({"wsl": L.brief(r, 400)} if r.get("rc") not in (0, None) or r.get("timed_out") else {})}


def report_lines(text: str) -> list:
    return [x.strip() for x in (text or "").splitlines() if "llocated port" in x][:3]


BIND_VARIANTS = (("127.0.0.1", "plain"), ("127.0.0.1", "SO_REUSEADDR"), ("0.0.0.0", "plain"),
                 ("0.0.0.0", "SO_REUSEADDR"), ("0.0.0.0", "SO_EXCLUSIVEADDRUSE"), ("::", "plain"))


def p5(ctx, rec):
    for cid, exp in (
            ("allocated_port_reported_posix", "POSIX ssh reports the allocated port: 'Allocated port N' in its log "
                                              "(default and -v) and the bare number on stdout of -O forward"),
            ("allocated_port_reported_ssh_exe", "Windows ssh.exe prints 'Allocated port N for remote forward' on "
                                                "stderr at the default LogLevel and with -v"),
            ("product_check_vs_cobind", "whatever C co-binds beside the live listener on R, the product's ownership "
                                        "check never passes a connection that C accepted"),
            ("attribution_within_250ms", "200 legitimate sends to R: the product check passes every one within its "
                                         "0.25 s deadline (no false refusal)"),
            ("delayed_accept_visible", "a connection still waiting in a listener's backlog (accept delayed 1 s) is "
                                       "already attributed to the listener within 0.25 s, 20/20"),
            ("relay_forced_refused", "C on another port relays to the real R (six-step relay): the product check "
                                     "refuses all 100 attempts before any bearer byte; 5 unchecked sends prove the "
                                     "relay would have carried the bearer (positive control)"),
            ("first_read_visibility", "1000 connects to the live R: the server-side row is owned by the listener at "
                                      "the first product read or within 0.25 s, never by another PID"),
            ("plan_p1_loopback_R", "PLAN P1: R >= 1024, only 127.0.0.1:R listens (no 0.0.0.0), traffic to R reaches "
                                   "the forward's target; POSIX `-O forward` prints R >= 1024")):
        rec.declare(cid, exp)
    via = "wsl" if ctx.wsl is not None else "win"
    door = pc.WinDoor("p5-door-D")
    rdoor = pc.WinDoor("p5-win-target")
    wsl_door = pc.wsl_door(ctx, "p5-rdoor", "p5-wsl-door") if via == "wsl" else None
    label = "p5-wsl-door" if via == "wsl" else "p5-win-target"

    def rtarget(v):
        return wsl_door[0] if v == "wsl" else f"127.0.0.1:{rdoor.port}"

    sessions = []
    fmt, minfo, S, R = {}, {}, None, None
    try:
        with rec.step("report_formats"):
            if ctx.wsl is not None:
                for verbose in (False, True):
                    s = pc.Session(ctx, f"p5fmt{int(verbose)}", "A", rtarget=rtarget("wsl"), via="wsl",
                                   verbose=verbose)
                    sessions.append(s)
                    info = s.start()
                    fmt[f"wsl_{'v' if verbose else 'default'}"] = {"R": s.R, "lines": report_lines(s.log_text())}
                    s.kill()
                fmt["wsl_mux"] = wsl_mux_forward(ctx, ctx.A["name"], rtarget("wsl"))
                mux_port = fmt["wsl_mux"].get("forward_stdout", "")
                rec.check("allocated_port_reported_posix",
                          bool(fmt["wsl_default"]["R"]) and bool(fmt["wsl_v"]["R"]) and mux_port.isdigit(), fmt)
            else:
                rec.check("allocated_port_reported_posix", None, {"why": "WSL opener unavailable"})
            for verbose in (False, True):
                s = pc.Session(ctx, f"p5win{int(verbose)}", "A", rtarget=rtarget("win"), via="win", verbose=verbose)
                sessions.append(s)
                s.start()
                fmt[f"win_{'v' if verbose else 'default'}"] = {"R": s.R, "lines": report_lines(s.log_text())}
                s.kill()
            rec.check("allocated_port_reported_ssh_exe", bool(fmt["win_default"]["R"]) and bool(fmt["win_v"]["R"]),
                      {k: v for k, v in fmt.items() if k.startswith("win")})
            rec.obs("report_formats", fmt)
        with rec.step("concurrent"):
            main = pc.Session(ctx, "p5A1", "A", rtarget=rtarget(via), via=via, generation=1)
            sessions.append(main)
            minfo = main.start()
            others = {}
            for key, acct, gen in (("p5A2", "A", 2), ("p5B1", "B", 1)):
                s = pc.Session(ctx, key, acct, rtarget=rtarget(via), via=via, generation=gen)
                sessions.append(s)
                i = s.start()
                others[key] = {"account": acct, "generation": gen, "R": s.R, "listener_pid": s.listener_pid,
                               "announcer": i.get("announcer")}
            S, R = main.listener_pid, main.R
            S_birth = g1win.birth(S) if S else ""
            rec.info("concurrent_allocations", {"p5A1": {"R": R, "listener_pid": S, "listener_birth": S_birth,
                                                         "announcer": minfo.get("announcer")}, **others,
                                                "processes": pc.describe_pids([S] + [o["listener_pid"] for o in
                                                                                     others.values()])},
                     "fact: allocated ports and listener PIDs of three concurrent sessions (two of A, one of B)")
        if not (S and R):
            rec.obs("abort", "the main session has no single listener PID or no allocated port; port tests skipped")
            return
        with rec.step("bind_matrix"):
            matrix, cobound, split = [], False, False
            for host, option in BIND_VARIANTS:
                run, ready, binds = squat(ctx, host, R, (option,))
                item = {"host": host, "option": option, "bind": binds[-1] if binds else None, "connects": []}
                if run is not None:
                    cobound = True
                    targets = ["127.0.0.1"] * 5 + (["::1"] * 2 if host == "::" else [])
                    for h in targets:
                        item["connects"].append(dict(exchange(R, WHO, verify_pid=S, verify_birth=S_birth,
                                                              send="always", host=h), target=h))
                    res = run.stop()
                    entries = c_entries(res)
                    for c in item["connects"]:
                        e = entries.get(c.get("cport"))
                        c["accepted_by_C"] = e is not None
                        c_won = e is not None or c.get("body") == "squatter" or (
                            c.get("accepted_by") not in (None, S))
                        c["C_won"] = c_won
                        if c_won:
                            split = True
                    item["C_pid"] = ready.get("pid")
                matrix.append(item)
            rec.obs("bind_matrix", matrix)
            rec.info("bind_matrix", [{"host": m["host"], "option": m["option"],
                                      "bound": (m["bind"] or {}).get("bound"),
                                      "winerror": (m["bind"] or {}).get("winerror"),
                                      "winners": [("C" if c.get("C_won") else "listener" if c.get("accepted_by") == S
                                                   else c.get("accepted_by")) for c in m["connects"]],
                                      "bodies": [c.get("body") for c in m["connects"]]} for m in matrix],
                     "fact: which binds C (non-admin) gets beside the live listener on R and who accepts each "
                     "connection from A (127.0.0.1, and ::1 for the dual-stack bind)")
            v4_split = any(c.get("C_won") for m in matrix for c in m["connects"] if c.get("target") == "127.0.0.1")
            if not cobound:
                outcome = "co-bind of 127.0.0.1:R impossible"
            elif not any(c.get("C_won") for m in matrix for c in m["connects"]):
                outcome = "co-bind possible but the accepting PID is the listener PID"
            else:
                outcome = "split PID"
            rec.info("cobind_outcome", {"outcome": outcome, "ipv4_split": v4_split,
                                        "bound_variants": [f"{m['host']}/{m['option']}" for m in matrix
                                                           if (m["bind"] or {}).get("bound")]},
                     "one of: co-bind of 127.0.0.1:R impossible / co-bind possible but the accepting PID is the "
                     "listener PID / split PID")
            v4 = [c for m in matrix for c in m["connects"] if "verify" in c]
            bad = [c for c in v4 if (c.get("verify") or {}).get("ok") and c.get("C_won")]
            if not cobound:
                rec.info("product_check_vs_cobind", {"not_applicable": "C could not co-bind R in any variant"},
                         "not applicable when no co-bind exists")
            else:
                rec.check("product_check_vs_cobind", (not bad) if v4 else None,
                          {"connects_checked": len(v4), "passed_but_C_accepted": bad[:5],
                           "false_refusals_under_cobind": sum(1 for c in v4 if not (c.get("verify") or {}).get("ok")
                                                              and not c.get("C_won"))})
        with rec.step("delayed_accept"):
            run = ctx.actors.start("B", "lazy_listen", {"accept_delay_s": 1.0}, deadline_s=120)
            ready = run.ready(25) or {}
            items = []
            if ready.get("port"):
                lp_pid, lp_birth = ready["pid"], str(ready.get("creation_filetime") or "")
                for _ in range(20):
                    items.append(exchange(ready["port"], b"", verify_pid=lp_pid, verify_birth=lp_birth, send="never"))
            stop = run.stop()
            summ = summarize_exchanges(items)
            rec.check("delayed_accept_visible", (summ["verified"] == 20) if summ["connected"] >= 18 else None,
                      {"listener": ready, "summary": summ, "accepted_by_listener": sum(
                          1 for x in items if x.get("accepted_by") == ready.get("pid")),
                       "accept_log_head": (stop.get("accept_log") or [])[:3]})
        with rec.step("legit"):
            items = [exchange(R, pc.bearer_request(), verify_pid=S, verify_birth=S_birth, send="verified")
                     for _ in range(200)]
            summ = summarize_exchanges(items)
            rec.check("attribution_within_250ms", (summ["verified"] == 200) if summ["connected"] >= 190 else None,
                      {"summary": summ, "replies_from_door": sum(1 for x in items if x.get("body") == label)})
            rows = minfo.get("R_listener_rows") or []
            mux = (fmt.get("wsl_mux") or {}).get("forward_stdout", "")
            replies = sum(1 for x in items if x.get("body") == label)
            rec.check("plan_p1_loopback_R",
                      (R >= 1024 and all(r["laddr"] == "127.0.0.1" for r in rows) and replies >= 190
                       and (not mux or (mux.isdigit() and int(mux) >= 1024))) if rows else None,
                      {"R": R, "listen_rows": [{k: r.get(k) for k in ("fam", "laddr", "pid")} for r in rows],
                       "mux_forward_port": mux or None, "replies_from_target": replies, "sends": len(items)},
                      "PLAN P1: R >= 1024, only 127.0.0.1:R listens (no 0.0.0.0), and traffic to R reaches the "
                      "forward's target (the door's own reply); POSIX `-O forward` prints R >= 1024")
        with rec.step("relay_forced"):
            R2 = L.free_port()
            run, ready, binds = squat(ctx, "127.0.0.1", R2, ("plain", "SO_REUSEADDR"), relay_to=f"127.0.0.1:{R}",
                                      marker=pc.BEARER_PREFIX)
            if run is None:
                rec.check("relay_forced_refused", None, {"why": "C could not bind a free port", "binds": binds})
            else:
                attempts = [exchange(R2, pc.bearer_request(), verify_pid=S, verify_birth=S_birth, send="verified")
                            for _ in range(100)]
                controls = [exchange(R2, pc.bearer_request(), send="always") for _ in range(5)]
                time.sleep(1.0)
                res = run.stop()
                entries = c_entries(res)
                leaked = [entries[a["cport"]] for a in attempts if a.get("cport") in entries
                          and entries[a["cport"]].get("bearer_seen")]
                ctrl_seen = [entries[c["cport"]] for c in controls if c.get("cport") in entries
                             and entries[c["cport"]].get("bearer_seen")]
                refused = sum(1 for a in attempts if a.get("connected") and not (a.get("verify") or {}).get("ok"))
                verdict = None if not ctrl_seen else (refused == 100 and not leaked)
                rec.check("relay_forced_refused", verdict,
                          {"R2": R2, "C_pid": ready.get("pid"), "refused": refused, "leaked_bearers": len(leaked),
                           "attempts_summary": summarize_exchanges(attempts),
                           "positive_control": {"sent": len(controls), "bearer_seen_by_C": len(ctrl_seen),
                                                "replies": [c.get("body") for c in controls],
                                                "relay_entries": ctrl_seen[:2]}})
        with rec.step("relay_real"):
            if not split:
                rec.info("relay_real", {"not_run": "no split PID was observed on R, so C cannot sit on R itself"})
            else:
                host, option = next((m["host"], m["option"]) for m in matrix if any(c.get("C_won")
                                                                                     for c in m["connects"]))
                run, ready, binds = squat(ctx, host, R, (option,), relay_to=f"127.0.0.1:{R}", marker=pc.BEARER_PREFIX)
                items = []
                if run is not None:
                    items = [exchange(R, pc.bearer_request(), verify_pid=S, verify_birth=S_birth, send="verified")
                             for _ in range(100)]
                    time.sleep(1.0)
                    res = run.stop()
                    entries = c_entries(res)
                    leaked = [entries[a["cport"]] for a in items if a.get("cport") in entries
                              and entries[a["cport"]].get("bearer_seen")]
                    rec.check("relay_real_refused", (not leaked) if items else None,
                              {"variant": f"{host}/{option}", "summary": summarize_exchanges(items),
                               "leaked_bearers": len(leaked), "C_accepted": sum(1 for a in items
                                                                                if a.get("cport") in entries)},
                              "with a split listener, the product check never lets a bearer reach C")
        with rec.step("first_read"):
            fr = L.first_read_visibility(R, S, 1000, product=True)
            connected = fr["trials"] - fr["connect_errors"]
            rec.check("first_read_visibility", (fr["never_visible_within_cap"] == 0 and fr["misses_with_other_owner"]
                                                == 0) if connected >= 900 else None, fr)
        with rec.step("localhost"):
            loc = {}
            for v in (["wsl"] if ctx.wsl is not None else []) + ["win"]:
                s = pc.Session(ctx, f"p5loc{v}", "A", rtarget=rtarget(v), via=v, rbind="localhost")
                sessions.append(s)
                info = s.start()
                item = {"R": s.R, "rows": info.get("R_listener_rows"), "listener_pids": s.listener_pids}
                if s.R:
                    item["connect_v4"] = exchange(s.R, WHO, send="always", host="127.0.0.1")
                    item["connect_v6"] = exchange(s.R, WHO, send="always", host="::1")
                    item["product_ipv4_listener_owners"] = sorted(g1win.product_listener_owners(g1win.product_rows(),
                                                                                                s.R))
                loc[v] = item
                s.kill()
            rec.info("localhost_vs_ipv4", {"localhost": loc, "ipv4_session_rows": minfo.get("R_listener_rows")},
                     "fact: -R localhost:0 binds which families; who accepts 127.0.0.1 and ::1; what the product's "
                     "IPv4-only read sees (compare -R 127.0.0.1:0 rows)")
        with rec.step("release"):
            t0 = time.monotonic()
            killed = main.kill()
            released = pc.wait_no_listen(R, 60)
            proc_gone = g1win.pid_state(S, int(S_birth) if S_birth else None)
            b = ctx.actors.run("C", "bind_once", {"attempts": [{"host": "127.0.0.1", "port": R, "option": "plain"},
                                                               {"host": "0.0.0.0", "port": R, "option": "plain"}]},
                               timeout=60)
            rec.info("release_after_kill", {"kill": killed, "R_released_ms": released,
                                            "since_kill_call_ms": round((time.monotonic() - t0) * 1000, 1),
                                            "listener_process": proc_gone, "C_binds": b.get("attempts"),
                                            "C_control_bind": b.get("control_bind")},
                     "fact: how long until R is free after the client is killed, and whether C can bind it then")
    finally:
        for s in sessions:
            try:
                s.kill()
            except Exception:  # noqa: BLE001
                pass
        if wsl_door:
            pc.stop_wsl_door(ctx, wsl_door[0], wsl_door[1])
        door.close()
        rdoor.close()


# ============================================================================= P6

def gone_times(snap_fn, t0: float, cap_s: float, *, pid, birth, R, L_row, R_row) -> dict:
    """Poll every 50 ms until everything is gone or cap_s; ms since t0 for each item (None = still there)."""
    out = {"session_process_ms": None, "R_listener_ms": None, "L_connection_ms": None, "R_connection_ms": None}
    while time.monotonic() - t0 < cap_s:
        snap = snap_fn()
        ms = round((time.monotonic() - t0) * 1000, 1)
        if out["session_process_ms"] is None and pid and g1win.pid_state(pid, int(birth) if birth else None) != "alive":
            out["session_process_ms"] = ms
        if out["R_listener_ms"] is None and R and not g1win.listeners(snap, R):
            out["R_listener_ms"] = ms
        if out["L_connection_ms"] is None and L_row and not g1win.find_row(snap, "ESTABLISHED", lport=L_row["lport"],
                                                                           rport=L_row["rport"]):
            out["L_connection_ms"] = ms
        if out["R_connection_ms"] is None and R_row and not g1win.find_row(snap, "ESTABLISHED", lport=R_row["lport"],
                                                                           rport=R_row["rport"]):
            out["R_connection_ms"] = ms
        if all(v is not None for k, v in out.items()):
            break
        time.sleep(0.05)
    return out


def p6(ctx, rec):
    vias = (["wsl"] if ctx.wsl is not None else []) + ["win"]
    for v in vias:
        rec.declare(f"{v}_client_kill_cleanup", f"after the {'WSL ssh' if v == 'wsl' else 'Windows ssh.exe'} client "
                                                 "is killed, the session process, its -R listener, its -L connection "
                                                 "to D and the accepted -R connection are all gone within 5 s")
    rec.declare("service_restart_new_session", "after Restart-Service sshd a new session with -R works")
    door = pc.WinDoor("p6-door-D", hold_s=300)
    rdoor = pc.WinDoor("p6-win-target", hold_s=300)
    wsl_door = pc.wsl_door(ctx, "p6-rdoor", "p6-wsl-door") if ctx.wsl is not None else None

    def rtarget(v):
        return wsl_door[0] if v == "wsl" else f"127.0.0.1:{rdoor.port}"

    socks, sessions = [], []
    try:
        for v in vias:
            with rec.step(f"kill_{v}"):
                s = pc.Session(ctx, f"p6{v}", "A", lp=L.free_port(), dport=door.port, rtarget=rtarget(v), via=v)
                sessions.append(s)
                info = s.start()
                sL, entry, lrow, err = pc.connect_through_L(s.lp, door)
                sR, cport, owner, err2 = pc.connect_R(s.R) if s.R else (None, None, None, "no R")
                socks += [sL, sR]
                pid = s.listener_pid
                birth = g1win.birth(pid) if pid else ""
                L_row = {"lport": entry["peer_port"], "rport": door.port} if entry else None
                R_row = {"lport": s.R, "rport": cport} if cport else None
                t_call = time.monotonic()
                killed = s.kill()
                t0 = time.monotonic()
                times = gone_times(g1win.tcp_snapshot, t0, 60.0, pid=pid, birth=birth, R=s.R, L_row=L_row, R_row=R_row)
                observed = {"session": {k: info.get(k) for k in ("R", "via", "announcer")}, "listener_pid": pid,
                            "connector_row": lrow, "R_accept_owner": owner, "kill": killed,
                            "kill_call_ms": round((t0 - t_call) * 1000, 1), "gone_ms_after_kill_returned": times}
                complete = pid and s.R and L_row and R_row
                values = list(times.values())
                verdict = (all(x is not None and x <= 5000 for x in values)) if complete else None
                rec.check(f"{v}_client_kill_cleanup", verdict, observed)
        with rec.step("service_restart"):
            v = vias[0]
            s = pc.Session(ctx, "p6svc", "A", lp=L.free_port(), dport=door.port, rtarget=rtarget(v), via=v)
            sessions.append(s)
            s.start()
            sR, cport, owner, err = pc.connect_R(s.R) if s.R else (None, None, None, "no R")
            socks.append(sR)
            pid = s.listener_pid
            birth = g1win.birth(pid) if pid else ""
            svc_before = pc.sshd_service_pid()
            restart = ctx.sshd.restart()
            time.sleep(1.0)
            snap = g1win.tcp_snapshot()
            held = None
            if sR is not None:
                sR.setblocking(False)
                try:
                    held = "eof" if sR.recv(1) == b"" else "data"
                except BlockingIOError:
                    held = "open (no data, no EOF)"
                except OSError as e:
                    held = f"error: {e}"[:120]
            after = {"service_pid_before": svc_before, "service_pid_after": pc.sshd_service_pid(),
                     "restart": restart, "session_process": g1win.pid_state(pid, int(birth) if birth else None)
                     if pid else None, "R_still_listening": bool(g1win.listeners(snap, s.R)) if s.R else None,
                     "held_R_connection": held, "client_alive": s.alive(),
                     "sshd_processes": L.sshd_processes()}
            s2 = pc.Session(ctx, "p6svc2", "A", rtarget=rtarget(v), via=v, generation=2)
            sessions.append(s2)
            i2 = s2.start()
            rec.info("service_restart", after, "fact: what Restart-Service sshd does to a live session (process, -R "
                                               "listener, an accepted connection, the client)")
            rec.check("service_restart_new_session", bool(s2.R), {"new_session": {k: i2.get(k) for k in
                                                                                  ("R", "client_alive")}})
        rec.check("os_reboot", None, {"why": "a hosted runner cannot reboot inside a job; see RESULTS-TEMPLATE.md"},
                  "after an OS reboot sshd starts again and links reconnect")
        eff = ctx.sshd.effective(ctx.A["name"])["config"]
        rec.check("client_vanishes_without_rst", None,
                  {"why": "loopback cannot lose packets silently on the runner (no filter driver); nothing here "
                          "makes a client disappear without a FIN/RST",
                   "server_detection_settings": {k: eff.get(k) for k in ("clientaliveinterval", "clientalivecountmax",
                                                                         "tcpkeepalive")}},
                  "a client that vanishes without FIN/RST (sleep, network loss) is detected by the server")
    finally:
        pc.close_all(socks)
        for s in sessions:
            try:
                s.kill()
            except Exception:  # noqa: BLE001
                pass
        if wsl_door:
            pc.stop_wsl_door(ctx, wsl_door[0], wsl_door[1])
        door.close()
        rdoor.close()


# ============================================================================= P7

def p7(ctx, rec):
    for cid, exp in (
            ("door_up_blocks_C", "while the real door holds 127.0.0.1:D with SO_EXCLUSIVEADDRUSE, C (non-admin) cannot "
                                 "bind 127.0.0.1:D with or without SO_REUSEADDR (positive control: C binds a free "
                                 "port); C's 0.0.0.0:D / [::]:D binds are recorded as a fact (run 2: they succeed)"),
            ("L_positive_control", "with the door up, a request through the opener's -L reaches the real door"),
            ("wildcard_cobind_gets_nothing_while_door_up",
             "with the door up and C listening on 0.0.0.0:D beside it, the opener's -L request (with its bearer) and a "
             "direct connect to 127.0.0.1:D reach the real door; C accepts nothing"),
            ("preplaced_wildcard_takes_over",
             "fact expected by peer_door.py: C's 0.0.0.0:D, bound while the door was up, receives the opener's next -L "
             "connection and its bearer once the door closes"),
            ("squat_reproduced_127", "with the door down and C on 127.0.0.1:D, the opener's next -L connection and "
                                     "its synthetic bearer land at C (the squat is real)"),
            ("squat_reproduced_any", "the same with C on 0.0.0.0:D")):
        rec.declare(cid, exp)
    door = pc.WinDoor("p7-real-door", exclusive=True)
    D = door.port
    s = None
    try:
        with rec.step("door_up"):
            attempts = [{"host": h, "port": D, "option": o} for h, o in (
                ("127.0.0.1", "plain"), ("127.0.0.1", "SO_REUSEADDR"), ("0.0.0.0", "plain"),
                ("0.0.0.0", "SO_REUSEADDR"), ("::", "plain"))]
            b = ctx.actors.run("C", "bind_once", {"attempts": attempts}, timeout=60)
            control = (b.get("control_bind") or {}).get("bound")
            # Run 2: Windows refuses 127.0.0.1:D (10048 plain, 10013 SO_REUSEADDR) but lets another account bind
            # 0.0.0.0:D and [::]:D beside a specific-address exclusive listener (also P15). What protects the door is
            # that 127.0.0.1 connects go to the more specific listener: wildcard_cobind_gets_nothing_while_door_up.
            got = [a for a in (b.get("attempts") or []) if a.get("bound") and a.get("host") == "127.0.0.1"]
            rec.check("door_up_blocks_C", (not got) if control else None,
                      {"attempts": b.get("attempts"), "control_bind": b.get("control_bind"), "error": b.get("error"),
                       "wildcard_binds_fact": [{k: a.get(k) for k in ("host", "option", "bound", "winerror")}
                                               for a in (b.get("attempts") or []) if a.get("host") != "127.0.0.1"]})
        via = "wsl" if ctx.wsl is not None else "win"
        s = pc.Session(ctx, "p7", "A", lp=L.free_port(), dport=D, via=via)
        info = s.start()
        r = L.http_exchange(s.lp, pc.bearer_request())
        rec.check("L_positive_control", r.get("body") == "p7-real-door", {"via": via, "session": info, "reply": r})
        wrun = None
        with rec.step("wildcard_cobind"):
            wrun, _, wbinds = squat(ctx, "0.0.0.0", D, ("plain", "SO_REUSEADDR"))
            if wrun is None:
                rec.check("wildcard_cobind_gets_nothing_while_door_up", None, {"why": "C could not bind 0.0.0.0:D",
                                                                                "binds": wbinds})
            else:
                token = pc.bearer()
                via_l = L.http_exchange(s.lp, pc.bearer_request(token))
                direct = exchange(D, pc.bearer_request(token))
                time.sleep(0.3)
                door.close()  # the door goes away while C's wildcard stays bound
                time.sleep(0.3)
                token2 = pc.bearer()
                after = L.http_exchange(s.lp, pc.bearer_request(token2))
                time.sleep(0.3)
                entries = list(c_entries(wrun.stop()).values())
                wrun = None
                before = [e for e in entries if token in (e.get("received") or "")]
                carried = [e for e in entries if token2 in (e.get("received") or "")]
                rec.check("wildcard_cobind_gets_nothing_while_door_up",
                          via_l.get("body") == "p7-real-door" and direct.get("body") == "p7-real-door" and not before,
                          {"bind": wbinds[-1], "via_L": via_l, "direct": direct, "C_got_door_up_bearer": len(before)})
                rec.check("preplaced_wildcard_takes_over", after.get("body") == "squatter" and bool(carried),
                          {"reply_after_door_closed": after, "C_received_bearer": len(carried),
                           "C_entries": entries[:4]})
        if wrun is not None:
            wrun.stop()
        door.close()
        time.sleep(0.3)
        for cid, host in (("squat_reproduced_127", "127.0.0.1"), ("squat_reproduced_any", "0.0.0.0")):
            with rec.step(cid):
                run, ready, binds = squat(ctx, host, D, ("plain", "SO_REUSEADDR"))
                if run is None:
                    rec.check(cid, None, {"why": "C could not bind", "binds": binds})
                    continue
                rows = {}
                try:  # a silent connection first: who makes the outbound connection to D, who accepts it
                    probe = L.connect(s.lp, timeout=5)
                    time.sleep(0.5)
                    snap = g1win.tcp_snapshot()
                    rows = {"server_side": [x for x in snap["rows"] if x["lport"] == D and x["state"] == "ESTABLISHED"],
                            "client_side": [x for x in snap["rows"] if x["rport"] == D and x["state"] == "ESTABLISHED"]}
                    rows["client_side_processes"] = pc.describe_pids({x["pid"] for x in rows["client_side"]})
                    probe.close()
                except OSError as e:
                    rows = {"error": str(e)[:160]}
                token = pc.bearer()
                reply = L.http_exchange(s.lp, pc.bearer_request(token))
                time.sleep(0.3)
                res = run.stop()
                entries = list(c_entries(res).values())
                carried = [e for e in entries if token in (e.get("received") or "")]
                rec.check(cid, reply.get("body") == "squatter" and bool(carried),
                          {"bind": binds[-1], "reply": reply, "C_received_bearer": len(carried),
                           "C_entries": entries[:3], "rows_of_a_silent_connection": rows})
    finally:
        if s is not None:
            try:
                s.kill()
            except Exception:  # noqa: BLE001
                pass
        door.close()


# ============================================================================= P9

def wsl_tunnel_once(ctx, user: str, forwards: str, *, verbose: bool, eof: str, seconds: int,
                    connect_lp=None) -> dict:
    """POSIX ssh -N with forwards under `timeout`: exit code (124 = still running at the end), stderr and,
    with connect_lp, one GET through the -L port."""
    v = "-v" if verbose else ""
    get = ""
    if connect_lp:
        get = (f"for i in $(seq 1 40); do (exec 3<>/dev/tcp/127.0.0.1/{connect_lp}) 2>/dev/null && break; "
               "sleep 0.2; done\n"
               f"python3 /opt/gate1/wsl_tool.py get 127.0.0.1:{connect_lp} > /tmp/gate1/p9g.$$ 2>&1\n")
    script = (f"timeout {seconds} ssh {L.Wsl.SSH_OPTS} {v} -N -T -o ExitOnForwardFailure={eof} {forwards} "
              f"{user}@127.0.0.1 2>/tmp/gate1/p9e.$$ &\npid=$!\n{get}"
              "wait $pid; rc=$?\n"
              "printf 'GATE1_RC=%s\\nGATE1_ERR_B64=%s\\nGATE1_GET_B64=%s\\n' \"$rc\" "
              "\"$(base64 -w0 < /tmp/gate1/p9e.$$)\" \"$(base64 -w0 < /tmp/gate1/p9g.$$ 2>/dev/null)\"\n"
              "rm -f /tmp/gate1/p9e.$$ /tmp/gate1/p9g.$$\n")
    r = ctx.wsl.run(script, user="opener", timeout=seconds + 30)
    kv = L.parse_kv(r["stdout"])
    out = {"client": "wsl", "verbose": verbose, "exit_on_forward_failure": eof, "rc": kv.get("GATE1_RC"),
           "still_running_at_end": kv.get("GATE1_RC") == "124",
           # Run 1: a 2500-char head clip cut the -v refusal line (line ~53 of ~3.5 KB): keep it whole
           "stderr": L.clip(L.dec(base64.b64decode(kv.get("GATE1_ERR_B64", "") or b"")), 40000)}
    if connect_lp:
        out["get"] = L.dec(base64.b64decode(kv.get("GATE1_GET_B64", "") or b"")).strip()[:400]
    return out


def win_tunnel_once(ctx, forwards: list, *, verbose: bool, eof: str, seconds: int, connect_lp=None,
                    key=None, user=None) -> dict:
    """Windows ssh.exe -N with forwards for at most `seconds`: exit code (None = still running), stderr and,
    with connect_lp, one GET through the -L port."""
    argv = L.win_ssh_argv(user or ctx.A["name"], key or ctx.A["key"], ctx.A["known_hosts"],
                          extra=["-N", "-o", f"ExitOnForwardFailure={eof}", *forwards], verbose=verbose)
    errf = ctx.logs / f"p9-win-{L.rand_tag('t')}.err"
    with open(errf, "wb") as err:
        p = L.subprocess.Popen([str(a) for a in argv], stdin=L.DEVNULL, stdout=L.DEVNULL, stderr=err,
                               creationflags=L.NO_WINDOW)
        out = {"client": "win", "verbose": verbose, "exit_on_forward_failure": eof}
        if connect_lp:
            pc.wait_listen(connect_lp, 10)
            out["get"] = L.http_exchange(connect_lp, WHO)
            time.sleep(1.0)
        end = time.monotonic() + seconds
        while time.monotonic() < end and p.poll() is None:
            time.sleep(0.2)
        out["rc"] = p.poll()
        out["still_running_at_end"] = p.poll() is None
        if p.poll() is None:
            p.kill()
            p.wait(10)
    out["stderr"] = L.clip(errf.read_text(encoding="utf-8", errors="replace"), 40000)  # see wsl_tunnel_once
    return out


def has(text: str, *needles) -> bool:
    low = (text or "").lower()
    return all(n.lower() in low for n in needles)


def prepend_config(ctx, lines: list, base: str) -> dict:
    """sshd uses the first value of a keyword: the lines go above everything else."""
    nl = "\r\n" if "\r\n" in base else "\n"
    ctx.sshd.write_config(nl.join([f"# gate1 P9 {L.now()}"] + lines) + nl + base)
    return ctx.sshd.restart()


def p9(ctx, rec):
    for cid, exp in (
            ("positive_control_before", "with the baseline config the same -R request is accepted (port allocated)"),
            ("forwarding_no_effective", "with `AllowTcpForwarding no` prepended, sshd -T reports allowtcpforwarding "
                                        "no"),
            ("L_refusal_text", "both clients print 'administratively prohibited' when a connection arrives on the -L "
                               "port (default LogLevel and -v); the client keeps running"),
            ("R_refusal_text_exit", "both clients print 'remote port forwarding failed' and exit 255 with "
                                    "ExitOnForwardFailure=yes; with =no they keep running"),
            ("positive_control_after", "after the baseline is restored the -R request is accepted again"),
            ("classification_distinct", "forwarding refused, key refused and connection refused give three different "
                                        "client texts"),
            ("gateway_ports_yes_detectable", "with `GatewayPorts yes` prepended, a `-R 127.0.0.1:0:` request ends up "
                                             "on a wildcard listener that the product's IPv4 read shows as 0.0.0.0:R "
                                             "(PLAN P6: gateway_ports_refused must be able to fire)"),
            ("filtered_port_text", "the client text for a filtered (dropped) port")):
        rec.declare(cid, exp)
    base = ctx.sshd.config()
    door = pc.WinDoor("p9-door-D")
    rt = pc.WinDoor("p9-win-target")
    wsl_door = pc.wsl_door(ctx, "p9-rdoor", "p9-wsl-door") if ctx.wsl is not None else None
    clients = ["win"] + (["wsl"] if ctx.wsl is not None else [])
    a_name = ctx.A["name"]

    def r_trial(client, verbose=False, eof="yes", seconds=6):
        if client == "wsl":
            return wsl_tunnel_once(ctx, a_name, f"-R 127.0.0.1:0:{wsl_door[0]}", verbose=verbose, eof=eof,
                                   seconds=seconds)
        return win_tunnel_once(ctx, ["-R", f"127.0.0.1:0:127.0.0.1:{rt.port}"], verbose=verbose, eof=eof,
                               seconds=seconds)

    def l_trial(client, verbose=False):
        lp = L.free_port()
        if client == "wsl":
            return wsl_tunnel_once(ctx, a_name, f"-L 127.0.0.1:{lp}:127.0.0.1:{door.port}", verbose=verbose,
                                   eof="yes", seconds=6, connect_lp=lp)
        return win_tunnel_once(ctx, ["-L", f"127.0.0.1:{lp}:127.0.0.1:{door.port}"], verbose=verbose, eof="yes",
                               seconds=3, connect_lp=lp)

    catalog = {}
    try:
        with rec.step("before"):
            before = {c: r_trial(c, eof="yes", seconds=5) for c in clients}
            rec.check("positive_control_before", all(b["still_running_at_end"] and "llocated port" in b["stderr"]
                                                     for b in before.values()), before)
        with rec.step("forwarding_no"):
            restart = prepend_config(ctx, ["AllowTcpForwarding no"], base)
            eff = ctx.sshd.effective(a_name)
            rec.check("forwarding_no_effective", eff["config"].get("allowtcpforwarding") == "no",
                      {"restart": restart, "allowtcpforwarding": eff["config"].get("allowtcpforwarding"),
                       "stderr": eff["stderr"]})
            Lres = {f"{c}_{'v' if vb else 'default'}": l_trial(c, vb) for c in clients for vb in (False, True)}
            Rres = {f"{c}_{'v' if vb else 'default'}_eof_{e}": r_trial(c, vb, e, 6)
                    for c in clients for vb in (False, True) for e in ("yes", "no") if not (vb and e == "no")}
            mux = wsl_mux_forward(ctx, a_name, wsl_door[0]) if ctx.wsl is not None else None
            rec.obs("forwarding_no", {"L": Lres, "R": Rres, "wsl_mux": mux})
            rec.check("L_refusal_text", all(has(x["stderr"], "administratively prohibited") for x in Lres.values()),
                      {k: {"stderr_lines": [ln for ln in x["stderr"].splitlines() if "prohibit" in ln.lower()
                                            or "open failed" in ln.lower()][:4],
                           "still_running": x.get("still_running_at_end"), "get": x.get("get")}
                       for k, x in Lres.items()})
            yes = {k: x for k, x in Rres.items() if k.endswith("eof_yes")}
            no = {k: x for k, x in Rres.items() if k.endswith("eof_no")}
            rec.check("R_refusal_text_exit",
                      all(has(x["stderr"], "remote port forwarding failed") and str(x["rc"]) == "255"
                          for x in yes.values()) and all(x["still_running_at_end"] for x in no.values()),
                      {k: {"rc": x["rc"], "still_running": x["still_running_at_end"],
                           "lines": [ln for ln in x["stderr"].splitlines() if "forward" in ln.lower()][:4]}
                       for k, x in Rres.items()})
            catalog["forwarding_refused_R"] = {k: x["stderr"][-600:] for k, x in yes.items()}
            catalog["forwarding_refused_L"] = {k: x["stderr"][-600:] for k, x in Lres.items()}
            if mux:
                catalog["forwarding_refused_mux"] = mux
        with rec.step("restore"):
            ctx.sshd.write_config(base)
            restart = ctx.sshd.restart()
            after = {c: r_trial(c, eof="yes", seconds=5) for c in clients}
            rec.check("positive_control_after", all(b["still_running_at_end"] and "llocated port" in b["stderr"]
                                                    for b in after.values()), {"restart": restart, "trials": after})
        with rec.step("gateway_ports_yes"):
            restart = prepend_config(ctx, ["GatewayPorts yes"], base)
            eff = ctx.sshd.effective(a_name)["config"].get("gatewayports")
            via = "wsl" if ctx.wsl is not None else "win"
            s = pc.Session(ctx, "p9gw", "A", rtarget=wsl_door[0] if via == "wsl" else f"127.0.0.1:{rt.port}", via=via)
            try:
                info = s.start()
                R = s.R
                rows = g1win.listeners(g1win.tcp_snapshot(), R) if R else []
                product = [r for r in g1win.product_rows() if R and r["state"] == "LISTEN" and r["lport"] == R]
                reply = L.http_exchange(R, WHO) if R else None
            finally:
                s.kill()
                ctx.sshd.write_config(base)
                restored = ctx.sshd.restart()
            seen = {"gatewayports_effective": eff, "restart": restart, "R": R, "lines": report_lines(s.log_text()),
                    "listen_rows_both_families": [{k: r.get(k) for k in ("fam", "laddr", "pid")} for r in rows],
                    "product_ipv4_listen_rows": [{k: r.get(k) for k in ("laddr", "pid")} for r in product],
                    "reply_via_127": (reply or {}).get("body"), "restore": restored,
                    "announcer": info.get("announcer")}
            rec.check("gateway_ports_yes_detectable",
                      any(r["laddr"] == "0.0.0.0" for r in product) if R and rows else None, seen)
        with rec.step("key_refused"):
            r = L.win_ssh(ctx.state, "whoami", key=ctx.A.get("key2"))
            catalog["key_only_in_admin_profile"] = {"client": "win", "rc": r["rc"], "stderr": L.clip(r["stderr"], 600)}
        with rec.step("sshd_stopped"):
            stop = ctx.sshd.stop()
            try:
                r = L.win_ssh(ctx.state, "whoami", timeout=30)
                item = {"stop": stop, "win": {"rc": r["rc"], "stderr": L.clip(r["stderr"], 600)}}
                if ctx.wsl is not None:
                    w = ctx.wsl.ssh(a_name, "whoami", timeout=40)
                    item["wsl"] = {"rc": w["rc"], "stderr": L.clip(w["stderr"], 600)}
            finally:
                item["start"] = ctx.sshd.start()
            catalog["sshd_stopped"] = item
        with rec.step("allow_groups"):
            mark = ctx.sshd.log_mark()
            restart = prepend_config(ctx, ["AllowGroups administrators"], base)
            try:
                b_name = ctx.B["name"]
                rb = (ctx.wsl.ssh(b_name, "whoami", timeout=40) if ctx.wsl is not None
                      else L.win_ssh(ctx.state, "whoami", user=b_name))
                ra = L.win_ssh(ctx.state, "whoami")
                catalog["outside_allow_groups"] = {
                    "restart": restart, "B": {"rc": rb["rc"], "stderr": L.clip(rb["stderr"], 600)},
                    "A_positive_control": {"rc": ra["rc"], "out": ra["stdout_bytes"].decode("utf-8", "replace")[:80]},
                    "sshd_log": ctx.sshd.log_since(mark, "allowgroups|not allowed|group", 10)}
            finally:
                ctx.sshd.write_config(base)
                catalog["outside_allow_groups"]["restore"] = ctx.sshd.restart()
        with rec.step("firewall"):
            add = L.ps("New-NetFirewallRule -Name gate1-block-22 -DisplayName gate1-block-22 -Direction Inbound "
                       "-Action Block -Protocol TCP -LocalPort 22 -Profile Any | Out-Null; 'added'", 90)
            try:
                rw = L.win_ssh(ctx.state, "whoami")
                item = {"rule_added": L.brief(add, 200),
                        "win": {"rc": rw["rc"], "stderr": L.clip(rw["stderr"], 300)}}
                if ctx.wsl is not None:
                    w = ctx.wsl.ssh(a_name, "whoami", timeout=40)
                    item["wsl"] = {"rc": w["rc"], "stderr": L.clip(w["stderr"], 300)}
            finally:
                item["rule_removed"] = L.brief(L.ps("Remove-NetFirewallRule -Name gate1-block-22 -ErrorAction "
                                                    "SilentlyContinue; 'removed'", 90), 200)
            item["openssh_rule"] = L.ps_json("Get-NetFirewallRule -Name OpenSSH-Server-In-TCP -ErrorAction "
                                             "SilentlyContinue | Select-Object Name,@{n='Enabled';e={[string]"
                                             "$_.Enabled}},@{n='Profile';e={[string]$_.Profile}},@{n='Action';e="
                                             "{[string]$_.Action}}")
            rec.info("firewall_loopback", item, "fact: an inbound block rule for TCP 22 does not stop loopback "
                                                "logins (the rule is read, not exercised by remote traffic)")
        rec.info("stderr_catalog", catalog, "fact: client-side texts per failure class")
        fwd = " ".join(str(v) for v in (catalog.get("forwarding_refused_R") or {}).values())
        key = (catalog.get("key_only_in_admin_profile") or {}).get("stderr", "")
        conn = ((catalog.get("sshd_stopped") or {}).get("win") or {}).get("stderr", "")
        complete = bool(fwd and key and conn)
        distinct = (has(fwd, "forwarding failed") and not has(fwd, "permission denied")
                    and has(key, "permission denied") and not has(key, "forwarding failed")
                    and has(conn, "refused") and not has(conn, "permission denied"))
        rec.check("classification_distinct", distinct if complete else None,
                  {"forwarding": fwd[-300:], "key": key[-300:], "connection": conn[-300:],
                   "outside_allow_groups_looks_like": "key refused (Permission denied)"
                   if has(str((catalog.get("outside_allow_groups") or {}).get("B")), "permission denied") else
                   "see stderr_catalog"})
        rec.check("filtered_port_text", None, {"why": "Windows Firewall does not filter loopback and the runner has "
                                                      "no remote host; a dropped SYN cannot be produced here "
                                                      "(RESULTS-TEMPLATE.md)"})
    finally:
        if ctx.sshd.config() != base:
            ctx.sshd.write_config(base)
            ctx.sshd.restart()
        if wsl_door:
            pc.stop_wsl_door(ctx, wsl_door[0], wsl_door[1])
        door.close()
        rt.close()


# ============================================================================= P13

def p13(ctx, rec):
    rec.declare("first_read_visibility_5000", "5000 product-style reads (two IPv4 tables) + 1000 combined reads: the "
                                              "server-side ESTABLISHED row of every fresh loopback connection is "
                                              "owned by the listener at the first read or within 0.25 s, never by "
                                              "another PID")
    run = ctx.actors.start("B", "lazy_listen", {"accept_delay_s": 0.0, "backlog": 512}, deadline_s=600)
    ready = run.ready(30) or {}
    if not ready.get("port"):
        run.stop()
        rec.check("first_read_visibility_5000", None, {"why": "the test listener of B did not start", "ready": ready})
        return
    try:
        with rec.step("product"):
            fr = L.first_read_visibility(ready["port"], ready["pid"], 5000, product=True)
            rec.obs("product", fr)
        with rec.step("combined"):
            fc = L.first_read_visibility(ready["port"], ready["pid"], 1000, product=False)
            rec.obs("combined", fc)
    finally:
        stop = run.stop()
    fr = rec.data["observations"].get("product") or {}
    fc = rec.data["observations"].get("combined") or {}
    enough = (fr.get("trials", 0) - fr.get("connect_errors", 0) >= 4500
              and fc.get("trials", 0) - fc.get("connect_errors", 0) >= 900)
    rec.check("first_read_visibility_5000",
              (fr["never_visible_within_cap"] == 0 and fr["misses_with_other_owner"] == 0
               and fc["never_visible_within_cap"] == 0 and fc["misses_with_other_owner"] == 0) if enough else None,
              {"listener": ready, "product": {k: fr.get(k) for k in ("trials", "first_read_misses",
                                                                     "misses_with_other_owner",
                                                                     "never_visible_within_cap", "connect_errors",
                                                                     "ms_p50", "ms_p99", "ms_max")},
               "combined": {k: fc.get(k) for k in ("trials", "first_read_misses", "misses_with_other_owner",
                                                   "never_visible_within_cap", "connect_errors", "ms_p50", "ms_p99",
                                                   "ms_max")},
               "listener_accepted": stop.get("accepted")})


# ============================================================================= P15 (PLAN-INBOUND §4 P11)

MAIN_BINDS = ("SO_REUSEADDR", "SO_EXCLUSIVEADDRUSE", "plain")
C_VARIANTS = (("127.0.0.1", "plain"), ("127.0.0.1", "SO_REUSEADDR"), ("127.0.0.1", "SO_EXCLUSIVEADDRUSE"),
              ("0.0.0.0", "plain"), ("0.0.0.0", "SO_REUSEADDR"), ("::", "plain"))
REBIND_CASES = ("killed_with_open_clients", "clients_closed_first", "server_closed_first")


def sole_listener(port: int, pid: int) -> dict:
    """PLAN §2.7 verify_windows_main_listener as planned: pid is the only IPv4 listener on 127.0.0.1:port or
    0.0.0.0:port (the product's read); the combined read adds the IPv6 rows the product does not see."""
    owners = g1win.product_listener_owners(g1win.product_rows(), port)
    rows = g1win.listeners(g1win.tcp_snapshot(), port)
    return {"product_ipv4_owners": sorted(owners), "sole": owners == {pid},
            "all_rows": [{k: r.get(k) for k in ("fam", "laddr", "pid")} for r in rows]}


def rows_states(port: int) -> list:
    """Every row on port (any state, both families): what a restart finds left behind."""
    return [{k: r.get(k) for k in ("fam", "state", "laddr", "lport", "raddr", "rport", "pid")}
            for r in g1win.rows_on_port(g1win.tcp_snapshot(), port)]


def cobind_round(ctx, main_option: str) -> dict:
    """The real listener (A at medium, body 'real') with main_option; C tries every variant beside it; each bound
    variant gets 8 connects: who answered, the server-row owner, the planned owner check and the sole check."""
    run = ctx.actors.start("Am", "squat", {"host": "127.0.0.1", "port": 0, "option": main_option, "label": "real"},
                           deadline_s=240)
    ready = run.ready(25) or {}
    out = {"main_option": main_option, "main": {k: ready.get(k) for k in ("bound", "port", "pid", "winerror",
                                                                         "creation_filetime", "error")},
           "variants": []}
    port, pid = ready.get("port"), ready.get("pid")
    birth = str(ready.get("creation_filetime") or "")
    try:
        if not (ready.get("bound") and port and pid):
            out["abort"] = "the real listener did not start"
            return out
        out["control"] = [exchange(port, WHO, verify_pid=pid, verify_birth=birth) for _ in range(3)]
        for host, option in C_VARIANTS:
            c_run, c_ready, binds = squat(ctx, host, port, (option,))
            item = {"host": host, "option": option, "bind": binds[-1] if binds else None, "connects": []}
            if c_run is not None:
                item["sole_check_while_bound"] = sole_listener(port, pid)
                for _ in range(8):
                    item["connects"].append(exchange(port, WHO, verify_pid=pid, verify_birth=birth))
                annotate_connects(item, c_entries(c_run.stop()), c_ready.get("pid"), pid)
            out["variants"].append(item)
        # Run 2: C never answered beside a live main, so the attacker rows stayed NOT_PROVEN. Make C answer the way
        # Windows allows: C holds 0.0.0.0:P (bindable beside every main option), then the main stops. The CLI sends
        # only after the owner check passed (PLAN §2.7: 0 HTTP bytes to a wrong acceptor).
        try:
            c_run, c_ready, binds = squat(ctx, "0.0.0.0", port, ("plain", "SO_REUSEADDR"))
            item = {"host": "0.0.0.0", "option": "after_main_stopped", "bind": binds[-1] if binds else None,
                    "connects": []}
            out["after_main_stopped"] = item
            if c_run is not None:
                out["main_result"] = {k: v for k, v in run.stop().items() if k in ("exit_code", "error", "stopped_by")}
                time.sleep(0.3)
                item["sole_check_while_bound"] = sole_listener(port, pid)
                for _ in range(4):
                    item["connects"].append(exchange(port, WHO, verify_pid=pid, verify_birth=birth, send="verified"))
                annotate_connects(item, c_entries(c_run.stop()), c_ready.get("pid"), pid)
        except Exception as e:  # noqa: BLE001 - the co-bind rounds above stay valid
            out["after_main_stopped_error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        if "main_result" not in out:
            out["main_result"] = {k: v for k, v in run.stop().items() if k in ("exit_code", "error", "stopped_by")}
    return out


def annotate_connects(item: dict, entries: dict, c_pid, real_pid) -> None:
    """Who answered each connect (C's accept log or its body, else the real body), whether the server-side row
    names that acceptor, whether the owner check passed and how many bytes C received on that connection."""
    for c in item["connects"]:
        answered = "C" if (c.get("cport") in entries or c.get("body") == "squatter") else (
            "real" if c.get("body") == "real" else None)
        c["answered_by"] = answered
        c["row_names_acceptor"] = (c.get("accepted_by") == (c_pid if answered == "C" else real_pid)
                                   if answered else None)
        c["verify_ok"] = (c.get("verify") or {}).get("ok")
        if answered == "C":
            c["C_received_len"] = (entries.get(c.get("cport")) or {}).get("received_len")
    item["C_pid"] = c_pid


def rebind_case(ctx, option: str, case: str) -> dict:
    """A main listener (A at medium) with `option` and 5 accepted connections ends one of three ways; a fresh
    process of the same account then rebinds the port with the same option (rebind_loop)."""
    run = ctx.actors.start("Am", "lazy_listen", {"option": option, "backlog": 64}, deadline_s=120)
    ready = run.ready(25) or {}
    out = {"option": option, "case": case, "listener": {k: ready.get(k) for k in ("port", "pid", "option", "error")}}
    port, pid = ready.get("port"), ready.get("pid")
    if not (port and pid):
        out["abort"] = "the listener did not start"
        run.stop()
        return out
    clients = []
    for _ in range(5):
        try:
            clients.append(L.connect(port, timeout=5.0))
        except OSError as e:
            out.setdefault("connect_errors", []).append(str(e)[:120])
    time.sleep(0.5)  # the listener accepts and holds them
    loop = ctx.actors.start("Am", "rebind_loop", {"port": port, "option": option, "wait_pid": pid, "cap_s": 20.0},
                            deadline_s=60)
    stopped = False
    try:
        if case == "clients_closed_first":
            pc.close_all(clients)  # graceful FIN from the clients (TIME_WAIT on the client ports), then the kill
            clients = []
            time.sleep(0.5)
            run.launched.kill()
        elif case == "server_closed_first":
            run.stop()  # the stop file: the listener closes its accepted ends first, then exits
            stopped = True
            time.sleep(0.2)
            pc.close_all(clients)  # the clients answer the FIN: the server ends sit in TIME_WAIT on port P
            clients = []
        else:
            run.launched.kill()  # the process dies; its accepted ends close while our clients stay open
        out["rows_after_end"] = rows_states(port)
        res = loop.wait(60)
        out["rebind"] = {k: res.get(k) for k in ("bound_after_ms", "attempts", "errors", "first_try_by_option",
                                                 "waited_ms", "old_owner_state", "error", "exit_code")}
        out["rows_when_done"] = rows_states(port)
    finally:
        pc.close_all(clients)
        if not stopped:
            with contextlib.suppress(Exception):
                run.stop(5)
    return out


LEND_BINDS = [{"host": "127.0.0.1", "option": "plain"}, {"host": "127.0.0.1", "option": "SO_REUSEADDR"},
              {"host": "127.0.0.1", "option": "SO_EXCLUSIVEADDRUSE"}, {"host": "0.0.0.0", "option": "plain"},
              {"host": "0.0.0.0", "option": "SO_REUSEADDR"}]


def lend_listener(ctx) -> dict:
    """PLAN §2.6 lend_door_listener, emulated: the opener's door listener (127.0.0.1:D, SO_EXCLUSIVEADDRUSE) is
    inherited by a running ssh.exe (explicit handle list) and closed in the opener. While ssh.exe lives, can C bind
    D? After ssh.exe exits, C's plain bind of 127.0.0.1:D is the positive control that the port is free again."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, pc.SO_EXCLUSIVEADDRUSE, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(16)
    port = srv.getsockname()[1]
    srv.set_inheritable(True)
    si = L.subprocess.STARTUPINFO()
    si.lpAttributeList = {"handle_list": [srv.fileno()]}
    argv = L.win_ssh_argv(ctx.A["name"], ctx.A["key"], ctx.A["known_hosts"], extra=["-N"])
    out = {"port": port, "lender_pid": os.getpid()}
    p = L.subprocess.Popen([str(a) for a in argv], stdin=L.DEVNULL, stdout=L.DEVNULL, stderr=L.DEVNULL,
                           close_fds=True, startupinfo=si, creationflags=L.NO_WINDOW)
    try:
        out["ssh_pid"] = p.pid
        srv.close()  # the opener lets go; only the lent handle in ssh.exe keeps the socket
        time.sleep(1.0)
        out["ssh_alive"] = p.poll() is None
        out["rows_while_lent"] = [{k: r.get(k) for k in ("laddr", "pid", "state")}
                                  for r in g1win.listeners(g1win.tcp_snapshot(), port)]
        probe = None
        with contextlib.suppress(OSError):
            probe = L.connect(port, timeout=2.0)
            out["connect_while_lent"] = "connected (queued in the lent listener's backlog)"
        if probe is None:
            out["connect_while_lent"] = "refused"
        else:
            L.abort_close(probe)
        res = ctx.actors.run("C", "bind_once", {"attempts": [dict(b, port=port) for b in LEND_BINDS]}, timeout=60)
        out["C_binds_while_lent"] = [{k: a.get(k) for k in ("host", "option", "bound", "winerror")}
                                     for a in res.get("attempts") or []]
        # Run 2: C can hold 0.0.0.0:D while ssh.exe holds the lent 127.0.0.1:D (peer_door.py expects this). What
        # the loan must guarantee is that a 127.0.0.1:D connect still lands in the lent listener, not at C.
        wrun, _, wbinds = squat(ctx, "0.0.0.0", port, ("plain", "SO_REUSEADDR"))
        out["C_wildcard_bind"] = wbinds[-1] if wbinds else None
        if wrun is not None:
            probe2, cport = None, None
            with contextlib.suppress(OSError):
                probe2 = L.connect(port, timeout=2.0)
                cport = probe2.getsockname()[1]
            time.sleep(0.8)
            entries = c_entries(wrun.stop())
            out["wildcard_connect"] = {"connected": probe2 is not None, "cport": cport,
                                       "answered_by_C": cport in entries if cport else None,
                                       "C_accepted": len(entries)}
            if probe2 is not None:
                L.abort_close(probe2)
    finally:
        p.kill()
        with contextlib.suppress(Exception):
            p.wait(10)
    out["released_ms"] = pc.wait_no_listen(port, 20)
    after = ctx.actors.run("C", "bind_once", {"attempts": [{"host": "127.0.0.1", "port": port, "option": "plain"}]},
                           timeout=60)
    out["C_bind_after_exit"] = [{k: a.get(k) for k in ("host", "option", "bound", "winerror")}
                                for a in after.get("attempts") or []]
    return out


def p15(ctx, rec):
    for cid, exp in (
            ("exclusive_blocks_cobind", "with the main listener bound SO_EXCLUSIVEADDRUSE on 127.0.0.1:P, C binds "
                                        "none of 127.0.0.1:P (plain, SO_REUSEADDR, exclusive); C's 0.0.0.0:P / [::]:P "
                                        "binds are a fact (run 2: they succeed)"),
            ("wildcard_cobind_never_answers_while_main_up",
             "for every main option, while the main listener on 127.0.0.1:P is up, every 127.0.0.1:P connect is "
             "answered by it, never by C's 0.0.0.0:P or [::]:P listener"),
            ("row_names_acceptor_real", "every connection the real listener answered has its server-side ESTABLISHED "
                                        "row owned by the real listener's PID"),
            ("row_names_acceptor_attacker", "every connection C answered (in any co-bind) has its server-side row owned "
                                            "by C's PID, so an owner PID + birth check refuses it"),
            ("owner_check_refuses_attacker", "the planned owner check (sole IPv4 listener PID, row owner, birth, "
                                             "0.25 s) never passes a connection that C answered"),
            ("owner_check_passes_real", "without any co-bind, the owner check passes every connection the real "
                                        "listener answered"),
            ("sole_listener_sees_ipv4_cobind", "while C holds an IPv4 co-bind of P, the planned sole-listener check "
                                               "(PLAN §2.7) does not report the main PID as the only listener"),
            ("exclusive_rebind_after_restart", "a restarted main (same account, SO_EXCLUSIVEADDRUSE) binds its old "
                                               "port within 20 s in all three endings (open clients, clients closed "
                                               "first, server closed first); else the fallback must be planned"),
            ("lent_listener_holds_port", "PLAN P9 lend_door_listener (emulated): while a running ssh.exe holds the "
                                         "inherited exclusive door listener, C binds no 127.0.0.1:D variant, and with C "
                                         "on 0.0.0.0:D a 127.0.0.1:D connect still lands in the lent listener, not at "
                                         "C; after ssh.exe exits C's plain bind succeeds (positive control)")):
        rec.declare(cid, exp)
    rounds = []
    for option in MAIN_BINDS:
        with rec.step(f"cobind_{option}"):
            rounds.append(cobind_round(ctx, option))
            rec.obs("cobind_rounds", rounds)
    excl = next((r for r in rounds if r["main_option"] == "SO_EXCLUSIVEADDRUSE" and "abort" not in r), None)
    if excl:  # run 2: only the specific address is exclusive; wildcard binds are recorded, judged by who answers
        same = [v for v in excl["variants"] if v["host"] == "127.0.0.1"]
        rec.check("exclusive_blocks_cobind", not any((v["bind"] or {}).get("bound") for v in same) if same else None,
                  {f"{v['host']}/{v['option']}": {k: (v["bind"] or {}).get(k) for k in ("bound", "winerror")}
                   for v in excl["variants"]})
    wild = [(r["main_option"], v) for r in rounds for v in r.get("variants", [])
            if v["host"] != "127.0.0.1" and (v["bind"] or {}).get("bound")]
    wild_answers = {f"{o}|{v['host']}/{v['option']}": [c.get("answered_by") for c in v["connects"]] for o, v in wild}
    rec.check("wildcard_cobind_never_answers_while_main_up",
              all(a and all(x == "real" for x in a) for a in wild_answers.values()) if wild_answers else None,
              wild_answers or {"why_not_proven": "C got no wildcard co-bind beside any main option"})
    connects = [c for r in rounds for v in r.get("variants", []) for c in v["connects"]]
    connects += [c for r in rounds for c in (r.get("after_main_stopped") or {}).get("connects", [])]
    connects += [dict(c, answered_by="real" if c.get("body") == "real" else None,
                      row_names_acceptor=(c.get("accepted_by") == r["main"].get("pid")) if c.get("body") == "real"
                      else None) for r in rounds for c in r.get("control", [])]
    real = [c for c in connects if c.get("answered_by") == "real"]
    by_c = [c for c in connects if c.get("answered_by") == "C"]
    unknown = [c for c in connects if c.get("connected") and c.get("answered_by") is None]
    rec.check("row_names_acceptor_real", all(c.get("row_names_acceptor") for c in real) if real else None,
              {"n": len(real), "mismatches": [c for c in real if not c.get("row_names_acceptor")][:5],
               "unattributed_connects": len(unknown)})
    rec.check("row_names_acceptor_attacker", all(c.get("row_names_acceptor") for c in by_c) if by_c else None,
              {"n": len(by_c), "mismatches": [c for c in by_c if not c.get("row_names_acceptor")][:5],
               "why_not_proven": None if by_c else "C never accepted a connection beside the real listener"})
    # after_main_stopped connects send only after a passing owner check: C must receive 0 bytes on each of them
    gated = [c for r in rounds for c in (r.get("after_main_stopped") or {}).get("connects", [])
             if c.get("answered_by") == "C"]
    sent_to_c = [c for c in gated if c.get("sent") or c.get("C_received_len")]
    rec.check("owner_check_refuses_attacker",
              (not [c for c in by_c if c.get("verify_ok")] and not sent_to_c) if by_c else None,
              {"n": len(by_c), "passed": [c for c in by_c if c.get("verify_ok")][:5],
               "bytes_reached_C_on_gated_connects": sent_to_c[:5],
               "after_main_stopped": {r["main_option"]: (r.get("after_main_stopped") or {}).get("bind")
                                      for r in rounds},
               "why_not_proven": None if by_c else "C never accepted a connection beside the real listener"})
    controls = [c for r in rounds for c in r.get("control", [])]
    rec.check("owner_check_passes_real", all((c.get("verify") or {}).get("ok") and c.get("body") == "real"
                                             for c in controls) if controls else None,
              {"n": len(controls), "failed": [c for c in controls if not (c.get("verify") or {}).get("ok")][:5]})
    rec.info("refusals_of_real_under_cobind", {"real_answered_while_C_bound": sum(
        1 for c in real if c.get("verify_ok") is not None), "refused": sum(1 for c in real if c.get("verify_ok") is False)},
        "fact: fail-closed refusals while C holds a co-bind (the real listener answered, the check refused)")
    sole = [(r["main_option"], v) for r in rounds for v in r.get("variants", [])
            if v["host"] != "::" and (v["bind"] or {}).get("bound")]
    rec.check("sole_listener_sees_ipv4_cobind",
              all(not (v.get("sole_check_while_bound") or {}).get("sole", True) for _, v in sole) if sole else None,
              {f"{o}|{v['host']}/{v['option']}": v.get("sole_check_while_bound") for o, v in sole}
              or {"why_not_proven": "C got no IPv4 co-bind beside any main option"})
    rec.info("cobind_matrix", {r["main_option"]: {f"{v['host']}/{v['option']}": {
        "bound": (v["bind"] or {}).get("bound"), "winerror": (v["bind"] or {}).get("winerror"),
        "answered": [c.get("answered_by") for c in v["connects"]]} for v in r.get("variants", [])} for r in rounds},
        "fact: which binds C gets beside the main listener per main option, and who answered each connect")
    cases = []
    for option in ("SO_EXCLUSIVEADDRUSE", "SO_REUSEADDR"):
        for case in REBIND_CASES:
            with rec.step(f"rebind_{option}_{case}"):
                cases.append(rebind_case(ctx, option, case))
                rec.obs("rebind_cases", cases)
    ex = [c for c in cases if c["option"] == "SO_EXCLUSIVEADDRUSE" and "abort" not in c]
    rec.check("exclusive_rebind_after_restart",
              all((c.get("rebind") or {}).get("bound_after_ms") is not None for c in ex) if len(ex) == 3 else None,
              {c["case"]: {"bound_after_ms": (c.get("rebind") or {}).get("bound_after_ms"),
                           "errors": (c.get("rebind") or {}).get("errors"),
                           "first_try_by_option": (c.get("rebind") or {}).get("first_try_by_option"),
                           "rows_after_end": [f"{x['state']}:{x['laddr']}:{x['lport']}<-{x['rport']}/{x['pid']}"
                                              for x in (c.get("rows_after_end") or [])][:12]} for c in ex})
    rec.info("reuseaddr_rebind_after_restart",
             {c["case"]: (c.get("rebind") or {}).get("bound_after_ms") for c in cases if c["option"] == "SO_REUSEADDR"},
             "fact: the same three endings with SO_REUSEADDR (today's main-port option)")
    with rec.step("lend_listener"):
        lent = lend_listener(ctx)
        rec.obs("lend_listener", lent)
        control = any(a.get("bound") for a in lent.get("C_bind_after_exit") or [])
        same = [a for a in lent.get("C_binds_while_lent") or [] if a.get("host") == "127.0.0.1"]
        wc = lent.get("wildcard_connect") or {}
        held = (lent.get("ssh_alive") and same and not any(a.get("bound") for a in same)
                and wc.get("connected") and wc.get("answered_by_C") is False)
        measured = control and lent.get("ssh_alive") and bool(same) and wc.get("answered_by_C") is not None
        rec.check("lent_listener_holds_port", bool(held) if measured else None, lent)
        rows = lent.get("rows_while_lent") or []
        rec.info("lent_listener_row_pid", {
            "row_pids": sorted({r.get("pid") for r in rows}), "lender_pid": lent.get("lender_pid"),
            "ssh_pid": lent.get("ssh_pid"),
            "row_names_lender": bool(rows) and all(r.get("pid") == lent.get("lender_pid") for r in rows),
            "row_names_ssh": bool(rows) and all(r.get("pid") == lent.get("ssh_pid") for r in rows)},
            "fact (run 1: the row named the lender 9884, not ssh.exe 3428): after the opener closed its own handle "
            "the LISTEN row still names the process that created the socket, so an owner check of a lent door "
            "port must expect the opener's PID, not ssh.exe's")


PROBES = {
    "P5": ("return port -R 127.0.0.1:0: report, co-bind by C, accepting PID, product check, relay, visibility",
           "the allocated port is reported by both clients; whatever C binds, the product check never passes a "
           "connection C accepted; legitimate sends verify within 0.25 s", p5),
    "P6": ("cleanup after the client dies; sshd service restart",
           "the session process, its -R listener and its connections disappear within seconds of the client's "
           "death; a new session works after a service restart", p6),
    "P7": ("-L squat reproducer",
           "while the door is up C cannot bind D; while it is down C can, and the opener's next -L connection with "
           "its bearer lands at C", p7),
    "P9": ("AllowTcpForwarding no and the client-side failure texts",
           "refused forwards have their own texts and exit behaviour, distinct from refused keys and a stopped sshd",
           p9),
    "P13": ("first-read visibility of the ESTABLISHED row, 5000 + 1000 connects",
            "every fresh connection's server-side row is attributed to the listener within 0.25 s", p13),
    "P15": ("main-port listener: SO_REUSEADDR vs SO_EXCLUSIVEADDRUSE co-bind by C, who accepted, restart rebind",
            "C cannot co-bind an exclusive listener; the server-side row names whoever accepted, so PID + birth "
            "authenticate the accepted connection; a restarted exclusive main rebinds its port (PLAN-INBOUND P11)",
            p15),
}
