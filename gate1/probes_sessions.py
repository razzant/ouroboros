#!/usr/bin/env python3
"""Gate 1 probe bodies about the server and its sessions:

P1  sshd itself: capability, first start, effective config, banner, firewall rule, status as a standard user
P2  PID and account model of -L/-R in per-session processes; readers at four privilege levels
P2b P2's core on the newest Win32-OpenSSH release (sshd-session / sshd-auth split), when it could be installed
P3  session environment, shim lookup and the CLI's "is this my main server" checks
P4  remote command forms under four DefaultShell values from two clients; local launcher exit codes; PS 5.1 pipes
P8  what an elevated SSH session writes into the user's profile and whether the medium-integrity app can use it
P11 Windows<->Windows on one machine: key placement, StrictModes, -L/-R through ssh.exe
P12 the answers to "is this an administrator" in every context the product meets

Each body is (ctx, rec): ctx = probe_gate1.Ctx, rec = g1lib.Record.
"""
from __future__ import annotations

import ctypes
import os
import re
import contextlib
import shutil
import subprocess
import time
import winreg
from pathlib import Path

import g1lib as L
import g1win
import pcommon as pc


def shim(ctx, acct: str) -> str:
    """The installed user shim of acct, as an absolute path without spaces (C:\\Users\\<name>\\AppData\\...)."""
    return str(Path(ctx.state[acct].get("localappdata") or "C:\\gate1-no-localappdata") / "Ouroboros" / "bin" /
               "ouroboros.cmd")


def shim_missing(ctx, acct: str) -> str | None:
    """Why acct's installed shim cannot be used (None when it exists). Run 1: B and C were never created and A's
    medium-integrity Install CLI never ran, so a missing shim is a failed precondition, not a probe verdict."""
    if not (ctx.state.get(acct) or {}).get("localappdata"):
        return f"precondition: account {acct} has no profile (account creation or first logon failed)"
    if not Path(shim(ctx, acct)).exists():
        return f"precondition: {shim(ctx, acct)} was never installed (Install CLI as {acct} failed)"
    return None


def ssh_cli(ctx, acct: str, args: str, stdin: bytes = b"", timeout: float = 60.0) -> dict:
    """The stand-in CLI through acct's shim in an SSH session (from WSL when available, else ssh.exe as A)."""
    why = shim_missing(ctx, acct)
    if why:
        return {"rc": None, "error": why, "stderr": why}
    command = f"{shim(ctx, acct)} {args}"
    if ctx.wsl is not None:
        return pc.cli_wsl(ctx, acct, command, stdin, timeout)
    return pc.cli_win(ctx, acct, command, stdin, timeout)


def text_of(res: dict) -> str:
    return (res.get("stdout_bytes") or b"").decode("utf-8", "replace").strip()


# ============================================================================= P1

P1_KEYS = ("port", "listenaddress", "addressfamily", "pubkeyauthentication", "passwordauthentication", "strictmodes",
           "authorizedkeysfile", "allowtcpforwarding", "gatewayports", "allowstreamlocalforwarding", "permitopen",
           "permitlisten", "disableforwarding", "allowgroups", "denygroups", "allowusers", "denyusers", "subsystem",
           "loglevel", "syslogfacility", "maxsessions", "maxstartups", "clientaliveinterval", "clientalivecountmax",
           "tcpkeepalive", "permituserenvironment", "x11forwarding", "logingracetime", "maxauthtries")


def programdata_state() -> dict:
    out = {"exists": L.PD_SSH.exists()}
    if L.PD_SSH.exists():
        out["entries"] = sorted(p.name for p in L.PD_SSH.iterdir())
        if L.SSHD_CONFIG.exists():
            sec = g1win.file_security(str(L.SSHD_CONFIG))
            out["sshd_config_security"] = {k: sec.get(k) for k in ("owner", "sddl", "label")}
    return out


def read_banner(port: int = 22) -> str:
    try:
        s = L.connect(port, timeout=5)
    except OSError as e:
        return f"error: {type(e).__name__}: {e}"
    try:
        s.settimeout(5)
        return s.recv(256).decode("latin-1").strip()
    except OSError as e:
        return f"error: {type(e).__name__}: {e}"
    finally:
        s.close()


def active_lines(text: str) -> list:
    return [x.rstrip() for x in text.splitlines() if x.strip() and not x.strip().startswith("#")]


PS = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
SVC_SELECT = "Select-Object Name,@{n='Status';e={[string]$_.Status}},@{n='StartType';e={[string]$_.StartType}}"
RULE_SELECT = ("Select-Object Name,@{n='Enabled';e={[string]$_.Enabled}},@{n='Profile';e={[string]$_.Profile}},"
               "@{n='Direction';e={[string]$_.Direction}},@{n='Action';e={[string]$_.Action}}")
CATEGORY_SELECT = "Select-Object Name,InterfaceAlias,@{n='NetworkCategory';e={[string]$_.NetworkCategory}}"


def p1(ctx, rec):
    rec.declare("sshd_listening", "the OpenSSH Server capability is present (or installs) and sshd listens on 22 "
                                  "after Start-Service")
    rec.declare("effective_config", "sshd -T prints the effective configuration")
    rec.declare("forwarding_defaults", "default AllowTcpForwarding yes and GatewayPorts no")
    rec.declare("admin_keys_match_block", "the default sshd_config sends members of Administrators to "
                                          "__PROGRAMDATA__/ssh/administrators_authorized_keys")
    rec.declare("status_as_standard_user", "a standard user (B) can read the sshd service state with sc query")
    with rec.step("before"):
        rec.obs("capability_before", L.ps_json("Get-WindowsCapability -Online -Name OpenSSH.Server* | "
                                               "Select-Object Name,@{n='State';e={[string]$_.State}}", 240))
    svc = L.ps_json(f"Get-Service sshd -ErrorAction SilentlyContinue | {SVC_SELECT}")
    rec.obs("service_before", svc)
    rec.obs("programdata_before", programdata_state())
    if not (isinstance(svc, dict) and svc.get("Name")):
        with rec.step("install"):
            t0 = time.monotonic()
            r = L.ps("Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0 | Out-String", 480)
            rec.obs("install", {"result": L.brief(r, 800), "seconds": round(time.monotonic() - t0, 1)})
    with rec.step("start"):
        t0 = time.monotonic()
        r1 = L.ps("Set-Service sshd -StartupType Manual -ErrorAction Stop", 60)
        r2 = L.ps("Start-Service sshd -ErrorAction Stop", 120)
        rec.obs("start", {"set_service": L.brief(r1, 400), "start_service": L.brief(r2, 600),
                          "listening_after_s": ctx.sshd.wait_listening(60),
                          "seconds": round(time.monotonic() - t0, 2)})
    rows = ctx.sshd.listening()
    rec.check("sshd_listening", bool(rows), {"listen_rows": rows, "service_after": ctx.sshd.status()})
    rec.obs("programdata_after", programdata_state())
    rec.info("banner_and_versions", {
        "banner": read_banner(22),
        "ssh_V": L.clip(L.run([L.SSH_EXE, "-V"], timeout=30)["stderr"].strip(), 200),
        "sshd_file_version": L.ps("(Get-Item $env:SystemRoot\\System32\\OpenSSH\\sshd.exe).VersionInfo.FileVersion",
                                  60)["stdout"].strip()})
    with rec.step("effective"):
        eff = ctx.sshd.effective()
        conf = eff["config"]
        rec.check("effective_config", eff["rc"] == 0 and "port" in conf,
                  {"rc": eff["rc"], "stderr": eff["stderr"], "keys": {k: conf.get(k) for k in P1_KEYS}})
        per_user = {}
        for acct in ("A", "B"):
            e = ctx.sshd.effective(ctx.state[acct]["name"])
            per_user[acct] = {"rc": e["rc"], "stderr": e["stderr"],
                              "keys": {k: e["config"].get(k) for k in ("authorizedkeysfile", "allowtcpforwarding",
                                                                       "gatewayports", "permitlisten", "permitopen",
                                                                       "strictmodes", "pubkeyauthentication")}}
        rec.obs("effective_per_user", per_user)
        fwd, gw = conf.get("allowtcpforwarding"), conf.get("gatewayports")
        rec.check("forwarding_defaults", (fwd == "yes" and gw == "no") if fwd else None,
                  {"allowtcpforwarding": fwd, "gatewayports": gw, "permitlisten": conf.get("permitlisten"),
                   "permitopen": conf.get("permitopen"), "allowstreamlocalforwarding":
                       conf.get("allowstreamlocalforwarding")})
        rec.info("auth_defaults", {k: conf.get(k) for k in ("pubkeyauthentication", "passwordauthentication",
                                                            "strictmodes", "authorizedkeysfile", "maxauthtries",
                                                            "logingracetime")})
        rec.info("access_groups", {
            k: conf.get(k) for k in ("allowgroups", "denygroups", "allowusers", "denyusers")} | {
            "openssh_users_group": L.ps_json("Get-LocalGroup -Name 'OpenSSH Users' -ErrorAction SilentlyContinue | "
                                             "Select-Object Name,@{n='SID';e={[string]$_.SID}}")},
            "fact: AllowGroups/DenyGroups/AllowUsers/DenyUsers in force and whether an 'OpenSSH Users' group exists")
    with rec.step("pristine_config"):
        lines = active_lines(ctx.sshd.config())
        idx = next((i for i, x in enumerate(lines) if x.strip().lower().startswith("match group administrators")),
                   None)
        block = lines[idx:idx + 3] if idx is not None else []
        rec.check("admin_keys_match_block", idx is not None and any("administrators_authorized_keys" in x
                                                                    for x in block),
                  {"active_lines": lines[:60], "match_block": block})
    with rec.step("firewall"):
        rec.info("firewall_rule", {
            "rule": L.ps_json(f"Get-NetFirewallRule -Name OpenSSH-Server-In-TCP -ErrorAction SilentlyContinue | "
                              f"{RULE_SELECT}"),
            "port_filter": L.ps_json("Get-NetFirewallRule -Name OpenSSH-Server-In-TCP -ErrorAction SilentlyContinue | "
                                     "Get-NetFirewallPortFilter | Select-Object @{n='Protocol';e={[string]$_.Protocol}},"
                                     "@{n='LocalPort';e={[string]$_.LocalPort}}"),
            "profiles": L.ps_json("Get-NetFirewallProfile | Select-Object Name,@{n='Enabled';e={[string]$_.Enabled}},"
                                  "@{n='DefaultInboundAction';e={[string]$_.DefaultInboundAction}}")},
            "fact: the inbound rule as read (not exercised by traffic: the runner's loopback is not filtered, P9)")
        rec.info("network_category", L.ps_json(f"Get-NetConnectionProfile | {CATEGORY_SELECT}"))
    rec.info("process_images", {"service_pid": pc.sshd_service_pid(), "sshd_processes": L.sshd_processes()},
             "fact: sshd process image names and parents with no session open")
    with rec.step("standard_user"):
        cmds = [{"name": "sc query sshd", "argv": ["sc.exe", "query", "sshd"], "keep": 800},
                {"name": "sc qc sshd", "argv": ["sc.exe", "qc", "sshd"], "keep": 800},
                {"name": "Get-Service sshd", "argv": PS + [f"Get-Service sshd | {SVC_SELECT} | ConvertTo-Json -Compress"]},
                {"name": "sshd -T", "argv": [str(L.SSHD_EXE), "-T"], "keep": 600},
                {"name": "type sshd_config", "argv": ["cmd.exe", "/d", "/c", "type", str(L.SSHD_CONFIG)], "keep": 300},
                {"name": "Get-NetFirewallRule",
                 "argv": PS + [f"Get-NetFirewallRule -Name OpenSSH-Server-In-TCP | {RULE_SELECT} | ConvertTo-Json -Compress"]},
                {"name": "Get-NetConnectionProfile",
                 "argv": PS + [f"Get-NetConnectionProfile | {CATEGORY_SELECT} | ConvertTo-Json -Compress"]}]
        res = ctx.actors.run("B", "run_cmds", {"cmds": cmds}, timeout=240)
        results = {r.get("name"): r for r in (res.get("results") or [])}
        sc = results.get("sc query sshd") or {}
        rec.check("status_as_standard_user", (sc.get("rc") == 0 and "RUNNING" in (sc.get("stdout") or ""))
                  if results else None, {"identity": res.get("identity"), "results": results, "error": res.get("error")})


# ============================================================================= P2 / P2b

def open_sessions(ctx, rec, plan, door, rtarget_for, extra_wsl: str = "") -> tuple:
    """plan: [(key, acct, via)]. Each session gets -L 127.0.0.1:LP->127.0.0.1:D and -R 127.0.0.1:0->target;
    one -L connection and one -R connection are opened and held. Returns ({key: (Session, info)}, sockets)."""
    sessions, socks, generation = {}, [], {}
    for key, acct, via in plan:
        with rec.step(f"session_{key}"):
            generation[acct] = generation.get(acct, 0) + 1
            s = pc.Session(ctx, key, acct, lp=L.free_port(), dport=door.port, rtarget=rtarget_for(via), via=via,
                           generation=generation[acct], extra_wsl=extra_wsl if via == "wsl" else "")
            info = s.start()
            sL, entry, row, err = pc.connect_through_L(s.lp, door)
            socks.append(sL)
            info["L"] = {"door_entry": entry, "connector_row": row, "error": err}
            info["connector_pid"] = row["pid"] if row else None
            if s.R:
                sR, cport, owner, err = pc.connect_R(s.R)
                socks.append(sR)
                info["R_accept"] = {"client_port": cport, "server_row_owner": owner, "error": err}
            info["listener_pid"] = s.listener_pid
            info["listener_birth"] = g1win.birth(s.listener_pid) if s.listener_pid else ""
            sessions[key] = (s, info)
            rec.obs(f"session_{key}", info)
    return sessions, socks


def session_checks(ctx, rec, sessions: dict, layout: dict, svc) -> None:
    for key, (s, info) in sessions.items():
        name = ctx.state[s.acct]["name"]
        lpid, cpid = info.get("listener_pid"), info.get("connector_pid")
        dl, dc = layout.get(str(lpid)) or {}, layout.get(str(cpid)) or {}

        def own(pid, d):
            return pid != svc and pc.account_matches(d.get("token_user") or d.get("wts_user"), name)

        rec.check(f"{key}_R_listener_process", own(lpid, dl) if lpid else None,
                  {"R": s.R, "listener_pids": s.listener_pids, "process": dl, "service_pid": svc,
                   "generation": s.generation, "announcer": info.get("announcer")},
                  "the -R listener belongs to a per-session process running as the session's account (not the sshd "
                  "service process, not SYSTEM)")
        rec.check(f"{key}_L_connector_process", own(cpid, dc) if cpid else None,
                  {"connector_row": (info.get("L") or {}).get("connector_row"), "process": dc,
                   "same_as_R_listener": cpid == lpid if cpid else None},
                  "the -L connection that reaches D comes from a per-session process running as the session's account")
        acc = (info.get("R_accept") or {}).get("server_row_owner")
        rec.check(f"{key}_R_accepted_by_listener", (acc == lpid) if (acc is not None and lpid) else None,
                  {"server_row_owner": acc, "listener_pid": lpid},
                  "the accepted -R connection's server-side row is owned by the listener's PID")


def acceptor_trials(rec, key: str, R: int, lpid: int, n_product: int = 100, n_combined: int = 50) -> None:
    fr = L.first_read_visibility(R, lpid, n_product, product=True)
    fc = L.first_read_visibility(R, lpid, n_combined, product=False)
    connected = fr["trials"] - fr["connect_errors"]
    if connected < 0.9 * fr["trials"] or fc["trials"] - fc["connect_errors"] < 0.9 * fc["trials"]:
        verdict = None
    else:
        verdict = (fr["visible"] == connected and fr["misses_with_other_owner"] == 0
                   and fc["misses_with_other_owner"] == 0 and fc["never_visible_within_cap"] == 0)
    rec.check(f"{key}_listener_equals_acceptor", verdict, {"product_read": fr, "combined_read": fc},
              f"over {n_product} (product read) + {n_combined} (combined read) fresh connections the accepted row's "
              "owner is always the listener PID, at the first read or within 0.25 s; never another PID")


def readers_check(ctx, rec, sessions: dict, door, extra_pids, readers) -> dict:
    ports = [door.port] + [s.R for s, _ in sessions.values() if s.R]
    pids = set(extra_pids)
    expect = []
    for key, (s, info) in sessions.items():
        lpid = info.get("listener_pid")
        if s.R and lpid:
            pids.add(lpid)
            expect.append({"what": f"{key} -R listener", "state": "LISTEN", "lport": s.R, "pid": lpid})
            cport = (info.get("R_accept") or {}).get("client_port")
            if cport:
                expect.append({"what": f"{key} accepted -R connection", "state": "ESTABLISHED", "lport": s.R,
                               "rport": cport, "pid": lpid})
        row = (info.get("L") or {}).get("connector_row")
        if row:
            pids.add(row["pid"])
            expect.append({"what": f"{key} -L connection to D", "state": "ESTABLISHED", "lport": row["lport"],
                           "rport": door.port, "pid": row["pid"]})
    pids.discard(None)
    views = {"elevated": pc.elevated_view(ports, pids)}
    for acct in readers:
        views[acct] = pc.read_as(ctx, acct, ports, pids)
    judged = {}
    for reader, view in views.items():
        j = pc.judge_reader(view, expect, pids)
        judged[reader] = j
        verdict = None if not j["control_seen"] or not j["rows"] else all(r["ok"] for r in j["rows"])
        rec.check(f"reader_{reader}_sees_rows", verdict,
                  dict(j, identity=((view or {}).get("identity") or {}).get("token")),
                  f"reading as {reader}: its own control listener is visible (positive control) and every expected "
                  "session row shows the right PID")
    for reader, acct in (("Am", "A"), ("B", "B")):
        if reader not in judged:
            continue
        mine = [info["listener_pid"] for _, (s, info) in sessions.items() if s.acct == acct and info.get("listener_pid")]
        j = judged[reader]
        verdict = None if not j["control_seen"] or not mine else all(
            (j["processes"].get(str(p)) or {}).get("creation_filetime") for p in mine)
        observed = {"pids": mine, "processes": {str(p): j["processes"].get(str(p)) for p in mine}}
        if reader == "Am":
            # Run 2 (RESULTS.md run 2, R2-3): an administrator's SSH session runs with the full token (High IL,
            # default DACL for Administrators + SYSTEM), so the same account's medium process gets winerror 5.
            # No planned check needs this direction: the host checks the return port by rows + TLS pin (PLAN §2.4),
            # and the CLI gate reads the medium main from the elevated session (P3 identity_A_session_vs_own_main).
            rec.info("reader_Am_reads_own_session_birth", dict(observed, readable=verdict),
                     "fact: whether A's medium (non-elevated) process can open A's elevated SSH session processes "
                     "and read their creation time; a planned check must not depend on it")
            continue
        rec.check(f"reader_{reader}_reads_own_session_birth", verdict, observed,
                  f"{reader} opens its own account's session processes and reads their creation time (the product's "
                  "birth check from a non-elevated process)")
    rec.info("visibility_matrix", {r: j["processes"] for r, j in judged.items()},
             "fact: per reader, which PIDs open and whether creation time and token user are readable")
    return judged


def p2(ctx, rec):
    for cid in ("A1_R_listener_process", "A1_L_connector_process", "B1_R_listener_process", "B1_L_connector_process",
                "A1_listener_equals_acceptor", "B1_listener_equals_acceptor", "sessions_distinct",
                "reader_Am_sees_rows", "reader_B_sees_rows", "reader_C_sees_rows", "reader_elevated_sees_rows",
                "reader_B_reads_own_session_birth", "reconnect_new_generation"):
        rec.declare(cid, "see the check's own expectation once observed")
    via = "wsl" if ctx.wsl is not None else "win"
    rec.obs("opener", {"via": via, "note": "WSL1 Linux ssh when available, else Windows ssh.exe run as A"})
    door = pc.WinDoor("p2-door-D")
    rdoor = pc.WinDoor("p2-rtarget")
    wsl_door = None
    if via == "wsl":
        wsl_door = pc.wsl_door(ctx, "p2-rdoor", "p2-wsl-door")
        rec.obs("wsl_door", {"path": wsl_door[0], "ready": wsl_door[2]})

    def rtarget_for(v):
        return wsl_door[0] if v == "wsl" else f"127.0.0.1:{rdoor.port}"

    svc = pc.sshd_service_pid()
    before = L.sshd_processes()
    plan = [("A1", "A", via), ("A2", "A", via), ("B1", "B", via), ("W1", "A", "win")]
    sessions, socks = {}, []
    try:
        sessions, socks = open_sessions(ctx, rec, plan, door, rtarget_for)
        after = L.sshd_processes()
        pids = {svc} | {i.get("listener_pid") for _, i in sessions.values()} | {i.get("connector_pid")
                                                                            for _, i in sessions.values()}
        pids.discard(None)
        layout = pc.describe_pids(pids)
        rec.obs("layout", {"service_pid": svc, "processes": layout,
                           "sshd_processes_new": [p for p in after if p["pid"] not in {q["pid"] for q in before}],
                           "table_reads": {"combined": g1win.TABLE_READ, "product": g1win.PRODUCT_READ}})
        session_checks(ctx, rec, sessions, layout, svc)
        lps = [i.get("listener_pid") for _, i in sessions.values()]
        rec.check("sessions_distinct", (len(set(lps)) == len(lps) and svc not in lps) if all(lps) else None,
                  {k: {"account": s.acct, "generation": s.generation, "R": s.R, "listener_pid": i.get("listener_pid"),
                       "listener_birth": i.get("listener_birth")} for k, (s, i) in sessions.items()},
                  "two concurrent sessions of the same account and one of another account each have their own "
                  "per-session process (distinct PIDs, none is the service)")
        with rec.step("readers"):
            readers_check(ctx, rec, sessions, door, {svc}, ("Am", "B", "C"))
        for key in ("A1", "B1"):
            if key in sessions:
                s, info = sessions[key]
                if s.R and info.get("listener_pid"):
                    with rec.step(f"trials_{key}"):
                        acceptor_trials(rec, key, s.R, info["listener_pid"])
        with rec.step("reconnect"):
            s1, i1 = sessions["A1"]
            old_pid, old_birth, old_R = i1.get("listener_pid"), i1.get("listener_birth"), s1.R
            killed = s1.kill()
            t0, gone_ms = time.monotonic(), None
            while old_pid and time.monotonic() - t0 < 30:
                if g1win.pid_state(old_pid, int(old_birth) if old_birth else None) != "alive":
                    gone_ms = round((time.monotonic() - t0) * 1000, 1)
                    break
                time.sleep(0.05)
            released_ms = pc.wait_no_listen(old_R, 30) if old_R else None
            s3 = pc.Session(ctx, "A1r", "A", lp=L.free_port(), dport=door.port, rtarget=rtarget_for(via), via=via,
                            generation=sum(1 for _, (s, _i) in sessions.items() if s.acct == "A") + 1)
            info3 = s3.start()
            sessions["A1r"] = (s3, info3)
            new_pid = s3.listener_pid
            rec.check("reconnect_new_generation", (new_pid != old_pid and gone_ms is not None) if new_pid else None,
                      {"old": {"pid": old_pid, "birth": old_birth, "R": old_R, "kill": killed,
                               "process_gone_ms": gone_ms, "R_released_ms": released_ms},
                       "new": {"generation": s3.generation, "pid": new_pid, "birth": g1win.birth(new_pid) if new_pid
                               else "", "R": s3.R, "process": pc.describe_pids([new_pid]) if new_pid else None}},
                      "after the client dies, the old per-session process goes away and the reconnect (next "
                      "generation of the same account) gets a new process with a new PID and birth")
    finally:
        pc.close_all(socks)
        for s, _ in sessions.values():
            try:
                s.kill()
            except Exception:  # noqa: BLE001
                pass
        if wsl_door:
            pc.stop_wsl_door(ctx, wsl_door[0], wsl_door[1])
        door.close()
        rdoor.close()


LATEST_CFG = L.GATE1 / "latest-cfg"
LATEST_SERVICE = "gate1sshdlatest"
LATEST_PORT = 2222


def install_latest(ctx, rec) -> dict:
    """The newest Win32-OpenSSH release (downloaded by the workflow into C:\\gate1\\openssh-latest) as a second
    service on 127.0.0.1:2222 with its own host key; administrators keep the shared administrators keys file."""
    root = L.GATE1 / "openssh-latest"
    out = {"source": L.read_json(root / "source.json")}
    exe = next(iter(sorted(root.rglob("sshd.exe"))), None) if root.exists() else None
    if exe is None:
        out["error"] = "no downloaded release (see the workflow step outcome): " + str(ctx.state.get(
            "latest_openssh_outcome"))
        return out
    d = exe.parent
    out["dir"] = str(d)
    out["files"] = sorted(p.name for p in d.glob("*.exe"))
    out["ssh_V"] = L.clip(L.run([d / "ssh.exe", "-V"], timeout=30)["stderr"].strip(), 200)
    LATEST_CFG.mkdir(parents=True, exist_ok=True)
    out["cfg_acl"] = L.brief(L.run(["icacls.exe", str(LATEST_CFG), "/inheritance:r", "/grant:r",
                                    "*S-1-5-32-544:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F"], timeout=60), 300)
    key = LATEST_CFG / "host_ed25519"
    for p in (key, Path(str(key) + ".pub")):
        if p.exists():
            p.unlink()
    out["hostkey"] = L.brief(L.run([d / "ssh-keygen.exe", "-q", "-t", "ed25519", "-N", "", "-f", key], timeout=60), 300)
    # Run 2: the service (LocalSystem) refused the key: "Permissions for 'C:/gate1/latest-cfg/host_ed25519' are too
    # open ... no hostkeys available" (sshd -E log), while the foreground sshd -d as runneradmin loaded it. ssh-keygen
    # gives the creating user an explicit ACE; for sshd running as SYSTEM that user is "others". Reset the key to the
    # directory's inherited SYSTEM + Administrators ACL and make Administrators the owner, as the in-box keys are.
    out["hostkey_acl"] = L.brief(L.run(["icacls.exe", str(key), "/reset"], timeout=60), 300)
    out["hostkey_owner"] = L.brief(L.run(["icacls.exe", str(key), "/setowner", "*S-1-5-32-544"], timeout=60), 300)
    out["hostkey_acl_after"] = L.clip(L.run(["icacls.exe", str(key)], timeout=60)["stdout"], 600)
    cfg = LATEST_CFG / "sshd_config"
    cfg.write_text("\r\n".join([
        f"Port {LATEST_PORT}", "ListenAddress 127.0.0.1", f"HostKey {key.as_posix()}",
        "AuthorizedKeysFile .ssh/authorized_keys", "PubkeyAuthentication yes", "PasswordAuthentication no",
        "Subsystem sftp sftp-server.exe", "Match Group administrators",
        "       AuthorizedKeysFile __PROGRAMDATA__/ssh/administrators_authorized_keys", ""]), encoding="ascii")
    out["config_test"] = L.brief(L.run([exe, "-t", "-f", cfg], timeout=60), 600)
    log = LATEST_CFG / "sshd-latest.log"
    with contextlib.suppress(OSError):
        log.unlink()
    t0 = time.time()
    # Run 1: Start-Service failed with no reason recorded. -E sends sshd's own log to a file; on failure the
    # SCM events, the service configuration and a short foreground `sshd -d` say why.
    out["create"] = L.brief(L.ps(f"New-Service -Name {LATEST_SERVICE} -BinaryPathName '{exe} -E {log} -f {cfg}' "
                                 "-StartupType Manual -ErrorAction Stop | Out-Null; "
                                 f"Start-Service {LATEST_SERVICE} -ErrorAction Stop; 'started'", 120), 600)
    pids, rows = pc.wait_listen(LATEST_PORT, 30)
    out["listen_rows"] = rows
    out["service_pid"] = pids[0] if len(pids) == 1 else pids
    if not rows:
        out["diagnostics"] = latest_start_diagnostics(exe, cfg, log, t0)
    if rows and ctx.wsl is not None:
        ks = ctx.wsl.run(f"ssh-keyscan -t ed25519 -p {LATEST_PORT} 127.0.0.1 2>/dev/null >> /tmp/gate1/known_hosts; "
                         f"grep -c '{LATEST_PORT}' /tmp/gate1/known_hosts", user="opener", timeout=60)
        out["known_hosts"] = ks["stdout"].strip()
    return out


def latest_start_diagnostics(exe: Path, cfg: Path, log: Path, t0: float) -> dict:
    diag = {"sc_qc": L.clip(L.run(["sc.exe", "qc", LATEST_SERVICE], timeout=30)["stdout"], 1200),
            "sc_query": L.clip(L.run(["sc.exe", "query", LATEST_SERVICE], timeout=30)["stdout"], 800)}
    try:
        diag["sshd_E_log"] = L.clip(log.read_text(encoding="utf-8", errors="replace")[-3000:], 3000)
    except OSError as e:
        diag["sshd_E_log"] = f"unreadable: {e}"
    minutes = max(2, int((time.time() - t0) / 60) + 2)
    diag["scm_events"] = L.ps_json(
        f"Get-WinEvent -FilterHashtable @{{LogName='System'; StartTime=(Get-Date).AddMinutes(-{minutes})}} "
        "-ErrorAction SilentlyContinue | Where-Object { $_.ProviderName -match 'Service Control Manager|sshd' } | "
        "Select-Object -First 12 TimeCreated, Id, ProviderName, Message")
    diag["application_events"] = L.ps_json(
        f"Get-WinEvent -FilterHashtable @{{LogName='Application'; StartTime=(Get-Date).AddMinutes(-{minutes})}} "
        "-ErrorAction SilentlyContinue | Where-Object { $_.ProviderName -match 'sshd|Application Error|OpenSSH' } | "
        "Select-Object -First 8 TimeCreated, Id, ProviderName, Message")
    diag["openssh_operational"] = L.ps_json(
        "Get-WinEvent -LogName 'OpenSSH/Operational' -MaxEvents 12 -ErrorAction SilentlyContinue | "
        "Select-Object TimeCreated, Id, Message")
    # sshd -d (debug, single connection, foreground as the elevated runner account) for a few seconds
    p = subprocess.Popen([str(exe), "-d", "-f", str(cfg)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, creationflags=L.NO_WINDOW)
    try:
        pids, rows = pc.wait_listen(LATEST_PORT, 8)
        diag["foreground_listens"] = bool(rows)
    finally:
        if p.poll() is None:
            p.kill()
        text = p.communicate(timeout=15)[0]
    diag["foreground_rc"] = p.returncode
    diag["foreground_output"] = L.clip(L.dec(text)[-3000:], 3000)
    return diag


def p2b(ctx, rec):
    rec.declare("latest_service_up", "the newest Win32-OpenSSH release runs as a second service on 127.0.0.1:2222")
    if ctx.wsl is None:
        rec.check("latest_service_up", None, {"why": "P2b needs the WSL opener (ssh -p 2222 with its own known_hosts)"})
        return
    with rec.step("install"):
        inst = install_latest(ctx, rec)
        rec.obs("install", inst)
    if not inst.get("listen_rows"):
        rec.check("latest_service_up", None, {"why": inst.get("error") or "the second service did not listen",
                                              "install": inst})
        return
    rec.check("latest_service_up", True, {"version": inst.get("ssh_V"), "files": inst.get("files"),
                                          "service_pid": inst.get("service_pid")})
    door = pc.WinDoor("p2b-door-D")
    wsl_door = pc.wsl_door(ctx, "p2b-rdoor", "p2b-wsl-door")
    svc = inst.get("service_pid") if isinstance(inst.get("service_pid"), int) else None
    sessions, socks = {}, []
    try:
        before = L.sshd_processes()
        sessions, socks = open_sessions(ctx, rec, [("LA1", "A", "wsl"), ("LB1", "B", "wsl")], door,
                                        lambda v: wsl_door[0], extra_wsl=f"-p {LATEST_PORT}")
        after = L.sshd_processes()
        pids = {svc} | {i.get("listener_pid") for _, i in sessions.values()} | {i.get("connector_pid")
                                                                            for _, i in sessions.values()}
        pids.discard(None)
        layout = pc.describe_pids(pids)
        rec.info("latest_layout", {"service_pid": svc, "processes": layout,
                                   "new_processes": [p for p in after if p["pid"] not in {q["pid"] for q in before}]},
                 "fact: which images (sshd.exe, sshd-session.exe, sshd-auth.exe) exist per session, their parents "
                 "and accounts")
        session_checks(ctx, rec, sessions, layout, svc)
        with rec.step("readers"):
            readers_check(ctx, rec, sessions, door, {svc} if svc else set(), ("Am",))
        for key in ("LA1", "LB1"):
            if key in sessions:
                s, info = sessions[key]
                if s.R and info.get("listener_pid"):
                    with rec.step(f"trials_{key}"):
                        acceptor_trials(rec, key, s.R, info["listener_pid"], 60, 30)
    finally:
        pc.close_all(socks)
        for s, _ in sessions.values():
            try:
                s.kill()
            except Exception:  # noqa: BLE001
                pass
        pc.stop_wsl_door(ctx, wsl_door[0], wsl_door[1])
        door.close()
        rec.obs("latest_removed", L.brief(L.ps(f"Stop-Service {LATEST_SERVICE} -Force -ErrorAction SilentlyContinue; "
                                               f"sc.exe delete {LATEST_SERVICE} | Out-Null; 'removed'", 90), 200))


# ============================================================================= P3

def identity_of(res: dict) -> dict:
    return (((res or {}).get("cli") or {}).get("identity")) or {}


def p3(ctx, rec):
    for cid, exp in (
            ("shim_found_A", "in an SSH session as A, `where ouroboros` finds %LOCALAPPDATA%\\Ouroboros\\bin\\"
                             "ouroboros.cmd and a bare `ouroboros` runs it"),
            ("shim_found_B", "the same in an SSH session as B"),
            ("identity_A_session_vs_own_main", "the CLI in A's elevated SSH session resolves A's data root and port "
                                               "file and proves A's running (medium) main server is that root's"),
            ("identity_B_session_vs_own_main", "the same for B's session and B's main server"),
            ("login_account_differs_from_app_account", "with the app running only as A, a CLI in B's session resolves "
                                                       "B's own data root and finds no main of its own"),
            ("user_level_data_dir", "a user-level OUROBOROS_DATA_DIR reaches a new SSH session and the CLI proves the "
                                    "main server started with it"),
            ("squatter_control", "negative control: with A's main stopped and C on its port, serves_data_root does not "
                                 "call C 'main'")):
        rec.declare(cid, exp)
    mains = {}
    try:
        with rec.step("mains"):
            for acct in ("Am", "B"):
                run = ctx.actors.start(acct, "main_server", {}, deadline_s=420)
                mains[acct] = (run, run.ready(40))
            rec.obs("mains", {a: r for a, (_, r) in mains.items()})
        for acct in ("A", "B"):
            with rec.step(f"session_{acct}"):
                why = shim_missing(ctx, acct)
                if why:
                    rec.check(f"shim_found_{acct}", None, {"why": why})
                    rec.check(f"identity_{acct}_session_vs_own_main", None, {"why": why})
                    continue
                where = L.win_ssh(ctx.state, "where ouroboros", user=ctx.state[acct]["name"])
                res = pc.cli_win(ctx, acct, "ouroboros link --probe-identity --probe-exit 0")
                found = shim(ctx, acct).lower() in text_of(where).lower()
                cli = res.get("cli")
                rec.check(f"shim_found_{acct}", found and cli is not None,
                          {"where": {"rc": where["rc"], "stdout": text_of(where)[:600],
                                     "stderr": L.clip(where["stderr"], 300)},
                           "bare_call": {"rc": res.get("rc"), "stderr": res.get("stderr"),
                                         "stdout_head": None if cli else res.get("stdout_head")}})
                rec.info(f"session_env_{acct}", {"env": (cli or {}).get("env"), "token": (cli or {}).get("token"),
                                                 "admin": (cli or {}).get("admin"),
                                                 "parents": (cli or {}).get("parents")},
                         "fact: PATH, %LOCALAPPDATA%, %APPDATA%, profile, integrity and elevation inside the session")
                if cli is None:  # the bare name was not found: the identity check through the absolute path
                    res = pc.cli_win(ctx, acct, f"{shim(ctx, acct)} link --probe-identity --probe-exit 0")
                ident = identity_of(res)
                rec.check(f"identity_{acct}_session_vs_own_main",
                          str(ident.get("verdict", "")).startswith("main") if ident else None, ident)
        with rec.step("other_account"):
            run_b, _ = mains.pop("B")
            stopped = run_b.stop()
            res = pc.cli_win(ctx, "B", f"{shim(ctx, 'B')} link --probe-identity --probe-exit 0")
            ident = identity_of(res)
            root = str((ident.get("roots") or {}).get("data_root", ""))
            own_root = bool(root) and root.lower().startswith(str(ctx.B.get("profile") or "?").lower())
            rec.check("login_account_differs_from_app_account",
                      (own_root and not str(ident.get("verdict", "")).startswith("main")) if ident else None,
                      {"identity": ident, "app_running_as": "A (medium)", "login": "B",
                       "B_main_stopped": {"served": stopped.get("served")}})
        with rec.step("user_data_dir"):
            alt = str(L.WORK / "Am" / "alt-data")
            set1 = ctx.actors.run("Am", "set_user_env", {"name": "OUROBOROS_DATA_DIR", "value": alt}, timeout=60)
            run2 = ctx.actors.start("Am", "main_server", {}, deadline_s=240)
            ready2 = run2.ready(40)
            try:
                res = pc.cli_win(ctx, "A", f"{shim(ctx, 'A')} link --probe-identity --probe-exit 0")
            finally:
                stop2 = run2.stop()
                unset = ctx.actors.run("Am", "set_user_env", {"name": "OUROBOROS_DATA_DIR", "value": None}, timeout=60)
            ident = identity_of(res)
            resolved = (ident.get("roots") or {}).get("data_root")
            ok = bool(resolved) and os.path.normcase(resolved) == os.path.normcase(alt) and str(
                ident.get("verdict", "")).startswith("main")
            rec.check("user_level_data_dir", ok if ident else None,
                      {"alt": alt, "set": {k: set1.get(k) for k in ("set", "error", "exit_code")},
                       "main_ready": ready2, "identity": ident, "main_served": stop2.get("served"),
                       "unset": {k: unset.get(k) for k in ("deleted", "error", "exit_code")}})
        with rec.step("squatter"):
            run_a, ready_a = mains.pop("Am")
            port = (ready_a or {}).get("port")
            stopped = run_a.stop()
            binds = []
            for option in ("plain", "SO_REUSEADDR"):  # a TIME_WAIT row of the old main may refuse the plain bind
                sq = ctx.actors.start("C", "squat", {"host": "127.0.0.1", "port": port, "option": option},
                                      deadline_s=120)
                sready = sq.ready(20) or {}
                binds.append({k: sready.get(k) for k in ("option", "bound", "winerror", "error", "pid")})
                if sready.get("bound"):
                    break
                sq.stop()
            res = (pc.cli_win(ctx, "A", f"{shim(ctx, 'A')} link --probe-identity --probe-exit 0")
                   if sready.get("bound") else {})
            sres = sq.stop() if sready.get("bound") else {}
            ident = identity_of(res)
            health = ident.get("health") or {}
            reached_c = health.get("accepted_by_pid") == sready.get("pid") and bool(sres.get("accepted"))
            rec.check("squatter_control",
                      ((ident.get("serves_data_root") or {}).get("identity") != "main") if reached_c else None,
                      {"port": port, "main_stopped": {"served": stopped.get("served")}, "binds": binds, "squat": sready,
                       "squat_accepted": len(sres.get("accepted") or []), "health": health,
                       "serves_data_root": ident.get("serves_data_root"), "verdict": ident.get("verdict")})
            rec.info("health_only_reaches_squatter", {"status": health.get("status"), "body_head":
                                                      health.get("body_head"), "accepted_by_pid":
                                                      health.get("accepted_by_pid"), "c_pid": sready.get("pid")},
                     "fact: what a plain GET /api/health (every CLI command's first request) gets from the squatter")
    finally:
        for run, _ in mains.values():
            try:
                run.stop()
            except Exception:  # noqa: BLE001
                pass


# ============================================================================= P4

SHELLS = (("cmd", None), ("powershell", r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"),
          ("pwsh", r"C:\Program Files\PowerShell\7\pwsh.exe"), ("bash", r"C:\Program Files\Git\bin\bash.exe"))
DIALECT = "echo %OS% $PSHOME $BASH_VERSION"


def p4_forms(code: int) -> dict:
    args = f"link --stdin-json --probe-exit {code}"
    ps_path = '"$env:LOCALAPPDATA\\Ouroboros\\bin\\ouroboros.cmd"'
    return {"F1_bare": f"ouroboros {args}",
            "F2_cmd_c": f"cmd /d /c ouroboros {args}",
            "F3_ps_call": f"& {ps_path} {args}",
            "F4_ps_call_exit": f"& {ps_path} {args}; exit $LASTEXITCODE",
            "F5_cmd_c_fullpath": 'cmd /d /c ""%LOCALAPPDATA%\\Ouroboros\\bin\\ouroboros.cmd" ' + args + '"'}


def p4_call(ctx, client: str, command: str, stdin: bytes) -> dict:
    if client == "wsl":
        return pc.cli_wsl(ctx, "A", command, stdin, 60)
    return pc.cli_win(ctx, "A", command, stdin, 60)


def p4_eval(res: dict, code: int, argv: list, with_stdin: bool = True) -> dict:
    cli = res.get("cli")
    out = {"rc": res.get("rc"), "ran": cli is not None, "exit_ok": res.get("rc") == code}
    if cli is not None:
        out["argv"] = cli.get("argv")
        out["argv_ok"] = cli.get("argv") == argv
        out["pad_ok"] = cli.get("pad_ok")
        if with_stdin:
            out["stdin"] = pc.stdin_intact(res)
    else:
        out["stdout_head"] = res.get("stdout_head")
    out["stderr"] = L.clip(res.get("stderr"), 300)
    out["ok"] = bool(cli is not None and out.get("argv_ok") and out["exit_ok"] and out.get("pad_ok")
                     and (not with_stdin or out["stdin"]["bytes_equal"]))
    return out


def local_launchers(ctx) -> dict:
    """The .cmd shim launched on this machine (no SSH): exit-code propagation per launcher (A elevated)."""
    sh = str(Path(os.environ.get("LOCALAPPDATA", "")) / "Ouroboros" / "bin" / "ouroboros.cmd")
    out = {"shim": sh}
    for code in (3, 0):
        variants = {
            "createprocess_list": [sh, "link", "--probe-exit", str(code)],
            "cmd_d_c_list": ["cmd.exe", "/d", "/c", sh, "link", "--probe-exit", str(code)],
            "cmd_s_c_string": f'cmd.exe /d /s /c ""{sh}" link --probe-exit {code}"',
            "ps51_call_exit": PS + [f"& '{sh}' link --probe-exit {code}; exit $LASTEXITCODE"],
            "ps51_call_noexit": PS + [f"& '{sh}' link --probe-exit {code}"],
            "bundle_shim_direct": [str(L.BUNDLE_BIN / "ouroboros.cmd"), "link", "--probe-exit", str(code)]}
        for name, argv in variants.items():
            t0 = time.monotonic()
            try:
                p = subprocess.run(argv, capture_output=True, timeout=60, creationflags=L.NO_WINDOW,
                                   stdin=subprocess.DEVNULL)
                cli = L.cli_json(p.stdout)
                out[f"{name}/{code}"] = {"rc": p.returncode, "ran": cli is not None,
                                         "cli_exit_code": (cli or {}).get("exit_code"),
                                         "exit_ok": p.returncode == code, "stderr": L.clip(L.dec(p.stderr), 200),
                                         "seconds": round(time.monotonic() - t0, 2)}
            except (OSError, subprocess.TimeoutExpired) as e:
                out[f"{name}/{code}"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return out


def ps51_pipes(ctx) -> dict:
    """UTF-8 JSON (Cyrillic) piped from Windows PowerShell 5.1 into the .cmd shim, three $OutputEncoding settings."""
    sh = str(Path(os.environ.get("LOCALAPPDATA", "")) / "Ouroboros" / "bin" / "ouroboros.cmd")
    jf = L.WORK / "A" / "p4-stdin.json"
    jf.write_bytes(pc.STDIN_BYTES)
    read = f"$j = Get-Content -Raw -Encoding UTF8 -LiteralPath '{jf}'; "
    tail = f"$j | & '{sh}' link --stdin-json --probe-exit 0; exit $LASTEXITCODE"
    variants = {"default_OutputEncoding": read + tail,
                "utf8_no_bom": read + "$OutputEncoding = New-Object System.Text.UTF8Encoding $false; " + tail,
                "utf8_default_class": read + "$OutputEncoding = [System.Text.Encoding]::UTF8; " + tail}
    out = {"stdin_file_sha256": L.sha(pc.STDIN_BYTES)}
    for name, script in variants.items():
        try:
            p = subprocess.run(PS + [script], capture_output=True, timeout=60, creationflags=L.NO_WINDOW,
                               stdin=subprocess.DEVNULL)
            res = {"rc": p.returncode, "cli": pc.cli_summary(L.cli_json(p.stdout))}
            out[name] = {"rc": p.returncode, "ran": res["cli"] is not None, "stdin": pc.stdin_intact(res),
                         "received": ((res["cli"] or {}).get("stdin") or {}), "stderr": L.clip(L.dec(p.stderr), 300)}
        except (OSError, subprocess.TimeoutExpired) as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return out


def p4(ctx, rec):
    rec.declare("cmd_forms", "DefaultShell unset (cmd.exe): forms F1, F2 and F5 deliver argv, the UTF-8 stdin bytes, "
                             "> 2 KB ASCII stdout and the exit code (3 and 0) from both clients")
    rec.declare("powershell_forms", "DefaultShell powershell.exe: at least F4 (& path; exit $LASTEXITCODE) delivers "
                                    "everything from both clients")
    rec.declare("dialect_distinguishable", "one neutral command (echo %OS% $PSHOME $BASH_VERSION) gives a different "
                                           "answer under every installed shell")
    rec.declare("local_launch_exit_codes", "launched locally, the .cmd shim's exit code reaches the caller through "
                                           "CreateProcess, cmd /c (list and string) and PS 5.1 with exit $LASTEXITCODE")
    rec.declare("ps51_pipe_utf8_explicit", "PS 5.1 piping the JSON with $OutputEncoding = UTF8Encoding($false) "
                                           "delivers the same JSON value")
    baseline = L.Sshd.get_default_shell()
    clients = ["win"] + (["wsl"] if ctx.wsl is not None else [])
    rec.obs("clients", {"win": "Windows ssh.exe as A", "wsl": "WSL1 Linux ssh" if ctx.wsl else "unavailable"})
    over = pc.run_deadline(300)
    matrix = {}
    try:
        for shell, path in SHELLS:
            if path and not os.path.exists(path):
                matrix[shell] = {"skipped": f"{path} is not installed on this runner"}
                continue
            with rec.step(f"shell_{shell}"):
                L.Sshd.set_default_shell(path)
                cell = {"default_shell": path or "(unset: cmd.exe)"}
                for client in clients:
                    calls = {}
                    for code in (3, 0):
                        for fname, command in p4_forms(code).items():
                            if code == 0 and fname not in ("F1_bare", "F5_cmd_c_fullpath"):
                                continue
                            if over():
                                calls[f"{fname}/{code}"] = {"skipped": "P4 time budget spent"}
                                continue
                            res = p4_call(ctx, client, command, pc.STDIN_BYTES)
                            calls[f"{fname}/{code}"] = dict(p4_eval(res, code, ["link", "--stdin-json", "--probe-exit",
                                                                                str(code)]), command=command)
                    for lname, command in (("label_double_quotes", 'ouroboros link --label "R&D box" --probe-exit 0'),
                                           ("label_single_quotes", "ouroboros link --label 'R&D box' --probe-exit 0")):
                        if over():
                            continue
                        res = p4_call(ctx, client, command, b"")
                        calls[lname] = dict(p4_eval(res, 0, ["link", "--label", "R&D box", "--probe-exit", "0"],
                                                    with_stdin=False), command=command)
                    res = p4_call(ctx, client, DIALECT, b"")
                    calls["dialect_probe"] = {"command": DIALECT, "rc": res.get("rc"),
                                              "stdout": (res.get("stdout_head") or "").strip(),
                                              "stderr": L.clip(res.get("stderr"), 200)}
                    cell[client] = calls
                matrix[shell] = cell
                rec.obs("matrix", matrix)
    finally:
        L.Sshd.set_default_shell(baseline)
    rec.obs("matrix", matrix)

    def ok(shell, client, key):
        return ((matrix.get(shell) or {}).get(client) or {}).get(key, {}).get("ok")

    if "cmd" in matrix and clients[0] in matrix["cmd"]:
        need = [(c, f) for c in clients for f in ("F1_bare/3", "F2_cmd_c/3", "F5_cmd_c_fullpath/3", "F1_bare/0",
                                                   "F5_cmd_c_fullpath/0")]
        rec.check("cmd_forms", all(ok("cmd", c, f) for c, f in need),
                  {f"{c}:{f}": ok("cmd", c, f) for c, f in need})
    if "powershell" in matrix and clients[0] in (matrix["powershell"] or {}):
        rec.check("powershell_forms", all(ok("powershell", c, "F4_ps_call_exit/3") for c in clients),
                  {f"{c}:{f}": ok("powershell", c, f) for c in clients for f in
                   ("F1_bare/3", "F3_ps_call/3", "F4_ps_call_exit/3", "F5_cmd_c_fullpath/3")})
    universal = {}
    for c in clients:
        names = None
        for shell in matrix:
            calls = (matrix[shell] or {}).get(c)
            if not calls:
                continue
            good = {k for k, v in calls.items() if isinstance(v, dict) and v.get("ok")}
            names = good if names is None else names & good
        universal[c] = sorted(names or [])
    rec.info("universal_forms", universal, "fact: the forms that worked under every installed DefaultShell")
    dial = {}
    for c in clients:
        outs = {shell: ((matrix[shell] or {}).get(c) or {}).get("dialect_probe", {}).get("stdout")
                for shell in matrix if isinstance((matrix[shell] or {}).get(c), dict)}
        dial[c] = outs
    distinct = all(len(set(v.values())) == len(v) and len(v) > 1 for v in dial.values()) if dial else None
    rec.check("dialect_distinguishable", distinct, dial)
    rec.info("labels_with_ampersand", {s: {c: {k: (v.get(c) or {}).get(k, {}).get("argv") for k in
                                               ("label_double_quotes", "label_single_quotes")} for c in clients}
                                       for s, v in matrix.items() if isinstance(v, dict) and "default_shell" in v},
             "fact: the argv the CLI received for --label \"R&D box\" and --label 'R&D box' per shell")
    with rec.step("local_launchers"):
        loc = local_launchers(ctx)
        rec.obs("local_launchers", loc)
        need = [k for k in loc if "/" in k and not k.startswith("ps51_call_noexit")]
        rec.check("local_launch_exit_codes", all(loc[k].get("exit_ok") and loc[k].get("ran") for k in need),
                  {k: {"rc": loc[k].get("rc"), "ran": loc[k].get("ran")} for k in loc if "/" in k})
    with rec.step("ps51_pipes"):
        pipes = ps51_pipes(ctx)
        rec.obs("ps51_pipes", pipes)
        explicit = (pipes.get("utf8_no_bom") or {}).get("stdin") or {}
        rec.check("ps51_pipe_utf8_explicit", (explicit.get("value_equal") or False) if explicit else None, pipes)
        rec.info("ps51_pipe_default", {k: (v.get("stdin") if isinstance(v, dict) else v) for k, v in pipes.items()},
                 "fact: what PS 5.1 delivers with its default $OutputEncoding and with UTF8 (BOM preamble?)")


# ============================================================================= P8

def p8(ctx, rec):
    for cid, exp in (
            ("readonly_cli_writes", "a read-only CLI call in A's elevated SSH session creates nothing in the profile "
                                    "except the shim's pycache.noindex directory"),
            ("medium_create_in_pycache_dir", "A's medium-integrity app can create files in the pycache.noindex "
                                             "directory the elevated session created"),
            ("medium_read_elevated_file", "medium A reads a file an elevated SSH session created"),
            ("medium_write_elevated_file", "medium A appends to it"),
            ("medium_replace_elevated_file", "medium A replaces it (temp file + os.replace)"),
            ("medium_delete_elevated_file", "medium A deletes it"),
            ("medium_create_in_elevated_dir", "medium A creates a file in a directory the elevated session created"),
            ("medium_replace_after_elevated_replace", "medium A still replaces its own file after the elevated "
                                                      "session replaced it atomically"),
            ("product_real_writes", "the real CLI's writes (git selection, data dir, bootstrap repo, bytecode prefix, "
                                    "logs, locks) are measured")):
        rec.declare(cid, exp)
    lad, prof = Path(ctx.A["localappdata"]), Path(ctx.A["profile"])
    base = lad / "Ouroboros"
    roots = [str(base), str(prof / "Ouroboros")]
    pyc = str(base / "pycache.noindex")
    new_dir = base / "gate1-p8"
    target = str(base / "gate1-p8-medium" / "medium-overwritten.json")
    with rec.step("prepare"):
        prep = ctx.actors.run("Am", "install_cli", {
            "bundle_shim": ctx.state["bundle_shim"], "make_dirs": [r"Ouroboros\gate1-p8-medium"],
            "make_files": {r"Ouroboros\gate1-p8-medium\medium-overwritten.json": '{"written_by": "medium"}'}},
            timeout=120)
        shutil.rmtree(pyc, ignore_errors=True)
        shutil.rmtree(new_dir, ignore_errors=True)
        rec.obs("prepare", {k: prep.get(k) for k in ("shim", "security", "error", "exit_code")})
    before = {r: g1win.tree_listing(r) for r in roots}
    with rec.step("readonly_cli"):
        ro = ssh_cli(ctx, "A", "link --probe-exit 0")
        after = {r: g1win.tree_listing(r) for r in roots}
        diff = {r: L.tree_diff(before[r], after[r]) for r in roots}
        created = [x for r in roots for x in diff[r]["created"]]
        modified = [x for r in roots for x in diff[r]["modified"]]
        unexpected = [x["path"] for x in created + modified if x["path"].lower() != pyc.lower()]
        rec.check("readonly_cli_writes", (not unexpected) if ro.get("cli") else None,
                  {"session_token": (ro.get("cli") or {}).get("token"), "rc": ro.get("rc"), "created": created,
                   "modified": modified, "deleted": [p for r in roots for p in diff[r]["deleted"]],
                   "unexpected": unexpected, "stderr": ro.get("stderr")})
    with rec.step("p8_write"):
        w = ssh_cli(ctx, "A", "link --probe-write p8 --probe-exit 0")
        listing = {x["path"]: x for x in g1win.tree_listing(str(base))}
        files = {n: str(new_dir / n) for n in ("ssh-new-read.json", "ssh-new-replace.json", "ssh-new-delete.json")}
        rec.info("elevated_writes_security", {
            "session_token": (w.get("cli") or {}).get("token"), "p8_report": (w.get("cli") or {}).get("p8"),
            "new_dir": listing.get(str(new_dir)), "files": {n: listing.get(p) for n, p in files.items()},
            "replaced_medium_file": listing.get(target), "pycache_dir": listing.get(pyc)},
            "fact: owner SID, mandatory label and DACL of what the elevated session created or replaced")
        ops = [{"path": files["ssh-new-read.json"], "op": "read"},
               {"path": files["ssh-new-read.json"], "op": "write"},
               {"path": files["ssh-new-replace.json"], "op": "replace"},
               {"path": files["ssh-new-delete.json"], "op": "delete"},
               {"path": str(new_dir), "op": "create_in"},
               {"path": target, "op": "read"},
               {"path": target, "op": "replace"},
               {"path": pyc, "op": "create_in"}]
        mres = ctx.actors.run("Am", "fileops", {"ops": ops}, timeout=120)
        results = mres.get("results") or []

        def result(path, op):
            return next((r for r in results if r.get("path") == path and r.get("op") == op), None)

        for cid, path, op in (("medium_read_elevated_file", files["ssh-new-read.json"], "read"),
                              ("medium_write_elevated_file", files["ssh-new-read.json"], "write"),
                              ("medium_replace_elevated_file", files["ssh-new-replace.json"], "replace"),
                              ("medium_delete_elevated_file", files["ssh-new-delete.json"], "delete"),
                              ("medium_create_in_elevated_dir", str(new_dir), "create_in"),
                              ("medium_replace_after_elevated_replace", target, "replace"),
                              ("medium_create_in_pycache_dir", pyc, "create_in")):
            r = result(path, op)
            rec.check(cid, r.get("ok") if r else None, {"result": r, "medium_token": (mres.get("identity") or {}).get(
                "token"), "error": mres.get("error")})
    with rec.step("nodefaultadminowner"):
        base_val = ctx.state.get("nodefaultadminowner_baseline")
        new_val = 1 if base_val in (None, 0) else 0
        lsa = r"SYSTEM\CurrentControlSet\Control\Lsa"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, lsa, 0, winreg.KEY_ALL_ACCESS) as k:
            winreg.SetValueEx(k, "NoDefaultAdminOwner", 0, winreg.REG_DWORD, new_val)
        try:
            shutil.rmtree(new_dir, ignore_errors=True)
            w2 = ssh_cli(ctx, "A", "link --probe-write p8 --probe-exit 0")
            listing2 = {x["path"]: x for x in g1win.tree_listing(str(new_dir))}
            m2 = ctx.actors.run("Am", "fileops", {"ops": [
                {"path": str(new_dir / "ssh-new-read.json"), "op": "read"},
                {"path": str(new_dir / "ssh-new-replace.json"), "op": "replace"},
                {"path": str(new_dir / "ssh-new-delete.json"), "op": "delete"}]}, timeout=120)
        finally:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, lsa, 0, winreg.KEY_ALL_ACCESS) as k:
                if base_val is None:
                    try:
                        winreg.DeleteValue(k, "NoDefaultAdminOwner")
                    except FileNotFoundError:
                        pass
                else:
                    winreg.SetValueEx(k, "NoDefaultAdminOwner", 0, winreg.REG_DWORD, int(base_val))
        rec.info("nodefaultadminowner_variant", {"baseline": base_val, "set_to": new_val,
                                                 "session_token": (w2.get("cli") or {}).get("token"),
                                                 "files": listing2, "medium_ops": m2.get("results")},
                 "fact: the same elevated write with the other 'default owner for objects created by Administrators' "
                 "policy (registry Lsa\\NoDefaultAdminOwner), in a new SSH logon")
    rec.check("product_real_writes", None, {"why": "the probe runs a stand-in CLI (cli_probe.py) behind the product's "
                                                   "shim; the real CLI's git selection, data_dir.mkdir, bootstrap_repo, "
                                                   "bytecode prefix, logs and lock files need the product on Windows "
                                                   "and are not measured here (RESULTS-TEMPLATE.md, P8)"})


# ============================================================================= P11

def dacl_trustees(sddl: str) -> list:
    m = re.search(r"D:[A-Z]*((?:\([^)]*\))*)", sddl or "")
    return [ace.split(";")[-1] for ace in re.findall(r"\(([^)]*)\)", m.group(1))] if m else []


def b_ssh_argv(ctx, extra: list, command: str | None = None) -> list:
    argv = [str(L.SSH_EXE), "-F", "none", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={L.WORK / 'B' / 'known_hosts'}", "-o", "IdentitiesOnly=yes",
            "-o", "ConnectTimeout=10", "-i", str(ctx.B.get("key")), *extra]
    if command is not None:
        argv.append("-T")
    argv.append(f"{ctx.A['name']}@127.0.0.1")
    if command is not None:
        argv.append(command)
    return argv


def whoami_ok(text: str, name: str) -> bool:
    return bool(text) and text.strip().splitlines()[-1].split("\\")[-1].strip().lower() == name.lower()


def p11(ctx, rec):
    for cid in ("A_to_A", "A_to_B", "B_to_A", "admin_profile_key_ignored", "admin_keys_acl_exact",
                "strictmodes_admin_keys", "strictmodes_user_keys", "A_to_A_L_forward", "A_to_A_R_forward",
                "B_to_A_L_forward", "B_to_A_R_forward", "allocated_port_reported_ssh_exe",
                "standard_user_needs_openssh_users"):
        rec.declare(cid, "see the check's own expectation once observed")
    a_name, b_name = ctx.A["name"], ctx.B["name"]
    ag = ctx.state.get("allowgroups") or {}
    before, after = ag.get("before") or {}, ag.get("after") or {}
    if before and after:
        refused = before.get("rc") != 0 and not whoami_ok(before.get("out", ""), b_name)
        rec.check("standard_user_needs_openssh_users",
                  refused and whoami_ok(after.get("out", ""), b_name), ag,
                  "with the in-box sshd_config (AllowGroups administrators \"openssh users\") a standard user in "
                  "Users only is refused with a valid key; after Add-LocalGroupMember -SID S-1-5-32-585 the same "
                  "login succeeds (S2 records both attempts and the sshd log lines)")
    else:
        rec.check("standard_user_needs_openssh_users", None, {"why": "S2 made no before/after attempt", "s2": ag})
    b_keys = Path(ctx.B.get("profile") or "") / ".ssh" / "authorized_keys"
    with rec.step("logins"):
        r = L.win_ssh(ctx.state, "whoami")
        rec.check("A_to_A", whoami_ok(text_of(r), a_name), {"rc": r["rc"], "out": text_of(r)[:200],
                                                           "stderr": L.clip(r["stderr"], 300)},
                  "ssh.exe as A with kA (in administrators_authorized_keys) logs in as A")
        r = L.win_ssh(ctx.state, "whoami", user=b_name)
        rec.check("A_to_B", whoami_ok(text_of(r), b_name), {"rc": r["rc"], "out": text_of(r)[:200],
                                                           "stderr": L.clip(r["stderr"], 300)},
                  "ssh.exe as A with kA (in B's ~/.ssh/authorized_keys) logs in as B")
        rb = ctx.actors.run("B", "ssh_run", {"argv": b_ssh_argv(ctx, [], "whoami"), "timeout": 60}, timeout=90)
        res = rb.get("result") or {}
        rec.check("B_to_A", whoami_ok(res.get("stdout", ""), a_name) if res else None,
                  {"result": res, "client_token": (rb.get("identity") or {}).get("token"), "error": rb.get("error")},
                  "ssh.exe run by B with B's key (in administrators_authorized_keys) logs in as A")
        mark = ctx.sshd.log_mark()
        r = L.win_ssh(ctx.state, "whoami", key=ctx.A.get("key2"))
        rec.check("admin_profile_key_ignored", r["rc"] != 0 and not whoami_ok(text_of(r), a_name),
                  {"rc": r["rc"], "stderr": L.clip(r["stderr"], 400),
                   "sshd_log": ctx.sshd.log_since(mark, "authorized|publickey|denied|refused", 20)},
                  "a key only in A's profile ~/.ssh/authorized_keys is refused (administrators use the ProgramData file)")
    with rec.step("key_acls"):
        sec = g1win.file_security(str(L.ADMIN_KEYS))
        trustees = dacl_trustees(sec.get("sddl", ""))
        rec.check("admin_keys_acl_exact", bool(trustees) and set(trustees) <= {"SY", "BA", "S-1-5-18", "S-1-5-32-544"},
                  {"sddl": sec.get("sddl"), "owner": sec.get("owner"), "trustees": trustees},
                  "administrators_authorized_keys grants access to SYSTEM and Administrators only")
        rec.info("user_keys_acl", {"path": str(b_keys), "security": g1win.file_security(str(b_keys))
                                   if b_keys.exists() else "missing"})
    # Run 1 fact: a Users READ grant on administrators_authorized_keys is accepted (the key still logs in).
    # Win32-OpenSSH's check_secure_file_permission rejects a wrong owner or a WRITE grant to anyone other than
    # SYSTEM, Administrators and the owner. So the StrictModes assertion uses a write grant; read is a fact.
    def acl_trial(path: Path, trustee: str, perm: str, user: str | None):
        grant = L.brief(L.run(["icacls.exe", str(path), "/grant", f"*{trustee}:{perm}"], timeout=60), 300)
        mark = ctx.sshd.log_mark()
        try:
            r = L.win_ssh(ctx.state, "whoami", user=user)
        finally:
            removed = L.brief(L.run(["icacls.exe", str(path), "/remove:g", f"*{trustee}"], timeout=60), 300)
        return {"grant": f"*{trustee}:{perm}", "grant_result": grant, "rc": r["rc"], "out": text_of(r)[:100],
                "stderr": L.clip(r["stderr"], 300), "restore": removed,
                "sshd_log": ctx.sshd.log_since(mark, "authorized_keys|permission|owner|bad|secure", 20)}

    with rec.step("strictmodes_admin"):
        read = acl_trial(L.ADMIN_KEYS, "S-1-5-32-545", "R", None)
        write = acl_trial(L.ADMIN_KEYS, "S-1-5-32-545", "W", None)
        again = L.win_ssh(ctx.state, "whoami")
        ok_again = whoami_ok(text_of(again), a_name)
        rec.check("strictmodes_admin_keys", (write["rc"] != 0 and not whoami_ok(write["out"], a_name))
                  if ok_again else None,
                  {"users_write": write, "login_after_restore": {"rc": again["rc"], "out": text_of(again)[:100]}},
                  "with Users granted WRITE on administrators_authorized_keys sshd refuses the key (StrictModes); "
                  "after the ACL is restored the same login works (positive control)")
        rec.info("admin_keys_users_read_accepted", {"users_read": read,
                                                    "accepted": whoami_ok(read["out"], a_name)})
    with rec.step("strictmodes_user"):
        c_sid = ctx.C.get("sid")
        if b_keys.exists() and c_sid:
            read = acl_trial(b_keys, c_sid, "R", b_name)
            write = acl_trial(b_keys, c_sid, "W", b_name)
            again = L.win_ssh(ctx.state, "whoami", user=b_name)
            ok_again = whoami_ok(text_of(again), b_name)
            rec.check("strictmodes_user_keys", (write["rc"] != 0 and not whoami_ok(write["out"], b_name))
                      if ok_again else None,
                      {"C_write": write, "login_after_restore": {"rc": again["rc"], "out": text_of(again)[:100]}},
                      "with another user (C) granted WRITE on B's ~/.ssh/authorized_keys sshd refuses the key "
                      "(StrictModes); after the ACL is restored the login works")
            rec.info("user_keys_other_read_accepted", {"C_read": read, "accepted": whoami_ok(read["out"], b_name)})
        else:
            rec.check("strictmodes_user_keys", None, {"why": "B's authorized_keys or C's SID missing"})
    door, rt = pc.WinDoor("p11-door-D"), pc.WinDoor("p11-rtarget")
    try:
        with rec.step("forwards_A"):
            s = pc.Session(ctx, "p11A", "A", lp=L.free_port(), dport=door.port, rtarget=f"127.0.0.1:{rt.port}",
                           via="win")
            info = s.start()
            lres = L.http_exchange(s.lp, pc.bearer_request())
            rres = L.http_exchange(s.R, pc.bearer_request()) if s.R else {"error": "no allocated port"}
            rec.check("A_to_A_L_forward", lres.get("body") == "p11-door-D", {"session": info, "reply": lres},
                      "ssh.exe A->A: a request to -L 127.0.0.1:LP reaches the door D")
            rec.check("A_to_A_R_forward", rres.get("body") == "p11-rtarget", {"R": s.R, "reply": rres},
                      "ssh.exe A->A: a request to the allocated -R port reaches the client's target")
            text = s.log_text()
            rec.check("allocated_port_reported_ssh_exe", bool(s.R),
                      {"lines": [x for x in text.splitlines() if "llocated port" in x][:5], "R": s.R},
                      "Windows ssh.exe prints 'Allocated port N for remote forward' for -R 127.0.0.1:0")
            s.kill()
        with rec.step("forwards_B"):
            lpb = L.free_port()
            errf = str(L.WORK / "B" / f"p11-b2a-{os.getpid()}.err")
            argv = b_ssh_argv(ctx, ["-v", "-N", "-o", "ExitOnForwardFailure=yes", "-L",
                                    f"127.0.0.1:{lpb}:127.0.0.1:{door.port}", "-R", f"127.0.0.1:0:127.0.0.1:{rt.port}"])
            run = ctx.actors.start("B", "ssh_tunnel", {"argv": argv, "stderr_file": errf}, deadline_s=150)
            ready = run.ready(25)
            rb, t0 = None, time.monotonic()
            while time.monotonic() - t0 < 25:
                try:
                    m = L.ALLOCATED_RE.search(Path(errf).read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    m = None
                if m:
                    rb = int(m.group(1))
                    break
                time.sleep(0.3)
            pc.wait_listen(lpb, 15)
            lres = L.http_exchange(lpb, pc.bearer_request())
            rres = L.http_exchange(rb, pc.bearer_request()) if rb else {"error": "no allocated port"}
            stop = run.stop()
            rec.check("B_to_A_L_forward", lres.get("body") == "p11-door-D", {"ready": ready, "reply": lres},
                      "ssh.exe run by B -> A: -L reaches the door")
            rec.check("B_to_A_R_forward", rres.get("body") == "p11-rtarget",
                      {"R": rb, "reply": rres, "ssh_exit_before_stop": stop.get("exit_before_stop"),
                       "client": stop.get("ssh"), "stderr_tail": L.clip(Path(errf).read_text(
                           encoding="utf-8", errors="replace")[-1500:] if Path(errf).exists() else "", 1500)},
                      "ssh.exe run by B -> A: the allocated -R port reaches B's client target")
    finally:
        door.close()
        rt.close()


# ============================================================================= P12

def linked_token() -> dict:
    """The caller's TokenLinkedToken (the filtered half of a split administrator token), if UAC made one."""
    a = g1win.api()
    ht = g1win.HANDLE()
    if not a.adv.OpenProcessToken(a.k32.GetCurrentProcess(), g1win.TOKEN_QUERY, ctypes.byref(ht)):
        return {"error": "OpenProcessToken: " + g1win.last_error()}
    try:
        try:
            linked = g1win.HANDLE.from_buffer(g1win._token_buffer(ht, 19)).value  # TokenLinkedToken
        except OSError as e:
            return {"available": False, "error": str(e)}
        try:
            out = {"available": True, **g1win.token_facts(linked)}
            adv = ctypes.WinDLL("advapi32", use_last_error=True)
            adv.CheckTokenMembership.argtypes = [g1win.HANDLE, g1win.PVOID, ctypes.POINTER(ctypes.c_int)]
            adv.CheckTokenMembership.restype = ctypes.c_int
            admins = g1win.sid_from_text(g1win.ADMINISTRATORS_SID)
            try:
                member = ctypes.c_int(0)
                if adv.CheckTokenMembership(linked, admins, ctypes.byref(member)):
                    out["CheckTokenMembership_Administrators"] = bool(member.value)
                else:
                    out["CheckTokenMembership_Administrators"] = "error: " + g1win.last_error()
            finally:
                g1win.free_sid(admins)
            return out
        finally:
            a.k32.CloseHandle(linked)
    finally:
        a.k32.CloseHandle(ht)


def uac_policy() -> dict:
    out = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System") as k:
            for name in ("EnableLUA", "ConsentPromptBehaviorAdmin", "FilterAdministratorToken",
                         "LocalAccountTokenFilterPolicy"):
                try:
                    out[name] = winreg.QueryValueEx(k, name)[0]
                except OSError:
                    out[name] = None
    except OSError as e:
        out["error"] = str(e)
    return out


def admin_view(checks: dict) -> dict:
    tok = (checks or {}).get("token") or {}
    return {"CheckTokenMembership_Administrators": (checks or {}).get("CheckTokenMembership_Administrators"),
            "IsUserAnAdmin": (checks or {}).get("IsUserAnAdmin"), "administrators_group": tok.get("administrators_group"),
            "elevation_type": tok.get("elevation_type"), "elevated": tok.get("elevated"), "integrity": tok.get("integrity"),
            "user": tok.get("user")}


def p12(ctx, rec):
    rec.declare("filtered_admin_token", "for A at medium integrity (a UAC-like filtered token) CheckTokenMembership"
                                        "(Administrators) is false while the token still lists Administrators as "
                                        "deny-only: membership checks and group lists disagree")
    rec.declare("ssh_admin_session", "an administrator's key-based SSH session runs with the full (elevated) token")
    rec.declare("ssh_standard_session", "a standard user's SSH session is not an administrator by any of the checks")
    views = {"elevated_probe": admin_view(g1win.admin_checks())}
    am = ctx.actors.run("Am", "whoami", {}, timeout=90)
    views["A_medium_filtered"] = admin_view(am.get("admin"))
    b = ctx.actors.run("B", "whoami", {}, timeout=90)
    views["B_desktop_logon"] = admin_view(b.get("admin"))
    sa = ssh_cli(ctx, "A", "link --probe-exit 0")
    sb = ssh_cli(ctx, "B", "link --probe-exit 0")
    for key, res in (("A_ssh_session", sa), ("B_ssh_session", sb)):
        cli = res.get("cli") or {}
        views[key] = {**(cli.get("admin") or {}), **{k: (cli.get("token") or {}).get(k) for k in
                                                     ("administrators_group", "elevation_type", "elevated",
                                                      "integrity", "user")}} if cli else {"error": res.get("stderr")}
    views["linked_token_of_elevated_probe"] = linked_token()
    rec.obs("views", views)
    rec.info("uac_policy", uac_policy(), "fact: UAC registry policy of this runner (EnableLUA decides whether a real "
                                         "split token exists)")
    m = views["A_medium_filtered"]
    rec.check("filtered_admin_token", (m.get("CheckTokenMembership_Administrators") is False
                                       and m.get("administrators_group") == "deny-only")
              if m.get("administrators_group") else None, m)
    a = views["A_ssh_session"]
    rec.check("ssh_admin_session", (a.get("elevated") is True and a.get("CheckTokenMembership_Administrators") is True)
              if "elevated" in a else None, a)
    s = views["B_ssh_session"]
    rec.check("ssh_standard_session", (s.get("CheckTokenMembership_Administrators") is False
                                       and s.get("administrators_group") in ("absent", None) and not s.get("elevated"))
              if "elevated" in s else None, s)
    rec.info("answers_by_context", {k: {kk: v.get(kk) for kk in ("CheckTokenMembership_Administrators", "IsUserAnAdmin",
                                                                  "administrators_group", "elevation_type", "integrity")}
                                    for k, v in views.items() if isinstance(v, dict)},
             "fact: the three answers (CheckTokenMembership, IsUserAnAdmin, token groups/elevation) per context")
    # PLAN-INBOUND.md §4 P12: the planned mapping TokenElevationType 2 -> elevated_admin, 3 -> uac_admin,
    # 1 -> CheckTokenMembership(Administrators) ? elevated_admin : standard_user, error -> unknown.
    expected = {"elevated_probe": "elevated_admin", "A_medium_filtered": "uac_admin", "B_desktop_logon": "standard_user",
                "A_ssh_session": "elevated_admin", "B_ssh_session": "standard_user"}
    mapped = {k: {"elevation_type": (views.get(k) or {}).get("elevation_type"),
                  "CheckTokenMembership": (views.get(k) or {}).get("CheckTokenMembership_Administrators"),
                  "plan_mapping": plan_admin_class(views.get(k) or {}), "expected": want}
              for k, want in expected.items()}
    # Run 2 (RESULTS.md run 2, R2-4): A medium is a restricted token made by the harness, not a UAC split token, so
    # its TokenElevationType is 1 (default), never 3 (limited); the plan's mapping then says standard_user. Only a
    # real split token can show uac_admin: judge A medium against the plan only when it is one, else record it.
    stand_in = mapped["A_medium_filtered"]
    if stand_in["elevation_type"] not in ("limited", 3):
        mapped.pop("A_medium_filtered")
        rec.info("stand_in_mapping", dict(stand_in, administrators_group=(views.get("A_medium_filtered") or {}).get(
            "administrators_group")), "fact: the harness's filtered stand-in is TokenElevationType default with "
                                      "Administrators deny-only; the plan's mapping cannot call it uac_admin")
        rec.check("uac_admin_from_split_token", None,
                  {"why": "no UAC split token on this runner (runneradmin is RID 500, LocalAccountTokenFilterPolicy=1); "
                          "needs a non-RID-500 administrator on an interactive desktop logon (Suite C)",
                   "uac_policy": uac_policy()},
                  "PLAN §4 P12: an administrator's non-elevated desktop token (TokenElevationType 3) maps to uac_admin")
    seen = [m for m in mapped.values() if m["plan_mapping"] != "unknown"]
    rec.check("plan_elevation_mapping", (all(m["plan_mapping"] == m["expected"] for m in mapped.values())
                                         if len(seen) == len(mapped) else None), mapped,
              "PLAN §4 P12: elevated_admin / uac_admin / standard_user come out of TokenElevationType + "
              "CheckTokenMembership as planned in every context this runner can produce")
    readiness = {acct: ctx.actors.run(acct, "run_cmds", {"cmds": READINESS_CMDS}, timeout=180) for acct in ("Am", "B")}
    readable = {acct: {r.get("name"): readiness_verdict(r) for r in (res.get("results") or [])}
                for acct, res in readiness.items()}
    rec.obs("readiness_raw", readiness)
    rec.info("readiness_readable_without_elevation", readable,
             "PLAN §4 P12: which OpenSSH Server readiness facts a non-elevated app (A medium, B) can read: service "
             "state, sshd_config, the firewall rule, administrators_authorized_keys (content and existence), sshd -T")


PS_EXE = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
READINESS_CMDS = [
    {"name": "sc_query_sshd", "argv": ["sc.exe", "query", "sshd"], "keep": 800},
    {"name": "sc_qc_sshd", "argv": ["sc.exe", "qc", "sshd"], "keep": 1200},
    {"name": "get_service_sshd", "argv": [PS_EXE, "-NoProfile", "-NonInteractive", "-Command",
                                          "$s = Get-Service sshd; '{0} {1}' -f $s.Status, $s.StartType"], "keep": 400},
    {"name": "type_sshd_config", "argv": ["cmd.exe", "/d", "/c", r"type C:\ProgramData\ssh\sshd_config"],
     "keep": 300},
    {"name": "firewall_rule", "argv": [PS_EXE, "-NoProfile", "-NonInteractive", "-Command",
                                       "Get-NetFirewallRule -Name OpenSSH-Server-In-TCP | ForEach-Object { '{0} {1} {2} "
                                       "{3}' -f $_.Enabled, $_.Direction, $_.Action, $_.Profile }"], "keep": 400},
    {"name": "type_admin_keys", "argv": ["cmd.exe", "/d", "/c",
                                         r"type C:\ProgramData\ssh\administrators_authorized_keys"], "keep": 200},
    {"name": "exists_admin_keys", "argv": ["cmd.exe", "/d", "/c",
                                           r"if exist C:\ProgramData\ssh\administrators_authorized_keys "
                                           r"(echo present) else (echo absent)"], "keep": 100},
    {"name": "sshd_T", "argv": [r"C:\Windows\System32\OpenSSH\sshd.exe", "-T"], "keep": 300},
]


def readiness_verdict(r: dict) -> dict:
    """Readable = exit 0 with output; the first stderr line says why not (no key material is kept)."""
    text = (r.get("stdout") or "").strip()
    err = (r.get("stderr") or "").strip().splitlines()
    out = {"rc": r.get("rc"), "readable": r.get("rc") == 0 and bool(text), "stderr_first": err[0][:160] if err else ""}
    if r.get("name") in ("sc_query_sshd", "get_service_sshd", "firewall_rule", "exists_admin_keys"):
        out["stdout"] = text[-300:]
    elif r.get("name") == "type_admin_keys":
        out["stdout_lines"] = len(text.splitlines())  # public keys only, but no content is copied into the record
    else:
        out["stdout_len"] = len(text)
    return out


def plan_admin_class(view: dict) -> str:
    kind = view.get("elevation_type")
    if kind in ("full", 2):
        return "elevated_admin"
    if kind in ("limited", 3):
        return "uac_admin"
    if kind in ("default", 1):
        member = view.get("CheckTokenMembership_Administrators")
        if member is True:
            return "elevated_admin"
        if member is False:
            return "standard_user"
    return "unknown"


PROBES = {
    "P1": ("sshd install/start, effective config, banner, firewall rule, status as a standard user",
           "OpenSSH Server present and listening; defaults allow TCP forwarding without gateway ports; the "
           "administrators keys Match block exists; a standard user can read the service state", p1),
    "P2": ("PID and account model of -L/-R; table readers at four privilege levels",
           "-R listener, accepted -R connections and the -L connection to D all belong to the per-session process of "
           "the session's account; A at medium integrity and B can see those rows and read their own sessions' birth",
           p2),
    "P2b": ("P2 core on the newest Win32-OpenSSH release",
            "the same ownership facts hold with the sshd-session/sshd-auth split, or the record says why not measured",
            p2b),
    "P3": ("session environment, shim lookup and the CLI identity checks",
           "SSH sessions as A and B find the user shim and resolve their own data root; the identity check proves the "
           "running main server; a squatter is not called main", p3),
    "P4": ("remote command forms under four DefaultShell values; launcher exit codes; PS 5.1 pipes",
           "cmd.exe delivers argv, UTF-8 stdin, large ASCII stdout and exit codes; PowerShell needs the call+exit form; "
           "a neutral command tells the dialects apart", p4),
    "P8": ("elevated SSH session writes in the user's profile",
           "a read-only CLI call writes nothing but the shim's cache directory; whatever the elevated session creates "
           "stays usable by A's medium-integrity app", p8),
    "P11": ("Windows<->Windows on one machine",
            "ssh.exe logins A->A, A->B, B->A with the documented key files; StrictModes rejects loose ACLs; -L and -R "
            "work through ssh.exe", p11),
    "P12": ("administrator checks in every context",
            "filtered, elevated and standard tokens are told apart; CheckTokenMembership and the group list disagree "
            "for a filtered administrator token", p12),
}
