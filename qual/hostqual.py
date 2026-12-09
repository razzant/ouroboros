#!/usr/bin/env python3
"""WP7 Suite B (#4963): the Windows runner HOSTS a v3 link that the Linux QEMU guest opens.

Runs on the Windows runner beside the Suite A pieces it reuses (``coordinator.py``: bookkeeping, quiesce, exchanges,
s2/s3, the s8 work and Resume helpers, every s6/s8 judge; ``negatives.py``: the temporary second account). Roles are
the reverse of Suite A: ``win`` (side.py on the runner) is the HOST behind the runner's own Windows OpenSSH Server and
its TLS letters door; ``lin`` (side.py in the guest) is the OPENER, whose ``ssh`` reaches the runner's sshd at the QEMU
user-net gateway ``10.0.2.2:22`` (the runner's loopback). The host's door is reached only through the opener's ``-L``.

Three phases, each a separate workflow step with its own record:

- ``setup``: hosting through the product's own Settings › Host computer HTTP API (``/api/windows-hosting/status``,
  ``enable``, ``setup`` then poll, ``authorize-key`` with the guest's public key), the real user path minus the UAC
  window; then the guest's alias ``qualwin`` (exact known_hosts from the runner's sshd host key, which must be one of
  the fingerprints the product shows for the first connection), the guest's reach of the runner's sshd, and the
  stand-in CLI: ``%LOCALAPPDATA%\\Ouroboros\\bin\\ouroboros.cmd`` running the checkout's Python with the host
  installation's ``OUROBOROS_DATA_DIR`` and appending each call's arguments to ``cli-calls.log``. Writes
  ``setup.json`` and ``needs_fallback`` to ``$GITHUB_OUTPUT``.
- ``reach``: after the clearly labelled scripted fallback step (only when the product path left the guest without
  SSH), the same reach check again, written to ``reach-after-fallback.json``.
- ``scenarios --part a|b``: the scenarios below, ``report.json`` after each, verdict PASS / PARTIAL-PASS /
  NOT-PROVEN / FAIL (exit 0 / 2 / 1 / 1).

Every judge below is pure (``sim/test_wp7_judges.py`` feeds it bad records) and fails closed: a missing or unread fact
is a problem, a condition the harness could not create is ``NOT PROVEN``, never a PASS.
"""
from __future__ import annotations

import argparse
import base64
import copy
import ctypes
import hashlib
import json
import os
import pathlib
import re
import secrets
import socket
import ssl
import subprocess
import sys
import threading
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import coordinator as C  # noqa: E402

GUEST_ALIAS = "qualwin"  # the guest's ~/.ssh/config: 10.0.2.2:22 -> the runner's Windows OpenSSH Server
GUEST_KEY = "qualwin_ed25519"  # the guest's own key for that alias (ssh_keygen in the guest, made per run)
GATEWAY = "10.0.2.2"  # QEMU user-net: the host's loopback as the guest sees it
WINDIR = pathlib.Path(os.environ.get("SystemRoot") or r"C:\Windows")
SSH_DIR = pathlib.Path(os.environ.get("ProgramData") or r"C:\ProgramData") / "ssh"
SSHD_CONFIG = SSH_DIR / "sshd_config"
HOST_KEY_PUB = SSH_DIR / "ssh_host_ed25519_key.pub"
SSHD_EXE = WINDIR / "System32" / "OpenSSH" / "sshd.exe"
OPENSSH_REG = r"HKLM:\SOFTWARE\OpenSSH"
POWERSHELL = str(WINDIR / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"
SHIM_NAME = "ouroboros.cmd"
SETUP_ITEMS = ("server_installed", "service_running_auto", "account_allowed", "key_authorized", "hosting_on")
ELEVATION_BLOCKED = ("policy_blocked", "elevation_failed", "uac_cancelled")
WAIT_OP = 600.0  # seconds one Setup / authorize-key operation may take (never stretched)
CLAIM_SETTLE_SEC = 15.0  # seconds to wait for a finished operation's worker thread to release its single claim
CERT_MISMATCH, GATEWAY_EXPOSED, FORWARDING_REFUSED = "peer_cert_mismatch", "gateway_ports_exposed", "forwarding_refused"
PANIC_HOLD, SHELL_UNSUPPORTED = "panic_hold", "remote_shell_unsupported"
WATCH_CAP = 600.0  # seconds a restarted host may take until its door listens and its server is ready
# b12: the guest's whole unit, unconditionally (Suite A's R6 command restarts it only while its server boots)
GUEST_UNIT_RESTART = ("echo QUAL-B12-T0=$(date +%s.%N); sudo -n /usr/bin/systemctl restart qual-side.service; "
                      "echo QUAL-B12-UNIT-RC=$?; echo QUAL-B12-T1=$(date +%s.%N)")
HOST_WORDS = (("the Linux server", "the Windows host server"), ("the restarted Linux door", "the restarted host door"),
              ("Linux door", "host door"), ("the Linux side stopped", "the Windows host stopped"),
              ("the Windows card", "the opener's (Linux) card"), ("owned ssh.exe", "opener ssh master (guest)"))

PARTS = {
    "a": ("b1_intro", "b2_work_both_ways", "b3_permissions_and_off", "b4_owner_ui_isolation",
          "b5_pause_stop_reconnect", "b6_drop_guest_ssh", "b7_drop_host_session",
          "b19_host_restart_work_in_flight", "b17_host_revoke",
          "b13_git_bash_refused", "b15_powershell_intro_round_trip", "b16_host_panic_and_revoke"),
    "b": ("b1_intro", "b8_second_account", "b9_impostor_then_host_restart", "b20_host_door_moved_after_work",
          "b10_gateway_ports_yes", "b11_allow_tcp_forwarding_no", "b12_guest_restart",
          "b14_opener_quit_panic_revoke"),
}
NO_LINK = ("b1_intro", "b13_git_bash_refused", "b15_powershell_intro_round_trip")  # each makes its own or needs none


# -- small facts ----------------------------------------------------------------------------------------------------
def fingerprint(pub_line) -> str:
    """``SHA256:<base64, no padding>`` of an OpenSSH public key line (``ssh-keygen -l``'s form), ``""`` unread."""
    parts = str(pub_line or "").split()
    if len(parts) < 2:
        return ""
    try:
        blob = base64.b64decode(parts[1], validate=True)
    except ValueError:
        return ""
    return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")


def host_words(problems) -> list:
    """Suite A's judges run unchanged on Suite B records; only the side names in their messages are rewritten."""
    out = []
    for text in problems or []:
        for old, new in HOST_WORDS:
            text = text.replace(old, new)
        out.append(text)
    return out


def shim_text(repo: str, data_dir: str, log: str) -> str:
    """The stand-in for the packaged ``ouroboros.cmd`` (WP5): the checkout's Python with the HOST installation's data
    dir; every call's arguments are appended to ``log`` first (the judge reads which ``link`` commands came in)."""
    for value in (repo, data_dir, log):
        if not value.isascii() or any(ch in value for ch in '"%^&|<>\r\n'):
            raise ValueError(f"a path the stand-in cannot quote safely in cmd: {value!r}")
    lines = ["@echo off", "setlocal", f'set "OUROBOROS_DATA_DIR={data_dir}"', 'set "PYTHONUTF8=1"',
             'set "PYTHONDONTWRITEBYTECODE=1"', f'pushd "{repo}"', f'>>"{log}" echo QUAL-CLI %*',
             f'"{repo}\\.venv\\Scripts\\python.exe" -m ouroboros.cli %*', "exit /b %ERRORLEVEL%"]
    return "\r\n".join(lines) + "\r\n"


def install_shim(repo: str, data_dir: str, log: str, localappdata: str) -> dict:
    path = pathlib.Path(localappdata) / "Ouroboros" / "bin" / SHIM_NAME
    if path.exists():  # another ouroboros command would answer instead, or be hidden by this one: never overwritten
        raise RuntimeError(f"{path} already exists before the stand-in was written")
    text = shim_text(repo, data_dir, log)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("ascii"))
    pathlib.Path(log).parent.mkdir(parents=True, exist_ok=True)
    return {"path": str(path), "text": text, "sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
            "data_dir": data_dir, "repo": repo, "log": log, "fake_host_cli_env": os.environ.get("FAKE_HOST_CLI")}


def cli_mark(log) -> int:
    try:
        return pathlib.Path(log).stat().st_size
    except OSError:
        return 0


def cli_window(log, start: int) -> dict:
    """The stand-in's call lines appended since byte ``start`` (quotes dropped, words split)."""
    try:
        data = pathlib.Path(log).read_bytes()
    except OSError as exc:
        return {"from": start, "error": f"{type(exc).__name__}: {exc}"[:200], "lines": []}
    text = data[int(start or 0):].decode("utf-8", "replace")
    lines = [" ".join(line.replace('"', " ").split()) for line in text.splitlines() if "QUAL-CLI" in line]
    return {"from": int(start or 0), "to": len(data), "lines": lines}


def cli_called(window, *words: str) -> list:
    """Lines of ``window`` whose arguments start with ``words`` (``("link", "door")``)."""
    want = list(words)
    out = []
    for line in (window or {}).get("lines") or []:
        args = line.split("QUAL-CLI", 1)[1].split()
        if args[:len(want)] == want:
            out.append(line)
    return out


def process_tree(pid) -> list | None:
    """``[{pid, created}]`` of ``pid`` and every descendant (the server object's process may be a launcher whose child
    serves); ``None`` when unread."""
    try:
        import psutil

        root = psutil.Process(int(pid))
        return [{"pid": p.pid, "created": p.create_time()} for p in [root, *root.children(recursive=True)]]
    except Exception:  # noqa: BLE001 - unknown, never "none"
        return None


def tree_alive(tree) -> list | None:
    """Which of ``tree`` (``process_tree``) still runs: same PID and same start; ``None`` when unread."""
    try:
        import psutil

        alive = []
        for ident in tree or []:
            try:
                if abs(psutil.Process(ident["pid"]).create_time() - ident["created"]) < 0.01:
                    alive.append(ident)
            except psutil.NoSuchProcess:
                continue
        return alive
    except Exception:  # noqa: BLE001 - unknown
        return None


def win_listen_ports(pid) -> list | None:
    """The TCP ports the process tree of ``pid`` listens on at 127.0.0.1 (Windows keeps a socket's creator on its LISTEN
    row); ``None`` when the table or the tree cannot be read."""
    tree = process_tree(pid)
    if tree is None:
        return None
    pids = {p["pid"] for p in tree}
    try:
        import psutil

        return sorted({c.laddr.port for c in psutil.net_connections(kind="tcp")
                       if c.status == psutil.CONN_LISTEN and c.pid in pids and c.laddr and c.laddr.ip == "127.0.0.1"})
    except Exception:  # noqa: BLE001 - unknown, never "none"
        return None


def listen_owner(port: int) -> dict:
    """Who listens on 127.0.0.1:``port`` and on any other address with that port: ``{rows: [[ip, pid]]}``."""
    try:
        import psutil

        rows = [[c.laddr.ip, c.pid] for c in psutil.net_connections(kind="tcp")
                if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == int(port)]
        return {"rows": rows, "read_at": time.time()}
    except Exception as exc:  # noqa: BLE001 - recorded; judges fail on it
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


FOLLOW_RE = re.compile(r"peer-ssh (\S+): the host's letters door moved to port (\d+)")  # peer_ssh_tls.py:79


def follow_moves(lines, link16: str) -> list:
    """The opener's own log lines recording that it followed the host's door to another port (``_follow_host_door``,
    which asked the host's CLI ``link door --json`` and moved the row): ``[{port, line}]`` for this link."""
    out = []
    for line in lines or []:
        match = FOLLOW_RE.search(str(line))
        if match and link16 and match.group(1) == link16:
            out.append({"port": int(match.group(2)), "line": str(line)[:300]})
    return out


def judge_follow(name: str, follow, new_port) -> list:
    """The opener's log names the move to exactly the port the host's door listens on now."""
    if not isinstance(follow, dict) or follow.get("unreadable") or not isinstance(follow.get("moves"), list):
        return [f"{name}: the opener's log was not read for the door's move ({str(follow)[:200]})"]
    if isinstance(new_port, int) and new_port and not any(m.get("port") == new_port for m in follow["moves"]):
        return [f"{name}: the opener's own log does not record following the host's door to port {new_port} "
                f"(moves seen: {follow['moves'][-4:]})"]
    return []


def port_of(url) -> int:
    try:
        return int(str(url).rsplit(":", 1)[1].split("/")[0])
    except (IndexError, ValueError):
        return 0


def guest_masters(lin: C.Ctl, link16: str) -> list:
    """The opener's SSH master processes for the link, as the guest's ``/proc`` shows them (side.py ``/procs``; the
    PosixTlsHolder's master names its control socket ``c-<link16>``). Strict: a failed read raises."""
    got = lin._call("GET", f"/procs?needle=c-{link16}")
    rows = got.get("rows") if isinstance(got, dict) else None
    if not isinstance(rows, list):
        raise C.ProcessReadError(f"the guest's process read answered {str(got)[:300]}")
    out = []
    for row in rows:
        cmd = str(row.get("CommandLine") or "") if isinstance(row, dict) else ""
        words = cmd.split()
        if row.get("exe") == "ssh" and "-O" not in words and ("ControlMaster=yes" in cmd or "-M" in words):
            out.append(row)
    return out


# -- setup and reach (phases) ---------------------------------------------------------------------------------------
def network_offer_ids(status_body) -> list[str]:
    """Network profile id strings offered under ``network_category`` (``WindowsHostingSetupRequest.interfaces``)."""
    items = (status_body or {}).get("items") if isinstance(status_body, dict) else None
    out = []
    for item in items or []:
        if isinstance(item, dict) and item.get("id") == "network_category":
            for entry in item.get("offer") or []:
                if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]:
                    out.append(entry["id"])
    return out


def post_hosting_op(win: C.Ctl, path: str, body: dict, settle_sec: float = CLAIM_SETTLE_SEC) -> tuple[dict, int]:
    """POST a hosting operation (``setup``, ``undo``, ``authorize-key``). Concurrent calls share one operation claim and
    answer 409 ``setup_running``; retry briefly if the prior worker thread has marked its state done and is still
    exiting its ``finally`` block."""
    deadline = time.monotonic() + settle_sec
    retries = 0
    while True:
        ans = win.api_status("POST", path, body)
        err_body = ans.get("body") if isinstance(ans.get("body"), dict) else {}
        code = err_body.get("code") or err_body.get("refusal_code")
        if ans.get("status") == 409 and code == "setup_running" and time.monotonic() < deadline:
            retries += 1
            time.sleep(0.5)
            continue
        return ans, retries


def wait_op(win: C.Ctl, op_id, timeout: float = WAIT_OP) -> dict:
    """Poll ``/api/windows-hosting/status`` until its ``operation`` is ``op_id`` and no longer running."""
    out: dict = {"operation_id": op_id, "polls": 0}
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        out["polls"] += 1
        got = win.api_status("GET", "/api/windows-hosting/status")
        op = ((got.get("body") or {}).get("operation") or {}) if isinstance(got.get("body"), dict) else {}
        out["last"] = op
        if op_id and op.get("id") == op_id and op.get("state") != "running":
            out.update(final=op, seconds=round(time.monotonic() - started, 1))
            return out
        time.sleep(3.0)
    out.update(timeout=True, seconds=round(time.monotonic() - started, 1))
    return out


def reach_guest(win: C.Ctl, lin: C.Ctl, status_body: dict) -> dict:
    """The guest's alias to the runner's sshd (exact host key) and one login through it."""
    rec: dict = {"at": time.time()}
    try:
        first = (status_body or {}).get("first_connect") or {}
        user = str(first.get("user") or "")
        line = HOST_KEY_PUB.read_text(encoding="ascii").strip()
        rec["host_key"] = {"line": line, "fingerprint": fingerprint(line), "path": str(HOST_KEY_PUB)}
        rec["first_connect"] = first
        kind, blob = line.split()[:2]
        rec["alias"] = lin._call("POST", "/ssh_alias", {"alias": GUEST_ALIAS, "hostname": GATEWAY, "port": 22,
                                                         "user": user, "identity": GUEST_KEY,
                                                         "known_hosts_line": f"{GATEWAY} {kind} {blob}"})
        rec["banner"] = lin._call("POST", "/tcp_banner", {"host": GATEWAY, "port": 22})
        rec["ssh_run"] = lin._call("POST", "/ssh_run", {"alias": GUEST_ALIAS, "timeout": 180,
                                                         "command": "echo QUALREACH %USERNAME% %LOCALAPPDATA%"})
        rec["expect"] = {"user": user, "localappdata": os.environ.get("LOCALAPPDATA", "")}
    except Exception as exc:  # noqa: BLE001 - judged
        rec["error"] = f"{type(exc).__name__}: {exc}"[:600]
    return rec


def judge_reach(rec, alias: str = GUEST_ALIAS, endpoint: str = f"{GATEWAY}:22 from the guest") -> list:
    """The opener (the guest; the W2W job's opener A: ``alias``/``endpoint``) reached the runner's own OpenSSH for
    Windows and logged in as the hosting account, landing in this account's profile (the stand-in CLI's folder)."""
    if not isinstance(rec, dict):
        return [f"reach: not recorded ({rec})"]
    out = [f"reach: {rec['error']}"] if rec.get("error") else []
    host = rec.get("host_key") or {}
    first = rec.get("first_connect") or {}
    if not host.get("fingerprint") or host.get("fingerprint") not in (first.get("fingerprints") or []):
        out.append(f"reach: the runner's sshd host key {host.get('fingerprint')} is not one of the fingerprints the "
                   f"product shows for the first connection {first.get('fingerprints')}")
    banner = str((rec.get("banner") or {}).get("banner") or "")
    if not banner.startswith("SSH-2.0-OpenSSH_for_Windows"):
        out.append(f"reach: {endpoint} is not the runner's OpenSSH for Windows ({rec.get('banner')})")
    run, want = rec.get("ssh_run") or {}, rec.get("expect") or {}
    words = str(run.get("stdout") or "").split()
    got = words[words.index("QUALREACH") + 1:] if "QUALREACH" in words else []
    if run.get("rc") != 0 or len(got) < 2:
        out.append(f"reach: the opener's login through {alias} failed: {str(run)[:400]}")
    else:
        if not want.get("user") or got[0].lower() != str(want["user"]).lower():
            out.append(f"reach: logged in as {got[0]}, the product names {want.get('user')!r} for the first connection")
        if not want.get("localappdata") or " ".join(got[1:]).lower() != str(want["localappdata"]).lower():
            out.append(f"reach: the session's LOCALAPPDATA {' '.join(got[1:])!r} is not this account's "
                       f"{want.get('localappdata')!r}, so the stand-in CLI would not be found")
    return out


def judge_setup(rec, reach=judge_reach) -> list:
    """Setup through the product's own API: Setup ended ``done`` with ``applied`` (or ``nothing_to_do`` and
    ``actions == []`` when the server needed no change before key authorization), ``interfaces`` in the setup request
    are profile id strings (``List[str]``), the key's authorization ended ``done``/``applied`` (an administrator's key
    is one elevated step, 202 + operation; a standard account's is written at once, 200), the readiness items a guest
    login needs are ``ready`` afterwards, and the guest's reach (``judge_reach``). An elevation the runner refused
    (``policy_blocked``, ``elevation_failed``, ``uac_cancelled``) leaves it NOT PROVEN; the fallback then runs in its
    own labelled step."""
    if not isinstance(rec, dict):
        return [f"setup: not recorded ({rec})"]
    out = [f"setup: {rec['error']}"] if rec.get("error") else []
    req = rec.get("setup_request")
    if req is not None:
        if not isinstance(req, dict) or not isinstance(req.get("interfaces", []), list) or any(
                not isinstance(entry, str) or not entry for entry in req.get("interfaces", [])):
            out.append(f"Setup: setup_request.interfaces must be a list of profile id strings ({req!r})")
    offers = rec.get("network_offer_ids")
    if offers is not None and (not isinstance(offers, list) or any(
            not isinstance(entry, str) or not entry for entry in offers)):
        out.append(f"Setup: network_offer_ids must be profile id strings ({offers!r})")

    def op_ok(name: str, post, wrap, *, allow_noop: bool = False) -> None:
        if not isinstance(post, dict) or post.get("status") != 202:
            out.append(f"{name}: answered {None if not isinstance(post, dict) else post.get('status')}: "
                       f"{str((post or {}).get('body'))[:300]}")
            return
        final = (wrap or {}).get("final") if isinstance(wrap, dict) else None
        if not isinstance(final, dict):
            out.append(f"{name}: the operation never ended ({str(wrap)[:300]})")
            return
        state, outcome = final.get("state"), final.get("outcome")
        noop_ok = allow_noop and outcome == "nothing_to_do" and final.get("actions") == []
        if state != "done" or not (outcome == "applied" or noop_ok):
            blocked = outcome in ELEVATION_BLOCKED
            out.append(f"{C.NOT_PROVEN if blocked else ''}{name}: ended {state}/{outcome} "
                       f"actions={final.get('actions')} ({final.get('error') or final.get('error_code') or ''})")

    op_ok("Setup", rec.get("setup_post"), rec.get("setup_op"), allow_noop=True)
    auth = rec.get("authorize_post")
    if isinstance(auth, dict) and auth.get("status") == 200:
        if (auth.get("body") or {}).get("written") is not True:
            out.append(f"authorize-key: a standard account's key was not written ({str(auth.get('body'))[:300]})")
    else:
        op_ok("authorize-key", auth, rec.get("authorize_op"))
    body = (rec.get("status_after") or {}).get("body") if isinstance(rec.get("status_after"), dict) else None
    items = {i.get("id"): i for i in (body or {}).get("items") or [] if isinstance(i, dict)}
    for name in SETUP_ITEMS:
        if (items.get(name) or {}).get("state") != "ready":
            out.append(f"readiness item {name} after Setup is {items.get(name)}, not ready")
    out += reach(rec.get("reach"))
    shim = rec.get("shim") or {}
    if not shim.get("path") or not shim.get("text") or shim.get("fake_host_cli_env"):
        out.append(f"the stand-in CLI was not written as the installed command ({str(shim)[:300]})")
    return out


def cmd_setup(args) -> int:
    win, lin = C.Ctl(args.win, "windows"), C.Ctl(args.linux, "linux")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"phase": "setup", "path": "product API (Settings › Host computer)", "started": time.time()}
    try:
        rec["status_before"] = before = win.api_status("GET", "/api/windows-hosting/status")
        rec["network_offer_ids"] = network_offer_ids(before.get("body") or {})
        rec["enable"] = win.api_status("POST", "/api/windows-hosting/enable", {"enabled": True})
        rec["setup_request"] = setup_req = {"interfaces": []}
        post, setup_retries = post_hosting_op(win, "/api/windows-hosting/setup", setup_req)
        rec["setup_post"], rec["setup_claim_retries"] = post, setup_retries
        rec["setup_op"] = wait_op(win, (post.get("body") or {}).get("operation_id"))
        rec["guest_key"] = lin._call("POST", "/ssh_keygen", {"name": GUEST_KEY})
        auth, auth_retries = post_hosting_op(win, "/api/windows-hosting/authorize-key",
                                             {"key": rec["guest_key"]["pub"]})
        rec["authorize_post"], rec["authorize_claim_retries"] = auth, auth_retries
        if auth.get("status") == 202:
            rec["authorize_op"] = wait_op(win, (auth.get("body") or {}).get("operation_id"))
        rec["status_after"] = after = win.api_status("GET", "/api/windows-hosting/status")
        rec["reach"] = reach_guest(win, lin, after.get("body") or {})
        info = win.info()
        rec["shim"] = install_shim(args.repo, info["data_dir"], str((out / "cli-calls.log").resolve()),
                                   os.environ.get("LOCALAPPDATA", ""))
    except Exception as exc:  # noqa: BLE001 - judged
        rec["error"] = f"{type(exc).__name__}: {exc}"[:600]
        rec["trace"] = traceback.format_exc()[-3000:]
    rec["problems"] = judge_setup(rec)
    rec["needs_fallback"] = bool(judge_reach(rec.get("reach")))
    (out / "setup.json").write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.write(f"needs_fallback={'true' if rec['needs_fallback'] else 'false'}\n")
    print(json.dumps({"problems": rec["problems"], "needs_fallback": rec["needs_fallback"]}, indent=1))
    return 0  # the scenarios step reads the record; the product path's verdict is scenario b0


def cmd_reach(args) -> int:
    win, lin = C.Ctl(args.win, "windows"), C.Ctl(args.linux, "linux")
    out = pathlib.Path(args.out)
    setup = json.loads((out / "setup.json").read_text(encoding="utf-8"))
    rec = {"phase": "reach after the scripted fallback", "fallback": True,
           "status": win.api_status("GET", "/api/windows-hosting/status")}
    if not (setup.get("shim") or {}).get("path"):
        try:
            rec["shim"] = install_shim(args.repo, win.info()["data_dir"], str((out / "cli-calls.log").resolve()),
                                       os.environ.get("LOCALAPPDATA", ""))
        except Exception as exc:  # noqa: BLE001 - judged by the scenarios' b0
            rec["shim"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    rec["reach"] = reach_guest(win, lin, (rec["status"].get("body") or {}))
    rec["problems"] = judge_reach(rec["reach"])
    (out / "reach-after-fallback.json").write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"problems": rec["problems"]}, indent=1))
    return 0


# -- pure judges of the scenarios -----------------------------------------------------------------------------------
def judge_cli(ev: dict, link_id: str, calls) -> list:
    """Requirement (1): the host's side of the command ran through the installed stand-in ``ouroboros.cmd`` (never
    FAKE_HOST_CLI): the stand-in names the host installation's data dir and the checkout's Python, and its call log
    in the scenario's window holds each expected ``ouroboros link ...`` call (``calls``: word tuples, ``{id}`` the
    link id)."""
    out = []
    shim, window = ev.get("shim") or {}, ev.get("cli")
    text = str(shim.get("text") or "")
    if not shim.get("path") or "-m ouroboros.cli %*" not in text or "FAKE" in text.upper():
        out.append(f"the host CLI is not the stand-in ouroboros.cmd running the checkout ({str(shim)[:200]})")
    if not shim.get("data_dir") or f'OUROBOROS_DATA_DIR={shim["data_dir"]}"' not in text:
        out.append(f"the stand-in does not name the host installation's data dir {shim.get('data_dir')}")
    if shim.get("host_data_dir") is not None and shim.get("host_data_dir") != shim.get("data_dir"):
        out.append(f"the stand-in's data dir {shim.get('data_dir')} is not the host side's {shim.get('host_data_dir')}")
    if shim.get("fake_host_cli_env"):
        out.append(f"FAKE_HOST_CLI is set in the job ({shim['fake_host_cli_env']})")
    if not isinstance(window, dict) or window.get("error") or not isinstance(window.get("lines"), list):
        out.append(f"the stand-in's call log was not read ({window})")
        return out
    for words in calls:
        words = tuple(w.replace("{id}", link_id or "") for w in words)
        if not cli_called(window, *words):
            out.append(f"no `ouroboros {' '.join(words)}` reached the host's installed CLI in this window "
                       f"(calls seen: {window['lines'][-8:]})")
    return out


def judge_intro(ev: dict, shell: str) -> list:
    """An introduction opened from the Linux guest to the Windows host by SSH name: the six digits equal on the
    opener, read over SSH from the host, and on the host's place; confirmed on both; the opener's card up with
    ``return_check_verified``; the registry rows bound to each other (v3 opener with the host's door port, door
    certificate and ``shell``; the host's verified return port and the same session; each pins the other's door
    certificate); exactly one opener SSH master; and requirement (1) through the stand-in CLI."""
    out = []
    codes = ev.get("codes") or {}
    values = [codes.get(k) for k in ("linux", "windows_read_over_ssh", "windows_place")]
    if not all(isinstance(v, str) and re.fullmatch(r"\d{6}", v) for v in values) or len(set(values)) != 1:
        out.append(f"the six digits do not match on both computers: {codes}")
    confirm = ev.get("confirm") or {}
    if confirm.get("code_check") != "confirmed" or confirm.get("state") != "active":
        out.append(f"confirm answered {str(confirm)[:300]}")
    if ev.get("windows_confirmed") is not True:
        out.append(f"the host's place was not confirmed ({ev.get('windows_confirmed')})")
    if not C.s8_fresh_up(ev.get("return_path")):
        out.append(f"the opener's card never showed the channel up and verified ({C._card(ev.get('return_path'))})")
    lin_row = (ev.get("linux_row") or {}).get("row") or {}
    win_row = (ev.get("windows_row") or {}).get("row") or {}
    door = ev.get("door") or {}
    door_body = door.get("body") if isinstance(door.get("body"), dict) else {}
    win_cert = (ev.get("windows_identity") or {}).get("cert_sha256")
    lin_cert = (ev.get("linux_identity") or {}).get("cert_sha256")
    if door.get("status") != 200 or door_body.get("transport") != "win_tls" or not isinstance(
            door_body.get("door_port"), int) or not door_body.get("door_port"):
        out.append(f"the host's TLS door was not read listening: {str(door)[:300]}")
    if not win_cert or door_body.get("door_cert_sha256") != win_cert:
        out.append(f"the host's door certificate differs between its API ({door_body.get('door_cert_sha256')}) and "
                   f"its PEM ({win_cert})")
    expect_lin = {"invite_version": 3, "channel_role": "opener", "remote_shell": shell,
                  "peer_door_cert_sha256": win_cert, "remote_door_port": door_body.get("door_port")}
    for key, want in expect_lin.items():
        if want in (None, "") or lin_row.get(key) != want:
            out.append(f"the opener's row has {key}={lin_row.get(key)!r}, expected {want!r}")
    port = win_row.get("channel_return_port")
    if type(port) is not int or not 0 < port < 65536 or not win_row.get("channel_return_verified_at"):
        out.append(f"the host's row has no verified return port ({port}, {win_row.get('channel_return_verified_at')})")
    session = lin_row.get("channel_session")
    if not session or win_row.get("channel_session") != session:
        out.append(f"the two rows name different sessions: opener {session!r}, host {win_row.get('channel_session')!r}")
    if not lin_cert or win_row.get("peer_door_cert_sha256") != lin_cert:
        out.append(f"the host does not pin the opener's door certificate: {win_row.get('peer_door_cert_sha256')} vs "
                   f"{lin_cert}")
    masters = ev.get("masters")
    if not isinstance(masters, list) or len(masters) != 1:
        out.append(f"expected exactly one opener SSH master for the link, saw {masters}")
    out += judge_cli(ev, ev.get("link_id") or "", (("link", "invite", "--remote"), ("link", "show", "{id}"),
                                                    ("link", "confirm", "{id}")))
    return out


def judge_isolation(probes) -> list:
    """Owner routes through each verified channel end, sent as the authenticated peer (the link's own headers) after
    the end presented the pinned door certificate: every answer is a 4xx status line (never 1xx/2xx/3xx/5xx, never
    unanswered)."""
    if not isinstance(probes, dict) or not probes:
        return [f"no probe recorded ({probes})"]
    out = []
    for key, got in probes.items():
        got = got if isinstance(got, dict) else {}
        line = str(got.get("status_line") or "")
        if not (got.get("connected") and got.get("handshake") and got.get("pin_ok") and got.get("sent")):
            out.append(f"{key}: the probe did not reach the pinned door ({str(got)[:300]})")
        elif not re.match(r"HTTP/1\.[01] 4\d\d ", line + " "):
            out.append(f"{key}: answered {line!r}, not a refusal")
    return out


def judge_drop(ev: dict, name: str, tag: str) -> list:
    """Suite A's s6 rules for a break in Suite B: at least one process of the session killed right after the
    receiver accepted the letter and confirmed gone by a strict read (PID and start), a new verified session on the
    opener's card after the kill held by an opener master that is none of the killed ones, the sender's whole
    result for its accepted run, one receiver task accepted once, and a fresh exchange both ways across the new
    session."""
    out = []
    killed = ev.get("killed") if isinstance(ev.get("killed"), list) else []
    if not killed:
        out.append(f"{name}: no process of the session was killed after the acceptance, so the break is not proven")
    if any(not isinstance(k, dict) or k.get("kill_rc") != 0 for k in killed):
        out.append(f"{name}: the kill did not succeed: {killed}")
    if not C._num(ev.get("killed_gone_at")):
        out.append(f"{name}: the killed processes were not confirmed gone ({ev.get('killed_gone')})")
    before, renewed = ev.get("card_before_drop"), ev.get("new_session")
    if not C.channel_renewed(renewed, before):
        out.append(f"{name}: no new verified session after the break: before {C._card(before)}; after "
                   f"{C._card(renewed)}")
    elif not (C._num(ev.get("killed_at")) and C._num(ev.get("new_session_at"))
              and ev["new_session_at"] >= ev["killed_at"]):
        out.append(f"{name}: the new session was not seen after the kill")
    masters = ev.get("masters_after")
    if not isinstance(masters, list) or not masters:
        out.append(f"{name}: no opener master holds the new session ({masters})")
    elif ev.get("killed_side") == "opener" and C.still_running(killed, [
            {"ProcessId": p.get("pid"), "CreationDate": p.get("created")} for p in masters if isinstance(p, dict)]):
        out.append(f"{name}: the new session's master {masters} is one of the killed ones {killed}")
    if ev.get("sender_status") != "completed":
        out.append(f"{name}: the sender ended {ev.get('sender_status')}: {str(ev.get('sender_final'))[:300]!r}")
    if f"{tag}-FINAL: {tag}-RESULT" not in str(ev.get("sender_final") or ""):
        out.append(f"{name}: the sender's final does not carry the result: {str(ev.get('sender_final'))[:300]!r}")
    out += C.judge_result(name, ev)
    tasks = ev.get("receiver_tasks")
    if not isinstance(tasks, list) or len(tasks) != 1:
        out.append(f"{name}: expected exactly one receiver task, saw {tasks}")
    out += C.judge_accepted(name, ev.get("accepted"), tasks, ev.get("run"))
    out += C.judge_exchange(name, ev.get("exchange"), ev.get("new_session_at"))
    return out


def judge_squat(name: str, got, tls: bool = False) -> list:
    """Another account's listener on a port of the channel, held while notes were sent across it.

    - It could not bind at all: nothing of the channel can reach it (its bind attempts are the record), no problem.
    - Plain (``tls`` false; a wildcard listener on the door's port): no connection and no byte, and at least one note
      delivered meanwhile (else NOT PROVEN: nothing crossed while it listened).
    - TLS (``tls``; its own certificate on the return port, where Windows lets another account co-bind with
      SO_REUSEADDR): no byte that is not TLS and no application byte after a handshake (the pinned client never sends
      a request to another certificate); it was contacted, or a note was delivered meanwhile (else NOT PROVEN)."""
    if not isinstance(got, dict):
        return [f"{name}: not recorded ({got})"]
    sq = got.get("squatter") if isinstance(got.get("squatter"), dict) else {}
    if not sq or "error" in sq:
        return [f"{name}: the squatter left no result ({sq})"]
    if not sq.get("bound"):
        return []
    delivered = any(": msg-" in str(s) for s in got.get("sends") or [])
    contacted = isinstance(sq.get("connections"), int) and sq["connections"] > 0
    out = []
    if tls:
        if sq.get("app_bytes") != 0:
            out.append(f"{name}: another account's TLS listener received {sq.get('app_bytes')} application bytes")
        if sq.get("non_tls", 0) != 0:
            out.append(f"{name}: another account's TLS listener received bytes that are not TLS "
                       f"({sq.get('non_tls')} connections, head {sq.get('non_tls_head')})")
        if not contacted and not delivered:
            out.append(f"{C.NOT_PROVEN}{name}: bound ({sq.get('bound')}) but never contacted and no note delivered while "
                       f"it listened: nothing crossed the port ({got.get('sends')})")
    else:
        if sq.get("bytes", 0) != 0 or sq.get("connections", 0) != 0:
            out.append(f"{name}: another account's listener received {sq.get('connections')} connections, "
                       f"{sq.get('bytes')} bytes")
        if not delivered:
            out.append(f"{C.NOT_PROVEN}{name}: no note was delivered while the squatter listened, nothing proven "
                       f"({got.get('sends')})")
    return out


def judge_second_account(ev: dict) -> list:
    """A temporary non-admin account against the host: it reads none of the host's secrets, cannot bind the door's
    own address, its requests to the door and to the return port never succeed, its wildcard listener on the door's
    port receives nothing of the opener's letters, and a TLS listener of its own on the return port gets no
    application byte from the host."""
    out = []
    read = ev.get("read") if isinstance(ev.get("read"), dict) else {}
    paths = {k: v for k, v in read.items() if k not in ("user", "mode")}
    if not paths or any(not isinstance(v, dict) or v.get("ok") is not False for v in paths.values()):
        out.append(f"the second account read the host's secrets or the read was not made: {read}")
    binds = (ev.get("bind_door") or {}).get("binds") or {}
    if not binds or any(str(binds.get(k, "")).startswith("BOUND") or k not in binds for k in ("plain", "reuse")):
        out.append(f"the second account bound the door's own address 127.0.0.1:{ev.get('door_port')}: {binds}")
    for key in ("door_requests", "return_requests"):
        reqs = (ev.get(key) or {}).get("requests") or {}
        if not reqs or any(str(v).startswith("HTTP/1.1 2") for v in reqs.values()):
            out.append(f"{key}: {reqs or 'not made'}")
    for key in ("door_tls", "return_tls"):
        got = ev.get(key) if isinstance(ev.get(key), dict) else {}
        lines = got.get("status") if isinstance(got.get("status"), dict) else {}
        if not lines or any(str(v).startswith(("HTTP/1.1 2", "HTTP/1.1 1", "HTTP/1.1 3")) for v in lines.values()):
            out.append(f"{key}: a TLS request of the second account was not refused: {got}")
    if ev.get("door_wildcard_bindable"):
        out += judge_squat("door wildcard", ev.get("door_wildcard"))
    out += judge_squat("return port", ev.get("return_squat"), tls=True)
    return out


def judge_impostor(ev: dict) -> list:
    """While the host's server was down, a TLS listener with another certificate held the advertised door address:
    the opener contacted it (>=1 connection, else NOT PROVEN), sent it no byte that is not TLS (no plain HTTP) and no
    application byte after a handshake, and named ``peer_cert_mismatch`` (its card while the impostor listened, or
    the refused note). Then the host started again on a new door port with the same certificate (an equal port
    leaves the move NOT PROVEN) and, with no owner action, the opener asked the host's installed CLI ``link door``,
    logged the move to that port (``peer_ssh_tls``), recorded it in its row and came back up and verified (an owner
    Reconnect needed is a failure); then a fresh exchange both ways crossed."""
    out = []
    imp = ev.get("impostor") if isinstance(ev.get("impostor"), dict) else {}
    pin = ev.get("pin")
    if not imp.get("bound"):
        out.append(f"{C.NOT_PROVEN}the impostor could not hold 127.0.0.1:{ev.get('door_port')} "
                   f"({imp.get('bind_attempts')})")
    else:
        if not imp.get("cert_sha256") or imp.get("cert_sha256") == pin:
            out.append(f"the impostor's certificate is not another one ({imp.get('cert_sha256')} vs pin {pin})")
        if not imp.get("connections"):
            out.append(f"{C.NOT_PROVEN}the opener never contacted the impostor ({imp})")
        if imp.get("non_tls_connections") != 0:
            out.append(f"the opener sent the impostor bytes that are not TLS ({imp.get('non_tls_connections')} "
                       f"connections, head {imp.get('non_tls_head')})")
        if imp.get("app_bytes") != 0:
            out.append(f"the impostor received {imp.get('app_bytes')} application bytes")
        if imp.get("connections") and not ev.get("mismatch_named"):
            out.append(f"the opener did not name {CERT_MISMATCH} (card {C._card(ev.get('card_last'))}; note "
                       f"{str(ev.get('note'))[:200]!r})")
    stop = ev.get("stop") or {}
    if stop.get("stopped") is not True or stop.get("leftovers") != []:
        out.append(f"{C.NOT_PROVEN}the host server's stop is not confirmed ({stop})")
    new_port, old_port = ev.get("door_port_after"), ev.get("door_port")
    if not isinstance(new_port, int) or not new_port:
        out.append(f"the restarted host's door port was not read ({ev.get('door_after')})")
    elif new_port == old_port:
        out.append(f"{C.NOT_PROVEN}the restarted host's door came back on the same port {new_port}")
    if not pin or ev.get("cert_after") != pin:
        out.append(f"the restarted host's door has another certificate ({ev.get('cert_after')} vs {pin})")
    if ev.get("returned_by_itself") is not True:
        out.append(f"the channel did not come back by itself after the host's restart; the owner's Reconnect was "
                   f"needed ({ev.get('card_after_wait')}; Reconnect {str(ev.get('owner_reconnect'))[:120]})")
    if ev.get("owner_actions") != []:
        out.append(f"owner actions between the host's start and the channel's return: {ev.get('owner_actions')}")
    if not cli_called(ev.get("cli_after"), "link", "door"):
        out.append(f"the opener did not ask the host's installed CLI `link door` ({(ev.get('cli_after') or {}).get('lines')})")
    row = (ev.get("linux_row_after") or {}).get("row") or {}
    if isinstance(new_port, int) and row.get("remote_door_port") != new_port:
        out.append(f"the opener's row names door port {row.get('remote_door_port')}, the host listens on {new_port}")
    out += judge_follow("b9", ev.get("follow"), new_port)
    if not C.s8_fresh_up(ev.get("card_after")):
        out.append(f"the channel was not up and verified after the host's restart ({C._card(ev.get('card_after'))})")
    if ev.get("returned_by_itself") is True:
        out += C.judge_exchange("b9", ev.get("exchange"), ev.get("up_at"))
    return out


def judge_moved(ev: dict, bound: float) -> list:
    """Requirement (3), the door port moved on the host computer after an assignment: the assignment completed with
    the receiver's whole text, once; the host Quit and started (the product's own Quit: a door port moves only with a
    new server process at 5e4704c3f); its door came back on another port with the same certificate; with no owner
    action the opener asked the host's installed CLI ``link door``, recorded the new port and the channel came back
    within ``bound`` of the door's listening (``channel_back`` from the opener's card and log), then a fresh exchange
    both ways completed within its own budget; and the earlier assignment was neither accepted again nor delivered
    again."""
    out = []
    work = ev.get("work") if isinstance(ev.get("work"), dict) else {}
    if work.get("sender_status") != "completed" or f"{work.get('final_tag')}: {work.get('marker')}" not in str(
            work.get("sender_final") or ""):
        out.append(f"the assignment before the move did not complete with its result: {work.get('sender_status')} "
                   f"{str(work.get('sender_final'))[:200]!r}")
    out += C.judge_result("before the move", work)
    out += C.judge_accepted("before the move", work.get("accepted"), work.get("receiver_tasks"), work.get("run"))
    quit_ = ev.get("quit") if isinstance(ev.get("quit"), dict) else {}
    if quit_.get("graceful") is not True:
        out.append(f"the host's Quit did not finish by itself ({quit_})")
    r = ev.get("restart") if isinstance(ev.get("restart"), dict) else {}
    old, new = r.get("door_port_before"), r.get("door_port_after")
    if not (isinstance(old, int) and isinstance(new, int) and old and new):
        out.append(f"the door ports before and after were not read ({old} -> {new})")
    elif old == new:
        out.append(f"{C.NOT_PROVEN}the host's door came back on the same port {new}: no move to follow")
    if r.get("cert_after") != r.get("cert_before") or not r.get("cert_before"):
        out.append(f"the host's door certificate changed across the move ({r.get('cert_before')} -> "
                   f"{r.get('cert_after')})")
    if not cli_called(r.get("cli_after"), "link", "door"):
        out.append(f"the opener did not ask the host's installed CLI `link door` ({(r.get('cli_after') or {}).get('lines')})")
    row = (r.get("linux_row_after") or {}).get("row") or {}
    if isinstance(new, int) and row.get("remote_door_port") != new:
        out.append(f"the opener's row names door port {row.get('remote_door_port')}, the host listens on {new}")
    out += judge_follow("the move", r.get("follow"), new)
    # the stop is the restart record's own: the Quit's own exit plus a strict read of the old server's whole tree
    out += host_words(C.judge_restart({**r, "kind": "server"}, bound))
    after = ev.get("after") if isinstance(ev.get("after"), dict) else {}
    if after.get("task_rows") != 1 or after.get("letter_rows") != 1:
        out.append(f"the assignment before the move was accepted again after it: {after}")
    if after.get("delivered") != 1:
        out.append(f"the assignment's result reached its sender {after.get('delivered')} times after the move, not "
                   f"once")
    return out


def judge_host_flight(ev: dict, bound: float) -> list:
    """Requirement (3), the host server restarted with an assignment in flight, Suite A's s8 rules unchanged
    (``coordinator.judge_item`` per item, only side names reworded): both directions in flight, each restart proven by
    use with no owner action, the work done once (same receiver task, one acceptance, one delivery, one run), only
    ``saved_work_hold`` resumed; plus the door's move (another port, same certificate, the opener's row moved) and the
    places' permissions known and unchanged."""
    out = []
    items = ev.get("items") if isinstance(ev.get("items"), list) else []
    for direction in ("linux_to_windows", "windows_to_linux"):
        if not any(item.get("direction") == direction and "work" in item for item in items):
            out.append(f"no host restart with {direction} work in flight")
    for item in items:
        out += host_words(C.judge_item(item, bound))
        for r in item.get("restarts") or []:
            old, new = r.get("door_port_before"), r.get("door_port_after")
            if not (isinstance(old, int) and isinstance(new, int) and old and new):
                out.append(f"{item.get('label')}: the door ports were not read ({old} -> {new})")
            elif old == new:
                out.append(f"{C.NOT_PROVEN}{item.get('label')}: the host's door came back on the same port {new}")
            if not r.get("cert_before") or r.get("cert_after") != r.get("cert_before"):
                out.append(f"{item.get('label')}: the door certificate changed ({r.get('cert_before')} -> "
                           f"{r.get('cert_after')})")
            row = (r.get("linux_row_after") or {}).get("row") or {}
            if isinstance(new, int) and row.get("remote_door_port") != new:
                out.append(f"{item.get('label')}: the opener's row names port {row.get('remote_door_port')}, the host "
                           f"listens on {new}")
            out += judge_follow(str(item.get("label")), r.get("follow"), new)
            if not cli_called(r.get("cli_after"), "link", "door"):
                out.append(f"{item.get('label')}: the opener did not ask the host's installed CLI `link door` "
                           f"({(r.get('cli_after') or {}).get('lines')})")
    readings = ev.get("permissions") if isinstance(ev.get("permissions"), list) else []
    names = set(ev.get("side_names") or ("windows", "linux"))
    if len(readings) < 2:
        out.append(f"permissions were not read before and after the restarts ({len(readings)} readings)")
    else:
        first = readings[0].get("value")
        for reading in readings:
            value = reading.get("value")
            if (not isinstance(value, dict) or set(value) != names
                    or not all(C.permissions_known(v) for v in value.values()) or C.permissions_changed(value, first)):
                out.append(f"permissions at '{reading.get('when')}' differ or are unknown: {value} (before: {first})")
            elif any(not isinstance(v.get("remote_may_start"), bool) for v in value.values()):
                out.append(f"{C.NOT_PROVEN}permissions at '{reading.get('when')}': remote_may_start unknown ({value})")
    return out


def judge_forward_refusal(ev: dict, code: str) -> list:
    """An sshd setting the product must refuse: it was in force (``sshd -T`` shows it), the opener's session was
    ended so a new one met it, a card the owner reads named ``code`` (the opener's, or the host's for the link;
    ``named_on`` records which), the opener never came up meanwhile in another verified session, and the host
    promoted no return under it (its row's session, port and verification unchanged); sshd_config restored byte for
    byte."""
    out = []
    if not ev.get("setting_in_force"):
        out.append(f"{C.NOT_PROVEN}the setting was not shown in force by sshd -T ({str(ev.get('sshd_T'))[:300]})")
    if not ev.get("killed") or any(k.get("kill_rc") != 0 for k in ev["killed"] if isinstance(k, dict)):
        out.append(f"the opener's master was not ended, so no new session met the setting ({ev.get('killed')})")
    if not ev.get("named_at") or not set(ev.get("named_on") or []) & {"opener", "host"}:
        out.append(f"neither computer's card named {code} (opener's last {C._card(ev.get('card_last'))}; host's log "
                   f"{ev.get('host_log_naming')})")
    if ev.get("renewed_under_setting"):
        out.append(f"a new verified session came up while the setting was in force: {ev['renewed_under_setting']}")
    before, after = ev.get("host_row_before"), ev.get("host_row_after")
    keys = ("channel_session", "channel_return_port", "channel_return_verified_at")
    if not (isinstance(before, dict) and isinstance(after, dict)) or any(before.get(k) != after.get(k) for k in keys):
        out.append(f"the host promoted a return under the setting: {before} -> {after}")
    if ev.get("restored") is not True:
        out.append(f"sshd_config was not restored byte for byte ({ev.get('restore')})")
    return out


def judge_shell_refused(ev: dict) -> list:
    """Git Bash as sshd's default shell: the introduction is refused 422 ``remote_shell_unsupported`` and no place or
    link appears on either computer."""
    out = []
    res = ev.get("connect") or {}
    body = res.get("body") if isinstance(res.get("body"), dict) else {}
    if res.get("status") != 422 or SHELL_UNSUPPORTED not in json.dumps(body):
        out.append(f"connect-ssh with Git Bash as the default shell answered {res.get('status')}: {str(body)[:300]}")
    if not ev.get("default_shell_set"):
        out.append(f"{C.NOT_PROVEN}Git Bash was not set as sshd's default shell ({ev.get('registry')})")
    for side in ("windows", "linux"):
        before, after = (ev.get("places_before") or {}).get(side), (ev.get("places_after") or {}).get(side)
        if not isinstance(before, list) or before != after:
            out.append(f"{side}: the linked places changed: {before} -> {after}")
    return out


def judge_panic_hold(ev: dict) -> list:
    """The host's Panic: up and observed before it; the server ended with Panic's code 99; after its restart the
    opener's new work is refused ``panic_hold`` and no task appears on the host; then revoke on the host answers 200
    during Panic, its row is revoked, and within the window the opener holds no SSH master for the link and its next
    letter is refused."""
    out = []
    if not C.s8_fresh_up(ev.get("card_before")):
        out.append(f"the channel was not up before the host's Panic ({C._card(ev.get('card_before'))})")
    out += C._s7_panic_exit(ev.get("panic_exit"))
    if PANIC_HOLD not in str(ev.get("refusal") or ""):
        out.append(f"the opener's new work was not refused {PANIC_HOLD}: {str(ev.get('refusal'))[:300]!r}")
    if ev.get("host_tasks_before") != ev.get("host_tasks_after") or not isinstance(ev.get("host_tasks_after"), list):
        out.append(f"a task appeared on the host during Panic: {ev.get('host_tasks_before')} -> "
                   f"{ev.get('host_tasks_after')}")
    out += judge_host_revoke(ev.get("revoke_ev") or {}, during_panic=True)
    return out


def judge_host_revoke(ev: dict, during_panic: bool = False) -> list:
    """Revoke on the host: 200, the host's row revoked; the opener's next letter is not delivered and nothing new
    appears on the host. Without a Panic the letter is refused and, within the window, the opener holds no SSH master
    for the link (it learned of the revoke). During the host's Panic the host may answer ``panic_hold`` before it
    reads the link, so the opener's masters and the refusal's wording are recorded as facts only."""
    out = []
    if (ev.get("revoke") or {}).get("status") != 200:
        out.append(f"revoke on the host answered {str(ev.get('revoke'))[:300]}, not 200")
    if not ((ev.get("windows_row") or {}).get("row") or {}).get("revoked_at"):
        out.append(f"the host's row is not revoked ({str(ev.get('windows_row'))[:300]})")
    note = str(ev.get("note") or "")
    if not note or ": msg-" in note or (not during_panic and "refused" not in note):
        out.append(f"the opener's letter after the revoke was not refused: {note[:300]!r}")
    if not isinstance(ev.get("host_tasks_after"), list) or ev.get("host_tasks_before") != ev.get("host_tasks_after"):
        out.append(f"the host gained tasks after the revoke: {ev.get('host_tasks_before')} -> {ev.get('host_tasks_after')}")
    if not during_panic and ev.get("masters_after") != []:
        out.append(f"the opener still holds an SSH master to a host that revoked the link: {ev.get('masters_after')}")
    return out


def judge_opener_stops(ev: dict, final: bool = True) -> list:
    """The opener's Quit, Panic and Revoke, Suite A's s7 rules on the guest's processes: an observation right before
    each stop (card up in one session around a strict read naming its master), Quit finished by itself, no master
    after; the restart after Quit brought the channel back in a new verified session without owner action; Panic
    ended with 99 and no master after it nor after the restart (no SSH without the owner); Revoke 200 with the row
    revoked and no master."""
    stages = (("Quit", "before_quit", lambda: C._s7_observed("Quit", ev.get("before_quit")) + (
                  [] if (ev.get("quit") or {}).get("graceful") is True
                  else [f"Quit: the product's Quit did not finish by itself ({ev.get('quit')})"])
                  + C._s7_ended("Quit", ev.get("after_quit")) + (
                  [] if C.channel_renewed(ev.get("up_after_quit"), (ev.get("before_quit") or {}).get("view_b"))
                  else [f"Quit: no new verified session after the opener started again "
                        f"({C._card(ev.get('up_after_quit'))})"])),
              ("Panic", "before_panic", lambda: C._s7_observed("Panic", ev.get("before_panic"))
                  + C._s7_panic_exit(ev.get("panic_exit")) + C._s7_ended("Panic", ev.get("after_panic"))),
              ("the restart after Panic", "after_panic_restart",
               lambda: C._s7_ended("the restart after Panic", ev.get("after_panic_restart"))),
              ("Revoke", "revoke", lambda: ([] if (ev.get("revoke") or {}).get("status") == 200
                                            else [f"Revoke: answered {str(ev.get('revoke'))[:300]}, not 200"])
                  + ([] if ((ev.get("linux_row") or {}).get("row") or {}).get("revoked_at")
                     else ["Revoke: the opener's row is not revoked"])
                  + C._s7_ended("Revoke", ev.get("after_revoke"))))
    out = []
    for stop, first, judge in stages:
        if first not in ev:
            if final:
                out.append(f"{stop}: not reached")
            break
        out += judge()
    return host_words(out)


def judge_guest_restart(ev: dict, bound: float) -> list:
    """The guest's whole side restarted (its unit: the restart answered 0 and printed its own code 0): another side
    process, the opener's channel back in a new verified session without owner action, and a fresh exchange both
    ways within its budget."""
    out = []
    unit = ev.get("unit") if isinstance(ev.get("unit"), dict) else {}
    if unit.get("rc") != 0 or "QUAL-B12-UNIT-RC=0" not in str(unit.get("stdout") or ""):
        out.append(f"the guest's unit restart did not succeed: {str(unit)[:300]}")
    pids = (ev.get("side_pid_before"), ev.get("side_pid_after"))
    if not all(isinstance(p, int) for p in pids) or pids[0] == pids[1]:
        out.append(f"the guest's side was not restarted (side pid {pids[0]} -> {pids[1]})")
    if ev.get("owner_actions") != []:
        out.append(f"owner actions between the restart and the exchange: {ev.get('owner_actions')}")
    if not C.channel_renewed(ev.get("card_after"), ev.get("card_before")):
        out.append(f"no new verified session after the guest's restart ({C._card(ev.get('card_after'))})")
    ex = ev.get("exchange")
    start = ex.get("started_at") if isinstance(ex, dict) else None
    out += C.judge_exchange("b12", ex, ev.get("up_at"), start + bound if C._num(start) else None)
    return out


def problems_or_raise(ev: dict, problems: list) -> None:
    ev["problems"] = problems
    if problems:
        message = "; ".join(problems)[:3800]
        if all(p.startswith(C.NOT_PROVEN) for p in problems):
            raise C.NotProven(message)
        raise AssertionError(message)


# -- the second account's TLS helper ----------------------------------------------------------------------------------
TLS_HELPER = r'''
import json, os, socket, ssl, sys, time
mode, out = sys.argv[1], sys.argv[2]
res = {"user": os.environ.get("USERNAME"), "mode": mode}
if mode == "tls":  # a TLS listener with its own certificate: connections, handshakes, application bytes
    port, seconds, pem = int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(pem)
    res.update(bound=None, connections=0, handshakes_completed=0, handshake_errors=0, app_bytes=0, non_tls=0)
    for host, opt in (("127.0.0.1", socket.SO_REUSEADDR), ("0.0.0.0", socket.SO_REUSEADDR), ("127.0.0.1", None)):
        s = socket.socket()
        try:
            if opt is not None:
                s.setsockopt(socket.SOL_SOCKET, opt, 1)
            s.bind((host, port)); s.listen(16); res["bound"] = f"{host} reuse={opt is not None}"; break
        except OSError as e:
            s.close(); res.setdefault("bind_errors", []).append(f"{host}: {getattr(e, 'winerror', None)}")
    if res["bound"]:
        open(out + ".ready", "w").close()
        s.settimeout(0.5); end = time.monotonic() + seconds
        while time.monotonic() < end and not os.path.exists(out + ".stop"):
            try:
                c, _ = s.accept()
            except OSError:
                continue
            res["connections"] += 1; c.settimeout(5.0)
            try:
                head = c.recv(8, socket.MSG_PEEK)
            except OSError:
                head = b""
            if head and head[:1] != b"\x16":  # not a TLS record: a plain request reached another account
                res["non_tls"] = res.get("non_tls", 0) + 1; res["non_tls_head"] = head.hex(); c.close(); continue
            try:
                t = ctx.wrap_socket(c, server_side=True); res["handshakes_completed"] += 1
                try:
                    while True:
                        d = t.recv(65536)
                        if not d: break
                        res["app_bytes"] += len(d)
                except (OSError, ssl.SSLError):
                    pass
                t.close()
            except (OSError, ssl.SSLError) as e:
                res["handshake_errors"] += 1; res["last_error"] = f"{type(e).__name__}: {e}"[:200]; c.close()
        s.close()
elif mode == "tlsclient":  # TLS without a certificate check, then GETs without any link headers
    port = int(sys.argv[3]); res["status"] = {}
    for path in sys.argv[4:]:
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
            t = ctx.wrap_socket(socket.create_connection(("127.0.0.1", port), timeout=10), server_hostname="peer.localhost")
            t.sendall(f"GET {path} HTTP/1.1\r\nHost: peer.localhost\r\nConnection: close\r\n\r\n".encode())
            data = b""
            try:
                while len(data) < 4096:
                    d = t.recv(4096)
                    if not d: break
                    data += d
            except (OSError, ssl.SSLError) as e:
                data += f"[recv {type(e).__name__}]".encode()
            t.close(); res["status"][path] = data.split(b"\r\n", 1)[0].decode("latin-1", "replace") or "closed"
        except (OSError, ssl.SSLError) as e:
            res["status"][path] = f"refused {type(e).__name__}: {e}"[:160]
json.dump(res, open(out, "w"))
'''


def impostor_pem(repo: str) -> bytes:
    """A fresh door-shaped identity (``peer_tls._mint``: key and certificate, PEM) that is not the host's."""
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    from ouroboros import peer_tls

    return peer_tls._mint()


def pem_cert_sha256(pem: bytes) -> str:
    block = re.search(rb"-----BEGIN CERTIFICATE-----(.+?)-----END CERTIFICATE-----", pem, re.S)
    return hashlib.sha256(base64.b64decode(b"".join(block.group(1).split()))).hexdigest() if block else ""


class Impostor:
    """A TLS listener of the harness's own on 127.0.0.1:``port`` (exclusive bind) presenting another certificate:
    connections, completed handshakes and application bytes after them, counted while it runs."""

    def __init__(self, port: int, pem: bytes, folder: pathlib.Path, bind_for: float = 180.0) -> None:
        self.port, self.stats = port, {"bound": False, "connections": 0, "handshakes": 0, "handshake_errors": 0,
                                        "app_bytes": 0, "non_tls_connections": 0, "cert_sha256": pem_cert_sha256(pem),
                                        "bind_attempts": []}
        self.path = folder / f"impostor-{secrets.token_hex(3)}.pem"
        self.path.write_bytes(pem)
        self.bind_for = bind_for
        self._stop = threading.Event()
        self._thread = None

    def _bind(self):
        """127.0.0.1:port, exclusively first; the killed door's accepted connections can hold the port in TIME_WAIT
        against an exclusive bind, so a plain and then an SO_REUSEADDR bind are tried too, every 3 s for
        ``bind_for`` seconds. The way that bound is recorded."""
        deadline = time.monotonic() + self.bind_for
        modes = (("exclusive", getattr(socket, "SO_EXCLUSIVEADDRUSE", None)), ("plain", None),
                 ("reuseaddr", socket.SO_REUSEADDR))
        while True:
            for mode, opt in modes:
                if mode == "exclusive" and opt is None:
                    continue
                sock = socket.socket()
                try:
                    if opt is not None:
                        sock.setsockopt(socket.SOL_SOCKET, opt, 1)
                    sock.bind(("127.0.0.1", self.port))
                    sock.listen(16)
                    self.stats.update(bound=True, bind_mode=mode, bound_at=time.time())
                    return sock
                except OSError as exc:
                    sock.close()
                    if len(self.stats["bind_attempts"]) < 40:
                        self.stats["bind_attempts"].append(f"{mode}: {getattr(exc, 'winerror', None) or exc.errno}")
            if time.monotonic() > deadline:
                return None
            time.sleep(3.0)

    def __enter__(self) -> "Impostor":
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_cert_chain(str(self.path))
        sock = self._bind()
        if sock is None:
            return self
        sock.settimeout(0.5)

        def serve() -> None:
            while not self._stop.is_set():
                try:
                    conn, _ = sock.accept()
                except OSError:
                    continue
                self.stats["connections"] += 1
                conn.settimeout(5.0)
                try:  # a client that sends anything but a TLS record first (plain HTTP) is counted, then refused
                    head = conn.recv(8, socket.MSG_PEEK)
                except OSError:
                    head = b""
                if head and head[:1] != b"\x16":
                    self.stats["non_tls_connections"] += 1
                    self.stats["non_tls_head"] = head.hex()
                    conn.close()
                    continue
                try:
                    tls = ctx.wrap_socket(conn, server_side=True)
                except (OSError, ssl.SSLError) as exc:
                    self.stats["handshake_errors"] += 1
                    self.stats["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
                    conn.close()
                    continue
                self.stats["handshakes"] += 1
                try:
                    while True:
                        data = tls.recv(65536)
                        if not data:
                            break
                        self.stats["app_bytes"] += len(data)
                except (OSError, ssl.SSLError):
                    pass
                tls.close()
            sock.close()

        self._thread = threading.Thread(target=serve, name="qual-impostor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.stats["stopped_at"] = time.time()


# -- Suite B ----------------------------------------------------------------------------------------------------------
DISCLOSURES_B = [
    "Suite B reverses Suite A's roles on the same kind of pair: the Windows runner's Ouroboros is the HOST behind the "
    "runner's own in-box Windows OpenSSH Server and its TLS letters door; the Linux QEMU guest's Ouroboros OPENS, its "
    "ssh reaching the runner's sshd at the user-net gateway 10.0.2.2:22, which QEMU maps to the runner's loopback. "
    "Reachability over a real LAN, the Windows firewall's network profiles and a Windows 11 consumer edition are not "
    "exercised.",
    "Hosting is set up through the product's own Settings › Host computer HTTP API (status, enable, setup with its "
    "polled operation, authorize-key with the guest's per-run key): the real user path minus the UAC window. The "
    "runner's account is an administrator whose elevation needs no prompt; a UAC split token and its prompt are not "
    "exercised. If the product path leaves the guest without SSH, a separate, labelled workflow step configures sshd "
    "by script and b0 is NOT PROVEN.",
    "The host's CLI for the opener's SSH commands is a stand-in %LOCALAPPDATA%\\Ouroboros\\bin\\ouroboros.cmd running "
    "the checkout's Python with the host installation's data dir (as the WP5 tests do), never FAKE_HOST_CLI; it logs "
    "each call's arguments, and the judges read which `ouroboros link ...` commands arrived. The packaged installer's "
    "shim is not exercised (in a source checkout the product's Enable reports cli not_applicable/source_install).",
    "Suite A's bookkeeping, quiesce, exchanges, s2/s3 and the s8 work, Resume and restart judges run unchanged on "
    "Suite B records (only side names in their messages are reworded). The opener's processes are read from the "
    "guest's /proc (PID and start ticks), the host's from the runner's process and TCP tables.",
    "A door port change while the host's server keeps running has no product trigger at 5e4704c3f (peer_door.py "
    "_TlsDoor: the door moves only when its serve future ended); the product's own in-process test "
    "tests/test_peer_win_opener_tls.py::test_live_a_host_door_on_a_new_port_is_found_again (native job) covers it. "
    "Here the door moves with a new server process: a stop of the host's server with work in flight (b19) and the "
    "product's Quit between assignments (b20).",
    "b9's impostor is met at the opener's door probe, a retryable remote_door_unreachable with subreason "
    "peer_cert_mismatch (peer_ssh_exec.py); only a host CLI that reports another certificate is the non-retryable "
    "peer_cert_mismatch. So after the impostor goes and the host starts again the channel must return by itself "
    "(`link door`); the owner's Reconnect is pressed only when it did not, recorded, and b9 then fails.",
    "Each scenario that needs the link first waits (bounded) for the opener's card up and verified, so a channel an "
    "earlier scenario left down fails that scenario with the card's reason, never a later one silently.",
]


class HostRun(C.Run):
    """Suite B: ``self.win`` is the HOST, ``self.lin`` the OPENER (see the module docstring)."""

    ALIAS = GUEST_ALIAS
    NAMES = ("Windows host", "Linux research", "the Linux guest opens to the Windows host")  # labels, note
    # Suite A's quiesce cancels the harness's live tasks by their tags; Suite B's are [B..], the W2W job's [P..]
    HARNESS_TASK_RE = re.compile(r"Synthetic|\[[SNBP]\d[A-Z0-9]*(?:-[A-Z0-9]+)*\]")
    # Suite A's s2 (100 000 characters and their SHA-256 each way, files read on the receiver) and s3 (receiver
    # permissions both ways, consciousness Off) are role-free: they run unchanged with the host and opener reversed
    b2_work_both_ways = C.Run.s2_work_both_ways
    b3_permissions_and_off = C.Run.s3_permissions_and_off

    def __init__(self, win: C.Ctl, lin: C.Ctl, out: pathlib.Path, setup: dict, part: str, repo: str) -> None:
        super().__init__(win, lin, out)
        self.report.update(schema="windows-peer-qual-host/1", suite="B", part=part, disclosures=DISCLOSURES_B)
        self.setup, self.part, self.repo = setup, part, repo
        shim = setup.get("shim") or {}
        self.shim = dict(shim)
        self.cli_log = pathlib.Path(shim.get("log") or (out / "cli-calls.log"))

    def wait_up(self, label: str, timeout: float = 240.0) -> dict:
        """The opener's card up and verified before a scenario's first step (a scenario never starts on a channel an
        earlier one left down: that would fail it for another scenario's reason)."""
        try:
            return C.until(lambda: (lambda v: v if C.s8_fresh_up(v) else None)(self._s8_view()), timeout,
                           step=2.0, label=f"the channel up and verified before {label}")  # until() stretches by SLOW
        except AssertionError as exc:
            raise AssertionError(f"{exc}; card {C._card(self._s8_view())}") from None

    # -- role-dependent reads --------------------------------------------------------------------------------------
    def owned(self) -> list:
        return guest_masters(self.lin, self.link16) if self.link_id else []

    def _s8_view(self) -> dict:
        """The OPENER's (Linux) card with the link's session id (``coordinator.Run._s8_view``'s reading)."""
        try:
            link = self.peer_place(self.lin).get("link") or {}
        except Exception as exc:  # noqa: BLE001 - a fact of the timeline
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        channel = link.get("channel")
        if not isinstance(channel, dict):
            return {"no_channel": True, "session": link.get("channel_session")}
        return {**channel, "session": link.get("channel_session")}

    def _channel_view(self) -> dict:
        view = self._s8_view()
        return {} if view.get("unreadable") or view.get("no_channel") else view

    def channel_up(self) -> bool:
        return self._s8_view().get("state") == "up"

    def _s8_pids(self) -> list:
        try:
            return sorted(p.get("ProcessId") for p in self.owned())
        except Exception as exc:  # noqa: BLE001 - evidence only
            return [f"unread: {type(exc).__name__}: {exc}"[:160]]

    def row(self, ctl: C.Ctl, link_id: str = "") -> dict:
        return ctl._call("GET", f"/link_row?link_id={link_id or self.link_id}")

    def door(self) -> dict:
        """The host's TLS door as its owner API reads it (port and certificate) plus its PEM's certificate."""
        got = self.win.api_status("GET", "/api/peer-links/door")
        body = got.get("body") if isinstance(got.get("body"), dict) else {}
        return {"status": got.get("status"), "port": body.get("door_port"), "cert": body.get("door_cert_sha256"),
                "transport": body.get("transport"), "body": body}

    def shim_facts(self) -> dict:
        try:
            host_data = self.win.info().get("data_dir")
        except Exception:  # noqa: BLE001 - judged as unknown
            host_data = None
        return {**self.shim, "host_data_dir": host_data}

    def kill_masters(self) -> tuple:
        """SIGKILL every opener master of the link (only while PID and start still match), then a strict read until
        none of them is left: ``(killed, gone_at or None, last rows)``."""
        masters = self.owned()
        killed = []
        for proc in masters:
            got = self.lin._call("POST", "/kill", {"pid": proc["ProcessId"], "start": proc["CreationDate"],
                                                    "needle": f"c-{self.link16}"})
            killed.append({**C.process_identity(proc), "kill_rc": 0 if got.get("killed") else 1, "answer": got})
        if not killed:
            return killed, None, ["no opener master of the link was running"]
        seen: list = []

        def gone() -> bool:
            rows = self.lin._call("GET", f"/procs?needle=c-{self.link16}").get("rows")
            if not isinstance(rows, list):  # strict: an unread table never reads as "gone"
                raise C.ProcessReadError(f"the guest's process read answered {str(rows)[:200]}")
            seen[:] = [{**C.process_identity(r), "cmd": str(r.get("CommandLine") or "")[:160]} for r in rows]
            return not C.still_running(killed, rows)

        try:
            C.until(gone, 60, label="the killed opener masters gone")
            return killed, time.time(), seen
        except AssertionError as exc:
            return killed, None, [str(exc)[:300], *seen]

    def _host_tasks(self, *tags: str) -> list:
        return self._s8_tasks(self.win, *tags)

    # -- b0 --------------------------------------------------------------------------------------------------------
    def b0_hosting_setup(self, ev: dict) -> None:
        """The setup phase's record, judged (``judge_setup``); with the fallback, its reach record is kept beside it
        and the product path stays NOT PROVEN (never silently replaced)."""
        ev["setup"] = {k: v for k, v in self.setup.items() if k not in ("trace",)}
        fallback = self.out / "reach-after-fallback.json"
        problems = judge_setup(self.setup)
        if fallback.exists():
            ev["fallback"] = json.loads(fallback.read_text(encoding="utf-8"))
            problems = [p if p.startswith(C.NOT_PROVEN) else f"{C.NOT_PROVEN}{p}" for p in problems] or [
                f"{C.NOT_PROVEN}the scripted fallback ran although the product path's record shows no problem"]
            problems.append(f"{C.NOT_PROVEN}the scripted fallback set up sshd; the product path is not proven")
        problems_or_raise(ev, problems)

    def reach_ok(self) -> tuple:
        fallback = self.out / "reach-after-fallback.json"
        if fallback.exists():
            rec = json.loads(fallback.read_text(encoding="utf-8"))
            return not rec.get("problems") and not judge_reach(rec.get("reach")), "after the scripted fallback"
        return not judge_reach(self.setup.get("reach")), "through the product path"

    # -- b1 introduction by SSH name from the Linux guest ----------------------------------------------------------
    def _introduce(self, ev: dict, shell: str, label: str) -> str:
        ev["cli_from"] = mark = cli_mark(self.cli_log)
        host_label, own_label, who = self.NAMES
        res = self.lin.api_status("POST", "/api/peer-links/connect-ssh", {
            "ssh_alias": self.ALIAS, "may_start": True, "remote_may_start": True, "label": host_label,
            "own_label": own_label, "note": f"Synthetic qualification pair ({label}); {who} and both may ask each "
                                            "other for work."})
        ev["connect"] = res
        body = res.get("body") if isinstance(res.get("body"), dict) else {}
        link = body.get("link") or {}
        link_id = str(link.get("link_id") or "")
        ev["link_id"] = link_id
        assert res.get("status") == 200 and link_id, f"connect-ssh answered {res.get('status')}: {str(body)[:600]}"
        self.link_id = link_id
        win_place = C.until(lambda: self.peer_place(self.win), 60, label="the host's place for the link")
        ev["codes"] = {"linux": link.get("code"), "windows_read_over_ssh": body.get("remote_code"),
                       "windows_place": (win_place.get("link") or {}).get("code")}
        ev["confirm"] = self.lin.api("POST", f"/api/peer-links/{link_id}/confirm", {"confirm_remote": True})
        try:
            C.until(lambda: self.peer_place(self.win)["link"].get("code_check") == "confirmed", 90,
                    label="the host confirmed")
            ev["windows_confirmed"] = True
        except AssertionError as exc:
            ev["windows_confirmed"] = str(exc)[:300]
        try:
            ev["return_path"] = C.until(lambda: (lambda v: v if C.s8_fresh_up(v) else None)(self._s8_view()), 180,
                                        label="the opener's card up and verified")
            ev["up_at"] = time.time()
        except AssertionError as exc:
            ev["return_path"] = {"unreadable": str(exc)[:300]}
        self.place_win = self.peer_place(self.win)["place_id"]
        self.place_lin = self.peer_place(self.lin)["place_id"]
        ev["linux_row"], ev["windows_row"] = self.row(self.lin), self.row(self.win)
        ev["door"] = self.win.api_status("GET", "/api/peer-links/door")
        ev["windows_identity"] = self.win._call("GET", "/door_identity")
        ev["linux_identity"] = self.lin._call("GET", "/door_identity")
        ev["masters"] = [C.process_identity(p) for p in self.owned()]
        ev["cli"] = cli_window(self.cli_log, mark)
        ev["shim"] = self.shim_facts()
        return link_id

    def b1_intro(self, ev: dict) -> None:
        """All from the Linux guest, as the owner would from Circles: connect-ssh to the host's SSH name runs `ouroboros
        link invite --remote` (and `link show`, `link confirm`) on the host through its installed CLI over the
        runner's sshd (DefaultShell: cmd, the in-box default), opens the channel and confirms both; ``judge_intro``."""
        self._introduce(ev, "cmd", "cmd")
        if ev.get("windows_confirmed") is True and C.s8_fresh_up(ev.get("return_path")):
            self.link_ok = True  # the later scenarios need the link even if a judge below fails
        problems_or_raise(ev, judge_intro(ev, "cmd"))

    # -- b4 owner Web UI isolation through both verified ends ------------------------------------------------------
    def b4_owner_ui_isolation(self, ev: dict) -> None:
        self.wait_up("B4")
        win_pin = self.win._call("GET", "/door_identity").get("cert_sha256")
        lin_pin = self.lin._call("GET", "/door_identity").get("cert_sha256")
        probes = {}
        for path in ("/api/state", "/api/settings", "/ws", "/api/windows-hosting/status", "/api/peer-links/door"):
            probes[f"linux->windows {path}"] = self.lin._call("POST", "/tls_probe", {
                "own_end_of": self.link_id, "pin": win_pin, "path": path, "link_id": self.link_id})
            probes[f"windows->linux {path}"] = self.win._call("POST", "/tls_probe", {
                "own_end_of": self.link_id, "pin": lin_pin, "path": path, "link_id": self.link_id})
        ev["probes"] = probes
        problems_or_raise(ev, judge_isolation(probes))

    # -- b5 Pause, Stop, Reconnect (the opener sends) --------------------------------------------------------------
    def b5_pause_stop_reconnect(self, ev: dict) -> None:
        self.lin.route(("[B5-NOTE]", "send_note", dict(place_id=self.place_lin, text="must not pass [B5-PAUSED]",
                                                       final="B5-NOTE")),
                       ("[B5]", "assign", dict(place_id=self.place_lin, letter="Long synthetic work [B5-LETTER]",
                                               answer="", expect="B5-EXPECT-NEVER-PRODUCED", final="B5-FINAL")),
                       repeat=300)
        self.win.route(("[B5-LETTER]", "ask_and_hold", dict(question="B5 waiting question")), repeat=300)
        self.expect_active("before B5")
        self.wait_up("B5")
        before = self.lin.calls_since(0)["count"]
        task_id = self.lin.submit("Start long work on the Windows host [B5]")
        problems = []
        try:
            C.until(lambda: any("B5 waiting question" in t for t in self.lin.calls_since(before)["texts"]), 300,
                    label="the host asked (work accepted)")
            ev["host_tasks_before"] = self._host_tasks("[B5-LETTER]")
            paused = self.lin.api_status("POST", f"/api/places/{self.place_lin}", {"state": "paused"})
            ev["pause"] = paused.get("status")
            note = self.lin.run_task("Send a note while paused [B5-NOTE]", timeout=300)
            ev["note_while_paused"] = str((note.get("stored") or {}).get("result") or "")[:300]
            ev["arrived_while_paused"] = self._room_has(self.win, self.place_win, "must not pass [B5-PAUSED]")
            ev["stop"] = self.lin.api_status("POST", f"/api/tasks/{task_id}/cancel", {"cascade": True}).get("status")
            try:
                C.until(lambda: (lambda rows: rows if rows and all(r["status"] in ("cancelled", "canceled")
                                                                     for r in rows) else None)(
                    self._host_tasks("[B5-LETTER]")), 180, label="the host's work reads back cancelled")
            except AssertionError as exc:
                problems.append(str(exc)[:300])
            ev["card_before_drop"] = self._s8_view()
            ev["killed"], ev["killed_gone_at"], _ = self.kill_masters()
            ev["reconnect"] = self.lin.api_status("POST", f"/api/peer-links/{self.link_id}/reconnect", {}).get("status")
            try:
                ev["up_after"] = C.until(lambda: (lambda v: v if C.s8_fresh_up(v) else None)(self._s8_view()), 240,
                                         label="the channel up after Reconnect while Paused")
            except AssertionError as exc:
                problems.append(str(exc)[:300])
            ev["place_after"] = self.peer_place(self.lin).get("state")
            ev["host_tasks_after"] = self._host_tasks("[B5-LETTER]")
            ev["accepted"] = self._accepted(self.win, ev["host_tasks_after"])
        finally:
            ev["restore"] = self._restore_active(self.lin, self.place_lin, task_id)
        if ev.get("pause") != 200:
            problems.append(f"Pause answered {ev.get('pause')}")
        if "B5-NOTE: refused place_paused" not in ev.get("note_while_paused", ""):
            problems.append(f"the note while paused was not refused place_paused: {ev.get('note_while_paused')!r}")
        if ev.get("arrived_while_paused") is not False:
            problems.append("a letter sent while paused arrived on the host")
        if ev.get("stop") != 200:
            problems.append(f"Stop answered {ev.get('stop')}")
        if not ev.get("killed") or not ev.get("killed_gone_at"):
            problems.append(f"the opener's master was not ended before Reconnect ({ev.get('killed')})")
        if ev.get("reconnect") != 200:
            problems.append(f"Reconnect answered {ev.get('reconnect')}")
        if ev.get("place_after") != "paused":
            problems.append(f"Reconnect changed the paused place to {ev.get('place_after')}")
        before_rows, after_rows = ev.get("host_tasks_before"), ev.get("host_tasks_after")
        if (not isinstance(before_rows, list) or len(before_rows) != 1 or not isinstance(after_rows, list)
                or [r["id"] for r in after_rows] != [r["id"] for r in before_rows]):
            problems.append(f"the host's work was accepted again or replaced: {before_rows} -> {after_rows}")
        accepted = ev.get("accepted") if isinstance(ev.get("accepted"), dict) else {}
        if len(accepted.get("task_rows") or []) != 1:
            problems.append(f"the host recorded {len(accepted.get('task_rows') or [])} acceptances, not one ({accepted})")
        problems_or_raise(ev, problems)

    # -- b6/b7 a break without duplicates ----------------------------------------------------------------------------
    def _drop(self, ev: dict, tag: str, breaker) -> None:
        marker = f"{tag}-RESULT"
        exchange = self._exchange_routes(f"{tag}X")
        self.lin.route((f"[{tag}]", "assign", dict(place_id=self.place_lin, letter=f"Synthetic once-only work [{tag}-LETTER]",
                                                   answer=f"{tag}-ANSWER", expect=marker, final=f"{tag}-FINAL")),
                       *exchange[self.lin.name], repeat=200)
        self.win.route((f"[{tag}-LETTER]", "ask_then_result", dict(question=f"{tag} question", answer=f"{tag}-ANSWER",
                                                                   marker=marker, size=2000)),
                       *exchange[self.win.name], repeat=200)
        self.expect_active(f"before {tag}")
        self.wait_up(tag)
        ev["sender_task"] = task_id = self.lin.submit(f"Once-only work [{tag}]")

        def accepted() -> bool:
            if self._host_tasks(f"[{tag}-LETTER]"):
                return True
            if self._task_status(self.lin, task_id) in C.ENDED:
                out = self.lin.wait(task_id, 60)
                raise AssertionError(f"the sender ended before the host accepted: "
                                     f"{str((out.get('stored') or {}).get('result') or '')[:300]}")
            return False

        C.until(accepted, 300, label=f"the host accepted the {tag} letter")
        ev["card_before_drop"] = before = self._s8_view()
        ev["killed_at"] = time.time()
        breaker(ev)
        try:
            ev["new_session"] = C.until(lambda: (lambda v: v if C.channel_renewed(v, before) else None)(self._s8_view()),
                                        300, label="a new verified session after the break")
            ev["new_session_at"] = time.time()
            ev["masters_after"] = [C.process_identity(p) for p in self.owned()]
        except AssertionError as exc:
            ev["new_session"] = {"unreadable": str(exc)[:600]}
        out = self.lin.wait(task_id, 900 * C.SLOW)
        result = str((out.get("stored") or {}).get("result") or "")
        import scripts

        expected = scripts.large_text(marker, 2000)
        ev.update(sender_status=str((out.get("row") or {}).get("status") or ""), sender_final=result[:700],
                  expected_chars=len(expected), expected_sha256=hashlib.sha256(expected.encode("utf-8")).hexdigest(),
                  **C.final_facts(result))
        ev["receiver_tasks"] = self._host_tasks(f"[{tag}-LETTER]")
        ev["accepted"] = self._accepted(self.win, ev["receiver_tasks"])
        if C._num(ev.get("new_session_at")):
            ev["exchange"] = self._exchange(f"{tag}X")
        problems_or_raise(ev, judge_drop(ev, tag.lower(), tag))

    def b6_drop_guest_ssh(self, ev: dict) -> None:
        """Kill the opener's (guest's) SSH master right after the host accepted the letter."""
        def breaker(rec: dict) -> None:
            rec["killed_side"] = "opener"
            rec["killed"], rec["killed_gone_at"], rec["killed_gone_rows"] = self.kill_masters()
            if not rec["killed_gone_at"]:
                rec["killed_gone"] = rec["killed_gone_rows"]

        self._drop(ev, "B6", breaker)

    def b7_drop_host_session(self, ev: dict) -> None:
        """Kill the runner's sshd session process that serves the link (the one owning the -R listener on the host's
        return port) right after the host accepted the letter; never the sshd service process itself."""
        def breaker(rec: dict) -> None:
            rec["killed_side"] = "host"
            port = ((self.row(self.win).get("row") or {}).get("channel_return_port"))
            rec["return_port"] = port
            owner = listen_owner(int(port or 0))
            rec["listen_rows"] = owner
            pids = sorted({pid for ip, pid in owner.get("rows") or [] if ip == "127.0.0.1" and pid})
            service = C.ps_json("Get-CimInstance Win32_Service -Filter \"Name='sshd'\" | Select-Object ProcessId")
            rec["sshd_service_pid"] = service_pid = (service[0] or {}).get("ProcessId") if service else None
            if len(pids) != 1 or pids[0] == service_pid:
                raise C.NotProven(f"the -R listener on 127.0.0.1:{port} is not owned by one sshd session process "
                                  f"(rows {owner}, service pid {service_pid})")
            procs = C.ps_json(f"Get-CimInstance Win32_Process -Filter \"ProcessId={pids[0]}\" | Select-Object "
                              "ProcessId,ParentProcessId,Name,ExecutablePath,CommandLine,CreationDate")
            rec["session_process"] = procs
            if not procs or not str(procs[0].get("Name") or "").lower().startswith("sshd"):
                raise C.NotProven(f"the return port's owner {pids[0]} is not an sshd process ({procs})")
            done = subprocess.run(["taskkill", "/F", "/PID", str(pids[0])], capture_output=True, text=True)
            rec["killed"] = [{**C.process_identity(procs[0]), "kill_rc": done.returncode,
                              "out": ((done.stdout or "") + (done.stderr or "")).strip()[:200]}]

            def gone() -> bool:
                rows = C.ps_json(f"Get-CimInstance Win32_Process -Filter \"ProcessId={pids[0]}\" | Select-Object "
                                 "ProcessId,CreationDate")
                return not C.still_running(rec["killed"], rows)

            try:
                C.until(gone, 60, label="the killed sshd session gone")
                rec["killed_gone_at"] = time.time()
            except AssertionError as exc:
                rec["killed_gone"] = str(exc)[:300]

        self._drop(ev, "B7", breaker)

    # -- b8 another local Windows account ---------------------------------------------------------------------------
    def b8_second_account(self, ev: dict) -> None:
        import negatives as N

        self.wait_up("B8")
        door = self.door()
        ret = (self.row(self.win).get("row") or {}).get("channel_return_port")
        ev.update(door_port=door["port"], return_port=ret)
        assert isinstance(door["port"], int) and isinstance(ret, int), f"ports not read: door {door}, return {ret}"
        data = pathlib.Path(self.win.info()["data_dir"])
        # the host's peer secrets (peer_link_store._PEER_FILES): the registry, this link's token, the door's key
        wanted = {"peer_links.json": data / "state" / "peer_links.json",
                  "token.json": data / "state" / "peer_links" / self.link_id / "token.json",
                  "door.pem": next(iter(sorted(data.rglob("door.pem"))), None),
                  "server_port.bindings.json": next(iter(sorted(data.rglob("server_port.bindings.json"))), None)}
        ev["secret_files"] = {k: (str(v) if v is not None and v.exists() else None) for k, v in wanted.items()}
        missing = [k for k in ("peer_links.json", "token.json", "door.pem") if not ev["secret_files"][k]]
        assert not missing, f"the host's secret files {missing} were not found under {data}; the read test is incomplete"
        secrets_files = [v for v in ev["secret_files"].values() if v]
        with HostAccount() as acct:
            acct.add_pem(impostor_pem(self.repo))
            ev["read"] = acct.run("read", *secrets_files)
            ev["bind_door"] = acct.run("bind", str(door["port"]))
            ev["door_requests"] = acct.run("door", str(door["port"]))
            ev["return_requests"] = acct.run("door", str(ret))
            ev["door_tls"] = acct.run_tls("tlsclient", str(door["port"]), "/api/state", "/api/letters/x")
            ev["return_tls"] = acct.run_tls("tlsclient", str(ret), "/api/state", "/api/letters/x")
            binds = (ev["bind_door"] or {}).get("binds") or {}
            ev["door_wildcard_bindable"] = any(str(binds.get(k, "")).startswith("BOUND") for k in ("wild", "wild_reuse"))
            if ev["door_wildcard_bindable"]:
                ev["door_wildcard"] = N._squat_during(self, acct, door["port"], self.lin, self.place_lin, "B8D")
            ev["return_squat"] = acct.squat_tls(self, int(ret), self.win, self.place_win, "B8R")
        problems_or_raise(ev, judge_second_account(ev))

    # -- b19 host restart with assignments in flight (requirement 3) -------------------------------------------------
    def _host_facts(self) -> dict:
        try:
            info = self.win.info()
        except Exception as exc:  # noqa: BLE001 - a fact of the timeline
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:160], "door_listening": None}
        pid = info.get("server_pid") or info.get("booting_pid")
        main = port_of(info.get("base_url")) or info.get("booting_port") or 0
        ports = win_listen_ports(pid) if pid else None
        door = sorted(set(ports) - {main}) if ports is not None and main else None
        listening = bool(door) if door is not None else None  # booting: the tree's 127.0.0.1 listeners besides main
        api = None
        if info.get("up"):  # running: the owner API's own door status decides (peer_letters_api._door)
            try:
                got = self.door()
                api = got.get("port") if got.get("status") == 200 and isinstance(got.get("port"), int) else False
                listening = bool(api)
            except Exception as exc:  # noqa: BLE001 - the table's reading stays
                api = f"unread: {type(exc).__name__}"
        return {"pid": info.get("pid"), "server_pid": pid, "up": info.get("up"), "booting": info.get("booting"),
                "boot": (info.get("last_boot") or {}).get("state"), "main_port": main, "door_ports": door,
                "door_api_port": api, "door_listening": listening, "stdio_size": info.get("stdio_size")}

    def _host_watch(self, r: dict, before: dict) -> None:
        """Suite A's ``_s8_watch`` for the restarted HOST: every 2 s the opener's card and the host's door (a LISTEN
        row of the host's server process on 127.0.0.1 besides its main port; unknown while unread). ``door_seen_at``
        when a read first showed it, ``door_listen_at`` the start of the last read that showed it closed (else the
        stop). Ends when the host server is ready (``linux_up_at``, Suite A's key for the restarted server's
        readiness) or ``WATCH_CAP`` after the stop."""
        t0 = r["t_stop"]
        r.update(door_listen_at=None, door_seen_at=None, broke_at=None, renewed_at=None, bound_s=C.s8_bound())
        closed_at, timeline, last = None, [], None
        while True:
            view = self._s8_view()
            asked = time.time()
            host = self._host_facts()
            now = time.time()
            if r["door_seen_at"] is None:
                if host.get("door_listening") is True:
                    r["door_seen_at"], r["door_listen_at"] = now, closed_at if closed_at is not None else t0
                elif host.get("door_listening") is False:
                    closed_at = asked
            if r["broke_at"] is None and C.s8_broken(view, before):
                r["broke_at"] = now
            if r["renewed_at"] is None and C.channel_renewed(view, before):
                r["renewed_at"] = now
            row = {"win": {k: view.get(k) for k in ("state", "reason", "subreason", "since", "last_check", "session",
                                                     "remote_code_check", "unreadable", "no_channel") if view.get(k)},
                   "host": {k: v for k, v in host.items() if k != "stdio_size"}}
            if row != last:
                timeline.append({"t": round(now - t0, 1), **row})
                last = row
            if r["door_seen_at"] is not None and host.get("up") is True:
                r["linux_up_at"] = now
                break
            if now > t0 + WATCH_CAP:
                r["linux_up_error"] = f"the host server was not ready with its door listening {WATCH_CAP:.0f} s after the stop"
                break
            time.sleep(2.0)
        r["timeline"] = timeline[-300:]

    def _host_restart(self, label: str, exchange_tag: str, register: bool, quit_: bool = False) -> dict:
        """Stop the HOST's server (side ``/stop``: the process tree ends at once, as a crash; or with ``quit_`` the
        product's own Quit) and start it again on the same data dir without waiting, watch both sides, then prove the
        return by use (Suite A's ``_s8_recover``: the exchange both ways, the opener's card up and verified after)."""
        r: dict = {"label": label, "kind": "server", "restarted_side": "windows"}
        before = self._s8_view()
        r["card_before"] = before
        r["ssh_before"] = self._s8_pids()
        r["win_stdio_mark"] = self._s8_stdio_size(self.lin)  # Suite A reads the OPENER's log under this key
        r["host_stdio_mark"] = self._s8_stdio_size(self.win)
        door = self.door()
        r.update(door_port_before=door["port"], cert_before=door["cert"], cli_mark=cli_mark(self.cli_log))
        r["t_stop"] = time.time()
        try:
            if quit_:
                r["quit"] = self._quit_host()
                r["stop"] = {"stopped": r["quit"].get("graceful") is True, "leftovers": r["quit"].get("tree_left")}
            else:
                r["stop"] = self.win.stop()
            r["start_async"] = self.win.start_async()
        except Exception as exc:  # noqa: BLE001 - recorded; the judge reads the missing facts
            r["restart_error"] = f"{type(exc).__name__}: {exc}"[:600]
            return r
        self._host_watch(r, before)
        self._host_recover(r, exchange_tag, register)
        door = self.door() if self.win.info().get("up") else {}
        r.update(door_port_after=door.get("port"), cert_after=door.get("cert"),
                 cli_after=cli_window(self.cli_log, r["cli_mark"]), linux_row_after=self.row(self.lin))
        r["follow"] = self._follow(r.get("win_stdio_mark"))
        r["host_log"] = self._s8_log(self.win, r.get("host_stdio_mark"))
        r["opener_log"] = self._s8_log(self.lin, r.get("win_stdio_mark"))
        return r

    def _follow(self, mark) -> dict:
        """``follow_moves`` over the opener's whole output since ``mark`` (read in the side's chunks)."""
        start, cap, pos, parts = int(mark or 0), 400_000, int(mark or 0), []
        try:
            for _ in range(40):  # side.py stdio_read: ``cap`` bytes from ``since`` while ``truncated``
                got = self.lin.stdio(pos, cap=cap)
                if got.get("error") or not isinstance(got.get("size"), int):
                    raise RuntimeError(f"stdio answered {str(got)[:200]}")
                parts.append(str(got.get("text") or ""))
                if not got.get("truncated"):
                    break
                pos = int(got.get("since") or pos) + cap
        except Exception as exc:  # noqa: BLE001 - judged as unread
            return {"from": start, "unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        lines = "".join(parts).splitlines()
        return {"from": start, "lines": len(lines), "moves": follow_moves(lines, self.link16)}

    def _quit_host(self) -> dict:
        """The product's own Quit of the host's server (launcher stop pipe) and a strict read of its whole process tree
        afterwards: ``tree_left`` is ``[]`` only when every process of the tree read before the Quit is gone (same PID
        and start), ``None`` when either read failed (the exit is then unconfirmed, never assumed)."""
        try:
            tree = process_tree(self.win.info().get("server_pid"))
        except Exception:  # noqa: BLE001 - unconfirmed
            tree = None
        q = dict(self.win.quit_graceful(120))
        left = None
        if tree:
            deadline = time.monotonic() + 30.0
            while True:
                left = tree_alive(tree)
                if left == [] or left is None or time.monotonic() > deadline:
                    break
                time.sleep(1.0)
        q.update(tree_before=tree, tree_left=None if left is None else [f"{p['pid']}@{p['created']}" for p in left]
                 + [str(x) for x in q.get("leftovers") or []])
        return q

    def _host_recover(self, r: dict, tag: str, register: bool) -> None:
        """Suite A's ``_s8_recover_by_use`` (the exchange both ways with its own budget, the card after) for the
        restarted host; then ``channel_back`` from the opener's card and its own log (the guest's clock moved to
        this machine's by the side's read offset)."""
        log = self.win.owner_log
        if not (C._num(r.get("door_seen_at")) and C._num(r.get("linux_up_at"))):
            r["owner_actions"] = None if log is None else [a for a in log if a["t"] > r["t_stop"]]
            return
        try:
            if register:
                self._register_exchange(tag)
        except Exception as exc:  # noqa: BLE001 - the missing exchange fails the restart
            r["exchange"] = f"not started: {type(exc).__name__}: {exc}"[:600]
            r["owner_actions"] = None if log is None else [a for a in log if a["t"] > r["t_stop"]]
            return
        started = time.time()
        r["owner_actions"] = None if log is None else [a for a in log if r["t_stop"] < a["t"] < started]
        r["exchange"] = self._exchange(tag, budget=C.s8_exchange_budget())
        try:
            r["card_after"] = C.until(lambda: (lambda v: v if C.s8_fresh_up(v) else None)(self._s8_view()), 30,
                                      label="the opener's card up and verified after the exchange")
        except AssertionError as exc:
            r["card_after"] = self._s8_view()
            r["card_after_wait"] = str(exc)[:300]
        r["channel_back"] = self._channel_back(r)

    def _channel_back(self, r: dict) -> dict:
        try:
            asked = time.time()
            now = self.lin.info().get("now")
            answered = time.time()
            offset = now - (asked + answered) / 2 if C._num(now) else 0.0
            got = self.lin.stdio(int(r.get("win_stdio_mark") or 0), cap=400_000)
            lines, error = str(got.get("text") or "").splitlines(), None
        except Exception as exc:  # noqa: BLE001 - the card's renewal may still show the return
            lines, error, offset, asked, answered = [], f"{type(exc).__name__}: {exc}"[:200], 0.0, 0.0, 0.0

        def shift(t):
            return t + offset if C._num(t) else t

        out = C.channel_back(lines, shift(r.get("door_listen_at")), shift(r.get("renewed_at")), r.get("timeline"),
                             shift(r.get("t_stop")), shift(r.get("broke_at")), self.link16 or None)
        for key in ("log_up_at", "renewed_at", "card_up_at", "at"):
            if C._num(out.get(key)):
                out[key] -= offset
        out.update(clock_offset_s=round(offset, 3), offset_read_s=round(answered - asked, 3))
        if error:
            out["log_unreadable"] = error
        return out

    def _host_work(self, label: str, direction: str, items: list) -> dict:
        """Suite A's ``_s8_work`` with the HOST restarted: the receiver's first model round held by the stub's gate
        (the letter accepted, its work started), the host's server stopped and started, the exchange, the round
        released, only ``saved_work_hold`` resumed (on the host, the side that restarted), then the sender's whole
        result, one receiver task, one acceptance, one delivery and one run (``coordinator.judge_item``)."""
        tag = f"B19{label}"
        l2w = direction == "linux_to_windows"
        sender, receiver = (self.lin, self.win) if l2w else (self.win, self.lin)
        letter_tag, assign_tag, marker, final = f"[{tag}-LETTER]", f"[{tag}-ASSIGN]", f"{tag}-RESULT", f"{tag}-FINAL"
        text = f"{marker}\nSynthetic result of the {tag} work."
        work: dict = {"letter_tag": letter_tag, "assign_tag": assign_tag, "marker": marker, "final_tag": final,
                      "expected_chars": len(text), "expected_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        item = {"label": label, "direction": direction, "work": work, "restarts": []}
        items.append(item)
        item["quiesce"] = self._quiesce(f"{label} start")
        exchange = self._exchange_routes(f"{tag}X")
        sender.route((assign_tag, "assign", dict(place_id=self.place_lin if l2w else self.place_win,
                                                 letter=f"Synthetic work across a host restart {letter_tag}",
                                                 answer="", expect=marker, final=final)),
                     *exchange[sender.name], repeat=400)
        receiver.route((letter_tag, "plain_final", dict(final=text)), *exchange[receiver.name], repeat=400)
        since = int(sender.info().get("calls") or 0)
        work["gate_armed"] = receiver.gate(tag=letter_tag, timeout=C.S8_HOLD_TIMEOUT)
        work["sender_task"] = task_id = sender.submit(f"Ask the other Ouroboros for the {tag} work. {assign_tag}")

        def held():
            gate = receiver.info().get("gate") or {}
            if (gate.get("hold") or {}).get("arrived"):
                return {"held": gate}
            status = self._task_status(sender, task_id)
            return {"ended": status} if status in C.ENDED else None

        got = C.until(held, 300, label=f"{label}: the receiver's first round held")
        if "ended" in got:
            out = sender.wait(task_id, 30)
            work["sender_status"] = got["ended"]
            work["sender_final"] = str((out.get("stored") or {}).get("result") or "")[:600]
            raise AssertionError(f"{label}: the sender ended ({got['ended']}) before the receiver's first round")
        time.sleep(10 * C.SLOW)
        work["gate_at_stop"] = receiver.info().get("gate")
        work["sender_status_at_stop"] = self._task_status(sender, task_id)
        work["receiver_tasks_before"] = self._s8_tasks(receiver, letter_tag)
        restart = self._host_restart(f"{label} ({direction} in flight)", f"{tag}X", register=False)
        item["restarts"].append(restart)
        ex = restart.get("exchange")
        start = ex.get("started_at") if isinstance(ex, dict) else None
        work["exchange_problems"] = C.judge_exchange(label, ex, restart.get("door_seen_at"),
                                                     start + C.s8_exchange_budget() if C._num(start) else "no start")
        work["gate_after"] = receiver.gate_release(remove=False)
        if work["exchange_problems"]:
            work["sender_status_after_failed_restart"] = self._task_status(sender, task_id)
            return item
        work["saved"], work["resumed"] = self._s8_resume_saved(self.win, (letter_tag, assign_tag))
        out = sender.wait(task_id, C.S8_WORK_TIMEOUT * C.SLOW)
        result = str((out.get("stored") or {}).get("result") or "")
        work["sender_status"] = str((out.get("row") or {}).get("status") or "")
        work["sender_final"] = result[:700]
        work.update(C.final_facts(result))
        work["receiver_tasks_after"] = self._s8_tasks(receiver, letter_tag)
        work["accepted"] = self._accepted(receiver, work["receiver_tasks_after"])
        work.update(self._s8_conversation(sender, since, marker, assign_tag, letter_tag))
        return item

    def b19_host_restart_work_in_flight(self, ev: dict) -> None:
        """Requirement (3): the host's server stops (its process tree ends at once) and starts again with an
        assignment in flight, once opener -> host (the host's receiving round held) and once host -> opener (the
        host's sender waiting on the opener's held round); ``judge_host_flight``."""
        bound = C.s8_bound()
        self.wait_up("B19")
        ev.update(bound_s=bound, exchange_budget_s=C.s8_exchange_budget(), items=[], permissions=[],
                  side_names=[self.win.name, self.lin.name])
        ev["permissions"].append({"when": "before", **self._s8_permissions()})
        self.win.owner_log = self.lin.owner_log = []
        try:
            for ctl in (self.win, self.lin):
                ev[f"{ctl.name}_gate"] = ctl.gate(patience=C.S8_PATIENCE)
            for label, direction in (("R1", "linux_to_windows"), ("R2", "windows_to_linux")):
                try:
                    self._host_work(label, direction, ev["items"])
                except Exception as exc:  # noqa: BLE001 - the item records it; the next still runs
                    if not ev["items"] or ev["items"][-1].get("label") != label:
                        ev["items"].append({"label": label, "direction": direction, "work": {}, "restarts": []})
                    ev["items"][-1]["step_error"] = f"{type(exc).__name__}: {exc}"[:600]
                ev["permissions"].append({"when": f"after {label}", **self._s8_permissions()})
        finally:
            ev["owner_actions_all"] = list(self.win.owner_log or [])
            self.win.owner_log = self.lin.owner_log = None
            ev["restore"] = self._s8_restore_host()
        problems_or_raise(ev, judge_host_flight(ev, bound))

    def _s8_restore_host(self) -> dict:
        out: dict = {}
        for ctl in (self.win, self.lin):
            try:
                out[f"{ctl.name}_gate"] = ctl.gate_release(remove=True)
            except Exception as exc:  # noqa: BLE001 - evidence only
                out[f"{ctl.name}_gate"] = f"{type(exc).__name__}: {exc}"[:200]
        try:
            if not self.win.info().get("up"):
                if not self.win.info().get("booting"):
                    out["host_start"] = self.win.start_async()
                C.until(lambda: self.win.info().get("up"), 300, step=2.0, label="the host server up again")
            C.until(self.channel_up, 240, label="the channel up after the restarts")
        except AssertionError as exc:
            out["channel_wait"] = str(exc)[:300]
            try:
                out["owner_reconnect"] = self.lin.api_status("POST", f"/api/peer-links/{self.link_id}/reconnect",
                                                             {}).get("status")
                C.until(self.channel_up, 240, label="the channel up after the owner's Reconnect")
            except Exception as exc2:  # noqa: BLE001 - evidence only
                out["channel"] = f"not up: {type(exc2).__name__}: {exc2}"[:300]
        out["channel_view"] = self._s8_view()
        return out

    # -- b20 the door moved after an assignment (requirement 3, separately) ----------------------------------------
    def b20_host_door_moved_after_work(self, ev: dict) -> None:
        """An opener -> host assignment completes; then the host's own Quit and a new start move its door to another
        port; the opener must follow (`link door` through the installed CLI) with no owner action, a fresh exchange
        must cross, and the earlier assignment must not be accepted or delivered again (``judge_moved``)."""
        bound = C.s8_bound()
        ev["bound_s"] = bound
        self.wait_up("B20")
        tag = "B20"
        letter_tag, assign_tag, marker, final = f"[{tag}-LETTER]", f"[{tag}-ASSIGN]", f"{tag}-RESULT", f"{tag}-FINAL"
        text = f"{marker}\nSynthetic result of the {tag} work."
        work = {"marker": marker, "final_tag": final, "expected_chars": len(text),
                "expected_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        ev["work"] = work
        exchange = self._exchange_routes(f"{tag}X")
        self.lin.route((assign_tag, "assign", dict(place_id=self.place_lin, letter=f"Synthetic work {letter_tag}",
                                                   answer="", expect=marker, final=final)),
                       *exchange[self.lin.name], repeat=400)
        self.win.route((letter_tag, "plain_final", dict(final=text)), *exchange[self.win.name], repeat=400)
        since = int(self.lin.info().get("calls") or 0)
        out = self.lin.run_task(f"Ask the other Ouroboros for the {tag} work. {assign_tag}", timeout=600)
        result = str((out.get("stored") or {}).get("result") or "")
        work.update(sender_status=str((out.get("row") or {}).get("status") or ""), sender_final=result[:700],
                    **C.final_facts(result))
        work["receiver_tasks"] = self._host_tasks(letter_tag)
        work["accepted"] = self._accepted(self.win, work["receiver_tasks"])
        self.win.owner_log = self.lin.owner_log = []
        try:
            r = self._host_restart("B20 door move after work", f"{tag}X", register=False, quit_=True)
        finally:
            self.win.owner_log = self.lin.owner_log = None
        ev["restart"], ev["quit"] = r, r.get("quit")
        tasks = self._host_tasks(letter_tag)
        accepted = self._accepted(self.win, tasks)
        convo = self._s8_conversation(self.lin, since, marker, assign_tag, letter_tag)
        ev["after"] = {"tasks": tasks, "task_rows": len(accepted.get("task_rows") or []) if isinstance(accepted, dict) else None,
                       "letter_rows": len(accepted.get("letter_rows") or []) if isinstance(accepted, dict) else None,
                       "accepted": accepted, "delivered": convo.get("delivered"), "conversation": convo}
        problems_or_raise(ev, judge_moved(ev, bound))

    # -- b9 impostor on the advertised door port, then the host's restart -------------------------------------------
    def b9_impostor_then_host_restart(self, ev: dict) -> None:
        """The host's server stops (its process tree ends at once); a TLS listener of the harness with another
        certificate takes the advertised door address while the opener keeps trying; then the impostor goes and the
        host starts again (a new door port, the same certificate). The pin mismatch is a retryable
        ``remote_door_unreachable``/``peer_cert_mismatch`` at the probe (peer_ssh_exec.py), so the channel must come
        back by itself through ``link door``; the owner's Reconnect is pressed only when it did not, and that fails
        b9 (``judge_impostor``)."""
        self.wait_up("B9")
        door = self.door()
        ev.update(door_port=door["port"], pin=door["cert"], cli_from=cli_mark(self.cli_log),
                  opener_mark=self._s8_stdio_size(self.lin), bound_s=C.s8_bound())
        assert isinstance(door["port"], int) and door["cert"], f"the host's door was not read: {door}"
        ev["stop"] = self.win.stop()
        ev["listen_after_stop"] = listen_owner(door["port"])
        pem = impostor_pem(self.repo)
        self.lin.route(("[B9-NOTE]", "send_note", dict(place_id=self.place_lin, text="Synthetic note to an impostor "
                                                       "[B9-PAUSED]", final="B9-NOTE")), repeat=50)
        timeline = []
        with Impostor(int(door["port"]), pem, self.out) as imp:
            if imp.stats["bound"]:
                note = self.lin.run_task("Send a note while the host is down [B9-NOTE]", timeout=300)
                ev["note"] = str((note.get("stored") or {}).get("result") or "")[:400]
                deadline = time.monotonic() + 240 * C.SLOW  # the rise's backoff reaches 60 s; several tries fit
                while time.monotonic() < deadline:
                    view = self._s8_view()
                    timeline.append({"t": round(time.time(), 1), **{k: view.get(k) for k in (
                        "state", "reason", "subreason", "last_check", "detail") if view.get(k)}})
                    if CERT_MISMATCH in json.dumps(view) and imp.stats["connections"]:
                        ev["named_at"] = time.time()
                        break
                    time.sleep(3.0)
                ev["card_last"] = self._s8_view()
        ev["impostor"] = dict(imp.stats)
        ev["card_timeline"] = timeline[-80:]
        ev["mismatch_named"] = bool(ev.get("named_at")) or CERT_MISMATCH in str(ev.get("note") or "")
        log = self.win.owner_log = self.lin.owner_log = []
        try:
            ev["start"] = self.win.start()
            ev["started_at"] = time.time()
            after = self.door()
            ev.update(door_after=after, door_port_after=after["port"], cert_after=after["cert"])
            try:  # no owner action: the opener's own retry asks the host's CLI where the door listens now
                ev["card_after"] = C.until(lambda: (lambda v: v if C.s8_fresh_up(v) else None)(self._s8_view()),
                                           ev["bound_s"] + 120, step=2.0, label="the channel back by itself")
                ev["up_at"], ev["returned_by_itself"] = time.time(), True
            except AssertionError as exc:
                ev["returned_by_itself"], ev["card_after_wait"] = False, str(exc)[:300]
        finally:
            ev["owner_actions"] = list(log)
            self.win.owner_log = self.lin.owner_log = None
        if not ev["returned_by_itself"]:  # for the later scenarios only; recorded and judged as a failure
            ev["owner_reconnect"] = self.lin.api_status("POST", f"/api/peer-links/{self.link_id}/reconnect", {})
            try:
                ev["card_after"] = self.wait_up("the rest of this part (after the owner's Reconnect)", 300)
            except AssertionError as exc:
                ev["card_after"] = {"unreadable": str(exc)[:300]}
        ev["cli_after"] = cli_window(self.cli_log, ev["cli_from"])
        ev["linux_row_after"] = self.row(self.lin)
        ev["follow"] = self._follow(ev["opener_mark"])
        if ev.get("returned_by_itself"):
            self._register_exchange("B9X")
            ev["exchange"] = self._exchange("B9X")
        problems_or_raise(ev, judge_impostor(ev))

    # -- b10/b11 sshd settings the product must refuse --------------------------------------------------------------
    def _sshd_setting(self, ev: dict, line: str, keyword: str, value: str, code: str) -> None:
        self.wait_up(keyword)
        original = SSHD_CONFIG.read_bytes()
        (self.out / f"sshd_config.{keyword}.orig").write_bytes(original)
        ev["host_row_before"] = {k: (self.row(self.win).get("row") or {}).get(k) for k in (
            "channel_session", "channel_return_port", "channel_return_verified_at")}
        ev["card_before"] = before = self._s8_view()
        try:
            SSHD_CONFIG.write_bytes(f"{line}\r\n".encode("ascii") + original)
            ev["restart_sshd"] = C.ps_json("Restart-Service sshd; Get-Service sshd | Select-Object Status")
            test = subprocess.run([str(SSHD_EXE), "-T"], capture_output=True, text=True, timeout=60)
            ev["sshd_T"] = {"rc": test.returncode, "match": [s for s in test.stdout.splitlines()
                                                            if s.lower().startswith(keyword.lower() + " ")],
                            "stderr": test.stderr[-300:]}
            ev["setting_in_force"] = f"{keyword.lower()} {value}" in [s.lower() for s in ev["sshd_T"]["match"]]
            ev["host_mark"] = self._s8_stdio_size(self.win)
            ev["killed"], ev["killed_gone_at"], _ = self.kill_masters()
            deadline = time.monotonic() + 180 * C.SLOW
            timeline = []
            while time.monotonic() < deadline:
                view = self._s8_view()
                try:  # the host's own card for the link (Circles on the Windows computer)
                    host_view = self.peer_place(self.win).get("link") or {}
                except Exception as exc:  # noqa: BLE001 - a fact of the timeline
                    host_view = {"unreadable": f"{type(exc).__name__}: {exc}"[:160]}
                timeline.append({"opener": {k: view.get(k) for k in ("state", "reason", "subreason", "last_check",
                                                                      "session") if view.get(k)},
                                 "host": {k: host_view.get(k) for k in ("state", "channel", "unreadable")
                                          if host_view.get(k)}})
                if C.channel_renewed(view, before):
                    ev["renewed_under_setting"] = view
                    break
                where = [side for side, card in (("opener", view), ("host", host_view)) if code in json.dumps(card)]
                if where:
                    ev["named_at"], ev["named_on"] = time.time(), where
                    break
                time.sleep(3.0)
            ev["card_timeline"], ev["card_last"] = timeline[-60:], self._s8_view()
            log = self._s8_log(self.win, ev["host_mark"])
            ev["host_log_naming"] = [line for line in (log.get("matched") or []) + (log.get("tail") or [])
                                     if code in line][-10:]
            time.sleep(20 * C.SLOW)  # a promotion that would follow the refusal has time to show
            ev["host_row_after"] = {k: (self.row(self.win).get("row") or {}).get(k) for k in (
                "channel_session", "channel_return_port", "channel_return_verified_at")}
        finally:
            SSHD_CONFIG.write_bytes(original)
            ev["restore"] = C.ps_json("Restart-Service sshd; Get-Service sshd | Select-Object Status")
            ev["restored"] = SSHD_CONFIG.read_bytes() == original
            try:  # the owner's Reconnect once, so the later scenarios start connected (never part of this verdict)
                if not C.s8_fresh_up(self._s8_view()):
                    ev["owner_reconnect"] = self.lin.api_status("POST", f"/api/peer-links/{self.link_id}/reconnect",
                                                                {}).get("status")
                    C.until(lambda: C.s8_fresh_up(self._s8_view()), 300, label="the channel up after the restore")
            except AssertionError as exc:
                ev["channel_after_restore"] = str(exc)[:300]
        problems_or_raise(ev, judge_forward_refusal(ev, code))

    def b10_gateway_ports_yes(self, ev: dict) -> None:
        self._sshd_setting(ev, "GatewayPorts yes", "GatewayPorts", "yes", GATEWAY_EXPOSED)

    def b11_allow_tcp_forwarding_no(self, ev: dict) -> None:
        self._sshd_setting(ev, "AllowTcpForwarding no", "AllowTcpForwarding", "no", FORWARDING_REFUSED)

    # -- b12 the guest's whole side restarts ------------------------------------------------------------------------
    def b12_guest_restart(self, ev: dict) -> None:
        """The guest's whole side (its systemd unit: side, stub, server and the opener's ssh) restarts at once, over
        the harness's own alias to the guest (never the product's ssh); the opener comes back with no owner action
        (``judge_guest_restart``)."""
        bound = C.s8_exchange_budget()
        ev["card_before"] = self.wait_up("B12")
        ev["side_pid_before"] = self.lin.info().get("pid")
        self.win.owner_log = self.lin.owner_log = log = []
        t0 = time.time()
        try:
            try:
                done = subprocess.run([C.SYSTEM_SSH, "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", C.ALIAS,
                                       GUEST_UNIT_RESTART], capture_output=True, text=True, timeout=C.S8_UNIT_TIMEOUT)
                ev["unit"] = {"rc": done.returncode, "stdout": done.stdout[-2000:], "stderr": done.stderr[-1000:]}
            except (OSError, subprocess.TimeoutExpired) as exc:
                ev["unit"] = {"rc": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
            C.until(lambda: self._alive(self.lin) and self.lin.info().get("up")
                    and self.lin.info().get("pid") != ev["side_pid_before"],
                    C.S8_UNIT_DOOR_CAP, step=5.0, label="the restarted guest side up")
            ev["side_pid_after"] = self.lin.info().get("pid")
            ev["card_after"] = C.until(lambda: (lambda v: v if C.channel_renewed(v, ev["card_before"]) else None)(
                self._s8_view()), 600, label="a new verified session after the guest's restart")
            ev["up_at"] = time.time()
            ev["owner_actions"] = [a for a in log if t0 < a["t"]]
            self.lin.gate(patience=C.S8_PATIENCE)
            self._register_exchange("B12X")
            ev["exchange"] = self._exchange("B12X", budget=bound)
        except AssertionError as exc:
            ev["wait"] = str(exc)[:600]
            ev.setdefault("side_pid_after", self.lin.info().get("pid") if self._alive(self.lin) else None)
            ev.setdefault("owner_actions", [a for a in log if t0 < a["t"]])
        finally:
            self.win.owner_log = self.lin.owner_log = None
        problems_or_raise(ev, judge_guest_restart(ev, bound))

    @staticmethod
    def _alive(ctl: C.Ctl) -> bool:
        try:
            ctl.info()
            return True
        except Exception:  # noqa: BLE001
            return False

    # -- b13 / b15 sshd's default shell ------------------------------------------------------------------------------
    @staticmethod
    def default_shell_now() -> dict:
        """sshd's registry DefaultShell as it is now (``{"DefaultShell": value or None}``)."""
        return C.ps_json(f"@{{DefaultShell = (Get-ItemProperty -Path '{OPENSSH_REG}' -ErrorAction SilentlyContinue)."
                         "DefaultShell}")[0]

    def _default_shell(self, path: str | None) -> dict:
        if path is None:
            script = (f"Remove-ItemProperty -Path '{OPENSSH_REG}' -Name DefaultShell -ErrorAction SilentlyContinue; "
                      f"@{{DefaultShell = (Get-ItemProperty -Path '{OPENSSH_REG}' -ErrorAction SilentlyContinue)."
                      "DefaultShell}")
        else:
            script = (f"if (-not (Test-Path '{OPENSSH_REG}')) {{ New-Item -Path '{OPENSSH_REG}' -Force | Out-Null }}; "
                      f"New-ItemProperty -Path '{OPENSSH_REG}' -Name DefaultShell -Value '{path}' -PropertyType String "
                      f"-Force | Out-Null; @{{DefaultShell = (Get-ItemProperty -Path '{OPENSSH_REG}').DefaultShell}}")
        return C.ps_json(script)[0]

    def _linked_places(self) -> dict:
        out = {}
        for ctl in (self.win, self.lin):
            out[ctl.name] = sorted((row.get("link") or {}).get("link_id") or "" for row in
                                   ctl.api("GET", "/api/places")["places"] if row.get("connector") == "ouroboros")
        return out

    def b13_git_bash_refused(self, ev: dict) -> None:
        ev["places_before"] = self._linked_places()
        try:
            ev["registry"] = self._default_shell(GIT_BASH)
            ev["default_shell_set"] = (ev["registry"].get("DefaultShell") == GIT_BASH
                                       and pathlib.Path(GIT_BASH).exists())
            ev["connect"] = self.lin.api_status("POST", "/api/peer-links/connect-ssh", {
                "ssh_alias": self.ALIAS, "may_start": True, "remote_may_start": True, "label": "Windows host",
                "own_label": "Linux research", "note": "Synthetic: Git Bash as the default shell must be refused."})
        finally:
            ev["registry_restored"] = self._default_shell(None)
        ev["places_after"] = self._linked_places()
        problems_or_raise(ev, judge_shell_refused(ev))

    def b15_powershell_intro_round_trip(self, ev: dict) -> None:
        """Windows PowerShell as sshd's default shell (registry DefaultShell; kept to the end of this part): an
        introduction (`judge_intro` with remote_shell powershell) and one exchange both ways."""
        ev["registry"] = self._default_shell(POWERSHELL)
        self.link_ok, self.link_id = False, ""
        self._introduce(ev, "powershell", "PowerShell")
        if ev.get("windows_confirmed") is True and C.s8_fresh_up(ev.get("return_path")):
            self.link_ok = True
        problems = judge_intro(ev, "powershell")
        if self.link_ok:
            self._register_exchange("B15X")
            ev["exchange"] = self._exchange("B15X")
            problems += C.judge_exchange("b15", ev["exchange"], ev.get("up_at"))
        problems_or_raise(ev, problems)

    # -- b16 / b17 host Panic and revoke ----------------------------------------------------------------------------
    def _host_revoke(self, ev: dict, during_panic: bool) -> None:
        ev["host_tasks_before"] = self._host_tasks("[B17")
        ev["revoke"] = self.win.api_status("POST", f"/api/peer-links/{self.link_id}/revoke", {})
        ev["windows_row"] = self.row(self.win)
        self.lin.route(("[B17-NOTE]", "send_note", dict(place_id=self.place_lin, text="Synthetic note after the "
                                                        "host revoked [B17-LETTER]", final="B17-NOTE")), repeat=50)
        note = self.lin.run_task("Send a note to a host that revoked the link [B17-NOTE]", timeout=300)
        ev["note"] = str((note.get("stored") or {}).get("result") or "")[:400]
        ev["host_tasks_after"] = self._host_tasks("[B17")
        try:  # during the host's Panic the masters are a fact only (judge_host_revoke): a short look
            C.until(lambda: self.owned() == [], 30 if during_panic else 180, step=3.0,
                    label="the opener's master gone after the host's revoke")
        except AssertionError as exc:
            ev["masters_wait"] = str(exc)[:300]
        ev["masters_after"] = [C.process_identity(p) for p in self.owned()]
        ev["linux_row"] = self.row(self.lin)
        ev["during_panic"] = during_panic

    def b17_host_revoke(self, ev: dict) -> None:
        self.wait_up("B17")
        self._host_revoke(ev, during_panic=False)
        self.link_ok = False
        problems_or_raise(ev, judge_host_revoke(ev))

    def b16_host_panic_and_revoke(self, ev: dict) -> None:
        ev["card_before"] = self.wait_up("B16")
        got = self.win.api_status("POST", "/api/command", {"cmd": "/panic"})
        ev["panic"] = got.get("status")
        ev["panic_exit"] = self.win.wait_exit(90 * C.SLOW)
        ev["start"] = self.win.start()
        ev["host_tasks_before"] = self._host_tasks("[B16")
        self.lin.route(("[B16]", "assign", dict(place_id=self.place_lin, letter="Synthetic work during the host's "
                                                "Panic [B16-LETTER]", answer="", expect="B16-NEVER", final="B16-REFUSED",
                                                retry_transient=6)), repeat=60)
        out = self.lin.run_task("Ask the host for work during its Panic [B16]", timeout=600)
        ev["refusal"] = str((out.get("stored") or {}).get("result") or "")[:400]
        ev["host_tasks_after"] = self._host_tasks("[B16")
        ev["revoke_ev"] = rev = {}
        self._host_revoke(rev, during_panic=True)
        self.link_ok = False
        problems_or_raise(ev, judge_panic_hold(ev))

    # -- b14 the opener's Quit, Panic and Revoke -------------------------------------------------------------------
    def _observe_opener(self) -> dict:
        out: dict = {"view_a": self._s8_view()}
        try:
            out["owned"] = [C.process_identity(p) for p in self.owned()]
            out["read_at"] = time.time()
        except Exception as exc:  # noqa: BLE001 - judged
            out["owned"], out["read_error"] = None, f"{type(exc).__name__}: {exc}"[:300]
        out["view_b"] = self._s8_view()
        return out

    def _opener_after(self, observed, timeout: float) -> dict:
        """A strict guest read until no master of the link and none of ``observed`` is left (or ``timeout``)."""
        last: dict = {}

        def read() -> bool:
            rows = self.lin._call("GET", f"/procs?needle=c-{self.link16}").get("rows")
            if not isinstance(rows, list):
                raise C.ProcessReadError(f"guest read answered {rows}")
            masters = guest_masters(self.lin, self.link16)
            last.update(read_at=time.time(), owned_left=[C.process_identity(p) for p in masters],
                        observed_left=C.still_running((observed or {}).get("owned") or [], rows))
            return not last["owned_left"] and not last["observed_left"]

        try:
            C.until(read, timeout, step=2.0, label="the opener's masters gone")
        except AssertionError as exc:
            last.setdefault("wait", str(exc)[:300])
        return last

    def b14_opener_quit_panic_revoke(self, ev: dict) -> None:
        self.wait_up("B14")
        ev["before_quit"] = obs = self._observe_opener()
        ev["quit"] = self.lin.quit_graceful(120)
        ev["after_quit"] = self._opener_after(obs, 60)
        self.lin.owner_log = self.win.owner_log = log = []
        try:
            ev["start_after_quit"] = self.lin.start()
            ev["up_after_quit"] = C.until(lambda: (lambda v: v if C.channel_renewed(v, obs.get("view_b")) else None)(
                self._s8_view()), 300, label="a new verified session after the opener started again")
        except AssertionError as exc:
            ev["up_after_quit"] = {"unreadable": str(exc)[:300]}
        finally:
            ev["owner_actions_after_quit"] = list(log)
            self.lin.owner_log = self.win.owner_log = None
        ev["before_panic"] = obs = self._observe_opener()
        ev["panic"] = self.lin.api_status("POST", "/api/command", {"cmd": "/panic"}).get("status")
        ev["panic_exit"] = self.lin.wait_exit(90 * C.SLOW)
        ev["after_panic"] = self._opener_after(obs, 30)
        ev["start_after_panic"] = self.lin.start()
        time.sleep(60 * C.SLOW)  # the window in which an opener that ignored its Panic would rise again
        ev["after_panic_restart"] = self._opener_after(obs, 5)
        ev["revoke"] = self.lin.api_status("POST", f"/api/peer-links/{self.link_id}/revoke", {})
        ev["linux_row"] = self.row(self.lin)
        ev["after_revoke"] = self._opener_after(obs, 30)
        self.link_ok = False
        problems = judge_opener_stops(ev)
        if ev.get("owner_actions_after_quit"):
            problems.append(f"owner actions between the opener's start and its return: {ev['owner_actions_after_quit']}")
        problems_or_raise(ev, problems)


class HostAccount:
    """``negatives.Account`` plus the TLS helper (``TLS_HELPER``) and an impostor identity readable by that account."""

    def __init__(self) -> None:
        import negatives as N

        self.acct = N.Account()
        self.pem = None

    def __enter__(self) -> "HostAccount":
        self.acct.__enter__()
        (self.acct.shared / "tlshelper.py").write_text(TLS_HELPER, encoding="utf-8")
        return self

    def __exit__(self, *exc) -> None:
        self.acct.__exit__(*exc)

    def add_pem(self, pem: bytes) -> None:
        self.pem = self.acct.shared / "impostor.pem"
        self.pem.write_bytes(pem)

    def run(self, *args: str, timeout: float = 120) -> dict:
        return self.acct.run(*args, timeout=timeout)

    def start(self, *args: str):
        return self.acct.start(*args)

    def wait(self, started, timeout: float = 120) -> dict:
        return self.acct.wait(started, timeout)

    def _start_tls(self, *args: str):
        import negatives as N

        acct = self.acct
        out = acct.shared / f"{args[0]}-{secrets.token_hex(2)}.json"
        cmd = subprocess.list2cmdline([sys.executable, "-I", str(acct.shared / "tlshelper.py"), args[0], str(out),
                                       *args[1:]])
        si, pi = N._SI(), N._PI()
        si.cb = ctypes.sizeof(si)
        ok = acct.adv.CreateProcessWithLogonW(acct.user, ".", acct._pw, 1, None, ctypes.create_unicode_buffer(cmd),
                                              0x00000010 | 0x00000400, None, str(acct.shared), ctypes.byref(si),
                                              ctypes.byref(pi))
        if not ok:
            raise RuntimeError(f"CreateProcessWithLogonW failed: winerror {ctypes.get_last_error()}")
        return pi, out

    def run_tls(self, *args: str, timeout: float = 120) -> dict:
        return self.acct.wait(self._start_tls(*args), timeout)

    def squat_tls(self, run, port: int, sender: C.Ctl, place_id: str, tag: str, notes: int = 3) -> dict:
        """The TLS helper on ``port`` with the impostor identity while ``sender`` sends ``notes`` notes."""
        started = self._start_tls("tls", str(port), "900", str(self.pem))
        ready = pathlib.Path(str(started[1]) + ".ready")
        deadline = time.monotonic() + 30
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        out: dict = {"port": port, "squat_ready": ready.exists(), "sends": []}
        try:
            if ready.exists():
                for i in range(notes):
                    note = f"Synthetic note while another account listens on port {port} #{i} [{tag}-{i}]"
                    sender.script("send_note", place_id=place_id, text=note, final=f"{tag}-{i}")
                    res = sender.run_task(f"Send note {i} [{tag}-{i}]", timeout=300)
                    out["sends"].append(str((res.get("stored") or {}).get("result") or "")[:200])
        finally:
            pathlib.Path(str(started[1]) + ".stop").write_text("", encoding="utf-8")
        out["squatter"] = self.acct.wait(started, timeout=120)
        return out


# -- main --------------------------------------------------------------------------------------------------------------
def verdict(statuses: dict, selected: list, required: list, unknown: list) -> str:
    if not unknown and not selected:  # the dispatch's selection names only scenarios of the other part
        return "NOT-RUN"
    if unknown or not statuses or any(statuses.get(n) not in ("PASS", "NOT-PROVEN") for n in selected):
        return "FAIL"
    if any(statuses.get(n) == "NOT-PROVEN" for n in selected):
        return "NOT-PROVEN"
    return "PASS" if selected == required else "PARTIAL-PASS"


def exit_code(value: str) -> int:
    return 0 if value == "PASS" else 2 if value in ("PARTIAL-PASS", "NOT-RUN") else 1


def cmd_scenarios(args) -> int:
    C.SLOW = max(1.0, args.slow)
    out = pathlib.Path(args.out)
    setup = json.loads((out / "setup.json").read_text(encoding="utf-8"))
    run = HostRun(C.Ctl(args.win, "windows"), C.Ctl(args.linux, "linux"), out, setup, args.part, args.repo)
    run.report["sides"] = {"windows": run.win.info(), "linux": run.lin.info()}
    run.save()
    required = ["b0_hosting_setup", *PARTS[args.part]]
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    known = {"b0_hosting_setup", *(n for names in PARTS.values() for n in names)}
    unknown = [s for s in only if s not in known]  # a scenario of the other part is known: it runs in that job
    selected = [n for n in required if not only or n in only]
    run.report["selection"] = {"only": only, "selected": selected, "required": required, "unknown": unknown}
    reach, how = run.reach_ok()
    run.report["reach"] = {"ok": reach, "how": how}
    try:
        run.report["default_shell_before"] = shell_before = HostRun.default_shell_now()
    except Exception as exc:  # noqa: BLE001 - b13/b15 then restore by removing the value they set
        run.report["default_shell_before"] = shell_before = {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        if not unknown:
            for name in selected:
                if name != "b0_hosting_setup" and not reach:
                    run.report["scenarios"][name] = {"status": "BLOCKED", "reason": f"the guest cannot reach the "
                                                     f"runner's sshd ({how}); see setup.json"}
                    run.save()
                    continue
                run.scenario(name, getattr(run, name), needs_link=name not in NO_LINK + ("b0_hosting_setup",))
    finally:  # b15 keeps PowerShell as sshd's default shell to the end of the part: the runner's own value returns
        try:
            original = shell_before.get("DefaultShell") if "unreadable" not in shell_before else None
            run.report["default_shell_restore"] = {"to": original, "now": run._default_shell(original or None)}
        except Exception as exc:  # noqa: BLE001 - recorded
            run.report["default_shell_restore"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        run.save()
    statuses = {k: v["status"] for k, v in run.report["scenarios"].items()}
    run.report["verdict"] = verdict(statuses, selected, required, unknown)
    run.report["coverage"] = COVERAGE
    run.save()
    print(json.dumps({"verdict": run.report["verdict"], **statuses}, indent=1))
    return exit_code(run.report["verdict"])


COVERAGE = {  # the coordinator's three requirements for Suite B, by scenario
    "1_installed_cli": ["b1_intro (invite/show/confirm)", "b15_powershell_intro_round_trip (same, PowerShell form)",
                        "b19_host_restart_work_in_flight, b9_impostor_then_host_restart and "
                        "b20_host_door_moved_after_work (`link door`)"],
    "2_assignment_both_ways": ["b2_work_both_ways (s2 rules, 100 000 chars + SHA-256 both ways)",
                               "b3_permissions_and_off (receiver permissions both ways)",
                               "b19 (R1 opener->host, R2 host->opener, s8 rules)"],
    "3_host_restart_and_door_move": ["b19_host_restart_work_in_flight (stop with work in flight, part a)",
                                     "b20_host_door_moved_after_work (Quit + start after work, part b)"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("setup", "reach", "scenarios"))
    ap.add_argument("--win", required=True)
    ap.add_argument("--linux", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True, help="the product checkout on the runner (the stand-in's Python)")
    ap.add_argument("--part", choices=sorted(PARTS), default="a")
    ap.add_argument("--only", default="")
    ap.add_argument("--slow", type=float, default=1.0)
    args = ap.parse_args()
    os.environ.setdefault("QUAL_REPO", args.repo)  # coordinator.Run.link16 imports the checkout from there
    if args.repo not in sys.path:
        sys.path.append(args.repo)
    return {"setup": cmd_setup, "reach": cmd_reach, "scenarios": cmd_scenarios}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
