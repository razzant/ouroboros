#!/usr/bin/env python3
"""Functional cases of the pair where Linux opens the link to Windows (suite ``b-linux-opens-windows``).

The Windows runner's Ouroboros is the HOST behind the runner's own Windows OpenSSH Server, prepared the way an
administrator prepares it (the job's fixture step: sshd started, the guest's per-run key in the administrators' key
file); the Linux QEMU guest's Ouroboros opens. Nothing here posts to the product's hosting API: the Setup button, the
hosting switch, approvals and key changes are never driven, so this run says nothing about them (README, manual part).

``precondition`` reads the product's hosting status (read-only), checks the guest's alias and one login against the
host key the product shows, and writes the stand-in ``ouroboros.cmd``; ``scenarios`` runs the cases ``cases.json``
lists for the suite, in order. The host's door opens the ordinary way: the opener's ``connect-ssh`` runs ``ouroboros
link invite --remote`` on the host over SSH, which issues a v3 invitation and starts the TLS door; after a restart the
unrevoked link keeps it. Unless ``b0_host_ready`` passes every other case is BLOCKED.

``self.win`` is the host, ``self.lin`` the opener. Only ordinary owner operations are used; process reads are the
host server's own process and the SSH processes the opener recorded for the link.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import check  # noqa: E402
import coordinator as C  # noqa: E402
import keyflow  # noqa: E402 - pure judges only, no heavy dependency

GUEST_ALIAS = "qualwin"  # the guest's ~/.ssh/config: 10.0.2.2:22 -> the runner's Windows OpenSSH Server
GUEST_KEY = "qualwin_ed25519"  # the guest's own key for that alias (ssh_keygen in the guest, made per run)
GATEWAY = "10.0.2.2"  # QEMU user-net: the host's loopback as the guest sees it
WINDIR = pathlib.Path(os.environ.get("SystemRoot") or r"C:\Windows")
SSH_DIR = pathlib.Path(os.environ.get("ProgramData") or r"C:\ProgramData") / "ssh"
HOST_KEY_PUB = SSH_DIR / "ssh_host_ed25519_key.pub"
SHIM_NAME = "ouroboros.cmd"
WATCH_CAP = 600.0  # seconds a restarted host may take until its door listens and its server is ready

PANIC_HOLD = "panic_hold"  # the reason new peer work is refused with on a host that was Panic-stopped (b16)
# b12: the guest's whole unit, unconditionally (Suite A's R6 command restarts it only while its server boots)
GUEST_UNIT_RESTART = ("echo QUAL-B12-T0=$(date +%s.%N); sudo -n /usr/bin/systemctl restart qual-side.service; "
                      "echo QUAL-B12-UNIT-RC=$?; echo QUAL-B12-T1=$(date +%s.%N)")
HOST_WORDS = (("the Linux server", "the Windows host server"), ("the restarted Linux door", "the restarted host door"),
              ("Linux door", "host door"), ("the Linux side stopped", "the Windows host stopped"),
              ("the Windows card", "the opener's (Linux) card"), ("owned ssh.exe", "opener ssh master (guest)"))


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


def own_listen_ports(pid) -> list | None:
    """The TCP ports process ``pid`` itself listens on at 127.0.0.1; ``None`` when unread. The side starts the server
    with the base interpreter, so ``pid`` is the process that serves."""
    try:
        import psutil

        return sorted({c.laddr.port for c in psutil.Process(int(pid)).net_connections(kind="tcp")
                       if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.ip == "127.0.0.1"})
    except Exception:  # noqa: BLE001 - unknown, never "none"
        return None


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


# -- precondition and reach (phase) ----------------------------------------------------------------------------------
def reach_guest(win: C.Ctl, lin: C.Ctl, status_body: dict) -> dict:
    """The guest's alias to the runner's sshd (exact host key) and one login through it. The guest's side answers a
    category and the two echoed words only (``side.ssh_reach``)."""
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
        rec["ssh_run"] = lin._call("POST", "/ssh_reach", {"alias": GUEST_ALIAS})
        rec["expect"] = {"user": user, "localappdata": os.environ.get("LOCALAPPDATA", "")}
    except Exception as exc:  # noqa: BLE001 - judged
        rec["error"] = f"{type(exc).__name__}: {exc}"[:600]
    return rec


def judge_reach(rec, alias: str = GUEST_ALIAS, endpoint: str = f"{GATEWAY}:22 from the guest") -> list:
    """The opener (the Linux guest) reached the runner's own OpenSSH for Windows with the exact host key the product
    shows for a first connection, and logged in as the account the product names, landing in this account's profile
    (the stand-in CLI's folder). A login that is neither ``ok`` nor ``auth_denied`` is NOT PROVEN."""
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
        out.append(f"reach: {endpoint} is not the runner's OpenSSH for Windows ({str(rec.get('banner'))[:200]})")
    run, want = rec.get("ssh_run") or {}, rec.get("expect") or {}
    status, problem = keyflow.expect(run.get("category"), "ok", f"reach: the opener's login through {alias}")
    words = run.get("words") if isinstance(run.get("words"), list) else []
    if status != keyflow.PASS:
        out.append(f"{C.NOT_PROVEN if status == keyflow.NOT_PROVEN else ''}{problem}")
    elif len(words) < 2:
        out.append(f"reach: the login through {alias} did not echo the account and its profile folder")
    else:
        if not want.get("user") or str(words[0]).lower() != str(want["user"]).lower():
            out.append(f"reach: logged in as {words[0]}, the product names {want.get('user')!r} for the first "
                       "connection")
        if not want.get("localappdata") or str(words[1]).lower() != str(want["localappdata"]).lower():
            out.append(f"reach: the session's LOCALAPPDATA {words[1]!r} is not this account's "
                       f"{want.get('localappdata')!r}, so the stand-in CLI would not be found")
    return out


def judge_precondition(rec) -> list:
    """The host is ready the way an administrator leaves it, nothing more: the product's read-only hosting status
    answers, hosting is still off (this run never uses Setup or the hosting switch), the product shows the first
    connection's account and host keys, the guest logs in (``judge_reach``) and the stand-in command is in place."""
    if not isinstance(rec, dict):
        return [f"precondition: not recorded ({rec})"]
    if rec.get("stopped_at"):
        return [str(rec.get("stopped") or f"precondition stopped at {rec['stopped_at']}")]
    out = [f"precondition: {rec['error']}"] if rec.get("error") else []
    status = rec.get("status") or {}
    body = status.get("body") if isinstance(status.get("body"), dict) else {}
    if status.get("status") != 200 or body.get("supported") is not True:
        out.append(f"the hosting status answered {status.get('status')} (supported={body.get('supported')})")
    if body.get("hosting") is not False:
        out.append(f"hosting is {body.get('hosting')!r} before the run; this run shows the path without the "
                   "hosting switch, so it needs it off")
    if not isinstance(body.get("first_connect"), dict):
        out.append("the product shows no first connection for this computer (its SSH server reads as absent)")
    out += judge_reach(rec.get("reach"))
    shim = rec.get("shim") or {}
    if not shim.get("path") or not shim.get("text") or shim.get("fake_host_cli_env"):
        out.append(f"the stand-in CLI was not written as the installed command ({str(shim)[:300]})")
    return out


class PreconditionStopped(Exception):
    """``(step, problem)``: a step the later ones rest on did not succeed, so none of them is attempted."""


def precondition_steps(rec: dict, win: C.Ctl, lin: C.Ctl, args, out: pathlib.Path) -> None:
    """Read-only status, the guest's alias and one login, then the stand-in command. Nothing is posted to the
    product's hosting API: the SSH server and the guest's key were prepared by the job's administrator step."""
    rec["status"] = status = win.api_status("GET", "/api/windows-hosting/status")
    if status.get("status") != 200:
        raise PreconditionStopped("status", f"the hosting status answered {status.get('status')}")
    body = status.get("body") if isinstance(status.get("body"), dict) else {}
    rec["facts"] = {"hosting": body.get("hosting"), "ownership": (body.get("server") or {}).get("ownership"),
                    "is_admin_target": (body.get("account") or {}).get("is_admin_target"),
                    "key_file": (body.get("account") or {}).get("key_file")}
    rec["reach"] = reach_guest(win, lin, body)
    problems = judge_reach(rec["reach"])
    if problems:
        raise PreconditionStopped("reach", problems[0])
    info = win.info()
    rec["shim"] = install_shim(args.repo, info["data_dir"], str((out / "cli-calls.log").resolve()),
                               os.environ.get("LOCALAPPDATA", ""))


def cmd_precondition(args) -> int:
    win, lin = C.Ctl(args.win, "windows"), C.Ctl(args.linux, "linux")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"phase": "precondition", "started": time.time()}
    try:
        precondition_steps(rec, win, lin, args, out)
    except PreconditionStopped as exc:
        rec["stopped_at"], rec["stopped"] = exc.args
    except Exception as exc:  # noqa: BLE001 - judged
        rec["error"] = f"{type(exc).__name__}: {exc}"[:600]
        rec["trace"] = traceback.format_exc()[-3000:]
    rec["problems"] = judge_precondition(rec)
    (out / "precondition.json").write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    # A fixed step name only: the problem text stays in precondition.json.
    print(f"precondition: {'stopped at ' + rec['stopped_at'] if rec.get('stopped_at') else 'problems' if rec['problems'] else 'ok'}",
          flush=True)
    return 1 if rec["problems"] else 0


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


CODE_READINGS = ("linux", "windows_read_over_ssh", "windows_place")


def codes_problem(codes) -> str:
    """``""`` when all three readings of the introduction code (the opener's, the host's read over SSH, the host's
    place) are the same six digits; otherwise the problem. ``_introduce`` checks this BEFORE it sends confirm."""
    codes = codes if isinstance(codes, dict) else {}
    values = [codes.get(k) for k in CODE_READINGS]
    if not all(isinstance(v, str) and re.fullmatch(r"\d{6}", v) for v in values) or len(set(values)) != 1:
        return f"the six digits do not match on both computers: {codes}"
    return ""


def judge_intro(ev: dict, shell: str) -> list:
    """An introduction opened from the Linux guest to the Windows host by SSH name: the six digits equal on the
    opener, read over SSH from the host, and on the host's place; confirmed on both; the opener's card up with
    ``return_check_verified``; the registry rows bound to each other (v3 opener with the host's door port, door
    certificate and ``shell``; the host's verified return port and the same session; each pins the other's door
    certificate); exactly one opener SSH master; and requirement (1) through the stand-in CLI."""
    out = []
    mismatch = codes_problem(ev.get("codes"))
    if mismatch:
        out.append(mismatch)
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


# -- Suite B ----------------------------------------------------------------------------------------------------------
DISCLOSURES_B = [
    *C.DISCLOSURES,
    "The Linux guest reaches the runner's own Windows OpenSSH Server at the QEMU gateway 10.0.2.2:22. A real LAN, "
    "Windows firewall network profiles and a Windows 11 consumer edition are not exercised.",
    "The runner's SSH server and the guest's key were prepared by the job's administrator step (sshd started, the "
    "key in administrators_authorized_keys), not by the product. The product's Setup, its hosting switch, approvals "
    "and personal-key changes are not exercised; the button is checked by hand (README, manual part).",
    "The host's `ouroboros` command is a stand-in ouroboros.cmd running the checkout with the host's data dir; the "
    "packaged installer's command is not exercised.",
    "The host's door moves because its server process is stopped with work in flight (b19).",
    "The host's Quit is confirmed for its server process only; its worker processes are not looked up.",
]


class HostRun(C.Run):
    """Suite B: ``self.win`` is the HOST, ``self.lin`` the OPENER (see the module docstring)."""

    ALIAS = GUEST_ALIAS
    NAMES = ("Windows host", "Linux research", "the Linux guest opens to the Windows host")  # labels, note
    # Suite A's quiesce cancels the harness's live tasks by their tags; Suite B's are [B..]
    HARNESS_TASK_RE = re.compile(r"Synthetic|\[[SNBP]\d[A-Z0-9]*(?:-[A-Z0-9]+)*\]")
    # Suite A's s2 (100 000 characters and their SHA-256 each way, files read on the receiver) and s3 (receiver
    # permissions both ways, consciousness Off) are role-free: they run unchanged with the host and opener reversed
    b2_work_both_ways = C.Run.s2_work_both_ways
    b3_permissions_and_off = C.Run.s3_permissions_and_off

    def __init__(self, win: C.Ctl, lin: C.Ctl, out: pathlib.Path, precondition: dict, repo: str) -> None:
        super().__init__(win, lin, out)
        self.report.update(disclosures=DISCLOSURES_B)
        self.precondition, self.repo = precondition, repo
        shim = precondition.get("shim") or {}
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
    @property
    def opener(self) -> C.Ctl:
        return self.lin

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
        """End the SSH master the opener recorded for the link, then a strict read until it is gone:
        ``(killed, gone_at or None, last rows)``."""
        killed = self.drop_link_ssh()
        if not killed:
            return killed, None, ["no opener master of the link was recorded as running"]
        seen: list = []

        def gone() -> bool:
            seen[:] = C.left_rows(self.lin.link_ssh(self.link_id))
            return not C.still_running(killed, seen)

        try:
            C.until(gone, 60, label="the ended opener master gone")
            return killed, time.time(), seen
        except AssertionError as exc:
            return killed, None, [str(exc)[:300], *seen]

    def _host_tasks(self, *tags: str) -> list:
        return self._s8_tasks(self.win, *tags)

    # -- b0 --------------------------------------------------------------------------------------------------------
    def b0_host_ready(self, ev: dict) -> None:
        """The precondition phase's record, judged (``judge_precondition``)."""
        ev["precondition"] = {k: v for k, v in self.precondition.items() if k not in ("trace",)}
        problems_or_raise(ev, judge_precondition(self.precondition))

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
        mismatch = codes_problem(ev["codes"])
        if mismatch:  # as in suite A (coordinator.s1_intro): no confirm, so no trust, unless the codes agree
            ev["confirm"] = {"not_sent": mismatch}
            raise AssertionError(f"{mismatch}; confirm was not sent")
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

    # -- b6 a break without duplicates -------------------------------------------------------------------------------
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
        problems = judge_drop(ev, tag.lower(), tag)
        ev["transfers"] = [C.transfer_facts("once_only", ev, C.problems_status(problems),
                                            tasks=ev.get("receiver_tasks"))]
        problems_or_raise(ev, problems)

    def b6_drop_guest_ssh(self, ev: dict) -> None:
        """Kill the opener's (guest's) SSH master right after the host accepted the letter."""
        def breaker(rec: dict) -> None:
            rec["killed_side"] = "opener"
            rec["killed"], rec["killed_gone_at"], rec["killed_gone_rows"] = self.kill_masters()
            if not rec["killed_gone_at"]:
                rec["killed_gone"] = rec["killed_gone_rows"]

        self._drop(ev, "B6", breaker)

    # -- b8 another local Windows account ---------------------------------------------------------------------------

    # -- b19 host restart with assignments in flight (requirement 3) -------------------------------------------------
    def _host_facts(self) -> dict:
        try:
            info = self.win.info()
        except Exception as exc:  # noqa: BLE001 - a fact of the timeline
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:160], "door_listening": None}
        pid = info.get("server_pid") or info.get("booting_pid")
        main = port_of(info.get("base_url")) or info.get("booting_port") or 0
        ports = own_listen_ports(pid) if pid else None
        door = sorted(set(ports) - {main}) if ports is not None and main else None
        listening = bool(door) if door is not None else None  # booting: its 127.0.0.1 listeners besides main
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
        """The product's own Quit of the host's server (launcher stop pipe). ``tree_left`` is ``[]`` only when the side,
        which holds the server's process handle, saw it exit by that Quit; otherwise the exit is unconfirmed (``None``),
        never assumed. Only the server process is confirmed: its worker processes are not looked up."""
        q = dict(self.win.quit_graceful(120))
        exited = q.get("stopped") is True and q.get("graceful") is True and isinstance(q.get("rc"), int)
        q["tree_left"] = [str(x) for x in q.get("leftovers") or []] if exited else None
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
            ev["transfers"] = C.assignment_transfers(ev, bound)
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

    # -- b17 host revoke ---------------------------------------------------------------------------------------------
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
        """Strict reads until none of the link's recorded SSH processes and none of ``observed`` is left (or
        ``timeout``)."""
        last: dict = {}

        def read() -> bool:
            got = self.lin.link_ssh(self.link_id)
            last.update(read_at=time.time(), owned_left=[C.process_identity(p) for p in got["rows"]],
                        observed_left=C.still_running((observed or {}).get("owned") or [], C.left_rows(got)))
            return not last["owned_left"] and not last["observed_left"]

        try:
            C.until(read, timeout, step=2.0, label="the opener's SSH processes gone")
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


# -- main --------------------------------------------------------------------------------------------------------------


def cmd_scenarios(args) -> int:
    C.SLOW = max(1.0, args.slow)
    out = pathlib.Path(args.out)
    try:
        precondition = json.loads((out / "precondition.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        precondition = {"error": f"precondition.json unread: {type(exc).__name__}"}
    cases = check.cases_of(args.suite)
    run = HostRun(C.Ctl(args.win, "windows"), C.Ctl(args.linux, "linux"), out, precondition, args.repo)
    run.report["suite"] = args.suite
    run.save()
    for name in cases:
        b0 = (run.report["scenarios"].get("b0_host_ready") or {}).get("status")
        if name != "b0_host_ready" and b0 != "PASS":
            run.report["scenarios"][name] = {"status": "BLOCKED", "category": "blocked", "seconds": 0,
                                             "reason": "b0_host_ready did not pass"}
            run.save()
            print(f"[BLOCKED] {name} blocked (0s)", flush=True)
            continue
        run.scenario(name, getattr(run, name), needs_link=name not in ("b0_host_ready", "b1_intro"))
    return 0 if all(run.report["scenarios"][name]["status"] == "PASS" for name in cases) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("precondition", "scenarios"))
    ap.add_argument("--win", required=True)
    ap.add_argument("--linux", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True, help="the product checkout on the runner (the stand-in's Python)")
    ap.add_argument("--suite", choices=check.suites_run_by("hostqual.py"))
    ap.add_argument("--slow", type=float, default=1.0)
    args = ap.parse_args()
    if args.phase == "scenarios" and not args.suite:
        ap.error("scenarios needs --suite")
    os.environ.setdefault("QUAL_REPO", args.repo)  # coordinator.Run.link16 imports the checkout from there
    if args.repo not in sys.path:
        sys.path.append(args.repo)
    return {"precondition": cmd_precondition, "scenarios": cmd_scenarios}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
