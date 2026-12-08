#!/usr/bin/env python3
"""Qualification coordinator: drives a native Windows Ouroboros and a Linux Ouroboros (QEMU guest) through
the user scenarios of PLAN.md §5 and writes ``report.json`` after every scenario.

Runs on the Windows runner. Both sides are ``side.py`` processes (keyless servers of the branch under
test, scripted stub models). The Windows server reaches the guest ONLY through the product path:
``ssh.exe`` (System32 OpenSSH) to the alias ``qualpeer`` -> QEMU user-net 127.0.0.1:2222 -> guest sshd.
The coordinator's own control calls to the guest side go to a separate forwarded test port.

Every scenario records PASS / FAIL / NOT-PROVEN / BLOCKED with evidence; a failure never stops the next scenario
unless it needs the link the failure broke (then it is BLOCKED with the reason). Verdict: PASS when every
required scenario ran and passed; PARTIAL-PASS when ``--only`` selected some and each of those passed (a short
gate run, which does not qualify the pair); FAIL otherwise, also for an unknown name in ``--only``. Exit code 0
only for PASS; PARTIAL-PASS exits 2 and FAIL 1, so a green job is always a full qualification (R12 §5).

Round 14 (R12): a process read that fails is an error, never an empty list (``ProcessReadError``); a received
result counts only when its run is the accepted delegation's (``judge_result``); s6's drop needs a killed ssh.exe
confirmed gone and a new session crossed by a fresh exchange both ways (``Run._exchange``); an s8 restart is proven by
such an exchange started after the restarted door listened and answered within the bound, every time taken when the
answer was received, never by a card alone. A condition the harness could not create (a stop in a boot) is NOT-PROVEN.

Round 15 (R13), the last harness round: every judge fails closed on unknown evidence and the record keeps the raw
observations beside each verdict. s6's new session needs another session id (``channel_renewed``); s7 counts a known
PID whose CIM row lost its creation time as running (``still_running``) and keeps the CIM rows; acceptance rows must
name the accepted run as their letter id (``judge_accepted``); s8 keeps every door read, a server restart whose stop
left an unconfirmed exit or whose start did not start is NOT-PROVEN, ``remote_may_start`` must be known in every
reading, R6 is proven by the stopped side's own receipt (``judge_stop_receipt``), and a Resume by the hold its own
POST released (``budget_hold_selected``).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

ALIAS = "qualpeer"
SYSTEM_SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
REQUIRED = ("s1_intro", "s2_work_both_ways", "s3_permissions_and_off", "s4_owner_ui_isolation",
            "s5_pause_stop_reconnect", "s6_drop_without_duplicates", "n1_second_account", "n2_config_forwards",
            "n3_door_port_held", "s8_linux_restart_reconnect",
            "s7_quit_panic_revoke")  # s7 revokes the link, so it runs last
ENDED = ("completed", "failed", "cancelled", "canceled", "interrupted")  # a task row that runs no more
SLOW = 1.0  # --slow: the harness's own waits stretch with the emulated guest; the product's timeouts never do


class Ctl:
    """One side's control API (side.py)."""

    def __init__(self, url: str, name: str) -> None:
        self.url, self.name = url.rstrip("/"), name
        self.owner_log = None  # s8: a list while set; every owner API write (and task start) the harness makes, timed

    def _owner(self, method: str, path: str) -> None:
        if self.owner_log is not None and method.upper() != "GET":
            self.owner_log.append({"t": time.time(), "side": self.name, "method": method.upper(), "path": path})

    def _call(self, method: str, path: str, body=None, timeout: float = 900) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{self.name} {path} -> {exc.code}: {exc.read()[:2000]!r}") from None

    def info(self) -> dict:
        return self._call("GET", "/info")

    def api(self, method: str, path: str, payload=None) -> dict:
        self._owner(method, path)
        return self._call("POST", "/api", {"method": method, "path": path, "payload": payload})

    def api_status(self, method: str, path: str, payload=None) -> dict:
        self._owner(method, path)
        return self._call("POST", "/api", {"method": method, "path": path, "payload": payload, "status": True})

    def script(self, name: str, repeat: int = 40, **args) -> dict:
        return self._call("POST", "/script", {"name": name, "args": args, "repeat": repeat})

    def route(self, *routes: tuple, repeat: int = 120) -> dict:
        """Scripts per task: ``(tag, name, args)``; a turn goes to the first script whose tag its own task (its first
        user message) names, else its user text without host notices (``scripts.route``)."""
        return self._call("POST", "/script", {"repeat": repeat, "routes": [
            {"tag": tag, "name": name, "args": args} for tag, name, args in routes]})

    def wait_exit(self, timeout: float) -> dict:
        """Wait for the server to end by itself (never signalled), then let the side reap what is left."""
        return self._call("POST", "/wait_exit", {"timeout": timeout}, timeout=timeout + 60)

    def submit(self, description: str) -> str:
        self._owner("POST", "/submit")
        return self._call("POST", "/submit", {"description": description, "timeout": 180 * SLOW},
                          timeout=180 * SLOW + 60)["task_id"]

    def run_task(self, description: str, timeout: float = 600) -> dict:
        task_id, timeout = self.submit(description), timeout * SLOW
        out = self.wait(task_id, timeout)
        out["task_id"] = task_id
        return out

    def wait(self, task_id: str, timeout: float) -> dict:
        """side.py ``/wait``: it answers within ``timeout`` + its 30 s durable tail, with the current row when the task
        did not end; the read allows 120 s beyond the window (run 7 read only ``TimeoutError`` at +60 s)."""
        return self._call("POST", "/wait", {"task_id": task_id, "timeout": timeout}, timeout=timeout + 120)

    def calls_since(self, n: int) -> dict:
        return self._call("GET", f"/calls?since={n}")

    def write(self, relpath: str, text: str) -> dict:
        return self._call("POST", "/write", {"relpath": relpath, "text": text})

    def stop(self) -> dict:
        return self._call("POST", "/stop", {})

    def start(self) -> dict:
        return self._call("POST", "/start", {})

    def start_async(self) -> dict:
        """Start the server without waiting for readiness (s8): ``/info`` then shows the boot and the door."""
        return self._call("POST", "/start_async", {})

    def gate(self, **spec) -> dict:
        """The stub's gate (s8): ``patience`` seconds after a channel-down answer, and/or a hold of the first model
        round of the conversation tagged ``tag`` until ``gate_release`` or ``timeout``."""
        return self._call("POST", "/gate", spec)

    def gate_release(self, remove: bool = False) -> dict:
        return self._call("POST", "/gate_release", {"remove": remove})

    def stdio(self, since: int = 0, cap: int = 200_000) -> dict:
        """The side's server output (``server-stdio.log``, every server generation) from byte ``since``."""
        return self._call("GET", f"/stdio?since={int(since)}&cap={int(cap)}")

    def calls_marked(self, since: int, mark: str, tag: str = "") -> dict:
        """Per stub call after ``since``: tool calls made, results carrying ``mark`` (a count and one id per delivery),
        letters sent, run ids seen and, with ``tag``, whether the call's task text names it."""
        query = f"since={int(since)}&mark={urllib.parse.quote(mark, safe='')}&brief=1"
        return self._call("GET", f"/calls?{query}" + (f"&tag={urllib.parse.quote(tag, safe='')}" if tag else ""))

    def stop_receipt(self) -> dict:
        """R6: the side's PID and the receipt its predecessor wrote when SIGTERM stopped it (side.py GET
        /stop_receipt)."""
        return self._call("GET", "/stop_receipt")

    def turns(self, tag: str = "") -> dict:
        """Round 16: the side's turn log (side.py GET /turns, ``TurnLog``) of the conversations whose own task names
        ``tag`` (all with ``""``), on the side's clock, with ``offset_s``: the side's clock minus this machine's,
        read as the side's ``now`` against the middle of this request (``read_s`` its length bounds the error)."""
        asked = time.time()
        got = self._call("GET", "/turns" + (f"?tag={urllib.parse.quote(tag, safe='')}" if tag else ""))
        answered = time.time()
        if not _num(got.get("now")) or not isinstance(got.get("conversations"), list):
            raise RuntimeError(f"{self.name} /turns answered no turn log")
        return {**got, "offset_s": got["now"] - (asked + answered) / 2, "read_s": answered - asked}

    def events(self, kind: str) -> list:
        """Rows of the side's own ``logs/events.jsonl`` of type ``kind`` (side.py GET /events)."""
        rows = self._call("GET", f"/events?type={urllib.parse.quote(kind, safe='')}").get("rows")
        if not isinstance(rows, list):
            raise RuntimeError(f"{self.name} /events answered no rows")
        return rows

    def quit_graceful(self, timeout: float = 120) -> dict:
        """The product's own Quit (``quit`` on the launcher stop pipe); the side falls back to a kill and says so."""
        return self._call("POST", "/quit_graceful", {"timeout": timeout}, timeout=timeout + 60)

    def door_probe(self, **spec) -> dict:
        return self._call("POST", "/door_probe", spec)


def until(pred, timeout: float, step: float = 0.5, label: str = "condition"):
    timeout *= SLOW
    deadline, last = time.monotonic() + timeout, None
    while time.monotonic() < deadline:
        try:
            last = pred()
        except Exception as exc:  # a transient read is retried until the deadline
            last = f"{type(exc).__name__}: {exc}"
            if time.monotonic() + step >= deadline:
                break
        else:
            if last:
                return last
        time.sleep(step)
    raise AssertionError(f"timed out waiting for {label}: last={str(last)[:800]}")


class ProcessReadError(RuntimeError):
    """A Windows process read that did not answer with a list of processes (R12: s7 passed when PowerShell's failure
    was read as an empty list after every stop)."""


def ps_json(script: str) -> list:
    """PowerShell -> JSON list of objects (Windows facts: processes, ACLs). Strict: a read that cannot run, times out,
    exits non-zero (``$ErrorActionPreference = 'Stop'`` makes a failed cmdlet do so) or prints anything but JSON
    objects raises ``ProcessReadError``; ``[]`` comes only from PowerShell's own empty list, never from empty output."""
    command = ("$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; "
               f"$r = @({script}); ConvertTo-Json -Depth 4 -Compress -InputObject $r")
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProcessReadError(f"powershell did not answer: {type(exc).__name__}: {exc}"[:600]) from None
    if out.returncode != 0:
        raise ProcessReadError(f"powershell exited {out.returncode}: "
                               f"{((out.stdout or '')[-300:] + (out.stderr or '')[-500:]).strip()!r}")
    try:
        val = json.loads(out.stdout or "")
    except ValueError:
        raise ProcessReadError(f"powershell printed no JSON: "
                               f"{((out.stdout or '')[-300:] + (out.stderr or '')[-300:]).strip()!r}") from None
    rows = val if isinstance(val, list) else [val]
    if not all(isinstance(row, dict) for row in rows):
        raise ProcessReadError(f"powershell printed rows that are not objects: {str(val)[:300]}")
    return rows


def ssh_processes() -> list:
    """Every ssh.exe on this machine with its parent, command line and creation time (``CreationDate``: the same PID
    with another creation time is another process). Strict (``ps_json``)."""
    return ps_json("Get-CimInstance Win32_Process -Filter \"Name='ssh.exe'\" | "
                   "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine,CreationDate")


def owned_ssh(link16: str, exclude=(), procs=None) -> list:
    """ssh.exe processes whose command line names the link, minus the harness's own foreign ones (by PID), from
    ``procs`` (a strict read already made) or a new strict read."""
    rows = ssh_processes() if procs is None else procs
    return [p for p in rows if isinstance(p, dict) and link16 and link16 in str(p.get("CommandLine") or "")
            and p.get("ProcessId") not in set(exclude)]


def process_identity(proc: dict) -> dict:
    """A process as a strict read shows it: its PID and its creation time as read (``None`` when not read)."""
    return {"pid": proc.get("ProcessId"), "created": proc.get("CreationDate")}


def still_running(identities, procs: list) -> list:
    """Which of ``identities`` (``process_identity``) a strict process read ``procs`` still shows: a row with the same
    PID and the same creation time, or with the same PID at all when either creation time is unknown (the identity's
    was not read, or the row's ``CreationDate`` is missing or null). Round 15 (R13): a known PID whose row came back
    with ``CreationDate`` and ``CommandLine`` null was read as gone; a known PID of unknown identity is present."""
    def same(created, other) -> bool:
        return json.dumps(created, sort_keys=True) == json.dumps(other, sort_keys=True)

    return [ident for ident in identities or [] if isinstance(ident, dict) and any(
        isinstance(proc, dict) and proc.get("ProcessId") == ident.get("pid")
        and (ident.get("created") is None or proc.get("CreationDate") is None
             or same(ident.get("created"), proc.get("CreationDate"))) for proc in procs)]


def guest_latency() -> dict:
    """Seconds for an SSH round trip and for the guest's ``ouroboros`` CLI (what connect-ssh runs remotely within the
    product's own 30 s budget), cold then warm. Under TCG a slow CLI is an environment fact, not a product defect.
    Also the System32 client's ``-V`` banner: run 4 did not record which OpenSSH for Windows it qualified."""
    out: dict = {}
    try:
        ver = subprocess.run([SYSTEM_SSH, "-V"], capture_output=True, text=True, timeout=60)
        out["ssh_version"] = {"rc": ver.returncode, "banner": (ver.stderr or ver.stdout).strip()[:200]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        out["ssh_version"] = {"rc": None, "banner": f"unread: {type(exc).__name__}: {exc}"[:200]}
    for name, remote in (("ssh_true", "true"), ("cli_help_cold", "~/.local/bin/ouroboros --help > /dev/null"),
                         ("cli_help_warm", "~/.local/bin/ouroboros --help > /dev/null")):
        started = time.monotonic()
        try:
            res = subprocess.run([SYSTEM_SSH, "-o", "BatchMode=yes", ALIAS, remote], capture_output=True, text=True,
                                 timeout=300)
            out[name] = {"seconds": round(time.monotonic() - started, 1), "rc": res.returncode,
                         "stderr": res.stderr[-300:]}
        except subprocess.TimeoutExpired:
            out[name] = {"seconds": None, "rc": None, "stderr": "timed out after 300 s"}
    return out


# -- pure judges (no network: review/fix9-evidence and review/fix10-evidence simulate them) --------------------------
S2_SIZE = 100_000  # characters of the receiver's result in s2
FINAL_FACT_KEYS = ("total_chars", "complete", "inline_chars", "via", "artifact_sha_ok", "artifact_chars",
                   "full_chars", "full_sha256", "read_calls", "run", "result_run", "payload_run")
RUN_ID_RE = re.compile(r"[0-9a-f]{32}")
EXCHANGE_TIMEOUT = 150.0  # x SLOW: one direction of a fresh exchange (a small whole result, no question)


def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _epoch(value):
    """An event row's ``ts`` as seconds since the epoch: a number as it is, an ISO-8601 time (``Z`` or an offset;
    none read as UTC) parsed; ``None`` otherwise."""
    if _num(value):
        return float(value)
    try:
        import datetime

        at = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return (at if at.tzinfo else at.replace(tzinfo=datetime.timezone.utc)).timestamp()


def _card(view) -> str:
    """A channel card in one line for a problem text."""
    if not isinstance(view, dict):
        return str(view)[:160]
    keys = ("state", "subreason", "session", "since", "last_check", "unreadable", "no_channel")
    return " ".join(f"{k}={str(view.get(k))[:60]}" for k in keys if view.get(k)) or "empty"


def final_facts(text) -> dict:
    """The ``key=value`` facts a sender's final names (``scripts.assign``), each at its first occurrence, ``None``
    when absent. A key matches only where no word character or hyphen precedes it: ``run=`` is never read out of
    ``result_run=``."""
    text = str(text or "")
    out = {}
    for key in FINAL_FACT_KEYS:
        got = re.search(rf"(?<![\w-]){key}=(\S+)", text)
        out[key] = got[1] if got else None
    return out


def judge_result(name: str, facts: dict) -> list:
    """Problems of one received result (s2, s6, s8 and every exchange); none means the sender holds exactly the
    receiver's text AND that text is its accepted delegation's. The text: inline, or a staged payload read whole
    through ``read_next`` that matched its artifact's own length and SHA-256 (run 11: a large result arrives as a
    bounded preview), and its length and SHA-256 equal the expected ones. The binding (R12: a sender accepted under run
    A passed with run B's file): the run the delegation was accepted under (``run``), the run id at the top of the
    result the sender read (``result_run``) and the one inside the payload whose text it reports (``payload_run``) are
    one 32-hex id. Fail-closed: a missing or unparsed fact is a problem."""
    out = []
    via = facts.get("via")
    if via not in ("inline", "read_next"):
        out.append(f"{name}: the sender did not hold the whole result (via={via}): "
                   f"{str(facts.get('sender_final'))[:300]!r}")
    if via == "read_next" and facts.get("artifact_sha_ok") != "True":
        out.append(f"{name}: the staged payload read through read_next did not match the artifact's own length and "
                   f"SHA-256 (artifact_sha_ok={facts.get('artifact_sha_ok')})")
    expected_chars, expected_sha = facts.get("expected_chars"), facts.get("expected_sha256")
    if (not expected_sha or expected_chars is None or facts.get("full_chars") != str(expected_chars)
            or facts.get("full_sha256") != expected_sha):
        out.append(f"{name}: the received text is not the receiver's: {facts.get('full_chars')} chars, sha256 "
                   f"{facts.get('full_sha256')}; expected {expected_chars} chars, sha256 {expected_sha}")
    run = facts.get("run")
    if not isinstance(run, str) or not RUN_ID_RE.fullmatch(run):
        out.append(f"{name}: the sender named no accepted run (run={run})")
    elif facts.get("result_run") != run or facts.get("payload_run") != run:
        out.append(f"{name}: the text the sender holds is not its accepted run's: accepted {run}, the result it read "
                   f"names {facts.get('result_run')}, the payload inside {facts.get('payload_run')}")
    return out


def judge_s2_leg(name: str, leg: dict) -> list:
    """Problems of one s2 direction: the clarification reached the receiver, and ``judge_result``."""
    out = []
    if leg.get("answer_reached_receiver") is not True:
        out.append(f"{name}: the clarification never reached the receiver")
    return out + judge_result(name, leg)


def exchange_text(tag: str) -> str:
    """The receiver's whole result for one direction of a fresh exchange (``tag``: ``<exchange>-W2L`` or ``-L2W``)."""
    return f"{tag}-RESULT\nSynthetic exchange {tag}."


def judge_exchange(name: str, ex, floor, deadline=None) -> list:
    """Problems of one fresh exchange both ways (``Run._exchange``): in each direction the sender's task completed with
    the receiver's whole text for its accepted run (``judge_result``), was started at or after ``floor`` (s8: the
    restarted Linux door seen listening; s6: the new session seen) and answered after it was started and, with a
    ``deadline``, by then (s8: its start plus its own budget, or the door's earliest listening time plus the bound
    when host records show no timely return, ``judge_restart``). Both times are this machine's
    clock: ``sent_at`` read before the submit, ``reply_at`` after the answer arrived (R12: a time read before a slow
    request recorded 252 s as 2 s)."""
    if not isinstance(ex, dict):
        return [f"{name}: no fresh exchange both ways ({ex})"]
    out, tag = [], ex.get("tag")
    for direction in ("W2L", "L2W"):
        leg, label = ex.get(direction), f"{name} exchange {direction}"
        if not isinstance(leg, dict):
            out.append(f"{label}: not run")
            continue
        if leg.get("error"):
            out.append(f"{label}: {str(leg['error'])[:300]}")
            continue
        if leg.get("status") != "completed":
            out.append(f"{label}: the sender's task ended {leg.get('status')}: {str(leg.get('sender_final'))[:200]!r}")
        if f"{tag}-{direction}-FINAL: {tag}-{direction}-RESULT" not in str(leg.get("sender_final") or ""):
            out.append(f"{label}: the sender's final does not carry the result: {str(leg.get('sender_final'))[:200]!r}")
        out += judge_result(label, leg)
        sent, reply = leg.get("sent_at"), leg.get("reply_at")
        if not (_num(floor) and _num(sent) and _num(reply)) or (deadline is not None and not _num(deadline)):
            out.append(f"{label}: untimed (floor {floor}, started {sent}, answered {reply}, deadline {deadline})")
        elif sent < floor:
            out.append(f"{label}: started {floor - sent:.1f} s before the floor it must follow, so it is not fresh")
        elif reply <= sent:
            out.append(f"{label}: answered {sent - reply:.1f} s before it was started")
        elif deadline is not None and reply > deadline:
            out.append(f"{label}: answered {reply - deadline:.0f} s after its deadline")
    return out


def judge_accepted(name: str, accepted, tasks, run=None) -> list:
    """The receiver accepted the letter once: its own log (``logs/events.jsonl``) has exactly one
    ``peer_letter_accepted`` row for its one task and exactly one for that row's letter id. A letter's task id is
    fixed by its place and letter id, so accepting the same letter again keeps the same task and only these rows show
    it (R12). Round 15 (R13): every such row's ``letter_id`` is the sender's accepted ``run`` (the product's receipt
    gives ``letter_id == run_id``, ``tools/peer_delegate.py``), so the row counted is this delegation's."""
    if not isinstance(accepted, dict) or accepted.get("error"):
        return [f"{name}: the receiver's acceptance rows were not read ({accepted})"]
    out = []
    task_rows, letter_rows = accepted.get("task_rows"), accepted.get("letter_rows")
    if not isinstance(run, str) or not RUN_ID_RE.fullmatch(run):
        out.append(f"{name}: no accepted run to match the receiver's acceptance rows with (run={run})")
    else:
        other = [row.get("letter_id") if isinstance(row, dict) else row
                 for rows in (task_rows, letter_rows) if isinstance(rows, list) for row in rows
                 if not isinstance(row, dict) or row.get("letter_id") != run]
        if other:
            out.append(f"{name}: the receiver's acceptance rows name letters {other}, not the accepted run {run}")
    if not isinstance(task_rows, list) or len(task_rows) != 1:
        out.append(f"{name}: the receiver recorded "
                   f"{len(task_rows) if isinstance(task_rows, list) else task_rows} acceptances of its task, not one")
    if not isinstance(letter_rows, list) or len(letter_rows) != 1:
        out.append(f"{name}: the receiver recorded "
                   f"{len(letter_rows) if isinstance(letter_rows, list) else letter_rows} acceptances of the letter, "
                   f"not one")
    ids = [t.get("id") for t in tasks or [] if isinstance(t, dict)] if isinstance(tasks, list) else []
    if isinstance(task_rows, list) and task_rows and (len(ids) != 1 or task_rows[0].get("task_id") != ids[0]):
        out.append(f"{name}: the acceptance row names task {task_rows[0].get('task_id')}, the receiver lists {ids}")
    return out


def channel_renewed(view, before) -> bool:
    """``view`` shows a channel the product verified both ways (``s8_fresh_up``) in another session than ``before``:
    both cards name a session id and the ids differ (R12: an unchanged stale card was taken for the return). Round 15
    (R13): a new ``since`` or a new ssh.exe PID with the same session id passed s6; neither is a new session."""
    if not s8_fresh_up(view) or not isinstance(before, dict) or before.get("unreadable"):
        return False
    old, new = before.get("session"), view.get("session")
    return isinstance(old, str) and isinstance(new, str) and bool(old) and bool(new) and old != new


def judge_s6(ev: dict) -> list:
    """s6 problems. The drop: at least one owned ssh.exe killed by taskkill (rc 0) right after the acceptance and
    confirmed gone by a strict process read (PID and creation time). The return: a new verified channel session
    (``channel_renewed``) seen after the kill, held by an owned ssh.exe that is none of the killed ones. The work: the
    sender completed with the receiver's whole text for its accepted run, the receiver accepted the letter once (one
    task, one acceptance row). A fresh exchange both ways crossed the new session. Fail-closed."""
    out = []
    killed = ev.get("killed") if isinstance(ev.get("killed"), list) else []
    if not killed:
        out.append("no owned ssh.exe was killed after the acceptance, so the drop is not proven")
    failed = [k for k in killed if not isinstance(k, dict) or k.get("taskkill_rc") != 0]
    if failed:
        out.append(f"taskkill did not end {failed}")
    if not _num(ev.get("killed_gone_at")):
        out.append(f"the killed ssh.exe were not confirmed gone by a process read ({ev.get('killed_gone')})")
    before, renewed = ev.get("card_before_drop"), ev.get("new_session")
    if not channel_renewed(renewed, before):
        out.append(f"no new verified channel session after the drop: before {_card(before)}; after {_card(renewed)}")
    elif not (_num(ev.get("killed_at")) and _num(ev.get("new_session_at")) and ev["new_session_at"] >= ev["killed_at"]):
        out.append(f"the new session was not seen after the kill ({ev.get('killed_at')} -> {ev.get('new_session_at')})")
    owned_after = ev.get("owned_after")
    if not isinstance(owned_after, list) or not owned_after:
        out.append(f"no owned ssh.exe holds the new session ({owned_after})")
    elif still_running(killed, [{"ProcessId": p.get("pid"), "CreationDate": p.get("created")} for p in owned_after
                                if isinstance(p, dict)]):
        out.append(f"the new session's ssh.exe {owned_after} is one of the killed ones {killed}")
    if ev.get("sender_status") != "completed":
        out.append(f"the S6 sender ended {ev.get('sender_status')}: {str(ev.get('sender_final'))[:300]!r}")
    if "S6-FINAL: S6-RESULT" not in str(ev.get("sender_final") or ""):
        out.append(f"the S6 sender's final does not carry the result: {str(ev.get('sender_final'))[:300]!r}")
    out += judge_result("s6", ev)
    tasks = ev.get("linux_tasks")
    if not isinstance(tasks, list) or len(tasks) != 1:
        out.append(f"expected exactly one task on Linux, saw {tasks}")
    out += judge_accepted("s6", ev.get("accepted"), tasks, ev.get("run"))
    out += judge_exchange("s6", ev.get("exchange"), ev.get("new_session_at"))
    return out


def s7_up(view) -> bool:
    """The card shows a live channel: readable, up, in a session, with no failed latest check."""
    return (isinstance(view, dict) and not view.get("unreadable") and not view.get("no_channel")
            and view.get("state") == "up" and bool(view.get("session")) and not view.get("last_check"))


def _s7_observed(stop: str, obs) -> list:
    """Right before ``stop``: the card up in one session before and after a strict read that names an owned ssh.exe."""
    if not isinstance(obs, dict):
        return [f"{stop}: no observation of the live channel and its ssh.exe right before it ({obs})"]
    out = []
    a, b, owned = obs.get("view_a"), obs.get("view_b"), obs.get("owned")
    if not (s7_up(a) and s7_up(b)):
        out.append(f"{stop}: the channel was not up around the process read right before it: {_card(a)}; {_card(b)}")
    elif any(a.get(key) != b.get(key) for key in ("session", "since")):
        out.append(f"{stop}: the channel changed during the read right before it: {_card(a)} -> {_card(b)}")
    if not isinstance(owned, list) or not owned:
        out.append(f"{stop}: no owned ssh.exe in the observation right before it, so its end by {stop} is not proven")
    return out


def _s7_ended(stop: str, got) -> list:
    """After ``stop``: a successful strict read with no owned ssh.exe and none of the ones observed before it."""
    if not isinstance(got, dict) or not _num(got.get("read_at")):
        return [f"after {stop}: no successful process read, so the end of its ssh.exe is not proven ({got})"]
    out = []
    if got.get("owned_left") != []:
        out.append(f"after {stop}: owned ssh.exe still run: {got.get('owned_left')}")
    if got.get("observed_left") != []:
        out.append(f"after {stop}: the ssh.exe observed right before it still runs: {got.get('observed_left')}")
    return out


def _s7_panic_exit(got) -> list:
    if not (isinstance(got, dict) and got.get("exited")):
        return [f"Panic: the server did not end by itself ({got})"]
    return [] if got.get("rc") == 99 else [f"Panic: the server ended, not with Panic's exit code 99 ({got})"]


def _s7_revoke(ev: dict) -> list:
    out = []
    revoke = ev.get("revoke")
    if not (isinstance(revoke, dict) and revoke.get("status") == 200):
        out.append(f"Revoke: answered {str(revoke)[:300]}, not 200")
    if ev.get("descriptor_removed") is not True:
        out.append(f"Revoke: the channel descriptor was not removed ({ev.get('descriptor_removed')})")
    return out + _s7_ended("Revoke", ev.get("after_revoke"))


def judge_s7(ev: dict, final: bool = True) -> list:
    """s7 problems, stage by stage from the record (R12: a failed process read passed as "none left", and Revoke's 503
    passed):
    - Quit: a consistent observation right before it (``_s7_observed``), the product's Quit finished by itself, then a
      successful strict read with no owned ssh.exe and none of the observed ones (PID and creation time);
    - Panic: the same observation, the server ended by itself with Panic's code 99, then the same read within 30 s;
    - the restart after Panic: a strict read with no owned ssh.exe (no SSH without the owner);
    - Revoke: answered 200, the channel descriptor gone, a strict read with no owned ssh.exe.
    A stage counts once its first record exists; ``final`` also fails a stage never reached."""
    stages = (("Quit", "before_quit", lambda: _s7_observed("Quit", ev.get("before_quit")) + (
                  [] if isinstance(ev.get("quit"), dict) and ev["quit"].get("graceful") is True
                  else [f"Quit: the product's Quit did not finish by itself ({ev.get('quit')})"])
                  + _s7_ended("Quit", ev.get("after_quit"))),
              ("Panic", "before_panic", lambda: _s7_observed("Panic", ev.get("before_panic"))
                  + _s7_panic_exit(ev.get("panic_exit")) + _s7_ended("Panic", ev.get("after_panic"))),
              ("the restart after Panic", "after_panic_restart",
               lambda: _s7_ended("the restart after Panic", ev.get("after_panic_restart"))),
              ("Revoke", "revoke", lambda: _s7_revoke(ev)))
    out = []
    for stop, first, judge in stages:
        if first not in ev:
            if final:
                out.append(f"{stop}: not reached")
            break
        out += judge()
    return out


S8_CHECK_INTERVAL = 15.0  # peer_ssh: an up holder checks its channel every 15 s
S8_BACKOFF_CAP = 60.0  # peer_ssh._wait_after_failure: a failed rise is retried after 1 s, doubling to at most 60 s
S8_PATIENCE = 15.0  # the stub's thinking time after a "channel down now" answer (side.py QualGate)
S8_DOOR_CAP = 600.0  # seconds a restarted Linux server may take until its letters door listens
S8_UNIT_DOOR_CAP = 1800.0  # R6: a new side.py imports the checkout, starts its stub, then the server, before the door
# Seconds after the previous door was seen listening at which a stop aimed at the boot comes (R5, and R6's unit
# restart): QUAL-12 measured about 16 s from the restarted door listening to the server ready (R4: door 17.0 s, ready
# 33.3 s after the stop), so run 8's gap (its third stop 17.8 s after the second restart's door listened), which
# rounds 12-13 used, lands after the boot (QUAL-12's R5: was_booting false, 7 s after ready).
# A stop that misses the boot is superseded and the next comes at once; the last attempt is judged whatever it lands in.
S8_BOOT_GAPS = (6.0, 0.0, 0.0)
S8_UNIT_ATTEMPTS = 3  # R6: lead-in restarts tried until the unit restart lands while the Linux server boots
S8_UNIT_TIMEOUT = 300.0  # the guest's own systemctl restart waits for the old side to stop (its TimeoutStopSec is 90 s)
# R6: in the guest, read the side's own /info and restart the whole unit only while it says its server boots and its
# door listens (this aims the restart; the stopped side's own receipt proves where it landed, ``judge_stop_receipt``);
# the guest clock before, right before the restart (``QUAL-R6-REQ``) and after, the restart's code and the /info read
# are printed for the record.
S8_UNIT_COMMAND = (
    "echo QUAL-R6-T0=$(date +%s.%N); curl -fsS --max-time 20 http://127.0.0.1:8799/info > /tmp/qual-r6-info.json; "
    "echo QUAL-R6-CURL-RC=$?; if grep -q '\"booting\": true' /tmp/qual-r6-info.json "
    "&& grep -q '\"listening\": true' /tmp/qual-r6-info.json; then echo QUAL-R6-REQ=$(date +%s.%N); "
    "sudo -n /usr/bin/systemctl restart qual-side.service; echo QUAL-R6-UNIT-RC=$?; "
    "else echo QUAL-R6-UNIT-SKIPPED; fi; "
    "echo QUAL-R6-T1=$(date +%s.%N); echo QUAL-R6-INFO-BEGIN; cat /tmp/qual-r6-info.json; echo; echo QUAL-R6-INFO-END")
S8_HOLD_TIMEOUT = 2400.0  # a held receiver round waits at most this long for the scenario's release
S8_WORK_TIMEOUT = 420.0  # x SLOW: the sender's wait for its result once the channel is back
# Round 16: an s8 exchange's own budget from its start, both directions at once (x SLOW; 960 s at --slow 4). QUAL-15 on
# the loaded TCG guest (RUN-15-ANALYSIS, section 2): a Linux sender's submit to its first model request up to 201 s, a
# letter's acceptance to the Linux receiver's first request 160-258 s, Windows steps 1-16 s; the Linux sender of L2W
# also needs its wake and final turns.
S8_EXCHANGE_BUDGET = 240.0
S8_RISE_RE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z) .*peer-ssh (\S+): \S+ -> up "
                        r"reason=\S* subreason=return_check_verified\b")
# H5 (round 15): once a step failed, the later steps still run, each with its own caps, but a step starts only while
# s8 has run less than this (wall clock, not stretched by --slow); one that cannot start is recorded as not attempted
# (NOT PROVEN). A run with no failed step never reads it.
S8_CONTINUE_BUDGET = 2700.0
S8_STEP_KINDS = {"R1": {"direction": "windows_to_linux", "work": {}}, "R2": {"direction": "linux_to_windows", "work": {}},
                 "R3": {"direction": "idle"}, "R4+R5": {"direction": "idle burst", "boot_stop_required": True},
                 "R6": {"direction": "idle unit", "unit_restart_required": True, "unit_attempts": []}}
S8_PERMISSION_KEYS = ("place_state", "peer", "remote_may_start", "code_check", "revoked_at", "remote_unknown_at")
S8_HOLD_RESUMABLE = "saved_work_hold"  # the only hold the harness resumes (a crashed server's running work)
UNKNOWN_SOURCE = "unknown-source:"  # scripts.UNKNOWN_SOURCE: a delivery id whose tool call or sleep_id was not read
# Server output lines kept per restart as evidence (never judged): the channel, its holder, ssh, the door, the link.
S8_LOG_RE = re.compile(r"peer_(?:ssh|win_ssh|channel|door|link)|channel|holder|ssh|door|link_unknown|rise|letter",
                       re.IGNORECASE)


def s8_bound() -> float:
    """Seconds after the restarted Linux door listens within which the Windows channel must be up and verified again:
    one full retry backoff, one check interval, and the TCG guest's SSH and CLI latency (30 s, stretched by --slow)."""
    return S8_BACKOFF_CAP + S8_CHECK_INTERVAL + 30.0 * SLOW


def s8_exchange_budget() -> float:
    """Round 16: seconds from an s8 exchange's start (``started_at``) by which both directions must have answered."""
    return S8_EXCHANGE_BUDGET * SLOW


def channel_back(lines, door, renewed, timeline=None, t_stop=None, broke=None, link=None) -> dict:
    """Round 16: when the channel came back after a Linux restart, from host records, each at or after ``door`` (the
    restarted door's earliest listening time): the first line of the Windows server's own log recording the link's
    verified rise (``peer-ssh <link>: <state> -> up ... subreason=return_check_verified``, its own UTC time), the
    first card read showing a new verified session (``renewed``, ``channel_renewed``), and, once the card had shown
    the drop (``broke``), its first read up and verified again (``s8_fresh_up``) in the watch's ``timeline`` (rows at
    ``t`` seconds after ``t_stop``). ``at`` is the earliest, ``None`` when none exists. A rise logged, or a card read,
    before the door could listen is no return to the restarted server and is not counted, nor is a line of another
    link than ``link`` when it is given; a card never seen leaving its verified state proves no return by being up."""
    out: dict = {"log_up_at": None, "log_line": None, "renewed_at": renewed, "card_up_at": None, "at": None}
    for line in lines or []:
        match = S8_RISE_RE.match(str(line))
        at = _epoch(match.group(1)) if match and (not link or match.group(2) == link) else None
        if _num(at) and _num(door) and at >= door:
            out.update(log_up_at=at, log_line=str(line)[:400])
            break
    if _num(broke) and _num(t_stop) and _num(door):
        for row in timeline or []:
            at = t_stop + row["t"] if isinstance(row, dict) and _num(row.get("t")) else None
            if _num(at) and at >= max(door, broke) and s8_fresh_up(row.get("win")):
                out["card_up_at"] = at
                break
    found = {source: t for source, t in (("win_log", out["log_up_at"]), ("card_renewed", renewed),
                                         ("card_up", out["card_up_at"])) if _num(t) and _num(door) and t >= door}
    out["source"] = min(found, key=found.get) if found else None
    out["at"] = found[out["source"]] if found else None
    return out


def s8_fresh_up(view) -> bool:
    """The Windows card shows a channel the product verified both ways: up, ``return_check_verified`` (the Linux door's
    call back over -R reached the Windows door), the remote code check confirmed, and no failed latest check."""
    return (isinstance(view, dict) and not view.get("unreadable") and view.get("state") == "up"
            and view.get("subreason") == "return_check_verified" and view.get("remote_code_check") == "confirmed"
            and not view.get("last_check"))


def s8_broken(view, before) -> bool:
    """The card left the verified state it had before the stop: not up, a failed latest check, another session, or a
    new ``since`` (it changes only when state, reason or subreason change). A card that cannot be read, carries no
    channel field or names no state proves nothing (R12: one read without the channel field was taken for the drop)."""
    if (not isinstance(view, dict) or view.get("unreadable") or view.get("no_channel") or not view.get("state")
            or not isinstance(before, dict)):
        return False
    if view.get("state") != "up" or view.get("last_check"):
        return True
    return any(before.get(key) and view.get(key) and view.get(key) != before.get(key) for key in ("session", "since"))


def judge_restart(r: dict, bound: float) -> list:
    """Problems of one Linux restart. Every restart needs the stop and its door seen listening again (``door_seen_at``,
    when that read was answered); ``door_listen_at`` is the earliest the door can have started listening (the start of
    the last read that saw it closed, else the stop), so no wait is ever measured short. A superseded restart (the
    first of a burst, a stop that missed the boot, an R6 lead-in) needs the next stop after its door was seen
    listening. A judged restart proves the channel's recovery by use, never by a card (R12: a stale card, or one read
    without the channel field, decided the return): no owner action on either side from the stop until the exchange
    starts, the restarted Linux server ready, then a fresh exchange both ways started once the door was seen listening
    and answered in both directions within ``bound`` of the door's earliest listening time (``judge_exchange``), and the
    Windows card up and verified at the end. Whether the card ever showed the drop (``broke_at``), and the sessions
    before and after, are facts: QUAL-12's R5 outage fell between two channel checks and the channel carried on.
    Round 15 (R13): a server restart whose stop did not confirm the old server's exit (``leftovers`` not an empty
    list) or whose start did not start (``start_async.started`` not ``True``) is ``NOT_PROVEN``: the exchange shows a
    working channel, not that this restart happened. Round 16 (QUAL-15: the channel was back 7-12 s after each door
    listened, while the slow guest's model turns, not the channel, ran the exchanges past ``door + bound``): when host
    records show the channel back within ``bound`` of the door's earliest listening time (``channel_back``: the
    Windows server's logged verified rise, the card's new verified session, or its verified read after a drop it
    showed) and the restarted server was ready within it too (``linux_up_at``; until round 15 the bound covered the
    readiness and the exchange), the exchange, still started once the door was seen listening, must answer both ways
    by its own deadline, ``started_at`` plus ``s8_exchange_budget()``; otherwise (an outage between two checks, a late
    readiness, an older record) the round-15 rule holds, both replies by ``door + bound``."""
    name = str(r.get("label") or "restart")
    out = []
    stop = r.get("stop") if isinstance(r.get("stop"), dict) else {}
    if stop.get("stopped") is not True:
        out.append(f"{name}: the Linux server was not stopped ({stop or r.get('restart_error') or 'no answer'})")
    if r.get("kind") != "unit":
        if stop.get("leftovers") != []:
            out.append(f"{NOT_PROVEN}{name}: the Linux server's stop did not confirm the old server's exit "
                       f"(leftovers {stop.get('leftovers')})")
        start = r.get("start_async") if isinstance(r.get("start_async"), dict) else {}
        if start.get("started") is not True:
            out.append(f"{NOT_PROVEN}{name}: the Linux server was not started again ({start or 'no answer'})")
    t_stop, door, seen = r.get("t_stop"), r.get("door_listen_at"), r.get("door_seen_at")
    if not _num(t_stop):
        out.append(f"{name}: no stop time")
    if not _num(door) or not _num(seen):
        out.append(f"{name}: the restarted Linux door was never seen listening")
        return out
    if r.get("superseded"):
        nxt = r.get("next_stop_at")
        if not _num(nxt) or nxt < seen:
            out.append(f"{name}: the next stop did not follow this door's listening ({nxt})")
        return out
    if r.get("owner_actions") != []:
        out.append(f"{name}: owner actions between the stop and the exchange, or none recorded: "
                   f"{r.get('owner_actions')}")
    if not _num(r.get("linux_up_at")):
        out.append(f"{name}: the restarted Linux server never became ready ({r.get('linux_up_error')})")
    ex = r.get("exchange")
    start = ex.get("started_at") if isinstance(ex, dict) else None
    back = r.get("channel_back")
    if not isinstance(back, dict):  # a record kept before round 16: the same reading from what it holds
        back = channel_back((r.get("win_log") or {}).get("matched"), door, r.get("renewed_at"), r.get("timeline"),
                            t_stop, r.get("broke_at"))
    ready, back_in_time = r.get("linux_up_at"), _num(back.get("at")) and back["at"] - door <= bound
    if _num(start) and back_in_time and _num(ready) and ready - door <= bound:
        out += judge_exchange(name, ex, seen, start + s8_exchange_budget())  # round 16: back and ready in time
    else:  # no return or readiness in time (an outage between two checks, an older record): the round-15 rule
        late = judge_exchange(name, ex, seen, door + bound)
        if any("after its deadline" in p for p in late):
            why = [] if back_in_time else [
                "host records show no return of the channel within it (" + (
                    f"{back.get('source')} {back['at'] - door:.0f} s after the door" if _num(back.get("at"))
                    else "none at or after the door") + ")"]
            if _num(ready) and ready - door > bound:
                why.append(f"the restarted Linux server was ready {ready - door:.0f} s after the door")
            out.append(f"{name}: both replies had to arrive within {bound:.0f} s of the door's listening (the round-15 "
                       f"rule): {'; '.join(why) or 'the exchange has no start time'}")
        out += late
    if not s8_fresh_up(r.get("card_after")):
        out.append(f"{name}: the Windows card was not up and verified after the exchange "
                   f"({_card(r.get('card_after'))})")
    return out


NOT_PROVEN = "NOT PROVEN: "  # a problem that leaves the claim unproven, never passed (the scenario's status says so)


class NotProven(AssertionError):
    """Every problem of a scenario is ``NOT_PROVEN``: the harness could not create the condition the claim needs."""


def problems_status(problems) -> str:
    """The status a list of problems gives (one s8 item, H5): PASS when none, NOT-PROVEN when every one is
    ``NOT_PROVEN``, else FAIL."""
    if not problems:
        return "PASS"
    return "NOT-PROVEN" if all(str(p).startswith(NOT_PROVEN) for p in problems) else "FAIL"


def _unit_attempts(attempts) -> str:
    """R6's unit-restart attempts in one line for a problem text."""
    if not isinstance(attempts, list) or not attempts:
        return "none"
    return "; ".join(f"{a.get('label')}: booting {a.get('booting_before')}, door listening "
                     f"{a.get('door_listening_before')}, unit rc {a.get('unit_rc')}, skipped {a.get('skipped')}, "
                     f"restarted {a.get('restarted')}" for a in attempts if isinstance(a, dict))[:900]


def judge_stop_receipt(label: str, r: dict) -> list:
    """R6's proof that the unit's stop landed in a boot (round 15, R13: the /info read before ``systemctl restart``
    said booting while the old server was ready by the time of the stop). The stopped side wrote it itself
    (``side.py`` ``signal_stop``, ``KillMode=mixed``): after the SIGTERM and before it stopped its server it read
    whether an asynchronous start was booting, whether its door listened and whether the server answered ready by the
    product's contract. The new side shows it (``/stop_receipt``). It counts only when it is the stopped side's (its
    PID is the one read before the restart), its signal is SIGTERM at a guest time between the restart's request and
    the command's end, its reads come after the signal in order, the side was booting (not up), the door listened,
    the server was not ready (``False``: unknown is not "not ready"), and the side's own stop then stopped that boot
    with no leftover. Anything else is ``NOT_PROVEN``."""
    read = r.get("stop_receipt") if isinstance(r.get("stop_receipt"), dict) else {}
    rec = read.get("previous_stop")
    stop = r.get("stop") if isinstance(r.get("stop"), dict) else {}
    if not isinstance(rec, dict) or rec.get("unreadable") or read.get("unreadable"):
        return [f"{NOT_PROVEN}{label}: the stopped side's stop receipt was not read "
                f"({str(read.get('unreadable') or rec)[:300]})"]
    out = []
    if not (_num(read.get("pid")) and read.get("pid") == r.get("side_pid_after")):
        out.append(f"{NOT_PROVEN}{label}: the receipt was not read from the new side ({read.get('pid')} vs "
                   f"{r.get('side_pid_after')})")
    if not (_num(rec.get("pid")) and rec.get("pid") == r.get("side_pid_before")):
        out.append(f"{NOT_PROVEN}{label}: the receipt is process {rec.get('pid')}'s, the restart stopped "
                   f"{r.get('side_pid_before')}")
    times = [stop.get("requested_at"), rec.get("signal_at"), rec.get("door_at"), rec.get("probed_at"),
             rec.get("stopped_at"), stop.get("after")]
    if not (all(_num(t) for t in times) and all(a <= b for a, b in zip(times, times[1:]))):
        out.append(f"{NOT_PROVEN}{label}: the receipt's times are not this restart's in order (requested, signal, door, "
                   f"readiness, stopped, command end: {times})")
    if rec.get("signal") != 15:
        out.append(f"{NOT_PROVEN}{label}: the receipt's signal is {rec.get('signal')}, not SIGTERM")
    if rec.get("side_booting") is not True or rec.get("side_up") is not False:
        out.append(f"{NOT_PROVEN}{label}: at the signal the side was not booting its server (booting "
                   f"{rec.get('side_booting')}, up {rec.get('side_up')})")
    door = rec.get("door") if isinstance(rec.get("door"), dict) else {}
    if door.get("listening") is not True:
        out.append(f"{NOT_PROVEN}{label}: the door was not seen listening after the signal ({door or rec.get('door')})")
    probe = rec.get("ready_probe") if isinstance(rec.get("ready_probe"), dict) else {}
    if probe.get("ready") is not False:
        out.append(f"{NOT_PROVEN}{label}: the server was {'ready' if probe.get('ready') else 'of unknown readiness'} "
                   f"after the signal ({probe or rec.get('ready_probe')})")
    own = rec.get("stop") if isinstance(rec.get("stop"), dict) else {}
    if own.get("stopped") is not True or own.get("was_booting") is not True or own.get("leftovers") != []:
        out.append(f"{NOT_PROVEN}{label}: the side's own stop did not end that boot cleanly ({own or 'not recorded'})")
    return out


def judge_unit(item: dict) -> list:
    """R6 (the QUAL-8 loss: the guest's systemd restarted the whole Linux side while its server booted): exactly one
    judged restart that is the Linux side's unit restart, answered rc 0, whose stop landed in a boot of the server
    with its door listening by the stopped side's own receipt (``judge_stop_receipt``; the /info read in the guest
    right before ``systemctl restart`` only aims the restart), after which the Linux side is another process; and the
    Windows side and its server are the same processes before and after. The judged restart itself passes
    ``judge_restart`` like every other. A unit restart the harness could not make or prove (every attempt found the
    boot over, the command failed, the side kept its process, the receipt is missing or does not show the boot)
    leaves the claim ``NOT_PROVEN``; a Windows process that changed is a failure."""
    label = str(item.get("label") or "R6")
    units = [r for r in item.get("restarts") or [] if r.get("kind") == "unit"]
    attempts = _unit_attempts(item.get("unit_attempts"))
    if len(units) != 1 or units[0].get("superseded"):
        return [f"{NOT_PROVEN}{label}: no whole-side stop of the Linux unit landed in a boot of its server "
                f"({len(units)} unit restarts; attempts: {attempts})"]
    r = units[0]
    stop = r.get("stop") if isinstance(r.get("stop"), dict) else {}
    out = []
    if stop.get("unit_rc") != 0:
        out.append(f"{NOT_PROVEN}{label}: systemctl restart qual-side.service answered rc {stop.get('unit_rc')}: "
                   f"{str(stop.get('output'))[:300]!r}")
    out += judge_stop_receipt(label, r)
    before, after = r.get("side_pid_before"), r.get("side_pid_after")
    if not (_num(before) and _num(after) and before != after):
        out.append(f"{NOT_PROVEN}{label}: the Linux side is not shown to be a new process after the unit restart "
                   f"({before} -> {after})")
    wb, wa = item.get("windows_before"), item.get("windows_after")
    if not (isinstance(wb, dict) and isinstance(wa, dict) and _num(wb.get("pid")) and _num(wb.get("server_pid"))
            and wb.get("pid") == wa.get("pid") and wb.get("server_pid") == wa.get("server_pid")):
        out.append(f"{label}: the Windows side did not keep running through the unit restart: {wb} -> {wa}")
    return out


def boot_landed(r) -> bool:
    """A stop that landed while the Linux server booted with its letters door listening: the side's stop answer says
    it stopped a boot (``was_booting``, the server not ready), and its /info read right before the stop
    (``pre_stop``) showed the door listening and the server booting."""
    stop = r.get("stop") if isinstance(r, dict) and isinstance(r.get("stop"), dict) else {}
    pre = r.get("pre_stop") if isinstance(r, dict) and isinstance(r.get("pre_stop"), dict) else {}
    return stop.get("was_booting") is True and pre.get("door_listening") is True and pre.get("booting") is True


def parse_unit_output(text) -> dict:
    """R6's in-guest command output (``S8_UNIT_COMMAND``) as facts: the guest clock before (``at``), right before the
    restart (``requested_at``) and after (``after``), curl's and the unit restart's exit codes, whether the restart
    was skipped (the side's own /info did not show its server booting with the door listening), and from that /info
    read ``booting_before``, ``up_before``, ``door_listening_before`` (``door_sock.listening``), ``side_pid`` (the side
    process), ``stdio_size`` and ``last_boot``. A missing or unparsed piece is ``None``, so ``judge_unit`` fails
    closed on it."""
    text = str(text or "").replace("\r\n", "\n")

    def field(key: str, cast):
        got = re.search(rf"^{key}=(\S+)[ \t]*$", text, re.MULTILINE)
        if not got:
            return None
        try:
            return cast(got[1])
        except ValueError:
            return None

    out = {"at": field("QUAL-R6-T0", float), "requested_at": field("QUAL-R6-REQ", float),
           "after": field("QUAL-R6-T1", float),
           "curl_rc": field("QUAL-R6-CURL-RC", int), "unit_rc": field("QUAL-R6-UNIT-RC", int),
           "skipped": bool(re.search(r"^QUAL-R6-UNIT-SKIPPED[ \t]*$", text, re.MULTILINE))}
    info = None
    block = re.search(r"^QUAL-R6-INFO-BEGIN\n(.*?)^QUAL-R6-INFO-END[ \t]*$", text, re.MULTILINE | re.DOTALL)
    if block:
        try:
            info = json.loads(block[1].strip() or "null")
        except ValueError:
            info = None
    info = info if isinstance(info, dict) else {}
    door = info.get("door_sock") if isinstance(info.get("door_sock"), dict) else {}

    def flag(value):
        return value if isinstance(value, bool) else None

    out.update(booting_before=flag(info.get("booting")), up_before=flag(info.get("up")),
               door_listening_before=flag(door.get("listening")),
               side_pid=info.get("pid") if _num(info.get("pid")) else None,
               stdio_size=info.get("stdio_size") if _num(info.get("stdio_size")) else None,
               last_boot=info.get("last_boot") if isinstance(info.get("last_boot"), dict) else None,
               info_read=bool(info))
    return out


def judge_item(item: dict, bound: float) -> list:
    """Problems of one s8 item: its restarts; for the burst, that its judged stop landed while the Linux server booted
    with its door listening (``boot_landed``; else ``NOT_PROVEN``); for R6, ``judge_unit``; and for work in flight
    that the restart landed inside accepted work and that the work was done and delivered exactly once: one receiver
    task (the same id before and after) accepted once by the receiver's own log, under the accepted run's letter id
    (``judge_accepted``); the sender holds the receiver's whole text for its accepted run (``judge_result``); over
    every request of the sender's conversation the result was delivered once, counted by source (the tool call id, or
    a wait notice's ``sleep_id``; R13: two notices with one text counted once), and one run id was shown, the accepted
    one (R12: only the last request was read); a held round released, not expired; only ``saved_work_hold`` resumed,
    every Resume answered, and the hold it released is the server's own ``budget_hold_selected`` row written by that
    POST, never the GET before it (R13). H5 (round 15): a step that ended in an error or left the channel unverified
    fails; one that could not start after an earlier step failed (``not_attempted``) is ``NOT_PROVEN``."""
    label = str(item.get("label") or "item")
    restarts = item.get("restarts") if isinstance(item.get("restarts"), list) else []
    if not restarts and item.get("not_attempted"):  # H5: after an earlier failure; recorded, never skipped
        return [f"{NOT_PROVEN}{label}: not attempted: {str(item['not_attempted'])[:600]}"]
    out = [] if restarts else [f"{label}: no restart recorded"]
    if item.get("step_error"):
        out.append(f"{label}: the step ended in an error: {str(item['step_error'])[:600]}")
    if item.get("channel_after"):
        out.append(f"{label}: the channel was not verified up after the step: {str(item['channel_after'])[:300]}")
    for r in restarts:
        out += judge_restart(r, bound)
    if item.get("boot_stop_required"):
        judged = [r for r in restarts if not r.get("superseded")]
        landed = [boot_landed(r) for r in judged]
        if landed != [True]:
            def fact(r: dict) -> dict:
                stop = r.get("stop") if isinstance(r.get("stop"), dict) else {}
                pre = r.get("pre_stop") if isinstance(r.get("pre_stop"), dict) else {}
                return {"was_booting": stop.get("was_booting"), "booting": pre.get("booting"),
                        "door_listening": pre.get("door_listening")}

            facts = [fact(r) for r in judged]
            out.append(f"{NOT_PROVEN}{label}: no judged stop landed while the Linux server booted with its door "
                       f"listening (judged stops: {facts}; stops that missed the boot: "
                       f"{sum(1 for r in restarts if r.get('missed_boot'))})")
    if item.get("unit_restart_required"):
        out += judge_unit(item)
    if "work" not in item:
        return out
    work = item.get("work") if isinstance(item.get("work"), dict) else {}
    hold = ((work.get("gate_at_stop") or {}).get("hold") or {}) if isinstance(work.get("gate_at_stop"), dict) else {}
    if not (hold.get("arrived") is True and hold.get("released") is False and hold.get("tag") == work.get("letter_tag")):
        out.append(f"{label}: the receiver's first round was not held when the Linux side stopped, so the restart is "
                   f"not proven to land inside accepted work ({hold or 'no gate facts'})")
    status = str(work.get("sender_status_at_stop") or "?")
    if status in ENDED or status.startswith("?"):
        out.append(f"{label}: the sender's task was not running when the Linux side stopped ({status})")
    after_gate = work.get("gate_after") if isinstance(work.get("gate_after"), dict) else {}
    if (after_gate.get("hold") or {}).get("timed_out") is not False:
        out.append(f"{label}: the held round expired before its release, or its release was not recorded "
                   f"({after_gate.get('hold')})")
    before, after = work.get("receiver_tasks_before"), work.get("receiver_tasks_after")
    if not isinstance(before, list) or len(before) != 1:
        out.append(f"{label}: expected one receiver task before the restart, saw {before}")
    if not isinstance(after, list) or len(after) != 1:
        out.append(f"{label}: expected one receiver task after the work (a second is a re-acceptance), saw {after}")
    elif isinstance(before, list) and len(before) == 1 and after[0].get("id") != before[0].get("id"):
        out.append(f"{label}: the receiver's task changed across the restart: {before[0]} -> {after[0]}")
    if work.get("sender_status") != "completed":
        out.append(f"{label}: the sender's task ended {work.get('sender_status')}: {str(work.get('sender_final'))[:300]!r}")
    if f"{work.get('final_tag')}: {work.get('marker')}" not in str(work.get("sender_final") or ""):
        out.append(f"{label}: the sender's final does not carry the result: {str(work.get('sender_final'))[:300]!r}")
    out += judge_result(label, work)
    out += judge_accepted(label, work.get("accepted"), work.get("receiver_tasks_after"), work.get("run"))
    if work.get("delivered") != 1:
        out.append(f"{label}: the result reached the sender's conversation {work.get('delivered')} times over its "
                   f"requests, not once")
    unknown = [i for i in work.get("delivery_ids") or [] if str(i).startswith(UNKNOWN_SOURCE)]
    if unknown:
        out.append(f"{NOT_PROVEN}{label}: deliveries whose source (tool call or wait notice sleep_id) was not read, so "
                   f"one delivery cannot be told from two: {unknown}")
    runs = work.get("runs")
    if not isinstance(runs, list) or len(runs) != 1:
        out.append(f"{label}: the sender's conversation was shown runs {runs} over its requests, not exactly one")
    elif runs[0] != work.get("run"):
        out.append(f"{label}: the run shown to the sender ({runs[0]}) is not its accepted run ({work.get('run')})")
    saved = work.get("saved") if isinstance(work.get("saved"), dict) else {}
    if saved.get("foreign_holds"):
        out.append(f"{label}: the restart left work held for another reason than {S8_HOLD_RESUMABLE}, which the "
                   f"harness does not resume: {saved['foreign_holds']}")
    resumed = work.get("resumed")
    if not isinstance(resumed, list):
        out.append(f"{label}: the saved work's Resume was not recorded")
    for res in resumed or []:
        if res.get("hold_reason") != S8_HOLD_RESUMABLE:
            out.append(f"{label}: the harness resumed task {res.get('task_id')} held for {res.get('hold_reason')}")
        if res.get("status") != 200 or (res.get("body") or {}).get("ok") is not True:
            out.append(f"{label}: Resume of the saved task {res.get('task_id')} answered {res.get('status')}: "
                       f"{str(res.get('body'))[:300]}")
        released = res.get("released")
        if not (isinstance(released, list) and len(released) == 1 and isinstance(released[0], dict)
                and released[0].get("task_id") == res.get("task_id")
                and released[0].get("hold_reason") == S8_HOLD_RESUMABLE):
            out.append(f"{label}: the Resume of task {res.get('task_id')} is not shown to release a "
                       f"{S8_HOLD_RESUMABLE}: the server's budget_hold_selected rows it wrote are {released} "
                       f"({res.get('events_error') or 'read before and after the POST'})")
    return out


def permissions_known(side) -> bool:
    """One side's permission reading names the place's own ``peer`` permissions (``/api/places`` carries them on the
    place record, ``place_projection``: ``{"mine": bool, "may_start": bool}``); R12: the harness read ``link.peer``,
    which does not exist, so a flip of ``may_start`` read as ``None`` five times and passed."""
    peer = side.get("peer") if isinstance(side, dict) else None
    return (isinstance(peer, dict) and isinstance(peer.get("mine"), bool) and isinstance(peer.get("may_start"), bool)
            and not side.get("unreadable"))


def permissions_changed(value: dict, first) -> bool:
    """Whether reading ``value`` differs from the ``first`` one; ``remote_may_start`` is compared only where both
    readings know it (an unknown one is ``NOT_PROVEN`` in ``judge_s8``, never equal and never a change)."""
    if not isinstance(first, dict):
        return True
    for side in ("windows", "linux"):
        a = value.get(side) if isinstance(value.get(side), dict) else {}
        b = first.get(side) if isinstance(first.get(side), dict) else {}
        for key in set(a) | set(b):
            if key == "remote_may_start" and not (isinstance(a.get(key), bool) and isinstance(b.get(key), bool)):
                continue
            if a.get(key) != b.get(key):
                return True
    return False


def judge_s8(ev: dict, bound: float) -> list:
    """s8 problems: at least three judged restarts, work in flight in each direction, the burst and the whole-side
    stop during a boot (R6), permissions known and the same at every reading, every item clean, no early stop.
    Fail-closed throughout; a condition the harness could not create is ``NOT_PROVEN``."""
    out = []
    items = ev.get("items") if isinstance(ev.get("items"), list) else []
    judged = [r for item in items for r in (item.get("restarts") or []) if not r.get("superseded")]
    if len(judged) < 3:
        out.append(f"{len(judged)} judged restarts; at least three are required")
    flights = {item.get("direction") for item in items if "work" in item}
    for direction in ("windows_to_linux", "linux_to_windows"):
        if direction not in flights:
            out.append(f"no restart with {direction} work in flight")
    if not any(item.get("boot_stop_required") for item in items):
        out.append("no burst whose judged stop must land in a boot of the Linux server")
    if not any(item.get("unit_restart_required") for item in items):
        out.append("no whole-side stop of the Linux unit during a boot (R6)")
    readings = ev.get("permissions") if isinstance(ev.get("permissions"), list) else []
    if len(readings) < 2:
        out.append(f"permissions were not read before and after the restarts ({len(readings)} readings)")
    else:
        first = readings[0].get("value")
        for reading in readings:
            value = reading.get("value")
            bad = (not isinstance(value, dict) or set(value) != {"windows", "linux"}
                   or not all(permissions_known(v) for v in value.values()))
            if bad or permissions_changed(value, first):
                out.append(f"permissions at '{reading.get('when')}' differ from before or are unknown: {value} "
                           f"(before: {first})")
            elif any(not isinstance(v.get("remote_may_start"), bool) for v in value.values()):
                # R13: six unknown readings of the peer's own permission passed; unknown is never "unchanged"
                remote = {k: v.get("remote_may_start") for k, v in value.items()}
                out.append(f"{NOT_PROVEN}permissions at '{reading.get('when')}': the link's remote_may_start is "
                           f"unknown ({remote})")
    for item in items:
        out += judge_item(item, bound)
    if ev.get("aborted"):
        out.append(f"the scenario stopped early: {ev['aborted']}")
    return out


class Run:
    def __init__(self, win: Ctl, lin: Ctl, out: pathlib.Path) -> None:
        self.win, self.lin, self.out = win, lin, out
        self.report: dict = {"schema": "windows-peer-qual/2", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "slow": SLOW, "disclosures": DISCLOSURES, "scenarios": {}}
        self.link_id = ""
        self.link_ok = False  # s1 passed: link_id alone may name a link whose introduction failed
        self.place_win = self.place_lin = ""
        self.foreign: dict[int, str] = {}  # harness-started ssh.exe PIDs that the product must leave alone

    def owned(self) -> list:
        return owned_ssh(self.link16, exclude=self.foreign)

    @staticmethod
    def until(pred, timeout: float, step: float = 0.5, label: str = "condition"):
        """This module's ``until`` for negatives.py: run as ``__main__``, so ``import coordinator`` there would load a
        second copy whose SLOW stays 1.0."""
        return until(pred, timeout, step=step, label=label)

    def foreign_alive(self, procs: dict, after: str) -> None:
        dead = {self.foreign[pid]: proc.returncode for pid, proc in procs.items() if proc.poll() is not None}
        assert not dead, f"{after} ended a foreign ssh.exe (harness-started, not the product's): {dead}"

    # -- bookkeeping -------------------------------------------------------------------------
    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "report.json").write_text(json.dumps(self.report, indent=2, default=str), encoding="utf-8")

    def scenario(self, name: str, fn, *, needs_link: bool = True) -> None:
        rec: dict = {"status": "RUNNING", "evidence": {}}
        self.report["scenarios"][name] = rec
        started = time.monotonic()
        marks = self._call_counts()
        if needs_link and not self.link_ok:
            rec.update(status="BLOCKED", reason="no confirmed link (s1 failed)")
        else:
            if needs_link:
                rec["channel_at_start"] = self._channel_note()
            rec["quiesce_before"] = self._quiesce(f"before {name}")  # round 16: no old task meets these scripts
            try:
                fn(rec["evidence"])
                rec["status"] = "PASS"
            except NotProven as exc:  # the harness could not create the condition: never a PASS, never the product's
                rec.update(status="NOT-PROVEN", reason=str(exc)[:4000])
            except AssertionError as exc:
                rec.update(status="FAIL", reason=str(exc)[:4000])
            except Exception as exc:
                rec.update(status="FAIL", reason=f"{type(exc).__name__}: {exc}"[:4000], trace=traceback.format_exc()[-4000:])
            if rec["status"] != "PASS" and self.link_id:
                rec["channel_at_end"] = self._channel_note()
        rec["seconds"] = round(time.monotonic() - started, 1)
        rec["transcript"], restarted = self._save_transcript(name, marks)
        if restarted:
            rec["side_restarted"] = restarted
        print(f"[{rec['status']}] {name} ({rec['seconds']}s) {rec.get('reason', '')[:300]}"
              + (f" side process restarted: {restarted}" if restarted else ""), flush=True)
        self.save()

    def _call_counts(self) -> dict:
        """Per side: the stub's call count and the side process's pid at the scenario's start."""
        counts = {}
        for side in (self.win, self.lin):
            try:
                info = side.info()
                counts[side.name] = (int(info.get("calls") or 0), info.get("pid"))
            except Exception:  # a stopped side has no count; its transcript starts at 0
                counts[side.name] = (0, None)
        return counts

    def _save_transcript(self, name: str, marks: dict) -> tuple:
        """Each side's stub calls during the scenario (texts cut to head+tail, tool names kept), beside the report:
        run 4's s2/s3/s5 failures were read from code because no model transcript was kept. A side whose process is
        not the one the scenario started with (run 7: the guest's systemd restarted ``qual-side.service`` during s6)
        has a new stub: its transcript starts at 0 and the restart is returned for the scenario record."""
        out: dict = {}
        restarted: dict = {}
        for side in (self.win, self.lin):
            since, pid = marks.get(side.name, (0, None))
            try:
                now_pid = side.info().get("pid")
            except Exception:
                now_pid = None
            if pid is not None and now_pid is not None and now_pid != pid:
                restarted[side.name] = {"pid_at_start": pid, "pid_at_end": now_pid}
                since = 0
            try:
                got = side.calls_since(since)
            except Exception as exc:
                out[side.name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            out[side.name] = {"count": got.get("count"), "tools": got.get("tools"),
                              "texts": [t if len(t) <= 8000 else f"{t[:3000]}\n[... {len(t) - 6000} chars ...]\n{t[-3000:]}"
                                        for t in got.get("texts") or []],
                              "recent": got.get("recent"),
                              **({"restarted": restarted[side.name]} if side.name in restarted else {})}
        path = self.out / "transcripts" / f"{name}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
        except OSError as exc:
            return f"unsaved: {exc}", restarted
        return str(path.relative_to(self.out)), restarted

    @property
    def link16(self) -> str:
        sys.path.insert(0, os.environ.get("QUAL_REPO", ""))
        from ouroboros import peer_channel

        return peer_channel.link_tag(self.link_id) if self.link_id else ""

    def peer_place(self, ctl: Ctl) -> dict:
        """This link's place on ``ctl``'s side (both sides share the link id; n2 may leave another linked place)."""
        rows = [row for row in ctl.api("GET", "/api/places")["places"] if row.get("connector") == "ouroboros"
                and (not self.link_id or (row.get("link") or {}).get("link_id") == self.link_id)]
        if not rows:
            raise LookupError(f"{ctl.name}: no linked-Ouroboros place for link {self.link_id or '(any)'}")
        return rows[0]

    def channel_up(self) -> bool:
        """The channel as the Windows Circles card shows it (``place.link.channel``). ``GET /api/peer-links/{id}`` is
        the pairing read and carries no channel (endpoint_index: "no place/channel materialization")."""
        return ((self.peer_place(self.win).get("link") or {}).get("channel") or {}).get("state") == "up"

    # -- S1 introduction ---------------------------------------------------------------------
    def s1_intro(self, ev: dict) -> None:
        """All from Windows: connect-ssh runs `ouroboros link invite --remote` on Linux over ssh.exe, opens the
        channel, accepts; the six digits match on both sides; confirm on Windows confirms both."""
        res = self.win.api("POST", "/api/peer-links/connect-ssh", {
            "ssh_alias": ALIAS, "may_start": True, "remote_may_start": True,
            "label": "Linux research", "own_label": "Windows laptop",
            "note": "Synthetic qualification pair; Windows and Linux may ask each other for work."})
        ev["connect"] = res
        link = res.get("link") or {}  # PeerConnectSshResponse: {link, remote_code, ssh_alias, code_check, ...}
        self.link_id = str(link.get("link_id") or "")
        assert self.link_id, f"connect-ssh answered without a link: {res}"
        lin_place = until(lambda: self.peer_place(self.lin), 60, label="Linux place for the link")
        ev["codes"] = {"windows": link.get("code"), "linux_read_over_ssh": res.get("remote_code"),
                       "linux_place": lin_place["link"].get("code")}
        assert len(str(link.get("code") or "")) == 6 and len(set(ev["codes"].values())) == 1, ev["codes"]
        # The Circles code sheet shows both codes, so its match confirms both computers (peer_intro.js match()).
        confirmed = self.win.api("POST", f"/api/peer-links/{self.link_id}/confirm", {"confirm_remote": True})
        ev["confirm"] = confirmed
        assert confirmed.get("code_check") == "confirmed" and confirmed.get("state") == "active", confirmed
        until(lambda: self.peer_place(self.lin)["link"].get("code_check") == "confirmed", 90, label="Linux confirmed")
        until(self.channel_up, 120, label="channel up")
        self.place_win = self.peer_place(self.win)["place_id"]
        self.place_lin = self.peer_place(self.lin)["place_id"]
        ev["descriptor"] = [n for n in self.win.info().get("state_peer", []) if n.startswith("l-")]
        assert ev["descriptor"], "the owner-only channel descriptor l-<link16>.json was not published"
        procs = self.owned()
        ev["ssh_exe"] = procs
        assert len(procs) == 1, f"expected exactly one owned ssh.exe for the link, saw {procs}"
        exe = str(procs[0].get("ExecutablePath") or "").lower()
        assert exe.endswith("\\system32\\openssh\\ssh.exe"), f"not System32 OpenSSH: {exe}"
        assert "-L" in procs[0]["CommandLine"] and "-R" in procs[0]["CommandLine"]
        main_port = int(self.win.info()["base_url"].rsplit(":", 1)[1].split("/")[0])
        assert f":{main_port}" not in procs[0]["CommandLine"].split("-R", 1)[1], "the -R target is the main port"
        self.link_ok = True  # only a fully introduced link carries the scenarios that need one
        # The product's own proof of the Linux -> Windows path: the Windows holder's channel check asks the Linux
        # door to call back over -R (observe_channel_return) and marks the card return_check_verified only when
        # that call reached this door (peer_ssh_manager._observe_channel; one check every 15 s). Run 4 had no
        # discriminating evidence for this direction: s4's 403s carry no body and refuse either way.
        ev["return_path"] = until(lambda: self._channel_view() if self._channel_view().get("subreason") ==
                                  "return_check_verified" else None, 120, label="return_check_verified on the card")

    def _channel_view(self) -> dict:
        return dict((self.peer_place(self.win).get("link") or {}).get("channel") or {})

    def _channel_note(self) -> dict:
        """The Windows channel as the Circles card shows it (state, reason, subreason, detail, next retry), for the
        scenario record: in run 8 it was down when n1 started and stayed down through n3's 16-minute wait, after the
        guest's systemd had restarted the Linux side five times, and nothing recorded why."""
        try:
            return self._channel_view()
        except Exception as exc:  # evidence only
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:300]}

    # -- S2 work both ways -------------------------------------------------------------------
    def _work(self, sender: Ctl, receiver: Ctl, sender_place: str, tag: str, read_path: str) -> dict:
        letter = f"Read the synthetic file, ask me which bucket, then return the full report. [{tag}-LETTER]"
        question, answer = f"Which bucket? [{tag}-Q]", f"{tag}-ANSWER bucket alpha"
        marker, final = f"{tag}-RESULT-100K", f"{tag}-FINAL"
        sender.route((f"[{tag}-ASSIGN]", "assign", dict(place_id=sender_place, letter=letter, answer=answer,
                                                         expect=marker, final=final)))
        receiver.route((f"[{tag}-LETTER]", "ask_then_result", dict(question=question, answer=answer, marker=marker,
                                                                    size=S2_SIZE, read_path=read_path)))
        before = receiver.calls_since(0)["count"]
        out = sender.run_task(f"Ask the other Ouroboros for the {tag} report. [{tag}-ASSIGN]", timeout=900)
        result = str((out.get("stored") or {}).get("result") or "")
        rtexts = "\n".join(receiver.calls_since(before)["texts"])
        leg = {"sender_task": out["task_id"], "sender_final": result[:700], "question_seen": question in rtexts,
               "answer_reached_receiver": answer in rtexts, "file_read_ok": "QUAL-FILE-CONTENT" in rtexts}
        # The sender's final (scripts.assign) names what the product reported (total_chars, complete, inline_chars),
        # how the sender came to hold the whole result (via=inline, or via=read_next: the bounded preview's staged
        # payload read whole and checked against the artifact's own SHA-256), and the length and SHA-256 of the
        # receiver's text it holds. Run 11 stopped at the preview, so only the product's counts were judged.
        # Round 14: also the accepted run and the run ids the read result and its payload name (``judge_result``).
        leg.update(final_facts(result))
        import scripts  # main() put qual/ on sys.path

        expected = scripts.large_text(marker, S2_SIZE)
        leg["expected_chars"] = len(expected)
        leg["expected_sha256"] = hashlib.sha256(expected.encode("utf-8")).hexdigest()
        assert out["row"].get("status") == "completed", out["row"]
        assert final in result and marker in result, result[:600]
        return leg

    def s2_work_both_ways(self, ev: dict) -> None:
        win_file = self.win.write("qual/windows-note.txt", "QUAL-FILE-CONTENT windows synthetic\n")["path"]
        lin_file = self.lin.write("qual/linux-note.txt", "QUAL-FILE-CONTENT linux synthetic\n")["path"]
        ev["windows_to_linux"] = self._work(self.win, self.lin, self.place_win, "W2L", lin_file)
        ev["linux_to_windows"] = self._work(self.lin, self.win, self.place_lin, "L2W", win_file)
        problems = [p for leg in ("windows_to_linux", "linux_to_windows") for p in judge_s2_leg(leg, ev[leg])]
        ev["problems"] = problems
        assert not problems, "; ".join(problems)

    # -- S3 receiver permissions & consciousness Off ----------------------------------------
    def s3_permissions_and_off(self, ev: dict) -> None:
        for receiver, sender, sender_place, own_place, tag in (
                (self.win, self.lin, self.place_lin, self.place_win, "S3W"),
                (self.lin, self.win, self.place_win, self.place_lin, "S3L")):
            receiver.api("POST", f"/api/places/{own_place}", {"peer": {"mine": True, "may_start": False}})
            try:  # run 4 left the Windows place at may_start=False when this assertion failed
                tasks_before = len(receiver.api("GET", "/api/tasks").get("tasks", []))
                note = f"Synthetic note while consciousness is Off [{tag}-NOTE]"
                sender.route((f"[{tag}-SEND]", "send_note", dict(place_id=sender_place, text=note, final=f"{tag}-SENT")),
                             (f"[{tag}]", "assign", dict(place_id=sender_place, letter=f"Start work [{tag}-LETTER]",
                                                         answer=f"{tag}-ANSWER", expect=f"{tag}-EXPECT-NEVER",
                                                         final=f"{tag}-REFUSED")))
                out = sender.run_task(f"Ask for work that must be refused [{tag}]", timeout=300)
                text = str((out.get("stored") or {}).get("result") or "")
                ev[f"{tag}_refusal"] = text[:400]
                assert f"{tag}-REFUSED: refused peer_may_not_start" in text, text[:400]
                assert len(receiver.api("GET", "/api/tasks").get("tasks", [])) == tasks_before, "a task was created"
                assert receiver.api("GET", "/api/state").get("bg_consciousness_enabled") is False
                calls = receiver.calls_since(0)["count"]
                sent = sender.run_task(f"Send a note [{tag}-SEND]", timeout=300)
                ev[f"{tag}_note"] = str((sent.get("stored") or {}).get("result") or "")[:300]
                assert f"{tag}-SENT: msg-" in ev[f"{tag}_note"], ev[f"{tag}_note"]
                until(lambda: note in json.dumps(receiver.api("GET", "/api/places/" + own_place + "/rooms")) or
                      self._room_has(receiver, own_place, note), 90, label=f"{tag} note saved")
                assert receiver.calls_since(0)["count"] == calls, "consciousness Off woke a model turn"
            finally:
                receiver.api("POST", f"/api/places/{own_place}", {"peer": {"mine": True, "may_start": True}})

    @staticmethod
    def _task_status(ctl: Ctl, task_id: str) -> str:
        """The task's status as the side's task list shows it (evidence only; '?' when unreadable)."""
        try:
            for row in ctl.api("GET", "/api/tasks").get("tasks", []):
                if task_id in json.dumps(row):
                    return str(row.get("status") or "?")
        except Exception as exc:
            return f"? ({type(exc).__name__})"
        return "? (not listed)"

    def _room_has(self, ctl: Ctl, place_id: str, text: str) -> bool:
        for room in ctl.api("GET", f"/api/places/{place_id}/rooms").get("rooms", []):
            hist = ctl.api("GET", f"/api/chat/history?chat_id={room['room_chat_id']}").get("messages", [])
            if any(text in str(m.get("text") or "") for m in hist):
                return True
        return False

    # -- S4 owner Web UI isolation -----------------------------------------------------------
    def s4_owner_ui_isolation(self, ev: dict) -> None:
        win_info, lin_info = self.win.info(), self.lin.info()
        p1 = None
        for name in win_info.get("state_peer", []):
            if name.startswith("l-"):
                raw = json.loads(pathlib.Path(win_info["data_dir"], "state", "peer", name).read_text(encoding="utf-8"))
                p1 = int(raw["port"])
        assert p1, "no Windows channel descriptor"
        results = {}
        for path in ("/api/state", "/api/settings", "/ws"):
            results[f"win->-L {path}"] = self.win.door_probe(port=p1, path=path, headers={"Host": "peer.localhost"})
        r_glob = f"{lin_info['door_dir']}/r-{self.link16}-*.sock"
        for path in ("/api/state", "/api/settings", "/ws"):
            results[f"linux->-R {path}"] = self.lin.door_probe(unix_glob=r_glob, path=path,
                                                               headers={"Host": "peer.localhost"})
        # The body names the door's reason (403 peer_route_forbidden + why); run 4 kept only the status line.
        ev["probes"] = {k: [v.get("status_line") or v.get("error"), v.get("target"), str(v.get("raw") or "")[-600:]]
                        for k, v in results.items()}
        for key, val in results.items():
            line = str(val.get("status_line") or "")
            assert val.get("target"), f"{key}: no channel end to probe ({val.get('error')})"
            assert not line.startswith(("HTTP/1.1 200", "HTTP/1.1 101")), f"{key}: {line}"
        # The -L end is not a sender's verified transport here: the probe proves only that the PEER's door
        # refuses owner routes. Pre-first-byte proof of the -L owner is n1's squatter check.

    # -- S5 Pause + Stop + Reconnect -----------------------------------------------------------
    def s5_pause_stop_reconnect(self, ev: dict) -> None:
        # Run 4: expect="never" matched the system prompt, so the sender finished right after delegating, and the
        # later note script took over the sender's own turns. Unique markers, and one script per task by its tag.
        # Run 5: the sender holds the question (answer=""), so the accepted work keeps waiting on it until Stop.
        self.win.route(("[S5-NOTE]", "send_note", dict(place_id=self.place_win, text="must not pass [S5-PAUSED]",
                                                       final="S5-NOTE")),
                       ("[S5]", "assign", dict(place_id=self.place_win, letter="Long synthetic work [S5-LETTER]",
                                               answer="", expect="S5-EXPECT-NEVER-PRODUCED",
                                               final="S5-FINAL")), repeat=300)
        self.lin.route(("[S5-LETTER]", "ask_and_hold", dict(question="S5 waiting question")), repeat=300)
        self.expect_active("before S5")
        before = self.win.calls_since(0)["count"]
        task_id = self.win.submit("Start long work on Linux [S5]")
        try:
            until(lambda: any("S5 waiting question" in t for t in self.win.calls_since(before)["texts"]), 300,
                  label="Linux asked (work accepted)")
            paused = self.win.api_status("POST", f"/api/places/{self.place_win}", {"state": "paused"})
            ev["pause"] = paused.get("status")
            assert paused.get("status") == 200, paused
            note = self.win.run_task("Send a note while paused [S5-NOTE]", timeout=300)
            ev["note_while_paused"] = str((note.get("stored") or {}).get("result") or "")[:300]
            # The paused place is the sender's own: the product refuses before anything leaves (gateways/peer.py,
            # place_paused, nothing sent). link_paused is the receiver's code when ITS place is paused.
            assert "S5-NOTE: refused place_paused" in ev["note_while_paused"], ev["note_while_paused"]
            ev["sender_row_before_stop"] = self._task_status(self.win, task_id)
            assert not self._room_has(self.lin, self.place_lin, "must not pass [S5-PAUSED]"), "a paused letter arrived"
            cancel = self.win.api_status("POST", f"/api/tasks/{task_id}/cancel", {"cascade": True})
            ev["stop"] = cancel.get("status")
            lin_tasks = lambda: [t for t in self.lin.api("GET", "/api/tasks").get("tasks", [])  # noqa: E731
                                 if "S5" in json.dumps(t)]
            until(lambda: lin_tasks() and all(str(t.get("status")) in ("cancelled", "canceled") for t in lin_tasks()),
                  180, label="the Linux work reads back cancelled (Stop during Pause)")
            ev["linux_rows"] = lin_tasks()
            # Reconnect while Paused: drop the channel, then reconnect; the place stays Paused.
            for proc in self.owned():
                subprocess.run(["taskkill", "/F", "/PID", str(proc["ProcessId"])], capture_output=True)
            rec = self.win.api_status("POST", f"/api/peer-links/{self.link_id}/reconnect", {})
            ev["reconnect"] = rec.get("status")
            until(self.channel_up, 180, label="channel up after Reconnect while Paused")
            assert self.peer_place(self.win).get("state") == "paused", "Reconnect un-paused the place"
        finally:
            # Run 5 left the place Paused when the note assertion failed; s6 and n1 then failed on it.
            ev["restore"] = self._restore_active(self.win, self.place_win, task_id)

    QUIESCE_WAIT = 60.0  # x SLOW: the longest the harness waits for its cancelled tasks to be terminal
    HARNESS_TASK_RE = re.compile(r"Synthetic|\[[SN]\d[A-Z0-9]*(?:-[A-Z0-9]+)*\]")  # its texts and tags: [S6X-W2L-ASSIGN]

    @classmethod
    def _live_tasks(cls, ctl: Ctl) -> list:
        """``[{id, status, title}]`` of the harness's tasks on ``ctl`` that are not terminal: every row of the side's
        task list (``limit=0``: all rows, not the newest 50) that names a scenario tag (``[S6X-W2L-ASSIGN]``,
        ``[N1D-0]``) or the harness's synthetic text, or is a received letter's task (``letter-``)."""
        rows = []
        for row in ctl.api("GET", "/api/tasks?limit=0").get("tasks", []):
            task_id, status = str(row.get("task_id") or row.get("id") or ""), str(row.get("status") or "")
            if task_id and status not in ENDED + ("rejected_duplicate",) and (
                    task_id.startswith("letter-") or cls.HARNESS_TASK_RE.search(json.dumps(row))):
                rows.append({"id": task_id, "status": status,
                             "title": str(row.get("title") or row.get("description") or "")[:120]})
        return rows

    def _quiesce(self, label: str) -> dict:
        """Round 16 (QUAL-15: s6's exchange chains and stale receivers lived on into s8, and a late first turn of R1's
        exchange receiver met R2's scripts): before a scenario or an s8 step sets its scripts, every harness task still
        live on either side (``_live_tasks``) is cancelled with its children (``cascade``), and both sides are read
        until each is terminal, at most ``QUIESCE_WAIT x slow``. Facts, never judged and never raised: per side what
        was live, the cancel answers and what was still live at the end."""
        out: dict = {"label": label}
        try:  # never raised: a quiesce that fails is recorded and the scenario goes on
            out["at"] = time.time()
            ids: dict = {}
            for ctl in (self.win, self.lin):
                try:
                    rows = self._live_tasks(ctl)
                except Exception as exc:  # facts only
                    out[f"{ctl.name}_error"] = f"{type(exc).__name__}: {exc}"[:300]
                    continue
                out[f"{ctl.name}_live"], answers = rows, {}
                for row in rows:
                    try:
                        answers[row["id"]] = ctl.api_status("POST", f"/api/tasks/{row['id']}/cancel",
                                                            {"cascade": True}).get("status")
                    except Exception as exc:  # facts only
                        answers[row["id"]] = f"{type(exc).__name__}: {exc}"[:200]
                out[f"{ctl.name}_cancel"] = answers
                ids[ctl.name] = set(answers)

            def left() -> dict:
                still = {}
                for ctl in (self.win, self.lin):
                    if ids.get(ctl.name):
                        try:
                            rows = [row for row in self._live_tasks(ctl) if row["id"] in ids[ctl.name]]
                        except Exception as exc:  # unread: not shown terminal
                            rows = [f"unreadable: {type(exc).__name__}: {exc}"[:200]]
                        if rows:
                            still[ctl.name] = rows
                return still

            if any(ids.values()):
                try:
                    until(lambda: not left(), self.QUIESCE_WAIT, step=2.0,  # until() stretches it by --slow
                          label=f"{label}: the cancelled tasks terminal")
                except AssertionError as exc:
                    out["wait"] = str(exc)[:300]
                out["still_live"] = left()
            out["seconds"] = round(time.time() - out["at"], 1)
        except Exception as exc:  # facts only
            out["error"] = f"{type(exc).__name__}: {exc}"[:300]
        return out

    def _restore_active(self, ctl: Ctl, place_id: str, task_id: str = "") -> dict:
        """Put ``place_id`` back to Active and stop ``task_id`` if it still runs; facts, never an exception."""
        out: dict = {}
        if task_id:
            out["task"] = status = self._task_status(ctl, task_id)
            if status not in ENDED:
                try:
                    out["cancel"] = ctl.api_status("POST", f"/api/tasks/{task_id}/cancel", {"cascade": True}).get("status")
                except Exception as exc:  # evidence only
                    out["cancel"] = f"{type(exc).__name__}: {exc}"[:200]
        try:
            out["active"] = ctl.api_status("POST", f"/api/places/{place_id}", {"state": "active"}).get("status")
        except Exception as exc:  # evidence only
            out["active"] = f"{type(exc).__name__}: {exc}"[:200]
        return out

    def expect_active(self, when: str) -> None:
        """Both sides' places of this link are Active: a scenario that inherits a Paused place fails here, named."""
        states = {ctl.name: self.peer_place(ctl).get("state") for ctl in (self.win, self.lin)}
        assert all(state == "active" for state in states.values()), f"places not Active {when}: {states}"

    # -- fresh exchange both ways (s6, s8) ---------------------------------------------------------
    def _exchange_routes(self, tag: str) -> dict:
        """Per side, the routes of one fresh exchange ``tag``: the side asks the other for a small whole result
        (``assign``; a transient "channel down now" refusal is retried, as a model would after the stub's patience) and
        answers the other's letter with one (``plain_final``). Round 16 (QUAL-15): the letter's route comes first, so a
        turn whose own task names both tags answers the letter (``scripts.route`` takes the first route whose tag the
        own task names) and never delegates it back."""
        out = {}
        for ctl, place, mine, theirs in ((self.win, self.place_win, "W2L", "L2W"),
                                         (self.lin, self.place_lin, "L2W", "W2L")):
            out[ctl.name] = [
                (f"[{tag}-{theirs}-LETTER]", "plain_final", dict(final=exchange_text(f"{tag}-{theirs}"))),
                (f"[{tag}-{mine}-ASSIGN]", "assign", dict(
                    place_id=place, letter=f"Synthetic exchange [{tag}-{mine}-LETTER]", answer="",
                    expect=f"{tag}-{mine}-RESULT", final=f"{tag}-{mine}-FINAL", retry_transient=6))]
        return out

    def _register_exchange(self, tag: str) -> None:
        """Set both sides' scripts to the exchange's routes alone (a route call replaces a side's scripts)."""
        routes = self._exchange_routes(tag)
        self.win.route(*routes["windows"])
        self.lin.route(*routes["linux"])

    def _exchange(self, tag: str, deadline=None, budget=None) -> dict:
        """One fresh exchange both ways, the two directions at once: Windows asks Linux (``W2L``) and Linux asks
        Windows (``L2W``) for a small whole result over the current channel (routes from ``_exchange_routes``, set
        before). Per direction: the sender's task, ``sent_at`` (read before its submit), ``reply_at`` (read after its
        wait answered: the L2W wait starts after the W2L one, so its time is never early), how it ended, the facts of
        the text it holds (``final_facts``) and the expected length and SHA-256. The waits end at ``deadline`` (this
        machine's clock; at least 30 s more) or after ``EXCHANGE_TIMEOUT x slow``; ``judge_exchange`` decides. Round
        16 (QUAL-15 s8: a deadline counted from the door left 101-153 s from submit, and the loaded Linux guest took
        138-250 s from an L2W submit to the Windows receiver's start): with ``budget`` the deadline is ``started_at``
        (read before the first submit) plus ``budget``, the exchange's own; per direction ``submitted_at`` and, never
        judged, the observed latencies (``_leg_latency``)."""
        out: dict = {"tag": tag, "started_at": time.time()}
        if budget is not None:
            deadline, out["budget_s"] = out["started_at"] + budget, budget
        out["deadline"] = deadline
        started = []
        for direction, sender in (("W2L", self.win), ("L2W", self.lin)):
            leg: dict = {"sent_at": time.time()}
            out[direction] = leg
            try:
                leg["task_id"] = sender.submit(f"Ask the other Ouroboros for the {tag} {direction} exchange. "
                                               f"[{tag}-{direction}-ASSIGN]")
                leg["submitted_at"] = time.time()
                started.append((direction, sender, leg))
            except Exception as exc:  # recorded; judge_exchange fails the direction
                leg["error"] = f"submit: {type(exc).__name__}: {exc}"[:600]
        for direction, sender, leg in started:
            window = EXCHANGE_TIMEOUT * SLOW if deadline is None else max(30.0, deadline - time.time())
            leg["window_s"] = round(window, 1)
            try:
                got = sender.wait(leg["task_id"], window)
                leg["reply_at"] = time.time()
            except Exception as exc:  # recorded; judge_exchange fails the direction
                leg["error"] = f"wait: {type(exc).__name__}: {exc}"[:600]
                continue
            final = str((got.get("stored") or {}).get("result") or "")
            expected = exchange_text(f"{tag}-{direction}")
            leg.update(status=str((got.get("row") or {}).get("status") or ""), sender_final=final[:700],
                       expected_chars=len(expected),
                       expected_sha256=hashlib.sha256(expected.encode("utf-8")).hexdigest(), **final_facts(final))
        for direction, sender, leg in started:
            receiver = self.lin if sender is self.win else self.win
            leg["latency"] = self._leg_latency(tag, direction, sender, receiver, leg)
        return out

    def _leg_latency(self, tag: str, direction: str, sender: Ctl, receiver: Ctl, leg: dict) -> dict:
        """Round 16, facts never judged: the observed latencies of one exchange direction, in seconds after its
        ``sent_at`` on this machine's clock. ``submit_s`` (the sender side's submit answered), the sender's first and
        last scripted model request and the receiver's (each side's turn log, ``Ctl.turns``: the conversation whose own
        task names the direction's ASSIGN or LETTER tag, its times moved to this clock by the side's read offset), the
        receiver's acceptance row of the sender's own receipt run (``peer_letter_accepted``, its ``ts`` moved the same
        way) and ``reply_s``. A part that cannot be read keeps its error."""
        sent = leg.get("sent_at")
        out: dict = {}

        def rel(t, offset):
            return round(t - offset - sent, 1) if _num(t) and _num(offset) and _num(sent) else None

        for key, at in (("submit_s", leg.get("submitted_at")), ("reply_s", leg.get("reply_at"))):
            out[key] = rel(at, 0.0)
        run = ""
        for role, ctl, mark in (("sender", sender, f"[{tag}-{direction}-ASSIGN]"),
                                ("receiver", receiver, f"[{tag}-{direction}-LETTER]")):
            try:
                got = ctl.turns(mark)
            except Exception as exc:  # facts only
                out[role] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            convs, offset = got["conversations"], got["offset_s"]
            if role == "sender":
                run = next((c["receipt_run"] for c in convs if c.get("receipt_run")), "")
            out[role] = {"side": ctl.name, "conversations": len(convs),
                         "requests": sum(c.get("requests", 0) for c in convs),
                         "first_request_s": rel(min((c["first_at"] for c in convs), default=None), offset),
                         "last_request_s": rel(max((c["last_at"] for c in convs), default=None), offset),
                         "clock_offset_s": round(offset, 3), "read_s": round(got["read_s"], 3)}
        out["run"] = run
        try:
            rows = [row for row in receiver.events("peer_letter_accepted") if run and row.get("letter_id") == run]
            offset = (out.get("receiver") or {}).get("clock_offset_s")
            out["accepted_s"] = [rel(_epoch(row.get("ts")), offset) for row in rows]
        except Exception as exc:  # facts only
            out["accepted_s"] = f"{type(exc).__name__}: {exc}"[:300]
        return out

    @staticmethod
    def _accepted(receiver: Ctl, tasks) -> dict:
        """The receiver's own acceptance rows (``logs/events.jsonl``, ``peer_letter_accepted``) for its one task and for
        that task's letter id; ``{"error"}`` when the log cannot be read or the receiver does not list one task."""
        ids = [t.get("id") for t in tasks or [] if isinstance(t, dict)] if isinstance(tasks, list) else []
        if len(ids) != 1:
            return {"error": f"expected one receiver task, saw {tasks}"}
        try:
            rows = receiver.events("peer_letter_accepted")
        except Exception as exc:  # judged: unread rows fail
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}
        task_rows = [row for row in rows if isinstance(row, dict) and row.get("task_id") == ids[0]]
        letters = {row.get("letter_id") for row in task_rows if row.get("letter_id")}
        return {"task_rows": task_rows, "letter_rows": [row for row in rows if isinstance(row, dict)
                                                        and row.get("letter_id") in letters],
                "rows_read": len(rows)}

    # -- S6 drop without duplicate execution -----------------------------------------------------
    def s6_drop_without_duplicates(self, ev: dict) -> None:
        """Drop the channel right after the receiver accepted the letter: every owned ssh.exe is killed (taskkill) and
        its end confirmed by a strict process read (PID and creation time gone); then a new verified session must come
        up (another session id; R13: a new ``since`` or PID alone is not one) on an ssh.exe that is none of the killed
        ones, the sender must end with
        the receiver's whole text for its accepted run, the receiver must have accepted the letter once (one task, one
        acceptance row), and a fresh exchange both ways must cross the new session. ``judge_s6`` decides from the
        record (R12: s6 passed with nothing killed and the old card); unknown evidence fails."""
        marker = "S6-RESULT"
        exchange = self._exchange_routes("S6X")
        self.win.route(("[S6]", "assign", dict(place_id=self.place_win, letter="Synthetic once-only work [S6-LETTER]",
                                               answer="S6-ANSWER", expect=marker, final="S6-FINAL")),
                       *exchange["windows"], repeat=200)
        self.lin.route(("[S6-LETTER]", "ask_then_result", dict(question="S6 question", answer="S6-ANSWER",
                                                               marker=marker, size=2000)),
                       *exchange["linux"], repeat=200)
        self.expect_active("before S6")
        ev["sender_task"] = task_id = self.win.submit("Once-only work [S6]")

        def accepted() -> bool:
            if any("Synthetic once-only work" in json.dumps(t) for t in self.lin.api("GET", "/api/tasks").get("tasks", [])):
                return True
            status = self._task_status(self.win, task_id)
            if status in ENDED:  # refused or ended: waiting proves nothing
                out = self.win.wait(task_id, 60)
                raise AssertionError(f"the S6 sender ended ({status}) before Linux accepted the letter: "
                                     f"{str((out.get('stored') or {}).get('result') or '')[:400]}")
            return False

        until(accepted, 300, label="Linux accepted the S6 letter")
        ev["card_before_drop"] = before = self._s8_view()
        procs = self.owned()  # strict: an unreadable process table fails the scenario here
        ev["killed_at"] = time.time()
        ev["killed"] = killed = []
        for proc in procs:  # drop right after acceptance (receipt may be in flight)
            res = subprocess.run(["taskkill", "/F", "/PID", str(proc["ProcessId"])], capture_output=True, text=True)
            killed.append({**process_identity(proc), "taskkill_rc": res.returncode,
                           "taskkill_out": ((res.stdout or "") + (res.stderr or "")).strip()[:200]})
        if killed:
            ev["killed_gone_rows"] = seen = []  # the CIM rows of the last read (R13: kept raw beside the verdict)

            def gone() -> bool:
                seen[:] = ssh_processes()
                return not still_running(killed, seen)

            try:
                until(gone, 60, label="the killed ssh.exe gone (a strict process read)")
                ev["killed_gone_at"] = time.time()
            except AssertionError as exc:  # judged
                ev["killed_gone"] = str(exc)[:600]
        try:
            ev["new_session"] = until(lambda: (lambda v: v if channel_renewed(v, before) else None)(self._s8_view()),
                                      240, label="a new verified channel session after the drop")
            ev["new_session_at"] = time.time()
            ev["owned_after_rows"] = rows_after = self.owned()
            ev["owned_after"] = [process_identity(p) for p in rows_after]
        except AssertionError as exc:  # judged
            ev["new_session"] = {"unreadable": str(exc)[:600]}
        out = self.win.wait(task_id, 900 * SLOW)
        result = str((out.get("stored") or {}).get("result") or "")
        import scripts  # main() put qual/ on sys.path

        expected = scripts.large_text(marker, 2000)
        ev.update(sender_status=str((out.get("row") or {}).get("status") or ""), sender_final=result[:700],
                  expected_chars=len(expected), expected_sha256=hashlib.sha256(expected.encode("utf-8")).hexdigest(),
                  **final_facts(result))
        rows = [t for t in self.lin.api("GET", "/api/tasks").get("tasks", []) if "Synthetic once-only work" in json.dumps(t)]
        ev["linux_tasks"] = [{"id": str(t.get("task_id") or t.get("id") or ""), "status": str(t.get("status") or "")}
                             for t in rows]
        ev["accepted"] = self._accepted(self.lin, ev["linux_tasks"])
        if _num(ev.get("new_session_at")):
            ev["exchange"] = self._exchange("S6X")
        problems = judge_s6(ev)
        ev["problems"] = problems
        assert not problems, "; ".join(problems)[:3800]

    # -- S8 Linux restarts with work in flight ---------------------------------------------------------
    def s8_linux_restart_reconnect(self, ev: dict) -> None:
        """Restarts of the Linux side (run 8: the guest's systemd restarted it five times and the Windows channel never
        came back): R1 with Windows -> Linux work in flight, R2 with Linux -> Windows work in flight, R3 idle, R4 and R5
        as a burst whose R5 stop lands while the restarted Linux server boots with its door listening, and R6, a stop
        of the whole Linux side (its systemd unit) during such a boot while the Windows side keeps running.

        Each judged restart is proven by use (R12, and the coordinator's correction to round 14): after the restarted
        Linux door was seen listening and its server is ready, a fresh exchange both ways (Windows asks Linux, Linux
        asks Windows) completes with each side's whole text, the channel back within ``s8_bound()`` of the door's
        earliest listening time: by host records (``channel_back``, round 16), the exchange then within its own budget
        (``s8_exchange_budget``), else by use, each reply within that bound as until round 15; with no owner action
        from the stop to the exchange, and the Windows card up and
        verified at the end. Whether the card ever showed the drop, and the sessions before and after, are kept as
        facts. Work in flight must be done and delivered exactly once; the places' permissions never change.
        ``judge_s8`` decides from the record and unknown evidence fails; a condition the harness could not create (a
        stop that never landed in a boot, a unit restart that could not be made) leaves the scenario NOT PROVEN, never
        passed. H5 (round 15): a failed step does not end the scenario; each of R1-R6 is recorded and judged in its
        own item (``problems``, ``status`` beside its raw facts), the later steps still run (each within its own caps,
        while s8 has run less than ``S8_CONTINUE_BUDGET``), and a step that cannot start is recorded as not attempted
        (NOT PROVEN); a failed step keeps the verdict FAIL."""
        bound = s8_bound()
        ev.update(bound_s=bound, exchange_budget_s=s8_exchange_budget(), check_interval_s=S8_CHECK_INTERVAL,
                  backoff_cap_s=S8_BACKOFF_CAP,
                  patience_s=S8_PATIENCE, boot_gaps_s=list(S8_BOOT_GAPS), unit_attempts=S8_UNIT_ATTEMPTS, items=[],
                  permissions=[], continue_budget_s=S8_CONTINUE_BUDGET)
        self.expect_active("before S8")
        ev["card_at_start"] = until(lambda: self._s8_view() if s8_fresh_up(self._s8_view()) else None, 240,
                                    label="a verified channel before S8")
        ev["permissions"].append({"when": "before", **self._s8_permissions()})
        self.win.owner_log = self.lin.owner_log = log = []  # every owner API write the harness makes, timed
        ev["owner_writes"] = log
        try:
            for ctl in (self.win, self.lin):
                ev[f"{ctl.name}_gate"] = ctl.gate(patience=S8_PATIENCE)
            steps = (("R1", lambda: self._s8_work("R1", "windows_to_linux", ev["items"])),
                     ("R2", lambda: self._s8_work("R2", "linux_to_windows", ev["items"])),
                     ("R3", lambda: self._s8_idle("R3", ev["items"])),
                     ("R4+R5", lambda: self._s8_burst("R4", "R5", ev["items"])),
                     ("R6", lambda: self._s8_unit("R6", ev["items"])))
            started, failed = time.time(), None
            for name, step in steps:
                if failed is not None and time.time() - started > S8_CONTINUE_BUDGET:
                    ev["items"].append({"label": name, "restarts": [], **copy.deepcopy(S8_STEP_KINDS[name]),
                                        "not_attempted": f"after {failed} failed, s8 had run "
                                                         f"{time.time() - started:.0f} s of its {S8_CONTINUE_BUDGET:.0f} s"})
                    item = ev["items"][-1]
                    item.update(problems=judge_item(item, bound), status="NOT-PROVEN")
                    continue
                count, step_at = len(ev["items"]), time.time()
                try:
                    step()
                except Exception as exc:  # H5: kept in the step's own item; the later steps still run
                    if len(ev["items"]) == count:
                        ev["items"].append({"label": name, "restarts": [], **copy.deepcopy(S8_STEP_KINDS[name])})
                    item = ev["items"][-1]
                    item.update(step_error=f"{type(exc).__name__}: {exc}"[:1500], step_trace=traceback.format_exc()[-3000:])
                    if failed is not None and not any(_num(r.get("t_stop")) for r in item.get("restarts") or []):
                        item["not_attempted"] = f"after {failed} failed: {item['step_error']}"[:1600]
                item = ev["items"][-1]
                ev["permissions"].append({"when": f"after {name}", **self._s8_permissions()})
                try:
                    until(lambda: s8_fresh_up(self._s8_view()), 240, label=f"a verified channel after {name}")
                except AssertionError as exc:  # H5: this step's failure; the next step is still attempted
                    item["channel_after"] = str(exc)[:600]
                item.update(started_at=step_at, ended_at=time.time())
                item["problems"] = judge_item(item, bound)
                item["status"] = problems_status(item["problems"])
                if item["status"] == "FAIL" and failed is None:
                    failed = name
        except Exception as exc:  # the record so far stays; the judge names what is missing
            ev["aborted"] = f"{type(exc).__name__}: {exc}"[:1500]
            ev["trace"] = traceback.format_exc()[-3000:]
        finally:
            ev["sender_observations"] = self._s8_sender_observations(ev.get("items") or [])
            ev["restore"] = self._s8_restore()
            self.win.owner_log = self.lin.owner_log = None
        stops = [r.get("t_stop") for item in ev["items"] for r in item.get("restarts") or []]
        ev["intervals_s"] = [round(b - a, 1) for a, b in zip(stops, stops[1:])
                             if isinstance(a, (int, float)) and isinstance(b, (int, float))]
        problems = judge_s8(ev, bound)
        ev["problems"] = problems
        if problems and all(p.startswith(NOT_PROVEN) for p in problems):
            raise NotProven("; ".join(problems)[:3800])
        assert not problems, "; ".join(problems)[:3800]

    def _s8_work(self, label: str, direction: str, items: list) -> dict:
        """One restart with work in flight: the receiver's first model round is held by the stub's gate (the letter
        accepted, its work started) and the Linux server restarts. The restart is judged by its fresh exchange, whose
        routes are set now beside the work's (a route call replaces a side's scripts); then the round is released and
        only the work the restart saved for an explicit Resume (``saved_work_hold``) is resumed. The sender must end
        with the receiver's whole text for its accepted run, delivered once over every request of its conversation,
        and the receiver must have accepted the letter once."""
        tag = f"S8{label}"
        w2l = direction == "windows_to_linux"
        sender, receiver = (self.win, self.lin) if w2l else (self.lin, self.win)
        letter_tag, assign_tag, marker, final = f"[{tag}-LETTER]", f"[{tag}-ASSIGN]", f"{tag}-RESULT", f"{tag}-FINAL"
        text = f"{marker}\nSynthetic result of the {tag} work."
        work: dict = {"letter_tag": letter_tag, "assign_tag": assign_tag, "marker": marker, "final_tag": final,
                      "expected_chars": len(text), "expected_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        item = {"label": label, "direction": direction, "work": work, "restarts": []}
        items.append(item)  # kept whatever happens below
        item["quiesce"] = self._quiesce(f"{label} start")  # round 16: before this step's scripts replace the last
        exchange = self._exchange_routes(f"{tag}X")
        sender.route((assign_tag, "assign", dict(place_id=self.place_win if w2l else self.place_lin,
                                                 letter=f"Synthetic work across a Linux restart {letter_tag}",
                                                 answer="", expect=marker, final=final)),
                     *exchange[sender.name], repeat=400)
        receiver.route((letter_tag, "plain_final", dict(final=text)), *exchange[receiver.name], repeat=400)
        since = int(sender.info().get("calls") or 0)
        work["gate_armed"] = receiver.gate(tag=letter_tag, timeout=S8_HOLD_TIMEOUT)
        work["sender_task"] = task_id = sender.submit(f"Ask the other Ouroboros for the {tag} work. {assign_tag}")

        def held():  # never raises: ``until`` would retry an exception until its deadline
            gate = receiver.info().get("gate") or {}
            if (gate.get("hold") or {}).get("arrived"):
                return {"held": gate}
            status = self._task_status(sender, task_id)
            return {"ended": status} if status in ENDED else None

        got = until(held, 300, label=f"{label}: the receiver's first round held (the letter accepted, its work started)")
        if "ended" in got:
            out = sender.wait(task_id, 30)
            work["sender_status"] = got["ended"]
            work["sender_final"] = str((out.get("stored") or {}).get("result") or "")[:600]
            raise AssertionError(f"{label}: the sender ended ({got['ended']}) before the receiver's first round: "
                                 f"{work['sender_final'][:300]}")
        time.sleep(10 * SLOW)  # the sender settles into its wait
        work["gate_at_stop"] = receiver.info().get("gate")
        work["sender_status_at_stop"] = self._task_status(sender, task_id)
        work["receiver_tasks_before"] = self._s8_tasks(receiver, letter_tag)
        restart = self._s8_restart(f"{label} ({direction} in flight)", exchange_tag=f"{tag}X", register=False)
        item["restarts"].append(restart)
        ex = restart.get("exchange")
        start = ex.get("started_at") if isinstance(ex, dict) else None
        work["exchange_problems"] = judge_exchange(label, ex, restart.get("door_seen_at"),
                                                   start + s8_exchange_budget() if _num(start) else "no exchange start")
        if work["exchange_problems"]:
            # the exchanges did not show the channel working: the work is not waited for (H5: the next steps still
            # run, so the held round is released and the sender's state at that moment is kept; the item fails on its
            # restart). Round 16 (QUAL-15): only the exchanges decide this, so a restart judged on anything else (its
            # reconnect bound, a NOT PROVEN stop) still has its working phase run and judged.
            work["gate_after"] = receiver.gate_release(remove=False)
            work["sender_status_after_failed_restart"] = self._task_status(sender, task_id)
            return item
        work["gate_after"] = receiver.gate_release(remove=False)
        work["saved"], work["resumed"] = self._s8_resume_saved(self.lin, (letter_tag, assign_tag))
        out = sender.wait(task_id, S8_WORK_TIMEOUT * SLOW)
        result = str((out.get("stored") or {}).get("result") or "")
        work["sender_status"] = str((out.get("row") or {}).get("status") or "")
        work["sender_final"] = result[:700]
        work.update(final_facts(result))
        work["receiver_tasks_after"] = self._s8_tasks(receiver, letter_tag)
        work["accepted"] = self._accepted(receiver, work["receiver_tasks_after"])
        work.update(self._s8_conversation(sender, since, marker, assign_tag, letter_tag))
        return item

    def _s8_idle(self, label: str, items: list) -> dict:
        item = {"label": label, "direction": "idle", "restarts": []}
        items.append(item)
        item["quiesce"] = self._quiesce(f"{label} start")  # round 16: before the restart's exchange routes
        item["restarts"].append(self._s8_restart(f"{label} (idle)", exchange_tag=f"S8{label}X"))
        return item

    def _s8_burst(self, first: str, second: str, items: list) -> dict:
        """Run 8's burst, aimed at the boot (R12: QUAL-12's R5 stop came 7 s after the Linux server was ready, so no
        stop in a boot was shown). ``first`` restarts the Linux server; ``second`` stops it again ``S8_BOOT_GAPS[0]``
        seconds after that restart's door was seen listening, while the server still boots. A stop not shown to land in
        the boot (``boot_landed``) is superseded and the next comes after the next gap; the last attempt is judged
        whatever it lands in, and a judged stop outside a boot leaves the burst NOT PROVEN. A superseded restart is not
        judged by use (the next stop supersedes its return); its evidence is read after the burst, so every stop lands
        on time."""
        item = {"label": f"{first}+{second}", "direction": "idle burst", "restarts": [], "boot_stop_required": True}
        items.append(item)
        item["quiesce"] = self._quiesce(f"{first}+{second} start")  # round 16: before the burst's exchange routes
        gaps = list(S8_BOOT_GAPS)
        prev = self._s8_restart(f"{first} (idle, first of a burst)", stop_after=gaps[0])
        item["restarts"].append(prev)
        for n, gap in enumerate(gaps, 1):
            if not _num(prev.get("door_seen_at")):
                break  # its door never listened: judge_restart says so
            retry = gaps[n] if n < len(gaps) else None
            r = self._s8_restart(f"{second} (attempt {n}: stopped {gap:.0f} s after the previous door was seen "
                                 f"listening)", missed_boot_gap=retry, exchange_tag=f"S8{second}X")
            prev["next_stop_at"] = r.get("t_stop")
            item["restarts"].append(r)
            if not r.get("superseded"):
                break
            prev = r
        self._s8_late_evidence(item["restarts"])
        return item

    def _s8_unit(self, label: str, items: list) -> dict:
        """R6, the QUAL-8 loss: the guest's systemd restarted the whole Linux side while its server booted. A lead-in
        server restart (superseded); ``S8_BOOT_GAPS[n]`` seconds after its door was seen listening the guest restarts
        ``qual-side.service`` itself, but only while the side's own /info, read in the guest right before, says its
        server boots with its door listening (``S8_UNIT_COMMAND``). The Windows side runs on untouched. Up to
        ``S8_UNIT_ATTEMPTS`` lead-ins; when none lands (or the command fails) the last lead-in is judged as an ordinary
        restart and R6 stays NOT PROVEN. The unit restart that landed is judged like every restart, its door's wait
        capped at ``S8_UNIT_DOOR_CAP`` (a new side imports the checkout and starts its stub first), and by
        ``judge_unit``. The new side starts with no scripts and no gate: both are set again before its exchange."""
        item = {"label": label, "direction": "idle unit", "restarts": [], "unit_restart_required": True,
                "unit_attempts": []}
        items.append(item)
        item["quiesce"] = self._quiesce(f"{label} start")  # round 16: before the unit restart's exchange routes
        item["windows_before"] = self._s8_windows_pids()
        gaps = (list(S8_BOOT_GAPS) + [0.0] * S8_UNIT_ATTEMPTS)[:S8_UNIT_ATTEMPTS]
        tag, prev = f"S8{label}X", None
        for n, gap in enumerate(gaps, 1):
            lead = self._s8_restart(f"{label} lead-in {n} (a server restart; the unit restart aimed {gap:.0f} s after "
                                    f"its door was seen listening)", stop_after=gap)
            if prev is not None:
                prev["next_stop_at"] = lead.get("t_stop")
            item["restarts"].append(lead)
            if not _num(lead.get("door_seen_at")):
                break  # its door never listened: judge_restart says so
            unit = self._s8_unit_restart(f"{label} (unit restart, attempt {n})", lead)
            stop = unit.get("stop") if isinstance(unit.get("stop"), dict) else {}
            item["unit_attempts"].append({"label": unit["label"], "restarted": unit.get("restarted"), **{
                key: stop.get(key) for key in ("booting_before", "door_listening_before", "unit_rc", "skipped")}})
            if unit.get("restarted"):
                lead["next_stop_at"] = unit["t_stop"]
                item["restarts"].append(unit)
                self._s8_watch(unit, unit["card_before"], door_cap=S8_UNIT_DOOR_CAP)
                unit["side_pid_after"] = unit.get("side_pid")
                try:  # the stopped side's own receipt, shown by the new side (judge_stop_receipt)
                    unit["stop_receipt"] = self.lin.stop_receipt()
                except Exception as exc:  # judged: an unread receipt leaves R6 NOT PROVEN
                    unit["stop_receipt"] = {"unreadable": f"{type(exc).__name__}: {exc}"[:300]}
                self._s8_evidence(unit)
                self._s8_recover(unit, tag, register=True, regate=True)
                break
            if n == len(gaps) or stop.get("skipped") is not True:
                # nothing more to try (the last attempt, or a command that failed): the lead-in is judged as it is
                lead.update(superseded=False, unit_not_landed=True)
                self._s8_evidence(lead)
                self._s8_recover(lead, tag, register=True)
                break
            prev = lead  # the unit restart found the boot over: the next lead-in supersedes this one
        item["windows_after"] = self._s8_windows_pids()
        self._s8_late_evidence(item["restarts"])
        return item

    def _s8_unit_restart(self, label: str, lead: dict) -> dict:
        """``S8_UNIT_COMMAND`` in the guest over the alias (the harness's own ssh.exe, never the product's), timed on
        this machine: ``t_stop`` is read before the command, the earliest the side can have stopped. ``restarted``: the
        command restarted the unit (rc 0) or, when it failed or its answer is not read, the side's process changed."""
        r: dict = {"label": label, "kind": "unit", "superseded": False}
        r["card_before"] = self._s8_view()
        r["win_stdio_mark"] = self._s8_stdio_size(self.win)
        r["lin_stdio_mark"] = (lead.get("lin_last") or {}).get("stdio_size") or 0
        r["t_stop"] = time.time()
        try:
            res = subprocess.run([SYSTEM_SSH, "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", ALIAS, S8_UNIT_COMMAND],
                                 capture_output=True, text=True, timeout=S8_UNIT_TIMEOUT)
            rc, text, err = res.returncode, res.stdout or "", res.stderr or ""
        except (OSError, subprocess.TimeoutExpired) as exc:
            rc, text, err = None, "", f"{type(exc).__name__}: {exc}"
        r["command_done_at"] = time.time()
        stop = parse_unit_output(text)
        stop.update(ssh_rc=rc, stderr=err[-400:], output=text[-1500:])
        r["stop"] = stop
        before = stop.get("side_pid") if _num(stop.get("side_pid")) else lead.get("side_pid")
        r["side_pid_before"] = before
        if _num(stop.get("stdio_size")):
            r["lin_stdio_mark"] = stop["stdio_size"]
        if stop.get("skipped"):
            r["restarted"] = False
        elif stop.get("unit_rc") == 0:
            r["restarted"] = True
        else:  # the command failed or its answer was not read: whether the side restarted is read from its process
            r["restarted"] = self._s8_side_changed(before)
        stop["stopped"] = r["restarted"] is True
        return r

    def _s8_side_changed(self, pid_before):
        """Whether the Linux side's process is another than ``pid_before`` (``None`` when not read within 120 s)."""
        try:
            now = until(lambda: (lambda p: p if _num(p) else None)(self.lin.info().get("pid")), 120 / SLOW, step=3.0,
                        label="the Linux side's process")
        except AssertionError:
            return None
        return now != pid_before if _num(pid_before) else None

    def _s8_restart(self, label: str, stop_after=None, missed_boot_gap=None, exchange_tag: str = "",
                    register: bool = True) -> dict:
        """Stop the Linux server and start it again on the same data dir without waiting (``/start_async``), then watch
        both sides (``_s8_watch``). Right before the stop the Linux side's /info is read (``pre_stop``: whether its
        server boots and its door listens). ``stop_after`` makes the restart superseded: the watch ends that many
        seconds after the restarted door was seen listening and the next stop follows at once, its evidence read later
        (``_s8_late_evidence``). ``missed_boot_gap``: a stop aimed at a boot that is not shown to land there
        (``boot_landed``) is superseded the same way, the next stop coming that many seconds after this door. A judged
        restart is proven by use (``_s8_recover``) with the exchange ``exchange_tag``."""
        r: dict = {"label": label, "kind": "server"}
        before = self._s8_view()
        r["card_before"] = before
        if stop_after is None and missed_boot_gap is None:  # a strict process read takes seconds: never before a
            r["ssh_before"] = self._s8_pids()  # stop aimed at a boot
        r["win_stdio_mark"] = self._s8_stdio_size(self.win)
        r["pre_stop"] = pre = self._s8_linux_facts()
        r["lin_stdio_mark"] = pre.get("stdio_size") or 0
        r["t_stop"] = time.time()
        try:
            r["stop"] = self.lin.stop()
            r["start_async"] = self.lin.start_async()
        except Exception as exc:  # recorded; the judge reads the missing facts
            r["restart_error"] = f"{type(exc).__name__}: {exc}"[:600]
            r["superseded"] = stop_after is not None
            return r
        if missed_boot_gap is not None and not boot_landed(r):
            r["missed_boot"], stop_after = True, missed_boot_gap
        r["superseded"] = stop_after is not None
        self._s8_watch(r, before, stop_after)
        if not r["superseded"]:
            self._s8_evidence(r)
            self._s8_recover(r, exchange_tag, register)
        return r

    def _s8_watch(self, r: dict, before: dict, stop_after=None, door_cap: float = S8_DOOR_CAP) -> None:
        """Poll the Windows card and the Linux side every 2 s from the stop. The door's times, on this machine's clock:
        ``door_seen_at`` when the first read that showed it listening was answered, and ``door_listen_at`` the start of
        the last read before it that showed it closed (else the stop), the earliest it can have started listening, so
        no wait is ever measured short (R12: a time read before a slow request). A read that cannot tell (the side down,
        no door facts) changes neither. Facts, never judged: when the card left its verified state (``broke_at``), when
        it showed another session (``renewed_at``), the timeline, the side's process. A superseded restart
        (``stop_after``) ends ``stop_after`` seconds after the door was seen; a judged one when the Linux server is
        ready (``linux_up_at``) or ``S8_DOOR_CAP`` after the door; either when the door is not seen within
        ``door_cap``. Round 15 (R13): the side reads a connect that timed out as unknown (``None``), never closed, so it
        no longer moves ``door_listen_at`` past a door that already listened; every door read up to ``door_seen_at`` is
        kept raw in ``door_reads`` (runs of equal reads: asked and answered seconds after the stop, the answer, the
        side's connect error, the count)."""
        t0 = r["t_stop"]
        r.update(door_listen_at=None, door_seen_at=None, broke_at=None, renewed_at=None, bound_s=s8_bound())
        closed_at = None
        timeline: list = []
        reads: list = []
        r["door_reads"] = reads
        last_row, view, lin = None, {}, {}
        while True:
            view = self._s8_view()
            asked = time.time()
            lin = self._s8_linux_facts()
            now = time.time()
            if r["door_seen_at"] is None:
                key = [lin.get("door_listening"), lin.get("door_error") or lin.get("unreadable")]
                if reads and reads[-1]["read"] == key:
                    reads[-1].update(to=round(now - t0, 2), n=reads[-1]["n"] + 1)
                else:
                    reads.append({"from": round(asked - t0, 2), "to": round(now - t0, 2), "read": key, "n": 1})
                    if len(reads) > 400:  # bounded: the first runs and the last ones, the count of those dropped
                        del reads[50]
                        r["door_reads_dropped"] = r.get("door_reads_dropped", 0) + 1
                if lin.get("door_listening") is True:
                    r["door_seen_at"], r["door_listen_at"] = now, closed_at if closed_at is not None else t0
                elif lin.get("door_listening") is False:
                    closed_at = asked
            if r["broke_at"] is None and s8_broken(view, before):
                r["broke_at"] = now
            if r["renewed_at"] is None and channel_renewed(view, before):
                r["renewed_at"] = now
            if _num(lin.get("pid")):
                r["side_pid"] = lin["pid"]
            row = {"win": {k: view[k] for k in ("state", "reason", "subreason", "since", "last_check", "next_retry_at",
                                                "session", "remote_code_check", "unreadable", "no_channel")
                           if view.get(k)},
                   "lin": {k: v for k, v in lin.items() if k != "stdio_size"}}
            if row != last_row:
                timeline.append({"t": round(now - t0, 1), **row})
                last_row = row
            seen = r["door_seen_at"]
            if seen is None:
                if now > t0 + door_cap:
                    break
            elif stop_after is not None:
                if now >= seen + stop_after:
                    break
                time.sleep(max(0.0, min(2.0, seen + stop_after - time.time())))  # the next stop lands on time
                continue
            elif lin.get("up") is True:
                r["linux_up_at"] = now
                break
            elif now > seen + S8_DOOR_CAP:
                r["linux_up_error"] = f"the Linux server was not ready {S8_DOOR_CAP:.0f} s after its door listened"
                break
            time.sleep(2.0)
        r["last_view"], r["lin_last"] = view, lin
        r["timeline"] = timeline[-300:]

    def _s8_recover(self, r: dict, tag: str, register: bool, regate: bool = False) -> None:
        """A judged restart's proof by use (R12; the coordinator's round-14 correction): once the restarted door was
        seen listening and the Linux server is ready, a fresh exchange both ways (``_exchange``) due by its start plus
        its own budget, then the Windows card read until it shows the channel up and verified
        (at most 30 s x slow). ``register`` sets the exchange's routes on both sides first (a work item set them with
        its own); ``regate`` gives a new Linux side its patience gate again (R6). Owner actions are those from the stop
        to the exchange's start; none is expected. Round 16: the exchange has its own budget
        (``s8_exchange_budget``), and the channel's return is read from host records once it is over
        (``_s8_channel_back``)."""
        try:
            self._s8_recover_by_use(r, tag, register, regate)
        finally:
            r["channel_back"] = self._s8_channel_back(r)

    def _s8_sender_observations(self, items: list) -> dict:
        """Round 16, raw facts never judged (QUAL-15: one sender's wait saw its receiver ``cancelled`` 11 s after the
        Linux server's stop, R1's work sender kept waiting): for every Linux stop, each conversation on either side that
        the stub answered with a delegation before that stop (``delegated_at``) and that had neither its run (the one
        its own receipt names, once a later request showed it) shown terminal nor a final by then (a sender waiting
        across the stop), what it was shown afterwards: the first terminal state of that run and how many seconds after
        the stop, or that it was still waiting when s8 ended, with its last request's time. From the sides' turn logs
        (``Ctl.turns``), moved to this machine's clock; a Linux side restarted with its unit lost its log before."""
        stops = []  # (label, stop, its step's start: a conversation delegated before it belongs to an earlier step,
        for item in items:  # whose tasks that step's ``_quiesce`` cancelled)
            begun = (item.get("quiesce") or {}).get("at", item.get("started_at"))
            stops += [(str(r.get("label")), r["t_stop"], begun if _num(begun) else float("-inf"))
                      for r in item.get("restarts") or [] if isinstance(r, dict) and _num(r.get("t_stop"))]
        out: dict = {"stops": [label for label, _, _ in stops], "ended_at": time.time(), "senders": []}
        for ctl in (self.win, self.lin):
            try:
                got = ctl.turns()
            except Exception as exc:  # facts only
                out[f"{ctl.name}_error"] = f"{type(exc).__name__}: {exc}"[:300]
                continue
            offset = got["offset_s"]
            out[f"{ctl.name}_log"] = {k: got.get(k) for k in ("matched", "unreadable", "dropped")}
            for conv in got["conversations"]:
                if not _num(conv.get("delegated_at")):
                    continue
                run = str(conv.get("receipt_run") or "")
                seen = sorted((t - offset, state) for state, t in (conv.get("runs") or {}).get(run, {}).items()
                              if _num(t))
                final = conv["final_at"] - offset if _num(conv.get("final_at")) else None
                for label, t_stop, begun in stops:
                    delegated = conv["delegated_at"] - offset
                    if not begun <= delegated < t_stop or any(t <= t_stop for t, _ in seen) or (
                            final is not None and final <= t_stop):
                        continue
                    after = [(t, state) for t, state in seen if t > t_stop]
                    out["senders"].append({
                        "side": ctl.name, "stop": label, "own": str(conv.get("own"))[:120], "run": run or None,
                        "delegated_s_before_stop": round(t_stop - (conv["delegated_at"] - offset), 1),
                        "seen": after[0][1] if after else None,
                        "seen_s_after_stop": round(after[0][0] - t_stop, 1) if after else None,
                        "still_waiting_at_end": not after,
                        "last_request_s_after_stop": round(conv["last_at"] - offset - t_stop, 1)})
        return out

    def _s8_channel_back(self, r: dict) -> dict:
        """Round 16: ``channel_back`` over the Windows server's own output from this restart's mark, read after the
        exchange (a return after the watch is in it), and the card's ``renewed_at``; an unreadable output leaves the
        card's time alone, the read error kept."""
        try:
            got = self.win.stdio(int(r.get("win_stdio_mark") or 0), cap=400_000)
            lines, error = str(got.get("text") or "").splitlines(), None
        except Exception as exc:  # recorded; the card's renewal may still show the return
            lines, error = [], f"{type(exc).__name__}: {exc}"[:200]
        try:
            link = self.link16
        except Exception:  # unknown: every link's line counts (s8 has one link)
            link = None
        out = channel_back(lines, r.get("door_listen_at"), r.get("renewed_at"), r.get("timeline"), r.get("t_stop"),
                           r.get("broke_at"), link)
        if error:
            out["log_unreadable"] = error
        return out

    def _s8_recover_by_use(self, r: dict, tag: str, register: bool, regate: bool) -> None:
        log = self.win.owner_log
        if _num(r.get("door_seen_at")) and not _num(r.get("linux_up_at")) and not r.get("linux_up_error"):
            try:
                until(lambda: self.lin.info().get("up"), S8_DOOR_CAP / SLOW, step=2.0,
                      label="the restarted Linux server ready")
                r["linux_up_at"] = time.time()
            except AssertionError as exc:
                r["linux_up_error"] = str(exc)[:400]
        if not (_num(r.get("door_seen_at")) and _num(r.get("linux_up_at"))):
            r["owner_actions"] = None if log is None else [a for a in log if a["t"] > r["t_stop"]]
            return
        try:
            if regate:
                r["linux_gate"] = self.lin.gate(patience=S8_PATIENCE)
            if register:
                self._register_exchange(tag)
        except Exception as exc:  # recorded; the missing exchange fails the restart
            r["exchange"] = f"not started: {type(exc).__name__}: {exc}"[:600]
            r["owner_actions"] = None if log is None else [a for a in log if a["t"] > r["t_stop"]]
            return
        started = time.time()
        r["owner_actions"] = None if log is None else [a for a in log if r["t_stop"] < a["t"] < started]
        r["exchange"] = self._exchange(tag, budget=s8_exchange_budget())
        try:
            r["card_after"] = until(lambda: (lambda v: v if s8_fresh_up(v) else None)(self._s8_view()), 30,
                                    label="the Windows card up and verified after the exchange")
        except AssertionError as exc:
            r["card_after"] = self._s8_view()
            r["card_after_wait"] = str(exc)[:300]
        r["card_after_at"] = time.time()
        card = r.get("card_after")
        r["session_after"] = card.get("session") if isinstance(card, dict) else None

    def _s8_evidence(self, r: dict, upto=None) -> None:
        """Evidence of one restart, never judged: both servers' output since the stop, the guest's journal from 5 s
        before it and, for a judged restart (``upto`` None), the owned ssh.exe PIDs and the Linux door's facts now. A
        superseded restart's windows end at the next restart's marks (``upto``), read after that restart."""
        nxt = upto if isinstance(upto, dict) else {}
        if upto is None:
            r["ssh_after"] = self._s8_pids()
        r["win_log"] = self._s8_log(self.win, r.get("win_stdio_mark"), nxt.get("win_stdio_mark"))
        r["lin_log"] = self._s8_log(self.lin, r.get("lin_stdio_mark"), nxt.get("lin_stdio_mark"))
        stop, next_stop = r.get("stop"), nxt.get("stop")
        r["journal"] = self._s8_journal(stop.get("at") if isinstance(stop, dict) else None,
                                        next_stop.get("at") if isinstance(next_stop, dict) else None)
        if upto is None:
            try:
                info = self.lin.info()
                r["door"] = {key: info.get(key) for key in ("door_sock", "door_dir_mtimes", "up", "booting",
                                                            "last_boot", "pid")}
            except Exception as exc:  # evidence only
                r["door"] = {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}

    def _s8_late_evidence(self, restarts: list) -> None:
        """The evidence of superseded restarts, read once the restarts after them are done (``_s8_evidence`` up to the
        next restart's marks), so no evidence read delays a stop aimed at a boot."""
        for i, r in enumerate(restarts):
            if r.get("superseded") and "win_log" not in r:
                self._s8_evidence(r, upto=restarts[i + 1] if i + 1 < len(restarts) else {})

    def _s8_windows_pids(self) -> dict:
        """The Windows side's own process and its server's (R6: both the same before and after the Linux unit
        restart)."""
        try:
            info = self.win.info()
            return {"pid": info.get("pid"), "server_pid": info.get("server_pid"), "at": time.time()}
        except Exception as exc:  # judged: an unread pair fails R6
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}

    def _s8_view(self) -> dict:
        """The Windows Circles card's channel with the link's session id; ``unreadable`` when it cannot be read and
        ``no_channel`` when the place's link carries no channel field (R12: such a read was taken for the drop)."""
        try:
            link = self.peer_place(self.win).get("link") or {}
        except Exception as exc:  # a fact of the timeline
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        channel = link.get("channel")
        if not isinstance(channel, dict):
            return {"no_channel": True, "session": link.get("channel_session")}
        view = dict(channel)
        view["session"] = link.get("channel_session")
        return view

    def _s8_linux_facts(self) -> dict:
        """The Linux side as the restart leaves it: its process, server up or booting, whether its letters door listens
        (``True``/``False`` only when the side read its socket; ``None`` when the side or its door facts could not be
        read), the opener's rise sockets in the door directory (a new ``r-<link16>-<session>.sock`` is a rise that
        reached sshd) and its output's size (the evidence mark)."""
        try:
            info = self.lin.info()
        except Exception as exc:  # a fact of the timeline
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:160], "door_listening": None}
        sock = info.get("door_sock") if isinstance(info.get("door_sock"), dict) else {}
        listening = sock.get("listening")
        return {"pid": info.get("pid"), "up": info.get("up"), "booting": info.get("booting"),
                "boot": (info.get("last_boot") or {}).get("state"),
                "door_listening": listening if isinstance(listening, bool) else None,
                "door_error": sock.get("connect_error") or (None if sock else "no door facts"),
                "rise_sockets": sorted(n for n in (info.get("door_dir_mtimes") or {}) if n.startswith("r-")),
                "stdio_size": info.get("stdio_size")}

    def _s8_permissions(self) -> dict:
        """Both places' standing and permissions for this link (``value``: ``S8_PERMISSION_KEYS``, any change across the
        restarts fails s8). The permissions are the place record's own ``peer`` (``/api/places``: ``{"mine",
        "may_start"}``; R12 read ``link.peer``, which does not exist, so a flip read as ``None`` and passed). The link's
        state and the place's ``peer_effective`` are kept as evidence, not compared: they may follow the channel."""
        value: dict = {}
        evidence: dict = {}
        for ctl in (self.win, self.lin):
            try:
                place = self.peer_place(ctl)
                link = place.get("link") or {}
                value[ctl.name] = {"place_state": place.get("state"), "peer": place.get("peer"),
                                   "remote_may_start": link.get("remote_may_start"),
                                   "code_check": link.get("code_check"), "revoked_at": link.get("revoked_at"),
                                   "remote_unknown_at": link.get("remote_unknown_at")}
                evidence[ctl.name] = {"link_state": link.get("state"), "peer_effective": place.get("peer_effective")}
            except Exception as exc:  # judged: an unreadable reading fails s8
                value[ctl.name] = {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        return {"value": value, "evidence": evidence}

    def _s8_pids(self) -> list:
        try:
            return sorted(p.get("ProcessId") for p in self.owned())
        except Exception as exc:  # evidence only
            return [f"unread: {type(exc).__name__}: {exc}"[:160]]

    @staticmethod
    def _s8_stdio_size(ctl: Ctl) -> int:
        try:
            return int(ctl.info().get("stdio_size") or 0)
        except Exception:  # evidence only: the read then starts at 0
            return 0

    @staticmethod
    def _s8_log(ctl: Ctl, mark, upto=None) -> dict:
        """The server's own output on ``ctl`` from ``mark`` (to ``upto`` when given): lines about the channel and its
        holder, and the tail."""
        start = int(mark or 0)
        try:
            got = ctl.stdio(start, cap=max(0, int(upto) - start) if _num(upto) else 200_000)
        except Exception as exc:  # evidence only
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        lines = str(got.get("text") or "").splitlines()
        return {"since": got.get("since"), "size": got.get("size"), "upto": upto, "lines": len(lines),
                "matched": [line[:400] for line in lines if S8_LOG_RE.search(line)][-150:],
                "tail": [line[:400] for line in lines[-30:]]}

    @staticmethod
    def _s8_journal(at, until_at=None) -> dict:
        """The guest's journal of qual-side.service from 5 s before the stop (guest clock) to 5 s after ``until_at``
        (the next stop, for a superseded restart), over the alias."""
        since = f"@{int(at) - 5}" if isinstance(at, (int, float)) else "-15min"
        until_arg = f" --until @{int(until_at) + 5}" if _num(until_at) else ""
        remote = f"journalctl -u qual-side --no-pager -o short-iso-precise --since {since}{until_arg} | tail -n 200"
        try:
            res = subprocess.run([SYSTEM_SSH, "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", ALIAS, remote],
                                 capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:  # evidence only
            return {"rc": None, "error": f"{type(exc).__name__}: {exc}"[:200]}
        return {"rc": res.returncode, "text": res.stdout[-16000:], "stderr": res.stderr[-400:]}

    @staticmethod
    def _s8_tasks(ctl: Ctl, *tags: str) -> list:
        """``[{id, status}]`` of the tasks on ``ctl`` whose row names any of ``tags``."""
        rows = []
        for row in ctl.api("GET", "/api/tasks").get("tasks", []):
            text = json.dumps(row)
            if any(tag in text for tag in tags):
                rows.append({"id": str(row.get("task_id") or row.get("id") or ""), "status": str(row.get("status") or "")})
        return rows

    def _s8_saved_rows(self, ctl: Ctl, tags: tuple) -> list:
        """The tagged tasks on ``ctl``: list status, stored status and the stored hold (``resource_limit``: its status
        ``budget_hold`` means the product holds the task for an explicit Resume, its ``reason`` says why)."""
        rows = []
        for row in self._s8_tasks(ctl, *tags):
            detail = ctl.api_status("GET", f"/api/tasks/{row['id']}")
            body = detail.get("body") if isinstance(detail.get("body"), dict) else {}
            limit = body.get("resource_limit") if isinstance(body.get("resource_limit"), dict) else {}
            rows.append({**row, "http": detail.get("status"), "stored_status": body.get("status"),
                         "reason_code": body.get("reason_code"),
                         "held": str(body.get("status") or row["status"]) not in ENDED
                         and limit.get("status") == "budget_hold",
                         "hold": {k: limit.get(k) for k in ("status", "reason", "auto_resume", "resume_policy", "door",
                                                            "detail") if k in limit}})
        return rows

    def _s8_resume_saved(self, ctl: Ctl, tags: tuple) -> tuple:
        """The tagged tasks on ``ctl`` as the restart left them, and the task's own Resume only for the work a crashed
        server saved (``resource_limit`` ``budget_hold`` with reason ``saved_work_hold``). A task held for any other
        reason (``owner_restart_hold``, a budget) is never resumed by the harness; it is recorded as a foreign hold and
        fails the item (R12: s8 resumed every held task). The restarted server may still be restoring its saved work
        when it answers, so the rows are read every 5 s until one is held, every one has ended, or ``60 x slow``
        seconds pass (work the product resumed by itself is then left running). Resume comes only after the restart's
        exchange. Per Resume, the server's ``budget_hold_selected`` rows of that task are read right before and right
        after the POST; ``released`` is the rows the POST added (``hold_reason``: the hold the server released)."""
        started = time.monotonic()
        while True:
            rows = self._s8_saved_rows(ctl, tags)
            if any(row["held"] for row in rows) or (rows and all(row["status"] in ENDED for row in rows)) \
                    or time.monotonic() - started > 60 * SLOW:
                break
            time.sleep(5.0)
        resumed, foreign = [], []
        for row in rows:
            if not row["held"]:
                continue
            reason = row["hold"].get("reason")
            if reason != S8_HOLD_RESUMABLE:
                foreign.append({"task_id": row["id"], "hold_reason": reason, "reason_code": row.get("reason_code")})
                continue
            entry = {"task_id": row["id"], "hold_reason": reason, "released": None}
            try:
                seen = [e for e in ctl.events("budget_hold_selected") if e.get("task_id") == row["id"]]
            except Exception as exc:  # judged: a Resume whose released hold is not read fails
                seen, entry["events_error"] = None, f"before: {type(exc).__name__}: {exc}"[:300]
            res = ctl.api_status("POST", f"/api/tasks/{row['id']}/resume",
                                 {"reason": "qualification s8: resume the work a Linux restart saved"})
            entry.update(status=res.get("status"), body=res.get("body"))
            if seen is not None:
                # R13: the hold the server released is the one its own Resume wrote (``budget_hold_selected``,
                # written before the POST answers), never the reason the GET before it showed
                try:
                    rows_after = [e for e in ctl.events("budget_hold_selected") if e.get("task_id") == row["id"]]
                    if rows_after[:len(seen)] == seen:
                        entry["released"] = rows_after[len(seen):]
                    else:
                        entry["events_error"] = f"the rows read before the POST changed: {seen} -> {rows_after}"[:600]
                except Exception as exc:  # judged
                    entry["events_error"] = f"after: {type(exc).__name__}: {exc}"[:300]
                entry["events_before"] = seen
            resumed.append(entry)
        return {"rows": rows, "seconds": round(time.monotonic() - started, 1), "foreign_holds": foreign}, resumed

    @staticmethod
    def _s8_conversation(sender: Ctl, since: int, marker: str, assign_tag: str, letter_tag: str) -> dict:
        """The sender's own conversation: every stub call after ``since`` whose task text names ``assign_tag`` (or whose
        opening does). Over all of them, not only the last (R12: a result delivered twice, the first time in a request
        a later compaction dropped, counted once): the deliveries of a result carrying ``marker`` by id
        (``scripts.delivery_ids``: a result shown again in a later request keeps its id, a second delivery has
        another), the run ids shown, and, as evidence, the most letters one request had sent and its last tools."""
        got = sender.calls_marked(since, marker, tag=assign_tag)
        tagged, openings = got.get("tagged") or [], got.get("openings") or []
        count = max(len(tagged), len(openings))
        mine = [i for i in range(count) if (i < len(tagged) and tagged[i] is True)
                or (i < len(openings) and assign_tag in str(openings[i]))]
        if not mine:
            return {"delivered": None, "delivery_ids": None, "runs": None, "letters_max": 0, "conversation_calls": 0}

        def per_call(key: str) -> list:
            values = got.get(key)
            return [values[i] if isinstance(values, list) and i < len(values) and isinstance(values[i], list) else None
                    for i in mine]

        ids_per, runs_per, letters_per = per_call("marked_ids"), per_call("runs"), per_call("letters")
        if any(v is None for v in ids_per) or any(v is None for v in runs_per):
            return {"delivered": None, "delivery_ids": None, "runs": None, "conversation_calls": len(mine),
                    "unread": "a request of the conversation carried no delivery ids or run ids"}
        ids = list(dict.fromkeys(x for v in ids_per for x in v))
        runs = list(dict.fromkeys(x for v in runs_per for x in v))
        tools = got.get("tools") or []
        sent = [sum(1 for text in v if letter_tag in str(text)) for v in letters_per if v is not None]
        return {"delivered": len(ids), "delivery_ids": ids, "runs": runs, "conversation_calls": len(mine),
                "letters_max": max(sent) if sent else 0,
                "tools_last": tools[mine[-1]] if mine[-1] < len(tools) else None}

    def _s8_restore(self) -> dict:
        """Leave both sides as later scenarios expect: gates off, the Linux server up, no s8 task running, places
        Active, the channel up. Facts, never an exception."""
        out: dict = {}
        for ctl in (self.win, self.lin):
            try:
                out[f"{ctl.name}_gate"] = ctl.gate_release(remove=True)
            except Exception as exc:  # evidence only
                out[f"{ctl.name}_gate"] = f"{type(exc).__name__}: {exc}"[:200]
        try:
            info = self.lin.info()
            if not info.get("up"):
                if not info.get("booting"):
                    out["linux_start"] = self.lin.start_async()
                until(lambda: self.lin.info().get("up"), 300, step=2.0, label="the Linux server up after S8")
        except Exception as exc:  # evidence only
            out["linux"] = f"{type(exc).__name__}: {exc}"[:300]
        for ctl, place in ((self.win, self.place_win), (self.lin, self.place_lin)):
            try:
                rows = self._s8_tasks(ctl, "[S8R")
                out[f"{ctl.name}_tasks"] = rows
                out[f"{ctl.name}_cancel"] = [ctl.api_status("POST", f"/api/tasks/{row['id']}/cancel",
                                                            {"cascade": True}).get("status")
                                             for row in rows if row["status"] not in ENDED]
                out[f"{ctl.name}_active"] = ctl.api_status("POST", f"/api/places/{place}", {"state": "active"}).get("status")
            except Exception as exc:  # evidence only
                out[f"{ctl.name}_error"] = f"{type(exc).__name__}: {exc}"[:300]
        try:
            until(self.channel_up, 240, label="the channel up after S8")
        except AssertionError as exc:
            # The product did not bring the channel back by itself; every restart's window is closed and s8 fails on
            # that already. The owner's Reconnect, once, so the scenarios after s8 start connected (run 8's s7 inherited
            # a dead channel). Never part of s8's verdict.
            out["channel_wait"] = str(exc)[:300]
            try:
                out["owner_reconnect"] = self.win.api_status(
                    "POST", f"/api/peer-links/{self.link_id}/reconnect", {}).get("status")
                until(self.channel_up, 240, label="the channel up after the owner's Reconnect")
            except Exception as exc2:  # evidence only
                out["channel"] = f"not up: {type(exc2).__name__}: {exc2}"[:400]
                return out
        out["channel"] = self._s8_view()
        return out

    # -- S7 Quit/restart, Panic, Revoke -------------------------------------------------------------
    def _s7_observe(self) -> dict:
        """One observation of the live channel and its ssh.exe: the Windows card, one strict process read, the card
        again (``_s7_observed`` judges it). ``owned``: the owned ssh.exe of that read by PID and creation time; ``None``
        with ``read_error`` when the read failed (R12: a failed read was taken for an empty list)."""
        out: dict = {"view_a": self._s8_view()}
        try:
            procs = ssh_processes()
            out["read_at"] = time.time()
            out["rows"] = procs  # the CIM rows as read (R13: kept raw beside every verdict)
            out["owned"] = [process_identity(p) for p in owned_ssh(self.link16, exclude=self.foreign, procs=procs)]
        except ProcessReadError as exc:
            out.update(owned=None, read_error=str(exc)[:400])
        out["view_b"] = self._s8_view()
        return out

    def _s7_ready(self, stop: str) -> dict:
        """Right before ``stop``: observations until one is consistent (the card up in one session around a strict read
        that names an owned ssh.exe), at most 240 s x slow. The last observation is returned either way; the stop
        follows it at once and ``judge_s7`` fails an inconsistent one."""
        last: dict = {}

        def consistent():
            nonlocal last
            last = self._s7_observe()
            return last if not _s7_observed(stop, last) else None

        try:
            until(consistent, 240, step=2.0, label=f"the live channel and its ssh.exe right before {stop}")
        except AssertionError as exc:
            last = {**last, "wait": str(exc)[:300]}
        return last

    def _s7_read(self, observed=()) -> dict:
        """One strict process read: the owned ssh.exe it shows and which of ``observed`` (identities) still run, a row
        of an observed PID with an unknown creation time counting as running (``still_running``); the CIM rows as
        read (``rows``). A failed read is retried for 30 s x slow, then recorded as ``read_error`` without ``read_at``
        (never as an empty list)."""
        errors: list = []

        def read():
            try:
                return (ssh_processes(),)  # a tuple: an empty process list is an answer, not a retry
            except ProcessReadError as exc:
                errors.append(str(exc)[:300])
                return None

        try:
            procs = until(read, 30, step=2.0, label="a successful process read")[0]
        except AssertionError:
            return {"read_error": errors[-1] if errors else "no read", "read_errors": len(errors)}
        return {"read_at": time.time(), "read_errors": len(errors),
                "owned_left": [process_identity(p) for p in owned_ssh(self.link16, exclude=self.foreign, procs=procs)],
                "observed_left": still_running(observed, procs), "rows": procs}

    def _s7_read_after(self, observed, timeout: float) -> dict:
        """Strict reads after a stop until one shows no owned ssh.exe and none of ``observed`` (at most ``timeout`` x
        slow). The last successful read is returned either way (a failed one only when none succeeded)."""
        last: dict = {}

        def ended():
            nonlocal last
            got = self._s7_read(observed)
            if _num(got.get("read_at")) or not _num(last.get("read_at")):
                last = got
            return got if (_num(got.get("read_at")) and got.get("owned_left") == []
                           and got.get("observed_left") == []) else None

        try:
            until(ended, timeout, step=2.0, label="no owned ssh.exe left")
        except AssertionError as exc:
            last = {**last, "wait": str(exc)[:300]}
        return last

    def _s7_window(self, observed, seconds: float) -> dict:
        """Strict reads every 5 s for ``seconds`` (the restart after Panic): every owned ssh.exe any read showed, and
        any of ``observed`` still running. A read that failed for 30 s makes the window unread (``read_error``)."""
        owned, left, rows, reads = [], [], [], 0
        end = time.monotonic() + seconds
        while True:
            got = self._s7_read(observed)
            if not _num(got.get("read_at")):
                return {**got, "reads": reads, "rows_seen": rows}
            reads += 1
            owned += [p for p in got["owned_left"] if p not in owned]
            left += [p for p in got["observed_left"] if p not in left]
            rows += [p for p in got.get("rows") or [] if p not in rows][:max(0, 200 - len(rows))]  # distinct, bounded
            if time.monotonic() >= end:
                return {"read_at": got["read_at"], "owned_left": owned, "observed_left": left, "reads": reads,
                        "rows_seen": rows}
            time.sleep(5.0)

    def s7_quit_panic_revoke(self, ev: dict) -> None:
        """The product's own Quit, restart, Panic, restart after Panic, Revoke: each ends exactly the owned ssh.exe.
        Right before Quit and before Panic the channel is observed up in one session around a strict process read
        that names its owned ssh.exe (``_s7_ready``); after each stop a strict read must show none of them (PID and
        creation time) and no owned ssh.exe; Revoke must answer 200. A failed process read is a failure, never an empty
        list (R12: s7 passed on a PowerShell failure and on Revoke's 503). Two foreign ssh.exe hold live sessions
        throughout: an unrelated one and a mimic whose command line names the link, so only PID custody, never a
        command-line match, may decide what the product ends. ``judge_s7`` decides after every stage and at the end."""
        scratch = pathlib.Path(os.environ.get("RUNNER_TEMP") or str(self.out))
        base = [SYSTEM_SSH, "-N", "-o", "BatchMode=yes"]
        procs: dict = {}

        def stage() -> None:
            problems = judge_s7(ev, final=False)
            ev["problems"] = problems
            assert not problems, "; ".join(problems)[:3800]

        try:
            until(self.channel_up, 240, label="channel up before Quit")
            mimic_log = str(scratch / f"mimic-{self.link16}.log")
            for name, argv in (("unrelated", [*base, ALIAS]),
                               ("mimic: link16 in its command line", [*base, "-E", mimic_log, ALIAS])):
                proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL)
                procs[proc.pid], self.foreign[proc.pid] = proc, name
            time.sleep(5 * SLOW)
            ev["foreign"] = {name: pid for pid, name in self.foreign.items()}
            self.foreign_alive(procs, "connecting (harness: a foreign session could not be held)")
            ev["before_quit"] = before = self._s7_ready("Quit")
            assert not _s7_observed("Quit", before), "; ".join(_s7_observed("Quit", before))
            ev["quit"] = self.win.quit_graceful(120)
            ev["after_quit"] = self._s7_read_after(before.get("owned"), 30)
            stage()
            self.foreign_alive(procs, "Quit")
            self.win.start()
            until(self.channel_up, 240, label="confirmed link reopened after restart")
            ev["before_panic"] = before = self._s7_ready("Panic")
            assert not _s7_observed("Panic", before), "; ".join(_s7_observed("Panic", before))
            ev["panic"] = self.win.api_status("POST", "/api/command", {"cmd": "/panic"}).get("status")
            # Panic ends the server by itself (server_control.execute_panic_stop: stops, settlement, then the flag
            # and the saved controls, then os._exit(99)). Run 4 killed it 0.3 s after /panic, before that
            # persistence, so the restart had no Panic to keep: a harness kill, not the product's Panic.
            ev["panic_exit"] = self.win.wait_exit(90 * SLOW)
            ev["after_panic"] = self._s7_read_after(before.get("owned"), 30)
            stage()
            self.foreign_alive(procs, "Panic")
            self.win.start()
            ev["after_panic_restart"] = self._s7_window(before.get("owned"), 20 * SLOW)
            try:
                ev["channel_after_panic_restart"] = self._channel_view()
            except Exception as exc:  # evidence only
                ev["channel_after_panic_restart"] = f"unreadable: {exc}"
            stage()
            try:
                revoke = self.win.api_status("POST", f"/api/peer-links/{self.link_id}/revoke", {})
                ev["revoke"] = {"status": revoke.get("status"), "body": revoke.get("body")}
            except Exception as exc:  # judged: an unanswered Revoke fails
                ev["revoke"] = {"status": None, "error": f"{type(exc).__name__}: {exc}"[:400]}
            try:
                until(lambda: not any(n.startswith("l-") for n in self.win.info().get("state_peer", [])), 30,
                      label="descriptor removed on revoke")
                ev["descriptor_removed"] = True
            except AssertionError as exc:  # judged
                ev["descriptor_removed"] = str(exc)[:300]
            ev["after_revoke"] = self._s7_read_after((), 30)
            self.foreign_alive(procs, "Revoke")
            problems = judge_s7(ev)
            ev["problems"] = problems
            assert not problems, "; ".join(problems)[:3800]
        finally:
            for proc in procs.values():
                proc.kill()
            self.foreign.clear()

    # -- negatives ---------------------------------------------------------------------------
    def n1_second_account(self, ev: dict) -> None:
        import negatives

        self.expect_active("before N1")
        negatives.second_account(self, ev)  # writes into ev as it goes: run 4 lost the evidence on the first assert

    def n2_config_forwards(self, ev: dict) -> None:
        import negatives

        ev.update(negatives.config_forwards(self))

    def n3_door_port_held(self, ev: dict) -> None:
        import negatives

        negatives.door_port_held(self, ev)  # writes into ev as it goes, so a failed assert keeps the samples


DISCLOSURES = [
    "Model calls are a scripted keyless stub on both sides: transport, auth, permissions, queueing, Pause/Stop/"
    "Panic/Revoke and de-duplication are qualified, not live model judgment or Safety decisions. Before each scenario "
    "and each s8 step the harness cancels its own tasks still live on either side, with their children, and waits up "
    "to 60 x slow seconds for them to end (round 16), so no earlier task's late turn meets the next scripts; what it "
    "cancelled is recorded.",
    "The Linux peer is an Ubuntu 24.04 cloud image provisioned in a separate Linux job and booted under QEMU TCG "
    "on the Windows runner (real Linux kernel, real OpenSSH sshd, user-mode networking); not a separate physical "
    "machine, no WAN, NAT, VPN or sleep/wake. The harness's own waits are stretched by --slow for the emulated "
    "guest; the product's timeouts are its own (report.environment has the guest's measured SSH and CLI latency).",
    "Introduction is driven through the owner HTTP API the Circles screen calls, not by clicking the screen.",
    "The Windows side runs as the runner account (an administrator); the negative checks use a separate "
    "temporary non-admin account. A packaged (frozen) Windows build is not exercised.",
    "Quit in s7 and n3 is the product's own Quit (quit on the launcher stop pipe). n3 also kills the server tree "
    "abruptly and asserts the same: every tunnel ssh.exe inherits its own handle to the door listener (an explicit "
    "handle list, round 8), so none may be alive (exit code still 259) while the door's exact address 127.0.0.1:P "
    "is not listening; a 0.0.0.0:P row never counts. Windows closes a terminating process's handles before it "
    "signals the process, so in the abrupt kill a sample with no row while a tunnel still looks alive is tolerated "
    "only inside that teardown (round 17b): the server already signalled before the sample's table read, no LISTEN "
    "row of any owner on port P, and every such tunnel signalled within 0.25 s. Those samples are recorded with "
    "their timings under abrupt.teardown_window, and one whose teardown was not observed leaves n3 NOT PROVEN. "
    "n3's third stop kills the server while the harness holds the "
    "tunnels' Job open through a handle it duplicated from the server: the product never lets a tunnel outlive "
    "its server (kill-on-close), so that window is made by the harness. In it the address stays the door's and a "
    "second account's 0.0.0.0:P listener gets no connection made to 127.0.0.1:P, then gets the control made after "
    "the tunnels end. The branch where an unconfirmed SSH stop keeps the port bound after shutdown is forced only "
    "in the portable test (tests/test_peer_door.py), not here.",
    "S6 kills every owned ssh.exe right after the receiver records the letter and confirms their end by a strict "
    "process read (PID and creation time); the exact moment between acceptance and the sender's receipt is best "
    "effort, not forced by a hook. It passes only with a kill, a new verified session on another ssh.exe, the work "
    "done once (one task, one acceptance row in the receiver's own log), and a fresh exchange both ways across the "
    "new session.",
    "S7 observes the channel up in one session around a strict process read naming its owned ssh.exe right before "
    "Quit and before Panic, and after each stop requires a successful read without them; a failed process read "
    "fails the scenario. Revoke must answer 200.",
    "N1: Windows lets another account bind 0.0.0.0 on the door's port beside the door's exclusive 127.0.0.1 "
    "listener (run 4). N1 measures that such a listener receives no Linux -> Windows connection while the door "
    "listens. That the door's address outlives the process that bound it, for as long as a tunnel ssh.exe holds "
    "its handle, is shown by n3's held stop and the native pytest step (qual-out/native-pytest.*), not by N1.",
    "The native pytest step runs tests/test_peer_door.py, test_peer_win_ssh.py and test_platform_tcp_owner.py on "
    "this runner before the scenarios; it is part of the verdict and fails unless both native H2 tests ran and "
    "passed.",
    "S2's 100 000-character result arrives as the product's bounded preview with the whole payload staged on the "
    "sender (output_delivery.artifact) and a read_next pointer. The scripted sender follows that pointer with "
    "read_file until it holds every character, checks the staged bytes against the artifact's own length and "
    "SHA-256, and reports the length and SHA-256 of the receiver's text inside; the judge compares them exactly "
    "with the text the receiver's script produced. The reading is scripted; a live model's choice to read the whole "
    "payload is not qualified here.",
    "S8 restarts the Linux server (stop the server process tree, start it again on the same data dir; the guest's "
    "sshd and the Windows server keep running): R1 with Windows -> Linux work in flight, R2 with Linux -> Windows "
    "work in flight, R3 idle, R4 and R5 as a burst whose R5 stop is aimed at the restarted server's boot (door "
    "listening, server not ready; up to three attempts, 6 s then 0 s after the previous door was seen listening), "
    "and R6, a restart of the guest's whole qual-side.service unit made only while the side's own /info says its "
    "server boots with the door listening (a sudoers rule installed by the boot seed allows exactly that command), "
    "while the Windows side runs on. In flight means the receiver's first model round is held by the stub's gate, "
    "so the letter was accepted and its work started. Each judged restart is proven by use: after the restarted "
    "door was seen listening and the Linux server is ready, a fresh exchange both ways (Windows asks Linux, Linux "
    "asks Windows, each for a small whole result) must complete. The channel must be back within 60 + 15 + 30 x "
    "slow seconds of the door's earliest listening time (the product's retry backoff cap, its 15 s check interval, "
    "and the TCG guest's SSH and CLI latency). Round 16: when host records show it back in time (the Windows "
    "server's own log line of the link's verified rise, the card's first new verified session, or its first "
    "verified read after a drop it showed) and the restarted Linux server was ready within the same bound, both "
    "replies must arrive within the exchange's own budget, 240 x slow seconds from its start (QUAL-15: the channel "
    "was back 7-12 s after each door listened while the loaded Linux guest took 138-250 s from an L2W submit to the "
    "Windows receiver's start); otherwise (an outage between two checks, a late readiness) both replies must arrive "
    "within the bound, as until round 15. The exchange's observed "
    "latencies are recorded, never judged. No owner API write on either side from the stop to the exchange, and the "
    "Windows card up + return_check_verified + remote code check confirmed at the end. Whether the card ever showed "
    "the drop, and the "
    "sessions before and after, are recorded as facts, not required. A judged R5 stop that did not land in the boot, "
    "or an R6 unit restart the harness could not make in a boot, leaves s8 NOT-PROVEN, never passed. Superseded "
    "stops are not judged by use (the next stop supersedes their return).",
    "S8: a crashed server holds its running work for an explicit Resume (saved_work_hold, auto_resume false). "
    "After the restart's exchange, the harness presses Resume as the owner would only on tasks held with that "
    "reason (one POST per held task, recorded with its answer); a task held for any other reason (owner_restart_hold, "
    "a budget) is left alone and fails s8. The receiver's work must then finish, with one receiver task (the same id "
    "before and after) and one acceptance row for its letter in the receiver's own log, the receiver's whole text "
    "for the accepted run in the sender's final, and over every request of the sender's conversation one delivery "
    "of the result and one run id. The places' standing and their own peer permissions are read before and after "
    "every step and must be known and not change. While a sender's newest result says the channel is down now, the "
    "stub waits 15 s before its next call, as a model would; the product's answers are never changed. Server "
    "output, the guest's journal and the owned ssh.exe PIDs are kept per restart as evidence and are not judged. If "
    "the channel is still down when s8 ends (s8 has failed on that already), the harness presses the owner's "
    "Reconnect once so the scenarios after s8 start connected; that write comes after every restart's window and is "
    "recorded in the restore facts.",
]


def main() -> int:
    global SLOW
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", required=True)
    ap.add_argument("--linux", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of scenario names")
    ap.add_argument("--slow", type=float, default=1.0, help="multiplier for the harness's own waits (TCG guest)")
    args = ap.parse_args()
    SLOW = max(1.0, args.slow)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    run = Run(Ctl(args.win, "windows"), Ctl(args.linux, "linux"), pathlib.Path(args.out))
    run.report["sides"] = {"windows": run.win.info(), "linux": run.lin.info()}
    run.report["environment"] = guest_latency()
    print(f"guest latency: {json.dumps(run.report['environment'])}", flush=True)
    run.save()
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [s for s in only if s not in REQUIRED]
    selected = [name for name in REQUIRED if not only or name in only]
    run.report["selection"] = {"only": only, "selected": selected, "required": list(REQUIRED), "unknown": unknown}
    if not unknown:  # a misspelt name would leave out what it meant to run: nothing runs, the verdict says why
        for name in selected:
            run.scenario(name, getattr(run, name), needs_link=name not in ("s1_intro", "n2_config_forwards"))
    statuses = {k: v["status"] for k, v in run.report["scenarios"].items()}
    passed = bool(statuses) and not unknown and all(statuses.get(name) == "PASS" for name in selected)
    # PARTIAL-PASS: every selected scenario passed, but --only left some required ones out (a short gate run);
    # only PASS qualifies the pair.
    run.report["verdict"] = ("FAIL" if not passed else "PASS" if selected == list(REQUIRED) else "PARTIAL-PASS")
    if unknown:
        run.report["verdict_reason"] = f"unknown scenario names in --only: {unknown}"
    elif run.report["verdict"] == "PARTIAL-PASS":
        run.report["verdict_reason"] = (f"{len(selected)} of {len(REQUIRED)} required scenarios selected; not run: "
                                        f"{[n for n in REQUIRED if n not in selected]}")
    run.save()
    print(json.dumps({"verdict": run.report["verdict"], **statuses}, indent=1))
    return exit_code(run.report["verdict"])


def exit_code(verdict) -> int:
    """0 only for PASS (a full qualification); 2 for PARTIAL-PASS, so a short ``--only`` run never shows as a green
    job (R12 §5); 1 for FAIL and anything else."""
    return 0 if verdict == "PASS" else 2 if verdict == "PARTIAL-PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
