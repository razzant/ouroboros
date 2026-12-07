#!/usr/bin/env python3
"""Qualification coordinator: drives a native Windows Ouroboros and a Linux Ouroboros (QEMU guest) through
the user scenarios of PLAN.md §5 and writes ``report.json`` after every scenario.

Runs on the Windows runner. Both sides are ``side.py`` processes (keyless servers of the branch under
test, scripted stub models). The Windows server reaches the guest ONLY through the product path:
``ssh.exe`` (System32 OpenSSH) to the alias ``qualpeer`` -> QEMU user-net 127.0.0.1:2222 -> guest sshd.
The coordinator's own control calls to the guest side go to a separate forwarded test port.

Every scenario records PASS / FAIL / BLOCKED with evidence; a failure never stops the next scenario
unless it needs the link the failure broke (then it is BLOCKED with the reason). Verdict: PASS when every
required scenario ran and passed; PARTIAL-PASS when ``--only`` selected some and each of those passed (a short
gate run, which does not qualify the pair); FAIL otherwise, also for an unknown name in ``--only``. Exit code 0
only for PASS or PARTIAL-PASS.
"""
from __future__ import annotations

import argparse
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
        """Scripts per task: ``(tag, name, args)``; a turn goes to the first script whose tag is in its user text."""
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

    def calls_marked(self, since: int, mark: str) -> dict:
        """Per stub call after ``since``: tool calls made, results carrying ``mark``, letters sent, run ids seen."""
        return self._call("GET", f"/calls?since={int(since)}&mark={urllib.parse.quote(mark, safe='')}&brief=1")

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


def ps_json(script: str) -> list:
    """PowerShell -> JSON list (Windows facts: processes, ACLs)."""
    out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                          f"$r = @({script}); ConvertTo-Json -Depth 4 -Compress -InputObject $r"],
                         capture_output=True, text=True, timeout=120)
    try:
        val = json.loads(out.stdout or "[]")
    except ValueError:
        return [{"error": out.stdout[-500:] + out.stderr[-500:]}]
    return val if isinstance(val, list) else [val]


def ssh_processes() -> list:
    """Every ssh.exe on this machine with its parent and command line."""
    return ps_json("Get-CimInstance Win32_Process -Filter \"Name='ssh.exe'\" | "
                   "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine")


def owned_ssh(link16: str, exclude=()) -> list:
    """ssh.exe processes whose command line names the link, minus the harness's own foreign ones (by PID)."""
    return [p for p in ssh_processes() if isinstance(p, dict) and link16 and link16 in str(p.get("CommandLine") or "")
            and p.get("ProcessId") not in set(exclude)]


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


# -- pure judges (no network: review/fix9-evidence simulates them) ---------------------------------------------------
S2_SIZE = 100_000  # characters of the receiver's result in s2


def judge_s2_leg(name: str, leg: dict) -> list:
    """Problems of one s2 direction; none means the sender holds exactly the text the receiver produced (run 11: the
    product's counts alone could not say so, because a large result arrives as a bounded preview). Fail-closed: a
    missing or unparsed fact is a problem."""
    out = []
    if leg.get("answer_reached_receiver") is not True:
        out.append(f"{name}: the clarification never reached the receiver")
    via = leg.get("via")
    if via not in ("inline", "read_next"):
        out.append(f"{name}: the sender did not hold the whole result (via={via}): {str(leg.get('sender_final'))[:300]!r}")
    if via == "read_next" and leg.get("artifact_sha_ok") != "True":
        out.append(f"{name}: the staged payload read through read_next did not match the artifact's own length and "
                   f"SHA-256 (artifact_sha_ok={leg.get('artifact_sha_ok')})")
    expected_chars, expected_sha = leg.get("expected_chars"), leg.get("expected_sha256")
    if (not expected_sha or expected_chars is None or leg.get("full_chars") != str(expected_chars)
            or leg.get("full_sha256") != expected_sha):
        out.append(f"{name}: the received text is not the receiver's: {leg.get('full_chars')} chars, sha256 "
                   f"{leg.get('full_sha256')}; expected {expected_chars} chars, sha256 {expected_sha}")
    return out


S8_CHECK_INTERVAL = 15.0  # peer_ssh: an up holder checks its channel every 15 s
S8_BACKOFF_CAP = 60.0  # peer_ssh._wait_after_failure: a failed rise is retried after 1 s, doubling to at most 60 s
S8_PATIENCE = 15.0  # the stub's thinking time after a "channel down now" answer (side.py QualGate)
S8_DOOR_CAP = 600.0  # seconds a restarted Linux server may take until its letters door listens
S8_BURST_GAP = 18.0  # run 8: the third stop came 17.8 s after the second restart's door listened (06:38:06.853 -> :24.633)
S8_HOLD_TIMEOUT = 2400.0  # a held receiver round waits at most this long for the scenario's release
S8_WORK_TIMEOUT = 420.0  # x SLOW: the sender's wait for its result once the channel is back
S8_PERMISSION_KEYS = ("place_state", "link_state", "peer", "remote_may_start", "code_check", "revoked_at",
                      "remote_unknown_at")
# Server output lines kept per restart as evidence (never judged): the channel, its holder, ssh, the door, the link.
S8_LOG_RE = re.compile(r"peer_(?:ssh|win_ssh|channel|door|link)|channel|holder|ssh|door|link_unknown|rise|letter",
                       re.IGNORECASE)


def s8_bound() -> float:
    """Seconds after the restarted Linux door listens within which the Windows channel must be up and verified again:
    one full retry backoff, one check interval, and the TCG guest's SSH and CLI latency (30 s, stretched by --slow)."""
    return S8_BACKOFF_CAP + S8_CHECK_INTERVAL + 30.0 * SLOW


def s8_fresh_up(view) -> bool:
    """The Windows card shows a channel the product verified both ways: up, ``return_check_verified`` (the Linux door's
    call back over -R reached the Windows door), the remote code check confirmed, and no failed latest check."""
    return (isinstance(view, dict) and not view.get("unreadable") and view.get("state") == "up"
            and view.get("subreason") == "return_check_verified" and view.get("remote_code_check") == "confirmed"
            and not view.get("last_check"))


def s8_broken(view, before) -> bool:
    """The card left the verified state it had before the stop: not up, a failed latest check, another session, or a
    new ``since`` (it changes only when state, reason or subreason change). An unreadable card proves nothing."""
    if not isinstance(view, dict) or view.get("unreadable") or not isinstance(before, dict):
        return False
    if view.get("state") != "up" or view.get("last_check"):
        return True
    return any(before.get(key) and view.get(key) and view.get(key) != before.get(key) for key in ("session", "since"))


def judge_restart(r: dict, bound: float) -> list:
    """Problems of one Linux restart. A judged restart needs: the server stopped, its door seen listening again, an
    observation that the channel went away, then a fresh verified channel after the door listened, within ``bound``,
    and no owner action on either side before that. A superseded restart (the first of a burst) needs the stop, its
    door listening, and the next stop after that."""
    name = str(r.get("label") or "restart")
    out = []
    stop = r.get("stop") if isinstance(r.get("stop"), dict) else {}
    if stop.get("stopped") is not True:
        out.append(f"{name}: the Linux server was not stopped ({stop or 'no answer'})")
    t_stop, door = r.get("t_stop"), r.get("door_listen_at")
    if not isinstance(t_stop, (int, float)):
        out.append(f"{name}: no stop time")
    if not isinstance(door, (int, float)):
        out.append(f"{name}: the restarted Linux door was never seen listening")
        return out
    if r.get("superseded"):
        nxt = r.get("next_stop_at")
        if not isinstance(nxt, (int, float)) or nxt < door:
            out.append(f"{name}: the next restart of the burst did not follow this door's listening ({nxt})")
        return out
    if r.get("owner_actions") != []:
        out.append(f"{name}: owner actions before the channel's return, or none recorded: {r.get('owner_actions')}")
    if not isinstance(r.get("linux_up_at"), (int, float)):
        out.append(f"{name}: the restarted Linux server never became ready ({r.get('linux_up_error')})")
    broke, back = r.get("broke_at"), r.get("returned_at")
    if not isinstance(broke, (int, float)):
        out.append(f"{name}: no observation that the channel went away after the stop, so an up card may be stale")
    if not isinstance(back, (int, float)):
        out.append(f"{name}: the Windows channel was not up and verified again within {bound:.0f} s of the Linux door "
                   f"listening; last card {str(r.get('last_view'))[:400]}")
        return out
    if isinstance(broke, (int, float)) and back < broke:
        out.append(f"{name}: the return was seen before the channel went away")
    if back < door:
        out.append(f"{name}: the return was seen before the restarted door listened")
    elif back - door > bound:
        out.append(f"{name}: the channel returned {back - door:.0f} s after the door listened, above {bound:.0f} s")
    return out


def judge_item(item: dict, bound: float) -> list:
    """Problems of one s8 item: its restarts, and for work in flight that the restart landed inside accepted work and
    that the work was done and delivered exactly once (one receiver task, the same id before and after; the result
    once in the sender's conversation; one run id there; a held round released, not expired; Resume answered)."""
    label = str(item.get("label") or "item")
    restarts = item.get("restarts") if isinstance(item.get("restarts"), list) else []
    out = [] if restarts else [f"{label}: no restart recorded"]
    for r in restarts:
        out += judge_restart(r, bound)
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
    if work.get("delivered") != 1:
        out.append(f"{label}: the result reached the sender's conversation {work.get('delivered')} times, not once")
    runs = work.get("runs")
    if not isinstance(runs, list) or len(runs) != 1:
        out.append(f"{label}: the sender's conversation was shown runs {runs}, not exactly one")
    resumed = work.get("resumed")
    if not isinstance(resumed, list):
        out.append(f"{label}: the saved work's Resume was not recorded")
    for res in resumed or []:
        if res.get("status") != 200 or (res.get("body") or {}).get("ok") is not True:
            out.append(f"{label}: Resume of the saved task {res.get('task_id')} answered {res.get('status')}: "
                       f"{str(res.get('body'))[:300]}")
    return out


def judge_s8(ev: dict, bound: float) -> list:
    """s8 problems: at least three restarts with a judged return, work in flight in each direction, permissions the
    same at every reading, every item clean, no early stop. Fail-closed throughout."""
    out = []
    items = ev.get("items") if isinstance(ev.get("items"), list) else []
    judged = [r for item in items for r in (item.get("restarts") or []) if not r.get("superseded")]
    if len(judged) < 3:
        out.append(f"{len(judged)} restarts with a judged return; at least three are required")
    flights = {item.get("direction") for item in items if "work" in item}
    for direction in ("windows_to_linux", "linux_to_windows"):
        if direction not in flights:
            out.append(f"no restart with {direction} work in flight")
    readings = ev.get("permissions") if isinstance(ev.get("permissions"), list) else []
    if len(readings) < 2:
        out.append(f"permissions were not read before and after the restarts ({len(readings)} readings)")
    else:
        first = readings[0].get("value")
        for reading in readings:
            value = reading.get("value")
            bad = (not isinstance(value, dict) or set(value) != {"windows", "linux"}
                   or any(not isinstance(v, dict) or "unreadable" in v for v in value.values()))
            if bad or value != first:
                out.append(f"permissions at '{reading.get('when')}' differ from before or are unreadable: {value} "
                           f"(before: {first})")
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
            try:
                fn(rec["evidence"])
                rec["status"] = "PASS"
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
        for key in ("total_chars", "complete", "inline_chars", "via", "artifact_sha_ok", "artifact_chars",
                    "full_chars", "full_sha256", "read_calls"):
            got = re.search(rf"\b{key}=(\S+)", result)
            leg[key] = got[1] if got else None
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

    # -- S6 drop without duplicate execution -----------------------------------------------------
    def s6_drop_without_duplicates(self, ev: dict) -> None:
        marker = "S6-RESULT"
        self.win.route(("[S6]", "assign", dict(place_id=self.place_win, letter="Synthetic once-only work [S6-LETTER]",
                                               answer="S6-ANSWER", expect=marker, final="S6-FINAL")), repeat=200)
        self.lin.route(("[S6-LETTER]", "ask_then_result", dict(question="S6 question", answer="S6-ANSWER",
                                                               marker=marker, size=2000)), repeat=200)
        self.expect_active("before S6")
        task_id = self.win.submit("Once-only work [S6]")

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
        killed = []
        for proc in self.owned():  # drop right after acceptance (receipt may be in flight)
            subprocess.run(["taskkill", "/F", "/PID", str(proc["ProcessId"])], capture_output=True)
            killed.append(proc["ProcessId"])
        ev["killed"] = killed
        until(self.channel_up, 240, label="channel back after the drop (fresh session)")
        out = self.win.wait(task_id, 900 * SLOW)
        ev["sender_final"] = str((out.get("stored") or {}).get("result") or "")[:400]
        assert out["row"].get("status") == "completed", out["row"]
        # Run 4 passed without reading the result; the receiver's answer must have come back once.
        assert f"S6-FINAL: {marker}" in ev["sender_final"], ev["sender_final"]
        rows = [t for t in self.lin.api("GET", "/api/tasks").get("tasks", []) if "Synthetic once-only work" in json.dumps(t)]
        ev["linux_tasks"] = len(rows)
        assert len(rows) == 1, f"expected exactly one task on Linux, saw {len(rows)}"

    # -- S8 Linux restarts with work in flight ---------------------------------------------------------
    def s8_linux_restart_reconnect(self, ev: dict) -> None:
        """Five restarts of the Linux server (run 8: the guest's systemd restarted the Linux side five times and the
        Windows channel never came back): R1 with Windows -> Linux work in flight, R2 with Linux -> Windows work in
        flight, R3 idle, then R4 and R5 as a burst, R5 18 s after R4's door listened, as run 8's third restart came.
        After each judged restart the Windows channel must be up and verified again with no owner action, within
        ``s8_bound()`` of the restarted door listening; the work in flight must be done and delivered exactly once;
        the places' permissions never change. ``judge_s8`` decides from the record, and unknown evidence fails."""
        bound = s8_bound()
        ev.update(bound_s=bound, check_interval_s=S8_CHECK_INTERVAL, backoff_cap_s=S8_BACKOFF_CAP,
                  patience_s=S8_PATIENCE, burst_gap_s=S8_BURST_GAP, items=[], permissions=[])
        self.expect_active("before S8")
        ev["card_at_start"] = until(lambda: self._s8_view() if s8_fresh_up(self._s8_view()) else None, 240,
                                    label="a verified channel before S8")
        ev["permissions"].append({"when": "before", "value": self._s8_permissions()})
        self.win.owner_log = self.lin.owner_log = log = []  # every owner API write the harness makes, timed
        ev["owner_writes"] = log
        try:
            for ctl in (self.win, self.lin):
                ev[f"{ctl.name}_gate"] = ctl.gate(patience=S8_PATIENCE)
            steps = (("R1", lambda: self._s8_work("R1", "windows_to_linux", ev["items"])),
                     ("R2", lambda: self._s8_work("R2", "linux_to_windows", ev["items"])),
                     ("R3", lambda: self._s8_idle("R3", ev["items"])),
                     ("R4+R5", lambda: self._s8_burst("R4", "R5", ev["items"])))
            for name, step in steps:
                item = step()
                ev["permissions"].append({"when": f"after {name}", "value": self._s8_permissions()})
                lost = [p for r in item.get("restarts") or [] for p in judge_restart(r, bound)]
                if lost:  # the channel did not come back: the next restarts could prove nothing more
                    ev["aborted"] = f"after {name}: {lost[0]}"[:1500]
                    break
                until(lambda: s8_fresh_up(self._s8_view()), 240, label=f"a verified channel after {name}")
        except Exception as exc:  # the record so far stays; the judge names what is missing
            ev["aborted"] = f"{type(exc).__name__}: {exc}"[:1500]
            ev["trace"] = traceback.format_exc()[-3000:]
        finally:
            ev["restore"] = self._s8_restore()
            self.win.owner_log = self.lin.owner_log = None
        stops = [r.get("t_stop") for item in ev["items"] for r in item.get("restarts") or []]
        ev["intervals_s"] = [round(b - a, 1) for a, b in zip(stops, stops[1:])
                             if isinstance(a, (int, float)) and isinstance(b, (int, float))]
        problems = judge_s8(ev, bound)
        ev["problems"] = problems
        assert not problems, "; ".join(problems)[:3800]

    def _s8_work(self, label: str, direction: str, items: list) -> dict:
        """One restart with work in flight: the receiver's first model round is held by the stub's gate (the letter
        accepted, its work started), the Linux server restarts and the channel's return is judged; then the round is
        released and the work the restart saved is resumed. The sender must end with the result, exactly once."""
        tag = f"S8{label}"
        w2l = direction == "windows_to_linux"
        sender, receiver = (self.win, self.lin) if w2l else (self.lin, self.win)
        letter_tag, assign_tag, marker, final = f"[{tag}-LETTER]", f"[{tag}-ASSIGN]", f"{tag}-RESULT", f"{tag}-FINAL"
        work: dict = {"letter_tag": letter_tag, "marker": marker, "final_tag": final}
        item = {"label": label, "direction": direction, "work": work, "restarts": []}
        items.append(item)  # kept whatever happens below
        sender.route((assign_tag, "assign", dict(place_id=self.place_win if w2l else self.place_lin,
                                                 letter=f"Synthetic work across a Linux restart {letter_tag}",
                                                 answer="", expect=marker, final=final)), repeat=400)
        receiver.route((letter_tag, "plain_final", dict(final=f"{marker}\nSynthetic result of the {tag} work.")),
                       repeat=400)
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
        restart = self._s8_restart(f"{label} ({direction} in flight)")
        item["restarts"].append(restart)
        if judge_restart(restart, s8_bound()):
            return item  # the channel did not come back: nothing more can be judged here
        work["gate_after"] = receiver.gate_release(remove=False)
        work["saved"], work["resumed"] = self._s8_resume_saved(self.lin, (letter_tag, assign_tag))
        out = sender.wait(task_id, S8_WORK_TIMEOUT * SLOW)
        work["sender_status"] = str((out.get("row") or {}).get("status") or "")
        work["sender_final"] = str((out.get("stored") or {}).get("result") or "")[:600]
        work["receiver_tasks_after"] = self._s8_tasks(receiver, letter_tag)
        work.update(self._s8_conversation(sender, since, marker, letter_tag))
        return item

    def _s8_idle(self, label: str, items: list) -> dict:
        item = {"label": label, "direction": "idle", "restarts": []}
        items.append(item)
        item["restarts"].append(self._s8_restart(f"{label} (idle)"))
        return item

    def _s8_burst(self, first: str, second: str, items: list) -> dict:
        """Run 8's burst: a restart, then another ``S8_BURST_GAP`` seconds after the first one's door listened. The
        first one's return is not judged (the second stop supersedes it); the second one's is."""
        item = {"label": f"{first}+{second}", "direction": "idle burst", "restarts": []}
        items.append(item)
        early = self._s8_restart(f"{first} (idle, first of a burst)", gap=S8_BURST_GAP)
        early["superseded"] = True
        item["restarts"].append(early)
        if not isinstance(early.get("door_listen_at"), (int, float)):
            return item  # its door never listened: judge_restart says so
        late = self._s8_restart(f"{second} (idle, {S8_BURST_GAP:.0f} s after {first}'s door listened)")
        early["next_stop_at"] = late.get("t_stop")
        item["restarts"].append(late)
        return item

    def _s8_restart(self, label: str, gap: float = 0.0) -> dict:
        """Stop the Linux server and start it again on the same data dir without waiting (``/start_async``), then
        watch both sides (``_s8_watch``)."""
        r: dict = {"label": label}
        before = self._s8_view()
        r["card_before"] = before
        r["ssh_before"] = self._s8_pids()
        r["win_stdio_mark"] = self._s8_stdio_size(self.win)
        r["lin_stdio_mark"] = self._s8_stdio_size(self.lin)
        r["t_stop"] = time.time()
        try:
            r["stop"] = self.lin.stop()
            r["start_async"] = self.lin.start_async()
        except Exception as exc:  # recorded; the judge reads the missing facts
            r["restart_error"] = f"{type(exc).__name__}: {exc}"[:600]
            return r
        self._s8_watch(r, before, gap)
        if not gap:  # the door may listen (and the channel return) before the server's readiness: the owner API reads
            try:  # that follow need the server ready, the first of a burst is stopped while it boots on purpose
                until(lambda: self.lin.info().get("up"), S8_DOOR_CAP / SLOW, step=2.0,
                      label="the restarted Linux server ready")
                r["linux_up_at"] = time.time()
            except AssertionError as exc:
                r["linux_up_error"] = str(exc)[:400]
        return r

    def _s8_watch(self, r: dict, before: dict, gap: float) -> None:
        """Poll the Windows card and the Linux door every 2 s from the stop: when the restarted door listens, when the
        card shows the channel gone, when it is up and verified again (``s8_fresh_up``) after both, or the bound runs
        out. With ``gap`` (the first restart of a burst) it stops ``gap`` seconds after the door listened. Then the
        evidence: owned ssh.exe PIDs, both servers' output since the stop, the guest's journal, the door's sockets."""
        bound = s8_bound()
        t0 = r["t_stop"]
        r.update(door_listen_at=None, broke_at=None, returned_at=None, bound_s=bound)
        timeline: list = []
        last_row = None
        view: dict = {}
        while True:
            now = time.time()
            view = self._s8_view()
            lin = self._s8_linux_facts()
            if r["door_listen_at"] is None and lin.get("door_listening"):
                r["door_listen_at"] = now
            if r["broke_at"] is None and s8_broken(view, before):
                r["broke_at"] = now
            row = {"win": {k: view[k] for k in ("state", "reason", "subreason", "since", "last_check", "next_retry_at",
                                                "session", "remote_code_check", "unreadable") if view.get(k)},
                   "lin": lin}
            if row != last_row:
                timeline.append({"t": round(now - t0, 1), **row})
                last_row = row
            door = r["door_listen_at"]
            if door is None:
                if now > t0 + S8_DOOR_CAP:
                    break
            elif gap > 0:
                if now >= door + gap:
                    break
            elif r["broke_at"] is not None and s8_fresh_up(view):
                r["returned_at"] = now
                break
            elif now > door + bound:
                break
            time.sleep(2.0)
        upto = r["returned_at"] or time.time()
        log = self.win.owner_log
        r["owner_actions"] = None if log is None else [a for a in log if t0 < a["t"] <= upto]
        r["last_view"] = view
        r["timeline"] = timeline[-300:]
        r["ssh_after"] = self._s8_pids()
        r["win_log"] = self._s8_log(self.win, r["win_stdio_mark"])
        r["lin_log"] = self._s8_log(self.lin, r["lin_stdio_mark"])
        r["journal"] = self._s8_journal((r.get("stop") or {}).get("at"))
        try:
            info = self.lin.info()
            r["door"] = {key: info.get(key) for key in ("door_sock", "door_dir_mtimes", "up", "booting", "last_boot")}
        except Exception as exc:  # evidence only
            r["door"] = {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}

    def _s8_view(self) -> dict:
        """The Windows Circles card's channel with the link's session id; ``unreadable`` when it cannot be read."""
        try:
            link = self.peer_place(self.win).get("link") or {}
        except Exception as exc:  # a fact of the timeline
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        view = dict(link.get("channel") or {})
        view["session"] = link.get("channel_session")
        return view

    def _s8_linux_facts(self) -> dict:
        """The Linux side as the restart leaves it: server up or booting, whether its letters door listens, and the
        opener's rise sockets in the door directory (a new ``r-<link16>-<session>.sock`` is a rise that reached sshd)."""
        try:
            info = self.lin.info()
        except Exception as exc:  # a fact of the timeline
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:160]}
        sock = info.get("door_sock") if isinstance(info.get("door_sock"), dict) else {}
        return {"up": info.get("up"), "booting": info.get("booting"), "boot": (info.get("last_boot") or {}).get("state"),
                "door_listening": sock.get("listening") is True,
                "rise_sockets": sorted(n for n in (info.get("door_dir_mtimes") or {}) if n.startswith("r-"))}

    def _s8_permissions(self) -> dict:
        """Both places' standing and permissions for this link; any change across the restarts fails s8."""
        out: dict = {}
        for ctl in (self.win, self.lin):
            try:
                place = self.peer_place(ctl)
                link = place.get("link") or {}
                out[ctl.name] = {"place_state": place.get("state"), "link_state": link.get("state"),
                                 "peer": link.get("peer"), "remote_may_start": link.get("remote_may_start"),
                                 "code_check": link.get("code_check"), "revoked_at": link.get("revoked_at"),
                                 "remote_unknown_at": link.get("remote_unknown_at")}
            except Exception as exc:  # judged: an unreadable reading fails s8
                out[ctl.name] = {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        return out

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
    def _s8_log(ctl: Ctl, mark) -> dict:
        """The server's own output on ``ctl`` since ``mark``: lines about the channel and its holder, and the tail."""
        try:
            got = ctl.stdio(int(mark or 0))
        except Exception as exc:  # evidence only
            return {"unreadable": f"{type(exc).__name__}: {exc}"[:200]}
        lines = str(got.get("text") or "").splitlines()
        return {"since": got.get("since"), "size": got.get("size"), "lines": len(lines),
                "matched": [line[:400] for line in lines if S8_LOG_RE.search(line)][-150:],
                "tail": [line[:400] for line in lines[-30:]]}

    @staticmethod
    def _s8_journal(at) -> dict:
        """The guest's journal of qual-side.service from 5 s before the stop (guest clock), over the alias."""
        since = f"@{int(at) - 5}" if isinstance(at, (int, float)) else "-15min"
        remote = f"journalctl -u qual-side --no-pager -o short-iso-precise --since {since} | tail -n 200"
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
        """The tagged tasks on ``ctl``: list status, stored status and the stored hold (``resource_limit``)."""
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
        """The tagged tasks on ``ctl`` as the restart left them, and the task's own Resume for each one the product
        holds for an explicit Resume (stored ``resource_limit.status`` ``budget_hold``: a crashed server's running
        work, ``saved_work_hold``). The restarted server may still be restoring its saved work when it answers, so the
        rows are read every 5 s until one is held, every one has ended, or ``60 x slow`` seconds pass (work the product
        resumed by itself is then left running). Resume comes only after the channel's return was judged."""
        started = time.monotonic()
        while True:
            rows = self._s8_saved_rows(ctl, tags)
            if any(row["held"] for row in rows) or (rows and all(row["status"] in ENDED for row in rows)) \
                    or time.monotonic() - started > 60 * SLOW:
                break
            time.sleep(5.0)
        resumed = []
        for row in rows:
            if row["held"]:
                res = ctl.api_status("POST", f"/api/tasks/{row['id']}/resume",
                                     {"reason": "qualification s8: resume the work a Linux restart saved"})
                resumed.append({"task_id": row["id"], "status": res.get("status"), "body": res.get("body")})
        return {"rows": rows, "seconds": round(time.monotonic() - started, 1)}, resumed

    @staticmethod
    def _s8_conversation(sender: Ctl, since: int, marker: str, letter_tag: str) -> dict:
        """The sender's own conversation (the stub calls whose letters name ``letter_tag``): in its last call, how many
        results carry ``marker`` and which run ids it was shown; the most letters any of its calls had sent."""
        got = sender.calls_marked(since, marker)
        letters = got.get("letters") or []
        mine = [i for i, sent in enumerate(letters) if any(letter_tag in text for text in sent)]
        if not mine:
            return {"delivered": None, "runs": None, "letters_max": 0, "conversation_calls": 0}
        last = mine[-1]
        return {"delivered": (got.get("marked") or [])[last] if last < len(got.get("marked") or []) else None,
                "runs": (got.get("runs") or [])[last] if last < len(got.get("runs") or []) else None,
                "letters_max": max(sum(1 for text in letters[i] if letter_tag in text) for i in mine),
                "conversation_calls": len(mine), "tools_last": (got.get("tools") or [[]])[last]
                if last < len(got.get("tools") or []) else None}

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
    def s7_quit_panic_revoke(self, ev: dict) -> None:
        """The product's own Quit, restart, Panic, restart after Panic, Revoke: each ends exactly the owned ssh.exe.
        Two foreign ssh.exe hold live sessions throughout: an unrelated one and a mimic whose command line names the
        link, so only PID custody, never a command-line match, may decide what the product ends."""
        scratch = pathlib.Path(os.environ.get("RUNNER_TEMP") or str(self.out))
        base = [SYSTEM_SSH, "-N", "-o", "BatchMode=yes"]
        procs: dict = {}
        try:
            # Run 8 passed s7 with no owned ssh.exe before the Quit: the channel was down, and the ssh.exe an earlier
            # wait here saw was gone 20 s later. Each stop below is proven on the channel's own ssh.exe or not at all.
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
            ev["owned_before_quit"] = [p["ProcessId"] for p in self.owned()]
            assert ev["owned_before_quit"], "no owned ssh.exe right before the Quit, so its end by the Quit is not proven"
            ev["quit"] = self.win.quit_graceful(120)
            assert ev["quit"].get("graceful"), f"the product's Quit did not finish by itself: {ev['quit']}"
            ev["owned_after_quit"] = self.owned()
            assert not ev["owned_after_quit"], "owned ssh.exe survived Quit"
            self.foreign_alive(procs, "Quit")
            self.win.start()
            until(self.channel_up, 240, label="confirmed link reopened after restart")
            ev["owned_before_panic"] = [p["ProcessId"] for p in self.owned()]
            assert ev["owned_before_panic"], "no owned ssh.exe right before Panic, so its end by Panic is not proven"
            ev["panic"] = self.win.api_status("POST", "/api/command", {"cmd": "/panic"}).get("status")
            # Panic ends the server by itself (server_control.execute_panic_stop: stops, settlement, then the flag
            # and the saved controls, then os._exit(99)). Run 4 killed it 0.3 s after /panic, before that
            # persistence, so the restart had no Panic to keep: a harness kill, not the product's Panic.
            ev["panic_exit"] = self.win.wait_exit(90 * SLOW)
            assert ev["panic_exit"].get("exited"), f"the server did not end by itself after Panic: {ev['panic_exit']}"
            assert ev["panic_exit"].get("rc") == 99, f"the server ended, not by Panic's exit code 99: {ev['panic_exit']}"
            until(lambda: not self.owned(), 30, label="Panic ended the owned ssh.exe")
            self.foreign_alive(procs, "Panic")
            self.win.start()
            time.sleep(20)
            ev["owned_after_panic_restart"] = self.owned()
            try:
                ev["channel_after_panic_restart"] = self._channel_view()
            except Exception as exc:  # evidence only
                ev["channel_after_panic_restart"] = f"unreadable: {exc}"
            assert not ev["owned_after_panic_restart"], "restart after Panic reopened SSH without the owner"
            revoke = self.win.api_status("POST", f"/api/peer-links/{self.link_id}/revoke", {})
            ev["revoke"] = revoke.get("status")
            until(lambda: not any(n.startswith("l-") for n in self.win.info().get("state_peer", [])), 30,
                  label="descriptor removed on revoke")
            assert not self.owned()
            self.foreign_alive(procs, "Revoke")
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
    "Panic/Revoke and de-duplication are qualified, not live model judgment or Safety decisions.",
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
    "is not listening; a 0.0.0.0:P row never counts. n3's third stop kills the server while the harness holds the "
    "tunnels' Job open through a handle it duplicated from the server: the product never lets a tunnel outlive "
    "its server (kill-on-close), so that window is made by the harness. In it the address stays the door's and a "
    "second account's 0.0.0.0:P listener gets no connection made to 127.0.0.1:P, then gets the control made after "
    "the tunnels end. The branch where an unconfirmed SSH stop keeps the port bound after shutdown is forced only "
    "in the portable test (tests/test_peer_door.py), not here.",
    "S6 drops ssh.exe right after the receiver records the letter; the exact moment between acceptance and "
    "the sender's receipt is best effort, not forced by a hook.",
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
    "S8 restarts the Linux server five times (stop the server process tree, start it again on the same data dir; "
    "the guest's sshd and the Windows server keep running): R1 with Windows -> Linux work in flight, R2 with "
    "Linux -> Windows work in flight, R3 idle, R4 and R5 as a burst (R5 18 s after R4's restarted door listened, as "
    "run 8's third restart came). In flight means the receiver's first model round is held by the stub's gate, so "
    "the letter was accepted and its work started. After each judged restart the Windows card must leave the "
    "verified state and come back to up + return_check_verified + remote code check confirmed, with no owner API "
    "write on either side in between, within 60 + 15 + 30 x slow seconds of the restarted door listening (the "
    "product's retry backoff cap, its 15 s check interval, and the TCG guest's SSH and CLI latency). R4's own "
    "return is not judged because R5's stop supersedes it.",
    "S8: a crashed server holds its running work for an explicit Resume (saved_work_hold, auto_resume false). "
    "After the channel's return was judged, the harness presses that task's Resume as the owner would (one POST "
    "per held task, recorded with its answer). The receiver's work must then finish, with one receiver task (the "
    "same id before and after), the result in the sender's final, delivered once to the sender's conversation, "
    "and one run id there. The places' standing and permissions are read before and after every step and must "
    "not change. While a sender's newest result says the channel is down now, the stub waits 15 s before its next "
    "call, as a model would; the product's answers are never changed. Server output, the guest's journal and the "
    "owned ssh.exe PIDs are kept per restart as evidence and are not judged. If the channel is still down when s8 "
    "ends (s8 has failed on that already), the harness presses the owner's Reconnect once so the scenarios after s8 "
    "start connected; that write comes after every restart's window and is recorded in the restore facts.",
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
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
