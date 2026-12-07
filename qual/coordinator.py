#!/usr/bin/env python3
"""Qualification coordinator: drives a native Windows Ouroboros and a Linux Ouroboros (QEMU guest) through
the user scenarios of PLAN.md §5 and writes ``report.json`` after every scenario.

Runs on the Windows runner. Both sides are ``side.py`` processes (keyless servers of the branch under
test, scripted stub models). The Windows server reaches the guest ONLY through the product path:
``ssh.exe`` (System32 OpenSSH) to the alias ``qualpeer`` -> QEMU user-net 127.0.0.1:2222 -> guest sshd.
The coordinator's own control calls to the guest side go to a separate forwarded test port.

Every scenario records PASS / FAIL / BLOCKED with evidence; a failure never stops the next scenario
unless it needs the link the failure broke (then it is BLOCKED with the reason). Exit code: 0 only if
every required scenario passed.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import traceback
import urllib.request

ALIAS = "qualpeer"
SYSTEM_SSH = r"C:\Windows\System32\OpenSSH\ssh.exe"
REQUIRED = ("s1_intro", "s2_work_both_ways", "s3_permissions_and_off", "s4_owner_ui_isolation",
            "s5_pause_stop_reconnect", "s6_drop_without_duplicates", "n1_second_account", "n2_config_forwards",
            "n3_door_port_held", "s7_quit_panic_revoke")  # s7 revokes the link, so it runs last
ENDED = ("completed", "failed", "cancelled", "canceled", "interrupted")  # a task row that runs no more
SLOW = 1.0  # --slow: the harness's own waits stretch with the emulated guest; the product's timeouts never do


class Ctl:
    """One side's control API (side.py)."""

    def __init__(self, url: str, name: str) -> None:
        self.url, self.name = url.rstrip("/"), name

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
        return self._call("POST", "/api", {"method": method, "path": path, "payload": payload})

    def api_status(self, method: str, path: str, payload=None) -> dict:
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
                                                                    size=100_000, read_path=read_path)))
        before = receiver.calls_since(0)["count"]
        out = sender.run_task(f"Ask the other Ouroboros for the {tag} report. [{tag}-ASSIGN]", timeout=900)
        result = str((out.get("stored") or {}).get("result") or "")
        rtexts = "\n".join(receiver.calls_since(before)["texts"])
        leg = {"sender_task": out["task_id"], "sender_final": result[:400], "question_seen": question in rtexts,
               "answer_reached_receiver": answer in rtexts, "file_read_ok": "QUAL-FILE-CONTENT" in rtexts}
        # The sender's final names what the product reported about the result it delivered (scripts._delivery):
        # the 100 000 characters are the receiver's final, so only the product's own count says they all arrived.
        for key in ("total_chars", "complete", "inline_chars"):
            got = re.search(rf"\b{key}=(\S+)", result)
            leg[key] = got[1] if got else None
        assert out["row"].get("status") == "completed", out["row"]
        assert final in result and marker in result, result[:600]
        return leg

    def s2_work_both_ways(self, ev: dict) -> None:
        win_file = self.win.write("qual/windows-note.txt", "QUAL-FILE-CONTENT windows synthetic\n")["path"]
        lin_file = self.lin.write("qual/linux-note.txt", "QUAL-FILE-CONTENT linux synthetic\n")["path"]
        ev["windows_to_linux"] = self._work(self.win, self.lin, self.place_win, "W2L", lin_file)
        ev["linux_to_windows"] = self._work(self.lin, self.win, self.place_lin, "L2W", win_file)
        for leg in ("windows_to_linux", "linux_to_windows"):
            got = ev[leg]
            assert got["answer_reached_receiver"], f"{leg}: the clarification never reached the receiver"
            delivered = got["total_chars"] if got["total_chars"] not in (None, "?") else got["inline_chars"]
            assert delivered not in (None, "?") and int(delivered) >= 100_000, f"{leg}: the result was cut: {got}"
            assert got["complete"] != "false", f"{leg}: the product reported an incomplete delivery: {got}"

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
    only = {s for s in args.only.split(",") if s}
    for name in REQUIRED:
        if only and name not in only:
            continue
        run.scenario(name, getattr(run, name), needs_link=name not in ("s1_intro", "n2_config_forwards"))
    statuses = {k: v["status"] for k, v in run.report["scenarios"].items()}
    run.report["verdict"] = "PASS" if statuses and all(s == "PASS" for s in statuses.values()) else "FAIL"
    run.save()
    print(json.dumps(statuses, indent=1))
    return 0 if run.report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
