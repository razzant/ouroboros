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

    def submit(self, description: str) -> str:
        return self._call("POST", "/submit", {"description": description, "timeout": 180 * SLOW},
                          timeout=180 * SLOW + 60)["task_id"]

    def run_task(self, description: str, timeout: float = 600) -> dict:
        task_id, timeout = self.submit(description), timeout * SLOW
        out = self._call("POST", "/wait", {"task_id": task_id, "timeout": timeout}, timeout=timeout + 60)
        out["task_id"] = task_id
        return out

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
    product's own 30 s budget), cold then warm. Under TCG a slow CLI is an environment fact, not a product defect."""
    out: dict = {}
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
        if needs_link and not self.link_ok:
            rec.update(status="BLOCKED", reason="no confirmed link (s1 failed)")
        else:
            try:
                fn(rec["evidence"])
                rec["status"] = "PASS"
            except AssertionError as exc:
                rec.update(status="FAIL", reason=str(exc)[:4000])
            except Exception as exc:
                rec.update(status="FAIL", reason=f"{type(exc).__name__}: {exc}"[:4000], trace=traceback.format_exc()[-4000:])
        rec["seconds"] = round(time.monotonic() - started, 1)
        print(f"[{rec['status']}] {name} ({rec['seconds']}s) {rec.get('reason', '')[:300]}", flush=True)
        self.save()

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

    # -- S2 work both ways -------------------------------------------------------------------
    def _work(self, sender: Ctl, receiver: Ctl, sender_place: str, tag: str, read_path: str) -> dict:
        letter = f"Read the synthetic file, ask me which bucket, then return the full report. [{tag}-LETTER]"
        question, answer = f"Which bucket? [{tag}-Q]", f"{tag}-ANSWER bucket alpha"
        marker, final = f"{tag}-RESULT-100K", f"{tag}-FINAL"
        sender.script("assign", place_id=sender_place, letter=letter, answer=answer, expect=marker, final=final)
        receiver.script("ask_then_result", question=question, answer=answer, marker=marker, size=100_000,
                        read_path=read_path)
        before = receiver.calls_since(0)["count"]
        out = sender.run_task(f"Ask the other Ouroboros for the {tag} report. [{tag}-ASSIGN]", timeout=900)
        result = str((out.get("stored") or {}).get("result") or "")
        assert out["row"].get("status") == "completed", out["row"]
        assert final in result and marker in result, result[:600]
        rtexts = "\n".join(receiver.calls_since(before)["texts"])
        return {"sender_task": out["task_id"], "result_len": len(result), "question_seen": question in rtexts,
                "answer_reached_receiver": answer in rtexts, "file_read_ok": "QUAL-FILE-CONTENT" in rtexts}

    def s2_work_both_ways(self, ev: dict) -> None:
        win_file = self.win.write("qual/windows-note.txt", "QUAL-FILE-CONTENT windows synthetic\n")["path"]
        lin_file = self.lin.write("qual/linux-note.txt", "QUAL-FILE-CONTENT linux synthetic\n")["path"]
        ev["windows_to_linux"] = self._work(self.win, self.lin, self.place_win, "W2L", lin_file)
        ev["linux_to_windows"] = self._work(self.lin, self.win, self.place_lin, "L2W", win_file)
        for leg in ("windows_to_linux", "linux_to_windows"):
            assert ev[leg]["answer_reached_receiver"], f"{leg}: the clarification never reached the receiver"
            assert ev[leg]["result_len"] >= 100_000, f"{leg}: the result was cut ({ev[leg]['result_len']})"

    # -- S3 receiver permissions & consciousness Off ----------------------------------------
    def s3_permissions_and_off(self, ev: dict) -> None:
        for receiver, sender, sender_place, own_place, tag in (
                (self.win, self.lin, self.place_lin, self.place_win, "S3W"),
                (self.lin, self.win, self.place_win, self.place_lin, "S3L")):
            receiver.api("POST", f"/api/places/{own_place}", {"peer": {"mine": True, "may_start": False}})
            tasks_before = len(receiver.api("GET", "/api/tasks").get("tasks", []))
            sender.script("assign", place_id=sender_place, letter=f"Start work [{tag}]", answer="-", expect="never",
                          final=f"{tag}-REFUSED")
            out = sender.run_task(f"Ask for work that must be refused [{tag}]", timeout=300)
            text = str((out.get("stored") or {}).get("result") or "")
            ev[f"{tag}_refusal"] = text[:400]
            assert "peer_may_not_start" in text or "refused" in text, text[:400]
            assert len(receiver.api("GET", "/api/tasks").get("tasks", [])) == tasks_before, "a task was created"
            assert receiver.api("GET", "/api/state").get("bg_consciousness_enabled") is False
            calls = receiver.calls_since(0)["count"]
            note = f"Synthetic note while consciousness is Off [{tag}-NOTE]"
            sender.script("send_note", place_id=sender_place, text=note, final=f"{tag}-SENT")
            sent = sender.run_task(f"Send a note [{tag}-SEND]", timeout=300)
            assert f"{tag}-SENT" in str((sent.get("stored") or {}).get("result") or "")
            until(lambda: note in json.dumps(receiver.api("GET", "/api/places/" + own_place + "/rooms")) or
                  self._room_has(receiver, own_place, note), 90, label=f"{tag} note saved")
            assert receiver.calls_since(0)["count"] == calls, "consciousness Off woke a model turn"
            receiver.api("POST", f"/api/places/{own_place}", {"peer": {"mine": True, "may_start": True}})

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
        ev["probes"] = {k: [v.get("status_line") or v.get("error"), v.get("target")] for k, v in results.items()}
        for key, val in results.items():
            line = str(val.get("status_line") or "")
            assert val.get("target"), f"{key}: no channel end to probe ({val.get('error')})"
            assert not line.startswith(("HTTP/1.1 200", "HTTP/1.1 101")), f"{key}: {line}"
        # The -L end is not a sender's verified transport here: the probe proves only that the PEER's door
        # refuses owner routes. Pre-first-byte proof of the -L owner is n1's squatter check.

    # -- S5 Pause + Stop + Reconnect -----------------------------------------------------------
    def s5_pause_stop_reconnect(self, ev: dict) -> None:
        self.win.script("assign", place_id=self.place_win, letter="Long synthetic work [S5]", answer="never-sent",
                        expect="never", final="S5-FINAL", repeat=200)
        self.lin.script("ask_and_hold", question="S5 waiting question", repeat=200)
        task_id = self.win.submit("Start long work on Linux [S5]")
        until(lambda: any("S5 waiting question" in t for t in self.win.calls_since(0)["texts"]), 300,
              label="Linux asked (work accepted)")
        paused = self.win.api_status("POST", f"/api/places/{self.place_win}", {"state": "paused"})
        ev["pause"] = paused.get("status")
        assert paused.get("status") == 200, paused
        self.win.script("send_note", place_id=self.place_win, text="must not pass [S5-PAUSED]", final="S5-NOTE")
        note = self.win.run_task("Send a note while paused [S5-NOTE]", timeout=300)
        ev["note_while_paused"] = str((note.get("stored") or {}).get("result") or "")[:300]
        assert "link_paused" in ev["note_while_paused"] or "refused" in ev["note_while_paused"]
        assert not self._room_has(self.lin, self.place_lin, "must not pass [S5-PAUSED]"), "a paused letter arrived"
        cancel = self.win.api_status("POST", f"/api/tasks/{task_id}/cancel", {"cascade": True})
        ev["stop"] = cancel.get("status")
        lin_tasks = lambda: [t for t in self.lin.api("GET", "/api/tasks").get("tasks", [])  # noqa: E731
                             if "S5" in json.dumps(t)]
        until(lambda: lin_tasks() and all(str(t.get("status")) in ("cancelled", "canceled") for t in lin_tasks()),
              180, label="the Linux work reads back cancelled")
        ev["linux_rows"] = lin_tasks()
        # Reconnect while Paused: drop the channel, then reconnect; the place stays Paused.
        for proc in self.owned():
            subprocess.run(["taskkill", "/F", "/PID", str(proc["ProcessId"])], capture_output=True)
        rec = self.win.api_status("POST", f"/api/peer-links/{self.link_id}/reconnect", {})
        ev["reconnect"] = rec.get("status")
        until(self.channel_up, 180, label="channel up after Reconnect while Paused")
        assert self.peer_place(self.win).get("state") == "paused", "Reconnect un-paused the place"
        self.win.api("POST", f"/api/places/{self.place_win}", {"state": "active"})

    # -- S6 drop without duplicate execution -----------------------------------------------------
    def s6_drop_without_duplicates(self, ev: dict) -> None:
        marker = "S6-RESULT"
        self.win.script("assign", place_id=self.place_win, letter="Synthetic once-only work [S6]", answer="S6-ANSWER",
                        expect=marker, final="S6-FINAL", repeat=200)
        self.lin.script("ask_then_result", question="S6 question", answer="S6-ANSWER", marker=marker, size=2000)
        task_id = self.win.submit("Once-only work [S6]")
        until(lambda: any("Synthetic once-only work" in json.dumps(t) for t in self.lin.api("GET", "/api/tasks")
                          .get("tasks", [])), 300, label="Linux accepted the S6 letter")
        killed = []
        for proc in self.owned():  # drop right after acceptance (receipt may be in flight)
            subprocess.run(["taskkill", "/F", "/PID", str(proc["ProcessId"])], capture_output=True)
            killed.append(proc["ProcessId"])
        ev["killed"] = killed
        until(self.channel_up, 240, label="channel back after the drop (fresh session)")
        out = self.win._call("POST", "/wait", {"task_id": task_id, "timeout": 900 * SLOW}, timeout=900 * SLOW + 60)
        assert out["row"].get("status") == "completed", out["row"]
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
            until(self.owned, 120, label="an owned ssh.exe before Quit")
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
            ev["quit"] = self.win.quit_graceful(120)
            assert ev["quit"].get("graceful"), f"the product's Quit did not finish by itself: {ev['quit']}"
            ev["owned_after_quit"] = self.owned()
            assert not ev["owned_after_quit"], "owned ssh.exe survived Quit"
            self.foreign_alive(procs, "Quit")
            self.win.start()
            until(self.channel_up, 240, label="confirmed link reopened after restart")
            ev["panic"] = self.win.api_status("POST", "/api/command", {"cmd": "/panic"}).get("status")
            until(lambda: not self.owned(), 30, label="Panic ended the owned ssh.exe")
            self.foreign_alive(procs, "Panic")
            self.win.stop()
            self.win.start()
            time.sleep(20)
            ev["owned_after_panic_restart"] = self.owned()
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

        ev.update(negatives.second_account(self))

    def n2_config_forwards(self, ev: dict) -> None:
        import negatives

        ev.update(negatives.config_forwards(self))

    def n3_door_port_held(self, ev: dict) -> None:
        import negatives

        ev.update(negatives.door_port_held(self))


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
    "abruptly and only reports what it saw: a hard crash may free the door port before the Job ends ssh.exe "
    "(ARCHITECTURE ch.09). The branch where an unconfirmed SSH stop keeps the port bound after shutdown is forced "
    "only in the portable test (tests/test_peer_door.py), not here.",
    "S6 drops ssh.exe right after the receiver records the letter; the exact moment between acceptance and "
    "the sender's receipt is best effort, not forced by a hook.",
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
