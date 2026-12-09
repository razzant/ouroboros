#!/usr/bin/env python3
"""One side of the Windows↔Linux qualification pair: a keyless Ouroboros server plus its stub model.

Runs on the Windows runner (``--role windows``) and inside the Linux QEMU guest (``--role linux``)
from a checkout of the branch under test. It reuses the repository's own keyless E2E stand
(``tests/system_e2e/harness.py``: ``ScriptedStubModel``, ``keyless_settings``, ``start_server``),
so the server, its letters door, its peer links and its SSH holder are the product's code paths;
only the model is scripted.

A small control API lets ``coordinator.py`` drive the scenario. It is TEST HARNESS ONLY:
- it binds 127.0.0.1 on Windows; in the guest it binds the guest interface that QEMU forwards
  to the runner's 127.0.0.1 only (``hostfwd=tcp:127.0.0.1:...``), never a public address;
- it carries synthetic data only and holds no credential;
- the product's channel never uses it (scenario 4 checks the product ports, not this one).

Endpoints (JSON in, JSON out):
  GET  /info                   data_dir, base_url, door facts, ssh pids, model-call count
  POST /api {method,path,payload,status}   the side's own owner API (status=true returns status+body)
  POST /script {name,args,repeat} or {routes:[{tag,name,args}],repeat}   set the stub's script from qual/scripts.py
                                           (index reset); routes pick a script per turn by a tag in its own task
                                           (its first user message; scripts.route)
  POST /submit {description,timeout}  start a root task, returns task_id once RUNNING
  POST /wait {task_id,timeout} wait for the terminal row and the durable result; a row not ended in the window
                               comes back with its current state (``row.current``)
  GET  /calls?since=N          model-call transcript texts after index N; with ``mark`` (and ``tag``) per call the
                               deliveries carrying it, their ids, the letters sent, the run ids shown, the task opening
                               (and whether its own task names ``tag``); ``brief=1`` leaves the texts out
  GET  /events?type=K          rows of the server's own ``logs/events.jsonl`` of type K (ids, reason codes, time)
  GET  /turns?tag=T            (round 16) per conversation the stub answered (whose own task names T): when its first
                               and last scripted request arrived on this side's clock, the run its own receipt names
                               and when each terminal state of a run was first shown to it (``TurnLog``)
  POST /write {relpath,text}   write a synthetic file under the side's data dir
  POST /stop, POST /start      stop / start the server process tree (same data dir); /stop also stops a server that
                               an asynchronous start is still booting, and answers with guest-clock times
  POST /start_async            start the server without waiting for it (s8); /info shows ``booting``, ``last_boot``
  POST /gate {tag,timeout}     hold the first model round of the conversation tagged ``tag`` (the E2E stand's
                               ``ModelGate``), so a restart provably lands inside accepted work; /gate_release ends it
  GET  /stdio?since=N          the server's own output (``server-stdio.log``) from byte N
  GET  /stop_receipt           (Linux, R6) this side's PID and the receipt the side before it wrote when the unit's
                               SIGTERM stopped it: door and readiness probed after the signal, before its server stopped
  POST /door_probe {...}       raw HTTP through a channel socket/port with chosen headers (scenario 4)
  POST /quit_graceful {timeout}  the product's own Quit: ``quit\n`` on the server's launcher stop pipe
  POST /wait_exit {timeout}    wait for the server to exit by itself (Panic), then reap what is left
  POST /quit                   stop everything and exit
WP7 (Suite B and the same-computer pair; additive, Suite A never calls them; answered in every phase):
  GET  /link_row?link_id=L     this side's registry row of link L, every key whose name is not secret-like
  GET  /door_identity          the door certificate's SHA-256 as this installation's PEM on disk names it
  POST /tls_probe {...}        one request through a channel end that speaks TLS (the v3 doors; ``own_end_of``: the end
                               this side itself sends link L to): the certificate it presented, whether it is the
                               ``pin``, and only then (or with ``send_unpinned``) one HTTP request, with this side's
                               own link headers when ``link_id`` is given
  POST /tcp_banner {host,port} the first line a TCP port sends (the guest reaching the Windows sshd at 10.0.2.2:22)
  GET  /procs?needle=N         (POSIX) every process whose command line names N: pid, parent, start ticks, uid
  POST /kill {pid,start,needle}  (POSIX) SIGKILL one process, only if pid, start ticks and needle still match
  POST /ssh_keygen {name}      (POSIX) an ed25519 key of this account in ~/.ssh (made once), its public line
  POST /ssh_alias {...}        (POSIX) one ``Host`` block in ~/.ssh/config and its own known_hosts file
  POST /ssh_run {alias,command,timeout}  (POSIX) one BatchMode ssh command and its exit code and output

Observability (run 1's side left no line at all and was gone when the job ended): the first line is printed
before any import of the checkout; the control API answers ``/info`` from the start with ``phase``, ``error``
and the tail of the server's own output (``server-stdio.log`` under ``--root``); a startup failure stays
readable there instead of ending the process; ``faulthandler`` writes native crashes and, while startup runs,
all thread stacks every ``--stack-every`` seconds to stderr. Run it with ``python -u``.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import time

_T0 = time.monotonic()


def say(message: str) -> None:
    """One timestamped line on stdout AND stderr (both are kept by the workflow), flushed at once."""
    line = f"[side {time.strftime('%H:%M:%S', time.gmtime())}Z +{time.monotonic() - _T0:.1f}s] {message}"
    for stream in (sys.stdout, sys.stderr):
        try:
            print(line, file=stream, flush=True)
        except (OSError, ValueError):
            pass


say(f"process up pid={os.getpid()} python={sys.executable} argv={sys.argv[1:]}")
faulthandler.enable(file=sys.stderr, all_threads=True)

import argparse  # noqa: E402 - after the first line on purpose
import json  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
import urllib.error  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from urllib.parse import parse_qs, urlparse  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
STOP_RECEIPT = "qual-stop-receipt.json"  # under --root: what a side stopped by SIGTERM saw at the signal (R6)


class Side:
    def __init__(self, repo: pathlib.Path, root: pathlib.Path, role: str, ready_timeout: float = 900.0) -> None:
        self.repo, self.root, self.role, self.ready_timeout = repo, root, role, ready_timeout
        self.lock = threading.Lock()
        self.server = None
        self.booting = None  # the server an asynchronous start is booting: s8 may stop it before it is ready
        self.starts, self.last_boot = 0, {}
        self.stub = None
        self.gate = None  # QualGate on the stub, armed by /gate (s8)
        self.turn_log = TurnLog()  # round 16: what each scripted conversation was shown, and when (/turns)
        self.phase, self.error = "created", ""
        self.stdio = root / "server-stdio.log"
        self.previous_stop = read_json(root / STOP_RECEIPT)  # the receipt the side before this one left (R6)
        self.signalled = False

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        say(f"phase: {phase}")

    def boot(self) -> None:
        """Import the checkout, start the stub and the server; a failure is kept in ``error`` (``/info``)."""
        try:
            self.set_phase("importing the checkout's E2E stand")
            sys.path.insert(0, str(self.repo))
            sys.path.insert(0, str(HERE))
            os.environ.setdefault("OUROBOROS_E2E_DEEP", "mock")
            from tests.system_e2e import harness  # noqa: E402 - the checkout under test

            import scripts  # noqa: E402

            scripts.use_stand(harness)  # round 16: the stub reads each turn without the local host notice
            self.h, self.scripts = harness, scripts
            self.set_phase("starting the scripted stub model")
            self.stub = harness.ScriptedStubModel()
            self.stub.__enter__()
            self.settings = harness.keyless_settings(self.stub, OUROBOROS_MAX_WORKERS=4)
            self.set_phase(f"starting the server (its output: {self.stdio})")
            self.start()
            self.set_phase("up")
        except BaseException as exc:  # noqa: BLE001 - kept for /info and printed; the control API stays up
            self.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            self.set_phase("failed")
            say(f"boot failed: {self.error}")

    # -- lifecycle -------------------------------------------------------------------------
    def start(self) -> dict:
        """Start the server and wait until it is ready. The boot runs outside the lock, so ``/stop`` can end it."""
        with self.lock:
            if self.server is not None:
                return {"base_url": self.server.base_url}
            if self.booting is not None:
                raise RuntimeError(f"a start is still booting: {self.last_boot}")
            server = self._begin_boot()
        self._boot(server)
        with self.lock:
            if self.server is server:
                return {"base_url": server.base_url}
        raise RuntimeError(f"the server did not start: {self.last_boot}")

    def start_async(self) -> dict:
        """Start the server and answer at once; ``/info`` shows the boot (``booting``, ``last_boot``) and the door."""
        with self.lock:
            if self.server is not None:
                return {"started": False, "why": "already up", "base_url": self.server.base_url}
            if self.booting is not None:
                return {"started": False, "why": "already booting", "boot": dict(self.last_boot)}
            server = self._begin_boot()
        threading.Thread(target=self._boot, args=(server,), name="qual-boot", daemon=True).start()
        return {"started": True, "boot": dict(self.last_boot), "at": time.time()}

    def _begin_boot(self):
        """Under the lock: a new server object on the same data dir (its own new port), marked as booting."""
        server = make_qual_server(self.h, self.repo, self.root, dict(self.settings), self.stdio)
        self.booting = server
        self.starts += 1
        self.last_boot = {"n": self.starts, "state": "booting", "started_at": time.time(), "port": server.port}
        return server

    def _boot(self, server) -> None:
        """Start ``server`` without the lock and publish the outcome: up, failed, or stopped while booting."""
        try:
            server.start(ready_timeout=self.ready_timeout)
        except BaseException as exc:  # noqa: BLE001 - kept in last_boot; the control API stays up
            with self.lock:
                if self.booting is server:
                    self.booting = None
                self.last_boot.update(state="stopped while booting" if server.qual_cancelled else "failed",
                                      ended_at=time.time(), error=f"{type(exc).__name__}: {exc}"[:600],
                                      trace=traceback.format_exc()[-3000:])
            say(f"server boot ended without readiness: {type(exc).__name__}: {exc}"[:400])
            return
        with self.lock:
            published = self.booting is server and not server.qual_cancelled
            if published:
                self.booting, self.server = None, server
                self.last_boot.update(state="up", ready_at=time.time(), pid=getattr(server.proc, "pid", None))
        if not published:  # a /stop took it while readiness ended; that stop ends it
            return
        if self.role == "linux":
            self._install_remote_cli_wrapper()
        if self.phase == "stopped":
            self.set_phase("up")

    def quit_graceful(self, timeout: float) -> dict:
        """The product's Quit (launcher stop pipe); falls back to the harness stop when it does not exit."""
        with self.lock:
            server, self.server = self.server, None
        if server is None:
            return {"stopped": False}
        self.set_phase("stopped")
        return server.quit_graceful(timeout)

    def stop(self) -> dict:
        """Stop the running server, or the one an asynchronous start is still booting (s8 lands its third restart
        there, as the guest's systemd did in run 8). Times are this machine's clock (the guest's, on Linux), so the
        coordinator reads the journal and the server's output for exactly this window."""
        at = time.time()
        with self.lock:
            server, self.server = self.server, None
            booting, self.booting = self.booting, None
        target = server or booting
        if target is not None:
            self.set_phase("stopped")
        leftovers = target.qual_stop() if target is not None else []
        if booting is not None:
            with self.lock:
                self.last_boot.update(state="stopped while booting", ended_at=time.time())
        return {"stopped": target is not None, "was_booting": booting is not None,
                "pid": getattr(getattr(target, "proc", None), "pid", None), "port": getattr(target, "port", None),
                "leftovers": [str(x) for x in (leftovers or [])], "at": at, "done_at": time.time()}

    def stop_receipt(self) -> dict:
        """``GET /stop_receipt``: this side's process and the receipt the side before it left when the unit's SIGTERM
        stopped it (``signal_stop``; ``None`` when it left none)."""
        return {"pid": os.getpid(), "previous_stop": self.previous_stop}

    def signal_stop(self, signum: int, at: float, snap: tuple, exit_=os._exit) -> None:
        """R6 (round 15): the unit's stop. With ``KillMode=mixed`` SIGTERM reaches only this process, so its server is
        untouched until this side stops it. Before anything is stopped, the state after the signal is probed and kept
        in ``--root/qual-stop-receipt.json``: this side's PID, the signal and its time ``at`` (this machine's clock),
        what the handler read at the signal (``snap``: the server, the server an asynchronous start was booting, and
        ``last_boot``), whether the letters door listened (``door``, read at ``door_at``) and whether the server was
        ready by the product's own contract (``ready_probe``, read at ``probed_at``). Then the server is stopped, the
        receipt is rewritten with the stop's answer (``stop``, ``stopped_at``) and the process exits. The next side
        shows the receipt (``/stop_receipt``) and the coordinator binds it to the PID it read before the restart."""
        server, booting, last_boot = snap
        receipt: dict = {"pid": os.getpid(), "signal": int(signum), "signal_at": at, "side_up": server is not None,
                         "side_booting": booting is not None, "phase": self.phase, "boot": last_boot}
        try:
            from ouroboros import peer_channel

            receipt["door"] = unix_door_facts(peer_channel.resolve_door_dir(self.root / "data") / "door.sock")
        except Exception as exc:  # noqa: BLE001 - recorded; the coordinator fails closed on it
            receipt["door"] = {"listening": None, "unreadable": f"{type(exc).__name__}: {exc}"[:300]}
        receipt["door_at"] = time.time()
        receipt["ready_probe"] = (ready_probe(self.h, server or booting) if hasattr(self, "h")
                                  else {"ready": None, "why": "the checkout was not imported"})
        receipt["probed_at"] = time.time()
        path = self.root / STOP_RECEIPT
        try:
            write_json(path, receipt)
            receipt["stop"] = self.stop()
            receipt["stopped_at"] = time.time()
            write_json(path, receipt)
            say(f"SIGTERM: stop receipt {json.dumps(receipt, default=str)[:1500]}")
        except BaseException as exc:  # noqa: BLE001 - the receipt says what it could; the process ends either way
            say(f"SIGTERM: the stop receipt failed: {type(exc).__name__}: {exc}")
        finally:
            exit_(0)

    def wait_exit(self, timeout: float) -> dict:
        """Wait for the server to end by itself, never signalling it (Panic ends with its own exit code after it
        persisted its flag and controls; run 4 killed it 0.3 s after /panic). Only then is the rest reaped."""
        server = self.server
        if server is None or getattr(server, "proc", None) is None:
            return {"exited": False, "rc": None, "why": "no server"}
        started = time.monotonic()
        try:
            rc = server.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"exited": False, "rc": None, "seconds": round(time.monotonic() - started, 1)}
        with self.lock:
            if self.server is server:
                self.server = None
        self.set_phase("stopped")
        leftovers = server.stop()  # the process is gone: this reaps restart successors and Job members only
        return {"exited": True, "rc": rc, "seconds": round(time.monotonic() - started, 1),
                "leftovers": [str(x) for x in (leftovers or [])]}

    def _install_remote_cli_wrapper(self) -> None:
        """The Windows opener runs ``ouroboros link …`` here over SSH; PATH's first ``ouroboros`` must reach
        THIS server's data dir (``_remote_cli_cmd`` prefers ``$HOME/.local/bin``)."""
        bin_dir = pathlib.Path.home() / ".local" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        wrapper = bin_dir / "ouroboros"
        exe = pathlib.Path(sys.executable).parent / "ouroboros"
        target = f'"{exe}"' if exe.exists() else f'"{sys.executable}" -m ouroboros.cli'
        text = ("#!/bin/sh\n"
                f'export OUROBOROS_DATA_DIR="{self.server.data_root}"\n'
                f'cd "{self.repo}" && exec {target} "$@"\n')
        try:
            if wrapper.read_text(encoding="utf-8") == text:
                return  # every s8 restart reaches here; the opener may be running it over SSH right now
        except OSError:
            pass
        staged = bin_dir / f".ouroboros.{os.getpid()}.tmp"
        staged.write_text(text, encoding="utf-8")
        staged.chmod(0o755)
        os.replace(staged, wrapper)  # never a half-written wrapper for a CLI call that lands mid-write

    # -- facts ------------------------------------------------------------------------------
    def info(self) -> dict:
        """Facts of this side. The data dir's door facts come also while the server is down or booting (s8 watches
        the restarted door open and the opener's rise sockets appear); ``now`` is this machine's clock."""
        server, booting, gate = self.server, self.booting, self.gate
        out = {"role": self.role, "up": server is not None, "booting": booting is not None, "phase": self.phase,
               "error": self.error, "calls": len(self.stub.calls) if self.stub is not None else 0, "pid": os.getpid(),
               "uptime_s": round(time.monotonic() - _T0, 1), "ready_timeout": self.ready_timeout, "now": time.time(),
               "starts": self.starts, "last_boot": dict(self.last_boot), "stdio_size": file_size(self.stdio),
               "gate": gate.facts() if gate is not None else None, "server_output_tail": tail(self.stdio, 3000)}
        if not hasattr(self, "h"):  # before the checkout is importable: /info never depends on it
            return out
        data = self.root / "data"
        out["data_dir"] = str(data)
        if server is not None:
            out.update(base_url=server.base_url, server_pid=getattr(server.proc, "pid", None))
        elif booting is not None:
            out.update(booting_port=booting.port, booting_pid=getattr(booting.proc, "pid", None))
        door_dir = None
        try:
            from ouroboros import peer_channel

            door_dir = peer_channel.resolve_door_dir(data)
            out["door_dir"] = str(door_dir)
        except Exception as exc:  # facts only; never fails /info
            out["door_dir"] = f"unreadable: {exc}"
        peer_dir = data / "state" / "peer"
        out["state_peer"] = sorted(p.name for p in peer_dir.iterdir()) if peer_dir.is_dir() else []
        if door_dir is not None and os.name != "nt":
            out["door_dir_mtimes"] = dir_mtimes(door_dir)
            out["door_sock"] = unix_door_facts(door_dir / "door.sock")
        return out

    def stdio_read(self, since: int, cap: int = 400_000) -> dict:
        """The server's own output (``server-stdio.log``, every server generation of this side) from byte ``since``."""
        try:
            with open(self.stdio, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                start = max(0, min(int(since), size))
                fh.seek(start)
                data = fh.read(max(0, min(int(cap), size - start)))
        except OSError as exc:
            return {"size": None, "error": f"{type(exc).__name__}: {exc}"}
        return {"size": size, "since": start, "text": data.decode("utf-8", "replace"),
                "truncated": start + len(data) < size}

    def gate_arm(self, spec: dict) -> dict:
        """Install the stub's gate once, then set its patience and/or arm a hold (see ``QualGate``)."""
        with self.lock:
            if self.gate is None:
                self.gate = QualGate(self.scripts)
            self.stub.gate = self.gate
        if "patience" in spec:
            self.gate.patience = max(0.0, float(spec.get("patience") or 0))
        if spec.get("tag"):
            self.gate.arm(str(spec["tag"]), str(spec.get("after_tool") or ""), float(spec.get("timeout", 900)))
        return self.gate.facts()

    def gate_release(self, remove: bool) -> dict:
        """Release the armed hold (the held rounds then get their scripted answers); ``remove`` takes the gate off."""
        gate = self.gate
        if gate is None:
            return {"gate": None}
        facts = gate.release()
        if remove:
            with self.lock:
                if self.stub is not None and self.stub.gate is gate:
                    self.stub.gate = None
                self.gate = None
            facts["removed"] = True
        return facts

    def api(self, method: str, path: str, payload, want_status: bool) -> dict:
        base = self.server.base_url
        if want_status:
            return self.h._api_status(base, method, path, payload, timeout=180)
        return self.h._api(base, method, path, payload, timeout=180)

    def script(self, name: str, args: dict, repeat: int, routes: list | None = None) -> dict:
        """One named script, or ``routes`` (``[{tag, name, args}]``): each turn goes to the script whose tag its own
        task names (``scripts.route``: the first user message, then the user text without host notices), so a script
        set for one task never answers another task's turns (run 4, S5; QUAL-14: a roster quoting another task's
        tag)."""
        if routes:
            step = self.scripts.route([(str(r["tag"]), self.scripts.FACTORIES[r["name"]](
                self.h.body_text, **(r.get("args") or {}))) for r in routes])
            name = "route:" + ",".join(str(r["tag"]) for r in routes)
        else:
            step = self.scripts.FACTORIES[name](self.h.body_text, **args)
        log, scripts_module = self.turn_log, self.scripts

        def logged(body: dict, _step=step) -> dict:  # round 16: noted, never changing the answer
            at, answer = time.time(), None
            try:
                answer = _step(body)
                return answer
            finally:
                log.note(scripts_module, body, answer, at)

        with self.stub._lock if hasattr(self.stub, "_lock") else self.lock:
            self.stub.script = [logged] * max(1, int(repeat))
            self.stub._script_index = 0
        return {"script": name, "repeat": repeat}

    def submit(self, description: str, timeout: float = 180) -> dict:
        return {"task_id": self.h.submit_running(self.server, description, timeout=timeout)}

    ENDED = ("completed", "failed", "cancelled", "rejected_duplicate")  # server_runner._FINAL_STATUSES
    DURABLE_TAIL_S = 30.0  # the durable read's floor once the row ended at the window's very end

    def wait(self, task_id: str, timeout: float) -> dict:
        """The terminal row, then the durable result, inside ``timeout`` plus at most ``DURABLE_TAIL_S``: the
        coordinator reads ``/wait`` with ``timeout`` + 120 s and always gets an answer. A task that did not end in the
        window comes back at once with its current row (``row.current``), never as the coordinator's socket timeout:
        run 7's s2 and s6 recorded only ``TimeoutError`` because the old durable wait added up to 600 s after it."""
        end = time.monotonic() + timeout
        row = self.server.wait_task(task_id, timeout=timeout)
        if str(row.get("status") or "") not in self.ENDED:
            try:
                current = self.h._api(self.server.base_url, "GET", f"/api/tasks/{task_id}", None, timeout=30)
            except Exception as exc:  # facts only
                current = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            text = json.dumps(current, default=str)
            return {"row": {**row, "current": current if len(text) <= 6000 else text[:6000]},
                    "stored": {"error": f"no terminal row within {timeout:.0f} s"}}
        stored = {}
        try:
            from ouroboros.install_identity import acting_as

            with acting_as(self.server.data_root):
                stored = self.h.wait_durable_result(self.h.ArtifactOracle(self.server.data_root), task_id,
                                                    timeout=min(600.0, max(self.DURABLE_TAIL_S, end - time.monotonic())))
        except Exception as exc:
            stored = {"error": f"{type(exc).__name__}: {exc}"}
        return {"row": row, "stored": stored}

    def calls(self, since: int, mark: str = "", brief: bool = False, tag: str = "") -> dict:
        """Texts of the stub calls after ``since``, per call the tool calls already in that conversation, and its last
        messages whole (``recent``: run 5's saved texts kept only head and tail, not the wake notice between them).
        With ``mark`` (s8): per call, how many results delivered to that conversation carry ``mark`` and one id per
        such delivery (``delivery_ids``), the letters it sent (``delegate_to_ouroboros`` text heads), which name the
        sender's own conversation even when other conversations quote its tag in a host notice, the distinct run ids
        it was shown, and the opening of its own task (``opening``: it names the conversation even in a request whose
        own letter a compaction dropped). With ``tag``: per call, whether its own task (``scripts.own_text``, the first
        user message) names ``tag``; a host notice quoting the tag does not (round 15). ``brief`` leaves out the
        texts."""
        snapshot = list(self.stub.calls)
        bodies = [body for _kind, body in snapshot[since:]]
        out = {"count": len(snapshot), "kinds": [kind for kind, _body in snapshot[since:]],
               "tools": [[name for name, _ in self.scripts.own_calls(b)][-12:] for b in bodies]}
        if not brief:
            out.update(texts=[self.h.body_text(b) for b in bodies],
                       recent=[self.scripts.recent_messages(b) for b in bodies])
        if mark:
            out.update(marked=[self.scripts.delivered_marked(b, mark) for b in bodies],
                       marked_ids=[self.scripts.delivery_ids(b, mark) for b in bodies],
                       letters=[self.scripts.letters(b) for b in bodies],
                       runs=[self.scripts.run_ids(b) for b in bodies],
                       openings=[self.scripts.opening(b) for b in bodies])
        if tag:
            out["tagged"] = [tag in self.scripts.own_text(b) for b in bodies]
        return out

    EVENT_KEYS = ("ts", "type", "task_id", "root_task_id", "letter_id", "place_id", "link_id", "selected_by",
                  "hold_reason")

    def events(self, kind: str) -> dict:
        """The server's own ``logs/events.jsonl`` rows of type ``kind`` (R12: s6 and s8 judge acceptance by the
        receiver's ``peer_letter_accepted`` rows; R13: a Resume by the ``budget_hold_selected`` row it wrote, whose
        ``hold_reason`` is the hold the server released), each cut to its ids, reason codes and time; read from the
        file, so a stopped server's rows are read too."""
        rows = self.h.ArtifactOracle(self.root / "data").events(kind)
        return {"type": kind, "rows": [{key: row.get(key) for key in self.EVENT_KEYS if key in row} for row in rows]}

    def write(self, relpath: str, text: str) -> dict:
        target = (self.server.data_root / relpath).resolve()
        if self.server.data_root.resolve() not in target.parents:
            raise ValueError("write stays under the data dir")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return {"path": str(target)}

    @staticmethod
    def door_probe(spec: dict) -> dict:
        """One raw HTTP/1.1 request through a TCP port or a Unix socket, headers exactly as given."""
        if spec.get("unix_glob"):  # the live -R listen path r-<link16>-<session12>.sock (newest)
            import glob

            found = sorted(glob.glob(spec["unix_glob"]), key=os.path.getmtime)
            if not found:
                return {"sent": False, "error": f"no socket matches {spec['unix_glob']}"}
            spec = {**spec, "unix": found[-1]}
        if spec.get("unix"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # Linux side only
            sock.settimeout(10)
            sock.connect(spec["unix"])
        else:
            sock = socket.create_connection(("127.0.0.1", int(spec["port"])), timeout=10)
        lines = [f"{spec.get('method', 'GET')} {spec['path']} HTTP/1.1"]
        lines += [f"{k}: {v}" for k, v in (spec.get("headers") or {"Host": "peer.localhost"}).items()]
        lines += ["Connection: close", "", ""]
        try:
            sock.sendall("\r\n".join(lines).encode("latin-1"))
            data = b""
            while len(data) < 65536:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        except OSError as exc:
            return {"sent": True, "error": str(exc), "raw": "", "target": spec.get("unix") or spec.get("port")}
        finally:
            sock.close()
        head = data.split(b"\r\n", 1)[0].decode("latin-1", "replace")
        return {"status_line": head, "raw": data[:4000].decode("utf-8", "replace"),
                "target": spec.get("unix") or spec.get("port")}


# -- WP7 host tools: Suite B (the Linux guest opens to the Windows runner) and the same-computer pair ---------------
_SECRET_KEY = re.compile(r"secret|hash|token|password|private", re.IGNORECASE)
_TOKEN = re.compile(r"[A-Za-z0-9_.@-]{1,128}")


def _checkout(side) -> None:
    if str(side.repo) not in sys.path:
        sys.path.insert(0, str(side.repo))


def link_row(side, link_id: str) -> dict:
    """This side's registry row of ``link_id`` (keys whose names look like secrets left out), read from the file the
    server keeps, so a stopped server's row is read too."""
    _checkout(side)
    from ouroboros import peer_link_store
    from ouroboros.install_identity import acting_as

    data = side.root / "data"
    with acting_as(data):
        document = peer_link_store.read_registry(data)
    links = document.get("links") or {}
    row = links.get(link_id)
    if not isinstance(row, dict):
        return {"link_id": link_id, "found": False, "links": sorted(links)[:20], "read_at": time.time()}
    return {"link_id": link_id, "found": True, "read_at": time.time(),
            "row": {key: value for key, value in row.items() if not _SECRET_KEY.search(str(key))}}


def _link_headers(side, link_id: str) -> dict:
    """The headers this installation sends on ``link_id`` (the product's own ``_channel_headers``); never returned."""
    _checkout(side)
    from ouroboros import peer_channel, peer_link_store
    from ouroboros.install_identity import acting_as

    data = side.root / "data"
    with acting_as(data):
        row = peer_link_store.read_registry(data)["links"][link_id]
        return dict(peer_channel._channel_headers(data, link_id, row))


def tls_probe(side, spec: dict) -> dict:
    """One TLS 1.3 connection to a channel end (``unix``/``unix_glob`` path or ``port`` on 127.0.0.1): the presented
    certificate's SHA-256 and whether it is ``pin``. A request is sent only through the pinned certificate (or with
    ``send_unpinned``), carrying this side's own link headers when ``link_id`` is given; the answer's status line and
    head are returned, the headers never."""
    import glob
    import hashlib
    import ssl

    end = str(spec.get("unix") or "")
    out: dict = {"at": time.time()}
    if spec.get("own_end_of"):  # the one end this installation itself sends link L's letters to (sender_target)
        _checkout(side)
        from ouroboros import peer_channel_tls
        from ouroboros.install_identity import acting_as

        with acting_as(side.root / "data"):
            target = peer_channel_tls.sender_target(side.root / "data", str(spec["own_end_of"]))
        if target is None:
            return {**out, "connected": False, "error": "this side names no verified v3 end of that link"}
        out["end_pin"] = target.pin
        end = str(target.endpoint.path or "")
        if not end:
            spec = {**spec, "port": target.endpoint.port}
    if spec.get("unix_glob"):
        found = sorted(glob.glob(str(spec["unix_glob"])), key=os.path.getmtime)
        if not found:
            return {"connected": False, "error": f"no socket matches {spec['unix_glob']}"}
        end = found[-1]
    out["target"] = end or spec.get("port")
    try:
        if end:
            raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            raw.settimeout(15)
            raw.connect(end)
        else:
            raw = socket.create_connection(("127.0.0.1", int(spec["port"])), timeout=15)
    except OSError as exc:
        return {**out, "connected": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    out["connected"] = True
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE  # the pin below is the check
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    try:
        conn = context.wrap_socket(raw, server_hostname="peer.localhost")
    except (OSError, ssl.SSLError) as exc:
        raw.close()
        return {**out, "handshake": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    try:
        der = conn.getpeercert(binary_form=True) or b""
        pin = str(spec.get("pin") or "").lower()
        out.update(handshake=True, version=conn.version(), peer_cert_sha256=hashlib.sha256(der).hexdigest())
        out["pin_ok"] = bool(pin) and out["peer_cert_sha256"] == pin
        if not out["pin_ok"] and not spec.get("send_unpinned"):
            out["sent"] = False
            return out
        headers = {"Host": "peer.localhost", **(spec.get("headers") or {})}
        if spec.get("link_id"):
            headers.update(_link_headers(side, str(spec["link_id"])))
            out["auth"] = "link"
        lines = [f"{spec.get('method', 'GET')} {spec['path']} HTTP/1.1", *(f"{k}: {v}" for k, v in headers.items()),
                 "Connection: close", "", ""]
        conn.sendall("\r\n".join(lines).encode("latin-1"))
        data = b""
        try:
            while len(data) < 65536:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
        except (OSError, ssl.SSLError) as exc:
            out["recv_error"] = f"{type(exc).__name__}: {exc}"[:200]
        out.update(sent=True, status_line=data.split(b"\r\n", 1)[0].decode("latin-1", "replace"),
                   raw=data[:3000].decode("utf-8", "replace"))
        return out
    finally:
        conn.close()


def tcp_banner(spec: dict) -> dict:
    """The first line ``host:port`` sends (an SSH server's version banner)."""
    try:
        sock = socket.create_connection((str(spec["host"]), int(spec["port"])), timeout=20)
    except OSError as exc:
        return {"connected": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    try:
        sock.settimeout(20)
        data = b""
        while b"\n" not in data and len(data) < 512:
            chunk = sock.recv(512)
            if not chunk:
                break
            data += chunk
        return {"connected": True, "banner": data.split(b"\n", 1)[0].decode("latin-1", "replace").strip()}
    except OSError as exc:
        return {"connected": True, "error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        sock.close()


def posix_procs(needle: str = "") -> dict:
    """Every process whose command line names ``needle``: ``ProcessId``, ``ParentProcessId``, ``CreationDate`` (its
    start in clock ticks since boot: the same PID with another start is another process), ``CommandLine``, ``uid``.
    Strict: a ``/proc`` that cannot be listed raises; a process that ended between the listing and its read is not
    one."""
    if os.name == "nt":
        raise RuntimeError("procs: POSIX sides only")
    rows = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as fh:
                argv = [part.decode("utf-8", "replace") for part in fh.read().split(b"\0") if part]
            with open(f"/proc/{entry}/stat", encoding="utf-8", errors="replace") as fh:
                rest = fh.read().rsplit(")", 1)[1].split()
            uid = os.stat(f"/proc/{entry}").st_uid
        except (FileNotFoundError, ProcessLookupError):
            continue
        command = " ".join(argv)
        if needle and needle not in command:
            continue
        rows.append({"ProcessId": int(entry), "ParentProcessId": int(rest[1]), "CreationDate": int(rest[19]),
                     "CommandLine": command, "exe": os.path.basename(argv[0]) if argv else "", "uid": uid})
    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
        boot = fh.read().strip()
    return {"rows": rows, "read_at": time.time(), "boot_id": boot}


def posix_kill(spec: dict) -> dict:
    """SIGKILL one process, only while its PID, start ticks and command line still match what the caller read."""
    pid, start, needle = int(spec["pid"]), spec.get("start"), str(spec.get("needle") or "")
    now = next((row for row in posix_procs("")["rows"] if row["ProcessId"] == pid), None)
    if now is None:
        return {"killed": False, "pid": pid, "why": "no such process"}
    if start is not None and now["CreationDate"] != start:
        return {"killed": False, "pid": pid, "why": f"pid {pid} is another process now ({now['CreationDate']})"}
    if needle and needle not in now["CommandLine"]:
        return {"killed": False, "pid": pid, "why": "its command line does not name the needle"}
    os.kill(pid, signal.SIGKILL)
    return {"killed": True, "pid": pid, "start": now["CreationDate"], "at": time.time()}


def ssh_keygen(spec: dict) -> dict:
    """An ed25519 key of this account (``~/.ssh/<name>``), made once; its public line."""
    name = str(spec.get("name") or "")
    if not _TOKEN.fullmatch(name):
        raise ValueError("a key name is a plain token")
    folder = pathlib.Path.home() / ".ssh"
    folder.mkdir(mode=0o700, exist_ok=True)
    key = folder / name
    if not key.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"qual-{name}", "-f", str(key)],
                       check=True, capture_output=True, timeout=60)
    return {"pub": (folder / f"{name}.pub").read_text(encoding="ascii").strip(), "path": str(key)}


def ssh_alias(spec: dict) -> dict:
    """One ``Host <alias>`` block in ~/.ssh/config (a block of the same alias replaced) and its own known_hosts."""
    alias, host, user, identity = (str(spec.get(k) or "") for k in ("alias", "hostname", "user", "identity"))
    port, known = int(spec.get("port") or 22), str(spec.get("known_hosts_line") or "").strip()
    if not all(_TOKEN.fullmatch(v) for v in (alias, host, user, identity)) or "\n" in known or not known:
        raise ValueError("alias, hostname, user and identity are plain tokens; known_hosts_line is one line")
    folder = pathlib.Path.home() / ".ssh"
    folder.mkdir(mode=0o700, exist_ok=True)
    known_file = folder / f"known_hosts_{alias}"
    known_file.write_text(known + "\n", encoding="ascii")
    known_file.chmod(0o600)
    block = (f"Host {alias}\n  HostName {host}\n  Port {port}\n  User {user}\n  IdentityFile {folder / identity}\n"
             f"  IdentitiesOnly yes\n  UserKnownHostsFile {known_file}\n  StrictHostKeyChecking yes\n")
    config = folder / "config"
    kept, skipping = [], False
    for line in (config.read_text(encoding="utf-8") if config.exists() else "").splitlines(keepends=True):
        if line.strip().lower().startswith("host "):
            skipping = line.split()[1:] == [alias]
        if not skipping:
            kept.append(line)
    text = "".join(kept)
    config.write_text(text + ("" if not text or text.endswith("\n") else "\n") + block, encoding="utf-8")
    config.chmod(0o600)
    return {"config": str(config), "block": block, "known_hosts": str(known_file)}


def ssh_run(spec: dict) -> dict:
    """One ``ssh -o BatchMode=yes <alias> <command>`` of this account: exit code and output."""
    started = time.time()
    try:
        done = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", str(spec["alias"]),
                               str(spec["command"])], capture_output=True, timeout=float(spec.get("timeout", 120)))
    except subprocess.TimeoutExpired:
        return {"rc": None, "error": "timeout", "seconds": round(time.time() - started, 1)}
    return {"rc": done.returncode, "stdout": done.stdout.decode("utf-8", "replace")[-8000:],
            "stderr": done.stderr.decode("utf-8", "replace")[-4000:], "seconds": round(time.time() - started, 1)}


def door_identity(side) -> dict:
    """The door certificate this installation holds on disk (``peer_tls.read_identity``), read without its server."""
    _checkout(side)
    from ouroboros import peer_tls
    from ouroboros.install_identity import acting_as

    data = side.root / "data"
    with acting_as(data):
        identity = peer_tls.read_identity(data)
    return {"cert_sha256": getattr(identity, "cert_sha256", None), "path": getattr(identity, "path", None),
            "read_at": time.time()}


HOST_TOOLS_POST = ("/tls_probe", "/tcp_banner", "/kill", "/ssh_keygen", "/ssh_alias", "/ssh_run")


def host_tool(side, path: str, body: dict) -> dict:
    if path == "/tls_probe":
        return tls_probe(side, body)
    if path == "/tcp_banner":
        return tcp_banner(body)
    if path == "/kill":
        return posix_kill(body)
    if path == "/ssh_keygen":
        return ssh_keygen(body)
    if path == "/ssh_alias":
        return ssh_alias(body)
    return ssh_run(body)


def tail(path: pathlib.Path, size: int) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - size))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def file_size(path: pathlib.Path):
    try:
        return path.stat().st_size
    except OSError:
        return None


def dir_mtimes(path: pathlib.Path) -> dict:
    """``{name: mtime}`` of a directory's entries; the opener's rise sockets ``r-<link16>-<session>.sock`` stay there
    after a rise that reached sshd until a newer session is accepted (run 8's diagnosis read them)."""
    out: dict = {}
    try:
        for entry in os.scandir(path):
            try:
                out[entry.name] = round(entry.stat(follow_symlinks=False).st_mtime, 3)
            except OSError:
                out[entry.name] = None
    except OSError:
        return {}
    return out


def unix_door_facts(path: pathlib.Path) -> dict:
    """Whether the letters door listens on its Unix socket: a connect, closed at once (uvicorn logs nothing for it).
    ``listening`` is ``True`` when the connect is accepted and ``False`` only when it is refused or the socket file is
    missing (a socket file left by a stopped server refuses, so ``exists`` alone never means listening). Any other
    outcome, a timeout first (a listener whose backlog is full), is ``None``: unknown, never closed (round 15, R13: a
    timed-out connect on a door that already listened was read as closed and moved its listening start 99 s later).
    ``connect_error`` names the outcome."""
    facts: dict = {"exists": path.exists()}
    if not facts["exists"]:
        facts["listening"] = False
        return facts
    try:
        facts["mtime"] = round(path.stat().st_mtime, 3)
    except OSError:
        pass
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(2)
    try:
        sock.connect(str(path))
        facts["listening"] = True
    except (ConnectionRefusedError, FileNotFoundError) as exc:
        facts.update(listening=False, connect_error=type(exc).__name__)
    except OSError as exc:
        facts.update(listening=None, connect_error=type(exc).__name__)
    finally:
        sock.close()
    return facts


def ready_probe(h, server) -> dict:
    """The server's readiness by the product's own contract (``supervisor_state_is_ready`` over ``/api/state``):
    ``ready`` from its answer, ``False`` when its port refused the connect (nothing serves it yet), ``None`` when the
    probe could not tell."""
    if server is None:
        return {"ready": None, "why": "no server object"}
    try:
        state = server._state(timeout=3)
    except urllib.error.URLError as exc:
        refused = isinstance(getattr(exc, "reason", None), ConnectionRefusedError)
        return {"ready": False if refused else None, "error": f"{type(exc).__name__}: {exc}"[:300]}
    except ConnectionRefusedError as exc:
        return {"ready": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    except Exception as exc:  # noqa: BLE001 - unknown, never not-ready
        return {"ready": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
    try:
        return {"ready": bool(h.supervisor_state_is_ready(state)), "supervisor_ready": state.get("supervisor_ready")}
    except Exception as exc:  # noqa: BLE001
        return {"ready": None, "error": f"{type(exc).__name__}: {exc}"[:300]}


def write_json(path: pathlib.Path, obj) -> None:
    """``obj`` as ``path``, whole or not at all (a staged file, flushed to disk, then ``os.replace``)."""
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(staged, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(staged, path)


def read_json(path: pathlib.Path):
    """``path``'s JSON; ``None`` when there is no file, ``{"unreadable": why}`` when it cannot be read."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        return {"unreadable": f"{type(exc).__name__}: {exc}"[:300]}


class TurnLog:
    """Round 16: per conversation the stub answered on this side, keyed by its own task (``scripts.own_text``): when
    its first and last scripted request arrived (this side's clock), when the stub first answered it with a delegation
    (``delegated_at``) and with a final (``final_at``), the run its own receipt names (``scripts.receipt_run``) and when
    each terminal state of a run was first shown to it (``scripts.terminal_states``). Facts for the coordinator's
    exchange latencies and s8's sender observations; noting never changes an answer, and a request it cannot read is
    only counted. Bounded: past ``CAP`` conversations the oldest is dropped (counted)."""

    CAP = 3000
    TAG_RE = re.compile(r"\[[A-Z0-9]+(?:-[A-Z0-9]+)*\]")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.convs: dict = {}
        self.unreadable = self.dropped = 0

    def note(self, scripts_module, body: dict, answer=None, now: float | None = None) -> None:
        now = time.time() if now is None else now
        try:
            own = scripts_module.own_text(body)
            receipt = scripts_module.receipt_run(body)
            ended = scripts_module.terminal_states(body)
        except Exception:  # noqa: BLE001 - the step reads the same body and answers or fails on its own
            with self.lock:
                self.unreadable += 1
            return
        key = own[:4000]
        with self.lock:
            conv = self.convs.get(key)
            if conv is None:
                if len(self.convs) >= self.CAP:
                    del self.convs[next(iter(self.convs))]
                    self.dropped += 1
                conv = self.convs[key] = {"own": own[:240], "tags": self.TAG_RE.findall(own)[:12], "first_at": now,
                                          "requests": 0, "receipt_run": "", "runs": {}}
            conv["last_at"] = now
            conv["requests"] += 1
            if receipt and not conv["receipt_run"]:
                conv["receipt_run"], conv["receipt_at"] = receipt, now
            for run, state in ended.items():
                conv["runs"].setdefault(run, {}).setdefault(state, now)
            if isinstance(answer, dict) and answer.get("tool") == "delegate_to_ouroboros":
                conv.setdefault("delegated_at", now)
            elif isinstance(answer, dict) and "final" in answer:
                conv.setdefault("final_at", now)

    def read(self, tag: str = "") -> dict:
        with self.lock:
            convs = [dict(c, runs={r: dict(s) for r, s in c["runs"].items()}) for c in self.convs.values()
                     if not tag or tag in c["tags"] or tag in c["own"]]
            return {"now": time.time(), "matched": len(convs), "conversations": convs[-400:],
                    "unreadable": self.unreadable, "dropped": self.dropped}


class QualGate:
    """The stub's gate (``LoopbackModelServer.do_POST`` calls ``gate(body)`` before its call lock, so nothing here
    blocks the side's other model calls). Two harness behaviours for s8:

    - hold: while armed, every agent request whose own task (``scripts.own_text``, its first user message; never a
      host notice such as the roster of other works, which quotes their tags) carries ``tag`` (and, with
      ``after_tool``, whose conversation already made that tool call) waits until ``release`` or ``timeout``, as the
      E2E stand's ``ModelGate`` holds a round. Unlike ``ModelGate`` a repeated request (the product retrying the
      round) waits too, so the work stays inside that model round until the scenario releases it. Expiry fails the
      request loudly.
    - patience: a request whose newest delivered result is the product's refusal for a channel that is down now
      (``scripts.transient_refusal``) waits ``patience`` seconds before its scripted answer, as a model would before
      asking again. The scripted sender would otherwise spend its step budget in seconds while the restarted
      Linux side is down. The product's answers are never changed; only the stub's thinking time is."""

    def __init__(self, scripts_module) -> None:
        self.scripts = scripts_module
        self.patience = 0.0
        self.lock = threading.Lock()
        self.hold: dict | None = None
        self.holds = 0
        self.patience_waits, self.patience_codes = 0, []

    def arm(self, tag: str, after_tool: str, timeout: float) -> None:
        with self.lock:
            hold = self.hold
            if hold is not None and hold["matched"] and not hold["release"].is_set():
                raise RuntimeError(f"the hold of {hold['tag']} is still holding")
            self.hold = {"tag": tag, "after_tool": after_tool, "timeout": float(timeout), "arrived": threading.Event(),
                         "release": threading.Event(), "matched": 0, "timed_out": False, "armed_at": time.time(),
                         "arrived_at": None, "released_at": None}
            self.holds += 1

    def release(self) -> dict:
        hold = self.hold
        if hold is not None and not hold["release"].is_set():
            hold["released_at"] = time.time()
            hold["release"].set()
        return self.facts()

    def facts(self) -> dict:
        hold = self.hold
        out = {"patience": self.patience, "patience_waits": self.patience_waits,
               "patience_codes": list(self.patience_codes[-8:]), "holds": self.holds}
        if hold is not None:
            out["hold"] = {key: hold[key] for key in ("tag", "after_tool", "timeout", "matched", "timed_out",
                                                       "armed_at", "arrived_at", "released_at")}
            out["hold"].update(arrived=hold["arrived"].is_set(), released=hold["release"].is_set())
        return out

    def _matches(self, hold: dict, body: dict) -> bool:
        try:  # round 16: a request the stand cannot read is not held; its step then fails it loudly (a 500)
            own = self.scripts.own_text(body)
        except Exception:  # noqa: BLE001
            return False
        if not body.get("tools") or hold["tag"] not in own:
            return False
        return not hold["after_tool"] or any(name == hold["after_tool"] for name, _ in self.scripts.own_calls(body))

    def __call__(self, body: dict) -> None:
        hold = self.hold
        if hold is not None and not hold["release"].is_set() and self._matches(hold, body):
            with self.lock:
                hold["matched"] += 1
                first = hold["arrived_at"] is None
                if first:
                    hold["arrived_at"] = time.time()
            hold["arrived"].set()
            if first:
                say(f"gate: holding the model round of {hold['tag']}")
            if not hold["release"].wait(hold["timeout"]):
                hold["timed_out"] = True
                raise TimeoutError(f"QualGate: {hold['tag']} was never released within {hold['timeout']:.0f}s")
            return
        if self.patience > 0:
            code = self.scripts.transient_refusal(body)
            if code:
                with self.lock:
                    self.patience_waits += 1
                    self.patience_codes.append(code)
                time.sleep(self.patience)


class QualServerMixin:
    """The checkout's keyless server, started with its output kept in a file and the launcher stop pipe open.

    ``quit\n`` on that pipe is the product's own ordinary Quit (``server_process``: ``OUROBOROS_LAUNCHER_STOP_STDIN``),
    so ``quit_graceful`` exercises the shutdown path (SSH holders stopped, then the door) that a process kill skips.
    On Windows the base interpreter runs the server, as the repository's UI fixture does: the venv launcher would own
    another PID and Job.

    ``qual_stop`` ends the server also while ``start`` still waits for readiness (s8): the spawn happens under
    ``spawn_lock``, so a stop either lands before it (and nothing is spawned) or after it (and the process exists)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spawn_lock = threading.Lock()
        self.qual_cancelled = False

    def start(self, ready_timeout: float = 600):
        from ouroboros.platform_layer import subprocess_new_group_kwargs

        self._patch_settings_ports()
        env = self._env()
        env["OUROBOROS_LAUNCHER_STOP_STDIN"] = "1"
        env["PYTHONUNBUFFERED"] = "1"  # its own lines reach server-stdio.log as they happen (survives a re-exec)
        python = sys.executable
        if os.name == "nt":
            python = str(getattr(sys, "_base_executable", sys.executable))
            site = pathlib.Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
            if site.is_dir():
                env["PYTHONPATH"] = os.pathsep.join([str(site), env.get("PYTHONPATH", "")])
        self.stdio_path.parent.mkdir(parents=True, exist_ok=True)
        with self.spawn_lock:
            if self.qual_cancelled:
                raise RuntimeError("stopped before the server was spawned")
            with open(self.stdio_path, "ab") as sink:
                sink.write(f"=== qual server start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                           f"port {self.port} python {python} ===\n".encode("utf-8"))
                sink.flush()
                self.proc = subprocess.Popen([python, "server.py"], cwd=str(self.clone), env=env,
                                             stdin=subprocess.PIPE, stdout=sink, stderr=subprocess.STDOUT,
                                             **subprocess_new_group_kwargs())
        say(f"server pid {self.proc.pid} on {self.base_url}; waiting for readiness (<= {ready_timeout:.0f}s)")
        try:
            self._wait_ready(ready_timeout)
        except BaseException:
            if not self.qual_cancelled:  # a qual_stop is already ending the tree
                self.stop()
            raise
        return self

    def qual_stop(self) -> list:
        with self.spawn_lock:
            self.qual_cancelled = True
        return self.stop()

    def quit_graceful(self, timeout: float) -> dict:
        started, proc = time.monotonic(), self.proc
        if proc is None or proc.poll() is not None:
            return {"stopped": False, "rc": None if proc is None else proc.returncode}
        try:
            proc.stdin.write(b"quit\n")
            proc.stdin.flush()
            proc.stdin.close()
        except OSError as exc:
            say(f"stop pipe write failed: {exc}")
        try:
            rc = proc.wait(timeout=timeout)
            return {"stopped": True, "graceful": True, "rc": rc, "seconds": round(time.monotonic() - started, 1)}
        except subprocess.TimeoutExpired:
            leftovers = self.stop()
            return {"stopped": True, "graceful": False, "rc": proc.poll(),
                    "leftovers": [str(x) for x in leftovers or []], "seconds": round(time.monotonic() - started, 1)}


def make_qual_server(h, repo: pathlib.Path, root: pathlib.Path, settings: dict, stdio: pathlib.Path):
    """``harness.start_server``'s server object, not yet started: output kept (``stdio``), stop pipe open, same data
    dir every time (``root/data``), a new port per object."""
    h.assert_settings_keyless(settings)
    settings = {"OUROBOROS_SUBAGENT_WORKTREE_ROOT": str(root / "worktrees"), **settings}
    data_root = root / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    settings_path = data_root / "settings.json"
    h.write_settings_file(settings_path, settings)
    cls = type("QualServer", (QualServerMixin, h.KeylessIsolatedServer), {})
    return cls(repo, data_root, settings_path, stdio_path=stdio)


def start_qual_server(h, repo: pathlib.Path, root: pathlib.Path, settings: dict, stdio: pathlib.Path,
                      ready_timeout: float):
    """``make_qual_server``, started and ready."""
    server = make_qual_server(h, repo, root, settings, stdio)
    server.start(ready_timeout=ready_timeout)
    return server


def serve(side: Side, host: str, port: int, stack_every: float) -> None:
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):  # quiet; the coordinator keeps the record
            return

        def _reply(self, code: int, obj) -> None:
            raw = json.dumps(obj, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            try:
                if url.path == "/info":
                    return self._reply(200, side.info())
                if url.path == "/calls":
                    return self._reply(200, side.calls(int(query.get("since", ["0"])[0]), query.get("mark", [""])[0],
                                                       query.get("brief", ["0"])[0] == "1", query.get("tag", [""])[0]))
                if url.path == "/events":
                    return self._reply(200, side.events(query.get("type", [""])[0]))
                if url.path == "/stdio":
                    return self._reply(200, side.stdio_read(int(query.get("since", ["0"])[0]),
                                                            int(query.get("cap", ["400000"])[0])))
                if url.path == "/stop_receipt":
                    return self._reply(200, side.stop_receipt())
                if url.path == "/turns":
                    return self._reply(200, side.turn_log.read(query.get("tag", [""])[0]))
                if url.path == "/link_row":  # WP7
                    return self._reply(200, link_row(side, query.get("link_id", [""])[0]))
                if url.path == "/procs":  # WP7
                    return self._reply(200, posix_procs(query.get("needle", [""])[0]))
                if url.path == "/door_identity":  # WP7
                    return self._reply(200, door_identity(side))
                return self._reply(404, {"error": "unknown"})
            except Exception as exc:
                return self._reply(500, {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._body()
                if path in HOST_TOOLS_POST:  # WP7: probes and guest SSH set-up, answered in every phase
                    return self._reply(200, host_tool(side, path, body))
                # A stopped side (s7's Quit, n3, every s8 restart) still takes its next start, a stop of a server an
                # asynchronous start is booting, scripts, gates and raw probes; the owner API waits for a server.
                if side.phase != "up" and path not in ("/quit", "/start", "/start_async") and not (
                        side.phase == "stopped" and path in ("/script", "/door_probe", "/stop", "/gate",
                                                             "/gate_release")):
                    return self._reply(503, {"error": f"side not up (phase {side.phase})", "detail": side.error})
                if path == "/api":
                    return self._reply(200, side.api(body["method"], body["path"], body.get("payload"),
                                                     bool(body.get("status"))))
                if path == "/script":
                    return self._reply(200, side.script(body.get("name", ""), body.get("args") or {},
                                                        body.get("repeat", 40), body.get("routes")))
                if path == "/wait_exit":
                    return self._reply(200, side.wait_exit(float(body.get("timeout", 60))))
                if path == "/submit":
                    return self._reply(200, side.submit(body["description"], float(body.get("timeout", 180))))
                if path == "/wait":
                    return self._reply(200, side.wait(body["task_id"], float(body.get("timeout", 300))))
                if path == "/write":
                    return self._reply(200, side.write(body["relpath"], body["text"]))
                if path == "/stop":
                    return self._reply(200, side.stop())
                if path == "/start":
                    return self._reply(200, side.start())
                if path == "/start_async":
                    return self._reply(200, side.start_async())
                if path == "/gate":
                    return self._reply(200, side.gate_arm(body))
                if path == "/gate_release":
                    return self._reply(200, side.gate_release(bool(body.get("remove"))))
                if path == "/door_probe":
                    return self._reply(200, side.door_probe(body))
                if path == "/quit_graceful":
                    return self._reply(200, side.quit_graceful(float(body.get("timeout", 120))))
                if path == "/quit":
                    if side.gate is not None:
                        side.gate.release()
                    self._reply(200, side.stop())
                    done.set()
                    return None
                return self._reply(404, {"error": "unknown"})
            except Exception as exc:
                return self._reply(500, {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})

    httpd = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=httpd.serve_forever, name="qual-ctl", daemon=True).start()
    say(f"control API on http://{host}:{port} (answers /info during startup)")
    if stack_every > 0:
        faulthandler.dump_traceback_later(stack_every, repeat=True, file=sys.stderr)
    side.boot()
    faulthandler.cancel_dump_traceback_later()
    say(json.dumps({"ready": side.phase == "up", "ctl": f"http://{host}:{port}", **side.info()}, default=str)[:4000])
    while not done.wait(1.0):
        pass
    httpd.shutdown()
    if side.stub is not None:
        side.stub.__exit__(None, None, None)


def install_stop_receipt(side: Side) -> None:
    """R6 (round 15): the unit's SIGTERM makes this side keep what it saw before it stops its server
    (``Side.signal_stop``). The handler runs in the main thread, which may hold the side's lock, so it only takes the
    time and reads the side's state, then hands the work to a thread; a second SIGTERM is ignored."""
    def handler(signum, _frame) -> None:
        at = time.time()
        if side.signalled:
            return
        side.signalled = True
        snap = (side.server, side.booting, dict(side.last_boot))
        threading.Thread(target=side.signal_stop, args=(signum, at, snap), name="qual-sigterm", daemon=True).start()

    signal.signal(signal.SIGTERM, handler)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("windows", "linux"), required=True)
    ap.add_argument("--repo", required=True, help="checkout of the branch under test (a git clone)")
    ap.add_argument("--root", required=True, help="fresh directory for this side's data")
    ap.add_argument("--ctl-host", default="127.0.0.1")
    ap.add_argument("--ctl-port", type=int, required=True)
    ap.add_argument("--stack-every", type=float, default=300.0,
                    help="while starting, dump all thread stacks to stderr this often (0: never)")
    ap.add_argument("--ready-timeout", type=float, default=900.0,
                    help="seconds the server may take to answer (the TCG guest passes far more)")
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    side = Side(pathlib.Path(args.repo).resolve(), root.resolve(), args.role, args.ready_timeout)
    if args.role == "linux":
        install_stop_receipt(side)
    serve(side, args.ctl_host, args.ctl_port, args.stack_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
