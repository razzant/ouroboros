"""A remote engine stand for tests (``ouroboros.remote_engines``): loaded as a pytest plugin, it provides ``host``.

The process boundary is real: a stand-in for OpenSSH (a script that records its argv, holds one session master its
riders reach through its control file, runs their "remote" command with ``/bin/sh`` on this machine and relays the
forwards asked of it with sockets) and a loopback HTTP engine that answers
only its bearer token. That stand-in is a POSIX script run through ``/bin/sh``, so on Windows every test that takes
``host`` is skipped (the code under test is the same there; only this stand-in is not). The "host" is a temporary folder: its engine home holds the descriptor and token a running
engine writes, its ``remote_root`` receives the staged copies. No real SSH, host, engine or account is used.
``choose_room_model`` needs no stand: it makes a room's choice on a saved, trusted engine through the owner's door.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

from ouroboros import remote_engines, remote_ssh
from ouroboros.gateways import claudexor as wire
from ouroboros.gateways import claudexor_start_claims as start_claims

STORE = "store-remote-1"
HOST_KEY = "SHA256:fakestandhostkey0123456789ABCDEFGHIJKLMNOPQ"  # the key the stand's session logs it verified
PRINCIPAL = f"{HOST_KEY}/{os.getuid() if hasattr(os, 'getuid') else 0}"  # and the uid its login reads (``id -u``)


def _passed(state, at):
    import time
    from datetime import datetime

    return datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp() <= time.time() + float(
        state.get("clock_skew", 0.0))


def _snapshot(state, run_id, deadline):
    """The engine's deadline snapshot (``{at, revision, serverNow, state, stopGraceSec, inheritedFrom, successorOf,
    enforcement}``)."""
    return {"at": deadline["at"], "revision": deadline["revision"], "serverNow": _server_now(state),
            "state": _deadline_state(state, run_id, deadline), "stopGraceSec": state.get("stop_grace", 5),
            "inheritedFrom": deadline.get("inheritedFrom"), "successorOf": deadline.get("successorOf"),
            "enforcement": state.get("enforcement", {}).get(run_id)}


def _deadline_state(state, run_id, deadline):
    """The run's deadline as the contract says it: ``armed`` while it waits or works before its deadline,
    ``enforcing`` while the engine stops a working run past it, ``expired`` once its deadline ended it (a run still
    queued or preparing past its deadline expires without its executor ever starting), ``closed`` when it ended
    before. A test may say any word itself (``deadline_states``)."""
    import time
    from datetime import datetime

    if said := state.get("deadline_states", {}).get(run_id):
        return said
    current = state.get("run_states", {}).get(run_id, state.get("run_state", "running"))
    at = datetime.fromisoformat(deadline["at"].replace("Z", "+00:00")).timestamp()
    passed = time.time() + float(state.get("clock_skew", 0.0)) > at
    if current in ("queued", "preparing", "running"):
        return ("enforcing" if current == "running" else "expired") if passed else "armed"
    return "expired" if passed else "closed"


def _server_now(state):
    import time
    from datetime import datetime, timezone

    moment = time.time() + float(state.get("clock_skew", 0.0))
    return datetime.fromtimestamp(moment, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
TOKEN = "remote-engine-secret-token"
INSTALLATION = "inst-test"

_FAKE_SSH = r'''
import json, os, signal, socket, sys, threading
args = sys.argv[1:]
if "-G" in args:  # an earlier body's configuration-only lookup; never reaches the command/forward path
    if args != ["-G", "ouroboros@vds"]:
        sys.exit(255)
    sys.stdout.write("user ouroboros\nhostname vds\n")
    sys.exit(0)
options, flags, no_command, destination, rest = [], {}, False, "", []
i = 0
while i < len(args):
    a = args[i]
    if a == "-o":
        options.append(args[i + 1]); i += 2; continue
    if a in ("-L", "-O", "-E", "-F"):
        flags[a] = args[i + 1]; i += 2; continue
    if a in ("-T", "-N"):
        no_command = no_command or a == "-N"; i += 1; continue
    destination, rest = a, args[i + 1:]
    break
def setting(key):  # the first value wins, as OpenSSH reads its command line; a ControlPath may be quoted
    values = [o.split("=", 1)[1].strip('"') for o in options if o.split("=", 1)[0] == key]
    return values[0] if values else ""
master, control = setting("ControlMaster") == "yes", setting("ControlPath")
control = "" if control == "none" else control
with open(os.environ["FAKE_SSH_LOG"], "a") as log:
    log.write(json.dumps({"destination": destination, "forward": flags.get("-L", ""), "no_command": no_command,
                          "master": master, "control": flags.get("-O", ""), "command": rest,
                          "options": options}) + "\n")
def pump(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try: s.shutdown(socket.SHUT_RDWR)
            except OSError: pass
def bound(spec):  # one -L forward, bound now; the loop it returns relays it while this process runs
    bind, lport, rhost, rport = spec.rsplit(":", 3)
    server = socket.socket(); server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((bind, int(lport))); server.listen(32)
    def serve():
        while True:
            conn, _ = server.accept()
            try:
                upstream = socket.create_connection((rhost.strip("[]"), int(rport)))
            except OSError:
                conn.close(); continue
            threading.Thread(target=pump, args=(conn, upstream), daemon=True).start()
            threading.Thread(target=pump, args=(upstream, conn), daemon=True).start()
    return serve
def ask(line):  # a rider's request to the master its control file names (a port here, a socket in OpenSSH)
    try:
        with open(control) as held:
            port = int(held.read())
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.sendall(line.encode() + b"\n")
            return conn.makefile().readline().strip()
    except (OSError, ValueError):
        return ""
def as_destination(command):  # the command runs here, but logged in as the destination names: its login and computer
    # name (``id -un``, ``uname -n``) are that account's, never this test host's; uids, files and the rest stay real.
    # The command is the product's own ``sh -c '<script>'``, a new shell, so the answers ride on PATH, not functions.
    user, _, host = destination.rpartition("@")
    if not user:
        return command
    import shlex, shutil, tempfile
    shims = tempfile.mkdtemp(prefix="fake-ssh-login-")
    for name, flag, answer in (("id", "-un", user), ("uname", "-n", host)):
        real = shutil.which(name) or f"/usr/bin/{name}"
        with open(os.path.join(shims, name), "w") as shim:
            shim.write(f'#!/bin/sh\nif [ "$*" = {flag} ]; then echo {shlex.quote(answer)}; '
                       f'else exec {shlex.quote(real)} "$@"; fi\n')
        os.chmod(os.path.join(shims, name), 0o755)
    os.environ["PATH"] = shims + os.pathsep + os.environ.get("PATH", os.defpath)
    return command
refused = {"deny@": "Permission denied (publickey).", "unknown@": "Host key verification failed."}
problem = next((text for prefix, text in refused.items() if destination.startswith(prefix)), "")
if master:  # the session: it authenticates once, logs the host key it verified (-E) and serves its riders
    with open(flags.get("-E") or os.devnull, "a") as err:
        err.write(problem + "\r\n" if problem else "Host key fingerprint is: "
                  + os.environ.get("FAKE_SSH_HOST_KEY", "") + "\n+---[ED25519 256]---+\r\n")
    if problem:
        sys.exit(255)
    listener = socket.socket(); listener.bind(("127.0.0.1", 0)); listener.listen(32)
    def stop(*_):
        try:
            os.unlink(control)
        except OSError:
            pass
        os._exit(0)
    signal.signal(signal.SIGTERM, stop)
    with open(control + ".tmp", "w") as out:
        out.write(str(listener.getsockname()[1]))
    os.replace(control + ".tmp", control)
    while True:
        conn, _ = listener.accept()
        with conn:
            request = conn.makefile().readline().split()
            answer = str(os.getpid()) if request[:1] == ["check"] else "ok"
            if request[:1] == ["forward"]:
                try:
                    threading.Thread(target=bound(request[1]), daemon=True).start()
                except OSError:
                    answer = "failed"
            conn.sendall(answer.encode() + b"\n")
if control:  # a rider: it reaches only that master, and nothing once it is gone (ProxyCommand=false)
    if flags.get("-O") == "check":
        pid = ask("check")
        sys.stderr.write(f"Master running (pid={pid})\r\n" if pid else
                         f"Control socket connect({control}): No such file or directory\r\n")
        sys.exit(0 if pid else 255)
    if flags.get("-O") == "forward":
        if ask("forward " + flags["-L"]) != "ok":
            sys.stderr.write("muxclient: master forward request failed\r\n"); sys.exit(255)
        sys.exit(0)
    if ask("ping") != "ok":
        sys.stderr.write("kex_exchange_identification: Connection closed by remote host\r\n"); sys.exit(255)
    os.execv("/bin/sh", ["/bin/sh", "-c", as_destination(rest[-1])])
if problem:  # an earlier body's own connection
    sys.stderr.write(problem + "\n"); sys.exit(255)
if flags.get("-L"):  # an earlier body's own forward (ssh -N -L)
    bound(flags["-L"])()
os.execv("/bin/sh", ["/bin/sh", "-c", as_destination(rest[-1])])
'''


class _Engine(BaseHTTPRequestHandler):
    """A loopback engine: bearer-checked, store-proving, recording every request it answers. It keeps the runs it
    started (idempotent by key), their task groups, run folders and artifacts, and its account roster, as the
    engine's own routes answer them (``GET /v2/runs``, ``/v2/task-groups/:id/runs``, ``/v2/runs/:id/artifacts``
    and ``/artifacts/<path>``, ``/v2/credential-profiles``)."""

    def log_message(self, *_args):
        pass

    def _reply(self, status, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _bytes(self, data, kind="application/octet-stream"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _summary(self, run):
        return {"runId": run["runId"], "jobId": run["runId"], "state": self.server.state.get("run_states", {}).get(
            run["runId"], self.server.state.get("run_state", "completed")), "createdAt": run["createdAt"],
            "project": {"kind": "project", "root": run["root"]}, "executionRoot": run["executionRoot"],
            "prompt": run["prompt"]}

    def _handle(self, method):
        state = self.server.state
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        body = json.loads(raw) if raw and method != "PUT" else None
        url = urlparse(self.path)
        query = parse_qs(url.query)
        state["calls"].append({"method": method, "path": url.path, "query": query, "body": body,
                               "key": self.headers.get("Idempotency-Key")})
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self._reply(401, {"code": "unauthorized", "message": "bad token"})
        if "model_api" in state and (url.path == "/v2/operations" or url.path.startswith("/v2/model-operations")):
            return state["model_api"](self, url.path)
        runs = state.setdefault("runs", [])
        if url.path == "/v2/handshake":
            # The deadline contract (``ouroboros.remote_deadline``): capability and server clock, unless a test
            # models an engine without it (``no_deadline``) or a skewed clock (``clock_skew`` seconds). ``platforms``
            # names the platform of each next handshake (an engine whose startup check is not done yet says none).
            if state.get("platforms"):
                state["platform"] = state["platforms"].pop(0)
            return self._reply(200, {"compatible": True, "protocolMajor": wire.CLAUDEXOR_PROTOCOL_MAJOR,
                                     "engine": {"version": state.get("engine_version", "6.4.0"), "sha": "7c611ec5"},
                                     "servingMode": "normal", "storeId": state["store"],
                                     **({} if state.get("no_deadline") or self.headers.get(
                                         "X-Claudexor-Capabilities") != "1" else {"capabilities": [] if state.get(
                                             "platform", "linux") != "linux" else [{
                                                 "name": "run-deadline/1",
                                                 "stopGraceSec": state.get("stop_grace", 5),
                                                 # the working contract stops every process (cgroup); a test
                                                 # names "marker", or None for an engine that says nothing
                                                 **({"boundary": state.get("boundary", "cgroup")}
                                                    if state.get("boundary", "cgroup") else {})}]})})
        if url.path.startswith("/v2/runs/") and url.path.endswith("/deadline"):
            run_id = url.path.split("/")[3]
            if state.get("deadline_absent") in (True, method):  # a finished run without one (later wire)
                return self._reply(404, {"code": "run_deadline_absent", "message": run_id})
            deadlines = state.setdefault("deadlines", {})
            if run_id not in deadlines:
                return self._reply(404, {"code": "run_not_found", "message": run_id})
            current = deadlines[run_id]
            run_state = _deadline_state(state, run_id, current)
            context = {"context": {"deadline": _snapshot(state, run_id, current)}}
            if method == "PATCH" and state.get("record_unavailable") in (True, "PATCH"):
                return self._reply(503, {"code": "run_deadline_record_unavailable", "message": "not saved", **context})
            if method == "PATCH" and run_state != "armed":  # only an armed deadline changes
                return self._reply(409, {"code": "run_deadline_closed" if run_state == "closed" else "run_deadline_expired",
                                         "message": f"the deadline is {run_state}", **context})
            if method == "PATCH" and state.get("patch_refusal"):  # a refusal this client has no rule for
                status, code = state["patch_refusal"]
                return self._reply(status, {"code": code, "message": f"the engine refused this change ({code})", **context})
            # Round 4's races (``patch_race``): the run's terminal came before the decision (``terminal_first``: 409
            # closed, revision unchanged), or just after the set was published (``published_first``: 200 with the new
            # revision and that terminal's state); or the replaced deadline was reached while the set was published
            # and the restoring write failed (``restore_failed``: 409 expired, a newer revision whose ``at`` is the
            # replaced deadline, the one enforced).
            race = state.get("patch_race", {}).get(run_id)
            if method == "PATCH" and race == "terminal_first":
                state.setdefault("run_states", {})[run_id] = "completed"
                state.setdefault("deadline_states", {})[run_id] = "closed"
                return self._reply(409, {"code": "run_deadline_closed", "message": "the run ended first",
                                         "context": {"deadline": _snapshot(state, run_id, current)}})
            if method == "PATCH":
                if body.get("expectedRevision") != current["revision"]:
                    return self._reply(409, {"code": "run_deadline_revision_conflict", "message": "stale revision"})
                if race == "restore_failed":
                    current["revision"] += 1
                    state.setdefault("deadline_states", {})[run_id] = "enforcing"
                    return self._reply(409, {"code": "run_deadline_expired", "message": "reached while it was published",
                                             "context": {"deadline": _snapshot(state, run_id, current)}})
                current.update(at=body["at"], revision=current["revision"] + 1)
                state.setdefault("deadline_sets", []).append(dict(current, run=run_id))
                if race == "published_first":
                    state.setdefault("run_states", {})[run_id] = "completed"
                    state.setdefault("deadline_states", {})[run_id] = "closed"
            return self._reply(200, _snapshot(state, run_id, current))
        if url.path == "/v2/agent-capabilities" and method == "GET":
            return self._reply(200, {"harnesses": [{"id": "codex"}]})
        if url.path == "/v2/harnesses":
            return self._reply(200, {"harnesses": [{"id": "codex"}]})
        if url.path == "/v2/operations":
            served = [{"method": "GET", "path": "/v2/task-groups/:id/runs"}] if state.get("task_groups", True) else []
            if state.get("run_lookup"):  # the noncreating read of an accepted start (``delegate_accepted``)
                served.append({"method": "POST", "path": "/v2/runs/lookup"})
            if state.get("start_claims"):  # advertise only; any actual claim request is still recorded in ``calls``
                served += [{"method": method, "path": path} for method, path in start_claims.ROUTES]
            return self._reply(200, {"operations": served})
        if url.path == "/v2/runs/lookup" and method == "POST":
            # The engine's own contract (``tests/test_delegate_accepted_lookup.Engine``): the command the key holds,
            # read with that start's own body; the same key under another body is a conflict, never a match.
            key = self.headers.get("Idempotency-Key")
            held = next((run for run in runs if run["key"] == key), None)
            if held is None:
                return self._reply(200, {"status": "not_found", "storeId": state["store"]})
            if held["body"] != body:
                return self._reply(409, {"code": "idempotency_conflict", "message": "the key holds another request"})
            return self._reply(200, {"status": "found", "storeId": state["store"], "handle": {
                "jobId": held["runId"], "runId": held["runId"], "runDir": f"/host/runs/{held['runId']}",
                "state": state.get("run_states", {}).get(held["runId"], state.get("run_state", "completed"))}})
        if url.path == "/v2/credential-profiles":
            state.setdefault("profile_reasons", []).append(self.headers.get("X-Claudexor-Profile-Reasons"))
            if state.get("profiles_error"):
                return self._reply(503, {"code": "accounts_unavailable", "message": "roster unreadable"})
            return self._reply(200, state.get("profiles", {"profiles": [], "accountPools": []}))
        if url.path == "/v2/model-sources":
            return self._reply(200, {"sources": [{"id": "codex", "label": "Codex", "credentialHarness": "codex"}]})
        if url.path == "/v2/model-sources/codex/models":
            return self._reply(200, {"source": "codex", "credentialProfileId": "remote-main",
                                     "models": [{"id": "gpt-6-remote"}]})
        if url.path == "/v2/trust" and method == "GET":
            root = query.get("repoRoot", [""])[0]
            return self._reply(200, {"entries": [{"repoRoot": root, "path": root, "allowFullAccess": False,
                                                  "accessDefault": "workspace_write", "source": "default"}]})
        if url.path == "/v2/trust" and method == "POST":
            return self._reply(200, {"repoRoot": body["repoRoot"], "path": body["repoRoot"], "allowFullAccess": True,
                                     "accessDefault": "workspace_write"})
        if url.path == "/v2/runs" and method == "POST":
            explicit = isinstance((body or {}).get("deadline"), dict)
            key = self.headers.get("Idempotency-Key")
            if "start_bytes" in state:
                state["start_bytes"].append(raw)
            prior = next((run for run in runs if run["key"] == key), None)
            held = state.get("deadlines", {}).get(prior["runId"]) if prior else None
            if explicit and held and _deadline_state(state, prior["runId"], held) == "expired":
                # The same key again after its deadline ended it before it began: typed, with the durable deadline.
                return self._reply(409, {"code": "run_deadline_expired", "message": "expired before it started",
                                         "retryable": False,
                                         "context": {"deadline": _snapshot(state, prior["runId"], held)}})
            if explicit and state.get("post_unsupported"):  # an engine that does not keep it there: nothing accepted
                return self._reply(409, {"code": "run_deadline_unsupported", "message": "run-deadline/1 not declared"})
            if explicit and state.get("record_unavailable") in (True, "POST"):
                return self._reply(503, {"code": "run_deadline_record_unavailable", "message": "not saved",
                                         "retryable": True})
            if explicit and _passed(state, body["deadline"]["at"]):
                return self._reply(409, {"code": "run_deadline_passed", "message": "the deadline has passed"})
            if state.get("refuse_start"):  # the engine's own answer to the POST, ``(status, code)``: nothing starts
                status, code = state["refuse_start"]
                return self._reply(status, {"code": code, "message": f"the engine refused this start ({code})"})
            if prior is None:
                scope, execution = body.get("scope") or {}, body.get("execution") or {}
                prior = {"runId": f"run-remote-{len(runs) + 1}", "key": key, "taskGroupId": body.get("taskGroupId"),
                         "root": scope.get("root"), "executionRoot": execution.get("workspaceRoot") or scope.get("root"),
                         "prompt": body.get("prompt"), "createdAt": f"2026-11-11T00:00:{len(runs):02d}Z", "body": body}
                runs.append(prior)
                if state.get("lose_start_answer"):  # accepted, then the answer is lost on the way back
                    self.close_connection = True
                    return
            reply = {"runId": prior["runId"], "runDir": f"/host/runs/{prior['runId']}", "storeId": state["store"]}
            if isinstance(body.get("deadline"), dict):  # kept with the run from acceptance, in queue or not
                # A continuation's deadline names its predecessor; one bounded by a parent's (``inherit``: {from, at},
                # earlier than asked) carries that parent's ``at``, the one enforced.
                inherited = state.get("inherit") if isinstance(state.get("inherit"), dict) else None
                held = state.setdefault("deadlines", {}).setdefault(prior["runId"], {
                    "at": inherited["at"] if inherited else body["deadline"]["at"], "revision": 0,
                    "inheritedFrom": inherited["from"] if inherited else None, "successorOf": body.get("continueFrom")})
                if not state.get("start_without_deadline"):  # a receipt may come without it (later wire)
                    reply["deadline"] = _snapshot(state, prior["runId"], held)
            if state.get("start_state"):
                reply["state"] = state["start_state"]
            return self._reply(200 if not state.get("start_state") == "queued" else 202, reply)
        if url.path == "/v2/runs" and method == "GET":
            return self._reply(200, {"runs": [self._summary(run) for run in reversed(runs)], "nextCursor": None})
        if url.path.startswith("/v2/task-groups/") and url.path.endswith("/runs"):
            expected = query.get("expectedStoreId", [""])[0]
            if expected and expected != state["store"]:
                return self._reply(409, {"code": "store_identity_mismatch", "message": "another store"})
            group = url.path.split("/")[3]
            members = [{"runId": run["runId"], "jobId": run["runId"], "createdAt": run["createdAt"]}
                       for run in runs if run.get("taskGroupId") == group]
            return self._reply(200, {"taskGroupId": group, "storeId": state["store"], "members": members,
                                     "hasMore": False, "nextCursor": None})
        if url.path.startswith("/v2/runs/") and method == "POST" and (url.path.endswith("/retry") or (
                url.path.endswith("/decision") and (body or {}).get("action") == "rerun")):
            # Exact Retry and decision rerun of a run that held a deadline (round 4): typed, nothing replayed.
            if url.path.split("/")[3] in state.get("deadlines", {}):
                return self._reply(409, {"code": "run_deadline_replay_refused", "retryable": False,
                                         "message": "a run that held a deadline is not replayed",
                                         "requiredActions": ["start a new run with deadline.at"]})
            return self._reply(404, {"code": "not_modeled", "message": url.path})
        if url.path.startswith("/v2/runs/") and url.path.endswith("/control"):
            state.setdefault("cancels", []).append(url.path.split("/")[3])
            if state.get("hang_control") is not None:  # accepted; no answer until the test releases it
                state["hang_control"].wait(30)
            return self._reply(200, {"accepted": True, "status": "cancelling"})
        if url.path.startswith("/v2/uploads"):  # a model request's upload: what reached the engine is kept
            uploads = state.setdefault("uploads", {})
            parts = url.path.split("/")
            if url.path == "/v2/uploads" and method == "POST":
                upload = uploads.setdefault(self.headers.get("Idempotency-Key"), {
                    "uploadId": f"up-{len(uploads) + 1}", "bytes": None, "size": body.get("sizeBytes")})
                return self._reply(200, {"uploadId": upload["uploadId"], "state": "open"})
            upload = next((item for item in uploads.values() if item["uploadId"] == parts[3]), None)
            if upload is None:
                return self._reply(404, {"code": "upload_not_found", "message": url.path})
            if method == "PUT":
                upload["bytes"] = raw
                return self._reply(200, {"uploadId": upload["uploadId"], "state": "uploaded"})
            if url.path.endswith("/finalize"):
                import hashlib

                return self._reply(200, {"resourceId": f"res-{upload['uploadId']}", "purpose": "model",
                                         "sha256": "sha256:" + hashlib.sha256(upload["bytes"] or b"").hexdigest(),
                                         "sizeBytes": len(upload["bytes"] or b"")})
            return self._reply(200, {"uploadId": upload["uploadId"],
                                     "state": "uploaded" if upload["bytes"] is not None else "open"})
        if url.path == "/v2/model-operations" and method == "POST":  # a model request reached this engine: kept
            state.setdefault("model_operations", []).append(body)
            return self._reply(200, {"id": "op-stand-1", "state": "failed", "problem": {
                "code": "stand_records_only", "message": "this stand records a model request and answers none"}})
        if url.path.startswith("/v2/model-operations/") and method == "GET" and not url.path.endswith("/result"):
            return self._reply(200, {"id": url.path.split("/")[3], "state": "failed", "problem": {
                "code": "stand_records_only", "message": "this stand records a model request and answers none"}})
        if url.path.startswith("/v2/model-operations/") and url.path.endswith("/control"):
            return self._reply(200, {"id": url.path.split("/")[3], "state": "cancelling"})
        if url.path.startswith("/v2/runs/") and url.path.endswith("/artifacts"):
            run_id = url.path.split("/")[3]
            if state.get("artifacts_list_error"):
                return self._reply(404, {"code": "not_found", "message": "no artifact listing"})
            rows = [{"path": path, "kind": "file", "bytes": len(data) if isinstance(data, bytes) else 1}
                    for (rid, path), data in state.get("artifacts", {}).items() if rid == run_id]
            return self._reply(200, {"runId": run_id, "artifacts": rows})
        if url.path.startswith("/v2/runs/") and "/artifacts/" in url.path:
            run_id, _, path = url.path[len("/v2/runs/"):].partition("/artifacts/")
            artifact = state.get("artifacts", {}).get((run_id, path))
            if artifact is None:
                return self._reply(404, {"code": "artifact_not_found", "message": path})
            if isinstance(artifact, dict) and artifact.get("status"):
                return self._reply(int(artifact["status"]), {"code": artifact["code"], "message": artifact["code"]})
            return self._bytes(artifact)
        if url.path.startswith("/v2/runs/"):
            run_id = url.path.split("/")[3]
            summary = {"state": state.get("run_states", {}).get(run_id, state.get("run_state", "completed")),
                       "runDir": f"/host/runs/{run_id}", "workProduct": {"kind": "git", "path": "final/patch.diff"},
                       **state.get("run_details", {}).get(run_id, {})}
            return self._reply(200, {"summary": summary,
                                     "primaryOutput": state.get("primary_output", {"text": "READY", "truncated": False})})
        return self._reply(404, {"code": "not_modeled", "message": url.path})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_PATCH(self):
        self._handle("PATCH")

    def date_time_string(self, timestamp=None):  # the server's own clock, skewed as a test sets it
        import time

        return super().date_time_string(time.time() + float(self.server.state.get("clock_skew", 0.0)))


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A fake OpenSSH on a real process boundary, a running loopback engine and its host folders."""
    if sys.platform == "win32":
        pytest.skip("the stand-in OpenSSH is a POSIX script that runs the remote command through /bin/sh")
    tools = tmp_path / "bin"
    tools.mkdir()
    ssh = tools / "ssh"
    ssh.write_text(f"#!{sys.executable}\n{_FAKE_SSH}", encoding="utf-8")
    ssh.chmod(0o755)
    log = tmp_path / "ssh.log"
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    monkeypatch.setenv("FAKE_SSH_HOST_KEY", HOST_KEY)
    monkeypatch.setattr(remote_engines, "_ssh_executable", lambda: str(ssh))
    # The stand's control file is a plain file, never an AF_UNIX socket: it stays beside the data, out of the real home.
    monkeypatch.setattr(remote_ssh, "control_home", lambda home: home)
    state = {"calls": [], "store": STORE}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    server.state = state
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    engine_home = tmp_path / "host" / "engine"
    (engine_home / "daemon").mkdir(parents=True)
    token = engine_home / "daemon" / "token"
    token.write_text(TOKEN, encoding="utf-8")
    descriptor = engine_home / "daemon" / "control-api.json"
    descriptor.write_text(json.dumps({"host": "127.0.0.1", "port": server.server_address[1],
                                      "tokenPath": str(token)}), encoding="utf-8")
    from ouroboros import remote_deadline, remote_identity, remote_returns

    # This computer's free bytes as a return reads them (``ReturnBudget._free``, its module's one use of ``shutil``):
    # ample wherever the test's folders are, a small in-memory /tmp too (#5339), or what a test sets in ``local_free``
    # for a folder and all below it. The floor and every sum stay the product's, a folder that is not there still
    # raises, and no other reader of a disk sees this.
    local_free = {}

    def disk_usage(where):
        place = pathlib.Path(where)
        free = next((local_free[top] for top in (place, *place.parents) if top in local_free), 1 << 40)
        return shutil.disk_usage(place)._replace(free=free)

    monkeypatch.setattr(remote_returns, "shutil", SimpleNamespace(disk_usage=disk_usage))
    # This installation's folder under the connection's remote_root (``remote_workspace.run_folder``).
    monkeypatch.setattr(remote_identity, "installation_id", lambda: INSTALLATION)
    # Each test's own permission records: a key is never sent twice (``RemoteEngineGateway.start_run``).
    monkeypatch.setattr(remote_deadline, "_dir", lambda root=None: tmp_path / "remote_permissions")
    runs_root = tmp_path / "host" / "runs"
    remote_root = runs_root / INSTALLATION
    workspace = tmp_path / "host" / "project"
    workspace.mkdir(parents=True)
    rows = [{"name": "vps", "label": "Build box", "ssh_host": "ouroboros@vds", "engine_home": str(engine_home),
             "remote_root": str(runs_root), "workspaces": [str(workspace)], "trusted": True}]
    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps(rows))
    # trusted, bound to the stand's store and the SSH principal its session reaches
    monkeypatch.setenv(remote_engines.TRUST_KEY, json.dumps({"vps": {"store": STORE, "principal": PRINCIPAL}}))

    def ssh_calls():
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def set_rows(new_rows):
        monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps(new_rows))

    def set_trust(mapping):  # the owner's consent: the store and SSH principal a check proved (remote_engines.TRUST_KEY)
        monkeypatch.setenv(remote_engines.TRUST_KEY, json.dumps({name: {"store": store, "principal": PRINCIPAL}
                                                                 for name, store in mapping.items()}))

    granted = []

    def confirm(scope, source, *, store=STORE, row=None):
        """The owner's own consent that ``scope`` goes to this stand's engine with the model ``source`` there
        (``remote_recipients``): a complete recipient, the row's address and home and ``store``. Trust alone grants
        none: a test that sends Main's or a role's request there says so here, for the recipient it means."""
        from ouroboros import remote_recipients

        row = row or rows[0]
        granted.append({"engine": row["name"], "ssh_host": row["ssh_host"], "engine_home": row["engine_home"],
                        "store": store, "principal": PRINCIPAL, "source": source, "scope": scope})
        monkeypatch.setenv(remote_recipients.SCOPES_KEY, json.dumps(granted))

    yield SimpleNamespace(state=state, rows=rows, set_rows=set_rows, set_trust=set_trust, confirm=confirm,
                          ssh_calls=ssh_calls, engine_home=engine_home, local_free=local_free,
                          remote_root=remote_root, workspace=workspace, descriptor=descriptor, server=server)
    for name in ("vps", "other"):
        remote_engines.retire(name)
    server.shutdown()
    server.server_close()


def tunnel_pids(name: str) -> list:
    published = remote_engines.published(name)
    return [int(published["pid"])] if published and published.get("pid") else []


def alive(pid: int) -> bool:
    """A live process; an exited child its parent has not reaped yet (a zombie) is not. Observed through the platform
    seam, never ``os.kill(pid, 0)`` (on Windows that delivers a console event to the pid's whole group)."""
    from ouroboros.platform_layer import pid_is_alive
    from ouroboros.process_containment import pid_is_zombie

    return pid_is_alive(pid) and not pid_is_zombie(pid)


def choose_room_model(monkeypatch, folder, drive, project_id: str, model: str, **settings) -> None:
    """The owner's choice of a room's own model on a server engine through the room's door
    (``composer_cognition.update_project_model_choice``, judged by ``remote_recipients.judge_room_choice``): the
    preview it shows, then the owner's answer to that very preview. ``settings`` (the engine's row and its trust) is
    the saved document in ``folder`` for this choice alone (``tests._shared.saved_settings`` under a scoped patch,
    removed after), so the test's own settings and an older body it starts see none of it. No host is contacted."""
    from ouroboros import remote_recipients as recipients
    from ouroboros.composer_cognition import update_project_model_choice
    from tests._shared import saved_settings

    choice = {"kind": "model", "model": model}
    with monkeypatch.context() as scoped:
        document = saved_settings(scoped, folder, **settings)
        preview = recipients.normalize_answer({"preview": True})
        with recipients.owner_answer(preview), pytest.raises(recipients.RecipientPreview) as shown:
            update_project_model_choice(drive, project_id, choice)
        with recipients.owner_answer(recipients.normalize_answer({"fingerprint": shown.value.view["fingerprint"]})):
            update_project_model_choice(drive, project_id, choice)
    document.unlink()
