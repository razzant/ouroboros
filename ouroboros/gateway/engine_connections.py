"""``/api/engine-connections``: the owner's view, Check and Disconnect of named remote engines (``remote_engines``).

The list reads saved rows and the installation's last observation only (plus a removed connection Emergency Stop
still owes a stop on); it never contacts a host. Check attaches when no tunnel answers (attach-only: a running
engine's descriptor and token are read, nothing is started) and reuses a live one; Disconnect stops the
installation's forward only, for any name the connection grammar allows (a removed row's tunnel included). The
catalog answers through a tunnel that is already open and never opens one: an engine not connected is ``offline``,
not empty. No answer carries the token.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ouroboros.gateway._helpers import json_error

log = logging.getLogger(__name__)
RUNS_ASKED_MAX = 64  # the run ids one listing answers by id (a room's cards, newest first)


def _name(request: Request) -> str:
    return str(request.path_params.get("name") or "")


def _waiting(invocation: str) -> List[Dict[str, Any]]:
    """The files a session's host copy still holds, in their public shape: a size this Mac does not know is null, and
    a path its hold record could not name stays "" (an accounting gap, never a file name to offer)."""
    from ouroboros import remote_returns

    out = []
    for item in remote_returns.unreturned(invocation):
        size = item.get("bytes")
        out.append({"path": str(item.get("path") or ""), "reason": str(item.get("reason") or ""),
                    "bytes": size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else None})
    return out


def _recorded_places(runs: Iterable[str], live: List[dict]) -> List[Tuple[dict, Optional[dict], List[Dict[str, Any]]]]:
    """Asked runs: custody's place and delivery fact, separately from its bound permission and waiting files.
    Read waiting files before the receipt, which collection writes before clearing debt. Reuse the addressed
    permission observation in the listing's live census as well, including a read that leaves its end unknown."""
    from ouroboros import config, delegate_custody, remote_deadline, remote_returns
    from ouroboros.delegate_custody_current import runs as custody_runs
    from ouroboros.execution_domain import engine_key, is_remote_ref, recorded_ref

    ids = [run for run in dict.fromkeys(str(run).strip()[:200] for run in runs) if run][:RUNS_ASKED_MAX]
    if not ids:
        return []
    try:
        rows = custody_runs(config.DATA_DIR, "run_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),))
    except Exception:
        log.warning("Custody could not be read for the places of %d run(s)", len(ids), exc_info=True)
        rows = {}
    out = []
    positions = {str(item["invocation_id"]): i for i, item in enumerate(live)}
    for run_id in ids:
        row = rows.get(run_id)
        ref = recorded_ref(row) if row is not None else {}
        if row is None or not is_remote_ref(ref):
            out.append(({"run_id": run_id, "computer": "" if row is None else "local"}, None, []))
            continue
        invocation = str(row.invocation_id or "")
        place = {"run_id": run_id, "computer": str(ref["connection"])}
        waiting = _waiting(invocation) if invocation else []
        record = remote_deadline.read(invocation) if invocation else None
        bound = (record is not None and str(record.get("invocation_id")) == invocation
                 and str(record.get("run_id") or "") in ("", run_id)
                 and remote_deadline.bound_to(record, ref))
        if invocation and row.task_id:
            cap = delegate_custody.delegated_capture_dir(config.DATA_DIR, row.task_id, delegate_custody.capture_key(row))
            returned = remote_returns.card_return_receipt(cap, record.get("returned") if bound else None)
            place.update(invocation_id=invocation, returned=returned)
            if bound:
                record = {**record, "returned": returned}
        if invocation:
            index = positions.get(invocation)
            earlier = live[index] if index is not None else None
            current = record if bound else remote_deadline.unknown_session(invocation, engine_ref=ref)
            current = {**current, "run_id": run_id, "settled": row.settled}
            if (earlier is not None and str(earlier.get("run_id") or "") in ("", run_id)
                    and (engine_key(earlier) == engine_key(ref)
                         or (earlier.get("unreadable") and not recorded_ref(earlier)))):
                # A matching legacy/unknown row only deduplicates the census; it grants no permission.
                live[index] = current
            elif remote_deadline.maybe_running(current):
                live.append(current)  # a newly observed session, or a different binding that must not replace one
        out.append((place, record if bound else None, waiting if bound else []))
    return out


def _live_records() -> List[dict]:
    """The remote sessions this installation holds now (``remote_deadline.current_sessions``: custody's current index
    and the live permissions, never the sessions' history), a session no permission of which can be read included as
    a stand-in."""
    from ouroboros import remote_deadline

    return remote_deadline.current_sessions()


def _listing(runs: Iterable[str] = ()) -> Dict[str, Any]:
    """Saved computers, the card facts of each session current custody holds that still runs or holds files there
    (its permission and the files still on the host), what the Panic screen says per computer of those, and, for each
    run a card asks about (``runs``), where its recorded run runs (``places``) with the one session bound to it, an
    ended one's too. Settings, custody's current index and records read by id only: never the sessions' history."""
    from ouroboros import remote_deadline, remote_engines
    from ouroboros.remote_identity import installation_id, this_computer_name

    here = installation_id()

    def facts(record: dict, run_id: str, waiting: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"invocation_id": str(record["invocation_id"]), "run_id": run_id, **remote_deadline.view(record),
                "started_here": record.get("installation_id") == here, "files_waiting": waiting}

    live = _live_records()
    asked = _recorded_places(runs, live)
    # Custody's place supersedes the live listing for this run. Another invocation beside a bound one still
    # makes the id ambiguous; without a bound permission none of the live rows speak for that id.
    shadowed = {place["run_id"]: str(record["invocation_id"]) if record is not None else ""
                for place, record, _waiting_files in asked if place["computer"]}
    sessions: List[Dict[str, Any]] = []
    for record in live:
        run_id = str(record.get("run_id") or "")
        if not run_id or record.get("unreadable") or record.get("uncustodied"):
            continue  # Panic lines only
        invocation = str(record["invocation_id"])
        if run_id in shadowed and shadowed[run_id] in ("", invocation):
            continue
        waiting = _waiting(invocation)
        if (record.get("state") != "terminal" and not record.get("settled")) or waiting:
            sessions.append(facts(record, run_id, waiting))
    places = [place for place, _record, _waiting_files in asked]
    sessions.extend(facts(record, place["run_id"], waiting) for place, record, waiting in asked if record is not None)
    ledger: Dict[str, bool] = {}
    connections = remote_engines.status(ledger=ledger)
    # `stop_ledger_read`: the stops Emergency Stop owes were read; false says this listing cannot settle any.
    return {"connections": connections, "stop_ledger_read": ledger.get("read") is True, "sessions": sessions,
            "panic": remote_deadline.panic_summary(rows=live), "places": places,
            "this_computer": this_computer_name()}  # Settings names it before any room's state


def ssh_config_hosts(path: Any = None) -> List[str]:
    """The concrete ``Host`` aliases of the owner's ``~/.ssh/config`` (no wildcard, no negation), in file order: the
    Add computer suggestions. Only the file is read; nothing is resolved or contacted."""
    import pathlib

    config = pathlib.Path(path) if path is not None else pathlib.Path.home() / ".ssh" / "config"
    try:
        text = config.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    hosts: List[str] = []
    for line in text.splitlines():
        words = line.strip().split()
        if len(words) >= 2 and words[0].lower() == "host":
            hosts += [word for word in words[1:] if not any(ch in word for ch in "*?!") and word not in hosts]
    return hosts[:64]


async def api_engine_connection_ssh_hosts(_request: Request) -> JSONResponse:
    return JSONResponse({"hosts": await asyncio.to_thread(ssh_config_hosts)})


def _remote_impact(target: str, *, engine: bool = False) -> Dict[str, Any]:
    """The report every code-changing door says in Main, for a dialog before it is confirmed: ``supported`` when the
    target tree knows connected computers (nothing changes for them), else the report's lines. An unresolvable or
    absent target is not known to support them. ``records`` is what that tree cannot read of this install's saved calls
    (``update_impact.records_impact``), for a door that lands on it exactly: Restore and Replace. ``engine``, asked only by
    Restore's dialog (Update and Replace say the engine from their own preflight and pay no second handshake), adds the same
    target's effect on this computer's own engine (``update_impact.engine_impact``). Both are computed apart from that
    report: ``supported`` and ``lines`` speak of connected computers alone, and a target that knows them all skips the
    report (``store_switch._prepare_remote_switch``). A named target that does not resolve is said there as such."""
    from ouroboros import config, remote_engines
    from ouroboros.git_observation import local_git_objects
    from ouroboros.update_impact import engine_impact, records_impact
    from supervisor.git_ops import git_capture

    sha = unresolved = ""
    if target:
        with local_git_objects(enabled=engine):  # Only Restore asks for this computer's engine.
            rc, out, error = git_capture(["git", "rev-parse", "--verify", f"{target}^{{commit}}"])
        sha = out.strip() if rc == 0 else ""
        unresolved = "" if sha else f"{target} did not resolve to a commit: {error.strip() or f'git exited {rc}'}"
    lines = remote_engines.downgrade_report(remote_engines.target_kinds(config.REPO_DIR, sha) if sha else None)["lines"]
    answer = {"target": sha, "supported": not lines, "lines": lines, "records": records_impact(config.REPO_DIR, sha)}
    return {**answer, "engine": engine_impact(config.REPO_DIR, sha, unresolved=unresolved)} if engine else answer


async def api_update_remote_impact(request: Request) -> JSONResponse:
    query = request.query_params
    return JSONResponse(await asyncio.to_thread(_remote_impact, str(query.get("target") or ""),
                                                engine=query.get("engine") == "1"))


TEST_PROMPT = "Reply with the single word READY."
TEST_INSTRUCTIONS = ("A connection test from Ouroboros: answer in one word. Read nothing else, change no file, run no "
                     "command.")
TEST_SECONDS = 120


def test_session(name: str, harness: str, *, store: str = "", principal: str = "",
                 wait_sec: float = TEST_SECONDS + 30) -> Dict[str, Any]:
    """Run one short, read-only session and return its answer or why there is none. The ordinary remote start
    requires a deadline and spends and records quota. Trust covers only this request and the checked ``store``
    and ``principal`` (``remote_engines.admit_new_work``). The invocation owns the operation without a queue task.
    Only its one-file copy lives apart (``state/remote_engines/<name>/test-session``). This installation keeps the
    intent, phases, binding and settlement: the orphan sweep watches unanswered starts on their store, settles open
    runs and stops them after Panic. Permission lasts until the end is known. A proved refusal of a claimed start
    leaves permission and copy to maintenance. ``host_copy`` names a confirmed removal or where a copy may remain."""
    import os
    import pathlib
    import shutil
    import subprocess
    import time
    import uuid

    from ouroboros import config, remote_deadline, remote_engines, remote_stops
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody import TERMINAL_STATES  # the engine's own terminal words
    from ouroboros.delegate_engine_claims import armed, start_claim_policy
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.git_selection import without_repository_overrides
    from ouroboros.owner_pause import OwnerPauseRefused, run_operation
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from ouroboros.workspace_admission import package_git_env

    invocation = f"test-{uuid.uuid4().hex[:12]}"
    data = pathlib.Path(config.DATA_DIR)  # the installation's one custody root: intent, phases, binding, settlement
    folder = data / "state" / "remote_engines" / name / "test-session"  # its local one-file copy alone lives apart
    copy = folder / invocation
    started = time.monotonic()
    try:
        copy.mkdir(parents=True, exist_ok=True)
        (copy / "README.md").write_text("Ouroboros connection test.\n", encoding="utf-8")
        env = package_git_env(copy, without_repository_overrides(os.environ))  # this copy's repository, no inherited one
        for argv in (["git", "init", "-q"], ["git", "add", "-A"],
                     ["git", "-c", "user.name=Ouroboros", "-c", "user.email=ouroboros@localhost", "commit", "-q",
                      "-m", "Connection test"]):
            subprocess.run(argv, cwd=copy, env=env, check=True, capture_output=True, timeout=30)
        client = remote_engines.gateway(name, new_work=False)
    except (OSError, subprocess.SubprocessError) as exc:
        shutil.rmtree(copy, ignore_errors=True)
        return {"name": name, "harness": harness, "ok": False, "code": "test_copy_unwritable", "message": str(exc)[:300]}
    except ClaudexorUnavailable as exc:
        shutil.rmtree(copy, ignore_errors=True)
        return {"name": name, "harness": harness, "ok": False, "code": exc.code, "message": str(exc)[:600]}
    client.custody_root = data  # its start phases ride its own invocation there, where the sweep reads them
    client.consent = (store, principal)
    request = {"prompt": TEST_PROMPT, "instructions": TEST_INSTRUCTIONS, "harnesses": [harness], "primaryHarness": harness,
               "access": "readonly", "authPreference": "subscription", "maxSeconds": TEST_SECONDS, "scope": {"kind": "project", "root": str(copy)}}
    # Its own non-task operation, named by its invocation (a valid task-artifact id; no queue task is made), billed as
    # its own uncapped group like a provider test (``llm_probe._probe_scope``, ``owner_pause.admit_delegated_start``).
    record = {"invocation_id": invocation, "task_id": invocation, "root_task_id": invocation, "request": request,
              "engine_ref": dict(client.engine_ref or {}), "idempotency_key": invocation, "route": harness,
              "project_id": "", "project_owned": False, "source": remote_stops.SWEEP_OWNED_SOURCE,
              "category": "connection_test"}
    operation = UsageScope(task_id=invocation, root_task_id=invocation, category="connection_test",
                           non_task_operation=True, source=remote_stops.SWEEP_OWNED_SOURCE)

    def register():
        why = ""
        try:
            landed = custody.record_start_requested(data, run_id="", **record, **claim_fields)
        except Exception as exc:
            landed, why = False, f" ({type(exc).__name__})"
        if not landed:
            raise ClaudexorUnavailable("test_start_unrecorded",
                f"This test's start could not be recorded on this computer first{why}, so nothing was sent.")

    state, detail, handle = "", {}, {}
    try:
        # ``gateway`` already handshook this tunnel. A claimed probe publishes inside its send lease.
        claim_fields, claimed = start_claim_policy(client, first=True)
        try:
            if claimed:
                send = armed(data, invocation, invocation, client.start_run, first=True, required=True, register=register)
                with usage_scope(operation):
                    handle = run_operation(operation, send, request, idempotency_key=invocation)
            else:
                with usage_scope(operation):
                    register()
                handle = client.start_run(request, idempotency_key=invocation)
        except (ClaudexorUnavailable, OwnerPauseRefused) as exc:
            code = getattr(exc, "code", str(exc) or "test_start_held")
            if code == "test_start_unrecorded":
                return {"name": name, "harness": harness, "ok": False, "code": code, "message": str(exc)}
            if not claimed and getattr(exc, "unsent", False):
                remote_stops.resolve_unsent_start(data, record, basis="its start was refused before its POST left",
                                                  expected_phase=None)  # proven by this very call, not by an old read
                remote_deadline.end(invocation, "test_session")
            elif (not claimed and getattr(exc, "definite_refusal", False)
                  and not remote_deadline.accepted_job(exc)[0]):
                custody.emit(data, custody.START_FAILED, {"run_id": "", "task_id": invocation, "project_id": "",
                                                          "invocation_id": invocation, "definite": True,
                                                          "reason": f"remote_start_refused_{code}"})
            # Any other answer may hide an accepted start: it stays pending, looked for on its own store by the sweep.
            return {"name": name, "harness": harness, "ok": False, "code": code, "message": str(exc)[:600],
                    **_host_copy(client, invocation, handle, ended=False)}
        run = _bind_test_run(data, client, record, handle)
        run_id = str(handle.get("runId") or handle.get("jobId") or "")
        while time.monotonic() - started < wait_sec:
            try:
                detail = client.get_run(run_id)
            except ClaudexorUnavailable as exc:  # accepted: its end is the sweep's to read, never assumed here
                return {"name": name, "harness": harness, "ok": False, "code": exc.code, "message": str(exc)[:600],
                        **_host_copy(client, invocation, handle, ended=False)}
            state = str(((detail or {}).get("summary") or {}).get("state") or "")
            if state in TERMINAL_STATES:
                break
            time.sleep(1.0)
        if state in TERMINAL_STATES and run is not None:
            try:  # its terminal facts and money, as every settlement records them
                custody.settle_run(data, client, run, detail)
            except Exception:
                log.warning("Connection test %s ended; its settlement waits for the sweep", invocation, exc_info=True)
    finally:
        client.close()
        if state in TERMINAL_STATES:  # its engine said it ended: its permission is renewed no more
            remote_deadline.end(invocation, "test_session")
        shutil.rmtree(copy, ignore_errors=True)  # a read-only session returns nothing into it
    answer = str(((detail or {}).get("primaryOutput") or {}).get("text") or "").strip()
    seconds = round(time.monotonic() - started, 1)
    host = _host_copy(client, invocation, handle, ended=state in TERMINAL_STATES)
    if state != "succeeded" or not answer:
        return {"name": name, "harness": harness, "ok": False, "state": state or "unknown", "seconds": seconds,
                "code": "test_session_no_answer" if state in TERMINAL_STATES else "test_session_timeout",
                "message": (f"The test session ended {state} without an answer." if state in TERMINAL_STATES else
                            f"No answer within {int(wait_sec)} s; its deadline stops it there by itself."), **host}
    return {"name": name, "harness": harness, "ok": True, "state": state, "answer": answer[:2000], "seconds": seconds,
            **host}


def _bind_test_run(data: Any, client: Any, record: Dict[str, Any], handle: Any) -> Any:
    """The test start's own receipt bound where every STARTED writer of an invocation converges
    (``delegate_accepted.bind_started``, under its operation's decision lock: a sweep's read of the same start adopts
    this run, or this adopts its), its facts from its own recorded request (``recovered_custody``); ``None`` when it
    could not be bound now: its pending start stays watched on its store."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_reconcile import recovered_custody

    run_id = str((handle or {}).get("runId") or (handle or {}).get("jobId") or "")
    if not run_id:
        return None
    try:
        entry, shape = recovered_custody(data, client, record, run_id, custody.admitted_store_id(handle))
        entry.window_started_at = None  # its own receipt: the STARTED clock is its window, not a recovery's
        bound = custody.bind_started(data, entry, shape={**shape, "recovered_from_pending_invocation": False},
                                     observed_state=str(handle.get("state") or ""))
    except Exception:
        log.warning("Connection test %s: its run %s was not bound now; the sweep looks for it",
                    record["invocation_id"], run_id, exc_info=True)
        return None
    return bound.custody if bound.durable else None


def _host_copy(client: Any, invocation: str, handle: Any, *, ended: bool) -> Dict[str, Any]:
    """The test session's copy on the host: retired like every staged copy once its run ended there (nothing can
    run in it then), else kept where it is, named (its deadline still stops the session); ``none`` when no POST left."""
    from ouroboros import remote_deadline
    from ouroboros.remote_engines import remote_ref
    from ouroboros.remote_retirement import retire_staged
    from ouroboros.remote_workspace import run_folder

    record = remote_deadline.read(invocation) or {}
    ref = remote_ref(client.tunnel)
    if not record.get("posted") and not (handle or {}).get("runId"):
        return {"host_copy": "none"}
    if not ref.get("remote_root"):
        return {"host_copy": "none"}
    if ended and retire_staged(ref, invocation):
        return {"host_copy": "removed"}
    return {"host_copy": "kept", "host_copy_path": run_folder(ref["remote_root"], invocation)}


async def api_engine_connection_test_session(request: Request) -> JSONResponse:
    """POST /api/engine-connections/{name}/test-session ``{"harness", "trusted": true, "store", "principal"}``: the
    owner's trust is said in the request (the consent beside the button), bound to the store and SSH principal the
    shown check proved; the engine must be saved."""
    from ouroboros import remote_engines

    from ouroboros.gateway._helpers import request_json_or

    name = _name(request)
    body = await request_json_or(request, {})
    harness = str((body or {}).get("harness") or "") if isinstance(body, dict) else ""
    if not any(row.get("name") == name for row in remote_engines.engine_connection_rows()):
        return json_error(f"no saved computer is named {name!r}; save it first", 404)
    store, principal = (str(body.get(key) or "") if isinstance(body, dict) else "" for key in ("store", "principal"))
    if not harness or not isinstance(body, dict) or body.get("trusted") is not True or not store or not principal:
        return json_error("a test session names its agent (harness), the owner's trust (trusted: true) and the store "
                          "and SSH principal its check proved (store, principal)", 400)
    return JSONResponse(await asyncio.to_thread(test_session, name, harness, store=store, principal=principal))


# Longer than Claudexor's own 75-minute bound on its one writing step (the archive streamed for up to an hour, then
# the transaction), so its own answer, with what proves the install, normally settles it: a stop here leaves an
# unknown outcome that no read can prove.
INSTALL_WAIT_SEC = 90 * 60  # the install itself: Claudexor's own installer, run by its CLI on this Mac
PREFLIGHT_WAIT_SEC = 60
# Claudexor's digest of the preflight it answered: opaque, passed back verbatim as one argv word (never a flag).
_DIGEST = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._+/=-]{7,199}")
_INSTALL_LOCK = threading.Lock()
_SHOWN: Dict[str, Tuple[str, str]] = {}  # name -> (destination, digest) of the empty preflight last shown: one press
# SSH destination -> the install there whose outcome is unknown: its digest (never sent again), whether Claudexor said
# it had activated it (a separate known fact its read-back still reports) and its proof (``_proof`` of Claudexor's
# context.server and context.runtime): only a read showing exactly that proves it. Keyed by where it was sent, so a
# row renamed keeps it and a row re-pointed elsewhere never inherits it.
_UNKNOWN_INSTALLS: Dict[str, Dict[str, Any]] = {}
_INSTALLING: set = set()  # names whose install is running now: a second press is refused, not queued


def _installer() -> Tuple[List[str], str]:
    """This Mac's Claudexor CLI for a remote engine's Check or Install (this version's pinned one), and what failed when
    there is none (``""`` when found). Both presses are explicit owner actions, so a missing CLI is prepared here, once
    per press: the runtime manager's ``ensure`` of this version's pin, which an attach to a newer engine no longer makes
    on its own; never in a process that only attaches (an isolated review prepares no engine)."""
    from ouroboros.claudexor_runtime import ClaudexorRuntimeError, get_runtime_manager
    from ouroboros.review_run_isolation import attach_home, run_cap_from_env

    manager = get_runtime_manager()
    command = manager.resolve_cli_command(require_npm=False)
    if command:
        return command, ""
    if attach_home() is not None or run_cap_from_env() is not None:
        return [], "an isolated review prepares no engine"
    try:
        manager.ensure()
    except ClaudexorRuntimeError as exc:
        return [], f"{exc.code}: {str(exc)[:300]}"
    command = manager.resolve_cli_command(require_npm=False)
    return command, ("" if command else "the prepared runtime offers no Claudexor CLI")


def _installer_unready(failure: str) -> str:
    """The press's refusal when this Mac's Claudexor installer could not be prepared (``failure``: what failed): nothing
    ran on the server, and the ways that remain: a separate install there and, below the release that served this
    computer's engine data (``claudexor_served_runtime.engine_standing``), an update to a version that pins it."""
    from ouroboros.claudexor_served_runtime import engine_standing

    try:
        standing = engine_standing()
    except Exception:  # unreadable: the way that holds either way
        log.debug("The engine standing is unreadable for the installer's words", exc_info=True)
        standing = {}
    served = standing["record"]["version"] if standing.get("relation") in ("below", "major_differs") else ""
    return (f"The Claudexor installer could not be prepared on this computer: {failure}. Nothing was run on the server. "
            "You can install Claudexor separately on the server" + (
                f", or update Ouroboros to a version that pins Claudexor {served} or newer" if served else "") + ".")


def _cli(name: str, args: List[str], wait_sec: float, *, effect: bool = False) -> Dict[str, Any]:
    """One run of this Mac's Claudexor CLI (``claudexor remote …``, its pinned managed command, no shell, a tracked
    child) answering JSON. A missing CLI is prepared by this press first (``_installer``); one that cannot be, or a read
    that is not its JSON, is a typed refusal, never a success. With ``effect`` (the install) a command that ran but
    gave no readable answer (killed at its time limit, stopped, not its JSON) is ``install_outcome_unknown``: something
    may have been installed."""
    import json

    from ouroboros import remote_engines
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    command, failure = _installer()
    if not command:
        return {"ok": False, "code": "engine_install_unavailable", "message": _installer_unready(failure)}
    try:
        answer = remote_engines.run_tracked([*command, "remote", *args, "--json"], timeout_sec=wait_sec,
                                            what=f"Claudexor's {args[0]} for {name}", check=False)
    except ClaudexorUnavailable as exc:
        # Refused before it started (this generation stopping, the command not startable): nothing was sent.
        unsent = exc.code in ("remote_engine_stopping", "remote_ssh_unavailable")
        return {"ok": False, "code": "install_outcome_unknown" if effect and not unsent else exc.code,
                "message": str(exc)[:600]}
    try:
        body = json.loads(answer.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("ok"), bool):
        if effect:
            return {"ok": False, "code": "install_outcome_unknown", "message": (
                "Claudexor's install gave no readable answer, so whether it installed anything is unknown. Check "
                "again: it reads the server; nothing is installed a second time on the same confirmation.")}
        return {"ok": False, "code": "engine_install_unavailable" if answer.code in (1, 2, 64, 127) else
                "install_answer_unreadable", "message": (
                    "This computer's Claudexor does not offer the server install yet (its answer was not the expected "
                    "JSON). Install Claudexor there yourself or from the Claudexor app, then Check again.")}
    return body


def _said(value: Any, keys: tuple) -> Dict[str, Any]:
    """Only the named fields of a CLI object, each a short string, number or boolean (its answer is shown, not run)."""
    if not isinstance(value, dict):
        return {}
    return {key: (value[key][:300] if isinstance(value[key], str) else value[key]) for key in keys
            if isinstance(value.get(key), (str, int, float, bool)) and not isinstance(value.get(key), dict)}


_SERVER = ("hostname", "user", "uid", "home", "target")
_INSTALL = ("version", "buildSha", "archiveSha256", "root", "sudo")
_RUNTIME = ("version", "buildSha", "protocolMajor", "target", "pointer")
# What Claudexor proved of an install that did not finish (its ``context``): ``activated`` true or false only where it
# proved it (absent: not known) and the ``step`` (install | verify). Only what it said is passed on; nothing is
# inferred. Its expected ``server`` and ``runtime`` stay here as that install's proof (``_proof``), never shown.
_CONTEXT = ("activated", "step")


def _server(value: Any) -> Dict[str, Any]:
    """The server a CLI answer names (``_SERVER``) with its SSH host keys by type and fingerprint only: a raw key is
    never passed on."""
    out = _said(value, _SERVER)
    keys = value.get("hostKeys") if isinstance(value, dict) else None
    if isinstance(keys, list):
        out["hostKeys"] = [key for key in (_said(item, ("type", "fingerprint")) for item in keys[:8])
                           if key.get("fingerprint")]
    return out


def _proof(server: Any, runtime: Any) -> str:
    """What proves one install (the ``PROVE`` of Claudexor's ``remote install``): exactly its server (hostname, user,
    uid, home, target, host keys) and its runtime, its own pointer included, as one canonical string; "" when either
    is not named whole. A version, an address or a signed release alone never matches it."""
    if not isinstance(server, dict) or not isinstance(runtime, dict) or not isinstance(server.get("hostKeys"), list):
        return ""
    keys = [{"type": key.get("type"), "fingerprint": key.get("fingerprint")} for key in server["hostKeys"]
            if isinstance(key, dict)]
    named = {"server": {**{field: server.get(field) for field in _SERVER}, "hostKeys": keys},
             "runtime": {field: runtime.get(field) for field in _RUNTIME}}
    values = [*(named["server"][field] for field in _SERVER), *named["runtime"].values()]
    whole = bool(keys) and all(key["type"] and key["fingerprint"] for key in keys) and all(
        value not in (None, "") for value in values)
    return json.dumps(named, sort_keys=True) if whole else ""


def _read_back(earlier: Dict[str, Any], state: str, body: Dict[str, Any]) -> str:
    """What one read shows of an install whose outcome was unknown: ``completed`` only when it shows exactly that
    install's proof (``_proof``), ``absent`` when nothing is installed there now (the owner may choose again), else
    ``unproven``: the same version, address or signed release under another pointer or keys is not that install."""
    if state == "empty":
        return "absent"
    proof = str(earlier.get("proof") or "")
    if state == "installed" and proof and _proof(body.get("server"), body.get("runtime")) == proof:
        return "completed"
    return "unproven"


def _saved_row(name: str, settings: Any = None) -> Any:
    from ouroboros import remote_engines

    return next((item for item in remote_engines.engine_connection_rows(settings) if item.get("name") == name), None)


def _row_snapshot() -> Dict[str, Any]:
    """Read the connection settings together; the comparison and the following Check use these same values."""
    from ouroboros import remote_engines
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK, runtime_setting

    with SETTINGS_ENV_LOCK:
        return {key: runtime_setting(key, None)
                for key in (remote_engines.ENGINE_CONNECTIONS_KEY, remote_engines.TRUST_KEY)}


def _same_recipient(server: Dict[str, Any], check: Dict[str, Any]) -> bool:
    """Match the SSH key and login uid actually observed by Check against the install receipt."""
    target = check.get("target") if isinstance(check.get("target"), dict) else {}
    key, _, uid = str(target.get("principal") or "").rpartition("/")
    keys = {item.get("fingerprint") for item in server.get("hostKeys") or [] if isinstance(item, dict)}
    return bool(key) and key in keys and uid.isdecimal() and uid == str(server.get("uid"))


def preflight(name: str) -> Dict[str, Any]:
    """Add engine's read before any install (``claudexor remote preflight <ssh_host> --json``; files only, nothing is
    started): ``state`` ``empty`` (no runtime there: ``server`` with its host keys, the ``install`` it would make and
    the ``digest`` an install must name), ``installed`` (a runtime is there: an ordinary connection, no install; its
    ``runtime``; whether its engine runs is ``check``'s) or ``blocked`` (``problem``, no button). After an install
    whose outcome was unknown, ``after_unknown`` marks its read-back, a failed read included, and ``read_back`` says
    what this read shows of it by Claudexor's own proof only (``_read_back``)."""
    row = _saved_row(name)
    if row is None:
        return {"name": name, "ok": False, "code": "remote_engine_unconfigured", "message": "Save the engine first."}
    destination = str(row["ssh_host"])
    body = _cli(name, ["preflight", destination], PREFLIGHT_WAIT_SEC)
    state = str(body.get("state") or "")
    problem = body.get("problem") if isinstance(body.get("problem"), dict) else {}
    digest = str(body.get("digest") or "")
    if body.get("ok") is True:
        out = {"name": name, "ok": True, "state": state if state in ("empty", "installed", "blocked") else "unknown",
               "destination": destination, "server": _server(body.get("server"))}
    else:  # a read that failed is answered too, with what it leaves unconfirmed
        out = {"name": name, "ok": False, "code": str(body.get("code") or "install_check_failed")[:80],
               "message": str(body.get("message") or "")[:600]}
    with _INSTALL_LOCK:
        earlier = _UNKNOWN_INSTALLS.get(destination)
        if earlier:  # what this read shows of it, a failed read included: an unconfirmed install is never dropped
            out["after_unknown"] = True
            out["read_back"] = _read_back(earlier, out["state"], body) if out["ok"] else "unread"
            if earlier.get("activated") is True:
                out["after_activated"] = True  # Claudexor had said it activated it before the interruption
        _SHOWN.pop(name, None)  # a new read replaces what was shown; only an empty one can be confirmed
        if not out["ok"]:
            return out
        if out["state"] == "empty":
            install = _said(body.get("install"), _INSTALL)
            # The press means the owner saw where, as whom and what: without each of them there is nothing to confirm.
            missing = [label for label, value in (("the machine", out["server"].get("hostname")),
                                                  ("the server's host keys", out["server"].get("hostKeys")),
                                                  ("the system user", out["server"].get("user")),
                                                  ("the version", install.get("version"))) if not value]
            if not _DIGEST.fullmatch(digest) or install.get("sudo") is not False or missing:
                return {"name": name, "ok": False, "code": "install_answer_unreadable", "message": (
                    "Claudexor's install check did not name " + (", ".join(missing) if missing else
                    "a valid confirmation, or did not say it installs without administrator rights") +
                    "; there is nothing to confirm, and nothing was installed.")}
            out.update(install=install, digest=digest)
            _SHOWN[name] = (destination, digest)
            _UNKNOWN_INSTALLS.pop(destination, None)  # a fresh read of an empty server: the owner may choose again
        elif out["state"] == "installed":
            out["runtime"] = _said(body.get("runtime"), _RUNTIME)
            if out.get("read_back") == "completed":  # exactly that install's server and runtime: it completed
                _UNKNOWN_INSTALLS.pop(destination, None)
        elif out["state"] == "blocked":
            out["problem"] = {"code": str(problem.get("code") or "")[:80],
                              "message": str(problem.get("message") or "")[:600]}
    return out


def install_engine(name: str, digest: str) -> Dict[str, Any]:
    """Add engine's "Install Claudexor", after the owner's explicit press for the preflight they saw
    (``claudexor remote install <ssh_host> --digest <digest> --json``): Claudexor's own installer, no administrator
    rights; Ouroboros runs no install script of its own. Only the digest of the empty preflight last shown for the
    same destination is sent, once. ``preflight_changed``: read again and let the owner choose again;
    ``install_outcome_unknown`` (Claudexor did not see the result of its writing step or of the read-only check after
    it, or its own answer was lost): only read again (``preflight``), never install again on that digest; only a read
    showing exactly its ``context.server`` and ``context.runtime`` proves it (``_proof``). ``context`` passes on what
    Claudexor proved (``activated``, ``step``). A success says the program is installed (``runtime``); Claudexor
    starts no engine. The optional attach-only ``check`` uses the unchanged row and must confirm the same SSH key
    and uid. Signing in to a subscription there and trusting the engine stay separate steps."""
    from ouroboros import remote_engines

    row = _saved_row(name)
    if row is None:
        return {"name": name, "ok": False, "code": "remote_engine_unconfigured", "message": "Save the engine first."}
    destination = str(row["ssh_host"])
    asked = (destination, str(digest or ""))
    with _INSTALL_LOCK:
        if name in _INSTALLING:
            return {"name": name, "ok": False, "code": "install_in_progress", "message": (
                "Another install there is already running from this Ouroboros; this press sent nothing.")}
        if (_UNKNOWN_INSTALLS.get(destination) or {}).get("digest") == asked[1]:
            return {"name": name, "ok": False, "code": "install_outcome_unknown", "message": (
                "The last install there has no known outcome: Check it again; it is not installed a second time.")}
        if not _DIGEST.fullmatch(asked[1]) or _SHOWN.get(name) != asked:
            return {"name": name, "ok": False, "code": "preflight_changed", "message": (
                "This is not the install check shown for this server now: Check it again, then choose again.")}
        _SHOWN.pop(name, None)  # one press per shown check
        _INSTALLING.add(name)
    try:
        body = _cli(name, ["install", destination, "--digest", asked[1]], INSTALL_WAIT_SEC, effect=True)
    finally:
        with _INSTALL_LOCK:
            _INSTALLING.discard(name)
    if body.get("ok") is not True or body.get("outcome") != "installed":
        code = str(body.get("code") or ("install_outcome_unknown" if body.get("ok") is True else "install_failed"))[:80]
        raw = body.get("context") if isinstance(body.get("context"), dict) else {}
        context = _said(raw, _CONTEXT)
        if code == "install_outcome_unknown":
            with _INSTALL_LOCK:  # what a later read must show to prove it: Claudexor's context.server and .runtime
                _UNKNOWN_INSTALLS[destination] = {"digest": asked[1], "activated": context.get("activated") is True,
                                                  "proof": _proof(raw.get("server"), raw.get("runtime"))}
        message = str(body.get("message") or "")
        if not message and code == "install_outcome_unknown":
            message = "Claudexor answered without saying it installed; Check again: it reads the server."
        # Every refusal needs a new read before any press: the digest just sent is spent (``_SHOWN`` was cleared),
        # nothing is sent again here.
        return {"name": name, "ok": False, "code": code, "message": message[:600],
                **({"context": context} if context else {})}
    with _INSTALL_LOCK:
        _UNKNOWN_INSTALLS.pop(destination, None)
    server = _server(body.get("server"))
    out = {"name": name, "ok": True, "outcome": "installed", "destination": str(body.get("destination") or destination)[:300],
           "server": server, "runtime": _said(body.get("runtime"), _RUNTIME)}
    fresh = _row_snapshot()
    if _saved_row(name, fresh) == row:
        check = remote_engines.check(name, settings=fresh)
        if _same_recipient(server, check):
            out["check"] = check
    return out


async def api_engine_connection_preflight(request: Request) -> JSONResponse:
    """POST /api/engine-connections/{name}/preflight: what an install there would be (``preflight``), read only."""
    return JSONResponse(await asyncio.to_thread(preflight, _name(request)))


async def api_engine_connection_install(request: Request) -> JSONResponse:
    """POST /api/engine-connections/{name}/install ``{"confirm": true, "digest"}``: the owner's one explicit press of
    Install Claudexor for the preflight they were shown (``install_engine``)."""
    from ouroboros.gateway._helpers import request_json_or

    body = await request_json_or(request, {})
    if not isinstance(body, dict) or body.get("confirm") is not True or not isinstance(body.get("digest"), str) \
            or not body.get("digest"):
        return json_error("Install needs the owner's explicit press (confirm: true) for the install check shown "
                          "(digest)", 400)
    return JSONResponse(await asyncio.to_thread(install_engine, _name(request), body["digest"]))


async def api_engine_connections(request: Request) -> JSONResponse:
    """GET /api/engine-connections[?runs=<id>,<id>…]: ``runs`` names the runs a room's cards show (at most
    ``RUNS_ASKED_MAX``), each answered by id, never by a scan of the sessions' history."""
    runs = str(request.query_params.get("runs") or "").split(",")
    return JSONResponse(await asyncio.to_thread(_listing, runs))


async def api_remote_session_permission(request: Request) -> JSONResponse:
    """The owner's "If MacBook Pro goes silent" for one running remote session, applied at once on its engine."""
    from ouroboros import remote_deadline
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    from ouroboros.gateway._helpers import request_json_or

    body = await request_json_or(request, None)
    policy = body.get("policy") if body is not None else None
    until = body.get("finish_until") if body is not None else None
    if policy not in (remote_deadline.POLICY_STOP, remote_deadline.POLICY_FINISH):
        return json_error("policy must be stop or finish_until (with finish_until, epoch seconds)", 400)
    finish = policy == remote_deadline.POLICY_FINISH
    try:
        if finish or until is not None:
            until = remote_deadline.finish_time(until, future=finish)
    except ValueError as exc:
        return json_error(str(exc), 400)
    from ouroboros.gateway.owner_settings import owner_audit

    invocation = str(request.path_params["invocation"])
    try:
        answer = await asyncio.to_thread(remote_deadline.change_policy, invocation, policy, finish_until=until)
    except ValueError as exc:
        owner_audit(request, "remote_session_permission", {"invocation_id": invocation, "policy": policy,
                                                          "outcome": "refused"})
        return json_error(str(exc), 409)
    except remote_deadline.RecordUnwritten as exc:
        answer = {"outcome": "unconfirmed", "code": exc.reason,
                  "message": "This computer could not confirm the permission record. Read it again."}
    except ClaudexorUnavailable as exc:
        answer = {"outcome": "unreachable", "code": exc.code, "message": str(exc)[:400]}
    owner_audit(request, "remote_session_permission", {"invocation_id": invocation, "policy": policy,
                                                      "finish_until": until, "outcome": answer["outcome"]})
    return JSONResponse(answer)


async def api_remote_session_release(request: Request) -> JSONResponse:
    """The owner lets the files still on the host go: its host copy may then be removed with them. A record this
    computer cannot read, or whose lock or write fails, is refused (409) and nothing is let go."""
    from ouroboros import remote_returns
    from ouroboros.gateway.owner_settings import owner_audit

    invocation = str(request.path_params["invocation"])
    try:
        released = await asyncio.to_thread(remote_returns.release, invocation)
    except OSError as exc:  # nothing was let go: the record keeps every decision it holds
        owner_audit(request, "remote_session_release_copy", {"invocation_id": invocation, "outcome": "refused",
                                                             "code": remote_returns.errno_name(exc)})
        return json_error(f"{exc.strerror or exc}; nothing was let go", 409)
    owner_audit(request, "remote_session_release_copy", {"invocation_id": invocation, "released": released})
    return JSONResponse({"released": released})


async def api_engine_connection_check(request: Request) -> JSONResponse:
    from ouroboros import remote_engines

    name = _name(request)
    if not any(row.get("name") == name for row in remote_engines.engine_connection_rows()):
        return json_error(f"no saved engine connection is named {name!r}; save it first", 404)
    return JSONResponse(await asyncio.to_thread(remote_engines.check, name))


async def api_engine_connection_disconnect(request: Request) -> JSONResponse:
    from ouroboros import remote_engines

    name = _name(request)
    if not remote_engines.CONNECTION_NAME.fullmatch(name):  # a removed row's name still closes its tunnel
        return json_error(f"{name!r} is not an engine connection name", 404)
    # ``closed`` is True (stopped), False (none was running) or None (the stop is unconfirmed: never said closed).
    return JSONResponse({"name": name, "closed": await asyncio.to_thread(remote_engines.retire, name)})


def _remote_model_sources(client: Any, *, timeout_sec: Optional[float] = None) -> tuple[list[dict], bool]:
    from ouroboros.gateway.models import account_catalog_supported
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        operations = client.operations(timeout_sec=timeout_sec)
    except ClaudexorUnavailable:
        operations = []  # no declared accounts view; retain the ordinary model listing
    tiers = all(account_catalog_supported(operations, path) for path in
                ("/v2/model-sources", "/v2/model-sources/:id/models"))
    view = client.list_model_sources(view="accounts" if tiers else None, timeout_sec=timeout_sec)
    rows = view.get("sources")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else [], tiers


def _remote_account_rows(response: dict, source: str) -> list[tuple[str, dict, list[dict]]]:
    """Keep only catalogs naming their enclosing source and exact profile; no other account stands in for one."""
    accounts = response.get("accounts")
    if response.get("source") != source or not isinstance(accounts, list):
        return []
    rows = []
    for account in accounts:
        if not isinstance(account, dict):
            continue
        pin, catalog = account.get("credentialProfileId"), account.get("catalog")
        if (not isinstance(pin, str) or not pin or not isinstance(catalog, dict)
                or catalog.get("source") != source or catalog.get("credentialProfileId") != pin):
            continue
        models = catalog.get("models")
        rows.append((pin, catalog, [m for m in models if isinstance(m, dict)] if isinstance(models, list) else []))
    return rows


def _remote_model_tiers(catalog: dict, models: list[dict]) -> dict[str, list[str]]:
    """Positive normalized tiers only, using the same provenance distinctions as the owned catalog reader."""
    shipped = r"bundled|hint|static"
    if re.search(shipped, str(catalog.get("provenance") or ""), re.I):
        return {}
    result = {}
    for model in models:
        identifier, processing = model.get("id"), model.get("processing")
        if (not isinstance(identifier, str) or not identifier or not isinstance(processing, dict)
                or model.get("origin") == "hint" or processing.get("eligible") is False
                or re.search(shipped, str(processing.get("source") or ""), re.I)):
            continue
        modes = processing.get("modes")
        if isinstance(modes, list):
            result[identifier] = [mode for mode in modes if mode in ("standard", "economy", "fast", "ultrafast")]
    return result


def observed_remote_main_pin(name: str, source: str, model: str, pin: str, *, settings: dict) -> Optional[tuple]:
    """Read selected-engine metadata on its open, trusted tunnel; do not attach, start or consult the owned store."""
    from ouroboros import remote_engines
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        with remote_engines.gateway(name, settings=settings, attach=False, timeout_sec=2) as client:
            sources, accounts = _remote_model_sources(client, timeout_sec=2)
            descriptor = next((row for row in sources if row.get("id") == source), None)
            ceiling = (descriptor or {}).get("processingPreferences")
            if (not accounts or not client.store_identity or not (descriptor or {}).get("accountCatalog")
                    or not isinstance(ceiling, list) or "ultrafast" not in ceiling):
                return None
            answer = client.list_source_models(source, credential_profile_id=pin, view="accounts", timeout_sec=2)
            rows = [(catalog, models) for profile, catalog, models in _remote_account_rows(answer, source) if profile == pin]
            if len(rows) != 1:
                return None
            catalog, models = rows[0]
            fingerprint = catalog.get("accountFingerprint")
            if not isinstance(fingerprint, str) or not fingerprint:
                return None
            mode = "listed" if "ultrafast" in _remote_model_tiers(catalog, models).get(model, ()) else "unknown"
            return client.store_identity, fingerprint, mode
    except ClaudexorUnavailable:
        return None


def _catalog(name: str) -> Dict[str, Any]:
    """What a connected engine serves: raw model sources with their models (Main, API rows), agent harnesses
    (session rows), each model a route id composed by ``provider_models.claudexor_route``, and that engine's own
    account roster (the pins its routes may name; never this computer's accounts)."""
    from ouroboros import remote_engines
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.provider_models import claudexor_route

    try:
        client = remote_engines.gateway(name, new_work=False, attach=False)
    except ClaudexorUnavailable as exc:
        return {"name": name, "state": "offline" if exc.code == "remote_engine_offline" else "unavailable",
                "code": exc.code, "message": str(exc)[:400]}
    sources: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    store = ""
    try:
        try:
            remote_engines.admit_new_work(name, client.store_identity, str(client.tunnel.get("principal") or ""))
            store = client.store_identity
        except ClaudexorUnavailable:
            pass  # Check can still show sign-ins before trust; it offers no pinned tier evidence then.
        entries, account_view = (_remote_model_sources(client) if store else
                                 (client.list_model_sources().get("sources") or [], False))
        for source in entries:
            identifier = str((source or {}).get("id") or "")
            if not identifier:
                continue
            # An explicitly empty list is that source's own word on tiers, whether or not it keeps account catalogs.
            tier_fields = {"processingPreferences": []} if store and source.get("processingPreferences") == [] else {}
            try:
                if account_view and source.get("accountCatalog") is True:
                    answer = client.list_source_models(identifier, view="accounts")
                    rows = _remote_account_rows(answer, identifier)
                    modes = source.get("processingPreferences")
                    if isinstance(modes, list):
                        tier_fields["processingPreferences"] = [mode for mode in modes if isinstance(mode, str)]
                    tier_fields["account_tiers"] = [
                        {"profile_id": profile, "fingerprint": fingerprint, "modes": _remote_model_tiers(catalog, records)}
                        for profile, catalog, records in rows
                        if isinstance(fingerprint := catalog.get("accountFingerprint"), str) and fingerprint]
                    models = [model for _profile, _catalog, records in rows for model in records]
                    if not models:  # retain the ordinary picker list, without treating it as tier evidence
                        models = client.list_source_models(identifier).get("models") or []
                else:
                    models = client.list_source_models(identifier).get("models") or []
            except ClaudexorUnavailable as exc:
                errors.append({"source": identifier, "code": exc.code, "message": str(exc)[:300]})
                models = []
            projected = {}
            for model in models:
                if isinstance(model, dict) and model.get("id"):
                    mid = str(model["id"])
                    projected.setdefault(mid, {"id": mid, "label": str(model.get("label") or mid),
                                               "value": claudexor_route(name, identifier, mid)})
            sources.append({"id": identifier, "label": str(source.get("label") or identifier),
                            "credentialHarness": str(source.get("credentialHarness") or ""),
                            "models": list(projected.values()), **tier_fields})
        harnesses = sorted(str(row.get("id") or "") for row in client.harnesses() if row.get("id"))
        roster = _roster(client)
    except ClaudexorUnavailable as exc:
        return {"name": name, "state": "unavailable", "code": exc.code, "message": str(exc)[:400]}
    finally:
        client.close()
    return {"name": name, "state": "connected", "sources": sources, "harnesses": harnesses, "errors": errors,
            **({"store_id": store} if store else {}), **roster}


def _roster(client: Any) -> Dict[str, Any]:
    """The remote engine's own accounts (``GET /v2/credential-profiles``, judged by the reader the local roster uses):
    ``accounts_state`` ``ok`` with the rows, or ``unread`` with the engine's code, never an empty list for unread.
    A row carries ``location_refused`` only where that engine types Google's refusal of a signed-in Antigravity account
    where it runs on a status it does not call ``stale`` (Claudexor #793, the reader the browser applies to its own
    rows); its words stay with that engine. ``credential_kind`` rides only where that engine names one: a model source
    admits no other kind than its managed sign-in, a session takes any."""
    from ouroboros.gateway.claudexor_passive import roster_error
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        roster = client.credential_profiles()
    except ClaudexorUnavailable as exc:
        return {"accounts_state": "unread", "accounts_code": exc.code}
    if error := roster_error(roster):
        return {"accounts_state": "unread", "accounts_code": error}
    accounts = []
    for wrapper in roster["profiles"]:
        profile, status = wrapper["profile"], wrapper.get("status") if isinstance(wrapper.get("status"), dict) else {}
        refused = (profile["harness_id"] == "agy" and bool(profile["profile_id"]) and status.get("harness_id") == "agy"
                   and status.get("profile_id") == profile["profile_id"] and status.get("availability") == "available"
                   and status.get("verification") == "failed" and status.get("verification_source") == "vendor"
                   and status.get("verification_reason") == "unsupported_location" and status.get("stale") is not True)
        accounts.append({"harness_id": profile["harness_id"], "profile_id": profile["profile_id"],
                         "label": str(profile.get("display_name") or profile["profile_id"]),
                         "enabled": profile.get("enabled") is not False,
                         "verification": str(status.get("verification") or "unknown"),
                         "availability": str(status.get("availability") or "unknown"),
                         **({"credential_kind": kind} if (kind := str(profile.get("credential_kind") or "")) else {}),
                         **({"location_refused": True} if refused else {})})
    return {"accounts_state": "ok", "accounts": accounts}


async def api_engine_connection_catalog(request: Request) -> JSONResponse:
    return JSONResponse(await asyncio.to_thread(_catalog, _name(request)))


def engine_connection_routes() -> List[Route]:
    from ouroboros.gateway.owner_settings import api_engine_silent_period  # a settings write: the writer's own seam

    return [
        Route("/api/engine-connections", endpoint=api_engine_connections, methods=["GET"]),
        Route("/api/engine-connections/ssh-hosts", endpoint=api_engine_connection_ssh_hosts, methods=["GET"]),
        Route("/api/engine-connections/{name}/check", endpoint=api_engine_connection_check, methods=["POST"]),
        Route("/api/engine-connections/{name}/disconnect", endpoint=api_engine_connection_disconnect,
              methods=["POST"]),
        Route("/api/engine-connections/{name}/catalog", endpoint=api_engine_connection_catalog, methods=["GET"]),
        Route("/api/engine-connections/{name}/test-session", endpoint=api_engine_connection_test_session,
              methods=["POST"]),
        Route("/api/engine-connections/{name}/preflight", endpoint=api_engine_connection_preflight, methods=["POST"]),
        Route("/api/engine-connections/{name}/install", endpoint=api_engine_connection_install, methods=["POST"]),
        Route("/api/engine-connections/{name}/silent-period", endpoint=api_engine_silent_period, methods=["POST"]),
        Route("/api/remote-sessions/{invocation}/permission", endpoint=api_remote_session_permission,
              methods=["POST"]),
        Route("/api/remote-sessions/{invocation}/release-copy", endpoint=api_remote_session_release,
              methods=["POST"]),
        Route("/api/update/remote-impact", endpoint=api_update_remote_impact, methods=["GET"]),
    ]


__all__ = ["engine_connection_routes"]
