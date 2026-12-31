"""An engine answer to an ENTERED start POST is no proof the start created nothing (#3138, audit 980c602f).

Claudexor admits a command, can end it before any run and answer its own start with that command's 4xx
(``context.jobId``/``state``) while the POST still waits for the run's binding; later the same fact arrives
as 202 with the job id. The gateway also synthesizes a ControlProblem for a non-JSON body. So the delegated
start (``delegate_start``) and the admitted sweep's replay (``_recover_pending_invocation``) keep such a start's
token, registration and execution snapshot, read its accepted work through the engine's declared noncreating
lookup (``delegate_accepted.accepted_after_refusal``) and bind it once for the ordinary terminal owners. A miss
(not found, no lookup route, another store, a refused read) binds, sends and removes nothing. A first start whose
request is proven unsent (it never entered its POST, or our client could not connect or gave up still writing) is
closed as unsent; the separately proved first direct continuation rejection has its own sent outcome, never an unsent
start or a proof of no charge. A replay has no such exception.

Engine doubles only: the production gateway over a scripted transport (``Engine``), a stub or a bare loopback
listener. No live engine, provider or money.
"""
from __future__ import annotations

import functools
import http.client
import json
import os
import socket
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from ouroboros import delegate_collection as body, delegate_custody as c, delegate_custody_current as current
from ouroboros.gateways import claudexor as cx
from tests._delegated_transport_shared import (  # noqa: F401  (autouse fixture applies on import)
    _delegate_registry,
    _owned_gateway_uses_each_test_transport,
    _select_transport_access,
)
from tests._delegated_transport_shared import Engine, _rows, _start, _sweep, never_connected
from tests.test_delegate_continuation import _snapshot_count, _start as _stub_start

_REAL_GATEWAY = cx.ClaudexorGateway  # bound at import, before any test patches the name
WINDOW = {"code": "subscription_window_exhausted", "resetsAt": "2026-11-16T12:00:00Z",
          "safeMessage": "Subscription window spent before the run started"}


class _AcceptThenRefuse(Engine):
    """A creating POST admits its command, which ends before any run; the POST answers with that command's own
    ControlProblem (its status, ``context.jobId``, ``context.state``), as the engine does inside its bind wait."""

    def __init__(self, tmp_path, *, refuse=None, **kwargs):
        super().__init__(tmp_path, **kwargs)
        self.refuse = refuse  # (status, failure) the admitted command ends with, answered to its own POST

    def __call__(self, request):
        if not (request.url.path == "/v2/runs" and request.method == "POST" and self.refuse):
            return super().__call__(request)
        key, sent = request.headers.get("Idempotency-Key"), json.loads(request.read())
        self.creates.append((key, self.store, sent))
        status, failure = self.refuse
        job = self._held(key) or self.accept(key, sent, run=False, state="failed", spend=None, failure=failure,
                                             problem={"code": failure["code"], "message": failure["safeMessage"],
                                                      "status": status})
        return httpx.Response(status, json={"code": failure["code"], "message": failure["safeMessage"],
                                            "retryable": False, "context": {"jobId": job, "state": "failed"}})


def _delegating(tmp_path, monkeypatch, engine):
    _select_transport_access(monkeypatch, "readonly")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    monkeypatch.setattr(cx, "ClaudexorGateway", lambda *_a, **_k: engine.gateway())
    return _delegate_registry(tmp_path, monkeypatch)


def _synthesized(status):
    """The gateway's own ControlProblem for an engine answer whose body is not JSON (``http_<status>``)."""
    gateway = _REAL_GATEWAY(cx.DaemonEndpoint(host="127.0.0.1", port=1, token="fixture-token"))
    try:
        return gateway._problem(httpx.Response(status, text="<html>proxy refused the request</html>"), "POST")
    finally:
        gateway.close()


def _requested(root):
    return [row for row in c.custody_rows(root) if row["type"] == c.START_REQUESTED]


# -- the delegated start --------------------------------------------------------------------------------------

@pytest.mark.parametrize("timing", ["early_4xx", "late_202"])
def test_an_accepted_job_bound_from_its_refused_start_settles_once_like_its_late_receipt(tmp_path, monkeypatch,
                                                                                         timing):
    """The same admitted command, ended before any run with a spent subscription window. Answered early (its own
    429 inside the bind wait) the start reads and binds the job; answered late (202 with the job id) the start's
    own receipt binds it. Either way: started on the job, one STARTED row, one settlement through the job with the
    engine's typed failure and no cost (unknown, never zero), nothing sent again, nothing retired."""
    engine = _AcceptThenRefuse(tmp_path, refuse=(429, WINDOW) if timing == "early_4xx" else None)
    registry = _delegating(tmp_path, monkeypatch, engine)
    if timing == "late_202":
        engine.queue_runs = True  # admitted, its 202 names only the job
        payload = _start(registry)
    else:  # the early answer still names the one file this start prepared before its first send
        from ouroboros.tools import delegate

        drive = tmp_path / "task_drives" / registry._ctx.task_id
        drive.mkdir(parents=True, exist_ok=True)
        (drive / "one.md").write_bytes(b"known")
        payload = json.loads(delegate._delegate_start(registry._ctx, "Summarize the layout.", max_seconds=120,
                                                      input_files=[{"root": "task_drive", "path": "one.md"}]).text)
    (job, command), = engine.commands.items()
    if timing == "late_202":
        command.update(state="failed", failure=dict(WINDOW), spend=None)  # it ends before any run, after the 202
    token = _requested(tmp_path)[0]["invocation_id"]
    assert (payload["status"], payload["run_id"], payload["invocation_id"]) == ("started", job, token), payload
    started, = _rows(tmp_path, c.STARTED, token)
    if timing == "early_4xx":
        assert payload["lookup"]["start_refusal"] == {"code": "subscription_window_exhausted", "status": 429}
        assert (started["accepted_start_lookup"], started["start_refusal"]["status"]) == ("found", 429)
        assert "the engine answered this start with an error" in payload["note"].lower()
        assert "inputs: 1 file, 5 bytes, prepared before the first send" in payload["note"], payload["note"]
        said = payload["note"].split("\n", 1)[0]  # the note, before its receipt
        assert ("When the engine was read, the command it accepted had already ended (failed). lookup.problem is "
                f'the failure its job recorded. Use delegate_wait(run_id="{job}") to collect its outcome; if '
                "collection is still pending, the call may wait.") in said, said
        assert "its run" not in said, "the job ended before any run: no run is named"
    assert c.invocation_record(tmp_path, token)["state"] == "started" and c.pending_invocations(tmp_path) == []
    for _ in range(2):  # the body's ordinary collection, repeated: one settlement, one money row
        body.collect_terminal(tmp_path, job, gateway=engine.gateway(), detail=engine.gateway().get_run(job))
    settled = current.run(tmp_path, job)
    assert settled.settled and settled.terminal_state == "failed" and settled.cost_usd is None
    row, = _rows(tmp_path, c.SETTLED, run_id=job)
    assert (row["failure_code"], row["cost_usd"]) == ("subscription_window_exhausted", None), "typed, never success"
    assert len(_rows(tmp_path, c.LEDGER_RECORDED)) == 1 and _rows(tmp_path, c.START_FAILED, token) == []
    assert len(engine.creates) == 1 and not any(method == "DELETE" for method, _path in engine.paths)


@pytest.mark.parametrize("found", ["failed_behind_its_refusal", "live"])
def test_a_nannys_first_receipt_calls_a_found_ended_start_ended_never_live(tmp_path, monkeypatch, found):
    """The host's first start of a configured nanny, read through the receipt its first round gets. The engine
    answered the POST with its command's own 429 yet had accepted that command, which ended before any run (its job
    has no run id): the start stays the accepted one (started on the job, one STARTED row, nothing sent again), and
    the receipt names the accepted command, the state the read observed, the failure its job recorded and that
    delegate_wait on that id returns the outcome once the host has collected it, never that a run ran, ended or is
    live. An ordinary accepted start states its acceptance and the id to supervise it by, and claims no state."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.tools import delegate

    engine = _AcceptThenRefuse(tmp_path, refuse=(429, WINDOW) if found == "failed_behind_its_refusal" else None)
    registry = _delegating(tmp_path, monkeypatch, engine)
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, _spec: delegate._delegate_start(
        ctx, prompt, max_seconds=120))
    wake = subagent_bootstrap._pre_start_leaf(registry._ctx, {"configured_subagent": {}},
                                              {"canonical_work_order": "Summarize the layout."})
    (job, command), = engine.commands.items()
    receipt = json.loads(wake)
    assert (receipt["status"], receipt["startup"]["status"], receipt["startup"]["run_id"]) == (
        "configured_session_started", "started", command["run"] or job), receipt
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance = messages[0]["content"]
    assert "LIVE" not in guidance and "its run" not in guidance, guidance
    if found == "live":
        assert ("The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise "
                "it by, and delegate_wait reads its state.") in guidance and "already ended" not in guidance, guidance
        return
    assert command["run"] is None and receipt["startup"]["lookup"]["problem"]["status"] == 429, receipt
    assert ("The engine had accepted this start. When the engine was read, the command it accepted had already ended "
            "(failed). The receipt's startup.lookup.problem is the failure its job recorded. "
            f'Use delegate_wait(run_id="{job}") to collect its outcome; if collection is still pending, the call may '
            "wait.") in guidance, guidance
    token = _requested(tmp_path)[0]["invocation_id"]
    assert len(_rows(tmp_path, c.STARTED, token)) == 1 and c.invocation_record(tmp_path, token)["state"] == "started"
    assert len(engine.creates) == 1 and _rows(tmp_path, c.START_FAILED, token) == []


class _BoundBeforeItsAnswer(_AcceptThenRefuse):
    """The start's POST is accepted; while it still waits, ``reader`` (the periodic sweep) reads and binds the accepted
    command, and only then does the POST's error arrive: that command's own 429 when it ended before any run
    (``ended``), else a proxy's error page over a command that is still running. The POST lands in the store
    ``lands_in`` names, else the one the start's handshake saw."""

    def __init__(self, tmp_path, *, ended, lands_in=""):
        super().__init__(tmp_path, refuse=(429, WINDOW) if ended else None)
        self.ended, self.reader, self.lands_in = ended, None, lands_in

    def __call__(self, request):
        if not (request.url.path == "/v2/runs" and request.method == "POST" and self.reader is not None):
            return super().__call__(request)
        reader, self.reader, self.store = self.reader, None, self.lands_in or self.store
        if self.ended:
            answer = super().__call__(request)
        else:
            key, sent = request.headers.get("Idempotency-Key"), json.loads(request.read())
            self.creates.append((key, self.store, sent))
            self._held(key) or self.accept(key, sent)  # accepted and running
            answer = httpx.Response(502, text="<html>bad gateway</html>")
        reader()  # the command exists now; the start's own answer has not arrived
        return answer


@pytest.mark.parametrize("sweep", ["saw_it_fail", "saw_it_running", "saw_it_fail_then_collected"])
def test_a_start_whose_command_a_sweep_bound_first_answers_with_that_handle(tmp_path, monkeypatch, sweep):
    """The sweep reads and binds the accepted command while the start's POST still waits; then
    the POST's error arrives. The start answers with that same invocation's custody (started on that handle,
    nothing read or sent again) and what is already recorded of its end on that store and invocation: the state
    the sweep's validated lookup saw, recorded with its binding, or custody's own terminal once collected. A
    binding whose read saw the command running claims no end. The nanny's first receipt says the same, and a later
    retry_of hears that the invocation is bound in custody under that id, never called a run, with the same end."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.tools import delegate

    engine = _BoundBeforeItsAnswer(tmp_path, ended=sweep != "saw_it_running")
    registry = _delegating(tmp_path, monkeypatch, engine)
    handle, seen = ("run-1", "running") if sweep == "saw_it_running" else ("job-1", "failed")

    def sweep_reads_first():
        outcome, = _sweep(tmp_path, engine, live={registry._ctx.task_id})  # its owner is live: bound, never settled
        assert (outcome["action"], outcome["run_id"], outcome["state"]) == ("accepted_start_bound", handle, seen)
        if sweep == "saw_it_fail_then_collected":
            body.collect_terminal(tmp_path, handle, gateway=engine.gateway(), detail=engine.gateway().get_run(handle))

    engine.reader = sweep_reads_first
    with monkeypatch.context() as first:  # the host's first start of the nanny, as its bootstrap sends it
        first.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, _spec: delegate._delegate_start(
            ctx, prompt, max_seconds=120))
        wake = subagent_bootstrap._pre_start_leaf(registry._ctx, {"configured_subagent": {}},
                                                  {"canonical_work_order": "Summarize the layout."})
    receipt = json.loads(wake)
    payload, token = receipt["startup"], _requested(tmp_path)[0]["invocation_id"]
    assert (receipt["status"], payload["status"], payload["run_id"], payload["recovered_without_start"]) == (
        "configured_session_started", "started", handle, True), receipt
    assert (payload["lookup"]["lookup"], payload["lookup"]["reason"], payload["lookup"]["action"]) == (
        "not_read", "invocation_started", "accepted_start_adopted"), payload["lookup"]
    said = payload["note"].split("\n", 1)[0]  # the note, before its receipt
    assert said.startswith("The engine answered this start with an error, yet it had accepted it; it is now in "
                           "custody and nothing was sent again.") and "its run" not in said, said
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance = messages[0]["content"]
    assert "LIVE" not in guidance and "its run" not in guidance, guidance
    wait = f'Use delegate_wait(run_id="{handle}") to collect its outcome; if collection is still pending, the call may wait.'
    if sweep == "saw_it_running":  # the read that bound it saw no end: none is claimed, delegate_wait reads its state
        assert not {"terminal_state", "accepted_start_state"} & set(payload) and "already ended" not in said, payload
        assert ("The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise "
                "it by, and delegate_wait reads its state.") in guidance and "already ended" not in guidance, guidance
        ended = ""
    elif sweep == "saw_it_fail":  # not collected: the end its binding's own validated read saw, and the handle
        assert payload["accepted_start_state"] == "failed" and "terminal_state" not in payload, payload
        ended = "When the engine was read to bind it, the command it accepted had already ended (failed)."
        assert f"{ended} {wait}" in said, said
        assert f"The engine had accepted this start. {ended} {wait}" in guidance, guidance
    else:  # collected: custody's own terminal record speaks first
        assert (payload["terminal_state"], payload["settled"], payload["accepted_start_state"]) == (
            "failed", True, "failed"), payload
        ended = "Custody records that it had already ended (failed)."
        assert f"{ended} {wait}" in said, said
        assert f"The engine had accepted this start. {ended} {wait}" in guidance, guidance
    assert len(engine.creates) == 1 and len(engine.lookups) == 1, "one POST; only the sweep read the engine"
    assert len(_rows(tmp_path, c.STARTED, token)) == 1 and _rows(tmp_path, c.START_FAILED, token) == []
    assert c.invocation_record(tmp_path, token)["state"] == "started"
    assert not _rows(tmp_path, c.SETTLED) or sweep == "saw_it_fail_then_collected", "an observation settles nothing"
    again = _start(registry, retry_of=token)  # what the model's retry_of hears of the same invocation
    assert (again["reason"], again["run_id"]) == ("invocation_already_started", handle), again
    assert again["detail"] == " ".join(filter(None, (
        "That invocation is already bound in custody under run_id (a run, or a command the engine accepted), "
        "so nothing is posted again.", ended, wait))), again
    assert len(engine.creates) == 1 and len(engine.lookups) == 1, "a refused retry reads and sends nothing"


@pytest.mark.parametrize("sweep", ["saw_it_fail", "saw_it_fail_then_collected"])
def test_a_queued_receipt_arriving_after_a_sweep_recorded_its_end_names_that_end(tmp_path, monkeypatch, sweep):
    """For a successful POST, the sweep reads and binds the accepted command while the start's POST
    still waits and sees it already failed (it ended before any run); then the POST's own reply arrives as an ordinary
    queued receipt naming only that job. The start keeps the one custody the sweep made, and its first answer, as the
    nanny's first receipt, names the end already recorded for that same invocation (what the sweep's validated read
    saw, or custody's terminal once collected) with the id that collects it, never a run or a wait for one. One POST,
    the sweep's one read, nothing else asked of the engine."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.tools import delegate

    engine = _AcceptThenRefuse(tmp_path)  # no refusal: the POST's receipt is the ordinary queued one
    registry = _delegating(tmp_path, monkeypatch, engine)
    engine.queue_runs = True

    def sweep_reads_first(job):  # inside the POST, once the command exists, before its receipt leaves
        engine.commands[job].update(state="failed", failure=dict(WINDOW), spend=None)
        outcome, = _sweep(tmp_path, engine, live={registry._ctx.task_id})  # its owner is live: bound, never settled
        assert (outcome["action"], outcome["run_id"], outcome["state"]) == ("accepted_start_bound", job, "failed")
        if sweep == "saw_it_fail_then_collected":
            body.collect_terminal(tmp_path, job, gateway=engine.gateway(), detail=engine.gateway().get_run(job))

    engine.on_accept = sweep_reads_first
    with monkeypatch.context() as first:  # the host's first start of the nanny, as its bootstrap sends it
        first.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, _spec: delegate._delegate_start(
            ctx, prompt, max_seconds=120))
        wake = subagent_bootstrap._pre_start_leaf(registry._ctx, {"configured_subagent": {}},
                                                  {"canonical_work_order": "Summarize the layout."})
    receipt = json.loads(wake)
    payload, token = receipt["startup"], _requested(tmp_path)[0]["invocation_id"]
    assert (receipt["status"], payload["status"], payload["run_id"]) == ("configured_session_started", "started",
                                                                         "job-1"), receipt
    wait = 'Use delegate_wait(run_id="job-1") to collect its outcome; if collection is still pending, the call may wait.'
    if sweep == "saw_it_fail":
        assert payload["accepted_start_state"] == "failed" and "terminal_state" not in payload, payload
        ended = "When the engine was read to bind it, the command it accepted had already ended (failed)."
    else:  # collected: custody's own terminal record speaks first
        assert (payload["terminal_state"], payload["settled"], payload["accepted_start_state"]) == (
            "failed", True, "failed"), payload
        ended = "Custody records that it had already ended (failed)."
    assert payload["note"].split("\n", 1)[0] == f"{ended} {wait}", payload["note"]  # before its receipt
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance = messages[0]["content"]
    assert f"The engine had accepted this start. {ended} {wait}" in guidance, guidance
    assert "LIVE" not in guidance and "delegate_wait reads its state" not in guidance, guidance
    assert len(engine.creates) == 1 and len(engine.lookups) == 1, "one POST; only the sweep read the engine"
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {"job-1"}, "one custody, the sweep's"
    assert c.invocation_record(tmp_path, token)["state"] == "started" and _rows(tmp_path, c.START_FAILED, token) == []
    assert bool(_rows(tmp_path, c.SETTLED)) is (sweep == "saw_it_fail_then_collected"), "an answer settles nothing"


def _unreadable_once_armed(armed):
    """``delegate_invocation.snapshot`` as a custody read after a binding decision would find it once ``armed`` holds
    anything: unreadable. Installed for one start's window; every read before arming (the sweep's own) is real."""
    from ouroboros import delegate_invocation

    real = delegate_invocation.snapshot

    def snapshot(*args, **kwargs):
        if armed:
            raise OSError("custody unreadable for this read")
        return real(*args, **kwargs)
    return delegate_invocation, snapshot


@pytest.mark.parametrize("read", ["readable", "unreadable"])
def test_a_receipt_from_another_store_than_a_sweeps_binding_names_both_apart(tmp_path, monkeypatch, read):
    """Unlike the same-store receipt above, the POST and the sweep name different jobs. While the start's one POST
    still waits, a sweep binds this invocation in store-a, where the same key holds another command, already failed
    (job-2); then the POST's own queued receipt names job-1 in store-b, where it landed. Custody keeps what
    ``bind_started`` decides (job-2, in its store), and run_id stays job-2 for every existing operation, but the answer
    never offers it as job-1: the start's note and the nanny's first receipt name both apart, each by its own id,
    store and state or recorded end (a state the receipt did not give is not claimed, nor job-1's run dir beside
    job-2), say that delegate_wait(run_id="job-2") addresses the saved binding and that this receipt gives job-1 no
    separate address to wait on, and claim no run. job-2's recorded end is told by job-2's id, never as the command
    the engine named. ``unreadable`` (fault control): a custody read after the binding decision would fail; the answer
    is the same, all of it from the binding as that decision read it. One POST, the sweep's one read."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.tools import delegate

    engine = _AcceptThenRefuse(tmp_path)  # no refusal: the POST's receipt is the ordinary queued one
    registry = _delegating(tmp_path, monkeypatch, engine)
    engine.queue_runs, engine.replace_at_post = True, "store-b"  # the one POST lands in store-b and names it
    armed = []
    module, failing = _unreadable_once_armed(armed)

    def sweep_reads_another_store(job):  # inside the POST: store-a holds an ended command under the same key and body
        command, engine.store = engine.commands[job], "store-a"
        engine.accept(command["key"], command["body"], run=False, state="failed", spend=None, failure=dict(WINDOW))
        outcome, = _sweep(tmp_path, engine, live={registry._ctx.task_id})  # its owner is live: bound, never settled
        assert (outcome["action"], outcome["run_id"], outcome["state"]) == ("accepted_start_bound", "job-2", "failed")
        engine.store = "store-b"  # the POST's receipt names the store it landed in
        if read == "unreadable":
            armed.append(True)

    engine.on_accept = sweep_reads_another_store
    with monkeypatch.context() as first:  # the host's first start of the nanny, as its bootstrap sends it
        first.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, _spec: delegate._delegate_start(
            ctx, prompt, max_seconds=120))
        first.setattr(module, "snapshot", failing)
        wake = subagent_bootstrap._pre_start_leaf(registry._ctx, {"configured_subagent": {}},
                                                  {"canonical_work_order": "Summarize the layout."})
    receipt = json.loads(wake)
    payload, token = receipt["startup"], _requested(tmp_path)[0]["invocation_id"]
    assert (receipt["status"], payload["status"], payload["run_id"]) == ("configured_session_started", "started",
                                                                         "job-2"), receipt
    assert current.run(tmp_path, "job-2").daemon_store_id == "store-a", "custody keeps the binding it held"
    assert (payload["start_admitted"], payload["bound_elsewhere"]) == (
        {"run_id": "job-1", "store_id": "store-b"},
        {"run_id": "job-2", "store_id": "store-a", "accepted_start_state": "failed"}), payload
    assert not {"terminal_state", "accepted_start_state"} & set(payload) and payload["run_dir"] is None, payload
    apart = ('The engine names "job-1" in store "store-b" as the command it accepted for this start; custody holds this '
             'invocation under run_id "job-2" in store "store-a" (bound_elsewhere), another store, so another command. '
             'When the engine was read to bind it, run_id "job-2" had already ended (failed). '
             'delegate_wait(run_id="job-2") addresses the saved binding; this receipt gives the command in store '
             '"store-b" no separate address to wait on.')
    assert payload["note"].split("\n", 1)[0] == apart, payload["note"]
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance = messages[0]["content"]
    assert guidance.endswith(f"\n{apart} Never rebuild its work; an explicit selector and new prompt create an "
                             "independent run. Every captured result still needs your disposition."), guidance
    assert "the receipt carries the id to supervise" not in guidance and "LIVE" not in guidance, guidance
    assert len(engine.creates) == 1 and len(engine.lookups) == 1, "one POST; only the sweep read the engine"
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {"job-2"}, "one custody, the sweep's"
    assert _rows(tmp_path, c.SETTLED) == [] and _rows(tmp_path, c.START_FAILED, token) == []


class _LostReplyAfterAcceptance(_AcceptThenRefuse):
    """The start's POST is accepted as a command that ends before any run, in the store ``lands_in`` names (else the
    one the start's handshake saw); ``reader`` (the periodic sweep), if any, binds it while the POST still waits, and
    then the POST's reply is lost: no answer at all reaches the start. ``reply_lost_at`` marks where in ``paths`` that
    happened, so what the engine is asked afterwards is countable."""

    def __init__(self, tmp_path, *, lands_in=""):
        super().__init__(tmp_path)
        self.lands_in, self.reader, self.reply_lost_at = lands_in, None, None

    def __call__(self, request):
        if not (request.url.path == "/v2/runs" and request.method == "POST" and self.reply_lost_at is None):
            return super().__call__(request)
        self.paths.append((request.method, request.url.path))
        self.store = self.lands_in or self.store
        key, sent = request.headers.get("Idempotency-Key"), json.loads(request.read())
        self.creates.append((key, self.store, sent))
        self.accept(key, sent, run=False, state="failed", spend=None, failure=WINDOW,
                    problem={"code": WINDOW["code"], "message": WINDOW["safeMessage"], "status": 429})
        if self.reader is not None:
            self.reader()  # the job exists now; the start has no answer yet
        self.reply_lost_at = len(self.paths)
        raise httpx.ReadTimeout("the reply was lost after the POST was accepted")


@pytest.mark.parametrize("custody", ["bound_failed", "unbound", "bound_on_another_store"])
def test_a_start_whose_reply_is_lost_answers_from_custody_only_when_it_proves_the_same_binding(tmp_path, monkeypatch,
                                                                                               custody):
    """The start's POST is accepted but its reply is lost: no answer, so nothing is read from the engine because of
    it. Where the sweep had already bound this same invocation on the store the attempt recorded, the start answers
    with that recorded id and the end its binding's read saw, never as a refusal it received, and the nanny's first
    receipt names that end before collection. With no such binding (none, or one on another store) the start stays
    pending with its token and retry hint and its outcome unknown, exactly as before; a binding on another store keeps
    its own known end, by its own id, in both, never as this start's."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.delegate_start_claims import PENDING_START_RETRY
    from ouroboros.tools import delegate

    engine = _LostReplyAfterAcceptance(tmp_path, lands_in="store-b" if custody == "bound_on_another_store" else "")
    registry = _delegating(tmp_path, monkeypatch, engine)

    def sweep_binds():
        outcome, = _sweep(tmp_path, engine, live={registry._ctx.task_id})  # its owner is live: bound, never settled
        assert (outcome["action"], outcome["run_id"], outcome["state"]) == ("accepted_start_bound", "job-1", "failed")

    engine.reader = None if custody == "unbound" else sweep_binds
    with monkeypatch.context() as first:  # the host's first start of the nanny, as its bootstrap sends it
        first.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, _spec: delegate._delegate_start(
            ctx, prompt, max_seconds=120))
        wake = subagent_bootstrap._pre_start_leaf(registry._ctx, {"configured_subagent": {}},
                                                  {"canonical_work_order": "Summarize the layout."})
    (requested,), receipt = _requested(tmp_path), json.loads(wake)
    token, payload = requested["invocation_id"], receipt["startup"]
    assert requested["handshake_store_id"] == "store-a", requested
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance = messages[0]["content"]
    assert "LIVE" not in guidance and "its run" not in guidance, guidance
    assert len(engine.creates) == 1 and engine.paths[engine.reply_lost_at:] == [], "nothing is asked after the lost reply"
    assert len(engine.lookups) == (0 if custody == "unbound" else 1), "only the sweep ever read the engine"
    assert ("bound_elsewhere" in payload) is (custody == "bound_on_another_store"), "named apart, never as its own"
    if custody == "bound_failed":
        assert (receipt["status"], payload["status"], payload["run_id"], payload["accepted_start_state"]) == (
            "configured_session_started", "started", "job-1", "failed"), receipt
        assert payload["lookup"] == {"invocation_id": token, "lookup": "not_read", "start_reply": "lost",
                                     "store_id": "store-a", "reason": "invocation_started",
                                     "action": "accepted_start_adopted", "run_id": "job-1",
                                     "accepted_start_state": "failed"}, payload["lookup"]
        said = payload["note"].split("\n", 1)[0]  # the note, before its receipt
        ended = "When the engine was read to bind it, the command it accepted had already ended (failed)."
        wait = 'Use delegate_wait(run_id="job-1") to collect its outcome; if collection is still pending, the call may wait.'
        assert said.startswith("This start's reply was lost, but custody had already bound what the engine accepted "
                               f"for it on the same store; nothing was sent again. {ended} {wait}"), said
        assert "answered this start with an error" not in said, "a lost reply is no refusal the start received"
        assert f"The engine had accepted this start. {ended} {wait}" in guidance, guidance
        assert c.invocation_record(tmp_path, token)["state"] == "started" and len(_rows(tmp_path, c.STARTED, token)) == 1
        assert not _rows(tmp_path, c.SETTLED), "an observation settles nothing"
        return
    # No binding custody proves for this attempt's store: the outcome stays unknown, worded and kept as before.
    assert (receipt["status"], payload["status"], payload["reason"], payload["pending_invocation_id"],
            payload["retry_hint"]) == ("configured_session_startup_fault", "refused", "daemon_unreachable", token,
                                       PENDING_START_RETRY), receipt
    assert not {"run_id", "definitely_unrun", "lookup", "start_reply"} & set(payload), payload
    assert "Do not call delegate_start over it" in guidance, guidance
    for said in (payload["detail"], guidance):
        assert ('run_id "job-1" had already ended (failed)' in said) is (custody == "bound_on_another_store"), said
        assert "the command it accepted had already ended" not in said, said
    assert c.invocation_record(tmp_path, token)["state"] == (
        "pending" if custody == "unbound" else "started"), "the sweep's own binding on store-b stays its own"
    assert not [row for row in _rows(tmp_path, c.START_FAILED, token) if row.get("definite")], "never definite"


@pytest.mark.parametrize("answer", ["engine_error", "reply_lost"])
def test_a_sweeps_binding_on_another_store_answers_neither_an_errored_nor_a_lost_start(tmp_path, monkeypatch, answer):
    """The engine's store changes between the start's handshake (store-a) and its POST, which lands in store-b; the
    sweep binds the accepted command there while the POST still waits. Then the start hears its command's own 429, or
    nothing at all. Neither answer names a store, so neither proves that store-b's binding is this attempt's: both
    starts stay pending with their token and retry hint, their outcome unknown, nothing read or sent again because of
    the answer, and the sweep's binding stays its own (``delegate_accepted.attempt_binding``). The answer names that
    binding as what it is: a separate record custody holds of this invocation in store-b, with
    the end its read saw and the id that addresses it, never this POST's outcome, spend or run. After a restart nothing
    more is known, and the restarted nanny's receipt and a retry_of say the same of both, from what is saved alone."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap
    from ouroboros.delegate_accepted import apart_note
    from ouroboros.delegate_start_claims import PENDING_START_RETRY

    engine = (_BoundBeforeItsAnswer(tmp_path, ended=True, lands_in="store-b") if answer == "engine_error"
              else _LostReplyAfterAcceptance(tmp_path, lands_in="store-b"))
    registry = _delegating(tmp_path, monkeypatch, engine)

    def sweep_binds():
        outcome, = _sweep(tmp_path, engine, live={registry._ctx.task_id})  # its owner is live: bound, never settled
        assert (outcome["action"], outcome["run_id"], outcome["state"]) == ("accepted_start_bound", "job-1", "failed")

    engine.reader = sweep_binds
    payload = _start(registry)
    (requested,) = _requested(tmp_path)
    token, record = requested["invocation_id"], c.invocation_record(tmp_path, requested["invocation_id"])
    assert requested["handshake_store_id"] == "store-a", requested
    assert (record["state"], current.run(tmp_path, record["run_id"]).daemon_store_id) == ("started", "store-b")
    assert (payload["status"], payload["reason"], payload["pending_invocation_id"], payload["retry_hint"]) == (
        "refused", "subscription_window_exhausted" if answer == "engine_error" else "daemon_unreachable", token,
        PENDING_START_RETRY), payload
    assert not {"run_id", "definitely_unrun", "start_reply", "recovered_without_start"} & set(payload), payload
    assert payload["bound_elsewhere"] == {"run_id": "job-1", "store_id": "store-b", "accepted_start_state": "failed"}
    note = apart_note(payload)
    assert note == (
        'What this start\'s POST did is not known here; custody holds this invocation under run_id "job-1" in store '
        '"store-b" (bound_elsewhere), and nothing here shows that it is that POST\'s work. When the engine was read to '
        'bind it, run_id "job-1" had already ended (failed). delegate_wait(run_id="job-1") addresses the saved '
        'binding.')
    assert payload["detail"].endswith(f" {note}"), payload["detail"]
    c._CUSTODY.clear()  # the process that heard either answer is gone
    bound = vars(current.run(tmp_path, "job-1"))
    wake = subagent_bootstrap._pre_start_leaf(registry._ctx, {"configured_subagent": {}}, {
        key: bound[key] for key in ("selected_subagent_id", "config_fingerprint", "work_order_fingerprint")})
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    assert json.loads(wake)["startup"]["run_id"] == "job-1", wake
    assert f"\n{note} This saved episode is continuing" in messages[0]["content"], messages[0]["content"]
    again = _start(registry, retry_of=token)
    assert (again["reason"], again["run_id"]) == ("invocation_already_started", "job-1"), again
    assert again["detail"].endswith(f" {note}"), again
    assert len(engine.creates) == 1 and len(engine.lookups) == 1, "one POST; only the sweep read the engine"
    assert len(_rows(tmp_path, c.STARTED, token)) == 1, "the sweep's own binding on store-b stays its own"
    assert not [row for row in _rows(tmp_path, c.START_FAILED, token) if row.get("definite")], "never definite"


class _ReadOutrunBySweep(Engine):
    """The start's POST is admitted in store-a as job-1 and answered with a proxy's error page; the start then reads
    what it admitted (``accepted_after_refusal``). Inside that read, before its answer leaves, ``reader`` (the periodic
    sweep) binds this invocation first. ``ended``: job-1 failed before any run, its job recording that failure."""

    def __init__(self, tmp_path, *, ended):
        super().__init__(tmp_path)
        self.ended, self.reader = ended, None

    def __call__(self, request):
        if not (request.url.path == "/v2/runs" and request.method == "POST"):
            return super().__call__(request)
        key, sent = request.headers.get("Idempotency-Key"), json.loads(request.read())
        self.creates.append((key, self.store, sent))
        self.accept(key, sent, run=False, state="failed" if self.ended else "queued", spend=None, **({
            "failure": dict(WINDOW), "problem": {"code": WINDOW["code"], "message": WINDOW["safeMessage"],
                                                 "status": 429}} if self.ended else {}))
        return httpx.Response(502, text="<html>bad gateway</html>")

    def _lookup(self, request, key, path):
        reader, self.reader = self.reader, None
        if reader is not None:
            reader()  # the start's own read is in flight; its answer has not left
        return super()._lookup(request, key, path)


@pytest.mark.parametrize("read", ["readable", "unreadable"])
@pytest.mark.parametrize("first", ["another_command", "its_other_name"])
def test_a_read_a_competing_binding_outran_lends_none_of_its_facts_to_that_id(tmp_path, monkeypatch, first, read):
    """The start's errored POST admitted job-1 in store-a; its own read finds it,
    but inside that read a sweep binds this invocation first. ``another_command``: meanwhile the store was replaced and
    the sweep bound what the same key holds in store-b (run-2, running); the read then answers that job-1 failed before
    any run, with the failure its job recorded. ``bind_started`` keeps the sweep's run-2, the id every existing
    operation takes, and the start never puts job-1's store, state or recorded failure under it: both are named apart
    in the tool result and the nanny's first receipt. ``its_other_name``, the ordinary neighbour: the sweep bound job-1
    itself by its job id while queued, a run was bound to it, and the read finds it by that run: the same command under
    its other name keeps the read's facts and words, as before. ``unreadable`` (fault control): a custody read after
    the binding decision would fail, and both cases answer exactly the same, decided from the binding as that decision
    read it and the read's own answer. One POST, two reads (the start's, the sweep's)."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.delegate_accepted import APART
    from ouroboros.tools import delegate

    engine = _ReadOutrunBySweep(tmp_path, ended=first == "another_command")
    registry = _delegating(tmp_path, monkeypatch, engine)
    bound = "run-2" if first == "another_command" else "job-1"
    armed = []
    module, failing = _unreadable_once_armed(armed)

    def sweep_binds_first():
        if first == "another_command":  # the store was replaced: the same key holds another, running command there
            command, engine.store = engine.commands["job-1"], "store-b"
            engine.accept(command["key"], command["body"])
        outcome, = _sweep(tmp_path, engine, live={registry._ctx.task_id})  # its owner is live: bound, never settled
        assert (outcome["action"], outcome["run_id"]) == ("accepted_start_bound", bound), outcome
        engine.store = "store-a"  # the start's own read answers from the store its POST landed in
        if first == "its_other_name":
            engine.bind_run("job-1")  # the queued command gets its run before that read answers
        if read == "unreadable":
            armed.append(True)

    engine.reader = sweep_binds_first
    with monkeypatch.context() as start:  # the host's first start of the nanny, as its bootstrap sends it
        start.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, _spec: delegate._delegate_start(
            ctx, prompt, max_seconds=120))
        start.setattr(module, "snapshot", failing)
        wake = subagent_bootstrap._pre_start_leaf(registry._ctx, {"configured_subagent": {}},
                                                  {"canonical_work_order": "Summarize the layout."})
    receipt = json.loads(wake)
    payload, token = receipt["startup"], _requested(tmp_path)[0]["invocation_id"]
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance, said = messages[0]["content"], payload["note"].split("\n", 1)[0]
    assert (receipt["status"], payload["status"], payload["run_id"]) == ("configured_session_started", "started",
                                                                         bound), receipt
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {bound}, "one custody, the sweep's"
    assert len(engine.creates) == 1 and len(engine.lookups) == 2 and engine.cancels == [], "nothing else is asked"
    assert "LIVE" not in guidance and "its run" not in guidance, guidance
    if first == "its_other_name":  # the same command: the read's state rides its own binding, as before
        assert (payload["lookup"]["action"], payload["lookup"]["state"], payload["lookup"]["store_id"]) == (
            "accepted_start_adopted", "running", "store-a"), payload["lookup"]
        assert not set(APART) & (set(payload) | set(payload["lookup"])), payload
        assert said == ("The engine answered this start with an error, yet it had accepted it; it is now in custody "
                        'and nothing was sent again. Use delegate_wait(run_id="job-1") to collect its outcome; if '
                        "collection is still pending, the call may wait. What it reports is evidence to check."), said
        assert ("The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise "
                "it by, and delegate_wait reads its state.") in guidance, guidance
        return
    assert current.run(tmp_path, "run-2").daemon_store_id == "store-b", "custody keeps the binding it held"
    assert (payload["start_admitted"], payload["bound_elsewhere"]) == (
        {"run_id": "job-1", "store_id": "store-a", "state": "failed"}, {"run_id": "run-2", "store_id": "store-b"})
    assert not {"state", "problem", "store_id", *APART} & set(payload["lookup"]), "the read's facts never ride run-2's id"
    assert not {"terminal_state", "accepted_start_state"} & set(payload), payload
    assert WINDOW["code"] not in json.dumps(payload) + guidance, "job-1's recorded failure is told under no id"
    apart = ('The engine names "job-1" in store "store-a" (failed) as the command it accepted for this start; custody '
             'holds this invocation under run_id "run-2" in store "store-b" (bound_elsewhere), another store, so another '
             'command. delegate_wait(run_id="run-2") addresses the saved binding; this receipt gives the command in '
             'store "store-a" no separate address to wait on.')
    assert said == f"The engine answered this start with an error; nothing was sent again. {apart}", said
    assert guidance.endswith(f"\n{apart} Never rebuild its work; an explicit selector and new prompt create an "
                             "independent run. Every captured result still needs your disposition."), guidance


@pytest.mark.parametrize("held, store, answer, keyed, case", [
    ("job-1", "store-a", {"jobId": "job-1", "storeId": "store-a"}, True, "same"),  # its own name and store
    ("run-1", "store-a", {"jobId": "job-1", "runId": None, "storeId": "store-a"}, True, "same"),  # its other name: alias
    ("job-1", "", {"jobId": "job-1", "storeId": "store-b"}, True, "same"),  # its name; no store recorded to compare
    ("job-1", "store-a", {"jobId": "job-1", "storeId": "store-b"}, True, "distinct"),  # one id in two known stores
    ("job-2", "store-a", {"jobId": "job-1", "state": "queued", "storeId": "store-b"}, True, "distinct"),
    ("run-1", "", {"jobId": "job-1", "storeId": "store-b"}, True, "open"),  # another name, no store to compare
    ("job-1", None, {"jobId": "job-1", "storeId": "store-b"}, True, "unread"),  # its row was not read: never shown the same
    ("job-2", "store-b", {"jobId": "job-1", "storeId": "store-b"}, False, "open"),  # another member of a listed group
    ("job-1", "store-b", {"jobId": "run-1", "alias": "job-1", "storeId": "store-b"}, False, "same"),  # a member's two names
    ("job-1", "store-b", {"state": "queued", "storeId": "store-b"}, False, "same"),  # it names none: nothing to compare
])
def test_a_binding_is_the_answers_command_only_as_its_decision_read_shows(held, store, answer, keyed, case):
    """Pure: whether the binding custody holds is the command an engine answer names comes from the binding as its
    decision read it and that answer alone, with no read of its own. Two named stores that differ decide, so one opaque
    id in two known stores is two addresses, and the words never deny custody the id it holds. One store makes one
    command only where the engine finds a start by its key: among a listed group's members (``keyed`` false) a name
    must show it. A binding with no store to compare is left open, and one whose row was not read promises no local
    address, nor does its start's lead."""
    from ouroboros.delegate_accepted import apart_note, custody_lead, held_apart

    bound = {"run_id": held, **({"row": "unread"} if store is None else {"store_id": store})}
    apart = held_apart(bound, answer, keyed=keyed)
    if case == "same":
        assert apart == {} and apart_note(apart) == "", apart
        assert held_apart({}, answer, keyed=keyed) == {}, "no binding, nothing to tell apart"
        return
    said = apart_note(apart)
    assert (apart["start_admitted"]["run_id"], apart["bound_elsewhere"]) == ("job-1", bound), apart
    assert said.startswith(f'The engine names "job-1" in store "store-b"{" (queued)" if answer.get("state") else ""} '
                           "as the command it accepted for this start; "), said
    if case == "distinct":
        assert (f'custody holds this invocation under run_id "{held}" in store "store-a" (bound_elsewhere), another '
                f'store, so another command. delegate_wait(run_id="{held}") addresses the saved binding; this receipt '
                'gives the command in store "store-b" no separate address to wait on.') in said, said
        assert 'holds "job-1"' not in said, "custody holds that id: only the command in store-b has no address here"
    elif case == "open":
        where = f'in store "{store}"' if store else "with no store recorded"
        assert said.endswith(f'custody holds this invocation under run_id "{held}" {where} (bound_elsewhere), and '
                             "nothing here shows whether that is the command named. "
                             f'delegate_wait(run_id="{held}") addresses the saved binding.'), said
    else:
        assert said.endswith("but no row of that binding was read here, so nothing shows whether it is the command "
                             "named. No local address is confirmed for delegate_wait or delegate_cancel."), said
        lead = custody_lead(False, bound, held)
        assert lead.startswith("CUSTODY IS NOT DURABLE: ") and "delegate_cancel it" not in lead, lead
        assert "nothing is sent again" in lead and custody_lead(True, bound, held) == ""
        assert "finish it or delegate_cancel it in this session" in custody_lead(False, {}, held), "its own handle"


@pytest.mark.parametrize("miss", ["not_found", "unsupported", "refused"])
def test_a_refused_start_whose_read_binds_nothing_keeps_its_token_and_never_creates(tmp_path, monkeypatch, miss):
    """The engine refused the POST without admitting it (here truly: nothing is held), but no answer says so:
    the read finds no binding in its store, the engine declares no read, or the read is refused. None is proof
    of non-admission and none licenses a POST: the start keeps its token, pending and unknown, and an explicit
    retry reads again and still sends nothing (its admitting store stays unproven, or the read refuses it). A
    found binding in another store is covered where an admitting store is known (the review seat's suite)."""
    engine = Engine(tmp_path, lookup=miss != "unsupported")
    registry = _delegating(tmp_path, monkeypatch, engine)
    engine.create_refusal = (400, {"code": "execution_workspace_invalid", "message": "workspace refused",
                                   "retryable": False})
    engine.answer = (409, {"code": "idempotency_conflict", "message": "the key holds another request",
                           "retryable": False}) if miss == "refused" else None
    refused = _start(registry)
    token = _requested(tmp_path)[0]["invocation_id"]
    assert (refused["status"], refused["reason"], refused["pending_invocation_id"]) == (
        "refused", "execution_workspace_invalid", token), refused
    assert "definitely_unrun" not in refused
    assert len(engine.lookups) == (0 if miss == "unsupported" else 1)
    assert c.invocation_record(tmp_path, token)["state"] == "pending" and _rows(tmp_path, c.STARTED, token) == []
    assert [row["definite"] for row in _rows(tmp_path, c.START_FAILED, token)] == [False]
    retried = _start(registry, retry_of=token)
    assert (retried["status"], retried["reason"]) == ("refused", "accepted_start_refused" if miss == "refused"
                                                      else "invocation_store_unproven"), retried
    assert len(engine.creates) == 1, "a miss never licenses a POST"
    assert c.invocation_record(tmp_path, token)["state"] == "pending"
    assert not any(method == "DELETE" for method, _path in engine.paths)


class _Unread(httpx.SyncByteStream):
    """A body that fails while it is read: its answer has already come."""

    def __init__(self, failure):
        self.failure = failure

    def __iter__(self):
        raise self.failure("inside the answer")
        yield b""  # pragma: no cover -- makes this an iterator


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.WriteTimeout])
@pytest.mark.parametrize("case, marked", [
    ("its own failure", True), ("a credit approval", True), ("a thread's turn", True), ("no invocation", False),
    ("a staging gateway", False), ("an answer", False), ("a refusal", False), ("another leg's failure", False)])
def test_only_the_direct_cause_of_a_first_creates_own_failure_marks_it_unsent(tmp_path, case, marked, failure):
    """The gateway knows only its own request: whatever may have left whole, or keeps another rule, stays unmarked."""
    def answer(request):
        if (request.method, request.url.path) not in {("POST", "/v2/runs"), ("POST", "/v2/threads/th-1/turns")}:
            return engine(request)
        if case == "an answer":
            return httpx.Response(200, stream=_Unread(failure))
        if case == "a refusal":
            return httpx.Response(503, json={"code": "daemon_unreachable", "message": f"{failure.__name__} upstream"})
        if case == "another leg's failure":
            raise httpx.ReadTimeout("the second leg") from failure("the first leg")
        raise failure("its own failure")

    engine = Engine(tmp_path)
    gateway = engine.gateway()
    gateway._client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(answer))
    gateway.stages_workspace = case == "a staging gateway"
    create = functools.partial(gateway.start_thread_turn, "th-1") if case == "a thread's turn" else gateway.start_run
    with pytest.raises(cx.ClaudexorUnavailable) as failed:
        create({"prompt": "p", **({"creditApproval": {}} if case == "a credit approval" else {})},
               idempotency_key="" if case == "no invocation" else "inv-1")
    gateway.close()
    assert (getattr(failed.value, "unsent", False), getattr(failed.value, "unsent_proof", None)) == (
        marked, {"transport": failure.__name__} if marked else None)


def _create_at(monkeypatch, create, listen, causes, **timeout):
    """What the gateway's own create met at a real socket: its error, by one of ``causes``, the length its head declared,
    and what ``listen(connection, stream, declared, done)`` read on that one connection after the head; ``done`` is set
    once our client has given up and closed. Both ends' buffers are set, so far below the body that a listener
    which does not read holds it up on any system. Only the wait named in ``timeout`` is short: no other can end a case
    on a busy machine."""
    buffer, dial, done, dialled = 64 << 10, socket.create_connection, threading.Event(), []

    def dial_small(*args, **kwargs):
        dialled.append(dial(*args, **kwargs))
        dialled[-1].setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer)
        return dialled[-1]

    def take():
        connection, _address = door.accept()
        connection.settimeout(30)
        with connection, connection.makefile("rb") as stream:
            request, headers = stream.readline(), http.client.parse_headers(stream)
            declared = int(headers["Content-Length"])
            return request, declared, listen(connection, stream, declared, done)

    monkeypatch.setattr(socket, "create_connection", dial_small)
    with socket.create_server(("127.0.0.1", 0)) as door, ThreadPoolExecutor(1) as pool:
        door.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer)  # its connections inherit it
        door.settimeout(30)
        taken = pool.submit(take)
        gateway = _REAL_GATEWAY(cx.DaemonEndpoint("127.0.0.1", door.getsockname()[1], "fixture-token"))
        gateway._client.timeout = httpx.Timeout(30, **timeout)
        start = gateway.start_run if create == "a run" else functools.partial(gateway.start_thread_turn, "th-1")
        try:
            with pytest.raises(cx.ClaudexorUnavailable) as failed:
                start({"prompt": "p" * (2 << 20)}, idempotency_key="inv-1")  # the engine itself takes 10 MiB
        finally:
            gateway.close()
            done.set()
        assert type(failed.value.__cause__).__name__ in causes, repr(failed.value.__cause__)
        request, declared, came = taken.result(60)
        door.setblocking(False)
        with pytest.raises(BlockingIOError):
            door.accept()
    assert len(dialled) == 1, "one connection"
    assert request == b"POST /v2/%s HTTP/1.1\r\n" % (b"runs" if create == "a run" else b"threads/th-1/turns")
    return failed.value, declared, came


_POSIX = pytest.mark.skipif(os.name == "nt", reason="one send takes the whole body there: the same hang is a ReadTimeout")
_CREATES = pytest.mark.parametrize("create", ["a run", "a thread's turn"])


@_POSIX
@_CREATES
@pytest.mark.parametrize("listener, cause, timeout", [
    ("stops after the head", "WriteTimeout", {"write": 0.3}), ("reads it all and is silent", "ReadTimeout", {"read": 0.3}),
    ("refuses at the head and reads on", "NoneType", {})])  # its answer is no transport error
def test_a_create_our_client_stopped_writing_never_arrives_whole_and_it_alone_is_marked(
        monkeypatch, listener, cause, timeout, create):
    """The premise about our own client: it reports ``WriteTimeout`` only while a part of the body is still here. A
    listener that reads the connection to its end afterwards never gets the rest, nor a second request."""
    cut = listener == "stops after the head"

    def listen(connection, stream, declared, done):
        if listener == "refuses at the head and reads on":
            connection.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\n\r\n{}")
        came = b"" if cut else stream.read(declared)
        assert done.wait(30)
        return came + stream.read()

    error, declared, came = _create_at(monkeypatch, create, listen, [cause], **timeout)
    assert b"HTTP/1.1" not in came, "one request"
    assert (len(came) < declared) if cut else (len(came) == declared), (len(came), declared)
    assert (getattr(error, "unsent", False), getattr(error, "unsent_proof", None)) == (
        cut, {"transport": "WriteTimeout"} if cut else None)


@_POSIX
@_CREATES
def test_a_connection_reset_inside_the_body_reaches_us_as_a_read_error_without_a_mark(monkeypatch, create):
    """Which error we get, and no more: how much had come was this listener's own choice."""
    def listen(connection, stream, declared, _done):
        stream.read(declared // 2)
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # its close is a reset

    error, _declared, _came = _create_at(monkeypatch, create, listen, ["ReadError", "RemoteProtocolError"])
    assert (getattr(error, "unsent", False), getattr(error, "unsent_proof", None)) == (False, None)


@pytest.mark.parametrize("failure, unsent", [
    (httpx.ConnectTimeout, True), (httpx.ConnectError, True), (httpx.PoolTimeout, True), (httpx.ProxyError, True),
    (httpx.WriteTimeout, True), (httpx.WriteError, False), (httpx.ReadTimeout, False), (httpx.ReadError, False),
    (httpx.RemoteProtocolError, False)])
def test_a_start_is_closed_unsent_only_by_our_clients_own_failure_to_send_it(tmp_path, monkeypatch, failure, unsent):
    """Our client could not connect or gave up still writing: the start says it never ran, keeps the typed cause and
    leaves the next one free. Any other failure, a broken write too, leaves the start pending under its token."""
    engine = Engine(tmp_path)
    registry = _delegating(tmp_path, monkeypatch, engine)
    engine.unreached = failure("the transport failed")
    refused = _start(registry)
    requested, = _requested(tmp_path)
    token, proof = requested["invocation_id"], {"transport": failure.__name__}
    assert (refused["status"], refused["reason"]) == ("refused", "daemon_unreachable"), refused
    assert (refused.get("definitely_unrun", False), refused.get("pending_invocation_id")) == (
        unsent, None if unsent else token), refused
    outcomes = [*_rows(tmp_path, c.START_UNSENT, token), *_rows(tmp_path, c.START_FAILED, token)]
    assert outcomes
    for row in outcomes:
        assert (row["definite"], row.get("unsent_proof")) == (unsent, proof if unsent else None), row

    def fate(rows=None):
        return (c.invocation_record(tmp_path, token, rows=rows) or {}).get("state")

    log = c.custody_rows(tmp_path)
    assert fate() == fate(log) == ("failed_definite" if unsent else "pending"), "its index and its log agree"
    for end in range(len(log) + 1):  # wherever the log stops, a release that knows no START_UNSENT reads the same fate
        assert fate([row for row in log[:end] if row["type"] != c.START_UNSENT]) == fate(log[:end]), log[:end]
    assert [row["invocation_id"] for row in c.pending_invocations(tmp_path)] == ([] if unsent else [token])
    assert engine.creates == [] == engine.lookups, "nothing is asked of an engine that has no whole command"
    if unsent:
        assert _start(registry)["status"] == "started"
        (key, _store, _sent), = engine.creates
        assert key != token, "the next start is its own, never the closed one sent again"


def test_a_retrys_own_connect_failure_says_nothing_about_the_send_before_it(tmp_path, monkeypatch):
    """The first reply was lost after the engine accepted the start. A retry that never connects sent nothing, but
    the first POST did leave: the start stays pending, and a retry that connects finds the accepted run."""
    engine = Engine(tmp_path, store="", lookup=False)  # it names no store: its exact retry is a POST
    registry = _delegating(tmp_path, monkeypatch, engine)
    engine.lose = 1
    token = _start(registry)["pending_invocation_id"]
    engine.unreached = httpx.ConnectTimeout("no connection")
    again = _start(registry, retry_of=token)
    assert (again["reason"], again["pending_invocation_id"]) == ("daemon_unreachable", token), again
    assert "definitely_unrun" not in again and engine.unreached is None and len(engine.creates) == 1
    assert c.invocation_record(tmp_path, token)["state"] == "pending"
    assert not _rows(tmp_path, c.START_UNSENT, token)
    assert not any(row["definite"] or "unsent_proof" in row for row in _rows(tmp_path, c.START_FAILED, token))
    assert _start(registry, retry_of=token)["run_id"] == "run-1" and len(engine.commands) == 1


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.WriteTimeout])
def test_an_unsent_start_whose_closing_row_does_not_land_keeps_its_token(tmp_path, monkeypatch, failure):
    """Without the durable closure nothing else may read this start as unsent: it stays pending and is not claimed
    unrun, and no failure row carries a proof that custody does not hold."""
    engine = Engine(tmp_path)
    registry = _delegating(tmp_path, monkeypatch, engine)
    engine.unreached, emit = failure("the transport failed"), c.emit
    monkeypatch.setattr(c, "emit", lambda root, kind, row, **k: not (  # no closing row of either kind lands
        kind in (c.START_UNSENT, c.START_FAILED) and row["definite"]) and emit(root, kind, row, **k))
    refused = _start(registry)
    token = _requested(tmp_path)[0]["invocation_id"]
    assert (refused["reason"], refused["pending_invocation_id"]) == ("daemon_unreachable", token), refused
    assert "definitely_unrun" not in refused and c.invocation_record(tmp_path, token)["state"] == "pending"
    failed, = _rows(tmp_path, c.START_FAILED, token)
    assert failed["definite"] is False and "unsent_proof" not in failed


ANSWERED = {
    "engine_400": lambda: cx.ClaudexorUnavailable("request_invalid", "the engine refused the start", status_code=400),
    "retired_profile_409": lambda: cx.ClaudexorUnavailable("retired_access_profile", "retired", status_code=409),
    "handshake_426": lambda: cx.ClaudexorUnavailable("handshake_required", "handshake first", status_code=426),
    "non_json_400": lambda: _synthesized(400),
}


UNSENT = {"never_connected": never_connected, "cut": lambda: never_connected(httpx.WriteTimeout)}


@pytest.mark.parametrize("answer", [*ANSWERED, "launch_fence", *UNSENT])
def test_a_writable_start_keeps_its_execution_snapshot_unless_it_is_proven_unsent(tmp_path, monkeypatch, answer):
    """A mutating start provisions its private execution snapshot before the POST. Any answer to the entered POST
    keeps the snapshot in custody's keep-set beside the pending token (the engine stub declares no read, so
    nothing is bound). Only a request proven unsent shows that no run can use it (the launch fence refused before
    the POST, or our client could not connect or gave up still writing): then, and only then, the snapshot is removed
    and the token retired."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.owner_pause import OwnerPauseRefused

    def fenced(*_args, **_kwargs):
        raise OwnerPauseRefused("owner_pause_fenced")

    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snap_root"))  # as the start helper sets
    before = _snapshot_count()
    if answer == "launch_fence":
        monkeypatch.setattr(delegate, "run_operation", fenced)
    failure = {**ANSWERED, **UNSENT}.get(answer)
    _request, payload, _ctx, calls = _stub_start(tmp_path, monkeypatch, acting=True, run_id="run-never",
                                                 start_error=failure() if failure else None)
    requested, = _requested(tmp_path)
    token, snapshot = requested["invocation_id"], requested["snapshot_id"]
    assert snapshot, requested
    fate = c.invocation_record(tmp_path, token)["state"]
    failed, = [row["definite"] for row in _rows(tmp_path, c.START_FAILED, token)]
    if answer not in ANSWERED:
        assert (len(calls), payload["definitely_unrun"], "pending_invocation_id" in payload) == (
            answer in UNSENT, True, False)
        assert (fate, failed, _snapshot_count()) == ("failed_definite", True, before)
        assert snapshot not in c.open_snapshot_ids(tmp_path)
    else:
        assert (len(calls), payload["pending_invocation_id"], "definitely_unrun" in payload) == (1, token, False)
        assert (fate, failed, _snapshot_count()) == ("pending", False, before + 1)
        assert snapshot in c.open_snapshot_ids(tmp_path), "the pending invocation keeps its snapshot open"


# -- the admitted sweep's replay ------------------------------------------------------------------------------

def _orphan(tmp_path, *, proven=True):
    """A pending start of an ended task, with an admitting-store receipt unless testing a legacy gap."""
    request = {"prompt": "summarize", "mode": "ask", "access": "readonly", "primaryHarness": "some-route",
               "harnesses": ["some-route"], "scope": {"kind": "project", "root": str(tmp_path)}}
    assert c.record_start_requested(tmp_path, run_id="", task_id="t-gone", invocation_id="inv-orphan",
                                    idempotency_key="k-orphan", request=request, route="some-route",
                                    project_id="prj-owned", project_owned=True, store_identity_unproven=False,
                                    daemon_store_id="store-a" if proven else "")
    return request


@pytest.mark.parametrize("read", ["admitted", "replay_only"])
def test_a_sweep_replay_answered_with_its_jobs_refusal_is_read_and_bound_or_kept(tmp_path, monkeypatch, read):
    """The sweep replays an orphan's recorded start; the engine admits it, the command ends before any run and
    answers the replay with its own 400. With a read admitted the pass reads the job at once and settles it
    through the ordinary reconciliation; with only the replay admitted it retires nothing (the owned
    registration, the pending invocation) and a later pass's read binds the same job without another POST.
    (Once settled, the run's owned registration takes its ordinary settled-run retirement lane.)"""
    failure = {"code": "execution_workspace_invalid", "safeMessage": "the workspace went before the run"}
    engine = _AcceptThenRefuse(tmp_path, refuse=(400, failure))
    _orphan(tmp_path)
    outcome, = _sweep(tmp_path, engine, observe=(lambda: True) if read == "admitted" else None)
    (job, _command), = engine.commands.items()
    if read == "replay_only":
        assert (outcome["action"], outcome["reason"], outcome["lookup"]) == (
            "invocation_retained", "start_refusal_unproven", "not_read"), outcome
        assert c.invocation_record(tmp_path, "inv-orphan")["state"] == "pending"
        kept, = _rows(tmp_path, c.START_FAILED, "inv-orphan")
        assert (kept["definite"], kept["project_retired"], kept["reason"]) == (
            False, False, "recovery_refused_execution_workspace_invalid")
        assert not any(method == "DELETE" for method, _path in engine.paths), "the owned registration is kept"
        outcome, = _sweep(tmp_path, engine)  # the next admitted pass reads first: found, bound, never re-sent
    assert (outcome["run_id"], outcome["action"], outcome["settled"]) == (job, "settle_attempted", True), outcome
    bound, = [row for row in _rows(tmp_path, c.RECONCILED) if row.get("action") == "accepted_start_bound"]
    assert (bound["run_id"], bound["state"]) == (job, "failed")
    if read == "admitted":
        assert bound["start_refusal"] == {"code": "execution_workspace_invalid", "status": 400}
    row, = _rows(tmp_path, c.SETTLED, run_id=job)
    assert (row["state"], row["failure_code"], row["cost_usd"]) == ("failed", "execution_workspace_invalid", None)
    assert c.invocation_record(tmp_path, "inv-orphan")["state"] == "started"
    assert not any(r.get("definite") for r in _rows(tmp_path, c.START_FAILED, "inv-orphan"))
    assert len(engine.creates) == 1


def test_a_sweep_replay_that_never_connects_decides_nothing(tmp_path):
    """The replay's own unmade connection is no word about the original send: the start stays pending with no failure
    recorded, and the next pass replays it."""
    engine = Engine(tmp_path)
    _orphan(tmp_path)
    engine.unreached = httpx.ConnectTimeout("no connection")
    outcome, = _sweep(tmp_path, engine)
    assert (outcome["action"], engine.unreached, engine.creates) == ("recovery_unreachable", None, []), outcome
    assert c.invocation_record(tmp_path, "inv-orphan")["state"] == "pending"
    assert not _rows(tmp_path, c.START_FAILED, "inv-orphan") and not _rows(tmp_path, c.START_UNSENT, "inv-orphan")
    _sweep(tmp_path, engine)
    assert [key for key, _store, _sent in engine.creates] == ["inv-orphan"]
    assert c.invocation_record(tmp_path, "inv-orphan")["state"] == "started"


@pytest.mark.parametrize("origin", ["fresh", "legacy"])
@pytest.mark.parametrize("lookup", ["not_found", "unsupported", "refused", "unavailable", "store_mismatch"])
def test_an_automatic_sweep_never_reposts_identityless_pending_after_refusal(
        tmp_path, monkeypatch, origin, lookup):
    """Unknown entered POST → ended owner → replay-only passes → read pass. Without the admitting
    store none of those later passes may create. A handshake or a negative read isn't that receipt."""
    engine = Engine(tmp_path, store="", lookup=lookup != "unsupported")
    if origin == "fresh":
        registry = _delegating(tmp_path, monkeypatch, engine)
        engine.create_refusal = (400, {"code": "execution_workspace_invalid", "message": "refused", "retryable": False})
        refused = _start(registry)
        token = refused["pending_invocation_id"]
        assert refused["reason"] == "execution_workspace_invalid"
    else:
        _orphan(tmp_path, proven=False)  # the old row has no admitting store and no proven receipt
        token = "inv-orphan"
    original_creates = len(engine.creates)
    engine.create_refusal = None  # replay would now create fresh work if the sweep attempted it
    for _ in range(2):
        outcome, = _sweep(tmp_path, engine, observe=None)
        assert outcome["reason"] == "invocation_store_unproven", outcome
        assert len(engine.creates) == original_creates
        c._CUSTODY.clear()  # another pass after the owner's process ended, only durable rows remain
    engine.store = "store-a"  # a newly identifying handshake still doesn't prove admission
    if lookup == "refused":
        engine.answer = (409, {"code": "idempotency_conflict", "message": "other body", "retryable": False})
    elif lookup == "unavailable":
        engine.answer = (503, {"code": "unavailable", "message": "read unavailable", "retryable": True})
    elif lookup == "store_mismatch":
        engine.answer = (200, {"status": "not_found", "storeId": "store-b"})
    outcome, = _sweep(tmp_path, engine)
    assert outcome["action"] == "invocation_retained"
    assert len(engine.creates) == original_creates
    assert c.invocation_record(tmp_path, token)["state"] == "pending"
    assert not any(method == "DELETE" for method, _path in engine.paths)
    # A later positive read of the exact key/body/store still joins accepted work without POST.
    engine.lookup, engine.answer = True, None
    if lookup == "unsupported":  # a later engine build publishes a new descriptor generation
        from dataclasses import replace
        from pathlib import Path
        from ouroboros.gateways.claudexor_metadata import descriptor_stamp
        descriptor = Path(engine.endpoint.descriptor_path)
        descriptor.write_text('{"generation": 2}')
        engine.endpoint = replace(engine.endpoint, descriptor_identity=descriptor_stamp(descriptor))
    request = c.invocation_record(tmp_path, token)["request"]
    job = engine.accept(token, request, run=False, state="failed", failure=WINDOW, spend=None)
    outcome, = _sweep(tmp_path, engine)
    assert (outcome["run_id"], outcome["settled"]) == (job, True)
    assert len(engine.creates) == original_creates
    assert len(_rows(tmp_path, c.LEDGER_RECORDED)) == 1
    settled, = _rows(tmp_path, c.SETTLED, run_id=job)
    assert settled["failure_code"] == "subscription_window_exhausted" and settled["cost_usd"] is None
