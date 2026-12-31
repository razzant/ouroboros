"""Old local starts close from the answer their own ended sender was shown (``delegate_unsent_start``).

An older build kept a create that never arrived whole as a pending start and told only its sender why. Here that build
is production code without the proof it lacked (``tag_unsent_create``): the real bootstrap or tool meets a connection
that is never made, or is cut under the request, the host shows its answer to the model, keeps that input and ends the
task. Then this build looks for what an older one may have sent again, has the engine refuse the start, and closes it.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import hashlib
import itertools
import json
import os
import pathlib
import subprocess
import threading
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import config, delegate_pending, maintenance, maintenance_jobs, process_custody
from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros import delegate_invocation as invocation
from ouroboros import delegate_unsent_start as unsent
from ouroboros.gateways import claudexor_metadata
from tests import _delegated_transport_shared as transport
from tests._budget_pause_exact_helpers import _install_queue
from tests._claim_engine_shared import BASE, NOW, ClaimEngine
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401
from tests._helper_owner_words_shared import _session_row, _settings
from tests._owner_continue_helpers import NONCE, _interrupted
from tests._store_shared import read_result, seed_result

ROOT, CHILD = "pred-1", "helper-1"
HEAD = "[CONFIGURED SESSION STARTUP / WAKE RECEIPT]\n"
ARGS = {"subagent_id": "saved-session", "prompt": "Summarize the layout."}
RECORD = "_tool_result_record"
# What an installed build told such a sender, kept here byte for byte: those answers are no longer written.
INSTALLED = "Claudexor control POST /v2/runs failed after 5.005s: ConnectTimeout"
CUT = INSTALLED.replace("5.005s: ConnectTimeout", "60.005s: WriteTimeout")  # the same words of the other failure


class _Engine(ClaimEngine):
    """An engine that takes a scope it registers nowhere, and lets a session write. The release the older build ran on keeps
    no start claims; ``restarted`` in a later one it does and, like the real one, answers a repeated issue with the same claim."""

    version = config.CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.support, self.refuse_issue, self.after_lookup = False, None, None

    def _lookup(self, *asked):
        answer = super()._lookup(*asked)
        if self.after_lookup is not None:
            self.after_lookup()
        return answer

    def restarted(self, *, support=True):
        """Its next process has a descriptor of its own, by which its catalog is read again."""
        descriptor = pathlib.Path(self.endpoint.descriptor_path)
        descriptor.write_text(json.dumps({"claims": support}), encoding="utf-8")
        self.endpoint = dataclasses.replace(self.endpoint, descriptor_identity=claudexor_metadata.descriptor_stamp(descriptor))
        self.support = support

    def __call__(self, request):
        path, held = request.url.path, self.pending.get(request.headers.get("Idempotency-Key"))
        if path == "/v2/handshake":
            return httpx.Response(200, json={"protocolMajor": transport.CLAUDEXOR_PROTOCOL_MAJOR, "compatible": True,
                                             "engine": {"version": self.version}, **self._named(request)})
        if path == "/v2/agent-capabilities":
            return httpx.Response(200, json={"harnesses": [{"id": "some-route", "enabled": True, "status": self.health,
                                                            "accessProfilesSupported": ["readonly", "workspace_write", "full"]}]})
        if path == "/v2/trust":
            root = request.url.params["repoRoot"]
            return httpx.Response(200, json={"entries": [{"repoRoot": root, "path": f"{root}/trust.yaml",
                                                          "allowFullAccess": True, "accessDefault": "workspace_write"}]})
        if path == BASE + "/runs" and (held or self.refuse_issue):
            self.claim_requests.append(path)
            if self.refuse_issue:
                status, retryable = self.refuse_issue()
                return httpx.Response(status, json={"code": "no_claim", "message": "no claim", "retryable": retryable})
            return httpx.Response(200, json={**held["echo"], "state": "settled" if held["sealed"] else "open", "issuedAt": NOW})
        return super().__call__(request)


def _asked(call, args, name="delegate_start"):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": call, "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}]}


def _turn(call, args, answer):
    """A model's ``delegate_start`` call and the host's result of it, as loops kept them before results had records."""
    return [_asked(call, args), {"role": "tool", "tool_call_id": call, "content": answer}]


def _called(sender, name, args, call="call-1"):
    """That call run by the loop itself, which keeps its own record beside the result."""
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls

    rows = [_asked(call, args, name)]
    handle_tool_calls(rows[0]["tool_calls"], sender.registry, sender.root / "logs", CHILD, StatefulToolExecutor(), rows,
                      {"tool_calls": []}, lambda *_args: None)
    return rows


def _own_copy(root, monkeypatch, ctx, copies):
    """The helper's own private copy of its worktree, made and recorded as admission does it; its writers work in place."""
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.subagent_worktrees import provision_worktree

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))  # where that copy's record is looked for
    copy = provision_worktree(repo_dir=ctx.workspace_root, task_id=CHILD, worktree_root=copies, data_dir=root,
                              source_is_system_repo=False).path
    constraint = {"mode": "acting_subagent", "surface": "self_worktree", "write_root": copy}
    ctx.workspace_root, ctx.task_constraint = copy, normalize_task_constraint(constraint)
    ctx.task_metadata["workspace_copy"] = {"execution_root": copy, "source_is_system_repo": False}
    return {"workspace_root": copy, "task_constraint": constraint}


def _helper(root, monkeypatch, failure=None, *, registered=False, engine_class=None, access="readonly", effort="low",
            attempt=1, **serving):
    """A running helper of an interrupted tree, frozen on a session row. Its session's folder is one made for this task
    alone, its scratch or, to write, its own copy, which the engine registers nowhere; ``registered``, a lasting one.
    Its first create meets ``failure``, by default a connection never made; ``boot`` is the host's own first start of its
    work order."""
    from ouroboros import delegate_registration_policy
    from ouroboros import subagent_bootstrap as bootstrap
    from ouroboros import subagent_runtime as runtime
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import delegate

    monkeypatch.setattr(transport, "Engine", engine_class or (_Registering if registered else _Engine))
    # What the process learns of this engine's registration answer must not reach the next test's engine.
    monkeypatch.setattr(delegate_registration_policy, "_CREATED_REPORTED", {})
    registry, engine = transport._delegating(root, monkeypatch, **serving)
    settings = _settings({**_session_row("saved-session", target="some-route=weak-model", effort=effort),
                          "access": access})
    monkeypatch.setattr(runtime, "runtime_subagent_settings", lambda **_: settings)
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", runtime.prepare_delegate_start_actor)
    ctx, family = registry._ctx, {"root_task_id": ROOT, "parent_task_id": ROOT}
    ctx.task_id, ctx.task_attempt, ctx.task_metadata, placed = CHILD, attempt, dict(family), {}
    if access != "readonly":  # it owns a worktree, and its session works in a private copy of that
        copies = str(root.parent / f"copies-{root.name}")
        monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", copies)
        own = transport._delegating_ctx(root, acting=True, task_id=CHILD)
        ctx.task_constraint, ctx.workspace_root, ctx.workspace_mode = (
            own.task_constraint, own.workspace_root, own.workspace_mode)
        placed = {} if registered else _own_copy(root, monkeypatch, ctx, copies)
    elif not registered:
        ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    _interrupted(root, ROOT)
    write_task_result(root, CHILD, "running", task_attempt=attempt, **family, **placed)
    snapshot, _ = runtime.select_subagent_snapshot(settings, subagent_id="saved-session")
    engine.unreached = failure or httpx.ConnectTimeout("no connection")
    task = {"id": CHILD, "configured_subagent": snapshot, "task_contract": {"objective": "Summarize the layout."}}
    return SimpleNamespace(root=root, engine=engine, registry=registry, ctx=ctx,
                           row={"configured_subagent": snapshot, **family}, boot=lambda: bootstrap.bootstrap_before_context(
                               ctx, task, SimpleNamespace(executor="harness", blocked=False, availability={})))


def _sender(root, monkeypatch, failure=None, *, called=None, **options):
    """The older build's helper whose first create failed, and what its model was shown: the host's own first start of
    the work order, or the ``(tool, arguments)`` its model ``called``."""
    from ouroboros import subagent_bootstrap as bootstrap

    sender = _helper(root, monkeypatch, failure, **options)
    shown = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "Summarize the layout."}]
    with monkeypatch.context() as older:
        older.setattr("ouroboros.gateways.claudexor.tag_unsent_create", lambda *_a: None)
        if called:
            shown += _called(sender, *called)
        else:
            bootstrap.append_startup_receipt(sender.ctx, shown, sender.boot())
    assert [row["definite"] for row in transport._rows(root, custody.START_FAILED)] == [False]  # all that build recorded
    return _held(sender, shown)


def _held(sender, shown):
    held = custody.pending_invocations(sender.root)
    assert len(held) == 1, (shown[-1]["content"], getattr(sender.ctx, "_configured_startup_refusal", None))
    [pending] = held
    assert pending["task_id"] == CHILD and pending["store_identity_unproven"] is True, pending
    sender.key, sender.shown = pending["invocation_id"], shown
    assert not _sent(sender)
    return sender


def _sent(sender):
    """What the engine ever received under this start's own key."""
    return [key for key, *_ in sender.engine.creates if key == sender.key] + [
        row for row in sender.engine.commands.values() if row["key"] == sender.key]


def _kept(sender, *views, attempt=1):
    """The author inputs the host keeps of these successive model views."""
    from ouroboros.context_input_selection import capture_historical_inputs, historical_inputs_exhibit

    ctx = SimpleNamespace(task_id=CHILD, task_attempt=attempt, drive_root=sender.root, task_metadata={},
                          _historical_author_inputs={"version": 1, "task_id": CHILD, "status": "unavailable", "anchors": []})
    for number, messages in enumerate(views):
        ctx._last_context_observation = {"revision": f"view-{number}", "messages": messages}
        capture_historical_inputs(ctx)
    return historical_inputs_exhibit(ctx)


def _ended(sender, *views, attempt=1, read=True, **fields):
    """The helper's own executor ends it; by default its model saw the start's answer and then called once more. From
    here on this build runs, on an engine that keeps start claims, and has ``read`` the journal back to the start."""
    from ouroboros.task_results import write_task_result

    later = [*sender.shown, *_turn("call-9", {"retry_of": sender.key}, _lookup_answer(sender))]
    kept = _kept(sender, *(views or (sender.shown, later)), attempt=attempt)
    write_task_result(sender.root, CHILD, "completed", **{
        "_terminal_observed": True, "result": "No session was started.", "task_attempt": attempt, **sender.row,
        "review_evidence": {"historical_author_inputs": kept}, **fields})
    sender.engine.restarted()
    if read:
        [first, *_again] = transport._rows(sender.root, custody.START_REQUESTED, sender.key)
        delegate_pending.ask_replays(sender.root, first["custody_ordinal"])
        _read_back(sender)
    return sender


def _read_back(sender):
    """The maintenance child's run of the journal read that a pass asked for."""
    assert maintenance.run_job(sender.root, delegate_pending.JOB)["state"] == "done"


def _asked_for_history(sender):
    from ouroboros import store

    with store.open_store(sender.root, write=False) as txn:
        return "replays" in (txn.meta("job:" + delegate_pending.JOB) or {})


def _busy(sender):
    """What an installation goes on recording meanwhile, by its own emitters: none of it tells of this start."""
    from ouroboros import delegate_supervision, delegate_terminal

    audited = {"task_id": "another", "trigger": "finalization", "audit_status": "ok", "outcomes": []}
    for unreconciled in ([], ["run-9"]):
        delegate_terminal._emit_audit_evidence(sender.root, {**audited, "unreconciled": unreconciled})
    assert delegate_supervision._emit(sender.ctx, "delegate_supervision_wait_entered", {"run_id": "run-9", "wait_id": "wait-1"})
    kinds = {json.loads(line)["type"] for line in custody.event_log_path(sender.root).read_text(encoding="utf-8").splitlines()}
    assert {"delegate_terminal_custody_reconciled", "delegated_runs_unreconciled", "delegate_supervision_wait_entered"} <= kinds


def _lookup_answer(sender):
    """What a retry of this start answers: it is looked up, never sent again."""
    answer = transport._start(sender.registry, retry_of=sender.key)
    assert answer["pending_invocation_id"] == sender.key and not _sent(sender), answer
    return json.dumps(answer)


def _receipt(sender, **startup):
    """The shown messages with facts of the receipt's own answer replaced (``None``: absent)."""
    shown = copy.deepcopy(sender.shown)
    receipt, end = json.JSONDecoder().raw_decode(shown[-1]["content"], len(HEAD))
    receipt["startup"] = {key: value for key, value in {**receipt["startup"], **startup}.items() if value is not None}
    shown[-1]["content"] = HEAD + json.dumps(receipt) + shown[-1]["content"][end:]
    return shown


def _closed_once(sender, basis, failure="ConnectTimeout"):
    """One sweep had the engine refuse the start and closed it with its proof, sent nothing, and the next one finds
    nothing to do. What an older build may have sent elsewhere stays unknown, and so does the cost."""
    creates, decided = list(sender.engine.creates), len(sender.engine.settle_requests)
    [closed] = [outcome for outcome in transport._sweep(sender.root, sender.engine) if "invocation_id" in outcome]
    assert (closed["invocation_id"], closed["action"], closed["reason"]) == (
        sender.key, "invocation_closed", "engine_claim_refused"), closed
    assert closed["claim_resolution"]["cost_kind"] == "unknown" and "definitely_unrun" not in closed, closed
    assert sender.engine.settle_requests[decided:] == [(sender.key, None)] and sender.engine.pending[sender.key]["sealed"]
    *earlier, row = transport._rows(sender.root, custody.START_FAILED, sender.key)
    [request] = transport._rows(sender.root, custody.START_REQUESTED, sender.key)
    assert not any(old["definite"] or "unsent_proof" in old for old in earlier)
    proof = row["unsent_proof"]
    assert row["definite"] is True and not row["run_id"] and row["start_sent"] is True
    assert (row["engine_claim_receipt"]["status"], row["engine_claim_receipt"]["store_id"]) == ("refused", sender.engine.store)
    assert row["occurred_at"] == request["ts"]  # its history is dated by the start, not by this pass
    assert (proof["transport"], proof["basis"], proof["request_event_id"]) == (failure, basis, request["event_id"])
    unpriced = current.task_snapshot(sender.root, CHILD, include_closed_cost=True)["closed_unpriced"]
    assert [owed[0] for owed in unpriced] == [sender.key]
    assert custody.invocation_record(sender.root, sender.key)["state"] == "failed_definite"
    assert custody.invocation_record(sender.root, sender.key, rows=custody.custody_rows(sender.root))["state"] == "failed_definite"
    rows = custody.custody_rows(sender.root)
    assert transport._sweep(sender.root, sender.engine) == [] and custody.custody_rows(sender.root) == rows
    assert sender.engine.creates == creates and not _sent(sender)
    return row


def _requested_again(sender):
    """A second real request row of that start, such as a replay writes before it sends anything."""
    [first] = transport._rows(sender.root, custody.START_REQUESTED, sender.key)
    again = {name: value for name, value in first.items() if name not in ("type", "ts", "event_id", "custody_ordinal")}
    return custody.record_start_requested(sender.root, **again)


def _untouched(sender, rows, *, asked=0, claims=True, learns=False, **sweep):
    """A sweep that settles nothing: the start stays pending, no row is written and nothing is sent. The engine, which
    would refuse it if it keeps ``claims``, was not even asked to, or ``asked`` that many times. The first pass that does
    not get its answer ``learns`` one thing: what the proof told of the start is kept in a row that is no answer."""
    before = len(sender.engine.claim_requests)
    outcomes = transport._sweep(sender.root, sender.engine, **sweep)
    assert "invocation_closed" not in {outcome["action"] for outcome in outcomes}, outcomes
    assert (len(sender.engine.claim_requests) - before, sender.engine.support) == (asked, claims), sender.engine.claim_requests
    assert custody.invocation_record(sender.root, sender.key)["state"] == "pending" and not _sent(sender)
    now = custody.custody_rows(sender.root)
    if learns:
        now, kept = now[:-1], now[-1]
        assert (kept["type"], kept["reason"], kept["asked"]) == (custody.START_LOOKED_UP, "engine_claim_unsettled", "")
        assert not invocation.replay_outcome(kept) and not _marked(sender)
    assert now == rows
    return outcomes


def _as_recorded(sender, body=None, **facts):
    """The still open start as if its request had named these facts, and stored this body, from the beginning."""
    from ouroboros import store
    from ouroboros.delegate_invocation import INVOCATIONS
    from ouroboros.observability import write_blob

    if body is not None:
        facts["request_ref"] = write_blob(sender.root, body, kind="json")
    with store.open_store(sender.root, write=True) as txn:
        for kept, key in (("custody_open", f"invocation:{sender.key}"), (INVOCATIONS, sender.key)):
            row = txn.get_row(kept, key)
            txn.put_row(kept, key, {**row, "request": {**row["request"], **facts}})


@pytest.mark.parametrize(("failure", "said"), [(httpx.ConnectTimeout, INSTALLED), (httpx.WriteTimeout, CUT)],
                         ids=["never connected", "cut under the request"])
def test_an_old_writer_whose_create_never_arrived_whole_closes_and_frees_the_held_continue(tmp_path, monkeypatch, failure, said):
    """The reported wait: a helper with full access was to work in its own private copy, its create never arrived whole,
    and its interrupted tree's Continue waits for a writer nobody can find. The words are an installed build's. The row
    calls the project persistent and lists registrations of other folders, as that build wrote it, yet its own folder has
    none. The first pass that has the proof only asks for the journal to be read; the one after that read closes the start,
    whatever else this busy installation recorded, and the ordinary recheck releases that same Continue, once. Its row names
    no effort of its own, and the receipt says so again, although an older build's retry had put there the level its session
    was asked for."""
    from ouroboros.subagent_history import record_last_delegation, subagent_last_delegation
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    _install_queue(tmp_path, monkeypatch)
    sender = _sender(tmp_path, monkeypatch, failure("its own failure"), access="full", effort="")
    start, own = custody.invocation_record(tmp_path, sender.key), sender.ctx.workspace_root
    assert start["request"]["scope"] == {"kind": "project", "root": own, "ephemeral": True}
    assert start["request"]["access"] == "full" and start["request"]["execution"]["workspaceRoot"] == own
    assert (start["project_id"], start["project_owned"], start["project_persistent"], start["snapshot_id"]) == ("", False, True, "")
    assert start["request"]["effort"]
    _as_recorded(sender, registration_links=["another folder's registration"])
    _ended(sender, _receipt(sender, detail=said), read=False)
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] and [row["invocation_id"] for row in ack["blockers"]] == [sender.key], ack
    _busy(sender)
    rows = custody.custody_rows(tmp_path)
    for _pass in range(2):  # the second has nothing more to ask for
        [waiting] = _untouched(sender, rows)
        assert (waiting["action"], waiting["reason"]) == ("invocation_retained", "start_history_unread")
        assert recheck_held_continuations() == []
    _read_back(sender)
    assert maintenance.run_job(tmp_path, delegate_pending.JOB) is None
    unknown = subagent_last_delegation(tmp_path)["latest_by_subagent"]["saved-session"]
    record_last_delegation(
        route=unknown["route"], requested_model=unknown["requested_model"], applied_model="", run_id=sender.key,
        selected_subagent_id="saved-session", drive_root=tmp_path, occurred_at=unknown["occurred_at"], failure_code="retried",
        invocation_id=sender.key, identity={**unknown["identity"], "effort": start["request"]["effort"]})
    retried = subagent_last_delegation(tmp_path)["latest_by_subagent"]["saved-session"]
    assert retried["failure_code"] == "retried" and retried["identity"]["effort"] == start["request"]["effort"]
    closing = _closed_once(sender, unsent.STARTUP, failure.__name__)
    assert recheck_held_continuations() == [ack["successor_task_id"]]
    assert recheck_held_continuations() == [] and not custody.open_runs(tmp_path) and not sender.engine.commands
    last = subagent_last_delegation(tmp_path)["latest_by_subagent"]["saved-session"]  # over, never said to have not run
    assert (last["invocation_id"], last["outcome"], last["failure_code"]) == (sender.key, "unknown", "engine_claim_refused")
    assert last["identity"] == unknown["identity"] and last["identity"]["effort"] == ""
    assert closing["effort"] == start["request"]["effort"] and last["occurred_at"] == closing["occurred_at"]


@contextlib.contextmanager
def _outlived(sender, monkeypatch, *, service=False, **fields):
    """The sender ends and a process it started lives on: this test's own child, as a command's background process whose
    signal the system denies, or as a service its task keeps, launched the way ``tools/services`` launches one."""
    from ouroboros import platform_layer, process_custody, process_scope
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX, SCOPE_VALUE, mint_marker

    argv, marker = ["/bin/sleep", "120"], mint_marker(LAUNCH_SCOPE_PREFIX)
    child = (process_custody.spawn_supervised(argv, drive_root=sender.root, purpose="service:web", scope="session",
                                              owner_task_id=CHILD, scope_marker=marker, env={marker: SCOPE_VALUE})
             if service else subprocess.Popen(argv, start_new_session=True))
    try:
        if not service:
            process_scope.record_task_group(sender.root, CHILD, child.pid)
        with monkeypatch.context() as denied:
            denied.setattr(platform_layer, "deliver_signal", lambda *_a, **_kw: platform_layer.SIGNAL_DENIED)
            _ended(sender, **fields)
            process_scope.wait_for_cleanups()
        yield child
    finally:
        child.kill()
        child.wait()


@pytest.mark.skipif(os.name == "nt", reason="no scope settles on Windows, so such a start stays pending there")
@pytest.mark.parametrize("exits", [True, False], ids=["it exits", "its number is another's"])
def test_a_process_whose_signal_was_denied_holds_the_start_and_the_continue_until_it_is_gone(tmp_path, monkeypatch, exits):
    """The sender's scope is settled over a process the system did not let it end, and no later pass changes that. It
    may still write into the helper's folder, so its own end alone, read afresh by each pass, lets the start close."""
    from ouroboros import process_census
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    def read_as(state, birth=""):
        return lambda pids, **_kw: {pid: process_census._Identity(state, birth, pid) for pid in pids}

    _install_queue(tmp_path, monkeypatch)
    sender = _sender(tmp_path, monkeypatch, access="workspace_write")
    with _outlived(sender, monkeypatch) as child:
        scope, rows = read_result(tmp_path, CHILD)["process_scope"], custody.custody_rows(tmp_path)
        assert scope["settled"] is True and not scope["survivors"], scope
        assert [fact["pid"] for fact in scope["unverified"]] == [child.pid], scope
        ack = admit_continuation(ROOT, action_nonce=NONCE)
        assert ack["held"] and [row["invocation_id"] for row in ack["blockers"]] == [sender.key], ack
        _untouched(sender, rows)
        assert child.poll() is None and recheck_held_continuations() == []
        with monkeypatch.context() as unreadable:
            unreadable.setattr(process_census, "read_identities", read_as(process_census.IDENTITY_UNREADABLE))
            _untouched(sender, rows)
            assert recheck_held_continuations() == []
        if exits:
            child.kill()
            child.wait()
        else:
            monkeypatch.setattr(process_census, "read_identities",
                                read_as(process_census.IDENTITY_ALIVE, "Mon Jan  1 00:00:00 2001"))
        _closed_once(sender, unsent.STARTUP)
        assert recheck_held_continuations() == [ack["successor_task_id"]]


@pytest.mark.skipif(os.name == "nt", reason="no scope settles on Windows, so such a start stays pending there")
@pytest.mark.parametrize("service", [False, True], ids=["a command's process", "a service"])
def test_what_its_task_was_told_to_keep_holds_the_continue_only_as_it_does_without_this_start(tmp_path, monkeypatch, service):
    """``service_teardown=keep`` leaves a process on purpose. The start closes beside it, and since its scope names no
    process, none is read. The Continue then waits for a service, which its tree's census counts, and for nothing else."""
    from ouroboros import process_census
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    _install_queue(tmp_path, monkeypatch)
    sender = _sender(tmp_path, monkeypatch, access="workspace_write")
    with _outlived(sender, monkeypatch, service=service, metadata={"service_teardown": "keep"}) as child:
        kept = read_result(tmp_path, CHILD).get("process_scope")
        assert kept is None if service else kept["kept_by_service_teardown"] is True, kept
        ack = admit_continuation(ROOT, action_nonce=NONCE)
        assert ack["held"] and [row["kind"] for row in ack["blockers"]] == ["delegated_run"] + ["owned_process"] * service, ack
        with monkeypatch.context() as clean:
            clean.setattr(process_census, "read_identities", lambda *_a, **_kw: pytest.fail("a process was read"))
            _closed_once(sender, unsent.STARTUP)
        assert child.poll() is None and recheck_held_continuations() == ([] if service else [ack["successor_task_id"]])
    assert recheck_held_continuations() == ([ack["successor_task_id"]] if service else [])


@pytest.mark.parametrize("registered", [False, True], ids=["temporary folder", "lasting folder"])
@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.WriteTimeout])
def test_the_same_start_closes_itself_on_this_build_and_nothing_waits_for_it(tmp_path, monkeypatch, failure, registered):
    """The failure proves itself at once, whatever the folder: the helper ends unrun without a model turn, and the
    tree's Continue starts."""
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    helper = _helper(tmp_path, monkeypatch, failure("its own failure"), registered=registered)
    assert helper.boot() == "" and helper.ctx._configured_startup_refusal["reason"] == "daemon_unreachable"
    [request] = transport._rows(tmp_path, custody.START_REQUESTED)
    assert (request["project_id"], request["project_owned"]) == (("prj-1", True) if registered else ("", False))
    assert custody.invocation_record(tmp_path, request["invocation_id"])["state"] == "failed_definite"
    write_task_result(tmp_path, CHILD, "failed", _terminal_observed=True, result="No session was started.", **helper.row)
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["ok"] and not ack.get("held") and not ack.get("blockers"), ack
    transport._sweep(tmp_path, helper.engine)  # the duty that releases a registration belongs to this pass
    rows = custody.custody_rows(tmp_path)
    assert transport._sweep(tmp_path, helper.engine) == [] and custody.custody_rows(tmp_path) == rows
    assert not helper.engine.creates


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.WriteTimeout])
def test_the_registration_a_start_made_is_released_only_once_the_start_is_closed(tmp_path, monkeypatch, failure):
    """This build's start closes itself and lets go of what it had registered. An old one, left open, keeps the
    registration its run would need."""
    closed, left = (tmp_path / name for name in ("closed", "left"))
    closed.mkdir(), left.mkdir()
    helper = _helper(closed, monkeypatch, failure("its own failure"), registered=True)
    assert helper.boot() == ""
    [row] = transport._rows(closed, custody.START_FAILED, definite=True)
    assert row["project_id"] == "prj-1" and helper.engine.released == ["prj-1"] and not helper.engine.projects
    assert transport._sweep(closed, helper.engine) == [] and not current.owed_registrations(closed)

    sender = _ended(_sender(left, monkeypatch, failure("its own failure"), registered=True))
    _untouched(sender, custody.custody_rows(left))
    assert list(sender.engine.projects) == ["prj-1"] and not sender.engine.released


def test_a_cut_start_whose_own_closing_row_is_lost_closes_like_an_old_one(tmp_path, monkeypatch):
    """This build's sender is told the same words, and its next pass goes by them where its own row could not be written."""
    from ouroboros import subagent_bootstrap as bootstrap

    sender = _helper(tmp_path, monkeypatch, httpx.WriteTimeout("its own failure"), access="workspace_write")
    shown = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "Summarize the layout."}]
    emit = custody.emit
    with monkeypatch.context() as lost:
        lost.setattr(custody, "emit", lambda root, kind, row, **kw: not row.get("definite") and emit(root, kind, row, **kw))
        bootstrap.append_startup_receipt(sender.ctx, shown, sender.boot())
    _ended(_held(sender, shown))
    assert not transport._rows(tmp_path, custody.START_FAILED, sender.key, definite=True)
    _closed_once(sender, unsent.STARTUP, "WriteTimeout")


@pytest.mark.parametrize("engine_version", [config.CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION, _Engine.version],
                         ids=["its own registration", "a person's project"])
@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.WriteTimeout])
def test_an_old_start_in_a_registered_folder_stays_unknown_and_its_continue_waits(tmp_path, monkeypatch, failure, engine_version):
    """The engine looks such a start up by its folder's path, in the project that path names today: a miss may be another
    project's, and the engine would refuse the start there. So the same words of the same ended sender settle nothing, also
    once the folder is registered anew. The private copy and the registration stay, and the tree's Continue waits."""
    from ouroboros import subagent_worktrees
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(_Registering, "version", engine_version)
    sender = _ended(_sender(tmp_path, monkeypatch, failure("its own failure"), registered=True, access="workspace_write"))
    start, persistent = custody.invocation_record(tmp_path, sender.key), engine_version == _Engine.version
    assert start["request"]["scope"].keys() == {"kind", "root"} and start["project_id"] == "prj-1"
    assert start["project_owned"] and start["project_persistent"] is persistent
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["held"] and [row["invocation_id"] for row in ack["blockers"]] == [sender.key], ack
    rows = custody.custody_rows(tmp_path)
    _untouched(sender, rows)
    kept = subagent_worktrees.find_execution_snapshot(start["snapshot_id"])
    assert os.path.isdir(kept["path"]) and list(sender.engine.projects) == ["prj-1"] and not sender.engine.released
    sender.engine.projects = {"prj-9": sender.engine.projects["prj-1"]}
    _untouched(sender, rows)
    assert recheck_held_continuations() == []


def test_only_the_exact_scope_of_a_folder_never_registered_lets_an_old_start_close(subtests, tmp_path, monkeypatch):
    """What the request itself recorded decides, no guess from its other facts: each case changes that scope, or names a
    registration beside it, in a start whose unchanged request closes at the end."""
    from ouroboros import store
    from ouroboros.delegate_invocation import INVOCATIONS

    sender = _ended(_sender(tmp_path, monkeypatch, access="workspace_write"))
    rows, body = custody.custody_rows(tmp_path), custody.invocation_record(tmp_path, sender.key)["request"]
    scope, root = body["scope"], body["scope"]["root"]
    with store.open_store(tmp_path, write=False) as txn:
        ref = txn.get_row(INVOCATIONS, sender.key)["request"]["request_ref"]
    for case, changed in {
        "it names no lifetime": {"kind": "project", "root": root},
        **{f"it names its lifetime as {said!r}": {**scope, "ephemeral": said} for said in (False, None, 1, "true")},
        "it names no folder": {"kind": "project", "ephemeral": True},
        **{f"its folder is {said!r}": {**scope, "root": said} for said in ("", None, [root])},
        "it is no project's": {**scope, "kind": "workspace"},
        "it says more": {**scope, "projectId": "prj-1"},
        "it is no object": [scope],
        "there is none": None,
    }.items():
        with subtests.test(case):
            _as_recorded(sender, {**body, "scope": changed} if changed else {
                name: value for name, value in body.items() if name != "scope"})
            _untouched(sender, rows)
    _as_recorded(sender, request_ref=ref)
    for fact, said in {"project_id": "prj-1", "project_owned": True,
                       "project_resolution": {"registration_root": root, "registration_store_id": "store-a"}}.items():
        with subtests.test(f"its row names {fact}"):
            _as_recorded(sender, **{fact: said})
            _untouched(sender, rows)
            _as_recorded(sender, **{fact: type(said)()})
    _closed_once(sender, unsent.STARTUP)


@pytest.mark.parametrize("failure", [httpx.ReadTimeout, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError])
@pytest.mark.parametrize("called", [None, ("delegate_start", ARGS)], ids=["bootstrap", "its model"])
def test_an_old_start_that_may_have_arrived_whole_stays_unknown(tmp_path, monkeypatch, failure, called):
    """A lost answer, or a connection that broke, says nothing of how much of the request the engine has. Without a proof
    the journal is not read for it either."""
    sender = _ended(_sender(tmp_path, monkeypatch, failure("the connection failed under the request"), called=called), read=False)
    _untouched(sender, custody.custody_rows(tmp_path))
    assert "replays" not in (maintenance_jobs.job(tmp_path, delegate_pending.JOB) or {})


def test_one_missing_foreign_or_contradictory_fact_leaves_the_start_unknown(subtests, tmp_path, monkeypatch):
    """Each case changes one fact of a start whose unchanged facts close it at the end."""
    from ouroboros import process_scope
    from ouroboros.delegate_bootstrap_identity import _path

    sender = _ended(_sender(tmp_path, monkeypatch))
    engine, shown, receipt = sender.engine, sender.shown, sender.shown[-1]
    ended, rows = read_result(tmp_path, CHILD), custody.custody_rows(tmp_path)
    said = json.JSONDecoder().raw_decode(receipt["content"], len(HEAD))[0]["startup"]["detail"]
    assert said.endswith(": ConnectTimeout")

    def kept(messages, **options):
        return {"review_evidence": {"historical_author_inputs": _kept(sender, messages, **options)}}

    unread = kept(shown)
    unread["review_evidence"]["historical_author_inputs"]["anchors"][0]["source_ref"]["sha256"] = "0" * 64
    named = '"pending_invocation_id": '
    twice = receipt["content"].replace(named, f'{named}"another", {named}', 1)
    for case, fields in {
        # what the model was shown
        "no receipt was shown": kept(shown[:-1]),
        "the receipt was shown twice": kept([*shown, receipt]),
        "a model's turn stood before it": kept([*shown[:-1], {"role": "assistant", "content": "Starting."}, receipt]),
        "the model wrote it": kept([*shown[:-1], {**receipt, "role": "assistant"}]),
        "it stood inside other words": kept([*shown[:-1], {**receipt, "content": "Earlier: " + receipt["content"]}]),
        "the answer names a run": kept(_receipt(sender, run_id="run-9")),
        "the answer is another start's": kept(_receipt(sender, pending_invocation_id="another")),
        "the answer names two starts": kept([*shown[:-1], {**receipt, "content": twice}]),
        "another configuration answered": kept(_receipt(sender, config_fingerprint="another")),
        "another session answered": kept(_receipt(sender, selected_subagent_id="some-route=another-model")),
        "the answer gives no cause": kept(_receipt(sender, detail=None)),
        "the connection had been made": kept(_receipt(sender, detail=said.replace("Connect", "Read"))),
        "another request never connected": kept(_receipt(sender, detail=said.replace("/v2/runs", "/v2/projects"))),
        "the answer said more": kept(_receipt(sender, detail=said + "; the retry was accepted")),
        "the engine answered in those words": kept(_receipt(sender, detail="HTTP 502: " + said)),
        "the start was not refused": kept(_receipt(sender, status="started_uncustodied")),
        "only a later attempt's input is kept": kept(shown, attempt=2),
        **{f"the input names its attempt as {named!r}": kept(shown, attempt=named) for named in (None, "1", True)},
        "no input is kept": {"review_evidence": {}},
        "the kept bytes are not the named ones": unread,
        # how its sender ended
        "its sender has not ended": {"status": "running"},
        "its sender was stopped from outside": {"terminal_time": {**ended["terminal_time"], "source": "supervisor_cancel"}},
        "another attempt ended": {"task_attempt": 2},
        **{f"its attempt ended as {named!r}": {"task_attempt": named} for named in (None, "1", True)},
        "a process of it is left": {"process_scope": {"settled": True, "survivors": [{"pid": 7}]}},
        "its processes are not settled": {"process_scope": {"settled": False, "survivors": []}},
        "another tree's task ended": {"root_task_id": "another"},
        "another session was frozen": {"configured_subagent": {**ended["configured_subagent"], "config_fingerprint": "another"}},
    }.items():
        with subtests.test(case):
            seed_result(tmp_path, CHILD, {**ended, **fields})
            _untouched(sender, rows)
    seed_result(tmp_path, CHILD, ended)

    with subtests.test("its processes are still being ended"):
        process_scope.task_scope_marker(tmp_path, CHILD)
        _untouched(sender, rows)
        process_scope.task_scope_path(tmp_path, CHILD).unlink()
    with subtests.test("another start is the work order's first"):
        identity = _path(tmp_path, CHILD)
        saved = identity.read_text(encoding="utf-8")
        identity.write_text(saved.replace(sender.key, "another"), encoding="utf-8")
        _untouched(sender, rows)
        identity.write_text(saved, encoding="utf-8")
    with subtests.test("its sender is live"):
        _untouched(sender, rows, live={CHILD})
    with subtests.test("another store answers"):
        engine.store = "store-b"
        _untouched(sender, rows)
        engine.store = "store-a"
    with subtests.test("the store does not answer"):
        engine.answer = (503, {"code": "unavailable", "message": "busy", "retryable": True})
        _untouched(sender, rows)
        engine.answer = None
    with subtests.test("the store's miss names a command"):
        engine.answer = (200, {"status": "not_found", "storeId": "store-a", "handle": {"jobId": "job-9", "runId": None}})
        _untouched(sender, rows)
        engine.answer = None
    with subtests.test("no read is admitted"):
        _untouched(sender, rows, observe=None, replay=None)
    _closed_once(sender, unsent.STARTUP)


def test_a_start_that_follows_other_rules_is_not_its_senders_to_close(subtests, tmp_path, monkeypatch):
    """A claim, a continuation, a thread's turn, a review's start and one bound to an engine or a store have rules of their
    own. Each case names one such fact in an ordinary old start, which closes at the end without it."""
    from ouroboros import store
    from ouroboros.delegate_invocation import CLAIM, INVOCATIONS, MODE

    sender = _ended(_sender(tmp_path, monkeypatch))
    rows, places = custody.custody_rows(tmp_path), (("custody_open", f"invocation:{sender.key}"), (INVOCATIONS, sender.key))
    with store.open_store(tmp_path, write=False) as txn:
        saved = [txn.get_row(*place) for place in places]

    def named(request, *beside):
        with store.open_store(tmp_path, write=True) as txn:
            for place, row, facts in zip(places, saved, (*beside, {}, {})):
                txn.put_row(*place, {**row, **facts, "request": {**row["request"], **request}})
            return unsent._original(txn, sender.key)

    for case, facts in {
        "it is claimed": ({MODE: True}, {}, {CLAIM: None}),
        "it continues a run": ({"continuation_of": "run-0"},),
        "it is a thread's turn": ({"thread_id": "thread-0"},),
        "it goes on in an earlier run's copy": ({"capture_id": "capture-0"},),
        "it is a review's": ({"operation_id": "operation-0"},),
        "another engine has it": ({"engine_ref": {"kind": "peer", "link_id": "link-0", "place_id": "place-0"}},),
        "its admitting store is named": ({"daemon_store_id": "store-a"},),
        "its store was proven": ({"store_identity_unproven": False},),
        "no store saw it": ({"handshake_store_id": ""},),
        "an incident is open": ({}, {"containment_fault": {"reason": "run_absence_identity_unproven"}}),
        "it was on its way to another computer": ({}, {"remote_start_phase": "posting"}),
    }.items():
        with subtests.test(case):
            assert named({}) is not None and named(*facts) is None
            _untouched(sender, rows, replay=None)
    assert named({}) is not None
    _closed_once(sender, unsent.STARTUP)


def _recorded(row, text=None, **changed):
    """A result row with other words or other facts in the host's record of it, whose digest matches again."""
    text = row["content"] if text is None else text
    return {**row, "content": text, RECORD: {
        **row[RECORD], "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), **changed}}


def _through(args, **envelope):
    return {"name": "call_tool", "arguments": json.dumps({"name": "delegate_start", "arguments": args, **envelope})}


def test_an_old_direct_start_closes_only_from_its_own_tool_result(subtests, tmp_path, monkeypatch):
    """A start the model made itself has its host answer in the last input kept, beside its lookups' answers."""
    from ouroboros.tool_result_record import make_not_started_tool_result_record

    sender = _ended(_sender(tmp_path, monkeypatch, httpx.ConnectError("refused"), called=("delegate_start", ARGS)))
    ended, rows = read_result(tmp_path, CHILD), custody.custody_rows(tmp_path)
    opening, (call, answer) = sender.shown[:2], sender.shown[2:]
    [said] = call["tool_calls"]
    record, whole = answer[RECORD], said["function"]["arguments"]
    assert record["tool"] == "delegate_start" and record["facts"]["is_error"] is True, record
    assert record["invocation"]["task_attempt"] == 1
    named, again = '"pending_invocation_id": ', {**ARGS, "retry_of": sender.key}

    def called(**changed):
        """That very turn with facts of its call replaced (``None``: absent)."""
        function = {key: value for key, value in {**said["function"], **changed}.items() if value is not None}
        return [{**call, "tool_calls": [{**said, "function": function}]}, answer]

    for case, turn in {
        "a retry was answered": called(arguments=json.dumps(again)),
        "another tool answered": called(name="delegate_wait"),
        # arguments that cannot tell a first send from a retry
        "its arguments are not kept": called(arguments=None),
        "its arguments are empty": called(arguments=""),
        "its arguments name nothing": called(arguments="{}"),
        "its arguments were cut": called(arguments=whole[:-5]),
        "its arguments go on after their object": called(arguments=whole + ' {"retry_of": "another"}'),
        "its arguments are not one object": called(arguments=json.dumps([ARGS])),
        "its arguments name a retry and then none": called(arguments=whole[:-1] + ', "retry_of": "another", "retry_of": ""}'),
        # what the gateway passed on
        "the gateway passed a retry": called(**_through(again)),
        "the gateway passed no object": called(**_through([ARGS])),
        "the gateway called another tool": called(**_through(ARGS, name="delegate_wait")),
        "the gateway was told more": called(**_through(ARGS, retry_of=sender.key)),
        "the gateway's envelope was cut": called(name="call_tool", arguments=_through(ARGS)["arguments"][:-1]),
        # what the host recorded of the result
        "its result's words changed": [call, {**answer, "content": answer["content"] + " "}],
        "its result is another call's": [call, _recorded(answer, invocation={**record["invocation"], "tool_call_id": "call-2"})],
        **{f"its call names its attempt as {named!r}": [call, _recorded(answer, invocation={
            **record["invocation"], "task_attempt": named})] for named in (2, 0, None, "", "1", True, 1.0)},
        "its result is another tool's": [call, _recorded(answer, tool="delegate_wait")],
        "its result was no error": [call, _recorded(answer, facts={**record["facts"], "is_error": False})],
        "its result was another error": [call, _recorded(answer, facts={**record["facts"], "code": "TOOL_TIMEOUT"})],
        "its call was never run": [call, {**answer, RECORD: make_not_started_tool_result_record("call-1", answer["content"])}],
        "its result names two starts": [call, _recorded(answer, answer["content"].replace(
            named, f'{named}"another", {named}', 1))],
        # whose result it is
        "no call of that turn is answered": [call, {**answer, "tool_call_id": "call-2"}],
        "one id names two calls": [{**call, "tool_calls": call["tool_calls"] * 2}, answer],
        "two results name it": [call, answer, *_turn("call-2", ARGS, answer["content"])],
        "a person quoted it": [call, {"role": "user", "content": answer["content"]}],
        "its result left the transcript": [],
    }.items():
        with subtests.test(case):
            seed_result(tmp_path, CHILD, {**ended, "review_evidence": {"historical_author_inputs": _kept(
                sender, opening, [*opening, *turn, {"role": "user", "content": "Go on."}])}})
            _untouched(sender, rows)
    seed_result(tmp_path, CHILD, ended)
    _closed_once(sender, unsent.TOOL, "ConnectError")


GATEWAY = ("call_tool", {"name": "delegate_start", "arguments": ARGS})


@pytest.mark.parametrize("kept", ["recorded", "no attempt recorded", "before records"])
def test_an_old_start_called_through_the_gateway_closes_from_its_result(tmp_path, monkeypatch, kept):
    sender = _sender(tmp_path, monkeypatch, called=GATEWAY)
    record = sender.shown[-1][RECORD]
    assert record["tool"] == "delegate_start" and record["invocation"]["task_attempt"] == 1
    if kept == "no attempt recorded":
        del record["invocation"]["task_attempt"]
    elif kept == "before records":
        del sender.shown[-1][RECORD]
    _closed_once(_ended(sender), unsent.TOOL)


@pytest.mark.parametrize(("called", "made"), [(("delegate_start", ARGS), 1), (GATEWAY, 1), (GATEWAY, 2)],
                         ids=["an earlier one", "an earlier one, through the gateway", "that very one"])
def test_a_later_attempts_input_speaks_only_for_the_calls_that_attempt_made(tmp_path, monkeypatch, called, made):
    """The second attempt goes on from the restored messages, and the input kept of it names the second alone. Which
    attempt made the start is told by the record the loop itself left with the result."""
    sender = _ended(_sender(tmp_path, monkeypatch, called=called, attempt=made), attempt=2)
    assert {anchor["position"]: anchor["status"] for anchor in read_result(tmp_path, CHILD)["review_evidence"][
        "historical_author_inputs"]["anchors"]} == {"first": "unavailable", "latest": "captured"}
    if made == 2:
        _closed_once(sender, unsent.TOOL)
    else:
        _untouched(sender, custody.custody_rows(tmp_path))


def _replaced(root, monkeypatch, asked, **options):
    """The older build's helper whose first session ran and ended, and whose model then ``asked`` for another with no
    words of its own: the host sent the saved work order again."""
    helper = _helper(root, monkeypatch, **options)
    failure, helper.engine.unreached = helper.engine.unreached, None
    assert json.loads(helper.boot())["status"] == "configured_session_started"
    [first] = custody.open_runs(root)
    assert custody.settle_run(root, None, first, {"summary": {"state": "succeeded", "spendUsd": 0}})["settled"]
    helper.engine.unreached = failure
    with monkeypatch.context() as older:
        older.setattr("ouroboros.gateways.claudexor.tag_unsent_create", lambda *_a: None)
        opening = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "Summarize the layout."}]
        sender = _ended(_held(helper, [*opening, *_called(helper, "delegate_start", asked)]))
    assert sender.key != first.invocation_id
    return sender


def test_an_old_replacement_closes_only_as_the_work_order_its_task_was_given(subtests, tmp_path, monkeypatch):
    """Its call names no prompt: only the saved assignment tells that this was the host's start."""
    from ouroboros.delegate_bootstrap_identity import _path

    sender = _replaced(tmp_path, monkeypatch, {})
    ended, rows, identity = read_result(tmp_path, CHILD), custody.custody_rows(tmp_path), _path(tmp_path, CHILD)
    saved = json.loads(identity.read_text(encoding="utf-8"))
    for case, changed in {"no assignment is saved": None, "another work order is saved": {"work_order_fingerprint": "another"},
                          "another session is saved": {"config_fingerprint": "another"}}.items():
        with subtests.test(case):
            identity.unlink()
            if changed:
                identity.write_text(json.dumps({**saved, **changed}), encoding="utf-8")
            _untouched(sender, rows)
            identity.write_text(json.dumps(saved), encoding="utf-8")
    with subtests.test("another session was frozen"):
        seed_result(tmp_path, CHILD, {**ended, "configured_subagent": {
            **ended["configured_subagent"], "route": {"kind": "agent_session", "target_id": "another-route"}}})
        _untouched(sender, rows)
        seed_result(tmp_path, CHILD, ended)
    _closed_once(sender, unsent.TOOL)


def test_an_old_replacement_asked_for_with_less_access_closes_as_the_session_that_call_made(subtests, tmp_path, monkeypatch):
    """The host lowered the frozen session as the call asked and named the lowered one in its answer. The kept call and
    the frozen row give that name again; where they give another, the answer is not this start's."""
    from ouroboros.subagent_history import snapshot_handle

    sender = _replaced(tmp_path, monkeypatch, {"access": "readonly"}, access="workspace_write")
    ended, rows = read_result(tmp_path, CHILD), custody.custody_rows(tmp_path)
    opening, (call, answer) = sender.shown[:2], sender.shown[2:]
    frozen, lowered = snapshot_handle(ended["configured_subagent"]), json.loads(answer["content"])["selected_subagent_id"]
    assert lowered == frozen.replace("/workspace_write/", "/readonly/") != frozen
    assert custody.invocation_record(tmp_path, sender.key)["request"]["access"] == "readonly"
    whole = _recorded(answer, answer["content"].replace(lowered, frozen))
    for case, turn in {
        "the call asked for no less": [_asked("call-1", {}), answer],
        "the call asked for the access it had": [_asked("call-1", {"access": "workspace_write"}), answer],
        "the call asked for no such access": [_asked("call-1", {"access": "full"}), answer],
        "the answer names the session as it was frozen": [call, whole],
        "another attempt made the call": [call, _recorded(answer, invocation={
            **answer[RECORD]["invocation"], "task_attempt": 2})],
    }.items():
        with subtests.test(case):
            seed_result(tmp_path, CHILD, {**ended, "review_evidence": {"historical_author_inputs": _kept(
                sender, opening, [*opening, *turn, {"role": "user", "content": "Go on."}])}})
            _untouched(sender, rows)
    seed_result(tmp_path, CHILD, ended)
    _closed_once(sender, unsent.TOOL)


def test_an_old_start_with_a_credit_approval_is_refused_with_it_and_never_sent(tmp_path, monkeypatch):
    """Without the proof its key is only looked up, as before. With it the engine is asked to refuse the very request that
    was recorded, its approval included, and no create carries that approval anywhere."""
    from ouroboros import claudexor_credit_dispatch as credit
    from ouroboros.delegate_resume import LOOKUP_ONLY

    approval = {"client": "synthetic", "revisions": ["revision-a"]}
    monkeypatch.setattr(credit, "add_session_approval", lambda _gateway, request, **_: request.update(creditApproval=approval))
    monkeypatch.setattr(credit, "paid_dispatch_allowed", lambda *_a: True)
    sender = _ended(_sender(tmp_path, monkeypatch))
    assert custody.invocation_record(tmp_path, sender.key)["request"]["creditApproval"] == approval
    ended, rows = read_result(tmp_path, CHILD), custody.custody_rows(tmp_path)
    seed_result(tmp_path, CHILD, {**ended, "review_evidence": {}})
    assert [outcome["reason"] for outcome in transport._sweep(tmp_path, sender.engine)] == [LOOKUP_ONLY]
    _untouched(sender, rows)
    seed_result(tmp_path, CHILD, ended)
    _closed_once(sender, unsent.STARTUP)
    assert sender.engine.pending[sender.key]["body"] == custody.invocation_record(tmp_path, sender.key)["request"]


def test_a_run_the_engine_holds_or_reports_late_outranks_the_answer(tmp_path, monkeypatch):
    held, late = (tmp_path / name for name in ("held", "late"))
    held.mkdir(), late.mkdir()
    sender = _ended(_sender(held, monkeypatch))
    sender.engine.accept(sender.key, custody.invocation_record(held, sender.key)["request"])
    transport._sweep(held, sender.engine)
    assert custody.invocation_record(held, sender.key)["state"] == "started"
    assert not transport._rows(held, custody.START_FAILED, sender.key, definite=True) and not sender.engine.creates

    sender = _ended(_sender(late, monkeypatch))
    _closed_once(sender, unsent.STARTUP)
    assert custody.record_started(late, custody.RunCustody(run_id="run-late", task_id=CHILD, root_task_id=ROOT,
                                                           invocation_id=sender.key, route_id="some-route"))
    assert custody.invocation_record(late, sender.key)["state"] == "started"
    assert [run.run_id for run in custody.open_runs(late)] == ["run-late"]


@pytest.mark.parametrize("left", [
    None, {"type": custody.RECONCILED, "action": "recovery_unreachable"}, {"type": custody.RECONCILED, "action": "recovery_pending"},
    {"type": custody.RECONCILED, "action": "invocation_retained", "reason": "start_refusal_unproven"},
    {"type": custody.START_FAILED, "reason": "recovery_refused_bad_request", "definite": False},
    {"type": custody.RECONCILED, "action": "invocation_retired"},
], ids=["its request", "no answer", "an answer without a run", "a refusal that proves nothing", "that refusal itself",
        "a refusal taken for the start's end"])
def test_a_replay_on_record_leaves_the_start_to_its_run(tmp_path, monkeypatch, left):
    """The sender speaks for its own create alone: whatever it met, the replay's run may be at work. This build records a
    replay's request before it is sent, an older build's sweep only what came of it."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    assert custody.emit(tmp_path, left["type"], {"run_id": "", "invocation_id": sender.key, "task_id": CHILD, **{
        name: said for name, said in left.items() if name != "type"}}) if left else _requested_again(sender)
    prove, read = unsent._proof, []
    monkeypatch.setattr(unsent, "_proof", lambda *args: read.append(args) or prove(*args))
    rows = custody.custody_rows(tmp_path)
    _untouched(sender, rows)
    assert custody.invocation_record(tmp_path, sender.key, rows=rows)["state"] == "pending"
    current.rebuild(tmp_path, replace=True)  # the chain alone says so too
    _untouched(sender, rows)
    assert not read


def _marked(sender):
    """Whether the start's own record says that it was sent again."""
    from ouroboros import store

    with store.open_store(sender.root, write=False) as txn:
        return invocation.REPLAYED in txn.get_row(invocation.INVOCATIONS, sender.key)


def _refused_again(sender):
    """What the sweeps of 7.6.0 and 7.10.0 recorded of a replay that the engine refused, fact by fact: that refusal as the
    start's definite end, then the start as retired. Each row was written on its own, whatever became of the other."""
    from ouroboros.subagent_history import session_request_facts

    start = custody.invocation_record(sender.root, sender.key)
    return {"refused": {"type": custody.START_FAILED, "run_id": "", "task_id": CHILD, "project_id": "", "project_retired": False,
                        "reason": "recovery_refused_bad_request", "invocation_id": sender.key, "definite": True,
                        **session_request_facts(start["request"], selected_subagent_id=start["selected_subagent_id"],
                                                task_id=CHILD, route=start["route"], processing=start.get("processing") or {})},
            "retired": {"type": custody.RECONCILED, "invocation_id": sender.key, "task_id": CHILD, "action": "invocation_retired"}}


def _older_build(sender, monkeypatch, build, *events, parked=False):
    """An older build is put back, leaves these EVENTS in the outbox or the journal and marks no start, and a new server
    process of this one follows it. 7.7.0 kept no index of them. A build from before the store (7.6.0) only knew the
    journal, and the journal alone tells what 7.10.0 wrote into another store than the one now in place."""
    from ouroboros import store

    with store.open_store(sender.root, write=False) as txn:
        last = txn.meta(invocation.ORDINAL)
    if build in ("before the store", "another store"):
        own = {"event_id": "of the other store"} if build == "another store" else {}
        with custody.event_log_path(sender.root).open("a", encoding="utf-8") as journal:
            journal.writelines(json.dumps({"ts": NOW, "type": event["type"], **own, **event}) + "\n" for event in events)
    else:
        advance = invocation.advance
        with monkeypatch.context() as older:
            older.setattr(invocation, "advance", lambda *a: {
                name: fact for name, fact in advance(*a).items() if name != invocation.REPLAYED})
            if parked:
                older.setattr(current, "flush_outbox", lambda _root: 0)
            assert all(custody.emit(sender.root, event["type"], event) for event in events)
    if build == "7.7.0":
        with store.open_store(sender.root, write=True) as txn:
            for event_id, facts in txn.set_rows(invocation.EVENTS).items():
                if facts["ordinal"] > last:
                    txn.delete_row(invocation.EVENTS, event_id)
            txn.set_meta(invocation.ORDINAL, last)
    assert not _marked(sender)
    monkeypatch.setattr(process_custody, "_SESSION_ID", f"after {build}")


@pytest.mark.parametrize(("build", "parked", "left"), [
    ("7.7.1", False, None), ("7.7.1", True, {"type": custody.RECONCILED, "action": "recovery_unreachable"}),
    ("7.7.0", False, {"type": custody.RECONCILED, "action": "recovery_pending"}),
    ("7.7.0", True, {"type": custody.START_FAILED, "reason": "recovery_refused_busy", "definite": False}),
    ("before the store", False, None), ("before the store", False, {"type": custody.STARTED, "run_id": "run-old"}),
    *itertools.product(["before the store", "another store"], [False], ["refused", "retired"]), ("7.7.1", False, "retired")],
    ids=["7.7.1", "7.7.1, parked", "7.7.0", "7.7.0, parked", "before the store", "before the store, a run",
         "before the store, a refusal", "before the store, a retirement", "another store, a refusal",
         "another store, a retirement", "7.7.1, a retirement whose refusal was not recorded"])
def test_what_an_older_build_sent_again_holds_the_start_whatever_that_build_kept_of_it(tmp_path, monkeypatch, build, parked, left):
    """This process had read the journal already. The next one reads it anew, before it asks the engine for anything: only
    such a build's own row says that it sent the start again, and nobody marked the start when that row was written."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    [first] = transport._rows(tmp_path, custody.START_REQUESTED, sender.key)
    again = {name: said for name, said in first.items() if name not in ("ts", "event_id", "custody_ordinal")}
    _older_build(sender, monkeypatch, build, _refused_again(sender)[left] if isinstance(left, str) else {
        "run_id": "", "invocation_id": sender.key, "task_id": CHILD, **(left or again)}, parked=parked)
    rows = custody.custody_rows(tmp_path)
    [waiting] = _untouched(sender, rows)
    assert waiting["reason"] == "start_history_unread"
    _read_back(sender)
    assert _marked(sender)
    [held] = _untouched(sender, rows)
    assert held["reason"] == "invocation_store_unproven"  # it goes the way of any start nobody may send again


def test_other_rows_of_an_older_build_and_a_repeated_one_let_the_start_close(tmp_path, monkeypatch):
    """That build looked at the start and sent another one again, and an interrupted flush had appended the request twice."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    journal = custody.event_log_path(tmp_path)
    [request] = [line for line in journal.read_text(encoding="utf-8").splitlines(keepends=True) if custody.START_REQUESTED in line]
    _older_build(sender, monkeypatch, "7.7.0", *({"type": custody.RECONCILED, "task_id": CHILD, **facts} for facts in (
        {"invocation_id": sender.key, "action": "invocation_retained", "reason": "accepted_start_not_found"},
        {"invocation_id": "another", "action": "recovery_unreachable"})))
    with journal.open("a", encoding="utf-8") as log:
        log.write(request)
    [waiting] = _untouched(sender, custody.custody_rows(tmp_path))
    assert waiting["reason"] == "start_history_unread"
    _read_back(sender)
    engine, creates = sender.engine, list(sender.engine.creates)
    [closed] = [outcome for outcome in transport._sweep(tmp_path, engine) if outcome.get("invocation_id") == sender.key]
    assert (closed["action"], closed["reason"]) == ("invocation_closed", "engine_claim_refused")
    assert engine.settle_requests == [(sender.key, None)] and engine.creates == creates and not _sent(sender)
    assert transport._sweep(tmp_path, engine) == []


def test_a_pass_that_sent_nothing_is_no_replay(tmp_path, monkeypatch):
    sender = _ended(_sender(tmp_path, monkeypatch))
    assert custody.emit(tmp_path, custody.RECONCILED, {"invocation_id": sender.key, "task_id": CHILD, "action":
                                                       "invocation_retained", "reason": "invocation_request_unrecorded"})
    _closed_once(sender, unsent.STARTUP)


@pytest.mark.parametrize(("between", "asked"), [*itertools.product(["a run", "a decision", "another closing", "a replay"], [0, 2]),
                                                ("a replay", 1)])
def test_what_commits_between_the_proof_and_its_row_wins(tmp_path, monkeypatch, between, asked):
    """The engine is not made to refuse a start that is no longer the one the proof was read for, neither before it was
    ``asked`` for a claim nor before that claim's decision, and its refusal closes none that changed meanwhile."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    prove, proofs = unsent._proof, []

    def commit(proven):
        if between == "a run":
            return custody.record_started(tmp_path, custody.RunCustody(
                run_id="run-first", task_id=CHILD, root_task_id=ROOT, invocation_id=sender.key, route_id="some-route"))
        if between == "a replay":
            return _requested_again(sender)
        if between == "another closing":
            return custody.emit(tmp_path, custody.START_FAILED, {
                "invocation_id": sender.key, "task_id": CHILD, "run_id": "", "reason": "first", "definite": True, **proven})
        choice = f"delegate_start:{ROOT}/{CHILD}/{sender.key}"
        paused = {"status": "paused", "root_task_id": ROOT, "budget_pause": {"pause_id": "p-1", "state": "paused"}}
        seed_result(tmp_path, ROOT, {**paused, "owner_pause": {"fence_id": "f-1"}})
        seed_result(tmp_path, CHILD, paused)
        named = {"choice_id": choice, "root_task_id": ROOT, "task_id": CHILD, "invocation_id": sender.key,
                 "resuming_task_id": CHILD}
        return custody.emit(tmp_path, custody.START_RISK_ACCEPTED, {**named, "decision": {
            **named, "fence_id": "f-1", "pause_id": "p-1", "by": {"actor": "owner"}, "reason": "resume"}})

    def raced(*args):
        proofs.append(prove(*args))
        assert proofs[-1] and (asked or commit(proofs[-1]))
        return proofs[-1]

    monkeypatch.setattr(unsent, "_proof", raced)
    if asked:
        setattr(sender.engine, "after_issue" if asked == 1 else "before_settle_reply", lambda _asked: commit(proofs[-1]))
    [outcome] = [row for row in transport._sweep(tmp_path, sender.engine) if row.get("invocation_id") == sender.key]
    assert len(proofs) == 1 and (outcome["action"], outcome["reason"]) == (
        "invocation_retained", "engine_claim_close_not_recorded" if asked == 2 else "engine_claim_control_held")
    assert len(sender.engine.claim_requests) == asked
    assert [claim["sealed"] for claim in sender.engine.pending.values()] == [[], [False], [True]][asked]
    closings = transport._rows(tmp_path, custody.START_FAILED, sender.key, definite=True)
    record = custody.invocation_record(tmp_path, sender.key)
    assert ([row["reason"] for row in closings], record["state"], bool(record.get("resume_decisions"))) == {
        "a run": ([], "started", False), "a decision": ([], "pending", True), "a replay": ([], "pending", False),
        "another closing": (["first"], "failed_definite", False)}[between]
    assert not sender.engine.creates


def _lost(_observe):
    raise httpx.ReadTimeout("the decision was lost")


@pytest.mark.parametrize("cause", ["no claims", "a lost decision", "another store", "a lost row"])
def test_a_start_nobody_can_decide_now_waits_for_a_later_pass(tmp_path, monkeypatch, cause):
    """The proof alone closes nothing. Without the engine's own refusal the start stays open and nothing is sent; the first
    pass that can have it decided closes it. An engine that keeps no claims is no reason to read the history."""
    sender = _ended(_sender(tmp_path, monkeypatch), read=cause != "no claims")
    engine, rows = sender.engine, custody.custody_rows(tmp_path)
    with monkeypatch.context() as now:
        if cause == "no claims":
            engine.restarted(support=False)
        elif cause == "a lost decision":
            engine.before_settle_reply = _lost
        elif cause == "another store":
            engine.after_issue = lambda key: engine.pending[key]["echo"].update(storeId="store-b")
        else:
            now.setattr(custody, "emit", lambda *_a, **_kw: False)
        [held] = _untouched(sender, rows, claims=cause != "no claims", learns=cause in ("a lost decision", "another store"),
                            asked={"no claims": 0, "a lost decision": 2, "a lost row": 2}.get(cause, 1))
    assert (held["action"], held["reason"]) == ("invocation_retained", {
        "no claims": "accepted_start_not_found", "a lost decision": "engine_claim_unsettled",
        "another store": "engine_claim_unsettled", "a lost row": "engine_claim_close_not_recorded"}[cause])
    assert _asked_for_history(sender) == (cause != "no claims")
    engine.before_settle_reply = engine.after_issue = None
    if cause == "another store":
        engine.pending.clear()
    engine.restarted()
    if cause == "no claims":
        assert _untouched(sender, rows)[0]["reason"] == "start_history_unread"
        _read_back(sender)
    _closed_once(sender, unsent.STARTUP)


def test_a_start_its_engine_cannot_refuse_costs_one_read_of_the_history_a_release(tmp_path, monkeypatch):
    """The answer is kept on the start with the release that gave it. No later pass or server process asks that release
    again, nor has the history read for it. Another release is asked, once the history was read for that."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    engine, reason = sender.engine, "engine_claim_issue_refused"
    engine.refuse_issue = lambda: (400, False)
    [held] = [outcome for outcome in transport._sweep(tmp_path, engine) if "invocation_id" in outcome]
    assert (held["action"], held["reason"]) == ("invocation_retained", reason)
    [kept] = transport._rows(tmp_path, custody.START_LOOKED_UP, sender.key)
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, sender.key)
    assert (kept["store_id"], kept["engine_version"], kept["reason"], kept["requested_at"], kept["run_id"]) == (
        engine.store, engine.version, reason, request["ts"], "")
    rows, engine.refuse_issue = custody.custody_rows(tmp_path), None
    for session in (process_custody._SESSION_ID, "the next server process"):
        monkeypatch.setattr(process_custody, "_SESSION_ID", session)
        _untouched(sender, rows)
        assert maintenance.run_job(tmp_path, delegate_pending.JOB) is None
    engine.version = "9.9.9"
    engine.restarted()
    assert _untouched(sender, rows)[0]["reason"] == "start_history_unread"
    _read_back(sender)
    _closed_once(sender, unsent.STARTUP)


def test_a_refusal_that_may_not_be_given_again_is_not_kept(subtests, tmp_path, monkeypatch):
    """One of the caller or of the moment, and one behind which another engine process serves by now, say nothing of how
    this release answers the request next time. The same release is asked again, and the start closes once it issues."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    engine, rows = sender.engine, custody.custody_rows(tmp_path)
    for status, retryable in ((401, False), (403, False), (408, True), (429, True), (409, True)):
        with subtests.test(f"HTTP {status}"):
            engine.refuse_issue = lambda: (status, retryable)
            for again in range(2):
                [held] = _untouched(sender, rows, asked=1, learns=(status, again) == (401, 0))
                assert (held["action"], held["reason"]) == ("invocation_retained", "engine_claim_unsettled")
                rows = custody.custody_rows(tmp_path)
    with subtests.test("another process serves by now"):
        engine.refuse_issue = lambda: engine.restarted() or (400, False)
        assert _untouched(sender, rows, asked=1)[0]["reason"] == "engine_claim_issue_refused"
    engine.refuse_issue = None
    _closed_once(sender, unsent.STARTUP)


@pytest.mark.parametrize(("lost", "effort"), [("its claim", "low"), ("its decision", "")])
def test_a_run_found_after_the_engines_word_was_lost_is_bound_as_it_was_asked_for(tmp_path, monkeypatch, lost, effort):
    """No pass gets the reply on ``lost``, so each asks the same release again, and only the first keeps what the proof
    told of the start, in the journal too. The engine then turns out to have taken a late send: the lookup that finds the
    run binds it with the time of its request and its row's effort, which may leave the level to the host."""
    sender = _ended(_sender(tmp_path, monkeypatch, effort=effort))
    engine, body = sender.engine, custody.invocation_record(tmp_path, sender.key)["request"]
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, sender.key)
    if lost == "its claim":
        engine.refuse_issue = lambda: _lost(None)
    else:
        engine.before_settle_reply = _lost
    for learns in (True, False):
        _untouched(sender, custody.custody_rows(tmp_path), asked=1 if lost == "its claim" else 2, learns=learns)
    current.rebuild(tmp_path, replace=True)
    engine.accept(sender.key, body)
    transport._sweep(tmp_path, engine)
    _bound_as_asked(sender, request, effort)


@pytest.mark.parametrize("answer", ["accepted_unretained", "accepted_unavailable", "accepted"])
def test_a_start_its_engine_says_it_accepted_is_left_to_its_run(tmp_path, monkeypatch, answer):
    """The engine took some send of it, whatever the first met, and can name no run, or names one in words this body does
    not know. That outlasts the process and the release that said so and any rebuild, also one by an older build, which does
    not know such a row. A run its lookup finds later is bound with the time and the row's effort that were kept beside
    that answer."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    engine, body = sender.engine, custody.invocation_record(tmp_path, sender.key)["request"]
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, sender.key)
    engine.before_settle_reply = lambda _observe: engine.restarted()
    named = {"acceptedAs": {"kind": "job", "id": "job-1"}}
    engine.settle_result = (200, {"status": answer, **{
        "accepted_unretained": named, "accepted_unavailable": {**named, "reason": "generation_unavailable"},
        "accepted": {"handle": {"jobId": "job-1", "runId": "run-1", "state": "a later release's"}}}[answer]})
    [held] = [outcome for outcome in transport._sweep(tmp_path, engine) if "invocation_id" in outcome]
    assert (held["action"], held["reason"], held["claim_resolution"]["status"]) == (
        "invocation_retained", "engine_claim_malformed_handle" if answer == "accepted" else "accepted_start_unbound", answer)
    assert not {"run_id", "job_id"} & held.keys() and not transport._rows(tmp_path, custody.STARTED, sender.key)
    rows, engine.settle_result, engine.version = custody.custody_rows(tmp_path), None, "9.9.9"
    engine.pending.clear()  # the next release remembers nothing of it, and would refuse it if asked
    engine.restarted()
    _untouched(sender, rows)
    current.rebuild(tmp_path, replace=True)
    _untouched(sender, rows)
    with monkeypatch.context() as older:
        older.setattr(invocation, "replay_outcome", lambda _row: False)
        current.rebuild(tmp_path, replace=True)
    monkeypatch.setattr(process_custody, "_SESSION_ID", "after the older build")
    assert not _marked(sender) and _untouched(sender, rows)[0]["reason"] == "start_history_unread"
    _read_back(sender)
    assert _marked(sender) and _untouched(sender, rows)[0]["reason"] == "invocation_store_unproven"
    engine.accept(sender.key, body)
    transport._sweep(tmp_path, engine)
    _bound_as_asked(sender, request, "low")


def _bound_as_asked(sender, request, effort):
    """The one run of the start, bound with the time of its REQUEST and the EFFORT its row is known to have set: "" where
    it left the level to the host, None where nobody read that row. The level the session was asked for is another fact."""
    [started] = transport._rows(sender.root, custody.STARTED, sender.key)
    assert (started["run_id"], started["window_started_at"], started.get("row_effort")) == ("run-1", request["ts"], effort)
    record = custody.invocation_record(sender.root, sender.key)
    assert record["state"] == "started" and started["effort"] == record["request"]["effort"]
    assert "unsent_proof" not in started and not sender.engine.creates
    assert not transport._rows(sender.root, custody.START_FAILED, sender.key, definite=True)


@pytest.mark.parametrize("fault", ["another writer decides", "its row is not written"])
@pytest.mark.parametrize(("found", "effort"), [("its decision", ""), ("its decision", "low"), ("a lookup", "low")])
def test_an_accepted_run_that_cannot_be_recorded_now_is_never_refused_and_is_bound_later(tmp_path, monkeypatch, found, effort, fault):
    """The engine named the run and this pass could not bind it. That it was accepted is kept: no later answer closes the
    start, even of an engine that has forgotten it and would refuse it, nor does a rebuild lose the veto. A later lookup
    that finds the run binds it, with what the decision knew of the start; a mere lookup had not read its row's effort."""
    sender = _ended(_sender(tmp_path, monkeypatch, effort=effort))
    engine, body = sender.engine, custody.invocation_record(tmp_path, sender.key)["request"]
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, sender.key)
    known = effort if found == "its decision" else None
    if found == "its decision":
        engine.after_issue = lambda key: engine.pending[key].update(job=engine.accept(key, body))
    else:
        engine.accept(sender.key, body)
    with monkeypatch.context() as now:
        emit = custody.emit
        transport._short_lock_wait(now)
        if fault == "its row is not written":
            now.setattr(custody, "emit", lambda root, kind, row, **kw: kind != custody.STARTED and emit(root, kind, row, **kw))
        with transport._DecisionHeld(tmp_path, CHILD) if fault == "another writer decides" else contextlib.nullcontext():
            [held] = [outcome for outcome in transport._sweep(tmp_path, engine) if outcome.get("invocation_id") == sender.key]
    assert (held["action"], held["reason"], held["lookup"]) == ("invocation_retained", "accepted_start_unbound", "found")
    assert not transport._rows(tmp_path, custody.STARTED, sender.key) and _marked(sender)
    [kept] = transport._rows(tmp_path, custody.START_LOOKED_UP, sender.key)
    assert (kept["reason"], kept["accepted_start_lookup"], kept["requested_at"], kept.get("row_effort"), kept["run_id"]) == (
        "accepted_start_unbound", "found", request["ts"], known, "")
    commands, rows, engine.after_issue = dict(engine.commands), custody.custody_rows(tmp_path), None
    engine.commands.clear(), engine.pending.clear()
    for _pass in range(2):
        assert _untouched(sender, rows)[0]["reason"] == "invocation_store_unproven"
        current.rebuild(tmp_path, replace=True)
    engine.commands.update(commands)
    transport._sweep(tmp_path, engine)
    _bound_as_asked(sender, request, known)


def test_a_run_found_while_its_start_cannot_be_read_ends_no_pass_and_is_bound_later(tmp_path, monkeypatch):
    """Nothing of that find can be kept either. It is told like any run that could not be bound, and the next pass asks
    the engine again."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    engine = sender.engine
    engine.accept(sender.key, custody.invocation_record(tmp_path, sender.key)["request"])

    def damaged(*_args, **_kw):
        raise ValueError("this record is no JSON")

    with monkeypatch.context() as now:
        now.setattr(invocation, "_read", damaged)
        [held] = [outcome for outcome in transport._sweep(tmp_path, engine) if outcome.get("invocation_id") == sender.key]
    assert (held["action"], held["reason"], held["lookup"]) == ("invocation_retained", "accepted_start_unbound", "found")
    assert not transport._rows(tmp_path, custody.START_LOOKED_UP, sender.key) and not _marked(sender)
    transport._sweep(tmp_path, engine)
    assert custody.invocation_record(tmp_path, sender.key)["state"] == "started" and not engine.creates


@pytest.mark.parametrize("meets", ["nothing", "an older replay", "Panic", "Quit", "Panic as the read ends", "Quit after the claim",
                                   "Quit in the first look"])
def test_an_owners_reset_has_the_history_read_for_an_old_start_by_itself(tmp_path, monkeypatch, meets):
    """The maintenance child has been stopped by then. The Reset's own look asks for the read, makes it and looks afresh.
    A replay on record, a stop that comes first and one that comes as late as after the claim still leave the start to
    hold the Reset: from that moment the engine is asked for nothing more, and no read of the history is asked for.
    Where all of it had been read before, the first look is the one that claims."""
    from ouroboros import server_control, server_process
    from supervisor.state_initialization import _delegated_run_blockers

    sender = _ended(_sender(tmp_path, monkeypatch), read=meets == "Quit in the first look")
    exiting, read = threading.Event(), delegate_pending._read_replays
    monkeypatch.setattr(server_process, "_exit_signalled", exiting)

    def ends(*args):
        assert read(*args) is True
        monkeypatch.setattr(server_control, "_restart_stop_requested", True)
        return True

    if meets == "an older replay":
        _older_build(sender, monkeypatch, "before the store", _refused_again(sender)["retired"])
    elif meets == "Panic":
        monkeypatch.setattr(server_control, "_restart_stop_requested", True)
    elif meets == "Quit":
        exiting.set()
    elif meets == "Panic as the read ends":
        monkeypatch.setattr(delegate_pending, "_read_replays", ends)
    elif meets in ("Quit after the claim", "Quit in the first look"):
        sender.engine.after_issue = lambda _key: exiting.set()
    assert _delegated_run_blockers(tmp_path, cleared=False) == ([] if meets == "nothing" else ["delegated_starts_unknown:1"])
    asked = (maintenance_jobs.job(tmp_path, delegate_pending.JOB) or {}).get("replays")
    assert (asked is None, _marked(sender)) == (meets in ("Panic", "Quit"), meets == "an older replay")
    assert "owed" not in (asked or {})
    assert len(sender.engine.claim_requests) == {
        "nothing": 2, "Quit after the claim": 1, "Quit in the first look": 1}.get(meets, 0)
    assert sender.engine.settle_requests == [(sender.key, None)] * (meets == "nothing") and not _sent(sender)
    assert custody.invocation_record(tmp_path, sender.key)["state"] == ("failed_definite" if meets == "nothing" else "pending")


def test_a_stop_or_a_held_tree_leaves_the_engine_unasked_from_the_moment_it_lands(subtests, tmp_path, monkeypatch):
    """The pass's own leave and the owner's controls are asked after the lookup and once more after the claim, right before
    the decision, which nobody can take back. Under the first refusal the history is not read either."""
    from ouroboros import budget_pause, installation_stop

    sender = _ended(_sender(tmp_path, monkeypatch), read=False)
    engine, rows, tree = sender.engine, custody.custody_rows(tmp_path), read_result(tmp_path, ROOT)
    for (hook, asked), control in itertools.product([("after_lookup", 0), ("after_issue", 1)],
                                                    ["the process stops", "Pause", "Panic", "no budget"]):
        if asked and not _asked_for_history(sender):
            assert _untouched(sender, rows)[0]["reason"] == "start_history_unread" and _asked_for_history(sender)
            _read_back(sender)
        with subtests.test(f"{control} {hook}"), monkeypatch.context() as now:
            stopping = []

            def lands(*_key):
                if control == "the process stops":
                    stopping.append(True)
                elif control == "Pause":
                    seed_result(tmp_path, ROOT, {**tree, "owner_pause": {"fence_id": "f-1", "state": "paused"}})
                elif control == "Panic":
                    now.setattr(installation_stop, "installation_panic", lambda *_a, **_kw: True)
                else:
                    now.setattr(budget_pause, "_FENCED", {CHILD})

            now.setattr(engine, hook, lands)
            [held] = _untouched(sender, rows, asked=asked, observe=lambda: not stopping, replay=lambda: not stopping)
            assert (held["action"], held["reason"]) == ("invocation_retained", "engine_claim_control_held")
            assert not engine.settle_requests and _asked_for_history(sender) == bool(asked)
        seed_result(tmp_path, ROOT, tree)
        engine.pending.clear()  # the next case is issued a claim of its own
    _closed_once(sender, unsent.STARTUP)


@pytest.mark.parametrize(("run", "effort"), [(True, ""), (False, "low")], ids=["with a run", "without one yet"])
def test_a_replay_the_engine_took_after_the_miss_is_found_by_its_decision(tmp_path, monkeypatch, run, effort):
    """A miss is true only when it is read: what an older build sent again may be on its way in. The decision names that
    work, which is bound to its start as asked for then: at that time and with its row's own ``effort``, which may leave the
    level to the host. The Continue goes on waiting for it."""
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    _install_queue(tmp_path, monkeypatch)
    sender = _ended(_sender(tmp_path, monkeypatch, access="workspace_write", effort=effort))
    engine, body = sender.engine, custody.invocation_record(tmp_path, sender.key)["request"]
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, sender.key)
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["held"] and [row["invocation_id"] for row in ack["blockers"]] == [sender.key], ack
    engine.after_issue = lambda key: engine.pending[key].update(job=engine.accept(key, body, run=run))
    transport._sweep(tmp_path, engine)
    assert custody.invocation_record(tmp_path, sender.key)["state"] == "started"
    [held] = custody.open_runs(tmp_path)
    assert (held.run_id, held.invocation_id, held.window_started_at) == ("run-1" if run else "job-1", sender.key, request["ts"])
    [started] = transport._rows(tmp_path, custody.STARTED, sender.key)
    assert (held.row_effort, started["row_effort"], started["window_started_at"]) == (effort, effort, request["ts"])
    assert body["effort"] == started["effort"] == (effort or body["effort"]) and "unsent_proof" not in started
    assert not transport._rows(tmp_path, custody.START_FAILED, sender.key, definite=True) and not engine.creates
    assert recheck_held_continuations() == []


def test_only_the_open_request_the_proof_read_can_be_closed_by_it(tmp_path, monkeypatch):
    """Publication itself compares the request the proof names with the one still open."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, sender.key)
    proof = {"transport": "ConnectTimeout", "basis": unsent.STARTUP, "request_event_id": request["event_id"],
             "request_ordinal": request["custody_ordinal"]}
    closing = {"invocation_id": sender.key, "task_id": CHILD, "run_id": "", "reason": "daemon_unreachable",
               "definite": True, "unsent_proof": proof}
    for changed in ({"unsent_proof": {**proof, "request_event_id": "another"}}, {"task_id": "another"}, {"definite": False},
                    {"unsent_proof": {**proof, "request_ordinal": proof["request_ordinal"] + 1}}, {"run_id": "run-1"}):
        assert not custody.emit(tmp_path, custody.START_FAILED, {**closing, **changed}), changed
    assert custody.invocation_record(tmp_path, sender.key)["state"] == "pending"
    assert custody.emit(tmp_path, custody.START_FAILED, closing)
    assert custody.invocation_record(tmp_path, sender.key)["state"] == "failed_definite"


def test_a_start_no_answer_settles_reads_its_kept_input_once(tmp_path, monkeypatch):
    from ouroboros import artifacts

    sender = _ended(_sender(tmp_path, monkeypatch, httpx.ReadTimeout("the answer was lost")))
    read, reads = artifacts.read_actor_source_bytes, []
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", lambda *a, **k: reads.append(a) or read(*a, **k))
    rows = custody.custody_rows(tmp_path)
    for _ in range(3):
        _untouched(sender, rows)
    assert len(reads) == 1


class _Registering(_Engine):
    """An engine that has no project of the lasting folder: each start registers its own, never under an id given before,
    and it is released by its registry's own address. Its version makes that registration the start's, to release."""

    version = config.CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.projects, self.released = {}, []

    def __call__(self, request):
        path, method = request.url.path, request.method
        if path == "/v2/operations":
            return httpx.Response(200, json={"operations": [
                *super().__call__(request).json()["operations"], {"method": "GET", "path": "/v2/projects/:id/registration"},
                {"method": "POST", "path": "/v2/projects/:id/release"}]})
        if path == "/v2/projects" and method == "GET":
            return httpx.Response(200, json={"projects": [{"id": key, "root": root} for key, root in self.projects.items()]})
        if path == "/v2/projects":
            key = f"prj-{len(self.projects) + len(self.released) + 1}"
            self.projects[key] = json.loads(request.read())["root"]
            return httpx.Response(200, json={"id": key, "root": self.projects[key], "storeId": self.store, "created": True})
        if path.startswith("/v2/projects/"):
            _, _, _, project, operation = path.split("/")
            receipt = {"projectId": project, "root": self.projects[project], "storeId": self.store}
            if operation == "registration":
                return httpx.Response(200, json={**receipt, "state": "present"})
            self.released.append(project)
            del self.projects[project]
            return httpx.Response(200, json={**receipt, "state": "released"})
        return super().__call__(request)


class _Overtaken(_Engine):
    """An engine of before store identities and lookups, the only kind an explicit retry may still be sent to.
    ``meanwhile`` runs while the first create is on its way: its caller stopped waiting, and its worker lives on."""

    meanwhile = None

    def __call__(self, request):
        if self.meanwhile is not None and (request.method, request.url.path) == ("POST", "/v2/runs"):
            (failure, self.unreached), (hook, self.meanwhile) = (self.unreached, None), (self.meanwhile, None)
            hook()
            raise failure
        return super().__call__(request)


def _apart(function, *args):
    """What another turn of the same helper gets: its own thread, and nothing of this call's context."""
    answers = []
    thread = threading.Thread(target=contextvars.Context().run, args=(lambda: answers.append(function(*args)),))
    thread.start()
    thread.join(60)
    [answer] = answers
    return answer


def _overlap(root, monkeypatch, failure, *, lose=1):
    """A first create still on its way when the model retries it: that retry is accepted, its reply is lost, and only
    then does the first one learn that its own send failed."""
    helper = _helper(root, monkeypatch, failure, engine_class=_Overtaken, store="", lookup=False)
    retried = []

    def overtake():
        [request] = transport._rows(root, custody.START_REQUESTED)
        helper.engine.lose = lose
        retried.append(_apart(transport._start, helper.registry, request["invocation_id"]))

    helper.engine.meanwhile = overtake
    answer = json.loads(helper.registry.execute_result("delegate_start", ARGS).text)
    [helper.key] = {row["invocation_id"] for row in transport._rows(root, custody.START_REQUESTED)}
    return helper, answer, retried[0]


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.WriteTimeout])
def test_a_first_send_that_was_not_whole_cannot_close_the_start_its_retry_had_sent(tmp_path, monkeypatch, failure):
    """The retry's work may be running and writing: neither the first send's own proof nor a sweep may free the tree."""
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    _install_queue(tmp_path, monkeypatch)
    helper, answer, retried = _overlap(tmp_path, monkeypatch, failure("the first send was not whole"))
    key = helper.key
    assert [create[0] for create in helper.engine.creates] == [key], helper.engine.creates
    for said in (answer, retried):
        assert said["pending_invocation_id"] == key and not said.get("definitely_unrun"), said
    assert not [row for kind in (custody.START_UNSENT, custody.START_FAILED)
                for row in transport._rows(tmp_path, kind, key, definite=True)]
    for facts in (custody.invocation_record(tmp_path, key),
                  custody.invocation_record(tmp_path, key, rows=custody.custody_rows(tmp_path))):
        assert facts["state"] == "pending", facts
    write_task_result(tmp_path, CHILD, "completed", _terminal_observed=True, result="No session was started.", **helper.row)
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] and [row["invocation_id"] for row in ack["blockers"]] == [key], ack
    transport._sweep(tmp_path, helper.engine)
    assert recheck_held_continuations() == [] and len(helper.engine.creates) == 1
    assert custody.invocation_record(tmp_path, key)["state"] == "pending"
