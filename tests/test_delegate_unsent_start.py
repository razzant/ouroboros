"""Old local starts close from the answer their own ended sender was shown (``delegate_unsent_start``).

An older build kept a create that never connected as a pending start and told only its sender why. Here that build is
production code without the proof it lacked (``tag_unsent_create``): the real bootstrap or tool meets a connection
that is never made, the host shows its answer to the model, keeps that input and ends the task. Then the sweep decides.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import hashlib
import json
import os
import subprocess
import threading
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros import delegate_unsent_start as unsent
from tests import _delegated_transport_shared as transport
from tests._budget_pause_exact_helpers import _install_queue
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


def _helper(root, monkeypatch, failure=None, *, engine_class=transport.Engine, access="readonly", effort="low", attempt=1,
            **serving):
    """A running helper of an interrupted tree, frozen on a session row. Its first create meets ``failure``, by default
    a connection never made; ``boot`` is the host's own first start of its work order."""
    from ouroboros import delegate_registration_policy
    from ouroboros import subagent_bootstrap as bootstrap
    from ouroboros import subagent_runtime as runtime
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import delegate

    monkeypatch.setattr(transport, "Engine", engine_class)
    # What the process learns of this engine's registration answer must not reach the next test's engine.
    monkeypatch.setattr(delegate_registration_policy, "_CREATED_REPORTED", {})
    registry, engine = transport._delegating(root, monkeypatch, **serving)
    settings = _settings({**_session_row("saved-session", target="some-route=weak-model", effort=effort),
                          "access": access})
    monkeypatch.setattr(runtime, "runtime_subagent_settings", lambda **_: settings)
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", runtime.prepare_delegate_start_actor)
    ctx, family = registry._ctx, {"root_task_id": ROOT, "parent_task_id": ROOT}
    ctx.task_id, ctx.task_attempt, ctx.task_metadata = CHILD, attempt, dict(family)
    if access != "readonly":  # it owns a worktree, and its session works in a private copy of that
        monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(root.parent / f"copies-{root.name}"))
        own = transport._delegating_ctx(root, acting=True, task_id=CHILD)
        ctx.task_constraint, ctx.workspace_root, ctx.workspace_mode = (
            own.task_constraint, own.workspace_root, own.workspace_mode)
    _interrupted(root, ROOT)
    write_task_result(root, CHILD, "running", task_attempt=attempt, **family)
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


def _ended(sender, *views, attempt=1, **fields):
    """The helper's own executor ends it; by default its model saw the start's answer and then called once more."""
    from ouroboros.task_results import write_task_result

    later = [*sender.shown, *_turn("call-9", {"retry_of": sender.key}, _lookup_answer(sender))]
    kept = _kept(sender, *(views or (sender.shown, later)), attempt=attempt)
    write_task_result(sender.root, CHILD, "completed", **{
        "_terminal_observed": True, "result": "No session was started.", "task_attempt": attempt, **sender.row,
        "review_evidence": {"historical_author_inputs": kept}, **fields})
    return sender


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
    """One sweep closed the start with its proof, sent nothing, and the next one finds nothing to do."""
    creates = list(sender.engine.creates)
    [closed] = [outcome for outcome in transport._sweep(sender.root, sender.engine) if "invocation_id" in outcome]
    assert (closed["invocation_id"], closed["action"], closed["reason"], closed["lookup"], closed["store_id"]) == (
        sender.key, "invocation_closed", "daemon_unreachable", "not_found", sender.engine.store), closed
    *unknown, row = transport._rows(sender.root, custody.START_FAILED, sender.key)  # the older build's own came first
    [request] = transport._rows(sender.root, custody.START_REQUESTED, sender.key)
    assert unknown and not any(old["definite"] or "unsent_proof" in old for old in unknown)
    proof = row["unsent_proof"]
    assert row["definite"] is True and not row["run_id"] and proof == closed["unsent_proof"]
    assert row["occurred_at"] == request["ts"]  # its history is dated by the start, not by this pass
    assert (proof["transport"], proof["basis"], proof["request_event_id"]) == (failure, basis, request["event_id"])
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


def _untouched(sender, rows, **sweep):
    """A sweep that settles nothing: the start stays pending, no row is written and nothing is sent."""
    outcomes = transport._sweep(sender.root, sender.engine, **sweep)
    assert "invocation_closed" not in {outcome["action"] for outcome in outcomes}, outcomes
    assert custody.invocation_record(sender.root, sender.key)["state"] == "pending"
    assert custody.custody_rows(sender.root) == rows and not _sent(sender)


def test_an_old_writer_that_never_connected_closes_from_its_receipt_and_frees_the_held_continue(tmp_path, monkeypatch):
    """The reported wait: a helper with write access, its private copy and its registration made, never reached the
    engine, and its interrupted tree's Continue waits for a writer nobody can find. The words are an installed build's.
    Once the start is closed, the ordinary recheck releases that same Continue. Its row names no effort of its own, and
    the receipt says so again, although an older build's retry had put there the level its session was asked for."""
    from ouroboros.subagent_history import record_last_delegation, subagent_last_delegation
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    _install_queue(tmp_path, monkeypatch)
    sender = _sender(tmp_path, monkeypatch, engine_class=_Registering, access="workspace_write", effort="")
    start = custody.invocation_record(tmp_path, sender.key)
    assert start["request"]["access"] == "workspace_write" and start["snapshot_id"] and start["request"]["effort"]
    assert start["project_owned"] and start["project_persistent"] is False
    _ended(sender, _receipt(sender, detail=INSTALLED))
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] and [row["invocation_id"] for row in ack["blockers"]] == [sender.key], ack
    assert recheck_held_continuations() == []
    unknown = subagent_last_delegation(tmp_path)["latest_by_subagent"]["saved-session"]
    record_last_delegation(
        route=unknown["route"], requested_model=unknown["requested_model"], applied_model="", run_id=sender.key,
        selected_subagent_id="saved-session", drive_root=tmp_path, occurred_at=unknown["occurred_at"], failure_code="retried",
        invocation_id=sender.key, identity={**unknown["identity"], "effort": start["request"]["effort"]})
    retried = subagent_last_delegation(tmp_path)["latest_by_subagent"]["saved-session"]
    assert retried["failure_code"] == "retried" and retried["identity"]["effort"] == start["request"]["effort"]
    closing = _closed_once(sender, unsent.STARTUP)
    assert recheck_held_continuations() == [ack["successor_task_id"]]
    assert recheck_held_continuations() == [] and not custody.open_runs(tmp_path)
    last = subagent_last_delegation(tmp_path)["latest_by_subagent"]["saved-session"]
    assert (last["invocation_id"], last["outcome"], last["failure_code"]) == (sender.key, "not_started", "daemon_unreachable")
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
    sender = _sender(tmp_path, monkeypatch, engine_class=_Registering, access="workspace_write")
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
    sender = _sender(tmp_path, monkeypatch, engine_class=_Registering, access="workspace_write")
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


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.WriteTimeout])
def test_the_same_start_closes_itself_on_this_build_and_nothing_waits_for_it(tmp_path, monkeypatch, failure):
    """The failure proves itself at once: the helper ends unrun without a model turn, and the tree's Continue starts."""
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation

    _install_queue(tmp_path, monkeypatch)
    helper = _helper(tmp_path, monkeypatch, failure("its own failure"))
    assert helper.boot() == "" and helper.ctx._configured_startup_refusal["reason"] == "daemon_unreachable"
    [request] = transport._rows(tmp_path, custody.START_REQUESTED)
    assert custody.invocation_record(tmp_path, request["invocation_id"])["state"] == "failed_definite"
    write_task_result(tmp_path, CHILD, "failed", _terminal_observed=True, result="No session was started.", **helper.row)
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["ok"] and not ack.get("held") and not ack.get("blockers"), ack
    rows = custody.custody_rows(tmp_path)
    assert transport._sweep(tmp_path, helper.engine) == [] and custody.custody_rows(tmp_path) == rows
    assert not helper.engine.creates


def test_a_cut_start_whose_own_closing_row_is_lost_stays_unknown_and_its_continue_waits(tmp_path, monkeypatch):
    """Without that row nothing on record says that the command was never whole, and the sweep takes an ended sender's
    answer only for a connection that was never made. The start stays open with its private copy and its registration,
    its tree's Continue waits, and nothing is sent again."""
    from ouroboros import subagent_bootstrap as bootstrap
    from ouroboros import subagent_worktrees
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    _install_queue(tmp_path, monkeypatch)
    sender = _helper(tmp_path, monkeypatch, httpx.WriteTimeout("its own failure"), engine_class=_Registering,
                     access="workspace_write")
    shown = [{"role": "system", "content": "You are a helper."}, {"role": "user", "content": "Summarize the layout."}]
    emit = custody.emit
    with monkeypatch.context() as lost:
        lost.setattr(custody, "emit", lambda root, kind, row, **kw: not row.get("definite") and emit(root, kind, row, **kw))
        bootstrap.append_startup_receipt(sender.ctx, shown, sender.boot())
    _ended(_held(sender, shown))
    ack = admit_continuation(ROOT, action_nonce=NONCE)
    assert ack["held"] and [row["invocation_id"] for row in ack["blockers"]] == [sender.key], ack
    _untouched(sender, custody.custody_rows(tmp_path))
    assert recheck_held_continuations() == []
    kept = subagent_worktrees.find_execution_snapshot(custody.invocation_record(tmp_path, sender.key)["snapshot_id"])
    assert os.path.isdir(kept["path"]) and list(sender.engine.projects) == ["prj-1"] and not sender.engine.released


@pytest.mark.parametrize("failure", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError])
@pytest.mark.parametrize("called", [None, ("delegate_start", ARGS)], ids=["bootstrap", "its model"])
def test_an_old_start_that_failed_after_its_connection_stays_unknown(tmp_path, monkeypatch, failure, called):
    sender = _ended(_sender(tmp_path, monkeypatch, failure("the connection failed under the request"), called=called))
    _untouched(sender, custody.custody_rows(tmp_path))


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

    sender = _replaced(tmp_path, monkeypatch, {"access": "readonly"}, engine_class=_Registering, access="workspace_write")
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


def test_an_old_start_with_a_credit_approval_closes_by_its_proof_alone(tmp_path, monkeypatch):
    """Without the proof its key is only looked up, as before; with it the approval it froze goes nowhere."""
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


def test_a_second_request_on_record_leaves_the_start_to_its_run(tmp_path, monkeypatch):
    """The sender speaks for its own create alone: whatever it met, the replay's run may be at work."""
    sender = _ended(_sender(tmp_path, monkeypatch))
    assert _requested_again(sender)
    prove, read = unsent._proof, []
    monkeypatch.setattr(unsent, "_proof", lambda *args: read.append(args) or prove(*args))
    rows = custody.custody_rows(tmp_path)
    _untouched(sender, rows)
    assert not read and custody.invocation_record(tmp_path, sender.key, rows=rows)["state"] == "pending"


@pytest.mark.parametrize("between", ["a run", "a decision", "another closing", "a replay"])
def test_what_commits_between_the_proof_and_its_row_wins(tmp_path, monkeypatch, between):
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
        assert proofs[-1] and commit(proofs[-1])
        return proofs[-1]

    monkeypatch.setattr(unsent, "_proof", raced)
    outcomes = transport._sweep(tmp_path, sender.engine)
    assert len(proofs) == 1 and "invocation_closed" not in {outcome["action"] for outcome in outcomes}
    closings = transport._rows(tmp_path, custody.START_FAILED, sender.key, definite=True)
    record = custody.invocation_record(tmp_path, sender.key)
    assert ([row["reason"] for row in closings], record["state"], bool(record.get("resume_decisions"))) == {
        "a run": ([], "started", False), "a decision": ([], "pending", True), "a replay": ([], "pending", False),
        "another closing": (["first"], "failed_definite", False)}[between]
    assert not sender.engine.creates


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

    sender = _ended(_sender(tmp_path, monkeypatch, httpx.WriteTimeout("the connection failed under the request")))
    read, reads = artifacts.read_actor_source_bytes, []
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", lambda *a, **k: reads.append(a) or read(*a, **k))
    rows = custody.custody_rows(tmp_path)
    for _ in range(3):
        _untouched(sender, rows)
    assert len(reads) == 1


class _Registering(transport.Engine):
    """An engine that lets a session write and has no project of its folder: each start registers its own, never under
    an id given before, and it is released by its registry's own address."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.projects, self.released = {}, []

    def __call__(self, request):
        path, method = request.url.path, request.method
        if path == "/v2/handshake":  # of a version that accepts a writable session's delegated marker
            return httpx.Response(200, json={
                "protocolMajor": transport.CLAUDEXOR_PROTOCOL_MAJOR, "compatible": True,
                "engine": {"version": transport.CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION}, **self._named(request)})
        if path == "/v2/operations":
            return httpx.Response(200, json={"operations": [
                *transport.LOOKUPS, {"method": "GET", "path": "/v2/projects/:id/registration"},
                {"method": "POST", "path": "/v2/projects/:id/release"}]})
        if path == "/v2/agent-capabilities":
            return httpx.Response(200, json={"harnesses": [{"id": "some-route", "enabled": True, "status": self.health,
                                                            "accessProfilesSupported": ["readonly", "workspace_write"]}]})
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


def test_the_registration_a_start_made_is_released_only_once_the_start_is_closed(tmp_path, monkeypatch):
    sender = _ended(_sender(tmp_path, monkeypatch, engine_class=_Registering))
    ended, rows = read_result(tmp_path, CHILD), custody.custody_rows(tmp_path)
    seed_result(tmp_path, CHILD, {**ended, "review_evidence": {}})
    _untouched(sender, rows)
    assert list(sender.engine.projects) == ["prj-1"] and not sender.engine.released
    seed_result(tmp_path, CHILD, ended)
    assert _closed_once(sender, unsent.STARTUP)["project_id"] == "prj-1"
    assert sender.engine.released == ["prj-1"] and not current.owed_registrations(tmp_path)


class _Overtaken(transport.Engine):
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
