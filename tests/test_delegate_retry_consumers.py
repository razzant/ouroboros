"""A confirmed retry receives settled work without inheriting live control."""

from __future__ import annotations

import json

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.utils import utc_now_iso
from tests._shared import write_queue_document




@pytest.fixture(autouse=True)
def isolated_retry_state(monkeypatch):
    from ouroboros.tools import delegate

    memo = {}
    monkeypatch.setattr(custody, "_CUSTODY", memo)
    monkeypatch.setattr(delegate, "_CUSTODY", memo)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")


def retry_context(tmp_path, monkeypatch, *, chain=("retry-a", "retry-b"), split=False,
                  fixed_ownership_clock=False):
    """Durable host retry mirrors and the supervisor's current execution census."""
    data, repo, target = (tmp_path / name for name in ("data", "repo", "target"))
    for path in (data, repo, target):
        path.mkdir(exist_ok=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snapshots"))
    for index, task_id in enumerate(chain):
        fields = {"root_task_id": chain[0], "parent_task_id": "", "delegation_role": "root"}
        if index:
            fields.update(supersedes_task_id=chain[index - 1],
                          original_task_id=chain[index - 1], timeout_retry_from=chain[index - 1])
        if index + 1 < len(chain):
            fields.update(superseded_by=chain[index + 1], retry_task_id=chain[index + 1])
        write_task_result(data, task_id, "running" if index + 1 == len(chain) else "interrupted",
                          reason_code="idle_timeout" if index + 1 < len(chain) else "", **fields)
    drive = tmp_path / "child-drive" if split else data
    drive.mkdir(exist_ok=True)
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id=chain[-1],
                      workspace_root=target, workspace_mode="external")
    ctx.budget_drive_root = data
    ctx.task_metadata = {"root_task_id": chain[0], "parent_task_id": "", "delegation_role": "root"}
    queue_snapshot(ctx, [chain[-1]])
    if fixed_ownership_clock:
        from types import SimpleNamespace
        from ouroboros import task_status

        # No supervisor refreshes this synthetic queue during capture or EOF
        # reads. Only these consumers opt in; stale-authority tests stay real.
        clock = task_status.time
        now = clock.time()
        monkeypatch.setattr(task_status, "time", SimpleNamespace(
            time=lambda: now, monotonic=clock.monotonic, sleep=clock.sleep))
    return ctx


def queue_snapshot(ctx, active, *, ts=None):
    data = custody.custody_root(ctx)
    rows = [{"id": task_id, "task": {
        **(load_task_result(data, task_id) or {}), "id": task_id, "type": "task",
    }} for task_id in active]
    path = data / "state" / "queue_snapshot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_queue_document(path, {"schema_version": 1, "ts": ts or utc_now_iso(),
                                "running": rows, "pending": []})
    return path


def durable_run(ctx, *, owner="retry-a", run_id="run-retry", state="succeeded", **fields):
    data = custody.custody_root(ctx)
    fields.setdefault("access", "readonly")
    entry = custody.RunCustody(run_id=run_id, task_id=owner, route_id="test-route",
                              model="test-model", ledger_root=str(data),
                              root_task_id=ctx.task_metadata["root_task_id"],
                              target_root=str(ctx.workspace_root), **fields)
    assert custody.record_started(data, entry)
    if state is not None:
        assert custody.emit(data, custody.SETTLED, {
            "run_id": run_id, "task_id": owner, "state": state,
            "cost_usd": 0.25, "cost_final": True, "spend_disclosed": True,
        })
    custody._CUSTODY.clear()
    return custody.replay(data)[run_id]


def call(ctx, tool, **arguments):
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    return registry.execute_result(tool, arguments)


class TerminalGateway:
    engine_version = "99.0.0"

    def __init__(self, *, state="succeeded", output="completed work", effective_access="readonly"):
        self.state, self.output, self.effective_access = state, output, effective_access
        self.reads = []

    def get_run(self, run_id, **_kwargs):
        self.reads.append(run_id)
        return {"lastSeq": 9, "primaryOutput": self.output, "summary": {
            "state": self.state, "spendUsd": 0.25, "effectiveAccess": self.effective_access,
        }}

    def close(self):
        pass

    def cancel_run(self, *_args, **_kwargs):
        raise AssertionError("a retry result reader must never cancel its predecessor's run")

    def remove_project(self, *_args, **_kwargs):
        raise AssertionError("a retry result reader must never retire the predecessor's project")


def bind_gateway(monkeypatch, gateway):
    from ouroboros import claudexor_daemon
    from ouroboros.gateways import claudexor

    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: gateway)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda: gateway)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: gateway)


def test_retry_returns_standard_refusal_if_final_delivery_is_not_current(tmp_path, monkeypatch):
    from ouroboros.tools import delegate_terminal_evidence as terminal

    ctx = retry_context(tmp_path, monkeypatch)
    held = durable_run(ctx)
    mock_delivery_decisions = iter((custody.OWNED, custody.FOREIGN))
    monkeypatch.setattr(terminal, "retained_terminal_result", lambda *_a, **_k: None)
    monkeypatch.setattr(terminal, "_retry_delivery_status", lambda *_a: next(mock_delivery_decisions))
    monkeypatch.setattr(terminal, "collect_and_deliver_terminal",
                        lambda *_a, **_k: {"status": "terminal", "primary_output": "sample text"})
    result = terminal.retry_terminal_result(ctx, held.run_id, gateway=TerminalGateway())
    assert "run_not_owned" in result.text and "sample text" not in result.text


@pytest.mark.parametrize(("owner", "chain", "state"), [
    pytest.param("retry-a", ("retry-a", "retry-b"), "succeeded", id='retry-a-chain0-succeeded'),
    pytest.param("retry-a", ("retry-a", "retry-b", "retry-c"), "cancelled", id='retry-a-chain1-cancelled'),
    pytest.param("retry-b", ("retry-a", "retry-b", "retry-c"), "failed", id='retry-b-chain2-failed'),
])
def test_registered_wait_retrieves_completed_ancestor_without_changing_starter(
    tmp_path, monkeypatch, state, owner, chain,
):
    ctx = retry_context(tmp_path, monkeypatch, chain=chain)
    held = durable_run(ctx, owner=owner, state=state)
    bind_gateway(monkeypatch, TerminalGateway(state=state))
    result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert result.status == "ok", result.text
    payload = json.loads(result.text)
    assert payload["status"] == "terminal" and payload["state"] == state
    assert payload["primary_output"] == "completed work"
    status, replayed = custody.lookup(custody.custody_root(ctx), ctx.task_id, held.run_id)
    assert status == custody.FOREIGN and replayed.task_id == owner
    assert load_task_result(custody.custody_root(ctx), owner)["status"] == "interrupted"
    rows = list(custody._iter_rows(custody.event_log_path(custody.custody_root(ctx))))
    assert len([row for row in rows if row["type"] == custody.SETTLED]) == 1


def test_successor_wait_does_not_enter_live_containment_or_settlement(tmp_path, monkeypatch):
    from ouroboros.tools import delegate

    ctx = retry_context(tmp_path, monkeypatch)
    held = durable_run(ctx)
    bind_gateway(monkeypatch, TerminalGateway(effective_access="full"))

    def unexpected(*_args, **_kwargs):
        raise AssertionError("terminal result authority cannot enter live run management")

    monkeypatch.setattr(delegate, "_halt_breached_run", unexpected)
    monkeypatch.setattr(custody, "settle_run", unexpected)
    result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert result.status == "ok", result.text
    assert json.loads(result.text)["state"] == "succeeded"


@pytest.mark.parametrize("case", [
    "cycle", "old_execution_live",
    "malformed_parallel_attempt", "snapshot_missing", "snapshot_stale",
])
def test_registered_wait_refuses_unproven_successor_without_touching_gateway(
    tmp_path, monkeypatch, case,
):
    ctx = retry_context(tmp_path, monkeypatch)
    data = custody.custody_root(ctx)
    fields = {"source": "review_substrate", "review_slot_id": "slot-a"} if case == "review_owned" else {}
    state = None if case in {"leaf_live", "closed_absent", "stale_custody_memo"} else "succeeded"
    held = durable_run(ctx, state=state, **fields)
    if case == "closed_absent":
        assert custody.emit(data, custody.CLOSED_ABSENT, {"run_id": held.run_id, "task_id": held.task_id})
    elif case == "stale_custody_memo":
        held.settled, held.terminal_state = True, "succeeded"
        custody._CUSTODY[held.run_id] = held
    elif case in {"common_root", "narrative"}:
        write_task_result(data, "retry-a", "interrupted", superseded_by="", retry_task_id="")
        write_task_result(data, "retry-b", "running", original_task_id="", timeout_retry_from="",
                          supersedes_task_id="", predecessor_task_id="retry-a" if case == "narrative" else "")
    elif case == "one_sided":
        write_task_result(data, "retry-a", "interrupted", superseded_by="", retry_task_id="")
    elif case == "wrong_root":
        write_task_result(data, "retry-b", "running", root_task_id="different-root")
    elif case == "cycle":
        write_task_result(data, "retry-a", "interrupted", original_task_id="retry-b",
                          supersedes_task_id="retry-b", timeout_retry_from="retry-b")
        write_task_result(data, "retry-b", "running", superseded_by="retry-a", retry_task_id="retry-a")
    elif case == "old_execution_live":
        queue_snapshot(ctx, ["retry-a", "retry-b"])
    elif case in {"parallel_attempt", "malformed_parallel_attempt"}:
        write_task_result(data, "retry-other", "running", root_task_id="retry-a",
                          parent_task_id="", delegation_role="root",
                          original_task_id="retry-a",
                          timeout_retry_from="retry-a" if case == "parallel_attempt" else "")
        queue_snapshot(ctx, ["retry-b", "retry-other"])
    elif case == "snapshot_stale":
        queue_snapshot(ctx, ["retry-b"], ts="2000-01-01T00:00:00+00:00")
    elif case == "snapshot_missing":
        (data / "state" / "queue_snapshot.json").unlink()
    elif case == "stale_successor":
        write_task_result(data, "retry-b", "interrupted", superseded_by="retry-c", retry_task_id="retry-c")
        write_task_result(data, "retry-c", "running", root_task_id="retry-a",
                          parent_task_id="", delegation_role="root",
                          original_task_id="retry-b", timeout_retry_from="retry-b", supersedes_task_id="retry-b")
        queue_snapshot(ctx, ["retry-c"])
    gateway = TerminalGateway()
    bind_gateway(monkeypatch, gateway)
    result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert result.status == "error", result.text
    refusal = json.loads(result.text)
    if case in {"snapshot_missing", "snapshot_stale"}:
        assert refusal["reason"] == "run_ownership_unknown"
        assert refusal["hint"] == f"Retry the same delegate_wait(run_id={held.run_id!r})."
    else:
        assert refusal["reason"] == "run_not_owned"
        assert "hint" not in refusal
    assert gateway.reads == []


@pytest.mark.parametrize("missing_retry_row", [False, True], ids=["retry-status", "base-fallback"])
def test_registered_wait_preserves_unknown_on_first_retry_authority_check(
    tmp_path, monkeypatch, missing_retry_row,
):
    from ouroboros import delegate_custody_current as current
    from ouroboros.store import StoreError

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    held = durable_run(ctx)
    gateway = TerminalGateway()
    bind_gateway(monkeypatch, gateway)
    read_run = current.run
    read_calls = []

    def failing_run(drive, run_id):
        read_calls.append(run_id)
        if len(read_calls) == 1:
            # The outer run_wait must see the foreign durable row before
            # retry_terminal_result can check this reader's retry authority.
            return read_run(drive, run_id)
        if len(read_calls) == 2 and missing_retry_row:
            return None  # Only a readable miss permits the base fallback to try its own lookup.
        raise StoreError("synthetic custody store outage")

    with monkeypatch.context() as fault:
        fault.setattr(current, "run", failing_run)
        result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert read_calls == [held.run_id] * (3 if missing_retry_row else 2)
    assert result.status == "error", result.text
    refusal = json.loads(result.text)
    assert refusal["reason"] == "run_ownership_unknown"
    assert refusal["hint"] == f"Retry the same delegate_wait(run_id={held.run_id!r})."
    assert gateway.reads == []


def test_retry_custody_probe_busy_once_does_not_fall_back(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_current as current, store

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    held = durable_run(ctx)
    engine = TerminalGateway()
    bind_gateway(monkeypatch, engine)
    probe, run = current.unreadable, current.run
    reads, probe_faults = [], []

    def read_row(root, run_id):
        reads.append(run_id)
        return run(root, run_id)

    def unavailable(*_args, **_kwargs):
        probe_faults.append(True)
        raise store.StoreBusy("synthetic contention confined to the custody probe", reason="contention")

    def probe_once(root):
        if probe_faults:
            return probe(root)
        assert reads == [held.run_id]  # the initial run_wait keyed lookup succeeded
        with monkeypatch.context() as fault:
            fault.setattr(store, "open_store", unavailable)
            return probe(root)

    monkeypatch.setattr(current, "unreadable", probe_once)
    monkeypatch.setattr(current, "run", read_row)
    result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert result.status == "error", result.text
    refusal = json.loads(result.text)
    assert refusal["reason"] == "run_ownership_unknown", result.text
    assert refusal["hint"] == f"Retry the same delegate_wait(run_id={held.run_id!r})."
    assert probe_faults == [True] and reads == [held.run_id] and engine.reads == []
    assert engine.output not in result.text
    again = call(ctx, "delegate_wait", run_id=held.run_id)
    assert again.status == "ok", again.text
    assert json.loads(again.text)["primary_output"] == engine.output
    assert engine.reads == [held.run_id]


@pytest.mark.parametrize(("tool", "options", "state"), [
    pytest.param("delegate_cancel", {"reason": "finished"}, None, id='delegate_cancel-options0-None'),
    pytest.param("delegate_answer", {"interaction_id": "question-one", "answers": [{"question_id": "q", "free_text": "yes"}]}, "succeeded", id='delegate_answer-options1-succeeded'),
])
def test_retry_never_inherits_cancel_or_answer(tmp_path, monkeypatch, tool, options, state):
    ctx = retry_context(tmp_path, monkeypatch)
    held = durable_run(ctx, state=state)
    gateway = TerminalGateway()
    bind_gateway(monkeypatch, gateway)
    result = call(ctx, tool, run_id=held.run_id, **options)
    assert result.status == "error", result.text
    assert json.loads(result.text)["reason"] == "run_not_owned"
    assert gateway.reads == []


@pytest.mark.parametrize("state", [None, "succeeded"])
def test_retry_can_message_a_live_same_tree_run_but_not_a_settled_one(tmp_path, monkeypatch, state):
    from tests.test_delegate_message import _Stub, _row

    ctx = retry_context(tmp_path, monkeypatch)
    held = durable_run(ctx, state=state)
    gateway = _Stub(result={"accepted": True, "outcome": "accepted"}, harnesses=[_row("test-route")])
    bind_gateway(monkeypatch, gateway)
    result = call(ctx, "delegate_message", run_id=held.run_id, text="continue")
    payload = json.loads(result.text)
    if state is None:
        assert result.status == "ok", result.text
        assert payload["status"] == "accepted" and payload["accepted"] is True
        assert len(gateway.posts) == 1 and gateway.posts[0]["run_id"] == held.run_id
        assert custody.lookup(custody.custody_root(ctx), ctx.task_id, held.run_id)[0] == custody.FOREIGN
    else:
        assert result.status == "error" and payload["reason"] == "run_settled"
        assert gateway.reads == gateway.posts == []


def test_terminal_result_read_refuses_a_now_live_engine_without_live_effects(tmp_path, monkeypatch):
    ctx = retry_context(tmp_path, monkeypatch)
    held = durable_run(ctx)
    gateway = TerminalGateway(state="running")
    bind_gateway(monkeypatch, gateway)
    result = call(ctx, "delegate_wait", run_id=held.run_id,
                  checkpoint_after_sec=1, checkpoint_reason="bound this contradictory-engine fixture")
    assert result.status == "error", result.text
    assert json.loads(result.text)["status"] == "refused"
    assert gateway.reads == [held.run_id]


@pytest.mark.parametrize(("disposed", "split"), [(False, False), (True, True)])
def test_successor_reads_canonical_capture_before_and_after_disposition(
    tmp_path, monkeypatch, split, disposed,
):
    # B is neither C's root nor its parent in the ordinary file-read lineage.
    ctx = retry_context(tmp_path, monkeypatch, chain=("retry-a", "retry-b", "retry-c"), split=split)
    held = durable_run(ctx, owner="retry-b", snapshot_id="capture-one",
                       execution_root=str(tmp_path / "snapshot"))
    data = custody.custody_root(ctx)
    capture = custody.delegated_capture_dir(data, held.task_id, held.snapshot_id)
    capture.mkdir(parents=True)
    patch = capture / "workspace.patch"
    patch.write_text("--- a/result.txt\n+++ b/result.txt\n@@ -1 +1 @@\n-old\n+retained work\n", encoding="utf-8")
    manifest = capture / "workspace_patch.json"
    manifest.write_text(json.dumps({"status": "ready_with_changes"}), encoding="utf-8")
    assert custody.record_patch_captured(data, held, status="ready_with_changes")
    if disposed:
        assert custody.record_patch_disposed(data, held, disposition="rejected", disposed_by_task_id=ctx.task_id)
    custody._CUSTODY.clear()
    bind_gateway(monkeypatch, TerminalGateway())
    waited = call(ctx, "delegate_wait", run_id=held.run_id)
    assert waited.status == "ok", waited.text
    references = json.loads(waited.text)["workspace_capture"]
    result = call(ctx, "read_file", **references["patch_read"])
    assert result.status == "ok" and "retained work" in result.text, result.text
    manifest_read = call(ctx, "read_file", **references["manifest_read"])
    assert manifest_read.status == "ok" and "ready_with_changes" in manifest_read.text
    private = capture.parent.parent / "private-notes.txt"
    private.write_text("unrelated owner notes", encoding="utf-8")
    refused = call(ctx, "read_file", root="artifact_store", path=str(private))
    assert "unrelated owner notes" not in refused.text
    assert refused.status == "error", refused.text


@pytest.mark.parametrize("surface", ["read_run", "delegate_wait"])
@pytest.mark.parametrize("write_failure", [None, "no_artifact", "spill_refused", "spill_raised", "first_attempt_refused"])
def test_a_confirmed_retry_takes_an_owed_earlier_answer_from_the_run_engine_once(tmp_path, monkeypatch, surface, write_failure):
    """A confirmed retry reads its predecessor's finished run through the same retained reader (``retry_terminal_result``
    behind ``_read_run``, or the registered ``delegate_wait``): an earlier answer the predecessor's collection could not
    read for now is taken from the run's own engine, attached only, and shown with the whole final. Nothing is started
    or handed over: the starter keeps the run, and a second read takes nothing."""
    from ouroboros import delegate_collection as body
    from ouroboros import usage_accounting
    from ouroboros.delegate_capture_attempt import output_owed
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_output import retain_terminal_bytes
    from ouroboros.tools import delegate
    from tests._terminal_answer_pair import PairEngine, detail, opted, transient

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    held = durable_run(ctx, state=None)
    data = custody.custody_root(ctx)
    observed = detail("14 tests passed", run=held.run_id, seq=19)
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19, "truncated": False}
    engine = PairEngine(opted(observed, earlier), read_error=transient())
    engine.close = lambda: None
    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *args, **kwargs: None)
    with monkeypatch.context() as first:
        if write_failure == "first_attempt_refused":
            emit = custody.emit
            first.setattr(custody, "emit", lambda root, kind, facts, **kwargs: (
                False if kind == custody.COLLECTION_ATTEMPTED else emit(root, kind, facts, **kwargs)))
        body.collect_terminal(data, held.run_id, detail=observed, gateway=engine)  # predecessor's own collection
    custody._CUSTODY.clear()  # the successor must recover from published bytes
    initial = run(data, held.run_id)
    assert initial.output_complete and not output_owed(initial)
    if write_failure == "first_attempt_refused":
        assert not initial.collection_attempt
    saved = body.retained_payload(data, initial)
    assert saved["primary_output"]["text"] == observed["primaryOutput"]["text"]
    assert body.earlier_answer_owed(initial, saved)
    engine.read_error = None
    engine.calls.clear()
    bind_gateway(monkeypatch, engine)

    def read():
        if surface == "delegate_wait":
            result = call(ctx, "delegate_wait", run_id=held.run_id)
            assert result.status == "ok", result.text
            return json.loads(result.text)
        payload = json.loads(delegate._read_run(ctx, held.run_id))
        assert payload["owner_task_id"] == "retry-a" and payload["terminal_result_only"]
        return payload

    if write_failure in {"no_artifact", "spill_refused", "spill_raised"}:
        prior = run(data, held.run_id)
        emit = custody.emit

        def emit_or_fail(root, event, facts, **kwargs):
            if event == custody.OUTPUT_SPILLED and facts["sha256"] != prior.output_sha:
                if write_failure == "spill_raised":
                    raise PermissionError("temporary access failure publishing pair")
                return False
            return emit(root, event, facts, **kwargs)

        with monkeypatch.context() as failed:
            if write_failure == "no_artifact":
                def retain_or_fail(root, task, run_id, text, raw):
                    return None if '"earlierAssistantOutput"' in text else retain_terminal_bytes(root, task, run_id, text, raw)

                failed.setattr("ouroboros.delegate_output.retain_terminal_bytes", retain_or_fail)
            else:
                failed.setattr(custody, "emit", emit_or_fail)
            stalled = read()
        assert stalled["primary_output"]["text"] == observed["primaryOutput"]["text"]
        assert "earlierAssistantOutput" not in stalled["primary_output"]
        still = run(data, held.run_id)
        assert still.output_sha == prior.output_sha and still.output_complete
        assert body.earlier_answer_owed(still, body.retained_payload(data, still))
        assert [call_[0] for call_ in engine.calls] == ["catalog", "get_earlier"]
        engine.calls.clear()
        # A different background generation must not take the explicit reader's debt.
        body.collect_terminal(data, held.run_id, gateway=engine, background=True, generation="new-body")
        assert not engine.calls

    payload = read()
    assert payload["primary_output"] == {**observed["primaryOutput"], "earlierAssistantOutput": earlier}
    settled = run(data, held.run_id)
    assert not body.earlier_answer_owed(settled, body.retained_payload(data, settled))
    spills = [row for row in custody.custody_rows(data)
              if row["type"] == custody.OUTPUT_SPILLED and row["sha256"] == settled.output_sha]
    assert [row["source"]["task_id"] for row in spills] == [ctx.task_id]
    assert [call_[0] for call_ in engine.calls] == ["catalog", "get_earlier"]
    again = json.loads(delegate._read_run(ctx, held.run_id))
    assert again["primary_output"] == payload["primary_output"]
    assert [call_[0] for call_ in engine.calls] == ["catalog", "get_earlier"], "a taken answer is not retaken"
    status, replayed = custody.lookup(data, ctx.task_id, held.run_id)
    assert status == custody.FOREIGN and replayed.task_id == "retry-a"


@pytest.mark.parametrize("changed", ["unchanged", "during-engine-read", "after-collection", "transient", "store-busy",
                                      "store-busy-then-foreign"])
def test_a_retry_whose_authority_changed_during_the_read_receives_nothing(tmp_path, monkeypatch, changed):
    """Before staging, divert to the starter; after staging, only withhold delivery."""
    from ouroboros import delegate_collection as body
    from ouroboros import usage_accounting
    from ouroboros.store import StoreBusy
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_result
    from tests._terminal_answer_pair import PairEngine, detail, opted, permanent, transient

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    held = durable_run(ctx, state=None)
    data = custody.custody_root(ctx)
    observed = detail("14 tests passed", run=held.run_id, seq=19)
    earlier = {"path": "final/earlier-assistant-output.md", "text": "The latch can fail.", "bytes": 19, "truncated": False}
    engine = PairEngine(opted(observed, earlier), read_error=transient())
    engine.close = lambda: None
    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *args, **kwargs: None)
    body.collect_terminal(data, held.run_id, detail=observed, gateway=engine)  # the earlier answer stays owed
    custody._CUSTODY.clear()
    engine.read_error, engine.calls[:] = None, []
    bind_gateway(monkeypatch, engine)
    prior_rows = len(custody.custody_rows(data))
    if changed in {"during-engine-read", "transient"}:
        read = engine.get_run_with_earlier_output

        def read_after_queue_changes(*args, **kwargs):
            queue_snapshot(ctx, [])
            return read(*args, **kwargs)

        monkeypatch.setattr(engine, "get_run_with_earlier_output", read_after_queue_changes)
    elif changed in {"store-busy", "store-busy-then-foreign"}:
        read = engine.get_run_with_earlier_output
        run = body.current.run

        def fail_staging_check(root, run_id):
            assert run_id == held.run_id
            monkeypatch.setattr(body.current, "run", run)  # fail only the post-fetch check, not the next reader
            raise StoreBusy("injected: could not check the recipient after reading output", reason="contention")

        def read_before_busy_check(*args, **kwargs):
            pair = read(*args, **kwargs)
            engine.read_error = permanent("the reclaimed earlier output")
            monkeypatch.setattr(body.current, "run", fail_staging_check)
            return pair

        monkeypatch.setattr(engine, "get_run_with_earlier_output", read_before_busy_check)
    if changed in {"after-collection", "transient", "store-busy-then-foreign"}:
        collect = body.collect_terminal

        def collect_before_queue_changes(*args, **kwargs):
            result = collect(*args, **kwargs)
            queue_snapshot(ctx, [ctx.task_id] if changed == "transient" else [])
            return result

        monkeypatch.setattr(body, "collect_terminal", collect_before_queue_changes)
    if changed in {"during-engine-read", "store-busy", "store-busy-then-foreign"}:
        result = call(ctx, "delegate_wait", run_id=held.run_id)
        assert result.status == "error", result.text
        refusal = json.loads(result.text)
        if changed == "store-busy":
            assert refusal["reason"] == "run_ownership_unknown", result.text
            assert refusal["hint"] == f"Retry the same delegate_wait(run_id={held.run_id!r})."
        else:
            assert refusal["reason"] == "run_not_owned", result.text
            assert "Retry result authority changed." in result.text
            assert "hint" not in refusal
        assert earlier["text"] not in result.text
        payload = None
    else:
        payload = retained_terminal_result(ctx, held.run_id, retry_money=True)
    assert [call_[0] for call_ in engine.calls] == ["catalog", "get_earlier"]
    fresh = custody.replay(data)[held.run_id]
    assert fresh.task_id == held.task_id
    shelf = held.task_id if changed in {"during-engine-read", "transient", "store-busy",
                                         "store-busy-then-foreign"} else ctx.task_id
    spills = [row for row in custody.custody_rows(data)[prior_rows:] if row["type"] == custody.OUTPUT_SPILLED]
    assert [row["source"]["task_id"] for row in spills] == [shelf]
    assert fresh.output_source["task_id"] == shelf
    expected = {**observed["primaryOutput"], "earlierAssistantOutput": earlier}
    assert body.retained_payload(data, fresh)["primary_output"] == expected
    if changed == "unchanged":
        assert payload["primary_output"] == expected
    else:
        assert payload is None
    if changed in {"transient", "store-busy"}:
        baseline = len(custody.custody_rows(data))
        again = call(ctx, "delegate_wait", run_id=held.run_id)
        assert again.status == "ok", again.text
        assert json.loads(again.text)["primary_output"] == expected
        assert [row["source"]["task_id"] for row in custody.custody_rows(data)[baseline:]
                if row["type"] == custody.OUTPUT_SPILLED] == [ctx.task_id]
        assert [call_[0] for call_ in engine.calls] == ["catalog", "get_earlier"]


@pytest.mark.parametrize("failure", ["run-read", "custody-probe", "chain-store", "chain-oserror", "stale-queue",
                                     "invalid-chain"])
def test_registered_wait_reports_unknown_authority_after_terminal_engine_read(tmp_path, monkeypatch, failure):
    from ouroboros import delegate_custody_current as current, store, task_results
    from ouroboros.store import StoreBusy

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    held = durable_run(ctx)
    engine = TerminalGateway()
    bind_gateway(monkeypatch, engine)
    read = engine.get_run
    fault = {
        "run-read": (current, "run"),
        "custody-probe": (store, "open_store"),  # unreadable() catches StoreBusy and returns True
        "chain-store": (task_results, "load_task_result"),
        "chain-oserror": (task_results, "load_task_result"),
        "invalid-chain": (task_results, "load_task_result"),
    }
    injected = []

    def read_then_busy(*args, **kwargs):
        answer = read(*args, **kwargs)
        if injected:
            return answer
        if failure == "stale-queue":
            queue_snapshot(ctx, [ctx.task_id], ts="2000-01-01T00:00:00+00:00")
            injected.append(failure)
            return answer
        module, name = fault[failure]
        original = getattr(module, name)

        def unavailable(*args, **kwargs):
            if module is task_results:
                assert kwargs.get("strict") and args[1] == held.task_id
            injected.append(failure)
            monkeypatch.setattr(module, name, original)
            if failure == "chain-oserror":
                raise OSError("injected: unreadable retry-chain record")
            if failure == "invalid-chain":
                raise ValueError("injected: retry-chain record does not bind")
            raise StoreBusy("injected: authority check after get_run", reason="contention")

        monkeypatch.setattr(module, name, unavailable)
        return answer

    monkeypatch.setattr(engine, "get_run", read_then_busy)
    result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert result.status == "error", result.text
    refusal = json.loads(result.text)
    assert injected == [failure]
    assert engine.output not in result.text
    assert engine.reads == [held.run_id]
    if failure == "invalid-chain":
        assert refusal["reason"] == "run_not_owned", result.text
        assert "hint" not in refusal
    else:
        assert refusal["reason"] == "run_ownership_unknown", result.text
        assert refusal["hint"] == f"Retry the same delegate_wait(run_id={held.run_id!r})."
    if failure == "stale-queue":
        queue_snapshot(ctx, [ctx.task_id])
    again = call(ctx, "delegate_wait", run_id=held.run_id)
    assert again.status == "ok", again.text
    assert json.loads(again.text)["primary_output"] == engine.output


@pytest.mark.parametrize("phase", [
    "before-retained", "after-collection", "after-gap",
    "collector-retained", "collector-engine", "collector-gap",
])
@pytest.mark.parametrize("error_type", ["store-busy", "oserror"])
def test_retry_recovers_from_a_busy_direct_custody_read(tmp_path, monkeypatch, phase, error_type):
    from ouroboros import delegate_collection as body, delegate_custody_current as current, execution_domain
    from ouroboros.store import StoreBusy
    from ouroboros.tools import delegate_terminal_evidence as terminal
    from tests._terminal_answer_pair import PairEngine, detail, meta, opted, permanent, transient

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    data = custody.custody_root(ctx)
    earlier = meta("final/earlier-assistant-output.md", "The synthetic latch can fail.")
    run = current.run
    armed = False
    reads = []

    def fail_one_read(root, run_id):
        nonlocal armed
        if armed:
            assert root == data and run_id == held.run_id
            armed = False
            reads.append(run_id)
            if error_type == "oserror":
                raise OSError("injected custody row read failure")
            raise StoreBusy("injected custody row read contention", reason="contention")
        return run(root, run_id)

    peer_gap = phase in ("after-gap", "collector-gap")
    collector_read = phase.startswith("collector-")
    if peer_gap:
        held = durable_run(ctx, engine_ref={"kind": "peer", "place_id": "test-place", "link_id": "test-link"})
        expected = "observed synthetic answer"
        assert body.observe_run(data, held, TerminalGateway(output=expected).get_run(held.run_id))
        assert not run(data, held.run_id).output_source

        def offline(*_args, **_kwargs):
            nonlocal armed
            armed = not collector_read and not reads
            raise transient("the synthetic peer")

        monkeypatch.setattr(execution_domain, "run_gateway", offline)
    else:
        held = durable_run(ctx, state=None)
        observed = detail(run=held.run_id)
        expected = {**observed["primaryOutput"], "earlierAssistantOutput": earlier}
        engine = PairEngine(opted(observed, earlier), read_error=None if phase == "before-retained" else transient())
        engine.close = lambda: None
        if phase == "collector-engine":
            assert body.observe_run(data, held, observed)
            engine.engine_version = "99.0.0"
            engine.get_run = lambda *_args, **_kwargs: observed
        else:
            body.collect_terminal(data, held.run_id, detail=observed, gateway=engine)
        custody._CUSTODY.clear()
        engine.read_error, engine.calls[:] = None, []
        bind_gateway(monkeypatch, engine)
        if phase == "before-retained":
            retained = terminal.retained_terminal_result

            def retained_after_arming(*args, **kwargs):
                nonlocal armed
                armed = not reads
                return retained(*args, **kwargs)

            monkeypatch.setattr(terminal, "retained_terminal_result", retained_after_arming)
        elif phase == "after-collection":
            collect = body.collect_terminal

            def collect_then_fail_read(*args, **kwargs):
                nonlocal armed
                collected = collect(*args, **kwargs)
                assert collected["output_retention"]["published"] is True
                engine.read_error = permanent("the reclaimed earlier answer")
                armed = not reads
                return collected

            monkeypatch.setattr(body, "collect_terminal", collect_then_fail_read)

    if collector_read:
        collect = body.collect_terminal

        def collect_after_arming(*args, **kwargs):
            nonlocal armed
            armed = not reads
            return collect(*args, **kwargs)

        monkeypatch.setattr(body, "collect_terminal", collect_after_arming)

    baseline = len(custody.custody_rows(data))
    monkeypatch.setattr(current, "run", fail_one_read)
    result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert result.status == "error" and "run_ownership_unknown" in result.text, result.text
    refusal = json.loads(result.text)
    assert refusal["reason"] == "run_ownership_unknown"
    assert refusal["detail"] == "Retry result authority could not be confirmed on this read."
    assert refusal["hint"] == f"Retry the same delegate_wait(run_id={held.run_id!r})."
    assert "primary_output" not in refusal and "output_delivery" not in refusal and earlier["text"] not in result.text
    assert reads == [held.run_id]
    if collector_read:
        assert not any(row["type"] == custody.OUTPUT_SPILLED for row in custody.custody_rows(data)[baseline:])
        if not peer_gap:
            assert not engine.calls  # no opt-in or earlier-answer read before the failed custody check

    again = call(ctx, "delegate_wait", run_id=held.run_id)
    assert again.status == "ok", again.text
    payload = json.loads(again.text)
    assert payload["primary_output"] == expected
    spills = [row for row in custody.custody_rows(data)[baseline:] if row["type"] == custody.OUTPUT_SPILLED]
    assert [row["sha256"] for row in spills] == [payload["output_delivery"]["retained_sha256"]]
    if not peer_gap:
        assert [read[0] for read in engine.calls] == ([] if phase == "before-retained" else ["catalog", "get_earlier"])


def test_retry_publishes_late_answer_and_known_continuation_together(tmp_path, monkeypatch):
    from ouroboros import delegate_collection as body
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_result
    from tests._terminal_answer_pair import PairEngine, detail, meta, opted, transient

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    data = custody.custody_root(ctx)
    held = durable_run(ctx, state=None, capture_id="snapshot", snapshot_id="snapshot")
    observed = detail(run=held.run_id)
    earlier = meta("final/earlier-assistant-output.md", "The latch can fail.")
    engine = PairEngine(opted(observed, earlier), read_error=transient())
    engine.close = lambda: None
    body.collect_terminal(data, held.run_id, detail=observed, gateway=engine)
    durable_run(ctx, run_id="continued-run", capture_id="snapshot", snapshot_id="snapshot",
                continuation_of=held.run_id)
    assert body.current.run(data, held.run_id).superseded_by == "continued-run"
    engine.read_error, engine.calls[:] = None, []
    bind_gateway(monkeypatch, engine)
    baseline = len(custody.custody_rows(data))
    payload = retained_terminal_result(ctx, held.run_id, retry_money=True)
    spills = [row for row in custody.custody_rows(data)[baseline:] if row["type"] == custody.OUTPUT_SPILLED]
    assert len(spills) == 1
    assert payload["superseded_by"] == "continued-run"
    assert payload["primary_output"]["earlierAssistantOutput"] == earlier
    assert spills[0]["sha256"] == payload["output_delivery"]["retained_sha256"]


@pytest.mark.parametrize(("bind_at", "head_error"), [
    pytest.param("before-read", None, id="before-read"),
    pytest.param("during-earlier-read", None, id="during-earlier-read"),
    pytest.param("after-publication", None, id="after-publication"),
    pytest.param("before-read", "store-busy", id="before-read-store-busy"),
    pytest.param("during-earlier-read", "store-busy", id="during-earlier-read-store-busy"),
    pytest.param("before-read", "oserror", id="before-read-oserror"),
])
def test_one_spill_when_continuation_binds(tmp_path, monkeypatch, bind_at, head_error):
    import hashlib

    from ouroboros import claudexor_daemon, delegate_collection as body
    from ouroboros.delegate_output import staged_source_path
    from ouroboros.delegate_start_claims import claimed_start_request
    from ouroboros.store import StoreBusy
    from tests._terminal_answer_pair import PairEngine, detail, meta, opted, permanent, transient

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    data = custody.custody_root(ctx)
    held = durable_run(ctx, state=None, capture_id="first-capture", snapshot_id="snapshot")
    observed = detail(run=held.run_id)
    earlier = meta("final/earlier-assistant-output.md", "The latch can fail.")
    engine = PairEngine(opted(observed, earlier), read_error=transient())
    engine.close = lambda: None
    body.collect_terminal(data, held.run_id, detail=observed, gateway=engine)
    initial = body.current.run(data, held.run_id)
    assert body.earlier_answer_owed(initial, body.retained_payload(data, initial))
    engine.read_error, engine.calls[:] = None, []
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda: engine)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway",
                        lambda: pytest.fail("must only attach to the fake engine"))

    request = dict(task_id=ctx.task_id, root_task_id=held.root_task_id, invocation_id="continuation-inv",
                   continuation_of=held.run_id, capture_id="next-capture", snapshot_id=held.snapshot_id,
                   snapshot_task_id=held.task_id, execution_root=str(ctx.workspace_root))
    claimed, refusal = claimed_start_request(data, **request)
    assert claimed, refusal

    def bind():
        # The continuation has already claimed its start; only its durable receipt remains.
        successor = custody.RunCustody(run_id="continued-run", route_id=held.route_id, model=held.model,
                                       access=held.access, target_root=str(ctx.workspace_root), **request)
        assert custody.bind_started(data, successor).durable
        assert body.current.run(data, held.run_id).superseded_by == successor.run_id

    if bind_at == "before-read":
        bind()
    post_fetch_reads = iter(())
    busy_hits = []
    if bind_at == "during-earlier-read" or head_error:
        read_earlier = engine.get_run_with_earlier_output

        def read_after_receipt(*args, **kwargs):
            nonlocal post_fetch_reads
            answer = read_earlier(*args, **kwargs)
            if bind_at == "during-earlier-read":
                bind()
            if head_error:
                engine.read_error = permanent("the reclaimed earlier output")
                post_fetch_reads = iter((False, True))  # the recipient's custody read succeeds; the head refresh fails
            return answer

        monkeypatch.setattr(engine, "get_run_with_earlier_output", read_after_receipt)
    if head_error:
        run = body.current.run

        def run_with_busy_head_refresh(root, run_id):
            if run_id == held.run_id and next(post_fetch_reads, False):
                busy_hits.append(run_id)
                if head_error == "oserror":
                    raise OSError("injected: head refresh failed after output was read")
                raise StoreBusy("injected: head refresh contended after output was read", reason="contention")
            return run(root, run_id)

        monkeypatch.setattr(body.current, "run", run_with_busy_head_refresh)
    if bind_at == "after-publication":
        collect = body.collect_terminal

        def collect_then_bind(*args, **kwargs):
            collected = collect(*args, **kwargs)
            assert collected["output_retention"]["published"] is True
            bind()
            return collected

        monkeypatch.setattr(body, "collect_terminal", collect_then_bind)

    baseline = len(custody.custody_rows(data))
    result = call(ctx, "delegate_wait", run_id=held.run_id)
    assert result.status == "ok", result.text
    payload = json.loads(result.text)
    assert busy_hits == ([held.run_id] if head_error else [])
    assert payload["primary_output"].get("earlierAssistantOutput") == earlier
    assert [c[0] for c in engine.calls] == ["catalog", "get_earlier"]
    spills = []
    for row in custody.custody_rows(data)[baseline:]:
        if row["type"] != custody.OUTPUT_SPILLED:
            continue
        raw = staged_source_path(data, row["source"]).read_bytes()
        document = json.loads(raw)
        assert document["primary_output"] == payload["primary_output"]
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        text = raw.decode("utf-8")
        page = call(ctx, "get_task_result", task_id=held.task_id, delegated_output_sha256=row["sha256"],
                    source_start_char=0, source_end_char=len(text))
        assert page.status == "ok", page.text
        source = json.loads(page.text)["delegated_output_source"]
        assert source["status"] == "available" and source["text"] == text
        spills.append((document.get("superseded_by"), row["sha256"]))
    head_was_read = bind_at == "before-read" or (bind_at == "during-earlier-read" and not head_error)
    successor = "continued-run" if head_was_read else None
    assert spills == [(successor, payload["output_delivery"]["retained_sha256"])], spills
    assert payload.get("superseded_by") == successor

    if not head_was_read or head_error:
        baseline = len(custody.custody_rows(data))
        result = call(ctx, "delegate_wait", run_id=held.run_id)
        assert result.status == "ok", result.text
        later = json.loads(result.text)
        assert later["superseded_by"] == "continued-run"
        assert later["primary_output"] == payload["primary_output"]
        later_sha = later["output_delivery"]["retained_sha256"]
        assert [row["sha256"] for row in custody.custody_rows(data)[baseline:]
                if row["type"] == custody.OUTPUT_SPILLED] == ([] if head_was_read else [later_sha])
        assert (later_sha == spills[0][1]) == head_was_read
        assert [c[0] for c in engine.calls] == ["catalog", "get_earlier"]


def test_retry_collects_observed_peer_output_once_without_the_link(tmp_path, monkeypatch):
    from ouroboros import delegate_collection as body, execution_domain
    from tests._terminal_answer_pair import transient

    ctx = retry_context(tmp_path, monkeypatch, fixed_ownership_clock=True)
    data = custody.custody_root(ctx)
    held = durable_run(ctx, engine_ref={"kind": "peer", "place_id": "test-place", "link_id": "test-link"})
    assert body.observe_run(data, held, TerminalGateway(output="observed answer").get_run(held.run_id))
    assert not body.current.run(data, held.run_id).output_source

    def offline(*args, **kwargs):
        raise transient("the peer")

    monkeypatch.setattr(execution_domain, "run_gateway", offline)
    baseline = len(custody.custody_rows(data))
    payload = json.loads(call(ctx, "delegate_wait", run_id=held.run_id).text)
    spills = [row for row in custody.custody_rows(data)[baseline:] if row["type"] == custody.OUTPUT_SPILLED]
    assert [row["source"]["task_id"] for row in spills] == [ctx.task_id]
    assert payload["primary_output"] == "observed answer"
    assert payload["current_observation"]["status"] == "unavailable"
