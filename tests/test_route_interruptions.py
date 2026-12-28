"""Attempt-local observations survive administrative closure without deciding a bill."""
import json
from concurrent.futures import CancelledError
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import usage_accounting as ua, usage_store
from ouroboros.llm_attempt import PhysicalDispatchInterrupted
from ouroboros.llm_stream import IncompleteProviderStream, ProviderStreamError
from ouroboros.route_inspection import inspect_route_tool
from tests._openrouter_wire import completion, observe_route
from tests._usage_store_testing import ledger_rows, request, root as root


def _ask(root, provider="openrouter"):
    return request(root, provider=provider, model="fixture/chat", connection="default",
                   provider_receipt_binding={"endpoint": "https://fixture.invalid", "credential_sha256": "0" * 64})


def _inspect(root, monkeypatch, route="openrouter::fixture/chat"):
    observed = observe_route(root, monkeypatch, route)
    tool = json.loads(inspect_route_tool(SimpleNamespace(drive_root=root), route=route))["empirical"]
    assert {**tool, "since": observed["since"]} == observed
    assert "private-detail" not in json.dumps(tool)
    for view in (tool, *tool["by_upstream"]):
        assert sum(view["unresolved_causes"].values()) == view["unresolved_calls"]
        assert view["calls"] == view["accepted_calls"] + view["failed_calls"] + view["unresolved_calls"]
    return tool


def _dispatch(root):
    attempt = ua.reserve_attempt(_ask(root))
    ua.mark_dispatched(attempt)
    return attempt


def test_interrupted_sends_have_distinct_causes_even_after_closure(root, monkeypatch):
    def wrapped():
        raise RuntimeError("private-detail") from httpx.RemoteProtocolError("private-detail")

    def send(error):
        with pytest.raises(type(error)):
            ua.execute_physical_attempt(_ask(root), lambda: (_ for _ in ()).throw(error))

    with pytest.raises(RuntimeError):
        ua.execute_physical_attempt(_ask(root), wrapped)
    send(httpx.ReadError("private-detail"))
    send(httpx.ReadTimeout("private-detail"))
    send(CancelledError("private-detail"))
    send(PhysicalDispatchInterrupted("cancelled"))
    send(PhysicalDispatchInterrupted("owner_restart"))
    send(PhysicalDispatchInterrupted("absolute_ceiling"))
    send(PhysicalDispatchInterrupted("task_ended"))
    send(IncompleteProviderStream("private-detail"))
    send(ProviderStreamError({"error": {"code": 504}}))
    ua.terminalize_abandoned_attempt(_dispatch(root), reason="owner_task_terminal")
    ambiguous = _dispatch(root)
    ua.mark_unresolved(ambiguous, "cancelled by owner_restart after ReadError: private-detail")
    _dispatch(root)
    ua.release_attempt(ua.reserve_attempt(_ask(root)))
    for row in ledger_rows(root):
        if row["state"] == "unresolved":
            attempt = ua.AttemptReservation(row["attempt_id"], root, row["model"], row["provider"], None)
            ua.terminalize_abandoned_attempt(attempt, reason="owner_task_terminal")
    before = ledger_rows(root)
    seen = _inspect(root, monkeypatch)
    assert (seen["calls"], seen["failed_calls"], seen["accepted_calls"], seen["open_calls"]) == (12, 1, 0, 1)
    assert seen["unresolved_causes"] == {"connection_lost": 1, "host_timeout": 2, "cancelled": 2,
                                         "app_restart": 1, "post_response_accounting_failed": 0, "unknown": 5}
    assert seen["cost"] is None and seen["duration_samples"] == 0
    assert ledger_rows(root) == before


def test_causes_and_accounting_failures_are_counted_by_upstream(root, monkeypatch):
    """A protocol error names a loss only beside a typed one. AI/ML API's failed replies name their upstream."""
    def send(upstream, error, cause=None):
        error.stream_meta = {"provider": upstream}
        error.__cause__ = cause
        with pytest.raises(type(error)):
            ua.execute_physical_attempt(_ask(root, "aimlapi"), lambda: (_ for _ in ()).throw(error))

    send("Alpha", httpx.RemoteProtocolError("illegal status line"))
    send("Alpha", httpx.RemoteProtocolError("private-detail"), ConnectionResetError("private-detail"))
    send("Beta", httpx.ReadError("private-detail"))
    send("Beta", httpx.ReadTimeout("private-detail"))
    for upstream in ("Alpha", "Beta", None):
        attempt = ua.reserve_attempt(_ask(root, "aimlapi"))
        ua.mark_dispatched(attempt)
        ua.mark_unresolved(attempt, "post_response_accounting_failed:OSError")
        if upstream:  # its bill settles late: the reply is known, the accounting failure stays counted
            ua.settle_attempt(attempt, {"prompt_tokens": 2, "completion_tokens": 1, "response_provider": upstream},
                              cost_usd=.25, cost_final=True)
    seen = _inspect(root, monkeypatch, "aimlapi::fixture/chat")

    def facts(view):
        return (view["accepted_calls"], view["post_response_accounting_failed_calls"],
                {name: count for name, count in view["unresolved_causes"].items() if count})

    assert facts(seen) == (2, 3, {"connection_lost": 2, "host_timeout": 1, "unknown": 1,
                                  "post_response_accounting_failed": 1})
    assert {view["provider"]: facts(view) for view in seen["by_upstream"]} == {
        "Alpha": (1, 1, {"connection_lost": 1, "unknown": 1}),
        "Beta": (1, 1, {"connection_lost": 1, "host_timeout": 1}),
        "(unlabelled)": (0, 1, {"post_response_accounting_failed": 1})}


@pytest.mark.parametrize("stream", [False, True])
def test_a_direct_anthropic_body_names_its_own_terminal_failure(root, monkeypatch, stream):
    """Real requests/urllib3 wrapping of a body that breaks after its headers, through the lane's own send."""
    import http.client

    import requests
    from urllib3 import HTTPResponse

    from ouroboros import request_wire_contract
    from ouroboros.llm import LLMClient
    from tests._proxies import behind_a_proxy

    def fails(error, earlier=None):
        def read(*_a, **_kw):
            try:
                raise earlier or error
            except type(earlier or error):
                raise error  # an earlier failure stays only on ``__context__``
        return SimpleNamespace(read=read, read1=read, close=lambda: None, closed=False)

    def answered(self, request, **kw):
        proxied.append(bool(kw["proxies"]))
        return self.build_response(request, HTTPResponse(
            body=bodies.pop(0), status=200, headers={"content-type": "text/event-stream"}, preload_content=False))

    proxied = []
    behind_a_proxy(monkeypatch, exceptions="*" if stream else "")  # streamed: around the proxy, ``session.post``
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", answered)
    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: root / "wire")
    target = {"provider": "anthropic", "resolved_model": "claude-fixture", "usage_model": "anthropic/claude-fixture",
              "base_url": "https://fixture.invalid/v1", "api_key": "test-only", "default_headers": {},
              "contract_headers": {"anthropic-version": "2023-06-01"}}
    bodies = [fails(ConnectionResetError("private-detail")), fails(TimeoutError("private-detail")),
              fails(http.client.HTTPException("private-detail"), earlier=ConnectionResetError("private-detail"))]
    for wrapper in ("ChunkedEncodingError", "ConnectionError", "ChunkedEncodingError"):
        with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="child")):
            with pytest.raises(getattr(requests.exceptions, wrapper)):
                LLMClient(api_key="unused")._chat_anthropic(
                    target, [{"role": "user", "content": "hi"}], None, "none", 64, "auto", timeout=None if stream else 60, stream=stream)
    rows = ledger_rows(root)
    assert [row["physical_failure"]["transport_cause_type"] for row in rows] == [
        "ConnectionResetError", "ReadTimeoutError", "ProtocolError"]
    assert {row["state"] for row in rows} == {"unresolved"} and not bodies  # each sent once, its bill unknown
    assert proxied == [not stream] * 3
    causes = _inspect(root, monkeypatch, "anthropic::claude-fixture")["unresolved_causes"]
    assert {name: count for name, count in causes.items() if count} == {
        "connection_lost": 1, "host_timeout": 1, "unknown": 1}


@pytest.mark.parametrize("closed_first", [False, True])
def test_a_late_bill_keeps_the_accounting_failure(root, monkeypatch, closed_first):
    """The late receipt pays the same whether or not the ended work closed the attempt first."""
    settle = ua.settle_attempt
    with monkeypatch.context() as broken:
        broken.setattr(ua, "settle_attempt", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("private-detail")))
        ua.execute_physical_attempt(_ask(root), completion)
    row = ledger_rows(root)[0]
    attempt = ua.AttemptReservation(row["attempt_id"], root, row["model"], row["provider"], None)
    if closed_first:
        ua.terminalize_abandoned_attempt(attempt, reason="owner_task_terminal")
    for _ in range(2):  # the same receipt again changes nothing
        settle(attempt, {"prompt_tokens": 2, "completion_tokens": 1}, cost_usd=.25, cost_final=True)
    row = ledger_rows(root)[0]
    assert (row["state"], row["settle_reason"], float(row["cost_usd"])) == ("settled", "late_receipt", .25)
    assert row["unresolved_reason"] == "post_response_accounting_failed:OSError" and "reason" not in row
    seen = _inspect(root, monkeypatch)
    assert (seen["accepted_calls"], seen["unresolved_calls"], seen["cost"]) == (1, 0, .25)
    assert seen["post_response_accounting_failed_calls"] == 1
    assert ua.usage_projection(root)["cost_final"] is True


def test_accounting_failure_preserves_the_reply_and_its_unknown_bill(root, monkeypatch):
    def unavailable(*_a, **_kw):
        raise OSError("private-detail")

    monkeypatch.setattr(ua, "settle_attempt", unavailable)
    assert ua.execute_physical_attempt(_ask(root), completion)["choices"][0]["message"]["content"] == "done"
    ua.execute_physical_attempt(_ask(root), lambda: {"error": {"message": "refused"}, "usage": {"cost": .2}})
    legacy = _dispatch(root)
    ua.mark_unresolved(legacy, "post_response_accounting_failed:OSError")
    ua.terminalize_abandoned_attempt(legacy, reason="owner_task_terminal")
    seen = _inspect(root, monkeypatch)
    assert seen["post_response_accounting_failed_calls"] == 3
    assert seen["unresolved_causes"]["post_response_accounting_failed"] == 2
    assert seen["failed_calls"] == 1 and seen["settled_calls"] == 0 and seen["cost"] is None
    assert ua.usage_projection(root)["cost_final"] is False


def test_external_interruption_is_evidence_only_and_accepts_a_late_reply(root, monkeypatch):
    attempt = _dispatch(root)
    before = ua.usage_projection(root)
    with usage_store.hold(root) as txn:
        row = txn.attempt(attempt.attempt_id)
        record = txn.record_evidence
        with pytest.raises(ValueError):
            record(attempt.attempt_id, {"interruption_cause": "private-detail"}, expected_revision=row["revision"])
        assert record(attempt.attempt_id, {"interruption_cause": "host_timeout"}, expected_revision=row["revision"])
        assert not record(attempt.attempt_id, {"interruption_cause": "cancelled"}, expected_revision=row["revision"])
    assert ua.usage_projection(root) == before
    seen = _inspect(root, monkeypatch)
    assert seen["open_calls"] == 0 and seen["unresolved_causes"]["host_timeout"] == 1
    assert ledger_rows(root)[0]["state"] == "dispatched"
    ua.settle_attempt(attempt, {"prompt_tokens": 2, "completion_tokens": 1}, cost_usd=.25, cost_final=True)
    seen = _inspect(root, monkeypatch)
    assert (seen["accepted_calls"], seen["unresolved_calls"], seen["cost"]) == (1, 0, .25)


def _live_wait(root, monkeypatch):
    """Fold real dispatch frames, with an inert process handle. Pay from a separate root."""
    from supervisor import events, queue, workers

    process = SimpleNamespace(pid=101, exitcode=None)
    process.is_alive = lambda: process.exitcode is None
    worker = SimpleNamespace(proc=process, busy_task_id="child", reaping=False)
    attempt = ua.reserve_attempt(_ask(root))
    ua.mark_dispatched(attempt, local_answer_owner_pid=process.pid)
    meta = {"attempt": 1, "worker_id": 7, "task": {"id": "child", "metadata": {"budget_drive_root": str(root)}}}
    host = SimpleNamespace(DRIVE_ROOT=root / "host", RUNNING={"child": meta}, PENDING=[])
    monkeypatch.setattr(queue, "DRIVE_ROOT", host.DRIVE_ROOT)
    monkeypatch.setattr(queue, "RUNNING", host.RUNNING)
    monkeypatch.setattr(queue, "PENDING", host.PENDING)
    monkeypatch.setattr(workers, "WORKERS", {7: worker})
    event = dict(task_id="child", task_attempt=1, execution_id="one", round_id="one:1", llm_call_id="call", call_attempt=1)
    events._handle_main_llm_call_state(dict(event, phase="started"), host)
    events._handle_main_llm_call_state(dict(event, phase="dispatched", context_attempt={
        "ledger_state": "dispatched", "attempt_id": attempt.attempt_id}), host)
    return host, worker, meta, attempt


def _signal_worker(worker):
    from ouroboros import platform_layer, platform_process_target

    pid = worker.proc.pid
    if pid in (signals := platform_process_target._TREE_SIGNALS.get()):
        signals[pid][pid] = "101"
    worker.proc.exitcode = 1 if platform_layer.IS_WINDOWS else -9


@pytest.mark.parametrize("cause", ["cancelled", "host_timeout", "app_restart"])
def test_hard_stop_addresses_only_the_active_wait(root, monkeypatch, cause):
    from supervisor import task_lifecycle, task_reaper, worker_pool_lifecycle, workers

    _dispatch(root)  # another open bill for this same task
    host, worker, meta, _ = _live_wait(root, monkeypatch)

    def stop(*_a, **_kw):
        _signal_worker(worker)
        return True

    class Recorded(Exception):
        """End this synthetic door before any other shutdown work."""

    def done(*_a, **_kw):
        raise Recorded

    if cause == "app_restart":
        from ouroboros import server_restart
        from supervisor import restart_retention, update_quiz_turn

        monkeypatch.setattr(update_quiz_turn, "planned_update_quiz_return", lambda: ("test", False))
        monkeypatch.setattr("ouroboros.owner_wait.prepare_owner_wait_handoffs", lambda *_: set())
        monkeypatch.setattr("ouroboros.delegate_recovery.prepare_planned_restart_handoffs", lambda *_a, **_k: set())
        monkeypatch.setattr("supervisor.queue.name_queue_returns", lambda *_a, **_k: [])
        monkeypatch.setattr(workers, "direct_chat_turns", list)
        monkeypatch.setattr(restart_retention, "prepare_restart_returns", lambda *_a, **_k: None)
        monkeypatch.setattr(restart_retention, "name_late_returns", lambda *_: None)
        monkeypatch.setattr("supervisor.queue.publish_queue_snapshot", lambda **_: True)
        host.update_state = lambda *_: None
        host.kill_workers = stop
        server = SimpleNamespace(_begin_task_teardown=lambda **_: ("cancelled", ""), _managed_update_pending_kwargs=dict)
        server_restart._finish_supervisor_restart(server, host)
    elif cause == "host_timeout":
        monkeypatch.setattr(task_reaper, "_kill_and_confirm_worker_dead", stop)
        monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", done)
        with pytest.raises(Recorded):
            task_reaper.reap_timed_out_task(dict(worker_id=7, task_id="child", task=meta["task"], proc=worker.proc,
                                                meta=meta, deadline_reached=True))
    else:
        worker.proc.join = lambda **_: None
        monkeypatch.setattr(worker_pool_lifecycle, "remember_launch_groups", lambda *_: None)
        monkeypatch.setattr(worker_pool_lifecycle, "kill_worker_tree", stop)
        monkeypatch.setattr(task_lifecycle, "_reconcile_dead_review_owner", done)
        with pytest.raises(Recorded):
            task_lifecycle._finish_captured_running("child", worker, meta, intent={"source": "http_single"})
    seen = _inspect(root, monkeypatch)
    assert seen["open_calls"] == 1 and seen["unresolved_causes"][cause] == 1
    assert not (host.DRIVE_ROOT / usage_store.STORE_REL).exists()
    # A price-only recovery may land before administrative closure. It proves no reply.
    row = ledger_rows(root)[-1]
    fact = {"attempt_id": row["attempt_id"], "provider": row["provider"], "cost_usd": .17,
            "evidence_ref": "synthetic:price", "binding": row["provider_receipt_binding"]}
    assert ua.apply_provider_price_receipt(root, row["attempt_id"], fact)["status"] == "applied"
    seen = _inspect(root, monkeypatch)
    assert seen["unresolved_causes"][cause] == 1 and seen["cost"] == .17


def test_no_cause_for_stale_or_unconfirmed_stop_or_over_a_winning_reply(root, monkeypatch):
    from supervisor.worker_health import observe_stopping_calls

    host, worker, meta, attempt = _live_wait(root, monkeypatch)
    with observe_stopping_calls(host.DRIVE_ROOT, host.RUNNING) as record:
        record("app_restart")  # still alive
    meta["active_llm_call"]["call_attempt"] += 1
    with observe_stopping_calls(host.DRIVE_ROOT, host.RUNNING) as stale:
        _signal_worker(worker)
    stale("app_restart")
    assert _inspect(root, monkeypatch)["open_calls"] == 1
    worker.proc.exitcode = None
    meta["active_llm_call"]["call_attempt"] -= 1
    with observe_stopping_calls(host.DRIVE_ROOT, host.RUNNING) as current:
        _signal_worker(worker)
    ua.settle_attempt(attempt, cost_usd=.12, cost_final=True)
    current("app_restart")
    assert "interruption_cause" not in ledger_rows(root)[0]


def test_stop_observation_never_enters_the_ledger_under_queue_lock_or_panic(root, monkeypatch):
    from ouroboros import server_control
    from supervisor import queue, worker_health

    host, worker, _, _ = _live_wait(root, monkeypatch)
    panic = False
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: panic)
    monkeypatch.setattr(usage_store, "hold", lambda *_a, **_kw: pytest.fail("unexpected store access"))

    def observe():
        with worker_health.observe_stopping_calls(host.DRIVE_ROOT, host.RUNNING, process=worker.proc) as record:
            _signal_worker(worker)
            worker.proc.exitcode = None
            return record

    before_join = observe()
    with queue._queue_lock:
        under_lock = observe()
    panic = True  # consciousness.stop can enter cancellation on behalf of Panic
    during_panic = observe()
    from ouroboros import platform_layer
    worker.proc.exitcode = 1 if platform_layer.IS_WINDOWS else -9
    before_join("app_restart")
    during_panic("cancelled")
    panic = False
    under_lock("cancelled")
    with queue._queue_lock:
        before_join("host_timeout")
    during_panic("cancelled")
    worker.proc.exitcode = 255  # a lost forkserver can report this while the worker still runs
    before_join("host_timeout")


def test_observation_failure_cannot_break_stop_or_wait_for_readers(root, monkeypatch):
    from supervisor import task_lifecycle, worker_pool_lifecycle, worker_health

    host, worker, meta, _ = _live_wait(root, monkeypatch)
    steps = []

    class BadSnapshot:
        def __iter__(self):
            raise RuntimeError("unavailable")

    with worker_health.observe_stopping_calls(host.DRIVE_ROOT, BadSnapshot()) as record_stop:
        record_stop("app_restart")

    def record(txn, *_a, **_kw):
        steps.append(txn.conn.execute("PRAGMA busy_timeout").fetchone()[0])
        raise OSError("evidence unavailable")

    class Done(Exception):
        pass

    def confirmed(*_):
        steps.append("confirmed")
        raise Done

    worker.proc.join = lambda **_: None
    monkeypatch.setattr(worker_pool_lifecycle, "remember_launch_groups", lambda *_: None)
    monkeypatch.setattr(worker_pool_lifecycle, "kill_worker_tree", lambda *_a, **_kw: _signal_worker(worker))
    monkeypatch.setattr(task_lifecycle, "_reconcile_dead_review_owner", confirmed)
    monkeypatch.setattr(usage_store.Txn, "record_evidence", record)
    with pytest.raises(Done):
        task_lifecycle._finish_captured_running("child", worker, meta, intent={"source": "http_single"})
    assert steps == [0, "confirmed"]
    assert "interruption_cause" not in ledger_rows(root)[0]


def test_cause_read_stays_bounded_and_indexed_without_opening_private_evidence(root, monkeypatch):
    from ouroboros import observability, route_inspection

    for _ in range(3):
        ua.mark_unresolved(_dispatch(root), "private-detail")
    monkeypatch.setattr(route_inspection, "_MAX_EMPIRICAL_ROWS", 2)
    monkeypatch.setattr(observability, "read_blob_ref", lambda *_a, **_k: pytest.fail("private blob read"))
    read, plans = usage_store.read, []

    @contextmanager
    def traced(*args, **kwargs):
        with read(*args, **kwargs) as txn:
            statements = []
            txn.conn.set_trace_callback(statements.append)
            try:
                yield txn
            finally:
                txn.conn.set_trace_callback(None)
            for query in statements:
                if "FROM attempts" in query:
                    plans.extend(step[-1] for step in txn.conn.execute("EXPLAIN QUERY PLAN " + query))

    monkeypatch.setattr(usage_store, "read", traced)
    seen = _inspect(root, monkeypatch)
    assert seen["truncated"] and seen["rows_examined"] == seen["unresolved_causes"]["unknown"] == 2
    assert plans and all("attempts_provider_model_time" in step for step in plans)
