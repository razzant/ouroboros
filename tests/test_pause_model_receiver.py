"""Owner Pause interrupts the author's LOCAL wait for an already-sent model answer.

Owner 2026-10-08 (quiz 9312a119, option 1): the receiver stops waiting and the
loop pauses at its previous ready point; the physical sender still owns its
reservation and settles whatever arrives later — the late answer is retained as
evidence and never adopted, its tools never run, its money is never invented.
Driven through the real ledger, the real executor handoff, the real fence and
the real ``TaskModelWait`` receiver identity.
"""
from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ouroboros import model_wait, owner_pause
from ouroboros import usage_accounting as ua
from ouroboros._usage_wait import receiver_abandonable
from ouroboros.task_results import load_task_result, write_task_result
from tests._ollama import install_http as install_http
from tests._usage_store_testing import attempt_rows_in_start_order
from tests.test_llm_claudexor import setup as subscription_setup  # noqa: F401 - the imported fixture


@pytest.fixture
def scope(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    monkeypatch.setattr("ouroboros._usage_wait.ABANDON_POLL_SEC", 0.05)
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    return ua.UsageScope(drive_root=tmp_path, task_id="root", root_task_id="root")


def _request():
    return ua.AttemptRequest(model="m", provider="test", reservation_usd=.2)


def _extract(_response):
    return {"prompt_tokens": 3, "completion_tokens": 2}, .1, True


def _call(tmp_path, scope, send, outcome, *, abandonable=True, owner=None, tracker=None, request=None):
    """The author's own round call on a worker thread, under its real wait owner."""
    from ouroboros.transport_custody import track_physical_attempts

    owner = owner or model_wait.TaskModelWait(task={"id": "root", "_attempt": 1}, drive_root=tmp_path,
                                              event_queue=None, worker_slot_held=True)
    request = request or _request()

    def run():
        try:
            with ua.usage_scope(scope), model_wait.operation_wait_scope(owner), track_physical_attempts(tracker):
                if abandonable:
                    with receiver_abandonable():
                        outcome["result"] = ua.execute_physical_attempt(request, send, extractor=_extract)
                else:
                    outcome["result"] = ua.execute_physical_attempt(request, send, extractor=_extract)
        except BaseException as exc:  # noqa: BLE001 - the test inspects the exact interruption
            outcome["error"] = exc
        finally:
            outcome["returned_at"] = time.monotonic()

    thread = threading.Thread(target=run)
    thread.start()
    return thread, owner


def _until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_pause_abandons_the_sent_wait_at_once_and_the_sender_settles_and_retains_the_late_answer(tmp_path, scope):
    """The real handover of a NON-streaming send, no HTTP stream: the paused receiver's frame has closed before the
    provider answers, and the sender still settles that attempt and keeps the whole reply under it, unused."""
    sent, release = threading.Event(), threading.Event()
    answer = {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": "", "tool_calls": [{
            "id": "call_late_inventory", "type": "function",
            "function": {"name": "list_available_tools", "arguments": "{}"}}]}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}

    def send():
        sent.set()
        assert release.wait(60)
        return answer

    outcome: dict = {}
    thread, owner = _call(tmp_path, scope, send, outcome)
    try:
        assert sent.wait(30)
        consumer = owner.answer_consumer_id
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        # The local wait ends on the Pause while the provider has not answered yet.
        assert _until(lambda: "returned_at" in outcome)
        error = outcome["error"]
        assert isinstance(error, model_wait.ModelWaitInterrupted)
        assert error.control_reason == "owner_pause" and error.receiver_abandoned is True
        row = attempt_rows_in_start_order(tmp_path)[0]
        assert row["state"] == "dispatched", "an abandoned wait claims nothing about the send"
        assert error.ledger_attempt_ids == [row["attempt_id"]]
        assert error.physical_attempt_capture.state == "dispatched"
        # The exact receiver is retired at once: the in-flight attempt is no writer any more.
        retired = load_task_result(tmp_path, "root")["retired_model_consumers"]
        assert retired[consumer]["task_attempt"] == 1 and owner.answer_consumer_id != consumer
        owner.close()  # the paused task's frame ends before the provider answers, as on a worker
        assert owner.closed
    finally:
        release.set()
        thread.join(5)
    # The sender still owned its reservation: it settles the late answer exactly once.
    assert _until(lambda: attempt_rows_in_start_order(tmp_path)[0]["state"] == "settled")
    settled = attempt_rows_in_start_order(tmp_path)[0]
    assert settled["attempt_id"] == row["attempt_id"] and settled["cost_usd"] == pytest.approx(.1)
    assert (settled["prompt_tokens"], settled["completion_tokens"]) == (3, 2)
    from ouroboros.observability import call_manifest_path, read_call_payload

    call_id = f"physical_{row['attempt_id']}_response"
    assert _until(call_manifest_path(tmp_path, "root", call_id).exists)  # retention follows the settlement
    manifest, payload, _ref = read_call_payload(tmp_path, task_id="root", call_id=call_id)
    assert (manifest["call_type"], manifest["attempt_id"], manifest["state"], manifest["control_reason"]) == (
        "physical_response", row["attempt_id"], "settled", "owner_pause_abandoned"), "the late paid answer is kept"
    assert payload["physical_attempt_capture"]["attempt_id"] == row["attempt_id"]
    assert payload["response"] == answer, "the provider's own reply is kept: its tool call with its id, and usage"
    assert "result" not in outcome, "the late answer never reached the caller"


@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_a_late_provider_error_is_settled_by_the_sender_as_unresolved(tmp_path, scope, failure):
    sent, release = threading.Event(), threading.Event()

    def send():
        sent.set()
        assert release.wait(10)
        raise failure("provider error after the receiver left")

    outcome: dict = {}
    thread, _owner = _call(tmp_path, scope, send, outcome)
    try:
        assert sent.wait(5)
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        assert _until(lambda: "returned_at" in outcome)
        assert getattr(outcome["error"], "receiver_abandoned", False)
    finally:
        release.set()
        thread.join(5)
    assert _until(lambda: attempt_rows_in_start_order(tmp_path)[0]["state"] == "unresolved")


@pytest.mark.parametrize("held", ["send", "accounting"])
def test_an_answer_that_arrives_before_the_receiver_notices_is_taken_not_abandoned(tmp_path, scope, monkeypatch, held):
    """The Pause lands inside the last wait slice of the send, or once the received answer is being accounted."""
    reached, release, settle = threading.Event(), threading.Event(), ua.settle_attempt
    if held == "send":
        monkeypatch.setattr("ouroboros._usage_wait.ABANDON_POLL_SEC", 5.0)

    def at(phase, value):
        if phase == held:
            reached.set()
            assert release.wait(10)
        return value

    monkeypatch.setattr(ua, "settle_attempt", lambda *a, **k: at("accounting", settle)(*a, **k))
    outcome: dict = {}
    thread, _owner = _call(tmp_path, scope, lambda: at("send", {"answer": True}), outcome)
    try:
        assert reached.wait(5)
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        time.sleep(0.2)
        assert "returned_at" not in outcome
    finally:
        release.set()
        thread.join(5)
    assert outcome.get("result") == {"answer": True} and "error" not in outcome
    row, = attempt_rows_in_start_order(tmp_path)
    assert row["state"] == "settled" and row["cost_usd"] == pytest.approx(.1)


def test_only_the_main_round_wait_is_abandonable(tmp_path, scope):
    """A tool's or a reviewer's own model call keeps its wait (no receiver_abandonable scope)."""
    sent, release = threading.Event(), threading.Event()

    def send():
        sent.set()
        assert release.wait(10)
        return {"answer": "kept"}

    outcome: dict = {}
    thread, _owner = _call(tmp_path, scope, send, outcome, abandonable=False)
    try:
        assert sent.wait(5)
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        time.sleep(0.3)
        assert "returned_at" not in outcome
    finally:
        release.set()
        thread.join(5)
    assert outcome["result"] == {"answer": "kept"}


def test_the_abandoned_attempt_no_longer_holds_the_pause_census_but_money_stays_open(tmp_path, scope, monkeypatch):
    from supervisor.continuation_admission import conflicting_writers
    from tests._budget_pause_exact_helpers import _install_queue

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    sent, release = threading.Event(), threading.Event()

    def send():
        sent.set()
        assert release.wait(10)
        return {"late": True}

    outcome: dict = {}
    thread, _owner = _call(tmp_path, scope, send, outcome)
    try:
        assert sent.wait(5)
        before = [b for b in conflicting_writers(queue, "root") if b["kind"] == "model_handoff"]
        assert before and before[0]["review_owned"] is False
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        assert _until(lambda: "returned_at" in outcome)
        assert [b for b in conflicting_writers(queue, "root") if b["kind"] == "model_handoff"] == []
        assert ua.read_usage_records(tmp_path)[-1]["state"] == "dispatched", "unknown money is not zero"
    finally:
        release.set()
        thread.join(5)


def test_claudexor_sender_acknowledges_and_closes_after_its_receiver_left():
    from ouroboros.llm_claudexor import _ModelInvocation

    events = []

    class Gateway:
        def acknowledge_model_result(self, operation_id, sha):
            events.append(("ack", operation_id, sha))
            return {"response": {"state": "acknowledged"}}

        def close(self):
            events.append(("close",))

    invocation = _ModelInvocation.__new__(_ModelInvocation)
    invocation.gateway, invocation.io_lock = Gateway(), threading.Lock()
    invocation.operation_id, invocation.response_ref = "op-1", {"sha256": "abc"}
    invocation.retained, invocation.retention_error = {"manifest_ref": {"path": "x"}}, ""
    from ouroboros._usage_wait import close_unless_abandoned, late_transport_custody
    from ouroboros.model_wait import ModelWaitInterrupted

    late_transport_custody(invocation)({"outcome": "completed"}, None)
    assert events == [("ack", "op-1", "abc"), ("close",)]
    events.clear()
    invocation.gateway = Gateway()
    late_transport_custody(invocation)(None, RuntimeError("late failure"))
    assert events == [("close",)], "a failed late send acknowledges nothing it never received"
    events.clear()
    invocation.gateway = Gateway()
    abandoned = ModelWaitInterrupted("owner_pause")
    abandoned.receiver_abandoned = True
    with pytest.raises(ModelWaitInterrupted):
        try:  # the receiver's own abandonment: its sender still owns the gateway
            raise abandoned
        finally:
            close_unless_abandoned(invocation)
    assert events == []
    close_unless_abandoned(invocation)  # any other exit closes as before
    assert events == [("close",)]


@pytest.mark.parametrize(("timeout_type", "abandonable"), [
    pytest.param(TimeoutError, False, id='TimeoutError0-False'),
    pytest.param(FutureTimeout, True, id='TimeoutError1-True'),
])
def test_provider_timeout_is_an_error_not_a_receiver_poll(tmp_path, scope, monkeypatch, abandonable, timeout_type):
    failure = timeout_type("provider timed out")
    def send():
        raise failure
    def unexpected_tick(_reservation):
        pytest.fail("a completed provider TimeoutError was treated as a polling tick")
    monkeypatch.setattr("ouroboros._usage_wait._receiver_paused", unexpected_tick)
    with ua.usage_scope(scope), receiver_abandonable() if abandonable else nullcontext():
        with pytest.raises(timeout_type) as caught:
            ua.execute_physical_attempt(_request(), send, extractor=_extract)
    assert caught.value is failure and failure.physical_attempt_capture.state == "unresolved"
    row, = attempt_rows_in_start_order(tmp_path)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None


@pytest.mark.parametrize("ending", ["answer", "timeout", "cancel"])
def test_completion_at_poll_boundary_wins_over_pause(monkeypatch, ending):
    from concurrent.futures import CancelledError, Future

    from ouroboros._usage_wait import model_send

    future = Future()
    failure = TimeoutError("completed at the wait boundary")
    def complete_at_boundary(*_args, **_kwargs):
        if ending == "cancel":
            future.cancel()
        elif ending == "timeout":
            future.set_exception(failure)
        else:
            future.set_result("completed")
        return SimpleNamespace(done=set())  # readiness changed after the wait tick
    monkeypatch.setattr("concurrent.futures.wait", complete_at_boundary)
    monkeypatch.setattr(owner_pause, "submit_model", lambda *_: future)
    monkeypatch.setattr("ouroboros._usage_wait._receiver_paused", lambda _: True)
    with receiver_abandonable():
        if ending == "answer":
            assert model_send(None, None, settle_late=lambda **_: pytest.fail("late settlement")) == "completed"
        else:
            with pytest.raises(CancelledError if ending == "cancel" else TimeoutError) as caught:
                model_send(None, None, settle_late=lambda **_: pytest.fail("late settlement"))
            if ending == "timeout":
                assert caught.value is failure


@pytest.mark.parametrize("late_error", [False, True])
def test_async_pause_leaves_sender_accounting_and_retires_receiver(tmp_path, scope, late_error):
    from ouroboros.observability import read_call_payload
    async def run():
        sent, release = asyncio.Event(), asyncio.Event()
        answer = {"content": "late async", "tool_calls": [{"id": "never"}]}
        async def send():
            sent.set()
            await release.wait()
            if late_error:
                raise TimeoutError("late provider timeout")
            return answer
        owner = model_wait.TaskModelWait(task={"id": "root", "_attempt": 1}, drive_root=tmp_path,
                                        event_queue=None, worker_slot_held=True)
        with ua.usage_scope(scope), model_wait.operation_wait_scope(owner), receiver_abandonable():
            receiver = asyncio.create_task(ua.execute_physical_attempt_async(_request(), send, extractor=_extract))
            await asyncio.wait_for(sent.wait(), 5)
            consumer = owner.answer_consumer_id
            owner_pause.install_fence(tmp_path, "root", request_id="pause")
            try:
                with pytest.raises(model_wait.ModelWaitInterrupted) as caught:
                    await asyncio.wait_for(receiver, 5)
                error = caught.value
                assert error.receiver_abandoned and error.physical_attempt_capture.state == "dispatched"
                assert attempt_rows_in_start_order(tmp_path)[0]["state"] == "dispatched"
                assert consumer in load_task_result(tmp_path, "root")["retired_model_consumers"]
            finally:
                release.set()
            await asyncio.wait_for(error.model_sender_future, 5)
            row, = attempt_rows_in_start_order(tmp_path)
            assert row["state"] == ("unresolved" if late_error else "settled")
            if not late_error:
                manifest, payload, _ = read_call_payload(tmp_path, task_id="root",
                    call_id=f"physical_{row['attempt_id']}_response")
                assert manifest["control_reason"] == "owner_pause_abandoned"
                assert payload["response"] == answer and row["cost_usd"] == pytest.approx(.1)
    asyncio.run(run())


@pytest.mark.parametrize("abandonable", [False, True])
def test_async_provider_timeout_propagates_after_accounting(tmp_path, scope, monkeypatch, abandonable):
    failure = TimeoutError("async provider timed out")
    async def send():
        raise failure
    async def run():
        with ua.usage_scope(scope), receiver_abandonable() if abandonable else nullcontext():
            with pytest.raises(TimeoutError) as caught:
                await asyncio.wait_for(ua.execute_physical_attempt_async(_request(), send), 5)
        assert caught.value is failure
        assert caught.value.physical_attempt_capture.state == "unresolved"
    asyncio.run(run())
    row, = attempt_rows_in_start_order(tmp_path)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None


def test_async_cancellation_still_joins_received_answer_during_abandonable_poll(tmp_path, scope, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = ua.settle_attempt
    answer = {"content": "received before cancellation"}
    def settle(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(ua, "settle_attempt", settle)
    async def send():
        return answer
    async def run():
        received = {}
        async def call():
            try:
                return await ua.execute_physical_attempt_async(_request(), send, extractor=_extract)
            except asyncio.CancelledError as error:
                received["error"] = error  # inspect before Task synthesizes its cancellation
                raise
        with ua.usage_scope(scope), receiver_abandonable():
            receiver = asyncio.create_task(call())
            assert await asyncio.to_thread(entered.wait, 5)
            receiver.cancel()
            await asyncio.sleep(.02)
            assert not receiver.done(), "caller cancellation must join received-answer accounting"
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await receiver
            assert received["error"].response == answer
            assert received["error"].response_manifest_ref
            assert received["error"].physical_attempt_capture.state == "settled"
    try:
        asyncio.run(run())
    finally:
        release.set()
    row, = attempt_rows_in_start_order(tmp_path)
    assert row["state"] == "settled" and row["cost_usd"] == pytest.approx(.1)


@pytest.mark.parametrize(("late", "retention_fails", "asynchronous"), [
    ("answer", False, True), ("answer", False, False), ("answer", True, False),
    ("refusal", False, True), ("refusal", False, False)])
def test_subscription_chat_pause_preserves_late_receipt_without_adopting_it(
        subscription_setup, monkeypatch, late, asynchronous, retention_fails):  # noqa: F811 - the imported fixture
    """The receiver is gone while the operation's result is still being read, an answer or a refusal (HTTP 503): the
    sender keeps the exact bytes, acknowledges what it kept, bills nothing it was not told, and nobody adopts it."""
    from ouroboros import llm_claudexor
    from ouroboros.route_inspection import inspect_route
    from tests.test_llm_claudexor import MODEL, OVERLOADED, result, retained

    root, gateway, client = subscription_setup
    received = OVERLOADED if late == "refusal" else result()
    gateway.results = [received]
    monkeypatch.setattr("ouroboros._usage_wait.ABANDON_POLL_SEC", .01)
    write_task_result(root, "task-one", "running", root_task_id="task-one")
    sent, release = threading.Event(), threading.Event()
    original = gateway.get_model_result
    def receive(*args, **kwargs):
        sent.set()
        assert release.wait(60)
        return original(*args, **kwargs)
    monkeypatch.setattr(gateway, "get_model_result", receive)
    monkeypatch.setattr(llm_claudexor._ModelInvocation, "finish", lambda *_: pytest.fail("late answer adopted"))
    persist = llm_claudexor.persist_call
    def retain(*args, **kwargs):
        if retention_fails and kwargs.get("call_type") == "llm_claudexor_response":
            raise OSError("exact wire retention unavailable")
        return persist(*args, **kwargs)
    monkeypatch.setattr(llm_claudexor, "persist_call", retain)
    async def run():
        with receiver_abandonable():
            call = client.chat_async([], MODEL) if asynchronous else asyncio.to_thread(client.chat, [], MODEL)
            receiver = asyncio.create_task(call)
            assert await asyncio.to_thread(sent.wait, 30)
            owner_pause.install_fence(root, "task-one", request_id="pause")
            try:
                with pytest.raises(model_wait.ModelWaitInterrupted) as caught:
                    await asyncio.wait_for(receiver, 60)
                assert caught.value.receiver_abandoned
                assert gateway.closed == 0 and gateway.acks == []
                assert attempt_rows_in_start_order(root)[0]["state"] == "dispatched"
            finally:
                release.set()
            sender = caught.value.model_sender_future
            await asyncio.wait_for(sender if asynchronous else asyncio.wrap_future(sender), 60)
    try:
        asyncio.run(run())
    finally:
        release.set()
    row, = attempt_rows_in_start_order(root)
    assert row["state"] == "settled" and row["cost_usd"] is None
    assert len(gateway.creates) == gateway.closed == 1
    assert len(gateway.acks) == (0 if retention_fails else 1)
    assert gateway.cancels == []
    if retention_fails:
        from ouroboros.observability import read_call_payload
        _manifest, payload, _ = read_call_payload(root, task_id="task-one",
            call_id=f"physical_{row['attempt_id']}_response")
        assert payload["response"] == received, "generic receipt remains, exact engine bytes stay unacknowledged"
    else:
        assert retained(root) == received
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda *_a, **_kw: None)
    stats = inspect_route(drive_root=root, route=MODEL)["empirical"]
    assert (stats["accepted_calls"], stats["failed_calls"], stats["unresolved_calls"]) == (
        (0, 1, 0) if late == "refusal" else (1, 0, 0))
    if late == "refusal":
        assert row["model_response"] == {"outcome": "failed", "cause": "overload", "status": 503}
        assert stats["failure_causes"] == [{"status": 503, "words": "overload", "count": 1}]


@pytest.mark.parametrize(("terminal", "asynchronous"), [
    ("settled", False), ("settled", True), ("unresolved", False), ("dispatched", False)])
def test_temporary_api_client_stays_with_its_abandoned_sender(tmp_path, scope, monkeypatch, terminal, asynchronous):
    """The late answer is retained in every state its accounting reaches: settled, open because the settlement was
    refused, or still dispatched because its fallback record was refused too."""
    from ouroboros.llm import LLMClient
    from ouroboros.observability import read_call_payload
    from tests.test_physical_candidate_capture import _Response, _target

    client, response, sends = LLMClient(api_key="unused"), _Response(text="late API answer 🐍\r\n"), []
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    def send(**_kwargs):
        sends.append(True)
        entered.set()
        assert release.wait(60)
        assert not closed.is_set(), "caller closed the sender's transport"
        return response
    async def send_async(**kwargs):
        return await asyncio.to_thread(send, **kwargs)
    async def close_async():
        closed.set()
    transport = SimpleNamespace(close=closed.set, aclose=close_async)
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=send_async if asynchronous else send)))
    monkeypatch.setattr(client, "_resolve_remote_target", lambda *_: _target())
    monkeypatch.setattr(client, "_make_no_proxy_async_client" if asynchronous else "_make_no_proxy_client",
                        lambda *_args, **_kwargs: (sdk, transport))
    monkeypatch.setattr(client, "_build_remote_kwargs", lambda *_args, **_kwargs: {"model": "gpt-5.2", "messages": []})
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *_args, **_kwargs: .2)
    monkeypatch.setattr(client, "_normalize_remote_response", lambda *_args, **_kwargs: pytest.fail("late answer adopted"))
    def refuse(*_args, **_kwargs):
        raise ua.UsageAccountingError("controlled ledger refusal")
    refused = {"settled": (), "unresolved": ("settle_attempt",), "dispatched": ("settle_attempt", "mark_unresolved")}
    for write in refused[terminal]:
        monkeypatch.setattr(ua, write, refuse)
    async def run():
        with ua.usage_scope(scope), receiver_abandonable(), ua.physical_attempt_limit(1):
            call = (client.chat_async([], "m", no_proxy=True) if asynchronous
                    else asyncio.to_thread(client.chat, [], "m", no_proxy=True))
            receiver = asyncio.create_task(call)
            assert await asyncio.to_thread(entered.wait, 30)
            owner_pause.install_fence(tmp_path, "root", request_id="pause")
            try:
                with pytest.raises(model_wait.ModelWaitInterrupted) as caught:
                    await asyncio.wait_for(receiver, 60)
                assert not closed.is_set()
            finally:
                release.set()
            sender = caught.value.model_sender_future
            await asyncio.wait_for(sender if asynchronous else asyncio.wrap_future(sender), 60)
            assert await asyncio.to_thread(closed.wait, 60)
            assert ua._PHYSICAL_LIMIT.get().used == 1
    try:
        asyncio.run(run())
    finally:
        release.set()
    row, = attempt_rows_in_start_order(tmp_path)
    assert (row["state"], row.get("cost_usd")) == (terminal, 0 if terminal == "settled" else None)
    money = ua.usage_projection(tmp_path)
    assert money["unresolved_upper_bound_usd"] == money["accounted_usd"] == (0 if terminal == "settled" else .2)
    manifest, payload, _ = read_call_payload(tmp_path, task_id="root", call_id=f"physical_{row['attempt_id']}_response")
    assert manifest["control_reason"] == "owner_pause_abandoned" and manifest["full_payload_redacted"] is False
    assert payload["response"] == response.model_dump() and payload["physical_attempt_capture"]["state"] == terminal
    assert payload["response"]["choices"][0]["message"]["content"] == "late API answer 🐍\r\n" and sends == [True]


@pytest.mark.parametrize(("held", "asynchronous"), [
    ("reply", True), ("reply", False), ("end", False), ("ps", False), ("prefix", False)])
@pytest.mark.parametrize("stream", [False, True])
def test_pause_leaves_native_client_to_settle_one_late_reply(tmp_path, scope, install_http, monkeypatch, held,
                                                             asynchronous, stream):
    """What the server still holds when the owner presses Pause: its whole reply, the end after the terminal bytes (the
    body's own, or the close of a stream), the optional read of the loaded model after them, or the rest of a reply cut
    midway. The first three settle that one paid answer; a prefix stays unresolved with its exact bytes."""
    import base64
    import httpx
    import json
    from ouroboros import llm_ollama, observability
    from ouroboros.llm_stream import IncompleteProviderStream
    from ouroboros.observability import read_call_payload
    from tests._ollama import TARGET, MESSAGES, OllamaHTTP, completed

    entered, release, saved, write = threading.Event(), threading.Event(), [], observability.write_blob
    whole = json.dumps(completed(prompt_eval_cached_count=7)).encode() + b"\n"
    prefix = (b'{"message": {"role": "assistant", "content": "39"}, "done": false}\n'
              b'{"message": {"content": "1"' if stream
              else b'{"message": {"role": "assistant", "content": "391"}, "done": tr')
    def hold(phase):
        if phase == held:
            entered.set()
            assert release.wait(30)

    def frames():
        yield prefix if held == "prefix" else whole
        hold("prefix")
        hold("end")
        raise httpx.ReadError("reset after done")

    class Stream(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __iter__(self):
            hold("reply")
            yield from frames()

        async def __aiter__(self):
            await asyncio.to_thread(hold, "reply")
            for chunk in frames():
                yield chunk

        def close(self):
            hold("end")

    server = OllamaHTTP(lambda _: httpx.Response(200, stream=Stream()))
    def handle(request):
        if server.posts and request.url.path == "/api/ps":
            hold("ps")
        return server(request)

    def keep(root, value, **options):
        if isinstance(value, dict) and "partial_assembly" in value:
            saved.append(value)
        return write(root, value, **options)

    install_http(handle)
    monkeypatch.setattr(observability, "write_blob", keep)
    kwargs = dict(target=dict(TARGET), messages=MESSAGES, tools=None, reasoning_effort="none",
                  max_tokens=16, tool_choice="auto", stream=stream)
    async def run():
        with ua.usage_scope(scope), receiver_abandonable():
            call = (llm_ollama.chat_ollama_async(**kwargs) if asynchronous
                    else asyncio.to_thread(llm_ollama.chat_ollama, **kwargs))
            receiver = asyncio.create_task(call)
            try:
                assert await asyncio.to_thread(entered.wait, 20)
                owner_pause.install_fence(tmp_path, "root", request_id="pause")
                with pytest.raises(model_wait.ModelWaitInterrupted) as caught:
                    await asyncio.wait_for(receiver, 5)
                assert attempt_rows_in_start_order(tmp_path)[0]["state"] == "dispatched"
            finally:
                release.set()
            sender = caught.value.model_sender_future
            with pytest.raises(IncompleteProviderStream) if held == "prefix" else nullcontext():
                await asyncio.wait_for(sender if asynchronous else asyncio.wrap_future(sender), 5)
    asyncio.run(run())
    (row,) = attempt_rows_in_start_order(tmp_path)
    assert len(server.posts) == 1
    if held == "prefix":
        assert row["state"] == "unresolved"
        assert saved[0]["complete"] is False and saved[0]["model_output_received"]
        assert base64.b64decode(saved[0]["wire_base64"]) == prefix
        assert not observability.call_manifest_path(tmp_path, "root", f"physical_{row['attempt_id']}_response").exists()
        return
    assert row["state"] == "settled"
    assert (row["prompt_tokens"], row["cached_tokens"], row["completion_tokens"]) == (25, 7, 4)
    manifest, payload, _ = read_call_payload(tmp_path, task_id="root", call_id=f"physical_{row['attempt_id']}_response")
    assert manifest["control_reason"] == "owner_pause_abandoned"
    assert payload["response"]["choices"][0]["message"]["content"] == "391"
    receipt = payload["response"]["_stream_receipt"]
    assert receipt["complete"] and receipt["attempt_id"] == row["attempt_id"]
    assert row["cost_evidence"]["stream_receipt"] == receipt["manifest_ref"]
    usage = payload["response"]["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["ollama_context"]["loaded"]) == (25, 4, 80000)


def _census_bench(tmp_path, monkeypatch, direct):
    """A root work's real activity record (pooled RUNNING or the direct registry) and the public census read of it,
    fed exactly as the worker's event queue feeds them."""
    from copy import deepcopy

    from ouroboros.gateway import state as gateway_state
    from supervisor import events
    from supervisor import queue as task_queue
    from supervisor.active_activity import get_direct_activity_registry

    write_task_result(tmp_path, "root", "running", root_task_id="root", chat_id=1, task_attempt=1,
                      _is_direct_chat=direct)
    meta = {"task": {"id": "root", "root_task_id": "root", "chat_id": 1, "_attempt": 1}, "attempt": 1, "started_at": 1.0}
    running = {} if direct else {"root": meta}
    for name, value in (("RUNNING", running), ("PENDING", []), ("BUDGET_ROOT_FENCES", {})):
        monkeypatch.setattr(task_queue, name, value)
    registry = get_direct_activity_registry()
    registry.clear()
    owner = model_wait.TaskModelWait(task={"id": "root", "_attempt": 1}, drive_root=tmp_path, event_queue=None,
                                     worker_slot_held=not direct)
    if direct:
        registry.register("root", 1, actor=SimpleNamespace(tools=SimpleNamespace(
            _ctx=SimpleNamespace(model_wait_context=owner))))

    class EventQueue:
        def put(self, event):
            if event.get("type") == "main_llm_call_state":
                events._handle_main_llm_call_state(deepcopy(event), SimpleNamespace(RUNNING=running))
        put_nowait = put

    return SimpleNamespace(meta=meta, registry=registry, owner=owner, queue=EventQueue(),
                           census=lambda: gateway_state._chat_activities_snapshot_safe(tmp_path)[0].get("context_attempt"))


def _low_context(**changes):
    from dataclasses import replace

    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    low = PhysicalAttemptContext(profile="task_local_low", rendered_mode="low", measurement_basis="cold_estimate",
                                 route_fp="", round_id="exec:round:1", target_total_tokens=None,
                                 capacity_total_tokens=None, context_target_miss=False, automatic_pass_used=False,
                                 preferred_mode="max", mode_cause="memory")
    return replace(low, **changes)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("neighbour", ["alone", "after-genuine-send", "beside-newer-send"])
@pytest.mark.parametrize("direct", [False, True], ids=["pooled", "direct"])
def test_a_late_proof_of_no_start_retracts_the_paused_send_in_the_public_census(
        tmp_path, scope, monkeypatch, direct, neighbour, asynchronous):
    """Pause leaves the sent Low request dispatched and its call closed; its sender later proves it never started.
    The real ledger releases it, the sender publishes that release through the bound observer (``llm_observability``),
    and the activity record (pooled RUNNING or the direct registry) retracts exactly that retained identity after its
    call closed: an earlier genuine send stays its one previous, a newer send stays current and only loses the
    disproven previous, the next attempt not proven unsent taking its place; a forged release of another call or
    task attempt changes nothing."""
    from dataclasses import replace

    from ouroboros.llm_observability import emit_main_call_state
    from ouroboros.physical_attempt_context import observe_dispatch
    from ouroboros.transport_custody import ProviderNotDispatched

    bench = _census_bench(tmp_path, monkeypatch, direct)
    meta, registry, owner, queue_, census = bench.meta, bench.registry, bench.owner, bench.queue, bench.census
    paused = ("root", 1, "call-x", "exec", "exec:round:1", 1)
    low = _low_context()
    request = ua.AttemptRequest(model="m", provider="test", reservation_usd=.2, physical_context=low)
    sent, release, outcome = threading.Event(), threading.Event(), {}

    def refused():
        raise ProviderNotDispatched("the transport proves generation never started")

    def send():
        sent.set()
        assert release.wait(10)
        refused()

    async def send_async():
        sent.set()
        await asyncio.to_thread(release.wait, 10)
        refused()

    closed = threading.Event()

    def close(exc):  # the loop's own closing frame of the paused call, as ``loop_llm_call`` emits it
        outcome["error"] = exc
        emit_main_call_state(queue_, paused, "failed", capture=ua.physical_attempt_capture_from_exception(exc))
        closed.set()

    async def attempt_async():
        try:
            await ua.execute_physical_attempt_async(request, send_async, extractor=_extract)
        except BaseException as exc:  # noqa: BLE001 - the test inspects the exact interruption
            close(exc)
            if (sender := getattr(exc, "model_sender_future", None)) is not None:
                await asyncio.wait_for(sender, 10)  # the abandoned sender settles before this loop ends

    def run():
        emit_main_call_state(queue_, paused, "started")
        try:
            with ua.usage_scope(scope), model_wait.operation_wait_scope(owner), receiver_abandonable(), \
                    observe_dispatch(lambda capture: emit_main_call_state(queue_, paused, "dispatched", capture=capture)):
                if asynchronous:
                    asyncio.run(attempt_async())
                else:
                    ua.execute_physical_attempt(request, send, extractor=_extract)
        except BaseException as exc:  # noqa: BLE001 - the test inspects the exact interruption
            close(exc)

    if neighbour in {"after-genuine-send", "beside-newer-send"}:  # an earlier call of this task attempt sent P in Max and was answered
        prior_id = ("root", 1, "call-w", "exec", "exec:round:0", 1)
        p = SimpleNamespace(state="dispatched", attempt_id="attempt-p", physical_context=replace(
            low, profile="owner_max", rendered_mode="max", mode_cause="", round_id="exec:round:0"))
        emit_main_call_state(queue_, prior_id, "started")
        emit_main_call_state(queue_, prior_id, "dispatched", capture=p)
        emit_main_call_state(queue_, prior_id, "finished", capture=SimpleNamespace(**{**vars(p), "state": "settled"}))
        assert census()["ledger_state"] == "settled"
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert sent.wait(10)
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        assert closed.wait(10)
        assert getattr(outcome.get("error"), "receiver_abandoned", False)
        held = census()
        # A task-local Low send is Low, temporarily, for the window, beside the owner's Max (21.11): named Low.
        assert (held["ledger_state"], held["applied"], held["books"], held["llm_call_id"]) == ("dispatched", "low", "body_map", "call-x")
        if neighbour == "after-genuine-send":
            assert (held["previous"]["attempt_id"], held["previous"]["applied"]) == ("attempt-p", "max")
        record = registry.get("root") if direct else None
        assert (record.active_llm_call if direct else meta.get("active_llm_call")) is None, "its call is closed"
        expected = {**held, "ledger_state": "released"}  # the same send, its time and its one previous kept
        if neighbour == "beside-newer-send":  # B is provisional; A is later released after B is released
            newer_id = ("root", 1, "call-y", "exec", "exec:round:2", 1)
            emit_main_call_state(queue_, newer_id, "started")
            b = SimpleNamespace(state="dispatched", attempt_id="attempt-b", physical_context=replace(
                low, profile="owner_max", rendered_mode="max", mode_cause="", round_id="exec:round:2"))
            emit_main_call_state(queue_, newer_id, "dispatched", capture=b)
            assert census()["previous"]["attempt_id"] == held["attempt_id"], "the next attempt not proven unsent is A"
            b_held = census()
            b_release = {**b_held, "ledger_state": "released"}
            queue_.put({"type": "main_llm_call_state", "task_id": "root", "task_attempt": 1,
                        "llm_call_id": "call-y", "execution_id": "exec", "round_id": "exec:round:2",
                        "call_attempt": 1, "phase": "dispatched", "context_attempt": b_release})
            after_b_release = census()
            assert after_b_release["ledger_state"] == "released"
            assert after_b_release["previous"]["attempt_id"] == held["attempt_id"], "A is still not proven unsent"
            # A's late proof arrives after B was released: it retracts A alone and P takes its place.
            queue_.put({"type": "main_llm_call_state", "task_id": "root", "task_attempt": 1,
                        "llm_call_id": "call-x", "execution_id": "exec", "round_id": "exec:round:1",
                        "call_attempt": 1, "phase": "dispatched",
                        "context_attempt": {**held, "ledger_state": "released"}})
            after_a_release = census()
            assert after_a_release == {**after_b_release, "previous": {
                key: value for key, value in held["previous"].items() if key != "previous"}}
            assert after_a_release["previous"]["attempt_id"] == "attempt-p"
            expected = after_a_release
        # Forged releases of the same attempt under another call or task attempt change nothing.
        for forged in ({"call_attempt": 2}, {"llm_call_id": "call-z"}, {"task_attempt": 2}):
            frame = {"type": "main_llm_call_state", "task_id": "root", "task_attempt": 1, "llm_call_id": "call-x",
                     "execution_id": "exec", "round_id": "exec:round:1", "call_attempt": 1, "phase": "dispatched",
                     "context_attempt": {**held, "ledger_state": "released"}, **forged}
            before = census()
            queue_.put(frame)
            assert census() == before, forged
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive()
    assert _until(lambda: attempt_rows_in_start_order(tmp_path)[0]["state"] == "released")
    assert len(attempt_rows_in_start_order(tmp_path)) == 1, "one physical send, released once"
    assert _until(lambda: census() == expected), (census(), expected)
    registry.clear()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("ending", ["a-settled", "a-unresolved", "a-unresolved-released", "a-released", "b-settled", "a-settled-first", "a-released-first"])
@pytest.mark.parametrize("direct", [False, True], ids=["pooled", "direct"])
def test_the_newest_request_not_proven_unsent_stands_in_the_census(tmp_path, scope, monkeypatch, direct, ending, asynchronous):
    """P settled in Max, A dispatched in Low and abandoned by Pause, B dispatched in Max and then released: the capsule's
    fact is the newest request not proven unsent, whichever way A's real sender ends and in whichever order the
    proofs arrive. A's outcome arrives through the real ledger and its own sender's observer, after its call closed."""
    from ouroboros.llm_observability import emit_main_call_state
    from ouroboros.physical_attempt_context import observe_dispatch
    from ouroboros.transport_custody import ProviderNotDispatched

    bench = _census_bench(tmp_path, monkeypatch, direct)
    census, queue_ = bench.census, bench.queue
    late = {"a-settled": "settled", "a-settled-first": "settled", "b-settled": "settled", "a-unresolved": "unresolved", "a-unresolved-released": "unresolved",
            "a-released": "released", "a-released-first": "released"}[ending]
    a_call = ("root", 1, "call-a", "exec", "exec:round:1", 1)
    sent, release, outcome, closed = threading.Event(), threading.Event(), {}, threading.Event()

    def conclude():
        if late == "released":
            raise ProviderNotDispatched("the transport proves generation never started")
        if late == "unresolved":
            raise RuntimeError("provider reset after the receiver left")
        return {"late": "answer"}

    def send():
        sent.set()
        assert release.wait(10)
        return conclude()

    async def send_async():
        sent.set()
        await asyncio.to_thread(release.wait, 10)
        return conclude()

    def close(exc):
        outcome["error"] = exc
        emit_main_call_state(queue_, a_call, "failed", capture=ua.physical_attempt_capture_from_exception(exc))
        closed.set()

    request = ua.AttemptRequest(model="m", provider="test", reservation_usd=.2, physical_context=_low_context())

    def prepared(reservation):
        outcome["reservation"] = reservation

    async def attempt_async():
        try:
            await ua.execute_physical_attempt_async(request, send_async, extractor=_extract, before_dispatch=prepared)
        except BaseException as exc:  # noqa: BLE001 - the test inspects the exact interruption
            close(exc)
            if (sender := getattr(exc, "model_sender_future", None)) is not None:
                await asyncio.wait_for(sender, 10)

    def run():
        emit_main_call_state(queue_, a_call, "started")
        try:
            with ua.usage_scope(scope), model_wait.operation_wait_scope(bench.owner), receiver_abandonable(), \
                    observe_dispatch(lambda capture: emit_main_call_state(queue_, a_call, "dispatched", capture=capture)):
                if asynchronous:
                    asyncio.run(attempt_async())
                else:
                    ua.execute_physical_attempt(request, send, extractor=_extract, before_dispatch=prepared)
        except BaseException as exc:  # noqa: BLE001 - the test inspects the exact interruption
            close(exc)

    p_call, b_call = ("root", 1, "call-p", "exec", "exec:round:0", 1), ("root", 1, "call-b", "exec", "exec:round:2", 1)
    p = SimpleNamespace(state="dispatched", attempt_id="attempt-p", physical_context=_low_context(
        profile="owner_max", rendered_mode="max", mode_cause="", round_id="exec:round:0"))
    b = SimpleNamespace(state="dispatched", attempt_id="attempt-b", physical_context=_low_context(
        profile="owner_max", rendered_mode="max", mode_cause="", round_id="exec:round:2"))
    emit_main_call_state(queue_, p_call, "started")
    emit_main_call_state(queue_, p_call, "dispatched", capture=p)
    emit_main_call_state(queue_, p_call, "finished", capture=SimpleNamespace(**{**vars(p), "state": "settled"}))
    thread = threading.Thread(target=run)
    thread.start()

    def a_state():
        return attempt_rows_in_start_order(tmp_path)[0]["state"]

    def finish_a():
        release.set()
        assert _until(lambda: a_state() == late), a_state()

    try:
        assert sent.wait(10)
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        assert closed.wait(10) and getattr(outcome.get("error"), "receiver_abandoned", False)
        held_a = census()
        assert (held_a["ledger_state"], held_a["applied"], held_a["books"], held_a["previous"]["attempt_id"]) == (
            "dispatched", "low", "body_map", "attempt-p")  # a task-local Low is named Low (21.11)
        emit_main_call_state(queue_, b_call, "started")
        emit_main_call_state(queue_, b_call, "dispatched", capture=b)
        held_b = census()
        assert (held_b["attempt_id"], held_b["ledger_state"]) == ("attempt-b", "dispatched")
        if ending.endswith("-first"):
            finish_a()
        if ending == "b-settled":
            emit_main_call_state(queue_, b_call, "finished", capture=SimpleNamespace(**{**vars(b), "state": "settled"}))
        else:
            emit_main_call_state(queue_, b_call, "dispatched", capture=SimpleNamespace(**{**vars(b), "state": "released"}))
        if not ending.endswith("-first"):
            finish_a()

        def settled_view():
            fact = census()
            if ending == "b-settled":
                return (fact["attempt_id"], fact["ledger_state"], "previous" in fact) == ("attempt-b", "settled", False)
            if fact["ledger_state"] != "released" or fact["attempt_id"] != "attempt-b":
                return False
            previous = fact.get("previous") or {}
            if late == "released":
                return (previous.get("attempt_id"), previous.get("applied")) == ("attempt-p", "max")
            return (previous.get("attempt_id"), previous.get("ledger_state"), previous.get("books")) == (
                held_a["attempt_id"], late, "body_map")

        assert _until(settled_view), census()
        fact = census()
        assert "previous" not in fact.get("previous", {}), "one level, never a chain"
        assert held_b["previous"]["attempt_id"] == held_a["attempt_id"], "dispatched attempts do not prune each other"
        if ending == "a-unresolved-released":
            # The real ledger permits a later unsent proof to replace uncertainty. An unresolved
            # capture is not a pruning barrier: after releasing A the genuine P must still be there.
            with ua.usage_scope(scope), observe_dispatch(
                    lambda capture: emit_main_call_state(queue_, a_call, "dispatched", capture=capture)):
                ua.release_attempt(outcome["reservation"], "before_dispatch_failed:late_proof", proven_unsent=True)
                ua._record_attempt_capture(outcome["reservation"], request, "released")
            assert a_state() == "released"
            assert census().get("previous", {}).get("attempt_id") == "attempt-p", census()
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive()
    bench.registry.clear()


def test_the_attempt_fold_keeps_only_what_can_still_be_the_answer():
    """The private newest-first projection behind the public fact: only a sender-settled capture ends what lies behind it;
    dispatched/unresolved attempts keep their fallback, a release is terminal and states only move forward."""
    from ouroboros.physical_attempt_context import attempt_view, fold_attempt

    def frame(attempt, state, call="c", **changes):
        return {"attempt_id": attempt, "ledger_state": state, "applied": "max", "observed_at": f"t-{attempt}", "task_attempt": 1,
                "llm_call_id": call, "execution_id": "e", "round_id": "r", "call_attempt": 1, **changes}

    held = fold_attempt([], frame("p", "settled", "c0"), active=True)
    for attempt, call in (("a", "c1"), ("b", "c2")):
        held = fold_attempt(held, frame(attempt, "dispatched", call), active=True)
    assert [e["attempt_id"] for e in held] == ["b", "a", "p"]
    # Dispatched neighbours stay; the public fact names the next one not proven unsent.
    assert attempt_view(held)["previous"]["attempt_id"] == "a"
    unresolved = fold_attempt(held, frame("a", "unresolved", "c1"), active=False)
    assert [e["attempt_id"] for e in unresolved] == ["b", "a", "p"]
    released_unknown = fold_attempt(unresolved, frame("a", "released", "c1"), active=False)
    assert attempt_view(released_unknown)["previous"]["attempt_id"] == "p"
    # A confirmed newest ends the fallback behind it.
    settled = fold_attempt(held, frame("b", "settled", "c2"), active=True)
    assert [e["attempt_id"] for e in settled] == ["b"] and "previous" not in attempt_view(settled)
    # Unknown older attempts and other calls cannot insert or change anything.
    assert fold_attempt(held, frame("late", "settled", "c1"), active=False) is None
    assert fold_attempt(held, frame("a", "settled", "c-other"), active=False) is None
    # A stale state never moves one backward; a settled send is never retracted; a release is terminal.
    a_settled = fold_attempt(held, frame("a", "settled", "c1"), active=False)
    assert fold_attempt(a_settled, frame("a", "dispatched", "c1"), active=False) is None
    assert fold_attempt(a_settled, frame("a", "released", "c1"), active=False) is None
    released = fold_attempt(held, frame("a", "released", "c1"), active=False)
    assert [e["attempt_id"] for e in released] == ["b", "p"], "a disproven middle attempt is not kept for another call"
    assert attempt_view(released)["previous"]["attempt_id"] == "p"
    # Beside its own call, a released attempt stays so a stale frame of that call cannot revive it.
    first = fold_attempt([], frame("x", "dispatched"), active=True)
    first = fold_attempt(first, frame("x", "released"), active=True)
    repaired = fold_attempt(first, frame("y", "dispatched"), active=True)
    assert [e["ledger_state"] for e in repaired] == ["dispatched", "released"]
    assert fold_attempt(repaired, frame("x", "dispatched"), active=True) is None
    # The time of a request is its first observation, and another task attempt's record is not inherited.
    live = fold_attempt([], frame("x", "dispatched"), active=True)
    assert fold_attempt(live, frame("x", "settled", observed_at="later"), active=True)[0]["observed_at"] == "t-x"
    assert [e["attempt_id"] for e in fold_attempt(released, frame("n", "dispatched", task_attempt=2), active=True)] == ["n"]
    # More than two overlaps, every release order: no cap may silently erase a possible fallback.
    from itertools import permutations

    for order in permutations("abc"):
        entries = fold_attempt([], frame("p", "settled", "c0"), active=True)
        for attempt in "abc":
            entries = fold_attempt(entries, frame(attempt, "dispatched", attempt), active=True)
        remaining = list("cba")
        for attempt in order:
            entries = fold_attempt(entries, frame(attempt, "released", attempt), active=False)
            remaining.remove(attempt)
            fact = attempt_view(entries)
            shown = fact.get("previous") if fact["ledger_state"] == "released" else fact
            assert shown["attempt_id"] == (remaining[0] if remaining else "p")


def _abandoned_refusal_rows(tmp_path, scope, release_reply):
    import json
    from dataclasses import replace

    from ouroboros.context_view_facts import REFUSED_SENDS_KEY
    from ouroboros.llm_observability import SendRefusals

    sent, release = threading.Event(), threading.Event()
    usage, outcome = {}, {}
    log_dir = tmp_path / "logs"
    tracker = SendRefusals(None, log_dir, None, {"task_id": "root", "llm_call_id": "c"}, usage=usage)

    def send():
        sent.set()
        assert release.wait(10)
        if isinstance(release_reply, BaseException):
            raise release_reply
        return release_reply

    thread, owner = _call(tmp_path, scope, send, outcome, tracker=tracker,
        request=replace(_request(), provider="openrouter", prompt_tokens_bounded_estimate=1000, max_completion_tokens=64))
    try:
        assert sent.wait(5)
        receiver = owner.answer_consumer_id
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        assert _until(lambda: "returned_at" in outcome)
        error = outcome["error"]
        assert isinstance(error, model_wait.ModelWaitInterrupted) and error.receiver_abandoned
        assert owner.answer_consumer_id != receiver
        assert tracker.close(error, usage) is None
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    error.model_sender_future.exception(timeout=5)  # join the sender's ordinary settlement and retention
    assert REFUSED_SENDS_KEY not in usage and "result" not in outcome
    [attempt] = attempt_rows_in_start_order(tmp_path)
    path = log_dir / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return attempt["attempt_id"], [row for row in rows if "refused_send" in row]


@pytest.mark.parametrize("refused", [True, False], ids=["size-refusal", "usable-answer"])
def test_a_late_body_refusal_is_logged_once_and_a_usable_late_answer_is_not(tmp_path, scope, refused):
    refusal = {"error": {"code": "context_length_exceeded",
                         "message": "prompt is too long: 90000 tokens > 80000 maximum"}}
    answer = {"choices": [{"message": {"content": "ok"}}], **refusal}  # the established body reader prefers this answer
    attempt_id, rows = _abandoned_refusal_rows(tmp_path, scope, refusal if refused else answer)
    if not refused:
        assert rows == []
        return
    assert len(rows) == 1 and rows[0]["type"] == "remote_context_overflow"
    assert rows[0]["settled_after_its_call"] is True and rows[0]["refused_send"]["physical_attempt_id"] == attempt_id
    assert rows[0]["refused_send"]["provider_counts"]["input"] == 90000


def test_a_late_typed_refusal_is_logged_once(tmp_path, scope):
    import json

    from tests._size_refusal import _sdk_error

    error = _sdk_error(400, json.dumps({"error": {"code": "context_length_exceeded",
        "message": "prompt is too long: 90000 tokens > 80000 maximum"}}).encode())
    attempt_id, rows = _abandoned_refusal_rows(tmp_path, scope, error)
    assert len(rows) == 1 and rows[0]["settled_after_its_call"] is True
    assert rows[0]["physical_attempt_id"] == attempt_id
    assert rows[0]["refused_send"]["host"]["input"] == 1000


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("ending", ["answer", "refusal", "not-started", "unknown"])
def test_abandoned_low_retirement_names_only_a_confirmed_physical_send(tmp_path, scope, asynchronous, ending):
    import hashlib
    import json
    from dataclasses import replace

    import httpx

    from ouroboros.llm_attempt import _attempt_request
    from ouroboros.loop_routes import first_contact_guard
    from ouroboros.request_wire_contract import physical_candidate_bytes
    from ouroboros.transport_custody import ProviderNotDispatched

    sent, release, closed, published = (threading.Event() for _ in range(4))
    owner = model_wait.TaskModelWait(task={"id": "root", "_attempt": 1}, drive_root=tmp_path,
                                     event_queue=None, worker_slot_held=True)
    usage, outcome, progress = {}, {}, []
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=SimpleNamespace()), unsent_max=None,
                          accumulated_usage=usage, drive_logs=tmp_path / "logs", task_id="root",
                          event_queue=None, emit_progress=lambda *entry, **row: progress.append((entry, row)))
    fact = {"index": 2, "cause": "messages", "turns": 1, "blocks": 2}
    record = {**fact, "round": 1}
    checkpoint = {"checkpoint_kind": "prompt_prefix_break", "round": 1, "reasoning_retired": fact}
    trial = SimpleNamespace(reprepared_low_retired=[(fact, record, checkpoint)])
    payload = {"model": "m", "messages": [{"role": "user", "content": "fixture Low"}]}
    wire = httpx.Request("POST", "https://provider.invalid/generate", content=physical_candidate_bytes(payload))
    with ua.bind_physical_attempt_context(_low_context()):
        request = replace(_attempt_request({"provider": "test"}, json.loads(wire.content)),
                          reservation_usd=.2, allow_live_fetch=False)

    def conclude():
        if ending == "not-started":
            raise ProviderNotDispatched("the fixture proves no provider send")
        if ending == "unknown":
            raise RuntimeError("outcome unknown after transport loss")
        if ending == "refusal":
            raise httpx.HTTPStatusError("request refused", request=wire, response=httpx.Response(400, request=wire))
        return {"choices": [{"message": {"content": "late fixture answer"}}]}

    def send():
        sent.set()
        assert release.wait(10)
        return conclude()

    async def send_async():
        sent.set()
        assert await asyncio.to_thread(release.wait, 10)
        return conclude()

    def admit(hint):
        assert hint.for_low(hint(lambda _: True), trial)(request)

    def closed_guard(error):
        outcome["error"] = error
        sender = getattr(error, "model_sender_future", None)
        if sender is not None:
            sender.add_done_callback(lambda _: published.set())
        closed.set()
        return sender

    async def call_async():
        try:
            with first_contact_guard(ctx) as hint:
                admit(hint)
                await ua.execute_physical_attempt_async(request, send_async, extractor=_extract)
        except BaseException as error:  # assert the real receiver interruption below
            if sender := closed_guard(error):
                await asyncio.wait_for(sender, 10)

    def run():
        with ua.usage_scope(scope), model_wait.operation_wait_scope(owner), receiver_abandonable():
            if asynchronous:
                asyncio.run(call_async())
                return
            try:
                with first_contact_guard(ctx) as hint:
                    admit(hint)
                    ua.execute_physical_attempt(request, send, extractor=_extract)
            except BaseException as error:
                closed_guard(error)

    def retirements():
        path = ctx.drive_logs / "events.jsonl"
        return [row for line in path.read_text().splitlines()
                if "reasoning_retired" in (row := json.loads(line))] if path.exists() else []

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert sent.wait(5), outcome.get("error")
        owner_pause.install_fence(tmp_path, "root", request_id="pause")
        assert closed.wait(5) and getattr(outcome["error"], "receiver_abandoned", False)
        assert retirements() == [] and usage == {} and progress == []
        assert attempt_rows_in_start_order(tmp_path)[0]["state"] == "dispatched"
        usage["new_round"] = True  # no late update may touch the receiver's usage
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive() and published.wait(5)
    [attempt] = attempt_rows_in_start_order(tmp_path)  # the receipt cannot start another send
    assert attempt["candidate_raw_sha256"] == hashlib.sha256(wire.content).hexdigest()
    assert attempt["state"] == {"answer": "settled", "refusal": "unresolved",
                                 "not-started": "released", "unknown": "unresolved"}[ending]
    assert usage == {"new_round": True} and progress == []
    rows = retirements()
    if ending in {"answer", "refusal"}:
        [row] = rows
        assert row["type"] == "task_checkpoint" and row["checkpoint_kind"] == "prompt_prefix_break"
        assert row["task_id"] == "root" and row["physical_attempt_id"] == attempt["attempt_id"]
        assert row["settled_after_its_call"] is True and row["reasoning_retired"] == fact
    else:
        assert rows == []
