"""Retried on Standard: a work's own Standard retry after a typed refusal before generation, marked once its provider
answered that send (its stream's first answer before its end too), kept for that exact work attempt (a first stored 0
too) and never sent to a Place. Beside it and apart from it, Last call: the receipt of a Main call its provider
answered, or none, on that call's terminal frame."""

import asyncio
import json
import queue
from types import SimpleNamespace

import httpx
import pytest
import requests

from ouroboros import llm_claudexor as cx
from ouroboros import terminal_projection
from ouroboros._usage_response import UnusableReplyError
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.lead_fact import (PROCESSING_LAST_KEY, RECEIPT_FIELDS, STANDARD_RETRY_KEY, owner_only_execution,
                                 processing_fields)
from ouroboros.llm_attempt import ProcessingNotStarted
from ouroboros.llm_observability import NO_NEW_ANSWER, failed_call_last, standard_retry_marker
from ouroboros.llm_stream import IncompleteProviderStream
from ouroboros.observability import call_manifest_path
from ouroboros.task_finalization import model_execution_projection, prepare_terminal_send_event
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.transport_custody import (note_standard_retry_answer, provider_answered, standard_retry_attempt,
                                         standard_retry_sink)
from tests._api_provider_testing import transport as transport  # the direct SDK and native lane these tests request
from tests._live_world import host_world as host_world  # a Live Talk call's host and its task
from tests._native_model_testing import MODEL, receipt, refusal, result, setup as setup  # the Claudexor engine
from tests._usage_store_testing import ledger_rows
from tests._web_search_testing import (  # built-in search: its stream doubles and the fixtures these tests request
    _FakeStream, _make_completed_event, _make_event, ctx as ctx, mock_openai as mock_openai, patch_env as patch_env,
)

_HTTP = httpx.Request("POST", "https://provider.invalid/v1/chat/completions")


def _answered(status):
    """The provider's HTTP answer to the send, as an SDK raises it: its response rides the error."""
    error = RuntimeError(f"provider answered {status}")
    error.status_code, error.response = status, httpx.Response(status, request=_HTTP)
    return error


def _local(status):
    """A local failure that merely carries a number: no response was received."""
    error = RuntimeError(f"local failure {status}")
    error.status_code = status
    return error


def _lane_answer(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError("lane refusal", response=response)


def _caused(inner):
    try:
        raise ValueError("wrapped") from inner
    except ValueError as error:
        return error


def _engine_answered():
    """Claudexor's typed terminal once its provider answered (``response_received``): no HTTP response rides it."""
    error = RuntimeError("the engine's terminal after its provider answered")
    error.provider_response_received = True
    return error


def _with_usage(error, processing):
    """A failed send carrying its call's usage and so its processing receipt, as a lane attaches them."""
    error.usage = {"processing": processing}
    return error


def _marks(events):
    return [frame["task_attempt"] for frame in list(events.queue) if frame.get("type") == "processing_standard_retry"]


class _Witness(queue.Queue):
    """The host's queue: as each Standard retry frame reaches it, what its work's canonical task document says."""

    def __init__(self, root):
        super().__init__()
        self.root, self.read = root, []

    def put(self, item, block=True, timeout=None):
        if isinstance(item, dict) and item.get("type") == "processing_standard_retry":
            stored = load_task_result(self.root, item["task_id"]) or {}
            self.read.append(stored.get(terminal_projection.STANDARD_RETRY_FIELD))
        super().put(item, block, timeout)


def _sink(attempt=3):
    """A bound sink as the solve's marker is: what each answered Standard retry records, for its work attempt."""
    seen = []

    def mark():
        seen.append(attempt)
    mark.task_attempt = attempt
    return mark, seen


@pytest.mark.parametrize(("state", "error", "answered"), [
    (None, lambda: None, False), ("reserved", lambda: None, False), ("released", lambda: _answered(400), False),
    ("settled", lambda: None, True), ("settled", lambda: _answered(400), True),
    ("unresolved", lambda: _caused(_answered(503)), True), ("settled", lambda: _lane_answer(429), True),
    ("unresolved", lambda: _local(429), False), ("unresolved", lambda: TimeoutError("local deadline"), False),
    ("unresolved", lambda: IncompleteProviderStream("the stream started, then broke"), True),
    ("settled", lambda: _caused(_engine_answered()), True),
    ("unresolved", lambda: _with_usage(_local(429), {**receipt("economy", "flex", "unknown"), "observedNative": []}),
     False),
], ids=["no_capture", "reserved", "never_sent", "answer", "http_refusal", "chained_http", "lane_http",
        "local_number", "local_deadline", "stream_started", "engine_answer", "receipt_alone"])
def test_only_positive_evidence_says_the_provider_answered(state, error, answered):
    capture = None if state is None else SimpleNamespace(state=state)
    assert provider_answered(capture, error()) is answered


def _ok(**_candidate):
    return SimpleNamespace(model_dump=lambda: {"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                               "usage": {"cost": 0}})


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("refused", "second", "marks"), [
    (True, lambda: None, 1), (True, lambda: _answered(400), 1), (True, lambda: _local(429), 0),
    (True, lambda: TimeoutError("local deadline after dispatch"), 0), (False, lambda: None, 0),
], ids=["answer", "http_refusal", "local_number", "local_deadline", "ordinary_send"])
def test_a_direct_standard_retry_marks_its_work_once_its_provider_answered(transport, asynchronous, refused, second,
                                                                            marks):
    _root, client, _sent = transport
    target = {**client._resolve_remote_target("openai::same-model"), "processing_preference": "economy"}
    payload = client._build_remote_kwargs(target, [{"role": "user", "content": "input"}], "high", 123, "auto", None, None)
    tiers, failure = [], second()

    def create(**candidate):
        tiers.append(candidate.get("service_tier"))
        if refused and len(tiers) == 1:
            raise ProcessingNotStarted(RuntimeError("typed no-start receipt"), reason="capacity")
        if failure is not None:
            raise failure
        return _ok()

    async def create_async(**candidate):
        return create(**candidate)

    mark, seen = _sink()
    with standard_retry_sink(mark):
        try:
            if asynchronous:
                asyncio.run(client._create_chat_completion_with_retries_async(create_async, payload, target))
            else:
                client._create_chat_completion_with_retries(create, payload, target)
        except Exception:
            assert failure is not None
    assert tiers == (["flex", "default"] if refused else ["flex"]) and seen == [3] * marks


def test_the_anthropic_lane_marks_its_standard_retry_and_never_a_fast_answer(transport, monkeypatch):
    _root, client, sent = transport
    answering = requests.post  # the fixture's own provider

    def refuse_once(url, **kwargs):
        if not sent:
            sent.append({"payload": kwargs["json"]})
            body = {"error": {"type": "rate_limit_error", "message": "Fast rate limit"}}
            return SimpleNamespace(status_code=429, text=json.dumps(body), reason="Too Many Requests", url=url,
                                   json=lambda: body)
        return answering(url, **kwargs)

    monkeypatch.setattr("requests.post", refuse_once)
    mark, seen = _sink()
    with standard_retry_sink(mark):
        client.chat([{"role": "user", "content": "same input"}], "anthropic::test-model", processing_preference="fast")
        assert [entry["payload"]["speed"] for entry in sent] == ["fast", "standard"] and seen == [3]
        client.chat([{"role": "user", "content": "same input"}], "anthropic::test-model", processing_preference="fast")
    assert sent[-1]["payload"]["speed"] == "fast" and seen == [3]
    client.chat([{"role": "user", "content": "again"}], "anthropic::test-model", processing_preference="fast")
    assert seen == [3], "a call outside the solve send (Safety, a review) has no sink"


def _chunk(delta=None, *, finish=None, usage=None):
    """One frame of an OpenAI-compatible stream: a delta and its finish, or the closing usage."""
    frame = {"id": "reply", "object": "chat.completion.chunk", "created": 0, "model": "same-model",
             "choices": [] if usage else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    return f"data: {json.dumps({**frame, **({'usage': usage} if usage else {})})}\n\n".encode()


def _parts(look):
    """A streamed answer: its first delta, then a wait (``look``) before the rest of it and its end."""
    yield _chunk({"role": "assistant", "content": "partial"})
    look()
    yield _chunk({"content": " answer"}, finish="stop")
    yield _chunk(usage={"prompt_tokens": 10, "completion_tokens": 2, "cost": 0})
    yield b"data: [DONE]\n\n"


async def _async_parts(look):
    for part in _parts(look):
        yield part


class _StatusOnly:
    """A stream double that merely states a status: no HTTP response proves that its provider answered."""

    def __init__(self, parts):
        self.status_code, self.headers, self.parts = 200, {}, parts

    def iter_bytes(self):
        return self.parts

    def aiter_bytes(self):
        return self.parts

    def close(self):
        return None

    async def aclose(self):
        return None


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("refused", "real", "early", "marks"), [
    (True, True, [3], [3]), (True, False, [], [3]), (False, True, [], []),
], ids=["retry_stream", "status_only_double", "ordinary_stream"])
def test_a_streamed_standard_retry_marks_its_work_at_its_first_answer(transport, asynchronous, refused, real, early,
                                                                        marks):
    """The retry's stream answers a first delta, then waits: its real HTTP response marks the work then, before its
    end. A double that only states a status proves nothing until its attempt ends; a stream no Standard retry sent
    marks nothing."""
    _root, client, _sent = transport
    target = {**client._resolve_remote_target("openai::same-model"), "processing_preference": "economy"}
    payload = client._build_remote_kwargs(target, [{"role": "user", "content": "input"}], "high", 123, "auto", None,
                                          None, stream=True)
    events, tiers, during = queue.Queue(), [], []
    parts = (_async_parts if asynchronous else _parts)(lambda: during.append(_marks(events)))

    def create(**candidate):
        tiers.append(candidate.get("service_tier"))
        if refused and len(tiers) == 1:
            raise ProcessingNotStarted(RuntimeError("typed no-start receipt"), reason="capacity")
        return SimpleNamespace(response=httpx.Response(200, request=_HTTP, content=parts, headers={
            "Content-Type": "text/event-stream"}) if real else _StatusOnly(parts))

    async def create_async(**candidate):
        return create(**candidate)

    with standard_retry_sink(standard_retry_marker({"_task_attempt": 3}, events, "work")):
        if asynchronous:
            asyncio.run(client._create_chat_completion_with_retries_async(create_async, payload, target))
        else:
            client._create_chat_completion_with_retries(create, payload, target)
    assert tiers == (["flex", "default"] if refused else ["flex"])
    assert during == [early] and _marks(events) == marks


def _event(kind, **body):
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **body})}\n\n".encode()


def _native_parts(look):
    """A native Messages stream: its first text delta, then a wait (``look``) before the rest of it and its end."""
    yield _event("message_start", message={"id": "msg", "type": "message", "role": "assistant", "model": "test-model",
                                           "content": [], "stop_reason": None,
                                           "usage": {"input_tokens": 10, "output_tokens": 0, "speed": "standard"}})
    yield _event("content_block_start", index=0, content_block={"type": "text", "text": ""})
    yield _event("content_block_delta", index=0, delta={"type": "text_delta", "text": "partial"})
    look()
    yield _event("content_block_delta", index=0, delta={"type": "text_delta", "text": " answer"})
    yield _event("content_block_stop", index=0)
    yield _event("message_delta", delta={"stop_reason": "end_turn"}, usage={"output_tokens": 2})
    yield _event("message_stop")


class _Socket:
    """A native ``requests`` stream's raw socket: one part per read."""

    def __init__(self, parts):
        self.parts = parts

    def read(self, *_size):
        return next(self.parts, b"")

    def close(self):
        return None


def test_the_anthropic_lane_marks_its_streamed_standard_retry_at_its_first_answer(transport, monkeypatch):
    _root, client, sent = transport
    events, during = queue.Queue(), []

    def post(url, **kwargs):
        sent.append({"payload": kwargs["json"]})
        if len(sent) == 1:
            body = {"error": {"type": "rate_limit_error", "message": "Fast rate limit"}}
            return SimpleNamespace(status_code=429, text=json.dumps(body), reason="Too Many Requests", url=url,
                                   json=lambda: body)
        answer = requests.Response()
        answer.status_code, answer.url, answer.reason = 200, url, "OK"
        answer.headers["Content-Type"] = "text/event-stream"
        answer.raw = _Socket(_native_parts(lambda: during.append(_marks(events))))
        return answer

    monkeypatch.setattr("requests.post", post)
    with standard_retry_sink(standard_retry_marker({"_task_attempt": 3}, events, "work")):
        client.chat([{"role": "user", "content": "same input"}], "anthropic::test-model", processing_preference="fast",
                    stream=True)
    assert [entry["payload"]["speed"] for entry in sent] == ["fast", "standard"]
    assert during == [[3]] and _marks(events) == [3]


@pytest.fixture
def engine(setup, monkeypatch):  # the Claudexor fixture with a Processing-capable source
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "")
    monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "{}")
    monkeypatch.setattr(cx, "model_sources", lambda **kwargs: {
        "sources": [{"id": "codex", "processingPreferences": ["standard", "fast", "economy"]}]})
    return setup


def _requests(root, gateway):
    return [json.loads(call_manifest_path(root, "task-one", f"{key}_model_request").read_text(encoding="utf-8"))
            for _payload, key in gateway.uploads]


def _repair(client, gateway, attempt=None):
    gateway.results += [refusal(), {**result(), "processing": receipt()}]
    gateway.dispatch += ["response_received"] * 2
    mark, seen = _sink(attempt)
    with standard_retry_sink(mark if attempt is not None else None):
        client.chat(messages=[{"role": "user", "content": "input"}], model=MODEL, processing_preference="economy")
    return seen


@pytest.mark.parametrize("attempt", [0, 2])
def test_a_claudexor_repair_marks_its_work_and_its_request_keeps_that_attempt(engine, attempt):
    root, gateway, client = engine
    gateway.results, gateway.dispatch = [], []
    assert _repair(client, gateway, attempt) == [attempt]
    assert _repair(client, gateway) == []  # Safety or a review: an answered repair outside the solve send
    first, second, unbound_first, unbound_second = _requests(root, gateway)
    assert second["standard_retry"] == attempt
    assert all("standard_retry" not in request for request in (first, unbound_first, unbound_second))


def test_an_unanswered_claudexor_repair_marks_nothing_live_or_on_recovery(engine, monkeypatch):
    root, gateway, client = engine
    gateway.results, gateway.dispatch = [refusal(), result(outcome="unknown")], ["response_received", "unknown"]
    mark, seen = _sink(3)
    with standard_retry_sink(mark), pytest.raises(cx.ClaudexorModelError):
        client.chat(messages=[{"role": "user", "content": "input"}], model=MODEL, processing_preference="economy")
    assert seen == [] and _requests(root, gateway)[1]["standard_retry"] == 3
    write_task_result(root, "task-one", "failed", root_task_id="task-one", task_attempt=3, chat_id=7,
                      model_execution={"source": "not_observed"})
    monkeypatch.setattr(terminal_projection, "_refresh_card", lambda *_a: pytest.fail("nothing to repaint"))
    unknown = next(row for row in reversed(ledger_rows(root)) if row["attempt_id"] == gateway.uploads[1][1])
    assert cx.recover_model_attempt(root, unknown, gateway_factory=lambda *_a: gateway)[0] == "abandoned"
    assert load_task_result(root, "task-one")["model_execution"] == {"source": "not_observed"}


@pytest.mark.parametrize(("sent", "status", "recorded", "marked"), [
    (2, "completed", 2, True), (0, "failed", 0, True), (2, "completed", 3, False), (2, "running", 2, False),
    (0, "completed", None, False),
], ids=["its_attempt", "exact_zero", "another_attempt", "still_running", "attempt_unknown"])
def test_recovery_marks_only_the_ended_attempt_that_sent_the_retry(engine, monkeypatch, sent, status, recorded,
                                                                   marked):
    """``recover_model_attempt`` never calls ``finish``: the request record names the attempt the answer belongs to."""
    root, gateway, client = engine
    gateway.results, gateway.dispatch = [], []
    _repair(client, gateway, sent)
    write_task_result(root, "task-one", status, root_task_id="task-one", chat_id=7,
                      model_execution={"source": "usable_solve_response"},
                      **({} if recorded is None else {"task_attempt": recorded}))
    repainted = []
    monkeypatch.setattr(terminal_projection, "_refresh_card", lambda _root, row, attempt: repainted.append(attempt))
    retried = next(row for row in reversed(ledger_rows(root)) if row["attempt_id"] == gateway.uploads[1][1])
    recovered = cx.recover_model_attempt(root, retried, gateway_factory=lambda *_a: pytest.fail("read the retained answer"))
    assert recovered[0] == "settled"
    stored = load_task_result(root, "task-one")["model_execution"]
    assert stored == {"source": "usable_solve_response", **({"standard_retry": True} if marked else {})}
    assert repainted == ([sent] if marked else [])


@pytest.mark.parametrize("spoiled", ["expired", "unreadable", "malformed"])
def test_the_engines_typed_answer_marks_the_retry_whatever_its_body(engine, monkeypatch, spoiled):
    """The engine's ``response_received`` on the repair's own operation is its provider's answer: neither the live
    receiver nor recovery waits for a usable body, and their settlement rules stay as they were."""
    root, gateway, client = engine
    gateway.results, gateway.dispatch = [refusal(), {**result(), "processing": receipt()}], ["response_received"] * 2
    detail, read = gateway.detail, gateway.get_model_result

    def spoiled_detail(index):
        value = detail(index)
        return {**value, "response": {"state": "expired"}} if index == 1 and spoiled == "expired" else value

    def spoiled_read(operation_id, **kwargs):
        if operation_id == "op-1" and spoiled == "unreadable":
            raise ClaudexorUnavailable("model_result_missing", "the result is gone", status_code=404)
        return b'{"outcome": ' if operation_id == "op-1" else read(operation_id, **kwargs)

    gateway.detail, gateway.get_model_result = spoiled_detail, spoiled_read
    mark, seen = _sink(2)
    with standard_retry_sink(mark), pytest.raises((cx.ClaudexorModelError, ValueError)) as failed:
        client.chat(messages=[{"role": "user", "content": "input"}], model=MODEL, processing_preference="economy")
    assert seen == [2] and _requests(root, gateway)[1]["standard_retry"] == 2
    if spoiled != "malformed":  # a lost body: the engine's typed answer, no receipt, clears the older Last call
        last = {PROCESSING_LAST_KEY: receipt()}
        assert failed_call_last(failed.value, last) is None and last[PROCESSING_LAST_KEY] is None
    write_task_result(root, "task-one", "failed", root_task_id="task-one", task_attempt=2, chat_id=7,
                      model_execution={"source": "not_observed"})  # as if its live mark never reached the host
    repainted = []
    monkeypatch.setattr(terminal_projection, "_refresh_card", lambda _root, row, attempt: repainted.append(attempt))
    retried = next(row for row in reversed(ledger_rows(root)) if row["attempt_id"] == gateway.uploads[1][1])
    # A malformed body was retained with its typed receipt (read offline); the others are read from the engine again.
    engine_read = (lambda *_a: pytest.fail("read the retained receipt")) if spoiled == "malformed" else lambda *_a: gateway
    if spoiled == "expired":
        assert cx.recover_model_attempt(root, retried, gateway_factory=engine_read)[0] == "abandoned"
    else:
        with pytest.raises((ClaudexorUnavailable, ValueError)):
            cx.recover_model_attempt(root, retried, gateway_factory=engine_read)
    assert load_task_result(root, "task-one")["model_execution"] == {"source": "not_observed", "standard_retry": True}
    assert repainted == [2]


def test_recovery_keeps_a_retained_answer_whatever_a_later_read(engine, monkeypatch):
    """An earlier recovery kept the engine's ``response_received`` beside no body while its store refused the mark; a
    later recovery whose engine read fails still marks that attempt from the kept answer, and still ends with that
    read's own failure."""
    root, gateway, client = engine
    gateway.results, gateway.dispatch = [refusal(), {**result(), "processing": receipt()}], ["response_received"] * 2
    detail = gateway.detail
    gateway.detail = lambda index: {**detail(index), "response": {"state": "expired"}} if index == 1 else detail(index)
    with standard_retry_sink(_sink(2)[0]), pytest.raises((cx.ClaudexorModelError, ValueError)):
        client.chat(messages=[{"role": "user", "content": "input"}], model=MODEL, processing_preference="economy")
    write_task_result(root, "task-one", "failed", root_task_id="task-one", task_attempt=2, chat_id=7,
                      model_execution={"source": "not_observed"})
    repainted = []
    monkeypatch.setattr(terminal_projection, "_refresh_card", lambda _root, row, attempt: repainted.append(attempt))
    retried = next(row for row in reversed(ledger_rows(root)) if row["attempt_id"] == gateway.uploads[1][1])
    with monkeypatch.context() as refused:  # that pass's store refused the mark; its read kept the answer
        refused.setattr(terminal_projection, "mark_standard_retry", lambda *_a, **_kw: {})
        assert cx.recover_model_attempt(root, retried, gateway_factory=lambda *_a: gateway)[0] == "abandoned"
    assert load_task_result(root, "task-one")["model_execution"] == {"source": "not_observed"} and not repainted
    gateway.read_error = True  # the engine's control read fails now
    with pytest.raises(ClaudexorUnavailable, match="control failed"):
        cx.recover_model_attempt(root, retried, gateway_factory=lambda *_a: gateway)
    assert load_task_result(root, "task-one")["model_execution"] == {"source": "not_observed", "standard_retry": True}
    assert repainted == [2]


@pytest.mark.parametrize(("second", "marks"), [
    (lambda: _FakeStream([_make_event("response.output_text.delta", delta="answer"), _make_completed_event()]), 1),
    (lambda: _answered(400), 1), (lambda: _local(400), 0),
], ids=["stream", "http_refusal", "local_number"])
def test_builtin_web_search_marks_its_answered_standard_retry(ctx, patch_env, mock_openai, monkeypatch, second, marks):
    from ouroboros.tools import search

    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "economy")
    monkeypatch.setenv("OUROBOROS_WEBSEARCH_BACKEND", "openai")
    refused = _local(429)
    refused.body = {"error": {"code": "resource_unavailable", "param": "service_tier"}}
    mock_openai.responses.create.side_effect = [refused, second()]
    ctx._standard_retry_mark, seen = _sink()
    search._web_search(ctx, "same query")
    assert [call.kwargs["service_tier"] for call in mock_openai.responses.create.call_args_list] == ["flex", "default"]
    assert seen == [3] * marks


def test_the_loop_exit_drops_its_web_search_sink(tmp_path):
    """``run_llm_loop`` binds its web_search sink on its context; its exit drops it with the loop's trace."""
    from ouroboros.loop_budget import _LoopExitContext, _cleanup_loop_resources

    owner = SimpleNamespace(_standard_retry_mark=_sink()[0], _execution_trace={"round": 1})
    _cleanup_loop_resources(None, _LoopExitContext(
        tools=SimpleNamespace(_ctx=SimpleNamespace(drive_root=tmp_path, task_metadata={})), drive_root=None, task_id="",
        event_queue=None, drive_logs=tmp_path / "logs", accumulated_usage={}, llm_trace={}, trace_ctx=owner))
    assert owner._standard_retry_mark is None and owner._execution_trace is None


def test_the_marker_records_its_own_attempt_once_an_exact_zero_too():
    events, usage = queue.Queue(), {"_task_attempt": 0}
    mark = standard_retry_marker(usage, events, "work")
    with standard_retry_sink(mark):
        assert standard_retry_attempt() == 0
        note_standard_retry_answer()
        note_standard_retry_answer()
    assert standard_retry_attempt() is None and usage[STANDARD_RETRY_KEY] == 0
    assert list(events.queue) == [{"type": "processing_standard_retry", "task_id": "work", "task_attempt": 0}]
    for unknown in (None, -1, "0", True):
        quiet = {"_task_attempt": unknown}
        standard_retry_marker(quiet, events, "work")()
        assert STANDARD_RETRY_KEY not in quiet
    assert events.qsize() == 1

    def broken():
        raise RuntimeError("sink failed")
    with standard_retry_sink(broken):
        note_standard_retry_answer()  # the send goes on


def test_only_the_solve_send_hears_the_mark(tmp_path):
    from ouroboros.loop_llm_call import call_llm_with_retry

    class Solve:
        def chat(self, **_kwargs):
            note_standard_retry_answer()  # what an answered Standard retry inside this send reports
            return {"content": "done", "tool_calls": []}, {"response_finish_reason": "stop"}

    logs, events, usage = tmp_path / "logs", queue.Queue(), {}
    logs.mkdir()
    message, _cost = call_llm_with_retry(Solve(), [{"role": "user", "content": "check"}], "fixture/model", None,
                                         "medium", 1, logs, "work", 1, events, usage, task_attempt=0)

    def frames():
        return [frame for frame in list(events.queue) if frame.get("type") == "processing_standard_retry"]
    assert message["content"] == "done" and usage[STANDARD_RETRY_KEY] == 0
    assert frames() == [{"type": "processing_standard_retry", "task_id": "work", "task_attempt": 0}]
    note_standard_retry_answer()  # a tool, Safety or a review after the send: no sink is bound there
    assert standard_retry_attempt() is None and len(frames()) == 1


@pytest.mark.parametrize(("stored", "kept"), [(0, 0), (2, None)], ids=["its_attempt", "a_later_attempt"])
def test_a_solve_sends_answered_retry_is_stored_on_its_work_before_its_frame(tmp_path, stored, kept):
    """A worker that dies once its frame left still leaves the mark: the send's own attempt (a first direct turn's 0)
    is its work's fact on the canonical row its own task drive anchors to before the frame reaches the host. A later
    attempt's row stays as it is; the frame still names the send's attempt for the host's handler to judge."""
    from ouroboros import model_wait
    from ouroboros.loop_llm_call import call_llm_with_retry
    from ouroboros.task_status import execution_owner_record

    class Solve:
        def chat(self, **_kwargs):
            note_standard_retry_answer()  # its provider answered the host's Standard resend inside this send
            return {"content": "done", "tool_calls": []}, {"response_finish_reason": "stop"}

    drive = tmp_path / "task_drives" / "turn"  # the work's own drive; its row lives in the root it anchors to
    (drive / "logs").mkdir(parents=True)
    owner = execution_owner_record(tmp_path, {"id": "turn"}, "direct")  # its host's stamp: this root, attempt 0
    write_task_result(tmp_path, "turn", "running", root_task_id="turn", task_attempt=stored,
                      execution_owner={**owner, "task_attempt": stored})
    events, usage = _Witness(tmp_path), {}
    token = model_wait._CURRENT.set(SimpleNamespace(task_id="turn", attempt=1, tool_context=SimpleNamespace(
        task_id="turn", task_attempt=None, task_metadata={"_execution_owner": owner})))
    try:
        call_llm_with_retry(Solve(), [{"role": "user", "content": "check"}], "fixture/model", None, "medium", 1,
                            drive / "logs", "turn", 1, events, usage)
    finally:
        model_wait._CURRENT.reset(token)
    assert usage[STANDARD_RETRY_KEY] == 0 and _marks(events) == [0] and events.read == [kept]
    assert load_task_result(tmp_path, "turn").get(terminal_projection.STANDARD_RETRY_FIELD) == kept


@pytest.mark.parametrize("owned", [True, False], ids=["its_attempt", "attempt_unknown"])
def test_a_live_talk_marks_its_own_search_retry_and_drops_its_sink(host_world, patch_env, mock_openai, monkeypatch,
                                                                   owned):
    """A call's ordinary tools run under its own marker: its built-in web_search's answered Standard retry marks the
    call's exact attempt (a first 0) on its row before its host frame and in its ended usage, and nothing after the
    call marks it. A call whose attempt its host never stamped marks nothing."""
    from ouroboros import call_peers
    from ouroboros.task_status import execution_owner_record
    from ouroboros.tools import search

    host, root = host_world.host, host_world.env.drive_root
    ctx = host.ctx
    if owned:  # its host's stamp, on its context and its row
        stamp = execution_owner_record(root, {"id": ctx.task_id}, "direct")
        monkeypatch.setitem(ctx.task_metadata, "_execution_owner", stamp)
        write_task_result(root, ctx.task_id, "running", task_attempt=0, execution_owner=stamp)
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "economy")
    monkeypatch.setenv("OUROBOROS_WEBSEARCH_BACKEND", "openai")
    refused = _local(429)
    refused.body = {"error": {"code": "resource_unavailable", "param": "service_tier"}}
    mock_openai.responses.create.side_effect = [refused, _FakeStream([
        _make_event("response.output_text.delta", delta="answer"), _make_completed_event()])]
    monkeypatch.setattr(call_peers, "get_hub", lambda _call_id: host.hub)
    monkeypatch.setattr(call_peers, "close_hub", lambda *_a, **_kw: None)
    bound = []

    async def searching(_port):
        bound.append(ctx._standard_retry_mark is not None)
        await asyncio.to_thread(search._web_search, ctx, "same query")

    monkeypatch.setitem(host.turn.feature, "handler", searching)
    events = _Witness(root)
    _words, usage, _trace = host.turn.run(ctx, host.messages, host.tools, task=host.task, initial_effort="",
                                          event_queue=events)
    assert bound == [True] and ctx._standard_retry_mark is None
    assert [call.kwargs["service_tier"] for call in mock_openai.responses.create.call_args_list] == ["flex", "default"]
    assert usage.get(STANDARD_RETRY_KEY) == (0 if owned else None) and _marks(events) == ([0] if owned else [])
    assert events.read == ([0] if owned else [])


@pytest.mark.parametrize(("failure", "last"), [
    (lambda fresh: _with_usage(_answered(502), fresh), "fresh"),
    (lambda fresh: _caused(_with_usage(_answered(429), fresh)), "fresh"),
    (lambda fresh: _with_usage(RuntimeError("an engine failure whose receipt saw its tier"), fresh), "fresh"),
    (lambda fresh: UnusableReplyError("unusable", {}, {"processing": fresh}), "fresh"),
    (lambda _fresh: _answered(502), None), (lambda _fresh: _engine_answered(), None),
    (lambda _fresh: _lane_answer(503), None), (lambda _fresh: UnusableReplyError("unusable", {}, {}), None),
    (lambda _fresh: IncompleteProviderStream("the stream started, then broke"), None),
    (lambda fresh: _with_usage(RuntimeError("no answer"), {**fresh, "observed": "unknown", "observedNative": []}),
     "older"),
    (lambda _fresh: _local(429), "older"), (lambda _fresh: TimeoutError("local deadline"), "older"),
], ids=["http_with_receipt", "chained_http_with_receipt", "receipt_saw_its_tier", "unusable_reply",
        "http_without_receipt", "engine_answer", "lane_answer", "unusable_without_receipt", "stream_started",
        "unknown_receipt_alone", "local_number", "local_deadline"])
def test_a_failed_main_call_replaces_its_last_call_only_once_its_provider_answered(failure, last):
    """Typed proof of an answer (HTTP, stream, the engine's, an unusable reply or a tier the receipt saw) puts that
    answer's own receipt in Last call, or clears it; a receipt that saw nothing is no answer: the older one stays."""
    older, fresh = receipt(), receipt("economy", "flex", "flex")
    usage = {PROCESSING_LAST_KEY: older}
    said = failed_call_last(failure(fresh), usage)
    if last == "older":
        assert said is NO_NEW_ANSWER and usage[PROCESSING_LAST_KEY] is older
    elif last is None:
        assert said is None and usage[PROCESSING_LAST_KEY] is None
    else:
        assert said == {key: fresh[key] for key in RECEIPT_FIELDS} and usage[PROCESSING_LAST_KEY] == fresh


@pytest.mark.parametrize(("billed", "tiered"), [(True, True), (False, True), (False, False)],
                         ids=["billed_default_error", "unbilled_with_tier", "unbilled_without_tier"])
def test_a_failed_stream_resends_own_settled_receipt_is_its_last_call(tmp_path, monkeypatch, billed, tiered):
    """A failed Chat stream's own tier reaches Last call even if the bill never arrives. Without a receipt or
    observed tier it clears the preceding call's receipt. Nothing from this stream belongs to a later attempt."""
    from contextvars import copy_context
    from dataclasses import replace
    from ouroboros import llm_capability_policy, pricing, usage_accounting as ua, usage_store
    from ouroboros.llm_stream import ProviderStreamError, _StreamAssembly

    data = tmp_path / "data"
    (data / "state").mkdir(parents=True)
    (data / "logs").mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(data))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(data / "settings.json"))
    usage_store.migrate_from_journal(data)
    monkeypatch.setattr(pricing, "get_pricing", lambda **_kw: {})
    monkeypatch.setattr(llm_capability_policy, "recorded_openrouter_catalog", lambda: ({}, ""))
    request = ua.AttemptRequest(
        model="openai/m", provider="openai", reservation_usd=5.0, global_limit_usd=1000.0, drive_root=data,
        task_id="task", root_task_id="root", category="task", source="test.standard_retry",
        processing_preference="fast", submitted_processing_mode="default")
    counts = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
    frames = [{**({"service_tier": "default"} if tiered else {}), "choices": [{"index": 0, "delta": {"content": "hi"}}]},
              {**({"service_tier": "default", "total_cost_usd": 0.42} if billed else {}),
               "error": {"message": "x", **({"usage": counts} if billed else {})}}]

    def send():
        assembly = _StreamAssembly(SimpleNamespace(headers={}), False, 1)
        try:
            for frame in frames:
                assembly.feed(("data: " + json.dumps({"id": "g", "model": "m", **frame}) + "\n\n").encode())
        except ProviderStreamError as error:
            assembly.preserve_failure_usage(error)
            raise

    with pytest.raises(ProviderStreamError) as failed:
        copy_context().run(ua.execute_physical_attempt, request, send)
    attempt = failed.value.physical_attempt_capture
    assert failed.value._chat_usage_receipt.attempt_id == attempt.attempt_id
    row, = (row for row in ledger_rows(data) if row["attempt_id"] == attempt.attempt_id)
    from ouroboros.llm_observability import emit_main_call_state

    usage = {"_task_attempt": 1, "initial_model_request": {"model": "openai/m"}, PROCESSING_LAST_KEY: receipt()}
    events = queue.Queue()
    said = failed_call_last(_caused(failed.value), usage)  # the loop sees it under its retry wrapper
    emit_main_call_state(events, ("task", 1, "call", "exec", "round", 1), "failed", processing_last=said)
    live, = (frame for frame in events.queue if frame.get("type") == "main_llm_call_state")
    ended = model_execution_projection(usage) or {}
    if billed:
        own = {key: row["processing"][key] for key in RECEIPT_FIELDS if key in row["processing"]}
        assert row["processing"]["observed"] == "standard" and row["processing"]["requested"] == "fast"
        assert usage[PROCESSING_LAST_KEY] == row["processing"] and live["processing_last"] == own
        assert ended["processing"] == own
    else:
        assert "processing" not in row or row["processing"] is None
        assert attempt.state == "unresolved"
        if tiered:
            own = live["processing_last"]
            assert own and own == ended["processing"]
            assert (own["requested"], own["submitted"], own["observed"], own["observedNative"]) == (
                "fast", "standard", "standard", ["default"])
        else:
            assert live["processing_last"] is None and usage[PROCESSING_LAST_KEY] is None and "processing" not in ended
    newer = _answered(503)  # a later HTTP answer with no receipt of its own
    newer.__cause__ = failed.value
    newer.physical_attempt_capture = replace(attempt, attempt_id="a-later-send")
    older = {PROCESSING_LAST_KEY: receipt()}
    assert failed_call_last(newer, older) is None and older[PROCESSING_LAST_KEY] is None


@pytest.mark.parametrize(("reply", "last"), [
    (lambda fresh: ({"content": "done", "tool_calls": []}, {"response_finish_reason": "stop", "processing": fresh}),
     "fresh"),
    (lambda _fresh: ({"content": "done", "tool_calls": []}, {"response_finish_reason": "stop"}), None),
    (lambda fresh: _with_usage(_answered(400), fresh), "fresh"), (lambda _fresh: _answered(400), None),
    (lambda _fresh: ValueError("the request could not be prepared"), "older"),
], ids=["answer", "answer_without_receipt", "refusal_with_receipt", "refusal_without_receipt", "local_failure"])
def test_the_main_calls_terminal_frame_says_its_last_call(tmp_path, reply, last):
    """The exact call's ``finished`` or ``failed`` frame carries its Last call, usable or not, or None that clears an
    older one; a call nothing proves answered carries none and keeps the older one. No other frame carries it."""
    from ouroboros.loop_llm_call import call_llm_with_retry

    older, fresh = receipt(), receipt("economy", "flex", "flex")

    class Solve:
        def chat(self, **_kwargs):
            answer = reply(fresh)
            if isinstance(answer, BaseException):
                raise answer
            return answer

    logs, events, usage = tmp_path / "logs", queue.Queue(), {PROCESSING_LAST_KEY: older}
    logs.mkdir()
    call_llm_with_retry(Solve(), [{"role": "user", "content": "check"}], "fixture/model", None, "medium", 1, logs,
                        "work", 1, events, usage, task_attempt=0)
    frames = [frame for frame in list(events.queue) if frame.get("type") == "main_llm_call_state"]
    said = [frame.get("processing_last", NO_NEW_ANSWER) for frame in frames if frame["phase"] in {"finished", "failed"}]
    expected = ({key: fresh[key] for key in RECEIPT_FIELDS} if last == "fresh" else NO_NEW_ANSWER if last == "older"
                else None)
    assert said and all(item == expected for item in said)
    assert not any("processing_last" in frame for frame in frames if frame["phase"] not in {"finished", "failed"})
    assert usage[PROCESSING_LAST_KEY] == {"fresh": fresh, "older": older, None: None}[last]


def test_the_host_marks_its_live_card_or_that_ended_attempt_only(tmp_path, monkeypatch):
    from ouroboros.late_review_marks import current_outcome
    from supervisor.events_budget import _handle_processing_standard_retry as handle

    field, repainted = terminal_projection.STANDARD_RETRY_FIELD, []
    monkeypatch.setattr(terminal_projection, "_refresh_card",
                        lambda _root, row, attempt: repainted.append((row["task_id"], attempt)))
    live, later = {"task": {"id": "live", "_attempt": 0}, "attempt": 0}, {"task": {"id": "moved", "_attempt": 1}}
    host = SimpleNamespace(RUNNING={"live": live, "moved": later}, DRIVE_ROOT=tmp_path)
    write_task_result(tmp_path, "live", "running", root_task_id="live", task_attempt=0)
    write_task_result(tmp_path, "moved", "running", root_task_id="moved", task_attempt=1)
    write_task_result(tmp_path, "ended", "completed", root_task_id="ended", task_attempt=0, chat_id=7,
                      model_execution={"source": "not_observed"})
    frame = {"type": "processing_standard_retry", "task_attempt": 0}
    for unknown in (None, -1, "0", True):
        handle({**frame, "task_id": "live", "task_attempt": unknown}, host)
    assert field not in load_task_result(tmp_path, "live")
    handle({**frame, "task_id": "live"}, host)
    stored = load_task_result(tmp_path, "live")  # the one host fact, its stored row's, which its live card reads
    assert stored[field] == 0 and terminal_projection.standard_retry_for_attempt(stored, 0)
    assert not stored.get("model_execution") and not repainted
    assert STANDARD_RETRY_KEY not in live["task"]  # no queue row copies it
    handle({**frame, "task_id": "moved"}, host)  # attempt 0's late word while attempt 1 runs
    moved = load_task_result(tmp_path, "moved")
    assert field not in moved and not moved.get("model_execution") and STANDARD_RETRY_KEY not in later["task"]
    assert not terminal_projection.standard_retry_for_attempt(moved, 1)
    assert not terminal_projection.standard_retry_for_attempt(moved, 0)
    handle({**frame, "task_id": "ended"}, host)
    handle({**frame, "task_id": "ended"}, host)  # a repeated frame changes and repaints nothing more
    stored = load_task_result(tmp_path, "ended")
    assert stored["model_execution"] == {"source": "not_observed", "standard_retry": True} and stored[field] == 0
    assert repainted == [("ended", 0)]
    outcome = current_outcome(stored)  # what ``task_outcome_updated`` repaints the exact card with
    assert outcome["model_execution"] == {"standard_retry": True} and outcome["task_attempt"] == 0
    write_task_result(tmp_path, "done", "completed", root_task_id="done", task_attempt=0, model_execution={})
    folded = terminal_projection.mark_standard_retry(tmp_path, "done", 0, repaint=False)  # ``task_done`` paints it
    assert folded["model_execution"] == {"standard_retry": True} and repainted == [("ended", 0)]


def test_the_live_card_says_it_beside_its_untouched_receipt(tmp_path, monkeypatch):
    """The receipt is the queue task's (Last call); the mark is only its stored row's, for that exact attempt: a
    worker-local or queue key never says it, and the receipt never changes with it."""
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "")
    monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", "{}")
    task = {"id": "work", "type": "task", "metadata": {}, "processing_last": receipt()}
    plain = processing_fields(task)["processing"]
    assert plain["last"] == {key: receipt()[key] for key in RECEIPT_FIELDS}
    assert not {"standard_retry", "task_attempt"} & plain.keys()
    for running in ({**task, "_attempt": 1}, {**task, "_attempt": 1, STANDARD_RETRY_KEY: 1}):
        assert processing_fields(running)["processing"] == plain
    write_task_result(tmp_path, "work", "running", root_task_id="work", task_attempt=1)
    terminal_projection.mark_standard_retry(tmp_path, "work", 1, repaint=False)
    stored = load_task_result(tmp_path, "work")
    assert terminal_projection.standard_retry_for_attempt(stored, 1)
    assert terminal_projection.standard_retry_for_attempt(stored)
    for other in (0, 2, "1", True):  # another attempt, a string or a flag: no proof
        assert not terminal_projection.standard_retry_for_attempt(stored, other)


def test_the_ended_card_keeps_the_mark_and_its_newest_receipt_independently(tmp_path):
    last = {**receipt(), "requested": "economy", "reason": "submitted_mode_differs"}
    usage = {"_task_attempt": 1, STANDARD_RETRY_KEY: 1, PROCESSING_LAST_KEY: last}
    execution = model_execution_projection(usage)  # no usable solve response: a failed second answer too
    assert execution["standard_retry"] is True and execution["source"] == "not_observed"
    assert execution["processing"] == {key: last[key] for key in RECEIPT_FIELDS}
    assert model_execution_projection({**usage, "_task_attempt": 2}) is None  # another attempt's restored mark
    unmarked = model_execution_projection({**usage, STANDARD_RETRY_KEY: None, "initial_model_request": {"model": "m"}})
    assert "standard_retry" not in unmarked and unmarked["processing"] == execution["processing"]
    assert "processing" not in model_execution_projection({**usage, PROCESSING_LAST_KEY: {**last, "observed": ""}})
    place = prepare_terminal_send_event(tmp_path, {"id": "turn", "type": "task"}, "hi", dict(usage),
                                        {"type": "send_message"}, presence=True, custody_audit={})
    assert place["progress_meta"]["model_execution"] == {key: value for key, value in execution.items()
                                                         if key not in ("standard_retry", "processing")}


def test_outbound_payload_keeps_its_shape_and_the_owners_frame_keeps_the_mark(monkeypatch):
    from supervisor import message_bus

    execution = {"requested_model": "m", "source": "usable_solve_response", "standard_retry": True,
                 "processing": {"requested": "economy", "observed": "standard"}}
    plain = {"requested_model": "m", "source": "usable_solve_response"}
    assert owner_only_execution(execution) == plain and owner_only_execution(plain) is plain
    published, frames = [], []
    monkeypatch.setattr(message_bus, "publish_event", lambda topic, data: published.append((topic, data)))
    monkeypatch.setattr(message_bus, "stamp_message_origin", lambda *_a, **_k: None)
    monkeypatch.setattr(message_bus, "stamp_project_thread", lambda *_a, **_k: None)
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    bridge.send_message(7, "answer", task_id="work", progress_meta={"model_execution": execution})
    [(topic, outbound)] = published
    assert topic == message_bus.CHAT_OUTBOUND and outbound["model_execution"] == plain
    assert frames[-1]["model_execution"] == execution and execution["standard_retry"] is True


def test_the_owners_place_history_marks_the_work_on_its_opening_row_only(tmp_path):
    """A Place reply carries no proof of its attempt; the native arrival that opened the work is its one anchor."""
    from ouroboros.gateway.place_history import annotate_place_history

    identity = "place:binding:event-7"
    rows = {"turn": {"metadata": {"presence_event_identity": identity, "wake_cause": "focus"},
                     "execution_owner": {"kind": "pooled"}, "status": "completed",  # an ending kept from before
                     "model_execution": {"source": "usable_solve_response", "standard_retry": True}},
            "plain": {"metadata": {"presence_event_identity": "place:binding:event-8"},
                      "model_execution": {"source": "usable_solve_response"}}}
    reads = SimpleNamespace(load=lambda _root, task_id: rows.get(task_id))

    def entry(history_id, task_id, *, event=identity, direction="in", kind="place_arrival", **extra):
        return {"history_id": history_id, "direction": direction, "type": kind, "task_id": task_id,
                "presence_event_identity": event, "source": "presence:telegram",
                "transport": {"provider": "telegram"}, **extra}
    entries = [entry("a", "turn"), entry("b", "plain", event="place:binding:event-8"),
               entry("c", "turn", event=None), entry("d", "turn", event="place:binding:other"),
               entry("e", "turn", historical_import={"authorship": "person"}),
               entry("f", "turn", direction="out", kind="")]  # its reply: no carrier proves which attempt wrote it
    messages = [{"history_id": key, "role": "assistant" if key == "f" else "user", "content": "hi"} for key in "abcdef"]
    annotate_place_history(messages, entries, tmp_path, reads)
    assert [message.get("model_execution") for message in messages] == [{"standard_retry": True}] + [None] * 5
    assert messages[0]["place_history"]["attention"] == {"decision": "focus_started"}
    assert all("place_history" in message for message in messages) and "model_execution" not in entries[0]
