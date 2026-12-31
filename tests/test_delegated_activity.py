"""A delegated executor's words and technical events stay typed from the run journal to Chat (#1350).

The fake daemon below serves the real ``ClaudexorGateway`` through ``httpx.MockTransport``:
run detail with its ``lastSeq`` fence, the route catalog, and ``GET /v2/runs/:id/events`` as
SSE with durable ``seq`` ids resumed after ``Last-Event-ID`` — the contract of Claudexor
control-api ``run-events-stream.ts`` at 80ef3839 (the engine redacts each line before
serving it). Nothing here reads the frame's text to decide what is speech.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import asyncio
import contextlib
import json
import queue
import select
import socket
import sys
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import delegate_activity, delegate_progress
from ouroboros.agent import OuroborosAgent
from ouroboros.delegate_custody import RunCustody
from ouroboros.delegate_feed import journal_listed
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateways import claudexor as gateway_module
from ouroboros.gateways.claudexor_run_events import (RUN_EVENTS_OPERATION, RunEventsRead, cut_run_events,
                                                      receive_run_events, route_listed)
from ouroboros.subagent_messages import delegated_activity_meta, subagent_message_meta
from supervisor import events_chat_delivery, message_bus

_STREAM_ROUTE = {"method": "GET", "path": "/v2/runs/:id/events"}
# Every engine lists its routes; one without the stream lists the run read it does serve (an empty catalog is unread).
_RUN_ROUTE = {"method": "GET", "path": "/v2/runs/:id"}


def _harness(seq, kind, *, text=None, actor=("claude", "a01"), delta=False, tool=None, error=None, ts="2026-09-27T12:00:00Z"):
    payload = {"harness_id": actor[0], "attempt_id": actor[1], "type": kind, "ts": ts}
    if text is not None:
        payload["text"] = text
    if delta:
        payload["payload"] = {"delta": True}
    if tool is not None:
        payload["tool"] = tool
    if error is not None:
        payload["error"] = error
    return {"seq": seq, "ts": ts, "run_id": "run-1", "task_id": "t", "type": "harness.event", "payload": payload}


def _run_event(seq, kind, **payload):
    return {"seq": seq, "ts": "2026-09-27T12:00:00Z", "run_id": "run-1", "task_id": "t", "type": kind, "payload": payload}


def _sse(events, after, *, end=False):
    body = ": connected\n\n"
    for event in events:
        if event["seq"] > after:
            body += f"id: {event['seq']}\nevent: {event['type']}\ndata: {json.dumps(event)}\n\n"
    return body + ("event: end\ndata: {}\n\n" if end else "")


class Daemon:
    """One run's journal, revealed in steps; ``lastSeq`` is the served fence."""

    def __init__(self, steps, *, stream=True, state_at_end="succeeded", run_id="run-1"):
        self.steps, self.stream, self.state_at_end, self.run_id = steps, stream, state_at_end, run_id
        self.revealed, self.requests = 0, []

    @classmethod
    def for_run(cls, run_id, steps, **kwargs):
        """Bind synthetic steps to their run. The raw constructor leaves wire identities alone."""
        return cls([[{**event, "run_id": run_id} for event in step] for step in steps], run_id=run_id, **kwargs)

    @property
    def journal(self):
        return [event for step in self.steps[:self.revealed] for event in step]

    def handler(self, request):
        path = request.url.path
        self.requests.append((request.method, path, request.headers.get("last-event-id")))
        if path == "/v2/handshake":
            return httpx.Response(200, json={"compatible": True, "protocolMajor": 3,
                                             "engine": {"version": "3.16.0", "sha": "80ef3839"}})
        if path == "/v2/operations":
            return httpx.Response(200, json={"operations": [_RUN_ROUTE, _STREAM_ROUTE] if self.stream else [_RUN_ROUTE]})
        if path == f"/v2/runs/{self.run_id}":
            self.revealed = min(len(self.steps), self.revealed + 1)
            journal = self.journal
            done = self.revealed == len(self.steps)
            return httpx.Response(200, json={
                "lastSeq": journal[-1]["seq"] if journal else 0,
                "summary": {"runId": self.run_id, "state": self.state_at_end if done else "running",
                            "effectiveAccess": "readonly"},
                "timeline": [{"type": e["type"], "title": str(e["payload"].get("text") or e["payload"].get("type") or e["type"]),
                              "severity": "info", "harnessId": "claude", "attemptId": "a01"} for e in journal],
                "primaryOutput": {"kind": "answer", "text": "done", "truncated": False},
            })
        if path == f"/v2/runs/{self.run_id}/events":
            after = int(request.headers.get("last-event-id") or 0)
            done = self.revealed == len(self.steps)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=_sse(self.journal, after, end=done))
        return httpx.Response(404, json={"error": "not found"})


def _gateway(daemon):
    gateway = gateway_module.ClaudexorGateway(gateway_module.DaemonEndpoint("127.0.0.1", 1, "fixture"))
    gateway._client.close()
    gateway._client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(daemon.handler))
    gateway.handshake()
    return gateway


def _refusal(code, retryable):
    """The engine's own refusal of a run's event stream, as ``run-events-stream.ts`` writes it:
    no ``id``, and the response ends after it."""
    return "event: error\ndata: " + json.dumps({
        "code": code, "message": "Run event stream could not be read.", "retryable": retryable, "fieldErrors": [],
        "requiredActions": ["reconnect"] if retryable else [], "evidenceRefs": [], "context": {}},
        separators=(",", ":")) + "\n\n"


class LoopbackEngine:
    """The engine's routes on a real loopback socket. The event stream is chunked SSE written one
    frame at a time after ``Last-Event-ID``, then ``tail`` (``event: end``, a ``_refusal`` or nothing)
    and the response's last chunk; ``POST /v2/runs/wait-many`` answers the contract probe, else
    ``attention``; ``GET /v2/runs/<run_id>`` serves ``detail``."""

    def __init__(self, journal, *, tail="", run_id="run-1", detail=None, attention=None):
        self.journal, self.tail, self.run_id, self.detail, self.attention = journal, tail, run_id, detail, attention
        self.requests, self.silent = [], None  # ``silent``: an event the open stream says nothing more until
        self.refuses = None  # the status an opening is refused with, its body then held back until ``silent``
        self.answers = False  # whether a client that ended its side ends a silent response, as Node's server does

    def stream_reads(self):
        """The ``Last-Event-ID`` of every event stream request, in order."""
        return [cursor for _method, path, cursor in self.requests if path.endswith("/events")]

    @contextlib.contextmanager
    def serving(self):
        from ouroboros.gateways.claudexor_observation import PROBE_RUN_ID

        engine = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def _head(self, content_type, **headers):
                self.send_response(200)
                for name, value in {"Content-Type": content_type, "Connection": "close", **headers}.items():
                    self.send_header(name, value)
                self.end_headers()

            def _stand_still(self):
                self.close_connection = True
                while not engine.silent.wait(0.01):
                    if engine.answers and select.select([self.connection], [], [], 0)[0]:
                        return

            def _json(self, body):
                data = json.dumps(body).encode()
                self._head("application/json", **{"Content-Length": str(len(data))})
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                engine.requests.append(("POST", self.path, body))
                if self.path == "/v2/handshake":
                    return self._json({"compatible": True, "protocolMajor": 3,
                                       "engine": {"version": "5.1.0", "sha": "loopback"}})
                if body.get("targets") == [{"runId": PROBE_RUN_ID, "seen": None}]:
                    return self._json({"wakeReason": "timeout", "attention": [], "summaries": [
                        {"status": None, "pending": None, "token": None, "problem": "not_found"}]})
                return self._json(engine.attention)

            def do_GET(self):
                engine.requests.append(("GET", self.path, self.headers.get("Last-Event-ID")))
                if self.path == "/v2/operations":
                    return self._json({"operations": [_STREAM_ROUTE, {"method": "POST", "path": "/v2/runs/wait-many"}]})
                if self.path == f"/v2/runs/{engine.run_id}":
                    return self._json(engine.detail)
                if engine.refuses:
                    self.send_response(engine.refuses)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    return self._stand_still()
                after = int(self.headers.get("Last-Event-ID") or 0)
                self._head("text/event-stream", **{"Transfer-Encoding": "chunked"})
                for frame in [": connected\n\n", *(f"id: {e['seq']}\nevent: {e['type']}\ndata: {json.dumps(e)}\n\n"
                                                   for e in engine.journal if e["seq"] > after), engine.tail]:
                    if frame:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(frame.encode()), frame.encode()))
                        self.wfile.flush()
                if engine.silent is not None:
                    return self._stand_still()
                self.wfile.write(b"0\r\n\r\n")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        gateway = gateway_module.ClaudexorGateway(gateway_module.DaemonEndpoint("127.0.0.1", server.server_port, "fixture"))
        try:
            gateway.handshake()
            yield gateway
        finally:
            gateway.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def read_journal(gateway, run_id="run-1", *, after=0, **bounds):
    """One opening of a fixture's journal, which serves what it has and closes."""
    return receive_run_events(gateway, run_id, RunEventsRead(through_seq=after), **bounds)


def _ctx(tmp_path, emitted):
    return SimpleNamespace(task_id="child", task_attempt=0, drive_root=tmp_path, task_metadata={},
                           emit_progress_fn=lambda text, **meta: emitted.append((text, meta)))


def _records(ctx, gateway, through, *, after=0, rows=(), omitted=0, emit=None, run_id="run-1", reader=read_journal):
    """One body journal read or timeline window, committed after the fixture's channel accepts it."""
    advance = SimpleNamespace(seq=through, events=list(rows), events_omitted=omitted)
    after = delegate_activity.shown_cursor(ctx, ctx.task_id, run_id, after)
    if through <= after:
        frames = delegate_activity.retained_observations(ctx, run_id)
    elif hasattr(gateway, "open_run_events") and route_listed(gateway, RUN_EVENTS_OPERATION, timeout_sec=2):
        frames = delegate_activity.stream_observations(ctx, run_id, reader(gateway, run_id, after=after), after=after)
    else:
        frames = delegate_activity.window_observations(ctx, run_id, advance, after_seq=after)
    out = []
    for record, commit in frames:
        if emit is not None:
            emit(record)
        commit()
        out.append(record)
    return out


def _observe(ctx, gateway, through, **kwargs):
    records = _records(ctx, gateway, through, **kwargs)
    assert len(records) <= 1, records
    return records[0] if records else None


# -- the bounded reader -------------------------------------------------------------------

def test_reader_resumes_exactly_and_ends_with_the_stream(tmp_path):
    events = [_harness(seq, "tool_call", tool={"name": "Read"}) for seq in range(1, 6)]
    daemon = Daemon([events[:3], events[3:]])
    gateway = _gateway(daemon)
    daemon.revealed = 1
    read = read_journal(gateway)
    assert [e.seq for e in read.events] == [1, 2, 3] and (read.ended, read.through_seq) == (False, 3), \
        "a stream that closed without the journal's end is a break"
    del read.events[:2]  # what its reader took away meanwhile
    daemon.revealed = 2
    assert receive_run_events(gateway, "run-1", read) is read
    assert [e.seq for e in read.events] == [3, 4, 5] and read.ended
    assert [row[2] for row in daemon.requests if row[1].endswith("/events")] == ["0", "3"]
    assert json.loads(read.events[1].data)["seq"] == 4, "the served redacted line is kept verbatim"


def test_reader_counts_only_whole_frames_under_a_byte_bound_and_refuses_typed(tmp_path):
    events = [_harness(seq, "message", text="x" * 400) for seq in range(1, 9)]
    size = len(_sse(events[:1], 0).encode())
    daemon = Daemon([events])
    gateway = _gateway(daemon)
    daemon.revealed = 1
    bounded = read_journal(gateway, max_bytes=2 * size)
    assert not bounded.ended and len(bounded.events) == 3
    assert bounded.through_seq == bounded.events[-1].seq, "the cursor names the last whole event read"
    assert [e.seq for e in read_journal(gateway, after=3, max_bytes=1).events] == [4], \
        "an event larger than the bound still passes, or the cursor would stand before it for ever"
    refused = _gateway(Daemon([events]))
    refused._client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(
        lambda _request: httpx.Response(410, json={"code": "run_expired", "message": "reclaimed"})))
    with pytest.raises(gateway_module.ClaudexorUnavailable) as caught:
        read_journal(refused)
    assert caught.value.code == "run_expired" and caught.value.status_code == 410


@pytest.fixture(params=["woken", "answered"])
def cut(request, monkeypatch):
    """What ends a receive whose stream is cut: the shutdown itself, or, where it wakes no receive (Windows), the engine
    that closes its side once the client's end reached it. Elsewhere the second case sends only that end."""
    if request.param == "answered" and sys.platform != "win32":
        monkeypatch.setattr(socket, "SHUT_RDWR", socket.SHUT_WR)
    elif request.param == "woken" and sys.platform == "win32":
        pytest.skip("a shutdown wakes no receive there")
    return request.param == "answered"


def test_no_silence_ends_an_open_stream_and_a_cut_from_another_thread_ends_it_at_once(cut):
    """On a real socket: the receive blocked on a silent engine has no bound of its own (a pause of the engine is no
    end), and a cut from another thread ends it."""
    engine, opened, bounds = LoopbackEngine([_harness(1, "message", text="hello")]), [], []
    engine.silent, engine.answers = threading.Event(), cut
    read = RunEventsRead()
    with engine.serving() as gateway:
        gateway._client.event_hooks["request"].append(lambda request: bounds.append(request.extensions["timeout"]))
        receiver = threading.Thread(target=receive_run_events, args=(gateway, "run-1", read), daemon=True,
                                    kwargs={"opened": opened.append})
        receiver.start()
        try:
            deadline = time.monotonic() + 10
            while not read.events and time.monotonic() < deadline:
                time.sleep(0.01)
            assert bounds == [{"connect": 5.0, "read": None, "write": None, "pool": None}]
            assert receiver.is_alive()
            cut_run_events(opened[0])
            receiver.join(timeout=5)
            assert not receiver.is_alive() and (read.ended, read.through_seq) == (False, 1)
            cut_run_events(opened[0])  # already over: nothing to say
        finally:
            engine.silent.set()


def test_a_refusal_whose_body_never_comes_is_cut_like_an_open_stream(cut):
    engine, opened, raised = LoopbackEngine([]), [], []
    engine.silent, engine.answers, engine.refuses = threading.Event(), cut, 410

    def receive():
        with pytest.raises(gateway_module.ClaudexorUnavailable):
            receive_run_events(gateway, "run-1", RunEventsRead(), opened=opened.append)
        raised.append(True)

    with engine.serving() as gateway:
        receiver = threading.Thread(target=receive, daemon=True)
        receiver.start()
        try:
            deadline = time.monotonic() + 10
            while not opened and time.monotonic() < deadline:
                time.sleep(0.01)
            assert receiver.is_alive() and [response.status_code for response in opened] == [410]
            cut_run_events(opened[0])
            receiver.join(timeout=5)
            assert not receiver.is_alive() and raised == [True]
        finally:
            engine.silent.set()


@pytest.mark.parametrize(("tail", "ended", "problem"), [
    (_refusal("run_expired_by_retention", False), False,
     {"code": "run_expired_by_retention", "retryable": False, "required_actions": []}),
    (_refusal("bulk_executor_failed", True), False,
     {"code": "bulk_executor_failed", "retryable": True, "required_actions": ["reconnect"]}),
    ("event: error\ndata: worker gone\n\n", False, {"code": "unknown", "retryable": True, "required_actions": []}),
    ('id: 9\nevent: error\ndata: {"retryable": false}\n\n', False,
     {"code": "unknown", "retryable": False, "required_actions": []}),
    ("event: end\ndata: {}\n\n", True, None),
    ("", False, None),
    (_refusal("store_" + "x" * 120, True), False,
     {"code": "store_" + "x" * 120, "retryable": True, "required_actions": ["reconnect"]}),
], ids=["retention-for-good", "worker-reconnect", "unreadable-is-retryable", "numbered-is-no-event", "end", "eof",
        "long-code-kept-whole"])
def test_the_engines_refusal_ends_the_read_typed_after_every_whole_frame(tail, ended, problem):
    engine = LoopbackEngine([_harness(1, "message", text="one"), _harness(2, "message", text="two")], tail=tail)
    with engine.serving() as gateway:
        read = read_journal(gateway)
    assert [e.seq for e in read.events] == [1, 2] and read.through_seq == 2, "the frames before it stand, the cursor too"
    assert (read.ended, read.problem) == (ended, problem)


def test_route_presence_comes_from_the_engine_catalog_once_per_engine_identity():
    daemon = Daemon([[]])
    gateway = _gateway(daemon)
    assert all(route_listed(gateway, RUN_EVENTS_OPERATION, timeout_sec=1) for _ in range(2)) and journal_listed(gateway)
    assert sum(1 for row in daemon.requests if row[1] == "/v2/operations") == 1
    assert journal_listed(SimpleNamespace(engine_version="", open_run_events=None)) is False
    assert journal_listed(SimpleNamespace(engine_version="3.9.0")) is False, \
        "a transport without the stream seam keeps the window view without a request"


# -- projection ---------------------------------------------------------------------------

def test_mixed_burst_keeps_attributed_words_problems_and_counts_apart(tmp_path):
    burst = [
        _harness(1, "tool_call", tool={"name": "Read", "target": "chat.js"}),
        _harness(2, "tool_result", tool={"name": "Read", "status": "ok"}),
        _harness(3, "message", text="Checking the Telegram consumer next."),
        _harness(4, "thinking", text="maybe the key lives in chat.js"),
        _harness(5, "tool_call", tool={"name": "Bash", "target": "pytest -q"}),
        _harness(6, "tool_result", tool={"name": "Bash", "status": "error", "error_summary": "exit 1: 2 failed"}),
        _harness(7, "message", text="Two tests fail; reading them.", actor=("codex", "a02")),
        _run_event(8, "run.failed", error="budget exhausted"),
    ]
    daemon = Daemon([burst])
    daemon.revealed = 1
    emitted = []
    record = _observe(_ctx(tmp_path, emitted), _gateway(daemon), 8)
    kinds = [(p["kind"], p.get("actor"), p["seq"]) for p in record["parts"]]
    assert kinds == [("message", "claude/a01", 3), ("thinking", "claude/a01", 4), ("problem", "claude/a01", 6),
                     ("message", "codex/a02", 7), ("problem", "", 8)]
    assert record["parts"][2]["text"] == "exit 1: 2 failed" and record["parts"][2]["label"] == "Bash"
    assert record["technical"]["count"] == 3
    assert record["technical"]["labels"] == [["Read", 1], ["tool results", 1], ["Bash", 1]]
    assert record["technical"]["seqs"] == [[1, 2], [5, 5]], "every technical event keeps its own seq identity"
    assert (record["after_seq"], record["through_seq"], record["source"]["events"]) == (0, 8, 8)
    text = delegate_activity.progress_text(record)
    assert text.splitlines()[1] == "claude · a01: Checking the Telegram consumer next."
    assert text.index("codex · a02: Two tests fail") < text.index("⚠ claude · a01 Bash: exit 1")
    assert "maybe the key" not in text and "thinking ×1" in text
    assert delegated_activity_meta(record, task_id="child") == record


def test_only_the_delta_fact_joins_text_and_complete_texts_stay_separate(tmp_path):
    events = [
        _harness(1, "thinking", text="UX and interaction", delta=True, actor=("cursor", "a01")),
        _harness(2, "thinking", text=" ", delta=True, actor=("cursor", "a01")),
        _harness(3, "thinking", text="plan", delta=True, actor=("cursor", "a01")),
        _harness(4, "message", text="Check", delta=True),
        _harness(5, "message", text="ing now", delta=True),
        _harness(6, "message", text="Checking now."),
        _harness(7, "message", text="Checking now."),
        _harness(8, "message", text="other attempt", delta=True, actor=("claude", "a02")),
        _harness(9, "tool_call", tool={"name": "Read"}),
        _harness(10, "message", text=" continues", delta=True, actor=("claude", "a02")),
    ]
    daemon = Daemon([events])
    daemon.revealed = 1
    parts = _observe(_ctx(tmp_path, []), _gateway(daemon), 10)["parts"]
    assert [(p["kind"], p["text"], p["seq"], p["last_seq"]) for p in parts] == [
        ("thinking", "UX and interaction plan", 1, 3),
        ("message", "Checking now", 4, 5),
        ("message", "Checking now.", 6, 6),
        ("message", "Checking now.", 7, 7),
        ("message", "other attempt", 8, 8),
        ("message", " continues", 10, 10),
    ], "equal words at distinct seqs stay distinct utterances; only an adjacent delta joins a stream"
    assert parts[1]["fragments"] == 2 and parts[1]["delta"] is True
    assert parts[0]["cuts"] == [[2, 18], [3, 19]] and parts[1]["cuts"] == [[5, 5]], \
        "each joined fragment keeps its seq and its offset in the text"
    assert "delta" not in parts[2] and "cuts" not in parts[2]


def test_long_text_is_a_bounded_preview_of_a_retained_verifiable_original(tmp_path):
    from ouroboros.artifacts import read_actor_source_bytes

    long_text = "word " * 3000
    events = [_harness(1, "message", text=long_text), _harness(2, "tool_call", tool={"name": "Read"})]
    daemon = Daemon([events])
    daemon.revealed = 1
    record = _observe(_ctx(tmp_path, []), _gateway(daemon), 2)
    part = record["parts"][0]
    assert part["truncated"] and part["chars"] == len(long_text) and "OMISSION NOTE" in part["text"]
    ref = record["source"]["ref"]
    assert ref["path"].startswith("source_handles/delegated_activity/run-1-1-2-")
    original = read_actor_source_bytes(tmp_path, "child", ref).decode().splitlines()
    assert [json.loads(line)["payload"].get("text") for line in original] == [long_text, None]


# -- cursor, gaps, window, commit --------------------------------------------------------

def test_the_same_event_reaches_the_human_once_and_an_unread_remainder_is_caught_up(tmp_path):
    step1 = [_harness(1, "message", text="first")]
    step2 = [_harness(2, "message", text="second"), _harness(3, "message", text="third")]
    daemon = Daemon([step1, step2])
    gateway = _gateway(daemon)
    ctx = _ctx(tmp_path, [])
    daemon.revealed = 1
    first = _observe(ctx, gateway, 1)
    assert [p["text"] for p in first["parts"]] == ["first"]
    assert _observe(ctx, gateway, 1, after=0) is None, "a re-announced window shows nothing twice"
    daemon.revealed = 2

    def short(*args, **kwargs):  # the stream brought one event so far
        read = read_journal(*args, **kwargs)
        read.events, read.through_seq = read.events[:1], read.events[0].seq
        return read

    partial_record = _observe(ctx, gateway, 3, after=1, reader=short)
    assert [p["text"] for p in partial_record["parts"]] == ["second"]
    assert partial_record["source"]["read_through"] == 2 and not partial_record.get("gaps")
    daemon.steps.append([_harness(4, "tool_call", tool={"name": "Read"})])
    daemon.revealed = 3
    caught_up = _observe(ctx, gateway, 4, after=3)
    assert caught_up["after_seq"] == 2 and [p["text"] for p in caught_up["parts"]] == ["third"]


def test_a_range_counts_as_shown_only_after_its_frame_was_handed_over(tmp_path):
    daemon = Daemon([[_harness(1, "message", text="said once")], [_harness(2, "tool_call", tool={"name": "Read"})]])
    gateway = _gateway(daemon)
    ctx = _ctx(tmp_path, [])
    daemon.revealed = 1

    def broken(_record):
        raise RuntimeError("progress channel closed")

    with pytest.raises(RuntimeError):
        _records(ctx, gateway, 1, emit=broken)
    daemon.revealed = 2
    retried = _observe(ctx, gateway, 2, after=1)
    assert (retried["after_seq"], [p["text"] for p in retried["parts"]]) == (0, ["said once"]), \
        "a frame that never left is read again, not acknowledged"


def test_a_process_that_lost_its_cursor_resumes_at_the_last_retained_range(tmp_path):
    steps = [[_harness(1, "message", text="one"), _harness(2, "tool_call", tool={"name": "Read"})],
             [_harness(3, "message", text="three")], [_harness(4, "message", text="four")]]
    daemon = Daemon(steps)
    gateway = _gateway(daemon)
    ctx = _ctx(tmp_path, [])
    daemon.revealed = 1
    _observe(ctx, gateway, 2)
    daemon.revealed = 2
    _observe(ctx, gateway, 3, after=2)
    delegate_activity.reset_process_memo()           # a new worker process
    daemon.revealed = 3
    resumed = _observe(ctx, gateway, 4, after=4)     # its wait starts at the durable journal cursor
    assert (resumed["after_seq"], [p["text"] for p in resumed["parts"]]) == (2, ["three", "four"]), \
        "the last retained range is read again (a reader shows seq 3 once) and nothing after it is skipped"
    assert [p["seq"] for p in resumed["parts"]] == [3, 4]


def test_an_engine_without_the_stream_keeps_a_marked_window_with_its_real_counts(tmp_path):
    daemon = Daemon([[_harness(1, "message", text="hi")]], stream=False)
    daemon.revealed = 1
    rows = [{"type": "harness.event", "title": "Bash", "severity": "info", "harnessId": "claude", "attemptId": "a01"},
            {"type": "harness.event", "title": "Reading chat.js", "textKind": "message", "harnessId": "claude",
             "attemptId": "a01"},
            {"type": "reviewer.failed", "title": "Reviewer setup failed", "severity": "error"}]
    record = _observe(_ctx(tmp_path, []), _gateway(daemon), 40, after=20, rows=rows, omitted=4)
    assert record["source"] == {"kind": "timeline_window", "reason": "stream_not_listed", "rows": 3, "rows_omitted": 4}
    assert [(p["kind"], p["text"]) for p in record["parts"]] == [
        ("message", "Reading chat.js"), ("problem", "Reviewer setup failed")]
    assert all("seq" not in p for p in record["parts"]), "a window row has no identity to invent"
    assert "seqs" not in record["technical"]
    assert "+4 earlier timeline rows not shown" in delegate_activity.progress_text(record)


# -- the terminal tail ----------------------------------------------------------------------

# -- the wait loop, the carrier and replay ------------------------------------------------

_CHILD = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root",
          "subagent_role": "critic", "model": "coordinator-model", "executor_route": "claude"}


def _agent(tool_ctx):
    events = queue.Queue()
    agent = SimpleNamespace(
        _last_progress_ts=None, _event_queue=events, _current_chat_id=1,
        _current_task_id="child", tools=SimpleNamespace(_ctx=tool_ctx),
        _subagent_progress_meta=lambda event: subagent_message_meta(_CHILD, task_id="child", event=event),
    )
    tool_ctx.emit_progress_fn = partial(OuroborosAgent._emit_progress, agent)
    return agent, events


def _worker(root, bus, monkeypatch):
    """The child's tool context as a worker binds it: its task endpoint over the server's bus (``task_event_queue``)
    and the Agent's per-task progress binder over ``_emit_progress``, both on that endpoint."""
    from supervisor import log_addressing

    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    endpoint = log_addressing.task_event_queue(bus, {"id": "child", "chat_id": 1, "_attempt": 0})
    ctx = SimpleNamespace(task_id="child", task_attempt=0, drive_root=root, task_metadata={}, event_queue=endpoint)
    agent = SimpleNamespace(_last_progress_ts=None, _event_queue=endpoint, _current_chat_id=1,
                            _current_task_id="child", tools=SimpleNamespace(_ctx=ctx))
    agent._emit_progress = partial(OuroborosAgent._emit_progress, agent)
    ctx.emit_progress_fn = OuroborosAgent._bind_task_progress(
        agent, "child", 1, subagent_message_meta(_CHILD, task_id="child", event="progress"), 0)
    return ctx


def _body(root):
    """The body's channel for the child's run (``delegate_feed._context``): the production publisher onto the bus."""
    from ouroboros import delegate_feed

    target = {"chat_id": 1, "meta": subagent_message_meta(_CHILD, task_id="child", event="progress"),
              "attempt": 0, "direct": False}
    return delegate_feed._context(root, SimpleNamespace(task_id="child", run_id="run-1"), target, [])


def _delivery(tmp_path, monkeypatch):
    """The supervisor's real send seam for the child's frames into ``tmp_path``'s store: its context and the frames
    it broadcast live and published outbound. The child and its root run, as when their frames are served."""
    from ouroboros.store_import import ensure_current_store
    from supervisor import queue as task_queue

    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "chat.jsonl").touch()
    ensure_current_store(tmp_path)  # as a serving install has it: a helper's card line then makes no store in the pass
    live, outbound = [], []
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = live.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda _topic, event: outbound.append(event))
    monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *_: 0)
    task = {"id": "child", "_attempt": 0, "delegation_role": "subagent",
            "root_task_id": "root", "parent_task_id": "root", "model": "coordinator-model"}
    delivery = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"child": {"task": task}},
                               send_with_budget=message_bus.send_with_budget,
                               append_jsonl=lambda *_: pytest.fail("delivery raised"))
    monkeypatch.setattr(task_queue, "RUNNING", {**delivery.RUNNING, "root": {"task": {"id": "root"}}})
    return delivery, live, outbound


def _spans(frames):
    return [(a["after_seq"], a["through_seq"]) for a in (f["progress_meta"]["delegated_activity"] for f in frames)]


@pytest.mark.parametrize("unit,needs_omission", [("\x00", True), ("\\", False), ("🙂", False)])
def test_serialized_speech_bound_survives_the_real_progress_carrier(tmp_path, unit, needs_omission):
    text = unit * (6000 // len(unit))
    originals = [_harness(seq, "message", text=text) for seq in range(1, 5)]
    daemon = Daemon([originals])
    daemon.revealed = 1
    ctx = _ctx(tmp_path, [])
    _agent_obj, events = _agent(ctx)
    _followed(ctx, daemon)
    frame = events.get_nowait()
    activity = frame["progress_meta"].get("delegated_activity")
    assert activity, "emission must not drop a record whose cursor is committed"
    assert len(json.dumps(activity, ensure_ascii=False)) <= delegate_activity._RECORD_CHARS
    assert delegated_activity_meta(activity, task_id="child") == activity
    omitted = activity.get("omitted", {}).get("message", 0)
    assert bool(omitted) == needs_omission
    assert activity["parts"] and len(activity["parts"]) + omitted == 4
    ref = activity["source"]["ref"]
    source = tmp_path / "task_results" / "artifacts" / "child" / ref["path"]
    assert [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()] == originals
    assert delegate_activity._memo("child", "run-1").shown_through == 4


def _followed(ctx, daemon):
    """The body's follow of ``daemon``'s run, one beat per revealed step (``delegate_feed.Feed.speak``): each beat
    publishes what the journal says after the shown cursor (``delegate_progress.emit_stream``); the cursor moves only
    once a frame was handed over, so a beat whose frame failed offers the same range again."""
    gateway = _gateway(daemon)
    for step in range(1, len(daemon.steps) + 1):
        daemon.revealed = step
        after = delegate_activity.shown_cursor(ctx, ctx.task_id, daemon.run_id)
        read = read_journal(gateway, daemon.run_id, after=after)
        delegate_progress.emit_stream(ctx, daemon.run_id, read, after_seq=after)
    return gateway


def test_the_follow_streams_exact_ranges_and_delivery_replays_the_same_parts(tmp_path, monkeypatch):
    steps = [
        [_harness(1, "tool_call", tool={"name": "Read"}), _harness(2, "message", text="Reading the consumer.")],
        [_harness(3, "tool_call", tool={"name": "Bash"}), _harness(4, "message", text="Reading the consumer.")],
        [_harness(5, "message", text="All done; summary follows."), _run_event(6, "run.completed")],
    ]
    ctx = _ctx(tmp_path, [])
    _agent_obj, events = _agent(ctx)
    _followed(ctx, Daemon(steps))
    frames = [row for row in (events.get_nowait() for _ in range(events.qsize())) if row["type"] == "send_message"]
    activities = [frame["progress_meta"]["delegated_activity"] for frame in frames]
    assert [(a["after_seq"], a["through_seq"]) for a in activities] == [(0, 2), (2, 4), (4, 6)]
    assert [[p["text"] for p in a["parts"]] for a in activities] == [
        ["Reading the consumer."], ["Reading the consumer."], ["All done; summary follows."]]
    assert all(frame["progress_meta"]["narration"] is False and frame["role"] == "system" for frame in frames)
    assert frames[-1]["text"].startswith("💬 🛰 delegated run run-1 @seq 6\nclaude · a01: All done")

    delivery, live, outbound = _delivery(tmp_path, monkeypatch)
    for frame in frames:
        events_chat_delivery._handle_send_message(frame, delivery)
    stored = dialogue_test.log_rows(tmp_path / "logs" / "progress.jsonl")
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"limit": "10"})))
    replay = [row for row in json.loads(response.body)["messages"] if row.get("is_progress")]
    for rows in (live, outbound, stored, replay):
        assert [row["delegated_activity"] for row in rows] == activities
        assert all(row["narration"] is False for row in rows)


@pytest.mark.parametrize("restart_memo", [False, True])
def test_a_terminal_delivery_catches_up_what_no_follow_frame_carried(tmp_path, monkeypatch, restart_memo):
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _nanny_ctx

    steps = [[_harness(1, "message", text="Working on it.")],
             [_harness(2, "message", text="Finished."), _run_event(3, "run.completed")]]
    daemon = Daemon(steps)
    ctx = _nanny_ctx(tmp_path, task_id="child")
    ctx.task_attempt = 0
    _agent_obj, events = _agent(ctx)
    delivered = ctx.emit_progress_fn
    channel = {"open": False}

    def emit(text, **meta):
        if not channel["open"] and "delegated_activity" in meta:
            raise RuntimeError("progress channel closed")
        return delivered(text, **meta)

    ctx.emit_progress_fn = emit
    monkeypatch.setitem(delegate._CUSTODY, "run-1", RunCustody(task_id="child", run_id="run-1", route_id="claude",
                                                                model="m", access="readonly"))
    monkeypatch.setattr(delegate, "_capture_terminal_patch", lambda *a, **k: None)
    gateway = _followed(ctx, daemon)  # every read retained, no frame handed over
    first = json.loads(delegate._read_run(ctx, "run-1", 0, gateway=gateway))
    assert first["status"] == "terminal" and events.empty(), "no frame left, so nothing counts as shown"
    channel["open"] = True
    if restart_memo:
        delegate_activity.reset_process_memo()
    requests_before = list(daemon.requests)
    second = json.loads(delegate._read_run(ctx, "run-1", gateway=gateway))
    assert daemon.requests == requests_before, "retained output and activity never wait on remote I/O"
    assert second["status"] == "terminal"
    frames = [row for row in (events.get_nowait() for _ in range(events.qsize())) if row["type"] == "send_message"]
    activities = [frame["progress_meta"]["delegated_activity"] for frame in frames]
    assert activities and activities[0]["after_seq"] == 0 and activities[-1]["source"]["read_through"] == 3
    assert [p["text"] for activity in activities for p in activity["parts"]] == ["Working on it.", "Finished."]
    assert json.loads(delegate._read_run(ctx, "run-1", gateway=gateway))["status"] == "terminal"
    assert events.empty(), "only the successful frame commits the local activity cursor"


def test_a_terminal_replay_after_a_lost_bus_shows_exactly_the_seqs_no_frame_carried(tmp_path, monkeypatch):
    """A worker's terminal delivery (``emit_retained``) never saw the body's frames. While the bus that took them
    lives, its record of them is the whole proof: nothing is shown again, no stored row and no retained body is read.
    Once that bus is lost with frames in flight, the next server's bus (holding its restarted follow's re-read of the
    last range) and the task's stored progress rows, one packed, leave exactly the lost frames' noncontiguous seqs:
    each is replayed once, in order, from its own retained range only, through the Agent's binder and task endpoint."""
    from ouroboros import artifacts, dialogue_store
    from ouroboros.store_import import ensure_current_store
    from tests.test_dialogue_packed_progress import _pack, _stored
    from tests.test_event_observation import _fresh_bus

    ensure_current_store(tmp_path)  # before the probes below are counted: making a store looks through the dialogue once
    workers, _spawn, bus = _fresh_bus(tmp_path, monkeypatch)
    daemon = Daemon([[_harness(seq, "message", text=f"Step {seq}.") for seq in (first, first + 1)]
                     for first in range(1, 12, 2)])
    gateway, body = _gateway(daemon), _body(tmp_path)

    def beat(step):  # ``delegate_feed.Feed.speak``: publish what follows the shown cursor, move it once handed over
        daemon.revealed = step
        after = delegate_activity.shown_cursor(body, "child", "run-1")
        read = read_journal(gateway, after=after)
        delegate_progress.emit_stream(body, "run-1", read, after_seq=after)

    reads, probes = [], []
    real_read, real_probes = artifacts.read_actor_source_bytes, dialogue_store.iter_probes
    monkeypatch.setattr(artifacts, "read_actor_source_bytes",
                        lambda root, task_id, ref: reads.append(ref["path"]) or real_read(root, task_id, ref))
    monkeypatch.setattr(dialogue_store, "iter_probes", lambda *a, **k: probes.append(a[1]) or real_probes(*a, **k))
    try:
        for step in range(1, 6):
            beat(step)
        sent = [bus.get(timeout=10) for _ in range(5)]
        assert _spans(sent) == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
        delivery, _live, _outbound = _delivery(tmp_path, monkeypatch)
        for frame in (sent[0], sent[2]):  # stored; the other three were in flight when the server stopped
            assert events_chat_delivery._handle_send_message(frame, delivery)
        delegate_activity.reset_process_memo()  # the worker is another process: it saw none of these frames
        delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
        assert bus.qsize() == 0 and reads == [] and probes == [], "the live bus proves every frame carried"

        packed = {seq for seq, _length, _kind, text in _stored(tmp_path) if "Step 5." in text}
        _pack(tmp_path, packed)
        assert [kind for seq, _length, kind, _text in _stored(tmp_path) if seq in packed] == ["blob"]
        workers.shutdown_event_q()
        monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False)
        bus = workers.get_event_q()  # the next server's bus
        delegate_activity.reset_process_memo()  # its follow resumes at the last retained range
        beat(6)
        delegate_activity.reset_process_memo()  # the worker that meets the run's terminal state
        worker = _worker(tmp_path, bus, monkeypatch)
        delegate_progress.emit_retained(worker, "run-1")
        replayed = [bus.get(timeout=10) for _ in range(3)]
        assert _spans(replayed) == [(8, 12), (2, 4), (6, 8)]
        activities = [frame["progress_meta"]["delegated_activity"] for frame in replayed]
        assert [[part["text"] for part in activity["parts"]] for activity in activities] == [
            ["Step 9.", "Step 10.", "Step 11.", "Step 12."], ["Step 3.", "Step 4."], ["Step 7.", "Step 8."]]
        lost = [frame["progress_meta"]["delegated_activity"]["source"]["ref"] for frame in (sent[1], sent[3])]
        assert [activity["source"]["ref"] for activity in activities[1:]] == lost and not any(
            activity.get("gaps") for activity in activities)
        assert reads == [ref["path"] for ref in lost] and probes == ["progress"], \
            "only the lost ranges are read, after one pass over the task's stored rows"
        reads.clear()
        delegate_progress.emit_retained(worker, "run-1")
        assert bus.qsize() == 0 and reads == [], "a replayed frame counts as carried: nothing is shown twice"
    finally:
        workers.shutdown_event_q()


def _drain(bus, delivery):
    """One pass of the supervisor loop's consumer over the bus (``server_liveness.drain_worker_events``)."""
    from ouroboros import server_liveness

    return server_liveness.drain_worker_events(bus, delivery, [time.monotonic(), {}, time.thread_time(), None],
                                               on_restart=lambda *_: pytest.fail("no restart here"))


def _busy_rooms(monkeypatch, refusals, observe=lambda _wait: None):
    """Refuse the first bindings reads; observe each probe's actual acquisition budget."""
    from ouroboros import store, store_bindings

    real, left = store_bindings._current, [refusals]

    def current(*args, **kwargs):
        observe(store.bounded_wait(1.0))
        if left[0]:
            left[0] -= 1
            raise store.StoreBusy("database is locked", reason="contention")
        return real(*args, **kwargs)

    monkeypatch.setattr(store_bindings, "_current", current)
    return left


def _publish(body, *values, after):
    """The body's follow handing over one journal read of ``values`` (``delegate_progress.emit_stream``)."""
    from ouroboros.gateways.claudexor_run_events import RunEvent, RunEventsRead

    read = RunEventsRead(events=[RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in values],
                         through_seq=values[-1]["seq"])
    delegate_progress.emit_stream(body, "run-1", read, after_seq=after)


def _steps(first, last):
    return [_harness(seq, "message", text=f"Step {seq}.") for seq in range(first, last + 1)]


def _shown(rows):
    return [(row["delegated_activity"]["after_seq"], row["delegated_activity"]["through_seq"]) for row in rows]


def _server_bus(monkeypatch):
    from ouroboros import server_liveness
    from supervisor import workers
    from supervisor.event_observation import ObservedEventQueue

    bus = ObservedEventQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: bus)  # the server's bus, for every handler
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 10)  # a slow machine ends no pass of ``_drain``
    return bus


def test_a_frame_withheld_for_an_unreadable_room_stops_counting_at_once_and_its_seqs_replay(tmp_path, monkeypatch):
    """The send seam withholds a progress frame whose room it cannot read now, before any row or broadcast. A store
    that answers it cannot be read is no contention: a typed activity frame is never served again and withdraws what it
    claimed at once, so the next terminal replay shows its seqs in the task's own room. Any other withholding stays
    the seam's own answer."""
    from tests._bindings import break_bindings, heal_bindings

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    body = _body(tmp_path)
    _publish(body, *_steps(1, 2), after=0)
    _publish(body, *_steps(3, 4), after=2)
    break_bindings(tmp_path)
    assert _drain(bus, delivery) is False and bus.qsize() == 0 and live == []
    assert bus.delivered_activity("child", "run-1") == [], "withheld for good: neither frame counts as carried"
    heal_bindings(tmp_path)
    delegate_activity.reset_process_memo()
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    assert _drain(bus, delivery) is False and bus.qsize() == 0
    stored = dialogue_test.log_rows(tmp_path / "logs" / "progress.jsonl")
    assert [(*shown, row["chat_id"]) for shown, row in zip(_shown(stored), stored)] == [(0, 2, 1), (2, 4, 1)]
    assert [row["delegated_activity"] for row in live] == [row["delegated_activity"] for row in stored]

    monkeypatch.setattr(delivery, "send_with_budget", lambda *_a, **_k: {"chat_id": 0, "withheld": "another_reason"})
    _publish(body, *_steps(5, 6), after=4)
    assert _drain(bus, delivery) is False and bus.qsize() == 0
    assert bus.delivered_activity("child", "run-1") == [(1, 6)], "another withholding is not this receipt's to retry"


def test_a_busy_binding_retries_in_place_ahead_of_later_words_and_completions(tmp_path, monkeypatch):
    """The consumer doesn't redispatch the frame or its tail. Terminal catch-up during contention sees it in flight."""
    from ouroboros.store import acquisition_budget
    from supervisor import events, loop_load

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    body, done = _body(tmp_path), []
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda evt, _ctx: done.append((evt["task_id"], len(live))))
    for seq, text in ((1, "Comparing the"), (2, " two readers.")):
        said = _harness(seq, "message", text=text, delta=True)
        said["payload"]["speech"] = {"key": "k1", "op": "fragment"}
        _publish(body, said, after=seq - 1)
    for task_id in ("child", "root"):
        bus.put({"type": "task_done", "task_id": task_id})
    waits, handled = [], []
    worker = _worker(tmp_path, bus, monkeypatch)

    def during_read(wait):
        waits.append(wait)
        if wait > 0:
            assert live == done == [] and bus.qsize() == 0
            assert bus.delivered_activity("child", "run-1") == [(1, 2)]
            delegate_activity.reset_process_memo()
            delegate_progress.emit_retained(worker, "run-1")
            assert bus.qsize() == 0, "nothing is re-enqueued during the retry"

    refusals = _busy_rooms(monkeypatch, 1, during_read)
    consumer = loop_load.ConsumerWindow()
    note = consumer.note

    def record(kind, *args):
        handled.append(kind)
        note(kind, *args)

    monkeypatch.setattr(consumer, "note", record)
    monkeypatch.setattr(loop_load, "CONSUMER", consumer)
    with acquisition_budget(0.125):  # the room retry must not widen its caller's shorter limit
        assert _drain(bus, delivery) is False and bus.qsize() == 0
    stored = dialogue_test.log_rows(tmp_path / "logs" / "progress.jsonl")
    assert _shown(live) == _shown(stored) == [(0, 1), (1, 2)] and done == [("child", 2), ("root", 2)]
    assert waits == [0, 0.125] and refusals == [0]
    assert handled == ["send_message", "send_message", "task_done", "task_done"]
    assert bus.delivered_activity("child", "run-1") == [(1, 2)]


@pytest.mark.parametrize("elapsed", [0.1875, 0.25], ids=["narrower_pass", "exhausted_pass"])
def test_activity_retry_uses_only_the_remaining_consumer_time(tmp_path, monkeypatch, elapsed):
    from ouroboros import server_liveness
    from supervisor import event_observation

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    _publish(_body(tmp_path), *_steps(1, 2), after=0)
    clock, waits = [10.0], []
    fake = SimpleNamespace(monotonic=lambda: clock[0], time=time.time)
    monkeypatch.setattr(server_liveness, "time", fake)
    monkeypatch.setattr(event_observation, "time", fake)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 0.25)

    def during_read(wait):
        waits.append(wait)
        clock[0] = 10.0 + elapsed

    _busy_rooms(monkeypatch, 1, during_read)
    expired = elapsed == 0.25
    assert _drain(bus, delivery) is expired and bus.qsize() == 0
    assert waits == ([0] if expired else [0, 0.0625])
    assert _shown(live) == ([] if expired else [(0, 2)])
    assert bus.delivered_activity("child", "run-1") == ([] if expired else [(1, 2)])


def test_an_unserved_activity_is_withdrawn_and_counted_once_for_silence(tmp_path, monkeypatch):
    from supervisor import events_worker_reports

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    with monkeypatch.context() as producer:
        producer.setattr("ouroboros.utils.utc_now_iso", lambda: "1970-01-01T00:20:34Z")
        _publish(_body(tmp_path), *_steps(1, 2), after=0)
    assert bus.pending_idle_inputs() == {"child"}
    with monkeypatch.context() as contended:
        contended.setattr(events_worker_reports, "time", SimpleNamespace(time=lambda: 4_321.0))
        refusals = _busy_rooms(contended, 2)
        assert _drain(bus, delivery) is False and (bus.qsize(), live, refusals) == (0, [], [0])
        assert bus.pending_idle_inputs() == set() and bus.delivered_activity("child", "run-1") == []
        assert delivery.RUNNING["child"]["last_progress_at"] == 1234
    delegate_activity.reset_process_memo()
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    assert _drain(bus, delivery) is False and _shown(live) == [(0, 2)]


def test_lasting_contention_spends_one_slice_for_all_activities_without_holding_the_suffix(tmp_path, monkeypatch):
    """Await the busy store only once. An unrelated reply and completion run in the same pass."""
    from supervisor import events

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    body, done = _body(tmp_path), []
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda evt, _ctx: done.append(evt["task_id"]))
    for seq in range(1, 5):
        _publish(body, *_steps(seq, seq), after=seq - 1)
    bus.put({"type": "send_message", "chat_id": 8, "text": "An answer in another room."})
    bus.put({"type": "task_done", "task_id": "other"})
    waits = []
    refusals = _busy_rooms(monkeypatch, 5, waits.append)
    assert _drain(bus, delivery) is False and (done, bus.qsize(), refusals) == (["other"], 0, [0])
    assert waits == [0, 0.25, 0, 0, 0]
    assert [(f["chat_id"], f["content"]) for f in live] == [(8, "An answer in another room.")]
    live.clear()
    assert bus.delivered_activity("child", "run-1") == []
    refusals[0] = 0
    delegate_activity.reset_process_memo()
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    assert _drain(bus, delivery) is False and bus.delivered_activity("child", "run-1") == [(1, 4)]
    shown = _shown(live)
    assert shown[0][0] == 0 and shown[-1][1] == 4 and all(a[1] == b[0] for a, b in zip(shown, shown[1:]))


@pytest.mark.parametrize("fails", ["before_the_seam", "in_transport"])
def test_a_failed_send_withdraws_its_claim_only_when_it_surely_sent_nothing(tmp_path, monkeypatch, fails):
    """A frame whose send failed before the send seam's door sent nothing: its claim is withdrawn and a terminal
    replay shows its seqs. Past the door its row was written or retained and its transport may have begun: the
    outcome is unknown, so it stays counted and nothing sends it again, neither the bus nor a replay."""
    from ouroboros import dialogue_store

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    errors = []
    delivery.append_jsonl = lambda _path, row: errors.append(row["type"])

    def boom(*_a, **_k):
        raise OSError("the connection broke")

    if fails == "before_the_seam":
        monkeypatch.setattr(events_chat_delivery, "delegated_activity_meta", boom)
    else:  # its row retained for retry, not stored yet; then the transport breaks
        monkeypatch.setattr(dialogue_store, "append_quietly", lambda *_a, **_k: None)
        monkeypatch.setattr(message_bus, "_send_markdown", boom)
    _publish(_body(tmp_path), *_steps(1, 2), after=0)
    assert _drain(bus, delivery) is False and (errors, bus.qsize()) == (["send_message_event_error"], 0)
    assert bus.delivered_activity("child", "run-1") == ([] if fails == "before_the_seam" else [(1, 2)])
    monkeypatch.setattr(events_chat_delivery, "delegated_activity_meta", delegated_activity_meta)
    delegate_activity.reset_process_memo()
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    if fails == "in_transport":
        assert bus.qsize() == 0 and live == [], "an unknown outcome is never sent again"
    else:
        assert _drain(bus, delivery) is False and _shown(live) == [(0, 2)]


def test_a_line_shown_unreadable_is_carried_and_a_journal_hole_is_asked_of_the_store_once(tmp_path, monkeypatch):
    """A served line the reader could not use is shown as such and counts as carried: a terminal replay neither shows
    it again nor asks the store. A seq the stream skipped is asked of the task's stored rows once per set of retained
    ranges in a process, never on every terminal delivery; a later range that serves it is read, and it is shown."""
    from ouroboros import artifacts, dialogue_store
    from supervisor.event_observation import revoke_activity

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    body = _body(tmp_path)
    unusable = _harness(2, "message", text="Half a thought.")
    unusable["payload"]["speech"] = {}  # stated speech naming no utterance: an unreadable event
    _publish(body, _harness(1, "message", text="Step 1."), unusable, _harness(3, "message", text="Step 3."), after=0)
    _publish(body, _harness(4, "message", text="Step 4."), _harness(6, "message", text="Step 6."), after=3)  # no 5
    assert bus.delivered_activity("child", "run-1") == [(1, 4), (6, 6)]
    assert _drain(bus, delivery) is False and _shown(live) == [(0, 3), (3, 6)]
    reads, probes = [], []
    real_read, real_probes = artifacts.read_actor_source_bytes, dialogue_store.iter_probes
    monkeypatch.setattr(artifacts, "read_actor_source_bytes",
                        lambda root, task_id, ref: reads.append(ref["path"]) or real_read(root, task_id, ref))
    monkeypatch.setattr(dialogue_store, "iter_probes", lambda *a, **k: probes.append(a[1]) or real_probes(*a, **k))
    delegate_activity.reset_process_memo()
    worker = _worker(tmp_path, bus, monkeypatch)
    delegate_progress.emit_retained(worker, "run-1")
    assert bus.qsize() == 0 and probes == ["progress"] and len(reads) == 1, "the hole: asked, read, nothing shown"
    reads.clear(), probes.clear()
    delegate_progress.emit_retained(worker, "run-1")
    assert bus.qsize() == 0 and reads == probes == [], "the same ranges: the hole is not asked again"
    _publish(body, _harness(5, "message", text="Step 5."), after=4)  # a re-read that serves it, its frame lost
    revoke_activity(bus, bus.get_nowait())
    delegate_progress.emit_retained(worker, "run-1")
    assert probes == ["progress"] and _drain(bus, delivery) is False and _shown(live)[-1] == (4, 5)
    assert [part["text"] for part in live[-1]["delegated_activity"]["parts"]] == ["Step 5."]


def test_an_inline_terminal_replay_leaves_the_feeds_unsent_frame_to_the_feed(tmp_path, monkeypatch):
    """An inline task shares the body's view of its run: a frame the feed has not handed over is the feed's. A terminal
    replay the bus can answer leaves that record where it is and shows its seqs from their retained range, once, as a
    worker process's replay does; without an answer it still sends that record first (the frame reported unsent)."""
    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    real_put, refused = bus.put, []

    def put(event):
        if not refused:
            refused.append(event)
            raise BrokenPipeError("the bus went away")
        real_put(event)

    monkeypatch.setattr(bus, "put", put)
    _publish(_body(tmp_path), *_steps(1, 2), after=0)
    pending = delegate_activity._memo("child", "run-1").pending
    assert refused and pending["source"]["ref"] and bus.qsize() == 0
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    assert delegate_activity._memo("child", "run-1").pending is pending, "the replay never commits the feed's record"
    assert _drain(bus, delivery) is False and _shown(live) == [(0, 2)]


def test_a_refused_journal_and_a_stream_handover_do_not_show_the_run_words_twice(tmp_path, monkeypatch):
    """The engine's refusal for good is recorded before the last words of the stream are handed over: from that moment
    the window view may publish the same run from its detail while the speech thread is still publishing what the
    stream brought (#6098). One publisher of a run's live words is active at a time: the window waits for the
    handover, and the words are shown once."""
    from ouroboros.gateways.claudexor_run_events import RunEvent

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    real_put = bus.put
    entered, released = threading.Event(), threading.Event()
    puts = []

    def put(event):
        puts.append(event)
        if len(puts) == 1:  # the speech thread's first put: it is mid-handover until released
            entered.set()
            assert released.wait(timeout=10)
        real_put(event)

    monkeypatch.setattr(bus, "put", put)
    read = RunEventsRead(events=[RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in _steps(1, 2)],
                         through_seq=2,
                         problem={"code": "run_expired_by_retention", "retryable": False, "required_actions": []})

    def speak():
        delegate_progress.emit_stream(_body(tmp_path), "run-1", read, after_seq=0)

    speech = threading.Thread(target=speak)
    speech.start()
    assert entered.wait(timeout=10), "the speech thread never reached its first put"

    def window():
        delegate_progress.emit(_body(tmp_path), "run-1",
                               delegate_progress._Advance(seq=2, events=[], events_omitted=0),
                               detail={"lastSeq": 2, "timeline": []},
                               entry=SimpleNamespace(task_id="child", run_id="run-1"), after_seq=0)

    view = threading.Thread(target=window)
    view.start()
    try:
        view.join(timeout=0.25)
        assert view.is_alive(), "the window view published the run while the speech thread was handing it over"
    finally:
        released.set()
    speech.join(timeout=10)
    view.join(timeout=10)
    assert not speech.is_alive() and not view.is_alive()
    assert _drain(bus, delivery) is False and _shown(live) == [(0, 2)]


def test_a_failed_publish_then_a_terminal_replay_offers_the_run_words_once(tmp_path, monkeypatch):
    """A publish the bus refused keeps the words for the feed's next beat; if the run ends meanwhile and its terminal
    replay shows the same range, the feed must not offer them once more (#6098): the replay commits this process's
    cursor once its frames were answered, and the feed's next beat hands over only what that cursor has not shown."""
    from ouroboros import delegate_feed
    from ouroboros.gateways.claudexor_run_events import RunEvent

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    real_put, refused = bus.put, []

    def put(event):
        if not refused:
            refused.append(event)
            raise BrokenPipeError("the bus went away")
        real_put(event)

    monkeypatch.setattr(bus, "put", put)
    feed = delegate_feed.Feed(tmp_path)
    entry = SimpleNamespace(task_id="child", run_id="run-1")
    target = {"chat_id": 1, "meta": subagent_message_meta(_CHILD, task_id="child", event="progress"),
              "attempt": 0, "direct": False}
    tail = delegate_feed._Tail(entry, target)
    tail.shown = 0  # as the feed's opening sets it: nothing handed over yet
    tail.read = RunEventsRead(events=[RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in _steps(1, 2)],
                              through_seq=2)
    assert feed._publish(tail) is False and len(tail.read.events) == 2
    pending = delegate_activity._memo("child", "run-1").pending
    assert pending is not None and pending["through_seq"] == 2 and bus.qsize() == 0

    monkeypatch.setattr(bus, "put", real_put)  # the run ends: its terminal replay answers the bus again
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    assert delegate_activity._memo("child", "run-1").pending is pending, "the replay leaves the feed's record to the feed"

    assert feed._publish(tail) is True and not tail.read.events and tail.shown == 2
    assert _drain(bus, delivery) is False and _shown(live) == [(0, 2)], "the words are shown once, by the replay"


def test_a_replay_around_carried_seqs_joins_no_speech_and_recalls_no_words_across_them(tmp_path, monkeypatch):
    """A terminal replay shows only the spans no frame carried, and assumes nothing about the seqs between them that
    this process did not show: a complete text after fragments it did not see claims no difference from the part of
    the draft it saw, and a span without words recalls none from before newer words another frame carried."""
    from ouroboros.gateways.claudexor_run_events import RunEvent
    from tests.test_delegated_activity_speech import K1, K2, PARAGRAPH, _said, _stream, _tool

    pieces = [PARAGRAPH[:40], PARAGRAPH[40:80], PARAGRAPH[80:120], PARAGRAPH[120:]]
    sent = []
    worker = _worker(tmp_path, SimpleNamespace(put=sent.append, delivered_activity=lambda *_a: [(3, 4), (7, 8)]),
                     monkeypatch)
    for values in (_stream(1, pieces[:2], K1, complete=False), _stream(3, pieces[2:], K1, complete=False),
                   [_said(5, PARAGRAPH, K1, "complete"), _tool(6)],
                   [_said(7, "Newer words.", K2, "complete"), _tool(8)], [_tool(9), _tool(10, "Edit")]):
        assert delegate_activity._persist(worker, "child", "run-1",
                                          [RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in values])
    delegate_progress.emit_retained(worker, "run-1")
    assert _spans(sent) == [(0, 2), (4, 6), (8, 10)]
    _draft, complete, tools = (frame["progress_meta"]["delegated_activity"] for frame in sent)
    assert complete["parts"][0]["text"] == PARAGRAPH and not {"updated", "carried"} & complete["parts"][0].keys(), \
        "only part of the draft was shown here: a difference is unknown, never invented"
    assert "latest_message" not in tools, "newer words were carried between: none from before them is recalled"


def test_a_frame_the_agent_reports_unsent_stays_owed_and_goes_first_next_time(tmp_path, monkeypatch):
    """``Agent._emit_progress`` answers False when it put nothing (its bus refused the put). The per-task binder
    passes that answer on, so the retained replay keeps the frame pending instead of counting it shown: the next
    delivery sends it first, then the rest."""
    from ouroboros.gateways.claudexor_run_events import RunEvent

    sent, open_bus = [], {"open": False}

    def put(event):
        if not open_bus["open"]:
            raise BrokenPipeError("the bus went away")
        sent.append(event)

    worker = _worker(tmp_path, SimpleNamespace(put=put), monkeypatch)
    for first in (1, 3):
        values = [_harness(seq, "message", text=f"Step {seq}.") for seq in (first, first + 1)]
        assert delegate_activity._persist(worker, "child", "run-1",
                                          [RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in values])
    delegate_progress.emit_retained(worker, "run-1")
    assert sent == [] and delegate_activity._memo("child", "run-1").pending["through_seq"] == 2
    open_bus["open"] = True
    delegate_progress.emit_retained(worker, "run-1")
    assert _spans(sent) == [(0, 2), (2, 4)]


def test_a_late_range_fills_the_hole_an_earlier_range_left_within_one_replay(tmp_path, monkeypatch):
    """A retained range keeps only the seqs its read served: a hole inside it (here seq 2, served later in a range of
    its own) is that record's gap, never a seq it shows. One terminal replay after a lost bus recovers every seq
    once, each under its own range's ref with that range's gaps and no words joined across the hole, and leaves this
    process's own view (a live follow's cursor and recap) as it was. A range that is not JSON shows nothing, counts
    as nothing carried and holds no later range back. Once stored, the next replay finds every seq carried."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.delegate_custody import custody_root
    from ouroboros.gateways.claudexor_run_events import RunEvent
    from supervisor import workers
    from supervisor.event_observation import ObservedEventQueue, activity_spans

    bus = ObservedEventQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: bus)
    delivery, _live, _outbound = _delivery(tmp_path, monkeypatch)
    worker = _worker(tmp_path, bus, monkeypatch)

    def keep(*seqs):
        values = [_harness(seq, "message", text=f"Step {seq}.") for seq in seqs]
        return delegate_activity._persist(worker, "child", "run-1",
                                          [RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in values])

    refs = [keep(1, 3), keep(2), keep(6)]
    store_actor_source_bytes(custody_root(worker), "child", category=delegate_activity.SOURCE_CATEGORY,
                             source_id=delegate_activity._source_id("run-1", 4, 5), data=b"{not json\n",
                             extension="jsonl")
    view = delegate_activity._memo("child", "run-1")  # a live follow of this process has shown through seq 6
    view.shown_through, view.latest_message = 6, {"seq": 6, "text": "The follow's own words."}
    delegate_progress.emit_retained(worker, "run-1")
    frames = [bus.get_nowait() for _ in range(bus.qsize())]
    activities = [frame["progress_meta"]["delegated_activity"] for frame in frames]
    assert _spans(frames) == [(0, 3), (1, 2), (5, 6)]
    assert [[part["text"] for part in activity["parts"]] for activity in activities] == [
        ["Step 1.", "Step 3."], ["Step 2."], ["Step 6."]]
    assert [activity["source"]["ref"] for activity in activities] == refs
    assert [activity.get("gaps") for activity in activities] == [
        [{"after_seq": 1, "through_seq": 2, "reason": "not_served"}], None, None]
    assert (view.shown_through, view.latest_message, view.speech_whole, view.pending) == (
        6, {"seq": 6, "text": "The follow's own words."}, None, None), "the follow's view stays its own"
    delegate_progress.emit_retained(worker, "run-1")
    assert bus.qsize() == 0, "the bus carried each recovered seq once; the range that is not JSON stays unshown"

    for frame in frames:
        assert events_chat_delivery._handle_send_message(frame, delivery)
    assert sorted(seq for row in dialogue_test.log_rows(tmp_path / "logs" / "progress.jsonl")
                  for first, last in activity_spans(row["delegated_activity"]) for seq in range(first, last + 1)) == [
        1, 2, 3, 6]
    bus = ObservedEventQueue()  # the server restarted: its bus starts empty
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: bus)
    delegate_activity.reset_process_memo()
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    assert bus.qsize() == 0, "the stored rows prove every recovered seq carried"


def test_a_terminal_replay_reads_stored_rows_only_from_a_store_already_there_and_free(tmp_path, monkeypatch):
    """The task's stored rows supplement the bus only as the dialogue store is now (``acquisition_budget(0)``,
    ``existing_only``): a store not there, beside legacy chain files a cutover would import, is never created from
    here, and one another connection holds is never waited for. Either proves nothing, so the replay shows at once
    what it would have proved; read freely, the store proves its rows' seqs carried."""
    import sqlite3
    import time

    from ouroboros import dialogue_store, store
    from ouroboros.gateways.claudexor_run_events import RunEvent

    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")  # a held write lock excludes readers
    delivery, _live, _outbound = _delivery(tmp_path, monkeypatch)
    sent = []
    worker = _worker(tmp_path, SimpleNamespace(put=sent.append, delivered_activity=lambda *_a: []), monkeypatch)
    for first in (1, 3):
        values = [_harness(seq, "message", text=f"Step {seq}.") for seq in (first, first + 1)]
        assert delegate_activity._persist(worker, "child", "run-1",
                                          [RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in values])
    legacy = tmp_path / "logs" / "progress.jsonl"
    legacy.write_text(json.dumps({"ts": "2026-09-27T12:00:00Z", "chat_id": 1, "text": "Earlier."}) + "\n")
    delegate_progress.emit_retained(worker, "run-1")
    assert _spans(sent) == [(0, 2), (2, 4)] and not dialogue_store.present(tmp_path), "never a cutover from here"

    legacy.unlink()
    assert events_chat_delivery._handle_send_message(sent[0], delivery)  # stored: the first frame's seqs
    sent.clear()
    with contextlib.closing(sqlite3.connect(dialogue_store.path(tmp_path), isolation_level=None)) as holder:
        holder.execute("BEGIN EXCLUSIVE")
        started = time.monotonic()
        delegate_progress.emit_retained(worker, "run-1")
        waited = time.monotonic() - started
        holder.rollback()
    assert _spans(sent) == [(0, 2), (2, 4)] and waited < store.STORE_WAIT_SEC / 2, waited
    sent.clear()
    delegate_progress.emit_retained(worker, "run-1")
    assert _spans(sent) == [(2, 4)], "a store read freely proves its rows' seqs carried"


def test_a_wakes_read_over_a_reclaimed_journal_reads_detail_and_delivers_the_same_result(tmp_path, monkeypatch):
    """The wake's one read over the real gateway and socket, for one ended run with its journal kept and then
    reclaimed by retention: the result is the same, read from the detail; the journal is the body's to read
    (``tests/test_body_feed.py``)."""
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _nanny_ctx

    detail = {"lastSeq": 2, "summary": {"runId": "run-1", "state": "succeeded", "effectiveAccess": "readonly"},
              "timeline": [], "primaryOutput": {"kind": "answer", "text": "done", "truncated": False}}
    attention = {"wakeReason": "attention", "attention": [0],
                 "summaries": [{"status": "succeeded", "pending": False, "token": "a" * 43, "problem": None}]}
    monkeypatch.setattr(delegate, "_capture_terminal_patch", lambda *a, **k: None)
    seen = {}
    for case, journal, tail in (
            ("kept", [_harness(1, "message", text="Working on it."), _run_event(2, "run.completed")], "event: end\ndata: {}\n\n"),
            ("reclaimed", [], _refusal("run_expired_by_retention", False))):
        delegate_activity.reset_process_memo()
        (tmp_path / case).mkdir()
        ctx = _nanny_ctx(tmp_path / case, task_id="child")
        ctx.task_attempt = 0
        monkeypatch.setitem(delegate._CUSTODY, "run-1", RunCustody(task_id="child", run_id="run-1", route_id="claude",
                                                                    model="m", access="readonly"))
        engine = LoopbackEngine(journal, tail=tail, detail=detail, attention=attention)
        with engine.serving() as gateway:
            result = json.loads(delegate._read_run(ctx, "run-1", 0, gateway=gateway))
        seen[case] = (result, engine)
    (kept, kept_engine), (reclaimed, engine) = seen["kept"], seen["reclaimed"]
    assert reclaimed == kept and kept["status"] == "terminal", "a journal the engine reclaimed never changes the result"
    assert engine.stream_reads() == [] == kept_engine.stream_reads(), "the wake reads no journal: it is the body's"
    assert ("GET", "/v2/runs/run-1", None) in engine.requests, "the wake's one read is the detail"
    assert not [body for method, path, body in engine.requests if path == "/v2/runs/wait-many"
                and body["targets"][0]["runId"] == "run-1"], "and no attention is read for it"


def test_the_binder_delivery_and_replay_drop_a_foreign_or_malformed_record(tmp_path):
    record = {"v": 1, "task_id": "child", "run_id": "run-1", "after_seq": 0, "through_seq": 2,
              "source": {"kind": "run_events"}, "parts": [{"kind": "message", "text": "hi", "actor": "claude/a01"}]}
    assert delegated_activity_meta(record, task_id="child") == record
    for change in ({"task_id": "parent"}, {"after_seq": 2}, {"v": 2}, {"source": {"kind": "prose"}},
                   {"parts": [{"kind": "speech", "text": "hi"}]}, {"parts": [{"kind": "message", "text": "x" * 70_000}]}):
        assert delegated_activity_meta({**record, **change}, task_id="child") == {}
    agent, events = _agent(SimpleNamespace(task_attempt=0))
    OuroborosAgent._emit_progress(agent, "run progress", delegated_activity=record)
    OuroborosAgent._emit_progress(agent, "foreign", delegated_activity={**record, "task_id": "parent"})
    assert events.get_nowait()["progress_meta"]["delegated_activity"] == record
    assert "delegated_activity" not in events.get_nowait()["progress_meta"]
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "chat.jsonl").touch()
    (logs / "progress.jsonl").write_text(json.dumps({
        "ts": "2026-09-27T00:00:00Z", "task_id": "parent", "content": "note", "delegated_activity": record,
    }) + "\n")
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"limit": "10"})))
    row, = json.loads(response.body)["messages"]
    assert row["text"] == "note" and "delegated_activity" not in row


def test_telegram_card_leads_with_the_executors_latest_words_and_keeps_its_counts():
    from skills.telegram.lib.telegram_state import _subagent_card_text

    record = {"v": 1, "task_id": "child", "run_id": "run-1", "after_seq": 0, "through_seq": 9,
              "source": {"kind": "run_events"},
              "parts": [{"kind": "message", "actor": "claude/a01", "text": "Tracing the Telegram consumer."},
                        {"kind": "problem", "actor": "claude/a01", "label": "Bash", "text": "exit 1"}],
              "technical": {"count": 7, "labels": [["Read", 4], ["Bash", 3]]}}
    event = {"subagent_event": "progress", "subagent_task_id": "child-task-1", "subagent_role": "critic",
             "text": "💬 🛰 delegated run run-1 @seq 9\n[claude/a01] Bash · tool_result", "delegated_activity": record}
    card = _subagent_card_text(event, "progress", "en")
    assert card.splitlines()[1:] == ["claude · a01: Tracing the Telegram consumer.", "⚠ claude · a01 Bash: exit 1",
                                     "7 technical events · Read ×4 · Bash ×3", "Full ref: task child-task-1"]
    event.pop("delegated_activity")
    assert "tool_result" in _subagent_card_text(event, "progress", "en"), "a frame without the record is unchanged"


@pytest.mark.parametrize(("problem_count", "recap"), [(1, True), (8, False)])
def test_telegram_long_speech_preserves_problems_gaps_and_full_task_reference(recap, problem_count):
    from skills.telegram.lib.telegram_state import _subagent_card_text

    speech = {"kind": "message", "actor": "claude/a01", "text": "I am reading the consumer. " * 100}
    activity = {"v": 1, "task_id": "child-full-id", "run_id": "run-1", "after_seq": 0, "through_seq": 9,
                "source": {"kind": "run_events", "read_through": 7},
                "parts": [{"kind": "problem", "actor": "claude/a01", "label": "Bash", "text": "exit 1"}] * problem_count
                         + [{"kind": "thinking", "text": "PRIVATE_THINKING"}],
                "gaps": [{"after_seq": 7, "through_seq": 9, "reason": "read_bound:time", "final": True}],
                "technical": {"count": 7, "labels": [["Read", 7]]}}
    if recap:
        activity["latest_message"] = speech
    else:
        activity["parts"].insert(0, speech)
    card = _subagent_card_text({"subagent_task_id": "child-full-id", "delegated_activity": activity}, "progress", "en")
    assert "I am reading the consumer" in card
    assert "OMISSION NOTE" in card
    assert "exit 1" in card and card.index("I am reading") < card.index("exit 1")
    assert "not shown" in card.lower() and "8–9" in card
    assert "thinking" in card and "details" in card and "PRIVATE_THINKING" not in card
    assert "7 technical events" in card
    if problem_count > 1:
        assert f"{problem_count} problems" in card
    assert "Full ref: task child-full-id" in card


def test_permanent_fallback_replays_all_retained_words_after_repeated_emission_failure(tmp_path):
    from ouroboros.gateways.claudexor_run_events import RunEvent, RunEventsRead

    ctx = _ctx(tmp_path, [])
    ctx.emit_progress_fn = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("closed channel"))
    problem = {"code": "run_expired_by_retention", "retryable": False, "required_actions": []}
    for seq, text in ((1, "one"), (2, "two")):
        value = _harness(seq, "message", text=text)
        read = RunEventsRead(events=[RunEvent(seq, value["type"], json.dumps(value), value)], through_seq=seq,
                             problem=problem if seq == 2 else None)
        delegate_progress.emit_stream(ctx, "run-1", read, after_seq=seq - 1)
    records = _records(ctx, SimpleNamespace(), 3)
    assert [part["text"] for record in records for part in record["parts"]] == ["one", "two"]
    assert records[-1]["gaps"] == [{"after_seq": 2, "through_seq": 3,
                                    "reason": "stream_error:run_expired_by_retention", "retryable": False}]
    assert delegate_activity._memo("child", "run-1").shown_through == 3


def test_permanent_refusal_is_published_even_when_no_unread_tail_remains(tmp_path, monkeypatch):
    from ouroboros.gateways.claudexor_run_events import RunEvent, RunEventsRead

    monkeypatch.setattr(delegate_activity, "_persist", lambda *_a, **_kw: {})
    value = _harness(1, "message", text="long words " * 2000)
    read = RunEventsRead(events=[RunEvent(1, value["type"], json.dumps(value), value)], through_seq=1,
                         problem={"code": "run_expired_by_retention", "retryable": False, "required_actions": []})
    ctx = _ctx(tmp_path, [])
    records = list(delegate_activity.stream_observations(ctx, "run-1", read, after=0))
    record, commit = records[0]
    commit()
    assert record["source"]["retained"] is False and record["parts"][0]["truncated"] is True
    assert record["source"]["retryable"] is False and not record.get("gaps")
    assert record["source"]["reason"] == "stream_error:run_expired_by_retention"


def test_a_read_with_more_holes_than_one_record_names_is_claimed_whole_and_never_replayed(tmp_path, monkeypatch):
    """One read whose served seqs alternate with skipped ones past ``_MAX_PARTS`` holes: one record would fold its
    tail into a ``not_read`` gap, which claims none of the seqs it showed, so every terminal replay would show those
    words again. Its frames claim every served seq: a terminal replay shows nothing, while they still wait in a
    backlog and twice after, and a later range that serves a skipped seq still shows it."""
    from supervisor.event_observation import revoke_activity

    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    body, served = _body(tmp_path), list(range(2, 201, 2))
    _publish(body, *(_harness(seq, "message", text=f"Step {seq}.") for seq in served), after=0)
    backlog = bus.qsize()
    delegate_activity.reset_process_memo()  # a worker's terminal replay, the frames still queued: 100 disjoint claims
    delegate_progress.emit_retained(_worker(tmp_path, bus, monkeypatch), "run-1")
    assert backlog > 1 and bus.qsize() == backlog, "a queued frame's seqs are never shown again"
    assert _drain(bus, delivery) is False and not any(
        gap["reason"] == "not_read" for row in live for gap in row["delegated_activity"].get("gaps") or [])
    assert [seq for row in live for part in row["delegated_activity"]["parts"]
            for seq in [part["seq"]]] == served, "every served seq shown once, in order"
    delegate_activity.reset_process_memo()
    worker = _worker(tmp_path, bus, monkeypatch)
    for _ in range(2):
        delegate_progress.emit_retained(worker, "run-1")
        assert bus.qsize() == 0, "nothing a frame showed is shown again"
    _publish(body, _harness(101, "message", text="Step 101."), after=100)  # a re-read serves a skipped seq; lost
    revoke_activity(bus, bus.get_nowait())
    delegate_progress.emit_retained(worker, "run-1")
    assert _drain(bus, delivery) is False and [part["text"] for part in live[-1]["delegated_activity"]["parts"]] == [
        "Step 101."]


@pytest.mark.parametrize("served", [(1, 3), (2, *range(10**12, 10**12 + 40, 2))], ids=["hole", "wide-and-sparse"])
def test_a_replay_after_a_withdrawal_names_a_ranges_holes_again_in_few_records_not_one_put_per_seq(
        tmp_path, monkeypatch, served):
    """Learn holes while a queued frame counts as carried. After its binding retry fails, the same worker restores
    the events and interior gaps in one put without iterating the numeric width."""
    from ouroboros import artifacts

    def event_sized_range(*args):
        result = range(*args)
        assert len(result) <= len(served), "replay may iterate events, not the seq numbers inside a gap"
        return result

    monkeypatch.setattr(delegate_activity, "range", event_sized_range, raising=False)
    bus = _server_bus(monkeypatch)
    delivery, live, _outbound = _delivery(tmp_path, monkeypatch)
    _publish(_body(tmp_path), *(_harness(seq, "message", text=f"Step {seq}.") for seq in served), after=0)
    reads, real_read = [], artifacts.read_actor_source_bytes
    monkeypatch.setattr(artifacts, "read_actor_source_bytes",
                        lambda root, task_id, ref: reads.append(ref) or real_read(root, task_id, ref))
    delegate_activity.reset_process_memo()  # this worker did not publish the queued frame
    worker = _worker(tmp_path, bus, monkeypatch)
    for _ in range(2):
        delegate_progress.emit_retained(worker, "run-1")
        assert (bus.qsize(), len(reads)) == (1, 1), "the queued frame carries the events and its holes are read once"
    refusals = _busy_rooms(monkeypatch, 2)
    assert _drain(bus, delivery) is False and (bus.qsize(), live, refusals) == (0, [], [0])
    assert bus.delivered_activity("child", "run-1") == []

    delegate_progress.emit_retained(worker, "run-1")
    assert bus.qsize() == 1
    activity = bus.get_nowait()["progress_meta"]["delegated_activity"]
    assert reads == [activity["source"]["ref"]] * 2
    assert (activity["after_seq"], activity["source"]["read_through"]) == (0, served[-1])
    assert [part["text"] for part in activity["parts"]] == [f"Step {seq}." for seq in served]
    assert activity["gaps"] == [{"after_seq": lo, "through_seq": hi - 1, "reason": "not_served"}
                                for lo, hi in zip((0, *served), served) if lo + 1 < hi]
    assert bus.delivered_activity("child", "run-1") == [(seq, seq) for seq in served]


@pytest.mark.parametrize("withdraw_tail", [False, True], ids=["gap-after", "gap-before"])
def test_a_split_frames_withdrawn_slice_keeps_its_adjacent_gap(tmp_path, monkeypatch, withdraw_tail):
    from ouroboros import artifacts
    from supervisor.event_observation import activity_spans, revoke_activity

    bus = _server_bus(monkeypatch)
    served = range(2, 83, 2)
    _publish(_body(tmp_path), *(_harness(seq, "message", text=f"Step {seq}.") for seq in served), after=0)
    delegate_activity.reset_process_memo()
    worker = _worker(tmp_path, bus, monkeypatch)
    reads, real_read = [], artifacts.read_actor_source_bytes
    monkeypatch.setattr(artifacts, "read_actor_source_bytes",
                        lambda root, task_id, ref: reads.append(ref) or real_read(root, task_id, ref))
    delegate_progress.emit_retained(worker, "run-1")  # learn the holes before anything is withdrawn
    first, last = (entry[0] for entry in bus.drain(10))
    assert _spans([first, last]) == [(0, 80), (80, 82)] and len(reads) == 1
    revoke_activity(bus, last if withdraw_tail else first)
    delegate_progress.emit_retained(worker, "run-1")
    replayed = [entry[0]["progress_meta"]["delegated_activity"] for entry in bus.drain(10)]
    assert len(reads) == 2 and all(record["source"]["ref"] == reads[0] for record in replayed)
    recovered = [lo for record in replayed for lo, hi in activity_spans(record) if lo == hi]
    assert recovered == ([82] if withdraw_tail else list(range(2, 81, 2)))
    assert replayed[-1]["gaps"][-1] == {"after_seq": 80, "through_seq": 81, "reason": "not_served"}
    delegate_progress.emit_retained(worker, "run-1")
    assert bus.qsize() == 0 and len(reads) == 2


def test_a_replay_keeps_records_apart_at_a_seq_another_frame_carries_and_shows_a_later_ranges_fill(tmp_path, monkeypatch):
    """Within one range, missing seqs on both sides of a seq another frame still carries stay two records: that seq is
    not reported as a gap because it was served elsewhere. A hole a later range filled
    replays from that range once its own frame is withdrawn."""
    from supervisor.event_observation import revoke_activity

    bus = _server_bus(monkeypatch)
    _publish(_body(tmp_path), *(_harness(seq, "message", text=f"Step {seq}.") for seq in (2, 4, 6, 8)), after=0)
    worker = _worker(tmp_path, bus, monkeypatch)
    delegate_activity.reset_process_memo()
    delegate_progress.emit_retained(worker, "run-1")  # holes 3, 5 and 7 learned while the frame is carried
    _publish(_body(tmp_path), _harness(5, "message", text="Step 5."), after=4)  # a later read served seq 5
    delegate_progress.emit_retained(worker, "run-1")  # same worker; the changed source set invalidates cached hole 5
    queued = [bus.get_nowait() for _ in range(bus.qsize())]
    assert _spans(queued) == [(0, 8), (4, 5)]
    original, fill = (frame["progress_meta"]["delegated_activity"]["source"]["ref"] for frame in queued)
    revoke_activity(bus, queued[0])
    delegate_progress.emit_retained(worker, "run-1")
    replayed = [bus.get_nowait() for _ in range(bus.qsize())]
    assert _spans(replayed) == [(0, 4), (5, 8)]
    activities = [frame["progress_meta"]["delegated_activity"] for frame in replayed]
    assert [[part["text"] for part in activity["parts"]] for activity in activities] == [
        ["Step 2.", "Step 4."], ["Step 6.", "Step 8."]]
    assert [activity["gaps"] for activity in activities] == [
        [{"after_seq": 0, "through_seq": 1, "reason": "not_served"},
         {"after_seq": 2, "through_seq": 3, "reason": "not_served"}],
        [{"after_seq": 6, "through_seq": 7, "reason": "not_served"}]]
    assert [activity["source"]["ref"] for activity in activities] == [original, original]
    revoke_activity(bus, queued[1])
    delegate_progress.emit_retained(worker, "run-1")
    filled = [bus.get_nowait() for _ in range(bus.qsize())]
    assert _spans(filled) == [(4, 5)]
    activity = filled[0]["progress_meta"]["delegated_activity"]
    assert activity["source"]["ref"] == fill and activity["parts"][0]["text"] == "Step 5."


@pytest.mark.parametrize("fault", ["io", "sha256"])
def test_a_legacy_range_with_unknown_framing_is_asked_once_and_a_failed_read_is_asked_again(
        tmp_path, monkeypatch, fault):
    """A verified legacy range with ambiguous framing yields no frame and is not asked for again. Unverified bytes prove
    nothing missing; the same worker retries that range under the same ref once the read can succeed."""
    from ouroboros import artifacts, dialogue_store
    from ouroboros.delegate_custody import custody_root
    from ouroboros.gateways.claudexor_run_events import RunEvent

    bus = _server_bus(monkeypatch)
    delegate_activity.reset_process_memo()
    worker = _worker(tmp_path, bus, monkeypatch)
    refs = []
    for first in (1, 5, 7):
        refs.append(delegate_activity._persist(worker, "child", "run-1", [
            RunEvent(v["seq"], v["type"], json.dumps(v), v) for v in _steps(first, first + 1)]))
    root = custody_root(worker)
    malformed = artifacts.store_actor_source_bytes(root, "child", category=delegate_activity.SOURCE_CATEGORY,
                                                   source_id=delegate_activity._source_id("run-1", 3, 4),
                                                   data=b"{not json\n", extension="jsonl")
    path = artifacts.task_artifact_dir_path(root, "child") / refs[-1]["path"]
    original = path.read_bytes()
    if fault == "sha256":
        path.write_bytes(original.replace(b"Step 7.", b"Fake 7."))  # same filename and byte count; fails verification
    reads, probes, recovered = [], [], False
    real_read, real_probes = artifacts.read_actor_source_bytes, dialogue_store.iter_probes

    def read(root, task_id, ref):
        reads.append(ref)
        if fault == "io" and not recovered and ref == refs[-1]:
            raise OSError("source temporarily unavailable")
        return real_read(root, task_id, ref)

    monkeypatch.setattr(artifacts, "read_actor_source_bytes", read)
    monkeypatch.setattr(dialogue_store, "iter_probes", lambda *a, **k: probes.append(a[1]) or real_probes(*a, **k))
    delegate_progress.emit_retained(worker, "run-1")
    read_refs = [refs[0], {key: malformed[key] for key in refs[0]}, refs[1], refs[2]]
    assert bus.qsize() == 2 and reads == read_refs and probes == ["progress"]
    assert bus.delivered_activity("child", "run-1") == [(1, 2), (5, 6)]
    recovered = True
    if fault == "sha256":
        path.write_bytes(original)
    delegate_progress.emit_retained(worker, "run-1")
    assert bus.qsize() == 3 and reads == [*read_refs, refs[2]] and probes == ["progress"] * 2
    delegate_progress.emit_retained(worker, "run-1")
    assert bus.qsize() == 3 and reads == [*read_refs, refs[2]] and probes == ["progress"] * 2, "no more hole reads"
    shown = [bus.get_nowait() for _ in range(bus.qsize())]
    assert _spans(shown) == [(0, 2), (4, 6), (6, 8)]
    activity = shown[-1]["progress_meta"]["delegated_activity"]
    assert activity["source"]["ref"] == refs[2] and [part["text"] for part in activity["parts"]] == ["Step 7.", "Step 8."]
