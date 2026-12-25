"""The room-work stand's scripted model: the words its roots open with and the mock model's answer per marker.

``test_room_work_backend_browser`` (and the suites built on it) serves ``ScriptedModel`` at the ``fixtures_mock_llm``
handler seam of the real server; ``test_stub_turn_texts`` reads calls the product builds with the same double. A shared
fixture module, never a test: a test imports it from here, not from another test
(docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

import json
import re
import threading

ALPHA, BRAVO, CHARLIE = "rw-alpha", "rw-bravo", "rw-charlie"
TEXT = {
    ALPHA: "RW-ALPHA-9K: inventory the available tools, then report back.",
    BRAVO: "RW-BRAVO-9K: draft the weekly summary of the reading notes.",
    CHARLIE: "RW-CHARLIE-9K: tidy the archived notes.",
}
QUESTION = "Which evidence should the weekly summary cite first?"


def _reply(handler, payload, message, finish):
    streaming = payload.get("stream") is True
    if streaming and message.get("tool_calls"):
        message = {**message, "tool_calls": [{**call, "index": index}
                                             for index, call in enumerate(message["tool_calls"])]}
    choice = {"index": 0, "finish_reason": finish, ("delta" if streaming else "message"): message}
    answer = {"id": "rw-completion", "object": "chat.completion", "choices": [choice],
              "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    body = (f"data: {json.dumps(answer)}\n\ndata: [DONE]\n\n" if streaming else json.dumps(answer)).encode()
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
    except OSError:
        pass  # the calling worker was stopped while this call was held


class ScriptedModel:
    """``holds`` maps a marker to the Event its FIRST main call waits on; ``ask`` makes a marker's
    first main call an ``escalate`` that waits for the owner. Everything else answers ``OK``. Each call is
    recorded with its synthetic input line, including when it names no work."""

    def __init__(self, monkeypatch, *, holds=(), ask=()):
        from tests import fixtures_mock_llm

        self.lock = threading.Lock()
        self.calls: list[tuple[str, bool, dict]] = []
        self.release = {marker: threading.Event() for marker in holds}
        self.entered = {marker: threading.Event() for marker in [*holds, *ask]}
        self.ask = set(ask)
        self.teardown = threading.Event()
        monkeypatch.setattr(fixtures_mock_llm._Handler, "do_POST", lambda handler: self.handle(handler))

    def markers(self):
        return [*self.release, *self.ask]

    def marker(self, payload):
        return self._read_input(payload)[0]

    def _read_input(self, payload):
        from tests.system_e2e.harness import stand_inputs, stand_marker

        def identify(line):
            found = re.match(r"[\w-]+(?=[:\s]|$)", line)
            return found[0] if found and found[0] in self.markers() else ""

        inputs = stand_inputs(payload)
        return stand_marker(inputs, identify) or "OTHER", inputs

    def main_calls(self, marker):
        with self.lock:
            return sum(1 for name, main, _asked in self.calls if main and name == marker)

    def handle(self, handler):
        from tests.system_e2e.harness import stand_prompt_facts

        length = int(handler.headers.get("Content-Length", 0) or 0)
        payload = json.loads(handler.rfile.read(length) or b"{}")
        marker, inputs = self._read_input(payload)
        main = bool(payload.get("tools"))
        with self.lock:
            self.calls.append((marker, main, stand_prompt_facts(inputs)))
            ordinal = sum(1 for name, is_main, _asked in self.calls if is_main and name == marker)
        message, finish = {"role": "assistant", "content": "OK"}, "stop"
        if main and ordinal == 1 and marker in self.entered:
            self.entered[marker].set()
        if main and ordinal == 1 and marker in self.release:
            self.release[marker].wait(600)
        elif main and ordinal == 1 and marker in self.ask:
            message, finish = {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_rw_question", "type": "function", "function": {"name": "escalate", "arguments": json.dumps({
                    "question": QUESTION, "wait_for_answer": True,
                    "options": [{"label": "The primary notes"}, {"label": "The replication"}]})}}]}, "tool_calls"
        elif main and ordinal == 2 and marker in self.ask:
            # The wait keeps the turn parked; a call here means it resumed (an answer or a stop).
            self.teardown.wait(600)
        _reply(handler, payload, message, finish)

    def finish(self):
        for event in self.release.values():
            event.set()
        self.teardown.set()
