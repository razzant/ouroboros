"""The owner-controls stand's scripted model: the words its roots open with and the mock model's answer per root.

``test_batch4_owner_controls_browser`` (and the suites built on it) serves ``_ScriptedModel`` at the
``fixtures_mock_llm`` handler seam of the real server; ``test_stub_turn_texts`` reads calls the product builds with the
same double. A shared fixture module, never a test: a test imports it from here, not from another test
(docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

import json
import re
import threading

ALPHA, BRAVO, CHARLIE, DELTA = "b4-alpha", "b4-bravo", "b4-charlie", "b4-delta"
_TEXT = {ALPHA: "ALPHA-7Q: inventory the available tools, then report.",
         BRAVO: "BRAVO-7Q: draft the weekly summary.",
         CHARLIE: "CHARLIE-7Q: tidy the notes.",
         DELTA: "DELTA-7Q: collect the open questions."}


class _ScriptedModel:
    """The mock model's answers per root: a held first ALPHA call that returns a tool
    call, BRAVO's first call and every DELTA call held until teardown, and ``OK`` for
    everything else. ``returned_work`` makes BRAVO's returned attempt call a tool first.
    Each call is recorded with its synthetic input line and the tool-call ids its messages
    carry back (``carried_calls`` reads them). How ALPHA's held call ended,
    and whether BRAVO's first call arrived while it was still held, are recorded under
    the lock before that answer is sent (``alpha_facts`` reads them); ``alpha_answered``
    is set once the answer was written or found its connection gone (``alpha_reply``)."""

    def __init__(self, monkeypatch, *, returned_work=False):
        from tests import fixtures_mock_llm

        self.returned_work = returned_work
        self.alpha_sent, self.alpha_release = threading.Event(), threading.Event()
        self.alpha_answered = threading.Event()
        self.bravo_sent, self.delta_sent, self.teardown = threading.Event(), threading.Event(), threading.Event()
        self.lock = threading.Lock()
        self.calls: list[tuple] = []  # (root, main, prompt fact, carried call ids); SleepModel: (root, main)
        # ALPHA's first call: "held", then "released" by the test or "expired" by its own bound; and that state
        # as BRAVO's first call found it on arrival. Both change only under the lock.
        self.alpha_hold = self.bravo_met = ""
        # How that call's answer left: "SSE written" or "JSON written" to its connection, as the call asked, or
        # "connection closed" when no caller was left.
        self.alpha_reply = ""
        monkeypatch.setattr(fixtures_mock_llm._Handler, "do_POST", lambda handler: self.handle(handler))

    def main_calls(self, marker):
        """Tool-bearing calls read as ``marker``. One this stand cannot attribute (``OTHER``) could let an
        assertion that a root never ran pass in silence, so while one is recorded every count fails and lists it."""
        with self.lock:
            unread = [call for call in self.calls if call[:2] == ("OTHER", True)]
            assert not unread, f"a tool-bearing call this stand cannot attribute to a root: {unread}"
            return sum(1 for call in self.calls if call[:2] == (marker, True))

    def carried_calls(self, marker):
        """The tool-call ids the messages of ``marker``'s tool-bearing calls carried back to the model."""
        with self.lock:
            return sorted({ident for call in self.calls if call[:2] == (marker, True) for ids in call[3:4]
                           for ident in ids})

    def alpha_facts(self):
        with self.lock:
            return {"alpha_hold": self.alpha_hold, "bravo_met": self.bravo_met, "alpha_reply": self.alpha_reply}

    def marker(self, payload):
        return self._read_input(payload)[0]

    def _read_input(self, payload):
        from tests.system_e2e.harness import stand_inputs, stand_marker

        inputs = stand_inputs(payload)
        if inputs and inputs[0][0] == "continue":
            return "SUCCESSOR", inputs

        def identify(line):
            found = re.match(r"(ALPHA|BRAVO|CHARLIE|DELTA)-7Q(?=[:\s]|$)", line)
            return found[1] if found else ""

        return stand_marker(inputs, identify) or "OTHER", inputs

    def handle(self, handler):
        from tests.system_e2e.harness import stand_prompt_facts

        length = int(handler.headers.get("Content-Length", 0) or 0)
        payload = json.loads(handler.rfile.read(length) or b"{}")
        marker, inputs = self._read_input(payload)
        main = bool(payload.get("tools"))
        with self.lock:
            self.calls.append((marker, main, stand_prompt_facts(inputs), _carried_calls(payload)))
            ordinal = sum(1 for call in self.calls if call[:2] == (marker, True))
            held = main and marker == "ALPHA" and ordinal == 1
            if held:
                self.alpha_hold = "held"
            elif main and marker == "BRAVO" and ordinal == 1:
                self.bravo_met = self.alpha_hold
        message, finish = {"role": "assistant", "content": "OK"}, "stop"
        if held:
            self.alpha_sent.set()
            released = self.alpha_release.wait(240)
            with self.lock:
                self.alpha_hold = "released" if released else "expired"
            message, finish = {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_inventory", "type": "function",
                "function": {"name": "list_available_tools", "arguments": "{}"}}]}, "tool_calls"
        elif main and marker == "BRAVO" and self.returned_work and ordinal == 2:
            message, finish = {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_returned_inventory", "type": "function",
                "function": {"name": "list_available_tools", "arguments": "{}"}}]}, "tool_calls"
        elif main and (marker == "DELTA" or marker == "BRAVO" and ordinal == 1):
            (self.bravo_sent if marker == "BRAVO" else self.delta_sent).set()
            self.teardown.wait(600)
        written = _reply(handler, payload, message, finish)
        if held:
            kind = "SSE" if payload.get("stream") is True else "JSON"
            with self.lock:
                self.alpha_reply = f"{kind} written" if written else "connection closed"
            self.alpha_answered.set()


def _carried_calls(payload):
    """The tool-call ids a call's own messages carry: an assistant turn's calls and the tool results answering them.
    The tools a call offers are its catalogue, not its messages, and are not read."""
    messages = [message for message in payload.get("messages") or [] if isinstance(message, dict)]
    return tuple(sorted({str(call["id"]) for message in messages for call in message.get("tool_calls") or []
                         if isinstance(call, dict) and call.get("id")}
                        | {str(message["tool_call_id"]) for message in messages if message.get("tool_call_id")}))


def _reply(handler, payload, message, finish):
    """Send ``message`` as the provider's answer to this call; ``False`` when its connection was already gone."""
    streaming = payload.get("stream") is True
    if streaming and message.get("tool_calls"):
        message = {**message, "tool_calls": [{**call, "index": index}
                                             for index, call in enumerate(message["tool_calls"])]}
    choice = {"index": 0, "finish_reason": finish, ("delta" if streaming else "message"): message}
    answer = {"id": "b4-completion", "object": "chat.completion", "choices": [choice],
              "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    body = (f"data: {json.dumps(answer)}\n\ndata: [DONE]\n\n" if streaming else json.dumps(answer)).encode()
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
    except OSError:
        return False  # the calling worker was stopped while this call was held
    return True
