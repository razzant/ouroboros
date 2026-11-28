"""Synthetic witnesses of a Claudexor terminal's answer pair: its earlier assistant output (A) beside the final (B).

Shared by the tests of the pair's readers: ``delegate_output.resolve_terminal_primary``, ordinary collection, and the
live and cold review readers. Every text here is invented.
"""
from __future__ import annotations

import copy

from ouroboros.gateways.claudexor import ClaudexorUnavailable

RUN = "run-fake"
A_PATH = "final/earlier-assistant-output.md"
B_PATH = "final/answer.md"
A = "Initial report: latch can fail; label is wrong."
B = "The tests passed: 14."
LATCH = {"item": "latch", "verdict": "FAIL", "severity": "critical", "reason": "lock.py:2 lacks the latch"}
LABEL = {"item": "label", "verdict": "FAIL", "severity": "advisory", "reason": "screen.py:5 draws the wrong label"}
# The engine's run-detail operation as its catalog announces the opt-in (claudexor #756), and without it.
ANNOUNCED = [{"id": "get:runs.id", "method": "GET", "path": "/v2/runs/:id",
              "parameters": [{"name": "includeEarlierAssistantOutput", "location": "query"}]}]
SILENT = [{"id": "get:runs.id", "method": "GET", "path": "/v2/runs/:id", "parameters": []}]


def transient(what="the engine"):
    """A refusal a later read may heal (``delegate_capture_attempt.failure_retry``: ``transient``)."""
    return ClaudexorUnavailable("daemon_unreachable", f"{what} did not answer")


def permanent(what="the engine"):
    """A refusal no later read heals (``changed_input``)."""
    return ClaudexorUnavailable("http_404", f"{what} answered 404", status_code=404)


def meta(path, text, preview=None):
    """The engine's report of one file: its whole text, or ``preview`` beside the whole file's size."""
    return {"path": path, "text": text if preview is None else preview,
            "bytes": len(text.encode("utf-8")), "truncated": preview is not None}


def detail(text=B, *, run=RUN, seq=42):
    """A succeeded terminal's ordinary detail, stamped like a real one."""
    return {"summary": {"id": run, "state": "succeeded"}, "lastSeq": seq,
            "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": meta(B_PATH, text)}


def opted(observed, earlier=None, **primary):
    """The opt-in answer for ``observed``: the same terminal with A's report (or other ``primary`` fields) beside B."""
    answer = copy.deepcopy(observed)
    answer["primaryOutput"].update({"earlierAssistantOutput": earlier} if earlier is not None else {}, **primary)
    return answer


class Light:
    """The Light route as a fake: every send recorded, one fixed reply."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"content": self.reply}, {"prompt_tokens": 100}


class PairEngine:
    """An engine whose catalog announces the opt-in and answers it with ``answer``, recording each read."""

    def __init__(self, answer, calls=None, *, catalog=None, read_error=None):
        self.answer, self.calls = answer, calls if calls is not None else []
        self.catalog, self.read_error = ANNOUNCED if catalog is None else catalog, read_error

    def operations(self, *, timeout_sec=None):
        self.calls.append(("catalog", timeout_sec))
        if isinstance(self.catalog, Exception):
            raise self.catalog
        return copy.deepcopy(self.catalog)

    def get_run_with_earlier_output(self, run_id, *, timeout_sec=None):
        self.calls.append(("get_earlier", run_id, timeout_sec))
        if self.read_error is not None:
            raise self.read_error
        return copy.deepcopy(self.answer)
