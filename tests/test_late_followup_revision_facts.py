"""#6965: a late follow-up after a selected finish must say what a plain answer leaves behind.

A new message can arrive after the loop selects ``finish_task`` but before the final mailbox check. It
reaches the closing drain (``selection`` -> ``owner_followup``) with no seal, no prior control episode
and no wrap-up: ``owe_revision`` then says the answer was not sent, names its hash and offers plain
prose. Following that offer used to deliver the revised answer with neither the summary nor the
settled-requests list the selected request staged, and without a word saying so.

The real loop (scripted model responses) and the real terminal pipeline run here, as in
``tests/test_finish_silent_wake.py``. No test calls a model or the network.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

import ouroboros.loop as loop
from ouroboros.owner_mailbox import write_owner_message
from tests import test_finish_silent_wake as quiet

finish, emit = quiet.finish, quiet.emit
wake = quiet.wake
_no_post_task_model = quiet._no_post_task_model  # noqa: F811 -- the fixture keeps its autouse scope here
TASK_ID = quiet.TASK_ID
ADDRESS = "row:1@2026-11-17T10:0{}:00+00:00#" + "{}" * 12
FOLLOWUP = "And what time does it leave?"


def held(*digits):
    return {ADDRESS.format(n, *str(n) * 12): {"text": f"ask {n}"} for n in digits}


@pytest.fixture
def admission(wake):
    """Message admission open on the root, as the issue's ordinary root has it."""
    wake.ctx.owner_message_admission_lock = threading.Lock()
    wake.ctx.owner_message_admission_agent = SimpleNamespace(
        _accepting_owner_messages=True, _busy=True, _current_task_id=TASK_ID)
    wake.ctx._held_owner_messages = held(1)  # "Which platform?" stands held at its address
    return wake


def _followup_at_admission_close(wake, monkeypatch):
    """Queue the follow-up just before the closing drain reads the mailbox: after the selection was
    consumed, before admission closes (the real path's result-review step)."""
    original, written = loop._project_child_result_dispositions, []

    def owner_arrives(*args):
        if not written:
            written.append(write_owner_message(wake.root, FOLLOWUP, TASK_ID, msg_id="late-followup"))
        return original(*args)
    monkeypatch.setattr(loop, "_project_child_result_dispositions", owner_arrives)
    return written


def _first_finish():
    return finish("Platform four.", summary="Found the platform.", told=[ADDRESS.format(1, *"1" * 12)])


def test_without_a_followup_the_finish_keeps_its_summary_and_settled_name(admission):
    """The surviving positive path: no late message, the staged summary and the resolved code stand."""
    wake = admission
    text, usage, trace, bus = wake.run([_first_finish()])
    assert len(wake.calls) == 1 and text == "Platform four."
    selected = trace.get("delivery_candidate") is not None  # the answer was kept and published
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    assert selected and stored["status"] == "completed"
    assert stored["wake_summary"] == "Found the platform."
    assert stored["read_spans"]["told"] == ["#" + "1" * 12]


def test_a_late_followup_warns_that_plain_text_drops_the_staged_fields(admission, monkeypatch):
    """The notice a plain answer meets: it says which fields prose drops and how to supply updated
    values. Prose still goes: the revised answer arrives, without the staged fields (reusing them
    automatically could misrepresent a correction)."""
    wake = admission
    written = _followup_at_admission_close(wake, monkeypatch)

    def revised_in_prose():
        assert FOLLOWUP in str(wake.calls[-1]), "the follow-up reaches the next round"
        return {"content": "Platform four at 09:15."}

    text, usage, trace, bus = wake.run([_first_finish, revised_in_prose])
    assert written and len(wake.calls) == 2 and text == "Platform four at 09:15."
    notice = "\n".join(str(row.get("content")) for row in wake.calls[-1] if row.get("role") == "user")
    assert "new words for this work arrived" in notice and "The answer was not sent." in notice
    assert "answer_sha256=" in notice, "the kept answer is still named"
    assert "Plain text drops" in notice, "the notice names what a plain answer leaves behind"
    assert "summary" in notice and "told" in notice
    assert "finish_task" in notice and "update" in notice, "and how to supply updated values"
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    assert stored["status"] == "completed" and stored["result"] == "Platform four at 09:15."
    assert not stored.get("wake_summary") and "told" not in stored.get("read_spans", {})


def test_a_late_followup_revised_finish_keeps_the_revised_summary_and_both_names(admission, monkeypatch):
    """The revised answer that supplies updated values keeps them: a new ``finish_task`` with the
    revised summary and both addresses stores the new summary and both codes."""
    wake = admission
    written = _followup_at_admission_close(wake, monkeypatch)
    followup_address = ADDRESS.format(2, *"2" * 12)

    def revised_finish():
        assert FOLLOWUP in str(wake.calls[-1])
        # The host holds the follow-up row beside the question's, as any delivered owner row stands.
        wake.ctx._held_owner_messages[followup_address] = {"text": FOLLOWUP}
        addresses = sorted(wake.ctx._held_owner_messages)
        assert len(addresses) == 2, "both the question and the follow-up stand held"
        return finish("Platform four at 09:15.", summary="Found the platform and its departure.", told=addresses)

    text, usage, trace, bus = wake.run([_first_finish, revised_finish])
    assert written and len(wake.calls) == 2 and text == "Platform four at 09:15."
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    assert stored["status"] == "completed" and stored["result"] == "Platform four at 09:15."
    assert stored["wake_summary"] == "Found the platform and its departure."
    codes = stored["read_spans"]["told"]
    assert len(codes) == 2 and all(code.startswith("#") for code in codes)
