"""#7106 synthetic regression: a native plan participant's first inline portion can exceed the provider's
ACTUAL input window even though the character estimate (``review_native_transcript_bound`` through
``dialogue_slot_inputs``) fitted it. A definite token-limit refusal of that first send falls back to reading
the room by address — the reviewer still gets the question and a usable source for the omitted rows, and
the record shows what was actually delivered — instead of propagating the exception and losing the
participant. Contrasts, per the issue: an irreducible question that does not fit even without the room, an
unrelated HTTP 400, and an uncertain send."""
from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_plan_task_tool import CLEAN, _write, harness  # noqa: F401 — `harness` is the fixture

_GARDEN_QUESTION = ("The fictional garden's east bed drains fast and sits in full sun — should the deck plan "
                    "keep the marigold border there, or move it to the shaded north bed?")
_QUESTION_MARKER = "keep the marigold border there"  # the question's own words, in no room row
_ROW_MARKER = '{"followup":"note both beds'  # a room row's compact JSON, inline only while a row rides inline


def _long_room(drive, ctx):
    """The issue's synthetic room: a long conversation of mixed-language text and compact JSON."""
    from ouroboros import dialogue_store

    ctx.current_chat_id = 1
    rows = [
        ("in", "The east bed should keep the marigolds — 万寿菊 in full sun is fine, but the soil drains fast."),
        ("out", '{"beds":[{"id":"east","crop":"marigold","sun":"full"},{"id":"north","crop":"hosta"}],"notes":"plan"}'),
        ("in", "North bed is shaded by the greenhouse wall — hosta and ferns thrive there. 北床适合玉簪和蕨类。"),
        ("out", '{"decision":"split_beds","watering":"daily","mulch":"heavy","备注":"覆盖物保墒"}'),
        ("in", "Agree: marigolds east, hosta north. 同意这个分工。The deck plan should note both beds."),
        ("out", '{"followup":"note both beds in the deck plan","owner":"deck","status":"open"}'),
    ]
    # Every row's text is unique (the store keeps one row per identical text), so the room is genuinely long.
    for index, (direction, text) in enumerate(rows * 12):
        dialogue_store.append(drive, 'chat', {'chat_id': 1, 'direction': direction, 'text': f"{text} {index}"})


def _prepared(harness, monkeypatch):
    """A real plan ask to one native participant over the long room, with the provider double's price: the
    fitted first send and the room-by-address reduction are both measured the way the fit measures them, and
    the double's window sits between the two — the estimate kept the rows inline, the real window does not."""
    from ouroboros import reviewer_window
    from ouroboros.review_native_episode import native_first_send_chars
    from ouroboros.plan_window_fallback import omit_inline_room_rows

    ctx = harness.make_ctx()
    _long_room(harness.drive, ctx)
    slot = replace(harness.state['slots'][0], subagent_id='native-reader', native_retrieval_override=True)
    harness.state['slots'] = [slot]
    # The character estimate stays generous: a mixed-language room is denser in tokens than its chars-per-
    # token estimate, so every row fits inline although the provider's real window is smaller.
    monkeypatch.setattr(reviewer_window, 'reviewer_context_window', lambda *a, **kw: 200_000)
    substrate = harness.install({'s1': CLEAN})
    _write(ctx, ask='council', message=_GARDEN_QUESTION)
    request, seat = substrate.calls[0]['request'], substrate.calls[0]['slots'][0]
    task = request.slot_session_tasks[seat.slot_id]
    assert _QUESTION_MARKER in task and _ROW_MARKER in task  # the question and the room's rows ride the send
    reduced, omitted = omit_inline_room_rows(task)
    assert omitted
    assert _ROW_MARKER not in reduced and _QUESTION_MARKER in reduced  # only the room's rows come out

    def measure(text):
        return native_first_send_chars(request.session_root, surface=request.surface, role_hint=seat.role_hint,
                                       slot_id=seat.slot_id, session_task=text,
                                       output_contract=request.policy['output_contract'], task_id=request.task_id)

    full, cut = measure(task), measure(reduced)
    assert full > cut
    room_path = request.policy['observed_sources'][0]['path']
    return request, seat, (full + cut) // 2, room_path


class _WindowDouble:
    """The provider double of #7106: an oversized input is refused with a definite token-limit refusal (the
    shared recognition reads it, a settled 400); the same required material with fewer optional room rows is
    accepted. ``limit_chars`` prices every send by its canonical wire size."""

    def __init__(self, script, limit_chars):
        self.script = list(script)
        self.limit_chars = limit_chars
        self.calls = []

    def chat(self, **kwargs):
        from ouroboros.review_native_episode import _wire_size
        self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs.get("messages"))})
        if _wire_size(kwargs.get("messages") or [], kwargs.get("tools") or []) > self.limit_chars:
            error = RuntimeError("This model's maximum context length is 8000 tokens. "
                                 "However, your messages resulted in 12000 tokens.")
            error.code = "context_length_exceeded"
            error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="window-refusal",
                                                             provider_status_code=400)
            raise error
        entry = self.script.pop(0)
        return entry, {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0}


def _user_text(call):
    parts = []
    for message in call["messages"]:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return "\n".join(parts)


def test_a_text_window_refusal_of_the_first_inline_portion_falls_back_to_the_room_by_address(harness, monkeypatch):
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor, _wire_size
    from tests.test_native_tool_round_executor import _tool_call

    request, seat, limit, room_path = _prepared(harness, monkeypatch)
    llm = _WindowDouble([
        {'tool_calls': [_tool_call('read_file', {'root': 'artifact_store', 'path': room_path, 'max_lines': 1},
                                   'room')]},
        {'content': CLEAN},
    ], limit)
    executor = NativeToolRoundReviewExecutor(
        ReviewAssignment(request=request, slot=seat, call_id='native-window-7106'), llm=llm)
    result = executor.execute()
    # The participant is not lost: the reviewer got its turn and answered.
    assert result.raw_text == CLEAN
    assert len(llm.calls) == 3  # the refused first send, the reduced first send, the answer
    first, second = _user_text(llm.calls[0]), _user_text(llm.calls[1])
    # The reduced send keeps the question and a usable source for the omitted rows ...
    assert _QUESTION_MARKER in second
    assert _ROW_MARKER in first and _ROW_MARKER not in second  # ... and takes out only the room's rows
    assert room_path in second and "read_file(root='artifact_store'" in second
    assert 'locator::lines=A-B' in second  # the addresses every omitted row keeps
    # ... and the reviewer actually reads the room by address.
    assert result.usage['native_tool_receipts'][0]['path'] == room_path
    # The record shows what was actually delivered, and keeps the original refusal.
    fact = result.usage['native_first_send_window_fallback']
    assert 'maximum context length' in fact['original_refusal']
    assert fact['refused_serialized_chars'] == _wire_size(llm.calls[0]['messages'], llm.calls[0]['tools'])
    assert fact['resent_serialized_chars'] == _wire_size(llm.calls[1]['messages'], llm.calls[1]['tools'])
    assert fact['refused_serialized_chars'] > fact['resent_serialized_chars']
    assert result.usage['native_rounds'] == 3  # every actual send keeps its own accounting


def test_an_irreducible_question_is_still_a_refusal_after_the_room_leaves(harness, monkeypatch):
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor

    request, seat, _limit, _room = _prepared(harness, monkeypatch)
    llm = _WindowDouble([], limit_chars=1)  # refuses every send whatever its size: the question itself does not fit
    executor = NativeToolRoundReviewExecutor(
        ReviewAssignment(request=request, slot=seat, call_id='native-window-irreducible'), llm=llm)
    with pytest.raises(RuntimeError, match="maximum context length"):
        executor.execute()
    assert len(llm.calls) == 2  # the fallback got exactly one turn; the refusal then stands
    custody = executor.failure_custody()
    fact = custody['native_first_send_window_fallback']
    assert 'maximum context length' in fact['original_refusal']  # the original refusal is preserved
    assert fact['refused_serialized_chars'] > fact['resent_serialized_chars']
    assert custody['native_end_reason'] == 'transport_error'


def test_an_unrelated_http_400_is_not_a_window_refusal(harness, monkeypatch):
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor

    request, seat, _limit, _room = _prepared(harness, monkeypatch)

    class _Unrelated400:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs.get("messages"))})
            error = RuntimeError("Error code: 400 - Upstream request failed")
            error.status_code = 400
            raise error

    llm = _Unrelated400()
    executor = NativeToolRoundReviewExecutor(
        ReviewAssignment(request=request, slot=seat, call_id='native-window-400'), llm=llm)
    with pytest.raises(RuntimeError, match="Upstream request failed"):
        executor.execute()
    assert len(llm.calls) == 1  # no fallback send: this 400 is not the provider's window answer
    custody = executor.failure_custody()
    assert 'native_first_send_window_fallback' not in custody
    assert custody['native_end_reason'] == 'transport_error'


def test_an_uncertain_send_is_never_retried_as_a_window_refusal(harness, monkeypatch):
    from ouroboros.review_execution import ReviewAssignment
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor

    request, seat, _limit, _room = _prepared(harness, monkeypatch)

    class _UncertainSend:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append({**kwargs, "messages": copy.deepcopy(kwargs.get("messages"))})
            exc = RuntimeError("socket reset before the provider answered")
            exc.physical_attempt_capture = SimpleNamespace(state="unresolved", attempt_id="uncertain-1",
                                                           provider_status_code=None)
            raise exc

    llm = _UncertainSend()
    executor = NativeToolRoundReviewExecutor(
        ReviewAssignment(request=request, slot=seat, call_id='native-window-uncertain'), llm=llm)
    with pytest.raises(RuntimeError, match="socket reset"):
        executor.execute()
    assert len(llm.calls) == 1  # a send whose outcome is unknown is never resent on an estimate
    custody = executor.failure_custody()
    assert 'native_first_send_window_fallback' not in custody
    assert custody['native_end_reason'] == 'transport_error'