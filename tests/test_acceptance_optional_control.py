"""Explicit answer selection under armed delivery control, and the pending-review choice.

While a retained answer waits for Main's explicit completion (delivery control
armed), prose and historical control objects never select bytes; ``finish_task``
selects them, records the ``pending_review`` choice and acknowledges the owner
source. The choice is offered while a result review of the answer is still running
(``review_result.pending_review_choice_offered``), whatever the retired enforcement key says.
The task-acceptance wait these tests once entered through is gone; a result
review still running is the state that now offers the choice.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from ouroboros import loop
from ouroboros.loop_delivery import completion_observation, consume_completion_request
from ouroboros.tools.control_runtime import _finish_task
from tests.test_acceptance_async_loop import ANSWER
from tests.test_delivery_forced_finalization import _forced_test_context

RUNNING_REVIEW = "rl-running"


def _select(registry, ctx, trace, **arguments):
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    result = _finish_task(registry._ctx, "finish", **arguments)
    assert json.loads(result)["status"] == "completion_requested"
    return consume_completion_request(registry, ctx, trace)


def _held(tmp_path):
    """A retained answer under armed delivery control while its result review still runs."""
    _loop, registry, ctx, trace = _forced_test_context(tmp_path)
    candidate = loop._replace_delivery_candidate(registry, ctx, trace, ANSWER, control="candidate")
    registry._ctx._result_review_pending = RUNNING_REVIEW
    loop._arm_delivery_control(registry, ctx, trace)
    assert candidate.finalization_control == "awaiting_control"
    return registry, ctx, trace, candidate


@pytest.mark.parametrize("enforcement,mode", [
    ("advisory", "advanced"), ("blocking", "advanced"), ("blocking", "cyber_pro"),
])
@pytest.mark.parametrize("answer", ["prose", "retained", "replace", "finish"])
def test_answer_choice_preserves_the_pending_review_wait_policy(tmp_path, monkeypatch, enforcement, mode, answer):
    from ouroboros.tools.review_result import pending_review_choice_offered

    monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", enforcement)  # retired: read by nothing
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    registry, ctx, trace, candidate = _held(tmp_path)
    revised = ANSWER + " Budget: $12.\nThe complete timeline is two weeks."
    if answer == "prose":
        assert loop._resolve_delivery_control(revised, registry, ctx, trace) == ("retry", ANSWER)
        assert candidate.full_text == ANSWER
        assert getattr(registry._ctx, "_completion_selected", None) is None
    else:
        selected = ({"answer": revised} if answer == "replace"
                    else {"answer_sha256": candidate.content_sha256})
        if answer == "finish":  # a reasoned exception: finish_task refuses it without a rationale
            selected.update(pending_review="finish", rationale="The owner needs this answer before the reviewers end.")
        assert _select(registry, ctx, trace, **selected)
        assert registry._ctx._delivery_candidate.full_text == (revised if answer == "replace" else ANSWER)
    choice = getattr(registry._ctx, "_acceptance_pending_review_choice", "") or "wait"
    assert choice == ("finish" if answer == "finish" else "wait")
    # The host waits for the running review unless the choice is offered AND Main chose finish.
    waits = not (pending_review_choice_offered(registry._ctx) and choice == "finish")
    assert waits is (answer != "finish")
    assert registry._ctx._result_review_pending == RUNNING_REVIEW
    assert candidate.control_episode_seen is True
    assert "Interim prose is activity, not a new completion selection" in str(ctx.messages)
    assert "Pending critics: choose pending_review=wait" in str(ctx.messages)


@pytest.mark.parametrize("raw", [
    "", [{"type": "thinking", "thinking": "reasoning only"}],
    '```json\n{"delivery_control":\n```',
])
def test_unselected_or_historical_control_never_forces_completion(tmp_path, monkeypatch, raw):
    registry, ctx, trace, candidate = _held(tmp_path)
    for _ in range(3):
        assert loop._resolve_delivery_control(raw, registry, ctx, trace) == ("retry", ANSWER)
        assert candidate.full_text == ANSWER and not candidate.degraded
        assert ctx.messages[-1]["role"] == "user"
        loop._arm_delivery_control(registry, ctx, trace)
    assert registry._ctx._result_review_pending == RUNNING_REVIEW


def test_explicit_selection_after_a_malformed_old_control(tmp_path, monkeypatch):
    registry, ctx, trace, candidate = _held(tmp_path)
    assert loop._resolve_delivery_control("", registry, ctx, trace) == ("retry", ANSWER)
    revised = ANSWER + " Budget: $12."
    assert _select(registry, ctx, trace, answer=revised)
    assert registry._ctx._delivery_candidate.full_text == revised
    assert not candidate.degraded
    assert registry._ctx._acceptance_pending_review_choice == "wait"


def test_the_wait_default_lives_in_finish_delivery_not_in_the_schema(tmp_path):
    """The schema names no JSON default, so a stop reads no wait into it; a finish that omits the choice still
    waits for its running result review (``consume_completion_request``)."""
    registry, ctx, trace, candidate = _held(tmp_path)
    choice = registry.get_schema_by_name("finish_task")["function"]["parameters"]["properties"]["pending_review"]
    assert "default" not in choice and "wait (the default)" in choice["description"]
    assert _select(registry, ctx, trace, answer_sha256=candidate.content_sha256)
    assert registry._ctx._acceptance_pending_review_choice == "wait"


@pytest.mark.parametrize("arguments", [
    {"action": "unknown", "answer": ANSWER},
    {"action": "finish", "answer_sha256": ""},
    {"action": "finish", "answer": ANSWER, "pending_review": "unknown"},
])
def test_invalid_completion_retains_answer_then_allows_explicit_reselection(tmp_path, monkeypatch, arguments):
    registry, ctx, trace, candidate = _held(tmp_path)
    result = _finish_task(registry._ctx, **arguments)
    assert "ERROR: COMPLETION_ARGUMENT:" in result
    assert getattr(registry._ctx, "_completion_request", None) is None
    assert candidate.full_text == ANSWER
    assert registry._ctx._result_review_pending == RUNNING_REVIEW
    assert _select(registry, ctx, trace, answer_sha256=candidate.content_sha256)
    assert registry._ctx._delivery_candidate.full_text == ANSWER


def test_a_strict_schema_empty_twin_field_names_nothing(tmp_path, monkeypatch):
    """Strict tool schemas make a model fill the field it did not choose with "": an answer
    beside an empty selector is that answer, and an empty answer beside a real selector is that
    selection. Both empty, or an empty selector alone, still name nothing."""
    registry, ctx, trace, candidate = _held(tmp_path)
    assert _select(registry, ctx, trace, answer=ANSWER, answer_sha256="")
    assert registry._ctx._delivery_candidate.full_text == ANSWER
    registry, ctx, trace, candidate = _held(tmp_path)
    assert _select(registry, ctx, trace, answer="", answer_sha256=candidate.content_sha256)
    assert registry._ctx._delivery_candidate.full_text == ANSWER
    for arguments in ({"action": "finish", "answer": "", "answer_sha256": ""},
                      {"action": "finish", "answer_sha256": "  "}):
        registry, ctx, trace, candidate = _held(tmp_path)
        assert "ERROR: COMPLETION_ARGUMENT:" in _finish_task(registry._ctx, **arguments)
        assert getattr(registry._ctx, "_completion_request", None) is None


def test_only_a_selection_whose_request_carried_the_new_words_acknowledges_them(tmp_path, monkeypatch):
    """Arming the control after a reply never reads a new source: until a request carries the words they count as
    unread, prose stays unselected, and the selection from that request has read them without naming anything."""
    from ouroboros.loop_messages import owner_source_sha256

    registry, ctx, trace, old = _held(tmp_path)
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)  # the request that is out
    registry._ctx._owner_directives = [{"content": "Also give the delivery date."}]
    loop._arm_delivery_control(registry, ctx, trace)
    revised = ANSWER + " Delivery date: Friday."
    assert loop._resolve_delivery_control(revised, registry, ctx, trace) == ("retry", ANSWER)
    assert old.full_text == ANSWER and loop._owner_generation_changed(registry._ctx)
    assert _select(registry, ctx, trace, answer=revised)  # the next request, after its drain
    assert registry._ctx._delivery_candidate.owner_source_sha256 == owner_source_sha256(registry._ctx)
    assert not loop._owner_generation_changed(registry._ctx)


def test_explicit_replacement_after_material_change_binds_the_new_evidence(tmp_path, monkeypatch):
    registry, ctx, trace, old = _held(tmp_path)
    trace["tool_calls"].append({"tool": "write_file", "status": "ok", "is_error": False,
                                "result": "new material evidence"})
    revised = ANSWER + " Budget: $12."
    assert _select(registry, ctx, trace, answer=revised)
    fresh = registry._ctx._delivery_candidate
    assert fresh.evidence_revision > old.evidence_revision
    assert fresh.evidence_fingerprint != old.evidence_fingerprint
    assert fresh.acceptance_binding["authoritative"] is False
    assert fresh.control_episode_seen is True


@pytest.mark.parametrize("raw,expected", [
    ('{"action":"finish","answer":', (ANSWER, True, True, True, False)),
    (json.dumps({"action": "finish", "answer_sha256": hashlib.sha256(ANSWER.encode()).hexdigest()}),
     (ANSWER, True, False, True, False)),
    ('{"action":"finish","answer":"Complete replacement."}',
     ("Complete replacement.", False, False, True, True)),
])
def test_forced_transport_uses_explicit_completion_or_plain_final_prose(tmp_path, monkeypatch, raw, expected):
    from ouroboros.loop_delivery import _resolve_forced_delivery_control_body

    registry, _ctx, _trace, candidate = _held(tmp_path)
    assert _resolve_forced_delivery_control_body(
        raw, candidate, armed=registry._ctx._delivery_control_required,
    ) == expected
