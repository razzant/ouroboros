"""A forced reply that gives the answer has read the words its own call carried.

The rail freezes the version of my human's words after its last drain and before
each send (``_forced_final_answer``). The reply it adopts has read exactly that
version: words that arrive while the model answers stay unread, and a second send
is frozen anew. The model is shown no code and names none. The forced rail buys
no review.
"""
from __future__ import annotations

import copy
import json
import queue
import time

import pytest

from ouroboros import loop_forced_finalization as forced
from ouroboros.loop_delivery import completion_observation, delivery_subject_hash
from ouroboros.loop_messages import _record_owner_directive, owner_source_sha256
from tests.test_delivery_forced_finalization import _forced_test_context


def _bound(tmp_path):
    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    _record_owner_directive(registry._ctx, source="initial_user", content="Prepare the full answer.", msg_id="initial")
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    candidate = loop._replace_delivery_candidate(
        registry, ctx, trace, "The complete verified answer.", control="candidate",
    )
    registry._ctx._delivery_control_required = True
    return loop, registry, ctx, trace, candidate


def _keep(candidate):
    return json.dumps({"action": "finish", "answer_sha256": candidate.content_sha256})


@pytest.mark.parametrize("followup", ["Как дела?", "Нужен тот же полный ответ, как договаривались."])
def test_the_kept_answer_chosen_after_new_words_is_the_current_answer(tmp_path, monkeypatch, followup):
    """The one forced request carried the words and the model kept its answer by its hash: it is delivered as the
    current answer, not preserved as a stale one that asks my human to resume. No review is bought."""
    loop, registry, ctx, trace, candidate = _bound(tmp_path)
    subject = delivery_subject_hash(registry._ctx, trace)
    ctx.incoming_messages.put(followup)
    calls = []

    def answer(_ctx, **_kwargs):
        calls.append(dict(registry._ctx._completion_observation))
        sent = json.dumps(ctx.messages, ensure_ascii=False)
        assert followup in sent and calls[-1]["owner_source_sha256"] not in sent, "the host keeps its code to itself"
        return _keep(candidate)

    monkeypatch.setattr(loop, "_call_forced_model_once", answer)
    monkeypatch.setattr("ouroboros.tools.review_change.run_review_change",
                        lambda *_a, **_kwargs: pytest.fail("no forced paid review"))
    text, usage, result = forced._forced_final_answer(
        ctx, prompt="Finish now", fallback_text=candidate.full_text, reason_code="round_limit",
    )
    assert len(calls) == 1 and text == candidate.full_text
    assert registry._ctx._delivery_candidate is candidate and delivery_subject_hash(registry._ctx, trace) == subject
    assert result["forced_completion_request"]["status"] == "selected"
    assert registry._ctx._acceptance_ack_source_sha256 == owner_source_sha256(registry._ctx)
    assert "STALE-EVIDENCE" not in str(usage.get("terminal_host_notice") or "")
    assert registry._ctx._owner_directives[-1]["content"] == followup


def test_arrival_during_single_forced_send_does_not_ack_unseen_source_or_resend(tmp_path, monkeypatch):
    loop, registry, ctx, trace, candidate = _bound(tmp_path)
    observed = []

    def answer(_ctx, **_kwargs):
        observed.append(dict(registry._ctx._completion_observation))
        ctx.incoming_messages.put("Late new requirement.")
        return _keep(candidate)

    monkeypatch.setattr(loop, "_call_forced_model_once", answer)
    forced._forced_final_answer(
        ctx, prompt="Finish now", fallback_text=candidate.full_text,
        reason_code="owner_requested_finalization", single_semantic_turn=True,
    )
    assert len(observed) == 1
    assert registry._ctx._acceptance_ack_source_sha256 == observed[0]["owner_source_sha256"]
    assert registry._ctx._acceptance_ack_source_sha256 != owner_source_sha256(registry._ctx)
    assert registry._ctx._owner_directives[-1]["content"] == "Late new requirement."


def test_existing_refresh_reobserves_before_second_send_not_after_first_reply(tmp_path, monkeypatch):
    loop, registry, ctx, trace, candidate = _bound(tmp_path)
    snapshots = []

    def answer(_ctx, **_kwargs):
        snapshots.append(dict(registry._ctx._completion_observation))
        if len(snapshots) == 1:
            ctx.incoming_messages.put("Как дела?")
        return _keep(candidate)

    monkeypatch.setattr(loop, "_call_forced_model_once", answer)
    text, _usage, result = forced._forced_final_answer(
        ctx, prompt="Finish now", fallback_text=candidate.full_text, reason_code="round_limit",
    )
    assert len(snapshots) == 2
    assert snapshots[0]["owner_source_sha256"] != snapshots[1]["owner_source_sha256"]
    assert registry._ctx._acceptance_ack_source_sha256 == snapshots[1]["owner_source_sha256"]
    assert text == candidate.full_text and result["forced_completion_request"]["status"] == "selected"


def test_prepared_budget_request_keeps_its_exact_messages(tmp_path, monkeypatch):
    loop, registry, ctx, trace, candidate = _bound(tmp_path)
    ctx.incoming_messages.put("Status?")
    prompt = forced._prepare_forced_prompt(ctx, "Budget final", trace)
    send_messages = copy.deepcopy(ctx.messages)
    loop._append_or_merge_user_message(send_messages, prompt)
    prepared = object()
    calls = []

    def answer(_ctx, **kwargs):
        calls.append(kwargs)
        assert ctx.messages == send_messages
        return _keep(candidate)

    monkeypatch.setattr(loop, "_call_forced_model_once", answer)
    text, _usage, _result = forced._forced_final_answer(
        ctx, prompt=prompt, fallback_text=candidate.full_text, reason_code="budget_exhausted",
        _prompt_prepared=True, _initial_messages=send_messages, _admitted_request=prepared,
    )
    assert len(calls) == 1
    assert calls[0]["admitted_request"] is prepared
    assert calls[0]["initial_messages"] is send_messages
    assert text == candidate.full_text
    assert registry._ctx._acceptance_ack_source_sha256 == owner_source_sha256(registry._ctx)


def test_elapsed_deadline_preserves_input_without_claiming_it_was_processed(tmp_path, monkeypatch):
    loop, registry, ctx, _trace, candidate = _bound(tmp_path)
    old_ack = registry._ctx._acceptance_ack_source_sha256
    ctx.incoming_messages.put("New budget criterion.")
    ctx.deadline_ts = time.time() - 1
    monkeypatch.setattr(loop, "_call_forced_model_once", lambda *_a, **_k: pytest.fail("deadline already elapsed"))
    text, _usage, _result = forced._forced_final_answer(
        ctx, prompt="Finish now", fallback_text=candidate.full_text, reason_code="deadline",
    )
    assert candidate.full_text in text
    assert registry._ctx._acceptance_ack_source_sha256 == old_ack
    assert old_ack != owner_source_sha256(registry._ctx)


@pytest.mark.parametrize("late", [False, True])
def test_prepared_wrapup_refreshes_the_owner_observation_before_repricing(tmp_path, monkeypatch, late):
    from ouroboros import task_pacing

    loop, registry, ctx, trace, candidate = _bound(tmp_path)
    ctx.incoming_messages.put("Initial owner status followup.")
    prompt = forced._prepare_forced_prompt(ctx, "Budget final", trace)
    initial_messages = copy.deepcopy(ctx.messages)
    loop._append_or_merge_user_message(initial_messages, prompt)
    prepared, priced, sent, marks = object(), [], [], []

    def price(_ctx, messages, **kwargs):
        priced.append(copy.deepcopy(messages))
        marks.append((registry._ctx._completion_observation["owner_source_sha256"], owner_source_sha256(registry._ctx)))
        return prepared, messages

    def answer(_ctx, **kwargs):
        sent.append(kwargs["initial_messages"])
        assert registry._ctx._completion_observation["owner_source_sha256"] == owner_source_sha256(registry._ctx)
        if late:
            assert "Also check the live backup." in json.dumps(sent[-1])
        return _keep(candidate)

    monkeypatch.setattr(task_pacing, "prepared_wrapup_candidate", price)
    monkeypatch.setattr(loop, "_call_forced_model_once", answer)
    if late:
        ctx.incoming_messages.put("Also check the live backup.")
    text, _usage, _result = forced._forced_final_answer(
        ctx, prompt=prompt, fallback_text=candidate.full_text, reason_code="budget_exhausted",
        _prompt_prepared=True, _initial_messages=initial_messages, _admitted_request=prepared)
    assert len(priced) == int(late) and len(sent) == 1 and all(frozen == now for frozen, now in marks), marks
    assert text == candidate.full_text
    assert registry._ctx._acceptance_ack_source_sha256 == owner_source_sha256(registry._ctx)
