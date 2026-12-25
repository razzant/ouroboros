"""An accepted answer has read exactly the words its own request carried, and the host alone keeps that fact.

Before each send the host freezes the version of my human's words the request
carries (``loop_delivery.completion_observation``). The answer accepted from that
request has read up to it (``delivery_seal.acknowledge_shown_words``): the model is
shown no code and asked for no copy of one. Words that came later stay unread:
the next drain shows them and holds the answer, and the root's seal refuses.
"""
from __future__ import annotations

import json
import queue
import threading
from types import SimpleNamespace

import pytest

from ouroboros.loop_delivery import _replace_delivery_candidate, completion_observation, consume_completion_request
from ouroboros.loop_messages import _record_owner_directive, owner_source_sha256
from ouroboros.owner_mailbox import write_owner_message, write_task_message
from tests.test_delivery_control_lineage import _start_control_episode
from tests.test_delivery_forced_finalization import _forced_test_context


@pytest.fixture
def case(tmp_path):
    """A root whose one retained answer has read the current owner source."""
    agent = SimpleNamespace(_owner_message_generation=0, _accepting_owner_messages=True)
    incoming = queue.Queue()
    tool_ctx = SimpleNamespace(
        task_id="root", task_attempt=1, drive_root=tmp_path, budget_drive_root=tmp_path,
        task_metadata={"root_task_id": "root"}, task_contract={"expected_output": "Complete report"},
        _owner_directives=[], _loop_mailbox_seen_ids=set(), _loop_incoming_messages=incoming,
        owner_message_admission_agent=agent, owner_message_admission_lock=threading.RLock(),
    )
    _record_owner_directive(tool_ctx, source="initial_user", content="Prepare the full report.", msg_id="first")
    tools = SimpleNamespace(_ctx=tool_ctx)
    trace = {"tool_calls": [], "reasoning_notes": []}
    ctx = SimpleNamespace(
        tools=tools, task_id="root", root_task_id="root", drive_root=tmp_path, status_drive_root=tmp_path,
        drive_logs=tmp_path / "logs", messages=[], incoming_messages=incoming,
        accumulated_usage={}, event_queue=None, round_idx=2, max_rounds=20, task_type="task",
        llm_trace=trace, owner_msg_seen=set(),
    )
    tool_ctx._completion_observation = completion_observation(tool_ctx, trace)
    candidate = _replace_delivery_candidate(tools, ctx, trace, "The complete report.", control="candidate")
    return tool_ctx, tools, ctx, trace, candidate


def _select(tools, ctx, trace, **request):
    """The next request, with everything read so far, and the completion its reply selects."""
    from ouroboros.tools.control_runtime import stage_completion_request

    tools._ctx._completion_observation = completion_observation(tools._ctx, trace)
    staged = stage_completion_request(tools._ctx, {"action": "finish", **request})
    assert json.loads(staged)["status"] == "completion_requested"
    return consume_completion_request(tools, ctx, trace)


def test_words_that_overtook_an_answer_are_not_counted_as_read_and_hold_it(case):
    """My human wrote while the model was answering: the answer is kept, nothing blames the model or names a code, and
    the drain that shows the words moves the source the final compares. The next selection has read them."""
    from ouroboros.loop_completion_schema import drain_before_completion

    tool_ctx, tools, ctx, trace, candidate = case
    read = tool_ctx._acceptance_ack_source_sha256
    assert write_owner_message(tool_ctx.drive_root, "Actually add X.", "root", msg_id="owner-1")

    assert _select(tools, ctx, trace, answer_sha256=candidate.content_sha256)
    assert tool_ctx._acceptance_ack_source_sha256 == read and "completion_refusals" not in trace

    tool_ctx._execution_trace = trace
    drain_before_completion(tools, ctx, pending_candidate=False)
    assert "Actually add X." in str(ctx.messages) and read not in str(ctx.messages)
    assert owner_source_sha256(tool_ctx) != read and tool_ctx._completion_selected is None, "nothing chosen before stands"
    assert _select(tools, ctx, trace, answer="The complete report with X.")
    assert tool_ctx._acceptance_ack_source_sha256 == owner_source_sha256(tool_ctx) != read


@pytest.mark.parametrize("copy", ["matching", "another", "whole", "garbage"])
def test_an_older_transcripts_copy_of_the_code_changes_nothing(tmp_path, copy):
    """A transcript an older version wrote still asks for ``acceptance_subject``. The call is accepted through the
    registry and staged as the same request without it, whatever the copy says; the host's own fact decides."""
    loop_mod, registry, ctx, trace, candidate = _start_control_episode(tmp_path)
    ctx.messages.append({"role": "user", "content": "[ACCEPTANCE_SUBJECT_OBSERVATION]\n{\"owner_source_sha256\": \"" + "0" * 64
                         + "\"}\nuse acceptance_subject.owner_source_sha256 above", "acceptance_observation": True})
    _record_owner_directive(registry._ctx, source="direct_incoming", content="Is it ready?", msg_id="followup")
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    source = registry._ctx._completion_observation["owner_source_sha256"]
    subject = {"matching": {"owner_source_sha256": source}, "another": {"owner_source_sha256": "0" * 64},
               "whole": {"owner_source_sha256": source, "effective_criteria": "Everything asked.", "material_tool_indices": [99]},
               "garbage": "the code above"}[copy]
    result = registry.execute_result("finish_task", {
        "action": "finish", "answer_sha256": candidate.content_sha256, "acceptance_subject": subject})
    assert result.status == "ok", result.text
    assert "acceptance_subject" not in registry._ctx._completion_request
    assert consume_completion_request(registry, ctx, trace)
    assert registry._ctx._delivery_candidate is candidate
    assert registry._ctx._acceptance_ack_source_sha256 == source == owner_source_sha256(registry._ctx)


def test_an_envelope_error_is_not_masked_by_the_owner_generation_notice(tmp_path):
    loop_mod, registry, ctx, trace, candidate = _start_control_episode(tmp_path)
    loop_mod._arm_delivery_control(registry, ctx, trace)
    _record_owner_directive(registry._ctx, source="direct_incoming", content="Also cover Q3.", msg_id="followup")
    assert loop_mod._owner_generation_changed(registry._ctx)
    result = registry.execute_result("finish_task", {
        "action": "finish", "answer_sha256": candidate.content_sha256,
        "effective_criteria": "misplaced at the top level",
    })
    assert result.status == "error" and "effective_criteria" in result.text
    assert "owner input has not been acknowledged" not in result.text
    assert not getattr(registry._ctx, "_completion_request", None)


@pytest.mark.parametrize("shape", ["subagent", "review_off"])
def test_a_letter_read_after_the_answer_is_read_by_the_next_selection(tmp_path, monkeypatch, shape):
    """Finding A: a subagent and a root under review mode ``off`` are both armed with the control after a principal
    letter changes the owner source. Choosing the kept answer again, with the letter in the request, is enough."""
    loop_mod, registry, ctx, trace = _forced_test_context(tmp_path)
    tool_ctx = registry._ctx
    if shape == "subagent":
        tool_ctx.task_metadata.update({"root_task_id": "root0", "delegation_role": "subagent", "parent_task_id": "root0"})
        tool_ctx.parent_task_id, tool_ctx.root_task_id, tool_ctx.delegation_role = "root0", "root0", "subagent"
    else:
        monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    _record_owner_directive(tool_ctx, source="initial_user", content="Do the child work.", msg_id="first")
    ctx.messages[:] = [{"role": "user", "content": "Do the child work."}]
    assert write_task_message(tmp_path, "Wrap up now.", "parent1", source_task_id="root0",
                              provenance="ancestor_task", msg_id="parent-1")
    candidate = loop_mod._replace_delivery_candidate(registry, ctx, trace, "Child answer.", control="candidate")
    loop_mod._arm_delivery_control(registry, ctx, trace)
    before = owner_source_sha256(tool_ctx)
    loop_mod._drain_incoming_messages(ctx.messages, queue.Queue(), tmp_path, "parent1", None, set(), owner_ctx=tool_ctx)
    assert owner_source_sha256(tool_ctx) != before, "the principal letter entered the owner corpus"
    assert loop_mod._owner_generation_changed(tool_ctx)

    assert _select(registry, ctx, trace, answer_sha256=candidate.content_sha256)
    assert registry._ctx._delivery_candidate is candidate and not candidate.degraded
    assert not loop_mod._owner_generation_changed(tool_ctx)


def test_freezing_a_request_writes_nothing_into_the_transcript(tmp_path):
    """The fact stays the host's: every request extends the previous one as a byte-prefix (#906), and no row asks the
    model to repeat it, with or without an armed control."""
    import copy

    loop_mod, registry, ctx, trace, _candidate = _start_control_episode(tmp_path)
    loop_mod._arm_delivery_control(registry, ctx, trace)
    before = copy.deepcopy(ctx.messages)
    for text in ("Status?", "And now?"):
        _record_owner_directive(registry._ctx, source="direct_incoming", content=text)
        observed = completion_observation(registry._ctx, trace)
        assert ctx.messages == before and observed["owner_source_sha256"] not in str(before)


@pytest.mark.parametrize("overtaken", [False, True])
def test_a_stop_hands_over_the_answer_that_has_read_my_humans_words_and_no_other(tmp_path, monkeypatch, overtaken):
    """They corrected the work, the model answered again, and they pressed Stop now or Wrap up: that answer is current
    and goes to them without another model call. An answer their words overtook is not passed off as one to them."""
    loop_mod, registry, ctx, trace = _forced_test_context(tmp_path)
    tool_ctx = registry._ctx
    _record_owner_directive(tool_ctx, source="initial_user", content="Prepare the report.", msg_id="first")
    tool_ctx._completion_observation = completion_observation(tool_ctx, trace)
    loop_mod._replace_delivery_candidate(registry, ctx, trace, "The report.", control="candidate")
    _record_owner_directive(tool_ctx, source="direct_incoming", content="Add the totals.", msg_id="second")
    assert _select(registry, ctx, trace, answer="The report with the totals.")
    if overtaken:
        _record_owner_directive(tool_ctx, source="direct_incoming", content="In euros, please.", msg_id="third")
    asked = []
    monkeypatch.setattr(loop_mod, "call_llm_with_retry",
                        lambda *_a, **_k: asked.append(1) or ({"role": "assistant", "content": "The report in euros."}, 0.0))
    from ouroboros.loop_round_limits import _handle_direct_turn_hard_stop

    stopped = _handle_direct_turn_hard_stop(ctx)[0]
    assert stopped == ("⏹ The owner stopped this chat turn; no further work was done.\n\nThe last complete answer, written "
                       "before the newest words arrived:\n\n> The report with the totals." if overtaken else
                       "The report with the totals.")
    assert not asked, "Stop now buys no model call"
    text = loop_mod._handle_owner_stop_finalization(ctx, "")[0]
    assert text.startswith("The report in euros." if overtaken else "The report with the totals.")
    assert len(asked) == overtaken
