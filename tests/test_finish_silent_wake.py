"""The quiet door: finish_task(silent=true) on a wake or a schedule-born root.

The scenarios run the real loop (scripted model responses) and the real terminal
pipeline: a clean silent wake publishes no final row and owes no outbox delivery,
while its words, activity, sends and cost stay on the record. Owner words admitted after the last live reply, other turns, and any
outcome but a clean one keep the ordinary final.
"""

import json
import time
import queue
from types import SimpleNamespace

import pytest

import ouroboros.agent_task_pipeline as pipeline
import ouroboros.loop as loop
from ouroboros.consciousness_authority import CONSCIOUSNESS_CATEGORY, CONSCIOUSNESS_TASK_CATEGORY
from ouroboros.delivery_facts import FACTS_NOTED_LINE, FACTS_NOTED_QUIET
from ouroboros.owner_mailbox import write_owner_message
from ouroboros.task_results import load_task_result
from ouroboros.task_finalization import quiet_finish
from ouroboros.tools.registry import ToolRegistry
from tests._wake_summary_shared import seed_wake

TASK_ID = "wake-task"
WAKE = {"initiator": "consciousness", "usage_category": CONSCIOUSNESS_CATEGORY, "wake_reason": "heartbeat", "wake_cause": "own_clock"}
SCHEDULE = {"schedule_occurrence": {"schedule_id": "daily-check", "token": "occurrence-1"}}


def finish(answer=None, **kw):
    arguments = {"action": "finish", **kw}
    if answer is not None:
        arguments["answer"] = answer
    return call("finish_task", arguments)


def call(name, arguments, call_id=None):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": call_id or name, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}


@pytest.fixture
def wake(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.is_direct_chat = True
    registry._ctx.current_chat_id = 1
    registry._ctx.task_metadata = dict(WAKE)
    calls = []

    def run(responses, *, live=True, metadata=None, bus=None, messages=None):
        registry = state.registry  # a cold resume swaps in a fresh registry (a new process)
        if metadata is not None:
            registry._ctx.task_metadata = dict(metadata)
        iterator = iter(responses)

        def respond(_llm, messages, *_a, **_kw):
            calls.append(json.loads(json.dumps(messages)))
            response = next(iterator)
            return (response() if callable(response) else response), 0.0
        monkeypatch.setattr(loop, "call_llm_with_retry", respond)
        bus = bus if bus is not None else (queue.Queue() if live else None)
        messages = [{"role": "user", "content": "Wake: no one has asked for a task."}] if messages is None else messages
        text, usage, trace = loop.run_llm_loop(
            messages, registry,
            SimpleNamespace(default_model=lambda: "test-model"), tmp_path / "logs",
            lambda *_a, **_kw: None, queue.Queue(), task_id=TASK_ID, event_queue=bus, drive_root=tmp_path)
        return text, usage, trace, bus

    def owner_writes(text, then, msg_id):
        """A scripted response during whose generation the owner writes to the running wake."""
        def response():
            write_owner_message(tmp_path, text, TASK_ID, msg_id=msg_id)
            return then
        return response
    state = SimpleNamespace(registry=registry, ctx=registry._ctx, calls=calls, run=run, root=tmp_path,
                            owner_writes=owner_writes)
    return state


def _wake_task(metadata):
    return {"id": TASK_ID, "type": "task", "chat_id": 1, "text": "wake", "_is_direct_chat": True,
            "metadata": dict(metadata or WAKE)}


def emit(wake, text, usage, trace, *, bus=None, metadata=None, pending=None, task=None):
    """The production terminal pipeline after the agent's empty-final resolution."""
    from ouroboros.agent import _resolve_intentional_empty

    pending = [] if pending is None else pending
    replaced, _, text = _resolve_intentional_empty(wake.ctx, usage, text)
    if replaced:
        usage["terminal_origin"] = "host_notice"
    if task is None:
        task = _wake_task(metadata)
    pipeline.emit_task_results(SimpleNamespace(drive_root=wake.root, repo_dir=wake.root), None, None,
                               pending, task, text, usage, trace, 0.0, wake.root / "logs",
                               ctx=wake.ctx, event_queue=bus)
    return pending, load_task_result(wake.root, TASK_ID) or {}


def sends(events):
    return [e for e in events if isinstance(e, dict) and e.get("type") == "send_message"]


def drained(bus):
    rows = []
    while bus is not None and not bus.empty():
        rows.append(bus.get_nowait())
    return rows


def owed_rows(root):
    from supervisor.terminal_delivery import pending_deliveries

    return [row for row in pending_deliveries(root, strict=True) if row.get("task_id") == TASK_ID]


@pytest.fixture(autouse=True)
def _no_post_task_model(monkeypatch):
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **k: None)


# --- clean silence: nothing published, everything retained ----------------------------

def test_a_quiet_run_with_open_delegated_custody_is_never_silenced(wake):
    """#1583: silence hides only a clean run. An own delegated run the current audit still
    holds is a debt the host states (its own notice, never the quiet words), beside the
    run's own cause: the stored reason stays the loop's, never the custody code."""
    from ouroboros import delegate_custody_current as current, store
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES

    with store.open_store(wake.root, write=True) as txn:
        txn.put_custody("leaf", {"run_id": "leaf", "task_id": TASK_ID, "source": "delegated_subagent"},
                        state=current.HELD)
    # The first finish is told once that its own run is still open (audit 11.11, item 18); the second stands.
    text, usage, trace, bus = wake.run([finish(INTERNAL, silent=True), finish(INTERNAL, silent=True)])
    assert len(wake.calls) == 2
    assert usage.get("wake_silent") is True
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    shown = sends(pending)
    assert len(shown) == 1 and shown[0]["terminal_origin"] == "host_notice"
    assert shown[0]["text"].startswith("⚠️ This run chose to finish without a message, but it ended ok")
    assert TASK_CAUSE_PHRASES["delegated_custody_unreconciled"] in shown[0]["text"]
    parts = shown[0]["progress_meta"]["notice"]["parts"]
    assert parts[1] == {"template": TASK_CAUSE_PHRASES["delegated_custody_unreconciled"], "values": {}}
    assert parts[2] == {"template": "Its internal result stays in the task details.", "values": {}}
    assert INTERNAL not in _spoken(wake, pending, bus)
    assert stored["result"] == INTERNAL and stored["delegated_runs_unreconciled"] == ["leaf"]
    assert stored["reason_code"] != "delegated_custody_unreconciled"
    assert stored["outcome_axes"]["execution"]["status"] == "ok"


@pytest.mark.parametrize(("cause", "answer"), [
    ("own_clock", None),
    ("own_clock", "Read the journal; nothing changed my view."),
    ("focus", ""),
])
def test_clean_silent_wake_publishes_nothing_and_keeps_its_record(wake, answer, cause):
    metadata = {**WAKE, "wake_cause": cause}
    if cause == "focus":  # the host stamps a focus with its place and its event
        metadata.update(focus={"place_id": "place-1", "conversation_key": "slack:c1"},
                        presence={"event": {"conversation_key": "slack:c1"}})
    text, usage, trace, bus = wake.run([finish(answer, silent=True)], metadata=metadata)
    assert len(wake.calls) == 1 and usage.get("wake_silent") is True
    assert text == (answer or "")
    pending, stored = emit(wake, text, usage, trace, bus=bus, metadata=metadata)
    assert sends(pending) == [] and sends(drained(bus)) == [], "no final row, live or buffered"
    assert owed_rows(wake.root) == [], "boot replay owes nothing"
    assert stored["status"] == "completed" and stored.get("wake_silent") is True
    assert quiet_finish(stored) and "owner_message_sent" not in stored
    assert stored["outcome_axes"]["execution"]["status"] == "ok"
    assert stored["result"] == (answer or ""), "internal words are retained, not erased"
    assert "​" not in json.dumps(stored, ensure_ascii=False)
    done = [e for e in pending if e.get("type") == "task_done"]
    metrics = [e for e in pending if e.get("type") == "task_metrics"]
    assert done and done[0]["status"] == "completed" and "cost_accounting_status" in done[0]
    assert metrics and "cost_accounting_status" in metrics[0], "cost stays on the record"


@pytest.mark.parametrize("told", [True, False])
def test_a_silent_run_stores_that_it_answered_someone_in_another_place(wake, told):
    """That fact is the label's alone (docs/DESIGN.md "Consciousness"): the run stays silent for every notice and Main."""
    from ouroboros import dialogue_store

    dialogue_store.append(wake.root, "chat", {
        "task_id": TASK_ID if told else "another-run", "type": "presence_delivery", "direction": "out", "chat_id": -7,
        "source": "skill:mail", "text": "On it.", "ts": "2026-10-21T10:00:30Z", "transport": {"delivery": {"state": "accepted"}}})
    text, usage, trace, bus = wake.run([finish(silent=True)])
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    assert sends(pending) == [] and quiet_finish(stored) and "owner_message_sent" not in stored
    assert stored.get("spoke_elsewhere", False) is told


def test_internal_work_and_earlier_sends_remain(wake):
    wake.registry.override_handler("chat_history", lambda _ctx, **kw: "read result")
    note = call("send_user_message", {"text": "Found the regression source."})
    text, usage, trace, bus = wake.run([call("chat_history", {}), note, finish(silent=True)])
    assert usage.get("wake_silent") is True
    assert [c["tool"] for c in trace["tool_calls"]][:2] == ["chat_history", "send_user_message"]
    live = drained(bus)
    assert [e["text"] for e in sends(live)] == ["Found the regression source."], "the earlier live word stays"
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    assert sends(pending) == [] and sends(drained(bus)) == []
    assert stored.get("wake_silent") is True
    assert usage["owner_message_sent"] is True and stored["owner_message_sent"] is True
    assert not quiet_finish(stored)


@pytest.mark.parametrize(("tool", "live"), [("send_links", True), ("send_file", False)])
def test_send_family_prevents_a_quiet_finish(wake, live, tool):
    path = wake.root / "note.txt"
    path.write_text("A source for you.", encoding="utf-8")
    arguments = {"file_path": str(path)} if tool == "send_file" else {
        "title": "A source for you", "links": [{"label": "Source", "url": "https://example.org/"}]}
    text, usage, trace, bus = wake.run([call(tool, arguments), finish("Private note.", silent=True)], live=live)
    events = drained(bus) if live else wake.ctx.pending_events
    assert any(row.get("type") == ("send_document" if tool == "send_file" else "send_links") for row in events)
    _, stored = emit(wake, text, usage, trace, bus=bus)
    assert stored["wake_silent"] is True and stored.get("owner_message_sent") is True
    assert not quiet_finish(stored)


def _finish_running_wake(wake, metadata, *, silent, answer=None, **options):
    from ouroboros.agent import OuroborosAgent
    from supervisor.worker_chat_lane import name_wake_on_admission

    task = {**_wake_task(metadata), "_attempt": 0}
    name_wake_on_admission(wake.root, task, lambda frame: None)
    assert OuroborosAgent._persist_running_record(SimpleNamespace(env=SimpleNamespace(drive_root=wake.root)), task)
    before = load_task_result(wake.root, TASK_ID)
    assert before["status"] == "running" and before["result"] != (answer or "")
    owner = task["_execution_owner"]
    assert owner == before["execution_owner"] and owner["kind"] == "direct"
    wake.ctx.task_attempt = task["_attempt"]
    text, usage, trace, bus = wake.run([finish(answer, silent=silent, **options)],
                                      metadata={**metadata, "_execution_owner": owner})
    pending, stored = emit(wake, text, usage, trace, bus=bus, task=task)
    done, = [event for event in pending if event["type"] == "task_done"]
    assert done["task_id"] == TASK_ID and done["status"] == stored["status"] == "completed"
    assert done["execution_owner"] == stored["execution_owner"] == owner
    assert before["task_attempt"] == stored["task_attempt"] == owner["task_attempt"] == 0
    assert stored["result"] == text == (answer or "") and quiet_finish(stored) is silent
    for events in (pending, drained(bus)):
        assert [(event["text"], event["reply_attempt"]) for event in sends(events)] == ([] if silent else [(answer, 0)])
    if silent:
        assert not owed_rows(wake.root)
    return before, usage, stored


@pytest.mark.parametrize(("action", "silent", "cause"), [
    ("finish", True, "own_clock"),
    ("finish", False, "focus"),
    ("stop", False, "own_clock"),
])
def test_wake_summary_titles_the_stored_wake_without_changing_its_words(wake, cause, action, silent):
    metadata = {**WAKE, "wake_cause": cause}
    if cause == "focus":
        metadata["focus"] = {"label": "Research room"}
    summary = "Проверил\n состояние\tсистемы; вмешательство не требуется."
    before, usage, stored = _finish_running_wake(
        wake, metadata, answer="Whole note.\n\nSecond paragraph stays as written.", action=action,
        silent=silent, rationale="The remaining probe can wait.", summary=f"  {summary}  ")
    assert before["suggested_name"] == ("Research room" if cause == "focus" else "Own time")
    assert usage["wake_summary"] == summary
    assert stored["wake_summary"] == stored["suggested_name"] == summary
    assert stored["wake_summary_own"] is True
    assert not stored.get("title") and not stored.get("own_time_title")
    assert "summary" not in stored, "generic summary would override result in project dialogue"


@pytest.mark.parametrize("silent,retry", [
    (False, "prose"), (False, "finish"), (True, "prose"), (True, "silent"), (True, "finish"),
], ids=["prose", "new-finish", "quiet-prose", "quiet-finish", "speak-after-silence"])
def test_finish_with_summary_drops_until_restated(wake, silent, retry):
    """Only the accepted answer can say what was done and which request it settled."""
    check, draft = "#111111111111", "#222222222222"
    wake.ctx._held_owner_messages = {
        f"row:1@2026-11-17T10:01:00+00:00{check}": {"text": "Check the report."},
        f"row:1@2026-11-17T10:02:00+00:00{draft}": {"text": "Write a draft."},
    }
    answer = "I wrote the report but have not checked it."
    revised = ({"role": "assistant", "content": answer} if retry == "prose" else
               finish(answer, summary="Draft saved.", told=[draft], fold_read=True, silent=retry == "silent"))
    text, usage, trace, bus = wake.run([
        call("write_file", {"path": "report.md", "content": "Report"}),
        finish("Report checked.", summary="Check complete.", told=[check], fold_read=True, silent=silent),
        revised,
    ])
    assert len(wake.calls) == 3
    fields = ("summary", "told", "fold_read")
    [notice] = [row["content"] for row in wake.calls[-1] if row["role"] == "user"
                and all(name in row["content"] for name in fields)]
    assert "finish_task" in notice
    assert ("silent=true" in notice) == silent
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    assert stored["result"] == answer
    quiet = silent if retry == "prose" else retry == "silent"
    assert quiet_finish(stored) == quiet
    assert (answer in _spoken(wake, pending, bus)) == (not quiet)
    if retry == "prose":
        assert "wake_summary" not in stored and "fold_read" not in stored and "told" not in stored["read_spans"]
    else:
        assert stored["wake_summary"] == "Draft saved." and stored["fold_read"] is True
        assert stored["read_spans"]["told"] == [draft]


@pytest.mark.parametrize("summary", [None, "", " \n\t"])
def test_absent_summary_keeps_the_existing_title(wake, summary):
    options = {"summary": summary} if summary is not None else {}
    before, usage, stored = _finish_running_wake(wake, WAKE, silent=True, **options)
    # A terminal transition can explicitly clear an earlier sentence with None.
    assert "wake_summary" not in usage and stored.get("wake_summary") is None and "summary" not in stored
    assert stored["suggested_name"] == before["suggested_name"] == "Own time"
    assert stored["own_time_title"] is True and not stored.get("title")


def test_late_finish_cannot_retitle_or_repeat_a_completed_wake(wake):
    text, usage, trace, bus = wake.run([finish("Late answer.", summary="Late title.")])
    seed_wake(wake.root, task_id=TASK_ID)
    before, stamp = load_task_result(wake.root, TASK_ID, signed=True)
    assert before["status"] == "completed" and before["suggested_name"] == "Ouroboros Autonomous Exploration"
    assert "wake_summary" not in before and usage["wake_summary"] == "Late title."
    pending, stored = emit(wake, text, usage, trace, bus=bus, task={**_wake_task(WAKE), "_attempt": 0})
    assert stored == before and load_task_result(wake.root, TASK_ID, signed=True) == (before, stamp)
    assert [event["type"] for event in pending] == ["task_done"]
    assert not sends(drained(bus)) and not owed_rows(wake.root)


@pytest.mark.parametrize("arguments", [{}, {"summary": ""}, {"summary": None}])
def test_ordinary_finish_accepts_an_omitted_empty_or_null_summary(wake, arguments):
    from ouroboros.tools.control_runtime import _finish_task

    wake.ctx.task_metadata = {}
    result = _finish_task(wake.ctx, action="finish", answer="x", **arguments)
    assert "completion_requested" in result and "TOOL_ERROR" not in result
    assert wake.ctx._completion_request["answer"] == "x"
    assert "wake_summary" not in wake.ctx._completion_request


@pytest.mark.parametrize("cause,title", [("own_clock", "Own time"), ("focus", "Research room")])
@pytest.mark.parametrize("summary", ["", "S2"])
@pytest.mark.parametrize("reset_at_start", [False, True])
def test_retry_does_not_inherit_the_previous_attempts_summary(wake, cause, title, summary, reset_at_start):
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    metadata = {**WAKE, "wake_cause": cause, "focus": {"label": "Research room"}}
    seed_wake(wake.root, task_id=TASK_ID, status="running", task_attempt=1,
              metadata=metadata, suggested_name=title, title="")
    text, usage, trace, bus = wake.run([finish("First note", silent=True, summary="S1")], metadata=metadata)
    _, first = emit(wake, text, usage, trace, bus=bus, metadata=metadata)
    assert first["wake_summary"] == first["suggested_name"] == "S1"
    enriched = write_task_result(wake.root, TASK_ID, first["status"], cost_usd=0.1)
    assert enriched["wake_summary"] == enriched["suggested_name"] == "S1", "same-attempt enrichment keeps authorship"
    # Explicit reopen owns lifecycle; the merge writer must scope carried words itself.
    patch_document(wake.root, TASK_ID, lambda row: {**row, "status": "running"})
    if reset_at_start:
        running = write_task_result(wake.root, TASK_ID, "running", task_attempt=2)
        assert not running.get("wake_summary") and running["suggested_name"] == title
    text, usage, trace, bus = wake.run([finish("Second note", silent=True, summary=summary)], metadata=metadata)
    _, second = emit(wake, text, usage, trace, bus=bus, metadata=metadata)
    assert second.get("wake_summary") == (summary or None)
    assert second["suggested_name"] == (summary or title)
    assert second["result"] == "Second note" and not second.get("title") and "summary" not in second


@pytest.mark.parametrize(("action", "metadata", "direct"), [
    pytest.param("finish", {}, True, id='finish-metadata0-True'),
    pytest.param("finish", {"initiator": "consciousness", "usage_category": CONSCIOUSNESS_TASK_CATEGORY}, False, id='finish-metadata2-False'),
    pytest.param("stop", {**SCHEDULE, "presence": {"binding_id": "b1"}}, False, id='stop-metadata1-False'),
    pytest.param("stop", WAKE, False, id='stop-metadata3-False'),
])
@pytest.mark.parametrize("summary", ["A line", "Completed the check. Saved 42 rows. The parent acts next."])
def test_child_summary_is_dropped_and_named_and_empty_summary_keeps_ordinary_completion(wake, metadata, direct, action, summary):
    """A child's sentence never vetoes its honest final: the answer is staged, the sentence dropped and named."""
    from ouroboros.tools.control_runtime import _finish_task

    wake.ctx.task_metadata, wake.ctx.is_direct_chat = metadata, direct
    wake.ctx.task_id, wake.ctx.parent_task_id = TASK_ID, "parent-task"
    wake.ctx._active_builtin_tool_result = None
    named = _finish_task(wake.ctx, action=action, answer="Answer", rationale="Unfinished", summary=summary)
    assert json.loads(named) == {"status": "completion_requested", "completion_control": True, "action": action,
                                 "ignored": ["summary"]}
    assert wake.ctx._active_builtin_tool_result is None
    request = wake.ctx._completion_request
    assert request["answer"] == "Answer" and request["ignored"] == ["summary"] and "wake_summary" not in request
    wake.ctx._completion_request = None
    assert "completion_requested" in _finish_task(wake.ctx, action=action, answer="Answer", rationale="Unfinished", summary=" \n")
    assert "wake_summary" not in wake.ctx._completion_request and "ignored" not in wake.ctx._completion_request


@pytest.mark.parametrize("action,silent", [("finish", True), ("finish", False), ("stop", False)])
def test_schedule_born_root_may_leave_one_sentence_for_its_human(wake, action, silent):
    """The same door as silence: a self-started run says what it did; its note stays its own."""
    from ouroboros.tools.control_runtime import _finish_task

    wake.ctx.task_metadata, wake.ctx.is_direct_chat = dict(SCHEDULE), False
    wake.ctx.task_id, wake.ctx.parent_task_id = TASK_ID, None
    wake.ctx._active_builtin_tool_result = None
    result = _finish_task(wake.ctx, action=action, answer="Internal check result.", rationale="The remaining probe can wait.",
                          summary="  Checked\n the disk:  30 GiB free. ", **({"silent": True} if silent else {}))
    assert "completion_requested" in result and "TOOL_ERROR" not in result
    request = wake.ctx._completion_request
    assert request["wake_summary"] == "Checked\n the disk:  30 GiB free."
    assert request.get("wake_silent") is (True if silent else None)
    assert request["answer"] == "Internal check result." and request["action"] == action


def test_finish_schema_offers_optional_summary():
    from ouroboros.tools.control import get_tools

    entry = next(entry for entry in get_tools() if entry.name == "finish_task")
    parameters = entry.schema["parameters"]
    assert parameters["properties"]["summary"]["type"] == "string"
    assert parameters["properties"]["summary"]["default"] == ""
    assert "summary" not in parameters["required"]
    # A host notice of an unclean end may still go out, and a changed answer over findings comes back once without a reason.
    assert "Where nobody is owed words, silent=true sends no reply" in entry.schema["description"]
    assert "over findings, why I deliver" in parameters["properties"]["rationale"]["description"]
    assert "any answer stays my internal note" in parameters["properties"]["silent"]["description"]
    assert "no owner-facing line" not in entry.schema["description"]
    send = next(entry for entry in get_tools() if entry.name == "send_user_message")
    assert "Do not pre-send" not in send.schema["description"], "the send description no longer forbids the act"


def test_silent_terminal_ships_no_deferred_mid_turn_send_early(wake):
    """The post-task fallback scan would otherwise pick a buffered mid-turn send as 'the final'."""
    text, usage, trace, _ = wake.run([finish(silent=True)])
    buffered = {"type": "send_message", "chat_id": 1, "text": "deferred note", "task_id": TASK_ID,
                "system_type": None}
    bus = queue.Queue()
    pending, _stored = emit(wake, text, usage, trace, bus=bus, pending=[buffered])
    assert drained(bus) == [], "nothing goes live ahead of the buffered drain"
    assert sends(pending) == [buffered], "the buffered word still drains in its own order"


# --- owner words: an admitted row needs a live reply first ------------------------------

def test_unanswered_owner_words_refuse_silence_until_a_live_reply(wake):
    text, usage, trace, bus = wake.run([
        wake.owner_writes("Are you there?", call("chat_history", {}), "m1"),
        finish(silent=True),
        call("send_user_message", {"text": "Yes, here."}),
        finish(silent=True),
    ])
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert len(reasons) == 1 and reasons[0].startswith("owner_reply_owed")
    assert usage.get("wake_silent") is True and len(wake.calls) == 4


def test_deferred_or_failed_send_does_not_discharge_the_reply(wake):
    text, usage, trace, _ = wake.run([
        wake.owner_writes("Status?", call("chat_history", {}), "m1"),
        call("send_user_message", {"text": "Working on it."}),
        finish(silent=True),
        finish("Working on it; nothing else yet."),
    ], live=False)
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert reasons and reasons[0].startswith("owner_reply_owed")
    assert "wake_silent" not in usage and text == "Working on it; nothing else yet."
    pending, stored = emit(wake, text, usage, trace)
    assert [e["text"] for e in sends(pending) if not e.get("system_type")] == ["Working on it; nothing else yet."]
    assert "wake_silent" not in stored


def test_failed_live_put_does_not_discharge_the_reply(wake, monkeypatch):
    """A live owner-send whose queue put fails falls back to the buffer: no live reply was made."""
    class RefusingBus(queue.Queue):
        def put_nowait(self, item):
            if isinstance(item, dict) and item.get("type") == "send_message":
                raise OSError("worker queue refused the frame")
            return super().put_nowait(item)
    import ouroboros.tools.owner_delivery as delivery

    original, modes = delivery.deliver_owner_event, []
    monkeypatch.setattr(delivery, "deliver_owner_event",
                        lambda ctx, evt: modes.append(original(ctx, evt)) or modes[-1])
    text, usage, trace, _ = wake.run([
        wake.owner_writes("Status?", call("chat_history", {}), "m1"),
        call("send_user_message", {"text": "Working on it."}),
        finish(silent=True),
        finish("Working on it; nothing else yet."),
    ], bus=RefusingBus())
    assert modes == ["deferred"] and getattr(wake.ctx, "_owner_delivery_sticky_deferred", False) is True
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert reasons and reasons[0].startswith("owner_reply_owed")
    assert "wake_silent" not in usage and text == "Working on it; nothing else yet."
    assert not getattr(wake.ctx, "_owner_reply_revision", None)


def test_new_owner_words_after_the_reply_refuse_silence_again(wake):
    text, usage, trace, _ = wake.run([
        wake.owner_writes("Status?", call("chat_history", {}), "m1"),
        wake.owner_writes("And the tests?", call("send_user_message", {"text": "Building now."}), "m2"),
        finish(silent=True),
        finish("Tests pass."),
    ])
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert reasons and reasons[0].startswith("owner_reply_owed")
    assert "wake_silent" not in usage and text == "Tests pass."


def test_presence_bound_project_work_is_answered_by_its_live_project_send(wake):
    """#3098: a run keeping its place binding while it lives in a Project room answers my human there."""
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(wake.root, "launch", name="Launch")
    bind_task_to_project(wake.root, TASK_ID, project["id"], project["chat_id"], origin={"absent": "system"})
    wake.ctx.is_direct_chat, wake.ctx.current_chat_id = False, int(project["chat_id"])
    metadata = {"presence": {"binding_id": "b1", "place_id": "place-1", "event": {"conversation_key": "slack:c1"}}}
    text, usage, trace, bus = wake.run([
        wake.owner_writes("Report here when it is done.", call("chat_history", {}), "m1"),
        finish(silent=True),
        call("send_user_message", {"text": "Done: the report is in this room."}),
        wake.owner_writes("And the appendix?", call("chat_history", {}), "m2"),
        finish(silent=True),
        call("send_user_message", {"text": "The appendix is attached too."}),
        finish(silent=True),
        finish("Unused unless a live Project send failed to answer."),
    ], metadata=metadata)
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert len(reasons) == 2 and all(reason.startswith("owner_reply_owed") for reason in reasons), reasons
    assert usage.get("wake_silent") is True and len(wake.calls) == 7
    assert {frame["chat_id"] for frame in sends(drained(bus))} == {int(project["chat_id"])}


def test_reply_already_sent_needs_no_ceremonial_second_final(wake):
    text, usage, trace, _ = wake.run([
        wake.owner_writes("Status?", call("chat_history", {}), "m1"),
        call("send_user_message", {"text": "All green."}),
        finish(silent=True),
    ])
    assert not trace.get("completion_refusals") and usage.get("wake_silent") is True


def test_owner_quiz_closure_counts_as_owner_words(wake):
    """A Main owner-actor quiz closure rides the owner corpus (with a reason); it is not swallowed."""
    from ouroboros.owner_mailbox import KIND_QUIZ_CLOSED

    def closed():
        write_owner_message(wake.root, "[Owner question closed without answer] quiz q1", TASK_ID,
                            msg_id="quiz_closed:q1", kind=KIND_QUIZ_CLOSED)
        return call("chat_history", {})
    _, usage, trace, _ = wake.run([closed, finish(silent=True), finish("Noted; dropping it.")])
    assert (trace.get("completion_refusals") or [{}])[0].get("reason", "").startswith("owner_reply_owed")
    assert "wake_silent" not in usage


# --- who may use the door ----------------------------------------------------------------

@pytest.mark.parametrize("origin", [{}, {
    "initiator": "consciousness", "usage_category": CONSCIOUSNESS_TASK_CATEGORY,
}], ids=["scheduled-root", "consciousness-followup-root"])
def test_schedule_born_root_may_finish_quietly(wake, origin):
    wake.ctx.is_direct_chat = False
    text, usage, trace, _ = wake.run([finish("Internal check result.", silent=True)],
                                      metadata={**origin, **SCHEDULE})
    assert usage.get("wake_silent") is True and text == "Internal check result."
    assert not trace.get("completion_refusals")


@pytest.mark.parametrize("extra,occurrence,parent", [
    ({"delegation_role": "subagent"}, SCHEDULE["schedule_occurrence"], None),
    ({}, SCHEDULE["schedule_occurrence"], "parent-task"),
    ({"root_task_id": "other-root"}, SCHEDULE["schedule_occurrence"], None),
    ({"presence": {"binding_id": "b1"}}, SCHEDULE["schedule_occurrence"], None),
    ({"presence": {}}, SCHEDULE["schedule_occurrence"], None),
    ({}, {"schedule_id": "daily-check"}, None),
    ({}, {"token": "occurrence-1"}, None),
    ({}, {"schedule_id": "daily-check", "token": " "}, None),
    ({}, "daily-check", None),
], ids=["delegated", "parent", "non-root", "presence", "empty-presence",
        "missing-token", "missing-schedule", "empty-token", "invalid-occurrence"])
def test_schedule_marker_does_not_bypass_quiet_authority(wake, extra, occurrence, parent):
    from ouroboros.tools.control_runtime import _finish_task

    wake.ctx.is_direct_chat = False
    wake.ctx.task_id = TASK_ID
    wake.ctx.parent_task_id = parent
    wake.ctx.task_metadata = {**extra, "schedule_occurrence": occurrence}
    assert "COMPLETION_ARGUMENT" in _finish_task(wake.ctx, action="finish", silent=True)
    assert getattr(wake.ctx, "_completion_request", None) is None
    if parent or extra.get("delegation_role") == "subagent" or extra.get("root_task_id"):
        assert json.loads(_finish_task(wake.ctx, action="finish", answer="Answer.", summary="A line."))["ignored"] == ["summary"]
        assert "wake_summary" not in wake.ctx._completion_request
        wake.ctx._completion_request = None
    assert "completion_requested" in _finish_task(wake.ctx, action="finish", answer="Ordinary answer.")


def test_presence_ceiling_alone_refuses_quiet_schedule_finish(wake):
    from ouroboros.tools.control_runtime import _finish_task

    wake.ctx.is_direct_chat = False
    wake.ctx.task_id = TASK_ID
    wake.ctx.task_metadata = dict(SCHEDULE)
    wake.ctx.task_contract = {"capability_ceiling": {}}
    assert "COMPLETION_ARGUMENT" in _finish_task(wake.ctx, action="finish", silent=True)
    wake.ctx.task_contract = {}
    assert "completion_requested" in _finish_task(wake.ctx, action="finish", silent=True)


def test_schedule_born_root_owes_a_reply_to_owner_words_mid_run(wake):
    wake.ctx.is_direct_chat = False
    _, usage, trace, _ = wake.run([
        wake.owner_writes("Anything new?", call("chat_history", {}), "scheduled-owner-message"),
        finish(silent=True),
        call("send_user_message", {"text": "Nothing new."}),
        finish(silent=True),
    ], metadata=SCHEDULE)
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert len(reasons) == 1 and reasons[0].startswith("owner_reply_owed")
    assert usage.get("wake_silent") is True and len(wake.calls) == 4


@pytest.mark.parametrize("summary", ["", "Проверка завершена.\n\n42 строки в /tmp/result.csv. Следующий шаг за владельцем."])
def test_quiet_project_schedule_through_delivery_and_notifications(wake, monkeypatch, summary):
    import asyncio
    import shutil
    import subprocess
    from pathlib import Path

    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from supervisor.event_observation import ObservedEventQueue
    from supervisor.events import _handle_task_done
    from tests._dialogue import chat_rows
    from tests.test_task_done_durable_vs_transport import _mk_ctx
    from tests.test_telegram_notifications import _load, _Rec

    ChronicleStore(wake.root).ensure_activated()
    project = create_project(wake.root, "checks", name="Checks")
    bind_task_to_project(wake.root, TASK_ID, project["id"], project["chat_id"], origin={"absent": "system"})
    task = {"id": TASK_ID, "type": "task", "text": "Check for changes", "title": "Check for changes",
            "root_task_id": TASK_ID, "delegation_role": "root", "chat_id": project["chat_id"],
            "project_id": project["id"], "metadata": dict(SCHEDULE), "_skip_post_task_synthesis": True}
    wake.ctx.is_direct_chat = False
    wake.ctx.current_chat_id = project["chat_id"]
    bus = ObservedEventQueue()
    monkeypatch.setattr("supervisor.workers.get_event_q", lambda **_kw: bus)
    internal = "Internal: no changes worth a message."
    text, usage, trace, _ = wake.run([finish(internal, silent=True, summary=summary)], metadata=SCHEDULE, bus=bus)
    pending, stored = emit(wake, text, usage, trace, bus=bus, task=task)
    assert stored["result"] == internal and stored["wake_silent"] is True
    assert sends(pending) == [] and sends(drained(bus)) == [] and owed_rows(wake.root) == []
    assert not prepare_terminal_task_files(wake.root, task)["error"]
    sent, pushed = [], []
    ctx = _mk_ctx(wake.root, sent, pushed)
    ctx.RUNNING[TASK_ID] = {"task": task}
    done_event = next(event for event in pending if event.get("type") == "task_done")
    _handle_task_done({**done_event, "_files_prepared_attempt": 1}, ctx)
    rows = chat_rows(wake.root)
    done = next(row for row in rows if row.get("summary_id") == f"task-terminal:{TASK_ID}")
    terminal = next(row for row in pushed if row.get("type") == "task_done")
    for row in (done, terminal):
        assert row.get("wake_silent") is True and row.get("quiet_effective") is True, row
        assert row.get("wake_summary", "") == summary
    assert stored.get("wake_summary", "") == summary
    from ouroboros import memory_inventory
    assert memory_inventory.fill_tail(wake.root, lambda: False)["state"] == "done"
    chronicle = ChronicleStore(wake.root)
    _, facts = chronicle.tail_facts(chronicle.tail_state()["source"], terminal_only=True)
    assert facts and any(fact[4].get("wake_summary", "") == summary for fact in facts)
    assert done["text"] == "Done · no message" and done["chat_id"] == project["chat_id"]
    assert not any(row.get("role") == "assistant" or row.get("direction") == "out" for row in rows)
    assert not any(row.get("type") == "project_completion_summary" for row in rows)
    assert not sent and sends(drained(bus)) == []
    assert internal not in json.dumps(rows)
    assert load_task_result(wake.root, TASK_ID)["result"] == internal

    notifier = _load()
    monkeypatch.setattr(notifier, "TelegramClient", _Rec)
    _Rec.sent = []
    state_dir = wake.root / "state" / "skills" / "telegram"
    api = SimpleNamespace(get_state_dir=lambda: str(state_dir), get_settings=lambda _keys: {}, log=lambda *a, **k: None)
    seen = {"notified_task_ids": []}
    asyncio.run(notifier._check_tasks_notify(api, {"TELEGRAM_NOTIFY_TASKS": "on"}, 42, seen, "en"))
    assert _Rec.sent == [] and seen["notified_task_ids"] == [TASK_ID]

    node = shutil.which("node")
    assert node, "Node is required for the Python-to-web quiet completion witness"
    module = (Path(__file__).resolve().parents[1] / "web" / "modules" / "notifications.js").as_uri()
    probe = subprocess.run([node, "--input-type=module", "-e", f"""
        import {{ classifyLiveFrame }} from {json.dumps(module)};
        let input = ''; for await (const chunk of process.stdin) input += chunk;
        const [terminal, done] = JSON.parse(input);
        const frames = [classifyLiveFrame(terminal, {{ kind: 'log' }}),
            classifyLiveFrame({{ ...done, role: 'system', system_type: 'task_summary', content: done.text }}, {{ kind: 'chat' }})];
        process.stdout.write(JSON.stringify(frames));
    """], input=json.dumps([terminal, done]), text=True, capture_output=True, timeout=15, check=True)
    assert json.loads(probe.stdout) == [None, None]


@pytest.mark.parametrize("metadata,direct", [
    ({"initiator": "owner", "usage_category": "chat"}, True),
    ({"initiator": "consciousness", "usage_category": CONSCIOUSNESS_TASK_CATEGORY}, False),
    ({"presence": {"binding_id": "b1"}, "usage_category": "presence"}, True),
], ids=["owner-turn", "wake-started-child", "presence"])
def test_other_turns_cannot_finish_silently(wake, metadata, direct):
    wake.ctx.is_direct_chat = direct
    text, usage, trace, _ = wake.run([finish(silent=True), finish("Ordinary answer.")], metadata=metadata)
    assert trace["tool_calls"][0]["is_error"] is True
    assert "silent needs a finish that owes no one words" in str(trace["tool_calls"][0]["result"])
    assert "wake_silent" not in usage and text == "Ordinary answer."


def test_silent_stop_is_refused_even_on_the_wake(wake):
    _, usage, trace, _ = wake.run([finish(silent=True, action="stop", rationale="x"), finish(silent=True)])
    assert trace["tool_calls"][0]["is_error"] is True and usage.get("wake_silent") is True


# --- outcomes that must stay visible ----------------------------------------------------

def _degrade(trace):
    trace["verification_events"] = [{"kind": "runtime_event", "services": [
        {"name": "svc", "artifact_output_failed": True, "artifact_outputs": "boom"}]}]


def _custody(wake, trace):
    from ouroboros import delegate_custody as custody
    from ouroboros.task_results import write_task_result

    assert custody.emit(wake.root, custody.STARTED, {"task_id": TASK_ID, "run_id": "run-1"})
    write_task_result(wake.root, TASK_ID, "running", delegated_runs_unreconciled=["run-1"])


def _fail(usage):
    usage["execution_status"] = "failed"


@pytest.mark.parametrize(("outcome", "status", "internal"), [
    ("failed", "failed", ""),
    ("degraded", "degraded", "INTERNAL: probe svc failed; retry next wake."),
    ("custody", "ok", ""),
])
def test_nonclean_outcome_publishes_a_host_notice_never_the_internal_words(wake, internal, outcome, status):
    """Errors are not hidden behind silence, and words selected as internal never become speech."""
    from supervisor.terminal_delivery import build_completed_result_event, delivery_id_for
    from ouroboros.task_finalization import build_sealed_final_package, sealed_final_prompt_section

    text, usage, trace, bus = wake.run([finish(internal or None, silent=True)])
    if outcome == "failed":
        _fail(usage)
    elif outcome == "degraded":
        _degrade(trace)
    else:
        _custody(wake, trace)
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    shown = sends(pending)
    assert len(shown) == 1 and shown[0]["role"] == "system", "one host-authored row, not the model's voice"
    assert shown[0]["text"].startswith("⚠️ This run chose to finish without a message, but it ended")
    assert f"ended {status} " in shown[0]["text"] and shown[0]["terminal_origin"] == "host_notice"
    notice = shown[0]["progress_meta"]["notice"]
    assert notice["code"] == "silent_run_outcome"
    assert notice["parts"][0]["values"] == {"status": status, "reason": stored["reason_code"] or "unspecified"}
    assert shown[0]["delivery_id"] == delivery_id_for(TASK_ID, shown[0]["text"])
    # Speech is every chat send, live or buffered, and every owed outbox row (tool-call activity is not speech).
    spoken = json.dumps([shown, sends(drained(bus)), owed_rows(wake.root)], ensure_ascii=False)
    assert owed_rows(wake.root), "the notice is owed like any final"
    assert "\u200b" not in spoken and (not internal or internal not in spoken), "internal words never sent"
    assert stored["result"] == internal and stored.get("wake_silent") is True
    assert stored["terminal_origin"] == "model_final", "the retained words stay the model's, typed internal"
    assert shown[0]["text"] in stored["terminal_host_notice"]
    replay = build_completed_result_event(wake.root, {"chat_id": 1}, TASK_ID, stored)
    if outcome == "custody":
        assert replay["role"] == "system" and replay["terminal_origin"] == "host_notice"
        assert replay["text"] == "Open delegated execution: run-1."
        assert not internal or internal not in json.dumps(replay, ensure_ascii=False)
    else:
        assert replay is None
    package = build_sealed_final_package(stored, shown[0]["text"])
    assert package["final_result_text"] == "" and package["internal_terminal_text"] == internal
    assert shown[0]["text"] in package["terminal_host_notice"]
    assert "no model words were submitted" in sealed_final_prompt_section(package)


def test_owner_hard_stop_is_never_silent(wake):
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW
    from ouroboros.tools.control_runtime import _finish_task
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    def stop(ctx, **kw):
        result = _finish_task(ctx, **kw)
        write_owner_message(wake.root, REASON_OWNER_STOPPED_DIRECT_TURN, TASK_ID, kind=KIND_FINALIZE_NOW)
        return result
    wake.registry.override_handler("finish_task", stop)
    _, usage, _, _ = wake.run([finish("partial", silent=True, action="stop", rationale="x"),
                               finish(silent=True)])
    assert "wake_silent" not in usage


# --- held candidates, cold continuation and replay -------------------------------------

@pytest.mark.parametrize("hidden", ["", "hidden internal words"])
def test_owner_words_at_admission_close_void_quiet_bytes(wake, monkeypatch, hidden):
    """Owner words drained at the final admission close void the accepted selection; a plain
    (even empty) follow-up then replaces the held quiet bytes instead of publishing them."""
    import threading

    wake.ctx.owner_message_admission_lock = threading.Lock()
    wake.ctx.owner_message_admission_agent = SimpleNamespace(
        _accepting_owner_messages=True, _busy=True, _current_task_id=TASK_ID)
    original, written = loop._project_child_result_dispositions, []

    def owner_arrives(*args):
        if not written:  # after the selection was consumed, before admission closes
            written.append(write_owner_message(wake.root, "Wait, one question", TASK_ID, msg_id="m9"))
        return original(*args)
    monkeypatch.setattr(loop, "_project_child_result_dispositions", owner_arrives)
    text, usage, trace, _ = wake.run([finish(hidden, silent=True), {"content": ""}])
    assert written and len(wake.calls) == 2
    assert "wake_silent" not in usage and text == ""
    pending, stored = emit(wake, text, usage, trace)
    assert [e["text"] for e in sends(pending)] == [
        "⚠️ The model returned an empty response, and why is not known. What this work did before that stays recorded."]
    assert "wake_silent" not in stored


def test_cold_continuation_carries_the_quiet_selection_and_reply_mark(wake):
    from ouroboros.loop_delivery import DeliveryCandidate, _prepare_delivery_candidate
    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    ctx = wake.ctx
    ctx.task_id, ctx.task_attempt = TASK_ID, 1
    ctx._delivery_candidate = DeliveryCandidate(full_text="internal", content_sha256="a" * 64, revision=1,
                                                evidence_revision=0, evidence_fingerprint="",
                                                acceptance_binding={}, quiet=True)
    ctx._completion_selected = {"action": "finish", "answer": "internal", "wake_silent": True,
                                "wake_summary": "Checked the journal."}
    ctx._owner_reply_revision = 2
    state = json.loads(json.dumps(continuation_state(ctx, [], {}, {}, 3, [], set())))
    ctx._delivery_candidate = ctx._completion_selected = ctx._owner_reply_revision = None
    restore_continuation_state(wake.registry, state, [], {}, {}, set())
    assert ctx._delivery_candidate.quiet is True and ctx._completion_selected["wake_silent"] is True
    assert ctx._completion_selected["wake_summary"] == "Checked the journal."
    assert ctx._owner_reply_revision == 2
    # A resumed boundary without the selection (a new execution id) re-asks instead of publishing.
    ctx._completion_selected = None
    ready, _ = _prepare_delivery_candidate("internal", wake.registry, SimpleNamespace(messages=[]), {},
                                           explicit=False, resumed=True)
    assert ready is False


class _ProcessDied(BaseException):
    """The worker dies right after its continuation was saved (nothing in the loop catches it)."""


def _park_after_selection(wake, monkeypatch, responses):
    """Run the wake until its silent selection is consumed, save the loop's own owner-wait
    continuation at that exact boundary, then die; nothing is checkpointed by hand."""
    from ouroboros.owner_wait import checkpoint_owner_wait
    from ouroboros.task_results import write_task_result

    write_task_result(wake.root, TASK_ID, "running")
    wake.ctx.task_attempt, saved = 1, {}
    original = loop._project_child_result_dispositions

    def park(limit_ctx, llm_trace):
        ctx = wake.ctx
        if not saved and (getattr(ctx, "_completion_selected", None) or {}).get("wake_silent"):
            saved["wait"] = checkpoint_owner_wait(
                ctx, limit_ctx.messages, llm_trace, limit_ctx.accumulated_usage, limit_ctx.round_idx,
                loop.initial_tool_schemas(wake.registry), set(limit_ctx.owner_msg_seen or ()))
            raise _ProcessDied()
        return original(limit_ctx, llm_trace)
    monkeypatch.setattr(loop, "_project_child_result_dispositions", park)
    with pytest.raises(_ProcessDied):
        wake.run(responses)
    monkeypatch.setattr(loop, "_project_child_result_dispositions", original)
    return saved["wait"]


def _resume_in_new_process(wake, monkeypatch, wait):
    from ouroboros import context
    from ouroboros.owner_wait import set_owner_wait
    from tests.test_context_fit_v664 import _plan

    set_owner_wait(wake.root, TASK_ID, {**wait, "state": "waiting"})
    fresh = ToolRegistry(repo_dir=wake.root, drive_root=wake.root)
    resumed = fresh._ctx
    resumed.is_direct_chat, resumed.current_chat_id, resumed.task_metadata = True, 1, dict(WAKE)
    resumed.task_id, resumed.task_attempt = TASK_ID, 1
    resumed.owner_wait_resume = {**wait, "restart_transaction_id": "observed-restart"}
    resumed.owner_wait_callback = lambda *_: None
    resumed.context_fit_plan = _plan(window=500_000, known=True)
    monkeypatch.setattr(context, "_context_fit_route", lambda task, **_: (
        {"model": task["model"], "provider": "openrouter", "use_local": False},
        SimpleNamespace(status="confirmed", stale=False, window_tokens=500_000, route_fp="route-a")))
    wake.registry, wake.ctx = fresh, resumed


INTERNAL = "INTERNAL: journal read, nothing new."


@pytest.mark.parametrize(("sent", "summary"), [(False, ""), (True, "Checked the journal.")])
def test_cold_resume_completes_the_restored_quiet_selection_silently(wake, monkeypatch, summary, sent):
    responses = [call("send_user_message", {"text": "A visible progress update."})] if sent else []
    wait = _park_after_selection(wake, monkeypatch, [*responses, finish(INTERNAL, silent=True, summary=summary)])
    assert bool(getattr(wake.ctx, "_owner_message_sent", False)) is sent
    _resume_in_new_process(wake, monkeypatch, wait)
    text, usage, trace, bus = wake.run([{"content": ""}])
    assert usage.get("wake_silent") is True and text == INTERNAL
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    assert sends(pending) == [] and sends(drained(bus)) == [] and owed_rows(wake.root) == []
    assert stored["result"] == INTERNAL and stored.get("wake_silent") is True
    assert stored.get("wake_summary", "") == summary and usage.get("wake_summary", "") == summary
    assert "summary" not in stored
    assert bool(stored.get("owner_message_sent")) is sent
    assert quiet_finish(stored) is (not sent)


@pytest.mark.parametrize("summary", ["", "Checked the tests."])
def test_cold_resume_new_owner_words_void_the_quiet_selection_without_leaking(wake, monkeypatch, summary):
    wait = _park_after_selection(wake, monkeypatch, [
        wake.owner_writes("Status?", call("chat_history", {}), "m1"),
        call("send_user_message", {"text": "Quiet day."}),
        finish(INTERNAL, silent=True, summary="Stale journal line.")])
    _resume_in_new_process(wake, monkeypatch, wait)
    write_owner_message(wake.root, "Actually, what about the tests?", TASK_ID, msg_id="m2")
    text, usage, trace, bus = wake.run([{"content": ""}, finish(silent=True), {"content": ""},
                                        finish("Tests pass.", summary=summary)])
    assert wake.ctx._owner_reply_revision == 1, "the restored mark covers m1, not the new m2"
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert any(reason.startswith("owner_reply_owed") for reason in reasons)
    assert "wake_silent" not in usage and text == "Tests pass."
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    spoken = json.dumps([sends(pending), sends(drained(bus)), owed_rows(wake.root)], ensure_ascii=False)
    assert "Tests pass." in spoken and INTERNAL not in spoken
    assert usage.get("wake_summary", "") == stored.get("wake_summary", "") == summary
    assert "Stale journal line." not in spoken and "summary" not in stored


def test_cold_resume_restored_reply_mark_still_answers_earlier_owner_words(wake, monkeypatch):
    """Parked after an answered owner row: the restored mark lets the resumed wake finish silently."""
    wait = _park_after_selection(wake, monkeypatch, [
        wake.owner_writes("Status?", call("chat_history", {}), "m1"),
        call("send_user_message", {"text": "Quiet day."}),
        finish(INTERNAL, silent=True)])
    _resume_in_new_process(wake, monkeypatch, wait)
    text, usage, trace, _ = wake.run([finish(silent=True)])  # a fresh selection after the restored one
    assert usage.get("wake_silent") is True and not trace.get("completion_refusals")


@pytest.mark.parametrize("hard_rail", [False, True])
def test_authored_stop_publishes_a_summary_only_when_accepted(wake, monkeypatch, hard_rail):
    from ouroboros import loop_budget

    fallback, rails = loop._forced_fallback_result, []

    def record_rail(*args, **kwargs):
        rails.append(kwargs["source"])
        return fallback(*args, **kwargs)

    monkeypatch.setattr(loop, "_forced_fallback_result", record_rail)
    monkeypatch.setattr(loop_budget, "authored_completion_budget_exhausted", lambda *a: hard_rail)
    text, usage, trace, bus = wake.run([finish("Unfinished note.", action="stop", rationale="One probe remains.",
                                               summary="Checked what I could.")])
    assert len(wake.calls) == 1
    _, stored = emit(wake, text, usage, trace, bus=bus)
    if hard_rail:
        assert rails == ["authored_stop_at_hard_rail"] and trace["forced_finalization"]
        assert "wake_summary" not in usage and "wake_summary" not in stored
    else:
        assert not rails and "forced_finalization" not in trace
        assert stored["wake_summary"] == stored["suggested_name"] == "Checked what I could."
    assert "summary" not in stored


def test_forced_exit_discards_a_carried_sentence_even_with_retained_candidate(wake, monkeypatch):
    original = loop._record_forced_finalization

    def carried_sentence(ctx, *args, **kwargs):
        ctx.accumulated_usage["wake_summary"] = "A stale checkpoint's sentence."
        return original(ctx, *args, **kwargs)

    monkeypatch.setattr(loop, "_record_forced_finalization", carried_sentence)
    _control_at_admission_close(wake, monkeypatch, "deadline", expire=True)
    text, usage, trace, bus = wake.run([finish(INTERNAL, silent=True, summary="Unaccepted sentence.")])
    _, stored = emit(wake, text, usage, trace, bus=bus)
    assert trace["forced_finalization"] and "wake_summary" not in usage and "wake_summary" not in stored


# --- forced rails after a quiet selection -------------------------------------------------

def _control_at_admission_close(wake, monkeypatch, control, *, expire=False, stale=False):
    """A mailbox control (and optionally an elapsed deadline or newer evidence) lands after the
    silent selection was consumed, before admission closes, so a forced rail decides the final."""
    import threading
    import ouroboros.loop_delivery as delivery
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW

    wake.ctx.owner_message_admission_lock = threading.Lock()
    wake.ctx.owner_message_admission_agent = SimpleNamespace(
        _accepting_owner_messages=True, _busy=True, _current_task_id=TASK_ID)
    original, injected = loop._project_child_result_dispositions, []

    def arrive(limit_ctx, llm_trace):
        if not injected and (getattr(wake.ctx, "_completion_selected", None) or {}).get("wake_silent"):
            injected.append(True)
            if expire:
                limit_ctx.deadline_ts = time.time() - 1
            write_owner_message(wake.root, control, TASK_ID, kind=KIND_FINALIZE_NOW)
        return original(limit_ctx, llm_trace)
    monkeypatch.setattr(loop, "_project_child_result_dispositions", arrive)
    if stale:  # newer evidence reaches the loop as the wrap-up opens, after the selection
        wrap_up = loop._forced_final_answer

        def newer_evidence(*args, **kwargs):
            monkeypatch.setattr(delivery, "observed_delivery_evidence", lambda *_a, **_kw: "newer-evidence")
            return wrap_up(*args, **kwargs)
        monkeypatch.setattr(loop, "_forced_final_answer", newer_evidence)
    return injected


def _spoken(wake, pending, bus):
    return json.dumps([sends(pending), sends(drained(bus)), owed_rows(wake.root)], ensure_ascii=False)


@pytest.mark.parametrize(("control", "expire", "source", "reason", "internal"), [
    pytest.param("deadline", True, "retained_candidate", "finalization_grace", "", id='deadline-'),
    pytest.param("owner_stopped_direct_chat_turn", False, "owner_stop_retained_candidate", "owner_requested_finalization", INTERNAL, id='owner-stop-INTERNAL: journal read, nothing new.'),
])
def test_forced_rail_retaining_quiet_bytes_publishes_only_the_host_notice(wake, monkeypatch, internal,
                                                                           control, expire, source, reason):
    """The forced rail keeps the quiet candidate's exact bytes: they stay internal, while the
    failed outcome is still announced in the host's own words."""
    from ouroboros.task_finalization import build_sealed_final_package

    injected = _control_at_admission_close(wake, monkeypatch, control, expire=expire)
    text, usage, trace, bus = wake.run([finish(internal or None, silent=True, summary="Checked the probe.")])
    assert injected and len(wake.calls) == 1, "no paid wrap-up call"
    assert trace["forced_finalization"]["source"] == source
    assert text == internal and usage.get("wake_silent") is True
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    shown = sends(pending)
    assert len(shown) == 1 and shown[0]["role"] == "system" and shown[0]["terminal_origin"] == "host_notice"
    assert shown[0]["text"].startswith("⚠️ This run chose to finish without a message, but it ended")
    assert f"({reason})" in shown[0]["text"] and "ended ok" not in shown[0]["text"]
    spoken = _spoken(wake, pending, bus)
    assert owed_rows(wake.root) and (not internal or internal not in spoken), "the notice is owed, never the words"
    assert stored["result"] == internal and stored.get("wake_silent") is True
    assert "wake_summary" not in usage and "wake_summary" not in stored
    assert build_sealed_final_package(stored, shown[0]["text"])["final_result_text"] == ""


def test_forced_wrap_up_with_new_ordinary_words_speaks_them(wake, monkeypatch):
    """A wrap-up the model authors afresh replaces the quiet candidate and is ordinary speech."""
    _control_at_admission_close(wake, monkeypatch, "deadline")
    text, usage, trace, bus = wake.run([finish(INTERNAL, silent=True, summary="Checked the probe."),
                                        {"role": "assistant", "content": "Wrap-up: the probe is still red."}])
    assert len(wake.calls) == 2 and trace["forced_finalization"]["source"] == "model"
    assert "wake_silent" not in usage and text == "Wrap-up: the probe is still red."
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    spoken = _spoken(wake, pending, bus)
    assert "Wrap-up: the probe is still red." in spoken and INTERNAL not in spoken
    assert "wake_silent" not in stored
    assert "wake_summary" not in usage and "wake_summary" not in stored


def test_forced_retention_of_stale_quiet_bytes_stays_internal(wake, monkeypatch):
    """Retaining the quiet bytes after newer evidence republishes them as a stale candidate;
    that replacement keeps their provenance, and the stale disclosure stays on the record."""
    import hashlib

    _control_at_admission_close(wake, monkeypatch, "deadline", stale=True)
    keep = json.dumps({"action": "finish", "answer_sha256": hashlib.sha256(INTERNAL.encode()).hexdigest()})
    text, usage, trace, bus = wake.run([finish(INTERNAL, silent=True), {"role": "assistant", "content": keep}])
    assert len(wake.calls) == 2
    assert trace["forced_finalization"]["source"] == "model_control_retained_stale_evidence_resume_required"
    assert text == INTERNAL and usage.get("wake_silent") is True
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    shown = sends(pending)
    assert len(shown) == 1 and shown[0]["text"].startswith("⚠️ This run chose to finish without a message")
    assert INTERNAL not in _spoken(wake, pending, bus)
    assert "may be out of date" in stored["terminal_host_notice"] and stored["result"] == INTERNAL


def _batch(*calls):
    return {"role": "assistant", "content": None, "tool_calls": [c["tool_calls"][0] for c in calls]}


def _refused_quiet_selection(internal):
    """One batch reads and selects silence: the selection is refused as unobserved, its bytes held."""
    return _batch(call("chat_history", {}), finish(internal or None, silent=True))


def _host_notice_only(wake, text, usage, trace, bus, internal, reason):
    pending, stored = emit(wake, text, usage, trace, bus=bus)
    shown = sends(pending)
    assert len(shown) == 1 and shown[0]["role"] == "system" and shown[0]["terminal_origin"] == "host_notice"
    assert shown[0]["text"].startswith("⚠️ This run chose to finish without a message") and reason in shown[0]["text"]
    spoken = _spoken(wake, pending, bus)
    assert "empty response" not in spoken and (not internal or internal not in spoken)
    assert stored["result"] == internal and stored.get("wake_silent") is True
    assert stored["terminal_origin"] == "model_final"


@pytest.mark.parametrize("internal", ["", "INTERNAL: probe read.\nFINAL ANSWER: internal pick"])
def test_refused_quiet_selection_then_owner_stop_stays_internal(wake, internal):
    """Held quiet bytes reach the hard-stop rail: no internal words, no false empty-response notice,
    and the quiet words latch no fallback answer for the budget rail either."""
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    def read(_ctx, **_kw):
        write_owner_message(wake.root, REASON_OWNER_STOPPED_DIRECT_TURN, TASK_ID, kind=KIND_FINALIZE_NOW)
        return "read result"
    wake.registry.override_handler("chat_history", read)
    text, usage, trace, bus = wake.run([_refused_quiet_selection(internal)])
    assert (trace.get("completion_refusals") or [{}])[0].get("reason", "").startswith("unobserved_tool_results")
    assert len(wake.calls) == 1 and trace["forced_finalization"]["source"] == "owner_stop_retained_candidate"
    assert "best_valid_final_answer" not in trace
    assert text == internal and usage.get("wake_silent") is True
    _host_notice_only(wake, text, usage, trace, bus, internal, "(owner_requested_finalization)")


def test_provider_death_after_refused_quiet_selection_keeps_words_internal(wake, monkeypatch):
    """The provider-salvage rail retains the held quiet bytes; only its failure is announced."""
    from ouroboros import context, context_fit as cf

    evidence = SimpleNamespace(status="confirmed", stale=False, window_tokens=500_000, route_fp="wake-route")
    def route(task, **_kw):
        return {"model": task.get("model", "test-model"), "provider": "openrouter", "use_local": False}, evidence
    monkeypatch.setattr(context, "_context_fit_route", route)
    core = cf.ContextCore(base_prompt="Wake system.", bible_md="", body_map="", development_md="",
        semi_stable_text="", dynamic_text="", user_content_json=json.dumps("Wake: no one has asked for a task."))
    wake.ctx.context_fit_plan = cf.build_context_fit_plan(
        SimpleNamespace(drive_root=wake.root), core, {"model": "test-model"}, preferred_mode="max",
        route_resolver=route, tool_schemas=loop.initial_tool_schemas(wake.registry))
    wake.registry.override_handler("chat_history", lambda _ctx, **_kw: "read result")
    text, usage, trace, bus = wake.run([_refused_quiet_selection(INTERNAL), None, None, None])
    assert trace["forced_finalization"]["source"] == "retained_candidate"
    assert text == INTERNAL and usage.get("wake_silent") is True
    _host_notice_only(wake, text, usage, trace, bus, INTERNAL, "(provider_unavailable)")


def test_completion_wins_quiet_row_speaks_only_its_custody_line(wake):
    """A completion-wins teardown that left runs open discloses them for a silent wake too —
    as the host's own row, never the internal words."""
    from supervisor.terminal_delivery import build_completed_result_event

    text, usage, trace, _ = wake.run([finish(INTERNAL, silent=True)])
    _, stored = emit(wake, text, usage, trace)
    assert build_completed_result_event(wake.root, {"chat_id": 1}, TASK_ID, stored) is None
    event = build_completed_result_event(wake.root, {"chat_id": 1}, TASK_ID, stored, unreconciled_runs=["run-7"])
    assert event["role"] == "system" and event["terminal_origin"] == "host_notice"
    assert "run-7" in event["text"] and INTERNAL not in json.dumps(event, ensure_ascii=False)


def test_history_replay_and_completion_wins_owe_no_silent_row(wake):
    from supervisor.terminal_delivery import build_completed_result_event
    from ouroboros.task_finalization import build_sealed_final_package, sealed_final_prompt_section

    text, usage, trace, _ = wake.run([finish("internal note", silent=True)])
    _, stored = emit(wake, text, usage, trace)
    assert build_completed_result_event(wake.root, {"chat_id": 1}, TASK_ID, stored) is None
    package = build_sealed_final_package(stored, "")
    assert package["final_result_text"] == "" and package["internal_terminal_text"] == "internal note"
    section = sealed_final_prompt_section(package)
    assert "finished silently" in section and "never sent to the owner" in section


# Prose completion after one-shot delivery facts (Nano regression).
def _shown(monkeypatch):
    """Every text the loop shows the person as an interim message (``_emit_round_progress``), in order."""
    import ouroboros.loop as loop

    shown, real = [], loop._emit_round_progress

    def capture(content, msg, emit, trace):
        if isinstance(content, str) and content.strip():  # a tool round without words shows no text
            shown.append(content)
        return real(content, msg, emit, trace)

    monkeypatch.setattr(loop, "_emit_round_progress", capture)
    return shown


def test_a_silent_finish_stays_silent_through_the_facts(wake, monkeypatch):
    """A wake chose finish_task(silent=true); the pre-delivery facts returned it once and the model then wrote prose.
    Only a new explicit finish_task without silent ends the silence: nothing is sent or shown."""

    shown = _shown(monkeypatch)
    text, usage, trace, bus = wake.run([call("write_file", {"path": "report.md", "content": "Report"}),
                                        finish(INTERNAL, silent=True),
                                        {"role": "assistant", "content": "An ordinary line after the facts."}])
    assert usage.get("wake_silent") is True
    pending, _stored = emit(wake, text, usage, trace, bus=bus)
    assert not sends(pending) and shown == []
    [notice] = [row["content"] for row in wake.calls[-1] if row["role"] == "user"
                and FACTS_NOTED_LINE in row["content"]]
    assert FACTS_NOTED_QUIET in notice
    assert "finish_task" in notice and "silent" in notice and "silent=true" not in notice


def test_an_explicit_spoken_finish_ends_the_silence(wake, monkeypatch):

    text, usage, trace, bus = wake.run([call("write_file", {"path": "report.md", "content": "Report"}),
                                        finish(INTERNAL, silent=True), finish("Spoken after all.")])
    assert text == "Spoken after all." and not usage.get("wake_silent")


# --- a root whose live text message already reached its human owes no one words -------------

OWNER = {"initiator": "owner", "usage_category": "chat"}
SPOKE = "Here is the answer you asked for."
GIST = "Answered, then read two pages of this room."


def _project_root(wake):
    """An owner-started pooled work living in a Project room."""
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(wake.root, "launch", name="Launch")
    bind_task_to_project(wake.root, TASK_ID, project["id"], project["chat_id"], origin={"absent": "system"})
    wake.ctx.is_direct_chat, wake.ctx.current_chat_id = False, int(project["chat_id"])
    return project, {"id": TASK_ID, "type": "task", "text": "Do the work", "title": "Do the work",
                     "root_task_id": TASK_ID, "delegation_role": "root", "chat_id": project["chat_id"],
                     "project_id": project["id"], "metadata": dict(OWNER), "_skip_post_task_synthesis": True}


def _refused(trace, prefix="silent needs a finish that owes no one words"):
    [first] = [c for c in trace["tool_calls"] if c["tool"] == "finish_task"][:1]
    return first.get("is_error") is True and prefix in str(first.get("result"))


BRIDGE_CHAT = 777000111  # an owner transport chat (a Telegram-like bridge keeps the chat's own id)


@pytest.mark.parametrize("surface", ["main_chat_turn", "pooled_project_root", "bridge_chat_turn"])
def test_a_root_that_answered_live_finishes_silently_with_no_second_message(wake, surface):
    project, task = _project_root(wake) if surface == "pooled_project_root" else (None, None)
    if surface == "bridge_chat_turn":
        wake.ctx.current_chat_id = BRIDGE_CHAT
        task = {"id": TASK_ID, "type": "task", "chat_id": BRIDGE_CHAT, "text": "wake", "_is_direct_chat": True,
                "metadata": dict(OWNER)}
    wake.registry.override_handler("chat_history", lambda _ctx, **_kw: "read result")
    text, usage, trace, bus = wake.run([call("send_user_message", {"text": SPOKE}), call("chat_history", {}, "r1"),
                                        finish(silent=True, summary=GIST)], metadata=OWNER)
    assert not [c for c in trace["tool_calls"] if c.get("is_error")] and not trace.get("completion_refusals")
    assert usage.get("wake_silent") is True and text == ""
    live = sends(drained(bus))
    assert [e["text"] for e in live] == [SPOKE]
    if project is not None:
        assert {e["chat_id"] for e in live} == {int(project["chat_id"])}
    if surface == "bridge_chat_turn":
        assert {e["chat_id"] for e in live} == {BRIDGE_CHAT}
    pending, stored = emit(wake, text, usage, trace, bus=bus, metadata=OWNER, task=task)
    assert sends(pending) == [] and sends(drained(bus)) == [] and owed_rows(wake.root) == []
    assert stored["status"] == "completed" and stored["outcome_axes"]["execution"]["status"] == "ok"
    assert stored.get("wake_silent") is True and stored.get("owner_message_sent") is True
    assert stored.get("wake_summary") == GIST and stored["result"] == "" and not quiet_finish(stored)


def test_an_owner_root_with_only_a_deferred_send_finishes_visibly(wake):
    text, usage, trace, _ = wake.run([call("send_user_message", {"text": SPOKE}), finish(silent=True),
                                      finish("Ordinary answer.")], metadata=OWNER, live=False)
    assert getattr(wake.ctx, "_owner_reply_revision", None) is None and wake.ctx._owner_message_sent is True
    assert _refused(trace) and "wake_silent" not in usage and text == "Ordinary answer."


def test_a_live_send_that_is_not_text_does_not_admit_silence(wake):
    links = {"title": "A source for you", "links": [{"label": "Source", "url": "https://example.org/"}]}
    text, usage, trace, _ = wake.run([call("send_links", links), finish(silent=True), finish("Ordinary answer.")],
                                     metadata=OWNER)
    assert _refused(trace) and "wake_silent" not in usage and text == "Ordinary answer."


def test_a_hidden_session_root_that_sent_its_message_finishes_visibly(wake):
    """The hidden partition's reader is the caller: a silent finish would hand it an empty result."""
    wake.ctx.is_direct_chat, wake.ctx.current_chat_id = False, 0
    text, usage, trace, bus = wake.run([call("send_user_message", {"text": SPOKE}), finish(silent=True),
                                        finish("Ordinary answer.")], metadata=OWNER)
    assert getattr(wake.ctx, "_owner_reply_revision", None) is None, "a live text in the hidden record sets no mark"
    assert [e["chat_id"] for e in sends(drained(bus))] == [0]
    assert _refused(trace) and "wake_silent" not in usage and text == "Ordinary answer."


@pytest.mark.parametrize("extra,parent", [({"delegation_role": "subagent"}, None), ({}, "parent-task"),
                                          ({"root_task_id": "other-root"}, None)], ids=["delegated", "parent", "non-root"])
def test_a_child_that_spoke_live_still_answers_its_parent(wake, extra, parent):
    from ouroboros.tools.control_runtime import _finish_task, completion_request

    wake.ctx.is_direct_chat, wake.ctx.task_id, wake.ctx.parent_task_id = False, TASK_ID, parent
    wake.ctx.task_metadata, wake.ctx._owner_reply_revision = {**OWNER, **extra}, 0
    request, error = completion_request(wake.ctx, {"action": "finish", "silent": True})
    assert request is None and error.startswith("silent needs a finish that owes no one words")
    assert "completion_requested" in _finish_task(wake.ctx, action="finish", answer="Child answer.")


@pytest.mark.parametrize("contract", [{"review_answer": True}, {"answer_protocol": "final_answer_line"}],
                         ids=["review-of-the-answer", "answer-protocol"])
def test_a_root_whose_contract_owes_its_answer_finishes_visibly(wake, contract):
    from ouroboros.tools.control_runtime import completion_request

    wake.ctx.task_id, wake.ctx.task_metadata = TASK_ID, {**OWNER, "task_contract": dict(contract)}
    wake.ctx._owner_reply_revision = 0  # its live text already reached Main
    request, error = completion_request(wake.ctx, {"action": "finish", "silent": True})
    assert request is None and error.startswith("answer_owed_to_contract: ") and "give the answer in finish_task" in error
    wake.ctx.task_metadata = dict(OWNER)
    assert completion_request(wake.ctx, {"action": "finish", "silent": True})[0]["wake_silent"] is True


@pytest.mark.parametrize("contract", [{"review_answer": True}, {"answer_protocol": "final_answer_line"}])
def test_a_self_started_run_keeps_its_silence_under_an_answer_contract(wake, contract):
    """Today's cases keep exactly their behaviour: the contract refusal belongs to the joining case alone."""
    from ouroboros.tools.control_runtime import completion_request

    wake.ctx.task_id, wake.ctx.task_metadata = TASK_ID, {**WAKE, "task_contract": dict(contract)}
    assert completion_request(wake.ctx, {"action": "finish", "silent": True})[0]["wake_silent"] is True


def test_owner_words_after_the_live_answer_hold_silence_until_a_new_live_message(wake):
    wake.registry.override_handler("chat_history", lambda _ctx, **_kw: "read result")
    text, usage, trace, bus = wake.run([
        call("send_user_message", {"text": SPOKE}),
        wake.owner_writes("And the appendix?", call("chat_history", {}), "m2"),
        finish(silent=True),
        call("send_user_message", {"text": "The appendix is attached."}),
        finish(silent=True),
    ], metadata=OWNER)
    reasons = [row["reason"] for row in trace.get("completion_refusals") or []]
    assert len(reasons) == 1 and reasons[0].startswith("owner_reply_owed"), reasons
    assert usage.get("wake_silent") is True and len(wake.calls) == 5
    assert [e["text"] for e in sends(drained(bus))] == [SPOKE, "The appendix is attached."]


def test_the_late_phase_and_the_notice_read_true_for_a_run_that_spoke(wake):
    from ouroboros.task_finalization import build_sealed_final_package, sealed_final_prompt_section

    text, usage, trace, bus = wake.run([call("send_user_message", {"text": SPOKE}), finish(silent=True, summary=GIST)],
                                       metadata=OWNER)
    drained(bus)
    _degrade(trace)
    pending, stored = emit(wake, text, usage, trace, bus=bus, metadata=OWNER)
    [notice] = sends(pending)
    assert notice["terminal_origin"] == "host_notice"
    assert notice["text"].startswith("⚠️ This run sent a message earlier and then ended degraded (")
    assert "chose to finish without a message" not in notice["text"]
    package = build_sealed_final_package(stored, "")
    section = sealed_final_prompt_section(package)
    assert package["final_result_text"] == "" and package.get("owner_message_sent") is True
    assert "this run sent its own messages earlier; its silent finish sent none" in section
    assert "no model words were submitted" not in section and SPOKE not in section


def test_a_place_bound_root_in_its_local_room_is_not_admitted_by_the_spoken_case(wake):
    """The same transport-like chat counts as my human's for a run with no place binding, never for a place-bound one:
    a place's local room is the Ouroboros side of the place (``owner_delivery.lands_with_my_human``), so its live text
    there sets no reply mark and the spoken case does not admit its silence."""
    from ouroboros.tools.owner_delivery import lands_with_my_human

    frame = {"chat_id": BRIDGE_CHAT, "task_id": TASK_ID}
    wake.ctx.task_metadata = dict(OWNER)
    assert lands_with_my_human(wake.ctx, dict(frame)) is True
    place = {**OWNER, "presence": {"binding_id": "b1", "place_id": "place-1"}}
    wake.ctx.task_metadata = dict(place)
    assert lands_with_my_human(wake.ctx, dict(frame)) is False
    wake.ctx.is_direct_chat, wake.ctx.current_chat_id = False, BRIDGE_CHAT
    text, usage, trace, bus = wake.run([call("send_user_message", {"text": SPOKE}), finish(silent=True),
                                        finish("Ordinary answer.")], metadata=place)
    assert [e["chat_id"] for e in sends(drained(bus))] == [BRIDGE_CHAT]
    assert getattr(wake.ctx, "_owner_reply_revision", None) is None, "a place's local room answers no one there"
    assert _refused(trace) and "wake_silent" not in usage and text == "Ordinary answer."


def _steer_while_the_facts_hold(wake, monkeypatch, words):
    """My human writes while the one-shot pre-delivery facts hold a silent selection (Astra's reproduction)."""
    actual, steered = loop._maybe_inject_finalization_nudges, []

    def steer(*args, **kwargs):
        held = actual(*args, **kwargs)
        if held and words and not steered:
            steered.append(write_owner_message(wake.root, words, TASK_ID, msg_id="m3"))
        return held
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", steer)
    return steered


FOLLOW_UP = "The appendix is attached."


@pytest.mark.parametrize("who", ["owner_root_that_answered", "wake"])
@pytest.mark.parametrize("words", ["", "What about the appendix?"], ids=["no-words", "human-wrote"])
def test_prose_after_the_facts_inherits_silence_only_while_no_reply_is_owed(wake, monkeypatch, who, words):
    steered = _steer_while_the_facts_hold(wake, monkeypatch, words)
    opening = [call("send_user_message", {"text": SPOKE})] if who == "owner_root_that_answered" else []
    metadata = OWNER if who == "owner_root_that_answered" else WAKE
    text, usage, trace, bus = wake.run([*opening, call("write_file", {"path": "report.md", "content": "Report"}),
                                        finish(INTERNAL, silent=True), {"role": "assistant", "content": FOLLOW_UP},
                                        finish(FOLLOW_UP)], metadata=metadata)
    drained(bus)
    pending, stored = emit(wake, text, usage, trace, bus=bus, metadata=metadata)
    spoken = _spoken(wake, pending, bus)
    assert INTERNAL not in spoken, "bytes that were internal stay internal"
    if not words:
        assert usage.get("wake_silent") is True and FOLLOW_UP not in spoken
        return
    assert steered and words in str(wake.calls[-1]), "the human's words reached the round that answered them"
    assert "wake_silent" not in usage and text == FOLLOW_UP and stored["result"] == FOLLOW_UP
    assert FOLLOW_UP in spoken, "the answer to my human's later words is published"


# --- the reply mark is set only where my human reads (a relay answer stored in the hidden record answers no one) ----

def _hidden_relay(wake, monkeypatch, human_room):
    """A headless task in the hidden record tells this owner root; returns the relay id the root may answer."""
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control_relay import _tell_task
    from supervisor import queue as worker_queue
    from supervisor.message_bus import log_chat
    from supervisor.steering import _handle_steer_task
    from tests.test_owner_relay import context

    root = wake.root
    monkeypatch.setattr(worker_queue, "DRIVE_ROOT", root)
    row = log_chat("in", human_room, 7, "Please tell me what the report found.", client_message_id="owner-q",
                   drive_root=root)
    ref, _ = owner_row_source(row)
    metadata = {**OWNER, "origin_message_ref": ref}
    task = {"id": TASK_ID, "type": "task", "text": row["text"], "chat_id": human_room, "root_task_id": TASK_ID,
            "drive_root": str(root), "metadata": metadata, "_skip_post_task_synthesis": True}
    write_task_result(root, TASK_ID, "running", chat_id=human_room, root_task_id=TASK_ID, metadata=metadata,
                      origin_message_ref=ref)
    teller = context(root)
    teller.current_chat_id = 0
    write_task_result(root, teller.task_id, "running", chat_id=0, root_task_id=teller.task_id)
    sup = SimpleNamespace(DRIVE_ROOT=root, PENDING=[], RUNNING={TASK_ID: {"task": task}},
                          persist_queue_snapshot=lambda **_kw: None)
    emitted = []

    def dispatch(event):
        emitted.append(event)
        _handle_steer_task(event, sup)
    teller.event_queue = SimpleNamespace(put_nowait=dispatch)
    assert "Queued for" in _tell_task(teller, TASK_ID, "Please confirm the handoff to me.")
    wake.ctx.current_chat_id, wake.ctx.is_direct_chat = human_room, False
    return emitted[0]["relay_id"], metadata, task


@pytest.mark.parametrize("human_room", [1, BRIDGE_CHAT], ids=["main", "bridge"])
@pytest.mark.parametrize("also_spoke", [False, True], ids=["relay-answer-only", "then-its-own-conversation"])
def test_a_relay_answer_stored_in_the_hidden_record_answers_no_one_there(wake, monkeypatch, human_room, also_spoke):
    relay_id, metadata, task = _hidden_relay(wake, monkeypatch, human_room)
    own = [call("send_user_message", {"text": SPOKE}, "own")] if also_spoke else []
    text, usage, trace, bus = wake.run([
        call("send_user_message", {"text": "Handoff confirmed for the headless caller.", "reply_to_relay": relay_id}),
        *own, finish(silent=True), finish("Here are the findings you asked for."),
    ], metadata=metadata, messages=[{"role": "user", "content": task["text"]}])
    live = sends(drained(bus))
    assert [e["chat_id"] for e in live if e.get("system_type") == "relay_reply"] == [0]
    if also_spoke:
        assert usage.get("wake_silent") is True and text == "", "its own live message reached its human"
        return
    assert getattr(wake.ctx, "_owner_reply_revision", None) is None
    assert _refused(trace) and "wake_silent" not in usage and text == "Here are the findings you asked for."


@pytest.mark.parametrize("room", ["project", "bridge"])
def test_a_main_notice_answers_its_human_from_a_project_room_or_a_bridge_chat(wake, room):
    metadata = dict(OWNER)
    if room == "project":
        _project_root(wake)
    else:  # an owner turn from the bridge carries the door's stamp, which lets it address Main
        from ouroboros.owner_relay import owner_row_source
        from supervisor.message_bus import log_chat

        row = log_chat("in", BRIDGE_CHAT, 7, "What did the report find?", client_message_id="owner-b",
                       drive_root=wake.root)
        metadata["origin_message_ref"] = owner_row_source(row)[0]
        wake.ctx.is_direct_chat, wake.ctx.current_chat_id = False, BRIDGE_CHAT
    text, usage, trace, bus = wake.run([call("send_user_message", {"text": SPOKE, "destination": "main"}),
                                        finish(silent=True), finish("Ordinary answer.")], metadata=metadata)
    assert [e["chat_id"] for e in sends(drained(bus))] == [1]
    assert not trace.get("completion_refusals") and usage.get("wake_silent") is True and text == ""


@pytest.mark.parametrize("chat", ["0", "not-a-chat", -1001, None, True, 1.0, 1 << 40],
                         ids=["string-zero", "not-a-chat", "peer", "unknown", "bool", "float-main", "place-room"])
def test_only_a_room_number_my_human_reads_counts(wake, chat):
    from ouroboros.tools.owner_delivery import lands_with_my_human

    wake.ctx.task_id, wake.ctx.task_metadata = TASK_ID, dict(OWNER)
    assert lands_with_my_human(wake.ctx, {"chat_id": BRIDGE_CHAT, "task_id": TASK_ID}) is True
    assert lands_with_my_human(wake.ctx, {"chat_id": 1, "task_id": TASK_ID}) is True
    assert lands_with_my_human(wake.ctx, {"chat_id": chat, "task_id": TASK_ID}) is False, "only a room number counts"


@pytest.mark.parametrize("room,owed", [(0, True), (1, False)], ids=["hidden-record", "main"])
def test_a_reply_discharges_the_owed_reply_only_where_my_human_reads_it(wake, room, owed):
    from ouroboros.loop_messages import _record_owner_directive, owner_reply_owed
    from ouroboros.tools.owner_delivery import deliver_owner_event, stamp_lineage

    ctx = wake.ctx
    ctx.task_id, ctx.task_metadata, ctx.messages, ctx.event_queue = TASK_ID, dict(OWNER), [], queue.Queue()
    ctx._owner_directives, ctx._owner_reply_revision = [], None
    _record_owner_directive(ctx, source="owner_mailbox", content="And the appendix?", msg_id="m1")
    assert owner_reply_owed(ctx)
    frame = stamp_lineage(ctx, {"type": "send_message", "chat_id": room, "text": "Attached.", "is_progress": False,
                                "system_type": "proactive_message"})
    assert deliver_owner_event(ctx, frame) == "live"
    assert owner_reply_owed(ctx) is owed


def test_a_place_bound_root_after_a_private_main_contact_keeps_the_base_behaviour(wake):
    """A retained legacy binding whose place store is unreadable has no carrier; its private notice reaches Main and
    advances the mark, yet the spoken case is for a run with no place binding: its silence is refused as on the base."""
    from ouroboros.loop_messages import _record_owner_directive
    from ouroboros.place_reply import carrier_now
    from ouroboros.places import conversation_chat_id, places_path
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.control_runtime import _send_user_message, completion_request

    ctx = wake.ctx
    meta = {"presence": {"binding_id": "legacy-binding", "transport_skill": "connector",
                         "event": {"source_event_id": "event-1", "conversation_key": "local:55",
                                   "conversation_id": "55"}}}
    chat = conversation_chat_id("local:55")
    ctx.task_id, ctx.task_metadata, ctx.task_contract = TASK_ID, meta, {}
    places_path(wake.root).parent.mkdir(parents=True, exist_ok=True)
    places_path(wake.root).write_bytes(b"{")
    ctx.current_chat_id, ctx.is_direct_chat, ctx.messages, ctx.event_queue = chat, False, [], queue.Queue()
    ctx._owner_directives, ctx._owner_reply_revision = [], None
    write_task_result(wake.root, TASK_ID, "running", chat_id=chat, root_task_id=TASK_ID, metadata=meta,
                      task_contract=ctx.task_contract)
    assert not carrier_now(ctx)
    _record_owner_directive(ctx, source="owner_mailbox", content="Can you update me?", msg_id="mail1")
    assert "accepted" in _send_user_message(ctx, SPOKE, destination="main", request_id="update")
    assert [e["chat_id"] for e in sends(drained(ctx.event_queue))] == [1]
    assert ctx._owner_reply_revision is not None, "the private notice reached Main"
    request, error = completion_request(ctx, {"action": "finish", "silent": True})
    assert request is None and error.startswith("silent needs a finish that owes no one words")
