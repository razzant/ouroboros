"""A final answer names its own attempt (``task_attempt``) on its owner's frame and its history row, so a Standard
retry confirmed after Done marks that answer alone, live and on a cold read; a fresh direct turn's mark is its
physical attempt 0 (its queue's 1 never) at every seam that hears it.

The real sender (``events_chat_delivery``), ``LocalChatBridge``, dialogue store, outbox and history endpoint, with
synthetic words, attempts and stores; no provider. An answer saved before answers named their attempt (``_answered``
naming none) takes no mark by its task id; a control reads it without that guard and reproduces the lent mark.

The mark's lifetime: one host fact on the work's canonical row (``terminal_projection.STANDARD_RETRY_FIELD``), kept
through a first direct turn's Pause and Resume to its ending, a late proof of that first launch included, and inherited
by no other attempt or work. No queue row copies it: ``/api/state`` reads it from the census's own stored document for
the attempt its queue actor runs (``gateway.state._own_attempt``). A pooled worker's late proof marks an ended row
itself; the host's handler of its frame repaints that card once.
"""

from __future__ import annotations

import asyncio
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros.lead_fact import STANDARD_RETRY_KEY
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import execution_owner_record
from ouroboros.terminal_projection import STANDARD_RETRY_FIELD, keep_standard_retry, mark_standard_retry
from ouroboros.utils import utc_now_iso
from supervisor import events_chat_delivery as sender
from supervisor import message_bus as bus
from supervisor import terminal_delivery as td
from tests._cancel_intents_shared import local_answer_host
from tests._store_shared import seed_result


def _host(root, patch):
    """The native sender over a disposable root, and what the owner's socket, CHAT_OUTBOUND and an A2A subscriber get."""
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "logs" / "progress.jsonl").touch()
    host, frames = local_answer_host(root, patch)
    bridge = bus.get_bridge()
    patch.setattr(bus, "_BRIDGE", bridge)  # ``try_get_bridge``: where a late mark's ``task_outcome_updated`` goes
    outbound, heard = [], []
    patch.setattr(bus, "publish_event", lambda topic, event: outbound.append((topic, dict(event))))
    bridge.subscribe_response(1, heard.append)
    return SimpleNamespace(root=root, host=host, bridge=bridge, frames=frames, outbound=outbound, heard=heard)


def _task(root, tid, attempt):
    """A fresh direct turn (no ``_attempt``: its queue says 1, its owner 0) or a pooled attempt of that ordinal."""
    if attempt == 0:
        return {"id": tid, "chat_id": 1, "_is_direct_chat": True,
                "_execution_owner": execution_owner_record(root, {"id": tid}, "direct")}
    return {"id": tid, "chat_id": 1, "_attempt": attempt,
            "_execution_owner": execution_owner_record(root, {"id": tid, "_attempt": attempt}, "pooled")}


def _final(root, tid, attempt, text, *, marked=False):
    """The final frame ``agent_task_pipeline`` owes for this attempt, and the result that attempt then stores."""
    from ouroboros.task_finalization import (
        OWED_REGISTERED,
        model_execution_projection,
        prepare_terminal_send_event,
        register_final_answer_owed,
        stamp_root_final_phase,
    )
    from ouroboros.terminal_time import source_task_attempt

    task = _task(root, tid, attempt)
    usage = {"_task_attempt": task.get("_attempt"),  # loop.py's: a fresh direct turn's is None
             "llm_call_refs": [{"usable_solve_response": True, "llm_call_id": f"{tid}-{attempt}", "model": "fixture"}],
             **({STANDARD_RETRY_KEY: attempt} if marked else {})}  # its solve send heard its own answered retry
    own = source_task_attempt(task)
    assert own == attempt
    event = {"type": "send_message", "chat_id": 1, "text": text, "log_text": text, "format": "markdown",
             "task_id": tid, "ts": utc_now_iso(), "task_attempt": own}
    event = prepare_terminal_send_event(root, task, text, usage, event, presence=False, custody_audit={})
    event["reply_attempt"] = attempt  # ``delivery_facts.author_of``: who wrote these bytes, a host-only fact
    stamp_root_final_phase(event, task, post_task_open=False, terminal_status="completed")
    assert register_final_answer_owed(task, event, env_drive_root=root) == OWED_REGISTERED
    result = {"chat_id": 1, "status": "completed", "result": text, "task_attempt": own,
              "execution_owner": task["_execution_owner"], "_is_direct_chat": bool(task.get("_is_direct_chat")),
              "model_execution": model_execution_projection(usage, standard_attempt=own)}
    return event, result


def _deliver(h, event, result):
    """Answer first, then the result its attempt stores (``agent_task_pipeline``)."""
    assert sender._handle_send_message(event, h.host)
    seed_result(h.root, event["task_id"], result)


def _answers(frames, tid):
    return [frame for frame in frames if frame.get("type") == "chat" and frame.get("task_id") == tid
            and frame.get("role") == "assistant" and not frame.get("is_progress") and not frame.get("system_type")]


def _repaints(frames, tid):
    return [frame["data"] for frame in frames if frame.get("type") == "log"
            and (frame.get("data") or {}).get("type") == "task_outcome_updated" and frame["data"].get("task_id") == tid]


def _cold(root, tid, **query):
    """The answer rows of ``tid`` a fresh ``GET /api/chat/history`` returns."""
    from ouroboros.gateway.history import make_chat_history_endpoint

    response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params=query)))
    assert response.status_code == 200
    rows = [row for row in json.loads(response.body.decode("utf-8"))["messages"] if row.get("task_id") == tid
            and row.get("role") == "assistant" and not row.get("is_progress") and not row.get("system_type")]
    return sorted(rows, key=lambda row: row["ts"])


def _marked(row):
    return (row.get("model_execution") or {}).get("standard_retry") is True


def _fact(root, tid):
    """The work's one stored fact and whether its row's ending says it: ``(attempt, said)``."""
    row = load_task_result(root, tid) or {}
    return row.get(STANDARD_RETRY_FIELD), _marked(row)


def _repainted(monkeypatch):
    """The cards ``mark_standard_retry`` repaints (``task_outcome_updated``), as ``(task, attempt)``."""
    from ouroboros import terminal_projection

    seen = []
    monkeypatch.setattr(terminal_projection, "_refresh_card", lambda _root, row, attempt: seen.append((row["task_id"], attempt)))
    return seen


def _running(root, tid, attempt, owner):
    """The running row of this attempt as its host stamped it (``execution_owner``)."""
    write_task_result(root, tid, "running", chat_id=1, task_attempt=attempt, execution_owner=owner)


@pytest.mark.parametrize("old, guarded", [(False, True), (True, True), (True, False)],
                         ids=["answers-name-their-attempt", "an-answer-saved-before-names-none", "control-lent-by-task-id"])
def test_a_standard_retry_confirmed_after_done_marks_that_attempts_answer_alone(tmp_path, old, guarded):
    """Attempt 0 (a fresh direct turn) and attempt 1 of one work answered, a neighbouring work too; then attempt 1's
    answered Standard retry is confirmed after Done. Only attempt 1's answer is marked, live and on every cold read.
    Attempt 0's answer saved as before answers named their attempt (``old``) takes no mark by its task id; the control
    reads it without that guard (``answer_ending``) and reproduces the lent mark."""
    with pytest.MonkeyPatch.context() as patch:
        h = _host(tmp_path, patch)
        if not guarded:
            patch.setattr("ouroboros.gateway.history.answer_ending", lambda _row, truth: truth)
        texts = {("work", 0): "The first attempt's answer.", ("unrelated", 0): "Another work's answer.",
                 ("work", 1): "The second attempt's answer."}
        answered = sender._answered
        for (tid, attempt), text in texts.items():  # the old one's frame and row as its producer wrote them: unnamed
            patch.setattr(sender, "_answered", (lambda _evt: {}) if old and (tid, attempt) == ("work", 0) else answered)
            _deliver(h, *_final(tmp_path, tid, attempt, text))
        assert not [row for tid in ("work", "unrelated") for row in _cold(tmp_path, tid) if _marked(row)]
        mark_standard_retry(tmp_path, "work", 1)  # its provider's answer to the host's Standard resend, after Done
        first, second = _cold(tmp_path, "work")
        [neighbour] = _cold(tmp_path, "unrelated")
        assert (first["text"], second["text"]) == (texts["work", 0], texts["work", 1])
        exact = [row for row in _cold(tmp_path, "work", around=first["row_address"]) if row["text"] == texts["work", 0]]
        [late] = _repaints(h.frames, "work")

    assert (late["task_attempt"], late["current_outcome"]["task_attempt"]) == (1, 1)
    assert late["current_outcome"]["model_execution"] == {"standard_retry": True} and not _repaints(h.frames, "unrelated")
    own = None if old else 0
    assert [frame.get("task_attempt") for frame in _answers(h.frames, "work")] == [own, 1]
    assert [frame["task_attempt"] for frame in _answers(h.frames, "unrelated")] == [0]
    assert [(row.get("task_attempt"), _marked(row)) for row in (first, *exact, second, neighbour)] == [
        (own, not guarded), (own, not guarded), (1, True), (0, False)]  # unguarded: the unnamed answer's lent mark
    # The attempt and the author's attempt stay the owner's: no outbound event or A2A callback carries either.
    assert not [frame for frame in h.frames if "reply_attempt" in frame]
    published = [event for topic, event in h.outbound if topic == bus.CHAT_OUTBOUND]
    assert len(published) == 3 and not [event for event in published if {"task_attempt", "reply_attempt"} & set(event)]
    assert h.heard == list(texts.values())


@pytest.mark.parametrize("when", ["at_send", "after_done"])
def test_a_fresh_direct_answer_is_attempt_zero_and_shows_its_own_mark_while_its_work_ends_there(tmp_path, when):
    """A fresh direct turn's mark known when it answers (its frame and stored ending carry it) and one confirmed after
    Done (its repaint names attempt 0) read the same on a cold read. A second final under one id is no product state
    (a registered answer is never generated again); forced here, the first answer's mark has no carrier of its own: its
    row stores no ``model_execution`` and its result is the later attempt's. It is then not shown, nor lent to the
    other answer, and a late word for attempt 0 finds nowhere."""
    with pytest.MonkeyPatch.context() as patch:
        h = _host(tmp_path, patch)
        _deliver(h, *_final(tmp_path, "turn", 0, "The fresh turn's answer.", marked=when == "at_send"))
        [frame] = _answers(h.frames, "turn")
        assert frame["task_attempt"] == 0 and _marked(frame) is (when == "at_send")
        [event] = [event for _topic, event in h.outbound if event.get("task_id") == "turn"]
        assert "standard_retry" not in event["model_execution"] and "task_attempt" not in event  # the owner's alone
        if when == "after_done":
            mark_standard_retry(tmp_path, "turn", 0)
            [late] = _repaints(h.frames, "turn")
            assert (late["task_attempt"], late["current_outcome"]["task_attempt"]) == (0, 0)
            assert late["current_outcome"]["model_execution"] == {"standard_retry": True}
        assert len(_repaints(h.frames, "turn")) == (when == "after_done")
        [row] = _cold(tmp_path, "turn")
        assert row["task_attempt"] == 0 and _marked(row)

        _deliver(h, *_final(tmp_path, "turn", 1, "Its next attempt's answer."))
        first, second = _cold(tmp_path, "turn")
        assert [(row["task_attempt"], _marked(row)) for row in (first, second)] == [(0, False), (1, False)]
        repainted = len(_repaints(h.frames, "turn"))
        assert not _marked(mark_standard_retry(tmp_path, "turn", 0)) and len(_repaints(h.frames, "turn")) == repainted


@pytest.mark.parametrize("compatible", [True, False], ids=["same-delivery-matches", "control-attempt-compared"])
def test_a_replay_of_a_send_stored_before_answers_named_their_attempt_keeps_its_one_row(tmp_path, compatible):
    """A final whose row was written before this change and whose transport then failed is replayed by the new sender:
    its delivery's row answers as stored (its unknown attempt is not written) and its frame names what its row keeps.
    The match is that same delivery's alone: other rows, and rows naming two attempts, never merge. The control
    compares the answer's attempt too and stores the replay as a second row."""
    from ouroboros import dialogue_store

    with pytest.MonkeyPatch.context() as patch:
        h = _host(tmp_path, patch)
        if not compatible:
            unstamped = dialogue_store._unstamped
            patch.setattr(dialogue_store, "_unstamped",
                          lambda row, *also: unstamped(row, *(key for key in also if key != "task_attempt")))
        event, result = _final(tmp_path, "work", 0, "Stored before the upgrade.")
        with pytest.MonkeyPatch.context() as before:
            before.setattr(sender, "_answered", lambda _evt: {})  # the old producer named no answer's attempt
            before.setattr(h.bridge, "send_message", lambda *_a, **_k: (False, "offline"))  # its row stored, its send lost
            sender._handle_send_message(event, h.host)
        [stored] = _cold(tmp_path, "work")
        assert "task_attempt" not in stored and not _answers(h.frames, "work")
        assert td.terminal_answer_receipts(tmp_path, "work")["state"] != "delivered"
        patch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)
        assert event["delivery_id"] in td.replay_pending_deliveries(tmp_path, event_queue=h.host.EVENT_Q)
        seed_result(tmp_path, "work", result)
        [frame] = _answers(h.frames, "work")
        if not compatible:
            assert [row.get("task_attempt") for row in _cold(tmp_path, "work")] == [None, 0] == [None, frame["task_attempt"]]
            return
        [row] = _cold(tmp_path, "work")
        assert row["row_address"] == stored["row_address"] and "task_attempt" not in row
        assert "task_attempt" not in frame and frame["row_address"] == row["row_address"]
        assert td.terminal_answer_receipts(tmp_path, "work")["state"] == "delivered"

        ts = utc_now_iso()
        for attempt in (0, 1):  # one delivery's words from two attempts: two rows
            bus.send_with_budget(1, "Same words.", task_id="other", ts=ts, require_write=True, task_attempt=attempt,
                                 progress_meta={"delivery_id": "final:other:same", "task_terminal_status": "completed"})
        assert [row.get("task_attempt") for row in _cold(tmp_path, "other")] == [0, 1]
        for attempt in (None, 0):  # no delivery: an unnumbered row and a numbered one stay two rows
            bus.send_with_budget(1, "Plain words.", task_id="plain", ts=ts, require_write=True, task_attempt=attempt,
                                 progress_meta={"task_terminal_status": "completed"})
        assert [row.get("task_attempt") for row in _cold(tmp_path, "plain")] == [None, 0]
        child, own = {"delegation_role": "subagent"}, {"terminal_origin": "model_final"}
        for tid, sends, kept in (
            ("kid", (child, {**child, **own}), [None]),  # a child's report stored before reports named their author: one row
            ("two", ({**child, **own}, {**child, "terminal_origin": "host_notice"}), ["model_final", "host_notice"]),  # two authors
            ("root", ({}, own), [None, "model_final"]),  # no child's: the mark is compared like any other content
        ):
            for meta in sends:
                bus.send_with_budget(1, "Found it.", task_id=tid, ts=ts, require_write=True, task_attempt=1,
                                     progress_meta={"delivery_id": f"final:{tid}:own", **meta})
            assert [(row.get("terminal_origin"), row.get("delivery_id")) for row in _cold(tmp_path, tid)] == [
                (origin, f"final:{tid}:own" if origin else None) for origin in kept], tid
            # Each send's frame names the author its row keeps: the replay that found a child's old row names none.
            assert [frame.get("terminal_origin") for frame in _answers(h.frames, tid)] == (kept * 2)[:2], tid
        # The result that names the author revises that old row's ending on a reload, never who wrote its words.
        seed_result(tmp_path, "kid", {"status": "completed", "chat_id": 1, **child, "parent_task_id": "root-9",
                                      "root_task_id": "root-9", "result": "Found it.", "task_attempt": 1, **own})
        [row] = _cold(tmp_path, "kid")
        assert (row["task_attempt"], row["task_terminal_status"], row["outcome_final"]) == (1, "completed", True)
        assert not {"terminal_origin", "delivery_id"} & row.keys()


def test_a_fresh_direct_turns_solve_send_marks_its_physical_zero(tmp_path, monkeypatch):
    """Its ``ToolContext`` keeps no ``_attempt`` and its model wait the queue's 1; its owner names 0."""
    from ouroboros import llm_observability, loop_llm_call, model_wait
    from ouroboros.transport_custody import note_standard_retry_answer

    class Solve:
        def chat(self, **_kwargs):
            note_standard_retry_answer()  # its provider answered the host's Standard resend inside this send
            return {"content": "done", "tool_calls": []}, {"response_finish_reason": "stop"}

    owner = execution_owner_record(tmp_path, {"id": "turn"}, "direct")
    context = SimpleNamespace(task_id="turn", task_attempt=None, task_metadata={"_execution_owner": owner})
    assert llm_observability.work_attempt(context, "turn") == 0 and llm_observability.work_attempt(context, "other") is None
    (tmp_path / "logs").mkdir()

    def solve(**patched):
        for name, value in patched.items():
            monkeypatch.setattr(loop_llm_call, name, value)
        events, usage = queue.Queue(), {}
        token = model_wait._CURRENT.set(SimpleNamespace(task_id="turn", attempt=1, tool_context=context))
        try:
            loop_llm_call.call_llm_with_retry(Solve(), [{"role": "user", "content": "check"}], "fixture/model", None,
                                              "medium", 1, tmp_path / "logs", "turn", 1, events, usage)
        finally:
            model_wait._CURRENT.reset(token)
        return usage.get(STANDARD_RETRY_KEY), [frame for frame in list(events.queue)
                                               if frame.get("type") == "processing_standard_retry"]

    assert solve() == (0, [{"type": "processing_standard_retry", "task_id": "turn", "task_attempt": 0}])
    assert solve(work_attempt=lambda *_a: None) == (None, [])  # control: the loop's unset attempt alone marks nothing


def test_a_fresh_direct_turns_ending_and_its_card_keep_its_zero(tmp_path):
    """Its stored ending, its answer's frame, the host's store and ``task_done`` read the mark as attempt 0."""
    from ouroboros.task_finalization import model_execution_projection, prepare_terminal_send_event
    from supervisor.events_budget import _handle_processing_standard_retry as heard

    task = {**_task(tmp_path, "turn", 0), "type": "task", "metadata": {}}
    usage = {"_task_attempt": None, STANDARD_RETRY_KEY: 0}
    assert model_execution_projection(usage, standard_attempt=0) == {**model_execution_projection(
        {**usage, "_task_attempt": 0}), "standard_retry": True}
    assert model_execution_projection(usage) is None  # control: the loop's unset attempt claims no mark
    sent = prepare_terminal_send_event(tmp_path, task, "hi", dict(usage), {"type": "send_message"}, presence=False,
                                       custody_audit={})
    assert sent["progress_meta"]["model_execution"]["standard_retry"] is True

    live = {"task": task, "attempt": 1}  # ``conversation_lane.admit_turn``: its queue's 1, its owner's 0
    host = SimpleNamespace(RUNNING={"turn": live}, PENDING=[], DRIVE_ROOT=tmp_path)
    write_task_result(tmp_path, "turn", "running", root_task_id="turn", task_attempt=0,
                      execution_owner=task["_execution_owner"])
    heard({"type": "processing_standard_retry", "task_id": "turn", "task_attempt": 1}, host)
    assert _fact(tmp_path, "turn") == (None, False)  # its queue's 1 is not its own
    heard({"type": "processing_standard_retry", "task_id": "turn", "task_attempt": 0}, host)
    assert _fact(tmp_path, "turn") == (0, False) and set(task) == set(_task(tmp_path, "turn", 0)) | {"type", "metadata"}

    from ouroboros.headless import prepare_terminal_task_files
    from supervisor.events import _handle_task_done
    from tests._task_done_host import task_done_host

    pushed = []
    ctx = task_done_host(tmp_path, [], pushed)
    ctx.RUNNING["turn"] = live
    write_task_result(tmp_path, "turn", "completed", result="done", chat_id=1, task_attempt=0,
                      execution_owner=task["_execution_owner"], model_execution={"source": "usable_solve_response"})
    assert not prepare_terminal_task_files(tmp_path, task)["error"]
    _handle_task_done({"type": "task_done", "task_id": "turn", "task_type": "task", "worker_id": 0, "chat_id": 1,
                       "ts": utc_now_iso(), "_files_prepared_attempt": 1}, ctx)
    [done] = [frame for frame in pushed if frame.get("type") == "task_done"]
    assert done["model_execution"] == {"source": "usable_solve_response", "standard_retry": True}
    assert load_task_result(tmp_path, "turn")["model_execution"]["standard_retry"] is True


@pytest.mark.parametrize("proof", ["before_pause", "after_resume"])
@pytest.mark.parametrize("ending", ["completed", "failed", "cancelled"])
def test_a_first_direct_turns_fact_goes_on_through_its_pause_and_resume_to_its_ending(tmp_path, monkeypatch, ending,
                                                                                      proof):
    """Its worker's proof at physical 0 is the work's one fact; no other writer can set it, a Pause keeps it, the
    Resume that hands the same work on as 1 (its queue's own number, ``first_launch_continued``) carries it, and the
    write that ends attempt 1 (a reply, a Stop, a final failure) says it in that ending without a repaint of its own:
    its terminal event paints it. Its first sender's proof heard only after that Resume (paused after sending Standard,
    resumed before the answer: ``_usage_wait``) belongs to the attempt the launch was handed on to. A late word for 0
    and the host's repeated one change nothing once it is said."""
    repaints = _repainted(monkeypatch)
    _running(tmp_path, "turn", 0, execution_owner_record(tmp_path, {"id": "turn"}, "direct"))
    write_task_result(tmp_path, "turn", "running", **{STANDARD_RETRY_FIELD: 0})  # only its mark writes it
    assert _fact(tmp_path, "turn") == (None, False)
    if proof == "before_pause":
        assert mark_standard_retry(tmp_path, "turn", 0, by_frame=True)[STANDARD_RETRY_FIELD] == 0
    write_task_result(tmp_path, "turn", "scheduled", result="Paused.")
    assert _fact(tmp_path, "turn") == ((0, False) if proof == "before_pause" else (None, False))
    _running(tmp_path, "turn", 1, execution_owner_record(tmp_path, {"id": "turn", "_attempt": 1}, "direct"))
    if proof == "after_resume":
        assert _fact(tmp_path, "turn") == (None, False)
        assert mark_standard_retry(tmp_path, "turn", 0, by_frame=True)[STANDARD_RETRY_FIELD] == 1
    assert _fact(tmp_path, "turn") == (1, False)
    write_task_result(tmp_path, "turn", ending, result="Ended.", task_attempt=1,
                      **({"_cancel_observed": True} if ending == "cancelled" else {}))
    assert _fact(tmp_path, "turn") == (1, True)
    ended = load_task_result(tmp_path, "turn")
    mark_standard_retry(tmp_path, "turn", 0)
    mark_standard_retry(tmp_path, "turn", 1)
    assert load_task_result(tmp_path, "turn") == ended and not repaints


@pytest.mark.parametrize("case", ["crash_retry", "pooled_zero", "settled_zero", "continue"])
def test_no_other_attempt_or_work_inherits_the_fact(tmp_path, monkeypatch, case):
    """Only the first direct launch's exact pause transition goes on: a crash retry is attempt 2
    (``task_admission._working_attempt_refusal``), a pooled owner's 0 going on as 1 is no first direct launch, a
    settled 0 hands nothing on, and a Continue is another task."""
    repaints = _repainted(monkeypatch)
    kind = "pooled" if case == "pooled_zero" else "direct"
    _running(tmp_path, "turn", 0, execution_owner_record(tmp_path, {"id": "turn"}, kind))
    if case in ("crash_retry", "pooled_zero"):  # a proof of 0 heard only after the new attempt's write lends nothing
        late = tmp_path / "late"
        attempt = 2 if case == "crash_retry" else 1
        _running(late, "turn", 0, execution_owner_record(late, {"id": "turn"}, kind))
        _running(late, "turn", attempt, execution_owner_record(late, {"id": "turn", "_attempt": attempt}, kind))
        assert STANDARD_RETRY_FIELD not in mark_standard_retry(late, "turn", 0, by_frame=True)
    assert mark_standard_retry(tmp_path, "turn", 0, by_frame=True)[STANDARD_RETRY_FIELD] == 0
    if case == "settled_zero":
        write_task_result(tmp_path, "turn", "completed", result="Ended.", task_attempt=0)
        assert _fact(tmp_path, "turn") == (0, True)
        later = execution_owner_record(tmp_path, {"id": "turn", "_attempt": 1}, "direct")
        fields = keep_standard_retry(load_task_result(tmp_path, "turn"), {
            "task_attempt": 1, "execution_owner": later, STANDARD_RETRY_FIELD: 1}, status="completed", task_id="turn")
        assert STANDARD_RETRY_FIELD not in fields and "model_execution" not in fields
    elif case == "continue":
        _running(tmp_path, "turn-next", 0, execution_owner_record(tmp_path, {"id": "turn-next"}, "direct"))
        write_task_result(tmp_path, "turn-next", "completed", result="Its own answer.", task_attempt=0)
        assert _fact(tmp_path, "turn-next") == (None, False) and _fact(tmp_path, "turn") == (0, False)
    else:
        attempt = 2 if case == "crash_retry" else 1
        if case == "crash_retry":
            write_task_result(tmp_path, "turn", "interrupted", result="Its worker died.")
        _running(tmp_path, "turn", attempt, execution_owner_record(tmp_path, {"id": "turn", "_attempt": attempt}, kind))
        write_task_result(tmp_path, "turn", "completed", result="Ended.", task_attempt=attempt)
        assert _fact(tmp_path, "turn") == (0, False)  # attempt 0's fact stays its own; this ending says nothing
    assert not repaints


def test_a_forked_childs_fact_lives_in_its_canonical_store_alone(tmp_path, monkeypatch):
    """A forked child runs in its own execution store while its host stamped its canonical one (``budget_drive_root``,
    ``execution_owner.data_root``): only that store takes the fact, its worker's marker and the host's handler write
    there, and a row in another store stays as it is. The control handler without that root finds no row of it."""
    from ouroboros.llm_observability import standard_retry_marker
    from supervisor.events_budget import _handle_processing_standard_retry as heard

    _repainted(monkeypatch)
    canonical, fork, host_root = (tmp_path / name for name in ("canonical", "fork", "host"))
    for root in (canonical, fork, host_root):
        root.mkdir()
    child = {**_task(canonical, "child", 1), "budget_drive_root": str(canonical), "drive_root": str(fork)}
    other = {**_task(canonical, "other", 1), "drive_root": str(fork)}  # control: its canonical root lost
    for tid, task in (("child", child), ("other", other)):
        for root in (canonical, fork):  # the execution store keeps a copy naming the canonical owner
            _running(root, tid, 1, task["_execution_owner"])
    assert STANDARD_RETRY_FIELD not in mark_standard_retry(fork, "child", 1)
    events, usage = queue.Queue(), {}
    standard_retry_marker(usage, events, "child", 1, drive_root=fork)()  # a worker reading the wrong store
    assert _fact(fork, "child") == _fact(canonical, "child") == (None, False) and usage[STANDARD_RETRY_KEY] == 1
    host = SimpleNamespace(RUNNING={tid: {"task": task, "attempt": 1} for tid, task in (("child", child), ("other", other))},
                           PENDING=[], DRIVE_ROOT=host_root)
    for frame in list(events.queue) + [{"type": "processing_standard_retry", "task_id": "other", "task_attempt": 1}]:
        heard(frame, host)
    assert (_fact(canonical, "child"), _fact(fork, "child"), _fact(canonical, "other")) == ((1, False), (None, False),
                                                                                          (None, False))


def test_the_hosts_handler_stores_only_its_attempts_fact(tmp_path, monkeypatch):
    """No row, a store that refuses and another attempt's frame store nothing; a frame heard after its attempt parked
    stores it for that parked attempt (a first direct turn's queue 1 is its 0); a repeated frame writes and repaints
    nothing, and no queue row is touched."""
    from ouroboros import task_store
    from supervisor.events_budget import _handle_processing_standard_retry as heard

    repaints = _repainted(monkeypatch)
    running = _task(tmp_path, "work", 1)
    parked = {**_task(tmp_path, "turn", 0), "_attempt": 1}  # parked by its exact pause, not resumed yet
    host = SimpleNamespace(RUNNING={"work": {"task": running, "attempt": 1}}, PENDING=[parked], DRIVE_ROOT=tmp_path)

    def frame(tid, attempt):
        heard({"type": "processing_standard_retry", "task_id": tid, "task_attempt": attempt}, host)

    copies = (dict(running), dict(parked))
    frame("work", 1)
    assert _fact(tmp_path, "work") == (None, False)  # no row of it yet
    _running(tmp_path, "work", 1, running["_execution_owner"])
    _running(tmp_path, "turn", 0, parked["_execution_owner"])
    with monkeypatch.context() as refusing:
        def refuse(*_args, **_kwargs):
            raise OSError("store unavailable")
        refusing.setattr(task_store, "patch_document", refuse)
        frame("work", 1)
    frame("work", 2)
    assert _fact(tmp_path, "work") == (None, False)
    frame("work", 1)
    frame("turn", 0)
    assert (running, parked) == copies
    assert (_fact(tmp_path, "work"), _fact(tmp_path, "turn")) == ((1, False), (0, False))
    kept = load_task_result(tmp_path, "work")
    frame("work", 1)
    assert load_task_result(tmp_path, "work") == kept and not repaints


@pytest.mark.parametrize("owed", [True, False], ids=["frame-owes-the-repaint", "control-worker-repaints-in-place"])
def test_a_pooled_workers_late_mark_outlives_its_frame_and_its_frame_repaints_the_card_once(tmp_path, owed):
    """A pooled worker holds no owner's bridge (``message_bus.try_get_bridge`` is process-local: None there). Its late
    proof marks the ended row itself, so a frame lost to a hard Stop or a Restart loses no fact: a cold read says it.
    Its frame, when it arrives, gets that card repainted once on the owner's socket alone; the same frame again,
    another attempt's frame and one after a silent mark (``repaint=False``: its terminal event paints it) repaint
    nothing. A host storing an ending itself (its worker could not) repaints it at once. The control's worker repaints
    where it is, as a host would: without a bridge that repaint is lost and its frame's host owes none."""
    from ouroboros import terminal_projection
    from ouroboros.llm_observability import standard_retry_marker
    from supervisor.events_budget import _handle_processing_standard_retry as heard

    expected = {"late": [1] if owed else [], "lost": [], "unstored": [1], "folded": []}
    with pytest.MonkeyPatch.context() as patch:
        h = _host(tmp_path, patch)
        for tid in expected:
            owner = execution_owner_record(tmp_path, {"id": tid, "_attempt": 1}, "pooled")
            write_task_result(tmp_path, tid, "completed", result="Done.", chat_id=1, task_attempt=1,
                              execution_owner=owner)
        if not owed:
            real = terminal_projection.mark_standard_retry
            patch.setattr(terminal_projection, "mark_standard_retry", lambda *a, by_frame=False, **k: real(*a, **k))
        patch.setattr(bus, "_BRIDGE", None)  # the pooled worker's own process
        events = queue.Queue()
        for tid in ("late", "lost"):
            standard_retry_marker({}, events, tid, 1, drive_root=tmp_path)()
        assert mark_standard_retry(tmp_path, "folded", 1, repaint=False)[STANDARD_RETRY_FIELD] == 1
        late, _lost = list(events.queue)  # the second one never arrives
        patch.setattr(bus, "_BRIDGE", h.bridge)  # the host's
        for frame in (late, late, {**late, "task_attempt": 2}, {**late, "task_id": "folded"},
                      {**late, "task_id": "unstored"}, {**late, "task_id": "unstored"}):
            heard(dict(frame), h.host)
        repainted = {tid: _repaints(h.frames, tid) for tid in expected}

    assert {tid: [frame["task_attempt"] for frame in frames] for tid, frames in repainted.items()} == expected
    assert all(frame["current_outcome"]["model_execution"] == {"standard_retry": True}
               for frames in repainted.values() for frame in frames)
    assert [_fact(tmp_path, tid) for tid in expected] == [(1, True)] * 4  # a cold read says it, a lost frame's too
    assert not h.outbound and not h.heard  # nothing published outside or called back to an A2A subscriber


def test_a_stopped_work_keeps_its_late_retry_in_history_but_not_the_hosts_repaint_bookkeeping(tmp_path):
    """No worker frame reaches the host. Cold clients still see the fact, not the pending repaint."""
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.gateway.tasks import api_task_get, api_tasks_list
    from ouroboros.llm_observability import standard_retry_marker
    from ouroboros.terminal_projection import INTERNAL_RETRY_FIELDS

    tid = "stopped"
    with pytest.MonkeyPatch.context() as patch:
        _host(tmp_path, patch)
        _running(tmp_path, tid, 1, _task(tmp_path, tid, 1)["_execution_owner"])
        bus.send_with_budget(1, "Working", task_id=tid, is_progress=True, progress_meta={"task_attempt": 1})
        write_task_result(tmp_path, tid, "cancelled", result="Stopped.", task_attempt=1, _cancel_observed=True)
        standard_retry_marker({}, queue.Queue(), tid, 1, drive_root=tmp_path)()
        request = SimpleNamespace(query_params={}, path_params={"task_id": tid},
                                  app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)))
        history = json.loads(asyncio.run(make_chat_history_endpoint(tmp_path)(request)).body)["messages"]
        card = next(row for row in history if row.get("is_progress") and row.get("task_id") == tid)
        assert card["task_terminal_status"] == "cancelled" and _marked(card)
        detail = json.loads(asyncio.run(api_task_get(request)).body)
        listed = json.loads(asyncio.run(api_tasks_list(request)).body)["tasks"]
        for row in (card, detail, next(item for item in listed if item["task_id"] == tid)):
            assert _marked(row) and set(INTERNAL_RETRY_FIELDS).isdisjoint(row)
        assert {STANDARD_RETRY_FIELD, "_standard_retry_repaint"} <= load_task_result(tmp_path, tid).keys()


def test_the_workers_marker_stores_first_frames_once_and_says_a_saved_fact_again(tmp_path, monkeypatch):
    """``standard_retry_marker``: its attempt's fact in its canonical store, then one frame; a store that fails leaves
    the frame for the host's handler; ``resume()`` says only the fact its own attempt saved."""
    from ouroboros import terminal_projection
    from ouroboros.llm_observability import standard_retry_marker

    def frames(events):
        return [frame for frame in list(events.queue) if frame.get("type") == "processing_standard_retry"]

    _running(tmp_path, "work", 1, execution_owner_record(tmp_path, {"id": "work", "_attempt": 1}, "pooled"))
    events, usage = queue.Queue(), {}
    mark = standard_retry_marker(usage, events, "work", 1, drive_root=tmp_path)
    mark()
    mark()
    assert _fact(tmp_path, "work") == (1, False) and usage[STANDARD_RETRY_KEY] == 1
    assert frames(events) == [{"type": "processing_standard_retry", "task_id": "work", "task_attempt": 1}]
    said = {attempt: queue.Queue() for attempt in (1, 2)}
    for attempt, heard in said.items():
        standard_retry_marker({}, heard, "work", attempt, drive_root=tmp_path).resume()
    assert [len(frames(heard)) for heard in said.values()] == [1, 0]

    def fail(*_args, **_kwargs):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(terminal_projection, "mark_standard_retry", fail)
    lost = queue.Queue()
    standard_retry_marker({}, lost, "work", 3, drive_root=tmp_path)()
    assert frames(lost) == [{"type": "processing_standard_retry", "task_id": "work", "task_attempt": 3}]


def test_the_published_state_revision_moves_with_a_live_receipt(monkeypatch):
    """A RUNNING row's tier receipt is an in-memory fact the documents omit; a Standard retry is its stored row's."""
    from ouroboros.gateway.state_publication import _queue_revision
    from supervisor import queue as pool

    meta = {"task": {"id": "turn"}, "attempt": 1}
    monkeypatch.setattr(pool, "RUNNING", {"turn": meta})
    monkeypatch.setattr(pool, "PENDING", [{"id": "parked", "_attempt": 2}])
    before = _queue_revision()
    meta["processing_last"] = {"requested": "economy", "observed": "standard"}
    assert _queue_revision() != before


def _census(root, *, pending=(), running=(), presence=()):
    """``/api/state``'s census over copied queue inputs (``copy_activity_inputs``' shape) and this store: each row's
    ``(task_attempt, standard_retry)`` on its root ``processing`` (or None without one) and on its member state."""
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_status import _member_state, classify_member

    facts = {}
    rows = _chat_activities_snapshot_safe(root, {}, work_facts=facts, copied=(
        [], [dict(row) for row in pending], {}, [(row["id"], dict(row), 0.0) for row in running], [],
        [(row["id"], dict(row)) for row in presence]))
    said = {}
    for row in rows:
        state = _member_state(classify_member(row, facts.get(row["activity_id"], {})), [], [], [])
        processing = row.get("processing")
        said[row["activity_id"]] = (
            None if processing is None else (processing.get("task_attempt"), processing.get("standard_retry")),
            (state.get("task_attempt"), state.get("standard_retry")))
    return said


def _stored(root, tid, attempt, kind, *, status="running", marked=True, **fields):
    owner = execution_owner_record(root, {"id": tid, **({"_attempt": attempt} if attempt else {})}, kind)
    seed_result(root, tid, {"status": status, "chat_id": 1, "task_attempt": attempt, "execution_owner": owner,
                            **({STANDARD_RETRY_FIELD: attempt} if marked else {}), **fields})
    return owner


def test_the_census_reads_each_rows_stored_fact_for_the_attempt_its_queue_actor_runs(tmp_path):
    """Without a lead (parked, restored, a moved Presence turn rebuilt for its queue, an inline Presence turn) the
    member state says the stored fact of its own physical attempt; a root with a lead says it on its ``processing``
    too. A queue actor's own attempt wins over a document of another one: a crash retry's 2, a Resume not yet written
    over its first launch's marked 0. Only a parked row that lost its owner shows its document's first launch 0."""
    direct = _stored(tmp_path, "parked", 0, "direct")
    _stored(tmp_path, "moved", 0, "presence", status="scheduled")
    _stored(tmp_path, "crashed", 1, "pooled")
    _stored(tmp_path, "unwritten", 0, "direct")
    resumed = _stored(tmp_path, "resumed", 1, "pooled")
    inline = _stored(tmp_path, "inline", 0, "presence")
    plain = _stored(tmp_path, "plain", 0, "direct", marked=False)
    own = {tid: execution_owner_record(tmp_path, {"id": tid, "_attempt": n}, "pooled")
           for tid, n in (("crashed", 2), ("unwritten", 1))}
    lead = {"model": "fixture/model", "basis": "room"}
    said = _census(tmp_path, pending=[
        {"id": "parked", "chat_id": 1, "_attempt": 1, "_is_direct_chat": True, "_execution_owner": direct},
        {"id": "moved", "chat_id": 1, "_attempt": 1, "_presence_turn": True},  # ``presence_carrier``: no owner
        {"id": "crashed", "chat_id": 1, "_attempt": 2, "_execution_owner": own["crashed"]},
        {"id": "plain", "chat_id": 1, "_attempt": 1, "_execution_owner": plain},
    ], running=[
        {"id": "unwritten", "chat_id": 1, "_attempt": 1, "_queue_attempt": 1, "_execution_owner": own["unwritten"]},
        {"id": "resumed", "chat_id": 1, "_attempt": 1, "_queue_attempt": 1, "_execution_owner": resumed, "lead": lead},
    ], presence=[{"id": "inline", "chat_id": 1, "execution_owner": inline}])
    members = {tid: member for tid, (_processing, member) in said.items()}
    assert members == {"parked": (0, True), "moved": (0, True), "crashed": (2, None), "plain": (0, None),
                       "unwritten": (1, None), "resumed": (1, True), "inline": (0, True)}
    assert said["resumed"][0] == (1, True) and said["parked"][0] is None  # a parked root keeps no lead


def test_a_same_attempt_replica_keeps_the_canonical_late_proof_and_a_foreign_one_lends_none(tmp_path):
    """A folder-bound Project's late proof lands on its canonical row after copy-back; the same attempt's replica
    (its ordinary model and receipt) never drops it from the effective ending, no replica writes the fact, and another
    attempt's replica lends nothing."""
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields
    from ouroboros.terminal_projection import INTERNAL_RETRY_FIELDS

    owner = _stored(tmp_path, "work", 1, "pooled", status="completed", result="Done.",
                    model_execution={"used_model": "fixture", "standard_retry": True})
    canonical = load_task_result(tmp_path, "work")
    receipt = {"used_model": "fixture", "processing": {"requested": "flex", "observed": "standard"}}
    replica = {"task_id": "work", "status": "completed", "result": "Done.", "task_attempt": 1, "execution_owner": owner,
               "model_execution": receipt, STANDARD_RETRY_FIELD: 0}
    overlay = project_replica_task_result_fields(canonical, replica)
    assert overlay["model_execution"] == {**receipt, "standard_retry": True}
    assert set(INTERNAL_RETRY_FIELDS).isdisjoint(overlay)
    other = execution_owner_record(tmp_path, {"id": "work", "_attempt": 2}, "pooled")
    foreign = project_replica_task_result_fields(canonical, {**replica, "task_attempt": 2, "execution_owner": other,
                                                             "model_execution": {"standard_retry": True}})
    assert "model_execution" not in foreign and set(INTERNAL_RETRY_FIELDS).isdisjoint(foreign)
    plain = {**canonical, "model_execution": {"used_model": "fixture"}}
    plain.pop(STANDARD_RETRY_FIELD)
    assert project_replica_task_result_fields(plain, replica)["model_execution"] == receipt  # control: no proof held
