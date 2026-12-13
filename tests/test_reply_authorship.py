"""Whose words a row of mine is: the attempt that composed them, recorded where they were first composed.

A row records ``reply_attempt`` only when a fresh producer composed its exact words in that physical attempt of its
task (its host-stamped execution owner) and shows them as written: an ordinary message during work, a caption or a
title, a model's own final (also a forced call's literal). A carrier (a later attempt's endpoint, a rejoin, a
recovery) copies the fact or its absence verbatim; a question, a card, a relay and the host's own words record none,
nor do words the host supplied or changed (a label, a cut, a diagram repair, a value the ceiling fixed). A finish
proves its gist its own (``wake_summary_own``) only when the attempt that staged or forced the sentence is the
attempt whose terminal row stores it. Every row here is written by its real producer and stored by the supervisor's
consumer; sample data only, no model, network, installed service or real chat.
"""
from __future__ import annotations

import base64
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import execution_owner_record
from ouroboros.tools.registry import ToolContext, ToolRegistry
from supervisor.log_addressing import task_event_queue
from tests.test_memory_work_binding_invariants import World, _mine
from tests.test_presence_owner_contact import contact_door

TID = "author-task"  # the cold-resume helpers name this task
SUMMARY = "Counted the rows of the sample table."


def _rows(root, text):
    """The stored rows (never a progress echo) whose words are ``text``."""
    return [entry.row for entry in dialogue_store.iter_rows(root, "chat")
            if entry.row.get("text") == text and not entry.row.get("is_progress")]


def _task(root, ordinal):
    """One physical attempt of ``TID``: its RUNNING row and the host-stamped owner it carries."""
    task = {"id": TID, "type": "task", "chat_id": 1, "text": "Count the rows.", "_attempt": ordinal}
    task["_execution_owner"] = execution_owner_record(root, task, "pooled")
    write_task_result(root, TID, "running", task_attempt=ordinal, execution_owner=task["_execution_owner"], chat_id=1)
    return task


def _attempt(root, door, ordinal, *, owned=True, live=True):
    """The tool context of one attempt on its own endpoint. ``owned=False``: a producer whose tools carry no owner (an
    older body's, which recorded no author)."""
    task = _task(root, ordinal)
    ctx = ToolContext(repo_dir=root, drive_root=root, budget_drive_root=root, task_id=TID, current_chat_id=1,
                      event_queue=task_event_queue(door.bus, task) if live else None,
                      task_metadata={"_execution_owner": task["_execution_owner"]} if owned else {})
    return ctx, task


# --- what no attempt can claim: a question and a card -----------------------------------------------------------

def test_a_question_asked_again_by_a_later_attempt_records_no_author(tmp_path, monkeypatch):
    """Attempt 1 asks; its frame never reaches the consumer. Attempt 2 rejoins the same question and only carries it.
    A question records no author, so attempt 2's own finish never establishes its gist for it."""
    from ouroboros.tools.core_artifacts import _escalate

    world, door = World(tmp_path), contact_door(tmp_path, monkeypatch, queue.Queue())
    question = "Which red or blue label should the sample use?"

    def ask(ordinal):
        ctx, _task_row = _attempt(tmp_path, door, ordinal)
        return _escalate(ctx, question=question, options=[{"label": "Blue"}], assumption="Blue",
                         request_id="one-sample-question")

    assert ask(1).startswith("OK: quiz ")
    door.bus.get_nowait()  # attempt 1's frame is lost with its process
    assert ask(2).startswith("OK: quiz ")
    door.pump()
    [row] = _rows(tmp_path, question)
    world.finish("end", TID, attempt=2, gist="The second attempt completed its own work.")
    word = _mine(world.view())[format_address(row_address(row))]
    assert "reply_attempt" not in row and "reply_attempt" not in word
    assert word["gist"]["summary"] == "The second attempt completed its own work." and "established" not in word["gist"]


def test_a_card_shown_by_one_attempt_and_replaced_by_the_next_records_no_author(tmp_path, monkeypatch):
    """A card is interactive and its body can be replaced by a later attempt under the same row: no attempt is its
    author, on its first showing or after the update."""
    from ouroboros.tools.cards import _show_card

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    action = {"type": "action", "label": "Choose", "submit": {"id": "choose"}}
    first, _task_row = _attempt(tmp_path, door, 1)
    shown = json.loads(_show_card(first, title="Labels", fallback_text="Red or blue", components=[action]))
    door.pump()
    second, _task_row = _attempt(tmp_path, door, 2)
    replaced = json.loads(_show_card(second, title="Labels", fallback_text="Blue was chosen", components=[action],
                                     replace=shown["card_id"]))
    door.pump()
    assert replaced["card_id"] == shown["card_id"] and replaced["revision"] == 2
    cards = [entry.row for entry in dialogue_store.iter_rows(tmp_path, "chat") if entry.row.get("type") == "card"]
    assert cards and all("reply_attempt" not in row for row in cards)


# --- a carrier copies its producer's fact, or its absence --------------------------------------------------------

@pytest.mark.parametrize("first_owned", [True, False], ids=["current", "legacy"])
def test_a_main_contact_frozen_by_one_attempt_keeps_its_authors_fact_when_the_next_delivers_it(
        tmp_path, monkeypatch, first_owned):
    """Attempt 1 composes and freezes a private Main contact, whose first registration is refused; attempt 2 retries
    the same request and only rejoins and delivers it. The row names attempt 1, as frozen; a contact frozen by a
    producer that recorded no author (old debt) stays without one."""
    from ouroboros.presence_owner_contact import send_main_message
    from supervisor import terminal_delivery

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    report = "The requested table has two rows."
    register, refused = terminal_delivery.register_pending_delivery, []

    def refuse_once(root, event, **kwargs):
        if not refused:
            refused.append(event["delivery_id"])
            return False
        return register(root, event, **kwargs)

    monkeypatch.setattr(terminal_delivery, "register_pending_delivery", refuse_once)
    origin = {"task_id": TID, "binding_id": "b-1", "source_event_id": "e-1"}
    first, _task_row = _attempt(tmp_path, door, 1, owned=first_owned)
    with pytest.raises(ValueError, match="delivery registration is unavailable"):
        send_main_message(first, report, origin, "table")
    second, _task_row = _attempt(tmp_path, door, 2)
    assert send_main_message(second, report, origin, "table").startswith("OK: rejoined existing Main delivery")
    door.pump()
    [row] = _rows(tmp_path, report)
    assert row.get("reply_attempt") == (1 if first_owned else None)


def test_media_composed_by_one_attempt_keeps_its_author_through_a_later_attempts_endpoint(tmp_path, monkeypatch):
    """Attempt 1 sends a photo while no endpoint takes it (deferred); a later attempt's endpoint carries the frame."""
    from ouroboros.tools.core_artifacts import _send_photo

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    caption = "The chart of the sample run."
    first, _task_row = _attempt(tmp_path, door, 1, live=False)
    _send_photo(first, image_base64=base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(160)).decode(), caption=caption)
    [deferred] = first.pending_events
    _second, task = _attempt(tmp_path, door, 2)
    task_event_queue(door.bus, task).put(dict(deferred))
    door.pump()
    [row] = _rows(tmp_path, caption)
    assert row["reply_attempt"] == 1


# --- only a call's own words, shown as written, name their writer ------------------------------------------------

DIAGRAM = "The plan, drawn:\n\n```mermaid\ngraph TD\n  A[Count] --> B[Check]\n  B -> C[Report]\n```"


def _fixed(ctx, tool, **values):
    """A frozen Presence ceiling that fixes ``tool``'s arguments to ``values``; dispatch applies them (unchanged here),
    so the producer receives them as the call's own."""
    from ouroboros.presence_authority import PresenceArgumentBinding, PresenceToolGrant
    from tests.test_schedule_report_door import ceiling

    ctx.task_contract = {"capability_ceiling": ceiling(PresenceToolGrant(tool, tuple(
        PresenceArgumentBinding((name,), "static", static_value=value) for name, value in values.items())))}


def _said(root):
    """The one outgoing row of ``TID``'s words (never a progress echo)."""
    [row] = [entry.row for entry in dialogue_store.iter_rows(root, "chat")
             if entry.row.get("task_id") == TID and not entry.row.get("is_progress")]
    return row


@pytest.mark.parametrize(("tool", "words", "named"), [
    pytest.param("send_photo", "The chart of the sample run.", True, id="photo, its caption"),
    pytest.param("send_photo", "", False, id="photo, the host's label"),
    pytest.param("send_file", "The sample table.", True, id="file, its caption"),
    pytest.param("send_file", "", False, id="file, the host's label"),
    pytest.param("send_links", "Sample results", True, id="links, their title"),
    pytest.param("send_links", "", False, id="links, no title"),
    pytest.param("send_links", "A long title for the sample results. " * 8, False, id="links, a title the host cut"),
])
def test_media_and_links_name_their_writer_only_for_their_own_whole_words(tmp_path, monkeypatch, tool, words, named):
    """A caption or a title the call wrote, shown whole, names its attempt; the host's label of an uncaptioned
    attachment, an absent title and a title cut to its limit name none."""
    from ouroboros.tools import core_artifacts

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    ctx, _task_row = _attempt(tmp_path, door, 1)
    if tool == "send_links":
        core_artifacts._send_links(ctx, links=[{"label": "Report", "url": "https://example.com/report"}], title=words)
    elif tool == "send_photo":
        core_artifacts._send_photo(ctx, image_base64=base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(160)).decode(),
                                   caption=words)
    else:
        (tmp_path / "sample.csv").write_text("label,count\nred,2\n", encoding="utf-8")
        core_artifacts._send_file(ctx, file_path="sample.csv", caption=words)
    door.pump()
    row = _said(tmp_path)
    assert row.get("reply_attempt") == (1 if named else None), row["text"]


@pytest.mark.parametrize("destination", ["current", "main"])
@pytest.mark.parametrize("shown", ["its own words", "a diagram repair", "a fixed value"])
def test_a_message_names_its_writer_only_while_it_shows_its_calls_own_words(tmp_path, monkeypatch, destination, shown):
    """An ordinary message, sent through the registry's dispatch, and a Presence contact with Main name their attempt
    for the words their call wrote, shown as written. A diagram repair (made now, or saved by an earlier attempt for
    the same request) or the value a frozen ceiling fixes for ``text`` over the model's own is not that call's
    writing: such a row names none."""
    from ouroboros import mermaid_repair
    from ouroboros.presence_owner_contact import send_main_message

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    ctx, _task_row = _attempt(tmp_path, door, 1)
    written = DIAGRAM if shown == "a diagram repair" else "The table has two rows."
    words = {"its own words": written, "a diagram repair": written.replace("-> C", "--> C"),
             "a fixed value": "A host-fixed line about the sample table."}[shown]
    if shown == "a diagram repair":  # the repair the step's record holds: one corrected arrow, no model asked here
        monkeypatch.setattr(mermaid_repair, "delivered_text", lambda _ctx, text, **_kw: text.replace("-> C", "--> C"))
    if shown == "a fixed value":
        _fixed(ctx, "send_user_message", text=words)
    if destination == "main":  # the Main contact producer, given what dispatch passed it
        origin = {"task_id": TID, "binding_id": "b-1", "source_event_id": "e-1"}
        sent = send_main_message(ctx, words if shown == "a fixed value" else written, origin, "plan")
        assert sent.startswith("OK: Main message")
    else:
        registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        registry.set_context(ctx)
        assert registry.execute_result("send_user_message", {"text": written}).code == "OK"
    door.pump()
    row = _said(tmp_path)
    assert (row["text"], row.get("reply_attempt")) == (words, 1 if shown == "its own words" else None)


# --- an ordinary message during work, and the gist of its own silent finish --------------------------------------

@pytest.mark.parametrize("own", [True, False], ids=["own sentence", "sentence not proven own"])
def test_a_message_during_work_then_a_silent_finish_establishes_only_its_own_proven_gist(tmp_path, monkeypatch, own):
    """Attempt 0 answers live during its work, then finishes without a final. The message records 0; its gist is
    established only by a finish of 0 that proves its sentence its own, never by a sentence of unknown author."""
    from ouroboros.tools.control_runtime import _send_user_message

    world, door = World(tmp_path), contact_door(tmp_path, monkeypatch, queue.Queue())
    ctx, _task_row = _attempt(tmp_path, door, 0)
    text = "The table has two rows; I am checking the totals next."
    assert "OK" in _send_user_message(ctx, text)
    door.pump()
    [row] = _rows(tmp_path, text)
    assert row["reply_attempt"] == 0
    world.finish("end", TID, attempt=0, gist=SUMMARY, own=own)
    gist = _mine(world.view())[format_address(row_address(row))]["gist"]
    assert gist["summary"] == SUMMARY and gist.get("established") is (True if own else None)


def test_a_row_read_without_its_words_proves_nothing(tmp_path):
    """A captured row's author fact is read from the row itself (its exact words, by its address), never from the
    inventory's metadata: a row whose words are not available gives no positive fact."""
    from ouroboros import memory_inventory as inv
    from ouroboros.memory_view_work import speech_facts

    row = World(tmp_path).reply("a1", TID, attempt=0)
    assert row["reply_attempt"] == 0 and speech_facts(row, {"kind": "ouroboros"})["reply_attempt"] == 0
    meta = inv.row_meta(row)
    assert "reply_attempt" not in meta and "reply_attempt" not in speech_facts(meta, {"kind": "ouroboros"})


def test_words_revised_in_place_name_no_writer(tmp_path):
    """The store's in-place word writer (``dialogue_store.revise_text``) keeps a row's other facts, never the attempt
    recorded for the words it replaces: the view reads the revised words with no author."""
    world = World(tmp_path)
    row = world.reply("a1", TID, attempt=0)
    assert _mine(world.view())[format_address(row_address(row))]["reply_attempt"] == 0
    [seq] = [entry.seq for entry in dialogue_store.iter_rows(tmp_path, "chat") if entry.row.get("text") == row["text"]]
    revised = dialogue_store.revise_text(tmp_path, "chat", seq, "a1: corrected sample words")
    [word] = [word for word in _mine(world.view()).values() if word["text"] == "a1: corrected sample words"]
    assert word["task_id"] == TID and "reply_attempt" not in word and "reply_attempt" not in revised


# --- the model's final and its summary ---------------------------------------------------------------------------

def _loop_turn(root, monkeypatch, ordinal, answer, *, fixed=None):
    """Attempt ``ordinal`` of ``TID`` writes ``answer`` and its summary in one real loop round; ``fixed``: the
    ``finish_task`` arguments a frozen ceiling fixes (``_fixed``), which dispatch applies over the call's."""
    import ouroboros.loop as loop

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    task = _task(root, ordinal)
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry._ctx.is_direct_chat, registry._ctx.task_id = True, TID
    registry._ctx.task_metadata = {"_execution_owner": task["_execution_owner"]}
    if fixed:
        _fixed(registry._ctx, "finish_task", **fixed)
    call = {"id": "complete", "type": "function", "function": {"name": "finish_task", "arguments": json.dumps(
        {"action": "finish", "answer": answer, "summary": SUMMARY})}}
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_kw: (
        {"role": "assistant", "content": None, "tool_calls": [call]}, 0.0))
    text, usage, trace = loop.run_llm_loop([{"role": "user", "content": "Count the rows."}], registry,
                                           SimpleNamespace(default_model=lambda: "test-model"), root / "logs",
                                           lambda *_a, **_kw: None, queue.Queue(), task_id=TID, drive_root=root)
    assert (text, usage["wake_summary"]) == ((fixed or {}).get("answer", answer), (fixed or {}).get("summary", SUMMARY))
    return registry, task, usage, trace


def _publish(root, door, monkeypatch, task, text, usage, trace, ctx):
    """The terminal's own emitter, then the consumer: the final's row."""
    import ouroboros.agent_task_pipeline as pipeline

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)
    pending = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=root, repo_dir=root), None, None, pending, task, text,
                               usage, trace, 0.0, root / "logs", ctx=ctx)
    [final] = [event for event in pending if event.get("type") == "send_message"]
    door.bus.put(final)
    door.pump()
    [row] = _rows(root, text)
    return row


@pytest.mark.parametrize("ordinal", [0, 1], ids=["first attempt", "second attempt"])
def test_one_attempts_message_and_final_are_told_by_its_own_finish_end_to_end(tmp_path, monkeypatch, ordinal):
    """The whole path on sample words: attempt ``ordinal`` answers live during its work, then finishes in one real
    loop round with its answer and summary. The terminal's own emitter publishes the final; the stored result is
    projected as its terminal row (``terminal_projection._project_row``; the publication gate before it is another
    test's), and the view establishes that finish's gist for both rows."""
    from ouroboros.project_dialogue import append_canonical_task_summary
    from ouroboros.terminal_projection import _project_row
    from ouroboros.tools.control_runtime import _send_user_message

    world, door = World(tmp_path), contact_door(tmp_path, monkeypatch, queue.Queue())
    early, answer = "The table has two rows; I am checking the totals next.", "The table has two rows."
    ctx, _task_row = _attempt(tmp_path, door, ordinal)
    assert "OK" in _send_user_message(ctx, early)
    door.pump()
    registry, task, usage, trace = _loop_turn(tmp_path, monkeypatch, ordinal, answer)
    final = _publish(tmp_path, door, monkeypatch, task, answer, usage, trace, registry._ctx)
    stored = load_task_result(tmp_path, TID)
    assert (stored["wake_summary"], stored["wake_summary_own"]) == (SUMMARY, True)
    assert append_canonical_task_summary(tmp_path, _project_row(TID, stored, {}, {"chat_id": 1}))
    mine = _mine(world.view())
    for row in (*_rows(tmp_path, early), final):
        gist = mine[format_address(row_address(row))]["gist"]
        assert (row["reply_attempt"], gist["summary"], gist.get("established")) == (ordinal, SUMMARY, True)


def test_a_final_and_a_summary_the_ceiling_fixed_name_no_writer(tmp_path, monkeypatch):
    """A frozen ceiling fixes ``finish_task``'s answer and summary: dispatch applies the host's values over the call's,
    so the final shows words no attempt wrote and its gist is no attempt's own, though the staged request is this
    attempt's."""
    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    fixed = {"answer": "A host-fixed sample answer.", "summary": "A host-fixed sample sentence."}
    registry, task, usage, trace = _loop_turn(tmp_path, monkeypatch, 1, "The table has two rows.", fixed=fixed)
    row = _publish(tmp_path, door, monkeypatch, task, fixed["answer"], usage, trace, registry._ctx)
    stored = load_task_result(tmp_path, TID)
    assert "reply_attempt" not in row
    assert (stored["wake_summary"], stored.get("wake_summary_own")) == (fixed["summary"], None)


def test_a_chosen_draft_names_its_offers_writer_also_with_the_kept_answers_bytes(tmp_path):
    """Attempt 1's refused call offered its whole answer as a draft; the kept answer, which attempt 0 wrote, has the
    same bytes. Choosing the draft by its digest names 1, the writer of the words chosen, never 0 by equal bytes."""
    from ouroboros.delivery_facts import author_of, note_author, select_answer
    from tests.test_delivery_forced_finalization import _arm_latch_with_candidate, _forced_test_context

    loop_module, registry, ctx, trace = _forced_test_context(tmp_path)
    kept = _arm_latch_with_candidate(loop_module, registry, ctx, trace, text="The table has two rows.")
    note_author(registry._ctx, kept.content_sha256, 0)
    registry._ctx._completion_offered = {"answer_sha256": kept.content_sha256, "answer": kept.full_text,
                                         "refusal": "owner_input_changed", "author": {}, "attempt": 1}
    select_answer(registry, ctx, trace, kept.full_text, {"action": "finish", "answer_sha256": kept.content_sha256},
                  None, draft=True)
    assert author_of(registry._ctx, kept.full_text) == 1


@pytest.mark.parametrize(("chosen", "writer", "own"), [
    pytest.param("a literal", 2, 2, id="a fresh literal and its sentence"),
    pytest.param("the kept bytes as a literal", 2, 2, id="a literal repeating the kept answer"),
    pytest.param("the kept answer by digest", 1, 2, id="the kept answer chosen by its digest"),
    pytest.param("a literal without a sentence", 2, None, id="a literal and no sentence"),
])
def test_a_forced_finish_names_the_writer_of_what_it_chose_and_of_its_sentence(tmp_path, monkeypatch, chosen, writer,
                                                                                own):
    """At its round limit attempt 2 makes the one forced ``finish_task`` call, its own act though nothing was staged.
    A literal it writes names 2, also when it repeats the kept answer's bytes (which attempt 1 wrote, and which go
    out as the kept answer); the kept answer chosen by its digest keeps 1. Its sentence is 2's; the sentence and the
    stager an earlier selection left on the resumed usage never survive the forced exit."""
    from ouroboros.delivery_facts import author_of, note_author
    from ouroboros.task_status import execution_owner_record
    from tests.test_delivery_forced_finalization import _arm_latch_with_candidate, _forced_test_context
    from tests.test_forced_completion_request import native

    loop_module, registry, ctx, trace = _forced_test_context(
        tmp_path, usage={"wake_summary": "An older sentence.", "wake_summary_own": 1})
    registry._ctx.task_metadata["_execution_owner"] = execution_owner_record(
        tmp_path, {"id": "parent1", "_attempt": 2}, "pooled")
    kept = _arm_latch_with_candidate(loop_module, registry, ctx, trace, text="The kept answer: two rows.")
    note_author(registry._ctx, kept.content_sha256, 1)
    fresh = "A forced answer: two rows, the totals unchecked."
    selection = ({"answer_sha256": kept.content_sha256} if chosen.endswith("by digest")
                 else {"answer": kept.full_text if chosen.startswith("the kept") else fresh})
    request = {"action": "finish", **selection, **({} if own is None else {"summary": SUMMARY})}
    ctx.tool_schemas = [registry.get_schema_by_name("finish_task")]
    monkeypatch.setattr(loop_module, "call_llm_with_retry", lambda *_a, **_kw: (native(request), 0.0))
    text, usage, _trace = loop_module._handle_round_limit(ctx)
    assert text == (fresh if chosen.startswith("a literal") else kept.full_text)
    assert author_of(registry._ctx, text) == writer
    assert (usage.get("wake_summary"), usage.get("wake_summary_own")) == (SUMMARY if own else None, own)


@pytest.mark.parametrize(("form", "attempt", "earlier", "writer"), [
    pytest.param("a literal", 2, 1, 2, id="a new literal of the saved words"),
    pytest.param("by digest", 2, 1, 1, id="the saved answer chosen by its digest"),
    pytest.param("prose", 2, 1, None, id="new prose of the saved words"),
    pytest.param("prose after new evidence", 2, 1, None, id="the same prose over a stale saved answer"),
    pytest.param("a refused completion", 2, 1, 1, id="the saved answer a refused completion keeps"),
    pytest.param("an older keep", 2, 1, 1, id="the saved answer an older keep control returns"),
    pytest.param("a literal", 0, None, 0, id="a first attempt's literal"),
    pytest.param("by digest", 1, 0, 0, id="a first attempt's saved answer chosen by its digest"),
])
def test_a_forced_end_names_the_earlier_writer_only_when_it_returns_the_saved_answer(tmp_path, monkeypatch, form,
                                                                                     attempt, earlier, writer):
    """At its round limit attempt ``attempt`` ends with exactly the words of the saved answer, which ``earlier``
    wrote. Its stored row names ``earlier`` only when the host returns that saved answer: chosen by its digest, kept
    after a refused completion, or by an older keep control (no request, as beside plain prose). A literal is the
    forced call's own words; plain prose with the same bytes, over a current or a stale saved answer, is fresh forced
    prose that no writer record names (PERSISTENCE ``reply_attempt``), never the earlier writer by equal words."""
    from ouroboros.delivery_facts import note_author
    from tests.test_delivery_forced_finalization import _arm_latch_with_candidate, _forced_test_context
    from tests.test_forced_completion_request import native

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    loop_module, registry, ctx, trace = _forced_test_context(tmp_path)
    task = {"id": "parent1", "type": "task", "chat_id": 1, "_attempt": attempt}
    task["_execution_owner"] = registry._ctx.task_metadata["_execution_owner"] = execution_owner_record(
        tmp_path, task, "pooled")
    words = "Both rows match."
    kept = _arm_latch_with_candidate(loop_module, registry, ctx, trace, text=words)
    note_author(registry._ctx, kept.content_sha256, earlier)
    if form.endswith("new evidence"):  # a commit after the answer was saved: that answer is no longer current
        trace["tool_calls"].append({"tool": "commit_reviewed", "args": {"commit_message": "Sample."}, "status": "ok",
                                    "is_error": False, "result": "OK: committed"})
    call = {"action": "finish", "summary": SUMMARY}
    reply = (native({**call, "answer": words}) if form == "a literal" else
             native({**call, "answer_sha256": kept.content_sha256}) if form == "by digest" else
             native({**call, "silent": "false", "answer": words}) if form == "a refused completion" else
             {"role": "assistant", "content": json.dumps({"delivery_control": "keep"})} if form == "an older keep" else
             {"role": "assistant", "content": words})
    ctx.tool_schemas = [registry.get_schema_by_name("finish_task")]
    monkeypatch.setattr(loop_module, "call_llm_with_retry", lambda *_a, **_kw: (reply, 0.0))
    text, usage, trace = loop_module._handle_round_limit(ctx)
    path = registry._ctx._delivery_candidate.finalization_control.split(":")[0]  # the current answer kept, or replaced
    row = _publish(tmp_path, door, monkeypatch, task, text, usage, trace, registry._ctx)
    print(f"forced end: form={form!r} attempt={attempt} earlier={earlier} path={path} "
          f"-> reply_attempt={row.get('reply_attempt')}")
    assert (text, usage["terminal_origin"], path) == (
        words, "model_final", "forced_replace" if form.endswith("new evidence") else "forced_preserve")
    assert row.get("reply_attempt") == writer


@pytest.mark.parametrize("ending", ["prose", "silent"], ids=["then new prose of the saved words", "then a silent end"])
def test_an_early_message_keeps_its_writer_whatever_the_forced_end_names(tmp_path, monkeypatch, ending):
    """Attempt 2 tells my human something during its work, then reaches its limit over the saved answer attempt 1
    wrote. Plain prose of the saved words names no writer on the final; the silent finish of a self-started run that
    selects the saved answer speaks none of its words. The early row names 2 either way, and no other row anyone."""
    import ouroboros.agent_task_pipeline as pipeline
    from ouroboros.delivery_facts import note_author
    from ouroboros.tools.control_runtime import _send_user_message
    from tests.test_delivery_forced_finalization import _arm_latch_with_candidate, _forced_test_context
    from tests.test_forced_completion_request import native

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    loop_module, registry, ctx, trace = _forced_test_context(tmp_path)
    task = {"id": "parent1", "type": "task", "chat_id": 1, "_attempt": 2}
    task["_execution_owner"] = registry._ctx.task_metadata["_execution_owner"] = execution_owner_record(
        tmp_path, task, "pooled")
    registry._ctx.event_queue, registry._ctx.current_chat_id = task_event_queue(door.bus, task), 1
    if ending == "silent":  # a consciousness wake's own turn: a run whose request may choose silence
        from tests.test_finish_silent_wake import WAKE

        registry._ctx.is_direct_chat, registry._ctx.task_metadata = True, {**registry._ctx.task_metadata, **WAKE}
    early, words = "The rows are read; I am comparing them now.", "Both rows match."
    assert "OK" in _send_user_message(registry._ctx, early)
    door.pump()
    kept = _arm_latch_with_candidate(loop_module, registry, ctx, trace, text=words)
    note_author(registry._ctx, kept.content_sha256, 1)
    reply = (native({"action": "finish", "silent": True, "answer_sha256": kept.content_sha256}) if ending == "silent"
             else {"role": "assistant", "content": words})
    ctx.tool_schemas = [registry.get_schema_by_name("finish_task")]
    monkeypatch.setattr(loop_module, "call_llm_with_retry", lambda *_a, **_kw: (reply, 0.0))
    text, usage, trace = loop_module._handle_round_limit(ctx)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)
    pending = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None, pending, task, text,
                               usage, trace, 0.0, tmp_path / "logs", ctx=registry._ctx)
    for event in pending:
        if event.get("type") == "send_message":
            door.bus.put(event)
    door.pump()
    named = {entry.row["text"]: entry.row.get("reply_attempt") for entry in dialogue_store.iter_rows(tmp_path, "chat")
             if entry.row.get("direction") == "out" and not entry.row.get("is_progress")}
    print(f"forced end after an early message: ending={ending} silent={usage.get('wake_silent')} rows={named}")
    assert (text, usage.get("wake_silent") is True) == (words, ending == "silent")
    assert named.pop(early) == 2
    assert (words in named) is (ending == "prose") and set(named.values()) <= {None}


class _WorkerGone(BaseException):
    """The worker process ends right after it saved its answer: no handler of the loop runs."""


@pytest.mark.parametrize("staged", [False, True], ids=["prose", "finish_task with its summary"])
def test_a_final_retained_by_attempt_0_names_0_when_attempt_1_publishes_it_without_a_model(tmp_path, monkeypatch,
                                                                                        staged):
    """A direct turn (attempt 0) saves its answer (its prose, or a finish_task selection with its summary) and its
    process ends; the pause made from that saved state is resumed cold in the pool (attempt 1, another registry and
    owner), which publishes the retained answer asking no model. The row names 0, the attempt that wrote the words,
    never the one that published them; the summary attempt 0 staged is carried, so attempt 1's terminal proves it
    nobody's own."""
    from ouroboros import budget_pause, working_checkpoint
    from tests._budget_pause_exact_helpers import _quiet_external
    from tests.test_completion_hold_observation import finish, runner
    from tests.test_mermaid_loop import _resume_cold, _task_frame

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    _quiet_external(monkeypatch, budget_pause)
    answer, save = "The table has two rows.", working_checkpoint.save_or_log

    def save_then_end(limit_ctx, boundary):
        saved = save(limit_ctx, boundary)
        if boundary == "candidate":
            raise _WorkerGone()
        return saved

    def attempt(ordinal):
        turn, task = runner(tmp_path, monkeypatch, task_id=TID), _task(tmp_path, ordinal)
        turn.registry._ctx.task_id, turn.registry._ctx.task_metadata = TID, {"_execution_owner": task["_execution_owner"]}
        turn.registry._ctx.owner_wait_callback = lambda *_a, **_k: None  # a continuation owner: it parks cold
        turn.registry._ctx.task_attempt = task["_attempt"] or None  # a direct turn names no queue ordinal
        return turn, task

    first, _task_row = attempt(0)
    monkeypatch.setattr(working_checkpoint, "save_or_log", save_then_end)
    with _task_frame(first), pytest.raises(_WorkerGone):
        first.run([finish(answer, summary=SUMMARY) if staged else {"content": answer}])
    monkeypatch.setattr(working_checkpoint, "save_or_log", save)
    seed = budget_pause.set_budget_pause(tmp_path, TID, {
        "state": budget_pause.STATE_PAUSING, "pause_id": "after-crash", "pause_generation": 1, "reason": "owner",
        "rail": "owner_pause", "scope": "root", "root_task_id": TID})
    completed = working_checkpoint.complete_pause_from_working(tmp_path, TID, seed, 1)
    assert completed["resume_point"]["phase"] == "candidate"
    second, task = attempt(1)
    _resume_cold(second, monkeypatch, completed)
    try:
        with _task_frame(second):
            text, usage, trace = second.run([])  # no model is asked
    finally:
        budget_pause.end_dispatch_fence(TID)
    assert (text, second.calls, usage.get("wake_summary")) == (answer, [], SUMMARY if staged else None)
    row = _publish(tmp_path, door, monkeypatch, task, text, usage, trace, second.registry._ctx)
    stored = load_task_result(tmp_path, TID)
    assert row["reply_attempt"] == 0
    assert (stored.get("wake_summary"), stored.get("wake_summary_own")) == (SUMMARY if staged else None, None)


@pytest.mark.parametrize("rail", ["ordinary", "forced"])
@pytest.mark.parametrize(("chosen", "repaired", "earlier", "writer"), [
    pytest.param("held", True, 1, None, id="its held response repeating the words written before the repair"),
    pytest.param("saved", True, 1, None, id="the saved answer the host repaired"),
    pytest.param("saved", False, 1, 1, id="the saved answer as written"),
    pytest.param("saved", False, 0, 0, id="a first attempt's saved answer as written"),
])
def test_a_resumed_choice_by_digest_names_the_writer_of_the_answer_it_chose(tmp_path, monkeypatch, rail, chosen,
                                                                            repaired, earlier, writer):
    """Attempt ``earlier`` saves its answer, whose diagram the host may repair, and its work continues in the next
    attempt, which answers again, is held, and chooses by digest at an ordinary or a forced finish. The saved answer
    names ``earlier`` only with the words ``earlier`` wrote. The held response names no writer: nothing recorded which
    send wrote it, even when it repeats the words ``earlier`` wrote before the repair."""
    import hashlib

    from ouroboros import owner_wait
    from ouroboros.delivery_facts import show_repaired
    from ouroboros.loop_delivery import _resolve_delivery_control
    from tests.test_delivery_forced_finalization import _forced_test_context, _select_completion
    from tests.test_forced_completion_request import native

    door = contact_door(tmp_path, monkeypatch, queue.Queue())
    written = 'Route\n\n```mermaid\nflowchart LR\n  A -->|Trip (south)| B\n```'

    def attempt(ordinal):
        loop_module, registry, ctx, trace = _forced_test_context(tmp_path)
        task = {"id": "parent1", "type": "task", "chat_id": 1, "_attempt": ordinal}
        task["_execution_owner"] = registry._ctx.task_metadata["_execution_owner"] = execution_owner_record(
            tmp_path, task, "pooled")
        return loop_module, registry, ctx, trace, task

    loop_module, first, ctx, trace, _task_row = attempt(earlier)
    loop_module._replace_delivery_candidate(first, ctx, trace, written, control="candidate")
    if repaired:
        show_repaired(first, trace, written.replace("|Trip (south)|", '|"Trip (south)"|'))
    loop_module._arm_delivery_control(first, ctx, trace)
    state = owner_wait.continuation_state(first._ctx, ctx.messages, trace, ctx.accumulated_usage, ctx.round_idx, [],
                                          set())
    loop_module, second, ctx, trace, task = attempt(earlier + 1)
    owner_wait.restore_continuation_state(second, json.loads(json.dumps(state)), ctx.messages, trace,
                                          ctx.accumulated_usage, set())
    saved = second._ctx._delivery_candidate
    response = written if chosen == "held" else "The route goes south."
    assert _resolve_delivery_control(response, second, ctx, trace) == ("retry", saved.full_text)
    key = hashlib.sha256(response.encode()).hexdigest() if chosen == "held" else saved.content_sha256
    if rail == "forced":
        ctx.tool_schemas = [second.get_schema_by_name("finish_task")]
        reply = native({"action": "finish", "answer_sha256": key})
        monkeypatch.setattr(loop_module, "call_llm_with_retry", lambda *_a, **_kw: (reply, 0.0))
        text, usage, trace = loop_module._handle_round_limit(ctx)
    else:
        _select_completion(second, ctx, trace, answer_sha256=key)
        text, usage = second._ctx._delivery_candidate.full_text, {"terminal_origin": "model_final"}
    row = _publish(tmp_path, door, monkeypatch, task, text, usage, trace, second._ctx)
    print(f"resumed choice: rail={rail} chosen={chosen} repaired={repaired} earlier={earlier} "
          f"saved={saved.content_sha256[:12]} chosen_sha={key[:12]} -> reply_attempt={row.get('reply_attempt')}")
    assert text == (written if chosen == "held" else saved.full_text) and (saved.full_text == written) is not repaired
    assert row.get("reply_attempt") == writer
