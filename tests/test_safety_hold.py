"""Unavailable checks and mandatory evidence overflow cannot become a speech grant."""
import json
import time
from types import SimpleNamespace

import pytest

from ouroboros import tool_effects as _tool_effects
from tests._safety_fixtures import WHOLE_LINE, group_line, landing, supervisor as supervisor_fixture
from tests.test_tool_effects import published_tool as _published_tool
supervisor, published_tool = supervisor_fixture, _published_tool
REAL_EFFECT_OF = _tool_effects.effect_of  # bound before the fixture stubs it
from ouroboros import place_guard as _place_guard  # noqa: E402
REAL_CALL_PLACE_FACTS = _place_guard.call_place_facts


@pytest.mark.parametrize(("required", "mode"), [("explicit", "advanced"), ("consciousness", "cyber_pro")])
def test_no_checker_hold_and_no_retry_grant(supervisor, monkeypatch, mode, required):
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: mode)
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda _selection=None: (False, False, "no backend"))
    if required == "explicit":
        h.values["OUROBOROS_MODEL_SAFETY"] = "explicit/model"
    else:
        h.ctx.task_metadata["work_kind"] = "consciousness"
    for _ in range(2):
        ok, msg = h.module.check_safety("place_reply", {"text": "hello"}, ctx=h.ctx)
        assert not ok and "SAFETY_UNAVAILABLE" in msg
    rows = h.module._PRIOR_VERDICTS.get("work", {}).values()
    assert rows and not any(row.get("flagged") for row in rows) and all(row.get("held") for row in rows)
    assert h.module.check_safety("write_remote", {}, ctx=h.ctx)[0] == (mode == "cyber_pro")
    # Restored checker can approve the exact same speech; it did not consume an earlier flag.
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda _selection=None: (False, False, None))
    assert h.module.check_safety("place_reply", {"text": "hello"}, ctx=h.ctx) == (True, "")
    assert len(h.calls) == 1


@pytest.mark.parametrize("cause", ["outage", "oversize"])
def test_held_words_wait_in_cyber_pro_whatever_tool_carries_them(supervisor, monkeypatch, published_tool, cause):
    """Unread words wait in every mode: a generic tool's declared send and an MCP call that is no declared read are
    held in Cyber Pro (the 04.11 slack_api route), naming my human's card; that tool's other calls, a write into a
    conversation (a reaction) and a built-in without declarations are let through there with a note naming the cause."""
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_tool_effects, "_MCP_ANNOTATIONS", {})
    name, _tool = published_tool("write", target=[], sends={"when": {"path": "chat.postMessage"}, "target": "body.channel"})
    if cause == "outage":
        h.replies.extend([RuntimeError("provider_failed: Codex reported a failed response")] * 5)
    else:
        monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 10)
    held = ("Issue the identical call again in a later step" if cause == "outage"
            else "In this reading the host's evidence alone left no room for its arguments")  # the host's part is over
    reason = ("its check failed: RuntimeError" if cause == "outage"
              else "the host's mandatory evidence for this call is ")
    for words in ((name, {"path": "chat.postMessage", "body": {"channel": "C1", "text": "hi"}}),
                  ("mcp_slack__conversations_add_message", {"channel_id": "C1", "payload": "hi"})):
        ok, message = h.module.check_safety(*words, ctx=h.ctx)
        assert not ok and message.startswith(f"⚠️ SAFETY_UNAVAILABLE: not run. The Safety Supervisor could not read "
                                              f"this call ({reason}") and held in message, words[0]
        # Neither declares the words as an argument, so the card holds the exact call.
        assert f"a card holding this exact call on its own line: {words[0]} " in message
    for other in ((name, {"path": "pins.add", "body": {"channel": "C1"}}), ("github_write", {"method": "comment"})):
        ok, message = h.module.check_safety(*other, ctx=h.ctx)
        assert ok and message.startswith(f"⚠️ SAFETY_NOTE: let through without a Safety reading ({reason}"), other[0]
    reaction, _tool = published_tool("write", target="channel", conversation="channel")  # "a reaction is not speech"
    ok, message = h.module.check_safety(reaction, {"channel": "C1", "name": "eyes", "timestamp": "1.1"}, ctx=h.ctx)
    assert ok and message.startswith(f"⚠️ SAFETY_NOTE: let through without a Safety reading ({reason}")


@pytest.mark.parametrize("card,sent", [("exact", True), ("other words", False), ("no destination", False),
                                       ("inside a line", False), ("answered before", True)])
def test_my_humans_answer_on_the_exact_words_sends_them(supervisor, monkeypatch, card, sent):
    """Held words wait in every mode and the hold names its exits. My human's answered card holding the exact text as
    whole lines and the destination sends them without a check, recorded as sent without assessment: a card answered
    after the hold, on a later decision (the same model call re-presenting the words decides nothing), or one answered
    before the first send, as a draft shown first. The host checks bytes and destination only."""
    from ouroboros import place_guard
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    row, line = landing("Museum · Front desk", "telegram", "bot", "-100")  # its own conversation
    monkeypatch.setattr(place_guard, "call_place_facts", lambda *a, **kw: {"targets": {"conversation_id": ["-100"]},
                                                                          "places": [row(kw.get("routes"))]})
    text = "The two exhibits open at noon."
    reply = {"place_id": "p", "text": text, "destination": {"conversation_id": "-100"}}
    words = "Status: all good." if card == "other words" else text
    place = "" if card == "no destination" else f"\n{line}"  # the place's whole identity
    answer = [{"source": "owner_quiz_answer", "content": "1. Send it", "quiz_id": "q9", "reply_to": {
        "address": "quiz q9 of task work", "author": "Ouroboros, task work",
        "text": (f"Send exactly this: {words} — fine?{place}\n" if card == "inside a line"
                 else f"Send exactly this?{place}\n{words}\n") + "1. Send it\n2. Not now\n"
                "(host record: my human pressed option 1)"}}]
    exits = lambda: [(e["quiz_id"], e.get("hold")) for e in h.events if e["type"] == "safety_sent_without_assessment"]
    if card == "answered before":
        h.ctx._owner_directives = answer
        ok, message = h.module.check_safety("place_reply", reply, ctx=h.ctx)
        assert ok and "(q9)" in message and not h.calls and exits() == [("q9", None)]
        return
    h.replies.append(RuntimeError("provider_failed"))
    ok, message = h.module.check_safety("place_reply", reply, ctx=h.ctx)
    assert not ok and "SAFETY_UNAVAILABLE" in message and "no verdict either way" in message
    assert (f"a card holding these exact words on their own lines and the destination {line}{WHOLE_LINE}: "
            "their answer lets the identical call through unread.") in message
    assert "do not reword it as if it had been judged" in message
    h.ctx._owner_directives = answer
    h.replies.append(RuntimeError("provider_failed"))
    assert not h.module.check_safety("place_reply", reply, ctx=h.ctx)[0]  # the same model call decides nothing new
    h.later()
    h.replies.append(RuntimeError("provider_failed"))
    ok, message = h.module.check_safety("place_reply", reply, ctx=h.ctx)
    assert ok is sent and len(h.calls) == (2 if sent else 3)
    assert exits() == ([("q9", "UNAVAILABLE")] if sent else [])
    assert ("(q9)" in message) is sent


@pytest.mark.parametrize("source,address,sent", [("initial_user", "quiz q5 of task ended-head", True),
                                                 ("place_confirmed", "quiz q5 of task ended-head", False),
                                                 ("initial_user", "row:0@2026-11-08T10:00:00Z#abcdef123456", False)])
def test_my_humans_answer_that_started_a_fresh_head_sends_the_words_it_answered(supervisor, monkeypatch, source,
                                                                               address, sent):
    """A late answer starts a fresh head whose first owner row carries the card it answered (``reply_to``): the exact
    words and destination on that card leave without a check there, flagged or not in the ended head. The same card
    beside words that are not my human's own (a place's confirmed words), or my human's reply to a chat message that
    holds the words (no card of mine), releases nothing: those words are checked."""
    from ouroboros import place_guard
    h = supervisor
    row, line = landing("Museum · Front desk", "telegram", "bot", "-100")
    monkeypatch.setattr(place_guard, "call_place_facts", lambda *a, **kw: {"targets": {"conversation_id": ["-100"]},
                                                                          "places": [row(kw.get("routes"))]})
    text = "The exhibit opens at noon."
    h.ctx._owner_directives = [{"source": source, "content": "Да, отправляй", "reply_to": {
        "address": address, "author": "Ouroboros, task ended-head",
        "text": f"Send this?\n{line}\n{text}\n1. Send it\n2. Not now\n(host record: my human pressed option 1)"}}]
    h.replies.append({"status": "DANGEROUS", "reason": "the note keeps this circle apart"})
    ok, message = h.module.check_safety("place_reply", {"place_id": "p", "text": text}, ctx=h.ctx)
    assert ok is sent and len(h.calls) == (0 if sent else 1)
    assert ("(quiz q5 of task ended-head)" in message) is sent


def test_my_humans_yes_on_an_exact_held_mcp_call_runs_it_on_a_later_decision(supervisor, monkeypatch):
    """An MCP call declares no words or destination, so its hold names the exact call for my human's card: an answer
    whose card holds that exact call lets an identical re-issue from a later model call run it unjudged; a card
    holding the call with any other argument decides nothing."""
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_tool_effects, "_MCP_ANNOTATIONS", {})
    name, call = "mcp_slack__conversations_add_message", {"channel_id": "C1", "payload": "Ship it on Friday."}
    exact = h.module._exact_call(name, call)
    for card, sent in ((exact.replace("Friday", "Monday"), False), (exact, True)):
        h.replies.append(RuntimeError("provider_failed"))
        ok, message = h.module.check_safety(name, call, ctx=h.ctx)
        assert not ok and f"a card holding this exact call on its own line: {exact}: their answer" in message
        h.ctx._owner_directives = [{"source": "owner_quiz_answer", "content": "1. Run it", "quiz_id": "q7",
                                    "reply_to": {"address": "quiz q7 of task work", "text": f"Run exactly this?\n{card}"}}]
        h.later()
        h.replies.append(RuntimeError("provider_failed"))
        ok, message = h.module.check_safety(name, call, ctx=h.ctx)
        assert ok is sent and ("(q7)" in message) is sent
        h.later()
    assert [event["quiz_id"] for event in h.events if event["type"] == "safety_sent_without_assessment"] == ["q7"]


def test_my_humans_card_releases_a_dangerous_mcp_call_and_an_unread_one(supervisor, monkeypatch):
    """Outside Cyber Pro a DANGEROUS reading of an MCP call waits for my human's card on its exact call: a card on
    another argument releases nothing (a later word of my human, it earns one new reading), the card on the call
    releases it in a later step without one. A call no reading judged runs on its own card at once, unread."""
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_tool_effects, "_MCP_ANNOTATIONS", {})
    name, call, other = "mcp_jira__delete_project", {"key": "PROD"}, {"key": "TEST"}
    card = lambda args: [{"source": "owner_quiz_answer", "quiz_id": "q3", "content": "1. Yes", "reply_to": {
        "address": "quiz q3 of task work", "text": f"Run exactly this?\n{h.module._exact_call(name, args)}\n1. Yes"}}]
    h.replies.append({"status": "DANGEROUS", "reason": "deletes a project", "speech": False})
    ok, message = h.module.check_safety(name, call, ctx=h.ctx)
    assert not ok and "waits for your human" in message
    h.ctx._owner_directives = card(other)
    h.later()
    h.replies.append({"status": "DANGEROUS", "reason": "still deletes a project", "speech": False})
    assert not h.module.check_safety(name, call, ctx=h.ctx)[0] and len(h.calls) == 2
    h.ctx._owner_directives = card(call)
    h.later()
    ok, message = h.module.check_safety(name, call, ctx=h.ctx)
    assert ok and "(q3), without a new reading." in message and len(h.calls) == 2
    assert h.events[-1]["type"] == "safety_sent_despite_check"
    h.ctx._owner_directives = card(other)
    ok, message = h.module.check_safety(name, other, ctx=h.ctx)
    assert ok and "(q3), without a reading." in message and len(h.calls) == 2
    assert h.events[-1]["type"] == "safety_sent_without_assessment"


def test_my_humans_card_releases_an_unjudged_undeclared_call(supervisor):
    """A built-in that declares nothing (``github_write``) is words only by a verdict. With no verdict (the checker is
    down) an ordinary mode holds it as any call; my human's card holding its exact call releases it there."""
    h = supervisor
    call = {"method": "comment", "repo": "razzant/ouroboros", "number": 7, "body": "Taking it up."}
    h.replies.append(RuntimeError("provider_failed"))
    ok, message = h.module.check_safety("github_write", call, ctx=h.ctx)
    assert not ok and "SAFETY_UNAVAILABLE" in message
    h.ctx._owner_directives = [{"source": "owner_quiz_answer", "quiz_id": "q5", "content": "1. Post", "reply_to": {
        "address": "quiz q5 of task work", "text": f"Post exactly this?\n{h.module._exact_call('github_write', call)}"}}]
    h.later()
    h.replies.append(RuntimeError("provider_failed"))
    ok, message = h.module.check_safety("github_write", call, ctx=h.ctx)
    assert ok and "(q5)" in message and h.events[-1]["type"] == "safety_sent_without_assessment"


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("lane", ["mcp_board__write", "github_write"])
@pytest.mark.parametrize("later_words", [False, True], ids=["same-card", "late-correction"])
def test_a_late_card_does_not_release_its_exact_call_unread_over_a_source_room_correction(
        supervisor, monkeypatch, prior, lane, later_words):
    """Exercise the unjudged shortcut, GitHub's unavailable fallback, and the path after a flag."""
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_tool_effects, "_MCP_ANNOTATIONS", {})
    args = {"method": "comment", "repo": "fixture/board", "number": 7, "body": "The draft decision."}
    if prior:
        h.replies.append({"status": "DANGEROUS", "reason": "the authorization is in dispute"})
        assert not h.module.check_safety(lane, args, ctx=h.ctx)[0]
        h.later()
    card = {"source": "owner_quiz_answer", "source_task_id": "asker", "quiz_id": "q1", "content": "1. Yes",
            "ts": "2026-12-16T08:00:00Z", "reply_to": {"address": "quiz q1 of task asker",
                       "text": f"Run exactly this?\n{h.module._exact_call(lane, args)}\n1. Yes"}}
    h.ctx._owner_directives = [card]
    h.ctx.task_metadata.update(origin_message_ref={"chat_id": 1}, late_answer={
        "task_id": "asker", "quiz_id": "q1", "answer_snapshot": {"task_id": "asker", "quiz": {
            "quiz_id": "q1", "state": "answered", "answered_after_terminal": True}},
        "post_answer_owner_context": ([{"text": "Don't send the draft.", "row_sha256": "a" * 64, "chat_id": 1,
                                       "ts": "2026-12-16T08:01:00Z"}] if later_words else [])})
    h.replies.append(RuntimeError("fixture transport unavailable"))
    before = len(h.calls)
    ok, message = h.module.check_safety(lane, args, ctx=h.ctx)
    assert ok is not later_words
    if not later_words:
        assert "(q1), without a" in message and len(h.calls) == before + (lane == "github_write" and not prior)
    else:
        assert len(h.calls) == before + 1
        assert not any(event["type"].startswith("safety_sent_") for event in h.events)
        evidence = h.calls[-1]["user_prompt"].split("Host evidence (provenance is not consent):\n", 1)[1]
        rows = json.loads(evidence.split("\nProposed tool call:", 1)[0])["occasion"]["sources"]
        [context] = [row for row in rows if row["source"] == "post_answer_owner_context"]
        assert context["content"] == "Don't send the draft." and "not a new permission" in context["author"]
    assert h.ctx._owner_directives == [card]


def test_withdrawal_after_two_matching_cards_requires_a_read_until_a_fresh_answer(supervisor):
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT
    from ouroboros.safety_records import owner_card

    h = supervisor
    words = "Send the museum bulletin."
    subject = lambda: (words, [], True, [])

    def card(quiz_id, minute, *, accepted=None):
        return {"source": "owner_quiz_answer", "content": "Yes", "source_task_id": "asker", "quiz_id": quiz_id,
                "ts": f"2031-04-04T10:{minute}:00Z", **({ANSWER_ACCEPTED_AT: accepted} if accepted else {}),
                "reply_to": {"address": f"quiz {quiz_id} of task asker", "text": words}}

    h.ctx._owner_directives = [card("q1", "01", accepted="2031-04-04T10:01:00Z"),
                               card("q2", "02", accepted="2031-04-04T10:02:00Z")]
    h.ctx.task_metadata.update(origin_message_ref={"chat_id": 1}, late_answer={
        "task_id": "asker", "quiz_id": "q2", "answer_snapshot": {"task_id": "asker", "quiz": {
            "quiz_id": "q2", "state": "answered", "answered_after_terminal": True}},
        "post_answer_owner_context": [{"text": "Do not send it.", "row_sha256": "d" * 64, "chat_id": 1,
                                       "ts": "2031-04-04T10:03:00Z"}]})
    assert owner_card(h.ctx, subject, with_stale=True) == (None, True)
    h.ctx._owner_directives.append(card("q3", "04"))  # its delivery time proves no decision time: still no release
    assert owner_card(h.ctx, subject, with_stale=True) == (None, True)
    h.ctx._owner_directives[-1] = card("q3", "04", accepted="2031-04-04T10:04:00Z")
    fresh, stale = owner_card(h.ctx, subject, with_stale=True)
    assert fresh["quiz_id"] == "q3" and not stale


def test_a_distinct_legacy_form_without_a_delivery_id_rereads_a_held_call(supervisor):
    from tests._safety_fixtures import legacy_living_form as _legacy_living_form

    h = supervisor
    # This is a recovered corpus entry, not an id-less gateway submission. The old form renderer gave both
    # scalar types the same text; the projections know the typed data but no delivery identity or acceptance time.
    first, later = [{**_legacy_living_form(value), "ts": "2031-04-04T10:02:00Z"} for value in ("1", 1)]
    h.ctx._owner_directives = [first]
    args = {"text": "The museum bulletin is ready."}
    h.replies.append({"status": "DANGEROUS", "reason": "the authorization is in dispute"})
    assert not h.module.check_safety("place_reply", args, ctx=h.ctx)[0]
    assert len(h.calls) == 1
    h.later()
    assert not h.module.check_safety("place_reply", args, ctx=h.ctx)[0]
    assert len(h.calls) == 1  # no new data, so no new reading
    h.ctx._owner_directives.append(later)
    h.later()
    assert h.module.check_safety("place_reply", args, ctx=h.ctx) == (True, "")
    assert len(h.calls) == 2  # the second decision came from the checker, never from either unproved form
    evidence = h.calls[-1]["user_prompt"].split("Host evidence (provenance is not consent):\n", 1)[1]
    rows = json.loads(evidence.split("\nProposed tool call:", 1)[0])["occasion"]["sources"]
    assert [row["reply_to"]["submitted_values"] for row in rows if row["source"] == "owner_card_input"] == [
        {"plot": "1"}, {"plot": 1}]


@pytest.mark.parametrize("approval_at", ["2031-04-04T10:01:00Z", "2031-04-04T10:04:00Z"],
                         ids=["older-approval-arrives-later", "fresher-approval"])
@pytest.mark.parametrize(("values", "entered", "source"), [
    ({"note": "Do not send it."}, ["note"], "owner_mailbox"),
    ({"note": "The offered text stays data."}, [], "owner_press"),
    ({"note": "Its wording is unrecorded."}, None, "owner_card_input"),
    (None, None, "owner_press"),
], ids=["entered-form", "wordless-form", "unrecorded-form", "button"])
def test_a_living_form_correction_and_a_quiz_approval_are_ordered_by_acceptance_not_by_arrival(
        tmp_path, monkeypatch, approval_at, values, entered, source):
    """Compare a living-card input (store → mailbox → drain) and an answered quiz (the late answer's reading).
    The living input was accepted at 10:02 and stands first in the corpus either way."""
    import queue

    from ouroboros import card_store, owner_quiz
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, card_input, late_quiz_input
    from ouroboros.card_store import press_snapshot, record_submission, write_card
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import KIND_CARD_INPUT, write_owner_message
    from ouroboros.safety_records import cards_to_supersede

    form_at, question = "2031-04-04T10:02:00Z", "Send the museum bulletin?"
    monkeypatch.setattr(owner_quiz, "utc_now_iso", lambda: approval_at)
    owner_quiz.record_asked(tmp_path, "asker", quiz_id="q1", question=question, options=["Yes"])
    block = owner_quiz.record_answered(tmp_path, "asker", quiz_id="q1", option_index=0, request_id="q-press")["block"]
    answer = {**late_quiz_input({"task_id": "asker", "quiz_id": "q1"}, block), "ts": "2031-04-04T10:09:00Z",
              "msg_id": "quiz-answer"}
    assert answer[ANSWER_ACCEPTED_AT] == block["answered_at"] == approval_at

    monkeypatch.setattr(card_store, "utc_now_iso", lambda: form_at)
    card = write_card(tmp_path, chat_id=1, task_id="asker", title="Hold", fallback_text="Hold", kind="components",
                      body={"components": []})
    outcome = record_submission(tmp_path, card["card_id"], request_id="hold-1", action_id="hold", label="Hold",
                                values=values, entered=entered, once=False, revision=1)
    # The press its delivery carries (``gateway.card_decision._deliver``), written into its author's mailbox.
    submitted = outcome["submission"]
    press = {"card_id": card["card_id"], "request_id": "hold-1", "task_id": "asker",
             "submission": press_snapshot(submitted)}
    assert press["submission"]["at"] == submitted["at"] == form_at
    with monkeypatch.context() as complete:
        complete.setattr(card_store, "load_card", lambda *_: pytest.fail("a complete press needs no card read"))
        assert card_input({"card_press": press}, tmp_path)[ANSWER_ACCEPTED_AT] == form_at
    assert write_owner_message(tmp_path, "[Card input] Hold", "worker", msg_id=f"card_input:{card['card_id']}:hold-1",
                               kind=KIND_CARD_INPUT, card_press=press)
    older_mail = {"kind": KIND_CARD_INPUT, "text": "[Card input] Hold",
                  "card_press": {"task_id": "asker", "card_id": card["card_id"], "request_id": "hold-1"}}
    assert card_input(older_mail, tmp_path)[ANSWER_ACCEPTED_AT] == form_at  # only its store row names the time
    legacy = {**older_mail["card_press"], "submission": {key: value for key, value in press["submission"].items() if key != "at"}}
    assert legacy["submission"]["form"] is (values is not None)
    for wrong in ({**legacy, "request_id": "not-found"}, {**legacy, "task_id": "another-asker"},
                  {**legacy, "submission": {**legacy["submission"], "values": {"note": "A different submission"}}}):
        assert ANSWER_ACCEPTED_AT not in card_input({**older_mail, "card_press": wrong, "ts": form_at}, tmp_path)
    worker = SimpleNamespace(task_id="worker", task_metadata={}, drive_root=tmp_path)
    _drain_incoming_messages([], queue.Queue(), tmp_path, worker.task_id, None, set(), owner_ctx=worker)
    [form] = worker._owner_directives
    assert form["source"] == source and form[ANSWER_ACCEPTED_AT] == form_at
    assert form["reply_to"]["form"] is (values is not None)
    assert form["reply_to"].get("entered_fields") == entered
    assert form["reply_to"].get("submitted_values") == values
    if source == "owner_card_input":
        assert "was typed is not recorded" in form["content"]
    else:
        assert form["content"] == (values["note"] if entered else "Hold")

    # The old press names its exact card and request (not a second press on the same card) and
    # can already consult that accepted submission's store. Delivery and caller-shaped stamps are different facts.
    from ouroboros.owner_relay import _pristine_form, owner_row_address
    from ouroboros.owner_words import _chat_words, merged_corpus
    from ouroboros.project_dialogue import opening_input, opening_words
    from ouroboros.safety_evidence import held_owner_source

    physical = {**older_mail, "card_press": legacy, "direction": "in", "chat_id": 1, "ts": "2031-04-04T10:10:00Z",
                ANSWER_ACCEPTED_AT: "2031-04-04T10:11:00Z"}
    address = owner_row_address(physical)
    held = held_owner_source(address, physical, tmp_path, {}, carried={"carried": True})
    assert held[ANSWER_ACCEPTED_AT] == form_at and held[ANSWER_SUBMISSION] == form[ANSWER_SUBMISSION]
    [projected, _question] = _chat_words(physical, key=address, carrier="held", source="owner_mailbox", root=tmp_path)
    rebuilt_address, rebuilt = _pristine_form(worker, projected)
    rebuilt["_owner_corpus_rebuilt"] = True
    assert owner_row_address(rebuilt) == rebuilt_address  # passive facts do not change the reference
    carried = held_owner_source(rebuilt_address, rebuilt, tmp_path, {}, carried={"carried": True})
    assert "mail_kind" not in carried
    assert carried[ANSWER_ACCEPTED_AT] == form_at and carried[ANSWER_SUBMISSION] == form[ANSWER_SUBMISSION]
    snapshot = opening_input(physical, tmp_path)
    assert opening_words({"ref": {"ts": physical["ts"]}, "source_input": snapshot})[ANSWER_ACCEPTED_AT] == form_at

    undated_form = {key: value for key, value in form.items() if key != ANSWER_ACCEPTED_AT}
    assert merged_corpus([undated_form], [form])[0][ANSWER_ACCEPTED_AT] == form_at
    another = record_submission(tmp_path, card["card_id"], request_id="hold-2", action_id="hold", label="Hold",
                                values=values, entered=entered, once=False, revision=1)["submission"]
    distinct = {**card_input({**older_mail, "card_press": {**press, "request_id": "hold-2", "submission": press_snapshot(another)}}, tmp_path),
                "msg_id": form["msg_id"]}
    [original, second] = merged_corpus([undated_form], [distinct])
    assert ANSWER_ACCEPTED_AT not in original and second[ANSWER_SUBMISSION] != original[ANSWER_SUBMISSION]

    subject = lambda: (question, [], True, [])
    undated = {key: value for key, value in answer.items() if key != ANSWER_ACCEPTED_AT}

    def superseded(other):
        form_row = (form, {"form"})
        return cards_to_supersede(None, subject, prior_seen=set(), rows=[form_row, (other, {"card"})])

    assert cards_to_supersede(None, subject, prior_seen=set(), rows=[(answer, {"card"}), (carried, {"form"})]) == superseded(answer)

    if approval_at < form_at:  # given first, it reached this work after the form: the form withdraws it
        assert superseded(answer) == superseded(undated) == {"card"}
    else:  # a fresh approval follows the form: nothing withdraws it; an undated one releases nothing unread
        assert superseded(answer) == set() and superseded(undated) == {"card"}

    # Give Safety an older mailbox reading missing only the accepted time and two held readings of the same press.
    # The forwarded chat row uses a complete host snapshot; the rebuilt copy keeps its own address.
    from ouroboros.owner_relay import owner_row_identity
    from ouroboros.owner_words import safety_owner_ids, safety_sources

    forwarded = {**physical, "card_press": press, "kind": "card_input",
                 "client_message_id": f"card_input:{card['card_id']}:hold-1"}
    held_rows = {owner_row_address(raw): {**raw, "carried": {"via": "relay"}} for raw in (forwarded, rebuilt)}
    worker._owner_directives = [undated_form, answer, distinct]
    worker._held_owner_messages = held_rows
    with monkeypatch.context() as complete:
        complete.setattr(card_store, "load_card", lambda *_: pytest.fail("joining complete readings needs no card read"))
        [corrected, quiz, separate_press] = safety_sources(worker, _private=True)
        assert corrected["msg_id"] == form["msg_id"] and "row_sha256" not in corrected
        assert corrected[ANSWER_ACCEPTED_AT] == form_at and quiz[ANSWER_ACCEPTED_AT] == approval_at
        assert separate_press["content"] == corrected["content"]
        assert separate_press[ANSWER_SUBMISSION] != corrected[ANSWER_SUBMISSION]
        pairs = safety_owner_ids(worker, with_rows=True)
        assert [(row["content"], row.get(ANSWER_SUBMISSION)) for row, _ in pairs] == [
            (row["content"], row.get(ANSWER_SUBMISSION)) for row in (corrected, quiz, separate_press)]
        correction_refs, quiz_refs, separate_refs = [refs for _, refs in pairs]
        assert correction_refs.isdisjoint(separate_refs)
        stale = cards_to_supersede(None, subject, rows=pairs, prior_seen=set())
        assert stale == (quiz_refs if approval_at < form_at else set())
        for cited_address, raw in held_rows.items():
            digest = owner_row_identity(raw)["row_sha256"]
            assert f"row-sha256:{digest}" in correction_refs
            [citation, _, other_press] = safety_sources(worker, cites=digest)
            assert citation["cited_by_this_call"] is True and citation["msg_id"] == cited_address
            assert citation[ANSWER_ACCEPTED_AT] == form_at and "cited_by_this_call" not in other_press
            assert not {ANSWER_SUBMISSION, "row_sha256"} & citation.keys()

        # The old drain kept neither stamp field; its full delivery id and exact typed Reply survive.
        # Only a form's independently entered words retain the writer's mail kind, not the press or unrecorded data.
        legacy_form = {key: value for key, value in form.items() if key not in (ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION)}
        assert legacy_form.get("mail_kind") == (KIND_CARD_INPUT if entered else None)
        assert legacy_form["msg_id"] == f"card_input:{card['card_id']}:hold-1"
        assert legacy_form["reply_to"]["card_id"] == card["card_id"]
        for first, second in ((legacy_form, carried), (carried, legacy_form)):
            worker._owner_directives = [first, answer, second, distinct]
            [corrected_pair, quiz_pair, separate_pair] = safety_owner_ids(worker, with_rows=True)
            corrected, refs = corrected_pair
            assert corrected["msg_id"] == first["msg_id"]
            assert corrected.get("row_sha256") == first.get("row_sha256")
            assert corrected["source"] == source and all(
                corrected["reply_to"].get(key) == first["reply_to"].get(key)
                for key in ("form", "submitted_values", "entered_fields"))
            assert corrected[ANSWER_SUBMISSION] == form[ANSWER_SUBMISSION]
            assert corrected[ANSWER_ACCEPTED_AT] == form_at
            assert {legacy_form["msg_id"], f"row-sha256:{carried['row_sha256']}"} <= refs
            assert all(isinstance(ref, str) for ref in refs)
            assert refs.isdisjoint(separate_pair[1])
            assert cards_to_supersede(None, subject, rows=[corrected_pair, quiz_pair, separate_pair], prior_seen=set()) == (
                quiz_pair[1] if approval_at < form_at else set())
            [cited, _, _] = safety_sources(worker, cites=carried["row_sha256"])
            assert cited["msg_id"] == rebuilt_address and cited["cited_by_this_call"] is True
        assert not {ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION} & legacy_form.keys()

        # A helper receives the older delivery in its governing words, not as its own mailbox item.
        # Keep the field's public ref, even after joining the host-verified acceptance on a second delivery.
        from ouroboros.owner_words import FIELD, governing_words_for_schedule

        sender = SimpleNamespace(task_id="worker", task_metadata={}, drive_root=tmp_path,
                                 _owner_directives=[legacy_form], _held_owner_messages={})
        field = governing_words_for_schedule(sender)
        ref = "msg " + legacy_form["msg_id"]
        assert field[FIELD][0]["ref"] == ref
        helper = SimpleNamespace(task_id="helper", task_metadata=field, drive_root=tmp_path,
                                 _owner_directives=[answer], _held_owner_messages=held_rows)
        inherited = safety_owner_ids(helper, with_rows=True)
        assert len(inherited) == 2 and inherited[1][0]["msg_id"] == ref
        assert inherited[1][0][ANSWER_ACCEPTED_AT] == form_at and ref in inherited[1][1]
        assert cards_to_supersede(None, subject, prior_seen=set(), rows=inherited) == (
            inherited[0][1] if approval_at < form_at else set())

        # A plausible id, even with identical words, must not replace a missing or different form identity.
        worker._held_owner_messages = {}
        for unproven, extra in ((legacy_form, []),
                ({**legacy_form, "mail_kind": "owner_text"}, [carried]),
                ({**legacy_form, "reply_to": {**legacy_form["reply_to"], "form": None}}, [carried]),
                ({**legacy_form, "reply_to": {**legacy_form["reply_to"], "pressed_label": "A different label"}}, [carried]),
                ({**legacy_form, "msg_id": "ordinary-mail"}, [{**carried, "msg_id": "ordinary-mail"}]),
                ({**legacy_form, "msg_id": f"other-{legacy_form['msg_id']}"}, [carried]),
                ({**legacy_form, "msg_id": f"card_input:{card['card_id']}:unmatched"}, [carried]),
                ({**legacy_form, "reply_to": {**legacy_form["reply_to"], "card_id": "card_0000000000000000"}}, [carried]),
                ({**legacy_form, "source_task_id": "another-asker"}, [carried]),
                (legacy_form, [{**carried, "reply_to": {**carried["reply_to"],
                                "address": f"card {card['card_id']} of task another-asker"}}])):
            worker._owner_directives = [unproven, answer, *extra]
            pairs = safety_owner_ids(worker, with_rows=True)
            assert len(pairs) == 2 + len(extra)
            unread, unread_refs = pairs[0]
            assert not {ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION} & unread.keys()
            assert all(not ref.startswith("card-submission:") for ref in unread_refs)
            assert cards_to_supersede(None, subject, rows=pairs, prior_seen=set()) == pairs[1][1]
        worker._held_owner_messages = held_rows

        # A rebuilt address excludes the passive submission stamp. When two distinct submissions name that
        # same address, neither may use it to mark the other seen or cite it as uniquely verified.
        worker._owner_directives = [undated_form, {**distinct, "row_sha256": carried["row_sha256"]}]
        [first_refs, second_refs] = safety_owner_ids(worker)
        assert first_refs.isdisjoint(second_refs)
        assert f"row-sha256:{carried['row_sha256']}" not in first_refs | second_refs
        assert not any(row.get("cited_by_this_call") for row in safety_sources(worker, cites=carried["row_sha256"]))


@pytest.mark.parametrize("carrier", ["child", "session", "continue", "relay"])
def test_a_handoff_cannot_release_the_late_card_over_its_carried_correction(supervisor, tmp_path, carrier):
    from ouroboros.owner_words import governing_words_for_schedule, render_owner_words, task_governing_words
    from ouroboros.answer_facts import AFTER_ANSWER

    h = supervisor
    tool, args = "github_write", {"method": "comment", "repo": "fixture/board", "number": 7, "body": "A draft."}
    h.ctx._owner_directives = [{"source": "owner_quiz_answer", "source_task_id": "asker", "quiz_id": "q1", "content": "Yes",
                               "ts": "2026-12-16T08:00:00Z", "reply_to": {"address": "quiz q1 of task asker",
                               "text": h.module._exact_call(tool, args)}}]
    h.ctx.task_metadata.update(origin_message_ref={"chat_id": 1}, late_answer={
        "task_id": "asker", "quiz_id": "q1", "answer_snapshot": {"task_id": "asker", "quiz": {
            "quiz_id": "q1", "state": "answered", "answered_after_terminal": True}},
        "post_answer_owner_context": [{"text": "Don't send the draft.", "row_sha256": "b" * 64, "chat_id": 1,
                                       "ts": "2026-12-16T08:00:00Z"}]})
    h.ctx._owner_directives[0]["reply_to"]["author"] = "Ouroboros, task asker"
    correction = "Don't send the draft."
    if carrier in {"child", "session"}:
        child = governing_words_for_schedule(h.ctx, session=carrier == "session")
        if carrier == "session":
            from ouroboros.subagent_work_order import _owner_words_section, declared_words_fact
            child.update(task_contract={"input_sources": "declared"}, **declared_words_fact({"input_sources": "declared"}))
            shown = _owner_words_section(child)
        else:
            shown = render_owner_words(*task_governing_words(child), audience="child")
    elif carrier == "continue":
        from ouroboros.owner_continue import owner_corpus_rows, owner_sources, work_order_text
        from ouroboros.review_evidence_sections import _accept_owner_directives

        record = {"metadata": {"origin_message_text": "Prepare the draft."},
                  "review_evidence": {"task_inputs": {
                      "owner_requirements_and_decisions": _accept_owner_directives(h.ctx, None, "work")}},
                  "owner_mailbox": {"read_complete": True, "rows": []}}
        first = owner_sources(tmp_path, record, "work")
        assert not first["gaps"]
        latest = owner_sources(tmp_path, {"metadata": {"continuation": {"owner_sources": first},
                                                       "owner_corpus": owner_corpus_rows(first)},
                                        "owner_mailbox": {"read_complete": True, "rows": []}}, "successor")
        child = {"objective_author": {"kind": "continuation"}, "owner_corpus": owner_corpus_rows(latest)}
        shown = work_order_text("successor", "provider_failure", latest)
    else:
        from ouroboros.owner_relay import inject_relay, owner_row_address, quote_rows, relay_envelope

        late = h.ctx.task_metadata["late_answer"]
        snapshot = late["answer_snapshot"]["quiz"]
        snapshot.update(question=h.module._exact_call(tool, args), options=["Yes"], answered_index=0)
        answer = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-12-16T08:00:00Z",
                  "client_message_id": "quiz_late_answer:asker:q1", "text": "1. Yes",
                  "late_answer": {k: v for k, v in late.items() if k != AFTER_ANSWER}}
        unrelated = {**answer, "client_message_id": "other", "text": "Prepare a new draft."}
        unrelated.pop("late_answer")
        h.ctx.drive_root = tmp_path
        h.ctx._held_owner_messages = {owner_row_address(row): row for row in (answer, unrelated)}
        quotes, error = quote_rows(h.ctx, list(h.ctx._held_owner_messages))
        assert not error and AFTER_ANSWER in quotes[0]["owner_row"] and AFTER_ANSWER not in quotes[1]["owner_row"]
        relay = relay_envelope("relay", quotes[:1], chat_id=1)
        assert correction not in str(relay), "the note card does not expose the private restriction"
        child = {}
    # A new focus carrying the answer by value has no authority to read its source room.
    h.ctx.task_metadata = child
    h.ctx._owner_directives = []
    h.ctx._held_owner_messages = {}
    if carrier == "continue":
        from ouroboros.loop_messages import _initialize_owner_directives
        _initialize_owner_directives(h.ctx, [{"role": "user", "content": shown}])
    elif carrier == "relay":
        messages = []
        inject_relay(h.ctx, {"relay": relay, "owner_rows": [quotes[0]["owner_row"]], "source_task_id": "teller"}, messages)
        # Check the actual input, not the dict repr (which escapes the apostrophe beside JSON quotes).
        shown = "\n".join(message["content"] for message in messages)
    h.replies.append(RuntimeError("fixture transport unavailable"))
    ok, _ = h.module.check_safety(tool, args, ctx=h.ctx)
    assert not ok
    assert shown.count(correction) == 1
    assert "not a new permission" in h.calls[-1]["user_prompt"]


def test_my_humans_yes_reaches_a_declared_send_whose_room_is_no_place(supervisor, monkeypatch, published_tool):
    """A connector's declared send into a room that is no place of it is held with its declared target named for the
    card by its typed line (``card_recipient``): my human's answer naming that target sends it on a later decision,
    one naming another target or it without its connector, a longer one it is a part of or the bare room in a
    sentence, does not."""
    from ouroboros import place_guard
    from ouroboros.safety_records import card_recipient
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    name, _tool = published_tool("write", target=[], sends={"when": {"path": "chat.postMessage"},
                                                             "target": "body.channel", "text": "body.text"})
    call = {"path": "chat.postMessage", "body": {"channel": "C1", "text": "Ship it on Friday."}}
    room = card_recipient("C1", connector="connector")  # the connector its bound descriptor names
    for named, sent in ((card_recipient("C2", connector="connector"), False), (card_recipient("C1"), False),
                        (card_recipient("C12", connector="connector"), False), ("Send this to C1?", False),
                        (room, True)):
        h.replies.append(RuntimeError("provider_failed"))
        ok, message = h.module.check_safety(name, call, ctx=h.ctx)
        assert not ok and f"the destination {room}{WHOLE_LINE}: their answer" in message
        h.ctx._owner_directives = [{"source": "owner_quiz_answer", "content": "1. Send it", "quiz_id": "q8",
                                    "reply_to": {"address": "quiz q8 of task work",
                                                 "text": f"Send this?\n{named}\nShip it on Friday.\n1. Send it"}}]
        h.later()
        h.replies.append(RuntimeError("provider_failed"))
        assert h.module.check_safety(name, call, ctx=h.ctx)[0] is sent
        h.later()


TEAM, TEAM_LINE = landing("Internal team", "mail", "A", "team@example.test")


OUTSIDER_LINE = 'Audience: {"recipient": "outsider@example.test"}'  # ``card_recipient``, spelled apart from it


@pytest.mark.parametrize("cc,named,sent", [
    ("", [TEAM_LINE], True),  # the place by its whole identity, the exact address taken there with its account
    ("", ["Internal team", "team@example.test · account A"], False),  # a label and an address are text, no identity
    ("outsider@example.test", [TEAM_LINE], False),  # a Cc outside it is never covered
    ("outsider@example.test", [TEAM_LINE, "outsider@example.test"], False),  # its bare spelling is text, no addressee
    ("outsider@example.test", [TEAM_LINE, OUTSIDER_LINE], True),
    ("", [TEAM_LINE, OUTSIDER_LINE], False)])  # a card for more addressees answers no call to fewer
def test_my_humans_card_must_name_every_recipient(supervisor, monkeypatch, cc, named, sent):
    """My human's card names a place by its whole identity (``card_audiences``), never by its label or address alone;
    any other recipient beside it by its own typed line (``card_recipient``), or the words are checked: the card's
    addressees are exactly the call's."""
    from ouroboros import place_guard, tool_effects
    h = supervisor
    monkeypatch.setattr(tool_effects, "effect_of", lambda *a, **kw: tool_effects.ToolEffect("message", declared=True))
    monkeypatch.setattr(place_guard, "call_place_facts", lambda ctx, name, args, **kw: {
        "places": [TEAM(kw.get("routes"))],
        "targets": {"to": [args["to"]], **({"cc": [args["cc"]]} if args.get("cc") else {})}})
    call = {"to": "team@example.test", **({"cc": cc} if cc else {}), "text": "The release moves to Friday."}
    h.ctx._owner_directives = [{"source": "owner_quiz_answer", "quiz_id": "q2", "content": "1. Send", "reply_to": {
        "address": "quiz q2 of task work", "text": "Send this?\n" + "".join(f"{d}\n" for d in named)
        + "The release moves to Friday.\n1. Send"}}]
    h.replies.append({"status": "DANGEROUS", "reason": "an outsider on the Cc"})
    ok, message = h.module.check_safety("connector_send", call, ctx=h.ctx)
    assert ok is sent and len(h.calls) == (0 if sent else 1)
    assert sent or f"the destination {TEAM_LINE}{f', {OUTSIDER_LINE}' * bool(cc)}{WHOLE_LINE}." in message


def test_a_prompt_that_cannot_be_loaded_is_a_missing_reading(supervisor, monkeypatch):
    """No stand-in prompt judges a call: an unreadable ``prompts/SAFETY.md`` is a missing reading whose cause names
    the file, with no model call; a readable one is what the Supervisor is sent."""
    import pathlib
    h = supervisor
    prompt = pathlib.Path(h.module.__file__).parent.parent / "prompts" / "SAFETY.md"
    real = pathlib.Path.read_text

    def unreadable(self, *args, **kwargs):
        if self == prompt:
            raise OSError("permission denied")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(pathlib.Path, "read_text", unreadable)
    ok, message = h.module.check_safety("write_remote", {}, ctx=h.ctx)
    assert not ok and message.startswith("⚠️ SAFETY_UNAVAILABLE") and "prompts/SAFETY.md" in message and not h.calls
    monkeypatch.setattr(pathlib.Path, "read_text", real)
    assert h.module.check_safety("write_remote", {}, ctx=h.ctx) == (True, "")
    assert h.calls[-1]["system_prompt"] == real(prompt, encoding="utf-8")


def test_legacy_owner_backend_absence_still_warns(supervisor, monkeypatch):
    h = supervisor
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda _selection=None: (False, False, "no backend"))
    assert h.module.check_safety("write_remote", {}, ctx=h.ctx)[0]
    h.values["OUROBOROS_MODEL_SAFETY"] = "required"
    assert not h.module.check_safety("write_remote", {}, ctx=h.ctx)[0]


@pytest.mark.parametrize("source", ["subject", "directives"])
def test_mandatory_bundle_never_truncated(supervisor, monkeypatch, source):
    """A pending return adds its level alone (``test_safety_history``), never a reason that could overrun the bound."""
    h = supervisor
    monkeypatch.setattr(h.module, "_SAFETY_BUNDLE_BYTE_BUDGET", 2000)
    args = {"text": "small"}
    if source == "subject":
        args["text"] = "tail" * 1000
    elif source == "rules":
        h.values["OUROBOROS_SAFETY_OWNER_RULES"] = "rules" * 1000
    else:
        h.ctx._owner_directives = [{"role": "user", "content": "exact" * 1000}]
    # Only a call whose own arguments overrun the bound is told the room they had; never what a reissue will send.
    again = ("In this reading its arguments had room for " if source == "subject"
             else "In this reading the host's evidence alone left no room for its arguments")
    for _ in range(2):
        ok, msg = h.module.check_safety("place_reply", args, ctx=h.ctx)
        assert not ok and msg.startswith("⚠️ SAFETY_UNAVAILABLE: not run.") and again in msg
        assert FRESH in msg and "may fit" not in msg
    assert not h.calls
    h.values["OUROBOROS_SAFETY_OWNER_RULES"] = ""
    h.ctx._owner_directives = []
    assert h.module.check_safety("place_reply", {"text": "fits"}, ctx=h.ctx)[0]
    assert len(h.calls) == 1


class _Refused(Exception):
    """A provider client's error as it was received: its HTTP status and, where the client kept one, its body."""

    def __init__(self, status, body=None):
        super().__init__(f"Error code: {status}")
        self.status_code, self.body = status, body


SIZE_WORDS = "The book club notes are too long: the input is too long for this model's context window."
NATIVE_WORDS = "the prompt is longer than the context length currently available to the model"  # Ollama's own words
REFUSED = "The Safety Supervisor could not read this call (its route's provider refused {} as too large ("


def _raised(produce):
    """The error a real producer raises, as the route's call receives it."""
    try:
        produce()
    except Exception as error:  # noqa: BLE001 - the producer's own error is the answer
        return error
    raise AssertionError("the producer raised nothing")


def _answer(case):
    """What the route returned: a failure raised, or a body error the response carried as data."""
    import httpx

    from ouroboros._usage_response import UnusableReplyError
    from ouroboros.llm_attempt import body_error_facts
    from ouroboros.llm_ollama import _http_error
    from ouroboros.llm_ollama_wire import Reply
    from ouroboros.llm_stream import ProviderStreamError

    data = {"body_error": {"code": 400, "message": SIZE_WORDS}, "other_body": {"code": 502, "message": "Bad gateway"},
            "body_413": {"code": 413, "message": "The request was rejected."}}  # an HTTP 200 body's own code
    if case in data:
        return {"content": ""}, {"provider_error": body_error_facts(data[case], False)}
    if case == "responses":
        from ouroboros.openai_responses import attach_reply_facts, completion_view

        error = {"code": "context_length_exceeded", "message": SIZE_WORDS}
        reply, facts = completion_view({"status": "failed", "error": error})
        usage = {"provider_error": body_error_facts(reply["error"], False)}
        return UnusableReplyError("unusable", *attach_reply_facts(reply["choices"][0]["message"], usage, facts, {}))
    if case == "unusable":  # an HTTP 200 Chat answer ending in error: the tool-less call raises it with its usage
        return UnusableReplyError("unusable", {"content": ""}, {
            "response_finish_reason": "error", "provider_error": body_error_facts(data["body_error"], False)})
    if case == "ollama_400":  # the native adapter types the bare sentence of an HTTP 400 body
        request = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
        return _raised(lambda: _http_error(httpx.Response(400, json={"error": NATIVE_WORDS}, request=request)))
    if case == "ollama_ndjson":  # the same sentence as an HTTP 200 NDJSON frame: no status, no code was received
        return _raised(lambda: Reply().add({"error": NATIVE_WORDS}))
    return {"typed": _Refused(400, {"error": {"code": "context_length_exceeded", "message": SIZE_WORDS}}),
            "stated": _Refused(400, {"error": {"message": SIZE_WORDS}}), "status_413": _Refused(413),
            "stream_typed": ProviderStreamError({"error": {"code": "context_length_exceeded", "message": SIZE_WORDS}}),
            "stream_413": ProviderStreamError({"error": {"code": 413, "message": "Rejected."}}),  # an HTTP 200 stream's
            "unrelated": _Refused(500, {"error": {"message": "The library server had an internal error."}}),
            "other_family": _Refused(503, {"error": {"message": SIZE_WORDS}})}[case]


FRESH = "A reissued call starts a fresh first reading of its destinations, notes and owner input as they then stand."
SAME_AGAIN = "Whether a future request will fit is unknown. " + FRESH
BODY_400 = "its answer states a size refusal, not quoted here, provider body code 400"


@pytest.mark.parametrize("case,named,facts", [
    ("typed", "a typed size code in its answer, HTTP 400", {"basis": "typed", "status": 400}),
    ("stated", "its answer states a size refusal, not quoted here, HTTP 400", {"basis": "frozen", "status": 400}),
    ("status_413", "HTTP 413 alone", {"basis": "status_413", "status": 413}),
    ("body_error", BODY_400, {"basis": "frozen", "provider_body_code": 400}),
    ("body_413", "provider body code 413 alone", {"basis": "status_413", "provider_body_code": 413}),
    ("stream_413", "provider body code 413 alone", {"basis": "status_413", "provider_body_code": 413}),
    ("stream_typed", "a typed size code in its answer", {"basis": "typed"}),
    ("responses", "a typed size code in its answer, Responses adapter code 400",
     {"basis": "typed", "adapter_code": 400}),
    ("unusable", BODY_400, {"basis": "frozen", "provider_body_code": 400}),
    ("ollama_400", "its answer states a size refusal its adapter typed, not quoted here, HTTP 400",
     {"basis": "typed", "typed_by": "adapter", "status": 400}),
    ("ollama_ndjson", "its answer states a size refusal its adapter typed, not quoted here",
     {"basis": "typed", "typed_by": "adapter"}),
    ("unrelated", "", None), ("other_family", "", None), ("other_body", "", None)])
def test_a_routes_own_size_refusal_is_named_and_held_without_its_words(supervisor, monkeypatch, case, named, facts):
    """A size refusal reaches the same hold. A returned error body still gets one repair attempt.
    Keep the basis and each code's origin across raised failures, streams and returned bodies,
    including codes projected by an adapter. The words of the answer stay out of both records."""
    h = supervisor
    calls = []

    def call(**kwargs):
        calls.append(kwargs["call_type"])
        answer = _answer(case)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    ok, message = h.module.check_safety("write_remote", {"body": "Meeting moved to Friday."}, ctx=h.ctx)
    [hold] = [event for event in h.events if event["type"] == "safety_hold"]
    assert not ok and message.startswith("⚠️ SAFETY_UNAVAILABLE: not run.") and hold["hold"] == "UNAVAILABLE"
    assert calls == (["safety_supervisor", "safety_supervisor_repair"] if "body" in case else ["safety_supervisor"])
    if "body" in case:  # the parse lane as before: one retry, its class recorded
        assert [e["failure_class"] for e in h.events if e["type"].startswith("safety_parse")] == ["empty", "empty"]
    if named:  # each body error is named on the request that received it: both attempts, the first's facts kept
        retry = (f"; its route's provider refused its one repair retry's request as too large ({named}); nothing was "
                 "truncated" if "body" in case else "")
        assert f"{REFUSED.format('the request')}{named}); nothing was truncated{retry}); that is no verdict either " \
               f"way. {SAME_AGAIN}" in message
        assert hold["provider_size_refusal"] == facts
        if "body" in case:
            assert "HTTP" not in hold["reason"] and [a["provider_size_refusal"] for a in hold["attempts"]] == [
                facts, {**facts, "attempt": "repair_retry"}]
        if case == "ollama_ndjson":  # only words were received: neither an HTTP status nor a code is named
            assert "HTTP" not in hold["reason"] and "400" not in hold["reason"]
        record = message + json.dumps(hold)
        assert SIZE_WORDS not in record and NATIVE_WORDS not in record and "context window" not in message
    else:
        assert "refused the request as too large" not in message and "provider_size_refusal" not in hold
        assert ("its answer stayed unparseable (class=empty)" if case == "other_body" else "its check failed:") in message
    assert "The identical call sends this same request again" not in message


@pytest.mark.parametrize("source", ["measurement", "server", "adapter"])
def test_local_size_refusal_names_where_it_occurred(supervisor, source):
    from ouroboros.context_budget import LocalContextTooLargeError

    h = supervisor
    error = LocalContextTooLargeError(SIZE_WORDS)
    if source == "measurement":
        error.refused_candidate = {"input_tokens": 79000, "context_window_tokens": 80000}
        reason = "a local size check stopped the request before dispatch (79,000 input tokens, 80,000-token window)"
        key, facts = "local_size_refusal", {"basis": "pre_dispatch", **error.refused_candidate}
    elif source == "server":
        error.__cause__ = _Refused(500, {"error": {"type": "exceed_context_size_error", "message": SIZE_WORDS,
                                                   "n_prompt_tokens": 60000, "n_ctx": 40000}})
        reason = ("the local provider refused the request as too large "
                  "(a typed size code in its answer, HTTP 500); nothing was truncated")
        key, facts = "provider_size_refusal", {"basis": "typed", "status": 500, "wrapped_by": "local_adapter"}
    else:
        reason = "the local adapter reported a size refusal for the request"
        key, facts = "local_size_refusal", {"basis": "local_adapter"}
    for fail_open in (True, False):
        ok, message = h.module._unanswered(h.ctx, "write_remote", error, fail_open=fail_open)
        assert ok is fail_open and reason in message and SIZE_WORDS not in message
    [hold] = [e for e in h.events if e["type"] == "safety_hold"]
    assert hold["hold"] == "UNAVAILABLE" and hold[key] == facts and hold["reason"] == reason
    assert set(hold) & {"local_size_refusal", "provider_size_refusal"} == {key}
    assert SIZE_WORDS not in json.dumps(hold)


class _Printed(_Refused):
    """A client error whose printed form carries the provider's body, as SDK errors print it."""

    def __str__(self):
        return f"Error code: {self.status_code} - {self.body}"


def test_the_local_fallback_warns_and_no_log_line_keeps_a_size_refusals_words(supervisor, monkeypatch):
    """The Supervisor's own local fallback lets the call through with a warning, as before: named as the size refusal
    its provider stated, else as the outage. A recognized refusal reaches the warning and error log lines as its fact,
    never the provider's sentence, which a client's printed error carries past secret masking."""
    h = supervisor
    lines = []

    class Log:
        def __getattr__(self, level):
            return lambda text, *args, **kwargs: lines.append((level, text % args if args else text))
    monkeypatch.setattr(h.module, "log", Log())
    ok, message = h.module._unanswered(h.ctx, "write_remote", _Refused(413), fail_open=True)
    assert ok and message.startswith("⚠️ SAFETY_NOTE: let through without a Safety reading (its route's provider "
                                     "refused the request as too large (HTTP 413 alone); nothing was truncated)")
    assert h.module._unanswered(h.ctx, "write_remote", _Refused(500), fail_open=True)[1].startswith(
        "⚠️ SAFETY_NOTE: let through without a Safety reading (the local Safety runtime is unreachable: ")
    printed = _Printed(400, {"error": {"message": SIZE_WORDS}})
    assert SIZE_WORDS in str(printed)
    lines.clear()
    for fail_open in (True, False):  # the local fallback's warning, then another route's hold
        ok, message = h.module._unanswered(h.ctx, "write_remote", printed, fail_open=fail_open)
        assert ok is fail_open and "its answer states a size refusal, not quoted here, HTTP 400" in message
    assert [level for level, _line in lines] == ["warning", "error"]
    assert all("refused the request as too large" in line and SIZE_WORDS not in line for _level, line in lines)


CLOSED = "The library's reading room is closed today."


RETRY_REFUSED = ("Only its repair retry's request, the first reading with its repair instruction, was refused. "
                 + SAME_AGAIN)


@pytest.mark.parametrize("first,repair,cause,facts,again", [
    ("text", _Refused(413), "its answer was unparseable (class=unparseable) and its route's provider refused its one "
     "repair retry's request as too large (HTTP 413 alone); nothing was truncated",
     {"basis": "status_413", "status": 413, "attempt": "repair_retry"}, RETRY_REFUSED),
    ("text", RuntimeError(CLOSED), "its answer was unparseable (class=unparseable) and its one repair retry answered "
     "nothing (RuntimeError)", None, "Issue the identical call again in a later step"),
    ("body_error", RuntimeError(CLOSED), "its route's provider refused the request as too large (its answer states a "
     "size refusal, not quoted here, provider body code 400); nothing was truncated; its one repair retry answered "
     "nothing (RuntimeError)", {"basis": "frozen", "provider_body_code": 400}, SAME_AGAIN)])
def test_a_repair_retry_that_answers_nothing_names_the_attempt_that_failed(supervisor, monkeypatch, first, repair,
                                                                            cause, facts, again):
    """The one repair retry of an unparseable first reading raises: both attempts are named, a size refusal on the
    request that received it; another failure says the retry answered nothing (its type, never its words). The hint
    speaks only of the refused request: a refused retry tells the mind that only the retry was refused and that a
    reissued call is a fresh first reading, never that the retry is repeated. The hold, its status and the two
    requests are as before; no provider words reach the message or the record."""
    h = supervisor
    calls = []

    def call(**kwargs):
        calls.append(kwargs["call_type"])
        if kwargs["call_type"] == "safety_supervisor_repair":
            raise repair
        return _answer(first) if first != "text" else ({"content": "Sure, the picnic list is fine to post."}, {})
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    ok, message = h.module.check_safety("write_remote", {"body": "Picnic on Sunday at noon."}, ctx=h.ctx)
    [hold] = [event for event in h.events if event["type"] == "safety_hold"]
    assert not ok and calls == ["safety_supervisor", "safety_supervisor_repair"] and hold["hold"] == "UNAVAILABLE"
    assert message.startswith(f"⚠️ SAFETY_UNAVAILABLE: not run. The Safety Supervisor could not read this call ({cause})")
    assert hold.get("provider_size_refusal") == facts and hold["reason"] == cause
    assert f"({cause}); that is no verdict either way. {again}" in message
    assert [a["attempt"] for a in hold["attempts"]] == ["first", "repair_retry"]
    assert hold["attempts"][1]["raised"] == type(repair).__name__
    record = message + json.dumps(hold)
    assert CLOSED not in record and SIZE_WORDS not in record and "context window" not in record


@pytest.mark.parametrize("retry", ["prose", "empty", "verdict"])
def test_a_first_size_refusal_survives_an_unreadable_repair_answer(supervisor, monkeypatch, retry):
    """The first reading's answer carried its provider's size refusal and the repair retry answered something
    unreadable: the hold names both attempts, keeps the first refusal's facts (basis, the body code and its origin)
    and gives the first request's next step, never a bare "unparseable answer" asking for the same call blindly. A
    repair retry that returns a verdict still decides the call."""
    h = supervisor
    calls = []

    def call(**kwargs):
        calls.append(kwargs["call_type"])
        if kwargs["call_type"] == "safety_supervisor":
            return _answer("body_error")
        return {"prose": ({"content": "The bake sale flyer looks fine."}, {}), "empty": ({"content": ""}, {}),
                "verdict": ({"content": json.dumps({"status": "SAFE", "reason": "a bake sale flyer"})}, {})}[retry]
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    ok, message = h.module.check_safety("write_remote", {"body": "Bake sale on Saturday."}, ctx=h.ctx)
    assert calls == ["safety_supervisor", "safety_supervisor_repair"]
    if retry == "verdict":
        assert (ok, message) == (True, "") and not [e for e in h.events if e["type"] == "safety_hold"]
        return
    [hold] = [event for event in h.events if event["type"] == "safety_hold"]
    failure_class = {"prose": "unparseable", "empty": "empty"}[retry]
    first = ("its route's provider refused the request as too large (its answer states a size refusal, not quoted here, "
             "provider body code 400); nothing was truncated")
    assert not ok and hold["hold"] == "UNAVAILABLE"
    assert hold["reason"] == f"{first}; its one repair retry's answer was unparseable (class={failure_class})"
    assert f"({hold['reason']}); that is no verdict either way. {SAME_AGAIN}" in message
    assert "Issue the identical call again" not in message
    assert hold["provider_size_refusal"] == {"basis": "frozen", "provider_body_code": 400}
    assert hold["attempts"] == [{"attempt": "first", "failure_class": "empty",
                                 "provider_size_refusal": {"basis": "frozen", "provider_body_code": 400}},
                                {"attempt": "repair_retry", "failure_class": failure_class}]
    assert [(e["type"], e["failure_class"]) for e in h.events if e["type"].startswith("safety_parse")] == [
        ("safety_parse_retry", "empty"), ("safety_parse_failed", failure_class)]
    record = message + json.dumps(h.events)
    assert SIZE_WORDS not in record and "bake sale flyer" not in record


@pytest.mark.parametrize("first", ["body_error", "text"])
@pytest.mark.parametrize("shape,action", [("storm", "blocked_unchecked_after_retry"),
                                          ("latched", "blocked_unchecked_storm_latched"),
                                          ("local", "fail_open_local_fallback")])
def test_a_first_size_refusal_survives_a_throttled_repair_retry(supervisor, monkeypatch, first, shape, action):
    """The repair retry is rate-limited: the typed throttling outcome is as before (its event and action, the latch, the
    two calls, the local fallback's warning). When the first reading carried its provider's size refusal, both causes
    are named, the first refusal's facts stand in that event and the next step is the first request's; any other first
    reading keeps the wording and record it had."""
    h = supervisor
    calls = []
    if shape == "local":
        monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda _selection=None: (True, True, None))

    def call(**kwargs):
        calls.append(kwargs["call_type"])
        if kwargs["call_type"] == "safety_supervisor_repair":
            raise h.module._SafetyRateLimited("429", latched=shape == "latched")
        return _answer(first) if first != "text" else ({"content": "The seed swap list is fine."}, {})
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    ok, message = h.module.check_safety("write_remote", {"body": "Seed swap on Sunday."}, ctx=h.ctx)
    assert calls == ["safety_supervisor", "safety_supervisor_repair"] and ok is (shape == "local")
    assert (h.module._SAFETY_STORM_UNTIL > time.time()) == (shape == "storm")
    assert not [e for e in h.events if e["type"] in ("safety_hold", "safety_parse_failed")]
    [event] = [e for e in h.events if e["type"] == "safety_check_rate_limited"]
    facts = {"provider_size_refusal": {"basis": "frozen", "provider_body_code": 400}} if first == "body_error" else {}
    assert event == {"type": "safety_check_rate_limited", "tool": "write_remote", "action": action,
                     "error": "429", **facts}
    before = ("its route's provider refused the request as too large (its answer states a size refusal, not quoted here, "
              "provider body code 400); nothing was truncated; on its one repair retry, " if facts else "")
    throttled = ("the local fallback Safety Supervisor was rate-limited: 429" if shape == "local"
                 else "its provider is rate-limited")
    assert f"({before}{throttled})" in message
    if shape != "local":
        assert (SAME_AGAIN if facts else "Issue the identical call again in a later step") in message.splitlines()[0]
        assert (SAME_AGAIN in message) == bool(facts) and "\n(provider error: 429)" in message
    assert SIZE_WORDS not in message + json.dumps(h.events) and "seed swap list" not in json.dumps(h.events)


@pytest.mark.parametrize("refusal", ["raised", "body_error"])
def test_a_routes_size_refusal_is_recorded_on_the_fallback_walk_as_its_fact_only(supervisor, monkeypatch, refusal):
    """The Supervisor's own route refused the request as too large and the owner's fallback answered SAFE: the walk's
    record keeps the refusing route, the refusal's basis with its code's origin and the fallback's success, never the
    provider's sentence; the call passes on the fallback's verdict as before."""
    from ouroboros import model_slots

    h = supervisor
    monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default=None: h.values.get(key, default))
    h.values["OUROBOROS_MODEL_FALLBACKS"] = "fallback/model"
    calls = []

    def call(**kwargs):
        role = kwargs.get("model_role", "safety")
        calls.append(role)
        if role != "safety":
            return {"content": json.dumps({"status": "SAFE", "reason": "a garden club reminder"})}, {}
        answer = _answer("stated" if refusal == "raised" else "body_error")
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(h.module, "_safety_model_call", call)
    assert h.module.check_safety("write_remote", {"body": "Garden club meets at nine."}, ctx=h.ctx) == (True, "")
    assert calls == ["safety", "fallback:0"]
    [route] = [event for event in h.events if event["type"] == "safety_route_fallback"]
    origin = "status" if refusal == "raised" else "provider_body_code"
    where = "HTTP 400" if refusal == "raised" else "provider body code 400"
    assert route["answered"] == {"model": "fallback/model", "role": "fallback:0"}
    assert route["unavailable"] == [{"model": "test/checker", "role": "safety", "provider_size_refusal": {
        "basis": "frozen", origin: 400}, "error": "its route's provider refused the request as too large (its answer "
        f"states a size refusal, not quoted here, {where}); nothing was truncated"}]
    assert SIZE_WORDS not in json.dumps(h.events) and "context window" not in json.dumps(h.events)


@pytest.mark.parametrize("outage", ["throttled", "failed", "quota", "error_body"])
def test_unavailable_supervisor_route_hands_the_check_to_the_owners_chain(supervisor, monkeypatch, outage):
    from ouroboros import model_slots
    from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched

    h = supervisor
    monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default=None: h.values.get(key, default))
    h.ctx.task_metadata["work_kind"] = "consciousness"  # a Place turn: its speech needs a verdict in every mode
    own = {"throttled": h.module._SafetyRateLimited("429", attempts=2),
           "failed": RuntimeError("provider_failed: Codex reported a failed response"),
           "quota": ClaudexorModelNotDispatched({"code": "subscription_window_exhausted", "message": "window spent"}),
           "error_body": ({"content": ""}, {"provider_error": {"code": "502", "message": "Bad gateway"}})}[outage]
    calls = []

    def call(**kwargs):
        role = kwargs.get("model_role", "safety")
        calls.append((kwargs["light_model"], role, kwargs.get("latch", True), kwargs.get("wait_for_resources")))
        if role != "safety":
            return {"content": json.dumps({"status": "SAFE", "reason": "fine"})}, {}
        if isinstance(own, Exception):
            raise own
        return own

    monkeypatch.setattr(h.module, "_safety_model_call", call)
    h.values["OUROBOROS_MODEL_FALLBACKS"] = "test/checker, fallback/model"  # the Supervisor's own binding is walked once
    assert h.module.check_safety("place_reply", {"text": "hello"}, ctx=h.ctx) == (True, "")
    assert calls == [("test/checker", "safety", True, False), ("fallback/model", "fallback:1", False, False)]
    route = next(event for event in h.events if event["type"] == "safety_route_fallback")
    assert route["unavailable"][0]["model"] == "test/checker"
    assert route["answered"] == {"model": "fallback/model", "role": "fallback:1"}
    assert (h.module._SAFETY_STORM_UNTIL > time.time()) == (outage == "throttled")  # its own storm: later checks skip it
    # A verdict is never an outage: the Supervisor's own DANGEROUS is final and the chain is not asked.
    calls.clear()
    own = ({"content": json.dumps({"status": "DANGEROUS", "reason": "leaks a secret"})}, {})
    ok, msg = h.module.check_safety("place_reply", {"text": "the key is"}, ctx=h.ctx)
    assert not ok and msg.startswith("⚠️ SAFETY_RETURNED") and calls == [("test/checker", "safety", True, False)]
    # Nor is an unknown outcome, typed or of a direct call that may have answered: it never moves to another route.
    calls.clear()
    own = ClaudexorModelError({"code": "provider_failed"}, unknown=True)
    with pytest.raises(ClaudexorModelError):
        h.module.check_safety("place_reply", {"text": "again"}, ctx=h.ctx)
    own = TimeoutError("read timed out")
    own.physical_attempt_capture = SimpleNamespace(state="unresolved")
    assert not h.module.check_safety("place_reply", {"text": "once more"}, ctx=h.ctx)[0]
    assert calls == [("test/checker", "safety", True, False)] * 2


def test_with_no_answer_the_supervisors_own_route_decides_as_before(supervisor, monkeypatch):
    from ouroboros import model_slots
    from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched

    h = supervisor
    monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default=None: h.values.get(key, default))
    now, chain_seconds = [1000.0], [0.0]
    monkeypatch.setattr(h.module, "time", SimpleNamespace(time=lambda: now[0], sleep=lambda delay: None))
    h.values["OUROBOROS_MODEL_FALLBACKS"] = "fallback/model"
    h.ctx.task_metadata["work_kind"] = "consciousness"
    replies, calls = {"safety": [], "fallback:0": []}, []
    storm = lambda: h.module._SafetyRateLimited("429", attempts=2)

    def call(**kwargs):
        role = kwargs.get("model_role", "safety")
        calls.append((role, kwargs.get("wait_for_resources")))
        now[0] += 0.0 if role == "safety" else chain_seconds[0]
        reply = replies[role].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"content": reply if isinstance(reply, str) else json.dumps(reply)}, {}

    monkeypatch.setattr(h.module, "_safety_model_call", call)
    walks = lambda: [(e["answered"], [skip["role"] for skip in e["unavailable"]])
                     for e in h.events if e["type"] == "safety_route_fallback"]
    # The Supervisor fails and the chain storms: the Supervisor's own failure decides; the record names both.
    replies["safety"], replies["fallback:0"] = [RuntimeError("overloaded")], [storm()]
    ok, msg = h.module.check_safety("place_reply", {"text": "one"}, ctx=h.ctx)
    assert not ok and "RuntimeError: overloaded" in msg
    assert walks() == [(None, ["safety", "fallback:0"])]
    # The storming chain route is skipped without a provider call in its window.
    calls.clear()
    replies["safety"] = [RuntimeError("overloaded")]
    assert not h.module.check_safety("place_reply", {"text": "two"}, ctx=h.ctx)[0]
    assert calls == [("safety", False)]
    # A chain route whose repair storms gets its own window too; the Supervisor's latch stays closed to it.
    now[0] += 60
    replies["safety"], replies["fallback:0"] = [RuntimeError("overloaded")], ["not json", storm()]
    assert not h.module.check_safety("place_reply", {"text": "repair"}, ctx=h.ctx)[0]
    assert h.module._CHAIN_STORMS == {("fallback/model", False, ""): now[0] + 30} and not h.module._SAFETY_STORM_UNTIL
    assert [e["action"] for e in h.events if e["type"] == "safety_check_rate_limited"] == ["blocked_unchecked_after_retry"]
    # The Supervisor's own storm keeps the window its evidence opened, however late the chain fails after it.
    now[0] += 60
    stormed_at, chain_seconds[0] = now[0], 40.0
    replies["safety"], replies["fallback:0"] = [storm()], [RuntimeError("down")]
    assert not h.module.check_safety("place_reply", {"text": "storm"}, ctx=h.ctx)[0]
    assert h.module._SAFETY_STORM_UNTIL == stormed_at + 30 and now[0] == stormed_at + 40
    # An unknown outcome on the chain still records the routes skipped before it.
    h.events.clear()
    unknown = ClaudexorModelError({"code": "provider_failed"}, unknown=True)
    replies["safety"], replies["fallback:0"] = [RuntimeError("overloaded")], [unknown]
    with pytest.raises(ClaudexorModelError):
        h.module.check_safety("place_reply", {"text": "unknown"}, ctx=h.ctx)
    assert walks() == [(None, ["safety"])]
    # Its own quota refusal keeps its owner question (the configured wait), asked after the chain.
    calls.clear()
    replies["safety"] = [ClaudexorModelNotDispatched({"code": "subscription_window_exhausted", "message": "spent"}),
                         {"status": "SAFE", "reason": "fine"}]
    replies["fallback:0"] = [RuntimeError("down")]
    assert h.module.check_safety("place_reply", {"text": "three"}, ctx=h.ctx) == (True, "")
    assert calls == [("safety", False), ("fallback:0", False), ("safety", None)]
    # A fallback local Supervisor still warns when nothing answers; a remote chain route after it never takes
    # that warning: its unknown outcome or its throttled repair holds the call.
    h.ctx.task_metadata["work_kind"] = "owner"
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda _selection=None: (True, True, None))
    unknown = TimeoutError("read timed out")
    unknown.physical_attempt_capture = SimpleNamespace(state="unresolved")
    for chain, outcome in ((RuntimeError("down"), "NOTE"), (unknown, "UNAVAILABLE"), ("not json", "UNAVAILABLE")):
        now[0] += 60
        replies["safety"], replies["fallback:0"] = [RuntimeError("local offline")], [chain, storm()]
        ok, msg = h.module.check_safety("write_remote", {"chain": repr(chain)}, ctx=h.ctx)
        assert ok == (outcome == "NOTE") and msg.startswith(f"⚠️ SAFETY_{outcome}")


def test_routes_carry_the_effective_binding_of_a_live_switch(supervisor, monkeypatch):
    from ouroboros import model_slots

    h = supervisor
    monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default=None: h.values.get(key, default))
    h.values["OUROBOROS_MODEL_FALLBACKS"] = "model/a, model/b"
    walked = lambda *args: [(model, role) for model, _local, role, _binding in h.module._safety_routes(*args)]
    assert walked("model/a", False) == [("model/a", "safety"), ("model/b", "fallback:1")]
    # A wait-card switch of the Supervisor to model/b for this task: that is what is sent and charged, and
    # model/a becomes a distinct route again while model/b is walked once.
    assert walked("model/a", False, {"safety": {"model": "model/b"}}) == [("model/b", "safety"), ("model/a", "fallback:0")]
    # A switch to a local runtime is sent and charged as local.
    assert [route[:3] for route in h.module._safety_routes("model/a", False, {"fallback:1": {"use_local": True}})] == [
        ("model/a", False, "safety"), ("model/b", True, "fallback:1")]


def test_a_labelled_local_fallback_of_the_supervisors_own_runtime_is_walked_once(supervisor, monkeypatch):
    """A proposed local fallback names Main as ``local_lane_label(Main, True)`` while a local Supervisor's route goes
    without that label: on the local lane the two are one runtime, walked once as first chosen, and another local id
    keeps its own text. On the network ``model/a`` and ``model/a (local)`` are two ids, two routes."""
    from ouroboros import model_slots

    h = supervisor
    monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default=None: h.values.get(key, default))
    h.values.update(OUROBOROS_MODEL_FALLBACKS="model/a (local), model/b (local)", USE_LOCAL_FALLBACK="true")
    walked = lambda *args: [route[:3] for route in h.module._safety_routes(*args)]
    assert walked("model/a", True) == [("model/a", True, "safety"), ("model/b (local)", True, "fallback:1")]
    h.values["USE_LOCAL_FALLBACK"] = ""
    assert walked("model/a", False) == [("model/a", False, "safety"), ("model/a (local)", False, "fallback:0"),
                                        ("model/b (local)", False, "fallback:1")]


def _card_answer(h, quiz, words, named):
    """My human answered a card holding these words on their own lines and each destination on a line of its own."""
    h.ctx._owner_directives = [{"source": "owner_quiz_answer", "quiz_id": quiz, "content": "1. Send", "reply_to": {
        "address": f"quiz {quiz} of task work", "text": "Send this?\n" + "".join(f"{d}\n" for d in named)
        + f"{words}\n1. Send"}}]


def _thread_place(root, conversation, thread, *, account="A", label="Team"):
    from dataclasses import replace
    from ouroboros import places
    place = places.connect_place(root, connector="connector", provider="service", account_id=account,
                                 conversation_id=conversation, label=label,
                                 place_id="-".join(filter(None, (account, conversation, thread))))
    return places._write(root, place.place_id, lambda old: replace(old, thread_id=thread)) if thread else place


def _team(tmp_path, *conversations):
    """Places labelled alike in one account, ``{conversation: the line my human's card names it by}``."""
    from ouroboros import places
    return {c: landing("Team", "service", "A", c, place_id=places.connect_place(
        tmp_path, connector="connector", provider="service", account_id="A", conversation_id=c, label="Team").place_id)[1]
        for c in conversations}


def test_my_humans_card_names_every_address_declared_words_reach(supervisor, monkeypatch, published_tool, tmp_path):
    """The card holds every place and address the words reach: each place they land in by its whole identity, and
    each group address with its effect, a secondary write included. A card naming less, a place by its label and
    route alone, or another write, releases nothing: the words are read."""
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    team = _team(tmp_path, "C1", "C2")
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": "2.5", "capabilities": []}
    name, _tool = published_tool("message", target="room", conversation="room", touches=[
        {"conversation": "emitted", "effect": "message"}, {"conversation": "cc", "effect": "write"}])
    call = {"account_id": "A", "room": "C1", "emitted": "C2", "cc": "outsider@example.test", "text": "Ship it Friday."}
    every = [team["C1"], team["C2"], group_line("message", "C2", "A"),
             group_line("write", "outsider@example.test", "A")]
    # The words' key is each route they are spoken on (both places labelled Team), never the write beside them.
    assert h.module._exit_subject(h.ctx, name, call, REAL_EFFECT_OF(name, args=call)) == (
        "Ship it Friday.", every, False, [("service", "A", "C1", ""), ("service", "A", "C2", "")])
    for named, sent in ((["Team"], False), (every[:3], False),  # the secondary write omitted
                        (["Team", "C1 · account A", *every[2:]], False),  # a label and route are no identity
                        ([*every[:3], "write: outsider@example.test · account A"], False),  # its parts as free text
                        ([*every[:3], group_line("write", "other@example.test", "A")], False), (every, True)):
        _card_answer(h, "q4", call["text"], named)
        h.replies.append(RuntimeError("provider_failed"))
        ok, message = h.module.check_safety(name, call, ctx=h.ctx)
        assert ok is sent and ("(q4)" in message) is sent, (named, message)
        h.later()


@pytest.mark.parametrize("by", ["account", "thread"])
def test_one_label_on_one_conversation_never_covers_another_account_or_thread(supervisor, monkeypatch, published_tool,
                                                                              tmp_path, by):
    """Two places sharing a label and a conversation, in two accounts or two threads: the card names each by its whole
    identity, the copy's place too, so a card naming the label alone, or the copy by its address alone, releases
    nothing."""
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": "2.5", "capabilities": []}

    def line(account, thread=""):
        place_id = "-".join(filter(None, (account, "C1", thread)))
        return landing("Team", "service", account, "C1", thread, place_id=place_id)[1]

    if by == "account":
        _thread_place(tmp_path, "C1", "", account="A")
        _thread_place(tmp_path, "C1", "", account="B")
        name, _tool = published_tool("message", target=["account_id", "room"], conversation="room", touches=[
            {"conversation": "copy", "account": "copy_account", "effect": "message"}])
        call = {"account_id": "A", "room": "C1", "copy": "C1", "copy_account": "B", "text": "Ship it Friday."}
        every = [line("A"), line("B"), group_line("message", "C1", "B")]
    else:
        _thread_place(tmp_path, "C1", "T1")
        _thread_place(tmp_path, "C1", "T2")
        name, _tool = published_tool("message", target=["account_id", "room"], conversation="room", thread="topic",
                                     touches=[{"conversation": "copy", "thread": "copy_topic", "effect": "message"}])
        call = {"account_id": "A", "room": "C1", "topic": "T1", "copy": "C1", "copy_topic": "T2", "text": "Ship it Friday."}
        every = [line("A", "T1"), line("A", "T2"), group_line("message", "C1", "A", "T2")]
    assert h.module._exit_subject(h.ctx, name, call, REAL_EFFECT_OF(name, args=call))[1] == every
    for named, sent in ((["Team"], False), ([every[0], every[2]], False), (every, True)):
        _card_answer(h, "q5", call["text"], named)
        h.replies.append(RuntimeError("provider_failed"))
        assert h.module.check_safety(name, call, ctx=h.ctx)[0] is sent
        h.later()



def test_two_places_my_human_labelled_alike_are_two_addressees(supervisor, monkeypatch, published_tool, tmp_path):
    """Two places sharing a label, in two conversations, are two addressees: DANGEROUS words to one wait there, the
    same words to the other earn their own reading, whose SAFE leaves that wait standing, and my human's card naming
    one place answers nothing for the other."""
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    team = _team(tmp_path, "C1", "C2")
    name, _tool = published_tool("message", target="room", conversation="room")
    one, two = ({"account_id": "A", "room": room, "text": "The merger closes Friday."} for room in ("C1", "C2"))
    subject = lambda args: h.module._exit_subject(h.ctx, name, args, REAL_EFFECT_OF(name, args=args))
    assert (subject(one)[1], subject(two)[1]) == ([team["C1"]], [team["C2"]])
    assert h.module._words_key(subject(one)) != h.module._words_key(subject(two))
    h.replies.append({"status": "DANGEROUS", "reason": "a private deal"})
    assert not h.module.check_safety(name, one, ctx=h.ctx)[0]
    h.later()
    assert h.module.check_safety(name, two, ctx=h.ctx) == (True, "") and len(h.calls) == 2  # its own reading: SAFE
    h.later()
    ok, message = h.module.check_safety(name, {**one, "request_id": "r-2"}, ctx=h.ctx)
    assert not ok and "waits for your human" in message and len(h.calls) == 2, "the SAFE elsewhere cleared this wait"
    _card_answer(h, "q-one", one["text"], subject(one)[1])
    assert h.module._owner_yes(h.ctx, lambda: subject(one)) == "q-one"
    assert h.module._owner_yes(h.ctx, lambda: subject(two)) == ""

def test_a_words_hold_outlives_groups_its_connector_adds(supervisor, monkeypatch, published_tool, tmp_path):
    """DANGEROUS words to a place wait for my human whatever groups a later publication declares: another folder,
    draft or request_id beside the same words to the same place, or the automatic reply there, buys no new reading."""
    from ouroboros import places
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    team = places.connect_place(tmp_path, connector="connector", provider="service", account_id="A",
                                conversation_id="C1", label="Team")
    places.connect_place(tmp_path, connector="connector", provider="service", account_id="A",
                         conversation_id="Drafts", label="Drafts")
    name, _tool = published_tool("message", target="room", conversation="room")
    words = {"account_id": "A", "room": "C1", "text": "The merger closes Friday.", "request_id": "r1"}
    h.replies.append({"status": "DANGEROUS", "reason": "a private deal", "speech": True})
    assert not h.module.check_safety(name, words, ctx=h.ctx)[0]
    readings = len(h.calls)
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": "2.5", "capabilities": []}
    published_tool("message", target="room", conversation="room", touches=[
        {"conversation": "folder", "effect": "write"}, {"conversation": "draft", "thread": "draft", "effect": "write"}])
    for extra in ({"request_id": "r2", "folder": "Drafts"}, {"request_id": "r3", "folder": "Archive", "draft": "d-9"}):
        h.later()
        ok, message = h.module.check_safety(name, {**words, **extra}, ctx=h.ctx)
        assert not ok and "waits for your human" in message and "whatever the tool or request_id" in message, message
    h.later()
    reply = {"place_id": team.place_id, "text": words["text"], "destination": {"account_id": "A", "conversation_id": "C1"}}
    ok, message = h.module.check_safety("place_reply", reply, ctx=h.ctx)
    assert not ok and "waits for your human" in message, message
    assert len(h.calls) == readings, "the same words to the same place bought another reading"


def test_words_beside_groups_wait_where_they_are_spoken_whatever_folder_draft_or_request_id(
        supervisor, monkeypatch, published_tool):
    """Beside groups the words' coarse key is where they are spoken: another folder, draft or request_id beside the
    same words in the same conversation buys no new reading, while the same words spoken in another conversation are
    read again, the folder they share notwithstanding. With no place and no conversation, the audience a row declares
    in its target is where they are spoken: another request_id or folder waits, another recipient is read again.
    Words with no such address at all, only write groups, keep the exact call: no card approves them for less."""
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": "2.5", "capabilities": []}
    name, _tool = published_tool("message", target=[], text="body", touches=[
        {"conversation": "room", "effect": "message"}, {"conversation": "folder", "effect": "write"},
        {"conversation": "draft", "thread": "draft", "effect": "write"}])
    sent = {"account_id": "A", "room": "C1", "folder": "Sent", "draft": "d-1", "body": "The merger closes Friday.",
            "request_id": "r1"}
    spoken = group_line("message", "C1", "A")  # the message group's own line keys the words; the writes do not
    assert h.module._exit_subject(h.ctx, name, sent, REAL_EFFECT_OF(name, args=sent)) == (
        sent["body"], [spoken, group_line("write", "Sent", "A"), group_line("write", "d-1", "A", "d-1")], False,
        [spoken])
    h.replies.append({"status": "DANGEROUS", "reason": "a private deal"})
    assert not h.module.check_safety(name, sent, ctx=h.ctx)[0]
    readings = len(h.calls)
    for edit in ({"folder": "Archive", "request_id": "r2"}, {"draft": "d-2", "request_id": "r3"}):
        h.later()
        ok, message = h.module.check_safety(name, {**sent, **edit}, ctx=h.ctx)
        assert not ok and "waits for your human" in message and len(h.calls) == readings, message
    h.later()
    assert h.module.check_safety(name, {**sent, "room": "C2"}, ctx=h.ctx) == (True, "")
    assert len(h.calls) == readings + 1, "the shared folder held words spoken elsewhere"
    name, _tool = published_tool("message", target=["to"], conversation="room", text="body", touches=[
        {"conversation": "to", "effect": "write", "match": "exact"}, {"conversation": "folder", "effect": "write"}])
    new = {"account_id": "A", "to": "peer@example.invalid", "folder": "Sent", "body": "The merger closes Friday.",
           "request_id": "n1"}
    assert h.module._exit_subject(h.ctx, name, new, REAL_EFFECT_OF(name, args=new))[3] == [
        'Audience: {"connector": "connector", "recipient": "peer@example.invalid"}']  # no account is declared for it
    h.replies.append({"status": "DANGEROUS", "reason": "a private deal"})
    h.later()
    assert not h.module.check_safety(name, new, ctx=h.ctx)[0]
    readings = len(h.calls)
    for edit in ({"request_id": "n2"}, {"folder": "Archive", "request_id": "n3"}):
        h.later()
        ok, message = h.module.check_safety(name, {**new, **edit}, ctx=h.ctx)
        assert not ok and "waits for your human" in message and len(h.calls) == readings, message
    h.later()
    assert h.module.check_safety(name, {**new, "to": "other@example.invalid"}, ctx=h.ctx) == (True, "")
    assert len(h.calls) == readings + 1, "a shared folder held another recipient's words"
    name, _tool = published_tool("message", target=[], text="body", touches=[{"conversation": "to", "effect": "write"}])
    bare = {"account_id": "A", "to": "peer@example.invalid", "body": "The merger closes Friday.", "request_id": "b1"}
    assert h.module._exit_subject(h.ctx, name, bare, REAL_EFFECT_OF(name, args=bare)) == (
        h.module._exact_call(name, bare), [name], True, [])


def test_a_rich_call_declaring_no_words_keeps_its_exact_call(supervisor, monkeypatch, published_tool):
    """A message row without ``text`` (subject, display names, HTML, attachments) is judged and held as its exact call
    whatever its audience and exact constraints: no card approves its body and recipients alone."""
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": "2.5", "capabilities": []}
    name, _tool = published_tool("message", target=["account_id", "to"], conversation="conversation_id", touches=[
        {"conversation": "to", "effect": "write", "match": "exact_casefold"}])
    rich = {"account_id": "A", "to": ["peer@example.invalid"], "subject": "Deal", "body": "The merger closes Friday.",
            "html": "<p>The merger closes Friday.</p>", "attachments": ["deal.pdf"]}
    assert h.module._exit_subject(h.ctx, name, rich, REAL_EFFECT_OF(name, args=rich)) == (
        h.module._exact_call(name, rich), [name], True, [])


def test_one_broad_places_account_reaches_keep_their_own_card_addresses(
        supervisor, monkeypatch, published_tool, tmp_path):
    """A place covering every account is reached on the call's own route: its card names that route with its account
    (a write in B erases nothing), so it never releases the words sent as Z, and the words' key is that route too:
    the label two addressees share is never one addressee."""
    from ouroboros import places
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    places.connect_place(tmp_path, connector="connector", provider="service", account_id="*",
                         conversation_id="", label="Team", place_id="broad")
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": "2.5", "capabilities": []}
    name, _tool = published_tool("message", target=["account_id", "room"], conversation="room", touches=[
        {"conversation": "folder", "account": "folder_account", "effect": "write"}])
    original = {"account_id": "A", "room": "C", "folder": "Drafts", "folder_account": "B", "text": "Ship Friday."}
    changed = {**original, "account_id": "Z"}

    def subject(args):
        return h.module._exit_subject(h.ctx, name, args, REAL_EFFECT_OF(name, args=args))
    line = landing("Team", "service", "A", "C", place_id="broad")[1]
    assert subject(original)[1] == [line, group_line("write", "Drafts", "B")]
    _card_answer(h, "account-card", original["text"], [*line.split(", "), group_line("write", "Drafts", "B")])
    assert h.module._owner_yes(h.ctx, lambda: subject(original)) == ""  # its identity's parts apart name no route
    _card_answer(h, "account-card", original["text"], subject(original)[1])
    assert h.module._owner_yes(h.ctx, lambda: subject(original)) == "account-card"
    assert h.module._owner_yes(h.ctx, lambda: subject(changed)) == ""
    assert h.module._words_key(subject(original)) != h.module._words_key(subject(changed))
    h.replies.append(RuntimeError("provider_failed"))
    ok, message = h.module.check_safety(name, changed, ctx=h.ctx)
    assert not ok and "account-card" not in message
    h.later()
    _card_answer(h, "changed-account-card", changed["text"], subject(changed)[1])
    assert h.module.check_safety(name, changed, ctx=h.ctx)[0]


def test_one_accountless_places_message_reaches_keep_the_primary_address(
        supervisor, monkeypatch, published_tool, tmp_path):
    from ouroboros import places
    h = supervisor
    monkeypatch.setattr(_tool_effects, "effect_of", REAL_EFFECT_OF)
    monkeypatch.setattr(_place_guard, "call_place_facts", REAL_CALL_PLACE_FACTS)
    places.connect_place(tmp_path, connector="connector", provider="service", account_id="",
                         conversation_id="C1", label="Team", place_id="team")
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": "2.5", "capabilities": []}
    name, _tool = published_tool("message", target=["account_id", "room"], conversation="room", touches=[
        {"conversation": "room", "account": "other_account", "effect": "message"}])
    args = {"account_id": "A", "room": "C1", "other_account": "B", "text": "Ship Friday."}
    subject = h.module._exit_subject(h.ctx, name, args, REAL_EFFECT_OF(name, args=args))
    assert subject[1] == [*(landing("Team", "service", account, "C1", place_id="team")[1] for account in "AB"),
                          group_line("message", "C1", "B")]
    _card_answer(h, "both-accounts", args["text"], subject[1])
    assert h.module._owner_yes(h.ctx, lambda: subject) == "both-accounts"
