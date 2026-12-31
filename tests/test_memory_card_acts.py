"""What my human did with a card, as my memory shows it: the question it answered beside the choice or the words they
typed, the card's words never as theirs."""
from __future__ import annotations

import pytest

from ouroboros import dialogue_store as ds, memory_floor as mf, memory_view as mv, memory_view_conversation_forms as forms
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.dialogue_provenance import quote_parts, render_row_text
from ouroboros.dialogue_words import fields_of
from ouroboros.quiz_input_facts import OWNER_CLOSE_REASON, late_answer_message_id
from ouroboros.tools.chronicle import _memory_read
from ouroboros.tools.plan_dialogue import late_act
from tests import _memory_inventory_shared as shared, _memory_view_synthetic as syn
from tests.test_chronicle_telling import ctx_for
from tests.test_memory_view_room import MAIN_TASK, _addr, _ts, _view

ASKED = "my question «Which version should ship today? …»"


def card(quiz_id, **answer):
    return {"quiz_id": quiz_id, "question": "Which version should ship today? The other waits until Monday.",
            "options": ["Ship 2.0", "Wait\nfor 2.1"], "computer_offer": False, "state": "answered", **answer}


def answered(minute, quiz_id, **answer):
    """The card's own answer row, as ``task_decision._record_quiz_answer_history`` writes it."""
    return shared.msg(_ts(minute), "the host's frame", direction="system", type="quiz_answer", source="owner_quiz_answer",
                      task_id="asker001", client_message_id=f"quiz_answer:asker001:{quiz_id}", quiz=card(quiz_id, **answer))


def carried(minute, quiz_id, text, **answer):
    """The message that brings a late answer to the work it wakes (``quiz_input_facts.bound_late_answer``)."""
    late = card(quiz_id, answered_after_terminal=True, publication_chat_id=1, publication_evidence="history", **answer)
    return shared.msg(_ts(minute), text, client_message_id=late_answer_message_id("asker001", quiz_id), late_answer={
        "task_id": "asker001", "quiz_id": quiz_id, "answer_snapshot": {"task_id": "asker001", "quiz": late}})


def closed(minute, quiz_id, reason):
    return shared.msg(_ts(minute), "closed", direction="system", type="quiz_closed", task_id="asker001", quiz=card(
        quiz_id, state="closed", closed_actor="owner", closed_reason=reason))


@pytest.fixture
def world(tmp_path):
    rows = {"press": answered(1, "q1", answered_index=0),
            "comment": answered(2, "q2", answered_index=1, comment="but tests first\nand tell me"),
            "typed": answered(3, "q3", comment="no, neither"), "gone label": answered(4, "q4", answered_index=7),
            "closed": closed(5, "q5", OWNER_CLOSE_REASON), "closed with words": closed(6, "q6", "I decided it myself."),
            "copy": carried(7, "q1", "1. Ship 2.0", answered_index=0),
            "copy alone": carried(8, "q9", "2. Wait\nfor 2.1", answered_index=1)}
    chats = shared.projects(tmp_path)
    shared.append(tmp_path / "logs" / "chat.jsonl", *rows.values())
    shared.import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    return tmp_path, rows, chats


ACTS = {"press": f"[answer to {ASKED}] chose (1) Ship 2.0",
        "comment": f'[answer to {ASKED}] chose (2) Wait\n  for 2.1 — "but tests first\n  and tell me"',
        "typed": f'[answer to {ASKED}] own answer: "no, neither"',
        "gone label": f"[answer to {ASKED}] chose option 8, whose label is not recorded",
        "closed": f"[{ASKED} closed without answer] by owner. No approval recorded.",
        "closed with words": f'[{ASKED} closed without answer] by owner: "I decided it myself.". No approval recorded.',
        "copy": f"[answer to {ASKED}] chose (1) Ship 2.0", "copy alone": f"[answer to {ASKED}] chose (2) Wait\n  for 2.1"}


def test_an_answer_stands_with_the_question_it_was_given_to(world):
    root, rows, chats = world
    here = _view(root, MAIN_TASK)
    there = _view(root, {"id": "ra1", "chat_id": chats["alpha"]})
    read = _memory_read(ctx_for(root, "reader01"), room_id="1", rows=True)
    for name, said in ACTS.items():
        head = f"[{'User' if name.startswith('copy') else 'Owner'}; {_addr(rows[name])}] "
        assert f"\n{head}{said}\n" in here[1] and f"\n{head}{said}\n" in there[1], name
        assert f"\n{head}{said}".replace("\n  ", "\n") in read, name
    assert "the host's frame" not in here[1] + there[1] + read


@pytest.mark.parametrize("late_answer", [None, {"task_id": "asker001", "quiz_id": "q1"}], ids=["old frame", "no snapshot"])
def test_a_late_answer_without_its_card_is_never_their_words(tmp_path, late_answer):
    """An older delivery kept the host's frame or the button's label as the text of their message."""
    row = shared.msg(_ts(1), "[Owner quiz answer] quiz q1 -- the card's question", late_answer=late_answer,
                     client_message_id=late_answer_message_id("asker001", "q1"))
    assert late_act(row)["text"].startswith("[an answer to a card; its question is not proved from this row] [Owner quiz")
    assert not any(quote_parts(row, tmp_path))


@pytest.mark.parametrize("question, shown", [
    ("Ship it?", "«Ship it?»"), ("2.0 is ready.\n\nWhich version\nshould ship? I wait.", "«… Which version\nshould ship? …»"),
    ('Replace tabs with "    "?', '«Replace tabs with "    "?»'),
    ("Two are ready. **Ship 2.0?** See [notes](https://notes.example/a?b=1).", "«… **Ship 2.0?** …»"),
    ("Hi. _draft.md (e.g. the short one) or final.md?", "«… _draft.md (e.g. the short one) or final.md?»"),
    ("Pick the version. I wait.", "«Pick the version. …»"), ("", "")])
def test_a_line_names_the_sentence_that_asks_and_marks_what_it_leaves_out(question, shown):
    row = answered(1, "q1", answered_index=0)
    row["quiz"]["question"] = question
    assert render_row_text(row) == f"[answer {f'to my question {shown}' if shown else 'q1'}] chose (1) Ship 2.0"


def test_an_act_gives_its_place_to_an_address_that_does_not_call_it_no_characters(world):
    """As any message of theirs, the earliest first: here to an address, which says that a card was answered without words or
    how long the typed ones are. In another room it is one of a count, as every message that has no first words."""
    root, rows, chats = world
    ds.append(root, "chat", shared.msg(_ts(9), "Noted.", direction="out"))  # what came after my last reply never yields
    here, there = _view(root, MAIN_TASK)[0], _view(root, {"id": "ra1", "chat_id": chats["alpha"]})[0]
    for snapshot, idents in ((here, [_addr(row) for row in rows.values()]),
                             (there, ["count:" + ident for ident in forms.owner_items(there.conversations)])):
        assert [ident for step, ident, *_ in mf.floor_elements(snapshot) if step == "F7"] == idents and len(idents) == len(rows)
        drawn = mv.render_room(snapshot, mv.FloorLevel((("F7", tuple(idents)),)))
        for name, size in (("press", "a card, no words"), ("comment", "words, 27 chars")):
            assert (f"[Owner; {_addr(rows[name])}] ({size} — read by address)" in drawn) is (snapshot is here)
        assert [many for many, *_rest in syn.one_number(drawn)] == [len(rows)] * (snapshot is there)
    assert not any(_addr(row) in drawn for row in rows.values())


def test_the_first_words_of_a_press_keep_what_the_host_says_of_it(tmp_path):
    """A form sent after its work had ended is a message of theirs: the button's caption, then each field. Its whole line says
    that nothing in it was typed, or gives the typed words alone; its first words, taken from the raw message, began with
    the caption and a proposal they had only left as it stood, as if they had said both."""
    chats, long = shared.projects(tmp_path), "Please write to the whole team that the release moves to Monday. " * 6
    for minute, entered in ((1, []), (2, ["wish"])):
        ds.append(tmp_path, "chat", shared.msg(_ts(minute), f"Send it now\nwish: {long}", client_message_id=f"late-{minute}", card_press={
            "task_id": "asker001", "card_id": "card_1a2b3c4d5e6f7a8b", "request_id": f"press-{minute}", "submission": {
                "title": "Tea for tonight", "label": "Send it now", "values": {"wish": long}, "entered": entered, "form": True}}))
    ds.append(tmp_path, "chat", answered(3, "q2", answered_index=1, comment=long))
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    there = _view(tmp_path, {"id": "ra1", "chat_id": chats["alpha"]})[0]
    words = [word for group in there.conversations for room in group["rooms"] for word in room["words"]]
    first = [forms.owner_opening(word).removeprefix(forms.owner_pointer(word) + " ") for word in words]
    starts = ("(host record: my human pressed «Send it now»;", "Please write to the whole team", f"[answer to {ASKED}] chose (2) Wait")
    assert len(first) == 3 and all(said.startswith(start) for said, start in zip(first, starts)), first
    for word, said in zip(words, first):
        assert " ".join(word["line"].removeprefix(word["head"]).split()).startswith(said.removesuffix("…")) and len(said) == 161
    # Two typed letters under a question of five hundred: its first words would be the question's alone.
    short = dict(words[2], chars=2, line=f"{words[2]['head']} [answer to my question «{'which way? ' * 50}»] own answer: \"no\"")
    assert forms.owner_opening(short) == ""


@pytest.mark.parametrize("name, said", [
    ("comment", "[answer q2] The owner pressed option 2"), ("typed", '[answer q3] own answer: "no, neither"'),
    ("closed with words", '[question closed without answer q6] by owner: "I decided it myself.". No approval recorded.')])
def test_a_read_of_one_act_names_its_card_and_gives_the_question_whole(world, name, said):
    root, rows, _chats = world
    at = _addr(rows[name])
    read = _memory_read(ctx_for(root, "reader01"), room_id="1", rows=True, **{"from": at, "to": at})
    assert said in read and read.endswith("\n[my question] Which version should ship today? The other waits until Monday.")


def test_a_projects_list_of_earlier_words_names_the_question_too(tmp_path):
    """There a press stood without its question, and "no, neither" as if my human had said it out of the blue."""
    from ouroboros.owner_words import project_words

    alpha, rows = shared.projects(tmp_path)["alpha"], [
        answered(1, "q1", answered_index=0), answered(2, "q2", answered_index=1, comment="but tests first"), answered(3, "q3", comment="no, neither")]
    shared.append(tmp_path / "logs" / "chat.jsonl", *({**row, "chat_id": alpha} for row in rows))
    pressed, worded, typed = project_words(tmp_path, alpha)
    assert pressed["line"].endswith(f"]\n[answer to {ASKED}] chose (1) Ship 2.0") and "] (a card, no words — read by address row:" in pressed["short"]
    assert worded["line"].endswith('chose (2) Wait\nfor 2.1 — "but tests first"') and "] (words, 15 chars — read by" in worded["short"]
    assert typed["line"].endswith(f'[answer to {ASKED}] own answer: "no, neither"') and "] (words, 11 chars — read by" in typed["short"]


def test_a_quote_on_a_record_says_what_it_answered(tmp_path):
    """Under a record about something else "yes, and do it without asking me" read as a yes to that. The question of the
    card, or of the message they replied to, stands beside their words, in my story and in a read of the record, each as the
    chat showed it to them; what merely came next says nothing."""
    import json

    from ouroboros.chat_chain import source_row_id
    from ouroboros.dialogue_provenance import recorded_author
    from ouroboros.tools.registry import ToolRegistry
    from tests._chronicle_pages import read_everything

    shared.projects(tmp_path)
    out = {"direction": "out", "task_id": "asker001"}
    mine = shared.msg(_ts(0), "Is it late? The list is ready.\n  I checked it twice.  Shall I send [it](https://a.example/list) to Lena?\n"
                      "```\nx if y ? 1 : 2\n```", **out)
    plain = shared.msg(_ts(1), "The clips are cut. Nothing else waits.", **out)
    earlier = shared.msg(_ts(2), "buy milk", client_message_id="milk")
    pressed = answered(3, "q0", answered_index=0)
    program = shared.msg(_ts(4), "Service down. Restart?", direction="system", type="agent_note", declared_author=recorded_author("Monitor"))
    asked = shared.msg(_ts(5), "", type="quiz", quiz=card("q7", state="open"), **out)
    secret = shared.msg(_ts(6), "", type="quiz", quiz=card("q8", state="open", secret_request={"id": "s"}), **out)
    sasha = shared.msg(_ts(7), "Who sends it?", client_message_id="sasha", presence_provenance={"place_id": "p1"},
                       transport={"actor": {"kind": "human", "display_name": "Sasha"}})
    done = shared.msg(_ts(8), "Project «Clips» finished", direction="system", type="project_completion_summary",
                      completion_answer="The clips are ready. Publish them?")
    expired = {**closed(9, "q9", "The task ended."), "quiz": card("q9", state="closed", closed_actor="host", closed_reason="The task ended.")}
    note = shared.msg(_ts(10), "I am cutting the clips. Shall I keep the music?", is_progress=True, **out)
    form = {"card_press": {"task_id": "asker001", "card_id": "card_1a2b3c4d5e6f7a8b", "request_id": "press-1", "submission": {
        "title": "Tea for tonight", "label": "Send", "values": {"wish": "with ice"}, "entered": ["wish"], "form": True}}}
    cases = [
        (answered(11, "q1", comment="yes, and do it without asking me"), f"; to {ASKED}"),
        (answered(12, "q2", answered_index=1, comment="but tests first"), f"; to {ASKED}, choosing (2) «Wait for 2.1»"),
        (closed(13, "q3", "no, never"), f"; to {ASKED}, closing it"),
        ({"text": "with ice", **form}, "; to my card «Tea for tonight Send»"),
        ({"text": "agreed, go on", "reply_to": mine}, "; to my message «… I checked it twice. Shall I send [it] to Lena?»"),
        ({"text": "fine", "reply_to": plain}, "; to my message «The clips are cut. …»"),
        ({"text": "not twice", "reply_to": mine, "excerpt": "I checked it twice."}, "; to a passage they marked in my message «I checked it twice.»"),
        ({"text": "and bread", "reply_to": earlier}, "; to their own words «buy milk»"),
        ({"text": "no, the other", "reply_to": pressed}, f"; to their answer to {ASKED}, choosing (1) «Ship 2.0»"),
        ({"text": "restart it", "reply_to": program}, "; to a program's message"),
        ({"text": "I will", "reply_to": sasha}, "; to a message of Sasha «Who sends it?»"),
        ({"text": "yes, all", "reply_to": done}, "; to my message «The clips are ready. Publish them?»"),
        ({"text": "keep it", "reply_to": note}, "; to my message «I am cutting the clips. Shall I keep the music?»"),
        ({"text": "the second", "reply_to": asked}, f"; to {ASKED}"),
        ({"text": "too late then", "reply_to": expired}, f"; to the closed card of {ASKED}"),
        ({"text": "I typed it there", "reply_to": secret}, ""),
        ({"text": "stop that one", "reply_to": {"address": "task:asker001", "kind": "work_card", "snippet": "Cut the clips"}},
         "; to the card of my work «Cut the clips»"),
        ({"text": "take the second", "reply_to": {
            "address": f"letter:question:{_addr(mine).rpartition('#')[0]}#{source_row_id(mine)}", "kind": "peer_letter",
            "author_label": "Astra", "snippet": "Which one?", "target_home": "none"}},
         "; to a letter of Astra «Which one?»"),
        ({"text": "gone", "reply_to": {**mine, "ts": _ts(59)}}, ""),
        ({"text": "go on"}, "")]
    rows = []
    for n, (case, _to) in enumerate(cases):
        if "ts" not in case:
            reply, excerpt = case.pop("reply_to", None), case.pop("excerpt", None)
            if reply:  # a client's own names for the author are never read
                reply = {"author_label": "You", "snippet": "shown", **(reply if "address" in reply else {"address": _addr(reply)}),
                         **({"excerpt": {"text": excerpt, "start_utf16": 0}} if excerpt else {})}
            case = shared.msg(_ts(14 + n), client_message_id=f"r{n}", **case, **({"reply_to": reply} if reply else {}))
        rows.append(case)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    ds.append(tmp_path, "progress", note)
    for row in (mine, plain, earlier, pressed, program, asked, secret, sasha, done, expired, *rows):
        ds.append(tmp_path, "chat", row)
    (tmp_path / "repo").mkdir()
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path)
    registry.set_context(read_everything(ctx_for(tmp_path, "reader01")))
    said = [(_addr(row), row.get("quiz", {}).get("comment") or row.get("quiz", {}).get("closed_reason") or row["text"]) for row in rows]
    told = registry.execute_result("chronicle_write", {"kind": "telling", "text": "We cut the clips.", "over": [
        {"room_id": "1", "from": said[0][0], "to": said[-1][0]}], "quotes": [
            {"address": address, "text": text, "speaker": "human"} for address, text in said]})
    assert "node_id" in told.text, told.text
    story = mv.render_story(mv.capture_memory_view(tmp_path, MAIN_TASK, mv.view_spec_for_task(MAIN_TASK, tmp_path)))
    read = _memory_read(ctx_for(tmp_path, "reader02"), node_id=json.loads(told.text)["node_id"])
    for (address, text), (_case, answers) in zip(said, cases):
        line = f"quote (human, {address}{answers}): {text}"
        assert f"- {line}" in story and line in read, line


def test_the_hosts_sentence_for_a_card_closed_without_words_is_nobodys_quote(world):
    _root, rows, _chats = world
    assert quote_parts(rows["closed"]) == () and quote_parts(rows["closed with words"]) == ("I decided it myself.",)
    assert [fields_of(rows[name])[-1].speaker for name in ("closed", "closed with words")] == ["host", "owner"]  # as search names them


