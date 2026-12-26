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
from tests import _memory_inventory_shared as shared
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
    """As any message of theirs, the earliest first, and in another room never what they typed for a longer address."""
    root, rows, chats = world
    ds.append(root, "chat", shared.msg(_ts(9), "Noted.", direction="out"))  # what came after my last reply never yields
    here, there = _view(root, MAIN_TASK)[0], _view(root, {"id": "ra1", "chat_id": chats["alpha"]})[0]
    for snapshot, idents, said, yielding in (
            (here, [_addr(row) for row in rows.values()], "[Owner; {}] ({} — read by address)", list(rows)),
            (there, list(forms.owner_items(there.conversations)), "[{}] ({})", [
                name for name in rows if name not in ("comment", "typed", "closed with words")])):
        offered = [ident for step, ident, *_ in mf.floor_elements(snapshot) if step == "F7"]
        assert offered == [ident for name, ident in zip(rows, idents) if name in yielding]
        drawn = mv.render_room(snapshot, mv.FloorLevel((("F7", tuple(idents)),)))
        assert said.format(_addr(rows["press"]), "a card, no words") in drawn
        assert said.format(_addr(rows["comment"]), "words, 27 chars" if snapshot is here else "27 chars") in drawn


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


def test_the_hosts_sentence_for_a_card_closed_without_words_is_nobodys_quote(world):
    _root, rows, _chats = world
    assert quote_parts(rows["closed"]) == () and quote_parts(rows["closed with words"]) == ("I decided it myself.",)
    assert [fields_of(rows[name])[-1].speaker for name in ("closed", "closed with words")] == ["host", "owner"]  # as search names them


