"""Whose words a mark stands on, and when the marks already standing on a matter come before my eyes: as a new one is
placed, as the matter is told, as its room is closed. The host reads and compares addresses; it releases nothing,
credits nothing as read and never judges what a mark means."""
import json

import pytest

from ouroboros import chat_chain, memory_view as mv
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.dialogue_provenance import recorded_author
from ouroboros.memory_view_marks import mark_entry, mark_lines, mark_sources
from ouroboros.tools.chronicle import _memory_mark
from tests.test_chronicle_tools import addr, chat, ctx_for, ts, write


def _row(n, text, direction="in", **extra):
    return {"ts": ts(n), "direction": direction, "chat_id": 1, "text": text, "client_message_id": f"m-{n}",
            "task_id": "", **extra}


def _mark(ctx, **fields):
    made = json.loads(_memory_mark(ctx, **fields))
    assert made["ok"], made
    return made


def _drawn(root):
    marks = ChronicleStore(root).active_marks(None)
    sources = mark_sources(root, marks)
    return {mark["text"]: "\n".join(mark_lines(mark_entry(mark, mv.room_labeler(root), sources))) for mark in marks}


def test_a_mark_names_who_spoke_in_the_row_and_never_takes_it_from_the_quote(tmp_path):
    """My human's typed words, an option they pressed, a program's note and my own promise get four signatures, read
    from the row as it stands; what I quoted comes first under its speaker's name and my reading after it."""
    typed = _row(1, "Ask me before you cut the roses.\nNot the herbs.", source="web")
    quiz = {"state": "answered", "options": ["Send it", "Wait"], "question": "Send?"}
    card = {"type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "asker001"}
    pressed = _row(2, "", "system", **card, quiz={**quiz, "answered_index": 1})
    beside = _row(6, "", "system", **card, quiz={**quiz, "answered_index": 0, "comment": "but not today"})
    closed = _row(7, "", "system", type="quiz_closed", task_id="asker001", quiz={"state": "closed", "closed_actor": "owner", "question": "Send?"})
    why = {**closed["quiz"], "closed_reason": "Not now, ask on Monday"}
    refused = _row(8, "", "system", type="quiz_closed", task_id="asker001", quiz=why)
    program = _row(3, "Please do not move the flower pots.", agent_note_text="Please do not move the flower pots.",
                   declared_author=recorded_author("Garden Helper"))
    mine = _row(4, "I will rename the cookie", "out", task_id="root0001", root_task_id="root0001", delegation_role="root")
    chat(tmp_path, [typed, pressed, program, mine, beside, closed, refused])
    ctx = ctx_for(tmp_path)
    _mark(ctx, address=addr(typed), text="quoted", quote="Ask me before you cut the roses.")
    _mark(ctx, address=addr(typed), text="unquoted")
    _mark(ctx, address=addr(pressed), text="press")
    _mark(ctx, address=addr(beside), text="beside")
    _mark(ctx, address=addr(beside), text="comment", quote="but not today")
    _mark(ctx, address=addr(closed), text="closed")
    assert '"Not now, ask on Monday"' in _mark(ctx, address=addr(refused), text="refused", quote="ask on Monday")["my_human_said_there"]
    _mark(ctx, address=addr(program), text="program", quote="do not move the flower pots")
    _mark(ctx, address=addr(mine), text="promise")
    _mark(ctx, task_id="task0001", text="lesson")
    drawn = _drawn(tmp_path)
    assert drawn["quoted"].startswith(f'- [room; Main] [My human [source=web]; {addr(typed)}]: "Ask me before you cut the roses." '
                                      "(32 of 47 characters)\n  Mine: quoted — marked by ")
    # Nothing quoted: who spoke and where, never words of theirs that I did not choose to bring.
    assert drawn["unquoted"].startswith(f"- [room; Main] unquoted — on [My human [source=web]; {addr(typed)}]; marked by ")
    assert "Not the herbs" not in "".join(drawn.values())
    # A pressed option is the card's text and never stands as their words; what they typed beside it is not lost.
    assert f'[My human; {addr(pressed)}] pressed "Wait" (the option is the card\'s text)\n  Mine: press — ' in drawn["press"]
    assert 'pressed "Send it" (the option is the card\'s text) and wrote words beside it, not quoted\n' in drawn["beside"]
    assert 'pressed "Send it" (the option is the card\'s text) and wrote: "but not today"\n' in drawn["comment"]
    assert f"closed — on [My human, closing a question; {addr(closed)}]; " in drawn["closed"]
    assert f'- [room; Main] [My human, closing a question; {addr(refused)}]: "ask on Monday" (13 of 22 characters)\n' in drawn["refused"]
    assert "my_human_said_there" not in _mark(ctx, address=addr(closed), text="closed again"), "the host's sentence is not theirs"
    assert "Garden Helper" in drawn["program"].split(']: "')[0] and "[My human" not in drawn["program"]
    assert drawn["promise"].startswith("- [room; Main] promise — on [Ouroboros") and "Mine:" not in drawn["promise"]
    assert drawn["lesson"].startswith("- [room; Main] lesson — on task task0001; marked by ")
    assert "«" not in "".join(drawn.values()), "a finished work's summary is drawn so, and a copy counts as that work read"
    # The marks on their words stand first, under their own heading, whatever room or order they were placed in.
    block = mv._marks_text(mv._capture_marks(ChronicleStore(tmp_path), mv.ROLE_DEFAULTS["integrator"], mv.room_labeler(tmp_path)))
    theirs, others = block.split("### On my human's words\n")[1].split("\n### On other words and on my own work\n")
    assert all(f"{name} — " in theirs for name in ("quoted", "unquoted", "press", "beside", "comment", "closed", "refused"))
    assert all(f"{name} — " in others for name in ("program", "promise", "lesson"))


def test_words_recorded_with_a_row_are_not_its_speakers(tmp_path, monkeypatch):
    """A quote checked against the thread saved with my human's message can be another person's: the row does not speak it."""
    row = _row(1, "What do you think?")
    chat(tmp_path, [row])
    mark = {"id": "m1", "text": "his view", "ts": ts(2), "quote": "Another person's words",
            "target_ref": {"kind": "chat_row", **chat_chain.row_address(row)}}
    entry = mark_entry(mark, str, mark_sources(tmp_path, [mark]))
    assert entry["on"] == f"[recorded with {addr(row)}, speaker not named]" and not entry["human"]


def test_a_row_that_cannot_be_read_leaves_its_mark_standing_and_says_so(tmp_path, monkeypatch):
    row = _row(1, "Keep the old cookie name")
    chat(tmp_path, [row])
    ctx = ctx_for(tmp_path)
    _mark(ctx, address=addr(row), text="keep")
    monkeypatch.setattr(chat_chain, "read_by_address", lambda *a, **k: (_ for _ in ()).throw(OSError("busy")))
    [entry] = mv._capture_marks(ChronicleStore(tmp_path), mv.ROLE_DEFAULTS["integrator"], mv.room_labeler(tmp_path))
    assert entry["on"] == f"[speaker not read; {addr(row)}]" and not entry["human"]


def test_one_broken_target_costs_only_its_own_mark_its_speaker(tmp_path):
    row = _row(1, "Keep the old cookie name")
    chat(tmp_path, [row])
    whole = {"kind": "chat_row", **chat_chain.row_address(row)}
    marks = [{"id": "m1", "text": "good", "ts": ts(2), "target_ref": whole},
             {"id": "m2", "text": "bad", "ts": ts(2), "target_ref": {**whole, "row_sha256": "abc"}}]
    sources = mark_sources(tmp_path, marks)
    assert [mark_entry(mark, str, sources)["human"] for mark in marks] == [True, False]


def test_an_outside_person_is_named_without_the_ids_of_the_route(tmp_path):
    from tests.test_chronicle_tools import _github_row

    row = _github_row("org/repo", "7", 1, "Please merge it", sender_label="Robin")
    chat(tmp_path, [row])
    mark = {"id": "m1", "text": "asks", "ts": ts(2), "quote": "Please merge it", "target_ref": {"kind": "chat_row", **chat_chain.row_address(row)}}
    entry = mark_entry(mark, str, mark_sources(tmp_path, [mark]))
    assert not entry["human"] and entry["on"].endswith(f"; {addr(row)}]") and "conversation=" not in entry["on"] and "account=" not in entry["on"]


def test_placing_a_mark_shows_the_message_whole_and_the_marks_beside_it(tmp_path):
    """A mark that quotes a part, or nothing, brings my human's message whole; the same row, the same act and a note
    both texts name bring the older mark, unchanged; a shared room or a shared number brings none."""
    note = tmp_path / "memory" / "knowledge" / "garden"
    note.mkdir(parents=True)
    (note / "watering.md").write_text("---\ntype: rule\nsummary: When the garden is watered\n---\nBody\n", encoding="utf-8")
    first, later, other = _row(1, "Only in the evening, and only the roses."), _row(2, "You may water them at noon now."), _row(3, "Hello")
    chat(tmp_path, [first, later, other])
    ctx = ctx_for(tmp_path)
    old = _mark(ctx, address=addr(first), text="Water only in the evening; see global/garden/watering, #7.", quote="Only in the evening")
    assert old["my_human_said_there"] == "Only in the evening, and only the roses."
    assert isinstance(old["also_standing"], str) and "not compared" in old["also_standing"]
    new = _mark(ctx, address=addr(later), text="Noon is fine (garden/watering).", quote="You may water them at noon now.")
    assert "my_human_said_there" not in new, "quoted whole"
    [words, reading] = new["also_standing"]["marks"]
    assert '"Only in the evening"' in words and old["mark_id"] in reading
    assert _mark(ctx, address=addr(first), text="again")["also_standing"]["marks"][0].count("Only in the evening") == 1
    assert isinstance(_mark(ctx, address=addr(other), text="About #7 in the same room")["also_standing"], str)
    tied = {"tool": "run_command", "text": "deploy"}
    act = _mark(ctx, task_id="t1", text="one", anchor=tied)
    assert act["mark_id"] in str(_mark(ctx, task_id="t2", text="two", anchor=tied)["also_standing"])
    assert len(ChronicleStore(tmp_path).active_marks(None)) == 6, "the host released none"


@pytest.mark.parametrize("kind", ["page", "telling"])
def test_telling_a_matter_names_the_marks_that_stand_on_it(tmp_path, kind):
    """A page's receipt names them as a telling's does: the row it took, whole and unchanged; a mark on a row it left
    alone is not named. The same call again prints the same names."""
    taken, left = _row(1, "Ship the blue one", "out", task_id="root0001"), _row(2, "Another matter", "out", task_id="root0002")
    chat(tmp_path, [taken, left])
    ctx = ctx_for(tmp_path)
    on, off = _mark(ctx, address=addr(taken), text="ON IT"), _mark(ctx, address=addr(left), text="ELSEWHERE")
    span = {"from": addr(taken), "to": addr(taken)}
    call = ({"covers": span} if kind == "page" else {"over": [{"room_id": "1", **span}]})
    told = write(ctx, kind=kind, text="It shipped.", **call)
    assert told["ok"], told
    assert "marks that stand on what this took" in told["effect"]
    assert on["mark_id"] in told["effect"] and "ON IT" in told["effect"] and off["mark_id"] not in told["effect"]
    assert {mark["id"] for mark in ChronicleStore(tmp_path).active_marks(None)} == {on["mark_id"], off["mark_id"]}


@pytest.mark.parametrize("kind", ["page", "telling"])
def test_a_projects_room_told_to_its_last_row_names_the_marks_of_that_room(tmp_path, kind):
    """Told only in part, or Main told whole, names none: a Project is one matter, Main goes on."""
    from ouroboros.projects_registry import create_project

    room = create_project(tmp_path, "orchard", name="Orchard")["chat_id"]
    first, last = ({**_row(n, f"Step {n}", "out", task_id="root0001"), "chat_id": room} for n in (1, 2))
    here = _row(3, "Main goes on", "out", task_id="root0001")
    chat(tmp_path, [first, last, here])
    ctx = ctx_for(tmp_path)
    rule = _mark(ctx, task_id="t1", text="RULE OF THE ROOM", room_id=str(room))
    _mark(ctx, task_id="t2", text="RULE OF MAIN")

    def told(row, chat_id):
        span = {"from": addr(row), "to": addr(row)}
        call = {"covers": span, "room_id": str(chat_id)} if kind == "page" else {"over": [{"room_id": str(chat_id), **span}]}
        done = write(ctx, kind=kind, text=f"Told {row['text']}.", **call)
        assert done["ok"], done
        return done["effect"]

    assert "RULE OF" not in told(first, room)
    ended = told(last, room)
    assert rule["mark_id"] in ended and "RULE OF THE ROOM" in ended and "RULE OF MAIN" not in ended
    assert "RULE OF" not in told(here, 1)


def test_a_mark_tied_to_an_act_brings_my_humans_words_to_that_act(tmp_path):
    from ouroboros.mark_anchors import anchored_note

    row = _row(1, "A wilted plant needs no question.")
    chat(tmp_path, [row])
    ctx = ctx_for(tmp_path)
    _mark(ctx, address=addr(row), text="No card for a wilted plant.", quote="A wilted plant needs no question.",
          anchor={"tool": "escalate"})
    note = anchored_note(ctx, "escalate", {"question": "May I?"})
    assert note.index(f'[My human; {addr(row)}]: "A wilted plant needs no question."') < note.index("Mine: No card for a wilted plant.")


def test_a_telling_names_the_marks_on_a_note_it_takes_and_its_receipt_survives_a_failed_read(tmp_path, monkeypatch):
    ctx = ctx_for(tmp_path)
    row = _row(1, "Shipped", "out", task_id="root0001")
    chat(tmp_path, [row])
    note = write(ctx, kind="note", text="A note of this work")
    made = _mark(ctx, node_id=note["node_id"], text="ON THE NOTE")
    span = {"room_id": "1", "from": addr(row), "to": addr(row)}
    told = write(ctx, kind="telling", text="Told with its note.", over=[span, {"room_id": "1", "note_ids": [note["node_id"]]}])
    assert told["ok"] and "ON THE NOTE" in told["effect"], told
    from ouroboros import memory_fold_receipt as receipts

    store = ChronicleStore(tmp_path)
    record = store.get(told["node_id"])
    monkeypatch.setattr("ouroboros.memory_view_marks.named_marks", lambda *a: (_ for _ in ()).throw(OSError("busy")))
    [line] = receipts.standing_marks(store, record, record["author"])
    assert "could not be read here (OSError)" in line and made["mark_id"] in line  # one line, never the whole receipt
    old = {**record, "metadata": {"coverage_facts": {"marks": 3}}}  # written before the marks were named
    assert receipts.standing_marks(store, old, record["author"]) == ["marks that stood on what this took when it was written: 3"]


def test_a_helpers_draft_names_its_own_rooms_marks_and_the_mind_that_accepts_it_all_of_them(tmp_path):
    """Written through the tool: the rows' own speakers never stand for the writer, whose room decides what it is shown."""
    from tests._chronicle_pages import read_everything

    row = _row(1, "Shipped", "out", task_id="kid00001", root_task_id="root0001", delegation_role="subagent", parent_task_id="root0001")
    chat(tmp_path, [row])
    mind = ctx_for(tmp_path)
    foreign, here, everywhere = (_mark(mind, address=addr(row), text=text, **where)["mark_id"] for text, where in (
        ("FOREIGN", {"room_id": "77"}), ("HERE", {}), ("ALL", {"scope": "global"})))
    helper = read_everything(ctx_for(tmp_path, "kid00001", task_metadata={"delegation_role": "subagent", "parent_task_id": "root0001"}))
    draft = write(helper, kind="telling", text="Told by a helper.", over=[{"room_id": "1", "from": addr(row), "to": addr(row)}])
    assert draft["ok"], draft
    if draft.get("offer"):
        assert not any(mark in draft["effect"] for mark in (foreign, here, everywhere)), "an offer takes nothing yet"
    else:
        assert here in draft["effect"] and everywhere in draft["effect"] and foreign not in draft["effect"]
    accepted = write(mind, kind="decision", target_id=draft["node_id"], accepted=True, reason="It says what happened")
    assert accepted["ok"] and all(mark in accepted["effect"] for mark in (foreign, here, everywhere)), accepted


def test_a_mark_in_a_projects_room_finds_the_projects_own_note(tmp_path):
    from ouroboros.projects_registry import create_project

    room = str(create_project(tmp_path, "orchard", name="Orchard")["chat_id"])
    shelf = tmp_path / "projects" / "orchard" / "knowledge" / "garden"
    shelf.mkdir(parents=True)
    (shelf / "watering.md").write_text("---\ntype: rule\nsummary: When the garden is watered\n---\nBody\n", encoding="utf-8")
    ctx = ctx_for(tmp_path)
    old = _mark(ctx, task_id="t1", text="Ask first, see garden/watering.", room_id=room)
    assert old["mark_id"] in str(_mark(ctx, task_id="t2", text="No need to ask (garden/watering).", room_id=room)["also_standing"])
    assert isinstance(_mark(ctx, task_id="t3", text="Main has no such note: garden/watering.")["also_standing"], str)


def test_a_mark_shown_with_its_words_reads_nothing_for_me(tmp_path):
    """What an answer shows of a mark is not a read of the row it stands on (``memory_reading`` credits what its readers
    staged): a telling over that row still leaves it, named as unread."""
    from ouroboros.memory_reading import record_of
    from ouroboros.tools.registry import ToolContext

    row = _row(1, "A long message of somebody else's work", "out", task_id="other001")
    chat(tmp_path, [row])
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root0001", current_chat_id=1)
    before = json.dumps(record_of(ctx), sort_keys=True, default=str)
    _mark(ctx, address=addr(row), text="one", quote="A long message")
    shown = _mark(ctx, address=addr(row), text="two")
    assert "A long message" in json.dumps(shown["also_standing"])
    assert json.dumps(record_of(ctx), sort_keys=True, default=str) == before
    refused = write(ctx, kind="telling", text="Told.", over=[{"room_id": "1", "from": addr(row), "to": addr(row)}])
    assert not refused["ok"] and refused["reason"] == "not_read" and "unread" in refused["left"], refused


def test_closing_a_room_names_its_marks_and_the_notes_that_claim_it(tmp_path):
    """Nothing is said for a room that leaves nothing; a shared note says that it claims more rooms than this one."""
    from ouroboros.memory_fold_receipt import left_with_a_room

    ctx = ctx_for(tmp_path)
    assert left_with_a_room(tmp_path, "77") == []
    made = _mark(ctx, task_id="t1", text="ROOM RULE", room_id="77")
    _mark(ctx, task_id="t2", text="EVERY ROOM", scope="global")
    from ouroboros.tools.knowledge import get_tools

    save = next(entry.handler for entry in get_tools() if entry.name == "knowledge_write")
    saved = save(ctx, topic="work/hub", mode="overwrite", content="---\ntype: work\nsummary: One hub\nclaims: ['room:77', 'room:78']\n---\nBody\n")
    assert "✅" in saved, saved
    said = "\n".join(left_with_a_room(tmp_path, "77"))
    assert made["mark_id"] in said and "ROOM RULE" in said and "EVERY ROOM" not in said
    assert "work/hub (it claims 1 more)" in said
    assert len(ChronicleStore(tmp_path).active_marks(None)) == 2 and (tmp_path / "memory" / "knowledge" / "work" / "hub.md").is_file()
