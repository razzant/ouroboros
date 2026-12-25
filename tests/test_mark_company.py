"""Whose words a mark stands on, and when the marks already standing on a matter come before my eyes: as a new one is
placed, as the matter is told, as its room is closed. The host reads and compares addresses; it releases nothing,
credits nothing as read and never judges what a mark means."""
import json

import pytest

from ouroboros import memory_view as mv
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
    from the row as it stands; the words come first under their speaker's name and my reading after them."""
    typed = _row(1, "Ask me before a public reply.\nNot for drafts.")
    pressed = _row(2, "", "system", type="quiz_answer", source="owner_quiz_answer", task_id="asker001",
                   quiz={"state": "answered", "options": ["Send it", "Wait"], "answered_index": 1, "question": "Send?"})
    beside = _row(6, "", "system", type="quiz_answer", source="owner_quiz_answer", task_id="asker001",
                  quiz={"state": "answered", "options": ["Send it", "Wait"], "answered_index": 0, "comment": "but not today"})
    program = _row(3, "Please do not clone live databases.", agent_note_text="Please do not clone live databases.",
                   declared_author=recorded_author("Claude Code"))
    mine = _row(4, "I will rename the cookie", "out", task_id="root0001", root_task_id="root0001", delegation_role="root")
    chat(tmp_path, [typed, pressed, program, mine, beside])
    ctx = ctx_for(tmp_path)
    _mark(ctx, address=addr(typed), text="quoted", quote="Ask me before a public reply.")
    _mark(ctx, address=addr(typed), text="unquoted")
    _mark(ctx, address=addr(pressed), text="press")
    _mark(ctx, address=addr(beside), text="beside")
    _mark(ctx, address=addr(program), text="program", quote="do not clone live databases")
    _mark(ctx, address=addr(mine), text="promise")
    _mark(ctx, task_id="task0001", text="lesson")
    drawn = _drawn(tmp_path)
    assert drawn["quoted"].startswith(f"- [room; Main] [My human; {addr(typed)}]: «Ask me before a public reply.» (29 of 45 "
                                      "characters)\n  Mine: quoted — marked by ")
    # Nothing quoted: their message whole, its second line indented under the entry.
    assert f"[My human; {addr(typed)}]: «Ask me before a public reply.\n  Not for drafts.»\n  Mine: unquoted — " in drawn["unquoted"]
    # A pressed option is the card's text and never stands as their words; what they typed beside it does.
    assert f"[My human; {addr(pressed)}] pressed «Wait» (the option is the card's text)\n  Mine: press — " in drawn["press"]
    assert f"[My human; {addr(beside)}] pressed «Send it» (the option is the card's text) and wrote: «but not today»" in drawn["beside"]
    assert "Claude Code" in drawn["program"].split("]: «")[0] and "[My human" not in drawn["program"]
    assert drawn["promise"].startswith("- [room; Main] promise — on [Ouroboros") and "Mine:" not in drawn["promise"]
    assert drawn["lesson"].startswith("- [room; Main] lesson — on task task0001; marked by ")
    # The marks on their words stand first, under their own heading, whatever room or order they were placed in.
    block = mv._marks_text(mv._capture_marks(ChronicleStore(tmp_path), mv.ROLE_DEFAULTS["integrator"], mv.room_labeler(tmp_path)))
    theirs, others = block.split("### On my human's words\n")[1].split("\n### On other words and on my own work\n")
    assert [name for name in ("quoted", "unquoted", "press", "beside", "program", "promise", "lesson") if f"{name} — " in theirs] == [
        "quoted", "unquoted", "press", "beside"]
    assert all(f"{name} — " in others for name in ("program", "promise", "lesson"))


def test_a_row_that_cannot_be_read_leaves_its_mark_standing_and_says_so(tmp_path, monkeypatch):
    row = _row(1, "Keep the old cookie name")
    chat(tmp_path, [row])
    ctx = ctx_for(tmp_path)
    _mark(ctx, address=addr(row), text="keep")
    monkeypatch.setattr("ouroboros.memory_view_marks.mark_sources", lambda *a, **k: (_ for _ in ()).throw(OSError("busy")))
    [entry] = mv._capture_marks(ChronicleStore(tmp_path), mv.ROLE_DEFAULTS["integrator"], mv.room_labeler(tmp_path))
    assert entry["on"] == f"[speaker not read; {addr(row)}]" and entry["said"] == ""


def test_placing_a_mark_shows_the_message_whole_and_the_marks_beside_it(tmp_path):
    """A mark that quotes a part, or nothing, brings my human's message whole; the same row, the same act and a note
    both texts name bring the older mark, unchanged; a shared room or a shared number brings none."""
    note = tmp_path / "memory" / "knowledge" / "quota"
    note.mkdir(parents=True)
    (note / "daily-watch.md").write_text("---\ntype: rule\nsummary: Who spends which quota\n---\nBody\n", encoding="utf-8")
    first, later, other = _row(1, "Only with my consent, and only today."), _row(2, "You may reset it yourself now."), _row(3, "Hello")
    chat(tmp_path, [first, later, other])
    ctx = ctx_for(tmp_path)
    old = _mark(ctx, address=addr(first), text="Reset only with consent; see global/quota/daily-watch, #7.", quote="Only with my consent")
    assert old["my_human_said_there"] == "Only with my consent, and only today."
    assert isinstance(old["also_standing"], str) and "not compared" in old["also_standing"]
    new = _mark(ctx, address=addr(later), text="May reset (quota/daily-watch).", quote="You may reset it yourself now.")
    assert "my_human_said_there" not in new, "quoted whole"
    [words, reading] = new["also_standing"]["marks"]
    assert "«Only with my consent»" in words and old["mark_id"] in reading
    assert _mark(ctx, address=addr(first), text="again")["also_standing"]["marks"][0].count("Only with my consent") == 1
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

    row = _row(1, "Small paid probes need no question.")
    chat(tmp_path, [row])
    ctx = ctx_for(tmp_path)
    _mark(ctx, address=addr(row), text="No card for a small probe.", quote="Small paid probes need no question.",
          anchor={"tool": "escalate"})
    note = anchored_note(ctx, "escalate", {"question": "May I?"})
    assert note.index(f"[My human; {addr(row)}]: «Small paid probes need no question.»") < note.index("Mine: No card for a small probe.")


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
