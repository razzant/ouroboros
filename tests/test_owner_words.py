"""The owner's words that caused a work tree (``ouroboros/owner_words.py``).

Every rule is checked in both directions: the rule fires on its case and stays quiet
on the neighbouring one, so deleting the rule turns a test red.
"""
from __future__ import annotations

import ast
import json
import pathlib
import queue

import pytest

from ouroboros import owner_words as ow
from ouroboros.loop_messages import _initialize_owner_directives
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_mailbox import (KIND_CARD_INPUT, KIND_OWNER_TEXT, KIND_QUIZ_ANSWER, KIND_TASK_MESSAGE,
                                     write_owner_message, write_task_message)
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.tools.tool_context import ToolContext
from tests._bindings import load_bindings, save_bindings

REPO = pathlib.Path(__file__).resolve().parents[1]
ROOT = "root0001"
TS = "2026-09-30T05:41:45+00:00"
# How every reader's set shows a press without words: the host's record of the act, its card on the next row.
PRESSED = "(host record: my human pressed «{}» and wrote no words; the label is the text of task asker)"
MIND = {"kind": "mind", "task_id": ROOT, "focus": {"role": "root", "task_id": ROOT}}


def _ctx(tmp_path, *, directives=None, metadata=None, task_id=ROOT, task_type="task", chat_id=None):
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task_id, current_chat_id=chat_id,
                      task_metadata=dict(metadata or {}), current_task_type=task_type)
    if directives is not None:
        ctx._owner_directives = [dict(row) for row in directives]
    return ctx


def _at(second: int) -> str:
    return f"2026-09-30T05:41:{second:02d}+00:00"


def _project(tmp_path, task_id=ROOT, *, origin=None) -> int:
    """A registered Project room the task is bound to; ``origin``: the owner message that started it, by ref
    and text (the binding's retention-proof copy), else a typed absence."""
    from ouroboros.projects_registry import bind_task_to_project, create_project

    room = create_project(tmp_path, "quotas", name="Quotas")["chat_id"]
    bind_task_to_project(tmp_path, task_id, "quotas", room, origin=origin or {"absent": "system"})
    return room


def _raising(exc: Exception):
    def raise_it(*_args, **_kwargs):
        raise exc
    return raise_it


def _stamps(rows):
    return [(row["carrier"], row["ref"], row["ts"], row["text"]) for row in rows]


def _append(path: pathlib.Path, *rows: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _in_row(text, client_id, *, ts=TS, chat_id=1, **extra):
    return {"ts": ts, "direction": "in", "chat_id": chat_id, "text": text, "client_message_id": client_id,
            "task_id": "", **extra}


def _chat(tmp_path, *rows):
    from ouroboros import dialogue_store as ds

    for row in rows:
        ds.append(tmp_path, "chat", row)


def _annotate(tmp_path, client_id, *, action="promote_chat_to_task", status="scheduled", target=ROOT, token="t1"):
    _append(tmp_path / "logs" / "chat_annotations.jsonl", {
        "ts": TS, "type": "chat_annotation", "client_message_id": client_id, "action": action,
        "target": target, "status": status, "routing_token": token})


def _bind(tmp_path, task_id=ROOT, **origin):
    """A binding row exactly as written (its retained copy included), beside the rows the store already holds."""
    from ouroboros import store_bindings

    store_bindings.prepare(tmp_path)  # the store and its tables, as the first bind of a fresh root makes them
    data = load_bindings(tmp_path)
    data["bindings"][task_id] = {"task_id": task_id, "project_id": "p", "project_chat_id": -7, **origin}
    save_bindings(tmp_path, data)


def _texts(rows):
    return [row["text"] for row in rows]


# --- carried by value ---------------------------------------------------------------------------------------

def test_root_corpus_carries_owner_rows_and_never_initial_text(tmp_path):
    corpus = [{"source": "initial_user", "content": "Build the report"},
              {"source": "owner_mailbox", "content": "Add charts", "msg_id": "m-2"},
              {"source": "initial_text", "content": "A wake or a work order"}]
    words = ow.governing_words_for_schedule(_ctx(tmp_path, directives=corpus))
    assert _texts(words[ow.FIELD]) == ["Build the report", "Add charts"]
    assert {row["carrier"] for row in words[ow.FIELD]} == {"ctx"}
    assert words[ow.FIELD][1]["ref"] == "msg m-2"
    # The other side: a corpus with only the non-owner first turn carries nothing of it.
    only_text = ow.governing_words_for_schedule(_ctx(tmp_path, directives=corpus[2:]))
    assert ow.FIELD not in only_text and only_text[ow.ABSENT_FIELD] == "task_type=task"


def test_child_passes_on_exactly_its_inherited_words(tmp_path):
    inherited = [{"text": "Root words", "source": "initial_user", "carrier": "ctx", "task_id": ROOT,
                  "ts": TS, "ref": "chat 1 / msg-1"}]
    child_meta = {"delegation_role": "subagent", "root_task_id": ROOT, ow.FIELD: inherited}
    child = _ctx(tmp_path, task_id="child01", metadata=child_meta,
                 directives=[{"source": "initial_text", "content": "Parent's assignment"}])
    assert ow.governing_words_for_schedule(child) == {ow.FIELD: inherited}
    absent_child = _ctx(tmp_path, task_id="child02", metadata={"delegation_role": "subagent",
                                                               ow.ABSENT_FIELD: "initiator=consciousness"})
    assert ow.governing_words_for_schedule(absent_child) == {ow.ABSENT_FIELD: "initiator=consciousness"}
    # A root holding the same metadata key hands those words on beside its own corpus.
    root = _ctx(tmp_path, metadata={ow.FIELD: inherited}, directives=[{"source": "initial_user", "content": "Mine"}])
    assert _texts(ow.governing_words_for_schedule(root)[ow.FIELD]) == ["Root words", "Mine"]


def test_absence_carries_the_raw_run_origin_marker(tmp_path):
    conscious = _ctx(tmp_path, metadata={"initiator": "consciousness"},
                     directives=[{"source": "initial_text", "content": "wake"}])
    assert ow.governing_words_for_schedule(conscious) == {ow.ABSENT_FIELD: "initiator=consciousness"}
    bare = _ctx(tmp_path, task_type="", directives=[])
    assert ow.governing_words_for_schedule(bare) == {ow.ABSENT_FIELD: ow.NOT_RECORDED}
    spoken = _ctx(tmp_path, metadata={"initiator": "consciousness"},
                  directives=[{"source": "owner_mailbox", "content": "Owner wrote in"}])
    assert _texts(ow.governing_words_for_schedule(spoken)[ow.FIELD]) == ["Owner wrote in"]


def test_main_turn_origin_is_carried_byte_for_byte(tmp_path):
    message = "  Сделай отчёт:\n\tцифры за неделю  \n"
    ref = build_owner_message_ref(chat_id=1, client_message_id="msg-1790746905659-12", ts=TS, text=message)
    ctx = _ctx(tmp_path, metadata={"origin_message_ref": ref, "origin_message_text": message})
    _initialize_owner_directives(ctx, [{"role": "user", "content": message}])
    rows = ow.governing_words_for_schedule(ctx)[ow.FIELD]
    assert rows == [{"text": message, "source": "initial_user", "carrier": "ctx", "task_id": ROOT, "ts": TS,
                     "ref": "chat 1 / msg-1790746905659-12"}]
    assert ow.safety_sources(ctx) == [{"source": "initial_user", "content": message, "ts": TS}]  # dated by its door
    assert ctx._owner_directives == [{"source": "initial_user", "content": message}]
    unstamped = _ctx(tmp_path)
    _initialize_owner_directives(unstamped, [{"role": "user", "content": message}])
    assert ow.FIELD not in ow.governing_words_for_schedule(unstamped)
    assert ow.safety_sources(unstamped) == [{"source": "initial_text", "content": message}]


def test_project_first_message_is_never_added_to_the_words(tmp_path):
    project_words = "Start the Quotas project"
    _bind(tmp_path, source_text=project_words)
    in_corpus = _ctx(tmp_path, metadata={"project_id": "p"},
                     directives=[{"source": "initial_user", "content": project_words}])
    assert _texts(ow.governing_words_for_schedule(in_corpus)[ow.FIELD]) == [project_words]
    elsewhere = _ctx(tmp_path, metadata={"project_id": "p"},
                     directives=[{"source": "initial_user", "content": "Fix the quota bar"}])
    assert _texts(ow.governing_words_for_schedule(elsewhere)[ow.FIELD]) == ["Fix the quota bar"]


def test_schedule_never_reads_dialogue_and_a_render_reads_the_room_once(tmp_path, monkeypatch):
    """A native helper's field is computed from what the run holds: no dialogue is read. A handoff's render
    (``work_words``) reads the bound room once, whatever the set's size; the history resolver does read the store."""
    import ouroboros.chat_chain as chat_chain
    import ouroboros.dialogue_store as ds
    import ouroboros.project_dialogue as project_dialogue

    # Arranged before the refusal: the first bind of a fresh root creates its current store, and that first-touch
    # import (the boot's job on an install) reads the dialogue store's probes; the claims below are about the run.
    room = _project(tmp_path)
    refuse = _raising(AssertionError("the dialogue store was read"))
    for module, name in ((ds, "iter_probes"), (ds, "annotation_sources"), (project_dialogue, "resolve_owner_message_source"),
                         (chat_chain, "room_rows"), (project_dialogue, "project_origin_rows")):
        monkeypatch.setattr(module, name, refuse)
    ref = build_owner_message_ref(chat_id=room, client_message_id="msg-9", ts=TS, text="Go")
    ctx = _ctx(tmp_path, metadata={"origin_message_ref": ref, "root_task_id": ROOT},
               directives=[{"source": "initial_user", "content": "Go"}, {"source": "owner_mailbox", "content": "On"}])
    assert _texts(ow.governing_words_for_schedule(ctx)[ow.FIELD]) == ["Go", "On"]
    reads: list = []
    monkeypatch.setattr(chat_chain, "room_rows", lambda root, room_id, **_kw: reads.append(int(room_id)) or iter(()))
    monkeypatch.setattr(project_dialogue, "project_origin_rows", lambda root, chat, **kw: reads.append(int(chat)) or [])
    assert "\nGo\n" in ow.owner_words_text(ctx) and reads == [room, room]
    # The substitution is live: the history resolver does read the store, and trips it.
    _annotate(tmp_path, "msg-9")
    with pytest.raises(AssertionError, match="dialogue store was read"):
        ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})


@pytest.mark.parametrize("facts, shown", [
    ({"kind": "file", "unavailable": "missing"}, "notes.txt (unavailable)"),
    ({"mime": "text/plain", "unavailable": "missing"}, "notes.txt (text/plain, unavailable)"),
    ({"size": 0}, "notes.txt (0 bytes)"),
    ({}, "notes.txt"),
])
def test_a_file_recorded_without_its_type_or_size_stays_named_and_the_words_still_render(tmp_path, facts, shown):
    """A missing upload can leave just a name and an unavailable marker (#6740).
    Keep the message and show only the attachment facts the host recorded."""
    from ouroboros.chat_uploads import retained_attachments_note

    file = {"name": "notes.txt", **facts}
    line = f"[Host-retained attachments: {shown}]"
    assert retained_attachments_note([file]) == line
    ctx = _ctx(tmp_path, directives=[{"source": "owner_mailbox", "content": "See the file", "attachments": [file]}])
    text = ow.render_owner_words(ow.directive_owner_rows(ctx), audience="child", root_task_id=ROOT, gaps=[])
    assert f"\nSee the file\n{line}" in text


def test_a_handoff_renders_the_rooms_rows_live_dated_in_the_unions_order_and_every_ingress_branch(tmp_path, monkeypatch):
    """The set a handoff renders, in order: the tree's rows, the rows held as context, the bound room's rows read
    here, the Project's origin row, the rows marks in force target — each under its reference and the time its room
    accepted it. Two «да» on two dates are two rows; a row's file is named under its words; a room that cannot be
    read is one typed gap line beside the rows that could. Then one row from each branch that records my human's
    words, dated as its room accepted it, else ``received`` (when the host got it), else undated: never invented."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import row_address
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.owner_relay import inject_relay, stamped_refs, words_unseen_in
    from ouroboros.store import StoreError

    origin = build_owner_message_ref(chat_id=1, client_message_id="msg-o", ts=_at(0), text="Start the Quotas project")
    room = _project(tmp_path, origin={"ref": origin, "text": "Start the Quotas project", "snapshot": {"projectable": True}})
    file = {"upload": "u1", "name": "quota.png", "mime": "image/png", "kind": "image", "size": 1234, "sha256": "ab" * 32}
    _chat(tmp_path, _in_row("да", "cm-d1", ts=_at(1), chat_id=room), _in_row("да", "cm-d2", ts=_at(2), chat_id=room),
          _in_row("See the file", "cm-f", ts=_at(3), chat_id=room, attachments=[file]),
          {**_in_row("Ouroboros says", "out-1", ts=_at(4), chat_id=room), "direction": "out"},
          _in_row("Main room words", "cm-main", ts=_at(5)))
    door = build_owner_message_ref(chat_id=room, client_message_id="cm-door", ts=_at(1), text="Fix the quota bar")
    ctx = _ctx(tmp_path, metadata={"origin_message_ref": door, "root_task_id": ROOT},
               directives=[{"source": "initial_user", "content": "Fix the quota bar"}])
    ctx._held_owner_messages = {"row:ctx": {**_in_row("Went to another work", "cm-ctx", ts=_at(6), chat_id=room),
                                            "carried": {"went_to": "other01"}}}
    marked = dict(ds.accepted_row(tmp_path, 1, "cm-main").row)
    assert ChronicleStore(tmp_path).mark(row_address(marked), "keep this in view", MIND, room_id=str(room)).ok
    rows, absent, gaps = ow.work_words(ctx)
    assert _stamps(rows) == [
        ("ctx", f"chat {room} / cm-door", _at(1), "Fix the quota bar"),
        ("went to other01", f"chat {room} / cm-ctx", _at(6), "Went to another work"),
        ("room", f"chat {room} / cm-d1", _at(1), "да"), ("room", f"chat {room} / cm-d2", _at(2), "да"),
        ("room", f"chat {room} / cm-f", _at(3), "See the file"),
        ("origin", "chat 1 / msg-o", _at(0), "Start the Quotas project"),
        ("marked", "chat 1 / cm-main", _at(5), "Main room words")] and (absent, gaps) == ("", [])
    text = ow.render_owner_words(rows, audience="child", root_task_id=ROOT, gaps=gaps)
    assert f"[{_at(3)} · owner · room_message · chat {room} / cm-f]\nSee the file\n[Host-retained attachments: quota.png (image/png, 1234 bytes)]\n" in text
    assert text.count("\nда\n") == 2 and "Ouroboros says" not in text
    # A held context row's stamp names where it went, between its source and its reference; a room row's has no
    # such part; every parser still takes the reference last: the held row is seen by it, and unseen without it.
    held = f"[{_at(6)} · owner · owner_mailbox of task {ROOT} · went to other01 · chat {room} / cm-ctx]"
    assert f"{held}\nWent to another work\n" in text and text.count(" · went to ") == 1
    assert {f"chat {room} / cm-ctx", f"chat {room} / cm-f"} <= stamped_refs(text) and "went to other01" not in stamped_refs(text)
    assert stamped_refs(ow.words_stamp({"source": ow.REPLY_TARGET, "author": "Ann", "ref": "row:abc"})) == set()
    assert words_unseen_in(ctx, text) == [] and [row["ref"] for row in words_unseen_in(
        ctx, text.replace(f"chat {room} / cm-ctx", f"chat {room} / cm-gone"))] == [f"chat {room} / cm-ctx"]
    # The other side: a room that cannot be read is one gap line; the tree's, the held, the origin and the marked
    # rows stay. An origin read that fails is its own line; a room read that may lack rows says so.
    monkeypatch.setattr("ouroboros.chat_chain.room_rows", _raising(OSError("locked")))
    rows, absent, gaps = ow.work_words(ctx)
    assert ([row["carrier"] for row in rows], absent) == (["ctx", "went to other01", "origin", "marked"], "")
    reader = f"the host's memory_read(room_id='{room}', rows=true) reads that room"  # whose reader it is, for every audience
    assert gaps == [f"[Host fact: my human's rows of room {room} could not be read here (OSError); {reader}.]"]
    assert ow.render_owner_words(rows, audience="child", gaps=gaps).endswith("Main room words\n\n" + gaps[0])
    monkeypatch.setattr("ouroboros.chat_chain.room_rows",
                        lambda root, room_id, gaps=None, **_kw: gaps.add("appearances_deriving") or iter(()))
    monkeypatch.setattr("ouroboros.project_dialogue.project_origin_rows", _raising(KeyError("binding")))
    rows, _absent, gaps = ow.work_words(ctx)
    assert [row["carrier"] for row in rows] == ["ctx", "went to other01", "marked"] and gaps == [
        f"[Host fact: my human's rows of room {room} read here may lack some (Rows this room shows but that were "
        f"written elsewhere are still being indexed); {reader}.]",
        f"[Host fact: the origin rows the Project retained for room {room} could not be read here (KeyError); {reader}.]"]
    # Bindings that cannot be read now leave the room unknown: one line in place of a Project's rows and Main's marks.
    monkeypatch.setattr("ouroboros.projects_registry.project_chat_for_task_tree", _raising(StoreError("bindings")))
    rows, _absent, gaps = ow.work_words(ctx)
    assert [row["carrier"] for row in rows] == ["ctx", "went to other01"] and gaps == [
        "[Host fact: the room of this work could not be read here (its task bindings cannot be read now); "
        "the host's memory_read(room_id='*') lists every open room.]"]
    monkeypatch.undo()
    # Every ingress branch, through its own seam. A root in Main: the door; owner mail with its chat row held and
    # without one; an answer with its row; a card frame; a direct delivery with a dated payload, an undated one
    # and plain text; a relayed quote. A confirmed place account's words mid-turn are recorded dated as
    # provenance (``PLACE_CONFIRMED``, outside the set): an order exists only through a verified cite.
    main = build_owner_message_ref(chat_id=1, client_message_id="cm-door", ts=_at(1), text="Build it")
    root = _ctx(tmp_path, task_id="main0001", metadata={"origin_message_ref": main, "origin_message_text": "Build it"})
    messages = [{"role": "user", "content": "Build it"}]
    _initialize_owner_directives(root, messages)
    answer = _in_row("1. Publish it", "cm-ans", ts=_at(3))
    _chat(tmp_path, _in_row("Add charts", "cm-mail", ts=_at(2)), answer, _in_row("Direct too", "direct-1", ts=_at(4)))
    write_owner_message(tmp_path, "Add charts", "main0001", msg_id="mail-1", client_message_id="cm-mail")
    write_owner_message(tmp_path, "Mailbox only", "main0001", msg_id="mail-2")
    card = {"quiz_id": "q7", "question": "Publish?", "state": "answered", "answered_index": 0,
            "options": ["Publish it", "Not now"], "delivery": {"answer_row": answer}}
    write_owner_message(tmp_path, "[Owner quiz answer] quiz q7", "main0001", msg_id="qa-7", kind=KIND_QUIZ_ANSWER,
                        quiz_delivery={"task_id": "asker", "quiz_id": "q7", "answer_snapshot": card})
    write_owner_message(tmp_path, "[Card] a submitted form", "main0001", msg_id="card-1", kind=KIND_CARD_INPUT,
                        card_press={"task_id": "chart-maker", "card_id": "card_7777777777777777", "request_id": "chart-form",
                                    "submission": {"title": "Charts", "label": "Save", "values": {"caption": "typed into the card"}}})
    write_task_message(tmp_path, "[Place event]", "main0001", source_task_id="place-run", provenance="place_event",
                       msg_id="pl-1", sender_origin={"conversation_key": "tg:123"},
                       place_arrival={"owner_words": "Place words mid-turn", "source_event_id": "ev-2", "message": {}})
    incoming: queue.Queue = queue.Queue()
    incoming.put({"text": "Direct too", "client_message_id": "direct-1", "ts": _at(4)})
    incoming.put({"text": "Undated payload", "client_message_id": "direct-2"})
    incoming.put("Plain direct text")
    _drain_incoming_messages(messages, incoming, tmp_path, "main0001", None, set(), owner_ctx=root)
    quoted = _in_row("Quoted by the teller", "cm-relay", ts=_at(5))
    inject_relay(root, {"owner_rows": [quoted], "text": "note", "relay": {"relay_id": "r1"}, "source_task_id": "t"}, messages)
    from ouroboros.answer_facts import unrecorded_entry_text
    from ouroboros.presence_runner import presence_chat_id

    legacy_form = unrecorded_entry_text("Save")
    received = {row["content"]: row.get("received") for row in root._owner_directives}
    assert all(received[text] for text in ("Undated payload", "Plain direct text", "Mailbox only",
                                           legacy_form, "Place words mid-turn"))
    rows = [row for row in ow.work_words(root)[0] if row["source"] != ow.REPLY_TARGET]
    assert _stamps(rows) == [
        ("ctx", "chat 1 / cm-door", _at(1), "Build it"),
        ("ctx", "chat 1 / direct-1", _at(4), "Direct too"),
        ("ctx", "msg direct-2", f"received {received['Undated payload']}", "Undated payload"),
        ("ctx", "", f"received {received['Plain direct text']}", "Plain direct text"),
        ("ctx", "chat 1 / cm-mail", _at(2), "Add charts"),
        ("ctx", "msg mail-2", f"received {received['Mailbox only']}", "Mailbox only"),
        ("ctx", "chat 1 / cm-ans", _at(3), PRESSED.format("1. Publish it")),  # a press: an act, never words
        ("ctx", "msg card-1", f"received {received[legacy_form]}", legacy_form),
        ("ctx", "chat 1 / cm-relay", _at(5), "Quoted by the teller")]
    [form] = [row for row in rows if row["ref"] == "msg card-1"]
    assert form["source"] == "owner_card_input"
    # Its snapshot kept values, so it reads as a form (``card_store.press_snapshot``), as ``legacy_form`` says: the fact
    # carries that kind for its readers (``answer_facts.card_reference``), never words.
    assert form["answer_input"] == {"source_task_id": "chart-maker", "card_id": "card_7777777777777777",
                                    "reply_address": "card card_7777777777777777 of task chart-maker",
                                    "pressed_label": "Save", "submitted_values": {"caption": "typed into the card"},
                                    "form": True}
    assert not ow.owner_words_contain(root, "typed into the card")
    assert ow.render_owner_words(rows, audience="child").count("[received ") == 4
    place = [item for item in root._owner_directives if item.get("content") == "Place words mid-turn"]
    assert [(item["source"], item.get("msg_id"), item.get("carried")) for item in place] == [
        (ow.PLACE_CONFIRMED, f"chat {presence_chat_id('tg:123')} / ev-2", True)]
    # A place turn's opening: the confirmed account's words are provenance under the event's reference, in no
    # set; a presence contact's late answer (the card's ``answered_at``); and a row recorded before the update
    # (as recorded, read under its held row's room).
    focus = {"addressed": True, "actor": {"owner_confirmed": True}, "room_chat_id": 555}
    opening = _ctx(tmp_path, task_id="pres0001", task_type="presence", metadata={
        "focus": focus, "presence": {"observed_text": "Place words at the opening", "event": {"source_event_id": "ev-1"}}})
    _initialize_owner_directives(opening, [{"role": "user", "content": "[event frame]"}])
    assert _stamps(ow.work_words(opening)[0]) == [] and [
        (item["source"], item.get("msg_id"), item.get("carried")) for item in opening._owner_directives
        if item.get("source") == ow.PLACE_CONFIRMED] == [(ow.PLACE_CONFIRMED, "chat 555 / ev-1", True)]
    late_card = {"quiz_id": "q9", "question": "Go?", "state": "answered", "answered_index": 1, "options": ["No", "Yes"],
                 "presence_contact": True, "answered_after_terminal": True, "answered_at": _at(6)}
    late = _ctx(tmp_path, task_id="late0001", metadata={"late_answer": {
        "task_id": "asker", "quiz_id": "q9", "answer_snapshot": {"task_id": "asker", "quiz": late_card}}})
    _initialize_owner_directives(late, [{"role": "user", "content": "[late answer frame]"}])
    assert _stamps(ow.work_words(late)[0]) == [("ctx", "", _at(6), PRESSED.format("2. Yes")),
                                               ("ctx", "quiz q9 of task asker", "", "Go?\n1. No\n2. Yes\n(host record: my human pressed option 2)")]
    before = _ctx(tmp_path, task_id="pre0001", metadata={"objective_author": {"kind": "task", "task_id": ROOT}, "owner_corpus": [
        {"source": "owner_mailbox", "content": "Add charts", "msg_id": "mail-1", "client_message_id": "cm-mail"},
        {"source": "owner_mailbox", "content": "Never held", "msg_id": "mail-9", "client_message_id": "cm-9"}]})
    _initialize_owner_directives(before, [{"role": "user", "content": "a drafted objective"}])
    before._held_owner_messages = {"row:held": _in_row("Add charts", "cm-mail", ts=_at(2))}
    assert _stamps(ow.work_words(before)[0]) == [("ctx", "chat 1 / cm-mail", _at(2), "Add charts"),
                                                 ("ctx", "msg mail-9", "", "Never held")]
    assert ow._earlier_refs(before) == {"chat 1 / cm-mail": "msg mail-1"}


def test_birth_capture_keeps_known_row_coordinates_without_changing_governing_text(tmp_path):
    from ouroboros import memory_view as mv
    from ouroboros.memory_form_facts import ordinary_composition
    from ouroboros.owner_relay import task_words_text
    from ouroboros.chat_chain import row_address, format_address
    from ouroboros.tools.chronicle import _memory_read

    row = _in_row("BODY_ONLY governing", "known-row", chat_id=1)
    origin = build_owner_message_ref(chat_id=1, client_message_id="known-row", ts=TS, text=row["text"])
    room = _project(tmp_path, origin={"ref": origin, "text": row["text"]})
    _chat(tmp_path, row)
    inherited = ow._row(row["text"], source="owner_mailbox", carrier="ctx", task_id=ROOT,
                        ts=TS, ref="chat 1 / known-row")
    child = {"id": "birth-child", "parent_task_id": ROOT, "root_task_id": ROOT,
             "metadata": {"delegation_role": "subagent", ow.FIELD: [inherited]}}
    metadata = {}
    plain = task_words_text(tmp_path, child, indent=mv.INDENT)
    observed = task_words_text(tmp_path, child, indent=mv.INDENT, source_metadata=metadata)
    assert observed == plain and observed.count(row["text"]) == 1
    source = next(s for s in metadata["rows"] if s["ref"] == inherited["ref"])
    assert source["address"] == format_address(row_address(row))
    assert source["source"] == "owner_mailbox" and source["carrier"] == "ctx"
    assert "BODY_ONLY" not in json.dumps(metadata) and "text" not in source
    spec = mv.view_spec_for_task(child, tmp_path)
    snap = mv.capture_memory_view(tmp_path, child, spec)
    assert snap.owner_words == plain and snap.owner_words_sources == metadata
    restored = mv.snapshot_from_json(mv.snapshot_json(snap))
    part = next(p for p in ordinary_composition(restored)["blocks"]["room"]["parts"] if p["kind"] == "owner_words")
    assert "source_gap" not in part
    exact = next(s for s in part["sources"] if s["ref"] == inherited["ref"])
    assert exact["read"]["arguments"] == {"room_id": str(room), "rows": True,
        "from": source["address"], "to": source["address"]}
    assert exact["address"].startswith("row:1@") and exact["origin_ref"] == origin
    assert row["text"] in _memory_read(_ctx(tmp_path, chat_id=room), **exact["read"]["arguments"])
    assert "BODY_ONLY" not in json.dumps(part)
    old = json.loads(mv.snapshot_json(snap))
    old.pop("owner_words_sources")
    legacy = mv.snapshot_from_json(json.dumps(old))
    assert mv.render_room(legacy) == mv.render_room(snap)
    legacy_part = next(p for p in ordinary_composition(legacy)["blocks"]["room"]["parts"] if p["kind"] == "owner_words")
    assert legacy_part["source_gap"] and not legacy_part["sources"]
    # Empty governing coordinates keep exactly the canonical bytes the view had before they were captured.
    assert mv.snapshot_json(legacy) == json.dumps(old, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    changed = {**child, "metadata": {**child["metadata"], ow.FIELD: [{**inherited, "text": "Earlier captured words"}]}}
    old_sources = {}
    old_text = task_words_text(tmp_path, changed, source_metadata=old_sources)
    assert "Earlier captured words" in old_text and "BODY_ONLY governing" not in old_text
    old_source = next(s for s in old_sources["rows"] if s["ref"] == inherited["ref"])
    assert "address" not in old_source  # same client id is not proof that today's row has the old words


def test_governing_capture_keeps_a_held_replys_author_and_unresolved_memberships(tmp_path):
    from ouroboros import dialogue_store as ds, memory_view as mv
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_form_facts import ordinary_composition
    from ouroboros.owner_relay import task_words_text

    room = _project(tmp_path)
    marked = _in_row("Remember this", "marked", ts=_at(2))
    _chat(tmp_path, marked)
    marked = ds.accepted_row(tmp_path, 1, "marked").row
    assert ChronicleStore(tmp_path).mark(row_address(marked), "A reminder", MIND, room_id=str(room)).ok
    foreign = tmp_path / "other-store"
    reply = {**_in_row("Earlier reply", "reply"), "direction": "out"}
    reply_ref = format_address(row_address(reply))
    held = _in_row("Continue", "held", ts=_at(3), reply_to={"address": reply_ref})
    _chat(foreign, reply, held)
    held_ref = format_address(row_address(held))
    child = {"id": "helper", "parent_task_id": ROOT, "root_task_id": ROOT,
             "metadata": {"delegation_role": "subagent"},
             "held_owner_messages": {held_ref: {**held, "_owner_source_root": str(foreign)}}}
    snap = mv.capture_memory_view(tmp_path, child, mv.view_spec_for_task(child, tmp_path))
    assert snap.owner_words == task_words_text(tmp_path, child, indent=mv.INDENT)
    sources = next(p["sources"] for p in ordinary_composition(snap)["blocks"]["room"]["parts"]
                   if p["kind"] == "owner_words")
    by_ref = {s["ref"]: s for s in sources}
    assert by_ref["chat 1 / held"]["address"] == held_ref
    assert by_ref["chat 1 / marked"]["address"] == format_address(row_address(marked))
    assert by_ref[reply_ref]["source"] == ow.REPLY_TARGET
    assert by_ref[reply_ref]["author"] == ow.reply_target(foreign, {"address": reply_ref})["author"]
    assert by_ref[reply_ref]["address"] == reply_ref
    assert all(s.get("read_gap") and "read" not in s for s in by_ref.values())


def _marked_replies(tmp_path, scope):
    """A Project work, and in Main four messages of my human's under marks: a reply to a long message of mine, a typed
    "yes" beside a pressed option, a typed answer without a press and a reply to an earlier message of their own."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chronicle_store import ChronicleStore

    def reply(row, role, label):
        return {"address": format_address(row_address(row)), "role": role, "author_label": label, "kind": "message",
                "snippet": row["text"][:60] + "…", "chars": len(row["text"])}
    room = _project(tmp_path)
    mine = {**_in_row("I could publish the notes myself. " + "A detail of another work. " * 40 + "MY_LAST_LINE", "mine"),
            "direction": "out"}
    rule = _in_row("Rules for every project. " + "One more rule. " * 40 + "THEIR_LAST_RULE", "rule", ts=_at(1))
    card = {"quiz_id": "q7", "question": "Who publishes? " + "The story of the card. " * 30 + "CARD_LAST_LINE", "state": "answered",
            "options": ["Nobody", "The host"], "option_details": ["We wait", "Only within the team"], "assumption": "CARD_ASSUMPTION"}
    answers = [
        _in_row("Publish them yourself. But never write to customers.", "theirs", ts=_at(2), reply_to=reply(mine, "assistant", "Ouroboros")),
        {**_in_row("yes", "press", ts=_at(3)), "type": "quiz_answer", "task_id": "asker", "quiz": {**card, "answered_index": 1, "comment": "yes"}},
        {**_in_row("the 1st", "typed", ts=_at(4)), "type": "quiz_answer", "task_id": "asker", "quiz": {**card, "quiz_id": "q8", "comment": "the 1st"}},
        _in_row("Keep them everywhere", "keep", ts=_at(5), reply_to=reply(rule, "user", "You"))]
    _chat(tmp_path, mine, rule, *answers, _in_row("Words in this project", "here", ts=_at(6), chat_id=room))
    store = ChronicleStore(tmp_path)
    for row in answers:
        target = row_address(ds.accepted_row(tmp_path, 1, row["client_message_id"]).row)
        assert store.mark(target, "I act on this", MIND, room_id=str(room if scope == "room" else 1), scope=scope).ok
    return room, reply(mine, "assistant", "Ouroboros")["address"], store


@pytest.mark.parametrize("scope", ["global", "room"])
def test_a_global_mark_brings_their_words_whole_and_my_old_text_in_a_line(tmp_path, scope):
    """A mark quotes a part, so the condition in the rest of my human's message must reach a helper and a session. My own
    old message or card about another work must not come whole: a real order carried a hundred thousand characters of
    such. A mark of this very room brings it whole, and so do reviewers, whose marks stand without quotes."""
    from ouroboros.owner_relay import task_words_text
    from ouroboros.subagent_work_order import continuation_words_tail

    _room, asked, _store = _marked_replies(tmp_path, scope)
    child = {"id": "helper", "parent_task_id": ROOT, "root_task_id": ROOT, "metadata": {"delegation_role": "subagent"}}
    ctx = _ctx(tmp_path, metadata={"root_task_id": ROOT}, directives=[{"source": "initial_user", "content": "Fix it"}])
    order = ow.governing_words_for_schedule(ctx, session=True)
    whole = scope == "room"
    for told in (task_words_text(tmp_path, child), ow.render_owner_words(order[ow.ROOM_FIELD], audience="session"),
                 continuation_words_tail(ctx, {})):
        assert "Publish them yourself. But never write to customers." in told and "Words in this project" in told
        assert "THEIR_LAST_RULE" in told  # an earlier instruction of theirs is never shortened
        assert [part in told for part in ("MY_LAST_LINE", "CARD_LAST_LINE", "CARD_ASSUMPTION")] == [whole] * 3
        assert (f"customers.\n[Reply to Ouroboros {asked} (message): I could publish" in told) is not whole
        for line in (" Options: 1. Nobody; 2. The host. (host record: my human pressed option 2: Only within the team)]",
                     "[Answer to a card of Ouroboros, task asker, quiz q8 of task asker: Who publishes? "):
            assert (line in told) is not whole
    assert "MY_LAST_LINE" in ow.work_words_text(ctx) and "CARD_ASSUMPTION" in ow.work_words_text(ctx)  # reviewers


@pytest.mark.parametrize("malformed,child,bound", [(True, False, ROOT), (False, False, ROOT),
                                                  (False, True, ROOT), (False, True, "grandparent")])
def test_a_plan_uses_one_verified_project_for_the_dialogue_and_owner_words(tmp_path, malformed, child, bound):
    from ouroboros.projects_registry import create_project
    from ouroboros.tools.plan_dialogue import attach_own_dialogue
    from tests._store_shared import seed_result

    ctx = _ctx(tmp_path, task_id="helper" if child else ROOT, chat_id=1, metadata={"root_task_id": ROOT},
               directives=[{"source": "initial_user", "content": "Tree instruction"}])
    registered = _project(tmp_path, task_id=bound)
    other = create_project(tmp_path, "other", name="Unrelated project")["chat_id"]
    seed_result(tmp_path, ROOT, {"status": "running", "chat_id": 1})
    if child:
        ctx.task_metadata["parent_task_id"] = "middle"
        seed_result(tmp_path, "middle", {"status": "running", "parent_task_id": bound, "root_task_id": ROOT})
        if bound != ROOT:
            seed_result(tmp_path, bound, {"status": "running", "parent_task_id": ROOT, "root_task_id": ROOT})
    bindings = load_bindings(tmp_path)
    bindings["bindings"][bound]["project_chat_id"] = str(registered) if malformed else other
    save_bindings(tmp_path, bindings)
    _chat(tmp_path, _in_row("Before the move", "written-in-main", task_id=bound),
          _in_row("Unrelated request", "other", chat_id=other),
          _in_row("Registered request", "right", chat_id=registered), _in_row("Private Main message", "main"))

    manifest = attach_own_dialogue(ctx, tmp_path, {}, "plan", persist=True)
    words, own = manifest["owner_words"], manifest["own_dialogue"]
    assert "Tree instruction" in words and "Private Main message" not in words
    assert "Unrelated request" not in words + own["text"]
    assert f"chat:{other}" not in {item["locator"] for item in manifest["related_rooms"]}
    assert "Unrelated project" not in {item["label"] for item in manifest["related_rooms"]}
    if malformed:
        assert own == {"chat_id": None, "gap": "own_room_unavailable", "text": ""}
        for text in (words, ow.owner_words_text(ctx)):
            assert "the room of this work could not be read" in text
            assert "Tree instruction" in text and "Registered request" not in text
    else:
        assert own["chat_id"] == registered
        assert "Registered request" in own["text"] and "Registered request" in words
        assert "Before the move" in own["text"] and "Before the move" in words
        assert "Before the move" not in str(ow.project_words(tmp_path, other))


def test_a_related_room_keeps_its_own_address_when_another_binding_names_it_by_mistake(tmp_path):
    from ouroboros.projects_registry import create_project
    from ouroboros.tools.plan_dialogue import attach_own_dialogue
    from tests._store_shared import seed_result

    parent_chat = _project(tmp_path, task_id="middle")
    root_chat = create_project(tmp_path, "rootproject")["chat_id"]
    seed_result(tmp_path, ROOT, {"status": "running", "chat_id": root_chat})
    bindings = load_bindings(tmp_path)
    bindings["bindings"]["middle"]["project_chat_id"] = root_chat
    save_bindings(tmp_path, bindings)
    ctx = _ctx(tmp_path, task_id="helper", metadata={"parent_task_id": "middle", "root_task_id": ROOT})
    manifest = attach_own_dialogue(ctx, tmp_path, {}, "plan")
    assert manifest["own_dialogue"]["chat_id"] == parent_chat
    assert {row["locator"] for row in manifest["related_rooms"]} == {"chat:1", f"chat:{root_chat}"}


@pytest.mark.parametrize("chat", [1, 0, 1_200_000_000_001])
def test_a_plan_keeps_unbound_dialogue_out_of_its_owner_words(tmp_path, chat):
    from ouroboros.chat_chain import row_address
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.plan_dialogue import attach_own_dialogue

    ctx = _ctx(tmp_path, chat_id=chat)
    marked = _in_row("Main reminder", "marked")
    _chat(tmp_path, marked, _in_row("Only in dialogue", "another", chat_id=chat))
    assert ChronicleStore(tmp_path).mark(row_address(marked), "Remember this", MIND, room_id="1").ok
    manifest = attach_own_dialogue(ctx, tmp_path, {}, "plan")
    assert manifest["own_dialogue"]["chat_id"] == chat and "Only in dialogue" in manifest["own_dialogue"]["text"]
    assert "Main reminder" in manifest["owner_words"] and "Only in dialogue" not in manifest["owner_words"]


def test_a_plan_keeps_main_marks_when_the_reservations_document_is_broken(tmp_path, monkeypatch):
    from ouroboros.chat_chain import row_address
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.tools import plan_dialogue as plan
    from tests._store_shared import seed_result

    ctx = _ctx(tmp_path, chat_id=1, directives=[{"source": "initial_user", "content": "Tree instruction"}])
    seed_result(tmp_path, ROOT, {"status": "running", "chat_id": 1})
    marked = _in_row("Main reminder", "marked")
    _chat(tmp_path, marked, _in_row("Only in dialogue", "another"))
    assert ChronicleStore(tmp_path).mark(row_address(marked), "Remember this", MIND, room_id="1").ok
    registry_path(tmp_path).write_text('{"projects":[', encoding="utf-8")
    calls = []
    resolve, reservations = plan.work_room, plan._project_maps
    monkeypatch.setattr(plan, "work_room", lambda *a, **kw: calls.append("room") or resolve(*a, **kw))
    monkeypatch.setattr(plan, "_project_maps", lambda root: calls.append("maps") or reservations(root))
    monkeypatch.setattr(plan, "read_room_source", lambda *a, **kw: pytest.fail("no verified reservations"))
    monkeypatch.setattr(plan, "related_rooms", lambda *a, **kw: pytest.fail("no verified reservations"))
    monkeypatch.setattr(ow, "_room_of", lambda *a: pytest.fail("the work's address was already read"))

    manifest = plan.attach_own_dialogue(ctx, tmp_path, {}, "ask", persist=True)
    assert calls == ["room", "maps"]
    assert manifest["own_dialogue"] == {"chat_id": 1, "gap": "own_room_unavailable", "text": ""}
    assert manifest["related_rooms"] == [] and manifest["related_rooms_gap"]
    words = manifest["owner_words"]
    assert "Tree instruction" in words and "Main reminder" in words
    assert "Only in dialogue" not in words and "the room of this work could not be read" not in words


@pytest.mark.parametrize("fault", [
    "lost", "pending", "web", "broken",
    pytest.param({"id": "bad/id", "chat_id": 7}, id="invalid-id"),
    pytest.param({"id": "other", "chat_id": "7"}, id="text-chat"),
    pytest.param({"id": "other", "chat_id": True}, id="boolean-chat"),
    pytest.param({"id": "other", "chat_id": 2**63}, id="oversized-chat"),
    pytest.param({"id": "known", "chat_id": 7}, id="duplicate-id"),
    pytest.param({"id": "other", "chat_id": 8}, id="duplicate-chat"),
])
def test_a_main_plan_never_mirrors_unstamped_rows_from_an_unconfirmed_registry(tmp_path, fault):
    from ouroboros.chat_chain import row_address
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.project_registry_recovery import registry_path, witness_path
    from ouroboros.tools.plan_ask import attachment_manifest
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, render_dialogue
    from tests import _dialogue
    from tests._store_shared import seed_result

    ctx = _ctx(tmp_path, chat_id=1, directives=[{"source": "initial_user", "content": "Tree instruction"}])
    seed_result(tmp_path, ROOT, {"status": "running", "chat_id": 1})
    marked = _in_row("Main reminder", "marked")
    _chat(tmp_path, marked)
    assert ChronicleStore(tmp_path).mark(row_address(marked), "Remember this", MIND, room_id="1").ok
    _chat(tmp_path, _in_row("Private Project row", "old", chat_id=7, source="web" if fault == "web" else ""))
    if fault == "lost":
        witness_path(tmp_path).touch()
    elif fault == "pending":
        _dialogue.seed(tmp_path, live={"chat": [_in_row("Awaiting import", "pending")]})
    elif fault == "broken":
        registry_path(tmp_path).write_text('{"projects":[', encoding="utf-8")
    elif isinstance(fault, dict):
        registry_path(tmp_path).write_text(json.dumps({"projects": [{"id": "known", "chat_id": 8}, fault]}), encoding="utf-8")

    plan = attach_own_dialogue(ctx, tmp_path, {}, "ask", persist=True)
    assert plan["own_dialogue"] == {"chat_id": 1, "gap": "own_room_unavailable", "text": ""}
    assert plan["related_rooms"] == [] and plan["related_rooms_gap"]
    assert "Tree instruction" in plan["owner_words"] and "Main reminder" in plan["owner_words"]
    assert "Private Project row" not in str(plan)
    conversation, pointers = render_dialogue(plan)
    assert "own room source unavailable" in conversation and "related rooms could not be checked" in pointers

    locators = ["chat:1", "chat:1::lines=2-3"]
    manifest = attachment_manifest(ctx, locators, state_root=tmp_path, task_id=ROOT,
                                   system_root=tmp_path, active_root=tmp_path)
    assert not manifest["attached"]
    assert [item["locator"] for item in manifest["omissions"] if item["reason"].startswith("chat_unreadable:")] == locators


def test_a_first_main_plan_keeps_the_dialogue_beside_an_unregistered_workspace(tmp_path):
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.tools.plan_dialogue import attach_own_dialogue
    from tests._store_shared import seed_result

    (tmp_path / "projects/proj_local/knowledge").mkdir(parents=True)
    seed_result(tmp_path, ROOT, {"status": "running", "chat_id": 1, "project_id": "proj_local"})
    _chat(tmp_path, _in_row("Here in Main", "main", source="web"), _in_row("Earlier mirror", "old", chat_id=7))
    plan = attach_own_dialogue(_ctx(tmp_path), tmp_path, {}, "ask")
    own = plan["own_dialogue"]
    assert own["chat_id"] == 1 and own["label"] == "Main"
    assert "Here in Main" in own["text"] and "Earlier mirror" in own["text"]
    assert not plan.get("related_rooms_gap") and not registry_path(tmp_path).exists()


def test_a_main_plan_cannot_borrow_a_displays_earlier_empty_map(tmp_path):
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.room_membership import history_reservations
    from ouroboros.store_bindings import one_read
    from ouroboros.tools.plan_dialogue import attach_own_dialogue

    ctx = _ctx(tmp_path, chat_id=1)
    _chat(tmp_path, _in_row("Main row", "first"), _in_row("Project row", "other", chat_id=7))
    with one_read():
        assert not history_reservations(tmp_path).by_chat
        registry_path(tmp_path).write_text('{"projects":[{"id":"other","chat_id":7}]}', encoding="utf-8")
        stale = attach_own_dialogue(ctx, tmp_path, {}, "ask")
    assert stale["own_dialogue"]["gap"] and stale["related_rooms_gap"]
    fresh = attach_own_dialogue(ctx, tmp_path, {}, "later")
    assert "Main row" in fresh["own_dialogue"]["text"] and "Project row" not in str(fresh)


@pytest.mark.parametrize("drive", ["direct", "symlink", "relative", "context", "metadata"])
def test_a_plan_never_reads_project_words_through_a_rejected_history_map(tmp_path, drive):
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.project_registry_recovery import registry_path
    from ouroboros.room_membership import history_reservations
    from ouroboros.store_bindings import one_read
    from ouroboros.tools.plan_ask import attachment_manifest, state_location
    from ouroboros.tools.plan_dialogue import attach_own_dialogue
    from tests._store_shared import seed_result

    real = tmp_path / "real"
    real.mkdir()
    ctx = _ctx(real, chat_id=1, directives=[{"source": "initial_user", "content": "Tree instruction"}])
    if drive == "symlink":
        ctx.drive_root = tmp_path / "link"
        try:
            ctx.drive_root.symlink_to(real, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                pytest.skip("This Windows account cannot create directory symlinks")
            raise
    elif drive == "relative":  # a second spelling even without symlink privileges
        ctx.drive_root = real / ".." / real.name
    elif drive in {"context", "metadata"}:
        ctx.drive_root = tmp_path / "execution"
        ctx.drive_root.mkdir()
        ctx.budget_drive_root = str(real if drive == "context" else ctx.drive_root)
        if drive == "metadata":
            ctx.task_metadata["budget_drive_root"] = str(real)
    state_root, task_id = state_location(ctx)
    assert state_root == (real if drive == "context" else ctx.drive_root)
    seed_result(real, ROOT, {"status": "running", "chat_id": 1})
    _chat(real, _in_row("Legacy room words", "first"), _in_row("Other project", "other", chat_id=7))
    with one_read():
        assert not history_reservations(real.resolve()).by_chat
        # Address 1 itself belongs to a legacy Project. An empty map would mirror chat 7 into it.
        registry_path(real).write_text('{"projects":[{"id":"old","chat_id":1},{"id":"other","chat_id":7}]}',
                                       encoding="utf-8")
        stale = attach_own_dialogue(ctx, state_root, {}, "ask")
        attached = attachment_manifest(ctx, ["chat:1"], state_root=state_root, task_id=task_id,
                                       system_root=tmp_path, active_root=tmp_path)
    assert "Other project" not in stale["owner_words"]
    assert stale["own_dialogue"]["gap"] and stale["related_rooms_gap"]
    assert "Tree instruction" in stale["owner_words"] and "the room of this work could not be read" in stale["owner_words"]
    assert "Other project" not in str(stale)
    assert not attached["attached"] and attached["omissions"][0]["reason"].startswith("chat_unreadable:")
    fresh = attach_own_dialogue(ctx, state_root, {}, "later", persist=True)
    assert "Legacy room words" in fresh["owner_words"] and "Legacy room words" in fresh["own_dialogue"]["text"]
    assert "Other project" not in str(fresh)
    own = fresh["own_dialogue"]
    assert read_actor_source_bytes(state_root, task_id, own["source_ref"]) == own["text"].encode()


def test_a_row_that_the_room_brings_whole_takes_no_short_line_from_its_mark(tmp_path):
    """One message under two carriers: the room's copy keeps what it answers, and the mark's short line adds nothing."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import row_address
    from ouroboros.owner_relay import task_words_text

    room, asked, store = _marked_replies(tmp_path, "global")
    reference = {"address": asked, "role": "assistant", "author_label": "Ouroboros", "kind": "message", "snippet": "I could…", "chars": 1}
    _chat(tmp_path, _in_row("Do it here", "both", ts=_at(7), chat_id=room, reply_to=reference))
    assert store.mark(row_address(ds.accepted_row(tmp_path, room, "both").row), "Here too", MIND, room_id=str(room), scope="global").ok
    told = task_words_text(tmp_path, {"id": "helper", "parent_task_id": ROOT, "root_task_id": ROOT,
                                      "metadata": {"delegation_role": "subagent"}})
    assert told.count("Do it here") == 1 and "Do it here\n[Reply to" not in told and "MY_LAST_LINE" in told


def test_carried_coordinates_do_not_enter_the_shared_governing_field_or_its_fallback(tmp_path):
    from ouroboros import memory_view as mv
    from ouroboros.owner_relay import task_words_text

    plain = ow._row("Keep the first line", source="initial_user", carrier="ctx", ts=TS)
    evidence = build_owner_message_ref(chat_id=1, client_message_id="", ts=TS, text=plain["text"])
    carried = {**plain, "origin_ref": {**evidence, "text": "Unrelated body"}}
    other = {**plain, "text": "Keep  the first line", "address": "row:1@elsewhere#0123456789ab"}
    child = {"id": "helper", ow.FIELD: [carried, other]}
    assert ow.task_governing_words(child)[0] == [plain, {**plain, "text": other["text"]}]
    assert ow.task_owner_words(tmp_path, "helper", task=child)[0] == [plain]
    source = {}
    rendered = task_words_text(tmp_path, child, indent=mv.INDENT, source_metadata=source)
    assert rendered == task_words_text(tmp_path, child, indent=mv.INDENT)
    assert len(source["rows"]) == 1 and source["rows"][0]["origin_ref"] == evidence
    assert "address" not in source["rows"][0]
    original = {"origin_message_text": plain["text"], "origin_message_ref": evidence}
    fallback, absence = ow.task_owner_words(tmp_path, "helper", task=original)
    assert absence == "" and fallback == [ow._row(plain["text"], source="origin_message",
        carrier="origin_message", task_id="helper", ts=TS, ref="chat 1")]


def test_a_helper_in_the_room_shows_a_drained_message_once_and_one_message_is_one_row_under_any_carrier(tmp_path):
    """A root bound to a Project drains one room message and schedules a helper there: the field carries the row
    under its room and client id, and the helper's first request — the field, then the room read once — shows the
    message once (a mailbox-only row keeps its ``msg`` reference). A corpus row recorded before the update (a client
    id, no room) renders under the chat reference of the row this focus holds for it, paired by client id, by quiz
    id or by a direct delivery's id; an answer to a card and a direct delivery each render once, the card beside
    the answer under the asking task's name, whichever carrier holds the row. A root bound to the room after its
    admission (its admitted chat stays) still holds a drained message's chat row, found in the bound room."""
    room = _project(tmp_path)
    _chat(tmp_path, _in_row("Add charts", "cm-mail", ts=_at(2), chat_id=room))
    write_owner_message(tmp_path, "Add charts", ROOT, msg_id="m-2", client_message_id="cm-mail")
    write_owner_message(tmp_path, "Mailbox only", ROOT, msg_id="m-3")
    door = build_owner_message_ref(chat_id=room, client_message_id="cm-door", ts=_at(1), text="Fix the quota bar")
    root = _ctx(tmp_path, metadata={"origin_message_ref": door, "root_task_id": ROOT}, chat_id=room)
    messages = [{"role": "user", "content": "Fix the quota bar"}]
    _initialize_owner_directives(root, messages)
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, ROOT, None, set(), owner_ctx=root)
    field = ow.governing_words_for_schedule(root)[ow.FIELD]
    received = next(row["received"] for row in root._owner_directives if row.get("msg_id") == "m-3")
    assert [(row["ref"], row["ts"]) for row in field] == [
        (f"chat {room} / cm-door", _at(1)), (f"chat {room} / cm-mail", _at(2)), ("msg m-3", f"received {received}")]
    child = {"id": "child01", "parent_task_id": ROOT, "root_task_id": ROOT,
             "metadata": {"delegation_role": "subagent", ow.FIELD: field}}
    from ouroboros.owner_relay import task_words_text

    first = task_words_text(tmp_path, child)
    assert first.count("Add charts") == first.count("Mailbox only") == first.count("Fix the quota bar") == 1
    assert f"[{_at(2)} · owner · owner_mailbox of task {ROOT} · chat {room} / cm-mail]\nAdd charts\n" in first
    helper = _ctx(tmp_path, task_id="child01", metadata={"delegation_role": "subagent", "parent_task_id": ROOT,
                                                         "root_task_id": ROOT, ow.FIELD: field})
    assert ow.owner_words_text(helper, audience="child") == first
    # Rows recorded before the update, carried into a drafted start under their mailbox ids; the start holds the
    # chat rows (an owner mail, an answered card, a direct delivery) and the room holds the mail too: one row each.
    card = {"quiz_id": "q7", "question": "Publish?", "state": "answered", "answered_index": 0,
            "options": ["Publish it", "Not now"]}
    answer = {**_in_row("1. Publish it", "cm-ans", ts=_at(3), chat_id=room), "type": "quiz_answer", "task_id": "asker",
              "quiz": card}
    before = _ctx(tmp_path, task_id="pre0001", metadata={
        "parent_task_id": ROOT, "root_task_id": ROOT, "objective_author": {"kind": "task", "task_id": ROOT},
        "owner_corpus": [{"source": "owner_mailbox", "content": "Add charts", "msg_id": "m-2", "client_message_id": "cm-mail"},
                         {"source": "owner_quiz_answer", "content": "1. Publish it", "msg_id": "qa-7", "quiz_id": "q7",
                          "source_task_id": "asker", "reply_to": ow.answered_card_reply(card, "asker")},
                         {"source": "direct_incoming", "content": "Direct too", "msg_id": "direct-1"}]})
    _initialize_owner_directives(before, [{"role": "user", "content": "a drafted objective"}])
    before._held_owner_messages = {"row:mail": _in_row("Add charts", "cm-mail", ts=_at(2), chat_id=room), "row:answer": answer,
                                   "row:direct": _in_row("Direct too", "direct-1", ts=_at(4), chat_id=room)}
    rows = ow.work_words(before)[0]
    assert _stamps(rows) == [
        ("ctx", f"chat {room} / cm-mail", _at(2), "Add charts"),
        ("ctx", f"chat {room} / cm-ans", _at(3), "1. Publish it"),
        ("ctx", "quiz q7 of task asker", "", "Publish?\n1. Publish it\n2. Not now\n(host record: my human pressed option 1)"),
        ("ctx", f"chat {room} / direct-1", _at(4), "Direct too")]
    assert rows[2]["author"] == "Ouroboros, task asker" and rows[2]["source"] == ow.REPLY_TARGET
    assert ow._earlier_refs(before) == {f"chat {room} / cm-mail": "msg m-2", f"chat {room} / cm-ans": "msg qa-7",
                                        f"chat {room} / direct-1": "msg direct-1"}
    # Unpaired, named: a pre-update row whose chat row no focus holds keeps its mailbox reference, once, its card
    # beside it as its corpus row carries it.
    before._held_owner_messages = {"row:mail": _in_row("Add charts", "cm-mail", ts=_at(2), chat_id=room)}
    assert [row["ref"] for row in ow.work_words(before)[0]] == [
        f"chat {room} / cm-mail", "msg qa-7", "quiz q7 of task asker", "msg direct-1"]
    # An answer recorded before its card rode with it (no ``reply_to``) takes the card of the held twin: the card
    # is the next row, not a row after the rest of the corpus.
    before._held_owner_messages["row:answer"] = answer
    next(row for row in before._owner_directives if row["source"] == "owner_quiz_answer").pop("reply_to")
    assert [row["ref"] for row in ow.work_words(before)[0]] == [
        f"chat {room} / cm-mail", f"chat {room} / cm-ans", "quiz q7 of task asker", "msg direct-1"]
    # A room answer read live (no focus holds it): once, its card beside it under the asking task's name.
    _chat(tmp_path, answer)
    rows = ow.work_words(helper)[0]
    assert _stamps(rows)[-2:] == [("room", f"chat {room} / cm-ans", _at(3), PRESSED.format("1. Publish it")), (
        "room", "quiz q7 of task asker", "", "Publish?\n1. Publish it\n2. Not now\n(host record: my human pressed option 1)")]
    assert rows[-1]["author"] == "Ouroboros, task asker" and rows[-1]["source"] == ow.REPLY_TARGET
    assert [row["ref"] for row in rows].count(f"chat {room} / cm-ans") == 1
    # A root bound to the room after admission keeps its admitted chat (1): the chat row of a message it drains is
    # found in the bound room, so the message is one row under its room and accept time, and its mailbox
    # reference stays an identity of the same row.
    _chat(tmp_path, _in_row("Bind me late", "cm-late", ts=_at(5), chat_id=room))
    write_owner_message(tmp_path, "Bind me late", ROOT, msg_id="m-5", client_message_id="cm-late")
    stale = _ctx(tmp_path, metadata={"origin_message_ref": door, "root_task_id": ROOT}, chat_id=1)
    messages = [{"role": "user", "content": "Fix the quota bar"}]
    _initialize_owner_directives(stale, messages)
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, ROOT, None, set(), owner_ctx=stale)
    assert [(row["ref"], row["ts"]) for row in ow.work_words(stale)[0] if row["text"] == "Bind me late"] == [
        (f"chat {room} / cm-late", _at(5))]
    assert ow._earlier_refs(stale) == {f"chat {room} / cm-late": "msg m-5"}


def test_task_governing_words_reads_both_payload_shapes(tmp_path):
    rows = [{"text": "Words", "source": "initial_user", "carrier": "ctx", "task_id": ROOT, "ts": "", "ref": ""}]
    assert ow.task_governing_words({ow.FIELD: rows}) == (rows, "")
    assert ow.task_governing_words({"metadata": {ow.FIELD: rows}}) == (rows, "")
    assert ow.task_governing_words({"metadata": {ow.ABSENT_FIELD: "task_type=presence"}}) == ([], "task_type=presence")
    assert ow.task_governing_words({"metadata": {}}) == ([], "")


def test_dedup_by_normalized_text_checksum(tmp_path):
    corpus = [{"source": "initial_user", "content": "Do  the\nthing"},
              {"source": "owner_mailbox", "content": "Do the thing "},
              {"source": "owner_mailbox", "content": "Do the other thing"}]
    rows = ow.governing_words_for_schedule(_ctx(tmp_path, directives=corpus))[ow.FIELD]
    assert _texts(rows) == ["Do  the\nthing", "Do the other thing"]


# --- history carriers, in order -----------------------------------------------------------------------------

def _all_carriers(tmp_path):
    origin_ref = build_owner_message_ref(chat_id=1, client_message_id="msg-o", ts=TS, text="origin text")
    task = {"id": ROOT, "origin_message_ref": origin_ref, "origin_message_text": "origin text"}
    _bind(tmp_path, source_text="binding text",
          source_ref=build_owner_message_ref(chat_id=1, client_message_id="msg-b", ts=TS, text="binding text"))
    _chat(tmp_path, _in_row("annotated text", "msg-a"))
    _annotate(tmp_path, "msg-a")
    write_owner_message(tmp_path, "mailbox text", ROOT, msg_id="mb-1", kind=KIND_OWNER_TEXT)
    return task


def test_history_carriers_fall_through_in_order(tmp_path):
    task = _all_carriers(tmp_path)
    rows, absent = ow.task_owner_words(tmp_path, ROOT, task=task)
    assert (_texts(rows), rows[0]["carrier"], absent) == (["origin text"], "origin_message", "")
    rows, _ = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})
    assert (_texts(rows), rows[0]["carrier"]) == (["binding text"], "binding")
    save_bindings(tmp_path, {"bindings": {}})  # the binding gone: no row, the next carrier speaks
    rows, _ = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})
    assert (_texts(rows), rows[0]["carrier"], rows[0]["source"]) == (["annotated text"], "annotation",
                                                                     "promote_chat_to_task")
    (tmp_path / "logs" / "chat_annotations.jsonl").unlink()
    rows, _ = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})
    assert (_texts(rows), rows[0]["carrier"], rows[0]["ref"]) == (["mailbox text"], "mailbox", "msg mb-1")
    for path in (tmp_path / "memory" / "owner_mailbox").iterdir():
        path.unlink()
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT}) == ([], ow.NOT_RECORDED)
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT, "metadata": {"initiator": "consciousness"}}) == (
        [], "initiator=consciousness")


def test_origin_and_binding_refs_resolve_through_the_chain(tmp_path):
    message = "Ref-only origin"
    ref = build_owner_message_ref(chat_id=1, client_message_id="msg-r", ts=TS, text=message)
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT, "origin_message_ref": ref}) == ([], ow.NOT_RECORDED)
    _chat(tmp_path, _in_row(message, "msg-r"))
    rows, _ = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT, "metadata": {"origin_message_ref": ref}})
    assert rows == [{"text": message, "source": "origin_message", "carrier": "origin_message", "task_id": ROOT,
                     "ts": TS, "ref": "chat 1 / msg-r"}]
    _bind(tmp_path, source_ref=ref)
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})[0][0]["carrier"] == "binding"


def test_manual_target_annotation_is_not_a_carrier(tmp_path):
    _chat(tmp_path, _in_row("Which task?", "msg-m"), _in_row("Steer this", "msg-s"))
    _annotate(tmp_path, "msg-m", action="steer_task", status="needs_manual_target")
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT}) == ([], ow.NOT_RECORDED)
    _annotate(tmp_path, "msg-s", action="steer_task", status="delivered", token="t2")
    assert _texts(ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})[0]) == ["Steer this"]


def test_annotation_carrier_places_only_candidate_messages_and_keeps_distinct_acts(tmp_path, monkeypatch):
    from ouroboros import dialogue_store as ds

    _chat(tmp_path, _in_row("Keep these words", "msg-keep"), _in_row("Moved", "msg-moved"),
          _in_row("Foreign", "msg-foreign"))
    _annotate(tmp_path, "msg-keep", action="steer_task", status="delivered", token="keep")
    _annotate(tmp_path, "msg-keep", target="other", token="later")
    _annotate(tmp_path, "msg-moved", token="move")
    _annotate(tmp_path, "msg-moved", target="other", token="move")
    _annotate(tmp_path, "msg-foreign", target="other")
    asked, real = [], ds.annotation_sources

    def resolving(root, ids):
        asked.append(set(ids))
        return real(root, ids)

    monkeypatch.setattr(ds, "annotation_sources", resolving)
    rows, absent = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})
    assert absent == ""
    assert [(row["text"], row["carrier"], row["source"]) for row in rows] == [
        ("Keep these words", "annotation", "steer_task")]
    assert asked == [{"msg-keep", "msg-moved"}]


def test_annotation_counts_only_through_an_inbound_row(tmp_path):
    agent_id = "agent-steer:tok-1"
    _annotate(tmp_path, agent_id, action="steer_task", status="delivered")
    _chat(tmp_path, {**_in_row("Ouroboros relayed this", agent_id), "direction": "out"})
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT}) == ([], ow.NOT_RECORDED)
    _chat(tmp_path, _in_row("The owner's own steer", agent_id))
    rows, _ = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})
    assert (_texts(rows), rows[0]["source"]) == (["The owner's own steer"], "steer_task")


@pytest.mark.parametrize("injection", [{"system_type": "proactive_message"}, {"presence": {"room": "x"}},
                                       {"source": "skill_repair"}])
def test_non_owner_inbound_rows_are_cut(tmp_path, injection):
    _chat(tmp_path, _in_row("Injected", "msg-i", **injection))
    _annotate(tmp_path, "msg-i")
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT}) == ([], ow.NOT_RECORDED)
    _chat(tmp_path, _in_row("Plain owner row", "msg-p"))
    _annotate(tmp_path, "msg-p", token="t2")
    assert _texts(ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})[0]) == ["Plain owner row"]


def test_mailbox_carrier_takes_owner_text_only(tmp_path):
    write_owner_message(tmp_path, "a sibling's message", ROOT, msg_id="tm-1", kind=KIND_TASK_MESSAGE)
    assert ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT}) == ([], ow.NOT_RECORDED)
    write_owner_message(tmp_path, "owner follow-up", ROOT, msg_id="mb-2", kind=KIND_OWNER_TEXT)
    assert _texts(ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})[0]) == ["owner follow-up"]


def test_mail_its_writer_left_without_a_kind_is_stamped_neutrally_and_its_bytes_are_unchanged(tmp_path):
    """An older mailbox row has no writer's kind, so its stamp claims neither my human nor the host; a row whose writer
    typed it as owner text keeps ``owner``. Both stamps read as the same rows (``stamped_refs``), the receipt is named
    only in the stamp, and the row keeps the time as recorded (its identity and its quote's address)."""
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.owner_relay import _member_identity, stamped_refs
    from ouroboros.safety_evidence import UNKINDED_STAMP

    path = _mailbox_path(tmp_path, ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"msg_id": "mb-1", "text": "older follow-up", "ts": "2026-10-04T09:00:00+00:00"}) + "\n",
                    encoding="utf-8")
    write_owner_message(tmp_path, "typed follow-up", ROOT, msg_id="mb-2", kind=KIND_OWNER_TEXT)
    rows, _absent = ow.task_owner_words(tmp_path, ROOT, task={"id": ROOT})
    older, typed = rows
    stamps = [ow.words_stamp(row) for row in rows]
    moved = [(ow.words_stamp({**row, "carrier": carrier}), row is older)  # the same rows after a forward or a Continue
             for row in rows for carrier in ("ctx", "owner_corpus")]

    assert older["ts"] == "2026-10-04T09:00:00+00:00" and older["ref"] == "msg mb-1", "its bytes, as recorded"
    assert stamps[0].startswith(f"[received {older['ts']} · {UNKINDED_STAMP} · ") and " · owner · " not in stamps[0]
    assert " · owner · owner_mailbox of task " in stamps[1] and typed["mail_kind"] == KIND_OWNER_TEXT
    assert all((UNKINDED_STAMP in stamp) is neutral and (" · owner · " in stamp) is not neutral for stamp, neutral in moved), \
        "the old kindless row stays neutral under any carrier; the typed row stays owner"
    assert stamped_refs("\n".join(stamps)) == {"msg mb-1", "msg mb-2"}
    assert _member_identity(older) == _member_identity({**older, "mail_kind": KIND_OWNER_TEXT})


def test_child_resolves_its_root_unless_it_carries_the_field(tmp_path):
    _bind(tmp_path, source_text="root's origin")
    child = {"id": "child01", "root_task_id": ROOT, "delegation_role": "subagent"}
    rows, _ = ow.task_owner_words(tmp_path, "child01", task=child)
    assert (_texts(rows), rows[0]["task_id"]) == (["root's origin"], ROOT)
    carried = [{"text": "carried", "source": "initial_user", "carrier": "ctx", "task_id": ROOT, "ts": "", "ref": ""}]
    assert ow.task_owner_words(tmp_path, "child01", task={**child, "metadata": {ow.FIELD: carried}}) == (carried, "")


# --- rendering ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("audience", ["child", "session", "writer"])
def test_render_is_verbatim_and_whole_for_every_audience(audience):
    long_text = ("Слово владельца. " * 700)[:10_250]
    assert len(long_text) == 10_250
    row = {"text": long_text, "source": "initial_user", "carrier": "ctx", "task_id": "9e0a326d", "ts": TS,
           "ref": "chat 1 / msg-1790746905659-12"}
    text = ow.render_owner_words([row], audience=audience, root_task_id="9e0a326d")
    assert long_text in text and text.endswith(long_text)
    assert f"[{TS} · owner · initial_user of task 9e0a326d · chat 1 / msg-1790746905659-12]\n" in text
    assert text.count(long_text) == 1


def test_render_absence_is_one_line_and_unknown_audience_is_refused():
    line = ow.render_owner_words([], "initiator=consciousness", audience="child")
    assert line == "No words of my human are recorded for this work (host marker: initiator=consciousness)."
    assert "\n" not in line
    assert ow.render_owner_words([], "", audience="session") == ""
    with pytest.raises(ValueError):
        ow.render_owner_words([], "x", audience="everyone")


def test_owner_words_text_renders_the_scheduled_words(tmp_path):
    ctx = _ctx(tmp_path, metadata={"root_task_id": ROOT}, directives=[{"source": "initial_user", "content": "Ask"}])
    text = ow.owner_words_text(ctx)
    assert text.startswith("## My human's words for this work (verbatim, dated, host-attested)\n") and "\nAsk" in text
    assert ow.owner_words_text(_ctx(tmp_path, metadata={"initiator": "consciousness"}, directives=[])) == (
        "No words of my human are recorded for this work (host marker: initiator=consciousness).")


# --- no model ----------------------------------------------------------------------------------------------

def _llm_imports(source: str) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(str(node.module or ""))
    return sorted(name for name in names if name.startswith("ouroboros.llm"))


def test_module_imports_no_model_client():
    source = (REPO / "ouroboros" / "owner_words.py").read_text(encoding="utf-8")
    assert _llm_imports(source) == []
    assert _llm_imports("def f():\n    from ouroboros.llm import LLMClient\nimport ouroboros.llm_openai_compatible\n") == [
        "ouroboros.llm", "ouroboros.llm_openai_compatible"]


def _spoken(root, room, second, text, *, item="i1", version=1, of=None):
    """A call's utterance as ``live_conversation.caption`` stores it: its first recognition, an ordinary inbound row, or
    (``version`` ``of`` it) a later one, the host's row beside it. Returns the stored row."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import format_address, row_address

    row = {"chat_id": room, "direction": "in", "ts": _at(second), "text": text, "source": "live_call", "sender_label": "voice",
           "client_message_id": f"call:c1:{item}" + (f":v{version}" if of else ""),
           **({"version_of": {"address": format_address(row_address(of)), "version": version},
               "host_fact": {"kind": "call_transcript_revision"}} if of else {})}
    return ds.append(root, "chat", row).row


@pytest.mark.parametrize("route", ["room", "mark"])
def test_speech_in_a_call_is_named_as_recognized_speech_beside_its_later_recognitions(tmp_path, route):
    """My human's speech in a call reaches a helper, a session and a reviewer in its place among their words, never as a
    verbatim message of theirs (their decision of 7 November 2026) and never without the recognitions that corrected it,
    each naming its utterance: another one can stand between them. A typed message keeps its own stamp. Every reader of a
    stamp finds these rows like any other: a review that carried them is not told that it did not see them, and a
    session's record gives them back whole."""
    from ouroboros import dialogue_store as ds
    from ouroboros.owner_relay import stamped_refs

    room = _project(tmp_path) if route == "room" else 1
    heard = _spoken(tmp_path, room, 10, "Send the report to Maria on Friday.")
    _spoken(tmp_path, room, 11, "And thank her.", item="i2")
    _spoken(tmp_path, room, 12, "Send no report.", version=2, of=heard)
    _spoken(tmp_path, room, 13, "Do not send the report to Maria before Friday.", version=3, of=heard)
    ds.append(tmp_path, "chat", {"chat_id": room, "direction": "in", "ts": _at(30), "text": "Typed: attach the table.",
                                 "source": "web", "client_message_id": "typed"})
    if route == "mark":
        from ouroboros.chat_chain import row_address

        marks = [{"id": f"m{n}", "room_id": "1", "target_ref": {**row_address(row), "kind": "chat_row"}} for n, row in enumerate(
            entry.row for entry in ds.iter_rows(tmp_path, "chat") if not entry.row.get("version_of"))]
        rows, gaps = ow._live_words(tmp_path, 0, None, marks)
    else:
        rows, gaps = ow._live_words(tmp_path, room, None, [])
    label = {"room": "room_message", "mark": "marked_message"}[route]
    first = f"owner's speech in a live call as a program recognized it, not verbatim · {label}"
    later = "a program's later recognition of the owner's speech, not a new message · call_transcript_revision of call:c1:i1"
    said = [(10, first, "call:c1:i1", "Send the report to Maria on Friday."), (11, first, "call:c1:i2", "And thank her."),
            (12, later, "call:c1:i1:v2", "Send no report."),
            (13, later, "call:c1:i1:v3", "Do not send the report to Maria before Friday."),
            (30, f"owner · {label}", "typed", "Typed: attach the table.")]
    if route == "mark":  # a marked utterance brings its own corrections with it, a marked correction the later ones
        corrected = [entry.row for entry in ds.iter_rows(tmp_path, "chat") if entry.row.get("version_of")][0]
        mark = {"id": "m9", "room_id": "1", "target_ref": {**row_address(corrected), "kind": "chat_row"}}
        assert [row["text"] for row in ow._live_words(tmp_path, 0, None, [mark])[0]] == [said[2][3], said[3][3]]
        said = [said[0], *said[2:4], said[1], said[4]]
    expected = [f"[{_at(second)} · {source} · chat {room} / {ref}]\n{text}" for second, source, ref, text in said]
    recorded, _marker = ow.task_governing_words({ow.FIELD: json.loads(json.dumps(rows))})
    for given in (rows, recorded):  # as read now, and as a session's record keeps them by value
        for audience in ("child", "session", "reviewer", "plan"):
            text = ow.render_owner_words(given, audience=audience, gaps=gaps)
            assert text.split("\n", 2)[2].split("\n\n") == expected, text
            assert stamped_refs(text) == {f"chat {room} / {ref}" for _second, _source, ref, _text in said}
    if route == "room":
        assert [line["line"] for line in ow.project_words(tmp_path, room)] == expected


def test_a_correction_that_cannot_be_read_costs_none_of_the_words_already_read(tmp_path, monkeypatch):
    """A marked utterance was corrected twice and the second correction cannot be read now: its first two readings
    stand, and the gap names what is missing."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import row_address

    heard = _spoken(tmp_path, 1, 10, "Send the report.")
    _spoken(tmp_path, 1, 12, "Send no report.", version=2, of=heard)
    _spoken(tmp_path, 1, 13, "Send no report before Friday.", version=3, of=heard)
    read = ds.rows_by_client_id

    def broken(root, client_id, **options):
        if client_id.endswith(":v3"):
            raise OSError("fixture: unreadable")
        return read(root, client_id, **options)

    monkeypatch.setattr(ds, "rows_by_client_id", broken)
    mark = {"id": "m1", "room_id": "1", "target_ref": {**row_address(heard), "kind": "chat_row"}}
    rows, gaps = ow._live_words(tmp_path, 0, None, [mark])
    assert [row["text"] for row in rows] == ["Send the report.", "Send no report."]
    assert len(gaps) == 1 and "a later recognition of the row that mark m1 targets could not be read here (OSError)" in gaps[0]


def test_a_session_scheduled_before_keeps_its_recorded_speech_bytes(tmp_path):
    """A record an older version wrote froze the speech under the room's label; its work order is a function of that
    record and its fingerprint binds the recovery, so those bytes stay as they were launched."""
    recorded = {"text": "Send the report to Maria on Friday.", "source": "room_message", "carrier": "room", "task_id": "",
                "ts": _at(10), "ref": "chat 5 / call:c1:i1", "row_sha256": "a" * 64}
    assert ow.words_block(recorded) == (f"[{_at(10)} · owner · room_message · chat 5 / call:c1:i1]\n"
                                        "Send the report to Maria on Friday.")


def test_live_speech_is_citable_but_not_an_owner_source(tmp_path):
    from ouroboros.owner_continue import CORPUS_INITIAL_SOURCES, CORPUS_OWNER_SOURCES
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.safety import _owner_yes

    ctx = _ctx(tmp_path, directives=[{"source": "live_call", "content": "Keep all these words. Choose the other model.", "msg_id": "spoken"}])
    before = [dict(row) for row in ctx._owner_directives]
    assert ow.cited_owner_basis(ctx, "Choose the other model.")[0] is None
    basis, error = ow.cited_owner_basis(ctx, "Choose the other model.", call_speech=True)
    assert not error and basis == {"source": "live_call", "cited": "Choose the other model.", "msg_id": "spoken"}
    assert ctx._owner_directives == before
    assert "live_call" not in ow.OWNER_SOURCES | CORPUS_INITIAL_SOURCES | CORPUS_OWNER_SOURCES
    assert ow.carried_owner_corpus(ctx) == [] and ow.directive_owner_rows(ctx) == []
    assert not owner_reply_owed(ctx)
    assert _owner_yes(ctx, lambda: pytest.fail("a caption never supplies an answered approval card")) == ""
    assert ow.cited_owner_basis(ctx, "invented", call_speech=True)[0] is None
    # Even a caption alongside a card is not the answered-card approval channel.
    ctx._owner_directives[0]["reply_to"] = {"address": "quiz q1", "text": "Publish these words.\nroom-a"}
    subject = lambda: ("Publish these words.", ["room-a"], False, [])
    assert _owner_yes(ctx, subject) == ""
    ctx._owner_directives[0]["source"] = "owner_mailbox"
    assert _owner_yes(ctx, subject) == "spoken"
    assert owner_reply_owed(ctx)


def test_a_helper_birth_copies_its_base_rows_and_names_only_a_corpus_only_displaced_row(tmp_path):
    """A Project helper still receives the files of the Project's origin row, a room row and a marked row, as
    before. A message its root's start displaced that is also a row of the helper's room is copied as that room row;
    one that reaches the helper only as its root's carried context stays named with the host's mark, uncopied."""
    from ouroboros import dialogue_store as ds
    from ouroboros import memory_view as mv
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.chat_chain import row_address
    from ouroboros.chat_uploads import store_upload
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.owner_relay import NOT_GIVEN, mark_context_files, task_words_text

    def upload(name, data):
        return store_upload(data, name, data_dir=tmp_path)[1]

    origin = build_owner_message_ref(chat_id=1, client_message_id="msg-o", ts=_at(0), text="Start the Quotas project")
    room = _project(tmp_path, origin={"ref": origin, "text": "Start the Quotas project", "snapshot": {
        "projectable": True, "attachments": [upload("origin.csv", b"origin")]}})
    overlap = upload("overlap.csv", b"overlap")
    _chat(tmp_path, _in_row("See the room file", "cm-room", ts=_at(1), chat_id=room, attachments=[upload("room.csv", b"room")]),
          _in_row("An earlier request", "cm-a", ts=_at(2), chat_id=room, attachments=[overlap]),
          _in_row("Main room words", "cm-main", ts=_at(3), attachments=[upload("marked.csv", b"marked")]))
    marked = dict(ds.accepted_row(tmp_path, 1, "cm-main").row)
    assert ChronicleStore(tmp_path).mark(row_address(marked), "keep this in view", MIND, room_id=str(room)).ok
    carried = [ow._row("An earlier request", source="origin_message", carrier="ctx", task_id=ROOT, ts=_at(2),
                       ref=f"chat {room} / cm-a", attachments=[overlap]),
               ow._row("Another earlier request", source="origin_message", carrier="ctx", task_id=ROOT, ts=_at(4),
                       ref="chat 1 / cm-x", attachments=[upload("only-carried.csv", b"only carried")])]
    mark_context_files([({"client_message_id": "cm-a", "chat_id": str(room)}, carried[0]),
                        ({"client_message_id": "cm-x", "chat_id": "1"}, carried[1])],
                       {"client_message_id": "cm-door", "chat_id": str(room)})
    assert all(row["attachments"][0]["staged"].startswith(NOT_GIVEN) for row in carried)
    child = {"id": "birth-child", "parent_task_id": ROOT, "root_task_id": ROOT, "drive_root": str(tmp_path),
             "metadata": {"delegation_role": "subagent", ow.FIELD: carried}}
    text = task_words_text(tmp_path, child, indent=mv.INDENT, stage=True)
    store = task_artifact_dir_path(tmp_path, "birth-child") / "attachments"
    assert sorted(path.read_bytes() for path in store.iterdir()) == [b"marked", b"origin", b"overlap", b"room"]
    assert text.count("An earlier request") == 1 and text.count("read_file(root='artifact_store', path='attachments/") == 4
    assert text.count(NOT_GIVEN) == 1 and "only-carried.csv (" in text.split("Another earlier request")[1]


@pytest.mark.parametrize("exact_carrier_held", [True, False])
def test_a_displaced_row_with_a_full_identity_never_takes_another_rows_files_by_reference(tmp_path, exact_carrier_held):
    """A displaced source row that names its physical row keeps its own file line when the helper holds that very row
    without files, or does not hold it: a second message under the same room and client id never lends it a file. The
    other direction: a displaced row whose own physical row is held with its file is copied as that held row."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.chat_uploads import store_upload
    from ouroboros.owner_relay import NOT_GIVEN, mark_context_files, owner_row_address, owner_row_identity, task_words_text

    def upload(name, data):
        return store_upload(data, name, data_dir=tmp_path)[1]

    def displaced(row, files):
        digest = owner_row_identity(row)["row_sha256"]
        found = ow._row(row["text"], source="origin_message", carrier="ctx", task_id=ROOT, ts=row["ts"],
                        ref=f"chat 1 / {row['client_message_id']}", attachments=files, row_sha256=digest)
        mark_context_files([({"client_message_id": row["client_message_id"], "chat_id": "1", "ts": row["ts"],
                              "row_sha256": digest}, found)], {"client_message_id": "cm-door", "chat_id": "1"})
        assert found["attachments"][0]["staged"].startswith(NOT_GIVEN)
        return found

    first = _in_row("Use the first table", "cm-a", ts=_at(1))
    second = _in_row("Use the second table", "cm-a", ts=_at(2), attachments=[upload("other.csv", b"other")])
    third = _in_row("Use the third table", "cm-c", ts=_at(3), attachments=[upload("third.csv", b"third")])
    held = {owner_row_address(row): row for row in ([first] * exact_carrier_held + [second, third])}
    carried = [displaced(first, [upload("independent.csv", b"independent")]),
               displaced(third, [dict(third["attachments"][0])])]
    child = {"id": "birth-exact", "parent_task_id": ROOT, "root_task_id": ROOT, "drive_root": str(tmp_path),
             "held_owner_messages": held, "metadata": {"delegation_role": "subagent", ow.FIELD: carried}}
    text = task_words_text(tmp_path, child, stage=True)
    own, other = text.split("Use the second table")
    assert text.count("Use the first table") == 1 and "independent.csv (" in own.split("Use the first table")[1]
    assert NOT_GIVEN in own and "other.csv" not in own and text.count(NOT_GIVEN) == 1
    assert "other.csv (" in other and text.count("Use the third table") == 1
    assert text.count("read_file(root='artifact_store', path='attachments/") == 2
    store = task_artifact_dir_path(tmp_path, "birth-exact") / "attachments"
    assert sorted(path.read_bytes() for path in store.iterdir()) == [b"other", b"third"]


def test_an_absence_is_never_claimed_beside_a_coverage_gap():
    """A gap says the coverage is unknown: no "No words ... recorded" beside it; without one the marker stands."""
    assert "No words of my human are recorded" in ow.render_owner_words([], ow.NOT_RECORDED, audience="reviewer")
    text = ow.render_owner_words([], ow.NOT_RECORDED, audience="reviewer", gaps=["[Host fact: a room could not be read]"])
    assert "No words of my human" not in text and "could not be read" in text


def test_a_damaged_binding_copy_makes_the_words_unknown_never_absent(tmp_path):
    from ouroboros import store
    from ouroboros.store import StoreError

    text = "Build the fictional kiln log"
    ref = build_owner_message_ref(chat_id=1, client_message_id="o-kiln", ts="2026-12-01T00:00:00+00:00", text=text)
    save_bindings(tmp_path, {"bindings": {"kiln": {"task_id": "kiln", "project_id": "alpha", "project_chat_id": 7,
                                                   "bound_at": "2026-12-01T00:00:01Z", "source_ref": ref, "source_text": text}}})
    record = {"id": "kiln", "root_task_id": "kiln"}
    ow.task_owner_words(tmp_path, "kiln", task=record)  # readable: no raise
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE binding_texts SET text=x'ff'")
    with pytest.raises(StoreError, match="missing or damaged"):
        ow.task_owner_words(tmp_path, "kiln", task=record)


def test_one_unreadable_mark_costs_only_itself_and_an_unreadable_mark_store_one_line(tmp_path, monkeypatch):
    """Marks in force [good, raising, good, answered by no row]: the rows both good marks target are in the words, and
    one gap line each names the two others by the mark's id, its target's address and what the read said. A resolver
    that returns no row is as much a gap as one that raises. The lines offer no reader: a reviewer and an external
    session have none for a mark. The other side: the mark store itself unreadable is one gap line, and the rows of
    the tree and the room stay."""
    from ouroboros import chronicle_store, dialogue_store as ds
    from ouroboros.chat_chain import format_address, resolve_row, row_address
    from ouroboros.chronicle_store import ChronicleStore

    room = _project(tmp_path)
    _chat(tmp_path, _in_row("Room words", "cm-room", ts=_at(1), chat_id=room),
          *(_in_row(f"Marked {n}", f"cm-{n}", ts=_at(n + 1)) for n in (1, 2, 3, 4)))
    targets = {n: row_address(dict(ds.accepted_row(tmp_path, 1, f"cm-{n}").row)) for n in (1, 2, 3, 4)}
    for n, target in targets.items():
        assert ChronicleStore(tmp_path).mark(target, f"keep {n}", MIND, room_id=str(room), record_id=f"mark-{n}").ok
    ctx = _ctx(tmp_path, metadata={"root_task_id": ROOT}, directives=[{"source": "initial_user", "content": "Fix it"}])

    def resolve(root, target, *args, **kwargs):  # the second mark's target cannot be read, the fourth's has no row
        if target.get("row_sha256") == targets[2]["row_sha256"]:
            raise ValueError("torn target")
        if target.get("row_sha256") == targets[4]["row_sha256"]:
            return None, {"status": "row_missing"}
        return resolve_row(root, target, *args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr("ouroboros.chat_chain.resolve_row", resolve)
        rows, _absent, gaps = ow.work_words(ctx)
    assert [(row["carrier"], row["text"]) for row in rows] == [
        ("ctx", "Fix it"), ("room", "Room words"), ("marked", "Marked 1"), ("marked", "Marked 3")]
    assert gaps == [f"[Host fact: the row that mark mark-{n} targets ({format_address(targets[n])}) could not be read "
                    f"here ({why}).]" for n, why in ((2, "ValueError"), (4, "row_missing"))]
    with monkeypatch.context() as broken:
        broken.setattr(chronicle_store.ChronicleStore, "active_marks", _raising(OSError("locked")))
        rows, _absent, gaps = ow.work_words(ctx)
    assert [(row["carrier"], row["text"]) for row in rows] == [("ctx", "Fix it"), ("room", "Room words")]
    assert gaps == ["[Host fact: the rows that marks in force target could not be read here (OSError).]"]
