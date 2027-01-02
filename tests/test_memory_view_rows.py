"""A chat row's short id, ``r<seq>#<4 hex>``: how my memory view names a row by it, and every tool that takes it back.

The view prints a stored row's time once and its short id; each tool argument that names a row turns the id into the
full address before anything is compared or stored, so records, quotes, marks and receipts hold what they always held.
The ids here are built from the stored address, never by the code under test, and the rows are written by the store's
own writer: a row imported from the old files has no number of its own and keeps its full address.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from types import SimpleNamespace

import pytest

from ouroboros import chat_chain, dialogue_store as ds, memory_view as mv, memory_view_conversation_forms as forms
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_view_rows import rows_legend, rows_upto
from ouroboros.memory_view_work import gist_address
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests import _memory_inventory_shared as shared, _memory_view_synthetic as syn
from tests._chronicle_pages import read_everything
from tests._delivery_candidate_shared import _run_loop
from tests._owner_relay_shared import context
from tests.test_delivery_forced_finalization import _forced_test_context

LEGEND = ("Row times are UTC; one without a year is the latest such date up to 2026-10-27. r<number>#<hex> is a row's short "
          "address: every built-in tool takes it, and the host writes the full one in its place in what I write. "
          "get_task_result(task_id=<task>) reads a task's result.")
MAIN_TASK = {"id": "turn0001", "type": "task", "chat_id": 1, "_is_direct_chat": True}


def _ts(minute):
    return f"2026-10-27T12:{minute:02d}:07.123456+00:00"


def _stored(root, row):
    return chat_chain.resolve_row(root, chat_chain.row_address(row))[1]["address"]


def _full(row):
    return chat_chain.format_address(chat_chain.row_address(row))


class World:
    """One installation: a row of the year before, then Main's talk, a finished and a running work, a work bound to
    Alpha whose reply was written in Main, and a talk in Alpha."""

    def __init__(self, root):
        self.root, self.rooms, self.rows = root, shared.projects(root), {}
        self.say("last year", "2025-12-31T23:50:00+00:00", "Before my memory began.", client_message_id="m0")
        assert ChronicleStore(root).ensure_activated()["kind"] == "activation"
        self.say("question", _ts(12), "Could you check the release notes?", client_message_id="m1")
        self.say("answer", _ts(14), "Checked: they name the fix.\nNothing is left.", direction="out", task_id="work0001")
        self.say("moved", _ts(15), "I began the inventory.", direction="out", task_id="bound")
        self.say("start", _ts(16), "Task started", direction="system", type="task_started", task_id="work0001")
        self.say("end", _ts(18), "Done · no message", direction="system", type="task_summary", task_id="work0001",
                 summary_kind="terminal_root_projection", status="completed", wake_summary="The notes name the fix.")
        self.say("running", _ts(19), "Task started", direction="system", type="task_started", task_id="work0002")
        self.say("project", _ts(20), "In the project room now.", chat_id=self.rooms["alpha"], client_message_id="a1")
        repo = root / "repo"
        repo.mkdir()
        self.registry = ToolRegistry(repo_dir=repo, drive_root=root)
        self.ctx = read_everything(ToolContext(repo_dir=repo, drive_root=root, task_id="reader01", current_chat_id=1))
        self.registry.set_context(self.ctx)

    def say(self, name, ts, text, **extra):
        self.rows[name] = shared.msg(ts, text, **extra)
        ds.append(self.root, "chat", self.rows[name])

    def id(self, name):
        address = _stored(self.root, self.rows[name])
        return f"r{address['hint']['seq']}#{address['row_sha256'][:4]}"

    def full(self, name):
        return _full(self.rows[name])

    def view(self, task=MAIN_TASK):
        return mv.capture_memory_view(self.root, task, mv.view_spec_for_task(task, self.root))

    def call(self, name, **arguments):
        return self.registry.execute_result(name, arguments)

    def record(self, result):
        return ChronicleStore(self.root).get(json.loads(result.text)["node_id"])


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


# --- what the view prints ------------------------------------------------------------------------------------------

def test_this_room_prints_each_rows_time_once_and_its_short_id(world):
    """How a time without a year reads stands once in the block's opening; a finished work's line has one time and its first
    and last row; the words beside them are exactly the stored ones."""
    snapshot = world.view()
    text = mv.render_room(snapshot)
    block = text[:text.index("\n### This room now")]
    head = ChronicleStore(world.root).room_head("1")
    assert block == "\n".join([
        f"## This room (Main [chat_id=1]) — head {head}", LEGEND, "",
        "### Open conversation since 2025-12-31 23:50Z (verbatim: people and my replies)",
        f"[12-31 23:50; User; {world.id('last year')}] Before my memory began.",
        f"[10-27 12:12; User; {world.id('question')}] Could you check the release notes?",
        f"[10-27 12:14; Ouroboros (task work0001); {world.id('answer')}] Checked: they name the fix.\n  Nothing is left.",
        "",
        "### Task facts of this conversation (host; one line per task; a row reads with "
        "memory_read(room_id='1', rows=true, from=<address>, to=<address>))",
        "[10-27 12:16; host; task work0001] Done · no message — summary: «The notes name the fix.»; "
        f"rows 2: {world.id('start')} → {world.id('end')}",
        "[10-27 12:19; host; task work0002] running or unreported; last row task_started by host, 12 chars; "
        f"rows 1: {world.id('running')}", ""])
    assert mv.room_chars(snapshot) == mv.json_chars(text)
    # The captured item keeps the full address, which forms, receipts and the proof of what was shown compare.
    assert [item["address"] for item in snapshot.room["lane1"]] == [world.full(n) for n in ("last year", "question", "answer")]
    assert (snapshot.room["lane2"][0]["first"], snapshot.room["lane2"][0]["last"]) == (world.full("start"), world.full("end"))


def test_other_conversations_print_the_same_form_and_say_its_legend_once(world):
    text = mv.render_room(world.view())
    block = text[text.index("## Other conversations"):]
    assert block.count(LEGEND) == 1 and "row:" not in block and "get_task_result(task_id='" not in block
    assert f"\n[10-27 12:20; User; {world.id('project')}] In the project room now." in block
    alpha = mv.render_room(world.view({"id": "bound", "type": "task", "chat_id": 1}))
    main = alpha[alpha.index("## Other conversations"):]
    assert "\n[10-27 12:16; host; task work0001] completed; «The notes name the fix.»; rows 2" in main


def test_a_row_written_in_another_chat_than_the_room_that_shows_it_names_that_chat(world):
    """A work bound to Alpha shows there what it wrote in Main: its reply's head, its task line and the line its
    replies fold into say so, each end of a run written in two chats its own. The full address said it; the room's line
    above names another chat. A row at home does not repeat its chat."""
    world.say("bound end", _ts(22), "Done · no message", direction="system", type="task_summary", task_id="bound",
              summary_kind="terminal_root_projection", status="completed", wake_summary="The inventory began.")
    world.say("moved too", _ts(23), "And I went on in the project. " * 20, chat_id=world.rooms["alpha"], direction="out", task_id="bound")
    moved = f"[10-27 12:15; Ouroboros (task bound); {world.id('moved')} in chat 1] I began the inventory."
    block = mv.render_room(world.view())
    assert f"\n{moved}" in block[block.index("## Other conversations"):]
    snapshot = world.view({"id": "bound", "type": "task", "chat_id": 1})
    own = mv.render_room(snapshot)
    assert f"\n{moved}" in own and f"rows 1: {world.id('bound end')} in chat 1\n" in own
    assert f"[10-27 12:20; User; {world.id('project')}] In the project room now." in own
    folded = mv.render_room(snapshot, mv.FloorLevel((("F2", ("work:bound:final",)),)))
    assert (f"\n[2026-10-27 12:15Z → 2026-10-27 12:23Z; {world.id('moved')} in chat 1 → {world.id('moved too')} in chat "
            f"{world.rooms['alpha']}; work bound] «The inventory began.»") in folded
    # Its telling, held in Alpha and written in Main: named with its chat there, by Alpha's reader anywhere else.
    [gist] = [task["gist"] for task in snapshot.room["lane2"] if task["task"] == "bound"]
    alpha, end = str(world.rooms["alpha"]), world.id("bound end")
    assert gist_address(gist, {alpha}) == f"2026-10-27 12:22Z; {end} in chat 1"
    assert gist_address(gist, {"777"}) == (
        f"2026-10-27 12:22Z; memory_read(room_id='{alpha}', rows=true, from='{end}', to='{end}')")


def test_a_block_of_undated_rows_still_says_what_a_short_id_is():
    undated = LEGEND.replace("; one without a year is the latest such date up to 2026-10-27", "")
    assert rows_legend({"rows_upto": ""}) == [undated] and rows_legend({}) == []  # a view saved before has nothing to explain


def test_a_block_of_imported_rows_alone_explains_no_short_id():
    """They keep their full addresses and whole times: such a block says only what reads a task's result."""
    imported, numbered = ({"kind": "chat_row", "chat_id": 1, "ts": _ts(1), "row_sha256": "0a" * 32, "hint": hint}
                          for hint in ({"gen": "ab" * 32, "line": 3}, {"seq": 12}))
    meta = {"ts": _ts(1)}
    assert rows_upto([(imported, meta, 0)]) is None
    assert rows_legend({"rows_upto": None}) == [LEGEND.rpartition("in what I write. ")[2]]
    assert rows_upto([(imported, meta, 0), (numbered, meta, 1)]) == "2026-10-27"


def test_the_turn_of_a_year_changes_no_line_and_a_row_a_year_old_names_its_year(world):
    """New Year must not rewrite the memory of the year before: a time stands without its year while it is the latest such
    date up to the block's newest row, so each line changes once, when its row turns a year old."""
    def heads():
        return {item["address"]: item["head"].split(";")[0] for item in world.view().room["lane1"]}

    world.say("midyear", "2026-12-31T23:55:00+00:00", "Almost midnight.")
    before = heads()
    world.say("new year", "2027-01-01T00:05:00+00:00", "Happy New Year.")
    after = heads()
    old = world.full("last year")
    assert (before.pop(old), after.pop(old)) == ("[2025-12-31 23:50Z", "[2025-12-31 23:50Z")  # a year old already
    assert after.pop(world.full("new year")) == "[01-01 00:05" and after == before
    assert before[world.full("midyear")] == "[12-31 23:55" and before[world.full("question")] == "[10-27 12:12"
    world.say("a year on", "2027-10-27T09:00:00+00:00", "Another autumn.")
    later = heads()
    assert later[world.full("question")] == "[2026-10-27 12:12Z" and later[world.full("midyear")] == "[12-31 23:55"
    assert "up to 2027-10-27" in mv.render_room(world.view())


def test_every_row_a_view_names_opens_by_the_id_it_prints(world):
    """In this room and in my other conversations, a row moved between rooms included: the room that shows a row returns
    exactly it for its printed id, as it does for its full address; the chat it was written in does not have it."""
    snapshot, text = world.view(), mv.render_room(world.view())
    shown = [(snapshot.room["room_id"], item) for item in snapshot.room["lane1"]] + [
        (room["room_id"], word) for group in snapshot.conversations for room in group["rooms"] for word in room["words"]]
    assert len(shown) == 5
    for room, item in shown:
        ident = re.fullmatch(r"\[.+; (r\d+#[0-9a-f]{4})(?: in chat 1)?\]", item["head"])[1]
        assert item["line"] in text and item["line"].startswith(item["head"] + " ")
        read = world.call("memory_read", room_id=room, rows=True, **{"from": ident, "to": ident})
        assert read == world.call("memory_read", room_id=room, rows=True, **{"from": item["address"], "to": item["address"]})
        assert read.text.count(item["address"] + "] ") == 1 and item["text"] in read.text
    moved = world.call("memory_read", room_id="1", rows=True, **{"from": world.id("moved"), "to": world.id("moved")})
    assert "this reading of room 1 did not return that row" in moved.text


def test_every_shorter_form_puts_a_rooms_messages_under_one_line_that_names_it():
    """The full address said which chat a row was written in; now one line above a room's messages does, once for them all.
    The rooms stand by their newest message, the freshest last, however their messages came between each other. A message
    that is one of a count stands under no line, and a room with no other has none."""
    group = syn.conversation(1, words=2, word_chars=900, owner=True)
    [room] = group["rooms"]
    other = json.loads(json.dumps(syn.conversation(2, words=1, word_chars=900, owner=True)["rooms"][0]))
    group["rooms"].append(other)
    [first, last], [between] = room["words"], other["words"]
    for number, word in enumerate((first, between, last)):  # room, the other, room again
        mark = f"10-27 12:0{number}; r{number}#{word['address'].rpartition('#')[2][:4]}"
        head = f"[{mark.replace('; ', '; Owner; ')}]"
        word.update(seq=number, pos=number, line=word["line"].replace(word["head"], head), head=head)
    assert " in chat " not in forms.render_group(group, set(), set(), 0)
    named = [word["id"] for word in (first, between, last)]
    for gone, drawn, counted in ((set(), lambda word: word["line"], ()), (set(named), forms.owner_opening, ()),
                                 ({named[2], *("count:" + ident for ident in named[:2])}, forms.owner_opening, (first, between)),
                                 ({"count:" + ident for ident in named}, None, (first, between, last))):
        want = "\n".join(line for place, words in ((other, (between,)), (room, (first, last)))
                         if (left := [word for word in words if word not in counted])
                         for line in (f"#### {place['label']}", *map(drawn, left)))
        for text in (*(forms.render_group(group, set(), gone, form) for form in (1, 2, 3)), forms._counted_text([group], gone, True)):
            assert text.endswith("\n" + want if want else ")") and text.count("#### ") == want.count("#### ")
            assert not any(word["head"] in text for word in counted)
    assert forms.owner_pointer(last) == f"{last['head']} ({last['chars']} chars)" and "; Owner; " in last["head"]  # whose they are
    assert forms.owner_opening(last) == f"{forms.owner_pointer(last)} {last['line'].removeprefix(last['head']).strip()[:160]}…"


def test_a_message_has_first_words_only_where_they_leave_out_half_of_it_and_any_is_one_of_a_count():
    """A short answer stands whole or in the count, with nothing between: half of it its first words would already say. What the
    host says beside it, here the long message it answers, is no reason to cut it. A form that adds nothing is never offered."""
    group = syn.conversation(1, words=2, owner=True)
    short, long = group["rooms"][0]["words"]
    for size, opens in ((11, []), (2 * forms.OPENING, []), (2 * forms.OPENING + 1, [short["id"]])):
        for word, said in ((short, "y" * size), (long, "Please keep every one of my requirements whole.")):
            word.update(head="[10-27 12:01; Owner; r12#0a0a]", chars=len(said), text=said)
            word["line"] = f"{word['head']} [Reply to a long message of mine: «{'m' * 900}»] {said}"
        offered = forms.floor_steps([group])["F7"]
        assert [ident for ident, _whole, _short in offered] == [*opens, "count:" + short["id"], "count:" + long["id"]]
        assert all(whole == (forms.owner_opening(word) or word["line"]) and shorter == "" for (_ident, whole, shorter), word in zip(
            offered[len(opens):], (short, long)))
    assert forms.owner_pointer(short) == "[10-27 12:01; Owner; r12#0a0a] (321 chars)"
    # The first words are those of the whole line, so what the host says of an answer on a card stays with them.
    long.update(line=f"{long['head']} [answer to my question «Which way?»] own answer: \"{'the long one, ' * 60}\"", chars=840, act=True)
    assert forms.owner_opening(long).startswith(forms.owner_pointer(long) + " [answer to my question «Which way?»] own answer: \"the long one, ")


@pytest.mark.parametrize("origin, lead", [
    ({"forward_origin": {"type": "hidden_user", "sender_user_name": "Vera"}}, '"Vera", forwarded by '),
    ({"forward_origin": {"type": "hidden_user"}}, "an unnamed author, forwarded by "), ({}, "")], ids=["forward", "unnamed", "typed"])
def test_the_first_words_of_a_message_begin_with_whose_they_are(origin, lead):
    """(#6637) They stood without the message's own head, so a forward read as my human's words and a typed message, in a block
    that is mostly other people's talk, named nobody. They begin with that head, as the whole message does."""
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.dialogue_provenance import row_author
    from ouroboros.memory_inventory import row_meta

    row = {"chat_id": 1, "direction": "in", "ts": "2026-10-27T12:01:00+00:00", "text": "Yes, publish it. " * 30, "user_id": 42,
           "source": "skill:telegram", "sender_label": "Telegram (owner)", "client_message_id": "tg:9:42:1",
           "transport": {"kind": "telegram", "conversation_id": "42", **({"message": origin} if origin else {})}}
    address = row_address(row)
    word = mv._spoken((address, row_meta(row), 1), row_author(row), {address["row_sha256"]: row})
    head = f"[{lead}Telegram (owner) [conversation=42]; {format_address(address)}]"
    pointer = f"{head} ({word['chars']} chars)"
    assert forms.owner_pointer(word) == pointer and forms.owner_opening(word).startswith(f"{pointer} Yes, publish it.")
    assert word["head"] == head and word["line"].startswith(f"{head} Yes, publish it.")


def test_a_shorter_form_says_the_route_a_rooms_messages_came_by():
    """Every message named its own route; now the room's line says it once, for the only room of a conversation too."""
    group = syn.conversation(1, words=1, owner=True)
    [room] = group["rooms"]
    room.update(label="Team notes · DM · thread t1 [chat_id=-77]", room_id="-77",
                via="provider=telegram; account=1; conversation=-7; thread=t1")
    line = "#### Team notes · DM · thread t1 [chat_id=-77] via [provider=telegram; account=1; conversation=-7; thread=t1]"
    for drawn in (*(forms.render_group(group, set(), set(), form) for form in (1, 2, 3)), forms._counted_text([group], set(), True)):
        assert drawn.endswith(f"\n{line}\n{room['words'][0]['line']}") and drawn.count("account=1;") == 1
    assert forms.render_group(group, set(), set(), 0).count("rows via [provider=telegram; account=1;") == 1


def test_a_view_saved_before_short_ids_renders_and_prices_as_it_did():
    """Such a view holds no numbers and no year. Its rows, ranges and tasks print the full addresses they were captured
    with, no legend appears, and every level's price is still the size of its text."""
    from ouroboros import memory_floor as mf

    lines = [syn.said(n, kind, f"Saved words {n}.") for n, kind in enumerate(("human", "ouroboros", "human"))]
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=lines, lane2=3),
                            conversations=[syn.conversation(1, words=2, owner=True), syn.conversation(2, words=2)])
    snapshot = mv.snapshot_from_json(mv.snapshot_json(snapshot))
    text = mv.render_room(snapshot)
    assert "r<number>#" not in text and not re.search(r"\br\d+#", text)
    assert all(item["line"] in text for item in [*snapshot.room["lane1"], *snapshot.room["lane2"]])
    order = [f"{step}:{ident}" for step, ident, *_ in mf.floor_elements(snapshot) if step != "F7"]
    for taken in range(len(order) + 1):
        level = mf.level_with(snapshot, mv.FULL_VIEW, order[:taken])
        shown = mv.render_room(snapshot, level)
        assert mv.room_chars(snapshot, level) == mv.json_chars(shown) and not re.search(r"\br\d+#", shown)
    first, last = lines[0]["address"], lines[-1]["address"]
    assert f"from='{first}', to='{last}'" in mv._rows_line(snapshot.room, lines)


# --- what a tool takes ---------------------------------------------------------------------------------------------

def test_a_short_id_names_one_row_and_never_another(world):
    """Its number finds the row and its digest proves it: another row's number, no row's number, revised words and the
    progress stream's own numbering are refused, and what is no short id is left as it came."""
    root, full = world.root, chat_chain.full_address
    for name in world.rows:
        stored = _stored(root, world.rows[name])
        assert chat_chain.short_address(stored) == chat_chain.short_address(world.full(name), stored["hint"]["seq"]) == world.id(name)
        assert full(root, world.id(name)) == full(root, f"r{stored['hint']['seq']}#{stored['row_sha256']}") == world.full(name)
    for text in ("", "r12", "r12#ab", "r12#ABCD", "r" + "9" * 19 + "#abcd", world.full("answer"), "page-001"):
        assert full(root, text) == text
    number, digest = world.id("answer").split("#")
    progress = ds.append(root, "progress", {"chat_id": 1, "ts": _ts(30), "text": "Reading.", "task_id": "work0001"})
    other_number, other_digest = world.id("question").split("#")
    refused = {f"{number}#{other_digest}": "row_mismatch", f"{other_number}#{digest}": "row_mismatch",
               f"r{int(number[1:]) + 1}#{digest}": "row_missing", "r999999999999999999#abcd": "row_missing",
               f"r{progress.seq}#{chat_chain.source_row_id(progress.row)[:4]}": "row_mismatch"}
    refused[world.id("project")] = "row_mismatch"  # its words are revised after the id was printed
    ds.revise_text(root, "chat", _stored(root, world.rows["project"])["hint"]["seq"], "Other words now.")
    for text, status in refused.items():
        with pytest.raises(chat_chain.RowAddressError) as raised:
            full(root, text)
        assert raised.value.resolution == {"status": status, "given": text}, text
    imported = {**_stored(root, world.rows["answer"]), "hint": {"gen": "ab" * 32, "line": 3}}
    assert chat_chain.short_address(imported) == world.full("answer")


def test_records_quotes_and_marks_written_by_short_ids_store_the_full_address(world):
    question, answer, project = (world.id(name) for name in ("question", "answer", "project"))
    page = world.record(world.call("chronicle_write", kind="page", room_id="1", text="We checked the notes.",
                                   covers={"from": question, "to": answer},
                                   quotes=[{"address": question, "text": "check the release", "speaker": "human"}]))
    assert page["covers"]["request"] == {"from": world.full("question"), "to": world.full("answer")}
    assert page["quotes"] == [{"address": world.full("question"), "text": "check the release", "speaker": "human"}]
    alpha = str(world.rooms["alpha"])
    telling = world.record(world.call("chronicle_write", kind="telling", text="The project began.", told=[project], over=[
        page["id"], {"room_id": alpha, "from": project, "to": project}]))
    assert telling["over"]["request"] == [page["id"], {"room_id": alpha, "from": world.full("project"), "to": world.full("project")}]
    assert telling["over"]["rooms"] == {alpha: [chat_chain.row_address(world.rows["project"])["row_sha256"]]}
    assert world.call("memory_mark", text="Holds for every release.", address=question, quote="release notes").status == "ok"
    [mark] = ChronicleStore(world.root).active_marks("1")
    assert mark["target_ref"] == _stored(world.root, world.rows["question"])
    assert not re.search(r'"r\d+#', json.dumps([page, telling, mark]))


def test_a_held_owner_row_named_by_its_short_id_reaches_the_event_and_the_fact_whole(world, monkeypatch):
    from ouroboros.owner_relay import retain_owner_message
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.tools import control_events

    sent, question = [], world.id("question")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setattr(control_events, "_emit_control_event", lambda _ctx, event: sent.append(event) or "live")
    retain_owner_message(world.ctx, world.rows["question"])
    write_task_result(world.root, "finished", "completed", result="Done.")
    refused = world.call("tell_task", task_id="other001", note="Passing it on.", quote=[world.id("answer")])
    assert refused.meta["reason_code"] == "QUOTE_NOT_HELD" and world.full("answer") in refused.text and not sent  # my own reply
    assert world.call("tell_task", task_id="other001", note="Passing it on.", quote=[question]).status == "ok"
    # A turn another message of theirs opened chooses the one this new work answers.
    world.ctx.task_metadata = context(world.root, world.rows["last year"]).task_metadata
    assert world.call("start_task", objective="Check the notes again", title="Notes", workspace="none",
                      owner_source=question).status == "ok"
    assert world.call("set_task_retention", task_id="finished", keep=True, reason="Asked.", owner_source=question).status == "ok"
    told, started = sent
    assert told["quotes"][0]["source"]["address"] == world.full("question")
    assert started["source_ref"]["row_sha256"] == chat_chain.row_address(world.rows["question"])["row_sha256"]
    assert load_task_result(world.root, "finished")["owner_keep"]["source"]["address"] == world.full("question")


ROW = "r1#0000"
CALLS = [("memory_read", {"rows": True, "from": ROW, "to": ROW}), ("chronicle_write", {"kind": "page", "text": "x", "covers": {"to": ROW}}),
         ("chronicle_write", {"kind": "telling", "text": "x", "over": [{"room_id": "1", "from": ROW, "to": ROW}]}),
         ("chronicle_write", {"kind": "page", "text": ROW, "covers": {"task_ids": ["work0001"]},
                              "quotes": [{"address": ROW, "text": "x", "speaker": "human"}]}),
         ("tell_task", {"task_id": "other001", "quote": [ROW]}),
         ("set_task_cost_cap", {"task_id": "work0001", "limit_usd": 5, "reason": "x", "owner_source": ROW})]


@pytest.mark.parametrize("name, arguments", CALLS, ids=[f"{name}-{'-'.join(a)}" for name, a in CALLS])
def test_a_wrong_digest_or_number_is_refused_before_the_tool_runs(world, monkeypatch, name, arguments):
    """The refusal names the id it was given and the full form, and says nothing was done; the tool never starts."""
    from ouroboros.tools import control_mind
    from ouroboros.tools.tool_resolution import BindingRefused
    from ouroboros.tools.tool_result import ToolResult

    def given(ident):
        return json.loads(json.dumps(arguments).replace(ROW, ident))

    def bind(_ctx, taken):  # the cost cap reads its arguments before its handler, where its call is bound
        seen.append(dict(taken))
        raise BindingRefused(ToolResult(status="ok", code="OK", text="OK"))

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setattr(control_mind, "prepare_task_cost_cap", bind)
    seen = []
    monkeypatch.setitem(world.registry._entries, name, dataclasses.replace(
        world.registry._entries[name], handler=lambda ctx, **kwargs: seen.append(kwargs) or "OK"))
    number = world.id("question").split("#")[0]
    for ident, reason in ((f"{number}#0000", "row_mismatch"), ("r1#4a4a", "row_missing")):
        result = world.call(name, **given(ident))
        assert (result.status, result.code, result.meta["reason_code"]) == ("error", "TOOL_ARG_ERROR", reason)
        assert repr(ident) in result.text and "row:<chat_id>@<ts>#<first 12 hex of row_sha256>" in result.text
        assert "Nothing was done." in result.text and not seen
    assert world.call(name, **given(world.id("question"))).status == "ok"
    [called] = seen
    assert called == given(world.full("question"))


@pytest.mark.parametrize("near", ["R{0}", "`r{0}`", "r{0};"])
def test_a_near_miss_is_told_both_forms(world, near):
    ident = near.format(world.id("question")[1:])
    for name, arguments in (("memory_read", {"rows": True, "from": ident}), ("memory_mark", {"text": "x", "address": ident})):
        text = world.call(name, **arguments).text
        assert "row:<chat_id>@<ts>#<first 12 hex of row_sha256>," in text and "or r<number>#<4 hex> alone" in text, text


def test_every_door_writes_a_short_id_out_and_leaves_what_is_taken_letter_by_letter(world):
    """No tool lists its arguments that may name a row: wherever a call keeps, compares or sends words, an id that names a
    row leaves as its full address. Quoted words, and what a file, a search or a command takes, stay as written."""
    from ouroboros.tools.arg_feedback import full_row_arguments

    ident, full, gone = world.id("question"), world.full("question"), "r1#4a4a"
    away = f"{world.id('moved')} in chat 1"  # as a room prints a row it holds from another chat
    quoted = {"address": ident, "text": f"see {ident}", "speaker": "human"}
    for name, given, taken in (
            ("chronicle_write", {"told": [ident, away], "quotes": [quoted], "text": f"Settled in {ident}; not {gone}."},
             {"told": [full, world.full("moved")], "quotes": [{**quoted, "address": full}], "text": f"Settled in {full}; not {gone}."}),
            ("start_task", {"owner_words": ident, "persistent": [{"owner_words": ident}], "objective": f"Read [it]({ident})."},
             {"owner_words": full, "persistent": [{"owner_words": full}], "objective": f"Read [it]({full})."}),
            ("start_task", {"owner_words": f"He wrote: see {ident}"}, {"owner_words": f"He wrote: see {ident}"}),
            ("memory_mark", {"address": ident, "quote": f"see {ident}", "text": f"({ident})"},
             {"address": full, "quote": f"see {ident}", "text": f"({full})"}),
            ("knowledge_write", {"content": f"r12, #4a4a, x{ident}, {ident}f0g and {ident}."},
             {"content": f"r12, #4a4a, x{ident}, {ident}f0g and {full}."}),
            ("knowledge_write", {"edits": [{"old_str": f"see {ident}", "new_str": f"read {ident}"}]},
             {"edits": [{"old_str": f"see {ident}", "new_str": f"read {full}"}]}),
            ("review_change", {"goal": f"Do what {ident} asks."}, {"goal": f"Do what {full} asks."}),
            *((name, given, given) for name, given in (
                ("query_data", {"op": "jsonl", "filter": {"value": ident}}), ("schedule_followup", {"watch": {"equals": ident}}),
                ("chat_history", {"search": gone}), ("chat_history", {"words": [ident]}), ("memory_mark", {"quote": gone}),
                ("memory_mark", {"anchor": {"tool": "tell_task", "text": ident}}), ("call_mcp_tool", {"arguments": {"text": ident}}),
                ("write_file", {"path": "a.md", "content": ident}), ("edit_text", {"path": "a.md", "old_str": ident, "new_str": gone}),
                ("search_code", {"pattern": ident}), ("run_command", {"command": f"grep {ident} a.md"}), ("web_search", {"query": ident})))):
        call = json.loads(json.dumps(given))
        assert full_row_arguments(world.ctx, name, call) is None and call == taken, name


def test_an_answers_short_ids_are_written_out_before_anything_binds_its_bytes(world, monkeypatch):
    """A short id opens only where my view printed it: a person's click, another install and a later import need the row's
    own address. The loop writes it out as the answer enters, so the candidate, the words given to a letter's sender, the
    writer's record and the stored result are one text."""
    from ouroboros import agent_task_pipeline as pipeline, peer_letters
    from ouroboros.task_results import load_task_result

    letter = {"place_id": "place-b", "link_id": "link-1", "letter_id": "letter-1"}
    admitted, contexts, events = [], [], []

    def setup(ctx):
        contexts.append(ctx)
        ctx.task_metadata["peer_letter"] = letter

    def admit(_ctx, place_id, text, *, link_id, **_kwargs):
        admitted.append(text)
        final = "final:" + peer_letters.letter_task_id(place_id, letter["letter_id"])
        return {"place_id": place_id, "sha256": hashlib.sha256(text.encode()).hexdigest(), "publication_id": final}, ""

    monkeypatch.setattr(peer_letters, "is_letter_root", lambda metadata, _task_id: bool(metadata.get("peer_letter")))
    monkeypatch.setattr(peer_letters, "admit_words", admit)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_args, **_kwargs: None)
    written = f"I said so [here]({world.id('answer')}), not in r1#4a4a."
    said = f"I said so [here]({world.full('answer')}), not in r1#4a4a."
    text, usage, trace, _calls = _run_loop(world.root, monkeypatch, [written], setup_context=setup)
    pipeline.emit_task_results(SimpleNamespace(drive_root=world.root, repo_dir=world.root), None, None, events,
                               {"id": "parent1", "type": "task", "chat_id": 1, "text": "x", "metadata": {"peer_letter": letter}},
                               text, usage, trace, 0.0, world.root / "logs", ctx=contexts[0])
    row = load_task_result(world.root, "parent1")
    assert (text, admitted, row["result"], peer_letters.admitted_reply(row)) == (said, [said], said, said)
    assert trace["delivery_candidate"]["content_sha256"] == hashlib.sha256(said.encode()).hexdigest()
    [sent] = [event for event in events if event["type"] == "send_message"]
    assert sent["text"] == said


def test_words_kept_as_the_answer_when_no_model_answers_are_written_out_too(world):
    """What stood beside a call becomes the answer from the transcript, which keeps the model's own bytes."""
    loop, _registry, limit, trace = _forced_test_context(world.root)
    text, _usage, trace = loop._forced_fallback_result(limit, trace, f"So far: {world.id('answer')}.", "round_limit", host_words=False)
    assert text.startswith(f"So far: {world.full('answer')}.") and world.id("answer") not in text
    assert trace["delivery_candidate"]["content_sha256"] == hashlib.sha256(text.encode()).hexdigest()


def test_a_forced_finish_writes_its_short_ids_out_as_a_dispatched_one_does(world, monkeypatch):
    """The last call of a run at its limit runs no tool, so its finish passes no tool's door: its answer and its one
    sentence for the history are written out where the reply is taken."""
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    finish = {"action": "finish", "answer": f"Two rows:\n{world.id('answer')}\n{world.id('project')}",
              "summary": f"Named {world.id('question')}."}
    looked, final = ({"content": None, "tool_calls": [{"id": name, "type": "function", "function": {
        "name": name, "arguments": json.dumps(given)}}]} for name, given in (("knowledge_list", {}), ("finish_task", finish)))
    text, usage, _trace, _calls = _run_loop(world.root, monkeypatch, [looked, final])
    assert text == f"Two rows:\n{world.full('answer')}\n{world.full('project')}"
    assert usage["wake_summary"] == f"Named {world.full('question')}."


def test_a_short_id_credits_no_row_whose_words_i_did_not_read(world):
    """It only names a row. A telling over it, and one that closes it, ask for the reading its full address asks for."""
    from tests.test_memory_reading_follows_delivery import read

    ctx = ToolContext(repo_dir=world.ctx.repo_dir, drive_root=world.root, task_id="reader02", current_chat_id=1)
    world.registry.set_context(ctx)
    question, answer = world.id("question"), world.id("answer")
    read(ctx, room_id="1", rows=True, **{"from": world.full("question"), "to": world.full("question")})
    for named in (answer, world.full("answer")):  # by either name a row that was never opened
        refused = json.loads(world.call("chronicle_write", kind="telling", text="They name the fix.", told=[named],
                                        over=[{"room_id": "1", "from": named, "to": named}]).text)
        assert (refused["ok"], refused["reason"]) == (False, "not_read"), refused
    told = world.record(world.call("chronicle_write", kind="telling", text="They asked for a check.", told=[question],
                                   over=[{"room_id": "1", "from": question, "to": answer}]))
    assert told["over"]["rooms"] == {"1": [chat_chain.row_address(world.rows["question"])["row_sha256"]]}
