"""A chat row's short id, ``r<seq>#<4 hex>``: how my memory view names a row by it, and every tool that takes it back.

The view prints a stored row's time once and its short id; each tool argument that names a row turns the id into the
full address before anything is compared or stored, so records, quotes, marks and receipts hold what they always held.
The ids here are built from the stored address, never by the code under test, and the rows are written by the store's
own writer: a row imported from the old files has no number of its own and keeps its full address.
"""
from __future__ import annotations

import dataclasses
import json
import re

import pytest

from ouroboros import chat_chain, dialogue_store as ds, memory_view as mv, memory_view_conversation_forms as forms
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_view_rows import rows_legend
from ouroboros.memory_view_work import gist_address
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests import _memory_inventory_shared as shared, _memory_view_synthetic as syn
from tests._chronicle_pages import read_everything
from tests._owner_relay_shared import context

LEGEND = ("Row times are UTC, of 2026 unless they name a year. r<number>#<hex> is a row's short address: every tool "
          "argument for a row address takes it. A link, and a text of mine that is to last, name a row by its full "
          "address, which memory_read prints for any short id. get_task_result(task_id=<task>) reads a task's result.")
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
    """The year stands once in the block's opening, a row of another year names its own; a finished work's line has one
    time and its first and last row; the words beside them are exactly the stored ones."""
    snapshot = world.view()
    text = mv.render_room(snapshot)
    block = text[:text.index("\n### This room now")]
    head = ChronicleStore(world.root).room_head("1")
    assert block == "\n".join([
        f"## This room (Main [chat_id=1]) — head {head}", LEGEND, "",
        "### Open conversation since 2025-12-31 23:50Z (verbatim: people and my replies)",
        f"[2025-12-31 23:50Z; User; {world.id('last year')}] Before my memory began.",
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


def test_a_block_of_undated_rows_still_says_what_a_short_id_is(world):
    rows = {"year": ""}
    assert rows_legend(rows) == [LEGEND.replace("Row times are UTC, of 2026 unless they name a year.", "Row times are UTC.")]
    assert rows_legend({}) == []  # a view saved before short ids has nothing to explain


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


def test_a_line_that_stands_away_from_its_room_names_the_chat_beside_the_id():
    """The full address said which chat a row was written in. In a conversation of several rooms the shorter forms draw
    no room line above a row, so there the short id says it; under the room's own line it does not repeat it."""
    group = syn.conversation(1, words=2, owner=True)
    [room] = group["rooms"]
    other = json.loads(json.dumps(syn.conversation(2, words=1, owner=True)["rooms"][0]))
    group["rooms"].append(other)
    for number, word in enumerate([*room["words"], *other["words"]]):
        head = f"[10-27 12:0{number}; Owner; r{number}#{word['address'].rpartition('#')[2][:4]}]"
        word.update(seq=number, line=word["line"].replace(word["head"], head), head=head)
    whole = forms.render_group(group, set(), set(), 0)
    assert " in chat " not in whole and all(word["line"] in whole for word in [*room["words"], *other["words"]])
    for form in (1, 2, 3):
        lines = forms.render_group(group, set(), set(), form).splitlines()
        for held in (room, other):
            for word in held["words"]:
                assert word["line"].replace("]", f" in chat {held['room_id']}]", 1) in lines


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
    telling = world.record(world.call("chronicle_write", kind="telling", text="The project began.", over=[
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
    from ouroboros.tools import control_routing

    sent, question = [], world.id("question")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_args, **_kwargs: (True, ""))
    monkeypatch.setattr(control_routing, "_emit_and_wait_for_routing", lambda _ctx, event, **_kwargs: (sent.append(event), (
        "direct", {"status": "delivered" if event["type"] == "steer_task" else "scheduled"}))[1])
    assert "QUOTE_NOT_HELD" in str(world.call("tell_task", task_id="other001", quote=[question]).meta)  # a row, but not held
    retain_owner_message(world.ctx, world.rows["question"])
    write_task_result(world.root, "finished", "completed", result="Done.")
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
         ("memory_mark", {"text": "x", "address": ROW}), ("tell_task", {"task_id": "other001", "quote": [ROW]}),
         ("start_task", {"objective": "x", "owner_source": ROW}), ("start_task", {"objective": "x", "owner_quote": ROW}),
         ("set_task_retention", {"task_id": "work0001", "keep": True, "reason": "x", "owner_source": ROW}),
         ("set_task_cost_cap", {"task_id": "work0001", "limit_usd": 5, "reason": "x", "owner_source": ROW})]


@pytest.mark.parametrize("name, arguments", CALLS, ids=[f"{name}-{'-'.join(a)}" for name, a in CALLS])
def test_a_wrong_digest_or_number_is_refused_before_the_tool_runs(world, monkeypatch, name, arguments):
    """The refusal names the id it was given and the full form, and says nothing was done; the tool never starts. The
    same id in a call's other values (a quote's words, a text) is only text."""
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
    assert called == {**given(world.full("question")), **({"text": world.id("question")} if arguments.get("text") == ROW else {})}


@pytest.mark.parametrize("near", ["R{0}", "`r{0}`", "r{0};", "r{0} in chat 1"])
def test_a_near_miss_is_told_both_forms(world, near):
    ident = near.format(world.id("question")[1:])
    for name, arguments in (("memory_read", {"rows": True, "from": ident}), ("memory_mark", {"text": "x", "address": ident})):
        text = world.call(name, **arguments).text
        assert "row:<chat_id>@<ts>#<first 12 hex of row_sha256>, or r<number>#<4 hex> alone" in text, text


def test_every_tool_argument_that_names_a_chat_row_takes_a_short_id(tmp_path):
    """The table holds every argument that asks for a row's address or a held owner message's handle in its own words,
    and every argument that bears one of the table's names, described or not: ``set_task_cost_cap`` says what its
    ``owner_source`` is only in the tool's text. An argument with neither the words nor a known name is not found."""
    from ouroboros.tools.arg_feedback import ROW_ARGUMENTS

    asks, names = re.compile(r"Chat row address|owner_quote_handle|Owner row addresses"), {
        key for keys in ROW_ARGUMENTS.values() for key in keys}

    def mentions(node):
        children = [*(node.get("properties") or {}).values(), *([node["items"]] if node.get("items") else [])]
        return bool(asks.search(str(node.get("description") or ""))) or any(map(mentions, children))

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    found = {(name, key) for name, entry in registry._entries.items()
             for key, node in (entry.schema["parameters"].get("properties") or {}).items()
             if mentions(node) or key in names and node.get("type") != "object"}  # the skill tools' source is an object
    assert found - {("memory_mark", "quote")} == {(name, key) for name, keys in ROW_ARGUMENTS.items() for key in keys}
    assert "exact" in registry._entries["memory_mark"].schema["parameters"]["properties"]["quote"]["description"]  # words
