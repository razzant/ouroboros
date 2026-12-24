"""My human's messages stay open until I told them (``memory_coverage.owner_words``): a record of mine takes one out of
the open conversation only when a quote on it holds the message whole, or when my own call names it in ``told``.

Each rule in both directions, at the seams the writers use; no test calls a model or the network.
"""
from __future__ import annotations

import json

import pytest

from ouroboros import memory_floor as mf, memory_inventory as mi, memory_view as mv
from ouroboros.chat_chain import format_address
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_fold_receipt import owner_lines
from ouroboros.memory_view_account import kept_quotes
from ouroboros.tools.chronicle import _chronicle_write, _memory_read
from tests import _memory_inventory_shared as shared
from tests.test_chronicle_telling import CHILD, ctx_for, read_rows, say, sha, tag, tell, whole
from tests.test_memory_reading_follows_delivery import read
from tests.test_memory_view_room import _addr, _install, _view, MAIN_TASK
from tests.test_memory_view_telling import block, entry_of, span, story_of


def open_in(root, room=1):
    return {entry[0]["row_sha256"] for entry in mi.open_room_rows(root, str(room))}


def write(ctx, kind, **args):
    return json.loads(_chronicle_write(ctx, kind=kind, **{"text": "What became of it.", **args}))


def fact(root, answer):
    return ChronicleStore(root).get(answer["node_id"])["metadata"]["told"]


def over(kind, *rows):
    """The same stretch as a telling and as a page names it."""
    return {"over": [span(rows[0], rows[-1])]} if kind == "telling" else {"covers": span(rows[0], rows[-1])}


# --- what closes a message -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["telling", "page"])
@pytest.mark.parametrize("words,quoted,closes", [
    ("Ship it on Friday.\n\n  Not before.", "Ship it on Friday. Not before.", True),  # line breaks and indent aside
    ("Ship it **on Friday**, please.", "Ship it on Friday, please.", True),  # emphasis marks aside
    ("Ship it on Friday. Not before.", "Ship it on Friday. Not", False),  # one word short: a valid quote all the same
])
def test_a_quote_closes_a_message_only_when_it_holds_it_whole(tmp_path, kind, words, quoted, closes):
    _install(tmp_path)
    his, mine = say(tmp_path, 30, words), say(tmp_path, 31, "Friday it is.", direction="out")
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, his, mine)
    saved = write(ctx, kind, quotes=[{"address": _addr(his), "text": quoted, "speaker": "human"}], **over(kind, his, mine))
    assert saved["ok"] and sha(mine) not in open_in(tmp_path) and (sha(his) not in open_in(tmp_path)) is closes
    assert fact(tmp_path, saved) == ({"quoted": 1} if closes else {
        "open": {"1": {"count": 1, "from": _addr(his), "to": _addr(his)}}})
    [quote] = ChronicleStore(tmp_path).get(saved["node_id"])["quotes"]
    assert quote["text"] == (words if closes else quoted)  # a whole one is kept as my human wrote it


@pytest.mark.parametrize("kind", ["telling", "page"])
def test_a_name_closes_only_what_it_reaches_and_one_that_closed_nothing_says_why(tmp_path, kind):
    _install(tmp_path)
    by_code, by_address, unnamed, unread = (say(tmp_path, 30 + n, f"please do thing {n}") for n in range(4))
    mine = say(tmp_path, 40, "All four are under way.", direction="out")
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, by_code, unnamed)
    read_rows(ctx, 1, mine, mine, "mine")
    names = [*tag(by_code), _addr(by_address), *tag(unread, mine), "#" + "0" * 12, tag(unnamed)[0][:8]]
    saved = write(ctx, kind, told=names, **over(kind, by_code, mine))
    assert saved["ok"] and open_in(tmp_path) >= {sha(unnamed), sha(unread)}
    assert not open_in(tmp_path) & {sha(by_code), sha(by_address), sha(mine)}
    told = fact(tmp_path, saved)
    assert told["named"] == sorted([_addr(by_code), _addr(by_address)]) and told["open"]["1"]["count"] == 1
    here = "no message of my human's open here; without over, only a whole address names one"
    assert told["ignored"] == {names[2]: "not shown to me whole nor read", **dict.fromkeys(names[3:], here)}
    lines = saved["effect"].split("\n")
    assert any(line.startswith("my human's messages: 0 quoted whole, 2 named as told, 1 open in their own words") for line in lines)
    assert any(line.startswith("names that closed nothing: ") and here in line for line in lines)
    # A helper's draft over what is left names none of it; quoting one whole tells that one.
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, unnamed, unread)
    draft = write(kid, kind, told=tag(unnamed, unread), quotes=whole(unread), **over(kind, unnamed, unread))
    assert sha(unnamed) in open_in(tmp_path) and sha(unread) not in open_in(tmp_path)
    assert fact(tmp_path, draft)["ignored"] == dict.fromkeys(tag(unnamed, unread), "a helper names none")


ASKED = {"quiz_id": "q7", "question": "Publish it?", "state": "answered", "options": ["Publish it", "Not now"]}
PRESS = {"task_id": "desk0001", "card_id": "card_3a3b3c3d3e3f4041", "request_id": "r1",
         "submission": {"label": "Order", "title": "Tea", "values": {"note": "no ice"}, "entered": ["note"], "form": True}}


@pytest.mark.parametrize("words,row", [
    ("after lunch", {"text": "after lunch", "type": "quiz_answer", "direction": "system", "task_id": "t9",
                     "quiz": {**ASKED, "answered_index": 0, "comment": "after lunch"}}),  # a choice beside a comment
    ("after lunch", {"text": "after lunch", "late_answer": {"task_id": "t9", "quiz_id": "q7", "answer_snapshot": {
        "task_id": "t9", "quiz": {**ASKED, "answered_after_terminal": True, "answered_index": 0, "comment": "after lunch"}}}}),  # late
    ("no ice", {"text": "Tea\nnote: no ice", "card_press": PRESS}),  # a form's typed field on a living card
    ("(file only)", {"text": "(file only)", "text_placeholder": True}),  # a file alone
    (None, {"text": "", "context_source_ref": {"kind": "event", "id": "e1"}}),  # no word at all: the host's frame
    (None, {"text": "", "type": "quiz_closed", "direction": "system", "task_id": "t9",
            "quiz": {**ASKED, "state": "closed", "closed_actor": "owner"}}),  # a card they closed without an answer
], ids=["press", "late press", "form", "file", "frame", "closed"])
def test_a_row_that_is_more_than_words_closes_only_by_name(tmp_path, words, row):
    from ouroboros.dialogue_provenance import render_row_text

    _install(tmp_path)
    row = say(tmp_path, 30, row["text"], **{key: value for key, value in row.items() if key != "text"})
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, row, row)
    quoted = tell(ctx, text="They answered.", over=[span(row, row)], quotes=[
        {"address": _addr(row), "text": words or render_row_text(row).strip(), "speaker": "human"}])
    assert quoted["ok"] or quoted["reason"] == "quote_mismatch"
    assert sha(row) in open_in(tmp_path)
    assert tell(ctx, text="They chose, and it is done.", over=[span(row, row)], told=tag(row))["ok"]
    assert sha(row) not in open_in(tmp_path)


def test_a_card_answered_in_words_alone_closes_by_those_words(tmp_path):
    _install(tmp_path)
    row = say(tmp_path, 30, "neither, wait", type="quiz_answer", direction="system", task_id="t9",
              quiz={**ASKED, "comment": "neither, wait"})
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, row, row)
    assert tell(ctx, text="They want neither yet.", over=[span(row, row)], quotes=whole(row))["ok"]
    assert sha(row) not in open_in(tmp_path)


def test_an_unreadable_list_of_accounts_leaves_every_persons_messenger_row_open_and_says_so(tmp_path, monkeypatch):
    from ouroboros import places
    from tests.test_memory_view_room import TRANSPORT

    _install(tmp_path)
    ann = say(tmp_path, 30, "is it out?", room=777, transport=TRANSPORT, source="presence:telegram")
    ctx, unreadable = ctx_for(tmp_path, "close001"), "the list of my human's accounts could not be read"
    read_rows(ctx, 777, ann, ann)

    def told(text):
        return tell(ctx, text=text, room_id="777", over=[span(ann, ann, 777)])

    with monkeypatch.context() as broken:
        broken.setattr(places, "place_owner_accounts", lambda _root: (_ for _ in ()).throw(places.PlaceError("unreadable")))
        stood = told("Someone asked.")
        assert stood["ok"] and sha(ann) in open_in(tmp_path, 777) and unreadable in stood["effect"]
    taken = told("Someone asked whether it is out.")  # readable: another person's row is taken as any row is, and counted
    assert sha(ann) not in open_in(tmp_path, 777) and fact(tmp_path, taken) == {"others": 1} and unreadable not in taken["effect"]


# --- a write over nothing but my human's words, and the later act ---------------------------------------------------

def test_a_telling_over_their_words_alone_stands_beside_them_and_a_page_says_why_there_is_none(tmp_path):
    rooms, _rows = _install(tmp_path)
    alpha = rooms["alpha"]
    his = [say(tmp_path, 30, "start with the hull", room=alpha), say(tmp_path, 31, "then the mast", room=alpha)]
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, alpha, *his)
    refused = write(ctx, "page", room_id=str(alpha), covers=span(*his))
    assert (refused["ok"], refused["reason"]) == (False, "only_my_humans_words") and _addr(his[0]) in "\n".join(refused["told"])
    told = tell(ctx, text="The boat: hull, then mast.", over=[span(*his, alpha)])
    record = ChronicleStore(tmp_path).get(told["node_id"])
    assert told["ok"] and told["rows"] == 0 and {sha(row) for row in his} <= open_in(tmp_path, alpha)
    assert record["over"]["rooms"] == {} and record["over"]["scope"]["conversations"] == [f"project:{alpha}"]
    entry = entry_of(story_of(tmp_path)[0], told["node_id"])
    assert entry["scope"] == "conversation" and mv._minute(his[0]["ts"]) in entry["period"]
    # An empty claim is still no telling: neither rows nor messages it leaves open.
    assert not ChronicleStore(tmp_path).publish_telling(room_id="1", text="x", author=shared.MIND).ok


def shared_message(root, alpha):
    """One message of my human's in Main that opened work of Project alpha, so it stands in both rooms."""
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project

    row = say(root, 30, "start the boat", client_message_id="boat-1")
    ref = build_owner_message_ref(chat_id=1, client_message_id="boat-1", ts=row["ts"], text=row["text"])
    bind_task_to_project(root, "boat0001", "alpha", origin={"ref": ref, "text": row["text"], "snapshot": {"projectable": True}})
    assert all(sha(row) in open_in(root, room) for room in (1, alpha))
    return row


def test_a_later_telling_closes_what_it_names_in_every_room_and_withdrawn_opens_only_that(tmp_path):
    rooms, _rows = _install(tmp_path)
    alpha, store = rooms["alpha"], ChronicleStore(tmp_path)
    boat, other = shared_message(tmp_path, alpha), say(tmp_path, 31, "and paint it blue")
    mine = say(tmp_path, 32, "The boat floats.", direction="out")
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, boat, mine)  # shown in Main alone: the same row counts as read in the Project too
    wide = tell(ctx, text="The day at the yard.", over=[span(boat, mine)])
    before = open_in(tmp_path), open_in(tmp_path, alpha)
    assert {sha(boat), sha(other)} <= before[0]
    assert tell(ctx, text="Done.", told=tag(boat))["ignored"]  # without over a short code reaches nothing
    later = tell(ctx, text="The boat is afloat, as they asked.", told=[_addr(boat)])
    assert later["ok"] and later["rooms"] == sorted(["1", str(alpha)]) and fact(tmp_path, later)["named"] == [_addr(boat)]
    assert open_in(tmp_path) == before[0] - {sha(boat)} and open_in(tmp_path, alpha) == before[1] - {sha(boat)}
    # One sentence of mine about one message integrates no conversations: it takes a page's forms and can always yield.
    snapshot = _view(tmp_path, MAIN_TASK)[0]
    entry = entry_of(snapshot, later["node_id"])
    assert entry["scope"] == "conversation" and entry["holds"]["rows"] == 2
    assert {step for step, ident in mf._elements(snapshot).listed if ident == later["node_id"]} >= {"F5"}
    # The same call again writes nothing; the same words naming another message are another call.
    assert tell(ctx, text="The boat is afloat, as they asked.", told=[_addr(boat)])["reason"] == "unchanged"
    assert tell(ctx, text="The boat is afloat, as they asked.", told=[_addr(other)])["node_id"] != later["node_id"]
    assert store.decide(later["node_id"], False, shared.MIND, "not yet").ok
    assert open_in(tmp_path) == before[0] - {sha(other)} and open_in(tmp_path, alpha) == before[1]
    assert store.get(wide["node_id"]) and sha(mine) not in open_in(tmp_path)


def test_a_telling_of_one_project_stays_in_its_conversation_though_it_names_a_message_main_shows_too(tmp_path):
    rooms, _rows = _install(tmp_path)
    alpha = rooms["alpha"]
    boat, mine = shared_message(tmp_path, alpha), say(tmp_path, 32, "Hull done.", room=alpha, direction="out")
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, alpha, boat, mine)
    told = tell(ctx, text="The boat is under way.", room_id=str(alpha), over=[span(boat, mine, alpha)], told=tag(boat))
    assert told["rooms"] == [str(alpha)] and entry_of(story_of(tmp_path)[0], told["node_id"])["scope"] == "conversation"
    assert sha(boat) in open_in(tmp_path) and sha(boat) not in open_in(tmp_path, alpha)  # closed where the write reaches


# --- the answer ------------------------------------------------------------------------------------------------------

def test_the_answer_lists_what_stays_open_newest_first_within_its_size_with_one_example(tmp_path, monkeypatch):
    from ouroboros.tool_capabilities import tool_result_limit
    from tests.test_memory_reading_follows_delivery import _append

    _install(tmp_path)
    rows = [shared.msg(f"2026-09-05T11:{n // 60:02d}:{n % 60:02d}+00:00", f"wish {n} " + "of many words " * 9) for n in range(120)]
    _append(tmp_path, *rows)
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, rows[0], rows[-1])
    lines = tell(ctx, text="A long day.", over=[span(rows[0], rows[-1])])["effect"].split("\n")
    listed = [line for line in lines if line.startswith("- row:")]
    assert [line.split(" ")[1] for line in listed[:3]] == [_addr(row) for row in rows[:-4:-1]]
    assert f"({len(rows[-1]['text'].strip())} chars): wish 119 of many" in listed[0]
    assert len(listed) < 120 and sum(map(len, listed)) < tool_result_limit("chronicle_write")
    assert f"- and {120 - len(listed)} more in the same stretches" in lines
    [form] = [line for line in lines if "chronicle_write(kind='telling'" in line]
    assert "told=['row:…']" in form and form.count("row:") == 1  # a placeholder, never a message to close by copying
    # A list that cannot be read back never turns the saved write into an error.
    record = ChronicleStore(tmp_path).records(kinds=["telling"])[-1]
    with monkeypatch.context() as broken:
        broken.setattr(mi, "open_candidate_rows", lambda *_a: (_ for _ in ()).throw(OSError("busy")))
        assert owner_lines(tmp_path, record)[-1] == "their openings could not be read back (OSError)"
    # A telling that leaves nothing open lists nothing and offers no form.
    mine = say(tmp_path, 59, "Good night.", direction="out")
    read_rows(ctx, 1, mine, mine, "mine")
    done = tell(ctx, text="And good night.", over=[span(mine, mine)])["effect"]
    assert "my human's messages" not in done and "kind='telling', text=" not in done


def test_accepting_helpers_drafts_lists_once_what_they_all_leave_open(tmp_path):
    _install(tmp_path)
    his = [say(tmp_path, 30 + 2 * n, f"wish {n}") for n in range(2)]
    mine = [say(tmp_path, 31 + 2 * n, f"answer {n}", direction="out") for n in range(2)]
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, his[0], mine[1])
    drafts = [tell(kid, text=f"Part {n}.", over=[span(his[n], mine[n])])["node_id"] for n in range(2)]
    parent = ctx_for(tmp_path, "root0001")
    said = json.loads(_chronicle_write(parent, kind="decision", target_ids=drafts, accepted=True, reason="true"))["effect"].split("\n")
    assert [line.split(" ")[1] for line in said if line.startswith("- row:")] == [_addr(his[1]), _addr(his[0])]
    assert sum("open in their own words" in line for line in said) == 1 and {sha(row) for row in his} <= open_in(tmp_path)
    gone = json.loads(_chronicle_write(parent, kind="decision", target_id=drafts[0], accepted=False, reason="wrong"))["effect"]
    assert "open in their own words" not in gone  # a withdrawal releases; it leaves nothing open to list


# --- the second level: their whole quotes stay in view beside whatever takes the record that holds them -------------

def quoted_page(root, ctx, n):
    """A page over two messages of my human's told by name, one quoted whole on it, one in part."""
    full, part = say(root, 30 + 4 * n, f"never on a Monday, {n}"), say(root, 31 + 4 * n, f"the blue one, if there is any, {n}")
    mine = say(root, 32 + 4 * n, f"noted {n}", direction="out")
    read_rows(ctx, 1, full, mine, f"r{n}")
    page = write(ctx, "page", covers=span(full, mine), told=tag(part), text=f"Page {n}.", quotes=[
        *whole(full), {"address": _addr(part), "text": "the blue one", "speaker": "human"}])["node_id"]
    read(ctx, call_id=f"p{n}", node_id=page)
    return page, full, part


def kept_line(row):
    return f"- kept quote (human, {_addr(row)}): {row['text']}"


@pytest.mark.parametrize("taker", ["telling", "part", "selection"])
def test_a_whole_quote_stays_in_view_through_every_level_until_named(tmp_path, taker):
    _install(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001")
    (one, full, part), (two, full2, _part2) = quoted_page(tmp_path, ctx, 0), quoted_page(tmp_path, ctx, 1)
    if taker == "telling":
        saved = tell(ctx, text="Both pages.", over=[one, two])
    elif taker == "part":
        saved = write(ctx, "part", member_ids=[one, two], expected_sequence=store.room_head("1"))
    else:
        holder = write(ctx, "account", sources=[one, two])["node_id"]
        saved = write(ctx, "selection", target_id=holder, replaces=[one, two], reason="told once")
    holder = holder if taker == "selection" else saved["node_id"]
    assert kept_line(full) in block(story_of(tmp_path)[1], holder) and "the blue one" not in story_of(tmp_path)[1]
    assert kept_line(full).removeprefix("- ") in _memory_read(ctx, node_id=holder)
    assert f"messages whose last quote in view held only a part: {_addr(part)}" in saved["effect"]
    # On a tight window what it only kept yields, as a page's quotes do.
    snapshot = story_of(tmp_path)[0]
    listed = [ident for step, ident in mf._elements(snapshot).listed if step == "F7" and ident.startswith(f"quote:{holder}:")]
    assert len(listed) == 2 and kept_line(full) not in mv.render_story(snapshot, mv.FloorLevel((("F7", tuple(listed)),)))
    # A third level keeps them still, except the one it names: that one its text tells.
    read(ctx, call_id="h", node_id=holder)
    third = tell(ctx, text="All of it; Mondays are settled.", over=[holder], told=tag(full))["node_id"]
    text = story_of(tmp_path)[1]
    assert kept_line(full2) in block(text, third) and full["text"] not in text


def test_a_part_of_a_message_that_still_stands_is_no_loss(tmp_path):
    _install(tmp_path)
    his, mine = say(tmp_path, 30, "the blue one, if there is any"), say(tmp_path, 31, "Looking.", direction="out")
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, his, mine)
    page = write(ctx, "page", covers=span(his, mine), quotes=[{"address": _addr(his), "text": "the blue one", "speaker": "human"}])
    read(ctx, call_id="p", node_id=page["node_id"])
    told = tell(ctx, text="The search.", over=[page["node_id"]])
    assert told["ok"] and fact(tmp_path, told) == {} and sha(his) in open_in(tmp_path)


def test_nothing_closed_before_the_rule_comes_back_through_a_record_without_it(tmp_path):
    _install(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001")
    page, full, _part = quoted_page(tmp_path, ctx, 0)
    old = store.publish_telling(room_id="1", text="Written before the rule.", author=shared.MIND, tellings=[{"id": page}]).record["id"]
    read(ctx, call_id="old", node_id=old)
    new = tell(ctx, text="Over the old one.", over=[old])
    assert new["ok"] and fact(tmp_path, new) == {} and full["text"] not in story_of(tmp_path)[1]
    # A quote kept from a record the journal lost is not drawn, and the start is built all the same.
    assert kept_quotes(store, {"kind": "telling", "metadata": {"told": {"kept": [["lost", 0], [page, 9]]}}}) == []


# --- what a start asks for -------------------------------------------------------------------------------------------

def test_a_room_of_their_words_alone_owes_no_page_and_the_floor_says_how_they_leave(tmp_path):
    from ouroboros import memory_form_facts as facts, memory_view_conversation_forms as forms

    rooms, _rows = _install(tmp_path)
    alpha = rooms["alpha"]
    his, mine = say(tmp_path, 30, "is the hull dry?", room=alpha), say(tmp_path, 31, "It is dry.", room=alpha, direction="out")
    ctx = ctx_for(tmp_path, "close001")

    def owes():
        [group] = [each for each in _view(tmp_path, MAIN_TASK)[0].conversations
                   if any(room["room_id"] == str(alpha) for room in each["rooms"])]
        assert _addr(his) in {word["address"] for room in group["rooms"] for word in room["words"]}  # whole in my view
        return [room["room_id"] for item in forms.owed([group]) for room in item["rooms"]], [
            forms.folded_rooms([group], {step: [group["key"]]}) for step in ("F6g", "F6a")]

    assert owes() == ([str(alpha)], [[str(alpha)]] * 2)  # my own reply there is untold
    first = next(iter(mi.open_room_rows(tmp_path, str(alpha))))[0]
    read(ctx, call_id="all", room_id=str(alpha), rows=True, **{"from": format_address(first), "to": _addr(mine)})
    assert tell(ctx, text="The hull is dry.", room_id=str(alpha), over=[{"room_id": str(alpha), "to": _addr(mine)}])["ok"]
    assert owes() == ([], [[], []])  # theirs alone: nothing a page could take
    held = {"tokens": {"owner words in other rooms": 9}, "without_lead": {}, "counts": {}, "largest": []}
    assert "each whole until I quote it whole or name it as told" in facts.holding_lines(held)[0]


def test_a_rebuilt_index_holds_the_same_open_rows_and_the_same_story(tmp_path):
    _install(tmp_path)
    ctx = ctx_for(tmp_path, "close001")
    (one, _full, _part), (two, *_rest) = quoted_page(tmp_path, ctx, 0), quoted_page(tmp_path, ctx, 1)
    his = say(tmp_path, 50, "and one more wish")
    read_rows(ctx, 1, his, his, "his")
    assert tell(ctx, text="All of it.", over=[one, two, span(his, his)])["ok"]
    before = open_in(tmp_path), story_of(tmp_path)[1:]
    ChronicleStore(tmp_path).index_path.unlink()
    assert (open_in(tmp_path), story_of(tmp_path)[1:]) == before and sha(his) in before[0]
