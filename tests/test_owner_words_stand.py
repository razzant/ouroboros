"""My human's messages stay open until I told them (``memory_coverage.owner_words``): a record of mine takes one out of
the open conversation only when a quote on it holds the message whole, or when my own call names it in ``told``.

Each rule in both directions, at the seams the writers use; no test calls a model or the network.
"""
from __future__ import annotations

import contextlib
import json

import pytest

from ouroboros import context_fit as cf, memory_floor as mf, memory_inventory as mi, memory_view as mv, places
from ouroboros.chat_chain import format_address, last_reply_position, row_address, stream_position_of
from ouroboros.chronicle_import import row_lineage
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_view_account import kept_quotes
from ouroboros.tools.chronicle import _chronicle_write, _memory_read, _signed_author
from tests import _memory_inventory_shared as shared, _memory_scale_fixture as scale
from tests._chronicle_busy import _Pauses
from tests.test_chronicle_telling import CHILD, ctx_for, read_rows, say, sha, tag, tell, whole
from tests.test_context_fit_walk_equality import _core, _env, resolver
from tests.test_memory_fallback import _Light, _consciousness, _run, light_route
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
    assert "my human's messages: 0 quoted whole, 2 named as told; open in their own words, the ordinary outcome: room 1: 1" in lines
    assert f"names that closed nothing (3), {here}: {', '.join(sorted(names[3:]))}" in lines  # one line a reason, however many names
    assert f"- {_addr(unnamed)} ({len(unnamed['text'])} chars): {unnamed['text']}" in lines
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
    # The same press in the older forms of its row: by the card's id alone (its fields are read from the card), and without a kind.
    ("no ice", {"text": "Tea\nnote: no ice", "kind": "card_input", "msg_id": f"card_input:{PRESS['card_id']}:r1"}),
    ("no ice", {"text": "no ice", "card_delivery": {"card_id": PRESS["card_id"], "request_id": "r1"}}),
    ("(file only)", {"text": "(file only)", "text_placeholder": True}),  # a file alone
    (None, {"text": "", "context_source_ref": {"kind": "event", "id": "e1"}}),  # no word at all: the host's frame
    (None, {"text": "", "type": "quiz_closed", "direction": "system", "task_id": "t9",
            "quiz": {**ASKED, "state": "closed", "closed_actor": "owner"}}),  # a card they closed without an answer
], ids=["press", "late press", "form", "old form", "older form", "file", "frame", "closed"])
def test_a_row_that_is_more_than_words_closes_only_by_name(tmp_path, words, row):
    from ouroboros.card_store import _card_path
    from ouroboros.dialogue_provenance import render_row_text

    _install(tmp_path)
    card = _card_path(tmp_path, PRESS["card_id"])
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text(json.dumps({"card_id": PRESS["card_id"], "task_id": "desk0001", "title": "Tea", "submissions": [
        {"request_id": "r1", **PRESS["submission"]}]}), encoding="utf-8")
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


def test_a_message_shown_whole_in_main_counts_as_read_in_the_project_it_opened(tmp_path):
    rooms, _rows = _install(tmp_path)
    alpha = rooms["alpha"]
    boat, mine = shared_message(tmp_path, alpha), say(tmp_path, 32, "Hull done.", room=alpha, direction="out")
    ctx, other = ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "other001")
    for reader in (ctx, other):
        read_rows(reader, alpha, mine, mine, "alpha")
    read_rows(ctx, 1, boat, boat, "main")
    call = dict(text="The boat.", room_id=str(alpha), over=[span(boat, mine, alpha)], told=tag(boat))
    unread = tell(other, **call)
    assert fact(tmp_path, unread)["ignored"] == {tag(boat)[0]: "not shown to me whole nor read"} and sha(boat) in open_in(tmp_path, alpha)
    assert ChronicleStore(tmp_path).decide(unread["node_id"], False, shared.MIND, "it read nothing of it").ok
    assert fact(tmp_path, tell(ctx, **call))["named"] == [_addr(boat)] and sha(boat) not in open_in(tmp_path, alpha)


def test_a_message_another_record_let_go_a_moment_ago_is_not_sealed_in_silence(tmp_path, monkeypatch):
    """Whether it stands open is asked for the answer alone; the claim never holds a message nobody quoted or named."""
    _install(tmp_path)
    store, ctx, other = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "other001")
    his, mine = say(tmp_path, 30, "keep the ramp clear"), say(tmp_path, 31, "A plan.", direction="out")
    for reader in (ctx, other):
        read_rows(reader, 1, his, mine)
    holder, publish = write(ctx, "page", covers=span(his, his), told=tag(his))["node_id"], ChronicleStore.publish_page

    def withdrawn_first(self, **kwargs):
        assert store.decide(holder, False, shared.MIND, "changed").ok
        return publish(self, **kwargs)

    monkeypatch.setattr(ChronicleStore, "publish_page", withdrawn_first)
    assert write(other, "page", covers=span(his, mine))["ok"]
    assert sha(his) in open_in(tmp_path) and sha(mine) not in open_in(tmp_path)


def in_a_messenger(root, minute, words, *, sender="17", **more):
    return say(root, minute, words, room=777, source="presence:telegram", place_id="p", transport={
        "provider": "telegram", "account_id": "post", "conversation_id": "c7", "identity": {"sends_as": {"id": "99", "kind": "user"}},
        "actor": {"platform_actor_id": sender, "display_name": "Sender"}}, **more)


def confirmed(monkeypatch):
    """The sender in the messenger is confirmed as my human from now on."""
    monkeypatch.setattr(places, "place_owner_accounts", lambda _root: places.OwnerAccounts({"p": (places.OwnerAccount("17", "Sender", ""),)}))


@pytest.mark.parametrize("door", ["decision", "telling"])
@pytest.mark.parametrize("offered", ["before the rule", "before its sender was confirmed"])
def test_an_offer_that_would_close_a_message_without_a_word_about_it_is_refused(tmp_path, monkeypatch, door, offered):
    _install(tmp_path)
    store, ctx, kid = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "kid00001", meta=CHILD)
    old, mine = say(tmp_path, 29, "mind the oak"), say(tmp_path, 30, "The drawings are ready.", direction="out")
    read_rows(ctx, 1, old, mine)
    page = write(ctx, "page", covers=span(old, mine), quotes=whole(old))["node_id"]
    if offered == "before the rule":
        his, room = say(tmp_path, 31, "keep the north gate shut"), 1
        offer = store.publish_telling(room_id="1", text="More.", author=_signed_author(kid, "telling")[0], rooms={"1": [sha(his)]},
                                      tellings=[{"id": page}]).record["id"]
    else:
        his, room = in_a_messenger(tmp_path, 31, "keep the north gate shut"), 777
        read(kid, call_id="page", node_id=page)
        read_rows(kid, room, his, his)
        offer = tell(kid, text="More.", over=[page, span(his, his, room)])["node_id"]
        confirmed(monkeypatch)
    read(ctx, call_id="offer", node_id=offer)
    take = dict(over=[offer], accept=[offer], reason="true")
    refused = write(ctx, "decision", target_id=offer, accepted=True, reason="true") if door == "decision" else tell(ctx, text="Seen.", **take)
    hidden = [_addr(his), *([_addr(old)] if offered == "before the rule" else [])]  # one written since keeps the page's quote itself
    assert (refused["ok"], refused["reason"], refused["untold"]) == (False, "hides_untold", hidden)
    if door == "telling":  # a name or a quote on my telling would leave with it, and I have not read the message
        assert tell(ctx, text="Seen.", told=tag(his), quotes=whole(his), **take)["reason"] == "hides_untold"
    assert sha(his) in open_in(tmp_path, room) and store.holder_of(page) is None
    # The way the refusal gives: my own telling over the same rows and records.
    read_rows(ctx, room, his, his, "his")
    done = tell(ctx, text="Seen; the gate stays shut.", over=[page, span(his, his, room)], told=tag(his))
    assert fact(tmp_path, done)["named"] == [_addr(his)] and sha(his) not in open_in(tmp_path, room)
    assert f"- kept quote (human, {_addr(old)}): {old['text']}" in block(story_of(tmp_path)[1], done["node_id"])


def test_each_offer_answers_for_itself_whoever_holds_or_quotes_the_message_meanwhile(tmp_path, monkeypatch):
    _install(tmp_path)
    store, ctx, kid = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "kid00001", meta=CHILD)
    mine, his = [say(tmp_path, 30 + n, f"plan {n}", direction="out") for n in range(2)], in_a_messenger(tmp_path, 32, "keep the north gate shut")
    read_rows(ctx, 1, *mine)
    pages = [write(ctx, "page", covers=span(row, row))["node_id"] for row in mine]
    for n, page in enumerate(pages):
        read(kid, call_id=f"p{n}", node_id=page)
    read_rows(kid, 777, his, his)
    claims = tell(kid, text="One.", over=[pages[0], span(his, his, 777)])["node_id"]  # before the sender was confirmed
    quotes = tell(kid, text="Two.", over=[pages[1]], quotes=whole(his))["node_id"]
    confirmed(monkeypatch)
    for offer in (claims, quotes):
        read(ctx, call_id=offer, node_id=offer)
    both = write(ctx, "decision", target_ids=[claims, quotes], accepted=True, reason="true")
    assert (both["ok"], both["reason"], both["untold"]) == (False, "hides_untold", [_addr(his)])
    # Another page holds the message now. It may let go before the offer is saved: what the offer lacks is asked of the offer.
    read_rows(ctx, 777, his, his, "his")
    assert write(ctx, "page", room_id="777", covers=span(his, his), quotes=whole(his))["ok"] and sha(his) not in open_in(tmp_path, 777)
    assert write(ctx, "decision", target_id=claims, accepted=True, reason="true")["reason"] == "hides_untold"
    assert write(ctx, "decision", target_id=quotes, accepted=True, reason="true")["ok"] and store.holder_of(pages[0]) is None


def test_a_sender_confirmed_while_publication_waits_keeps_their_untold_words(tmp_path, monkeypatch):
    _install(tmp_path)
    places.connect_place(tmp_path, connector="bridge", place_id="p", provider="telegram", account_id="post")
    store, ctx, kid = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "kid00001", meta=CHILD)
    mine = [say(tmp_path, 30 + n, f"plan {n}", direction="out") for n in range(2)]
    his = in_a_messenger(tmp_path, 32, "keep the north gate shut")
    read_rows(ctx, 1, *mine)
    pages = [write(ctx, "page", covers=span(row, row))["node_id"] for row in mine]
    read_rows(ctx, 777, his, his, "his")
    read_rows(kid, 777, his, his)
    offers = []
    for n, page in enumerate(pages):
        read(kid, call_id=f"page{n}", node_id=page)
        offer = tell(kid, text=f"Offer {n}.", over=[page] if n else [page, span(his, his, 777)])["node_id"]
        read(ctx, call_id=f"offer{n}", node_id=offer)
        offers.append(offer)

    def contended(sender, kind, **args):
        with monkeypatch.context() as patch, contextlib.ExitStack() as reader:
            reader.enter_context(store._index())

            def meanwhile(n):
                reader.close()
                places.edit_place(tmp_path, "p", "confirm_owner_account", author="owner", platform_actor_id=sender)
                patch.setattr(mi, "_room_entries", lambda *a, **kw: pytest.fail("read the room again after waiting"))

            pauses = _Pauses(patch, meanwhile)
            reply = write(ctx, kind, **args)
        assert len(pauses.slept) == 1
        return reply

    before = store.log_path.read_bytes()
    for kind, args in (("decision", dict(target_id=offers[0], accepted=True, reason="true")),
                       ("decision", dict(target_ids=offers, accepted=True, reason="true")),
                       ("telling", dict(over=offers, accept=offers, reason="true")),
                       ("telling", dict(over=[span(his, his, 777)])),
                       ("page", dict(room_id="777", covers=span(his, his)))):
        refused = contended("17", kind, **args)
        assert not refused["ok"] and refused["reason"] == "revision_conflict", (kind, refused)
        assert store.log_path.read_bytes() == before and sha(his) in open_in(tmp_path, 777)
        places.edit_place(tmp_path, "p", "revoke_owner_account", author="owner", platform_actor_id="17")
    # A different participant's confirmation changes the same file, but neither offer depends on it.
    assert contended("18", "decision", target_ids=offers, accepted=True, reason="true")["ok"]
    assert sha(his) not in open_in(tmp_path, 777) and [store.holder_of(page) for page in pages] == offers


@pytest.mark.parametrize("door", ["decision", "telling"])
def test_withdrawing_what_took_an_offer_leaves_its_message_in_view_or_opens_it(tmp_path, door):
    _install(tmp_path)
    store, ctx, kid = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "kid00001", meta=CHILD)
    mine, his = say(tmp_path, 30, "Ready.", direction="out"), say(tmp_path, 31, "wait until I am back")
    read_rows(ctx, 1, mine, mine)
    page = write(ctx, "page", covers=span(mine, mine))["node_id"]
    read(kid, call_id="page", node_id=page)
    read_rows(kid, 1, his, his)
    offer = tell(kid, text="The wait.", over=[page, span(his, his)], quotes=whole(his))["node_id"]
    read(ctx, call_id="offer", node_id=offer)
    if door == "telling":
        top = tell(ctx, text="Taken.", over=[offer], accept=[offer], reason="true")["node_id"]
        assert store.decide(top, False, shared.MIND, "said better soon").ok
    else:
        assert write(ctx, "decision", target_id=offer, accepted=True, reason="true")["ok"]
    assert sha(his) not in open_in(tmp_path) and his["text"] in block(story_of(tmp_path)[1], offer)
    assert store.decide(offer, False, shared.MIND, "not so").ok and sha(his) in open_in(tmp_path)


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


def test_a_telling_that_takes_nothing_says_so_and_names_what_holds_the_rest(tmp_path):
    """A telling took a stretch and left a message of my human's open in it. The same stretch told once more has nothing
    left to take and stands beside that message alone. Whether it tells a new matter or the told one again is mine to
    judge, so it is written; its receipt says that it takes the place of nothing and names the telling over the rest."""
    _install(tmp_path)
    rows = [say(tmp_path, 30, "the hull is on the stocks", direction="out", task_id="boat0001", root_task_id="boat0001"),
            say(tmp_path, 31, "paint it red"), say(tmp_path, 32, "painted", direction="out", task_id="boat0001",
                                                   root_task_id="boat0001")]
    ctx, over = ctx_for(tmp_path, "close001"), [span(rows[0], rows[2])]
    read_rows(ctx, 1, rows[0], rows[2])
    first, again = tell(ctx, text="The hull is painted.", over=over), tell(ctx, text="The hull, told once more.", over=over)
    assert (first["rows"], again["rows"]) == (2, 0) and sha(rows[1]) in open_in(tmp_path)
    assert "it takes the place of nothing" not in first["effect"]
    said = again["effect"].split("\n")
    assert said[0].endswith("; 0 records by room: none; it takes the place of nothing")
    assert f"2 rows of room 1 under 1 record: {first['node_id']}; every run of them: " in said[1]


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
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, boat, mine)
    refused = tell(kid, text="Done.", told=[_addr(boat)])  # nor does a helper's name: no empty draft is left behind
    assert not refused["ok"] and refused["ignored"] == {_addr(boat): "a helper names none"}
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

def test_the_answer_lists_what_stays_open_newest_first_within_a_quarter_of_its_size(tmp_path):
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
    assert 9 < len(listed) < 120 and sum(map(len, listed[:-1])) < tool_result_limit("chronicle_write") // 4
    assert f"- and {120 - len(listed)} older" in lines
    [form] = [line for line in lines if "chronicle_write(kind='telling'" in line]
    assert "told=['row:…']" in form and form.count("row:") == 1  # a placeholder, never a message to close by copying
    # A telling that leaves nothing open lists nothing and offers no form.
    mine = say(tmp_path, 59, "Good night.", direction="out")
    read_rows(ctx, 1, mine, mine, "mine")
    done = tell(ctx, text="And good night.", over=[span(mine, mine)])["effect"]
    assert "my human's messages" not in done and "kind='telling', text=" not in done


def test_the_answer_names_only_messages_this_write_left_open(tmp_path):
    _install(tmp_path)
    first, unread, last = (say(tmp_path, 30 + n, words) for n, words in enumerate(("the first wish", "not shown to it", "the last wish")))
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, first, first, "a")
    read_rows(kid, 1, last, last, "b")
    call = dict(text="Two wishes.", over=[span(first, first), span(last, last)])
    said, again = tell(kid, **call)["effect"], tell(kid, **call)["effect"]
    assert [line.split(" ")[1] for line in said.split("\n") if line.startswith("- row:")] == [_addr(last), _addr(first)]
    where = "open in their own words, the ordinary outcome: room 1: 2"
    assert where in said and f"{where}, {_addr(first)} to {_addr(last)}" in again  # repeated: the record's own fact
    assert not any(unread["text"] in text or "told=['row:" in text for text in (said, again))
    assert "the integrating mind tells these; a helper's draft names none" in said.split("\n")  # no act it cannot do is offered to it


def test_taking_a_draft_does_not_call_open_what_was_open_when_it_was_written(tmp_path):
    _install(tmp_path)
    his, mine = say(tmp_path, 30, "a wish"), say(tmp_path, 31, "an answer", direction="out")
    kid, parent = ctx_for(tmp_path, "kid00001", meta=CHILD), ctx_for(tmp_path, "root0001")
    read_rows(kid, 1, his, mine)
    draft = tell(kid, text="A part.", over=[span(his, mine)])["node_id"]
    read_rows(parent, 1, his, his)
    assert tell(parent, text="The wish is met.", told=[_addr(his)])["ok"]
    said = write(parent, "decision", target_id=draft, accepted=True, reason="true")["effect"]
    assert "my human's messages" not in said
    assert f"open in their own words, the ordinary outcome: room 1: 1, {_addr(his)} to {_addr(his)}" in read(parent, call_id="d", node_id=draft)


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
    assert kept_line(full2) in block(text, third) and full["text"] not in text and len(fact(tmp_path, {"node_id": third})["kept"]) == 1
    read(ctx, call_id="t", node_id=third)
    fourth = tell(ctx, text="And once more.", over=[third])["node_id"]  # what the third told does not come back through it
    text = story_of(tmp_path)[1]
    assert kept_line(full2) in block(text, fourth) and full["text"] not in text


def test_a_part_of_a_message_that_still_stands_is_no_loss(tmp_path):
    _install(tmp_path)
    his, mine = say(tmp_path, 30, "the blue one, if there is any"), say(tmp_path, 31, "Looking.", direction="out")
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, his, mine)
    page = write(ctx, "page", covers=span(his, mine), quotes=[{"address": _addr(his), "text": "the blue one", "speaker": "human"}])
    read(ctx, call_id="p", node_id=page["node_id"])
    told = tell(ctx, text="The search.", over=[page["node_id"]])
    assert told["ok"] and fact(tmp_path, told) == {} and sha(his) in open_in(tmp_path)


@pytest.mark.parametrize("then", ["the same account again", "another account", "a part, and the account hidden"])
def test_a_whole_quote_outlives_every_later_choice_of_what_stands_over_its_page(tmp_path, then):
    _install(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001")
    page, full, _part = quoted_page(tmp_path, ctx, 0)

    def show(account, *replaces, shown=True):
        assert write(ctx, "selection", target_id=account, replaces=list(replaces), reason="told once", shown=shown)["ok"]

    top = first = write(ctx, "account", sources=[page])["node_id"]
    show(first, page)
    if then == "the same account again":
        show(first, page)
    elif then == "another account":
        top = write(ctx, "account", text="Told anew.", sources=[page])["node_id"]
        show(top, page)
        show(first, shown=False)
    else:
        top = write(ctx, "part", member_ids=[page], expected_sequence=store.room_head("1"))["node_id"]
        show(first, shown=False)
    assert kept_line(full) in block(story_of(tmp_path)[1], top)


@pytest.mark.parametrize("door", ["decision", "telling", "in the same instant"])
def test_a_telling_over_an_account_chosen_anew_keeps_what_the_account_kept_since(tmp_path, monkeypatch, door):
    _install(tmp_path)
    ctx, kid = ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "kid00001", meta=CHILD)
    (one, first, _part), (two, second, _part2) = quoted_page(tmp_path, ctx, 0), quoted_page(tmp_path, ctx, 1)
    account = write(ctx, "account", sources=[one, two])["node_id"]
    assert write(ctx, "selection", target_id=account, replaces=[one], reason="told once")["ok"]
    for reader in (ctx, kid):
        read(reader, call_id="account", node_id=account)

    def chosen_anew():
        assert write(ctx, "selection", target_id=account, replaces=[one, two], reason="one page more")["ok"]

    if door == "in the same instant":  # another work chooses while this telling is on its way into the store
        publish = ChronicleStore.publish_telling
        monkeypatch.setattr(ChronicleStore, "publish_telling", lambda self, **kwargs: (chosen_anew(), publish(self, **kwargs))[1])
        top = tell(ctx, text="Both pages.", over=[account])["node_id"]
    else:
        top = tell(kid, text="The account, told again.", over=[account])["node_id"]  # an offer, taken after the new choice
        chosen_anew()
        read(ctx, call_id="offer", node_id=top)
        if door == "decision":
            assert write(ctx, "decision", target_id=top, accepted=True, reason="true")["ok"]
        else:
            top = tell(ctx, text="Both pages.", over=[top], accept=[top], reason="true")["node_id"]
    assert all(block(story_of(tmp_path)[1], top).count(kept_line(row)) == 1 for row in (first, second))
    if door != "telling":  # what the telling itself names or quotes again does not come back through the account
        assert ChronicleStore(tmp_path).decide(top, False, shared.MIND, "told anew").ok
        read(ctx, call_id="again", node_id=account)
        assert tell(ctx, text="Mondays are settled.", over=[account], told=tag(first), quotes=whole(second))["ok"]
        text = story_of(tmp_path)[1]
        assert first["text"] not in text and text.count(second["text"]) == 1


@pytest.mark.parametrize("taken", ["by a decision", "in a telling", "an account over a page"])
def test_a_quote_taken_before_its_sender_was_confirmed_is_carried_by_whose_the_message_is_now(tmp_path, monkeypatch, taken):
    """The connector writes from the sender's own account, so until it is confirmed the message reads as mine."""
    from ouroboros.chronicle_import import row_lineage
    from ouroboros.dialogue_provenance import row_author

    _install(tmp_path)
    ctx, kid = ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "kid00001", meta=CHILD)
    mine = say(tmp_path, 30, "Ready.", direction="out")
    read_rows(ctx, 1, mine, mine)
    page = write(ctx, "page", covers=span(mine, mine))["node_id"]
    his = say(tmp_path, 31, "keep both copies", room=777, source="presence:chat", place_id="p", transport={
        "provider": "chat", "account_id": "post", "conversation_id": "c7", "message": {"id": "m1"},
        "actor": {"platform_actor_id": "17", "display_name": "Sender", "kind": "user"},
        "identity": {"sends_as": {"id": "17", "kind": "user", "label": "Sender"}}})
    speaker = row_author(his, **row_lineage(tmp_path))["kind"]
    quotes = [{**whole(his)[0], "speaker": speaker}]
    read(kid, call_id="page", node_id=page)
    read_rows(kid, 777, his, his)
    if taken == "an account over a page":
        lower = write(ctx, "account", sources=[page], quotes=quotes)["node_id"]
    else:
        lower = tell(kid, text="The copies.", over=[page, span(his, his, 777)], quotes=quotes)["node_id"]
    confirmed(monkeypatch)
    assert (speaker, row_author(his, **row_lineage(tmp_path))["kind"]) == ("ouroboros", "human")
    read(ctx, call_id="lower", node_id=lower)
    if taken == "by a decision":
        assert write(ctx, "decision", target_id=lower, accepted=True, reason="true")["ok"]
    elif taken == "in a telling":
        lower = tell(ctx, text="Taken.", over=[lower], accept=[lower], reason="true")["node_id"]
    else:
        read_rows(ctx, 777, his, his, "his")
        sealed = write(ctx, "page", room_id="777", covers=span(his, his), quotes=whole(his))["node_id"]
        assert write(ctx, "selection", target_id=lower, replaces=[sealed], reason="told once")["ok"]
    assert sha(his) not in open_in(tmp_path, 777)
    read(ctx, call_id="again", node_id=lower)
    top = tell(ctx, text="The month.", over=[lower])["node_id"]
    assert kept_line(his) in block(story_of(tmp_path)[1], top)


def test_a_quote_of_a_row_that_is_gone_is_a_loss_only_where_it_was_my_humans(tmp_path, monkeypatch):
    from ouroboros import chat_chain

    _install(tmp_path)
    ctx, his, mine = ctx_for(tmp_path, "close001"), say(tmp_path, 30, "is the hull dry?"), say(tmp_path, 31, "It is dry.", direction="out")
    read_rows(ctx, 1, his, mine)
    page = write(ctx, "page", covers=span(his, mine), quotes=[*whole(his), {**whole(mine)[0], "speaker": "ouroboros"}])["node_id"]
    read(ctx, call_id="page", node_id=page)
    found, gone = chat_chain.resolve_row, {_addr(his), _addr(mine)}
    monkeypatch.setattr(chat_chain, "resolve_row", lambda root, address, **kwargs: (
        (None, {"status": "row_missing"}) if chat_chain.address_text(address) in gone else found(root, address, **kwargs)))
    assert fact(tmp_path, tell(ctx, text="The hull.", over=[page])) == {"partial": [_addr(his)]}  # no row to ask: the label speaks


@pytest.mark.parametrize("then,spelled", [("a part", {}), ("another account", {}), ("a part", {"address": " {address} "}),
                                          ("a part", {"text": "never on a *Monday*, 0"})], ids=["part", "account", "address", "emphasis"])
def test_a_quote_an_account_from_before_the_rule_shows_itself_is_carried_on(tmp_path, then, spelled):
    """Page and account both hold the message whole. What the old account only hid stays hidden (the test below)."""
    _install(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001")
    page, full, _part = quoted_page(tmp_path, ctx, 0)
    quote = {**whole(full)[0], **{key: value.format(address=_addr(full)) for key, value in spelled.items()}}  # the same row all the same
    old = write(ctx, "account", sources=[page], quotes=[quote])["node_id"]
    assert store.select_account(old, replaces=[page], author=shared.MIND, reason="before the rule").ok
    if then == "a part":
        top = write(ctx, "part", member_ids=[page], expected_sequence=store.room_head("1"))["node_id"]
    else:
        top = write(ctx, "account", text="Told anew.", sources=[page])["node_id"]
        assert write(ctx, "selection", target_id=top, replaces=[page], reason="told anew")["ok"]
    assert write(ctx, "selection", target_id=old, replaces=[], reason="done with it", shown=False)["ok"]
    assert kept_line(full) in block(story_of(tmp_path)[1], top)


@pytest.mark.parametrize("then", ["the same account again", "a part"])
@pytest.mark.parametrize("showed", ["an excerpt", "no quote"])
def test_what_an_account_did_not_show_whole_stays_hidden_at_every_later_choice(tmp_path, showed, then):
    """The other side: an excerpt on the account is no proof its message was in view, nor is an empty list of kept quotes."""
    _install(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001")
    page, full, _part = quoted_page(tmp_path, ctx, 0)
    quotes = [{**whole(full)[0], "text": "never on a Monday"}] if showed == "an excerpt" else []
    account = write(ctx, "account", sources=[page], quotes=quotes)["node_id"]
    assert store.select_account(account, replaces=[page], author=shared.MIND, reason="before the rule").ok
    for _time in range(2):
        if then == "a part":
            page = write(ctx, "part", member_ids=[page], expected_sequence=store.room_head("1"))["node_id"]
        else:
            assert write(ctx, "selection", target_id=account, replaces=[page], reason="again")["ok"]
        assert full["text"] not in story_of(tmp_path)[1]
    assert write(ctx, "selection", target_id=account, replaces=[], reason="done with it", shown=False)["ok"]
    assert (full["text"] in story_of(tmp_path)[1]) is (then == "the same account again")  # its page stands in view again itself


def moved_answer(root, alpha, words):
    """A card my human answered in words in Main, whose work then became Project alpha's: it stands in alpha alone."""
    from ouroboros.owner_quiz import quiz_answer_frame
    from ouroboros.projects_registry import bind_task_to_project

    quiz = {**ASKED, "options": ["Now", "Later"], "comment": words, "answered_at": "2026-09-05T10:30:00+00:00"}
    row = say(root, 30, quiz_answer_frame(quiz, None, words, asker="desk0001"), direction="system", type="quiz_answer",
              task_id="desk0001", quiz=quiz, source="owner_quiz_answer", client_message_id="quiz_answer:desk0001:q7")
    bind_task_to_project(root, "desk0001", "alpha", origin={"absent": "mid_task_no_origin"})
    assert sha(row) in open_in(root, alpha) and sha(row) not in open_in(root)
    return row


@pytest.mark.parametrize("where", ["moved to a project", "stands in main too", "in an offer taken with it"])
def test_a_whole_quote_is_kept_wherever_its_message_still_looks_open(tmp_path, where):
    rooms, _rows = _install(tmp_path)
    alpha, ctx, words = rooms["alpha"], ctx_for(tmp_path, "close001"), "wait until I am back"
    if where == "in an offer taken with it":
        kid, mine = ctx_for(tmp_path, "kid00001", meta=CHILD), say(tmp_path, 29, "Ready.", direction="out")
        read_rows(ctx, 1, mine, mine)
        page, his = write(ctx, "page", covers=span(mine, mine))["node_id"], say(tmp_path, 30, words)
        read(kid, call_id="page", node_id=page)
        read_rows(kid, 1, his, his)
        lower = tell(kid, text="The wait.", over=[page, span(his, his)], quotes=whole(his))["node_id"]
        assert sha(his) in open_in(tmp_path)  # an offer takes nothing until I accept it
        taking = {"accept": [lower], "reason": "true"}
    else:
        his, taking = moved_answer(tmp_path, alpha, words) if where == "moved to a project" else shared_message(tmp_path, alpha), {}
        words = words if where == "moved to a project" else his["text"]
        read_rows(ctx, alpha, his, his)
        lower = write(ctx, "page", room_id=str(alpha), covers=span(his, his), quotes=[{**whole(his)[0], "text": words}])["node_id"]
        assert sha(his) not in open_in(tmp_path, alpha)
    read(ctx, call_id="lower", node_id=lower)
    top = tell(ctx, text="All of it.", over=[lower], **taking)["node_id"]
    asked = "; to my question «Publish it?»" if where == "moved to a project" else ""  # an answer on a card says to what
    assert f"- kept quote (human, {_addr(his)}{asked}): {words}" in block(story_of(tmp_path)[1], top)


@pytest.mark.parametrize("stands", [True, False])
def test_a_partial_quote_is_named_as_a_loss_only_where_its_message_stands_nowhere(tmp_path, stands):
    rooms, _rows = _install(tmp_path)
    alpha, ctx = rooms["alpha"], ctx_for(tmp_path, "close001")
    his, mine = moved_answer(tmp_path, alpha, "wait until I am back"), say(tmp_path, 31, "Waiting.", room=alpha, direction="out")
    read_rows(ctx, alpha, his, mine)
    page = write(ctx, "page", room_id=str(alpha), covers=span(his, mine), quotes=[{**whole(his)[0], "text": "until I am back"}])["node_id"]
    if not stands:
        assert tell(ctx, text="They are back.", told=[_addr(his)])["ok"]
    assert (sha(his) in open_in(tmp_path, alpha)) is stands
    read(ctx, call_id="p", node_id=page)
    assert fact(tmp_path, tell(ctx, text="A wait.", over=[page])) == ({} if stands else {"partial": [_addr(his)]})


def test_a_quote_whose_address_is_an_object_takes_nothing_from_the_view(tmp_path):
    """Light's reply may carry the address as an object; the store verifies and keeps it as it came."""
    from ouroboros.chat_chain import row_address
    from ouroboros.tools.chronicle import publish_covered_page

    _install(tmp_path)
    ctx, his, mine = ctx_for(tmp_path, "close001"), say(tmp_path, 30, "is the hull dry?"), say(tmp_path, 31, "It is dry.", direction="out")
    quotes = [{"address": row_address(row), "text": row["text"], "speaker": speaker} for row, speaker in ((his, "human"), (mine, "ouroboros"))]
    page = publish_covered_page(tmp_path, ChronicleStore(tmp_path), shared.MIND, "1", "The hull.", span(his, mine), quotes=quotes)[0].record["id"]
    assert his["text"] in block(story_of(tmp_path)[1], page) and his["text"] in read(ctx, call_id="page", node_id=page)
    top = tell(ctx, text="The yard.", over=[page])["node_id"]
    assert his["text"] in block(story_of(tmp_path)[1], top) and mine["text"] not in block(story_of(tmp_path)[1], top)
    read(ctx, call_id="top", node_id=top)
    assert fact(tmp_path, tell(ctx, text="It is afloat.", over=[top], told=[_addr(his)]))["named"] == [_addr(his)]


def test_the_reason_for_a_name_that_is_told_already_gives_the_record_its_quote_stands_on(tmp_path):
    _install(tmp_path)
    ctx = ctx_for(tmp_path, "close001")
    page, full, _part = quoted_page(tmp_path, ctx, 0)
    top = tell(ctx, text="Over the page.", over=[page])["node_id"]
    refused = tell(ctx, text="Mondays are settled.", told=[_addr(full)])
    assert refused["ignored"] == {_addr(full): f"told already; if its quote still stands on {top}, a telling over that record names it"}
    read(ctx, call_id="top", node_id=top)
    settled = tell(ctx, text="Mondays are settled.", over=[top], told=[_addr(full)])
    assert fact(tmp_path, settled)["named"] == [_addr(full)] and full["text"] not in story_of(tmp_path)[1]


def test_nothing_closed_before_the_rule_comes_back_through_a_record_without_it(tmp_path):
    _install(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path, "close001")
    page, full, _part = quoted_page(tmp_path, ctx, 0)
    old = store.publish_telling(room_id="1", text="Written before the rule.", author=shared.MIND, tellings=[{"id": page}]).record["id"]
    read(ctx, call_id="old", node_id=old)
    new = tell(ctx, text="Over the old one.", over=[old])
    assert new["ok"] and fact(tmp_path, new) == {} and full["text"] not in story_of(tmp_path)[1]
    # Nor does an account shown again bring back what its choice before the rule hid.
    second, hidden, _part = quoted_page(tmp_path, ctx, 1)
    account = write(ctx, "account", sources=[second])["node_id"]
    assert store.select_account(account, replaces=[second], author=shared.MIND, reason="before the rule").ok
    assert write(ctx, "selection", target_id=account, replaces=[second], reason="again")["ok"]
    assert hidden["text"] not in story_of(tmp_path)[1]
    # A quote kept from a record the journal lost, or an account it lost, is not drawn, and the start is built all the same.
    assert kept_quotes(store, {"kind": "telling", "metadata": {"told": {"kept": [["lost", 0], [page, 9]]}},
                               "over": {"tellings": [{"id": "lost", "kind": "account"}]}}) == []


# --- what a start asks for -------------------------------------------------------------------------------------------

def test_a_room_of_their_words_alone_owes_no_page(tmp_path):
    from ouroboros import memory_view_conversation_forms as forms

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


def start(root, task, window=80_000):
    """The next start of this room on a small window: my human's open rows, those of them it shortens, its facts."""
    snapshot = _view(root, task)[0]
    core = _core(root, connections=2000, snap=snapshot)
    plan = cf.build_context_fit_plan(_env(core), core, task, preferred_mode="nano", tool_schemas=scale.tools(),
                                     route_resolver=resolver(window))
    facts = plan.projection(plan.initial_mode).memory_facts
    return ([row for row in snapshot.room["lane1"] if row["owner_side"]],
            set(dict(mf.kept_level(snapshot, facts).addressed).get("F7", ())), facts)


@pytest.mark.parametrize("by", ["my telling", "a page of Light"])
def test_a_room_whose_replies_are_all_told_still_starts_on_a_small_window(tmp_path, monkeypatch, by):
    """The window's last cut may not shorten what came after my last reply. A told reply is still my last one, else every
    message that stands counts as newer, nothing is left to shorten and the next turn never begins."""
    shared.import_all(tmp_path)
    ChronicleStore(tmp_path).ensure_activated()
    rows = [shared.msg(f"2026-10-01T{8 + n // 4:02d}:{n % 4 * 15:02d}:{at}+00:00", words, **more) for n in range(40)
            for at, words, more in (("00", scale.text(f"Request {n}: ", 500), {"client_message_id": f"c{n}"}),
                                    ("40", f"I checked order {n}.", {"direction": "out", "task_id": f"item{n:04d}"}))]
    shared.append(tmp_path / "logs" / "chat.jsonl", *rows)
    his, short, facts = start(tmp_path, MAIN_TASK)
    assert len(his) == 40 and short and not any(row["immune"] for row in his)
    if by == "my telling":
        ctx = ctx_for(tmp_path, "close001")
        read_rows(ctx, 1, rows[0], rows[-1])
        assert write(ctx, "telling", over=[span(rows[0], rows[-1])])["ok"]
    else:
        light_route(monkeypatch).window = 80_000
        _consciousness(monkeypatch, False)
        run = _run(tmp_path, _Light(json.dumps({"text": "I checked the orders.", "quotes": []})), trace={mi.VIEW_TRACE_KEY: facts})
        assert run.record_id, run
    assert open_in(tmp_path) == {sha(row) for row in rows if row["direction"] == "in"}
    news, more = (shared.msg(f"2026-10-02T08:0{n}:00+00:00", words, client_message_id=f"today{n}")
                  for n, words in enumerate(("Any news?", "Of the last one above all.")))
    shared.append(tmp_path / "logs" / "chat.jsonl", news, more)
    his, short, _facts = start(tmp_path, {**MAIN_TASK, "origin_message_ref": row_address(news)})
    assert len(his) == 42 and [row["address"] for row in his if row["immune"]] == [_addr(news), _addr(more)]
    assert short and not short & {_addr(news), _addr(more)}


def test_only_a_reply_of_my_own_in_this_room_is_my_last_one_whether_open_or_told(tmp_path, monkeypatch):
    elsewhere = _install(tmp_path)[0]["alpha"]
    confirmed(monkeypatch)
    answered, mine = say(tmp_path, 30, "Which hall?"), say(tmp_path, 31, "The north one.", direction="out")
    waits = say(tmp_path, 32, "And from what time?")
    kid = say(tmp_path, 33, "The hall opens at nine.", direction="out", task_id="kid00001", subagent_task_id="kid00001",
              parent_task_id="close001", delegation_role="subagent")
    say(tmp_path, 34, "On my way.", direction="out", room=elsewhere)
    gate = in_a_messenger(tmp_path, 35, "The gate is open.", direction="out")
    in_a_messenger(tmp_path, 36, "Written from the account I send as, by no work of mine.", sender="99")

    def newer():
        return {row["address"] for row in _view(tmp_path, MAIN_TASK)[0].room["lane1"]
                if row["immune"]} & {_addr(answered), _addr(waits)}
    assert newer() == {_addr(waits)}
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, answered, kid)
    told = write(ctx, "telling", over=[span(answered, kid)])
    assert told["ok"] and {sha(answered), sha(waits)} <= open_in(tmp_path) and not {sha(mine), sha(kid)} & open_in(tmp_path)
    assert newer() == {_addr(waits)}  # the reply I told answered the first; a helper's report and other rooms do not count
    assert [last_reply_position(tmp_path, room, row_lineage(tmp_path)) for room in ("1", "777")] == [
        stream_position_of(tmp_path, row_address(row)) for row in (mine, gate)]  # nor what my account sent without me


@pytest.mark.parametrize("after", [0, 3, 11])  # in the last stretch the search reads, the one before it, the first of all
def test_my_last_reply_is_found_however_far_back_it_lies(tmp_path, after):
    _install(tmp_path)
    mine = say(tmp_path, 30, "The north one.", direction="out")
    for n in range(after):
        say(tmp_path, 31 + n, f"{n} " + "And one more thing. " * 25_000)
    assert last_reply_position(tmp_path, "1", row_lineage(tmp_path)) == stream_position_of(tmp_path, row_address(mine))
