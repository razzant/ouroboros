"""The memory view of a journal that holds tellings, at the view's own seams.

Every journal here is written through the store and ``chronicle_write(kind='telling')`` with a real reading record
(the helpers of ``tests/test_chronicle_telling.py``), then captured and rendered as a focus would get it. Each
behaviour is asserted in both directions: what the telling changes, and what it leaves exactly as it was. The
bytes of a journal without a telling are pinned whole in ``tests/test_memory_view_day0.py``.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import memory_view as mv, memory_view_telling as tellings
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_sealing import in_view_over
from ouroboros.tools.chronicle import _chronicle_write, _memory_read
from tests import _memory_inventory_shared as shared
from tests.test_chronicle_telling import ctx_for, mind_page, read_rows, say, tag, tell
from tests.test_memory_view_room import MAIN_TASK, _addr, _install, _section, _view


def story_of(root, task=MAIN_TASK, **spec):
    snapshot, room = _view(root, task, **spec)
    return snapshot, mv.render_story(snapshot), room


def span(first, last, room=None):
    return {**({"room_id": str(room)} if room is not None else {}), "from": _addr(first), "to": _addr(last)}


def _bounds(text, ident):
    """``(lines, start, end)`` of one story record's block: its heading, with the blank line before it, up to the
    blank line before the next heading or the story's status line."""
    lines = text.split("\n")
    start = next(n for n, line in enumerate(lines) if line.startswith("### ") and line.endswith(f" {ident}"))
    end = next((n for n in range(start + 1, len(lines)) if lines[n].startswith(("### ", "Pages sealed by me"))), len(lines) + 1)
    return lines, start - 1, end - 1


def block(text, ident):
    lines, start, end = _bounds(text, ident)
    return "\n".join(lines[start:end])


def without(text, ident):
    lines, start, end = _bounds(text, ident)
    return "\n".join(lines[:start] + lines[end:])


def entry_of(snapshot, ident):
    return next(entry for entry in snapshot.story if entry["id"] == ident)


def test_a_telling_stands_whole_in_my_story_where_it_was_written_and_the_old_records_keep_their_places(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}", direction="in" if n % 2 == 0 else "out") for n in range(8)]
    first = mind_page(tmp_path, 1, rows[0], rows[1], "The first page.")
    second = mind_page(tmp_path, 1, rows[2], rows[3], "The second page.")
    part = store.publish_part(room_id="1", text="A part over the first page.", member_ids=[first], author=shared.MIND,
                              expected_sequence=store.room_head("1")).record["id"]
    old, before, _room = story_of(tmp_path)
    assert tellings.ORDER_LINE not in before and "tellings" not in old.legacy_blocks  # a story without one says nothing
    counts = next(line for line in before.split("\n") if line.startswith("Pages sealed by me: "))
    assert counts.endswith("; parts: 1.") and "tellings" not in counts
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, rows[4], rows[5])
    words = "The matter as it stands.\n\nIts second paragraph, kept whole: nothing of it is a lead or an address."
    told = tell(ctx, text=words, over=[span(rows[4], rows[5])], told=tag(rows[4]))["node_id"]
    snapshot, text, _room = story_of(tmp_path)
    entry = entry_of(snapshot, told)
    assert (entry["kind"], entry["scope"], entry["text"]) == ("telling", "conversation", words)
    assert entry["holds"] == {"rows": 2, "notes": 0, "rooms": 1, "records": 0} and snapshot.legacy_blocks["tellings"] == 1
    drawn = block(text, told)
    assert drawn.split("\n")[1] == f"### {entry['label']} · {entry['period']} · telling {told}"
    assert entry["label"] == snapshot.room["label"] != tellings.ACROSS_LABEL  # within one conversation: its home room's
    assert mv._indented(words) in drawn and mv._minute(rows[4]["ts"]) in entry["period"] and mv._minute(rows[5]["ts"]) in entry["period"]
    assert (f"- stands in place of 2 rows of 1 room; each with its reader, one read below: memory_read(members=true, node_id='{told}')"
            in drawn.split("\n"))
    # The story's opening lines are the same bytes, and one line about tellings follows them from the first one on.
    assert text.split("\n")[:4] == ["## My story", "", mv._STORY_INTRO, tellings.ORDER_LINE]
    # The line that counts my pages and parts counts my tellings from the first one on, in its own style.
    assert counts[:-1] + "; tellings: 1." in text.split("\n") and counts not in text.split("\n")
    # Nothing else moved: without the telling's block, that line and that count the story is the one from before.
    assert without(text, told).replace("\n" + tellings.ORDER_LINE, "").replace("; tellings: 1.", ".") == before
    # It stands in the trailing zone by the order of writing: after the page sealed before it, before the one after;
    # the part, a settled retelling, keeps the lead.
    later = mind_page(tmp_path, 1, rows[6], rows[7], "A page sealed after the telling.")
    snapshot, text, _room = story_of(tmp_path)
    assert [e["id"] for e in snapshot.story if e["kind"] != "legacy"] == [part, second, told, later]
    assert text.index(f"part {part}") < text.index(f"page {second}") < text.index(f"telling {told}") < text.index(f"page {later}")


def test_a_telling_over_several_rooms_and_records_names_how_much_it_stands_in_place_of(tmp_path):
    rooms, _rows = _install(tmp_path)
    alpha = rooms["alpha"]
    main = [say(tmp_path, 30 + n, f"word {n}") for n in range(3)]
    a = [say(tmp_path, 40 + n, f"alpha {n}", room=alpha) for n in range(2)]
    page = mind_page(tmp_path, 1, main[0], main[0], "Main's page.")
    ctx = ctx_for(tmp_path, "wide0001")
    read_rows(ctx, 1, main[1], main[2], "r1")
    read_rows(ctx, alpha, a[0], a[1], "ra")
    told = tell(ctx, text="Main and alpha, told once.", over=[page, span(main[1], main[2]), span(a[0], a[1], alpha)],
                told=tag(main[1], main[2], *a))
    assert told["ok"] and told["left"]["unread"] == [{"id": page, "kind": "page", "reader": f"memory_read(node_id='{page}')"}]
    snapshot, text, _room = story_of(tmp_path)
    entry = entry_of(snapshot, told["node_id"])
    assert entry["scope"] == "across" and entry["holds"] == {"rows": 4, "notes": 0, "rooms": 2, "records": 0}
    assert "- stands in place of 4 rows of 2 rooms; each with its reader" in block(text, told["node_id"])
    # Across conversations it is no one room's: it is headed in its own name, as an account across rooms is.
    assert entry["label"] == tellings.ACROSS_LABEL == "My telling across rooms"
    assert block(text, told["node_id"]).split("\n")[1] == f"### My telling across rooms · {entry['period']} · telling {told['node_id']}"
    assert snapshot.room["label"] not in block(text, told["node_id"]).split("\n")[1]
    # Its period is the union of what it stands over: from Main's first taken row to alpha's last.
    assert mv._minute(main[1]["ts"]) in entry["period"] and mv._minute(a[1]["ts"]) in entry["period"]
    assert block(text, page)  # the page it did not read was left: it still stands at the top


# --- what a telling holds leaves the common view and stays one read below -------------------------------------

def test_a_tellings_line_says_how_many_of_its_rows_it_took_through_a_finished_works_gist(tmp_path):
    """Rows taken through the gist of their finished work were not rows read: the receipt says so to the writer, and
    the telling's line in my story says so to every later start, as a count. A telling that read its rows says
    nothing more than before."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    scope = {"conversations": ["main"]}
    through = store.publish_telling(room_id="1", text="What the count found.", author=shared.MIND, scope=scope,
                                    rooms={"1": ["row-a", "row-b", "row-c"]},
                                    through_gist={"count": 2, "task_ids": ["done0001"]}).record["id"]
    read = store.publish_telling(room_id="1", text="What I read myself.", author=shared.MIND, scope=scope,
                                 rooms={"1": ["row-d"]}).record["id"]
    snapshot, text, _room = story_of(tmp_path)
    assert (f"- stands in place of 3 rows of 1 room; 2 of the rows through the gist of their finished work; each with "
            f"its reader, one read below: memory_read(members=true, node_id='{through}')") in block(text, through).split("\n")
    assert entry_of(snapshot, through)["holds"] == {"rows": 3, "notes": 0, "rooms": 1, "records": 0, "through_gist": 2}
    assert (f"- stands in place of 1 row of 1 room; each with its reader, one read below: "
            f"memory_read(members=true, node_id='{read}')") in block(text, read).split("\n")
    assert entry_of(snapshot, read)["holds"] == {"rows": 1, "notes": 0, "rooms": 1, "records": 0}


def tops(snapshot):
    return [entry["id"] for entry in snapshot.story if entry["kind"] != "legacy" and not entry.get("told_by")]


def test_a_continuing_close_takes_its_page_and_rows_out_of_the_view_and_the_top_count_stays(tmp_path):
    """Stage B's first worked example, rendered: a close continues a told matter. The page it stands over leaves
    the top and its room's page, the rows it took leave the open conversation, and what it did not take stays."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"spoken word {n}", direction="in" if n % 2 == 0 else "out") for n in range(6)]
    quote = {"address": _addr(rows[0]), "text": "spoken word 0", "speaker": "human"}
    earlier = store.get(mind_page(tmp_path, 1, rows[0], rows[1], "An earlier telling of the matter."))["id"]
    kept = mind_page(tmp_path, 1, rows[2], rows[2], "Another page, which nothing retells.")
    assert store.correct(earlier, "With a correction of mine.", shared.MIND).ok
    before, story_before, room_before = story_of(tmp_path)
    assert earlier in tops(before) and "spoken word 4" in room_before and "### Records of this room" not in room_before
    ctx = ctx_for(tmp_path, "close001")
    from tests.test_memory_reading_follows_delivery import read

    read(ctx, call_id="n1", node_id=earlier)
    read_rows(ctx, 1, rows[3], rows[4])
    told = tell(ctx, text="The matter as it stands now.", over=[earlier, {"to": _addr(rows[5])}], quotes=[quote],
                told=tag(rows[4]))
    facts = told["through_gist"]["host_facts"]["count"]  # the host's facts of the room's ended works go beside the words
    assert told["ok"] and told["records"] == 1 and told["rows"] == 2 + facts
    snapshot, text, room = story_of(tmp_path)
    ident = told["node_id"]
    # The story: the telling stands where the page stood at the top, the page is one read below, the other page stays.
    assert len(tops(snapshot)) == len(tops(before)) and earlier not in tops(snapshot) and {ident, kept} <= set(tops(snapshot))
    assert entry_of(snapshot, earlier)["told_by"] == ident and "told_by" not in entry_of(snapshot, kept)
    assert f" {earlier}\n" not in text and "An earlier telling of the matter." not in text  # not drawn at the top
    assert block(text, kept) == block(story_before, kept)  # what nothing retells keeps its bytes
    assert (f"- stands in place of {2 + facts} rows of 1 room and 1 record; {facts} of the rows the host's facts of finished "
            f"work; each with its reader, one read below: memory_read(members=true, node_id='{ident}')") in block(text, ident)
    assert "told through this account" not in text  # no account stands here: the telling's own line counts
    # The room: the rows it took are no longer open; the one it was not shown is; the page left the room's page to
    # the story, and one line says how many of the room's records my telling tells.
    assert "spoken word 3" not in room and "spoken word 4" not in room and "spoken word 5" in room
    assert snapshot.room["told"] == [{"room_id": "1", "accounts": [], "count": 1, "tellings": [ident],
                                      "span": entry_of(snapshot, earlier)["source_period"]}]
    assert "### Records of this room my tellings tell" in room and (
        f"told in my story by my telling {ident}; memory_read(room_id='1') lists each with its words and teller") in room
    # One holder decides, the store's: every story entry's teller is its holder there.
    assert all(store.holder_of(entry["id"]) == entry.get("told_by") for entry in snapshot.story)
    # Withdrawn, the telling lets go: the page stands at the top and the rows are open again, as before it.
    assert store.decide(ident, False, shared.MIND, "told wrongly").ok
    again, story_again, room_again = story_of(tmp_path)
    assert (story_again, room_again.replace(f"head {again.room['head']}", "head H")) == (
        story_before, room_before.replace(f"head {before.room['head']}", "head H"))


def test_a_telling_homed_elsewhere_is_named_by_the_rooms_whose_rows_and_records_it_took(tmp_path):
    """Stage B's second worked example, rendered: one telling over rows and pages of several rooms, then retold."""
    from tests.test_memory_reading_follows_delivery import read

    rooms, _rows = _install(tmp_path)
    alpha, beta = rooms["alpha"], rooms["beta"]
    a = [say(tmp_path, 30 + n, f"alpha word {n}", room=alpha) for n in range(4)]
    b = [say(tmp_path, 40 + n, f"beta word {n}", room=beta) for n in range(4)]
    pages = [mind_page(tmp_path, alpha, a[0], a[1], "Alpha's page."), mind_page(tmp_path, beta, b[0], b[1], "Beta's page.")]
    task = {"id": "focus1", "type": "task", "chat_id": alpha}
    untouched, _story, room_before = story_of(tmp_path, task, room_id=str(alpha))
    assert untouched.room["sealed_by"] == [] and "rows of this room stand under" not in room_before
    ctx = ctx_for(tmp_path, "wide0001")
    for n, page in enumerate(pages):
        read(ctx, call_id=f"p{n}", node_id=page)
    read_rows(ctx, alpha, a[2], a[3], "ra")
    read_rows(ctx, beta, b[2], b[2], "rb")
    told = tell(ctx, text="Alpha and beta, told once.", room_id="1", told=tag(a[2], a[3], b[2]),
                over=[*pages, span(a[2], a[3], alpha), span(b[2], b[2], beta)])["node_id"]
    main, text, _room = story_of(tmp_path)
    entry = entry_of(main, told)
    assert entry["scope"] == "across" and entry["holds"] == {"rows": 3, "notes": 0, "rooms": 2, "records": 2}
    assert "- stands in place of 3 rows of 2 rooms and 2 records; each with its reader" in block(text, told)
    assert all(entry_of(main, page)["told_by"] == told for page in pages) and "Alpha's page." not in text
    # Alpha's own view: the telling another room holds is named for the rows it took and for the page it tells.
    snapshot, _story, room = story_of(tmp_path, task, room_id=str(alpha))
    assert [(item["id"], item["room_id"], item["kind"]) for item in snapshot.room["sealed_by"]] == [(told, "1", "telling")]
    assert entry["label"] == tellings.ACROSS_LABEL
    assert (f"- rows of this room stand under telling {told}; memory_read(members=true, room_id='{alpha}') lists every record "
            "that took rows here with its first words, memory_read(node_id='<id>') reads one whole") in room.split("\n")
    assert f"told in my story by my telling {told}; memory_read(room_id='{alpha}')" in room
    # The rows it took left the open conversation; as under a page, a project's root keeps its human's sealed
    # words whole in their own section: nothing my human said got shorter.
    assert "alpha word 2" in _section(room, "### My human's words in this project")
    assert "alpha word 2" not in _section(room, "### Open conversation") and "alpha word 2" in _section(room_before, "### Open conversation")
    # Beta: the row no selector named stays open; a room it took nothing from names nothing.
    beta_view, _story, beta_room = story_of(tmp_path, {"id": "focus2", "type": "task", "chat_id": beta}, room_id=str(beta))
    opened = _section(beta_room, "### Open conversation")
    assert "beta word 3" in opened and "beta word 2" not in opened
    assert [item["id"] for item in beta_view.room["sealed_by"]] == [told]
    assert main.room["sealed_by"] == []  # its own room names no other


def test_a_room_names_what_stands_over_its_rows_now_and_never_what_that_holds(tmp_path):
    """Records homed in other rooms took rows of Main. One line of its page names what stands over those rows now, each
    once: a telling retold by a wider one, or told by an account, gives way to that holder even where the holder took no
    row of Main itself, and is named again once the holder is withdrawn. The line's reader still opens what is held."""
    rooms, _rows = _install(tmp_path)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    store = ChronicleStore(tmp_path)

    def telling(room, text, *rows, over=()):
        done = store.publish_telling(room_id=room, text=text, author=shared.MIND, rooms={"1": list(rows)} if rows else {},
                                     tellings=list(over), scope={"conversations": ["main"]})
        assert done.ok, done
        return done.record["id"]

    def named():
        snapshot, _text, room = story_of(tmp_path)
        lines = [line for line in room.split("\n") if line.startswith("- rows of this room stand under ")]
        assert snapshot.room["facts"]["tellings"] == 3 and len(lines) == 1  # the count of tellings over its rows stays
        return lines[0].removeprefix("- rows of this room stand under ").partition("; memory_read(")[0], [
            item["id"] for item in snapshot.room["sealed_by"]]

    inner = [telling(alpha, f"Alpha tells {n}.", f"row-{n}") for n in range(3)]
    apart = f"tellings {', '.join(inner)}", inner
    assert named() == apart
    wider = telling(beta, "Beta retells the three.", over=inner)
    assert named() == (f"telling {wider}", [wider])
    listed = _memory_read(ctx_for(tmp_path, "close001"), members=True, room_id="1")
    assert all(ident in listed for ident in (*inner, wider))
    account = store.publish_account(room_id=alpha, text="An account.", sources=[wider], author=shared.MIND).record["id"]
    assert store.select_account(account, replaces=[wider], author=shared.MIND, reason="told").ok
    assert named() == (f"account {account}", [account])
    assert store.select_account(account, replaces=[wider], shown=False, author=shared.MIND, reason="not now").ok
    assert named() == (f"telling {wider}", [wider])
    assert store.decide(wider, False, shared.MIND, "told wrongly").ok
    assert named() == apart
    own = telling("1", "Main retells two of them.", over=inner[:2])  # its own telling, over rows others took: named too
    assert named() == (f"tellings {own}, {inner[2]}", [own, inner[2]])
    # An account whose journal line cannot be read is in no view, though its selection still names what it told: the
    # record under it stands, and is named. Without this one torn line emptied the memory of every such start.
    account = store.publish_account(room_id=alpha, text="Lost.", sources=[own], author=shared.MIND).record["id"]
    assert store.select_account(account, replaces=[own], author=shared.MIND, reason="told").ok
    assert named() == (f"account {account}; telling {inner[2]}", [account, inner[2]])
    lines = store.log_path.read_bytes().splitlines(keepends=True)
    torn = next(n for n, line in enumerate(lines) if json.loads(line)["records"][0]["id"] == account)
    store.log_path.write_bytes(b"".join([*lines[:torn], b"{torn\n", *lines[torn + 1:]]))
    store.index_path.unlink()
    assert named() == (f"tellings {own}, {inner[2]}", [own, inner[2]])
    # No writer makes two records hold each other, yet every start climbs this chain, so it ends there too.
    # A part still proposed folds in the index alone. A view saved before the kind was kept names pages.
    chain, state = {"low": "a", "a": "b", "b": "a"}, {"b": "final"}
    loop = SimpleNamespace(holder_of=chain.get, get=str, interpret=lambda ids, sources: [{"status": state.get(ids[0])}])
    assert in_view_over(loop, "low") == "b"
    state["b"] = "candidate"
    assert in_view_over(loop, "low") == "a"
    assert tellings.sealed_line([{"id": "p1"}, {"id": "p2"}], "1").startswith("- rows of this room stand under pages p1, p2; ")


def test_a_retelling_of_two_accounts_stands_in_their_place_and_they_keep_what_they_tell(tmp_path):
    """Stage B's third worked example, rendered: the accounts leave the common view, their pages stay under them,
    and the room's line names the one telling that now stands for all of it."""
    from tests.test_memory_reading_follows_delivery import read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    pages = [mind_page(tmp_path, 1, rows[0], rows[1], "First."), mind_page(tmp_path, 1, rows[2], rows[3], "Second.")]
    accounts = []
    for page in pages:
        account = store.publish_account(room_id="1", text=f"Account over {page}.", sources=[page], author=shared.MIND).record["id"]
        assert store.select_account(account, replaces=[page], author=shared.MIND, reason="told").ok
        accounts.append(account)
    before, story_before, _room = story_of(tmp_path)
    assert tops(before) == accounts and "My accounts: 2 written, 2 in the common view." in story_before
    assert [item["accounts"] for item in before.room["told"]] == [accounts]
    ctx = ctx_for(tmp_path, "retell01")
    for n, account in enumerate(accounts):
        read(ctx, call_id=f"a{n}", node_id=account)
    told = tell(ctx, text="Both stretches as one.", over=accounts)["node_id"]
    snapshot, text, room = story_of(tmp_path)
    assert tops(snapshot) == [told] and "### My account" not in text
    assert [entry_of(snapshot, ident)["told_by"] for ident in (*accounts, *pages)] == [told, told, *accounts]
    assert "- stands in place of 2 records; each with its reader" in block(text, told)
    assert "My accounts: 2 written, 0 in the common view (the rest one memory_read away)." in text
    assert snapshot.room["told"][0]["tellings"] == [told] and snapshot.room["told"][0]["accounts"] == []
    # Four records of this room now stand under it: the two accounts and, through them, the pages they tell.
    assert "- 4 records, " in room and f"told in my story by my telling {told};" in room
    assert all(store.holder_of(entry["id"]) == entry.get("told_by") for entry in snapshot.story)


def test_an_account_a_telling_holds_cannot_be_shown_over_it_and_something_always_stands_at_the_top(tmp_path):
    """A telling T stands over account A. Showing A again, over T or over anything else, would hide both: A stays
    under T while T (or the other record) goes under A. The selection is refused ``already_held`` with the holder,
    and the story keeps its top. Hiding A, withdrawing T and then showing A, and showing a free account are free."""
    import json

    from ouroboros.tools.chronicle import _chronicle_write
    from tests.test_memory_reading_follows_delivery import read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(6)]
    pages = [mind_page(tmp_path, 1, rows[2 * n], rows[2 * n + 1], f"Page {n}.") for n in range(3)]
    held, free = (store.publish_account(room_id="1", text=f"Account over {page}.", sources=[page],
                                        author=shared.MIND).record["id"] for page in pages[:2])
    assert store.select_account(held, replaces=[pages[0]], author=shared.MIND, reason="told").ok
    ctx = ctx_for(tmp_path, "retell01")
    read(ctx, call_id="a0", node_id=held)
    told = tell(ctx, text="The stretch, told again.", over=[held])["node_id"]
    assert tops(story_of(tmp_path)[0]) == [pages[1], pages[2], told]
    before = (tmp_path / "memory" / "chronicle" / "records.jsonl").read_bytes()
    for replaces in ([told], [pages[2]], []):
        refused = store.select_account(held, replaces=replaces, author=shared.MIND, reason="back on top")
        assert (refused.ok, refused.reason, refused.conflict_ids) == (False, "already_held", (told,)), replaces
    read(ctx, call_id="t0", node_id=told)
    by_tool = json.loads(_chronicle_write(ctx, kind="selection", target_id=held, replaces=[told], reason="back on top"))
    assert (by_tool["ok"], by_tool["reason"], by_tool["conflict_ids"]) == (False, "already_held", [told])
    assert (tmp_path / "memory" / "chronicle" / "records.jsonl").read_bytes() == before
    snapshot, text, _room = story_of(tmp_path)
    assert tops(snapshot) == [pages[1], pages[2], told] and "The stretch, told again." in block(text, told)
    # The other direction: a free account is shown, the held one is hidden, and once the telling is withdrawn the
    # account it held is shown again.
    assert store.select_account(free, replaces=[pages[1]], author=shared.MIND, reason="told").ok
    assert store.select_account(held, replaces=[], shown=False, author=shared.MIND, reason="not in view").ok
    assert store.decide(told, False, shared.MIND, "told wrongly").ok
    assert store.select_account(held, replaces=[pages[0]], author=shared.MIND, reason="back on top").ok
    assert set(tops(story_of(tmp_path)[0])) == {held, free, pages[2]}


def test_an_account_is_not_shown_in_place_of_a_pending_offer_and_an_offer_never_holds_the_account_that_tells_it(
        tmp_path, monkeypatch):
    """The reverse order of the test above. O is a helper's pending offer over account A. Showing A with
    ``replaces=[O]`` and then accepting O would put O under A and A under O: neither at the top, O's rows sealed.
    A pending offer does not act and stands nowhere, so a shown selection that replaces one is refused, naming it;
    and an offer whose own account already tells it (a journal written before this rule) is not accepted until
    that selection is changed. Replacing acting records, a withdrawn one included as before, and hiding stay free."""
    import json

    from ouroboros.tools.chronicle import _chronicle_write
    from tests.test_chronicle_telling import CHILD
    from tests.test_memory_reading_follows_delivery import read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    journal = tmp_path / "memory" / "chronicle" / "records.jsonl"
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(6)]
    pages = [mind_page(tmp_path, 1, rows[2 * n], rows[2 * n + 1], f"Page {n}.") for n in range(3)]
    account, free = (store.publish_account(room_id="1", text=f"Account over {page}.", sources=[page],
                                           author=shared.MIND).record["id"] for page in pages[:2])
    assert store.select_account(account, replaces=[pages[0]], author=shared.MIND, reason="told").ok
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read(kid, call_id="a0", node_id=account)
    offered = tell(kid, text="The account, said better by a helper.", over=[account])
    assert offered["ok"] and offered["offer"] is True
    offer = offered["node_id"]
    ctx = ctx_for(tmp_path, "root0001")
    read(ctx, call_id="o0", node_id=offer)  # the parent read the offer, as it must to decide it
    before = journal.read_bytes()
    refused = store.select_account(account, replaces=[offer], author=shared.MIND, reason="mine stays on top")
    assert (refused.ok, refused.reason, refused.conflict_ids) == (False, "invalid", (offer,)), refused
    by_tool = json.loads(_chronicle_write(ctx, kind="selection", target_id=account, replaces=[offer], reason="x"))
    assert (by_tool["ok"], by_tool["reason"], by_tool["conflict_ids"]) == (False, "invalid", [offer])
    assert "pending offer" in by_tool["detail"] and journal.read_bytes() == before
    # The acceptance side: a journal that already holds such a selection (written before this rule).
    with monkeypatch.context() as earlier:
        earlier.setattr(ChronicleStore, "_rule_selection", lambda self, db, record: None)
        assert store.select_account(account, replaces=[offer], author=shared.MIND, reason="before the rule").ok
    held = journal.read_bytes()
    late = store.decide(offer, True, shared.MIND, "I take it")
    assert (late.ok, late.reason, late.conflict_ids) == (False, "already_held", (account,)), late
    by_tool = json.loads(_chronicle_write(ctx, kind="decision", target_id=offer, accepted=True, reason="I take it"))
    assert (by_tool["ok"], by_tool["reason"], by_tool["conflict_ids"]) == (False, "already_held", [account])
    assert journal.read_bytes() == held and store.holder_of(account) is None
    assert account in tops(story_of(tmp_path)[0])  # something of the branch stands at the top
    # The other direction. The account shown without the offer, the offer is taken and stands over it.
    assert store.select_account(account, replaces=[pages[0]], author=shared.MIND, reason="without the offer").ok
    assert store.decide(offer, True, shared.MIND, "I take it").ok and store.holder_of(account) == offer
    assert tops(story_of(tmp_path)[0]) == [pages[1], pages[2], offer]
    # A free account is shown in place of acting records, the now acting telling and a withdrawn page among them,
    # and is hidden again.
    assert store.decide(pages[2], False, shared.MIND, "told wrongly").ok
    assert store.select_account(free, replaces=[pages[1], offer, pages[2]], author=shared.MIND, reason="all of it").ok
    assert tops(story_of(tmp_path)[0]) == [free]
    assert store.select_account(free, replaces=[], shown=False, author=shared.MIND, reason="not in view").ok
    assert tops(story_of(tmp_path)[0]) == [pages[1], offer]


def test_a_storyless_nanny_keeps_a_held_record_and_its_rooms_telling_on_its_page(tmp_path):
    from tests.test_memory_reading_follows_delivery import read
    from tests.test_memory_view_day0 import _role

    _install(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    page = mind_page(tmp_path, 1, rows[0], rows[1], "The page a telling will hold.")
    nanny = {"id": "nan9", "type": "task", "chat_id": 1}
    _snapshot, _story, before = story_of(tmp_path, nanny, **_role("nanny"))
    assert "The page a telling will hold." in before
    ctx = ctx_for(tmp_path, "close001")
    read(ctx, call_id="n1", node_id=page)
    read_rows(ctx, 1, rows[2], rows[3])
    told = tell(ctx, text="The telling over that page.", over=[page, span(rows[2], rows[3])], told=tag(rows[2], rows[3]))["node_id"]
    snapshot, story, room = story_of(tmp_path, nanny, **_role("nanny"))
    assert story == "" and snapshot.room["told"] == []  # no story: nothing is told elsewhere for this view
    ids = [item["id"] for item in snapshot.room["under_parts"]]
    assert ids == [page, told] and "The page a telling will hold." in room and "The telling over that page." in room
    assert "- stands in place of 2 rows of 1 room and 1 record; each with its reader" in room
    # A view with the story leaves both to the story.
    main, _text, main_room = story_of(tmp_path)
    assert main.room["under_parts"] == [] and "The page a telling will hold." not in main_room


# --- a tight window: a telling within one conversation steps down as a page does, one across to its lead only ----

LEFT_OUT = "A sentence that a lead leaves out. "
WIDE_REST = "What only its whole words say. "


def two_scopes(root):
    """``(page, a telling within Main, a telling across Main and a Project)`` in one journal."""
    rooms, _rows = _install(root)
    alpha = rooms["alpha"]
    rows = [say(root, 30 + n, f"word {n}") for n in range(6)]
    a = [say(root, 40 + n, f"alpha {n}", room=alpha) for n in range(2)]
    page = mind_page(root, 1, rows[0], rows[1], "A page beside them. " + LEFT_OUT * 6)
    ctx = ctx_for(root, "tight001")
    read_rows(ctx, 1, rows[2], rows[5])
    read_rows(ctx, alpha, a[0], a[1], "ra")
    inside = tell(ctx, text="Inside one conversation. " + LEFT_OUT * 6, over=[span(rows[2], rows[3])],
                  told=tag(rows[2], rows[3]))["node_id"]
    wide = tell(ctx, text="Across two conversations. " + WIDE_REST * 6, over=[span(rows[4], rows[5]), span(a[0], a[1], alpha)],
                told=tag(rows[5], *a),
                quotes=[{"address": _addr(rows[4]), "text": "word 4", "speaker": "human"}])["node_id"]
    return page, inside, wide


def short_of(snapshot, ident):
    """The first sentence, my human's quote and the address a telling across conversations never goes below."""
    entry = entry_of(snapshot, ident)
    lines = mv._page_short(entry, lead=True).split("\n")
    assert lines[0].startswith(f"- {tellings.ACROSS_LABEL}; {entry['period']}; telling; memory_read(node_id='{ident}')")
    assert lines[1].strip() == "Across two conversations."
    assert lines[-1] == f"- quote (human, {entry['quotes'][0]['address']}): word 4"
    return "\n".join(lines)


def test_a_telling_within_one_conversation_takes_a_pages_forms_and_one_across_only_the_first_of_them(tmp_path):
    """Owner, 22.12.2026: a text that long stood whole on every window goes to its first sentence with my human's
    quotes and its address where the window presses, and no lower; it stands whole while it fits."""
    from ouroboros import memory_floor as mf, memory_forms

    page, inside, wide = two_scopes(tmp_path)
    snapshot, whole, _room = story_of(tmp_path)
    assert (entry_of(snapshot, inside)["scope"], entry_of(snapshot, wide)["scope"]) == ("conversation", "across")
    table = mf._elements(snapshot)
    forms = {(step, ident): table.stages[step, ident] for step, ident, *_ in table.listed}

    def of(ident):
        return {(step, stage) for (step, listed), stage in forms.items() if listed == ident}

    # No rung of its own: the same steps at the same stages as the page beside it; across conversations, the first.
    assert of(inside) == of(page) == {("F5l", "story_openings"), ("F5", "story_openings")}
    assert of(wide) == {("F5l", "story_openings")}
    short = short_of(snapshot, wide)
    assert short.split("\n")[-1] in block(whole, wide) and not any(ident.startswith(f"quote:{wide}:") for _step, ident in forms)
    # Its lead, then its address, by the forms a page takes.
    lead = mv.render_story(snapshot, mv.FloorLevel((("F5l", (inside, page)),)))
    assert "Inside one conversation." in lead and "A page beside them." in lead and LEFT_OUT.strip() not in lead
    address = mv.render_story(snapshot, mv.FloorLevel((("F5", (inside, page)),)))
    label = entry_of(snapshot, inside)["label"]
    assert f"- {label}; {entry_of(snapshot, inside)['period']}; telling; memory_read(node_id='{inside}')" in address.split("\n")
    assert "Inside one conversation." not in address and "A page beside them." not in address
    # The ladder as a tightening window walks it: whole before its stage, its first sentence from there to the end.
    taken, texts = set(), {}
    for stage in memory_forms.STAGES:
        added = {(step, ident) for step, ident, *_ in table.listed if table.stages[step, ident] == stage}
        if added:
            taken |= added
            texts[stage] = mv.render_story(snapshot, table.level(memory_forms.normalized(taken)))
    at = memory_forms.STAGES.index("story_openings")
    before, after = ([stage for stage in stages if stage in texts] for stages in (memory_forms.STAGES[:at], memory_forms.STAGES[at:]))
    assert before and all(block(texts[stage], ident) == block(whole, ident) for stage in before for ident in (inside, wide))
    assert "owner" in after and all(short in texts[stage] and WIDE_REST.strip() not in texts[stage] for stage in after)
    assert "Inside one conversation." not in texts["story_openings"]
    count = texts["story_count"]
    assert "### My older pages, parts and tellings, by address" in count and f"telling {inside}" not in count
    assert " older pages, parts and tellings by address, " in count and count.count(f"memory_read(node_id='{wide}')") == 1


def test_the_floor_of_a_tight_frame_addresses_the_one_conversation_telling_and_keeps_the_others_first_sentence(tmp_path):
    from ouroboros import memory_floor as mf

    page, inside, wide = two_scopes(tmp_path)
    snapshot, whole, _room = story_of(tmp_path)
    roomy = mf.render_view_for_mode(snapshot, mode="max", owner_mode="max", window_tokens=200_000, known_window=True,
                                    output_reserve=10_000, ratio=1.0, non_memory_tokens=100_000)
    assert roomy.story == whole and not dict(roomy.level.addressed).get("F5")  # room for all: nothing shortened
    tight = mf.render_view_for_mode(snapshot, mode="nano", owner_mode="nano", window_tokens=200_000, known_window=True,
                                    output_reserve=10_000, ratio=1.0, non_memory_tokens=190_000 - 300)
    addressed = dict(tight.level.addressed)
    assert {inside, page} <= set(addressed.get("F5", ())) and wide not in addressed.get("F5", ())
    assert wide in addressed["F5l"] and short_of(snapshot, wide) in tight.story
    assert not any(rest.strip() in tight.story for rest in (LEFT_OUT, WIDE_REST))


def test_a_storyless_view_addresses_its_rooms_one_conversation_telling_and_keeps_the_first_sentence_of_the_one_across(tmp_path):
    from ouroboros import memory_floor as mf
    from tests.test_memory_view_day0 import _role

    page, inside, wide = two_scopes(tmp_path)
    snapshot, _story, _room = story_of(tmp_path, {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    assert [item["id"] for item in snapshot.room["under_parts"]] == [page, inside, wide]
    table = mf._elements(snapshot)
    listed = {ident for step, ident, *_ in table.listed if step == "F4"}
    assert listed >= {page, inside, wide} and wide not in {ident for step, ident, *_ in table.listed if step != "F4"}
    assert "Across two conversations. " + (WIDE_REST * 6).strip() in _room  # whole while it fits
    short = mv.render_room(snapshot, table.level({("F4", ident) for ident in listed}))  # every F4 form this view lists
    kept = next(item for item in snapshot.room["under_parts"] if item["id"] == wide)
    assert "Inside one conversation." not in short and mv._page_short(kept, lead=True) in short
    assert "Across two conversations." in short and "word 4" in short and WIDE_REST.strip() not in short


@pytest.mark.parametrize("written", [(0, 1), (1, 0)], ids=["older-first", "newer-first"])
def test_a_storyless_room_page_too_shortens_the_longest_untouched_first(tmp_path, written):
    """A nanny that must shorten one of its room's two tellings shortens the one over the older rows, whichever I wrote
    first, as my story does. The page shows them in the order they were written."""
    from ouroboros import memory_floor as mf
    from tests.test_memory_view_day0 import _role
    from tests.test_memory_view_floor import frame, tokens

    alpha, ids = _install(tmp_path)[0]["alpha"], {}
    here = [say(tmp_path, 30 + 2 * n, f"main word {n}") for n in range(2)]
    there = [say(tmp_path, 31 + 2 * n, f"alpha word {n}", room=alpha) for n in range(2)]
    ctx = ctx_for(tmp_path, "order001")
    read_rows(ctx, 1, here[0], here[1])
    read_rows(ctx, alpha, there[0], there[1], "ra")
    for n in written:
        ids[n] = tell(ctx, text=f"Matter {n}. " + WIDE_REST * 60, over=[span(here[n], here[n]), span(there[n], there[n], alpha)])["node_id"]
    for role, step in (("child", "F5l"), ("nanny", "F4")):
        snapshot, _story, _room = story_of(tmp_path, {"id": "kid9", "type": "task", "chat_id": 1}, **_role(role))
        page = snapshot.story if role == "child" else snapshot.room["under_parts"]
        assert [item["id"] for item in page if item["id"] in ids.values()] == [ids[n] for n in written]
        level = mf.fit_memory_view(snapshot, frame(tokens(snapshot) - 100))
        text = mv.render_story(snapshot, level) + mv.render_room(snapshot, level)
        assert dict(level.addressed)[step] == (ids[0],)
        assert [f"Matter {n}. {WIDE_REST}".strip() in text for n in (0, 1)] == [False, True]


def test_a_storyless_room_page_says_of_a_first_sentence_what_it_says_of_one_in_my_story(tmp_path):
    """Under pressure a nanny's room page keeps the first sentence of the room's telling across conversations with what
    changed under it: the map of what is printed, the count of reduced forms and its stage name that form, never an
    address of one line without its changes."""
    import dataclasses

    from ouroboros import memory_floor as mf, memory_form_facts as facts
    from tests.test_memory_reading_follows_delivery import read
    from tests.test_memory_view_day0 import _role

    page, inside, wide = two_scopes(tmp_path)
    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path, "over0001")
    for n, ident in enumerate((page, wide)):
        read(ctx, call_id=f"n{n}", node_id=ident)
    outer = tell(ctx, text="All of it settled. " + WIDE_REST * 6, over=[wide, page])["node_id"]
    fix = store.correct(page, "That was wrong.", shared.MIND)
    assert fix.ok
    snapshot, _story, _room = story_of(tmp_path, {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    marked = dataclasses.replace(snapshot, room={**snapshot.room, "under_parts": [
        {**item, "lead_rule": 1} if item["id"] == outer else item for item in snapshot.room["under_parts"]]})
    for view, form, kind, stage in ((snapshot, "opening", "emergency", "room_emergency"), (marked, "lead", "retold", "story_ordinary")):
        table = mf._elements(view)
        level = table.level({("F4", outer)})
        assert table.stages["F4", outer] == stage and "  That was wrong." in mv.render_room(view, level)
        drawn, = [part for part in facts.memory_composition(view, level)["blocks"]["room"]["parts"]
                  if part["kind"] == "room_record" and part["sources"][0]["id"] == outer]
        assert drawn["form"] == form and [change["id"] for change in drawn["changes"]] == [fix.record["id"]]
        entry = next(item for item in view.room["under_parts"] if item["id"] == outer)
        assert facts.form_counts(view, level)[kind] == {"room records": {"lines": len(mv._page_label(entry).split("\n")), "sources": 1}}
    level = mf._elements(snapshot).level({("F4", inside)})  # the other direction: a page's address stays one line without them
    drawn, = [part for part in facts.memory_composition(snapshot, level)["blocks"]["room"]["parts"]
              if part["kind"] == "room_record" and part["sources"][0]["id"] == inside]
    assert drawn["form"] == "address" and "changes" not in drawn
    assert facts.form_counts(snapshot, level)["emergency"] == {"room records": {"lines": 1, "sources": 1}}


def test_a_helpers_telling_i_accepted_keeps_its_drafter_and_a_bad_ending_beside_its_first_sentence(tmp_path):
    """Whole, it says a helper drafted it and how that work ended. A first sentence that reads well must not stand
    without them; an ending that is a plain success, and a telling I wrote, add nothing to theirs."""
    from tests.test_chronicle_telling import CHILD
    from tests.test_memory_reading_follows_delivery import _append, _finish

    rooms, _rows = _install(tmp_path)
    alpha, store, told = rooms["alpha"], ChronicleStore(tmp_path), {}
    for n, status in enumerate(("failed", "completed")):
        rows = [say(tmp_path, 30 + n, f"please verify {n}"), say(tmp_path, 40 + n, f"alpha {n}", room=alpha)]
        kid = ctx_for(tmp_path, f"kid0000{n}", meta=CHILD)
        read_rows(kid, 1, rows[0], rows[0])
        read_rows(kid, alpha, rows[1], rows[1], "ra")
        told[status] = tell(kid, text="The result looks sound. " + LEFT_OUT * 6, over=[span(rows[0], rows[0]), span(rows[1], rows[1], alpha)])["node_id"]
        assert store.decide(told[status], True, shared.MIND, "it reads true").ok
        _append(tmp_path, dict(_finish(50 + n, 1, f"kid0000{n}"), status=status))
    snapshot, whole, _room = story_of(tmp_path)
    for status, ident in told.items():
        entry = entry_of(snapshot, ident)
        ending = f"host summary ({status}"
        assert ending in block(whole, ident) and f"(drafted by a helper ({entry['signer']}), accepted by me)" in block(whole, ident)
        short = mv._page_short(entry, lead=True)
        assert "The result looks sound." in short and LEFT_OUT.strip() not in short
        assert short.split("\n")[0].count(f" (drafted by a helper ({entry['signer']}), accepted by me)") == 1
        assert (ending in short) is (status == "failed") and short.count("Later terminal rows") == (status == "failed")
    mine = dict(entry_of(snapshot, told["completed"]), status="final")
    assert "drafted by" not in mv._page_short(mine, lead=True)
    reworded = "- Later rows of that work: it broke off"  # an ending this cannot read is no plain success: it stays
    assert tellings.ending_lines(dict(mine, terminal_links=[*mine["terminal_links"], reworded])) == [reworded]


def test_a_record_of_one_sentence_has_no_first_sentence_form_and_stays_read(tmp_path):
    """Its lead would print every word of mine and drop only the lines under them, so a view that shows all I wrote
    would say it is unread. An account and a telling across conversations then stand whole on every window; a telling
    within one conversation goes straight to its address."""
    import dataclasses

    from ouroboros import memory_floor as mf, memory_forms, memory_reading as reading
    from tests.test_memory_reading_follows_delivery import _ctx
    from tests.test_memory_view_day0 import _role

    rooms, _rows = _install(tmp_path)
    alpha, store = rooms["alpha"], ChronicleStore(tmp_path)
    m, a = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)], say(tmp_path, 40, "alpha word", room=alpha)
    ctx = ctx_for(tmp_path, "one00001")
    read_rows(ctx, 1, m[0], m[1])
    read_rows(ctx, alpha, a, a, "ra")
    inside = tell(ctx, text="One conversation, in one sentence.", over=[span(m[0], m[0])])["node_id"]
    wide = tell(ctx, text="Two conversations, in one sentence.", over=[span(m[1], m[1]), span(a, a, alpha)])["node_id"]
    account = store.publish_account(room_id="1", text="An account, in one sentence.", sources=[inside], author=shared.MIND).record["id"]
    assert store.select_account(account, replaces=[], reason="told", author=shared.MIND).ok
    snapshot, whole, _room = story_of(tmp_path)
    table = mf._elements(snapshot)
    assert {(step, ident) for step, ident in table.listed if ident in (inside, wide, account)} == {("F5", inside)}
    level = table.level(memory_forms.normalized(set(table.listed)))
    text, shown = mv.render_story(snapshot, level), _ctx(snapshot, level.addressed)
    assert block(text, wide) == block(whole, wide) and "An account, in one sentence." in text and "One conversation," not in text
    reading.note_view(shown)
    assert {wide, account} <= set(reading.record_of(shown)["nodes"]) and inside not in reading.record_of(shown)["nodes"]
    longer = dict(entry_of(snapshot, account), text="An account, in one sentence. And one more.")  # the other direction
    assert ("F5l", account) in mf._elements(dataclasses.replace(snapshot, story=(longer,))).listed
    # A storyless room page drops nothing of the telling that is whole in one sentence either.
    nanny, _story, _page = story_of(tmp_path, {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    assert {ident for step, ident in mf._elements(nanny).listed if step == "F4"} & {inside, wide} == {inside}


def test_a_helpers_undecided_telling_across_conversations_steps_down_as_a_page_until_i_accept_it(tmp_path):
    """"Never below its first sentence" is the mind's own choice, as a selected account is: a telling still a
    helper's draft, whatever its scope, takes a page's forms at a page's stages, its human quotes with it, in my
    story and on a storyless room page. Accepted by me, the same telling keeps its first sentence and its quotes."""
    from ouroboros import memory_floor as mf
    from tests.test_chronicle_telling import CHILD
    from tests.test_memory_view_day0 import _role

    rooms, _rows = _install(tmp_path)
    alpha = rooms["alpha"]
    rows = [say(tmp_path, 30 + n, f"word {n}", direction="in" if n < 3 else "out") for n in range(4)]
    a = [say(tmp_path, 40 + n, f"alpha {n}", room=alpha, direction="out") for n in range(2)]
    page = mind_page(tmp_path, 1, rows[0], rows[1], "A page beside it. " + LEFT_OUT * 6)
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, rows[2], rows[3])
    read_rows(kid, alpha, a[0], a[1], "ra")
    wide = tell(kid, text="A helper across two conversations. " + LEFT_OUT * 6,
                over=[span(rows[2], rows[3]), span(a[0], a[1], alpha)],
                quotes=[{"address": _addr(rows[2]), "text": "word 2", "speaker": "human"}])["node_id"]

    def forms_of(snapshot, ident):
        table = mf._elements(snapshot)
        return {(step, table.stages[step, listed]) for step, listed, *_ in table.listed if listed == ident}

    def quote_forms(snapshot):
        return [ident for _step, ident, *_ in mf._elements(snapshot).listed if ident.startswith(f"quote:{wide}:")]

    snapshot, whole, _room = story_of(tmp_path)
    entry = entry_of(snapshot, wide)
    assert (entry["scope"], entry["status"], entry["label"]) == ("across", "draft", tellings.ACROSS_LABEL)  # the facts stay true
    assert forms_of(snapshot, wide) == forms_of(snapshot, page) == {("F5l", "story_openings"), ("F5", "story_openings")}
    assert len(quote_forms(snapshot)) == 1
    lead = mv.render_story(snapshot, mv.FloorLevel((("F5l", (wide,)),)))
    assert whole.count(LEFT_OUT.strip()) == 12 and "A helper across two conversations." in lead
    assert lead.count(LEFT_OUT.strip()) == 6  # the page beside it is whole; the draft is its lead
    address = mv.render_story(snapshot, mv.FloorLevel((("F5", (wide,)),)))
    assert (f"- {tellings.ACROSS_LABEL}; {entry['period']}; telling; memory_read(node_id='{wide}')" in address.split("\n")
            and "A helper across two conversations." not in address)
    nanny, _story, _page = story_of(tmp_path, {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    assert ("F4", "room_retellings") in forms_of(nanny, wide) or any(
        step == "F4" and listed == wide for step, listed, *_ in mf._elements(nanny).listed)
    # The other direction: accepted by me it is my choice, and across conversations it goes no lower than its lead.
    assert ChronicleStore(tmp_path).decide(wide, True, shared.MIND, "it reads true").ok
    snapshot, accepted, _room = story_of(tmp_path)
    assert entry_of(snapshot, wide)["status"] == "accepted" and quote_forms(snapshot) == []
    assert forms_of(snapshot, wide) == {("F5l", "story_openings")}
    assert forms_of(snapshot, page) == {("F5l", "story_openings"), ("F5", "story_openings")}
    nanny, _story, _page = story_of(tmp_path, {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    short = next(short for step, listed, _whole, short in mf.floor_elements(nanny) if (step, listed) == ("F4", wide))
    assert "A helper across two conversations." in short and "word 2" in short


def _chosen_account(root, *, marked=False):
    """``(account, its two sources)``: my account over Main's and a Project's page, shown in place of the first of them."""
    from ouroboros import tool_call_log as calls
    from tests.test_memory_reading_follows_delivery import read

    rooms, _rows = _install(root)
    rows = [say(root, 30, "count the crates"), say(root, 40, "alpha word", room=rooms["alpha"])]
    pages = [mind_page(root, room, row, row, text) for room, row, text in (
        (1, rows[0], "Main's own page."), (rooms["alpha"], rows[1], "Alpha's own page."))]
    ctx = ctx_for(root, "acct0001")
    for n, page in enumerate(pages):
        read(ctx, call_id=f"n{n}", node_id=page)

    def write(**args):
        saved = json.loads(_chronicle_write(ctx, **args))
        assert saved["ok"], saved
        return saved["node_id"]

    with calls.invocation_scope({"chronicle_lead_rule": 1} if marked else {}):
        account = write(kind="account", text="What both rooms taught me. " + WIDE_REST * 6, sources=pages,
                        quotes=[{"address": _addr(rows[0]), "text": "count the crates", "speaker": "human"}])
    write(kind="selection", target_id=account, replaces=pages[:1], reason="told once")
    return account, pages


def test_a_selected_account_goes_to_its_first_sentence_with_what_stands_beside_it_and_no_lower(tmp_path):
    """Owner, 22.12.2026, over the rule of 8.12 that kept it whole on every window: whole while it fits, then its first
    sentence with my human's quote, what I changed since, what it tells in count and its address; never its address
    alone, never a count. So shown it is not read, and what this view draws of its changes is still named."""
    from ouroboros import memory_floor as mf, memory_forms, memory_reading as reading
    from tests.test_memory_reading_follows_delivery import _ctx

    account, (told, cited) = _chosen_account(tmp_path)
    store = ChronicleStore(tmp_path)
    assert store.correct(account, "Said better since.", shared.MIND).ok and store.correct(cited, "Alpha, changed later.", shared.MIND).ok
    snapshot, whole, _room = story_of(tmp_path)
    table = mf._elements(snapshot)
    assert {step for step, ident in table.listed if account in ident} == {"F5l"}  # no address, no count, no quote of it
    assert (WIDE_REST * 6).strip() in whole and "Said better since." in whole  # whole while it fits
    taken = {pair for pair in table.listed}
    for level in (mv.FloorLevel((("F5l", (account,)),)), table.level(memory_forms.normalized(taken))):  # alone, and at the very end
        lead = mv.render_story(snapshot, level)
        drawn = lead.split("### My account\n")[1].split("\n### ")[0].split("\nPages sealed by me")[0]
        assert f"account; memory_read(node_id='{account}'); selection " in drawn and WIDE_REST.strip() not in lead
        for beside in ("  What both rooms taught me.", "Said better since.", "Alpha, changed later.", "): count the crates",
                       "- 1 story records told through this account"):
            assert drawn.count(beside) == 1, beside
        assert told not in lead and mv.story_chars(snapshot, level) == mv.json_chars(lead)  # priced as it is drawn
    for addressed, credited in (((), True), ((("F5l", (account,)),), False)):  # only words shown whole are read
        ctx = _ctx(snapshot, addressed)
        reading.note_view(ctx)
        assert (account in reading.record_of(ctx)["nodes"]) is credited
    assert table.stages["F5l", account] == "story_openings"  # written without the lead instruction: an emergency's opening


def test_an_account_written_with_the_lead_instruction_steps_down_where_a_marked_page_does(tmp_path):
    from ouroboros import memory_floor as mf

    account, _pages = _chosen_account(tmp_path, marked=True)
    snapshot, _story, _room = story_of(tmp_path)
    assert entry_of(snapshot, account)["lead_rule"] == 1
    assert mf._elements(snapshot).stages["F5l", account] == "story_ordinary"
    assert "(record opening, no lead)" not in mv.render_story(snapshot, mv.FloorLevel((("F5l", (account,)),)))


def test_an_account_i_selected_goes_before_any_word_of_my_humans_and_comes_back_in_its_own_turn():
    """While my tellings fit, an account goes to its first sentence before a message of my human's elsewhere, or a quote of
    theirs on a record, gets any shorter; with room for all, each account stands whole with the corrections of what it
    cites. Below my tellings accounts had come back first of my story, and by another rule never beside a word of theirs
    that stood shorter. My story is one side among the others now: an account stands whole beside words of theirs that do
    not, in its own turn, and beside forty accounts as many of their messages stand as beside twelve, but for the line that
    each account keeps in my story."""
    from ouroboros import memory_floor as mf
    from tests import _memory_view_synthetic as syn

    def record(n, kind, lead, chars=9_000, **more):
        return {"kind": kind, "id": f"{kind}-{n}", "room_id": "1", "label": "Mine", "scope": "conversation", "period": f"day {n}",
                "text": f"{kind} {n} in one sentence. " + syn.prose(chars), "status": "", "stamp": "", "fixes": [], "quotes": [],
                "selection": f"choice-{n}", "sources": [], "holds": {}, "floor_order": [n, n], **({"lead_rule": 1} if lead else {}), **more}

    def standing(snapshot, bound):
        """``(the forms the start took, how many messages elsewhere stand whole, the accounts that stand whole)``"""
        level = dict(mf.fit_memory_view(snapshot, {"margin": bound, "physical": 10**9, "budget": None}).addressed)
        gone = {ident for step, ids in level.items() if step != "F5w" for ident in ids}
        theirs = [word["id"] for group in snapshot.conversations for word in group["rooms"][0]["words"]]
        return level, sum(not {ident, "count:" + ident} & gone for ident in theirs), [
            entry["id"] for entry in snapshot.story if entry["kind"] == "account" and (entry["id"] not in gone or entry["id"] in level.get("F5w", ()))]

    fix = {"id": "page-x", "kind": "page", "room_id": "1", "room_label": "Main", "revision": "page-x", "revision_known": True,
           "status": "final", "status_now": "final", "later_fixes": ["Eleven crates, not twelve."]}
    said = {"speaker": "human", "address": "row:1@q", "text": "Keep this decision of mine word for word."}
    accounts = [record(1, "account", True, sources=[fix]), record(2, "account", False), record(3, "account", True)]
    snapshot = syn.snapshot(story=[*accounts, record(9, "telling", True, quotes=[said])], conversations=[
        syn.conversation(5 + n, words=1, word_chars=900, owner=True) for n in range(12)])
    whole, seen = mf.tokens_of(mv.story_chars(snapshot)) + mf.tokens_of(mv.room_chars(snapshot)), set()
    for bound in range(whole, 1_000, -200):
        level, words, stand = standing(snapshot, bound)
        quote = "quote:telling-9:0" not in level.get("F7", ())
        assert (words == 12 and quote) or not stand, (bound, words, stand)
        seen.add((words == 12, len(stand)))
        if len(stand) == 3 and words == 12:
            story = mv.render_story(snapshot, mv.FloorLevel(tuple(level.items())))
            assert all(mv._indented(entry["text"]) in story for entry in accounts) and "Eleven crates, not twelve." in story
    assert {(True, 3), (True, 0), (False, 0)} <= seen, seen

    many = {count: syn.snapshot(story=[record(n, "account", n % 3 != 1, 3_000) for n in range(count)], conversations=[
        syn.conversation(5 + n, words=1, word_chars=900, owner=True) for n in range(40)]) for count in (0, 12, 40)}
    for free in (4_000, 6_000, 8_000):  # what is left beside the shortest form of all
        starts = {}
        for count, each in many.items():
            least = mv.FloorLevel(tuple(standing(each, 0)[0].items()))
            starts[count] = standing(each, free + mf.tokens_of(mv.story_chars(each, least)) + mf.tokens_of(mv.room_chars(each, least)))
        words = {count: whole for count, (_level, whole, _stand) in starts.items()}
        assert abs(words[12] - words[40]) <= 1 and 40 > words[0] > words[12] + 2, (free, words)
        assert all(stand and set(stand) == set(level["F5w"]) for level, _whole, stand in (starts[12], starts[40])), free


@pytest.mark.parametrize("lead", [True, False], ids=["with a lead", "without"])
@pytest.mark.parametrize("role", ["integrator", "presence"])
def test_an_account_i_selected_goes_to_its_first_sentence_before_the_talk_of_the_room_gets_shorter(role, lead):
    """An old story is no reason to shorten a living talk. My last reply is what a person answers now, and what other people
    say in the room is the talk itself, in an outside chat all of it. An account I selected, with a lead or without one,
    goes to its first sentence before any of these is shortened and before another conversation stands by its number alone
    (untold words there come down to openings earlier), and at no size of the window does one of them stand shorter than it
    would if the account never came back whole."""
    from ouroboros import memory_floor as mf
    from tests import _memory_view_synthetic as syn

    account = {"kind": "account", "id": "account-1", "room_id": "1", "label": "My account", "scope": "conversation", "period": "half a year",
               "text": "Half a year in one sentence. " + syn.prose(9_000), "status": "", "stamp": "", "fixes": [], "quotes": [],
               "selection": "choice-1", "sources": [], "holds": {}, "floor_order": [1, 1], **({"lead_rule": 1} if lead else {})}
    older, ann, bea, last = (dict(syn.spoken(n, kind, 3_000, room="7"), **more) for n, (kind, more) in enumerate((
        ("ouroboros", {}), ("human", {"owner_side": False}), ("human", {"owner_side": False}), ("ouroboros", {"protected_reply": True}))))
    snapshot = syn.snapshot(role=role, story=[account], room_facts=syn.room("7", label="Garden", lane1=[older, ann, bea, last]),
                            conversations=[syn.conversation(n, words=2, word_chars=1_500) for n in (5, 6)])
    stages = mf._elements(snapshot).stages
    outlasting = {pair for pair, stage in stages.items() if stage in ("room_emergency", "protected_replies", "remote_count", "physical_rows")}
    assert {("F7p", ann["address"]), ("F7p", bea["address"]), ("F2", last["address"])} <= outlasting
    assert sum(step == "F6a" for step, _ident in outlasting) == 2
    never, seen = mv.FloorLevel((("F5l", (account["id"],)),)), set()
    for bound in range(mf.tokens_of(mv.story_chars(snapshot)) + mf.tokens_of(mv.room_chars(snapshot)), 0, -50):
        frame = {"margin": bound, "physical": bound, "budget": None}
        level, bare = (mf.fit_memory_view(snapshot, frame, **more) for more in ({}, {"kept": never}))
        gone, without = ({(step, ident) for step, ids in each.addressed for ident in ids} & outlasting for each in (level, bare))
        short = ("F5l", account["id"]) in {(step, ident) for step, ids in level.addressed for ident in ids}
        assert gone == without and (short or not gone)
        seen.add((short, bool(gone)))
        if short and not gone:
            room, story = mv.render_room(snapshot, level), mv.render_story(snapshot, level)
            assert all(row["line"] in room for row in (ann, bea, last))
            assert "Half a year in one sentence." in story and syn.prose(9_000) not in story
    assert seen == {(False, False), (True, False), (True, True)}, seen


@pytest.mark.parametrize("role", ["integrator", "presence"])
def test_a_room_where_i_mostly_listen_still_closes_its_rows_into_one_line(role):
    """Nothing of mine stands there beside my last reply, so the room's one range finds its rows only once the words of
    other people stand by their addresses. It is weighed after them: the view fits every window that holds its shortest
    form, with the newest of their messages and my last reply whole again where there is room for them."""
    from ouroboros import memory_floor as mf
    from tests import _memory_view_synthetic as syn

    lane = [*(dict(syn.spoken(n, "human", 600, room="7"), owner_side=False) for n in range(40)),
            dict(syn.spoken(40, "ouroboros", 600, room="7"), protected_reply=True)]
    snapshot = syn.snapshot(role=role, room_facts=syn.room("7", label="Garden", lane1=lane))
    size = lambda level: mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))
    least = size(mf._elements(snapshot).level([pair for pair in mf._elements(snapshot).listed]))
    ranged = set()
    for bound in range(size(mv.FULL_VIEW), least, -100):
        level = mf.fit_memory_view(snapshot, {"margin": bound, "physical": bound, "budget": None})
        assert size(level) <= bound, bound
        if dict(level.addressed).get("F7a"):
            text = mv.render_room(snapshot, level)
            assert lane[0]["line"] not in text
            ranged.add((lane[-2]["line"] in text, lane[-1]["line"] in text))
    assert (True, True) in ranged, ranged


def test_the_longest_untouched_steps_first_so_a_matter_i_carry_on_outlasts_one_closed_before_it(tmp_path):
    """Owner, 22.12.2026: the pieces long untouched stand by their first sentence. A record stands over a matter from
    its first row, so by where its period starts a telling I carried on today, or a part whose last page is new, was
    the oldest of my story and stepped first; by its newest row it outlasts what closed before that. One order for a
    telling within one conversation, one across them and a part beside a page."""
    from ouroboros import memory_floor as mf
    from tests.test_memory_reading_follows_delivery import read

    rooms, _rows = _install(tmp_path)
    alpha, store = rooms["alpha"], ChronicleStore(tmp_path)
    m, a = [], []
    for n in range(8):  # one stream: each Main row is followed by one of alpha's
        m.append(say(tmp_path, 30 + 2 * n, f"word {n}"))
        a.append(say(tmp_path, 31 + 2 * n, f"alpha {n}", room=alpha))
    pages = [mind_page(tmp_path, room, row, row, text + LEFT_OUT * 6) for room, row, text in (
        (1, m[0], "The long arc opens. "), (alpha, a[0], "A short arc of alpha. "), (1, m[1], "The long arc goes on. "))]
    part = store.publish_part(room_id="1", text="The long arc, told once. " + LEFT_OUT * 6, member_ids=[pages[0], pages[2]],
                              author=shared.MIND, expected_sequence=store.room_head("1")).record["id"]
    ctx = ctx_for(tmp_path, "order001")
    read_rows(ctx, 1, m[2], m[7])
    read_rows(ctx, alpha, a[1], a[7], "ra")
    pairs = {"part": (pages[1], part)}
    for at, scope in ((2, "conversation"), (5, "across")):
        def over(n):
            return [span(m[at + n], m[at + n]), *([span(a[at + n], a[at + n], alpha)] if scope == "across" else [])]

        told = [tag(m[at + n], a[at + n]) for n in range(3)]
        begun = tell(ctx, text="The long matter, begun. " + LEFT_OUT * 6, over=over(0), told=told[0])["node_id"]
        closed = tell(ctx, text="The short matter, closed. " + LEFT_OUT * 6, over=over(1), told=told[1])["node_id"]
        read(ctx, call_id=f"t{at}", node_id=begun)
        pairs[scope] = closed, tell(ctx, text="The long matter as it stands now. " + LEFT_OUT * 6, over=[begun, *over(2)],
                                    told=told[2])["node_id"]
    snapshot, _story, _room = story_of(tmp_path)
    order = [ident for step, ident in mf._elements(snapshot).listed if step == "F5l"]
    for name, (untouched, carried) in pairs.items():
        assert entry_of(snapshot, carried)["source_period"]["start"] < entry_of(snapshot, untouched)["source_period"]["start"], name
        assert order.index(untouched) < order.index(carried), name


def test_an_account_over_the_old_memorys_blocks_ages_by_their_newest_row_not_by_when_i_wrote_it(tmp_path, monkeypatch):
    """The import keeps where its rows stood. Two blocks hold rows of one Project: my account of the later block, written
    first, outlasts the one of the earlier block; an account over that account ages with it; one over a block in which
    its own room was quiet ages by the block's last row, and one over a block without a message has no row to age by."""
    from ouroboros import memory_floor as mf

    blocks = shared.blocks
    monkeypatch.setattr(shared, "blocks", lambda rooms: [*blocks(rooms), {**blocks(rooms)[1], "message_count": 0, "rooms": [
        {"room_id": "1", "label": "Main", "message_count": 0, "content": "No message came."}]}])
    alpha, store = shared.world(tmp_path)["alpha"], ChronicleStore(tmp_path)

    def account(source):
        made = store.publish_account(room_id="1", text="Told in one sentence. " + WIDE_REST * 6, sources=[source], author=shared.MIND)
        assert made.ok and store.select_account(made.record["id"], replaces=[], reason="told", author=shared.MIND).ok
        return made.record["id"]

    quiet, later, earlier, empty = map(account, ("legacy-b01-r1", f"legacy-b01-r{alpha}", f"legacy-b00-r{alpha}", "legacy-b02-r1"))
    over = account(later)
    snapshot, _story, _room = story_of(tmp_path)
    order = [ident for step, ident in mf._elements(snapshot).listed if step == "F5l"]
    assert order == [empty, earlier, later, over, quiet]
    assert [entry_of(snapshot, ident)["floor_order"][0] for ident in order] == [-1, 5, 7, 7, 9]


def test_a_start_whose_wide_tellings_filled_a_third_of_the_window_gets_its_work_room_back():
    """The shape of a root's start on 23.12.2026 (its fixed parts, marks and addresses in real tokens, 175K tokens of
    tellings across rooms): it was promised two eighths of the window for the work and had 7K. The oldest go to their
    first sentence with my human's quote and the address, as many as the room asks and no more; the newest stay whole,
    and a start with the room for all of them shortens none."""
    import dataclasses

    from ouroboros import memory_floor as mf
    from tests import _memory_view_synthetic as syn

    quote = {"speaker": "human", "address": "row:1@q", "text": "Keep this decision of mine word for word."}
    story = [{"kind": "telling", "id": f"wide-{n:02d}", "room_id": "1", "label": tellings.ACROSS_LABEL, "scope": "across",
              "period": f"day {n}", "text": f"Matter {n} in one sentence. " + syn.prose(8_000), "status": "", "stamp": "",
              "fixes": [], "holds": {"rows": 9, "notes": 0, "rooms": 2, "records": 1}, "quotes": [quote],
              "lead_rule": 1, "floor_order": [1_000 + n, 100 + n]} for n in range(80)]
    snapshot = syn.snapshot(story=story)
    snapshot = dataclasses.replace(snapshot, spec=dataclasses.replace(snapshot.spec, work_room_levels=2))  # a root's

    def start(window, ratio, others):  # ``others``: what the request carries beside these texts, in the window's tokens
        view = mf.render_view_for_mode(snapshot, mode="low", owner_mode="max", window_tokens=window, known_window=True,
                                       output_reserve=65_536, ratio=ratio, non_memory_tokens=int(others / ratio))
        assert {step for step, _ids in view.level.addressed} <= {"F5l"}  # nothing went below a first sentence
        used = others + (mf.tokens_of(view.story_chars) + mf.tokens_of(view.room_chars)) * ratio
        return view, set(dict(view.level.addressed).get("F5l", ())), window - 65_536 - used

    for window, ratio, others in ((1_000_000, 1.71, 584_000), (872_000, 1.21, 415_000)):
        view, short, free = start(window, ratio, others)
        assert free >= window / 4 > window - 65_536 - others - sum(map(mf.drawn_tokens, story)) * ratio
        assert 0 < len(short) < 80 and short == {f"wide-{n:02d}" for n in range(len(short))}  # the longest untouched first
        assert free < window / 4 + 2 * mf.drawn_tokens(story[0]) * ratio  # and not one more than the room asked
        assert all(mv._page_short(entry, lead=True) in view.story for entry in story[:len(short)])
        assert all(mv._indented(entry["text"]) in view.story for entry in story[len(short):])
    view, short, free = start(1_000_000, 1.0, 400_000)
    assert short == set() and free >= 250_000 and view.story == mv.render_story(snapshot)


# --- changes below a telling show beside it, as beside an account -------------------------------------------------

def test_a_record_changed_after_a_telling_froze_it_shows_beside_the_telling_and_its_words_stay(tmp_path):
    from ouroboros.memory_form_facts import _rendered_changes
    from ouroboros.tools.chronicle import publish_covered_page
    from tests.test_memory_reading_follows_delivery import read
    from tests.test_memory_view_day0 import LIGHT

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(6)]
    mine = mind_page(tmp_path, 1, rows[0], rows[1], "My page, as first written.")
    drafts = []
    for n in (2, 3):
        result = publish_covered_page(tmp_path, store, LIGHT, "1", f"A helper's draft {n}.", span(rows[n], rows[n]))[0]
        assert result.ok, result
        drafts.append(result.record["id"])
    untouched = mind_page(tmp_path, 1, rows[4], rows[4], "A page nothing changes.")
    ctx = ctx_for(tmp_path, "close001")
    for n, ident in enumerate((mine, *drafts, untouched)):
        read(ctx, call_id=f"n{n}", node_id=ident)
    words = "What the three records said, in my words. " + LEFT_OUT * 3
    told = tell(ctx, text=words, over=[mine, *drafts])["node_id"]
    still = tell(ctx, text="Over the page nothing changes.", over=[untouched])["node_id"]
    snapshot, before, _room = story_of(tmp_path)
    assert "- source:" not in before and "not in this telling" not in before  # nothing changed yet: nothing is said
    fix = store.correct(mine, "A correction I signed later.", shared.MIND)
    assert fix.ok and store.decide(drafts[0], False, shared.MIND, "not what happened").ok
    assert store.decide(drafts[1], True, shared.MIND, "matches the rows").ok
    snapshot, text, _room = story_of(tmp_path)
    entry, drawn = entry_of(snapshot, told), block(text, told)
    assert entry["text"] == words and mv._indented(words) in drawn  # the telling's own words are never rewritten
    label = entry["sources"][0]["room_label"]
    assert f"- source: page {mine} of {label}, revision {mine}; memory_read(node_id='{mine}', revision='{mine}')" in drawn
    assert f"- later correction of its source {mine} (not in this telling):\n  A correction I signed later." in drawn
    assert f"- my later rejection of its source {drafts[0]} (not in this telling):\n  not what happened" in drawn
    count = f"- 1 later acceptance of drafts under it, original telling text unchanged; memory_read(node_id='{told}') names each"
    assert drawn.count(count) == 1 and drafts[1] not in drawn
    assert block(text, still) == block(before, still)  # a telling nothing changed under is the same bytes
    # As its lead it keeps what changed beside it, my acceptance in the same count; an address carries none.
    lead = mv.render_story(snapshot, mv.FloorLevel((("F5l", (told,)),)))
    assert "A correction I signed later." in lead and "  not what happened" in lead and LEFT_OUT.strip() not in lead
    assert count in lead.split("\n") and drafts[1] not in lead
    assert "A correction I signed later." not in mv.render_story(snapshot, mv.FloorLevel((("F5", (told,)),)))
    # The composition map names each printed change by its own reader, and none for the address.
    changes = _rendered_changes("story_record", "whole", entry)
    assert {"kind": "correction", "target": mine, "id": fix.record["id"]}.items() <= changes[0].items()
    assert [change["kind"] for change in changes] == ["correction", "rejection"]  # the counted one is not printed
    assert _rendered_changes("story_record", "opening", entry) == changes
    assert _rendered_changes("story_record", "address", entry) == [] and _rendered_changes("story_record", "whole", entry_of(snapshot, still)) == []


# --- helpers and offers -------------------------------------------------------------------------------------------

def test_a_helpers_telling_waits_where_its_page_waits_and_an_offer_enters_no_list_and_no_count(tmp_path):
    from tests.test_chronicle_telling import CHILD
    from tests.test_memory_reading_follows_delivery import read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    mine = mind_page(tmp_path, 1, rows[0], rows[1], "My page.")
    quiet, before, room_before = story_of(tmp_path)
    assert quiet.waiting["drafts"]["count"] == 0
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read(kid, call_id="p0", node_id=mine)
    offered = tell(kid, text="My page, said better by a helper.", over=[mine])
    assert offered["ok"] and offered["offer"] is True
    # An offer acts on nothing: the story, the room and the waiting count are what they were, byte for byte.
    snapshot, text, room = story_of(tmp_path)
    assert (text, snapshot.waiting, snapshot.legacy_blocks) == (before, quiet.waiting, quiet.legacy_blocks)
    assert room.replace(f"head {snapshot.room['head']}", "head H") == room_before.replace(f"head {quiet.room['head']}", "head H")
    assert offered["node_id"] not in {entry["id"] for entry in snapshot.story} and "told_by" not in entry_of(snapshot, mine)
    # A helper's telling over rows it read is a draft that acts at once: it stands in my story marked as a page's
    # draft is, and it is counted where a helper's page waits for my decision.
    read_rows(kid, 1, rows[2], rows[3])
    draft = tell(kid, text="What the helper saw.", over=[span(rows[2], rows[3])])["node_id"]
    snapshot, text, _room = story_of(tmp_path)
    entry = entry_of(snapshot, draft)
    assert entry["status"] == "draft" and snapshot.waiting["drafts"] == {
        "count": 1, "oldest": store.get(draft)["ts"][:10], "rooms": [["1", 1]], "in_rooms": 1, "without_room": 0}
    assert f"(draft by a helper ({entry['signer']}), not yet accepted or rejected by me)" in block(text, draft)
    # My decision meets it: accepted, it stands as an accepted draft and waits no more.
    assert store.decide(draft, True, shared.MIND, "matches the rows").ok
    snapshot, text, _room = story_of(tmp_path)
    assert snapshot.waiting["drafts"]["count"] == 0 and f"(drafted by a helper ({entry['signer']}), accepted by me)" in block(text, draft)
    # The offer, once I take it, stands in my story and holds the page; until then it held nothing.
    assert store.decide(offered["node_id"], True, shared.MIND, "I take it").ok
    snapshot, text, _room = story_of(tmp_path)
    assert entry_of(snapshot, mine)["told_by"] == offered["node_id"] and "My page, said better by a helper." in block(text, offered["node_id"])
    assert snapshot.waiting["drafts"]["count"] == 0


# --- the reading record ---------------------------------------------------------------------------------------------

def test_a_telling_drawn_whole_is_read_at_the_revision_drawn_and_a_shorter_form_of_it_is_not(tmp_path):
    from ouroboros import memory_coverage as coverage, memory_reading as reading
    from tests.test_memory_reading_follows_delivery import _ctx

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    writer = ctx_for(tmp_path, "close001")
    read_rows(writer, 1, rows[0], rows[1])
    told = tell(writer, text="The telling a later focus is shown. " + LEFT_OUT * 3, over=[span(rows[0], rows[1])])["node_id"]
    snapshot, text, _room = story_of(tmp_path)

    def focus(task, *forms):
        ctx = ctx_for(tmp_path, task)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, forms).context_fit_plan, "max"
        reading.note_view(ctx, None, [{"role": "system", "content": text}])
        return ctx, reading.record_of(ctx)

    whole, record = focus("whole001")
    assert told in record["nodes"] and record["revisions"][told] == entry_of(snapshot, told)["revision"] == told
    assert coverage.knows(record, {"task_id": "whole001"}, store.get(told))
    for name, forms in (("lead0001", [("F5l", (told,))]), ("addr0001", [("F5", (told,))]),
                        ("count001", [("F5", (told,)), ("F5a", ("story",))])):
        _ctx_short, short = focus(name, *forms)
        assert told not in short["nodes"] and told not in short["revisions"], name
        assert not coverage.knows(short, {"task_id": name}, store.get(told))
    # Read whole at that revision: a correction signed after it is a later revision, which that focus has not read.
    fix = store.correct(told, "A correction after the view was drawn.", shared.MIND)
    assert fix.ok
    stale = tell(whole, text="Over the telling as I read it.", over=[{"id": told, "revision": fix.record["id"]}])
    assert (stale["ok"], stale["reason"]) == (False, "not_read")
    assert tell(whole, text="Over the telling as I read it.", over=[told])["ok"]  # at the revision it was drawn


def test_a_read_of_a_corrected_record_is_not_undone_by_the_starts_older_capture(tmp_path):
    """A start drew page P whole; a peer then corrected it and this focus read the correction whole. Every later
    round of the same start carries the same captured view: it credits P's revision once, never again over the
    newer read, whether or not the plan names its capture. A later capture that draws a later revision moves it on."""
    from ouroboros import memory_reading as reading
    from tests.test_memory_reading_follows_delivery import _ctx, read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    page = mind_page(tmp_path, 1, rows[0], rows[1], "The page as the start drew it.")
    snapshot, text, _room = story_of(tmp_path)
    fixed = None
    for task, identity in (("named001", "core-1"), ("bare0001", None)):
        ctx = ctx_for(tmp_path, task)
        plan = _ctx(snapshot).context_fit_plan
        if identity:
            plan.core_sha256 = identity  # a real plan names its capture; a plan that names none is covered too
        ctx.context_fit_plan, ctx.active_context_mode = plan, "max"
        reading.note_view(ctx, None, [{"role": "system", "content": text}])
        assert reading.record_of(ctx)["revisions"][page] == page
        if fixed is None:
            fixed = store.correct(page, "The page, corrected by a peer.", shared.MIND).record["id"]
        read(ctx, call_id="n1", node_id=page)  # delivered in the next accepted round of the same start
        assert reading.record_of(ctx)["revisions"][page] == fixed, task
        reading.note_view(ctx, None, [])  # and a further round
        assert reading.record_of(ctx)["revisions"][page] == fixed, task
        told = tell(ctx, text=f"Over the page as {task} read it.", over=[{"id": page, "revision": fixed}])
        assert told["ok"] and store.get(told["node_id"])["over"]["tellings"][0]["revision"] == fixed, told
        assert store.decide(told["node_id"], False, shared.MIND, "for the next focus").ok
    # The other direction: a later capture that draws a later revision moves the record on, and so does its first round.
    later = store.correct(page, "The page, corrected again.", shared.MIND, expected_revision=fixed).record["id"]
    newer, newer_text, _room = story_of(tmp_path)
    plan = _ctx(newer).context_fit_plan
    plan.core_sha256 = "core-2"
    ctx.context_fit_plan = plan
    reading.note_view(ctx, None, [{"role": "system", "content": newer_text}])
    assert reading.record_of(ctx)["revisions"][page] == later


def test_a_record_first_drawn_whole_on_a_wider_form_of_a_capture_is_read_at_that_captures_revision(tmp_path):
    """A resumed work knew page P at its first revision. A new capture holds P corrected; the narrower route answers
    first and draws P by its address only, then the wider route answers on the same capture and draws P whole: the
    work has now read the correction, and a telling over P freezes that revision. A newer exact read made after it
    survives every later form of the same capture."""
    from ouroboros import memory_reading as reading
    from tests.test_memory_reading_follows_delivery import _ctx, read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    page = mind_page(tmp_path, 1, rows[0], rows[1], "The page as the work first saw it.")
    ctx, usage = ctx_for(tmp_path, "resume01"), {}
    ctx._accumulated_usage = usage  # the work's own record, for a view and for an exact read alike

    def accept(snapshot, text, identity, *forms):
        plan = _ctx(snapshot, forms).context_fit_plan
        plan.core_sha256 = identity
        ctx.context_fit_plan, ctx.active_context_mode = plan, "max"
        reading.note_view(ctx, usage, [{"role": "system", "content": text}])
        return reading.record_of(ctx, usage)["revisions"].get(page)

    snapshot, text, _room = story_of(tmp_path)
    assert accept(snapshot, text, "core-1") == page
    fixed = store.correct(page, "The page, corrected while the work slept.", shared.MIND).record["id"]
    newer, newer_text, _room = story_of(tmp_path)
    assert accept(newer, newer_text, "core-2", ("F5", (page,))) == page  # drawn by address: nothing new is read
    assert accept(newer, newer_text, "core-2") == fixed  # first drawn whole in this capture: read as corrected
    stale = tell(ctx, text="Over the page as I first saw it.", over=[{"id": page, "revision": fixed}])
    assert stale["ok"] and store.get(stale["node_id"])["over"]["tellings"][0]["revision"] == fixed, stale
    assert store.decide(stale["node_id"], False, shared.MIND, "for the next step").ok
    # The other direction: a later exact read is not undone by the capture's older revision, in any of its forms.
    later = store.correct(page, "The page, corrected again.", shared.MIND, expected_revision=fixed).record["id"]
    read(ctx, call_id="n1", node_id=page)
    assert reading.record_of(ctx, usage)["revisions"][page] == later
    for forms in ((("F5", (page,)),), ()):
        assert accept(newer, newer_text, "core-2", *forms) == later, forms


def test_an_exact_read_made_under_a_kept_start_outlives_every_form_of_the_capture_behind_it(tmp_path, monkeypatch):
    """After a sleep the old start goes out again and the new capture B stands behind it, not shown. The work then
    corrects page P and reads the correction whole. B, taken before that, is later drawn short (P by its address) and
    then wide (P whole, as B captured it): the read stays, and a telling stands over what was read. A page B draws
    whole that the work has not read since is read at B's revision; the kept request itself credits nothing of B."""
    from ouroboros import memory_reading as reading, section_floor
    from tests.test_memory_reading_follows_delivery import _ctx, read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    page, other = mind_page(tmp_path, 1, rows[0], rows[1], "Page P."), mind_page(tmp_path, 1, rows[2], rows[3], "Page Q.")
    ctx, usage, plans, behind = ctx_for(tmp_path, "sleeper1"), {}, [], set()
    ctx._accumulated_usage = usage
    real = section_floor.own_view
    monkeypatch.setattr(section_floor, "own_view", lambda plan: object() if id(plan) in behind else real(plan))

    def accept(snapshot, text, identity, *forms, kept=False):
        plan = _ctx(snapshot, forms).context_fit_plan
        plan.core_sha256 = identity
        plans.append(plan)  # held, so that no later plan takes its place in ``behind``
        if kept:
            behind.add(id(plan))  # a start sent again after a sleep: the view is drawn from another plan than this
        ctx.context_fit_plan, ctx.active_context_mode = plan, "max"
        reading.note_view(ctx, usage, [{"role": "system", "content": text}])
        return {ident: reading.record_of(ctx, usage)["revisions"].get(ident) for ident in (page, other)}

    before, old_text, _room = story_of(tmp_path)
    assert accept(before, old_text, "core-a") == {page: page, other: other}
    other_fixed = store.correct(other, "Page Q, corrected during the sleep.", shared.MIND).record["id"]
    woke, new_text, _room = story_of(tmp_path)  # B: P as it was, Q corrected
    assert accept(woke, old_text, "core-b", kept=True) == {page: page, other: other}  # B is not shown: nothing moves
    # Under the kept start the work reads Q's original by name, to compare: Q's correction is still unread.
    read(ctx, call_id="q0", node_id=other, revision=other)
    early = tell(ctx, text="Over Q as corrected.", over=[{"id": other, "revision": other_fixed}])
    assert (early["ok"], early["reason"]) == (False, "not_read"), early
    fixed = store.correct(page, "Page P, corrected after the wake.", shared.MIND).record["id"]
    read(ctx, call_id="p1", node_id=page)
    assert reading.record_of(ctx, usage)["revisions"][page] == fixed
    # B, P by its address and Q whole: Q's correction is now shown whole. The original the work read by name stays
    # the revision a bare id stands at; the correction can be named.
    assert accept(woke, new_text, "core-b", ("F5", (page,))) == {page: fixed, other: other}
    assert accept(woke, new_text, "core-b") == {page: fixed, other: other}  # B wide: P whole as B took it
    told = tell(ctx, text="Over the page as I read it.", over=[{"id": page, "revision": fixed}])
    assert told["ok"] and store.get(told["node_id"])["over"]["tellings"][0]["revision"] == fixed, told
    shown = tell(ctx, text="Over Q as corrected.", over=[{"id": other, "revision": other_fixed}])
    assert shown["ok"] and store.get(shown["node_id"])["over"]["tellings"][0]["revision"] == other_fixed, shown


def test_every_revision_shown_whole_or_read_can_be_named_and_a_later_one_cannot(tmp_path):
    """The view drew page P whole with its correction; the work then read P's original by name, to compare. Both are
    proved: a telling may name either. A bare id stands at the one read last. A correction signed after both, which
    the work was neither shown nor read, is still refused with its reader."""
    from ouroboros import memory_reading as reading
    from tests.test_memory_reading_follows_delivery import _ctx, read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    page = mind_page(tmp_path, 1, rows[0], rows[1], "The page.")
    fixed = store.correct(page, "The page, corrected.", shared.MIND).record["id"]
    snapshot, text, _room = story_of(tmp_path)
    ctx = ctx_for(tmp_path, "compare1")
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
    ctx.context_fit_plan.core_sha256 = "core-1"
    reading.note_view(ctx, None, [{"role": "system", "content": text}])
    assert reading.record_of(ctx)["revisions"][page] == fixed
    read(ctx, call_id="old", node_id=page, revision=page)  # the original, by name
    assert reading.record_of(ctx)["revisions"][page] == page
    for wanted in (fixed, page):
        told = tell(ctx, text=f"Over the page at {wanted[:6]}.", over=[{"id": page, "revision": wanted}])
        assert told["ok"] and store.get(told["node_id"])["over"]["tellings"][0]["revision"] == wanted, told
        assert store.decide(told["node_id"], False, shared.MIND, "for the next").ok
    bare = tell(ctx, text="Over the page as I last read it.", over=[page])
    assert bare["ok"] and store.get(bare["node_id"])["over"]["tellings"][0]["revision"] == page
    assert store.decide(bare["node_id"], False, shared.MIND, "for the next").ok
    later = store.correct(page, "The page, corrected again.", shared.MIND, expected_revision=fixed).record["id"]
    unseen = tell(ctx, text="Over the page as nobody showed it to me.", over=[{"id": page, "revision": later}])
    assert (unseen["ok"], unseen["reason"]) == (False, "not_read") and later in unseen["left"]["unread"][0]["reader"]
    # The same floor for an account's sources.
    account = json.loads(_chronicle_write(ctx, kind="account", text="What the page says.", sources=[{"id": page, "revision": fixed}]))
    assert account["ok"], account
    refused = json.loads(_chronicle_write(ctx, kind="account", text="What it says now.", sources=[{"id": page, "revision": later}]))
    assert (refused["ok"], refused["reason"]) == (False, "not_read")


def test_a_revision_shown_whole_in_the_room_alone_is_proved_and_a_shorter_form_of_it_is_not(tmp_path):
    """A nanny has no story: its room's page stands on its room page, whole, with its signed correction. It then reads
    the page's original by name, to compare, and offers a telling over the correction it was shown: taken, frozen at
    the correction. The same page drawn by its address proves nothing, and a correction signed after the view is
    unread. An unsealed note of the room, corrected before the view, is proved the same way for an account's source.
    A bare id stands where it stood before: at the revision read by name."""
    from ouroboros import memory_reading as reading
    from tests.test_chronicle_telling import CHILD
    from tests.test_memory_reading_follows_delivery import _ctx, read
    from tests.test_memory_view_day0 import _role

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    page = mind_page(tmp_path, 1, rows[0], rows[1], "The room's page.")
    fixed = store.correct(page, "The room's page, corrected.", shared.MIND).record["id"]
    note = store.publish([{"kind": "note", "room_id": "1", "text": "A note of the room.", "task_id": "other001",
                           "author": {**shared.MIND, "task_id": "other001"}}]).record["id"]
    note_fixed = store.correct(note, "The note, corrected.", shared.MIND).record["id"]
    snapshot, story, text = story_of(tmp_path, {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    assert story == "" and not snapshot.story  # nothing of this is shown through a story
    assert "The room's page, corrected." in text and "The note, corrected." in text
    assert {page: fixed} == {r["id"]: r["revision"] for r in snapshot.room["under_parts"]}

    def nanny(task, *forms):
        ctx = ctx_for(tmp_path, task, meta=CHILD)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, forms).context_fit_plan, "max"
        ctx.context_fit_plan.core_sha256 = "core-" + task
        reading.note_view(ctx, None, [{"role": "system", "content": text}])
        read(ctx, call_id="old-" + task, node_id=page, revision=page)  # the original, by name
        return ctx, lambda: tell(ctx, text=f"Over the corrected page, by {task}.", over=[{"id": page, "revision": fixed}])

    ctx, offer = nanny("nan00001")
    told = offer()
    assert told["ok"] and store.get(told["node_id"])["over"]["tellings"][0]["revision"] == fixed, told
    record = reading.record_of(ctx)
    assert record["revisions"][page] == page and fixed in record["proved"][page]  # the default is the read; both proved
    assert store.decide(told["node_id"], False, shared.MIND, "for the next").ok
    # The other direction: the page by its address is not shown whole, so the correction stays unread.
    _short, short_offer = nanny("nan00002", ("F4", (page,)))
    refused = short_offer()
    assert (refused["ok"], refused["reason"]) == (False, "not_read") and fixed in refused["left"]["unread"][0]["reader"]
    # A correction signed after the view, shown by neither path, is unread for the focus that saw the earlier one.
    later = store.correct(page, "The room's page, corrected again.", shared.MIND, expected_revision=fixed).record["id"]
    unseen = tell(ctx, text="Over what nobody showed me.", over=[{"id": page, "revision": later}])
    assert (unseen["ok"], unseen["reason"]) == (False, "not_read") and later in unseen["left"]["unread"][0]["reader"]
    # An integrating focus and a whole note of its room: the same proof for an account's source.
    main, _story, main_text = story_of(tmp_path)
    assert "The note, corrected." in main_text and note_fixed in {n["revision"] for n in main.room["notes"]}
    def mind_of(task, *forms):
        made = ctx_for(tmp_path, task)
        made.context_fit_plan, made.active_context_mode = _ctx(main, forms).context_fit_plan, "max"
        made.context_fit_plan.core_sha256 = "core-" + task
        reading.note_view(made, None, [{"role": "system", "content": main_text}])
        read(made, call_id="note-old-" + task, node_id=note, revision=note)
        return made

    # The note by its opening only (F8) is not shown whole: its correction stays unread, with its reader.
    cut = json.loads(_chronicle_write(mind_of("mind0002", ("F8", (note,))), kind="account", text="What the note says now.",
                                      sources=[{"id": note, "revision": note_fixed}]))
    assert (cut["ok"], cut["reason"]) == (False, "not_read") and note_fixed in cut["left"]["unread"][0]["reader"], cut
    mind = mind_of("mind0001")
    account = json.loads(_chronicle_write(mind, kind="account", text="What the note says now.",
                                          sources=[{"id": note, "revision": note_fixed}]))
    assert account["ok"], account
    bare = json.loads(_chronicle_write(mind, kind="account", text="What the note said.", sources=[note]))
    assert bare["ok"] and store.get(bare["node_id"])["sources"][0]["revision"] == note, bare


def test_a_tellings_words_are_never_a_works_gist(tmp_path):
    """``record["gists"]`` is filled from a finished work's own summary on its own row. A telling that retells that
    work, the summary's very words included, credits no gist: its reader has read the telling, not the work."""
    from ouroboros import memory_reading as reading
    from tests.test_memory_reading_follows_delivery import _append, _ctx, _finish

    _install(tmp_path)
    gist = "The count is done. Two crates were short."
    say(tmp_path, 30, "Counted it.", direction="out", task_id="done0001", root_task_id="done0001")
    _append(tmp_path, _finish(31, 1, "done0001", wake_summary=gist))
    shown, room_text = _view(tmp_path, MAIN_TASK)

    def focus(task, snapshot, sent):
        ctx = ctx_for(tmp_path, task)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
        reading.note_view(ctx, None, [{"role": "system", "content": sent}])
        return ctx

    carried = focus("gist0001", shown, room_text)
    assert "done0001" in reading.record_of(carried)["gists"]  # the work's own gist, carried whole: credited
    told = tell(carried, text=f"What the count found. {gist}", over=[{"task_ids": ["done0001"]}], room_id="1")
    assert told["ok"] and told["through_gist"]["task_ids"] == ["done0001"]
    snapshot, story, room = story_of(tmp_path)
    assert gist in story and f"«{gist}»" not in room  # the work's rows are sealed: only the telling says it now
    later = focus("later001", snapshot, story + "\n" + room)
    record = reading.record_of(later)
    assert record["gists"] == {} and told["node_id"] in record["nodes"]


# --- readers ------------------------------------------------------------------------------------------------------

def test_the_readers_list_a_telling_what_stands_under_it_and_who_holds_a_record(tmp_path, monkeypatch):
    from ouroboros.memory_reader import read_memory
    from ouroboros.tools.chronicle import _memory_read
    from tests.test_memory_reading_follows_delivery import read

    rooms, _rows = _install(tmp_path)
    store, alpha = ChronicleStore(tmp_path), str(rooms["alpha"])
    main = [say(tmp_path, 30 + n, f"word {n}") for n in range(5)]
    a = [say(tmp_path, 40 + n, f"alpha {n}", room=int(alpha)) for n in range(2)]
    held = mind_page(tmp_path, 1, main[0], main[1], "The page it will hold.")
    cited = mind_page(tmp_path, 1, main[2], main[2], "The page it only cites.")
    reader = ctx_for(tmp_path, "reader01")
    plain = {"story": _memory_read(reader, story=True), "room": _memory_read(reader, room_id="1"),
             "page": _memory_read(reader, members=True, node_id=held), "view": story_of(tmp_path)[2]}
    assert plain["story"].startswith("My story: ") and " pages, parts and accounts; " in plain["story"]
    assert "[telling " not in plain["room"] and "under my telling" not in plain["room"] and "tellings over its rows" not in plain["view"]
    ctx = ctx_for(tmp_path, "wide0001")
    for n, page in enumerate((held, cited)):
        read(ctx, call_id=f"p{n}", node_id=page)
    read_rows(ctx, 1, main[3], main[4], "r1")
    read_rows(ctx, alpha, a[0], a[1], "ra")
    told = tell(ctx, text="Main and alpha, told once.", over=[held, span(main[3], main[4]), span(a[0], a[1], alpha)],
                cite=[cited], told=tag(main[3], main[4], *a))["node_id"]
    # story=true lists it among the story's records and counts what it holds as not drawn.
    listing = _memory_read(reader, story=True)
    assert " pages, parts, accounts and tellings; " in listing and "1 records told by accounts or held by tellings, not drawn" in listing
    assert f"; telling; memory_read(node_id='{told}')" in listing and f"memory_read(node_id='{held}')" not in listing
    # A room's listing knows the kind and names the holder of a held record; the cited page keeps its place.
    room = _memory_read(reader, room_id="1")
    header = next(line for line in room.split("\n") if line.startswith(f"[telling {told}; room 1; "))
    assert "stands over 4 rows of 2 rooms and 1 records, " in header
    assert f"under my telling {told}" in next(line for line in room.split("\n") if line.startswith(f"[page {held}; "))
    assert "under my telling" not in next(line for line in room.split("\n") if line.startswith(f"[page {cited}; "))
    # members of a room: the telling among its acting records; in the other room it took rows of, as recorded elsewhere.
    in_main = _memory_read(reader, members=True, room_id="1")
    line = next(line for line in in_main.split("\n") if line.startswith(f"- telling {told} [room:1; "))
    assert "stands over 4 rows of 2 rooms and 1 record" in line and f"under it: memory_read(members=true, node_id='{told}')" in line
    assert f"under my telling {told}" in next(line for line in in_main.split("\n") if line.startswith(f"- page {held} ["))
    assert f"- telling {told} [recorded in room:1, seals rows of room:{alpha}; " in _memory_read(reader, members=True, room_id=alpha)
    # members under the telling: its rows by room with their readers, then the records it holds and cites by id.
    under = _memory_read(reader, members=True, node_id=told)
    assert under.startswith(f"members of telling {told} (room:1): it stands over rows (room:1 2 recorded, 2 found, 0 missing; "
                            f"room:{alpha} 2 recorded, 2 found, 0 missing) and 0 notes")
    assert "; then 1 record it holds and 1 record it cites, which keep their place, each at the version it froze" in under
    assert f"- sealed rows of room:{alpha}: 2 rows, " in under and (
        f"memory_read(room_id='{alpha}', rows=true, from='{_addr(a[0])}', to='{_addr(a[1])}')") in under
    assert f"memory_read(room_id='1', rows=true, from='{_addr(main[3])}', to='{_addr(main[4])}')" in under
    assert f"holds revision {held}" in under and f"memory_read(node_id='{held}', revision='{held}')" in under
    assert f"cites revision {cited}" in under
    assert _memory_read(reader, members=True, node_id=held) == plain["page"]  # a page's own listing is unchanged
    # Its rows are read back within the bounds its write recorded for each room, never the room whole.
    from ouroboros import chat_chain

    asked, real = [], chat_chain.iter_room_rows
    monkeypatch.setattr(chat_chain, "iter_room_rows", lambda root, room, **bounds: (asked.append((str(room), bounds)), real(root, room, **bounds))[1])
    assert _memory_read(reader, members=True, node_id=told) == under
    assert asked[:2] == [("1", {"from_addr": _addr(main[3]), "to_addr": _addr(main[4])}),
                         (alpha, {"from_addr": _addr(a[0]), "to_addr": _addr(a[1])})]
    assert all(bounds.get("from_addr") and bounds.get("to_addr") for _room, bounds in asked)  # the pages under it too
    monkeypatch.undo()
    # The view's room facts say that tellings stand over the room's rows.
    assert "; tellings over its rows: 1" in story_of(tmp_path)[2]
    # The extensions' reader returns it as the other story kinds: listed, dated, with what it holds as sources.
    entry = read_memory(tmp_path, "catalog", {"area": "records", "kinds": ["telling"]})["entries"][0]
    assert (entry["id"], entry["kind"], entry["status"]) == (told, "telling", "final") and entry["period"] and "over" in entry
    story = {item["id"]: item for item in read_memory(tmp_path, "catalog", {"area": "story"})["entries"]}
    assert story[told]["scope"] == "across" and story[told]["holds"]["records"] == 1 and story[held]["told_by"] == told
    address = {"kind": "record", "id": told}
    sources = read_memory(tmp_path, "catalog", {"area": "relations", "address": address, "relation": "sources"})
    assert sources["count"] == 1 and (sources["entries"][0]["id"], sources["entries"][0]["revision"]) == (held, held)
    assert sources["entries"][0]["later_corrections"]["count"] == 0
    assert store.correct(held, "Corrected after the telling.", shared.MIND).ok
    sources = read_memory(tmp_path, "catalog", {"area": "relations", "address": address, "relation": "sources"})
    assert sources["entries"][0]["later_corrections"]["count"] == 1
    held_entry = read_memory(tmp_path, "catalog", {"area": "records", "room_id": "1", "kinds": ["page"]})["entries"]
    assert {item["id"]: item.get("held_by") for item in held_entry} == {held: told, cited: None}
    # Withdrawn, it holds nothing and says what it once stood over.
    assert store.decide(told, False, shared.MIND, "told wrongly").ok
    assert f"members of telling {told} (room:1), withdrawn: it formerly stood over " in _memory_read(reader, members=True, node_id=told)
    assert _memory_read(reader, story=True).split("\n")[0].split(";")[0] == plain["story"].split("\n")[0].split(";")[0]


def test_the_gates_composition_names_tellings_apart_and_a_story_without_one_has_no_such_kind(tmp_path):
    from ouroboros.context_view_facts import _story_kind, kind_chars

    rooms, _rows = _install(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    mind_page(tmp_path, 1, rows[0], rows[1], "A page beside it.")
    before = kind_chars(story_of(tmp_path)[0])[0]
    assert "tellings" not in before and before["pages whole"] > 0
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, rows[2], rows[3])
    told = tell(ctx, text="A telling of mine.", over=[span(rows[2], rows[3])])["node_id"]
    snapshot, text, _room = story_of(tmp_path)
    after = kind_chars(snapshot)[0]
    # Its block and the line break that joins it to what follows; the page beside it is counted as before.
    assert after["tellings"] == mv.json_chars(block(text, told) + "\n") and after["pages whole"] == before["pages whole"]
    # A run of several records keeps the name it had: one that holds a part is "parts", whatever stands first.
    page, part, telling = ({"kind": kind} for kind in ("page", "part", "telling"))
    run = {"kind": "story_records", "form": "count"}
    assert _story_kind({**run, "sources": [page, part, telling]}) == _story_kind({**run, "sources": [part]}) == "parts"
    assert _story_kind({**run, "sources": [page, telling]}) == "tellings"
    assert _story_kind({**run, "sources": [page]}) == "pages by opening, address or count"


def test_a_retold_section_under_a_telling_counts_as_folded_and_is_open_again_when_the_telling_is_withdrawn(tmp_path):
    """A legacy section an acting telling holds is folded exactly as a part's member is: no story entry, counted by
    the old memory's progress, off its room's page, which still names the telling; a storyless view keeps it."""
    from tests.test_memory_reading_follows_delivery import read
    from tests.test_memory_view_day0 import _role

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    section, nanny = "legacy-b00-r1", {"id": "nan9", "type": "task", "chat_id": 1}

    def progress(snapshot):
        return tuple(snapshot.legacy_blocks[key] for key in ("folded", "total", "open_records"))

    before, story_before, _room = story_of(tmp_path)
    assert "Old Main talk." in story_before and "told_by" not in entry_of(before, section)
    assert progress(before) == (0, 1, 1) and "retold records are still open" in story_before
    ctx = ctx_for(tmp_path, "close001")
    read(ctx, call_id="l0", node_id=section)
    told = tell(ctx, text="The old Main talk, in my own words.", over=[section])["node_id"]
    snapshot, text, room = story_of(tmp_path)
    assert store.holder_of(section) == told and section not in {entry["id"] for entry in snapshot.story}
    assert progress(snapshot) == (1, 1, 0) and "retold records are still open" not in text
    assert "Old Main talk." not in text and "Old Main talk." not in room and "The old Main talk, in my own words." in text
    assert "- stands in place of 1 record; each with its reader, one read below" in block(text, told)
    assert snapshot.room["told"][0]["tellings"] == [told] and snapshot.room["told"][0]["count"] == 1
    assert f"told in my story by my telling {told}; memory_read(room_id='1')" in room
    # A view without a story has no telling to find it under: it keeps the section on its room's page.
    kept, _story, kept_room = story_of(tmp_path, nanny, **_role("nanny"))
    assert "Old Main talk." in kept_room and kept.room["told"] == []
    assert store.decide(told, False, shared.MIND, "told wrongly").ok
    again, story_again, _room = story_of(tmp_path)
    assert story_again == story_before and progress(again) == (0, 1, 1)


def test_a_storyless_page_never_says_an_account_tells_what_a_telling_holds(tmp_path):
    """Review wave 1, carbon 4 (the label): a storyless nanny's room page was said to print, for a retold section a
    telling holds, "told in my story by my account <the telling's id>". It prints no such line: without a story it
    has no teller to name, keeps the section and a held page with their words, and lists the telling itself."""
    from tests.test_memory_reading_follows_delivery import read
    from tests.test_memory_view_day0 import _role

    _install(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    page = mind_page(tmp_path, 1, rows[0], rows[1], "A page of Main.")
    section = "legacy-b00-r1"
    ctx = ctx_for(tmp_path, "close001")
    for n, ident in enumerate((section, page)):
        read(ctx, call_id=f"r{n}", node_id=ident)
    told = tell(ctx, text="Old Main and its page, in my words.", over=[section, page])["node_id"]
    snapshot, _story, room = story_of(tmp_path, {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    assert snapshot.room["told"] == [] and "told in my story by" not in room and "my account" not in room
    assert "Old Main talk." in room and "A page of Main." in room and "Old Main and its page, in my words." in room
    assert told in {item["id"] for item in snapshot.room["under_parts"]}
    # With a story the room names the telling as the teller, by its own word.
    _snapshot, _text, own = story_of(tmp_path)
    assert f"told in my story by my telling {told};" in own and "by my account" not in own


def test_the_texts_a_model_reads_about_the_kinds_say_what_the_writers_and_readers_do(tmp_path):
    """Review wave 1's list of texts that had stopped being true, each checked against the behaviour it describes:
    an account's unnamed source revision, how a record is said anew, what ``story=true`` lists, what a correction
    may target, and the name of the story's counted list. Each description is no longer than it was."""
    import json

    from ouroboros import memory_floor as mf
    from ouroboros.chronicle_lead import LEAD_RULE
    from ouroboros.chronicle_store import KINDS
    from ouroboros.memory_fold_receipt import unmarked_fact
    from ouroboros.tools.chronicle import _chronicle_write, _memory_read, chronicle_tools
    from tests.test_memory_reading_follows_delivery import read

    tools = {entry.name: entry.schema for entry in chronicle_tools()}
    write, reader = (tools[name]["parameters"]["properties"] for name in ("chronicle_write", "memory_read"))
    sizes = {name: len(json.dumps(schema, ensure_ascii=False)) for name, schema in tools.items()}
    assert sizes["chronicle_write"] <= 9065 and sizes["memory_read"] <= 5325  # their sizes before these words changed
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(3)]
    page = mind_page(tmp_path, 1, rows[0], rows[0], "A page.")
    ctx = ctx_for(tmp_path, "close001")
    read(ctx, call_id="p0", node_id=page)
    fixed = store.correct(page, "A page, corrected after I read it.", shared.MIND).record["id"]
    # sources: an unnamed revision is the one I read, and a telling is a source like any record.
    assert "default the current one" not in write["sources"]["description"] and "telling" in write["sources"]["description"]
    read_rows(ctx, 1, rows[1], rows[1])
    told = tell(ctx, text="A telling.", over=[span(rows[1], rows[1])])["node_id"]
    account = json.loads(_chronicle_write(ctx, kind="account", text="An account.", sources=[page, told]))
    assert account["ok"] and [src["revision"] for src in store.get(account["node_id"])["sources"]] == [page, told] != [fixed, told]
    # The lead rule names each kind that can stand by its first sentence, all of them in one sentence and no other.
    can = {kind for kind in KINDS if unmarked_fact({"kind": kind})}
    assert {kind for kind in KINDS if f"{kind}'s" in LEAD_RULE} == can >= {"telling", "account"}
    assert tools["chronicle_write"]["description"].count("first sentence is its lead") == 1
    # kind: a record is said anew by a telling over it (a part refuses a telling and an account).
    assert "fold it into a part over it" not in write["kind"]["description"] and "a telling over it" in write["kind"]["description"]
    # story=true lists tellings, and says so.
    assert "telling" in reader["story"]["description"] and f"telling; memory_read(node_id='{told}')" in _memory_read(ctx, story=True)
    # correction: a telling and an account are corrected like the older kinds, and the hint names them.
    hint = _chronicle_write(ctx, kind="correction", text="x")
    assert "TOOL_ARG_ERROR" in hint and "telling" in hint and "account" in hint
    assert json.loads(_chronicle_write(ctx, kind="correction", target_id=told, text="A telling, corrected."))["ok"]
    # The counted list is named for what it counts.
    snapshot, _text, _room = story_of(tmp_path)
    listed = lambda *ids: mv.render_story(snapshot, mf._elements(snapshot).level({*(("F5", ident) for ident in ids), ("F5a", "story")}))  # noqa: E731
    assert "2 older pages, parts and tellings by address, " in listed(told, page)
    assert "1 older pages and parts by address, " in listed(page) and "older pages, parts and tellings" not in listed(page)


def test_the_storys_line_of_counts_counts_every_acting_telling_and_none_once_they_are_withdrawn(tmp_path):
    from tests.test_memory_reading_follows_delivery import read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]

    def counts():
        return next(line for line in story_of(tmp_path)[1].split("\n") if line.startswith("Pages sealed by me: "))

    plain = counts()
    assert "tellings" not in plain
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, rows[0], rows[3])
    first = tell(ctx, text="The first telling.", over=[span(rows[0], rows[1])])["node_id"]
    read(ctx, call_id="t0", node_id=first)
    second = tell(ctx, text="A telling over the first.", over=[first, span(rows[2], rows[3])])["node_id"]
    # The one another telling holds still acts and is counted, as a folded page is counted among the pages.
    assert store.holder_of(first) == second and counts() == plain[:-1] + "; tellings: 2."
    assert store.decide(second, False, shared.MIND, "told wrongly").ok
    assert counts() == plain[:-1] + "; tellings: 1."
    assert store.decide(first, False, shared.MIND, "told wrongly").ok
    assert counts() == plain  # none left: the line is the bytes it was


# --- the Models page memory counter prices a telling as a start draws it ----------------------------------------

def test_the_main_memory_counter_prices_a_tellings_words_and_not_what_it_holds(tmp_path, monkeypatch):
    """The counter (``memory_budget``) builds its memory envelope from the view's own renderer at the gate's
    shortest telling, so a journal that holds a telling is priced by what a start sends: the telling whole with its
    line and the story's two telling lines, and nothing of the page it holds."""
    from ouroboros import config, memory_budget, memory_floor as mf
    from ouroboros.loop_messages import _extract_plain_text_from_content
    from ouroboros.memory import Memory

    repo = __import__("pathlib").Path(__file__).resolve().parents[1]
    monkeypatch.setattr(config, "REPO_DIR", repo)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    memory = Memory(tmp_path, repo)
    memory.identity_path().parent.mkdir(parents=True)
    memory.identity_path().write_text("Synthetic identity", encoding="utf-8")
    memory.scratchpad_path().write_text("Synthetic scratchpad", encoding="utf-8")
    store = ChronicleStore(tmp_path)
    store.ensure_activated(wait=True)
    page = store.publish_page(room_id="1", text="THE PAGE A TELLING HOLDS.", author=shared.MIND,
                              covers={"rows": ["r1"], "count": 1, "mode": "range", "stream_span": [1, 1]})
    assert page.ok, page

    def memory_text():
        captured = memory_budget._capture(tmp_path, {})
        variants = list(memory_budget._variants(*captured, None, window_tokens=80_000))
        with_memory, without = ("\n".join(_extract_plain_text_from_content(row.get("content")) for row in variants[n][0])
                                for n in (2, 1))
        return captured[1]["memory_view"], captured[1]["registry"]._ctx._budget_memory_view[2], with_memory, without

    _snapshot, before, plain, _without = memory_text()
    assert "THE PAGE A TELLING HOLDS." in plain and tellings.ORDER_LINE not in plain
    told = store.publish_telling(room_id="1", text="MY TELLING OVER THAT PAGE.", author=shared.MIND,
                                 tellings=[page.record["id"]], rooms={"1": ["r2"]})
    assert told.ok, told
    snapshot, receipt, with_memory, without = memory_text()
    story = mv.render_story(snapshot, mf.telling_level(snapshot))
    for words in ("MY TELLING OVER THAT PAGE.", tellings.ORDER_LINE, "- stands in place of 1 row of 1 room and 1 record;",
                  "; tellings: 1."):
        assert words in story and words in with_memory and words not in without, words
    assert "THE PAGE A TELLING HOLDS." not in story and "THE PAGE A TELLING HOLDS." not in with_memory
    # The receipt's story size is the size of that text, counted once: no second count of a telling beside it.
    assert receipt["blocks"]["story_tokens"] == mf.view_tokens(story) != before["blocks"]["story_tokens"]


# --- a long chain of continuing tellings ---------------------------------------------------------------------------

def test_a_chain_of_continuing_tellings_deeper_than_the_interpreters_stack_reads_whole(tmp_path, monkeypatch):
    """Each close of a continuing matter stands over the telling before it and the rows since. The chain has no
    maximum depth: a start, the exact reader, the members listing and the extensions' reader all read a chain
    deeper than the interpreter's stack, and the newest telling's period reaches back to the first row."""
    import sys

    from ouroboros.memory_reader import read_memory
    from ouroboros.tools.chronicle import _memory_read

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    depth, previous, ids = sys.getrecursionlimit() + 100, None, []
    for n in range(depth):
        stamp = f"2026-10-{1 + n // 1440:02d}T{n // 60 % 24:02d}:{n % 60:02d}:00+00:00"
        result = store.publish_telling(
            room_id="1", text=f"The matter as it stands after close {n}.", author=shared.MIND, rooms={"1": [f"row-{n}"]},
            tellings=[previous] if previous else [],
            scope={"conversations": ["main"], "stream_span": [100 + n, 100 + n],
                   "ts_span": {"start": stamp, "end": stamp, "incomplete": False}})
        assert result.ok, result
        previous = result.record["id"]
        ids.append(previous)
    from ouroboros import memory_inventory

    read, member = [], memory_inventory._member
    monkeypatch.setattr(memory_inventory, "_member", lambda *args: (read.append(1), member(*args))[1])
    snapshot, text, _room = story_of(tmp_path)
    assert snapshot.active, snapshot.store_status
    assert depth - 1 <= len(read) < 2 * depth  # each telling's one member is read once a capture, not once a holder above it
    top = entry_of(snapshot, ids[-1])
    assert [entry["id"] for entry in snapshot.story if entry["kind"] == "telling" and not entry.get("told_by")] == [ids[-1]]
    assert top["source_period"]["start"].startswith("2026-10-01T00:00") and f"close {depth - 1}." in block(text, ids[-1])
    assert entry_of(snapshot, ids[0])["told_by"] == ids[1] and snapshot.legacy_blocks["tellings"] == depth
    ctx = ctx_for(tmp_path, "reader01")
    document = _memory_read(ctx, node_id=ids[-1])
    assert document.startswith(f"[telling {ids[-1]}; room 1; ") and "2026-10-01T00:00:00+00:00–" in document.split("\n", 1)[0]
    assert f"members of telling {ids[-1]} (room:1): it stands over " in _memory_read(ctx, members=True, node_id=ids[-1])
    [entry] = read_memory(tmp_path, "catalog", {"area": "records", "kinds": ["telling"], "limit": 1,
                                                 "cursor": f"s{store.get(ids[-2])['sequence']}"})["entries"]
    assert entry["id"] == ids[-1] and entry["source_period"]["start"].startswith("2026-10-01T00:00")
