"""``chronicle_write(kind='telling')`` at the tool's own seam, with a real reading record.

Every author meets one read floor, and so does every kind: a telling, and a new page, part, account or shown
selection, takes what its author was shown whole or read (exact reads an accepted
request delivered, a view's whole rows, its own work's rows and opening, a finished work's rows through a gist it
was carried whole), leaves the rest where it stood with the exact reader, and never takes what another acting record
holds. A delegated focus's telling is its draft, or an offer over a record the mind wrote. Each rule in both
directions; no test calls a model or the network.
"""
from __future__ import annotations

import contextlib
import json

import pytest

from ouroboros import chat_chain, memory_coverage as coverage, memory_floor as mf, memory_reading as reading, memory_view as mv
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.tools.chronicle import _chronicle_write, _memory_read, publish_covered_page
from ouroboros.tools.registry import ToolContext
from tests import _memory_inventory_shared as shared
from tests._chronicle_busy import WRITER, _Pauses, _work
from tests.test_memory_reading_follows_delivery import _append, _ctx, _finish, read
from tests.test_memory_view_room import MAIN_TASK, _addr, _install, _ts, _view

CHILD = {"delegation_role": "subagent", "parent_task_id": "root0001", "root_task_id": "root0001"}


def ctx_for(root, task="root0001", room=1, meta=None):
    return ToolContext(repo_dir=root, drive_root=root, task_id=task, current_chat_id=room,
                       **({"task_metadata": dict(meta)} if meta else {}))


def tell(ctx, **args):
    """A telling's answer, with the lists its record keeps (``over.left``, ``over.through_gist``): the answer of a saved
    one says them in words, once; a refusal carries its own."""
    told = json.loads(_chronicle_write(ctx, kind="telling", **args))
    if not told["ok"]:
        return told
    assert not {"left", "through_gist"} & set(told), told
    over = ChronicleStore(ctx.drive_root).get(told["node_id"])["over"]
    return {**told, **{name: over[name] for name in ("left", "through_gist") if over.get(name)}}


def say(root, minute, text, room=1, **extra):
    row = shared.msg(_ts(minute), text, chat_id=room, **extra)
    _append(root, row)
    return row


def sha(row):
    return chat_chain.row_address(row)["row_sha256"]


def tag(*rows):
    """How my call names my human's messages as told: the ``#…`` that ends each printed address."""
    return ["#" + sha(row)[:12] for row in rows]


def whole(*rows):
    """My human's messages quoted whole: how a helper, whose names count nothing, tells one."""
    return [{"address": _addr(row), "text": row["text"], "speaker": "human"} for row in rows]


def read_rows(ctx, room, first, last, call="rows1"):
    read(ctx, call_id=call, room_id=str(room), rows=True, **{"from": _addr(first), "to": _addr(last)})


def mind_page(root, room, first, last, text="An earlier telling."):
    result = publish_covered_page(root, ChronicleStore(root), shared.MIND, str(room), text,
                                  {"from": _addr(first), "to": _addr(last)})[0]
    assert result.ok, result
    return result.record["id"]


def journal(root):
    return ChronicleStore(root).log_path.read_bytes()


def tops(store, room):
    return [r["id"] for r in store.room_records(str(room), kinds=("page", "part", "telling")) if not store.holder_of(r["id"])]


def test_a_close_continues_a_told_matter_and_leaves_what_its_author_did_not_read(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}", direction="in" if n % 2 == 0 else "out") for n in range(4)]
    earlier = mind_page(tmp_path, 1, rows[0], rows[1])
    ctx = ctx_for(tmp_path, "close001")
    standing = tops(store, 1)
    # Nothing read yet: the explicit record and the open rows are left, each with its reader, and nothing is written.
    before = journal(tmp_path)
    refused = tell(ctx, text="The matter as it stands.", over=[earlier, {"to": _addr(rows[3])}])
    assert (refused["ok"], refused["reason"]) == (False, "not_read") and journal(tmp_path) == before
    assert {"id": earlier, "kind": "page", "reader": f"memory_read(node_id='{earlier}')"} in refused["left"]["unread"]
    read(ctx, call_id="n1", node_id=earlier)
    read_rows(ctx, 1, rows[2], rows[3])
    told = tell(ctx, text="The matter as it stands now.", over=[earlier, {"to": _addr(rows[3])}], told=tag(rows[2]))
    facts = told["through_gist"]["host_facts"]["count"]  # the room's older works had ended: their host facts go beside the words
    assert told["ok"] and told["kind"] == "telling" and told["records"] == 1 and told["rows"] == 2 + facts
    record = store.get(told["node_id"])
    assert list(record["over"]["rooms"]) == ["1"] and [ref for ref in record["over"]["rooms"]["1"] if ref in map(sha, rows)] == [
        sha(rows[2]), sha(rows[3])]
    assert [ref["id"] for ref in record["over"]["tellings"]] == [earlier] and store.holder_of(earlier) == told["node_id"]
    # The open rows it was not shown stay open and are counted with their reader; the story's top count is unchanged.
    unread = [item for item in record["over"]["left"]["unread"] if item.get("room") == "1"]
    assert unread and unread[0]["count"] >= 1 and unread[0]["reader"].startswith("memory_read(room_id='1', rows=true, from=")
    assert sha(rows[2]) in store.sealed_row_refs("1") and len(tops(store, 1)) == len(standing)
    assert "left where it stood (not shown to me whole nor read)" in told["effect"] and "advice" not in told["effect"]
    # The reader prints what it stands over; the same call again is its first receipt and no new journal line.
    assert f"page {earlier} (revision {earlier})" in _memory_read(ctx, node_id=told["node_id"])
    after = journal(tmp_path)
    again = tell(ctx, text="The matter as it stands now.", over=[earlier, {"to": _addr(rows[3])}], told=tag(rows[2]))
    assert (again["reason"], again["node_id"], again["effect"]) == ("unchanged", told["node_id"], told["effect"])
    assert journal(tmp_path) == after


def test_one_telling_takes_rows_and_pages_of_several_rooms_and_never_what_another_holds(tmp_path):
    rooms, _rows = _install(tmp_path)
    store = ChronicleStore(tmp_path)
    alpha, beta = rooms["alpha"], rooms["beta"]
    a = [say(tmp_path, 30 + n, f"alpha {n}", room=alpha) for n in range(4)]
    b = [say(tmp_path, 40 + n, f"beta {n}", room=beta) for n in range(4)]
    pages = [mind_page(tmp_path, alpha, a[0], a[1], "Alpha's page."), mind_page(tmp_path, beta, b[0], b[1], "Beta's page.")]
    ctx = ctx_for(tmp_path, "wide0001")
    for n, page in enumerate(pages):
        read(ctx, call_id=f"p{n}", node_id=page)
    read_rows(ctx, alpha, a[2], a[3], "ra")
    read_rows(ctx, beta, b[2], b[3], "rb")
    over = [*pages, {"room_id": str(alpha), "from": _addr(a[2]), "to": _addr(a[3])},
            {"room_id": str(beta), "from": _addr(b[2]), "to": _addr(b[2])}]
    told = tell(ctx, text="Alpha and beta, told once.", over=over, room_id="1", told=tag(a[2], a[3], b[2]))
    assert told["ok"] and told["rooms"] == sorted([str(alpha), str(beta)]) and told["records"] == 2 and "left" not in told
    assert store.get(told["node_id"])["room_id"] == "1" and store.held_members(told["node_id"]) == pages
    assert sha(b[3]) not in store.sealed_row_refs(str(beta))  # a row no selector named stays open
    # Another focus that read the same things: what the first telling holds is left with its id, the free row is taken.
    other = ctx_for(tmp_path, "wide0002")
    read(other, call_id="p0", node_id=pages[0])
    read_rows(other, beta, b[2], b[3], "rb")
    held = tell(other, text="Alpha again.", over=[pages[0], {"room_id": str(beta), "from": _addr(b[2]), "to": _addr(b[2])}])
    assert (held["ok"], held["reason"], held["conflict_ids"]) == (False, "already_held", [told["node_id"]])
    mixed = tell(other, text="What was left of beta.", room_id=str(beta), told=tag(b[3]),
                 over=[pages[0], {"room_id": str(beta), "from": _addr(b[2]), "to": _addr(b[3])}])
    assert mixed["ok"] and mixed["rows"] == 1 and mixed["records"] == 0
    left = mixed["left"]["held"]
    assert {"id": pages[0], "kind": "page", "holder": told["node_id"]} in left
    assert any(item.get("room") == str(beta) and item["holder"] == told["node_id"] and item["count"] == 1 for item in left)
    assert f"holder: {told['node_id']}" in mixed["effect"]
    # To take what is held one stands over its holder.
    read(other, call_id="t1", node_id=told["node_id"])
    assert tell(other, text="Over the wide telling.", over=[told["node_id"]])["ok"]


def test_a_retelling_of_two_standing_accounts_holds_them_and_the_walk_finds_what_they_tell(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    pages = [mind_page(tmp_path, 1, rows[0], rows[1], "First."), mind_page(tmp_path, 1, rows[2], rows[3], "Second.")]
    accounts = []
    for page in pages:
        account = store.publish_account(room_id="1", text=f"Account over {page}.", sources=[page], author=shared.MIND).record["id"]
        assert store.select_account(account, replaces=[page], author=shared.MIND, reason="told").ok
        accounts.append(account)
    ctx = ctx_for(tmp_path, "retell01")
    read(ctx, call_id="a0", node_id=accounts[0])
    one = tell(ctx, text="Both stretches as one.", over=accounts)
    assert one["ok"] and one["records"] == 1  # the account it did not read is left and named
    assert {"id": accounts[1], "kind": "account", "reader": f"memory_read(node_id='{accounts[1]}')"} in one["left"]["unread"]
    read(ctx, call_id="a1", node_id=accounts[1])
    read(ctx, call_id="t0", node_id=one["node_id"])
    both = tell(ctx, text="Both stretches as one, whole.", over=[one["node_id"], accounts[1]])
    assert both["ok"] and store.held_members(both["node_id"]) == [one["node_id"], accounts[1], accounts[0], pages[1], pages[0]]


def test_a_telling_records_the_conversations_it_stands_over_and_what_lies_across_them(tmp_path):
    """The scope is a fact of the write (``over.scope``): rooms of one place conversation share its key, Main and a
    Project are their own, a held record adds its room's, a held telling the ones it recorded, an account lies
    across. Nothing is guessed later from rooms whose rows are sealed by then."""
    from tests.test_chronicle_tools import _github_row

    rooms, _rows = _install(tmp_path)
    store, alpha = ChronicleStore(tmp_path), str(rooms["alpha"])
    issues = [_github_row("repo.1", "i1", 1, "first issue"), _github_row("repo.1", "i2", 2, "second issue"),
              _github_row("repo.2", "i9", 3, "another repository")]
    for row in issues:
        _append(tmp_path, row)
    i1, i2, other = (str(row["chat_id"]) for row in issues)
    main = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    a = [say(tmp_path, 40 + n, f"alpha {n}", room=int(alpha)) for n in range(2)]
    page = mind_page(tmp_path, 1, main[0], main[0], "Main's page.")
    ctx = ctx_for(tmp_path, "scope001")

    def scope_of(told):
        assert told["ok"], told
        return store.get(told["node_id"])["over"]["scope"]

    def one(room, row):
        return {"room_id": room, "from": _addr(row), "to": _addr(row)}

    for n, (room, row) in enumerate(((i1, issues[0]), (i2, issues[1]), (other, issues[2]), ("1", main[1]), ("1", main[2]),
                                     ("1", main[3]), (alpha, a[0]), (alpha, a[1]))):
        read_rows(ctx, room, row, row, f"r{n}")
    read(ctx, call_id="p0", node_id=page)
    positions = {address["row_sha256"]: pos for room in (i1, i2) for address, _row, pos in chat_chain.iter_room_rows(tmp_path, room)}
    # Two threads of one repository are two rooms and one conversation; the rows' span is theirs.
    place = tell(ctx, text="The repository so far.", room_id=i1, over=[one(i1, issues[0]), one(i2, issues[1])])
    assert place["rooms"] == sorted([i1, i2])
    scope = scope_of(place)
    assert scope["conversations"] == ["github:me:repo.1"] and "across" not in scope
    assert scope["stream_span"] == [positions[sha(issues[0])], positions[sha(issues[1])]]
    assert (scope["ts_span"]["start"], scope["ts_span"]["end"]) == (issues[0]["ts"], issues[1]["ts"])
    assert scope["rooms"] == {room: {"from": _addr(row), "to": _addr(row)} for room, row in ((i1, issues[0]), (i2, issues[1]))}
    # A held page adds its room's conversation; Main and a Project are their own; no rows taken, no span.
    held = tell(ctx, text="Main's page again.", over=[page])
    assert scope_of(held) == {"conversations": ["main"]}
    both = tell(ctx, text="Main and alpha.", over=[one("1", main[1]), one(alpha, a[0])], told=tag(main[1], a[0]))
    assert scope_of(both)["conversations"] == sorted(["main", f"project:{alpha}"])
    # A telling under it gives the conversations it recorded: with another repository it stands over two.
    read(ctx, call_id="t0", node_id=place["node_id"])
    wide = tell(ctx, text="Both repositories.", room_id=other, over=[place["node_id"], one(other, issues[2])])
    assert scope_of(wide)["conversations"] == ["github:me:repo.1", "github:me:repo.2"]
    # An account belongs to no one conversation: it is named, and so is a telling over the telling that holds it.
    account = store.publish_account(room_id="1", text="An account.", sources=[page], author=shared.MIND).record["id"]
    read(ctx, call_id="a0", node_id=account)
    over_account = tell(ctx, text="The account, retold.", over=[account, one("1", main[2])], told=tag(main[2]))
    assert scope_of(over_account)["conversations"] == ["main"] and scope_of(over_account)["across"] == [account]
    read(ctx, call_id="t1", node_id=over_account["node_id"])
    nested = tell(ctx, text="And once more.", over=[over_account["node_id"], one("1", main[3])], told=tag(main[3]))
    assert scope_of(nested)["conversations"] == ["main"] and scope_of(nested)["across"] == [account]
    # A telling from before the fact records none: one over it names it as lying across, never a guess.
    plain = store.publish_telling(room_id=alpha, text="Written before the fact.", author=shared.MIND,
                                  rooms={alpha: [sha(a[1])]})
    assert plain.ok and "scope" not in plain.record["over"]
    read(ctx, call_id="t2", node_id=plain.record["id"])
    over_plain = tell(ctx, text="Over the old one.", room_id=alpha, over=[plain.record["id"]])
    assert scope_of(over_plain) == {"conversations": [], "across": [plain.record["id"]]}


def test_a_receipt_says_what_others_hold_in_one_line_a_room_and_the_telling_keeps_every_run(tmp_path):
    """A selector over rows that many tellings hold answered with a line and a JSON entry for each run, up to 90
    thousand characters, and what its author could still act on lay among them. Now each room is one line that names
    every holder; the telling's own reader keeps each run's addresses; a refusal, which saves nothing to read back,
    returns its lists whole."""
    _install(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(9)]
    first, ctx = ctx_for(tmp_path, "first001"), ctx_for(tmp_path, "close001")
    read_rows(first, 1, rows[0], rows[7])
    read_rows(ctx, 1, rows[0], rows[7])
    span = {n: {"from": _addr(rows[n]), "to": _addr(rows[n])} for n in range(0, 8, 2)}
    holders = sorted(tell(first, text=f"Word {n}.", over=[each], told=tag(rows[n]))["node_id"] for n, each in span.items())
    told = json.loads(_chronicle_write(ctx, kind="telling", text="Every other word.", told=tag(*rows),
                                       over=[{"from": _addr(rows[0]), "to": _addr(rows[8])}]))
    assert told["ok"] and told["rows"] == 4 and not {"left", "through_gist"} & set(told)
    unread = f"memory_read(room_id='1', rows=true, from='{_addr(rows[8])}', to='{_addr(rows[8])}')"
    assert [line for line in told["effect"].split("\n") if line.startswith("left where it stood")] == [
        f"left where it stood (not shown to me whole nor read): 1 row of room 1; reader: {unread}",
        f"left where it stood (held by another acting record): 4 rows of room 1 under 4 records: {', '.join(holders)}; "
        f"every run of them: memory_read(node_id='{told['node_id']}')"]
    document = _memory_read(ctx, node_id=told["node_id"])
    assert all(f'"from": "{each["from"]}"' in document for each in span.values())
    refused = tell(ctx, text="Word 0 again.", over=[span[0]])
    assert (refused["reason"], refused["left"]["held"][0]["from"]) == ("already_held", _addr(rows[0]))
    # Everything else keeps a line of its own: what is running, what does not act, what named nothing, a record or a
    # note another record holds.
    from ouroboros.memory_fold_receipt import _left_lines

    assert _left_lines("t1", {"held": [{"id": "p1", "kind": "page", "holder": "h1"}, {"id": "n1", "kind": "note", "holder": "h2"}],
                              "running": [{"room": "7", "count": 2, "from": "a", "to": "b", "reader": "read(a, b)"}],
                              "not_acting": [{"id": "p2", "kind": "page", "why": "withdrawn"}],
                              "empty": [{"selector": "{}", "why": "no open row"}]}) == [
        "left where it stood (running work): 2 rows of room 7; reader: read(a, b)",
        "left where it stood (not acting): page p2; why: withdrawn",
        "left where it stood (named nothing): selector {}; why: no open row",
        "left where it stood (held by another acting record): page p1; holder: h1",
        "left where it stood (held by another acting record): note n1; holder: h2"]


def test_the_same_call_again_after_reading_what_it_left_says_which_telling_it_wrote_and_how_to_take_more(tmp_path):
    """A receipt names what was left with its reader; the natural next step is to read it and repeat the call. The
    repeat is the first telling, by design: its reply says so in words, with that telling's id and that more is
    taken by a new telling standing over it. A first write says nothing of the kind."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, rows[0], rows[1])
    call = {"text": "The matter as it stands.", "over": [{"from": _addr(rows[0]), "to": _addr(rows[3])}], "told": tag(*rows)}
    first = tell(ctx, **call)
    assert first["ok"] and first["rows"] == 2 and first["left"]["unread"][0]["count"] == 2 and "repeated" not in first
    read_rows(ctx, 1, rows[2], rows[3], "rows2")  # what the receipt's reader named
    after = journal(tmp_path)
    again = tell(ctx, **call)
    assert (again["ok"], again["reason"], again["node_id"], again["rows"]) == (True, "unchanged", first["node_id"], 2)
    assert again["repeated"] == (
        f"this same call already wrote telling {first['node_id']}: nothing was written or taken now. To take more, "
        f"write a new telling that stands over {first['node_id']} and what is still open")
    assert journal(tmp_path) == after and sha(rows[2]) not in store.sealed_row_refs("1")
    more = tell(ctx, text="The matter, with what came after.",
                over=[first["node_id"], {"from": _addr(rows[2]), "to": _addr(rows[3])}], told=tag(rows[2], rows[3]))
    assert more["ok"] and (more["rows"], more["records"]) == (2, 1) and "repeated" not in more


def test_a_record_named_in_both_over_and_cite_is_refused_with_its_id_whichever_way_over_names_it(tmp_path):
    """To stand over a record and to cite it are opposite instructions: one takes it out of the common view, the
    other leaves it in its place. A call that gives both for one record is refused with that record's id, whether
    ``over`` names it by id or through its room's unheld records; nothing is written. Disjoint ones work."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(3)]
    page, other = (mind_page(tmp_path, 1, rows[n], rows[n], f"Page {n}.") for n in range(2))
    ctx = ctx_for(tmp_path, "close001")
    for n, record in enumerate(r["id"] for r in store.room_records("1", kinds=("page", "part", "legacy", "telling"))):
        read(ctx, call_id=f"r{n}", node_id=record)
    before = journal(tmp_path)
    for over in ([page], [{"id": page, "revision": page}], [{"tellings_of": {"room_id": "1"}}]):
        both = tell(ctx, text="Both at once.", over=over, cite=[page])
        assert (both["ok"], both["reason"], both["conflict_ids"]) == (False, "invalid", [page]), over
        assert "stood over or cited, not both" in both["detail"]
    assert journal(tmp_path) == before and store.holder_of(page) is None
    apart = tell(ctx, text="One taken, one cited.", over=[page], cite=[other])
    assert apart["ok"] and (apart["records"], apart["cites"]) == (1, 1)
    assert store.holder_of(page) == apart["node_id"] and store.holder_of(other) is None


def test_a_note_the_same_write_would_seal_is_not_also_cited_whether_named_or_taken_with_its_task(tmp_path):
    """A citation promises a record keeps its place; a sealed note leaves its room. A note is taken with its
    task's rows without being named (a close by ``task_ids``, or by a range that holds the task's rows), or by
    ``{note_ids}``: when the same call cites it, the call is refused with the note's id, as for a record named in
    both, and nothing is written or sealed. A close without the citation, a cited note the write does not take,
    and an unrelated citation beside a sealed note work."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30, "please count the crates"),
            say(tmp_path, 31, "counting", direction="out", task_id="close001", root_task_id="close001"),
            say(tmp_path, 32, "counted: 12", direction="out", task_id="close001", root_task_id="close001")]
    page = mind_page(tmp_path, 1, rows[0], rows[0], "A page.")
    ctx = ctx_for(tmp_path, "close001")
    note = json.loads(_chronicle_write(ctx, kind="note", text="Recount the blue crates."))["node_id"]
    elsewhere = json.loads(_chronicle_write(ctx_for(tmp_path, "other001"), kind="note", text="Another work's note."))["node_id"]
    read(ctx, call_id="p0", node_id=page)
    read(ctx, call_id="n1", node_id=elsewhere)
    before = journal(tmp_path)
    for over in ([{"task_ids": ["close001"]}], [{"from": _addr(rows[1]), "to": _addr(rows[2])}], [{"note_ids": [note]}]):
        both = tell(ctx, text="I counted the crates: 12.", over=over, cite=[note])
        assert (both["ok"], both["reason"], both["conflict_ids"]) == (False, "invalid", [note]), over
        assert "stood over or cited, not both" in both["detail"]
    assert journal(tmp_path) == before and f"note:{note}" not in store.sealed_row_refs("1")
    # The other direction: a cited note this write does not take keeps its place, beside an unrelated citation.
    closed = tell(ctx, text="I counted the crates: 12.", over=[{"task_ids": ["close001"]}], cite=[elsewhere, page])
    assert closed["ok"] and (closed["rows"], closed["cites"]) == (2, 2), closed
    sealed = store.sealed_row_refs("1")
    assert f"note:{note}" in sealed and f"note:{elsewhere}" not in sealed and store.holder_of(page) is None
    assert store.get(closed["node_id"])["over"]["rooms"] == {"1": [sha(rows[1]), sha(rows[2]), f"note:{note}"]}
    # And a note named for sealing beside an unrelated citation.
    named = tell(ctx, text="And the other work's note.", over=[{"note_ids": [elsewhere]}], cite=[page])
    assert named["ok"] and f"note:{elsewhere}" in store.sealed_row_refs("1")


def test_a_misspelt_key_inside_tellings_of_is_an_argument_error_and_never_the_writers_own_room(tmp_path):
    """``{tellings_of: {room_id}}`` takes a room's unheld records. A key the tool does not know inside it (``room``
    for ``room_id``, or a field meant to narrow the sweep) was ignored, and the sweep fell on the writer's own room:
    it is an argument error that names the key, before any room is read. The form as documented, and the empty one
    that means this task's room, work."""
    rooms, _rows = _install(tmp_path)
    alpha, store = str(rooms["alpha"]), ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    a = say(tmp_path, 40, "alpha 0", room=rooms["alpha"])
    mine, theirs = mind_page(tmp_path, 1, rows[0], rows[0], "Main's page."), mind_page(tmp_path, alpha, a, a, "Alpha's page.")
    ctx = ctx_for(tmp_path, "close001")
    for n, record in enumerate(r["id"] for room in ("1", alpha)
                               for r in store.room_records(room, kinds=("page", "part", "legacy", "telling"))):
        read(ctx, call_id=f"r{n}", node_id=record)
    before = journal(tmp_path)
    for inner, key in (({"room": alpha}, "room"), ({"room_id": alpha, "kinds": ["page"]}, "kinds")):
        wrong = _chronicle_write(ctx, kind="telling", text="Alpha so far.", over=[{"tellings_of": inner}])
        assert "TOOL_ARG_ERROR" in wrong and f"tellings_of does not know {key!r}" in wrong and "{tellings_of: {room_id}}" in wrong
    assert journal(tmp_path) == before and store.holder_of(mine) is None
    right = tell(ctx, text="Alpha so far.", over=[{"tellings_of": {"room_id": alpha}}])
    assert right["ok"] and store.holder_of(theirs) == right["node_id"] and store.holder_of(mine) is None
    here = tell(ctx, text="Main so far.", over=[{"tellings_of": {}}])  # no room named: this task's own
    assert here["ok"] and store.holder_of(mine) == here["node_id"]


def test_a_record_of_unknown_provenance_lies_across_conversations_alone_with_main_or_under_a_part(tmp_path):
    """The import files a retelling whose rooms it cannot tell (a mixed era, a flat summary) under the pseudo-room
    ``legacy`` and calls its provenance unknown. Unknown is never "one conversation": a telling over such a record,
    alone, beside Main's own, or through a part of that pseudo-room, records it as lying across, and the view
    keeps the telling whole. A telling written before this, which recorded the pseudo-room as its one conversation,
    reads as across too. A section whose room is known keeps its conversation."""
    from ouroboros.memory_view_telling import scope_of as view_scope

    shared.world(tmp_path, activate=False)
    path = tmp_path / "memory" / "dialogue_blocks.json"
    blocks = json.loads(path.read_text(encoding="utf-8"))
    blocks[1] = {"type": "era", "range": "2026-09-02 00:00 - 00:03", "message_count": 4, "content": "A mixed era of four messages."}
    path.write_text(json.dumps(blocks), encoding="utf-8")
    store = ChronicleStore(tmp_path)
    assert store.ensure_activated()["kind"] == "activation"
    mixed, known = "legacy-b01-rlegacy", "legacy-b00-r1"
    assert store.get(mixed)["room_id"] == "legacy" and store.get(known)["room_id"] == "1"
    ctx = ctx_for(tmp_path, "scope001")
    for n, ident in enumerate((mixed, known)):
        read(ctx, call_id=f"l{n}", node_id=ident)

    def written(told):
        assert told["ok"], told
        record = store.get(told["node_id"])
        return record["over"]["scope"], view_scope(record)

    alone = tell(ctx, text="The mixed era, in my words.", over=[mixed])
    assert written(alone) == ({"conversations": [], "across": [mixed]}, "across")
    assert store.decide(alone["node_id"], False, shared.MIND, "for the next shape").ok
    beside = tell(ctx, text="The mixed era and old Main.", over=[mixed, known])
    assert written(beside) == ({"conversations": ["main"], "across": [mixed]}, "across")
    assert store.decide(beside["node_id"], False, shared.MIND, "for the next shape").ok
    part = store.publish_part(room_id="legacy", text="The mixed era as a part.", member_ids=[mixed], author=shared.MIND,
                              expected_sequence=store.room_head("legacy")).record["id"]
    read(ctx, call_id="part", node_id=part)
    through = tell(ctx, text="The part of unknown provenance, told.", over=[part])
    assert written(through) == ({"conversations": [], "across": [part]}, "across")
    # A telling from before this recorded the pseudo-room as one conversation: read conservatively, and carried so.
    old = store.publish_telling(room_id="1", text="Recorded before the rule.", author=shared.MIND, rooms={"1": ["row-x"]},
                                scope={"conversations": ["room:legacy"]}).record
    assert view_scope(old) == "across"
    read(ctx, call_id="old", node_id=old["id"])
    over_old = tell(ctx, text="Over the old one.", over=[old["id"]])
    assert written(over_old) == ({"conversations": [], "across": [old["id"]]}, "across")
    # The other direction: a section whose room the import knew lies in that room's conversation.
    main_only = tell(ctx, text="Old Main, in my words.", over=[known])
    assert written(main_only) == ({"conversations": ["main"]}, "conversation")


def test_a_memory_gap_drawn_as_its_pointer_is_not_read_and_a_room_sweep_never_takes_a_gap(tmp_path):
    """A gap stands in my story as one line that says something is missing; the document behind it was never
    shown. The view's read credit follows what the renderer drew whole (a retold section with its words), never a
    pointer, and ``tellings_of`` a room takes its retold sections and leaves its gaps where they stand, so what is
    missing stays said. A section drawn whole is read and taken, as before."""
    shared.world(tmp_path, cursor=False, flat="The flat old summary.")
    store = ChronicleStore(tmp_path)
    legacy = store.room_records("legacy", kinds=("legacy",))
    gap = next(r["id"] for r in legacy if (r.get("metadata") or {}).get("legacy_type") == "cursor_gap")
    flat = next(r["id"] for r in legacy if r["id"].startswith("legacy-flat-"))
    snapshot, _room = _view(tmp_path, MAIN_TASK)
    story = mv.render_story(snapshot)
    assert f"memory_read(node_id='{gap}')" in story and "  The flat old summary." in story.split("\n")
    ctx = ctx_for(tmp_path, "close001")
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
    reading.note_view(ctx, None, [{"role": "system", "content": story}])
    known = reading.record_of(ctx)["nodes"]
    assert flat in known and gap not in known
    sweep = {"tellings_of": {"room_id": "legacy"}}
    told = tell(ctx, text="The old memory of unknown rooms, in my words.", over=[sweep])
    assert told["ok"] and [ref["id"] for ref in store.get(told["node_id"])["over"]["tellings"]] == [flat], told
    assert store.holder_of(gap) is None and "left" not in told
    # Even read by its own address, a gap is not something a sweep of its room takes: it is named by id or not at all.
    read(ctx, call_id="gap", node_id=gap)
    assert gap in reading.record_of(ctx)["nodes"]
    again = tell(ctx, text="And once more.", over=[sweep])
    assert again["reason"] == "invalid" and store.holder_of(gap) is None, again
    assert f"memory_read(node_id='{gap}')" in mv.render_story(_view(tmp_path, MAIN_TASK)[0])  # the gap is still said


def test_a_works_own_rows_and_its_opening_are_its_own_and_a_foreign_works_rows_are_not(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    opening = say(tmp_path, 30, "please count the crates", client_message_id="open-1")
    own = [say(tmp_path, 31, "counting", direction="out", task_id="own00001", root_task_id="own00001"),
           say(tmp_path, 32, "a helper's row", direction="out", task_id="kid00001", root_task_id="own00001",
               parent_task_id="own00001"),
           say(tmp_path, 33, "counted: 12", direction="out", task_id="own00001", root_task_id="own00001")]
    foreign = say(tmp_path, 34, "another work speaks", direction="out", task_id="other001", root_task_id="other001")
    ctx = ctx_for(tmp_path, "own00001", meta={"origin_message_ref": chat_chain.row_address(opening)})
    refused = tell(ctx, text="Their work.", over=[{"task_ids": ["other001"]}])
    assert (refused["ok"], refused["reason"]) == (False, "not_read") and refused["left"]["unread"][0]["count"] == 1
    closed = tell(ctx, text="I counted the crates: 12.", over=[{"task_ids": ["own00001"]}])
    assert closed["ok"] and closed["rows"] == 3 and "left" not in closed  # every row of its own work, its helper's too
    ranged = tell(ctx_for(tmp_path, "own00001", meta={"origin_message_ref": chat_chain.row_address(opening)}),
                  text="And how it began.", over=[{"from": _addr(opening), "to": _addr(foreign)}], told=tag(opening))
    assert ranged["ok"] and store.get(ranged["node_id"])["over"]["rooms"] == {"1": [sha(opening)]}
    left = ranged["left"]
    assert left["held"][0]["holder"] == closed["node_id"] and left["held"][0]["count"] == 3
    assert left["unread"][0]["count"] == 1 and left["unread"][0]["from"] == _addr(foreign)
    assert {sha(row) for row in own} <= store.sealed_row_refs("1") and sha(foreign) not in store.sealed_row_refs("1")


def test_a_humans_answer_that_carries_the_works_id_is_not_the_works_own_row(tmp_path):
    """A work's id on a row proves the work wrote it only for its own output. My human's answer to the work's
    question is stored with the asking work's id before the work is delivered it: closing by ``task_ids`` leaves
    that answer open, named with its reader, until the work was shown it whole or read it. Its own replies and
    host facts, the opening it was delivered and an answer it read keep their credit."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    opening = say(tmp_path, 30, "please count the crates", client_message_id="open-1")
    asked = say(tmp_path, 31, "Twelve or thirteen?", direction="out", task_id="own00001", root_task_id="own00001")
    answer = say(tmp_path, 32, "Thirteen, and recount the blue ones", direction="in", type="quiz_answer",
                 task_id="own00001", root_task_id="own00001", quiz={"quiz_id": "q1"})
    typed = say(tmp_path, 33, "also: the red crates are mine", direction="in", task_id="own00001", root_task_id="own00001",
                client_message_id="steer-1")
    done = say(tmp_path, 34, "counted: 13", direction="out", task_id="own00001", root_task_id="own00001")
    meta = {"origin_message_ref": chat_chain.row_address(opening)}
    ctx = ctx_for(tmp_path, "own00001", meta=meta)
    closed = tell(ctx, text="I counted the crates.", over=[{"task_ids": ["own00001"]}])
    assert closed["ok"] and closed["rows"] == 2, closed
    assert {sha(asked), sha(done)} <= store.sealed_row_refs("1")
    assert not {sha(answer), sha(typed)} & store.sealed_row_refs("1")  # my human's words stay open and in view
    [left] = closed["left"]["unread"]
    assert (left["count"], left["from"], left["to"]) == (2, _addr(answer), _addr(typed))
    # The other direction: delivered whole or read, the answer is taken; the opening was the work's from the start.
    later = ctx_for(tmp_path, "own00001", meta=meta)
    read_rows(later, 1, answer, typed)
    rest = tell(later, text="And what my human answered.", over=[{"from": _addr(opening), "to": _addr(typed)}],
                told=tag(opening, answer, typed))
    assert rest["ok"] and store.get(rest["node_id"])["over"]["rooms"] == {"1": [sha(opening), sha(answer), sha(typed)]}


def test_a_helpers_telling_by_task_ids_leaves_the_unstamped_opening_of_running_work_as_its_page_does(tmp_path):
    """The opening a running work was given carries no task of its own: a ``task_ids`` selector finds it through the
    work's binding. A delegated helper that read it still leaves it open, by telling as by page, and both say
    running work; the helper takes the finished work's rows and its opening, and the running root closes its own."""
    from tests._store_shared import seed_result
    from tests.test_memory_page_coverage import _owner_ref

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    opening = say(tmp_path, 30, "please count the crates", client_message_id="open-run")
    started = say(tmp_path, 31, "counting", direction="out", task_id="run00001", root_task_id="run00001",
                  origin_message_ref=_owner_ref(opening))
    asked = say(tmp_path, 32, "and weigh one", client_message_id="open-done")
    weighed = say(tmp_path, 33, "it weighs 4 kg", direction="out", task_id="done0001", root_task_id="done0001",
                  origin_message_ref=_owner_ref(asked))
    seed_result(tmp_path, "run00001", {"status": "running"})
    seed_result(tmp_path, "done0001", {"status": "completed"})
    kid = ctx_for(tmp_path, "kid00001", meta={**CHILD, "parent_task_id": "run00001", "root_task_id": "run00001"})
    read_rows(kid, 1, opening, weighed)  # it read every row: the read floor is not what keeps the opening open
    told = tell(kid, text="What the two works did.", over=[{"task_ids": ["run00001"]}, {"task_ids": ["done0001"]}],
                quotes=whole(opening, asked))  # quoted whole, my human's words are taken; the running work's opening is not
    assert told["ok"] and told["rows"] == 2, told
    assert store.get(told["node_id"])["over"]["rooms"] == {"1": [sha(asked), sha(weighed)]}  # the finished work's, opening too
    [running] = told["left"]["running"]
    assert (running["count"], running["from"], running["to"]) == (2, _addr(opening), _addr(started))
    assert not {sha(opening), sha(started)} & store.sealed_row_refs("1")
    # One rule for both writers: under one selector that names running work, a row without a task of its own is
    # running work for the telling exactly as for the page.
    assert store.decide(told["node_id"], False, shared.MIND, "to compare with its page").ok
    both = {"task_ids": ["run00001", "done0001"]}
    again = tell(kid, text="The two works, by one selector.", over=[both])
    assert again["ok"] and store.get(again["node_id"])["over"]["rooms"] == {"1": [sha(weighed)]}
    assert [(item["count"], item["from"], item["to"]) for item in again["left"]["running"]] == [(3, _addr(opening), _addr(asked))]
    assert store.decide(again["node_id"], False, shared.MIND, "to compare with its page").ok
    page = json.loads(_chronicle_write(kid, kind="page", text="The two works, by one selector.", covers=both))
    assert page["ok"] and [ref for ref in store.get(page["node_id"])["covers"]["rows"]] == [sha(weighed)]
    assert store.get(page["node_id"])["metadata"]["coverage_facts"]["left_open"]["running work"]["count"] == 3
    assert store.decide(page["node_id"], False, shared.MIND, "compared").ok
    # A page over the running work's one row alone, which the helper read: refused, and the refusal does not say the
    # row was unread or send the helper to read it again; over a row it did not read it says so and names the read.
    alone = json.loads(_chronicle_write(kid, kind="page", text="The count so far.",
                                        covers={"from": _addr(started), "to": _addr(started)}))
    assert not alone["ok"] and alone["reason"] == "not_read" and set(alone["left_open"]) == {"running work"}, alone
    assert "running work open, read or not" in alone["detail"] and "memory_read" not in alone["detail"]
    late = say(tmp_path, 34, "one more thing", client_message_id="late-unread")
    unread = json.loads(_chronicle_write(kid, kind="page", text="The late word.",
                                         covers={"from": _addr(late), "to": _addr(late)}))
    assert not unread["ok"] and "running work" not in unread["left_open"] and "memory_read(rows=true)" in unread["detail"]
    # A telling refused for want of anything to take says of each thing only its own reason: the row the helper read
    # is running work, the late one is unread, and the refusal does not say that nothing named was read.
    one, other = ({"from": _addr(row), "to": _addr(row)} for row in (started, late))
    neither = tell(kid, text="The count and the late word.", over=[one, other])
    assert (neither["ok"], neither["reason"]) == (False, "not_read") and set(neither["left"]) == {"running", "unread"}
    assert "nothing named here was" not in neither["detail"] and "left says why for each" in neither["detail"]
    # A running work's note the helper read whole stays open for its page as its rows do, and the refusal does not
    # send the helper to read it again without saying why a read changes nothing.
    noted = store.publish([{"kind": "note", "room_id": "1", "text": "Crate 7 is cracked.", "task_id": "run00001",
                            "author": {**shared.MIND, "task_id": "run00001"}}]).record["id"]
    read(kid, call_id="note1", node_id=noted)
    assert noted in reading.record_of(kid)["nodes"]  # read whole: what keeps it open is its running work alone
    of_note = json.loads(_chronicle_write(kid, kind="page", text="The cracked crate.", covers={"note_ids": [noted]}))
    assert not of_note["ok"] and of_note["reason"] == "not_read" and "running work" not in of_note["left_open"], of_note
    assert "running work open, read or not, and its notes too" in of_note["detail"]
    # The other direction: the running root closes its own work, opening included, and its own note with it.
    root_ctx = ctx_for(tmp_path, "run00001", meta={"origin_message_ref": chat_chain.row_address(opening)})
    closed = tell(root_ctx, text="I am counting the crates.", over=[{"task_ids": ["run00001"]}], told=tag(opening))
    assert closed["ok"] and store.get(closed["node_id"])["over"]["rooms"] == {"1": [sha(opening), sha(started), "note:" + noted]}
    # What the root now holds and a newer row of its running work, which the helper read: nothing to take, for two
    # reasons, and the refusal does not say that everything over names stands under another record.
    more = say(tmp_path, 35, "forty so far", direction="out", task_id="run00001", root_task_id="run00001")
    read_rows(kid, 1, more, more, "more1")
    two = tell(kid, text="The count so far.", over=[one, {"from": _addr(more), "to": _addr(more)}])
    assert (two["ok"], two["reason"], two["conflict_ids"]) == (False, "already_held", [closed["node_id"]]), two
    assert set(two["left"]) == {"held", "running"} and "everything over names" not in two["detail"]
    # The other direction: when everything over names is held, it says so (of over, not of what the call cites).
    all_held = tell(kid, text="The count.", over=[one])
    assert all_held["reason"] == "already_held" and "everything over names stands under another acting record" in all_held["detail"]


def test_a_finished_work_is_taken_through_its_gist_only_when_the_gist_was_carried_whole(tmp_path):
    _install(tmp_path)
    gist = "The count is done. Two crates were short."
    reply = say(tmp_path, 30, "Counted it.", direction="out", task_id="done0001", root_task_id="done0001")
    finish = _finish(31, 1, "done0001", wake_summary=gist)
    _append(tmp_path, finish)
    snapshot, text = _view(tmp_path, MAIN_TASK)
    assert f"«{gist}»" in text
    late = say(tmp_path, 32, "and the short crates?", task_id="done0001")  # my human's row no view of these drew

    def focus(task, sent):
        ctx = ctx_for(tmp_path, task)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
        reading.note_view(ctx, None, [{"role": "system", "content": sent}])
        return ctx

    line = focus("line0001", text.replace(gist, "The count is done."))  # the work as a line: its gist cut short
    as_line = tell(line, text="What the count found.", over=[{"task_ids": ["done0001"]}], room_id="1")
    whole = focus("whole001", text)
    store = ChronicleStore(tmp_path)
    # The reply its view drew whole is read; the rows that stand only as the work's line are not, and stay open.
    assert as_line["ok"] and as_line["rows"] == 1 and "through_gist" not in as_line
    assert sha(finish) not in store.sealed_row_refs("1") and as_line["left"]["unread"]
    assert store.decide(as_line["node_id"], False, shared.MIND, "to tell it through the gist").ok
    told = tell(whole, text="What the count found, whole.", over=[{"task_ids": ["done0001"]}], room_id="1")
    assert told["ok"] and told["through_gist"] == {"count": 1, "task_ids": ["done0001"]}
    sealed = store.sealed_row_refs("1")
    assert {sha(finish), sha(reply)} <= sealed and sha(late) not in sealed  # the unseen human row stays open, named
    assert any(item.get("from") == _addr(late) for item in told["left"]["unread"])
    assert "taken through the gist of their finished work, not as rows read: task done0001" in told["effect"]


def test_a_reply_drawn_as_its_works_line_is_taken_through_the_gist_and_left_when_the_gist_is_cut(tmp_path):
    """The view's own build: this room at the form that draws a finished work's replies as one line with its gist.
    The reply is then no row its reader was shown whole; the gist, proved the finishing attempt's own telling of that
    reply, carries it. With the gist cut the same reply is left where it stood and named."""
    _install(tmp_path)
    gist = "The count is done. Two crates were short."
    reply = say(tmp_path, 30, "Counted every crate in the hall: " + "the tally by row and by shelf, " * 12, direction="out",
                task_id="done0001", root_task_id="done0001", reply_attempt=1)
    finish = _finish(31, 1, "done0001", wake_summary=gist, wake_summary_own=True,
                     terminal_time={"attempt": {"task_id": "done0001", "task_attempt": 1}})
    _append(tmp_path, finish)
    snapshot, _whole = _view(tmp_path, MAIN_TASK)
    form = ("F2", ("work:done0001:final",))
    drawn = mv.render_room(snapshot, mv.FloorLevel((form,)))
    assert f"work done0001] «{gist}»; 1 replies" in drawn and "the tally by row" not in drawn  # the work's line alone
    store = ChronicleStore(tmp_path)

    def focus(task, sent):
        ctx = ctx_for(tmp_path, task)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, [form]).context_fit_plan, "max"
        reading.note_view(ctx, None, [{"role": "system", "content": sent}])
        return ctx

    cut = focus("cut00001", drawn.replace(gist, "The count is done."))
    refused = tell(cut, text="What the count found.", over=[{"task_ids": ["done0001"]}], room_id="1")
    assert (refused["ok"], refused["reason"]) == (False, "not_read")
    assert refused["left"]["unread"][0]["from"] == _addr(reply) and sha(reply) not in store.sealed_row_refs("1")
    carried = focus("gist0001", drawn)
    record = reading.record_of(carried)
    positions = {address["row_sha256"]: pos for address, _row, pos in chat_chain.iter_room_rows(tmp_path, "1")}
    assert record["gists"]["done0001"]["replies"] == {"1": [positions[sha(reply)]]}
    assert not reading.inside(record["rooms"].get("1", {}).get("spans") or (), positions[sha(reply)])  # never a row read
    told = tell(carried, text="What the count found.", over=[{"task_ids": ["done0001"]}], room_id="1")
    assert told["ok"] and told["rows"] == 2 and told["through_gist"] == {"count": 2, "task_ids": ["done0001"]}
    assert {sha(reply), sha(finish)} <= store.sealed_row_refs("1") and "left" not in told
    assert "2 rows of them taken through the gist of their finished work, not as rows read" in told["effect"]


@pytest.mark.parametrize("kind", ["telling", "page"])
def test_the_hosts_facts_of_a_finished_work_go_with_its_end_and_a_told_conversation_leaves_my_other_conversations(tmp_path, kind):
    """No view draws the host's facts of a work as rows, so no writer was ever shown one: where the work left no gist they stayed
    open after all of a conversation had been told, and its line stood among my other conversations for good (a sixth of them on
    a large install). They go beside what the record tells, each work named with how it ended. What somebody said stays open with
    its reader until I read it: a helper's report, the row that holds a gist I was not shown, and what the host's own rows
    quote: my reason for closing a question or stopping a work, what a pause was for, a draft that was saved."""
    from ouroboros.projects_registry import create_project
    from tests._store_shared import seed_result
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    for n, name in enumerate(("told", "silent", "report", "gist", "asleep", "words")):
        chat = int(create_project(tmp_path, name, name=name)["chat_id"])
        work, at, how = f"{name:0<8}", 30 + 10 * n, "completed"
        asked, said, unread = say(tmp_path, at, f"Count the crates, {name}.", room=chat), [], []
        if name == "report":
            unread = [shared.msg(_ts(at + 1), "Hall 2 holds forty crates.", chat_id=chat, direction="out", task_id="kid00001",
                                 parent_task_id=work, root_task_id=work, subagent_task_id="kid00001", delegation_role="subagent")]
            _append(tmp_path, *unread)
        if name == "words":
            host = dict(chat_id=chat, direction="system", root_task_id=work)
            unread = [
                shared.msg(_ts(at + 1), "The question was closed.", **host, task_id=work, type="quiz_closed", quiz={
                    "quiz_id": "q1", "question": "Which hall first?", "options": ["One", "Two"], "state": "closed",
                    "closed_actor": "model", "closed_by_task_id": work, "closed_reason": "Both are counted already."}),
                shared.msg(_ts(at + 1), "You paused this task: wait for the new shelves.", **host, task_id=work, type="task_pause_notice"),
                shared.msg(_ts(at + 1), "The task was stopped. Its last text: hall 1 holds", **host, task_id=work, type="cancel_receipt"),
                {**_finish(at + 1, chat, "kid00002", outcome_phase="cancelled"), "root_task_id": work, "parent_task_id": work,
                 "status": "cancelled", "text": "Stopped. scout (child kid00002). Stopped by Ouroboros · Hall 2 is counted already."}]
            _append(tmp_path, *unread)
        if name != "silent":
            said = [say(tmp_path, at + 2, "All forty crates are counted.", room=chat, direction="out", task_id=work,
                        root_task_id=work, task_terminal_status="completed")]
        end = _finish(at + 3, chat, work, **({"wake_summary": "Forty crates."} if name == "gist" else {}))
        _append(tmp_path, end)
        if name == "asleep":  # it closed one turn and sleeps: the host's facts of a work that goes on are not over
            seed_result(tmp_path, work, {"status": "scheduled"})
        unread += [end] if name in ("gist", "asleep") else []
        task = {"id": f"tell{n:04d}", "type": "task", "chat_id": chat}

        def write(ctx, start, text="The crates were counted.", **told):
            upto = {"from": _addr(start), "to": _addr(end)}
            return (tell(ctx, text=text, room_id=str(chat), over=[upto], **told) if kind == "telling"
                    else old(ctx, "page", text=text, room_id=str(chat), covers=upto, **told))
        for number, start in enumerate((unread[0], end) if name == "report" else ()):  # who read nothing of it takes nothing
            alone = write(ctx_for(tmp_path, f"blind00{number}", room=chat), start)
            assert (alone["ok"], alone["reason"]) == (False, "not_read") and sha(end) not in store.sealed_row_refs(str(chat))
        snapshot = mv.capture_memory_view(tmp_path, task, mv.ViewSpec("integrator", room_id=str(chat)))
        ctx = ctx_for(tmp_path, task["id"], room=chat)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
        reading.note_view(ctx, None, [{"role": "system", "content": mv.render_room(snapshot).replace("Forty crates.", "Forty")}])
        if name == "silent":  # nor past the words of my human's that the record leaves open
            beside = write(ctx, asked, "They asked for a count.")
            assert beside["ok"] is (kind == "telling") and sha(end) not in store.sealed_row_refs(str(chat)), beside
        told = write(ctx, asked, told=tag(asked))
        assert told["ok"], told
        record, sealed = store.get(told["node_id"]), store.sealed_row_refs(str(chat))
        over = name not in ("gist", "asleep")  # whether the host's fact went
        assert {sha(row) for row in (asked, *said, *([end] if over else []))} <= sealed
        assert not {sha(row) for row in unread} & sealed
        main, _text = _view(tmp_path, MAIN_TASK)
        assert (f"project:{chat}" in {group["key"] for group in main.conversations}) is bool(unread), name
        through = record["over" if kind == "telling" else "covers"].get("through_gist") or {}
        assert through.get("host_facts") == ({"count": 1, "works": {work: how}} if over else None), (name, through)
        assert not over or f"1 row of them the host's facts of finished work, taken with its end, not as rows read: task {work} ({how})" in (
            told["effect"])
        assert (f"1 of the rows the host's facts of finished work; each with its reader, one read below: memory_read(members=true, "
                f"node_id='{told['node_id']}')" in mv.render_story(main)) is (kind == "telling" and over), name


@pytest.mark.parametrize("kind", ["telling", "page"])
def test_an_act_that_digests_a_room_never_makes_the_replies_it_left_stand_whole_again(tmp_path, kind):
    """The act that should make room makes room. At a start's gate its author is shown my human's words whole and each
    finished work's replies by the work's gist alone. Its page or telling takes the words and, through the gists, the
    finish rows; the replies, which it was not shown and no attempt proves, stay open. At the next gate they still
    stand by those gists, so the need is smaller by what was taken."""
    _install(tmp_path)
    store, asked, replies, finishes, gists = ChronicleStore(tmp_path), [], [], [], []
    for n in range(3):
        gists.append(f"Hall {n} is counted. Two crates were short.")
        asked.append(say(tmp_path, 30 + 3 * n, f"Please count hall {n}: " + "every row and every shelf, " * 12))
        replies.append(say(tmp_path, 31 + 3 * n, f"Counted hall {n}: " + "the tally by row and by shelf, " * 60, direction="out",
                           task_id=f"hall000{n}", root_task_id=f"hall000{n}"))
        finishes.append(_finish(32 + 3 * n, 1, f"hall000{n}", wake_summary=gists[n]))
        _append(tmp_path, finishes[n])
    say(tmp_path, 40, "Noted.", direction="out", task_id="turn0000")  # not taken: a room's last open reply stays whole anyway

    def gate():
        snapshot, _whole = _view(tmp_path, MAIN_TASK)
        level = mf.telling_level(snapshot)
        text = mv.render_story(snapshot, level) + "\n\n" + mv.render_room(snapshot, level)
        assert not any(row["text"] in text for row in replies) and all(f"«{gist}»" in text for gist in gists)
        return snapshot, level, text, mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))

    snapshot, level, shown, need = gate()
    assert all(row["text"].strip() in shown for row in asked)
    ctx = ctx_for(tmp_path, "wake0001")
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, level.addressed).context_fit_plan, "max"
    reading.note_view(ctx, None, [{"role": "system", "content": shown}])
    text, upto, told = "Three halls were asked for and counted.", {"to": _addr(finishes[-1])}, tag(*asked)
    done = tell(ctx, text=text, over=[upto], told=told) if kind == "telling" else old(ctx, "page", text=text, covers=upto, told=told)
    through = store.get(done["node_id"])["over" if kind == "telling" else "covers"]["through_gist"]
    assert done["ok"] and (through["count"], through["task_ids"]) == (3, ["hall0000", "hall0001", "hall0002"])
    assert through["host_facts"]["works"] == {"root6": "cancelled"}  # its custody notice, not the draft its cancel receipt saved
    sealed = store.sealed_row_refs("1")
    assert {sha(row) for row in (*asked, *finishes)} <= sealed and not {sha(row) for row in replies} & sealed
    assert gate()[3] < need - 200  # the words of my human alone are more than that


def test_a_reply_left_open_is_taken_later_through_the_gist_another_record_holds(tmp_path):
    """A finish row proves the same once a page holds it: which attempt wrote the sentence and that it wrote it after
    the reply. So the reply that page left is no debt only a whole read could settle: an author carried the gist
    takes it through the gist, as before the page."""
    _install(tmp_path)
    gist = "The count is done. Two crates were short."
    reply = say(tmp_path, 30, "Counted every crate in the hall: " + "the tally by row and by shelf, " * 12, direction="out",
                task_id="done0001", root_task_id="done0001", reply_attempt=1)
    finish = _finish(31, 1, "done0001", wake_summary=gist, wake_summary_own=True,
                     terminal_time={"attempt": {"task_id": "done0001", "task_attempt": 1}})
    _append(tmp_path, finish)
    page = mind_page(tmp_path, 1, finish, finish, "The count, told.")
    snapshot, _whole = _view(tmp_path, MAIN_TASK)
    form = ("F2", ("work:done0001:final",))
    drawn = mv.render_room(snapshot, mv.FloorLevel((form,)))
    assert f"work done0001] «{gist}»; 1 replies" in drawn and "the tally by row" not in drawn
    ctx = ctx_for(tmp_path, "gist0001")
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, [form]).context_fit_plan, "max"
    reading.note_view(ctx, None, [{"role": "system", "content": drawn}])
    told = tell(ctx, text="What the count found.", over=[{"task_ids": ["done0001"]}], room_id="1")
    store = ChronicleStore(tmp_path)
    assert told["ok"] and told["rows"] == 1
    assert store.get(told["node_id"])["over"]["through_gist"] == {"count": 1, "task_ids": ["done0001"]}
    assert store.row_holders({"1": [sha(reply), sha(finish)]}) == {("1", sha(reply)): told["node_id"], ("1", sha(finish)): page}


@pytest.mark.parametrize("newest", [2, 1], ids=["the retry's finish", "the first attempt's late copy"])
def test_a_retried_works_gist_takes_only_the_rows_of_the_attempt_that_finished_with_it(tmp_path, newest):
    """A Retry keeps the work's id, so one work holds two attempts' rows and its newest gist tells one of them. The row
    that holds the other attempt's gist stays open with its reader; a row that records no attempt is taken as before, and
    the host's other fact of that attempt with the work's end."""
    _install(tmp_path)
    gist = {1: "Stopped at the third shelf.", 2: "All five shelves are counted."}

    def end(minute, attempt, **extra):
        row = _finish(minute, 1, "retr0001", wake_summary=gist[attempt],
                      terminal_time={"attempt": {"task_id": "retr0001", "task_attempt": attempt}}, **extra)
        _append(tmp_path, row)
        return row

    def facts(minute, **attempt):
        row = {**_finish(minute, 1, "retr0001", **attempt), "summary_kind": "host_task_facts"}
        _append(tmp_path, row)
        return row

    rows = {1: [end(31, 1), facts(32, task_attempt=1)], 2: [facts(33, task_attempt=2)], None: [facts(34)]}
    rows[newest].append(end(35, newest))
    snapshot, text = _view(tmp_path, MAIN_TASK)
    assert f"«{gist[newest]}»" in text and f"«{gist[3 - newest]}»" not in text
    ctx = ctx_for(tmp_path, "teller01")
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
    reading.note_view(ctx, None, [{"role": "system", "content": text}])
    told = tell(ctx, text="What the count found.", over=[{"task_ids": ["retr0001"]}], room_id="1")
    taken = ChronicleStore(tmp_path).sealed_row_refs("1")
    ends = [row for row in rows[3 - newest] if row.get("wake_summary")]
    beside = [row for row in rows[3 - newest] if row not in ends]
    assert told["ok"] and {sha(row) for row in rows[newest] + rows[None] + beside} == {ref for ref in taken if ref in {
        sha(row) for group in rows.values() for row in group}}
    assert told["through_gist"].get("host_facts") == {"count": 1, "works": {"retr0001": "completed"}}
    assert [(left["count"], left["from"]) for left in told.get("left", {}).get("unread", ())] == [(1, _addr(row)) for row in ends]


def test_a_helpers_telling_is_its_draft_and_over_the_minds_page_an_offer_the_mind_takes(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(8)]
    pages = [mind_page(tmp_path, 1, rows[n], rows[n], f"Page {n}.") for n in range(3)]
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, rows[6], rows[7])
    draft = tell(kid, text="What I saw.", over=[{"from": _addr(rows[6]), "to": _addr(rows[7])}], quotes=whole(rows[6], rows[7]))
    assert draft["ok"] and "offer" not in draft and store.interpret([store.get(draft["node_id"])])[0]["status"] == "draft"
    assert store.get(draft["node_id"])["author"]["kind"] == "helper" and sha(rows[7]) in store.sealed_row_refs("1")
    offers = []
    for n, page in enumerate(pages):
        read(kid, call_id=f"p{n}", node_id=page)
        offered = tell(kid, text=f"Page {n}, said better.", over=[page])
        assert offered["ok"] and offered["offer"] is True and store.holder_of(page) is None  # it changes nothing
        assert f"put its id {offered['node_id']} in my report" in offered["effect"]
        assert "takes nothing" in offered["effect"] and "Later integrating starts" not in offered["effect"]
        offers.append(offered["node_id"])
    before = journal(tmp_path)
    for refused in (_chronicle_write(kid, kind="decision", target_ids=offers[:2], accepted=True, reason="mine"),
                    _chronicle_write(kid, kind="telling", text="x", over=[offers[2]], accept=[offers[2]], reason="mine")):
        assert '"reason": "not_integrator"' in refused
    assert journal(tmp_path) == before
    parent = ctx_for(tmp_path, "root0001")
    for n, offer in enumerate(offers[:2]):  # an offer is taken by a decision once read (the test below)
        read(parent, call_id=f"o{n}", node_id=offer)
    decided = json.loads(_chronicle_write(parent, kind="decision", target_ids=offers[:2], accepted=True, reason="I take both"))
    assert decided["ok"] and decided["decided"] == offers[:2] and len(journal(tmp_path).splitlines()) == len(before.splitlines()) + 1
    assert [store.holder_of(page) for page in pages] == [offers[0], offers[1], None]
    unread = tell(parent, text="The third, in my words.", over=[offers[2]], accept=[offers[2]], reason="taken")
    assert (unread["ok"], unread["reason"]) == (False, "not_read")  # the mind too takes only what it read
    read(parent, call_id="o2", node_id=offers[2])
    assert "accept" in _chronicle_write(parent, kind="telling", text="x", over=[offers[2]], accept=[offers[2]])  # no reason
    waiting = tell(parent, text="The third, without taking it.", over=[offers[2]])
    assert waiting["reason"] == "invalid" and waiting["left"]["not_acting"][0]["id"] == offers[2]
    taken = tell(parent, text="The third, in my words.", over=[offers[2]], accept=[offers[2]], reason="taken")
    assert taken["ok"] and store.holder_of(offers[2]) == taken["node_id"] and store.holder_of(pages[2]) == offers[2]


def test_a_room_read_credits_each_record_it_returned_whole_and_not_the_stub_of_one_that_did_not_fit(tmp_path):
    """``memory_read(room_id=…)`` returns a room's records with their acting words: each one returned whole and
    delivered is read, at the revision returned, so ``tellings_of`` that room takes them. The record too large for
    the page comes as a stub with its own reader and is not read; nor is anything while the result is undelivered."""
    rooms, _rows = _install(tmp_path)
    alpha, store = rooms["alpha"], ChronicleStore(tmp_path)
    a = [say(tmp_path, 40 + n, f"alpha {n}", room=alpha) for n in range(4)]
    first = mind_page(tmp_path, alpha, a[0], a[0], "The first stretch.")
    fixed = store.correct(first, "The first stretch, corrected.", shared.MIND).record["id"]
    second = mind_page(tmp_path, alpha, a[1], a[1], "The second stretch.")
    ctx = ctx_for(tmp_path, "wake0001")
    listing = read(ctx, call_id="room1", deliver=False, room_id=str(alpha))
    assert "The first stretch, corrected." in listing and "The second stretch." in listing
    assert not reading.record_of(ctx)["nodes"]  # returned by the tool, not yet delivered by an accepted request
    reading.note_view(ctx, None, [{"role": "tool", "tool_call_id": "room1", "content": listing}])
    record = reading.record_of(ctx)
    assert set(record["nodes"]) == {first, second} and record["revisions"] == {first: fixed, second: second}
    told = tell(ctx, text="Alpha so far.", room_id=str(alpha), over=[{"tellings_of": {"room_id": str(alpha)}}])
    assert told["ok"] and told["records"] == 2 and "left" not in told, told
    assert [(ref["id"], ref["revision"]) for ref in store.get(told["node_id"])["over"]["tellings"]] == [
        (first, fixed), (second, second)]
    # The other direction: a record that does not fit the page comes as a stub and stays unread; the page before it
    # is read; a result cut short in delivery credits nothing.
    from ouroboros.tools.chronicle import tool_result_limit

    big = mind_page(tmp_path, alpha, a[2], a[2], "The long stretch. " + "x" * tool_result_limit("memory_read"))
    small = mind_page(tmp_path, alpha, a[3], a[3], "The last stretch.")
    after = store.get(told["node_id"])["sequence"]
    other = ctx_for(tmp_path, "wake0002")
    stub = read(other, call_id="room2", room_id=str(alpha), after_seq=after)
    assert f"memory_read(node_id={big}) pages it" in stub and not reading.record_of(other)["nodes"]
    cut = ctx_for(tmp_path, "wake0003")
    whole = read(cut, call_id="room3", deliver=False, room_id=str(alpha), after_seq=store.get(big)["sequence"])
    assert "The last stretch." in whole
    reading.note_view(cut, None, [{"role": "tool", "tool_call_id": "room3", "content": whole[:whole.index("The last") + 8]}])
    assert not reading.record_of(cut)["nodes"]
    refused = tell(cut, text="The rest of alpha.", room_id=str(alpha), over=[{"tellings_of": {"room_id": str(alpha)}}])
    assert (refused["ok"], refused["reason"]) == (False, "not_read")
    assert refused["left"]["unread"][0]["count"] == 3  # the first telling, the long page and the last one
    assert small not in reading.record_of(cut)["nodes"]


def test_words_of_another_conversation_the_view_drew_whole_are_shown_for_a_write_and_considered_as_before(tmp_path):
    """"Shown whole or read" holds for every room: the words of my other conversations that this start's view drew
    whole are shown to its focus, so it may stand over them without a second delivery of rows already in view. A
    word the level drew as its address is not. What an act of mine *considers* is untouched: the finish stamp
    names its own room's spans and its exact reads, and nothing of those drawn words."""
    rooms, _rows = _install(tmp_path)
    alpha, store = rooms["alpha"], ChronicleStore(tmp_path)
    a = [say(tmp_path, 40 + n, f"alpha {n}", room=alpha) for n in range(3)]
    snapshot = _view(tmp_path, MAIN_TASK)[0]
    words = {word["address"]: word for group in snapshot.conversations for room in group["rooms"]
             if room["room_id"] == str(alpha) for word in room["words"]}
    assert all(_addr(row) in words for row in a), sorted(words)
    over = [{"room_id": str(alpha), "from": _addr(a[0]), "to": _addr(a[2])}]

    def focus(task, forms=()):
        ctx = ctx_for(tmp_path, task)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, forms).context_fit_plan, "max"
        reading.note_view(ctx, None, [])
        return ctx

    plain = ctx_for(tmp_path, "main0000")  # no view delivered: nothing of alpha was shown
    assert tell(plain, text="What alpha said.", over=over)["reason"] == "not_read"
    shown = focus("main0001")
    told = tell(shown, text="What alpha said.", over=over, told=tag(*a))
    assert told["ok"] and told["rows"] == 3 and "left" not in told, told
    # Considering is what it was: the stamp carries no span and no read of alpha, with or without this credit.
    stamp = reading.stamp(reading.record_of(shown))
    assert stamp["room"] == "1" and "reads" not in stamp and not reading.act_spans(str(alpha), stamp)
    bare = ctx_for(tmp_path, "main0009")  # the same view with no other conversation in it stamps the same
    bare.context_fit_plan = _ctx(_view(tmp_path, MAIN_TASK, other_conversations=False)[0]).context_fit_plan
    bare.active_context_mode = "max"
    reading.note_view(bare, None, [])
    assert reading.stamp(reading.record_of(bare)) == stamp
    assert not reading.record_of(shown)["rooms"].get(str(alpha), {}).get("spans")
    # The other direction: a word this level drew as its address was not shown, and stays where it stood.
    assert store.decide(told["node_id"], False, shared.MIND, "to tell it at another level").ok
    short = focus("main0002", [("F7", ["bare:" + words[_addr(a[1])]["id"]])])
    partly = tell(short, text="What alpha said, as far as I was shown.", over=over, told=tag(*a))
    assert partly["ok"] and store.get(partly["node_id"])["over"]["rooms"] == {str(alpha): [sha(a[0]), sha(a[2])]}
    assert [(item["count"], item["from"]) for item in partly["left"]["unread"]] == [(1, _addr(a[1]))]


def test_a_decision_accepts_an_offer_only_once_its_decider_read_it(tmp_path):
    """An offer is drawn in no view, so to accept one is to put my records under words I must have read: a decision
    that accepts an offer needs it read, as taking it through my own telling does. Rejecting one stays free, and
    accepting a helper's draft that already acts and stands in my story is what it was."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(6)]
    pages = [mind_page(tmp_path, 1, rows[n], rows[n], f"Page {n}.") for n in range(3)]
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, rows[4], rows[5])
    draft = tell(kid, text="What I saw.", over=[{"from": _addr(rows[4]), "to": _addr(rows[5])}])["node_id"]
    offers = []
    for n, page in enumerate(pages):
        read(kid, call_id=f"p{n}", node_id=page)
        offers.append(tell(kid, text=f"Page {n}, said better.", over=[page])["node_id"])
    parent, before = ctx_for(tmp_path, "root0001"), journal(tmp_path)
    for args in ({"target_id": offers[0]}, {"target_ids": offers[:2]}, {"target_ids": [draft, offers[1]]}):
        unread = json.loads(_chronicle_write(parent, kind="decision", accepted=True, reason="I take it", **args))
        named = [offers[1]] if draft in args.get("target_ids", ()) else offers[:len(args.get("target_ids", "x"))]
        assert (unread["ok"], unread["reason"], unread["conflict_ids"]) == (False, "not_read", named), unread
        assert [item["reader"] for item in unread["left"]["unread"]] == [f"memory_read(node_id='{o}')" for o in named]
    assert journal(tmp_path) == before and [store.holder_of(page) for page in pages] == [None, None, None]
    # Read, each is taken; the one never read is still refused.
    read(parent, call_id="o0", node_id=offers[0])
    assert json.loads(_chronicle_write(parent, kind="decision", target_id=offers[0], accepted=True, reason="read"))["ok"]
    assert store.holder_of(pages[0]) == offers[0]
    assert '"reason": "not_read"' in _chronicle_write(parent, kind="decision", target_id=offers[1], accepted=True, reason="x")
    # The other direction: an acting draft is accepted as before, and an offer is rejected, without a read.
    fresh = ctx_for(tmp_path, "root0002")
    assert json.loads(_chronicle_write(fresh, kind="decision", target_id=draft, accepted=True, reason="matches"))["ok"]
    assert json.loads(_chronicle_write(fresh, kind="decision", target_id=offers[1], accepted=False, reason="not this"))["ok"]
    assert store.interpret([store.get(offers[1])])[0]["status"] == "rejected" and store.holder_of(pages[1]) is None


def test_withdrawing_a_telling_reports_the_rows_notes_and_records_it_let_go(tmp_path):
    """The decision's receipt counts what the telling stood over, from the telling's own record: rows and notes by
    ref, records by id. An offer that is rejected took nothing and says so of what it named; a page's and a part's
    receipts are the bytes they were."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(5)]
    page = mind_page(tmp_path, 1, rows[0], rows[0], "A page.")
    ctx = ctx_for(tmp_path, "close001")
    note = json.loads(_chronicle_write(ctx, kind="note", text="A note of this work."))["node_id"]
    read(ctx, call_id="p0", node_id=page)
    read_rows(ctx, 1, rows[1], rows[2])
    told = tell(ctx, text="The matter.", over=[page, {"from": _addr(rows[1]), "to": _addr(rows[2])}, {"note_ids": [note]}],
                told=tag(rows[1], rows[2]))
    assert told["ok"] and (told["rows"], told["records"]) == (2, 1), told
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    other = mind_page(tmp_path, 1, rows[3], rows[3], "Another page.")
    read(kid, call_id="p1", node_id=other)
    offer = tell(kid, text="Another page, said better.", over=[other])["node_id"]
    plain = mind_page(tmp_path, 1, rows[4], rows[4], "A third page.")
    gone = json.loads(_chronicle_write(ctx, kind="decision", target_ids=[told["node_id"], offer, plain], accepted=False,
                                       reason="told wrongly"))
    assert gone["ok"], gone
    lines = gone["effect"].split("\n")
    assert [line.partition(" is ")[2] for line in lines[:3]] == [
        "withdrawn; the 2 rows and 1 note it sealed are released, and the 1 record it stood over is released from it "
        "(another holder, or that record's own withdrawal, may still keep it from the top)",
        "rejected; as an offer it took none of the 0 rows, 0 notes and 1 record it named",
        "withdrawn; the 1 row and 0 notes it sealed are released"]
    assert lines[0].startswith(f"withdrawn: the telling {told['node_id']} by ") and store.holder_of(page) is None
    assert not {sha(rows[1]), sha(rows[2])} & store.sealed_row_refs("1")


def test_the_receipt_counts_as_my_humans_only_my_humans_rows_in_a_place_with_other_people(tmp_path):
    """In a place several people speak. The receipt's facts about my human's words (the ones quoted whole, named or
    open, a room whose last taken row is theirs with no reply of mine) count the rows the owner-speech rule names
    (``dialogue_provenance.owner_speech``): another participant's row is a person's row, never my human's. The
    count by speaker class still counts every person."""
    from ouroboros import places
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    place = places.connect_place(tmp_path, connector="bridge", provider="telegram", account_id="bot-1", label="Team")
    places.edit_place(tmp_path, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="anton",
                      account_id="bot-1")
    room = presence_chat_id(conversation_key("telegram", "bot-1", "-100", "t1"))

    def said(minute, actor, text):
        return say(tmp_path, minute, text, room=room, source="presence:telegram", presence_provenance={"place_id": place.place_id},
                   transport={"provider": "telegram", "account_id": "bot-1", "conversation_id": "-100", "thread_id": "t1",
                              "actor": {"kind": "user", "platform_actor_id": actor, "display_name": actor.title()}})

    ann, bo, mine = said(40, "ann", "Could you check the release notes?"), said(41, "bo", "And the changelog."), None
    anton = said(42, "anton", "Ship it.")
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, room, ann, anton)
    others = tell(ctx, text="Two people asked for checks.", room_id=str(room),
                  over=[{"room_id": str(room), "from": _addr(ann), "to": _addr(bo)}],
                  quotes=[{"address": _addr(ann), "text": "Could you check the release notes?", "speaker": "human"}])
    assert others["ok"] and others["rows"] == 2, others
    facts = store.get(others["node_id"])["metadata"]
    assert facts["coverage_facts"]["by_author"] == {"human": 2}  # two people spoke
    assert (facts["told"], facts["coverage_facts"]["last_human"]) == ({"others": 2}, [])  # neither is my human
    assert "rows of people not confirmed as my human, taken as any row is: 2" in others["effect"].split("\n")
    assert "my human's messages:" not in others["effect"]
    assert "rooms whose last taken row is my human's" not in others["effect"]
    # The other direction: my human's own row is counted, quoted, and its room named as waiting for my reply.
    owner = tell(ctx, text="My human said to ship.", room_id=str(room),
                 over=[{"room_id": str(room), "from": _addr(anton), "to": _addr(anton)}],
                 quotes=[{"address": _addr(anton), "text": "Ship it.", "speaker": "human"}])
    facts = store.get(owner["node_id"])["metadata"]
    assert (facts["told"], facts["coverage_facts"]["last_human"]) == ({"quoted": 1}, [str(room)])
    assert f"rooms whose last taken row is my human's with no reply of mine after it: {room}" in owner["effect"]
    assert mine is None


def test_a_telling_says_when_it_was_written_unmarked_for_it_can_stand_as_its_first_sentence(tmp_path):
    """Any telling can stand as its first sentence on a tight window. Written by a request the host could not verify
    carried the lead instruction, its receipt says so, as a page's does; written with the mark, it says nothing."""
    from ouroboros import tool_call_log as calls
    from ouroboros.memory_fold_receipt import UNMARKED

    rooms, _rows = _install(tmp_path)
    alpha, store = rooms["alpha"], ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    a = [say(tmp_path, 40 + n, f"alpha {n}", room=alpha) for n in range(3)]
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, rows[0], rows[3])
    read_rows(ctx, alpha, a[0], a[2], "ra")

    def one(room, row):
        return {"room_id": str(room), "from": _addr(row), "to": _addr(row)}

    unmarked = tell(ctx, text="Within Main, unmarked.", over=[one(1, rows[0])])
    assert UNMARKED in unmarked["effect"].split("\n") and "lead_rule" not in store.get(unmarked["node_id"])["metadata"]
    with calls.invocation_scope({"chronicle_lead_rule": 1}):
        marked = tell(ctx, text="Within Main, marked.", over=[one(1, rows[1])])
    assert store.get(marked["node_id"])["metadata"]["lead_rule"] == 1 and UNMARKED not in marked["effect"]
    wide = tell(ctx, text="Across Main and alpha, unmarked.", over=[one(1, rows[2]), one(alpha, a[0])])
    assert wide["ok"] and UNMARKED in wide["effect"].split("\n")  # mine across conversations keeps that sentence
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, rows[3], rows[3])
    read_rows(kid, alpha, a[1], a[2], "ra")
    draft = tell(kid, text="A helper across Main and alpha, unmarked.", over=[one(1, rows[3]), one(alpha, a[1])],
                 quotes=whole(rows[3], a[1]))
    assert draft["ok"] and UNMARKED in draft["effect"].split("\n")
    page = json.loads(_chronicle_write(kid, kind="page", room_id=str(alpha), text="A page, unmarked.", covers={"to": _addr(a[2])},
                                       quotes=whole(a[2])))
    assert UNMARKED in page["effect"].split("\n")  # the page's own fact, as before


def test_the_exact_read_of_a_telling_counts_notes_apart_and_shows_what_changed_under_it(tmp_path):
    """``memory_read(node_id=<telling>)`` is where a telling drawn as its address sends its reader: it counts the
    rows it stands over without its notes, as every other reader does, and prints each record it holds or cites
    with the version it froze and what was signed since, as an account's read does for its sources."""
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(4)]
    page, cited = (mind_page(tmp_path, 1, rows[n], rows[n], f"Page {n}.") for n in range(2))
    ctx = ctx_for(tmp_path, "close001")
    note = json.loads(_chronicle_write(ctx, kind="note", text="A note of this work."))["node_id"]
    for n, ident in enumerate((page, cited)):
        read(ctx, call_id=f"p{n}", node_id=ident)
    read_rows(ctx, 1, rows[2], rows[3])
    told = tell(ctx, text="The matter.", cite=[cited], told=tag(rows[2], rows[3]),
                over=[page, {"from": _addr(rows[2]), "to": _addr(rows[3])}, {"note_ids": [note]}])["node_id"]
    before = _memory_read(ctx, node_id=told)
    assert f"stands over rows by room: 1 (2); notes: 1; records: page {page} (revision {page})" in before.split("\n")
    assert f"source page {page} (room 1): revision {page} used; memory_read(node_id={page}, revision={page}) reads that version; without revision, as it acts now" in before.split("\n")
    assert f"cited source page {cited} (room 1): revision {cited} used; " in before and "later corrections" not in before
    fix = store.correct(page, "Page 0, corrected after the telling.", shared.MIND).record["id"]
    late = store.correct(cited, "Page 1, corrected after the telling.", shared.MIND).record["id"]
    after = _memory_read(ctx, node_id=told)
    assert f"source page {page} (room 1): revision {page} used; later corrections not in this telling: {fix}; " in after
    assert f"cited source page {cited} (room 1): revision {cited} used; later corrections not in this telling: {late}; " in after
    assert "text:\nThe matter." in after  # the telling's own words are never rewritten
    # An account's exact read keeps its own words.
    account = store.publish_account(room_id="1", text="An account.", sources=[cited], author=shared.MIND).record["id"]
    assert f"later corrections not in this account: {late}" not in _memory_read(ctx, node_id=account)  # frozen at the corrected revision
    assert f"source page {cited} (room 1): revision {late} used; " in _memory_read(ctx, node_id=account)


def test_the_texts_about_an_offer_a_withdrawal_and_a_pages_coverage_say_only_what_is_so(tmp_path):
    """Four texts beside the behaviour each describes. An offer's receipt: it takes nothing until accepted, while
    its room's head does move. The exact reader of a pending offer: an offer, and what it WOULD stand over, never
    "stands over"; accepted, the same reader says "stands over"; withdrawn, what it named. A withdrawal's receipt
    and the ``accepted`` argument: what a telling held is released, which is not "stands again" (here the page it
    held was itself withdrawn meanwhile). A page's ``covers`` and its refusal: the same credits as ``over``."""
    from ouroboros.memory_fold_receipt import OFFERED
    from ouroboros.tools.chronicle import chronicle_tools

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(3)]
    page = mind_page(tmp_path, 1, rows[0], rows[0], "Page 0.")
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read(kid, call_id="p0", node_id=page)
    read_rows(kid, 1, rows[1], rows[1])
    head = store.room_head("1")
    offered = tell(kid, text="Page 0, said better.", over=[page, {"from": _addr(rows[1]), "to": _addr(rows[1])}],
                   quotes=whole(rows[1]))
    offer = offered["node_id"]
    # The offer's receipt, and the two facts it now states.
    assert offered["offer"] is True and OFFERED in offered["effect"].split("\n")
    assert "takes nothing until the integrating mind accepts it" in OFFERED and "changes no view" not in OFFERED
    assert store.room_head("1") > head and store.holder_of(page) is None and sha(rows[1]) not in store.sealed_row_refs("1")
    # Its exact reader, pending: an offer and what it would take.
    parent = ctx_for(tmp_path, "root0001")
    pending = read(parent, call_id="o0", node_id=offer)
    takes = f"rows by room: 1 (1); notes: 0; records: page {page} (revision {page})"
    assert "; candidate; offers to stand over 1 rows of 1 rooms and 1 records, " in pending.split("\n")[0]
    assert f"an offer that takes nothing until accepted; it would stand over {takes}" in pending.split("\n")
    assert "stands over" not in pending and "Later terminal rows" not in pending
    # Accepted, the same reader says it stands over them.
    assert json.loads(_chronicle_write(parent, kind="decision", target_id=offer, accepted=True, reason="read"))["ok"]
    acting = _memory_read(parent, node_id=offer)
    assert "; accepted; stands over 1 rows of 1 rooms and 1 records, " in acting.split("\n")[0]
    assert f"stands over {takes}" in acting.split("\n") and store.holder_of(page) == offer
    # The page it holds is withdrawn under it; then the telling. Its hold is released; the page does not stand again.
    assert store.decide(page, False, shared.MIND, "the page was wrong").ok
    gone = json.loads(_chronicle_write(parent, kind="decision", target_id=offer, accepted=False, reason="told wrongly"))
    assert gone["effect"].split("\n")[0].partition(" is ")[2] == (
        "withdrawn; the 1 row and 0 notes it sealed are released, and the 1 record it stood over is released from it "
        "(another holder, or that record's own withdrawal, may still keep it from the top)")
    assert store.holder_of(page) is None and store.interpret([store.get(page)])[0]["status"] == "rejected"
    assert page not in [r["id"] for r in store.room_records("1", kinds=("page",))]
    withdrawn = _memory_read(parent, node_id=offer)
    assert "; rejected; named 1 rows of 1 rooms and 1 records, " in withdrawn.split("\n")[0]
    assert f"withdrawn, it takes nothing now; it named {takes}" in withdrawn.split("\n") and "stands over" not in withdrawn
    # The schema: release, not "stands again"; a page's coverage by the credits ``over`` names. No description grew.
    schema = next(entry.schema for entry in chronicle_tools() if entry.name == "chronicle_write")
    texts = {name: field["description"] for name, field in schema["parameters"]["properties"].items()}
    assert "stands again" not in texts["accepted"] and "what it held is released" in texts["accepted"]
    assert "only rows and notes" not in texts["covers"] and "the same read and work credits as over" in texts["covers"]
    assert "my own work's rows; a finished work's rows through its gist when I was shown it whole, and the host's facts of it" in texts["over"]
    assert len(json.dumps(schema, ensure_ascii=False)) <= 9061
    # And the refusal of a page over rows its author has no credit for names those credits.
    refused = json.loads(_chronicle_write(ctx_for(tmp_path, "root0002"), kind="page", text="x", covers={"to": _addr(rows[2])}))
    assert refused["reason"] == "not_read" and "seals only" not in refused["detail"]
    assert "its own work's rows" in refused["detail"] and "through its gist" in refused["detail"]


def test_a_wake_is_told_of_a_telling_a_helpers_draft_and_an_offer_each_as_what_it_is(tmp_path):
    """The journal changes a Background Consciousness wake observes (``memory_inventory.memory_changes``) name a
    telling with what it stands over, a helper's telling as its draft and an offer as an offer that takes nothing
    yet: an offer its parent never decided is visible to a wake here and nowhere else. The older kinds' lines are
    the same bytes."""
    from ouroboros import memory_inventory as mi

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(6)]
    page = mind_page(tmp_path, 1, rows[0], rows[0], "A page.")
    boundary = {"sequence": store.get(page)["sequence"], "record_id": page}
    before = [line for _kind, _none, line in mi.memory_changes(tmp_path, {"sequence": 0, "record_id": None}, set())[0]]
    assert before == [f"- page {page} in room 1, by mind (root, task t1): seals 1 row; memory_read(node_id='{page}')"]
    ctx = ctx_for(tmp_path, "close001")
    read(ctx, call_id="p0", node_id=page)
    read_rows(ctx, 1, rows[1], rows[2])
    mine = tell(ctx, text="The matter as it stands.", over=[page, {"from": _addr(rows[1]), "to": _addr(rows[2])}],
                told=tag(rows[1], rows[2]))["node_id"]
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, rows[3], rows[4])
    draft = tell(kid, text="What I saw.", over=[{"from": _addr(rows[3]), "to": _addr(rows[4])}],
                 quotes=whole(rows[3], rows[4]))["node_id"]
    read(kid, call_id="t0", node_id=mine)
    offer = tell(kid, text="The matter, said better.", over=[mine])
    assert offer["offer"] is True
    lines = [line for _kind, _none, line in mi.memory_changes(tmp_path, boundary, set())[0]]
    assert lines == [
        f"- telling {mine} in room 1, by mind (root, task close001): stands over 2 rows of 1 room and 1 record; "
        f"memory_read(node_id='{mine}')",
        f"- telling draft {draft} in room 1, by helper (child, task kid00001): stands over 2 rows of 1 room and 0 records; "
        f"memory_read(node_id='{draft}')",
        f"- telling offer {offer['node_id']} in room 1, by helper (child, task kid00001): offers to stand over 0 rows "
        f"of 0 rooms and 1 record, and takes nothing until the integrating mind accepts it; "
        f"memory_read(node_id='{offer['node_id']}')"]
    assert mi.memory_changes(tmp_path, {"sequence": 0, "record_id": None}, set())[0][0][2] == before[0]  # a page's line as it was


def test_quotes_are_checked_by_speaker_and_the_receipt_counts_my_humans_rows(tmp_path):
    _install(tmp_path)
    asked = say(tmp_path, 30, "ship it on Friday", client_message_id="q-1")
    answered = say(tmp_path, 31, "I will ship it on Friday", direction="out", task_id="ship0001", root_task_id="ship0001")
    again = say(tmp_path, 32, "and tell me when it is out", client_message_id="q-2")
    ctx = ctx_for(tmp_path, "ship0001")
    read_rows(ctx, 1, asked, again)
    over = [{"from": _addr(asked), "to": _addr(again)}]
    wrong = tell(ctx, text="Shipping.", over=over, quotes=[{"address": _addr(answered), "text": "ship it", "speaker": "human"}])
    assert (wrong["ok"], wrong["reason"]) == (False, "quote_mismatch")
    told = tell(ctx, text="Shipping on Friday; they want word when it is out.", over=over, told=tag(again),
                quotes=[{"address": _addr(asked), "text": "ship it on Friday", "speaker": "human"}])
    assert told["ok"] and told["rows"] == 3
    facts = ChronicleStore(tmp_path).get(told["node_id"])["metadata"]
    assert (facts["told"], facts["coverage_facts"]["last_human"]) == ({"quoted": 1, "named": [_addr(again)]}, ["1"])
    assert "my human's messages: 1 quoted whole, 1 named as told" in told["effect"].split("\n")
    assert "rooms whose last taken row is my human's with no reply of mine after it: 1" in told["effect"]


# --- the old kinds under the same read floor, each rule in both directions -----------------------------------------
# A new page, part, account or shown selection meets the floor a telling meets, whoever writes it. Records already
# in a journal are untouched: these tests only write new ones.

def old(ctx, kind, **args):
    return json.loads(_chronicle_write(ctx, kind=kind, text=args.pop("text", "What happened."), **args))


def shown_main(root, task):
    """A focus whose accepted request carried Main's view whole: its spoken rows are rows it was shown."""
    snapshot, text = _view(root, MAIN_TASK)
    ctx = ctx_for(root, task)
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
    reading.note_view(ctx, None, [{"role": "system", "content": text}])
    return ctx


def test_a_root_seals_every_row_of_its_own_work_by_task_ids_and_another_focus_is_refused_with_the_readers(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    own = [say(tmp_path, 30 + n, f"my row {n}", direction="out", task_id="own00001", root_task_id="own00001") for n in range(3)]
    before = journal(tmp_path)
    other = old(ctx_for(tmp_path, "other001"), "page", covers={"task_ids": ["own00001"]})
    assert (other["ok"], other["reason"]) == (False, "not_read") and journal(tmp_path) == before
    left = other["left_open"][coverage.UNREAD_LEFT]
    assert (left["count"], left["from"], left["to"]) == (3, _addr(own[0]), _addr(own[2]))
    assert left["readers"] == [f"memory_read(room_id='1', rows=true, from='{_addr(own[0])}', to='{_addr(own[2])}')"]
    page = old(ctx_for(tmp_path, "own00001"), "page", covers={"task_ids": ["own00001"]})
    assert page["ok"] and page["rows"] == 3 and page["coverage_facts"]["left_open"] == {}
    assert {sha(row) for row in own} <= store.sealed_row_refs("1") and "through_gist" not in page


def test_main_seals_the_range_it_was_shown_whole_and_a_partly_read_range_leaves_the_rest_open_and_named(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}", direction="in" if n % 2 == 0 else "out") for n in range(4)]
    ctx = shown_main(tmp_path, "turn0001")
    later = [say(tmp_path, 40 + n, f"said after the view {n}") for n in range(2)]  # rows no view of this focus drew
    whole = {"from": _addr(rows[0]), "to": _addr(rows[3])}
    stranger = old(ctx_for(tmp_path, "blind001"), "page", covers=whole)  # the same range, never shown to this focus
    assert (stranger["ok"], stranger["reason"]) == (False, "not_read")
    assert stranger["left_open"][coverage.UNREAD_LEFT]["count"] == 4 and not store.sealed_row_refs("1") & {sha(r) for r in rows}
    partly = old(ctx, "page", covers={"from": _addr(rows[2]), "to": _addr(later[1])}, told=tag(rows[2]))
    assert partly["ok"] and partly["rows"] == 2  # what it was shown is sealed; the rest stays open, named with its reader
    left = partly["coverage_facts"]["left_open"][coverage.UNREAD_LEFT]
    assert (left["count"], left["from"], left["to"]) == (2, _addr(later[0]), _addr(later[1]))
    assert left["readers"] == [f"memory_read(room_id='1', rows=true, from='{_addr(later[0])}', to='{_addr(later[1])}')"]
    sealed = store.sealed_row_refs("1")
    assert {sha(rows[2]), sha(rows[3])} <= sealed and not {sha(row) for row in later} & sealed
    assert store.get(partly["node_id"])["metadata"]["coverage_facts"]["left_open"] == partly["coverage_facts"]["left_open"]
    rest = old(ctx, "page", covers={"from": _addr(rows[0]), "to": _addr(rows[1])}, told=tag(rows[0]))
    assert rest["ok"] and rest["rows"] == 2 and rest["coverage_facts"]["left_open"] == {}  # a close it read whole: all of it


def test_a_foreign_finished_work_is_sealed_through_its_gist_carried_whole_and_refused_when_the_gist_was_cut(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    gist = "The count is done. Two crates were short."
    foreign = [say(tmp_path, 30, "Counted every crate: " + "the tally by row and by shelf, " * 12, direction="out",
                   task_id="other001", root_task_id="other001", reply_attempt=1),
               _finish(31, 1, "other001", wake_summary=gist, wake_summary_own=True,
                       terminal_time={"attempt": {"task_id": "other001", "task_attempt": 1}})]
    _append(tmp_path, foreign[1])
    snapshot, _whole = _view(tmp_path, MAIN_TASK)
    form = ("F2", ("work:other001:final",))
    drawn = mv.render_room(snapshot, mv.FloorLevel((form,)))  # the work as one line with its gist, its reply not whole

    def focus(task, sent):
        ctx = ctx_for(tmp_path, task)
        ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, [form]).context_fit_plan, "max"
        reading.note_view(ctx, None, [{"role": "system", "content": sent}])
        return ctx

    cut = old(focus("cut00001", drawn.replace(gist, "The count is done.")), "page", covers={"task_ids": ["other001"]})
    assert (cut["ok"], cut["reason"]) == (False, "not_read") and cut["left_open"][coverage.UNREAD_LEFT]["count"] == 2
    assert cut["left_open"][coverage.UNREAD_LEFT]["readers"][0].startswith("memory_read(room_id='1', rows=true, from=")
    assert not {sha(row) for row in foreign} & store.sealed_row_refs("1")
    page = old(focus("gist0001", drawn), "page", covers={"task_ids": ["other001"]})
    assert page["ok"] and page["rows"] == 2 and page["through_gist"] == {"count": 2, "task_ids": ["other001"]}
    assert store.get(page["node_id"])["covers"]["through_gist"] == {"count": 2, "task_ids": ["other001"]}
    assert {sha(row) for row in foreign} <= store.sealed_row_refs("1")
    assert "2 rows of them taken through the gist of their finished work, not as rows read: task other001" in page["effect"]


def test_a_conversation_page_seals_the_rooms_its_author_read_and_names_the_others(tmp_path):
    from tests.test_chronicle_tools import _github_row

    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    issues = [_github_row("repo.1", "i1", 1, "first issue"), _github_row("repo.1", "i2", 2, "second issue"),
              _github_row("repo.1", "i3", 3, "third issue")]
    for row in issues:
        _append(tmp_path, row)
    i1, i2, i3 = (str(row["chat_id"]) for row in issues)
    ctx = ctx_for(tmp_path, "place001")
    covers = {"to": _addr(issues[2]), "conversation": True}
    nothing = old(ctx, "page", room_id=i3, covers=covers)
    assert (nothing["ok"], nothing["reason"]) == (False, "not_read") and nothing["left_open"][coverage.UNREAD_LEFT]["count"] == 3
    read_rows(ctx, i1, issues[0], issues[0], "r1")
    read_rows(ctx, i3, issues[2], issues[2], "r3")
    page = old(ctx, "page", room_id=i3, covers=covers)
    assert page["ok"] and page["rows"] == 2 and page["rooms"] == sorted([i1, i3])
    assert store.get(page["node_id"])["covers"]["rooms"] == {i1: [sha(issues[0])], i3: [sha(issues[2])]}
    left = page["coverage_facts"]["left_open"][coverage.UNREAD_LEFT]
    assert left["count"] == 1 and left["readers"] == [
        f"memory_read(room_id='{i2}', rows=true, from='{_addr(issues[1])}', to='{_addr(issues[1])}')"]
    assert sha(issues[1]) not in store.sealed_row_refs(i2)  # the room it did not read stays open


def test_a_part_an_account_and_a_shown_selection_over_an_unread_record_are_refused_with_its_reader(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    pages = [mind_page(tmp_path, 1, rows[n], rows[n], f"Page {n}.") for n in range(2)]
    ctx = ctx_for(tmp_path, "acct0001")
    read(ctx, call_id="p0", node_id=pages[0])
    unread = [{"id": pages[1], "kind": "page", "reader": f"memory_read(node_id='{pages[1]}')"}]
    before = journal(tmp_path)
    for refused in (old(ctx, "part", member_ids=pages, room_id="1"),
                    old(ctx, "account", sources=pages, room_id="1")):
        assert (refused["ok"], refused["reason"], refused["conflict_ids"]) == (False, "not_read", [pages[1]])
        assert refused["left"] == {"unread": unread}
    assert journal(tmp_path) == before  # an unread member is never dropped silently: nothing was written
    account = old(ctx, "account", sources=[pages[0]], room_id="1")
    assert account["ok"] and account["sources"] == 1
    shown = old(ctx, "selection", target_id=account["node_id"], replaces=pages, reason="told once")
    assert (shown["ok"], shown["reason"], shown["left"]) == (False, "not_read", {"unread": unread})
    # Hiding an account, and withdrawing a record, need no re-read.
    hidden = old(ctx_for(tmp_path, "blind001"), "selection", target_id=account["node_id"], replaces=[], shown=False, reason="not now")
    assert hidden["ok"]
    assert old(ctx_for(tmp_path, "blind002"), "decision", target_id=pages[1], accepted=False, reason="told wrongly")["ok"]
    # Read, each of them stands.
    read(ctx, call_id="p1", node_id=pages[0])
    assert old(ctx, "selection", target_id=account["node_id"], replaces=[pages[0]], reason="told once")["ok"]
    more = [say(tmp_path, 40 + n, f"later {n}") for n in range(2)]
    later = [mind_page(tmp_path, 1, more[n], more[n], f"Later page {n}.") for n in range(2)]
    for n, page in enumerate(later):
        read(ctx, call_id=f"l{n}", node_id=page)
    part = old(ctx, "part", member_ids=later, room_id="1", expected_sequence=store.room_head("1"))
    assert part["ok"], part
    assert store.holder_of(later[0]) == part["node_id"]


def test_an_account_stands_on_the_versions_its_author_read_and_a_later_revision_is_unread(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    row = say(tmp_path, 30, "a word")
    page = mind_page(tmp_path, 1, row, row, "The page as first written.")
    ctx = ctx_for(tmp_path, "acct0001")
    read(ctx, call_id="p0", node_id=page)
    fix = store.correct(page, "A correction signed after the read.", shared.MIND)
    assert fix.ok
    newer = old(ctx, "account", sources=[{"id": page, "revision": fix.record["id"]}], room_id="1")
    assert (newer["ok"], newer["reason"]) == (False, "not_read")
    assert newer["left"]["unread"] == [{"id": page, "kind": "page",
                                        "reader": f"memory_read(node_id='{page}', revision='{fix.record['id']}')"}]
    account = old(ctx, "account", sources=[page], room_id="1")  # named without a revision: the one its author read
    assert account["ok"] and store.get(account["node_id"])["sources"][0]["revision"] == page
    read(ctx, call_id="p1", node_id=page)  # read again, now with the correction
    current = old(ctx, "account", text="With the correction.", sources=[page], room_id="1")
    assert current["ok"] and store.get(current["node_id"])["sources"][0]["revision"] == fix.record["id"]


@pytest.mark.parametrize("kind", ["account", "telling"])
def test_a_peer_correcting_my_sources_during_a_busy_write_stays_beside_it(tmp_path, monkeypatch, kind):
    ctx, store, _ = _work(tmp_path)
    first, second = [store.publish_page(room_id="1", text=f"Page {n}.", author=WRITER, covers={
        "rows": [f"row{n}"], "stream_span": [n, n]}).record["id"] for n in range(2)]
    mine = store.correct(second, "My addition.", WRITER).record["id"]
    note = store.write_note(room_id="1", task_id=ctx.task_id, text="My note.", author=WRITER).record["id"]
    versions, later = {first: first, second: mine, note: note}, {}
    args = ({"sources": [first, {"id": second}, note]} if kind == "account" else
            {"over": [first, {"tellings_of": {"room_id": "1"}}], "cite": [note]})
    with contextlib.ExitStack() as reader:
        reader.enter_context(store._index())

        def meanwhile(n):
            reader.close()
            for ident, revision in versions.items():
                later[ident] = store.correct(ident, "Another task's addition.", shared.MIND,
                                             expected_revision=revision).record["id"]

        pauses = _Pauses(monkeypatch, meanwhile)
        saved = old(ctx, kind, **args)
    assert saved["ok"] and len(pauses.slept) == 1
    shown = store.interpret([store.get(saved["node_id"])])[0]
    refs = shown["sources"] if kind == "account" else [*shown["over"]["tellings"], *shown["cite"]]
    assert {ref["id"]: ref["revision"] for ref in refs} == versions
    assert all(ref["later_corrections"] == [later[ref["id"]]] for ref in refs)
    # Knowing my original does not let me name the peer's correction until I read it.
    explicit = {"sources" if kind == "account" else "cite": [{"id": note, "revision": later[note]}]}
    assert old(ctx, kind, **explicit)["reason"] == "not_read"
    read(ctx, node_id=note)
    assert old(ctx, kind, **explicit)["ok"]


@pytest.mark.parametrize("kind", ["page", "telling"])
def test_a_busy_seal_checks_only_the_notes_it_takes(tmp_path, monkeypatch, kind):
    from ouroboros import dialogue_store

    ctx, store, _ = _work(tmp_path)
    note, other = [store.write_note(room_id="1", task_id=task, text="Check the count.", author=WRITER).record["id"]
                   for task in (ctx.task_id, "other001")]
    mine = store.correct(note, "Twelve crates.", WRITER).record["id"]
    if kind == "page":  # the task selector takes its note without naming it
        dialogue_store.append(tmp_path, "chat", shared.msg(_ts(1), "Counted.", direction="out", task_id=ctx.task_id))
        args = {"covers": {"task_ids": [ctx.task_id]}}
    else:
        args = {"over": [{"note_ids": [note]}]}

    def while_busy(target, revision):
        with contextlib.ExitStack() as reader:
            reader.enter_context(store._index())

            def meanwhile(n):
                reader.close()
                assert store.correct(target, "One was empty.", shared.MIND, expected_revision=revision).ok

            pauses = _Pauses(monkeypatch, meanwhile)
            result = old(ctx, kind, **args)
        assert len(pauses.slept) == 1
        return result

    refused = while_busy(note, mine)
    assert not refused["ok"] and refused["reason"] == "revision_conflict" and refused["conflict_ids"] == [note]
    assert not store.sealed_row_refs("1") and not store.records(kinds=[kind])
    assert old(ctx, kind, **({"covers": {"note_ids": [note]}} if kind == "page" else args))["reason"] == "not_read"
    assert "One was empty." in read(ctx, node_id=note)
    saved = while_busy(other, other)
    assert saved["ok"] and f"note:{note}" in store.sealed_row_refs("1") and f"note:{other}" not in store.sealed_row_refs("1")


@pytest.mark.parametrize("route", ["decision", "batch", "telling"])
def test_accepting_an_offer_never_seals_a_note_corrected_during_the_wait(tmp_path, monkeypatch, route):
    parent, store, _ = _work(tmp_path)
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    pages = [store.publish_page(room_id="1", author=WRITER, text=f"Page {n}.",
                                covers={"rows": [f"row{n}"], "stream_span": [n, n]}).record["id"] for n in range(2)]
    notes = [store.write_note(room_id="2", task_id="other001", author=WRITER, text=f"Count {n}.").record["id"]
             for n in range(2)]
    assert store.correct(notes[0], "Twelve.", WRITER).ok  # read before the offer
    offers = []
    for n, (page, note) in enumerate(zip(pages, notes)):
        read(kid, call_id=f"p{n}", node_id=page)
        read(kid, call_id=f"n{n}", node_id=note)
        offer = tell(kid, text=f"Count {n}.", over=[page, {"room_id": "2", "note_ids": [note]}])
        assert offer["offer"] and store.get(offer["node_id"])["over"]["rooms"] == {"2": [f"note:{note}"]}
        read(parent, call_id=f"o{n}", node_id=offer["node_id"])
        offers.append(offer["node_id"])

    before = store.newest_sequence()
    with contextlib.ExitStack() as reader:
        reader.enter_context(store._index())

        def meanwhile(n):
            reader.close()
            assert store.correct(notes[1], "One was empty.", shared.MIND).ok

        pauses = _Pauses(monkeypatch, meanwhile)
        if route == "telling":
            refused = tell(parent, text="Both counts.", over=offers, accept=offers, reason="checked")
        else:
            targets = {"target_id": offers[1]} if route == "decision" else {"target_ids": offers}
            refused = old(parent, "decision", accepted=True, reason="checked", **targets)
    assert len(pauses.slept) == 1
    assert not refused["ok"] and refused["reason"] == "revision_conflict" and refused["conflict_ids"] == [notes[1]]
    correction, = store.records(after_seq=before)
    assert correction["kind"] == "correction" and refused["current_revision"] == correction["id"]
    assert not store.sealed_row_refs("2") and all(store.holder_of(page) is None for page in pages)
    assert old(parent, "decision", target_id=offers[0], accepted=True, reason="still current")["ok"]
    assert store.sealed_row_refs("2") == {f"note:{notes[0]}"}


def test_a_call_that_carries_no_reading_record_is_answered_typed_and_keeps_its_own_work(tmp_path):
    """A call resumed from before the floor carries an empty record: no crash. Its own work's rows and its opening
    are its own all the same; anything else is refused ``not_read`` with the readers."""
    _install(tmp_path)
    opening = say(tmp_path, 30, "please count the crates", client_message_id="open-1")
    own = say(tmp_path, 31, "counted: 12", direction="out", task_id="own00001", root_task_id="own00001")
    foreign = say(tmp_path, 32, "another focus speaks", direction="out", task_id="other001", root_task_id="other001")
    ctx = ctx_for(tmp_path, "own00001", meta={"origin_message_ref": chat_chain.row_address(opening)})
    ctx._accumulated_usage = None  # nothing saved with the work
    assert reading.record_of(ctx)["rooms"] == {} and reading.record_of(ctx)["nodes"] == []
    page = old(ctx, "page", covers={"from": _addr(opening), "to": _addr(foreign)}, told=tag(opening))
    assert page["ok"] and page["rows"] == 2
    left = page["coverage_facts"]["left_open"][coverage.UNREAD_LEFT]
    assert left["count"] == 1 and left["from"] == _addr(foreign) and sha(own) in ChronicleStore(tmp_path).sealed_row_refs("1")
    refused = old(ctx, "page", covers={"from": _addr(foreign), "to": _addr(foreign)})
    assert (refused["ok"], refused["reason"]) == (False, "not_read") and refused["left_open"][coverage.UNREAD_LEFT]["readers"]


def test_a_telling_told_anew_after_the_wait_has_no_second_allowance(tmp_path, monkeypatch):
    """Another writer took one of its records in the pause: the telling meets that, is told anew over the rest
    (``chronicle_telling.write_telling``) and finds the index busy again."""
    ctx, store, _ids = _work(tmp_path)
    pages = [store.publish_page(room_id="1", text=f"page {n}", author=WRITER, covers={
        "mode": "range", "rows": [f"row{n}"], "stream_span": [n, n]}).record["id"] for n in range(2)]
    publish, published = ChronicleStore.publish_telling, []
    with contextlib.ExitStack() as reader:
        def publishing(mine, **telling):
            published.append([each["id"] for each in telling["tellings"]])
            reader.enter_context(store._index())
            return publish(mine, **telling)

        def meanwhile(n):
            if n == 1:
                reader.close()
                assert publish(store, room_id="1", text="another's", author=WRITER, tellings=pages[:1]).ok

        monkeypatch.setattr(ChronicleStore, "publish_telling", publishing)
        pauses = _Pauses(monkeypatch, meanwhile, PAUSE_SEC=20)
        refused = _chronicle_write(ctx, kind="telling", text="mine", over=pages)
    assert "ChronicleBusy" in refused and published == [pages, pages[1:]] and sum(pauses.slept) == 60
    assert [record["text"] for record in store.records() if record["kind"] == "telling"] == ["another's"]


def test_a_racing_duplicate_still_reports_the_saved_telling_if_its_revision_cannot_be_read(tmp_path, monkeypatch):
    ctx, store, _ = _work(tmp_path)
    page = store.publish_page(room_id="1", text="Source.", author=WRITER,
                              covers={"mode": "range", "rows": ["row"], "stream_span": [0, 0]}).record
    publish, readers = ChronicleStore.publish_telling, []

    def unreadable(reader, *args, **kwargs):
        readers.append(reader._wait)
        raise OSError("unavailable")

    def concurrent(self, **kwargs):
        # A different publisher wins between the initial lookup and publication of the same telling.
        saved = publish(store, **kwargs)
        assert saved.ok
        repeated = publish(self, **kwargs)
        assert repeated.reason == "unchanged" and repeated.record == saved.record
        monkeypatch.setattr(ChronicleStore, "interpret", unreadable)
        return repeated

    monkeypatch.setattr(ChronicleStore, "publish_telling", concurrent)
    reply = tell(ctx, text="Kept.", over=[page["id"]])
    assert reply["ok"] and reply["reason"] == "unchanged" and readers == [None]
    assert f"saved: telling {reply['node_id']}" in reply["effect"] and "OSError" in reply["effect"]
    assert len(store.records(kinds=["telling"])) == 1
