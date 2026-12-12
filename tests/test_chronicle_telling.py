"""``chronicle_write(kind='telling')`` at the tool's own seam, with a real reading record.

Every author meets one read floor: a telling takes what its author was shown whole or read (exact reads an accepted
request delivered, a view's whole rows, its own work's rows and opening, a finished work's rows through a gist it
was carried whole), leaves the rest where it stood with the exact reader, and never takes what another acting record
holds. A delegated focus's telling is its draft, or an offer over a record the mind wrote. Each rule in both
directions; no test calls a model or the network.
"""
from __future__ import annotations

import json

from ouroboros import chat_chain, memory_coverage as coverage, memory_reading as reading, memory_view as mv
from ouroboros.chronicle_import import row_lineage
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.tools.chronicle import _chronicle_write, _memory_read, publish_covered_page
from ouroboros.tools.registry import ToolContext
from tests import _memory_inventory_shared as shared
from tests.test_memory_reading_follows_delivery import _append, _ctx, _finish, read
from tests.test_memory_view_room import MAIN_TASK, _addr, _install, _ts, _view

CHILD = {"delegation_role": "subagent", "parent_task_id": "root0001", "root_task_id": "root0001"}


def ctx_for(root, task="root0001", room=1, meta=None):
    return ToolContext(repo_dir=root, drive_root=root, task_id=task, current_chat_id=room,
                       **({"task_metadata": dict(meta)} if meta else {}))


def tell(ctx, **args):
    return json.loads(_chronicle_write(ctx, kind="telling", **args))


def say(root, minute, text, room=1, **extra):
    row = shared.msg(_ts(minute), text, chat_id=room, **extra)
    _append(root, row)
    return row


def sha(row):
    return chat_chain.row_address(row)["row_sha256"]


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
    told = tell(ctx, text="The matter as it stands now.", over=[earlier, {"to": _addr(rows[3])}])
    assert told["ok"] and told["kind"] == "telling" and told["records"] == 1 and told["rows"] == 2
    record = store.get(told["node_id"])
    assert record["over"]["rooms"] == {"1": [sha(rows[2]), sha(rows[3])]}
    assert [ref["id"] for ref in record["over"]["tellings"]] == [earlier] and store.holder_of(earlier) == told["node_id"]
    # The open rows it was not shown stay open and are counted with their reader; the story's top count is unchanged.
    unread = [item for item in record["over"]["left"]["unread"] if item.get("room") == "1"]
    assert unread and unread[0]["count"] >= 1 and unread[0]["reader"].startswith("memory_read(room_id='1', rows=true, from=")
    assert sha(rows[2]) in store.sealed_row_refs("1") and len(tops(store, 1)) == len(standing)
    assert "left where it stood (not shown to me whole nor read)" in told["effect"] and "advice" not in told["effect"]
    # The reader prints what it stands over; the same call again is its first receipt and no new journal line.
    assert f"page {earlier} (revision {earlier})" in _memory_read(ctx, node_id=told["node_id"])
    after = journal(tmp_path)
    again = tell(ctx, text="The matter as it stands now.", over=[earlier, {"to": _addr(rows[3])}])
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
    told = tell(ctx, text="Alpha and beta, told once.", over=over, room_id="1")
    assert told["ok"] and told["rooms"] == sorted([str(alpha), str(beta)]) and told["records"] == 2 and "left" not in told
    assert store.get(told["node_id"])["room_id"] == "1" and store.held_members(told["node_id"]) == pages
    assert sha(b[3]) not in store.sealed_row_refs(str(beta))  # a row no selector named stays open
    # Another focus that read the same things: what the first telling holds is left with its id, the free row is taken.
    other = ctx_for(tmp_path, "wide0002")
    read(other, call_id="p0", node_id=pages[0])
    read_rows(other, beta, b[2], b[3], "rb")
    held = tell(other, text="Alpha again.", over=[pages[0], {"room_id": str(beta), "from": _addr(b[2]), "to": _addr(b[2])}])
    assert (held["ok"], held["reason"], held["conflict_ids"]) == (False, "already_held", [told["node_id"]])
    mixed = tell(other, text="What was left of beta.", room_id=str(beta),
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
    both = tell(ctx, text="Main and alpha.", over=[one("1", main[1]), one(alpha, a[0])])
    assert scope_of(both)["conversations"] == sorted(["main", f"project:{alpha}"])
    # A telling under it gives the conversations it recorded: with another repository it stands over two.
    read(ctx, call_id="t0", node_id=place["node_id"])
    wide = tell(ctx, text="Both repositories.", room_id=other, over=[place["node_id"], one(other, issues[2])])
    assert scope_of(wide)["conversations"] == ["github:me:repo.1", "github:me:repo.2"]
    # An account belongs to no one conversation: it is named, and so is a telling over the telling that holds it.
    account = store.publish_account(room_id="1", text="An account.", sources=[page], author=shared.MIND).record["id"]
    read(ctx, call_id="a0", node_id=account)
    over_account = tell(ctx, text="The account, retold.", over=[account, one("1", main[2])])
    assert scope_of(over_account)["conversations"] == ["main"] and scope_of(over_account)["across"] == [account]
    read(ctx, call_id="t1", node_id=over_account["node_id"])
    nested = tell(ctx, text="And once more.", over=[over_account["node_id"], one("1", main[3])])
    assert scope_of(nested)["conversations"] == ["main"] and scope_of(nested)["across"] == [account]
    # A telling from before the fact records none: one over it names it as lying across, never a guess.
    plain = store.publish_telling(room_id=alpha, text="Written before the fact.", author=shared.MIND,
                                  rooms={alpha: [sha(a[1])]})
    assert plain.ok and "scope" not in plain.record["over"]
    read(ctx, call_id="t2", node_id=plain.record["id"])
    over_plain = tell(ctx, text="Over the old one.", room_id=alpha, over=[plain.record["id"]])
    assert scope_of(over_plain) == {"conversations": [], "across": [plain.record["id"]]}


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
                  text="And how it began.", over=[{"from": _addr(opening), "to": _addr(foreign)}])
    assert ranged["ok"] and store.get(ranged["node_id"])["over"]["rooms"] == {"1": [sha(opening)]}
    left = ranged["left"]
    assert left["held"][0]["holder"] == closed["node_id"] and left["held"][0]["count"] == 3
    assert left["unread"][0]["count"] == 1 and left["unread"][0]["from"] == _addr(foreign)
    assert {sha(row) for row in own} <= store.sealed_row_refs("1") and sha(foreign) not in store.sealed_row_refs("1")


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


def test_a_helpers_telling_is_its_draft_and_over_the_minds_page_an_offer_the_mind_takes(tmp_path):
    _install(tmp_path)
    store = ChronicleStore(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(8)]
    pages = [mind_page(tmp_path, 1, rows[n], rows[n], f"Page {n}.") for n in range(3)]
    kid = ctx_for(tmp_path, "kid00001", meta=CHILD)
    read_rows(kid, 1, rows[6], rows[7])
    draft = tell(kid, text="What I saw.", over=[{"from": _addr(rows[6]), "to": _addr(rows[7])}])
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
    told = tell(ctx, text="Shipping on Friday; they want word when it is out.", over=over,
                quotes=[{"address": _addr(asked), "text": "ship it on Friday", "speaker": "human"}])
    assert told["ok"] and told["rows"] == 3
    facts = ChronicleStore(tmp_path).get(told["node_id"])["metadata"]["coverage_facts"]
    assert (facts["human_rows"], facts["human_rows_quoted"], facts["last_human"]) == (2, 1, ["1"])
    assert "my human's rows among the rows taken: 2, 1 quoted here" in told["effect"]
    assert "rooms whose last taken row is my human's with no reply of mine after it: 1" in told["effect"]


# --- the old writers as they act today for an integrating author, beside what the read floor would say ------------
# The capability these calls have now, pinned before any floor reaches them: each seals what it names. ``_floor``
# asks the telling's own floor about the same rows, so each test also states whether that call would keep its result.

def _floor(root, ctx, author_task, room, rows):
    sorted_rows = coverage.sort_rows(root, reading.record_of(ctx), {"kind": "mind", "task_id": author_task},
                                     [(str(room), (chat_chain.row_address(row), row, n)) for n, row in enumerate(rows)],
                                     row_lineage(root))
    return {name: len(entries) for name, entries in sorted_rows.items() if entries}


def old_page(ctx, **covers):
    return json.loads(_chronicle_write(ctx, kind="page", text="What happened.", covers=covers))


def test_today_a_root_seals_its_own_finished_work_by_task_ids_and_the_floor_would_too(tmp_path):
    _install(tmp_path)
    own = [say(tmp_path, 30 + n, f"my row {n}", direction="out", task_id="own00001", root_task_id="own00001") for n in range(3)]
    ctx = ctx_for(tmp_path, "own00001")
    page = old_page(ctx, task_ids=["own00001"])
    assert page["ok"] and page["rows"] == 3 and {sha(row) for row in own} <= ChronicleStore(tmp_path).sealed_row_refs("1")
    assert _floor(tmp_path, ctx, "own00001", 1, own) == {coverage.READ: 3}


def test_today_main_seals_the_open_rows_it_was_shown_whole_and_the_floor_would_too(tmp_path):
    _install(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}", direction="in" if n % 2 == 0 else "out") for n in range(4)]
    snapshot, text = _view(tmp_path, MAIN_TASK)
    ctx = ctx_for(tmp_path, "turn0001")
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot).context_fit_plan, "max"
    reading.note_view(ctx, None, [{"role": "system", "content": text}])
    shown = reading.record_of(ctx)["rooms"]["1"]["spans"]
    assert shown  # the view drew the room's spoken rows whole
    page = old_page(ctx, **{"from": _addr(rows[0]), "to": _addr(rows[3])})
    assert page["ok"] and page["rows"] == 4
    positions = {address["row_sha256"]: pos for address, _row, pos in chat_chain.iter_room_rows(tmp_path, "1")}
    assert all(reading.inside(shown, positions[sha(row)]) for row in rows)  # each is a row the floor counts as read


def test_today_an_account_stands_on_pages_its_author_read_and_the_floor_would_know_them(tmp_path):
    _install(tmp_path)
    rows = [say(tmp_path, 30 + n, f"word {n}") for n in range(2)]
    pages = [mind_page(tmp_path, 1, rows[n], rows[n], f"Page {n}.") for n in range(2)]
    ctx = ctx_for(tmp_path, "acct0001")
    for n, page in enumerate(pages):
        read(ctx, call_id=f"p{n}", node_id=page)
    account = json.loads(_chronicle_write(ctx, kind="account", text="Both pages, connected.", sources=pages, room_id="1"))
    assert account["ok"] and account["sources"] == 2
    store, record = ChronicleStore(tmp_path), reading.record_of(ctx)
    assert all(coverage.knows(record, {"task_id": "acct0001"}, store.get(page)) for page in pages)
    assert not coverage.knows(reading.record_of(ctx_for(tmp_path, "other001")), {"task_id": "other001"}, store.get(pages[0]))


def test_today_a_page_seals_a_foreign_work_named_by_task_ids_that_the_floor_would_leave_unread(tmp_path):
    """The case that would change: a finished work of another focus, never read and shown at most as its task's line.
    Today the mind's page by ``task_ids`` seals its rows; the read floor counts them unread, so a page under that
    floor would take nothing here (the telling over the same selector is refused ``not_read``)."""
    _install(tmp_path)
    foreign = [say(tmp_path, 30, "their reply", direction="out", task_id="other001", root_task_id="other001"),
               _finish(31, 1, "other001")]
    _append(tmp_path, foreign[1])
    ctx = ctx_for(tmp_path, "close001")
    assert _floor(tmp_path, ctx, "close001", 1, foreign) == {coverage.UNREAD: 2}
    refused = tell(ctx, text="Their work.", over=[{"task_ids": ["other001"]}])
    assert (refused["ok"], refused["reason"]) == (False, "not_read")
    page = old_page(ctx, task_ids=["other001"])
    assert page["ok"] and page["rows"] == 2 and {sha(row) for row in foreign} <= ChronicleStore(tmp_path).sealed_row_refs("1")
