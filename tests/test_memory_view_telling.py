"""The memory view of a journal that holds tellings, at the view's own seams.

Every journal here is written through the store and ``chronicle_write(kind='telling')`` with a real reading record
(the helpers of ``tests/test_chronicle_telling.py``), then captured and rendered as a focus would get it. Each
behaviour is asserted in both directions: what the telling changes, and what it leaves exactly as it was. The
bytes of a journal without a telling are pinned whole in ``tests/test_memory_view_day0.py``.
"""
from __future__ import annotations

from ouroboros import memory_view as mv, memory_view_telling as tellings
from ouroboros.chronicle_store import ChronicleStore
from tests import _memory_inventory_shared as shared
from tests.test_chronicle_telling import ctx_for, mind_page, read_rows, say, tell
from tests.test_memory_view_room import MAIN_TASK, _addr, _install, _view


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
    ctx = ctx_for(tmp_path, "close001")
    read_rows(ctx, 1, rows[4], rows[5])
    words = "The matter as it stands.\n\nIts second paragraph, kept whole: nothing of it is a lead or an address."
    told = tell(ctx, text=words, over=[span(rows[4], rows[5])])["node_id"]
    snapshot, text, _room = story_of(tmp_path)
    entry = entry_of(snapshot, told)
    assert (entry["kind"], entry["scope"], entry["text"]) == ("telling", "conversation", words)
    assert entry["holds"] == {"rows": 2, "notes": 0, "rooms": 1, "records": 0} and snapshot.legacy_blocks["tellings"] == 1
    drawn = block(text, told)
    assert drawn.split("\n")[1] == f"### {entry['label']} · {entry['period']} · telling {told}"
    assert mv._indented(words) in drawn and mv._minute(rows[4]["ts"]) in entry["period"] and mv._minute(rows[5]["ts"]) in entry["period"]
    assert (f"- stands in place of 2 rows of 1 room; each with its reader, one read below: memory_read(node_id='{told}')"
            in drawn.split("\n"))
    # The story's opening lines are the same bytes, and one line about tellings follows them from the first one on.
    assert text.split("\n")[:4] == ["## My story", "", mv._STORY_INTRO, tellings.ORDER_LINE]
    # Nothing else moved: without the telling's block and that line the story is the one from before, byte for byte.
    assert without(text, told).replace("\n" + tellings.ORDER_LINE, "") == before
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
    told = tell(ctx, text="Main and alpha, told once.", over=[page, span(main[1], main[2]), span(a[0], a[1], alpha)])
    assert told["ok"] and told["left"]["unread"] == [{"id": page, "kind": "page", "reader": f"memory_read(node_id='{page}')"}]
    snapshot, text, _room = story_of(tmp_path)
    entry = entry_of(snapshot, told["node_id"])
    assert entry["scope"] == "across" and entry["holds"] == {"rows": 4, "notes": 0, "rooms": 2, "records": 0}
    assert "- stands in place of 4 rows of 2 rooms; each with its reader" in block(text, told["node_id"])
    # Its period is the union of what it stands over: from Main's first taken row to alpha's last.
    assert mv._minute(main[1]["ts"]) in entry["period"] and mv._minute(a[1]["ts"]) in entry["period"]
    assert block(text, page)  # the page it did not read was left: it still stands at the top
