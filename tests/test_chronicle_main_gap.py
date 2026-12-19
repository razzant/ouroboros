"""Chronicle readers must not bridge an unindexed Main appearance."""
from __future__ import annotations

import re

from ouroboros import chat_chain, dialogue_store as ds, room_appearances
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.projects_registry import create_project
from ouroboros.tools.chronicle import _memory_read, page_covers
from ouroboros.tools.registry import ToolContext
from tests._memory_inventory_shared import MIND, msg


def test_main_page_readers_do_not_bridge_a_pending_telegram_appearance(tmp_path):
    room = create_project(tmp_path, "alpha")["chat_id"]
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="t1", current_chat_id=1)
    a = msg("2026-11-01T10:00:00Z", "Main question")
    b = msg("2026-11-01T10:01:00Z", "Unsealed bridge answer", chat_id=room, direction="out",
            logical_room_chat_id=1, source="skill:telegram",
            transport={"kind": "telegram", "conversation_id": str(room), "bot_id": "123"})
    c = msg("2026-11-01T10:02:00Z", "Main follow-up")
    gap = room_appearances.GAP_DETAILS[room_appearances.APPEARANCES_DERIVING]

    def read_rows(first, last):
        return _memory_read(ctx, room_id="1", rows=True, **{"from": first, "to": last})

    def addresses(text):
        return re.findall(r"; (row:\S+#[0-9a-f]{12})\]", text)

    ds.append(tmp_path, "chat", a, appearances=None)
    first, bridge, last = (chat_chain.format_address(chat_chain.row_address(row)) for row in (a, b, c))
    ordinary = read_rows(first, first)
    assert addresses(ordinary) == [first] and gap not in ordinary
    # An older body writes the bridge under the Project's physical chat number without the Main key.
    ds.append(tmp_path, "chat", b, appearances=None)
    ds.append(tmp_path, "chat", c, appearances=None)
    covers = page_covers(tmp_path, "1", from_addr=first, to_addr=last)["covers"]
    assert covers["rows"] == [chat_chain.source_row_id(a), chat_chain.source_row_id(c)]
    covers.update(mode="conversation", rooms={"1": covers["rows"]}, request={"to": last, "conversation": True})
    page = ChronicleStore(tmp_path).publish_page(room_id="1", text="Both Main remarks.", covers=covers, author=MIND)
    assert page.ok
    node = page.record["id"]

    def readers():
        listing = _memory_read(ctx, node_id=node, members=True)
        document = _memory_read(ctx, node_id=node)
        return ["\n".join(line for line in listing.splitlines() if line.startswith("- sealed rows of room:1:")),
                document.split("\nRooms this page covers:\n", 1)[1].splitlines()[0]]

    before = readers()
    partial = read_rows(first, last)
    assert addresses(partial) == [first, last]
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    full = read_rows(first, last)
    assert addresses(full) == [first, bridge, last] and gap not in full

    for line in [*before, *readers()]:
        followed = [addr for start, end in re.findall(r"rows=true, from='([^']+)', to='([^']+)'", line)
                    for addr in addresses(read_rows(start, end))]
        assert followed == [first, last], line
    assert gap in partial
