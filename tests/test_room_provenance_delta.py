"""Owner-approved room provenance; all history and registry data are synthetic."""
from __future__ import annotations

from tests import _dialogue as dialogue_test

import json
from pathlib import Path

import pytest

from ouroboros import projects_registry
from ouroboros.dialogue_provenance import RoomLabelResolver, render_row_text, row_author
from ouroboros.memory import Memory
from tests._memory_view_context import blocks, section


def _write_chat(root, rows):
    path = root / "logs" / "chat.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def _registry(root, projects):
    path = root / "state" / "projects.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"projects": projects}), encoding="utf-8")
    return path


def _view(tmp_path, chat_id):
    """The changing block of a task in ``chat_id``'s room over the drive of ``_drive``."""
    from tests.test_cache_optimization import _make_env_and_memory

    env, memory = _make_env_and_memory(tmp_path)
    return blocks(env, memory, {"id": f"task-{chat_id}", "chat_id": chat_id})[2]


def _drive(tmp_path):
    return tmp_path / "drive"


def test_room_resolution_is_current_read_only_and_not_lineage(tmp_path, monkeypatch):
    project = projects_registry.create_project(tmp_path, "alpha", name="Original")
    projects_registry.update_project(tmp_path, "alpha", name="Renamed")
    path = tmp_path / "state" / "projects.json"
    before = path.read_bytes()
    read = Path.open
    calls = []

    def counted(file, *args, **kwargs):
        if file == path:
            calls.append(file)
        return read(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    resolver = RoomLabelResolver(tmp_path)
    for _ in range(10):
        assert resolver.label({"chat_id": 1, "project_id": "alpha"}) == "Main"
        assert resolver.label({"chat_id": project["chat_id"], "project_id": "wrong-lineage"}) == (
            f"Project Renamed [chat_id={project['chat_id']}]"
        )
        assert resolver.label({"project_id": "alpha"}) == "Unresolved room [chat_id=missing]"
    assert calls == [path]
    assert path.read_bytes() == before


@pytest.mark.parametrize("lifecycle", ["active", "deleting", "tombstoned"])
def test_reserved_names_and_removed_or_ambiguous_rooms(tmp_path, lifecycle):
    row = {"id": "alpha", "chat_id": 1500, "name": "Alpha ] team", "lifecycle": lifecycle}
    path = _registry(tmp_path, [row])
    assert RoomLabelResolver(tmp_path).label({"chat_id": 1500}) == "Project Alpha ] team [chat_id=1500]"
    _registry(tmp_path, [{**row, "name": ""}])
    assert RoomLabelResolver(tmp_path).label({"chat_id": 1500}) == "Project name unavailable [chat_id=1500]"
    _registry(tmp_path, [row, {**row, "id": "other", "name": "Other"}])
    resolver = RoomLabelResolver(tmp_path)
    assert resolver.label({"chat_id": 1500}) == "Ambiguous room [chat_id=1500]"
    assert 1500 in resolver.project_chat_ids  # Label uncertainty must not widen focused visibility.
    _registry(tmp_path, [])
    assert RoomLabelResolver(tmp_path).label({"chat_id": 1500}) == "Unknown room [chat_id=1500]"
    path.unlink()
    assert RoomLabelResolver(tmp_path).label({"chat_id": 1500}) == "Unknown room [chat_id=1500]"
    assert not path.exists()


def test_a_repeated_project_id_leaves_both_numbers_reserved_and_ambiguous(tmp_path, monkeypatch):
    _registry(tmp_path, [{"id": "desk", "chat_id": 777, "name": "Desk"},
                         {"id": "desk", "chat_id": 2, "name": "Duplicate"},
                         {"id": "other", "chat_id": 3, "name": "Other"}])
    monkeypatch.setattr("ouroboros.dialogue_store.latest_inbound_transport", lambda *_: pytest.fail("place lookup"))
    labels = RoomLabelResolver(tmp_path)
    assert labels.project_chat_ids == {777, 2, 3}
    labels.warm([777, 2, 3])
    for chat in (777, 2):
        assert labels.label({"chat_id": chat}) == f"Ambiguous room [chat_id={chat}]"
    assert labels.label({"chat_id": 3}) == "Project Other [chat_id=3]"

    monkeypatch.setattr("ouroboros.project_admission._registry_snapshot", lambda *a, **kw: pytest.fail("second snapshot"))
    narrow = RoomLabelResolver(tmp_path, projects=[{"chat_id": 3}, {"chat_id": 4, "name": "Fourth"}], ambiguous={777})
    assert narrow.project_chat_ids == {3, 4, 777}
    assert narrow.label({"chat_id": 777}) == "Ambiguous room [chat_id=777]"
    assert narrow.label({"chat_id": 3}) == "Project name unavailable [chat_id=3]"
    assert narrow.label({"chat_id": 4}) == "Project Fourth [chat_id=4]"


@pytest.mark.parametrize("damage", [
    {"id": "desk", "chat_id": False}, {"id": "desk", "chat_id": None}, {"id": "Bad id", "chat_id": 777},
])
def test_a_damaged_claim_keeps_the_surviving_key_for_room_labels(tmp_path, monkeypatch, damage):
    _registry(tmp_path, [{"id": "desk", "chat_id": 777, "name": "Desk"}, damage,
                         {"id": "other", "chat_id": 3, "name": "Other"}])
    assert [(p["id"], p["chat_id"]) for p in projects_registry.list_reserved_projects(tmp_path)] == [
        ("desk", 777), ("other", 3)]
    monkeypatch.setattr("ouroboros.dialogue_store.latest_inbound_transport", lambda *_: pytest.fail("place lookup"))
    labels = RoomLabelResolver(tmp_path)
    assert labels.project_chat_ids == {777, 3}
    assert labels.label({"chat_id": 777}) == "Ambiguous room [chat_id=777]"
    assert labels.label({"chat_id": 3}) == "Project Other [chat_id=3]"


@pytest.mark.parametrize("chats", [(1, 777), (777, 1)])
def test_a_legacy_claim_on_main_makes_its_duplicate_ambiguous(tmp_path, chats):
    _registry(tmp_path, [{"id": "desk", "chat_id": chat, "name": "Desk"} for chat in chats])
    labels = RoomLabelResolver(tmp_path)
    assert labels.project_chat_ids == {777}
    assert labels.label({"chat_id": 1}) == "Main"
    assert labels.label({"chat_id": 777}) == "Ambiguous room [chat_id=777]"


@pytest.mark.parametrize("entry,label", [
    ({}, "Unresolved room [chat_id=missing]"),
    ({"chat_id": "oops"}, "Unresolved room [chat_id=oops]"),
    ({"chat_id": True}, "Unresolved room [chat_id=True]"),
])
def test_unknown_address_never_defaults_to_main(entry, label):
    assert RoomLabelResolver(projects=[]).label(entry) == label


@pytest.mark.parametrize("chat, target, shown", [
    (1500, 1500, "Main, Project Desk [chat_id=1500]"),
    (1500, 0, "Main (written in chat 1500)"),
    (1501, 0, "Main, Telegram [chat_id=1501]"),
])
def test_history_names_the_room_showing_a_telegram_reply(tmp_path, chat, target, shown):
    from ouroboros import dialogue_store

    _registry(tmp_path, [{"id": "desk", "chat_id": 1500, "name": "Desk"}])
    row = dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "source": "skill:telegram", "chat_id": chat, "client_message_id": f"tg:42:{chat}:9",
        "ts": "2030-03-17T17:45:00Z", "text": "From my phone.", "ingress_accepted": True,
        "reply_to": {"address": "task:earlier", "telegram_room_chat_id": target}}).row
    assert RoomLabelResolver(tmp_path).label(row) == f"Telegram [chat_id={chat}]"
    assert f" · {shown} · " in Memory(tmp_path).chat_history()


@pytest.mark.parametrize("client", ["tg:1500:9", "tg:42:1500:9"])
def test_the_telegram_bridge_names_its_physical_chat_in_return_facts(tmp_path, client):
    from ouroboros import dialogue_store, return_facts

    _registry(tmp_path, [{"id": "desk", "chat_id": 1500, "name": "Desk"}])
    bridge = {"direction": "in", "source": "skill:telegram", "chat_id": 1500, "client_message_id": client,
              "user_id": 1, "ingress_accepted": True, "ts": "2030-03-17T17:45:00Z", "text": "From my phone."}
    labels = RoomLabelResolver(tmp_path)
    assert labels.label(bridge) == "Telegram [chat_id=1500]"
    for other in ({"source": "web"}, {"client_message_id": "tg:42:1501:9"},
                  {"client_message_id": "card_input:asker:card"}):
        assert labels.label({**bridge, **other}) == "Project Desk [chat_id=1500]"
    dialogue_store.append(tmp_path, "chat", bridge)
    dialogue_store.append(tmp_path, "chat", {**bridge, "source": "web", "chat_id": 1, "client_message_id": "back",
                                              "ts": "2030-03-17T17:46:00Z", "text": "Back."})
    word = dialogue_store.accepted_row(tmp_path, 1, "back")
    facts = return_facts.facts(tmp_path, word, return_facts.Own(room=1), since={"seq": 0, "ts": bridge["ts"]})
    full = return_facts.render(facts)[0]
    assert "previous word: Telegram [chat_id=1500] via skill:telegram" in full
    assert "- Telegram [chat_id=1500]," in full and "From my phone." in full and "Desk" not in full
    from types import SimpleNamespace
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.tools.chronicle import _memory_read

    # The address names the physical chat. Read it from a room that actually shows the row.
    addr = format_address(row_address(dialogue_store.accepted_row(tmp_path, 1500, client).row))
    room = full.split("; memory_read(room_id='", 1)[1].split("'", 1)[0]
    assert f"memory_read(room_id='{room}', rows=true, from='{addr}', to='{addr}')" in full
    read = _memory_read(SimpleNamespace(drive_root=tmp_path), room_id=room, rows=True, **{"from": addr, "to": addr})
    assert "From my phone." in read and "Back." not in read, read
    assert room == "1" and addr.startswith("row:1500@")


def test_actual_main_context_names_every_room_by_its_registry_label(tmp_path):
    """Main keeps its own rows; every other room is in my other conversations by its label, with the same
    labelled directory; the registry is only read, A2A never enters and the hidden partition is not Main's."""
    from types import SimpleNamespace

    from ouroboros.tools.chronicle import _memory_read

    root = _drive(tmp_path)
    path = _registry(root, [{"id": "alpha", "chat_id": 1500, "name": "Alpha"}])
    ts = "2026-01-01T00:0{}:00+00:00"
    rows = [
        {"chat_id": 1, "direction": "in", "text": "MAIN", "project_id": "alpha", "ts": ts.format(1)},
        {"chat_id": 1500, "direction": "out", "text": "PROJECT", "ts": ts.format(2)},
        {"chat_id": 987654, "direction": "system", "text": "UNKNOWN", "ts": ts.format(3)},
        {"direction": "in", "text": "MISSING", "ts": ts.format(4)},
        {"chat_id": 0, "direction": "system", "text": "HIDDEN", "ts": ts.format(5)},
        {"chat_id": -10, "direction": "in", "text": "A2A EXCLUDED", "ts": ts.format(6)},
    ]
    _write_chat(root, rows)
    before = path.read_bytes()
    changing = _view(tmp_path, 1)
    room, block = section(changing, "## This room (Main [chat_id=1])"), section(changing, "## Other conversations")
    assert path.read_bytes() == before
    assert "] MAIN" in room and "] MISSING" in room and room.index("] MAIN") < room.index("] MISSING")
    assert "] UNKNOWN" in room  # a non-Project chat's unbound row is Main's too
    assert "] UNKNOWN" not in block, block  # a row this room holds is not repeated among the others
    assert "PROJECT" not in changing  # an unsigned outgoing row is a task fact there: counted, with its reader
    assert "task facts 1, ~7 chars; no page of that room yet; memory_read(room_id='1500', rows=true)" in block
    # The hidden partition is not Main's: its row never enters this room. A standalone host System row stays visible to
    # every integrating focus in its own room among the other conversations (DESIGN.md, ``host_notice``), once.
    assert "HIDDEN" not in room and "A2A EXCLUDED" not in changing
    hidden = block.split("### Hidden [chat_id=0]\n", 1)[1].split("\n\n", 1)[0]
    assert "host notices 1, task facts 0" in hidden and changing.count("[host; row:0@") == 1
    assert hidden.splitlines()[-1].endswith("] HIDDEN") and changing.count("HIDDEN") == 1
    reader = SimpleNamespace(drive_root=root)
    directory = _memory_read(reader, room_id="*", start=0)
    assert directory.startswith("Open rooms: 4 in 4 conversations")  # the directory has no focus: Main too
    for label, chat_id in (("Project Alpha [chat_id=1500]", "1500"),
                          ("Unknown room [chat_id=987654]", "987654"), ("Hidden [chat_id=0]", "0")):
        assert f"### {label}" in block, block
        assert f"- {label};" in directory
        assert f"memory_read(room_id='{chat_id}', rows=true)" in directory
    assert "Main" not in block.replace("## Other conversations", "")  # the current room is not one of the others
    project_rows = _memory_read(reader, room_id="1500", rows=True)
    assert "] PROJECT" in project_rows and "] MAIN" not in project_rows
    assert "] UNKNOWN" in _memory_read(reader, room_id="987654", rows=True)
    assert path.read_bytes() == before


@pytest.mark.parametrize("ambiguous", [False, True])
def test_project_room_and_explicit_history_keep_the_row_author_and_its_body(tmp_path, monkeypatch, ambiguous):
    monkeypatch.setattr("ouroboros.memory._chat_history_snapshot_id", lambda *_, **__: "fixture")
    root = _drive(tmp_path)
    projects = [{"id": "alpha", "chat_id": 1500, "name": "Alpha"}]
    if ambiguous:
        projects.append({"id": "beta", "chat_id": 1500, "name": "Beta"})
    _registry(root, projects)
    base = {"ts": "2026-01-01T00:01:00Z", "direction": "in", "sender_label": "Alex"}
    _write_chat(root, [
        {**base, "chat_id": 1, "text": "main"},
        {**base, "chat_id": 1500, "text": "project\nsecond line", "transport": {"provider": "mail"}},
        {**base, "chat_id": 1501, "text": "sibling"},
        {**base, "chat_id": -10, "text": "a2a"},
    ])
    label = "Ambiguous room [chat_id=1500]" if ambiguous else "Project Alpha [chat_id=1500]"
    room = section(_view(tmp_path, 1500), f"## This room ({label})")
    # Label uncertainty never widens the room: only its own row, its author with the transport fact.
    assert "[Alex [provider=mail]; row:1500@2026-01-01T00:01:00Z#" in room
    assert "] project\n  second line" in room
    assert "] main" not in room and "sibling" not in room and "a2a" not in room
    memory = Memory(root)
    from ouroboros.chat_chain import format_address, row_address
    main, project, sibling = (format_address(row_address(row)) for row in dialogue_test.chat_rows(root)[:3])
    # Main shows a chat no Project owns; with two claims on one room the reservations are unread, and the page says so.
    unread = (" Note: rooms_unreadable (InvalidProjectRegistry): project reservations could not be read; only confirmed"
              " memberships are shown.") if ambiguous else ""
    expected_history = (
        "Showing 3 of 3 messages; 0 older remain. Continue with offset=3, snapshot=fixture."
        " Pagination used a live offset; repeating an offset without the returned snapshot"
        f" is shiftable if history changes.{unread}\n\n"
        f"{main} · Main · Alex\n  main\n"
        f"{project} · {label} · Alex [provider=mail]\n  project\n  second line\n"
        f"{sibling} · {'' if ambiguous else 'Main, '}Unknown room [chat_id=1501] · Alex\n  sibling"
    ).encode()
    for chat_id in (1, 1500):
        assert memory.chat_history(chat_id=chat_id).encode() == expected_history


@pytest.mark.parametrize("direction", ["in", "out", "system"])
def test_row_author_and_text_retain_author_direction_transport_and_body(direction):
    """The retired block formatter's provenance moved to ``row_author``/``render_row_text``:
    the author by source fields (a system row is the host's, never "Ouroboros"), the
    transport facts beside it, and the body byte-exact."""
    row = {"ts": "2026-01-01T00:00:00Z", "chat_id": 1500, "direction": direction,
           "sender_label": "Alex", "text": "line one\r\n\r\nЖ🙂 line two\n",
           "transport": {"provider": "mail", "account_id": "acct", "conversation_id": "conv",
                         "thread_id": "thread", "delivery": {"state": "accepted"}}}
    author = row_author(row)
    assert render_row_text(row) == row["text"]
    kind = {"in": "human", "out": "ouroboros", "outgoing": "ouroboros"}.get(direction, "host")
    assert author["kind"] == kind
    assert author["label"].startswith({"human": "Alex", "ouroboros": "Ouroboros", "host": "host"}[kind])
    assert "provider=mail; account=acct; conversation=conv; thread=thread; delivery=accepted" in author["label"]
    assert RoomLabelResolver(projects=[{"id": "alpha", "chat_id": 1500, "name": "Alpha"}]).label(row) == (
        "Project Alpha [chat_id=1500]")


def test_presence_rows_of_one_room_share_one_label_from_transport_facts():
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import _stable_numeric_id

    base = {"provider": "telegram", "account_id": "900", "conversation_id": "-100", "thread_id": ""}
    chat_id = _stable_numeric_id("presence-conversation", conversation_key("telegram", "900", "-100", ""))
    resolver = RoomLabelResolver(projects=[])
    inbound = {"chat_id": chat_id, "direction": "in", "transport": {**base, "conversation": {"title": "Aika ] admin"}}}
    receipt = {"chat_id": chat_id, "direction": "out", "type": "presence_delivery", "transport": {**base, "thread_id": "0"}}
    initiated = {"chat_id": chat_id, "direction": "in", "transport": dict(base)}
    summary = {"chat_id": chat_id, "direction": "system", "type": "task_summary",
               "presence_provenance": {**base, "binding_id": "1" * 32}}  # the turn's summary row carries no transport
    expected = f"Place telegram Aika admin [chat_id={chat_id}]"
    # One room, four row types, one label: the room's own name (its brackets cleaned) whichever row asks first.
    assert {resolver.label(inbound), resolver.label(receipt), resolver.label(initiated), resolver.label(summary)} == {expected}
    later = RoomLabelResolver(projects=[])
    assert [later.label(summary), later.label(inbound)] == [f"Place telegram -100 [chat_id={chat_id}]"] * 2
    assert resolver.label({**summary, "presence_provenance": {**base, "conversation_id": "-101"}}) == f"Unknown room [chat_id={chat_id}]"
    topic_chat = _stable_numeric_id("presence-conversation", conversation_key("telegram", "900", "-100", "42"))
    assert resolver.label({"chat_id": topic_chat, "transport": {**base, "thread_id": "42"}}) == (
        f"Place telegram -100 · thread 42 [chat_id={topic_chat}]"
    )
    # Transport facts that do not re-derive this exact chat id never name the room.
    assert resolver.label({"chat_id": chat_id + 1, "transport": dict(base)}) == f"Unknown room [chat_id={chat_id + 1}]"
    assert resolver.label({"chat_id": chat_id, "transport": {**base, "provider": ""}}) == f"Unknown room [chat_id={chat_id}]"
    # Brackets in a provider fact can never break the [room=...] marker.
    weird_chat = _stable_numeric_id("presence-conversation", conversation_key("telegram", "900", "x]y[z", ""))
    assert resolver.label({"chat_id": weird_chat, "transport": {**base, "conversation_id": "x]y[z"}}) == (
        f"Place telegram x y z [chat_id={weird_chat}]"
    )


def test_a_place_room_reads_by_my_label_of_its_place_its_own_name_and_audience(tmp_path, monkeypatch):
    """The registry names a place; an account-wide place's room names itself from its conversation scalars, with who
    reads it; a room with no row in hand is named from its latest inbound row's transport, read once for every room
    asked together and never by decoding the row; a room no row and no record names stays unknown, never guessed."""
    from ouroboros import dialogue_store as ds, places
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    exact = places.connect_place(tmp_path, connector="telegram-bot", provider="telegram", account_id="900",
                                 conversation_id="-100", label="Telegram · Team leads · AIRI")
    places.connect_place(tmp_path, connector="slack-bridge", provider="slack", account_id="T1", label="Slack")
    group = presence_chat_id(conversation_key("telegram", "900", "-100", ""))
    channel = presence_chat_id(conversation_key("slack", "T1", "C7", "1.5"))
    tg = {"provider": "telegram", "account_id": "900", "conversation_id": "-100", "thread_id": "",
          "conversation": {"title": "Renamed by a member", "chat_type": "supergroup"}}
    sl = {"provider": "slack", "account_id": "T1", "conversation_id": "C7", "thread_id": "1.5",
          "conversation": {"name": "ml-public", "channel_type": "channel", "is_private": False}}
    resolver = RoomLabelResolver(tmp_path)
    assert resolver.label({"chat_id": group, "transport": tg, "presence_provenance": {"place_id": exact.place_id}}) == (
        f"Telegram · Team leads · AIRI · group [chat_id={group}]")  # my label of the place, not a member's title
    assert resolver.label({"chat_id": channel, "transport": sl}) == (
        f"Slack · ml-public · channel · thread 1.5 [chat_id={channel}]")
    ds.append(tmp_path, "chat", {"ts": "2026-11-06T00:00:00+00:00", "chat_id": channel, "direction": "in", "text": "hi",
                                 "source": "presence:slack",
                                 "transport": {**sl, "conversation": {**sl["conversation"], "is_im": True}}})
    fresh, decoded = RoomLabelResolver(tmp_path), []
    monkeypatch.setattr(ds, "decode", lambda body, _decode=ds.decode: decoded.append(body) or _decode(body))
    fresh.warm([channel, group])
    assert decoded == []  # the room's transport alone leaves the store: no row is decoded per room
    assert fresh.label({"chat_id": channel}) == f"Slack · ml-public · DM · thread 1.5 [chat_id={channel}]"
    assert fresh.label({"chat_id": group}) == f"Unknown room [chat_id={group}]"


def test_terminal_projection_row_of_a_presence_turn_carries_the_room_facts(tmp_path):
    """The canonical terminal summary of a presence turn labels its room like every other row of it."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import _stable_numeric_id
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.task_results import write_task_result

    chat_id = _stable_numeric_id("presence-conversation", conversation_key("telegram", "900", "-100", ""))
    event = {"provider": "telegram", "account_id": "900", "conversation_id": "-100", "thread_id": "",
             "source_event_id": "telegram:900:1", "conversation_key": "telegram:900:-100:0", "actor": {"id": "u1"}}
    write_task_result(tmp_path, "presence-turn-1", "completed", result="Done", terminal_origin="model_final",
                      metadata={"source": "presence", "presence": {"binding_id": "1" * 32, "event": event}})
    stored = __import__("ouroboros.task_results", fromlist=["load_task_result"]).load_task_result(tmp_path, "presence-turn-1")
    assert append_terminal_task_projection(tmp_path, "presence-turn-1", {"id": "presence-turn-1", "chat_id": chat_id},
                                           stored, {"status": "completed", "chat_id": chat_id})
    row = next(json.loads(line) for line in dialogue_test.log_text(tmp_path / "logs" / "chat.jsonl").splitlines()
               if json.loads(line).get("type") == "task_summary")
    assert row["presence_provenance"]["conversation_id"] == "-100"
    assert RoomLabelResolver(projects=[]).label(row) == f"Place telegram -100 [chat_id={chat_id}]"
    from ouroboros.room_membership import row_rooms
    assert row_rooms(chat_id, row, set(), lambda *_: 0) == frozenset({chat_id})
    # A non-presence terminal row carries no presence facts at all.
    write_task_result(tmp_path, "plain-task", "completed", result="Done")
    plain = __import__("ouroboros.task_results", fromlist=["load_task_result"]).load_task_result(tmp_path, "plain-task")
    assert append_terminal_task_projection(tmp_path, "plain-task", {"id": "plain-task", "chat_id": 5}, plain,
                                           {"status": "completed", "chat_id": 5})
    rows = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    assert "presence_provenance" not in next(r for r in rows if r.get("task_id") == "plain-task")


def test_a_main_schedules_saved_report_card_is_not_a_place_reply(tmp_path):
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.room_membership import row_rooms
    from ouroboros.task_results import load_task_result, write_task_result
    from tests.test_schedule_report_door import ceiling, run_metadata

    tid = "main-schedule"
    text = "The reference report retained for this run."
    write_task_result(tmp_path, tid, "completed", result=text, wake_summary=text, metadata=run_metadata(tid),
                      task_contract={"capability_ceiling": ceiling()})
    stored = load_task_result(tmp_path, tid)
    assert append_terminal_task_projection(tmp_path, tid, {"id": tid, "chat_id": 1}, stored,
                                           {"status": "completed", "chat_id": 1})
    row = next(r for r in dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl") if r.get("type") == "task_summary")
    assert row_provenance(row) == "place", "the frozen speaker is still preserved as provenance"
    assert row["schedule_report_only"] is True and row["quiet_effective"] is True
    assert text not in json.dumps(row) and row["result_ref"]["task_id"] == tid
    assert row_rooms(1, row, set(), lambda *_: 0) == frozenset({1})
