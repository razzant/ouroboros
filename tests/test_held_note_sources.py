"""Which linked rows a work gets: who hears a source, which rows are its words, the end they are read below, their
price, and the position a link is recorded at (``held_note_sources``, ``knowledge_versions``).

Every fixture is synthetic: a made-up chat connector, account and conversations, invented words. Places are written by
``places.connect_place`` and ``edit_place``, rows by ``dialogue_store.append``, notes through the ordinary
``knowledge_write`` tool; nothing stubs a refusal.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ouroboros import chat_chain, dialogue_store, knowledge, knowledge_versions
from ouroboros import held_note_sources as sources
from ouroboros.dialogue_provenance import recorded_author
from ouroboros.held_note_sources import Row
from ouroboros.held_notes import LATE_LETTER_LOCAL, tool_restriction
from ouroboros.memory_view import json_chars
from ouroboros.memory_view_events import admitted_place_revision
from ouroboros.memory_view_legacy import INDENT
from ouroboros.places import connect_place, conversation_chat_id, edit_place
from ouroboros.presence_bindings import conversation_key
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.tool_context import ToolContext

ROUTE = {"provider": "chat", "account_id": "T", "conversation_id": "D", "thread_id": ""}
SOURCE = "conversation:chat/T/D"


def _room(route=ROUTE) -> int:
    return conversation_chat_id(conversation_key(**{**route, "thread_id": route["thread_id"] or ""}))


@pytest.fixture
def root(tmp_path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    dialogue_store.ensure(data)
    return data


def _ctx(root: Path) -> ToolContext:
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="linked-rows", current_chat_id=1)
    ctx.task_metadata = {}
    return ctx


_TICK = iter(range(10, 100_000))


def _row(root: Path, text: str, *, route=ROUTE, direction="in", delivery="", reaction=False, **extra) -> int:
    """One row of the conversation as its door or a receipt logs it; its stream position."""
    tick = next(_TICK)
    message = {"event_kind": "reaction" if reaction else "message", "message_id": tick}
    if reaction:
        message["reaction"] = {"schema_version": 1, "added": [{"type": "emoji", "value": "+"}],
                               "target": {"message_id": 1}}
    transport = {**route, "message": message, **({"delivery": {"state": delivery}} if delivery else {})}
    if direction == "in":
        transport["actor"] = {"platform": route["provider"], "platform_actor_id": "52", "username": "",
                              "first_name": "Person", "last_name": "", "is_bot": False}
    position = dialogue_store.stream_end(root, "chat")
    dialogue_store.append(root, "chat", {"ts": f"2026-12-05T08:{tick // 60 % 60:02d}:{tick % 60:02d}Z",
                                         "direction": direction, "source": f"presence:{route['provider']}",
                                         "chat_id": _room(route), "text": text, "transport": transport, **extra})
    return position


def _addresses(root: Path, lower: int, upper: int, route=ROUTE) -> list[str]:
    return [chat_chain.format_address(address)
            for address, _row, _pos in chat_chain.iter_room_rows(root, _room(route), lower=lower, upper=upper)]


def _heard(position) -> dict:
    return {SOURCE: {"name": SOURCE, "route": ROUTE, "room": _room(),
                     "links": [("team-page", "room:1", position)]}}


def test_only_literal_words_said_in_the_source_print_under_their_header_and_every_other_row_is_counted(root):
    """An arrival's words and my words a receipt confirms print, each its words alone under its attributable header;
    a reply only released, a reaction alone, a row without words (empty, blank, a file's placeholder, a receipt with
    none), a program's note or late letter and a host notice spelling the same conversation are counted, never shown.
    Nothing set beside the words prints: no context reader, no quote of the late letter a row replies to, no reaction
    fact beside words."""
    _row(root, "ARRIVAL_WORDS: the person asks.")
    _row(root, "DRAFT_WORDS: released, no receipt.", direction="out", delivery="authored")
    _row(root, "SENT_WORDS: the provider took them.", direction="out", delivery="delivered", type="presence_delivery")
    _row(root, "QUEUED_WORDS: accepted by the provider.", direction="out", delivery="accepted",
         type="presence_delivery")
    _row(root, "", reaction=True)
    _row(root, "BESIDE_REACTION: words with a gesture.", reaction=True)
    _row(root, "LATE_WORDS: a letter.", declared_author=recorded_author("Helper"), late_report_sha256="ab" * 32)
    _row(root, "RECEIPT_FACT: a note arrived.", declared_author=recorded_author("Peer"),
         system_type="agent_note_received", agent_note_text="NOTE_BODY: a program's data.")
    _row(root, "NOTICE_WORDS: the host's.", role="system")
    for blank in ("", "  \n "):
        _row(root, blank)
    _row(root, "PLACEHOLDER_WORDS: [a photo]", text_placeholder=True)
    _row(root, "", direction="out", delivery="delivered", type="presence_delivery")
    _row(root, "CONTEXT_WORDS: words with recorded context.", context_source_ref={"kind": "chat_row"},
         reply_to={"address": "row:1@2026-12-05T08:00:00Z#000000000000", "program_source": "late_result",
                   "author_label": "Helper", "kind": "message", "snippet": "LATE_SNIPPET: the letter's words."})
    rows, unproven = sources.render(root, _room(), {"name": SOURCE}, 0, dialogue_store.stream_end(root, "chat"),
                                    lambda _address: False, where="above", reader=sources.memory_read)
    printed = "\n".join(row.text for row in rows)
    shown = ("ARRIVAL_WORDS", "SENT_WORDS", "QUEUED_WORDS", "BESIDE_REACTION", "CONTEXT_WORDS")
    assert [word for word in shown if word in printed] == list(shown) and len(rows) == len(shown)
    assert not any(word in printed for word in ("DRAFT_WORDS", "LATE_WORDS", "RECEIPT_FACT", "NOTE_BODY", "NOTICE_WORDS",
                                                "PLACEHOLDER_WORDS", "LATE_SNIPPET", "memory_read(", "Reply to"))
    assert unproven == 9  # every other row of the fourteen
    addresses = _addresses(root, 0, dialogue_store.stream_end(root, "chat"))
    assert [row.address for row in rows] == [addresses[i] for i in (0, 2, 3, 5, 13)]
    for row, author, word in zip(rows, ("52", "Ouroboros", "Ouroboros", "52", "52"), shown):
        header, body = row.text.split("] ", 1)
        assert header.startswith(f"{INDENT}[{author}") and header.endswith(f"; {row.address}")
        assert "@2026-12-05T08:" in row.address and header.count("2026-12-05T08:") == 1
        assert body.startswith(word + ":") and "\n" not in body
    assert rows[3].text.endswith("] BESIDE_REACTION: words with a gesture.")


def test_a_work_hears_only_under_the_connection_it_was_admitted_by(root):
    """An edit of the same connection keeps what a work admitted before it hears; connecting the place again, or no
    recorded admission, ends it. A helper carries its parent's admission beside its names."""
    room = _room()
    place = connect_place(root, connector="fixture", provider="chat", account_id="T", conversation_id="D",
                          scope="conversation", place_id="team-room")
    names = (f"room:{room}", SOURCE, "place:team-room")
    both = (frozenset({f"room:{room}", SOURCE}), room, "")
    assert sources.receivers(root, names, {}, None) == (
        frozenset(), room, "this work records no admission to its place's connection")
    assert sources.receivers(root, names, {}, place.revision) == both
    edited = edit_place(root, "team-room", "add_note", author="owner", text="An ordinary edit.")
    assert edited.revision > place.revision and edited.connected_revision == place.connected_revision
    assert sources.receivers(root, names, {}, place.revision) == both
    edit_place(root, "team-room", "disconnect", author="owner")
    again = connect_place(root, connector="fixture", provider="chat", account_id="T", conversation_id="D",
                          scope="conversation", place_id="team-room")
    assert sources.receivers(root, names, {}, place.revision) == (
        frozenset(), room, "this work's place was connected again after this work was admitted")
    assert sources.receivers(root, names, {}, again.revision) == both
    assert admitted_place_revision({"metadata": {"presence": {"place": {"revision": 7}}}}) == 7
    carried = {"situation_names": list(names), "situation_place_revision": 7, "presence": {"place": {"revision": 9}}}
    assert admitted_place_revision({"metadata": carried}) == 7  # a helper's own carried admission, not a copied one
    assert [admitted_place_revision({"metadata": {"presence": {"place": {"revision": value}}}})
            for value in (True, -1, "7", None)] == [None] * 4


def test_a_source_no_arrival_can_have_is_not_heard_and_the_others_go_on(root):
    """An empty account and an account-wide ``*`` are no conversation: such a source is not heard, whatever place
    would admit the account, and the valid source beside it still is."""
    connect_place(root, connector="fixture", provider="chat", account_id="", scope="account", place_id="any-account")
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    invalid = ("conversation:chat//D", "conversation:chat/T/*")
    recorded = [("team-page", [{"source": name, "to": "room:1", "from_seq": 0} for name in (*invalid, SOURCE)])]
    heard, refused, wider = sources.hearing(_ctx(root), root, ("room:1",), recorded, {})
    assert set(heard) == {SOURCE} and heard[SOURCE]["room"] == _room() and not wider
    assert refused == {source: "no place holds that conversation now" for source in invalid}


def test_a_turn_considering_a_late_letter_hears_no_source(root):
    """The dispatcher lets such a turn call finish_task alone: no memory_read is a reader it has."""
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    recorded = [("team-page", [{"source": SOURCE, "to": "room:1", "from_seq": 0}])]
    ctx = _ctx(root)
    assert set(sources.hearing(ctx, root, ("room:1",), recorded, {})[0]) == {SOURCE}
    ctx._late_report_ref = "late-letter"
    heard, refused, _wider = sources.hearing(ctx, root, ("room:1",), recorded, {})
    assert not heard and refused == {SOURCE: LATE_LETTER_LOCAL}
    assert tool_restriction(ctx, "finish_task", {"action": "finish"})[1] != LATE_LETTER_LOCAL


def test_a_tail_reads_below_its_end_and_names_the_rows_before_the_link_without_crediting_them(root):
    """Rows said after the end read with the links never print under them; the line before the link names exactly
    the room's rows before it, first through last, and the piece's positions start at the link."""
    _row(root, "OTHER_ROOM: elsewhere.", route={**ROUTE, "conversation_id": "E"})
    _row(root, "EARLY_ONE: before the link.")
    _row(root, "EARLY_TWO: before the link too.")
    link = dialogue_store.stream_end(root, "chat")
    _row(root, "AFTER_LINK: said after the link.")
    upper = sources.chat_upper(root)
    _row(root, "AFTER_END: said after the end this selection read.")
    first, last = _addresses(root, 1, link)
    pieces, examined = sources.owed_pieces(root, _heard(link), {}, (), {SOURCE: [[0, 0]]}, (), {},
                                           lambda _address: False, upper=upper)
    [piece] = pieces
    text = sources.piece_text(piece)
    assert (piece["start"], piece["through"]) == (link, upper - 1) and not examined
    assert "AFTER_LINK" in text and "AFTER_END" not in text and "EARLY_" not in text
    assert (f"before the link: memory_read(room_id='{_room()}', rows=true, from='{first}', to='{last}') reads "
            "room rows from before the link, without filtering by source") in text
    [waiting], examined = sources.owed_pieces(root, _heard(link), {}, (), {}, (), {}, lambda _a: False, upper=None)
    assert "rows" not in waiting and not examined  # no end stands: nothing shown or covered, every range owed
    assert f"its rows from #{link} could not be read now (the chat stream's end is unknown)" in waiting["text"]
    [notice], _ = sources.owed_pieces(root, _heard(None), {}, (), {}, (), {}, lambda _a: False, upper=upper)
    assert sources._UNPOSITIONED in notice["text"] and f"memory_read(room_id='{_room()}', rows=true)" in notice["text"]


def _piece(rows, room=7, unproven=0, lead="") -> dict:
    return {"room": room, "linked": f'({SOURCE}; linked by "team-page" → room:1 at #0', "lead": lead, "rows": rows,
            "unproven": unproven, "start": 0, "through": rows[-1].seq, "again": False, "where": "above",
            "name": SOURCE}


def test_a_pieces_measures_are_the_exact_size_of_every_count():
    rows = [Row(1, "7:1", "    line one\n    line two", False), Row(2, "7:2", "    shown two", True),
            Row(3, "7:3", "    shown three", True), Row(5, "7:5", '    "é" \\ tab\t', False),
            Row(8, "7:8", "    shown eight", True), Row(9, "7:9", "    shown nine", True)]
    piece = _piece(rows, unproven=2, lead="before the link: memory_read(room_id='7', rows=true, to='7:0') reads it")
    for reader in (sources.memory_read, None):
        assert sources.measures(piece, reader) == [json_chars(sources.piece_text(piece, kept, reader))
                                                   for kept in range(len(rows) + 1)]


def test_fitting_prices_every_count_and_keeps_a_newest_row_shorter_than_its_gap_line():
    """Keeping a short newest row costs less than the gap line naming it: the fit takes that count, where no count
    from none to all is cheaper only by assumption; nothing fits below the cheapest."""
    long_room = _piece([Row(4, "8:4", "    " + "long words " * 200, False)], room=8)
    short = _piece([Row(9, "7:9", "    ok", False)])
    pieces = [long_room, short]
    sizes = [sources.measures(piece) for piece in pieces]
    none, newest, both = (sum(size[kept] for size, kept in zip(sizes, counts)) for counts in ([0, 0], [0, 1], [1, 1]))
    assert newest < none < both
    assert sources.fitted(pieces, lambda chars: chars, newest) == [0, 1]
    assert sources.fitted(pieces, lambda chars: chars, both) == [1, 1]
    assert sources.fitted(pieces, lambda chars: chars, newest - 1) is None


def _selection(root, position, upper):
    return sources.SessionSelection(root, ("room:1",), (), (("team-page", (
        {"source": SOURCE, "to": "room:1", "from_seq": position},)),), (), "", upper)


def test_shared_work_order_keeps_the_linked_speaker_address_and_words_through_utf8_storage(root):
    from ouroboros.observability import read_blob_ref, write_blob
    from ouroboros.subagent_work_order import compile_external_work_order, prepare_start_prompt

    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    start = _row(root, "Résumé\nфайл-\udcff and \\udcff", sender_label="Zoë\udcfe")
    ctx, upper = _ctx(root), sources.chat_upper(root)
    [address] = _addresses(root, start, upper)
    order = compile_external_work_order({"id": ctx.task_id, "objective": "Read the update."})
    request = {"prompt": order}
    prepare_start_prompt(ctx, request, None, selection=_selection(root, start, upper))
    prompt = read_blob_ref(root, write_blob(root, request))["prompt"]
    assert prompt.startswith(order) and r"Zoë\udcfe" in prompt
    assert f"; {address}] Résumé\n{INDENT}" + r'[JSON literal] "файл-\udcff and \\udcff"' in prompt
    [piece], _ = sources.owed_pieces(root, _heard(start), {}, (), {}, (), {}, lambda _: False, upper=upper)
    assert sources.measures(piece, reader=None)[-1] == json_chars(prompt.removeprefix(order + "\n\n"))


def test_an_external_start_carries_its_rows_whole_below_its_end_or_names_them_withheld(root):
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    _row(root, "EARLY: before the link.")
    link = dialogue_store.stream_end(root, "chat")
    one, two = _row(root, "FIRST: after the link."), _row(root, "SECOND: after the link.")
    upper = sources.chat_upper(root)
    _row(root, "AFTER_END: said after this start's links were read.")
    ctx, selection = _ctx(root), _selection(root, link, upper)
    whole = sources.session_rows(ctx, selection=selection)
    assert whole.complete and not whole.omitted and "FIRST" in whole.text and "SECOND" in whole.text
    assert "AFTER_END" not in whole.text and "EARLY" not in whole.text and "memory_read(" not in whole.text
    assert "before the link: this room's rows from before the link are not in this request" in whole.text
    first, last = _addresses(root, one, two + 1)
    assert sources.session_rows(ctx, selection=selection, fit=lambda _text: False) == (
        "", False, ((_room(), first, last, 2),))
    assert sources.session_rows(ctx, selection=selection, fit=lambda text: 1 / 0) == (
        "", False, ((_room(), first, last, 2),))  # an unmeasurable text is no proof it fits
    spans, missed = [], []  # a caller's ranges: the same rooms ``omitted`` names, whole render or not; none unread
    assert sources.session_rows(ctx, selection=selection, ranges=spans) == whole
    assert spans == [(_room(), first, last, 2)]
    refused = sources.session_rows(ctx, selection=selection, fit=lambda _text: False, ranges=missed)
    assert refused.omitted == tuple(spans)
    assert missed == spans
    unread = []
    assert not sources.session_rows(ctx, selection=selection._replace(problem="OSError"), ranges=unread).complete
    assert unread == []
    assert sources.session_rows(ctx, selection=_selection(root, upper, upper)) == ("", True, ())
    unknown = sources.session_rows(ctx, selection=selection._replace(upper=None))
    assert not unknown.complete and "its rows could not be read now (StoreError)" in unknown.text
    unpositioned = sources.session_rows(ctx, selection=_selection(root, None, upper))
    assert unpositioned.complete and sources._UNPOSITIONED in unpositioned.text and "FIRST" not in unpositioned.text


def test_shared_session_keeps_routes_sharing_a_storage_room_separate(root, monkeypatch):
    thread, thread_name = {**ROUTE, "thread_id": "0"}, "thread:chat/T/D/0"
    assert _room(thread) == _room()
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    _row(root, "BEFORE_THREAD_LINK", route=thread)
    before_conversation = _row(root, "BEFORE_CONVERSATION_LINK")
    thread_position = before_conversation
    _row(root, "ONLY_THREAD_WORDS", route=thread)
    conversation_position = _row(root, "ONLY_CONVERSATION_WORDS")
    upper = sources.chat_upper(root)
    entries = ({"source": SOURCE, "to": "room:1", "from_seq": conversation_position},
               {"source": thread_name, "to": "room:1", "from_seq": thread_position})
    selection = _selection(root, conversation_position, upper)._replace(recorded=(("team-page", entries),))
    calls, scan = [], sources.iter_room_entries

    def counted(root, room, *, lower, upper):
        calls.append((room, lower, upper))
        return scan(root, room, lower=lower, upper=upper)

    monkeypatch.setattr(sources, "iter_room_entries", counted)
    rows = sources.session_rows(_ctx(root), selection=selection)
    assert rows.complete and calls == [(_room(), thread_position, upper)]
    assert rows.text.count("ONLY_THREAD_WORDS") == rows.text.count("ONLY_CONVERSATION_WORDS") == 1
    assert "BEFORE_THREAD_LINK" not in rows.text and "BEFORE_CONVERSATION_LINK" not in rows.text
    assert f'from #{thread_position} through #{upper - 1} ("{thread_name}"' in rows.text
    assert f'from #{conversation_position} through #{upper - 1} ("{SOURCE}"' in rows.text


def test_linked_parent_conversation_can_reach_a_thread_that_shares_its_storage_room(root):
    thread = {**ROUTE, "thread_id": "0"}
    dest = "thread:chat/T/D/0"
    assert _room(thread) == _room()
    place = connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="team")
    ctx = _ctx(root)
    ctx.current_chat_id = _room(thread)
    names = (f"room:{_room(thread)}", SOURCE, dest, "place:team")
    ctx.task_metadata = {"situation_names": list(names), "situation_place_revision": place.revision}
    entries = tuple({"source": source, "to": dest, "from_seq": 0} for source in (SOURCE, dest))
    _row(root, "Parent conversation words.")
    _row(root, "Thread's own words.", route=thread)
    selection = _selection(root, 0, sources.chat_upper(root))._replace(names=names, recorded=(("team-page", entries),))
    rows = sources.session_rows(ctx, selection=selection)
    assert rows.complete and "Parent conversation words." in rows.text and "Thread's own words." not in rows.text


def test_a_starts_own_selection_reads_its_end_with_its_links_so_a_later_revocation_adds_nothing(root):
    """The production capture: the end a start's rows are read below is read under the shelf lock with its links, so
    words said after an ordinary YAML edit removed the link never reach that start; a new selection holds no link."""
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry.set_context(ToolContext(repo_dir=root, drive_root=root, task_id="note-writer"))
    linked = f"---\nclaims:\n- room:1\nsources:\n- source: {SOURCE}\n  to: room:1\n---\nThe team's working fact.\n"
    assert _write(registry, "team-page", linked, mode="overwrite").startswith("✅")
    _row(root, "BEFORE_CUT: said while the link stands.")
    session = ToolContext(repo_dir=root, drive_root=root, task_id="session-task", current_chat_id=1)
    session.task_metadata = {"situation_names": ["room:1"]}
    old = sources.session_selection(session)
    assert not old.problem and [topic for topic, entries in old.recorded if entries] == ["team-page"]
    assert old.upper == dialogue_store.stream_end(root, "chat")
    note = knowledge.read_knowledge_note(knowledge.resolve_knowledge_address(root, "team-page", "global"))
    revoked = _write(registry, "team-page", "---\nsources: []\n---\n", mode="edit", expected_revision=note.revision)
    assert revoked.startswith("✅") and "Linked sources: none" in revoked
    _row(root, "AFTER_CUT: said after the link went.")
    carried = sources.session_rows(session, selection=old)
    assert carried.complete and "BEFORE_CUT" in carried.text and "AFTER_CUT" not in carried.text
    assert sources.session_rows(session, selection=sources.session_selection(session)) == ("", True, ())


def test_the_chat_end_is_unknown_until_dialogue_history_is_cut_over(tmp_path, root):
    bare = tmp_path / "bare"
    bare.mkdir()
    assert sources.chat_upper(bare) == 0  # no history at all: every row comes after
    legacy = tmp_path / "legacy"
    (legacy / dialogue_store.LIVE_REL["chat"]).parent.mkdir(parents=True)
    (legacy / dialogue_store.LIVE_REL["chat"]).write_text('{"text": "an older row"}\n', encoding="utf-8")
    assert sources.chat_upper(legacy) is None  # rows not imported yet: no end stands for them
    _row(root, "A row.")
    assert sources.chat_upper(root) == dialogue_store.stream_end(root, "chat") > 0


def _write(registry, topic, content, **kwargs) -> str:
    return registry.execute("knowledge_write", {"topic": topic, "scope": "global", "content": content, **kwargs})


def test_an_unreadable_link_position_is_recorded_by_the_next_write_and_a_known_one_stays(tmp_path):
    """A link published while the chat history cannot be read records no position and reaches nobody; the next write
    of its note, whatever it changes, records the position then, and a link whose position stands keeps it."""
    data = tmp_path / "data"
    data.mkdir()
    registry = ToolRegistry(repo_dir=data, drive_root=data)
    registry.set_context(ToolContext(repo_dir=data, drive_root=data, task_id="link-writer"))
    target = knowledge.resolve_knowledge_address(data, "desk", "global")
    known, late = {"source": SOURCE, "to": "room:1"}, {"source": "conversation:chat/T/E", "to": "room:1"}

    def recorded():
        note = knowledge.read_knowledge_note(target)
        return note, knowledge_versions.recorded_sources(target.shelf, "desk", note.metadata.get("sources"))

    def yaml_sources(entries):
        return "---\nsources:\n" + "".join(f"- source: {e['source']}\n  to: {e['to']}\n" for e in entries) + "---\nA desk.\n"

    assert _write(registry, "desk", yaml_sources([known]), mode="overwrite").startswith("✅")
    assert recorded()[1] == [{**known, "from_seq": 0}]  # no dialogue history: every row comes after
    live = data / dialogue_store.LIVE_REL["chat"]
    live.parent.mkdir(parents=True)
    live.write_text('{"text": "an older row"}\n', encoding="utf-8")  # history now waits to be cut over
    note, _ = recorded()
    receipt = _write(registry, "desk", yaml_sources([known, late]), mode="overwrite", expected_revision=note.revision)
    assert f"{late['source']} → room:1 (chat position not readable now: nothing of it reaches a work until a later " \
           "write of this note records one)" in receipt
    note, links = recorded()
    assert links == [{**known, "from_seq": 0}, {**late, "from_seq": None}]

    live.unlink()
    dialogue_store.ensure(data)
    for text in ("one", "two"):
        dialogue_store.append(data, "chat", {"chat_id": 1, "role": "user", "text": text})
    end = dialogue_store.stream_end(data, "chat")
    healed = _write(registry, "desk", "More of the desk.\n", mode="append", expected_revision=note.revision)
    assert f"{known['source']} → room:1 from chat position #0;" in healed
    assert f"{late['source']} → room:1 from chat position #{end}, recorded by this write: its earlier one could not " \
           "read a position, so rows said before it are named as before the link, not carried" in healed
    assert end > 0 and recorded()[1] == [{**known, "from_seq": 0}, {**late, "from_seq": end}]
    again = _write(registry, "desk", "Still more.\n", mode="append", expected_revision=recorded()[0].revision)
    assert "recorded by this write" not in again
    assert recorded()[1] == [{**known, "from_seq": 0}, {**late, "from_seq": end}]


# --- what one pass cannot read: named, deferred, read again; an external start's bindings --------------------------

OTHER_ROUTE = {**ROUTE, "conversation_id": "E"}
OTHER = "conversation:chat/T/E"


@pytest.fixture
def unreadable():
    """``unreadable(path)``: a context in which the file at ``path`` cannot be opened (its mode 000), the same file,
    inode and size after it; skipped where the mode does not stop a read (an administrator, Windows)."""
    import contextlib
    import os
    import stat

    @contextlib.contextmanager
    def closed(path):
        mode = stat.S_IMODE(os.stat(path).st_mode)
        os.chmod(path, 0)
        try:
            if os.access(path, os.R_OK):
                pytest.skip("this account reads a file whose mode forbids it")
            yield
        finally:
            os.chmod(path, mode)

    return closed


def _registry(root: Path) -> ToolRegistry:
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry.set_context(ToolContext(repo_dir=root, drive_root=root, task_id="note-writer"))
    return registry


def _linked(*sources_, claims=("room:1",), text="A working fact.\n") -> str:
    head = "".join(f"- {name}\n" for name in claims)
    links = "".join(f"- source: {name}\n  to: room:1\n" for name in sources_)
    return (f"---\nclaims:\n{head}" if claims else "---\n") + (f"sources:\n{links}" if links else "") + "---\n" + text


def _session(root: Path) -> ToolContext:
    session = ToolContext(repo_dir=root, drive_root=root, task_id="session-task", current_chat_id=1)
    session.task_metadata = {"situation_names": ["room:1"]}
    return session


def test_a_place_store_read_that_failed_is_read_again_at_the_next_pass_once_per_pass(root, monkeypatch, unreadable):
    """A place store that cannot be read refuses, named, what it decides for that pass alone, read once however many
    sources ask; the next pass reads it again although its file is the same file, and a store read whole is kept."""
    from ouroboros import places

    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    recorded = [("team-page", [{"source": name, "to": "room:1", "from_seq": 0} for name in (SOURCE, OTHER)])]
    reads, real = [], places.place_records
    monkeypatch.setattr(places, "place_records", lambda *a, **kw: reads.append(1) or real(*a, **kw))
    ctx, read = _ctx(root), {}
    with unreadable(places.places_path(root)):
        heard, refused, _wider = sources.hearing(ctx, root, ("room:1",), recorded, read)
    assert not heard and refused == dict.fromkeys((SOURCE, OTHER), "the place store cannot be read now")
    assert len(reads) == 1
    heard, refused, _wider = sources.hearing(ctx, root, ("room:1",), recorded, read)
    assert set(heard) == {SOURCE, OTHER} and not refused and len(reads) == 2
    assert set(sources.hearing(ctx, root, ("room:1",), recorded, read)[0]) == {SOURCE, OTHER} and len(reads) == 2


def test_an_unreadable_owner_bot_defers_only_the_sources_it_decides_and_is_read_again(root, monkeypatch, tmp_path,
                                                                                      unreadable):
    """While the settings that name the owner's own bot cannot be read, that bot is not taken for an ordinary one: a
    conversation of its account, which an account-wide place of its connector would meet only were it ordinary, is
    not heard this pass, named; the source beside it is heard. The bot is read once in the pass, strictly, and read
    again in the next: readable settings without a saved bridge make that conversation an ordinary bot's."""
    from ouroboros import config
    from ouroboros import telegram_owner_bot as owner

    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)
    bot, chat = "123456", "-1001500"
    name = f"conversation:telegram/{bot}/{chat}"
    connect_place(root, connector=owner.FEED_CONNECTOR, provider="telegram", account_id=bot, contribution_id="place",
                  scope="account", place_id="bot-account")
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    recorded = [("team-page", [{"source": source, "to": "room:1", "from_seq": 0} for source in (name, SOURCE)])]
    asked, real = [], owner.owner_bridge_bot_id
    monkeypatch.setattr(owner, "owner_bridge_bot_id", lambda *a, **kw: asked.append(kw.get("strict")) or real(*a, **kw))
    assert real(root) == ""  # unreadable settings read leniently look like no bridge at all
    with unreadable(settings):
        assert real(root) == ""
        heard, refused, _wider = sources.hearing(_ctx(root), root, ("room:1",), recorded, {})
    assert set(heard) == {SOURCE} and refused == {name: "the owner's own bot cannot be read now"}
    assert asked == [True]
    heard, refused, _wider = sources.hearing(_ctx(root), root, ("room:1",), recorded, {})
    assert set(heard) == {name, SOURCE} and not refused and asked == [True, True]


def test_an_unread_range_is_named_once_until_a_pass_reads_all_it_owes(root):
    """With no end standing for a selection, a heard source's rows stay owed and are named by one notice, said once
    (the relay books it, ``held_note_relay._book``); a pass that reads them shows them and forgets that notice, so a
    later failure is named again."""
    link = dialogue_store.stream_end(root, "chat")
    _row(root, "LATER_WORDS: said after the link.")
    read: dict = {}

    def owed(upper):
        return sources.owed_pieces(root, _heard(link), {}, (), {}, (), read, lambda _a: False, upper=upper)

    [notice], examined = owed(None)
    assert notice["named"] == ("unread", SOURCE) and not examined and "rows" not in notice
    read["named"].add(notice["named"])
    assert owed(None) == ([], {})
    [piece], _ = owed(sources.chat_upper(root))
    assert "LATER_WORDS" in sources.piece_text(piece) and ("unread", SOURCE) not in read["named"]
    assert [item["named"] for item in owed(None)[0]] == [("unread", SOURCE)]


def test_one_unreadable_publication_record_leaves_the_other_notes_heads_and_rows(root, unreadable):
    """A note claiming this start's name whose publication record cannot be read is named, held or not unknown, and
    neither its head nor its source's rows are shown; the readable note beside it keeps its head, its rows and their
    binding, which stands while only that other note stays unread. A record no name of this start can match is never
    read. With every claiming record unread, nothing is known: the selection itself is unread. Read again whole, every
    note stands; once the note that linked a bound source is unread, that binding alone fails."""
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    registry = _registry(root)
    assert _write(registry, "team-page", _linked(SOURCE, text="The team's fact.\n"), mode="overwrite").startswith("✅")
    assert _write(registry, "desk-page", _linked(OTHER, text="The desk's fact.\n"), mode="overwrite").startswith("✅")
    assert _write(registry, "away-page", _linked(claims=("room:2",)), mode="overwrite").startswith("✅")
    _row(root, "TEAM_WORDS: said where the team page links.")
    _row(root, "DESK_WORDS: said where the desk page links.", route=OTHER_ROUTE)
    session, shelf = _session(root), knowledge.resolve_knowledge_address(root, "team-page", "global").shelf
    record = lambda topic: knowledge_versions.claim_record_path(shelf, topic)  # noqa: E731
    bindings: dict = {}
    with unreadable(record("desk-page")), unreadable(record("away-page")):
        selection = sources.session_selection(session)
        rows = sources.session_rows(session, selection=selection, bindings=bindings)
        again = sources.session_sources_current(session, sources.session_selection(session), bindings)
        with unreadable(record("team-page")):
            nothing = sources.session_selection(session)
    assert not selection.problem and selection.unread == (("desk-page", "PermissionError", "head"),)
    assert [entry.topic for entry in selection.entries] == ["team-page"]
    assert [topic for topic, _entries in selection.recorded] == ["team-page"]
    assert "TEAM_WORDS" in rows.text and "DESK_WORDS" not in rows.text and not rows.complete
    assert ('- note "desk-page" claims a name of this work, but its record or text could not be read now '
            "(PermissionError): whether it holds here is unknown") in rows.text
    [(_topic, [entry])] = [(topic, list(entries)) for topic, entries in selection.recorded]
    assert bindings == {SOURCE: sources.links_digest([("team-page", "room:1", entry["from_seq"])])}
    assert again  # the note still unread grants nothing and takes nothing from the team page's own link
    assert nothing.problem and not nothing.entries and "PermissionError" in nothing.problem
    assert "could not be read at this start" in sources.session_rows(session, selection=nothing).text
    assert not sources.session_sources_current(session, nothing, bindings)
    healed = sources.session_selection(session)
    assert not healed.problem and not healed.unread
    assert [entry.topic for entry in healed.entries] == ["desk-page", "team-page"]
    assert sources.session_sources_current(session, healed, bindings)  # another note's link does not move this one
    whole: dict = {}
    assert "DESK_WORDS" in sources.session_rows(session, selection=healed, bindings=whole).text
    assert set(whole) == {SOURCE, OTHER}
    with unreadable(record("team-page")):
        partial = sources.session_selection(session)
    assert not partial.problem and [entry.topic for entry in partial.entries] == ["desk-page"]
    assert not sources.session_sources_current(session, partial, whole)  # the team page linked SOURCE
    assert sources.session_sources_current(session, partial, {OTHER: whole[OTHER]})


def test_a_starts_bindings_name_only_the_words_it_carried_and_stand_only_while_heard_under_those_links(root,
                                                                                                       unreadable):
    """A start binds a source only where its text carries that source's words: never a notice, a source with nothing
    said since its link, or text withheld. Checked against a fresh selection, the binding stands while the source is
    heard under the same links, and fails once the link is removed, another note links it too, one of the notes that
    linked it is unread or its place goes; nothing bound reads nothing and stands."""
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    registry = _registry(root)
    silent = "conversation:chat/T/F"
    unheard = "conversation:elsewhere/X/Y"
    page = _linked(SOURCE, silent, unheard, text="The team's fact.\n")
    assert _write(registry, "team-page", page, mode="overwrite").startswith("✅")
    _row(root, "BOUND_WORDS: said after the link.")
    session = _session(root)
    selection = sources.session_selection(session)
    bindings: dict = {}
    rows = sources.session_rows(session, selection=selection, bindings=bindings)
    assert "BOUND_WORDS" in rows.text and f"source {unheard} linked to this work's situation is not heard" in rows.text
    assert set(bindings) == {SOURCE} and all(len(digest) == 64 for digest in bindings.values())
    withheld: dict = {}
    assert sources.session_rows(session, selection=selection, fit=lambda _text: False, bindings=withheld).text == ""
    assert withheld == {}
    unread: dict = {}
    assert not sources.session_rows(session, selection=selection._replace(problem="OSError"), bindings=unread).complete
    assert unread == {}
    assert sources.session_sources_current(session, sources.session_selection(session), bindings)
    assert sources.session_sources_current(session, None, {})  # nothing bound: nothing read
    assert not sources.session_sources_current(session, None, bindings)
    assert not sources.session_sources_current(session, selection._replace(problem="OSError"), bindings)

    assert _write(registry, "desk-page", _linked(SOURCE, claims=("room:1",), text="Also links it.\n"),
                  mode="overwrite").startswith("✅")
    assert not sources.session_sources_current(session, sources.session_selection(session), bindings)
    both: dict = {}
    assert "BOUND_WORDS" in sources.session_rows(session, selection=sources.session_selection(session),
                                                 bindings=both).text
    shelf = knowledge.resolve_knowledge_address(root, "desk-page", "global").shelf
    with unreadable(knowledge_versions.claim_record_path(shelf, "desk-page")):
        partial = sources.session_selection(session)
        assert not partial.problem and [entry.topic for entry in partial.entries] == ["team-page"]
        assert not sources.session_sources_current(session, partial, both)  # still heard, under fewer links
    assert sources.session_sources_current(session, sources.session_selection(session), both)
    desk = knowledge.read_knowledge_note(knowledge.resolve_knowledge_address(root, "desk-page", "global"))
    assert _write(registry, "desk-page", "---\nsources: []\n---\n", mode="edit",
                  expected_revision=desk.revision).startswith("✅")
    assert sources.session_sources_current(session, sources.session_selection(session), bindings)
    edit_place(root, "t-account", "disconnect", author="owner")
    assert not sources.session_sources_current(session, sources.session_selection(session), bindings)
    connect_place(root, connector="fixture", provider="chat", account_id="T", scope="account", place_id="t-account")
    note = knowledge.read_knowledge_note(knowledge.resolve_knowledge_address(root, "team-page", "global"))
    assert _write(registry, "team-page", "---\nsources: []\n---\n", mode="edit",
                  expected_revision=note.revision).startswith("✅")
    assert not sources.session_sources_current(session, sources.session_selection(session), bindings)
