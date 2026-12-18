"""``memory_inventory.rooms_of_row`` puts a row in exactly the rooms ``room_membership`` does.

The inventory decides membership from row metadata (no text), once for all rooms, so
it can be recomputed on every capture; the canonical rule lives in
``project_dialogue.room_membership`` and ``chat_chain.iter_room_rows``. The parity
runs over Main, two Projects, a transport chat and the hidden partition, a task bound
by an owner message written in Main (one row in two rooms), lifecycle rows pinned to
Main and origin-addressed notices, both in the chain and as synthetic rows.
"""
from __future__ import annotations

import dataclasses
import itertools

from ouroboros import chat_chain
from ouroboros import memory_inventory as mi
from tests import _memory_inventory_shared as shared


def _canonical(root):
    from ouroboros.project_dialogue import room_membership, source_refs_for_project
    from ouroboros.projects_registry import list_reserved_projects, RoomResolver

    projects = {int(project["chat_id"]) for project in list_reserved_projects(root)}
    rooms = RoomResolver(root)

    def member(room: int):
        refs = source_refs_for_project(root, room) if room in projects else []
        return room_membership(room, projects, refs, rooms)

    return member


def _synthetic(rooms):
    from ouroboros.project_dialogue import MAIN_PINNED_ROW_TYPES, ORIGIN_ADDRESSED_NOTICE_TYPES

    kinds = sorted(MAIN_PINNED_ROW_TYPES | ORIGIN_ADDRESSED_NOTICE_TYPES) + ["", "task_summary"]
    lineages = [{}, {"task_id": "bound"}, {"task_id": "kid", "parent_task_id": "bound", "root_task_id": "bound"},
                {"task_id": "free"}]
    chats = [1, rooms["alpha"], rooms["beta"], 777, 0, -5]
    for index, (kind, lineage, chat) in enumerate(itertools.product(kinds, lineages, chats)):
        row = shared.msg(f"2026-09-05T00:{index // 60:02d}:{index % 60:02d}+00:00", f"synthetic {index}",
                         chat_id=chat, direction="system" if kind else "out", **lineage)
        if kind:
            row["type"] = kind
        yield row
    yield shared.msg("2026-09-01T00:05:00+00:00", shared.ORIGIN, client_message_id="origin-a")  # bound origin
    yield shared.msg("2026-09-01T00:05:00+00:00", shared.ORIGIN, client_message_id="")  # ref without client id
    yield shared.msg("2026-09-01T00:05:00+00:00", shared.ORIGIN + "!", client_message_id="origin-a")  # other text
    # Accepted web echoes (CLIENT_CONTRACT §5): the persisted stamp confines display to the written
    # room with and without a reservation; the unstamped web twin keeps the implicit Main mirror.
    for chat in (rooms["alpha"], 777):
        for stamped in (True, False):
            yield shared.msg("2026-09-05T02:00:00+00:00", f"echo {chat} {stamped}", chat_id=chat,
                             direction="in", source="web", ingress_accepted=True,
                             client_message_id=f"echo-{chat}-{stamped}",
                             **({"kind": "room_echo"} if stamped else {}))
    yield shared.msg("2026-09-05T02:01:00+00:00", "echo main", direction="in", source="web",  # written to Main
                     ingress_accepted=True, kind="room_echo", client_message_id="echo-1-True")


def test_rooms_of_row_matches_room_membership_for_every_row_and_room(tmp_path):
    rooms = shared.world(tmp_path, activate=False)
    member = _canonical(tmp_path)
    facts = mi.membership_facts(tmp_path)
    candidates = [1, rooms["alpha"], rooms["beta"], 777, 0]
    chain = [row for _address, row, _pos in chat_chain.iter_rows(tmp_path)]
    assert len(chain) >= 18
    seen = {room: set() for room in candidates}
    for row in [*chain, *_synthetic(rooms)]:
        found = mi.rooms_of_row(mi.row_meta(row), facts)
        for room in candidates:
            expected = member(room)(chat_chain._row_chat_id(row), row)
            assert (str(room) in found) is expected, (room, row)
            seen[room].add(expected)
    assert all(values == {True, False} for values in seen.values()), seen  # every room both holds and excludes


def test_one_owner_message_is_in_main_and_in_the_project_it_started(tmp_path):
    rooms = shared.world(tmp_path, activate=False)
    facts = mi.membership_facts(tmp_path)
    origin = next(row for _a, row, _p in chat_chain.iter_rows(tmp_path) if row.get("client_message_id") == "origin-a")
    assert mi.rooms_of_row(mi.row_meta(origin), facts) == {"1", str(rooms["alpha"])}
    bound = next(row for _a, row, _p in chat_chain.iter_rows(tmp_path) if row.get("task_id") == "bound"
                 and row.get("direction") == "out")
    assert mi.rooms_of_row(mi.row_meta(bound), facts) == {str(rooms["alpha"])}
    notice = next(row for _a, row, _p in chat_chain.iter_rows(tmp_path) if row.get("type") == "task_not_started")
    assert mi.rooms_of_row(mi.row_meta(notice), facts) == {"1"}  # the refusal stays with the issuing chat
    started = next(row for _a, row, _p in chat_chain.iter_rows(tmp_path) if row.get("type") == "project_started")
    assert mi.rooms_of_row(mi.row_meta(started), facts) == {"1"}


def test_room_sets_equal_the_canonical_room_reader(tmp_path):
    rooms = shared.world(tmp_path, activate=False)
    facts = mi.membership_facts(tmp_path)
    stream = [(mi.rooms_of_row(mi.row_meta(row), facts), pos) for _address, row, pos in chat_chain.iter_rows(tmp_path)]
    for room in ("1", str(rooms["alpha"]), str(rooms["beta"]), "777", "0"):
        canonical = [pos for _a, _r, pos in chat_chain.iter_room_rows(tmp_path, room)]
        assert canonical and [pos for found, pos in stream if room in found] == canonical, room


def _append_stamped_room_rows(root, colliding_chat):
    """Use the send and completion producers over a physical Telegram turn and a frozen schedule run."""
    from ouroboros import dialogue_store as ds
    from ouroboros import room_appearances
    from ouroboros.chat_references import answer_reference
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.terminal_projection import _project_row

    mid = f"tg:123:{colliding_chat}:20"
    inbound = shared.msg("2026-09-04T00:00:00+00:00", "From the physical Telegram chat", chat_id=colliding_chat,
                         client_message_id=mid, source="skill:telegram", role="user", ingress_accepted=True,
                         transport={"kind": "telegram", "conversation_id": str(colliding_chat), "bot_id": "123"})
    ds.append(root, "chat", inbound)
    ref = build_owner_message_ref(chat_id=colliding_chat, client_message_id=mid, ts=inbound["ts"], text=inbound["text"])
    assert ref
    meta = {"origin_message_ref": ref}
    answer_reference(root, meta, "telegram-turn", is_progress=False, chat_id=colliding_chat)
    assert meta["logical_room_chat_id"] == 1
    answer = shared.msg("2026-09-04T00:01:00+00:00", "Answer to the physical chat", chat_id=colliding_chat,
                        direction="out", role="assistant", task_id="telegram-turn", **meta)
    appearances, _shown_in = room_appearances.write_facts(root, answer)
    ds.append(root, "chat", answer, appearances=appearances)

    tid = "saved-schedule"
    run = {"task_id": tid, "status": "completed", "result": "The retained report.",
           "metadata": {"presence": {"binding_id": "1" * 32, "event": {
               "provider": "slack", "conversation_key": "slack:acct:C1:0", "conversation_id": "C1"}},
               "schedule_occurrence": {"schedule_id": "weekly", "token": "slot"}},
           "task_contract": {"capability_ceiling": {"skill_name": "slack-place"}}}
    report = {**_project_row(tid, run, {}, {"chat_id": 1}), "ts": "2026-09-04T00:02:00+00:00"}
    assert report["schedule_report_only"] is True and row_provenance(report) == "place"
    ds.append(root, "chat", report)
    return inbound, answer, report


def _check_room_readers(root, lower, refs, expected):
    grouped, counts = mi.open_rows_by_room(root), {}
    for room, witnesses in expected.items():
        whole = [(address, pos) for address, _row, pos in chat_chain.iter_room_rows(root, room, lower=lower)]
        shown = [chat_chain.format_address(address) for address, _pos in whole]
        assert [ref for ref in shown if ref in refs] == witnesses, room
        assert [(address, pos) for address, _meta, pos in grouped.get(room, ())] == whole, room
        counts[room] = len(whole)
    return counts


def test_room_stamps_follow_full_readers_across_tail_metadata_refill(tmp_path, monkeypatch):
    from ouroboros import memory_view as mv
    from ouroboros.chronicle_import import legacy_frontier
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import bind_task_to_project

    rooms = shared.world(tmp_path)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    inbound, answer, report = _append_stamped_room_rows(tmp_path, rooms["alpha"])
    store = ChronicleStore(tmp_path)
    lower = chat_chain.position_boundary(tmp_path, legacy_frontier(store)["pos"])
    tail = list(chat_chain.iter_rows(tmp_path, lower=lower))
    assert [row for _a, row, _pos in tail[-3:]] == [inbound, answer, report]
    refs = [chat_chain.format_address(address) for address, _r, _p in tail[-3:]]
    opening_ref, answer_ref, report_ref = refs

    def check(*, filling, moved=False):
        expected = {"1": [opening_ref, report_ref] if moved else refs, alpha: [],
                    beta: [answer_ref] if moved else [], "777": [], "0": []}
        counts = _check_room_readers(tmp_path, lower, refs, expected)
        for role, room in (("integrator", "1"), ("child", alpha), ("nanny", beta)):
            spec = dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id=room)
            view = mv.capture_memory_view(tmp_path, {"id": "reader", "chat_id": int(room)}, spec)
            assert view.active, view.store_status
            assert view.room["facts"]["rows"] == counts[room], role
            if role == "integrator":
                assert (view.store_status.get("tail_facts") == "filling") is filling
                words = {row["address"]: row["line"] for row in view.room["lane1"]}
                assert (answer_ref in words) == (not moved)
                if not moved:
                    assert answer["text"] in words[answer_ref]
                assert [row["first"] for row in view.room["lane2"] if row["task"] == report["task_id"]] == [report_ref]
        for ref, row in zip(refs, (inbound, answer, report)):
            assert chat_chain.resolve_row(tmp_path, ref)[0] == row

    check(filling=True)  # no stored tail
    stamps = {"logical_room_chat_id", "schedule_report_only"}
    with monkeypatch.context() as old:
        old.setattr(mi, "_META_VERSION", 15)
        old.setattr(mi, "_META_FIELDS", tuple(field for field in mi._META_FIELDS if field not in stamps))
        assert mi.fill_tail(tmp_path, lambda: False) == {"state": "done", "items": len(tail)}
    v15 = store.tail_state()
    _, rows = store.tail_facts(v15["source"])
    assert len(rows) == len(tail) and all(stamps.isdisjoint(row[4]) for row in rows)
    assert mi.tail_owed(tmp_path)
    check(filling=True)  # invalid v15 facts are ignored, even before the job runs
    assert store.tail_state() == v15

    batch = len(tail) - 1  # stop with a stored Telegram reply and a still-live schedule card
    monkeypatch.setattr(mi, "_FILL_ROWS", batch)
    assert mi.fill_tail(tmp_path, lambda: True) == {"state": "pending", "items": batch}
    partial = store.tail_state()
    assert partial["source"]["meta"] == 16 and not partial["complete"] and mi.tail_owed(tmp_path)
    check(filling=True)
    assert store.tail_state() == partial
    assert mi.fill_tail(tmp_path, lambda: False) == {"state": "done", "items": 1}
    assert not mi.tail_owed(tmp_path)
    complete = store.tail_state()
    _, rows = store.tail_facts(complete["source"])
    assert rows[-2][4]["logical_room_chat_id"] == 1 and rows[-1][4]["schedule_report_only"] is True
    check(filling=False)

    bind_task_to_project(tmp_path, answer["task_id"], "beta", origin={"absent": "post_hoc_unresolved"})
    check(filling=False, moved=True)
    assert store.tail_state() == complete  # placement is evaluated anew; neither the stored facts nor addresses move


def _notice_replies(root, monkeypatch, beta):
    """Host notices in Beta and Main; two web Replies in Main and an older Reply resolved by address alone."""
    from ouroboros import dialogue_store as ds, room_appearances
    from ouroboros.chat_references import ingress_reply
    from ouroboros.dialogue_store import accepted_row
    from supervisor import message_bus
    from tests._dialogue import confirm_first_use

    confirm_first_use(root)
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "parity-notices"})
    monkeypatch.setattr("ouroboros.chat_references.bundled_bridge", lambda _root: False)
    bridge = message_bus.LocalChatBridge()
    notice_meta = {"role": "system", "system_type": "restart_notice"}
    queued = message_bus.log_chat("system", beta, 1, "Your task is saved for after the update", task_id="queued",
                                  record_type="restart_notice", client_message_id="update-quiz-queued:queued",
                                  message_meta={**notice_meta, "about_work_task_id": "queued"}, require_write=True)
    older = message_bus.log_chat("system", 1, 1, "Restart requested", task_id="bound", record_type="restart_notice",
                                 client_message_id="restart-older", message_meta=dict(notice_meta), require_write=True)

    def web(name, text, target):
        bridge.handle_web_message(text, chat_id=1, client_message_id=name,
                                  task_metadata={"reply_to": chat_chain.format_address(chat_chain.row_address(target))})
        return accepted_row(root, 1, name).row

    stamped = web("queued-stamped", "Keep the queue entry but wait.", queued)
    resumed = web("older-stamped", "Resume it when it is ready.", older)
    resolved = ingress_reply(root, {"reply_to": chat_chain.format_address(chat_chain.row_address(queued))})
    legacy = shared.msg("2026-09-04T00:03:00+00:00", "Wait until the update is over.", client_message_id="queued-legacy",
                        source="web", reply_to={key: value for key, value in resolved.items()
                                              if key not in ("target_home", "work_task_id")})
    appearances, _shown_in = room_appearances.write_facts(root, legacy)
    ds.append(root, "chat", legacy, appearances=appearances)
    return queued, older, stamped, resumed, legacy


def test_a_reply_to_a_notice_about_queued_work_follows_the_notice_room_in_new_and_stored_tails(tmp_path, monkeypatch):
    """An unstamped Reply follows the queued notice's room; a web Reply with ``work_task_id`` follows the work.

    The older notice without ``about_work_task_id`` still lends its work's room. Check the same physical Replies
    in canonical room readers and role views while live, during refill and after binding the queued work elsewhere.
    """
    from ouroboros import memory_view as mv
    from ouroboros.chronicle_import import legacy_frontier
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import bind_task_to_project

    rooms = shared.world(tmp_path)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])
    queued, _older, stamped, resumed, legacy = _notice_replies(tmp_path, monkeypatch, rooms["beta"])
    replies = (stamped, resumed, legacy)
    stamped_ref, resumed_ref, legacy_ref = refs = [chat_chain.format_address(chat_chain.row_address(row))
                                                   for row in replies]
    assert stamped["reply_to"]["target_home"] == "room" and stamped["reply_to"]["work_task_id"] == "queued"
    assert resumed["reply_to"]["target_home"] == "work"  # the older notice: its task's room decides
    assert {"target_home", "work_task_id"}.isdisjoint(legacy["reply_to"])
    assert legacy["reply_to"]["address"] == stamped["reply_to"]["address"]
    assert chat_chain.resolve_row(tmp_path, stamped["reply_to"]["address"])[0] == queued
    facts = mi.membership_facts(tmp_path)
    for row, wanted in zip(replies, ({"1"}, {"1", alpha}, {"1", beta})):
        assert mi.rooms_of_row(mi.row_meta(row), facts) == wanted
    store = ChronicleStore(tmp_path)
    lower = chat_chain.position_boundary(tmp_path, legacy_frontier(store)["pos"])
    tail = list(chat_chain.iter_rows(tmp_path, lower=lower))
    assert [row.get("client_message_id") for _a, row, _p in tail[-5:]] == [
        "update-quiz-queued:queued", "restart-older", "queued-stamped", "older-stamped", "queued-legacy"]

    def check(*, filling, bound=False):
        expected = {"1": refs, beta: [legacy_ref], alpha: [stamped_ref, resumed_ref] if bound else [resumed_ref],
                    "777": [], "0": []}
        counts = _check_room_readers(tmp_path, lower, refs, expected)
        for role, room in (("integrator", "1"), ("child", alpha), ("child", beta), ("nanny", beta)):
            spec = dataclasses.replace(mv.ROLE_DEFAULTS[role], room_id=room)
            view = mv.capture_memory_view(tmp_path, {"id": "reader", "chat_id": int(room)}, spec)
            assert view.active, view.store_status
            assert view.room["facts"]["rows"] == counts[room], role
            if role == "integrator":
                assert (view.store_status.get("tail_facts") == "filling") is filling
                words = {row["address"]: row["line"] for row in view.room["lane1"]}
                assert all(ref in words and row["text"] in words[ref] for ref, row in zip(refs, replies))

    check(filling=True)  # no stored tail
    first = len(tail) - 1  # the unstamped address still comes from the live suffix
    monkeypatch.setattr(mi, "_FILL_ROWS", first)
    assert mi.fill_tail(tmp_path, lambda: True) == {"state": "pending", "items": first}
    check(filling=True)
    assert mi.fill_tail(tmp_path, lambda: False) == {"state": "done", "items": 1}
    _, stored = store.tail_facts(store.tail_state()["source"])
    saved = {chat_chain.format_address(chat_chain.address_at(meta, seq, hint, sha=sha)): meta["reply_to"]
             for _pos, seq, sha, hint, meta, _status in stored if "reply_to" in meta}
    assert set(saved) == set(refs)
    assert saved[stamped_ref]["target_home"] == "room" and saved[stamped_ref]["work_task_id"] == "queued"
    assert {"target_home", "work_task_id"}.isdisjoint(saved[legacy_ref])
    assert not mi.tail_owed(tmp_path)
    check(filling=False)
    bind_task_to_project(tmp_path, "queued", "alpha", origin={"absent": "post_hoc_unresolved"})
    check(filling=False, bound=True)  # the old Reply stays in Beta, the stamped work reference joins Alpha


def test_room_holds_answers_each_stored_row_as_the_canonical_room_reader(tmp_path):
    from ouroboros import dialogue_store as ds

    rooms = shared.world(tmp_path, activate=False)
    stored = list(ds.iter_rows(tmp_path, "chat"))
    for room in ("1", str(rooms["alpha"]), str(rooms["beta"]), "777", "0"):
        holds = chat_chain.room_holds(tmp_path, room)
        canonical = [entry.seq for entry in chat_chain.room_rows(tmp_path, room)]
        assert canonical and [entry.seq for entry in holds(stored)] == canonical, room


def test_bound_owner_messages_are_the_project_source_refs(tmp_path):
    from ouroboros.project_dialogue import _source_ref_identity, source_refs_for_project

    rooms = shared.world(tmp_path, activate=False)
    facts = mi.membership_facts(tmp_path)
    assert facts.project_chat_ids == {rooms["alpha"], rooms["beta"]}
    for chat in facts.project_chat_ids:
        canonical = {_source_ref_identity(ref) for ref in source_refs_for_project(tmp_path, chat)}
        inventory = {key for key, chats in facts.projects_by_source_key.items() if chat in chats}
        assert inventory == canonical
    assert any(facts.projects_by_source_key.values())


def test_a_binding_naming_its_project_by_a_numeric_string_is_read_alike_by_every_reader(tmp_path):
    """A binding naming its Project by a numeric string (a legacy spelling the store keeps; its writers now store an
    integer): the ordinary read, the room's last position and a task page's selection take the opening it names alike
    (``project_dialogue.lens_bindings``)."""
    from ouroboros import chronicle_task_coverage, dialogue_store
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import create_project
    from tests import _dialogue
    from tests._bindings import save_bindings

    _dialogue.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "numeric-string")
    room = int(project["chat_id"])
    dialogue_store.append(tmp_path, "chat", shared.msg("2026-09-05T00:00:00+00:00", "the work", chat_id=room,
                                                       direction="out", task_id="t-late"))
    opening = shared.msg("2026-09-05T00:01:00+00:00", "Open it again later", client_message_id="late-opening")
    dialogue_store.append(tmp_path, "chat", opening)
    ref, _words = owner_row_source(opening)
    save_bindings(tmp_path, {"bindings": {"t-late": {"task_id": "t-late", "project_id": project["id"],
                                                     "project_chat_id": str(room), "source_ref": ref}}})
    whole = list(chat_chain.iter_room_rows(tmp_path, str(room)))
    assert [row["text"] for _a, row, _p in whole] == ["the work", "Open it again later"]
    assert chat_chain.last_room_position(tmp_path, str(room)) == whole[-1][2]
    found = chronicle_task_coverage.task_rows(tmp_path, str(room), ["t-late"])
    assert [(a["row_sha256"], p) for a, _r, p in found] == [(a["row_sha256"], p) for a, _r, p in whole]
