"""A Project keeps its whole conversation: work speech written elsewhere and the owner's direct Reply.

One row, one address. ``main_notice`` and ``relay_reply`` stay where they were written (Main,
a relay's source room) and are members of their work's Project too; the owner's direct Reply
to a Project message is a member of that Project. Readers find such a row through the dialogue
store's derived appearance index (``room_appearances``), never by walking another room, live,
on reload, around an exact row and in memory. Ordinary conversion still moves a work's own
speech; host refusals stay where they were issued; Presence private contact stays in Main and
is a member of its work's Project, never of a place room.
"""
from __future__ import annotations

import asyncio
import json
import queue
import types

import pytest

from ouroboros import dialogue_store as ds
from ouroboros.chat_chain import format_address, row_address
from ouroboros.tools.control_runtime import _send_user_message
from tests.test_dialogue_addressed_readers import metered
from tests.test_main_notice import host as host_fixture

host = host_fixture  # the real supervisor handler, bus and store


def _project(root, project_id):
    from ouroboros.projects_registry import create_project

    return int(create_project(root, project_id, name=project_id.title())["chat_id"])


def _born_in(root, task_id, chat_id):
    """A root admitted in a Project room: no binding, its own admitted chat is its room."""
    from ouroboros.task_results import write_task_result

    write_task_result(root, task_id, "running", chat_id=chat_id, title=task_id)


def _bound(root, task_id, project_id, chat_id):
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import write_task_result

    write_task_result(root, task_id, "running", chat_id=1, title=task_id)
    bind_task_to_project(root, task_id, project_id, chat_id, origin={"absent": "system"})


def _ctx(root, task_id, chat_id, q=None):
    (root / "logs").mkdir(parents=True, exist_ok=True)
    return types.SimpleNamespace(current_chat_id=chat_id, task_id=task_id, task_metadata={}, event_queue=q,
                                 pending_events=[], drive_root=root, drive_logs=lambda: root / "logs")


def _notice(root, host, task_id, chat_id, text):
    q = queue.Queue()
    assert _send_user_message(_ctx(root, task_id, chat_id, q), text, destination="main").startswith("OK:")
    host.handle(q.get_nowait())
    return next(frame for frame in reversed(host.frames) if frame.get("system_type") == "main_notice")


def _read(root, chat_id, **params):
    from ouroboros.gateway.history import make_chat_history_endpoint

    query = {"chat_id": str(chat_id), **{key: str(value) for key, value in params.items()}}
    response = asyncio.run(make_chat_history_endpoint(root)(types.SimpleNamespace(query_params=query)))
    return response.status_code, json.loads(response.body)


def _texts(root, chat_id):
    return [row.get("text") for row in _read(root, chat_id)[1]["messages"] if row.get("role") in {"assistant", "user"}]


def _room_rows(root, chat_id):
    from ouroboros.chat_chain import room_rows

    return [entry.row.get("text") for entry in room_rows(root, chat_id)]


def _owner(bridge, root, text, reply_to, *, chat_id=1, message_id):
    """The web owner door: the canonical row, its echo and the dispatch it hands over."""
    dispatched = []
    bridge.handle_web_message(text, client_message_id=message_id, chat_id=chat_id,
                              task_metadata={"reply_to": reply_to}, dispatch=lambda *a, **k: dispatched.append(k))
    row = ds.accepted_row(root, chat_id, message_id).row
    return row, dispatched


class TestWorkSpeechWrittenElsewhere:
    def test_a_born_in_project_roots_notice_is_one_message_in_main_and_its_project_everywhere(self, tmp_path, host):
        nova, other = _project(tmp_path, "nova"), _project(tmp_path, "other")
        _born_in(tmp_path, "nova-root", nova)
        frame = _notice(tmp_path, host, "nova-root", nova, "All scheduled series have finished.")
        address = frame["row_address"]
        assert frame["chat_id"] == 1 and frame["also_rooms"] == [nova]
        # Reload: one row, the same address, in both rooms; never in an unrelated Project.
        assert "All scheduled series have finished." in _texts(tmp_path, 1)
        assert "All scheduled series have finished." in _texts(tmp_path, nova)
        assert "All scheduled series have finished." not in _texts(tmp_path, other)
        for chat in (1, nova):
            status, page = _read(tmp_path, chat, around=address)
            assert status == 200 and page["anchor"]["state"] == "found"
            assert address in {row.get("row_address") for row in page["messages"]}
        assert _read(tmp_path, other, around=address)[1]["anchor"]["state"] == "moved"
        # Memory readers: the room's indexed rows and the whole-mind inventory use the same rule.
        assert "All scheduled series have finished." in _room_rows(tmp_path, nova)
        assert "All scheduled series have finished." not in _room_rows(tmp_path, other)
        from ouroboros import memory_inventory as mi
        row = ds.rows_by_identity(tmp_path, 1, frame["ts"])[0].row
        assert mi.rooms_of_row(mi.row_meta(row), mi.membership_facts(tmp_path)) == {"1", str(nova)}

    def test_a_notice_in_main_names_its_works_project_live_and_on_reload_and_never_one_that_cannot_open(
            self, tmp_path, host):
        """Audit 05.11 item 4: a Main notice of a Project's work carries that Project's reference (its id and current
        name, from the one room the row already stands in), live and on reload; a Project being deleted, whose room no
        longer opens, is named by none."""
        from ouroboros.projects_registry import begin_project_deletion, update_project

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        frame = _notice(tmp_path, host, "nova-root", nova, "Nova finished its series.")
        assert (frame.get("project_id"), frame.get("project_name")) == ("nova", "Nova")
        notice = lambda: next(r for r in _read(tmp_path, 1)[1]["messages"] if r.get("text") == "Nova finished its series.")
        update_project(tmp_path, "nova", name="Nova Prime")  # a projection, never a stored copy
        assert (notice().get("project_id"), notice().get("project_name")) == ("nova", "Nova Prime")
        begin_project_deletion(tmp_path, "nova")
        assert "project_id" not in notice() and "project_name" not in notice()

    def test_history_names_a_project_from_the_rows_room_stamp_and_never_re_derives_its_rooms(self, tmp_path, monkeypatch):
        """Review R2 (N1): a history row's Project reference comes from its room stamp; a row written before rooms
        were stamped names none rather than costing a registry parse per row."""
        from ouroboros import room_appearances as ra

        nova = _project(tmp_path, "nova")
        monkeypatch.setattr(ra, "write_facts", lambda *a: pytest.fail("history never re-derives a row's rooms"))
        row = {"type": "main_notice", "chat_id": 1}
        assert ra.frame_project(tmp_path, row) == {}
        assert ra.frame_project(tmp_path, {**row, "room_revisions": {"1": 3, str(nova): 2}}) == {
            "project_id": "nova", "project_name": "Nova"}

    def test_a_relay_answer_returns_to_its_source_and_stays_in_its_works_project(self, tmp_path, host):
        from ouroboros.owner_relay import relay_envelope

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        q = queue.Queue()
        ctx = _ctx(tmp_path, "nova-root", nova, q)
        ctx._open_relays = {"r1": relay_envelope("r1", [], chat_id=1)}
        assert _send_user_message(ctx, "Here is the result you asked for.", reply_to_relay="r1").startswith("OK:")
        host.handle(q.get_nowait())
        frame = next(f for f in host.frames if f.get("system_type") == "relay_reply")
        assert frame["chat_id"] == 1 and frame["also_rooms"] == [nova]
        assert (frame.get("project_id"), frame.get("project_name")) == ("nova", "Nova"), "it carries its work's reference"
        assert "Here is the result you asked for." in _texts(tmp_path, 1)
        assert "Here is the result you asked for." in _texts(tmp_path, nova)

    def test_a_relay_answer_replayed_after_a_restart_is_still_its_works(self, tmp_path, host, monkeypatch):
        """F4's debt names its producer: the relay answer owed before the queue sees it carries its work's
        identity in the durable row itself. A restart that loses the live copy replays, through the outbox, the
        real bus and the supervisor handler, an answer still of its work: it returns to its source room, stands
        in the work's Project and retires the debt."""
        from ouroboros.owner_relay import relay_envelope
        from supervisor import terminal_delivery
        from supervisor.event_observation import ObservedEventQueue

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        lost = queue.Queue()  # the live copy a restart drops before the supervisor consumed it
        ctx = _ctx(tmp_path, "nova-root", nova, lost)
        ctx.task_metadata = {"root_task_id": "nova-root", "parent_task_id": ""}
        ctx._open_relays = {"r1": relay_envelope("r1", [], chat_id=1)}
        assert _send_user_message(ctx, "Here is the result you asked for.", reply_to_relay="r1").startswith("OK:")
        live = lost.get_nowait()
        lineage = ("task_id", "parent_task_id", "root_task_id")
        (owed,) = [row for row in terminal_delivery.pending_deliveries(tmp_path) if row.get("delivery_id") == live["delivery_id"]]
        assert owed["task_id"] == "nova-root" and {key: owed.get(key) for key in lineage} == {key: live[key] for key in lineage}
        monkeypatch.setattr(terminal_delivery, "_REPLAY_MIN_AGE_SEC", 0)
        bus = ObservedEventQueue()
        assert terminal_delivery.replay_pending_deliveries(tmp_path, event_queue=bus) == [live["delivery_id"]]
        host.handle(bus.get_nowait())
        frame = next(f for f in host.frames if f.get("system_type") == "relay_reply")
        assert frame["chat_id"] == 1 and frame.get("also_rooms") == [nova]
        assert "Here is the result you asked for." in _texts(tmp_path, nova)
        assert not [row for row in terminal_delivery.pending_deliveries(tmp_path)
                    if row.get("delivery_id") == live["delivery_id"]]

    def test_ordinary_speech_still_moves_and_host_rows_stay_where_they_were_issued(self, tmp_path, host):
        nova = _project(tmp_path, "nova")
        _bound(tmp_path, "moved-root", "nova", nova)
        q = queue.Queue()
        assert _send_user_message(_ctx(tmp_path, "moved-root", 1, q), "A reply while I work.").startswith("OK:")
        host.handle(q.get_nowait())
        ds.append(tmp_path, "chat", {"ts": "2026-10-28T05:30:00Z", "direction": "system", "chat_id": 1,
                                     "type": "task_not_started", "task_id": "moved-root", "text": "Not started"})
        ds.append(tmp_path, "chat", {"ts": "2026-10-28T05:31:00Z", "direction": "system", "chat_id": 1,
                                     "type": "project_started", "task_id": "moved-root", "text": "Moved to Nova"})
        main, project = _texts(tmp_path, 1), _texts(tmp_path, nova)
        assert "A reply while I work." in project and "A reply while I work." not in main
        for text in ("Not started", "Moved to Nova"):
            assert text not in project
        assert {row.get("text") for row in _read(tmp_path, 1)[1]["messages"]} >= {"Not started", "Moved to Nova"}

    def test_presence_private_contact_is_one_row_in_main_and_its_project_and_never_a_place_room(self, tmp_path, host):
        """It was Main-only before; Main keeps it, its work's internal Project shows the same row, a place never."""
        from ouroboros.projects_registry import RoomResolver, reserved_project_chat_ids
        from ouroboros.room_membership import row_rooms
        from ouroboros.tools.owner_delivery import deliver_owner_event
        from supervisor import message_bus

        nova, place_room = _project(tmp_path, "nova"), 1_234_567  # a place room's id passes the Project range
        _bound(tmp_path, "presence-root", "nova", nova)
        _born_in(tmp_path, "place-root", place_room)
        for task, text in (("presence-root", "A private question."), ("place-root", "A note about a place.")):
            q = queue.Queue()
            deliver_owner_event(_ctx(tmp_path, task, nova, q), {
                "type": "send_message", "chat_id": 1, "text": text, "format": "markdown", "is_progress": False,
                "system_type": "main_notice", "progress_meta": {"presence_contact": {
                    "task_id": task, "binding_id": "place-1", "source_event_id": f"evt-{task}"}}})
            host.handle(q.get_nowait())
        frames = [f for f in host.frames if f.get("system_type") == "main_notice"]
        assert len(frames) == 2  # one live frame each: one notification, one message
        assert frames[0]["also_rooms"] == [nova] and set(frames[0]["room_revisions"]) == {"1", str(nova)}
        assert "also_rooms" not in frames[1] and set(frames[1]["room_revisions"]) == {"1"}
        stored = [row for row in (entry.row for entry in ds.iter_rows(tmp_path, "chat"))
                  if row.get("text") in {"A private question.", "A note about a place."}]
        assert [row["chat_id"] for row in stored] == [1, 1]  # each its one Main address
        projects, rooms = reserved_project_chat_ids(tmp_path), RoomResolver(tmp_path)
        assert [row_rooms(1, row, projects, rooms) for row in stored] == [{1, nova}, {1}]
        assert {"A private question.", "A note about a place."} <= set(_texts(tmp_path, 1))
        assert "A private question." in _texts(tmp_path, nova) and "A private question." in _room_rows(tmp_path, nova)
        assert "A note about a place." not in _texts(tmp_path, nova) + _texts(tmp_path, place_room)
        address, vega = frames[0]["row_address"], _project(tmp_path, "vega")
        for room, anchor in ((1, {"state": "found", "chat_id": 1}), (nova, {"state": "found", "chat_id": nova}),
                             (vega, {"state": "moved", "chat_id": 1})):
            assert {key: value for key, value in _read(tmp_path, room, around=address)[1]["anchor"].items()
                    if key in {"state", "chat_id"}} == anchor  # found where shown; from elsewhere its home is Main, its address
        # The owner's direct Reply to it follows its work, one hop; a Reply to that Reply stays Main's.
        bridge = message_bus.get_bridge()
        reply, dispatched = _owner(bridge, tmp_path, "Research only, no promises.", frames[0]["row_address"],
                                   message_id="owner-private")
        assert reply["reply_to"]["target_home"] == "work" and [call["chat_id"] for call in dispatched] == [1]
        _owner(bridge, tmp_path, "And a second thought.", format_address(row_address(reply)), message_id="owner-hop")
        assert "Research only, no promises." in _texts(tmp_path, nova)
        assert "And a second thought." not in _texts(tmp_path, nova)
        assert {"Research only, no promises.", "And a second thought."} <= set(_texts(tmp_path, 1))


    @pytest.mark.parametrize("admitted", [1, 1_234_567])
    def test_the_done_row_of_place_started_work_stands_in_the_project_it_moved_to(self, tmp_path, admitted):
        """Work a place started (admitted in Main or in its place room) and bound later: the host's Done row, written
        where it was admitted, also stands in that Project, as every root's does; the place's own speech and notices
        stay its room's, and unbound work's Done row joins no Project. History, around and memory read one rule."""
        from ouroboros import memory_inventory as mi
        from ouroboros.chat_chain import room_rows
        from ouroboros.projects_registry import bind_task_to_project
        from ouroboros.task_results import load_task_result, write_task_result
        from ouroboros.terminal_projection import _project_row

        nova = _project(tmp_path, "nova")
        presence = {"presence": {"binding_id": "b1", "event": {"conversation_key": "k", "source_event_id": "e1"}}}
        rows = {}
        for tid in ("bound-root", "unbound-root"):
            write_task_result(tmp_path, tid, "completed", chat_id=admitted, metadata=presence, root_task_id=tid,
                              delegation_role="root", result="Compiled.", title=tid)
            if tid == "bound-root":
                bind_task_to_project(tmp_path, tid, "nova", nova, origin={"absent": "system"})
            rows[tid] = ds.append(tmp_path, "chat", _project_row(tid, load_task_result(tmp_path, tid), {},
                                                                 {"chat_id": admitted}))
        own = {"presence_provenance": {"binding_id": "b1"}, "task_id": "bound-root", "chat_id": admitted}
        rows["place speech"] = ds.append(tmp_path, "chat", {"ts": "2026-10-31T10:00:00Z", "direction": "out",
                                                            "type": "presence_delivery", "text": "Said in the place.", **own})
        rows["place notice"] = ds.append(tmp_path, "chat", {"ts": "2026-10-31T10:01:00Z", "direction": "system",
                                                            "type": "place_notice", "text": "Reply held.", **own})
        facts = mi.membership_facts(tmp_path)
        for name, receipt in rows.items():
            address = format_address(row_address(receipt.row))
            shown = {room for room in {1, admitted, nova}
                     if address in {m.get("row_address") for m in _read(tmp_path, room, n_human=50)[1]["messages"]}}
            expected = ({nova} if name == "bound-root" else set()) | ({admitted} - {1})
            assert shown == expected, (name, shown)
            assert {int(room) for room in mi.rooms_of_row(mi.row_meta(receipt.row), facts)} == expected, name
            if name == "bound-root":
                assert receipt.row["type"] == "task_summary" and receipt.row["text"].startswith("Done.")
                assert _read(tmp_path, nova, around=address)[1]["anchor"]["state"] == "found"
                assert receipt.seq in {entry.seq for entry in room_rows(tmp_path, nova)}


class TestOwnerReplyLink:
    @pytest.fixture
    def room(self, tmp_path, host):
        from supervisor import message_bus

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        notice = _notice(tmp_path, host, "nova-root", nova, "Titan series are done; no new requests.")
        return types.SimpleNamespace(root=tmp_path, nova=nova, notice=notice, host=host,
                                     bridge=message_bus.get_bridge())

    @pytest.mark.parametrize("source", ["work_card", "notice", "handoff", "nested", "legacy_depth_two", "child",
                                        "legacy_grandchild", "detached", "moved_opening"])
    def test_explicit_work_wins_over_the_live_room_reader_and_replay_is_once(self, room, source, monkeypatch):
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import follow_loop_admission, root_intake
        from ouroboros.owner_mailbox import _mailbox_path
        from ouroboros.task_results import write_task_result

        target = "nova-root"
        address = room.notice["row_address"]
        if source == "work_card":
            address = f"task:{target}"
        elif source == "handoff":
            from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL, prepare_terminal_send_event
            from ouroboros.tools.control_runtime import completion_request

            # Simulate the act of a start this turn sent, not a pre-stamped dialogue row. Publish through the
            # terminal event, bus and canonical store used by the owner's actual launcher.
            launcher = _ctx(room.root, "launcher", 1)
            launcher.is_direct_chat = True
            launcher.task_metadata = {"origin_suppressed": True}
            launcher.unconfirmed_routing_acts = [{"action": "promote_chat_to_task", "target": target, "about_work": target}]
            words = "I sent that to the work."
            args = {"action": "finish", "answer": words}
            plain, error = completion_request(launcher, args)
            assert not error and "about_work_task_id" not in plain
            rejected, error = completion_request(launcher, {**args, "about_work": "not-a-work-it-sent"})
            assert error and rejected is None
            selected, error = completion_request(launcher, {**args, "about_work": target})
            assert not error
            event = prepare_terminal_send_event(room.root, {"id": "launcher", "chat_id": 1, "_is_direct_chat": True},
                       words, {"terminal_origin": TERMINAL_ORIGIN_MODEL_FINAL,
                               "about_work_task_id": selected["about_work_task_id"]},
                       {"type": "send_message", "chat_id": 1, "task_id": "launcher", "text": words},
                       presence=False, custody_audit={})
            from supervisor.message_bus import send_with_budget

            send_with_budget(1, words, task_id="launcher", progress_meta=event["progress_meta"])
            write_task_result(room.root, "launcher", "completed", chat_id=1, _is_direct_chat=True)
            address = next(frame["row_address"] for frame in room.host.frames if frame.get("content") == words)
        elif source == "nested":
            earlier, _ = _owner(room.bridge, room.root, "My first reply", address, message_id="earlier")
            address = format_address(row_address(earlier))
        elif source == "legacy_depth_two":
            # Both ancestors were written before work_task_id existed. The second
            # quote is a user row with no task_id; only its canonical link finds the card.
            quote = {"address": f"task:{target}", "kind": "work_card", "task_id": target}
            for depth in range(2):
                saved = ds.append(room.root, "chat", {"ts": f"2026-11-18T22:02:0{depth}Z", "direction": "in",
                                  "source": "web", "chat_id": 1, "client_message_id": f"old-{depth}",
                                  "text": f"Legacy reply {depth}", "reply_to": quote}).row
                address = format_address(row_address(saved))
                quote = {"address": address, "kind": "message", "role": "user"}
        elif source == "moved_opening":
            # This is the same author, still running under its original room, not
            # an about_work handoff to a new task or a saved terminal result.
            target = "moved-opening"
            row = ds.append(room.root, "chat", {"ts": "2026-11-01T10:00:00Z", "direction": "out", "chat_id": 1,
                            "task_id": target, "type": "proactive_message", "text": "I will work on this."}).row
            address = format_address(row_address(row))
            _bound(room.root, target, "nova", room.nova)
        elif source == "detached":
            target = "detached-turn"
            write_task_result(room.root, target, "running", chat_id=1, _is_direct_chat=True,
                              detached_at="2026-11-01T09:59:00Z")
            row = ds.append(room.root, "chat", {"ts": "2026-11-01T10:00:00Z", "direction": "out", "chat_id": 1,
                            "task_id": target, "type": "proactive_message", "text": "An update from the detached turn."}).row
            address = format_address(row_address(row))
        elif source in {"child", "legacy_grandchild"}:
            target, parent = (("exact-child", "nova-root") if source == "child" else ("old-grandchild", "old-child"))
            row = ds.append(room.root, "chat", {"ts": "2026-11-01T10:01:00Z", "direction": "out",
                            "chat_id": 1, "task_id": target, "parent_task_id": parent, "role": "system",
                            "card_row": "timeline", "text": "A milestone from the child."}).row
            address = format_address(row_address(row))
        written, handover = _owner(room.bridge, room.root, "Only for this work", address, message_id="explicit")
        repeat, duplicate = _owner(room.bridge, room.root, "Only for this work", address, message_id="explicit")
        assert repeat == written and not duplicate
        assert written["reply_to"]["work_task_id"] == target
        assert written["reply_to"]["address"] == address
        helper_card = source in {"child", "legacy_grandchild"}
        if helper_card:
            assert written["reply_to"]["role"] == written["reply_to"]["kind"] == "system"
        current = []
        monkeypatch.setattr(router, "_route_main_followup", lambda *args, **kw: current.append(args[2]) or "")
        monkeypatch.setattr(router, "_decision_turn_metadata", lambda _ctx, _chat, _id, metadata, _roots, **_kw: metadata)
        task = {"id": target, "chat_id": 1 if helper_card or source in {"detached", "moved_opening"} else room.nova,
                "root_task_id": "nova-root" if source == "child" else target,
                "delegation_role": "subagent" if helper_card else "root"}
        if helper_card:
            _bound(room.root, "nova-root", "nova", room.nova)
            task["parent_task_id"] = "nova-root"
            if source == "legacy_grandchild":  # older nested rows name only a parent, never their root
                del task["root_task_id"]
                task["parent_task_id"] = "old-child"
                for tid, above in (("old-child", "nova-root"), (target, "old-child")):
                    write_task_result(room.root, tid, "completed", chat_id=1, title=tid, parent_task_id=above,
                                      delegation_role="subagent")
            child, target = task, "nova-root"
            task = {"id": target, "chat_id": room.nova, "delegation_role": "root"}
        else:
            child = None
        turns = []
        running = {target: {"task": task}}
        if child:
            running[child["id"]] = {"task": child}
        context = types.SimpleNamespace(DRIVE_ROOT=room.root, RUNNING=running, PENDING=[],
                                        handle_chat_direct=lambda *args, **kw: turns.append((args, kw)))

        def accept(text, passed):
            router._route_owner_message(room.bridge, context,
                {**passed, "text": text, "origin_message_ref": passed["accepted_source_ref"]})

        recipient = _ctx(room.root, target, task["chat_id"])
        recipient.task_attempt = 1
        with root_intake(room.root, task):
            accept("Only for this work", handover[0])
            assert not current and not turns
            path = _mailbox_path(room.root, target)
            entry = json.loads(path.read_text(encoding="utf-8"))
            assert entry["work_reply"] is True
            assert entry["owner_rows"] == [written]
            if child:
                assert not _mailbox_path(room.root, child["id"]).exists() or all(
                    not row.get("work_reply") for row in map(json.loads, _mailbox_path(room.root, child["id"]).read_text().splitlines()))
            if source == "notice":  # recipient loop → existing outbox → canonical source room
                from ouroboros.loop_round_limits import _drain_incoming_messages
                from ouroboros.owner_relay import held_owner_messages

                transcript, q = [], queue.Queue()
                recipient.event_queue = q
                _drain_incoming_messages(transcript, queue.Queue(), room.root, target, None, set(), recipient)
                assert "Only for this work" in str(transcript)
                owner_address = format_address(row_address(written))
                held = held_owner_messages(recipient)[owner_address]
                assert (held["chat_id"], held["ts"], held["text"]) == (1, written["ts"], "Only for this work")
                assert _send_user_message(recipient, "One answer", reply_to_relay="").startswith("OK:")
                room.host.handle(q.get_nowait())
                answer = next(f for f in room.host.frames if f.get("content") == "One answer")
                assert answer["chat_id"] == 1 and answer["reply_to"]["address"] == owner_address
                assert answer["system_type"] == "relay_reply" and answer["also_rooms"] == [room.nova]
                assert not any(f.get("system_type") == "relay_entry" for f in room.host.frames)
                assert "One answer" in _texts(room.root, 1) and "One answer" in _texts(room.root, room.nova)
                assert "RELAY_RETURN" not in str(recipient._open_relays) and not recipient._open_relays
            # Model's final close, while the dispatcher still lists RUNNING.
            follow_loop_admission(recipient, False)
            _, late = _owner(room.bridge, room.root, "Too late", address, message_id="closed")
            accept("Too late", late[0])
            assert [args[:2] for args, _ in turns] == [(1, "Too late")]
            assert "Too late" not in path.read_text(encoding="utf-8")
        _, ordinary = _owner(room.bridge, room.root, "Now something else", "", message_id="ordinary")
        accept("Now something else", ordinary[0])
        assert current == ["Too late", "Now something else"]

    @pytest.mark.parametrize("source", ["missing_card", "unreadable_work"])
    def test_reply_to_an_unresolved_work_address_answers_in_the_source_room(self, room, source, monkeypatch):
        from ouroboros import server_owner_routing as router, task_results

        address = "task:missing-work"
        if source == "unreadable_work":
            task_results.write_task_result(room.root, "bad-work", "running", chat_id=1)
            original = ds.append(room.root, "chat", {"ts": "2026-11-18T22:00:00Z", "chat_id": 1,
                                "direction": "out", "text": "Exact quote, unknown work", "task_id": "bad-work"}).row
            address = format_address(row_address(original))
            original_reader = task_results.load_task_result

            def read(root, task, *args, **kwargs):
                if task == "bad-work" and kwargs.get("strict"):
                    raise ValueError("Unreadable task authority")
                return original_reader(root, task, *args, **kwargs)

            monkeypatch.setattr(task_results, "load_task_result", read)
        first, admitted = _owner(room.bridge, room.root, "First reply", address, message_id="first-refused")
        nested, branch = _owner(room.bridge, room.root, "Following up", format_address(row_address(first)),
                                message_id="second-refused")
        assert "unresolved" not in nested["reply_to"] and nested["reply_to"]["snippet"] == "First reply"
        if source == "unreadable_work":
            # A failed authority read proves neither work nor its absence: the exact quote is kept, no work key is
            # stamped, and the room's current reader takes the Reply.
            assert first["reply_to"]["snippet"] == "Exact quote, unknown work"
            for saved in (first, nested):
                assert "work_task_id" not in saved["reply_to"] and "ordinary" not in saved["reply_to"], saved["reply_to"]
            return
        assert first["reply_to"]["work_task_id"] == nested["reply_to"]["work_task_id"] == ""
        turns = []
        ctx = types.SimpleNamespace(DRIVE_ROOT=room.root, RUNNING={}, PENDING=[],
                                    handle_chat_direct=lambda *a, **k: turns.append((a, k)))
        for words, packet in [("First reply", admitted[0]), ("Following up", branch[0])]:
            router._route_owner_message(room.bridge, ctx, {**packet, "text": words,
                                                           "origin_message_ref": packet["accepted_source_ref"]})
        assert [args[:2] for args, _ in turns] == [(1, "First reply"), (1, "Following up")]
        assert all(k["task_metadata"]["routing_contract"]["work_reply"]["state"] == "unresolved" for _, k in turns)

    @staticmethod
    def _nova_observer(room, tid):
        """A different work admitted to Nova and one live helper in its own tree."""
        from ouroboros.task_results import write_task_result

        place = {"chat_id": room.nova, "project_id": "nova"}
        write_task_result(room.root, tid, "running", title=tid, **place)
        write_task_result(room.root, f"{tid}-helper", "running", root_task_id=tid, parent_task_id=tid,
                          delegation_role="subagent", **place)
        return {"id": tid, **place}

    @pytest.mark.parametrize("state", ["sleeping", "paused", "unknown_write", "torn_earlier_row"])
    def test_work_reply_delivery_boundary(self, room, state, monkeypatch):
        from ouroboros import server_owner_routing as router, utils
        from ouroboros.conversation_lease import root_intake
        from ouroboros.loop_round_limits import _drain_incoming_messages
        from ouroboros.model_sleep import wake_reason
        from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT, OwnerMailboxPeek, _mailbox_path

        task = {"id": "nova-root", "chat_id": room.nova, "project_id": "nova"}
        if state == "sleeping":
            task["_budget_pause"] = {"reason": "sleep", "sleep": {"senders": ["someone-else"]}}
        if state == "paused":
            task["_owner_hold"] = True
        peer = self._nova_observer(room, "watching")
        other = _project(room.root, "other")
        _born_in(room.root, "unrelated", other)
        running = {peer["id"]: {"task": peer},
                   "unrelated": {"task": {"id": "unrelated", "chat_id": other, "project_id": "other"}}}
        running_states = {"unknown_write", "torn_earlier_row"}
        if state in running_states:
            running[task["id"]] = {"task": task}
        turns = []
        ctx = types.SimpleNamespace(DRIVE_ROOT=room.root, RUNNING=running,
                                    PENDING=[task] if state not in running_states else [],
                                    handle_chat_direct=lambda *a, **k: turns.append((a, k)))
        row, admitted = _owner(room.bridge, room.root, "Update the priority?", room.notice["row_address"],
                               message_id="work-input")
        packet = {**admitted[0], "text": row["text"], "origin_message_ref": admitted[0]["accepted_source_ref"]}
        if state == "unknown_write":
            append = utils.append_jsonl

            def lost_receipt(path, *args, **kwargs):
                written = append(path, *args, **kwargs)
                return False if path == _mailbox_path(room.root, task["id"]) else written

            monkeypatch.setattr(utils, "append_jsonl", lost_receipt)
        torn = b'{"kind": "relay_entry", "msg_id": "relay:an-earlier-append", "text": "\xd0'
        if state in running_states:  # a direct Reply never uses the ordinary room message's carriage
            monkeypatch.setattr("ouroboros.owner_relay.carry_row_at_receipt",
                                lambda *_a, **_k: pytest.fail("a direct Reply cannot also be an ordinary room delivery"))
        if state == "torn_earlier_row":  # an earlier append to this work tore mid-character
            _mailbox_path(room.root, task["id"]).parent.mkdir(parents=True, exist_ok=True)
            _mailbox_path(room.root, task["id"]).write_bytes(torn)
        with root_intake(room.root, task):
            router._route_owner_message(room.bridge, ctx, packet)
        target, watcher = (_ctx(room.root, tid, room.nova) for tid in (task["id"], peer["id"]))
        target.task_attempt = watcher.task_attempt = 1
        target_mail = _mailbox_path(room.root, target.task_id)
        if state == "torn_earlier_row":
            raw = target_mail.read_bytes()
            assert raw.startswith(torn + b"\n"), "the torn bytes stay as they landed"
            raw = raw[len(torn) + 1:]
        else:
            raw = target_mail.read_bytes()
        assert len(raw.decode("utf-8").splitlines()) == 1
        assert not _mailbox_path(room.root, "unrelated").exists()
        if state == "paused":
            assert len(turns) == 1 and turns[0][0][0] == 1
            assert turns[0][1]["task_metadata"]["routing_contract"]["work_reply"]["state"] == "paused"
            assert task["_owner_hold"] and ctx.PENDING == [task]
            assert not OwnerMailboxPeek(waking_only=True).pending(room.root, target.task_id, set(), 1)
            transcript = []  # delivery only when the held work later runs its ordinary drain
            _drain_incoming_messages(transcript, queue.Queue(), room.root, target.task_id, None, set(), target)
            assert "the source room handles the answer; context only" in str(transcript)
            assert not target._open_relays
        elif state == "sleeping":
            assert not turns and ctx.PENDING == [task]  # intake does not grant Resume itself
            assert wake_reason(target, task["_budget_pause"]["sleep"]) == "owner_text"
        elif state == "torn_earlier_row":
            assert not turns, "an earlier torn row never sends the exact Reply to Main"
            assert json.loads(raw)["work_reply"] is True
            assert any(f.get("status") == "delivered" and f.get("action") == "mailbox_delivery" for f in room.host.frames)
        else:
            assert not turns  # the append landed, but the sender couldn't know; never answer via a second author
            assert any(f.get("status") == "unconfirmed" and f.get("action") == "mailbox_delivery"
                       and {"project_id", "project_chat_id"}.isdisjoint(f) for f in room.host.frames)
        (heard,) = map(json.loads, _mailbox_path(room.root, watcher.task_id).read_text(encoding="utf-8").splitlines())
        assert heard["owner_rows"] == [row] and row["text"] == "Update the priority?"
        assert heard["host_carried"]["context_only"] is True and not heard.get("work_reply")
        assert not OwnerMailboxPeek(waking_only=True).pending(room.root, watcher.task_id, set(), 1)
        assert not wake_reason(watcher, {"any_mail": True})
        child = _mailbox_path(room.root, "watching-helper")
        if state in {"sleeping", "torn_earlier_row"}:  # confirmed delivery, visible in Nova
            assert heard["host_carried"][PROJECT_REPLY_CONTEXT] is True
            (carried,) = map(json.loads, child.read_text(encoding="utf-8").splitlines())
            assert carried["owner_rows"] == [row] and carried["host_carried"] == {"went_to": task["id"]}
            assert not carried.get("work_reply")
        else:  # fallback in Main or an unconfirmed write
            assert PROJECT_REPLY_CONTEXT not in heard["host_carried"] and not child.exists()

    @pytest.mark.parametrize("landed", [True, False], ids=["append_landed", "append_lost"])
    def test_an_unconfirmed_addressed_write_is_only_context_elsewhere_and_a_replay_adds_nothing(
            self, room, landed, monkeypatch):
        """The write to the addressed work began without a receipt: it stays that work's alone to answer (no retry, no
        other turn). Other running readers hear the words as context that says the delivery is unconfirmed; its helper,
        a held, sleeping or unrelated work hear nothing, and the same client id handed in again changes nothing."""
        from ouroboros import owner_words, store_bindings, utils
        from ouroboros import server_owner_routing as router
        from ouroboros.chat_references import visible_source_reply
        from ouroboros.conversation_lease import root_intake
        from ouroboros.loop_round_limits import _drain_incoming_messages
        from ouroboros.model_sleep import wake_reason
        from ouroboros.owner_mailbox import OwnerMailboxPeek, _mailbox_path
        from ouroboros.owner_relay import held_owner_messages
        from ouroboros.task_results import write_task_result
        from supervisor import message_bus

        other = _project(room.root, "other")
        running = {tid: {"id": tid, "chat_id": room.nova, "project_id": "nova"}
                   for tid in ("nova-root", "peer", "held")}
        running["main-peer"] = {"id": "main-peer", "chat_id": 1}
        running["far"] = {"id": "far", "chat_id": other, "project_id": "other"}
        running["chat-only"] = {"id": "chat-only", "chat_id": room.nova}  # same number, no Project admission
        running["held"]["_owner_hold"] = True
        for tid, parent in (("helper", "nova-root"), ("peer-helper", "peer"), ("main-helper", "main-peer")):
            running[tid] = {**running[parent], "id": tid, "root_task_id": parent,
                            "parent_task_id": parent, "delegation_role": "subagent"}
        asleep = {"id": "asleep", "chat_id": room.nova, "project_id": "nova",
                  "_budget_pause": {"reason": "sleep", "sleep": {"sleep_id": "s"}}}
        for task in (*running.values(), asleep):
            title = "Compare sets" if task["id"] == "nova-root" else task["id"]
            write_task_result(room.root, task["id"], "running", chat_id=task["chat_id"], title=title,
                              **{k: v for k, v in task.items() if k in ("project_id", "root_task_id", "parent_task_id",
                                                                        "delegation_role")})
        turns = []
        ctx = types.SimpleNamespace(DRIVE_ROOT=room.root, PENDING=[asleep],
                                    RUNNING={tid: {"task": task} for tid, task in running.items()},
                                    handle_chat_direct=lambda *a, **k: turns.append((a, k)))
        row, admitted = _owner(room.bridge, room.root, "Use the smaller set.", room.notice["row_address"],
                               message_id="work-input")
        target_mail, append, attempts = _mailbox_path(room.root, "nova-root"), utils.append_jsonl, []

        def no_receipt(path, *args, **kwargs):
            if path != target_mail:
                return append(path, *args, **kwargs)
            attempts.append(path)
            if landed:
                append(path, *args, **kwargs)
            return False

        monkeypatch.setattr(utils, "append_jsonl", no_receipt)
        with root_intake(room.root, running["nova-root"]), monkeypatch.context() as routing:
            routing.setattr(store_bindings, "projection", lambda *_a, **_k: pytest.fail("Reply read all bindings"))
            router._route_owner_message(room.bridge, ctx, {**admitted[0], "text": row["text"],
                                                           "origin_message_ref": admitted[0]["accepted_source_ref"]})

        def mailboxes():
            return {tid: path.read_bytes() for tid in (*running, "asleep")
                    if (path := _mailbox_path(room.root, tid)).exists()}

        written = mailboxes()
        assert set(written) == {"peer", "main-peer"} | ({"nova-root"} if landed else set()), written
        assert not turns and len(attempts) == 1, "no second responder and no retried write"
        [ack] = [f for f in room.host.frames if f.get("action") == "mailbox_delivery"]
        assert (ack["target"], ack["status"], ack["routing_notice_carrier"]) == ("nova-root", "unconfirmed", "routing_ack")
        assert (ack["target_titles"], ack["target_label"]) == (["Compare sets"], "Nova › Compare sets")
        assert {"project_id", "project_chat_id"}.isdisjoint(ack)
        assert ack["reply_to"]["address"] == format_address(row_address(row))
        assert visible_source_reply(room.root, None, room.nova, row=row) == ack["reply_to"]
        assert visible_source_reply(room.root, None, other, row=row) == {}
        assert visible_source_reply(room.root, None, 1, row=row, display_row={"task_id": "far"}) == {}
        if landed:
            (addressed,) = map(json.loads, written["nova-root"].splitlines())
            assert addressed["work_reply"] is True and "host_carried" not in addressed
        for tid in ("peer", "main-peer"):
            (heard,) = map(json.loads, written[tid].splitlines())
            assert "work_reply" not in heard and heard["owner_rows"] == [row]
            assert heard["host_carried"] == {"went_to": "nova-root", "context_only": True,
                                             "delivery_unconfirmed": True}
            assert not OwnerMailboxPeek(waking_only=True).pending(room.root, tid, set(), 1)
            sleeper = _ctx(room.root, tid, running[tid]["chat_id"])
            sleeper.task_attempt = 1
            assert not wake_reason(sleeper, {"any_mail": True})

        repeat, handed_over = _owner(room.bridge, room.root, "Use the smaller set.", room.notice["row_address"],
                                     message_id="work-input")
        assert repeat == row and not handed_over, "the same client id hands the router nothing again"
        assert message_bus.recover_pending_dispatches(room.bridge, room.root) == 0, "nothing is still owed"
        assert mailboxes() == written and len(attempts) == 1 and not turns

        observer, transcript = _ctx(room.root, "peer", room.nova), []
        observer.task_attempt = 1
        _drain_incoming_messages(transcript, queue.Queue(), room.root, "peer", None, set(), observer)
        assert "Use the smaller set." in str(transcript)
        assert "carried to this work by the host (delivery to nova-root unconfirmed; context only)" in str(transcript)
        assert "went to nova-root" not in str(transcript) and "send_user_message" not in str(transcript)
        assert not getattr(observer, "_open_relays", None), "an observer owes no answer"
        held = held_owner_messages(observer)
        assert [row_["carried"]["delivery_unconfirmed"] for row_ in held.values()] == [True]
        carriers = {item["carrier"] for item in owner_words._held_words(held, room.root, "peer")}
        assert carriers == {"went to nova-root (unconfirmed)"}, "a later rendering claims no receipt either"

    def test_two_replies_keep_exact_return_sources_and_deliver_the_attached_bytes(self, room, monkeypatch):
        from ouroboros import server_owner_routing as router
        from ouroboros.chat_uploads import store_upload
        from ouroboros.conversation_lease import root_intake
        from ouroboros.gateway import ws
        from ouroboros.loop_round_limits import _drain_incoming_messages
        from ouroboros.owner_relay import held_owner_messages

        tid = "nova-root"
        task = {"id": tid, "chat_id": room.nova}
        host = types.SimpleNamespace(DRIVE_ROOT=room.root, RUNNING={tid: {"task": task}}, PENDING=[],
                                     handle_chat_direct=lambda *a, **k: pytest.fail("duplicate author"))
        refs = {}
        with root_intake(room.root, task):
            for chat, cmid, body in [(1, "cm-1", "Read this attached note"), (room.nova, "cm-2", "And the priority?")]:
                if chat == 1:
                    data = b"synthetic owner attachment\n"
                    monkeypatch.setattr("ouroboros.config.DATA_DIR", room.root)
                    path, ref = store_upload(data, "priority.txt", data_dir=room.root, pending=True)
                    uploads = [{"filename": path.name, "display_name": ref["name"], "mime": ref["mime"]}]
                    ws._accept_with_attachments(room.bridge, body, {"chat_id": chat, "client_message_id": cmid,
                        "task_metadata": {"reply_to": f"task:{tid}"}}, uploads)
                    packet = room.bridge._inbox.get_nowait()
                    row = packet["accepted_source_row"]
                else:
                    row, handed = _owner(room.bridge, room.root, body, f"task:{tid}", chat_id=chat, message_id=cmid)
                    packet = handed[0]
                refs[cmid] = format_address(row_address(row))
                router._route_owner_message(room.bridge, host, {**packet, "text": body,
                        "chat_id": chat, "origin_message_ref": packet["accepted_source_ref"]})
        recipient, transcript = _ctx(room.root, tid, room.nova, queue.Queue()), []
        _drain_incoming_messages(transcript, queue.Queue(), room.root, tid, None, set(), recipient)
        held = held_owner_messages(recipient)
        assert held[refs["cm-1"]]["attachments"][0]["sha256"] == ref["sha256"]
        assert str(transcript).count("synthetic owner attachment") <= 1  # never joins the text as the owner's words
        staged = list((room.root / "task_results" / "artifacts" / tid / "attachments").glob("*priority.txt"))
        assert len(staged) == 1 and staged[0].read_bytes() == data
        opened = {r["source"]["client_message_id"]: key for key, r in recipient._open_relays.items()}
        assert set(opened) == {"cm-1", "cm-2"}
        assert "RELAY_RETURN_UNRESOLVED" in _send_user_message(recipient, "Ambiguous", reply_to_relay="")
        for cmid, chat in [("cm-2", room.nova), ("cm-1", 1)]:
            words = f"Answer to {cmid}"
            assert _send_user_message(recipient, words, reply_to_relay=opened[cmid]).startswith("OK:")
            room.host.handle(recipient.event_queue.get_nowait())
            row = next(f for f in room.host.frames if f.get("content") == words)
            assert row["chat_id"] == chat and row["reply_to"]["address"] == refs[cmid]
        assert not recipient._open_relays

    def test_a_work_reply_keeps_one_canonical_row_and_targets_the_work(self, room):
        row, dispatched = _owner(room.bridge, room.root, "Why is this not in Nova?", room.notice["row_address"],
                                 message_id="owner-1")
        echo = next(f for f in room.host.frames if f.get("client_message_id") == "owner-1" and f.get("role") == "user")
        assert echo["chat_id"] == 1 and echo["also_rooms"] == [room.nova]
        assert row["reply_to"]["target_home"] == "work" and row["reply_to"]["task_id"] == "nova-root"
        assert row["reply_to"]["work_task_id"] == "nova-root"
        # Shown in both rooms at its one Main address; ingress still hands over the original room.
        assert "Why is this not in Nova?" in _texts(room.root, 1)
        assert "Why is this not in Nova?" in _texts(room.root, room.nova)
        address = format_address(row_address(row))
        assert _read(room.root, room.nova, around=address)[1]["anchor"]["state"] == "found"
        assert [call["chat_id"] for call in dispatched] == [1]
        from ouroboros.owner_mailbox import _mailbox_path
        assert not _mailbox_path(room.root, "nova-root").exists()  # appearance is not a tell, wake or Resume

    def test_every_work_reply_past_a_probe_page_stands_in_the_projects_reads_and_its_end(self, room):
        """A Reply to bound work is indexed under its room and its task, two keys the Project probes. A probe page counts
        coordinates, never index entries, so past a page of such Replies the whole read, a period and the room's last
        position hold every one."""
        from ouroboros.chat_chain import iter_room_rows, last_room_position

        _bound(room.root, "nova-root", "nova", room.nova)
        rows = [_owner(room.bridge, room.root, f"Reply {index}", room.notice["row_address"],
                       message_id=f"owner-{index}")[0] for index in range(101)]
        seq = ds.accepted_row(room.root, 1, "owner-100").seq
        with ds.transaction(room.root, write=False) as conn:
            keys = {record["key"] for record in conn.execute(
                "SELECT key FROM room_appearances WHERE stream='chat' AND seq=?", (seq,))}
        assert keys == {f"room:{room.nova}", "task:nova-root"}  # each Reply is two entries of the index
        replies = {row["text"] for row in rows}
        for period in (None, {"from": rows[0]["ts"], "to": rows[-1]["ts"]}):
            read = {row["text"] for _address, row, _pos in iter_room_rows(room.root, str(room.nova), period=period)}
            assert replies <= read, (period, sorted(replies - read))
        end = max(pos for _address, _row, pos in iter_room_rows(room.root, str(room.nova)))
        assert last_room_position(room.root, str(room.nova)) == end

    @pytest.mark.parametrize("kind", ["proactive_message", "main_notice"])
    def test_unrelated_main_speech_stays_in_main_and_an_addressed_reply_chain_keeps_the_work(self, room, kind):
        # A Main direct turn's ordinary proactive words: not a work address.
        from ouroboros.task_results import write_task_result

        write_task_result(room.root, "main-turn", "completed", chat_id=1, _is_direct_chat=True)
        ds.append(room.root, "chat", {"ts": "2026-10-28T06:00:00Z", "direction": "out", "chat_id": 1,
                                      "type": kind, "task_id": "main-turn", "text": "A Main answer."})
        main_answer = format_address(row_address(ds.rows_by_identity(room.root, 1, "2026-10-28T06:00:00Z")[0].row))
        ordinary, _ = _owner(room.bridge, room.root, "About the Main answer.", main_answer, message_id="owner-2")
        assert "work_task_id" not in ordinary["reply_to"]
        first, _ = _owner(room.bridge, room.root, "About the notice.", room.notice["row_address"], message_id="owner-3")
        # The immediate quote stays the owner's row; its work address is inherited separately.
        nested, _ = _owner(room.bridge, room.root, "And about my own reply.", format_address(row_address(first)),
                           message_id="owner-4")
        assert nested["reply_to"]["role"] == "user" and nested["reply_to"]["work_task_id"] == "nova-root"
        project = _texts(room.root, room.nova)
        assert "About the notice." in project
        assert "About the Main answer." not in project and project.count("And about my own reply.") == 1
        assert {"About the Main answer.", "And about my own reply."} <= set(_texts(room.root, 1))

    def test_an_ordinary_reply_chain_is_never_walked_and_never_stamps_a_work_address(self, room, monkeypatch):
        """Each accepted ordinary Reply carries the host's own verdict (no `work_task_id` for the router), so a link
        of a new chain costs the one read of its source however long the chain; a confirmed work chain keeps its
        work at every depth."""
        from ouroboros import chat_references
        from ouroboros.task_results import write_task_result

        write_task_result(room.root, "main-turn", "completed", chat_id=1, _is_direct_chat=True)
        ds.append(room.root, "chat", {"ts": "2026-10-28T06:10:00Z", "direction": "out", "chat_id": 1,
                                      "type": "proactive_message", "task_id": "main-turn", "text": "A Main answer."})
        reads = []
        real = chat_references.resolve_history_row
        monkeypatch.setattr(chat_references, "resolve_history_row", lambda root, address: reads.append(address) or real(root, address))
        for start, label in [(format_address(row_address(ds.rows_by_identity(room.root, 1, "2026-10-28T06:10:00Z")[0].row)),
                              "ordinary"), (room.notice["row_address"], "work")]:
            target = start
            for depth in range(22):
                reads.clear()
                row, _ = _owner(room.bridge, room.root, f"{label} {depth}", target, message_id=f"{label}-{depth}")
                target = format_address(row_address(row))
                assert reads == [reads[0]] if reads else True, (label, depth, reads)  # the source itself, nothing behind it
                if label == "ordinary":
                    assert "work_task_id" not in row["reply_to"] and row["reply_to"]["ordinary"] is True, depth
                    assert not row["reply_to"].get("unresolved"), depth
                else:
                    assert row["reply_to"]["work_task_id"] == "nova-root", depth

    def test_an_unreadable_task_of_an_ordinary_turn_row_proves_no_work(self, room, monkeypatch):
        """A failed task or binding read is no proof of work or of its absence: the Reply keeps no work key at all."""
        from ouroboros import projects_registry
        from ouroboros.store import StoreError
        from ouroboros.task_results import write_task_result

        write_task_result(room.root, "main-turn", "completed", chat_id=1, _is_direct_chat=True)
        ds.append(room.root, "chat", {"ts": "2026-10-28T06:10:00Z", "direction": "out", "chat_id": 1,
                                      "type": "proactive_message", "task_id": "main-turn", "text": "A Main answer."})
        target = format_address(row_address(ds.rows_by_identity(room.root, 1, "2026-10-28T06:10:00Z")[0].row))

        def unreadable(*args, **kwargs):
            raise StoreError("binding unreadable")
        monkeypatch.setattr(projects_registry, "project_binding_for_task", unreadable)
        row, _ = _owner(room.bridge, room.root, "About the Main answer.", target, message_id="owner-unreadable")
        assert row["reply_to"]["address"] == target
        assert "work_task_id" not in row["reply_to"] and "ordinary" not in row["reply_to"], row["reply_to"]

    @pytest.mark.parametrize("old_quote", ["card", "notice"])
    def test_a_branch_from_a_saved_web_reply_without_work_stamp_keeps_its_exact_target(self, room, old_quote):
        quote = ({"address": "task:nova-root", "kind": "work_card", "task_id": "nova-root"}
                 if old_quote == "card" else {"address": room.notice["row_address"], "kind": "message", "task_id": "nova-root"})
        previous = ds.append(room.root, "chat", {"ts": "2026-11-18T22:01:00Z", "direction": "in", "source": "web",
                             "chat_id": 1, "client_message_id": "legacy-owner", "text": "Earlier reply", "reply_to": quote}).row
        row, _ = _owner(room.bridge, room.root, "Still about Nova", format_address(row_address(previous)),
                        message_id="owner-legacy-branch")
        assert row["reply_to"]["work_task_id"] == "nova-root" and row["reply_to"]["snippet"] == "Earlier reply"

    def test_web_reply_to_private_words_never_uses_the_transport_number_as_a_project(self, room):
        from ouroboros.room_appearances import write_facts

        chat = room.nova
        source = ds.append(room.root, "chat", {"ts": "2026-10-28T06:04:00Z", "direction": "in", "chat_id": chat,
                           "source": "skill:telegram", "client_message_id": f"tg:123:{chat}:5", "text": "A new path"}).row
        row, _ = _owner(room.bridge, room.root, "Follow this path.", format_address(row_address(source)),
                        message_id="web-to-private")
        assert row["reply_to"]["target_home"] == "none"
        assert "Follow this path." in _texts(room.root, 1)
        assert "Follow this path." not in _texts(room.root, chat)
        for legacy in ({"target_home": "room"}, {}):
            ref = dict(row["reply_to"])
            del ref["target_home"]
            assert write_facts(room.root, {**row, "reply_to": {**ref, **legacy}}) == ([], [])

    def test_a_reply_to_an_owner_row_written_in_the_project_is_in_that_project(self, room):
        ds.append(room.root, "chat", {"ts": "2026-10-28T06:05:00Z", "direction": "in", "chat_id": room.nova,
                                      "client_message_id": "p-own", "text": "Project note from me."})
        target = format_address(row_address(ds.rows_by_identity(room.root, room.nova, "2026-10-28T06:05:00Z")[0].row))
        row, _ = _owner(room.bridge, room.root, "Following up from Main.", target, message_id="owner-5")
        assert row["reply_to"]["target_home"] == "room" and row["reply_to"]["room_verified"] is True
        assert "Following up from Main." in _texts(room.root, room.nova)

    def test_a_verified_room_survives_text_revision_in_history_and_memory(self, tmp_path):
        from ouroboros.chat_references import reference_from_row, resolve_reply
        from ouroboros.gateway.reference_contracts import ChatReplyReference
        from ouroboros.memory_inventory import row_meta
        from ouroboros.projects_registry import RoomResolver, create_project
        from ouroboros.room_membership import TARGET_ABSENT, TARGET_ROOM, reply_target, row_rooms

        chat = create_project(tmp_path, "garden")["chat_id"]
        original = ds.append(tmp_path, "chat", {"direction": "in", "source": "web", "chat_id": chat,
                              "ts": "2026-10-28T06:05:00Z", "text": "Flowers", "client_message_id": "g"})
        current = reference_from_row(original.row, tmp_path)
        older = {k: v for k, v in current.items() if k != "room_verified"}
        for revised in (False, True):
            if revised:
                ds.revise_text(tmp_path, "chat", original.seq, "Sunflowers")
            assert bool(resolve_reply(tmp_path, current["address"]).get("unresolved")) == revised
            for ref in (older, current):
                reply = {"chat_id": 1, "direction": "in", "source": "web", "reply_to": ref}
                visible = not revised or ref is current
                for form in (reply, row_meta(reply)):
                    rooms = RoomResolver(tmp_path, indexed=True)
                    assert reply_target(rooms, form["reply_to"])[0] == (TARGET_ROOM if visible else TARGET_ABSENT)
                    assert row_rooms(1, form, {chat}, rooms) == ({1, chat} if visible else {1})
        assert "room_verified" in ChatReplyReference.__optional_keys__

    def test_a_reply_to_main_work_moved_later_follows_the_binding(self, room):
        ds.append(room.root, "chat", {"ts": "2026-10-28T06:10:00Z", "direction": "out", "chat_id": 1,
                                      "task_id": "later", "text": "Draft plan in Main."})
        from ouroboros.task_results import write_task_result
        write_task_result(room.root, "later", "running", chat_id=1, title="later")
        target = format_address(row_address(ds.rows_by_identity(room.root, 1, "2026-10-28T06:10:00Z")[0].row))
        _owner(room.bridge, room.root, "Please widen the plan.", target, message_id="owner-6")
        assert "Please widen the plan." not in _texts(room.root, room.nova)
        from ouroboros.projects_registry import bind_task_to_project
        bind_task_to_project(room.root, "later", "nova", room.nova, origin={"absent": "system"})
        assert {"Draft plan in Main.", "Please widen the plan."} <= set(_texts(room.root, room.nova))

    @pytest.mark.parametrize("producer", ["before-result", "foreground", "detached"])
    def test_a_direct_letters_reply_keeps_local_addressing_and_follows_a_later_binding(
            self, room, monkeypatch, producer):
        from ouroboros import peer_letter_reply, work_reply
        from ouroboros.conversation_lease import open_author_intake
        from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
        from ouroboros.projects_registry import bind_task_to_project
        from ouroboros.task_results import write_task_result
        from tests._peer_letter_reply import _row, _selection

        card = _row(room.root, state="done", reply="given", answer="Exact peer words.", to="Sample Peer")
        task_id = card["task_id"]
        facts = {"chat_id": 1, "_is_direct_chat": True, "root_task_id": task_id, "delegation_role": "root",
                 "metadata": {"origin_suppressed": True}}  # the owner door's stamp on every turn it opens
        if producer == "detached":
            facts["detached_at"] = "2026-12-21T10:11:13Z"
        if producer != "before-result":
            write_task_result(room.root, task_id, "running", **facts)
        queued = []
        monkeypatch.setattr(room.bridge, "enqueue_local_message", lambda _text, **payload: queued.append(payload))
        words = "Follow up on that exact reply."
        room.bridge.handle_web_message(words, client_message_id="letter-reply", task_metadata=_selection(card, "answer"))
        row = ds.accepted_row(room.root, 1, "letter-reply").row
        ref = row["reply_to"]
        assert ref["target_home"] == "work" and ref["author_label"] == "Sample Peer"
        if producer == "detached":
            assert ref["work_task_id"] == task_id and "ordinary" not in ref
            (room.root / "memory" / "owner_mailbox").mkdir(parents=True, exist_ok=True)
            assert open_author_intake(room.root, task_id, f"work:{task_id}", attempt=1)
            ctx = types.SimpleNamespace(DRIVE_ROOT=room.root, PENDING=[],
                RUNNING={task_id: {"task": {"id": task_id, **facts}, "attempt": 1}})
            [incoming] = queued
            delivery = work_reply.route_work_reply(ctx, incoming["task_metadata"]["reply_reference"],
                                                   incoming["accepted_source_ref"], row)
            assert (delivery.outcome, delivery.target, delivery.room) == ("delivered", task_id, 1)
            [mail] = iter_mail_records(_mailbox_path(room.root, task_id))
            [heard] = mail["owner_rows"]
            source = peer_letter_reply.captured(heard["_owner_reply_target"])
            assert (heard["text"], source["author"], source["words"]) == (words, "Sample Peer", "Exact peer words.")
        else:
            assert ref["ordinary"] is True and "work_task_id" not in ref
        assert words not in _texts(room.root, room.nova)
        if producer == "before-result":
            write_task_result(room.root, task_id, "running", **facts)
        bind_task_to_project(room.root, task_id, "nova", room.nova, origin={"absent": "system"})
        address = format_address(row_address(row))
        for chat_id in (1, room.nova):
            status, page = _read(room.root, chat_id, around=address)
            assert status == 200 and page["anchor"]["state"] == "found"
            [found] = [item for item in page["messages"] if item.get("row_address") == address]
            assert found["text"] == words and found["reply_to"]["address"] == ref["address"]

    @staticmethod
    def _sleeps(room, tid, state="paused", **sleep):
        """The pause a turn saves before its loop leaves for a cold sleep; a detach is one with its own intent."""
        from ouroboros.budget_pause import RAIL_MODEL_SLEEP, set_budget_pause

        return set_budget_pause(room.root, tid, {
            "pause_id": "p-sleep", "state": state, "task_attempt": 1, "reason": "sleep", "rail": RAIL_MODEL_SLEEP,
            "scope": "root", "root_task_id": tid, "paused_at": 1.0, "source_ref": "src-sleep", "physical_calls": 1,
            "sleep": {"sleep_id": "s", "until": "2099-01-01T00:00:00Z", **sleep}})

    @classmethod
    def _letter_author(cls, room, standing, **own):
        """A direct Main author with an answered letter, as the host keeps it: its saved record and pause, its queue or
        RUNNING row, the router's view. ``waking``: its sleep's grant awaits a worker; ``woken``: back on its lane.
        ``own``: the facts of a turn other than the one my human opened in Main."""
        from ouroboros.budget_pause import exact_pause_marker
        from ouroboros.consciousness_wake import wake_task_metadata
        from ouroboros.task_carrier import LANE_CONVERSATION
        from ouroboros.task_results import write_task_result
        from tests._peer_letter_reply import _row

        (room.root / "memory" / "owner_mailbox").mkdir(parents=True, exist_ok=True)
        card = _row(room.root, roles={"chat_id": own.get("chat_id", 1)}, state="done", reply="given",
                    answer="Exact peer words.", to="Sample Peer")
        tid, carrier = card["task_id"], {"kind": "direct", "lane": LANE_CONVERSATION}
        metadata = wake_task_metadata("act", "heartbeat") if standing == "own-clock" else {"origin_suppressed": True}
        facts = {"chat_id": 1, "_is_direct_chat": True, "root_task_id": tid, "delegation_role": "root",
                 "metadata": metadata, **own}
        write_task_result(room.root, tid, "running", execution_owner=carrier, **facts)
        task = {"id": tid, "_execution_owner": carrier, "_attempt": 1, **facts}
        if state := {"asleep": "paused", "waking": "resume_granted", "woken": "resumed"}.get(standing):
            pause = cls._sleeps(room, tid, state)
            if standing == "asleep":
                task["_budget_pause"] = exact_pause_marker(pause)
            elif standing == "waking":
                task["_budget_pause_resume"] = {"pause_id": "p-sleep", "grant_id": "g", "selected_by": "sleep_wake",
                                                "pause": exact_pause_marker(pause)}
        queued, turns = standing in {"asleep", "waking"}, []
        running = {tid: {"task": task, "lane": LANE_CONVERSATION, "reply_expected": True, "attempt": 1}}
        ctx = types.SimpleNamespace(DRIVE_ROOT=room.root, PENDING=[task] if queued else [],
                                    RUNNING={} if queued else running,
                                    handle_chat_direct=lambda *a, **k: turns.append((a, k)))
        return card, task, ctx, turns

    def _leaves(self, room, ctx, task, how):
        """What happens to an author between a Reply's acceptance and its delivery. ``parking``: its loop saved the
        sleep and left, its row is not parked yet."""
        from ouroboros.budget_pause import exact_pause_marker
        from ouroboros.conversation_lease import _intake_path
        from ouroboros.model_detach import detached_fields
        from ouroboros.projects_registry import bind_task_to_project

        tid = task["id"]
        if how == "moved":
            bind_task_to_project(room.root, tid, "nova", room.nova, origin={"absent": "system"})
            return
        detach = ({"intent": "continue_in_background", "detached_at": 1797847920.0, "detached_by": "mind"}
                  if how == "detached" else {})
        pause = self._sleeps(room, tid, "pausing" if how == "parking" else "paused", **detach)
        _intake_path(room.root, tid).unlink(missing_ok=True)  # a park leaves no fact (``root_intake``)
        if how != "parking":
            ctx.RUNNING.pop(tid)
            task.update(detached_fields(task, pause), _budget_pause=exact_pause_marker(pause))
            ctx.PENDING.append(task)

    @staticmethod
    def _letter_reply(room, card, words, message_id, chat_id=1):
        """The web door's own acceptance of a Reply to the letter's answer: its saved row and the packet it queued."""
        from tests._peer_letter_reply import _selection

        room.bridge.handle_web_message(words, client_message_id=message_id, chat_id=chat_id,
                                       task_metadata=_selection(card, "answer"))
        packet = room.bridge._inbox.get_nowait()
        return (ds.accepted_row(room.root, chat_id, message_id).row,
                {**packet, "origin_message_ref": packet["accepted_source_ref"]})

    @pytest.mark.parametrize("standing", ["asleep", "waking", "own-clock"])
    def test_a_letters_reply_reaches_its_direct_author_past_the_foreground_and_then_its_room(
            self, room, monkeypatch, standing):
        """Main's ordinary input reads neither a cold sleeper nor a wake of the own clock, so a Reply to their letter is
        addressed: the live root hears it once and no second author opens. Accepted before that root ended and routed
        after, it is answered here. A Reply to the same author's ordinary row keeps its ordinary meaning."""
        from contextlib import nullcontext

        from ouroboros import peer_letter_reply
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import root_intake
        from ouroboros.model_sleep import wake_reason
        from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
        from ouroboros.task_results import write_task_result

        monkeypatch.setattr("supervisor.consciousness_carriers.own_time_enabled", lambda _root: True)
        card, task, ctx, turns = self._letter_author(room, standing)
        tid, waiting = task["id"], json.dumps(ctx.PENDING)
        with root_intake(room.root, task) if standing == "own-clock" else nullcontext():
            row, packet = self._letter_reply(room, card, "Ask the peer for the source.", "letter-live")
            assert row["reply_to"]["work_task_id"] == tid and "ordinary" not in row["reply_to"]
            router._route_owner_message(room.bridge, ctx, packet)
            late, late_packet = self._letter_reply(room, card, "And the second source?", "letter-late")
        assert not turns and json.dumps(ctx.PENDING) == waiting, "the live author answers; its row waits as it stood"
        [mail] = iter_mail_records(_mailbox_path(room.root, tid))
        [heard] = mail["owner_rows"]
        source = peer_letter_reply.captured(heard["_owner_reply_target"])
        assert mail["work_reply"] is True and heard["text"] == row["text"]
        assert (source["author"], source["words"]) == ("Sample Peer", "Exact peer words.")
        if standing == "asleep":
            sleeper = _ctx(room.root, tid, 1)
            sleeper.task_attempt = 1
            assert wake_reason(sleeper, task["_budget_pause"]["sleep"]) == "owner_text"

        spoken = ds.append(room.root, "chat", {"ts": "2026-12-21T10:12:00Z", "direction": "out", "chat_id": 1,
                           "task_id": tid, "type": "proactive_message", "text": "An update from this author."}).row
        plain, _ = _owner(room.bridge, room.root, "About that update.", format_address(row_address(spoken)),
                          message_id="plain")
        assert plain["reply_to"]["ordinary"] is True and "work_task_id" not in plain["reply_to"]

        ctx.RUNNING.clear()
        ctx.PENDING.clear()
        write_task_result(room.root, tid, "completed", result="Done.")
        router._route_owner_message(room.bridge, ctx, late_packet)
        [(args, turn)] = turns
        fact = turn["task_metadata"]["routing_contract"]["work_reply"]
        assert args[:2] == (1, late["text"]) and (fact["target"], fact["state"]) == (tid, "not_reading")
        assert late["text"] not in str(list(iter_mail_records(_mailbox_path(room.root, tid))))

    @pytest.mark.parametrize("standing", ["foreground", "woken"])
    def test_a_letters_reply_to_the_rooms_awake_author_stays_its_ordinary_input(self, room, standing):
        """Main's foreground turn, also once back on its lane from a cold sleep, reads the room's ordinary input: a
        Reply to its letter stays that input and reaches the same turn once."""
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import open_author_intake
        from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records

        card, task, ctx, turns = self._letter_author(room, standing)
        assert open_author_intake(room.root, task["id"], "owner:1", attempt=1)
        row, packet = self._letter_reply(room, card, "Use that answer.", "letter-live")
        assert row["reply_to"]["ordinary"] is True and "work_task_id" not in row["reply_to"]
        router._route_owner_message(room.bridge, ctx, packet)
        [mail] = iter_mail_records(_mailbox_path(room.root, task["id"]))
        assert not turns and mail["msg_id"] == f"letter-live:{task['id']}" and "work_reply" not in mail

    @pytest.mark.parametrize("other", ["reading", "saved-opening"])
    def test_a_letters_reply_is_its_authors_alone_beside_another_reading_turn(self, room, other):
        """The other Main turn reads now or awaits its first step after an update. Neither takes a Reply to this
        author's letter: once the author stops reading, the Reply gets its own turn. Plain words still go through."""
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import follow_loop_admission, open_author_intake
        from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
        from ouroboros.task_results import write_task_result

        def heard(turn):
            return [mail["msg_id"] for mail in iter_mail_records(_mailbox_path(room.root, turn))]

        card, task, ctx, turns = self._letter_author(room, "foreground")
        tid = task["id"]
        assert open_author_intake(room.root, tid, "owner:1", attempt=1)
        beside = {**task, "id": "beside", "root_task_id": "beside"}
        if other == "saved-opening":
            from supervisor.conversation_lane import PREPARE_KEY, saved_opening

            beside[PREPARE_KEY] = {"reply_expected": True}
            assert saved_opening(beside)
            ctx.PENDING.append(beside)
        else:
            ctx.RUNNING["beside"] = {**ctx.RUNNING[tid], "task": beside}
            assert open_author_intake(room.root, "beside", "owner:1", attempt=1)
        router._route_owner_message(room.bridge, ctx, self._letter_reply(room, card, "Use that answer.", "live")[1])
        assert not turns and heard(tid) == [f"live:{tid}"] and heard("beside") == []

        follow_loop_admission(types.SimpleNamespace(task_metadata={}, drive_root=room.root, task_id=tid,
                                                    task_attempt=None), False)  # its final drain has read last
        router._route_owner_message(room.bridge, ctx, self._letter_reply(room, card, "And its source?", "closed")[1])
        ctx.RUNNING.pop(tid)
        write_task_result(room.root, tid, "completed", result="Done.")
        router._route_owner_message(room.bridge, ctx, self._letter_reply(room, card, "One more thing.", "ended")[1])
        assert [args[1] for args, _ in turns] == ["And its source?", "One more thing."]
        facts = [turn["task_metadata"]["routing_contract"]["work_reply"] for _, turn in turns]
        assert [(fact["target"], fact["state"]) for fact in facts] == [(tid, "not_reading")] * 2
        assert heard(tid) == [f"live:{tid}"] and heard("beside") == []

        room.bridge.handle_web_message("Plain words.", client_message_id="plain")
        packet = room.bridge._inbox.get_nowait()
        router._route_owner_message(room.bridge, ctx, {**packet, "origin_message_ref": packet["accepted_source_ref"]})
        assert heard("beside") == ["plain:beside"] and len(turns) == 2

    @pytest.mark.parametrize("how", ["parking", "asleep", "detached", "moved", "inside-the-attempt"])
    def test_a_letters_reply_follows_its_author_that_left_after_the_acceptance(self, room, monkeypatch, how):
        """Accepted while its author read this chat, the Reply is routed after that author parked for a sleep, detached
        or moved to a Project, or parks inside the very attempt to hand it over. The refusal is proven, so the same
        Reply follows the author by address: held once however often it is routed, it ends the sleep, and no second
        author opens. Another turn reading here keeps a quiet copy and never takes the author's place."""
        from ouroboros import peer_letter_reply
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import open_author_intake
        from ouroboros.model_sleep import wake_reason
        from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records

        card, task, ctx, turns = self._letter_author(room, "foreground")
        tid = task["id"]
        ctx.RUNNING["beside"] = {**ctx.RUNNING[tid], "task": {**task, "id": "beside", "root_task_id": "beside"}}
        for turn in (tid, "beside"):
            assert open_author_intake(room.root, turn, "owner:1", attempt=1)
        row, packet = self._letter_reply(room, card, "And its source?", "letter-live")
        assert row["reply_to"]["ordinary"] is True and "work_task_id" not in row["reply_to"]
        if how == "inside-the-attempt":
            stage = router._stage_mailbox_attachments
            monkeypatch.setattr(router, "_stage_mailbox_attachments",
                                lambda *args: self._leaves(room, ctx, task, "parking") or stage(*args))
        else:
            self._leaves(room, ctx, task, how)
        for _ in range(2):
            router._route_owner_message(room.bridge, ctx, packet)

        assert not turns
        [mail] = iter_mail_records(_mailbox_path(room.root, tid))
        [heard] = mail["owner_rows"]
        source = peer_letter_reply.captured(heard["_owner_reply_target"])
        assert mail["work_reply"] is True and heard["text"] == row["text"]
        assert (source["author"], source["words"]) == ("Sample Peer", "Exact peer words.")
        [copy] = iter_mail_records(_mailbox_path(room.root, "beside"))
        assert copy["host_carried"] == {"went_to": tid, "context_only": True} and "work_reply" not in copy
        if sleep := (task.get("_budget_pause") or {}).get("sleep"):
            sleeper = _ctx(room.root, tid, 1)
            sleeper.task_attempt = 1
            assert wake_reason(sleeper, sleep) == "owner_text"

    def test_an_unconfirmed_direct_write_of_a_letters_reply_is_never_followed_by_address(self, room, monkeypatch):
        """The author read this chat and the row landed, but its append lost the confirmation: one unconfirmed receipt
        names that author, and neither its address nor a turn of its own takes the same words again."""
        from ouroboros import owner_mailbox as mailbox
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import open_author_intake

        card, task, ctx, turns = self._letter_author(room, "foreground")
        tid = task["id"]
        assert open_author_intake(room.root, tid, "owner:1", attempt=1)
        target, append = mailbox._mailbox_path(room.root, tid), mailbox.append_jsonl
        monkeypatch.setattr(mailbox, "append_jsonl",
                            lambda path, entry, **kw: append(path, entry, **kw) and path != target)
        monkeypatch.setattr("ouroboros.work_reply.route_work_reply", lambda *_a: pytest.fail("a second delivery path"))
        router._route_owner_message(room.bridge, ctx,
                                    self._letter_reply(room, card, "Use that answer.", "letter-live")[1])
        assert not turns
        assert [mail["msg_id"] for mail in mailbox.iter_mail_records(target)] == [f"letter-live:{tid}"]
        assert [(frame["target"], frame["status"]) for frame in room.host.frames
                if frame.get("action") == "mailbox_delivery"] == [(tid, "unconfirmed")]

    @pytest.mark.parametrize("standing", ["foreground", "asleep"])
    def test_a_main_reply_reaches_the_letters_author_opened_from_telegram_and_returns_to_main(self, room, standing):
        """My human opened the work from Telegram and picks its letter in Web Main. That turn reads only its own chat,
        so the Reply goes to it by address, awake or asleep, and its answer stands in Main under the row it answers,
        never in Telegram."""
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import open_author_intake
        from ouroboros.loop_round_limits import _drain_incoming_messages
        from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
        from supervisor import message_bus

        message_bus.accept_local_message(
            room.bridge, room.root, "Write to the peer.", chat_id=777001, user_id=777001,
            client_message_id="tg:123:777001:10", source="skill:telegram",
            transport={"kind": "telegram", "conversation_id": "777001", "bot_id": "123"})
        opening = room.bridge._inbox.get_nowait()["accepted_source_ref"]
        card, task, ctx, turns = self._letter_author(room, standing, chat_id=777001,
                                                     metadata={"origin_message_ref": opening})
        tid, answer = task["id"], "It came from the second report."
        if standing == "foreground":
            assert open_author_intake(room.root, tid, "owner:777001", attempt=1)
        row, packet = self._letter_reply(room, card, "Where did that come from?", "letter-live")
        router._route_owner_message(room.bridge, ctx, packet)
        [mail] = iter_mail_records(_mailbox_path(room.root, tid))
        assert not turns and mail["work_reply"] is True and mail["owner_rows"][0]["text"] == row["text"]

        recipient = _ctx(room.root, tid, 777001, queue.Queue())
        _drain_incoming_messages([], queue.Queue(), room.root, tid, None, set(), recipient)
        assert _send_user_message(recipient, answer, reply_to_relay="").startswith("OK:")
        room.host.handle(recipient.event_queue.get_nowait())
        frames = [frame for frame in room.host.frames if frame.get("content") == answer]
        assert [(frame["chat_id"], frame["reply_to"]["address"]) for frame in frames] == [
            (1, format_address(row_address(row)))]
        assert not any(frame.get("transport") for frame in frames) and not recipient._open_relays

        # The cross-transport recipient exception belongs to a verified letter part, not to every work card.
        plain, [admitted] = _owner(room.bridge, room.root, "And the schedule?", f"task:{tid}",
                                   message_id="ordinary-work-reply")
        assert plain["reply_to"]["work_task_id"] == tid
        router._route_owner_message(room.bridge, ctx, {**admitted, "text": plain["text"],
                                                       "origin_message_ref": admitted["accepted_source_ref"]})
        [(args, turn)] = turns
        assert args[:2] == (1, plain["text"])
        assert turn["task_metadata"]["routing_contract"]["work_reply"]["state"] == "unresolved"
        assert list(iter_mail_records(_mailbox_path(room.root, tid))) == [mail]

    @pytest.mark.parametrize("move", ["never", "before_delivery", "after_delivery", "named_after_delivery"])
    def test_letter_reply_receipt_keeps_the_project_proved_at_delivery(self, room, monkeypatch, move):
        """A Project registers the writer's private number after selection. Only a real move earns a link."""
        from ouroboros import server_owner_routing as router
        from ouroboros.contracts.chat_id_policy import project_chat_id
        from ouroboros.projects_registry import bind_task_to_project
        from ouroboros.task_results import write_task_result

        chat = project_chat_id("garden")
        metadata = {"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:10", "origin_suppressed": True}
        late_name = move == "named_after_delivery"
        card, task, ctx, turns = self._letter_author(room, "asleep", chat_id=chat, metadata=metadata,
                                                    title="" if late_name else "Letters")
        row, packet = self._letter_reply(room, card, "Check the source.", "letter-receipt")
        tid = task["id"]
        assert _project(room.root, "garden") == chat

        if move == "before_delivery":
            bind_task_to_project(room.root, tid, "garden", chat, origin={"absent": "system"})
        elif move in {"after_delivery", "named_after_delivery"}:
            record = router._record_routing_receipt

            def move_then_record(*args, **kwargs):
                bind_task_to_project(room.root, tid, "garden", chat, origin={"absent": "system"})
                if late_name:
                    write_task_result(room.root, tid, "running", suggested_name="Letters", project_id="garden")
                record(*args, **kwargs)

            monkeypatch.setattr(router, "_record_routing_receipt", move_then_record)
        router._route_owner_message(room.bridge, ctx, packet)
        assert not turns
        [live] = [frame for frame in room.host.frames if frame.get("action") == "mailbox_delivery"]
        [saved] = [item["chat_annotation"] for item in _read(room.root, 1)[1]["messages"]
                   if item.get("row_address") == format_address(row_address(row))]
        for receipt in (live, saved):
            assert (receipt["status"], receipt["target"]) == ("delivered", tid)
            assert (receipt["target_task_ids"], receipt["target_titles"]) == ([tid], ["Letters"])
            if move == "before_delivery":
                assert (receipt["project_id"], receipt["project_chat_id"]) == ("garden", chat)
                assert (receipt["project_name"], receipt["target_label"]) == ("Garden", "Garden › Letters")
            else:
                assert {"project_id", "project_chat_id"}.isdisjoint(receipt)
                assert (receipt["project_name"], receipt["target_label"]) == ("Main", "Letters")

    @pytest.mark.parametrize("opener", ["nobody", "a-note", "presence", "a-note-in-main"])
    def test_a_letters_reply_is_never_followed_to_a_turn_my_human_did_not_open(self, room, opener):
        """An open intake, an ``owner:`` key and a chat number prove no owner door. A turn nobody stamped, one an
        agent's note opened and a Presence turn never take the Reply by address: it is answered here."""
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import open_author_intake
        from ouroboros.dialogue_provenance import recorded_author
        from ouroboros.owner_mailbox import _mailbox_path

        note = {"metadata": {}, "admission_author": {"author": recorded_author("Sample program"),
                                                     "row_address": "row:1@t#abc"}}
        own = {"nobody": {"metadata": {}}, "a-note": note, "a-note-in-main": note,
               "presence": {"metadata": {"origin_suppressed": True, "presence": {
                   "binding_id": "b1", "event": {"conversation_key": "k", "source_event_id": "e1"}}}}}[opener]
        chat_id = 1 if opener == "a-note-in-main" else 777001
        card, task, ctx, turns = self._letter_author(room, "foreground", chat_id=chat_id, **own)
        assert open_author_intake(room.root, task["id"], f"owner:{chat_id}", attempt=1)
        row, packet = self._letter_reply(room, card, "And its source?", "letter-live")
        if opener == "a-note-in-main":
            self._leaves(room, ctx, task, "asleep")
        router._route_owner_message(room.bridge, ctx, packet)
        [(args, turn)] = turns
        assert args[:2] == (1, row["text"])
        assert turn["task_metadata"]["routing_contract"]["work_reply"]["state"] == "unresolved"
        assert not _mailbox_path(room.root, task["id"]).exists()

    def test_a_project_letters_reply_before_any_result_goes_to_its_author_beside_another_reading_work(self, room):
        """A Project turn's letter is picked before that turn saved any result, so its record cannot name the work yet.
        Two works read the room, where ordinary words would open a turn of their own: the Reply goes to its author by
        address, and the other work keeps it as context."""
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import root_intake
        from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT, _mailbox_path, iter_mail_records
        from ouroboros.task_carrier import LANE_CONVERSATION
        from tests._peer_letter_reply import _row

        (room.root / "memory" / "owner_mailbox").mkdir(parents=True, exist_ok=True)
        card = _row(room.root, roles={"chat_id": room.nova}, state="done", reply="given", answer="Exact peer words.",
                    to="Sample Peer")
        tid, turns = card["task_id"], []
        task = {"id": tid, "chat_id": room.nova, "project_id": "nova", "_is_direct_chat": True, "root_task_id": tid,
                "delegation_role": "root", "metadata": {"origin_suppressed": True}, "_attempt": 1,
                "_execution_owner": {"kind": "direct", "lane": LANE_CONVERSATION}}
        other = {"id": "nova-root", "chat_id": room.nova, "project_id": "nova"}
        ctx = types.SimpleNamespace(DRIVE_ROOT=room.root, PENDING=[], RUNNING={
            tid: {"task": task, "lane": LANE_CONVERSATION, "reply_expected": True, "attempt": 1},
            "nova-root": {"task": other, "attempt": 1}}, handle_chat_direct=lambda *a, **k: turns.append((a, k)))
        with root_intake(room.root, task), root_intake(room.root, other):
            row, packet = self._letter_reply(room, card, "And its source?", "letter-live", chat_id=room.nova)
            assert row["reply_to"]["ordinary"] is True and "work_task_id" not in row["reply_to"]
            router._route_owner_message(room.bridge, ctx, packet)
        [mail] = iter_mail_records(_mailbox_path(room.root, tid))
        assert not turns and mail["work_reply"] is True and mail["owner_rows"][0]["text"] == row["text"]
        [copy] = iter_mail_records(_mailbox_path(room.root, "nova-root"))
        assert copy["host_carried"] == {"went_to": tid, "context_only": True, PROJECT_REPLY_CONTEXT: True}
        assert "work_reply" not in copy

    def test_a_letter_card_is_placed_without_project_origins(self, room, monkeypatch):
        """A letter card is outgoing speech: its room and its work place it, so its Reply reads no Project's origins."""
        from ouroboros import project_dialogue
        from ouroboros.chat_references import ingress_reply
        from ouroboros.peer_letter_reply import PeerLetterReplyUnavailable
        from tests._peer_letter_reply import _row, _selection

        scans, read = [], project_dialogue.source_refs_for_project
        monkeypatch.setattr(project_dialogue, "source_refs_for_project",
                            lambda root, chat, **kw: scans.append(chat) or read(root, chat, **kw))
        other = _project(room.root, "other")
        card = _row(room.root, roles={"chat_id": room.nova, "task_id": "nova-root"}, direct=False)
        picked = _selection(card, "letter")
        assert ingress_reply(room.root, picked, web_chat_id=room.nova)["work_task_id"] == "nova-root"
        with pytest.raises(PeerLetterReplyUnavailable):
            ingress_reply(room.root, picked, web_chat_id=other)
        assert not scans

    def _main_fallback_ctx(self, room):
        from ouroboros.conversation_lease import open_author_intake
        from ouroboros.task_carrier import LANE_CONVERSATION

        paused = {"id": "nova-root", "chat_id": room.nova, "project_id": "nova", "_owner_hold": True}
        main_turn = {"id": "main-turn", "chat_id": 1, "_is_direct_chat": True,
                     "execution_owner": {"kind": "direct", "lane": LANE_CONVERSATION},
                     "metadata": {"origin_suppressed": True}}
        watching = self._nova_observer(room, "watching")
        open_author_intake(room.root, "main-turn", "owner:1", attempt=1)
        turns = []
        ctx = types.SimpleNamespace(
            DRIVE_ROOT=room.root,
            RUNNING={"main-turn": {"task": main_turn, "lane": LANE_CONVERSATION, "reply_expected": True, "attempt": 1},
                     "watching": {"task": watching}},
            PENDING=[paused],
            handle_chat_direct=lambda *a, **k: turns.append((a, k)),
        )
        return paused, turns, ctx

    def test_main_fallback_routes_to_existing_main_turn_and_fresh_turn_while_stripping_ingress(self, room):
        from ouroboros import server_owner_routing as router
        from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, REPLY_CITATION_KIND
        from ouroboros.conversation_lease import root_intake
        from ouroboros.loop_round_limits import _drain_incoming_messages
        from ouroboros.owner_mailbox import OwnerMailboxPeek, _mailbox_path
        from ouroboros.task_results import write_task_result
        from ouroboros.work_reply import FALLBACK_RULE

        write_task_result(room.root, "nova-root", "running", chat_id=room.nova, title="Nova Root")
        paused, turns, ctx = self._main_fallback_ctx(room)
        row, admitted = _owner(room.bridge, room.root, "Use the saved notes.", room.notice["row_address"],
                               message_id="fb-main-existing")
        packet = {**admitted[0], "text": row["text"], "origin_message_ref": admitted[0]["accepted_source_ref"],
                  "task_metadata": {**admitted[0].get("task_metadata", {}), "work_reply_fallback": {"spoof": True}}}
        with root_intake(room.root, paused):
            router._route_owner_message(room.bridge, ctx, packet)
        assert not turns, "open Main owner turn must take the fallback without starting a second turn"
        [receipt] = [f for f in room.host.frames if f.get("action") == "mailbox_delivery"]
        assert receipt["target"] == "main-turn" and "project_id" not in receipt
        main_ctx, main_transcript = _ctx(room.root, "main-turn", 1), []
        main_ctx.task_attempt = 1
        _drain_incoming_messages(main_transcript, queue.Queue(), room.root, "main-turn", None, set(), main_ctx)
        fb_rows = [m for m in main_transcript if m.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND
                   and str(m.get("content", "")).startswith("[Work Reply fallback] ")]
        assert len(fb_rows) == 1
        fb_payload = json.loads(fb_rows[0]["content"].split("[Work Reply fallback] ", 1)[1])
        assert fb_payload == {
            "target": "nova-root", "state": "paused", "rule": FALLBACK_RULE,
            "reader": {"tool": "get_task_result", "arguments": {"task_id": "nova-root", "include_authority": True}},
            "reply_to": {"address": room.notice["row_address"]},
        }
        assert any(m.get("role") == "user" and "Use the saved notes." in str(m.get("content")) for m in main_transcript)

        obs_mail = [json.loads(line) for line in _mailbox_path(room.root, "watching").read_text(encoding="utf-8").splitlines()]
        assert len(obs_mail) == 1 and obs_mail[0]["host_carried"]["handled_by_source_room"] is True
        assert not OwnerMailboxPeek(waking_only=True).pending(room.root, "watching", set(), 1)
        obs_ctx, obs_transcript = _ctx(room.root, "watching", room.nova), []
        obs_ctx.task_attempt = 1
        _drain_incoming_messages(obs_transcript, queue.Queue(), room.root, "watching", None, set(), obs_ctx)
        assert "the source room handles the answer; context only" in str(obs_transcript)
        assert "in the project room; routed by a head" not in str(obs_transcript)
        assert not _mailbox_path(room.root, "watching-helper").exists()

        # No eligible Main owner turn -> fresh Main decision turn gets minimal routing_contract["work_reply"].
        ctx.RUNNING.pop("main-turn")
        row2, admitted2 = _owner(room.bridge, room.root, "What was the result?", room.notice["row_address"],
                                 message_id="fb-main-fresh")
        packet2 = {**admitted2[0], "text": row2["text"], "origin_message_ref": admitted2[0]["accepted_source_ref"],
                   "task_metadata": {**admitted2[0].get("task_metadata", {}), "work_reply_fallback": {"spoof": True}}}
        with root_intake(room.root, paused):
            router._route_owner_message(room.bridge, ctx, packet2)
        assert len(turns) == 1 and turns[0][0][0] == 1
        wr = turns[0][1]["task_metadata"]["routing_contract"]["work_reply"]
        assert wr == {
            "target": "nova-root", "state": "paused", "rule": FALLBACK_RULE,
            "reader": {"tool": "get_task_result", "arguments": {"task_id": "nova-root", "include_authority": True}},
        }
        assert not _mailbox_path(room.root, "watching-helper").exists()

    def test_project_room_fallback_opens_project_turn_even_with_sole_reader(self, room):
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import root_intake
        from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT, OwnerMailboxPeek, _mailbox_path
        from ouroboros.owner_relay import KIND_RELAY, ROUTED_BY_HEAD

        paused = {"id": "nova-root", "chat_id": room.nova, "project_id": "nova", "_owner_hold": True}
        other = _project(room.root, "other")
        reader = self._nova_observer(room, "proj-reader")
        _born_in(room.root, "other-reader", other)
        turns = []
        ctx = types.SimpleNamespace(
            DRIVE_ROOT=room.root,
            RUNNING={"proj-reader": {"task": reader},
                     "other-reader": {"task": {"id": "other-reader", "chat_id": other, "project_id": "other"}}},
            PENDING=[paused],
            handle_chat_direct=lambda *a, **k: turns.append((a, k)),
        )
        row, admitted = _owner(room.bridge, room.root, "Project follow-up", "task:nova-root",
                               chat_id=room.nova, message_id="fb-proj-own-turn")
        packet = {**admitted[0], "chat_id": room.nova, "text": row["text"],
                  "origin_message_ref": admitted[0]["accepted_source_ref"]}
        with root_intake(room.root, paused):
            router._route_owner_message(room.bridge, ctx, packet)
        assert len(turns) == 1 and turns[0][0][0] == room.nova
        wr = turns[0][1]["task_metadata"]["routing_contract"]["work_reply"]
        assert wr["target"] == "nova-root" and wr["state"] == "paused" and "rule" in wr
        assert wr["reader"] == {"tool": "get_task_result",
                                "arguments": {"task_id": "nova-root", "include_authority": True}}
        proj_entries = [json.loads(line) for line in _mailbox_path(room.root, "proj-reader").read_text(encoding="utf-8").splitlines()]
        assert len(proj_entries) == 1 and proj_entries[0]["kind"] == KIND_RELAY
        assert proj_entries[0]["owner_rows"] == [row] and not proj_entries[0].get("work_reply")
        assert proj_entries[0]["host_carried"] == {
            "went_to": ROUTED_BY_HEAD, "handled_by_source_room": True, "context_only": True, PROJECT_REPLY_CONTEXT: True}
        assert not OwnerMailboxPeek(waking_only=True).pending(room.root, "proj-reader", set(), 1)
        child = _mailbox_path(room.root, "proj-reader-helper")
        (carried,) = map(json.loads, child.read_text(encoding="utf-8").splitlines())
        assert carried["owner_rows"] == [row] and carried["host_carried"] == {"went_to": ROUTED_BY_HEAD}
        assert not carried.get("work_reply")
        assert not _mailbox_path(room.root, "other-reader").exists()

    @pytest.mark.parametrize(("surface", "failure"), [
        ("main", "visible"), ("project", "visible"), ("main", "lookup_error"), ("project", "lookup_error"),
        ("project", "torn"), ("main", "prewrite"),
    ])
    def test_ordinary_sole_reader_falls_back_only_when_the_row_cannot_be_read(self, room, monkeypatch, surface, failure):
        import errno

        from ouroboros import owner_mailbox as mailbox, owner_pause, server_owner_routing as router
        from ouroboros.chat_uploads import store_upload
        from ouroboros.gateway import ws
        from supervisor import queue as supervisor_queue

        project = surface == "project"
        chat, tid = (room.nova, "nova-root") if project else (1, "main-turn")
        if project:
            observer = self._nova_observer(room, "watching")
            owner_pause.install_fence(room.root, "watching", request_id="pause-observer")
            task = {"id": tid, "chat_id": chat, "project_id": "nova"}
            turns = []
            ctx = types.SimpleNamespace(DRIVE_ROOT=room.root, PENDING=[],
                                        RUNNING={tid: {"task": task}, "watching": {"task": observer}},
                                        handle_chat_direct=lambda *a, **k: turns.append((a, k)))
        else:
            _paused, turns, ctx = self._main_fallback_ctx(room)
        fence = {"status": "active", "owner_message_generation": 1}
        monkeypatch.setitem(supervisor_queue.ACCEPTANCE_FENCES, tid, fence)
        monkeypatch.setattr(supervisor_queue, "persist_queue_snapshot", lambda **_: True)
        monkeypatch.setattr("ouroboros.config.DATA_DIR", room.root)
        monkeypatch.setattr(ws, "DATA_DIR", room.root)

        data = b"synthetic follow-up attachment\n"
        path, ref = store_upload(data, "followup.txt", data_dir=room.root, pending=True)
        message_id, words = "ordinary-followup", "Use this attachment as well."
        ws._accept_with_attachments(room.bridge, words, {"chat_id": chat, "client_message_id": message_id, "task_metadata": {}},
                                   [{"filename": path.name, "display_name": ref["name"], "mime": ref["mime"]}])
        packet = room.bridge._inbox.get_nowait()
        row = packet["accepted_source_row"]
        target = mailbox._mailbox_path(room.root, tid)
        append, holds = mailbox.append_jsonl, mailbox._holds
        lookups, writes = [], []

        def no_receipt(path, entry, **kwargs):
            if path != target:
                return append(path, entry, **kwargs)
            writes.append(entry["msg_id"])
            if failure in {"visible", "lookup_error"}:
                assert append(path, entry, **kwargs)
                if surface == "main":  # complete JSON before an interrupted line terminator is still deliverable
                    path.write_bytes(path.read_bytes().removesuffix(b"\n"))
            elif failure == "torn":
                kwargs.get("outcome", {})["write_attempted"] = True
                path.write_bytes(b'{"msg_id":')
            elif failure == "prewrite":
                kwargs.get("outcome", {})["write_attempted"] = False
            return False

        def readback(path, msg_id):
            if path == target:
                lookups.append(msg_id)
                if failure in {"lookup_error", "prewrite"}:
                    raise OSError(errno.EMFILE, "injected mailbox read failure")
            return holds(path, msg_id)

        monkeypatch.setattr(mailbox, "append_jsonl", no_receipt)
        monkeypatch.setattr(mailbox, "_holds", readback)
        router._route_owner_message(room.bridge, ctx, {**packet, "text": words,
                                                       "origin_message_ref": packet["accepted_source_ref"]})

        msg_id = f"{message_id}:{tid}"
        ambiguous = failure in {"visible", "lookup_error"}
        assert writes == [msg_id] and lookups == ([] if failure == "prewrite" else [msg_id])
        assert fence["owner_message_generation"] == (2 if ambiguous else 1)
        staged = list((room.root / "task_results" / "artifacts" / tid / "attachments").glob("*followup.txt"))
        receipts = [f for f in room.host.frames if f.get("action") == "mailbox_delivery" and f.get("target") == tid]
        if ambiguous:
            assert not turns and [p.read_bytes() for p in staged] == [data]
            (receipt,) = receipts
            assert (receipt["status"], receipt["client_message_id"]) == ("unconfirmed", message_id)
            assert [item["sha256"] for item in receipt["attachment_manifest"]] == [ref["sha256"]]
            if project:
                for recipient in ("watching", "watching-helper"):
                    (heard,) = mailbox.mail_records(mailbox._mailbox_path(room.root, recipient))
                    assert heard["owner_rows"][0]["text"] == row["text"]
                    assert heard["host_carried"] == {"went_to": tid, "context_only": True, "delivery_unconfirmed": True,
                                                       mailbox.PROJECT_REPLY_CONTEXT: True}
                    assert not mailbox.OwnerMailboxPeek(waking_only=True).pending(room.root, recipient, set(), 1)
        else:
            assert not receipts and not staged and len(turns) == 1 and turns[0][0][:2] == (chat, words)
        entries = mailbox.mail_records(target)
        if project and failure == "torn":
            from ouroboros.owner_relay import KIND_RELAY, ROUTED_BY_HEAD

            # The new turn answers. The original reader gets only the room's context copy.
            (copy,) = entries
            assert copy["kind"] == KIND_RELAY and copy["host_carried"] == {"went_to": ROUTED_BY_HEAD}
            assert copy["owner_rows"][0]["text"] == words
        else:
            assert [entry["msg_id"] for entry in entries] == ([msg_id] if ambiguous else [])

    def test_unconfirmed_fallback_write_keeps_single_author_while_refusal_before_append_starts_fresh(self, room, monkeypatch):
        from ouroboros import owner_mailbox, project_dialogue, utils
        from ouroboros import server_owner_routing as router
        from ouroboros.conversation_lease import follow_loop_admission, root_intake
        from ouroboros.owner_mailbox import KIND_OWNER_TEXT, _mailbox_path, write_owner_message
        from ouroboros.owner_relay import KIND_RELAY, ROUTED_BY_HEAD
        from supervisor import queue as supervisor_queue

        paused, turns, ctx = self._main_fallback_ctx(room)
        fence = {"status": "active", "owner_message_generation": 1}
        monkeypatch.setitem(supervisor_queue.ACCEPTANCE_FENCES, "main-turn", fence)
        monkeypatch.setattr(supervisor_queue, "persist_queue_snapshot", lambda **_: True)
        main_mail = _mailbox_path(room.root, "main-turn")
        plain_mail = _mailbox_path(room.root, "plain-task")
        append = utils.append_jsonl

        def lost_receipt(path, *args, **kwargs):
            written = append(path, *args, **kwargs)
            return False if path in {main_mail, plain_mail} else written

        monkeypatch.setattr(owner_mailbox, "append_jsonl", lost_receipt)
        # Ordinary write_owner_message callers still receive False on unconfirmed appends.
        assert write_owner_message(room.root, "ping", "plain-task", client_message_id="default-false") is False

        row, admitted = _owner(room.bridge, room.root, "Fallback to unconfirmed main", room.notice["row_address"],
                               message_id="fb-unconf-main")
        packet = {**admitted[0], "text": row["text"], "origin_message_ref": admitted[0]["accepted_source_ref"]}
        with root_intake(room.root, paused):
            router._route_owner_message(room.bridge, ctx, packet)
        assert not turns, "unconfirmed fallback mailbox write must preserve single author and start no second turn"
        assert not _mailbox_path(room.root, "watching").exists()
        saved_main = [json.loads(line) for line in main_mail.read_text(encoding="utf-8").splitlines()]
        assert len(saved_main) == 1 and saved_main[0]["client_message_id"] == "fb-unconf-main"
        assert saved_main[0]["work_reply_fallback"]["target"] == "nova-root"
        assert fence["owner_message_generation"] == 2, "a readable Reply must invalidate the prior completion seal"
        expected_cause = project_dialogue.routing_refusal_cause(
            "mailbox_delivery", "unconfirmed", "mailbox_write_unconfirmed")
        assert any(f.get("action") == "mailbox_delivery" and f.get("target") == "main-turn"
                   and f.get("status") == "unconfirmed" and f.get("cause") == expected_cause
                   for f in room.host.frames)

        # Refusal BEFORE append (intake closes before mail lock runs admit()) falls through to a fresh turn.
        monkeypatch.setattr(owner_mailbox, "append_jsonl", append)
        orig_label = project_dialogue.routing_target_label
        main_ctx = _ctx(room.root, "main-turn", 1)
        main_ctx.task_attempt = 1
        monkeypatch.setattr(project_dialogue, "routing_target_label",
                            lambda *a, **kw: (follow_loop_admission(main_ctx, False), orig_label(*a, **kw))[1])
        row2, admitted2 = _owner(room.bridge, room.root, "Fallback after refusal", room.notice["row_address"],
                                 message_id="fb-refuse-main")
        packet2 = {**admitted2[0], "text": row2["text"], "origin_message_ref": admitted2[0]["accepted_source_ref"]}
        with root_intake(room.root, paused):
            router._route_owner_message(room.bridge, ctx, packet2)
        assert len(turns) == 1 and turns[0][0][0] == 1
        assert turns[0][1]["task_metadata"]["routing_contract"]["work_reply"]["target"] == "nova-root"
        assert fence["owner_message_generation"] == 2, "a pre-append refusal did not reach the reader"
        entries_after = [json.loads(line) for line in main_mail.read_text(encoding="utf-8").splitlines()]
        # Its intake closed before the write, so it reads no more: the refused Reply left it no passive copy either.
        assert [(e["kind"], e.get("client_message_id")) for e in entries_after] == [(KIND_OWNER_TEXT, "fb-unconf-main")]
        # A root that still reads the room hears it as context.
        (heard,) = [json.loads(line) for line in _mailbox_path(room.root, "watching").read_text(encoding="utf-8").splitlines()]
        assert heard["kind"] == KIND_RELAY
        assert heard["host_carried"] == {
            "went_to": ROUTED_BY_HEAD,
            "handled_by_source_room": True,
            "context_only": True,
        }
        assert [row["client_message_id"] for row in heard["owner_rows"]] == ["fb-refuse-main"]
        assert not _mailbox_path(room.root, "watching-helper").exists()


class TestDerivedIndex:
    def _older_body_notice(self, root, nova):
        """A notice an older body wrote: no index keys, no revision stamp, the mark left where it was."""
        row = {"ts": "2026-10-28T05:29:14.599616+00:00", "direction": "out", "chat_id": 1, "task_id": "nova-root",
               "type": "main_notice", "text": "Old Nova notice.", "format": "markdown"}
        receipt = ds.append(root, "chat", row, feed=True, appearances=None)
        return receipt

    def test_an_older_bodys_rows_are_an_honest_gap_until_the_job_derives_them_unchanged(self, tmp_path):
        from ouroboros import room_appearances

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        receipt = self._older_body_notice(tmp_path, nova)
        before = ds.row_at(tmp_path, "chat", receipt.seq)
        revisions = {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)}
        status, page = _read(tmp_path, nova)
        assert "chat_appearances_deriving" in page["window"]["truncated_by"]
        assert "Old Nova notice." not in [row.get("text") for row in page["messages"]]
        assert room_appearances.owed(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        assert room_appearances.run(tmp_path, lambda: False) == {"state": "done", "items": 0}  # idempotent, nothing left
        status, page = _read(tmp_path, nova)
        assert "Old Nova notice." in [row.get("text") for row in page["messages"]]
        assert "chat_appearances_deriving" not in page["window"]["truncated_by"]
        after = ds.row_at(tmp_path, "chat", receipt.seq)
        assert after.row == before.row and after.length == before.length  # body, address and coordinate unchanged
        assert format_address(row_address(after.row)) == format_address(row_address(receipt.row))
        assert {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)} == revisions  # no re-feed

    def test_a_new_rows_append_keeps_the_mark_current(self, tmp_path, host):
        from ouroboros import room_appearances

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        _notice(tmp_path, host, "nova-root", nova, "A fresh notice.")
        assert not room_appearances.owed(tmp_path)
        assert "chat_appearances_deriving" not in _read(tmp_path, nova)[1]["window"]["truncated_by"]

    def test_a_project_page_reads_only_its_own_appearances(self, tmp_path, monkeypatch):
        def steps(root, foreign):
            nova, other = _project(root, "nova"), _project(root, "other")
            _born_in(root, "nova-root", nova)
            _born_in(root, "other-root", other)
            for index in range(foreign):  # another Project's notices, written to Main
                ds.append(root, "chat", {"ts": f"2026-10-27T{index // 3600:02d}:{index // 60 % 60:02d}:{index % 60:02d}Z",
                                         "direction": "out", "chat_id": 1, "task_id": "other-root",
                                         "type": "main_notice", "text": f"other {index}"},
                          feed=True, appearances=[f"room:{other}"])
            ds.append(root, "chat", {"ts": "2026-10-28T05:00:00Z", "direction": "out", "chat_id": 1,
                                     "task_id": "nova-root", "type": "main_notice", "text": "nova notice"},
                      feed=True, appearances=[f"room:{nova}"])
            with metered(monkeypatch) as measured:
                status, page = _read(root, nova)
            assert [row.get("text") for row in page["messages"] if row.get("role") == "assistant"] == ["nova notice"]
            return measured["steps"]

        small, large = steps(tmp_path / "small", 20), steps(tmp_path / "large", 2000)
        # Reader work does not grow with another room's appearances: one seek of this room's keys.
        assert large < small * 1.25, (small, large)


class TestSavedReplyTargets:
    """Replies saved before ``reply_to.target_home`` are decided by their actual target row, read at its
    exact address: never by the reference's role, never by rewriting the owner's row."""

    def _older_reply(self, root, target, ts, client_id):
        from ouroboros.chat_references import reference_from_row

        legacy = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
        row = {"ts": ts, "direction": "in", "chat_id": 1, "client_message_id": client_id,
               "text": f"Owner words {client_id}", "reply_to": legacy}
        return ds.append(root, "chat", row, appearances=None)  # an older body: no keys, the mark left behind

    def _target(self, root, ts, **fields):
        row = {"ts": ts, "chat_id": 1, "task_id": "nova-root", "text": f"target {ts}", **fields}
        ds.append(root, "chat", row, feed=True, appearances=None)
        return row

    def test_a_saved_reply_to_a_project_system_or_private_row_joins_it_and_refusals_do_not(self, tmp_path):
        from ouroboros import room_appearances

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        summary = self._target(tmp_path, "2026-10-28T05:00:00Z", direction="system", type="project_completion_summary")
        refusal = self._target(tmp_path, "2026-10-28T05:01:00Z", direction="system", type="task_not_started")
        private = self._target(tmp_path, "2026-10-28T05:02:00Z", direction="out", type="main_notice",
                               presence_contact={"task_id": "nova-root", "binding_id": "b", "source_event_id": "e"})
        replies = {name: self._older_reply(tmp_path, target, f"2026-10-28T06:0{index}:00Z", name)
                   for index, (name, target) in enumerate((("summary", summary), ("refusal", refusal),
                                                           ("private", private)))}
        absent = {**summary, "text": "never stored"}
        replies["absent"] = self._older_reply(tmp_path, absent, "2026-10-28T06:09:00Z", "absent")
        assert all(receipt.row["reply_to"].get("role") == "system" or name in {"private", "absent"}
                   for name, receipt in replies.items())  # the old reading would have dropped the System target
        bodies = {name: ds.row_at(tmp_path, "chat", receipt.seq).row for name, receipt in replies.items()}
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        project = _texts(tmp_path, nova)
        assert {"Owner words summary", "Owner words private"} <= set(project)  # private contact is its work's speech
        assert not {"Owner words refusal", "Owner words absent"} & set(project)
        assert {f"Owner words {name}" for name in replies} <= set(_texts(tmp_path, 1))  # all stay in Main
        assert {name: ds.row_at(tmp_path, "chat", receipt.seq).row for name, receipt in replies.items()} == bodies

    def test_an_unreadable_saved_target_is_the_readers_typed_gap_never_a_guess(self, tmp_path, monkeypatch):
        from ouroboros import chat_chain, room_appearances, room_membership
        from ouroboros.store import StoreError

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        summary = self._target(tmp_path, "2026-10-28T05:00:00Z", direction="system", type="project_completion_summary")
        self._older_reply(tmp_path, summary, "2026-10-28T06:00:00Z", "summary")
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        room_membership._SAVED_TARGETS.clear()

        def unreadable(*_args, **_kwargs):
            raise StoreError("dialogue history source unavailable")
        monkeypatch.setattr(chat_chain, "resolve_row", unreadable)
        status, page = _read(tmp_path, nova)
        assert status == 503 and page["reason_code"] == "history_source_unavailable"

    def test_a_saved_target_whose_bytes_are_unreadable_is_a_gap_where_its_reply_could_belong(self, tmp_path):
        """A recorded unreadable interval is not proof of absence: the Reply stays Main's and the Project
        its saved reference names discloses ``reply_target_unreadable`` over the pages that reach it."""
        from ouroboros import room_appearances
        from ouroboros.chat_references import reference_from_row
        from ouroboros.room_membership import TARGET_UNKNOWN, _saved_target
        from ouroboros.projects_registry import RoomResolver
        from tests._dialogue import import_all, seed

        nova, other = _project(tmp_path, "nova"), _project(tmp_path, "other")
        _born_in(tmp_path, "nova-root", nova)
        target = {"ts": "2026-10-01T05:00:00Z", "direction": "system", "chat_id": 1, "task_id": "nova-root",
                  "type": "project_completion_summary", "text": "Nova finished its series."}
        legacy = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
        reply = {"ts": "2026-10-01T06:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "torn",
                 "text": "Owner words torn", "reply_to": legacy}
        seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(target)[:48] + "\n", reply]})
        import_all(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        stored = ds.rows_by_identity(tmp_path, 1, reply["ts"])[0]
        assert _saved_target(RoomResolver(tmp_path), legacy)[0] == TARGET_UNKNOWN
        page = _read(tmp_path, nova)[1]
        assert "Owner words torn" not in _texts(tmp_path, nova) and "Owner words torn" in _texts(tmp_path, 1)
        assert "chat_reply_target_unreadable" in page["window"]["truncated_by"]
        assert "chat_reply_target_unreadable" not in _read(tmp_path, other)[1]["window"]["truncated_by"]
        keys = ["room:%d" % nova, "task:nova-root"]  # only the pages that reach the Reply say so
        assert room_appearances.unknown_targets(tmp_path, keys, stored.seq, stored.seq + 1)
        assert not room_appearances.unknown_targets(tmp_path, keys, stored.seq + 1, ds.stream_end(tmp_path, "chat") + 1)
        assert not room_appearances.unknown_targets(tmp_path, ["room:%d" % other], 0, ds.stream_end(tmp_path, "chat"))
        assert ds.row_at(tmp_path, "chat", stored.seq).row == stored.row  # the owner's row is unchanged


def test_an_older_bodys_archive_import_below_the_mark_is_derived_by_its_segment(tmp_path, monkeypatch):
    """The supported downgrade window: this body cut over (its live rows derived, the mark past them) with
    an archive segment still pending, which its plan alone never counts as derived; an older body imported that
    segment, deriving nothing. The segment stays awaiting, a Project page discloses the gap, and the job derives
    exactly its rows, changing none."""
    from ouroboros import dialogue_import, room_appearances
    from tests._dialogue import seed

    nova = _project(tmp_path, "nova")
    _born_in(tmp_path, "nova-root", nova)
    archived = {"ts": "2026-10-01T00:00:00Z", "direction": "out", "chat_id": 1, "task_id": "nova-root",
                "type": "main_notice", "text": "An archived Nova notice."}
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [archived]},
         live={"chat": [{"ts": "2026-10-02T00:00:00Z", "direction": "in", "chat_id": 1, "text": "live"}]})
    dialogue_import.cutover(tmp_path)  # this body: the live tail imported and derived, the archive planned
    pending = [(row["base"], row["base"] + row["size"]) for row in dialogue_import.pending_segments(tmp_path)
               if row["stream"] == "chat"]
    cut = ds.meta(tmp_path, ds.APPEARANCES_CONTACT_REPLIES)
    assert room_appearances.mark(tmp_path) == ds.stream_end(tmp_path, "chat") and room_appearances.owed(tmp_path)
    assert pending == [(cut["next"], cut["upper"])]  # exactly the planned rows no import of this body derived
    with monkeypatch.context() as older:
        older.setattr(dialogue_import, "import_keys", lambda *_args, **_kwargs: None)  # derives nothing, moves nothing
        dialogue_import.run_dialogue_import(tmp_path)
    stored = ds.rows_by_identity(tmp_path, 1, archived["ts"])[0]
    revisions = {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)}
    page = _read(tmp_path, nova)[1]
    assert "An archived Nova notice." not in _texts(tmp_path, nova)
    assert "chat_appearances_deriving" in page["window"]["truncated_by"] and room_appearances.owed(tmp_path)
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    assert "An archived Nova notice." in _texts(tmp_path, nova) and not room_appearances.owed(tmp_path)
    assert "chat_appearances_deriving" not in _read(tmp_path, nova)[1]["window"]["truncated_by"]
    after = ds.row_at(tmp_path, "chat", stored.seq)
    assert after.row == stored.row and after.length == stored.length
    assert {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)} == revisions


def test_older_imports_cover_more_segments_than_sql_variables(tmp_path):
    import sqlite3
    from ouroboros import room_appearances as ra

    ds.append(tmp_path, 'chat', {'chat_id': 1, 'text': 'tail', 'direction': 'in'})
    ids = list(range(100, 1101))
    with ds.transaction(tmp_path, write=True) as conn:
        conn.executemany("INSERT INTO import_ledger (id, stream, name, base, size, state) VALUES (?, 'chat', ?, ?, 1, ?)",
                         [(i, str(i), i, 'done' if i in (100, 1100) else 'pending') for i in ids])
        ds._set_meta(conn, ds.APPEARANCES_AWAITING, ids)
        old = conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999) if hasattr(conn, 'setlimit') else None
        try:
            assert sorted(ra._older_imports_in(conn)) == [(100, 100, 101), (1100, 1100, 1101)]
        finally:
            if old is not None:
                conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, old)


def test_older_import_batches_role_reads_but_dates_each_row_and_settles_the_whole_segment(tmp_path, monkeypatch):
    from ouroboros import dialogue_import, room_appearances as ra, room_messages, store
    from tests._bindings import _traced
    from tests._dialogue import seed
    from tests._store_shared import seed_result

    room = _project(tmp_path, "nova")
    child = {"delegation_role": "subagent"}
    for tid in ("typed", "legacy", "tail"):
        seed_result(tmp_path, tid, {"status": "running", "chat_id": room,
                                   **(child if tid == "typed" else {"metadata": child})})
    rows = [{"ts": f"2026-10-01T00:00:{i:02d}Z", "chat_id": room, "direction": "out", "task_id": tid, "text": tid}
            for i, tid in enumerate(["typed", "legacy"] * 8 + ["tail"])]
    rows[0].update(chat_id=1, type="main_notice", delegation_role="root")
    monkeypatch.setattr(ra, "_BATCH", len(rows) - 1)
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": rows})
    with monkeypatch.context() as older:
        older.setattr(dialogue_import, "import_keys", lambda *_: None)
        dialogue_import.run_dialogue_import(tmp_path)
    debt = ds.meta(tmp_path, ds.APPEARANCES_AWAITING)
    assert debt and ra.mark(tmp_path) == ds.stream_end(tmp_path, "chat")
    seq = ds.rows_by_identity(tmp_path, 1, rows[0]["ts"])[0].seq
    # The regular import shares the recovered child role even with the stamped row.
    assert not ds.meta(tmp_path, room_messages.REVISION_KEY)

    with store.open_store(tmp_path, write=True) as txn:
        saved = txn.body_text("tail")
        txn.conn.execute("UPDATE task_bodies SET body='not-json' WHERE task_id='tail'")
    with pytest.raises(store.StoreError):
        ra.run(tmp_path, lambda: False)
    assert ds.meta(tmp_path, ds.APPEARANCES_AWAITING) == debt
    assert not _index_keys(tmp_path, seq) and not ds.meta(tmp_path, room_messages.REVISION_KEY)

    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='tail'", (saved,))
    seen = _traced(monkeypatch)
    assert ra.run(tmp_path, lambda: False)["state"] == "done"
    reads = [sql for sql in seen if "delegation_role" in sql and "parent_task_id" not in sql]
    assert 0 < len(reads) <= 4  # two pages, at most one typed and one metadata lookup each
    assert not ds.meta(tmp_path, ds.APPEARANCES_AWAITING) and _index_keys(tmp_path, seq) == {f"room:{room}"}
    with ds.transaction(tmp_path, write=False) as conn:
        assert conn.execute("SELECT at FROM room_messages WHERE chat_id=?", (room,)).fetchone()[0] == rows[0]["ts"]


def _legacy_reply(target, ts, client_id, *, chat_id=1):
    """A Reply an older body saved: its reference resolved then, without ``target_home``."""
    from ouroboros.chat_references import reference_from_row

    legacy = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
    return legacy, {"ts": ts, "direction": "in", "chat_id": chat_id, "client_message_id": client_id,
                    "text": f"Owner words {client_id}", "reply_to": legacy}


def _gap_kinds(coverage):
    return {gap.get("kind") for gap in coverage.get("gaps") or ()}


def _index_keys(root, seq):
    with ds.transaction(root, write=False) as conn:
        return {record["key"] for record in conn.execute("SELECT key FROM room_appearances WHERE stream='chat' AND seq=?",
                                                         (seq,))}


_SUMMARY = {"ts": "2026-10-01T05:00:00Z", "direction": "system", "chat_id": 1, "task_id": "nova-root",
            "type": "project_completion_summary", "text": "Nova finished its series."}


class TestSavedTargetRecovery:
    """A saved target's decision is a fact of the store it was read under, never of the process: once the
    store gains rows (an import, a repair) or a text is revised the next read decides it again, in every
    reader, and a gap it disclosed closes. Until then a found target is read once."""

    def test_an_unreadable_target_made_readable_joins_its_project_in_the_same_process(self, tmp_path):
        from ouroboros import room_appearances
        from ouroboros.dialogue_evidence import read_room_source
        from tests._dialogue import import_all, seed

        nova, other = _project(tmp_path, "nova"), _project(tmp_path, "other")
        _born_in(tmp_path, "nova-root", nova)
        _legacy, reply = _legacy_reply(_SUMMARY, "2026-10-01T06:00:00Z", "torn")
        seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(_SUMMARY)[:48] + "\n", reply]})
        import_all(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        stored = ds.rows_by_identity(tmp_path, 1, reply["ts"])[0]
        assert "Owner words torn" not in _texts(tmp_path, nova)
        assert "chat_reply_target_unreadable" in _read(tmp_path, nova)[1]["window"]["truncated_by"]
        # The repair: the target's exact row is stored again, as an older body or a restore writes it. No cache is
        # cleared and nothing restarts: the next reads decide the Reply again.
        ds.append(tmp_path, "chat", dict(_SUMMARY), appearances=None)
        assert "Owner words torn" in _texts(tmp_path, nova) and "Owner words torn" in _texts(tmp_path, 1)
        assert "chat_reply_target_unreadable" not in _read(tmp_path, nova)[1]["window"]["truncated_by"]
        assert "Owner words torn" not in _texts(tmp_path, other)
        assert "Owner words torn" in _room_rows(tmp_path, nova)
        source = read_room_source(tmp_path, nova)
        assert "Owner words torn" in [row.get("text") for row in source["rows"]]
        assert "reply_target_unreadable" not in _gap_kinds(source["coverage"]["chat"])
        # The existing catch-up derives the row again: its gap keys of both prefixes go, the keys of its found home stay.
        assert {"gap:task:nova-root", "gap2:task:nova-root"} <= _index_keys(tmp_path, stored.seq)
        assert room_appearances.owed(tmp_path) and room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        keys = _index_keys(tmp_path, stored.seq)
        assert not [key for key in keys if key.startswith(("gap:", "gap2:"))] and "task:nova-root" in keys
        assert "Owner words torn" in _texts(tmp_path, nova)
        assert ds.row_at(tmp_path, "chat", stored.seq).row == stored.row  # the owner's row is unchanged

    @pytest.mark.parametrize("target_stream", ["chat", "progress"])
    @pytest.mark.parametrize("elsewhere", [False, True], ids=["reply-in-main", "reply-in-project"])
    def test_an_absent_target_imported_later_joins_its_project_in_the_same_process(self, tmp_path, target_stream, elsewhere):
        """Proven absent is no gap; a backup segment restored into the archive and imported brings the target,
        and the same process shows the Reply in its Project, in history, room reads and memory."""
        from ouroboros import memory_inventory as mi, room_appearances, room_messages
        from tests._dialogue import import_all, seed

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        written = _project(tmp_path, "other") if elsewhere else 1
        _legacy, reply = _legacy_reply(_SUMMARY, "2026-10-02T06:00:00Z", "restored", chat_id=written)
        seed(tmp_path, archives={"chat_20261002T000000.jsonl": [reply]})
        import_all(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        assert room_messages.run(tmp_path, lambda: False)["state"] == "done"
        assert not room_messages.read(tmp_path)[0].get(nova)
        stored = ds.rows_by_identity(tmp_path, written, reply["ts"])[0]
        assert "Owner words restored" not in _texts(tmp_path, nova)
        assert "chat_reply_target_unreadable" not in _read(tmp_path, nova)[1]["window"]["truncated_by"]
        assert mi.rooms_of_row(mi.row_meta(stored.row), mi.membership_facts(tmp_path)) == {str(written)}
        seed(tmp_path, archives={f"{target_stream}_20261001T000000.jsonl": [dict(_SUMMARY)]})
        import_all(tmp_path)  # the replan finds the restored segment and imports it
        assert ds.rows_by_identity(tmp_path, 1, _SUMMARY["ts"], stream=target_stream)
        assert room_appearances.due(tmp_path, {}, {}, False)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        assert room_messages.read(tmp_path)[0][nova] == reply["ts"]
        assert "Owner words restored" in _texts(tmp_path, nova)
        assert "Owner words restored" in _room_rows(tmp_path, nova)
        assert mi.rooms_of_row(mi.row_meta(stored.row), mi.membership_facts(tmp_path)) == {str(written), str(nova)}
        assert ds.row_at(tmp_path, "chat", stored.seq).row == stored.row

    def test_a_target_in_a_planned_segment_is_never_cached_absent_and_is_found_once_imported(self, tmp_path, monkeypatch):
        """The stream ends are the cache's change counter, and the archive import fills intervals planned before it
        without moving them. While such a segment waits no read can decide its rows absent (the store answers
        importing and nothing is kept), and a read whose lookup the import's end overtakes looks again before it
        keeps an absence, so the import leaves no stale decision. A segment restored later is placed past the ends
        and imported by the replan itself: the ends move then."""
        from ouroboros import dialogue_import, room_membership
        from ouroboros.projects_registry import RoomResolver
        from ouroboros.store import StoreMigrating
        from tests._dialogue import import_all, seed

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        legacy, reply = _legacy_reply(_SUMMARY, "2026-10-02T06:00:00Z", "planned")
        older, newer = "chat_20261001T000000.jsonl", "chat_20261002T000000.jsonl"
        seed(tmp_path, archives={older: [dict(_SUMMARY)], newer: [reply]})
        dialogue_import.cutover(tmp_path)  # both planned: the stream's end already lies past both
        planned = room_membership._stream_ends(tmp_path)
        assert dialogue_import.import_segment(tmp_path, "chat", newer)["status"] == "done"  # newest first, as the job
        with pytest.raises(StoreMigrating):
            room_membership._saved_target(RoomResolver(tmp_path), legacy)
        assert (str(tmp_path), legacy["address"]) not in room_membership._SAVED_TARGETS
        looked, overtaken = ds.rows_by_identity, []

        def lookup(*args, **kwargs):  # the job imports the last segment right after this read's first lookup
            rows = looked(*args, **kwargs)
            if not overtaken:
                overtaken.append(True)
                import_all(tmp_path)
            return rows

        with monkeypatch.context() as racing:
            racing.setattr(ds, "rows_by_identity", lookup)
            assert room_membership._saved_target(RoomResolver(tmp_path), legacy)[0] == room_membership.TARGET_WORK
        assert overtaken and not dialogue_import.pending_segments(tmp_path)
        assert room_membership._stream_ends(tmp_path) == planned  # the import filled the planned interval in place
        assert room_membership._saved_target(RoomResolver(tmp_path), legacy)[0] == room_membership.TARGET_WORK

    def test_a_same_time_row_beside_unreadable_lines_is_no_proof_the_target_is_absent(self, tmp_path):
        """``chat_references.resolve_history_row``'s rule: another row at the target's chat and time, with
        unreadable lines in the stream, proves nothing; the Reply's Projects disclose the gap."""
        from ouroboros import room_appearances
        from ouroboros.room_membership import TARGET_UNKNOWN, _saved_target
        from ouroboros.projects_registry import RoomResolver
        from tests._dialogue import import_all, seed

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        sibling = {**_SUMMARY, "type": "task_summary", "text": "Another row of the same second."}
        legacy, reply = _legacy_reply(_SUMMARY, "2026-10-01T06:00:00Z", "beside")
        seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(_SUMMARY)[:48] + "\n", sibling, reply]})
        import_all(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        assert _saved_target(RoomResolver(tmp_path), legacy)[0] == TARGET_UNKNOWN
        assert "chat_reply_target_unreadable" in _read(tmp_path, nova)[1]["window"]["truncated_by"]
        assert "Owner words beside" not in _texts(tmp_path, nova)

    def test_a_gap_is_disclosed_only_where_the_reply_could_be_but_is_not_shown(self, tmp_path):
        """A Reply written in a Project to an unreadable target of that Project's work is shown where it was
        written: no gap there. The other Project its saved reference names is where it could be missing."""
        from ouroboros import room_appearances
        from tests._dialogue import import_all, seed

        nova, other = _project(tmp_path, "nova"), _project(tmp_path, "other")
        _bound(tmp_path, "nova-work", "nova", nova)
        target = {"ts": "2026-10-01T05:00:00Z", "direction": "out", "chat_id": other, "task_id": "nova-work",
                  "text": "Spoken in Other."}
        _legacy, reply = _legacy_reply(target, "2026-10-01T06:00:00Z", "inside", chat_id=nova)
        seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(target)[:40] + "\n", reply]})
        import_all(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        assert "Owner words inside" in _texts(tmp_path, nova)
        assert "chat_reply_target_unreadable" not in _read(tmp_path, nova)[1]["window"]["truncated_by"]
        assert "chat_reply_target_unreadable" in _read(tmp_path, other)[1]["window"]["truncated_by"]
        assert "Owner words inside" not in _texts(tmp_path, other)

    def test_a_target_not_found_is_read_again_only_after_the_store_moved(self, tmp_path, monkeypatch):
        """The bound of the recovery: a found target is read again only when a chat text was revised since;
        one not found, also when a stream's end moved (an append, a planned segment): never on every read.
        Each stream resolves once per miss; resolve_row itself rechecks after import coverage."""
        from ouroboros import chat_chain, room_membership
        from ouroboros.projects_registry import RoomResolver

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        ds.append(tmp_path, "chat", dict(_SUMMARY))
        found, _ = _legacy_reply(_SUMMARY, "2026-10-01T06:00:00Z", "found")
        missing, _ = _legacy_reply({**_SUMMARY, "text": "never stored"}, "2026-10-01T06:01:00Z", "missing")
        reads = []
        real = chat_chain.resolve_row
        def resolve(root, address, *, stream):
            reads.append((address, stream))
            return real(root, address, stream=stream)

        monkeypatch.setattr(chat_chain, "resolve_row", resolve)
        hit = [(found["address"], "chat")]
        miss = [(missing["address"], stream) for stream in ("chat", "progress")]
        rooms = RoomResolver(tmp_path)
        for _ in range(3):
            assert room_membership._saved_target(rooms, found)[0] == room_membership.TARGET_WORK
            assert room_membership._saved_target(rooms, missing)[0] == room_membership.TARGET_ABSENT
        assert reads == hit + miss
        later = ds.append(tmp_path, "chat", {"ts": "2026-10-01T07:00:00Z", "direction": "out", "chat_id": 1, "text": "later"})
        for _ in range(3):
            room_membership._saved_target(rooms, found)
            room_membership._saved_target(rooms, missing)
        assert reads == hit + miss * 2
        ds.revise_text(tmp_path, "chat", later.seq, "later, as corrected")  # any row's address may answer anew
        for _ in range(3):
            assert room_membership._saved_target(rooms, found)[0] == room_membership.TARGET_WORK
            assert room_membership._saved_target(rooms, missing)[0] == room_membership.TARGET_ABSENT
        assert reads == hit + miss * 2 + hit + miss

    def test_a_revised_target_is_decided_at_its_exact_address_now_by_a_running_and_a_new_process(self, tmp_path):
        """Owner decision 2026-11-11: a Reply whose room its target row decides (one saved without
        ``target_home``, or with a private contact's old "none") is shown where that exact address answers now.
        A target whose text was revised answers another address, so its Reply stays only where it was written
        (Main here); one whose text is back puts it in its Project again; a target no one revised keeps it there.
        This process decided every target before the revisions and answers as an interpreter started after them."""
        from ouroboros import memory_inventory as mi, room_appearances
        from ouroboros.chat_references import reference_from_row

        nova = _project(tmp_path, "nova")
        _born_in(tmp_path, "nova-root", nova)
        private = {"direction": "out", "type": "main_notice",
                   "presence_contact": {"task_id": "nova-root", "binding_id": "b", "source_event_id": "e"}}
        targets, replies = {}, {}
        for minute, (name, fields) in enumerate((("kept", {}), ("revised", {}), ("restored", {}), ("contact", private))):
            row = {**_SUMMARY, "ts": f"2026-10-01T05:0{minute}:00Z", "text": f"Nova said {name}.", **fields}
            targets[name] = ds.append(tmp_path, "chat", row, appearances=None)
            _legacy, reply = _legacy_reply(row, f"2026-10-01T06:0{minute}:00Z", name)
            if fields:  # the stamp an older rule gave a Reply to private contact
                reply["reply_to"] = {**reference_from_row(row), "target_home": "none"}
            replies[name] = ds.append(tmp_path, "chat", reply, appearances=None).seq
        ds.revise_text(tmp_path, "chat", targets["restored"].seq, "Nova said restored, as corrected.")
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"

        def here():
            facts = mi.membership_facts(tmp_path)
            return {name: sorted(mi.rooms_of_row(mi.row_meta(ds.row_at(tmp_path, "chat", seq).row), facts))
                    for name, seq in replies.items()}

        def shown(chat):
            return {name for name in replies if f"Owner words {name}" in _texts(tmp_path, chat)}

        main, both = ["1"], sorted(["1", str(nova)])
        assert here() == {"kept": both, "revised": both, "restored": main, "contact": both}
        assert shown(nova) == {"kept", "revised", "contact"}
        # Text revisions alone: no row is stored, no cache is cleared and nothing restarts.
        for name in ("revised", "contact"):
            ds.revise_text(tmp_path, "chat", targets[name].seq, f"Nova said {name}, as corrected.")
        ds.revise_text(tmp_path, "chat", targets["restored"].seq, targets["restored"].row["text"])
        now = {"kept": both, "revised": main, "restored": both, "contact": main}
        assert _fresh_rooms(tmp_path, replies) == now
        assert here() == now
        assert shown(nova) == {"kept", "restored"} and shown(1) == set(replies)  # Main keeps every one
        assert {name for name in replies if f"Owner words {name}" in _room_rows(tmp_path, nova)} == {"kept", "restored"}


def _fresh_rooms(root, seqs):
    """The rooms an interpreter started now puts the chat rows at ``seqs`` in: it remembers nothing this
    process decided (``memory_inventory.rooms_of_row``, the rule every reader shares)."""
    import pathlib
    import sys

    from tests.group_run import run_in_group

    script = ("import json, sys\n"
              "from ouroboros import dialogue_store as ds, memory_inventory as mi\n"
              "root, seqs = sys.argv[1], json.loads(sys.argv[2])\n"
              "facts = mi.membership_facts(root)\n"
              "print(json.dumps({name: sorted(mi.rooms_of_row(mi.row_meta(ds.row_at(root, 'chat', seq).row), facts))"
              " for name, seq in seqs.items()}))\n")
    done = run_in_group([sys.executable, "-c", script, str(root), json.dumps(seqs)], timeout=300,
                        cwd=pathlib.Path(__file__).resolve().parents[1])
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_saved_reply_in_memory_agrees_with_history_and_evidence(tmp_path):
    """The memory inventory projects the reference fields the room rule reads, the saved target's address
    included: a readable saved target puts the Reply in its Project for history, room reads, evidence and
    the whole-mind inventory alike; a refusal's Reply stays Main's in every one of them."""
    from ouroboros import memory_inventory as mi, room_appearances
    from ouroboros.dialogue_evidence import read_room_source

    nova = _project(tmp_path, "nova")
    _born_in(tmp_path, "nova-root", nova)
    refusal = {**_SUMMARY, "ts": "2026-10-01T05:01:00Z", "type": "task_not_started", "text": "Not started"}
    for row in (_SUMMARY, refusal):
        ds.append(tmp_path, "chat", dict(row), appearances=None)
    receipts = {}
    for name, target, ts in (("summary", _SUMMARY, "2026-10-01T06:00:00Z"), ("refusal", refusal, "2026-10-01T06:01:00Z")):
        _legacy, reply = _legacy_reply(target, ts, name)
        receipts[name] = ds.append(tmp_path, "chat", reply, appearances=None)
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    facts = mi.membership_facts(tmp_path)
    memory = {name: mi.rooms_of_row(mi.row_meta(ds.row_at(tmp_path, "chat", receipt.seq).row), facts)
              for name, receipt in receipts.items()}
    assert memory == {"summary": {"1", str(nova)}, "refusal": {"1"}}
    evidence = [row.get("text") for row in read_room_source(tmp_path, nova)["rows"]]
    for readers in (_texts(tmp_path, nova), _room_rows(tmp_path, nova), evidence):
        assert "Owner words summary" in readers and "Owner words refusal" not in readers


def test_memory_uses_one_reply_version_for_many_legacy_targets_and_rechecks_a_race(tmp_path, monkeypatch):
    from ouroboros import memory_inventory as mi, room_membership as membership
    from ouroboros.chronicle_store import ChronicleStore

    nova = _project(tmp_path, "nova")
    _born_in(tmp_path, "nova-root", nova)
    ChronicleStore(tmp_path).ensure_activated()
    count = 15
    targets = []
    for minute in range(count):
        row = {**_SUMMARY, "ts": f"2026-10-01T05:{minute:02d}:00Z", "text": f"Nova said {minute}."}
        targets.append(ds.append(tmp_path, "chat", row, appearances=None))
        _legacy, reply = _legacy_reply(row, f"2026-10-01T06:{minute:02d}:00Z", str(minute))
        ds.append(tmp_path, "chat", reply, appearances=None)

    def view():
        return [entry[0] for entry in mi.open_rows_by_room(tmp_path, gaps={})[str(nova)]
                if entry[1].get("reply_to")]

    original = membership._text_revision
    reads = []
    monkeypatch.setattr(membership, "_text_revision", lambda root: reads.append(root) or original(root))
    original_ends = membership._stream_ends
    end_reads = []
    monkeypatch.setattr(membership, "_stream_ends",
                        lambda root: end_reads.append(root) or original_ends(root))
    lookup = membership._target_facts
    progress = []

    def append_after_first_lookup(rooms, ref):
        result = lookup(rooms, ref)
        if not progress:
            progress.append(ds.append(tmp_path, "progress", {
                "ts": "2026-10-01T06:59:00Z", "chat_id": 1, "text": "Unrelated progress.",
            }))
        return result

    with monkeypatch.context() as overlap:
        overlap.setattr(membership, "_target_facts", append_after_first_lookup)
        both = view()
    assert len(progress) == 1
    assert len(both) == count and len(reads) == 2
    assert len(end_reads) == 1  # one shared pair of stream-end reads for the whole batch
    with monkeypatch.context() as override:
        override.setattr(membership, "capture_reply_targets", lambda _rooms, read: read())
        reads.clear()
        end_reads.clear()
        assert view() == both and len(reads) == 2 * count and not end_reads  # found: no pair at all

    raced = []

    def edit_after_first_lookup(rooms, ref):
        result = lookup(rooms, ref)
        if not raced:
            raced.append(True)
            ds.revise_text(tmp_path, "chat", targets[0].seq, "Different target bytes.")
        return result

    monkeypatch.setattr(membership, "_target_facts", edit_after_first_lookup)
    assert view() == both[1:]
    assert len(raced) == 1


def test_an_append_during_a_missed_pass_costs_no_second_read_and_a_late_target_joins_the_next_one(
        tmp_path, monkeypatch):
    """A row appended during a whole-view pass is not that read's: the pass's own list is fixed,
    so an unrelated append costs no second read, and only a moved store identity or chat text
    revision re-reads a pass once it has answered. A miss is remembered under the stream ends it
    was read with, so the next read decides it again: a target stored meanwhile joins its work's
    Project then, never a stale absence."""
    from ouroboros import memory_inventory as mi, room_membership as membership
    from ouroboros.chronicle_store import ChronicleStore

    nova = _project(tmp_path, "nova")
    _born_in(tmp_path, "nova-root", nova)
    ChronicleStore(tmp_path).ensure_activated()
    missing = {**_SUMMARY, "ts": "2026-10-01T04:00:00Z", "text": "Initially absent target."}
    legacy, reply = _legacy_reply(missing, "2026-10-01T07:00:00Z", "torn")
    ds.append(tmp_path, "chat", reply, appearances=None)

    def view():
        gaps, quiet = {}, {}
        return mi.open_rows_by_room(tmp_path, gaps=gaps, quiet=quiet), gaps, quiet

    passes = 0
    capture = membership.capture_reply_targets

    def counted_capture(rooms, read):
        def counted():
            nonlocal passes
            passes += 1
            return read()
        return capture(rooms, counted)

    monkeypatch.setattr(membership, "capture_reply_targets", counted_capture)
    lookup, missed, appended = membership._target_facts, [], []

    def progress_after_miss(rooms, ref):
        result = lookup(rooms, ref)
        if ref.get("address") == legacy["address"]:  # strictly the missed ref's own address
            missed.append(result[0])
            if not appended:
                appended.append(ds.append(tmp_path, "progress", {
                    "ts": "2026-10-01T06:59:00Z", "chat_id": 1, "text": "Unrelated progress.",
                }))
        return result

    with monkeypatch.context() as overlap:
        overlap.setattr(membership, "_target_facts", progress_after_miss)
        cold = view()
    assert len(appended) == 1 and passes == 1  # one read call: an append is not this read's
    assert set(missed) == {membership.TARGET_ABSENT}  # the proven miss, at its exact address
    warm = view()
    assert warm == cold and passes == 2  # the warm repeat: the same rows, gaps and quiet

    created = []

    def create_after_miss(rooms, ref):
        result = lookup(rooms, ref)
        if ref.get("address") == legacy["address"] and not created:
            created.append(ds.append(tmp_path, "chat", missing, appearances=None))
        return result

    with monkeypatch.context() as overlap:
        overlap.setattr(membership, "_target_facts", create_after_miss)
        assert view() == cold and passes == 3  # the stored target is no same-read promise
    fresh = view()
    assert passes == 4 and fresh[1] == {}  # the next read decides the miss under the moved ends
    assert "torn" in {meta.get("client_message_id") for _a, meta, _p in fresh[0][str(nova)]}
    facts = mi.membership_facts(tmp_path)
    assert membership._target_facts(facts.rooms, legacy)[0] == membership.TARGET_WORK


def test_a_target_imported_between_two_lookups_of_one_pass_is_not_left_absent_by_a_warm_miss(
        tmp_path, monkeypatch):
    """The cached miss is a fact of the stream ends it was decided under: a planned segment
    imported between two of one pass's lookups moves them and stores the target at its exact
    address, so the later lookup reads the ends again before reusing the miss and finds it --
    as a cold pass and an independent lookup already did."""
    from ouroboros import memory_inventory as mi, room_membership as membership
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import RoomResolver
    from tests._dialogue import import_all, seed

    nova = _project(tmp_path, "nova")
    _born_in(tmp_path, "nova-root", nova)
    ChronicleStore(tmp_path).ensure_activated()
    later = {**_SUMMARY, "ts": "2026-10-01T05:30:00Z", "text": "Target imported between the lookups."}
    _legacy, reply = _legacy_reply(_SUMMARY, "2026-10-01T06:00:00Z", "first")
    later_legacy, later_reply = _legacy_reply(later, "2026-10-01T06:30:00Z", "second")
    for row in (dict(_SUMMARY), reply, later_reply):
        ds.append(tmp_path, "chat", row, appearances=None)
    seed(tmp_path, archives={"progress_20261001T000000.jsonl": [later]})  # planned, not yet imported
    rooms = RoomResolver(tmp_path)
    membership._SAVED_TARGETS.clear()
    assert membership.reply_target(rooms, later_legacy)[0] == membership.TARGET_ABSENT  # the warm miss

    lookup, imported = membership._target_facts, []

    def import_after_the_first_lookup(pass_rooms, ref):
        result = lookup(pass_rooms, ref)
        if ref.get("address") == reply["reply_to"]["address"] and not imported:
            imported.append(True)
            import_all(tmp_path)  # between the two lookups: the target at its exact address
        return result

    monkeypatch.setattr(membership, "_target_facts", import_after_the_first_lookup)
    shown = {meta.get("client_message_id") for _a, meta, _p
             in mi.open_rows_by_room(tmp_path, gaps={})[str(nova)]}
    assert imported and {"first", "second"} <= shown


def test_a_discarded_race_pass_keeps_its_gap_out_of_the_report_and_finishes_quiet_once(tmp_path, monkeypatch):
    """The batching/text-edit race made to bite. A mid-pass ``revise_text`` moves the marks a whole-view
    pass read under. The repair and edit land after ``unknown_target_rooms`` decides a gap but
    before ``capture_reply_targets`` compares the marks. The discarded pass must contribute
    neither its rows nor its gap. The retry already sees the exact target, collects the quiet
    finish once, and the recovered row itself joins the next view."""
    from ouroboros import memory_inventory as mi, room_appearances, room_membership as membership
    from ouroboros.chat_references import reference_from_row
    from ouroboros.chronicle_store import ChronicleStore
    from tests._dialogue import import_all, seed

    nova = _project(tmp_path, "nova")
    _born_in(tmp_path, "nova-root", nova)
    target = {**_SUMMARY, "client_message_id": "repaired-target"}
    legacy = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
    reply = {"ts": "2026-10-01T06:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "torn",
             "text": "Owner words torn", "reply_to": legacy}
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(target)[:48] + "\n", reply]})
    import_all(tmp_path)
    ChronicleStore(tmp_path).ensure_activated()
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    ds.append(tmp_path, "chat", {"ts": "2026-10-01T05:30:00Z", "direction": "system", "chat_id": 1,
                                 "task_id": "nova-root", "type": "task_summary", "text": "Done quietly.",
                                 "client_message_id": "quiet-done", "wake_silent": True,
                                 "quiet_effective": True})
    decoy = ds.append(tmp_path, "chat", {"ts": "2026-10-01T06:30:00Z", "direction": "in", "chat_id": 1,
                                         "client_message_id": "decoy", "text": "An editable Main row."})

    def view():
        gaps, quiet = {}, {}
        return mi.open_rows_by_room(tmp_path, gaps=gaps, quiet=quiet), gaps, quiet

    def ids(view, room):
        return [meta.get("client_message_id") for _address, meta, _pos in view.get(str(room), [])]

    cold, gaps, _quiet = view()
    assert gaps == {str(nova): {"reply_target_unreadable"}}  # the standing gap of the unreadable target
    assert ids(cold, nova) == ["quiet-done"]  # its Project holds the quiet Done, not the Reply
    assert "torn" in ids(cold, 1) and "torn" not in ids(cold, nova)

    real_unknown, moved, passes = membership.unknown_target_rooms, [], []
    real_capture = membership.capture_reply_targets

    def repair_and_edit_after_gap(row, project_chat_ids, rooms):
        # A repair before this lookup would be visible to the gap check even within the pass.
        result = real_unknown(row, project_chat_ids, rooms)
        if not moved and (row.get("reply_to") or {}).get("address") == legacy["address"]:
            assert result == {nova}
            moved.append(True)
            ds.append(tmp_path, "chat", dict(target), appearances=None)  # the repair: its exact row again
            ds.revise_text(tmp_path, "chat", decoy.seq, "An edited Main row.")  # the edit that discards the pass
        return result

    def recording_capture(rooms, read):
        def recording():
            result = read()
            passes.append(result)
            return result
        return real_capture(rooms, recording)

    with monkeypatch.context() as race:
        race.setattr(membership, "unknown_target_rooms", repair_and_edit_after_gap)
        race.setattr(membership, "capture_reply_targets", recording_capture)
        raced, raced_gaps, raced_quiet = view()
    assert len(moved) == 1 and len(passes) == 2  # one discarded pass, one retry under the moved marks
    assert passes[0][2] == {nova}  # the discarded pass decided its gap before the repair landed
    assert "repaired-target" not in ids(passes[0][0], nova)  # its row list was fixed at its start
    assert "torn" in ids(raced, nova)  # the report is the retry's own, never the discarded pass's
    assert raced_gaps == {}  # the retry resolves live: the repair is honored, no stale gap survives it
    assert [meta.get("client_message_id") for _a, meta, _p in raced_quiet[str(nova)]] == ["quiet-done"]
    fresh, gaps, quiet = view()
    assert gaps == {}  # the recovered exact address closes the gap for the fresh read
    assert "torn" in ids(fresh, nova) and "torn" in ids(fresh, 1)
    assert "repaired-target" in ids(fresh, 1)  # the recovered row stands where every reader finds it
    assert [meta.get("client_message_id") for _a, meta, _p in quiet[str(nova)]] == ["quiet-done"]  # once


def test_a_same_path_store_replacement_is_decided_by_identity_alone_not_by_stale_cached_answers(tmp_path):
    """A backup restored over the live path is a different store at the same address: a saved target's
    decision is a fact of the file it was read from (``store.file_identity``), never of the path. The
    replacement keeps every other mark equal -- the same chat text revision, the same ends of both
    streams -- so the identity is the only thing that moved: the target's exact address answers before
    the swap and no longer after, while the cache still holds the found answer under the old file,
    which is exactly what a stale cache would have returned."""
    import os

    from ouroboros import chat_chain, room_membership as membership, store
    from ouroboros.chat_references import reference_from_row
    from ouroboros.projects_registry import RoomResolver

    target_text, filler_text = "Target of the live store.", "Backup filler row stands."
    assert len(target_text) == len(filler_text)  # the streams' ends are byte coordinates: equal rows, equal ends

    def a_store(root, first_row):
        nova = _project(root, "nova")
        _born_in(root, "nova-root", nova)
        target = {**_SUMMARY, "text": target_text}
        legacy = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
        reply = {"ts": "2026-10-01T06:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "swap",
                 "text": "Owner words swap", "reply_to": legacy}
        ds.append(root, "chat", first_row, appearances=None)
        ds.append(root, "chat", reply, appearances=None)
        return legacy

    live, backup = tmp_path / "live", tmp_path / "backup"
    live.mkdir()
    backup.mkdir()
    target = {**_SUMMARY, "text": target_text}
    filler = {**_SUMMARY, "ts": "2026-10-01T04:00:00Z", "text": filler_text}
    legacy = a_store(live, dict(target))
    assert a_store(backup, filler) == legacy
    rooms = RoomResolver(live)
    membership._SAVED_TARGETS.clear()
    identity = membership._store_identity(live)
    assert membership.reply_target(rooms, legacy) == (membership.TARGET_WORK, "nova-root", 1)
    assert chat_chain.resolve_row(live, legacy["address"], stream="chat")[0]["text"] == target_text
    revision, ends = membership._text_revision(live), membership._stream_ends(live)
    assert (membership._text_revision(backup), membership._stream_ends(backup)) == (revision, ends)
    store.close_connections_under(tmp_path)  # Windows: no cached handle stays open over a replaced file
    live_path, backup_path = ds.path(live), ds.path(backup)
    os.replace(backup_path, live_path)
    assert membership._store_identity(live) != identity  # a different file at the same path
    assert (membership._text_revision(live), membership._stream_ends(live)) == (revision, ends)  # only identity moved
    held = membership._SAVED_TARGETS[(str(live), legacy["address"])]
    assert held[0][0] == membership.TARGET_WORK and held[1] == identity  # the stale answer is still cached
    assert not chat_chain.resolve_row(live, legacy["address"], stream="chat")[0]  # the address answers no more
    assert membership.reply_target(rooms, legacy) == (membership.TARGET_ABSENT, "nova-root", 1)


def test_a_store_replaced_inside_a_captured_pass_is_answered_from_the_replaced_file(
        tmp_path, monkeypatch):
    """A backup restored over the live path between two of one pass's lookups keeps the text
    revision and both streams' ends equal: the file identity is the only mark that moved, and
    the pass is discarded -- its row list never reaches a reader -- so the retry answers live
    off the replaced store and the Project's returned rows reflect the replacement."""
    import os

    from ouroboros import memory_inventory as mi, room_membership as membership, store
    from ouroboros.chat_references import reference_from_row
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.projects_registry import RoomResolver

    target_text, filler_text = "Target of the live store.", "Backup filler row stands."
    assert len(target_text) == len(filler_text)  # the ends are byte coordinates: equal rows, equal ends
    live, backup = tmp_path / "live", tmp_path / "backup"
    live.mkdir()
    backup.mkdir()
    nova = _project(live, "nova")
    _born_in(live, "nova-root", nova)
    ChronicleStore(live).ensure_activated()
    target = {**_SUMMARY, "text": target_text}
    legacy = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
    reply = {"ts": "2026-10-01T06:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "swap",
             "text": "Owner words swap", "reply_to": legacy}
    filler = {**_SUMMARY, "ts": "2026-10-01T04:00:00Z", "text": filler_text}
    for root, first in ((live, dict(target)), (backup, filler)):
        ds.append(root, "chat", first, appearances=None)
        ds.append(root, "chat", dict(reply), appearances=None)
    membership._SAVED_TARGETS.clear()
    assert membership.reply_target(RoomResolver(live), legacy)[0] == membership.TARGET_WORK  # cached live
    revision, ends = membership._text_revision(live), membership._stream_ends(live)
    assert (membership._text_revision(backup), membership._stream_ends(backup)) == (revision, ends)

    lookup, swapped = membership._target_facts, []

    def restore_after_the_first_lookup(pass_rooms, ref):
        result = lookup(pass_rooms, ref)
        if ref.get("address") == legacy["address"] and not swapped:
            swapped.append(True)
            store.close_connections_under(tmp_path)  # Windows: no cached handle over a replaced file
            os.replace(ds.path(backup), ds.path(live))  # a restore: the same rooms, another store
        return result

    with monkeypatch.context() as race:
        race.setattr(membership, "_target_facts", restore_after_the_first_lookup)
        raced = mi.open_rows_by_room(live, gaps={})
    assert swapped
    shown = {meta.get("client_message_id") for _a, meta, _p in raced.get(str(nova), [])}
    assert "swap" not in shown  # the returned rows reflect the replaced store, never the stale pass
    assert "swap" in {meta.get("client_message_id") for _a, meta, _p in raced["1"]}
    assert (membership._text_revision(live), membership._stream_ends(live)) == (revision, ends)  # only identity moved


def test_two_legacy_references_to_one_unreadable_address_use_only_their_own_fallbacks_in_either_order(tmp_path):
    """Two Replies an older body saved to the same unreadable exact address -- one reference carrying
    its target's task, the other naming only a room -- share one decision at that address, but each
    reference's own fallback is the only thing it may join: the task's room for one, the named chat
    for the other, never the other's, whichever is decided first and in either order."""
    from ouroboros import memory_inventory as mi, room_membership as membership
    from ouroboros.chat_references import reference_from_row
    from tests._dialogue import import_all, seed

    nova, beta = _project(tmp_path, "nova"), _project(tmp_path, "beta")
    _born_in(tmp_path, "nova-root", nova)
    target = {**_SUMMARY}
    legacy = {key: value for key, value in reference_from_row(target).items() if key != "target_home"}
    with_task = {**legacy, "task_id": "nova-root", "chat_id": 1}
    without_task = {key: value for key, value in legacy.items() if key != "task_id"}
    without_task["chat_id"] = beta
    reply = {"ts": "2026-10-01T06:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "shared",
             "text": "Owner words shared", "reply_to": with_task}
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(target)[:48] + "\n", reply]})
    import_all(tmp_path)
    facts = mi.membership_facts(tmp_path)

    def could_join(ref):
        row = {"ts": "2026-10-01T06:30:00Z", "direction": "in", "chat_id": 1, "text": "Owner words",
               "reply_to": ref}
        return membership.unknown_target_rooms(row, facts.project_chat_ids, facts.rooms)

    assert membership._saved_target(facts.rooms, with_task)[0] == membership.TARGET_UNKNOWN
    cases = ((with_task, frozenset({nova})), (without_task, frozenset({beta})))
    for first, second in (cases, tuple(reversed(cases))):
        membership._SAVED_TARGETS.clear()  # each order is decided from a cold cache
        assert could_join(first[0]) == first[1] and could_join(second[0]) == second[1]


def test_an_unreadable_target_is_a_gap_of_its_projects_memory_and_evidence_reads(tmp_path):
    """History, room reads, evidence and the memory view name the same gap for the Projects the Reply could
    join, and only for them; rows not derived yet are a gap of the indexed reads too."""
    from ouroboros import chat_chain, room_appearances
    from ouroboros.dialogue_evidence import read_room_source
    from tests._dialogue import import_all, seed

    nova, other = _project(tmp_path, "nova"), _project(tmp_path, "other")
    _born_in(tmp_path, "nova-root", nova)
    _legacy, reply = _legacy_reply(_SUMMARY, "2026-10-01T06:00:00Z", "torn")
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(_SUMMARY)[:48] + "\n", reply]})
    import_all(tmp_path)
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    for chat, expected in ((nova, {"reply_target_unreadable"}), (other, set())):
        gaps: set = set()
        list(chat_chain.room_rows(tmp_path, chat, gaps=gaps))
        assert gaps == expected
        assert _gap_kinds(read_room_source(tmp_path, chat)["coverage"]["chat"]) & {"reply_target_unreadable"} == expected
    # An older body's notice above the mark: the indexed reads say so until the job derives it.
    ds.append(tmp_path, "chat", {"ts": "2026-10-02T00:00:00Z", "direction": "out", "chat_id": 1, "task_id": "nova-root",
                                 "type": "main_notice", "text": "Old Nova notice."}, feed=True, appearances=None)
    gaps = set()
    list(chat_chain.room_rows(tmp_path, nova, gaps=gaps))
    assert gaps == {"reply_target_unreadable", "appearances_deriving"}
    assert "appearances_deriving" in _gap_kinds(read_room_source(tmp_path, nova)["coverage"]["chat"])
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
    gaps = set()
    assert "Old Nova notice." in [entry.row.get("text") for entry in chat_chain.room_rows(tmp_path, nova, gaps=gaps)]
    assert gaps == {"reply_target_unreadable"}


def test_the_memory_view_names_the_gap_of_a_room_a_reply_could_belong_to(tmp_path):
    """The whole-mind inventory reads every open row: a Reply whose saved target cannot be read is Main's
    there, and the Project it could join says its open rows may lack it, in the room's standing facts."""
    from ouroboros import dialogue_store, memory_inventory as mi
    from tests import _memory_inventory_shared as shared
    from tests._memory_view_context import room_text

    rooms = shared.world(tmp_path)  # its stream holds a torn line: an absent target is unknown there
    alpha, beta = rooms["alpha"], rooms["beta"]
    target = {"ts": "2026-09-04T00:00:00+00:00", "direction": "system", "chat_id": 1, "task_id": "bound",
              "type": "project_completion_summary", "text": "Bound work finished."}
    _legacy, reply = _legacy_reply(target, "2026-09-04T00:01:00+00:00", "unknown-target")
    dialogue_store.append(tmp_path, "chat", reply)
    gaps: dict = {}
    by_room = mi.open_rows_by_room(tmp_path, gaps=gaps)
    assert gaps == {str(alpha): {"reply_target_unreadable"}}
    assert "unknown-target" not in [meta.get("client_message_id") for _a, meta, _p in by_room.get(str(alpha), [])]
    assert "unknown-target" in [meta.get("client_message_id") for _a, meta, _p in by_room["1"]]
    def head(chat):  # the room's standing facts close its section, after what is open there
        lines = room_text(tmp_path, {"id": f"turn-{chat}", "chat_id": chat}).splitlines()
        return lines[lines.index("### This room now") + 1]

    assert "incomplete: a Reply whose target cannot be read may belong here" in head(alpha), head(alpha)
    assert "cannot be read" not in head(beta)
    # The target stored again: the same process puts the Reply in its Project and the gap closes.
    dialogue_store.append(tmp_path, "chat", target)
    gaps = {}
    assert str(alpha) in {room for room, entries in mi.open_rows_by_room(tmp_path, gaps=gaps).items()
                          if any(meta.get("client_message_id") == "unknown-target" for _a, meta, _p in entries)}
    assert gaps == {}
    assert "cannot be read" not in head(alpha)


class TestContactRepliesPass:
    """Replies saved while a Reply to private Presence contact was stamped "none" (owner choice: every such old
    direct Reply) follow its work once its exact target proves that contact: the job's one-time pass in the
    existing index, under the one decision membership reads (``room_membership.reply_target``). The owner's row,
    its address and every room's revision stay as they were; any other "none" stays none."""

    CONTACT = {"task_id": "nova-root", "binding_id": "place-1", "source_event_id": "evt-1"}

    def _store_of_an_older_body(self, root):
        """Rows a body before this rule wrote: its stamps, its (empty) keys, the mark past them, no pass."""
        from ouroboros.chat_references import reference_from_row

        nova, _place_room = _project(root, "nova"), 1_234_567
        _born_in(root, "nova-root", nova)
        _born_in(root, "place-root", _place_room)
        targets = {
            "private": {"direction": "out", "type": "main_notice", "task_id": "nova-root", "presence_contact": self.CONTACT},
            "question": {"direction": "out", "type": "quiz", "task_id": "nova-root",
                         "quiz": {"quiz_id": "q1", "question": "May I?", "presence_contact": self.CONTACT}},
            "placeless": {"direction": "out", "type": "main_notice", "task_id": "place-root",
                          "presence_contact": {**self.CONTACT, "task_id": "place-root"}},
            "ordinary": {"direction": "out", "type": "main_notice", "task_id": "nova-root"},
            "refusal": {"direction": "system", "type": "task_not_started", "task_id": "nova-root"},
        }
        replies = {}
        for index, (name, fields) in enumerate(targets.items()):
            target = {"ts": f"2026-10-28T05:0{index}:00Z", "chat_id": 1, "text": f"target {name}", **fields}
            ds.append(root, "chat", target, feed=True, appearances=[])
            ref = {**reference_from_row(target), "target_home": "none"}  # the older rule's stamp, also for "ordinary"
            row = {"ts": f"2026-10-28T06:0{index}:00Z", "direction": "in", "chat_id": 1, "client_message_id": name,
                   "text": f"Owner words {name}", "reply_to": ref}
            replies[name] = ds.append(root, "chat", row, feed=True, appearances=[])
        with ds.transaction(root, write=True) as conn:  # an older body's store never names the pass
            conn.execute("DELETE FROM meta WHERE key='room_appearances_contact_replies'")
        from ouroboros import room_membership
        room_membership._SAVED_TARGETS.clear()
        return nova, replies

    def test_an_interrupted_pass_resumes_and_a_second_pass_changes_nothing(self, tmp_path, monkeypatch):
        from ouroboros import room_appearances

        nova, replies = self._store_of_an_older_body(tmp_path)
        bodies = {name: ds.row_at(tmp_path, "chat", receipt.seq) for name, receipt in replies.items()}
        revisions = {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)}
        assert room_appearances.mark(tmp_path) == ds.stream_end(tmp_path, "chat") and room_appearances.owed(tmp_path)
        assert not {"Owner words private", "Owner words question"} & set(_texts(tmp_path, nova))
        assert "chat_appearances_deriving" in _read(tmp_path, nova)[1]["window"]["truncated_by"]  # absent: said so
        monkeypatch.setattr(room_appearances, "_BATCH", 1)
        assert room_appearances.run(tmp_path, lambda: True)["state"] == "pending"  # cut short after one row
        cut = ds.meta(tmp_path, ds.APPEARANCES_CONTACT_REPLIES)
        assert 0 < cut["next"] < cut["upper"] == ds.stream_end(tmp_path, "chat") and room_appearances.owed(tmp_path)
        assert "chat_appearances_deriving" in _read(tmp_path, nova)[1]["window"]["truncated_by"]  # still unfinished
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done" and not room_appearances.owed(tmp_path)
        assert "chat_appearances_deriving" not in _read(tmp_path, nova)[1]["window"]["truncated_by"]
        keys = {name: _index_keys(tmp_path, receipt.seq) for name, receipt in replies.items()}
        assert keys == {"private": {f"room:{nova}", "task:nova-root"}, "question": {f"room:{nova}", "task:nova-root"},
                        "placeless": {"task:place-root"}, "ordinary": set(), "refusal": set()}
        project = set(_texts(tmp_path, nova))
        assert {"Owner words private", "Owner words question"} <= project
        assert not {"Owner words placeless", "Owner words ordinary", "Owner words refusal"} & project
        assert {f"Owner words {name}" for name in replies} <= set(_texts(tmp_path, 1))  # Main keeps every one
        index = self._index(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False) == {"state": "done", "items": 0}
        assert self._index(tmp_path) == index
        for name, receipt in replies.items():  # the owner's row, its address and coordinate are unchanged
            after = ds.row_at(tmp_path, "chat", receipt.seq)
            assert (after.row, after.length) == (bodies[name].row, bodies[name].length)
            assert format_address(row_address(after.row)) == format_address(row_address(receipt.row))
        assert {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)} == revisions  # no unread arrival

    def test_live_membership_and_the_memory_inventory_read_the_same_decision_before_the_index_does(self, tmp_path):
        from ouroboros import memory_inventory as mi
        from ouroboros.projects_registry import RoomResolver, reserved_project_chat_ids
        from ouroboros.room_membership import row_rooms

        nova, replies = self._store_of_an_older_body(tmp_path)
        projects, rooms, facts = reserved_project_chat_ids(tmp_path), RoomResolver(tmp_path), mi.membership_facts(tmp_path)
        rows = {name: ds.row_at(tmp_path, "chat", receipt.seq).row for name, receipt in replies.items()}
        expected = {"private": {1, nova}, "question": {1, nova}, "placeless": {1}, "ordinary": {1}, "refusal": {1}}
        assert {name: row_rooms(1, row, projects, rooms) for name, row in rows.items()} == expected
        # The model's memory reads the stored facts of a row (``row_meta``), not its body: the same rooms.
        assert {name: mi.rooms_of_row(mi.row_meta(row), facts) for name, row in rows.items()} == {
            name: {str(chat) for chat in chats} for name, chats in expected.items()}

    def test_a_none_stamped_reply_whose_target_is_unreadable_is_a_gap_where_its_work_lives(self, tmp_path):
        from ouroboros import room_appearances
        from ouroboros.chat_references import reference_from_row
        from tests._dialogue import import_all, seed

        nova, other = _project(tmp_path, "nova"), _project(tmp_path, "other")
        _born_in(tmp_path, "nova-root", nova)
        target = {"ts": "2026-10-01T05:00:00Z", "direction": "out", "chat_id": 1, "task_id": "nova-root",
                  "type": "main_notice", "text": "A private question.", "presence_contact": self.CONTACT}
        reply = {"ts": "2026-10-01T06:00:00Z", "direction": "in", "chat_id": 1, "client_message_id": "torn",
                 "text": "Owner words torn", "reply_to": {**reference_from_row(target), "target_home": "none"}}
        seed(tmp_path, archives={"chat_20261001T000000.jsonl": [json.dumps(target)[:48] + "\n", reply]})
        import_all(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        stored = ds.rows_by_identity(tmp_path, 1, reply["ts"])[0]
        assert "Owner words torn" not in _texts(tmp_path, nova) and "Owner words torn" in _texts(tmp_path, 1)
        assert "chat_reply_target_unreadable" in _read(tmp_path, nova)[1]["window"]["truncated_by"]
        assert "chat_reply_target_unreadable" not in _read(tmp_path, other)[1]["window"]["truncated_by"]
        assert ds.row_at(tmp_path, "chat", stored.seq).row == stored.row

    @staticmethod
    def _index(root):
        with ds.transaction(root, write=False) as conn:
            return sorted(tuple(record) for record in conn.execute("SELECT key, stream, seq FROM room_appearances"))

    def _older_private_contact(self, root):
        """An older body's private contact of a root admitted in its Project with no binding: my notice, my question
        and its answer (rows the older rule kept in Main alone), and the owner's direct Replies to each in both saved
        forms (the "none" stamp, and one from before ``target_home``): no keys, the mark past them, no pass named."""
        from ouroboros import room_membership
        from ouroboros.chat_references import reference_from_row

        nova = _project(root, "nova")
        _born_in(root, "nova-root", nova)
        quiz = {"quiz_id": "q1", "question": "May I?", "options": ["Yes", "No"], "presence_contact": self.CONTACT}
        targets = {
            "notice": {"direction": "out", "type": "main_notice", "presence_contact": self.CONTACT},
            "question": {"direction": "out", "type": "quiz", "quiz": quiz},
            "answer": {"direction": "system", "type": "quiz_answer", "source": "owner_quiz_answer",
                       "client_message_id": "quiz_answer:nova-root:q1",
                       "quiz": {**quiz, "state": "answered", "answered_index": 0}},
        }
        rows, minute = {}, 0
        for name, fields in targets.items():
            target = {"ts": f"2026-10-28T05:{minute:02d}:00Z", "chat_id": 1, "task_id": "nova-root",
                      "text": f"target {name}", **fields}
            rows[name] = ds.append(root, "chat", target, feed=fields["direction"] == "out", appearances=[])
            ref = reference_from_row(target)
            for form, saved in (("stamped", {**ref, "target_home": "none"}),
                                ("legacy", {key: value for key, value in ref.items() if key != "target_home"})):
                minute += 1
                reply = {"ts": f"2026-10-28T05:{minute:02d}:00Z", "direction": "in", "chat_id": 1,
                         "client_message_id": f"{name}-{form}", "text": f"Owner words {name} {form}", "reply_to": saved}
                rows[f"{name} {form}"] = ds.append(root, "chat", reply, appearances=[])
            minute += 1
        with ds.transaction(root, write=True) as conn:
            conn.execute("DELETE FROM meta WHERE key='room_appearances_contact_replies'")
        room_membership._SAVED_TARGETS.clear()
        return nova, rows

    def _project_reads(self, root, room, rows):
        """Which rows a room's ordinary reads give (its history page and ``chat_chain.room_rows``), and the
        causes its history window names: never ``around``, never a membership helper. The answer row is not a
        message of its own in any room: its question card shows it (``answered`` when the page read it)."""
        from ouroboros.chat_chain import room_rows

        addresses = {format_address(row_address(receipt.row)): name for name, receipt in rows.items()}
        _status, page = _read(root, room, n_human=50)
        history = {addresses[row["row_address"]] for row in page["messages"] if row.get("row_address") in addresses}
        if any((row.get("quiz") or {}).get("state") == "answered" for row in page["messages"]
               if addresses.get(row.get("row_address")) == "question"):
            history.add("answer")
        seqs = {entry.seq for entry in room_rows(root, room)}
        return history, {name for name, receipt in rows.items() if receipt.seq in seqs}, page["window"]["truncated_by"]

    def test_an_older_bodys_private_contact_and_both_reply_forms_join_the_projects_ordinary_reads(self, tmp_path):
        from ouroboros import room_appearances

        nova, rows = self._older_private_contact(tmp_path)
        bodies = {name: ds.row_at(tmp_path, "chat", receipt.seq) for name, receipt in rows.items()}
        revisions = {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)}
        history, listed, gaps = self._project_reads(tmp_path, nova, rows)
        assert (history, listed) == (set(), set()) and "chat_appearances_deriving" in gaps  # absent, and said so
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done" and not room_appearances.owed(tmp_path)
        history, listed, gaps = self._project_reads(tmp_path, nova, rows)
        assert history == listed == set(rows), (sorted(set(rows) - history), sorted(set(rows) - listed))
        assert "chat_appearances_deriving" not in gaps
        assert self._project_reads(tmp_path, 1, rows)[:2] == (set(rows), set(rows))  # Main keeps every one
        for name, receipt in rows.items():  # bytes, address and coordinate unchanged; nothing arrives unread
            after = ds.row_at(tmp_path, "chat", receipt.seq)
            assert (after.row, after.length) == (bodies[name].row, bodies[name].length)
        assert {room["chat_id"]: room["revision"] for room in ds.rooms(tmp_path)} == revisions
        index = self._index(tmp_path)
        assert room_appearances.run(tmp_path, lambda: False) == {"state": "done", "items": 0}  # once
        assert self._index(tmp_path) == index

    def test_selected_occurrences_follow_the_room_during_derivation(self, tmp_path):
        from ouroboros import chat_annotations, chat_chain as cc, chronicle_task_coverage, room_appearances

        room, markers = self._older_private_contact(tmp_path)
        marked = [(row_address(marker.row), marker.row) for marker in markers.values()]
        reply = markers["notice stamped"].row
        assert chat_annotations.append_chat_annotation(
            tmp_path, reply["client_message_id"], action="promote_chat_to_task", target="nova-root", status="scheduled",
            source_chat_id=1, source_row_address=format_address(row_address(reply)))
        period = {"from": "2026-10-28T05:00:00Z", "to": "2026-10-28T05:08:00Z"}
        task = {"task_ids": ["nova-root"]}
        notice = markers["notice"].row
        ds.append(tmp_path, "progress", notice)
        direct = ds.append(tmp_path, "progress", {"chat_id": room, "task_id": "nova-root", "direction": "out",
                                                  "ts": notice["ts"], "text": "direct progress marker"})

        for derived in (False, True):
            if derived:
                assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
            gaps = set()
            whole = list(cc.iter_room_rows(tmp_path, room, gaps=gaps))
            lineage = [item for item in whole if item[1].get("task_id") == "nova-root"]
            assert len(lineage) == (3 if derived else 0)
            assert (room_appearances.APPEARANCES_DERIVING in gaps) == (not derived)
            for selectors, expected in ((task, lineage), ({"period": period}, whole), ({**task, "period": period}, lineage)):
                selected_gaps = set()
                assert list(cc.iter_room_rows(tmp_path, room, gaps=selected_gaps, **selectors)) == expected
                assert selected_gaps == gaps
            assert cc.last_room_position(tmp_path, room) == max((pos for _, _, pos in whole), default=-1)
            assert cc.held_from(tmp_path, room, marked, 0) == {a["row_sha256"] for a, _, _ in whole}
            covered = [item for item in whole if item in lineage or item[1].get("client_message_id") == reply["client_message_id"]]
            assert len(covered) == (4 if derived else 0)
            assert chronicle_task_coverage.task_rows(tmp_path, str(room), task["task_ids"]) == covered
            progress = list(cc.room_rows(tmp_path, room, stream="progress"))
            assert [entry.seq for entry in progress] == [direct.seq]
            assert list(cc.room_rows(tmp_path, room, stream="progress", only_tasks=task["task_ids"])) == progress


    def test_a_read_reaching_the_unfinished_pass_names_its_gap_from_the_pass_metadata_alone(self, tmp_path, monkeypatch):
        """Absent pass metadata is unknown below the mark; a cut-short pass leaves exactly ``[next, upper)`` unknown;
        a read wholly outside that interval names no gap; the finished pass none. No reader derives anything."""
        from ouroboros import room_appearances

        nova, rows = self._older_private_contact(tmp_path)
        keys, upper = [f"room:{nova}", "task:nova-root"], room_appearances.mark(tmp_path)
        index = self._index(tmp_path)

        def gap(lower, upper_):
            return room_appearances.APPEARANCES_DERIVING in room_appearances.read_gaps(tmp_path, nova, keys, lower, upper_)

        def window(n_human):
            return "chat_appearances_deriving" in _read(tmp_path, nova, n_human=n_human)[1]["window"]["truncated_by"]

        assert ds.meta(tmp_path, ds.APPEARANCES_CONTACT_REPLIES) is None and upper == ds.stream_end(tmp_path, "chat")
        assert gap(0, upper) and gap(upper - 1, upper) and window(50)  # every row below the mark is unknown
        assert self._index(tmp_path) == index  # reading derived nothing
        monkeypatch.setattr(room_appearances, "_BATCH", 1)
        assert room_appearances.run(tmp_path, lambda: True)["state"] == "pending"
        cut = ds.meta(tmp_path, ds.APPEARANCES_CONTACT_REPLIES)
        assert 0 < cut["next"] < cut["upper"] == upper
        from ouroboros.gateway import history_paging

        newer = ds.append(tmp_path, "chat", {  # one row past the recent page's byte window: that page ends at it
            "ts": "2026-10-28T07:00:00Z", "direction": "out", "chat_id": nova, "task_id": "nova-root",
            "text": "A newer Project row. " + "x" * history_paging._RECENT_WINDOW_BYTES}, appearances=[])
        end = ds.stream_end(tmp_path, "chat")
        assert gap(0, end) and gap(cut["next"], cut["next"] + 1) and not gap(0, cut["next"]) and not gap(newer.seq, end)
        assert window(50) and not window(1)  # the newest page alone reaches no unfinished row: no false gap either
        monkeypatch.setattr(room_appearances, "_BATCH", 500)
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        assert not gap(0, end) and not window(50)


class TestStampedRoomEchoKeepsItsDisplayAddress:
    """An accepted web echo's persisted ``kind: "room_echo"`` stamp is its display address, replay
    included (CLIENT_CONTRACT §5): a reservation lost after the acceptance leaves the row in the room
    it was written in — Main never guesses it back — while unstamped transport rows keep their
    implicit Main mirror and an explicit Reply appearance survives the stamp."""

    ECHO = {"direction": "in", "user_id": 1, "source": "web", "ingress_accepted": True, "kind": "room_echo"}

    def test_a_stamped_echo_keeps_its_written_room_when_its_reservation_is_lost(self, tmp_path):
        from ouroboros import memory_inventory as mi
        from ouroboros.projects_registry import RoomResolver, reserved_project_chat_ids
        from ouroboros.room_membership import row_rooms

        nova = _project(tmp_path, "nova")
        echo = ds.append(tmp_path, "chat", {"ts": "2026-11-18T05:00:00Z", "chat_id": nova,
                                            "text": "Owner words stamped", "client_message_id": "echo-1",
                                            **self.ECHO})
        transport = ds.append(tmp_path, "chat", {"ts": "2026-11-18T05:01:00Z", "direction": "in", "chat_id": 987654,
                                                 "user_id": 42, "text": "Via the transport",
                                                 "source": "skill:telegram", "client_message_id": "tg-1"})
        projects, rooms = reserved_project_chat_ids(tmp_path), RoomResolver(tmp_path)
        assert row_rooms(nova, echo.row, projects, rooms) == {nova}
        assert "Owner words stamped" in _texts(tmp_path, nova) and "Owner words stamped" not in _texts(tmp_path, 1)

        # The reservation is lost; the registry itself stays readable.
        registry = tmp_path / "state" / "projects.json"
        registry.write_text(json.dumps({**json.loads(registry.read_text()), "projects": []}))
        projects, rooms = reserved_project_chat_ids(tmp_path), RoomResolver(tmp_path)
        assert nova not in projects
        assert row_rooms(nova, echo.row, projects, rooms) == {nova}  # the stamp holds; no guessed Main
        assert row_rooms(987654, transport.row, projects, rooms) == {987654, 1}  # the unstamped mirror is the old rule
        facts = mi.membership_facts(tmp_path)  # canonical membership reads the same stamp from the row's metadata
        assert mi.rooms_of_row(mi.row_meta(echo.row), facts) == {str(nova)}
        assert mi.rooms_of_row(mi.row_meta(transport.row), facts) == {"987654", "1"}
        assert "Owner words stamped" not in _texts(tmp_path, 1)  # Main's history honors the stamp on replay
        assert "Via the transport" in _texts(tmp_path, 1)  # the genuine transport mirror replays as before
        assert "Owner words stamped" in _texts(tmp_path, nova)  # its written room still reads it

    def test_a_stamped_echo_keeps_its_explicit_reply_appearance(self, tmp_path):
        from ouroboros import room_appearances
        from ouroboros.chat_references import reference_from_row
        from ouroboros.projects_registry import RoomResolver, reserved_project_chat_ids
        from ouroboros.room_membership import row_rooms

        nova, vega = _project(tmp_path, "nova"), _project(tmp_path, "vega")
        # The accepted echo is already in the store before any key was derived (appearances=None:
        # an older body's rows, the mark left behind), so the job below is the replay that owes
        # the Reply its explicit appearance.
        target = ds.append(tmp_path, "chat", {"ts": "2026-11-18T04:00:00Z", "direction": "out", "chat_id": vega,
                                              "text": "A word in Vega", "client_message_id": "vega-1"},
                           appearances=None)
        echo = ds.append(tmp_path, "chat", {"ts": "2026-11-18T05:00:00Z", "chat_id": nova,
                                            "text": "Owner words replying", "client_message_id": "echo-2",
                                            "reply_to": reference_from_row(dict(target.row)), **self.ECHO},
                         appearances=None)
        projects, rooms = reserved_project_chat_ids(tmp_path), RoomResolver(tmp_path)
        assert row_rooms(nova, echo.row, projects, rooms) == {nova, vega}
        assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"
        assert "Owner words replying" in _texts(tmp_path, vega)  # the Reply appearance reaches vega's reader
        assert "Owner words replying" in _texts(tmp_path, nova)
        assert "Owner words replying" not in _texts(tmp_path, 1)


def test_addressed_web_reply_write_facts_uses_selected_bindings_and_reply_project(tmp_path, monkeypatch):
    from ouroboros import project_admission, room_appearances, store_bindings
    from ouroboros.room_membership import appearance_keys, reply_target_room
    from ouroboros.task_results import write_task_result

    nova = _project(tmp_path, "nova")

    from ouroboros.room_membership import reply_rooms
    write_task_result(tmp_path, "tg-turn", "running", chat_id=nova,
                      metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{nova}:88"})
    resolver = reply_rooms(tmp_path, ["tg-turn"])
    tg_collision = {"chat_id": 1, "direction": "in", "source": "web",
                    "reply_to": {"address": "task:tg-turn", "task_id": "tg-turn",
                                 "target_home": "work", "work_task_id": "tg-turn"}}
    assert reply_target_room(tg_collision, {nova}, resolver) == 0
    assert appearance_keys(tg_collision, {nova}, resolver) == ["task:tg-turn"]
    assert reply_target_room(tg_collision, {nova}, lambda tid: nova if tid == "tg-turn" else 0) == nova
    tg_decided = {"chat_id": 1, "direction": "in", "source": "skill:telegram",
                  "reply_to": {"address": "task:tg-turn", "task_id": "tg-turn",
                               "target_home": "work", "telegram_room_chat_id": nova}}
    assert reply_target_room(tg_decided, {nova}, resolver) == nova

    _bound(tmp_path, "nova-root", "nova", nova)
    write_task_result(tmp_path, "nova-child", "running", chat_id=1,
                      parent_task_id="nova-root", root_task_id="nova-root", delegation_role="subagent")
    _bound(tmp_path, "unrelated", "nova", nova)
    write_task_result(tmp_path, "late-work", "running", chat_id=1)
    store_bindings.forget(tmp_path)

    parses = []
    snapshot = project_admission._registry_snapshot
    monkeypatch.setattr(project_admission, "_registry_snapshot", lambda *a, **k: parses.append(1) or snapshot(*a, **k))
    monkeypatch.setattr(store_bindings, "projection",
                        lambda *_a, **_k: pytest.fail("addressed web reply write_facts read the whole bindings map"))

    reply = {"chat_id": 1, "direction": "in", "source": "web", "ingress_accepted": True,
             "reply_to": {"address": "task:nova-child", "task_id": "nova-child",
                          "target_home": "work", "work_task_id": "nova-child"}}
    assert room_appearances.write_facts(tmp_path, reply) == ([f"room:{nova}", "task:nova-child"], [nova])
    assert len(parses) == 1 and not store_bindings.last_known(tmp_path)
    assert room_appearances.frame_rooms(tmp_path, reply) == {"also_rooms": [nova]}
    assert len(parses) == 2 and not store_bindings.last_known(tmp_path)

    late = {"chat_id": 1, "direction": "in", "source": "web", "ingress_accepted": True,
            "reply_to": {"address": "task:late-work", "task_id": "late-work",
                         "target_home": "work", "work_task_id": "late-work"}}
    assert room_appearances.write_facts(tmp_path, late) == (["task:late-work"], [])

    from ouroboros import room_membership

    openings = []
    original = room_membership.private_owner_turn

    def read_once(*args, **kwargs):
        openings.append((args[1], kwargs["reserved_project_id"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(room_membership, "private_owner_turn", read_once)
    assert room_appearances.write_facts(tmp_path, tg_collision) == (["task:tg-turn"], [])
    assert openings == [("tg-turn", "nova")]


def test_unknown_targets_preserves_nul_appearance_keys_without_prefix_collision(tmp_path):
    """Unreadable Reply targets indexed under a NUL task key surface ``reply_target_unreadable``
    for that Project without colliding with a plain prefix key across ``unknown_targets`` and readers."""
    from ouroboros import chat_chain, room_appearances, store
    from ouroboros.chat_references import reference_from_row
    from ouroboros.gateway.chat_search import search_room
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project
    from tests._dialogue import import_all, seed

    nova, decoy = _project(tmp_path, "nova"), _project(tmp_path, "decoy")
    target_decoy = {"ts": "2026-10-01T05:00:00Z", "direction": "system", "chat_id": 1, "task_id": "pfx",
                    "type": "project_completion_summary", "text": "Decoy finished."}
    legacy_decoy = {k: v for k, v in reference_from_row(target_decoy).items() if k != "target_home"}
    reply_decoy = {"ts": "2026-10-01T05:30:00Z", "direction": "in", "chat_id": 1, "client_message_id": "torn-decoy",
                   "text": "Reply to torn decoy", "reply_to": legacy_decoy}
    target_nova = {"ts": "2026-10-01T06:00:00Z", "direction": "system", "chat_id": 1, "task_id": "pfx\x00bound",
                   "type": "project_completion_summary", "text": "Nova finished."}
    legacy_nova = {k: v for k, v in reference_from_row(target_nova).items() if k != "target_home"}
    reply_nova = {"ts": "2026-10-01T06:30:00Z", "direction": "in", "chat_id": 1, "client_message_id": "torn-nova",
                  "text": "Reply to torn nova", "reply_to": legacy_nova}
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [
        json.dumps(target_decoy)[:48] + "\n", reply_decoy,
        json.dumps(target_nova)[:48] + "\n", reply_nova,
    ]})
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "pfx", "status": "running", "chat_id": 1, "_schema_version": 1})
        txn.store_task({"task_id": "pfx\x00bound", "status": "running", "chat_id": 1, "_schema_version": 1})
    import_all(tmp_path)
    # Derive before binding so only ``task:<id>`` gap keys exist (no ``room:<chat>`` fallback).
    assert room_appearances.run(tmp_path, lambda: False)["state"] == "done"

    bind_task_to_project(tmp_path, "pfx", "decoy", origin={"absent": "system"})
    bind_task_to_project(tmp_path, "pfx\x00bound", "nova", origin={"absent": "system"})

    stored_decoy = ds.rows_by_identity(tmp_path, 1, reply_decoy["ts"])[0]
    stored_nova = ds.rows_by_identity(tmp_path, 1, reply_nova["ts"])[0]
    end = ds.stream_end(tmp_path, "chat")

    assert room_appearances.unknown_targets(tmp_path, ["task:pfx\x00bound"], stored_nova.seq, stored_nova.seq + 1,
                                            chat=nova, strict=True)
    assert not room_appearances.unknown_targets(tmp_path, ["task:pfx\x00bound"], stored_decoy.seq, stored_decoy.seq + 1,
                                                strict=True)
    assert room_appearances.unknown_targets(tmp_path, ["task:pfx"], stored_decoy.seq, stored_decoy.seq + 1,
                                            chat=decoy, strict=True)
    assert not room_appearances.unknown_targets(tmp_path, ["task:pfx"], stored_nova.seq, stored_nova.seq + 1,
                                                strict=True)
    assert not room_appearances.unknown_targets(tmp_path, [f"room:{nova}"], 0, end, chat=nova, strict=True)

    wide_nul = [*(f"task:nul-{i:03d}\x00x" for i in range(600)), "task:pfx\x00bound"]
    assert room_appearances.unknown_targets(tmp_path, wide_nul, stored_nova.seq, stored_nova.seq + 1,
                                            chat=nova, strict=True)
    assert not room_appearances.unknown_targets(tmp_path, wide_nul, stored_decoy.seq, stored_decoy.seq + 1,
                                                strict=True)

    status, page = _read(tmp_path, nova)
    assert status == 200 and "chat_reply_target_unreadable" in page["window"]["truncated_by"]
    assert "reply_target_unreadable" in page["coverage"]["spans"]["chat"]["gaps"]
    found = search_room(tmp_path, nova, "torn")
    assert "reply_target_unreadable" in found["searched"]["gaps"]
    gaps = set()
    chat_chain.room_keys(tmp_path, nova, gaps=gaps, resolver=RoomResolver(tmp_path, current=True, indexed=True))
    assert "reply_target_unreadable" in gaps
