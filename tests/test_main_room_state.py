"""Tests for cache-safe live Main-room state facts (ouroboros/main_room_state.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import chat_references, dialogue_store as ds, obligations, store, task_store
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
from ouroboros.gateway.main_decisions import main_decisions_snapshot, question_waits
from ouroboros.gateway.ui_preferences import record_model_recent
from ouroboros.main_room_state import main_room_part, main_room_snapshot
from ouroboros.obligations import add as record_obligation
from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project
from ouroboros.task_results import write_task_result


def _write_prefs(root, payload):
    path = root / "state" / "ui_preferences.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_main_room_snapshot_provenance_filters_many_agent_notes_repair_and_place_chats(tmp_path):
    # Real owner message in Web Main
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "hello web"})
    # 70 newer non-owner agent notes + skill_repair in chat_id=1 must NOT hide the earlier owner message!
    for idx in range(70):
        ds.append(
            tmp_path,
            "chat",
            {
                "ts": f"2026-12-06T10:05:{idx % 60:02d}Z",
                "chat_id": 1,
                "direction": "in",
                "text": f"Peer note {idx}",
                "system_type": "agent_note_received",
                "declared_author": {"kind": "agent", "name": "Peer"},
            },
        )
    ds.append(
        tmp_path,
        "chat",
        {"ts": "2026-12-06T10:06:00Z", "chat_id": 1, "direction": "in", "text": "repair", "source": "skill_repair"},
    )
    # External Place chat (>= 2**40) even without a built place index must NEVER leak into last_human:
    ds.append(
        tmp_path,
        "chat",
        {"ts": "2026-12-06T10:08:00Z", "chat_id": (1 << 40) + 42, "direction": "in", "text": "stranger in group"},
    )

    snap = main_room_snapshot(tmp_path)
    assert snap["web_unread"] == "untracked"
    assert snap["last_human"] == "2026-12-06T10:00:00Z"

    # Real Telegram DM (non-Project, within OWNER_ROOMS) advances last_human:
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:10:00Z", "chat_id": 999888, "direction": "in", "text": "hello tg"})
    assert main_room_snapshot(tmp_path)["last_human"] == "2026-12-06T10:10:00Z"


@pytest.mark.parametrize(("colliding", "indexed"), [(False, True), (True, True), (True, False)])
def test_last_human_in_main_beyond_the_recent_tail(tmp_path, monkeypatch, colliding, indexed):
    from ouroboros import chat_chain, dialogue_import, main_room_state
    from tests._dialogue import seed

    project = create_project(tmp_path, "reserved", settings={})
    reserved = project["chat_id"]
    chat = reserved if colliding else 42
    latest = "2026-12-06T10:01:00Z"
    seed(tmp_path, live={"chat": [
        *({"chat_id": n, "direction": "in", "text": "Old"} for n in range(100, 200)),
        {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "Web"},
        {"ts": latest, "chat_id": chat, "direction": "in", "text": "Phone", "source": "skill:telegram",
         "client_message_id": f"tg:123:{chat}:7"},
        *({"ts": "2026-12-06T10:02:00Z", "chat_id": reserved, "direction": "in", "text": "Project",
           "source": "web", "client_message_id": f"tg:123:{reserved}:{i}"} for i in range(8, 40)),
        {"chat_id": ds.PLACE_ROOMS[0], "direction": "in", "text": "Elsewhere"},
        *({"chat_id": 1, "direction": "out", "text": f"Answer {i}"} for i in range(513)),
    ]})
    dialogue_import.cutover(tmp_path)
    with ds.transaction(tmp_path, write=True) as conn:
        conn.execute("UPDATE rooms SET last_seq=NULL WHERE chat_id=?", (chat,))
        if not indexed:
            conn.execute("DROP INDEX dialogue_telegram_inbound")

    # A single snapshot across web, the tail and both deep probes. Old rooms stay in SQLite.
    resolver = RoomResolver(tmp_path, strict=True, reserved={project["id"]: project})
    leases, eligible = [], []
    transaction, split = ds.transaction, chat_chain.main_addresses

    def record(physical, projects, inbound):
        eligible.extend(physical)
        return split(physical, projects, inbound)

    monkeypatch.setattr(ds, "transaction", lambda *a, **kw: leases.append(1) or transaction(*a, **kw))
    monkeypatch.setattr(chat_chain, "main_addresses", record)
    result = main_room_state._last_human_in_main(tmp_path, frozenset({reserved}), resolver)
    assert result[:2] == (latest, "non_web")
    assert len(leases) == 1 and set(eligible) == {chat, reserved}


def test_transport_only_deep_read_keeps_the_address_list_in_sqlite(tmp_path, monkeypatch):
    from ouroboros import dialogue_import, main_room_state
    from tests._dialogue import seed

    latest = "2026-12-06T10:01:00Z"
    seed(tmp_path, live={"chat": [
        *({"chat_id": n, "direction": "in", "text": "Old"} for n in range(100, 200)),
        {"ts": latest, "chat_id": 42, "direction": "in", "text": "Phone"},
        {"chat_id": 43, "direction": "in", "text": "Repair", "source": "skill_repair"},
        *({"chat_id": 1, "direction": "out", "text": f"Answer {i}"} for i in range(513)),
    ]})
    dialogue_import.cutover(tmp_path)
    with ds.transaction(tmp_path, write=True) as conn:
        conn.execute("UPDATE rooms SET last_seq=NULL WHERE chat_id=42")

    # Count only arrays crossing the SQLite/Python boundary, not the decoded owner messages.
    arrays = []

    def observed(value, *args, **kwargs):
        result = json.loads(value, *args, **kwargs)
        if isinstance(result, list):
            arrays.append(len(result))
        return result

    monkeypatch.setattr(main_room_state, "json", SimpleNamespace(loads=observed, dumps=json.dumps))
    result = main_room_state._last_human_in_main(tmp_path, frozenset(), RoomResolver(tmp_path, strict=True, reserved={}))
    assert result[:2] == (latest, "non_web")
    assert max(arrays, default=0) <= main_room_state._INBOUND_MAX_PAGES + 1


def test_main_room_snapshot_colliding_telegram_dm_past_35_outbound_rows_and_persisted_task(tmp_path):
    proj = create_project(tmp_path, "collide", name="Colliding Project", origin="owner_ui")
    shared_chat = proj["chat_id"]
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "old web"})
    # Real Telegram DM sharing the Project's numeric chat_id (NO synthetic room:1 appearance on inbound!):
    ds.append(
        tmp_path,
        "chat",
        {
            "ts": "2026-12-06T10:15:00Z",
            "chat_id": shared_chat,
            "direction": "in",
            "source": "skill:telegram",
            "client_message_id": f"tg:{shared_chat}:1001",
            "text": "from telegram dm",
        },
    )
    # 35 newer outbound room:1 rows must NOT evict the colliding Telegram DM inbound row!
    for idx in range(35):
        ds.append(
            tmp_path,
            "chat",
            {
                "ts": f"2026-12-06T10:16:{idx:02d}Z",
                "chat_id": shared_chat,
                "direction": "out",
                "logical_room_chat_id": 1,
                "text": f"outbound {idx}",
            },
            appearances=("room:1",),
        )
    # A newer Web message inside the Project room itself must NOT overwrite Main's last_human:
    ds.append(
        tmp_path,
        "chat",
        {
            "ts": "2026-12-06T10:20:00Z",
            "chat_id": shared_chat,
            "direction": "in",
            "source": "web",
            "client_message_id": "web:proj-1",
            "text": "project room msg",
        },
    )
    assert main_room_snapshot(tmp_path)["last_human"] == "2026-12-06T10:15:00Z"

    # Persisted unbound running Telegram DM on the colliding chat_id:
    # 1) counted in active_works, 2) excluded from main_room_part!
    write_task_result(
        tmp_path,
        "persisted-dm-turn",
        "running",
        chat_id=shared_chat,
        metadata={"work_kind": "owner", "source": "skill:telegram", "client_message_id": f"tg:{shared_chat}:1001"},
    )
    # Persisted Telegram Reply explicitly addressed to that Project:
    # 1) excluded from active_works, 2) included in main_room_part!
    write_task_result(
        tmp_path,
        "persisted-proj-reply",
        "running",
        chat_id=shared_chat,
        metadata={
            "work_kind": "owner",
            "source": "skill:telegram",
            "client_message_id": f"tg:{shared_chat}:1002",
            "reply_to": {"telegram_room_chat_id": shared_chat},
        },
    )
    assert main_room_snapshot(tmp_path)["active_works"] == "1"

    dm_ctx = SimpleNamespace(
        tools=SimpleNamespace(
            _ctx=SimpleNamespace(
                current_chat_id=shared_chat,
                task_id="persisted-dm-turn",
                task_metadata={"work_kind": "owner", "source": "skill:telegram", "client_message_id": f"tg:{shared_chat}:1001"},
                task_contract={},
                drive_root=tmp_path,
                budget_drive_root=tmp_path,
            )
        ),
        messages=[],
        drive_root=tmp_path,
    )
    assert main_room_part(dm_ctx) == (None, "")

    reply_ctx = SimpleNamespace(
        tools=SimpleNamespace(
            _ctx=SimpleNamespace(
                current_chat_id=shared_chat,
                task_id="persisted-proj-reply",
                task_metadata={
                    "work_kind": "owner",
                    "source": "skill:telegram",
                    "client_message_id": f"tg:{shared_chat}:1002",
                    "reply_to": {"telegram_room_chat_id": shared_chat},
                },
                task_contract={},
                drive_root=tmp_path,
                budget_drive_root=tmp_path,
            )
        ),
        messages=[],
        drive_root=tmp_path,
    )
    part, _ = main_room_part(reply_ctx)
    assert part is not None and "active_works=1" in part


def test_main_room_snapshot_unread_feed_false_rows_corrupt_prefs_and_cli_surface(tmp_path):
    # Corrupt ui_preferences.json must fail closed as "unknown", never "untracked"!
    prefs_path = tmp_path / "state" / "ui_preferences.json"
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text("{corrupt json", encoding="utf-8")
    assert main_room_snapshot(tmp_path)["web_unread"] == "unknown"

    # Negative case: Telegram DM landed BEFORE seen_revision=1, followed by stamped feed=True rev 1 and rev 2 -> unread = "1"
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T09:50:00Z", "chat_id": 999888, "direction": "in", "text": "early tg"})
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "out", "text": "rev 1"}, feed=True, room_revisions=True)
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:01:00Z", "chat_id": 1, "direction": "out", "text": "rev 2"}, feed=True, room_revisions=True)
    _write_prefs(tmp_path, {"main_seen_revision": 1})
    assert main_room_snapshot(tmp_path)["web_unread"] == "1"

    # Turn 1 real Telegram DM after seen_revision=1, followed by stamped feed=True reply AND feed=False task_summary rows
    # (host_task_facts + terminal_root_projection) AND unrelated preference write (record_model_recent):
    # web_unread MUST report stale_non_web_activity!
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T12:00:00Z", "chat_id": 999888, "direction": "in", "text": "tg turn 1"})
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T12:00:05Z", "chat_id": 1, "direction": "out", "text": "rev 3"}, feed=True, room_revisions=True)
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T12:00:06Z", "chat_id": 1, "direction": "system", "type": "task_summary", "text": "facts"}, feed=False)
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T12:00:07Z", "chat_id": 1, "direction": "system", "type": "task_summary", "text": "terminal"}, feed=False)
    record_model_recent(tmp_path, "anthropic/claude-opus-4-6")
    snap_stale = main_room_snapshot(tmp_path)
    assert snap_stale["last_human"] == "2026-12-06T12:00:00Z"
    assert snap_stale["web_unread"] == "stale_non_web_activity"

    # CLI owner message (`ouroboros chat send` -> client_surface.channel == "api_command") in chat_id=1
    # after seen_revision=3 also marks web_unread as stale_non_web_activity!
    _write_prefs(tmp_path, {"main_seen_revision": 3})
    ds.append(
        tmp_path,
        "chat",
        {
            "ts": "2026-12-06T13:00:00Z",
            "chat_id": 1,
            "direction": "in",
            "text": "from cli",
            "client_surface": {"channel": "api_command"},
        },
        feed=False,
    )
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T13:00:05Z", "chat_id": 1, "direction": "out", "text": "rev 4"}, feed=True, room_revisions=True)
    snap_cli = main_room_snapshot(tmp_path)
    assert snap_cli["last_human"] == "2026-12-06T13:00:00Z"
    assert snap_cli["web_unread"] == "stale_non_web_activity"


def _question_counts(root):
    snap = main_room_snapshot(root)
    return snap["open_questions"], snap["unanswered_finished"], snap["unconfirmed_answers"]


def test_question_counts_are_unknown_exactly_while_their_reading_fails(tmp_path, monkeypatch):
    """The counts are the census's one reading: refused its set, its documents or its rooms, they say so, never zero."""
    write_task_result(tmp_path, "asker", "waiting", chat_id=1, owner_quiz={"q": {
        "quiz_id": "q", "state": "open", "question": "Proceed?", "publication_chat_id": 1,
        "publication_evidence": "pre_exposure"}})
    assert _question_counts(tmp_path) == ("1", "0", "0")
    for owner, name in ((obligations, "members_in"), (task_store, "question_documents"), (RoomResolver, "for_tasks")):
        with monkeypatch.context() as refused:
            refused.setattr(owner, name, lambda *_a, **_k: (_ for _ in ()).throw(store.StoreBusy("busy")))
            assert _question_counts(tmp_path) == ("unknown",) * 3, name
        assert _question_counts(tmp_path) == ("1", "0", "0")


def test_question_counts_share_reservations_but_only_require_the_askers_route(tmp_path, monkeypatch):
    from ouroboros import project_admission, projects_registry
    from ouroboros.owner_quiz import record_asked, record_publication

    home = create_project(tmp_path, "home")
    create_project(tmp_path, "neighbour")
    write_task_result(tmp_path, "asker", "running", chat_id=home["chat_id"], project_id=home["id"])
    record_asked(tmp_path, "asker", quiz_id="q", question="Proceed?", options=["Yes"], chat_id=home["chat_id"])
    record_publication(tmp_path, "asker", "q", home["chat_id"])
    path = projects_registry._registry_path(tmp_path)
    original = path.read_text(encoding="utf-8")
    reads, read = [], project_admission._registry_snapshot

    def counted(*args, **kwargs):
        reads.append(1)
        return read(*args, **kwargs)

    monkeypatch.setattr(project_admission, "_registry_snapshot", counted)
    for damaged in ("neighbour", "home"):
        data = json.loads(original)
        next(row for row in data["projects"] if row["id"] == damaged)["lifecycle"] = False
        path.write_text(json.dumps(data), encoding="utf-8")
        reads.clear()
        snap = main_room_snapshot(tmp_path)
        assert len(reads) == 1
        counts = snap["open_questions"], snap["unanswered_finished"], snap["unconfirmed_answers"]
        assert counts == (("1", "0", "0") if damaged == "neighbour" else ("unknown",) * 3)
        assert {snap[key] for key in ("web_unread", "last_human", "active_works")} == {"unknown"}
        listed = main_decisions_snapshot(tmp_path, [], {})
        assert listed["current_questions_complete"] is (damaged == "neighbour")
        assert [row["task_id"] for row in listed["current_questions"]] == (["asker"] if damaged == "neighbour" else [])


def test_main_room_snapshot_open_questions_matches_main_forms_and_active_works(tmp_path, monkeypatch):
    proj = create_project(tmp_path, "work-proj", name="Work Project", origin="owner_ui")

    # Open questions visible & answerable in Main (matching gateway/main_decisions.py):
    # 1. Native unanswered Main quiz (COUNTED)
    write_task_result(
        tmp_path,
        "q-main-open",
        "waiting",
        chat_id=1,
        owner_quiz={
            "q1": {
                "quiz_id": "q1",
                "state": "open",
                "question": "Proceed?",
                "publication_chat_id": 1,
                "publication_evidence": "pre_exposure",
            }
        },
    )
    record_obligation(tmp_path, "owner_questions", "q-main-open")
    # 2. Answered Main quiz awaiting delivery (NOT counted as an open question)
    write_task_result(
        tmp_path,
        "q-main-answered",
        "waiting",
        chat_id=1,
        owner_quiz={
            "q2": {
                "quiz_id": "q2",
                "state": "answered",
                "question": "Done?",
                "publication_chat_id": 1,
                "publication_evidence": "pre_exposure",
                "delivery": {"kind": "answer", "state": "owed"},
            }
        },
    )
    record_obligation(tmp_path, "owner_questions", "q-main-answered")
    # 3. Published bound Project question mirrored in Main with answerable form (COUNTED in Main!)
    write_task_result(
        tmp_path,
        "q-proj-open",
        "waiting",
        chat_id=proj["chat_id"],
        project_id=proj["id"],
        owner_quiz={
            "q3": {
                "quiz_id": "q3",
                "state": "open",
                "question": "Approve deploy?",
                "publication_chat_id": proj["chat_id"],
                "publication_evidence": "pre_exposure",
            }
        },
    )
    bind_task_to_project(tmp_path, "q-proj-open", proj["id"], origin={"absent": "system"})
    record_obligation(tmp_path, "owner_questions", "q-proj-open")
    # 4. Private Presence quiz in Main from a bound Presence root (COUNTED in Main!)
    write_task_result(
        tmp_path,
        "q-pres-private",
        "waiting",
        chat_id=1,
        project_id=proj["id"],
        owner_quiz={
            "q4": {
                "quiz_id": "q4",
                "state": "open",
                "question": "Reply to group?",
                "publication_chat_id": 1,
                "publication_evidence": "pre_exposure",
                "presence_contact": {"task_id": "q-pres-private", "binding_id": "tg:group1", "source_event_id": "ev-4"},
            }
        },
    )
    bind_task_to_project(tmp_path, "q-pres-private", proj["id"], origin={"absent": "system"})
    record_obligation(tmp_path, "owner_questions", "q-pres-private")

    # Active works:
    # Counted: 1 unbound Main Web root + 1 unbound Telegram DM root = 2
    write_task_result(tmp_path, "run-main-web", "running", chat_id=1)
    write_task_result(tmp_path, "run-main-dm", "running", chat_id=888777)
    # Excluded: Project root, Presence root, hidden root (0), A2A root (-5), subagent child
    write_task_result(tmp_path, "run-proj", "running", chat_id=proj["chat_id"], project_id=proj["id"])
    bind_task_to_project(tmp_path, "run-proj", proj["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "run-pres", "running", chat_id=(1 << 40) + 9, metadata={"presence_event_identity": "ev-9"})
    write_task_result(tmp_path, "run-hidden", "running", chat_id=0)
    write_task_result(tmp_path, "run-a2a", "running", chat_id=-5)
    write_task_result(tmp_path, "run-child", "running", chat_id=1, parent_task_id="run-main-web", delegation_role="subagent")

    # 5. Unanswered non-blocking question from a finished task (expired_terminal): counted separately as unanswered_finished!
    write_task_result(
        tmp_path,
        "q-finished-unanswered",
        "completed",
        chat_id=1,
        owner_quiz={
            "q-fin": {
                "quiz_id": "q-fin",
                "state": "expired_terminal",
                "question": "Follow up later?",
                "publication_chat_id": 1,
                "publication_evidence": "pre_exposure",
            }
        },
    )
    record_obligation(tmp_path, "owner_questions", "q-finished-unanswered")

    with monkeypatch.context() as counting:
        counting.setattr(chat_references, "published_question_addresses",
                         lambda *_a, **_k: pytest.fail("a count sought a card's address"))
        assert _question_counts(tmp_path) == ("3", "1", "0")
    assert main_room_snapshot(tmp_path)["active_works"] == "2"
    listed = main_decisions_snapshot(tmp_path, [], {})
    waiting = [row["quiz_state"] for row in listed["current_questions"] if question_waits(row)]
    assert listed["current_questions_complete"] is True and sorted(waiting) == ["expired_terminal", "open", "open", "open"]

    # Missing publication_evidence fails closed to "unknown" for both counters (matches main_decisions.py).
    write_task_result(
        tmp_path,
        "q-unproven",
        "waiting",
        chat_id=1,
        owner_quiz={"q5": {"state": "open", "question": "Unproven?"}},
    )
    record_obligation(tmp_path, "owner_questions", "q-unproven")
    snap_err = main_room_snapshot(tmp_path)
    assert snap_err["open_questions"] == "unknown"
    assert snap_err["unanswered_finished"] == "unknown"


def test_main_room_part_scope_and_change_only_semantics(tmp_path):
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "hi"})

    def _ctx(chat_id, metadata, messages=None):
        tool_ctx = SimpleNamespace(
            current_chat_id=chat_id,
            task_metadata=metadata,
            task_contract={},
            drive_root=tmp_path,
            budget_drive_root=tmp_path,
        )
        return SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), messages=list(messages or []), drive_root=tmp_path)

    # Direct owner Main turns (Web AND Telegram DM), hidden (0), A2A (<0), and subagents: excluded
    assert main_room_part(_ctx(1, {"work_kind": "owner", "owner_ingress": True})) == (None, "")
    assert main_room_part(_ctx(777000111, {"work_kind": "owner", "owner_ingress": True})) == (None, "")
    assert main_room_part(_ctx(0, {"work_kind": "owner"})) == (None, "")
    assert main_room_part(_ctx(-1001, {"work_kind": "owner"})) == (None, "")
    assert main_room_part(_ctx(42, {"delegation_role": "subagent", "parent_task_id": "r1", "project_id": "p1"})) == (None, "")

    # Project root, own-clock wake in Main, and Presence root: included
    part, sig = main_room_part(_ctx(42, {"work_kind": "owner", "project_id": "p1"}))
    assert part is not None and part.startswith("main_room (partial facts, not proof): ")
    assert "web_unread=untracked" in part and "last_human=2026-12-06T10:00:00Z" in part
    assert sig == part
    assert main_room_part(_ctx(1, {"initiator": "consciousness", "wake_cause": "own_clock"})) == (part, sig)
    assert main_room_part(_ctx(999, {"presence_event_identity": "ev-1", "focus": {"place_id": "tg:1"}})) == (part, sig)

    # Segment-level change-only: once intact row in view holds the same segment, returns None!
    existing = [bound_host_row(CONTEXT_FACTS_NAME, f"[Host facts] round 1 | {part}")]
    assert existing[0][HOST_CONTEXT_KIND_KEY] == CONTEXT_FACTS_NAME
    assert main_room_part(_ctx(42, {"work_kind": "owner", "project_id": "p1"}, messages=existing)) == (None, sig)

    # When a Main fact changes (new owner message), re-emits fresh segment!
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:30:00Z", "chat_id": 1, "direction": "in", "text": "ping"})
    updated, updated_sig = main_room_part(_ctx(42, {"work_kind": "owner", "project_id": "p1"}, messages=existing))
    assert updated is not None and "last_human=2026-12-06T10:30:00Z" in updated and updated_sig != sig


def test_non_web_stale_uses_room_revision_stamps_and_fails_closed_when_unstamped(tmp_path):
    """Stamped room_revisions['1'] proves stale_non_web_activity across feed=False rows; unstamped histories
    and unknown channels fail closed to 'unknown' without duplicating message_bus feed heuristics."""
    from ouroboros import main_room_state as mrs

    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "out", "text": "rev 1"}, feed=True, room_revisions=True)
    _write_prefs(tmp_path, {"main_seen_revision": 1})
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T11:00:00Z", "chat_id": 999888, "direction": "in", "text": "dm"})
    # Feed=False rows written on chat_id=1 after the DM do not carry room_revisions['1'].
    ds.append(
        tmp_path,
        "chat",
        {"ts": "2026-12-06T11:00:01Z", "chat_id": 1, "direction": "system", "type": "custody_notice", "card_row": "timeline", "text": "Saved"},
        feed=False,
    )
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T11:00:05Z", "chat_id": 1, "direction": "out", "text": "rev 2"}, feed=True, room_revisions=True)
    assert main_room_snapshot(tmp_path)["web_unread"] == "stale_non_web_activity"

    # Unknown last_human channel with unread > 0 fails closed to "unknown"; unread == 0 stays "0".
    assert mrs._web_unread(tmp_path, "unknown", None, None) == "unknown"
    _write_prefs(tmp_path, {"main_seen_revision": 2})
    assert mrs._web_unread(tmp_path, "unknown", None, None) == "0"

    # Unstamped real history resolves accurately via Main feed count, while truncated (>512) unstamped feeds fail closed.
    unstamped = tmp_path / "unstamped"
    unstamped.mkdir()
    ds.append(unstamped, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "out", "text": "u1"}, feed=True)
    dm_u = ds.append(unstamped, "chat", {"ts": "2026-12-06T11:00:00Z", "chat_id": 999888, "direction": "in", "text": "dm"})
    ds.append(unstamped, "chat", {"ts": "2026-12-06T11:00:05Z", "chat_id": 1, "direction": "out", "text": "u2"}, feed=True)
    _write_prefs(unstamped, {"main_seen_revision": 1})
    assert main_room_snapshot(unstamped)["web_unread"] == "stale_non_web_activity"
    # Truncated unstamped scan (exceeding cap without stamps) fails closed to None -> "unknown".
    for idx in range(mrs._NON_WEB_FEED_SCAN_CAP + 2):
        ds.append(unstamped, "chat", {"ts": f"2026-12-06T11:{(idx // 60) + 1:02d}:{idx % 60:02d}Z", "chat_id": 1, "direction": "system", "type": "task_summary", "text": f"s{idx}"}, feed=False)
    assert mrs._non_web_after_seen(unstamped, 1, 1, dm_u.seq, None) is None


def test_non_web_after_seen_bounds_sqlite_work_on_large_stamped_history(tmp_path):
    """Backward/forward revision-stamp probes stay O(1) on large Main histories (never full table scan)."""
    from contextlib import contextmanager
    from ouroboros import main_room_state as mrs

    def _measure(earlier_count: int, sub: str) -> tuple[bool | None, int]:
        root = tmp_path / sub
        root.mkdir()
        for idx in range(earlier_count):
            ds.append(root, "chat", {"ts": f"2026-12-06T08:{idx // 60:02d}:{idx % 60:02d}Z", "chat_id": 1, "direction": "out", "text": f"m{idx}"}, feed=True, room_revisions=True)
        dm = ds.append(root, "chat", {"ts": "2026-12-06T12:00:00Z", "chat_id": 999888, "direction": "in", "text": "dm"})
        ds.append(root, "chat", {"ts": "2026-12-06T12:00:05Z", "chat_id": 1, "direction": "out", "text": "reply"}, feed=True, room_revisions=True)
        ticks = [0]
        orig_tx = ds.transaction

        @contextmanager
        def _counted_tx(r, *, write=False, **kw):
            with orig_tx(r, write=write, **kw) as conn:
                conn.set_progress_handler(lambda: ticks.__setitem__(0, ticks[0] + 1) or 0, 100)
                try:
                    yield conn
                finally:
                    conn.set_progress_handler(None, 0)

        ds.transaction = _counted_tx
        try:
            res = mrs._non_web_after_seen(root, earlier_count, 1, dm.seq, None)
        finally:
            ds.transaction = orig_tx
        return res, ticks[0]

    res_small, ops_small = _measure(64, "small")
    res_large, ops_large = _measure(1000, "large")
    assert res_small is True and res_large is True
    assert ops_large <= max(ops_small * 2, ops_small + 10), f"Unbounded scan: 64->{ops_small}, 1000->{ops_large}"


def test_last_human_in_main_is_strictly_o1_across_many_rooms_and_excluded_notes(tmp_path):
    """_last_human_in_main makes ONE transaction and decodes O(1) rows at k=1 and k=50 non-project rooms,
    and bounds SQLite work on 1000 excluded agent notes (failing closed past the 512-row page cap)."""
    from contextlib import contextmanager

    from ouroboros import main_room_state as mrs
    from ouroboros.projects_registry import RoomResolver

    def _measure_rooms(room_count: int, sub: str) -> tuple[str, int, int]:
        root = tmp_path / sub
        root.mkdir()
        for unit in range(room_count):
            ds.append(root, "chat", {"ts": f"2026-12-05T10:{unit % 60:02d}:00Z", "chat_id": 2000 + unit, "direction": "in", "text": f"old room {unit}"})
        ds.append(root, "chat", {"ts": "2026-12-06T12:00:00Z", "chat_id": 1, "direction": "in", "text": "owner now"})
        resolver = RoomResolver(root, strict=True, reserved={})
        begins = [0]
        decoded = [0]
        orig_tx = ds.transaction
        orig_row = ds._row

        @contextmanager
        def _counted_tx(r, *, write=False, **kw):
            begins[0] += 1
            with orig_tx(r, write=write, **kw) as conn:
                yield conn

        def _counted_row(rec):
            decoded[0] += 1
            return orig_row(rec)

        ds.transaction = _counted_tx
        ds._row = _counted_row
        try:
            ts, _ch, _seq, _rev = mrs._last_human_in_main(root, frozenset(), resolver)
        finally:
            ds.transaction = orig_tx
            ds._row = orig_row
        return ts, begins[0], decoded[0]

    ts1, b1, d1 = _measure_rooms(1, "rooms_1")
    ts50, b50, d50 = _measure_rooms(50, "rooms_50")
    assert ts1 == "2026-12-06T12:00:00Z" and ts50 == "2026-12-06T12:00:00Z"
    assert b1 == 1 and b50 == 1, f"Transaction growth across rooms: {b1} -> {b50}"
    assert d1 == 1 and d50 == 1, f"Row decode growth across rooms: {d1} -> {d50}"

    def _measure_inbound(note_count: int, sub: str, *, include_newest_owner: bool) -> tuple[str, int]:
        root = tmp_path / sub
        root.mkdir()
        for idx in range(note_count):
            ds.append(
                root,
                "chat",
                {
                    "ts": f"2026-12-06T08:{idx // 60:02d}:{idx % 60:02d}Z",
                    "chat_id": 1,
                    "direction": "in",
                    "text": f"Agent note {idx}",
                    "system_type": "agent_note_received",
                    "declared_author": {"kind": "agent", "name": "Peer"},
                },
            )
        if include_newest_owner:
            ds.append(root, "chat", {"ts": "2026-12-06T12:00:00Z", "chat_id": 1, "direction": "in", "text": "owner now"})
        resolver = RoomResolver(root, strict=True, reserved={})
        ticks = [0]
        orig_tx = ds.transaction

        @contextmanager
        def _counted_tx(r, *, write=False, **kw):
            with orig_tx(r, write=write, **kw) as conn:
                conn.set_progress_handler(lambda: ticks.__setitem__(0, ticks[0] + 1) or 0, 100)
                try:
                    yield conn
                finally:
                    conn.set_progress_handler(None, 0)

        ds.transaction = _counted_tx
        try:
            ts, _ch, _seq, _rev = mrs._last_human_in_main(root, frozenset(), resolver)
        finally:
            ds.transaction = orig_tx
        return ts, ticks[0]

    ts_small, ops_small = _measure_inbound(64, "owner_64", include_newest_owner=True)
    ts_large, ops_large = _measure_inbound(1000, "owner_1000", include_newest_owner=True)
    assert ts_small == "2026-12-06T12:00:00Z" and ts_large == "2026-12-06T12:00:00Z"
    assert ops_large <= max(ops_small * 2, ops_small + 5), f"Unbounded owner lookup: 64->{ops_small}, 1000->{ops_large}"

    ts_ex1, ops_ex1 = _measure_inbound(600, "excluded_600", include_newest_owner=False)
    ts_ex2, ops_ex2 = _measure_inbound(1400, "excluded_1400", include_newest_owner=False)
    assert ts_ex1 == "unknown" and ts_ex2 == "unknown"
    assert ops_ex2 <= max(ops_ex1 * 2, ops_ex1 + 10), f"Unbounded excluded lookup: 600->{ops_ex1}, 1400->{ops_ex2}"


def test_round1_real_message_ingress_o1_vm_ticks_dm_notes_and_question_pill_parity(tmp_path, monkeypatch):
    """Covers Round 1 review findings for main_room_state:
    - F2: real supervisor.message_ingress.log_chat + accept_chat (NO manual room_revisions=True) works in BOTH
      directions (before seen -> '1', after seen -> 'stale_non_web_activity', CLI api_command -> 'stale_non_web_activity').
    - R1-01 + F4: O(1) SQLite VM ticks across K=1, 30, 100 rooms in BOTH distributions (Web newer AND transport newer),
      and >16 excluded agent_note_received rows in a non-chat_id=1 owner room still resolve the owner message.
    - R1-05: stateless legacy native quiz counts as open_questions; Project answered quiz with late_answer_delivery_unknown
      reconciles via unconfirmed_answers=1 until dismissed.
    """
    from contextlib import contextmanager

    from ouroboros import main_room_state as mrs
    from ouroboros.projects_registry import RoomResolver
    from supervisor import message_bus, message_ingress

    # 1. F2: real log_chat + accept_chat (no manual room_revisions=True).
    # Before seen: Telegram DM -> reply 1 (seen=1) -> reply 2 => web_unread == '1'
    r_before = tmp_path / "ingress_before"
    r_before.mkdir()
    monkeypatch.setattr(message_bus, "DATA_DIR", r_before)
    message_ingress.accept_chat(999888, 1, "early telegram", source="skill:telegram", client_message_id="tg:999888:1")
    message_ingress.log_chat("out", 1, 1, "normal reply 1", feed=True)
    message_ingress.log_chat("out", 1, 1, "normal reply 2", feed=True)
    _write_prefs(r_before, {"main_seen_revision": 1})
    assert main_room_snapshot(r_before)["web_unread"] == "1"

    # After seen: reply 1 (seen=1) -> Telegram DM -> reply 2 => web_unread == 'stale_non_web_activity'
    r_after = tmp_path / "ingress_after"
    r_after.mkdir()
    monkeypatch.setattr(message_bus, "DATA_DIR", r_after)
    message_ingress.log_chat("out", 1, 1, "normal reply 1", feed=True)
    message_ingress.accept_chat(999888, 1, "later telegram", source="skill:telegram", client_message_id="tg:999888:2")
    message_ingress.log_chat("out", 1, 1, "normal reply 2", feed=True)
    _write_prefs(r_after, {"main_seen_revision": 1})
    assert main_room_snapshot(r_after)["web_unread"] == "stale_non_web_activity"

    # CLI api_command after seen => 'stale_non_web_activity'
    r_cli = tmp_path / "ingress_cli"
    r_cli.mkdir()
    monkeypatch.setattr(message_bus, "DATA_DIR", r_cli)
    message_ingress.log_chat("out", 1, 1, "normal reply 1", feed=True)
    message_ingress.accept_chat(1, 1, "from cli", client_surface={"channel": "api_command"}, client_message_id="cli:1")
    message_ingress.log_chat("out", 1, 1, "normal reply 2", feed=True)
    _write_prefs(r_cli, {"main_seen_revision": 1})
    assert main_room_snapshot(r_cli)["web_unread"] == "stale_non_web_activity"

    # 2. R1-01: O(1) SQLite VM ticks across K=1, 30, 100 in BOTH distributions via tail fast-path.
    def _vm_ticks(k: int, *, transport_newer: bool, tag: str) -> tuple[str, int]:
        root = tmp_path / f"vm_{tag}_{k}"
        root.mkdir()
        for idx in range(k):
            ds.append(root, "chat", {"ts": f"2026-12-05T10:{idx % 60:02d}:00Z", "chat_id": 2000 + idx, "direction": "in", "text": f"r{idx}"})
        ds.append(root, "chat", {"ts": "2026-12-06T12:00:00Z", "chat_id": 1, "direction": "in", "text": "web"})
        if transport_newer:
            ds.append(root, "chat", {"ts": "2026-12-06T12:05:00Z", "chat_id": 2000 + k - 1, "direction": "in", "text": "tg-newest"})
        resolver = RoomResolver(root, strict=True, reserved={})
        ticks = [0]
        orig_tx = ds.transaction

        @contextmanager
        def _counted(r, *, write=False, **kw):
            with orig_tx(r, write=write, **kw) as conn:
                conn.set_progress_handler(lambda: ticks.__setitem__(0, ticks[0] + 1) or 0, 10)
                try:
                    yield conn
                finally:
                    conn.set_progress_handler(None, 0)

        ds.transaction = _counted
        try:
            ts, _ch, _seq, _rev = mrs._last_human_in_main(root, frozenset(), resolver)
        finally:
            ds.transaction = orig_tx
        return ts, ticks[0]

    for transport_newer, expected_ts, label in (
        (False, "2026-12-06T12:00:00Z", "web"),
        (True, "2026-12-06T12:05:00Z", "other"),
    ):
        t1, v1 = _vm_ticks(1, transport_newer=transport_newer, tag=label)
        t30, v30 = _vm_ticks(30, transport_newer=transport_newer, tag=label)
        t100, v100 = _vm_ticks(100, transport_newer=transport_newer, tag=label)
        assert t1 == expected_ts and t30 == expected_ts and t100 == expected_ts
        assert v100 <= max(v1 * 3, v1 + 30), f"VM growth ({label}): k1={v1}, k30={v30}, k100={v100}"

    # 3. F4: 20 excluded agent_note_received rows in Telegram DM room still resolve owner message (no 16-row cutoff).
    r_dm_notes = tmp_path / "dm_20_notes"
    r_dm_notes.mkdir()
    ds.append(r_dm_notes, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "old web"})
    ds.append(r_dm_notes, "chat", {"ts": "2026-12-06T11:00:00Z", "chat_id": 999888, "direction": "in", "text": "real dm"})
    for idx in range(70):  # >64 to exercise deep fallback path AND >16 excluded notes in one DM room!
        ds.append(
            r_dm_notes,
            "chat",
            {
                "ts": f"2026-12-06T11:{(idx // 60) + 1:02d}:{idx % 60:02d}Z",
                "chat_id": 999888,
                "direction": "in",
                "text": f"Agent note {idx}",
                "system_type": "agent_note_received",
                "declared_author": {"kind": "agent", "name": "Peer"},
            },
        )
    assert main_room_snapshot(r_dm_notes)["last_human"] == "2026-12-06T11:00:00Z"

    # 4. R1-05: stateless native quiz counts as open_questions; Project late undelivered answer counts in unconfirmed_answers.
    r_quiz = tmp_path / "quiz_pill_parity"
    r_quiz.mkdir()
    proj = create_project(r_quiz, "pill-proj", name="Pill Proj", origin="owner_ui")
    write_task_result(
        r_quiz,
        "q-legacy-stateless",
        "waiting",
        chat_id=1,
        owner_quiz={
            "q-stateless": {
                "quiz_id": "q-stateless",
                "question": "Legacy stateless open?",
                "publication_chat_id": 1,
                "publication_evidence": "pre_exposure",
            }
        },
    )
    record_obligation(r_quiz, "owner_questions", "q-legacy-stateless")
    write_task_result(
        r_quiz,
        "q-proj-undelivered",
        "completed",
        chat_id=proj["chat_id"],
        project_id=proj["id"],
        owner_quiz={
            "q-late": {
                "quiz_id": "q-late",
                "state": "answered",
                "question": "Late answer?",
                "publication_chat_id": proj["chat_id"],
                "publication_evidence": "pre_exposure",
                "delivery": {"kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown"},
            }
        },
    )
    bind_task_to_project(r_quiz, "q-proj-undelivered", proj["id"], origin={"absent": "system"})
    record_obligation(r_quiz, "owner_questions", "q-proj-undelivered")
    snap_q = main_room_snapshot(r_quiz)
    assert snap_q["open_questions"] == "1"
    assert snap_q["unanswered_finished"] == "0"
    assert snap_q["unconfirmed_answers"] == "1"
    # Dismissing the undelivered answer drops unconfirmed_answers back to '0'.
    write_task_result(
        r_quiz,
        "q-proj-undelivered",
        "completed",
        chat_id=proj["chat_id"],
        project_id=proj["id"],
        owner_quiz={
            "q-late": {
                "quiz_id": "q-late",
                "state": "answered",
                "question": "Late answer?",
                "publication_chat_id": proj["chat_id"],
                "publication_evidence": "pre_exposure",
                "delivery": {
                    "kind": "answer",
                    "state": "owed",
                    "reason_code": "late_answer_delivery_unknown",
                    "dismissed_at": "2026-12-06T12:00:00Z",
                },
            }
        },
    )
    assert main_room_snapshot(r_quiz)["unconfirmed_answers"] == "0"


def test_round2_o1_deep_tail_16_excluded_rooms_and_exact_512_cap(tmp_path, monkeypatch):
    """Covers Round 2 review findings (Astra R2-01, R2-06 + Neon R2-F1):
    - O(1) SQLite VM ticks at K=1/30/100 across 65 Main replies (Web & transport newest), K rooms AFTER Web,
      and Telegram-only installs with 70 TG rows + K older rooms.
    - 15, 16, and 17 single-note rooms above 65 Main replies preserve the proven Web owner (no 16-room false unknown).
    - Exact 511/512/513 cap boundary in _non_web_after_seen via real message_ingress.
    """
    from ouroboros import dialogue_store as ds
    from ouroboros.main_room_state import _last_human_in_main
    from ouroboros.projects_registry import RoomResolver
    from supervisor import message_bus, message_ingress

    def _measure_vm(root):
        ticks = [0]
        orig_tx = ds.transaction

        class _Tx:
            def __init__(self, cm):
                self._cm = cm

            def __enter__(self):
                conn = self._cm.__enter__()
                conn.set_progress_handler(lambda: ticks.__setitem__(0, ticks[0] + 1) or 0, 10)
                return conn

            def __exit__(self, *a):
                return self._cm.__exit__(*a)

        monkeypatch.setattr(ds, "transaction", lambda *a, **kw: _Tx(orig_tx(*a, **kw)))
        try:
            res = _last_human_in_main(root, frozenset(), RoomResolver(root, strict=True, reserved={}))
        finally:
            monkeypatch.setattr(ds, "transaction", orig_tx)
        return ticks[0], res

    # 1. 65 Main replies (Web newest & transport newest) + K rooms AFTER Web + Telegram-only install: strictly O(1)!
    for mode in ("replies65_web", "replies65_tg", "k_after_web", "tg_only_70"):
        measured = []
        for k in (1, 30, 100):
            root = tmp_path / f"{mode}_{k}"
            root.mkdir()
            if mode in ("replies65_web", "replies65_tg"):
                for i in range(k):
                    ds.append(root, "chat", {"ts": f"2026-12-06T08:{i // 60:02d}:{i % 60:02d}Z", "chat_id": 600000 + i, "direction": "in", "text": f"old {i}"})
                ds.append(root, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "web"})
                if mode == "replies65_tg":
                    ds.append(root, "chat", {"ts": "2026-12-06T10:01:00Z", "chat_id": 777001, "direction": "in", "text": "tg"})
                for j in range(65):
                    ds.append(root, "chat", {"ts": f"2026-12-06T11:{j // 60:02d}:{j % 60:02d}Z", "chat_id": 1, "direction": "out", "text": f"r{j}"})
            elif mode == "k_after_web":
                ds.append(root, "chat", {"ts": "2026-12-06T09:00:00Z", "chat_id": 1, "direction": "in", "text": "web"})
                for i in range(k):
                    ds.append(root, "chat", {"ts": f"2026-12-06T10:{i // 60:02d}:{i % 60:02d}Z", "chat_id": 600000 + i, "direction": "in", "text": f"dm {i}"})
            else:  # tg_only_70
                for i in range(k):
                    ds.append(root, "chat", {"ts": f"2026-12-06T08:{i // 60:02d}:{i % 60:02d}Z", "chat_id": 600000 + i, "direction": "in", "text": f"old {i}"})
                for j in range(70):
                    ds.append(root, "chat", {"ts": f"2026-12-06T10:{j // 60:02d}:{j % 60:02d}Z", "chat_id": 777001, "direction": "in", "text": f"tg {j}"})
            vm, res = _measure_vm(root)
            measured.append(vm)
            expected_ch = "web" if mode == "replies65_web" else "non_web"
            assert res[1] == expected_ch, (mode, k, res)
        assert measured[2] <= measured[0] + 10, (mode, measured)

    # 2. 15, 16, 17 single-note rooms above 65 Main replies keep the proven Web owner (no 16-room false unknown).
    r_notes = tmp_path / "notes_17_rooms"
    r_notes.mkdir()
    ds.append(r_notes, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "web"})
    for j in range(65):
        ds.append(r_notes, "chat", {"ts": "2026-12-06T10:04:00Z", "chat_id": 1, "direction": "out", "text": "reply"})
    for i in range(17):
        ds.append(r_notes, "chat", {
            "ts": "2026-12-06T11:00:00Z", "chat_id": 888000 + i, "direction": "in",
            "system_type": "agent_note_received", "declared_author": {"kind": "agent", "name": "Peer"}, "text": "note",
        })
        if i in (14, 15, 16):
            res_n = _last_human_in_main(r_notes, frozenset(), RoomResolver(r_notes, strict=True, reserved={}))
            assert res_n[:2] == ("2026-12-06T10:00:00Z", "web"), (i + 1, res_n)

    # 3. R2-06: exact 511 / 512 / 513 row boundary after real Telegram DM -> stale / stale / unknown.
    r_cap = tmp_path / "cap_512"
    r_cap.mkdir()
    monkeypatch.setattr(message_bus, "DATA_DIR", r_cap)
    message_ingress.log_chat("out", 1, 1, "seen", feed=True)
    message_ingress.accept_chat(555501, 1, "DM after seen", source="skill:telegram", client_message_id="tg:555501:4")
    message_ingress.log_chat("out", 1, 1, "unread", feed=True)
    _write_prefs(r_cap, {"main_seen_revision": 1})
    seen_cap = {}
    for i in range(513):
        if i in (510, 511, 512):
            seen_cap[i + 1] = main_room_snapshot(r_cap)["web_unread"]
        ds.append(r_cap, "chat", {"direction": "system", "chat_id": 1, "type": "task_summary", "text": "card", "ts": "2026-12-06T18:00:00Z"})
    assert seen_cap == {511: "stale_non_web_activity", 512: "stale_non_web_activity", 513: "unknown"}, seen_cap


def test_registry_change_after_topology_never_drops_new_admitted_project_question(tmp_path, monkeypatch):
    """If a Project is created between ``_classify_recipient`` and ``main_room_snapshot(..., topology=...)``,
    B publishes an open question there on its admitted chat alone, and A closes before ``read_current_questions``,
    the stale ``projects`` map cannot drop B to zero: the boundary stamp fails closed to ``unknown``."""
    from ouroboros import main_room_state as mrs
    from ouroboros.owner_quiz import record_asked, record_closed, record_publication

    existing = create_project(tmp_path, "existing", name="Existing")
    write_task_result(tmp_path, "asker-a", "waiting", chat_id=1)
    record_asked(tmp_path, "asker-a", quiz_id="qa", question="Keep A?", options=["Yes"], chat_id=1)
    record_publication(tmp_path, "asker-a", "qa", 1)

    tool_ctx = SimpleNamespace(
        current_chat_id=existing["chat_id"], task_metadata={"work_kind": "owner"},
        task_contract={}, drive_root=tmp_path, budget_drive_root=tmp_path,
    )
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), messages=[], drive_root=tmp_path)
    assert _question_counts(tmp_path) == ("1", "0", "0")
    part_before, _ = main_room_part(ctx)
    assert part_before is not None and "open_questions=1, unanswered_finished=0, active_works=0" in part_before

    seen = []
    real_snapshot = mrs.main_room_snapshot

    def interleave_before_snapshot(root, *, topology=None):
        fresh = create_project(tmp_path, "fresh", name="Fresh")
        write_task_result(tmp_path, "asker-b", "waiting", chat_id=fresh["chat_id"])
        record_asked(tmp_path, "asker-b", quiz_id="qb", question="Ship B?", options=["Yes"], chat_id=fresh["chat_id"])
        record_publication(tmp_path, "asker-b", "qb", fresh["chat_id"])
        closed = record_closed(tmp_path, "asker-a", quiz_id="qa", reason="Superseded by B", actor_task_id="asker-a")
        snap = real_snapshot(root, topology=topology)
        seen.append((
            topology is not None,
            closed["ok"],
            (snap["open_questions"], snap["unanswered_finished"], snap["unconfirmed_answers"]),
        ))
        return snap

    with monkeypatch.context() as racing:
        racing.setattr(mrs, "main_room_snapshot", interleave_before_snapshot)
        part_during, _ = main_room_part(ctx)

    assert seen == [(True, True, ("unknown", "unknown", "unknown"))]
    assert part_during is not None and (
        "open_questions=unknown, unanswered_finished=unknown, unconfirmed_answers=unknown" in part_during
    )
    assert _question_counts(tmp_path) == ("1", "0", "0")
    assert main_room_part(ctx)[0] == part_before
    listed = main_decisions_snapshot(tmp_path, [], {})
    assert listed["current_questions_complete"] is True
    assert [row["task_id"] for row in listed["current_questions"] if question_waits(row)] == ["asker-b"]
