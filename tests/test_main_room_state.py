"""Tests for cache-safe live Main-room state facts (ouroboros/main_room_state.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

from ouroboros import dialogue_store as ds
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
from ouroboros.gateway.ui_preferences import record_model_recent
from ouroboros.main_room_state import main_room_part, main_room_snapshot
from ouroboros.obligations import add as record_obligation
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.task_results import write_task_result


def _write_prefs(root, payload):
    path = root / "state" / "ui_preferences.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_main_room_snapshot_provenance_filters_agent_notes_repair_and_place_chats(tmp_path):
    # Real owner message in Web Main
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "hello web"})
    # Newer non-owner rows in chat_id=1 must NOT overwrite last_human:
    ds.append(
        tmp_path,
        "chat",
        {
            "ts": "2026-12-06T10:05:00Z",
            "chat_id": 1,
            "direction": "in",
            "text": "Peer note from another Ouroboros",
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


def test_main_room_snapshot_colliding_telegram_dm_and_project_chat_id(tmp_path):
    proj = create_project(tmp_path, "collide", name="Colliding Project", origin="owner_ui")
    shared_chat = proj["chat_id"]
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "old web"})
    # Telegram DM sharing the Project's numeric chat_id counts as Main owner speech:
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

    # Direct Telegram DM turn on that colliding chat_id must NOT receive Project-only main_room facts:
    tool_ctx = SimpleNamespace(
        current_chat_id=shared_chat,
        task_id="dm-turn",
        task_metadata={"work_kind": "owner", "source": "skill:telegram", "client_message_id": f"tg:{shared_chat}:1001"},
        task_contract={},
        drive_root=tmp_path,
        budget_drive_root=tmp_path,
    )
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=tool_ctx), messages=[], drive_root=tmp_path)
    assert main_room_part(ctx) == (None, "")


def test_main_room_snapshot_unread_corrupt_prefs_and_unrelated_pref_writes(tmp_path):
    for i in range(5):
        ds.append(
            tmp_path,
            "chat",
            {"ts": f"2026-12-06T10:0{i}:00Z", "chat_id": 1, "direction": "out", "text": f"msg {i}"},
            feed=True,
        )
    # Corrupt ui_preferences.json must fail closed as "unknown", never "untracked"!
    prefs_path = tmp_path / "state" / "ui_preferences.json"
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text("{corrupt json", encoding="utf-8")
    assert main_room_snapshot(tmp_path)["web_unread"] == "unknown"

    # Valid cursor at 1 with read_ahead [3, 4] -> unread = 5 - 1 - 2 = 2
    _write_prefs(tmp_path, {"main_seen_revision": 1, "read_ahead_revisions": {"1": [[3, 4]]}})
    assert main_room_snapshot(tmp_path)["web_unread"] == "2"

    # Owner replies via Telegram DM after seen_revision=1, THEN an unrelated preference write
    # (record_model_recent) updates ui_preferences.json's mtime: web_unread MUST STILL report stale_non_web_activity!
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T12:00:00Z", "chat_id": 999888, "direction": "in", "text": "tg reply"})
    record_model_recent(tmp_path, "anthropic/claude-opus-4-6")
    snap_stale = main_room_snapshot(tmp_path)
    assert snap_stale["last_human"] == "2026-12-06T12:00:00Z"
    assert snap_stale["web_unread"] == "stale_non_web_activity"


def test_main_room_snapshot_nonzero_open_questions_and_active_works(tmp_path):
    proj = create_project(tmp_path, "work-proj", name="Work Project", origin="owner_ui")

    # Open questions:
    # 1. Unanswered Main quiz (COUNTED)
    write_task_result(
        tmp_path,
        "q-main-open",
        "waiting",
        chat_id=1,
        owner_quiz={"q1": {"state": "open", "publication_chat_id": 1}},
    )
    record_obligation(tmp_path, "owner_questions", "q-main-open")
    # 2. Answered Main quiz awaiting delivery (NOT counted as an open question)
    write_task_result(
        tmp_path,
        "q-main-answered",
        "waiting",
        chat_id=1,
        owner_quiz={"q2": {"state": "answered", "publication_chat_id": 1, "delivery": {"kind": "answer", "state": "owed"}}},
    )
    record_obligation(tmp_path, "owner_questions", "q-main-answered")
    # 3. Project-room open quiz (NOT counted in Main)
    write_task_result(
        tmp_path,
        "q-proj-open",
        "waiting",
        chat_id=proj["chat_id"],
        project_id=proj["id"],
        owner_quiz={"q3": {"state": "open", "publication_chat_id": proj["chat_id"]}},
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
        owner_quiz={"q4": {"state": "open", "publication_chat_id": 1, "presence_contact": {"task_id": "q-pres-private"}}},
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

    snap = main_room_snapshot(tmp_path)
    assert snap["open_questions"] == "2"
    assert snap["active_works"] == "2"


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
