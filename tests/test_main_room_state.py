"""Tests for cache-safe live Main-room state facts (ouroboros/main_room_state.py)."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

from ouroboros import dialogue_store as ds
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
from ouroboros.main_room_state import main_room_part, main_room_snapshot


def _write_prefs(root, payload, *, mtime=None):
    path = root / "state" / "ui_preferences.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_main_room_snapshot_untracked_and_canonical_web_plus_telegram_dm(tmp_path):
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:00:00Z", "chat_id": 1, "direction": "in", "text": "hello web"})
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:05:00Z", "chat_id": 1, "direction": "out", "text": "reply 1"})
    # Telegram DM inbound lives under numeric owner chat_id (not 1, not a Project, not a Place)
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:10:00Z", "chat_id": 999888, "direction": "in", "text": "hello tg"})

    snap = main_room_snapshot(tmp_path)
    assert snap["web_unread"] == "untracked"
    assert snap["last_human"] == "2026-12-06T10:10:00Z"
    assert snap["open_questions"] == "0"
    assert snap["active_works"] == "0"


def test_main_room_snapshot_unread_subtracting_read_ahead_and_stale_non_web(tmp_path):
    for i in range(5):
        ds.append(
            tmp_path,
            "chat",
            {"ts": f"2026-12-06T10:0{i}:00Z", "chat_id": 1, "direction": "out", "text": f"msg {i}"},
            feed=True,
        )
    # 5 rows in room 1 -> revision = 5; cursor at 1 with read_ahead [3, 4] -> unread = 5 - 1 - 2 = 2
    _write_prefs(tmp_path, {"main_seen_revision": 1, "read_ahead_revisions": {"1": [[3, 4]]}})
    snap = main_room_snapshot(tmp_path)
    assert snap["web_unread"] == "2"

    # When owner replies via Telegram DM AFTER ui_preferences.json mtime, web_unread reports stale_non_web_activity
    _write_prefs(
        tmp_path,
        {"main_seen_revision": 1, "read_ahead_revisions": {"1": [[3, 4]]}},
        mtime=1700000000,  # 2023-11-14T22:13:20Z, older than 2026 Telegram DM
    )
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T12:00:00Z", "chat_id": 999888, "direction": "in", "text": "tg reply"})
    snap_stale = main_room_snapshot(tmp_path)
    assert snap_stale["last_human"] == "2026-12-06T12:00:00Z"
    assert snap_stale["web_unread"] == "stale_non_web_activity"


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

    # Project root: included
    part, sig = main_room_part(_ctx(42, {"work_kind": "owner", "project_id": "p1"}))
    assert part is not None and part.startswith("main_room (partial facts, not proof): ")
    assert "web_unread=untracked" in part and "last_human=2026-12-06T10:00:00Z" in part
    assert sig == part

    # Own-clock wake in Main (chat_id=1!): included!
    wake_part, wake_sig = main_room_part(_ctx(1, {"initiator": "consciousness", "wake_cause": "own_clock"}))
    assert wake_part == part and wake_sig == sig

    # Presence root: included!
    pres_part, _ = main_room_part(_ctx(999, {"presence_event_identity": "ev-1", "focus": {"place_id": "tg:1"}}))
    assert pres_part == part

    # Segment-level change-only: once intact row in view holds the same segment, returns None!
    existing = [bound_host_row(CONTEXT_FACTS_NAME, f"[Host facts] round 1 | {part}")]
    assert existing[0][HOST_CONTEXT_KIND_KEY] == CONTEXT_FACTS_NAME
    assert main_room_part(_ctx(42, {"work_kind": "owner", "project_id": "p1"}, messages=existing)) == (None, sig)

    # When a Main fact changes (new owner message), re-emits fresh segment!
    ds.append(tmp_path, "chat", {"ts": "2026-12-06T10:30:00Z", "chat_id": 1, "direction": "in", "text": "ping"})
    updated, updated_sig = main_room_part(_ctx(42, {"work_kind": "owner", "project_id": "p1"}, messages=existing))
    assert updated is not None and "last_human=2026-12-06T10:30:00Z" in updated and updated_sig != sig
