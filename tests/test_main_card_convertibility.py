"""Tests for server-owned Main card convertibility, Main delivery flags, and duplicate-mirror suppression."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ouroboros.project_completion_facts import same_attempt_ending
from ouroboros.project_placement import card_role_meta, convertible_to_project
from ouroboros.terminal_projection import _main_mirror_already_delivered
from ouroboros.tools.owner_delivery import deliver_owner_event

_VALID_REF = {
    "chat_id": 1,
    "client_message_id": "cm-1",
    "ts": "2026-12-06T10:00:00Z",
    "text_sha256": "a" * 64,
}


@pytest.mark.parametrize(
    ("record", "kwargs", "expected"),
    [
        # Positive cases: unbound Main roots with a real 1-click naming source
        ({"chat_id": 1, "origin_message_ref": _VALID_REF, "metadata": {"work_kind": "owner"}}, {}, True),
        ({"chat_id": 1, "api_admission": {"token": "t1", "status": "accepted"}, "metadata": {"work_kind": "owner"}}, {}, True),
        ({"chat_id": 1, "title": "My autonomous audit", "metadata": {"work_kind": "consciousness", "own_declared": True}}, {}, True),
        ({"chat_id": 1, "suggested_name": "Draft plan", "model_coined_name": "Draft plan", "metadata": {}}, {}, True),
        ({"chat_id": 1, "_admission_token": "tok", "metadata": {"work_kind": "owner", "source": "api_task"}}, {}, True),
        # Negative cases: Presence, wakes, schedules, subagents, bound rooms, untitled unknown
        (
            {"chat_id": 1, "title": "Group chat", "place_origin": {"place_id": "tg:1"}, "metadata": {"focus": {"place_id": "tg:1"}}},
            {},
            False,
        ),
        (
            {"chat_id": 1, "metadata": {"presence_event_identity": "ev-1", "presence": {"place": {"label": "Chat"}}}},
            {},
            False,
        ),
        (
            {"chat_id": 1, "title": "Nightly wake check", "metadata": {"initiator": "consciousness", "wake_cause": "own_clock", "work_kind": "consciousness"}},
            {},
            False,
        ),
        (
            {"chat_id": 1, "metadata": {"schedule_occurrence": "occ-1", "work_kind": "owner"}},
            {},
            False,
        ),
        (
            {"chat_id": 1, "schedule_name": "Daily brief", "metadata": {"work_kind": "owner"}},
            {},
            False,
        ),
        (
            {"chat_id": 1, "origin_message_ref": _VALID_REF, "delegation_role": "subagent", "parent_task_id": "root-1"},
            {},
            False,
        ),
        (
            {"chat_id": 1, "origin_message_ref": _VALID_REF, "project_id": "proj-1"},
            {},
            False,
        ),
        (
            {"chat_id": 1, "origin_message_ref": _VALID_REF},
            {"bound": True},
            False,
        ),
        (
            {"chat_id": 777000111, "origin_message_ref": {**_VALID_REF, "chat_id": 777000111}, "metadata": {"work_kind": "owner"}},
            {},
            True,
        ),
        (
            {"chat_id": 1, "origin_message_ref": _VALID_REF},
            {"main_room": False},
            False,
        ),
        (
            {"chat_id": 0, "origin_message_ref": _VALID_REF},
            {},
            False,
        ),
        (
            {"chat_id": -1001, "origin_message_ref": _VALID_REF},
            {},
            False,
        ),
        (
            {"chat_id": 1, "metadata": {}},
            {},
            False,
        ),
    ],
)
def test_convertible_to_project_matrix(record, kwargs, expected):
    assert convertible_to_project(record, **kwargs) is expected


def test_card_role_meta_and_same_attempt_ending_project_flags():
    result = {
        "task_id": "t-1",
        "chat_id": 1,
        "status": "completed",
        "origin_message_ref": _VALID_REF,
        "main_message_sent": True,
        "metadata": {"work_kind": "owner"},
    }
    assert card_role_meta(result) == {"convertible_to_project": True, "main_message_sent": True}
    ending = same_attempt_ending(result, {}, offer=None, final=True)
    assert ending["convertible_to_project"] is True
    assert ending["main_message_sent"] is True


def test_owner_delivery_tracks_main_message_sent_and_clears_latest_on_project_send(tmp_path):
    class FakeQueue:
        def __init__(self):
            self.items = []

        def put_nowait(self, item):
            self.items.append(item)

    ctx = SimpleNamespace(
        drive_root=tmp_path,
        task_id="proj-root-1",
        task_metadata={"delegation_role": "root"},
        event_queue=FakeQueue(),
        pending_events=[],
    )

    with patch("ouroboros.tools.owner_delivery._resolved_room", return_value=(1, None)):
        mode = deliver_owner_event(
            ctx,
            {"type": "send_message", "chat_id": 1, "text": "Urgent notice", "system_type": "main_notice"},
            retain_dialogue=False,
        )
    assert mode == "live"
    assert getattr(ctx, "_main_message_sent", False) is True
    assert getattr(ctx, "_main_message_sent_latest", False) is True

    # A later message to the Project room clears _main_message_sent_latest so the final mirror stays owed.
    with patch("ouroboros.tools.owner_delivery._resolved_room", return_value=(77, "Launch")):
        mode2 = deliver_owner_event(
            ctx,
            {"type": "send_message", "chat_id": 77, "text": "Full room answer", "system_type": "proactive_message"},
            retain_dialogue=False,
        )
    assert mode2 == "live"
    assert getattr(ctx, "_main_message_sent", False) is True
    assert getattr(ctx, "_main_message_sent_latest", True) is False


def test_owner_delivery_marks_deferred_quiz_to_main_as_main_message_sent(tmp_path):
    ctx = SimpleNamespace(
        drive_root=tmp_path,
        task_id="wake-1",
        task_metadata={"delegation_role": "root"},
        event_queue=None,
        pending_events=[],
    )
    with patch("ouroboros.tools.owner_delivery._resolved_room", return_value=(1, None)):
        mode = deliver_owner_event(
            ctx,
            {"type": "send_quiz", "chat_id": 1, "question": "Proceed?"},
            retain_dialogue=False,
        )
    assert mode == "deferred"
    assert getattr(ctx, "_main_message_sent", False) is True
    assert getattr(ctx, "_main_message_sent_latest", False) is False


def test_main_mirror_already_delivered_suppresses_only_clean_silent_latest_main():
    clean = {
        "status": "completed",
        "wake_silent": True,
        "main_message_sent": True,
        "main_message_sent_latest": True,
        "terminal_origin": "model_final",
        "outcome_axes": {"lifecycle": {"status": "completed"}, "objective": {"status": "pass"}},
    }
    assert _main_mirror_already_delivered(clean, {"status": "completed"}) is True

    # Never suppress when latest message was in the Project room instead of Main
    assert _main_mirror_already_delivered({**clean, "main_message_sent_latest": False}, {"status": "completed"}) is False
    # Never suppress when task did not finish silent
    assert _main_mirror_already_delivered({**clean, "wake_silent": False}, {"status": "completed"}) is False
    # Never suppress host notices or salvage
    assert _main_mirror_already_delivered({**clean, "terminal_host_notice": "Budget limit reached"}, {"status": "completed"}) is False
    assert _main_mirror_already_delivered({**clean, "terminal_origin": "host_salvage"}, {"status": "completed"}) is False
    # Never suppress Done with warnings (e.g., author acceptance over review FAIL) or Failed!
    warned = {
        **clean,
        "outcome_axes": {
            "lifecycle": {"status": "completed"},
            "objective": {"status": "pass", "source": "author_acceptance"},
            "review": {"status": "fail"},
        },
    }
    assert _main_mirror_already_delivered(warned, {"status": "completed"}) is False
    failed = {
        **clean,
        "outcome_axes": {"lifecycle": {"status": "completed"}, "review": {"status": "fail"}},
    }
    assert _main_mirror_already_delivered(failed, {"status": "completed"}) is False
