"""Tests for server-owned Main card convertibility, Main delivery flags, and duplicate-mirror suppression."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from ouroboros.gateway.work_projection import works_snapshot
from ouroboros.presence_owner_contact import send_main_message
from ouroboros.project_completion_facts import same_attempt_ending
from ouroboros.project_placement import card_role_meta, convertible_to_project
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.review_overrides import WORK_KEY as REVIEW_OVERRIDES_KEY
from ouroboros.task_results import write_task_result
from ouroboros.terminal_projection import _main_mirror_already_delivered, _project_row, live_terminal_event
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
        (
            {
                "chat_id": 1,
                "origin_message_ref": _VALID_REF,
                "metadata": {
                    "origin_message_snapshot": {
                        "placeholder_text": "(file attached)",
                        "attachments": [{"name": "spec.pdf", "upload": "up-1"}],
                    }
                },
            },
            {},
            True,
        ),
        (
            {"chat_id": 777000111, "origin_message_ref": {**_VALID_REF, "chat_id": 777000111}, "metadata": {"work_kind": "owner"}},
            {},
            True,
        ),
        # Negative cases: Presence, wakes, schedules, subagents, bound rooms, unaccepted API, legacy Continue, unavailable placeholder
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
        # Existing 409 conversion cases: unaccepted API admission, legacy Continue wrapper title, unavailable attachment-only opening
        (
            {"chat_id": 1, "api_admission": {"token": "t1", "status": "requested"}, "metadata": {"work_kind": "owner", "source": "api_task"}},
            {},
            False,
        ),
        (
            {"chat_id": 1, "title": "Continue: Old harbor work", "metadata": {"continuation": {"predecessor_task_id": "retired"}}},
            {},
            False,
        ),
        # Legitimate first episode with an authored title starting with "Continue: " stays convertible!
        (
            {"chat_id": 1, "title": "Continue: archive migration", "metadata": {"work_kind": "consciousness", "own_declared": True}},
            {},
            True,
        ),
        (
            {
                "chat_id": 1,
                "origin_message_ref": _VALID_REF,
                "metadata": {
                    "origin_message_snapshot": {
                        "placeholder_text": "(file attached)",
                        "attachments": [{"name": "design.pdf", "unavailable": "too_large"}],
                    }
                },
            },
            {},
            False,
        ),
    ],
)
def test_convertible_to_project_matrix(record, kwargs, expected):
    assert convertible_to_project(record, **kwargs) is expected


def test_card_role_meta_live_terminal_and_project_row_parity(tmp_path):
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

    live = live_terminal_event(tmp_path, {"type": "task_done", "task_id": "t-1", "chat_id": 1}, result)
    assert live["convertible_to_project"] is True
    assert live["main_message_sent"] is True

    projected = _project_row("t-1", result, {"ts": "2026-12-06T10:01:00Z", "chat_id": 1}, {"chat_id": 1})
    assert projected["convertible_to_project"] is True
    assert projected["main_message_sent"] is True

    # Historical pre-upgrade recovery without explicit main_message_sent boolean:
    legacy_contact = {
        "task_id": "p-1",
        "chat_id": 1,
        "owner_contacts": {"k1": {"fingerprint": "abc", "event": {"chat_id": 1, "system_type": "main_notice"}}},
        "metadata": {"presence_event_identity": "ev-1"},
    }
    assert card_role_meta(legacy_contact) == {"convertible_to_project": False, "main_message_sent": True}
    refused_contact = {
        "task_id": "p-2",
        "chat_id": 1,
        "owner_contacts": {"k1": {"fingerprint": "abc", "registration_refused": True}},
        "metadata": {"presence_event_identity": "ev-2"},
    }
    assert card_role_meta(refused_contact) == {"convertible_to_project": False}
    legacy_quiz = {
        "task_id": "p-3",
        "chat_id": 1,
        "owner_quiz": {"q1": {"publication_chat_id": 1, "state": "open", "presence_contact": {"task_id": "p-3"}}},
        "metadata": {"presence_event_identity": "ev-3"},
    }
    assert card_role_meta(legacy_quiz) == {"convertible_to_project": False, "main_message_sent": True}


def test_real_bound_project_main_notice_and_later_project_send(tmp_path):
    """Unmocked RoomResolver test: a genuinely bound Project root sending destination='main' sets
    _main_message_sent_latest=True (honoring ROOM_FIXED_ROW_TYPES), and a later Project send clears it."""
    class FakeQueue:
        def __init__(self):
            self.items = []

        def put_nowait(self, item):
            self.items.append(item)

    proj = create_project(tmp_path, "launch", name="Launch", origin="owner_ui")
    bind_task_to_project(tmp_path, "proj-root-1", proj["id"], origin={"absent": "system"})
    ctx = SimpleNamespace(
        drive_root=tmp_path,
        task_id="proj-root-1",
        task_metadata={"delegation_role": "root", "project_id": proj["id"]},
        event_queue=FakeQueue(),
        pending_events=[],
    )

    mode = deliver_owner_event(
        ctx,
        {"type": "send_message", "chat_id": 1, "text": "Urgent notice", "system_type": "main_notice"},
        retain_dialogue=False,
    )
    assert mode == "live"
    assert getattr(ctx, "_main_message_sent", False) is True
    assert getattr(ctx, "_main_message_sent_latest", False) is True
    assert _main_mirror_already_delivered(
        {
            "status": "completed",
            "wake_silent": True,
            "main_message_sent": ctx._main_message_sent,
            "main_message_sent_latest": ctx._main_message_sent_latest,
            "terminal_origin": "model_final",
            "outcome_axes": {"lifecycle": {"status": "completed"}, "objective": {"status": "pass"}},
        },
        {"status": "completed"},
    ) is True

    # A later message to the Project room clears _main_message_sent_latest so the final mirror stays owed.
    mode2 = deliver_owner_event(
        ctx,
        {"type": "send_message", "chat_id": proj["chat_id"], "text": "Full room answer", "system_type": "proactive_message"},
        retain_dialogue=False,
    )
    assert mode2 == "live"
    assert getattr(ctx, "_main_message_sent", False) is True
    assert getattr(ctx, "_main_message_sent_latest", True) is False

    # Bound Presence send_quiz with presence_contact marks _main_message_sent even though task is bound.
    ctx_quiz = SimpleNamespace(
        drive_root=tmp_path,
        task_id="proj-root-1",
        task_metadata={"delegation_role": "root", "project_id": proj["id"]},
        event_queue=None,
        pending_events=[],
    )
    mode_q = deliver_owner_event(
        ctx_quiz,
        {"type": "send_quiz", "chat_id": 1, "question": "Proceed?", "presence_contact": {"task_id": "proj-root-1"}},
        retain_dialogue=False,
    )
    assert mode_q == "deferred"
    assert getattr(ctx_quiz, "_main_message_sent", False) is True
    assert getattr(ctx_quiz, "_main_message_sent_latest", False) is False


def test_presence_send_main_message_deferred_and_rejoin_do_not_forge_latest(tmp_path):
    """Queued/deferred or rejoined Presence Main contact sets _main_message_sent but never falsely
    sets _main_message_sent_latest=True over a newer Project message."""
    proj = create_project(tmp_path, "pres-proj", name="Presence Project", origin="owner_ui")
    write_task_result(tmp_path, "pres-root-1", "running", chat_id=1, project_id=proj["id"])
    bind_task_to_project(tmp_path, "pres-root-1", proj["id"], origin={"absent": "system"})

    # 1. Queued/deferred delivery (event_queue=None): sets _main_message_sent, leaves _main_message_sent_latest False.
    ctx_def = SimpleNamespace(
        drive_root=tmp_path,
        task_id="pres-root-1",
        current_chat_id=1,
        task_metadata={"delegation_role": "root", "project_id": proj["id"]},
        event_queue=None,
        pending_events=[],
    )
    origin = {"task_id": "pres-root-1", "place_id": "tg:chat"}
    receipt = send_main_message(ctx_def, "Queued heads-up", origin, request_id="req-1")
    assert "queued" in receipt
    assert getattr(ctx_def, "_main_message_sent", False) is True
    assert getattr(ctx_def, "_main_message_sent_latest", False) is False

    # 2. Simulate a newer Project send (_main_message_sent_latest=False), then replay req-1:
    #    rejoining req-1 must NOT flip _main_message_sent_latest back to True.
    ctx_def._main_message_sent_latest = False
    rejoin = send_main_message(ctx_def, "Queued heads-up", origin, request_id="req-1")
    assert "rejoined" in rejoin
    assert getattr(ctx_def, "_main_message_sent", False) is True
    assert getattr(ctx_def, "_main_message_sent_latest", False) is False


def test_main_mirror_already_delivered_preserves_warnings_failures_and_review_overrides():
    clean = {
        "status": "completed",
        "wake_silent": True,
        "main_message_sent": True,
        "main_message_sent_latest": True,
        "terminal_origin": "model_final",
        "outcome_axes": {"lifecycle": {"status": "completed"}, "objective": {"status": "pass"}},
    }
    assert _main_mirror_already_delivered(clean, {"status": "completed"}) is True
    assert _main_mirror_already_delivered({**clean, "main_message_sent_latest": False}, {"status": "completed"}) is False
    assert _main_mirror_already_delivered({**clean, "wake_silent": False}, {"status": "completed"}) is False
    assert _main_mirror_already_delivered({**clean, "terminal_host_notice": "Budget limit reached"}, {"status": "completed"}) is False
    assert _main_mirror_already_delivered({**clean, "terminal_origin": "host_salvage"}, {"status": "completed"}) is False

    # Independent review_overrides (Telegram completion disclosure) must NEVER be suppressed!
    with_override = {
        **clean,
        REVIEW_OVERRIDES_KEY: {
            "count": 1,
            "latest": {"at": "2026-12-06T10:00:00Z", "reason": "fail", "task_id": "t-1", "text": "Missing check"},
        },
    }
    assert _main_mirror_already_delivered(with_override, {"status": "completed"}) is False
    # Unknown or exhausted source delivery warning must NEVER be suppressed!
    assert _main_mirror_already_delivered(clean, {"status": "completed"}, delivery={"state": "unknown"}) is False
    assert _main_mirror_already_delivered(clean, {"status": "completed"}, delivery={"state": "exhausted"}) is False
    assert _main_mirror_already_delivered(clean, {"status": "completed"}, delivery={"state": "acknowledged"}) is True

    # Tool description preserves base Project idea freedom (no "use only when" quota contradicting SYSTEM.md:23).
    from ouroboros.tools.control import _MESSAGE_DESTINATION_DESCRIPTION

    assert "use only when" not in _MESSAGE_DESTINATION_DESCRIPTION.lower()
    assert "it is not this task's answer" in _MESSAGE_DESTINATION_DESCRIPTION
    assert "reach them promptly in Main" in _MESSAGE_DESTINATION_DESCRIPTION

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


def test_works_snapshot_convertible_to_project_live_dm_and_presence(tmp_path):
    """Real works_snapshot parity for live direct Main, live queued Main, Telegram DM, and Presence."""
    write_task_result(
        tmp_path,
        "dm-owner-1",
        "running",
        chat_id=777000111,
        origin_message_ref={**_VALID_REF, "chat_id": 777000111},
        metadata={"work_kind": "owner"},
    )
    owners = [
        {"activity_id": "live-direct-1", "chat_id": 1, "kind": "direct_chat", "phase": "working", "started_at": 100.0},
        {"activity_id": "queued-owner-1", "chat_id": 1, "kind": "managed_task", "phase": "queued", "started_at": 101.0},
        {"activity_id": "dm-owner-1", "chat_id": 777000111, "kind": "managed_task", "phase": "working", "started_at": 102.0},
        {"activity_id": "pres-live-1", "chat_id": 1, "kind": "presence", "phase": "working", "started_at": 103.0},
    ]
    raw_facts = {
        "queued-owner-1": {"convertible_to_project": True},
        "pres-live-1": {"_presence_turn": True, "convertible_to_project": False},
    }
    snap = works_snapshot(tmp_path, owners, raw_facts)
    by_id = {w["work_id"]: w for w in snap["works"]}
    assert by_id["live-direct-1"]["convertible_to_project"] is True
    assert by_id["queued-owner-1"]["convertible_to_project"] is True
    assert by_id["dm-owner-1"]["convertible_to_project"] is True
    assert by_id["pres-live-1"]["convertible_to_project"] is False

    # Tail-only upkeep work (no live census row, current_row is None): keeps convertible_to_project=True from stored result.
    from ouroboros.post_task_checkpoint import release_post_task_synthesis, reserve_post_task_synthesis

    write_task_result(
        tmp_path,
        "upkeep-owner-1",
        "completed",
        chat_id=1,
        origin_message_ref=_VALID_REF,
        metadata={"work_kind": "owner"},
    )
    held = reserve_post_task_synthesis(tmp_path, "upkeep-owner-1")
    assert held is not None
    try:
        upkeep_snap = works_snapshot(tmp_path, [], {})
    finally:
        release_post_task_synthesis(held)
    upkeep_by_id = {w["work_id"]: w for w in upkeep_snap["works"]}
    assert upkeep_by_id["upkeep-owner-1"]["convertible_to_project"] is True
