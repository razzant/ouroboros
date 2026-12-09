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
    assert "convertible_to_project" not in projected, "mutable convertibility must stay read-time, never on disk"
    assert projected["main_message_sent"] is True

    # Consciousness terminal_root_projection persists immutable initiator without persisting convertible_to_project:
    wake_row = {
        "task_id": "wake-proj-1",
        "chat_id": 1,
        "status": "completed",
        "wake_silent": True,
        "metadata": {"initiator": "consciousness", "wake_cause": "own_clock"},
    }
    projected_wake = _project_row("wake-proj-1", wake_row, {"ts": "2026-12-06T10:02:00Z", "chat_id": 1}, {"chat_id": 1})
    assert projected_wake["initiator"] == "consciousness"
    assert "convertible_to_project" not in projected_wake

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

    # Non-text Project deliverable (send_document) after live main_notice also clears _main_message_sent_latest!
    deliver_owner_event(
        ctx,
        {"type": "send_message", "chat_id": 1, "text": "Heads-up 2", "system_type": "main_notice"},
        retain_dialogue=False,
    )
    assert ctx._main_message_sent_latest is True
    mode_doc = deliver_owner_event(
        ctx,
        {"type": "send_document", "chat_id": proj["chat_id"], "file_path": "/tmp/report.pdf", "caption": "Report"},
        retain_dialogue=False,
    )
    assert mode_doc == "live"
    assert ctx._main_message_sent is True
    assert ctx._main_message_sent_latest is False

    # Sticky-deferred Main send_message after live main_notice clears _main_message_sent_latest!
    deliver_owner_event(
        ctx,
        {"type": "send_message", "chat_id": 1, "text": "Heads-up 3", "system_type": "main_notice"},
        retain_dialogue=False,
    )
    assert ctx._main_message_sent_latest is True
    from ouroboros.tools import owner_delivery as od

    setattr(ctx, od._STICKY_ATTR, True)
    mode_def = deliver_owner_event(
        ctx,
        {"type": "send_message", "chat_id": 1, "text": "Deferred final", "system_type": "main_notice"},
        retain_dialogue=False,
    )
    assert mode_def == "deferred"
    assert ctx._main_message_sent is True
    assert ctx._main_message_sent_latest is False
    setattr(ctx, od._STICKY_ATTR, False)

    # Transient room-resolution failure on a newly accepted send clears _main_message_sent_latest (fail safe)!
    deliver_owner_event(
        ctx,
        {"type": "send_message", "chat_id": 1, "text": "Heads-up 4", "system_type": "main_notice"},
        retain_dialogue=False,
    )
    assert ctx._main_message_sent_latest is True
    orig_resolved = od._resolved_room
    try:
        od._resolved_room = lambda *_a, **_kw: (_ for _ in ()).throw(OSError("transient contention"))
        mode_err = deliver_owner_event(
            ctx,
            {"type": "send_message", "chat_id": proj["chat_id"], "text": "Real answer during lock"},
            retain_dialogue=False,
        )
    finally:
        od._resolved_room = orig_resolved
    assert mode_err == "live"
    assert ctx._main_message_sent is True
    assert ctx._main_message_sent_latest is False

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


def test_settled_continued_api_work_keeps_convertible_to_project_on_replay_and_live_terminal(tmp_path, monkeypatch):
    """A finished Continue of an unbound Main API task (no origin_message_ref on successor) keeps
    convertible_to_project=True on card_role_meta, history same_attempt_ending, and live_terminal_event
    even after leaving the active work census, and flips False once the family is bound to a Project."""
    from ouroboros.project_completion_facts import same_attempt_ending
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result, stamp_task_result_schema
    from ouroboros.task_store import patch_document
    from ouroboros.terminal_projection import live_terminal_event
    from supervisor.continuation_admission import admit_continuation, verified_work_episodes
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE

    _install_queue(tmp_path, monkeypatch)
    write_task_result(
        tmp_path,
        "api-ep1",
        STATUS_CANCELLED,
        chat_id=1,
        project_id="",
        root_task_id="api-ep1",
        title="Nightly API audit",
        description="Audit the release pipeline.",
        result="interrupted",
        cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"},
        deadline_at="2099-01-01T00:00:00+00:00",
        billing_group={
            "billing_group_id": "api-ep1",
            "billing_group_limit_usd": 20.0,
            "billing_group_limit_source": "initial_task_admission",
            "billing_group_limit_revision": "admission-1",
        },
        api_admission={"status": "accepted", "token": "adm-1"},
        metadata={"work_kind": "owner", "client_surface": {"channel": "api_task"}},
    )
    ack = admit_continuation("api-ep1", action_nonce=NONCE)
    assert ack["ok"], ack
    succ_id = ack["successor_task_id"]
    assert verified_work_episodes(tmp_path, succ_id) == ("api-ep1", succ_id)

    # Settle successor cleanly on disk with Continue: title and no origin_message_ref/api_admission of its own.
    patch_document(
        tmp_path,
        succ_id,
        lambda cur: stamp_task_result_schema({**cur, "status": "completed", "title": "Continue: Nightly API audit"}),
    )
    succ = load_task_result(tmp_path, succ_id, strict=True)
    assert succ is not None and not succ.get("origin_message_ref") and not succ.get("api_admission")

    # All three carriers agree: convertible_to_project=True even with empty active work census!
    assert card_role_meta(succ, drive_root=tmp_path)["convertible_to_project"] is True
    ending = same_attempt_ending(succ, {}, None, final=True, drive_root=tmp_path)
    assert ending["convertible_to_project"] is True
    live = live_terminal_event(tmp_path, {"type": "chat_live", "task_id": succ_id, "chat_id": 1}, succ)
    assert live["convertible_to_project"] is True

    # Paused Continue late-work routing-only census row with convertible_to_project preserves Episode 1 work_id!
    snap_paused = works_snapshot(
        tmp_path,
        [{"activity_id": succ_id, "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": 200.0}],
        {succ_id: {"running": True, "convertible_to_project": True}},
    )
    assert [w["work_id"] for w in snap_paused["works"]] == ["api-ep1"]

    # _bind_task_progress_for_task must NOT write mutable convertible_to_project onto append-only progress rows
    # (and must not crash on stub agents lacking .env):
    from ouroboros.agent import OuroborosAgent

    captured_meta: list[dict] = []
    stub_agent = SimpleNamespace(
        _current_chat_id=1,
        _current_task_metadata={**(succ.get("metadata") or {}), "budget_drive_root": str(tmp_path)},
        _bind_task_progress=lambda tid, cid, meta, att, record_only=False: captured_meta.append(meta) or (lambda *_a, **_k: None),
    )
    OuroborosAgent._bind_task_progress_for_task(
        stub_agent,
        {"id": succ_id, "title": "Continue: Nightly API audit", "budget_drive_root": str(tmp_path)},
    )
    assert captured_meta and "convertible_to_project" not in captured_meta[0]

    # Strict binding store errors (StoreError / ValueError) inside Continue fallback fail closed, never raising!
    from ouroboros import projects_registry as pr
    from ouroboros.store import StoreRetired

    for exc in (StoreRetired("bindings importing"), ValueError("malformed binding row")):
        monkeypatch.setattr(pr, "project_binding_for_task", lambda *_a, _e=exc, **_k: (_ for _ in ()).throw(_e))
        assert card_role_meta(succ, drive_root=tmp_path) == {"convertible_to_project": False}
    monkeypatch.undo()

    # Once Episode 1 is bound to a Project, the settled successor loses convertibility across ALL FOUR carriers
    # (card_role_meta, same_attempt_ending, live_terminal_event, AND /api/state works_snapshot during live/upkeep)—
    # even when it inherits a valid origin_message_ref (ordinary Web/Telegram owner Continue)!
    succ_with_ref = {**succ, "origin_message_ref": _VALID_REF}
    proj = create_project(tmp_path, "bound-api", name="Bound API", origin="owner_ui")
    bind_task_to_project(tmp_path, "api-ep1", proj["id"], origin={"absent": "system"})
    assert card_role_meta(succ, drive_root=tmp_path)["convertible_to_project"] is False
    assert card_role_meta(succ_with_ref, drive_root=tmp_path)["convertible_to_project"] is False
    assert same_attempt_ending(succ_with_ref, {}, None, final=True, drive_root=tmp_path)["convertible_to_project"] is False
    assert live_terminal_event(tmp_path, {"type": "chat_live", "task_id": succ_id, "chat_id": 1}, succ_with_ref)["convertible_to_project"] is False

    # /api/state works_snapshot with real bindings map AND while successor holds post-task synthesis upkeep:
    from ouroboros.post_task_checkpoint import release_post_task_synthesis, reserve_post_task_synthesis

    real_bindings = {
        "api-ep1": {"project_id": proj["id"], "chat_id": proj["chat_id"], "project_name": proj["name"]},
    }
    held_succ = reserve_post_task_synthesis(tmp_path, succ_id)
    assert held_succ is not None
    try:
        upkeep_bound = works_snapshot(tmp_path, [], {}, bindings=real_bindings)
        live_bound = works_snapshot(
            tmp_path,
            [{"activity_id": succ_id, "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": 210.0}],
            {},
            bindings=real_bindings,
        )
        # Also when a caller omits bindings=, fallback binding check on Episode 1 keeps convertible_to_project=False.
        no_bindings_bound = works_snapshot(tmp_path, [], {})
    finally:
        release_post_task_synthesis(held_succ)
    for snap_item in (upkeep_bound, live_bound, no_bindings_bound):
        by_wid = {w["work_id"]: w for w in snap_item["works"]}
        assert "api-ep1" in by_wid
        assert by_wid["api-ep1"]["convertible_to_project"] is False


def test_three_episode_continue_middle_bound_keeps_parity_across_all_carriers(tmp_path, monkeypatch):
    """In a 3-episode Continue family (ep1 -> ep2 -> ep3), binding only settled middle episode ep2
    must make ep3 non-convertible across card_role_meta, history same_attempt_ending, live_terminal_event,
    and /api/state works_snapshot (both live and upkeep, with supplied or omitted bindings map)."""
    from ouroboros.post_task_checkpoint import release_post_task_synthesis, reserve_post_task_synthesis
    from ouroboros.project_completion_facts import same_attempt_ending
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result, stamp_task_result_schema
    from ouroboros.task_store import patch_document
    from ouroboros.terminal_projection import live_terminal_event
    from supervisor.continuation_admission import admit_continuation, verified_work_episodes
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE

    _install_queue(tmp_path, monkeypatch)
    write_task_result(
        tmp_path,
        "tri-ep1",
        STATUS_CANCELLED,
        chat_id=1,
        project_id="",
        root_task_id="tri-ep1",
        title="Three-hop migration",
        description="Run the 3-hop migration.",
        result="interrupted",
        cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"},
        deadline_at="2099-01-01T00:00:00+00:00",
        billing_group={
            "billing_group_id": "tri-ep1",
            "billing_group_limit_usd": 20.0,
            "billing_group_limit_source": "initial_task_admission",
            "billing_group_limit_revision": "admission-1",
        },
        api_admission={"status": "accepted", "token": "adm-tri"},
        metadata={"work_kind": "owner", "client_surface": {"channel": "api_task"}},
    )
    ack2 = admit_continuation("tri-ep1", action_nonce=NONCE)
    assert ack2["ok"], ack2
    ep2_id = ack2["successor_task_id"]
    patch_document(
        tmp_path,
        ep2_id,
        lambda cur: stamp_task_result_schema({
            **cur,
            "status": STATUS_CANCELLED,
            "result": "interrupted",
            "owner_mailbox": {"read_complete": True, "rows": []},
            "cancel_origin": {"source": "snapshot_restore", "reason": "server_shutdown"},
        }),
    )
    ack3 = admit_continuation(ep2_id, action_nonce="press-0002-abcdef")
    assert ack3["ok"], ack3
    ep3_id = ack3["successor_task_id"]
    eps = verified_work_episodes(tmp_path, ep3_id)
    assert eps[0] == "tri-ep1" and set(eps) == {"tri-ep1", ep2_id, ep3_id}

    ep1 = load_task_result(tmp_path, "tri-ep1", strict=True)
    ep3 = load_task_result(tmp_path, ep3_id, strict=True)
    assert ep1 is not None and ep3 is not None
    # Before binding ep2, both ep1 and ep3 are convertible across all carriers.
    assert card_role_meta(ep1, drive_root=tmp_path)["convertible_to_project"] is True
    assert card_role_meta(ep3, drive_root=tmp_path)["convertible_to_project"] is True
    snap_unbound = works_snapshot(
        tmp_path,
        [{"activity_id": ep3_id, "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": 300.0}],
        {},
        bindings={},
    )
    assert {w["work_id"]: w["convertible_to_project"] for w in snap_unbound["works"]}["tri-ep1"] is True

    # Bind ONLY middle episode ep2 to a Project!
    proj = create_project(tmp_path, "mid-bound", name="Middle Bound", origin="owner_ui")
    bind_task_to_project(tmp_path, ep2_id, proj["id"], origin={"absent": "system"})
    mid_bindings = {
        ep2_id: {"project_id": proj["id"], "chat_id": proj["chat_id"], "project_name": proj["name"]},
    }

    # Both ep1 (via continued_by forward claim) and ep3 lose convertibility on every carrier!
    assert card_role_meta(ep1, drive_root=tmp_path)["convertible_to_project"] is False
    assert same_attempt_ending(ep1, {}, None, final=True, drive_root=tmp_path)["convertible_to_project"] is False
    assert card_role_meta(ep3, drive_root=tmp_path)["convertible_to_project"] is False
    assert same_attempt_ending(ep3, {}, None, final=True, drive_root=tmp_path)["convertible_to_project"] is False
    assert live_terminal_event(tmp_path, {"type": "chat_live", "task_id": ep3_id, "chat_id": 1}, ep3)["convertible_to_project"] is False

    held_ep3 = reserve_post_task_synthesis(tmp_path, ep3_id)
    assert held_ep3 is not None
    try:
        live_with_bindings = works_snapshot(
            tmp_path,
            [{"activity_id": ep3_id, "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": 305.0}],
            {},
            bindings=mid_bindings,
        )
        upkeep_with_bindings = works_snapshot(tmp_path, [], {}, bindings=mid_bindings)
        live_no_bindings = works_snapshot(
            tmp_path,
            [{"activity_id": ep3_id, "chat_id": 1, "kind": "managed_task", "phase": "working", "started_at": 306.0}],
            {},
        )
        upkeep_no_bindings = works_snapshot(tmp_path, [], {})
    finally:
        release_post_task_synthesis(held_ep3)

    for snap_item in (live_with_bindings, upkeep_with_bindings, live_no_bindings, upkeep_no_bindings):
        by_wid = {w["work_id"]: w for w in snap_item["works"]}
        assert "tri-ep1" in by_wid
        assert by_wid["tri-ep1"]["convertible_to_project"] is False


def test_followup_regressions_mirror_detail_only_backfill_media_and_project_room_gating(tmp_path):
    """Covers follow-up fixes:
    1) Bug #1b: _main_mirror_already_delivered suppresses duplicate Project card on detail-only receipt_absent
       while still emitting on material caveats (open_obligations).
    2) Bug #2 & #8: attach_current_outcomes backfills initiator + convertible_to_project onto historical
       terminal_root_projection carriers without stamping convertible_to_project onto media/document rows,
       and Episode-1 tasks bound via store_bindings lose convertibility even when result lacks project_id.
    3) Bug #9: works_snapshot excludes registered Project chats from is_main_room.
    4) Owner 4C: prompts/FOCUS.md and control.py destination wording carry LLM-first Main guidance without thresholds.
    """
    from pathlib import Path

    from ouroboros.gateway.work_projection import works_snapshot
    from ouroboros.project_completion_facts import apply_current_ending, attach_current_outcomes
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project
    from ouroboros.terminal_projection import _main_mirror_already_delivered
    from ouroboros.tools.control import _MESSAGE_DESTINATION_DESCRIPTION

    # 1. Bug #1b: receipt_absent is detail-only (suppress duplicate mirror), open_obligations is material (keep mirror).
    base_stored = {
        "status": "completed",
        "wake_silent": True,
        "main_message_sent_latest": True,
        "outcome_phase": "done",
        "outcome_axes": {
            "lifecycle": {"status": "completed"},
            "execution": {"status": "ok"},
            "objective": {"status": "solved", "warnings": ["receipt_absent"]},
        },
    }
    assert _main_mirror_already_delivered(base_stored, {"status": "completed"}) is True
    with_obligations = {
        **base_stored,
        "outcome_axes": {
            **base_stored["outcome_axes"],
            "review": {"acceptance_decision": {"status": "accepted", "open_obligations": ["re-verify"]}},
        },
    }
    assert _main_mirror_already_delivered(with_obligations, {"status": "completed"}) is False

    # 2a. Bug #2: attach_current_outcomes backfills initiator & convertible_to_project onto pre-fix replay_evidence rows.
    wake_result = {
        "task_id": "wake-legacy-1",
        "chat_id": 1,
        "status": "completed",
        "wake_silent": True,
        "metadata": {"initiator": "consciousness", "wake_cause": "own_clock"},
    }
    replay_carrier = {
        "task_id": "wake-legacy-1",
        "system_type": "task_summary",
        "summary_kind": "terminal_root_projection",
        "historical_terminal": {"status": "completed", "phase": "done", "quiet_effective": True},
    }
    attach_current_outcomes([replay_carrier], wake_result, tmp_path, offer=None, rooms=RoomResolver(tmp_path, strict=False))
    assert replay_carrier["initiator"] == "consciousness"
    assert replay_carrier["convertible_to_project"] is False
    assert replay_carrier["historical_terminal"]["initiator"] == "consciousness"
    assert replay_carrier["historical_terminal"]["convertible_to_project"] is False

    # 2b. Bug #8: apply_current_ending never leaks convertible_to_project/main_message_sent onto media/document bubbles.
    doc_row = {"msg_type": "document", "filename": "report.txt", "title": "Report"}
    apply_current_ending(doc_row, {"title": "Task Title", "convertible_to_project": False, "main_message_sent": True, "outcome_phase": "done"})
    assert "convertible_to_project" not in doc_row
    assert "main_message_sent" not in doc_row
    assert doc_row["title"] == "Report"

    # 2c. Bug #8: converted Episode-1 task without project_id on its result row returns convertible_to_project=False via store_bindings.
    ep1_proj = create_project(tmp_path, "ep1-converted", name="Converted", origin="owner_ui")
    ep1_res = {"task_id": "ep1-only", "chat_id": 1, "status": "completed", "title": "Check logs", "metadata": {"work_kind": "owner"}}
    assert card_role_meta(ep1_res, drive_root=tmp_path)["convertible_to_project"] is True
    bind_task_to_project(tmp_path, "ep1-only", ep1_proj["id"], origin={"absent": "system"})
    assert card_role_meta(ep1_res, drive_root=tmp_path)["convertible_to_project"] is False

    # 3. Bug #9: works_snapshot excludes registered Project chats from is_main_room even without explicit binding map.
    snap_proj = works_snapshot(
        tmp_path,
        [{"activity_id": "proj-work-1", "chat_id": ep1_proj["chat_id"], "kind": "managed_task", "phase": "working", "started_at": 400.0}],
        {"proj-work-1": {"title": "Project task"}},
        bindings={},
    )
    assert snap_proj["works"] and snap_proj["works"][0]["convertible_to_project"] is False

    # 4. Owner 4C: LLM-first Main interruption guidance in FOCUS.md and control.py destination description.
    focus_text = (Path(__file__).resolve().parents[1] / "prompts" / "FOCUS.md").read_text(encoding="utf-8")
    assert "Weigh waiting vs main_room." in focus_text
    assert "keep what you learn of the sender and place and seal closed matters. Wider reflection can wait. Acknowledging is not the result; queued is not delivered." in focus_text
    assert "routine work updates belong here" in _MESSAGE_DESTINATION_DESCRIPTION
    assert "live Main room facts" in _MESSAGE_DESTINATION_DESCRIPTION


def test_round1_review_regressions_pagerooms_collision_cross_attempt_sparse_replay_and_live_tool_origin(tmp_path):
    """Covers Round 1 review findings:
    - F3/R1-02/R1-09: PageRooms exposes .reserved/.placed/binding_chat/role_cache; unbound Project room task is NOT
      convertible while genuine colliding Telegram DM IS convertible (and Reply-to-Project is NOT) across PageRooms,
      works_snapshot, and live_terminal_event.
    - R1-03: cross-attempt main_message_sent does NOT bleed onto an unnumbered legacy receipt.
    - R1-04: remember_terminal keeps outcome_axes on sparse terminal_root_projection when material (plan_review=awaiting)
      while omitting details on clean receipt_absent wakes.
    - F1: _emit_live_log attaches ephemeral initiator_meta + schedule_name to live tool_call_started frames.
    """
    import queue
    from types import SimpleNamespace

    from ouroboros.gateway.work_projection import works_snapshot
    from ouroboros.loop_tool_execution import _emit_live_log
    from ouroboros.project_completion_facts import PageRooms, _card_role_facts, attach_current_outcomes, remember_terminal
    from ouroboros.projects_registry import create_project
    from ouroboros.terminal_projection import live_terminal_event

    proj = create_project(tmp_path, "proj-collide", name="Colliding Room", origin="owner_ui")
    pchat = int(proj["chat_id"])
    page_rooms = PageRooms(tmp_path)

    # 1. Unbound Project-room task (no project_id, no binding) -> False across PageRooms, live_terminal_event, works_snapshot.
    proj_task = {"task_id": "proj-unbound-1", "chat_id": pchat, "title": "Project task", "status": "completed"}
    assert _card_role_facts(proj_task, page_rooms, tmp_path)["convertible_to_project"] is False
    assert live_terminal_event(tmp_path, {"task_id": "proj-unbound-1", "chat_id": pchat}, proj_task)["convertible_to_project"] is False

    # 2. Genuine colliding Telegram DM on pchat -> True across PageRooms, live_terminal_event, and works_snapshot.
    tg_dm = {
        "task_id": "tg-dm-collide-1",
        "chat_id": pchat,
        "title": "Private Telegram DM",
        "status": "completed",
        "source": "skill:telegram",
        "client_message_id": f"tg:{pchat}:77",
    }
    assert _card_role_facts(tg_dm, page_rooms, tmp_path)["convertible_to_project"] is True
    assert live_terminal_event(tmp_path, {"task_id": "tg-dm-collide-1", "chat_id": pchat}, tg_dm)["convertible_to_project"] is True
    snap_dm = works_snapshot(
        tmp_path,
        [{"activity_id": "tg-dm-collide-1", "chat_id": pchat, "kind": "managed_task", "phase": "working", "started_at": 100.0}],
        {"tg-dm-collide-1": tg_dm},
        bindings={},
    )
    assert snap_dm["works"] and snap_dm["works"][0]["convertible_to_project"] is True

    # 3. Telegram Reply explicitly addressed to the Project on pchat -> False across all carriers.
    tg_proj_reply = {**tg_dm, "task_id": "tg-proj-reply-1", "reply_to": {"telegram_room_chat_id": pchat}}
    assert _card_role_facts(tg_proj_reply, page_rooms, tmp_path)["convertible_to_project"] is False
    assert live_terminal_event(tmp_path, {"task_id": "tg-proj-reply-1", "chat_id": pchat}, tg_proj_reply)["convertible_to_project"] is False

    # 4. R1-03: cross-attempt main_message_sent does not mutate an unnumbered legacy receipt or its historical_terminal.
    legacy_carrier = {
        "task_id": "retry-main-1",
        "system_type": "task_summary",
        "status": "completed",
        "historical_terminal": {"task_id": "retry-main-1", "status": "completed", "phase": "done", "ts": "2026-12-06T08:00:00Z"},
    }
    retry_result = {
        "task_id": "retry-main-1",
        "task_attempt": 2,
        "status": "completed",
        "chat_id": 1,
        "main_message_sent": True,
        "metadata": {"initiator": "consciousness", "wake_cause": "own_clock"},
    }
    attach_current_outcomes([legacy_carrier], retry_result, tmp_path, offer=None, rooms=page_rooms)
    assert "main_message_sent" not in legacy_carrier
    assert "main_message_sent" not in legacy_carrier["historical_terminal"]
    assert legacy_carrier["initiator"] == "consciousness"

    # 5. R1-04: remember_terminal preserves outcome_axes on material terminal_root_projection, omits on clean receipt_absent.
    awaiting_row = {
        "task_id": "wake-awaiting-1",
        "ts": "2026-12-06T10:00:00Z",
        "type": "task_summary",
        "summary_kind": "terminal_root_projection",
        "status": "completed",
        "outcome_phase": "done",
        "outcome_final": True,
        "outcome_authority": "canonical_task_result_after_finalization",
        "initiator": "consciousness",
        "outcome_axes": {
            "lifecycle": {"status": "completed"},
            "execution": {"status": "ok", "plan_review": "awaiting"},
            "objective": {"status": "solved"},
        },
    }
    rec_awaiting = remember_terminal({}, awaiting_row)
    assert rec_awaiting.get("historical_terminal")
    assert rec_awaiting.get("outcome_axes", {}).get("execution", {}).get("plan_review") == "awaiting"

    clean_detail_row = {
        **awaiting_row,
        "task_id": "wake-clean-detail-1",
        "outcome_axes": {
            "lifecycle": {"status": "completed"},
            "execution": {"status": "ok"},
            "objective": {"status": "solved", "warnings": ["receipt_absent"]},
        },
    }
    rec_clean = remember_terminal({}, clean_detail_row)
    assert rec_clean.get("historical_terminal")
    assert "outcome_axes" not in rec_clean

    # 6. F1: _emit_live_log attaches ephemeral place_origin / initiator / schedule_name onto live tool_call_started.
    q: queue.Queue = queue.Queue()
    tools = SimpleNamespace(
        _ctx=SimpleNamespace(
            event_queue=q,
            task_id="presence-live-9",
            task_metadata={
                "work_kind": "presence",
                "focus": {"place_id": "tg:grp", "actor": {"display_name": "Bob"}, "matched_wakes": ["reply"]},
                "presence": {"place": {"label": "Group"}, "event": {"provider": "Telegram"}},
                "schedule_name": "Hourly sweep",
            },
        )
    )
    _emit_live_log(tools, {"type": "tool_call_started", "task_id": "presence-live-9", "tool": "read_file"})
    emitted = q.get_nowait()["data"]
    assert emitted["place_origin"]["place_id"] == "tg:grp"
    assert emitted["schedule_name"] == "Hourly sweep"

    # 7. R1-08: HistoricalTerminal & ChatHistoryMessage accept populated initiator/continue_requester AND omit-clean owner receipts.
    import typing
    from ouroboros.gateway.history_contracts import ChatHistoryMessage, HistoricalTerminal
    from ouroboros.gateway.schema import validate_ingress

    populated = remember_terminal(
        {},
        {
            **clean_detail_row,
            "task_id": "wake-contract-1",
            "initiator": "consciousness",
            "continue_requester": "owner",
        },
    )
    frozen_pop = populated["historical_terminal"]
    assert frozen_pop["initiator"] == "consciousness" and frozen_pop["continue_requester"] == "owner"
    assert set(frozen_pop) <= set(typing.get_type_hints(HistoricalTerminal))
    pop_msg = {**populated, "ts": clean_detail_row["ts"], "role": "system", "text": "", "is_progress": False, "system_type": "task_summary", "task_id": "wake-contract-1"}
    assert set(pop_msg) <= set(typing.get_type_hints(ChatHistoryMessage))
    assert not validate_ingress(pop_msg, ChatHistoryMessage)

    owner_plain = remember_terminal(
        {},
        {
            "task_id": "owner-contract-1",
            "ts": "2026-12-06T10:05:00Z",
            "type": "task_summary",
            "summary_kind": "terminal_root_projection",
            "status": "completed",
            "outcome_phase": "done",
            "outcome_final": True,
            "outcome_authority": "canonical_task_result_after_finalization",
        },
    )
    frozen_owner = owner_plain["historical_terminal"]
    assert "initiator" not in frozen_owner and "continue_requester" not in frozen_owner
    assert set(frozen_owner) <= set(typing.get_type_hints(HistoricalTerminal))
    owner_msg = {**owner_plain, "ts": "2026-12-06T10:05:00Z", "role": "system", "text": "", "is_progress": False, "system_type": "task_summary", "task_id": "owner-contract-1"}
    assert set(owner_msg) <= set(typing.get_type_hints(ChatHistoryMessage))
    assert not validate_ingress(owner_msg, ChatHistoryMessage)


def test_round2_review_regressions_sparse_override_live_narration_queue_dm_timeout_retry_and_reserved_cache(tmp_path, monkeypatch):
    """Covers Round 2 review findings (Astra R2-02/03/04/05/08 + Neon R2-F2/F3):
    - R2-03: _project_row persists structured review_overrides on canonical root publications, remember_terminal &
      recorded_ending_details preserve review_overrides AND legacy completion_notice.review_gate on sparse replay,
      and replay_evidence_rows never drops the override receipt.
    - R2-02: first live narration carries live-only convertible_to_project & schedule_name matching server truth for
      ordinary owner / independently declared consciousness work / named schedule, while writing ZERO convertible_to_project
      bytes onto durable progress disk rows.
    - R2-04: _chat_activities_snapshot -> works_snapshot preserves Telegram DM transport proof before task-result write.
    - R2-05: live_terminal_event respects logical root_task_id binding on a top-level hard-timeout retry.
    - R2-08: PageRooms.reserved_chats caches reserved chat IDs once across multiple external-room role calls.
    """
    import typing
    from functools import partial
    from types import SimpleNamespace

    from ouroboros import dialogue_store as ds
    from ouroboros.agent import OuroborosAgent
    from ouroboros.gateway.history_contracts import ChatHistoryMessage
    from ouroboros.gateway.history_paging import replay_evidence_rows
    from ouroboros.gateway.schema import validate_ingress
    from ouroboros.gateway.state import _chat_activities_snapshot
    from ouroboros.gateway.work_projection import works_snapshot
    from ouroboros.project_completion_facts import PageRooms, _card_role_facts, recorded_ending_details, remember_terminal
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.terminal_projection import _project_row, live_terminal_event
    from supervisor import events_chat_delivery, message_bus
    from tests._store_shared import seed_result
    from tests.test_progress_narration_voice import _agent

    # 1. R2-03: sparse replay preserves structured review_overrides (new) AND legacy completion_notice.review_gate (old).
    override_stored = {
        "task_id": "wake-ov-1",
        "status": "completed",
        "chat_id": 1,
        "outcome_phase": "done",
        "wake_silent": True,
        "wake_summary": "Checked override",
        "metadata": {"initiator": "consciousness", "wake_cause": "own_clock"},
        "review_overrides": {
            "count": 1,
            "latest": {"at": "2026-12-06T11:00:00Z", "reason": "critical_findings", "task_id": "wake-ov-1"},
        },
        "outcome_axes": {
            "lifecycle": {"status": "completed"},
            "execution": {"status": "ok"},
            "objective": {"status": "solved"},
        },
    }
    projected = _project_row("wake-ov-1", override_stored, {}, {"chat_id": 1})
    assert projected["review_overrides"]["count"] == 1
    assert projected["completion_notice"]["review_gate"].startswith("Review: FAIL or no verdict")

    rec_new = remember_terminal({}, projected)
    assert rec_new["review_overrides"]["count"] == 1
    assert rec_new["completion_notice"]["review_gate"].startswith("Review: FAIL or no verdict")
    assert "review_overrides" in recorded_ending_details(rec_new)
    new_msg = {**rec_new, "ts": projected["ts"], "role": "system", "text": "", "is_progress": False, "system_type": "task_summary", "task_id": "wake-ov-1"}
    assert set(new_msg) <= set(typing.get_type_hints(ChatHistoryMessage))
    assert not validate_ingress(new_msg, ChatHistoryMessage)

    # Legacy pre-fix disk row without top-level review_overrides, carrying only completion_notice.review_gate:
    legacy_projected = {k: v for k, v in projected.items() if k != "review_overrides"}
    rec_legacy = remember_terminal({}, legacy_projected)
    assert rec_legacy["completion_notice"]["review_gate"].startswith("Review: FAIL or no verdict")
    # replay_evidence_rows must NOT drop the receipt when a visible row lacks the override gate!
    visible_stub = {"task_id": "wake-ov-1", "history_id": "vis-1", "historical_terminal": rec_new["historical_terminal"]}
    ev_row = {**rec_new, "task_id": "wake-ov-1", "history_id": "ev-1"}
    assert replay_evidence_rows([visible_stub], [ev_row]) == [ev_row]

    # 2. R2-02: first live narration parity (ordinary owner / own_declared consciousness / named schedule) + 0 disk bytes.
    transmissions: list[dict] = []
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = transmissions.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda *a, **k: None)
    monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *a, **k: 0)

    cases = [
        ("live-owner", {"work_kind": "owner"}, True),
        ("live-owned", {"work_kind": "consciousness", "initiator": "consciousness", "own_declared": True}, True),
        ("live-schedule", {"work_kind": "owner", "source": "scheduled_task", "schedule_name": "Evening sweep", "schedule_occurrence": {"id": "occ"}}, False),
    ]
    for tid, meta, expected_conv in cases:
        ag, events = _agent()
        ag._current_task_metadata = meta
        ag._bind_task_progress = partial(OuroborosAgent._bind_task_progress, ag)
        ag._emit_progress = partial(OuroborosAgent._emit_progress, ag)
        task = {"id": tid, "chat_id": 1, "title": "Inspect status", "metadata": meta}
        cb = OuroborosAgent._bind_task_progress_for_task(ag, task)
        cb("Checking " + tid, narration=True)
        evt = events.get_nowait()
        delivery = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={tid: {"task": task}}, send_with_budget=message_bus.send_with_budget, append_jsonl=lambda *_: None)
        events_chat_delivery._handle_send_message(evt, delivery)
        wire = transmissions[-1]
        assert wire["convertible_to_project"] is expected_conv, (tid, wire)
        if tid == "live-schedule":
            assert wire.get("schedule_name") == "Evening sweep"
    # Verify durable progress rows on disk contain ZERO mutable convertible_to_project!
    with ds.transaction(tmp_path, write=False) as conn:
        for (body_raw,) in conn.execute("SELECT body FROM dialogue WHERE stream='progress'").fetchall():
            assert "convertible_to_project" not in ds.decode(body_raw)

    # 3. R2-04: queue census before task-result persistence keeps colliding Telegram DM convertible=True, Project/Reply=False.
    proj = create_project(tmp_path, "r2-collide", name="Reserved R2", origin="owner_ui")
    pchat = int(proj["chat_id"])
    q_rows = [
        {"id": "q-owner-dm", "chat_id": pchat, "title": "Named DM", "type": "task", "metadata": {"work_kind": "owner", "source": "skill:telegram", "client_message_id": f"tg:{pchat}:1"}},
        {"id": "q-reply-proj", "chat_id": pchat, "title": "Named Reply", "type": "task", "metadata": {"work_kind": "owner", "source": "skill:telegram", "client_message_id": f"tg:{pchat}:2", "reply_to": {"telegram_room_chat_id": pchat}}},
        {"id": "q-native-proj", "chat_id": pchat, "title": "Named Proj", "type": "task", "metadata": {"work_kind": "owner"}},
        {"id": "q-other-dm", "chat_id": 555555, "title": "Named Other DM", "type": "task", "metadata": {"work_kind": "owner", "source": "skill:telegram", "client_message_id": "tg:555555:3"}},
    ]
    raw_q: dict = {}
    owners_q: list = []
    _chat_activities_snapshot(tmp_path, {}, [], q_rows, {}, [], [], {"complete": True}, owners_q, False, work_facts=raw_q)
    snap_q = works_snapshot(tmp_path, owners_q, raw_q, bindings={})
    conv_q = {w["episode"]["task_id"]: w["convertible_to_project"] for w in snap_q["works"]}
    assert conv_q == {"q-owner-dm": True, "q-reply-proj": False, "q-native-proj": False, "q-other-dm": True}, conv_q

    # 4. R2-05: hard-timeout retry bound only at logical root_task_id -> False in both history AND live_terminal_event.
    orig_tid, retry_tid = "r2-orig-to", "r2-retry-to"
    orig_row = {"id": orig_tid, "task_id": orig_tid, "chat_id": 1, "title": "Timed work", "status": "completed", "superseded_by": retry_tid}
    retry_row = {"id": retry_tid, "task_id": retry_tid, "root_task_id": orig_tid, "original_task_id": orig_tid, "timeout_retry_from": orig_tid, "delegation_role": "root", "chat_id": 1, "status": "completed", "title": "Timed work"}
    seed_result(tmp_path, orig_tid, orig_row)
    seed_result(tmp_path, retry_tid, retry_row)
    assert live_terminal_event(tmp_path, {"task_id": retry_tid, "chat_id": 1}, retry_row)["convertible_to_project"] is True
    bind_task_to_project(tmp_path, orig_tid, proj["id"], origin={"absent": "system"})
    assert _card_role_facts(retry_row, PageRooms(tmp_path), tmp_path)["convertible_to_project"] is False
    assert live_terminal_event(tmp_path, {"task_id": retry_tid, "chat_id": 1}, retry_row)["convertible_to_project"] is False

    # 5. R2-08: PageRooms.reserved_chats is cached once (no repeated registry dict iteration per external task).
    pr = PageRooms(tmp_path)
    chats1 = pr.reserved_chats
    chats2 = pr.reserved_chats
    assert chats1 is chats2 and pchat in chats1


def test_copied_root_receipt_reads_its_attempts_current_ending_not_its_frozen_sending():
    """#5042 lets a material root receipt copy its publication's axes for sparse pages. Where the stored result of that
    attempt is read, the copy states the current ending as its carrier does: the confirmed sending replaces the frozen
    `not confirmed`, and an admitted Continue offer names the successor (the earlier episode's link). Another attempt's
    receipt, a still-finalizing truth and a receipt without copied details keep what they recorded."""
    from ouroboros.project_completion_facts import remember_terminal, restate_copied_endings

    published = {
        "task_id": "finish-fail", "ts": "2026-12-07T20:20:41Z", "type": "task_summary",
        "summary_kind": "terminal_root_projection", "status": "completed", "outcome_phase": "warn",
        "outcome_final": True, "outcome_authority": "canonical_task_result_after_finalization", "task_attempt": 2,
        "review_overrides": {"count": 1},
        "outcome_axes": {"lifecycle": {"status": "completed"}, "execution": {"status": "ok"},
                         "objective": {"status": "pass", "reason": "author_finish",
                                       "warnings": ["answer_delivery_unconfirmed"],
                                       "warning": "answer_delivery_unconfirmed"}},
    }

    def receipt(row):
        return {"text": "", "role": "system", "is_progress": False, "system_type": "task_summary",
                "summary_kind": row["summary_kind"], "task_id": row["task_id"], "ts": row["ts"],
                **remember_terminal({}, row)}

    offer = {"state": "admitted", "successor_task_id": "later-episode", "eligible": False}
    truth = {"outcome_final": True, "outcome_phase": "warn", "continuation_offer": offer,
             "outcome_axes": {"lifecycle": {"status": "completed"}, "execution": {"status": "ok"},
                              "objective": {"status": "pass", "reason": "author_finish",
                                            "warnings": ["answer_sent"], "warning": "answer_sent"}}}
    same, other = receipt(published), receipt({**published, "task_attempt": 1})
    clean = {key: value for key, value in published.items() if key != "review_overrides"}
    bare = receipt({**clean, "outcome_phase": "done", "outcome_axes": {  # R1-04's clean shape: nothing material copied
        "lifecycle": {"status": "completed"}, "execution": {"status": "ok"},
        "objective": {"status": "solved", "warnings": ["receipt_absent"]}}})
    assert same["outcome_axes"]["objective"]["warnings"] == ["answer_delivery_unconfirmed"]  # the frozen copy
    assert "outcome_axes" not in bare
    frozen_other = {**other, "outcome_axes": dict(other["outcome_axes"])}

    assert restate_copied_endings([same, other, bare], {"task_id": "finish-fail", "task_attempt": 2}, truth) is truth
    assert same["outcome_axes"]["objective"]["warnings"] == ["answer_sent"]
    assert same["continuation_offer"] == offer and same["historical_terminal"]["phase"] == "warn"
    assert other == frozen_other and "continuation_offer" not in other
    assert "outcome_axes" not in bare and "continuation_offer" not in bare

    pending = receipt(published)
    restate_copied_endings([pending], {"task_id": "finish-fail", "task_attempt": 2}, {**truth, "outcome_final": False})
    assert pending["outcome_axes"]["objective"]["warnings"] == ["answer_delivery_unconfirmed"]
    assert "continuation_offer" not in pending
