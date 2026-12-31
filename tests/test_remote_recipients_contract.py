"""V2 contract tests for remote recipient consent across start, switches, work cards, places and send."""
from __future__ import annotations

import types
import pytest

from ouroboros import owner_model, places as places_mod, projects_registry as projects, remote_recipients as recipients, route_choice
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.usage_accounting import UsageScope, usage_scope
from tests._bindings import save_bindings
from tests.test_remote_recipients import (  # noqa: F401
    CIRRUS, ENGINE, HERE, OTHER, STORE_AGAIN, THERE, THERE_TOO, _admitted, _answer, _grant, _settings, _target, _who,
    _write, save_owner,
    composer as composer, isolated_runtime as isolated_runtime,  # explicit re-export of the real fixtures
)


def _place(root, works: dict) -> None:
    """Put each work in its room, replacing the whole map: these works move between rooms, which the host's writer
    (``projects_registry.bind_task_to_project``) refuses (a binding is immutable). Each row is what that writer stores,
    the room and its registered address; the room rule's strict reader finds a held row without one unavailable."""
    save_bindings(root, {"bindings": {
        task_id: {"project_id": pid, "project_chat_id": projects.get_reserved_project(root, pid, strict=True)["chat_id"]}
        for task_id, pid in works.items()}})


def test_historical_grant_blocks_new_work_while_started_work_continues_on_same_recipient_only(isolated_runtime):
    _write(_settings(THERE, grants=[_grant("main")]))
    started = {"id": "started-1", "metadata": {}}
    route_choice.capture_lead(started, isolated_runtime)
    assert started["metadata"][recipients.STARTED_KEY] == {**_who(), "purpose": "work", "scope": "main", "task_id": "started-1",
                                                         "room": ""}
    # A missing or mismatched room row never stamps Main's confirmation onto a room task.
    missing_room = {"id": "room-missing-1", "project_id": "ghost", "metadata": {}}
    route_choice.capture_lead(missing_room, isolated_runtime, project=None, admitted=True)
    assert recipients.STARTED_KEY not in missing_room["metadata"]
    wrong_room = {"id": "room-wrong-1", "project_id": "ghost", "metadata": {}}
    route_choice.capture_lead(wrong_room, isolated_runtime, project={"project_id": "other", recipients.ROOM_KEY: [_who()]}, admitted=True)
    assert recipients.STARTED_KEY not in wrong_room["metadata"]
    write_task_result(isolated_runtime, "stolen-1", "running", metadata=dict(started["metadata"]))
    write_task_result(isolated_runtime, "room-missing-1", "running", project_id="ghost", metadata={"lead": {"source": "room", "model": THERE, "use_local": False}})
    # Absent record never infers scope from category; missing room row never borrows Main.
    for tid, cat in (("unrecorded-main", "task"), ("unrecorded-empty", ""), ("unrecorded-cons", "consciousness"), ("room-missing-1", "task")):
        with usage_scope(UsageScope(drive_root=isolated_runtime, task_id=tid, root_task_id=tid, category=cat)):
            assert not _admitted(THERE, "lead")
    write_task_result(isolated_runtime, "started-1", "running", metadata=started["metadata"])
    write_task_result(isolated_runtime, "old-no-fact", "running", metadata={"lead": {"source": "main"}})
    write_task_result(isolated_runtime, "retry-of-1", "running", original_task_id="started-1", root_task_id="started-1", metadata={"lead": {"source": "main"}})

    _write(_settings(HERE, grants=[_grant("main")]))  # Main moved away; historical grant remains
    for tid, model, role, ok in (
        ("started-1", THERE, "main", True),
        ("started-1", THERE_TOO, "lead", True),
        ("started-1", CIRRUS, "lead", False),
        ("fresh-2", THERE, "main", False),
        ("fresh-2", THERE, "lead", False),
        ("old-no-fact", THERE, "main", False),
        ("old-no-fact", THERE, "lead", False),
        ("retry-of-1", THERE, "main", False),
        ("retry-of-1", THERE, "lead", False),
        ("stolen-1", THERE, "main", False),
        ("stolen-1", THERE, "lead", False),
    ):
        with usage_scope(UsageScope(drive_root=isolated_runtime, task_id=tid, root_task_id=tid)):
            assert _admitted(model, role) is ok, (tid, model, role)
    # Fallback waiter.task with missing id never matches another task_id.
    idless_waiter = types.SimpleNamespace(task={"metadata": dict(started["metadata"])})
    with usage_scope(UsageScope(drive_root=isolated_runtime, task_id="other-1", root_task_id="other-1")):
        assert not _admitted(THERE, "main", waiter=idless_waiter)
    with usage_scope(UsageScope(drive_root=isolated_runtime, task_id="started-1", root_task_id="started-1")):
        assert not _admitted(THERE, "main", in_check=True)

    # Disabling the engine blocks even the started work immediately.
    _write(_settings(HERE, enabled=False, grants=[_grant("main")]))
    with usage_scope(UsageScope(drive_root=isolated_runtime, task_id="started-1", root_task_id="started-1")):
        assert not _admitted(THERE, "main")


def test_work_card_return_wait_keep_and_apply_current(isolated_runtime, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway import task_model
    from supervisor import queue as q

    save_owner(_settings())
    task_id = "card-1"
    write_task_result(isolated_runtime, task_id, "running", metadata={
        "lead": {"source": "owner", "model": THERE, "use_local": False, "recipient": {**_who(), "purpose": "work"}},
        recipients.STARTED_KEY: {**_who(), "purpose": "work", "scope": "main", "task_id": task_id},
    })
    live_task = {"id": task_id, "budget_drive_root": isolated_runtime, "metadata": load_task_result(isolated_runtime, task_id)["metadata"]}
    monkeypatch.setattr(q, "RUNNING", {task_id: {"task": live_task, "lead": {"basis": "fallback", "model": CIRRUS, "use_local": False}}})
    monkeypatch.setattr(q, "PENDING", [])
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **_kw: True)

    # Return preserves verified owner-card recipient on the same physical engine.
    _res, _cur, _dup = owner_model.admit(task_id, {"request_id": "ret-1", "action": "return"})
    saved = load_task_result(isolated_runtime, task_id)
    assert saved["metadata"]["lead"]["recipient"] == {**_who(), "purpose": "work"}
    assert (saved["metadata"]["lead"]["model"], saved["metadata"]["lead"]["use_local"]) == (THERE, False)  # its own model

    # A receipt for Safety's checks, or beside a model of This Mac's lane, confirms no work there: neither on the card
    # act nor in a lead already saved.
    assert recipients.verify_work_recipient({**_who(), "purpose": "safety"}, THERE) is None
    assert recipients.verify_work_recipient({**_who(), "purpose": "work"}, THERE, use_local=True) is None
    for local, purpose in ((False, "safety"), (True, "work")):
        held = {"source": "owner", "model": THERE, "use_local": local, "recipient": {**_who(), "purpose": purpose}}
        assert recipients.kept_consents(held, None, held) == ({}, False)

    # Unreadable settings on return refuses and creates no authorizing fact (scoped context keeps isolated_runtime).
    with monkeypatch.context() as mp:
        mp.setattr(route_choice, "route_settings_view", lambda: None)
        with pytest.raises(RuntimeError):
            owner_model.admit(task_id, {"request_id": "ret-unreadable", "action": "return"})

    # Keep on an unconfirmed remote fallback asks 409, then saves recipient when confirmed.
    app = Starlette(routes=[Route("/api/tasks/{task_id}/model", task_model.api_task_model, methods=["POST"])])
    app.state.drive_root = isolated_runtime
    client = TestClient(app)
    monkeypatch.setattr("ouroboros.owner_mailbox.write_owner_message", lambda *_a, **_kw: True)
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *_a, **_kw: None)
    asked = client.post(f"/api/tasks/{task_id}/model", json={"request_id": "keep-1", "action": "keep"})
    assert asked.status_code == 409 and asked.json()["reason_code"] == recipients.UNCONFIRMED
    fp = asked.json()["recipients"]["fingerprint"]
    kept = client.post(f"/api/tasks/{task_id}/model", json={"request_id": "keep-1", "action": "keep", recipients.CONFIRMATION_FIELD: {"fingerprint": fp}})
    assert kept.status_code == 200, kept.text
    after_keep = load_task_result(isolated_runtime, task_id)
    assert after_keep["metadata"]["lead"]["recipient"] == {**_who(source="cirrus"), "purpose": "work"}
    assert recipients.STARTED_KEY not in after_keep["metadata"]

    # apply_current preserves lead.recipient and clears stale waiter.recipients on changed_primary.
    waiter = types.SimpleNamespace(overrides={"lead": {"model": THERE}}, recipients={"lead": {**_who(), "purpose": "work"}})
    ctx = types.SimpleNamespace(drive_root=isolated_runtime, budget_drive_root=isolated_runtime, task_id=task_id,
                                task_metadata={}, model_wait_context=waiter, active_model=HERE)
    assert owner_model.apply_current(ctx)
    assert ctx.task_metadata["lead"]["recipient"] == {**_who(source="cirrus"), "purpose": "work"}
    assert "lead" not in waiter.recipients


def test_tactical_switch_checks_waiter_override_and_refuses_before_mutating_ctx(isolated_runtime, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.control_runtime import _switch_model

    save_owner(_settings())
    monkeypatch.setattr(LLMClient, "available_models", lambda self: [HERE, THERE, THERE_TOO, CIRRUS, "claudexor@off::nimbus=n1"])
    started = {"id": "tac-1", "metadata": {}}
    _write(_settings(THERE, grants=[_grant("main")]))
    route_choice.capture_lead(started, isolated_runtime)
    write_task_result(isolated_runtime, "tac-1", "running", metadata=started["metadata"])
    _write(_settings(HERE, grants=[_grant("main")]))  # Main moved away

    waiter = types.SimpleNamespace(overrides={"main": {"model": CIRRUS, "use_local": False}}, recipients={})
    ctx = types.SimpleNamespace(
        drive_root=isolated_runtime, budget_drive_root=isolated_runtime, task_id="tac-1",
        task_metadata=dict(started["metadata"]), primary_route={"model": HERE, "use_local": False, "role": "main"},
        model_wait_context=waiter, active_model=HERE, active_model_override=None, active_effort_override=None,
    )
    refused = _switch_model(ctx, primary="return", effort="high")
    assert "confirmation" in refused.lower() and ctx.active_model_override is None and ctx.active_effort_override is None

    # Confirmed wait-card override for CIRRUS succeeds.
    waiter.recipients["main"] = {**_who(source="cirrus"), "purpose": "work"}
    ok = _switch_model(ctx, primary="return")
    assert ok.startswith("OK:") and ctx.active_model_override == CIRRUS

    # The ordinary switch judges the role Return does (this turn's primary's, main): the wait card's consent for that
    # role admits CIRRUS for both alike and the started recipient (THERE_TOO) holds; without that consent neither goes.
    ctx.active_model_override = None
    assert _switch_model(ctx, model=THERE_TOO).startswith("OK:")
    ctx.active_model_override = None
    assert _switch_model(ctx, model=CIRRUS).startswith("OK:") and ctx.active_model_override == CIRRUS
    waiter.recipients.pop("main")
    ctx.active_model_override = None
    assert "confirmation" in _switch_model(ctx, model=CIRRUS).lower() and ctx.active_model_override is None
    assert "confirmation" in _switch_model(ctx, primary="return").lower() and ctx.active_model_override is None
    assert "unavailable" in _switch_model(ctx, model="claudexor@off::nimbus=n1").lower() and ctx.active_model_override is None
    assert _switch_model(ctx, model=HERE).startswith("OK:")  # normal local/API model stays allowed

    # Placed API subagent preserves tactical return to its own placed route while refusing unconfirmed targets.
    actor = {"selected_subagent_id": "spruce", "route": {"kind": "api_model", "target_id": THERE}, "placement": {"engine": ENGINE, "by": "agent"}}
    sub_waiter = types.SimpleNamespace(overrides={}, recipients={}, task={"id": "sub-1", "configured_subagent": actor})
    sub_ctx = types.SimpleNamespace(
        drive_root=isolated_runtime, budget_drive_root=isolated_runtime, task_id="sub-1",
        task_metadata={"configured_subagent": actor}, primary_route={"model": THERE, "use_local": False, "role": "subagent:spruce"},
        model_wait_context=sub_waiter, active_model=HERE, active_model_override=None, active_effort_override=None,
    )
    assert _switch_model(sub_ctx, primary="return").startswith("OK:") and sub_ctx.active_model_override == THERE
    sub_ctx.active_model_override = None
    assert "confirmation" in _switch_model(sub_ctx, model=CIRRUS).lower() and sub_ctx.active_model_override is None
    sub_waiter.overrides["subagent:spruce"] = {"model": CIRRUS, "use_local": False}
    assert "confirmation" in _switch_model(sub_ctx, primary="return").lower() and sub_ctx.active_model_override is None


def test_unavailable_remote_engine_refused_in_room_work_and_start_choice(composer):
    from ouroboros.composer_cognition import update_project_model_choice
    from ouroboros.tools.control_models import start_choice

    root, _client = composer
    off_model = "claudexor@off::nimbus=n1"
    with pytest.raises(recipients.RecipientsUnconfirmed):
        update_project_model_choice(root, "garden", {"kind": "model", "model": off_model, "use_local": False})
    with pytest.raises(recipients.RecipientsUnconfirmed):
        recipients.judge_work_switch("lead", off_model, False, root=root, task_id="t-1")
    assert "unavailable" in recipients.work_choice_refusal(root, "t-1", off_model, False).lower()

    ctx = types.SimpleNamespace(drive_root=root, budget_drive_root=root, task_metadata={}, task_contract={})
    basis = {"source": "owner_words", "cited": "use it"}
    with pytest.raises(ValueError, match="unavailable"):
        start_choice(ctx, off_model, basis, "")
    # Historical main grant without current route is refused at start_choice; approved room consent succeeds.
    _write(_settings(HERE, grants=[_grant("main")]))
    with pytest.raises(ValueError):
        start_choice(ctx, THERE, basis, "")
    from ouroboros.composer_cognition import _update_room
    _update_room(root, "garden", lambda row: row.update({recipients.ROOM_KEY: [_who()]}))
    lead, _note = start_choice(ctx, THERE, basis, "garden")
    assert lead["lead"]["model"] == THERE
    local_lead, _ = start_choice(ctx, HERE, basis, "")
    assert local_lead["lead"]["model"] == HERE


def test_a_places_start_is_judged_on_the_model_its_project_will_run_it_on(isolated_runtime):
    """A messenger's start names no model: consent is asked of the route the work takes, its Project's own model (behind
    the routing rules, the ordinary one), else Main's. Where only the Project's server engine is not confirmed for it, a
    new Project's among them, the work runs on Main and its receipt says so; nothing is refused that Main may take."""
    from ouroboros.composer_cognition import _update_room
    from ouroboros.tools.control_models import start_choice

    root = isolated_runtime
    _write(_settings())
    for pid, name in (("garden", "Garden Room"), ("atlas", "Atlas Room")):
        projects.create_project(root, pid, name=name, origin="owner_ui")
    ctx = types.SimpleNamespace(drive_root=root, budget_drive_root=root, task_metadata={}, task_contract={})

    def start(project_id):
        return start_choice(ctx, "", None, project_id, presence_carrier=True)

    assert start("") == start("atlas") == start("not-registered-yet") == ({}, "")  # local routes ask nothing
    _update_room(root, "garden", lambda row: row.update(
        {"model_choice": {"kind": "model", "model": THERE, "use_local": False}, recipients.ROOM_KEY: [_who()]}))
    server = {"kind": "model", "model": THERE, "use_local": False}
    for choice in (server, {"kind": "rules", "fallback": server}):
        _update_room(root, "garden", lambda row: row.update({"model_choice": choice}))
        carried, said = start("garden")  # the room is confirmed, the place's talk is not
        assert carried == {"lead": {"source": "main"}} and "for work from a messenger: this work runs on Main" in said
    _write({**_settings(), "OUROBOROS_MAIN_CHAT_MODEL": THERE})  # a new room copies it and holds no consent yet
    assert start("not-registered-yet")[0] == {"lead": {"source": "main"}}
    _write(_settings(THERE))
    assert route_choice.following_route("main") == (THERE, False)
    with pytest.raises(ValueError, match="not confirmed for it"):  # Main's engine is not confirmed for it either
        start("garden")
    _write(_settings(THERE, grants=[_grant("main"), _grant("consciousness")]))
    assert start("garden") == ({}, "")
    assert start("atlas") == ({}, ""), "a Project on its own local model asks nothing of the server Main moved to"


def test_a_start_stamp_speaks_for_its_work_only_in_the_room_it_started_in(isolated_runtime):
    from ouroboros.composer_cognition import _update_room

    _write(_settings(THERE, grants=[_grant("main")]))
    for pid, name in (("garden", "Garden Room"), ("atlas", "Atlas Room")):
        projects.create_project(isolated_runtime, pid, name=name, origin="owner_ui")
    _update_room(isolated_runtime, "garden", lambda row: row.update({recipients.ROOM_KEY: [_who()]}))
    started = {"id": "moved-1", "metadata": {}}
    route_choice.capture_lead(started, isolated_runtime)
    assert started["metadata"][recipients.STARTED_KEY] == {**_who(), "purpose": "work", "scope": "main", "task_id": "moved-1",
                                                         "room": ""}
    write_task_result(isolated_runtime, "moved-1", "running", metadata=started["metadata"])
    _write(_settings(HERE, grants=[_grant("main")]))  # Main moved away: only its stamp speaks for this work now

    def admitted(model=THERE, role="lead"):
        with usage_scope(UsageScope(drive_root=isolated_runtime, task_id="moved-1", root_task_id="moved-1")):
            return _admitted(model, role)

    assert admitted() and admitted(role="main"), "restarted in the room it started in (Main), its stamp holds"
    _place(isolated_runtime, {"moved-1": "atlas"})
    assert not admitted() and not admitted(role="main"), "moved where nothing was confirmed: none of its data goes"
    _place(isolated_runtime, {"moved-1": "garden"})
    assert admitted() and not admitted(CIRRUS), "there the new room's own consent decides, recipient by recipient"
    room = {recipients.ROOM_KEY: [_who()]}
    assert recipients.started_recipient(THERE, False, room=room, task_id="t-room", project_id="garden") == {
        **_who(), "purpose": "work", "scope": "room", "task_id": "t-room", "room": "garden"}
    assert recipients.started_recipient(THERE, False, room=room, task_id="t-room") is None, "a room unnamed: no stamp"


def test_a_main_root_moved_into_a_room_keeps_mains_grant_only_where_that_room_follows_main(isolated_runtime):
    from ouroboros.composer_cognition import _update_room, update_project_model_choice

    _write(_settings(THERE, grants=[_grant("main"), _grant("light")]))
    for pid in ("follows-main", "own-model", "confirmed-room"):
        projects.create_project(isolated_runtime, pid, name=pid.replace("-", " ").title(), origin="owner_ui")
    update_project_model_choice(isolated_runtime, "follows-main", {"kind": "main"})  # set to follow it: Main's grant is asked of it
    _update_room(isolated_runtime, "own-model", lambda row: row.update(
        {"model_choice": {"kind": "model", "model": HERE, "use_local": False}}))
    _update_room(isolated_runtime, "confirmed-room", lambda row: row.update(
        {"model_choice": {"kind": "model", "model": THERE, "use_local": False}, recipients.ROOM_KEY: [_who()]}))
    started = {"id": "root-1", "metadata": {}}
    route_choice.capture_lead(started, isolated_runtime)
    write_task_result(isolated_runtime, "root-1", "running", metadata=started["metadata"])

    def admitted(role="main", **kwargs):
        with usage_scope(UsageScope(drive_root=isolated_runtime, task_id="root-1", root_task_id="root-1")):
            return _admitted(THERE, role, **kwargs)

    for room, ok in ((None, True), ("follows-main", True), ("own-model", False), ("confirmed-room", True)):
        if room:
            _place(isolated_runtime, {"root-1": room})
        assert admitted() is ok, room
        assert admitted("reviewer:main") and admitted("light"), "a review on Main's model and Light keep their own scope"
    _place(isolated_runtime, {"root-1": "own-model"})
    waiter = types.SimpleNamespace(overrides={"main": {"model": THERE}}, recipients={"main": {**_who(), "purpose": "work"}})
    assert not admitted() and admitted(waiter=waiter), "where the room confirmed nothing, only this work's card consent"


def test_a_room_works_start_stamp_holds_there_after_the_room_picks_its_own_model(isolated_runtime, monkeypatch):
    from ouroboros.composer_cognition import _update_room, update_project_model_choice

    _write(_settings(THERE, grants=[_grant("main")]))
    for pid in ("garden", "atlas"):
        projects.create_project(isolated_runtime, pid, name=pid.title(), origin="owner_ui")
        update_project_model_choice(isolated_runtime, pid, {"kind": "main"})
    started = {"id": "room-1", "project_id": "garden", "metadata": {}}
    garden = projects.get_reserved_project(isolated_runtime, "garden", strict=True)
    route_choice.capture_lead(started, isolated_runtime, project=garden, admitted=True)  # the room follows Main now
    assert started["metadata"][recipients.STARTED_KEY] == {**_who(), "purpose": "work", "scope": "main", "task_id": "room-1",
                                                         "room": "garden"}
    write_task_result(isolated_runtime, "room-1", "running", metadata=started["metadata"])
    write_task_result(isolated_runtime, "room-0", "running", metadata={  # an earlier stamp: it names no room
        recipients.STARTED_KEY: {**_who(), "purpose": "work", "scope": "main", "task_id": "room-0"}})
    _place(isolated_runtime, {"room-1": "garden", "room-0": "garden"})
    for pid in ("garden", "atlas"):  # then each room picks its own model, confirming nothing on this engine
        _update_room(isolated_runtime, pid, lambda row: row.update(
            {"model_choice": {"kind": "model", "model": HERE, "use_local": False}}))

    def admitted(tid="room-1", role="main", **kwargs):
        with usage_scope(UsageScope(drive_root=isolated_runtime, task_id=tid, root_task_id=tid)):
            return _admitted(THERE, role, **kwargs)

    assert admitted(), "resumed in the room it started in, its own start stamp still speaks for it there"
    assert admitted(role="reviewer:main"), "a review on Main's model keeps Main's grant"
    assert not admitted("room-0"), "a stamp naming no room confers nothing"
    _place(isolated_runtime, {"room-1": "atlas"})
    waiter = types.SimpleNamespace(overrides={"main": {"model": THERE}}, recipients={"main": {**_who(), "purpose": "work"}})
    assert not admitted() and admitted(waiter=waiter), "moved to another room: only this work's own card consent"
    _place(isolated_runtime, {"room-1": "garden"})
    _write(_settings(HERE, grants=[_grant("main")]))  # Main moved away: whatever it does, the stamp speaks here
    assert admitted(), "back in its room, its stamp holds"
    closed = {**projects.get_reserved_project(isolated_runtime, "garden", strict=True), "lifecycle": "archived"}
    with monkeypatch.context() as mp:
        mp.setattr(projects, "get_reserved_project", lambda *_a, **_kw: closed)
        assert not admitted(), "a closed room is no room: its bare id confers nothing"
    _write(_settings(HERE, enabled=False, grants=[_grant("main")]))
    assert not admitted(), "nothing goes to a switched-off engine"


from tests.test_place_focus import focus as focus  # noqa: E402, F401


def test_places_circles_reject_literal_remote_and_align_alias_wake_with_send(isolated_runtime, focus):
    from dataclasses import replace
    from ouroboros.place_projection import place_view
    from ouroboros.presence_context import focus_metadata
    from ouroboros.presence_events import PresenceTurnError

    root, place, admission, event = focus
    base_adm = replace(admission, allowance={"status": "available", "remaining_usd": 2})
    with pytest.raises(places_mod.PlaceError) as lit_place:
        places_mod.edit_place(root, place.place_id, "set_model", author="owner", model=THERE)
    assert lit_place.value.code == "place_remote_model_unsupported"
    with pytest.raises(places_mod.PlaceError) as lit_circle:
        places_mod.create_circle(root, name="Ops", model=THERE, author="owner")
    assert lit_circle.value.code == "place_remote_model_unsupported"

    # Legacy literal remote in stored JSON: typed refusal before model call, honest unavailable projection.
    legacy_place = replace(place, model=THERE)
    with pytest.raises(PresenceTurnError) as legacy_err:
        focus_metadata(replace(base_adm, place=legacy_place), event, "wake-legacy-lit", 1, root)
    assert legacy_err.value.code == "place_remote_model_unsupported"
    legacy_view = place_view(root, legacy_place, brief=True)["model_route"]
    assert legacy_view["value"] == THERE and legacy_view["layer"] == "place" and legacy_view["unavailable"] is True
    assert legacy_view["reason_code"] == "place_remote_model_unsupported"

    # Local 'main' alias stays working in wake and projection.
    _write(_settings(HERE))
    place = places_mod.edit_place(root, place.place_id, "set_model", author="owner", model="main")
    adm = replace(base_adm, place=place)
    meta_local = focus_metadata(adm, event, "wake-local", 1, root)
    assert meta_local["lead"] == {"source": "place", "model": HERE, "use_local": False}
    assert "unavailable" not in place_view(root, place, brief=True)["model_route"]

    # Double historical grant while Consciousness stays local HERE: typed refusal (no silent fallback) & honest view.
    _write(_settings(THERE, grants=[_grant("main"), _grant("consciousness")], OUROBOROS_MODEL_CONSCIOUSNESS=HERE))
    with pytest.raises(places_mod.PlaceError) as unconfirmed:
        places_mod.create_circle(root, name="Team", model="main", author="owner")
    assert unconfirmed.value.code == "place_remote_recipient_unconfirmed"
    with pytest.raises(PresenceTurnError) as wake_err:
        focus_metadata(adm, event, "wake-1", 1, root)
    assert wake_err.value.code == "place_remote_recipient_unconfirmed"
    blocked_view = place_view(root, place, brief=True)["model_route"]
    assert blocked_view["value"] == THERE and blocked_view["layer"] == "place" and blocked_view["unavailable"] is True
    assert blocked_view["reason_code"] == "place_remote_recipient_unconfirmed"
    # Real lead.source='place' refuses send even when UsageScope.category is 'task'.
    write_task_result(root, "wake-legacy", "running", metadata={"lead": {"source": "place", "model": THERE, "use_local": False}})
    write_task_result(root, "unknown-origin", "running", metadata={"focus": {"place_id": place.place_id}})
    for tid in ("wake-legacy", "unknown-origin"):
        with usage_scope(UsageScope(drive_root=root, task_id=tid, root_task_id=tid, category="task")):
            assert not _admitted(THERE, "lead")

    # Active Consciousness route + grant: save, wake (task-bound stamp), view and send all agree.
    _write(_settings(THERE, grants=[_grant("main"), _grant("consciousness")]))
    assert places_mod.create_circle(root, name="Team", model="main", author="owner")["model"] == "main"
    meta_ok = focus_metadata(adm, event, "wake-2", 1, root)
    assert meta_ok["lead"] == {"source": "place", "model": THERE, "use_local": False}
    assert meta_ok[recipients.STARTED_KEY] == {**_who(), "purpose": "work", "scope": "consciousness", "task_id": "wake-2",
                                               "room": ""}
    assert "unavailable" not in place_view(root, place, brief=True)["model_route"]
    write_task_result(root, "wake-2", "running", metadata=meta_ok)
    with usage_scope(UsageScope(drive_root=root, task_id="wake-2", root_task_id="wake-2", category="task")):
        assert _admitted(THERE, "lead")
    # After Consciousness moves back to HERE: wake-2 finishes, new wake-3 raises PresenceTurnError.
    _write(_settings(THERE, grants=[_grant("main"), _grant("consciousness")], OUROBOROS_MODEL_CONSCIOUSNESS=HERE))
    with usage_scope(UsageScope(drive_root=root, task_id="wake-2", root_task_id="wake-2", category="task")):
        assert _admitted(THERE, "lead")
    with pytest.raises(PresenceTurnError) as after_err:
        focus_metadata(adm, event, "wake-3", 1, root)
    assert after_err.value.code == "place_remote_recipient_unconfirmed"


# --- In-memory policy: where a work lives, what it speaks for, the role a switch sends in ----------------------------

_ROOT = "in-memory-root"  # never read: every host fact below is an in-memory fake
_OWN = {"id": "own", "model_choice": {"kind": "model", "model": HERE, "use_local": False}}
_FOLLOWS = {"id": "follows"}
_CONFIRMED = {"id": "confirmed", "model_choice": {"kind": "model", "model": THERE, "use_local": False},
              recipients.ROOM_KEY: [_who()]}
_PLACE = {"binding_id": "place-a"}


def _stamp(task_id, **extra):
    return {**_who(), "purpose": "work", "scope": "main", "task_id": task_id, "room": "", **extra}


def _host(monkeypatch, settings, records, rooms):
    """The host facts a decision reads, in memory: live settings, task records by id and where each work lives now."""
    host = {"settings": settings}
    monkeypatch.setattr(recipients, "_live_settings", lambda: host["settings"])
    monkeypatch.setattr(recipients, "_task_record", lambda _root, task_id, *_a, **_kw: records.get(task_id))
    monkeypatch.setattr(recipients, "_room_now", lambda _root, task_id, _record, root_id="": rooms[root_id or task_id])
    monkeypatch.setattr(recipients, "_room_row", lambda _root, project_id: rooms.get(project_id) if project_id else None)
    monkeypatch.setattr("ouroboros.task_results.load_task_result", lambda _root, task_id, **_kw: records.get(task_id))
    return host


def _nanny(task_id, root_task_id):
    """A supervising helper following its parent's Main, as its wait holds its live task."""
    cognition = {"schema": 2, "model": THERE, "source_role": "main", "follows_role": "main", "use_local_model": False,
                 "effort": "high", "chosen_by": "inherited", "credential_profile_id": "", "processing_preference": ""}
    return types.SimpleNamespace(overrides={}, recipients={}, task={
        "id": task_id, "root_task_id": root_task_id, "parent_cognitive_route": cognition,
        "configured_subagent": {"selected_subagent_id": "spruce", "route": {"kind": "agent_session", "engine": ENGINE}}})


def _sent(task_id, root_task_id="", model=THERE, role="main", **kwargs):
    with usage_scope(UsageScope(drive_root=_ROOT, task_id=task_id, root_task_id=root_task_id or task_id)):
        return _admitted(model, role, **kwargs)


def test_a_work_and_its_nanny_are_judged_where_its_root_lives_now_and_no_room_lends_what_it_never_confirmed(
        monkeypatch):
    lead = {"source": "owner_words", "model": THERE, "use_local": False, "cited": "use it"}
    card = {"source": "owner", "model": THERE, "use_local": False, "recipient": {**_who(), "purpose": "work"}}
    records = {"root-1": {"id": "root-1", "metadata": {recipients.STARTED_KEY: _stamp("root-1")}},
               "nanny-1": {"id": "nanny-1", "root_task_id": "root-1"},  # a helper's thin record: never bound itself
               "cited-1": {"id": "cited-1", "metadata": {"lead": lead}},
               "cont-1": {"id": "cont-1", "metadata": {"lead": route_choice.lead_snapshot(card),  # as Continue carries it
                                                       recipients.STARTED_KEY: _stamp("root-1")}}}
    rooms = dict.fromkeys(("root-1", "cited-1", "cont-1", "p"))
    host = _host(monkeypatch, _settings(THERE, grants=[_grant("main")]), records, rooms)
    nanny = _nanny("nanny-1", "root-1")

    def sent():
        return (_sent("nanny-1", "root-1", role="subagent:spruce", waiter=nanny), _sent("root-1"),
                _sent("cited-1", role="lead"))

    for room, ok in ((None, True), (_FOLLOWS, True), (_OWN, False), (_CONFIRMED, True), ({}, False)):
        rooms.update({"root-1": room, "cited-1": room, "p": room})
        assert sent() == (ok, ok, ok), room  # a lead too: Main's grant while its room follows Main, never otherwise
        start = recipients.work_choice_refusal(_ROOT, "", THERE, False, project_id="p" if room is not None else "")
        assert (start == "") is ok, room  # a start into that room is judged alike
    rooms["root-1"] = None
    host["settings"] = _settings(HERE, grants=[_grant("main")])  # Main moved away: only a stamp of its own holds
    assert _sent("root-1") and not _sent("nanny-1", "root-1", role="subagent:spruce", waiter=nanny)
    assert not _sent("cont-1", role="lead"), "a Continue holds neither its predecessor's stamp nor a card receipt"
    monkeypatch.setattr(recipients, "_room_now", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("unread")))
    assert not _sent("root-1"), "an unreadable room refuses: no older view answers"


def test_work_speaking_for_a_place_needs_that_consent_beside_its_own_and_only_a_stamp_that_stood_for_it(monkeypatch):
    from ouroboros.tools.control_models import start_choice

    card = {"source": "owner", "model": THERE, "use_local": False, "recipient": {**_who(), "purpose": "work"}}
    turn = {"initiator": "consciousness", "work_kind": "consciousness", "model_role": "consciousness",
            "presence": _PLACE, "lead": {"source": "place", "model": THERE, "use_local": False}}
    records = {
        "speaks-1": {"metadata": {"work_kind": "owner", "presence": _PLACE, recipients.STARTED_KEY: _stamp("speaks-1")}},
        "marked-1": {"metadata": {"work_kind": "owner", "presence": _PLACE,
                                  recipients.STARTED_KEY: _stamp("marked-1", place=True)}},
        "turn-1": {"metadata": {**turn, recipients.STARTED_KEY: _stamp("turn-1", scope="consciousness")}},
        "carded-1": {"metadata": {"work_kind": "owner", "presence": _PLACE, "lead": card}},
        "private-1": {"metadata": {"work_kind": "owner", "presence_binding_relation": _PLACE,
                                   recipients.STARTED_KEY: _stamp("private-1")}},
        "helper-1": {"root_task_id": "speaks-1"}}  # a helper's thin record: its root says it acts for the place
    off = _settings(THERE, grants=[_grant("main"), _grant("consciousness")], OUROBOROS_MODEL_CONSCIOUSNESS=HERE)
    host = _host(monkeypatch, off, records, dict.fromkeys(records))  # Main confirmed there, the place's consent is not
    nanny = _nanny("helper-1", "speaks-1")

    def sent():
        return {"speaks": _sent("speaks-1"), "marked": _sent("marked-1"), "turn": _sent("turn-1", role="lead"),
                "carded": _sent("carded-1", role="lead"), "private": _sent("private-1"),
                "helper": _sent("helper-1", "speaks-1", role="subagent:spruce", waiter=nanny)}

    kept = {"speaks": False, "marked": True, "turn": True, "carded": True, "private": True, "helper": False}
    assert sent() == kept, "an ordinary stamp never stood for a place; a marked one, a place turn's and a card did"
    host["settings"] = _settings(THERE, grants=[_grant("main"), _grant("consciousness")])  # consciousness follows Main
    assert all(sent().values())
    host["settings"] = _settings(THERE, grants=[_grant("consciousness")])  # never in place of its own route's consent
    assert sent() == kept

    def started(task_id, **metadata):  # a schedule's run is stamped at admission as owner work is
        task = {"id": task_id, "model": THERE, "metadata": {"work_kind": "owner", "schedule_writer_kind": "owner",
                                                            **metadata}}
        route_choice.capture_lead(task, _ROOT)
        return task["metadata"].get(recipients.STARTED_KEY)

    host["settings"] = off
    assert started("sched-1", presence_binding_authority=_PLACE) is None, "the place's consent did not stand: no stamp"
    assert started("sched-2") == _stamp("sched-2"), "ordinary owner work keeps its ordinary stamp"
    real = route_choice.following_route
    monkeypatch.setattr(route_choice, "following_route", lambda role, llm=None, read=route_choice._runtime: (
        (THERE, False) if read is route_choice._runtime else real(role, llm, read)))  # Main runs there now
    ctx = types.SimpleNamespace(drive_root=_ROOT, budget_drive_root=_ROOT, task_metadata={}, task_contract={})
    with pytest.raises(ValueError):
        start_choice(ctx, "", None, "", presence_carrier=True)  # with no model of its own it answers on Main's
    assert start_choice(ctx, "", None, "", presence_carrier=True, private=True) == ({}, "")
    host["settings"] = _settings(THERE, grants=[_grant("main"), _grant("consciousness")])
    assert started("sched-3", presence_binding_authority=_PLACE) == _stamp("sched-3", place=True)
    assert start_choice(ctx, "", None, "", presence_carrier=True) == ({}, "")


def test_a_second_level_supervisor_is_judged_in_the_ordinary_role_its_chain_runs_in(monkeypatch):
    records = {"root-2": {"id": "root-2", "metadata": {recipients.STARTED_KEY: _stamp("root-2", scope="main_chat")}},
               "grand-2": {"id": "grand-2", "root_task_id": "root-2"}}  # a helper's thin record
    rooms = {"root-2": None}
    _host(monkeypatch, _settings(HERE), records, rooms)  # no settings grant: the chat's stamp or a room's consent only
    cognition = {"schema": 2, "model": THERE, "source_role": "lead", "follows_role": "", "use_local_model": False,
                 "effort": "high", "chosen_by": "parent_switch", "credential_profile_id": "",
                 "processing_preference": ""}  # what a supervising parent on the chat's lead hands down
    grand = types.SimpleNamespace(overrides={}, recipients={}, task={
        "id": "grand-2", "root_task_id": "root-2", "parent_cognitive_route": cognition,
        "configured_subagent": {"selected_subagent_id": "birch", "route": {"kind": "agent_session", "engine": ENGINE}}})

    def sent(model=THERE):
        return _sent("grand-2", "root-2", model=model, role="subagent:birch", waiter=grand)

    assert sent() and not sent(CIRRUS), "the Main chat's stamp for this very recipient, nothing beside it"
    for room, ok in ((_CONFIRMED, True), (_OWN, False), ({}, False)):
        rooms["root-2"] = room
        assert sent() is ok, room
    rooms["root-2"] = None
    cognition["source_role"] = "subagent:spruce"  # a parent's own row names no consent
    assert not sent()


def test_a_main_chat_call_nanny_needs_current_main_chat_consent_for_its_exact_recipient(isolated_runtime):
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY, update_project_model_choice
    from ouroboros.supervisor_route import capture_cognitive_route

    root, call, child = isolated_runtime, 'owner-call', 'nanny-call'
    metadata = {'execution_transport': {'kind': 'live_conversation'}}
    parent = {'id': call, 'model': 'openai::gpt-realtime-fixture', 'chat_id': 1, 'metadata': metadata}
    cfg = _settings(THERE, grants=[_grant('main'), _grant(recipients.MAIN_CHAT_SCOPE)], **{MAIN_CHAT_MODEL_KEY: THERE})
    _write(cfg)
    route_choice.capture_lead(parent, root)
    assert recipients.STARTED_KEY not in metadata and 'lead' not in metadata
    write_task_result(root, call, 'running', chat_id=1, metadata=metadata)
    nanny = _nanny(child, call)
    ctx = types.SimpleNamespace(task_id=call, drive_root=root, current_chat_id=1, task_metadata=metadata)
    nanny.task['parent_cognitive_route'] = capture_cognitive_route(ctx, nanny.task['configured_subagent'], cfg)
    assert nanny.task['parent_cognitive_route']['source_role'] == 'lead'
    write_task_result(root, child, 'running', root_task_id=call, parent_task_id=call)

    def send(model=THERE):
        with usage_scope(UsageScope(drive_root=root, task_id=child, root_task_id=call)):
            return _admitted(model, 'subagent:spruce', waiter=nanny)

    assert send() and not send(CIRRUS)
    _write(_settings(THERE, grants=[_grant('main')], **{MAIN_CHAT_MODEL_KEY: THERE}))
    assert not send()  # Main's grant does not lend the Main chat's receipt
    _write(cfg)
    write_task_result(root, call, 'running', chat_id=1, metadata={**metadata, 'presence': _PLACE})
    assert not send()
    write_task_result(root, call, 'running', chat_id=1, metadata=metadata)
    projects.create_project(root, 'private-room')
    update_project_model_choice(root, 'private-room', {'kind': 'model', 'model': HERE, 'use_local': False})
    projects.bind_task_to_project(root, call, 'private-room', origin={'absent': 'mid_task_no_origin'})
    assert not send()


def _live_work(monkeypatch, root, task_id, metadata):
    """A running root as the queue holds it (its live mirror), over its durable record; no mail, recents or snapshot."""
    from supervisor import queue as q

    write_task_result(root, task_id, "running", metadata=metadata)
    live = {"id": task_id, "budget_drive_root": root, "metadata": load_task_result(root, task_id)["metadata"]}
    monkeypatch.setattr(q, "RUNNING", {task_id: {"task": live, "lead": {"basis": "primary", "model": THERE, "use_local": False}}})
    monkeypatch.setattr(q, "PENDING", [])
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **_kw: True)
    monkeypatch.setattr("ouroboros.owner_mailbox.write_owner_message", lambda *_a, **_kw: True)
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *_a, **_kw: None)
    return live


def _actor(root, task_id):
    """The admitted actor's own view after the owner's act (``owner_model.apply_current``)."""
    ctx = types.SimpleNamespace(drive_root=root, budget_drive_root=root, task_id=task_id, task_metadata={},
                                model_wait_context=None, active_model=HERE)
    assert owner_model.apply_current(ctx)
    return ctx.task_metadata


def test_a_works_own_card_confirmation_stays_with_a_new_choice_of_that_very_recipient_and_nowhere_else(
        isolated_runtime, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway import task_model

    _write(_settings(HERE, grants=[_grant("main")]))  # nothing of settings reaches orchard: the card is the only consent
    task_id = "carded-2"
    card = {"source": "owner", "model": THERE, "use_local": False, "recipient": {**_who(), "purpose": "work"}}
    write_task_result(isolated_runtime, "carded-cont", "running", metadata={"lead": route_choice.lead_snapshot(card)})
    live = _live_work(monkeypatch, isolated_runtime, task_id, {"lead": card})
    app = Starlette(routes=[Route("/api/tasks/{task_id}/model", task_model.api_task_model, methods=["POST"])])
    app.state.drive_root = isolated_runtime
    client = TestClient(app)

    def lead():
        return load_task_result(isolated_runtime, task_id)["metadata"]["lead"]

    def sent(model, tid=task_id):
        with usage_scope(UsageScope(drive_root=isolated_runtime, task_id=tid, root_task_id=tid)):
            return _admitted(model, "lead")

    def tool(model, tid=task_id):  # the cited tool's own check (``control_models.cited_switch``)
        return recipients.work_choice_refusal(isolated_runtime, tid, model, False, own=True, role="lead",
                                              task={"id": tid, "metadata": {}})

    assert tool(THERE_TOO) == "" and tool(CIRRUS) and tool(THERE, "carded-cont"), "this work's card, its recipient alone"
    words = {"request_id": "words-1", "action": "set", "model": THERE_TOO, "use_local": False, "cited": "the medium one"}
    owner_model.admit(task_id, words, source="owner_words")  # another model of that source: the very same recipient
    assert lead() == {"source": "owner_words", "model": THERE_TOO, "use_local": False, "cited": "the medium one",
                      recipients.OWNER_RECIPIENT_KEY: card["recipient"]}, "the owner's confirmation, apart from the words"
    assert live["metadata"]["lead"] == lead() == _actor(isolated_runtime, task_id)["lead"]
    assert sent(THERE_TOO) and not sent(CIRRUS) and not sent(THERE, "carded-cont")
    with pytest.raises(owner_model.ModelActRefused):  # another source is another recipient: words confirm nothing
        owner_model.admit(task_id, {**words, "request_id": "words-2", "model": CIRRUS}, source="owner_words")
    assert lead()["model"] == THERE_TOO, "a refused choice writes nothing"
    again = client.post(f"/api/tasks/{task_id}/model",
                        json={"request_id": "card-1", "action": "set", "model": THERE, "use_local": False})
    assert again.status_code == 200, again.text  # the card's judge asks nothing new; its writer keeps the confirmation
    assert lead() == card and sent(THERE)
    asked = client.post(f"/api/tasks/{task_id}/model",
                        json={"request_id": "card-2", "action": "set", "model": CIRRUS, "use_local": False})
    assert asked.status_code == 409 and asked.json()["reason_code"] == recipients.UNCONFIRMED and lead() == card
    with monkeypatch.context() as unreadable:  # leaving every server engine needs no proof from settings
        unreadable.setattr(recipients, "_live_settings", lambda: (_ for _ in ()).throw(RuntimeError("unreadable")))
        owner_model.admit(task_id, {"request_id": "key-1", "action": "set", "model": "openai::eye-small", "use_local": False})
    assert lead() == {"source": "owner", "model": "openai::eye-small", "use_local": False}, "no card follows it there"
    owner_model.admit(task_id, {"request_id": "follow-1", "action": "follow"})
    assert lead() == {"source": "main", "chosen": True} and not sent(THERE), "following Main is another choice: the card stays behind"


def test_choosing_again_the_recipient_a_works_own_stamp_speaks_for_keeps_that_stamp_and_follow_clears_it_everywhere(
        isolated_runtime, monkeypatch):
    _write(_settings(HERE, grants=[_grant("main")]))  # Main moved away: only this work's own stamp speaks for orchard
    task_id = "same-1"
    live = _live_work(monkeypatch, isolated_runtime, task_id, {
        "lead": {"source": "owner", "model": THERE, "use_local": False}, recipients.STARTED_KEY: _stamp(task_id)})

    def stamp():
        return load_task_result(isolated_runtime, task_id)["metadata"].get(recipients.STARTED_KEY)

    words = {"request_id": "words-1", "action": "set", "model": THERE_TOO, "use_local": False, "cited": "the medium one"}
    owner_model.admit(task_id, words, source="owner_words")
    assert stamp() == live["metadata"][recipients.STARTED_KEY] == _actor(isolated_runtime, task_id)[recipients.STARTED_KEY] == _stamp(task_id)
    with usage_scope(UsageScope(drive_root=isolated_runtime, task_id=task_id, root_task_id=task_id)):
        assert _admitted(THERE_TOO, "lead") and not _admitted(CIRRUS, "lead")
    with pytest.raises(owner_model.ModelActRefused):
        owner_model.admit(task_id, {**words, "request_id": "words-2", "model": CIRRUS}, source="owner_words")
    owner_model.admit(task_id, {"request_id": "card-1", "action": "set", "model": THERE, "use_local": False})
    assert stamp() == _stamp(task_id)
    with pytest.raises(recipients.RecipientsUnconfirmed):
        owner_model.admit(task_id, {"request_id": "card-2", "action": "set", "model": CIRRUS, "use_local": False})
    assert stamp() == _stamp(task_id), "a refused choice changes nothing"
    owner_model.admit(task_id, {"request_id": "follow-1", "action": "follow"})
    assert stamp() is None and recipients.STARTED_KEY not in live["metadata"]
    assert recipients.STARTED_KEY not in _actor(isolated_runtime, task_id), "document, mirror and actor clear it alike"


def _work_in_a_confirmed_room(monkeypatch, root, task_id, **held):
    """A running work on its room's own server model, which that room confirmed for words and images alone; ``held`` is
    what its saved lead already keeps beside the model. The other room stays on This Mac and confirmed no server.
    Returns the lead without ``held`` and the start stamp."""
    from ouroboros.composer_cognition import update_project_model_choice

    _write(_settings(HERE))
    projects.create_project(root, "has-text-permission")
    projects.create_project(root, "no-remote-permission")
    choice = {"model": THERE, "use_local": False}
    room_choice = {"kind": "model", **choice}
    with recipients.owner_answer(recipients.normalize_answer({"preview": True})):
        with pytest.raises(recipients.RecipientPreview) as shown:
            update_project_model_choice(root, "has-text-permission", room_choice)
    with recipients.owner_answer(recipients.normalize_answer({"fingerprint": shown.value.view["fingerprint"]})):
        update_project_model_choice(root, "has-text-permission", room_choice)
    update_project_model_choice(root, "no-remote-permission", {"kind": "model", "model": HERE, "use_local": False})
    base = {"source": "room", **choice}
    stamp = _stamp(task_id, scope="room", room="has-text-permission")
    _live_work(monkeypatch, root, task_id, {"lead": {**base, **held}, recipients.STARTED_KEY: stamp})
    _place(root, {task_id: "has-text-permission"})
    return base, stamp


def test_media_only_on_a_cited_lead_keeps_the_model_act_and_sends_no_wake(isolated_runtime, monkeypatch):
    from supervisor import queue as q

    root, tid = isolated_runtime, "cited-media"
    _work_in_a_confirmed_room(monkeypatch, root, tid)
    pick = {"action": "set", "model": THERE, "use_local": False}
    owner_model.admit(tid, {**pick, "request_id": "picked", "cited": "take it"}, source="owner_words")
    lead = {"model": THERE, "use_local": False, "basis": "owner_words", "cited": {"text": "take it", "clipped": False}}
    q.RUNNING[tid].update(_lead_request_id="picked", lead=lead)
    monkeypatch.setattr("ouroboros.owner_mailbox.write_owner_message", lambda *_a, **_k: pytest.fail("unexpected wake"))
    media = {**pick, "request_id": "files", "_media_on_existing_model": True,
             "recipient": {**_who(), "purpose": "work", "media": True, "media_only": True}}
    receipt = owner_model.request(tid, media)
    assert receipt["lead"] == lead and owner_model.request(tid, media) == receipt
    row = load_task_result(root, tid)
    assert row["owner_model"]["request_id"] == "picked" and row["owner_model"]["receipts"]["files"]["_media_only"]
    assert row["metadata"]["lead"]["source"] == "owner_words" and row["metadata"]["lead"]["cited"] == "take it"


def test_a_media_only_card_preserves_the_primary_reply_recipient_before_and_after_a_mind_choice(
        isolated_runtime, monkeypatch):
    from ouroboros import route_rules, routing_policy, task_store
    from ouroboros.chat_uploads import store_upload
    from ouroboros.tools.vision_media_recipient import addressed_media_route, media_route_key
    from tests._vision_media_fixtures import MP4
    from supervisor import queue as q

    root, task_id = isolated_runtime, "reply-media-choice"
    ordinary, stamp = _work_in_a_confirmed_room(monkeypatch, root, task_id)
    lead = {**ordinary, "source": route_rules.SOURCE}
    rules_result = {"status": "selected", "model": THERE, "reason": "fixture"}
    task_store.patch_document(root, task_id, lambda row: {
        **row, route_rules.RESULT_KEY: rules_result, "metadata": {**row["metadata"], "lead": lead,
        route_rules.INTENT_KEY: {"revision": "fixture", "room": "has-text-permission", "decided": "selected"},
        route_rules.APPROVAL_KEY: "approval"}})
    calls = []
    monkeypatch.setattr(routing_policy, "lead_approval", lambda choice: calls.append(choice["model"]) or "approval")
    work = q.RUNNING[task_id]["task"]
    ref = store_upload(MP4, "clip.mp4", data_dir=root)[1]

    def pin(model):
        found = addressed_media_route(work, task_id, [ref], root)
        assert found == {"model": model, "task_id": task_id, "key": media_route_key(model, role="lead", account="")}
        assert found["key"]
        return found

    def extend(model, request):
        result, _, _ = owner_model.admit(task_id, {"action": "set", "request_id": request, "model": model,
            "use_local": False, "_media_on_existing_model": True,
            "recipient": {**_who(), "purpose": "work", "media": True, "media_only": True}})
        assert result["_media_only"] is True
        return load_task_result(root, task_id)

    old_pin = pin(THERE)
    saved = extend(THERE, "media-on-ruled")
    assert saved["metadata"][route_rules.APPROVAL_KEY] == "approval" and not route_rules.owner_act(saved)
    assert saved["metadata"][recipients.STARTED_KEY] == stamp and pin(THERE) == old_pin
    assert calls == [THERE, THERE]

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    owner_model.admit(task_id, {"action": "set", "request_id": "mine", "model": THERE_TOO, "use_local": False},
                      source="mind")
    accepted = pin(THERE_TOO)  # the queue display still names the ruled route; the durable lead is already mine
    assert old_pin["key"] != accepted["key"]
    saved = extend(THERE_TOO, "media-on-mind")
    assert saved["owner_model"]["request_id"] == "mine" and saved["owner_model"]["own"] is True
    assert not route_rules.owner_act(saved) and saved[route_rules.RESULT_KEY] == rules_result
    assert route_rules.APPROVAL_KEY not in saved["metadata"] and saved["metadata"][recipients.STARTED_KEY] == stamp
    assert pin(THERE_TOO) == accepted and calls == [THERE, THERE]


@pytest.mark.parametrize("move_while_enabled", [False, True])
def test_media_only_work_card_cannot_take_a_room_s_text_grant_with_it(isolated_runtime, monkeypatch, move_while_enabled):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway.task_model import api_task_model

    root, task_id = isolated_runtime, "work-media-1"
    base, stamp = _work_in_a_confirmed_room(monkeypatch, root, task_id)
    app = Starlette(routes=[Route("/api/tasks/{task_id}/model", api_task_model, methods=["POST"])])
    app.state.drive_root = root
    client = TestClient(app)
    url = f"/api/tasks/{task_id}/model"

    def toggle(request_id, enabled):
        body = {"request_id": request_id, "action": "set", "model": THERE, "use_local": False}
        flag = recipients.CONFIRMATION_FIELD
        preview = client.post(url, json={**body, flag: {"preview": True, "media_scope": "work"}})
        assert preview.status_code == 409, preview.text
        view = preview.json()["recipients"]
        send, = view["recipients"][0]["sends"]
        assert send["media"] is enabled
        if enabled:
            assert "memory" not in send["carries"]  # only original media was shown
        confirm = {**body, flag: {"fingerprint": view["fingerprint"], "media_scope": "work"}}
        first, repeated = (client.post(url, json=confirm) for _ in range(2))
        assert first.status_code == repeated.status_code == 200, (first.text, repeated.text)
        meta = load_task_result(root, task_id)["metadata"]
        assert meta["lead"] == ({**base, recipients.WORK_MEDIA_KEY: _who()} if enabled else base)
        assert meta[recipients.STARTED_KEY] == stamp

    with usage_scope(UsageScope(drive_root=root, task_id=task_id, root_task_id=task_id)):
        toggle("extend", True)
        assert _admitted(THERE, "lead") and not recipients.media_refusal(_target(THERE), "lead")
        if not move_while_enabled:
            toggle("withdraw", False)
            assert _admitted(THERE, "lead") and recipients.media_refusal(_target(THERE), "lead")
        _place(root, {task_id: "no-remote-permission"})
        assert not _admitted(THERE, "lead") and recipients.media_refusal(_target(THERE), "lead")


def test_a_files_switch_without_the_words_permission_is_refused_and_leaves_the_rules_choice(isolated_runtime, monkeypatch):
    """The rules chose a server model whose permission then ended. Confirming the files would have confirmed the words
    with them, as a choice of a model does: the owner's own, in place of the rules'."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import route_rules, task_store
    from ouroboros.gateway.task_model import api_task_model

    root, task_id = isolated_runtime, "ruled-without-permission"
    base, _stamped = _work_in_a_confirmed_room(monkeypatch, root, task_id)
    lead = {**base, "source": route_rules.SOURCE}
    task_store.patch_document(root, task_id, lambda row: {**row, "metadata": {
        **row["metadata"], "lead": lead, route_rules.APPROVAL_KEY: "an approval Settings no longer give"}})
    app = Starlette(routes=[Route("/api/tasks/{task_id}/model", api_task_model, methods=["POST"])])
    app.state.drive_root = root
    before = load_task_result(root, task_id)
    body = {"request_id": "files", "action": "set", "model": THERE, "use_local": False}
    for answer in ({"preview": True}, {"fingerprint": "a" * 32}):
        said = TestClient(app).post(f"/api/tasks/{task_id}/model", json={
            **body, recipients.CONFIRMATION_FIELD: {**answer, "media_scope": "work"}})
        assert said.status_code == 409 and "Choose the model again" in said.json()["error"], said.text
        assert said.json()["recipients"]["fingerprint"] == ""  # nothing to confirm here
    assert load_task_result(root, task_id) == before


@pytest.mark.parametrize("action", ["return", "wait"])
def test_return_and_wait_after_a_fallback_keep_a_works_media_extension_which_still_grants_nothing_alone(
        isolated_runtime, monkeypatch, action):
    from supervisor import queue as q

    root, task_id = isolated_runtime, "work-media-2"
    base, stamp = _work_in_a_confirmed_room(monkeypatch, root, task_id, **{recipients.WORK_MEDIA_KEY: _who()})
    extended = {**base, recipients.WORK_MEDIA_KEY: _who()}

    def act(request_id):  # another model answered meanwhile; the owner puts the work back on its own choice
        q.RUNNING[task_id]["lead"] = {"basis": "fallback", "model": CIRRUS, "use_local": False}
        owner_model.admit(task_id, {"request_id": request_id, "action": action})

    def lead():
        meta = load_task_result(root, task_id)["metadata"]
        assert meta[recipients.STARTED_KEY] == stamp
        return meta["lead"]

    def sends():  # its words, its original media
        with usage_scope(UsageScope(drive_root=root, task_id=task_id, root_task_id=task_id)):
            return _admitted(THERE, "lead"), not recipients.media_refusal(_target(THERE), "lead")

    act("first")
    assert lead() == extended == q.RUNNING[task_id]["task"]["metadata"]["lead"] and sends() == (True, True)
    with monkeypatch.context() as unreadable:
        unreadable.setattr(route_choice, "route_settings_view", lambda: None)
        with pytest.raises(RuntimeError):
            act("unreadable")
    _place(root, {task_id: "no-remote-permission"})
    assert sends() == (False, False), "it extends its room's grant: where nothing was confirmed, nothing goes"
    with pytest.raises(recipients.RecipientsUnconfirmed):
        act("moved")
    assert lead() == extended, "a refused act changes nothing"
    _place(root, {task_id: "has-text-permission"})
    # The owner withdraws it on the card (its media answer, as ``gateway/task_model.py`` hands it over): it stays gone.
    owner_model.admit(task_id, {"request_id": "withdrawn", "action": "set", "model": THERE, "use_local": False,
                                "recipient": {**_who(), "purpose": "work", "media_only": True},
                                "_media_on_existing_model": True})
    act("after-withdrawal")
    assert lead() == base and sends() == (True, False)
    _write(_settings(HERE, trust=STORE_AGAIN))  # the same engine, trusted again as another store: another recipient
    assert recipients.kept_consents(extended, None, base) == ({}, False)


def test_an_ordinary_root_speaking_for_a_place_is_stamped_for_the_role_it_sends_in_and_keeps_only_that(monkeypatch):
    records, rooms = {}, {}
    on = [_grant("main"), _grant("consciousness")]
    host = _host(monkeypatch, _settings(THERE, grants=on), records, rooms)

    def admitted(task_id, *, project=None, **task):  # the queue's admission: its committed room row, the settings it read
        record = {"id": task_id, **task, "metadata": dict(task.get("metadata") or {})}
        if project is not None:
            record["project_id"] = project["id"]
        route_choice.capture_lead(record, _ROOT, project=project, admitted=True, settings=host["settings"])
        return record["metadata"]

    # As a place's promotion carries them (worker_promotion): no role, no lead, so each runs on Main's route.
    bound = {"work_kind": "owner", "presence_binding_authority": _PLACE}
    mind_meta = {"initiator": "consciousness", "work_kind": "consciousness", "consciousness_cause": "started",
                 "presence": _PLACE}
    owner = admitted("placed-1", metadata=bound)
    assert owner[recipients.STARTED_KEY] == _stamp("placed-1", place=True)
    assert "lead" not in owner and route_choice.PROCESSING_KEY not in owner, "no Main chat's model or tier"
    mind = admitted("placed-2", actor_id="consciousness", metadata=mind_meta)
    assert mind[recipients.STARTED_KEY] == _stamp("placed-2", place=True), "on Main's route: Main's consent stood"
    followed = admitted("placed-3", project=_FOLLOWS, metadata=bound)
    assert followed[recipients.STARTED_KEY] == _stamp("placed-3", room="follows", place=True)
    own = admitted("placed-4", project=_CONFIRMED, metadata=bound)
    assert own[recipients.STARTED_KEY] == _stamp("placed-4", scope="room", room="confirmed", place=True), "the room's grant"
    assert recipients.STARTED_KEY not in admitted("placed-5", project=_OWN, metadata=bound), "its room never confirmed it"
    fell = admitted("placed-8", project={**_OWN, "processing_choice": "ultrafast"}, metadata={**bound, "lead": {"source": "main"}})
    assert recipients.STARTED_KEY not in fell, "following Main there borrows no consent of Main's for that room"
    assert route_choice.PROCESSING_KEY not in fell, "nor the tier chosen for the room's own model"
    named = admitted("placed-9", project={**_FOLLOWS, recipients.ROOM_KEY: [_who()]}, metadata={
        **bound, "lead": {"source": "owner_words", "model": THERE, "use_local": False, "cited": "that one"}})
    assert named[recipients.STARTED_KEY] == _stamp("placed-9", scope="room", room="follows", place=True), (
        "a model named for this work is judged by its room's own grant, though the room follows Main")
    for later in ({"_attempt": 2}, {"metadata": {**bound, "continuation": {"predecessor": "placed-0"}}}):
        assert "lead" not in admitted("placed-0", project=_CONFIRMED, **{"metadata": bound, **later}), (
            "work begun on Main before its Project's model reached a place's work stays there")
    assert recipients.STARTED_KEY not in admitted("turn-9", _presence_turn=True, metadata={"presence": _PLACE})
    assert recipients.STARTED_KEY not in admitted("wake-9", metadata={"model_role": "consciousness", "presence": _PLACE})
    records.update({"placed-1": {"metadata": owner}, "placed-2": {"metadata": mind},
                    "placed-3": {"metadata": followed, "project_id": "follows"},
                    "placed-4": {"metadata": own, "project_id": "confirmed"},
                    "bare-1": {"metadata": dict(bound)}, "bare-2": {"metadata": dict(mind_meta)},  # admitted before
                    "bare-4": {"metadata": dict(bound), "project_id": "confirmed"}})
    rooms.update({"placed-1": None, "placed-2": None, "bare-1": None, "bare-2": None,
                  "placed-3": _FOLLOWS, "placed-4": _CONFIRMED, "bare-4": _CONFIRMED})
    works = ("placed-1", "placed-2", "placed-3", "placed-4", "bare-1", "bare-2", "bare-4")
    assert all(_sent(tid) for tid in works), "while every consent stands, the live grants answer the send in Main's role"
    host["settings"] = _settings(THERE, grants=on, OUROBOROS_MODEL_CONSCIOUSNESS=HERE)  # only the place's setting moves
    assert {tid: _sent(tid) for tid in works} == {"placed-1": True, "placed-2": True, "placed-3": True, "placed-4": True,
                                                  "bare-1": False, "bare-2": False, "bare-4": False}
    assert not _sent("placed-1", model=CIRRUS), "its stamp names one recipient"
    assert recipients.STARTED_KEY not in admitted("placed-6", metadata=bound), "the place's consent must stand at its start"
    host["settings"] = _settings(THERE, grants=[_grant("consciousness")])  # Main's own consent never stood
    assert recipients.STARTED_KEY not in admitted("placed-7", actor_id="consciousness", metadata=mind_meta), (
        "a place's grant never stands for Main's route")
    host["settings"] = _settings(THERE, grants=[_grant("consciousness")], OUROBOROS_MODEL_CONSCIOUSNESS=HERE)
    assert _sent("placed-4") and not _sent("placed-4", role="reviewer:main"), (
        "no global Main scope: the room's and place's grant serve this work's own calls, never a review on Main's model")


def test_an_ordinary_switch_sends_in_the_role_it_was_judged_in_and_requests_no_return(monkeypatch):
    from ouroboros import loop as loop_mod
    from ouroboros.llm import LLMClient
    from ouroboros.loop_routes import _apply_round_route_overrides
    from ouroboros.model_slots import task_model_binding
    from ouroboros.tools.control_runtime import _switch_model

    judged, rebinds = [], []
    monkeypatch.setattr(LLMClient, "available_models", lambda self: [HERE, THERE, "openai::eye-small"])
    monkeypatch.setattr(recipients, "work_choice_refusal", lambda *_a, role="", **_kw: judged.append(role) or "")
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_a, **kw: rebinds.append(kw) or (
        types.SimpleNamespace(model_role=kw.get("model_role") or plan.model_role), "max"))  # its role rule, inert
    ctx = types.SimpleNamespace(primary_route={"model": HERE, "use_local": False, "role": "main"}, model_wait_context=None,
                                task_metadata={}, active_model_override=None, active_use_local_override=None, active_effort_override=None)
    held = types.SimpleNamespace(model_role="fallback:0")  # the plan a walk left: it answered on a fallback

    def next_send(**switch):
        _switch_model(ctx, **switch)
        plan = _apply_round_route_overrides(ctx, types.SimpleNamespace(_ctx=ctx), [], ("fb/one", False, "high"), held,
                                            "max", "max", [])[3]
        return task_model_binding({"task_metadata": {}}, context_fit_plan=plan)[0]  # the role its next send carries

    assert next_send(model=THERE) == judged[-1] == "main" and "model_route" not in rebinds[-1]
    assert recipients.send_purpose(judged[-1]) == "main"
    assert getattr(ctx, "_primary_return_requested", None) is None, "an ordinary switch requests no return"
    assert next_send(model="openai::eye-small") == "fallback:0", "a choice off a server engine keeps what it held"
    assert next_send(primary="return") == "main" and rebinds[-1]["model_route"] == {} and ctx._primary_return_requested
