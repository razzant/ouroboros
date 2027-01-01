"""One /api/state, one answer for where the owner's action waits: Main's pill (``main_attention``) and every room's amber.

``main_decisions_snapshot`` proves each owner action's address (the nearest durable binding, never the census's
provisional room) and availability; the work projection places its owner turn by that same measurement (``verdicts``),
so a nested helper's Resume lights the room it is offered in and not its root's, a read that could not prove an
address advertises none, and no work or question is counted or lost twice. Fictional tasks and rooms throughout.
"""
from __future__ import annotations

import pytest

from ouroboros import projects_registry
from ouroboros.gateway import work_projection as wp, work_status as ws
from ouroboros.gateway.main_decisions import main_decisions_snapshot
from ouroboros.owner_quiz import record_asked, record_publication
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.task_results import STATUS_RUNNING, write_task_result
from tests._bindings import save_bindings
from tests._queue_state import gateway, read_state  # noqa: F401
from tests._state_publication import _chain, _held, _nested, fail_actor_selection

# ---- the real /api/state: a root in one room, a helper below a task another room owns ---------------------------

def _turn(room):
    return [(item["kind"], item["task_id"]) for item in room["turn"]]


def _amber(body, project):
    room = body["rooms"].get(str(project["chat_id"]))
    return None if room is None else (room["amber"], _turn(room))


def test_a_nested_helpers_action_lights_the_room_it_is_offered_in_not_its_roots(gateway):  # noqa: F811
    outer, nearer = _nested(gateway)
    body = read_state(gateway)
    [offer] = body["main_attention"]
    assert (offer["task_id"], offer["project_id"], offer["chat_id"]) == ("atlas-helper", nearer["id"], nearer["chat_id"])
    assert _amber(body, nearer) == (True, [("action", "atlas-helper")]), "the action stands where Main's pill offers it"
    assert _amber(body, outer) == (False, []), "and not at the root's provisional room"
    [work] = body["works"]
    assert (work["work_id"], work["room"], work["turn"], work["release"]) == (
        "atlas-root", outer["chat_id"], [], "self"), "the work keeps its home and its own word: the helper waits elsewhere"
    assert body["work_summary"]["turn"] == 1, "the one action is counted once"
    assert body["works_gaps"] == []


def _change_registration(serving, outer, *, remove):
    import json

    path = projects_registry._registry_path(serving.root)
    registry = json.loads(path.read_text(encoding="utf-8"))
    row = next(p for p in registry["projects"] if p["id"] == outer["id"])
    if remove:
        registry["projects"].remove(row)
    else:
        row["chat_id"] = 9001
    path.write_text(json.dumps(registry), encoding="utf-8")


@pytest.mark.parametrize("remove", [False, True], ids=["renumbered", "removed"])
def test_a_changed_root_chat_does_not_overrule_the_nearer_binding(gateway, remove):  # noqa: F811
    outer, nearer = _nested(gateway)
    _change_registration(gateway, outer, remove=remove)
    body = read_state(gateway)
    assert body["main_attention_complete"] and not body["main_attention_gaps"]
    [offer] = body["main_attention"]
    assert offer["can_resume"]
    assert (offer["task_id"], offer["project_id"], offer["chat_id"]) == ("atlas-helper", nearer["id"], nearer["chat_id"])
    assert _amber(body, nearer) == (True, [("action", "atlas-helper")])
    assert _amber(body, outer) == (False, [])
    assert body["work_summary"]["turn"] == 1
    recovery = {"atlas-helper": {}}
    main_decisions_snapshot(gateway.root, [parked("atlas-helper", parent_task_id="atlas-parent",
                            root_task_id="atlas-root", project_id=outer["id"], chat_id=outer["chat_id"])],
                            {}, recovery_rooms=recovery)
    assert recovery["atlas-helper"] == {"project_id": nearer["id"], "chat_id": nearer["chat_id"]}


@pytest.mark.parametrize("query", ["", "?view=compact"])
def test_a_missing_root_waits_for_the_nearer_binding_read_then_recovers(gateway, monkeypatch, query):  # noqa: F811
    outer, nearer = _nested(gateway)
    _change_registration(gateway, outer, remove=True)
    with monkeypatch.context() as busy:
        fail_actor_selection(busy, "atlas-middle")
        gap = gateway.client.get("/api/state" + query).json()
    assert not gap["main_attention_complete"] and not gap["main_attention"]
    assert gap["main_attention_gaps"] == [{"reason": "action_room_unknown", "task_id": "atlas-helper"}]
    assert _amber(gap, outer) == (False, []) and gap["work_summary"]["turn"] == 0
    fresh = gateway.client.get("/api/state" + query).json()
    [offer] = fresh["main_attention"]
    assert fresh["main_attention_complete"] and offer["can_resume"]
    assert (offer["task_id"], offer["chat_id"]) == ("atlas-helper", nearer["chat_id"])
    assert _amber(fresh, nearer) == (True, [("action", "atlas-helper")])


def test_a_missing_root_project_without_a_nearer_binding_is_a_gap(gateway):  # noqa: F811
    outer, _ = _nested(gateway, bound=False)
    _change_registration(gateway, outer, remove=True)
    body = read_state(gateway)
    assert not body["main_attention_complete"] and not body["main_attention"]
    assert body["main_attention_gaps"] == [{"reason": "action_room_unknown", "task_id": "atlas-helper"}]
    assert body["works_gaps"] == [{"reason": "owner_action_unconfirmed", "task_id": "atlas-helper"}]
    assert _amber(body, outer) == (False, [])
    assert body["work_summary"]["turn"] == 0


@pytest.mark.parametrize("target", ["atlas-helper", "atlas-root"])
def test_a_read_that_cannot_prove_the_address_advertises_none_and_names_it(gateway, monkeypatch, target):  # noqa: F811
    """Neither an inherited room nor a moved Project's old address proves where Resume belongs."""
    outer, nearer = _nested(gateway)
    if target == "atlas-root":
        _change_registration(gateway, outer, remove=False)
        root = gateway.running.pop(target)["task"]
        root["_budget_pause_hold"] = gateway.pending.pop()["_budget_pause_hold"]
        gateway.pending.append(root)
    with monkeypatch.context() as busy:
        fail_actor_selection(busy, target)
        body = read_state(gateway)
    assert body["task_bindings"]["atlas-middle"]["chat_id"] == nearer["chat_id"]
    assert body["main_attention"] == [] and body["main_attention_complete"] is False
    assert _amber(body, outer) == (False, []) and _amber(body, nearer) is None
    assert body["work_summary"]["turn"] == 0
    assert body["works_gaps"] == [{"reason": "owner_action_unconfirmed", "task_id": target}]
    [work] = body["works"]
    assert work["room"] == outer["chat_id"], "the work stays where the census put it"
    assert not work["confirmed"] and work["gaps"] == [{"reason": "task_bindings_unavailable", "task_id": "atlas-root"}]
    assert [c["target"] for c in work["controls"] if c["action"] == "stop"] == ["atlas-root"]
    fresh = read_state(gateway)
    [offer] = fresh["main_attention"]
    destination = nearer if target == "atlas-helper" else {**outer, "chat_id": 9001}
    assert fresh["main_attention_complete"] and offer["can_resume"]
    assert (offer["task_id"], offer["chat_id"]) == (target, destination["chat_id"])
    assert _amber(fresh, destination) == (True, [("action", target)]) and _amber(fresh, outer) == (False, [])


@pytest.mark.parametrize("action", ["resume", "model_wait"])
def test_a_moved_external_action_waits_for_its_binding_then_recovers(gateway, monkeypatch, action):  # noqa: F811
    project = create_project(gateway.root, "garden")
    origin = {"chat_id": 9, "_is_direct_chat": True, "source": "presence"}
    write_task_result(gateway.root, "visitor", STATUS_RUNNING, **origin)
    task = {"id": "visitor", "_presence_turn": True, **origin}
    if action == "resume":
        gateway.pending.append({**task, "_budget_pause_hold": {"reason": "owner_restart_hold"}})
    else:
        gateway.running["visitor"] = {"attempt": 1, "task": {**task, "model_waits": {"w1": WAIT}}}

    before = read_state(gateway)
    assert before["main_attention_complete"] and not before["main_attention"]
    assert _amber(before, origin) == (True, [("action", "visitor")])
    bind_task_to_project(gateway.root, "visitor", project["id"], origin={"absent": "system"})
    with monkeypatch.context() as busy:
        fail_actor_selection(busy, "visitor")
        gap = read_state(gateway)
    assert not gap["main_attention_complete"] and not gap["main_attention"]
    assert _amber(gap, origin) == (False, []) and gap["work_summary"]["turn"] == 0
    assert gap["works_gaps"] == [{"reason": "owner_action_unconfirmed", "task_id": "visitor"}]
    [work] = gap["works"]
    assert [c["target"] for c in work["controls"] if c["action"] == "stop"] == ["visitor"]

    fresh = read_state(gateway)
    [offer] = fresh["main_attention"]
    assert fresh["main_attention_complete"] and offer["chat_id"] == project["chat_id"]
    assert offer["can_resume"] if action == "resume" else "w1" in offer["model_waits"]
    assert _amber(fresh, project) == (True, [("action", "visitor")]) and fresh["work_summary"]["turn"] == 1


def _ended_with_helpers(serving, *helpers):
    root = serving.root
    room = create_project(root, "outer")
    write_task_result(root, "ended", "completed", chat_id=1)
    helper = {"chat_id": 1, "parent_task_id": "ended", "root_task_id": "ended", "delegation_role": "subagent"}
    own = {"chat_id": room["chat_id"], "project_id": room["id"]}
    for tid in (*helpers, "own"):
        fields = own if tid == "own" else helper
        write_task_result(root, tid, STATUS_RUNNING, **fields)
        serving.running[tid] = {"attempt": 1, "task": {"id": tid, **fields}}
    serving.running["own"]["task"]["model_waits"] = {"w1": WAIT}
    return room, {"project_id": room["id"], "project_chat_id": room["chat_id"]}


@pytest.mark.parametrize("path", ["/api/state", "/api/state?view=compact"])
def test_an_ended_roots_room_depends_on_its_live_helper(gateway, monkeypatch, path):  # noqa: F811
    root = gateway.root
    room, move = _ended_with_helpers(gateway, "helper")

    def read():
        response = gateway.client.get(path)
        assert response.status_code == 200
        body = response.json()
        assert [(a["task_id"], a["chat_id"]) for a in body["main_attention"]] == [("own", room["chat_id"])]
        assert _amber(body, room) == (True, [("action", "own")])
        works = {work["work_id"]: work for work in body["works"]}
        work = works["ended"]
        assert work["episode"] == {"task_id": "ended", "live": False}
        assert [(c["action"], c["target"]) for c in work["controls"]] == [("pause", "ended"), ("stop", "ended")]
        return body, work, works["own"]

    save_bindings(root, {"bindings": {"ended": move}})
    with monkeypatch.context() as busy:
        fail_actor_selection(busy, "helper")
        failed, provisional, _ = read()
    fresh, placed, _ = read()  # same revision, only the read recovered
    assert fresh["works_complete"] and placed["confirmed"] and placed["room"] == room["chat_id"]

    save_bindings(root, {"bindings": {"ended": move, "helper": None}})
    damaged, withheld, sibling = read()
    assert sibling["confirmed"] and damaged["works_gaps"] == withheld["gaps"]
    for body, work in ((failed, provisional), (damaged, withheld)):
        assert not body["works_complete"] and not work["confirmed"] and not work["convertible_to_project"]
        assert (work["room"], work["project_id"]) == (1, "")
        assert work["gaps"] == [{"reason": "task_bindings_unavailable", "task_id": "helper"}]


@pytest.mark.parametrize("missing", ["status", "body"])
def test_a_damaged_ended_root_keeps_its_live_helpers_own_stop(gateway, missing):  # noqa: F811
    from starlette.routing import Route

    from ouroboros import cancel_intents, store
    from ouroboros.gateway.tasks import _record_stop, api_task_cancel
    from tests._store_shared import independent_writer

    room, move = _ended_with_helpers(gateway, "helper")
    save_bindings(gateway.root, {"bindings": {"ended": move}})
    with independent_writer(store.store_path(gateway.root)) as conn:
        if missing == "body":
            conn.execute("DELETE FROM task_bodies WHERE task_id='ended'")
        else:
            conn.execute("UPDATE task_bodies SET body=json_remove(body,'$.status') WHERE task_id='ended'")
    body = read_state(gateway)
    works = {w["work_id"]: w for w in body["works"]}
    work = works["ended"]
    assert works["own"]["confirmed"] and not body["works_complete"] and not work["confirmed"]
    assert work["gaps"] == body["works_gaps"] == [{"reason": "episode_record_unavailable", "task_id": "ended"}]
    assert work["room"] == room["chat_id"] and "outcome" not in work and not work["convertible_to_project"]
    assert work["controls"] == [{"action": "stop", "target": "ended", "scope": "cascade"}]
    assert work["members"]["ids"] == ["helper"]
    helper = work["members"]["states"]["helper"]
    assert helper["confirmed"] and helper["live"]
    [stop] = [c for c in helper["controls"] if c["action"] == "stop"]
    assert stop == {"action": "stop", "target": "helper", "scope": "cascade"}
    if missing == "status":
        # The root's strict read refuses the press. The helper's own Stop still records its intent.
        gateway.client.app.router.routes.append(Route("/api/tasks/{task_id}/cancel", api_task_cancel, methods=["POST"]))
        refused = gateway.client.post("/api/tasks/ended/cancel", json={"cascade": True})
        assert refused.status_code == 503 and refused.json()["reason_code"] == "cancel_intent_write_failed"
        assert cancel_intents.active_intent(gateway.root, "ended", strict=True) is None
    assert _record_stop(stop["target"], cascade=True, stop_action_id="own-stop")
    assert cancel_intents.active_intent(gateway.root, "helper", strict=True)["scope"] == "cascade"


@pytest.mark.parametrize("helpers", [("bad", "good"), ("good", "bad")])
def test_every_helper_placing_an_ended_work_counts_in_either_order(gateway, helpers):  # noqa: F811
    from ouroboros.gateway.tasks import _record_stop

    room, move = _ended_with_helpers(gateway, *helpers)
    save_bindings(gateway.root, {"bindings": {"ended": move, "bad": None}})
    body = read_state(gateway)
    works = {w["work_id"]: w for w in body["works"]}
    work = works["ended"]
    assert works["own"]["confirmed"] and not body["works_complete"] and not work["confirmed"]
    assert work["gaps"] == body["works_gaps"] == [{"reason": "task_bindings_unavailable", "task_id": "bad"}]
    assert (work["room"], work["outcome"]) == (room["chat_id"], "completed")
    assert set(work["members"]["ids"]) == set(helpers)
    [stop] = [c for c in work["controls"] if c["action"] == "stop"]
    assert stop == {"action": "stop", "target": "ended", "scope": "cascade"}
    assert _record_stop(stop["target"], cascade=True, stop_action_id="tree-stop")["task_id"] == "ended"


def test_an_old_body_gives_way_to_the_fresh_one_when_a_binding_lands(gateway):  # noqa: F811
    """Reads of one real state across its changes: the room an action stands in is the room the NEWEST read proves
    (the publication's older body never holds an address its binding has left), and a resumed helper leaves both."""
    outer, nearer = _nested(gateway, bound=False)  # no task between the helper and its root is bound yet
    first = read_state(gateway)
    [offer] = first["main_attention"]
    assert (offer["project_id"], offer["chat_id"]) == (outer["id"], outer["chat_id"])
    assert _amber(first, outer) == (True, [("action", "atlas-helper")]) and _amber(first, nearer) is None
    bind_task_to_project(gateway.root, "atlas-middle", nearer["id"], origin={"absent": "system"})
    second = read_state(gateway)
    [offer] = second["main_attention"]
    assert (offer["project_id"], offer["chat_id"]) == (nearer["id"], nearer["chat_id"])
    assert _amber(second, nearer) == (True, [("action", "atlas-helper")]) and _amber(second, outer) == (False, [])
    assert second["work_summary"]["turn"] == 1
    gateway.pending.clear()  # the helper is resumed: its row leaves the queue
    third = read_state(gateway)
    assert third["main_attention"] == [] and _amber(third, nearer) is None and _amber(third, outer) == (False, [])
    assert third["work_summary"]["turn"] == 0


def test_the_projection_reads_the_registry_no_more_for_more_helpers(gateway, monkeypatch):  # noqa: F811
    """The strict room rule is warmed once per measurement and the work projection adds no read of its own: nine held
    helpers cost the registry and bindings exactly what one does."""
    from ouroboros import project_admission, store_bindings

    outer, nearer = _nested(gateway)
    counts = {"registry": 0, "bindings": 0, "resolver": 0}
    # Count at the transaction boundary. _read covers single, batched and content reads alike.
    bindings_readers = ("_current", "_read", "revision", "rooms_since")
    for module, name, key in ((project_admission, "_registry_snapshot", "registry"),
                              *((store_bindings, reader, "bindings") for reader in bindings_readers)):
        real = getattr(module, name)

        def counted(*args, _real=real, _key=key, **kwargs):
            if _key != "registry" or kwargs.get("require_known_absence"):
                counts[_key] += 1
            return _real(*args, **kwargs)
        monkeypatch.setattr(module, name, counted)
    real_resolver = projects_registry.RoomResolver

    class CountedResolver(real_resolver):
        def __init__(self, *args, **kwargs):
            counts["resolver"] += 1
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(projects_registry, "RoomResolver", CountedResolver)

    def read():
        # Compare cold publications. A warm legacy reader can borrow the earlier map.
        monkeypatch.setattr(gateway.client.app.state, "state_publication", None, raising=False)
        for key in counts:
            counts[key] = 0
        body = read_state(gateway)
        return dict(counts), body
    one, body = read()
    assert [row["task_id"] for row in body["main_attention"]] == ["atlas-helper"]
    assert all(one.values()), f"each reader is exercised, or the comparison below proves nothing: {one}"
    for index in range(8):
        write_task_result(gateway.root, f"atlas-helper-{index}", "running", chat_id=1, root_task_id="atlas-root",
                          parent_task_id="atlas-parent", delegation_role="subagent")
        _held(gateway, f"atlas-helper-{index}")
    nine, body = read()
    assert len(body["main_attention"]) == 9 and all(row["chat_id"] == nearer["chat_id"] for row in body["main_attention"])
    assert sorted(item["task_id"] for item in body["rooms"][str(nearer["chat_id"])]["turn"]) == sorted(
        row["task_id"] for row in body["main_attention"]), "every one of them stands in the proven room"
    assert body["work_summary"]["turn"] == 1, "nine actions of one work: the work is counted once, as when they stood in its turn"
    assert nine == one, "nothing multiplies by helpers"


# ---- census-shaped rows answered by both halves of one measurement ------------------------------------------------

def row(task_id, phase="working", **extra):
    return {"activity_id": task_id, "phase": phase, "kind": "managed_task", "chat_id": extra.pop("chat_id", 1),
            "task_attempt": 1, "started_at": extra.pop("started_at", 100.0), **extra}


def parked(task_id, **extra):
    """A parked row only its owner's Resume continues, addressed to Main unless ``extra`` says otherwise."""
    return row(task_id, "budget_paused", pause_cause=extra.pop("pause_cause", "budget"), can_resume=True,
               cancelable=extra.pop("cancelable", True), **extra)


WAIT = {"wait_id": "w1", "state": "waiting", "task_attempt": 1, "revision": 2, "reason": "auth",
        "requires_owner_action": True}


@pytest.fixture
def adapter(monkeypatch):
    """The projection's custody and upkeep reads answered empty, as the adapter's own tests do."""
    monkeypatch.setattr(wp, "_open_runs", lambda drive_root, state=None: {})
    monkeypatch.setattr(wp, "_inflight_upkeep", lambda drive_root, known: [])


def answer(root, rows, raw=None, *, bindings_complete=True, measured=True):
    """What ``/api/state`` builds from these census rows: the one measurement (``main_decisions_snapshot``) and the work
    projection that places its owner turn by that measurement (``measured``), or by the census rows alone (as before)."""
    verdicts = {}
    decisions = main_decisions_snapshot(root, rows, {}, bindings_complete=bindings_complete, verdicts=verdicts)
    works = wp.works_snapshot(root, rows, raw or {}, complete=bindings_complete,
                              questions=decisions["current_questions"], verdicts=verdicts if measured else None)
    return decisions, works, verdicts


def test_a_healthy_main_without_a_project_says_what_it_said(tmp_path, adapter):
    """No Project, readable bindings: Main's work, its questions and its actions are placed at Main by both halves of
    the measurement, so the measured projection is the very body the census rows alone gave."""
    write_task_result(tmp_path, "survey", STATUS_RUNNING, chat_id=1, root_task_id="survey")
    record_asked(tmp_path, "survey", quiz_id="scope", question="The whole folder?", options=["Yes", "No"], chat_id=1)
    record_publication(tmp_path, "survey", "scope", 1)
    rows = [parked("survey"), row("digest", model_waits={"w1": WAIT}), row("quiet")]
    decisions, measured, verdicts = answer(tmp_path, rows)
    _decisions, census_only, _ = answer(tmp_path, rows, measured=False)
    assert decisions["main_attention_complete"] is True and decisions["current_questions_complete"] is True
    assert {task: (verdict["state"], verdict["room"]) for task, verdict in verdicts.items()} == {
        "survey": ("offered", 1), "digest": ("offered", 1)}
    assert measured == census_only
    main = measured["rooms"]["1"]
    assert main["amber"] is True
    assert sorted((item["kind"], item["task_id"], item.get("wait_id") or item.get("quiz_id") or "") for item in main["turn"]) == [
        ("action", "digest", "w1"), ("action", "survey", ""), ("open_question", "survey", "scope")]
    assert measured["work_summary"]["turn"] == 2 and measured["works_gaps"] == []


def test_a_rooms_independent_questions_and_actions_survive_a_moved_action(tmp_path, adapter):
    """The root's own question and its Project's other work's action stay where they were while a nested helper's action
    leaves for the room the strict rule proved: nothing vanishes, and one work is one wait in the tray."""
    outer = create_project(tmp_path, "outer-room", name="Outer room")
    nearer = create_project(tmp_path, "nearer-room", name="Nearer room")
    _chain(tmp_path, nearer)
    bind_task_to_project(tmp_path, "atlas-root", outer["id"], origin={"absent": "system"})
    record_asked(tmp_path, "atlas-root", quiz_id="pick", question="Which one?", options=["A", "B"], chat_id=outer["chat_id"])
    record_publication(tmp_path, "atlas-root", "pick", outer["chat_id"])
    write_task_result(tmp_path, "side-work", STATUS_RUNNING, chat_id=nearer["chat_id"], project_id=nearer["id"])
    rows = [row("atlas-root", chat_id=outer["chat_id"], project_id=outer["id"]),
            parked("atlas-helper", chat_id=outer["chat_id"], project_id=outer["id"], pause_cause="restart", cancelable=False,
                   parent_task_id="atlas-parent", root_task_id="atlas-root", delegation_role="subagent"),
            row("side-work", chat_id=nearer["chat_id"], project_id=nearer["id"], model_waits={"w1": WAIT})]
    decisions, body, _ = answer(tmp_path, rows)
    assert decisions["main_attention_complete"] is True and decisions["current_questions_complete"] is True
    assert [(item["task_id"], item["chat_id"]) for item in decisions["main_attention"]] == [
        ("atlas-helper", nearer["chat_id"]), ("side-work", nearer["chat_id"])]
    outer_room, nearer_room = body["rooms"][str(outer["chat_id"])], body["rooms"][str(nearer["chat_id"])]
    assert _turn(outer_room) == [("open_question", "atlas-root")], "its own question stays"
    assert sorted(_turn(nearer_room)) == [("action", "atlas-helper"), ("action", "side-work")]
    assert [item.get("work_id") for item in sorted(nearer_room["turn"], key=lambda item: item["task_id"])] == [None, "side-work"], (
        "the helper's action stands with no work of this room; the room's own work still carries its action")
    assert body["work_summary"]["turn"] == 2, "the root (its question and its helper's action) and the side work: one each"


def test_a_partial_read_advertises_no_address_it_could_not_prove_and_keeps_the_ones_it_could(tmp_path, adapter):
    outer = create_project(tmp_path, "outer-room", name="Outer room")
    nearer = create_project(tmp_path, "nearer-room", name="Nearer room")
    _chain(tmp_path, nearer)
    bind_task_to_project(tmp_path, "atlas-root", outer["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "side-work", STATUS_RUNNING, chat_id=nearer["chat_id"], project_id=nearer["id"])
    rows = [row("atlas-root", chat_id=outer["chat_id"], project_id=outer["id"]),
            parked("atlas-helper", chat_id=outer["chat_id"], project_id=outer["id"], pause_cause="restart", cancelable=False,
                   parent_task_id="atlas-parent", root_task_id="atlas-root", delegation_role="subagent"),
            parked("side-work", chat_id=nearer["chat_id"], project_id=nearer["id"])]
    decisions, body, verdicts = answer(tmp_path, rows, bindings_complete=False)
    assert decisions["main_attention_complete"] is False
    assert [item["task_id"] for item in decisions["main_attention"]] == ["side-work"]
    assert verdicts["atlas-helper"] == {"state": "unconfirmed"} and verdicts["side-work"]["state"] == "offered"
    assert body["rooms"][str(outer["chat_id"])]["amber"] is False, "the root's room is no proof of the helper's"
    assert _turn(body["rooms"][str(nearer["chat_id"])]) == [("action", "side-work")], (
        "a row at its own registered room needs no ancestry: it stays advertised")
    assert body["works_gaps"] == [{"reason": "owner_action_unconfirmed", "task_id": "atlas-helper"}]
    # Without the measurement the census rows decide, as before: the provisional room lights.
    _decisions, census_only, _ = answer(tmp_path, rows, bindings_complete=False, measured=False)
    assert census_only["rooms"][str(outer["chat_id"])]["amber"] is True and census_only["works_gaps"] == []


def test_rooms_the_measurement_does_not_cover_keep_what_the_census_says(tmp_path, adapter):
    """Work in a chat that is neither Main nor a registered Project is another room's: the measurement never offers
    its action (and says nothing of it), so the room's own turn stands as the census gives it."""
    other = create_project(tmp_path, "other-room", name="Other room")
    rows = [parked("hidden-work", chat_id=0), parked("foreign-work", chat_id=9),
            parked("contextual", chat_id=9, project_id=other["id"])]
    decisions, measured, verdicts = answer(tmp_path, rows)
    _decisions, census_only, _ = answer(tmp_path, rows, measured=False)
    assert decisions["main_attention"] == [] and decisions["main_attention_complete"] is True
    assert {task: verdict["state"] for task, verdict in verdicts.items()} == {
        "hidden-work": "elsewhere", "foreign-work": "elsewhere", "contextual": "elsewhere"}
    assert measured == census_only
    assert [measured["rooms"][chat]["amber"] for chat in ("0", "9")] == [True, True]
    assert measured["work_summary"]["turn"] == 3 and measured["works_gaps"] == []


def test_scope_without_an_action_address_is_a_stable_gap_until_bound(gateway, monkeypatch):  # noqa: F811
    from ouroboros import utils

    monkeypatch.setattr(utils, "_RACY_NS", 0)
    project = create_project(gateway.root, "garden")
    for tid, address in (("missing", {}), ("hidden", {"chat_id": 0})):
        write_task_result(gateway.root, tid, STATUS_RUNNING, project_id=project["id"], **address)
        gateway.running[tid] = {"attempt": 1, "task": {"id": tid, "project_id": project["id"],
                                                       "model_waits": {"w1": WAIT}, **address}}

    first = read_state(gateway)
    publisher = gateway.client.app.state.state_publication
    held = publisher.held
    assert not first["main_attention"] and not first["main_attention_complete"]
    assert first["main_attention_gaps"] == [{"reason": "action_room_unknown", "task_id": "missing"}]
    assert first["works_gaps"] == [{"reason": "owner_action_unconfirmed", "task_id": "missing"}]
    assert _turn(first["rooms"]["0"]) == [("action", "hidden")]
    # Only the proven turn counts. An action gap must not erase the known activity summary.
    assert first["work_summary"]["confirmed"] and first["work_summary"]["turn"] == 1
    assert read_state(gateway)["main_attention_gaps"] == first["main_attention_gaps"]
    assert publisher.held is held
    bind_task_to_project(gateway.root, "missing", project["id"], origin={"absent": "system"})
    placed = read_state(gateway)
    assert placed["main_attention_complete"] and not placed["main_attention_gaps"]
    assert _amber(placed, project) == (True, [("action", "missing")])


def test_missing_handoffs_keep_live_waits_and_exclude_parks_and_hidden_rows(tmp_path):
    project = create_project(tmp_path, "other-room")
    actors = [row("live", model_waits={"w1": WAIT}), parked("park"), row("hidden", chat_id=0),
              row("contextual", chat_id=9, project_id=project["id"])]
    reads = {"details": [(actor, {"unavailable": True, "invalid": True}) for actor in actors]}
    body = main_decisions_snapshot(tmp_path, actors, {}, question_reads=reads)
    assert body["main_attention_gaps"] == [{"reason": "model_wait_action_unknown", "task_id": "live"}]
    live, park = body["main_attention"]
    assert live["model_waits"] == {"w1": WAIT} and park["can_resume"]
    assert not reads, "stored damage is a gap at this revision"


def _miss_signed_read_once(monkeypatch, only=None):
    from ouroboros import task_store

    read, missed = task_store.read_document, set()

    def flaky_read(root, task_id, **kwargs):
        if kwargs.get("signed") and task_id not in missed and (only is None or task_id == only):
            missed.add(task_id)
            raise OSError("signed document temporarily unavailable")
        return read(root, task_id, **kwargs)

    monkeypatch.setattr(task_store, "read_document", flaky_read)


@pytest.mark.parametrize("live", [False, True], ids=["handoff-only", "also-live"])
def test_unread_helper_wait_follows_the_nearer_binding_and_recovers(gateway, monkeypatch, live):  # noqa: F811
    from ouroboros import utils
    from ouroboros.model_wait import mutate_wait

    monkeypatch.setattr(utils, "_RACY_NS", 0)
    outer, nearer = _nested(gateway)
    _change_registration(gateway, outer, remove=True)
    helper = gateway.pending.pop()
    del helper["_budget_pause_hold"]
    if live:
        helper["model_waits"] = {"w1": WAIT}
    gateway.running["atlas-helper"] = {"task": helper, "attempt": 1, "started_at": 1.0}
    mutate_wait(gateway.root, "atlas-helper", "w1", lambda _: WAIT)
    _miss_signed_read_once(monkeypatch, "atlas-helper")
    partial = gateway.client.get("/api/state?view=compact").json()
    publisher = gateway.client.app.state.state_publication
    failed = publisher.held
    assert not partial["main_attention_complete"] and not failed.census_reusable
    assert partial["main_attention_gaps"] == [{"reason": "model_wait_action_unknown", "task_id": "atlas-helper"}]
    fresh = gateway.client.get("/api/state?view=compact").json()
    assert publisher.held.key == failed.key and fresh["main_attention_complete"] and not fresh["main_attention_gaps"]
    [offer] = fresh["main_attention"]
    assert (offer["task_id"], offer["chat_id"]) == ("atlas-helper", nearer["chat_id"])
    assert offer["model_waits"] == {"w1": WAIT}
    assert _amber(partial, outer) == _amber(fresh, outer) == (False, [])
    assert _amber(fresh, nearer) == (True, [("action", "atlas-helper")])
    assert _amber(partial, nearer) == (_amber(fresh, nearer) if live else None)
    assert [(item["chat_id"], item["model_waits"]) for item in partial["main_attention"]] == (
        [(nearer["chat_id"], {"w1": WAIT})] if live else [])


def test_transient_signed_doc_gap_keeps_project_live_wait_turn_without_weakening_unknown(tmp_path, monkeypatch, adapter):
    from ouroboros.gateway import state as gateway_state

    project = create_project(tmp_path, "live-room", name="Live room")
    control = create_project(tmp_path, "control-room", name="Control room")
    for tid, room in (("live", project), ("gap", control), ("auto", control), ("unconfirmed", control)):
        write_task_result(tmp_path, tid, STATUS_RUNNING, chat_id=room["chat_id"], project_id=room["id"])
        bind_task_to_project(tmp_path, tid, room["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "park", STATUS_RUNNING, chat_id=1)
    write_task_result(tmp_path, "hidden", STATUS_RUNNING, chat_id=0)
    _miss_signed_read_once(monkeypatch)
    calm = {**WAIT, "wait_id": "w2", "reason": "quota", "requires_owner_action": False}
    ended = {**WAIT, "wait_id": "w3", "state": "resolved"}
    actors = [
        row("live", chat_id=project["chat_id"], project_id=project["id"], model_waits={"w1": WAIT}),
        row("gap", chat_id=control["chat_id"], project_id=control["id"]),
        row("auto", chat_id=control["chat_id"], project_id=control["id"], model_waits={"w2": calm, "w3": ended}),
        row("unconfirmed", "unknown", chat_id=control["chat_id"], project_id=control["id"], model_waits={"w1": WAIT}),
        parked("park"),
        row("hidden", chat_id=0),
    ]
    reads, verdicts = {}, {}
    gateway_state._row_details(tmp_path, actors, {}, True, {}, reads)
    assert all(actor.get("required_question_unavailable") is True for actor in actors)
    decisions = main_decisions_snapshot(tmp_path, actors, {}, verdicts=verdicts, question_reads=reads)
    assert reads == {"unread": True}
    assert decisions["main_attention_gaps"] == [
        {"reason": "model_wait_action_unknown", "task_id": tid} for tid in ("live", "gap", "auto")
    ]
    assert [(item["task_id"], item.get("project_id", ""), item["chat_id"]) for item in decisions["main_attention"]] == [
        ("live", project["id"], project["chat_id"]),
        ("park", "", 1),
    ]
    works = wp.works_snapshot(tmp_path, actors, {}, questions=decisions["current_questions"], verdicts=verdicts)
    by_id = {work["work_id"]: work for work in works["works"]}
    assert _amber(works, project) == (True, [("action", "live")])
    live_work = by_id["live"]
    assert (live_work["activity"], live_work["confirmed"], live_work["release"], live_work["because"], live_work["turn"]) == (
        "unknown", False, "owner", [], [{"kind": "action", "task_id": "live", "wait_id": "w1", "code": "model_access"}],
    )
    assert live_work["members"]["states"]["live"]["confirmed"] is False
    assert _amber(works, control) == (False, [])
    for tid in ("gap", "auto", "unconfirmed"):
        assert (by_id[tid]["activity"], by_id[tid]["confirmed"], by_id[tid]["release"], by_id[tid]["because"],
                by_id[tid]["turn"]) == ("unknown", False, "self", [], []), tid
    assert _turn(works["rooms"]["1"]) == [("action", "park")] and works["rooms"]["0"]["amber"] is False
    assert not works["rooms"][str(project["chat_id"])]["confirmed"]
    assert not works["rooms"][str(control["chat_id"])]["confirmed"]
    assert works["work_summary"]["turn"] == 2 and not works["work_summary"]["confirmed"] and works["works_gaps"] == []
    closed = ws.classify_member(row("closed", "completed", required_question_unavailable=True, model_waits={"w1": WAIT}))
    assert (closed["activity"], closed["confirmed"], closed["release"], closed["turn"]) == ("unknown", False, "self", [])


def test_real_stop_and_review_states_are_nobodys_turn_with_or_without_the_measurement(tmp_path, monkeypatch):
    """The owner's own Pause settling, paused with a review it let finish, and paused: no amber in Main, no action in
    its pill, and the projection the measurement placed is the one the census rows alone gave. Real queue rows, the
    real Pause and its fence; only the review operation's liveness is answered."""
    from ouroboros import owner_pause, review_operation, usage_store
    from ouroboros.gateway import state as gateway_state
    from supervisor.owner_pause_control import request_owner_pause
    from tests._budget_pause_exact_helpers import _install_queue

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    # As at boot, publish the ledger before Pause logs an event. A display read cannot import it.
    usage_store.migrate_from_journal(tmp_path, initialize_journal=True)
    write_task_result(tmp_path, "orbit-root", STATUS_RUNNING, chat_id=1, root_task_id="orbit-root")
    write_task_result(tmp_path, "orbit-child", STATUS_RUNNING, chat_id=1, root_task_id="orbit-root",
                      parent_task_id="orbit-root", delegation_role="subagent")
    workers.RUNNING["orbit-root"] = {"task": {"id": "orbit-root", "type": "task", "chat_id": 1,
                                              "root_task_id": "orbit-root"}, "worker_id": 0, "attempt": 1}
    workers.RUNNING["orbit-child"] = {"task": {"id": "orbit-child", "type": "task", "chat_id": 1,
                                               "root_task_id": "orbit-root", "parent_task_id": "orbit-root",
                                               "delegation_role": "subagent"}, "worker_id": 1, "attempt": 1}

    def body(measured):
        owners, facts, verdicts = [], {}, {}
        gateway_state._chat_activities_snapshot_safe(tmp_path, None, availability={"complete": True},
                                                     decision_owners=owners, work_facts=facts)
        decisions = main_decisions_snapshot(tmp_path, owners, {}, verdicts=verdicts)
        works = wp.works_snapshot(tmp_path, owners, facts, questions=decisions["current_questions"],
                                  verdicts=verdicts if measured else None)
        return decisions, works

    def same_and_quiet(state):
        decisions, works = body(True)
        assert works == body(False)[1], state
        assert decisions["main_attention"] == [] and works["rooms"]["1"]["amber"] is False, state
        assert works["work_summary"]["turn"] == 0 and works["works_gaps"] == [], state
        return works["works"][0]

    assert same_and_quiet("working")["activity"] == "working"
    owner = {"actor": "owner", "text": "", "at": "2026-11-20T00:43:00Z"}
    assert request_owner_pause("orbit-root", request_id="pause", by=owner)["ok"]
    assert same_and_quiet("pause requested")["transition"] == "pausing"
    fence = owner_pause.read_fence(tmp_path, "orbit-root")
    workers.RUNNING.clear()
    with monkeypatch.context() as patch:
        patch.setattr(review_operation, "task_has_live_review_operation",
                      lambda root, task_id, sent_only=False, **_: sent_only)
        owner_pause.set_fence_state(tmp_path, "orbit-root", fence_id=fence["fence_id"], state="paused",
                                    finishing_reviews=["orbit-root", "send-1"])
        reviewing = same_and_quiet("paused, its review finishing")
        assert [tail["code"] for tail in reviewing["tails"]] == ["review_work_finishing"]
    owner_pause.set_fence_state(tmp_path, "orbit-root", fence_id=fence["fence_id"], state="paused", finishing_reviews=[])
    assert same_and_quiet("paused")["activity"] == "paused"
