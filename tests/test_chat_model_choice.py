"""Room choices, the Main chat's own choice, Main's role writer and one-time canonical lead admission.

A chosen primary uses an option-less role from the first plan; a recorded follow
tracks Main live. Every separately started owner root reads its own destination.
"""
from __future__ import annotations

import contextlib
import json
import types

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import config, projects_registry as projects
from ouroboros.composer_cognition import (
    main_chat_choice, model_choice_token, new_room_choice, normalize_model_choice, read_model_choice, saved_choice,
)
from ouroboros.gateway.owner_effort import _write_main_route, api_owner_chat_model
from ouroboros.model_slots import (
    MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, model_role_option, task_model_binding,
    send_processing_preference, task_processing_preference,
)
from ouroboros import route_choice
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated root
from tests import test_processing_tier_choice as tier_choices
from tests.test_processing_tier_choice import (
    CHAT_MODEL, CHAT_PROCESSING, MAIN_CHAT_TIER, ROLES, _binding, _confirmed, _main_model, _main_tier, _registry, _room_pick,
    _room_tier, _shown,
)

tier_room = tier_choices.room  # the same isolated app with tier and state routes

ASTRA = "claudexor::codex=gpt-6-astra"
SOL = "claudexor::codex=gpt-6.1-sol"
LUNA = "claudexor::codex=gpt-6-luna"
OPUS = "anthropic::claude-opus-5-5"
OWNER = {
    "OUROBOROS_MODEL": SOL, "OUROBOROS_MODEL_LIGHT": "openai::light-model", "OUROBOROS_MODEL_FALLBACKS": LUNA,
    # Main's own pins, processing and window: none of them may reach a route the room chose for itself.
    "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "acc-main", "fallback": ["acc-fallback"]}),
    "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({"main": "standard", "fallback": ["economy"]}),
    "OUROBOROS_MODEL_CONTEXT_WINDOWS": json.dumps({"main": 123456, "fallback": [654321]}),
}
CHOSEN = {"kind": "model", "model": ASTRA, "use_local": False}
LEAD = {"source": "room", "model": ASTRA, "use_local": False}
FIRST = {"kind": "model", "model": SOL, "use_local": False}  # what a room made while Main is SOL starts with
FIRST_LEAD = {"source": "room", "model": SOL, "use_local": False, "copied": True}
LONG_ROUTE = "openai-compatible@work::my/" + "m" * 400  # a route Settings keeps as typed, however long
MAIN_CHAT = {"scope": "main_chat"}  # how a composer write names the Main chat; a room is named by its project_id
TOOL = {"surface": "tool", "actor": "ouroboros", "actor_task_id": "task"}


@pytest.fixture
def room(isolated_runtime, monkeypatch):  # noqa: F811 -- the imported fixture, used by name
    from supervisor import workers

    monkeypatch.setattr(workers, "WORKERS", {0: types.SimpleNamespace()})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(workers, "_worker_pool_execution_state",
                        lambda *_a, **_kw: {"available": True, "disabled_reason": "", "worker_count": 1})
    save_owner(OWNER)
    for pid in ("alpha", "beta"):
        projects.create_project(isolated_runtime, pid, origin="owner_ui")
    app = Starlette(routes=[Route("/api/owner/chat-model", api_owner_chat_model, methods=["POST"])])
    app.state.drive_root = isolated_runtime
    return isolated_runtime, TestClient(app)


def _saved() -> dict:
    return json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def fast_room(tier_room):
    root, client = tier_room
    chosen = _main_tier(client, "fast", _binding())
    assert chosen.is_success, chosen.text
    return root, client


def _registry_row(root, pid: str) -> dict:
    data = json.loads((root / "state/projects.json").read_text(encoding="utf-8"))
    return next(row for row in data["projects"] if row["id"] == pid)


def test_the_choice_is_checked_by_the_route_grammar_never_by_a_catalog():
    assert normalize_model_choice("") == normalize_model_choice(None) == {"kind": "main"}
    # An unlisted model, a named connection and a bare OpenRouter id are routes like any other.
    # ``claudexor@x::`` names where a subscription model runs (a remote engine): a route like any other.
    for model in ("claudexor::codex=gpt-7-unreleased", "claudexor@x::codex=m", "openai-compatible@work::my/model",
                  "vendor/model"):
        assert normalize_model_choice({"kind": "model", "model": f" {model} "}) == {"kind": "model", "model": model, "use_local": False}
    assert normalize_model_choice({"kind": "model", "model": "qwen3 (local)"}) == {"kind": "model", "model": "qwen3", "use_local": True}
    # A choice that states the network lane keeps a trailing label as its id's own text; one stating the local lane,
    # or no lane, reads it as that lane.
    for model in ("openai-compatible@work::my/model (local)", "claudexor@x::codex=m (local)"):
        assert normalize_model_choice({"kind": "model", "model": model, "use_local": False}) == {
            "kind": "model", "model": model, "use_local": False}
    assert normalize_model_choice({"kind": "model", "model": "qwen3 (local)", "use_local": True})["model"] == "qwen3"
    # A subscription's id is never local, labelled or not: refused on its first reading, never stored for the next.
    labelled = [{"kind": "model", "model": f"{model} (local)", **lane} for model in (ASTRA, "claudexor@x::codex=m")
                for lane in ({}, {"use_local": True})]
    for bad in ({"kind": "fallback"}, {"kind": "pin"}, {"kind": "model", "model": ""}, {"kind": "model", "model": "claudexor::codex"},
                {"kind": "model", "model": "claudexor@X Y::codex=m"}, {"kind": "model", "model": "a\nb"},
                {"kind": "model", "model": ASTRA, "use_local": True}, {"kind": "model", "model": ASTRA, "use_local": "yes"},
                *labelled, "not json", [CHOSEN]):
        with pytest.raises(ValueError):
            normalize_model_choice(bad)


def test_the_main_chat_and_each_project_keep_their_own_choice(room):
    root, client = room
    reply = client.post("/api/owner/chat-model", json={"kind": "model", "model": ASTRA, **MAIN_CHAT})
    assert reply.status_code == 200, reply.text
    said = reply.json()
    assert list(said.pop("media_recipients")) == [f"{ASTRA}|0|model"], "an original's recipient, by this choice's kind"
    assert said.pop("processing_target")
    assert said == {"ok": True, "project_id": "", "model_choice": CHOSEN,
                    "processing_choice": "", "processing_choice_copied": False,
                    "previous_model_choice": {"kind": "main"}, "choice_token": model_choice_token("", CHOSEN)}
    saved = _saved()
    # The Main chat's own key: Main the role keeps its model, pin, tier and window, and so does every other role.
    assert saved["OUROBOROS_MAIN_CHAT_MODEL"] == ASTRA
    assert saved["OUROBOROS_MODEL"] == SOL
    for key in ("OUROBOROS_MODEL_ACCOUNTS", "OUROBOROS_MODEL_PROCESSING_PREFERENCES", MODEL_CONTEXT_WINDOWS_KEY):
        assert json.loads(saved[key]) == json.loads(OWNER[key])
    assert saved["OUROBOROS_MODEL_LIGHT"] == "openai::light-model"
    assert saved["OUROBOROS_MODEL_FALLBACKS"] == LUNA
    assert config.get_light_model() == "openai::light-model"
    assert route_choice.configured_references() == {"main": {"model": SOL, "use_local": False}}
    reply = client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    assert reply.status_code == 200 and reply.json()["model_choice"] == CHOSEN
    assert reply.json()["choice_token"] == model_choice_token("alpha", CHOSEN) != model_choice_token("", CHOSEN)
    assert _registry_row(root, "alpha")["model_choice"] == CHOSEN
    assert _registry_row(root, "beta")["model_choice"] == FIRST, "another room keeps the model it started with"
    assert read_model_choice(root) == {"kind": "main"}
    assert read_model_choice(root, "alpha") == CHOSEN
    assert client.post("/api/owner/chat-model", json={"kind": "main", "project_id": "alpha"}).json()["previous_model_choice"] == CHOSEN
    assert "model_choice" not in _registry_row(root, "alpha")
    # Following Main again is a choice of the Main chat too.
    back = client.post("/api/owner/chat-model", json={"kind": "main", **MAIN_CHAT}).json()
    assert (back["model_choice"], back["previous_model_choice"]) == ({"kind": "main"}, CHOSEN)
    assert _saved()["OUROBOROS_MAIN_CHAT_MODEL"] == "" and _saved()["OUROBOROS_MODEL"] == SOL
    # A local model reads back as it was saved, however long its name: its stored label is its locality, never part
    # of the name.
    for name in ("qwen3", "fictional-local/" + "m" * 384):
        local = {"kind": "model", "model": name, "use_local": True}
        reply = client.post("/api/owner/chat-model", json={**local, **MAIN_CHAT})
        assert reply.status_code == 200 and reply.json()["model_choice"] == local, reply.text
        assert _saved()["OUROBOROS_MAIN_CHAT_MODEL"] == f"{name} (local)"
        assert main_chat_choice()["model_choice"] == local, len(name)
        assert saved_choice(root)["choice_token"] == reply.json()["choice_token"]


@pytest.mark.parametrize("network", ["m (local)", "openai-compatible@work::m (local)"])
def test_the_main_chats_text_refuses_a_network_id_ending_in_its_local_label_and_a_room_keeps_it(room, network):
    """The Main chat keeps its model as text whose `` (local)`` label is the lane (``main_chat_route_setting``): a
    network id that itself ends so is refused before anything is written, never answered as saved nor kept as a blank
    that follows Main, so the chat keeps its choice and token. A room keeps the pair; the chat's other routes save."""
    root, client = room
    local = {"kind": "model", "model": "m", "use_local": True}
    first = client.post("/api/owner/chat-model", json={**local, **MAIN_CHAT})
    assert first.status_code == 200, first.text
    before, pair = _saved(), {"kind": "model", "model": network, "use_local": False}
    reply = client.post("/api/owner/chat-model", json={**pair, **MAIN_CHAT})
    assert reply.status_code == 400, reply.text
    assert (reply.json()["saved"], reply.json()["code"]) == (False, "chat_model_invalid")
    assert _saved() == before and main_chat_choice()["model_choice"] == local
    assert saved_choice(root)["choice_token"] == first.json()["choice_token"]
    reply = client.post("/api/owner/chat-model", json={**pair, "project_id": "alpha"})
    assert reply.status_code == 200 and _registry_row(root, "alpha")["model_choice"] == pair, reply.text
    api = {"kind": "model", "model": network.removesuffix(" (local)"), "use_local": False}
    reply = client.post("/api/owner/chat-model", json={**api, **MAIN_CHAT})
    assert reply.status_code == 200 and main_chat_choice()["model_choice"] == api, reply.text


def test_unconfirmed_main_fast_never_seeds_a_subscription_room(tier_room):
    root, client = tier_room
    config.SETTINGS_PATH.write_text(json.dumps({**OWNER, ROLES: '{"main":"fast"}'}), encoding="utf-8")
    assert not client.get("/api/state").json()["processing_tiers"]["main"]
    assert not send_processing_preference({}, SOL, False, "main")
    row = projects.create_project(root, "legacy", origin="owner_ui")
    assert row["model_choice"] == FIRST
    assert not {"processing_choice", "processing_choice_copied", "processing_accelerated"} & row.keys()


def test_a_new_room_copies_only_the_confirmed_remote_main_recipient(tier_room):
    from ouroboros.model_slots import send_processing_options
    from ouroboros.remote_placement import processing_recipient
    from tests._remote_recipient_fixtures import ENGINE, STORE_AGAIN, THERE, _settings, _write
    from tests._task_settings_helpers import save_role_choices

    root, _ = tier_room
    before = _settings(THERE, **{ROLES: {"main": "fast"}})
    _write(before)
    save_role_choices({"main": (THERE, False)})
    recipient = processing_recipient(ENGINE, before)
    row = projects.create_project(root, "remote", settings=before)
    assert recipient and row["processing_accelerated"] == {
        "tier": "fast", "chosen_on": [THERE, False], "recipient": recipient, "generation": 0}
    work = {"id": "admitted", "project_id": "remote"}
    route_choice.capture_lead(work, root, admitted=True, project=row, settings=before)
    assert work["metadata"]["processing"] == _room_tier(THERE, recipient=recipient)
    assert send_processing_options(work["metadata"], THERE, False, "lead") == {
        "processing_preference": "fast", "processing_connection": ("remote:" + recipient, "")}
    _write(_settings(THERE, trust=STORE_AGAIN, **{ROLES: {"main": "fast"}}))
    save_role_choices({"main": (THERE, False)})
    assert processing_recipient(ENGINE) != recipient
    assert "processing_accelerated" not in new_room_choice(before)
    assert not send_processing_preference(work["metadata"], THERE, False, "lead")


def test_remote_main_chat_ultrafast_keeps_the_exact_profile_and_recipient_on_the_card(tier_room, monkeypatch):
    from ouroboros import owner_model
    from ouroboros.composer_cognition import chat_consent_word
    from ouroboros.lead_fact import processing_fields
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.remote_placement import processing_recipient
    from ouroboros.task_results import write_task_result
    from supervisor.conversation_lane import handle_direct_turn_bound
    from tests._remote_recipient_fixtures import ENGINE, STORE_AGAIN, THERE, _grant, _settings, _write

    root, _ = tier_room
    settings = _settings(THERE, grants=[_grant("main")], OUROBOROS_MODEL_ACCOUNTS={"main": "pinned"})
    digest = processing_recipient(ENGINE, settings)
    route = [THERE, False, "pinned"]
    settings[MAIN_CHAT_TIER] = "ultrafast@" + chat_consent_word(route, digest)
    _write(settings)
    task = {"id": "turn"}
    route_choice.capture_lead(task, root, admitted=True, settings=settings)
    expected = {"source": "room", "bound_tier": "ultrafast", "route": route, "recipient": digest}
    assert digest and task["metadata"]["processing"] == expected
    row = {"id": "turn"}
    frame = {"task_id": "turn", "facts": task["metadata"]}
    handle_direct_turn_bound(json.loads(json.dumps(frame)), types.SimpleNamespace(RUNNING={"turn": {"task": row}}))
    assert row["metadata"]["processing"] == expected
    lead = {"basis": "main", "model": THERE, "use_local": False}
    assert processing_fields(row, lead)["processing"] == {
        "choice": "ultrafast", "source": "room", "bound": True, "resolved": "ultrafast"}

    # Moving the same work to a Project does not adopt that room's model or tier.
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: types.SimpleNamespace(broadcast=lambda frame: None))
    moved = move_task_to_project(root, "turn", "alpha", origin={"absent": "mid_task_no_origin"},
                                 basis=placement_basis(root, "turn", "alpha"), running={}, pending=[row])
    assert row["project_id"] == "alpha"
    route_choice.capture_lead(row, root, admitted=True, project=moved["project"], settings=settings)
    assert row["metadata"]["lead"] == {"source": "main"} and row["metadata"]["processing"] == expected
    write_task_result(root, "turn", "running", metadata=row["metadata"], project_id="alpha")
    ctx = types.SimpleNamespace(drive_root=root, task_id="turn", task_metadata={})
    for change in ({"OUROBOROS_MODEL_ACCOUNTS": {"main": "other"}},
                   _settings(THERE, trust=STORE_AGAIN, grants=[_grant("main", store=STORE_AGAIN)])):
        _write({**settings, **change})
        owner_model.apply_current(ctx)
        assert ctx.task_metadata["processing"] == expected
        assert processing_fields(row, lead)["processing"] == {"choice": "", "withheld": "ultrafast", "resolved": ""}
        assert send_processing_preference(ctx.task_metadata, THERE, False, "main") == ""
    _write(settings)
    assert send_processing_preference(ctx.task_metadata, THERE, False, "main") == "ultrafast"


def test_a_new_room_starts_with_the_model_new_work_in_main_would_run_on(fast_room):
    root, client = fast_room
    # The Main chat follows Main: the room starts with Main's route by name AND copies Main's visible ordinary tier once (2A).
    projects.create_project(root, "from-main", origin="owner_ui")
    row = _registry_row(root, "from-main")
    assert (row["model_choice"], row["model_choice_copied"]) == (FIRST, True)
    assert (row["processing_choice"], row["processing_choice_copied"]) == ("", True)
    assert row["processing_accelerated"] == {"tier": "fast", "chosen_on": [SOL, False], "generation": 0}
    # The Main chat's own tier overrides Main's when set.
    save_owner({**OWNER, "OUROBOROS_MAIN_CHAT_PROCESSING": "economy"})
    projects.create_project(root, "tiered", origin="owner_ui")
    row = _registry_row(root, "tiered")
    assert (row["model_choice"], row["model_choice_copied"], row["processing_choice"]) == (FIRST, True, "economy")
    # A model saved for the Main chat itself is what new work there runs on; the rooms that exist keep theirs.
    save_owner({**OWNER, "OUROBOROS_MAIN_CHAT_MODEL": "local-model (local)", "OUROBOROS_MAIN_CHAT_PROCESSING": "economy"})
    projects.create_project(root, "copied", origin="owner_ui")
    row = _registry_row(root, "copied")
    local = {"kind": "model", "model": "local-model", "use_local": True}
    assert (row["model_choice"], row["model_choice_copied"], row["processing_choice"]) == (local, True, "economy")
    rows = {row["id"]: row["model_choice"] for row in projects.projects_summary(root, limit=10)}
    assert rows == {**dict.fromkeys(("alpha", "beta", "from-main", "tiered"), FIRST), "copied": local}
    # Work in that room runs on the model it started with and says so in its route, its card's fact and the words
    # about it: nobody chose it there. The Main chat's own choice, made on purpose, is told apart from it.
    from ouroboros import lead_fact

    copy = {"source": "room", "model": "local-model", "use_local": True, "copied": True}
    work, in_main = {"id": "in-the-copy", "project_id": "copied"}, {"id": "in-main"}
    for task in (work, in_main):
        route_choice.capture_lead(task, root)
    assert work["metadata"]["lead"] == copy == route_choice.lead_snapshot({**copy, "extra": 1})
    assert in_main["metadata"]["lead"] == {"source": "room", "model": "local-model", "use_local": True}
    assert lead_fact.project_lead(task=work, queued=True) == {"model": "local-model", "use_local": True, "basis": "room", "copied": True}
    assert "copied" not in lead_fact.project_lead(task=in_main, queued=True)
    assert lead_fact.chooser_words("room", copy) == "the initial model of this room; my human did not choose it here"
    assert lead_fact.chooser_words("room", in_main["metadata"]["lead"]) == "this chat's model when the work started"
    assert "copied" not in route_choice.lead_snapshot({**copy, "source": "owner"}), "only a room's model is a copy"
    # The Main chat's later choice reaches no room that exists; a pick in the room makes its model the owner's own,
    # and so does picking the very model it started with.
    client.post("/api/owner/chat-model", json={**CHOSEN, **MAIN_CHAT})
    assert _registry_row(root, "copied")["model_choice"]["model"] == "local-model"
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "copied"})
    assert "model_choice_copied" not in _registry_row(root, "copied")
    chosen = {"id": "after-the-pick", "project_id": "copied"}
    route_choice.capture_lead(chosen, root)
    assert chosen["metadata"]["lead"] == LEAD and lead_fact.chooser_words("room", LEAD) == "this chat's model when the work started"
    client.post("/api/owner/chat-model", json={**FIRST, "project_id": "from-main"})
    row = _registry_row(root, "from-main")
    assert row["model_choice"] == FIRST and "model_choice_copied" not in row


def test_a_room_keeps_the_model_it_started_with_until_its_owner_follows_main_there(fast_room):
    root, client = fast_room
    projects.create_project(root, "orchard", origin="owner_ui")  # made while Main is SOL
    admitted = {"id": "before", "project_id": "orchard"}
    route_choice.capture_lead(admitted, root)
    save_owner({**OWNER, "OUROBOROS_MODEL": OPUS})
    after = {"id": "after", "project_id": "orchard"}
    route_choice.capture_lead(after, root)
    for task in (admitted, after):  # the room's own route: Auto, its own window, and the ordinary tier copied once at creation
        assert task["metadata"]["lead"] == FIRST_LEAD
        assert task_model_binding({"task_metadata": task["metadata"]}) == ("lead", "")
        assert send_processing_preference(task["metadata"], SOL, False, "lead") == "fast"
    # Following Main is the owner's choice there; the copied tier drops in one tap and new work moves with Main again.
    assert client.post("/api/owner/chat-model", json={"kind": "main", "project_id": "orchard"}).status_code == 200
    assert not {"model_choice", "model_choice_copied", "processing_choice", "processing_choice_copied"} & set(_registry_row(root, "orchard"))
    follower = {"id": "follower", "project_id": "orchard"}
    route_choice.capture_lead(follower, root)
    assert follower["metadata"]["lead"] == {"source": "main"}
    assert task_model_binding({"task_metadata": follower["metadata"]}) == ("main", None)
    assert read_model_choice(root, "orchard") == {"kind": "main"}
    # Pinning the model it follows is a choice like any other: the next Main reaches the room no more.
    client.post("/api/owner/chat-model", json={"kind": "model", "model": OPUS, "project_id": "orchard"})
    save_owner({**OWNER, "OUROBOROS_MODEL": LUNA})
    pinned = {"id": "pinned", "project_id": "orchard"}
    route_choice.capture_lead(pinned, root)
    assert pinned["metadata"]["lead"] == {"source": "room", "model": OPUS, "use_local": False}
    for task, lead in ((admitted, FIRST_LEAD), (after, FIRST_LEAD), (follower, {"source": "main"})):
        route_choice.capture_lead(task, root)
        assert task["metadata"]["lead"] == lead, "admitted work keeps the lead it was admitted with"


def test_a_room_started_on_mains_model_takes_none_of_mains_binding_until_it_follows_main(fast_room):
    """Main's pinned account and manual window stay Main's (Auto + own window in the room), while Main's visible
    ordinary tier is copied once at creation (2A) and does not move with Main until the room follows Main."""
    from ouroboros.context_fit import _context_route

    root, client = fast_room
    projects.create_project(root, "seeded", origin="owner_ui")

    def binding(project_id):
        task = {"id": f"in-{project_id or 'main'}", "project_id": project_id}
        route_choice.capture_lead(task, root)
        route, settings = _context_route({"metadata": task["metadata"]})
        return (route["model"], route["options"]["credential_profile_id"],
                model_role_option(MODEL_CONTEXT_WINDOWS_KEY, route["model_role"], settings=settings),
                send_processing_preference(task["metadata"], route["model"], False, route["model_role"]))

    assert binding("") == (SOL, "acc-main", 123456, "fast")
    assert binding("seeded") == (SOL, "", 0, "fast")
    save_owner({**OWNER, MODEL_PROCESSING_PREFERENCES_KEY: json.dumps({"main": "economy"})})
    assert binding("") == (SOL, "acc-main", 123456, "economy")
    assert binding("seeded") == (SOL, "", 0, "fast")  # frozen copy stays independent of Main
    client.post("/api/owner/chat-model", json={"kind": "main", "project_id": "seeded"})
    assert binding("seeded") == binding("")


@pytest.mark.parametrize("main,choice", [
    ({"OUROBOROS_MODEL": "openai-compatible@work::my/model"}, "openai-compatible@work::my/model"),
    ({"OUROBOROS_MODEL": "claudexor@x::codex=m"}, "claudexor@x::codex=m"),
    ({"OUROBOROS_MODEL": "qwen3", "USE_LOCAL_MAIN": True}, ("qwen3", True)),
    ({"OUROBOROS_MODEL": "qwen3 (local)"}, ("qwen3", True)),
    # Under an unchecked box a headed id that itself ends in the label is a network id (``parse_model_route``).
    ({"OUROBOROS_MODEL": "openai-compatible@work::my/model (local)"}, "openai-compatible@work::my/model (local)"),
    ({"OUROBOROS_MODEL": "claudexor@x::codex=m (local)"}, "claudexor@x::codex=m (local)"),
    ({"OUROBOROS_MODEL": "openai/gpt-6.1", "OPENAI_API_KEY": "sk-test-not-a-real-key"}, "openai::gpt-6.1"),
    ({"OUROBOROS_MODEL": ""}, config.SETTINGS_DEFAULTS["OUROBOROS_MODEL"]),
    ({"OUROBOROS_MODEL": LONG_ROUTE}, LONG_ROUTE),
])
def test_a_new_room_names_mains_effective_route(room, main, choice):
    """The resolver every route consumer shares names it: a named connection, the local lane, the one provider a key
    reaches, the shipped default. Settings bounds no route's length, so neither does a room or a lead. The lane it
    states is kept beside the model through the room's row to the first work's binding, never read again from the
    text: on its own Auto account."""
    from ouroboros.model_slots import route_binding
    from ouroboros.provider_models import provider_for_model

    root, _client = room
    save_owner({**{key: value for key, value in OWNER.items() if key != "OUROBOROS_MODEL"}, **main})
    projects.create_project(root, "orchard", origin="owner_ui")
    row = _registry_row(root, "orchard")
    model, use_local = choice if isinstance(choice, tuple) else (choice, False)
    assert row["model_choice"] == {"kind": "model", "model": model, "use_local": use_local} and row["model_choice_copied"] is True
    work = {"id": "work", "project_id": "orchard"}
    route_choice.capture_lead(work, root)
    assert work["metadata"]["lead"] == {"source": "room", "model": model, "use_local": use_local, "copied": True}
    assert task_model_binding({"task_metadata": work["metadata"]}) == ("lead", "")
    assert route_binding(model, use_local, "lead") == (model, use_local, "")
    assert (provider_for_model(model, use_local=use_local) == "local") is use_local


@pytest.mark.parametrize("model", ["claudexor::codex", "vendor/a\nb"])
def test_a_main_whose_route_is_no_model_choice_leaves_a_new_room_following_it(model):
    assert new_room_choice({"OUROBOROS_MODEL": model, "OUROBOROS_MAIN_CHAT_PROCESSING": "economy"}) == {
        "processing_choice": "economy", "processing_choice_copied": True,
    }
    assert not new_room_choice({"OUROBOROS_MODEL": model, "OUROBOROS_MAIN_CHAT_PROCESSING": "fast"})


def test_a_room_made_while_main_runs_locally_keeps_that_model_when_mains_local_box_is_cleared(room):
    """Main's subscription route with its Local box runs the configured local model (``llm_local``): a new room fixes
    that model by the name the catalog's Local row gives it, so clearing the box later moves Main alone."""
    root, _client = room
    local = {**OWNER, "LOCAL_MODEL_SOURCE": "Qwen/Qwen3-8B-GGUF", "LOCAL_MODEL_FILENAME": "qwen3-8b-q4_k_m.gguf"}
    save_owner({**local, "USE_LOCAL_MAIN": True})
    projects.create_project(root, "orchard", origin="owner_ui")
    assert _registry_row(root, "orchard").get("model_choice") == {"kind": "model", "model": "qwen3-8b-q4_k_m.gguf", "use_local": True}
    save_owner({**local, "USE_LOCAL_MAIN": False})
    work = {"id": "work", "project_id": "orchard"}
    route_choice.capture_lead(work, root)
    assert work["metadata"]["lead"] == {"source": "room", "model": "qwen3-8b-q4_k_m.gguf", "use_local": True, "copied": True}


def test_a_room_takes_its_first_model_from_one_settings_read_before_the_registry_lock(room, monkeypatch):
    root, _client = room
    held, reads = [], []
    lock, load = projects._file_write_lock, config.load_settings

    @contextlib.contextmanager
    def locked(*args, **kwargs):
        with lock(*args, **kwargs):
            held.append(args)
            try:
                yield
            finally:
                held.pop()

    def counted(*args, **kwargs):
        assert not held, "settings are never read while the registry is held"
        reads.append(1)
        return load(*args, **kwargs)

    monkeypatch.setattr(projects, "_file_write_lock", locked)
    monkeypatch.setattr(config, "load_settings", counted)
    projects.create_project(root, "orchard", origin="owner_ui")
    assert len(reads) == 1
    monkeypatch.undo()
    assert _registry_row(root, "orchard")["model_choice"] == FIRST


def test_an_unreadable_settings_document_refuses_only_a_new_room(room):
    """A settings document that is there but cannot be read leaves a new room's first model unknown, so none is
    guessed into it: that registration refuses and writes no row, while a room that exists replays as it is. Once
    the document reads again the same id registers on its model; with no document the defaults are the settings."""
    from ouroboros.settings_integrity import SettingsDocumentUnknown

    root, _client = room
    alpha, saved = _registry_row(root, "alpha"), config.SETTINGS_PATH.read_bytes()
    config.SETTINGS_PATH.write_text("{not json", encoding="utf-8")
    with pytest.raises(SettingsDocumentUnknown):
        projects.create_project(root, "orchard", origin="owner_ui")
    assert projects.get_project(root, "orchard") is None, "no row, so no guessed default"
    assert projects.create_project(root, "alpha", origin="owner_ui")["created"] is False
    assert _registry_row(root, "alpha") == alpha, "a replay reads no settings and changes nothing"
    config.SETTINGS_PATH.write_bytes(saved)
    assert projects.create_project(root, "orchard", origin="owner_ui")["created"] is True
    assert _registry_row(root, "orchard")["model_choice"] == FIRST
    config.SETTINGS_PATH.unlink()
    defaults = new_room_choice(config.load_settings(strict=True))
    assert projects.create_project(root, "meadow", origin="owner_ui")["created"] is True
    assert _registry_row(root, "meadow").get("model_choice") == defaults.get("model_choice")


def test_an_unreadable_settings_document_refuses_a_cloned_room_before_its_clone(room, monkeypatch, tmp_path):
    """The two doors that clone a new room's folder before registering it, the owner's New project and a start's
    ``source=``, read that room's one settings snapshot first: an unreadable document refuses with nothing cloned, and
    once it reads again the same request clones and registers the room. A room that exists still replays."""
    import asyncio
    import subprocess

    from ouroboros import project_sources
    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.promotion_source import resolve_promote_source
    from tests._workspace_git import git_repository

    root, _client = room
    source, cloned, run = git_repository(tmp_path / "source"), tmp_path / "projects", subprocess.run
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(cloned))

    def clone_locally(args, *a, **kw):  # any URL clones the local repository: no network, the clone's own folders
        return run([*args[:3], str(source), *args[4:]] if list(args[:3]) == ["git", "clone", "--"] else args, *a, **kw)

    monkeypatch.setattr(project_sources, "subprocess", types.SimpleNamespace(**{**vars(subprocess), "run": clone_locally}))

    class _Request:
        app = types.SimpleNamespace(state=types.SimpleNamespace(drive_root=root, repo_dir=config.REPO_DIR))

        def __init__(self, body):
            self._body = body

        async def json(self):
            return self._body

    def post(body):
        response = asyncio.run(api_projects_create(_Request(body)))
        return response.status_code, json.loads(response.body)

    ctx, orchard = types.SimpleNamespace(DRIVE_ROOT=root, REPO_DIR=config.REPO_DIR), {
        "name": "Orchard", "git_url": "https://example.com/orchard.git"}
    saved = config.SETTINGS_PATH.read_bytes()
    config.SETTINGS_PATH.write_text("{not json", encoding="utf-8")
    refusals = [post(orchard), post({"name": "Plain"}), post({"name": "New folder", "with_workspace": True})]
    meadow = resolve_promote_source(ctx, "https://example.com/meadow.git", "meadow")
    assert not cloned.exists() or not any(cloned.iterdir()), "no clone outlives a refusal"
    assert [(status, body["error_code"]) for status, body in refusals] == [(409, "settings_unreadable")] * 3
    assert meadow[2].startswith("register: SettingsDocumentUnknown: ") and meadow[4] is False
    assert [projects.get_project(root, pid) for pid in ("orchard", "plain", "new-folder", "meadow")] == [None] * 4
    assert post({"id": "alpha"})[0] == 200, "a room that exists replays without its settings"
    config.SETTINGS_PATH.write_bytes(saved)
    assert post(orchard)[0] == 200
    assert resolve_promote_source(ctx, "https://example.com/meadow.git", "meadow")[2:] == ("", "meadow", True)
    for pid in ("orchard", "meadow"):
        row = _registry_row(root, pid)
        assert (row["working_dir"], row["provenance"], row["model_choice"]) == (str(cloned / pid), "cloned", FIRST)
        assert (cloned / pid / ".git").is_dir()


def test_an_unreadable_settings_document_refuses_a_works_new_room_before_its_naming(fast_room, monkeypatch):
    """Turn into project reads the new room's settings before a model is asked for its name: an unreadable document
    refuses with nothing named, registered or bound, and once it reads again the same press names and makes the room."""
    from ouroboros import project_naming
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from tests._project_conversion_shared import _convert, _origin

    root, client = fast_room
    text, named = "Draw the coastline near the old harbor.", []

    async def name(words, **_kwargs):
        named.append(words)
        return "Harbor map"

    monkeypatch.setattr(project_naming, "llm_project_name_async", name)
    write_task_result(root, "work", STATUS_RUNNING, objective=text, origin_message_ref=_origin(text), origin_message_text=text)
    saved = config.SETTINGS_PATH.read_bytes()
    config.SETTINGS_PATH.write_text("{not json", encoding="utf-8")
    status, refused = _convert(root, task_id="work")
    assert (status, refused.get("error_code"), named) == (409, "settings_unreadable", [])
    assert projects.get_project(root, "task-work") is None and not projects.project_binding_for_task(root, "work")
    config.SETTINGS_PATH.write_bytes(saved)
    # Replacing settings invalidates its proof. Reconfirm the same Fast before retrying creation.
    assert not send_processing_preference({}, SOL, False, "main")
    assert _main_tier(client, "fast", _binding()).is_success
    status, made = _convert(root, task_id="work")
    assert (status, named, made.get("reason")) == (200, [text], "created"), made
    row = _registry_row(root, "task-work")
    assert (row["name"], row["model_choice"]) == ("Harbor map", FIRST)
    assert made["project"]["processing_choice"] == "fast" and made["project"]["processing_target"]
    assert "processing_accelerated" not in made["project"]


def test_a_row_that_exists_never_takes_a_starts_model(room):
    root, client = room
    assigned = {"model_choice": CHOSEN}
    client.post("/api/owner/chat-model", json={"kind": "main", "project_id": "beta"})  # a follower, as every older row is
    before = json.loads((root / "state/projects.json").read_text(encoding="utf-8"))
    for pid in ("alpha", "beta"):
        replay = projects.create_project(root, pid, name="Another name", initial_choice=assigned)
        assert replay["created"] is False and replay.get("model_choice") == (FIRST if pid == "alpha" else None)
    assert json.loads((root / "state/projects.json").read_text(encoding="utf-8")) == before
    projects.begin_project_deletion(root, "alpha")
    closing = _registry_row(root, "alpha")
    with pytest.raises(RuntimeError, match="permanently reserved"):
        projects.create_project(root, "alpha", initial_choice=assigned)
    assert _registry_row(root, "alpha") == closing


@pytest.mark.parametrize("model,local,account,pin,reset", [
    (ASTRA, False, "kept", "acc-main", True),
    ("claudexor::claude=some-model", False, "auto", "", True),
    # The same source on a remote engine: that engine's accounts are its own, so this computer's pin is not kept.
    ("claudexor@vps::codex=gpt-6-astra", False, "auto", "", True),
    (OPUS, False, "none", "", True),
    ("local-model", True, "none", "", True),
    (SOL, False, "kept", "acc-main", False),
    (f"{ASTRA} (local)", False, "kept", "acc-main", True),  # off its local lane an id keeps its ending and its source
])
def test_mains_role_writer_keeps_only_same_subscription_source_pin_and_resets_only_changed_model(
        room, model, local, account, pin, reset):
    result = _write_main_route(None, {"kind": "model", "model": model, "use_local": local}, origin=TOOL)
    assert result["account"] == account and result["window_reset"] is reset
    saved = _saved()
    assert saved["OUROBOROS_MODEL"] == model and saved["USE_LOCAL_MAIN"] is local
    assert json.loads(saved["OUROBOROS_MODEL_ACCOUNTS"])["main"] == pin
    windows = json.loads(saved[MODEL_CONTEXT_WINDOWS_KEY])
    assert ("main" not in windows) is reset
    assert windows["fallback"] == [654321]
    if not reset:
        assert windows["main"] == 123456
    assert saved.get("OUROBOROS_MAIN_CHAT_MODEL", "") == ""  # the role's write names no chat's model


@pytest.mark.parametrize("main", ["claudexor@vps::codex=gpt-6.1-sol", "claudexor@vps::codex=gpt-6.1-sol (local)"])
@pytest.mark.parametrize("model,account,pin", [
    ("claudexor@vps::codex=gpt-6-astra", "kept", "vps-acc"),  # same source and engine: its account stays
    (ASTRA, "auto", ""),  # the owned engine never receives a server's pin
    ("claudexor@lab::codex=gpt-6-astra", "auto", ""),
])
def test_a_remote_mains_pin_stays_on_its_engine(room, main, model, account, pin):
    save_owner({**OWNER, "OUROBOROS_MODEL": main,
                "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "vps-acc"})})
    result = _write_main_route(None, {"kind": "model", "model": model, "use_local": False}, origin=TOOL)
    assert result["account"] == account
    assert json.loads(_saved()["OUROBOROS_MODEL_ACCOUNTS"])["main"] == pin
    assert not _saved().get("OUROBOROS_MAIN_CHAT_MODEL")


def test_mains_role_writer_never_moves_a_supervisor_that_follows_main(room):
    """On a subscription Main a Light nobody chose stays empty, so Light and the Safety Supervisor are Main's own route.
    A cited change of Main is then the owner's to make in Settings, exactly as with a Light saved blank; a Light of
    its own frees it. Nothing is saved by the refused write."""
    from ouroboros.safety_config import SupervisorOwnerRefusal

    write = {"kind": "model", "model": ASTRA, "use_local": False}
    unset = {key: value for key, value in OWNER.items() if key != "OUROBOROS_MODEL_LIGHT"}
    for document in (unset, {**unset, "OUROBOROS_MODEL_LIGHT": ""}):
        save_owner(document)
        before = config.SETTINGS_PATH.read_bytes()
        with pytest.raises(SupervisorOwnerRefusal):
            _write_main_route(None, write, origin=TOOL)
        assert config.SETTINGS_PATH.read_bytes() == before
    save_owner(OWNER)
    assert _write_main_route(None, write, origin=TOOL)["main_route"]["model"] == _saved()["OUROBOROS_MODEL"] == ASTRA


def test_mains_role_writer_keeps_the_manual_window_on_a_locality_change_and_records_its_receipt(room, monkeypatch):
    save_owner({**OWNER, "OUROBOROS_MODEL": "owner/model", "OUROBOROS_MODEL_ACCOUNTS": "{}"})
    changes = []
    monkeypatch.setattr("ouroboros.gateway.owner_effort.record_settings_change", lambda request, receipt, **kw: changes.append(receipt))
    result = _write_main_route(None, {"kind": "model", "model": "owner/model", "use_local": True}, origin=TOOL)
    assert result["window_reset"] is False
    assert json.loads(_saved()[MODEL_CONTEXT_WINDOWS_KEY])["main"] == 123456
    assert changes[0]["USE_LOCAL_MAIN"]["new"] is True
    assert "OUROBOROS_MODEL" not in changes[0]


def test_a_main_chat_choice_records_the_writers_receipt_and_a_recent(room, monkeypatch):
    root, client = room
    changes = []
    monkeypatch.setattr("ouroboros.gateway.owner_effort.record_settings_change", lambda request, receipt, **kw: changes.append(receipt))
    assert client.post("/api/owner/chat-model", json={"kind": "model", "model": "owner/model", "use_local": True, **MAIN_CHAT}).status_code == 200
    assert set(changes[0]) == {"OUROBOROS_MAIN_CHAT_MODEL"} and changes[0]["OUROBOROS_MAIN_CHAT_MODEL"]["new"] == "owner/model (local)"
    recents = json.loads((root / "state/ui_preferences.json").read_text(encoding="utf-8"))["model_recents"]
    assert recents == [{"model": "owner/model", "use_local": True}]
    # The same choice again writes nothing.
    assert client.post("/api/owner/chat-model", json={"kind": "model", "model": "owner/model", "use_local": True, **MAIN_CHAT}).status_code == 200
    assert changes[1] == {}


@pytest.mark.parametrize("refusal,status,code", [
    ("DeploymentPolicyRefusal", 403, "managed_by_deployment"),
    ("SettingsPreconditionFailed", 409, "settings_precondition_failed"),
    ("SettingsLockUnavailable", 503, "settings_locked"),
])
def test_main_writer_refusals_pass_through_without_recording_a_recent(room, monkeypatch, refusal, status, code):
    from ouroboros import deployment_policy
    from ouroboros.gateway import owner_settings

    root, client = room
    error = getattr(deployment_policy if refusal == "DeploymentPolicyRefusal" else owner_settings, refusal)
    before = _saved()
    def refuse(*args, **kwargs):
        raise error("OUROBOROS_MAIN_CHAT_MODEL")
    monkeypatch.setattr("ouroboros.gateway.owner_effort._owner_update_settings", refuse)
    response = client.post("/api/owner/chat-model", json={**CHOSEN, **MAIN_CHAT})
    assert response.status_code == status and response.json()["code"] == code
    assert response.json()["saved"] is False and _saved() == before
    assert not (root / "state/ui_preferences.json").exists()


@pytest.mark.parametrize("body,status,code", [
    ({"kind": "pinned"}, 400, "chat_model_invalid"),
    # A page loaded before the Main chat kept its own model: its write of Main is refused, never saved as the chat's.
    ({"kind": "model", "model": ASTRA, "if_unchanged": {"OUROBOROS_MODEL": "token"}}, 400, "chat_model_invalid"),
    ({"kind": "fallback", "project_id": "alpha"}, 400, "chat_model_invalid"),
    ({"kind": "model", "model": "claudexor::codex"}, 400, "chat_model_invalid"),
    ({"kind": "model", "model": f"{ASTRA} (local)", "project_id": "alpha"}, 400, "chat_model_invalid"),
    ({"kind": "model", "model": ASTRA, "project_id": "../alpha"}, 400, "chat_model_invalid"),
    ({"kind": "model", "model": ASTRA, "project_id": "nowhere"}, 404, "project_unavailable"),
])
def test_a_refused_choice_says_nothing_was_saved(room, body, status, code):
    root, client = room
    before = (_saved(), json.loads((root / "state/projects.json").read_text(encoding="utf-8")))
    reply = client.post("/api/owner/chat-model", json=body)
    assert reply.status_code == status and reply.json()["saved"] is False and reply.json()["code"] == code, reply.text
    assert (_saved(), json.loads((root / "state/projects.json").read_text(encoding="utf-8"))) == before


def test_admission_snapshots_the_room_once_and_records_mains_reference(room, monkeypatch):
    root, client = room
    client.post("/api/owner/chat-model", json={"kind": "main", "project_id": "alpha"})
    main, follower = {"id": "main"}, {"id": "follower", "project_id": "alpha"}
    for task in (main, follower):
        route_choice.capture_lead(task, root)
        assert task["metadata"]["lead"] == {"source": "main"}
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    chosen = {"id": "chosen", "project_id": "alpha"}
    route_choice.capture_lead(chosen, root)
    assert chosen["metadata"]["lead"] == LEAD
    for task in (main, follower):
        route_choice.capture_lead(task, root)
        assert task["metadata"]["lead"] == {"source": "main"}
    # Move/detach and retry keep the same work's primary, even if the room changes.
    for pid in ("beta", "", "alpha"):
        chosen["project_id"] = pid
        route_choice.capture_lead(chosen, root)
        assert chosen["metadata"]["lead"] == LEAD
    gone = {"id": "gone", "project_id": "nowhere"}
    route_choice.capture_lead(gone, root)
    assert "lead" not in gone["metadata"]
    def broken(*_args, **_kwargs):
        raise TypeError("programming error")
    monkeypatch.setattr("ouroboros.composer_cognition.read_room", broken)  # the one room reader of admission
    with pytest.raises(TypeError):
        route_choice.capture_lead({"id": "new"}, root)


def test_the_owners_work_in_main_takes_the_main_chats_choice_and_a_schedule_keeps_following_main(fast_room):
    root, client = fast_room
    client.post("/api/owner/chat-model", json={**CHOSEN, **MAIN_CHAT})
    save_owner({**_saved(), "OUROBOROS_MAIN_CHAT_PROCESSING": "economy"})
    turn = {"id": "turn"}
    route_choice.capture_lead(turn, root)
    assert turn["metadata"] == {"lead": LEAD, "processing": {"source": "room", "tier": "economy"}}
    # The carried model runs as every room's own does: Auto, its own window, no tier of Main's.
    assert task_model_binding({"task_metadata": turn["metadata"]}) == ("lead", "")
    # A schedule born in Main, whoever wrote it, records its follow of Main as before.
    for writer in ("owner", "consciousness"):
        timed = {"id": f"timed-{writer}", "metadata": {"schedule_writer_kind": writer}}
        route_choice.capture_lead(timed, root)
        assert timed["metadata"]["lead"] == {"source": "main"} and timed["metadata"]["processing"] == {"source": "default"}
        assert task_model_binding({"task_metadata": timed["metadata"]}) == ("main", None)
    # Queue admission reads the same choice from the settings it read before Q, and none of it for a room's work.
    queued = {"id": "queued"}
    route_choice.capture_lead(queued, root, admitted=True, settings=config.load_settings())
    assert queued["metadata"]["lead"] == LEAD
    # Nothing chosen: the recorded follow, on Main's own binding (its pin, tier and window).
    client.post("/api/owner/chat-model", json={"kind": "main", **MAIN_CHAT})
    save_owner({**_saved(), "OUROBOROS_MAIN_CHAT_PROCESSING": ""})
    plain = {"id": "plain"}
    route_choice.capture_lead(plain, root)
    assert plain["metadata"] == {"lead": {"source": "main"}, "processing": {"source": "default"}}
    assert task_model_binding({"task_metadata": plain["metadata"]}) == ("main", None)
    assert send_processing_preference(plain["metadata"], SOL, False, "main") == "fast"


@pytest.mark.parametrize("extra,stamp", [
    ({}, True),
    ({"metadata": {"schedule_writer_kind": "owner"}}, True),
    ({"actor_id": "consciousness", "metadata": {"schedule_writer_kind": "consciousness", "work_kind": "consciousness"}}, True),
    ({"metadata": {"schedule_writer_kind": "owner", "presence_binding_authority": {"binding_id": "place"}}}, True),
    ({"_presence_turn": True}, False),
    ({"metadata": {"presence_binding_authority": {"binding_id": "place"}}}, True),  # a messenger's work in this Project
    ({"metadata": {"work_kind": "consciousness"}}, False),
    ({"actor_id": "consciousness"}, False),
    ({"type": "evolution"}, False),
    ({"metadata": {"evolution_transaction": "transaction"}}, False),
    ({"parent_task_id": "parent"}, False),
    ({"metadata": {"delegation_role": "subagent"}}, False),
    ({"metadata": {"model_role": "light"}}, False),
    ({"model_role": "consciousness"}, False),
    ({"model": "synthetic::voice"}, False),
])
def test_admission_stamps_owner_roots_only(room, extra, stamp):
    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    task = {"id": "admission", "project_id": "alpha", **extra}
    route_choice.capture_lead(task, root)
    assert task.get("metadata", {}).get("lead") == (LEAD if stamp else None)


@pytest.mark.parametrize("writer", [None, "owner", "consciousness"])
def test_a_messengers_work_takes_its_projects_model_and_tier_and_nothing_of_the_main_chats(room, writer):
    from ouroboros.composer_cognition import _update_room

    root, client = room
    client.post("/api/owner/chat-model", json={"kind": "model", "model": OPUS, **MAIN_CHAT})
    save_owner({**_saved(), "OUROBOROS_MAIN_CHAT_PROCESSING": "economy"})
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    _update_room(root, "alpha", lambda row: row.update(processing_choice="fast"))
    place = {"presence_binding_authority": {"binding_id": "place"}}
    inherited = dict(place, schedule_writer_kind=writer) if writer else place
    fresh = {"id": "inside", "source": "presence_promote", "project_id": "alpha"}
    inside = dict(fresh, metadata=dict(inherited))
    fast = {"source": "room", "bound_tier": "fast", "chosen_on": []}  # no record of the original payment source
    route_choice.capture_lead(inside, root)
    assert inside["metadata"] == {**inherited, "lead": LEAD, "processing": fast}
    for lead, tier in ((LEAD, fast), ({**LEAD, "source": "owner_words", "cited": "a verified choice"}, fast),
                       ({**LEAD, "source": "owner_press", "cited": "a verified press"}, fast),
                       ({"source": "mind", "model": OPUS, "use_local": False}, None), ({"source": "main"}, None)):
        selected = dict(fresh, metadata={**inherited, "lead": lead})
        route_choice.capture_lead(selected, root)
        assert selected["metadata"]["lead"] == lead and selected["metadata"].get("processing") == tier
    retry = dict(fresh, _attempt=2, metadata={**inherited, "lead": LEAD})
    route_choice.capture_lead(retry, root)
    assert "processing" not in retry["metadata"]
    outside = {"id": "outside", "metadata": dict(place)}
    route_choice.capture_lead(outside, root)
    assert outside["metadata"] == place
    # A schedule's lineage still carries the routing policy's first-admission facts.
    ordinary = {"model": "vendor/model", "use_local": False}
    _update_room(root, "alpha", lambda row: row.update(
        model_choice={"kind": "rules", "fallback": {"kind": "model", **ordinary}, "fallback_copied": True}))
    ruled, owned = dict(fresh, metadata=dict(inherited)), {"id": "owned", "project_id": "alpha"}
    route_choice.capture_lead(ruled, root)
    route_choice.capture_lead(owned, root)
    assert ruled["metadata"]["lead"] == owned["metadata"]["lead"] == {"source": "room", **ordinary, "copied": True}
    assert ("model_routing" in ruled["metadata"]) is bool(writer)
    assert "model_routing" in owned["metadata"]
    for local in (False, True):
        route = normalize_model_choice({"kind": "model", **ordinary, "use_local": local})
        lead = {"source": "owner_words", "model": route["model"], "use_local": route["use_local"], "cited": "verified"}
        selected = dict(fresh, metadata={**inherited, "lead": lead})
        route_choice.capture_lead(selected, root)
        assert selected["metadata"]["lead"] == lead and selected["metadata"].get("processing") == (None if local else fast)
    if writer:
        scheduled = {**inherited, "schedule_id": "source-schedule"}
        occurrence = dict(fresh, source="task_followup", metadata=dict(scheduled))
        route_choice.capture_lead(occurrence, root)
        assert occurrence["metadata"]["processing"] == fast and "model_routing" in occurrence["metadata"]
        occurrence_with_lead = dict(occurrence, metadata={**scheduled, "lead": {"source": "main"}})
        route_choice.capture_lead(occurrence_with_lead, root)
        assert occurrence_with_lead["metadata"]["processing"] == fast


def test_a_separately_started_root_reads_its_destination_on_its_own_admission(room):
    from ouroboros.tools.control import _start_task
    from supervisor import queue, workers

    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    events = []
    ctx = types.SimpleNamespace(pending_events=events, event_queue=None, current_chat_id=1, drive_root=root,
                                project_id="alpha", task_id="owner-turn",
                                task_metadata={"origin_suppressed": True, "lead": {"source": "main"}})
    assert _start_task(ctx, "Do the long part", title="Long part", workspace="none").startswith("Queued to start: separate task")
    assert "lead" not in events[0]
    client.post("/api/owner/chat-model", json={"kind": "model", "model": OPUS, "project_id": "alpha"})
    host = types.SimpleNamespace(enqueue_task=queue.enqueue_task, persist_queue_snapshot=queue.persist_queue_snapshot,
                                 DRIVE_ROOT=root, load_state=lambda: {"owner_chat_id": 1})
    reservation = queue.reserve_task_admission(events[0]["task_id"], events[0]["routing_token"], drive_root=root)
    assert reservation["status"] == "reserved", reservation
    outcome = workers.promote_chat_to_task(events[0], host)
    assert outcome["status"] == "scheduled", outcome
    assert queue.PENDING[-1]["metadata"]["lead"] == {"source": "room", "model": OPUS, "use_local": False}


def test_a_call_turn_keeps_its_engine_while_a_project_turn_takes_the_rooms_choice(room):
    from supervisor import worker_chat_lane

    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    project = projects.get_project(root, "alpha")
    call = worker_chat_lane._seed_task(project["chat_id"], "Opening", None, None, {
        "project_id": "alpha", "execution_transport": {"kind": "live_conversation", "call_id": "room-call"}})
    call["model"], call["use_local_model"] = "synthetic::voice", False
    typed = worker_chat_lane._seed_task(project["chat_id"], "Hello", None, None, {"project_id": "alpha"})
    for task in (call, typed):
        task["project_id"] = "alpha"
        task["_conversation_prepare"] = {"quiet": False}
        worker_chat_lane.prepare_conversation_task(types.SimpleNamespace(), task, root)
    assert call["model"] == "synthetic::voice" and "lead" not in call["metadata"]
    assert typed["metadata"]["lead"] == LEAD


def _ctx(metadata: dict) -> types.SimpleNamespace:
    return types.SimpleNamespace(task_metadata=metadata, task_model_override=None, task_use_local_override=None,
                                 task_route_source=None, primary_route=None)


def test_a_chosen_route_runs_on_auto_and_route_defaults_from_its_first_plan(room):
    from ouroboros.agent_dispatch import main_model_named_effort
    from ouroboros.context_fit import _context_route

    metadata = {"lead": LEAD}
    ctx = _ctx(metadata)
    route_choice.bind_task_route(ctx, metadata, presence=False)
    assert (ctx.task_model_override, ctx.task_use_local_override, ctx.task_route_source) == (ASTRA, False, "room")
    assert route_choice.open_route(ctx, None) == (ASTRA, False, {"kind": "explicit", "source": "room"})
    # Main's account pin, processing and window stay Main's: the room's route has none of its own.
    assert task_model_binding({"task_metadata": metadata}) == ("lead", "")
    assert task_processing_preference({"task_metadata": metadata}, model_role="lead") == ""
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "lead") == 0
    plan_route, _settings = _context_route({"metadata": metadata})
    assert (plan_route["model"], plan_route["model_role"], plan_route["options"]["credential_profile_id"]) == (ASTRA, "lead", "")
    assert main_model_named_effort({"lead": {**LEAD, "model": "claudexor::cursor=gpt-5-high"}}) == "high"
    assert main_model_named_effort(metadata) == ""  # the carried model names no level; Main's is never consulted

    main = {"lead": {"source": "main"}}
    ctx = _ctx(main)
    route_choice.bind_task_route(ctx, main, presence=False)
    assert ctx.task_model_override is None and task_model_binding({"task_metadata": main}) == ("main", None)
    assert _context_route({"metadata": main})[0]["model"] == SOL

    # Delegation has its own route; an integrating place turn binds the same primary carrier.
    for meta, presence in (({**metadata, "delegation_role": "subagent", "model": OPUS}, False), (metadata, True)):
        ctx = _ctx(meta)
        route_choice.bind_task_route(ctx, meta, presence=presence)
        assert (ctx.task_route_source == "room") is presence
    assert task_model_binding({"task_metadata": {**metadata, "delegation_role": "subagent"}})[0] == "main"

    # The first fit reads the full child record, with delegation_role at the top level.
    child = {"model": SOL, "delegation_role": "subagent", "metadata": metadata}
    child_route, _ = _context_route(child)
    assert (child_route["model_role"], child_route["account_pin"]) == ("main", "acc-main")


def test_a_place_following_main_keeps_its_effort_role_and_uses_mains_current_account(room):
    from ouroboros.agent_dispatch import _initial_effort_for
    from ouroboros.context_fit import _context_route

    metadata = {"source": "presence", "model_role": "consciousness", "lead": {"source": "main"}}
    task = {"metadata": metadata, "_presence_turn": True}
    ctx = _ctx(metadata)
    route_choice.bind_task_route(ctx, metadata, presence=True)
    for main, account in ((SOL, "first"), (LUNA, "next")):
        save_owner({**OWNER, "OUROBOROS_MODEL": main,
                    "OUROBOROS_MODEL_CONSCIOUSNESS": "claudexor::cursor=other-model-low",
                    "OUROBOROS_MODEL_ACCOUNTS": {"main": account, "consciousness": "own"},
                    "OUROBOROS_EFFORT_TASK": "medium", "OUROBOROS_EFFORT_MAX": "high"})
        route, _ = _context_route(task)
        assert route_choice.open_route(ctx, None) == (main, False, route_choice.following("main"))
        assert (route["model"], route["model_role"], route["account_pin"]) == (main, "main", account)
        assert _initial_effort_for(task, "presence") == "high"


def test_a_connected_direct_openai_route_chosen_in_a_room_runs_through_the_openai_connection(room):
    # The picker offers OpenAI only when its key lists models (owner 30.10: connected sources only); once chosen, the
    # room's route is the existing provider path's, with no picker-specific transport.
    from ouroboros.context_fit import _context_route
    from ouroboros.llm_routing import resolve_target

    root, client = room
    save_owner({**OWNER, "OPENAI_API_KEY": "sk-test-not-a-real-key"})
    chosen = {"kind": "model", "model": "openai::gpt-6.1", "use_local": False}
    assert client.post("/api/owner/chat-model", json={**chosen, "project_id": "alpha"}).json()["model_choice"] == chosen
    task = {"id": "p-openai", "project_id": "alpha"}
    route_choice.capture_lead(task, root)
    assert task["metadata"]["lead"] == {"source": "room", "model": chosen["model"], "use_local": False}
    plan_route, settings = _context_route({"metadata": task["metadata"]})
    assert (plan_route["provider"], plan_route["model"], plan_route["model_role"]) == ("openai", "openai::gpt-6.1", "lead")
    target = resolve_target(plan_route["model"], settings)
    assert (target["base_url"], target["api_key"]) == ("https://api.openai.com/v1", "sk-test-not-a-real-key")


def test_a_lead_on_a_wait_card_is_switched_for_the_task_never_persisted_into_settings():
    from ouroboros.model_slots import apply_model_role_override

    with pytest.raises(ValueError, match="work"):
        apply_model_role_override(dict(OWNER), role="lead", model=OPUS, credential_profile_id="", use_local=False)


def test_main_reference_resolves_from_live_settings(room):
    assert route_choice.configured_references() == {"main": {"model": SOL, "use_local": False}}
    save_owner({**OWNER, "OUROBOROS_MODEL": ASTRA})
    assert route_choice.configured_references() == {"main": {"model": ASTRA, "use_local": False}}


@pytest.mark.parametrize("value", [{"kind": "fallback"}, "garbage", {"kind": "pin"},
                                   {"kind": "model", "model": ASTRA, "use_local": True}])  # an older write of `` (local)``
def test_stored_invalid_room_choice_reads_as_main_with_warning(value, caplog):
    from ouroboros.composer_cognition import project_model_choice

    assert project_model_choice({"id": "alpha", "model_choice": value}) == {"kind": "main"}
    assert "Unreadable model choice" in caplog.text


@pytest.mark.parametrize("source", ["room", "owner", "owner_words", "mind"])
def test_lead_sources_are_validated_and_a_stray_root_model_stays_inert(source):
    metadata = {"lead": {**LEAD, "source": source}, "model": OPUS}
    ctx = _ctx(metadata)
    route_choice.bind_task_route(ctx, metadata, presence=False)
    assert ctx.task_model_override == ASTRA and ctx.task_route_source == source
    for bad in ("unknown", "switch_model", "fallback"):
        metadata["lead"]["source"] = bad
        route_choice.bind_task_route(ctx, metadata, presence=False)
        assert ctx.task_model_override is None


@pytest.mark.parametrize("address,metadata,expected", [
    ({"project_id": "alpha"}, {}, LEAD),
    ({"project_id": "beta"}, {}, FIRST_LEAD),
    ({"chat_id": 1, "source": "web"}, {}, {"source": "main"}),
    ({}, {}, {"source": "main"}),
    ({"project_id": "alpha"}, {"model_role": "light"}, None),
])
def test_api_room_admission_reads_the_canonical_choice_not_the_fork(room, tmp_path, monkeypatch, address, metadata, expected):
    from ouroboros.gateway.tasks import api_tasks_create
    from ouroboros.task_results import load_task_result
    from supervisor import queue, workers

    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    repo = tmp_path / "api-repo"
    repo.mkdir()
    app = Starlette(routes=[Route("/api/tasks", api_tasks_create, methods=["POST"])])
    app.state.drive_root, app.state.repo_dir = root, repo
    monkeypatch.setattr(workers, "WORKERS", {0: types.SimpleNamespace()})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    monkeypatch.setattr("ouroboros.workspace_admission.bootstrap_process_path", lambda: [])
    response = TestClient(app).post("/api/tasks", json={"description": "Read the report", "memory_mode": "empty",
                                                     "metadata": metadata, **address})
    assert response.status_code == 200, response.text
    task = queue.PENDING[-1]
    assert task["drive_root"] != str(root), "exercise the distinct empty execution drive"
    assert task["metadata"].get("lead") == expected
    stored = load_task_result(root, response.json()["task_id"])
    assert stored["metadata"].get("lead") == expected
    client.post("/api/owner/chat-model", json={"kind": "main", "project_id": "alpha"})
    assert task["metadata"].get("lead") == expected


@pytest.mark.parametrize("metadata", [{"lead": LEAD}, {"model_role": "lead", "model": OPUS, "use_local_model": True},
                                      {"room_choice": {"model_choice": {**CHOSEN, "model": OPUS}}}])
def test_api_clients_cannot_mint_a_lead_or_a_rooms_first_model(room, monkeypatch, metadata):
    from ouroboros.gateway.tasks import api_tasks_create

    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    app = Starlette(routes=[Route("/api/tasks", api_tasks_create, methods=["POST"])])
    app.state.drive_root, app.state.repo_dir = root, config.REPO_DIR
    monkeypatch.setattr("ouroboros.workspace_admission.bootstrap_process_path", lambda: [])
    response = TestClient(app).post("/api/tasks", json={"description": "Read", "project_id": "alpha", "metadata": metadata})
    assert response.status_code == 200, response.text
    from supervisor import queue
    admitted = queue.PENDING[-1]["metadata"]
    assert admitted["lead"] == LEAD and "room_choice" not in admitted
    ctx = _ctx(admitted)
    route_choice.bind_task_route(ctx, admitted, presence=False)
    assert (ctx.task_model_override, ctx.task_use_local_override) == (ASTRA, False)


def test_queue_admission_keeps_an_existing_lead_and_restart_never_recaptures(room):
    from supervisor import queue

    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    for n, lead in enumerate(({"source": "main"}, {**LEAD, "source": "owner"})):
        task = {"id": f"queue-{n}", "type": "task", "project_id": "alpha", "metadata": {"lead": lead}}
        admitted = queue.enqueue_task(task)
        assert "_admission_blocked" not in admitted
        assert admitted["metadata"]["lead"] == lead
        queue.PENDING.clear()
        assert queue.enqueue_task(admitted, restoring_snapshot=True)["metadata"]["lead"] == lead
        queue.PENDING.clear()
    restored = queue.enqueue_task({"id": "legacy", "type": "task", "metadata": {}}, restoring_snapshot=True)
    assert "lead" not in restored["metadata"]


def test_schedule_api_refuses_a_carrier_and_an_ordinary_occurrence_takes_its_room(room, monkeypatch):
    from ouroboros.gateway.schedules import api_schedules_upsert
    from supervisor.queue_schedules import _task_from_schedule

    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    app = Starlette(routes=[Route("/api/schedules", api_schedules_upsert, methods=["POST"])])
    app.state.drive_root = root
    body = {"id": "model-choice", "trigger": {"type": "once", "run_at": "2099-01-01T12:00:00Z"},
            "task": {"description": "Read", "project_id": "alpha"}}
    with TestClient(app) as schedules:
        for carrier in ({"lead": LEAD}, {"room_choice": {"model_choice": CHOSEN}}):
            body["task"]["metadata"] = carrier
            refused = schedules.post("/api/schedules", json=body)
            assert refused.status_code == 400, refused.text
            field, = carrier
            assert refused.json()["error"].endswith(f"metadata contains host-owned fields: {field}")
        body["task"]["metadata"] = {}
        accepted = schedules.post("/api/schedules", json=body)
    assert accepted.status_code == 200, accepted.text
    task = _task_from_schedule(accepted.json()["schedule"])
    route_choice.capture_lead(task, root)
    assert task["metadata"]["lead"] == LEAD


@pytest.mark.parametrize("presence", [False, True])
def test_a_bare_lead_selector_cannot_override_a_local_followers_route(room, presence):
    save_owner({"OUROBOROS_MODEL": "local-only", "USE_LOCAL_MAIN": True})
    metadata = {"model_role": "lead", "use_local_model": False}
    ctx = _ctx(metadata)
    route_choice.bind_task_route(ctx, metadata, presence=presence)
    assert ctx.task_model_override is None and ctx.task_use_local_override is None
    assert route_choice.open_route(ctx, None) == ("local-only", True, route_choice.following("main"))
    assert task_model_binding({"metadata": metadata}) == ("main", None)


def test_conversation_capture_uses_canonical_registry_even_with_an_execution_copy(room, tmp_path):
    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    execution = tmp_path / "execution"
    projects.create_project(execution, "alpha", origin="owner_ui")
    task = {"id": "split-turn", "project_id": "alpha", "budget_drive_root": str(root)}
    route_choice.capture_lead(task, execution)
    assert task["metadata"]["lead"] == LEAD


def test_unreadable_room_leaves_no_follow_fact_and_a_later_door_can_stamp_it(room, monkeypatch, caplog):
    root, client = room
    client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "alpha"})
    task = {"id": "unreadable-room", "project_id": "alpha"}
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.composer_cognition.read_room",
                      lambda *_a, **_k: (_ for _ in ()).throw(OSError("unreadable registry")))
        route_choice.capture_lead(task, root)
    assert "lead" not in task["metadata"] and "processing" not in task["metadata"]
    assert "Room model choice unreadable" in caplog.text
    ctx = _ctx(task["metadata"])
    route_choice.bind_task_route(ctx, task["metadata"], presence=False)
    assert ctx.task_model_override is None and route_choice.opening_role(ctx) == "main"
    route_choice.capture_lead(task, root)
    assert task["metadata"]["lead"] == LEAD


def test_an_owner_lead_uses_no_options_from_a_previously_followed_role(room):
    metadata = {"lead": {**LEAD, "source": "owner"}, "model_role": "light"}
    assert task_model_binding({"metadata": metadata}) == ("lead", "")
    assert task_processing_preference({"metadata": metadata}) == ""


@pytest.mark.parametrize("source", [None, "initial_user", "live_call"])
def test_promotion_keeps_the_primary_and_only_owner_choices_enter_recents(room, monkeypatch, source):
    from ouroboros.tools.control_routing import _start_task
    from supervisor import queue, workers

    root, client = room
    cited = source is not None
    if cited:
        client.post('/api/owner/chat-model', json={**CHOSEN, 'project_id': 'alpha'})
    monkeypatch.setenv('OUROBOROS_RUNTIME_MODE', 'cyber_pro')
    events = []
    ctx = types.SimpleNamespace(pending_events=events, event_queue=None, current_chat_id=1, drive_root=root,
        project_id='alpha', task_id='owner-turn', task_metadata={} if source == 'live_call' else {'origin_suppressed': True},
        _owner_directives=[{'source': source or 'initial_user', 'content': 'Keep the report whole. Use the other route.'}])
    text = _start_task(ctx, 'Do the work', title='Report', workspace='none', model=OPUS,
                       owner_words='Use the other route' if cited else '')
    assert text.startswith('Queued to start: separate task')
    event = events[0]
    host = types.SimpleNamespace(enqueue_task=queue.enqueue_task, persist_queue_snapshot=queue.persist_queue_snapshot,
                                 DRIVE_ROOT=root, load_state=lambda: {'owner_chat_id': 1})
    assert queue.reserve_task_admission(event['task_id'], event['routing_token'], drive_root=root)['status'] == 'reserved'
    assert workers.promote_chat_to_task(event, host)['status'] == 'scheduled'
    task = queue.PENDING[-1]
    assert task['metadata']['lead'] == {'source': 'owner_words' if cited else 'mind', 'model': OPUS, 'use_local': False,
                                        **({'cited': 'Use the other route'} if cited else {})}
    prefs = root / 'state/ui_preferences.json'
    if cited:
        assert json.loads(prefs.read_text(encoding='utf-8'))['model_recents'][0]['model'] == OPUS
    else:
        assert not prefs.exists() or not json.loads(prefs.read_text(encoding='utf-8')).get('model_recents')
    if source == 'live_call':
        from ouroboros.agent_task_pipeline import _store_task_result
        from ouroboros.owner_continue import owner_sources
        from ouroboros.owner_words import task_owner_words
        from ouroboros.task_results import load_task_result
        from supervisor.continuation_admission import _successor_task

        assert not task['metadata']['owner_corpus']
        assert task_owner_words(root, task['id'], task=task)[0] == []
        env = types.SimpleNamespace(drive_root=root, repo_dir=root, drive_path=lambda rel: root / rel)
        _store_task_result(env, task, 'Done.', {'rounds': 1, 'cost': 0}, {'tool_calls': [], 'reasoning_notes': []})
        stored = load_task_result(root, task['id'])
        sources = owner_sources(root, stored, task['id'])
        assert sources['original'] is None and not sources['later'] and not sources['gaps']
        successor = _successor_task(types.SimpleNamespace(DRIVE_ROOT=root), task['id'], stored,
            {'successor_task_id': 'next', 'chat_id': 1}, {'cause': 'context_overflow'}, sources, {})
        assert successor['metadata']['lead'] == task['metadata']['lead'] and not successor['metadata']['owner_corpus']
    elif cited:
        assert task['metadata']['owner_corpus'][-1]['content'] == ctx._owner_directives[0]['content']


@pytest.fixture
def starts(room, monkeypatch):
    """A start in Cyber Pro in its own steps: the tool's event, reserved as the supervisor reserves it (``named``), the
    half that prepares its source (``sourced``) and the admission (``admitted``)."""
    import queue as thread_queue

    from ouroboros.tools.control_routing import _start_task
    from supervisor import events_project_routing, queue, workers

    root, _client = room
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    bus = thread_queue.Queue()
    monkeypatch.setattr(workers, "get_event_q", lambda: bus)
    host = types.SimpleNamespace(enqueue_task=queue.enqueue_task, persist_queue_snapshot=queue.persist_queue_snapshot,
                                 load_state=lambda **kw: {"owner_chat_id": 1}, DRIVE_ROOT=root, REPO_DIR=config.REPO_DIR)

    def named(model, cited, **arguments):
        events = []
        ctx = types.SimpleNamespace(
            pending_events=events, event_queue=None, current_chat_id=1, drive_root=root, project_id="", task_id="owner-turn",
            task_metadata={"origin_suppressed": True},
            _owner_directives=[{"source": "initial_user", "content": "Keep the report whole. Use the other route."}])
        text = _start_task(ctx, "Do the work", title="Report", model=model,
                           owner_words="Use the other route" if cited else "", **arguments)
        assert text.startswith("Queued to start: separate task"), text
        [event] = events
        assert queue.reserve_task_admission(event["task_id"], event["routing_token"], drive_root=root)["status"] == "reserved"
        return event

    def sourced(event):
        events_project_routing._prepare_promote_source_off_loop(event, host)
        event = bus.get_nowait()
        assert not event["_source_error"] and event["project_id"] == "orchard-plans"
        return event

    return types.SimpleNamespace(named=named, sourced=sourced, host=host,
                                 admitted=lambda event: workers.promote_chat_to_task(event, host))


@pytest.mark.parametrize("cited,scope", [(True, "new_room"), (True, ""), (True, "work"), (False, "")],
                         ids=["words for the room", "words for the work", "this work alone", "mind"])
@pytest.mark.parametrize("where", ["named", "source"])
def test_the_next_work_of_a_room_a_start_registers_runs_on_what_the_start_gave_the_room(
        room, starts, tmp_path, where, cited, scope):
    """From the tool through the supervisor's own halves: the first work runs on the model the start named, on its own
    basis. The row registered (where a source registers it first, too) begins on that model as well, my human's choice
    only where the start said their words were about the room, or on the one new rooms get where it kept the model to
    the work. Work admitted after Main moved starts on the room's; another start of that room leaves its row alone."""
    from supervisor import queue

    root, _client = room
    folder = tmp_path / "orchard-plans"
    folder.mkdir()
    named = {"project_name": "Orchard Plans", "workspace": "none"} if where == "named" else {"source": str(folder)}
    if scope:
        named["model_scope"] = scope

    def started(model):
        event = starts.named(model, cited, **named)
        outcome = starts.admitted(starts.sourced(event) if where == "source" else event)
        assert outcome["status"] == "scheduled", outcome
        return queue.PENDING[-1]

    first = started(OPUS)
    row = _registry_row(root, "orchard-plans")
    began = FIRST if scope == "work" else {"kind": "model", "model": OPUS, "use_local": False}
    copied = {} if scope == "new_room" else {"copied": True}
    assert row["model_choice"] == began and row.get("model_choice_copied", False) is bool(copied)
    basis = {"source": "owner_words", "cited": "Use the other route"} if cited else {"source": "mind"}
    assert first["project_id"] == "orchard-plans" and first["metadata"]["lead"] == {**basis, "model": OPUS, "use_local": False}
    assert "room_choice" not in first["metadata"], "the room's, never the work's"
    save_owner({**OWNER, "OUROBOROS_MODEL": LUNA})
    later = {"id": "later", "project_id": "orchard-plans"}
    route_choice.capture_lead(later, root)
    assert later["metadata"]["lead"] == {"source": "room", "model": began["model"], "use_local": False, **copied}
    assert started(ASTRA)["metadata"]["lead"] == {**basis, "model": ASTRA, "use_local": False}
    after = _registry_row(root, "orchard-plans")
    assert (after["model_choice"], after.get("model_choice_copied")) == (row["model_choice"], row.get("model_choice_copied"))
    # A start naming the model the room only began with runs on the room's model, which is still not my human's
    # choice there: no owner model act, so it never enters their recents (a cited start's model does).
    again = started(OPUS)["metadata"]["lead"]
    prefs = root / "state/ui_preferences.json"
    recents = [item["model"] for item in (json.loads(prefs.read_text(encoding="utf-8")).get("model_recents") or [])
               ] if prefs.exists() else []
    if cited:
        assert again == {**basis, "model": OPUS, "use_local": False} and OPUS in recents
    else:
        assert again == {"source": "room", "model": OPUS, "use_local": False, "copied": True} and not recents


@pytest.mark.parametrize("scope", ["new_room", ""], ids=["chosen", "began"])
def test_an_uncited_start_meets_the_choice_of_a_room_registered_meanwhile(room, starts, scope):
    """Two starts both found no room. The first, on my human's words, registers it; the uncited second named another
    model, so on the committed row it is refused as its own start would have been where those words chose for the room,
    and admitted where the room only began on the first start's model."""
    from supervisor import queue

    root, _client = room
    orchard = {"project_name": "Orchard Plans", "workspace": "none"}
    first = starts.named(OPUS, True, **orchard, **({"model_scope": scope} if scope else {}))
    second = starts.named(ASTRA, False, **orchard)
    assert "room_choice" in first["metadata"] and "room_choice" in second["metadata"], "each start found no room"
    assert starts.admitted(first)["status"] == "scheduled"
    assert _registry_row(root, "orchard-plans").get("model_choice_copied", False) is not bool(scope)
    outcome = starts.admitted(second)
    if scope:
        assert (outcome["status"], outcome.get("reason")) == ("needs_manual_target", "project_routing_fence_changed"), outcome
        assert "binds" in outcome["detail"] and all(task["id"] != second["task_id"] for task in queue.PENDING)
    else:
        assert outcome["status"] == "scheduled", outcome
        assert queue.PENDING[-1]["metadata"]["lead"] == {"source": "mind", "model": ASTRA, "use_local": False}


def test_my_humans_choice_between_the_halves_of_a_source_start_binds_the_start_that_made_the_room(room, starts, tmp_path):
    """The source half of an uncited start registers the room, on the start's own model. My human finds it there and
    chooses another before the admission half: their choice binds that start as it binds any, and nothing is queued."""
    from supervisor import queue

    root, client = room
    folder = tmp_path / "orchard-plans"
    folder.mkdir()
    event = starts.sourced(starts.named(OPUS, False, source=str(folder)))
    assert event["_source_created"] and _registry_row(root, "orchard-plans")["model_choice_copied"] is True
    assert client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "orchard-plans"}).status_code == 200
    outcome = starts.admitted(event)
    assert (outcome["status"], outcome.get("reason")) == ("needs_manual_target", "project_routing_fence_changed"), outcome
    assert "binds" in outcome["detail"] and all(task["id"] != event["task_id"] for task in queue.PENDING)
    row = _registry_row(root, "orchard-plans")
    assert row["model_choice"] == CHOSEN and "model_choice_copied" not in row


def test_a_start_on_the_model_a_room_only_began_with_meets_the_choice_made_there_since(room, starts):
    """An uncited start found its room on the model the room only began with and named that one: it runs on it as the
    room's, not my human's. They choose another there before its admission: their choice binds it, nothing is queued."""
    from supervisor import queue

    root, client = room
    orchard = {"project_name": "Orchard Plans", "workspace": "none"}
    assert starts.admitted(starts.named(OPUS, False, **orchard))["status"] == "scheduled"  # the room begins on OPUS
    event = starts.named(OPUS, False, **orchard)
    assert event["metadata"]["lead"] == {"source": "room", "model": OPUS, "use_local": False, "copied": True}
    assert client.post("/api/owner/chat-model", json={**CHOSEN, "project_id": "orchard-plans"}).status_code == 200
    outcome = starts.admitted(event)
    assert (outcome["status"], outcome.get("reason")) == ("needs_manual_target", "project_routing_fence_changed"), outcome
    assert "binds" in outcome["detail"] and all(task["id"] != event["task_id"] for task in queue.PENDING)


@pytest.mark.parametrize("cited,pin,refused", [(False, OPUS, True), (False, ASTRA, False), (True, OPUS, False)],
                         ids=["another model", "the start's own model", "cited words"])
def test_my_humans_choice_made_while_a_start_is_promoted_binds_it_at_its_admission(
        room, starts, monkeypatch, cited, pin, refused):
    """My human chooses the room's model after the start's promotion read the room, before the queue admits it: the
    queue's committed row still holds an uncited start to that choice. A start on the chosen model, or on their cited
    words, is admitted on its own lead."""
    from supervisor import queue

    _root, client = room
    orchard = {"project_name": "Orchard Plans", "workspace": "none"}
    assert starts.admitted(starts.named(OPUS, False, **orchard))["status"] == "scheduled"  # the room begins on OPUS
    event = starts.named(ASTRA, cited, **orchard)

    def chosen_meanwhile(task):
        assert client.post("/api/owner/chat-model", json={
            "kind": "model", "model": pin, "use_local": False, "project_id": "orchard-plans"}).status_code == 200
        return queue.enqueue_task(task)

    monkeypatch.setattr(starts.host, "enqueue_task", chosen_meanwhile)
    outcome = starts.admitted(event)
    if refused:
        assert (outcome["status"], outcome.get("reason")) == ("needs_manual_target", "project_routing_fence_changed"), outcome
        assert "binds" in outcome["detail"] and all(task["id"] != event["task_id"] for task in queue.PENDING)
    else:
        assert outcome["status"] == "scheduled", outcome
        assert queue.PENDING[-1]["metadata"]["lead"]["model"] == ASTRA


@pytest.mark.parametrize("box,named,local", [
    ({"USE_LOCAL_MAIN": True}, SOL, False),
    ({"OUROBOROS_MODEL_LIGHT": ASTRA, "USE_LOCAL_LIGHT": True}, ASTRA, False),
    ({"USE_LOCAL_LIGHT": True}, "openai::light-model", False),
    ({"OUROBOROS_MODEL": "vendor/cloud-model", "USE_LOCAL_MAIN": True}, "vendor/cloud-model", False),
    ({"USE_LOCAL_MAIN": True}, "qwen3-8b-q4_k_m.gguf", True),
], ids=["Main's subscription", "Light's subscription", "Light's API connection", "Main's bare cloud id", "the local model"])
def test_a_start_runs_on_the_model_it_names_whatever_local_box_a_role_keeps_it_under(
        room, starts, monkeypatch, box, named, local):
    """A role's Local box runs the configured local model, never the id the role keeps under it: a cited start naming
    that id (a subscription's, an API connection's, a bare cloud id) runs on that route, and the room it registers keeps
    it as my human's choice, for its next work too. The configured local model, named, is the local lane. A
    subscription with a local label is no choice: refused, never followed."""
    from ouroboros.tools.control_models import resolve_model
    from supervisor import queue

    root, _client = room
    configured = {"LOCAL_MODEL_SOURCE": "Qwen/Qwen3-8B-GGUF", "LOCAL_MODEL_FILENAME": "qwen3-8b-q4_k_m.gguf"}
    for key, value in configured.items():  # not route keys: a start reads its task's settings, else this environment
        monkeypatch.setenv(key, value)
    save_owner({**OWNER, **configured, **box})
    event = starts.named(named, True, project_name="Orchard Plans", workspace="none", model_scope="new_room")
    assert starts.admitted(event)["status"] == "scheduled"
    pair = {"model": named, "use_local": local}
    assert queue.PENDING[-1]["metadata"]["lead"] == {"source": "owner_words", "cited": "Use the other route", **pair}
    row = _registry_row(root, "orchard-plans")
    assert row["model_choice"] == {"kind": "model", **pair} and row.get("model_choice_copied", False) is False
    later = {"id": "later", "project_id": "orchard-plans"}
    route_choice.capture_lead(later, root)
    assert later["metadata"]["lead"] == {"source": "room", **pair}
    # The room's next start naming the same id meets the same route: the room's own choice, never a refused other one.
    assert starts.named(named, False, project_name="Orchard Plans", workspace="none")["metadata"]["lead"] == {
        "source": "room", **pair}
    with pytest.raises(ValueError, match="never runs on the local lane"):
        resolve_model(f"{SOL} (local)")


def test_suggested_routes_keep_the_lane_each_slot_states_and_no_box_relabels_an_id(room, monkeypatch):
    """A role's suggested row is the route its id names: under an unchecked box a trailing label is a network id's own
    text, a checked box leaves the id the route it names (the configured local model is the lane's own row), and a slot
    without a box states its lane by its label. A typed id states no lane, so its label still names the local lane."""
    from ouroboros.tools.control_models import known_models, resolve_model

    named = "claudexor@x::codex=m (local)"
    configured = {"LOCAL_MODEL_SOURCE": "Qwen/Qwen3-8B-GGUF", "LOCAL_MODEL_FILENAME": "qwen3-8b-q4_k_m.gguf"}
    for key, value in configured.items():
        monkeypatch.setenv(key, value)
    save_owner({**OWNER, **configured, "OUROBOROS_MODEL": named, "USE_LOCAL_LIGHT": True,
                "OUROBOROS_MODEL_VISION": "fixture-gguf (local)"})
    assert {(row["model"], row["use_local"]) for row in known_models() if row["source"] == "local configuration"} == {
        (named, False), ("openai::light-model", False), ("fixture-gguf", True), (LUNA, False),
        ("qwen3-8b-q4_k_m.gguf", True)}
    with pytest.raises(ValueError, match="never runs on the local lane"):
        resolve_model(named)
    with pytest.raises(ValueError, match=r"\n- fixture-gguf \(local\) \[local configuration\]"):
        resolve_model("fixture")


def test_a_minds_primary_uses_the_same_carrier_and_cannot_be_recaptured(room):
    from ouroboros.route_choice import capture_lead

    root, client = room
    task = {'id': 'cyber-start', 'source': 'promote_chat_to_task', 'project_id': 'alpha',
            'metadata': {'lead': {'source': 'mind', 'model': OPUS, 'use_local': False}}}
    capture_lead(task, root)
    assert task['metadata']['lead']['source'] == 'mind'
    client.post('/api/owner/chat-model', json={**CHOSEN, 'project_id': 'alpha'})
    capture_lead(task, root, admitted=True, project=projects.get_project(root, 'alpha'))
    assert task['metadata']['lead'] == {'source': 'mind', 'model': OPUS, 'use_local': False}
    ctx = _ctx(task['metadata'])
    route_choice.bind_task_route(ctx, task['metadata'], presence=False)
    assert ctx.task_model_override == OPUS and ctx.task_route_source == 'mind'
    legacy_pair = {'model_role': 'lead', 'model': OPUS, 'use_local_model': False}
    route_choice.bind_task_route(ctx, legacy_pair, presence=False)
    assert ctx.task_model_override is None
    route_choice.bind_task_route(ctx, legacy_pair, presence=True)
    assert ctx.task_model_override == OPUS and ctx.task_route_source == 'presence'


@pytest.mark.parametrize("project_id", ["", "alpha"], ids=["main-chat", "project"])
def test_a_fast_choice_waits_on_other_sources_and_returns_with_the_subscription(tier_room, project_id, monkeypatch):
    from ouroboros.composer_cognition import new_work_choice, saved_choice
    from ouroboros.gateway.projects import _answered_row

    root, client = tier_room
    save_owner({**_saved(), "ANTHROPIC_API_KEY": "synthetic-first"})
    monkeypatch.setattr("ouroboros.routing_policy.require_room_rules", lambda *_args: None)
    scope = {"project_id": project_id} if project_id else MAIN_CHAT
    first = _shown(client, project_id)
    chat_id = first.get("chat_id", 1)
    token = saved_choice(root, project_id)["choice_token"]
    taken = _room_pick(client, "fast", scope)
    assert taken.is_success and taken.json()["processing_target"] == first["processing_target"]
    # The token for a new message names only its model. The acceptance carries the tier just chosen.
    accepted = new_work_choice(root, chat_id, "hello", None, token)
    assert accepted["processing"] == _room_tier(SOL) and accepted["processing_choice"] == ""

    for pick, expected in ((CHOSEN, "fast"), ({**CHOSEN, "model": OPUS}, ""), ({"kind": "rules"}, ""), (CHOSEN, "fast")):
        answer = client.post(CHAT_MODEL, json={**pick, **scope})
        assert answer.is_success, answer.text
        shown = _shown(client, project_id)
        if pick["kind"] == "rules":
            assert shown["model_choice"]["fallback"] == {**CHOSEN, "model": OPUS}
        for value in (answer.json(), shown):
            assert value["processing_choice"] == expected and value["processing_target"] == shown["processing_target"]
            assert value.get("processing_withheld", "") == ("" if expected else "fast")
            assert not {"processing_chosen_on", "processing_connection", "processing_accelerated",
                        "processing_recipient"} & value.keys()
        if project_id:
            direct = _answered_row(_registry_row(root, project_id))
            assert direct["processing_choice"] == expected and "processing_accelerated" not in direct
        task = {"id": "next", "project_id": project_id}
        route_choice.capture_lead(task, root)
        assert task["metadata"]["processing"] == _room_tier(SOL)
        assert send_processing_preference(task["metadata"], ASTRA, False, "lead") == "fast"
        assert send_processing_preference(task["metadata"], "claudexor@desk::codex=other", False, "lead") == ""
        assert send_processing_preference(task["metadata"], OPUS, False, "lead") == ""


@pytest.mark.parametrize("project_id", ["", "alpha"], ids=["main-chat", "project"])
def test_legacy_fast_keeps_waiting_across_model_changes_until_chosen_again(tier_room, project_id):
    from ouroboros.composer_cognition import _update_room, saved_choice

    root, client = tier_room
    save_owner({**_saved(), "ANTHROPIC_API_KEY": "synthetic-first"})
    scope = {"project_id": project_id} if project_id else MAIN_CHAT
    if project_id:
        _update_room(root, project_id, lambda row: row.update(processing_choice="fast", model_choice=CHOSEN))
    else:
        save_owner({**_saved(), MAIN_CHAT_TIER: "fast", "OUROBOROS_MAIN_CHAT_MODEL": ASTRA})
    for index, model in enumerate((ASTRA, OPUS, SOL)):
        assert client.post(CHAT_MODEL, json={**CHOSEN, **scope, "model": model}).is_success
        shown = _shown(client, project_id)
        assert shown["processing_withheld"] == "fast" and not shown["processing_choice"]
        assert saved_choice(root, project_id)["processing_chosen_on"] == []
        if not project_id:
            assert config.role_tier_document(_saved())[MAIN_CHAT_TIER] == ("fast" if index == 0 else "fast@[]")
            assert "processing_choice" not in projects.create_project(root, f"legacy-{index}")
    assert _room_pick(client, "fast", scope).json()["previous_processing_choice"] == "fast"
    assert _shown(client, project_id)["processing_choice"] == "fast"
    assert saved_choice(root, project_id)["processing_chosen_on"] == [SOL, False]


@pytest.mark.parametrize("project_id,tier", [("", "fast"), ("alpha", "fast"), ("alpha", "ultrafast")])
def test_paid_choice_requires_the_target_shown_before_the_model_or_api_key_changed(tier_room, project_id, tier):
    from ouroboros.composer_cognition import new_work_choice, saved_choice
    from ouroboros.provider_connections import live_connection_account

    root, client = tier_room
    scope = {"project_id": project_id} if project_id else MAIN_CHAT
    old = _shown(client, project_id)["processing_target"]
    save_owner({**_saved(), "ANTHROPIC_API_KEY": "synthetic-first"})
    answer = client.post(CHAT_MODEL, json={**scope, "kind": "model", "model": OPUS})
    assert answer.is_success
    target = answer.json()["processing_target"]
    assert target and target != old
    before = _saved(), _registry(root)
    for condition in ({}, {"if_target": old}, {"if_target": ""}):
        refused = client.post(CHAT_PROCESSING, json={**scope, "processing": tier, **condition})
        assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere"
        assert refused.json()["saved"] is False and (_saved(), _registry(root)) == before
    click = {**scope, "processing": tier, "if_target": target}
    receipt = client.post(CHAT_PROCESSING, json=click)
    assert receipt.is_success and receipt.json()["processing_target"] == target
    connection = live_connection_account(OPUS)
    assert connection.startswith("api:anthropic#") and connection not in receipt.text
    assert "synthetic-first" not in receipt.text
    saved = saved_choice(root, project_id)
    assert saved["processing_connection"] == connection and saved["processing_chosen_on"] == [OPUS, False]
    assigned = new_work_choice(root, _shown(client, project_id).get("chat_id", 1), "New task", None, saved["choice_token"])
    work = route_choice.new_work_carriers(assigned)
    assert work["processing"] == _room_tier(OPUS, tier, connection=connection)
    assert send_processing_preference(work, OPUS, False, "lead") == tier
    save_owner({**_saved(), "ANTHROPIC_API_KEY": "synthetic-replacement"})
    assert live_connection_account(OPUS) != connection
    assert _shown(client, project_id)["processing_withheld"] == tier
    assert send_processing_preference(work, OPUS, False, "lead") == ""
    before = _saved(), _registry(root)
    assert client.post(CHAT_PROCESSING, json=click).status_code == 409 and (_saved(), _registry(root)) == before
    assert _room_pick(client, tier, scope).is_success
    assert saved_choice(root, project_id)["processing_connection"] == live_connection_account(OPUS)
    assert send_processing_preference(work, OPUS, False, "lead") == ""


@pytest.fixture
def sdk_chat(tier_room, monkeypatch):
    root, client = tier_room
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("OPENAI_PROJECT_ID", "fixture-project-A")
    monkeypatch.setenv("OPENAI_ORG_ID", "fixture-org-A")
    model = "openai::fixture"
    save_owner({**_saved(), "OPENAI_API_KEY": "fixture-key", "OPENAI_API_SURFACE": "responses"})
    selected = client.post(CHAT_MODEL, json={**MAIN_CHAT, "kind": "model", "model": model})
    assert selected.is_success, selected.text
    asked = tier_choices._asked(model, "", connection="openai")
    return root, client, {**MAIN_CHAT, "processing": "ultrafast", "confirmed": asked,
                          "if_target": selected.json()["processing_target"]}


@pytest.mark.parametrize("token", [True, False])
def test_main_chat_ultrafast_keeps_the_confirmed_sdk_account(sdk_chat, token):
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, send_processing_options
    from ouroboros.provider_connections import processing_revision
    from ouroboros.transport_custody import apply_processing_preference

    root, client, pick = sdk_chat
    model = pick["confirmed"]["model"]
    if not token:  # the connection guard also serves clients without an if_target
        pick.pop("if_target")
    reply = client.post(CHAT_PROCESSING, json=pick)
    assert reply.is_success and reply.json()["processing_choice"] == "ultrafast", reply.text
    target = resolve_target(model, require_configured=True)
    raw = target["dispatch_account"]
    witness = processing_revision(raw, target=target)
    assert witness != raw and witness not in reply.text
    assert _saved()[MAIN_CHAT_TIER] == "ultrafast@" + tier_choices.chat_consent_word([model, False, ""], witness)
    work = tier_choices._main_work(root, "confirmed-api")
    assert work["processing"] == {**_confirmed(model, ""), "connection": witness}
    options = send_processing_options(work, model, False, "lead")
    assert options == {"processing_preference": "ultrafast", "processing_connection": (witness, "")}
    target["processing_preference"] = processing_on_target(target, "ultrafast", options["processing_connection"])
    payload = {}
    apply_processing_preference(target, payload)
    assert payload == {"service_tier": "ultrafast"}


@pytest.mark.parametrize("durable", [False, True])
def test_main_chat_fast_checks_its_api_payer_before_queue_lock(tier_room, monkeypatch, durable):
    from ouroboros import room_choices
    from supervisor import queue

    _, client = tier_room
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-launch")
    assert client.post(CHAT_MODEL, json={**MAIN_CHAT, "kind": "model", "model": "openai::fixture"}).is_success
    pick = _room_pick(client, "fast")
    assert pick.is_success, pick.text
    expected = main_chat_choice()
    original = room_choices._api_target
    reads = []

    def observe(model):
        reads.append(queue._queue_lock._is_owned())
        return original(model)

    monkeypatch.setattr(room_choices, "_api_target", observe)
    task = {"id": "queue-fast", "type": "task", "metadata": {"owner_ingress": True}}
    if durable:
        admitted = queue.enqueue_with_admission_receipt(task, durable=True)
    else:
        admitted = queue.enqueue_task(task)
    assert not admitted.get("_admission_blocked"), admitted
    assert reads and not any(reads)
    assert admitted["metadata"]["processing"] == route_choice.room_processing(expected)
    assert admitted["metadata"]["processing"]["bound_tier"] == "fast"
    assert admitted["metadata"]["processing"]["connection"].startswith("proc:")


@pytest.mark.parametrize("change", ["default", "project", "organization"])
def test_main_chat_ultrafast_withholds_another_sdk_account(sdk_chat, monkeypatch, change):
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, send_processing_options

    root, client, pick = sdk_chat
    model = pick["confirmed"]["model"]
    assert client.post(CHAT_PROCESSING, json=pick).is_success
    original = resolve_target(model)
    work = tier_choices._main_work(root, "before-move")
    guard = send_processing_options(work, model, False, "lead")["processing_connection"]
    before = _saved()
    if change == "default":
        monkeypatch.delenv("OPENAI_PROJECT_ID")
        monkeypatch.delenv("OPENAI_ORG_ID")
    else:
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"OpenAI-{change}: fixture-B")
    moved = resolve_target(model)
    assert moved["dispatch_account"] == original["dispatch_account"]
    assert processing_on_target(moved, "ultrafast", guard) == ""
    assert send_processing_options(work, model, False, "lead") == {"processing_preference": ""}
    assert _shown(client)["processing_withheld"] == "ultrafast"
    assert tier_choices._main_work(root, "after-move")["processing"] == {"source": "default"}
    stale = tier_choices._chat_ultrafast(client, pick["confirmed"])
    assert stale.status_code == 409 and stale.json()["saved"] is False and _saved() == before


def test_main_chat_ultrafast_cannot_pair_a_prepared_target_with_another_confirmation(sdk_chat, monkeypatch):
    from ouroboros.gateway import owner_effort

    _, client, pick = sdk_chat
    before = _saved()
    prepare = owner_effort.processing_target

    def move_after_preparation(*args, **kwargs):
        target = prepare(*args, **kwargs)
        monkeypatch.setenv("OPENAI_PROJECT_ID", "fixture-project-B")
        return target

    with monkeypatch.context() as other:
        other.setenv("OPENAI_PROJECT_ID", "fixture-project-B")
        pick["confirmed"] = tier_choices._asked(pick["confirmed"]["model"], "", connection="openai")
    monkeypatch.setattr(owner_effort, "processing_target", move_after_preparation)
    reply = client.post(CHAT_PROCESSING, json=pick)
    assert reply.status_code == 409 and reply.json()["saved"] is False and _saved() == before


def test_main_chat_ultrafast_reports_an_unrecorded_save(sdk_chat, monkeypatch):
    _, client, pick = sdk_chat
    monkeypatch.setattr("ouroboros.provider_connections.record_connection_revisions", lambda *_a, **_kw: None)
    reply = client.post(CHAT_PROCESSING, json=pick)
    assert reply.status_code == 500 and reply.json()["saved"] is True
    assert reply.json()["post_commit_failed"] == "Ultrafast confirmation"
    assert _shown(client)["processing_withheld"] == "ultrafast"


@pytest.mark.parametrize("project_id", ["", "alpha"], ids=["main-chat", "project"])
@pytest.mark.parametrize("source", ["launch", "mixed", "shadowed", "colab"])
def test_explicit_room_fast_can_use_a_launch_or_unrecorded_key(tier_room, monkeypatch, project_id, source):
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import processing_on_target, send_processing_options
    from ouroboros.provider_connections import live_processing_revision

    root, client = tier_room
    scope = {"project_id": project_id} if project_id else MAIN_CHAT
    model = "openai::fixture"
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "a" * 12)
    if source in ("launch", "shadowed"):
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic-launch")
    if source in ("mixed", "shadowed"):
        save_owner({**_saved(), "OPENAI_API_KEY": "synthetic-saved"})
    if source == "mixed":
        monkeypatch.setenv("OPENAI_API_SURFACE", "responses")
    assert client.post(CHAT_MODEL, json={**scope, "kind": "model", "model": model}).is_success
    if source == "colab":
        from ouroboros.colab_bootstrap import build_colab_settings, write_colab_settings

        drive = build_colab_settings({"OPENAI_API_KEY": "synthetic-saved"}, models={"OUROBOROS_MODEL": model})

        def boot():
            with monkeypatch.context() as notebook:  # the notebook writes Drive before exporting the server paths
                notebook.setattr(config, "SETTINGS_PATH", root.parent / "kernel.json")
                write_colab_settings(root, drive)

        boot()
        first = _shown(client, project_id)["processing_target"]
        boot()
        assert first and first != _shown(client, project_id)["processing_target"]
        assert client.post(CHAT_PROCESSING, json={**scope, "processing": "fast", "if_target": first}).status_code == 409
    before = live_processing_revision(model)
    assert before.startswith("proc:")
    shown = _shown(client, project_id)["processing_target"]
    assert shown
    extra = {} if project_id else {"confirmed": tier_choices._asked(model, "", connection="openai")}
    refused = client.post(CHAT_PROCESSING, json={**scope, "processing": "ultrafast", "if_target": shown, **extra})
    assert refused.status_code == 409 and refused.json()["saved"] is False
    if source == "colab" and not project_id:
        assert "no saved revision" in refused.text and "save another tier" in refused.text
    reply = client.post(CHAT_PROCESSING, json={**scope, "processing": "fast", "if_target": shown})
    assert reply.is_success and reply.json()["processing_choice"] == "fast", reply.text
    assert reply.json()["processing_target"] == _shown(client, project_id)["processing_target"]
    saved = saved_choice(root, project_id)
    witness = saved["processing_connection"]
    assert witness == live_processing_revision(model)
    assert (witness == before) == bool(project_id)  # only Main chat rewrites Settings
    assert "synthetic-" not in reply.text and witness not in reply.text
    work = route_choice.new_work_carriers(saved)
    guard = send_processing_options(work, model, False, "lead")["processing_connection"]
    assert guard[0] == witness
    target = resolve_target(model, require_configured=True)
    assert target["api_key"] == ("synthetic-launch" if source == "launch" else "synthetic-saved")
    if source == "mixed":
        assert not _saved().get("OPENAI_API_SURFACE") and target["api_surface"] == "responses"
    assert processing_on_target(target, "fast", guard) == "fast"
    monkeypatch.setattr("ouroboros.route_health._session_boot_id", lambda: "b" * 12)
    if witness.startswith("proc:"):
        assert not processing_on_target(resolve_target(model), "fast", guard)
        assert route_choice.task_processing(work, (model, False)) is None
    if project_id or source in ("launch", "mixed"):
        assert _shown(client, project_id)["processing_withheld"] == "fast"
        assert client.post(CHAT_PROCESSING, json={**scope, "processing": "fast", "if_target": shown}).status_code == 409
        assert _room_pick(client, "fast", scope).json()["processing_choice"] == "fast"


def test_launch_chat_fast_needs_the_record_of_the_file_just_saved(tier_room, monkeypatch):
    from ouroboros import provider_connections as pc

    root, client = tier_room
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-launch")
    model = "openai::fixture"
    assert client.post(CHAT_MODEL, json={**MAIN_CHAT, "kind": "model", "model": model}).is_success
    with monkeypatch.context() as fault:
        fault.setattr(pc, "record_connection_revisions", lambda *_a, **_kw: None)
        reply = _room_pick(client, "fast")
    assert reply.status_code == 500 and reply.json()["saved"] is True
    assert reply.json()["post_commit_failed"] == "Fast confirmation"
    assert _shown(client)["processing_withheld"] == "fast"
    assert saved_choice(root)["processing_chosen_on"] == []
    assert _room_pick(client, "fast").is_success
    assert saved_choice(root)["processing_connection"] == pc.live_processing_revision(model)


def test_follow_main_and_rules_use_the_ordinary_route_as_shown(tier_room, monkeypatch):
    root, client = tier_room
    save_owner({**_saved(), "ANTHROPIC_API_KEY": "synthetic-first"})
    monkeypatch.setattr("ouroboros.routing_policy.require_room_rules", lambda *_args: None)
    scope = {"project_id": "alpha"}
    assert client.post(CHAT_MODEL, json={**scope, "kind": "main"}).is_success
    assert client.post(CHAT_MODEL, json={**MAIN_CHAT, "kind": "rules"}).is_success
    assert _shown(client)["model_choice"]["fallback"] == {"kind": "main"}
    read = [_shown(client, pid)["processing_target"] for pid in ("alpha", "")]
    assert _main_model(client, ASTRA).is_success
    for index, where in enumerate((scope, MAIN_CHAT)):
        refused = client.post(CHAT_PROCESSING, json={**where, "processing": "fast", "if_target": read[index]})
        assert refused.status_code == 409 and refused.json()["saved"] is False
        assert _room_pick(client, "fast", where).is_success
    assert _main_model(client, OPUS).is_success
    for pid in ("", "alpha"):
        assert _shown(client, pid)["processing_withheld"] == "fast"
    save_owner({**_saved(), ROLES: json.dumps({"main": "economy"})})
    copied = projects.create_project(root, "current-economy", origin="owner_ui")
    assert copied["processing_choice"] == "economy" and copied["processing_choice_copied"]
    assert _main_model(client, SOL).is_success
    assert _shown(client)["processing_choice"] == "fast"
    assert _shown(client, "alpha")["processing_choice"] == "fast"
    copied = projects.create_project(root, "other-source", initial_choice={"model_choice": {**CHOSEN, "model": OPUS}})
    assert "processing_choice" not in copied and "processing_accelerated" not in copied


def test_compact_state_keeps_the_main_route_shown_to_following_rooms(tier_room, monkeypatch):
    _, client = tier_room
    scope = {"project_id": "alpha"}
    chosen = client.post(CHAT_MODEL, json={**scope, "kind": "main"})
    assert chosen.is_success, chosen.text
    target = chosen.json()["processing_target"]
    assert target
    picked = client.post(CHAT_PROCESSING, json={**scope, "processing": "fast", "if_target": target})
    assert picked.is_success, picked.text

    summary_rows = projects._summary_rows

    def swap_connection(*args, **kwargs):
        save_owner({"OUROBOROS_MODEL": OPUS, "ANTHROPIC_API_KEY": "synthetic-second"})
        return summary_rows(*args, **kwargs)

    monkeypatch.setattr(projects, "_summary_rows", swap_connection)
    response = client.get("/api/state", params={"view": "compact"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert "task_bindings" not in body
    assert route_choice.following_route("main") == (OPUS, False)
    assert body["main_route"] == {"model": SOL, "use_local": False}
    row = next(item for item in body["projects"] if item["id"] == "alpha")
    assert row["model_choice"] == {"kind": "main"}
    assert row["processing_target"] == body["main_chat"]["processing_target"] == target
    assert row["processing_choice"] == "fast" and "processing_withheld" not in row


@pytest.mark.parametrize("project_id,tier", [("", "fast"), ("alpha", "fast"), ("", "ultrafast"), ("alpha", "ultrafast")])
def test_an_engine_name_never_transfers_acceleration_to_another_server(tier_room, project_id, tier):
    from ouroboros.composer_cognition import _update_room, new_work_choice
    from ouroboros.remote_placement import processing_recipient
    from tests._remote_recipient_fixtures import ENGINE, STORE_AGAIN, THERE, _grant, _settings, _write

    root, client = tier_room
    scope = {"project_id": project_id} if project_id else MAIN_CHAT
    settings = _settings(OUROBOROS_MAIN_CHAT_MODEL=THERE, grants=[_grant("main_chat")])
    _write(settings)
    if project_id:
        _update_room(root, project_id, lambda row: row.update(model_choice={**CHOSEN, "model": THERE}))
    shown = _shown(client, project_id)
    recipient = processing_recipient(ENGINE, settings)
    assert recipient and shown["processing_target"]
    click = {**scope, "processing": tier, "if_target": shown["processing_target"]}
    if tier == "ultrafast" and not project_id:
        click["confirmed"] = {"model": THERE, "use_local": False, "account": ""}
        assert client.post(CHAT_PROCESSING, json={k: v for k, v in click.items() if k != "if_target"}).status_code == 409
    chosen = client.post(CHAT_PROCESSING, json=click)
    assert chosen.is_success, chosen.text
    assert "processing_recipient" not in chosen.json() and "processing_recipient" not in _shown(client, project_id)
    saved = saved_choice(root, project_id)
    assert saved["processing_recipient"] == recipient
    if project_id:
        assert _registry_row(root, project_id)["processing_accelerated"]["recipient"] == recipient
    elif tier == "fast":
        assert json.loads(_saved()[MAIN_CHAT_TIER].partition("@")[2]) == [THERE, False, recipient]
    accepted = new_work_choice(root, shown.get("chat_id", 1), "A new work", None, saved["choice_token"])
    expected = (_confirmed(THERE, "", recipient=recipient) if tier == "ultrafast" and not project_id
                else _room_tier(THERE, tier, recipient=recipient))
    assert accepted["processing_choice"] == "" and accepted["processing"] == expected
    assert "processing_recipient" not in accepted
    assert route_choice.new_work_carriers(accepted)["processing"] == expected
    original = _saved()
    _write({**original, **_settings(trust=STORE_AGAIN, OUROBOROS_MAIN_CHAT_MODEL=THERE,
                                     grants=[_grant("main_chat", store=STORE_AGAIN)])})
    moved = _shown(client, project_id)
    assert moved["processing_target"] != shown["processing_target"]
    assert not moved["processing_choice"] and moved["processing_withheld"] == tier
    before = _saved(), _registry(root)
    assert client.post(CHAT_PROCESSING, json=click).status_code == 409
    assert before == (_saved(), _registry(root))
    _write(original)
    assert _shown(client, project_id)["processing_choice"] == tier


def test_a_slow_project_creation_never_pairs_a_main_tier_with_a_replacement_api_key(tier_room):
    from ouroboros.provider_connections import live_connection_account

    root, client = tier_room
    save_owner({"OUROBOROS_MODEL": OPUS, "ANTHROPIC_API_KEY": "synthetic-first"})
    confirmed = _main_tier(client, "fast", _binding("anthropic"))
    assert confirmed.is_success, confirmed.text
    before = config.load_settings(strict=True)
    seeded = projects.create_project(root, "first", settings=before)
    revision = live_connection_account(OPUS)
    assert revision and seeded["processing_accelerated"] == {
        "tier": "fast", "chosen_on": [OPUS, False], "connection": revision, "generation": 0}
    save_owner({**_saved(), "ANTHROPIC_API_KEY": "synthetic-next"})
    assert live_connection_account(OPUS) != revision
    delayed = projects.create_project(root, "second", settings=before)
    assert "processing_accelerated" not in delayed and "processing_choice" not in delayed
    assert _main_tier(client, "fast", _binding("anthropic")).is_success
    assert "processing_accelerated" not in new_room_choice(before)
    assert new_room_choice()["processing_accelerated"]["connection"] == live_connection_account(OPUS)
