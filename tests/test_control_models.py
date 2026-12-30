"""Cited model choices preserve owner authority and explicit route identities."""
import json

import pytest

from tests.test_place_focus import focus as focus


def test_public_inventory_never_suggests_models_on_a_private_builtin_route(monkeypatch):
    from ouroboros.tools.control_models import known_models, resolve_model

    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", "https://gateway.invalid/v1")
    monkeypatch.setattr("ouroboros.provider_connections.configured_connections",
                        lambda: [("openrouter", ""), ("openrouter", "team")])
    monkeypatch.setattr("ouroboros.config.get_fallback_models", lambda: [])
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda role: ("vendor/private-configured", False))
    monkeypatch.setattr("ouroboros.settings_integrity.runtime_catalog_settings", lambda: {})
    monkeypatch.setattr("ouroboros.settings_integrity.runtime_setting", lambda *_: "")
    monkeypatch.setattr("ouroboros.llm_capability_policy.recorded_openrouter_catalog",
                        lambda: ({"vendor/public-model": {}}, "2026-11-28"))
    assert {row["model"]: row["source"] for row in known_models()} == {
        "vendor/private-configured": "local configuration",
        "openrouter@team::vendor/public-model": "host's cached OpenRouter catalogue (observed 2026-11-28)",
    }
    choice, note = resolve_model("vendor/public-model", model_as_typed=True)
    assert choice["model"] == "vendor/public-model" and "not verified" in note


@pytest.mark.parametrize("failure", ["policy", "supervisor", "storage", None])
def test_cited_main_write_distinguishes_refusal_uncertainty_and_success(model_start, monkeypatch, failure):
    from ouroboros.deployment_policy import DeploymentPolicyRefusal
    from ouroboros.safety_config import SupervisorOwnerRefusal
    from ouroboros.tools.control_models import cited_switch

    ctx, _events = model_start
    writes = []
    def write(*args, **kwargs):
        writes.append(True)
        if failure == "policy":
            raise DeploymentPolicyRefusal("managed route")
        if failure == "supervisor":
            raise SupervisorOwnerRefusal("owner-controlled")
        if failure == "storage":
            raise OSError("storage unavailable")
        return {"ok": True}
    monkeypatch.setattr("ouroboros.gateway.owner_effort._write_main_route", write)
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *_: None)
    result = cited_switch(ctx, model="vendor/chosen", owner_words="Please use the other one",
                          scope="main", project_id="", model_as_typed=True)
    assert writes == [True]
    assert ("refused by deployment policy" in result) is (failure == "policy")
    assert ("Your human changes Main in Settings → Models" in result) is (failure == "supervisor")
    assert ("not confirmed" in result) is (failure == "storage")
    assert ('"ok": true' in result) is (failure is None)


def test_cited_model_only_command_does_not_transfer_main_ultrafast(model_start, tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros.tools.control_models import cited_switch

    ctx, _ = model_start
    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    initial = {"OUROBOROS_MODEL": "vendor/old", "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"ultrafast"}'}
    path.write_text(json.dumps(initial))
    recents = []
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *args: recents.append(args))

    def command():
        return cited_switch(ctx, model="vendor/new", owner_words="Please use the other one",
                            scope="main", project_id="", model_as_typed=True)

    result = command()
    assert "Confirm Ultrafast" in result and "Standard or Default" in result
    assert not recents and json.loads(path.read_text()) == initial
    path.write_text(json.dumps({**initial, "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"fast"}'}))
    assert '"ok": true' in command()
    assert len(recents) == 1
    saved = config.role_tier_document(json.loads(path.read_text()))
    assert saved["OUROBOROS_MODEL"] == "vendor/new" and json.loads(saved["OUROBOROS_MODEL_PROCESSING_PREFERENCES"])["main"] == "fast"


@pytest.fixture
def model_start(tmp_path, monkeypatch):
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools import control_routing

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="caller", task_metadata={})
    ctx._owner_directives = [{"source": "initial_user", "content": "Please use the other one, then keep the report complete."}]
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    events = []
    monkeypatch.setattr(control_routing, "send_act",
                        lambda _ctx, event, **_kw: events.append(event) or {"status": "queued"})
    monkeypatch.setattr(control_routing, "_promotion_pool_disabled_from_snapshot", lambda _ctx: "")
    from ouroboros.tools.tool_result import _install_tool_result_sidecar, _restore_tool_result_sidecar
    token = _install_tool_result_sidecar(ctx, object())
    try:
        yield ctx, events
    finally:
        _restore_tool_result_sidecar(token)


@pytest.fixture
def configured_model_start(model_start, monkeypatch):
    from ouroboros.tools import control_models

    monkeypatch.setattr(control_models, "known_models", lambda: [
        {"model": "vendor/fast-one", "use_local": False}, {"model": "vendor/fast-two", "use_local": False}])
    return model_start


@pytest.mark.parametrize("cite", ["", "words never spoken"])
def test_a_model_without_verified_words_is_a_typed_refusal_with_no_uncited_retry(configured_model_start, cite):
    from ouroboros.tools.control_routing import _start_task
    from ouroboros.tools.tool_result import _published_tool_result

    ctx, events = configured_model_start
    text = _start_task(ctx, "Write the report", title="Report", model="vendor/fast-one", owner_words=cite)
    assert not events
    result = _published_tool_result(ctx, None)
    assert result.status == "error" and result.code == "TOOL_ARG_ERROR"
    assert "omit owner_words" not in text and "as your own" not in text


@pytest.mark.parametrize("model,starts", [("fast", False), ("vendor/fast-one", True), ("vendor/unlisted", True)])
def test_model_suggestions_never_guess_or_admit_a_route(configured_model_start, model, starts):
    from ouroboros.tools.control_routing import _start_task

    ctx, events = configured_model_start
    text = _start_task(ctx, "Write the report", title="Report", model=model, owner_words="use the other one")
    assert bool(events) is starts
    if not starts:
        assert "vendor/fast-one" in text and "vendor/fast-two" in text
    else:
        assert events[0]["metadata"]["lead"] == {"source": "owner_words", "model": model, "use_local": False,
                                                   "cited": "use the other one"}
        assert events[0]["owner_corpus"][-1]["content"] == ctx._owner_directives[0]["content"]
        if model == "vendor/unlisted":
            assert "not verified" in text


def test_an_unreadable_local_catalog_preserves_the_typed_choice(model_start, monkeypatch):
    from ouroboros.tools import control_models, control_routing

    ctx, events = model_start
    def unreadable():
        raise OSError("unavailable")
    monkeypatch.setattr(control_models, "known_models", unreadable)
    text = control_routing._start_task(ctx, "Write", title="Report", model="arbitrary/new", owner_words="use the other one")
    assert "not verified" in text and events[0]["metadata"]["lead"]["model"] == "arbitrary/new"


def test_cyber_start_names_the_minds_choice_without_overruling_a_room_owner(configured_model_start, monkeypatch):
    from ouroboros import route_choice, lead_fact
    from ouroboros.tools import control_models, control_routing

    ctx, events = configured_model_start
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-one")
    ctx.task_metadata = events[0]["metadata"]
    assert ctx.task_metadata == {"lead": {"source": "mind", "model": "vendor/fast-one", "use_local": False}}
    route_choice.bind_task_route(ctx, ctx.task_metadata, presence=False)
    assert ctx.task_model_override == "vendor/fast-one" and lead_fact.primary_basis(ctx) == "mind"
    owned = {"id": "room", "model_choice": {"kind": "model", "model": "owner/choice", "use_local": False}}
    # A model the room only started with is not their choice for that room.
    monkeypatch.setattr(control_models, "read_room", lambda *a, **k: {**owned, "model_choice_copied": True})
    events.clear()
    control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-two")
    assert events[0]["metadata"]["lead"] == {"source": "mind", "model": "vendor/fast-two", "use_local": False}
    events.clear()
    control_routing._start_task(ctx, "Write", title="Report", model="owner/choice")
    assert events[0]["metadata"]["lead"] == {"source": "room", "model": "owner/choice", "use_local": False, "copied": True}
    monkeypatch.setattr(control_models, "read_room", lambda *a, **k: owned)
    events.clear()
    text = control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-two")
    assert not events and "choice for this room binds" in text
    control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-two", owner_words="use the other one")
    assert events[0]["metadata"]["lead"]["source"] == "owner_words"


def test_cyber_start_in_main_never_overrules_the_model_my_human_saved_for_the_main_chat(configured_model_start, monkeypatch):
    """A start without a room lands in the Main chat. The model saved for that chat is my human's own choice there:
    it binds like a room's, whatever Main the role's model is. A Main chat that follows Main binds nothing, an
    unknown or inactive room still refuses the start, and cited words still change the model for one work."""
    from ouroboros.tools import control_models, control_routing

    ctx, events = configured_model_start
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    saved = {"model_choice": {"kind": "model", "model": "owner/main-chat", "use_local": False}, "processing_choice": ""}
    monkeypatch.setattr(control_models, "main_chat_choice", lambda *a, **k: saved)
    text = control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-two")
    assert not events and "choice for the Main chat binds" in text
    control_routing._start_task(ctx, "Write", title="Report", model="owner/main-chat")
    assert events[0]["metadata"]["lead"] == {"source": "room", "model": "owner/main-chat", "use_local": False}
    events.clear()
    control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-two", owner_words="use the other one")
    assert events[0]["metadata"]["lead"]["source"] == "owner_words"
    events.clear()
    # The Main chat follows Main the role: no choice of my human's is saved for it, so the mind may choose.
    monkeypatch.setattr(control_models, "main_chat_choice",
                        lambda *a, **k: {"model_choice": {"kind": "main"}, "processing_choice": ""})
    control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-two")
    assert events[0]["metadata"]["lead"] == {"source": "mind", "model": "vendor/fast-two", "use_local": False}
    events.clear()

    def gone(*_args, **_kwargs):
        raise ValueError("Project 'gone' is unavailable")

    monkeypatch.setattr(control_models, "read_room", gone)
    text = control_routing._start_task(ctx, "Write", title="Report", model="vendor/fast-two")
    assert not events and "unavailable" in text


FAST_ONE = {"kind": "model", "model": "vendor/fast-one", "use_local": False}


def _lead(cited: bool, **more) -> dict:
    basis = {"source": "owner_words", "cited": "use the other one"} if cited else {"source": "mind"}
    return {**basis, "model": FAST_ONE["model"], "use_local": False, **more}


@pytest.fixture
def room_start(configured_model_start, tmp_path, monkeypatch):
    """A start in Cyber Pro over a real registry: ``start(cited, **arguments)`` answers its one event and reply."""
    from ouroboros import config
    from ouroboros.tools.control_routing import _start_task

    ctx, events = configured_model_start
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")

    def start(cited, *, model="vendor/fast-one", **arguments):
        events.clear()
        text = _start_task(ctx, "Write", title="Report", model=model, owner_words="use the other one" if cited else "",
                           **arguments)
        return (events[0] if events else None), text

    return ctx, start


@pytest.mark.parametrize("scope", [None, "", "work", "new_room"])
@pytest.mark.parametrize("cited", [True, False], ids=["cited", "mind"])
@pytest.mark.parametrize("named,event_room", [
    ({"project_name": "Orchard Plans"}, "orchard-plans"), ({"project_id": "orchard"}, "orchard"), ({"source": "folder"}, "")])
def test_a_start_names_its_model_for_the_room_it_will_register(room_start, named, event_room, cited, scope):
    """A room no Project holds yet is the start's destination, whichever argument names it: nothing there binds and the
    work keeps its own basis. The room begins on the same model, and the cited choice binds there only where the start
    says the words it cites are about the new room; ``work`` gives the room nothing, and an empty scope is none. Nothing
    is registered before the supervisor admits the start."""
    ctx, start = room_start
    if "source" in named:
        named = {"source": str(ctx.drive_root / "orchard-notes")}
    event, text = start(cited, **({} if scope is None else {"model_scope": scope}), **named)
    chosen = cited and scope == "new_room"
    first = {"model_choice": FAST_ONE, **({} if chosen else {"model_choice_copied": True})}
    assert event["metadata"] == {"lead": _lead(cited), **({} if scope == "work" else {"room_choice": first})}
    assert event["project_id"] == event_room and event.get("model_scope") == (scope or None)
    assert ("your cited choice binds the room too" in text) is chosen
    assert ("without a binding choice" in text) is (scope != "work" and not chosen)
    assert ("Only this work takes this model" in text) is (scope == "work")
    assert not (ctx.drive_root / "state/projects.json").exists()


@pytest.mark.parametrize("held", ["follows", "started with", "chosen"])
@pytest.mark.parametrize("where", ["inherited", "named", "its source's", "source in the inherited room"])
def test_a_start_into_a_room_that_exists_gives_the_room_no_model(room_start, held, where):
    """Its own start, retry or source never rewrites a room, whatever the words it cites are said to be about: the
    caller's own room is the destination before a source names any, and what is chosen there still binds an uncited
    start. The answer says which tool changes the room."""
    from ouroboros.composer_cognition import update_project_model_choice
    from ouroboros.projects_registry import create_project

    ctx, start = room_start
    own = {"kind": "model", "model": "owner/choice", "use_local": False}
    create_project(ctx.drive_root, "orchard", initial_choice={"model_choice": own, "model_choice_copied": True})
    if held != "started with":
        update_project_model_choice(ctx.drive_root, "orchard", own if held == "chosen" else {"kind": "main"})
    before = (ctx.drive_root / "state/projects.json").read_bytes()
    arguments = {"named": {"project_id": "orchard"}, "its source's": {"source": str(ctx.drive_root / "orchard")},
                 "source in the inherited room": {"source": str(ctx.drive_root / "other-notes")}}.get(where, {})
    if "inherited" in where:
        ctx.project_id = "orchard"
    event, text = start(True, model_scope="new_room", **arguments)
    assert event["project_id"] == ("" if where == "its source's" else "orchard")  # the source half names that room
    assert event["metadata"] == {"lead": _lead(True)}
    assert "its own choice stays" in text and "switch_model(scope='room', project_id='orchard')" in text
    event, text = start(False, **arguments)
    if held == "chosen":
        assert event is None and "choice for this room binds" in text
        assert start(False, model="owner/choice", model_as_typed=True, **arguments)[0]["metadata"]["lead"] == {
            "source": "room", "model": "owner/choice", "use_local": False}
    else:
        assert event["metadata"] == {"lead": _lead(False)}
    assert (ctx.drive_root / "state/projects.json").read_bytes() == before


def test_a_private_start_meets_the_choice_of_the_room_its_source_names(room_start, monkeypatch):
    """My human's private start carries no room of its own (its event names none), so the one its source names is the
    destination: their choice there refuses another uncited model, and nothing is sent."""
    from ouroboros import presence_owner_contact
    from ouroboros.composer_cognition import update_project_model_choice
    from ouroboros.projects_registry import create_project

    ctx, start = room_start
    create_project(ctx.drive_root, "orchard")
    update_project_model_choice(ctx.drive_root, "orchard", {"kind": "model", "model": "owner/choice", "use_local": False})
    ctx.task_metadata, ctx.project_id = {"presence": {"binding_id": "place-1"}}, "the-places-own-room"
    monkeypatch.setattr(presence_owner_contact, "private_start_source",
                        lambda _ctx, handle: ({"chat_id": 1, "work_kind": "owner", "owner_quote": handle}, {}))
    private = {"destination": "owner", "owner_quote": "held", "source": str(ctx.drive_root / "orchard")}
    event, text = start(False, **private)
    assert event is None and "choice for this room binds" in text
    event, _text = start(False, model="owner/choice", model_as_typed=True, **private)
    assert event["project_id"] == "" and event["metadata"]["lead"] == {
        "source": "room", "model": "owner/choice", "use_local": False}


@pytest.mark.parametrize("arguments,said", [
    ({"model_scope": "room"}, "must be 'work', 'new_room' or empty"), ({"model_scope": "new_room", "model": ""}, "name model too")],
    ids=["unknown", "without a model"])
def test_a_model_scope_that_names_nothing_is_a_typed_argument_error_before_any_effect(room_start, arguments, said):
    from ouroboros.tools.tool_result import _published_tool_result

    ctx, start = room_start
    event, text = start(True, project_name="Orchard Plans", **arguments)
    assert event is None and said in text and "Nothing was scheduled" in text
    result = _published_tool_result(ctx, None)
    assert result.status == "error" and result.code == "TOOL_ARG_ERROR"


def test_the_start_tool_lead_says_what_a_named_model_is_for_beside_the_schema_prose():
    """Direct OpenAI gets this tool's lead plus the schema the host judges arguments by, and of the field descriptions
    the shorter ones that still fit (`openai_chat_custom._description_with_schema`). The lead alone tells words for this
    work from a choice for the room it creates, and is short enough to push out no price of the handbook; an explicit
    empty scope is a call like the one that leaves it out."""
    import inspect
    import re

    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom
    from ouroboros.request_wire_custom_validation import _schema_validation_error
    from ouroboros.tools.control import get_tools

    [tool] = [entry for entry in get_tools() if entry.name == "start_task"]
    offered = tool.schema["parameters"]["properties"]
    assert set(offered) == set(inspect.signature(tool.handler).parameters) - {"ctx"}
    catalog = project_function_tools_to_openai_custom([{"type": "function", "function": tool.schema}])
    wire = catalog.wire_tools()[0]["custom"]["description"]
    lead = wire.partition("\n")[0]
    assert offered["model"]["description"] not in lead and offered["model_scope"]["description"] not in lead
    clauses = re.split(r"[.;] ", lead)
    for mode, meaning in (("room this start creates", "begins on the model I name too, unless model_scope='work'"),
                          ("'new_room'", "for that room, so my cited choice binds there too"),
                          ("room that exists", "keeps its own")):
        assert any(mode in clause and meaning in clause for clause in clauses), mode
    assert offered["context_requires_development"]["description"] in wire
    for scope in ({}, {"model_scope": ""}, {"model_scope": "work"}, {"model_scope": "new_room"}):
        call = {"objective": "Do it", "title": "It", "model": "vendor/fast-one", **scope}
        assert _schema_validation_error(catalog.schema_binding("start_task").schema(), call, "start_task") == ("", "")


def test_a_start_in_the_main_chat_says_no_room_takes_the_model(room_start):
    _ctx, start = room_start
    event, text = start(True, model_scope="new_room")
    assert event["metadata"] == {"lead": _lead(True)} and "creates no room" in text


@pytest.mark.parametrize("state", ["closing", "unreadable"])
def test_a_room_that_is_closing_or_unknown_is_no_new_room(room_start, monkeypatch, state):
    from ouroboros import projects_registry

    ctx, start = room_start
    projects_registry.create_project(ctx.drive_root, "orchard")
    if state == "closing":
        projects_registry.begin_project_deletion(ctx.drive_root, "orchard")
    else:
        monkeypatch.setattr(projects_registry, "get_reserved_project",
                            lambda *_a, **_k: (_ for _ in ()).throw(OSError("unreadable registry")))
    event, text = start(True, project_id="orchard")
    assert event is None and ("unavailable" if state == "closing" else "is unknown. Nothing was scheduled") in text


@pytest.mark.parametrize("scope", ["", "new_room"])
@pytest.mark.parametrize("actor,allowed", [("root", True), ("full", True), ("act", False), ("child", False)])
def test_only_a_caller_that_may_set_a_rooms_model_gives_one_to_a_new_room(room_start, actor, allowed, scope):
    """The same bound as ``switch_model(scope="room")``: without it the cited model is this work's alone."""
    ctx, start = room_start
    if actor == "child":
        ctx.task_metadata = {"delegation_role": "subagent", "parent_task_id": "parent"}
    elif actor != "root":
        ctx.task_metadata = {"initiator": "consciousness", "consciousness_autonomy": actor}
    event, text = start(True, project_name="Orchard Plans", model_scope=scope)
    assert event["metadata"]["lead"] == _lead(True)
    assert ("room_choice" in event["metadata"]) is allowed
    assert ("you may not set a room's model here" in text) is not allowed


def test_an_explicit_retry_of_a_start_that_never_began_names_the_same_model_on_words_checked_again(
        room_start, configured_model_start):
    from ouroboros.promotion_intent import (
        prepare_promotion_intent,
        promotion_intent_notice,
        reconcile_promotion_intents,
    )
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_routing import _start_task

    ctx, start = room_start
    _ctx, events = configured_model_start
    first, _text = start(True, model="vendor/unlisted", model_as_typed=True, model_scope="new_room",
                         project_name="Orchard Plans", review_answer=True)
    prepare_promotion_intent(ctx.drive_root, first)
    reconcile_promotion_intents(ctx.drive_root, protected=set())
    notice = promotion_intent_notice(first["task_id"], load_task_result(ctx.drive_root, first["task_id"], strict=True))
    arguments = json.loads(notice.partition("start_task(")[2].partition("). Nothing restarts")[0])
    assert {key: arguments.get(key) for key in (
        "model", "model_scope", "model_as_typed", "owner_words", "project_name", "review_answer")} == {
        "model": "vendor/unlisted", "model_scope": "new_room", "model_as_typed": True, "owner_words": "use the other one",
        "project_name": "Orchard Plans", "review_answer": True}
    _start_task(ctx, **arguments)
    again = events[-1]
    assert again["metadata"] == first["metadata"] and again["task_id"] != first["task_id"] and again["review_answer"] is True
    events.clear()
    ctx._owner_directives = []  # the work that retries holds no such words: the saved ones are not evidence of them
    _start_task(ctx, **arguments)
    assert not events


@pytest.fixture(params=["start_task", "switch_model"])
def local_model_choices(model_start, monkeypatch, request):
    """Real catalog/roster readers, with only control effects and transports replaced."""
    import requests
    from ouroboros import capability_evidence, config, llm_capability_policy, provider_connections, route_choice, settings_integrity
    from ouroboros.tools import control_models, control_routing, control_runtime
    from tests._socket_seal import block_network_except_socketpair

    ctx, events = model_start
    settings = {}
    monkeypatch.setattr(settings_integrity, "runtime_setting", settings.get)
    monkeypatch.setattr(settings_integrity, "runtime_catalog_settings", lambda: settings)
    monkeypatch.setattr(provider_connections, "runtime_setting", settings.get)
    monkeypatch.setattr(config, "get_fallback_models", lambda: [])
    monkeypatch.setattr(route_choice, "following_route", lambda _role: ("vendor/main", False))
    # The host catalogue is shared, not a task/child-drive file.
    host_root = ctx.drive_root / "host"
    monkeypatch.setattr(capability_evidence, "canonical_evidence_root", lambda: host_root)
    catalog = host_root / "state/openrouter_models.json"
    catalog.parent.mkdir(parents=True)
    reads = []
    reader = llm_capability_policy.recorded_openrouter_catalog
    monkeypatch.setattr(llm_capability_policy, "recorded_openrouter_catalog",
                        lambda: reads.append("host catalogue") or reader())
    transports = []

    def no_transport(*_args, **_kwargs):
        transports.append("unexpected transport")
        raise AssertionError("Model suggestions must use only local observations")

    monkeypatch.setattr(requests, "get", no_transport)
    monkeypatch.setattr(llm_capability_policy, "read_owned_gateway", no_transport)
    block_network_except_socketpair(monkeypatch, no_transport)

    def work_choice(_ctx, choice):
        events.append({"metadata": {"lead": choice}})
        return control_models.SwitchOutcome("Primary saved", "applied", choice["model"], choice["use_local"])

    monkeypatch.setattr(control_models, "request_work_model", work_choice)

    def choose(model, **kwargs):
        if request.param == "start_task":
            return control_routing._start_task(ctx, "Write", title="Report", model=model, owner_words="use the other one", **kwargs)
        return control_runtime._switch_model(ctx, model=model, owner_words="use the other one", **kwargs)

    yield choose, events, settings, catalog, reads, ctx
    assert not transports


@pytest.mark.parametrize("scope", ["room", "new", "main"])
@pytest.mark.parametrize("actor", ["root", "presence", "child", "nanny", "reviewer"])
def test_only_integrating_foci_may_carry_owner_choices_to_room_new_work_or_main(configured_model_start, focus, monkeypatch, scope, actor):
    from ouroboros.owner_words import PLACE_CONFIRMED
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.tools.tool_result import _published_tool_result

    ctx, _events = configured_model_start
    ctx.task_metadata = {"delegation_role": "subagent", "parent_task_id": "parent"} if actor == "child" else {}
    if actor == "nanny":
        ctx._nanny_route_dispatched = True
    if actor == "reviewer":
        ctx.task_metadata["review_role"] = "result"
    if actor == "presence":
        from ouroboros.presence_context import focus_metadata

        monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_AUTONOMY", "full")
        root, _place, admission, event = focus
        ctx.task_metadata = focus_metadata(admission, event, ctx.task_id, 7, root)
        ctx.current_task_type = "presence"
        assert ctx.task_metadata["initiator"] == "consciousness"
        assert ctx.task_metadata["consciousness_autonomy"] == "full"
        ctx._owner_directives[0]["source"] = PLACE_CONFIRMED
    writes, recents = [], []
    monkeypatch.setattr("ouroboros.composer_cognition.update_project_model_choice",
                        lambda root, pid, choice: writes.append(choice) or ({"kind": "main"}, choice))
    monkeypatch.setattr("ouroboros.gateway.owner_effort._write_main_route",
                        lambda _request, choice, **kw: writes.append(choice) or {"ok": True, "main_route": choice})
    monkeypatch.setattr("ouroboros.gateway.owner_effort.write_main_chat_model",
                        lambda _request, choice, **kw: writes.append(choice) or ({"kind": "main"}, choice))
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *a: recents.append(a))
    text = _switch_model(ctx, model="vendor/fast-one", owner_words="use the other one", scope=scope,
                         project_id="alpha" if scope == "room" else "")
    if actor in {"root", "presence"}:
        assert json.loads(text.splitlines()[0])["ok"] is True
        assert len(writes) == len(recents) == 1 and writes[0]["model"] == "vendor/fast-one"
    else:
        assert not writes and not recents
        result = _published_tool_result(ctx, None)
        assert result.status == "error" and result.code == "TOOL_ARG_ERROR"
        assert "Ask the work that delegated you" in text
        monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _self: ["vendor/fast-one"])
        _switch_model(ctx, model="vendor/fast-one")
        assert ctx.active_model_override == "vendor/fast-one" and not writes


@pytest.mark.parametrize("cache", [True, False], ids=["recorded", "absent"])
def test_inexact_model_uses_the_host_catalogue_without_fetching(local_model_choices, cache):
    from ouroboros.tools.tool_result import _published_tool_result

    choose, events, settings, catalog, reads, ctx = local_model_choices
    settings["OPENROUTER_API_KEY"] = "test-only-key"
    if cache:
        catalog.write_text(json.dumps({"observed_at": "2026-01-02T03:04:05Z", "models": {
            "moonshotai/kimi-k3": {"context_length": 200000}}}), encoding="utf-8")
    text = choose("kimi")
    assert reads == ["host catalogue"]
    assert "live catalog check" in text.lower()
    if cache:
        assert not events and "moonshotai/kimi-k3" in text
        assert "cached OpenRouter catalogue" in text and "2026-01-02T03:04:05Z" in text
        result = _published_tool_result(ctx, None)
        assert result.status == "error" and result.code == "TOOL_ARG_ERROR"
    else:
        assert "not verified" in text and "used as typed" in text
        assert events[0]["metadata"]["lead"]["model"] == "kimi"


@pytest.mark.parametrize("fragment", [False, True])
def test_use_as_typed_can_confirm_an_unlisted_id_even_when_a_longer_route_is_known(local_model_choices, monkeypatch, fragment):
    import uuid
    from ouroboros.tools import control_models
    from ouroboros.tools.tool_result import _published_tool_result

    choose, events, _settings, _catalog, _reads, ctx = local_model_choices
    name = uuid.uuid4().hex
    exact = "openai::" + name
    known = exact + "-small"
    monkeypatch.setattr(control_models, "known_models", lambda: [{"model": known, "use_local": False}])
    requested = name if fragment else exact
    text = choose(requested)
    assert not events and known in text and "model_as_typed=true" in text
    assert _published_tool_result(ctx, None).status == "error"
    text = choose(requested, model_as_typed=True)
    assert events[-1]["metadata"]["lead"]["model"] == requested
    assert "not verified" in text and "used as typed" in text and known in text
    events.clear()
    choose(known)
    assert events[-1]["metadata"]["lead"]["model"] == known


@pytest.mark.parametrize("role", ["main", "light"])
def test_role_words_are_refused_as_ids_but_their_routes_remain_usable(local_model_choices, monkeypatch, role):
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.tools.tool_result import _published_tool_result

    choose, events, _settings, _catalog, _reads, ctx = local_model_choices
    routes = {"main": ("openai::current-main", False), "light": ("local-light", True)}
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda role: routes.get(role, routes["main"]))
    text = choose(role, model_as_typed=True)
    assert not events and _published_tool_result(ctx, None).status == "error"
    assert "Main: openai::current-main" in text and "Light: local-light (local)" in text
    assert "needs no cite" in text
    choose(routes[role][0])
    assert events[-1]["metadata"]["lead"]["model"] == routes[role][0]
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _self: [r[0] for r in routes.values()])
    _switch_model(ctx, model=routes[role][0])
    assert ctx.active_model_override == routes[role][0]
    # The route as the refusal printed it is usable too: an empty Light on the local runtime has Main's id, and
    # only its label tells the two lanes apart. A label no role prints stays an unknown model.
    routes["light"] = (routes["main"][0], True)
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _self: [routes["main"][0]])
    printed = routes[role][0] + (" (local)" if routes[role][1] else "")
    _switch_model(ctx, model=printed)
    assert (ctx.active_model_override, ctx.active_use_local_override) == routes[role]
    _switch_model(ctx, model="stranger (local)")
    assert _published_tool_result(ctx, None).code == "TOOL_ARG_ERROR"
    assert (ctx.active_model_override, ctx.active_use_local_override) == routes[role]


@pytest.mark.parametrize("role", ["main", "light", "subagent:synthetic"])
@pytest.mark.parametrize("different_source", [False, True])
def test_tactical_subscription_switch_checks_the_destination_before_applying(
        model_start, monkeypatch, role, different_source):
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.tools.tool_result import _published_tool_result

    ctx, events = model_start
    codex = "claudexor::codex=synthetic-original"
    claude = "claudexor::claude=synthetic-light"
    original = claude if role == "light" else codex
    source = original.partition("::")[2].partition("=")[0]
    if different_source:
        source = "codex" if source == "claude" else "claude"
    target = f"claudexor::{source}=synthetic-next"
    settings = {"OUROBOROS_MODEL": codex, "OUROBOROS_MODEL_LIGHT": claude,
                "OUROBOROS_MODEL_ACCOUNTS": '{"main":"main-test","light":"light-test"}'}
    monkeypatch.setattr("ouroboros.config.runtime_settings", lambda: settings.copy())
    monkeypatch.setattr("ouroboros.model_slots.runtime_setting", settings.get)
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda role, **_: (claude if role == "light" else codex, False))
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _self: [target])
    route_options_writes = []
    monkeypatch.setattr("ouroboros.tools.control_route_options.commit_route_options",
                        lambda *_args, **_kwargs: route_options_writes.append(True) or ("", ""))
    if role.startswith("subagent:"):
        ctx.task_metadata = {"delegation_role": "subagent",
            "configured_subagent": {"selected_subagent_id": "synthetic", "route": {"kind": "agent_session"}},
            "parent_cognitive_route": {"schema": 2, "model": codex, "use_local_model": False, "effort": "high",
                                       "source_role": "main", "follows_role": "main", "credential_profile_id": "",
                                       "processing_preference": "", "chosen_by": "inherited"}}
    ctx.active_model = original
    ctx.primary_route = {"model": original, "use_local": False, "role": role}
    before = vars(ctx).copy()
    reply = _switch_model(ctx, model=target, effort="low", **({"route_options": {}} if different_source else {}))
    if different_source:
        result = _published_tool_result(ctx, None)
        assert result.code == "TOOL_ARG_ERROR"
        assert "account pinned on another source" in reply and "Nothing was switched" in reply
        assert vars(ctx) == before and not events and not route_options_writes
    else:
        assert reply.startswith(f"OK: switching to model={target}")
        assert ctx.active_model_override == target and ctx._switch_role == role


@pytest.mark.parametrize("frozen", ["row", "supervisor"])
@pytest.mark.parametrize(("target", "card", "refusal"), [
    ("claudexor::codex=synthetic-next", None, ""),
    ("claudexor::claude=synthetic-next", None, "account pinned on another source"),
    ("claudexor::claude=synthetic-next", "chosen-test", ""),
    ("claudexor::claude=synthetic-next", "", ""),
], ids=["same-source", "other-source", "card-pin", "card-auto"])
def test_a_frozen_executor_pin_is_judged_before_its_switch(model_start, monkeypatch, frozen, target, card, refusal):
    """An assigned executor's captured account names one subscription: its own switch elsewhere is refused before
    anything moves (never sent as Auto), while my human's wait-card choice for that route stands."""
    from types import SimpleNamespace

    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.tools.tool_result import _published_tool_result

    ctx, events = model_start
    codex = "claudexor::codex=synthetic-original"
    settings = {"OUROBOROS_MODEL": codex, "OUROBOROS_MODEL_ACCOUNTS": '{"main":"main-test"}'}
    monkeypatch.setattr("ouroboros.config.runtime_settings", lambda: settings.copy())
    monkeypatch.setattr("ouroboros.model_slots.runtime_setting", settings.get)
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda role, **_: (codex, False))
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _self: [target])
    role = "subagent:synthetic"
    route = ({"kind": "api_model", "target_id": codex, "credential_profile_id": "frozen-test"} if frozen == "row"
             else {"kind": "agent_session"})
    ctx.task_metadata = {"delegation_role": "subagent",
                         "configured_subagent": {"selected_subagent_id": "synthetic", "route": route}}
    if frozen == "supervisor":
        ctx.task_metadata["parent_cognitive_route"] = {
            "schema": 2, "model": codex, "use_local_model": False, "effort": "high", "source_role": "main",
            "follows_role": "", "credential_profile_id": "frozen-test", "processing_preference": "",
            "chosen_by": "parent_switch"}
    if card is not None:
        ctx.model_wait_context = SimpleNamespace(
            overrides={role: {"model": target, "use_local": False, "model_account_override": card}})
    ctx.active_model = codex
    ctx.primary_route = {"model": codex, "use_local": False, "role": role}
    before = vars(ctx).copy()
    reply = _switch_model(ctx, model=target, effort="low")
    if refusal:
        assert _published_tool_result(ctx, None).code == "TOOL_ARG_ERROR"
        assert refusal in reply and "Nothing was switched" in reply
        assert vars(ctx) == before and not events
    else:
        assert reply.startswith(f"OK: switching to model={target}")
        assert ctx.active_model_override == target and ctx._switch_role == role


@pytest.mark.parametrize("action", ["return", "wait"])
def test_a_frozen_executor_returns_to_its_route_with_its_captured_pin(model_start, monkeypatch, action):
    from ouroboros.model_slots import task_model_binding
    from ouroboros.tools.control_runtime import _switch_model

    ctx, _ = model_start
    codex, away = "claudexor::codex=synthetic-original", "openai::synthetic-away"
    monkeypatch.setattr("ouroboros.config.runtime_settings", lambda: {"OUROBOROS_MODEL": codex})
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _self: [codex, away])
    role = "subagent:synthetic"
    ctx.task_metadata = {"delegation_role": "subagent", "configured_subagent": {"selected_subagent_id": "synthetic",
        "route": {"kind": "api_model", "target_id": codex, "credential_profile_id": "frozen-test"}}}
    ctx.active_model = away
    ctx.primary_route = {"model": codex, "use_local": False, "role": role}
    assert _switch_model(ctx, primary=action).startswith("OK:")
    assert (ctx.active_model_override, ctx.active_role_override) == (codex, role)
    assert ctx.route_wait_on_primary is (action == "wait")
    assert task_model_binding({"model_role": role, "task_metadata": ctx.task_metadata},
                              send_route=(codex, False)) == (role, "frozen-test")


@pytest.mark.parametrize("action", ["switch", "return", "wait"])
@pytest.mark.parametrize("account", ["", "chosen-test"], ids=["auto", "pin"])
def test_tactical_subscription_switch_carries_exact_wait_choice_into_fit(model_start, monkeypatch, action, account):
    from types import SimpleNamespace

    from ouroboros import loop, loop_routes
    from ouroboros.capability_evidence import model_account_options
    from ouroboros.tools.control_runtime import _switch_model

    ctx, _ = model_start
    original = "claudexor::codex=synthetic-original"
    target = "claudexor::claude=synthetic-next"
    settings = {"OUROBOROS_MODEL": original, "OUROBOROS_MODEL_ACCOUNTS": '{"main":"old-test"}'}
    monkeypatch.setattr("ouroboros.config.runtime_settings", lambda: settings.copy())
    monkeypatch.setattr("ouroboros.model_slots.runtime_setting", settings.get)
    monkeypatch.setattr("ouroboros.route_choice.round_route", lambda *_: None)
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda _self: [original, target])
    monkeypatch.setattr("ouroboros.primary_route_observation.record_primary_return_request", lambda *_: None)
    ctx.active_model = original
    ctx.primary_route = {"model": original, "role": "main", "use_local": False}
    ctx.model_wait_context = SimpleNamespace(overrides={
        "main": {"model": target, "use_local": False, "model_account_override": account}})
    monkeypatch.setattr("ouroboros.model_wait.current_model_wait", lambda: ctx.model_wait_context)
    fits = []

    def fit(*_, model, model_role, **kwargs):
        fits.append(model_account_options(model, role=model_role, settings=settings,
                                          credential_profile_id=kwargs.get("credential_profile_id")))
        return SimpleNamespace(model_role=model_role), "max"

    monkeypatch.setattr(loop, "_rebind_context_fit_plan", fit)
    if action == "switch":
        before = vars(ctx).copy()
        assert "belongs to a different route" in _switch_model(ctx, model=original)
        assert vars(ctx) == before
    assert _switch_model(ctx, **({"model": target} if action == "switch" else {"primary": action})).startswith("OK:")
    model, local, _, _, _ = loop_routes._apply_round_route_overrides(
        ctx, SimpleNamespace(_ctx=ctx), [], (original, False, "high"), None, "max", "max", [])
    assert (model, local) == (target, False)
    assert fits == [{"source_id": "claude", "credential_profile_id": account}]


def test_main_role_cannot_be_saved_as_a_route_but_room_follow_main_remains(configured_model_start, monkeypatch):
    from ouroboros.tools.control_runtime import _switch_model

    ctx, _events = configured_model_start
    writes = []
    monkeypatch.setattr("ouroboros.gateway.owner_effort._write_main_route",
                        lambda _request, choice, **kw: writes.append(choice) or {"ok": True})
    monkeypatch.setattr("ouroboros.composer_cognition.update_project_model_choice",
                        lambda root, pid, choice: writes.append(choice) or ({"kind": "main"}, choice))
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *a: None)
    text = _switch_model(ctx, model="main", scope="main", owner_words="use the other one")
    assert "roles, not model ids" in text and not writes
    _switch_model(ctx, model="vendor/fast-one", scope="main", owner_words="use the other one")
    assert writes.pop()["model"] == "vendor/fast-one"
    _switch_model(ctx, model="main", scope="room", project_id="alpha", owner_words="use the other one")
    assert writes == [{"kind": "main"}]


@pytest.mark.parametrize("caller", ["the id of its folder", "a Project", "a store that is busy"])
def test_a_room_switch_that_names_no_project_reaches_only_a_project_the_caller_has(configured_model_start, monkeypatch, caller):
    from ouroboros.composer_cognition import read_model_choice
    from ouroboros.projects_registry import create_project, list_projects
    from ouroboros.store import StoreBusy
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.tools.tool_result import _published_tool_result

    ctx, _events = configured_model_start
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *a: None)
    create_project(ctx.drive_root, "orchard")
    before = read_model_choice(ctx.drive_root, "orchard")["model"]
    ctx.project_id = "proj_0123456789ab" if caller == "the id of its folder" else "orchard"
    if caller == "a store that is busy":
        def busy(*_args, **_kwargs):
            raise StoreBusy("reading the bindings")

        monkeypatch.setattr("ouroboros.project_admission.lineage_project", busy)
    text = _switch_model(ctx, model="vendor/fast-one", scope="room", owner_words="use the other one")
    said = {"the id of its folder": "This work has no room.", "a Project": '"project_id": "orchard"',
            "a store that is busy": "room could not be read (StoreBusy: "}[caller]
    assert said in text
    result = _published_tool_result(ctx, None)
    assert caller == "a Project" or (result.status, result.meta["operation_outcome"]) == ("error", "completed_no_effect")
    assert read_model_choice(ctx.drive_root, "orchard")["model"] == ("vendor/fast-one" if caller == "a Project" else before)
    assert [row["id"] for row in list_projects(ctx.drive_root)] == ["orchard"]


def test_words_about_everything_new_reach_the_main_chats_own_writer_and_never_mains_role(model_start, tmp_path, monkeypatch):
    """``scope="new"`` is the capsule's own writer: the model new work starts on in Main, and a new room with it.
    Asked to return the system model, it clears that choice, so Main's own binding (pin, window, tier) answers again
    in Main; a room made then starts on Main's model and its ordinary tier, without the pin or window."""
    from ouroboros import config
    from ouroboros.composer_cognition import main_chat_choice, new_room_choice
    from ouroboros.tools.control_models import cited_switch

    ctx, _ = model_start
    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    role = {"OUROBOROS_MODEL": "vendor/system", "OUROBOROS_MODEL_ACCOUNTS": '{"main":"acc-main"}',
            "OUROBOROS_MODEL_CONTEXT_WINDOWS": '{"main":123456}', "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"fast"}'}
    path.write_text(json.dumps(role), encoding="utf-8")
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *_: None)
    monkeypatch.setattr("ouroboros.gateway.owner_effort.record_settings_change", lambda *a, **kw: None)

    def saved():
        return config.role_tier_document(json.loads(path.read_text(encoding="utf-8")))

    chosen = {"kind": "model", "model": "vendor/chosen", "use_local": False}
    text = cited_switch(ctx, model="vendor/chosen", owner_words="Please use the other one", scope="new",
                        project_id="", model_as_typed=True)
    assert json.loads(text.splitlines()[0]) == {"ok": True, "scope": "new", "model_choice": chosen,
                                                "previous_model_choice": {"kind": "main"}}
    assert saved()["OUROBOROS_MAIN_CHAT_MODEL"] == "vendor/chosen"
    assert {key: saved()[key] for key in role} == role  # Main the role: its model, pin, window and tier untouched
    assert main_chat_choice()["model_choice"] == chosen
    assert new_room_choice() == {"model_choice": chosen, "model_choice_copied": True}
    # "Return the system model for new work": the same writer clears the choice; no role key is written either way.
    text = cited_switch(ctx, model="main", owner_words="Please use the other one", scope="new", project_id="")
    assert json.loads(text.splitlines()[0])["model_choice"] == {"kind": "main"}
    assert saved()["OUROBOROS_MAIN_CHAT_MODEL"] == "" and {key: saved()[key] for key in role} == role
    copied_model = {"model_choice": {"kind": "model", "model": "vendor/system", "use_local": False},
                    "model_choice_copied": True}
    assert new_room_choice() == copied_model  # no saved API connection to prove a Fast seed
    assert new_room_choice({**saved(), "OUROBOROS_MODEL_PROCESSING_PREFERENCES": '{"main":"ultrafast"}'}) == copied_model


@pytest.mark.parametrize("connection,route", [
    ("missing", ""), ("disabled", ""), ("builtin", "moonshotai/kimi-k3"),
    ("named", "openrouter@research::moonshotai/kimi-k3"),
])
def test_catalogue_suggestions_require_the_connection_to_have_credentials(local_model_choices, connection, route):
    choose, events, settings, catalog, reads, _ctx = local_model_choices
    catalog.write_text(json.dumps({"observed_at": "2026-11-10T00:00:00Z", "models": {
        "moonshotai/kimi-k3": {}}}), encoding="utf-8")
    if connection in {"builtin", "disabled"}:
        settings["OPENROUTER_API_KEY"] = "test-only-key"
    if connection == "disabled":
        settings["OUROBOROS_CONNECTIONS"] = [{"kind": "openrouter", "name": "default", "enabled": False}]
    if connection == "named":
        settings["OUROBOROS_CONNECTIONS"] = [{"kind": "openrouter", "name": "research", "api_key": "test-only-key"}]
    text = choose("kimi")
    if route:
        assert not events and route in text and reads == ["host catalogue"]
        if connection == "named":
            assert "\n- moonshotai/" not in text
    else:
        assert reads == [] and "moonshotai/kimi-k3" not in text
        assert "not verified" in text and events[0]["metadata"]["lead"]["model"] == "kimi"
    assert "test-only-key" not in text


@pytest.mark.parametrize("count", [12, 15])
def test_model_suggestions_are_bounded_counted_and_prefixes_come_first(local_model_choices, count):
    choose, events, settings, catalog, _reads, _ctx = local_model_choices
    settings["OPENROUTER_API_KEY"] = "test-only-key"
    models = {f"aaa/wrapped-kimi-{index:02}": {} for index in range(count - 1)}
    models["zzz/kimi-k3"] = {}  # Last in the record and alphabet, first by the typed prefix.
    catalog.write_text(json.dumps({"observed_at": "2026-11-10T00:00:00Z", "models": models}), encoding="utf-8")
    text = choose("KIMI")
    suggestions = [line for line in text.splitlines() if line.startswith("- ")]
    assert not events and len(suggestions) == 12
    assert suggestions[0].startswith("- zzz/kimi-k3 [")
    assert all("cached OpenRouter catalogue" in line for line in suggestions)
    if count > 12:
        assert "3 more matched; use a more specific name" in text
        assert "aaa/wrapped-kimi-11" not in text
    else:
        assert "more matched" not in text


@pytest.mark.parametrize("kind,review,local", [
    ("api_model", False, False), ("api_model", True, False),
    ("api_model", False, True), ("agent_session", False, False),
])
def test_configured_subagents_and_review_rows_suggest_only_model_routes(local_model_choices, kind, review, local):
    choose, events, settings, _catalog, reads, _ctx = local_model_choices
    target = "local-kimi.gguf (local)" if local else "moonshotai/kimi-k3"
    if kind == "agent_session":
        target = "codex=kimi-k3"
    settings["OUROBOROS_SUBAGENTS"] = json.dumps({"enabled": not review, "items": [{
        "subagent_id": "chosen", "recommended_use": "A configured helper or reviewer.",
        "route": {"kind": kind, "target_id": target}, "review_eligible": review}]})
    text = choose("kimi")
    assert reads == []
    if kind == "api_model":
        assert not events and target in text
        assert ("configured review-pool row" if review else "configured subagent row") in text
    else:
        assert target not in text and "not verified" in text
        assert events[0]["metadata"]["lead"]["model"] == "kimi"


@pytest.mark.parametrize("typed,local", [("openai::b-model", False), ("openai::b-model (local)", True)],
                         ids=["bare", "labelled"])
def test_a_local_label_only_the_catalog_keeps_never_makes_the_bare_id_local(local_model_choices, typed, local):
    """Main and Light keep another id and the configured local model is another artifact; only a catalog row keeps this
    id with its local label, as the factory and legacy rows write a role's Local box. That label is the row's lane: the
    bare id stays the route it names, and the caller's own label chooses the lane."""
    choose, events, settings, _catalog, _reads, _ctx = local_model_choices
    settings.update({"LOCAL_MODEL_FILENAME": "qwen3-8b-q4_k_m.gguf", "OUROBOROS_SUBAGENTS": json.dumps({
        "enabled": True, "items": [{"subagent_id": "chosen", "recommended_use": "A configured helper.",
                                    "route": {"kind": "api_model", "target_id": "openai::b-model (local)"}}]})})
    text = choose(typed)
    assert "configured subagent row" in text, text
    lead = events[-1]["metadata"]["lead"]
    assert (lead["model"], lead["use_local"]) == ("openai::b-model", local)


def test_exact_catalogue_id_passes_with_its_date_and_configured_duplicate_wins(local_model_choices):
    choose, events, settings, catalog, _reads, _ctx = local_model_choices
    settings["OPENROUTER_API_KEY"] = "test-only-key"
    model = "moonshotai/kimi-k3"
    catalog.write_text(json.dumps({"observed_at": "2026-11-10T00:00:00Z", "models": {model: {}}}), encoding="utf-8")
    text = choose(model)
    assert events[0]["metadata"]["lead"]["model"] == model
    assert "cached OpenRouter catalogue" in text and "2026-11-10T00:00:00Z" in text
    settings["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{
        "subagent_id": "chosen", "recommended_use": "A configured helper.",
        "route": {"kind": "api_model", "target_id": model}}]}
    events.clear()
    text = choose("kimi")
    assert not events and text.count(model) == 1
    assert "configured subagent row" in text and "cached OpenRouter" not in text


@pytest.mark.parametrize("record", ["not json", '{"models": []}', '{"models": {"moonshotai/kimi-k3": {}}}'])
def test_broken_or_undated_catalogue_never_claims_verification(local_model_choices, record):
    choose, events, settings, catalog, _reads, _ctx = local_model_choices
    settings["OPENROUTER_API_KEY"] = "test-only-key"
    catalog.write_text(record, encoding="utf-8")
    text = choose("kimi")
    if "kimi-k3" in record:
        assert not events and "cached OpenRouter catalogue (date unavailable)" in text
    else:
        assert "not verified" in text and events[0]["metadata"]["lead"]["model"] == "kimi"
    assert "live catalog check" in text.lower()


@pytest.mark.parametrize("scope", ["room", "main"])
def test_uncited_cyber_scope_hint_names_its_writer_without_claiming_both_are_settings(model_start, monkeypatch, scope):
    from ouroboros.tools.control_runtime import _switch_model
    from ouroboros.tools.tool_result import _published_tool_result

    ctx, events = model_start
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    text = _switch_model(ctx, model="vendor/fast-one", scope=scope)
    assert not events and _published_tool_result(ctx, None).code == "TOOL_ARG_ERROR"
    assert "through its existing writer" in text and "existing settings writer" not in text


@pytest.fixture
def cited_writes(configured_model_start, monkeypatch):
    """The real ``switch_model`` handler with only the durable model writers recorded (#4951 route_options)."""
    writes = []
    monkeypatch.setattr("ouroboros.composer_cognition.update_project_model_choice",
                        lambda root, pid, choice: writes.append(choice) or ({"kind": "main"}, choice))
    monkeypatch.setattr("ouroboros.gateway.owner_effort._write_main_route",
                        lambda _request, choice, **kw: writes.append(choice) or {"ok": True, "main_route": choice})
    monkeypatch.setattr("ouroboros.gateway.owner_effort.write_main_chat_model",
                        lambda _request, choice, **kw: writes.append(choice) or ({"kind": "main"}, choice))
    monkeypatch.setattr("ouroboros.gateway.ui_preferences.record_model_recent", lambda *a: None)
    return configured_model_start[0], writes


@pytest.mark.parametrize("scope", ["room", "new"])
def test_route_options_for_a_choice_that_follows_main_need_a_route_of_their_own(cited_writes, scope):
    """``main`` there is the follow-Main sentinel, never the OpenRouter id ``main``: options bind to an explicit route
    or to nothing, and nothing is saved under ``openrouter::main``."""
    from ouroboros.serving_preferences import get_serving_preference, work_route_state
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.tools.control_runtime import _switch_model

    ctx, writes = cited_writes
    ask = dict(model="main", scope=scope, project_id="alpha" if scope == "room" else "", owner_words="use the other one",
               route_options={"ignore": ["baidu"]})
    for route_scope in ("work", "standing"):
        text = _switch_model(ctx, **ask, route_scope=route_scope)
        assert "invalid_route_scope" in text and "follows Main" in text and not writes
    assert work_route_state(ctx).choice("openrouter::main") is None
    assert get_serving_preference("openrouter::main", drive_root=canonical_data_root(ctx)) is None

    text = _switch_model(ctx, **ask, route_scope="standing", route="openrouter::vendor/fast-one")
    assert writes == [{"kind": "main"}] and "OK (route_options)" in text
    root = canonical_data_root(ctx)
    assert get_serving_preference("openrouter::vendor/fast-one", drive_root=root)["options"] == {"ignore": ["baidu"]}
    assert get_serving_preference("openrouter::main", drive_root=root) is None


def test_route_options_check_the_lane_the_switch_resolves_and_say_an_unconfirmed_choice_as_unconfirmed(
        cited_writes, monkeypatch):
    """A slash-named local model is the local lane before anything changes; an applied cited switch saves the options
    for the route it chose; a write whose outcome is unknown leaves them unsaved and says it is unconfirmed."""
    from ouroboros.serving_preferences import work_route_state
    from ouroboros.tools.control_runtime import _switch_model

    ctx, writes = cited_writes
    monkeypatch.setattr("ouroboros.tools.control_models._local_model_name", lambda: "qwen/qwen3-coder")
    ask = dict(scope="main", owner_words="use the other one", route_options={"ignore": ["baidu"]})
    text = _switch_model(ctx, model="qwen/qwen3-coder", **ask)
    assert "no_serving_choice_on_lane" in text and "(local)" in text and not writes

    text = _switch_model(ctx, model="vendor/fast-one", **ask)
    assert writes.pop()["model"] == "vendor/fast-one" and "OK (route_options)" in text
    saved = work_route_state(ctx).choice("openrouter::vendor/fast-one")
    assert (saved.options, saved.by) == ({"ignore": ["baidu"]}, "owner_words")

    def unknown(*_a, **_k):
        raise OSError("storage unavailable")

    monkeypatch.setattr("ouroboros.gateway.owner_effort._write_main_route", unknown)
    text = _switch_model(ctx, model="vendor/fast-two", **ask)
    assert "route_options not saved: whether the model choice was saved is not confirmed" in text
    assert "did not apply" not in text and work_route_state(ctx).choice("openrouter::vendor/fast-two") is None


@pytest.fixture
def two_near(model_start, monkeypatch):
    """Main and Light, one more configured route and a name of the cached catalogue."""
    from ouroboros.tools import control_models

    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/main-a")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "vendor/light-b")
    monkeypatch.setattr(control_models, "known_models", lambda: [
        {"model": "vendor/main-a", "use_local": False, "source": "local configuration"},
        {"model": "vendor/helper-c", "use_local": False, "source": "configured subagent row"},
        {"model": "openrouter::public/x", "use_local": False, "source": "host's cached OpenRouter catalogue (observed 2026-12-24)"}])
    return model_start[0]


@pytest.mark.parametrize(("asked", "said"), [
    ("", "These are not all it can run on"), ("Main", "Main and Light are roles"),
    ("vendor/helper-c", "Route found in configured subagent row"), ("helper", "- vendor/helper-c [configured subagent row]"),
    ("nowhere/none", "which says nothing against it")])
def test_the_models_of_main_and_light_are_never_told_as_the_whole_list(two_near, asked, said):
    """A mind once read the two names as a ban and told its human that it could not change the model at all."""
    from ouroboros.tools.control_runtime import _switch_model

    told = _switch_model(two_near, model=asked)
    assert said in told and "vendor/main-a, vendor/light-b" in told and "Available" not in told and "Unknown" not in told
    for road in ("Your choice of another model binds like your human's", "words or press in owner_words",
                 "'room' for its room", "primary='set'", "Each call checks permission"):
        assert road in told
    assert told.startswith("⚠️ Nothing was switched") is bool(asked) and two_near.active_model_override is None


def test_a_missing_connection_is_named_only_where_none_serves(two_near, monkeypatch):
    from ouroboros.tools.control_runtime import _switch_model

    monkeypatch.setattr("ouroboros.provider_connections.configured_connections", lambda: [("openrouter", "")])
    assert "Accounts and keys" not in _switch_model(two_near, model="vendor/helper-c")
    assert "No openai connection serves here now: Settings → Accounts and keys adds one." in _switch_model(
        two_near, model="openai::gpt-x")
