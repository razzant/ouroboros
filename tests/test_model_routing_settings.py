"""The Settings and composer doors freeze distinct routing recipients without provider calls; a lead the rules chose,
and a plugin send, run on the exact recipient they were admitted to."""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import config, extension_routing, projects_registry, routing_policy, usage_store, utils
from ouroboros.composer_cognition import ModelChoiceChanged, accepted_web_choices, new_room_choice, saved_choice
from ouroboros.gateway.owner_effort import owner_composer_routes
from ouroboros.gateway.state import api_state
from ouroboros.gateway.state_publication import GENERATION_HEADER
from ouroboros.tools.vision_media_recipient import media_route_key, recipient_witnesses
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401


DOOR = "/api/model-routing"
CHAT = "/api/owner/chat-model"
STATE = "/api/state"
RULES = {"scope": "main_chat", "kind": "rules"}
LOCAL = {"model": "harbor.gguf", "use_local": True}
API = {"model": "openai-compatible@fiction::model", "use_local": False}
KEY = "fake-local-fixture-key"
TOOL = {**API, "reads": ["memory"]}


def policy(evaluator=LOCAL, lead=API):
    return {"router": "tide:choose", "rules": "Use the mixed-work policy.", "evaluator": evaluator,
            "options": [{"id": "open", "name": "Open work", **lead}], "default": "open",
            "reads": ["decisions", "conversation", "attachments"]}


def _provider(key=KEY):
    return {"kind": "openai-compatible", "name": "fiction", "enabled": True,
            "base_url": "http://catalog.example.invalid/v1", "api_key": key}


@pytest.fixture
def publications(monkeypatch):
    from ouroboros import extension_registry_state as registry

    # Stand in for the loader's published registrations, not the detached snapshots its readers receive.
    extensions = {name: registry._ExtensionRegistrations(generation_digest=f"{name}-publication",
                    content_hash=str(index) * 64, installation=f"{name}-installation")
                  for index, name in enumerate(("tide", "sail"), start=1)}
    sail = extensions["sail"]
    sail.tools.append("fixture")
    sail.api_instances.append(SimpleNamespace(_permissions={"ask_model"}, _granted_upper=frozenset()))
    sail.loaded_skill = SimpleNamespace(manifest=SimpleNamespace(name="Sail"))
    router = extension_routing.router_descriptor("tide", "choose", title="Tide", description="Choose")
    routers = {router["id"]: router}
    monkeypatch.setattr(registry, "_extensions", extensions)
    monkeypatch.setattr(registry, "_model_routers", routers)
    monkeypatch.setattr(registry, "_unloading", set())

    def publish(skill, bundle):
        with registry._lock:
            if bundle is None:
                del extensions[skill]
                if skill == "tide":
                    del routers[router["id"]]
            else:
                extensions[skill] = bundle
                if skill == "tide":
                    routers[router["id"]] = router

    return SimpleNamespace(extensions=extensions, publish=publish)


@pytest.fixture
def ui(isolated_runtime, publications):  # noqa: F811 -- shared fixture
    save_owner({"OUROBOROS_MODEL": "openai::ordinary", "OUROBOROS_MAIN_CHAT_MODEL": "openai::ordinary",
                "OUROBOROS_MAIN_CHAT_PROCESSING": "economy", "LOCAL_MODEL_SOURCE": "example/harbor",
                "LOCAL_MODEL_FILENAME": "harbor.gguf", "OUROBOROS_CONNECTIONS": [_provider()]})
    app = Starlette(routes=[*owner_composer_routes(), Route(STATE, endpoint=api_state)])
    app.state.drive_root = isolated_runtime
    return TestClient(app)


@pytest.fixture
def state_ui(ui, monkeypatch):
    usage_store.migrate_from_journal(ui.app.state.drive_root)
    monkeypatch.setattr(utils, "_RACY_NS", 0)  # These tests write real files on a fine-grained clock.
    return ui


def _body(**changes):
    return {"if_unchanged": routing_policy.settings_revision(), **changes}


def _accept(ui, body):
    withheld = ui.post(DOOR, json=body)
    assert withheld.status_code == 409, withheld.text
    proof = withheld.json()["recipients"]["fingerprint"]
    saved = ui.post(DOOR, json={**body, "recipient_confirmation": {"fingerprint": proof}})
    assert saved.status_code == 200, saved.text
    return saved.json()["model_routing"]


def _saved():
    return json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))


def test_preview_exact_recipients_and_atomic_save(ui):
    body = _body(policy=policy(), tool_models={"sail": TOOL})
    before = config.SETTINGS_PATH.read_bytes()
    denied = ui.post(DOOR, json={**body, "recipient_confirmation": {"preview": True}})
    assert denied.status_code == 409 and denied.json()["code"] == "remote_recipient_preview", denied.text
    view = denied.json()["recipients"]
    assert config.SETTINGS_PATH.read_bytes() == before
    rows = {send["scope"]: (row, send) for row in view["recipients"] for send in row["sends"]}
    assert set(rows) == {"router", "lead", "plugin_tool"}
    assert rows["router"][0]["label"] == "This computer"
    assert "attachment" in rows["router"][1]["carries"] and "other rooms" in rows["lead"][1]["carries"]
    assert rows["plugin_tool"][0]["source"] == "http://catalog.example.invalid"
    forged = ui.post(DOOR, json={**body, "policy": {**body["policy"], "reads": ["memory"]},
                                 "recipient_confirmation": {"fingerprint": view["fingerprint"]}})
    assert forged.status_code == 409 and config.SETTINGS_PATH.read_bytes() == before
    saved = _accept(ui, body)
    assert KEY not in json.dumps(saved) and KEY not in denied.text and "approvals" not in saved
    assert saved["policy"]["evaluator"] == LOCAL and not saved["needs_confirmation"]
    assert routing_policy.ask_binding("tide:choose", router=True) == {**LOCAL, "reads": ["conversation", "decisions", "attachments"]}
    assert routing_policy.ask_binding("sail") == TOOL and routing_policy.ask_binding("tide") is None
    assert routing_policy.permitted_route(API) and not routing_policy.permitted_route(LOCAL)
    assert routing_policy.option_availability(routing_policy.policy_revision()) == {"open": True}
    assert _saved()["OUROBOROS_MODEL"] == "openai::ordinary"
    assert ui.post(DOOR, json=body).json()["code"] == "settings_changed_elsewhere"


def test_partial_save_and_revoke_without_changing_other_capability(ui):
    first = _accept(ui, _body(policy=policy(), tool_models={"sail": TOOL}))
    version = routing_policy.policy_revision()
    second = ui.post(DOOR, json={"if_unchanged": first["revision"], "tool_models": {}}).json()["model_routing"]
    assert routing_policy.policy_revision() == version and not second["tool_models"] and second["policy"] == first["policy"]
    assert routing_policy.ask_binding("sail") is None and routing_policy.permitted_route(API)
    third = ui.post(DOOR, json={"if_unchanged": second["revision"], "policy": None}).json()["model_routing"]
    assert third["policy"] is None and not routing_policy.policy_revision()
    _accept(ui, _body(policy=policy()))
    assert routing_policy.policy_revision() != version


def test_state_projects_routing_once_per_publication_and_matches_the_settings_receipt(state_ui, monkeypatch):
    from ouroboros.gateway import model_routing
    from ouroboros.gateway.contracts import StateResponse
    from ouroboros.gateway.schema import json_schema_for

    ui = state_ui
    snapshots, project = [], routing_policy.public_settings
    audit = []
    monkeypatch.setattr(model_routing, "_owner_audit", lambda _request, action, fields: audit.append((action, fields)))

    def counted(settings=None, *, catalog=None):
        value = project(settings, catalog=catalog)
        if settings is not None:
            snapshots.append(value)
        return value

    monkeypatch.setattr(routing_policy, "public_settings", counted)
    shape = json_schema_for(StateResponse)
    assert "model_routing" in shape["required"]

    def poll():
        first, warm = ui.get(STATE), ui.get(STATE)
        assert first.status_code == warm.status_code == 200, (first.text, warm.text)
        assert warm.headers[GENERATION_HEADER] == first.headers[GENERATION_HEADER]
        result = first.json()["model_routing"]
        assert set(result) == set(shape["properties"]["model_routing"]["properties"])
        assert warm.json()["model_routing"] == result
        assert KEY not in first.text and "approvals" not in result
        return result

    initial = poll()
    assert initial["policy"] is None and not initial["tool_models"]
    assert initial["routers"][0]["id"] == "tide:choose" and initial["tools"][0]["skill"] == "sail"
    saved = _accept(ui, {"if_unchanged": initial["revision"], "policy": policy(), "tool_models": {"sail": TOOL}})
    assert poll() == saved
    response = ui.post(DOOR, json={"if_unchanged": saved["revision"], "policy": None})
    assert response.status_code == 200, response.text
    revoked = response.json()["model_routing"]
    assert revoked["policy"] is None and not revoked["needs_confirmation"] and revoked["tool_models"] == {"sail": TOOL}
    assert poll() == revoked
    assert snapshots == [initial, saved, revoked]  # No further catalog/recipient reads on a warm poll.
    assert audit == [("model_routing", {"revision": saved["revision"], "policy": True, "tool_models": True}),
                     ("model_routing", {"revision": revoked["revision"], "policy": True, "tool_models": False})]


def test_a_routing_revoke_cannot_be_confirmed_by_an_older_shared_state_publication(state_ui, monkeypatch):
    ui = state_ui
    saved = _accept(ui, _body(policy=policy(), tool_models={"sail": TOOL}))
    captured, release = threading.Event(), threading.Event()
    snapshots, project = [], routing_policy.public_settings

    def gated(settings=None, *, catalog=None):
        value = project(settings, catalog=catalog)
        if settings is not None:
            snapshots.append(value)
            if len(snapshots) == 1:
                captured.set()
                assert release.wait(10), "the older state publication was not released"
        return value

    monkeypatch.setattr(routing_policy, "public_settings", gated)

    async def scene():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ui.app), base_url="http://testserver") as client:
            first = asyncio.create_task(client.get(STATE))
            try:
                assert await asyncio.to_thread(captured.wait, 10)
                post = await client.post(DOOR, json={"if_unchanged": saved["revision"], "policy": None})
                assert post.status_code == 200, post.text
                readers = [asyncio.create_task(client.get(STATE)) for _ in range(3)]
                await asyncio.sleep(0)  # The post-receipt reads join the already-started flight.
            finally:
                release.set()
            return post, await first, await asyncio.gather(*readers)

    post, first, readers = asyncio.run(scene())
    revoked = post.json()["model_routing"]
    assert first.status_code == 200 and first.json()["model_routing"] == saved
    assert all(response.status_code == 200 and response.json()["model_routing"] == revoked for response in readers)
    assert revoked["policy"] is None and revoked["tool_models"] == {"sail": TOOL}
    assert snapshots == [saved, revoked]
    assert {response.headers[GENERATION_HEADER] for response in readers} == {"2"}


def test_credential_rotation_requires_fresh_consent_even_with_same_endpoint(ui):
    _accept(ui, _body(policy=policy(), tool_models={"sail": TOOL}))
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _owner_update_settings(lambda current: {**current, "OUROBOROS_CONNECTIONS": [_provider("fictional-rotation-key")]})
    display = routing_policy.public_settings()
    assert display["policy_needs_confirmation"] and display["tool_needs_confirmation"] == ["sail"]
    assert routing_policy.active_profile() == ("recipient_unconfirmed", None) and not routing_policy.permitted_route(API)
    assert routing_policy.ask_binding("sail") is None
    with pytest.raises(routing_policy.RoutingRecipientChanged):
        with routing_policy.plugin_dispatch("sail", binding=TOOL):
            pytest.fail("a revoked connection started a send")
    _accept(ui, _body(policy=policy(), tool_models={"sail": TOOL}))
    assert routing_policy.permitted_route(API)


def test_a_tool_recipient_change_does_not_disable_an_independent_policy(ui):
    saved = _accept(ui, _body(policy=policy(lead=LOCAL), tool_models={"sail": TOOL}))
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _owner_update_settings(lambda current: {**current, "OUROBOROS_CONNECTIONS": [_provider("fictional-rotation-key")]})
    display = routing_policy.public_settings()
    assert display["tool_needs_confirmation"] == ["sail"] and not display["policy_needs_confirmation"]
    assert ui.post(CHAT, json={**RULES, "routing_revision": saved["revision"]}).status_code == 200


def test_a_bound_lead_only_resolves_its_approved_network_target(ui):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import ConnectionUnavailable

    _accept(ui, _body(policy=policy()))
    with routing_policy.lead_dispatch(API["model"], False, routing_policy.lead_approval(API)):
        target = LLMClient().resolve_remote_target(API["model"])
        assert target["base_url"] == "http://catalog.example.invalid/v1" and target["follow_redirects"] is False
        with pytest.raises(ConnectionUnavailable):
            LLMClient().resolve_remote_target("openai-compatible@fiction::other-model")


def test_a_ruled_lead_keeps_its_approval_over_an_edit_of_the_rules_never_over_another_recipient(ui):
    """The approval a lead the rules chose runs on is its route to that confirmed recipient: a pure edit of the rules
    leaves it (a new policy revision, nothing to confirm), while the same model id on a replaced recipient, unconfirmed
    or confirmed again, is lost consent for the whole round (``route_rules.lead_send``), and the approval it was chosen
    under reaches nothing (``routing_policy.lead_dispatch``)."""
    from ouroboros import route_choice, route_rules
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import ROUTING_WITHHELD, RoutingRefusal

    _accept(ui, _body(policy=policy()))
    revision, approval = routing_policy.policy_revision(), routing_policy.lead_approval(API)
    assert approval and not routing_policy.lead_approval(LOCAL)  # the evaluator's route is no lead option
    ctx = SimpleNamespace(task_metadata={
        route_choice.LEAD_KEY: {"source": "rules", **API}, route_rules.REVISION_KEY: revision,
        route_rules.INTENT_KEY: {"revision": revision, "room": "", "decided": "selected"},
        route_rules.APPROVAL_KEY: approval})

    def send():
        with route_rules.lead_send(ctx, API["model"], False, nullcontext()):
            return LLMClient().resolve_remote_target(API["model"])["base_url"]

    edited = {**policy(), "rules": "Use the edited mixed-work policy."}
    response = ui.post(DOOR, json=_body(policy=edited))  # the same recipients: nothing to confirm
    assert response.status_code == 200, response.text
    assert routing_policy.policy_revision() != revision and routing_policy.lead_approval(API) == approval
    assert send() == "http://catalog.example.invalid/v1"  # the settled lead runs on, pinned to its recipient

    _owner_update_settings(lambda current: {**current, "OUROBOROS_CONNECTIONS": [_provider("fictional-rotation-key")]})
    with pytest.raises(RoutingRefusal) as unconfirmed:
        send()
    _accept(ui, _body(policy=edited))
    renewed = routing_policy.lead_approval(API)
    with pytest.raises(RoutingRefusal) as replaced:
        send()
    assert renewed and renewed != approval and unconfirmed.value.code == replaced.value.code == ROUTING_WITHHELD
    assert "routing rules changed" in replaced.value.presend_guidance
    with pytest.raises(routing_policy.RoutingRecipientChanged):
        with routing_policy.lead_dispatch(API["model"], False, approval):
            pytest.fail("the approval it was chosen under reached the replaced recipient")
    with routing_policy.lead_dispatch(API["model"], False, renewed):
        assert LLMClient().resolve_remote_target(API["model"])["base_url"] == "http://catalog.example.invalid/v1"


def test_a_plugin_sends_check_reads_its_very_recipient_not_its_skill_or_model(ui):
    from ouroboros.gateway.owner_settings import _owner_update_settings

    _accept(ui, _body(tool_models={"sail": TOOL}))
    with routing_policy.plugin_dispatch("sail", binding=TOOL) as check:
        check()  # the confirmed recipient, read again from the current settings
    _owner_update_settings(lambda current: {**current, "OUROBOROS_CONNECTIONS": [_provider("fictional-rotation-key")]})
    with pytest.raises(routing_policy.RoutingRecipientChanged):
        check()
    _accept(ui, _body(tool_models={"sail": TOOL}))  # confirmed again: the same skill, binding and model id
    assert routing_policy.ask_binding("sail") == TOOL
    with pytest.raises(routing_policy.RoutingRecipientChanged):
        check()  # not the recipient this send was admitted to
    with routing_policy.plugin_dispatch("sail", binding=TOOL) as fresh:
        fresh()


@pytest.mark.parametrize(("subject", "actor", "changes"), [
    ("tide:choose", "tide", {"content_hash": "a" * 64}),  # new reviewed bytes at the same installation
    ("sail", "sail", {"installation": "sail-reinstalled"}),  # same release installed anew
    ("sail", "sail", {"runtime_identity": "repository-replacement"}),  # repository payload without an install record
])
def test_binding_and_confirmation_follow_the_active_bytes_of_the_exact_installation(state_ui, publications,
                                                                              subject, actor, changes):
    ui = state_ui
    router = actor == "tide"
    original = publications.extensions[actor]
    if "runtime_identity" in changes:
        original = replace(original, installation="", runtime_identity="original-repository")
        publications.publish(actor, original)
    choice = {"policy": policy(), "tool_models": {"sail": TOOL}}
    saved = _accept(ui, _body(**choice))
    held = ui.get(STATE)
    assert held.status_code == 200 and held.json()["model_routing"] == saved
    generation = original.generation_digest
    recorded = routing_policy.ask_grant(subject, router=router, generation=generation)
    assert recorded[0] and recorded[1]
    revision = routing_policy.policy_revision() if router else None
    with routing_policy.plugin_dispatch(subject, router=router, revision=revision, generation=generation,
                                        expected_grant=recorded) as check:
        check()

    # While stopped the capability goes away, not the saved choice. Reloading the same installation can use it again.
    publications.publish(actor, None)
    stopped = ui.get(STATE)
    assert stopped.headers[GENERATION_HEADER] != held.headers[GENERATION_HEADER]
    assert stopped.json()["model_routing"] == {**saved, ("routers" if router else "tools"): []}
    assert routing_policy.ask_grant(subject, router=router) == (None, None)
    reloaded = replace(original, generation_digest="reloaded-publication")
    publications.publish(actor, reloaded)
    held = ui.get(STATE)
    assert held.headers[GENERATION_HEADER] != stopped.headers[GENERATION_HEADER]
    assert held.json()["model_routing"] == saved
    assert routing_policy.ask_grant(subject, router=router, generation=reloaded.generation_digest) == recorded
    with pytest.raises(routing_policy.RoutingRecipientChanged):
        check()

    # Replace while stopped. No read sees the withdrawal, and the reloaded lists still have the same public rows.
    publications.publish(actor, None)
    replacement = replace(reloaded, generation_digest="replacement-publication", **changes)
    publications.publish(actor, replacement)
    pending = ui.get(STATE)
    assert pending.headers[GENERATION_HEADER] != held.headers[GENERATION_HEADER]
    view = pending.json()["model_routing"]
    assert (view["revision"], view["routers"], view["tools"]) == (saved["revision"], saved["routers"], saved["tools"])
    assert view["policy_needs_confirmation"] is router
    assert view["tool_needs_confirmation"] == ([] if router else [actor])
    assert "_publication" not in pending.text and "replacement-publication" not in pending.text
    assert routing_policy.ask_grant(subject, router=router, generation=replacement.generation_digest) == (None, None)
    assert ui.get(STATE).headers[GENERATION_HEADER] == pending.headers[GENERATION_HEADER]
    picked = ui.post(CHAT, json={**RULES, "routing_revision": view["revision"]})
    if router:
        assert picked.status_code == 409 and picked.json()["code"] == "settings_changed_elsewhere", picked.text
    else:
        assert picked.status_code == 200 and picked.json()["model_choice"]["kind"] == "rules", picked.text
    before = config.SETTINGS_PATH.read_bytes()
    body = _body(**choice)
    preview = ui.post(DOOR, json=body)
    assert preview.status_code == 409, preview.text
    proof = preview.json()["recipients"]["fingerprint"]
    newer = replace(replacement, content_hash="b" * 64, generation_digest="newer-publication")
    publications.publish(actor, newer)
    refused = ui.post(DOOR, json={**body, "recipient_confirmation": {"fingerprint": proof}})
    assert refused.status_code == 409 and config.SETTINGS_PATH.read_bytes() == before
    assert refused.json()["recipients"]["fingerprint"] != proof
    confirmed = _accept(ui, body)
    assert not confirmed["needs_confirmation"] and confirmed["revision"] != view["revision"]
    with routing_policy.plugin_dispatch(subject, router=router, generation=newer.generation_digest,
                                        revision=routing_policy.policy_revision() if router else None) as fresh:
        fresh()
    with pytest.raises(routing_policy.RoutingRecipientChanged):
        with routing_policy.plugin_dispatch(subject, router=router, generation=replacement.generation_digest,
                                            revision=routing_policy.policy_revision() if router else None):
            pytest.fail("the previous publication inherited the replacement's consent")
    picked = ui.post(CHAT, json={**RULES, "routing_revision": confirmed["revision"]})
    assert picked.status_code == 200 and picked.json()["model_choice"]["kind"] == "rules", picked.text


def test_name_only_grants_keep_the_editor_choice_without_authorizing_use(ui, publications):
    _accept(ui, _body(policy=policy(), tool_models={"sail": TOOL}))
    old = _saved()
    for name in ("router:tide:choose", "plugin_tool:sail"):
        del old[routing_policy.SETTINGS_KEY]["approvals"][name]["publication"]
    display = routing_policy.public_settings(old)
    assert display["policy"]["router"] == "tide:choose" and display["tool_models"] == {"sail": TOOL}
    assert display["policy_needs_confirmation"] and display["tool_needs_confirmation"] == ["sail"]
    generation = publications.extensions["sail"].generation_digest
    assert routing_policy.ask_grant("sail", settings=old, generation=generation) == (None, None)
    assert routing_policy.ask_grant("tide:choose", router=True, settings=old) == (None, None)
    assert routing_policy.lead_approval(API, settings=old) == routing_policy.lead_approval(API)


@pytest.mark.parametrize("role", ["lead", "model_router", "plugin_tool"])
def test_scoped_local_counts_and_sends_require_the_confirmed_launch_even_after_queue_wait(ui, monkeypatch, role):
    from ouroboros import llm_local, local_model
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import ROUTING_REFUSED, RoutingRefusal
    from ouroboros.usage_accounting import UsageScope, usage_scope

    manager = local_model.LocalModelManager()
    monkeypatch.delenv("OUROBOROS_IN_WORKER", raising=False)
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    monkeypatch.setattr(llm_local, "local_context_limits", lambda maximum, evidence=None: (0, maximum))
    counts, sends = [], []
    monkeypatch.setattr(manager, "measure_prepared_input", lambda payload, **_: counts.append(payload))
    # Save before Start. B and A have the same display ID, but different repositories with the same nested filename.
    assert not _accept(ui, _body(policy=policy(lead=LOCAL), tool_models={"sail": {**LOCAL, "reads": []}}))[
        "needs_confirmation"]

    def serve(repository):
        model_path = f"/synthetic/models--{repository}--harbor/snapshots/revision/quant/harbor.gguf"
        manager._status, manager._model_path, manager._serving_context_length = "ready", model_path, 8000
        manager._proc = SimpleNamespace(pid=42 if repository == "example" else 43, poll=lambda: None)
        manager._model_launch = {"selection": [LOCAL["model"], f"{repository}/harbor", LOCAL["model"]],
                                 "artifact": f"hf:{repository}/harbor:quant/harbor.gguf"}

    def create(**payload):
        sends.append(payload)
        return SimpleNamespace(model_dump=lambda: {"choices": [{"message": {"role": "assistant", "content": "OK"},
                                                                 "finish_reason": "stop"}], "usage": {}})

    client = LLMClient(api_key="unused")
    sdk = SimpleNamespace(base_url="http://127.0.0.1:8766/v1/", chat=SimpleNamespace(
        completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(client, "_get_local_client", lambda: sdk)
    late_restart = False
    limit_send = llm_local.limit_physical_send

    def wait_then_send(target, send):
        dispatch = limit_send(target, send)

        def after_wait():
            if late_restart:
                serve("other")
            return dispatch()

        return after_wait

    monkeypatch.setattr(llm_local, "limit_physical_send", wait_then_send)

    def dispatch():
        if role == "lead":
            return routing_policy.lead_dispatch(LOCAL["model"], True, routing_policy.lead_approval(LOCAL))
        if role == "model_router":
            return routing_policy.plugin_dispatch("tide:choose", router=True, revision=routing_policy.policy_revision())
        return routing_policy.plugin_dispatch("sail")

    def chat():
        with usage_scope(UsageScope(drive_root=ui.app.state.drive_root, task_id="test-local-routing")), dispatch():
            return client.chat([{"role": "user", "content": "Use these synthetic notes."}], **LOCAL, max_tokens=64)[0]

    serve("other")
    with pytest.raises(RoutingRefusal, match="Stop and start"):
        chat()
    assert not counts and not sends
    serve("example")
    assert chat()["content"] == "OK" and len(counts) == len(sends) == 1
    late_restart = True  # after the successful measurement/preflight, but before the physical sender's slot
    with pytest.raises(RoutingRefusal) as refused:
        chat()
    assert refused.value.code == ROUTING_REFUSED and len(counts) == 2 and len(sends) == 1


def test_two_server_engines_on_one_host_confirm_as_two_recipients():
    """The confirmation names a server recipient by its whole identity (``remote_recipients.IDENTITY``, which
    ``web/modules/recipient_disclosure.js`` groups by): two stores behind one SSH host and label stay two rows."""
    from ouroboros.remote_engines import DEFAULT_ENGINE_HOME
    from ouroboros.remote_recipients import IDENTITY

    names = ("north", "south")
    tunnel = {"ssh_host": "build.example", "engine_home": DEFAULT_ENGINE_HOME, "principal": "uid:1"}
    settings = {"OUROBOROS_ENGINE_CONNECTIONS": [{"name": name, "label": "Build box", "ssh_host": "build.example",
                                                  "enabled": True, "trusted": True} for name in names],
                "OUROBOROS_ENGINE_TRUST": {name: {"store": f"store-{name}", "principal": "uid:1"} for name in names}}
    observed = {name: {"store": f"store-{name}", "sources": ["raw"], "tunnel": tunnel} for name in names}
    shown = [routing_policy._new_grant("lead", name, {"model": f"claudexor@{name}::raw=text-model", "use_local": False},
                                       settings, {}, observed)[1] for name in names]
    assert all(set(IDENTITY) <= set(row) and row["label"] == "Build box" for row in shown)
    assert [(row["engine"], row["ssh_host"], row["store"], row["source"]) for row in shown] == [
        ("north", "build.example", "store-north", "raw"), ("south", "build.example", "store-south", "raw")]


def test_rules_are_an_explicit_room_choice_and_keep_the_ordinary_fallback(isolated_runtime, ui):  # noqa: F811
    previous = saved_choice(isolated_runtime)["choice_token"]
    assert ui.post(CHAT, json=RULES).status_code == 409
    saved = _accept(ui, _body(policy=policy(lead=LOCAL)))
    reply = ui.post(CHAT, json={**RULES, "routing_revision": saved["revision"]})
    assert reply.status_code == 200, reply.text
    ordinary = {"kind": "model", "model": "openai::ordinary", "use_local": False}
    assert reply.json()["model_choice"] == {"kind": "rules", "fallback": ordinary}
    assert new_room_choice()["model_choice"] == ordinary
    assert new_room_choice()["model_choice_copied"] is True
    projects_registry.create_project(isolated_runtime, "studio", origin="owner_ui")
    room = ui.post(CHAT, json={"kind": "rules", "project_id": "studio", "routing_revision": saved["revision"]})
    assert room.status_code == 200, room.text
    assert room.json()["model_choice"] == {"kind": "rules", "fallback": ordinary, "fallback_copied": True}
    assert saved_choice(isolated_runtime, "studio")["choice_token"] == room.json()["choice_token"]
    with pytest.raises(ModelChoiceChanged, match="Nothing was sent"):
        accepted_web_choices(isolated_runtime, 1, "Use the pages", None, previous, [])
    token = reply.json()["choice_token"]
    assigned, recipient = accepted_web_choices(isolated_runtime, 1, "Use the pages", None, token,
                                                [{"upload": "fixture.pdf", "mime": "application/pdf"}], shown=ordinary)
    assert assigned["routing_revision"] == routing_policy.policy_revision()
    assert "pick one to send the original" in recipient["none"]
    assert accepted_web_choices(isolated_runtime, 1, "Yes", {"work_task_id": "fixture"}, token, []) == (None, None)
    ui.post(CHAT, json={**RULES, "kind": "main"})
    assert saved_choice(isolated_runtime)["model_choice"] == {"kind": "main"}


def test_rules_withhold_an_original_from_a_stale_composer_even_after_remove(ui):
    root = ui.app.state.drive_root
    assert ui.post(CHAT, json={**RULES, "kind": "model", **API}).status_code == 200
    stale_window = {**API, "witness": recipient_witnesses([API])[f"{API['model']}|0"]}
    files = [{"upload": "fixture.pdf", "mime": "application/pdf"}]
    saved = _accept(ui, _body(policy=policy()))
    picked = ui.post(CHAT, json={**RULES, "routing_revision": saved["revision"]})
    assert picked.status_code == 200 and picked.json()["model_choice"]["fallback"] == {"kind": "model", **API}

    for remove in (False, True):
        if remove:
            assert ui.post(DOOR, json=_body(policy=None)).status_code == 200
        # An older page sends the previously shown model and its valid recipient witness, but no new-work token.
        assigned, pin = accepted_web_choices(root, 1, "Use the original", None, None, files, shown=stale_window)
        assert assigned is None and "key" not in pin and "pick one to send the original" in pin["none"]

    picked = ui.post(CHAT, json={**RULES, "kind": "model", **API})
    assert picked.status_code == 200
    assigned, pin = accepted_web_choices(root, 1, "Use the original", None, picked.json()["choice_token"],
                                        files, shown=stale_window)
    assert assigned["model_choice"] == {"kind": "model", **API}
    assert pin == {"model": API["model"], "key": media_route_key(API["model"])} and pin["key"]


def test_raw_subscription_recipient_is_matched_before_any_upload(ui, monkeypatch):
    from ouroboros import claudexor_daemon
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    gateway = SimpleNamespace(store_identity="fixture-store", list_model_sources=lambda **_: {"sources": [{"id": "raw"}]})
    @contextmanager
    def read(**_):
        yield gateway
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", read)
    route = {"model": "claudexor::raw=text-model", "use_local": False}
    absent = ui.post(DOOR, json=_body(policy=policy(evaluator={"model": "claudexor::cli-only=m", "use_local": False})))
    assert absent.status_code == 400 and not routing_policy.policy_revision(), absent.text
    _accept(ui, _body(policy=policy(evaluator=route, lead=LOCAL)))
    bound = routing_policy.ask_binding("tide:choose", router=True)
    with routing_policy.plugin_dispatch("tide:choose", router=True, revision=routing_policy.policy_revision(), binding=bound):
        assert routing_policy.admit_subscription_gateway(gateway, route["model"], "model_router")
        with pytest.raises(ClaudexorUnavailable):
            routing_policy.admit_subscription_gateway(SimpleNamespace(store_identity="other-store"), route["model"], "model_router")
    with pytest.raises(ClaudexorUnavailable):
        routing_policy.admit_subscription_gateway(gateway, route["model"], "model_router")


def test_adding_an_option_keeps_an_offline_options_exact_approval(ui, monkeypatch):
    from ouroboros import claudexor_daemon

    gateway = SimpleNamespace(store_identity="first-store", list_model_sources=lambda **_: {"sources": [{"id": "raw"}]})

    @contextmanager
    def read(**_):
        if gateway.store_identity is None:
            raise OSError("the fixture engine is offline")
        yield gateway

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", read)
    route = {"model": "claudexor::raw=text-model", "use_local": False}
    _accept(ui, _body(policy=policy(lead=route)))
    before = config.SETTINGS_PATH.read_bytes()
    old = _saved()[routing_policy.SETTINGS_KEY]["approvals"]["lead:open"]
    gateway.store_identity = None
    edit = policy(lead=route)
    edit["options"].append({"id": "second", "name": "Another option", **API})
    body = _body(policy=edit)

    withheld = ui.post(DOOR, json=body)
    preview = ui.post(DOOR, json={**body, "recipient_confirmation": {"preview": True}})
    assert withheld.status_code == preview.status_code == 409, (withheld.text, preview.text)
    assert preview.json()["code"] == "remote_recipient_preview"
    recipients = preview.json()["recipients"]
    assert withheld.json()["recipients"] == recipients
    assert [send["option"] for row in recipients["recipients"] for send in row["sends"]] == ["second"]
    confirm = {**body, "recipient_confirmation": {"fingerprint": recipients["fingerprint"]}}
    moved = {**edit, "options": [{**edit["options"][0], "model": "claudexor::raw=other-model"}, edit["options"][1]]}
    assert ui.post(DOOR, json={**confirm, "policy": moved}).status_code == 400

    gateway.store_identity = "replacement-store"  # a changed recipient needs its own preview
    changed = ui.post(DOOR, json=confirm)
    assert changed.status_code == 409 and changed.json()["recipients"]["fingerprint"] != recipients["fingerprint"]
    assert config.SETTINGS_PATH.read_bytes() == before

    gateway.store_identity = None  # unchanged recipient still unobserved when the owner accepts the added option
    saved = ui.post(DOOR, json=confirm)
    assert saved.status_code == 200, saved.text
    assert saved.json()["model_routing"]["policy"] == {**edit, "reads": ["conversation", "decisions", "attachments"]}
    approvals = _saved()[routing_policy.SETTINGS_KEY]["approvals"]
    assert approvals["lead:open"] == old and approvals["lead:second"]["binding"] == API
