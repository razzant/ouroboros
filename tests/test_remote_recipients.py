"""What goes to a server engine: shown before it is chosen, consented in the same write, checked against the actual
target before anything is sent (``ouroboros/remote_recipients.py``).

Synthetic offline fixtures only: two invented engines (``orchard``, ``meadow``) at ``.invalid`` addresses, two invented
model sources there (``nimbus``, ``cirrus``), two invented rooms (Garden Room, Atlas Room) and invented receivers that
only record what reached them. No engine, SSH, network, provider or account is reached, and no installation's own
settings are read (``isolated_runtime``, autouse here). Trust and a consent are separate facts throughout: a fixture
never grants the second by granting the first.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import types

import pytest

from ouroboros import config
from ouroboros import projects_registry as projects
from ouroboros import remote_recipients as recipients
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.route_choice import following_route
from tests._bindings import break_bindings, heal_bindings
from tests._safety_fixtures import supervisor as supervisor_fixture
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated root
from tests._remote_recipient_fixtures import (  # noqa: F401 -- also the names neighbouring suites import from here
    CIRRUS, ENGINE, FIRST, FOLLOWERS, HERE, MEADOW, OTHER, PRINCIPAL, ROWS, STORE, STORE_AGAIN, THERE, THERE_TOO, _disk,
    _grant, _Receiver, _record, _scopes, _settings, _target as _engine_target, _who, _write,
)

supervisor = supervisor_fixture


def test_a_continuations_new_documents_wait_for_the_engines_admission(monkeypatch):
    import pathlib
    from types import SimpleNamespace

    from ouroboros import delegate_custody, delegate_documents, delegate_evidence

    row = {"relpath": "attachments/brief.md", "mime": "text/markdown", "size": 3, "sha256": "0" * 64,
           "status": "staged", "abs_path": "/task/drive/brief.md"}
    blocked, reached = [], []
    monkeypatch.setattr(delegate_documents, "task_inputs", lambda ctx, paths: [row])
    monkeypatch.setattr(delegate_documents, "_admitted_store",
                        lambda gateway, route_id, rows: reached.append("store") or ("store-1", False))
    monkeypatch.setattr(delegate_documents, "_import", lambda *args, **kwargs: reached.append("import") or {
        "path": row["relpath"], "resource_id": "res-1", "origin": "imported"})
    monkeypatch.setattr(delegate_custody, "custody_root", lambda ctx: pathlib.Path("/task/drive"))
    monkeypatch.setattr(delegate_evidence, "record_start_blocked", lambda ctx, task_id, code: blocked.append(code))
    ctx = SimpleNamespace(task_id="t-1")

    def refuse():
        raise ClaudexorUnavailable("remote_engine_untrusted", "not trusted here; nothing was sent")

    with pytest.raises(ClaudexorUnavailable) as refused:
        delegate_documents.attach_selected_documents(ctx, SimpleNamespace(admit_new=refuse), "codex", [row["relpath"]])
    assert refused.value.code == "remote_engine_untrusted" and reached == [] and blocked == ["remote_engine_untrusted"]
    delegate_documents.attach_selected_documents(ctx, SimpleNamespace(admit_new=dict), "codex", [row["relpath"]])
    assert reached == ["store", "import"]
    reached.clear()
    delegate_documents.attach_selected_documents(ctx, SimpleNamespace(), "codex", [row["relpath"]])  # owned engine
    assert reached == ["store", "import"]


def _target(model):
    """The fixtures' target with the route it was resolved from (``usage_model``): a lead the rules chose is found by it."""
    return {**_engine_target(model), "usage_model": model}


def _ruled_settings(*, store=STORE):
    from ouroboros.routing_policy import SETTINGS_KEY

    lead = {"model": THERE, "use_local": False}
    return _settings(trust=store, **{SETTINGS_KEY: {
        "policy_version": "consented-rules", "policy": {"router": "test:choose", "rules": "Choose the test lead.",
            "evaluator": {"model": HERE, "use_local": False},
            "options": [{"id": "parent", "name": "Parent", **lead}], "default": "parent", "reads": []},
        "approvals": {"lead:parent": {"binding": lead, "recipient": _who(store=store)}}}})


# --- the recipient and what is shown before the write --------------------------------------------------------------

def test_a_main_on_a_server_shows_its_whole_recipient_and_only_the_roles_that_really_follow_it():
    view = recipients.preview(_settings(), _settings(THERE))
    assert view["needed"] is True and len(view["fingerprint"]) == 32
    [found] = view["recipients"]
    assert {key: found[key] for key in recipients.IDENTITY} == _who() and found["label"] == "Orchard box"
    assert _scopes(view) == {"main", *FOLLOWERS}, "Vision keeps its own model: no role that only could follow is shown"
    said = {send["scope"]: send for send in found["sends"]}
    assert said["main"]["carries"] == recipients.SCOPES["main"] and said["safety"]["follows"] == "main"
    assert "secret" not in recipients.SCOPES["safety"].lower(), "no promise of masking the display rules do not keep"
    # Safety would move there: the checker it has now, whose readiness This Mac cannot tell, may stay; a writer without
    # Safety's own authority cannot move it, and says so.
    checker = view["checker"]
    assert checker["previous"] == {"model": HERE, "use_local": False, "follows": "main", "readiness": "unknown"}
    assert checker["keep"] is True and checker["send"] is False and "owner settings" in checker["send_reason"]
    assert recipients.preview(_settings(), _settings(THERE), authority=True)["checker"]["send"] is True


def test_two_providers_on_one_engine_and_store_are_two_recipients_with_independent_consents():
    grants = [_grant(scope) for scope in ("main", *FOLLOWERS)]
    assert recipients.preview(_settings(grants=grants), _settings(THERE, grants=grants))["needed"] is False
    other = recipients.preview(_settings(THERE, grants=grants), _settings(CIRRUS, grants=grants))
    assert [found["source"] for found in other["recipients"]] == ["cirrus"] and _scopes(other) == {"main", *FOLLOWERS}
    assert other["checker"]["keep"] is True, "the checker it has now, confirmed for its own recipient, may stay there"
    assert recipients.granted(grants, _who("nimbus"), "main") and not recipients.granted(grants, _who("cirrus"), "main")


def test_a_role_sends_to_a_server_by_the_lane_it_runs_on_never_by_what_its_models_name_says():
    """A server's native id may end in the words a local model is shown with. With Main's box off its followers, an
    empty Vision included, send there and each still asks for its own consent; with the box on nothing leaves This Mac.
    Vision's own slot has no box, so there the label is the lane. A choice for one work states its lane itself."""
    labelled, everyone = THERE + " (local)", {"main", "vision", *FOLLOWERS}
    before, held = _settings(OUROBOROS_MODEL_VISION=""), _settings(labelled, OUROBOROS_MODEL_VISION="")
    assert _scopes(recipients.preview(before, held)) == everyone
    granted = {**held, recipients.SCOPES_KEY: json.dumps([_grant("main")])}
    assert _scopes(recipients.preview(granted, granted, engine=ENGINE)) == everyone - {"main"}, "one consent lends none"
    assert recipients.routes({**held, "USE_LOCAL_MAIN": True}) == []
    assert recipients.routes(_settings(OUROBOROS_MODEL_VISION=labelled)) == []
    assert [row["role"] for row in recipients.routes(_settings(OUROBOROS_MODEL_VISION=THERE))] == ["vision"]
    card = {"source": "owner", "model": labelled, "recipient": {**_who(), "purpose": "work"}}
    for local, recipient in ((False, _who()), (True, None)):
        assert recipients._card_recipient({**card, "use_local": local}) == recipient
        waiter = types.SimpleNamespace(recipients={"main": {**_who(), "purpose": "work"}},
                                       overrides={"main": {"model": labelled, "use_local": local}})
        assert recipients._work_consent("main", _who(), waiter) is (recipient is not None)


def test_only_what_starts_going_is_shown_and_an_unchanged_route_lends_nothing():
    grants = [_grant(scope) for scope in ("main", *FOLLOWERS)]
    before = _settings(THERE, grants=grants)
    returning = recipients.preview(before, {**before, "OUROBOROS_MODEL_VISION": ""})  # Vision returns to Main
    assert _scopes(returning) == {"vision"} and "checker" not in returning
    # A route already there with no consent (an older record) is not asked about by an unrelated change, and stays
    # refused at its send; the change asks only for what it starts.
    unconsented = _settings(THERE, grants=[_grant("main")])
    assert recipients.preview(unconsented, {**unconsented, "OUROBOROS_MODEL_VISION": "openai::eye-large"})["needed"] is False


@pytest.mark.parametrize("raw,note", [
    (json.dumps({ENGINE: {"store": STORE, "scopes": ["main"]}}), "earlier form"),
    (json.dumps([{**_grant("main"), "source": ""}, {k: v for k, v in _grant("main").items() if k != "engine_home"}]),
     "incomplete"),
    ("{not json", "unreadable"),
])
def test_an_earlier_or_incomplete_record_confers_nothing_and_is_never_completed(raw, note):
    grants, said = recipients.normalize_grants(raw)
    assert grants == [] and note in said
    held = {**_settings(THERE), recipients.SCOPES_KEY: raw}
    assert _scopes(recipients.preview(held, held, engine=ENGINE)) == {"main", *FOLLOWERS}, "every route there is asked"


def test_a_consent_is_bound_to_the_address_home_and_store_and_another_one_asks_again():
    grants = [_grant(scope) for scope in ("main", *FOLLOWERS)]
    before = _settings(THERE, grants=grants)
    retrusted = _settings(THERE, trust=STORE_AGAIN, grants=grants)
    assert recipients._standing(grants, recipients.engines(retrusted)) == []
    view = recipients.preview(before, retrusted)
    assert view["needed"] is True and view["recipients"][0]["store"] == STORE_AGAIN
    moved = {**before, "OUROBOROS_ENGINE_CONNECTIONS": [{**ROWS[0], "ssh_host": "gardener@moved.invalid"}, ROWS[1]]}
    assert recipients.preview(before, moved)["recipients"][0]["ssh_host"] == "gardener@moved.invalid"


def test_an_untrusted_or_switched_off_engine_needs_nothing_until_the_write_that_makes_it_active():
    empty = {"needed": False, "recipients": [], "fingerprint": ""}
    assert recipients.preview(_settings(trust=None), _settings(THERE, trust=None)) == empty
    trusting = recipients.preview(_settings(THERE, trust=None), _settings(THERE))
    assert trusting["needed"] is True and _scopes(trusting) == {"main", *FOLLOWERS}
    assert recipients.preview(_settings(enabled=False), _settings(THERE, enabled=False)) == empty


def test_a_purpose_comes_from_where_a_call_runs_and_one_role_never_lends_another_its_consent():
    expected = {"main": "main", "reviewer:main": "main", "lead": "lead", "light": "light", "vision": "vision",
                "safety": "safety", "consciousness": "consciousness", "fallback:0": "", "": "", "websearch": "",
                "deep_review": "", "reviewer:seat": "", "subagent:helper": "",
                "subagent:main": "", "reviewer:Main": ""}
    assert {role: recipients.send_purpose(role) for role in expected} == expected
    with recipients.checking():  # a Safety check's own route, its fallbacks and its repair: a check, every one
        assert {recipients.send_purpose(role) for role in ("safety", "fallback:0", "main", "")} == {"safety"}
    assert recipients.send_purpose("fallback:0") == ""


@pytest.mark.parametrize("raw,problem", [
    ({"preview": True, "fingerprint": "0" * 32}, "asks for a preview"),
    ({}, "asks for a preview"),
    ({"fingerprint": "not-a-digest"}, "fingerprint"),
    ({"fingerprint": "a" * 32, "checker": "maybe"}, "checker"),
    ({"preview": True, "checker": "keep"}, "asks for a preview"),
    ({"fingerprint": "a" * 32, "extra": 1}, "must be an object"),
])
def test_a_malformed_answer_is_refused_before_anything_is_judged(raw, problem):
    with pytest.raises(ValueError, match=problem):
        recipients.normalize_answer(raw)
    assert recipients.normalize_answer(None) is None
    assert recipients.normalize_answer({"preview": True, "engine": ENGINE}) == {
        "preview": True, "fingerprint": "", "checker": "", "engine": ENGINE}


# --- the owner's doors: Main and a room through the composer's writer, Settings' own writer ------------------------

@pytest.fixture
def composer(isolated_runtime, monkeypatch):  # noqa: F811 -- the imported fixture, used by name
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.owner_effort import api_owner_chat_model
    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from supervisor import workers

    monkeypatch.setattr(workers, "WORKERS", {0: types.SimpleNamespace()})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(workers, "_worker_pool_execution_state",
                        lambda *_a, **_kw: {"available": True, "disabled_reason": "", "worker_count": 1})
    project = config.apply_settings_to_env

    def project_for_readers(settings, *, environ=None, keys=None):
        # Suppress the endpoint's process-wide write, but let route_choice build the send's private view.
        if environ is not None:
            project(settings, environ=environ, keys=keys)

    monkeypatch.setattr(config, "apply_settings_to_env", project_for_readers)
    save_owner(_settings())  # Main on This Mac: nothing goes to a server, nothing is asked
    for pid, name in (("garden", "Garden Room"), ("atlas", "Atlas Room")):
        projects.create_project(isolated_runtime, pid, name=name, origin="owner_ui")
    app = Starlette(routes=[Route("/api/owner/chat-model", api_owner_chat_model, methods=["POST"]),
                            Route("/api/owner/safety-model", api_owner_safety_model, methods=["POST"])])
    app.state.drive_root = isolated_runtime
    return isolated_runtime, TestClient(app)


def _change(answer=None, *, unset=(), authority=False, **fields):
    """An owner write of just these fields, as Settings makes it (the document keeps the rest)."""
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document

    with recipients.owner_answer(recipients.normalize_answer(answer)):
        _owner_update_settings(fields_on_saved_document(fields), allow_safety_lowering=authority, unset=unset)


def _room(root, pid: str) -> dict:
    data = json.loads((root / "state/projects.json").read_text(encoding="utf-8"))
    return next(row for row in data["projects"] if row["id"] == pid)


def _bind(root, works: dict) -> None:
    """Bind each work to its room as the host does (``projects_registry.bind_task_to_project``): the row names the
    room's address, which the room rule's strict reader requires (a held row without one is unavailable, no room)."""
    for task_id, pid in works.items():
        projects.bind_task_to_project(root, task_id, pid, origin={"absent": "system"})


def _main(client, model=THERE, answer=None):
    # Main the role has moved out of the composer. Its owner writer in Settings still owns the checker decision.
    body = {"settings": {"OUROBOROS_MODEL": model, "USE_LOCAL_MAIN": False}}
    return client.post("/api/owner/safety-model", json={**body, **({recipients.CONFIRMATION_FIELD: answer} if answer else {})})


def _main_chat(client, model=THERE, answer=None):
    body = {"scope": "main_chat", "kind": "model", "model": model, "use_local": False}
    return client.post("/api/owner/chat-model", json={**body, **({recipients.CONFIRMATION_FIELD: answer} if answer else {})})



@pytest.mark.parametrize("checker", ["", "openai::fixture-checker"])
def test_main_chat_remote_confirmation_is_scoped_and_not_copied_to_projects(composer, checker):
    from ouroboros import route_choice, safety_config
    from ouroboros.composer_cognition import model_choice_token

    root, client = composer
    if checker:
        _write({**_disk(), "OUROBOROS_MODEL_SAFETY": checker})
    before = _disk()
    remote = _main_chat(client)
    assert remote.status_code == 409 and remote.json()["code"] == recipients.UNCONFIRMED
    view = remote.json()["recipients"]
    assert _scopes(view) == {"main_chat"} and "checker" not in view
    assert remote.json()["saved"] is False and _disk() == before
    assert _main_chat(client, model=CIRRUS, answer={"fingerprint": view["fingerprint"]}).status_code == 409
    confirmed = _main_chat(client, answer={"fingerprint": view["fingerprint"]})
    assert confirmed.status_code == 200, confirmed.text
    choice = {"kind": "model", "model": THERE, "use_local": False}
    assert confirmed.json()["choice_token"] == model_choice_token("", choice)
    saved = _disk()
    assert confirmed.json()["model_choice"] == choice and saved["OUROBOROS_MODEL"] == before["OUROBOROS_MODEL"]
    # An unconfigured checker can be stored as blank or omitted; an explicit checker must survive as written.
    assert saved.get("OUROBOROS_MODEL_SAFETY", "") == before.get("OUROBOROS_MODEL_SAFETY", "") == checker
    assert safety_config.safety_configuration(saved) == safety_config.safety_configuration(before)
    assert _record() == [_grant("main_chat")]
    assert _main_chat(client).status_code == 200 and _record() == [_grant("main_chat")]
    row = projects.create_project(root, "copy", origin="owner_ui")
    copy = _room(root, row["id"])
    assert copy["model_choice"] == choice and recipients.ROOM_KEY not in copy
    ask_room = client.post("/api/owner/chat-model", json={**choice, "project_id": copy["id"]})
    assert ask_room.status_code == 409 and _scopes(ask_room.json()["recipients"]) == {copy.get("name") or copy["id"]}
    work = {"id": "main-chat-work", "chat_id": 1, "_is_direct_chat": True,
            "metadata": route_choice.new_work_carriers({"model_choice": choice})}
    assert _main_chat(client, model=HERE).status_code == 200  # a later pick does not change the accepted lead
    route_choice.capture_lead(work, root, settings=_disk())
    tag = work["metadata"][recipients.STARTED_KEY]
    assert tag["scope"] == "main_chat" and tag["task_id"] == work["id"] and tag["room"] == ""
    assert recipients._started_consent(work, _who(), "lead", work["id"], "")
    assert not recipients._started_consent(work, _who(), "main", work["id"], "")
    assert not recipients._started_consent(work, _who(), "lead", work["id"], copy["id"])
    assert not recipients._started_consent(work, _who(), "lead", work["id"], "", place=True)


def test_main_chat_same_saved_route_previews_again_when_grant_is_missing(composer):
    _root, client = composer
    _write(_settings(OUROBOROS_MAIN_CHAT_MODEL=THERE))
    before = _disk()
    reply = _main_chat(client)
    assert reply.status_code == 409 and _disk() == before
    with_answer = _main_chat(client, answer={"fingerprint": reply.json()["recipients"]["fingerprint"]})
    assert with_answer.status_code == 200, with_answer.text
    assert with_answer.json()["model_choice"] == with_answer.json()["previous_model_choice"]
    assert _record() == [_grant("main_chat")]


def _admitted(model, role, *, in_check=False, waiter=None, media=False, store=STORE) -> bool:
    engine = _target(model)["connection"]
    receiver = _Receiver(engine, store=store if engine == ENGINE else "store-meadow-1")
    try:
        with recipients.checking() if in_check else _nothing():
            recipients.admit_send(receiver, _target(model), role, waiter=waiter, media=media)
        return True
    except ClaudexorUnavailable as refused:
        assert refused.code == (recipients.MEDIA_REFUSAL if media else recipients.SEND_REFUSAL)
        return False


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_catalog_api_row_authorizes_only_its_selected_source_and_engine(composer):
    actor = {"selected_subagent_id": "spruce", "route": {"kind": "api_model", "target_id": THERE},
             "placement": {"engine": ENGINE, "by": "agent"}}
    waiter = types.SimpleNamespace(task={"configured_subagent": actor})
    role = "subagent:spruce"
    assert _admitted(THERE, role, waiter=waiter)
    assert not _admitted(CIRRUS, role, waiter=waiter)
    assert not _admitted(MEADOW, role, waiter=waiter)
    assert not _admitted(THERE, "subagent:ash", waiter=waiter)
    assert not _admitted(THERE, role, waiter=waiter, in_check=True)
    assert not _admitted(THERE, role)
    seat = types.SimpleNamespace(slot_id="spruce", subagent_id="spruce", model_role="reviewer:spruce",
                                 model=THERE, use_local=False)
    with recipients.seated_review(seat):
        assert _admitted(THERE, seat.model_role)
        assert not _admitted(CIRRUS, seat.model_role)
        assert not _admitted(THERE, seat.model_role, in_check=True)
    assert not _admitted(THERE, seat.model_role)


def test_nanny_uses_the_confirmed_scope_of_its_parent_not_the_leafs_engine(composer, monkeypatch):
    from ouroboros.usage_accounting import UsageScope, usage_scope

    root, _client = composer
    cognitive = {"schema": 2, "model": THERE, "source_role": "main", "follows_role": "main",
                 "use_local_model": False, "effort": "high", "chosen_by": "inherited",
                 "credential_profile_id": "", "processing_preference": ""}
    actor = {"selected_subagent_id": "spruce", "route": {"kind": "agent_session", "engine": ENGINE}}
    waiter = types.SimpleNamespace(task={"configured_subagent": actor, "parent_cognitive_route": cognitive})
    role = "subagent:spruce"
    _write(_settings(THERE))
    assert not _admitted(THERE, role, waiter=waiter)
    _write(_settings(THERE, grants=[_grant("main")]))
    assert _admitted(THERE, role, waiter=waiter)
    assert not _admitted(CIRRUS, role, waiter=waiter)
    assert not _admitted(THERE, "light")
    assert not _admitted(THERE, role, waiter=waiter, in_check=True)
    cognitive.update(follows_role="", source_role="lead", chosen_by="parent_switch")
    with usage_scope(UsageScope(task_id="nanny-task", root_task_id="room-task", drive_root=root)):
        monkeypatch.setattr(recipients, "_room_now", lambda *_a, **_kw: {})
        assert not _admitted(THERE, role, waiter=waiter)
        monkeypatch.setattr(recipients, "_room_now", lambda *_a, **_kw: {recipients.ROOM_KEY: [_who()]})
        assert _admitted(THERE, role, waiter=waiter)
    selected = {"schema": 1, "selected_subagent_id": "birch", "config_fingerprint": "fixture",
                "route": {"kind": "api_model", "target_id": THERE},
                "placement": {"engine": ENGINE, "by": "agent"}}
    cognitive.update(chosen_by="delegator", selected_supervisor_snapshot=selected, source_role="subagent:birch")
    _write(_settings(THERE))
    assert _admitted(THERE, "subagent:birch", waiter=waiter)
    assert not _admitted(THERE, role, waiter=waiter)


def test_a_wait_switch_for_a_catalog_role_confirms_its_new_recipient(composer):
    root, _client = composer
    role = "subagent:spruce"
    with pytest.raises(recipients.RecipientsUnconfirmed) as refused:
        recipients.judge_work_switch(role, CIRRUS, False, root=root, task_id="chat-task")
    with recipients.owner_answer(recipients.normalize_answer({"fingerprint": refused.value.view["fingerprint"]})):
        found = recipients.judge_work_switch(role, CIRRUS, False, root=root, task_id="chat-task")
    waiter = types.SimpleNamespace(recipients={role: found}, overrides={role: {"model": CIRRUS}})
    assert _admitted(CIRRUS, role, waiter=waiter)
    assert not _admitted(THERE, role, waiter=waiter)
    assert not _admitted(CIRRUS, role, waiter=waiter, in_check=True)


@pytest.mark.parametrize("project_id", ["", "garden"], ids=["main", "project"])
def test_a_ruled_lead_lends_only_its_frozen_recipient_to_an_inheriting_nanny(composer, project_id):
    from ouroboros import route_choice, route_rules, routing_policy
    from ouroboros.supervisor_route import capture_cognitive_route
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    root, _client = composer
    settings = _ruled_settings()
    _write(settings)
    lead = {"source": "rules", "model": THERE, "use_local": False}
    approval = routing_policy.lead_approval(lead, settings=settings)
    assert approval
    parent = {"lead": lead, route_rules.APPROVAL_KEY: approval}
    write_task_result(root, "parent", "running", project_id=project_id, metadata=parent)
    if project_id:
        _bind(root, {"parent": project_id})
    actor = {"selected_subagent_id": "spruce", "route": {"kind": "agent_session", "engine": OTHER}}
    ctx = types.SimpleNamespace(task_metadata=parent, active_model=MEADOW, active_use_local=False,
        task_model_override=THERE, task_route_source="rules",
        primary_route={"model": THERE, "use_local": False, "role": "lead"},
        route_choice=route_choice.explicit("fallback"), context_fit_plan=types.SimpleNamespace(model_role="fallback:0"))
    cognitive = capture_cognitive_route(ctx, actor, settings)
    assert (cognitive["model"], cognitive["source_role"], cognitive[route_rules.APPROVAL_KEY]) == (THERE, "lead", approval)
    write_task_result(root, "nanny", "running", root_task_id="parent", parent_task_id="parent",
                      configured_subagent=actor, parent_cognitive_route=cognitive)
    # Reopen from storage with no in-process rule dispatch or waiting consent.
    waiter = types.SimpleNamespace(task=load_task_result(root, "nanny", strict=True))
    role = "subagent:spruce"
    with usage_scope(UsageScope(task_id="nanny", root_task_id="parent", drive_root=root)):
        assert _admitted(THERE, role, waiter=waiter)
        assert not _admitted(THERE, role, waiter=waiter, media=True)  # an inherited approval carries no original either
        assert not _admitted(THERE_TOO, role, waiter=waiter)  # same source/store does not supply another model
        assert not _admitted(MEADOW, role, waiter=waiter)  # the leaf's engine trust is not cognition consent
        assert not _admitted(THERE, role, waiter=waiter, in_check=True)
        _write(_ruled_settings(store=STORE_AGAIN))
        with pytest.raises(ClaudexorUnavailable) as refused:
            recipients.admit_send(_Receiver(store=STORE_AGAIN), _target(THERE), role, waiter=waiter)
        assert refused.value.code == recipients.SEND_REFUSAL


@pytest.mark.parametrize("launch", [False, True], ids=["whole-maps", "launch-maps"])
def test_main_move_leaves_followers_old_account_and_window_on_the_old_engine(composer, monkeypatch, launch):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, model_role_option
    from ouroboros.settings_launch_inputs import role_map_layer_key

    _root, client = composer
    maps = {MODEL_ACCOUNTS_KEY: json.dumps({"light": "mac-light", "safety": "mac-safety"}),
            MODEL_CONTEXT_WINDOWS_KEY: json.dumps({"light": 8192, "consciousness": 16384, "vision": 32000})}
    if launch:
        for key, value in maps.items():
            monkeypatch.setenv(key, value)
    _write(_settings(**({} if launch else maps)))
    view = _main(client, answer={"preview": True}).json()["recipients"]
    assert "Light: account and manual window" in view["options_note"]
    kept = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    saved = _disk()
    assert model_role_option(MODEL_ACCOUNTS_KEY, "light", settings=saved, model=THERE) == ""
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "light", settings=saved, model=THERE) == 0
    assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "consciousness", settings=saved, model=THERE) == 0
    assert model_role_option(MODEL_ACCOUNTS_KEY, "safety", settings=saved, model=HERE) == "mac-safety"
    if launch:
        assert all(saved[role_map_layer_key(key)] is True for key in maps)
        monkeypatch.setenv(MODEL_CONTEXT_WINDOWS_KEY, '{"light":10000,"consciousness":17000,"vision":96000}')
        served = config.load_settings()
        assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "vision", settings=served) == 96000
        assert model_role_option(MODEL_CONTEXT_WINDOWS_KEY, "safety", settings=served) == 8192
        assert all(model_role_option(MODEL_CONTEXT_WINDOWS_KEY, role, settings=served) == 0
                   for role in ("light", "consciousness"))


API_MAIN, API_SPARE = "openai::fixture-main", "openai::fixture-spare"
CLAUDE, CODEX = "claudexor::claude=fixture-opus", "claudexor::codex=fixture-gpt"


@pytest.mark.parametrize("managed", ["", "organization"])
def test_main_move_clears_light_without_saving_the_managed_checkers_options(isolated_runtime, monkeypatch, managed):  # noqa: F811
    from ouroboros import deployment_policy
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY as accounts, MODEL_CONTEXT_WINDOWS_KEY as windows

    _write(_settings(CODEX, **{accounts: {"light": "old", "safety": "personal"},
                               windows: {"light": 8192, "safety": 32000}}))
    policy = deployment_policy.parse_policy(json.dumps({
        "version": 1, "safety": {"checker": {"model": CODEX, "account": managed}},
    }).encode())
    with monkeypatch.context() as scoped:
        scoped.setattr(deployment_policy, "current", lambda: policy)
        _change(authority=True, OUROBOROS_MODEL=CLAUDE)
        assert json.loads(config.load_settings()[accounts]).get("safety", "") == managed
    for view in (_disk(), config.load_settings()):
        assert json.loads(view[accounts]) == {"safety": "personal"}
        assert json.loads(view[windows]) == {"safety": 32000}


@pytest.mark.parametrize("launch", [False, True], ids=["whole-maps", "launch-maps"])
def test_a_dormant_api_account_never_becomes_a_claude_pin(isolated_runtime, monkeypatch, launch):  # noqa: F811
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option, normalize_model_role_options
    from ouroboros.llm_attempt import ConnectionUnavailable

    following = ("main", "light", "safety", "consciousness")
    accounts = json.dumps({**dict.fromkeys(following, "old-codex"), "vision": "own-route", "fallback": ["", "old-codex"]})
    if launch:
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, accounts)
    _write(_settings(API_MAIN, OUROBOROS_MODEL_FALLBACKS=API_SPARE, **({} if launch else {MODEL_ACCOUNTS_KEY: accounts})))
    with pytest.raises(ConnectionUnavailable) as refused:
        model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=config.load_settings(), model=CLAUDE)
    assert refused.value.reason == "account_pinned_on_another_source"

    _change(authority=True, OUROBOROS_MODEL=CLAUDE, OUROBOROS_MODEL_FALLBACKS=f"{API_SPARE},{CLAUDE}")

    served = config.load_settings()
    assert {role: model_role_option(MODEL_ACCOUNTS_KEY, role, settings=served, model=CLAUDE)
            for role in following} == dict.fromkeys(following, "")
    saved, _ = normalize_model_role_options(MODEL_ACCOUNTS_KEY, served[MODEL_ACCOUNTS_KEY])
    assert saved["vision"] == "own-route"  # its own route never moved
    assert not any(saved.get("fallback", []))  # the new Claude position takes no dormant account either


@pytest.mark.parametrize("move", [CODEX, f"{CLAUDE}|chosen", f"{CLAUDE}|scoped"],
                         ids=["legacy-codex-keeps", "same-write-choice", "scoped-choice"])
def test_an_api_account_follows_only_to_codex_or_when_chosen_again(isolated_runtime, move):  # noqa: F811
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    _write(_settings(API_MAIN, **{MODEL_ACCOUNTS_KEY: json.dumps({"main": "kept", "light": "kept"})}))
    target, _, chosen = move.partition("|")
    again = {"main": "kept"} if chosen == "scoped" else {"main": "kept", "light": "kept"}  # a whole map is all of it
    fields = {"OUROBOROS_MODEL": target, **({MODEL_ACCOUNTS_KEY: json.dumps(again)} if chosen else {})}
    _owner_update_settings(fields_on_saved_document(fields), allow_safety_lowering=True,
                           role_options="main" if chosen == "scoped" else "")

    served = config.load_settings()
    assert model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=served, model=target) == "kept"
    assert model_role_option(MODEL_ACCOUNTS_KEY, "light", settings=served, model=target) == (
        "" if chosen == "scoped" else "kept")


def test_a_dormant_account_never_becomes_a_server_engines_pin():
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, normalize_model_role_options

    before = {"OUROBOROS_MODEL": API_MAIN, MODEL_ACCOUNTS_KEY: '{"main": "mac-account"}'}
    prepared = {**before, "OUROBOROS_MODEL": "claudexor@orchard::codex=fixture-gpt"}
    note = recipients._clear_rebound_options(prepared, before, prepared, set(), {})
    assert "Main: account" in note
    assert "main" not in normalize_model_role_options(MODEL_ACCOUNTS_KEY, prepared[MODEL_ACCOUNTS_KEY])[0]


@pytest.mark.parametrize("configured", [False, True], ids=["legacy", "configured"])
def test_main_moves_only_with_the_answer_to_that_exact_preview_and_keeping_the_checker_changes_nothing_of_it(composer, configured):
    from ouroboros import safety_config

    _root, client = composer
    if configured:
        _write({**_disk(), "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"})
    else:  # a document from before the levels were saved: the fixture's creating write saved both, so drop them
        _write({key: value for key, value in _disk().items() if key not in safety_config.SUPERVISOR_AXES})
    before = _disk()
    assert ("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE" in before) == configured
    before_bytes = config.SETTINGS_PATH.read_bytes()
    refused = _main(client)
    assert refused.status_code == 409 and refused.json()["code"] == recipients.UNCONFIRMED
    assert refused.json()["saved"] is False and config.SETTINGS_PATH.read_bytes() == before_bytes
    shown = _main(client, answer={"preview": True})
    assert shown.status_code == 409 and shown.json()["code"] == "remote_recipient_preview"
    assert shown.json()["saved"] is False and config.SETTINGS_PATH.read_bytes() == before_bytes
    view = shown.json()["recipients"]
    assert view == refused.json()["recipients"] and _scopes(view) == {"main", *FOLLOWERS}
    assert view["checker"]["keep"] is True and view["checker"]["send"] is True, "Settings can carry either answer"
    kept = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    disk = _disk()
    assert disk["OUROBOROS_MODEL"] == THERE and disk["OUROBOROS_MODEL_SAFETY"] == HERE
    assert safety_config.safety_configuration(disk)[:3] == safety_config.safety_configuration(before)[:3]
    assert sorted(grant["scope"] for grant in _record()) == ["consciousness", "light", "main"]
    assert all({k: grant[k] for k in recipients.IDENTITY} == _who() for grant in _record())
    assert _admitted(THERE, "main") and _admitted(THERE, "light") and not _admitted(THERE, "vision")
    assert not _admitted(THERE, "safety", in_check=True), "Safety's checks were not sent there"
    assert not _admitted(CIRRUS, "main"), "another provider on the same engine and store is another recipient"
    assert not _admitted(MEADOW, "main"), "another engine received nothing"


def _bind_main_fast(client):
    from ouroboros import provider_connections as pc
    from ouroboros.gateway.owner_settings import setting_tokens
    from ouroboros.model_slots import FAST_BIND_PREFIX, MODEL_ROLE_OPTION_KEYS, MODEL_PROCESSING_PREFERENCES_KEY as tiers

    guards = setting_tokens(_disk(), ["OUROBOROS_MODEL", "USE_LOCAL_MAIN", *MODEL_ROLE_OPTION_KEYS])
    bound = client.post("/api/owner/safety-model", json={
        "settings": {tiers: {"main": "fast"}}, "role_options": "main", "role_fast": "main",
        "fast_bind_id": "c" * 32, "if_unchanged": guards})
    assert bound.status_code == 200, bound.text
    proof = pc.recorded_role_fast(pc.settings_snapshot())["main"]
    assert proof[0] == FAST_BIND_PREFIX + "c" * 32
    return proof


@pytest.mark.parametrize("row,confirmed,expected", [
    ("main", "main", "fast"), ("main", "", ""), ("light", "light", "fast"),
    ("light", "main", ""), ("safety", "main", ""), ("safety", "safety", "fast"),
])
def test_keep_carries_only_the_fast_the_checker_was_using(composer, row, confirmed, expected):
    from ouroboros import provider_connections as pc
    from ouroboros.model_slots import FAST_BIND_PREFIX, MODEL_PROCESSING_PREFERENCES_KEY as tiers, send_processing_options
    from tests._task_settings_helpers import save_role_choices

    _, client = composer
    _write(_settings(**{tiers: {"main": "fast", row: "fast"}}))
    if row == confirmed == "main":
        _bind_main_fast(client)
    else:
        save_role_choices({confirmed: (HERE, False)} if confirmed else {})
    assert send_processing_options({}, HERE, False, "safety")["processing_preference"] == expected
    view = _main(client, answer={"preview": True}).json()["recipients"]
    kept = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    assert _disk()["OUROBOROS_MODEL_SAFETY"] == HERE
    assert json.loads(_disk()[tiers])["safety"] is None
    assert json.loads(config.load_settings()[tiers])["safety"] == "fast"
    proof = pc.recorded_role_fast(pc.settings_snapshot()).get("safety")
    assert bool(proof) == bool(expected)
    assert not proof or not proof[0].startswith(FAST_BIND_PREFIX)  # Main's undo cannot clear Safety's new row
    assert send_processing_options({}, HERE, False, "safety")["processing_preference"] == expected
    assert not send_processing_options({}, THERE, False, "main")["processing_preference"]
    assert not _admitted(THERE, "safety", in_check=True)


def test_keep_leaves_undo_at_main_when_only_light_moves(composer):
    from ouroboros import provider_connections as pc
    from ouroboros.gateway.owner_settings import setting_tokens
    from ouroboros.model_slots import (
        FAST_BIND_PREFIX, MODEL_PROCESSING_PREFERENCES_KEY as tiers, MODEL_ROLE_OPTION_KEYS, send_processing_options,
    )

    _, client = composer
    url = "/api/owner/safety-model"
    # Light can reach the server only by following Main. Only local subscriptions can carry Undo,
    # so Vision holds the unchanged binding on the same payer as Light.
    _write(_settings(THERE, grants=[_grant("main"), _grant("consciousness")],
                     OUROBOROS_MODEL_LIGHT=HERE, OUROBOROS_MODEL_VISION=HERE,
                     **{tiers: {"light": "fast", "vision": "fast"}}))
    light_keys = ["OUROBOROS_MODEL_LIGHT", "USE_LOCAL_LIGHT"]
    for role, ident, keys in (("light", "c" * 32, light_keys), ("vision", "d" * 32, ["OUROBOROS_MODEL_VISION"])):
        guards = setting_tokens(_disk(), [*keys, *MODEL_ROLE_OPTION_KEYS])
        bound = client.post(url, json={
            "settings": {tiers: {role: "fast"}}, "role_options": role, "role_fast": role,
            "fast_bind_id": ident, "if_unchanged": guards})
        assert bound.status_code == 200, bound.text
    original = pc.recorded_role_fast(pc.settings_snapshot())
    assert original["light"][0] == FAST_BIND_PREFIX + "c" * 32
    assert original["vision"][0] == FAST_BIND_PREFIX + "d" * 32
    assert "safety" not in original
    assert send_processing_options({}, HERE, False, "safety")["processing_preference"] == "fast"

    guards = setting_tokens(_disk(), [*light_keys, "OUROBOROS_MODEL", "USE_LOCAL_MAIN", *MODEL_ROLE_OPTION_KEYS])
    change = {"settings": {"OUROBOROS_MODEL_LIGHT": "", "USE_LOCAL_LIGHT": False}, "if_unchanged": guards}
    shown = client.post(url, json={**change, recipients.CONFIRMATION_FIELD: {"preview": True}})
    assert shown.status_code == 409, shown.text
    preview = shown.json()
    assert preview["code"] == "remote_recipient_preview" and preview["saved"] is False, preview
    view = preview["recipients"]
    assert _scopes(view) == {"light", "safety"}
    assert view["checker"]["previous"]["follows"] == "light" and view["checker"]["keep"] is True
    answer = {"fingerprint": view["fingerprint"], "checker": "keep"}
    kept = client.post(url, json={**change, recipients.CONFIRMATION_FIELD: answer})
    assert kept.status_code == 200, kept.text
    assert kept.json()["ok"] is True
    disk = _disk()
    assert disk["OUROBOROS_MODEL"] == THERE and following_route("light", read=disk.get) == (THERE, False)
    assert disk["OUROBOROS_MODEL_SAFETY"] == HERE
    proofs = pc.recorded_role_fast(pc.settings_snapshot())
    assert proofs["vision"] == original["vision"] and "light" not in proofs
    assert proofs["safety"][1:] == original["light"][1:]
    assert not proofs["safety"][0].startswith(FAST_BIND_PREFIX)
    assert send_processing_options({}, HERE, False, "safety")["processing_preference"] == "fast"
    assert not send_processing_options({}, THERE, False, "light")["processing_preference"]


def test_keep_retains_the_checkers_api_revision_until_key_rotation(composer):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, send_processing_options
    from tests._task_settings_helpers import save_role_choices

    _, client = composer
    model = "openai::checker"
    _write(_settings(model, OPENAI_API_KEY="fixture-old", **{tiers: {"main": "fast"}}))
    save_role_choices({"main": (model, False)})
    before = send_processing_options({}, model, False, "safety")
    assert before["processing_preference"] == "fast" and before["processing_connection"][0].startswith("api:openai#")
    view = _main(client, answer={"preview": True}).json()["recipients"]
    kept = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    assert send_processing_options({}, model, False, "safety") == before
    _change(OPENAI_API_KEY="fixture-replaced")
    assert not send_processing_options({}, model, False, "safety")["processing_preference"]


@pytest.mark.parametrize("row", ["main", "light", "safety", "vision"])
def test_keep_pins_the_inherited_choice_beside_a_retained_tier(composer, row):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY as legacy, send_processing_options
    from ouroboros.settings_launch_inputs import role_map_layer_key
    from tests._task_settings_helpers import save_role_choices

    _, client = composer
    document = _settings(**{tiers: {row: "fast"}, role_map_layer_key(tiers): True, legacy: "fast"})
    if row == "vision":
        document["OUROBOROS_MODEL_VISION"] = HERE
    _write(document)
    save_role_choices({row: (HERE, False)})
    # A confirmed sibling on the same payer cannot turn the common tier's fill into a choice.
    expected = "" if row == "vision" else "fast"
    assert send_processing_options({}, HERE, False, "safety")["processing_preference"] == expected
    view = _main(client, answer={"preview": True}).json()["recipients"]
    kept = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    assert send_processing_options({}, HERE, False, "safety")["processing_preference"] == expected
    saved = config.role_tier_document(_disk())
    assert saved[legacy] == "fast" and saved[role_map_layer_key(tiers)] is True
    assert json.loads(saved[tiers]).get("safety", "") == expected


def test_keep_cannot_renew_a_launch_choice_from_another_role(composer, monkeypatch):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY as legacy, send_processing_options

    _, client = composer
    monkeypatch.setenv(tiers, '{"light":"fast"}')
    _write(_settings(**{legacy: "fast"}))
    view = _main(client, answer={"preview": True}).json()["recipients"]
    kept = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    assert send_processing_options({}, HERE, False, "safety")["processing_preference"] == "fast"
    monkeypatch.setenv(tiers, '{"main":"fast"}')
    assert not send_processing_options({}, HERE, False, "safety")["processing_preference"]


@pytest.mark.parametrize("keep", [False, True])
def test_the_checker_preview_offers_keep_only_when_the_retained_tier_preserves_it(composer, monkeypatch, keep):
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers, PROCESSING_PREFERENCE_KEY as legacy

    _root, client = composer
    monkeypatch.setenv(tiers, json.dumps({"main": "standard", **({"safety": "standard"} if keep else {})}))
    _write(_settings(**{legacy: "fast"}))
    before = _disk()
    shown = _main(client, answer={"preview": True})
    assert shown.status_code == 409 and _disk() == before
    view = shown.json()["recipients"]
    assert view["checker"]["keep"] is keep and view["checker"]["send"] is True
    if not keep:
        assert "processing tier" in view["checker"]["keep_reason"]
        refused = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
        assert refused.status_code == 409 and refused.json()["recipients"] == view and _disk() == before
    done = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "keep" if keep else "send"})
    assert done.status_code == 200, done.text
    assert following_route("safety", read=_disk().get) == (HERE if keep else THERE, False)
    assert config.role_tier_document(_disk())[legacy] == "fast" and tiers not in _disk()
    assert _admitted(THERE, "safety", in_check=True) is not keep


def _audited(root, action):
    path = root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == "owner_api_action" and row.get("action") == action]


def test_main_role_send_is_saved_by_safetys_own_owner_operation_and_nothing_else_gets_it(composer):
    root, client = composer
    view = _main(client, answer={"preview": True}).json()["recipients"]
    sent = _main(client, answer={"fingerprint": view["fingerprint"], "checker": "send"})
    assert sent.status_code == 200, sent.text
    assert sent.json()["ok"] is True
    disk = _disk()
    # The blank slot is a disk-authored default, not a saved choice: absent or empty, the checks follow Main.
    assert disk["OUROBOROS_MODEL"] == THERE and not disk.get("OUROBOROS_MODEL_SAFETY")
    assert following_route("safety", read=disk.get) == (THERE, False), "Safety follows Main there"
    assert sorted(grant["scope"] for grant in _record()) == ["consciousness", "light", "main", "safety"]
    assert _audited(root, "safety_model") and not _audited(root, "chat_model"), "Only Settings moved the role"
    assert _admitted(THERE, "safety", in_check=True) and not _admitted(MEADOW, "safety", in_check=True)
    # An ordinary settings writer never gets Safety's authority from an answer: its preview offers no "send".
    _write(_settings())
    with pytest.raises(recipients.RecipientsUnconfirmed) as asked:
        _change(OUROBOROS_MODEL=THERE)
    plain = asked.value.view
    assert plain["checker"]["send"] is False
    before = _disk()
    with pytest.raises(recipients.RecipientsUnconfirmed):
        _change({"fingerprint": plain["fingerprint"], "checker": "send"}, OUROBOROS_MODEL=THERE)
    assert _disk() == before


@pytest.mark.parametrize("own", ["", "fixture-dormant"])
def test_keep_preserves_a_local_checkers_own_options_not_an_unused_main_account(composer, own):
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, normalize_model_role_options
    from ouroboros.safety_config import safety_configuration, safety_configuration_requires_owner

    accounts = {"main": "fixture-a", **({"safety": own} if own else {})}
    before = _settings(**{"OUROBOROS_MODEL_LIGHT": "", "USE_LOCAL_LIGHT": True, MODEL_ACCOUNTS_KEY: accounts})
    changed = {**before, MODEL_ACCOUNTS_KEY: {**accounts, "main": "fixture-b"}}
    assert not safety_configuration_requires_owner(before, changed), "the local checker uses neither Main account"
    assert recipients._keep_checker(changed, before, set(), stored=before)
    saved, _ = normalize_model_role_options(MODEL_ACCOUNTS_KEY, changed[MODEL_ACCOUNTS_KEY])
    assert saved == {**accounts, "main": "fixture-b"}
    assert safety_configuration(changed)[:3] == safety_configuration(before)[:3]


def test_keeping_a_confirmed_server_checker_keeps_its_own_route_and_options(composer):
    from ouroboros import safety_config

    _root, client = composer
    _write(_settings(THERE, grants=[_grant(scope) for scope in ("main", *FOLLOWERS)]))
    before = _disk()
    view = _main(client, model=MEADOW, answer={"preview": True}).json()["recipients"]
    assert view["checker"]["previous"]["model"] == THERE and view["checker"]["keep"] is True
    kept = _main(client, model=MEADOW, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    disk = _disk()
    assert disk["OUROBOROS_MODEL"] == MEADOW and disk["OUROBOROS_MODEL_SAFETY"] == THERE
    assert safety_config.safety_configuration(disk)[:3] == safety_config.safety_configuration(before)[:3]
    assert _admitted(THERE, "safety", in_check=True), "its checks stay with the recipient they were confirmed for"
    assert not _admitted(MEADOW, "safety", in_check=True) and _admitted(MEADOW, "main")


def test_a_server_checker_that_cannot_stay_says_why_and_a_new_confirmation_stays_open(composer):
    _root, client = composer
    unconfirmed = _settings(THERE, grants=[_grant("main")])
    _write(unconfirmed)
    view = _main(client, model=MEADOW, answer={"preview": True}).json()["recipients"]
    assert view["checker"]["keep"] is False and "never confirmed" in view["checker"]["keep_reason"]
    before = _disk()
    kept = _main(client, model=MEADOW, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 409 and _disk() == before
    sent = _main(client, model=MEADOW, answer={"fingerprint": view["fingerprint"], "checker": "send"})
    assert sent.status_code == 200, sent.text
    disk = _disk()
    assert not disk.get("OUROBOROS_MODEL_SAFETY") and following_route("safety", read=disk.get) == (MEADOW, False)
    assert _admitted(MEADOW, "safety", in_check=True)
    gone = recipients.preview(_settings(THERE, trust=None, grants=[_grant("safety")]),
                              _settings(MEADOW, trust=None, grants=[_grant("safety")]))
    assert "takes no new work" in gone["checker"]["keep_reason"]


def test_an_answer_to_a_composition_that_needs_none_now_is_refused_and_writes_nothing(composer):
    _root, client = composer
    _write(_settings(OUROBOROS_MODEL_LIGHT="openai::light-small"))  # Safety follows Light's own model: it stays
    shown = _main(client, answer={"preview": True}).json()["recipients"]
    assert _scopes(shown) == {"main", "consciousness"}
    _write({**_disk(), recipients.SCOPES_KEY: json.dumps([_grant("main"), _grant("consciousness")])})  # meanwhile
    before = _disk()
    stale = _main(client, answer={"fingerprint": shown["fingerprint"], "checker": "keep"})
    assert stale.status_code == 409 and stale.json()["code"] == recipients.UNCONFIRMED and _disk() == before
    assert stale.json()["recipients"] == {"needed": False, "recipients": [], "fingerprint": ""}
    assert _main(client).status_code == 200, "the owner's next choice needs no answer"


def test_a_door_that_may_move_the_checker_sends_the_checks_there_only_with_that_answer(composer):
    _root, _client = composer
    with pytest.raises(recipients.RecipientsUnconfirmed) as asked:
        _change(authority=True, OUROBOROS_MODEL=THERE)
    view = asked.value.view
    assert view["checker"]["send"] is True and view["checker"]["keep"] is True
    _change({"fingerprint": view["fingerprint"], "checker": "send"}, authority=True, OUROBOROS_MODEL=THERE)
    disk = _disk()
    assert not disk.get("OUROBOROS_MODEL_SAFETY") and following_route("safety", read=disk.get) == (THERE, False)
    assert _admitted(THERE, "safety", in_check=True)
    assert _admitted(THERE, "main") and not _admitted(THERE, "fallback:0"), "no purpose borrows Main's consent"


def test_a_composition_changed_between_the_preview_and_the_save_is_shown_again_never_written(composer):
    _root, client = composer
    shown = _main(client, answer={"preview": True}).json()["recipients"]
    _change(OUROBOROS_MODEL_CONSCIOUSNESS="openai::deep-small")  # another device, meanwhile
    before = _disk()
    again = _main(client, answer={"fingerprint": shown["fingerprint"], "checker": "keep"})
    assert again.status_code == 409 and again.json()["code"] == recipients.UNCONFIRMED and _disk() == before
    assert _scopes(again.json()["recipients"]) == {"main", "light", "safety"}
    assert again.json()["recipients"]["fingerprint"] != shown["fingerprint"]


@pytest.mark.parametrize("scope", ["safety", "work_safety"])
def test_a_choice_of_a_checker_names_the_words_from_elsewhere_and_refuses_an_answer_to_other_words(composer, monkeypatch, scope):
    """The two ways Safety reaches a server engine: following Main there, and one waiting work's switch. The preview says
    a check can be shown words from another conversation; a yes given to a text without that sentence saves nothing."""
    root, client = composer

    def ask(shown=None):
        answer = shown and {"fingerprint": shown["fingerprint"], **({"checker": "send"} if "checker" in shown else {})}
        if scope == "safety":
            reply = _main(client, answer=answer)
            return reply.status_code, reply.json().get("recipients")
        try:
            with recipients.owner_answer(recipients.normalize_answer(answer)):
                recipients.judge_work_switch("safety", THERE, False, root=root, task_id="waiting-task")
        except recipients.RecipientsUnconfirmed as asked:
            return 409, asked.view
        return 200, None

    with monkeypatch.context() as earlier:
        earlier.setitem(recipients.SCOPES, scope, recipients.SCOPES[scope].removesuffix(recipients._SHOWN_WORDS))
        _status, short = ask()
    before = _disk()
    status, view = ask(short)
    assert status == 409 and _disk() == before and view["fingerprint"] != short["fingerprint"]
    [send] = [send for found in view["recipients"] for send in found["sends"] if send["scope"] == scope]
    for named in ("the messages that led to it", "from another conversation", "a private one included",
                  "with what you wrote in that chat after it and how it was changed"):
        assert named in send["carries"], named
    assert ask(view)[0] == 200


def test_a_role_returning_to_follow_main_is_judged_as_the_write_lands(composer):
    _root, _client = composer
    _write(_settings(THERE, grants=[_grant(scope) for scope in ("main", *FOLLOWERS)]))
    before = _disk()
    with pytest.raises(recipients.RecipientsUnconfirmed) as asked:
        _change(unset=["OUROBOROS_MODEL_VISION"])  # Settings' reset: Vision follows Main there from now on
    assert _scopes(asked.value.view) == {"vision"} and _disk() == before
    _change({"fingerprint": asked.value.view["fingerprint"]}, unset=["OUROBOROS_MODEL_VISION"])
    assert "OUROBOROS_MODEL_VISION" not in _disk() and _admitted(THERE, "vision")


def test_what_already_routes_there_unconsented_is_confirmed_at_its_engine_and_nothing_else_is_written(composer):
    _root, _client = composer
    _write(_settings(THERE))  # trusted before consents existed: Main and its followers route there, none consented
    _change(OUROBOROS_MODEL_VISION="openai::eye-large")  # unrelated: saved, nothing asked
    assert _disk()["OUROBOROS_MODEL_VISION"] == "openai::eye-large" and not _admitted(THERE, "main")
    with pytest.raises(recipients.RecipientPreview) as shown:
        _change({"preview": True, "engine": ENGINE})
    view = shown.value.view
    assert _scopes(view) == {"main", *FOLLOWERS} and view["checker"]["send"] is True, "confirming moves no checker"
    assert view["checker"]["keep"] is False and "never confirmed" in view["checker"]["keep_reason"]
    before = {key: value for key, value in _disk().items() if key != recipients.SCOPES_KEY}
    _change({"fingerprint": view["fingerprint"], "checker": "send", "engine": ENGINE})
    assert {key: value for key, value in _disk().items() if key != recipients.SCOPES_KEY} == before
    assert _admitted(THERE, "main") and _admitted(THERE, "safety", in_check=True)


def test_a_settings_request_never_authors_the_record(composer):
    _root, _client = composer
    _change(**{recipients.SCOPES_KEY: json.dumps([_grant("main")])})
    assert recipients.SCOPES_KEY not in _disk(), "only an answered preview writes it"


def test_a_room_consent_lands_with_its_choice_and_covers_no_other_room_and_no_role(composer):
    root, client = composer
    body = {"project_id": "garden", "kind": "model", "model": THERE, "use_local": False}
    settings_before = _disk()
    refused = client.post("/api/owner/chat-model", json=body)
    assert refused.status_code == 409 and refused.json()["code"] == recipients.UNCONFIRMED
    room = _room(root, "garden")
    assert room["model_choice"] == FIRST and recipients.ROOM_KEY not in room, "nothing was saved: the room keeps its model"
    view = refused.json()["recipients"]
    assert _scopes(view) == {"Garden Room"} and "checker" not in view
    stale = client.post("/api/owner/chat-model", json={**body, recipients.CONFIRMATION_FIELD: {"fingerprint": "e" * 32}})
    assert stale.status_code == 409 and _room(root, "garden")["model_choice"] == FIRST
    saved = client.post("/api/owner/chat-model", json={**body, recipients.CONFIRMATION_FIELD: {
        "fingerprint": view["fingerprint"]}})
    assert saved.status_code == 200, saved.text
    room = _room(root, "garden")
    assert room["model_choice"]["model"] == THERE and room[recipients.ROOM_KEY] == [_who()]
    assert _disk() == settings_before, "a room's consent is its own row's, never a settings scope"
    second = client.post("/api/owner/chat-model", json={**body, "project_id": "atlas"})
    assert second.status_code == 409 and _scopes(second.json()["recipients"]) == {"Atlas Room"}
    assert following_route("safety", read=_disk().get) == (HERE, False) and not _admitted(THERE, "main")


def test_room_switches_keep_each_confirmed_recipient(composer):
    root, client = composer
    url = "/api/owner/chat-model"
    for n in range(10):
        body = {"project_id": "garden", "kind": "model", "model": f"claudexor@{ENGINE}::fixture-{n}=sample", "use_local": False}
        shown = client.post(url, json=body)
        assert shown.status_code == 409 and shown.json()["code"] == recipients.UNCONFIRMED
        answer = {"fingerprint": shown.json()["recipients"]["fingerprint"]}
        saved = client.post(url, json={**body, recipients.CONFIRMATION_FIELD: answer})
        assert saved.status_code == 200, saved.text
    first = {**body, "model": f"claudexor@{ENGINE}::fixture-0=sample"}
    assert client.post(url, json=first).status_code == 200
    grants = _room(root, "garden")[recipients.ROOM_KEY]
    assert [grant["source"] for grant in grants] == [f"fixture-{n}" for n in range(10)]
    assert client.post(url, json={**first, "project_id": "atlas"}).status_code == 409
    assert recipients.ROOM_KEY not in _room(root, "atlas")


def test_a_request_in_chat_writes_through_the_same_judgements_and_confirms_nothing(composer):
    from ouroboros.composer_cognition import update_project_model_choice
    from ouroboros.gateway.owner_effort import _write_main_route

    root, _client = composer
    before = _disk()
    with pytest.raises(recipients.RecipientsUnconfirmed):
        _write_main_route(None, {"kind": "model", "model": THERE, "use_local": False},
                          origin={"surface": "tool", "actor": "ouroboros", "actor_task_id": "t1"})
    with pytest.raises(recipients.RecipientsUnconfirmed):
        update_project_model_choice(root, "atlas", {"kind": "model", "model": THERE, "use_local": False})
    assert _disk() == before and _room(root, "atlas")["model_choice"] == FIRST
    refusal = recipients.work_choice_refusal(root, "chat-task", THERE, False)
    assert "cannot confirm" in refusal
    assert recipients.work_choice_refusal(root, "chat-task", HERE, False) == ""


def test_a_cited_switch_does_not_count_the_card_it_would_replace(composer):
    from ouroboros.task_results import write_task_result
    root, _client = composer
    lead = {"source": "owner", "model": THERE, "use_local": False, "recipient": {**_who(), "purpose": "work"}}
    write_task_result(root, "chat-task", "running", metadata={"lead": lead})
    assert recipients.work_choice_refusal(root, "chat-task", THERE, False, own=True) == ""
    assert "cannot confirm" in recipients.work_choice_refusal(root, "chat-task", THERE, False)
    _write(_settings(THERE, grants=[_grant("main")]))
    assert recipients.work_choice_refusal(root, "chat-task", THERE, False) == ""


def test_another_model_of_mains_confirmed_provider_asks_only_where_safety_checks_and_keep_moves_nothing(composer):
    from ouroboros import safety_config

    _root, client = composer
    _write(_settings(THERE, grants=[_grant(scope) for scope in ("main", *FOLLOWERS)]))
    before = _disk()
    before_bytes = config.SETTINGS_PATH.read_bytes()
    asked = _main(client, model=THERE_TOO)
    assert asked.status_code == 409 and asked.json()["code"] == recipients.UNCONFIRMED
    assert asked.json()["saved"] is False and config.SETTINGS_PATH.read_bytes() == before_bytes
    view = asked.json()["recipients"]
    assert view["recipients"] == [] and view["needed"] is False, "no new data goes there: no consent is asked"
    checker = view["checker"]
    assert checker["previous"]["model"] == THERE and checker["next"] == {"model": THERE_TOO, "use_local": False}
    assert checker["keep"] is True and checker["send"] is True and len(view["fingerprint"]) == 32
    kept = _main(client, model=THERE_TOO, answer={"fingerprint": view["fingerprint"], "checker": "keep"})
    assert kept.status_code == 200, kept.text
    disk = _disk()
    assert disk["OUROBOROS_MODEL"] == THERE_TOO and disk["OUROBOROS_MODEL_SAFETY"] == THERE
    assert safety_config.safety_configuration(disk)[:3] == safety_config.safety_configuration(before)[:3]
    assert disk[recipients.SCOPES_KEY] == before[recipients.SCOPES_KEY], "no consent added or dropped"


def test_another_model_of_mains_confirmed_provider_moves_its_checks_through_safetys_own_operation(composer):
    root, client = composer
    _write(_settings(THERE, grants=[_grant(scope) for scope in ("main", *FOLLOWERS)]))
    granted = _disk()[recipients.SCOPES_KEY]
    view = _main(client, model=THERE_TOO, answer={"preview": True}).json()["recipients"]
    sent = _main(client, model=THERE_TOO, answer={"fingerprint": view["fingerprint"], "checker": "send"})
    assert sent.status_code == 200, sent.text
    disk = _disk()
    # A blank Safety slot is no saved choice (disk-authored, default ""): blank or absent, it follows Main. Judged here is
    # where the checks now go, not the slot's spelling on disk.
    assert disk["OUROBOROS_MODEL"] == THERE_TOO and not disk.get("OUROBOROS_MODEL_SAFETY")
    assert following_route("safety", read=disk.get) == (THERE_TOO, False)
    assert disk[recipients.SCOPES_KEY] == granted, "the earlier record stays whole: nothing added, nothing dropped"
    assert sorted(grant["scope"] for grant in _record()) == ["consciousness", "light", "main", "safety"]
    [operation] = _audited(root, "safety_model")
    assert "OUROBOROS_MODEL" in operation["changed_settings"] and "OUROBOROS_MODEL_SAFETY" not in operation["changed_settings"]
    assert not _audited(root, "chat_model"), "the role changed through Settings alone"
    assert _admitted(THERE_TOO, "safety", in_check=True)


def test_settings_models_main_row_asks_where_safety_checks_through_safetys_own_owner_operation(composer):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import safety_config
    from ouroboros.gateway.safety_settings import api_owner_safety_model

    root, _client = composer
    # An installation already configured: both Safety modes saved explicitly, so the first ordinary reader migrates
    # nothing and the refused change below is judged against the document as written.
    _write(_settings(THERE, grants=[_grant(scope) for scope in ("main", *FOLLOWERS)],
                     OUROBOROS_SAFETY_MODE="full", OUROBOROS_CONSCIOUSNESS_SAFETY_MODE="full"))
    before = _disk()
    app = Starlette(routes=[Route("/api/owner/safety-model", api_owner_safety_model, methods=["POST"])])
    app.state.drive_root = root
    client = TestClient(app)
    body = {"settings": {"OUROBOROS_MODEL": THERE_TOO}}  # Settings › Models, Main row (writer: checker)
    asked = client.post("/api/owner/safety-model", json=body)
    assert asked.status_code == 409 and asked.json()["code"] == recipients.UNCONFIRMED and _disk() == before
    view = asked.json()["recipients"]
    assert view["recipients"] == [] and view["checker"]["next"] == {"model": THERE_TOO, "use_local": False}
    assert view["checker"]["keep"] is True and view["checker"]["send"] is True
    kept = client.post("/api/owner/safety-model", json={**body, recipients.CONFIRMATION_FIELD: {
        "fingerprint": view["fingerprint"], "checker": "keep"}})
    assert kept.status_code == 200, kept.text
    disk = _disk()
    assert disk["OUROBOROS_MODEL"] == THERE_TOO and disk["OUROBOROS_MODEL_SAFETY"] == THERE
    assert safety_config.safety_configuration(disk)[:3] == safety_config.safety_configuration(before)[:3]
    assert disk[recipients.SCOPES_KEY] == before[recipients.SCOPES_KEY]
    assert _admitted(THERE, "safety", in_check=True)


def test_a_kept_server_checker_is_saved_again_as_it_is_and_no_other_slot_or_value_gains_a_server(composer):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.safety_settings import api_owner_safety_model
    from ouroboros.remote_placement import remote_route_error, save_route_error

    root, _client = composer
    kept = _settings(grants=[_grant(scope) for scope in ("main", *FOLLOWERS)], OUROBOROS_MODEL_SAFETY=THERE)
    _write(kept)  # as Keep leaves it: Safety's own slot on the recipient its checks were confirmed for
    assert save_route_error({"OUROBOROS_MODEL_SAFETY": THERE}, kept) == ""
    for body, stored in (({"OUROBOROS_MODEL_SAFETY": THERE_TOO}, kept), ({"OUROBOROS_MODEL_SAFETY": THERE}, None),
                         ({"OUROBOROS_MODEL_LIGHT": THERE}, {**kept, "OUROBOROS_MODEL_LIGHT": THERE})):
        assert "Main or a room only" in remote_route_error(body, stored), body
    app = Starlette(routes=[Route("/api/owner/safety-model", api_owner_safety_model, methods=["POST"])])
    app.state.drive_root = root
    resaved = TestClient(app).post("/api/owner/safety-model", json={"settings": {"OUROBOROS_MODEL_SAFETY": THERE}})
    assert resaved.status_code == 200, resaved.text
    assert _disk()["OUROBOROS_MODEL_SAFETY"] == THERE and _admitted(THERE, "safety", in_check=True)


def test_one_rooms_server_model_moves_no_checker_and_lends_neither_its_checks_nor_another_room_its_consent(
        composer, monkeypatch):
    from ouroboros.usage_accounting import UsageScope, usage_scope

    root, client = composer
    before = _disk()
    body = {"project_id": "garden", "kind": "model", "model": THERE, "use_local": False}
    view = client.post("/api/owner/chat-model", json=body).json()["recipients"]
    assert "checker" not in view and _scopes(view) == {"Garden Room"}
    saved = client.post("/api/owner/chat-model", json={**body, recipients.CONFIRMATION_FIELD: {
        "fingerprint": view["fingerprint"]}})
    assert saved.status_code == 200, saved.text
    assert _disk() == before and following_route("safety", read=_disk().get) == (HERE, False)
    assert recipients.ROOM_KEY not in _room(root, "atlas") and _room(root, "atlas")["model_choice"] == FIRST
    _bind(root, {"in-garden": "garden", "in-atlas": "atlas"})

    def admitted(task_id, **kwargs):
        with usage_scope(UsageScope(drive_root=root, task_id=task_id, root_task_id=task_id, category="task")):
            return _admitted(THERE, "lead", **kwargs)

    assert admitted("in-garden"), "its own work reaches the recipient its room confirmed"
    assert not admitted("in-garden", in_check=True), "a room's consent never carries a Safety check's data"
    assert not admitted("in-atlas"), "the other room confirmed nothing"
    break_bindings(root)  # the bindings cannot be read now: no room is proven
    assert not admitted("in-garden"), "unreadable bindings refuse before anything is sent"
    heal_bindings(root)
    assert admitted("in-garden"), "the same work once they answer"
    monkeypatch.setattr(projects, "project_binding_for_task", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("torn")))
    assert not admitted("in-garden"), "an unreadable registry refuses before anything is sent"


# --- sending: who actually receives, and nothing at all when refused -------------------------------------------------

@pytest.mark.parametrize("scope,role", [("main", "main"), ("vision", "vision")])
def test_media_sharing_extends_and_withdraws_only_its_own_existing_grant(composer, scope, role):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    target, receiver = _target(THERE), _Receiver()
    _write(_settings(THERE, grants=[_grant("main"), _grant("vision")], OUROBOROS_MODEL_VISION=THERE))
    recipients.admit_send(receiver, target, role)  # old text/image grant
    assert recipients.media_refusal(target, role)
    with pytest.raises(ClaudexorUnavailable) as refused:
        recipients.admit_send(receiver, target, role, media=True)
    assert refused.value.code == recipients.MEDIA_REFUSAL
    intent = {"engine": ENGINE, "media_scope": scope}
    for enabling in (True, False, True):
        before = _disk()
        with pytest.raises(recipients.RecipientPreview) as shown:
            _change({"preview": True, **intent})
        assert _disk() == before  # closing the preview leaves the bytes alone
        view = shown.value.view
        assert _scopes(view) == {scope}
        assert view["recipients"][0]["sends"][0]["media"] is enabling
        _change({"fingerprint": view["fingerprint"], **intent})
        assert _admitted(THERE, role) and bool(recipients.media_refusal(target, role)) is not enabling
        assert recipients.media_refusal(target, "vision" if role == "main" else "main")
        if enabling:
            recipients.admit_send(receiver, target, role, media=True)
            with pytest.raises(ClaudexorUnavailable):
                recipients.admit_send(_Receiver(store="different-store"), target, role, media=True)
        _change(OUROBOROS_IMAGE_INPUT_MODE="auto")
        assert bool(recipients.media_refusal(target, role)) is not enabling


def test_a_vision_that_follows_main_has_no_media_permission_to_give(composer):
    """An empty Vision reads images on Main's model and is sent no original (``vision_media.media_route``): a permission
    recorded for it would first speak for a Vision chosen later. Neither the answer to a question asked while Vision had
    its own model nor a new question gives one."""
    intent = {"engine": ENGINE, "media_scope": "vision"}
    own = _settings(THERE, grants=[_grant("main"), _grant("vision")], OUROBOROS_MODEL_VISION=THERE)
    _write(own)
    with pytest.raises(recipients.RecipientPreview) as shown:
        _change({"preview": True, **intent})
    [send] = shown.value.view["recipients"][0]["sends"]
    assert (send["scope"], send["model"], send["media"]) == ("vision", THERE, True)
    empty = {**own, "OUROBOROS_MODEL_VISION": ""}  # emptied in another window: images still go to that same recipient
    _write(empty)
    with pytest.raises(recipients.RecipientsUnconfirmed):
        _change({"fingerprint": shown.value.view["fingerprint"], **intent})
    with pytest.raises(recipients.RecipientPreview) as asked:
        _change({"preview": True, **intent})
    assert asked.value.view == {"needed": False, "recipients": [], "fingerprint": ""} and _disk() == empty


@pytest.mark.parametrize("project_id,scope", [("garden", "room"), ("", "main_chat")])
def test_media_sharing_reuses_the_chat_choice_confirmation(composer, project_id, scope):
    root, client = composer
    url = "/api/owner/chat-model"
    choice = {"kind": "model", "model": THERE, "use_local": False,
              **({"project_id": project_id} if project_id else {"scope": "main_chat"})}
    field = recipients.CONFIRMATION_FIELD
    base = client.post(url, json=choice).json()["recipients"]
    preview = lambda: client.post(url, json={**choice, field: {"preview": True, "media_scope": scope}}).json()["recipients"]
    apply = lambda fingerprint: client.post(url, json={**choice, field: {"fingerprint": fingerprint, "media_scope": scope}})
    read = lambda: _room(root, project_id)[recipients.ROOM_KEY][0] if project_id else _record()[0]
    assert client.post(url, json={**choice, field: {"fingerprint": base["fingerprint"]}}).status_code == 200
    assert "media" not in read()
    first = preview()
    assert first["recipients"][0]["sends"][0]["media"] is True
    assert "media" not in read()
    assert apply(first["fingerprint"]).status_code == 200 and read()["media"] is True
    assert apply(first["fingerprint"]).status_code == 409 and read()["media"] is True
    assert client.post(url, json=choice).status_code == 200 and read()["media"] is True
    undo = preview()
    assert undo["recipients"][0]["sends"][0]["media"] is False
    assert apply(undo["fingerprint"]).status_code == 200 and "media" not in read()


@pytest.mark.parametrize("project_id,scope", [("garden", "room"), ("", "main_chat")])
def test_a_late_media_answer_never_takes_a_chat_off_the_rules_chosen_since(composer, project_id, scope):
    """The question named the chat's own model; another window then chose Rules, which keep that model as their fallback.
    The answer is judged on the whole choice as the write's own lock reads it, so nothing lands."""
    from ouroboros.composer_cognition import MAIN_CHAT_RULES_KEY, _update_room, saved_choice

    root, client = composer
    choice = {"kind": "model", "model": THERE, "use_local": False}
    ruled = {"kind": "rules", "fallback": choice}
    address = {"project_id": project_id} if project_id else {"scope": "main_chat"}
    say = lambda **answer: client.post("/api/owner/chat-model", json={**choice, **address, recipients.CONFIRMATION_FIELD: answer})
    picked = say(preview=True).json()["recipients"]
    assert say(fingerprint=picked["fingerprint"]).status_code == 200
    shown = say(preview=True, media_scope=scope).json()["recipients"]
    assert shown["recipients"][0]["sends"][0]["media"] is True
    if project_id:
        _update_room(root, project_id, lambda room: room.update(model_choice=ruled))
    else:
        _write({**_disk(), MAIN_CHAT_RULES_KEY: True})
    assert saved_choice(root, project_id)["model_choice"] == ruled
    before = _disk(), _room(root, "garden")
    late = say(fingerprint=shown["fingerprint"], media_scope=scope)
    assert late.status_code == 409 and late.json()["code"] == recipients.UNCONFIRMED and late.json()["saved"] is False
    assert (_disk(), _room(root, "garden")) == before


@pytest.mark.parametrize("project_id,scope", [("garden", "room"), ("", "main_chat")])
def test_changing_media_sharing_alone_makes_no_choice_of_the_chat(composer, project_id, scope):
    """A model and tier the room only began with stay ones nobody chose there, the chat's word stands and the model is
    not a recent pick. Picking that same model by name is the choice."""
    from ouroboros.composer_cognition import _update_room, saved_choice

    root, client = composer
    choice = {"kind": "model", "model": THERE, "use_local": False}
    body = {**choice, **({"project_id": project_id} if project_id else {"scope": "main_chat"})}
    _write(_settings(OUROBOROS_MAIN_CHAT_MODEL=THERE, OUROBOROS_MAIN_CHAT_PROCESSING="fast", grants=[_grant("main_chat")]))
    _update_room(root, "garden", lambda room: room.update({
        "model_choice": choice, "model_choice_copied": True, "processing_choice": "fast", "processing_choice_copied": True,
        recipients.ROOM_KEY: [_who()]}))
    before, recents = saved_choice(root, project_id), root / "state/ui_preferences.json"
    say = lambda **answer: client.post("/api/owner/chat-model", json={**body, recipients.CONFIRMATION_FIELD: {
        **answer, "media_scope": scope}})
    for shared in (True, False):
        view = say(preview=True).json()["recipients"]
        assert view["recipients"][0]["sends"][0]["media"] is shared
        reply = say(fingerprint=view["fingerprint"])
        assert reply.status_code == 200 and reply.json()["choice_token"] == before["choice_token"], reply.text
        [consent] = _room(root, "garden")[recipients.ROOM_KEY] if project_id else _record()
        assert consent.get("media", False) is shared
        assert saved_choice(root, project_id) == before and not recents.exists()
    assert client.post("/api/owner/chat-model", json=body).status_code == 200
    assert saved_choice(root, project_id) == {key: value for key, value in before.items() if key != "model_choice_copied"}
    assert json.loads(recents.read_text(encoding="utf-8"))["model_recents"] == [{"model": THERE, "use_local": False}]


def test_a_rooms_rules_pick_is_judged_beside_a_recipient_answer_too(composer):
    """Rules name no recipient, so there is nothing to show; asking still saves nothing, and an answer to another
    question is refused."""
    from ouroboros.composer_cognition import update_project_model_choice

    root, _client = composer
    before = _room(root, "garden")
    for answer, outcome in (({"preview": True}, recipients.RecipientPreview),
                            ({"fingerprint": "e" * 32}, recipients.RecipientsUnconfirmed)):
        with recipients.owner_answer(recipients.normalize_answer(answer)), pytest.raises(outcome):
            update_project_model_choice(root, "garden", {"kind": "rules"})
        assert _room(root, "garden") == before
    update_project_model_choice(root, "garden", {"kind": "rules"})
    assert _room(root, "garden")["model_choice"] == {"kind": "rules", "fallback": FIRST, "fallback_copied": True}


def test_who_receives_is_the_recipient_reached_and_a_refused_purpose_sends_nothing(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros import llm_claudexor
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, _ModelInvocation

    _write(_settings(THERE, grants=[_grant("main")]))
    receivers = {ENGINE: _Receiver(ENGINE), OTHER: _Receiver(OTHER, store="store-meadow-1")}
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda engine, timeout_sec=None: receivers[engine])

    def send(model, role, key):
        data = json.dumps({"ask": key}).encode("utf-8")
        invocation = _ModelInvocation(_target(model), {"ask": key}, {"model_role": role, "timeout": 30})
        try:
            invocation.prepare(types.SimpleNamespace(attempt_id=key, drive_root=isolated_runtime), canonical_bytes=data,
                               sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        finally:
            invocation.close()

    send(THERE, "main", "a1")  # an ordinary turn of Main: its consented recipient receives it
    assert receivers[ENGINE].uploads == [b'{"ask": "a1"}'] and receivers[OTHER].uploads == []
    for model, role, key in ((MEADOW, "main", "a2"), (CIRRUS, "main", "a3"), (THERE, "light", "a4"),
                             (THERE, "", "a5"), (THERE, "fallback:0", "a6")):
        with pytest.raises(ClaudexorModelNotDispatched) as refused:
            send(model, role, key)
        assert refused.value.code == recipients.SEND_REFUSAL, (model, role)
    assert receivers[ENGINE].uploads == [b'{"ask": "a1"}'] and receivers[OTHER].uploads == [], "refused: nothing sent"
    receivers[ENGINE] = _Receiver(ENGINE, ssh_host="gardener@moved.invalid")  # the name re-pointed meanwhile
    with pytest.raises(ClaudexorModelNotDispatched):
        send(THERE, "main", "a7")
    assert receivers[ENGINE].uploads == []


@pytest.mark.parametrize("action", ["return", "wait"])
def test_rules_confirmation_serves_a_primary_return_and_upload_without_granting_manual_choice(composer, monkeypatch, action):
    """The rules' approval of the lead their plugin picked covers that lead's words alone: neither another model nor
    this work's originals. Those go after the owner's own media answer on the work's card, on the same pick; nothing the
    owner or the room confirmed revives a pick that lost its approval or whose recipient was replaced."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import llm_claudexor, owner_model, route_rules, routing_policy
    from ouroboros.composer_cognition import _update_room
    from ouroboros.gateway.task_model import api_task_model
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, _ModelInvocation
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools.control_models import tactical_switch_refusal
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests._budget_pause_exact_helpers import _install_queue

    root, _client = composer
    _q, _state, workers = _install_queue(root, monkeypatch)
    task_id = "rule-work"
    settings = _ruled_settings()
    _write(settings)
    lead = {"source": "rules", "model": THERE, "use_local": False}
    approval = routing_policy.lead_approval(lead, settings=settings)
    assert approval and _record() == []
    metadata = {"lead": lead, route_rules.APPROVAL_KEY: approval}
    task = {"id": task_id, "type": "task", "root_task_id": task_id, "chat_id": 1, "metadata": metadata}
    workers.RUNNING[task_id] = {"task": task, "lead": {"model": HERE, "use_local": False, "basis": "fallback"}}
    write_task_result(root, task_id, "running", **{key: value for key, value in task.items() if key != "id"})
    assert load_task_result(root, task_id)["metadata"][route_rules.APPROVAL_KEY] == approval
    ctx = types.SimpleNamespace(task_id=task_id, drive_root=root / "execution", budget_drive_root=root,
                                root_task_id=task_id, task_metadata=metadata,
                                primary_route={"model": THERE, "role": "lead", "use_local": False})
    assert tactical_switch_refusal(ctx, THERE, False)  # an ordinary model choice cannot inherit the rules' consent
    assert not tactical_switch_refusal(ctx, THERE, False, role="lead")
    assert tactical_switch_refusal(ctx, THERE_TOO, False, role="lead")
    result, _, _ = owner_model.admit(task_id, {"request_id": "confirmed", "action": action})
    assert result["lead"]["pending"] == {"model": THERE, "use_local": False}
    admitted = load_task_result(root, task_id)["metadata"]
    assert admitted["lead"] == lead and admitted[route_rules.APPROVAL_KEY] == approval
    assert recipients.STARTED_KEY not in admitted

    receiver = _Receiver()
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda *_a, **_kw: receiver)
    data = b'{"synthetic": "ruled work"}'

    def upload(attempt):
        invocation = _ModelInvocation(_target(THERE), {}, {"model_role": "lead", "timeout": 30})
        try:
            invocation.prepare(types.SimpleNamespace(attempt_id=attempt, drive_root=root), canonical_bytes=data,
                               sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        finally:
            invocation.close()

    app = Starlette(routes=[Route("/api/tasks/{task_id}/model", api_task_model, methods=["POST"])])
    app.state.drive_root = root
    card = TestClient(app)

    def share(**answer):  # the card's media control: the owner's own answer about the model this work already has
        return card.post(f"/api/tasks/{task_id}/model", json={
            "request_id": "share", "action": "set", "model": THERE, "use_local": False,
            recipients.CONFIRMATION_FIELD: {"media_scope": "work", **answer}})

    def sends(store=STORE):  # this work's words, its originals
        return _admitted(THERE, "lead", store=store), _admitted(THERE, "lead", media=True, store=store)

    with usage_scope(UsageScope(drive_root=root, task_id=task_id, root_task_id=task_id)):
        upload("chosen")
        assert receiver.uploads == [data]
        assert sends() == (True, False) and recipients.media_refusal(_target(THERE), "lead")
        for role in ("model_router", "plugin_tool"):  # nor does a plugin's own confirmed call carry an original
            with routing_policy._dispatch({"model": THERE, "use_local": False}, _who(), role=role):
                assert _admitted(THERE, role) and not _admitted(THERE, role, media=True)
        shown = share(preview=True).json()["recipients"]
        assert [send["media"] for send in shown["recipients"][0]["sends"]] == [True] and sends() == (True, False)
        assert share(fingerprint=shown["fingerprint"]).status_code == 200 and sends() == (True, True)
        lead = {**lead, recipients.WORK_MEDIA_KEY: _who()}
        metadata = {**admitted, "lead": lead}
        assert load_task_result(root, task_id)["metadata"] == metadata, "the pick and its approval stay as they were"
        # From here the work keeps that answer, and lives in a room that confirmed both engines' words and originals.
        _bind(root, {task_id: "garden"})
        _update_room(root, "garden", lambda room: room.update({recipients.ROOM_KEY: [
            {**_who(store=store), "media": True} for store in (STORE, STORE_AGAIN)]}))
        assert sends() == (True, True)
        with routing_policy.lead_dispatch(THERE, False, approval):
            # A physical pin is not authorization if the canonical work has lost its proof.
            patch_document(root, task_id, lambda row: {**row, "metadata": {"lead": lead}})
            write_task_result(root, task_id, "running", metadata=metadata)  # the worker still has the old pair
            assert route_rules.APPROVAL_KEY not in load_task_result(root, task_id)["metadata"]
            assert tactical_switch_refusal(ctx, THERE, False, role="lead")
            with pytest.raises(recipients.RecipientsUnconfirmed):
                owner_model.admit(task_id, {"request_id": "no-proof", "action": action})
            with pytest.raises(ClaudexorModelNotDispatched) as missing:
                upload("pin-only")
            assert missing.value.code == recipients.SEND_REFUSAL and receiver.uploads == [data]
            assert sends() == (False, False)
        patch_document(root, task_id, lambda row: {**row, "metadata": metadata})
        receiver = _Receiver(store=STORE_AGAIN)
        replacement = _ruled_settings(store=STORE_AGAIN)
        new_approval = routing_policy.lead_approval(lead, settings=replacement)
        assert new_approval and new_approval != approval
        _write(replacement)
        assert tactical_switch_refusal(ctx, THERE, False, role="lead")
        with pytest.raises(recipients.RecipientsUnconfirmed):
            owner_model.admit(task_id, {"request_id": "now-stale", "action": action})
        with pytest.raises(ClaudexorModelNotDispatched) as refused:
            upload("withheld")
        assert refused.value.code == recipients.SEND_REFUSAL and receiver.uploads == []
        assert sends(STORE_AGAIN) == (False, False)
    assert load_task_result(root, task_id)["owner_model"]["request_id"] == "confirmed"


def test_an_answer_about_originals_confirms_no_routing_profile():
    """A profile carries words alone: an answer to its own preview saves it, one that names a media choice does not."""
    shown = "0" * 32
    for said, saved in (({}, True), ({"media_scope": "main"}, False)):
        answer = recipients.normalize_answer({"fingerprint": shown, **said})
        with recipients.owner_answer(answer), _nothing() if saved else pytest.raises(recipients.RecipientsUnconfirmed):
            recipients.confirm_routing_recipients([_who()], shown)


def test_a_media_consent_changed_after_the_proof_uploads_no_original_and_the_text_grant_still_sends(
        isolated_runtime, monkeypatch):  # noqa: F811
    """The real consent reader right before the first byte (``llm_claudexor_inputs.admit_inline_originals`` in
    ``_ModelInvocation.prepare``): orchard proves the WAV for Main, then another writer withdraws Main's media extension,
    moves it to Vision or to another store while the request is being proven. Nothing of that request is uploaded;
    Main's text grant still sends words alone, and the same request goes once Main's media grant stands again."""
    import base64
    import itertools

    from ouroboros import llm_claudexor
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, _ModelInvocation
    from tests._claudexor_input_fixtures import WIDE, serve
    from tests._native_model_testing import Gateway
    from tests._vision_media_fixtures import _wav

    engine = Gateway()
    vars(engine).update(vars(_Receiver()))  # orchard's store as this Mac's tunnel and handshake reached it
    serve(engine, source="nimbus", admission={"requestedModel": "nimbus-large", "inventoryAbsence": "advisory"},
          models=[{"id": "nimbus-large", "inputModalities": ["text", "image", "audio"]}])
    engine.sources = [{"id": "nimbus", "inputClasses": WIDE}]
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda name, timeout_sec=None: engine)
    later, proven = [], engine._request  # ``later``: what another writer saves once the engine proved the original

    def read(method, path, *, timeout_sec):
        answer = proven(method, path, timeout_sec=timeout_sec)
        if "/models?" in path and later:
            _write(later.pop())
        return answer

    engine._request = read
    voice = {"type": "input_audio", "input_audio": {"format": "wav", "data": base64.b64encode(_wav()).decode("ascii")}}
    keys = itertools.count()

    def send(*parts):
        payload = {"source": "nimbus", "model": "nimbus-large", "account": {"mode": "auto"},
                   "messages": [{"role": "user", "content": [{"type": "text", "text": "What do you hear?"}, *parts]}],
                   **({"inputRequirements": {"modalities": ["audio"]}} if parts else {})}
        data = json.dumps(payload).encode("utf-8")
        invocation = _ModelInvocation(_target(THERE), payload, {"model_role": "main", "timeout": 30})
        try:
            invocation.prepare(types.SimpleNamespace(attempt_id=f"send-{next(keys)}", drive_root=isolated_runtime),
                               canonical_bytes=data, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        finally:
            invocation.close()

    granted = {**_grant("main"), "media": True}
    for changed in ([_grant("main")], [_grant("main"), {**_grant("vision"), "media": True}],
                    [_grant("main"), {**_grant("main", store=STORE_AGAIN), "media": True}]):
        _write(_settings(THERE, grants=[granted]))
        later.append(_settings(THERE, grants=changed))
        with pytest.raises(ClaudexorModelNotDispatched) as refused:
            send(voice)
        assert refused.value.code == recipients.MEDIA_REFUSAL and engine.uploads == [], changed
        send()  # the text grant stands: the words alone still go
        [(words, _key)] = engine.uploads
        assert "input_audio" not in json.dumps(words) and "inputRequirements" not in words
        engine.uploads.clear()
    _write(_settings(THERE, grants=[granted]))
    send(voice)
    [(sent, _key)] = engine.uploads
    assert sent["messages"][0]["content"][1] == voice and sent["inputRequirements"] == {"modalities": ["audio"]}


def test_a_room_made_while_main_runs_on_a_server_starts_there_unconsented_and_its_fallback_answers(
        isolated_runtime, monkeypatch, tmp_path):  # noqa: F811
    """A room that starts on Main's server model takes no consent with it: through the real client and round loop its
    send is refused before anything is uploaded and the configured fallback answers, its published cause that refusal
    and not a class of failure; the room's own confirmation then opens its own model."""
    import queue

    import ouroboros.loop as loop_mod
    from ouroboros import llm_claudexor, loop_llm_call, route_choice, usage_accounting
    from ouroboros.composer_cognition import _update_room
    from ouroboros.llm import LLMClient
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry
    from tests._native_model_testing import Gateway, result

    def engine(model, answers=1, **identity):
        """One engine as this Mac reaches it: it answers on ``model`` ``answers`` times and records every upload."""
        route = {"source": "nimbus", "credentialProfileId": "", "accountFingerprint": "", "model": model}
        answer = {**result(route=route), "message": {"role": "assistant", "content": f"from {model}"}}
        gateway = Gateway(results=[answer] * answers)
        for name, value in identity.items():
            setattr(gateway, name, value)
        return gateway

    # The local route answers twice: a second send that wrongly falls back to it fails its assertion below at once
    # instead of entering the transport wait on an exhausted script.
    there, here = engine("nimbus-large", **vars(_Receiver())), engine("nimbus-small", answers=2)
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda name, timeout_sec=None: there)
    monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", lambda **_kw: here)
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
    monkeypatch.setattr(loop_llm_call.time, "sleep", lambda _sec: None)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", HERE)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("TOTAL_BUDGET", "100")

    _write(_settings(THERE, grants=[_grant("main")], OUROBOROS_MODEL_FALLBACKS=HERE))
    projects.create_project(isolated_runtime, "garden", name="Garden Room", origin="owner_ui")
    row = _room(isolated_runtime, "garden")
    assert row["model_choice"] == {"kind": "model", "model": THERE, "use_local": False} and row["model_choice_copied"] is True
    assert recipients.ROOM_KEY not in row, "Main's grant is Main's and the rooms' that follow it"
    task = {"id": "in-garden", "project_id": "garden"}
    route_choice.capture_lead(task, isolated_runtime)
    assert task["metadata"]["lead"] == {"source": "room", "model": THERE, "use_local": False, "copied": True}
    assert recipients.STARTED_KEY not in task["metadata"], "nobody confirmed this room: no start confirmation is stamped"
    write_task_result(isolated_runtime, "in-garden", "running", project_id="garden", metadata=task["metadata"])
    _bind(isolated_runtime, {"in-garden": "garden"})

    facts = queue.Queue()

    def answer():
        registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        registry._ctx.task_metadata = dict(task["metadata"])
        route_choice.bind_task_route(registry._ctx, task["metadata"], presence=False)
        scope = usage_accounting.UsageScope(drive_root=isolated_runtime, task_id="in-garden", root_task_id="in-garden",
                                            category="task", global_limit_usd=100)
        with usage_accounting.usage_scope(scope):
            return loop_mod.run_llm_loop(
                messages=[{"role": "user", "content": "go"}], tools=registry, llm=LLMClient(), drive_logs=tmp_path,
                emit_progress=lambda *_a, **_kw: None, incoming_messages=queue.Queue(), task_id="in-garden",
                event_queue=facts, drive_root=tmp_path)[0]

    assert answer() == "from nimbus-small" and len(here.uploads) == 1
    assert (there.uploads, there.creates) == ([], []), "refused before anything left this Mac"
    leads = [fact["lead"] for fact in facts.queue if fact["type"] == "work_lead"]
    assert (leads[-1]["basis"], leads[-1]["model"], leads[-1]["cause"]) == ("fallback", HERE, recipients.SEND_REFUSAL), leads
    _update_room(isolated_runtime, "garden", lambda project: project.update({recipients.ROOM_KEY: [_who()]}))
    assert answer() == "from nimbus-large" and len(there.uploads) == 1 and len(here.uploads) == 1


def test_a_work_moved_into_a_new_room_waits_saying_where_to_confirm_its_server_engine(
        isolated_runtime, monkeypatch, tmp_path):  # noqa: F811
    """A work sending on Main's server model under Main's grant, then moved into a new room, takes no consent there:
    the grant and its start stamp stay where they were given. With no fallback its next send is refused before upload,
    and the existing wait (its routes and redials unchanged) says why and where to confirm instead of a provider
    outage, in its entry, periodic, Stop and terminal words alike, each read from the real refusal's row."""
    import queue
    import time
    from types import SimpleNamespace

    import ouroboros.loop as loop_mod
    from ouroboros import (
        llm_claudexor,
        loop_llm_call,
        loop_transport,
        route_choice,
        usage_accounting,
    )
    from ouroboros.llm import LLMClient
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    from tests._native_model_testing import Gateway, result

    def engine(model, **identity):
        route = {"source": "nimbus", "credentialProfileId": "", "accountFingerprint": "", "model": model}
        answer = {**result(route=route), "message": {"role": "assistant", "content": f"from {model}"}}
        gateway = Gateway(results=[answer, answer])
        for name, value in identity.items():
            setattr(gateway, name, value)
        return gateway

    there, here = engine("nimbus-large", **vars(_Receiver())), engine("nimbus-small")
    monkeypatch.setattr(llm_claudexor, "metadata_gateway", lambda name, timeout_sec=None: there)
    monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", lambda **_kw: here)
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
    monkeypatch.setattr(loop_llm_call.time, "sleep", lambda _sec: None)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    _write(_settings(THERE, grants=[_grant("main")], OUROBOROS_MODEL_FALLBACKS=""))
    task = {"id": "mover", "metadata": {}}
    route_choice.capture_lead(task, isolated_runtime)
    write_task_result(isolated_runtime, "mover", "running", metadata=task["metadata"])

    class Waiting(BaseException):
        """The wait's entry note is all the round loop is run for: nothing actually waits."""

    notes = []

    def note(text, *_a, **_kw):
        notes.append(str(text))
        if str(text).startswith("🌐"):
            raise Waiting()

    def answer(registry):
        registry._ctx.task_metadata = dict(task["metadata"])
        route_choice.bind_task_route(registry._ctx, task["metadata"], presence=False)
        scope = usage_accounting.UsageScope(drive_root=isolated_runtime, task_id="mover", root_task_id="mover",
                                            category="task", global_limit_usd=100)
        with usage_accounting.usage_scope(scope):
            return loop_mod.run_llm_loop(
                messages=[{"role": "user", "content": "go"}], tools=registry, llm=LLMClient(), drive_logs=tmp_path,
                emit_progress=note, incoming_messages=queue.Queue(), task_id="mover", event_queue=queue.Queue(),
                drive_root=tmp_path)[0]

    assert answer(ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)) == "from nimbus-large", "Main's grant sends it"
    move_task_to_project(isolated_runtime, "mover", "moved-room", name="Moved Room",
                         origin={"absent": "mid_task_no_origin"},
                         basis=placement_basis(isolated_runtime, "mover", "moved-room"), running={}, pending=[],
                         initiated_by="owner")
    row = _room(isolated_runtime, "moved-room")
    assert (row["model_choice"], row["model_choice_copied"], recipients.room_consents(row)) == (
        {"kind": "model", "model": THERE, "use_local": False}, True, []), "the room copies Main's model, not its consent"
    notes.clear()
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    with pytest.raises(Waiting):
        answer(registry)
    assert (len(there.uploads), here.uploads) == (1, []), "refused before anything left this Mac; no other route"
    assert notes == [loop_transport.CONSENT_WAIT_WORDS + " Stop cancels."]
    assert "its room's Model sheet" in notes[0] and "this work's card" in notes[0], "the doors that confirm it"
    usage = registry._ctx._accumulated_usage
    assert loop_transport.consent_unconfirmed(usage) and not loop_transport.engine_unanswered(usage)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda _sec, _wake: False)
    now = time.monotonic()
    episode = loop_transport.TransportWaitEpisode(started_monotonic=now - 180, note_due=True,
                                                  redials=4)
    episode.note_unsent(usage)
    assert loop_transport.transport_wait_step(
        episode, tools=SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage=usage, task_attempt=1)),
        error_kind="transport_unavailable", drive_root=None, drive_logs=tmp_path, task_id="mover", model=THERE,
        emit_progress=lambda text, *, incident=None: notes.append(text), incoming_messages=None, owner_msg_seen=None)
    assert notes[-1] == ("🌐 Still waiting for a confirmation to send to its server engine — 3 min elapsed, 4 retries; "
                         "the latest request was not sent; the work keeps its model; will resume automatically.")
    words = dict(is_context_overflow=False, is_transport_wait=True, waited_sec=120.0, is_deadline_exhausted=False)
    assert loop_transport.provider_terminal_fallback_text(usage, **words).startswith(
        "⚠️ Sending to this work's server engine was not confirmed where the work runs now, or could not be checked: "
        "the last request was not sent ($0 for it), and the work ended after 2.0 min of waiting without completing.")
    assert loop_transport.provider_terminal_fallback_text(
        usage, control_reason=REASON_OWNER_STOPPED_DIRECT_TURN, wait_cause="transport_unavailable", **words
    ).startswith("⚠️ The owner requested Stop while sending to its server engine was not confirmed or could not be checked.")
    # A wait the primary's refusals began says the same of this refusal, read in its own round: never a request the
    # host merely could not send.
    began = dict(words, wait_cause="rate_limit", round_idx=usage["_last_llm_failure"]["round"])
    assert loop_transport.provider_terminal_fallback_text(usage, **began).startswith(
        "⚠️ Sending to this work's server engine was not confirmed where the work runs now, or could not be checked: ")


@pytest.mark.parametrize("readable", [True, False], ids=["absent", "unreadable"])
def test_the_consent_wait_is_said_where_it_begins_and_claims_no_known_absence(
        isolated_runtime, monkeypatch, tmp_path, readable):  # noqa: F811
    """One refusal code answers a confirmation that is absent and one that cannot be read now, so the wait's words
    claim neither and name the doors. They are said where the wait meets it first, where an outage it waited on turns
    into it (once: the next refusal and the next note keep the wait's own words) and where a granted new attempt meets
    it, never as a provider that could not be reached."""
    import time
    from types import SimpleNamespace

    from ouroboros import loop_transport, route_choice

    _write(_settings(THERE))  # Main on the server engine, nothing confirmed there
    if not readable:  # the settings document cannot be read now: the product's own unreadable signal
        monkeypatch.setattr(route_choice, "route_settings_view", lambda *_a, **_kw: None)
    with pytest.raises(ClaudexorUnavailable) as refused:
        recipients.admit_send(_Receiver(), _target(THERE), "lead")
    assert refused.value.code == recipients.SEND_REFUSAL
    assert ("is not confirmed for" if readable else "cannot be checked now for") in str(refused.value)
    refusal = {"_last_llm_error_kind": "transport_unavailable",
               "_last_llm_failure": {"provider_code": refused.value.code, "not_dispatched_provider": "claudexor"}}
    outage = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": {"provider_code": "connect_error"}}
    usage, notes = dict(outage), []
    ctx = SimpleNamespace(exact_model_route=False, route_wait_on_primary=False, task_id="t-cw", _accumulated_usage=usage,
                          task_metadata={})
    say = dict(drive_logs=tmp_path, task_id="t-cw", model=THERE,
               emit_progress=lambda text, *, incident=None: notes.append(text))
    episode = loop_transport.reconcile_transport_wait(None, ctx, msg_present=False, error_kind="transport_unavailable", **say)
    assert not episode.consent_unconfirmed and notes == [
        "🌐 The request did not reach the provider — waiting and redialing automatically (failed attempts are $0). "
        "Stop cancels."]
    usage.update(refusal)  # the outage turns into the refusal: said at once, as at an entry
    for _ in range(2):  # the next refusal says nothing new
        assert loop_transport.reconcile_transport_wait(
            episode, ctx, msg_present=False, error_kind="transport_unavailable", **say) is episode
    assert episode.consent_unconfirmed and notes[1:] == [loop_transport.CONSENT_WAIT_WORDS]
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda _sec, _wake: False)
    episode.note_due = True  # its next note is due
    assert loop_transport.transport_wait_step(
        episode, tools=SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage=usage, task_attempt=1)),
        error_kind="transport_unavailable", drive_root=None, drive_logs=tmp_path, task_id="t-cw", model=THERE,
        incoming_messages=None, owner_msg_seen=None, emit_progress=say["emit_progress"]) is True
    assert notes[-1].startswith("🌐 Still waiting for a confirmation to send to its server engine — ")
    first = loop_transport.reconcile_transport_wait(None, ctx, msg_present=False, error_kind="transport_unavailable", **say)
    assert first.consent_unconfirmed and notes[-1] == loop_transport.CONSENT_WAIT_WORDS + " Stop cancels."
    granted = loop_transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", continuation_granted=True,
                                                  started_monotonic=time.monotonic(), outcome_custody={"operation_id": "op-1"})
    assert loop_transport.reconcile_transport_wait(
        granted, ctx, msg_present=False, error_kind="transport_unavailable", **say) is granted
    assert (granted.consent_unconfirmed, granted.outcome_custody, notes[-1]) == (
        True, {"operation_id": "op-1"}, loop_transport.CONSENT_WAIT_WORDS)
    assert not any("could not reach the provider" in note for note in notes[1:])


def test_a_works_own_model_is_its_rooms_consent_or_with_no_room_mains(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.usage_accounting import UsageScope, usage_scope

    _write(_settings(CIRRUS, grants=[_grant("main", source="cirrus"), _grant("consciousness")], OUROBOROS_MODEL_CONSCIOUSNESS=THERE))
    for pid, name in (("garden", "Garden Room"), ("atlas", "Atlas Room")):
        projects.create_project(isolated_runtime, pid, name=name, origin="owner_ui")
    from ouroboros.composer_cognition import _update_room

    _update_room(isolated_runtime, "garden", lambda project: project.update(  # its own model, confirmed there
        {"model_choice": {"kind": "model", "model": THERE, "use_local": False}, recipients.ROOM_KEY: [_who()]}))
    from ouroboros.task_results import write_task_result
    _bind(isolated_runtime, {"in-garden": "garden", "in-atlas": "atlas"})
    write_task_result(isolated_runtime, "in-main", "running", metadata={"lead": {"source": "main"}})
    write_task_result(isolated_runtime, "presence-turn", "running", metadata={"work_kind": "consciousness"})

    def lead(task_id, model=THERE, category="task"):
        with usage_scope(UsageScope(drive_root=isolated_runtime, task_id=task_id, root_task_id=task_id, category=category)):
            return _admitted(model, "lead")

    assert lead("in-garden") and not lead("in-atlas"), "one room's consent is that room's alone"
    assert not lead("in-garden", CIRRUS), "the room consented to one provider there"
    assert lead("in-main", CIRRUS) and not lead("in-main"), "no room: Main's consent, recipient by recipient"
    assert lead("presence-turn", category="consciousness"), "consciousness work: consciousness' consent"
    break_bindings(isolated_runtime)  # unavailable is never unbound: neither the room's consent nor Main's holds
    assert not lead("in-garden") and not lead("in-main", CIRRUS), "unreadable bindings refuse: no room is guessed"
    heal_bindings(isolated_runtime)
    assert lead("in-garden") and lead("in-main", CIRRUS), "the same works once they answer"
    monkeypatch.setattr(projects, "project_binding_for_task", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("torn")))
    assert not lead("in-garden"), "an unreadable registry refuses: no older view answers"


def test_an_unreadable_current_record_refuses_instead_of_an_older_view(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros import route_choice

    _write(_settings(THERE, grants=[_grant("main")]))
    assert _admitted(THERE, "main")
    monkeypatch.setattr(route_choice, "route_settings_view", lambda: None)
    assert not _admitted(THERE, "main")


def test_a_wait_card_consent_is_this_works_own_for_that_role_while_its_switch_names_it(isolated_runtime):  # noqa: F811
    save_owner(_settings())
    with recipients.owner_answer(None), pytest.raises(recipients.RecipientsUnconfirmed) as asked:
        recipients.judge_work_switch("main", THERE, False, root=isolated_runtime, task_id="waiting-task")
    view = asked.value.view
    assert [send["scope"] for found in view["recipients"] for send in found["sends"]] == ["work"]
    with recipients.owner_answer(_answer(view)):
        found = recipients.judge_work_switch("main", THERE, False, root=isolated_runtime, task_id="waiting-task")
    assert found == {**_who(), "purpose": "work"}, "recorded as exactly what it is for: this work's conversation"
    waiter = types.SimpleNamespace(overrides={"main": {"model": THERE}}, recipients={"main": found})
    assert _admitted(THERE, "main", waiter=waiter), "this work's own consent, held by its wait"
    assert not _admitted(THERE, "main", in_check=True, waiter=waiter), "its conversation's consent carries no check data"
    assert not _admitted(THERE, "light", waiter=waiter), "this work's consent is for that role alone"
    assert not _admitted(THERE, "main"), "another work holds none of it"
    waiter.overrides["main"] = {"model": HERE}  # switched again: the earlier consent names nothing now
    assert not _admitted(THERE, "main", waiter=waiter)
    # This work's Safety role switched there: shown, recorded and checked as this work's checks alone.
    with recipients.owner_answer(None), pytest.raises(recipients.RecipientsUnconfirmed) as checks:
        recipients.judge_work_switch("safety", THERE, False, root=isolated_runtime, task_id="waiting-task")
    assert [send["scope"] for found in checks.value.view["recipients"] for send in found["sends"]] == ["work_safety"]
    with recipients.owner_answer(_answer(checks.value.view)):
        held = recipients.judge_work_switch("safety", THERE, False, root=isolated_runtime, task_id="waiting-task")
    assert held == {**_who(), "purpose": "safety"}
    waiter = types.SimpleNamespace(overrides={"safety": {"model": THERE}}, recipients={"safety": held})
    assert _admitted(THERE, "safety", in_check=True, waiter=waiter) and not _admitted(THERE, "main", waiter=waiter)


def _answer(view, checker=""):
    return {"preview": False, "fingerprint": view["fingerprint"], "checker": checker, "engine": ""}


def _waiting_work(root, monkeypatch, role, **fields):
    """One running work whose ``role`` waits for its model: the wait's owner, its row, the work's mailbox, a switch of
    this work alone to the server model, and the wait card's door."""
    from ouroboros import model_wait, owner_mailbox, post_task_checkpoint, review_operation
    from ouroboros.gateway import task_model_wait as card
    from ouroboros.task_results import write_task_result
    from supervisor import queue

    save_owner(_settings())
    task = {"id": "task-a", "_attempt": 1, "drive_root": str(root), **fields}
    monkeypatch.setattr(queue, "DRIVE_ROOT", root)
    monkeypatch.setattr(queue, "RUNNING", {"task-a": {"task": task, "attempt": 1}})
    monkeypatch.setattr(post_task_checkpoint, "post_task_model_wait", lambda *_a: None)
    monkeypatch.setattr(review_operation, "names_review_operation", lambda *_a: False)
    write_task_result(root, "task-a", "running")
    owner = model_wait.TaskModelWait(task=task, drive_root=root, event_queue=None, worker_slot_held=True)
    row = {"wait_id": "wait-1", "task_attempt": 1, "state": "waiting", "role": role, "reason": "auth"}
    owner.waits["wait-1"] = row
    owner._publish(row)
    body = {"request_id": "r1", "decision_id": "model_wait:task-a:wait-1", "revision": 1, "action": "switch",
            "model": THERE, "credential_profile_id": "", "use_local": False, "persist_role": False}

    def post(action):
        return asyncio.run(card.answer_model_wait_decision(root, action))

    return owner, row, owner_mailbox._mailbox_path(root, "task-a"), body, post


@pytest.mark.parametrize("role,scope,persist", [("lead", "work", False), ("main", "main", True)], ids=["this-work", "settings-too"])
def test_a_wait_takes_no_answer_about_media(isolated_runtime, monkeypatch, role, scope, persist):  # noqa: F811
    """The room already lets this work's words reach the model its lead runs on, so an answer about originals extends
    them alone. Held by a wait's claim, it would speak for the words themselves once the work moved to another room.
    Only the work's own card takes it: here nothing is claimed or saved, and the switch itself still works."""
    from ouroboros.composer_cognition import _update_room

    owner, _row, mail, body, post = _waiting_work(isolated_runtime, monkeypatch, role, metadata={
        "lead": {"source": "room", "model": THERE, "use_local": False}})
    projects.create_project(isolated_runtime, "garden", name="Garden Room", origin="owner_ui")
    _update_room(isolated_runtime, "garden", lambda room: room.update({recipients.ROOM_KEY: [_who()]}))
    _bind(isolated_runtime, {"task-a": "garden"})
    with recipients.owner_answer(recipients.normalize_answer({"preview": True, "media_scope": "work"})), pytest.raises(
            recipients.RecipientPreview) as shown:  # the work card's own question
        recipients.judge_work_switch("lead", THERE, False, root=isolated_runtime, task_id="task-a", task=owner.task)
    body, before = {**body, "persist_role": persist}, _disk()
    for answer in ({"fingerprint": shown.value.view["fingerprint"]}, {"preview": True}):
        status, refused = post({**body, recipients.CONFIRMATION_FIELD: {**answer, "media_scope": scope}})
        assert status == 400 and refused["reason_code"] == "recipient_confirmation_invalid", refused
        assert refused["applied"] is False and refused["saved"] is not True
        assert "pending_action" not in owner.read_rows()["wait-1"] and not mail.exists() and _disk() == before
    if not persist:
        status, accepted = post(body)  # its words may go there already: the plain switch asks nothing
        assert status == 202, accepted
        assert "recipient" not in owner.read_rows()["wait-1"]["pending_action"]


@pytest.mark.parametrize("role,change", [
    pytest.param("main", None, id="main-first-delivery"),
    pytest.param("safety", "new-standing-grant", id="new-standing-grant"),
    pytest.param("safety", "different-store", id="different-store"),
    pytest.param("safety", "withdrawn-standing-grant", id="withdrawn-standing-grant"),
])
def test_the_wait_card_judges_a_switch_of_this_work_before_anything_is_claimed(isolated_runtime, monkeypatch, role, change):  # noqa: F811
    from ouroboros import owner_mailbox

    owner, row, mail, body, post = _waiting_work(isolated_runtime, monkeypatch, role)
    status, refused = post(body)
    assert status == 409 and refused["reason_code"] == recipients.UNCONFIRMED and refused["applied"] is False
    assert "pending_action" not in owner.read_rows()["wait-1"] and not mail.exists()
    original_answer = {"fingerprint": refused["recipients"]["fingerprint"]}
    confirmed = {**body, recipients.CONFIRMATION_FIELD: original_answer}
    if change is None:
        assert _scopes(refused["recipients"]) == {"work"}
        status, accepted = post(confirmed)
        assert status == 202 and accepted["applied"] is False and accepted["saved"] is False, accepted
        expected = {**_who(), "purpose": "work"}
        action = owner.read_rows()["wait-1"]["pending_action"]
        [letter] = owner_mailbox.iter_mail_records(mail)
        assert action["recipient"] == expected == json.loads(letter["text"])["recipient"]
        owner._drain_controls()
        assert row["_action"] == action
        return

    assert _scopes(refused["recipients"]) == {"work_safety"}
    standing = _settings(grants=[_grant("safety")], OUROBOROS_MODEL_SAFETY=THERE)
    if change == "withdrawn-standing-grant":
        _write(standing)
        confirmed = body
    with monkeypatch.context() as fault:
        fault.setattr(owner_mailbox, "append_jsonl", lambda *_a, **_kw: False)
        status, accepted = post(confirmed)
    assert status == 503 and accepted["reason_code"] == "mailbox_write_failed"
    action = accepted["wait"]["pending_action"]
    expected_recipient = {**_who(), "purpose": "safety"} if confirmed is not body else None
    assert action["request_id"] == body["request_id"] and action.get("recipient") == expected_recipient
    assert not mail.exists()

    if change == "new-standing-grant":
        _write(standing)
        assert recipients.judge_work_switch("safety", THERE, False, root=isolated_runtime, task_id="task-a") is None
        status, replay = post(body)  # a reloaded tab does not have the original preview answer
        assert status == 200 and replay["duplicate"] is True and replay["applied"] is False
        owner._drain_controls()
        assert owner.waits["wait-1"]["_action"] == action, "the accepted bytes, including recipient, reached the waiter"
        assert [entry["msg_id"] for entry in owner_mailbox.iter_mail_records(mail)] == ["model_wait:wait-1:r1"]
        return

    _write(_settings(trust=STORE_AGAIN if change == "different-store" else STORE))
    status, released = post(confirmed)
    assert status == 409 and released["reason_code"] == "model_wait_recipient_changed"
    assert not released["applied"] and not mail.exists()
    assert released["wait"]["state"] == "waiting" and "pending_action" not in released["wait"]
    status, stale = post(body)
    assert status == 409 and stale["reason_code"] == "stale_model_wait" and not mail.exists()
    choice = {**body, "request_id": "r2", "revision": released["wait"]["revision"]}
    status, preview = post(choice)
    assert status == 409 and preview["reason_code"] == recipients.UNCONFIRMED
    other_answer = {"fingerprint": preview["recipients"]["fingerprint"]}
    status, ready = post({**choice, recipients.CONFIRMATION_FIELD: other_answer})
    assert status == 202 and ready["applied"] is False
    owner._drain_controls()
    assert row["_action"]["request_id"] == "r2"
    assert row["_action"]["recipient"]["store"] == (STORE_AGAIN if change == "different-store" else STORE)


@pytest.fixture
def work_card(isolated_runtime, monkeypatch):  # noqa: F811 -- the imported fixture, used by name
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway import task_model
    from ouroboros.task_results import write_task_result
    from supervisor import queue as q

    save_owner(_settings())
    # Only a live root with a durable row can ask for consent. Observe the act after that check.
    task = {"id": "work-a", "type": "task", "root_task_id": "work-a"}
    monkeypatch.setitem(q.RUNNING, "work-a", {"task": task, "attempt": 1})
    write_task_result(isolated_runtime, "work-a", "running", root_task_id="work-a")
    acts = []
    monkeypatch.setattr(task_model, "request_model", lambda task_id, body: acts.append((task_id, dict(body))) or {
        "ok": True, "task_id": task_id, "applied": "next_step"})
    app = Starlette(routes=[Route("/api/tasks/{task_id}/model", task_model.api_task_model, methods=["POST"])])
    app.state.drive_root = isolated_runtime
    return isolated_runtime, TestClient(app), acts


def test_a_work_cards_server_model_is_confirmed_for_that_work_alone_before_its_act(work_card):
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.usage_accounting import UsageScope, usage_scope

    root, client, acts = work_card
    body = {"request_id": "act-1", "action": "set", "model": THERE, "use_local": False}
    refused = client.post("/api/tasks/work-a/model", json=body)
    assert refused.status_code == 409 and refused.json()["reason_code"] == recipients.UNCONFIRMED and acts == []
    view = refused.json()["recipients"]
    assert [send["scope"] for found in view["recipients"] for send in found["sends"]] == ["work"]
    stale = client.post("/api/tasks/work-a/model", json={**body, recipients.CONFIRMATION_FIELD: {"fingerprint": "e" * 32}})
    assert stale.status_code == 409 and acts == [], "an answer to another preview accepts nothing"
    accepted = client.post("/api/tasks/work-a/model", json={**body, recipients.CONFIRMATION_FIELD: {
        "fingerprint": view["fingerprint"]}})
    assert accepted.status_code == 200, accepted.text
    [(task_id, act)] = acts
    assert task_id == "work-a" and act["recipient"] == {**_who(), "purpose": "work"}
    assert recipients.CONFIRMATION_FIELD not in act
    assert client.post("/api/tasks/work-a/model", json={"request_id": "act-2", "action": "follow"}).status_code == 200
    assert "recipient" not in acts[-1][1], "an act that names no server model asks nothing and carries nothing"
    # The carrier that act writes (owner_model.admit): this work's conversation reaches that recipient; its checks,
    # another provider and a carrier no owner's card confirmed reach nothing.
    carrier = {"source": "owner", "model": THERE, "use_local": False, "recipient": act["recipient"]}
    write_task_result(root, "work-a", "running", metadata={"lead": carrier})
    write_task_result(root, "work-b", "running", metadata={"lead": {**carrier, "source": "owner_words", "cited": "x"}})

    def lead(task_id, model=THERE, **kwargs):
        with usage_scope(UsageScope(drive_root=root, task_id=task_id, root_task_id=task_id)):
            return _admitted(model, "lead", **kwargs)

    assert lead("work-a") and not lead("work-a", in_check=True) and not lead("work-a", CIRRUS)
    assert not lead("work-b"), "a programmatic author never confirms for the owner"
    field = recipients.CONFIRMATION_FIELD
    target = _target(THERE)
    for enabled in (True, False):
        media = {**body, "request_id": f"media-{enabled}"}
        preview = client.post("/api/tasks/work-a/model", json={**media, field: {"preview": True, "media_scope": "work"}})
        assert preview.status_code == 409, preview.text
        view = preview.json()["recipients"]
        assert view["recipients"][0]["sends"][0]["media"] is enabled
        confirmed = client.post("/api/tasks/work-a/model", json={**media, field: {"fingerprint": view["fingerprint"], "media_scope": "work"}})
        assert confirmed.status_code == 200, confirmed.text
        verified = recipients.verify_work_recipient(acts[-1][1]["recipient"], THERE)
        assert bool(verified.get("media")) is enabled
        patch_document(root, "work-a", lambda row: {**row, "metadata": {
            **row["metadata"], "lead": {**carrier, "recipient": verified}}})
        with usage_scope(UsageScope(drive_root=root, task_id="work-a", root_task_id="work-a")):
            assert bool(recipients.media_refusal(target, "lead")) is not enabled
        assert lead("work-a") and not lead("work-b")


def test_a_relayed_tap_never_carries_a_confirmation_into_the_wait_card(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros.gateway import task_decision, task_model_wait

    seen = []

    async def capture(_root, body, *, request=None):
        seen.append(dict(body))
        return 200, {"ok": True}

    monkeypatch.setattr(task_model_wait, "answer_model_wait_decision", capture)
    body = {"request_id": "r1", "decision_id": "model_wait:task-a:wait-1", recipients.CONFIRMATION_FIELD: {"fingerprint": "a" * 32}}
    asyncio.run(task_decision.answer_decision(isolated_runtime, dict(body), source="skill:relay"))
    asyncio.run(task_decision.answer_decision(isolated_runtime, dict(body)))
    assert recipients.CONFIRMATION_FIELD not in seen[0] and recipients.CONFIRMATION_FIELD in seen[1]


# --- Safety: a check that cannot go where it is not confirmed holds its action, in every mode ------------------------

def test_an_unconfirmed_server_checker_holds_the_action_and_never_moves_the_check(supervisor, monkeypatch):
    from ouroboros import model_slots
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    h = supervisor
    monkeypatch.setattr(model_slots, "runtime_setting", lambda key, default=None: h.values.get(key, default))
    h.ctx.task_metadata["work_kind"] = "consciousness"  # a Place turn: its speech needs a verdict in every mode
    calls = []

    def call(**kwargs):
        calls.append(kwargs.get("model_role", "safety"))
        if kwargs.get("model_role", "safety") == "safety":
            raise ClaudexorModelNotDispatched({"code": recipients.SEND_REFUSAL, "message": "not confirmed there"})
        return {"content": json.dumps({"status": "SAFE", "reason": "fine"})}, {}

    monkeypatch.setattr(h.module, "_safety_model_call", call)
    h.values["OUROBOROS_MODEL_FALLBACKS"] = "fallback/model"
    ok, message = h.module.check_safety("place_reply", {"text": "hello"}, ctx=h.ctx)
    assert not ok and recipients.SEND_REFUSAL in message
    assert calls == ["safety"], "the owner's chain is never asked in its place"


def test_a_check_refused_for_its_recipient_waits_even_where_an_outage_would_let_it_through(supervisor):
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    error = ClaudexorModelNotDispatched({"code": recipients.SEND_REFUSAL, "message": "not confirmed there"})
    held = supervisor.module._unanswered(supervisor.ctx, "place_reply", error, fail_open=True)
    assert held[0] is False and held.status == "UNAVAILABLE" and recipients.SEND_REFUSAL in held.cause
