"""Bind video recipients and work-scoped owner policy using the live settings resolver."""

import json
from types import SimpleNamespace

import pytest

from ouroboros import config, provider_connections, video_routes
from ouroboros.serving_preferences import save_serving_preference, set_work_route_choice
from ouroboros.tools.registry import ToolContext
from tests._safety_fixtures import settings_install

_READ = "openrouter::google/gemini-helium"
_GENERATE = "openrouter::google/veo-3.1"
_SETTINGS = {video_routes.VIDEO_MODEL_SETTINGS[op]: model for op, model in
             (("read", _READ), ("generate", _GENERATE))}


def _save(path, **settings):
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    document = {**_SETTINGS, **settings}
    plans = provider_connections.plan_connection_revisions(provider_connections.settings_snapshot(), before, document)
    path.write_bytes(config.serialize_settings(document).encode("utf-8"))
    provider_connections.record_connection_revisions(document, plans["after"])


@pytest.mark.parametrize("credential_source", ["saved", "environment"])
def test_recipient_binds_the_effective_credential(settings_install, monkeypatch, credential_source):
    path = settings_install
    key1, key2 = "fixture-video-key-one", "fixture-video-key-two"
    if credential_source == "saved":
        _save(path, OPENROUTER_API_KEY=key1)
    else:
        _save(path)
        monkeypatch.setenv("OPENROUTER_API_KEY", key1)
    first = video_routes.selected_video_route("read", path.parent)
    assert first.model == _READ
    assert first.target["api_key"] == key1
    assert first.recipient and key1 not in first.recipient and key1 not in repr(first)
    assert video_routes.resolve_video_route("read", _READ, path.parent).recipient == first.recipient

    if credential_source == "saved":
        assert first.identity[3].startswith("api:openrouter#")
        assert first.payer == first.identity
        _save(path, OPENROUTER_API_KEY=key1, OUROBOROS_VIDEO_GENERATION_MODEL="")
        assert video_routes.selected_video_route("read", path.parent).recipient == first.recipient
        _save(path, OPENROUTER_API_KEY=key2)
    else:
        assert first.identity[3].startswith("document:")
        assert first.payer == (*first.identity[:3], "")
        _save(path, OUROBOROS_VIDEO_GENERATION_MODEL="")
        after_save = video_routes.selected_video_route("read", path.parent)
        assert after_save.identity != first.identity
        assert (after_save.payer, after_save.recipient) == (first.payer, first.recipient)
        stamp = provider_connections.settings_snapshot()
        monkeypatch.setenv("OPENROUTER_API_KEY", key2)
        assert provider_connections.settings_snapshot() == stamp

    second = video_routes.selected_video_route("read", path.parent)
    assert second.target["api_key"] == key2
    assert second.recipient and second.recipient != first.recipient and key2 not in second.recipient
    if credential_source == "environment":
        assert second.identity == after_save.identity  # the document alone would not have caught the key rotation
        assert second.payer == first.payer
    else:
        assert second.payer != first.payer


def test_job_with_no_initial_revision_recovers_only_on_same_credential(settings_install):
    from ouroboros.tools.video_tools import _binding, _original_account
    path = settings_install
    key = 'fixture-imported'
    path.write_text(json.dumps({**_SETTINGS, 'OPENROUTER_API_KEY': key}), encoding='utf-8')
    first = video_routes.selected_video_route('generate', path.parent)
    assert first.payer[-1] == ''
    request = dict(_binding(first, 'video_generation'), identity=list(first.payer))
    _save(path, OPENROUTER_API_KEY=key, TOTAL_BUDGET=301)
    saved = video_routes.selected_video_route('generate', path.parent)
    assert saved.payer[-1] and _original_account(saved, request)
    _save(path, OPENROUTER_API_KEY='fixture-replaced')
    assert not _original_account(video_routes.selected_video_route('generate', path.parent), request)


def test_actual_work_policy_applies_to_default_route_and_revalidates(settings_install):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_CONNECTIONS=[
        {"kind": "openrouter", "name": "team", "api_key": "fixture-team"},
    ])
    ctx = ToolContext(repo_dir=path.parent, drive_root=path.parent, task_id="fixture-video-task")
    bare_read, bare_generate = (_READ.split("::", 1)[1], _GENERATE.split("::", 1)[1])
    save_serving_preference(_READ, {"data_collection": "deny"}, by="owner_words", drive_root=ctx.drive_root)
    set_work_route_choice(ctx, bare_read, {"zdr": True}, by="owner_words", basis={"text": "Require ZDR"})
    set_work_route_choice(ctx, bare_generate, {"zdr": True}, by="owner_words", basis={"text": "Require ZDR"})

    selected = video_routes.selected_video_route("read", ctx.drive_root, ctx=ctx)
    assert selected.policy == {"data_collection": "deny", "zdr": True}
    assert video_routes.resolve_video_route("read", _READ, ctx.drive_root, ctx=ctx) == selected
    listed = {route.model: route for route in video_routes.configured_video_routes("read", ctx.drive_root, ctx=ctx)}
    assert listed[_READ] == selected
    assert listed[f"openrouter@team::{bare_read}"].policy == {}
    assert video_routes.selected_video_route("generate", ctx.drive_root) is not None
    assert video_routes.selected_video_route("generate", ctx.drive_root, ctx=ctx) is None
    assert video_routes.resolve_video_route("generate", _GENERATE, ctx.drive_root, ctx=ctx) is None
    generations = {route.model for route in video_routes.configured_video_routes("generate", ctx.drive_root, ctx=ctx)}
    assert _GENERATE not in generations and f"openrouter@team::{bare_generate}" in generations

    set_work_route_choice(ctx, bare_read, {"only": ["Google"]}, by="owner_words", basis={"text": "Use Google"})
    later = video_routes.resolve_video_route("read", selected.model, ctx.drive_root, ctx=ctx)
    assert (later.identity, later.recipient) == (selected.identity, selected.recipient)
    assert later.policy == {"data_collection": "deny", "only": ["Google"]}
    set_work_route_choice(ctx, bare_generate, {"zdr": True}, by="mind")
    assert video_routes.selected_video_route("generate", ctx.drive_root, ctx=ctx).policy == {}


@pytest.mark.parametrize("operation,model", [("read", _READ), ("generate", _GENERATE)])
def test_video_composes_compatible_owner_constraints(settings_install, operation, model):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER=json.dumps({
        "data_collection": "allow", "only": ["Google", "Amazon Bedrock"], "ignore": ["Together"],
    }))
    ctx = ToolContext(repo_dir=path.parent, drive_root=path.parent, task_id="fixture-video-task")
    save_serving_preference(model, {"data_collection": "deny", "ignore": ["DeepInfra"]},
                            by="owner_words", drive_root=ctx.drive_root)
    set_work_route_choice(ctx, model, {"only": ["Google", "Azure"], "ignore": ["Fireworks", "together"]},
                          by="owner_words", basis={"text": "Narrow the video provider pool"})

    route = video_routes.selected_video_route(operation, ctx.drive_root, ctx=ctx)
    assert route.policy == {"data_collection": "deny", "only": ["Google"],
                            "ignore": ["DeepInfra", "Fireworks", "Together"]}
    assert video_routes.resolve_video_route(operation, model, ctx.drive_root, ctx=ctx) == route
    assert route in video_routes.configured_video_routes(operation, ctx.drive_root, ctx=ctx)


@pytest.mark.parametrize("work", [
    {"only": ["Azure"]}, {"ignore": ["Google"]}, {"data_collection": "allow"},
])
def test_video_refuses_empty_pool_or_relaxed_owner_floor(settings_install, work):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER=json.dumps({
        "data_collection": "deny", "only": ["Google"],
    }))
    ctx = ToolContext(repo_dir=path.parent, drive_root=path.parent, task_id="fixture-video-task")
    assert video_routes.selected_video_route("read", ctx.drive_root, ctx=ctx) is not None
    set_work_route_choice(ctx, _READ, work, by="owner_words", basis={"text": "Test conflicting policy"})

    assert video_routes.selected_video_route("read", ctx.drive_root, ctx=ctx) is None
    assert video_routes.resolve_video_route("read", _READ, ctx.drive_root, ctx=ctx) is None
    assert _READ not in {route.model for route in video_routes.configured_video_routes("read", ctx.drive_root, ctx=ctx)}


def test_video_uses_cached_names_for_selector_intersection(settings_install, monkeypatch):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER='{"only": ["Google"]}')
    save_serving_preference(_READ, {"only": ["google-vertex/global"]}, by="owner_words", drive_root=path.parent)

    def catalog(model, *, allow_live_fetch):
        assert model == _READ and allow_live_fetch is False
        return {"google-vertex/global": SimpleNamespace(source={"provider_name": "Google"})}, ""

    monkeypatch.setattr(video_routes, "read_openrouter_endpoint_catalog", catalog)
    assert video_routes.selected_video_route("read", path.parent).policy == {"only": ["google-vertex/global"]}
