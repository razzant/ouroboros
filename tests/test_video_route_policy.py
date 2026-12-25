"""Video generation uses the exact enabled API route and projects only public model evidence."""

import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import config, openrouter_attribution, provider_connections, video_routes
from ouroboros.gateways import video_api
from ouroboros.llm_route_options import with_work_route_options
from ouroboros.route_health import connection_revision_key
from ouroboros.serving_preferences import (
    record_observed_refusal, resolve_standing_layers_for_dispatch, save_serving_preference, set_work_route_choice,
)
from tests._safety_fixtures import settings_install as install_fixture

settings_install = install_fixture

_NEW = "fixture/new-video-99"
_MODEL = f"openrouter::{_NEW}"
_NAMED = f"openrouter@team::{_NEW}"
_GEMINI = "openai-compatible@google::gemini-omni-1.2-flash"
_GOOGLE_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
_OR_BASE = "https://openrouter.ai/api/v1"


def _save(path, **settings):
    before = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    plans = provider_connections.plan_connection_revisions(provider_connections.settings_snapshot(), before, settings)
    path.write_bytes(config.serialize_settings(settings).encode("utf-8"))
    provider_connections.record_connection_revisions(settings, plans["after"])


def _context(path):
    return SimpleNamespace(drive_root=path.parent, task_id="test-video-route", task_metadata={})


@pytest.fixture(autouse=True)
def no_provider_reads(monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("Unexpected provider request")

    monkeypatch.setattr(video_api, "request_json", unexpected)


def test_environment_only_route_binds_the_effective_credential_without_document(settings_install, monkeypatch):
    path = settings_install
    key = "fixture-environment-key-one"
    monkeypatch.setenv("OPENROUTER_API_KEY", key)
    assert not path.exists()
    first = video_routes.resolve_video_route(_MODEL, path.parent)
    assert first.model == _MODEL and first.wire_model == _NEW and first.backend == "openrouter"
    assert first.target["api_key"] == key and first.target["video_backend"] == first.backend
    assert first.identity[3] == first.payer[3] == ""
    assert first.recipient and key not in first.recipient and key not in repr(first)

    _save(path, TOTAL_BUDGET=301)
    saved = video_routes.resolve_video_route(_MODEL, path.parent, for_recovery=True)
    assert saved.identity[3].startswith("document:")
    assert (saved.payer, saved.recipient) == (first.payer, first.recipient)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-environment-key-two")
    second = video_routes.resolve_video_route(_MODEL, path.parent, for_recovery=True)
    assert (second.identity, second.payer) == (saved.identity, saved.payer)
    assert second.recipient != saved.recipient


def test_recovery_on_same_credential_survives_named_policy_revision_but_not_disabled_or_rotated_route(settings_install):
    path = settings_install
    row = {"kind": "openrouter", "name": "team", "api_key": "fixture-team-key"}
    _save(path, OPENROUTER_API_KEY="fixture-default-key", OUROBOROS_CONNECTIONS=[row])
    first = video_routes.resolve_video_route(_NAMED, path.parent)
    assert first.payer[3].startswith("api:openrouter@team#")
    assert video_routes.resolve_video_route(_MODEL, path.parent).recipient != first.recipient

    # Adding a create restriction changes the document's connection revision, not the key used for a GET.
    restricted = {**row, "provider_routing": {"zdr": True}}
    _save(path, OPENROUTER_API_KEY="fixture-default-key", OUROBOROS_CONNECTIONS=[restricted])
    assert video_routes.resolve_video_route(_NAMED, path.parent) is None
    rebound = video_routes.resolve_video_route(_NAMED, path.parent, for_recovery=True)
    assert rebound.payer[3] != first.payer[3]
    assert (rebound.payer[:3], rebound.recipient) == (first.payer[:3], first.recipient)

    _save(path, OPENROUTER_API_KEY="fixture-default-key", OUROBOROS_CONNECTIONS=[{**row, "enabled": False}])
    assert video_routes.resolve_video_route(_NAMED, path.parent, for_recovery=True) is None
    _save(path, OPENROUTER_API_KEY="fixture-default-key", OUROBOROS_CONNECTIONS=[{**row, "api_key": "fixture-rotated"}])
    rotated = video_routes.resolve_video_route(_NAMED, path.parent, for_recovery=True)
    assert rotated.payer[:3] == first.payer[:3] and rotated.recipient != first.recipient


def test_explicit_route_reuses_named_google_connection_and_never_falls_back(settings_install):
    path = settings_install
    _save(path, OPENAI_COMPATIBLE_BASE_URL=_GOOGLE_BASE, OPENAI_COMPATIBLE_API_KEY="fixture-default-google",
          OPENROUTER_API_KEY="fixture-api-key", OUROBOROS_CONNECTIONS=[
              {"kind": "openai-compatible", "name": "google", "api_key": "fixture-named-google", "base_url": _GOOGLE_BASE},
              {"kind": "openai-compatible", "name": "keyless", "base_url": _GOOGLE_BASE},
          ])
    future = "openai-compatible@google::fixture-new-native-id"
    route = video_routes.resolve_video_route(future, path.parent)
    assert (route.model, route.wire_model, route.target["api_key"], route.backend) == (
        future, "fixture-new-native-id", "fixture-named-google", "gemini")
    assert video_routes.resolve_video_route(f"openrouter@default::{_NEW}", path.parent).model == _MODEL
    for wrong_route in ("openai-compatible@keyless::future", "openai-compatible@missing::future", "openai::future"):
        assert video_routes.resolve_video_route(wrong_route, path.parent) is None
        row, = video_routes.discover_video_models(_context(path), wrong_route)["models"]
        assert row["availability"] == "unavailable" and row["generation"] is None


@pytest.mark.parametrize("selector", ["openrouter", _NEW, "openrouter::", "openrouter@Bad::future", "openrouter::\nfuture"])
def test_discovery_refuses_invalid_selector_before_fetch(settings_install, selector):
    _save(settings_install, OPENROUTER_API_KEY="fixture-default")
    with pytest.raises(ValueError):
        video_routes.discover_video_models(_context(settings_install), selector)


def test_video_composes_compatible_settings_standing_and_work_owner_constraints(settings_install, monkeypatch):
    monkeypatch.setattr(video_routes, "get_runtime_mode", lambda: "pro")
    path = settings_install
    # The flat setting stores JSON text; a connection row can store a mapping.
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER=json.dumps({
        "data_collection": "allow", "only": ["Google", "Amazon Bedrock"], "ignore": ["Together"],
    }), OUROBOROS_CONNECTIONS=[
        {"kind": "openrouter", "name": "team", "api_key": "fixture-team"},
        {"kind": "openrouter", "name": "team-azure", "api_key": "fixture-team-azure",
         "provider_routing": {"only": ["Azure"]}},
    ])
    ctx = _context(path)
    save_serving_preference(_MODEL, {"data_collection": "deny", "ignore": ["DeepInfra"]},
                            by="owner_words", drive_root=path.parent)
    set_work_route_choice(ctx, _NEW, {"only": ["Google", "Azure"], "ignore": ["Fireworks", "together"]},
                          by="owner_words", basis={"text": "Narrow the provider pool"})
    exact = video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx)
    assert exact.policy == {"data_collection": "deny", "only": ["Google"],
                            "ignore": ["DeepInfra", "Fireworks", "Together"]}
    assert video_routes.resolve_video_route(_NAMED, path.parent, ctx=ctx).policy == {
        "data_collection": "allow", "only": ["Amazon Bedrock", "Google"], "ignore": ["Together"]}
    assert video_routes.resolve_video_route(f"openrouter@team-azure::{_NEW}", path.parent, ctx=ctx).policy == {
        "data_collection": "allow", "only": ["Azure"], "ignore": ["Together"]}


@pytest.mark.parametrize("work", [
    {"only": ["Azure"]}, {"ignore": ["Google"]}, {"data_collection": "allow"},
    {"zdr": True}, {"allow_fallbacks": False}, {"max_price": {"completion": 1}}, {"sort": "price"},
])
@pytest.mark.parametrize("by", ["owner_words", "mind"])
def test_video_refuses_a_policy_it_cannot_honor(settings_install, monkeypatch, work, by):
    monkeypatch.setattr(video_routes, "get_runtime_mode", lambda: "pro")
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER='{"data_collection":"deny","only":["Google"]}')
    ctx = _context(path)
    before = video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx)
    assert before.policy["data_collection"] == "deny"
    set_work_route_choice(ctx, _MODEL, work, by=by, basis={"source": "chat", "cited": "Test policy"})
    assert video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx) is None
    # The current owner policy for creation does not rewrite the identity of an already submitted job.
    read = video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx, for_recovery=True)
    assert read.policy == {} and (read.identity, read.payer, read.recipient) == (before.identity, before.payer, before.recipient)


def test_video_is_not_sent_under_an_owner_rule_nobody_can_use(settings_install):
    path = settings_install
    for rule, served in (('{"data_collection":"deny"', False), ('{"data_collection":"deny"}', True)):  # a brace lost by hand
        _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER=rule)
        assert (video_routes.resolve_video_route(_MODEL, path.parent, ctx=_context(path)) is not None) is served


def test_video_standing_and_work_choices_reach_only_their_video_post(settings_install, monkeypatch):
    path = settings_install
    monkeypatch.setattr(video_routes, "get_runtime_mode", lambda: "pro")
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER='{"ignore":["Together"]}',
          OUROBOROS_CONNECTIONS=[{"kind": "openrouter", "name": "team", "api_key": "fixture-team"}])
    ctx = _context(path)
    save_serving_preference(_MODEL, {"data_collection": "deny"}, by="mind", drive_root=path.parent)
    set_work_route_choice(ctx, _NAMED, {"only": ["Azure"]})
    other_model = "openrouter::fixture/other-video"
    ctx.active_model = other_model  # a route choice here cannot select or constrain _MODEL
    set_work_route_choice(ctx, other_model, {"zdr": True})
    requests = []

    def handle(req):
        requests.append((req.method, str(req.url), req.headers["Authorization"], json.loads(req.content)))
        return httpx.Response(202, json={"id": "fixture-job", "status": "pending"})

    monkeypatch.setattr(video_api, "_client", lambda timeout: httpx.Client(
        transport=httpx.MockTransport(handle), timeout=timeout))

    def post(model):
        route = video_routes.resolve_video_route(model, path.parent, ctx=ctx)
        body = video_api.generation_body(route.target, route.wire_model, "Paper boat", duration=4,
                                         resolution="720p", aspect_ratio="16:9", provider_policy=route.policy)
        assert video_api.start_video(route.target, body)["status"] == "pending"

    post(_MODEL)
    post(_NAMED)
    set_work_route_choice(ctx, _MODEL, {"ignore": ["Fireworks"]})
    post(_MODEL)
    set_work_route_choice(ctx, _MODEL, {})
    post(_MODEL)
    body = {"model": _NEW, "prompt": "Paper boat", "duration": 4, "resolution": "720p", "aspect_ratio": "16:9"}
    assert requests == [("POST", f"{_OR_BASE}/videos", f"Bearer fixture-{account}", {**body, "provider": policy})
                        for account, policy in (
                            ("default", {"ignore": ["Together"], "data_collection": "deny"}),
                            ("team", {"ignore": ["Together"], "only": ["Azure"]}),
                            ("default", {"ignore": ["Fireworks", "Together"]}),
                            ("default", {"ignore": ["Together"]}),
                        )]
    assert video_routes.resolve_video_route(f"{_MODEL}:floor", path.parent, ctx=ctx) is None
    assert video_routes.resolve_video_route(f"{_MODEL}:nitro", path.parent, ctx=ctx) is None


def test_video_owner_override_keeps_privacy_in_effective_cyber_pro_only(settings_install, monkeypatch):
    path = settings_install
    monkeypatch.setattr(video_routes, "get_runtime_mode", lambda: "cyber_pro")
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER='{"data_collection":"deny","only":["Google"]}')
    ctx = _context(path)
    # The verified work binding suppresses a mind standing layer, and replaces only the inherited Settings pool axis.
    save_serving_preference(_MODEL, {"zdr": True}, by="mind", drive_root=path.parent)
    assert video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx) is None
    choice = set_work_route_choice(ctx, _MODEL, {"only": ["Azure"]}, by="owner_words",
                                   basis={"source": "chat", "cited": "Use Azure for this work"})
    expected = {"data_collection": "deny", "only": ["Azure"]}
    assert video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx).policy == expected
    ctx.task_metadata["runtime_mode_cap"] = "light"
    assert video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx) is None
    with with_work_route_options(choice.options, route=_MODEL, by=choice.by, runtime_mode="cyber_pro"):
        assert video_routes.resolve_video_route(_MODEL, path.parent).policy == expected
        assert video_routes.resolve_video_route(_MODEL, path.parent, ctx=ctx) is None
    with with_work_route_options(choice.options, route=_MODEL, by=choice.by, runtime_mode="light"):
        assert video_routes.resolve_video_route(_MODEL, path.parent) is None


def test_video_chat_refusal_cannot_shed_a_matching_standing_privacy_choice(settings_install):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_CONNECTIONS=[
        {"kind": "openrouter", "name": "team", "api_key": "fixture-team"},
    ])
    first = video_routes.resolve_video_route(_NAMED, path.parent)
    save_serving_preference(_NAMED, {"data_collection": "deny"}, by="mind", drive_root=path.parent)
    rev = connection_revision_key(_NAMED, dispatch_account=first.target.get("dispatch_account", ""),
                                  connection_document=first.target.get("connection_document", ""), use_local=False)
    assert rev and record_observed_refusal(_NAMED, connection_revision=rev, status=400, drive_root=path.parent)
    _, chat_layer, refusal = resolve_standing_layers_for_dispatch(_NAMED, path.parent, connection_revision=rev)
    assert chat_layer is None and refusal["connection_revision"] == rev
    assert video_routes.resolve_video_route(_NAMED, path.parent).policy == {"data_collection": "deny"}


def test_video_uses_cached_names_only_to_intersect_selectors(settings_install, monkeypatch):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_OR_PROVIDER='{"only":["Google"]}')
    save_serving_preference(_MODEL, {"only": ["google-vertex/global"]}, by="owner_words", drive_root=path.parent)

    def catalog(model, *, allow_live_fetch):
        assert model == _MODEL and allow_live_fetch is False
        return {"google-vertex/global": SimpleNamespace(source={"provider_name": "Google"})}, ""

    monkeypatch.setattr(video_routes, "read_openrouter_endpoint_catalog", catalog)
    assert video_routes.resolve_video_route(_MODEL, path.parent).policy == {"only": ["google-vertex/global"]}


def test_catalog_is_anonymous_grouped_and_returns_only_text_generation_hints(settings_install, monkeypatch):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_CONNECTIONS=[
        {"kind": "openrouter", "name": "team", "api_key": "fixture-team"},
        {"kind": "openrouter", "name": "off", "api_key": "fixture-disabled", "enabled": False},
        {"kind": "openai-compatible", "name": "google", "api_key": "fixture-google", "base_url": _GOOGLE_BASE},
    ])
    calls = []

    def get(method, url, headers, *, timeout_sec):
        calls.append((method, url, headers))
        assert 0 < timeout_sec <= 10
        return {"data": [{
            "id": _NEW, "required_input_modalities": ["text"], "supported_tasks": None,
            "supported_durations": [-1, 3, 8], "supported_resolutions": None, "supported_aspect_ratios": ["16:9"],
            "generate_audio": None, "output_modalities": [{"supported_parameters": {"generate_audio": {"type": "boolean"}}}],
            "pricing_skus": {"output_second_cents": "12", "video_tokens": "0.00001", "unparsed": "fixture-private"},
            "raw_headers": {"Authorization": "fixture-private"}, "polling_url": "https://example.invalid/ignored",
        }, {"id": "fixture/image-plus-text", "required_input_modalities": ["text", "image"]},
           {"id": "fixture/edit-only", "required_input_modalities": [], "supported_tasks": ["edit"]},
           {"id": "fixture/unknown", "required_input_modalities": None}]}

    monkeypatch.setattr(video_api, "request_json", get)
    ctx = _context(path)
    result = video_routes.discover_video_models(ctx)
    rows = {row["model"]: row for row in result["models"]}
    assert not result["errors"]
    assert set(rows) == {_MODEL, _NAMED, _GEMINI}
    assert calls == [("GET", f"{_OR_BASE}/videos/models", {})]
    public = rows[_MODEL]
    assert public["generation"] is True and public["availability"] == "unverified"
    assert public["parameters"] == {"duration_seconds": [3, 8], "resolutions": None, "aspect_ratios": ["16:9"],
                                    "generate_audio_default": None, "generate_audio_toggle": True}
    assert public["pricing"]["skus"] == {"output_second_cents": "12", "video_tokens": "0.00001"}
    assert public["pricing"]["cents_keys"] == ["output_second_cents"] and public["actual_cost_usd"] is None
    assert public["evidence"]["source"] == f"{_OR_BASE}/videos/models"
    assert "stores" in public["retention"] and "fixture-private" not in json.dumps(result)
    google = rows[_GEMINI]
    assert google["parameters"]["generate_audio_toggle"] is False and google["evidence"]["kind"] == "documentation"
    assert google["actual_cost_usd"] is None and "55 days" in google["retention"]
    assert result["max_collection_bytes"] == video_api.MAX_VIDEO_BYTES and "foreground" in result["limitations"]
    for slug, expected in (("image-plus-text", False), ("edit-only", False), ("unknown", None), ("unlisted", None)):
        row, = video_routes.discover_video_models(ctx, f"openrouter@team::fixture/{slug}")["models"]
        assert row["generation"] is expected
        assert row["availability"] == ("unavailable" if expected is False else "unverified")
    assert len(calls) == 5 and all(call == calls[0] for call in calls)

    # A busy first connection must not hide later routes, including a direct Gemini account.
    rows = [{"id": f"fixture/model-{i}", "required_input_modalities": ["text"]} for i in range(55)]
    monkeypatch.setattr(video_api, "request_json", lambda *a, **k: {"data": rows})
    assert {item["model"] for item in video_routes.discover_video_models(ctx)["models"]} == {
        _GEMINI, *(f"{source}::{row['id']}" for source in ("openrouter", "openrouter@team") for row in rows)}


def test_catalog_failure_leaves_an_explicit_connected_model_unknown(settings_install, monkeypatch):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default")

    def unavailable(*_args, **_kwargs):
        error = video_api.VideoAPIError("VIDEO_PROVIDER_REJECTED", "private wording", status_code=403)
        error.body = {"key": "private body"}
        raise error

    monkeypatch.setattr(video_api, "request_json", unavailable)
    result = video_routes.discover_video_models(_context(path), _MODEL)
    row, = result["models"]
    assert row["model"] == _MODEL and row["generation"] is None and row["pricing"] is None
    assert row["availability"] == "unverified" and row["evidence"]["http_status"] == 403
    assert result["errors"][0]["code"] == "VIDEO_CATALOG_UNAVAILABLE" and "private" not in json.dumps(result)
    assert video_routes.resolve_video_route(_MODEL, path.parent).model == _MODEL


def test_catalog_fetches_each_official_origin_once_and_refuses_other_origins(settings_install, monkeypatch):
    path = settings_install
    _save(path, OPENROUTER_API_KEY="fixture-default", OUROBOROS_CONNECTIONS=[
        {"kind": "openrouter", "name": "team", "api_key": "fixture-team"},
        {"kind": "openai-compatible", "name": "private", "api_key": "fixture-other", "base_url": "https://localhost/v1"},
    ])
    european_base = "https://eu.openrouter.ai/api/v1"
    monkeypatch.setattr(openrouter_attribution, "OPENROUTER_BASE_URL", european_base + "/")
    calls = []

    def get(method, url, headers, **_):
        assert method == "GET" and headers == {}
        calls.append(url)
        return {"data": [{"id": _NEW, "required_input_modalities": []}]}

    monkeypatch.setattr(video_api, "request_json", get)
    result = video_routes.discover_video_models(_context(path))
    assert set(calls) == {f"{base}/videos/models" for base in (_OR_BASE, european_base)} and len(calls) == 2
    assert {row["model"] for row in result["models"]} == {_MODEL, _NAMED}

    # The live call ends during the first fetch. Its other regional request must not start.
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.owner_pause import call_end_reader

    calls.clear()
    ctx = _context(path)
    with call_end_reader(ctx, lambda: "the call's end" if calls else None):
        with pytest.raises(PhysicalDispatchInterrupted) as stopped:
            video_routes.discover_video_models(ctx)
    assert stopped.value.control_reason == "the call's end" and len(calls) == 1

    calls.clear()
    monkeypatch.setattr(openrouter_attribution, "OPENROUTER_BASE_URL", "https://openrouter.ai.example.invalid/api/v1")
    result = video_routes.discover_video_models(_context(path), _MODEL)
    assert not calls and result["models"][0]["availability"] == "unavailable"
    assert video_routes.resolve_video_route(_MODEL, path.parent) is None
    assert video_routes.resolve_video_route(_NAMED, path.parent) is not None
