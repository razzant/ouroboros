"""#1520: a catalog's image-input statement belongs to the key that read it.

Saved discovery -> durable evidence -> resolver -> Auto send copy, with a synthetic endpoint
whose catalog depends on the key in the request. Another key at the same endpoint reads
unknown (pixels go) without another request; aliases of one key and endpoint share; the
OpenRouter catalog stays public while a refusal keeps its own key; keyless endpoints keep
working. Fixture keys only; no live provider.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import threading
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import capability_evidence as evidence, vision_routing as vision
from ouroboros.gateway import models
from tests.test_saved_catalog_image_input import assert_auto, configure, discover

KEY_A, KEY_B, KEY_C = "fixture-key-alpha", "fixture-key-beta", "fixture-key-gamma"
ENDPOINT = "https://compat.invalid/v1"
SEES = {"architecture": {"input_modalities": ["text", "image"]}}
BLIND = {"architecture": {"input_modalities": ["text"]}}


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """Saved discovery against an endpoint whose answer depends on the request's key (or path, keyless)."""
    state = SimpleNamespace(answers={}, requests=[], recorded=[], hold=None, root=tmp_path,
                            observed=datetime(2026, 10, 27, tzinfo=timezone.utc), released=threading.Event())
    monkeypatch.setattr(evidence, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(vision, "utc_now_iso", lambda: state.observed.isoformat())
    monkeypatch.setattr(evidence, "utc_now", lambda: state.observed)
    monkeypatch.setenv("OUROBOROS_IMAGE_INPUT_MODE", "auto")
    monkeypatch.setattr(models, "_subscription_model_catalog", lambda *args: {"items": [], "errors": []})
    original_client, original_record = httpx.AsyncClient, vision.record_catalog_image_input

    def record(*args, **kwargs):  # observes the completion order; the write itself is the real one
        original_record(*args, **kwargs)
        state.recorded.append(kwargs.get("api_key", ""))
        state.released.set()  # the held response may now complete: completion order is forced

    async def respond(request):
        key = request.headers.get("authorization", "").removeprefix("Bearer ")
        state.requests.append(key or request.url.path)
        if state.hold and key == state.hold[1]:  # this response waits until the other one is recorded
            await asyncio.to_thread(state.released.wait, 10)
        return httpx.Response(200, json={"data": deepcopy(state.answers.get(key or request.url.path, []))})

    monkeypatch.setattr(vision, "record_catalog_image_input", record)
    monkeypatch.setattr(models.httpx, "AsyncClient",
                        lambda **kwargs: original_client(transport=httpx.MockTransport(respond), **kwargs))
    return state


def _rows(*rows):
    return json.dumps([{"kind": "openai-compatible", **row} for row in rows])


def _store_text(root):
    return evidence._store_path(root).read_text(encoding="utf-8")


@pytest.mark.parametrize("first", ["alpha", "beta"])
def test_two_keys_on_one_endpoint_keep_their_own_statements_in_either_completion_order(gateway, monkeypatch, first):
    configure(monkeypatch, {"OUROBOROS_CONNECTIONS": _rows({"name": "alpha", "api_key": KEY_A, "base_url": ENDPOINT},
                                                           {"name": "beta", "api_key": KEY_B, "base_url": ENDPOINT})})
    gateway.answers = {KEY_A: [{"id": "m", **BLIND}], KEY_B: [{"id": "m", **SEES}]}
    gateway.hold = (KEY_A, KEY_B) if first == "alpha" else (KEY_B, KEY_A)
    discover()
    assert len(gateway.requests) == 2
    assert_auto("openai-compatible@alpha::m", False)  # its own catalog says no: caption up front
    assert_auto("openai-compatible@beta::m", True)    # the other key's yes is not overwritten
    assert gateway.recorded == list(gateway.hold)     # in the forced completion order
    assert KEY_A not in _store_text(gateway.root) and KEY_B not in _store_text(gateway.root)
    assert len(gateway.requests) == 2


def test_a_rotated_key_reads_unknown_without_a_read_while_aliases_of_one_key_share(gateway, monkeypatch):
    settings = {"OPENAI_COMPATIBLE_BASE_URL": ENDPOINT, "OPENAI_COMPATIBLE_API_KEY": KEY_A,
                "OUROBOROS_CONNECTIONS": _rows({"name": "alias", "api_key": KEY_A, "base_url": ENDPOINT + "/"},
                                               {"name": "beta", "api_key": KEY_B, "base_url": ENDPOINT})}
    configure(monkeypatch, settings)
    gateway.answers = {KEY_A: [{"id": "m", **BLIND}], KEY_B: [{"id": "m", **SEES}]}
    discover()
    reads = len(gateway.requests)
    assert reads == 3
    assert_auto("openai-compatible::m", False)
    assert_auto("openai-compatible@alias::m", False)  # same key and endpoint, another name: one fact
    assert_auto("openai-compatible@beta::m", True)

    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", KEY_C)  # the owner replaces the built-in key
    assert_auto("openai-compatible::m", None)  # unknown, so pixels go; never another key's "no"
    assert_auto("openai-compatible@alias::m", False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", KEY_A)  # switching back finds its own fresh fact
    assert_auto("openai-compatible::m", False)
    assert len(gateway.requests) == reads

    gateway.observed += timedelta(hours=24, seconds=1)  # the 24-hour freshness is unchanged
    assert_auto("openai-compatible::m", None)
    assert_auto("openai-compatible@beta::m", None)
    assert not any(key in _store_text(gateway.root) for key in (KEY_A, KEY_B, KEY_C))


def test_openrouter_catalog_failure_preserves_the_last_good_read(gateway, monkeypatch):
    import requests

    from ouroboros.llm import LLMClient
    from ouroboros.llm_capability_policy import recorded_openrouter_catalog
    from tests._shared import _PROVIDER_CATALOG_PRISTINE, _restore_provider_catalog

    row = {"id": "vendor/m", **SEES, "context_length": 80000, "supported_parameters": ["tools"],
           "top_provider": {"max_completion_tokens": 4096},
           "pricing": {"prompt": "0.000001", "completion": "0.000003"}}
    answer = SimpleNamespace(status_code=200, json=lambda: {"data": [row]})
    monkeypatch.setattr(requests, "get", lambda *a, **k: answer)
    _restore_provider_catalog(LLMClient, _PROVIDER_CATALOG_PRISTINE)
    try:
        LLMClient._read_openrouter_catalogue()
        before = _store_text(gateway.root)
        catalog = recorded_openrouter_catalog()
        assert catalog[0]["vendor/m"]["context_length"] == 80000
        assert gateway.recorded == [""]
        for payload in ({"error": "refused"}, {"error": "refused", "data": [{"id": "other/m"}]},
                        {"error": 0, "data": [row]}, {"error": {}, "data": [row]},
                        {}, {"data": None}, {"data": [{"name": "no ID"}]},
                        {"data": [{"id": "other/m", "supported_parameters": ["temperature"]},
                                  {"id": "vendor/m", "supported_parameters": [{}]}]}):
            answer.json = lambda: payload
            LLMClient._read_openrouter_catalogue()
            assert LLMClient._CAPABILITIES_FETCH_OK is False and LLMClient._CAPABILITIES_FAILED_AT
            assert LLMClient._CONTEXT_LENGTH_CACHE == {"vendor/m": 80000}
            assert LLMClient._SUPPORTED_PARAMS_CACHE == {"vendor/m": {"tools"}}
            assert recorded_openrouter_catalog() == catalog
            assert _store_text(gateway.root) == before
            assert gateway.recorded == [""]
        # Next good read with false/empty error, padded id, and non-dict top_provider refreshes caches and evidence.
        answer.json = lambda: {"error": False, "data": [{
            "id": " vendor/m ", **BLIND, "context_length": 128000,
            "supported_parameters": ["tools", "reasoning"], "top_provider": "invalid",
            "pricing": {"prompt": "0.000002", "completion": "0.000006"},
        }]}
        LLMClient._read_openrouter_catalogue()
        assert LLMClient._CAPABILITIES_FETCH_OK is True and LLMClient._CAPABILITIES_FAILED_AT == ""
        assert LLMClient._CONTEXT_LENGTH_CACHE == {"vendor/m": 128000}
        assert LLMClient._SUPPORTED_PARAMS_CACHE == {"vendor/m": {"tools", "reasoning"}}
        assert recorded_openrouter_catalog()[0]["vendor/m"]["context_length"] == 128000
        assert recorded_openrouter_catalog()[0]["vendor/m"]["pricing"]["prompt"] == "0.000002"
        assert vision.route_image_input("openrouter::vendor/m").verdict is False
        limits = json.loads(_store_text(gateway.root))["response_limits"]  # a malformed top_provider keeps the maximum
        assert {record["max_output_tokens"] for record in limits.values()} == {4096}
    finally:
        _restore_provider_catalog(LLMClient, _PROVIDER_CATALOG_PRISTINE)


def test_direct_image_evidence_record_normalizes_padded_id_and_blank_id_name_fallback(gateway, monkeypatch):
    configure(monkeypatch, {"OUROBOROS_CONNECTIONS": _rows({"name": "custom", "api_key": KEY_A, "base_url": ENDPOINT})})
    vision.record_catalog_image_input("openai-compatible", ENDPOINT, [{"id": "  ", "name": " m ", **SEES}],
                                      source="direct test", api_key=KEY_A)
    assert vision.route_image_input("openai-compatible@custom::m").verdict is True


def test_the_model_list_keeps_image_evidence_for_a_row_named_without_an_id(gateway, monkeypatch):
    configure(monkeypatch, {"OUROBOROS_CONNECTIONS": _rows({"name": "custom", "api_key": KEY_A, "base_url": ENDPOINT})})
    # The server-window read stores a name-only model's refusal; the model list reads the same key and scope next.
    vision.record_catalog_image_input("openai-compatible", ENDPOINT, [{"id": "", "name": "m", **BLIND}],
                                      source="server window", api_key=KEY_A)
    assert vision.route_image_input("openai-compatible@custom::m").verdict is False
    gateway.answers = {KEY_A: [{"id": "other", **SEES}, {"id": " ", "name": "m", **BLIND}]}
    discover()
    assert vision.route_image_input("openai-compatible@custom::m").verdict is False  # not erased: Auto sends no pixels
    assert vision.route_image_input("openai-compatible@custom::other").verdict is True


def test_openrouter_catalog_stays_public_while_its_refusals_keep_their_key(gateway, monkeypatch):
    import requests

    from ouroboros.llm import LLMClient
    from tests._shared import _PROVIDER_CATALOG_PRISTINE, _restore_provider_catalog

    configure(monkeypatch, {"OPENROUTER_API_KEY": KEY_A, "OUROBOROS_CONNECTIONS": json.dumps([
        {"kind": "openrouter", "name": "byok", "api_key": KEY_B, "provider_routing": "repro"}])})
    catalogue = {"data": [{"id": "vendor/blind", **BLIND}, {"id": "vendor/sees", **SEES}]}
    answer = SimpleNamespace(status_code=200, json=lambda: catalogue)
    sent = []
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: sent.append(kwargs.get("headers")) or answer)
    _restore_provider_catalog(LLMClient, _PROVIDER_CATALOG_PRISTINE)
    try:
        LLMClient._read_openrouter_catalogue()  # the real public catalog read and its producer
        assert sent == [None] and gateway.recorded == [""]
        for model in ("vendor/blind", "openrouter::vendor/blind", "openrouter@byok::vendor/blind"):
            assert_auto(model, False)
        assert_auto("openrouter@byok::vendor/sees", True)
        monkeypatch.setenv("OPENROUTER_API_KEY", KEY_C)
        assert_auto("vendor/blind", False)  # a public statement serves any key
    finally:
        _restore_provider_catalog(LLMClient, _PROVIDER_CATALOG_PRISTINE)

    # A refusal observes one authenticated request: another key or connection is another route.
    keyed_c = vision.image_route_key("vendor/blind")
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY_A)
    keyed_a, named = vision.image_route_key("vendor/blind"), vision.image_route_key("openrouter@byok::vendor/blind")
    assert all("|" in key for key in (keyed_a, keyed_c, named))
    assert len({keyed_a, keyed_c, named}) == 3
    target = LLMClient()._resolve_remote_target("vendor/blind")
    assert vision.image_route_scope(target) == vision.image_route_scope(dict(target, api_key=KEY_C))
    assert vision.image_route_scope(target, catalog=False) != vision.image_route_scope(
        dict(target, api_key=KEY_C), catalog=False)


ROWS = [{"id": "vendor/sees", "input_modalities": ["text", "image", "video", "file"]},
       {"id": "vendor/blind", "input_modalities": ["text"]}]
RELAY = "https://relay.invalid/api/v1/"


def _stated(model):
    return (vision.route_image_input(model).verdict, vision.route_media_input(model, "video").verdict,
            vision.route_media_input(model, "audio").verdict)


def test_the_public_openrouter_catalog_serves_every_saved_key_under_one_record(gateway, monkeypatch):
    """The picker's ``/models`` read of a saved OpenRouter connection (the built-in key or a named one) records image, video,
    audio and file input under the public API's one scope, the scope the keyless boot read uses: another key, another
    connection and a key saved later read it without another request. A draft's read records nothing; no key reaches the
    record."""
    settings = {"OPENROUTER_API_KEY": KEY_A, "OUROBOROS_CONNECTIONS": json.dumps([
        {"kind": "openrouter", "name": "named", "api_key": KEY_B}])}
    configure(monkeypatch, settings)
    gateway.answers = {KEY_A: ROWS, KEY_B: ROWS}
    discover()
    assert sorted(gateway.requests) == sorted((KEY_A, KEY_B)) and sorted(gateway.recorded) == sorted((KEY_A, KEY_B))
    assert len(evidence._read(gateway.root)[vision.EVIDENCE_NAMESPACE]) == 1
    for model in ("openrouter::vendor/sees", "openrouter@named::vendor/sees"):
        assert vision.route_image_input(model).verdict is True
        for kind, stated in (("video", True), ("audio", False), ("file", True)):
            fact = vision.route_media_input(model, kind)
            assert (fact.verdict, fact.source) == (stated, "the OpenRouter /models catalog")
    for model in ("openrouter::vendor/blind", "openrouter@named::vendor/blind"):
        assert vision.route_image_input(model).verdict is False
        assert vision.route_media_input(model, "video").verdict is False
    reads = len(gateway.requests)

    monkeypatch.setenv("OPENROUTER_API_KEY", KEY_C)  # a statement of the public catalog serves every key
    assert _stated("openrouter@named::vendor/sees") == _stated("openrouter::vendor/sees") == (True, True, False)
    before = _store_text(gateway.root)
    draft = {**settings, "OUROBOROS_CONNECTIONS": json.dumps([  # the same endpoint under a key typed, not saved
        {"kind": "openrouter", "name": "named", "api_key": KEY_C}])}
    asyncio.run(models.draft_catalog(settings, draft, {KEY_C}, provider_id="openrouter@named"))  # a draft: no write
    assert len(gateway.requests) == reads + 1 and _store_text(gateway.root) == before
    assert all(key not in _store_text(gateway.root) for key in (KEY_A, KEY_B, KEY_C))


def test_two_keys_of_a_private_openrouter_endpoint_keep_their_own_statements(gateway, monkeypatch):
    """An endpoint of OpenRouter's kind that is not its public API may answer each account differently, so its catalog
    statement is the key's own, as a compatible endpoint's is. The private address is the built-in connection's endpoint
    (``OPENROUTER_BASE_URL``): discovery reads it with the saved key, and a route sending another key to the same
    address keeps that key's own statement. A key that read nothing there reads no other key's "no"."""
    from ouroboros import openrouter_attribution
    from ouroboros.llm import LLMClient

    sees, blind = [[{"id": "vendor/m", "input_modalities": ["text", "image", "video"]}],
                   [{"id": "vendor/m", "input_modalities": ["text"]}]]  # each key's own catalog
    gateway.answers = {KEY_A: blind, KEY_B: sees}
    monkeypatch.setattr(openrouter_attribution, "OPENROUTER_BASE_URL", RELAY)
    configure(monkeypatch, {"OPENROUTER_API_KEY": KEY_A})
    discover()
    reads = len(gateway.requests)
    assert gateway.recorded == [KEY_A]
    assert _stated("openrouter::vendor/m") == (False, False, False)  # the saved key's catalog: text only

    other = LLMClient(api_key=KEY_B)._resolve_remote_target("vendor/m")  # another account at the same address
    assert (other["base_url"], other["api_key"]) == (RELAY, KEY_B)
    asyncio.run(models._connection_loader("openrouter", other, True)(models.httpx.AsyncClient()))  # its own read
    assert gateway.recorded == [KEY_A, KEY_B] and len(gateway.requests) == reads + 1
    saved, others = vision.image_route_scope(dict(other, api_key=KEY_A)), vision.image_route_scope(other)
    records = evidence._read(gateway.root)[vision.EVIDENCE_NAMESPACE]
    assert set(records) == {saved, others}  # two statements of one address; neither replaced the other
    assert (records[others]["media"], records[saved]["media"]) == ({"vendor/m": ["video"]}, {"vendor/m": []})
    assert _stated("openrouter::vendor/m") == (False, False, False)  # the saved key still reads its own

    monkeypatch.setenv("OPENROUTER_API_KEY", KEY_C)  # saved later: it read nothing here
    assert _stated("openrouter::vendor/m") == (None, None, None)
    assert len(gateway.requests) == reads + 1  # unknown, so pixels go; nothing is fetched

    public = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}
    assert vision.image_route_scope(dict(public, api_key=KEY_A)) == vision.image_route_scope(public)  # one public record
    assert others not in {saved, vision.image_route_scope(public)}
    assert all(key not in _store_text(gateway.root) for key in (KEY_A, KEY_B, KEY_C))


def test_an_unparseable_endpoint_keeps_its_refusal_and_the_caption_choice_moves_on(gateway, monkeypatch):
    """``urlsplit`` cannot parse ``http://[::1``, so that route has no image scope. Its refusal key falls
    back to the model alone (``image_route_key``'s existing boundary) on record and lookup alike, and
    choosing a caption route goes on to another route instead of failing the whole projection."""
    broken, other = "openai-compatible::m", "openai-compatible@beta::m"
    configure(monkeypatch, {"OPENAI_COMPATIBLE_BASE_URL": "http://[::1", "OPENAI_COMPATIBLE_API_KEY": KEY_A,
                            "OUROBOROS_CONNECTIONS": _rows({"name": "beta", "api_key": KEY_B, "base_url": ENDPOINT})})
    with pytest.raises(ValueError):
        vision.image_route_scope({"provider": "openai-compatible", "base_url": "http://[::1", "api_key": KEY_A})
    assert vision.image_route_key(broken) == broken
    assert "|" in vision.image_route_key(other)  # the other route keeps its own scoped key
    usage, digest, facts = {}, "d" * 64, {"status": 400, "message": "image rejected"}
    vision.record_image_refusal(usage, broken, [digest], facts)
    assert list(usage[vision.REFUSED_IMAGES_KEY]) == [broken]
    refused = vision.refusal_check(usage, [digest])
    assert refused(broken) == vision.refusal_words(facts) and refused(other) == ""
    assert vision.choose_image_model([broken], [other], refused=refused) == (
        other, [(broken, vision.refusal_words(facts))])
    assert gateway.requests == []


def test_keyless_endpoints_work_and_path_case_names_another_endpoint(gateway, monkeypatch):
    upper, lower = "https://compat.invalid/Tenant/v1", "https://compat.invalid/tenant/v1"
    configure(monkeypatch, {"OUROBOROS_CONNECTIONS": _rows({"name": "upper", "base_url": upper},
                                                           {"name": "lower", "base_url": lower})})
    gateway.answers = {"/Tenant/v1/models": [{"id": "m", **BLIND}], "/tenant/v1/models": [{"id": "m", **SEES}]}
    discover()
    assert sorted(gateway.requests) == ["/Tenant/v1/models", "/tenant/v1/models"]
    assert_auto("openai-compatible@upper::m", False)
    assert_auto("openai-compatible@lower::m", True)
    scope = vision.image_route_scope
    assert scope({"provider": "openai-compatible", "base_url": "HTTPS://COMPAT.invalid/Tenant/v1/"}) == scope(
        {"provider": "openai-compatible", "base_url": upper})  # scheme and host fold, the path does not
    assert scope({"provider": "openai-compatible", "base_url": upper}) != scope(
        {"provider": "openai-compatible", "base_url": lower})


def test_a_legacy_accountless_record_no_longer_answers_a_keyed_route(gateway, monkeypatch):
    legacy = sha256(json.dumps({"provider": "openai-compatible", "endpoint": ENDPOINT, "surface": "chat.completions",
                                "routing": {}, "account": ""}, sort_keys=True).encode()).hexdigest()[:24]
    assert legacy == vision.image_route_scope({"provider": "openai-compatible", "base_url": ENDPOINT})
    evidence._store_evidence(gateway.root, vision.EVIDENCE_NAMESPACE, legacy, {
        "source": "a record written before #1520", "observed_at": gateway.observed.isoformat(),
        "models": {"m": False}})
    configure(monkeypatch, {"OPENAI_COMPATIBLE_BASE_URL": ENDPOINT, "OPENAI_COMPATIBLE_API_KEY": KEY_A})
    assert_auto("openai-compatible::m", None)  # keyed: unknown, pixels go, nothing is fetched
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "")
    assert_auto("openai-compatible::m", False)  # keyless identity is unchanged, so its record still holds
    assert gateway.requests == []


@pytest.mark.parametrize("explicit", [None, ""])
def test_the_metadata_probe_records_under_the_key_its_request_sent(gateway, monkeypatch, explicit):
    """Resolved before the request (``None``) or explicitly unauthenticated (``""``); a settings change
    while the response is in flight never rebinds the observation."""
    configure(monkeypatch, {"OPENAI_COMPATIBLE_BASE_URL": ENDPOINT, "OPENAI_COMPATIBLE_API_KEY": KEY_A})
    sent = []

    def get(url, headers=None, **_kwargs):
        sent.append(dict(headers or {}))
        sidecar = evidence._store_path(gateway.root).with_name("capability_evidence.json.lock")
        assert not sidecar.exists()  # the network read runs outside any store transaction
        monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", KEY_B)  # the owner saves another key meanwhile
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"data": [{"id": "m", **BLIND}]})

    monkeypatch.setattr(httpx, "get", get)
    evidence._openai_compatible_metadata_window("openai-compatible::m", ENDPOINT, True, explicit,
                                                provider="openai-compatible", evidence_root=gateway.root)
    assert sent == ([{"Authorization": f"Bearer {KEY_A}"}] if explicit is None else [{}])
    assert_auto("openai-compatible::m", None)  # KEY_B never read this catalog
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", KEY_A)
    assert_auto("openai-compatible::m", False if explicit is None else None)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "")
    assert_auto("openai-compatible::m", None if explicit is None else False)
    assert gateway.recorded == [KEY_A if explicit is None else ""]
