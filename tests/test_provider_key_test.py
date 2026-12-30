"""One-shot Settings provider-readiness probe."""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import asyncio
import copy
import json
import types

import httpx
from tests._ollama import install_http as install_http
import pytest

import ouroboros.gateway.models as provider_api
from ouroboros.llm import LLMClient
from ouroboros.provider_models import AIMLAPI_BASE_URL, ALL_PROVIDER_CREDENTIAL_KEYS
from ouroboros.usage_accounting import current_usage_scope
from tests._usage_store_testing import ledger_rows
from tests._safety_fixtures import settings_install as install_fixture

install = install_fixture


class _Request:
    def __init__(self, payload):
        self.payload = payload

    async def json(self):
        return self.payload


class _Completion:
    def __init__(self, payload=None):
        self.payload = payload or {
            "choices": [{"message": {"role": "assistant", "content": "not literally OK"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.001},
        }

    def model_dump(self):
        return copy.deepcopy(self.payload)


class _Remote:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.timeouts = []
        self.closed = False
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self.create),
        )

    def with_options(self, **kwargs):
        self.timeouts.append(kwargs.get("timeout"))
        return self

    def create(self, **payload):
        self.calls.append(payload)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self):
        self.closed = True


def _post(payload):
    response = asyncio.run(provider_api.api_provider_test(_Request(payload)))
    return response.status_code, json.loads(response.body.decode("utf-8"))


@pytest.mark.parametrize('connection, setting, base, native, key', [
    ('', 'openrouter::openai::foo', 'https://gateway.invalid/Tenant', 'openai::foo', 'fixture-gateway-key'),
    ('', 'openrouter::claude-native', 'https://gateway.invalid/Tenant', 'claude-native', 'fixture-gateway-key'),
    ('', 'vendor/model', 'https://gateway.invalid/Tenant', 'vendor/model', 'fixture-gateway-key'),
    ('published', 'openrouter@published::vendor/model', 'https://openrouter.ai/api/v1', 'vendor/model', 'fixture-public-key'),
])
def test_provider_test_preserves_the_openrouter_binding_on_wire(install, monkeypatch, connection, setting, base, native, key):
    from ouroboros import net_transport, openrouter_attribution

    document = {
        'OUROBOROS_MODEL': setting,
        'OPENROUTER_API_KEY': 'fixture-gateway-key', 'OPENAI_API_KEY': 'fixture-unselected-key',
        'OUROBOROS_CONNECTIONS': [{'kind': 'openrouter', 'name': 'published', 'api_key': 'fixture-public-key'}],
    }
    install.write_text(json.dumps(document))
    before = install.read_bytes()
    monkeypatch.setattr(openrouter_attribution, 'OPENROUTER_BASE_URL', 'https://gateway.invalid/Tenant')
    observed = []

    def answer(request):
        observed.append((str(request.url), json.loads(request.content)['model'], request.headers['Authorization']))
        return httpx.Response(200, json={'object': 'chat.completion', 'choices': [
            {'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'OK'}}]})

    transport = httpx.MockTransport(answer)
    monkeypatch.setattr(net_transport, 'keepalive_http_client', lambda **_kwargs: httpx.Client(transport=transport))
    status, body = _post({'provider_id': 'openrouter', **({'connection': connection} if connection else {})})
    assert observed == [(base + '/chat/completions', native, f'Bearer {key}')]
    assert status == 200 and body == {'ok': True}
    assert install.read_bytes() == before


@pytest.mark.parametrize("hold_named_connection", [False, True])
def test_provider_test_bounds_its_slot_wait_then_sends_once(install, monkeypatch, tmp_path, hold_named_connection):
    import time

    from ouroboros import model_concurrency as mc

    model = 'openrouter::vendor/model'
    settings = {'OPENROUTER_API_KEY': 'fixture', 'OUROBOROS_MODEL_MAX_CONCURRENCY': 1,
                'OUROBOROS_CONNECTIONS': [{'kind': 'openrouter', 'name': 'another-name', 'api_key': 'fixture'}]}
    install.write_text(json.dumps(settings))
    client, remote = LLMClient(), _Remote([_Completion()])
    monkeypatch.setattr(client, '_new_remote_client', lambda target: remote)
    monkeypatch.setattr(mc, '_queue_root', lambda: tmp_path / 'slots')
    holder = 'openrouter@another-name::vendor/model' if hold_named_connection else model
    target = client._resolve_remote_target(holder, settings=settings)
    # A finite outer guard so a regression cannot leave the test waiting for its own holders.
    with mc.model_call_slot(target['usage_model'], route=target):
        guard = time.time() + 4
        with mc.model_call_scope(model, deadline_ts=guard):
            result = client.probe_provider_readiness(model, settings=settings, timeout=0.25)
        assert time.time() < guard, 'Test did not supply its own admission deadline'
        assert result['exception_type'] == 'ModelSlotTimeout' and not result['ok']
        assert 'not sent' in result['error'] and remote.closed and not remote.calls
        assert not list((tmp_path / 'slots').glob('*/*.ticket'))
    assert client.probe_provider_readiness(model, settings=settings)['ok']
    assert len(remote.calls) == 1 and remote.calls[0]['model'] == 'vendor/model'
    assert remote.timeouts == [20.0] and not list((tmp_path / 'slots').glob('*/*.slot'))


@pytest.mark.parametrize('cap', ['', 0])
def test_uncapped_test_still_checks_its_deadline_after_accounting(install, monkeypatch, tmp_path, cap):
    from ouroboros import llm_attempt
    from ouroboros import model_concurrency as slots

    settings = {'OPENROUTER_API_KEY': 'fixture', 'OUROBOROS_MODEL_MAX_CONCURRENCY': cap}
    install.write_text(json.dumps(settings))
    clock = _probe_queue_clock(monkeypatch)
    client, peer = LLMClient(), _Remote([_Completion(), _Completion()])
    monkeypatch.setattr(client, '_new_remote_client', lambda target: peer)
    monkeypatch.setattr(slots, '_queue_root', lambda: tmp_path / 'slots')

    def after_accounting(request, send, **_options):
        clock.sleep(0.25)
        return send()

    monkeypatch.setattr(llm_attempt, 'execute_physical_attempt', after_accounting)
    expired = client.probe_provider_readiness('vendor/model', settings=settings, timeout=0.2)
    assert not peer.calls and 'The request was not sent' in expired['error']
    assert 'slot wait' not in expired['error'] and not (tmp_path / 'slots').exists()
    assert client.probe_provider_readiness('vendor/model', settings=settings, timeout=0.5)['ok']
    assert peer.timeouts == [0.5] and not (tmp_path / 'slots').exists()


def _bypass_accounting(monkeypatch):
    # The v7 split moved the candidate executor out of llm.py: `_execute_candidate`
    # lives in llm_attempt.py and reads `execute_physical_attempt` from THAT module,
    # so patching the name llm.py merely re-exports would be a dead patch that never
    # intercepts anything. Same seam, named at its owner.
    import ouroboros.llm_attempt as llm_attempt

    observed = []

    def execute(request, send, **_options):
        observed.append((request, current_usage_scope()))
        return send()

    monkeypatch.setattr(llm_attempt, "execute_physical_attempt", execute)
    return observed


@pytest.mark.parametrize("slot", ["safety", "light", "main"])
@pytest.mark.parametrize("consumer", ["credential-plan", "provider-test"])
def test_safety_routes_reach_credential_plan_and_provider_test_without_losing_inheritance(install, monkeypatch, slot, consumer):
    from ouroboros import config
    from ouroboros.model_slots import get_safety_model
    from ouroboros.provider_models import declared_model_settings, provider_credential_plan
    from ouroboros.settings_integrity import TaskSettingsSnapshot, task_settings_scope

    route = "zai::owner-checker"
    document = {
        "OPENAI_API_KEY": "fixture-openai-key", "ZAI_API_KEY": "fixture-zai-key",
        "OUROBOROS_MODEL": "openai::owner-main", "OUROBOROS_MODEL_LIGHT": "openai::owner-light",
        "OUROBOROS_MODEL_SAFETY": "", "OUROBOROS_MODEL_FALLBACKS": "",
    }
    document[{"safety": "OUROBOROS_MODEL_SAFETY", "light": "OUROBOROS_MODEL_LIGHT", "main": "OUROBOROS_MODEL"}[slot]] = route
    if slot == "main":
        document["OUROBOROS_MODEL_LIGHT"] = ""
    install.write_text(json.dumps(document))
    loaded = config.load_settings()
    before = install.read_bytes()
    if consumer == "credential-plan":
        declared = declared_model_settings(loaded)
        plan = provider_credential_plan(loaded)
        assert plan["providers"]["zai"] == [route]
        assert "ZAI_API_KEY" in plan["planned_keys"] and plan["fail_open"] is False
        if slot == "safety":
            assert declared["OUROBOROS_MODEL_SAFETY"] == route
            without_pin = provider_credential_plan({**loaded, "OUROBOROS_MODEL_SAFETY": ""})
            assert "ZAI_API_KEY" not in without_pin["planned_keys"]
        else:
            assert "OUROBOROS_MODEL_SAFETY" not in declared
    projected = {}
    config.apply_settings_to_env(loaded, environ=projected)
    with task_settings_scope(TaskSettingsSnapshot(settings=loaded, environ=projected)):
        assert get_safety_model() == route

    if consumer == "credential-plan":
        return
    # Exercise the gateway, probe and request builder. Only the physical peer is fake.
    remote, targets = _Remote([_Completion()]), []
    def fake_remote(_client, target):
        targets.append(target)
        return remote
    monkeypatch.setattr(LLMClient, "_new_remote_client", fake_remote)
    _bypass_accounting(monkeypatch)
    status, body = _post({"provider_id": "zai"})
    assert status == 200 and body == {"ok": True}
    assert len(remote.calls) == len(targets) == 1
    assert targets[0]["provider"] == "zai" and targets[0]["api_key"] == "fixture-zai-key"
    assert remote.calls[0]["model"] == "owner-checker"
    assert install.read_bytes() == before


@pytest.mark.parametrize(
    "payload,error",
    [
        ([], "JSON object"),
        ({"provider_id": "openrouterr"}, "unknown provider id"),
        ({"provider_id": "openrouter", "overrides": {"OPENROUTER_API_KEY": 7}}, "must be strings"),
    ],
)
def test_provider_test_rejects_contract_misuse_before_thread(monkeypatch, payload, error):
    monkeypatch.setattr(provider_api, "load_settings", lambda: {})
    monkeypatch.setattr(
        provider_api.asyncio,
        "to_thread",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not dispatch")),
    )
    status, body = _post(payload)
    assert status == 400
    assert error in body["error"]
    assert "x" not in body["error"] or "override" in body["error"]


def test_provider_test_rejects_unparseable_json():
    class Broken:
        async def json(self):
            raise ValueError("bad")

    response = asyncio.run(provider_api.api_provider_test(Broken()))
    assert response.status_code == 400


def test_provider_test_runs_sync_work_behind_one_to_thread(monkeypatch):
    calls = []

    async def fake_to_thread(fn, *args):
        calls.append((fn, args))
        return {"ok": True}

    monkeypatch.setattr(
        provider_api,
        "load_settings",
        lambda: (_ for _ in ()).throw(AssertionError("event loop must not load settings")),
    )
    monkeypatch.setattr(provider_api.asyncio, "to_thread", fake_to_thread)
    status, body = _post({"provider_id": "openrouter"})
    assert status == 200 and body == {"ok": True}
    assert calls == [(provider_api._run_provider_test, ("openrouter", {}))]


def test_minimax_region_validation_runs_in_worker(monkeypatch):
    monkeypatch.setattr(provider_api, "load_settings", lambda: {})
    monkeypatch.setattr(
        provider_api,
        "_run_provider_test_with_settings",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not probe")),
    )
    status, body = _post({
        "provider_id": "minimax",
        "overrides": {"MINIMAX_API_KEY": "x", "MINIMAX_REGION": "mars"},
    })
    assert status == 400
    assert body == {"error": "unknown MiniMax region"}


def test_typed_key_and_draft_url_reach_request_local_target(monkeypatch):
    saved = {
        "OPENAI_COMPATIBLE_API_KEY": "saved-key",
        "OPENAI_COMPATIBLE_BASE_URL": "https://saved.example/v1",
        "OUROBOROS_MODEL": "openai-compatible::draft-model",
    }
    original = copy.deepcopy(saved)
    captured = {}

    def fake_probe(self, model, *, settings, timeout=20.0):
        captured.update(self._resolve_remote_target(model, settings=settings))
        return {"ok": True, "status_code": 200, "exception_type": ""}

    monkeypatch.setattr(provider_api, "load_settings", lambda: copy.deepcopy(saved))
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", fake_probe)
    request = {
        "provider_id": "openai-compatible",
        "overrides": {"OPENAI_COMPATIBLE_BASE_URL": "https://draft.example/v1",
                      "OPENAI_COMPATIBLE_API_KEY": "typed-key"},
    }
    request_before = copy.deepcopy(request)
    status, body = _post(request)
    assert status == 200 and body == {"ok": True}
    assert captured["api_key"] == "typed-key"
    assert captured["base_url"] == "https://draft.example/v1"
    assert saved == original
    assert request == request_before


@pytest.mark.parametrize(
    "overrides,expected_key,expected_base_url",
    [
        (
            # The same endpoint, respelled: the kept legacy key may still test it.
            {"OPENAI_COMPATIBLE_BASE_URL": "https://legacy.example/v1/"},
            "legacy-saved-key",
            "https://legacy.example/v1/",
        ),
        (
            {"OPENAI_COMPATIBLE_API_KEY": "draft-key"},
            "draft-key",
            "https://legacy.example/v1",
        ),
    ],
)
def test_legacy_compatible_pair_survives_single_field_draft(
    monkeypatch, overrides, expected_key, expected_base_url,
):
    saved = {
        "OPENAI_API_KEY": "legacy-saved-key",
        "OPENAI_BASE_URL": "https://legacy.example/v1",
        "OPENAI_COMPATIBLE_API_KEY": "",
        "OPENAI_COMPATIBLE_BASE_URL": "",
        "OUROBOROS_MODEL": "openai-compatible::draft-model",
    }
    captured = {}

    def fake_probe(self, model, *, settings, timeout=20.0):
        captured["settings"] = copy.deepcopy(settings)
        captured.update(self._resolve_remote_target(model, settings=settings))
        return {"ok": True, "status_code": 200, "exception_type": ""}

    monkeypatch.setattr(provider_api, "load_settings", lambda: copy.deepcopy(saved))
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", fake_probe)
    status, body = _post({"provider_id": "openai-compatible", "overrides": overrides})

    assert status == 200 and body == {"ok": True}
    assert captured["api_key"] == expected_key
    assert captured["base_url"] == expected_base_url
    assert captured["settings"]["OPENAI_COMPATIBLE_API_KEY"] == expected_key
    assert captured["settings"]["OPENAI_COMPATIBLE_BASE_URL"] == expected_base_url


@pytest.mark.parametrize("legacy_key", ["", "stale-legacy-key"])
def test_compatible_discovery_and_probe_share_the_legacy_pair_never_a_mixed_one(
    monkeypatch, legacy_key,
):
    """Without a dedicated base URL the legacy endpoint travels with its own key only: the
    dedicated key never rides it (owner decision D), and discovery and probe agree."""
    saved = {
        "OPENAI_COMPATIBLE_API_KEY": "dedicated-key",
        "OPENAI_COMPATIBLE_BASE_URL": "",
        "OPENAI_API_KEY": legacy_key,
        "OPENAI_BASE_URL": "https://legacy.example/v1",
    }
    calls = []

    async def fake_catalog(_client, _provider_id, _label, api_key, base_url, *, record_image_input=False):
        assert record_image_input is False
        calls.append(("catalog", api_key, base_url))
        return [{"value": "openai-compatible::catalog-model"}]

    def fake_probe(self, model, *, settings, timeout=20.0):
        target = self._resolve_remote_target(model, settings=settings)
        calls.append(("probe", target["api_key"], target["base_url"]))
        return {"ok": True, "status_code": 200, "exception_type": ""}

    monkeypatch.setattr(provider_api, "load_settings", lambda: copy.deepcopy(saved))
    monkeypatch.setattr(provider_api, "_fetch_openai_compatible_model_catalog", fake_catalog)
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", fake_probe)

    status, body = _post({"provider_id": "openai-compatible"})

    if not legacy_key:
        assert status == 200 and body == {"ok": False, "error": "Provider is not configured"}
        assert not calls
        return
    assert status == 200 and body == {"ok": True}
    expected = (legacy_key, "https://legacy.example/v1")
    assert calls == [("catalog", *expected), ("probe", *expected)]


def test_explicit_empty_draft_key_is_not_rehydrated(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-key")
    monkeypatch.setattr(provider_api, "load_settings", lambda: {
        "OPENROUTER_API_KEY": "saved-key",
        "OUROBOROS_MODEL": "openai/test-model",
    })
    status, body = _post({
        "provider_id": "openrouter",
        "overrides": {"OPENROUTER_API_KEY": ""},
    })
    assert status == 200
    assert body == {"ok": False, "error": "Provider is not configured"}


def test_cleared_compatible_draft_does_not_restore_legacy_pair(monkeypatch):
    monkeypatch.setattr(provider_api, "load_settings", lambda: {
        "OPENAI_API_KEY": "saved-legacy-key",
        "OPENAI_BASE_URL": "https://legacy.example/v1",
        "OUROBOROS_MODEL": "openai-compatible::draft-model",
    })
    monkeypatch.setattr(
        LLMClient,
        "_new_remote_client",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not dispatch")),
    )
    status, body = _post({
        "provider_id": "openai-compatible",
        "overrides": {
            "OPENAI_COMPATIBLE_API_KEY": "",
            "OPENAI_COMPATIBLE_BASE_URL": "",
        },
    })
    assert status == 200
    assert body == {"ok": False, "error": "Provider is not configured"}


@pytest.mark.parametrize(
    "model,settings,expected",
    [
        ("openai/test", {"OPENROUTER_API_KEY": ""}, {
            "provider": "openrouter", "api_key": "", "base_url": "https://openrouter.ai/api/v1",
        }),
        ("gigachat::GigaChat-2-Max", {
            "GIGACHAT_CREDENTIALS": "giga", "GIGACHAT_USER": "u", "GIGACHAT_PASSWORD": "p",
            "GIGACHAT_SCOPE": "GIGACHAT_API_CORP", "GIGACHAT_BASE_URL": "https://giga.example/v1",
            "GIGACHAT_VERIFY_SSL_CERTS": "false",
        }, {
            "provider": "gigachat", "api_key": "giga", "user": "u", "password": "p",
            "scope": "GIGACHAT_API_CORP", "base_url": "https://giga.example/v1",
            "verify_ssl_certs": False,
        }),
        ("openai-compatible::model", {
            "OPENAI_COMPATIBLE_API_KEY": "",
            "OPENAI_COMPATIBLE_BASE_URL": "https://compat.example/v1",
            "OPENAI_API_KEY": "legacy-must-not-win",
            "OPENAI_BASE_URL": "https://legacy.example/v1",
        }, {
            "provider": "openai-compatible", "api_key": "",
            "base_url": "https://compat.example/v1",
        }),
    ],
)
def test_explicit_settings_mapping_is_authoritative(monkeypatch, model, settings, expected):
    for key in ALL_PROVIDER_CREDENTIAL_KEYS:
        monkeypatch.setenv(key, "environment-value")
    original = copy.deepcopy(settings)
    client = LLMClient(api_key="constructor-key")
    target = client._resolve_remote_target(model, settings=settings)
    for key, value in expected.items():
        assert target[key] == value
    assert settings == original
    assert client._remote_clients == {}


@pytest.mark.parametrize(
    "provider,settings,expected",
    [
        ("openai", {"OUROBOROS_MODEL": "openai::main"}, "openai::main"),
        ("anthropic", {
            "OUROBOROS_MODEL": "openai::main",
            "OUROBOROS_MODEL_HEAVY": "anthropic::heavy",
            "OUROBOROS_MODEL_LIGHT": "anthropic::light",
            "CLAUDE_CODE_MODEL": "claude-name-only",
        }, "anthropic::light"),
        ("cloudru", {}, "cloudru::zai-org/GLM-5.3"),
        ("cloudru", {"OUROBOROS_MODEL": "cloudru::zai-org/GLM-4.7"}, "cloudru::zai-org/GLM-4.7"),  # a saved one stays
        ("openai-compatible", {}, ""),
    ],
)
def test_provider_test_model_selection(provider, settings, expected):
    assert provider_api._provider_test_model(provider, settings) == expected


def test_provider_test_of_an_added_key_takes_a_model_its_own_server_serves():
    """Compatible servers and Cloud.ru keys keep their own choices. Anthropic still shares models."""
    settings = {"OUROBOROS_MODEL": "openai-compatible@alpha::only-alpha",
                "OUROBOROS_MODEL_LIGHT": "openai-compatible@beta::only-beta",
                "OUROBOROS_MODEL_FALLBACKS": "anthropic::light"}
    pick = provider_api._provider_test_model
    assert pick("openai-compatible", settings, "beta") == "openai-compatible@beta::only-beta"
    assert pick("openai-compatible", settings, "alpha") == "openai-compatible@alpha::only-alpha"
    assert pick("openai-compatible", settings, "gamma") == ""  # its own catalog decides
    assert pick("anthropic", settings, "k2") == "anthropic@k2::light"
    cloud = {"OUROBOROS_MODEL": "cloudru@work::tenant/selected"}
    assert pick("cloudru", cloud, "work") == cloud["OUROBOROS_MODEL"]
    assert pick("cloudru", cloud) == "cloudru::zai-org/GLM-5.3"


def test_draft_ollama_test_uses_native_window_without_saving_capabilities(monkeypatch, tmp_path, install_http):
    from ouroboros import capability_evidence as ce, llm_ollama
    from tests._ollama import TARGET, OllamaHTTP
    from tests._usage_store_testing import attempt_rows_in_start_order

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    root = ce.canonical_evidence_root()
    before = ce._read(root)
    server = OllamaHTTP()
    def handle(request):
        assert request.url.host == "draft.lan" and request.headers["Authorization"] == "Bearer draft-key"
        return server(request)
    install_http(handle)
    settings = {"OPENAI_COMPATIBLE_BASE_URL": "http://draft.lan/v1", "OPENAI_COMPATIBLE_API_KEY": "draft-key",
                "OUROBOROS_MODEL": TARGET["requested_model"], "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": 120000}}
    assert provider_api._run_provider_test_with_settings("openai-compatible", settings) == {"ok": True}
    (payload,) = server.posts
    assert payload["options"]["num_ctx"] == 120000 and payload["truncate"] is False and payload["shift"] is False
    kept = dict(ce._read(root))
    (seen,) = kept.pop("ollama_addresses").values()  # the one thing a Test keeps: Ollama was read at this address
    assert before == {} and not any(kept.values()) and (seen["type"], seen["version"]) == ("ollama", "0.40.16")
    assert not llm_ollama._rejected
    (row,) = attempt_rows_in_start_order(tmp_path)
    assert row["source"] == "provider_test" and row["state"] == "settled"


def _probe_queue_clock(monkeypatch):
    from types import SimpleNamespace

    from ouroboros import model_concurrency

    now = [42.0]

    def sleep(_seconds):
        now[0] += 0.25  # Only queue polling advances this clock; discovery and SDK setup cost no fixture time.

    clock = SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0], sleep=sleep)
    monkeypatch.setattr(model_concurrency, "time", clock)
    return clock


def test_native_ollama_test_has_its_own_deadline_behind_an_awaited_holder(monkeypatch, tmp_path, install_http):
    from ouroboros import config
    from ouroboros import model_concurrency as slots
    from tests._ollama import TARGET
    from tests.test_owner_turn_yield import _LocalOllama

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OUROBOROS_MODEL_MAX_CONCURRENCY", raising=False)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    endpoint = TARGET["base_url"]
    settings = {"OPENAI_COMPATIBLE_BASE_URL": endpoint, "OPENAI_COMPATIBLE_API_KEY": "draft-key",
                "OUROBOROS_MODEL": TARGET["requested_model"], "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": 120000}}
    server = install_http(_LocalOllama())  # /api/show states that the model's weights are local
    client = LLMClient()
    holder = {"provider": "local", "base_url": endpoint}
    assert slots._cap(True) == 1
    clock = _probe_queue_clock(monkeypatch)
    waits = []
    with slots.owner_action_calls(), slots.model_call_slot("busy", True, route=holder):
        deadline = clock.time() + 5
        with (slots.model_call_scope("outer", deadline_ts=deadline),
              slots.slot_wait_notes(lambda elapsed, admitted: waits.append((elapsed, admitted)))):
            result = client.probe_provider_readiness(TARGET["requested_model"], settings=settings, timeout=0.35)
        assert not result["ok"] and result["exception_type"] == "ModelSlotTimeout", result
        assert waits and not waits[-1][1] and not server.posts
        assert not list(slots._queue_root().glob("*/*.ticket"))
        assert len(list(slots._queue_root().glob("*/*.slot"))) == 1
        assert clock.time() < deadline, "the probe's bound, not the outer guard, ended the wait"
    assert client.probe_provider_readiness(TARGET["requested_model"], settings=settings)["ok"]
    assert len(server.posts) == 1


@pytest.mark.parametrize("limit", ["", "1"])
@pytest.mark.parametrize("model", ["openai-compatible::mock-model", "openai-compatible@default::mock-model"])
def test_a_window_only_compatible_server_shares_its_queue_with_test(monkeypatch, tmp_path, install_http, limit, model):
    from ouroboros import capability_evidence as ce
    from ouroboros import config, llm_routing
    from ouroboros import model_concurrency as slots
    from tests._ollama import TARGET, GatewayHTTP

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", limit)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    endpoint = TARGET["base_url"]
    settings = {"OUROBOROS_MODEL": model, "OPENAI_COMPATIBLE_BASE_URL": endpoint,
                "OPENAI_COMPATIBLE_API_KEY": "fixture-key", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": endpoint}
    listing = {"id": "mock-model", "max_model_len": 32768}
    server = install_http(GatewayHTTP(service=lambda request: (
        httpx.Response(200, json={"data": [listing]})
        if request.url.path == "/v1/models" else httpx.Response(404, json={"detail": "Not Found"}))))
    route = llm_routing.resolve_target(model, settings=settings)
    identity = route["capability_route"]
    evidence = ce.probe(ce.canonical_evidence_root(), provider=route["provider"],
                        model=identity["model"], base_url=identity["base_url"],
                        allow_fetch=True, force=True, api_key="fixture-key", target=route)
    assert evidence.window_tokens == 32768 and not server.chats
    assert slots.stated_local_engine(route) and not slots.stated_local_engine(route, include_capacity=False)

    alias = 'openai-compatible@fresh::mock-model'
    row = dict(kind='openai-compatible', name='fresh', base_url=endpoint, api_key='fixture-key')
    settings['OUROBOROS_CONNECTIONS'] = [row]
    clock = _probe_queue_clock(monkeypatch)
    client = LLMClient()
    denied = client.probe_provider_readiness(alias, settings=settings)
    assert not denied['ok'] and denied['code'].startswith('ollama_guard_') and not server.chats
    row['continue_unconfirmed'] = endpoint
    names = (TARGET["requested_model"], "openai-compatible@default::mock-model", alias)
    with slots.owner_action_calls(), slots.model_call_slot(model, route=route):
        deadline = clock.time() + 5
        with slots.model_call_scope('outer', deadline_ts=deadline):
            for test_model in names:
                # Normal sends and Test must agree even if only another spelling has window evidence.
                other_route = llm_routing.resolve_target(test_model, settings=settings)
                with (pytest.raises(slots.ModelSlotTimeout),
                      slots.model_call_slot(test_model, route=other_route, deadline_ts=clock.time() + 0.5)):
                    pytest.fail("an alias entered a server already at capacity")
                result = client.probe_provider_readiness(test_model, settings=settings, timeout=0.5)
                assert result.get('exception_type') == 'ModelSlotTimeout', result
                assert clock.time() < deadline and not server.chats and not list(slots._queue_root().glob('*/*.ticket'))
    draft = llm_routing.resolve_target(alias, settings=settings)
    assert not ce.probe(ce.canonical_evidence_root(), provider=route['provider'], model=alias,
                        base_url=endpoint, allow_fetch=False, target=draft).window_tokens
    assert not slots.stated_local_engine(draft, include_capacity=False)
    for changed in ({'api_key': 'other-key'}, {'base_url': endpoint + '/other'}):
        other = {**settings, 'OUROBOROS_CONNECTIONS': [{**row, **changed}]}
        assert not slots.stated_local_engine(llm_routing.resolve_target(alias, settings=other))
    assert client.probe_provider_readiness(alias, settings=settings)['ok']
    assert len(server.chats) == 1
    # The newest reply names only a catalog limit, not the server's buffer, whichever name asks next.
    listing.clear()
    listing.update(id='mock-model', context_length=65536)
    later = ce.probe(ce.canonical_evidence_root(), provider=route['provider'], model=alias, base_url=endpoint,
                     target=draft, allow_fetch=True, force=True, api_key='fixture-key')
    assert later.source == ce.SOURCE_PROVIDER_METADATA
    for name in names:
        assert not slots.stated_local_engine(llm_routing.resolve_target(name, settings=settings))


@pytest.mark.parametrize("selected", [False, True])
def test_legacy_compatible_test_requires_key_before_discovery_or_chat(install_http, monkeypatch, selected):
    from tests._ollama import TARGET
    install_http(lambda request: pytest.fail(f"unexpected {request.method} {request.url.path}"))
    settings = {"OPENAI_BASE_URL": "http://draft.lan/v1"}
    if selected:
        settings["OUROBOROS_MODEL"] = TARGET["requested_model"]
    monkeypatch.setattr(provider_api, "load_settings", lambda: settings)
    assert _post({"provider_id": "openai-compatible"}) == (200, {"ok": False, "error": "Provider is not configured"})


def test_catalog_is_used_only_for_compatible_discovery(monkeypatch):
    from ouroboros.settings_defaults import OPENROUTER_DEFAULTS

    discoveries = []
    probes = []

    def discover(provider, _settings):
        discoveries.append(provider)
        return "openai-compatible::catalog-first"

    def probe(self, model, *, settings, timeout=20.0):
        probes.append(model)
        return {"ok": True, "status_code": 200, "exception_type": ""}

    monkeypatch.setattr(provider_api, "_discover_provider_test_model", discover)
    monkeypatch.setattr(LLMClient, "probe_provider_readiness", probe)
    assert provider_api._run_provider_test_with_settings(
        "openrouter", {"OPENROUTER_API_KEY": "key"},
    ) == {"ok": True}
    assert discoveries == []
    assert probes == [OPENROUTER_DEFAULTS["main"]]  # a bare router key is probed on the shipped Main
    assert provider_api._run_provider_test_with_settings("openai-compatible", {
        "OPENAI_COMPATIBLE_BASE_URL": "https://compat.example/v1",
    }) == {"ok": True}
    assert discoveries == ["openai-compatible"]
    assert probes[-1] == "openai-compatible::catalog-first"


@pytest.mark.parametrize("failure, reason, by_the_proxy", [
    (httpx.ProxyError, "Could not reach provider", True),
    (httpx.ConnectTimeout, "Timed out", True),  # a proxy of an old VPN is silent, it refuses nothing
    (httpx.ReadTimeout, "Timed out", False),  # connected: the server itself is slow
])
@pytest.mark.parametrize("model, host, exceptions", [
    ("", "llm.example.com", ""),  # no model chosen yet: its list is read first
    ("openai-compatible::own", "llm.example.com", ""),
    ("openai-compatible::own", "192.168.1.5", ""),  # a server at home is asked its name first
    ("openai-compatible::own", "192.168.1.5", "192.168.1.5"),
], ids=["list", "send", "home", "excepted"])
def test_a_failed_test_names_the_proxy_its_request_took(install_http, monkeypatch, model, host, exceptions, failure,
                                                        reason, by_the_proxy):
    """A proxy that does not carry the server: the Test said "Could not reach provider" or "Timed out", and nothing
    named the proxy."""
    from tests._proxies import behind_a_proxy

    settings = {"OPENAI_COMPATIBLE_BASE_URL": f"http://{host}:8000/v1", "OPENAI_COMPATIBLE_API_KEY": "test-only",
                "OUROBOROS_MODEL": model}

    def refused(request):
        raise failure("the fixture's own words", request=request)

    install_http(refused)
    behind_a_proxy(monkeypatch, "http://anna:secret@proxy.example:8080", exceptions=exceptions, system=True)
    said = provider_api._run_provider_test_with_settings("openai-compatible", settings)
    assert said == {"ok": False, "error": reason + (
        " through the proxy proxy.example:8080 set on this computer" if by_the_proxy and not exceptions else "")}


@pytest.mark.parametrize(
    "discovery,error",
    [
        (lambda *_args: "", "Provider is not configured"),
        (lambda *_args: (_ for _ in ()).throw(httpx.ConnectError("secret raw body")),
         "Could not reach provider"),
    ],
)
def test_discovery_failure_stops_before_generation(monkeypatch, discovery, error):
    monkeypatch.setattr(provider_api, "_discover_provider_test_model", discovery)
    monkeypatch.setattr(
        LLMClient,
        "probe_provider_readiness",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not generate")),
    )
    assert provider_api._run_provider_test_with_settings(
        "openai-compatible", {},
    ) == {"ok": False, "error": error}


@pytest.mark.parametrize(
    "model,settings,token_key",
    [
        ("openai/test", {"OPENROUTER_API_KEY": "key"}, "max_tokens"),
        ("openai-compatible::test", {
            "OPENAI_COMPATIBLE_API_KEY": "key",
            "OPENAI_COMPATIBLE_BASE_URL": "https://compat.example/v1",
            "OPENAI_API_KEY": "", "OPENAI_BASE_URL": "",
        }, "max_tokens"),
    ],
)
def test_openai_class_probe_is_one_minimal_attempt(monkeypatch, model, settings, token_key):
    observed = _bypass_accounting(monkeypatch)
    remote = _Remote([_Completion({
        "choices": [{"message": {"role": "assistant", "content": None, "reasoning": "done"}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 0},
    })])
    client = LLMClient()
    monkeypatch.setattr(client, "_new_remote_client", lambda _target: remote)
    result = client.probe_provider_readiness(model, settings=settings)
    assert result["ok"] is True
    assert len(remote.calls) == len(observed) == 1
    payload = remote.calls[0]
    assert payload[token_key] == 16
    assert set(payload) <= {"model", "messages", token_key, "extra_body"}
    assert payload["messages"] == [{"role": "user", "content": "Reply OK"}]
    for forbidden in ("tools", "reasoning", "reasoning_effort", "temperature", "response_format", "web_search"):
        assert forbidden not in payload
    if model == "openai/test":
        assert payload["extra_body"] == {
            "provider": {"allow_fallbacks": False},
            "plugins": [{"id": "context-compression", "enabled": False}],
        }
        assert payload["extra_body"]["plugins"][0]["enabled"] is False
        assert payload["extra_body"]["provider"]["allow_fallbacks"] is False
    else:
        assert "extra_body" not in payload
    request, scope = observed[0]
    assert request.max_completion_tokens == 16
    assert request.source == "provider_test"
    assert (scope.task_id, scope.root_task_id, scope.category, scope.source) == (
        "system:provider_test", "system:provider_test", "provider_test", "provider_test",
    )
    assert client._remote_clients == {}
    assert remote.closed is True


@pytest.mark.parametrize("model", [
    "openai::gpt-6-astra",
    "deepseek::deepseek-v4-flash",
    "minimax::MiniMax-M3",
])
def test_provider_test_token_key_is_the_send_path_rule(monkeypatch, model):
    """Provider Test must send the token-limit carrier the real send path sends for the
    same route, for listed and unlisted model names alike."""
    from ouroboros import llm_probe

    client = LLMClient()
    target = client._resolve_remote_target(model)
    sent = client._build_remote_kwargs(
        dict(target), [{"role": "user", "content": "Reply OK"}], "medium", 16, "auto", None, None,
        skip_capability_fetch=True,
    )
    probe = llm_probe._probe_candidate(target)
    carriers = ("max_tokens", "max_completion_tokens")
    assert [key for key in carriers if key in probe] == [key for key in carriers if key in sent]


def test_anthropic_probe_accepts_empty_completion(monkeypatch):
    observed = _bypass_accounting(monkeypatch)
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"content": [], "stop_reason": "max_tokens", "usage": {"input_tokens": 2}}

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    import requests

    monkeypatch.setattr(requests, "post", post)
    result = LLMClient().probe_provider_readiness(
        "anthropic::claude-opus-5", settings={"ANTHROPIC_API_KEY": "key"},
    )
    assert result["ok"] is True
    assert len(calls) == len(observed) == 1
    url, kwargs = calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert kwargs["json"] == {
        "model": "claude-opus-5",
        "messages": [{"role": "user", "content": "Reply OK"}],
        "max_tokens": 16,
    }


def test_gigachat_probe_uses_one_ephemeral_client(monkeypatch):
    import sys

    observed = _bypass_accounting(monkeypatch)
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "stale-environment-credentials")
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "stale-environment-token")
    constructed = {}
    completion = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="anything"))],
        usage=types.SimpleNamespace(prompt_tokens=2, completion_tokens=1),
    )
    class FakeGigaChat:
        def __init__(self, **kwargs):
            constructed.update(kwargs)
            self.calls = []
            self.closed = False
            constructed["client"] = self

        def chat(self, payload):
            self.calls.append(payload)
            return completion

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "gigachat", types.SimpleNamespace(GigaChat=FakeGigaChat))
    client = LLMClient()
    result = client.probe_provider_readiness(
        "gigachat::GigaChat-2-Max",
        settings={
            "GIGACHAT_CREDENTIALS": "",
            "GIGACHAT_USER": "draft-user",
            "GIGACHAT_PASSWORD": "draft-password",
        },
    )
    remote = constructed["client"]
    assert result["ok"] is True
    assert len(remote.calls) == len(observed) == 1
    assert remote.calls[0]["max_tokens"] == 16
    assert constructed["credentials"] == ""
    assert constructed["user"] == "draft-user"
    assert constructed["password"] == "draft-password"
    assert constructed["access_token"] == ""
    assert constructed["max_retries"] == 0
    assert constructed["timeout"] == 20.0
    assert client._gigachat_clients == {}
    assert remote.closed is True


def test_failure_and_malformed_success_never_retry_or_learn(monkeypatch):
    observed = _bypass_accounting(monkeypatch)

    class Unauthorized(RuntimeError):
        status_code = 401

    for outcome, expected in (
        (Unauthorized("raw secret key=unit-test-secret"), "Invalid key"),
        (_Completion({"usage": {}}), "Model request failed"),
    ):
        remote = _Remote([outcome])
        client = LLMClient()
        monkeypatch.setattr(client, "_new_remote_client", lambda _target, remote=remote: remote)
        result = client.probe_provider_readiness(
            "openai/test", settings={"OPENROUTER_API_KEY": "key"},
        )
        assert result == {
            "ok": False,
            "error": expected,
            "status_code": 401 if isinstance(outcome, Unauthorized) else None,
            "exception_type": "Unauthorized" if isinstance(outcome, Unauthorized) else "ProbeEnvelopeError",
        }
        assert len(remote.calls) == 1
    assert len(observed) == 2


def _wire_answers(monkeypatch, answer):
    """Every provider's own client, its send answered below it: httpx (the OpenAI SDK, GigaChat's token too) and requests
    (Anthropic). ``answer`` is a status, or the exception a send dies of. Returns the hosts asked."""
    import requests

    asked = []

    def httpx_send(_self, request):
        asked.append(request.url.host)
        if isinstance(answer, type):
            raise answer("fixture", request=request)
        return httpx.Response(answer, json={"error": {"message": "fixture"}}, request=request)

    def requests_send(_self, request, **_kwargs):
        asked.append(httpx.URL(request.url).host)
        reply = requests.Response()
        reply.status_code, reply.url, reply.request, reply._content = answer, request.url, request, b"{}"
        return reply

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", httpx_send)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", requests_send)
    return asked


_TYPED_KEYS = {kind: {next(flat for _field, flat, secret in spec.fields if secret): "fixture-typed-key"}
               for kind, spec in provider_api.PROVIDER_KINDS.items() if kind != "openai-compatible"}


@pytest.mark.parametrize("kind", sorted(_TYPED_KEYS))
def test_every_built_in_provider_says_a_refused_key_in_the_one_word_setup_stops_at(install, monkeypatch, tmp_path, kind):
    """Setup holds Continue on this literal alone (web/modules/onboarding_key_check.js ``WRONG``, pinned from its side in
    web/tests/onboarding_key_check.test.js), before the first save: with no settings file and none written."""
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    asked = _wire_answers(monkeypatch, 401)
    status, body = _post({"provider_id": kind, "overrides": _TYPED_KEYS[kind]})
    assert (status, body, len(asked)) == (200, {"ok": False, "error": "Invalid key"}, 1)
    assert not install.exists()


@pytest.mark.parametrize("named", [False, True], ids=["first-key", "added-beside-a-saved-model"])
def test_a_typed_cloudru_key_is_tried_once_on_the_model_setup_proposes(install, monkeypatch, tmp_path, named):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    asked, sent = _wire_answers(monkeypatch, 500), []
    draft = {"overrides": _TYPED_KEYS["cloudru"]}
    if named:
        install.write_text(json.dumps({"CLOUDRU_FOUNDATION_MODELS_API_KEY": "fixture-saved-key",
                                       "OUROBOROS_MODEL": "cloudru::zai-org/GLM-4.7"}))
        draft = {"connection": "new", "draft_only": True, "overrides": {"api_key": "fixture-typed-key"}}
    before = install.read_bytes() if named else None

    def answer(_self, request):
        sent.append((str(request.url), request.headers["Authorization"], json.loads(request.content)))
        return httpx.Response(200, json=_Completion().model_dump(), request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
    assert _post({"provider_id": "cloudru", **draft}) == (200, {"ok": True})
    [(url, key, body)] = sent
    assert (url, key) == ("https://foundation-models.api.cloud.ru/v1/chat/completions", "Bearer fixture-typed-key")
    assert (body["model"], body["max_tokens"]) == ("zai-org/GLM-5.3", 16)
    assert not asked and (install.read_bytes() if install.exists() else None) == before


@pytest.mark.parametrize("answer, reason", [
    (402, "No credits"), (403, "Access denied"), (429, "Rate limited"), (500, "Provider unavailable"),
    (httpx.ReadTimeout, "Timed out"), (httpx.ConnectError, "Could not reach provider"),
])
def test_the_answers_setup_lets_go_on_keep_the_words_it_has_sentences_for(install, monkeypatch, tmp_path, answer, reason):
    """The other keys of that module's ``SENTENCES``: a reworded reason would fall back to the general line."""
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.net_transport.configured_proxies", lambda: {"all": ""})
    _wire_answers(monkeypatch, answer)
    assert _post({"provider_id": "openrouter", "overrides": _TYPED_KEYS["openrouter"]}) == (200, {"ok": False, "error": reason})


def test_typed_payment_required_maps_to_no_credits():
    from ouroboros.llm_probe import controlled_probe_error

    error = RuntimeError("raw provider billing body")
    error.status_code = 402
    assert controlled_probe_error(error)["error"] == "No credits"


def test_ephemeral_openai_client_disables_sdk_retries(monkeypatch):
    # Hermetic against proxied runners: with any proxy httpx would honor the
    # keepalive helper deliberately returns None (SDK default construction),
    # which would drop the http_client kwarg this test asserts on.
    for name in (
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("urllib.request.getproxies", lambda: {})
    captured = {}
    http_clients = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeDefaultHttpxClient:
        def __init__(self, **kwargs):
            http_clients.append(kwargs)

    import sys

    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(
            OpenAI=FakeOpenAI, DefaultHttpxClient=FakeDefaultHttpxClient,
        ),
    )
    LLMClient._new_remote_client({
        "api_key": "key", "base_url": "https://example.test/v1", "default_headers": {"X": "Y"},
    })
    http_client = captured.pop("http_client")
    assert isinstance(http_client, FakeDefaultHttpxClient)
    assert len(http_clients) == 1 and http_clients[0].get("transport") is not None
    assert captured == {
        "api_key": "key", "base_url": "https://example.test/v1",
        "default_headers": {"X": "Y"}, "max_retries": 0,
    }


def test_provider_test_attempts_are_physically_accounted_without_chat_side_effects(
    monkeypatch, tmp_path,
):
    import ouroboros.usage_accounting as accounting

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(accounting, "_reservation_cost", lambda _request: 0.01)

    class RateLimited(RuntimeError):
        status_code = 429

    remote = _Remote([_Completion(), RateLimited("raw provider body")])
    client = LLMClient()
    monkeypatch.setattr(client, "_new_remote_client", lambda _target: remote)
    settings = {"OPENROUTER_API_KEY": "key"}
    assert client.probe_provider_readiness("openai/test", settings=settings)["ok"] is True
    assert client.probe_provider_readiness("openai/test", settings=settings)["error"] == "Rate limited"

    # One current row per attempt; the failed probe also retains its failure before terminalization.
    finals = [row for row in ledger_rows(tmp_path) if row.get("kind") == "attempt"]
    assert len({row["attempt_id"] for row in finals}) == len(finals) == 2
    assert sorted(row["state"] for row in finals) == ["settled", "unresolved"]
    assert sorted((row["state"], row["revision"]) for row in finals) == [("settled", 3), ("unresolved", 4)]
    assert next(row for row in finals if row["state"] == "unresolved")["physical_failure"]
    for row in finals:
        assert row["task_id"] == "system:provider_test"
        assert row["root_task_id"] == "system:provider_test"
        assert row["category"] == "provider_test"
        assert row["source"] == "provider_test"
    events_path = tmp_path / "logs" / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert not any(row.get("type") in {"llm_round", "llm_usage", "chat", "progress"} for row in events)
    assert not (tmp_path / "task_results").exists()
    assert not dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    assert not dialogue_test.log_rows(tmp_path / "logs" / "progress.jsonl")


def test_a_provider_test_inside_a_task_is_that_tasks_spending(monkeypatch, tmp_path):
    """The Settings button has no task: its attempt is ``system:provider_test`` (above). A provider test a task runs
    itself (its own live qualification) stays the task's: its root's ledger, budget and Stop fences, tagged
    ``provider_test``, still one physical attempt; a system probe scope bound around it does not adopt it."""
    import ouroboros.usage_accounting as accounting

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(accounting, "_reservation_cost", lambda _request: 0.01)
    remote = _Remote([_Completion(), _Completion()])
    client = LLMClient()
    monkeypatch.setattr(client, "_new_remote_client", lambda _target: remote)
    settings = {"OPENROUTER_API_KEY": "key"}
    task = accounting.UsageScope(drive_root=tmp_path, task_id="qualify-1", root_task_id="qualify-1")
    with accounting.usage_scope(task), accounting.capture_attempt_ids() as attempt_ids:
        assert client.probe_provider_readiness("openai/test", settings=settings)["ok"] is True
    probe = accounting.UsageScope(drive_root=tmp_path, task_id="system:other", root_task_id="system:other",
                                  non_task_operation=True)
    with accounting.usage_scope(probe):
        assert client.probe_provider_readiness("openai/test", settings=settings)["ok"] is True
    rows = {row["attempt_id"]: row for row in ledger_rows(tmp_path) if row.get("kind") == "attempt"}
    assert len(attempt_ids) == 1 and len(rows) == 2
    owned = rows[attempt_ids[0]]
    assert (owned["task_id"], owned["root_task_id"], owned["source"], owned.get("non_task_operation")) == (
        "qualify-1", "qualify-1", "provider_test", None)
    [system] = [row for key, row in rows.items() if key != attempt_ids[0]]
    assert (system["task_id"], system["root_task_id"], system["non_task_operation"]) == (
        "system:provider_test", "system:provider_test", True)


def test_response_log_and_accounting_expose_only_controlled_error(
    monkeypatch, caplog, tmp_path,
):
    import ouroboros.usage_accounting as accounting

    secret = "sk-or-unit-test-secret-value-123456789"
    encoded = "c2stb3ItdW5pdC10ZXN0LXNlY3JldC12YWx1ZS0xMjM0NTY3ODk="
    raw = RuntimeError(
        f"connect https://user:{secret}@host/v1?api_key={secret} Basic {encoded}"
    )
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(accounting, "_reservation_cost", lambda _request: 0.01)
    remote = _Remote([raw])
    monkeypatch.setattr(LLMClient, "_new_remote_client", lambda _self, _target: remote)
    monkeypatch.setattr(provider_api, "load_settings", lambda: {
        "OPENROUTER_API_KEY": secret,
        "OUROBOROS_MODEL": "openai/test",
    })
    with caplog.at_level("WARNING"):
        status, body = _post({"provider_id": "openrouter"})
    assert status == 200
    assert body == {"ok": False, "error": "Model request failed"}
    stored = ledger_rows(tmp_path)
    ledger = json.dumps(stored, default=str)
    rendered = json.dumps(body) + caplog.text + ledger
    assert secret not in rendered
    assert encoded not in rendered
    assert "user:" not in rendered
    assert f"api_key={secret}" not in rendered
    assert f"Basic {encoded}" not in rendered
    final = stored[-1]
    assert final["state"] == "unresolved"
    assert "***REDACTED***" in final["reason"]


def test_provider_test_registry_is_derived_from_provider_defaults():
    assert provider_api._PROVIDER_TEST_KNOWN_IDS == {
        "openrouter", "openai", "anthropic", "cloudru", "gigachat", "minimax",
        "deepseek", "zai", "aimlapi", "openai-compatible",
    }


def test_provider_test_and_active_model_enumeration_never_select_legacy_heavy():
    from ouroboros.provider_models import ACTIVE_MODEL_SETTING_KEYS, LEGACY_MODEL_SETTING_KEYS

    assert "OUROBOROS_MODEL_HEAVY" not in ACTIVE_MODEL_SETTING_KEYS
    assert LEGACY_MODEL_SETTING_KEYS == ("OUROBOROS_MODEL_HEAVY",)
    assert provider_api._provider_test_model("anthropic", {
        "OUROBOROS_MODEL_HEAVY": "anthropic::owner-legacy-heavy",
    }) == "anthropic::claude-opus-5-5"


def test_provider_test_never_reads_the_web_search_model_as_a_chat_route():
    """A bare search id is OpenAI-native in search grammar (``search_routes``), never an OpenRouter chat id:
    testing a key picks the kind's chat routes or its maintained default, not the search slot."""
    from ouroboros.settings_defaults import OPENROUTER_DEFAULTS

    settings = {"OUROBOROS_MODEL": "openai::owner-main", "OUROBOROS_WEBSEARCH_MODEL": "gpt-5.2"}
    assert provider_api._provider_test_model("openrouter", settings) == OPENROUTER_DEFAULTS["main"]
    assert provider_api._provider_test_model("openrouter", {**settings, "OUROBOROS_MODEL_LIGHT": "vendor/light"}) == "vendor/light"
    assert provider_api._provider_test_model("openai", settings) == "openai::owner-main"


@pytest.mark.parametrize("retired_key", [
    "OUROBOROS_MODEL_DEEP_SELF_REVIEW", "OUROBOROS_REVIEW_MODELS",
    "OUROBOROS_SCOPE_REVIEW_MODEL",
])
def test_provider_test_and_declarations_ignore_retired_review_keys(retired_key):
    from ouroboros.provider_models import ACTIVE_MODEL_SETTING_KEYS, declared_model_settings

    settings = {retired_key: "anthropic::retired-review"}
    default_model = provider_api._provider_test_model("anthropic", {})
    assert default_model
    assert provider_api._provider_test_model("anthropic", settings) == default_model
    assert declared_model_settings(settings) == declared_model_settings({})
    assert retired_key not in ACTIVE_MODEL_SETTING_KEYS

    # An active fallback still participates in both consumers, even with stale
    # review bytes present. The provider resolver preserves comma-chain order.
    settings["OUROBOROS_MODEL_FALLBACKS"] = "openai::active-first,anthropic::active-fallback"
    assert provider_api._provider_test_model("anthropic", settings) == "anthropic::active-fallback"
    declared = declared_model_settings(settings)
    assert declared["OUROBOROS_MODEL_FALLBACKS"] == settings["OUROBOROS_MODEL_FALLBACKS"]
    assert retired_key not in declared


def _chat_reply(finish, *calls, content=None):
    choice = {"message": {"role": "assistant", "content": content, **({"tool_calls": list(calls)} if calls else {})}}
    return {"choices": [{**choice, **({"finish_reason": finish} if finish else {})}]}


def _chat_call(arguments='{"ok":true}', **fields):
    """A Chat custom call: the form the Chat probe's custom tool is answered in."""
    return {"id": "c1", "type": "custom", "custom": {"name": "provider_test", "input": arguments}, **fields}


def _response(status, *items, **body):
    return {"status": status, "output": list(items), **body} if status else {"output": list(items), **body}


def _response_call(arguments='{"ok":true}', **fields):
    return {"type": "function_call", "call_id": "c1", "name": "provider_test", "arguments": arguments,
            "status": "completed", **fields}


_THOUGHT = {"type": "reasoning", "id": "rs_1", "summary": []}


def _openai_refusal(message, *, param, code="unsupported_value", **beside):
    """The SDK's own HTTP 400 for a refused request form, as the direct OpenAI client raises it."""
    import openai

    body = {"message": message, "type": "invalid_request_error", "param": param, "code": code}
    response = httpx.Response(400, json={"error": body, **beside},
                              request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    return openai.BadRequestError(f"Error code: 400 - {json.dumps({'error': body})}", response=response, body=body)


def _chat_function_call(name, arguments):
    return _Completion({"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}]}}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 9}})


_CUSTOM_REFUSED = ("custom tools are not supported", "tools[0].type")
_FUNCTION_REFUSED = ("reasoning is not compatible with function tools; must use none", "reasoning_effort")


class _FormPeer(_Remote):
    """A direct OpenAI Chat peer answering by request form: the custom form, the function form with reasoning on
    (``refuse_reasoning``) and with reasoning ``none`` (``refuse_none``) get the exact typed refusals the runtime's
    ladder advances on; ``after`` scripts the answers to every later form; otherwise a call of the one tool."""

    def __init__(self, *, refuse_reasoning=False, refuse_none=False, after=()):
        super().__init__([])
        self.refuse_reasoning, self.refuse_none, self.after = refuse_reasoning, refuse_none, list(after)

    def create(self, **payload):
        self.calls.append(payload)
        tool, effort = payload["tools"][0], payload.get("reasoning_effort")
        if tool["type"] == "custom":
            raise _openai_refusal(_CUSTOM_REFUSED[0], param=_CUSTOM_REFUSED[1])
        if self.after:
            outcome = self.after.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        if (effort == "none" and self.refuse_none) or (effort != "none" and self.refuse_reasoning):
            raise _openai_refusal(_FUNCTION_REFUSED[0], param=_FUNCTION_REFUSED[1])
        name = tool["function"]["name"]
        return _chat_function_call(name, '{"ok":true}' if name == "provider_test" else '{"word":"tail"}')


def _chat_form(payload):
    return payload["tools"][0]["type"], payload.get("reasoning_effort")


@pytest.mark.parametrize(("peer", "forms", "error"), [
    # Custom refused: the function rung, at the provider's default reasoning.
    ({}, [("custom", None), ("function", None)], ""),
    # Reasoning refused beside function tools too: the runtime's task-local rung, functions with reasoning none.
    ({"refuse_reasoning": True}, [("custom", None), ("function", None), ("function", "none")], ""),
    # Every rung refused: tool calls, not the key or the model, failed on this API.
    ({"refuse_reasoning": True, "refuse_none": True}, [("custom", None), ("function", None), ("function", "none")],
     "Tool calls refused by this API"),
])
def test_a_chat_model_refusing_a_rung_is_tested_on_the_rung_its_tool_rounds_take(monkeypatch, peer, forms, error):
    """Counterexample: a saved direct OpenAI Chat model refuses the custom form, and maybe reasoning beside function
    tools, with the exact typed refusals the runtime's ladder answers (``openai_chat_dispatch``), and its real tool round
    still succeeds on the next rung. Provider Test walks the same rungs (``direct_openai_tool_candidate_ladder``), each
    its own accounted one-shot, never on another API. A pass on the reasoning-off rung names that rung in the result's
    ``applied`` mode: it confirms the tool call, not reasoning."""
    import functools

    lookup = [{"type": "function", "function": {"name": "lookup", "description": "Look up a word.", "parameters": {
        "type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}}}]
    settings = {"OPENAI_API_KEY": "key"}
    observed = _bypass_accounting(monkeypatch)
    client = LLMClient()
    monkeypatch.setattr(client, "_resolve_remote_target",
                        functools.partial(LLMClient._resolve_remote_target, client, settings=settings))
    if not error:  # the runtime itself, at its default effort, takes the same rung
        runtime = _FormPeer(**peer)
        monkeypatch.setattr(client, "_new_remote_client", lambda _target: runtime)
        message, _usage = client.chat([{"role": "user", "content": "Look up 'tail'."}], "openai::gpt-4.1",
                                      tools=lookup, tool_choice="required")
        assert [_chat_form(call)[0] for call in runtime.calls] == [form for form, _effort in forms]
        assert [call["function"]["name"] for call in message["tool_calls"]] == ["lookup"]
    observed.clear()
    probe = _FormPeer(**peer)
    monkeypatch.setattr(client, "_new_remote_client", lambda _target: probe)
    result = client.probe_provider_readiness("openai::gpt-4.1", settings=settings)
    assert (result["ok"], result.get("error", "")) == (not error, error)
    assert [_chat_form(call) for call in probe.calls] == forms
    assert all(call["max_completion_tokens"] == 4096 and not {"reasoning", "input"} & set(call) for call in probe.calls)
    assert all(call["tool_choice"] == "required" for call in probe.calls[1:])
    assert probe.calls[1]["tools"] == [{"type": "function", "function": {
        "name": "provider_test", "description": "Confirms that this connection can call a function.",
        "parameters": probe.calls[1]["tools"][0]["function"]["parameters"]}}]
    assert result["requested"] == {"api": "chat_completions", "tool_dialect": "openai_chat_custom",
                                   "effort": "provider_default", "rung": "requested_wire_form"}
    assert result["applied"] == {"api": "chat_completions", "tool_dialect": "function",
                                 "effort": forms[-1][1] or "provider_default",
                                 "rung": "task_local_availability_fallback" if forms[-1][1]
                                 else "provider_rejected_tool_dialect"}
    assert len(observed) == len(forms) and all(scope.task_id == "system:provider_test" for _request, scope in observed)


@pytest.mark.parametrize("earlier_send", [False, True])
@pytest.mark.parametrize("lock_failure", [False, True])
def test_slot_timeout_reports_only_the_chat_forms_that_reached_the_sender(
        install, monkeypatch, tmp_path, earlier_send, lock_failure):
    from contextlib import ExitStack

    from ouroboros import model_concurrency as mc
    from ouroboros import openai_chat_dispatch

    model = "openai::gpt-4.1"
    settings = {"OPENAI_API_KEY": "fixture", "OUROBOROS_MODEL_MAX_CONCURRENCY": 1}
    install.write_text(json.dumps(settings))
    client, probe = LLMClient(), _FormPeer()
    target = client._resolve_remote_target(model, settings=settings)
    monkeypatch.setattr(mc, "_queue_root", lambda: tmp_path / "slots")
    monkeypatch.setattr(client, "_new_remote_client", lambda _target: probe)
    clock = _probe_queue_clock(monkeypatch)
    exact_refusal = openai_chat_dispatch.exact_tool_dialect_rejection
    with ExitStack() as holder:
        def block_next():
            if not lock_failure:
                holder.enter_context(mc.model_call_slot(target['usage_model'], route=target))
                return
            acquire = mc.platform_layer.acquire_exclusive_file_lock

            def refuse_queue(path, *args, **kw):
                if getattr(path, 'name', None) == 'queue.lock' and path.parent.parent == tmp_path / 'slots':
                    kw['outcome']['reason'] = 'kernel_refused'
                    return None
                return acquire(path, *args, **kw)

            monkeypatch.setattr(mc.platform_layer, 'acquire_exclusive_file_lock', refuse_queue)

        def hold_after_refusal(error, dialect):
            refused = exact_refusal(error, dialect)
            if refused:  # the first slot has been released; an already-started send can take it before the retry
                block_next()
            return refused

        if earlier_send:
            monkeypatch.setattr(openai_chat_dispatch, "exact_tool_dialect_rejection", hold_after_refusal)
        else:
            block_next()
        deadline = clock.time() + 4
        with mc.model_call_scope(model, deadline_ts=deadline):
            result = client.probe_provider_readiness(model, settings=settings, timeout=0.3)
        assert not result['ok'] and result['exception_type'] == ('ModelSlotUnavailable' if lock_failure else 'ModelSlotTimeout')
        if lock_failure:
            assert 'queue' in result['error'] and 'expired' not in result['error']
        assert clock.time() < deadline
        assert result["requested"]["tool_dialect"] == "openai_chat_custom"
        assert [_chat_form(call) for call in probe.calls] == ([("custom", None)] if earlier_send else [])
        if earlier_send:
            assert "An earlier one was sent" in result["error"] and result["applied"] == result["requested"]
        else:
            assert "The request was not sent" in result["error"] and "applied" not in result
    assert not any(p.suffix in {".slot", ".held", ".ticket"} for p in (tmp_path / "slots").glob("*/*.*"))


def test_provider_test_resends_nothing_but_an_exact_rung_refusal(monkeypatch):
    """Any other answer ends the test where it stands: a refusal of another field, a key refusal, an exact one that
    counts tokens already spent, a rate limit, a reasoning refusal that names no tool dialect, or a connection broken
    after the send is never followed by another form."""
    observed = _bypass_accounting(monkeypatch)
    for first in (_openai_refusal("Unsupported parameter: 'max_completion_tokens'", param="max_completion_tokens"),
                  _openai_refusal("Incorrect API key provided", param=None, code="invalid_api_key"),
                  _openai_refusal(*_CUSTOM_REFUSED[:1], param=_CUSTOM_REFUSED[1],
                                  usage={"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11})):
        peer = _Remote([first])
        client = LLMClient()
        monkeypatch.setattr(client, "_new_remote_client", lambda _target, peer=peer: peer)
        result = client.probe_provider_readiness("openai::gpt-4.1", settings={"OPENAI_API_KEY": "key"})
        assert (result["ok"], result["error"], len(peer.calls)) == (False, "Model request failed", 1)
        assert result["applied"]["tool_dialect"] == "openai_chat_custom"

    class RateLimited(RuntimeError):
        status_code = 429

    after_custom = [
        (RateLimited("slow down"), "Rate limited"),
        (httpx.ReadTimeout("the connection broke after the send"), "Timed out"),
        (_openai_refusal("reasoning_effort value medium is unsupported for this model", param="reasoning_effort"),
         "Model request failed"),
    ]
    for outcome, error in after_custom:
        peer = _FormPeer(after=[outcome])
        client = LLMClient()
        monkeypatch.setattr(client, "_new_remote_client", lambda _target, peer=peer: peer)
        result = client.probe_provider_readiness("openai::gpt-4.1", settings={"OPENAI_API_KEY": "key"})
        assert (result["ok"], result["error"]) == (False, error)
        assert [_chat_form(call) for call in peer.calls] == [("custom", None), ("function", None)]  # no third form
        assert result["applied"] == {"api": "chat_completions", "tool_dialect": "function",
                                     "effort": "provider_default", "rung": "provider_rejected_tool_dialect"}
    assert len(observed) == 3 + 2 * len(after_custom)


def test_the_settings_button_says_works_without_claiming_reasoning(monkeypatch, caplog):
    """The public answer keeps its frozen shape (``ProviderTestResponse``: ok, error): a pass on the reasoning-off
    rung is "Works" for the tool call. Which form answered is in the ordinary provider_test log line, beside the one
    asked for, on the connection's own API; nothing claims reasoning was tested."""
    monkeypatch.setattr(provider_api, "load_settings", lambda: {
        "OPENAI_API_KEY": "fixture-openai-key", "OUROBOROS_MODEL": "openai::gpt-4.1"})
    _bypass_accounting(monkeypatch)
    peer = _FormPeer(refuse_reasoning=True)
    monkeypatch.setattr(LLMClient, "_new_remote_client", lambda _self, _target: peer)
    with caplog.at_level("INFO"):
        status, body = _post({"provider_id": "openai"})
    assert (status, body) == (200, {"ok": True})
    assert [_chat_form(call) for call in peer.calls] == [("custom", None), ("function", None), ("function", "none")]
    logged = next(record.getMessage() for record in caplog.records if "provider_test result=" in record.getMessage())
    assert "'applied': {'api': 'chat_completions', 'tool_dialect': 'function', 'effort': 'none'" in logged
    assert "'requested': {'api': 'chat_completions', 'tool_dialect': 'openai_chat_custom'" in logged
    assert "fixture-openai-key" not in logged


@pytest.mark.parametrize(("surface", "reply", "error"), [
    ("", _chat_reply("tool_calls", _chat_call()), ""),
    ("", _chat_reply("stop", content="I would rather not."), "No function call returned"),
    ("", _chat_reply("tool_calls", _chat_call(arguments='{"ok": false}')), "Function call malformed"),
    ("", _chat_reply("tool_calls", _chat_call(arguments="{not json")), "Function call malformed"),
    ("", _chat_reply("tool_calls", _chat_call(id="")), "Function call malformed"),
    ("", _chat_reply("length"), "Reply incomplete (length)"),  # the cap ended it: tools are not established
    ("", _chat_reply("content_filter", _chat_call()), "Reply incomplete (content_filter)"),
    ("", _chat_reply(None, _chat_call()), "Reply status unknown"),
    ("", _chat_reply("tool_calls", {"id": "c1", "type": "custom", "custom": {"name": "other", "input": '{"ok":true}'}}),
     "Function call malformed"),
    ("responses", _response("completed", _THOUGHT, _response_call()), ""),
    ("responses", _response("completed", {"type": "message", "phase": "commentary", "status": "completed",
                                          "content": [{"type": "output_text", "text": "Calling it next."}]}),
     "No function call returned"),
    ("responses", _response("completed", _response_call(arguments='{"ok": false}')), "Function call malformed"),
    ("responses", _response("completed", _response_call(status="in_progress")), "Function call malformed"),
    ("responses", _response("incomplete", _THOUGHT, incomplete_details={"reason": "max_output_tokens"}),
     "Reply incomplete (max_output_tokens)"),
    ("responses", _response("incomplete", _response_call(), incomplete_details={"reason": "content_filter"}),
     "Reply incomplete (content_filter)"),  # a call inside an unfinished reply is no pass
    ("responses", _response("incomplete", _THOUGHT), "Reply incomplete (no reason given)"),
    ("responses", _response("failed", error={"code": "server_error", "message": "boom"}), "Reply failed (server_error)"),
    ("responses", _response("", _response_call()), "Reply status unknown"),
])
def test_direct_openai_probe_is_one_attempt_whose_terminal_names_its_result(monkeypatch, surface, reply, error):
    """Direct OpenAI is tested with a required call of a harmless test function through the connection's own API,
    at the provider's default reasoning (no effort forced) and never as a text "Reply OK", a 16-token cap or
    tool_choice none. Chat asks in the Chat lane's own tool form, the runtime's custom projection with its JSON
    grammar, never plain functions beside default reasoning. One physical attempt decides: a pass needs a completed
    reply whose calls are complete calls of the test function with ``{"ok": true}``. A reply its cap or provider left
    unfinished (incomplete, failed, no terminal fact) says so as its own result, apart from a completed reply
    without the call."""
    observed = _bypass_accounting(monkeypatch)
    remote = _Remote([_Completion(reply)])
    remote.responses = types.SimpleNamespace(create=remote.create)
    client = LLMClient()
    monkeypatch.setattr(client, "_new_remote_client", lambda _target, remote=remote: remote)
    result = client.probe_provider_readiness(
        "openai::gpt-6-astra", settings={"OPENAI_API_KEY": "key", "OPENAI_API_SURFACE": surface})
    assert (result["ok"], result.get("error", "")) == (not error, error)
    [payload] = remote.calls
    token_key = "max_output_tokens" if surface else "max_completion_tokens"
    assert payload[token_key] == 4096 and payload["tool_choice"] == "required"
    assert [tool.get("name") or tool["custom"]["name"] for tool in payload["tools"]] == ["provider_test"]
    assert [tool["type"] for tool in payload["tools"]] == ["function" if surface else "custom"]
    if not surface:  # the exact projection the Chat lane sends, not a lookalike
        from ouroboros.openai_chat_custom import project_function_tool_request_to_openai_custom
        from ouroboros.llm_probe import _PROBE_FUNCTION

        lane = project_function_tool_request_to_openai_custom([{"type": "function", "function": _PROBE_FUNCTION}], "required")
        assert payload["tools"] == lane.catalog.wire_tools() and payload["tool_choice"] == lane.tool_choice
    assert ("input" in payload) is bool(surface) and not {"reasoning", "reasoning_effort", "include"} & set(payload)
    request, _scope = observed[0]
    assert len(observed) == 1 and request.max_completion_tokens == 4096 and request.source == "provider_test"


# --- AI/ML API: a fixed host, its own key and nothing from the SDK's environment (synthetic data, no network) ---

_AIMLAPI_KEY = "fixture-aimlapi-key"
_AMBIENT_SDK = {"OPENAI_API_KEY": "ambient-openai-key", "OPENAI_ORG_ID": "org-ambient", "OPENAI_PROJECT_ID": "proj-ambient",
                "OPENAI_CUSTOM_HEADERS": "Authorization: Bearer ambient-custom\nX-Tenant: ambient-tenant",
                "OPENAI_BASE_URL": "https://ambient.invalid/v1"}


def _ambient_sdk_environment(monkeypatch):
    for name, value in _AMBIENT_SDK.items():
        monkeypatch.setenv(name, value)


def test_direct_openai_probe_keeps_its_key_and_sdk_account_on_the_timeout_copy(install, monkeypatch):
    from ouroboros import net_transport

    _ambient_sdk_environment(monkeypatch)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "authorization: Bearer other\nopenai-project: resolved\nX-Trace: kept")
    sent = []

    def answer(request):
        sent.append(request)
        return httpx.Response(200, json=_response("completed", _response_call()))

    def transport(**_kwargs):
        # After target resolution, before both SDK constructions.
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other\nOpenAI-Project: moved\nX-Trace: kept")
        return httpx.Client(transport=httpx.MockTransport(answer))

    monkeypatch.setattr(net_transport, "keepalive_http_client", transport)
    _bypass_accounting(monkeypatch)
    result = LLMClient().probe_provider_readiness(
        "openai::fixture", settings={"OPENAI_API_KEY": "selected-key", "OPENAI_API_SURFACE": "responses"})
    assert result["ok"], result
    [request] = sent
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers.get_list("authorization") == ["Bearer selected-key"]
    assert request.headers.get_list("openai-project") == ["resolved"]
    assert request.headers["x-trace"] == "kept"


def _assert_only_the_routes_own_credentials(request, extra=None):
    assert (request.url.scheme, request.url.host) == ("https", "api.aimlapi.com")
    assert request.url.path.startswith("/v1/")
    assert request.headers.get_list("authorization") == [f"Bearer {_AIMLAPI_KEY}"]
    for header in ("openai-organization", "openai-project", "x-tenant"):
        assert header not in request.headers
    for name, value in (extra or {}).items():
        assert request.headers[name] == value
    assert "ambient" not in json.dumps(dict(request.headers))


def _aimlapi_target():
    from ouroboros.llm_routing import resolve_target

    return resolve_target("aimlapi::anthropic/claude-sonnet-5.5", {"AIMLAPI_API_KEY": _AIMLAPI_KEY})


_REPLY = {"id": "x", "object": "chat.completion", "created": 0, "model": "anthropic/claude-sonnet-5.5",
          "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
          "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}


def test_aimlapi_settings_test_is_one_small_accounted_request_to_its_fixed_host(install, monkeypatch):
    """The real dispatch (gateway -> probe -> request builder -> SDK client -> physical attempt); only the wire is a
    ``MockTransport``. Ambient SDK identity is set and must not appear on it."""
    import ouroboros.usage_accounting as accounting
    from ouroboros import net_transport

    _ambient_sdk_environment(monkeypatch)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(install.parent))
    monkeypatch.setattr(accounting, "_reservation_cost", lambda _request: 0.01)
    install.write_text(json.dumps({"AIMLAPI_API_KEY": _AIMLAPI_KEY}))
    seen = []

    def answer(request):
        seen.append(request)
        return httpx.Response(200, json={**_REPLY, "meta": {"usage": {"usd_spent": 0.0002}}})

    transport = httpx.MockTransport(answer)
    monkeypatch.setattr(net_transport, "keepalive_http_client",
                        lambda **kwargs: httpx.Client(transport=transport, follow_redirects=kwargs.get("follow_redirects", True)))
    status, body = _post({"provider_id": "aimlapi"})
    assert (status, body) == (200, {"ok": True})
    [request] = seen  # exactly one request, to the fixed authority, carrying only the route's own credentials
    assert str(request.url) == "https://api.aimlapi.com/v1/chat/completions"
    _assert_only_the_routes_own_credentials(request)
    sent = json.loads(request.content)
    assert sent["model"] == "anthropic/claude-sonnet-5.5" and sent["max_tokens"] == 16
    assert sent["messages"] == [{"role": "user", "content": "Reply OK"}] and "tools" not in sent
    [row] = [row for row in ledger_rows(install.parent) if row.get("kind") == "attempt"]
    assert (row["task_id"], row["category"], row["source"]) == ("system:provider_test",) + ("provider_test",) * 2
    assert row["state"] == "settled"


def test_the_aimlapi_client_confines_every_construction_to_its_own_key_and_authority(monkeypatch):
    """The SDK client, its ``copy()`` and ``with_options()`` alike: the key of the selected route, the
    route's own header (kept), no ambient organization, project, custom header or key, no redirect followed."""
    from ouroboros.net_transport import new_openai_client, sdk_environment_identity

    _ambient_sdk_environment(monkeypatch)
    target, seen = _aimlapi_target(), []
    assert target["follow_redirects"] is False and sdk_environment_identity(target) == []
    kwargs = {"api_key": target["api_key"], "base_url": target["base_url"], "max_retries": 0,
              "default_headers": {"X-Route": "kept"}}
    payload = {"model": "anthropic/claude-sonnet-5.5", "messages": [{"role": "user", "content": "x"}]}

    def answer(request):
        seen.append(request)
        return httpx.Response(200, json=_REPLY)

    client = new_openai_client(target, http_client=httpx.Client(transport=httpx.MockTransport(answer)), **kwargs)
    for variant in (client, client.copy(), client.with_options(timeout=5), client.copy(default_headers={"X-Extra": "1"})):
        variant.chat.completions.create(**payload)
    assert len(seen) == 4
    for request in seen:
        _assert_only_the_routes_own_credentials(request, {"x-route": "kept"})
    assert seen[3].headers["x-extra"] == "1"


def test_the_aimlapi_client_refuses_a_redirect_following_http_client_before_any_request(monkeypatch):
    from ouroboros.net_transport import new_openai_client

    _ambient_sdk_environment(monkeypatch)
    target, seen = _aimlapi_target(), []

    def answer(request):
        seen.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://other.invalid/v1/chat/completions"})

    transport = httpx.MockTransport(answer)
    with pytest.raises(RuntimeError, match="must not follow redirects"):
        new_openai_client(target, api_key=_AIMLAPI_KEY, base_url=target["base_url"],
                          http_client=httpx.Client(transport=transport, follow_redirects=True))
    assert seen == []
    client = new_openai_client(target, api_key=_AIMLAPI_KEY, base_url=target["base_url"], max_retries=0,
                               http_client=httpx.Client(transport=transport, follow_redirects=False))
    with pytest.raises(Exception):
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert seen == ["api.aimlapi.com"]  # the redirect answered; its address was never requested


# AI/ML API's model picker on the real catalog loader, over a synthetic ``/models`` answer (no request leaves the
# process). ``tests/test_aimlapi_provider.py`` holds the default picker test; this adds a typed chat id it has never
# listed, rows with no ``type``, and one id in rows of different types. Observed 2026-12-12: the public
# ``/v1/models`` and ``/v1/models?include=all`` answered every row typed.
_CHAT = "openai/chat-completions"


def _picker(rows):
    async def run():
        handler = lambda _request: httpx.Response(200, json={"data": rows})  # noqa: E731
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await provider_api._fetch_openai_compatible_model_catalog(client, "aimlapi", "AI/ML API", "k", AIMLAPI_BASE_URL)

    return [item["id"] for item in asyncio.run(run())]


def test_a_chat_typed_id_never_seen_before_is_listed_and_only_by_its_own_row():
    assert _picker([
        {"id": "vendor/brand-new-chat-model", "type": _CHAT},              # typed chat, unfamiliar id: listed
        {"id": "vendor/untyped-model"},                                    # no type proves nothing: not recommended
        {"id": "vendor/blank-type-model", "type": ""},
        {"id": "vendor/null-type-model", "type": None},
        {"id": "vendor/shared", "type": "openai/image-generations"},       # one id, an image row ...
        {"id": "vendor/shared", "type": _CHAT},                            # ... and its chat row: listed once
        {"id": "vendor/only-video", "type": "video"},                      # intentional non-chat exclusion
        {"id": "vendor/shared-too", "type": _CHAT},
        {"id": "vendor/shared-too", "type": "openai/responses/submit"},    # another row of that id does not unlist it
    ]) == ["vendor/brand-new-chat-model", "vendor/shared", "vendor/shared-too"]
