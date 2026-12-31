"""One selection for a service request: its route, its account and the document its key came from.

Round-3 corrections to the staged service-request candidate. Every case is synthetic: no provider is
addressed, no credential is real, and each transport seam is a stub that only records what it was handed.
"""
from __future__ import annotations

import pytest


def _route_key() -> str:
    from ouroboros.route_choice import ROUTE_SETTING_KEYS
    from ouroboros.settings_integrity import _next_task_setting

    key = sorted(ROUTE_SETTING_KEYS)[0]
    assert _next_task_setting(key), "the premise: every route key is a next-task key"
    return key


def test_a_task_snapshot_outranks_the_scoped_environment_in_both_readers(monkeypatch):
    """The reader handed one environment and the reader that finds the scope's own answer a task's key alike."""
    from ouroboros import route_choice, settings_integrity

    key = _route_key()
    monkeypatch.setenv(key, "process-value")
    snapshot = settings_integrity.TaskSettingsSnapshot(settings={}, environ={key: "task-value"})
    token = settings_integrity._TASK_SETTINGS.set(snapshot)
    try:
        with route_choice.live_route_scope() as read:
            assert read(key) == "task-value"
            assert settings_integrity.runtime_setting(key, "") == "task-value"
            assert settings_integrity.entry_setting(key, "") == "task-value"
    finally:
        settings_integrity._TASK_SETTINGS.reset(token)


def test_the_witnessed_document_is_the_one_the_scope_captured(monkeypatch):
    """The witness is the document stamp of the scope's one reading (in ``settings_snapshot``'s shape, no device
    number), never a second stat taken after it: a save landing after the capture moves ``settings_snapshot`` but not
    the scoped witness, and a nested scope reuses the outer reading."""
    from ouroboros import provider_connections, route_choice

    stamp = ("/app/settings.json", 7, 1, 10, 100)  # _document_stamp: path, dev, ino, mtime_ns, size
    signature = route_choice._route_input_signature()
    effective = {"OUROBOROS_MODEL": "openai::x"}
    monkeypatch.setattr(route_choice, "_document_stamp", lambda: stamp)
    monkeypatch.setattr(route_choice, "_VIEW", (stamp, signature, effective, dict(effective)))
    identities = [("/app/settings.json", 1, 10, 100)]
    monkeypatch.setattr(provider_connections, "settings_snapshot", lambda: identities[0])
    assert route_choice.witnessed_settings_snapshot() == ("/app/settings.json", 1, 10, 100)  # outside: reads now
    with route_choice.live_route_scope():
        # the reading's own stamp, device number dropped: the very document the view's keys came from
        assert route_choice.witnessed_settings_snapshot() == ("/app/settings.json", 1, 10, 100)
        identities[0] = ("/app/settings.json", 2, 20, 200)  # an ordinary save lands after the capture
        assert route_choice.witnessed_settings_snapshot() == ("/app/settings.json", 1, 10, 100)
        assert provider_connections.settings_snapshot() != route_choice.witnessed_settings_snapshot()
        with route_choice.live_route_scope():  # a nested scope reuses the outer reading
            assert route_choice.witnessed_settings_snapshot() == ("/app/settings.json", 1, 10, 100)
    assert route_choice.witnessed_settings_snapshot() == ("/app/settings.json", 2, 20, 200)


@pytest.mark.parametrize("account", ["acct-7", ""])
def test_naming_sends_the_account_it_selected(monkeypatch, account):
    """Empty Auto is forwarded as "", so dispatch cannot re-read a pin that moved after the selection."""
    from ouroboros import model_slots, project_naming

    seen: dict = {}

    class _Client:
        def chat(self, **kwargs):
            seen.update(kwargs)
            return "A title", {}

    monkeypatch.setattr(project_naming, "_light_naming_route", lambda use_local, read: ("codex=gpt-x", False))
    monkeypatch.setattr(model_slots, "route_binding", lambda model, use_local, role: (model, use_local, account))
    project_naming.llm_project_name("Sketch the lighthouse.", llm_client=_Client())
    assert seen["model_account_override"] == account
    assert seen["model_role"] == "light"


def _gigachat_target(**over):
    target = {"provider": "gigachat", "connection": "", "api_key": "auth-key", "scope": "GIGACHAT_API_PERS",
              "base_url": "", "verify_ssl_certs": True, "resolved_model": "GigaChat"}
    target.update(over)
    return target


@pytest.mark.parametrize("rotated", [False, True], ids=["cold", "rotated"])
def test_concurrent_calls_share_the_same_gigachat_client(monkeypatch, rotated):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ouroboros.llm import LLMClient

    ready = Barrier(2, timeout=10)

    def build(target, **options):
        ready.wait()  # both lookups missed; neither has published its client yet
        return object()

    client = LLMClient()
    if rotated:
        from ouroboros import net_transport

        monkeypatch.setattr(client, "_new_gigachat_client", lambda *args, **kwargs: object())
        monkeypatch.setattr(net_transport, "extra_ca_bundle", lambda: "old.pem")
        old = client._get_gigachat_client(_gigachat_target())
        monkeypatch.setattr(net_transport, "extra_ca_bundle", lambda: "replacement.pem")
    monkeypatch.setattr(client, "_new_gigachat_client", build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(client._get_gigachat_client, [_gigachat_target(), _gigachat_target()])
    assert a is b is client._get_gigachat_client(_gigachat_target())
    if rotated:
        assert a is not old


def test_slow_gigachat_construction_does_not_displace_a_newer_client(monkeypatch):
    from itertools import chain, repeat

    from ouroboros import net_transport
    from ouroboros.llm import LLMClient

    client = LLMClient()
    target = _gigachat_target()
    roots = chain(["initial", "slow"], repeat("new"))
    monkeypatch.setattr(net_transport, "extra_ca_bundle", lambda: next(roots))
    installed = []

    def build(target, *, trust, **kwargs):
        if trust[0] == "slow":  # a newer lookup finishes while this constructor is still running
            installed.append(client._get_gigachat_client(target))
        return object()

    monkeypatch.setattr(client, "_new_gigachat_client", build)
    client._get_gigachat_client(target)
    client._get_gigachat_client(target)
    assert client._get_gigachat_client(target) is installed[0]


def test_competing_gigachat_rotation_still_publishes_after_cold_build_wins(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event

    from ouroboros import net_transport
    from ouroboros.llm import LLMClient

    client = LLMClient()
    target = _gigachat_target()
    current_bundle = "old.pem"
    monkeypatch.setattr(net_transport, "extra_ca_bundle", lambda: current_bundle)

    old_building = Event()
    release_old = Event()
    new_barrier = Barrier(3, timeout=10)
    release_new = Event()
    built = []

    def build(target, *, trust, **kwargs):
        built.append(trust[0])
        if trust[0] == "old.pem":
            old_building.set()
            assert release_old.wait(timeout=10)
        else:
            new_barrier.wait()
            assert release_new.wait(timeout=10)
        return object()

    monkeypatch.setattr(client, "_new_gigachat_client", build)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_old = pool.submit(client._get_gigachat_client, target)
        assert old_building.wait(timeout=10)
        current_bundle = "new.pem"
        fut_new_1 = pool.submit(client._get_gigachat_client, target)
        fut_new_2 = pool.submit(client._get_gigachat_client, target)
        new_barrier.wait()
        release_old.set()
        client_old = fut_old.result(timeout=10)
        release_new.set()
        client_new_1 = fut_new_1.result(timeout=10)
        client_new_2 = fut_new_2.result(timeout=10)

    assert client_new_1 is client_new_2 is client._get_gigachat_client(target)
    assert client_new_1 is not client_old
    assert built.count("new.pem") == 2 and built.count("old.pem") == 1


def test_a_reused_client_keeps_each_connection_and_token_apart(monkeypatch):
    """Equal credentials and endpoint are not one identity: a named connection never borrows the operator token."""
    from ouroboros import llm_gigachat
    from ouroboros.llm import LLMClient

    built: list = []
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", lambda client: client)

    def fake_new(self, target, timeout=None, max_retries=None, *, trust=None):
        built.append(dict(target))
        return object()

    monkeypatch.setattr(LLMClient, "_new_gigachat_client", fake_new)
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "operator-token")
    client = LLMClient()
    builtin = client._get_gigachat_client(_gigachat_target())
    named = client._get_gigachat_client(_gigachat_target(connection="work"))
    explicit_empty = client._get_gigachat_client(_gigachat_target(access_token=""))
    assert len({id(builtin), id(named), id(explicit_empty)}) == 3, "three selections, three clients"
    assert len(built) == 3
    assert "access_token" not in built[0], "the built-in keeps the operator's headless token"
    assert built[1]["connection"] == "work"
    # Reuse of one selection still shares its client.
    assert client._get_gigachat_client(_gigachat_target(connection="work")) is named
    assert len(built) == 3


@pytest.mark.parametrize("draft_token", [None, "", "draft-token"])
def test_provider_test_uses_only_the_draft_token(monkeypatch, draft_token):
    """A Provider Test cannot borrow the runtime token; an explicit draft token still reaches the client."""
    from ouroboros import llm_probe
    from ouroboros.llm import LLMClient

    built: list = []
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "operator-token")

    class _Stub:
        def chat(self, payload):
            raise RuntimeError("no provider is addressed by this test")

    def fake_new(self, target, timeout=None, max_retries=None):
        built.append(dict(target))
        return _Stub()

    monkeypatch.setattr(LLMClient, "_new_gigachat_client", fake_new)
    client = LLMClient()
    target = _gigachat_target(api_key="")
    if draft_token is not None:
        target["access_token"] = draft_token
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model, settings=None: dict(target))
    result = llm_probe.probe_provider_readiness(client, "gigachat::GigaChat", settings={})
    if draft_token:
        assert [target["access_token"] for target in built] == [draft_token]
    else:
        assert built == []
        assert not result["ok"] and result["exception_type"] == "ProviderNotConfigured"


def test_a_named_connection_never_borrows_the_operator_token(monkeypatch):
    """With no auth of its own it is not configured, and no client is built on the environment's token."""
    from ouroboros import llm_probe
    from ouroboros.llm import LLMClient

    built: list = []
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "operator-token")
    monkeypatch.setattr(LLMClient, "_new_gigachat_client",
                        lambda self, target, timeout=None, max_retries=None: built.append(dict(target)))
    client = LLMClient()
    target = _gigachat_target(connection="work", api_key="")
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model, settings=None: dict(target))
    result = llm_probe.probe_provider_readiness(client, "gigachat::GigaChat", settings={})
    assert result["ok"] is False and result["exception_type"] == "ProviderNotConfigured", result
    assert built == []


def test_gigachat_readiness_asks_the_effective_token_not_the_ambient_one(monkeypatch):
    """Readiness uses the same effective token construction and the cache identity use: an explicit empty token on
    the built-in connection is not admitted on the environment's, an explicit nonempty one wins, the built-in without
    a field keeps the operator's headless token, and a named connection never borrows it."""
    from ouroboros.credential_refusal import gigachat_auth_ready, gigachat_effective_access_token

    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "operator-token")
    builtin = {"provider": "gigachat", "connection": "", "api_key": "", "user": "", "password": ""}
    assert gigachat_effective_access_token({**builtin, "access_token": ""}) == ""
    assert not gigachat_auth_ready({**builtin, "access_token": ""}), "explicit empty suppresses the environment"
    assert gigachat_effective_access_token({**builtin, "access_token": "draft"}) == "draft"
    assert gigachat_auth_ready({**builtin, "access_token": "draft"})
    assert gigachat_effective_access_token(builtin) == "operator-token"
    assert gigachat_auth_ready(builtin), "the built-in keeps the operator's headless token"
    named = {**builtin, "connection": "work"}
    assert gigachat_effective_access_token(named) == ""
    assert not gigachat_auth_ready(named), "a named connection never borrows the environment token"
    assert gigachat_auth_ready({**named, "api_key": "own-key"})
