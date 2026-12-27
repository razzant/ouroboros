"""Explicit operator consumer over synthetic stores and fake HTTP only."""
import json
import os
import queue
import subprocess
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import openrouter_cost as cost, usage_accounting as usage, usage_store
from ouroboros.task_results import load_task_result, write_task_result
from scripts import reconcile_openrouter_cost as command
from tests._shared import suite_python
from tests._store_shared import release_store_handles

TARGET = {"provider": "openrouter", "base_url": "https://router.example/api/v1", "api_key": "test-original-key"}


def current(root, attempt_id):
    with usage_store.read(root) as txn:
        return txn.attempt(attempt_id)


@pytest.fixture
def env(tmp_path, monkeypatch):
    from supervisor import queue
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **k: False)
    monkeypatch.setattr(command, "_target", lambda _settings: TARGET)
    monkeypatch.setattr(command, "_saved_settings", lambda: {})
    monkeypatch.setattr("httpx.get", lambda *a, **k: pytest.fail("unexpected HTTP"))
    return tmp_path


def attempt(root, *, state="settled", generation="generation-selected", task="child", binding=None):
    request = usage.AttemptRequest(
        model="vendor/unseen-model", provider="openrouter", drive_root=root,
        task_id=task, root_task_id="root", parent_task_id="root",
        reservation_usd=5.0, global_limit_usd=100,
        provider_receipt_binding=binding or cost.binding_for_target(TARGET))
    payload = {"id": generation, "choices": [{"message": {"content": "kept answer"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 37, "completion_tokens": 11, "cached_tokens": 9}}
    if state == "settled":
        usage.execute_physical_attempt(request, lambda: payload,
                                       extractor=lambda p: (p["usage"], 2.0, False))
    else:
        def fail():
            usage.bind_provider_generation(generation)
            raise RuntimeError("physical failure")
        with pytest.raises(RuntimeError, match="physical failure"):
            usage.execute_physical_attempt(request, fail)
    attempt_id = usage.last_physical_attempt_capture().attempt_id
    for task_id in ("root", task):
        write_task_result(root, task_id, "cancelled", result="kept answer", root_task_id="root",
                          parent_task_id="root" if task_id != "root" else "")
    return current(root, attempt_id)


def receipt(root, row, price=0.25):
    return cost.retain_generation_receipt(root, row, {"data": {
        "id": row["provider_receipt_binding"]["generation_id"], "total_cost": price, "usage": 0.0}})


def invoke(root, row, capsys, *flags):
    code = command.main(["--data-root", str(root), "--attempt-id", row["attempt_id"], *flags])
    return code, json.loads(capsys.readouterr().out)["outcomes"][0]


def test_a_row_is_fetched_with_the_saved_key_that_bought_it(tmp_path, monkeypatch):
    """An added OpenRouter key's BYOK row reconciles on that key; a turned-off or unknown key is never chosen."""
    from ouroboros import config
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"OPENROUTER_API_KEY": "synthetic-builtin-key", "OUROBOROS_CONNECTIONS": [
        {"kind": "openrouter", "name": "credits", "api_key": "synthetic-added-key"},
        {"kind": "openrouter", "name": "off", "api_key": "synthetic-off-key", "enabled": False}]}), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(config, "load_settings", lambda: pytest.fail("no settings migrations in operator lookup"))

    def bought_with(key):
        binding = cost.binding_for_target({"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1",
                                           "api_key": key})
        return {"provider": "openrouter", "provider_receipt_binding": {**binding, "generation_id": "gen-1"}}

    assert command._target_for(bought_with("synthetic-added-key"))["api_key"] == "synthetic-added-key"
    assert command._target_for(bought_with("synthetic-builtin-key"))["api_key"] == "synthetic-builtin-key"
    for unsent in ("synthetic-off-key", "synthetic-other-key"):  # the built-in answers and its GET refuses
        assert command._target_for(bought_with(unsent))["api_key"] == "synthetic-builtin-key"
    # The built-in key turned off: an added key's row still reconciles; a built-in row has no key to send.
    saved = json.loads(settings_path.read_text(encoding="utf-8"))
    saved["OUROBOROS_CONNECTIONS"].append({"kind": "openrouter", "name": "default", "enabled": False})
    settings_path.write_text(json.dumps(saved), encoding="utf-8")
    assert command._target_for(bought_with("synthetic-added-key"))["api_key"] == "synthetic-added-key"
    builtin_row = bought_with("synthetic-builtin-key")
    assert command._target_for(builtin_row)["api_key"] == ""
    assert cost.fetch_generation_receipt(tmp_path, builtin_row, command._target_for(builtin_row)) == {
        "status": "credential_unavailable"}


@pytest.mark.parametrize("given", ["saved", "launch"])
def test_a_row_bought_with_a_key_given_after_a_space_is_found_by_either_fingerprint(given, tmp_path, monkeypatch):
    """The key is sent and fingerprinted clean now; an earlier receipt fingerprinted it as it was given."""
    from ouroboros import config
    from ouroboros.llm_routing import resolve_target
    builtin, added = " synthetic-builtin-key", "\tsynthetic-added-key"
    settings = {"OPENROUTER_API_KEY": builtin, "OUROBOROS_CONNECTIONS": [
        {"kind": "openrouter", "name": "credits", "api_key": added}]}
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr("httpx.get", lambda *a, **k: pytest.fail("unexpected HTTP"))

    def give(rows):
        document = {**settings, "OUROBOROS_CONNECTIONS": rows}
        settings_path.write_text(json.dumps(document if given == "saved" else {}), encoding="utf-8")
        for key, value in document.items() if given == "launch" else ():
            monkeypatch.setenv(key, value if isinstance(value, str) else json.dumps(value))

    give(settings["OUROBOROS_CONNECTIONS"])
    turned_off = []
    for route, key in (("openrouter::m", builtin), ("openrouter@credits::m", added)):
        sent = resolve_target(route, settings)
        assert sent["api_key"] == key.strip()
        for bought in (sent, {**sent, "api_key": key}):
            binding = cost.binding_for_target(bought)
            for endpoint in (binding["endpoint"], binding["endpoint"].rstrip("/")):  # and a legacy receipt's lossy one
                row = {"provider": "openrouter", "provider_receipt_binding": {
                    **binding, "endpoint": endpoint, "generation_id": "gen-1"}}
                assert cost.binding_for_target(command._target_for(row)) == binding
                turned_off += [row] if key == builtin else []
    # The built-in key turned off: neither spelling brings back its address, so nothing is sent for its rows.
    give([*settings["OUROBOROS_CONNECTIONS"], {"kind": "openrouter", "name": "default", "enabled": False}])
    assert [cost.fetch_generation_receipt(tmp_path, row, command._target_for(row))["status"] for row in turned_off] == [
        "credential_unavailable", "legacy_endpoint_unverified"] * 2


@pytest.mark.parametrize("named", [False, True])
def test_old_binding_keeps_its_identity_but_get_sends_the_clean_launch_key(tmp_path, monkeypatch, named):
    from ouroboros import config
    from ouroboros.settings_launch_inputs import list_layer_key

    key, api = " synthetic-launch-key\t", "OUROBOROS_CONNECTIONS"
    target = {**TARGET, "base_url": "https://openrouter.ai/api/v1", "api_key": key}
    row = attempt(tmp_path, binding=cost.binding_for_target(target))
    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-key" if named else key)
    monkeypatch.setenv(api, json.dumps([{"kind": "openrouter", "name": "credits", "api_key": key}] if named else []))
    layer = {api: [], list_layer_key(api): {"choices": {}}}
    path.write_text(json.dumps(layer))
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs["headers"]["Authorization"]))
        return httpx.Response(200, json={"data": {"id": "generation-selected", "total_cost": 0.25}})

    monkeypatch.setattr(httpx, "get", get)
    result = cost.fetch_generation_receipt(tmp_path, row, command._target_for(row))
    assert result["status"] == "price" and result["credential_sha256"] == row["provider_receipt_binding"]["credential_sha256"]
    assert current(tmp_path, row["attempt_id"]) == row
    assert calls == [(target["base_url"] + "/generation", "Bearer synthetic-launch-key")]
    layer[list_layer_key(api)]["choices"]["openrouter@" + ("credits" if named else "default")] = {"enabled": False}
    if not named:
        layer[api] = [{"kind": "openrouter", "name": "default", "enabled": False}]
    path.write_text(json.dumps(layer))
    refused = cost.fetch_generation_receipt(tmp_path, row, command._target_for(row))
    assert refused["status"] == ("credential_mismatch" if named else "credential_unavailable")
    assert len(calls) == 1


def test_a_second_read_cannot_mix_an_enabled_key_and_a_disabled_replacement(tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros import settings_integrity as si

    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("unexpected HTTP"))
    path.write_text(json.dumps({"OPENROUTER_API_KEY": "key-a"}))
    disabled = {"OPENROUTER_API_KEY": " key-b", "OUROBOROS_CONNECTIONS": [
        {"kind": "openrouter", "name": "default", "enabled": False}]}
    binding = cost.binding_for_target({**TARGET, "base_url": "https://openrouter.ai/api/v1", "api_key": " key-b"})
    row = {"provider": "openrouter", "provider_receipt_binding": {**binding, "generation_id": "gen-1"}}
    read, reads = si.read_settings_json_strict, []

    def rotate(*args, **kwargs):
        reads.append(read(*args, **kwargs))
        path.write_text(json.dumps(disabled))
        return reads[-1]

    monkeypatch.setattr(si, "read_settings_json_strict", rotate)
    target = command._target_for(row)
    assert len(reads) == 1 and target["api_key"] == "key-a"
    assert cost.fetch_generation_receipt(tmp_path, row, target) == {"status": "credential_mismatch"}
    assert command._target_for(row)["api_key"] == ""


def test_configured_target_reads_existing_key_without_settings_migration(tmp_path, monkeypatch):
    from ouroboros import config
    settings_path = tmp_path / "settings.json"
    original = b'{"OPENROUTER_API_KEY": "synthetic-original-key", "unrelated": "preserved"}'
    settings_path.write_bytes(original)
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(config, "load_settings", lambda: pytest.fail("no settings migrations in operator lookup"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-environment-key")
    target = command._target(command._saved_settings())
    assert target["provider"] == "openrouter" and target["api_key"] == "synthetic-original-key"
    assert target["base_url"] == "https://openrouter.ai/api/v1"
    assert settings_path.read_bytes() == original
    # A mirror of the old document cannot bring its key back after removal.
    mirror = {}
    config.apply_settings_to_env(json.loads(original), environ=mirror, keys={"OPENROUTER_API_KEY"})
    assert mirror["OPENROUTER_API_KEY"] == target["api_key"]
    for name, value in mirror.items():
        monkeypatch.setenv(name, value)
    settings_path.write_text("{}")
    assert not command._saved_settings()["OPENROUTER_API_KEY"]


def test_default_missing_store_never_creates_or_imports_history(tmp_path, capsys):
    assert command.main(["--data-root", str(tmp_path), "--attempt-id", "missing"]) == 1
    assert json.loads(capsys.readouterr().out)["outcomes"] == [
        {"attempt_id": "missing", "status": "store_unavailable"}]
    assert list(tmp_path.iterdir()) == []


def test_default_does_not_reimport_store_removed_during_inspection(env, capsys, monkeypatch):
    row = attempt(env)
    store_path = env / usage_store.STORE_REL
    held = usage_store.hold
    def removed_before_open(root, **kwargs):
        release_store_handles(store_path)  # another remover; this process's idle handle blocks it on Windows
        store_path.rename(store_path.with_suffix(".gone"))
        return held(root, **kwargs)
    monkeypatch.setattr(usage_store, "hold", removed_before_open)
    code, result = invoke(env, row, capsys)
    assert code == 1 and result["status"] == "error"
    assert not store_path.exists()


def test_apply_does_not_reimport_store_removed_after_inspection(env, capsys, monkeypatch):
    row = attempt(env)
    receipt(env, row)
    store_path = env / usage_store.STORE_REL
    locked = usage._locked
    def removed_before_apply(root, **kwargs):
        release_store_handles(store_path)  # another remover; this process's idle handle blocks it on Windows
        store_path.rename(store_path.with_suffix(".gone"))
        return locked(root, **kwargs)
    monkeypatch.setattr(usage, "_locked", removed_before_apply)
    code, result = invoke(env, row, capsys, "--apply")
    assert code == 1 and result["status"] == "error"
    assert not store_path.exists()


@pytest.mark.parametrize("price", [0.0, 3.25])
def test_default_and_apply_have_no_http_and_preserve_price_only_facts(env, capsys, price):
    row = attempt(env)
    receipt(env, row, price)
    code, inspected = invoke(env, row, capsys)
    assert code == 0 and inspected["status"] == "inspect" and inspected["receipt_cost_usd"] == price
    assert current(env, row["attempt_id"]) == row
    code, applied = invoke(env, row, capsys, "--apply")
    assert code == 0 and applied["status"] == "applied"
    final = current(env, row["attempt_id"])
    assert final["cost_usd"] == price and final["cost_final"] is True
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "model", "root_task_id", "parent_task_id"):
        assert final[key] == row[key]
    with usage_store.read(env) as txn:
        assert txn.open_attempts() == []  # Price uncertainty never enlarges ownership.
    code, duplicate = invoke(env, row, capsys, "--apply")
    assert code == 0 and duplicate["status"] == "duplicate"


def test_fetch_is_one_explicit_get_and_does_not_imply_apply(env, capsys, monkeypatch):
    row = attempt(env)
    calls = []
    def get(url, **kwargs):
        calls.append((url, kwargs))
        with usage_store.hold(env):
            pass  # No money transaction spans HTTP.
        return SimpleNamespace(status_code=200, headers={}, close=lambda: None,
                               json=lambda: {"data": {"id": "generation-selected", "total_cost": 0, "usage": 0.0}})
    monkeypatch.setattr("httpx.get", get)
    code, fetched = invoke(env, row, capsys, "--fetch", "--attempt-id", row["attempt_id"])
    assert code == 0 and fetched["status"] == "retained" and len(calls) == 1
    assert calls[0][0] == TARGET["base_url"] + "/generation"
    assert calls[0][1]["params"] == {"id": "generation-selected"}
    assert calls[0][1]["follow_redirects"] is False
    assert calls[0][1]["timeout"] == httpx.Timeout(15.0, connect=5.0)
    assert current(env, row["attempt_id"]) == row
    # Restart at receipt-before-ledger window: even --fetch --apply reads the
    # retained source first, with the original key now unavailable.
    monkeypatch.setattr(command, "_target", lambda _settings: pytest.fail("retained price needs no key"))
    code, result = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 0 and result["status"] == "applied" and len(calls) == 1


@pytest.mark.parametrize("base, expected", [
    ("https://OPENROUTER.ai:443/api/v1/", "https://openrouter.ai/api/v1/"),
    ("https://router.example/Tenant", "https://router.example/Tenant/"),
    ("https://router.example/Tenant/", "https://router.example/Tenant/"),
    ("https://router.example/Tenant//", "https://router.example/Tenant//"),
    ("https://router.example/%41%2fb/", "https://router.example/%41%2fb/"),
])
def test_new_bindings_preserve_sdk_path_for_explicit_get(env, capsys, monkeypatch, base, expected):
    target = {**TARGET, "base_url": base}
    binding = cost.binding_for_target(target)
    assert binding["endpoint"] == expected
    row = attempt(env, binding=binding)
    monkeypatch.setattr(command, "_target", lambda _settings: target)
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"data": {"id": "generation-selected", "total_cost": 1}})

    def get(url, *, verify=True, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(handle), verify=verify) as client:
            return client.get(url, **kwargs)

    monkeypatch.setattr("httpx.get", get)
    assert invoke(env, row, capsys, "--fetch")[1]["status"] == "retained"
    [request] = calls
    assert request.url.copy_with(query=None) == httpx.URL(expected + "generation")
    assert request.url.raw_path.endswith((expected.split("/", 3)[3] + "generation?id=generation-selected").encode())
    assert request.headers["Authorization"] == "Bearer test-original-key"


def test_other_namespace_cannot_reconcile_even_with_the_same_key(env, capsys, monkeypatch):
    target = {**TARGET, "base_url": "https://router.example/Tenant//"}
    row = attempt(env, binding=cost.binding_for_target(target))
    monkeypatch.setattr(command, "_target", lambda _settings: {**target, "base_url": "https://router.example/Tenant/"})
    assert invoke(env, row, capsys, "--fetch")[1]["status"] == "credential_mismatch"
    assert current(env, row["attempt_id"]) == row


def test_legacy_public_spelling_cannot_fetch_but_exact_retained_price_still_applies(env, capsys, monkeypatch):
    target = {**TARGET, "base_url": "https://openrouter.ai/api/v1"}
    binding = {**cost.binding_for_target(target), "endpoint": target["base_url"]}
    row = attempt(env, binding=binding)
    monkeypatch.setattr(command, "_target", lambda _settings: target)
    assert invoke(env, row, capsys, "--fetch")[1]["status"] == "legacy_endpoint_unverified"
    assert current(env, row["attempt_id"]) == row
    receipt(env, row, 0.125)
    monkeypatch.setattr(command, "_target", lambda _settings: pytest.fail("retained price needs no key"))
    assert invoke(env, row, capsys, "--fetch", "--apply")[1]["status"] == "applied"
    assert current(env, row["attempt_id"])["cost_usd"] == 0.125


def legacy_attempt(root, target=TARGET, *, task="child"):
    binding = {**cost.binding_for_target(target), "endpoint": target["base_url"].rstrip("/")}
    return attempt(root, state="unresolved", binding=binding, task=task)


@pytest.mark.parametrize("named", [False, True])
def test_legacy_preview_confirm_one_get_and_apply_later(env, capsys, monkeypatch, named):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    target = {**TARGET, "base_url": "https://router.example/api/v1//"}
    if named:
        target = {**TARGET, "base_url": "https://openrouter.ai/api/v1"}
        monkeypatch.setattr(command, "_target", lambda _settings: {**target, "api_key": "synthetic-builtin-key"})
        monkeypatch.setattr(command, "_saved_settings", lambda: {"OUROBOROS_CONNECTIONS": [
            {"kind": "openrouter", "name": "credits", "api_key": target["api_key"]}]})
    else:
        monkeypatch.setattr(command, "_target", lambda _settings: target)
    row = legacy_attempt(env, target)
    expected = cost.binding_for_target(target)["endpoint"] + "generation"
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"data": {"id": "generation-selected", "total_cost": 0.125}})

    def get(url, *, verify=True, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(handle), verify=verify) as client:
            return client.get(url, **kwargs)

    monkeypatch.setattr("httpx.get", get)
    code, preview = invoke(env, row, capsys)
    assert code == 0 and preview["status"] == "inspect" and preview["legacy_endpoint_candidate"] == expected
    code, pending = invoke(env, row, capsys, "--fetch")
    assert code == 1 and pending["status"] == "legacy_endpoint_unverified"
    assert pending["legacy_endpoint_candidate"] == expected
    assert not calls and current(env, row["attempt_id"]) == row
    assert invoke(env, row, capsys, "--fetch", "--confirm-legacy-endpoint", expected)[1]["status"] == "retained"
    [request] = calls
    assert request.url.copy_with(query=None) == httpx.URL(expected)
    assert request.url.params == httpx.QueryParams({"id": "generation-selected"})
    assert request.headers["Authorization"] == "Bearer test-original-key"
    retained = cost.read_retained_receipt(env, row)
    evidence = cost.read_blob_ref(env, retained["evidence_ref"])
    assert evidence["endpoint"] == retained["endpoint"] == row["provider_receipt_binding"]["endpoint"]
    assert evidence["legacy_lookup"] == retained["legacy_lookup"] == {
        "recipient": expected, "confirmed_recipient": expected}
    assert not cost.validate_retained_receipt(env, row["attempt_id"], {**retained, "legacy_lookup": None})
    assert current(env, row["attempt_id"]) == row
    monkeypatch.setattr(command, "_target", lambda _settings: pytest.fail("retained price needs no credential"))
    assert invoke(env, row, capsys, "--fetch")[1]["status"] == "retained"
    assert invoke(env, row, capsys, "--apply")[1]["status"] == "applied"
    final = current(env, row["attempt_id"])
    assert final["cost_usd"] == 0.125 and final["cost_final"] is True
    for key in ("provider_receipt_binding", "physical_failure", "execution", "model", "task_id"):
        assert final.get(key) == row.get(key)
    reconcile_abandoned_usage(env)
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["typed_path", "configured_path", "configured_key", "other_id", "new_row",
                                    "userinfo", "query", "key_in_url", "ambiguous"])
def test_legacy_wrong_confirmation_or_incompatible_target_is_unsent(env, capsys, monkeypatch, change):
    target = {**TARGET, "base_url": "https://openrouter.ai/api/v1//"}
    row = legacy_attempt(env, target)
    expected = cost.binding_for_target(target)["endpoint"] + "generation"
    if change == "typed_path":
        expected = expected.replace("//generation", "/generation")
    elif change == "configured_path":
        target = {**target, "base_url": "https://openrouter.ai/sibling/"}
    elif change == "configured_key":
        target = {**target, "api_key": "synthetic-rotated-key"}
    elif change == "other_id":
        row = {**row, "attempt_id": "not-this-attempt"}
    elif change == "new_row":
        row = attempt(env, binding=cost.binding_for_target(target), task="peer")
    elif change == "userinfo":
        target = {**target, "base_url": "https://secret@openrouter.ai/api/v1//"}
    elif change == "query":
        target = {**target, "base_url": target["base_url"] + "?token=secret"}
    elif change == "key_in_url":
        target = {**target, "base_url": "https://router.example/test-original-key/"}
        row = legacy_attempt(env, target, task="peer")
        expected = target["base_url"] + "generation"
    elif change == "ambiguous":
        monkeypatch.setattr(command, "_saved_settings", lambda: {"OUROBOROS_CONNECTIONS": [
            {"kind": "openrouter", "name": "credits", "api_key": TARGET["api_key"]}]})
    monkeypatch.setattr(command, "_target", lambda _settings: target)
    code, result = invoke(env, row, capsys, "--fetch", "--confirm-legacy-endpoint", expected)
    assert code == 1 and result["status"] == {
        "other_id": "attempt_not_found", "typed_path": "legacy_endpoint_confirmation_mismatch",
        "new_row": "legacy_endpoint_not_applicable",
    }.get(change, "legacy_endpoint_unverified")
    assert "secret" not in str(result) and TARGET["api_key"] not in str(result)
    if change != "other_id":
        assert current(env, row["attempt_id"]) == row


def test_confirmation_without_explicit_fetch_or_single_attempt_is_refused(env, capsys):
    row, peer = legacy_attempt(env), legacy_attempt(env, task="peer")
    confirmation = ["--confirm-legacy-endpoint", "https://router.example/api/v1/generation"]
    for flags in (confirmation, ["--fetch", "--attempt-id", peer["attempt_id"], *confirmation],
                  ["--fetch", "--attempt-id", row["attempt_id"], *confirmation]):
        with pytest.raises(SystemExit) as stopped:
            invoke(env, row, capsys, *flags)
        assert stopped.value.code == 2
    assert current(env, row["attempt_id"]) == row and current(env, peer["attempt_id"]) == peer


@pytest.mark.parametrize(("status", "expected"), [(0, "transport_error"), (302, "http_error"), (200, "id_mismatch")])
def test_legacy_nonprice_observation_retains_exact_target_without_future_permission(env, capsys, monkeypatch,
                                                                                   status, expected):
    row = legacy_attempt(env)
    recipient = TARGET["base_url"] + "/generation"
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        assert kwargs["follow_redirects"] is False
        if status == 0:
            raise httpx.ConnectError("synthetic failure")
        return httpx.Response(status, headers={"location": "https://other.example/generation"},
                              json={"data": {"id": "wrong", "total_cost": 0.125}})

    monkeypatch.setattr("httpx.get", get)
    assert invoke(env, row, capsys, "--fetch", "--apply", "--confirm-legacy-endpoint", recipient)[1]["status"] == expected
    assert cost.read_retained_receipt(env, row) is None
    _, retained, _ = cost.read_call_payload(env, task_id=row["task_id"], call_id=cost._call_id(row["attempt_id"], price=False))
    evidence = cost.read_blob_ref(env, retained["evidence_ref"])
    assert evidence["endpoint"] == row["provider_receipt_binding"]["endpoint"]
    assert evidence["legacy_lookup"] == {"recipient": recipient, "confirmed_recipient": recipient}
    assert invoke(env, row, capsys, "--fetch")[1]["status"] == "legacy_endpoint_unverified"
    assert invoke(env, row, capsys, "--apply")[1]["status"] == "receipt_unavailable"
    assert calls == [recipient] and current(env, row["attempt_id"]) == row


@pytest.mark.parametrize("base", [
    "https://account:synthetic@openrouter.ai/api/v1", "https://openrouter.ai/api/v1?token=synthetic",
    "https://openrouter.ai/api/v1#synthetic", "https://openrouter.ai:bad/api/v1", "",
])
def test_invalid_base_cannot_bind_a_receipt_or_alias_empty_public_capability(base):
    from ouroboros.openrouter_attribution import INVALID_OPENROUTER_API_BASE, openrouter_capability_base_url

    assert cost.binding_for_target({**TARGET, "base_url": base}) is None
    assert openrouter_capability_base_url(base) == INVALID_OPENROUTER_API_BASE


@pytest.mark.parametrize(("status", "payload", "expected"), [
    (200, {"data": {"id": "generation-selected", "total_cost": 0, "usage": 0.0}}, "applied"),
    (200, {"data": {"id": "different", "total_cost": 0}}, "id_mismatch"),
    (401, {}, "unauthorized"),
])
def test_fetch_apply_real_consumer_outcomes(env, capsys, monkeypatch, status, payload, expected):
    row = attempt(env, state="unresolved")
    monkeypatch.setattr("httpx.get", lambda *a, **k: SimpleNamespace(
        status_code=status, headers={"Retry-After": "3600"}, json=lambda: payload, close=lambda: None))
    code, result = invoke(env, row, capsys, "--fetch", "--apply")
    assert result["status"] == expected
    final = current(env, row["attempt_id"])
    if expected == "applied":
        assert code == 0 and final["cost_usd"] == 0 and final["cost_final"] is True
        assert result["state"] == "settled" and result["previous_state"] == "unresolved"
        assert final["physical_failure"] == row["physical_failure"]
    else:
        assert code == 1 and final == row


@pytest.mark.parametrize(("data", "expected", "price"), [
    ({"total_cost": 0, "is_byok": True, "upstream_inference_cost": 3.647972}, "applied", 3.647972),
    ({"total_cost": 0, "is_byok": True}, "missing_price", None),
    ({"total_cost": 0.003064, "is_byok": False, "upstream_inference_cost": 0.003064}, "applied", 0.003064),
])
def test_a_receipt_prices_what_the_reply_consumed_and_never_zeroes_a_byok_amount(env, capsys, monkeypatch,
                                                                                 data, expected, price):
    """A BYOK generation's ``total_cost`` is the gateway charge (0 inside the allowance) beside
    the provider-billed share: the reply's own consumed rule applies, so a receipt neither
    refines a BYOK row to $0 nor doubles an ordinary one (whose upstream repeats the charge)."""
    row = attempt(env)  # settled at a non-final $2.00 estimate: refinable by a receipt
    monkeypatch.setattr("httpx.get", lambda *a, **k: SimpleNamespace(
        status_code=200, headers={}, close=lambda: None,
        json=lambda: {"data": {"id": "generation-selected", **data}}))
    code, result = invoke(env, row, capsys, "--fetch", "--apply")
    final = current(env, row["attempt_id"])
    assert result["status"] == expected
    if price is None:
        assert code == 1 and final == row and final["cost_usd"] == 2.0  # the estimate stands, never $0
    else:
        assert code == 0 and (final["cost_usd"], final["cost_final"]) == (price, True)


def test_changed_key_refuses_get_and_foreign_receipt_refuses_application(env, capsys, monkeypatch):
    row = attempt(env)
    monkeypatch.setattr(command, "_target", lambda _settings: {**TARGET, "api_key": "test-rotated-key"})
    code, result = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 1 and result["status"] == "credential_mismatch"
    peer = attempt(env, generation="different-generation", task="peer")
    foreign = receipt(env, peer)
    assert cost.apply_retained_receipt(env, row["attempt_id"], foreign)["status"] == "ineligible"
    assert current(env, row["attempt_id"]) == row


@pytest.mark.parametrize("block", ["live", "post_task"])
def test_owner_custody_limits_still_apply(env, capsys, monkeypatch, block):
    row = attempt(env)
    receipt(env, row)
    if block == "live":
        monkeypatch.setattr("supervisor.queue.task_has_live_ownership", lambda *a, **k: True)
    elif block == "post_task":
        write_task_result(env, "child", "cancelled", root_phase_checkpoint={"post_task_synthesis": "running"})
    code, result = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 1 and result["status"] in {"owner_unsettled", "post_task_work_open"}
    assert current(env, row["attempt_id"]) == row


@pytest.mark.parametrize("price", [0.0, 0.125])
def test_real_system_probe_scope_can_fetch_then_apply(env, capsys, monkeypatch, price):
    from ouroboros import llm_probe

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(env))
    monkeypatch.setattr(usage, "_reservation_cost", lambda _request: 5.0)
    target = {**TARGET, "resolved_model": "vendor/unseen-model", "usage_model": "vendor/unseen-model"}
    sends, gets = [], []

    def send(payload):
        sends.append(payload)
        return {"id": "generation-probe", "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}

    source = "provider_test"
    with usage.capture_attempt_ids() as attempt_ids:
        llm_probe.accounted_one_shot(target, {"model": target["resolved_model"], "max_tokens": 1,
            "messages": [{"role": "user", "content": "OK"}]}, send, source=source)
    assert len(attempt_ids) == len(sends) == 1
    row = current(env, attempt_ids[0])
    assert row["task_id"] == row["root_task_id"] == f"system:{source}"
    assert row["non_task_operation"] is True and row["state"] == "settled"
    assert row["cost_usd"] is None and row["cost_final"] is False

    def get(url, **kwargs):
        gets.append((url, kwargs))
        return SimpleNamespace(status_code=200, headers={}, close=lambda: None,
                               json=lambda: {"data": {"id": "generation-probe", "total_cost": price}})

    monkeypatch.setattr("httpx.get", get)
    code, fetched = invoke(env, row, capsys, "--fetch")
    assert code == 0 and fetched["status"] == "retained", fetched
    assert current(env, row["attempt_id"]) == row
    monkeypatch.setattr(command, "_target", lambda _settings: pytest.fail("retained system price needs no key or GET"))
    code, applied = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 0 and applied["status"] == "applied"
    assert len(sends) == len(gets) == 1
    final = current(env, row["attempt_id"])
    assert final["cost_usd"] == price and final["cost_final"] is True
    assert final["task_id"] == f"system:{source}"
    # Existing corrupt evidence is an error, never a missing receipt that
    # grants another lookup. System scopes retain the same CAS validation.
    cost.call_manifest_path(env, row["task_id"], f"physical_{row['attempt_id']}_openrouter_price").write_text("unreadable")
    code, corrupt = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 1 and corrupt["status"] == "error"
    assert len(gets) == 1 and current(env, row["attempt_id"]) == final


@pytest.mark.parametrize("snapshot", ["running", "missing", "leftover_fragment"])
def test_standalone_cli_observes_selected_data_root_custody(env, snapshot):
    """The selected root's queue snapshot is the custody evidence; a leftover ``direct_roots.json`` of an older
    body (``leftover_fragment``: it lists the child beside an empty snapshot) is read by nothing."""
    from ouroboros.test_environment import isolated_environment
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    selected = env / "selected"
    row = attempt(selected)
    receipt(selected, row)
    snapshot_path = selected / "state" / "queue_snapshot.json"
    observed = {"ts": utc_now_iso(), "running": [], "pending": []}
    if snapshot == "running":
        observed["running"] = [{"id": "child", "task": {"id": "child"}}]
    elif snapshot == "stale":
        observed["ts"] = "2000-01-01T00:00:00Z"
    if snapshot == "invalid":
        snapshot_path.write_text("unreadable", encoding="utf-8")
    elif snapshot != "missing":
        write_queue_document(snapshot_path, observed)
    if snapshot == "leftover_fragment":
        write_queue_document(selected / "state" / "direct_roots.json",
                             {"ts": utc_now_iso(), "roots": [{"task_id": "child"}], "incomplete": False})
    # A different configured root has the opposite observation. Imported
    # supervisor maps in this fresh process are empty and cannot prove death.
    child_env = isolated_environment(env / "cli", command.REPO_ROOT, source=os.environ)
    configured = env / "configured"
    (configured / "state").mkdir(parents=True)
    applicable = snapshot in {"empty", "leftover_fragment"}
    write_queue_document(configured / "state" / "queue_snapshot.json", {
        "ts": utc_now_iso(), "running": [{"id": "child"}] if applicable else [], "pending": []})
    child_env["OUROBOROS_DATA_DIR"] = str(configured)
    process = subprocess.run([suite_python(), str(command.REPO_ROOT / "scripts" / "reconcile_openrouter_cost.py"),
        "--data-root", str(selected), "--attempt-id", row["attempt_id"], "--apply"],
        cwd=command.REPO_ROOT, env=child_env, capture_output=True, text=True, timeout=60)
    assert process.stdout.strip(), process.stderr
    result = json.loads(process.stdout.strip())["outcomes"][0]
    assert result["status"] == ("applied" if applicable else "owner_unsettled"), process.stderr
    assert process.returncode == (0 if applicable else 1)
    final = current(selected, row["attempt_id"])
    if applicable:
        assert final["cost_final"] is True and final["cost_usd"] == 0.25
    else:
        assert final == row


class _PriceReviewModel:
    """A real physical accounting send inside the real review coordinator."""

    def __init__(self, root, *, hold=False):
        self.root, self.row = root, None
        self.ready, self.release = threading.Event(), threading.Event()
        if not hold:
            self.release.set()

    def chat(self, **kwargs):
        tokens = {"prompt_tokens": 37, "completion_tokens": 11, "cached_tokens": 9}
        payload = {"id": "generation-review", "usage": tokens}
        request = usage.AttemptRequest(
            model=kwargs["model"], provider="openrouter", drive_root=self.root,
            reservation_usd=5.0, global_limit_usd=100,
            provider_receipt_binding=cost.binding_for_target(TARGET))
        usage.execute_physical_attempt(request, lambda: payload,
                                       extractor=lambda p: (p["usage"], 2.0, False))
        attempt_id = usage.last_physical_attempt_capture().attempt_id
        self.row = current(self.root, attempt_id)
        self.ready.set()
        assert self.release.wait(10), "fixture did not release review worker"
        return ({"content": json.dumps({"verdict": "PASS", "findings": [], "summary": "fixture review"})},
                {**tokens, "ledger_attempt_ids": [attempt_id], "cost": 2.0, "cost_final": False,
                 "provider": "openrouter"})


def _review_context(root, *, non_task=False):
    return SimpleNamespace(task_id="price-review", task_attempt=1, drive_root=root, budget_drive_root=root,
                           task_lifecycle_bound=not non_task, task_metadata={}, pending_events=[], event_queue=None)


def _real_ownership(monkeypatch):
    from supervisor import queue as task_queue
    from supervisor.queue_transitions import task_has_live_ownership

    # The ordinary command fixture stubs ownership. These consumer regressions
    # must use the real durable operation and queue ownership predicates.
    monkeypatch.setattr(task_queue, "task_has_live_ownership", task_has_live_ownership)


@pytest.mark.parametrize(("non_task", "surface"), [(False, "skill_review"), (True, "multi_model_review")])
def test_completed_review_attribution_allows_exact_price_recovery(env, capsys, monkeypatch, surface, non_task):
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request

    _real_ownership(monkeypatch)
    ctx = _review_context(env, non_task=non_task)
    write_task_result(env, ctx.task_id, "running")
    model = _PriceReviewModel(env)
    run = run_review_request(
        ReviewRequest(surface=surface, task_id=ctx.task_id, goal="review", retry_key="completed-price-review",
                      usage_attribution={"review_skill": "fixture-skill"} if surface == "skill_review" else {}),
        slots=[ReviewSlot(slot_id="price-seat", model="vendor/unseen-model")],
        drive_root=env, usage_ctx=ctx, llm=model)
    assert run.actors[0]["status"] == "ok"
    row = model.row
    assert row["review_slot_id"] == "price-seat" and row["review_wave_id"] == "completed-price-review"
    if surface == "skill_review":
        assert row["review_skill"] == "fixture-skill"
    assert bool(row.get("non_task_operation")) is non_task
    write_task_result(env, ctx.task_id, "completed", result="kept reviewed answer")
    before_task = load_task_result(env, ctx.task_id)
    receipt(env, row, 0.125)
    code, result = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 0 and result["status"] == "applied"
    final = current(env, row["attempt_id"])
    assert final["cost_usd"] == 0.125 and final["cost_final"] is True
    for key in ("review_slot_id", "review_wave_id", "review_skill", "prompt_tokens", "completion_tokens"):
        assert final.get(key) == row.get(key)
    assert load_task_result(env, ctx.task_id) == before_task


@pytest.mark.parametrize("non_task", [False, True])
def test_terminal_author_with_live_review_operation_blocks_until_review_finishes(
        env, capsys, monkeypatch, non_task):
    """A review operation still running after its author's terminal result (the request released its
    author at dispatch) holds the price correction until the operation closes."""
    from ouroboros import model_wait, review_operation
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request

    _real_ownership(monkeypatch)
    ctx = _review_context(env, non_task=non_task)
    write_task_result(env, ctx.task_id, "running")
    model = _PriceReviewModel(env, hold=True)
    operation = None
    try:
        with model_wait.task_model_wait_scope(
                task={"id": ctx.task_id, "_attempt": 1}, drive_root=env,
                event_queue=queue.Queue(), worker_slot_held=False):
            run_review_request(
                ReviewRequest(surface="multi_model_review", task_id=ctx.task_id, goal="review", subject="answer",
                              retry_key="live-price-review", drain_deadline=time.monotonic()),
                slots=[ReviewSlot(slot_id="price-seat", model="vendor/unseen-model", timeout_sec=20)],
                drive_root=env, usage_ctx=ctx, llm=model)
            assert model.ready.wait(5)
            operation = next(op for op in review_operation._LIVE.values() if op.task_id == ctx.task_id)
        write_task_result(env, ctx.task_id, "completed", result="kept reviewed answer")
        row = model.row
        assert row["state"] == "settled" and row["review_slot_id"] == "price-seat"
        assert bool(row.get("non_task_operation")) is non_task
        assert review_operation.task_has_live_review_operation(env, ctx.task_id)
        receipt(env, row, 0.125)
        code, blocked = invoke(env, row, capsys, "--fetch", "--apply")
        assert code == 1 and blocked["status"] == ("review_unsettled" if non_task else "owner_unsettled")
        assert current(env, row["attempt_id"]) == row
    finally:
        model.release.set()
        if operation is not None:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                pointers = load_task_result(env, ctx.task_id).get("review_operations") or {}
                if operation.closed and operation.owner_id not in pointers:
                    break
                time.sleep(0.01)
            assert operation.closed
            # A liveness-only pointer leaves no history after close (only the retired task
            # acceptance kept a closed/unpublished one for its collector).
            assert operation.owner_id not in pointers
            assert not review_operation.task_has_live_review_operation(env, ctx.task_id)
    # The same receipt becomes applicable after the operation closes, without
    # another generation or metadata GET and without losing review attribution.
    code, applied = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 0 and applied["status"] == "applied"
    final = current(env, row["attempt_id"])
    assert final["cost_usd"] == 0.125 and final["review_wave_id"] == "live-price-review"
    assert load_task_result(env, ctx.task_id)["status"] == "completed"


def test_retention_failure_never_applies_money(env, capsys, monkeypatch):
    row = attempt(env)
    monkeypatch.setattr("httpx.get", lambda *a, **k: SimpleNamespace(
        status_code=200, headers={}, json=lambda: {"data": {"id": "generation-selected", "total_cost": 1}},
        close=lambda: None))
    monkeypatch.setattr(cost, "write_blob", lambda *a, **k: (_ for _ in ()).throw(OSError("synthetic full disk")))
    code, result = invoke(env, row, capsys, "--fetch", "--apply")
    assert code == 1 and result["status"] == "error" and result["error_type"] == "OSError"
    assert current(env, row["attempt_id"]) == row


def test_ledger_projection_restart_and_export_reimport(env, capsys):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage
    row = attempt(env)
    before_calls = usage.usage_breakdown(env)["physical_calls"]
    receipt(env, row, 0.125)
    assert invoke(env, row, capsys, "--apply")[0] == 0
    # No provider network in existing maintenance. Its dirty-owner transaction
    # recovers a crash after the ledger write and before terminal projection.
    reconcile_abandoned_usage(env)
    result = load_task_result(env, "child")
    root_result = load_task_result(env, "root")
    assert result["cost_final"] is True and result["accounted_upper_bound_usd"] == 0.125
    assert root_result["accounted_upper_bound_usd_with_children"] == 0.125
    assert result["result"] == "kept answer" and result["status"] == "cancelled"
    summary = usage.usage_breakdown(env)
    assert summary["physical_calls"] == before_calls
    with usage_store.read(env) as txn:
        assert txn.dirty_owners() == []
    # The existing database needed no new columns/indexes: evidence lives in
    # extra, and the export/import owners preserve the current row's facts.
    final = current(env, row["attempt_id"])
    usage_store.export_journal(env)
    usage_store.migrate_from_journal(env)
    restored = current(env, row["attempt_id"])
    for key in ("cost_usd", "cost_final", "prompt_tokens", "cached_tokens", "provider_receipt_binding"):
        assert restored[key] == final[key]
    assert usage.usage_breakdown(env)["physical_calls"] == before_calls
    assert invoke(env, row, capsys, "--apply")[1]["status"] == "duplicate"


def test_a_receipt_whose_evidence_cannot_be_located_now_is_neither_valid_nor_invalid(env, capsys, monkeypatch):
    """A retained receipt whose evidence bytes cannot be located now (``EvidenceUnavailable``: the packs
    catalog cannot answer) is no invalid receipt: the explicit command reports that typed failure and changes
    nothing, and once the evidence is readable the same receipt applies."""
    from ouroboros import evidence_packs

    row = attempt(env)
    retained = receipt(env, row, 0.25)
    real = evidence_packs.blob_bytes

    def unlocatable(root, ref, **kwargs):
        if ref.get("sha256") == retained["evidence_ref"]["sha256"]:
            raise evidence_packs.EvidenceUnavailable(
                "evidence_unavailable: the packs catalog cannot answer now", reason="busy")
        return real(root, ref, **kwargs)

    with monkeypatch.context() as busy:
        busy.setattr(evidence_packs, "blob_bytes", unlocatable)
        with pytest.raises(evidence_packs.EvidenceUnavailable):
            cost.validate_retained_receipt(env, row["attempt_id"], retained)
        code, applied = invoke(env, row, capsys, "--apply")
    assert code == 1 and applied["status"] == "error" and applied["error_type"] == "EvidenceUnavailable", applied
    assert current(env, row["attempt_id"]) == row
    code, applied = invoke(env, row, capsys, "--apply")
    assert code == 0 and applied["status"] == "applied", applied
