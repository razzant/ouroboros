"""Cloud.ru bills use the dispatch binding, not the model's spelling or a later key/rate."""
from __future__ import annotations

import datetime as dt
import json
import queue
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from ouroboros import pricing, usage_accounting as ua, usage_store
from ouroboros.gateway.cost_period import cost_period
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import _attempt_request
from ouroboros.llm_pricing import cloudru_catalog
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import CONNECTIONS_KEY, provider_for_model
from ouroboros.request_wire_recovery import note_wire_send_succeeded
from ouroboros.tools.review_response import parse_model_response
from ouroboros.usage_admission import global_limit_refuses
from tests._usage_store_testing import ledger_rows, root as root, write_journal

BASE = "https://foundation-models.api.cloud.ru/v1"
MODEL = "cloudru@work::vendor/fixture"
OTHER = "cloudru@other::vendor/fixture"
PRIVATE = "cloudru@private::vendor/fixture"


def _configure(monkeypatch, *, key="old", rate="100"):
    rows = [{"kind": "cloudru", "name": name, "api_key": credential, "base_url": base}
            for name, credential, base in (("work", key, BASE), ("other", "other", BASE),
                                           ("private", "private", "https://private.invalid/v1"))]
    monkeypatch.setenv(CONNECTIONS_KEY, json.dumps(rows))
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "")
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", rate)
    return {CONNECTIONS_KEY: rows, "OUROBOROS_RUB_USD_RATE": rate}


@pytest.fixture
def catalog(monkeypatch):
    for name in ("_cached_pricing", "_pricing_fetched_at", "_pricing_retry_after", "_pricing_observed_at",
                 "_cloudru_cached_keys"):
        monkeypatch.setattr(pricing, name, {})
    monkeypatch.setattr(pricing, "_pricing_fetch_in_progress", set())
    monkeypatch.setattr(pricing, "_cloudru_readers", Counter())
    reads = []
    by_key = {"old": (True, 200, 600), "new": (True, 400, 1000), "other": (False, 1, 2)}

    def get(url, *, headers, allow_redirects, timeout, **_kwargs):
        assert url == f"{BASE}/models" and allow_redirects is False and timeout == 5.0
        key = headers["Authorization"].removeprefix("Bearer ")
        reads.append(key)
        data = []
        if (tariff := by_key[key]) is not None:
            billable, prompt, output = tariff
            data.append({"id": "vendor/fixture", "metadata": {"is_billable": billable, "prompt_tokens_cost": prompt,
                                                              "generated_tokens_cost": output}})
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"data": data})

    monkeypatch.setattr("requests.get", get)
    return by_key, reads


def _request(root, model):
    target = resolve_target(model)
    request = _attempt_request(target, {"model": target["resolved_model"],
                                        "messages": [{"role": "user", "content": "hello"}], "max_tokens": 1000})
    return target, replace(request, drive_root=root, source="test")


@pytest.mark.parametrize("reported, expected", [(None, 0.0026), (0.0, 0.0), (0.005, 0.005)])
def test_named_cloudru_tariff_is_the_physical_attempts_before_key_and_fx_change(root, monkeypatch, catalog,
                                                                            reported, expected):
    _, reads = catalog
    settings = _configure(monkeypatch)
    assert pricing.price_source("cloudru", settings, full_route=MODEL) == "catalog"
    assert pricing.get_pricing(provider="cloudru") == {}
    assert pricing.zero_tariff(OTHER, allow_live_fetch=True) is True
    assert pricing.get_pricing(provider="cloudru", model=PRIVATE) == {}
    target, request = _request(root, MODEL)
    body = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "cached_tokens": 0, "cache_write_tokens": 0,
                      **({"cost": reported} if reported is not None else {})}}

    def send():
        # First change the rate for the same key, then the key for the same connection.
        _configure(monkeypatch, rate="50")
        assert pricing.estimate_cost_optional(MODEL, 1000, 100) == pytest.approx(0.0052)
        _configure(monkeypatch, key="new", rate="50")
        assert pricing.estimate_cost_optional(MODEL, 1000, 100) == pytest.approx(0.010)
        return body

    ua.execute_physical_attempt(request, send)
    capture = ua.last_physical_attempt_capture()
    note_wire_send_succeeded(capture, target)
    row, = ledger_rows(root)
    _, usage = LLMClient(api_key="unused")._normalize_remote_response(body, target)
    assert row["model"] == MODEL and row["cost_evidence"]["cloudru_tariff"] == [2, None, None, 6]
    assert row["reservation_upper_bound_usd"] > 0
    assert row["cost_usd"] == pytest.approx(expected) and usage["cost"] == pytest.approx(expected)
    assert usage["cost_final"] is row["cost_final"] is (reported is not None)
    assert reads == ["other", "old", "old", "new"]
    cost, *_ = pricing.normalize_usage_cost(usage, model=MODEL, use_local=False)
    assert cost == pytest.approx(expected) and "api_key" not in json.dumps(row)
    shown, = cost_period(root, "24h")["models"]
    if expected:
        assert shown["by_class"]["output"] == pytest.approx(expected * 0.0006 / 0.0026)


@pytest.mark.parametrize("connection", ["", "work"], ids=["built-in", "named"])
@pytest.mark.parametrize("billable, reported", [(False, None), (True, None), (False, 0.42)],
                         ids=["free", "paid-without-fx", "provider-bill"])
def test_first_funded_cloudru_chat_binds_free_tariff_without_fx(root, monkeypatch, catalog, connection, billable, reported):
    import httpx

    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    _configure(monkeypatch, rate="")
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "built-in")
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_BASE_URL", BASE)
    model, key = (MODEL, "old") if connection else ("cloudru::vendor/fixture", "built-in")
    by_key, reads = catalog
    by_key[key] = billable, 200, 600
    sent = []

    def answer(_transport, request):
        before, = ledger_rows(root)
        sent.append((request, before, list(reads)))
        return httpx.Response(200, json={"object": "chat.completion", "choices": [
            {"index": 0, "message": {"content": "OK", "role": "assistant"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                      **({"cost": reported} if reported is not None else {})}})

    # The real SDK constructs the generation POST; only HTTP transport and the catalogue GET are faked.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", answer)
    assert pricing.estimate_cost_optional(model, 100, 10) is None and reads == []
    assert ledger_rows(root) == []
    message, usage = LLMClient().chat([{"role": "user", "content": "hello"}], model=model, max_tokens=100)

    (wire, before, reads_at_send), = sent
    row, = ledger_rows(root)
    assert (wire.method, str(wire.url), wire.headers["Authorization"]) == (
        "POST", f"{BASE}/chat/completions", f"Bearer {key}")
    assert json.loads(wire.content)["model"] == "vendor/fixture"
    assert reads_at_send == reads == [key]  # one lookup, before the only physical send
    assert message["content"] == "OK" and usage["ledger_attempt_ids"] == [row["attempt_id"]]
    assert before["attempt_id"] == row["attempt_id"] and before["state"] == "dispatched" and row["state"] == "settled"
    assert before["global_limit_usd"] == 1 and row["connection"] == (connection or "default")
    bound, tariff = (None, None) if billable else (0.0, [0, 0, 0, 0])
    assert before["reservation_upper_bound_usd"] == row["reservation_upper_bound_usd"] == bound
    assert (before.get("cost_evidence") or {}).get("cloudru_tariff") == tariff
    assert (row.get("cost_evidence") or {}).get("cloudru_tariff") == tariff
    assert row["cost_usd"] == usage["cost"] == (reported if reported is not None else bound)
    assert row["cost_final"] is usage["cost_final"] is (reported is not None)
    if not billable and reported is None:
        assert row["cost_estimated"] is usage["cost_estimated"] is True
        assert usage["price_source"] == "cloudru_catalog"


@pytest.mark.parametrize("case", ["offline", "rotated-key", "relocated-endpoint"])
def test_cloudru_no_fx_reservation_only_reads_an_allowed_unchanged_binding(root, monkeypatch, catalog, case):
    _, reads = catalog
    settings = _configure(monkeypatch, rate="")
    _, request = _request(root, MODEL)
    assert request.cloudru_catalog is not None
    if case == "offline":
        request = replace(request, allow_live_fetch=False)
    elif case == "rotated-key":
        _configure(monkeypatch, key="new", rate="")
    else:
        settings[CONNECTIONS_KEY][0]["base_url"] = "https://private.invalid/v1"
        monkeypatch.setenv(CONNECTIONS_KEY, json.dumps(settings[CONNECTIONS_KEY]))
    assert ua.reserve_attempt(request).reservation_upper_bound_usd is None and reads == []


def test_cloudru_without_fx_keeps_funded_admission_and_passive_estimates_offline(root, monkeypatch, catalog):
    _, reads = catalog
    _configure(monkeypatch, rate="")
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    route = (OTHER, False, "", False)
    assert global_limit_refuses(route, root=root, read="fetch") is False and reads == []
    assert pricing.get_pricing(provider="cloudru", model=OTHER) == {} and reads == []
    spend = ua.reserve_attempt(ua.AttemptRequest("vendor/paid", "openrouter", reservation_usd=1, drive_root=root))
    ua.mark_dispatched(spend)
    ua.settle_attempt(spend, cost_usd=1, cost_final=True)
    assert global_limit_refuses(route, root=root, read="cache") is True and reads == []
    # The physical reservation binds its quote even when the door's cache was cold.
    _, free = _request(root, OTHER)
    assert ua.reserve_attempt(free).reservation_upper_bound_usd == 0.0 and reads == ["other"]
    assert global_limit_refuses(route, root=root, read="fetch") is False and reads == ["other"]
    charged = (MODEL, False, "", False)
    assert global_limit_refuses(charged, root=root, read="warm") is None  # read only through the selected background binding
    assert global_limit_refuses(charged, root=root, read="fetch") is True
    assert global_limit_refuses((PRIVATE, False, "", False), root=root, read="fetch") is True
    assert reads == ["other", "old"]


def test_cloudru_attempt_carries_no_key_and_a_cold_fetch_never_rebinds(root, monkeypatch, catalog):
    _, reads = catalog
    key = "sentinel-fixture-key"
    _configure(monkeypatch, key=key)
    _, request = _request(root, MODEL)
    assert key not in str(asdict(request))
    _configure(monkeypatch, key="new")
    assert ua._reservation_cost(request) is None and reads == []
    _, new = _request(root, MODEL)
    assert ua._reservation_cost(new) > 0 and reads == ["new"]

    # A previously public candidate must not fetch through a now-private override, even with the same key.
    pricing._pricing_fetched_at[new.cloudru_catalog.cache_key] = 1
    settings = _configure(monkeypatch, key="new")
    settings[CONNECTIONS_KEY][0]["base_url"] = "https://private.invalid/v1"
    monkeypatch.setenv(CONNECTIONS_KEY, json.dumps(settings[CONNECTIONS_KEY]))
    assert ua._reservation_cost(new) is None and reads == ["new"]
    _, private = _request(root, MODEL)
    assert private.cloudru_catalog is None and ua._reservation_cost(private) is None and reads == ["new"]


def test_cloudru_expired_no_fx_free_quote_cannot_admit_paid_request(root, monkeypatch, catalog):
    by_key, reads = catalog
    _configure(monkeypatch, rate="")
    spend = ua.reserve_attempt(ua.AttemptRequest("vendor/paid", "openrouter", reservation_usd=1, drive_root=root))
    ua.mark_dispatched(spend)
    ua.settle_attempt(spend, cost_usd=1, cost_final=True)
    _, request = _request(root, OTHER)
    request = replace(request, global_limit_usd=1.0)
    assert pricing.zero_tariff(OTHER, allow_live_fetch=True) is True
    pricing._pricing_fetched_at[request.cloudru_catalog.cache_key] = 1
    by_key["other"] = True, 30, 70
    assert pricing.zero_tariff(OTHER) is None and ua._reservation_cost(request) is None and reads == ["other"]
    with pytest.raises(ua.BudgetExceeded) as refusal:
        ua.reserve_attempt(request)
    assert refusal.value.limit_scope == "global" and reads == ["other", "other"]
    assert [row["attempt_id"] for row in ledger_rows(root)] == [spend.attempt_id]


def test_saved_settings_reads_the_same_fresh_cloudru_binding_without_fetching(root, monkeypatch, catalog):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config
    from ouroboros.gateway.settings import api_settings_get
    from ouroboros.provider_connections import plan_connection_revisions, record_connection_revisions, settings_snapshot

    by_key, reads = catalog
    by_key["old"] = False, 1, 2
    path = root / "settings.json"
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    for name in (CONNECTIONS_KEY, "OUROBOROS_RUB_USD_RATE", "CLOUDRU_FOUNDATION_MODELS_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    roles = {"OUROBOROS_MODEL": "claudexor::codex=fixture", "OUROBOROS_MODEL_VISION": MODEL,
             "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_MODEL_CONSCIOUSNESS": "",
             "OUROBOROS_SAFETY_MODE": "off", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off",
             "OUROBOROS_WEBSEARCH_BACKEND": "ddgs"}
    row = {"kind": "cloudru", "name": "work", "api_key": "old", "base_url": BASE}

    def save(*rows, **extra):
        document = {**roles, CONNECTIONS_KEY: list(rows), **extra}
        before = json.loads(path.read_text("utf-8")) if path.exists() else {}
        plan = plan_connection_revisions(settings_snapshot(), before, document)
        path.write_bytes(config.serialize_settings(document).encode("utf-8"))
        record_connection_revisions(document, plan["after"])

    app = Starlette(routes=[Route("/api/settings", api_settings_get)])
    app.state.drive_root = root
    save(row, {**row, "name": "other"})
    with TestClient(app) as client:
        def gaps():
            response = client.get("/api/settings")
            assert response.status_code == 200
            return response.json()["_meta"]["known_spend_gaps"]

        assert "Vision" in gaps() and reads == []
        target, _ = _request(root, MODEL)
        quote = cloudru_catalog(target=target)
        assert quote.connection[3].startswith("api:cloudru@work#")
        assert pricing.zero_tariff(MODEL, allow_live_fetch=True) is True and "Vision" not in gaps()
        observed = pricing._pricing_fetched_at[quote.cache_key]
        pricing._pricing_fetched_at[quote.cache_key] = 1
        assert "Vision" in gaps()
        pricing._pricing_fetched_at[quote.cache_key] = observed

        # Same key & model on another connection, a different FX, and a moved endpoint share no price evidence.
        save(row, {**row, "name": "other"}, OUROBOROS_MODEL_VISION=OTHER)
        assert "Vision" in gaps()
        monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", "100")
        save(row, OUROBOROS_RUB_USD_RATE="100")
        assert "Vision" in gaps()
        monkeypatch.delenv("OUROBOROS_RUB_USD_RATE")
        save({**row, "base_url": "https://private.invalid/v1"})
        assert "Vision" in gaps()
        save({**row, "api_key": "new"})
        assert "Vision" in gaps()
        save(row)
        assert cloudru_catalog(MODEL).connection[3] != quote.connection[3]
        assert "Vision" in gaps() and reads == ["old"]  # restoring identical fields did not restore the old revision


@pytest.mark.parametrize("connection", ["", "work"], ids=["built-in", "named"])
@pytest.mark.parametrize("scenario", ["paid-quote", "free-at-limit", "free-funded", "draft-key", "draft-key-funded",
                                      "private-address", "private-saved"])
def test_settings_test_prices_only_the_unchanged_public_cloudru_binding(root, monkeypatch, catalog, connection, scenario):
    import httpx
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config, net_transport
    from ouroboros.gateway.models import api_provider_test
    from ouroboros.provider_connections import plan_connection_revisions, record_connection_revisions, settings_snapshot

    by_key, reads = catalog
    paid = scenario == "paid-quote"
    reached = scenario not in {"paid-quote", "free-funded", "draft-key-funded"}
    rate = "100" if paid else ""
    by_key["old"] = paid, 200, 600
    monkeypatch.delenv(CONNECTIONS_KEY, raising=False)
    monkeypatch.delenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDRU_FOUNDATION_MODELS_BASE_URL", raising=False)
    monkeypatch.delenv("OUROBOROS_REVIEW_RUN_CAP_USD", raising=False)
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", rate)  # mirror the server's process setting
    path = root / "settings.json"
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    model = MODEL if connection else "cloudru::vendor/fixture"
    address = "https://private.invalid/v1" if scenario == "private-saved" else BASE
    document = {"OUROBOROS_MODEL": model, "OUROBOROS_RUB_USD_RATE": rate, "TOTAL_BUDGET": "1"}
    if connection:
        document[CONNECTIONS_KEY] = [{"kind": "cloudru", "name": connection, "api_key": "old", "base_url": address}]
    else:
        document.update(CLOUDRU_FOUNDATION_MODELS_API_KEY="old", CLOUDRU_FOUNDATION_MODELS_BASE_URL=address)
    revisions = plan_connection_revisions(settings_snapshot(), {}, document)
    saved = config.serialize_settings(document).encode("utf-8")
    path.write_bytes(saved)
    record_connection_revisions(document, revisions["after"])
    baselines = set()
    if reached:
        spend = ua.reserve_attempt(ua.AttemptRequest("other/model", "openrouter", reservation_usd=1, drive_root=root))
        ua.mark_dispatched(spend)
        ua.settle_attempt(spend, cost_usd=1, cost_final=True)
        baselines.add(spend.attempt_id)
    overrides = {}
    if scenario in {"draft-key", "draft-key-funded", "private-address"}:
        assert pricing.zero_tariff(model, allow_live_fetch=True) is True  # a saved free quote is tempting
        overrides = {"api_key" if connection else "CLOUDRU_FOUNDATION_MODELS_API_KEY":
                     "old" if scenario == "private-address" else "new"}
        if scenario == "private-address":
            overrides["base_url" if connection else "CLOUDRU_FOUNDATION_MODELS_BASE_URL"] = "https://private.invalid/v1"
        reads.clear()

    sent = []

    def answer(request):
        sent.append((str(request.url), request.headers["Authorization"], json.loads(request.content)["model"]))
        return httpx.Response(200, json={"object": "chat.completion", "choices": [
            {"index": 0, "message": {"content": "OK", "role": "assistant"}, "finish_reason": "stop"}],
                                          "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                                                    "cached_tokens": 0, "cache_write_tokens": 0}})

    monkeypatch.setattr(net_transport, "keepalive_http_client",
                        lambda **_kwargs: httpx.Client(transport=httpx.MockTransport(answer)))
    route = Route("/api/providers/test", api_provider_test, methods=["POST"])
    with TestClient(Starlette(routes=[route])) as caller:
        response = caller.post(route.path, json={"provider_id": "cloudru", "connection": connection, "overrides": overrides})
    rows = [row for row in ledger_rows(root) if row["attempt_id"] not in baselines]
    assert response.status_code == 200 and path.read_bytes() == saved
    if reached and scenario != "free-at-limit":
        assert response.json()["ok"] is False and sent == reads == rows == []
        return

    assert response.json() == {"ok": True}
    draft = scenario == "draft-key-funded"
    assert sent == [(f"{BASE}/chat/completions", "Bearer new" if draft else "Bearer old", "vendor/fixture")]
    live = cloudru_catalog(model)
    assert live.connection[3].startswith("api:cloudru") and reads == ([] if draft else ["old"])
    assert set(pricing._cached_pricing) == {live.cache_key}
    row, = rows
    assert row["source"] == "provider_test" and row["state"] == "settled" and not row.get("connection_revision")
    if draft:
        assert not (row.get("cost_evidence") or {}).get("cloudru_tariff")
        assert row["reservation_upper_bound_usd"] is row["cost_usd"] is None
        assert row["cost_final"] is False
        return
    assert row["cost_evidence"]["cloudru_tariff"] == ([2, None, None, 6] if paid else [0, 0, 0, 0])
    assert row["cost_usd"] == pytest.approx(0.00026 if paid else 0.0)
    bound = row["reservation_upper_bound_usd"]
    assert bound is not None and (bound > 0 if paid else bound == 0.0)


def test_cloudru_cache_bounds_idle_key_and_fx_revisions_without_repricing_pinned_attempts(root, monkeypatch, catalog):
    by_key, reads = catalog
    _configure(monkeypatch)
    _, first = _request(root, MODEL)
    pinned = pricing.pin_cloudru_request(first)
    original = ua._reservation_cost(pinned)
    neighbor = cloudru_catalog(OTHER)
    assert neighbor is not None and neighbor.rate == 100
    assert original > 0 and pricing.zero_tariff(OTHER, allow_live_fetch=True) is True
    for i in range(2 * pricing._CLOUDRU_IDLE_CATALOGS + 2):
        key = f"rotation-{i // 2}"  # each key gets two FX rates; one cold read returns no quote
        by_key[key] = None if i % 2 == 0 else (True, 200, 600)
        _configure(monkeypatch, key=key, rate=str(100 + i))
        _, current = _request(root, MODEL)
        assert (ua._reservation_cost(current) is not None) is (i % 2 == 1)
    all_keys = set().union(pricing._cached_pricing, pricing._pricing_fetched_at,
                           pricing._pricing_observed_at, pricing._pricing_retry_after)
    assert first.cloudru_catalog.cache_key not in all_keys
    assert len(all_keys) == pricing._CLOUDRU_IDLE_CATALOGS + 1
    assert neighbor.cache_key in pricing._cached_pricing
    reads_before = tuple(reads)
    pricing._pricing_fetched_at[current.cloudru_catalog.cache_key] = 1
    assert pricing.zero_tariff(MODEL) is None
    assert ua._reservation_cost(current, allow_stale_cloudru=True) > 0
    assert ua._reservation_cost(pinned) == original

    # The neighbor's quote survived, but only for the FX captured with that binding.
    changed = cloudru_catalog(OTHER)
    assert changed is not None and changed.rate == current.cloudru_catalog.rate != neighbor.rate
    assert replace(changed, rate=neighbor.rate).cache_key == neighbor.cache_key
    assert pricing.zero_tariff(OTHER) is None
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", "100")
    assert cloudru_catalog(OTHER) == neighbor and pricing.zero_tariff(OTHER) is True
    assert tuple(reads) == reads_before


def test_cloudru_cache_shares_an_inflight_quote_while_distinct_bindings_are_retired(monkeypatch, catalog):
    import requests

    _, reads = catalog
    _configure(monkeypatch)
    old = cloudru_catalog(MODEL)
    original_get, wait = requests.get, pricing._pricing_lock.wait
    entered, joined, release = threading.Event(), threading.Event(), threading.Event()

    def get(url, **kwargs):
        answer = original_get(url, **kwargs)
        if kwargs["headers"]["Authorization"] == "Bearer old":
            entered.set()
            assert release.wait(5)
        return answer

    def observe_join(timeout=None):
        joined.set()
        return wait(timeout)

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(pricing._pricing_lock, "wait", observe_join)
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(pricing.cloudru_rows, old, allow_live_fetch=True, require_fresh=True)
        try:
            assert entered.wait(5)
            waiter = pool.submit(pricing.cloudru_rows, old, allow_live_fetch=True, require_fresh=True)
            assert joined.wait(5)
            for i in range(pricing._CLOUDRU_IDLE_CATALOGS + 2):
                _configure(monkeypatch, key="new", rate=str(40 + i))
                assert pricing.zero_tariff(MODEL, allow_live_fetch=True) is False
        finally:
            release.set()
        assert leader.result(timeout=5) == waiter.result(timeout=5) == {"cloudru/vendor/fixture": (2, None, None, 6)}
    assert reads == ["old"] + ["new"] * (pricing._CLOUDRU_IDLE_CATALOGS + 2)
    assert pricing.zero_tariff(MODEL) is False and len(pricing._cached_pricing) == pricing._CLOUDRU_IDLE_CATALOGS


@pytest.mark.parametrize("billable, reported, amount", [(False, None, 0.0), (True, None, None), (True, 0.42, 0.42)],
                         ids=["free", "paid-no-bill", "explicit-bill"])
def test_cloudru_vision_coverage_agrees_with_a_real_image_dispatch(root, monkeypatch, catalog, billable, reported, amount):
    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    by_key, reads = catalog
    settings = _configure(monkeypatch)
    by_key["old"] = billable, 200, 600
    assert pricing.zero_tariff(MODEL, has_nontext_input=True, allow_live_fetch=True) is (None if billable else True)
    uncounted, _ = pricing.spend_coverage({**settings, "OUROBOROS_MODEL": MODEL, "OUROBOROS_WEBSEARCH_BACKEND": "ddgs"})
    assert uncounted == (["Vision"] if billable else [])
    image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    sent = []

    def create(**payload):
        sent.append(payload)
        assert payload["model"] == "vendor/fixture"
        assert any(part.get("image_url", {}).get("url") == image
                   for part in payload["messages"][-1]["content"])
        return SimpleNamespace(model_dump=lambda: {
            "choices": [{"message": {"content": "visible"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                      **({"cost": reported} if reported is not None else {})}})

    client = LLMClient()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(client, "_make_no_proxy_client", lambda *_a, **_k: (sdk, SimpleNamespace(close=lambda: None)))
    text, usage = client.vision_query("Describe this image.", [{"url": image}], model=MODEL, max_tokens=128)
    ledger, = ledger_rows(root)
    assert text == "visible" and len(sent) == 1 and reads == ["old"]
    assert ledger["reservation_upper_bound_usd"] == (None if billable else 0.0)
    assert ledger["cost_usd"] == usage["cost"] == amount
    assert ledger["cost_final"] is usage["cost_final"] is (reported is not None)
    if reported is not None:
        shown, = cost_period(root, "24h")["models"]
        assert shown["unshared_cost"] == reported and shown["by_class"] is None


@pytest.mark.parametrize("billable, rub, expected", [
    (True, "0.0000001", False), (True, "1e-400", None), (True, "1e400", None),
    (True, "invalid", None), (True, 0, None), ("false", 0, None), (False, 0, True),
])
def test_cloudru_positive_or_unreadable_tariff_is_never_false_zero(monkeypatch, catalog, billable, rub, expected):
    by_key, _ = catalog
    _configure(monkeypatch)
    by_key["old"] = billable, rub, rub
    assert pricing.zero_tariff(MODEL, allow_live_fetch=True) is expected
    if expected is False:
        assert pricing.estimate_cost_optional(MODEL, 10, 10) > 0


def test_unknown_actual_provider_never_borrows_openrouter_but_a_real_bare_route_can(root, monkeypatch):
    model = "openai/gpt-fixture"
    when = dt.datetime.now(dt.timezone.utc).isoformat()
    common = {"kind": "attempt", "attempt_id": "legacy", "model": model, "ts": when}
    write_journal(root, [{**common, "state": "reserved"}, {**common, "state": "dispatched"},
                         {**common, "state": "settled", "cost_usd": 0.5, "cost_final": True,
                          "prompt_tokens": 1000, "completion_tokens": 1000, "cached_tokens": 0, "cache_write_tokens": 0}])
    usage_store.migrate_from_journal(root)
    reads = []

    def pricing_rows(*, provider, **_kwargs):
        if provider == "openrouter":
            reads.append(provider)
            return {model: (2, 0, 0, 6)}
        return {}

    monkeypatch.setattr(pricing, "get_pricing", pricing_rows)
    view, = cost_period(root, "24h")["models"]
    assert (view["cost"], view["unshared_cost"], view["by_class"]) == (0.5, 0.5, None)
    counters = {"prompt_tokens": 10, "completion_tokens": 10}
    for provider in (None, "", "unknown"):
        usage = {**counters, "provider": provider}
        assert pricing.normalize_usage_cost(usage, model=model, use_local=False) == (None, model, "unknown", False)
    events = queue.Queue()
    pricing.emit_llm_usage_event(events, "task", model, counters, None)
    event = events.get_nowait()
    assert (event["provider"], event["api_key_type"]) == ("unknown", "unknown")
    pricing.emit_llm_usage_event(events, "task", model, counters, 0.3, provider="unrecognized-provider")
    event = events.get_nowait()
    assert (event["provider"], event["api_key_type"], event["cost"]) == ("unrecognized-provider", "unknown", 0.3)
    assert parse_model_response(model, {"usage": counters, "choices": [{"message": {"content": "PASS"}}]}, {})["provider"] == "unknown"
    assert reads == []
    assert pricing.normalize_usage_cost({**counters, "cost": 0.3}, model=model, use_local=False)[0] == 0.3
    # The physical settlement also has no provider proof. A matching model's live catalog still prices nothing.
    usage = {**counters, "cached_tokens": 0, "cache_write_tokens": 0}
    ua.execute_physical_attempt(ua.AttemptRequest(model, "", drive_root=root), lambda: {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": usage})
    received = ledger_rows(root)[-1]
    assert (received["provider"], received["cost_usd"], received["cost_final"]) == ("unknown", None, False)
    assert reads == []
    assert pricing.estimate_cost_optional(model, 10, 10) == pytest.approx(0.00008)
    assert pricing.normalize_usage_cost(dict(counters), model=model, use_local=False, provider=provider_for_model(model))[0] == pytest.approx(0.00008)
    assert reads == ["openrouter", "openrouter"]
    attempt = ua.reserve_attempt(ua.AttemptRequest(model, "openrouter", reservation_usd=1, drive_root=root))
    ua.mark_dispatched(attempt)
    ua.settle_attempt(attempt, {**counters, "cached_tokens": 0, "cache_write_tokens": 0}, cost_usd=0.8, cost_final=True)
    combined, = cost_period(root, "24h")["models"]
    assert combined["unshared_cost"] == 0.5 and combined["by_class"]["output"] == pytest.approx(0.6)
