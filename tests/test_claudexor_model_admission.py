"""Missing discovery metadata never fabricates a model or an upstream recovery."""

from types import SimpleNamespace

import pytest

from ouroboros import llm_claudexor as transport
from ouroboros import llm_capability_policy as metadata
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._native_model_testing import real_engine


@pytest.mark.parametrize("admission,allowed", [
    (None, False),
    ({"requestedModel": "next-model", "inventoryAbsence": "authoritative"}, False),
    ({"requestedModel": "another-model", "inventoryAbsence": "advisory"}, False),
    ({"inventoryAbsence": "advisory"}, False),
    ({"requestedModel": "next-model", "inventoryAbsence": "advisory"}, True),
])
def test_admission_is_exact_and_legacy_membership_still_works(admission, allowed):
    catalog = {"models": [], "admission": admission}
    assert transport.catalog_admits_model(catalog, "next-model") is allowed
    assert catalog["models"] == []
    catalog["models"] = [{"id": "next-model"}]
    assert transport.catalog_admits_model(catalog, "next-model") is True


def test_catalog_negotiation_and_read_share_transport_budget(monkeypatch):
    clock, seen = [0.0], []

    def operations(**kwargs):
        assert kwargs == {"timeout_sec": 3}
        clock[0] = 2
        return [{"method": "GET", "path": "/v2/model-sources/:id/models",
                 "parameters": [{"name": "includeAdmission", "location": "query", "enum": ["true"]}]}]

    def read(*args, **kwargs):
        assert args == ("source", "account")
        assert kwargs == {"requested_model": "model", "include_admission": True, "timeout_sec": 1}
        raise ClaudexorUnavailable("catalog_unavailable", "Upstream metadata unavailable")

    def connect(**kwargs):
        assert kwargs == {"timeout_sec": 3}  # the handshake spends the same budget
        return SimpleNamespace(operations=operations, list_source_models=read, close=lambda: seen.append("closed"))

    monkeypatch.setattr(metadata, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(metadata, "read_owned_gateway", connect)
    with pytest.raises(ClaudexorUnavailable, match="Upstream metadata unavailable"):
        transport.model_catalog("source", "account", requested_model="model", timeout_sec=3)
    assert seen == ["closed"]


# --- An unread optional negotiation never blocks the exact-model metadata read (Astra R4) -------------------------
# The real gateway over an httpx MockTransport: GET /v2/operations answers ``{"operations": [null]}``, which the
# gateway types ``malformed_response`` (``claudexor_metadata.listed_operations``) and keeps for no generation.

MODELS_ROUTE = {"id": "get:model-sources.id.models", "method": "GET", "path": "/v2/model-sources/:id/models"}
ADMISSION_ROUTE = {**MODELS_ROUTE, "parameters": [{"name": "includeAdmission", "location": "query", "enum": ["true"]}]}


def fresh_catalog(listed, admission=None):
    from datetime import datetime, timedelta, timezone

    import httpx

    observed = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat().replace("+00:00", "Z")
    return lambda _request: httpx.Response(200, json={
        "source": "codex", "provenance": "provider_http", "observedAt": observed, "credentialProfileId": "acct",
        "models": [{"id": model} for model in listed], **({"admission": admission} if admission else {})})


EXACT_READ = "/v2/model-sources/codex/models?credentialProfileId=acct&requestedModel=exact-model"


def test_an_unread_operation_catalog_still_reads_the_exact_model_and_recovers(tmp_path, monkeypatch):
    from ouroboros.llm_probe import upstream_transport_reachable

    models = {"/v2/model-sources/codex/models": fresh_catalog(["exact-model"])}
    connect, asked, closed = real_engine(tmp_path, monkeypatch, {
        "operations": [{"operations": [None]}, {"operations": [ADMISSION_ROUTE]}], **models})
    monkeypatch.setattr(metadata, "read_owned_gateway", connect)
    observed = upstream_transport_reachable(None, "claudexor::codex=exact-model", timeout=3, account_override="acct")
    assert observed["kind"] == "upstream_catalog" and observed["credential_profile_id"] == "acct", observed
    assert asked == ["/v2/operations", EXACT_READ], "membership answers; includeAdmission was never declared"
    assert closed == [1]
    # The unread answer was kept for no generation: the same descriptor is asked again and its healthy
    # declaration now carries the optional parameter.
    assert upstream_transport_reachable(None, "claudexor::codex=exact-model", timeout=3, account_override="acct")
    assert asked[2:] == ["/v2/operations", EXACT_READ + "&includeAdmission=true"]
    assert closed == [1, 1]


def test_an_unread_catalog_invents_no_admission_and_an_older_engine_keeps_membership(tmp_path, monkeypatch):
    advisory = {"requestedModel": "exact-model", "inventoryAbsence": "advisory"}
    connect, asked, closed = real_engine(tmp_path, monkeypatch, {
        "operations": [{"operations": [None]}, {"operations": [MODELS_ROUTE]}],
        "/v2/model-sources/codex/models": fresh_catalog([], advisory)})
    monkeypatch.setattr(metadata, "read_owned_gateway", connect)
    for expected_operations in (1, 2):  # unread, then an older engine's healthy catalog without includeAdmission
        catalog = transport.model_catalog("codex", "acct", requested_model="exact-model", timeout_sec=3)
        assert catalog["models"] == [], "no synthetic model row"
        assert asked.count("/v2/operations") == expected_operations and asked[-1] == EXACT_READ
    assert closed == [1, 1]


def test_a_failed_negotiation_still_propagates_and_an_exhausted_budget_reads_nothing(tmp_path, monkeypatch):
    clock = [0.0]

    def models(_request):
        raise AssertionError("no model read after a failed negotiation or an exhausted budget")

    connect, asked, closed = real_engine(tmp_path, monkeypatch, {
        "operations": [500, {"operations": [None]}], "/v2/model-sources/codex/models": models})

    def connect_spending(**kwargs):
        gateway = connect(**kwargs)
        operations = gateway.operations
        gateway.operations = lambda **kw: (clock.__setitem__(0, 3.5) if asked else None) or operations(**kw)
        return gateway

    monkeypatch.setattr(metadata, "read_owned_gateway", connect_spending)
    monkeypatch.setattr(metadata, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    with pytest.raises(ClaudexorUnavailable) as failed:  # a refusal is not an unread answer: unchanged
        transport.model_catalog("codex", "acct", requested_model="exact-model", timeout_sec=3)
    assert failed.value.code == "http_500"
    clock[0] = 0.0
    with pytest.raises(TimeoutError):  # the unread answer arrived after the one budget was spent
        transport.model_catalog("codex", "acct", requested_model="exact-model", timeout_sec=3)
    assert asked == ["/v2/operations", "/v2/operations"] and closed == [1, 1]


# --- HTTP 503 whose ControlProblem body says ``malformed_response`` is a refusal, not an unread catalog ---------------
# Synthetic: the gateway's ``_problem`` takes the code from the body, so only the status separates it from the local
# 200 an unreadable catalog raises (``claudexor_metadata.listed_operations``). Neither optional reader degrades on it.

def _refused_as_malformed():
    import httpx

    return httpx.Response(503, json={"code": "malformed_response", "message": "synthetic engine refusal"})


def test_a_503_malformed_refusal_propagates_from_the_exact_model_read(tmp_path, monkeypatch):
    def models(_request):
        raise AssertionError("no model read after a refused negotiation")

    connect, asked, closed = real_engine(tmp_path, monkeypatch, {
        "operations": [_refused_as_malformed()], "/v2/model-sources/codex/models": models})
    monkeypatch.setattr(metadata, "read_owned_gateway", connect)
    with pytest.raises(ClaudexorUnavailable) as refused:
        transport.model_catalog("codex", "acct", requested_model="exact-model", timeout_sec=3)
    assert (refused.value.code, refused.value.status_code) == ("malformed_response", 503)
    assert asked == ["/v2/operations"] and closed == [1]


def test_a_503_malformed_refusal_propagates_from_the_model_sources_view(tmp_path, monkeypatch):
    import httpx

    listed = {"sources": [{"id": "codex"}]}
    connect, asked, closed = real_engine(tmp_path, monkeypatch, {
        "operations": [_refused_as_malformed(), {"operations": [None]}],
        "/v2/model-sources": lambda _request: httpx.Response(200, json=listed)})
    monkeypatch.setattr(transport, "read_owned_gateway", connect)
    with pytest.raises(ClaudexorUnavailable) as refused:
        transport.model_sources(processing_view=True)
    assert (refused.value.code, refused.value.status_code) == ("malformed_response", 503)
    assert asked == ["/v2/operations"]
    # The control: a 200 catalog that is not a list of operations withholds the view and the legacy listing answers.
    assert transport.model_sources(processing_view=True) == listed
    assert asked[1:] == ["/v2/operations", "/v2/model-sources"] and closed == [1, 1]
