"""Account-credit consent and its mounted owner route, using only a synthetic engine."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import claudexor_credits as credits
from ouroboros import install_identity
from ouroboros.gateway import claudexor_credits as route
from ouroboros.gateways.claudexor import ClaudexorUnavailable

CLIENT = "ouroboros-" + hashlib.sha256(credits._CLIENT_DOMAIN + b"install-test").hexdigest()[:32]
OWNER_PATH = "/api/owner/claudexor/account-credits"
ENGINE_PATH = "/v2/account-credits"
OPERATIONS = [{"method": method, "path": ENGINE_PATH} for method in ("GET", "PATCH")]


def _row(**changes):
    return {"harnessId": "codex", "profileId": "work", "mode": "native_credits", "payerId": "payer-1",
            "payerLabel": "Example · Pro (…217)", "enabled": True, "revision": "rev-1", "eligible": True,
            "reason": None} | changes


def _off(**changes):
    return _row(enabled=False, eligible=False, reason="consent_disabled") | changes


def _envelope(*rows):
    return {"client": CLIENT, "accounts": list(rows or [_row()])}


def _change(**updates):
    return {"harnessId": "codex", "profileId": "work", "payerId": "payer-1", "revision": "rev-1", "enabled": False} | updates


class _Gateway:
    def __init__(self):
        self.catalog = OPERATIONS.copy()
        self.answers = []
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def handshake(self, *, timeout_sec):
        return {}

    def operations(self, *, timeout_sec):
        return self.catalog

    def _request(self, method, path, *, json_body=None, timeout_sec=None):
        self.calls.append((method, path, json_body, timeout_sec))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def _identified(monkeypatch):
    monkeypatch.setattr(install_identity, "recorded_id", lambda _path: "install-test")


@pytest.fixture
def engine(monkeypatch):
    from ouroboros import claudexor_daemon as owned
    from ouroboros.gateways import claudexor as transport

    gateway = _Gateway()
    monkeypatch.setattr(owned, "owned_config_dir", lambda: None)
    monkeypatch.setattr(transport, "ClaudexorGateway", lambda _endpoint: gateway)
    monkeypatch.setattr(transport, "discover_daemon_at", lambda _config: "endpoint")
    return gateway


@pytest.fixture
def browser(engine):
    with TestClient(Starlette(routes=route.account_credits_routes())) as client:
        yield client


def test_client_names_this_installation_and_nothing_before_its_identity(monkeypatch):
    assert credits.credit_client() == CLIENT
    monkeypatch.setattr(install_identity, "recorded_id", lambda _path: "install-other")
    other = credits.credit_client()
    assert other.startswith("ouroboros-") and other != CLIENT
    monkeypatch.setattr(install_identity, "recorded_id", lambda _path: "")
    assert credits.credit_client() == ""


def test_support_needs_both_exact_catalog_operations():
    assert credits.credits_supported([{"method": "GET", "path": "/v2/other"}, *OPERATIONS])


@pytest.mark.parametrize("operations", [
    [], None, OPERATIONS[:1], [*OPERATIONS, OPERATIONS[1]], [*OPERATIONS, {}],
    [{"method": "GET", "path": []}, OPERATIONS[1]],
    [OPERATIONS[0], {"method": "patch", "path": ENGINE_PATH}],
    [OPERATIONS[0], {"method": "PATCH", "path": ENGINE_PATH + "/"}],
])
def test_malformed_or_inexact_catalog_advertises_no_support(operations):
    assert not credits.credits_supported(operations)


def _assert_malformed(snapshot):
    with pytest.raises(ClaudexorUnavailable) as refused:
        credits.validate_credits(snapshot, CLIENT)
    assert refused.value.code == "malformed_response"
    assert credits.credit_approval(snapshot, harness_id="codex", profile_id="work") is None


def test_envelope_keeps_only_public_fields_and_refuses_foreign_answer():
    assert credits.validate_credits(_envelope(_row(email="private@example.test")), CLIENT) == _envelope()
    for foreign in ({**_envelope(), "client": "ouroboros-bad"}, [_row()], {"accounts": []}, None):
        _assert_malformed(foreign)


@pytest.mark.parametrize("change", [
    {"mode": "api_key"}, {"enabled": "yes"}, {"eligible": None}, {"revision": None}, {"reason": 3},
    {"payerId": "  "}, {"profileId": ""}, {"harnessId": " codex"}, {"profileId": "work\t"},
    {"revision": "x" * 257}, {"revision": "🙂" * 129}, {"payerId": None},
    {"mode": "provider_managed"}, {"eligible": False}, {"enabled": False},
    {"enabled": False, "eligible": False, "reason": "consent_disabled", "revision": 7},
])
def test_a_malformed_row_refuses_the_whole_answer_even_with_a_valid_pinned_row(change):
    _assert_malformed(_envelope(_row(), _row(profileId="other", revision="rev-2") | change))


@pytest.mark.parametrize("key", ["payerId", "payerLabel", "revision", "reason"])
def test_nullable_keys_may_be_null_but_not_absent(key):
    row = _off(payerId=None, payerLabel=None, revision=None, reason="payer_unconfirmed")
    assert credits.validate_credits(_envelope(row), CLIENT) == _envelope(row)
    del row[key]
    _assert_malformed(_envelope(row))


def test_provider_managed_is_information_only():
    row = _off(harnessId="claude", mode="provider_managed", payerId=None, payerLabel=None,
               revision=None, reason="provider_managed")
    snapshot = _envelope(row)
    assert credits.validate_credits(snapshot, CLIENT) == snapshot
    assert credits.credit_approval(snapshot, harness_id="claude") is None


@pytest.mark.parametrize("reason", ["payer_changed", "payer_unconfirmed"])
def test_saved_binding_remains_visible_for_revoke_but_never_an_approval(reason):
    snapshot = _envelope(_row(eligible=False, reason=reason))
    assert credits.validate_credits(snapshot, CLIENT) == snapshot
    assert credits.credit_approval(snapshot, harness_id="codex") is None


@pytest.mark.parametrize("reason", ["included_usage_remaining", "provider_spending_blocked", "future_engine_reason"])
def test_other_current_reasons_preserve_consent_and_leave_admission_to_engine(reason):
    snapshot = _envelope(_row(eligible=False, reason=reason))
    assert credits.validate_credits(snapshot, CLIENT) == snapshot
    assert credits.credit_approval(snapshot, harness_id="codex") == {"client": CLIENT, "revisions": ["rev-1"]}


@pytest.mark.parametrize("second", [_row(revision="rev-2"), _row(profileId="another")])
def test_duplicate_binding_or_revision_refuses_the_answer(second):
    _assert_malformed(_envelope(_row(), second))


def test_read_sends_client_and_model_and_refuses_without_an_identity(monkeypatch):
    gateway = _Gateway()
    gateway.answers = [_envelope(), _envelope()]
    assert credits.read_credits(gateway, model="gpt-x", timeout_sec=1.5) == _envelope()
    assert credits.read_credits(gateway) == _envelope()
    assert gateway.calls == [("GET", f"{ENGINE_PATH}?client={CLIENT}&model=gpt-x", None, 1.5),
                             ("GET", f"{ENGINE_PATH}?client={CLIENT}", None, 3.0)]
    monkeypatch.setattr(install_identity, "recorded_id", lambda _path: "")
    with pytest.raises(ClaudexorUnavailable) as refused:
        credits.read_credits(gateway)
    assert refused.value.code == "install_identity_unavailable"
    assert len(gateway.calls) == 2


def test_approval_uses_only_current_native_revisions_for_the_harness_and_exact_pin():
    revision = "x" * 256
    snapshot = _envelope(_row(), _row(profileId="second", revision=revision), _off(profileId="third", revision="rev-3"))
    assert credits.credit_approval(snapshot, harness_id="codex") == {"client": CLIENT, "revisions": ["rev-1", revision]}
    assert credits.credit_approval(snapshot, harness_id="codex", profile_id="second") == {
        "client": CLIENT, "revisions": [revision]}
    for harness, profile in (("claude", ""), ("codex", "second "), ("codex", "third"), ("codex", None)):
        assert credits.credit_approval(snapshot, harness_id=harness, profile_id=profile) is None


def test_mounted_head_is_passive_and_get_never_caches_a_snapshot(browser, engine):
    engine.answers = [_envelope(), _envelope(_row(internal="dropped"))]
    head = browser.request("HEAD", OWNER_PATH, json=_change(enabled=True))
    assert head.status_code == 200 and head.content == b""
    response = browser.get(OWNER_PATH, params={"model": "gpt-x"})
    assert response.status_code == 200 and response.json() == _envelope()
    assert response.headers["Cache-Control"] == "no-store"
    assert [call[:3] for call in engine.calls] == [
        ("GET", f"{ENGINE_PATH}?client={CLIENT}", None),
        ("GET", f"{ENGINE_PATH}?client={CLIENT}&model=gpt-x", None),
    ]
    assert browser.post(OWNER_PATH, json=_change()).status_code == 405
    assert browser.patch("/api/claudexor/account-credits", json=_change()).status_code == 404
    assert len(engine.calls) == 2


@pytest.mark.parametrize("query", ["model=", "model=%20gpt", "model=a&model=b", "client=foreign"])
def test_bad_get_query_refuses_before_contacting_engine(browser, engine, query):
    assert browser.get(f"{OWNER_PATH}?{query}").status_code == 400
    assert not engine.calls


def test_absent_support_and_missing_get_operation_are_not_empty_state(browser, engine):
    engine.catalog = OPERATIONS[:1]
    response = browser.get(OWNER_PATH)
    assert (response.status_code, response.json()["code"]) == (501, "account_credits_unsupported")
    assert not engine.calls
    engine.catalog = OPERATIONS
    engine.answers = [ClaudexorUnavailable("http_404", "no route", status_code=404)]
    assert browser.get(OWNER_PATH).status_code == 501
    assert len(engine.calls) == 1


def test_handshake_version_refusal_is_unsupported_without_a_credit_call(browser, engine, monkeypatch):
    def legacy_handshake(**_kwargs):
        raise ClaudexorUnavailable("engine_too_old", "old daemon")

    monkeypatch.setattr(engine, "handshake", legacy_handshake)
    response = browser.get(OWNER_PATH)
    assert (response.status_code, response.json()["code"]) == (501, "account_credits_unsupported")
    assert not engine.calls


def test_patch_can_revoke_previous_binding_and_return_the_new_payer(browser, engine):
    off = _off(payerId="payer-2", revision="rev-2")
    engine.answers = [_envelope(_row(eligible=False, reason="payer_changed")), _envelope(off)]
    saved = browser.get(OWNER_PATH).json()["accounts"][0]
    change = {key: saved[key] for key in ("harnessId", "profileId", "payerId", "revision")} | {"enabled": False}
    response = browser.patch(OWNER_PATH, json=change)
    assert response.status_code == 200 and response.json() == _envelope(off)
    assert [call[:3] for call in engine.calls] == [
        ("GET", f"{ENGINE_PATH}?client={CLIENT}", None), ("PATCH", ENGINE_PATH, {"client": CLIENT, **change}),
    ]


def test_patch_explicitly_enables_an_exact_off_revision_once(browser, engine):
    change = _change(enabled=True, revision="x" * 256)
    engine.answers = [_envelope(_row(revision="new-enabled-revision"))]
    response = browser.patch(OWNER_PATH, json=change)
    assert response.status_code == 200
    assert response.json()["accounts"][0]["revision"] == "new-enabled-revision"
    assert [call[:3] for call in engine.calls] == [("PATCH", ENGINE_PATH, {"client": CLIENT, **change})]


@pytest.mark.parametrize("body", [
    _change(enabled="false"), _change(client="claudexor"), _change(profileId="work "),
    _change(payerId="\tforeign"), _change(revision="x" * 257),
    {"harnessId": "codex", "profileId": "work", "payerId": "payer-1", "enabled": True},
])
def test_patch_refuses_nonexact_changes_without_engine_request(browser, engine, body):
    assert browser.patch(OWNER_PATH, json=body).status_code == 400
    assert not engine.calls


def test_foreign_patch_answer_never_confirms_the_write(browser, engine):
    engine.answers = [{**_envelope(), "client": "claudexor"}]
    response = browser.patch(OWNER_PATH, json=_change(enabled=True))
    assert (response.status_code, response.json()["code"]) == (503, "malformed_response")
    assert len(engine.calls) == 1


@pytest.mark.parametrize("method,status,engine_code,public_code", [
    ("GET", 400, "invalid_request", "account_credits_bad_request"),
    ("GET", 401, "unauthorized", "account_credits_engine_unauthenticated"),
    ("PATCH", 403, "credits_not_allowed", "credits_not_allowed"),
    ("PATCH", 409, "credits_binding_changed", "credits_binding_changed"),
    ("PATCH", 500, "private-internal", "account_credits_unavailable"),
])
def test_engine_problem_is_safe_and_does_not_retry(browser, engine, method, status, engine_code, public_code):
    engine.answers = [ClaudexorUnavailable(engine_code, "private-internal", status_code=status,
                                           required_actions=("private-internal",))]
    response = browser.request(method, OWNER_PATH, json=_change(enabled=True) if method == "PATCH" else None)
    assert (response.status_code, response.json()["code"]) == (503 if status == 500 else status, public_code)
    assert "private-internal" not in response.text
    assert len(engine.calls) == 1


def test_task_browser_applies_existing_owner_control_fence(monkeypatch):
    from ouroboros import browser_policy

    monkeypatch.setattr(browser_policy, "runtime_service_kind", lambda *_args: "main")
    request = SimpleNamespace(url="http://127.0.0.1:8765" + OWNER_PATH, method="PATCH")
    check = browser_policy.browser_request_block_reason
    assert check(request, None, restricted=False, runtime_mode="pro").startswith("BROWSER_OWNER_CONTROL_BLOCKED")
    request.method = "HEAD"
    assert check(request, None, restricted=False, runtime_mode="pro") == ""


def test_route_and_published_shapes_name_one_contract(tmp_path):
    from ouroboros.gateway.endpoint_index import HTTP_ENDPOINTS, HTTP_SHAPES
    from ouroboros.gateway.router import collect_routes
    from ouroboros.gateway.schema import contract_typed_dict

    for method in ("GET", "PATCH"):
        key = f"{method} {OWNER_PATH}"
        assert key in HTTP_ENDPOINTS and key in HTTP_SHAPES
    routes = {r.path: r.methods for r in collect_routes(data_dir=tmp_path) if hasattr(r, "methods")}
    assert routes[OWNER_PATH] == {"GET", "HEAD", "PATCH"}
    for name in ("ClaudexorAccountCredits", "ClaudexorAccountCreditsPatchRequest"):
        assert contract_typed_dict(name) is not None
