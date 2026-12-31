"""Client ID metadata documents in a remote MCP server's sign-in (``mcp_oauth``), on the shared in-memory provider
(``tests._mcp_loopback.in_memory_provider``).

Which client a begin chooses: the owner's, a stored compatible one of the same issuer (a completed grant's, an
unfinished registration or owner's app), the provider's dynamic registration, then a document where registration is
absent or answers HTTP 401/403 (``SignInRequired.gated``), never on any other failure; an unfinished document attempt
alone does not keep a new sign-in from registering. Which document: the desktop one for a loopback return, this
server's own at ``OUROBOROS_MCP_PUBLIC_BASE`` for a return there or a begin without a browser. What such a client asks
for (no issuer-wide scope, a resource), that it completes and refreshes without a secret, that a new issuer takes
nothing of the old grant beyond the resource's open explicit demands (a later 401 and a refused refresh included),
which a covering grant or a sign-out retires while discovery keeps the latest address the server named, a 403 that
outlives its grant (a sign-out or a new consent), or a 401 whose consent is replaced before its refresh, refusing
its call without touching the record, and the public route that serves this server's document. Resource metadata
must cover the configured address before any client is chosen.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.parse

import httpx
import pytest

from ouroboros import mcp_oauth, oauth_engine
from tests._mcp_loopback import bearer_call, in_memory_provider

ISSUER = "https://auth.example"  # the provider's own
NEW_ISSUER = "https://auth2.example"
LATER_ISSUER = "https://auth3.example"
SERVER = "https://ouro.example.com:8443"
RETURN = oauth_engine.RETURN_PATH
DISCOVERY = "https://mcp.example/.well-known/oauth-protected-resource/tenant-7/mcp"  # named by the server; no default
MOVED = "https://mcp.example/.well-known/oauth-protected-resource/tenant-8/mcp"  # named by a later challenge
OPENED = "2026-11-22T10:00:00+00:00"  # when the server's 403 opened the gap


def _begin(cfg, **kwargs) -> dict:
    return asyncio.run(mcp_oauth.begin(cfg, **kwargs))


def _query(started: dict) -> dict:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(started["url"]).query))


def _complete(cfg, started: dict, seen) -> dict:
    return asyncio.run(mcp_oauth.complete(cfg, state=_query(started)["state"], code="synthetic-code", iss=seen.issuer))[0]


def _file(cfg) -> dict:
    return json.loads(mcp_oauth._path(cfg.id).read_text(encoding="utf-8"))


def _refused(cfg, **kwargs) -> mcp_oauth.MCPAuthRequired:
    with pytest.raises(mcp_oauth.MCPAuthRequired) as caught:
        _begin(cfg, **kwargs)
    return caught.value


def _discovered(seen, since: int) -> list:
    """The resource metadata addresses read after the first ``since`` requests, in order."""
    return [url for url in seen.requests[since:] if "oauth-protected-resource" in url]


def _demand(monkeypatch, cfg, scope: str, writer: str = "current", discovery: str = "") -> None:
    """A call through ``StoredBearer`` carries the stored grant and the server answers ``403 insufficient_scope``
    asking for ``scope`` (and naming ``discovery`` as its resource metadata, when given). ``writer="older"`` then files
    that answer as a writer before this change did, over the file as it stood before the call: the same challenge, the
    union of grant and ask with its start, and no demand of its own."""
    monkeypatch.setattr(mcp_oauth, "utc_now_iso", lambda: OPENED)
    before, sent = mcp_oauth._load(cfg), []
    header = f'Bearer error="insufficient_scope", scope="{scope}"' + (
        f', resource_metadata="{discovery}"' if discovery else "")

    def server(request):
        sent.append(request.headers.get("Authorization"))
        return httpx.Response(403, headers={"WWW-Authenticate": header})

    refused = bearer_call(cfg, server)
    assert sent == [f"Bearer {before['tokens']['access_token']}"]
    assert (refused.reason, refused.detail) == ("insufficient_scope", scope)
    if writer == "older":
        mcp_oauth._save(cfg, {**before, "challenge": _file(cfg)["challenge"],
                              "required_scope": oauth_engine.union(before["tokens"]["scope"], scope),
                              "required_scope_since": OPENED})


def _retired(cfg, seen, discovery: str = "") -> None:
    """No demand is left in the file, and a begin at yet another issuer (where the grant counts for nothing) asks for
    none of it, reading the resource metadata first where the server named it (``discovery``), if it did."""
    filed = _file(cfg)
    assert not {"required_scope", "required_scope_since", "resource_required_scope"} & filed.keys()
    assert set(filed.get("challenge") or {}) <= ({"resource_metadata"} if discovery else set())  # no step-up left
    seen.move(LATER_ISSUER)
    since = len(seen.requests)
    assert "scope" not in _query(_begin(cfg))
    if discovery:
        assert _discovered(seen, since)[0] == discovery


# -- this server's identity and document ---------------------------------------------------------------------------


@pytest.mark.parametrize("value,base", [
    ("https://ouro.example.com", "https://ouro.example.com"),
    ("  HTTPS://Ouro.Example.COM/  ", "https://ouro.example.com"),
    ("https://ouro.example.com:443", "https://ouro.example.com"),
    ("https://ouro.example.com:8443", "https://ouro.example.com:8443"),
    ("https://[2001:DB8:0::1]:8443", "https://[2001:db8::1]:8443"),
    ("https://10.0.0.7:9443", "https://10.0.0.7:9443"),
    ("", ""), ("ouro.example.com", ""), ("http://ouro.example.com", ""), ("https://ouro.example.com/ouroboros", ""),
    ("https://ouro.example.com/?a=1", ""), ("https://ouro.example.com#top", ""), ("https://owner@ouro.example.com", ""),
    ("https://*.example.com", ""), ("https://ouro.example.com:0", ""), ("https://ouro.example.com:65536", ""),
    ("https://ouro.example.com:", ""), ("https://ouro.example.com.", ""), ("https://-ouro.example.com", ""),
    ("https://ouro..example.com", ""), ("https://[2001:db8::zz]", ""), ("https://[fe80::1%25en0]", ""),
])
def test_the_public_base_is_one_canonical_https_origin_or_nothing(monkeypatch, value, base):
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, value)
    assert mcp_oauth.public_base() == base


def test_the_document_route_serves_this_servers_document_from_the_setting_alone(monkeypatch):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros.gateway import mcp as gateway_mcp

    client = TestClient(Starlette(routes=gateway_mcp.mcp_routes()))
    monkeypatch.delenv(mcp_oauth.PUBLIC_BASE_ENV, raising=False)
    assert client.get("/auth/mcp-client.json").status_code == 404
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, "https://ouro.example.com/ouroboros")  # a path: unusable
    assert client.get("/auth/mcp-client.json").status_code == 404
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, SERVER)
    answer = client.get("/auth/mcp-client.json", headers={"Host": "elsewhere.example", "Origin": "https://evil.example"})
    assert answer.status_code == 200 and answer.headers["content-type"].startswith("application/json")
    assert answer.json() == {
        "client_id": SERVER + "/auth/mcp-client.json", "client_name": "Ouroboros", "redirect_uris": [SERVER + RETURN],
        "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"],
        "token_endpoint_auth_method": "none", "token_endpoint_auth_methods_supported": ["none"],
        "application_type": "web"}
    assert client.head("/auth/mcp-client.json").status_code == 200
    assert client.post("/auth/mcp-client.json").status_code == 405


def test_a_provider_reads_the_document_through_the_password_gate(monkeypatch):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros import server_auth
    from ouroboros.gateway import mcp as gateway_mcp

    monkeypatch.setattr(server_auth, "get_configured_network_password", lambda: "synthetic-password")
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, SERVER)
    gate = server_auth.NetworkAuthGate(Starlette(routes=gateway_mcp.mcp_routes()))
    with TestClient(gate, client=("192.0.2.25", 32100)) as provider:  # a remote peer without a session
        assert provider.get("/auth/mcp-client.json").json()["client_id"] == SERVER + "/auth/mcp-client.json"
        assert provider.get("/api/mcp/status").status_code == 401  # the rest stays behind the password


# -- the resource the metadata names --------------------------------------------------------------------------------


@pytest.mark.parametrize("url,resource", [
    ("https://mcp.example/mcp", "https://other.example/mcp"),  # another origin
    ("https://mcp.example/mcp", "https://mcp.example/other"),  # an unrelated path of the same origin
    ("https://mcp.example/mcp", "https://mcp.example/mc"),  # a prefix that is no path segment
    ("https://mcp.example/mcp", "https://mcp.example/mcp/child"),  # narrower than the server
    ("https://mcp.example/mcp?tenant=a", "https://mcp.example/mcp?tenant=b"),  # a query of its own must be identical
    ("https://mcp.example/mcp", "https://mcp.example/mcp?tenant=a"),
])
def test_resource_metadata_for_another_resource_stops_before_any_client_or_authorization(monkeypatch, tmp_path, url,
                                                                                          resource):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, url=url, prm_resource=resource)
    refused = _refused(cfg)
    assert (refused.reason, refused.server_id) == ("resource_mismatch", cfg.id)
    assert not seen.registrations and not seen.tokens and not mcp_oauth._load(cfg).get("pending")


@pytest.mark.parametrize("url,resource", [
    ("https://mcp.example/mcp", "https://mcp.example/mcp"),
    ("https://mcp.example/mcp", "https://mcp.example/mcp/"),
    ("https://mcp.example/tenant/mcp", "https://mcp.example/tenant"),  # a parent path of the same origin
    ("https://mcp.example/tenant/mcp", "https://mcp.example/"),
    ("https://mcp.example/mcp?tenant=a", "https://mcp.example/mcp?tenant=a"),
    ("https://mcp.example/mcp?tenant=a", "https://mcp.example/mcp"),  # metadata without a query covers any
])
def test_resource_metadata_covering_the_server_signs_in_at_its_own_issuer(monkeypatch, tmp_path, url, resource):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, url=url, prm_resource=resource)
    started = _begin(cfg)  # the issuer is another origin than the resource; absent metadata: see the resource test below
    assert started["url"].startswith(ISSUER + "/authorize?") and len(seen.registrations) == 1
    assert _query(started)["resource"] == resource


# -- which client a begin chooses ----------------------------------------------------------------------------------


def test_status_identifies_the_current_provider_page_without_sharing_its_state(monkeypatch, tmp_path):
    cfg, _, _seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    first = _begin(cfg)
    assert first["pending_id"] == mcp_oauth.status(cfg)["pending_id"]
    second = _begin(cfg)
    status = mcp_oauth.status(cfg)
    assert status["pending"] and first["pending_id"] != status["pending_id"] == second["pending_id"]
    assert second["pending_id"] not in second["url"]
    assert _file(cfg)["pending"]["nonce"] not in str(status)


def test_a_provider_with_both_keeps_dynamic_registration(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    started = _begin(cfg)
    assert _query(started)["client_id"] == "registered-client" and len(seen.registrations) == 1
    assert _file(cfg)["pending"]["client"]["source"] == "registered"


@pytest.mark.parametrize("return_base", [
    "", f"http://localhost:{mcp_oauth.config.AGENT_SERVER_PORT}", "http://[::1]:9011", "http://127.0.0.1:9012",
])
def test_without_registration_a_loopback_return_uses_the_desktop_document(monkeypatch, tmp_path, return_base):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    started = _begin(cfg, return_base=return_base)
    redirect = mcp_oauth.redirect_uri(return_base)
    assert urllib.parse.urlsplit(redirect).hostname in ("127.0.0.1", "localhost", "::1")
    assert started["redirect_uri"] == redirect and not seen.registrations
    assert {key: _query(started)[key] for key in ("client_id", "redirect_uri")} == {
        "client_id": mcp_oauth.DESKTOP_CLIENT_ID, "redirect_uri": redirect}
    assert _file(cfg)["pending"]["client"] == {
        "client_id": mcp_oauth.DESKTOP_CLIENT_ID, "client_secret": None, "token_endpoint_auth_method": "none",
        "redirect_uri": redirect, "issuer": ISSUER, "source": "metadata_document"}


def test_alternate_port_on_localhost_preserves_manual_registration(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    origin = f"http://localhost:{mcp_oauth.config.AGENT_SERVER_PORT + 1}"
    with pytest.raises(mcp_oauth.MCPAuthRequired, match="no_self_registration"):
        _begin(cfg, return_base=origin)
    assert not seen.registrations
    started = _begin(cfg, return_base=origin, client_id="owner-app")
    assert _query(started)["client_id"] == "owner-app"
    assert started["redirect_uri"] == mcp_oauth.redirect_uri(origin)


@pytest.mark.parametrize("answer,gated", [
    (401, True), ((403, {"error": "invalid_client_metadata"}), True),  # the status alone, not the words
    ((400, {"error": "invalid_client_metadata"}), False), ((400, {"error": "access_denied"}), False), (400, False),
    (404, False), (429, False), ((500, {"error": "access_denied"}), False), (503, False),
])
def test_only_a_registration_answering_401_or_403_turns_to_the_document(monkeypatch, tmp_path, answer, gated):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=answer)
    if gated:
        assert _query(_begin(cfg))["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID
    else:
        refused = _refused(cfg)
        assert (refused.reason, refused.gated) == ("registration_rejected", False)
        assert not mcp_oauth._path(cfg.id).exists()  # nothing pending: no document was tried
    assert len(seen.registrations) == 1


def test_the_turn_to_the_document_logs_none_of_the_providers_words(monkeypatch, tmp_path, caplog):
    cfg, metadata, _seen = in_memory_provider(
        monkeypatch, tmp_path, registration=(403, {"error": "upstream_words", "error_description": "upstream text"}))
    metadata["registration_endpoint"] = ISSUER + "/register?tenant=t-1"
    with caplog.at_level(logging.INFO, logger=mcp_oauth.log.name):
        assert _query(_begin(cfg))["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "HTTP 401/403" in logged and "upstream" not in logged and "tenant" not in logged


def test_a_registration_that_fails_on_the_way_or_answers_garbage_is_not_swallowed(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration="unreachable")
    with pytest.raises(httpx.ConnectError):
        _begin(cfg)
    seen.registration = "garbage"
    with pytest.raises(Exception) as caught:  # a 201 without a client: the SDK's reader refuses it
        _begin(cfg)
    assert not isinstance(caught.value, mcp_oauth.MCPAuthRequired) and not mcp_oauth._path(cfg.id).exists()
    assert len(seen.registrations) == 2


def test_a_policy_refusal_without_an_eligible_document_keeps_its_refusal(monkeypatch, tmp_path):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path, registration=403, cimd=None)
    refused = _refused(cfg)
    assert refused.reason == "registration_rejected" and refused.gated is True


@pytest.mark.parametrize("cimd,methods", [("true", ("none",)), (1, ("none",)), (None, ("none",)), (False, ("none",)),
                                          (True, ("client_secret_basic",)), (True, ())])
def test_a_document_needs_a_json_true_flag_and_none_in_a_published_methods_list(monkeypatch, tmp_path, cimd, methods):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path, registration=None, cimd=cimd, methods=methods)
    refused = _refused(cfg)
    assert refused.reason == "no_self_registration" and mcp_oauth.redirect_uri("") in str(refused)
    assert refused.redirect_uri == mcp_oauth.redirect_uri("")


def test_an_omitted_methods_list_leaves_the_document_eligible(monkeypatch, tmp_path):
    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path, registration=None, methods=None)
    assert _query(_begin(cfg))["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID


def test_the_owners_app_and_a_stored_compatible_client_come_before_the_document(monkeypatch, tmp_path):
    cfg, metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    _complete(cfg, _begin(cfg), seen)  # a registered client, stored with the grant
    del metadata["registration_endpoint"]  # the provider now offers only documents
    assert _query(_begin(cfg))["client_id"] == "registered-client"
    assert _query(_begin(cfg, client_id="owner-app"))["client_id"] == "owner-app"
    assert len(seen.registrations) == 1


@pytest.mark.parametrize("choice", [{}, {"return_base": "http://localhost:7001", "client_id": "owner-app",
                                         "client_secret": "owner-secret"}])
def test_an_unfinished_registration_or_owners_app_is_chosen_again_without_registering(monkeypatch, tmp_path, choice):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    first = _begin(cfg, **choice)  # left unfinished: the pending record a writer before documents kept too
    again = _begin(cfg)
    assert (_query(again)["client_id"], again["redirect_uri"]) == (_query(first)["client_id"], first["redirect_uri"])
    assert _file(cfg)["pending"]["client"]["source"] == ("owner" if choice else "registered")
    assert len(seen.registrations) == (0 if choice else 1)


def test_a_new_sign_in_registers_where_only_an_unfinished_document_attempt_is_stored(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=403)  # 401 alike: the matrix above
    first = _begin(cfg)  # registration refused: the document, never completed, and no other client
    assert _query(first)["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID and "client" not in _file(cfg)
    seen.registration = 201  # the provider registers apps again
    again = _begin(cfg)
    assert _query(again)["client_id"] == "registered-client" and len(seen.registrations) == 2
    assert _file(cfg)["pending"]["client"]["source"] == "registered"
    _complete(cfg, again, seen)
    assert _file(cfg)["client"]["client_id"] == "registered-client"


def test_a_completed_document_client_stays_chosen_once_registration_works_again(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=403)
    _complete(cfg, _begin(cfg), seen)  # the refused registration turned to the document, which signed in
    seen.registration = 201
    for _attempt in range(2):  # a new sign-in, then another beside its unfinished attempt
        assert _query(_begin(cfg))["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID
    assert len(seen.registrations) == 1 and _file(cfg)["client"]["source"] == "metadata_document"


@pytest.mark.parametrize("registration", [None, 201])
def test_a_new_issuer_takes_none_of_the_old_client_which_works_until_the_new_grant_completes(monkeypatch, tmp_path,
                                                                                            registration):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=registration,
                                              methods=("none", "client_secret_post"))  # the owner's secret goes in the body
    owner_return = mcp_oauth.redirect_uri("http://localhost:7001")
    seen.granted = "files:read files:admin"
    _complete(cfg, _begin(cfg, return_base="http://localhost:7001", client_id="owner-app",
                          client_secret="owner-secret"), seen)
    assert seen.tokens[-1]["client_secret"] == "owner-secret"
    _demand(monkeypatch, cfg, "files:write")
    same = _begin(cfg)  # the same issuer: the owner's app at its own return, the grant kept and widened
    assert (_query(same)["client_id"], same["redirect_uri"]) == ("owner-app", owner_return)
    assert set(_query(same)["scope"].split()) == {"files:write", "files:read", "files:admin"}
    seen.move(NEW_ISSUER)
    moved = _begin(cfg)
    query = _query(moved)
    assert query["client_id"] != "owner-app" and moved["redirect_uri"] == query["redirect_uri"] == mcp_oauth.redirect_uri("")
    assert all(body["redirect_uris"] == [mcp_oauth.redirect_uri("")] for body in seen.registrations)
    assert query["scope"] == "files:write"  # the server's own ask; the old grant's scopes stay with the old issuer
    held = _file(cfg)
    assert held["tokens"]["access_token"] == "access-1" and held["client"]["client_id"] == "owner-app"
    seen.granted = "files:write"
    _complete(cfg, moved, seen)
    assert seen.tokens[-1]["client_id"] == query["client_id"] and "client_secret" not in seen.tokens[-1]
    filed = _file(cfg)
    assert (filed["issuer"], filed["client"]["client_id"]) == (NEW_ISSUER, query["client_id"])


@pytest.mark.parametrize("writer", ["current", "older"])
@pytest.mark.parametrize("replaced", [False, True])
@pytest.mark.parametrize("granted", ["files:read", "files:read files:write"])
def test_an_explicit_demand_stays_open_at_a_new_issuer_until_a_grant_covers_it(monkeypatch, tmp_path, writer, replaced,
                                                                               granted):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    seen.granted = "files:read files:admin"
    _complete(cfg, _begin(cfg), seen)
    _demand(monkeypatch, cfg, "files:write", writer)
    row = mcp_oauth.status(cfg)
    assert (row["reason"], row["required_scope_since"]) == ("insufficient_scope", OPENED)
    if replaced:  # a later Bearer 401 names only where to discover, and the refresh it calls for is refused
        seen.refresh = (400, {"error": "invalid_grant"})
        refused = bearer_call(cfg, lambda request: httpx.Response(401, headers={
            "WWW-Authenticate": f'Bearer resource_metadata="{DISCOVERY}"'}))
        assert (refused.reason, mcp_oauth.status(cfg)["state"]) == ("refresh_rejected", "sign_in_required")
        assert _file(cfg)["challenge"] == {"resource_metadata": DISCOVERY} and "tokens" not in _file(cfg)
    seen.move(NEW_ISSUER)
    since = len(seen.requests)
    moved = _begin(cfg)
    assert _query(moved)["scope"] == "files:write"  # the server's own ask; the old grant's scopes stay with the old issuer
    if replaced:
        assert _discovered(seen, since)[0] == DISCOVERY
    seen.granted = granted
    assert _complete(cfg, moved, seen) == {"ok": True, "server": cfg.id, "scope": granted}
    assert seen.tokens[-1]["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID
    filed, row = _file(cfg), mcp_oauth.status(cfg)
    assert (filed["issuer"], filed["tokens"]["access_token"], filed["tokens"]["scope"]) == (
        NEW_ISSUER, f"access-{len(seen.tokens)}", granted)
    if "files:write" in granted.split():
        assert (row["state"], row.get("reason"), row.get("required_scope")) == ("signed_in", None, None)
        _retired(cfg, seen, DISCOVERY if replaced else "")
    else:  # still open: just the demanded permission, from the 403's start; nothing of files:admin
        assert (row["state"], row["reason"], row["required_scope"], row["required_scope_since"]) == (
            "signed_in", "insufficient_scope", "files:write", OPENED)
        since = len(seen.requests)
        assert set(_query(_begin(cfg))["scope"].split()) == {"files:read", "files:write"}
        if replaced:
            assert _discovered(seen, since)[0] == DISCOVERY
            assert asyncio.run(mcp_oauth.sign_out(cfg))["ok"]
            assert "pending" not in _file(cfg)
            _retired(cfg, seen, DISCOVERY)


@pytest.mark.parametrize("writer", ["current", "older"])
@pytest.mark.parametrize("ending", ["covered", "signed_out"])
def test_a_demand_a_grant_covers_or_a_sign_out_ends_is_retired_and_discovery_keeps_the_servers_address(
        monkeypatch, tmp_path, writer, ending):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    _complete(cfg, _begin(cfg), seen)
    _demand(monkeypatch, cfg, "files:write", writer, discovery=DISCOVERY)  # the 403 names its resource metadata too
    if ending == "covered":
        since = len(seen.requests)
        step_up = _begin(cfg)
        assert _discovered(seen, since)[0] == DISCOVERY
        assert set(_query(step_up)["scope"].split()) == {"files:read", "files:write"}
        seen.granted = "files:read files:write"
        _complete(cfg, step_up, seen)
        row = mcp_oauth.status(cfg)
        assert (row["state"], row.get("reason"), row.get("required_scope")) == ("signed_in", None, None)
    else:  # an explicit sign-out with the 403 still open
        assert asyncio.run(mcp_oauth.sign_out(cfg))["ok"]
        assert mcp_oauth.status(cfg)["reason"] == "signed_out" and "tokens" not in _file(cfg)
    _retired(cfg, seen, DISCOVERY)


@pytest.mark.parametrize("named", [MOVED, ""])
@pytest.mark.parametrize("writer", ["current", "older"])
def test_a_401_after_a_refreshed_retry_keeps_the_latest_address_and_both_demands_at_a_new_issuer(
        monkeypatch, tmp_path, writer, named):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    seen.granted = "files:read files:admin"
    _complete(cfg, _begin(cfg), seen)
    _demand(monkeypatch, cfg, "files:write", writer)
    _demand(monkeypatch, cfg, "files:delete")  # a second, different demand, filed over the first
    answers = iter([f'Bearer resource_metadata="{DISCOVERY}", scope="files:old"',  # the first 401, then the retry's
                    'Bearer error="invalid_token"' + (f', resource_metadata="{named}"' if named else "")])
    refused = bearer_call(cfg, lambda request: httpx.Response(401, headers={"WWW-Authenticate": next(answers)}))
    assert refused.reason == "token_rejected" and seen.tokens[-1]["grant_type"] == "refresh_token"
    assert _file(cfg)["challenge"] == {"resource_metadata": named or DISCOVERY, "error": "invalid_token"}
    seen.move(NEW_ISSUER)
    since = len(seen.requests)
    assert set(_query(_begin(cfg))["scope"].split()) == {"files:write", "files:delete"}  # nothing the old grant held
    assert _discovered(seen, since)[0] == (named or DISCOVERY)


@pytest.mark.parametrize("ending", ["signed_out", "consented"])
def test_a_403_that_arrives_after_its_grant_ended_refuses_the_call_and_leaves_the_record(monkeypatch, tmp_path,
                                                                                         ending):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    _complete(cfg, _begin(cfg), seen)
    settled = {}

    async def server(request):  # the call left with the old token; its grant ends before the answer arrives
        if ending == "signed_out":
            await mcp_oauth.sign_out(cfg)
        else:
            started = await mcp_oauth.begin(cfg)
            await mcp_oauth.complete(cfg, state=_query(started)["state"], code="synthetic-code", iss=seen.issuer)
        settled.update(_file(cfg))
        return httpx.Response(403, headers={
            "WWW-Authenticate": 'Bearer error="insufficient_scope", scope="files:write"'})

    with pytest.raises(mcp_oauth.StaleRequest):
        bearer_call(cfg, server)
    assert _file(cfg) == settled


def test_begin_for_a_previous_address_leaves_the_current_pending_sign_in(monkeypatch, tmp_path):
    from dataclasses import replace

    from ouroboros import config

    cfg, _metadata, _seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    current = replace(cfg, url=cfg.url + "?current=1")
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings_path)
    settings_path.write_text(json.dumps({"MCP_SERVERS": [
        {"id": current.id, "enabled": True, "url": current.url},
    ]}), encoding="utf-8")
    mcp_oauth._save(current, {"pending": {"nonce": "synthetic-current-pending"}})
    kept = _file(current)
    with pytest.raises(mcp_oauth.StaleRequest):
        _begin(cfg)
    assert _file(current) == kept


@pytest.mark.parametrize("tokens", [
    {"access_token": "access-1", "refresh_token": "refresh-b"},  # the rejected token
    {"access_token": "access-1"},  # the rejected token, nothing to refresh it with
    {"access_token": "access-b", "refresh_token": "refresh-b", "expires_at": 1},  # its own, already expired
    {"access_token": "access-b", "refresh_token": "refresh-b"},  # its own, valid
], ids=["rejected-token", "rejected-token-unrefreshable", "expired", "valid"])
def test_a_401_refreshes_only_the_consent_its_request_used(monkeypatch, tmp_path, tokens):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    _complete(cfg, _begin(cfg), seen)
    replacement = {**_file(cfg), "consent_nonce": "synthetic-replacement", "tokens": tokens}
    current_grant, sent = oauth_engine.current_grant, []

    async def filed_meanwhile(*args, **kwargs):  # a new consent lands after the 401, before the refresh it calls for
        mcp_oauth._save(cfg, replacement)
        return await current_grant(*args, **kwargs)

    def server(request):
        sent.append(request.headers["Authorization"])
        return httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})

    monkeypatch.setattr(oauth_engine, "current_grant", filed_meanwhile)
    exchanged = len(seen.tokens)
    with pytest.raises(mcp_oauth.StaleRequest):
        bearer_call(cfg, server)
    assert sent == ["Bearer access-1"] and len(seen.tokens) == exchanged  # no retry, no refresh
    assert _file(cfg) == replacement  # the new consent's record is untouched


@pytest.mark.parametrize("denial", [401, 403])
def test_a_delayed_denial_belongs_to_the_same_legacy_consent_after_refresh(monkeypatch, tmp_path, denial):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    _complete(cfg, _begin(cfg), seen)
    legacy = _file(cfg)
    del legacy["consent_nonce"]  # a registered grant written before consent nonces
    mcp_oauth._save(cfg, legacy)
    sent = {"delayed": [], "rotate": []}

    async def call():
        async def server(request):
            name, token = request.headers["X-Synthetic-Call"], request.headers["Authorization"]
            sent[name].append(token)
            if token == "Bearer access-2":
                return httpx.Response(200)
            assert token == "Bearer access-1"
            if name == "rotate":
                return httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})
            # The delayed call has sent access-1; let a separate request finish its real refresh before replying.
            assert (await client.get(cfg.url, headers={"X-Synthetic-Call": "rotate"})).status_code == 200
            challenge = "Bearer" if denial == 401 else 'Bearer error="insufficient_scope", scope="files:write"'
            return httpx.Response(denial, headers={"WWW-Authenticate": challenge})

        async with httpx.AsyncClient(auth=mcp_oauth.StoredBearer(cfg), transport=httpx.MockTransport(server)) as client:
            if denial == 401:
                assert (await client.get(cfg.url, headers={"X-Synthetic-Call": "delayed"})).status_code == 200
            else:
                with pytest.raises(mcp_oauth.MCPAuthRequired) as caught:
                    await client.get(cfg.url, headers={"X-Synthetic-Call": "delayed"})
                assert (caught.value.reason, caught.value.detail) == ("insufficient_scope", "files:write")

    asyncio.run(call())
    assert sent == {"rotate": ["Bearer access-1", "Bearer access-2"],
                    "delayed": ["Bearer access-1", "Bearer access-2"] if denial == 401 else ["Bearer access-1"]}
    assert [body["grant_type"] for body in seen.tokens] == ["authorization_code", "refresh_token"]
    filed = _file(cfg)
    assert filed["tokens"]["access_token"] == "access-2" and "consent_nonce" not in filed
    if denial == 403:
        assert filed["resource_required_scope"] == "files:write"
        assert set(mcp_oauth.status(cfg)["required_scope"].split()) == {"files:read", "files:write"}


# -- this server's document ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("return_base", [SERVER, ""])
def test_a_return_to_the_configured_origin_or_a_tool_begin_uses_this_servers_document(monkeypatch, tmp_path,
                                                                                       return_base):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, SERVER + "/")
    started = _begin(cfg, return_base=return_base)
    document = mcp_oauth.client_document(SERVER)
    assert started["redirect_uri"] == SERVER + RETURN == document["redirect_uris"][0]
    assert {key: _query(started)[key] for key in ("client_id", "redirect_uri")} == {
        "client_id": document["client_id"], "redirect_uri": SERVER + RETURN}
    assert not seen.registrations


def test_a_tool_begin_on_a_configured_installation_keeps_the_old_path_where_no_document_is_chosen(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, SERVER)
    started = _begin(cfg)
    assert started["redirect_uri"] == mcp_oauth.redirect_uri("") and seen.registrations[0]["redirect_uris"] == [
        mcp_oauth.redirect_uri("")]


def test_a_browser_at_another_origin_stays_on_the_old_path(monkeypatch, tmp_path):
    cfg, metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, SERVER)
    refused = _refused(cfg, return_base="https://other.example")
    assert refused.reason == "no_self_registration" and "https://other.example" + RETURN in str(refused)
    assert _query(_begin(cfg, return_base="http://127.0.0.1:8765"))["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID
    metadata["registration_endpoint"], seen.registration = ISSUER + "/register", 201
    assert _begin(cfg, return_base="https://other.example")["redirect_uri"] == "https://other.example" + RETURN
    assert seen.registrations[0]["redirect_uris"] == ["https://other.example" + RETURN]


# -- what a document client asks for, and its grant ----------------------------------------------------------------


def test_a_document_client_never_asks_for_every_scope_its_issuer_lists(monkeypatch, tmp_path):
    cfg, metadata, _seen = in_memory_provider(monkeypatch, tmp_path)
    assert _query(_begin(cfg))["scope"] == "everything:all"  # a registered client keeps today's choice
    del metadata["registration_endpoint"]
    mcp_oauth._path(cfg.id).unlink()
    assert "scope" not in _query(_begin(cfg))  # no challenge, no resource scopes: none asked
    mcp_oauth._save(cfg, {"challenge": {"scope": "files:write"}})
    assert _query(_begin(cfg))["scope"] == "files:write"


def test_a_document_client_asks_for_the_resource_scopes_and_keeps_its_grant_on_step_up(monkeypatch, tmp_path):
    cfg, _metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None, prm_scopes=["files:read"])
    started = _begin(cfg)
    assert _query(started)["scope"] == "files:read" and _query(started)["resource"] == cfg.url
    _complete(cfg, started, seen)
    mcp_oauth._save(cfg, {**mcp_oauth._load(cfg), "required_scope": "files:write"})
    assert set(_query(_begin(cfg))["scope"].split()) == {"files:read", "files:write"}


def test_without_resource_metadata_a_document_client_names_the_server_as_its_resource(monkeypatch, tmp_path):
    cfg, metadata, _seen = in_memory_provider(monkeypatch, tmp_path, prm=404, issuer="https://mcp.example")
    assert "resource" not in _query(_begin(cfg))  # a registered client keeps today's request
    del metadata["registration_endpoint"]
    mcp_oauth._path(cfg.id).unlink()
    assert _query(_begin(cfg))["resource"] == "https://mcp.example/mcp"


def test_a_document_sign_in_completes_and_refreshes_without_a_secret_keeping_the_old_grant_until_then(monkeypatch,
                                                                                                      tmp_path):
    cfg, metadata, seen = in_memory_provider(monkeypatch, tmp_path)
    _complete(cfg, _begin(cfg, return_base="http://localhost:7001"), seen)  # an older grant, another return address
    del metadata["registration_endpoint"]
    started = _begin(cfg)
    assert _query(started)["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID
    held = _file(cfg)
    assert held["tokens"]["access_token"] == "access-1" and held["client"]["source"] == "registered"
    _complete(cfg, started, seen)
    filed = _file(cfg)
    assert filed["client"]["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID and filed["tokens"]["access_token"] == "access-2"
    assert seen.tokens[-1]["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID and "client_secret" not in seen.tokens[-1]
    assert asyncio.run(mcp_oauth.current_token(cfg, rejected="access-2")) == "access-3"
    assert seen.tokens[-1]["grant_type"] == "refresh_token" and seen.tokens[-1]["client_id"] == mcp_oauth.DESKTOP_CLIENT_ID
    assert "client_secret" not in seen.tokens[-1] and seen.tokens[-1]["resource"] == cfg.url


def test_a_stored_document_client_is_derived_again_at_each_begin(monkeypatch, tmp_path):
    cfg, metadata, seen = in_memory_provider(monkeypatch, tmp_path, registration=None)
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, SERVER)
    _complete(cfg, _begin(cfg, return_base=SERVER), seen)
    moved = "https://moved.example.com"
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, moved)
    assert _query(_begin(cfg, return_base=moved))["client_id"] == moved + "/auth/mcp-client.json"
    monkeypatch.delenv(mcp_oauth.PUBLIC_BASE_ENV)
    assert _refused(cfg, return_base=SERVER).reason == "no_self_registration"  # the old document is not reused
    monkeypatch.setenv(mcp_oauth.PUBLIC_BASE_ENV, SERVER)
    metadata["client_id_metadata_document_supported"] = False
    assert _refused(cfg, return_base=SERVER).reason == "no_self_registration"
