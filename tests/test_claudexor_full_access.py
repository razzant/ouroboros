"""The existing trust HTTP surface grants only an absent caller-authorized scope; where the scoped answer names its
``source`` a delegated run's own temporary scope is only read (``temporary=True``)."""
import json
from urllib.parse import quote

import httpx
import pytest

from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable, DaemonEndpoint


ROOT = "/owner/project with spaces & unicode-ю"
PATH = "/owner/claudexor/trust/scoped.yaml"


def state(allow=False, **changes):
    return {"repoRoot": ROOT, "path": PATH, "allowFullAccess": allow,
            "accessDefault": "workspace_write", "testCommandGrantCount": 0, **changes}


@pytest.fixture
def gateway(monkeypatch):
    replies, requests = [], []
    client = httpx.Client

    def handler(request):
        requests.append(request)
        assert request.url.path == "/v2/trust"
        assert request.headers["Authorization"] == "Bearer fixture-control-token"
        assert request.headers["X-Claudexor-Protocol-Major"] == "3"
        assert replies, "Unexpected extra trust request"
        reply = replies.pop(0)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(
        **kwargs, transport=httpx.MockTransport(handler)))
    with ClaudexorGateway(DaemonEndpoint("127.0.0.1", 1, "fixture-control-token")) as instance:
        yield instance, replies, requests
    assert not replies, "Expected trust request was not made"


def test_existing_full_grant_is_read_only_and_preserves_exact_root(gateway):
    instance, replies, requests = gateway
    expected = state(True)
    replies.append({"entries": [expected]})
    assert instance.ensure_full_access(ROOT) == expected
    assert len(requests) == 1 and requests[0].method == "GET"
    assert requests[0].url.params["repoRoot"] == ROOT
    assert requests[0].url.query.decode() == "repoRoot=" + quote(ROOT, safe="")


def test_missing_record_creates_only_scoped_full_grant_and_reuse_never_posts(gateway):
    instance, replies, requests = gateway
    granted = state(True)
    replies.extend([{"entries": [state()]}, {"entries": [state(False, path=PATH + ".other", repoRoot="/other")]},
                    granted, {"entries": [granted]}])
    assert instance.ensure_full_access(ROOT) == granted
    assert instance.ensure_full_access(ROOT) == granted
    assert [request.method for request in requests] == ["GET", "GET", "POST", "GET"]
    assert not requests[1].url.query
    assert json.loads(requests[2].content) == {"repoRoot": ROOT, "allowFullAccess": True}


@pytest.mark.parametrize("record_root", [ROOT, None])
def test_existing_denial_including_legacy_path_is_never_overwritten(gateway, record_root):
    instance, replies, requests = gateway
    replies.extend([{"entries": [state()]}, {"entries": [state(repoRoot=record_root)]}])
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT)
    assert refused.value.code == "trust_full_access_required"
    assert refused.value.status_code == 403
    assert [request.method for request in requests] == ["GET", "GET"]


def test_grant_observed_in_actual_file_list_needs_no_write(gateway):
    instance, replies, requests = gateway
    granted = state(True, repoRoot=None)
    replies.extend([{"entries": [state()]}, {"entries": [granted]}])
    assert instance.ensure_full_access(ROOT) == granted
    assert [request.method for request in requests] == ["GET", "GET"]


@pytest.mark.parametrize("response", [
    {}, {"entries": [state(repoRoot="/different")]},
    {"entries": [state(True, accessDefault=None)]},
])
def test_unknown_scoped_state_never_grants_or_claims_success(gateway, response):
    instance, replies, requests = gateway
    replies.append(response)
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT)
    assert refused.value.code == "malformed_response"
    assert len(requests) == 1


@pytest.mark.parametrize("response", [{}, {"entries": None}, {"entries": [{"repoRoot": ROOT}]}])
def test_unknown_actual_file_list_does_not_mean_absence(gateway, response):
    instance, replies, requests = gateway
    replies.extend([{"entries": [state()]}, response])
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT)
    assert refused.value.code == "malformed_response"
    assert [request.method for request in requests] == ["GET", "GET"]


@pytest.mark.parametrize("response", [state(), state(True, path="/different/trust.yaml"), {}])
def test_post_requires_confirmed_root_path_and_full_access(gateway, response):
    instance, replies, requests = gateway
    replies.extend([{"entries": [state()]}, {"entries": []}, response])
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT)
    assert refused.value.code == "malformed_response"
    assert [request.method for request in requests] == ["GET", "GET", "POST"]


def test_source_default_grants_without_the_trust_list(gateway):
    instance, replies, requests = gateway
    granted = state(True, source="default")
    replies.extend([{"entries": [state(source="default")]}, granted])
    assert instance.ensure_full_access(ROOT) == granted
    assert [request.method for request in requests] == ["GET", "POST"]
    assert requests[0].url.params["repoRoot"] == ROOT
    assert not requests[1].url.query


def test_source_file_refusal_skips_the_trust_list(gateway):
    instance, replies, requests = gateway
    replies.append({"entries": [state(source="file")]})
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT)
    assert refused.value.code == "trust_full_access_required"
    assert refused.value.status_code == 403
    assert str(refused.value) == (
        "Full access is disabled for this scope; its existing choice was preserved. "
        "Lower this call with access=workspace_write or select Workspace write on the actor row."
    )
    assert [request.method for request in requests] == ["GET"]


@pytest.mark.parametrize("scoped", [state(), state(source="other")])
def test_absent_or_unknown_source_still_lists_before_grant(gateway, scoped):
    instance, replies, requests = gateway
    granted = state(True)
    replies.extend([{"entries": [scoped]}, {"entries": []}, granted])
    assert instance.ensure_full_access(ROOT) == granted
    assert [request.method for request in requests] == ["GET", "GET", "POST"]
    assert not requests[1].url.query


@pytest.mark.parametrize("source", ["file", "default"])
def test_full_grant_returns_on_the_scoped_read_when_source_is_named(gateway, source):
    instance, replies, requests = gateway
    expected = state(True, source=source)
    replies.append({"entries": [expected]})
    assert instance.ensure_full_access(ROOT) == expected
    assert [request.method for request in requests] == ["GET"]


def test_daemon_refusal_survives_without_a_retry_or_grant(gateway):
    instance, replies, requests = gateway
    replies.append(httpx.Response(403, json={
        "code": "trust_full_access_required", "message": "Denied by trust owner"}))
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT)
    assert refused.value.code == "trust_full_access_required"
    assert refused.value.status_code == 403
    assert len(requests) == 1


# --- a delegated run's own temporary scope (``temporary=True``): one scoped read, never a grant or a list ------------

@pytest.mark.parametrize("version", ["5.1.0", "6.4.0", "10.0.0"])
def test_a_temporary_scope_is_only_read_where_the_answer_names_its_source(gateway, version):
    instance, replies, requests = gateway
    instance._engine_version = version
    absent, granted = state(source="default"), state(True, source="file")
    replies.extend([{"entries": [absent]}, {"entries": [granted]}])
    assert instance.trust_source_named is True
    assert instance.ensure_full_access(ROOT, temporary=True) == absent  # the read as it is, never a pretend grant
    assert instance.ensure_full_access(ROOT, temporary=True) == granted  # an owner's written grant is kept as read
    assert [request.method for request in requests] == ["GET", "GET"]
    assert [request.url.params["repoRoot"] for request in requests] == [ROOT, ROOT]


def test_a_written_denial_on_a_temporary_scope_still_refuses_after_one_read(gateway):
    instance, replies, requests = gateway
    instance._engine_version = "5.1.0"
    replies.append({"entries": [state(source="file")]})
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT, temporary=True)
    assert (refused.value.code, refused.value.status_code) == ("trust_full_access_required", 403)
    assert [request.method for request in requests] == ["GET"]


@pytest.mark.parametrize("entry", [
    state(True, source="default"), state(), state(source="other"), state(source=""), state(True, source=None),
], ids=["default-but-allowed", "unnamed", "unknown", "empty", "null-but-allowed"])
def test_a_temporary_scope_without_a_consistent_source_grants_lists_and_writes_nothing(gateway, entry):
    instance, replies, requests = gateway
    instance._engine_version = "6.4.0"
    replies.append({"entries": [entry]})
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT, temporary=True)
    assert refused.value.code == "malformed_response"
    assert [request.method for request in requests] == ["GET"]


@pytest.mark.parametrize("reply", [
    {"entries": []}, {"entries": [state(source="default"), state(source="default")]}, {"rows": []},
    {"entries": [state(source="default", repoRoot="/other")]}, {"entries": [state(source="default", repoRoot=None)]},
    {"entries": [{"repoRoot": ROOT, "source": "default"}]},
], ids=["none", "two", "no-entries", "another-root", "no-root", "no-state"])
def test_a_temporary_scope_read_must_name_this_root_alone(gateway, reply):
    instance, replies, requests = gateway
    instance._engine_version = "6.4.0"
    replies.append(reply)
    with pytest.raises(ClaudexorUnavailable) as refused:
        instance.ensure_full_access(ROOT, temporary=True)
    assert refused.value.code == "malformed_response"
    assert [request.method for request in requests] == ["GET"]


@pytest.mark.parametrize("version", ["", "4.9.9", "5.0.9", "5.1.0-rc.1", "v5.1.0", "5.1", "garbage"])
def test_an_engine_that_may_not_name_its_source_keeps_the_grant(gateway, version):
    instance, replies, requests = gateway
    instance._engine_version = version
    granted = state(True)
    replies.extend([{"entries": [state()]}, {"entries": []}, granted])
    assert instance.trust_source_named is False
    assert instance.ensure_full_access(ROOT, temporary=True) == granted
    assert [request.method for request in requests] == ["GET", "GET", "POST"]
    assert json.loads(requests[2].content) == {"repoRoot": ROOT, "allowFullAccess": True}


def test_an_ordinary_scope_on_a_source_naming_engine_keeps_its_grant(gateway):
    instance, replies, requests = gateway
    instance._engine_version = "6.4.0"
    granted = state(True, source="file")
    replies.extend([{"entries": [state(source="default")]}, granted])
    assert instance.ensure_full_access(ROOT) == granted
    assert [request.method for request in requests] == ["GET", "POST"]
