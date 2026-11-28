"""Benchmark metering and judge URL policy, with only synthetic credentials and replies."""

import io
import json
import urllib.error
import urllib.request
from email.message import Message
from urllib.response import addinfourl

import pytest

from devtools.benchmarks.common import manifests
from devtools.benchmarks.cowork_bench import campaign
from devtools.benchmarks.gaia import audit_leakage
from devtools.benchmarks.terminal_bench import harbor_installed_agent
from ouroboros import openrouter_attribution as endpoint


def test_custom_builtin_key_never_reaches_a_public_benchmark_meter(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(endpoint, "OPENROUTER_BASE_URL", "https://gateway.invalid/custom/v1")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(manifests, "open_without_redirects", lambda *_a, **_k: pytest.fail("public HTTP send"))
    monkeypatch.setattr(campaign.subprocess, "Popen", lambda *_a, **_k: pytest.fail("meter worker started"))
    key = "synthetic-gateway-key"
    for read in (manifests.openrouter_key_remaining, manifests.openrouter_account_credits, campaign.key_usage):
        with pytest.raises(manifests.OpenRouterBillingUnavailable, match="built-in endpoint is not public"):
            read(key)
    adapter = harbor_installed_agent.OuroborosTerminalBenchAgent(logs_dir=tmp_path, openrouter_min_credit_usd=1)
    adapter._openrouter_credit_preflight({"OPENROUTER_API_KEY": key})
    assert key not in caplog.text
    assert "public billing check skipped" in caplog.text
    assert json.loads((tmp_path / "openrouter-credit-preflight.json").read_text(encoding="utf-8")) == {
        "ok": False, "error": "OpenRouterBillingUnavailable", "warning": "non-blocking",
    }


@pytest.mark.parametrize("wire", [manifests.open_without_redirects, campaign._read_usage_http])
def test_benchmark_meters_refuse_redirect_before_another_request(monkeypatch, wire):
    attempts = []
    build = urllib.request.build_opener
    origin = "http://meter.invalid/v1/key"

    class SyntheticPeer(urllib.request.HTTPHandler):
        def http_open(self, request):
            attempts.append(request.full_url)
            headers = Message()
            headers["Location"] = "http://other.invalid/"
            response = addinfourl(io.BytesIO(b""), headers, request.full_url, 307)
            response.msg = "Temporary Redirect"
            return response

    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *handlers: build(urllib.request.ProxyHandler({}), SyntheticPeer(), *handlers))
    with pytest.raises(urllib.error.HTTPError) as exc:
        if wire is campaign._read_usage_http:
            wire("synthetic-key", origin, timeout=1)
        else:
            wire(urllib.request.Request(origin, headers={"Authorization": "Bearer synthetic-key"}), timeout=1)
    assert exc.value.code == 307
    assert attempts == [origin]


@pytest.mark.parametrize("is_public", [True, False])
def test_optional_gaia_judge_uses_builtin_endpoint_and_origin_headers(monkeypatch, is_public):
    base = endpoint.PUBLIC_OPENROUTER_BASE_URL if is_public else "https://gateway.invalid/custom/v1"
    monkeypatch.setattr(endpoint, "OPENROUTER_BASE_URL", base)
    sent = []

    def response(request, *, timeout):
        sent.append(request)
        assert timeout == 90
        message = {"content": '{"verdict":"clean","rationale":"fixture"}'}
        return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.setattr(audit_leakage, "open_without_redirects", response)
    assert audit_leakage._judge("synthetic", "answer", [], "test/model", "synthetic-key")["verdict"] == "clean"
    [request] = sent
    assert request.full_url == base + "/chat/completions"
    assert request.get_header("Authorization") == "Bearer synthetic-key"
    assert request.get_header("Http-referer") == (endpoint.OPENROUTER_APP_URL if is_public else None)
