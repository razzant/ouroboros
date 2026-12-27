"""``OUROBOROS_EXTRA_CA_BUNDLE``: the owner's extra CA rides every first-party client, additively.

Both directions are pinned: without the setting the clients are built exactly as
before (no ``verify`` at all), and with it a throwaway CA is trusted by the
no-proxy transport while certifi's anchors stay in the merged bundle.
"""
from __future__ import annotations

import http.server
import pathlib
import ssl
import sys
import threading
import types

import re

import httpx
import pytest

from ouroboros import net_transport
from tests._throwaway_ca import throwaway_ca, throwaway_crl
from tests._throwaway_ca import tls_server as tls_server  # pytest fixture


@pytest.fixture(autouse=True)
def _isolated_bundle(monkeypatch, tmp_path):
    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.delenv("OUROBOROS_EXTRA_CA_BUNDLE", raising=False)
    net_transport._merged_bundle_cache.clear()
    yield
    net_transport._merged_bundle_cache.clear()


def test_unset_setting_shares_default_ssl_context_and_leaves_requests_as_before(monkeypatch):
    import httpx

    assert net_transport.extra_ca_bundle() is None
    assert net_transport.requests_verify_kwargs() == {}
    default_ctx = net_transport.default_ssl_context()
    assert isinstance(default_ctx, ssl.SSLContext)
    assert net_transport.trust_ssl_context() is default_ctx
    assert net_transport.verify_kwargs() == {"verify": default_ctx}
    seen: list[dict] = []

    class _Transport:
        def __init__(self, **kwargs):
            seen.append(kwargs)

    monkeypatch.setattr(httpx, "HTTPTransport", _Transport)
    net_transport.remote_httpx_transport()
    net_transport.remote_httpx_transport(extra_ca=False)
    assert seen[0]["verify"] is default_ctx and "trust_env" not in seen[0]
    assert seen[1]["verify"] is default_ctx and "trust_env" not in seen[1]


def test_default_ssl_context_honors_and_rotates_with_ssl_cert_file_and_dir(monkeypatch, tmp_path):
    import os

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    base = net_transport.default_ssl_context()
    assert net_transport.default_ssl_context() is base

    first, _c1, _k1 = throwaway_ca(tmp_path / "ca1")
    second, _c2, _k2 = throwaway_ca(tmp_path / "ca2")
    env_ca = tmp_path / "env.pem"
    env_ca.write_bytes(first.read_bytes())
    monkeypatch.setenv("SSL_CERT_FILE", str(env_ca))
    ctx_file_1 = net_transport.default_ssl_context()
    assert ctx_file_1 is not base
    assert net_transport.default_ssl_context() is ctx_file_1
    assert ctx_file_1.cert_store_stats()["x509_ca"] == 1

    # Replace the file under the same path with a different certificate.
    staged = tmp_path / "staged.pem"
    staged.write_bytes(first.read_bytes() + second.read_bytes())
    os.replace(staged, env_ca)
    ctx_file_2 = net_transport.default_ssl_context()
    assert ctx_file_2 is not ctx_file_1
    assert ctx_file_2.cert_store_stats()["x509_ca"] == 2

    monkeypatch.delenv("SSL_CERT_FILE")
    assert net_transport.default_ssl_context() is base

    ca_dir = tmp_path / "capath"
    ca_dir.mkdir()
    monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir))
    ctx_dir_1 = net_transport.default_ssl_context()
    assert ctx_dir_1 is not base
    assert net_transport.default_ssl_context() is ctx_dir_1

    ca_dir_2 = tmp_path / "capath2"
    ca_dir_2.mkdir()
    monkeypatch.setenv("SSL_CERT_DIR", str(ca_dir_2))
    ctx_dir_2 = net_transport.default_ssl_context()
    assert ctx_dir_2 is not ctx_dir_1

    monkeypatch.delenv("SSL_CERT_DIR")
    assert net_transport.default_ssl_context() is base


def test_setting_merges_the_owner_file_over_certifi_and_rotates_with_its_content(monkeypatch, tmp_path):
    import certifi

    extra, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))

    merged = pathlib.Path(net_transport.extra_ca_bundle())
    assert merged.parent == tmp_path / "data" / "state" / "extra-ca-bundle"
    assert re.fullmatch(r"[0-9a-f]{12}\.pem", merged.name), merged.name
    body = merged.read_bytes()
    assert body.startswith(pathlib.Path(certifi.where()).read_bytes().rstrip(b"\n"))
    assert body.endswith(extra.read_bytes().rstrip(b"\n") + b"\n")
    assert net_transport.requests_verify_kwargs() == {"verify": str(merged)}
    context = net_transport.verify_kwargs()["verify"]
    assert isinstance(context, ssl.SSLContext)
    assert net_transport.trust_ssl_context() is context, "one context per merged bundle"

    stamp = merged.stat().st_mtime_ns
    net_transport._merged_bundle_cache.clear()
    assert net_transport.extra_ca_bundle() == str(merged)
    assert merged.stat().st_mtime_ns == stamp, "unchanged content must not be rewritten"

    second, _cert2, _key2 = throwaway_ca(tmp_path / "second")
    extra.write_bytes(second.read_bytes())
    rotated = pathlib.Path(net_transport.extra_ca_bundle())
    assert rotated != merged and rotated.read_bytes().endswith(second.read_bytes().rstrip(b"\n") + b"\n")
    assert merged.exists(), "a fresh sibling stays: a task still holding the earlier setting may use it"
    import os as _os
    import time as _time

    _os.utime(merged, (_time.time() - 2 * 86400, _time.time() - 2 * 86400))
    net_transport._merged_bundle_cache.clear()
    assert net_transport.extra_ca_bundle() == str(rotated)
    assert not merged.exists(), "a sibling older than a day is pruned"
    assert net_transport.trust_ssl_context() is not context, "a new owner file rotates the SSL context"
    assert net_transport.verify_kwargs()["verify"] is net_transport.trust_ssl_context()


def test_a_replacement_under_the_same_path_is_read_although_it_keeps_size_and_modification_time(monkeypatch, tmp_path):
    import os

    first, _cert, _key = throwaway_ca(tmp_path / "first")
    second, _cert2, _key2 = throwaway_ca(tmp_path / "second")
    owner = tmp_path / "owner.pem"
    owner.write_bytes(first.read_bytes() + second.read_bytes())
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(owner))
    before = net_transport.extra_ca_bundle()
    kept = owner.stat()
    staged = tmp_path / "staged.pem"  # the same certificates in the other order: the same size, other bytes
    staged.write_bytes(second.read_bytes() + first.read_bytes())
    os.utime(staged, ns=(kept.st_atime_ns, kept.st_mtime_ns))
    os.replace(staged, owner)
    assert (owner.stat().st_size, owner.stat().st_mtime_ns) == (kept.st_size, kept.st_mtime_ns)

    after = net_transport.extra_ca_bundle()  # the same process, its cache intact
    assert after != before
    assert pathlib.Path(after).read_bytes().endswith(second.read_bytes() + first.read_bytes())


def test_a_changed_file_identity_during_loading_is_refused_by_both_consumers(monkeypatch, tmp_path):
    owner, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(owner))
    original = net_transport._ca_file_identity(owner)
    for load in (net_transport.extra_ca_bundle, net_transport.extra_ca_context):
        observations = iter([original, (*original[:-1], original[-1] + 1)])
        with monkeypatch.context() as observed:
            observed.setattr(net_transport, "_ca_file_identity", lambda _path: next(observations))
            with pytest.raises(net_transport.ExtraCaBundleError, match="changed while it was read"):
                load()


@pytest.mark.parametrize("content", [None, b"not a certificate\n", b"-----BEGIN CERTIFICATE-----\nMIIBogus\n-----END CERTIFICATE-----\n"])
def test_an_unusable_file_is_a_loud_error_not_a_silent_fallback(monkeypatch, tmp_path, content):
    extra = tmp_path / "extra.pem"
    if content is not None:
        extra.write_bytes(content)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    with pytest.raises(net_transport.ExtraCaBundleError):
        net_transport.extra_ca_bundle()
    with pytest.raises(net_transport.ExtraCaBundleError):
        net_transport.remote_httpx_transport()


def test_a_revocation_list_without_a_certificate_is_refused_by_both_consumers(monkeypatch, tmp_path):
    crl = throwaway_crl(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(crl))
    for load in (net_transport.extra_ca_bundle, net_transport.extra_ca_context):
        with pytest.raises(net_transport.ExtraCaBundleError, match="holds no certificate to trust"):
            load()


def test_an_owner_root_already_in_httpx_trust_still_counts_as_a_certificate(monkeypatch, tmp_path):
    ca_pem, _, _ = throwaway_ca(tmp_path)
    mixed = tmp_path / "mixed.pem"
    owner_bytes = ca_pem.read_bytes() + throwaway_crl(tmp_path).read_bytes() + ca_pem.read_bytes()
    mixed.write_bytes(owner_bytes)
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_pem))
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(mixed))
    assert pathlib.Path(net_transport.extra_ca_bundle()).read_bytes().endswith(owner_bytes)
    checked = net_transport.extra_ca_context()
    assert checked.cert_store_stats()["x509"] == 1
    assert checked.verify_mode == ssl.CERT_REQUIRED and checked.check_hostname


@pytest.mark.parametrize("shape", ["der", "home", "body"])
def test_a_file_openssl_cannot_read_as_pem_is_typed_at_the_setting(monkeypatch, tmp_path, shape):
    ca_pem, _cert, _key = throwaway_ca(tmp_path / "ca")
    pem = ca_pem.read_bytes()
    extra = tmp_path / "extra.cer"
    lines = pem.split(b"\n")
    extra.write_bytes({"der": ssl.PEM_cert_to_DER_cert(pem.decode()),  # a binary certificate, not PEM text
                       "body": b"\n".join([lines[0], "Ж".encode() + lines[1], *lines[2:]]),  # a damaged body stays so
                       "home": b""}[shape])
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", "~synthetic-nobody-e22094a0/x.pem" if shape == "home" else str(extra))
    for read in (net_transport.extra_ca_bundle, net_transport.extra_ca_context):
        with pytest.raises(net_transport.ExtraCaBundleError) as refused:
            read()
        assert ("convert it to PEM" in str(refused.value)) is (shape == "der"), refused.value


def test_text_around_the_pem_blocks_is_read_as_openssl_reads_its_own_files(monkeypatch, tmp_path):
    ca_pem, _cert, _key = throwaway_ca(tmp_path / "ca")
    pem = ca_pem.read_bytes()
    extra = tmp_path / "extra.pem"
    extra.write_bytes(b"\xef\xbb\xbf# " + "Корневой сертификат".encode() + b"\n" + pem + "# конец\n".encode())
    reference = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    reference.load_verify_locations(cafile=str(extra))  # OpenSSL's own file reader accepts it
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    import certifi

    base = ssl.create_default_context(cafile=certifi.where()).cert_store_stats()["x509_ca"]  # httpx's own base here
    assert net_transport.extra_ca_context().cert_store_stats()["x509_ca"] == base + 1
    merged = pathlib.Path(net_transport.extra_ca_bundle())
    assert not merged.read_bytes().count(b"\xef\xbb\xbf") and pem in merged.read_bytes()
    assert net_transport.trust_ssl_context().cert_store_stats()["x509_ca"] == base + 1


def test_proxy_routed_installs_keep_sdk_defaults_unless_a_bundle_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: True)
    assert net_transport.keepalive_http_client() is None
    extra, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    openai = pytest.importorskip("openai")
    client = net_transport.keepalive_http_client()
    assert isinstance(client, openai.DefaultHttpxClient)
    client.close()


def test_gigachat_client_receives_the_bundle_only_when_configured(monkeypatch, tmp_path):
    from ouroboros.llm_gigachat import _GigaChatLaneMixin

    seen: list = []
    module = types.ModuleType("gigachat")

    class _GigaChat:
        def __init__(self, **kwargs):
            seen.append(kwargs)

    module.GigaChat = _GigaChat  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gigachat", module)
    target = {"api_key": "k", "scope": "GIGACHAT_API_PERS", "verify_ssl_certs": True}

    _GigaChatLaneMixin._new_gigachat_client(target)
    assert "ca_bundle_file" not in seen[-1]
    assert seen[-1]["ssl_context"] is net_transport.default_ssl_context()

    _GigaChatLaneMixin._new_gigachat_client({**target, "verify_ssl_certs": False})
    assert "ca_bundle_file" not in seen[-1] and "ssl_context" not in seen[-1]

    extra, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    _GigaChatLaneMixin._new_gigachat_client(target)
    assert seen[-1]["ca_bundle_file"] == net_transport.extra_ca_bundle()
    assert seen[-1]["verify_ssl_certs"] is True


def test_a_direct_transport_trusts_the_owner_ca_only_when_configured(monkeypatch, tls_server):
    import httpx

    url, ca_pem = tls_server
    with httpx.Client(transport=net_transport.remote_httpx_transport(), timeout=10) as client:
        with pytest.raises(httpx.ConnectError):
            client.get(url)

    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(ca_pem))
    net_transport._merged_bundle_cache.clear()
    with httpx.Client(transport=net_transport.remote_httpx_transport(), timeout=10) as client:
        assert client.get(url).text == "trusted"


def test_a_broken_bundle_stops_no_built_in_model_and_still_stops_an_own_server(monkeypatch):
    """Review r6 (М2): the built-in server is plain ``http`` on loopback, so its client takes no extra trust: with an
    unreadable ``OUROBOROS_EXTRA_CA_BUNDLE`` it is built and its request is answered. The person's own server keeps the
    bundle (it can be ``https``), so its client still raises the bundle's error, as before."""
    import json as _json

    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import _remote_http_client

    class Chat(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802 - stdlib callback name
            self.rfile.read(int(self.headers.get("content-length") or 0))
            body = _json.dumps({"id": "c1", "object": "chat.completion", "created": 1, "model": "local-model",
                                "choices": [{"index": 0, "finish_reason": "stop",
                                             "message": {"role": "assistant", "content": "answer"}}],
                                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Chat)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LOCAL_MODEL_PORT", str(server.server_address[1]))
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", "/nonexistent/broken-ca.pem")
    try:
        reply = LLMClient()._get_local_client().chat.completions.create(
            model="local-model", messages=[{"role": "user", "content": "hi"}], max_tokens=1)
        assert reply.choices[0].message.content == "answer"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    with pytest.raises(net_transport.ExtraCaBundleError):
        _remote_http_client({"provider": "openai-compatible", "base_url": "https://192.168.1.50:8443/v1",
                             "api_key": "k"})


def test_provider_test_names_the_trust_bundle_failure():
    """Provider Test must show the owner's trust-bundle error, not a generic request failure."""
    from ouroboros.llm_probe import controlled_probe_error

    result = controlled_probe_error(net_transport.ExtraCaBundleError("OUROBOROS_EXTRA_CA_BUNDLE holds no loadable PEM certificate: /x.pem"))
    assert result["ok"] is False
    assert "OUROBOROS_EXTRA_CA_BUNDLE" in result["error"]


def test_openrouter_ground_truth_verifies_against_the_owner_bundle(monkeypatch, tmp_path):
    """The supervisor's OpenRouter usage check is a provider call too: it must carry the trust context."""
    from supervisor.state import check_openrouter_ground_truth

    seen: dict = {}

    def fake_get(url, *, follow_redirects, verify=None, **_kwargs):
        assert follow_redirects is False
        seen["context"] = verify
        return httpx.Response(200, json={"data": {"usage": 1.5, "usage_daily": 0.5}},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    assert check_openrouter_ground_truth() == {"total_usd": 1.5, "daily_usd": 0.5}
    assert seen["context"] is net_transport.default_ssl_context()

    extra, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    assert check_openrouter_ground_truth() == {"total_usd": 1.5, "daily_usd": 0.5}
    assert seen["context"] is net_transport.trust_ssl_context()
