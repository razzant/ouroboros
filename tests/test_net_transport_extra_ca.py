"""``OUROBOROS_EXTRA_CA_BUNDLE``: the owner's extra CA rides every first-party client, additively.

Both directions are pinned: without the setting first-party httpx/GigaChat
clients share one process-wide default ``ssl.SSLContext`` (honoring
``SSL_CERT_FILE``/``SSL_CERT_DIR``, else certifi) while ``requests`` keeps its
own default, and with the setting a throwaway CA is trusted by the no-proxy
transport while certifi's anchors stay in the merged bundle.
"""
from __future__ import annotations

import http.server
import os
import pathlib
import re
import ssl
import subprocess
import sys
import threading
import types
from unittest.mock import patch

import httpx
import pytest

from ouroboros import net_tls, net_transport
from tests._proxies import behind_a_proxy
from tests._throwaway_ca import throwaway_ca, throwaway_crl
from tests._throwaway_ca import tls_server as tls_server  # pytest fixture

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_bundle(monkeypatch, tmp_path):
    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    gigachat = [key for key in os.environ if key.upper().startswith("GIGACHAT_")]  # the library reads any letter case
    for name in ("OUROBOROS_EXTRA_CA_BUNDLE", "SSL_CERT_FILE", "SSL_CERT_DIR", *gigachat):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(net_tls, "_ssl_context_cache", {})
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


@pytest.fixture
def alpn_writes(monkeypatch):
    """The lists of protocols written into a given TLS context from here on."""
    seen: list = []
    write = ssl.SSLContext.set_alpn_protocols

    def recorded(context, protocols):
        seen.append((context, list(protocols)))
        write(context, protocols)

    monkeypatch.setattr(ssl.SSLContext, "set_alpn_protocols", recorded)
    return lambda context: [protocols for written, protocols in seen if written is context]


@pytest.mark.parametrize("roots", ["certifi", "SSL_CERT_FILE", "SSL_CERT_DIR", "OUROBOROS_EXTRA_CA_BUNDLE"])
def test_a_context_handed_out_takes_no_other_protocols(monkeypatch, tmp_path, alpn_writes, roots):
    ca_pem, _cert, _key = throwaway_ca(tmp_path / "ca")
    if roots != "certifi":
        monkeypatch.setenv(roots, str(ca_pem.parent if roots == "SSL_CERT_DIR" else ca_pem))
    context = net_transport.trust_ssl_context()
    context.set_alpn_protocols(["http/1.1"])
    with pytest.raises(ValueError, match="h2"):
        context.set_alpn_protocols(["http/1.1", "h2"])
    assert alpn_writes(context) == [["http/1.1"]]
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname


def test_connections_of_several_clients_write_nothing_into_the_context_they_share(monkeypatch, tls_server, alpn_writes):
    """httpcore names its protocols on the context before each connection, a write that OpenSSL cannot take while
    another thread's handshake reads them (python/cpython#141012)."""
    url, ca_pem = tls_server
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(ca_pem))
    for _ in range(2):
        with httpx.Client(transport=net_transport.remote_httpx_transport(), timeout=10) as client:
            assert client.get(url).text == "trusted"
    assert alpn_writes(net_transport.trust_ssl_context()) == [["http/1.1"]]


def test_default_ssl_context_honors_and_rotates_with_ssl_cert_file_and_dir(monkeypatch, tmp_path):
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
    ctx_dir_2 = net_transport.default_ssl_context()
    assert ctx_dir_1 is not base
    assert ctx_dir_2 is not ctx_dir_1  # uncached so in-place PEM/symlink rotation takes effect
    assert not {ctx_dir_1, ctx_dir_2} & set(net_tls._ssl_context_cache.values())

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


def test_proxy_routed_installs_keep_the_proxy_and_share_the_trust_context(monkeypatch, tmp_path):
    for name in ("NO_PROXY", "no_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    openai = pytest.importorskip("openai")
    default_client = net_transport.keepalive_http_client()
    assert isinstance(default_client, openai.DefaultHttpxClient)
    try:
        tr = default_client._transport_for_url(httpx.URL("https://example.com"))
        assert type(tr._pool).__name__ == "HTTPProxy"
        assert tr._pool._ssl_context is net_transport.default_ssl_context()
    finally:
        default_client.close()

    extra, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    client = net_transport.keepalive_http_client()
    assert isinstance(client, openai.DefaultHttpxClient)
    try:
        tr = client._transport_for_url(httpx.URL("https://example.com"))
        assert type(tr._pool).__name__ == "HTTPProxy"
        assert tr._pool._ssl_context is net_transport.trust_ssl_context()
    finally:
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

    # mTLS (GIGACHAT_CERT_FILE) and SDK CA override (GIGACHAT_CA_BUNDLE_FILE) must NOT receive
    # the process-shared SSLContext: httpx mutates a passed SSLContext via load_cert_chain().
    with monkeypatch.context() as mp:
        mp.setenv("GIGACHAT_CERT_FILE", str(tmp_path / "client.pem"))
        _GigaChatLaneMixin._new_gigachat_client(target)
        assert "ssl_context" not in seen[-1]
    with monkeypatch.context() as mp:
        mp.setenv("SSL_CERT_FILE", str(tmp_path / "nonexistent-ca.pem"))
        mp.setenv("GIGACHAT_CA_BUNDLE_FILE", str(tmp_path / "sdk-ca.pem"))
        _GigaChatLaneMixin._new_gigachat_client(target)
        assert "ssl_context" not in seen[-1]

    extra, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    _GigaChatLaneMixin._new_gigachat_client(target)
    assert seen[-1]["ssl_context"] is net_transport.trust_ssl_context() is not net_transport.default_ssl_context()
    assert "ca_bundle_file" not in seen[-1]  # the library would take it instead of the context
    assert seen[-1]["verify_ssl_certs"] is True

    # Without a shared context the owner's file still outranks what the library reads itself.
    _GigaChatLaneMixin._new_gigachat_client({**target, "verify_ssl_certs": False})
    unverified = seen[-1]
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(tmp_path / "sdk-ca.pem"))
    _GigaChatLaneMixin._new_gigachat_client(target)
    for given in (unverified, seen[-1]):
        assert given["ca_bundle_file"] == net_transport.extra_ca_bundle() and "ssl_context" not in given


@pytest.mark.parametrize("source", ["certifi", "SSL_CERT_FILE", "OUROBOROS_EXTRA_CA_BUNDLE", "GigaChat_CA_Bundle_File"])
def test_gigachat_replaces_both_clients_when_a_root_file_is_replaced(monkeypatch, tmp_path, source):
    import certifi

    pytest.importorskip("gigachat")
    from ouroboros.llm import LLMClient

    first, _, _ = throwaway_ca(tmp_path / "first")
    second, _, _ = throwaway_ca(tmp_path / "second")
    if source == "certifi":
        monkeypatch.setattr(certifi, "where", lambda: str(first))
    else:
        monkeypatch.setenv(source, str(first))
    client = LLMClient()
    target = {"api_key": "Y3JlZGVudGlhbHM="}

    def current():
        with patch.object(net_transport, "extra_ca_bundle", wraps=net_transport.extra_ca_bundle) as resolve:
            sdk = client._get_gigachat_client(target)
            resolve.assert_called_once_with()
        contexts = [http._transport._pool._ssl_context for http in (sdk._client, sdk._auth_client)]
        if source == "GigaChat_CA_Bundle_File":
            expected = ssl.create_default_context(cafile=str(first)).get_ca_certs(binary_form=True)
            assert all(ctx.get_ca_certs(binary_form=True) == expected for ctx in contexts)
        else:
            assert all(ctx is net_transport.trust_ssl_context() for ctx in contexts)
        assert len(client._gigachat_clients) == 1
        return sdk

    with current() as old:
        assert current() is old
        before = old._client._transport._pool._ssl_context.get_ca_certs(binary_form=True)
        os.replace(second, first)
        with current() as new:
            assert new is not old and current() is new
            assert before != new._client._transport._pool._ssl_context.get_ca_certs(binary_form=True)
            assert not old._client.is_closed  # an earlier sender can still be using it


@pytest.mark.parametrize("name", ["gigachat_cert_file", "GIGACHAT_KEY_FILE"])
def test_gigachat_notices_replacement_of_a_client_identity_file(monkeypatch, tmp_path, name):
    from ouroboros.llm import LLMClient

    path = tmp_path / "identity.pem"
    path.touch()
    monkeypatch.setenv(name, str(path))
    client = LLMClient()
    monkeypatch.setattr(client, "_new_gigachat_client", lambda *args, **kwargs: object())
    target = {"api_key": "key"}
    old = client._get_gigachat_client(target)
    assert client._get_gigachat_client(target) is old
    replacement = tmp_path / "next.pem"
    replacement.touch()
    replacement.replace(path)
    assert client._get_gigachat_client(target) is not old


def test_gigachat_keeps_a_mismatched_sdk_tls_build_out_of_the_cache(monkeypatch, tmp_path):
    pytest.importorskip("gigachat")
    import shutil
    from ouroboros import llm_gigachat
    from ouroboros.llm import LLMClient

    ca_a, _, _ = throwaway_ca(tmp_path / "a")
    ca_b, _, _ = throwaway_ca(tmp_path / "b")
    active = tmp_path / "ca.pem"
    staged = tmp_path / "staged.pem"
    shutil.copyfile(ca_a, active)
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(active))

    client = LLMClient()
    bind = llm_gigachat._bind_library_requests

    def swap_during_bind(sdk):
        shutil.copyfile(ca_b, staged)
        staged.replace(active)  # httpx loads B into both TLS contexts while trust recorded A
        return bind(sdk)

    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", swap_during_bind)
    target = {"api_key": "Y3JlZGVudGlhbHM="}
    mismatched = client._get_gigachat_client(target)
    assert client._gigachat_clients == {}

    shutil.copyfile(ca_a, staged)
    staged.replace(active)
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    fresh = client._get_gigachat_client(target)
    assert fresh is not mismatched
    assert client._get_gigachat_client(target) is fresh
    expected_a = ssl.create_default_context(cafile=str(ca_a)).get_ca_certs(binary_form=True)
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (fresh._client, fresh._auth_client)
    )


def test_gigachat_keeps_a_rolled_back_symlink_build_out_of_the_cache(monkeypatch, tmp_path):
    pytest.importorskip("gigachat")
    import shutil
    from ouroboros import llm_gigachat
    from ouroboros.llm import LLMClient

    ca_a, _, _ = throwaway_ca(tmp_path / "a")
    ca_b, _, _ = throwaway_ca(tmp_path / "b")
    rel_a = tmp_path / "rel_a"
    rel_b = tmp_path / "rel_b"
    rel_a.mkdir()
    rel_b.mkdir()
    target_a = rel_a / "ca.pem"
    target_b = rel_b / "ca.pem"
    shutil.copyfile(ca_a, target_a)
    shutil.copyfile(ca_b, target_b)

    current_dir = tmp_path / "current"
    try:
        current_dir.symlink_to(rel_a, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create a symbolic link")

    expected_a = ssl.create_default_context(cafile=str(ca_a)).get_ca_certs(binary_form=True)
    expected_b = ssl.create_default_context(cafile=str(ca_b)).get_ca_certs(binary_form=True)
    target = {"api_key": "Y3JlZGVudGlhbHM="}
    bind = llm_gigachat._bind_library_requests

    # 1. Parent directory symlink switches A -> B -> A during binding: explicit resolved paths keep A out of B.
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(current_dir / "ca.pem"))
    client = LLMClient()

    def flip_parent_dir_during_bind(sdk):
        current_dir.unlink()
        current_dir.symlink_to(rel_b, target_is_directory=True)
        bound = bind(sdk)
        current_dir.unlink()
        current_dir.symlink_to(rel_a, target_is_directory=True)
        return bound

    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", flip_parent_dir_during_bind)
    first = client._get_gigachat_client(target)
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    for _ in range(3):
        reused = client._get_gigachat_client(target)
        assert reused is first
        assert all(
            http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
            for http in (reused._client, reused._auth_client)
        )
    current_dir.unlink()
    current_dir.symlink_to(rel_b, target_is_directory=True)
    switched = client._get_gigachat_client(target)
    assert switched is not first
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (switched._client, switched._auth_client)
    )

    # 2. Target moved aside, link repointed to preserved A, and B placed at original resolved path:
    #    trust[1] via link still sees A, so only the post-bind resolved-path check catches B.
    link = tmp_path / "ca-link.pem"
    link.symlink_to(target_a)
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(link))
    client2 = LLMClient()
    preserved_a = tmp_path / "preserved-a.pem"
    staged = tmp_path / "staged-target.pem"

    def move_aside_and_reuse_resolved_name(sdk):
        target_a.rename(preserved_a)
        link.unlink()
        link.symlink_to(preserved_a)
        shutil.copyfile(ca_b, staged)
        staged.replace(target_a)
        return bind(sdk)

    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", move_aside_and_reuse_resolved_name)
    mismatched = client2._get_gigachat_client(target)
    assert client2._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (mismatched._client, mismatched._auth_client)
    )

    link.unlink()
    link.symlink_to(target_a)
    preserved_a.replace(target_a)
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    fresh = client2._get_gigachat_client(target)
    assert fresh is not mismatched and client2._get_gigachat_client(target) is fresh
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (fresh._client, fresh._auth_client)
    )

    # 3. Parent symlink switches between trust snapshot and realpath, then rolls back during binding.
    current_dir.unlink()
    current_dir.symlink_to(rel_a, target_is_directory=True)
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(current_dir / "ca.pem"))
    client3 = LLMClient()
    real_realpath = llm_gigachat.os.path.realpath

    def flip_before_realpath(path):
        if str(path) == str(current_dir / "ca.pem"):
            current_dir.unlink()
            current_dir.symlink_to(rel_b, target_is_directory=True)
        return real_realpath(path)

    def rollback_during_bind(sdk):
        bound = bind(sdk)
        current_dir.unlink()
        current_dir.symlink_to(rel_a, target_is_directory=True)
        return bound

    monkeypatch.setattr(llm_gigachat.os.path, "realpath", flip_before_realpath)
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", rollback_during_bind)
    rolled_back = client3._get_gigachat_client(target)
    assert client3._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (rolled_back._client, rolled_back._auth_client)
    )

    monkeypatch.setattr(llm_gigachat.os.path, "realpath", real_realpath)
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    clean_after = client3._get_gigachat_client(target)
    assert clean_after is not rolled_back and client3._get_gigachat_client(target) is clean_after
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (clean_after._client, clean_after._auth_client)
    )

    # 5. mTLS (GIGACHAT_CERT_FILE without GIGACHAT_CA_BUNDLE_FILE) + SSL_CERT_FILE parent symlink A -> B -> A.
    monkeypatch.delenv("GIGACHAT_CA_BUNDLE_FILE")
    _, cert_pem, key_pem = throwaway_ca(tmp_path / "mtls")
    monkeypatch.setenv("GIGACHAT_CERT_FILE", str(cert_pem))
    monkeypatch.setenv("GIGACHAT_KEY_FILE", str(key_pem))
    current_dir.unlink()
    current_dir.symlink_to(rel_a, target_is_directory=True)
    monkeypatch.setenv("SSL_CERT_FILE", str(current_dir / "ca.pem"))
    client5 = LLMClient()
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", flip_parent_dir_during_bind)
    mtls_swapped = client5._get_gigachat_client(target)
    assert client5._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (mtls_swapped._client, mtls_swapped._auth_client)
    )
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    mtls_clean = client5._get_gigachat_client(target)
    assert mtls_clean is not mtls_swapped and client5._get_gigachat_client(target) is mtls_clean
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (mtls_clean._client, mtls_clean._auth_client)
    )

    # 6. Shared default_ssl_context() keeps A out of B across parent symlink A -> B -> A during construction.
    monkeypatch.delenv("GIGACHAT_CERT_FILE")
    monkeypatch.delenv("GIGACHAT_KEY_FILE")
    net_tls._ssl_context_cache.clear()
    current_dir.unlink()
    current_dir.symlink_to(rel_a, target_is_directory=True)
    orig_verify = net_tls._verifying_context

    def flip_during_verifying(**roots):
        current_dir.unlink()
        current_dir.symlink_to(rel_b, target_is_directory=True)
        ctx = orig_verify(**roots)
        current_dir.unlink()
        current_dir.symlink_to(rel_a, target_is_directory=True)
        return ctx

    monkeypatch.setattr(net_tls, "_verifying_context", flip_during_verifying)
    shared_first = net_tls.default_ssl_context()
    monkeypatch.setattr(net_tls, "_verifying_context", orig_verify)
    assert net_tls.default_ssl_context() is shared_first
    assert shared_first.get_ca_certs(binary_form=True) == expected_a
    current_dir.unlink()
    current_dir.symlink_to(rel_b, target_is_directory=True)
    assert net_tls.default_ssl_context().get_ca_certs(binary_form=True) == expected_b

    # 7. holder/link/../../ca.pem traversal (os.path.abspath collapses before reading link) under mTLS SSL_CERT_FILE.
    # Windows resolves '..' lexically before dereferencing directory symlinks (cf. test_panic_input_durability.py).
    if os.name != "nt":
        tree_a = tmp_path / "tree_a"
        tree_b = tmp_path / "tree_b"
        (tree_a / "deep" / "leaf").mkdir(parents=True)
        (tree_b / "deep" / "leaf").mkdir(parents=True)
        shutil.copyfile(ca_a, tree_a / "ca.pem")
        shutil.copyfile(ca_b, tree_b / "ca.pem")
        holder = tmp_path / "holder"
        holder.mkdir()
        holder_link = holder / "link"
        holder_link.symlink_to(tree_a / "deep" / "leaf", target_is_directory=True)
        dotdot_ca = str(holder_link) + "/../../ca.pem"
        monkeypatch.setenv("GIGACHAT_CERT_FILE", str(cert_pem))
        monkeypatch.setenv("GIGACHAT_KEY_FILE", str(key_pem))
        monkeypatch.setenv("SSL_CERT_FILE", dotdot_ca)
        client7 = LLMClient()

        def flip_dotdot_during_bind(sdk):
            holder_link.unlink()
            holder_link.symlink_to(tree_b / "deep" / "leaf", target_is_directory=True)
            bound = bind(sdk)
            holder_link.unlink()
            holder_link.symlink_to(tree_a / "deep" / "leaf", target_is_directory=True)
            return bound

        monkeypatch.setattr(llm_gigachat, "_bind_library_requests", flip_dotdot_during_bind)
        dotdot_swapped = client7._get_gigachat_client(target)
        assert client7._gigachat_clients == {}
        assert all(
            http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
            for http in (dotdot_swapped._client, dotdot_swapped._auth_client)
        )
        monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
        dotdot_clean = client7._get_gigachat_client(target)
        assert dotdot_clean is not dotdot_swapped and client7._get_gigachat_client(target) is dotdot_clean
        assert all(
            http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
            for http in (dotdot_clean._client, dotdot_clean._auth_client)
        )

    # 8. Intermediate symlink indirection (fixed outer link -> current_dir/ca.pem, current_dir A -> B -> A).
    current_dir.unlink()
    current_dir.symlink_to(rel_a, target_is_directory=True)
    ind_link = tmp_path / "ind_link.pem"
    ind_link.symlink_to(current_dir / "ca.pem")
    monkeypatch.setenv("GIGACHAT_CERT_FILE", str(cert_pem))
    monkeypatch.setenv("GIGACHAT_KEY_FILE", str(key_pem))
    monkeypatch.setenv("SSL_CERT_FILE", str(ind_link))
    client8 = LLMClient()
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", flip_parent_dir_during_bind)
    ind_swapped = client8._get_gigachat_client(target)
    assert client8._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (ind_swapped._client, ind_swapped._auth_client)
    )
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    ind_clean = client8._get_gigachat_client(target)
    assert ind_clean is not ind_swapped and client8._get_gigachat_client(target) is ind_clean
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (ind_clean._client, ind_clean._auth_client)
    )


@pytest.mark.skipif(os.name == "nt", reason="NTFS st_ctime_ns is creation time and directory rename-restore preserves dir metadata")
def test_gigachat_and_shared_tls_reject_rolled_back_directory_renames(monkeypatch, tmp_path):
    pytest.importorskip("gigachat")
    import shutil
    from ouroboros import llm_gigachat
    from ouroboros.llm import LLMClient

    ca_a, _, _ = throwaway_ca(tmp_path / "a")
    ca_b, _, _ = throwaway_ca(tmp_path / "b")
    expected_a = ssl.create_default_context(cafile=str(ca_a)).get_ca_certs(binary_form=True)
    expected_b = ssl.create_default_context(cafile=str(ca_b)).get_ca_certs(binary_form=True)
    target = {"api_key": "Y3JlZGVudGlhbHM="}
    bind = llm_gigachat._bind_library_requests

    # 4. Containing directory renamed aside -> replaced with B -> restored during binding (A keeps inode).
    live_dir = tmp_path / "live_dir"
    live_dir.mkdir()
    aside_dir = tmp_path / "aside_dir"
    live_ca = live_dir / "ca.pem"
    shutil.copyfile(ca_a, live_ca)
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(live_ca))
    client4 = LLMClient()

    def rename_parent_dir_and_restore(sdk):
        live_dir.rename(aside_dir)
        live_dir.mkdir()
        shutil.copyfile(ca_b, live_ca)
        bound = bind(sdk)
        shutil.rmtree(live_dir)
        aside_dir.rename(live_dir)
        return bound

    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", rename_parent_dir_and_restore)
    dir_swapped = client4._get_gigachat_client(target)
    assert client4._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (dir_swapped._client, dir_swapped._auth_client)
    )
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    dir_clean = client4._get_gigachat_client(target)
    assert dir_clean is not dir_swapped and client4._get_gigachat_client(target) is dir_clean
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (dir_clean._client, dir_clean._auth_client)
    )

    # 9. Ancestor release directory swap (release_root/tls/ca.pem; inner tls/ keeps its own identity).
    release_root = tmp_path / "release_root"
    release_aside = tmp_path / "release_aside"
    (release_root / "tls").mkdir(parents=True)
    shutil.copyfile(ca_a, release_root / "tls" / "ca.pem")
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(release_root / "tls" / "ca.pem"))
    client9 = LLMClient()

    def swap_ancestor_dir_and_restore(sdk):
        release_root.rename(release_aside)
        (release_root / "tls").mkdir(parents=True)
        shutil.copyfile(ca_b, release_root / "tls" / "ca.pem")
        bound = bind(sdk)
        shutil.rmtree(release_root)
        release_aside.rename(release_root)
        return bound

    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", swap_ancestor_dir_and_restore)
    anc_swapped = client9._get_gigachat_client(target)
    assert client9._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (anc_swapped._client, anc_swapped._auth_client)
    )
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind)
    anc_clean = client9._get_gigachat_client(target)
    assert anc_clean is not anc_swapped and client9._get_gigachat_client(target) is anc_clean
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (anc_clean._client, anc_clean._auth_client)
    )

    # 10. Shared default_ssl_context uncacheable load propagates to LLMClient._get_gigachat_client (not sdk).
    monkeypatch.delenv("GIGACHAT_CA_BUNDLE_FILE")
    net_tls._ssl_context_cache.clear()
    monkeypatch.setenv("SSL_CERT_FILE", str(live_ca))
    client10 = LLMClient()
    orig_verify = net_tls._verifying_context

    def flip_live_during_verifying(**roots):
        live_dir.rename(aside_dir)
        live_dir.mkdir()
        shutil.copyfile(ca_b, live_ca)
        ctx = orig_verify(**roots)
        shutil.rmtree(live_dir)
        aside_dir.rename(live_dir)
        return ctx

    monkeypatch.setattr(net_tls, "_verifying_context", flip_live_during_verifying)
    prop_swapped = client10._get_gigachat_client(target)
    monkeypatch.setattr(net_tls, "_verifying_context", orig_verify)
    assert net_tls._ssl_context_cache == {}
    assert client10._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (prop_swapped._client, prop_swapped._auth_client)
    )
    prop_clean = client10._get_gigachat_client(target)
    assert prop_clean is not prop_swapped and client10._get_gigachat_client(target) is prop_clean
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (prop_clean._client, prop_clean._auth_client)
    )


def test_unconfirmed_missing_roots_and_uncacheable_shared_tls_never_cache(monkeypatch, tmp_path):
    pytest.importorskip("gigachat")
    import shutil
    from ouroboros import llm_gigachat
    from ouroboros.llm import LLMClient

    ca_a, _, _ = throwaway_ca(tmp_path / "a")
    ca_b, _, _ = throwaway_ca(tmp_path / "b")
    expected_a = ssl.create_default_context(cafile=str(ca_a)).get_ca_certs(binary_form=True)
    expected_b = ssl.create_default_context(cafile=str(ca_b)).get_ca_certs(binary_form=True)
    target = {"api_key": "Y3JlZGVudGlhbHM="}

    # 1. File replacement during shared default_ssl_context load propagates without symlinks.
    net_tls._ssl_context_cache.clear()
    live_ca = tmp_path / "live_ca.pem"
    staged = tmp_path / "staged_ca.pem"
    shutil.copyfile(ca_a, live_ca)
    monkeypatch.setenv("SSL_CERT_FILE", str(live_ca))
    client = LLMClient()
    orig_verify = net_tls._verifying_context

    def replace_file_during_verifying(**roots):
        shutil.copyfile(ca_b, staged)
        staged.replace(live_ca)
        ctx = orig_verify(**roots)
        shutil.copyfile(ca_a, staged)
        staged.replace(live_ca)
        return ctx

    monkeypatch.setattr(net_tls, "_verifying_context", replace_file_during_verifying)
    swapped = client._get_gigachat_client(target)
    monkeypatch.setattr(net_tls, "_verifying_context", orig_verify)
    assert net_tls._ssl_context_cache == {}
    assert client._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (swapped._client, swapped._auth_client)
    )
    clean = client._get_gigachat_client(target)
    assert clean is not swapped and client._get_gigachat_client(target) is clean
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_a
        for http in (clean._client, clean._auth_client)
    )

    # 2. Missing SSL_CERT_FILE at trust snapshot (stat=None) appearing during build never caches under None.
    net_tls._ssl_context_cache.clear()
    appearing = tmp_path / "appearing.pem"
    monkeypatch.setenv("SSL_CERT_FILE", str(appearing))

    def appear_and_vanish_during_verifying(**roots):
        shutil.copyfile(ca_b, appearing)
        try:
            return orig_verify(**roots)
        finally:
            appearing.unlink()

    monkeypatch.setattr(net_tls, "_verifying_context", appear_and_vanish_during_verifying)
    shared_tmp = net_tls.default_ssl_context()
    assert shared_tmp.get_ca_certs(binary_form=True) == expected_b
    assert net_tls._ssl_context_cache == {}
    monkeypatch.setattr(net_tls, "_verifying_context", orig_verify)

    # 3. Same unconfirmed stat=None guard when GigaChat uses mTLS with missing SSL_CERT_FILE appearing mid-build.
    _, cert_pem, key_pem = throwaway_ca(tmp_path / "mtls_none")
    monkeypatch.setenv("GIGACHAT_CERT_FILE", str(cert_pem))
    monkeypatch.setenv("GIGACHAT_KEY_FILE", str(key_pem))
    client2 = LLMClient()
    orig_new = client2._new_gigachat_client
    orig_bind = llm_gigachat._bind_library_requests

    def appear_in_new_client(*args, **kwargs):
        shutil.copyfile(ca_b, appearing)
        return orig_new(*args, **kwargs)

    def bind_then_vanish(built):
        try:
            return orig_bind(built)
        finally:
            appearing.unlink(missing_ok=True)

    monkeypatch.setattr(client2, "_new_gigachat_client", appear_in_new_client)
    monkeypatch.setattr(llm_gigachat, "_bind_library_requests", bind_then_vanish)
    mtls_tmp = client2._get_gigachat_client(target)
    assert client2._gigachat_clients == {}
    assert all(
        http._transport._pool._ssl_context.get_ca_certs(binary_form=True) == expected_b
        for http in (mtls_tmp._client, mtls_tmp._auth_client)
    )


def test_gigachat_private_http_contexts_freeze_http11_alpn_and_honor_edge_env(monkeypatch, tmp_path, tls_server, alpn_writes):
    pytest.importorskip("gigachat")
    import select
    import shutil
    import socket
    from ouroboros import llm_gigachat
    from ouroboros.llm import LLMClient

    url, ca_pem = tls_server
    behind_a_proxy(monkeypatch, schemes=(), exceptions="127.0.0.1")
    # 1. Private SSL contexts freeze HTTP/1.1 ALPN once at construction (zero writes across connections).
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(ca_pem))
    client = LLMClient()
    sdk = client._get_gigachat_client({"api_key": "Y3JlZGVudGlhbHM="})
    for http_client in (sdk._client, sdk._auth_client):
        ctx = http_client._transport._pool._ssl_context
        assert alpn_writes(ctx) == [["http/1.1"]]
        for _ in range(2):
            assert http_client.get(url, headers={"Connection": "close"}).text == "trusted"
        assert alpn_writes(ctx) == [["http/1.1"]]

    # 1b. Proxied private SSL contexts on _mounts freeze HTTP/1.1 ALPN once at construction too.
    class _ConnectProxy(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_CONNECT(self):  # noqa: N802 - stdlib callback name
            self.close_connection = True
            host, port = self.path.rsplit(":", 1)
            upstream = socket.create_connection((host, int(port)), timeout=5)
            self.send_response(200, "Connection Established")
            self.end_headers()
            socks = [self.connection, upstream]
            try:
                while socks:
                    readable, _, _ = select.select(socks, [], [], 5)
                    if not readable:
                        break
                    for src in readable:
                        dst = upstream if src is self.connection else self.connection
                        try:
                            data = src.recv(65536)
                        except OSError:
                            return
                        if not data:
                            return
                        try:
                            dst.sendall(data)
                        except OSError:
                            return
            finally:
                upstream.close()

        def log_message(self, *_args):
            return

    proxy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ConnectProxy)
    proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    proxy_thread.start()
    try:
        with monkeypatch.context() as mp:
            behind_a_proxy(mp, proxy=f"http://127.0.0.1:{proxy_srv.server_address[1]}", schemes=("https",))
            proxied_client = LLMClient()
            proxied_sdk = proxied_client._get_gigachat_client({"api_key": "Y3JlZGVudGlhbHM="})
            for http_client in (proxied_sdk._client, proxied_sdk._auth_client):
                mount_contexts = [
                    getattr(getattr(t, "_pool", None), "_ssl_context", None)
                    for t in (getattr(http_client, "_mounts", None) or {}).values()
                ]
                mount_contexts = [ctx for ctx in mount_contexts if ctx is not None]
                assert mount_contexts
                for ctx in mount_contexts:
                    assert alpn_writes(ctx) == [["http/1.1"]]
                for _ in range(2):
                    assert http_client.get(url, headers={"Connection": "close"}).text == "trusted"
                for ctx in mount_contexts:
                    assert alpn_writes(ctx) == [["http/1.1"]]
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        proxy_thread.join(timeout=5)

    # 2. Replacing or clearing ignored GIGACHAT_CA_BUNDLE_FILE under OUROBOROS_EXTRA_CA_BUNDLE keeps cached client.
    extra, _, _ = throwaway_ca(tmp_path / "extra")
    other, _, _ = throwaway_ca(tmp_path / "other")
    sdk_ca = tmp_path / "sdk-ca.pem"
    shutil.copyfile(ca_pem, sdk_ca)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(sdk_ca))
    kept = client._get_gigachat_client({"api_key": "Y3JlZGVudGlhbHM="})
    shutil.copyfile(other, sdk_ca)
    assert client._get_gigachat_client({"api_key": "Y3JlZGVudGlhbHM="}) is kept
    monkeypatch.delenv("GIGACHAT_CA_BUNDLE_FILE")
    assert client._get_gigachat_client({"api_key": "Y3JlZGVudGlhbHM="}) is kept

    # 3. Trailing slash on a regular PEM stays unnormalized so invalid path still errors.
    monkeypatch.delenv("OUROBOROS_EXTRA_CA_BUNDLE")
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", str(ca_pem) + "/")
    with pytest.raises(OSError):
        client._get_gigachat_client({"api_key": "Y3JlZGVudGlhbHM="})

    # 4. POSIX case-variant folding matches Settings: trailing empty lowercase clears earlier uppercase.
    clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIGACHAT_")}
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", {**clean_env, "GIGACHAT_CERT_FILE": str(ca_pem), "gigachat_cert_file": ""})
        opts = llm_gigachat.gigachat_client_options({"api_key": "k"})
        assert opts["ssl_context"] is net_transport.default_ssl_context()


@pytest.mark.parametrize("extra", [False, True])
def test_the_gigachat_library_keeps_a_client_certificate_out_of_the_shared_context(monkeypatch, tmp_path, extra):
    """The library as installed: both of its HTTP clients take the shared context, and one with a client certificate
    in its environment builds its own, because httpx loads that certificate into the context it is given."""
    pytest.importorskip("gigachat")
    from ouroboros.llm import LLMClient

    ca_pem, cert_pem, key_pem = throwaway_ca(tmp_path)
    if extra:
        monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(ca_pem))
    shared = net_transport.trust_ssl_context()
    certified: list = []
    load = ssl.SSLContext.load_cert_chain

    def recorded(context, *files):
        certified.append(context)
        load(context, *files)

    monkeypatch.setattr(ssl.SSLContext, "load_cert_chain", recorded)

    def contexts(library):
        return [http._transport._pool._ssl_context for http in (library._client, library._auth_client)]

    client = LLMClient()
    target = {"api_key": "Y3JlZGVudGlhbHM="}
    with client._get_gigachat_client(target) as original:
        assert all(context is shared for context in contexts(original))
        monkeypatch.setenv("GIGACHAT_CERT_FILE", str(cert_pem))
        monkeypatch.setenv("GIGACHAT_KEY_FILE", str(key_pem))
        with client._get_gigachat_client(target) as switched:
            own = contexts(switched)
    assert shared not in own + certified
    if not extra:  # given the owner's file by its path, httpx leaves the client certificate out
        assert own[0] in certified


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


def test_anthropic_search_replaces_the_sdks_own_client_only_for_the_owner_ca(monkeypatch, tmp_path):
    from ouroboros.llm_anthropic import anthropic_web_search_server_tool

    built: list = []
    module = types.ModuleType("anthropic")
    module.Anthropic = lambda **kwargs: built.append(kwargs)  # type: ignore[attr-defined]
    module.DefaultHttpxClient = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", module)

    def search():
        with patch.object(net_transport, "extra_ca_bundle", wraps=net_transport.extra_ca_bundle) as resolve:
            anthropic_web_search_server_tool(api_key="k", model="m", query="q",
                                             _recovery=lambda *_args, **_kwargs: None)
            resolve.assert_called_once_with()
        return built[-1]

    assert "http_client" not in search()
    extra, _cert, _key = throwaway_ca(tmp_path)
    monkeypatch.setenv("OUROBOROS_EXTRA_CA_BUNDLE", str(extra))
    assert search()["http_client"] == {"verify": net_transport.trust_ssl_context()}


def test_gigachat_env_tls_check_is_case_insensitive_and_protects_shared_ssl_context(monkeypatch, tmp_path):
    """GigaChat's Pydantic BaseSettings parses GIGACHAT_* case-insensitively (even on POSIX).
    Our guard must match case-insensitively so httpx.create_ssl_context never mutates the
    process-shared SSLContext via load_cert_chain()."""
    from ouroboros import llm_gigachat

    target = {"api_key": "k", "scope": "GIGACHAT_API_PERS", "verify_ssl_certs": True}

    # Patch os.environ with lowercase / mixed-case keys directly (Windows normalizes os.environ keys).
    for env_key in ("gigachat_cert_file", "GigaChat_Ca_Bundle_File", "gigachat_key_file"):
        with monkeypatch.context() as mp:
            mp.setattr(os, "environ", {env_key: str(tmp_path / "x.pem")})
            opts = llm_gigachat.gigachat_client_options(target)
            assert "ssl_context" not in opts, f"{env_key} must disable shared ssl_context"

    # Exercise BOTH our guard and the real pinned gigachat Settings + _get_kwargs +
    # httpx.create_ssl_context under the exact same mixed-case os.environ.
    gigachat_settings = pytest.importorskip("gigachat.settings")
    gigachat_client = pytest.importorskip("gigachat.client")

    _ca_pem, cert_pem, key_pem = throwaway_ca(tmp_path)
    shared = net_transport.trust_ssl_context()
    clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIGACHAT_")}
    mixed_env = {**clean_env, "GiGaChAt_CeRt_FiLe": str(cert_pem), "GiGaChAt_KeY_FiLe": str(key_pem)}
    with monkeypatch.context() as mp:
        mp.setattr(os, "environ", mixed_env)
        opts = llm_gigachat.gigachat_client_options(target)
        assert "ssl_context" not in opts
        settings = gigachat_settings.Settings(**opts)
        assert settings.cert_file == str(cert_pem)
        assert settings.key_file == str(key_pem)
        sdk_kwargs = gigachat_client._get_kwargs(settings)
        assert sdk_kwargs["verify"] is True
        assert sdk_kwargs["cert"] == (str(cert_pem), str(key_pem), None)
        built_ctx = httpx.create_ssl_context(verify=sdk_kwargs["verify"], cert=sdk_kwargs["cert"])
        assert built_ctx is not shared


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork")
def test_a_forked_child_builds_its_own_context_though_the_lock_was_held():
    """In an interpreter of its own, with no thread of this session; the kernel ends a child stuck on the lock."""
    script = """
import os, signal
from ouroboros import llm_gigachat, net_tls
from ouroboros.llm import LLMClient
inherited = net_tls.default_ssl_context()
client = LLMClient()
llm_gigachat._bind_library_requests = lambda sdk: sdk
client._new_gigachat_client = lambda *args, **kwargs: object()
published = client._get_gigachat_client({"api_key": "k"})
net_tls._ssl_context_lock.acquire()  # as a thread that builds a context during the fork holds it
llm_gigachat._publication_lock.acquire()  # as a thread publishing a GigaChat client during the fork holds it
pid = os.fork()
if pid == 0:
    signal.alarm(20)
    os.environ["OUROBOROS_PROXY_LOOKUP_FORBIDDEN"] = "1"
    if net_tls.default_ssl_context() is inherited:
        os._exit(3)
    client._gigachat_clients.clear()
    fresh = client._get_gigachat_client({"api_key": "k"})
    if fresh is published or client._get_gigachat_client({"api_key": "k"}) is not fresh:
        os._exit(4)
    os._exit(0)
raise SystemExit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""
    done = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])


def test_default_ssl_context_coalesces_concurrent_cold_loads(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    ca_pem, _, _ = throwaway_ca(tmp_path / "ca")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca_pem))
    net_tls._ssl_context_cache.clear()
    orig_verify = net_tls._verifying_context
    calls = 0
    gate = threading.Event()
    ready = threading.Barrier(5, timeout=10)

    def counted_verify(**kwargs):
        nonlocal calls
        calls += 1
        return orig_verify(**kwargs)

    monkeypatch.setattr(net_tls, "_verifying_context", counted_verify)

    def worker():
        ready.wait()
        gate.wait(timeout=10)
        return net_tls.default_ssl_context()

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(worker) for _ in range(5)]
        gate.set()
        ctxs = [fut.result(timeout=10) for fut in futs]

    assert calls == 1
    assert len({id(ctx) for ctx in ctxs}) == 1
