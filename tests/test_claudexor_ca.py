"""The owner's extra certificates where Ouroboros itself acts: a Claudexor engine it starts and the downloads it makes
(``claudexor_ca``). Python's own clients keep their reading (``net_transport``); here the file is given to other programs,
which read it more narrowly, and a file not given is named in Accounts by a fixed reason."""
from __future__ import annotations

import base64
import os
import ssl
from pathlib import Path

import pytest

from ouroboros import claudexor_ca as ca
from ouroboros.verified_download import fetch_exact_file
from tests._throwaway_ca import throwaway_ca, throwaway_crl, trusted_certificate
from tests._throwaway_ca import tls_server as tls_server  # pytest fixture

NODE, CODEX, SSL_FILE = ca.NODE, ca.CODEX, ca.SSL_FILE


def _setting(monkeypatch, value: str) -> str:
    monkeypatch.setattr(ca, "current_setting", lambda: value)
    return value


def test_a_new_engine_gets_the_owners_own_file_and_nothing_else_changes(tmp_path, monkeypatch):
    for name in (NODE, CODEX, SSL_FILE):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "ca.pem"
    cert = throwaway_ca(tmp_path)[0].read_bytes()
    path.write_bytes((b"# corporate root\n" + cert * 2).replace(b"\n", b"\r\n"))
    _setting(monkeypatch, str(path))
    env = {"PATH": "/usr/bin"}
    assert ca.engine_trust(env) == {"given": [NODE, CODEX], "kept": []}
    assert env == {"PATH": "/usr/bin", NODE: str(path), CODEX: str(path)}  # the owner's file, never the merged bundle
    assert NODE not in os.environ and CODEX not in os.environ and SSL_FILE not in env


def test_the_operators_own_variables_stay_and_decide_whether_the_file_is_read(tmp_path, monkeypatch):
    _setting(monkeypatch, str(throwaway_ca(tmp_path)[0]))
    assert ca.engine_trust({NODE: ""}) == {"given": [CODEX], "kept": [NODE]}  # an empty variable is the operator's too
    assert ca.engine_trust({SSL_FILE: "/etc/ssl/ca.pem"}) == {"given": [NODE], "kept": [SSL_FILE]}
    env = {SSL_FILE: ""}
    assert ca.engine_trust(env) == {"given": [NODE, CODEX], "kept": []} and env[SSL_FILE] == ""
    assert ca.engine_trust({CODEX: "", SSL_FILE: "/etc/ssl/ca.pem"}) == {"given": [NODE], "kept": [CODEX]}
    monkeypatch.setattr(ca, "engine_ca_file", lambda value: pytest.fail("both readers are decided by the environment"))
    assert ca.engine_trust({NODE: "/a.pem", CODEX: ""}) == {"given": [], "kept": [NODE, CODEX]}


def test_no_setting_is_distinct_from_a_failed_check_and_logs_only_the_fixed_reason(monkeypatch, caplog):
    _setting(monkeypatch, "")
    assert ca.engine_trust({}) is None and ca.downloads_trust() is None

    def unreadable():
        raise RuntimeError("synthetic-private-path-and-bytes")

    monkeypatch.setattr(ca, "current_setting", unreadable)
    status = {"given": [], "kept": [], "refused": ca.CHECK_UNAVAILABLE}
    assert ca.engine_trust({}) == status
    # The variables already set are still named by the same rule, never their values.
    assert ca.engine_trust({NODE: "", SSL_FILE: "/synthetic-operator.pem"}) == {
        "given": [], "kept": [NODE, SSL_FILE], "refused": ca.CHECK_UNAVAILABLE}
    assert ca.engine_trust({NODE: "", CODEX: "/synthetic-operator.pem", SSL_FILE: "/synthetic-operator.pem"}) == {
        "given": [], "kept": [NODE, CODEX], "refused": ca.CHECK_UNAVAILABLE}
    assert ca.engine_trust({NODE: "", SSL_FILE: ""}) == {"given": [], "kept": [NODE], "refused": ca.CHECK_UNAVAILABLE}
    assert "synthetic-operator.pem" not in caplog.text
    _setting(monkeypatch, "synthetic-private-path-and-bytes")

    def failed_check(_value):
        unreadable()

    monkeypatch.setattr(ca, "engine_ca_file", failed_check)
    assert ca.engine_trust({}) == status
    assert "synthetic-private-path-and-bytes" not in caplog.text


def test_a_file_the_programs_cannot_read_is_not_given_and_its_fixed_reason_is_named(tmp_path, monkeypatch):
    ca_pem = throwaway_ca(tmp_path)[0]
    good = ca_pem.read_bytes()
    der = ssl.PEM_cert_to_DER_cert(good.decode("ascii"))
    tailed = b"-----BEGIN CERTIFICATE-----\n" + base64.encodebytes(der + b"\x00") + b"-----END CERTIFICATE-----\n"
    bom = b"\xef\xbb\xbf"
    engine_format_cases = (
        ("bom.pem", bom + good, ca.BYTE_ORDER_MARK),
        ("later-bom.pem", good + bom + b"\n" + good, ca.BYTE_ORDER_MARK),
        ("midline.pem", good + b"junk " + good, ca.NOT_PLAIN_CERTIFICATE),
        ("trusted.pem", good + trusted_certificate(ca_pem, reject=True), ca.UNSUPPORTED_BLOCK),
        ("revocation.pem", good + throwaway_crl(tmp_path).read_bytes(), ca.UNSUPPORTED_BLOCK),
        ("tail.pem", good + tailed, ca.NOT_PLAIN_CERTIFICATE),
    )
    (tmp_path / "ca.pem").write_bytes(good)
    (tmp_path / "der.bin").write_bytes(b"\x30\x82\x01\x0a\x02\x01\x01")
    (tmp_path / "broken.pem").write_bytes(b"-----BEGIN CERTIFICATE-----\nnot base64 at all\n-----END CERTIFICATE-----\n")

    def check_refusal(name, *reasons):
        value = _setting(monkeypatch, str(tmp_path / name))
        with pytest.raises(ca.EngineCaRefused) as refused_exc:
            ca.engine_ca_file(value)
        reason = refused_exc.value.reason
        assert reason in reasons, name
        env = {"PATH": "/usr/bin"}
        assert ca.engine_trust(env) == {"given": [], "kept": [], "refused": reason}, name
        assert env == {"PATH": "/usr/bin"}

    check_refusal("missing.pem", ca.FILE_UNREADABLE)
    check_refusal("der.bin", ca.NOT_A_CERTIFICATE_FILE)
    check_refusal("broken.pem", ca.NOT_A_CERTIFICATE_FILE)
    check_refusal("crl.pem", ca.NOT_A_CERTIFICATE_FILE)  # OpenSSL can parse it, but there is no certificate
    for name, data, reason in engine_format_cases:
        (tmp_path / name).write_bytes(data)
        check_refusal(name, ca.NOT_A_CERTIFICATE_FILE, reason)

    # Some TLS readers refuse these files first. Also force a successful TLS read of the same bytes
    # so that their refusal cannot hide a missing engine format check.
    with monkeypatch.context() as patch:
        patch.setattr(ca, "load_extra_ca_file", Path.read_bytes)
        for name, _, reason in engine_format_cases:
            check_refusal(name, reason)

    _setting(monkeypatch, str(tmp_path / "ca.pem"))
    assert ca.engine_trust({}) == {"given": [NODE, CODEX], "kept": []}  # the same file under its full path passes


def test_engine_requires_a_full_path_before_the_bundle_reader(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "local.pem").touch()
    monkeypatch.setattr(ca, "load_extra_ca_file", lambda value: pytest.fail("opened a relative path"))
    with pytest.raises(ca.EngineCaRefused, match=ca.NOT_A_FULL_PATH):
        ca.engine_ca_file("local.pem")


def test_non_regular_bundle_is_not_opened(tmp_path, monkeypatch):
    from ouroboros.net_transport import ExtraCaBundleUnreadable

    for name in (SSL_FILE, "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "extra.pem"
    if hasattr(os, "mkfifo"):
        os.mkfifo(path)
    else:
        path.mkdir()
    read_bytes = Path.read_bytes

    def guarded_read(target):
        if target == path:
            pytest.fail("opened a non-regular bundle")
        return read_bytes(target)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    with pytest.raises(ca.EngineCaRefused, match=ca.FILE_UNREADABLE):
        ca.engine_ca_file(str(path))
    with pytest.raises(ExtraCaBundleUnreadable, match="not a regular file"):
        ca.extra_ca_context(str(path))


def test_bundle_that_changes_while_reading_is_reported_as_unreadable(tmp_path, monkeypatch):
    from ouroboros import net_transport

    path = throwaway_ca(tmp_path)[0]
    _setting(monkeypatch, str(path))
    original = net_transport._ca_file_identity(path)
    identities = iter((original, (*original[:-1], original[-1] + 1)))
    monkeypatch.setattr(net_transport, "_ca_file_identity", lambda _path: next(identities))
    env = {NODE: ""}  # a refused file must not touch the operator's own setting, even a blank one
    assert ca.engine_trust(env) == {"given": [], "kept": [NODE], "refused": ca.FILE_UNREADABLE}
    assert env == {NODE: ""}


@pytest.mark.parametrize("case", ["unclosed", "joined", "suffix"])
def test_bundle_markers_must_be_complete_lines(tmp_path, case):
    good = throwaway_ca(tmp_path)[0].read_bytes()
    extra = {
        "unclosed": good + b"-----BEGIN CERTIFICATE-----\n",
        "joined": good.rstrip(b"\n") + good,
        "suffix": good.rstrip(b"\n") + b" unrelated tail\n",
    }[case]
    with pytest.raises(ca.EngineCaRefused, match=ca.NOT_PLAIN_CERTIFICATE):
        ca._plain_certificates(extra)


def test_the_start_and_the_app_downloads_read_the_setting_as_settings_does_now_not_as_a_running_task(tmp_path, monkeypatch):
    """A task that started before a save keeps its older value; an engine start and the app's own downloads do not."""
    from ouroboros import config
    from ouroboros.settings_integrity import (SettingsDocumentUnknown, projected_settings, runtime_setting,
                                              task_settings_scope, task_settings_snapshot)

    def save(settings):
        document.write_text(config.serialize_settings(settings), encoding="utf-8")

    document = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", document)
    first = throwaway_ca(tmp_path / "first", "first test ca")[0]
    second = throwaway_ca(tmp_path / "second", "second test ca")[0]
    save({ca.KEY: str(first)})
    old = config.load_settings()
    environ = {}
    config.apply_settings_to_env(old, environ=environ)
    assert ca.KEY in projected_settings(environ)  # the stale value is actually a settings mirror
    with task_settings_scope(task_settings_snapshot(old, environ)):
        save({ca.KEY: str(second)})
        env = {}
        assert runtime_setting(ca.KEY) == str(first)
        assert ca.engine_trust(env) == {"given": [NODE, CODEX], "kept": []}
        assert env == {NODE: str(second), CODEX: str(second)}
        trusted = ca.downloads_trust().get_ca_certs(binary_form=True)
        assert ssl.PEM_cert_to_DER_cert(second.read_text()) in trusted
        assert ssl.PEM_cert_to_DER_cert(first.read_text()) not in trusted
        for cleared in ({ca.KEY: ""}, {}):
            save(cleared)
            assert runtime_setting(ca.KEY) == str(first)
            assert ca.engine_trust({}) is None and ca.downloads_trust() is None
        document.write_text("[", encoding="utf-8")
        assert ca.engine_trust({})["refused"] == ca.CHECK_UNAVAILABLE
        with pytest.raises(SettingsDocumentUnknown):
            ca.downloads_trust()


@pytest.mark.parametrize("operation", ["clear", "undo"])
@pytest.mark.parametrize("operator_input", [False, True], ids=["no-launch-input", "launch-input"])
def test_next_start_on_same_worker_does_not_reuse_the_old_ca_mirror(tmp_path, monkeypatch, operation, operator_input):
    """The settings writer is in another process; the pooled worker still has its previous projection."""
    from ouroboros import config, net_transport, route_choice, subagent_runtime
    from ouroboros.settings_integrity import projected_settings, runtime_setting, task_settings_scope

    document = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", document)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    saved, launch = tmp_path / "saved.pem", tmp_path / "operator.pem"
    worker_env = {"OUROBOROS_DATA_DIR": str(tmp_path), "OUROBOROS_SETTINGS_PATH": str(document)}
    if operator_input:
        worker_env[ca.KEY] = str(launch)

    document.write_text(config.serialize_settings({ca.KEY: str(saved)}), encoding="utf-8")
    # Clear suppresses an independent launch input too; Undo unstores the key and lets it serve again.
    after = {ca.KEY: "", "_explicit_blank_settings": [ca.KEY]} if operation == "clear" else {}
    expected = str(launch) if operation == "undo" and operator_input else ""

    def no_route_read():
        pytest.fail("reading the current CA must not build a live route view")

    with monkeypatch.context() as isolated:
        isolated.setattr(os, "environ", worker_env)  # no C-level environment writes or child process
        first = subagent_runtime.apply_task_start_settings()
        assert worker_env[ca.KEY] == str(saved) and ca.KEY in projected_settings(worker_env)
        document.write_text(config.serialize_settings(after), encoding="utf-8")
        assert worker_env[ca.KEY] == str(saved)  # the second start really sees the old echo

        second = subagent_runtime.apply_task_start_settings()
        with task_settings_scope(second):
            assert runtime_setting(ca.KEY, "") == expected
            assert net_transport._extra_ca_path() == (launch if expected else None)
        with task_settings_scope(first):
            assert runtime_setting(ca.KEY) == str(saved)
            assert net_transport._extra_ca_path() == saved
            isolated.setattr(route_choice, "route_settings_view", no_route_read)
            assert ca.current_setting() == expected


def test_the_apps_download_takes_the_owners_file_and_keeps_the_environments_own_trust_and_exact_bytes(
        monkeypatch, tmp_path, tls_server):
    url, ca_pem = tls_server
    monkeypatch.setattr("httpx._utils.getproxies", lambda: {})  # no host proxy or exclusions on the direct TLS checks
    for name in (SSL_FILE, "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
    target = tmp_path / "body"

    class DownloadFailure(RuntimeError):
        pass

    def verify(path):  # the download's own check: an absent or wrong file raises the typed error, as the pin checks do
        if not (path.is_file() and path.read_bytes() == b"trusted"):
            raise DownloadFailure("not the body")
        return True

    def pull():
        fetch_exact_file(url=url, destination=target, verify=verify, size_bytes=100, overflow_code="too_big",
                        failure_code="failed", label="test", timeout_sec=10, error_type=DownloadFailure, trust=ca.downloads_trust)
        return target.read_bytes()

    _setting(monkeypatch, "")
    with pytest.raises(DownloadFailure, match="failed"):
        pull()  # without the setting the server's throwaway signer is not trusted
    monkeypatch.setenv(SSL_FILE, str(ca_pem))
    assert pull() == b"trusted"  # httpx's own trust, SSL_CERT_FILE included, stays
    target.unlink()
    other_ca = throwaway_ca(tmp_path / "operator", "operator test ca")[0]
    monkeypatch.setenv(SSL_FILE, str(other_ca))
    _setting(monkeypatch, str(ca_pem))
    assert pull() == b"trusted"  # and the owner's file is added to it
    assert ssl.PEM_cert_to_DER_cert(other_ca.read_text()) in ca.downloads_trust().get_ca_certs(binary_form=True)
    target.unlink()

    def stop_proxy_dial(address, *_args, **_kwargs):
        assert address == ("fixture-proxy.invalid", 3128)
        raise OSError("synthetic proxy reached")

    with monkeypatch.context() as proxied:
        proxied.setattr("httpx._utils.getproxies", lambda: {"https": "http://fixture-proxy.invalid:3128"})
        proxied.setattr("socket.create_connection", stop_proxy_dial)
        with pytest.raises(DownloadFailure, match="synthetic proxy reached"):
            pull()  # the same verifying download selects the only configured proxy, but sends no traffic to it

    (tmp_path / "other.pem").write_bytes(b"not a certificate")
    _setting(monkeypatch, str(tmp_path / "other.pem"))
    with pytest.raises(DownloadFailure, match="Check the PEM file in Settings") as refused:
        pull()  # the reader's own reason fails the download; a failed one replaces no valid file
    assert "other.pem" not in str(refused.value)
    assert not target.exists() and not list(tmp_path.glob(".body.tmp*"))
