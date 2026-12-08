"""The durable record of the engine build that served this data (item 28, council r3 3.2): written only by an
authenticated normal-mode handshake of this installation's own engine, only forward, once per build in a process;
never in recovery-only or attach-only mode or for a foreign home; a failed write breaks no gateway call."""
import json
import logging
from types import SimpleNamespace

import pytest

from ouroboros import claudexor_daemon as owned, claudexor_served_engine as served, config
from ouroboros.gateways import claudexor as gateway_mod


def _body(version="6.6.4", sha="d" * 40, **extra):
    return {"compatible": True, "protocolMajor": 3, "engine": {"version": version, "sha": sha}, **extra}


@pytest.fixture
def home(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = data_dir / "claudexor"
    config_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(owned, "owned_config_dir", lambda: config_dir)
    monkeypatch.setattr(served, "_LOOKED", set())
    monkeypatch.delenv("OUROBOROS_CLAUDEXOR_ATTACH_HOME", raising=False)
    return config_dir


def _record(config_dir):
    path = config_dir / served.SERVED_ENGINE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def test_a_normal_handshake_records_what_served_once_per_build_in_a_process(home, monkeypatch):
    """Through the real seam (``read_owned_gateway``): the validated fields, then no disk I/O for the same build."""
    endpoint, answers = SimpleNamespace(host="127.0.0.1", port=1), [_body()]

    class Gateway:
        def __init__(self, selected):
            assert selected is endpoint

        def handshake(self, **_kw):
            return answers[-1]

        def close(self):
            pass

    monkeypatch.setattr(gateway_mod, "discover_daemon_at", lambda _home: endpoint)
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", Gateway)
    monkeypatch.setattr("ouroboros.harness_program_facts.engine_ready", lambda _gateway: None)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda **_kw: SimpleNamespace(_remember_stop_targets=lambda _ep: None))
    owned.read_owned_gateway()
    record = _record(home)
    assert {key: record[key] for key in ("schema_version", "version", "build_sha", "protocol_major")} == {
        "schema_version": 1, "version": "6.6.4", "build_sha": "d" * 40, "protocol_major": 3}
    assert record["recorded_at"] and served.read_served_engine() == record
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.utils.update_json_locked", lambda *_a, **_k: pytest.fail("one look per build"))
        owned.read_owned_gateway()
    answers.append(_body(version="6.6.5", sha="e" * 40))  # a newer build in the same process is looked at again
    owned.read_owned_gateway()
    assert _record(home)["version"] == "6.6.5"


def test_the_liveness_probe_records_too(home, monkeypatch):
    """Status reads and ensures prove the engine through ``_classify_liveness``: the same record."""
    descriptor = home / "daemon" / "control-api.json"
    descriptor.parent.mkdir(parents=True)
    descriptor.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(owned, "owned_descriptor_path", lambda: descriptor)

    class Gateway:
        engine_version = "6.6.4"

        def __init__(self, _endpoint):
            pass

        def handshake(self, **_kw):
            return _body()

        def close(self):
            pass

    monkeypatch.setattr(gateway_mod, "discover_daemon_at", lambda _home: SimpleNamespace(host="127.0.0.1", port=1))
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", Gateway)
    assert owned.OwnedClaudexorDaemon()._classify_liveness()[1] == "running"
    assert _record(home)["version"] == "6.6.4"


@pytest.mark.parametrize("case", ["recovery_only", "attach_only", "foreign_home", "v-prefixed", "short_sha",
                                  "other_protocol", "no_engine"])
def test_recovery_attach_only_a_foreign_home_or_untyped_fields_record_nothing(home, monkeypatch, case):
    """Each guard at its own seam, both ways: the blocked case writes nothing; the same home without that condition
    records."""
    body = {"recovery_only": _body(servingMode="recovery_only"), "v-prefixed": _body(version="v6.6.4"),
            "short_sha": _body(sha="d" * 12), "other_protocol": {**_body(), "protocolMajor": 2},
            "no_engine": {"protocolMajor": 3}}.get(case, _body())
    with monkeypatch.context() as patch:
        if case == "attach_only":
            patch.setattr("ouroboros.review_run_isolation.attach_home", lambda: home.parent / "other")
        if case == "foreign_home":
            patch.setattr(owned, "verify_owned_home", lambda **_kw: "ownership marker names a different data plane")
        served.record_served_engine(body)
    assert _record(home) is None
    served._LOOKED.clear()
    served.record_served_engine(_body())
    assert _record(home)["version"] == "6.6.4"


def test_the_record_moves_only_forward(home):
    """Absent or invalid, a newer release, or the same release under another build writes; an older release or the
    recorded build itself never regresses or rewrites it."""
    path = home / served.SERVED_ENGINE_FILE
    path.write_text("{not json", encoding="utf-8")
    assert served.read_served_engine() is None, "a corrupt file is no record"

    def observe(version, sha):
        served._LOOKED.clear()  # a fresh process
        served.record_served_engine(_body(version=version, sha=sha))
        return (_record(home)["version"], _record(home)["build_sha"])

    assert observe("6.6.3", "a" * 40) == ("6.6.3", "a" * 40)  # invalid: replaced
    assert observe("6.6.4", "b" * 40) == ("6.6.4", "b" * 40)  # newer: advances
    assert observe("6.6.2", "c" * 40) == ("6.6.4", "b" * 40)  # older: never regresses
    assert observe("6.6.4", "d" * 40) == ("6.6.4", "d" * 40)  # the same release, another build
    before = path.stat().st_mtime_ns, path.read_bytes()
    assert observe("6.6.4", "d" * 40) == ("6.6.4", "d" * 40)
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before, "the recorded build itself writes nothing"


def test_a_failed_write_is_logged_and_never_breaks_the_gateway_call(home, monkeypatch, caplog):
    def refused(*_a, **_k):
        raise TimeoutError("lock held")

    monkeypatch.setattr("ouroboros.utils.update_json_locked", refused)
    with caplog.at_level(logging.WARNING):
        served.record_served_engine(_body())
    assert _record(home) is None and "was not written" in caplog.text
