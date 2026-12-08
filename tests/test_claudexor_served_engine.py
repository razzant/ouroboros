"""The durable records beside the engine's data (item 28, council r3 3.2). What served it: written only by an
authenticated normal-mode handshake of this installation's own engine, only forward, again in a process only for
another build or after a failed write; never in recovery-only or attach-only mode or for a foreign home; a record that
cannot be read keeps its bytes; a failed write breaks no gateway call. The floor refusal's episode: opened by this
pin's refusal, kept by its retries, ended by any process's normal handshake, never by journal traffic or descriptor
churn; a refusal after that end is a new episode."""
import json
import logging
import pathlib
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
    """Through the real seam (``read_owned_gateway``): the validated fields, then no lock for the same build."""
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
        patch.setattr("ouroboros.utils.json_update_lock", lambda *_a, **_k: pytest.fail("one merge per build"))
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
    """Absent or malformed, a newer release, or the same release under another build writes; an older release or the
    recorded build itself never regresses or rewrites it. A damaged schema-1 record (a JSON ``true`` tag, an empty
    observation time) is no record (Astra N1)."""
    path = home / served.SERVED_ENGINE_FILE
    path.write_text("{not json", encoding="utf-8")
    assert served.read_served_engine() is None, "a corrupt file is no record"

    def observe(version, sha):
        served._LOOKED.clear()  # a fresh process
        served.record_served_engine(_body(version=version, sha=sha))
        return (_record(home)["version"], _record(home)["build_sha"])

    assert observe("6.6.3", "a" * 40) == ("6.6.3", "a" * 40)  # malformed: repaired
    assert observe("6.6.4", "b" * 40) == ("6.6.4", "b" * 40)  # newer: advances
    assert observe("6.6.2", "c" * 40) == ("6.6.4", "b" * 40)  # older: never regresses
    assert observe("6.6.4", "d" * 40) == ("6.6.4", "d" * 40)  # the same release, another build
    before = path.stat().st_mtime_ns, path.read_bytes()
    assert observe("6.6.4", "d" * 40) == ("6.6.4", "d" * 40)
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before, "the recorded build itself writes nothing"
    for damage in ({"schema_version": True}, {"recorded_at": ""}, {"recorded_at": "  "}):
        path.write_text(json.dumps({**_record(home), **damage}), encoding="utf-8")
        assert served.read_served_engine() is None, damage


def test_a_record_that_cannot_be_read_under_the_lock_keeps_its_bytes(home, monkeypatch):
    """Astra B4: 6.6.4 recorded, then a 6.6.3 observation meets one read error inside the lock: nothing is written,
    6.6.4 stays, and a later handshake retries (the record is not repaired as if it were absent or malformed)."""
    served.record_served_engine(_body(version="6.6.4"))
    path = home / served.SERVED_ENGINE_FILE
    saved = path.read_bytes()
    real, failed = pathlib.Path.read_text, []

    def unreadable_once(self, *args, **kwargs):
        if self == path and not failed:
            failed.append(1)
            raise PermissionError("the record could not be read this time")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", unreadable_once)
    served.record_served_engine(_body(version="6.6.3", sha="c" * 40))
    assert failed and path.read_bytes() == saved and served.read_served_engine()["version"] == "6.6.4"
    served.record_served_engine(_body(version="6.6.3", sha="c" * 40))  # read now: an older release, never regressed
    assert path.read_bytes() == saved


def test_the_memo_remembers_only_a_successful_merge(home, monkeypatch, caplog):
    """Astra S2, Neon SHOULD-FIX 1: a failed write is logged, breaks no gateway call and is retried by the next
    handshake of the same build; builds A, B, A of one release in one process are recorded as A, B, A."""
    import ouroboros.utils as utils

    real, attempts = utils.json_update_lock, []

    def busy_once(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError("lock held")
        return real(*args, **kwargs)

    monkeypatch.setattr(utils, "json_update_lock", busy_once)
    with caplog.at_level(logging.WARNING):
        served.record_served_engine(_body())
    assert _record(home) is None and "was not written" in caplog.text
    served.record_served_engine(_body())
    assert _record(home)["build_sha"] == "d" * 40 and len(attempts) == 2, "the recovered write"
    served.record_served_engine(_body())
    assert len(attempts) == 2, "merged: the same build takes no lock again"
    recorded = []
    for letter in "aba":
        served.record_served_engine(_body(version="6.6.5", sha=letter * 40))
        recorded.append(_record(home)["build_sha"][0])
    assert recorded == ["a", "b", "a"]


# ---- The floor refusal's episode (Astra B1, S1; Neon SHOULD-FIX 3) ---------------------------------------------------

def _episode(stand):
    path = stand.config_dir / served.REFUSAL_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _normal_handshake_elsewhere(stand, monkeypatch, version="6.6.4"):
    """Another process's metadata read of the serving engine: another manager, a fresh memo, a normal handshake."""
    class Serving:
        engine_version, engine_build_sha = version, "d" * 40

        def __init__(self, _endpoint):
            pass

        def handshake(self, **_kw):
            return _body(version=version, servingMode="normal")

        def close(self):
            pass

    with monkeypatch.context() as patch:
        patch.setattr(gateway_mod, "ClaudexorGateway", Serving)
        patch.setattr("ouroboros.harness_program_facts.engine_ready", lambda _gateway: None)
        patch.setattr(owned, "get_owned_daemon", lambda **_kw: owned.OwnedClaudexorDaemon())
        patch.setattr(served, "_LOOKED", set())
        owned.read_owned_gateway().close()


def test_a_refusal_stands_through_journal_traffic_and_descriptor_churn_until_a_normal_handshake_ends_it(
        tmp_path, monkeypatch):
    """The mind and Accounts read one durable episode: 700 unrelated journal rows (past the log's bounded tail) and a
    descriptor that appears and goes neither end nor reopen it; a normal metadata handshake by another process ends
    it, and that end survives the descriptor's removal; a refusal of the identical build after it is a new episode."""
    from ouroboros import context_runtime_facts
    from tests.test_claudexor_startup_failure import _floor_stand

    stand = _floor_stand(monkeypatch, tmp_path, main=False)
    stand.runtime.pin.protocol_major = 3
    monkeypatch.delenv("OUROBOROS_CLAUDEXOR_ATTACH_HOME", raising=False)
    stand.fail_once()
    first = _episode(stand)
    assert (first["pin_version"], first["pin_build"], first["classification"]) == ("3.11.0", "b" * 40, "engine_floor")
    assert first["ended_at"] is None and first["notice"] is None, "Main runs elsewhere: no row owed"

    def mind():
        return context_runtime_facts._engine_pin_line(stand.data_dir)

    def accounts():
        return stand.manager.status_dict()["floor_refusal"]

    def refused():
        return "could not open its data" in mind() and bool(accounts())

    assert refused() and mind().endswith(f"(start refused since {first['started_at']})")
    journal = stand.data_dir / "logs" / "supervisor.jsonl"
    with journal.open("a", encoding="utf-8") as out:
        for seq in range(700):
            out.write(json.dumps({"type": "unrelated_activity", "seq": seq, "detail": "x" * 390}) + "\n")
    assert journal.stat().st_size > 256_000 and refused(), "journal traffic never ends an episode"
    descriptor = stand.config_dir / "daemon" / "control-api.json"
    descriptor.parent.mkdir(parents=True, exist_ok=True)
    descriptor.write_text("{}", encoding="utf-8")
    assert refused(), "a descriptor alone proves no engine serving"
    descriptor.unlink()
    assert refused() and _episode(stand) == first
    _normal_handshake_elsewhere(stand, monkeypatch)
    ended = _episode(stand)
    assert ended["episode"] == first["episode"] and ended["ended_at"]
    assert not refused() and mind().startswith("Claudexor 6.6.4 served this computer's engine data")
    descriptor.write_text("{}", encoding="utf-8")
    descriptor.unlink()
    assert _episode(stand) == ended and not refused(), "the end survives the descriptor's removal"
    assert stand.manager.clear_start_failure_latch(cleared_by="supervisor_sweep")
    stand.fail_once()  # the identical build refused again after the recorded end
    second = _episode(stand)
    assert second["episode"] != first["episode"] and second["ended_at"] is None and refused()
