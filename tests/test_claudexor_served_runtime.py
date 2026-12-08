"""The release that served this engine data (``claudexor_served_runtime``, item 28, PR D).

The record: written only by an authenticated normal-mode handshake of this installation's own engine home, at each of
its three seams; never in recovery-only mode, attach-only, under a review cap, for a foreign home or from untyped
fields; forward only by release, the same release under another build replacing it; no per-process memo, so another
process's write, a deleted, restored or corrupted file is seen by the next handshake; a file that cannot be read under
the lock, or carries a newer stamp, keeps its bytes; a failed write breaks no gateway call; an unchanged record costs
no lock.
"""
import itertools
import json
import logging
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import claudexor_daemon as owned, claudexor_served_runtime as served, config
from ouroboros.gateways import claudexor as gateway_mod

REPO = pathlib.Path(__file__).resolve().parents[1]


def _body(version="6.6.4", sha="d" * 40, **extra):
    return {"compatible": True, "protocolMajor": 3, "engine": {"version": version, "sha": sha}, **extra}


@pytest.fixture
def home(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = data_dir / "claudexor"
    config_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(owned, "owned_config_dir", lambda: config_dir)
    monkeypatch.delenv("OUROBOROS_CLAUDEXOR_ATTACH_HOME", raising=False)
    monkeypatch.delenv("OUROBOROS_REVIEW_RUN_CAP_USD", raising=False)
    return config_dir


def _record(config_dir):
    path = config_dir / served.SERVED_ENGINE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _held(config_dir):
    record = _record(config_dir)
    return (record["version"], record["build_sha"][0]) if record else None


class _Gateway:
    """A gateway double that answers each handshake with the next body of ``answers`` (the last one repeats)."""

    answers: list = []

    def __init__(self, _endpoint):
        self.engine_version, self.engine_build_sha = "", ""

    def handshake(self, **_kw):
        body = type(self).answers.pop(0) if len(type(self).answers) > 1 else type(self).answers[0]
        self.engine_version, self.engine_build_sha = body["engine"]["version"], body["engine"]["sha"]
        return body

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def test_a_normal_handshake_through_read_owned_gateway_records_the_typed_fields(home, monkeypatch):
    endpoint = SimpleNamespace(host="127.0.0.1", port=1)
    _Gateway.answers = [_body()]
    monkeypatch.setattr(gateway_mod, "discover_daemon_at", lambda _home: endpoint)
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", _Gateway)
    monkeypatch.setattr("ouroboros.harness_program_facts.engine_ready", lambda _gateway: None)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda **_kw: SimpleNamespace(_remember_stop_targets=lambda _ep: None))
    owned.read_owned_gateway().close()
    record = _record(home)
    assert {key: record[key] for key in ("_schema_version", "version", "build_sha", "protocol_major")} == {
        "_schema_version": 1, "version": "6.6.4", "build_sha": "d" * 40, "protocol_major": 3}
    assert record["recorded_at"] and served.read_served() == record
    _Gateway.answers = [_body(servingMode="recovery_only", version="6.6.5", sha="e" * 40)]
    owned.read_owned_gateway().close()  # answers in journal recovery: the floor is not proven to have moved
    assert _held(home) == ("6.6.4", "d")


@pytest.mark.parametrize("mode,recorded", [("normal", True), ("recovery_only", False)])
def test_the_liveness_probe_records_only_a_normal_answer(home, monkeypatch, mode, recorded):
    """Status reads and ensures prove the engine through ``_classify_liveness``: the same record, both ways."""
    descriptor = home / "daemon" / "control-api.json"
    descriptor.parent.mkdir(parents=True)
    descriptor.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(owned, "owned_descriptor_path", lambda: descriptor)
    _Gateway.answers = [_body(servingMode=mode)]
    monkeypatch.setattr(gateway_mod, "discover_daemon_at", lambda _home: SimpleNamespace(host="127.0.0.1", port=1))
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", _Gateway)
    assert owned.OwnedClaudexorDaemon()._classify_liveness()[1] == "running"
    assert (_held(home) == ("6.6.4", "d")) is recorded


def test_a_recovery_only_answer_then_admission_records_once_at_the_end_of_ensure(home, monkeypatch):
    """``ensure_owned_gateway`` polls a recovering engine on the same gateway; the record follows its admission."""
    _Gateway.answers = [_body(servingMode="recovery_only"), _body(servingMode="recovery_only"),
                        _body(servingMode="normal")]
    daemon = owned.OwnedClaudexorDaemon()
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", _Gateway)
    monkeypatch.setattr(daemon, "ensure_running", lambda **_kw: SimpleNamespace(host="127.0.0.1", port=1))
    monkeypatch.setattr(daemon, "reconcile_rotation", lambda _gateway: None)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda **_kw: daemon)
    monkeypatch.setattr(owned, "_ADMISSION_POLL_SEC", 0.0)
    monkeypatch.setattr("ouroboros.harness_program_facts.engine_ready", lambda _gateway: None)
    real, merges = served._merge, []
    monkeypatch.setattr(served, "_merge", lambda *args: merges.append(args[1]["version"]) or real(*args))
    owned.ensure_owned_gateway(admission_wait_sec=5.0).close()
    assert merges == ["6.6.4"] and _held(home) == ("6.6.4", "d")


@pytest.mark.parametrize("case", ["recovery_only", "attach_only", "review_cap", "foreign_home", "v_prefixed",
                                  "short_sha", "bool_major", "other_protocol", "no_engine"])
def test_each_guard_writes_nothing_and_the_same_home_without_it_records(home, monkeypatch, case):
    """Each guard at its own seam, both ways: the blocked case writes nothing; the same home without that condition
    records."""
    body = {"recovery_only": _body(servingMode="recovery_only"), "v_prefixed": _body(version="v6.6.4"),
            "short_sha": _body(sha="d" * 12), "bool_major": {**_body(), "protocolMajor": True},
            "other_protocol": {**_body(), "protocolMajor": 2}, "no_engine": {"protocolMajor": 3}}.get(case, _body())
    with monkeypatch.context() as patch:
        if case == "attach_only":
            patch.setenv("OUROBOROS_CLAUDEXOR_ATTACH_HOME", str(home.parent / "other"))
        if case == "review_cap":
            patch.setenv("OUROBOROS_REVIEW_RUN_CAP_USD", "2")
        if case == "foreign_home":
            patch.setattr(owned, "verify_owned_home", lambda **_kw: "ownership marker names a different data plane")
        served.record_served(body)
    assert _record(home) is None
    served.record_served(_body())
    assert _held(home) == ("6.6.4", "d")


def test_the_record_moves_only_forward_by_release(home):
    """Absent or malformed, a higher release, or the same release under another build writes; a lower release never
    does, and the recorded build itself rewrites nothing. A damaged record (a JSON ``true`` stamp, an empty time) is
    no record."""
    path = home / served.SERVED_ENGINE_FILE
    path.write_text("{not json", encoding="utf-8")
    assert served.read_served() is None and served.read_served(strict=True) is None, "a corrupt file is no record"

    def observe(version, letter):
        served.record_served(_body(version=version, sha=letter * 40))
        return _held(home)

    assert observe("6.6.3", "a") == ("6.6.3", "a")  # malformed: repaired
    assert observe("6.6.4", "b") == ("6.6.4", "b")  # higher: advances
    assert observe("6.6.2", "c") == ("6.6.4", "b")  # lower: never regresses
    assert observe("6.6.4", "d") == ("6.6.4", "d")  # the same release, another build
    before = path.stat().st_mtime_ns, path.read_bytes()
    assert observe("6.6.4", "d") == ("6.6.4", "d")
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before, "the recorded build itself writes nothing"
    for damage in ({"_schema_version": True}, {"_schema_version": "1"}, {"recorded_at": ""}, {"protocol_major": 3.0}):
        path.write_text(json.dumps({**_record(home), **damage}), encoding="utf-8")
        assert served.read_served() is None, damage
    served.record_served(_body(version="6.6.2", sha="c" * 40))
    assert _held(home) == ("6.6.2", "c"), "a damaged record is repaired by any typed observation"


@pytest.mark.parametrize("order", list(itertools.permutations(["6.6.3", "6.6.5", "6.6.4"])))
def test_every_order_of_observations_ends_at_the_highest_release(home, order):
    for version in order:
        served.record_served(_body(version=version, sha=version[-1] * 40))
    assert _held(home) == ("6.6.5", "5")


_WRITER = """
import pathlib, sys
from ouroboros import config
config.DATA_DIR = pathlib.Path(sys.argv[1])
from ouroboros import claudexor_served_runtime as served
for line in sys.stdin:
    letter = line.strip()
    served.record_served({"compatible": True, "protocolMajor": 3, "engine": {"version": "6.6.4", "sha": letter * 40}})
    print("done", flush=True)
"""


def test_builds_a_d_a_from_two_processes_end_on_a_without_a_memo(home, tmp_path):
    """Two real Python processes on one file: a long-lived one writes A, another D, the first A again. No process
    remembers its last write instead of reading the file, so the record ends on A, the build that answered last."""
    def writer():
        return subprocess.Popen([sys.executable, "-c", _WRITER, str(home.parent)], cwd=REPO, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True, encoding="utf-8")

    first, second = writer(), writer()
    try:
        for process, letter in ((first, "a"), (second, "d"), (first, "a")):
            process.stdin.write(letter + "\n")
            process.stdin.flush()
            assert process.stdout.readline().strip() == "done"
            assert _held(home) == ("6.6.4", letter)
    finally:
        for process in (first, second):
            process.stdin.close()
            assert process.wait(timeout=60) == 0


def test_a_deleted_restored_or_corrupted_file_is_seen_by_the_next_handshake(home):
    path = home / served.SERVED_ENGINE_FILE
    served.record_served(_body(version="6.6.4"))
    older = json.dumps({"_schema_version": 1, "version": "6.6.3", "build_sha": "c" * 40, "protocol_major": 3,
                        "recorded_at": "2026-12-01T00:00:00+00:00"})
    for change in (path.unlink, lambda: path.write_text(older, encoding="utf-8"),
                   lambda: path.write_text("{", encoding="utf-8")):
        change()
        served.record_served(_body(version="6.6.4"))
        assert _held(home) == ("6.6.4", "d"), change


def test_a_record_that_cannot_be_read_under_the_lock_keeps_its_bytes(home, monkeypatch):
    """6.6.4 recorded, then a 6.6.5 observation meets one read error inside the lock: nothing is written, the bytes
    stay, and the next handshake writes."""
    served.record_served(_body(version="6.6.4"))
    path = home / served.SERVED_ENGINE_FILE
    saved = path.read_bytes()
    real, failed = pathlib.Path.read_bytes, []

    def unreadable_once(self):
        if self == path and not failed:
            failed.append(1)
            raise PermissionError("the record could not be read this time")
        return real(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", unreadable_once)
    served.record_served(_body(version="6.6.5", sha="e" * 40))
    assert failed and path.read_bytes() == saved
    served.record_served(_body(version="6.6.5", sha="e" * 40))
    assert _held(home) == ("6.6.5", "e")


def test_a_newer_stamp_is_left_intact(home):
    path = home / served.SERVED_ENGINE_FILE
    newer = json.dumps({"_schema_version": 2, "version": "6.6.3", "build_sha": "c" * 40, "protocol_major": 3,
                        "recorded_at": "2026-12-01T00:00:00+00:00", "added_later": True})
    path.write_text(newer, encoding="utf-8")
    served.record_served(_body(version="6.6.9", sha="f" * 40))
    assert path.read_text(encoding="utf-8") == newer and served.read_served() is None


def test_a_failed_write_breaks_no_gateway_call_and_the_next_handshake_retries(home, monkeypatch, caplog):
    import ouroboros.utils as utils

    endpoint = SimpleNamespace(host="127.0.0.1", port=1)
    _Gateway.answers = [_body()]
    monkeypatch.setattr(gateway_mod, "discover_daemon_at", lambda _home: endpoint)
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", _Gateway)
    monkeypatch.setattr("ouroboros.harness_program_facts.engine_ready", lambda _gateway: None)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda **_kw: SimpleNamespace(_remember_stop_targets=lambda _ep: None))
    real, attempts = utils.json_update_lock, []

    def busy_once(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError("lock held")
        return real(*args, **kwargs)

    monkeypatch.setattr(utils, "json_update_lock", busy_once)
    with caplog.at_level(logging.WARNING):
        gateway = owned.read_owned_gateway()
    assert gateway.engine_version == "6.6.4" and _record(home) is None and "was not written" in caplog.text
    owned.read_owned_gateway().close()
    assert _held(home) == ("6.6.4", "d") and len(attempts) == 2


def test_an_unchanged_record_costs_no_lock(home, monkeypatch):
    import ouroboros.utils as utils

    served.record_served(_body())
    monkeypatch.setattr(utils, "json_update_lock", lambda *_a, **_k: pytest.fail("an unchanged record takes no lock"))
    for _ in range(3):
        served.record_served(_body())
        served.record_served(_body(version="6.6.3", sha="c" * 40))  # a lower release: also no lock
    assert _held(home) == ("6.6.4", "d")
