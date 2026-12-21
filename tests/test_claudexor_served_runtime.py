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


def test_a_record_never_creates_the_engine_home(home):
    """The record lives in this installation's engine home and is written only into one that exists: a handshake
    that reached no home on disk (a test double, a removed folder) leaves nothing behind."""
    import shutil

    shutil.rmtree(home)
    served.record_served(_body())
    assert not home.exists()
    home.mkdir()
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


def test_a_newer_stamp_is_left_intact_and_costs_no_lock(home, monkeypatch):
    """A record a newer writer stamped keeps its bytes, under the lock (a write that raced the snapshot) and, seen in the
    snapshot, without taking the lock on every handshake."""
    import ouroboros.utils as utils

    path = home / served.SERVED_ENGINE_FILE
    newer = json.dumps({"_schema_version": 2, "version": "6.6.3", "build_sha": "c" * 40, "protocol_major": 3,
                        "recorded_at": "2026-12-01T00:00:00+00:00", "added_later": True})
    path.write_text(newer, encoding="utf-8")
    observed = served._valid({"_schema_version": 1, "version": "6.6.9", "build_sha": "f" * 40, "protocol_major": 3,
                              "recorded_at": "2026-12-09T00:00:00+00:00"})
    served._merge(path, observed)
    assert path.read_text(encoding="utf-8") == newer
    monkeypatch.setattr(utils, "json_update_lock", lambda *_a, **_k: pytest.fail("a newer stamp takes no lock"))
    for _ in range(3):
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


# ---- The cold start, the warm attach and the stop (selection, attribution, the kept CLI) -----------------------------

NODE = "24.16.0"
PIN_VERSION, KEPT_VERSION, KEPT_BUILD = "6.6.3", "6.6.4", "d" * 40


class _Child:
    """A spawned engine double that keeps running until it is told otherwise (``code``)."""

    def __init__(self, pid):
        self.pid, self.code = pid, None

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code

    def terminate(self):
        self.code = -15


def _kept_tree(root, version=KEPT_VERSION, build=KEPT_BUILD, **meta):
    tree = root / f"{version}-{build[:12]}"
    for rel in ("dist/claudexord.js", "dist/claudexor.js"):
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text("fixture\n", encoding="utf-8")
    (tree / "managed-runtime.json").write_text(json.dumps({
        "schema_version": 1, "version": version, "build_sha": build, "protocol_major": 3, "archive_sha256": "a" * 64,
        "archive_size": 1, "node_version": NODE, "entrypoint": "dist/claudexord.js",
        "cli_entrypoint": "dist/claudexor.js", "archive_source": "download", **meta}), encoding="utf-8")
    return tree


def _write_record(config_dir, version=KEPT_VERSION, build=KEPT_BUILD, major=3):
    (config_dir / served.SERVED_ENGINE_FILE).write_text(json.dumps({
        "_schema_version": 1, "version": version, "build_sha": build, "protocol_major": major,
        "recorded_at": "2026-12-08T10:00:00+00:00"}), encoding="utf-8")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A rolled-back install: the pin 6.6.3 has no tree or archive here, Claudexor 6.6.4 served this data and its tree
    is kept, both fetchers raise, the engine is stopped. Probes answer from ``world.probes`` by entry; spawns are
    recorded; the next probe after a spawn answers."""
    import ouroboros.platform_layer as platform
    import ouroboros.process_custody as custody
    from ouroboros import claudexor_runtime as runtime
    from ouroboros.gateways.claudexor import DaemonEndpoint
    from tests.test_claudexor_runtime_delivery import _archive, _pin

    data = tmp_path / "data"
    config_dir = data / "claudexor"
    config_dir.mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(owned, "owned_config_dir", lambda: config_dir)
    monkeypatch.setattr(owned, "owned_descriptor_path", lambda: config_dir / "daemon" / "control-api.json")
    monkeypatch.setattr(owned, "verify_owned_home", lambda **_kw: "")
    for name in ("OUROBOROS_CLAUDEXOR_ATTACH_HOME", "OUROBOROS_REVIEW_RUN_CAP_USD", "OUROBOROS_CLAUDEXOR_BIN",
                 "NODE_OPTIONS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [])
    monkeypatch.setattr(platform, "node_distribution_platform", lambda: "linux-x64")
    monkeypatch.setattr(platform, "embedded_node_candidates", lambda base: [pathlib.Path(base) / "node-standalone/bin/node"])
    monkeypatch.setattr(platform, "probe_node_version", lambda path: NODE if pathlib.Path(path).is_file() else "")
    cx = runtime.managed_runtime_root()
    node_root = cx / "node" / f"{NODE}-linux-x64"
    node = node_root / "node-standalone" / "bin" / "node"
    node.parent.mkdir(parents=True)
    node.write_bytes(b"node")
    (node_root / "managed-node.json").write_text(json.dumps({
        "schema_version": 1, "source": "bundle_seed", "version": NODE, "platform": "linux-x64",
        "binary_sha256": "0" * 64}), encoding="utf-8")
    pin = _pin(_archive(tmp_path / "claudexor-6.6.3.tar.gz", cli_entrypoint="dist/claudexor.js"), version=PIN_VERSION,
               cli_entrypoint="dist/claudexor.js")
    manager = runtime.ClaudexorRuntimeManager(pin)
    monkeypatch.setattr(runtime, "get_runtime_manager", lambda: manager)
    tree = _kept_tree(cx)
    state = SimpleNamespace(data=data, config_dir=config_dir, cx=cx, node=node, pin=pin, runtime=manager, tree=tree,
                            entry=str(tree / "dist" / "claudexord.js"), fetched=[], spawned=[], ensures=[], probes={},
                            endpoint=DaemonEndpoint(host="127.0.0.1", port=45700, token="fixture"))
    state.probes[state.entry] = {"version": KEPT_VERSION, "buildSha": KEPT_BUILD,
                                 "launch": {"nodeArgs": ["--max-old-space-size=8192"]}}

    def fetch(what):
        def refuse(artifact, destination, **_kw):
            state.fetched.append(pathlib.Path(destination).name)
            raise runtime.ClaudexorRuntimeError(f"{what}_download_failed", "fixture: nothing is downloaded")
        return refuse

    monkeypatch.setattr(runtime, "fetch_runtime_archive", fetch("runtime"))
    monkeypatch.setattr(runtime, "fetch_node_archive", fetch("runtime_node"))

    real_run = subprocess.run

    def probe(argv, **kwargs):
        if argv[-1] != "--probe":
            return real_run(argv, **kwargs)
        answer = state.probes.get(argv[1])
        assert answer is not None, argv
        return subprocess.CompletedProcess(argv, 0, json.dumps(answer), "")

    monkeypatch.setattr(runtime.subprocess, "run", probe)
    real_ensure = manager.ensure
    monkeypatch.setattr(manager, "ensure", lambda: state.ensures.append(1) or real_ensure())

    def spawn(command, **_kw):
        state.spawned.append(list(command))
        return _Child(424300 + len(state.spawned))

    monkeypatch.setattr(custody, "spawn_supervised", spawn)
    state.daemon = owned.OwnedClaudexorDaemon()
    monkeypatch.setattr(state.daemon, "_classify_liveness", lambda **_kw: (None, "not_provisioned", ""))
    monkeypatch.setattr(state.daemon, "_alive_endpoint", lambda **_kw: state.endpoint if state.spawned else None)
    _write_record(config_dir)
    return state


def _supervisor_rows(data, kind):
    path = data / "logs" / "supervisor.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == kind]


@pytest.mark.parametrize("node_options,heap", [("", ["--max-old-space-size=8192"]),
                                               ("--max-old-space-size=4096", [])])
def test_a_pin_below_the_record_starts_the_verified_kept_build_without_ensure_or_download(world, node_options, heap,
                                                                                         monkeypatch):
    monkeypatch.setenv("NODE_OPTIONS", node_options)
    assert world.daemon.ensure_running() is world.endpoint
    assert world.spawned == [[str(world.node.resolve()), *heap, world.entry]], "that probe's heap, unless NODE_OPTIONS"
    assert world.ensures == [] and world.fetched == [] and not (world.cx / world.pin.install_name).exists()
    attempt = world.daemon._startup_attempt
    assert (attempt["version"], attempt["build_sha"], attempt["source"]) == (KEPT_VERSION, KEPT_BUILD, "preserved")
    [row] = _supervisor_rows(world.data, "claudexor_daemon_fallback_start")
    assert {key: row[key] for key in ("pin_version", "pin_build", "selected_version", "selected_build_sha",
                                      "reason")} == {
        "pin_version": PIN_VERSION, "pin_build": world.pin.build_sha, "selected_version": KEPT_VERSION,
        "selected_build_sha": KEPT_BUILD, "reason": "below_served_engine"}


def _symlinked(world):
    import shutil

    moved = world.tree.parent / "elsewhere"
    shutil.move(str(world.tree), str(moved))
    try:
        world.tree.symlink_to(moved, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem refuses directory links")


@pytest.mark.parametrize("case,warned", [
    ("pin_at_record", False), ("pin_above_record", False), ("another_major", False), ("no_record", False),
    ("symlinked_tree", True), ("bad_metadata", True), ("same_prefix_other_build", True), ("missing_node", True),
    ("corrupt_node_record", True), ("probe_identity_mismatch", True),
])
def test_anything_else_falls_through_to_the_pin_and_downloads_nothing_unpinned(world, case, warned, caplog):
    """The record only adds a candidate: without a verified kept build the pin's own preparation runs (here its fetcher
    refuses, the typed delivery error), nothing of another release is fetched, and a failed verification is said
    once."""
    node_record = world.node.parents[2] / "managed-node.json"
    assert node_record.is_file()
    {"pin_at_record": lambda: _write_record(world.config_dir, version=PIN_VERSION),
     "pin_above_record": lambda: _write_record(world.config_dir, version="6.6.2"),
     "another_major": lambda: _write_record(world.config_dir, major=2),
     "no_record": lambda: (world.config_dir / served.SERVED_ENGINE_FILE).unlink(),
     "symlinked_tree": lambda: _symlinked(world),
     "bad_metadata": lambda: (world.tree / "managed-runtime.json").write_text("{", encoding="utf-8"),
     "same_prefix_other_build": lambda: _write_record(world.config_dir, build="d" * 12 + "e" * 28),
     "missing_node": world.node.unlink,
     "corrupt_node_record": lambda: node_record.write_text("{", encoding="utf-8"),
     "probe_identity_mismatch": lambda: world.probes[world.entry].update(buildSha="e" * 40)}[case]()
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    with caplog.at_level(logging.WARNING, logger=served.__name__), pytest.raises(ClaudexorUnavailable) as refused:
        world.daemon.ensure_running()
    assert refused.value.code in ("runtime_download_failed", "runtime_node_download_failed"), refused.value
    assert world.ensures == [1] and world.spawned == []
    assert world.fetched in (["claudexor-6.6.3.tar.gz"], [world.pin.node_artifacts["linux-x64"].archive_name])
    said = [record for record in caplog.records if "cannot start from its kept copy" in record.getMessage()]
    assert len(said) == (1 if warned else 0), caplog.text


def test_a_kept_probe_answering_undecodable_bytes_is_a_failed_verification_and_the_pin_starts(world, monkeypatch,
                                                                                              caplog):
    """A damaged kept copy whose own ``--probe`` exits 1 with one byte that is not UTF-8 is refused like any other
    failed verification: one WARNING naming the typed probe refusal, then the pin's path (its
    preparation runs and the pin starts); nothing escapes the selection and the kept build is not spawned."""
    real_run, pinned = subprocess.run, ["fixture-pin-node", "fixture-pin-entry"]

    def damaged_probe(argv, **kwargs):  # the real decode path: a real child writes the byte the probe reads
        if argv[-1] != "--probe":
            return real_run(argv, **kwargs)
        return real_run([sys.executable, "-c", "import sys; sys.stderr.buffer.write(bytes([255])); sys.exit(1)"],
                        **kwargs)

    monkeypatch.setattr(subprocess, "run", damaged_probe)
    monkeypatch.setattr(world.runtime, "ensure", lambda: world.ensures.append(1) or pinned)
    with caplog.at_level(logging.WARNING, logger=served.__name__):
        assert world.daemon.ensure_running() is world.endpoint
    assert world.spawned == [pinned] and world.ensures == [1]
    [said] = [record for record in caplog.records if "cannot start from its kept copy" in record.getMessage()]
    assert "runtime_probe_failed" in said.getMessage(), said.getMessage()


def test_an_override_runs_and_its_failure_names_no_managed_build(world, monkeypatch, tmp_path):
    """``OUROBOROS_CLAUDEXOR_BIN`` set: that binary starts (no kept build, no record consulted), and its failed start is
    rowed as the override's, so after unsetting it no surface says the pin or the kept build was refused."""
    from ouroboros.claudexor_startup_failure import start_failure_detail
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    binary = tmp_path / "claudexord"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_CLAUDEXOR_BIN", str(binary))
    monkeypatch.setattr(owned, "_SPAWN_WAIT_SEC", 0.0)
    monkeypatch.setattr(world.daemon, "_alive_endpoint", lambda **_kw: None)
    with pytest.raises(ClaudexorUnavailable):
        world.daemon.ensure_running()
    assert world.spawned == [[str(binary)]] and world.daemon._startup_attempt["source"] == "override"
    world.daemon._proc.code = 1  # it exits without a control descriptor
    monkeypatch.delenv("OUROBOROS_CLAUDEXOR_BIN")
    with pytest.raises(ClaudexorUnavailable):
        world.daemon.ensure_running()
    [row] = _supervisor_rows(world.data, "claudexor_daemon_start_failed")
    assert (row["source"], row["pin_version"], row["pin_build"]) == ("override", "unknown", "unknown")
    detail = start_failure_detail(world.daemon._last_start_failure)
    assert PIN_VERSION not in detail and KEPT_VERSION not in detail and "selected_version=unknown" in detail


def test_the_latch_and_a_panic_stop_a_kept_build_start_exactly_as_a_pin_start(world):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    world.daemon._last_start_failure = {"pin_version": KEPT_VERSION, "pin_build": KEPT_BUILD, "source": "preserved",
                                        "classification": "engine_floor", "exit_code": 1, "exit_signal": None,
                                        "descriptor_written": False, "log_path": "daemon.log", "log_interval": [],
                                        "at": "2026-12-08T10:00:00+00:00"}
    with pytest.raises(ClaudexorUnavailable) as latched:
        world.daemon.ensure_running()
    assert latched.value.code == "daemon_spawn_failed" and world.spawned == []
    world.daemon._last_start_failure = None
    world.daemon._panic_requested = True
    with pytest.raises(ClaudexorUnavailable) as stopped:
        world.daemon.ensure_running()
    assert stopped.value.code == "daemon_start_cancelled" and world.spawned == [] and world.ensures == []


def test_a_record_removed_or_reverted_with_the_folder_starts_the_pin(world):
    """A backup that replaces ``claudexor/`` brings back an older record (or none): the pin is what starts."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    for revert in (lambda: _write_record(world.config_dir, version="6.6.2"),
                   (world.config_dir / served.SERVED_ENGINE_FILE).unlink):
        revert()
        with pytest.raises(ClaudexorUnavailable):
            world.daemon.ensure_running()
    assert world.spawned == [] and len(world.ensures) == 2 and set(world.fetched) == {"claudexor-6.6.3.tar.gz"}


def _serving(world, monkeypatch, version, build):
    def classify(**_kw):
        world.daemon._engine_version, world.daemon._engine_build_sha = version, build
        return world.endpoint, "running", ""

    monkeypatch.setattr(world.daemon, "_classify_liveness", classify)
    monkeypatch.setattr(world.daemon, "_remember_stop_targets", lambda _endpoint: None)


def test_a_live_engine_above_the_pin_is_attached_without_preparing_the_lower_pin(world, monkeypatch):
    _serving(world, monkeypatch, KEPT_VERSION, KEPT_BUILD)
    assert world.daemon.ensure_running() is world.endpoint
    assert world.ensures == [] and world.fetched == [] and world.spawned == []


@pytest.mark.parametrize("record", [False, True], ids=["no record", "record above the pin"])
def test_a_live_engine_below_a_forward_pin_still_stages_it(world, monkeypatch, record):
    """6.6.2 answers under the pin 6.6.3: the attach runs the pin's ``ensure`` as the base did, also when a record of
    6.6.4 (a backup overlay) sits above both: the kept build is a cold start's only, so it
    is never probed on an attach."""
    real_run, probed = subprocess.run, []

    def counted(argv, **kwargs):
        if argv[-1] == "--probe":
            probed.append(argv[1])
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", counted)
    if not record:
        (world.config_dir / served.SERVED_ENGINE_FILE).unlink()
    _serving(world, monkeypatch, "6.6.2", "c" * 40)
    assert world.daemon.ensure_running() is world.endpoint  # its preparation failed: the live engine stays
    assert world.ensures == [1] and world.fetched == ["claudexor-6.6.3.tar.gz"]
    assert probed == [] and world.spawned == [] and (served.read_served() is not None) is record


@pytest.mark.parametrize("home_kind", ["owned", "attached"])
def test_the_wake_never_prepares_a_lower_pin_beside_a_newer_engine(world, monkeypatch, home_kind):
    """'Check accounts' (``/api/claudexor/wake``) is the base's wake again: through the
    real ``ensure_owned_gateway`` it attaches to the kept 6.6.4 serving above the pin, owned or attach-only, and
    prepares nothing: opening Accounts never downloads a lower pin; the remote installer's own press prepares it."""
    import asyncio

    from ouroboros import harness_program_facts
    from ouroboros.gateway import claudexor_accounts as accounts

    _serving(world, monkeypatch, KEPT_VERSION, KEPT_BUILD)
    if home_kind == "attached":
        monkeypatch.setenv("OUROBOROS_CLAUDEXOR_ATTACH_HOME", str(world.config_dir))
        monkeypatch.setattr(owned, "attached_endpoint", lambda _home: world.endpoint)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda **_kw: world.daemon)
    monkeypatch.setattr(world.daemon, "reconcile_rotation", lambda _gateway: None)
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", _Gateway)
    monkeypatch.setattr(_Gateway, "answers", [_body()])
    monkeypatch.setattr(harness_program_facts, "engine_ready", lambda _gateway: None)
    monkeypatch.setattr(accounts, "_status_payload", lambda **_kw: {"daemon": {"state": "running"}})
    assert asyncio.run(accounts.api_claudexor_wake(object())).status_code == 200
    assert world.ensures == [] and world.fetched == [] and world.spawned == []


def test_a_kept_build_on_the_apps_bundled_node_alone_is_one_answer_for_start_standing_and_stop(world, monkeypatch):
    """No managed Node generation, only the app's bundled Node (a seed that failed):
    the start runs the kept build on it, and the standing and the stop's CLI find that Node where the start looks, in
    its order, from files alone; without it nothing is kept, all three agree again."""
    import ouroboros.platform_layer as platform

    world.node.unlink()  # its generation's record stays; the executable is gone
    monkeypatch.delenv("OUROBOROS_PINNED_NODE_CARRIED", raising=False)
    shipped = world.data / "shipped"
    shipped_node = shipped / "node-standalone" / "bin" / "node"
    shipped_node.parent.mkdir(parents=True)
    shipped_node.write_bytes(b"node")
    monkeypatch.setattr(platform, "bundled_resource_bases", lambda: [shipped])
    selected = served.select_daemon_runtime(world.runtime)
    assert (selected.source, selected.command[0]) == ("preserved", str(shipped_node.resolve()))
    _passive(monkeypatch)
    standing = served.engine_standing()
    assert (standing["copy"], standing["next_start"]) == (True, "preserved")
    assert served.kept_cli_command(KEPT_VERSION, KEPT_BUILD) == [str(shipped_node), str(world.tree / "dist/claudexor.js")]
    shipped_node.unlink()
    assert served.engine_standing()["next_start"] == "pin" and served.kept_cli_command(KEPT_VERSION, KEPT_BUILD) == []


@pytest.mark.parametrize("case", ["pin_normal", "pin_recovery_only", "pin_release_other_build", "lower_release"])
def test_only_the_pins_own_normal_service_lowers_a_stale_record(world, monkeypatch, case):
    """Record 6.6.4, pin 6.6.3: the pin's own build answering in normal mode proves this data's floor is
    at or below the pin, so the record follows it down and nothing says the pin cannot start; the pin in recovery
    only, the pin's release under another build, or a lower release prove nothing and leave the record."""
    from ouroboros import context_runtime_facts, engine_pin_policy

    monkeypatch.setattr(engine_pin_policy, "main_on_owned_engine", lambda: True)
    pin_build = world.pin.build_sha
    served.record_served({"pin_normal": _body(version=PIN_VERSION, sha=pin_build),
                          "pin_recovery_only": _body(version=PIN_VERSION, sha=pin_build, servingMode="recovery_only"),
                          "pin_release_other_build": _body(version=PIN_VERSION, sha="e" * 40),
                          "lower_release": _body(version="6.6.2", sha="e" * 40)}[case])
    lowered = case == "pin_normal"
    record = served.read_served()
    assert (record["version"], record["build_sha"]) == ((PIN_VERSION, pin_build) if lowered else (KEPT_VERSION, KEPT_BUILD))
    assert (served.engine_standing()["relation"] == "at_or_above") is lowered
    line = context_runtime_facts._engine_pin_line()
    assert (line == "") is lowered and (lowered or "6.6.3" in line)


def _stopping(world, monkeypatch, version, build):
    answers = iter([(world.endpoint, "running", ""), (None, "stale", "")])

    def classify(**_kw):
        world.daemon._engine_version, world.daemon._engine_build_sha = version, build
        return next(answers)

    monkeypatch.setattr(world.daemon, "_classify_liveness", classify)
    ran = []

    def cli(argv, **_kw):
        ran.append(list(argv))
        receipt = {"ok": True, "stopped": True, "outcome": "exited"}
        return subprocess.CompletedProcess(argv, 0, json.dumps(receipt), "")

    monkeypatch.setattr(owned.subprocess, "run", cli)
    return ran


def test_a_stop_of_the_kept_build_runs_its_own_cli_with_the_pin_absent(world, monkeypatch):
    ran = _stopping(world, monkeypatch, KEPT_VERSION, KEPT_BUILD)
    assert world.daemon.stop_outcome() == "stopped"
    assert ran == [[str(world.node), str(world.tree / "dist" / "claudexor.js"), "daemon", "stop", "--json"]]
    assert not (world.cx / world.pin.install_name).exists()


def test_a_stop_of_the_pins_own_build_keeps_the_pins_cli(world, monkeypatch):
    ran = _stopping(world, monkeypatch, PIN_VERSION, world.pin.build_sha)
    monkeypatch.setattr(world.runtime, "resolve_cli_command", lambda **_kw: ["/fixture/node", "/fixture/pin-cli.js"])
    assert world.daemon.stop_outcome() == "stopped"
    assert ran == [["/fixture/node", "/fixture/pin-cli.js", "daemon", "stop", "--json"]]


# ---- Where the engine stands after going back (the standing, Accounts, the mind, the remote installer) ---------------

def _passive(monkeypatch):
    """No subprocess, probe or engine call may serve a status read or the mind's facts."""
    import ouroboros.platform_layer as platform

    def refuse(*_a, **_k):
        raise AssertionError("a passive read ran a process, a probe or an engine call")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(platform, "probe_node_version", refuse)
    monkeypatch.setattr(owned, "ensure_owned_gateway", refuse)
    monkeypatch.setattr(owned, "read_owned_gateway", refuse)
    monkeypatch.setattr(gateway_mod, "ClaudexorGateway", refuse)


def _standing_case(world, monkeypatch, case):
    import shutil

    if case == "no_copy":
        shutil.rmtree(world.tree)
    elif case == "other_major":
        _write_record(world.config_dir, major=2)
    elif case == "override":
        binary = world.data / "claudexord"
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        monkeypatch.setenv("OUROBOROS_CLAUDEXOR_BIN", str(binary))
    elif case == "at_or_above":
        _write_record(world.config_dir, version=PIN_VERSION)
    elif case == "no_record":
        (world.config_dir / served.SERVED_ENGINE_FILE).unlink()
    elif case == "unreadable":
        (world.config_dir / served.SERVED_ENGINE_FILE).unlink()
        (world.config_dir / served.SERVED_ENGINE_FILE).mkdir()  # exists, cannot be read: no record, nothing said


@pytest.mark.parametrize("case,relation,copy,next_start,said", [
    ("copy", "below", True, "preserved", "; a stopped engine starts again on the kept copy of 6.6.4, a pairing not "
                                         "tested in CI. An update to a version that pins 6.6.4 or newer returns to the "
                                         "tested one."),
    ("no_copy", "below", False, "pin", ". Once the engine stops, 6.6.3 cannot start with the data 6.6.4 used and no "
                                       "copy of 6.6.4 is on this computer: nothing runs on this engine until an update "
                                       "to a version that pins 6.6.4 or newer."),
    ("other_major", "major_differs", False, "pin", " and cannot talk to 6.6.4, which uses another protocol."),
    ("override", "below", True, "override", ". A cold start here runs the binary OUROBOROS_CLAUDEXOR_BIN names "
                                            "instead, which starts only if it is 6.6.4 or newer."),
    ("at_or_above", "at_or_above", False, "pin", None),
    ("no_record", "unknown", False, "pin", None),
    ("unreadable", "unknown", False, "pin", None),
])
def test_the_standing_is_read_from_files_alone_and_said_in_owner_words(world, monkeypatch, case, relation, copy,
                                                                        next_start, said):
    from ouroboros import engine_pin_policy

    _standing_case(world, monkeypatch, case)
    _passive(monkeypatch)
    monkeypatch.setattr(engine_pin_policy, "main_on_owned_engine", lambda: True)
    standing = served.engine_standing()
    assert (standing["relation"], standing["copy"], standing["next_start"]) == (relation, copy, next_start)
    lines = engine_pin_policy.standing_lines(standing)
    if said is None:
        assert lines == []
        return
    first = "Claudexor 6.6.4 served this computer's engine data (recorded 2026-12-08 10:00 UTC). This version " \
            "pins the older 6.6.3"
    assert lines[0].startswith(first + said) and "is serving" not in " ".join(lines)
    main = "Main runs on this engine, so Main does not answer while it cannot start."
    assert (main in lines) is (next_start == "pin"), "Main's dependence is said only where nothing can start"


def test_the_recorded_instant_is_said_to_the_minute_with_its_zone_and_stored_whole(world):
    """The record keeps the instant its writer stamped (microseconds and offset); a person reads it to the minute in
    UTC, in the standing and in the sentence before a move alike. A value that is no instant with its zone is said as
    stored."""
    import re

    from ouroboros import engine_pin_policy

    (world.config_dir / served.SERVED_ENGINE_FILE).unlink()
    served.record_served(_body(version=KEPT_VERSION, sha=KEPT_BUILD))  # the real writer: utc_now_iso()
    stamp = served.read_served()["recorded_at"]
    assert stamp[10] == "T" and stamp.endswith("+00:00"), stamp
    backward = engine_pin_policy.engine_pin_transition(world.pin, (KEPT_VERSION, KEPT_BUILD))
    said = [engine_pin_policy.standing_lines(served.engine_standing())[0],
            engine_pin_policy.engine_pin_lines(backward, served_at=stamp)[0]]
    for sentence in said:
        assert f"(recorded {stamp[:10]} {stamp[11:16]} UTC)" in sentence, sentence
        assert not re.search(r"T\d\d:\d\d:\d\d|\+00:00", sentence), sentence
    assert served.read_served()["recorded_at"] == stamp, "the record keeps its own value"
    for raw in ("yesterday", "2026-12-09T00:00:06"):  # no instant, or one without its zone
        assert f"(recorded {raw})" in engine_pin_policy.engine_pin_lines(backward, served_at=raw)[0]


@pytest.mark.parametrize("rules,policy,role,chat,expected", [
    (False, None, "openai::role", "claudexor::codex=chat", True),
    (True, None, "openai::role", "claudexor::codex=chat", True),
    (True, None, "claudexor::codex=role", "claudexor@build::codex=chat", False),
    (True, None, "claudexor::codex=role", "example (local)", False),
    (True, None, "claudexor::codex=role", "", True),
    (True, {"router": "fixture:route", "rules": "Select a model", "reads": [],
            "evaluator": {"model": "openai::evaluator", "use_local": False}, "default": "other",
            "options": [{"id": "other", "name": "Other", "model": "openai::lead", "use_local": False}]},
     "claudexor::codex=role", "", None),
])
def test_engine_pin_disclosure_reads_the_main_chats_ordinary_choice(monkeypatch, rules, policy, role, chat, expected):
    from ouroboros import config, engine_pin_policy

    reads = []

    def read(*, strict):
        reads.append(strict)
        return {"OUROBOROS_MAIN_CHAT_RULES": rules, "OUROBOROS_MAIN_CHAT_MODEL": chat,
                "OUROBOROS_MODEL_ROUTING": {"policy": policy}, "OUROBOROS_MODEL": role}

    monkeypatch.setattr(config, "load_settings", read)
    assert engine_pin_policy.main_on_owned_engine() is expected
    assert reads == [True]


@pytest.mark.parametrize("case", ["copy", "no_copy"])
def test_accounts_reads_a_stopped_engine_through_the_standing(world, monkeypatch, case):
    """Stopped under a pin below the record: with the kept copy here the projection is ``ready`` naming that build
    (Connect starts it); without it, never ``update_available``, which would install the lower pin. Either way one
    server sentence rides beside it, and the read stays passive."""
    from ouroboros import engine_pin_policy

    other = _kept_tree(world.cx, version="6.6.1", build="b" * 40)  # an unrelated older tree the status would offer
    assert other.is_dir()
    _standing_case(world, monkeypatch, case)
    monkeypatch.setattr(engine_pin_policy, "main_on_owned_engine", lambda: None)
    _passive(monkeypatch)
    status = world.daemon.status_dict()
    runtime = status["runtime"]
    assert runtime["state"] != "update_available" and status["engine_standing"]
    if case == "copy":
        assert (runtime["state"], runtime["version"], runtime["build_sha"], runtime["target_version"]) == (
            "ready", KEPT_VERSION, KEPT_BUILD, PIN_VERSION)
    else:
        assert runtime["state"] == "missing" and "no copy of 6.6.4" in status["engine_standing"]
    (world.config_dir / served.SERVED_ENGINE_FILE).unlink()
    plain = world.daemon.status_dict()
    assert plain["runtime"]["state"] == "update_available" and "engine_standing" not in plain, "today's projection"


@pytest.mark.parametrize("case", ["failed_preparation", "override_error", "pin_error", "damaged_pin_tree"])
def test_a_failed_lower_pin_preparation_never_hides_a_running_newer_engine(world, monkeypatch, case):
    """The real ``status_dict`` while the kept 6.6.4 serves above the pin: one failed
    preparation of the lower pin (an offline remote-installer press) leaves ``newer_serving`` and the standing beside
    it, though nothing retries that preparation; an invalid ``OUROBOROS_CLAUDEXOR_BIN``, the pin's own error and a
    damaged pin tree still ask for repair."""
    from ouroboros import claudexor_runtime as runtime, engine_pin_policy

    monkeypatch.setattr(engine_pin_policy, "main_on_owned_engine", lambda: None)
    _serving(world, monkeypatch, KEPT_VERSION, KEPT_BUILD)
    with pytest.raises(runtime.ClaudexorRuntimeError):
        world.runtime.ensure()  # the lower pin's preparation, offline: the manager keeps its error
    assert world.runtime.status(running=True, engine_version=KEPT_VERSION, engine_build_sha=KEPT_BUILD)["last_error"]
    if case == "override_error":
        monkeypatch.setenv("OUROBOROS_CLAUDEXOR_BIN", str(world.data / "no-such-claudexord"))
    elif case == "pin_error":
        broken = runtime.ClaudexorRuntimeManager(None)
        broken._pin_error = broken._last_error = "runtime_pin_invalid: fixture"
        monkeypatch.setattr(runtime, "get_runtime_manager", lambda: broken)
    elif case == "damaged_pin_tree":
        (world.cx / world.pin.install_name).mkdir(parents=True)  # present, without its metadata
    status = world.daemon.status_dict()
    if case == "failed_preparation":
        assert status["runtime"]["state"] == "newer_serving" and status["engine_standing"]
        assert "kept copy of 6.6.4" in status["engine_standing"]
    else:
        assert status["runtime"]["state"] == "error", case


_MIND = """
import json, pathlib, subprocess, sys
from ouroboros import config
config.DATA_DIR = pathlib.Path(sys.argv[1])
from ouroboros import claudexor_daemon, claudexor_runtime, context_runtime_facts, platform_layer
from ouroboros.gateways import claudexor as wire

def refuse(*_args, **_kwargs):
    raise AssertionError("the mind's facts called the engine or a process")

claudexor_daemon.ensure_owned_gateway = claudexor_daemon.read_owned_gateway = wire.ClaudexorGateway = refuse
subprocess.run = subprocess.Popen = platform_layer.probe_node_version = refuse
platform_layer.node_distribution_platform = lambda: "linux-x64"
platform_layer.embedded_node_candidates = lambda base: [pathlib.Path(base) / "node-standalone/bin/node"]
claudexor_runtime._MANAGER = claudexor_runtime.ClaudexorRuntimeManager(claudexor_runtime.load_runtime_pin(sys.argv[2]))
fact = context_runtime_facts.vitals_fact(config.DATA_DIR, observed_at="2026-12-08")
print(json.dumps({"engine_pin": (fact or {}).get("engine_pin"), "line": context_runtime_facts.vitals_line(fact)}))
"""


def test_the_minds_engine_pin_fact_comes_from_files_in_a_process_that_never_handshook(world):
    """A fresh process (no handshake, no proven version) with the engine, ``subprocess`` and ``Popen`` failing the
    test: the key is there while this pin is below the recorded release, and absent once it is not."""
    import dataclasses

    pin_file = world.data / "pin.json"
    release = {field.name: getattr(world.pin, field.name) for field in dataclasses.fields(world.pin)}
    release["node_artifacts"] = {key: dataclasses.asdict(value) for key, value in world.pin.node_artifacts.items()}
    pin_file.write_text(json.dumps({"schema_version": 1, "release": release}), encoding="utf-8")

    def mind():
        done = subprocess.run([sys.executable, "-c", _MIND, str(world.data), str(pin_file)], cwd=REPO,
                              capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout.strip().splitlines()[-1])

    below = mind()
    assert below["engine_pin"].startswith("Claudexor 6.6.4 served this computer's engine data (recorded ")
    assert "kept copy of 6.6.4" in below["engine_pin"] and "engine pin Claudexor 6.6.4" in below["line"]
    _write_record(world.config_dir, version=PIN_VERSION)
    assert mind()["engine_pin"] is None


# ---- The remote installer's own press prepares its CLI (Check and Install of a remote engine) -------------------------

def _remote(world, monkeypatch):
    """One saved remote engine; this Mac's CLI runs are recorded (``run_tracked``) and answer Claudexor's JSON for each
    subcommand, as the real ``preflight`` and ``install_engine`` read it."""
    from ouroboros import remote_engines
    from ouroboros.gateway import engine_connections as ec
    from tests.test_remote_placement import _RUNTIME, _SERVER_FACTS, _empty

    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "vps", "ssh_host": "build.invalid"}]))
    for name, value in (("_SHOWN", {}), ("_UNKNOWN_INSTALLS", {}), ("_INSTALLING", set())):
        monkeypatch.setattr(ec, name, value)
    answers = {"preflight": _empty(), "install": json.dumps({
        "ok": True, "outcome": "installed", "destination": "build.invalid", "server": _SERVER_FACTS, "runtime": _RUNTIME})}
    ran = []

    def run_tracked(argv, **_kw):
        ran.append(list(argv))
        return SimpleNamespace(code=0, stdout=answers[argv[argv.index("remote") + 1]].encode("utf-8"))

    monkeypatch.setattr(remote_engines, "run_tracked", run_tracked)
    monkeypatch.setattr(remote_engines, "check", lambda name, **_kw: {"name": name, "ok": False,
                                                                      "code": "remote_engine_not_running"})
    return ec, ran


def _deliverable_pin(world, monkeypatch):
    """The pin's archive arrives (the fixture archive copied where a download lands) and its probe names the pin."""
    import shutil

    from ouroboros import claudexor_runtime as runtime

    def fetch(_pin, destination, **_kw):
        world.fetched.append(pathlib.Path(destination).name)
        pathlib.Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(world.data.parent / "claudexor-6.6.3.tar.gz", destination)
        return pathlib.Path(destination)

    real_run = subprocess.run

    def probe(argv, **kwargs):  # the pin's tree, staged or promoted, answers the pin's identity
        if argv[-1] == "--probe" and argv[1] not in world.probes:
            answer = {"version": PIN_VERSION, "buildSha": world.pin.build_sha}
            return subprocess.CompletedProcess(argv, 0, json.dumps(answer), "")
        return real_run(argv, **kwargs)

    monkeypatch.setattr(runtime, "fetch_runtime_archive", fetch)
    monkeypatch.setattr(subprocess, "run", probe)


def test_a_remote_check_prepares_the_missing_pinned_cli_and_runs_it(world, monkeypatch):
    """The kept 6.6.4 serves above the pin and the pin's tree was pruned: the
    owner's Check of a remote engine prepares this version's pinned CLI itself (one ``ensure``) and runs exactly that
    CLI; the Install that follows finds it present and prepares nothing."""
    from tests.test_remote_placement import _DIGEST

    _serving(world, monkeypatch, KEPT_VERSION, KEPT_BUILD)
    ec, ran = _remote(world, monkeypatch)
    _deliverable_pin(world, monkeypatch)
    cli = [str(world.node), str(world.cx / world.pin.install_name / "dist" / "claudexor.js")]
    seen = ec.preflight("vps")
    assert seen["ok"] is True and seen["state"] == "empty" and seen["digest"] == _DIGEST
    assert world.ensures == [1] and world.fetched == ["claudexor-6.6.3.tar.gz"]
    assert ran == [[*cli, "remote", "preflight", "build.invalid", "--json"]], "the prepared CLI, and only it, ran"
    done = ec.install_engine("vps", _DIGEST)
    assert done["ok"] is True and done["outcome"] == "installed"
    assert world.ensures == [1], "a CLI already present is not prepared again"
    assert ran[-1] == [*cli, "remote", "install", "build.invalid", "--digest", _DIGEST, "--json"]
    assert world.spawned == [], "preparing the installer starts no engine"


@pytest.mark.parametrize("record", [True, False], ids=["below the record", "no record"])
def test_a_preparation_that_fails_is_the_presss_refusal_and_runs_nothing(world, monkeypatch, record):
    """Offline (both fetchers refuse): Check, and an Install whose CLI is gone, are refused typed with what failed and
    the ways that remain; nothing runs on the server. Below the recorded release an update is one of them."""
    from tests.test_remote_placement import _DIGEST

    if not record:
        (world.config_dir / served.SERVED_ENGINE_FILE).unlink()
    ec, ran = _remote(world, monkeypatch)
    refused = ec.preflight("vps")
    assert refused["ok"] is False and refused["code"] == "engine_install_unavailable" and world.ensures == [1]
    message = refused["message"]
    assert message.startswith("The Claudexor installer could not be prepared on this computer: runtime_download_failed: "
                              "fixture: nothing is downloaded. Nothing was run on the server. You can install "
                              "Claudexor separately on the server"), message
    assert ("update Ouroboros to a version that pins Claudexor 6.6.4 or newer" in message) is record
    assert "Check accounts" not in message and "Accounts and keys" not in message
    monkeypatch.setattr(ec, "_SHOWN", {"vps": ("build.invalid", _DIGEST)})  # an install press for a shown check
    install = ec.install_engine("vps", _DIGEST)
    assert install["ok"] is False and install["code"] == "engine_install_unavailable" and world.ensures == [1, 1]
    assert ran == [] and ec._UNKNOWN_INSTALLS == {}, "nothing ran, so nothing is unknown either"


@pytest.mark.parametrize("isolation", ["attach_only", "review_cap"])
def test_an_isolated_review_prepares_no_installer(world, monkeypatch, isolation):
    if isolation == "attach_only":
        monkeypatch.setenv("OUROBOROS_CLAUDEXOR_ATTACH_HOME", str(world.config_dir))
    else:
        monkeypatch.setenv("OUROBOROS_REVIEW_RUN_CAP_USD", "2")
    ec, ran = _remote(world, monkeypatch)
    refused = ec.preflight("vps")
    assert refused["code"] == "engine_install_unavailable" and "an isolated review prepares no engine" in refused[
        "message"]
    assert world.ensures == [] and world.fetched == [] and ran == []
