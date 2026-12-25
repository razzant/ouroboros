"""Addressed Project writes and their existing crash/recovery witness."""

import hashlib
import json
import os
import stat
import sys
import time
from unittest.mock import patch

import pytest

from ouroboros import artifact_storage, dialogue_store, platform_layer, project_registry_recovery as recovery
from ouroboros import projects_registry as registry, utils

EARLY = "2026-12-10T18:31:14.123456+00:00"
MESSAGE = "2026-12-11T18:31:14.123456+00:00"
LATE = "2026-12-12T18:31:14.123456+00:00"


def _seed(root, count=20, *, pinned=False):
    recovery.initialize_new_root(root)
    data = {"_schema_version": 2, "projects": [
        {"id": f"room-{index:04}", "chat_id": 100_000_000 + index, "name": "Синтетический проект",
         "working_dir": "", "lifecycle": "active", "routing_generation": 0,
         "routing_incarnation": f"room-incarnation-{index:04}", "created_at": EARLY,
         "last_active_at": EARLY, "visible_revision": 0, "pinned": pinned, "delete_error": ""}
        for index in range(count)]}
    recovery.save(root, data)  # one structural write, not 2,000 registrations
    return recovery.registry_path(root), recovery.witness_path(root)


def _observe_writes(monkeypatch):
    calls, write = [], utils._write_fd_fully

    def record(fd, payload, path):
        if path.name == "projects.json.lock":
            calls.append(("certificate", len(payload)))
        elif path.name.startswith(".projects.json.tmp."):
            calls.append(("primary", len(payload)))
        elif path.name.startswith(".projects.json.committed.tmp."):
            calls.append(("witness", len(payload)))
        return write(fd, payload, path)

    monkeypatch.setattr(utils, "_write_fd_fully", record)
    return calls


def _staged_copy(source, target):
    # Failure-path double only. It does not measure or pretend to implement reflinks.
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(source.read_bytes())
    return True


def _use_copy_double(monkeypatch, path):
    if os.name == "nt" or recovery._released_proof(path) is None:
        pytest.skip("requires a certified POSIX writer")
    monkeypatch.setattr(platform_layer, "IS_MACOS", True)
    monkeypatch.setattr(artifact_storage, "clone_file", _staged_copy)


def _require_native_clone(root):
    if sys.platform != "darwin":
        pytest.skip("requires a real Darwin reflink")
    scratch = root / "source-for-clone-probe"
    scratch.write_bytes(b"probe")
    if not artifact_storage.clone_file(scratch, root / "test-volume-probe"):
        pytest.skip("test volume does not clone")


def _assert_bound(path, witness):
    raw = path.read_bytes()
    assert witness.read_bytes() == raw
    info = witness.stat()
    assert not os.path.samestat(path.stat(), info)
    if os.name == "nt":
        # Windows chmod controls only the read-only flag. Check the requested mode at staging below.
        assert not info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
    else:
        assert stat.S_IMODE(info.st_mode) == 0o600
    proof = recovery._released_proof(path)
    assert proof is not None
    assert proof["digest"] == hashlib.sha256(raw).hexdigest()
    assert proof["primary"] == recovery._stamp(path)
    assert proof["copy"] == recovery._stamp(witness)
    return raw


@pytest.mark.parametrize("count", [20, 2_000])
@pytest.mark.skipif(sys.platform != "darwin", reason="requires a real Darwin reflink")
def test_native_cell_commit_writes_field_and_certificate_only(tmp_path, monkeypatch, record_property, count):
    path, witness = _seed(tmp_path, count)
    _require_native_clone(tmp_path)
    original = _assert_bound(path, witness)
    assert len(original) > 4_096  # at both scales whole-registry writes are distinguishable
    native, clones = artifact_storage.clone_file, []

    def observe_clone(source, target):
        result = native(source, target)
        assert result and artifact_storage._may_share(target) is True
        clones.append(target.name)
        return result

    monkeypatch.setattr(artifact_storage, "clone_file", observe_clone)
    monkeypatch.setattr(registry, "utc_now_iso", lambda: LATE)
    calls = _observe_writes(monkeypatch)
    project = f"room-{count - 1:04}"
    operations = [
        ("touch", lambda: registry.touch_project(tmp_path, project), "last_active_at", LATE, len(json.dumps(LATE))),
        ("older_stamp", lambda: registry.update_project(tmp_path, project, last_active_at=EARLY),
         "last_active_at", EARLY, len(json.dumps(EARLY))),
        ("pin", lambda: registry.update_project(tmp_path, project, pinned=True), "pinned", True, len(b"true ")),
        ("unpin", lambda: registry.update_project(tmp_path, project, pinned=False), "pinned", False, len(b"false")),
    ]
    for label, invoke, field, value, size in operations:
        before = json.loads(path.read_bytes())
        calls.clear()
        clones.clear()
        start = time.perf_counter_ns()
        invoke()
        record_property(f"{label}_{count}_ns", time.perf_counter_ns() - start)
        assert len(clones) == 2
        assert calls[:2] == [("primary", size), ("witness", size)]
        assert len(calls) == 3 and calls[2][0] == "certificate" and calls[2][1] < 2048
        record_property(f"{label}_{count}_bytes", sum(n for _, n in calls))
        before["projects"][-1][field] = value
        assert json.loads(_assert_bound(path, witness)) == before
        assert registry.get_project(tmp_path, project, strict=True)[field] == value
    assert path.read_bytes() == original  # true -> false leaves no incompatible base format behind
    path.unlink()
    recovery.reconcile(tmp_path)
    assert path.read_bytes() == original and recovery.recovery_notice(tmp_path)


@pytest.mark.parametrize(("native", "count"), [(False, 20), (True, 2_000)], ids=["copy-double", "real-Darwin"])
def test_legacy_neighbour_keeps_addressed_writes_small_and_recoverable(
    tmp_path, monkeypatch, record_property, native, count,
):
    if native:
        _require_native_clone(tmp_path)
    path, witness = _seed(tmp_path, count)
    (tmp_path / "projects" / "legacy-store" / "knowledge").mkdir(parents=True)
    assert registry.reconcile_projects(tmp_path) == 1
    if not native:
        _use_copy_double(monkeypatch, path)
    original = _assert_bound(path, witness)
    expected = json.loads(original)
    legacy = expected["projects"][-1]
    assert legacy["id"] == "legacy-store" and "pinned" not in legacy
    legacy_bytes = utils.machine_json(legacy).encode("utf-8")

    project = "room-0000"
    monkeypatch.setattr(registry, "utc_now_iso", lambda: LATE)
    calls = _observe_writes(monkeypatch)
    operations = [("touch", "last_active_at", LATE, len(json.dumps(LATE))),
                  ("pin", "pinned", True, 5), ("unpin", "pinned", False, 5)]
    for label, field, value, size in operations:
        calls.clear()
        start = time.perf_counter_ns()
        if field == "last_active_at":
            registry.touch_project(tmp_path, project)
        else:
            registry.update_project(tmp_path, project, pinned=value)
        record_property(f"legacy_{label}_{count}_ns", time.perf_counter_ns() - start)
        assert calls[:2] == [("primary", size), ("witness", size)]
        assert len(calls) == 3 and calls[2][0] == "certificate" and calls[2][1] < 2048
        record_property(f"legacy_{label}_{count}_bytes", sum(n for _, n in calls))
        expected["projects"][0][field] = value
        latest = _assert_bound(path, witness)
        assert json.loads(latest) == expected and legacy_bytes in latest

    calls.clear()
    registry.update_project(tmp_path, project, pinned=False)
    registry.touch_project(tmp_path, project)
    assert not calls and latest != original
    path.unlink()
    recovery.reconcile(tmp_path)
    assert path.read_bytes() == witness.read_bytes() == latest
    assert recovery.recovery_notice(tmp_path) == {"kind": "exact_registry_restored"}


@pytest.mark.parametrize(("field", "legacy", "normalized"), [
    ("pinned", 0, False), ("visible_revision", True, 1), ("visible_revision", -1, 0),
], ids=["int-to-bool", "bool-to-int", "other-value"])
def test_addressed_write_falls_back_when_target_needs_normalization(tmp_path, monkeypatch, field, legacy, normalized):
    path, witness = _seed(tmp_path)
    data = json.loads(path.read_bytes())
    data["projects"][0][field] = legacy
    recovery.save(tmp_path, data)
    _use_copy_double(monkeypatch, path)
    monkeypatch.setattr(registry, "utc_now_iso", lambda: LATE)
    calls = _observe_writes(monkeypatch)
    registry.touch_project(tmp_path, "room-0000")
    raw = _assert_bound(path, witness)
    assert calls[:2] == [("primary", len(raw)), ("witness", len(raw))]
    target = json.loads(raw)["projects"][0]
    assert target["last_active_at"] == LATE
    assert type(target[field]) is type(normalized) and target[field] == normalized


@pytest.mark.parametrize("platform_case", ["unsupported", "first_refused", "second_refused"])
@pytest.mark.parametrize("count", [20, 2_000])
def test_no_clone_does_not_add_a_payload_pass(tmp_path, monkeypatch, platform_case, count):
    path, witness = _seed(tmp_path, count, pinned=True)
    probe = []
    monkeypatch.setattr(platform_layer, "IS_MACOS", platform_case != "unsupported" and os.name != "nt")

    def clone(source, target):
        probe.append(target)
        return len(probe) == 1 and platform_case == "second_refused" and _staged_copy(source, target)

    monkeypatch.setattr(artifact_storage, "clone_file", clone)
    qualified = recovery._released_proof(path) is not None
    calls = _observe_writes(monkeypatch)
    with patch.object(recovery, "_staged_bytes", wraps=recovery._staged_bytes) as staging:
        registry.update_project(tmp_path, "room-0000", pinned=False)
    raw = path.read_bytes()
    assert raw == utils.machine_json(json.loads(raw)).encode("utf-8")
    expected = [("primary", len(raw))] + ([("witness", len(raw))] if qualified else [])
    assert [entry for entry in calls if entry[0] != "certificate"] == expected
    if qualified and os.name != "nt":
        assert len(probe) == {"unsupported": 0, "first_refused": 1, "second_refused": 2}[platform_case]
    else:
        assert not probe
    assert all(not staged.exists() for staged in probe), "an unused clone must not outlive fallback"
    if qualified:
        staging.assert_any_call(witness, raw, 0o600)
        assert _assert_bound(path, witness) == raw


def test_legacy_true_pins_need_only_one_layout_rewrite(tmp_path, monkeypatch):
    path, witness = _seed(tmp_path, pinned=True)
    _use_copy_double(monkeypatch, path)
    calls = _observe_writes(monkeypatch)
    registry.update_project(tmp_path, "room-0000", pinned=False)
    assert tuple(label for label, _ in calls) == ("primary", "witness", "certificate")
    assert calls[0][1] == calls[1][1] == len(_assert_bound(path, witness))
    calls.clear()
    registry.update_project(tmp_path, "room-0019", pinned=False)
    assert calls[:2] == [("primary", 5), ("witness", 5)]
    calls.clear()
    registry.update_project(tmp_path, "room-0019", pinned=False)
    assert not calls
    registry.update_project(tmp_path, "room-0019", pinned=True, name="Renamed")
    final = _assert_bound(path, witness)
    assert calls[:2] == [("primary", len(final)), ("witness", len(final))]
    recent = registry.get_project(tmp_path, "room-0019", strict=True)
    assert (recent["pinned"], recent["name"]) == (True, "Renamed")


@pytest.mark.parametrize("native", [False, True], ids=["copy-double", "real-Darwin"])
@pytest.mark.parametrize("after_primary", [False, True], ids=["before-primary", "after-primary"])
def test_interruption_keeps_prior_bytes_or_refuses_stale_recovery(tmp_path, monkeypatch, after_primary, native):
    if native:
        _require_native_clone(tmp_path)
    path, witness = _seed(tmp_path)
    if not native:
        _use_copy_double(monkeypatch, path)
    original = _assert_bound(path, witness)
    with monkeypatch.context() as fault:
        if after_primary:
            real = utils.replace_atomic

            def replace(source, target, **options):
                if target == witness:
                    raise OSError("witness publication interrupted")
                return real(source, target, **options)

            fault.setattr(utils, "replace_atomic", replace)
            registry.update_project(tmp_path, "room-0000", pinned=True)
            assert registry.get_project(tmp_path, "room-0000", strict=True)["pinned"] is True
            assert recovery._released_proof(path) is None
        else:
            write = utils._write_fd_fully

            def write_short(fd, payload, target):
                if target.name.startswith(".projects.json.committed.tmp."):
                    write(fd, payload[:2], target)
                    raise OSError("short staged write")
                return write(fd, payload, target)

            fault.setattr(utils, "_write_fd_fully", write_short)
            with pytest.raises(OSError, match="short staged write"):
                registry.update_project(tmp_path, "room-0000", pinned=True)
            assert _assert_bound(path, witness) == original
    assert witness.read_bytes() == original
    path.unlink()
    recovery.reconcile(tmp_path)
    if after_primary:
        assert not path.exists() and recovery.recovery_notice(tmp_path) is None
    else:
        assert path.read_bytes() == original and recovery.recovery_notice(tmp_path)
        recovery.reconcile(tmp_path)  # repeated startup, with its restore receipt still present
        assert path.read_bytes() == original and witness.read_bytes() == original


def test_old_compatible_writer_reads_new_values_and_wins_on_return(tmp_path, monkeypatch):
    path, witness = _seed(tmp_path)
    _use_copy_double(monkeypatch, path)
    registry.update_project(tmp_path, "room-0000", pinned=True, last_active_at=LATE)
    registry.update_project(tmp_path, "room-0000", pinned=False)
    registry.update_project(tmp_path, "room-0000", pinned=True)
    registry.update_project(tmp_path, "room-0000", pinned=False)
    written = _assert_bound(path, witness)
    recovery.hand_off(tmp_path)
    lock = path.with_suffix(".json.lock")
    fd = platform_layer.acquire_exclusive_file_lock(lock, timeout_sec=0)
    assert fd is not None
    try:
        data = json.loads(path.read_bytes())  # ordinary old JSON reader; no overlay or materialization needed
        assert data["projects"][0]["last_active_at"] == LATE
        assert data["projects"][0]["pinned"] is False
        data["projects"][0]["pinned"] = True
        utils.atomic_write_json(path, data, fsync=True)
        data["projects"][0]["pinned"] = False
        utils.atomic_write_json(path, data, fsync=True)
        assert path.read_bytes() == written  # same old bytes do not restore a past pin or certify the new inode
        data["projects"][0].update(pinned=True, last_active_at=EARLY)
        utils.atomic_write_json(path, data, fsync=True)
    finally:
        platform_layer.release_exclusive_file_lock(lock, fd)
    assert recovery._released_proof(path) is None
    recovery.reconcile(tmp_path)
    latest = _assert_bound(path, witness)
    path.unlink()
    recovery.reconcile(tmp_path)
    assert path.read_bytes() == latest
    assert registry.get_project(tmp_path, "room-0000", strict=True)["last_active_at"] == EARLY
    assert registry.get_project(tmp_path, "room-0000", strict=True)["pinned"] is True


def test_registry_stamp_and_dialogue_activity_keep_distinct_sources(tmp_path, monkeypatch):
    path, witness = _seed(tmp_path)
    _use_copy_double(monkeypatch, path)
    project = registry.get_project(tmp_path, "room-0000", strict=True)
    with dialogue_store.transaction(tmp_path, write=True) as conn:
        dialogue_store.touch_room(conn, project["chat_id"], None, MESSAGE, 1)
    registry.update_project(tmp_path, project["id"], last_active_at=LATE)
    assert registry.projects_summary(tmp_path, project_id=project["id"])[0]["last_active_at"] == LATE
    registry.update_project(tmp_path, project["id"], last_active_at=EARLY)
    saved = _assert_bound(path, witness)
    assert json.loads(saved)["projects"][0]["last_active_at"] == EARLY
    assert registry.projects_summary(tmp_path, project_id=project["id"])[0]["last_active_at"] == MESSAGE


def test_duplicate_reservation_refuses_before_clone_without_rewriting_evidence(tmp_path, monkeypatch):
    path, witness = _seed(tmp_path)
    before = witness.read_bytes()
    data = json.loads(before)
    data["projects"][-1]["chat_id"] = data["projects"][0]["chat_id"]
    utils.atomic_write_json(path, data)
    conflicting = path.read_bytes()
    monkeypatch.setattr(recovery, "_save_cell", lambda *args: pytest.fail("unverified Project identity led to a write"))
    with pytest.raises(ValueError, match="duplicate"):
        registry.update_project(tmp_path, "room-0000", pinned=True)
    assert (path.read_bytes(), witness.read_bytes()) == (conflicting, before)
