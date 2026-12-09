"""Regressions for the dispositioned S5 pack and reader findings."""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib

import pytest

from ouroboros import evidence_packs as packs
from ouroboros import observability as obs
from ouroboros.artifacts import store_actor_source_bytes
from tests import _legacy_packs as legacy
from tests.test_evidence_packs import _handle_path, _task
from tests.test_evidence_packs import root as root


@pytest.mark.parametrize("damage", ["{", '{"format_version": 1}', "[]"])
def test_bad_sidecar_refuses_restore_without_hiding_neighbour(root, damage):
    refs, handle = _task(root, "broken", blobs=1)
    other, _ = _task(root, "healthy", blobs=1)
    assert legacy.pack_settled(root)["packed"] == 2
    directory = packs.packs_dir(root)
    original = (directory / "broken.xz").read_bytes()
    sidecar = directory / "broken.members.json"
    intact = sidecar.read_bytes()
    sidecar.write_text(damage, encoding="utf-8")
    for operation in (packs.pending_restore_bytes, packs.restore_checkpoint_handles):
        with pytest.raises(OSError, match="evidence_corrupt"):
            operation(root)
    assert (directory / "broken.xz").read_bytes() == original
    (directory / packs.INDEX_NAME).unlink()  # no cache could vouch for either task's members
    assert packs.blob_bytes(root, other[0], task_id="healthy").startswith(b'{"message"')
    for task in ({"task_id": "broken"}, {}):  # by its task or sha alone: unknown until the pass rebuilds the cache
        with pytest.raises(packs.EvidenceUnavailable):
            packs.blob_bytes(root, refs[0], **task)
    assert not (directory / packs.INDEX_NAME).exists()
    packs.ensure_index(root)  # the pass's rebuild records the sidecar unreadable: then the damage is the answer
    for task in ({"task_id": "broken"}, {}):
        with pytest.raises(OSError, match="evidence_corrupt"):
            packs.blob_bytes(root, refs[0], **task)

    sidecar.write_bytes(intact)
    assert packs.pending_restore_bytes(root) > 0
    assert packs.restore_checkpoint_handles(root)["handles"] >= 1
    assert _handle_path(root, "broken", handle).exists()


@pytest.mark.parametrize("placement", ["missing", "valid", "corrupt_short", "corrupt_same_size"])
def test_presence_reentry_projection_reads_loose_and_packed_source(root, monkeypatch, placement):
    from ouroboros import artifacts
    from ouroboros.presence_continuation import reentry_source_projection

    _task(root, "presence", blobs=1)
    raw = json.dumps({"kind": "presence_reentry", "task_id": "presence", "conversation_key": "room",
                      "history": {"status": "ok", "start": 0, "end": 1}}).encode()
    ref = store_actor_source_bytes(root, "presence", category="context_checkpoints",
                                  source_id="presence-reentry", data=raw, extension="json")
    before = reentry_source_projection(root, "presence", ref["sha256"])
    assert before["complete_sha256"] == ref["sha256"]
    assert legacy.pack_settled(root)["packed"] == 1

    loose = _handle_path(root, "presence", ref)
    assert not loose.exists()
    if placement != "missing":
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_bytes(raw if placement == "valid" else b"bad" if placement == "corrupt_short" else b"x" * len(raw))
    assert reentry_source_projection(root, "presence", ref["sha256"]) == before
    assert packs.handle_info(root, "presence", ref["path"]) == {
        "size": len(raw), "sha256": ref["sha256"], "loose": placement == "valid"}
    assert reentry_source_projection(root, "presence", "0" * 64)["reason"] == "source_unavailable"
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", lambda *a, **k: (_ for _ in ()).throw(OSError("read failed")))
    assert reentry_source_projection(root, "presence", ref["sha256"])["reason"] == "source_unreadable"


def test_blob_byte_cap_bounds_loose_reads_and_refuses_oversize_pack_before_decode(root, monkeypatch):
    raw = b'{"body": "' + b"x" * 10000 + b'"}'
    refs, _ = _task(root, "bounded", blobs=1, payloads=[raw])
    no_size = {key: value for key, value in refs[0].items() if key != "size"}
    sizes = []
    original_read = gzip.GzipFile.read

    def read(stream, size=-1):
        sizes.append(size)
        return original_read(stream, size)

    with monkeypatch.context() as patch:
        patch.setattr(gzip.GzipFile, "read", read)
        with pytest.raises(ValueError, match="byte limit"):
            obs.read_blob_ref(root, no_size, max_bytes=100, raw_bytes=True)
    assert sizes and all(0 <= size <= 101 for size in sizes)
    assert obs.read_blob_ref(root, no_size, max_bytes=len(raw), raw_bytes=True) == raw
    with pytest.raises(ValueError, match="size"):
        obs.read_blob_ref(root, no_size)
    assert legacy.pack_settled(root)["packed"] == 1
    with monkeypatch.context() as patch:
        patch.setattr(packs, "member_bytes", lambda *a: pytest.fail("oversize member decoded"))
        with pytest.raises(ValueError, match="byte limit"):
            obs.read_blob_ref(root, no_size, max_bytes=100, raw_bytes=True)
    assert obs.read_blob_ref(root, no_size, max_bytes=len(raw), raw_bytes=True) == raw


def test_unpacker_readme_is_in_wheel_package_data():
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    repo = pathlib.Path(__file__).resolve().parents[1]
    readme = repo / "ouroboros" / "unpack_evidence.README.md"
    assert readme.is_file()
    with (repo / "pyproject.toml").open("rb") as config_file:
        package_data = tomllib.load(config_file)["tool"]["setuptools"]["package-data"]
    patterns = package_data["ouroboros"]
    assert any(readme in readme.parent.glob(pattern) for pattern in patterns), (
        "a non-editable wheel must include ouroboros/unpack_evidence.README.md"
    )


def test_switch_preflight_refuses_corrupt_sidecar_before_export_or_owner(root, monkeypatch):
    from ouroboros import store, store_import, store_switch

    _task(root, "switch", blobs=1)
    assert legacy.pack_settled(root)["packed"] == 1
    sidecar = packs.packs_dir(root) / "switch.members.json"
    original = sidecar.read_bytes()
    sidecar.write_text("{", encoding="utf-8")
    store_import.ensure_current_store(root)
    monkeypatch.setattr(store_switch, "switch_needs", lambda *a: {"handles": True, "money": False, "facts": True})
    monkeypatch.setattr(store_import, "export_facts", lambda *a: pytest.fail("export before corrupt-sidecar refusal"))
    store_switch.record_switch_intent(root, target_sha="example-target", target_ref="example", reason="test", door="ui_rollback")
    report = store_switch.run_switch_seam(root, repo_dir=root, owner=lambda *a: pytest.fail("owner called"))
    assert report["status"] == "refused" and "SidecarCorrupt" in report["reason"]
    with store.open_store(root, write=False) as txn:
        assert txn.phase() == store.PUBLISHED
    sidecar.write_bytes(original)
    assert packs.pending_restore_bytes(root) > 0


@pytest.mark.parametrize("kind", ["txt", "json"])
def test_blob_temporary_copy_failure_outweighs_corruption_until_a_copy_verifies(tmp_path, monkeypatch, kind):
    raw = b'{"fixture":"ordinary synthetic bytes"}' if kind == "json" else b"ordinary synthetic bytes"
    sha = hashlib.sha256(raw).hexdigest()
    loose = tmp_path / "observability" / "blobs" / f"{sha}.{kind}.gz"
    placement = packs.shared_placement_path(tmp_path, sha)
    loose.parent.mkdir(parents=True)
    if kind == "json":
        placement.write_bytes(gzip.compress(raw))
    else:
        loose.write_bytes(gzip.compress(raw))
    expected = PermissionError("temporary local read fault")
    pack = tmp_path / "synthetic.xz"
    member = {"task_id": "a", "generation": 1, "size": len(raw)}
    monkeypatch.setattr(packs, "_placements", lambda *a, after, **kw: [(pack, member)] if after == ("", 0) else [])

    def bad_pack(*args):
        raise packs.EvidenceCorrupt("bad pack")

    monkeypatch.setattr(packs, "member_bytes", bad_pack)
    opened = gzip.open

    def fail_one(path, *args, **kwargs):
        if path in (loose, placement):
            raise expected
        return opened(path, *args, **kwargs)

    ref = {"sha256": sha, "kind": kind, "encoding": "gzip", "size": len(raw)}
    with monkeypatch.context() as patch:
        patch.setattr(gzip, "open", fail_one)
        with pytest.raises(PermissionError) as error:
            packs.blob_bytes(tmp_path, ref)
        assert error.value is expected
        # A successful indexed copy outranks the same temporary loose error.
        patch.setattr(packs, "member_bytes", lambda *a: raw)
        assert packs.blob_bytes(tmp_path, ref) == raw
    # The original copy is readable on retry; genuinely invalid gzip is not a transient filesystem fault.
    assert packs.blob_bytes(tmp_path, ref) == raw
    (placement if kind == "json" else loose).write_bytes(b"bad gzip")
    with pytest.raises(packs.EvidenceCorrupt):
        packs.blob_bytes(tmp_path, ref)


def test_a_verified_packed_size_mismatch_outlasts_an_earlier_uncertain_copy(tmp_path, monkeypatch):
    raw = b"synthetic pack member"
    ref = {"sha256": hashlib.sha256(raw).hexdigest(), "kind": "txt", "encoding": "gzip", "size": len(raw) + 1}
    first, second = tmp_path / "first.xz", tmp_path / "second.xz"
    tried = []

    def locations(*args, after, **kwargs):
        if after == ("", 0):
            return [(first, {"task_id": "a", "generation": 1, "size": len(raw)})]
        if after == ("a", 1):
            return [(second, {"task_id": "b", "generation": 1, "size": len(raw)})]
        pytest.fail("a digest verified against the requested SHA already answered")

    def read(path, member):
        tried.append(path)
        if path == first:
            raise packs.EvidenceUnavailable("one copy cannot be read", reason="damaged")
        assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
        return raw

    monkeypatch.setattr(packs, "_placements", locations)
    monkeypatch.setattr(packs, "member_bytes", read)
    with pytest.raises(packs.EvidenceCorrupt, match="size differs from its ref"):
        packs.blob_bytes(tmp_path, ref)
    assert tried == [first, second]
