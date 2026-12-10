"""Regressions for the dispositioned S5 pack and reader findings."""
from __future__ import annotations

import errno
import gzip
import hashlib
import json
import os
import pathlib
import shutil
import sqlite3

import pytest

from ouroboros import evidence_pack_publication as publication
from ouroboros import evidence_packer as packer
from ouroboros import evidence_packs as packs
from ouroboros import observability as obs
from ouroboros.artifacts import store_actor_source_bytes
from tests.test_evidence_packs import _blob, _handle_path, _result, _task
from tests.test_evidence_packs import root as root


@pytest.mark.parametrize("damage", ["{", '{"format_version": 1}', "[]"])
def test_bad_sidecar_refuses_restore_and_packing_without_hiding_neighbour(root, damage):
    refs, handle = _task(root, "broken", blobs=1)
    other, _ = _task(root, "healthy", blobs=1)
    packer.run_pass(root)
    directory = packs.packs_dir(root)
    original = (directory / "broken.xz").read_bytes()
    sidecar = directory / "broken.members.json"
    intact = sidecar.read_bytes()
    sidecar.write_text(damage, encoding="utf-8")
    for operation in (packs.pending_restore_bytes, packs.restore_checkpoint_handles):
        with pytest.raises(OSError, match="evidence_corrupt"):
            operation(root)
    _task(root, "broken", blobs=1, payloads=[b"new evidence"])
    with pytest.raises(OSError, match="evidence_corrupt"):
        packs.pack_task(root, "broken")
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


@pytest.mark.parametrize("occupied", ["pack", "sidecar"])
def test_generation_is_never_reused_while_either_publication_file_exists(root, occupied):
    _task(root, "orphan", blobs=1)
    directory = packs.packs_dir(root)
    directory.mkdir(parents=True)
    path = directory / ("orphan.xz" if occupied == "pack" else "orphan.members.json")
    path.write_bytes(b"occupied generation")
    before = path.read_bytes()
    if occupied == "pack":
        report = packs.pack_task(root, "orphan")
        assert report["generation"] == 2
    else:
        with pytest.raises(OSError, match="evidence_corrupt"):
            packs.pack_task(root, "orphan")
    assert path.read_bytes() == before
    with pytest.raises(FileExistsError):
        packs.write_pack(root, "orphan", 1, packs.loose_members(root, "orphan"))
    assert path.read_bytes() == before


def _write_one(root, task, generation, ref):
    return packs.write_pack(root, task, generation, [{k: ref[k] for k in ("sha256", "kind", "size")}])[0]


def _interrupt_pair(root, task, generation, ref, monkeypatch, *, before_pack=False):
    directory = packs.packs_dir(root)
    real_replace = packs.replace_atomic

    def interrupt(src, dst):
        if not before_pack:
            real_replace(src, dst)
        raise KeyboardInterrupt("writer stopped between durable intent and final map")

    with monkeypatch.context() as patch:
        patch.setattr(packs, "replace_atomic", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _write_one(root, task, generation, ref)
    receipt = publication.Receipt.read(publication.receipt_path(directory, directory / packs.pack_name(task, generation)))
    assert (receipt.task, receipt.generation) == (task, generation)
    return receipt


def test_one_pair_s_refused_rename_never_holds_another_task_s_pack_or_the_pass(root, monkeypatch):
    """A rename another program refuses (a sharing violation outlasting replace_atomic's retries): before the pack is
    final the pair rolls back (no receipt, no temps, generation free); after it the pair keeps its own receipt. A
    later look that still cannot finish it records that pair's fault and packs every other candidate; once the file
    is free a look finishes it, with its rows."""
    _task(root, "first", blobs=1)
    _task(root, "second", blobs=1)
    directory, refused = packs.packs_dir(root), {"first.xz"}
    attempts = []

    def sharing_violation(real):
        def replace(src, dst, *args, **kwargs):
            if pathlib.Path(dst).name in refused:
                attempts.append(pathlib.Path(dst).name)
                raise PermissionError(13, "held by another program")
            return real(src, dst, *args, **kwargs)
        return replace

    # The writer renames through evidence_packs, the sweep's recovery through evidence_packer: refuse both.
    monkeypatch.setattr(packs, "replace_atomic", sharing_violation(packs.replace_atomic))
    monkeypatch.setattr(packer, "replace_atomic", sharing_violation(packer.replace_atomic))
    report = packer.run_pass(root)
    assert (report["faults"], report["packed"]) == (1, 1) and attempts == ["first.xz"]
    assert not publication.pending(directory) and not list(directory.glob(".first.*"))
    assert packs.published_generations(root, "second") and not packs.published_generations(root, "first")

    refused.clear()
    refused.add("first.members.json")
    assert packer.run_pass(root)["faults"] == 1 and publication.pending(directory)  # the pack is final, its map waits
    _task(root, "third", blobs=1)
    attempts.clear()
    report = packer.run_pass(root)
    assert attempts == ["first.members.json"]  # the sweep tried the waiting pair and was refused again
    assert report["status"] == "completed" and packs.published_generations(root, "third")
    assert publication.pending(directory) and not packs.published_generations(root, "first")
    with packs.open_index(root) as conn:
        assert conn.execute("SELECT 1 FROM packs WHERE task_id='third'").fetchone() is not None
    refused.clear()
    packer.run_pass(root)
    assert not publication.pending(directory)
    assert [s["generation"] for s in packs.published_generations(root, "first")] == [1]
    with packs.open_index(root) as conn:
        assert conn.execute("SELECT 1 FROM packs WHERE task_id='first'").fetchone() is not None


def test_a_pair_on_a_renumbered_device_is_held_with_its_files(root, monkeypatch):
    """Equal inode, size and mtime on another device are not proof of the same file: the pair is held with its
    files, never published or removed."""
    ref = _blob(root, b"remounted")
    directory = packs.packs_dir(root)
    receipt = _interrupt_pair(root, "moved", 1, ref, monkeypatch, before_pack=True)
    marker = publication.receipt_path(directory, directory / packs.pack_name("moved", 1))
    task, generation, suffix, stamps = json.loads(marker.read_text(encoding="utf-8"))
    stamps = [[stamp[0] + 1, *stamp[1:]] for stamp in stamps]
    marker.write_text(json.dumps([task, generation, suffix, stamps]), encoding="utf-8")
    temps = [publication.temp_path(directory / name, receipt.suffix)
             for name in (packs.pack_name("moved", 1), packs.sidecar_name("moved", 1))]
    kept = [path.read_bytes() for path in temps]
    packer.finish_publication(root)
    assert not publication.pending(directory) and len(list(directory.glob(".pack-publication-held.*"))) == 1
    assert [path.read_bytes() for path in temps] == kept
    assert not (directory / packs.pack_name("moved", 1)).exists()


def test_a_pack_killed_between_its_renames_and_its_index_rows_keeps_its_receipt_until_they_are_written(root, monkeypatch):
    _task(root, "late", blobs=1)
    directory = packs.packs_dir(root)

    def killed(*args, **kwargs):
        raise KeyboardInterrupt("killed before its index rows")

    with monkeypatch.context() as patch:
        patch.setattr(packs, "index_upsert", killed)
        with pytest.raises(KeyboardInterrupt):
            packs.pack_task(root, "late")
    assert publication.pending(directory) and packs.published_generations(root, "late")
    with packs.open_index(root) as conn:
        assert conn.execute("SELECT 1 FROM packs WHERE task_id='late'").fetchone() is None
    packer.finish_publication(root)
    assert not publication.pending(directory)
    with packs.open_index(root) as conn:
        assert conn.execute("SELECT 1 FROM packs WHERE task_id='late'").fetchone() is not None


def test_sealed_publication_does_not_wait_for_space_blocked_index(root, monkeypatch):
    from ouroboros import evidence_index_retry as index_retry, maintenance, maintenance_jobs

    packer.run_pass(root)
    directory = packs.packs_dir(root)
    # Build a small sealed pair without loose task folders: the receipt alone wakes it.
    ref = _blob(root, b"sealed publication")
    _interrupt_pair(root, "receipt-only", 1, ref, monkeypatch, before_pack=True)
    (directory / packs.DAMAGED_MARK).touch()
    free = shutil.disk_usage(directory).free
    maintenance_jobs.record(root, "evidence_packing", state="pending", quiet=True,
                            terminal=packer.terminal_revision(root),
                            index_retry={"kind": "space", "device": directory.stat().st_dev,
                                         "free": free, "retry_free": free + 1024**3,
                                         "index": index_retry.file_identity(directory / packs.INDEX_NAME)})
    with monkeypatch.context() as patch:
        def no_census(*args, **kwargs):
            pytest.fail("a sealed receipt under a space hold must not rebuild the index")

        patch.setattr(packs, "list_sidecars", no_census)
        assert maintenance.due(root, lane="packing") == ["evidence_packing"]
        assert maintenance.run(root, lane="packing")["jobs"]["evidence_packing"]["state"] == "pending"
        assert maintenance.due(root, lane="packing") == []
    assert not publication.pending(directory)
    assert packs.published_generations(root, "receipt-only")
    assert packs.index_owed(root)  # index debt was not erased along with the receipt


def test_a_usage_segment_the_full_disk_refuses_holds_no_sealed_pair_back(root, monkeypatch):
    """Under a space hold the usage archive runs first; a segment the full disk refuses (ENOSPC) is that segment's
    recorded fault: the sealed pair beside it is still published, the segment stays as it was, and the run ends
    pending with its space witness, no job error."""
    from ouroboros import evidence_index_retry as index_retry, maintenance, maintenance_jobs

    packer.run_pass(root)
    directory = packs.packs_dir(root)
    _interrupt_pair(root, "receipt-only", 1, _blob(root, b"sealed beside a full ledger"), monkeypatch, before_pack=True)
    (directory / packs.DAMAGED_MARK).touch()
    segment = root / packs.USAGE_ARCHIVE_REL / "segment_ep1.jsonl"
    segment.parent.mkdir(parents=True)
    segment.write_bytes(b'{"usd": 1}\n')
    free = shutil.disk_usage(directory).free
    witness = {"kind": "space", "device": directory.stat().st_dev, "free": free, "retry_free": free + 1024**3,
               "index": index_retry.file_identity(directory / packs.INDEX_NAME)}
    maintenance_jobs.record(root, "evidence_packing", state="pending", quiet=True,
                            terminal=packer.terminal_revision(root), index_retry=witness)

    def full(_root, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(packs, "archive_usage_segments", full)
    assert maintenance.run_job(root, "evidence_packing")["state"] == "pending"
    row = maintenance_jobs.job(root, "evidence_packing")
    assert not publication.pending(directory) and packs.published_generations(root, "receipt-only")
    assert segment.read_bytes() == b'{"usd": 1}\n' and packs.index_owed(root)
    assert (row["state"], row["index_retry"]) == ("pending", witness) and "last_error" not in row


def test_a_full_disk_refusing_the_segment_and_every_row_still_finishes_each_sealed_pair(root, monkeypatch):
    """The same full disk refuses the usage segment and every ``storage_pack`` row. Each sealed pair is finished in
    turn all the same (final names, sync, its rebuild debt confirmed, receipt cleared) before a refused row is raised:
    a pair whose receipt is gone is no publication fault. The segment stays, and the run ends pending with its space
    witness and the refused row's error."""
    from ouroboros import evidence_index_retry as index_retry, maintenance, maintenance_jobs

    packer.run_pass(root)
    directory, tasks = packs.packs_dir(root), ("first", "second")
    for task in tasks:
        _interrupt_pair(root, task, 1, _blob(root, f"sealed {task}".encode()), monkeypatch, before_pack=True)
    (directory / packs.DAMAGED_MARK).touch()
    segment = root / packs.USAGE_ARCHIVE_REL / "segment_ep1.jsonl"
    segment.parent.mkdir(parents=True)
    segment.write_bytes(b'{"usd": 1}\n')
    free = shutil.disk_usage(directory).free
    witness = {"kind": "space", "device": directory.stat().st_dev, "free": free, "retry_free": free + 1024**3,
               "index": index_retry.file_identity(directory / packs.INDEX_NAME)}
    maintenance_jobs.record(root, "evidence_packing", state="pending", quiet=True,
                            terminal=packer.terminal_revision(root), index_retry=witness)
    phases = []

    def full(*_args, **kwargs):  # the segment's archive, then each storage_pack row
        phases.append(kwargs.get("phase"))
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(packs, "archive_usage_segments", full)
    monkeypatch.setattr(packs, "record_storage_pack", full)
    with pytest.raises(OSError, match="No space left"):
        maintenance.run_job(root, "evidence_packing")
    row = maintenance_jobs.job(root, "evidence_packing")
    assert not publication.pending(directory) and all(packs.published_generations(root, task) for task in tasks)
    assert phases == [None, "publication_recovered", "publication_recovered"]
    assert segment.read_bytes() == b'{"usd": 1}\n' and packs.index_owed(root)
    assert (row["state"], row["index_retry"], row["last_error"]["class"]) == ("pending", witness, "OSError")


def test_a_sharer_whose_manifests_cannot_be_read_keeps_every_blob_but_not_its_neighbours_pack(root, monkeypatch):
    """A live task whose manifests cannot be read now names blobs no one knows: that pass keeps every loose blob,
    while its completed neighbour is still packed, its checkpoint handle (named by no other task) leaves, and it
    stays owed. Once the manifests read again, the next pass frees the neighbour's own blob and keeps the shared one."""
    shared = json.dumps({"message": {"content": "shared " + "s" * 4000}}).encode()
    own = json.dumps({"message": {"content": "own " + "o" * 4000}}).encode()
    _task(root, "sharer", status="running", blobs=1, payloads=[shared])
    (shared_ref, own_ref), handle = _task(root, "neighbour", blobs=2, payloads=[shared, own])
    refs = packs.manifest_blob_refs

    def refused(r, task):
        if task == "sharer":
            raise PermissionError(13, "held by another program")
        return refs(r, task)

    with monkeypatch.context() as patch:
        patch.setattr(packs, "manifest_blob_refs", refused)
        first = packer.run_pass(root)
    assert (first["packed"], first["kept"], first["unfinished"]) == (1, 2, ["neighbour"]), first
    assert pathlib.Path(shared_ref["path"]).exists() and pathlib.Path(own_ref["path"]).exists()
    assert not _handle_path(root, "neighbour", handle).exists()
    again = packer.run_pass(root, owed=first["unfinished"])
    assert (again["packed"], again["kept"], again["unfinished"]) == (0, 1, []), again
    assert pathlib.Path(shared_ref["path"]).exists() and not pathlib.Path(own_ref["path"]).exists()
    assert packs.blob_bytes(root, own_ref) == own
    assert [side["generation"] for side in packs.published_generations(root, "neighbour")] == [1]


def test_a_full_index_keeps_the_new_pack_s_receipt_and_loose_members_until_room_returns(root, monkeypatch):
    """SQLITE_FULL from SQLite itself while the pass indexes a verified pack (``PRAGMA max_page_count`` on the live
    index): nothing is marked or owed, the archive already indexed still answers by sha with its exact bytes, the new
    pack keeps its receipt and every loose member, and a neighbour whose rows fit packs on. Once room returns the next
    pass writes the pair's rows from that receipt, clears it and only then unlinks; no second generation is written."""
    from tests.test_evidence_index_rebuild import _no_room

    (old,), _ = _task(root, "old", blobs=1)
    old_raw = packs.blob_bytes(root, old)
    packer.run_pass(root)
    assert not pathlib.Path(old["path"]).exists() and packs.blob_bytes(root, old) == old_raw
    raws = [json.dumps({"full": n}).encode() for n in range(80)]  # rows enough to need new index pages
    refs, _ = _task(root, "full", blobs=80, payloads=raws)
    (small,), _ = _task(root, "small", blobs=1, payloads=[b'"a neighbour"'])
    directory = packs.packs_dir(root)
    index, marker = directory / packs.INDEX_NAME, publication.receipt_path(directory, directory / "full.xz")
    with _no_room(monkeypatch, lambda path: path == index):
        first = packer.run_pass(root)
    assert first["unfinished"] == ["full"] and first["faults"] == 1, first
    assert marker.exists() and not packs.index_owed(root) and index.exists()
    assert all(pathlib.Path(ref["path"]).exists() for ref in refs)
    assert [packs.blob_bytes(root, ref) for ref in refs] == raws and packs.blob_bytes(root, old) == old_raw
    assert not pathlib.Path(small["path"]).exists() and packs.blob_bytes(root, small) == b'"a neighbour"'
    again = packer.run_pass(root)
    assert again["unfinished"] == [] and not publication.pending(directory) and not packs.index_owed(root), again
    assert not any(pathlib.Path(ref["path"]).exists() for ref in refs)
    assert [packs.blob_bytes(root, ref) for ref in refs] == raws and packs.blob_bytes(root, old) == old_raw
    assert [side["generation"] for side in packs.published_generations(root, "full")] == [1]


def test_sealed_publication_wakes_a_quiet_job_and_indexes_the_original_map(root, monkeypatch):
    from ouroboros import maintenance, maintenance_jobs

    _result(root, "a")  # a task row, but no calls/handles to make the old discovery path due
    directory = packs.packs_dir(root)
    old, foreign, fresh = (_blob(root, raw) for raw in (b"old", b"foreign", b"fresh"))
    _write_one(root, "a", 1, old)
    _write_one(root, "a.2", 1, foreign)  # consumes the same spelling as a's generation 2
    packs.ensure_index(root)
    terminal = packer.terminal_revision(root)
    maintenance_jobs.record(root, "evidence_packing", state="done", terminal=terminal, census=terminal,
                            body=packer.store_body(root), quiet=True, pending=[])
    row = maintenance_jobs.job(root, "evidence_packing")
    facts = {"revision": row.get("revision")}
    assert not maintenance._packing_due(root, row, facts, child=False)

    receipt = _interrupt_pair(root, "a", 3, fresh, monkeypatch, before_pack=True)
    final_map = directory / packs.sidecar_name("a", 3)
    prepared = publication.temp_path(final_map, receipt.suffix).read_bytes()
    assert maintenance._packing_due(root, row, facts, child=False)
    calls = []
    real_read = packs.read_sidecar
    real_listdir = os.listdir

    def read(path, **kwargs):
        calls.append(path.name)
        return real_read(path, **kwargs)

    def listdir(path=None):
        assert path is None or pathlib.Path(path) != directory, "publication repair listed the packs directory"
        return real_listdir(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "listdir", listdir)
        patch.setattr(packs, "read_sidecar", read)
        patch.setattr(packs, "verify_pack", lambda *args: pytest.fail("publication opened a raw archive"))
        assert maintenance._packing_run(root, lambda: False)["state"] == "done"
        assert calls == [final_map.name]
        assert packer.run_pass(root, since=terminal)["packed"] == 0
        assert calls == [final_map.name]  # no second inspection, not even of the target map
    assert final_map.read_bytes() == prepared
    assert not publication.pending(directory)
    for task, ref, expected in (("a", old, b"old"), ("a.2", foreign, b"foreign"), ("a", fresh, b"fresh")):
        pathlib.Path(ref["path"]).unlink()  # read the real pack, not the test fixture's loose blob
        assert packs.blob_bytes(root, ref, task_id=task) == expected
    assert packs.blob_bytes(root, fresh) == b"fresh"  # recovery inserted the SHA placement, too
    assert [s["generation"] for s in packs.published_generations(root, "a")] == [1, 3]


def test_equal_bytes_under_a_different_inode_do_not_authorize_a_map_or_retirement(root, monkeypatch):
    directory = packs.packs_dir(root)
    body = _blob(root, b"same compressed bytes")
    _result(root, "a")
    _write_one(root, "a", 1, body)
    packs.ensure_index(root)
    receipt = _interrupt_pair(root, "a", 2, body, monkeypatch)
    orphan = directory / packs.pack_name("a", 2)
    loose_map = publication.temp_path(directory / packs.sidecar_name("a", 2), receipt.suffix)
    legacy_temp = directory / ".a.2.xz.tmp.11.22.deadbeef"
    orphan.rename(legacy_temp)  # a completely separate old file, not in the active receipt
    shutil.copyfile(legacy_temp, orphan)  # same digest, new physical identity
    orphan_bytes = orphan.read_bytes()
    original_map = loose_map.read_bytes()
    terminal = packer.terminal_revision(root)

    with monkeypatch.context() as patch:
        patch.setattr(packs, "read_sidecar", lambda *a, **k: pytest.fail("opened a sidecar for an unproven pack"))
        patch.setattr(packs, "verify_pack", lambda *a: pytest.fail("verified an unproven pack"))
        assert packer.run_pass(root, since=terminal)["faults"] == 0
        assert packer.run_pass(root, since=terminal)["faults"] == 0
    assert orphan.read_bytes() == legacy_temp.read_bytes() == orphan_bytes
    assert loose_map.read_bytes() == original_map
    assert not publication.pending(directory)
    assert len(list(directory.glob(".pack-publication-held.*"))) == 1
    assert not (directory / packs.sidecar_name("a.2", 1)).exists()  # occupied homonym got no map
    late = _blob(root, b"later generation")
    _write_one(root, "a", 3, late)
    pathlib.Path(late["path"]).unlink()
    assert packs.blob_bytes(root, late, task_id="a") == b"later generation"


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
    assert packer.run_pass(root)["faults"] == 0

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
    packer.run_pass(root)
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


@pytest.mark.parametrize("kind", ["task", "archive"])
@pytest.mark.parametrize("blocked_name", ["unpack_evidence.py", "README.md"])
def test_unpacker_is_published_before_unlink_and_write_failure_keeps_loose(root, monkeypatch, kind, blocked_name):
    from ouroboros import task_source_store as tss

    if kind == "task":
        refs, handle = _task(root, "manual", blobs=1)
        loose = {pathlib.Path(refs[0]["path"])}
    else:
        source = root / "archive/usage_ledger/segment_ep1.jsonl"
        source.parent.mkdir(parents=True)
        source.write_text('{"attempt_id":"example"}\n', encoding="utf-8")
        loose = {source}
    loose_bytes = {path: path.read_bytes() for path in loose}
    directory = packs.packs_dir(root)
    package = pathlib.Path(packs.__file__).parent
    published_bytes = {
        directory / "unpack_evidence.py": (package / "unpack_evidence.py").read_bytes(),
        directory / "README.md": (package / "unpack_evidence.README.md").read_bytes(),
    }
    original_write, original_unlink, original_path_unlink = packs.write_bytes_atomic, os.unlink, pathlib.Path.unlink
    failure_injected = False

    def fail_publication(path, *args, **kwargs):
        nonlocal failure_injected
        if pathlib.Path(path) == directory / blocked_name:
            failure_injected = True
            raise PermissionError("read-only unpacker destination")
        return original_write(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(packs, "write_bytes_atomic", fail_publication)
        report = packer.run_pass(root)
    assert failure_injected and report["faults"] >= 1
    assert {path: path.read_bytes() for path in loose} == loose_bytes
    if kind == "task":
        assert tss.get_source_info(root, "manual", handle["path"]) is not None

    checked = set()

    def check_publication(path):
        path = pathlib.Path(os.fsdecode(path))
        if path in loose:
            for published_path, expected in published_bytes.items():
                assert published_path.read_bytes() == expected, f"wrong bytes published to {published_path.name}"
            checked.add(path)

    def unlink(path, *args, **kwargs):
        check_publication(path)
        return original_unlink(path, *args, **kwargs)

    def path_unlink(path, *args, **kwargs):
        check_publication(path)
        return original_path_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", unlink)
        patch.setattr(pathlib.Path, "unlink", path_unlink)
        assert packer.run_pass(root)["faults"] == 0
    assert checked == loose
    assert not any(path.exists() for path in loose)
    if kind == "task":
        assert tss.get_source_info(root, "manual", handle["path"]) is None


def test_switch_preflight_refuses_corrupt_sidecar_before_export_or_owner(root, monkeypatch):
    from ouroboros import store, store_import, store_switch

    _task(root, "switch", blobs=1)
    packer.run_pass(root)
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


@pytest.mark.parametrize("fault", ["receipt_read", "index_write"])
def test_unfinished_pair_fault_keeps_its_receipt_and_neighbours_progress(root, monkeypatch, fault):
    refs, _ = _task(root, "first", blobs=1)
    _task(root, "neighbour", blobs=1)
    receipt = _interrupt_pair(root, "first", 1, refs[0], monkeypatch, before_pack=True)
    directory = packs.packs_dir(root)
    marker = publication.receipt_path(directory, directory / "first.xz")
    read, write = publication.Receipt.read, packs.index_upsert
    opened = []

    def read_one(path):
        if fault == "receipt_read" and path == marker:
            opened.append(path)
            raise OSError("receipt temporarily unreadable")
        return read(path)

    def write_one(r, pack, sidecar, **kwargs):
        if fault == "index_write" and pack.name == "first.xz":
            raise sqlite3.OperationalError("database or disk is full")
        return write(r, pack, sidecar, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(publication.Receipt, "read", staticmethod(read_one))
        patch.setattr(packs, "index_upsert", write_one)
        assert not publication.waits_for(directory, "neighbour") and not opened
        report = packer.run_pass(root)
        assert report["status"] == "completed" and "first" in report["unfinished"]
        assert marker.exists() and read(marker) == receipt
        assert packs.published_generations(root, "neighbour") and not publication.waits_for(directory, "neighbour")
    packer.run_pass(root)
    assert not publication.pending(directory) and packs.blob_bytes(root, refs[0])


@pytest.mark.parametrize("stage", ["temps", "receipt", "pack", "map"])
def test_directory_confirmation_failure_keeps_loose_sources_until_recovery(root, monkeypatch, stage):
    from ouroboros import store, task_source_store as tss

    refs, handle = _task(root, "sample", blobs=1)
    directory = packs.packs_dir(root)
    if stage == "temps":  # staged names need their own sync even with an earlier receipt folder
        (directory / publication.RECEIPTS).mkdir(parents=True, exist_ok=True)
    marker = publication.receipt_path(directory, directory / "sample.xz")
    calls = []

    def fail_sync(path):
        calls.append(path)
        raise OSError("directory could not confirm its entries")

    with monkeypatch.context() as patch:
        if stage in {"pack", "map"}:
            def final(path):
                if (directory / "sample.members.json").exists() or stage == "pack":
                    fail_sync(path)
            patch.setattr(packs, "fsync_folder", final)
        else:
            def seal(path):
                if path == (directory if stage == "temps" else marker.parent):
                    fail_sync(path)
            patch.setattr(publication, "fsync_folder", seal)
        with pytest.raises(OSError):
            packs.pack_task(root, "sample")
        assert calls and (_handle_path(root, "sample", handle).is_file() or tss.get_source_info(root, "sample", handle["path"]) is not None) and pathlib.Path(refs[0]["path"]).is_file()
    if stage != "temps":
        receipt = publication.Receipt.read(marker)
        assert receipt and len(receipt.sources(directory / "sample.xz", directory / "sample.members.json")) == 2
        with monkeypatch.context() as patch:
            def refused(path):
                if path == directory:
                    fail_sync(path)
            patch.setattr(packer, "fsync_folder", refused)
            with pytest.raises(store.StoreBusy):
                packs.pack_task(root, "sample")
            assert marker.is_file() and (_handle_path(root, "sample", handle).is_file() or tss.get_source_info(root, "sample", handle["path"]) is not None)
    assert packs.pack_task(root, "sample")["unlinked"] == 2
    assert not marker.exists() and packs.blob_bytes(root, refs[0])


def test_space_and_receipt_lock_release_independently(root, monkeypatch):
    from ouroboros import evidence_index_retry, maintenance, maintenance_jobs, store

    packer.run_pass(root)
    directory = packs.packs_dir(root)
    _interrupt_pair(root, "first", 1, _blob(root, b"waiting"), monkeypatch, before_pack=True)
    (directory / packs.DAMAGED_MARK).touch()
    device = directory.stat().st_dev
    monkeypatch.setattr(evidence_index_retry, "space_on", lambda _p: [device, 0])
    monkeypatch.setattr(packs, "_index_wait", lambda *a: 0)
    witness = {"kind": "space", "device": device, "free": 0, "retry_free": 32,
               "index": evidence_index_retry.file_identity(directory / packs.INDEX_NAME)}
    maintenance_jobs.record(root, "evidence_packing", state="pending", index_retry=witness)
    with monkeypatch.context() as patch:
        patch.setattr(packs, "ensure_index", lambda *_a, **_k: pytest.fail("rebuilt on the full volume"))
        with store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=0):
            assert maintenance.run_job(root, "evidence_packing")["state"] == "pending"
            row = maintenance_jobs.job(root, "evidence_packing")
            assert row["index_retry"] == witness and row["publication_retry"]["kind"] == "lock"
            assert maintenance.due(root, lane="packing") == []
        assert maintenance.due(root, lane="packing") == ["evidence_packing"]
        assert maintenance.run_job(root, "evidence_packing")["state"] == "pending"
        assert not publication.pending(directory) and maintenance.due(root, lane="packing") == []
    monkeypatch.setattr(evidence_index_retry, "space_on", lambda _p: [device, 32])
    assert maintenance.run_job(root, "evidence_packing")["state"] == "done"
    assert not packs.index_owed(root)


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
