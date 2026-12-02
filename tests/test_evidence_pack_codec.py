"""Direct codec vetoes and reader regressions for the S5 reduction."""
import builtins
import hashlib
import io
import json
import lzma
import os
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ouroboros import evidence_packer as packer
from ouroboros import evidence_packs as packs
from ouroboros.artifacts import store_actor_source_bytes
from tests._packed_read_probe import count_decoding, count_packed_reads
from tests.test_evidence_packs import _handle_path, _task
from tests.test_evidence_packs import root as root


def _decoder_origins(monkeypatch):
    origins, open_xz = [], lzma.LZMAFile

    def opened(file, *args, **kwargs):
        origins.append(getattr(file, "start", 0) + file.tell())
        return open_xz(file, *args, **kwargs)

    monkeypatch.setattr(lzma, "LZMAFile", opened)
    return origins


def _observe_index(monkeypatch, on_query):
    open_index = packs.open_index

    @contextmanager
    def observed(*args, **kwargs):
        with open_index(*args, **kwargs) as conn:
            def execute(sql, params=()):
                on_query(sql)
                return conn.execute(sql, params)

            yield SimpleNamespace(execute=execute)

    monkeypatch.setattr(packs, "open_index", observed)


def test_pack_uses_stdlib_compressor_and_exactly_one_xz_stream(root, monkeypatch):
    _task(root, "stream", blobs=3)
    # Prime only the platform tier probe: no codec or external helper may run below.
    packs.index_tier(root)
    calls = []
    compressor = lzma.LZMACompressor

    def compress(*args, **kwargs):
        calls.append(kwargs)
        return compressor(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(lzma, "LZMACompressor", compress)
        patch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("codec subprocess"))
        assert packer.run_pass(root)["faults"] == 0
    assert len(calls) == 1
    assert calls[0]["filters"][0]["preset"] == 1
    path = packs.packs_dir(root) / "stream.xz"
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
    raw = decoder.decompress(path.read_bytes())
    assert decoder.eof and decoder.unused_data == b""
    sidecar = json.loads(path.with_suffix(".members.json").read_text())
    assert "xz_frames" not in sidecar
    legacy = compressor(format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, filters=calls[0]["filters"])
    assert path.read_bytes() == legacy.compress(raw) + legacy.flush()
    assert len(raw) == sidecar["raw_total"]
    for member in sidecar["members"]:
        body = raw[member["offset"]:member["offset"] + member["size"]]
        assert len(body) == member["size"] and hashlib.sha256(body).hexdigest() == member["sha256"]


def test_member_at_frame_limit_stays_and_next_byte_starts_new_stream(root, monkeypatch):
    assert packs.XZ_FRAME_BYTES == 4 * 1024**3
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 8)
    # Checkpoint first, then the one-byte blobs in SHA order: A fits exactly, B would be byte nine.
    refs, _ = _task(root, "boundary", blobs=2, payloads=[b"A", b"B"], handle=b"1234567")
    assert packer.run_pass(root)["faults"] == 0
    path = packs.packs_dir(root) / "boundary.xz"
    packed = path.read_bytes()
    first = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
    assert first.decompress(packed) == b"1234567A" and first.eof
    second_start = len(packed) - len(first.unused_data)
    assert packs.read_sidecar(path.with_suffix(".members.json"))["xz_frames"] == [[0, 0], [8, second_start]]
    origins = _decoder_origins(monkeypatch)
    assert packs.blob_bytes(root, refs[1]) == b"B"
    assert origins == [second_start]


def test_reader_ascending_backward_and_replaced_pack_cursors(root):
    _, _ = _task(root, "cursor", blobs=2)
    packer.run_pass(root)
    sidecar = packs.read_sidecar(packs.packs_dir(root) / "cursor.members.json")
    path = packs.packs_dir(root) / "cursor.xz"
    expected = lzma.decompress(path.read_bytes())
    reader = packs._PackReader(str(path))

    def read(offset, size):
        chunks = []
        reader.read_at(offset, size, chunks.append)
        return b"".join(chunks)

    for member in [*sidecar["members"], sidecar["members"][0]]:
        assert read(member["offset"], member["size"]) == expected[member["offset"]:member["offset"] + member["size"]]
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(lzma.compress(b"replacement"))
    if os.name == "nt":
        # Windows cannot replace our open file. Keep the cached identity so the
        # next read must still notice replacement and reopen its stale cursor.
        reader._stream.close()
    replacement.replace(path)
    assert read(0, 11) == b"replacement"
    with pytest.raises(packs.EvidenceCorrupt, match="evidence_corrupt"):
        read(0, 12)


@pytest.mark.parametrize("lookup", ["task", "sha", "anchor"])
def test_cold_late_member_decodes_only_its_frame(root, monkeypatch, lookup):
    task = "addressed"
    prefix = b"p" * ((256 if lookup == "anchor" else 120) << 10)
    bodies = [b"a" * (20 << 10), b"b" * (30 << 10), b"c" * (40 << 10)]
    refs, first = _task(root, task, blobs=len(bodies), payloads=bodies, handle=prefix)
    if lookup == "anchor":
        ref = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="z-checkpoint",
                                       data=bodies[-1], extension="md")
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 128 << 10)
    assert packer.run_pass(root)["faults"] == 0
    if lookup == "anchor":
        sidecar = packs.read_sidecar(packs.packs_dir(root) / f"{task}.members.json")
        assert [m["path"] for m in sidecar["members"][:2]] == [first["path"], ref["path"]]
        assert sidecar["xz_frames"][1][0] == len(prefix)
        origins = _decoder_origins(monkeypatch)
    reads = count_packed_reads(monkeypatch)
    counts = count_decoding(monkeypatch)
    if lookup == "anchor":
        opened = builtins.open

        def refuse_reopen(file, *args, **kwargs):
            assert not str(file).endswith(".xz"), "confined read reopened pack by path"
            return opened(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", refuse_reopen)
        assert packs.handle_info(root, task, ref["path"], anchor=root)["size"] == len(bodies[-1])
        assert counts["starts"] == 0
        got = packs.handle_bytes(root, task, ref["path"], anchor=root)
        assert origins == [sidecar["xz_frames"][1][1]]
    else:
        kwargs = {"task_id": task} if lookup == "task" else {}
        offset = packs.read_position(root, sha256=refs[-1]["sha256"], kind="json", **kwargs)[1]
        assert offset >= len(prefix)
        assert counts["starts"] == 0
        if lookup == "sha":
            monkeypatch.setattr(packs, "read_sidecar", lambda *a, **k: pytest.fail("opened foreign sidecar"))
        got = packs.blob_bytes(root, refs[-1], **kwargs)
        assert reads == {(f"{task}.xz", offset): 1}
    assert got == bodies[-1]
    assert len(got) <= counts["decoded"] < len(prefix)


def test_seekable_pack_keeps_the_forward_cursor(root, monkeypatch):
    task = "forward"
    bodies = [b"a" * (20 << 10), b"b" * (30 << 10), b"c" * (40 << 10)]
    refs, _ = _task(root, task, blobs=len(bodies), payloads=bodies, handle=b"p" * (120 << 10))
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 128 << 10)
    assert packer.run_pass(root)["faults"] == 0
    counts = count_decoding(monkeypatch)
    assert packs.blob_bytes(root, refs[0], task_id=task) == bodies[0]
    starts = counts["starts"]
    assert packs.blob_bytes(root, refs[2], task_id=task) == bodies[2]
    assert counts["starts"] == starts == 1
    assert len(bodies[0]) + len(bodies[2]) <= counts["decoded"] <= sum(map(len, bodies))


def test_sequential_cursor_can_jump_back_to_a_late_frame(root, monkeypatch):
    task = "rewind"
    bodies = [b"a" * (100 << 10), b"b" * (110 << 10), b"c" * (120 << 10)]
    prefix = b"p" * (256 << 10)
    refs, _ = _task(root, task, blobs=3, payloads=bodies, handle=prefix)
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 128 << 10)
    assert packer.run_pass(root)["faults"] == 0
    directory = packs.packs_dir(root)
    sidecar = packs.read_sidecar(directory / f"{task}.members.json")
    late = next(m for m in sidecar["members"] if m["sha256"] == refs[-1]["sha256"])
    # Model a cursor serving an old index without hints, traversing all streams from origin zero.
    assert packs.member_bytes(directory / f"{task}.xz", late) == bodies[-1]
    counts = count_decoding(monkeypatch)
    assert packs.blob_bytes(root, refs[1], task_id=task) == bodies[1]
    assert len(bodies[1]) <= counts["decoded"] < len(prefix)


def test_small_member_rereads_inside_late_frame(root, monkeypatch):
    # The tail outgrows LZMAFile's io.BufferedReader (8 KiB on Python 3.10, 128 KiB on 3.14) and moves it past
    # the member; a shorter tail that only drains the buffer forces the rewind by a CPython seek detail instead.
    task, prefix, tail = "buffered", b"b" * (48 << 10), b"t" * (2 * io.DEFAULT_BUFFER_SIZE)
    first = b"a" * (len(prefix) + len(tail))
    _, first_ref = _task(root, task, blobs=0, handle=first)
    target = b"small record"
    refs = [store_actor_source_bytes(root, task, category="context_checkpoints", source_id=name,
                                     data=data, extension="md")
            for name, data in (("z1", prefix), ("z2", target), ("z3", tail))]
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", len(prefix) + len(target) + len(tail))
    assert packer.run_pass(root)["faults"] == 0
    sidecar = packs.read_sidecar(packs.packs_dir(root) / f"{task}.members.json")
    assert len(sidecar["xz_frames"]) == 2
    assert sidecar["members"][2]["offset"] == sidecar["xz_frames"][1][0] + len(prefix)

    counts = count_decoding(monkeypatch)
    assert packs.handle_bytes(root, task, refs[1]["path"]) == target
    cold = counts.copy()
    assert cold["starts"] == 1 and len(prefix) <= cold["decoded"] < len(first)
    assert packs.handle_bytes(root, task, refs[1]["path"]) == target
    assert counts == cold  # the decoder still has the member in its buffer
    assert packs.handle_bytes(root, task, refs[2]["path"]) == tail
    assert counts["starts"] == 1 and counts["decoded"] > cold["decoded"]  # the same decoder read past the buffer
    counts.update(starts=0, decoded=0)
    assert packs.handle_bytes(root, task, refs[1]["path"]) == target
    assert counts == cold  # out of buffer: rewind to the same compressed frame start
    assert packs.handle_bytes(root, task, first_ref["path"]) == first  # the cursor now ends where frame 2 starts
    counts.update(starts=0, decoded=0)
    assert packs.handle_bytes(root, task, refs[1]["path"]) == target
    assert packs.handle_bytes(root, task, refs[1]["path"]) == target
    assert counts == cold  # from that exact boundary too, the repeat stays in frame 2's buffer


def test_evicted_active_reader_allows_other_pack_to_finish(root, monkeypatch):
    monkeypatch.setattr(packs, "_READERS_MAX", 1)
    busy, other = root / "busy.xz", root / "other.xz"
    busy.write_bytes(lzma.compress(b"busy", preset=0))
    other.write_bytes(lzma.compress(b"other", preset=0))
    entered, release = threading.Event(), threading.Event()
    received = []

    def hold(chunk):
        received.append(chunk)
        entered.set()
        release.wait()

    with ThreadPoolExecutor(max_workers=2) as pool:
        active = pool.submit(packs._reader(busy).read_at, 0, 4, hold)
        try:
            assert entered.wait(5)
            member = {"size": 5, "offset": 0, "sha256": hashlib.sha256(b"other").hexdigest()}
            assert pool.submit(packs.member_bytes, other, member).result(timeout=5) == b"other"
        finally:
            release.set()
        active.result()
    assert received == [b"busy"]


@pytest.mark.parametrize("error,marked", [
    (sqlite3.DatabaseError("database disk image is malformed"), True),
    (sqlite3.OperationalError("no such table: xz_frames"), False),
], ids=["damage", "old-schema"])
def test_failed_frame_query_keeps_verified_placement(root, monkeypatch, error, marked):
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 32)
    refs, _ = _task(root, "optional", blobs=1, handle=b"p" * 64, payloads=[b"record"])
    assert packer.run_pass(root)["faults"] == 0
    failing, seen = packs._FRAME_SQL, []

    def inject(sql):
        seen.append(sql)
        if sql == failing:
            raise error

    _observe_index(monkeypatch, inject)
    origins = _decoder_origins(monkeypatch)
    assert packs.blob_bytes(root, refs[0]) == b"record"
    assert seen == [packs._MEMBER_SQL, packs._FRAME_SQL] and origins == [0]
    assert (packs.packs_dir(root) / packs.DAMAGED_MARK).exists() == marked
    failing = packs._MEMBER_SQL
    with pytest.raises(packs.EvidenceUnavailable):
        packs.blob_bytes(root, refs[0])


def test_index_asks_for_frames_only_on_applicable_content_reads(root, monkeypatch):
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 32)
    small, _ = _task(root, "small", blobs=1, handle=b"s", payloads=[b"plain"])
    framed, _ = _task(root, "framed", blobs=2, handle=b"", payloads=[b"one", b"q" * 64])
    assert packer.run_pass(root)["faults"] == 0
    seen = []
    _observe_index(monkeypatch, seen.append)
    for ref, body in ((small[0], b"plain"), (framed[0], b"one")):
        assert packs.blob_bytes(root, ref) == body
        assert seen == [packs._MEMBER_SQL]
        seen.clear()
    assert packs.read_position(root, sha256=framed[1]["sha256"], kind="json")[1] == 3
    assert seen == [packs._MEMBER_SQL]
    seen.clear()
    packs._READERS.clear()
    origins = _decoder_origins(monkeypatch)
    assert packs.blob_bytes(root, framed[1]) == b"q" * 64
    assert seen == [packs._MEMBER_SQL, packs._FRAME_SQL]
    assert len(origins) == 1 and origins[0] > 0


def test_retained_handle_ignores_member_frame_extension(root, monkeypatch):
    child, task, body = root / "retained", "checkpoint", b"saved checkpoint"
    _, ref = _task(child, task, blobs=0, handle=body)
    assert packer.run_pass(child)["faults"] == 0
    path = packs.packs_dir(child) / f"{task}.members.json"
    sidecar = packs.read_sidecar(path)
    sidecar["members"][0]["frame"] = "annotation"
    path.write_text(json.dumps(sidecar), encoding="utf-8")
    opened = builtins.open

    def confined_only(file, *args, **kwargs):
        assert not str(file).endswith(".xz"), "confined read reopened pack by path"
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", confined_only)
    assert packs.handle_bytes(child, task, ref["path"], anchor=root) == body


def test_read_with_old_index_and_rebuild_restores_acceleration(root, monkeypatch):
    task = "older-index"
    bodies = [b"", b"p" * (3 << 20), b"q" * (4 << 20)]
    refs, _ = _task(root, task, blobs=3, payloads=bodies)
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 2 << 20)
    assert packer.run_pass(root)["faults"] == 0
    with packs.open_index(root, write=True) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
        conn.execute("DROP TABLE xz_frames")  # what an older index builder produces
    counts = count_decoding(monkeypatch)
    assert packs.blob_bytes(root, refs[0]) == b""
    assert packs.blob_bytes(root, refs[-1]) == bodies[-1]
    directory = packs.packs_dir(root)
    assert counts["decoded"] > len(bodies[-1])  # cold with an old index: sequential and correct
    sidecar = packs.read_sidecar(directory / f"{task}.members.json")
    expected_origin = sidecar["xz_frames"][-1][1]  # this fixture's final member is a whole separate stream
    origins = _decoder_origins(monkeypatch)
    packs._READERS.clear()
    assert packs.blob_bytes(root, refs[-1], task_id=task) == bodies[-1]
    counts["decoded"] = 0
    assert packs.blob_bytes(root, refs[-1]) == bodies[-1]  # rewind from the known frame without an index hint
    assert origins == [expected_origin]  # the same LZMAFile rewinds within the known frame
    assert counts["decoded"] == len(bodies[-1])
    (directory / packs.DAMAGED_MARK).touch()
    assert packs.ensure_index(root)["unreadable"] == 0
    packs._READERS.clear()
    counts["decoded"] = 0
    assert packs.blob_bytes(root, refs[-1]) == bodies[-1]
    assert origins[-1] == expected_origin and counts["decoded"] == len(bodies[-1])


@pytest.mark.parametrize("lookup", ["index", "index_negative", "confined"])
def test_bad_seek_hint_preserves_verified_bytes(root, monkeypatch, lookup):
    from ouroboros import confined_files, evidence_xz

    task, late, next_body = "bad-hint", b"l" * (100 << 10), b"n" * (110 << 10)
    prefix = b"p" * ((256 if lookup == "confined" else 90) << 10)
    refs, _ = _task(root, task, blobs=3, payloads=[late, next_body, b"z" * (120 << 10)], handle=prefix)
    if lookup == "confined":
        ref = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="z-checkpoint",
                                       data=late, extension="md")
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 128 << 10)
    assert packer.run_pass(root)["faults"] == 0
    if lookup != "confined":
        sidecar = packs.read_sidecar(packs.packs_dir(root) / f"{task}.members.json")
        first_hint, next_hint, _ = sidecar["xz_frames"][1:]
        wrong_packed = -1 if lookup == "index_negative" else next_hint[1]
        with packs.open_index(root, write=True) as conn:
            conn.execute("DELETE FROM xz_frames WHERE raw_start > ?", (first_hint[0],))
            conn.execute("UPDATE xz_frames SET packed_start=?", (wrong_packed,))
        monkeypatch.setattr(packs, "read_sidecar", lambda *a, **k: pytest.fail("opened foreign sidecar"))
        origins = _decoder_origins(monkeypatch)
        if lookup == "index":
            verify = evidence_xz.verified_bytes

            def verify_without_failed_traceback(*args):
                assert sys.exc_info()[0] is None, "retry retains the rejected member's traceback"
                return verify(*args)

            monkeypatch.setattr(evidence_xz, "verified_bytes", verify_without_failed_traceback)
        assert packs.blob_bytes(root, refs[0]) == late
        assert origins == ([wrong_packed, 0] if lookup == "index" else [0])
        if lookup == "index":
            with packs.open_index(root, write=True) as conn:
                conn.execute("DROP TABLE xz_frames")  # the next lookup cannot supply a fresh mapping
            assert packs.blob_bytes(root, refs[1]) == next_body
    else:
        path = packs.packs_dir(root) / f"{task}.members.json"
        sidecar = packs.read_sidecar(path)
        sidecar["xz_frames"][1][1] += 1
        path.write_text(json.dumps(sidecar), encoding="utf-8")
        open_file, opens = confined_files.open_confined_file, []

        def record(anchor, components, **kwargs):
            if components[-1] == f"{task}.xz":
                opens.append(components)
            return open_file(anchor, components, **kwargs)

        monkeypatch.setattr(confined_files, "open_confined_file", record)
        assert packs.handle_bytes(root, task, ref["path"], anchor=root) == late
        assert len(opens) == 1


@pytest.mark.parametrize("damage", ["raw_offset", "packed_offset", "member_offset", "non_crc64"])
def test_wrong_frame_metadata_or_check_cannot_verify(root, monkeypatch, damage):
    task = "damaged-frame"
    _task(root, task, blobs=2, payloads=[b"p" * 60, b"q" * 80], handle=b"h" * 246)
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 200)
    assert packer.run_pass(root)["faults"] == 0
    directory = packs.packs_dir(root)
    sidecar_path, path = directory / f"{task}.members.json", directory / f"{task}.xz"
    sidecar = packs.read_sidecar(sidecar_path)
    if damage == "raw_offset":
        sidecar["xz_frames"][1][0] -= 1
    elif damage == "packed_offset":
        sidecar["xz_frames"][1][1] -= 1
    elif damage == "member_offset":
        # Inside the second stream; neither the sorted order nor its frame origin changes.
        sidecar["members"][2]["offset"] += 1
    else:
        cut = sidecar["xz_frames"][1][1]
        raw = path.read_bytes()
        changed = raw[:cut] + lzma.compress(lzma.decompress(raw[cut:]), check=lzma.CHECK_CRC32)
        path.write_bytes(changed)
        sidecar.update(packed_total=len(changed), pack_sha256=hashlib.sha256(changed).hexdigest())
    with pytest.raises(packs.EvidenceCorrupt, match="evidence_corrupt"):
        packs.verify_pack(path, sidecar)


def test_unusable_frame_map_allows_read_and_restore_but_cannot_remove_loose(root, monkeypatch):
    task, prefix = "bad-map", b"p" * 512
    refs, first = _task(root, task, blobs=1, payloads=[b"blob"], handle=prefix)
    tail = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="z-checkpoint",
                                    data=b"tail", extension="md")
    monkeypatch.setattr(packs, "XZ_FRAME_BYTES", 200)
    assert packer.run_pass(root)["faults"] == 0
    directory = packs.packs_dir(root)
    sidecar_path = directory / f"{task}.members.json"
    first_path, tail_path = (_handle_path(root, task, ref) for ref in (first, tail))
    assert not first_path.exists() and not tail_path.exists()
    sidecar = packs.read_sidecar(sidecar_path)
    assert sidecar["xz_frames"][1][0] == len(prefix)
    sidecar["xz_frames"] = []
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")

    (directory / packs.DAMAGED_MARK).touch()
    assert packs.ensure_index(root)["unreadable"] == 0
    assert packs.blob_bytes(root, refs[0]) == b"blob"
    assert packs.pending_restore_bytes(root) == len(prefix) + len(b"tail")
    assert packs.handle_bytes(root, task, tail["path"]) == b"tail"
    assert packs.restore_checkpoint_handles(root)["handles"] == 2
    with pytest.raises(packs.EvidenceCorrupt, match="invalid XZ frame map"):
        packs.pack_task(root, task)
    assert first_path.read_bytes() == prefix and tail_path.read_bytes() == b"tail"


@pytest.mark.parametrize("damage", ["wrong_total", "escaped_handle", "overlap"])
def test_invalid_sidecar_structure_refuses_restore_and_preflight(root, damage):
    _task(root, "shape", blobs=1)
    packer.run_pass(root)
    path = packs.packs_dir(root) / "shape.members.json"
    original = path.read_bytes()
    sidecar = json.loads(original)
    if damage == "missing_header":
        del sidecar["pack_sha256"]
    elif damage == "wrong_total":
        sidecar["raw_total"] += 1
    elif damage == "escaped_handle":
        sidecar["members"][0]["path"] = "../../outside.md"
    else:
        sidecar["members"][1]["offset"] = 0
    path.write_text(json.dumps(sidecar), encoding="utf-8")
    for operation in (packs.pending_restore_bytes, packs.restore_checkpoint_handles):
        with pytest.raises(packs.SidecarCorrupt, match="evidence_corrupt"):
            operation(root)
    path.write_bytes(original)
    assert packs.pending_restore_bytes(root) > 0
    assert packs.restore_checkpoint_handles(root)["handles"] == 1
