"""A dialogue store at ``PACKED_VERSION``: a progress row's line may be one zlib stream (``dialogue_store.body_text``).

No writer in this body packs a row. A later body may, and this one reads such a file exactly, refuses every other BLOB
typed, and gives a stopped copy back to a body that reads text only (``dialogue_unpack``). The packed rows here are
made beside the store, as such a body would leave them: ``zlib.compress`` of the stored line, written in place under a
raised header. The raw byte scrub and the live stand's logical traces withhold such a store, and a dialogue body kept
as bytes under any header, instead of publishing what they cannot read; the scrub also refuses a store the unpack
rewrote, whose free space may still hold compressed bytes.
"""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import pathlib
import shutil
import sqlite3
import sys
import zlib

import pytest

from ouroboros import dialogue_import as di
from ouroboros import dialogue_store as ds
from ouroboros import dialogue_unpack as du
from ouroboros import store
from ouroboros.platform_layer import file_lock_exclusive_nb, file_unlock
from ouroboros.server_entrypoint import SERVER_LOCK_NAME
from tests import _dialogue as dialogue_test

TS = "2026-12-13T10:00:00+00:00"
SECRET = "FAKEfake-packed-dialogue-value-0000000000"
HIDDEN = zlib.compress(json.dumps({"text": SECRET}).encode("utf-8"))  # a body no byte scan reads the secret in


def _step(n: int) -> dict:
    """A progress row whose line is not ASCII, so ``length`` counts bytes, never characters."""
    return {"ts": TS, "type": "send_message", "task_id": "task-a", "is_progress": True, "direction": "out",
            "chat_id": 1, "text": f"шаг {n}: ёмкий итог"}


def _thread_row() -> dict:
    """One arrival with a shareable provider message inside its conversation."""
    return {"ts": TS, "type": "place_arrival", "chat_id": 7, "direction": "in", "place_id": "place-1",
            "text": "new message", "transport": {"provider": "slack", "conversation": {"thread_history": {
                "data": {"messages": [{"text": "earlier message"}]}}}}}


def _raw(root: pathlib.Path):
    """The file itself, past every body's schema gate, with no handle of this process cached over it."""
    store.close_connections()
    return contextlib.closing(sqlite3.connect(ds.path(root)))


def _version(root: pathlib.Path) -> int:
    with _raw(root) as conn:
        return conn.execute("PRAGMA user_version").fetchone()[0]


def _stored(root: pathlib.Path, stream: str = "progress") -> list:
    """``(seq, length, storage type, body)`` of each row as SQLite holds it."""
    with _raw(root) as conn:
        return conn.execute("SELECT seq, length, typeof(body), body FROM dialogue WHERE stream=? ORDER BY seq",
                            (stream,)).fetchall()


def _kinds(root: pathlib.Path) -> list:
    return [kind for _seq, _length, kind, _body in _stored(root)]


def _pack(root: pathlib.Path, seqs=None, *, version: int = ds.PACKED_VERSION, level: int = -1) -> None:
    """Each chosen progress row's stored line as one zlib stream (every row when ``seqs`` is None), the header set.

    The writer's obligation this models: pack only a row stored as exactly ``length`` - 1 bytes of its line, with no
    top-level ``$row_sha256``, as every row appended here is. An imported CRLF or unterminated line and a row
    ``revise_text`` changed keep another length, so a writer leaves them text (``body_text`` refuses them packed)."""
    with _raw(root) as conn:
        for seq, body in conn.execute("SELECT seq, body FROM dialogue WHERE stream='progress'").fetchall():
            if seqs is None or seq in seqs:
                conn.execute("UPDATE dialogue SET body=? WHERE stream='progress' AND seq=?",
                             (zlib.compress(body.encode("utf-8"), level), seq))
        conn.execute(f"PRAGMA user_version = {version}")
        conn.commit()


def _put(root: pathlib.Path, seq: int, blob: bytes) -> None:
    with _raw(root) as conn:
        conn.execute("UPDATE dialogue SET body=? WHERE stream='progress' AND seq=?", (blob, seq))
        conn.commit()


def _by_drive(report: dict) -> dict:
    return {pathlib.Path(drive).resolve(): facts for drive, facts in report["drives"].items()}


# ---- the reader ------------------------------------------------------------------------------------

LINE = ds.encode(_step(0)).encode("utf-8")


def _record(data: bytes, length: int | float, *, stream: str = "progress") -> dict:
    return {"stream": stream, "seq": 7, "length": length, "body": data}


def _packed(raw: bytes, **kwargs) -> dict:
    """``raw`` as one complete zlib stream with ``length`` its bytes + 1: only what ``raw`` holds is wrong."""
    return _record(zlib.compress(raw), len(raw) + 1, **kwargs)


def _raw_deflate(data: bytes) -> bytes:
    deflate = zlib.compressobj(wbits=-15)
    return deflate.compress(data) + deflate.flush()


def _damaged(blob: bytes) -> bytes:
    middle = len(blob) // 2
    return blob[:middle] + bytes([blob[middle] ^ 0xFF]) + blob[middle + 1:]


_REFUSED = {
    "another_stream": _packed(LINE, stream="chat"),
    "a_line_kept_uncompressed": _record(LINE, len(LINE) + 1),
    "gzip_wrapper": _record(gzip.compress(LINE), len(LINE) + 1),
    "raw_deflate": _record(_raw_deflate(LINE), len(LINE) + 1),
    "truncated": _record(zlib.compress(LINE)[:-4], len(LINE) + 1),
    "trailing_byte": _record(zlib.compress(LINE) + b"\x00", len(LINE) + 1),
    "two_streams": _record(zlib.compress(LINE) * 2, len(LINE) + 1),
    "damaged": _record(_damaged(zlib.compress(LINE)), len(LINE) + 1),
    "length_one_short": _record(zlib.compress(LINE), len(LINE)),
    "length_one_long": _record(zlib.compress(LINE), len(LINE) + 2),
    "length_real": _record(zlib.compress(LINE), len(LINE) + 1.5),
    "a_longer_stream": _record(zlib.compress(LINE + b" " * 4096), len(LINE) + 1),
    "a_newline": _packed(LINE + b"\n"),
    "a_crlf_line": _packed(LINE + b"\r"),  # JSON whitespace, yet an exported line would split at it
    "a_bare_carriage_return": _packed(b'{\r"text": "x"}'),
    "empty": _record(b"", 1),
    "json_array": _packed(b'["step"]'),
    "json_string": _packed(b'"step"'),
    "malformed_json": _packed(b'{"text": '),
    "unreadable_nesting": _packed(b'{"nested":' + b"[" * 10_000 + b"0" + b"]" * 10_000 + b"}"),
    "not_utf8": _packed(b'{"text": "\xff"}'),
    "identity_first": _packed(b'{"$row_sha256":"' + b"a" * 64 + b'","text":"x"}'),
    "identity_spaced": _packed(b'{"text": "x" ,  "$row_sha256" :  "' + b"a" * 64 + b'"}'),
}


def test_a_packed_progress_line_reads_back_exactly_from_a_row_and_from_a_page_record():
    for level in (0, 9):
        blob = zlib.compress(LINE, level)
        assert ds.body_text(_record(blob, len(LINE) + 1)) == LINE.decode("utf-8")
        page = {"stream": "progress", "seq": 7, "length": len(LINE) + 1, "body": None, "body_hex": blob.hex().upper()}
        assert ds.body_text(page) == LINE.decode("utf-8"), "``_page`` carries a BLOB as its hex"
    assert ds.body_text({"stream": "chat", "seq": 0, "length": 1, "body": "{}"}) == "{}", "text is the line as stored"


@pytest.mark.parametrize("name", sorted(_REFUSED))
def test_any_other_blob_is_refused_typed_and_never_read_as_a_row(name):
    with pytest.raises(store.StoreLost):
        ds.body_text(_REFUSED[name])


# ---- a mixed store ----------------------------------------------------------------------------------

def test_a_mixed_store_reads_every_row_exactly_and_the_unpack_gives_back_its_lines_and_shared_threads(tmp_path):
    root = tmp_path / "data"
    thread = _thread_row()
    ds.append(root, "chat", thread)
    receipts = [ds.append(root, "progress", _step(n)) for n in range(4)]
    assert receipts[0].seq == 0 and ds.meta(root, ds.SHARED_FROM + "progress") is None, "no mark decides the unpack"
    lines = [body for _seq, _length, _kind, body in _stored(root)]
    chat_body = _stored(root, "chat")[0][3]
    _pack(root, {receipts[0].seq, receipts[2].seq})
    assert _kinds(root) == ["blob", "text", "blob", "text"] and _version(root) == ds.PACKED_VERSION

    expected = [(receipt.seq, receipt.length, ds.decode(line)) for receipt, line in zip(receipts, lines)]
    assert [(row.seq, row.length, row.row) for row in ds.newest(root, "progress", limit=10)] == expected
    assert [(row.seq, row.length, row.row) for row in ds.iter_rows(root, "progress", batch=3)] == expected
    found = ds.rows_at(root, "progress", [receipt.seq for receipt in receipts])
    assert [(found[seq].seq, found[seq].length, found[seq].row) for seq, _length, _row in expected] == expected
    assert ds.row_at(root, "progress", receipts[2].seq).row == ds.decode(lines[2])
    assert dialogue_test.progress_rows(root) == [row for _seq, _length, row in expected]
    assert dialogue_test.chat_rows(root) == [thread], "the thread held by reference still reads whole"

    report = du.unpack_progress(root, batch=1)
    assert report == {"complete": True, "drives": {str(root): {"rows": 2, "version": ds.SHARED_VERSION}}}
    assert [(kind, body) for _seq, _length, kind, body in _stored(root)] == [("text", line) for line in lines]
    assert [(seq, length) for seq, length, _kind, _body in _stored(root)] == [(r.seq, r.length) for r in receipts]
    assert _stored(root, "chat")[0][3] == chat_body, "a row held by reference stays as stored, its parts too"
    assert ds.meta(root, ds.SHARED_FROM + "chat") is not None
    mark = ds.meta(root, du.UNPACKED_KEY)
    assert mark and du.unpack_progress(root)["drives"][str(root)] == {"rows": 0, "version": ds.SHARED_VERSION}
    # The rollback route goes on from here as it does for any store holding a thread by reference.
    di.expand_for_older_body(root)
    assert _version(root) == ds.SCHEMA_VERSION and dialogue_test.chat_rows(root) == [thread]
    assert ds.meta(root, du.UNPACKED_KEY) == mark, "no later run or lowering clears the mark"


def test_an_export_for_an_older_body_writes_each_packed_row_as_its_line(tmp_path):
    root = tmp_path / "data"
    for n in range(3):
        ds.append(root, "progress", _step(n))
    lines = [body for _seq, _length, _kind, body in _stored(root)]
    _pack(root)
    di.export_for_older_body(root)
    assert (root / "logs" / "progress.jsonl").read_bytes() == b"".join(line.encode("utf-8") + b"\n" for line in lines)


def test_a_recutover_continues_an_export_whose_first_progress_row_is_packed(tmp_path):
    root = tmp_path / "data"
    assert di.cutover(root)["first"]
    rows = [_step(n) for n in range(3)]
    first, second = [ds.append(root, "progress", row) for row in rows[:2]]
    end = second.seq + second.length
    _pack(root, {first.seq})
    stored = _stored(root)
    assert first.seq == 0 and stored[0][2] == "blob" and _version(root) == ds.PACKED_VERSION
    assert di.export_for_older_body(root)[str(root)]["progress"]["rows"] == 2
    live = root / "logs" / "progress.jsonl"
    assert live.read_bytes() == b"".join(ds.encode(row).encode("utf-8") + b"\n" for row in rows[:2])
    assert live.stat().st_size == end  # exported offsets and spans match the original coordinates
    dialogue_test.write_segment(live, rows[2:])  # the older body's append never opens the store
    new_line = ds.encode(rows[2])
    new_length = len(new_line.encode("utf-8")) + 1

    report = di.cutover(root)
    # The rotated segment starts under the store's end, without a changed span. It stays there only
    # if _continues_store reads the first (packed) row and recognizes the exported line.
    progress = report["progress"]
    assert not report["first"] and progress["rotated"] and progress["shifted"] == 0
    assert progress["imported"] == {"status": "done", "rows": 3, "bad": 0}
    assert _stored(root) == [*stored, (end, new_length, "text", new_line)]
    assert _version(root) == ds.PACKED_VERSION and dialogue_test.progress_rows(root) == rows
    assert ds.append(root, "progress", _step(3)).seq == end + new_length


def test_budget_charges_the_decompressed_line_of_packed_progress(tmp_path):
    from ouroboros.dialogue_read_budget import ReadBudget

    root = tmp_path / "data"
    older = ds.append(root, "progress", _step(0))
    newest = ds.append(root, "progress", {**_step(1), "text": "ё" * 500})
    _pack(root, {newest.seq})
    assert len(_stored(root)[1][3]) < newest.length
    keys = [("chat_id", 1)]
    exact = ReadBudget(newest.length)
    rows = ds.probe_rows(root, "progress", keys, max_bytes=exact, existing_only=True)
    assert [(r.seq, r.row["text"]) for r in rows] == [(newest.seq, "ё" * 500)] and exact.remaining == 0
    plus_one = ReadBudget(newest.length + 1)
    assert [r.seq for r in ds.probe_rows(root, "progress", keys, max_bytes=plus_one, existing_only=True)] == [
        newest.seq, older.seq]


def test_this_body_writes_text_into_a_packed_store_and_leaves_its_header_to_the_unpack(tmp_path):
    root = tmp_path / "data"
    first = ds.append(root, "progress", _step(0))
    _pack(root)
    assert ds.release_shared_version(root) == ds.PACKED_VERSION, "no mark held, and still no lowering"
    ds.append(root, "progress", _step(1))
    revised = ds.revise_text(root, "progress", first.seq, "шаг 0: исправлено")
    ds.append(root, "chat", _thread_row())  # the store's first row held by reference
    assert ds.meta(root, ds.SHARED_FROM + "chat") == 0
    assert _kinds(root) == ["text", "text"] and _stored(root)[0][1] == first.length, "a revision keeps the span"
    assert ds.row_at(root, "progress", first.seq).row == revised and _version(root) == ds.PACKED_VERSION


def test_an_installed_word_trigger_and_place_indexes_never_read_a_packed_body(tmp_path):
    """An install keeps a trigger and partial expression indexes that read chat bodies as JSON, and ``json_extract``
    of a BLOB raises: a packed progress row revised, unpacked or written beside them never reaches them."""
    from ouroboros import dialogue_word_index as dwi
    from ouroboros import place_arrivals

    root = tmp_path / "data"
    arrival = ds.append(root, "chat", _thread_row())
    first = ds.append(root, "progress", _step(0))
    ds.append(root, "progress", _step(1))
    words = dwi.fts5_available()  # the trigger comes with the postings table, which needs FTS5
    if words:
        dwi._install(root)
    assert place_arrivals._dialogue_indexes(root)
    _pack(root)
    ds.append(root, "progress", _step(2))
    ds.revise_text(root, "progress", first.seq, "шаг 0: исправлено")
    ds.revise_text(root, "chat", arrival.seq, "исправленное сообщение")
    assert _kinds(root) == ["text", "blob", "text"]
    assert du.unpack_progress(root) == {"complete": True, "drives": {str(root): {"rows": 1, "version": ds.SHARED_VERSION}}}
    with _raw(root) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        if words:
            assert conn.execute("SELECT seq FROM dw_dirty").fetchall() == [(arrival.seq,)], "it saw the chat row only"


def test_shared_expansion_ignores_marker_bytes_inside_a_packed_progress_row(tmp_path):
    root = tmp_path / "data"
    thread = _thread_row()
    first = ds.append(root, "progress", thread)
    step = {**_step(0), "details": {"before": 1, ds.ROW_SHA_KEY: "a" * 64}}
    packed = ds.append(root, "progress", step)
    _pack(root, {packed.seq}, level=0)
    blob = _stored(root)[1][3]
    assert b', "$row_sha256": "' in blob
    assert ds.meta(root, ds.SHARED_FROM + "progress") == first.seq

    assert di.expand_for_older_body(root)[str(root)]["progress"] == {"rows": 1}
    assert _version(root) == ds.PACKED_VERSION and _stored(root)[1][3] == blob
    assert ds.row_at(root, "progress", packed.seq).row == packed.row


def test_a_real_sqlite_length_is_typed_by_every_reader_and_never_downgraded(tmp_path):
    root = tmp_path / "data"
    first = ds.append(root, "progress", _step(0))
    _pack(root)
    with _raw(root) as conn:
        conn.execute("UPDATE dialogue SET length = length + 0.5")
        conn.commit()

    assert _stored(root)[0][1] == first.length + 0.5, "SQLite keeps a fraction as REAL"
    # ``newest`` reads the row itself; ``row_at`` and ``iter_rows`` read it from the JSON page (``_page``).
    for read in (lambda: ds.newest(root, "progress", limit=1), lambda: ds.row_at(root, "progress", first.seq),
                 lambda: next(ds.iter_rows(root, "progress"))):
        with pytest.raises(store.StoreLost, match="invalid packed body stream or length"):
            read()
    report = du.unpack_progress(root)
    assert not report["complete"] and "StoreLost:" in report["drives"][str(root)]["error"]
    assert _version(root) == ds.PACKED_VERSION and _kinds(root) == ["blob"]


def test_a_header_above_the_versions_this_body_reads_is_refused_typed(tmp_path):
    root = tmp_path / "data"
    ds.append(root, "progress", _step(0))
    _pack(root, version=ds.PACKED_VERSION + 1)
    with pytest.raises(store.StoreLost, match=f"schema {ds.PACKED_VERSION + 1}"):
        ds.newest(root, "progress", limit=1)
    report = du.unpack_progress(root)
    assert not report["complete"] and f"schema {ds.PACKED_VERSION + 1}" in report["drives"][str(root)]["error"]
    assert _version(root) == ds.PACKED_VERSION + 1 and _kinds(root) == ["blob"]


# ---- the unpack ---------------------------------------------------------------------------------------

def test_a_refused_row_stops_its_batch_and_the_next_run_resumes_to_the_lowered_header(tmp_path):
    root = tmp_path / "data"
    receipts = [ds.append(root, "progress", _step(n)) for n in range(5)]
    lines = [body for _seq, _length, _kind, body in _stored(root)]
    _pack(root)
    _put(root, receipts[3].seq, _damaged(zlib.compress(lines[3].encode("utf-8"))))
    report = du.unpack_progress(root, batch=2)
    error = report["drives"][str(root)]["error"]
    assert not report["complete"] and error.startswith("StoreLost: ") and f"progress:{receipts[3].seq}" in error
    assert _kinds(root) == ["text", "text", "blob", "blob", "blob"], "the batch holding it rolled back whole"
    assert _version(root) == ds.PACKED_VERSION and ds.meta(root, du.UNPACKED_KEY) is None, "a resumable version 4"
    _put(root, receipts[3].seq, zlib.compress(lines[3].encode("utf-8")))
    report = du.unpack_progress(root, batch=2)
    assert report == {"complete": True, "drives": {str(root): {"rows": 3, "version": ds.SHARED_VERSION}}}
    assert [body for _seq, _length, _kind, body in _stored(root)] == lines and ds.meta(root, du.UNPACKED_KEY)
    assert ds.release_shared_version(root) == ds.SCHEMA_VERSION, "no thread held by reference: back to 2"


def test_every_descendant_drive_is_unpacked_and_one_without_a_packed_row_is_lowered_too(tmp_path):
    root = tmp_path / "data"
    ds.append(root, "progress", _step(0))
    _pack(root, set())  # version 4, every row still text
    child = root / "task_drives" / "child-1"
    ds.append(child, "progress", _step(1))
    _pack(child)
    empty = root / "state" / "headless_tasks" / "child-2" / "data"
    ds.ensure(empty)
    _pack(empty)
    report = du.unpack_progress(root)
    assert report["complete"] and _by_drive(report) == {
        root.resolve(): {"rows": 0, "version": ds.SHARED_VERSION},
        child.resolve(): {"rows": 1, "version": ds.SHARED_VERSION},
        empty.resolve(): {"rows": 0, "version": ds.SHARED_VERSION}}
    assert _kinds(child) == ["text"] and all(_version(drive) == ds.SHARED_VERSION for drive in (root, child, empty))


@pytest.mark.parametrize("scratch", ["task_drives", "task_drives/t1/state", "task_drives/t1/task_drives",
                                     "state/headless_tasks/t2/data", "state/headless_tasks/c1/data/state/headless_tasks"])
def test_an_ordinary_file_where_a_layout_would_be_is_task_scratch_beside_every_real_store(tmp_path, scratch):
    """A task keeps its own files in its drive, under any name: an ordinary file named like a layout is no layout,
    and every real store of the tree is still unpacked."""
    root = tmp_path / "data"
    child = root / "state" / "headless_tasks" / "c1" / "data"
    for n, drive in enumerate((root, child)):
        ds.append(drive, "progress", _step(n))
        _pack(drive)
    (root / scratch).parent.mkdir(parents=True, exist_ok=True)
    (root / scratch).write_bytes(b"a task's own file")
    report = du.unpack_progress(root)
    assert report["complete"] and _by_drive(report) == {
        drive.resolve(): {"rows": 1, "version": ds.SHARED_VERSION} for drive in (root, child)}
    assert (root / scratch).read_bytes() == b"a task's own file"


@pytest.mark.parametrize("version", [ds.SCHEMA_VERSION, ds.SHARED_VERSION])
def test_a_blob_in_an_older_store_is_reported_and_never_rewritten(tmp_path, version):
    root = tmp_path / "data"
    ds.append(root, "progress", _step(0))
    _pack(root, version=version)  # no writer leaves this; the command names it and repairs nothing
    before = _stored(root)
    report = du.unpack_progress(root)
    assert not report["complete"] and "a non-TEXT body remains" in report["drives"][str(root)]["error"]
    assert _stored(root) == before and _version(root) == version and ds.meta(root, du.UNPACKED_KEY) is None


# Where a linked name of the copy points: into a neighbouring tree whose ``data`` is a live root.
_LINK_TARGETS = {".": "data", "state": "data/state", "task_drives/child/state": "data/state", "task_drives/child": "data",
                 "state/headless_tasks/child": ".", "state/headless_tasks/child/data": "data"}


@pytest.mark.parametrize(("relative", "hard"), [
    (".", False), ("state", False), ("state/dialog.sqlite", False), ("state/dialog.sqlite", True),
    ("state/dialog.sqlite-wal", False), ("state/dialog.sqlite-shm", True),
    ("state/dialog.sqlite-journal", True), ("state/dialog.lock", True), ("state/server.lock", False),
    ("task_drives/child/state", False), ("task_drives/child", False), ("state/headless_tasks/child", False),
    ("state/headless_tasks/child/data", False),
])
def test_unpack_refuses_links_before_touching_either_store(tmp_path, relative, hard):
    outside, copy = tmp_path / "outside", tmp_path / "copy"
    original = outside / "data"
    ds.append(original, "progress", _step(0))
    _pack(original)
    dest = copy / relative
    has_own_store = relative not in (".", "state", "state/dialog.sqlite")
    if has_own_store:
        ds.append(copy, "progress", _step(1))
        _pack(copy)
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = outside / _LINK_TARGETS.get(relative, f"data/{relative}")
    target_is_directory = source.is_dir()
    if not source.exists():
        source.write_bytes(b"unchanged sidecar")
    before = ds.path(original).read_bytes()
    own_before = ds.path(copy).read_bytes() if has_own_store else None
    sidecar_before = source.read_bytes() if not target_is_directory else None
    try:
        if hard:
            os.link(source, dest)
        else:
            dest.symlink_to(source, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == "nt" and not hard and getattr(exc, "winerror", None) == 1314:
            pytest.skip("creating symlinks requires Windows privilege")
        raise

    assert du.main(["--data-root", str(copy)]) == 2
    assert ds.path(original).read_bytes() == before
    if own_before is not None:
        assert ds.path(copy).read_bytes() == own_before
    if sidecar_before is not None:
        assert source.read_bytes() == sidecar_before


@pytest.mark.parametrize("companion", ["-wal", "-journal", "-shm"])
def test_a_companion_without_its_store_refuses_the_tree_before_any_store_changes(tmp_path, companion):
    root = tmp_path / "data"
    ds.append(root, "progress", _step(0))
    _pack(root)
    orphan = root / "task_drives" / "child" / "state" / f"dialog.sqlite{companion}"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"pages of a store that is gone")
    assert du.main(["--data-root", str(root)]) == 2
    assert _kinds(root) == ["blob"] and _version(root) == ds.PACKED_VERSION


def _cached(under: pathlib.Path) -> list:
    """The stores under UNDER that a pooled handle of this process is still open on."""
    return sorted(name for pool in list(store._CONNECTION_POOLS) for name in pool.entries if name.startswith(str(under)))


def test_each_store_closes_its_handles_before_the_server_lock_goes_after_an_error_too(tmp_path, monkeypatch):
    root = tmp_path / "data"
    child = root / "task_drives" / "child-1"
    for n, drive in enumerate((root, child)):
        ds.append(drive, "progress", _step(n))
        _pack(drive)
    _put(child, 0, _damaged(zlib.compress(ds.encode(_step(1)).encode("utf-8"))))
    held, at_release = du._server_held, []

    @contextlib.contextmanager
    def watched(path):
        with held(path):
            try:
                yield
            finally:
                at_release.append(_cached(tmp_path))

    monkeypatch.setattr(du, "_server_held", watched)
    report = du.unpack_progress(root)
    assert "error" in report["drives"][str(child)] and report["drives"][str(root)]["rows"] == 1
    assert at_release == [[]], "no handle of either store outlives the lock"


@contextlib.contextmanager
def _serving(root: pathlib.Path):
    """A server admitted to ROOT, as its lock says: held the way ``admit_data_root`` holds it for a server's life."""
    path = root / "state" / SERVER_LOCK_NAME
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
    try:
        file_lock_exclusive_nb(fd)
    except OSError:
        os.close(fd)
        raise
    try:
        yield path
    finally:
        file_unlock(fd)
        os.close(fd)


def test_a_root_whose_server_lock_is_held_is_refused_and_the_lock_file_is_never_replaced(tmp_path):
    root = tmp_path / "data"
    for n in range(3):
        ds.append(root, "progress", _step(n))
    _pack(root)
    with _serving(root) as lock:
        identity = os.stat(lock).st_ino
        with pytest.raises(store.StoreBusy):
            du.unpack_progress(root)
        assert du.main(["--data-root", str(root)]) == 2
    assert _kinds(root) == ["blob"] * 3 and _version(root) == ds.PACKED_VERSION
    assert du.unpack_progress(root)["complete"] and _kinds(root) == ["text"] * 3
    assert os.stat(lock).st_ino == identity, "never unlinked or replaced"


@pytest.mark.parametrize("batch", [1, 2**63 - 1])
def test_the_command_reports_in_ascii_through_a_legacy_console_and_creates_nothing_where_no_root_is(tmp_path, batch):
    """Windows opens a redirected stdout in its ANSI code page (cp1252, strict): a report naming a copy in Cyrillic
    and a refusal still arrive whole, as escapes that decode to the exact path."""
    root = tmp_path / "копия"
    for n in range(2):
        ds.append(root, "progress", _step(n))
    _pack(root)
    absent, empty = tmp_path / "нет", tmp_path / "пусто"
    (empty / "state").mkdir(parents=True)
    stdout, stderr = (io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict") for _ in range(2))
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        assert du.main(["--data-root", str(root), "--batch", str(batch)]) == 0
        assert du.main(["--data-root", str(absent)]) == 2 and not absent.exists()
        assert du.main(["--data-root", str(empty)]) == 2 and not ds.path(empty).exists()
        assert du.main(["--data-root", str(root), "--batch", "0"]) == 2
    stdout.flush()
    stderr.flush()
    assert json.loads(stdout.buffer.getvalue().decode("ascii")) == {
        "complete": True, "drives": {str(root): {"rows": 2, "version": ds.SHARED_VERSION}}}
    refusals = [json.loads(line)["refused"] for line in stderr.buffer.getvalue().decode("ascii").splitlines()]
    assert len(refusals) == 3 and absent.name in refusals[0] and empty.name in refusals[1]  # an OSError quotes repr


@pytest.mark.parametrize("batch", [-1, 0, 2**63, 2**63 + 1])
def test_the_command_refuses_an_out_of_range_batch_before_locking_the_root(tmp_path, capsys, batch):
    root = tmp_path / "data"
    ds.append(root, "progress", _step(0))
    _pack(root)
    lock = root / "state" / SERVER_LOCK_NAME
    assert not lock.exists()
    capsys.readouterr()

    assert du.main(["--data-root", str(root), "--batch", str(batch)]) == 2
    out, err = capsys.readouterr()
    assert not out and "between 1 and 9223372036854775807" in json.loads(err)["refused"]
    assert not lock.exists() and _version(root) == ds.PACKED_VERSION and _kinds(root) == ["blob"]


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="POSIX permissions that bind this user")
def test_a_tree_whose_child_drives_cannot_be_listed_is_refused_before_any_drive_changes(tmp_path):
    root = tmp_path / "data"
    ds.append(root, "progress", _step(0))
    _pack(root)
    drives = root / "task_drives"
    ds.append(drives / "child-1", "progress", _step(1))
    store.close_connections()
    drives.chmod(0)
    try:
        with pytest.raises(PermissionError):
            du.unpack_progress(root)
        assert du.main(["--data-root", str(root)]) == 2
    finally:
        drives.chmod(0o755)
    assert _kinds(root) == ["blob"] and _version(root) == ds.PACKED_VERSION, "never read as a tree with no children"


# ---- what publishes a store ---------------------------------------------------------------------------

def _sqlite_at(path: pathlib.Path, build: pathlib.Path, *, version: int, wal_only: bool, body: str | bytes = "{}",
               unpacked: bool = False) -> None:
    """A SQLite file at ``path`` with a store's ``dialogue`` and ``meta`` tables, one progress row holding ``body``,
    the unpack's mark when ``unpacked``, and a header that says ``version``: in the file itself, or only in its
    committed WAL (copied while the writer is open, since closing would checkpoint it into the file)."""
    build.mkdir(parents=True)
    conn = sqlite3.connect(build / path.name)
    try:
        conn.execute("PRAGMA journal_mode=WAL" if wal_only else "PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("CREATE TABLE dialogue (stream TEXT, seq INTEGER, body TEXT)")
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO dialogue VALUES ('progress', 0, ?)", (body,))
        if unpacked:
            conn.execute("INSERT INTO meta VALUES (?, ?)", (du.UNPACKED_KEY, json.dumps(TS)))
        conn.commit()
        conn.execute(f"PRAGMA user_version = {version}")
        conn.commit()
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "-wal") if wal_only else ("",):
            shutil.copyfile(build / (path.name + suffix), path.with_name(path.name + suffix))
    finally:
        conn.close()
    if wal_only:
        assert int.from_bytes(path.read_bytes()[60:64], "big") == 0, "the file alone says nothing of the version"


@pytest.mark.parametrize(("state", "code"), [
    ("packed", 2), ("packed_in_its_wal_only", 2), ("bytes_under_3", 2), ("unpacked", 2), ("unreadable", 2),
    ("unreadable_journal", 2), ("orphan_wal", 2), ("text_only", 0)])
def test_the_raw_scrub_refuses_a_dialogue_store_it_cannot_read_before_writing_a_byte(tmp_path, monkeypatch,
                                                                                     state, code):
    from devtools.benchmarks.terminal_bench import scrub_submission_secrets as scrub

    assert (scrub.PACKED_DIALOGUE_VERSION, scrub.UNPACKED_DIALOGUE_KEY) == (ds.PACKED_VERSION, du.UNPACKED_KEY)
    pack = tmp_path / "job_copy"
    dialogue = pack / "ouroboros-data" / "state" / "dialog.sqlite"
    if state == "unreadable":
        dialogue.parent.mkdir(parents=True)
        dialogue.write_bytes(b"this is not a database, it merely has the name\n")
    elif state == "orphan_wal":
        dialogue.parent.mkdir(parents=True)
        dialogue.with_name("dialog.sqlite-wal").write_bytes(b"still a member of the pack")
    else:
        _sqlite_at(dialogue, tmp_path / "build", wal_only=state == "packed_in_its_wal_only",
                   version=ds.PACKED_VERSION if state.startswith("packed") else ds.SHARED_VERSION,
                   body=HIDDEN if state == "bytes_under_3" else "{}", unpacked=state == "unpacked")
        if state == "unreadable_journal":
            dialogue.with_name("dialog.sqlite-journal").mkdir()
    config = pack / "job" / "config.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"verifier": {"env": {"OPENROUTER_API_KEY": SECRET}}}), encoding="utf-8")
    before = {path: path.read_bytes() for path in pack.rglob("*") if path.is_file()}
    sources = tmp_path / "fake_settings.json"
    sources.write_text(json.dumps({"OPENROUTER_API_KEY": SECRET}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["scrub", "--root", str(pack), "--secrets-from", str(sources)])
    assert scrub.main() == code
    after = {path: path.read_bytes() for path in pack.rglob("*") if path.is_file()}
    if code:
        assert after == before, "nothing was modified"
    else:
        assert SECRET.encode() not in after[config] and after[dialogue] == before[dialogue]


@pytest.mark.parametrize(("version", "body", "withheld"), [
    (ds.SHARED_VERSION, "{}", None), (ds.SHARED_VERSION, HIDDEN, "packed_dialogue"), (0, HIDDEN, "packed_dialogue"),
    (ds.PACKED_VERSION, "{}", "packed_dialogue"), (ds.PACKED_VERSION + 1, "{}", "packed_dialogue"),
    (None, "{}", "unreadable:OSError")])
def test_the_live_traces_withhold_a_dialogue_store_that_may_hold_packed_rows(tmp_path, version, body, withheld):
    from devtools.e2e_live import traces

    root = tmp_path / "data"
    _sqlite_at(root / "state" / "dialog.sqlite", tmp_path / "build", wal_only=version is not None, body=body,
               version=ds.SHARED_VERSION if version is None else version)
    if version is None:
        (root / "state" / "dialog.sqlite-journal").mkdir()
    scratch = tmp_path / "work"
    scratch.mkdir()
    exports, gaps = traces._logical_exports(root, scratch, [], {SECRET: "OPENROUTER_API_KEY"})
    if withheld is None:
        assert gaps == [] and [export["fact"]["path"] for export in exports] == ["state/dialog.sqlite"]
    else:
        assert exports == [] and [(gap["path"], gap["reason"]) for gap in gaps] == [("state/dialog.sqlite", withheld)]
