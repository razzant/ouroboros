from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest

from ouroboros import utils


def test_iter_jsonl_objects_skips_bad_lines_and_non_dict_by_default(tmp_path):
    from ouroboros.utils import iter_jsonl_objects

    path = tmp_path / "events.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"ok": 1}),
            "not-json",
            json.dumps(["list"]),
            json.dumps({"ok": 2}),
            "",
        ]),
        encoding="utf-8",
    )

    assert list(iter_jsonl_objects(path)) == [{"ok": 1}, {"ok": 2}]
    assert list(iter_jsonl_objects(path, dict_only=False)) == [{"ok": 1}, ["list"], {"ok": 2}]


def test_iter_jsonl_objects_supports_tail_and_max_entries(tmp_path):
    from ouroboros.utils import iter_jsonl_objects

    path = tmp_path / "events.jsonl"
    lines = [json.dumps({"i": i}) + "\n" for i in range(5)]
    path.write_text("".join(lines), encoding="utf-8")

    assert [entry["i"] for entry in iter_jsonl_objects(path, max_entries=2)] == [3, 4]
    tail = len(lines[-1].encode("utf-8")) + 4
    assert [entry["i"] for entry in iter_jsonl_objects(path, tail_bytes=tail)] == [4]
    assert list(iter_jsonl_objects(path, tail_bytes=0)) == []


def test_iter_jsonl_objects_reports_raw_tail_truncation(tmp_path):
    from ouroboros.utils import iter_jsonl_objects

    path = tmp_path / "events.jsonl"
    path.write_text(
        "\n".join([
            json.dumps({"i": 0}),
            "",
            json.dumps({"i": 1}),
            json.dumps({"i": 2}),
        ]) + "\n",
        encoding="utf-8",
    )
    gaps = set()

    rows = list(iter_jsonl_objects(path, max_entries=3, gap_reasons=gaps))

    assert [row["i"] for row in rows] == [1, 2]
    assert gaps == {"max_entries_truncated"}


def test_iter_jsonl_objects_tail_keeps_line_boundary_start(tmp_path):
    from ouroboros.utils import iter_jsonl_objects

    path = tmp_path / "events.jsonl"
    lines = [json.dumps({"i": i}) + "\n" for i in range(3)]
    path.write_bytes("".join(lines).encode("utf-8"))

    tail = len("".join(lines[1:]).encode("utf-8"))
    assert [entry["i"] for entry in iter_jsonl_objects(path, tail_bytes=tail)] == [1, 2]


def test_supervisor_usage_summaries_use_shared_cost_normalizer(tmp_path, monkeypatch):
    from supervisor import state

    monkeypatch.setattr(state, "DRIVE_ROOT", tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "events.jsonl").write_text(
        "\n".join([
            json.dumps({
                "type": "llm_usage", "category": "task", "task_id": "a",
                "model": "m1", "cost": 1.25, "prompt_tokens": 10,
            }),
            json.dumps({
                "type": "llm_usage", "category": "review", "task_id": "b",
                "model": "m2", "usage": {"cost": 0.5}, "completion_tokens": 4,
            }),
        ]),
        encoding="utf-8",
    )

    from ouroboros import usage_store

    usage_store.migrate_from_journal(tmp_path)  # the lifecycle job the server runs before any display
    assert state.budget_breakdown({}) == {"task": 1.25, "review": 0.5}
    assert state.model_breakdown({})["m2"]["cost"] == 0.5
    assert [item["task_id"] for item in state.per_task_cost_summary(max_tasks=2)] == ["a", "b"]


def _short_writes(monkeypatch):
    """Every ``os.write`` the writers issue lands one byte; the file lock's own metadata is written whole."""
    real_write = os.write

    def one_byte_at_a_time(fd, data):
        if bytes(data).startswith(b"pid="):
            return real_write(fd, data)
        return real_write(fd, bytes(data)[:1])

    monkeypatch.setattr(utils.os, "write", one_byte_at_a_time)


def test_every_writer_lands_every_byte_through_short_os_writes(tmp_path, monkeypatch):
    """Audit #15-11/12, #16-6 and the external-audit lane of 8827fd2c: one bare ``os.write`` whose byte count was
    trusted published a truncated file behind a successful rename (the fsync lanes, ``supervisor.state``) and tore
    the record of every authority JSONL stream (``append_jsonl``). Each writer loops until every byte lands
    (``utils._write_fd_fully``). Line coverage cannot see that loop, which runs on every full write too."""
    from supervisor import state as sup_state

    text, data = "short-write survivor \u2713 text", b"short-write survivor bytes"
    state = '{"a": 1, "b": "' + "x" * 300 + '"}\n'
    with monkeypatch.context() as patch:
        _short_writes(patch)
        utils.write_text_atomic(tmp_path / "out.txt", text, fsync=True)
        utils.write_bytes_atomic(tmp_path / "out.dat", data, fsync=True)
        assert utils.append_jsonl(tmp_path / "logs" / "events.jsonl", {"type": "llm_usage", "cost": 1.5}) is True
        sup_state.atomic_write_text(tmp_path / "state.json", state)
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == text
    assert (tmp_path / "out.dat").read_bytes() == data
    lines = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [{"type": "llm_usage", "cost": 1.5}]
    assert (tmp_path / "state.json").read_bytes() == state.encode("utf-8")


def test_append_jsonl_writes_one_compact_line_that_keeps_every_value(tmp_path):
    """A row takes no separator spaces (``utils.machine_json``); every value, the key order and the text inside strings stay."""
    row = {"type": "tool_call", "args": {"cmd": "echo a, b: c", "path": "\u0436.txt"}, "n": [1, 2.5, None, True], "text": "two\nlines"}
    target = tmp_path / "logs" / "events.jsonl"
    assert utils.append_jsonl(target, row) is True
    raw = target.read_bytes()
    assert raw == '{"type":"tool_call","args":{"cmd":"echo a, b: c","path":"\u0436.txt"},"n":[1,2.5,null,true],"text":"two\\nlines"}\n'.encode("utf-8")
    assert json.loads(raw) == row and list(json.loads(raw)) == list(row)


def test_structured_log_round_trips_posix_name_bytes_without_reencoding_normal_unicode(tmp_path):
    raw_names = [b"fixture-\x80.txt", b"fixture-\xff.txt"]
    names = [name.decode("utf-8", "surrogateescape") for name in raw_names]
    row = {"paths": [*names, r"fixture-\udcff.txt", "файл🪶.txt"], names[0]: "name as key"}
    path = tmp_path / "events.jsonl"
    assert utils.append_jsonl(path, row)
    wire = path.read_bytes().decode("utf-8")
    assert wire == (r'{"paths":["fixture-\udc80.txt","fixture-\udcff.txt","fixture-\\udcff.txt","файл🪶.txt"],'
                    r'"fixture-\udc80.txt":"name as key"}' + "\n")
    [restored] = utils.iter_jsonl_objects(path)
    assert restored == row
    assert [name.encode("utf-8", "surrogateescape") for name in restored["paths"][:2]] == raw_names


def test_append_jsonl_reports_a_write_that_dies_mid_record_and_never_replays_it(tmp_path, monkeypatch):
    """A write that dies mid-record reports False and is not retried whole: whether to write again is the caller's
    word. Only the open is retried, and what landed of the record is blanked."""
    target = tmp_path / "logs" / "events.jsonl"
    real_open, real_write = os.open, os.write
    journal_fds = set()
    calls = {"n": 0}

    def opened(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if path == str(target):
            journal_fds.add(fd)
        return fd

    def half_then_die(fd, data):
        if fd not in journal_fds:  # the file lock writes its own metadata
            return real_write(fd, data)
        calls["n"] += 1
        if calls["n"] == 1:
            return real_write(fd, bytes(data)[:4])
        raise OSError("device gone")

    with monkeypatch.context() as patch:
        patch.setattr(utils.os, "open", opened)
        patch.setattr(utils.os, "write", half_then_die)
        assert utils.append_jsonl(target, {"type": "task_done"}) is False
    assert calls["n"] == 2  # one short write, one failure: no whole-record replay
    assert target.read_bytes() == b"   \n"


@pytest.mark.parametrize("fault", [None, "close", "release"])
def test_append_jsonl_confirms_only_after_close_and_own_lock_release(tmp_path, monkeypatch, caplog, fault):
    from ouroboros import platform_layer

    target = tmp_path / "logs" / "events.jsonl"
    lock_path = utils.jsonl_append_lock_path(target)
    row = {"event": "probe"}
    open_fds, closes, live = set(), [], []
    real_open, real_close = os.open, os.close

    def opened(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if path == str(target):
            open_fds.add(fd)
        return fd

    def closed(fd):
        target_close = fd in open_fds
        open_fds.discard(fd)
        real_close(fd)
        if target_close:
            closes.append(lock_path.exists())
            if fault == "close":
                raise OSError(errno.EIO, "close confirmation lost")

    release = platform_layer.release_exclusive_file_lock

    def released(path, fd):
        release(path, fd)
        if path == lock_path and fault == "release":
            raise OSError(errno.EIO, "release confirmation lost")

    with monkeypatch.context() as patch:
        patch.setattr(platform_layer, "release_exclusive_file_lock", released)
        patch.setattr(os, "open", opened)
        patch.setattr(os, "close", closed)
        patch.setattr(utils, "_log_sink", lambda value: live.append((value, closes.copy(), lock_path.exists())))
        assert utils.append_jsonl(target, row, require_lock=True, ensure_record_boundary=True) is (fault is None)
    assert not open_fds and closes == [True] and not lock_path.exists()
    assert target.read_bytes() == b'{"event":"probe"}\n'
    assert live == ([] if fault else [(row, [True], False)])
    assert len([r for r in caplog.records if r.name == utils.__name__ and str(target) in r.getMessage()]) == int(bool(fault))


@pytest.mark.parametrize("fault", ["short", "partial_error", "zero", "would_block", "open", "boundary", "close_error"])
def test_append_jsonl_fallback_retries_only_opens_and_finishes_short_writes(tmp_path, monkeypatch, caplog, fault):
    target = tmp_path / "logs" / "events.jsonl"
    target.parent.mkdir()
    before, data = b'{"event":"older"}\n', b'{"event":"probe"}\n'
    target.write_bytes(before)
    opens, writes, closes, live, streams = [], [], [], [], []
    os_open, os_write, path_open = os.open, os.write, Path.open
    outcome = {"write_attempted": True}  # a reused output must reset on a pre-write refusal

    def refuse_descriptor(path, flags, *args, **kwargs):
        if path == str(target) and flags & os.O_APPEND:
            assert outcome["write_attempted"] is False
            opens.append("fd")
            raise OSError(errno.EMFILE, "descriptor path refused")
        return os_open(path, flags, *args, **kwargs)

    def open_stream(path, mode="r", *args, **kwargs):
        if path == target and mode == "ab":
            assert outcome["write_attempted"] is False
        if path == target and fault == "boundary" and mode == "rb":
            raise OSError(errno.EIO, "boundary unreadable")
        if path != target or mode != "ab":
            return path_open(path, mode, *args, **kwargs)
        opens.append("stream")
        if fault != "close_error" and (opens.count("stream") < 3 or fault == "open"):
            raise OSError(errno.EMFILE, "stream path refused")
        assert kwargs.get("buffering") == 0
        actual = path_open(path, mode, *args, **kwargs)

        class Stream:
            fileno = staticmethod(actual.fileno)

            def close(self):
                actual.close()
                closes.append(True)
                if fault == "close_error":
                    raise OSError(errno.EIO, "stream close confirmation lost")

        streams.append(actual.fileno())
        return Stream()

    def write_five(fd, chunk):
        if fd not in streams:
            return os_write(fd, chunk)
        assert outcome["write_attempted"] is True
        writes.append(bytes(chunk))
        if len(writes) > 1 and fault == "zero":
            return 0
        if len(writes) > 1 and fault == "would_block":
            raise BlockingIOError(errno.EAGAIN, "write would block")
        count = os_write(fd, chunk[:5])
        if fault == "partial_error":
            raise OSError(errno.ENOSPC, "write failed after its prefix landed")
        return count

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", refuse_descriptor)
        patch.setattr(os, "write", write_five)
        patch.setattr(Path, "open", open_stream)
        patch.setattr(utils, "_log_sink", live.append)
        patch.setattr(utils.time, "sleep", lambda _seconds: None)
        row = {"event": "probe"}
        assert utils.append_jsonl(target, row, require_lock=True, ensure_record_boundary=True,
                                  outcome=outcome) is (fault == "short")
    started = fault not in {"open", "boundary"}
    assert outcome == {"write_attempted": started}
    assert opens == ([] if fault == "boundary" else ["fd"] * 3 + ["stream"] * (1 if fault == "close_error" else 3))
    stops = {"short": len(data), "partial_error": 5, "zero": 10, "would_block": 10,
             "open": 0, "boundary": 0, "close_error": len(data)}
    assert writes == [data[offset:] for offset in range(0, stops[fault], 5)]
    assert closes == ([True] if started else [])
    assert live == ([row] if fault == "short" else [])
    warnings = [r for r in caplog.records if r.name == utils.__name__ and str(target) in r.getMessage()]
    assert len(warnings) == (fault != "short")

    complete_line = fault in {"short", "close_error"}
    landed = data if complete_line else (b"    \n" if started else b"")  # the five bytes that landed are a blank line now
    assert target.read_bytes() == before + landed
    with monkeypatch.context() as patch:
        patch.setattr(utils, "_log_sink", None)
        assert utils.append_jsonl(target, {"event": "next"}, require_lock=True, ensure_record_boundary=True)
    assert target.read_bytes() == before + landed + b'{"event":"next"}\n'
    assert list(utils.iter_jsonl_objects(target)) == [
        {"event": "older"}, *([row] if complete_line else []), {"event": "next"}]


@pytest.mark.parametrize("lane", ["locked", "unlocked", "torn_before", "foreign_behind", "foreign_before", "no_line_end",
                                  pytest.param("replaced", marks=pytest.mark.skipif(
                                      os.name == "nt", reason="an open file cannot be replaced there"))])
def test_a_failed_append_blanks_its_own_half_row_and_nothing_else(tmp_path, monkeypatch, lane):
    """A full disk in the middle of a row used to leave half of it, and one such half in the process ledger refused every
    later update and rollback until somebody edited the file. The writer knows where its own bytes ended and makes a blank
    line of them. The file keeps its length, so a row another writer appends meanwhile without the lock survives whole, and
    a reader's saved offset still stands. A file put in this one's place meanwhile holds none of its bytes. A row that
    lacks only its line end can be read, and stays."""
    target = tmp_path / "logs" / "events.jsonl"
    target.parent.mkdir()
    before = _FOREIGN_PART if lane == "torn_before" else _OLDER
    target.write_bytes(before)
    write, half = utils._write_fd_fully, b'{"even'

    def full_disk(fd, data, path):
        if lane == "foreign_before":
            _foreign_append(target, _FOREIGN_ROW)
        write(fd, data[:-1] if lane == "no_line_end" else data[:len(half)], path)
        if lane == "foreign_behind":
            _foreign_append(target, _FOREIGN_ROW)
        if lane == "replaced":  # as a rotation or a compaction does, with a row that begins like this one
            target.with_suffix(".new").write_bytes(_OLDER + _FOREIGN_ROW)
            os.replace(target.with_suffix(".new"), target)
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as disk:
        disk.setattr(utils, "_write_fd_fully", full_disk)
        if lane == "unlocked":
            disk.setattr("ouroboros.platform_layer.acquire_exclusive_file_lock", lambda *_a, **_kw: None)
        assert utils.append_jsonl(target, {"event": "receipt"}, ensure_record_boundary=lane == "torn_before") is False
    blank = b" " * (len(half) - 1) + b"\n"
    assert target.read_bytes() == before + {
        "torn_before": b"\n" + blank[1:], "foreign_behind": blank + _FOREIGN_ROW, "replaced": _FOREIGN_ROW,
        "foreign_before": _FOREIGN_ROW + half,  # its place is not where it was measured: left as it is
        "no_line_end": _RECEIPT[:-1]}.get(lane, blank)
    if lane == "foreign_behind":  # glued to half a row this one was lost to every reader
        assert list(utils.iter_jsonl_objects(target)) == [{"event": "older"}, {"event": "foreign"}]


_REAL_OPEN = os.open
_OLDER = b'{"event":"older"}\n'
_FOREIGN_PART = b'{"event":"foreign"'
_FOREIGN_ROW = b'{"event":"foreign"}\n'
_RECEIPT = b'{"event":"receipt"}\n'


def _foreign_append(target, payload: bytes) -> None:
    """Append a foreign writer's bytes verbatim through its own descriptor."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    fd = _REAL_OPEN(str(target), flags, 0o644)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


@pytest.mark.parametrize("lane", ["fd", "fallback"])
@pytest.mark.parametrize("guard", [False, True])
def test_record_integrity_reports_a_row_another_writer_interleaved(tmp_path, monkeypatch, lane, guard):
    """Holding the sidecar lock does not lock the journal's bytes: an unlocked writer can land a partial
    row between the boundary read and the append. The guarded lane reports that; the ordinary lane does not."""
    target = tmp_path / "logs" / "events.jsonl"
    target.parent.mkdir()
    _foreign_append(target, _OLDER)
    real_open, path_open, os_open = utils._open_jsonl_append, Path.open, os.open

    def opened(path):  # the fd lane: the foreign writer lands right after our append handle opens
        handle = real_open(path)
        _foreign_append(path, _FOREIGN_PART)
        return handle

    def opened_stream(path, mode="r", *args, **kwargs):  # the fallback lane, at the same point
        stream = path_open(path, mode, *args, **kwargs)
        if path == target and mode == "ab":
            _foreign_append(target, _FOREIGN_PART)
        return stream

    def refuse_descriptor(path, flags, *args, **kwargs):
        if path == str(target) and flags & os.O_APPEND:
            raise OSError(errno.EMFILE, "descriptor path refused")
        return os_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as patch:
        if lane == "fd":
            patch.setattr(utils, "_open_jsonl_append", opened)
        else:
            patch.setattr(os, "open", refuse_descriptor)
            patch.setattr(Path, "open", opened_stream)
            patch.setattr(utils.time, "sleep", lambda _seconds: None)
        assert utils.append_jsonl(target, {"event": "receipt"}, require_lock=True,
                                  ensure_record_boundary=True, record_integrity=guard) is (not guard)
    if guard:
        assert target.read_bytes() == _OLDER + _FOREIGN_PART
    else:
        # The ordinary lane confirmed a receipt row that no reader can parse: gluing its bytes onto
        # another writer's partial row made both unreadable.
        assert target.read_bytes() == _OLDER + _FOREIGN_PART + _RECEIPT
        assert list(utils.iter_jsonl_objects(target)) == [{"event": "older"}]


@pytest.mark.parametrize("guard", [False, True])
def test_record_integrity_reports_bytes_that_landed_during_its_own_write(tmp_path, monkeypatch, guard):
    """Bytes can also arrive between the chunks of this row's own write. Nothing can un-write them: what the
    guarded lane refuses is the promise that the receipt it left behind can be read back."""
    target = tmp_path / "logs" / "events.jsonl"
    target.parent.mkdir()
    _foreign_append(target, _OLDER)
    real_write = utils._write_fd_fully

    def split_then_interleave(fd, data, path):
        real_write(fd, data[:5], path)
        _foreign_append(path, _FOREIGN_ROW)
        real_write(fd, data[5:], path)

    monkeypatch.setattr(utils, "_write_fd_fully", split_then_interleave)
    assert utils.append_jsonl(target, {"event": "receipt"}, require_lock=True,
                              ensure_record_boundary=True, record_integrity=guard) is (not guard)
    # Both lanes left the same three lines: ours split around the stranger's row, so neither the receipt
    # nor that row parses. Only the ordinary lane still called this a confirmed receipt.
    assert target.read_bytes() == _OLDER + b'{"eve' + _FOREIGN_ROW + b'nt":"receipt"}\n'
    assert list(utils.iter_jsonl_objects(target)) == [{"event": "older"}]


def test_record_integrity_confirms_a_boundary_it_can_account_for(tmp_path):
    """A torn tail from an earlier partial receipt is repaired, not refused: the row still lands whole."""
    target = tmp_path / "logs" / "events.jsonl"
    target.parent.mkdir()
    target.write_bytes(b'{"ts')
    assert utils.append_jsonl(target, {"event": "receipt"}, require_lock=True, ensure_record_boundary=True,
                              record_integrity=True) is True
    assert target.read_bytes() == b'{"ts\n' + _RECEIPT
    gaps: set[str] = set()
    assert list(utils.iter_jsonl_objects(target, gap_reasons=gaps)) == [{"event": "receipt"}]
    assert gaps == {"malformed_jsonl"}


def test_record_integrity_closes_its_handle_when_the_first_size_read_fails(tmp_path, monkeypatch):
    """The size read that arms the guard runs before the first byte: a failure there must neither leak the
    descriptor nor count as an attempted write."""
    target = tmp_path / "logs" / "events.jsonl"
    target.parent.mkdir()
    real_open, real_fstat = utils._open_jsonl_append, os.fstat
    opened, fds = [], []

    def spy_open(path):
        handle = real_open(path)
        opened.append(handle)
        fds.append(handle if isinstance(handle, int) else handle.fileno())
        return handle

    def failing_fstat(fd):
        if fd in fds:
            raise OSError(errno.EIO, "size read failed")
        return real_fstat(fd)

    monkeypatch.setattr(utils, "_open_jsonl_append", spy_open)
    monkeypatch.setattr(os, "fstat", failing_fstat)
    outcome: dict = {}
    assert utils.append_jsonl(target, {"event": "receipt"}, require_lock=True, ensure_record_boundary=True,
                              record_integrity=True, outcome=outcome) is False
    monkeypatch.setattr(os, "fstat", real_fstat)
    (handle,) = opened
    if isinstance(handle, int):
        with pytest.raises(OSError):
            os.fstat(handle)
    else:
        assert handle.closed
    assert not outcome.get("write_attempted")
    assert target.read_bytes() == b""


def _refuse_to_read(monkeypatch, path):
    """The bytes are on disk; opening them fails, as under a scanner's lock, a lost permission or an I/O error."""
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError(errno.EIO, "injected"))
                        if self == path else real(self, *a, **k))


@pytest.mark.parametrize("strict", [True, False])
def test_a_store_that_could_not_be_read_is_never_written_over(tmp_path, monkeypatch, strict):
    """Not read is not empty, for a record that starts anew too: the next write would keep only its own entry."""
    path = tmp_path / "store.json"
    path.write_text('{"earlier": 1}', encoding="utf-8")
    with monkeypatch.context() as patch:
        _refuse_to_read(patch, path)
        with pytest.raises(OSError, match="injected") as refused:
            utils.update_json_locked(path, lambda _current: pytest.fail("the mutator saw an imagined empty store"),
                                     strict_existing_dict=strict)
    assert not isinstance(refused.value, ValueError), "a passing failure is not damage, and the next try may read"
    assert utils.update_json_locked(path, lambda current: {**current, "next": 2}) == {"earlier": 1, "next": 2}


@pytest.mark.parametrize("damaged", [b'{"earlier": 1', b"[1, 2]", b"null", b"\xff\xfe", b"", b"\0" * 512])  # the last two: a power loss
def test_a_damaged_store_starts_anew_only_where_its_caller_says_so(tmp_path, damaged):
    path = tmp_path / "store.json"
    path.write_bytes(damaged)
    for handler in (OSError, ValueError):  # a caller's handler for a refused file and one for a damaged file both meet it
        with pytest.raises(handler, match="store.json"):
            utils.update_json_locked(path, lambda current: {**current, "next": 2})
    assert path.read_bytes() == damaged
    assert utils.update_json_locked(path, lambda current: {**current, "next": 2}, strict_existing_dict=False) == {"next": 2}


@pytest.mark.skipif(os.name == "nt", reason="making a link needs a privilege there")
def test_a_link_whose_volume_is_away_is_no_new_store(tmp_path):
    """The store was moved to a volume that is not mounted: written anew, the link itself would be replaced."""
    path = tmp_path / "store.json"
    path.symlink_to(tmp_path / "away" / "store.json")
    with pytest.raises(OSError):
        utils.update_json_locked(path, lambda current: {**current, "next": 2}, strict_existing_dict=False)
    assert path.is_symlink() and utils.read_json_dict(path) is None
    (tmp_path / "away").mkdir()
    (tmp_path / "away" / "store.json").write_text('{"earlier": 1}', encoding="utf-8")
    assert utils.read_json_strict(path) == {"earlier": 1}


@pytest.mark.parametrize("strict", [True, False])
def test_an_absent_store_is_new_for_every_caller(tmp_path, strict):
    path = tmp_path / "store.json"
    assert utils.read_json_strict(path) is None
    assert utils.update_json_locked(path, lambda current: {**current, "first": 1}, strict_existing_dict=strict,
                                    reject_existing_empty_dict=True) == {"first": 1}
