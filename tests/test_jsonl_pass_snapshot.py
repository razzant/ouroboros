"""A logical source pass over a file log (tools) reads chain metadata once and closes every read batch."""

import io
import json
import os
import pathlib
from contextlib import contextmanager

import pytest

from ouroboros import utils
from ouroboros.confined_files import ConfinedDirectory
from ouroboros.gateway import task_events
from ouroboros.gateway.task_events import _TaskEventCursorFollower
from ouroboros.jsonl_tail import JsonlChainSnapshot
from ouroboros.task_results import write_task_result
from tests.test_task_event_cursor import append, content, seed


def count_metadata(monkeypatch, directory):
    """Every archive ``stat`` and every listing of the tools chain from now on."""
    counts = {"stat": 0, "enumerate": 0}
    real_stat, real_segments = pathlib.Path.stat, utils.jsonl_archive_segments
    def stat(path, *args, **kwargs):
        if path.parent == directory:
            counts["stat"] += 1
        return real_stat(path, *args, **kwargs)
    def segments(path, **kwargs):
        if path.name == "tools.jsonl":
            counts["enumerate"] += 1
        return real_segments(path, **kwargs)
    monkeypatch.setattr(pathlib.Path, "stat", stat)
    monkeypatch.setattr(utils, "jsonl_archive_segments", segments)
    return counts


@pytest.mark.parametrize("archives,records", [(40, 1), (100, 1), (20, 4)])
def test_cold_metadata_reads_are_linear_in_archives_and_not_multiplied_by_batches(tmp_path, monkeypatch, archives, records):
    root = seed(tmp_path / "root")
    directory = root / "archive"
    directory.mkdir()
    payload = "row" if records == 1 else "x" * 40000
    raw = (json.dumps({"task_id": "root", "content": payload}) + "\n").encode()
    for index in range(archives):
        (directory / f"tools_20260101T{index:06d}.jsonl").write_bytes(raw * records)
    append(root, "live", source="tools")
    counts = count_metadata(monkeypatch, directory)
    follower = _TaskEventCursorFollower(root, "root", {"v": 2, "seq": 0, "view": "", "positions": {}})
    follower.refresh_view()
    assert len(list(follower.read_events())) == archives * records + 1
    assert counts == {"stat": archives, "enumerate": 1}


@pytest.mark.parametrize("prebirth", [12, 5])
def test_a_creation_floor_adds_no_metadata_walk_of_its_own(tmp_path, monkeypatch, prebirth):
    """#808: a dated task's skipped prefix is measured by the pass's one capture. A cold process stats each
    archive once; the next connection, whose process already holds the closed sizes, only the newest one.
    The prefix still counts in the position, and none of its archives is opened."""
    root = seed(tmp_path / "root")
    directory = root / "archive"
    directory.mkdir()
    archives = [directory / f"tools_20260101T0000{index:02d}.jsonl" for index in range(12)]
    for path in archives:
        path.write_bytes(b'{"task_id":"root","content":"archived"}\n')
    length = sum(map(os.path.getsize, archives)) + append(root, "live", source="tools")
    write_task_result(root, "root", "running", created_at=f"2026-01-01T00:00:{prebirth:02d}Z")
    opened, real_open = [], pathlib.Path.open
    def record_open(path, *args, **kwargs):
        opened.append(path)
        return real_open(path, *args, **kwargs)
    monkeypatch.setattr(pathlib.Path, "open", record_open)
    counts = count_metadata(monkeypatch, directory)
    for expected in ({"stat": 12, "enumerate": 1}, {"stat": 1, "enumerate": 0}):
        counts.update(stat=0, enumerate=0)
        follower = _TaskEventCursorFollower(root, "root", {"v": 2, "seq": 0, "view": "", "positions": {}})
        follower.refresh_view()
        assert content(list(follower.read_events())) == ["archived"] * (12 - prebirth) + ["live"]
        assert follower.positions[str(root)]["tools"] == length
        assert counts == expected
    assert not set(opened) & set(archives[:prebirth])


def test_a_rotation_after_the_creation_floor_capture_loses_no_row(tmp_path, monkeypatch):
    """The capture releases the live file before the first read. A rotation in that gap moves the captured
    generation into the archive: this pass reads it there, the next one what was appended since."""
    root = seed(tmp_path / "root")
    directory = root / "archive"
    directory.mkdir()
    (directory / "tools_20260101T000001.jsonl").write_bytes(b'{"task_id":"root","content":"before birth"}\n')
    append(root, "captured", source="tools")
    write_task_result(root, "root", "running", created_at="2026-01-01T00:01:00Z")
    live, rotated = root / "logs" / "tools.jsonl", directory / "tools_20260101T000200.jsonl"
    real = task_events.jsonl_chain_handles
    @contextmanager
    def rotate_after_first_use(path, **kwargs):
        with real(path, **kwargs) as handles:
            yield handles
        if path == live and not rotated.exists():
            os.replace(live, rotated)
            append(root, "appended since", source="tools")
    monkeypatch.setattr(task_events, "jsonl_chain_handles", rotate_after_first_use)
    follower = _TaskEventCursorFollower(root, "root", {"v": 2, "seq": 0, "view": "", "positions": {}})
    follower.refresh_view()
    assert content(list(follower.read_events())) == ["captured"]
    assert content(list(follower.read_events())) == ["appended since"]


_RENAMED_WHILE_OPEN = pytest.mark.skipif(
    os.name == "nt", reason="Windows refuses to rename a file a reader holds open")


@_RENAMED_WHILE_OPEN
def test_the_first_rotation_inside_a_capture_counts_the_live_generation_once(tmp_path, monkeypatch):
    """A chain that has never rotated has no ``archive/``. The first rotation makes it between the pass's live open and
    its listing, and the only name there is the opened file's own. Its bytes count once: this pass reads its row once,
    and the next one starts at the row appended since."""
    root = seed(tmp_path / "root")
    directory, live = root / "archive", root / "logs" / "tools.jsonl"
    captured = append(root, "captured", source="tools")
    real = utils.jsonl_archive_segments

    def listing(path, **kwargs):
        if path == live and not directory.exists():
            directory.mkdir()
            os.replace(live, directory / "tools_20260101T000100.jsonl")
            append(root, "after the capture", source="tools")
        return real(path, **kwargs)

    monkeypatch.setattr(utils, "jsonl_archive_segments", listing)
    follower = _TaskEventCursorFollower(root, "root", {"v": 2, "seq": 0, "view": "", "positions": {}})
    follower.refresh_view()
    assert content(list(follower.read_events())) == ["captured"]
    assert follower.positions[str(root)]["tools"] == captured
    assert content(list(follower.read_events())) == ["after the capture"]


@pytest.mark.parametrize("dated", [True, False])
@pytest.mark.parametrize("live_open,first_unseen", [
    pytest.param(True, False, marks=_RENAMED_WHILE_OPEN), pytest.param(True, True, marks=_RENAMED_WHILE_OPEN),
    (False, True)])
def test_two_rotations_inside_one_capture_leave_no_row_behind_the_cursor(
        tmp_path, monkeypatch, dated, live_open, first_unseen):
    """Between the pass's live open and its archive listing the live file takes one more row and rotates, and so
    does the next one. The listing names the second of them and may miss the first: a scan owes nothing to names
    that appear while it runs. With no live file to open (a rotation whose ``touch`` failed) both are born in that
    window. The first pass ends with its own generation; the client that resumes gets every later row once."""
    root = seed(tmp_path / "root")
    directory, live = root / "archive", root / "logs" / "tools.jsonl"
    directory.mkdir()
    old, current, first, second = [directory / f"tools_20260101T000{index}00.jsonl" for index in range(4)]
    old.write_bytes(b'{"task_id":"root","content":"before birth"}\n')
    captured = os.path.getsize(old) + append(root, "captured", source="tools")
    if not live_open:
        os.replace(live, current)
    if dated:
        write_task_result(root, "root", "running", created_at="2026-01-01T00:00:30Z")
    newer = [f"second {index}" for index in range(5)]
    real = utils.jsonl_archive_segments

    def listing(path, **kwargs):
        if path != live or second.exists():
            return real(path, **kwargs)
        for rows, name in ((["after the capture"], first), (newer, second)):
            for text in rows:
                append(root, text, source="tools", args="x" * 200)
            os.replace(live, name)
        append(root, "newest", source="tools")
        return [name for name in real(path, **kwargs) if not (first_unseen and name == first)]

    monkeypatch.setattr(utils, "jsonl_archive_segments", listing)
    events, positions = [], []
    cursor = {"v": 2, "seq": 0, "view": "", "positions": {}}
    for _connection in range(2):
        follower = _TaskEventCursorFollower(root, "root", cursor)
        follower.refresh_view()
        events.extend(follower.read_events())
        cursor = json.loads(json.dumps(follower.checkpoint()))  # what the client keeps
        positions.append(cursor["positions"][str(root)]["tools"])
    assert content(events) == ["before birth"][dated:] + ["captured", "after the capture", *newer, "newest"]
    assert not [event for event in events if event["type"] == "history_gap"]
    assert positions == [captured, sum(map(os.path.getsize, [*directory.iterdir(), live]))]


@pytest.mark.parametrize("live_name", ["newer", "gone", "link"])
def test_a_confined_capture_asks_its_own_open_what_the_live_name_holds(tmp_path, monkeypatch, live_name):
    """Two rotations between a confined capture's live open and its archive listing. A newer live file, or none,
    ends the capture at the opened generation; a link in its place refuses it, however readable its target is."""
    root, outside, link = tmp_path / "root", tmp_path / "outside.jsonl", tmp_path / "link.jsonl"
    directory, live = root / "archive", root / "logs" / "tools.jsonl"
    for folder in (directory, live.parent):
        folder.mkdir(parents=True)
    (directory / "tools_20260101T000000.jsonl").write_bytes(b'"old"\n')
    live.write_bytes(b'"captured"\n')
    outside.write_bytes(b'"outside"\n')
    if live_name == "link":
        try:  # made before the capture, inside which this refusal would pass for the one expected of it
            link.symlink_to(outside)
        except OSError:
            pytest.skip("this account cannot create a symbolic link")
    real = ConfinedDirectory.entries

    def entries(held, **kwargs):
        if len(list(directory.iterdir())) == 1:
            for index in (1, 2):
                os.replace(live, directory / f"tools_20260101T00000{index}.jsonl")
                live.write_bytes(b'"newer"\n')
            if live_name == "gone":
                live.unlink()
            elif live_name == "link":
                os.replace(link, live)
        return real(held, **kwargs)

    monkeypatch.setattr(ConfinedDirectory, "entries", entries)
    if live_name == "link":
        with pytest.raises(utils.JsonlChainUnreadable, match="cannot open or stat"):
            JsonlChainSnapshot(live, anchor=root)
        assert live.is_symlink() and live.read_bytes() == b'"outside"\n', "the link had taken the live name"
        return
    first, later = JsonlChainSnapshot(live, anchor=root), JsonlChainSnapshot(live, anchor=root)
    assert first._read(0, first.upper) == b'"old"\n"captured"\n'
    assert later._read(first.upper, later.upper) == b'"newer"\n' * (2 if live_name == "newer" else 1)


def test_original_live_rebinds_once_while_newer_generations_keep_rotating(tmp_path, monkeypatch):
    root = seed(tmp_path / "root")
    directory = root / "archive"
    directory.mkdir()
    for index in range(6):
        append(root, str(index) * 40000, source="tools")
    append(root, "tool", source="supervisor")
    calls = []
    real = utils.jsonl_archive_segments
    def segments(path, **kwargs):
        if path.name == "tools.jsonl":
            calls.append(path)
        return real(path, **kwargs)
    monkeypatch.setattr(utils, "jsonl_archive_segments", segments)
    follower = _TaskEventCursorFollower(root, "root", {"v": 2, "seq": 0, "view": "", "positions": {}})
    follower.refresh_view()
    observed = []
    for index, row in enumerate(follower.read_events()):
        observed.append(row)
        if row["source"] == "tools":
            live = root / "logs" / "tools.jsonl"
            os.replace(live, directory / f"tools_20260101T{index:06d}.jsonl")
            live.touch()
            append(root, "next-pass", source="tools")
    assert content(observed) == [str(index) * 40000 for index in range(6)] + ["tool"]
    assert len(calls) == 2  # one snapshot and one original-generation rebind
    assert content(list(follower.read_events())) == ["next-pass"] * 6


@pytest.mark.parametrize("change", ["delete", "shrink"])
def test_required_unread_segment_failure_never_advances_the_cursor(tmp_path, change):
    root = seed(tmp_path / "root")
    directory = root / "archive"
    directory.mkdir()
    raw = b'{"task_id":"root","content":"archived"}\n'
    first, second = [directory / f"tools_20260101T00000{index}.jsonl" for index in (1, 2)]
    first.write_bytes(raw)
    second.write_bytes(raw)
    follower = _TaskEventCursorFollower(root, "root", {"v": 2, "seq": 0, "view": "", "positions": {}})
    follower.refresh_view()
    rows = follower.read_events()
    next(rows)
    checkpoint = follower.checkpoint()
    second.unlink() if change == "delete" else second.write_bytes(b"x")
    with pytest.raises(utils.JsonlChainUnreadable):
        next(rows)
    assert follower.checkpoint() == checkpoint


def test_snapshot_is_bound_to_one_source(tmp_path):
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    first.write_bytes(b"{}\n")
    second.write_bytes(b"{}\n")
    state = {}
    with utils.jsonl_chain_handles(first, strict=True, start_offset=0, snapshot=state) as handles:
        assert len(handles) == 1
    with pytest.raises(ValueError, match="different source"):
        with utils.jsonl_chain_handles(second, strict=True, start_offset=0, snapshot=state):
            pass


def test_shared_parser_preserves_borrowed_handle_ownership_and_read_errors(tmp_path):
    handle = io.BytesIO(b'{"ok":1}\ninvalid\n[1]\n{"text":"\xff"}\n')
    gaps = set()
    rows = list(utils.iter_jsonl_objects(tmp_path / "unused", _handle=handle, gap_reasons=gaps))
    assert rows == [{"ok": 1}, {"text": "\ufffd"}]
    assert gaps == {"malformed_jsonl", "invalid_jsonl_row", "unreadable_bytes"}
    assert not handle.closed
    handle.close()
    class LostStream:
        def __iter__(self):
            raise FileNotFoundError("borrowed source lost")
    with pytest.raises(FileNotFoundError, match="borrowed source lost"):
        list(utils.iter_jsonl_objects(tmp_path / "unused", _handle=LostStream()))
