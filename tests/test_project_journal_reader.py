"""Pages of a Project's logs: a cursor names one exact byte prefix, whatever is appended, changed or failing around
the read, and every reader is told when there is no page (``ouroboros.tools.project_journal_reader``)."""

from __future__ import annotations

import errno
import io
import itertools
import json
import logging
import os
import pathlib
import re
import sys
import time
import tracemalloc
from types import SimpleNamespace

import pytest

from ouroboros import platform_layer
from ouroboros.project_facts import project_journal_path, project_reflections_path
from ouroboros.tools import project_journal, tool_result
from ouroboros.tools import project_journal_reader as reader
from ouroboros.utils import append_jsonl, jsonl_append_lock_path

LOGS = {"journal": project_journal_path, "reflections": project_reflections_path}
both_logs = pytest.mark.parametrize("source", list(LOGS))


@pytest.fixture
def actor(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    return SimpleNamespace(drive_root=tmp_path / "fork", project_id="mine")


def _append(source, *numbers):
    path = LOGS[source]("mine")
    for number in numbers:
        assert append_jsonl(path, {"ts": "2026-08-21T00:00:00Z", "kind": "note", "text": f"row-{number:04d}"})
    return path


def _read(actor, source="journal", **page):
    return str(project_journal._journal_read(actor, source=source, **page))


def _typed(actor, source="journal", **page):
    """The page and the typed result its call published, as the tool registry takes both."""
    sentinel = object()
    token = tool_result._install_tool_result_sidecar(actor, sentinel)
    try:
        return _read(actor, source, **page), tool_result._published_tool_result(actor, sentinel)
    finally:
        tool_result._restore_tool_result_sidecar(token)


def _rows(text):
    return [int(number) for number in re.findall(r"row-(\d{4})", text)]


def _cursor(page):
    match = re.search(r"^Page: .* snapshot=(j2:[0-9]+:[0-9a-f]{64})$", page, re.MULTILINE)
    assert match, page
    return match.group(1)


def _appended(page):
    """The count of newer bytes the page's JOURNAL_APPENDED line names, ``0`` without that line."""
    match = re.search(r"^JOURNAL_APPENDED: ([0-9]+) ", page, re.MULTILINE)
    return int(match.group(1)) if match else 0


def _while_reading(monkeypatch, act):
    """Run ``act`` whenever the reader parses a row: after that row's bytes were read, before the page is answered."""
    def loads(text):
        act()
        return json.loads(text)

    monkeypatch.setattr(reader, "json", SimpleNamespace(loads=loads, dumps=json.dumps))


def _swap(path, data):
    other = path.with_name("other")
    other.write_bytes(data)
    os.replace(other, path)


@both_logs
def test_appended_rows_leave_every_older_page_exact_and_are_named(actor, source):
    path = _append(source, *range(7))
    first = _read(actor, source, limit=3)
    held = _cursor(first)
    assert _rows(first) == [4, 5, 6] and "JOURNAL_APPENDED" not in first
    second = _read(actor, source, limit=3, offset=3, snapshot=held)
    assert _rows(second) == [1, 2, 3] and "JOURNAL_APPENDED" not in second
    if source == "journal":  # the context digest hands out the same cursor
        assert f"offset=3, snapshot='{held}')" in project_journal.journal_tail_digest("mine", limit=3)

    size = path.stat().st_size
    _append(source, 7, 8)
    page_line, *rest = second.splitlines()[2:]
    assert page_line.startswith("Page: total=7 ") and f"snapshot='{held}')" in rest[0]
    later = _read(actor, source, limit=3, offset=3, snapshot=held).splitlines()[2:]
    notice = later[1]
    assert later == [page_line, notice, *rest]  # the same page and next call, with the notice
    fresh = "journal_read(project_id='mine', " + ("" if source == "journal" else "source='reflections', ") + "offset=0)"
    assert _appended(notice) == path.stat().st_size - size and held in notice and fresh in notice
    last = _read(actor, source, limit=3, offset=6, snapshot=held)
    assert _rows(last) == [0] and "remaining=0" in last and notice in last
    assert _rows(_read(actor, source, limit=2)) == [7, 8]


@both_logs
def test_a_cursor_names_bytes_whichever_file_holds_them(actor, source):
    path = _append(source, *range(5))
    page = _read(actor, source, limit=2)
    _swap(path, path.read_bytes())
    assert _read(actor, source, limit=2, snapshot=_cursor(page)) == page


@both_logs
@pytest.mark.parametrize("change", ["edited", "cut", "replaced", "removed", "continued"])
def test_a_cursor_whose_bytes_changed_is_refused_before_any_row_is_parsed(actor, monkeypatch, source, change):
    path = _append(source, *range(5))
    if change == "continued":  # the snapshot ends inside a line that the next bytes go on with
        path.write_bytes(path.read_bytes()[:-1])
    cursor, held = _cursor(_read(actor, source, limit=2)), path.read_bytes()
    edited = held.replace(b"row-0001", b"row-9001")
    if change == "edited":
        path.write_bytes(edited)
    elif change == "cut":
        path.write_bytes(held[:-1])
    elif change == "replaced":
        _swap(path, edited + held)
    elif change == "removed":
        path.unlink()
    else:
        path.write_bytes(held + b'{"text": "row-0005"}\n')
    _while_reading(monkeypatch, lambda: pytest.fail("a row was parsed"))
    refused = _read(actor, source, limit=2, offset=2, snapshot=cursor)
    assert refused.startswith("JOURNAL_READ_SNAPSHOT_CHANGED: ") and _rows(refused) == []


@both_logs
def test_another_logs_or_an_invented_cursor_is_refused_before_any_row_is_parsed(actor, monkeypatch, source):
    path = _append(source, *range(5))
    _form, size, sha = _cursor(_read(actor, source, limit=2)).split(":")
    sibling = "reflections" if source == "journal" else "journal"
    for same_bytes in (LOGS[sibling]("mine"), LOGS[source]("other")):
        same_bytes.parent.mkdir(parents=True, exist_ok=True)
        same_bytes.write_bytes(path.read_bytes())
    other = SimpleNamespace(drive_root=actor.drive_root, project_id="other")
    foreign = [_cursor(_read(actor, sibling, limit=2)), _cursor(_read(other, source, limit=2))]
    lengths = (int(size) - 1, int(size) + 1, f"0{size}", "9" * 19, "9" * 5000)
    invented = ["abc", sha, f"j1:{size}:{sha}", f"j2:{size}:{sha[1:]}", *(f"j2:{length}:{sha}" for length in lengths)]
    _while_reading(monkeypatch, lambda: pytest.fail("a row was parsed"))
    for cursor in (*foreign, *invented):
        refused = _read(actor, source, limit=2, offset=2, snapshot=cursor)
        assert refused.startswith("JOURNAL_READ_SNAPSHOT_CHANGED: ") and _rows(refused) == [], cursor


@both_logs
def test_a_refused_cursor_is_typed_as_the_readers_own_report_in_the_text_a_focus_reads(actor, source):
    """A page is an ordinary read. A cursor the log no longer holds is the reader's own refusal, typed as one, while
    its text, whose prefix a retained focus reads as a refusal, stays as it was."""
    path = _append(source, *range(3))
    page, typed = _typed(actor, source, limit=2)
    assert (typed.status, typed.code, typed.text) == ("ok", "OK", page)
    path.write_bytes(path.read_bytes().replace(b"row-0001", b"row-9001"))
    refused, typed = _typed(actor, source, limit=2, offset=1, snapshot=_cursor(page))
    assert refused.startswith("JOURNAL_READ_SNAPSHOT_CHANGED: ") and _rows(refused) == []
    assert refused.startswith(project_journal._FOCUS_SOURCE_REFUSAL_PREFIXES)  # a focus source still refuses it
    assert (typed.status, typed.code, typed.text) == ("error", "TOOL_REPORTED_FAILURE", refused)
    assert typed.meta["operation_outcome"] == "completed_no_effect"


@pytest.mark.parametrize("held", [True, False])
def test_rows_rewritten_after_their_check_are_never_answered(actor, monkeypatch, held):
    path = _append("journal", *range(5))
    cursor = _cursor(_read(actor, limit=2)) if held else ""
    edits = iter([path.read_bytes().replace(b"row-0001", b"row-9001")])  # once, in place, the same size

    def rewrite():
        for edited in itertools.islice(edits, 1):
            path.write_bytes(edited)
            stamp = path.stat().st_mtime_ns + 10 ** 9  # a coarse clock may not have ticked since the open
            os.utime(path, ns=(stamp, stamp))

    _while_reading(monkeypatch, rewrite)
    page = _read(actor, limit=2, offset=3, snapshot=cursor)
    if held:
        assert page.startswith("JOURNAL_READ_SNAPSHOT_CHANGED: ") and _rows(page) == []
    else:  # bound to no snapshot, the read starts over on the new bytes
        assert _rows(page) == [0, 9001]


def test_a_held_page_hashes_its_prefix_again_only_when_the_log_was_written(actor, monkeypatch):
    path = _append("journal", *range(5))
    held = _cursor(_read(actor, limit=2))
    hashes, real = [], reader._snapshot
    monkeypatch.setattr(reader, "_snapshot", lambda *args: hashes.append(args) or real(*args))
    assert _rows(_read(actor, limit=2, offset=2, snapshot=held)) == [1, 2] and len(hashes) == 1
    arriving = iter([5])
    _while_reading(monkeypatch, lambda: _append("journal", *itertools.islice(arriving, 1)))
    grown = _read(actor, limit=2, offset=2, snapshot=held)  # appended after the first pass, before the confirmation
    assert _rows(grown) == [1, 2] and len(hashes) == 3
    assert _appended(grown) == path.stat().st_size - int(held.split(":")[1])


def test_rows_appended_during_a_fresh_read_are_taken_in_or_named(actor, monkeypatch):
    path = _append("journal", 0, 1, 2)
    passes, real = [], reader._blocks
    monkeypatch.setattr(reader, "_blocks", lambda *args, **kwargs: passes.append(args[1]) or real(*args, **kwargs))
    arriving = iter([3])
    _while_reading(monkeypatch, lambda: _append("journal", *itertools.islice(arriving, 1)))
    page = _read(actor, limit=2)
    assert _rows(page) == [2, 3] and "JOURNAL_APPENDED" not in page
    assert len(passes) == 2  # one pass a look: the outgrown first look is read again, never confirmed

    passes.clear()
    arriving = itertools.count(4)  # every parsed row now brings another one
    page = _read(actor, limit=2)
    end, written = int(_cursor(page).split(":")[1]), path.read_bytes()
    assert _rows(page) == _rows(written[:end].decode("utf-8"))[-2:] and _appended(page) == len(written) - end
    assert len(passes) == 3  # the second look, outgrown too, hashes its prefix again before it is answered
    digest = project_journal.journal_tail_digest("mine", limit=2)
    *shown, note = digest.splitlines()
    end = int(re.search(r"snapshot='j2:([0-9]+):", digest).group(1))
    assert len(_rows("\n".join(shown))) == 2 and "journal_read(project_id='mine')" in note
    assert re.findall(r"[0-9]+", note) == [str(path.stat().st_size - end)]


def test_a_row_still_being_written_is_read_once_it_is_whole(actor, monkeypatch):
    path = _append("journal", 0, 1)
    whole = path.read_bytes()
    path.write_bytes(whole[:-20])
    _while_reading(monkeypatch, lambda: path.write_bytes(whole))  # its writer finishes meanwhile
    page = _read(actor)
    assert _rows(page) == [0, 1] and " unreadable=0 " in page


@pytest.mark.parametrize("line", [b'{"text": "row-0000"}\n', b"no milestone\n"])
def test_a_log_cut_under_both_reads_is_named_however_short_it_is(actor, monkeypatch, line):
    path = _append("journal")
    path.parent.mkdir(parents=True)
    path.write_bytes(line * 3)
    _while_reading(monkeypatch, lambda: path.write_bytes(path.read_bytes()[:-1]))
    digest = project_journal.journal_tail_digest("mine")
    assert digest.startswith("- ⚠ ") and "changed" in digest and _rows(digest) == []
    assert "journal_read(project_id='mine')" in digest
    page, typed = _typed(actor)
    assert page.startswith("JOURNAL_READ_SNAPSHOT_CHANGED_DURING_READ: ") and _rows(page) == []
    assert (typed.code, typed.text) == ("TOOL_REPORTED_FAILURE", page)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows refuses to replace or remove a file that is open")
def test_a_page_stands_only_on_the_file_its_path_still_names(actor, monkeypatch):
    path = _append("journal", *range(3))
    page = _read(actor, limit=2)
    swaps = iter([path.read_bytes()])
    _while_reading(monkeypatch, lambda: [_swap(path, data) for data in itertools.islice(swaps, 1)])
    assert _read(actor, limit=2, snapshot=_cursor(page)) == page  # swapped once: read again, from the file now there
    swaps = itertools.repeat(path.read_bytes())
    assert _read(actor, limit=2, snapshot=_cursor(page)).startswith("JOURNAL_READ_SNAPSHOT_CHANGED_DURING_READ: ")
    _while_reading(monkeypatch, lambda: path.unlink(missing_ok=True))  # a Project's folder deleted meanwhile
    assert _read(actor, limit=2) == "(journal for project mine is empty)"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes")
def test_what_is_no_longer_the_log_is_refused_before_it_is_opened(actor, monkeypatch):
    path = _append("journal", *range(3))
    cursor = _cursor(_read(actor, limit=2))
    path.write_bytes(path.read_bytes()[:-1])
    real = pathlib.Path.open
    monkeypatch.setattr(pathlib.Path, "open", lambda self, *args, **kwargs: (
        pytest.fail("the log was opened") if self == path else real(self, *args, **kwargs)))
    assert _read(actor, offset=2, snapshot=cursor).startswith("JOURNAL_READ_SNAPSHOT_CHANGED: ")
    path.unlink()
    os.mkfifo(path)  # opened for reading, a pipe waits for a writer
    assert _read(actor).startswith("⚠️ TOOL_ERROR (journal_read): ")
    digest = project_journal.journal_tail_digest("mine")
    assert digest.startswith("- ⚠ ") and "(OSError)" in digest and "journal_read(project_id='mine')" in digest


class _FailingDisk(io.FileIO):
    """Its first block can be read, the next one cannot."""

    def read(self, size=-1):
        if self.tell():
            raise OSError(errno.EIO, "Input/output error")
        return super().read(size)


@pytest.mark.parametrize("fault, error", [
    ("a folder in its place", "OSError"), ("a refused open", "PermissionError"), ("a failed block", "OSError")])
def test_a_failed_read_is_named_and_never_passes_for_a_shorter_log(actor, monkeypatch, fault, error):
    assert _read(actor) == "(journal for project mine is empty)"  # absent is not failed
    assert project_journal.journal_tail_digest("mine") == ""
    path = project_journal_path("mine")
    if fault == "a folder in its place":
        path.mkdir(parents=True)
    else:
        _append("journal", *range(5))
        real = pathlib.Path.open

        def opened(self, *args, **kwargs):
            if self != path:
                return real(self, *args, **kwargs)
            if fault == "a refused open":
                raise PermissionError(errno.EACCES, "Permission denied", str(self))
            return _FailingDisk(self)

        monkeypatch.setattr(pathlib.Path, "open", opened)
        monkeypatch.setattr(reader, "_BLOCK_BYTES", 128)
    page, digest = _read(actor), project_journal.journal_tail_digest("mine")
    assert page.startswith("⚠️ TOOL_ERROR (journal_read): ")
    assert digest.startswith("- ⚠ ") and f"({error})" in digest and "journal_read(project_id='mine')" in digest
    assert _rows(page + digest) == []


def test_pages_match_a_plain_parse_at_every_depth_and_block_edge(actor, monkeypatch):
    path = _append("reflections")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"".join([
        b'{"n": 0}\n', b"\n", b" \t\r\n", b'{"n": 1}\r\n', b"\xff\xfe\n", b'{"broken":\n', b'["list"]\n', b"null\n",
        b'{"n":\r2}\n',  # a bare CR is white space inside a row; only LF ends one
        json.dumps({"n": "é" * 200}, ensure_ascii=False).encode("utf-8") + b"\n", b"{}\n", b'{"n": 3}',
    ]))
    valid = [{"n": 0}, {"n": 1}, {"n": 2}, {"n": "é" * 200}, {}, {"n": 3}]
    for skip in range(len(valid) + 2):
        pages = set()
        for size in (1, 2, 7, 64, 64 * 1024):
            monkeypatch.setattr(reader, "_BLOCK_BYTES", size)
            pages.add(_read(actor, "reflections", limit=2, offset=skip))
        [page] = pages
        end = max(0, len(valid) - skip)
        assert f"Page: total={len(valid) + 4} valid_total={len(valid)} unreadable=4 " in page
        assert f" remaining={max(0, end - 2)} " in page
        assert [json.loads(line) for line in page.splitlines() if line.startswith("{")] == valid[max(0, end - 2):end]


def test_a_row_nested_past_the_parser_is_one_unreadable_row(actor):
    path = _append("journal", 0)
    with path.open("ab") as handle:
        handle.write(b"[" * 100_000 + b"\n")
    _append("journal", 1)
    page = _read(actor)
    assert _rows(page) == [0, 1] and "Page: total=3 valid_total=2 unreadable=1 " in page


def test_memory_stays_with_the_page_at_any_depth(actor):
    path = _append("journal")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"".join(b'{"text": "row-%04d %s"}\n' % (number, b"x" * 400) for number in range(9000)))
    held = _cursor(_read(actor))
    for read in (lambda: _read(actor), lambda: _read(actor, offset=4500, snapshot=held),
                 lambda: _read(actor, offset=10 ** 12, snapshot=held),
                 lambda: project_journal.journal_tail_digest("mine")):
        tracemalloc.start()
        try:
            read()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < path.stat().st_size // 4


def test_a_write_after_an_unfinished_line_keeps_both_rows_and_the_cursor(actor):
    path = _append("journal", 0, 1, 2)
    path.write_bytes(path.read_bytes()[:-1])  # an interrupted writer left its line open
    held = _read(actor, limit=2)
    assert project_journal._journal_write(actor, "note", "row-0003").startswith("OK: journal[mine]")
    assert project_journal.append_journal_milestone("mine", "done", "row-0004") is True
    fresh = _read(actor)
    assert _rows(fresh) == [0, 1, 2, 3, 4] and " unreadable=0 " in fresh
    again = _read(actor, limit=2, snapshot=_cursor(held))
    assert _rows(again) == _rows(held) == [1, 2] and "JOURNAL_APPENDED: " in again


class _Trickle(io.FileIO):
    """Every read answers with one byte."""

    def read(self, size=-1):
        return super().read(1)


def test_a_line_end_read_a_byte_at_a_time_keeps_the_cursor(actor, monkeypatch):
    path = _append("journal", 0, 1, 2)
    path.write_bytes(path.read_bytes()[:-1])  # the cursor ends inside an open line
    held = _read(actor, limit=2)
    assert project_journal.append_journal_milestone("mine", "done", "row-0003") is True  # its LF comes first
    real = pathlib.Path.open
    monkeypatch.setattr(pathlib.Path, "open", lambda self, *args, **kwargs: (
        _Trickle(self) if self == path else real(self, *args, **kwargs)))
    again = _read(actor, limit=2, snapshot=_cursor(held))
    assert _rows(again) == [1, 2] and "JOURNAL_APPENDED: " in again


def test_a_write_that_failed_past_its_row_is_to_be_looked_at_before_it_is_repeated(actor, monkeypatch):
    def all_but_the_line_end(fd, data, _path):
        os.write(fd, data[:-1])
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as full_disk:
        full_disk.setattr("ouroboros.utils._write_fd_fully", all_but_the_line_end)
        answer = project_journal._journal_write(actor, "note", "row-0000")
    assert answer.startswith("⚠️ TOOL_ERROR (journal_write): ") and "journal_read(project_id='mine')" in answer
    assert _rows(_read(actor)) == [0]  # it is there: a blind repeat would double it
    assert project_journal._journal_write(actor, "note", "row-0001").startswith("OK: journal[mine]")
    assert _rows(_read(actor)) == [0, 1]
    def refused(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    with monkeypatch.context() as no_folder:  # nothing could be prepared, so nothing was appended
        no_folder.setattr(pathlib.Path, "mkdir", refused)
        assert project_journal._journal_write(actor, "note", "row-0002").startswith("⚠️ TOOL_ERROR (journal_write): ")
        assert project_journal.append_journal_milestone("mine", "done", "row-0002") is False
    assert _rows(_read(actor)) == [0, 1]


def test_a_journal_close_error_reports_an_unconfirmed_but_readable_row(actor, monkeypatch):
    from ouroboros import utils

    path = _append("journal", 0)
    target_fds, touches = set(), []
    real_close, real_write = os.close, utils._write_fd_fully

    def record_write(fd, data, target):
        real_write(fd, data, target)
        if target == path:
            target_fds.add(fd)

    def fail_after_close(fd):
        real_close(fd)
        if fd in target_fds:
            target_fds.remove(fd)
            raise OSError(errno.EIO, "close confirmation lost")

    monkeypatch.setattr("ouroboros.projects_registry.touch_project", lambda _root, project: touches.append(project))
    with monkeypatch.context() as patch:
        patch.setattr(utils, "_write_fd_fully", record_write)
        patch.setattr(os, "close", fail_after_close)
        answer = project_journal._journal_write(actor, "note", "row-0001")
    assert answer.startswith("⚠️ TOOL_ERROR (journal_write): ") and "journal_read(project_id='mine')" in answer
    assert touches == [] and _rows(_read(actor)) == [0, 1]
    assert project_journal.append_journal_milestone("mine", "done", "row-0002") is True
    assert touches == ["mine"] and _rows(_read(actor)) == [0, 1, 2]


def test_a_writer_kept_from_the_log_lock_appends_nothing_and_says_so(actor, monkeypatch, caplog):
    """Both writers wait for the log's append lock and append nothing without it, so a writer stalled inside its row
    never gets another row in its middle; the automatic milestone is refused in the log, never by raising."""
    path = _append("journal", 0)
    before, lock = path.read_bytes(), jsonl_append_lock_path(path)
    holder = platform_layer.acquire_exclusive_file_lock(lock, timeout_sec=1.0)
    assert holder is not None
    ticks, waits = itertools.count(step=1.0), []  # each look at the clock is a second on: the wait ends unslept
    clock = SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith("__")})
    clock.monotonic = lambda: next(ticks)
    clock.sleep = waits.append
    try:
        with monkeypatch.context() as stalled, caplog.at_level(logging.WARNING, logger=project_journal.__name__):
            stalled.setattr(platform_layer, "time", clock)
            answer = project_journal._journal_write(actor, "note", "row-0001")
            assert project_journal.append_journal_milestone("mine", "done", "row-0002") is False
    finally:
        platform_layer.release_exclusive_file_lock(lock, holder)
    assert answer.startswith("⚠️ TOOL_ERROR (journal_write): ") and "journal_read(project_id='mine')" in answer
    assert path.read_bytes() == before and waits  # it waited out the holder, then wrote nothing
    assert any(record.name == project_journal.__name__ for record in caplog.records)
    assert project_journal._journal_write(actor, "note", "row-0003").startswith("OK: journal[mine]")
    assert _rows(_read(actor)) == [0, 3]


@pytest.mark.parametrize("landed", [True, False])
def test_both_writers_report_the_append_and_touch_the_project_only_when_it_landed(actor, monkeypatch, landed):
    touched = []
    monkeypatch.setattr("ouroboros.projects_registry.touch_project", lambda _root, project: touched.append(project))
    monkeypatch.setattr(project_journal, "append_jsonl", lambda _path, _row, **_options: landed)
    answer = project_journal._journal_write(actor, "note", "row-0000")
    assert answer.startswith("OK: journal[mine]" if landed else "⚠️ TOOL_ERROR (journal_write): ")
    assert project_journal.append_journal_milestone("mine", "done", "row-0001") is landed
    assert touched == (["mine", "mine"] if landed else [])
