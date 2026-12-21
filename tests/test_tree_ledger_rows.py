"""Blackboard rows name the task they came from, so a row is addressable
(forward_to_worker / peek_task take the id as written)."""
from __future__ import annotations

import errno
import json
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import pytest

from ouroboros import task_tree_ledger as ledger


def test_a_row_carries_the_role_and_the_full_task_id():
    row = {"ts": "2026-10-03T10:00:00Z", "kind": "note", "role": "critic",
           "task_id": "0123456789abcdef", "text": "objection"}
    line = ledger._format_tree_ledger_row(row)
    assert "(critic 0123456789abcdef)" in line
    assert "(critic)" not in line


def test_a_row_without_a_role_shows_the_whole_id_not_an_eight_char_prefix():
    row = {"ts": "2026-10-03T10:00:00Z", "kind": "note", "task_id": "0123456789abcdef", "text": "objection"}
    line = ledger._format_tree_ledger_row(row)
    assert "(0123456789abcdef)" in line
    assert "(01234567)" not in line


@pytest.fixture
def opens(tmp_path, monkeypatch):
    observed = []
    real_open = Path.open

    def observe(path, mode="r", *args, **kwargs):
        if path.is_relative_to(tmp_path) and mode == "rb":
            observed.append(path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    return observed


def test_unchanged_rows_cost_one_stat_and_an_append_is_seen(tmp_path, monkeypatch, opens):
    path = ledger.tree_ledger_path("root", data_root=tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{"text":"first"}\n', encoding="utf-8")
    stats = []
    real_stat = type(path).stat
    monkeypatch.setattr(type(path), "stat", lambda p, **kw: stats.append(p) or real_stat(p, **kw))
    assert ledger.tree_ledger_rows("root", data_root=tmp_path) == [{"text": "first"}]
    stats.clear()
    for _ in range(3):
        assert ledger.tree_ledger_rows("root", data_root=tmp_path) == [{"text": "first"}]
    assert opens == [path] and stats == [path] * 3
    with path.open("a", encoding="utf-8") as stream:
        stream.write('{"text":"second"}\n')
    assert ledger.tree_ledger_rows("root", data_root=tmp_path) == [{"text": "first"}, {"text": "second"}]
    assert opens == [path, path]
    path.unlink()
    assert ledger.tree_ledger_rows("root", data_root=tmp_path) == []


def test_the_row_cache_keeps_32_entries_and_several_large_hot_trees(tmp_path, monkeypatch, opens):
    monkeypatch.setattr(ledger, "_ROWS_CACHE", OrderedDict())
    for index in range(35):
        path = ledger.tree_ledger_path(f"root-{index}", data_root=tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"text": str(index)}) + "\n", encoding="utf-8")
        assert ledger.tree_ledger_rows(f"root-{index}", data_root=tmp_path) == [{"text": str(index)}]
    assert len(ledger._ROWS_CACHE) == 32
    assert ledger.tree_ledger_path("root-0", data_root=tmp_path) not in ledger._ROWS_CACHE
    opens.clear()
    hot = {}
    for index, count in enumerate((5000, 5000, 9000)):
        path = ledger.tree_ledger_path(f"large-{index}", data_root=tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text((json.dumps({"text": "x" * 128}) + "\n") * count, encoding="utf-8")
        hot[f"large-{index}"] = (path, count)
    for _ in range(3):
        for root_id, (path, count) in hot.items():
            assert len(ledger.tree_ledger_rows(root_id, data_root=tmp_path)) == count
            assert path in ledger._ROWS_CACHE and len(ledger._ROWS_CACHE) <= 32
    assert opens == [path for path, _count in hot.values()], "interleaved hot trees read only once each"


def test_the_row_cache_bounds_source_bytes_without_cutting_the_read(tmp_path, monkeypatch, opens):
    monkeypatch.setattr(ledger, "_ROWS_CACHE", OrderedDict())
    line = json.dumps({"text": "x" * 4000}) + "\n"
    for index, count in enumerate((1000, 1000, 1000, 2500)):
        path = ledger.tree_ledger_path(f"root-{index}", data_root=tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text(line * count, encoding="utf-8")
        for _ in range(2):
            assert len(ledger.tree_ledger_rows(f"root-{index}", data_root=tmp_path)) == count
        assert sum(held.stat().st_size for held in ledger._ROWS_CACHE) <= 8 * 1024 * 1024
        assert (path in ledger._ROWS_CACHE) is (path.stat().st_size <= 8 * 1024 * 1024)
        assert opens.count(path) == (1 if path.stat().st_size <= 8 * 1024 * 1024 else 2)


@pytest.mark.parametrize("failure", [
    "stat", "open", "signature", "read", "read_missing", "short", "close", "restat", "restat_missing",
])
def test_rows_reject_incomplete_io_in_both_modes_and_recover_without_cache_reset(tmp_path, monkeypatch, failure):
    path = ledger.tree_ledger_path("root", data_root=tmp_path)
    path.parent.mkdir(parents=True)
    raw = b'{"text":"first"}\n{"text":"latest","task_id":"child","needs_parent_attention":true}\n'
    path.write_bytes(raw)
    real_open, real_stat = Path.open, Path.stat
    faults, scanned = [], False

    def fail():
        faults.append(failure)
        raise OSError(errno.ENOENT if failure.endswith("missing") or failure == "open" else errno.EIO, failure)

    def stat_path(target, *args, **kwargs):
        if target == path and (failure == "stat" or (failure.startswith("restat") and scanned)):
            fail()
        return real_stat(target, *args, **kwargs)

    @contextmanager
    def faulty_stream(target, mode, *args, **kwargs):
        nonlocal scanned
        if failure == "open":
            fail()
        scanned = True
        with real_open(target, mode, *args, **kwargs) as stream:
            class Prefix:
                def fileno(self):
                    if failure == "signature":
                        fail()
                    return stream.fileno()

                def __iter__(self):
                    yield next(stream)
                    if failure == "short":
                        faults.append(failure)
                    else:
                        fail()

            yield Prefix() if failure.startswith("read") or failure in {"short", "signature"} else stream
        if failure == "close":
            fail()

    def open_path(target, mode="r", *args, **kwargs):
        if target == path and mode == "rb":
            return faulty_stream(target, mode, *args, **kwargs)
        return real_open(target, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", stat_path)
        patch.setattr(Path, "open", open_path)
        for strict in (False, True):
            scanned = False
            with pytest.raises(OSError):
                ledger.tree_ledger_rows("root", data_root=tmp_path, strict=strict)
        scanned = False
        with pytest.raises(OSError):
            ledger.tree_ledger_attention_after("root", "", task_ids={"child"}, data_root=tmp_path)
        assert faults == [failure] * 3  # each read hit the fault, and I/O errors never retry here
    assert path.read_bytes() == raw
    rows = ledger.tree_ledger_rows("root", data_root=tmp_path, strict=True)
    attention = ledger.tree_ledger_attention_after("root", "", task_ids={"child"}, data_root=tmp_path)
    assert [row["text"] for row in rows] == ["first", "latest"] and attention == rows[1:]


def test_rows_distinguish_an_absent_ledger_from_a_nonregular_path(tmp_path, opens):
    path = ledger.tree_ledger_path("root", data_root=tmp_path)
    assert ledger.tree_ledger_rows("root", data_root=tmp_path, strict=True) == []
    path.mkdir(parents=True)
    with pytest.raises(OSError):
        ledger.tree_ledger_rows("root", data_root=tmp_path)
    assert not opens


@pytest.mark.parametrize("strict_first", [True, False])
def test_malformed_rows_keep_the_same_gaps_across_cached_read_modes(tmp_path, opens, strict_first):
    path = ledger.tree_ledger_path("root", data_root=tmp_path)
    path.parent.mkdir(parents=True)
    normal = b'{"text":"intact"}\n'
    path.write_bytes(b'{"text":"bad \xff"}\n' + normal)
    for strict in (strict_first, not strict_first):
        if strict:
            with pytest.raises(ValueError, match="unreadable_bytes"):
                ledger.tree_ledger_rows("root", data_root=tmp_path, strict=True)
        else:
            assert ledger.tree_ledger_rows("root", data_root=tmp_path) == [{"text": "intact"}]
    assert opens == [path]
    path.write_bytes(normal)
    assert ledger.tree_ledger_rows("root", data_root=tmp_path, strict=True) == [{"text": "intact"}]
