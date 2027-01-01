"""Routing receipts preserve append order, share the compaction baseline across
writers, and reuse only the cached bytes of the same journal generation."""
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest


def _receipt(message, **extra):
    return {"ts": "2026-11-29T00:00:00Z", "type": "chat_annotation", "client_message_id": message,
            "action": "steer_task", "target": "", "status": "delivered", **extra}


def _journal(root, rows):
    path = pathlib.Path(root) / "logs" / "chat_annotations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _canon_ids(path):
    """The whole-file parser's answer: which client ids it reads, a torn tail and all."""
    from ouroboros.utils import iter_jsonl_objects

    return {str(row.get("client_message_id") or "") for row in iter_jsonl_objects(path)}


class _Counted:
    """A file handle that remembers how many bytes were read through it."""

    def __init__(self, handle, tally):
        self._handle, self._tally = handle, tally

    def read(self, size=-1):
        data = self._handle.read(size)
        self._tally[0] += len(data)
        return data


    def __iter__(self):
        for raw in self._handle:
            self._tally[0] += len(raw)
            yield raw

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *exc):
        return self._handle.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._handle, name)


def _watch_reads(monkeypatch, chat_annotations):
    tally = [0]
    opening = chat_annotations._open_journal
    monkeypatch.setattr(chat_annotations, "_open_journal", lambda path: _Counted(opening(path), tally))
    return tally


@pytest.mark.parametrize("change", [
    {"source_chat_id": 2, "source_row_address": "row:2@2026-11-29T00:00:00Z#010203040506"},
    {"source_row_address": "row:1@2026-11-29T00:01:00Z#010203040506"},
    {"target": "another-task"}, {"routing_token": "another-act"},
], ids=["room", "source", "target", "token"])
def test_read_receipt_does_not_settle_a_different_steer(tmp_path, change):
    from ouroboros.chat_annotations import append_chat_annotation

    act = {"action": "steer_task", "source_chat_id": 1, "source_row_address": "row:1@2026-11-29T00:00:00Z#010203040506",
           "routing_token": "act", "target": "task"}
    assert append_chat_annotation(tmp_path, "owner", status="read", **act)
    retained = {}
    assert append_chat_annotation(tmp_path, "owner", status="unconfirmed", retained_read=retained, **{**act, **change})
    assert retained == {}


def test_a_repeated_read_takes_no_bytes_of_an_unchanged_journal(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    path = _journal(tmp_path, [_receipt(f"cm-{index}") for index in range(40)])
    tally = _watch_reads(monkeypatch, chat_annotations)
    first = chat_annotations.latest_chat_annotations(tmp_path)
    assert len(first) == 40 and tally[0] == path.stat().st_size, "the first read takes the whole journal"

    tally[0] = 0
    again = chat_annotations.latest_chat_annotations(tmp_path)
    assert tally[0] == 0, "an unchanged journal is not read again"
    assert again == first


def test_a_grown_journal_is_read_from_where_the_last_read_stopped(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    path = _journal(tmp_path, [_receipt(f"cm-{index}") for index in range(40)])
    tally = _watch_reads(monkeypatch, chat_annotations)
    chat_annotations.latest_chat_annotations(tmp_path)
    before = path.stat().st_size

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_receipt("cm-new")) + "\n")
    tally[0] = 0
    receipts = chat_annotations.latest_chat_annotations(tmp_path)
    assert tally[0] == path.stat().st_size - before, "only what was appended is read"
    assert receipts["cm-new"]["status"] == "delivered"


def test_a_torn_last_record_is_taken_whole_on_the_next_read(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    path = _journal(tmp_path, [_receipt("cm-1")])
    _watch_reads(monkeypatch, chat_annotations)
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {"cm-1"}

    row = json.dumps(_receipt("cm-2"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row[:20])  # a writer that died between its bytes and its newline
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {"cm-1"}, "the torn record waits"

    with path.open("a", encoding="utf-8") as handle:
        handle.write(row[20:] + "\n")
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {"cm-1", "cm-2"}, "the whole record is read"

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_receipt("cm-2"))[:15])  # a second torn record, invalid on its own
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == _canon_ids(path) == {"cm-1", "cm-2"}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_receipt("cm-4")) + "\n")  # a new record joins the torn tail
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == _canon_ids(path) == {"cm-1", "cm-2"}, \
        "the joined line is lost by the whole-file parser; the growing read agrees, without double counting"


def test_a_record_without_its_final_newline_is_read_once_never_twice(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    path = _journal(tmp_path, [_receipt("cm-1")])
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_receipt("cm-2")))  # complete, but the writer never wrote its newline
    _watch_reads(monkeypatch, chat_annotations)
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == _canon_ids(path) == {"cm-1", "cm-2"}

    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_receipt("cm-3")) + "\n")  # a later append joins the unfinished line
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == _canon_ids(path) == {"cm-1"}, \
        "the joined line is exactly what the whole-file parser reads: one record, neither half counted twice"


def test_a_cold_process_pays_the_whole_journal_once(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    path = _journal(tmp_path, [_receipt(f"cm-{index}") for index in range(40)])
    tally = _watch_reads(monkeypatch, chat_annotations)
    chat_annotations.latest_chat_annotations(tmp_path)
    assert tally[0] == path.stat().st_size

    chat_annotations._JOURNALS.clear()  # a fresh process remembers nothing
    tally[0] = 0
    assert len(chat_annotations.latest_chat_annotations(tmp_path)) == 40
    assert tally[0] == path.stat().st_size, "a cold process reads the journal whole"


def test_a_vanished_journal_is_not_remembered_as_empty(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    path = _journal(tmp_path, [_receipt("cm-1")])
    _watch_reads(monkeypatch, chat_annotations)
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {"cm-1"}
    path.unlink()
    assert chat_annotations.latest_chat_annotations(tmp_path) == {}
    _journal(tmp_path, [_receipt("cm-2")])
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {"cm-2"}, "its return is read whole"


def test_a_journal_created_after_the_missing_stat_is_still_addressable(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    parsing = chat_annotations.iter_jsonl_objects

    def appearing(path, *args, **kwargs):
        _journal(tmp_path, [_receipt(7, routing_token="act")])
        return parsing(path, *args, **kwargs)

    monkeypatch.setattr(chat_annotations, "iter_jsonl_objects", appearing)
    assert chat_annotations.chat_annotation_receipt(tmp_path, "7", "act")["client_message_id"] == 7


def test_the_address_states_keep_their_own_keys(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    path = _journal(tmp_path, [
        _receipt("cm-1", source_chat_id=1, source_row_address="row:abc"),
        _receipt("cm-1", source_chat_id=1, source_row_address=""),
        _receipt("cm-1", source_chat_id=1),
    ])
    _watch_reads(monkeypatch, chat_annotations)
    index = chat_annotations._annotation_index(path, by_token=True)
    assert {key[-1] for key in index} == {"row:abc", None, ""}, "exact, stated-empty and omitted stay apart"
    selected = chat_annotations._annotation_index(path, by_token=True, message_ids={"cm-1"})
    assert list(selected.items()) == list(index.items())

    chat_annotations._JOURNALS.clear()  # the same journal read whole again
    assert chat_annotations._annotation_index(path, by_token=True) == index


def test_a_poll_for_named_messages_walks_only_their_rows(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    head = [
        _receipt("cm-mine", source_chat_id=1, source_row_address="row:mine", routing_token="mine", status="queued"),
        _receipt(7, source_chat_id=2, source_row_address="row:seven", routing_token="seven-first",
                 options=[{"tags": ["keep"]}]),
    ]
    end = [
        dict(head[0], status="delivered"),
        _receipt(7, source_chat_id=2, source_row_address="row:seven", routing_token="seven-last"),
    ]
    path = _journal(tmp_path, [*head, *(_receipt(f"cm-foreign-{i}") for i in range(300)), *end])
    sources = [(1, "cm-mine", "row:mine"), (2, 7, "row:seven")]
    expected = [("7", head[1]), ("cm-mine", end[0]), ("7", end[1])]
    tally = _watch_reads(monkeypatch, chat_annotations)
    full = chat_annotations._annotation_index(path, by_token=True)
    assert tally[0] == path.stat().st_size, "the first read takes the whole journal"
    assert [(key[1], row) for key, row in full.items() if key[1] in {"cm-mine", "7"}] == expected

    visited = []

    class WatchedRows:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            selected = self.items[index]
            visited.extend(selected if isinstance(index, slice) else (selected,))
            return selected

    loading = chat_annotations._journal_rows

    def reading(path):
        items, tail, by_message = loading(path)
        return WatchedRows(items), tail, by_message

    monkeypatch.setattr(chat_annotations, "_journal_rows", reading)
    tally[0] = 0
    asked = chat_annotations.message_receipts(tmp_path, sources)
    assert asked == expected
    assert visited == [*head, *end], "observe row access before it can be hidden by filtering"
    assert tally[0] == 0, "a repeated poll of an unchanged journal reads nothing"
    asked[0][1]["options"][0]["tags"].append("caller edit")

    appended = (json.dumps(_receipt("cm-foreign-300")) + "\n").encode("utf-8")
    with path.open("ab") as handle:
        handle.write(appended)
    tally[0] = 0
    visited.clear()
    assert chat_annotations.message_receipts(tmp_path, sources) == expected
    assert visited == [*head, *end], "a grown journal still walks only the named rows"
    assert tally[0] == len(appended), "a poll after a foreign append reads only the appended bytes"


def test_threads_reading_one_journal_stay_consistent(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from ouroboros import chat_annotations

    _journal(tmp_path, [_receipt(f"cm-{index}") for index in range(50)])
    _watch_reads(monkeypatch, chat_annotations)
    snapshots = [set(chat_annotations.latest_chat_annotations(tmp_path))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        reads = [pool.submit(chat_annotations.latest_chat_annotations, tmp_path) for _ in range(40)]
        for turn in range(3):  # appends land while the pool reads
            assert chat_annotations.append_chat_annotation(tmp_path, f"cm-live-{turn}", action="steer_task",
                                                          status="delivered")
            snapshots.append(set(chat_annotations.latest_chat_annotations(tmp_path)))
        for read in reads:
            assert set(read.result()) in snapshots, "every concurrent read sees a whole snapshot"


def _patch_compaction(monkeypatch, module, threshold, carried):
    from ouroboros import dialogue_store

    monkeypatch.setattr(module, "_COMPACT_AT_BYTES", threshold)
    monkeypatch.setattr(dialogue_store, "range_coverage", lambda root, kind: {"imported": True, "gaps": False})
    monkeypatch.setattr(dialogue_store, "carried_ids", lambda root, ids: carried(ids))


def test_compaction_and_legacy_placement_keep_the_whole_message_id(tmp_path, monkeypatch):
    from ouroboros import chat_annotations as journal, dialogue_store as ds

    live, absent = "only\x00live", "pfx\x00absent"
    for message in (live, "pfx", "ordinary"):
        ds.append(tmp_path, "chat", {"ts": "2026-04-08T10:00:00Z", "chat_id": 22, "direction": "in",
                                     "client_message_id": message, "text": "Seeds"})
    wanted = [live, absent, "ordinary"]
    path = _journal(tmp_path, [_receipt(message) for message in wanted])
    monkeypatch.setattr(journal, "_COMPACT_AT_BYTES", 1)
    journal._compact_annotations_locked(tmp_path, path)
    assert _canon_ids(path) == {live, "ordinary"}
    assert ds.annotation_rooms(tmp_path, wanted) == {live: 22, "ordinary": 22}


def test_a_compaction_that_cannot_remove_anything_rewrites_nothing(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    _patch_compaction(monkeypatch, chat_annotations, 500, carried=set)  # every receipt survives
    path = pathlib.Path(tmp_path) / "logs" / "chat_annotations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(_receipt(f"cm-{index}")) + "\n" for index in range(6)), encoding="utf-8")
    assert path.stat().st_size >= 500

    original = path.stat().st_ino
    for index in range(2):
        assert chat_annotations.append_chat_annotation(tmp_path, f"cm-live-{index}", action="steer_task",
                                                      status="delivered")
        assert path.stat().st_ino == original, "a journal that keeps everything is never rewritten"
    assert len(chat_annotations.latest_chat_annotations(tmp_path)) == 8

    monkeypatch.setattr(chat_annotations, "_COMPACT_AT_BYTES", 1)  # the growth it waits for has come
    assert chat_annotations.append_chat_annotation(tmp_path, "cm-live-last", action="steer_task", status="delivered")
    assert path.stat().st_ino == original, "checking again still does not replace a journal with nothing to remove"
    assert len(chat_annotations.latest_chat_annotations(tmp_path)) == 9, "every receipt is still there"


def test_a_compaction_that_can_remove_rows_rewrites_once_and_then_waits(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    _patch_compaction(monkeypatch, chat_annotations, 500, carried=lambda ids: set())  # nothing survives
    path = pathlib.Path(tmp_path) / "logs" / "chat_annotations.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(_receipt(f"cm-{index}")) + "\n" for index in range(6)), encoding="utf-8")

    original = path.stat().st_ino
    assert chat_annotations.append_chat_annotation(tmp_path, "cm-live", action="steer_task", status="delivered")
    assert path.stat().st_ino != original, "a compaction with rows to remove rewrites the journal"
    assert chat_annotations.latest_chat_annotations(tmp_path) == {}, "the patched store keeps nothing"
    compacted = path.stat().st_ino

    assert chat_annotations.append_chat_annotation(tmp_path, "cm-live-2", action="steer_task", status="delivered")
    assert path.stat().st_ino == compacted, "below the threshold the journal is not compacted again"
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {"cm-live-2"}


def test_compaction_removes_a_superseded_record_even_when_encoding_grows(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    kept = _receipt("keep", routing_token="act", options=[{"tags": list(range(512))}])
    older = _receipt("keep", routing_token="act", status="queued")
    path = _journal(tmp_path, [])
    source = (json.dumps(older, separators=(",", ":")) + "\n\n{broken\n"
              + json.dumps(kept, separators=(",", ":"))).encode("utf-8")  # valid object at EOF, no LF
    path.write_bytes(source)
    assert len((json.dumps(kept, ensure_ascii=False) + "\n").encode("utf-8")) > len(source)
    _patch_compaction(monkeypatch, chat_annotations, 1, carried=set)

    chat_annotations._compact_annotations_locked(tmp_path, path)  # no concurrent writer in this fixture
    assert json.loads(path.read_bytes()) == kept


@pytest.mark.parametrize("tail", [b"", b"{unfinished"])
def test_compaction_removes_a_rejected_whole_line_with_all_receipts_retained(tmp_path, monkeypatch, tail):
    from ouroboros import chat_annotations as journal

    first = _receipt("cm-keep", routing_token="first")
    second = _receipt("cm-keep", routing_token="second")
    path = _journal(tmp_path, [first, second])
    with path.open("ab") as handle:
        handle.write(b"{broken\n" + tail)
    assert list(journal._annotation_index(path, by_token=True).values()) == [first, second]
    _patch_compaction(monkeypatch, journal, 1, carried=set)
    if tail:
        before = path.read_bytes()
        journal._compact_annotations_locked(tmp_path, path)  # no concurrent writer in this fixture
        assert path.read_bytes() == before

    assert journal.append_chat_annotation(tmp_path, "cm-new", action="steer_task", status="delivered")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert rows[:2] == [first, second]
    assert [row["client_message_id"] for row in rows] == ["cm-keep", "cm-keep", "cm-new"]


def _second_writer_module():
    """A second process's module state: the same code, its own journal memory."""
    import importlib.util
    from ouroboros import chat_annotations

    spec = importlib.util.spec_from_file_location("chat_annotations_second_writer", chat_annotations.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_first_noop_checkpoint_reuses_only_the_writers_snapshot(tmp_path, monkeypatch):
    from ouroboros import chat_annotations as writer

    reader = _second_writer_module()
    _patch_compaction(monkeypatch, writer, 500, carried=set)
    path = _journal(tmp_path, [_receipt(f"cm-{index}") for index in range(6)])
    hint = path.with_name(writer._COMPACTION_NAME)
    assert not hint.exists() and path.stat().st_size >= 500
    before = reader.latest_chat_annotations(tmp_path)
    writer_reads = _watch_reads(monkeypatch, writer)
    reader_reads = _watch_reads(monkeypatch, reader)

    assert writer.append_chat_annotation(tmp_path, "cm-new", action="steer_task", status="delivered")
    assert hint.is_file()
    size = path.stat().st_size
    assert writer_reads[0] == size
    writer_reads[0] = 0
    after = writer.latest_chat_annotations(tmp_path)
    assert set(after) == set(before) | {"cm-new"}
    assert writer_reads[0] == 0
    assert reader.latest_chat_annotations(tmp_path) == after
    assert reader_reads[0] == size


def test_two_writers_share_the_baseline_for_updates_of_a_retained_receipt(tmp_path, monkeypatch):
    from ouroboros import chat_annotations
    from ouroboros.utils import iter_jsonl_objects

    second = _second_writer_module()
    writers = (chat_annotations, second)
    for module in writers:
        _patch_compaction(monkeypatch, module, 2048, carried=set)
    rows = [_receipt(f"cm-{index}") for index in range(24)]
    path = _journal(tmp_path, [*rows, _receipt("cm-active", routing_token="act")])
    assert path.stat().st_size > 2048
    hint = path.with_name(chat_annotations._COMPACTION_NAME)
    journal_reads = [_watch_reads(monkeypatch, module) for module in writers]
    hint_reads, hint_writes, rewrites = [0], [], []
    open_path = pathlib.Path.open
    write_hint, replace_journal = chat_annotations.write_bytes_atomic, chat_annotations.replace_atomic

    def opening(candidate, *args, **kwargs):
        handle = open_path(candidate, *args, **kwargs)
        return _Counted(handle, hint_reads) if candidate == hint else handle

    def writing(candidate, data, **kwargs):
        assert candidate == hint
        write_hint(candidate, data, **kwargs)
        hint_writes.append(len(data))

    def replacing(tmp, target):
        assert target == path
        old_bytes, new_bytes = target.stat().st_size, tmp.stat().st_size
        replace_journal(tmp, target)
        rewrites.append((old_bytes, new_bytes))

    monkeypatch.setattr(pathlib.Path, "open", opening)
    for module in writers:
        monkeypatch.setattr(module, "replace_atomic", replacing)
        monkeypatch.setattr(module, "write_bytes_atomic", writing)

    for turn in range(10):
        assert writers[turn % 2].append_chat_annotation(
            tmp_path, "cm-active", action="steer_task", status="read" if turn % 2 else "delivered",
            routing_token="act")
    assert len(rewrites) == 1
    [(before, after)] = rewrites
    assert after > 2048 and 0 < path.stat().st_size - after < 2048
    assert [tally[0] for tally in journal_reads] == [before, 0]
    assert hint_writes == [hint.stat().st_size] and 0 < hint_writes[0] < 256
    assert hint_reads[0] == 9 * hint_writes[0]
    print(f"JSONL parse_read={before} B, rewrites=1, rewrite_bytes={after} B; "
          f"hint read={hint_reads[0]} B, overwrites=1, overwrite_bytes={hint_writes[0]} B")

    # An old-format parser reads the retained legacy records without consulting the hint.
    old_format = list(iter_jsonl_objects(path))
    assert old_format[:len(rows)] == rows and len(old_format) == len(rows) + 10
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {
        row["client_message_id"] for row in rows
    } | {"cm-active"}
    assert second.chat_annotation_receipt(tmp_path, "cm-active", "act")["status"] == "read"


@pytest.mark.parametrize("fault", ["missing", "malformed"])
def test_lost_compaction_hint_does_not_lose_receipts(tmp_path, monkeypatch, fault):
    from ouroboros import chat_annotations as journal

    _patch_compaction(monkeypatch, journal, 1, carried=set)
    path = _journal(tmp_path, [_receipt("old")])
    assert journal.append_chat_annotation(tmp_path, "new", action="steer_task", status="delivered")
    hint = path.with_name(journal._COMPACTION_NAME)
    assert hint.is_file()
    before = path.read_bytes()
    expected = journal.latest_chat_annotations(tmp_path)
    assert set(expected) == {"old", "new"}
    if fault == "missing":
        hint.unlink()
    else:
        hint.write_bytes(b"not JSON")
    tally = _watch_reads(monkeypatch, journal)
    assert journal.latest_chat_annotations(tmp_path) == expected
    assert tally[0] == len(before)
    tally[0] = 0
    assert journal.latest_chat_annotations(tmp_path) == expected
    assert tally[0] == (0 if fault == "missing" else len(before))
    assert path.read_bytes() == before


def test_a_replacement_generation_does_not_reuse_an_old_prefix(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    second = _second_writer_module()
    _patch_compaction(monkeypatch, second, 1, carried=lambda ids: set(ids) - {"gone"})
    path = _journal(tmp_path, [_receipt("gone"), _receipt("keep")])
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == {"gone", "keep"}
    remembered = chat_annotations._JOURNALS[str(path)]
    assert second.append_chat_annotation(tmp_path, "cm-new", action="steer_task", status="delivered",
                                         detail="a longer replacement " * 16)

    current = path.stat()
    assert current.st_size > remembered.size
    # Give the old cached file the replacement's device/inode, as on reuse.
    remembered.dev, remembered.ino = current.st_dev, current.st_ino
    tally = _watch_reads(monkeypatch, chat_annotations)
    assert set(chat_annotations.latest_chat_annotations(tmp_path)) == _canon_ids(path) == {"keep", "cm-new"}
    assert tally[0] == current.st_size


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="fork lifecycle is unavailable")
def test_the_registered_fork_hook_replaces_the_lock_and_empty_cache(tmp_path, monkeypatch):
    hooks = []
    monkeypatch.setattr(os, "register_at_fork", lambda *, after_in_child: hooks.append(after_in_child))
    writer = _second_writer_module()
    path = _journal(tmp_path, [_receipt("keep")])
    assert "keep" in writer.latest_chat_annotations(tmp_path)
    lock, cache = writer._CACHE_LOCK, writer._JOURNALS
    with lock:
        [reset] = hooks
        reset()
        assert writer._CACHE_LOCK is not lock and writer._JOURNALS is not cache
        assert not writer._JOURNALS
        tally = _watch_reads(monkeypatch, writer)
        assert "keep" in writer.latest_chat_annotations(tmp_path)
        assert tally[0] == path.stat().st_size


def test_task_receipts_select_and_reduce_one_journal_snapshot(tmp_path, monkeypatch):
    from ouroboros import chat_annotations

    kept = _receipt("keep", source_chat_id=1, source_row_address="row:keep", target="task")
    older = _receipt("moved", source_chat_id=1, source_row_address="row:moved", target="task")
    _journal(tmp_path, [older, kept, dict(older, target="other")])
    loads, real = [], chat_annotations._journal_rows

    def reading(path):
        loads.append(path)
        return real(path)

    monkeypatch.setattr(chat_annotations, "_journal_rows", reading)
    assert chat_annotations.addressed_task_receipts(tmp_path, {"task"}) == {(1, "keep", "row:keep"): kept}
    assert len(loads) == 1


# Each picker claimant has its own process-local journal cache.
_CLAIM = """
import json, pathlib, sys, time
from ouroboros.chat_annotations import append_chat_annotation
root, name = pathlib.Path(sys.argv[1]), sys.argv[2]
(root / f"ready-{name}").touch()
deadline = time.monotonic() + 30
while not (root / "go").exists():
    if time.monotonic() > deadline:
        sys.exit("no start signal within 30 s")
    time.sleep(0.002)
print(json.dumps(append_chat_annotation(root, "cm-pick", action="steer_task", status="dispatch_pending",
                                        routing_token=name, require_latest_status={"needs_manual_target"})))
"""


def test_two_processes_claiming_one_picker_card_leave_one_first_choice(tmp_path):
    from ouroboros import chat_annotations
    from ouroboros.utils import iter_jsonl_objects

    package = str(pathlib.Path(chat_annotations.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package, os.environ.get("PYTHONPATH", "")]))}
    path = _journal(tmp_path, [_receipt("cm-pick", status="needs_manual_target", routing_token="card")])
    claimants = {name: subprocess.Popen([sys.executable, "-c", _CLAIM, str(tmp_path), name], env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for name in ("first", "second")}
    deadline = time.monotonic() + 60
    while not all((tmp_path / f"ready-{name}").exists() for name in claimants):
        assert time.monotonic() < deadline, "a claimant never became ready"
        assert all(process.poll() is None for process in claimants.values()), "a claimant exited before the start"
        time.sleep(0.01)
    (tmp_path / "go").touch()
    won = {}
    for name, process in claimants.items():
        out, err = process.communicate(timeout=60)
        assert process.returncode == 0, err
        won[name] = json.loads(out.strip().splitlines()[-1])
    assert sorted(won.values()) == [False, True], won
    winner = next(name for name, claimed in won.items() if claimed)
    assert [row["routing_token"] for row in iter_jsonl_objects(path) if row["status"] == "dispatch_pending"] == [winner]


def test_an_append_behind_an_unterminated_record_keeps_the_former_records(tmp_path, monkeypatch):
    """An ordinary append separates an unterminated legacy record inside its lock and fsync."""
    from ouroboros import chat_annotations
    from ouroboros.utils import iter_jsonl_objects

    path = _journal(tmp_path, [_receipt("cm-1")])
    with path.open("ab") as handle:
        handle.write(json.dumps(_receipt("cm-2"), ensure_ascii=False).encode("utf-8"))
    former = path.read_bytes()
    assert not former.endswith(b"\n")
    synced, real = [], os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(os.fstat(fd).st_ino), real(fd))[1])
    assert chat_annotations.append_chat_annotation(tmp_path, "cm-3", action="steer_task", status="delivered")
    assert path.read_bytes().startswith(former + b"\n") and synced == [path.stat().st_ino]
    records = list(iter_jsonl_objects(path))
    assert records[:2] == [_receipt("cm-1"), _receipt("cm-2")] and records[2]["client_message_id"] == "cm-3"
    assert list(chat_annotations._annotation_index(path)) == [(None, "cm-1", ""), (None, "cm-2", ""), (None, "cm-3", "")]
    before = path.stat().st_size
    assert chat_annotations.append_chat_annotation(tmp_path, "cm-4", action="steer_task", status="delivered")
    appended = path.read_bytes()[before:]
    assert appended.startswith(b"{") and appended.count(b"\n") == 1 and appended.endswith(b"\n")
