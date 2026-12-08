"""Focused coverage for archive-aware, exact-provenance chat recall."""

from __future__ import annotations

import json
import os
import re

from ouroboros.memory import Memory
from ouroboros import dialogue_store as ds
from tests._dialogue import import_all
from ouroboros.tools.control import get_tools


def _row(ts: str, text: str, *, actor: str = "u-1", **transport: str) -> dict:
    return {
        "ts": ts,
        "direction": "in",
        "text": text,
        "sender_label": "Alex",
        "sender_session_id": actor,
        "transport": {
            "provider": transport.get("provider", "telegram"),
            "account_id": transport.get("account_id", "bot-1"),
            "conversation_id": transport.get("conversation_id", "room-1"),
            "thread_id": transport.get("thread_id", "topic-1"),
            "actor": {"platform_actor_id": actor, "username": "alex"},
        },
    }


def _write(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_chat_history_combines_archive_and_live_with_shared_provenance(tmp_path):
    _write(tmp_path / "archive" / "chat_20260820T000000.jsonl", [
        _row("2026-08-20T09:00:00Z", "archived hello"),
    ])
    _write(tmp_path / "logs" / "chat.jsonl", [
        _row("2026-08-21T09:00:00Z", "live hello"),
    ])

    import_all(tmp_path)
    history = Memory(tmp_path).chat_history(count=2)

    assert history.index("archived hello") < history.index("live hello")
    assert "Alex [provider=telegram; account=bot-1; conversation=room-1; thread=topic-1]" in history


def test_chat_history_exact_provenance_and_inclusive_date_filters(tmp_path):
    _write(tmp_path / "archive" / "chat_20260820T000000.jsonl", [
        _row("2026-08-20T08:59:59Z", "too early"),
        _row("2026-08-20T09:00:00Z", "matching archived"),
    ])
    _write(tmp_path / "logs" / "chat.jsonl", [
        _row("2026-08-20T10:00:00+00:00", "matching live"),
        _row("2026-08-20T10:00:00Z", "wrong actor", actor="u-2"),
        _row("2026-08-20T10:00:00Z", "wrong room", conversation_id="room-2"),
        _row("2026-08-20T10:00:01Z", "too late"),
    ])

    import_all(tmp_path)
    history = Memory(tmp_path).chat_history(
        count=20,
        provider="telegram",
        account_id="bot-1",
        conversation_id="room-1",
        thread_id="topic-1",
        actor_id="u-1",
        date_from="2026-08-20T09:00:00Z",
        date_to="2026-08-20T10:00:00Z",
    )

    assert "matching archived" in history and "matching live" in history
    assert "too early" not in history and "too late" not in history
    assert "wrong actor" not in history and "wrong room" not in history


def test_chat_history_old_call_keeps_search_offset_count_result(tmp_path):
    _write(tmp_path / "logs" / "chat.jsonl", [
        {"ts": "2026-08-21T09:00:00Z", "direction": "in", "text": "match one"},
        {"ts": "2026-08-21T09:01:00Z", "direction": "in", "text": "ignore"},
        {"ts": "2026-08-21T09:02:00Z", "direction": "in", "text": "match two"},
        {"ts": "2026-08-21T09:03:00Z", "direction": "in", "text": "match three"},
    ])

    legacy = Memory(tmp_path).chat_history(count=1, offset=1, search="MATCH")
    assert "Showing 1 of 3 messages; 1 older remain." in legacy
    assert "live offset" in legacy and "shift" in legacy
    assert "← [2026-08-21T09:02] [User] match two" in legacy
    exhausted = Memory(tmp_path).chat_history(count=1, offset=99, search="MATCH")
    assert exhausted.startswith("Showing 0 of 3 messages; matching history is exhausted at offset=99.")
    assert "no messages matching query" not in exhausted


def test_chat_history_snapshot_refuses_append_between_pages(tmp_path):
    _write(tmp_path / "logs" / "chat.jsonl", [
        _row(f"2026-08-21T09:0{index}:00Z", text)
        for index, text in enumerate(("match a", "match b", "match c"))
    ])
    memory = Memory(tmp_path)

    first = memory.chat_history(count=2, search="MATCH")
    snapshot = re.search(r"snapshot=([0-9a-f]{64})", first)
    assert snapshot is not None
    assert "match b" in first and "match c" in first

    ds.append(tmp_path, "chat", _row("2026-08-21T09:03:00Z", "match d"))

    second = memory.chat_history(
        count=2, offset=2, search="match", snapshot=snapshot.group(1),
    )
    assert second.startswith("CHAT_HISTORY_SNAPSHOT_CHANGED:")
    assert "restart with offset=0" in second
    assert "match a" not in second and "match b" not in second


def test_chat_history_snapshot_pages_when_source_is_unchanged(tmp_path):
    _write(tmp_path / "logs" / "chat.jsonl", [
        _row(f"2026-08-21T09:0{index}:00Z", text)
        for index, text in enumerate(("match a", "match b", "match c"))
    ])
    memory = Memory(tmp_path)

    first = memory.chat_history(count=2, search="match")
    snapshot = re.search(r"snapshot=([0-9a-f]{64})", first)
    assert snapshot is not None
    second = memory.chat_history(
        count=2, offset=2, search="MATCH", snapshot=snapshot.group(1),
    )

    assert "match a" in second
    assert "match b" not in second and "match c" not in second
    assert f"snapshot={snapshot.group(1)}" in second
    mismatch = memory.chat_history(
        count=2, offset=2, search="different query", snapshot=snapshot.group(1),
    )
    assert mismatch.startswith("CHAT_HISTORY_SNAPSHOT_CHANGED:")


def test_chat_history_snapshot_freezes_the_upper_bound_during_capture(tmp_path, monkeypatch):
    ds.append(tmp_path, "chat", _row("2026-08-21T09:00:00Z", "first"))
    memory = Memory(tmp_path)
    original = ds.iter_rows
    appended = False

    def read_then_append(root, stream, **kwargs):
        nonlocal appended
        if not appended:
            appended = True
            ds.append(root, stream, _row("2026-08-21T09:01:00Z", "second"))
        yield from original(root, stream, **kwargs)

    monkeypatch.setattr(ds, "iter_rows", read_then_append)
    entries, coverage = memory.read_chat_generations()
    assert [row["text"] for row in entries] == ["first"]
    assert coverage["capture_attempts"] == 1 and coverage["snapshot_stable"] is True
    assert [row["text"] for row in memory.read_chat_generations()[0]] == ["first", "second"]


def test_chat_history_gap_never_claims_complete_or_exhausted(tmp_path):
    path = tmp_path / "logs" / "chat.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(
        b'{"ts":"2026-08-21T09:00:00Z","direction":"in","text":"match valid"}\n'
        b'{"direction":"in","text":"match hidden"\n'
    )

    first = Memory(tmp_path).chat_history(count=1, search="match")
    exhausted = Memory(tmp_path).chat_history(count=1, offset=99, search="match")

    assert "1 observed messages" in first
    assert "completeness unknown" in first
    assert "0 older remain" not in first
    assert "no further observed matches" in exhausted
    assert "matching history is exhausted" not in exhausted
    assert "jsonl_malformed" in exhausted


def test_explicit_chat_history_surfaces_missing_consolidation_generation(tmp_path):
    _write(tmp_path / "logs" / "chat.jsonl", [_row("2026-08-21T09:00:00Z", "survivor")])
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "dialogue_meta.json").write_text(json.dumps({
        "last_consolidated_offset": 50,
        "chat_log_signature": {"first_line_sha256": "f" * 64, "size": 999},
    }), encoding="utf-8")

    result = Memory(tmp_path).chat_history(count=20)

    assert "survivor" in result
    assert "consolidation_cursor_generation_missing" in result
    assert "completeness unknown" in result

    (tmp_path / "logs" / "chat.jsonl").unlink()
    no_survivors = Memory(tmp_path).chat_history(count=20)
    assert "consolidation_cursor_generation_missing" in no_survivors
    assert "completeness unknown" in no_survivors


def test_chat_history_reads_the_frozen_cursor_gap_and_a_durable_gap_block(tmp_path):
    """The old writer is retired, but its frozen cursor and blocks are still read: a cursor
    whose generation is gone stays a typed gap, and a durable gap block it once wrote is
    reported beside it, changing the snapshot a stale page was cut from."""
    _write(tmp_path / "logs" / "chat.jsonl", [_row("2026-08-21T09:00:00Z", "survivor")])
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "dialogue_meta.json").write_text(json.dumps({
        "last_consolidated_offset": 50,
        "chat_log_signature": {"first_line_sha256": "f" * 64, "size": 999},
    }), encoding="utf-8")
    memory = Memory(tmp_path)

    first = memory.chat_history(count=20)
    old_snapshot = re.search(r"snapshot=([0-9a-f]{64})", first)
    assert old_snapshot is not None
    assert "consolidation_cursor_generation_missing" in first
    assert "durable_consolidation_gap" not in first

    (memory_dir / "dialogue_blocks.json").write_text(json.dumps([{
        "ts": "2026-08-21T10:00:00Z", "type": "summary", "range": "unknown", "message_count": 0,
        "gap_id": "gap:" + "f" * 64,
        "content": "[MEMORY GAP] The chat-log generation holding the consolidation cursor could not be located.",
    }]), encoding="utf-8")
    second = memory.chat_history(count=20)
    stale_page = memory.chat_history(count=20, snapshot=old_snapshot.group(1))
    assert "durable_consolidation_gap" in second
    assert "completeness unknown" in second
    assert stale_page.startswith("CHAT_HISTORY_SNAPSHOT_CHANGED:")


def test_chat_history_recognizes_legacy_memory_gap_block_without_gap_id(tmp_path):
    _write(tmp_path / "logs" / "chat.jsonl", [_row("2026-08-21T09:00:00Z", "survivor")])
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "dialogue_blocks.json").write_text(json.dumps([{
        "ts": "2026-08-21T10:00:00Z",
        "type": "summary",
        "range": "unknown",
        "message_count": 0,
        "content": "[MEMORY GAP] Legacy durable discontinuity.",
    }]), encoding="utf-8")

    result = Memory(tmp_path).chat_history(count=20)

    assert "durable_consolidation_gap" in result
    assert "completeness unknown" in result


def _durable(memory):
    """The durable-gap part of one capture's coverage, and the coverage itself."""
    from ouroboros.dialogue_recall import capture_coverage

    coverage = capture_coverage(memory, upper=0, matched=0,
                                imported={"pending": False, "mismatch": False, "imported": False})
    return [gap for gap in coverage["gaps"] if gap["kind"] == "durable_consolidation_gap"], coverage


def _gap_blocks(path, *gap_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{"gap_id": gap_id, "content": "[MEMORY GAP] lost"} for gap_id in gap_ids]),
                    encoding="utf-8")


def test_durable_gap_blocks_are_parsed_once_per_file_identity_and_handed_out_as_copies(tmp_path, monkeypatch):
    from ouroboros import utils

    monkeypatch.setattr(utils, "_RACY_NS", -1)  # written just now: let the file identity alone decide
    parses = []
    load = Memory._load_json_blocks
    monkeypatch.setattr(Memory, "_load_json_blocks", lambda self, path: parses.append(path) or load(self, path))
    _gap_blocks(tmp_path / "memory" / "dialogue_blocks.json", "gap:a", "gap:b")
    memory = Memory(tmp_path)
    expected = memory._durable_dialogue_gaps()
    parses.clear()

    gaps, coverage = _durable(memory)
    assert (gaps, coverage["durable_gap_ids"]) == expected
    gaps[0]["gap_id"] = "mutated"
    coverage["durable_gap_ids"].append("mutated")
    gaps, coverage = _durable(memory)
    assert (gaps, coverage["durable_gap_ids"]) == expected
    assert len(parses) == 1


def test_durable_gap_blocks_follow_every_change_of_the_file_at_once(tmp_path, monkeypatch):
    from ouroboros import utils

    monkeypatch.setattr(utils, "_RACY_NS", -1)
    blocks = tmp_path / "memory" / "dialogue_blocks.json"
    memory = Memory(tmp_path)
    assert _durable(memory)[1]["durable_gap_ids"] == []
    _gap_blocks(blocks, "gap:a")  # appears after a read that found none
    assert _durable(memory)[1]["durable_gap_ids"] == ["gap:a"]
    _gap_blocks(blocks, "gap:a", "gap:bb")  # rewritten in place
    assert _durable(memory)[1]["durable_gap_ids"] == ["gap:a", "gap:bb"]
    _gap_blocks(blocks.with_name("next.json"), "gap:c")
    os.replace(blocks.with_name("next.json"), blocks)  # an atomic replace: a new inode
    assert _durable(memory)[1]["durable_gap_ids"] == ["gap:c"]
    blocks.unlink()
    assert _durable(memory)[1]["durable_gap_ids"] == []


def test_chat_history_tool_exposes_only_exact_filter_fields():
    tool = next(entry for entry in get_tools() if entry.name == "chat_history")
    assert set(tool.schema["parameters"]["properties"]) == {
        "count", "offset", "search", "provider", "account_id", "conversation_id",
        "thread_id", "actor_id", "date_from", "date_to", "snapshot",
        "words", "room_id", "voice", "order",  # the words reader (tests/test_chat_history_words.py)
    }
    assert tool.schema["parameters"]["additionalProperties"] is False


def test_a_blocks_path_that_cannot_be_identified_answers_as_the_reader_does(tmp_path):
    from ouroboros import dialogue_recall

    memory = Memory(tmp_path)
    assert dialogue_recall._durable_gaps(memory) == memory._durable_dialogue_gaps() == ([], [])  # no file at all
    link = tmp_path / "memory" / "dialogue_blocks.json"
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(link)  # a link to itself: resolving it fails, and the reader sees no file
    except (OSError, NotImplementedError):
        return  # a platform that grants no symlink here
    assert dialogue_recall._durable_gaps(memory) == memory._durable_dialogue_gaps() == ([], [])
