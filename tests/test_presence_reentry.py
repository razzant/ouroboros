"""Exact reentry facts through a real frozen Presence registry, without chat_history.

These are local consumer tests: real source store, task scope and tool dispatch;
no model, provider, HTTP process or Slack transport is involved.
"""

from dataclasses import replace
import hashlib
import json
import re

import pytest

from ouroboros import presence_continuation as pc, dialogue_store as ds
from ouroboros.task_results import write_task_result
from tests.test_presence_continuation_seams import KEY, _append, _binding, _row
from tests.test_presence_own_work import _ceiling, _registry


def _actor(root):
    ceiling = _ceiling()
    ceiling = replace(ceiling, tool_grants=tuple(grant for grant in ceiling.tool_grants
                                                if grant.name not in {"chat_history", "read_file"}))
    registry, ctx = _registry(root, ceiling, key=KEY, task_id="turn-me")
    write_task_result(root, ctx.task_id, "running", metadata=ctx.task_metadata)
    assert "chat_history" not in {item["function"]["name"] for item in registry.schemas()}
    return registry, ctx


def _reader(note):
    return json.loads(re.search(r'get_task_result\((\{[^\n]+?\})\)', note).group(1))


def _read_all(registry, arguments):
    projection = json.loads(registry.execute("get_task_result", arguments))["presence_reentry_source"]
    parts = []
    for start in range(0, projection["complete_chars"], 2000):
        page = json.loads(registry.execute("get_task_result", {
            **arguments, "source_start_char": start,
            "source_end_char": min(start + 2000, projection["complete_chars"]),
        }))["presence_reentry_source"]
        parts.append(page["text"])
        assert page["complete_sha256"] == arguments["presence_reentry_sha256"]
    return json.loads("".join(parts))


def test_large_single_message_is_fully_readable_inside_frozen_ceiling(tmp_path):
    registry, ctx = _actor(tmp_path)
    _append(tmp_path, _row(KEY, "before"))
    cursor = pc._chat_cursor(tmp_path)
    text = "start " + "full words\n" * 4000 + " THE LAST WORDS"
    _append(tmp_path, _row(KEY, text))
    note = pc.reentry_note(_binding(tmp_path, cursor), ctx)
    assert "every row" not in note and "1 earlier row(s)" in note
    assert "chat_history(" not in note and "THE LAST WORDS" not in note
    source = _read_all(registry, _reader(note))
    assert source["rows"][0]["text"] == text and source["gaps"] == []
    assert source["task_id"] == ctx.task_id and source["conversation_key"] == KEY
    assert "chat_history" not in {item["function"]["name"] for item in registry.schemas()}


def test_reentry_carries_unstaged_files_and_forward_provenance_beside_the_exact_words(tmp_path):
    registry, ctx = _actor(tmp_path)
    cursor = pc._chat_cursor(tmp_path)
    raw = "  Somebody else's words.\n"
    forwarded = _row(KEY, raw, source="presence:telegram")
    forwarded["transport"]["message"] = {"forward_origin": {"sender_user_name": "Original author"}}
    empty = _row(KEY, "", source="presence:telegram")
    empty["transport"]["message"] = {
        "attachments": [{"file_name": "data.zip", "file_size": 300 * 1024**2, "status": "too_large"}],
        "non_text": [{"kind": "poll", "description": "Choose Tuesday or Wednesday"}]}
    _append(tmp_path, forwarded, empty)
    note = pc.reentry_note(_binding(tmp_path, cursor), ctx)
    assert "Reported text origin:" in note and "Original author" in note
    assert "Not received:" in note and "data.zip" in note and "300.0 MiB" in note
    assert "Choose Tuesday or Wednesday" in note and "host facts, not their words" in note
    worded = next(line for line in note.splitlines() if json.dumps(raw) in line)
    assert worded.endswith(": " + json.dumps(raw)), "their words, and only those, are quoted as theirs"
    assert "\n  What the connector reports about this message (host facts, not their words):\n  - Reported text origin:" in note
    source = _read_all(registry, _reader(note))
    assert [row["text"] for row in source["rows"]] == [raw, ""], "retained words are never manufactured"


def test_a_cut_description_in_history_names_the_rows_own_address_which_reads_it_whole(tmp_path):
    """A history view cuts a connector description at 4000 characters; the cut names ``memory_read`` of the row's
    recorded context, and that reader returns the whole description."""
    from ouroboros.dialogue_provenance import dialogue_text
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    registry, ctx = _actor(tmp_path)
    cursor = pc._chat_cursor(tmp_path)
    description = "Tuesday or Wednesday? " * 300
    row = _row(KEY, "", source="presence:telegram")
    row["transport"]["message"] = {"non_text": [{"kind": "poll", "description": description}]}
    _append(tmp_path, row)
    stored = list(ds.iter_rows(tmp_path, "chat"))[-1].row  # the row as history reads it
    for text in (pc.reentry_note(_binding(tmp_path, cursor), ctx), dialogue_text(stored)):
        found = re.search(r"\[truncated \d+ chars; whole: memory_read\(source_ref=(\{[^\n]+?\})\)\]", text)
        assert found, text[-600:]
        reader = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        reader.set_context(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader"))
        whole = reader.execute("memory_read", {"source_ref": json.loads(found.group(1))})
        assert description.strip() in whole, whole[:400]


def test_old_snapshot_remains_readable_after_new_reentry_and_rotation(tmp_path):
    from supervisor.state import rotate_jsonl_log_if_needed

    registry, ctx = _actor(tmp_path)
    cursor = pc._chat_cursor(tmp_path)
    _append(tmp_path, *[_row(KEY, f"row {i} " + "x" * 1000) for i in range(40)])
    old = _reader(pc.reentry_note(_binding(tmp_path, cursor), ctx))
    rotate_jsonl_log_if_needed(tmp_path, "chat.jsonl", "chat", max_bytes=1)
    new_cursor = pc._chat_cursor(tmp_path)
    _append(tmp_path, _row(KEY, "new boundary"))
    new = _reader(pc.reentry_note(_binding(tmp_path, new_cursor), ctx))
    assert old != new
    assert len(_read_all(registry, old)["rows"]) == 40
    assert _read_all(registry, new)["rows"][0]["text"] == "new boundary"


def test_reentry_reader_preserves_task_scope_and_integrity(tmp_path):
    registry, ctx = _actor(tmp_path)
    cursor = pc._chat_cursor(tmp_path)
    _append(tmp_path, _row(KEY, "private conversation facts"))
    arguments = _reader(pc.reentry_note(_binding(tmp_path, cursor), ctx))
    stranger, _ = _registry(tmp_path, binding="b" * 32, task_id="stranger")
    assert "PRESENCE_CAPABILITY_BLOCKED" in stranger.execute("get_task_result", arguments)
    invalid = json.loads(registry.execute("get_task_result", {
        **arguments, "source_start_char": -1, "source_end_char": 20,
    }))["presence_reentry_source"]
    assert invalid["reason"] == "source_range_invalid" and "text" not in invalid
    from tests._source_store_helpers import corrupt_retained_source

    corrupt_retained_source(
        tmp_path, ctx.task_id,
        f"source_handles/context_checkpoints/presence-reentry-{arguments['presence_reentry_sha256']}.json",
        b"tampered",
    )
    bad = json.loads(registry.execute("get_task_result", arguments))["presence_reentry_source"]
    assert bad["reason"] == "source_identity_mismatch" and "text" not in bad


@pytest.mark.parametrize("failure", ["reader_absent", "write_failed", "readback_failed"])
def test_unavailable_source_keeps_whole_observed_text_inline(tmp_path, monkeypatch, failure):
    from ouroboros.presence_authority import presence_ceiling_payload

    registry, ctx = _actor(tmp_path)
    if failure == "reader_absent":
        ceiling = _ceiling()
        ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(replace(ceiling, tool_grants=()))}
    else:
        def fail(*args, **kwargs):
            raise OSError("source unavailable")
        target = "store_actor_source_bytes" if failure == "write_failed" else "read_actor_source_bytes"
        monkeypatch.setattr(f"ouroboros.artifacts.{target}", fail)
    cursor = pc._chat_cursor(tmp_path)
    text = "uncut " + "q" * 30_000 + " END"
    monkeypatch.setattr(pc, "_REENTRY_SCAN_BYTES", 1000)
    _append(tmp_path, *[_row("telegram:bot-1:elsewhere:0", "foreign " * 1000) for _ in range(3)])
    _append(tmp_path, _row(KEY, text))
    note = pc.reentry_note(_binding(tmp_path, cursor), ctx)
    assert json.dumps(text) in note and "get_task_result(" not in note
    assert "Coverage: every row" in note


@pytest.mark.parametrize("failure", ["reader_absent", "write_failed", "readback_failed"])
def test_unavailable_source_after_scan_budget_names_chain_gap_offsets(tmp_path, monkeypatch, failure):
    from ouroboros.presence_authority import presence_ceiling_payload
    from supervisor.state import rotate_jsonl_log_if_needed

    _, ctx = _actor(tmp_path)
    if failure == "reader_absent":
        ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(
            replace(_ceiling(), tool_grants=()))}
    else:
        def fail(*args, **kwargs):
            raise OSError("source unavailable")
        target = "store_actor_source_bytes" if failure == "write_failed" else "read_actor_source_bytes"
        monkeypatch.setattr(f"ouroboros.artifacts.{target}", fail)
    _append(tmp_path, _row(KEY, "archived before park"))
    rotate_jsonl_log_if_needed(tmp_path, "chat.jsonl", "chat", max_bytes=1)
    _append(tmp_path, _row(KEY, "before park"))
    cursor = pc._chat_cursor(tmp_path)
    _append(tmp_path, _row("telegram:bot-1:elsewhere:0", "foreign " * 100),
            _row(KEY, "after scan budget"))
    physical_offset = ds.stream_end(tmp_path, "chat")
    bad_rows = [(b"{broken\n", "a malformed line"), (b"[1,2]\n", "a non-object line"),
                (b'{"partial":', "a malformed line")]
    _append(tmp_path, raw=b"".join(raw for raw, _ in bad_rows))
    monkeypatch.setattr(pc, "_REENTRY_SCAN_BYTES", 1)
    monkeypatch.setattr(pc, "_REENTRY_PAGE_BYTES", 20)
    assert pc._conversation_rows_since(tmp_path, cursor, KEY)[1]

    note = pc.reentry_note(_binding(tmp_path, cursor), ctx)

    assert '"after scan budget"' in note and "foreign " not in note
    assert "get_task_result(" not in note and "chat_history(" not in note
    assert "Coverage gaps" in note and "Coverage: every row" not in note
    assert "{path}" not in note and "{offset}" not in note
    for raw, description in bad_rows:
        # A preceding archive makes chain offsets differ from live-file offsets.
        assert f"{description} at state/dialog.sqlite byte {physical_offset}" in note
        physical_offset += len(raw)


def _append_gap_locations(root, count=12):
    _append(root, _row(KEY, "before the gap interval"))
    cursor = pc._chat_cursor(root)
    offset, offsets, raw = cursor["offset"], [], b""
    for index in range(count):
        line = f"malformed gap {index}\n".encode()
        offsets.append(offset)
        raw += line
        offset += len(line)
    _append(root, raw=raw)
    return cursor, offsets


@pytest.mark.parametrize("failure", ["reader_absent", "write_failed"])
def test_unavailable_source_keeps_every_gap_location_inline(tmp_path, monkeypatch, failure):
    from ouroboros.presence_authority import presence_ceiling_payload

    _, ctx = _actor(tmp_path)
    if failure == "reader_absent":
        ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(
            replace(_ceiling(), tool_grants=()))}
    else:
        def fail(*args, **kwargs):
            raise OSError("source unavailable")
        monkeypatch.setattr("ouroboros.artifacts.store_actor_source_bytes", fail)
    cursor, offsets = _append_gap_locations(tmp_path)
    note = pc.reentry_note(_binding(tmp_path, cursor), ctx)
    assert "get_task_result(" not in note and "chat_history(" not in note
    assert all(f"a malformed line at state/dialog.sqlite byte {offset}" in note for offset in offsets)
    assert "- and 4 more" not in note


def test_retained_source_keeps_all_gap_locations_when_note_is_bounded(tmp_path):
    registry, ctx = _actor(tmp_path)
    cursor, offsets = _append_gap_locations(tmp_path)
    note = pc.reentry_note(_binding(tmp_path, cursor), ctx)
    assert "- and 4 more" in note and "chat_history(" not in note
    assert "positions named above" not in note
    assert "the retained reentry source lists every observed gap" in note
    source = _read_all(registry, _reader(note))
    assert [gap["offset"] for gap in source["gaps"]] == offsets
    assert all(gap["path"] == "state/dialog.sqlite" for gap in source["gaps"])


def test_a_raw_byte_name_in_a_row_travels_the_note_and_the_retained_source(tmp_path):
    """A connector message whose words and structured fields name a file whose POSIX bytes are not
    UTF-8: the note, the retained snapshot and every reader page cross their UTF-8 boundaries with
    that name kept exact — no UnicodeEncodeError anywhere in the reentry path (PR #3756 class)."""
    from ouroboros.presence_runner import _stable_numeric_id

    registry, ctx = _actor(tmp_path)
    _append(tmp_path, _row(KEY, "before the yield"))
    cursor = pc._chat_cursor(tmp_path)
    byte_name = "report_\udcff.txt"  # POSIX `surrogateescape` of the name byte FF, spelled out for every platform
    padded = " padded  copy.bin"  # an edge space is part of the name
    text = f"see {byte_name} and {padded} — отчёт.md"
    row = {"ts": "2026-10-06T10:00:00+00:00", "chat_id": _stable_numeric_id("presence-conversation", KEY),
           "direction": "in", "text": text, "client_message_id": "telegram:bot-1:msg-byte-name-row",
           "sender_label": "alex", "task_id": "turn-x",
           "transport": {"conversation_key": KEY,
                         "message": {"attachments": [{"file_name": byte_name, "file_size": 12}]}}}
    # The raw name bytes enter the chain the way production writers put them there: the stored line is
    # UTF-8 with the byte escaped (machine_json), and readers decode it back as a lone surrogate.
    from ouroboros.utils import json_dumps_utf8
    _append(tmp_path, raw=json_dumps_utf8(row, ensure_ascii=False).encode("utf-8") + b"\n")

    note = pc.reentry_note(_binding(tmp_path, cursor), ctx)
    note.encode("utf-8")  # the note crosses UTF-8 boundaries (task row, transport, trace)
    assert "report_\\udcff.txt" in note  # the exact byte name, escaped wherever prose carries it
    assert " padded  copy.bin" in note  # an edge space stays part of the name in the quoted words

    source = _read_all(registry, _reader(note))  # every page's text encodes UTF-8 on its way out
    retained = source["rows"][-1]
    assert retained["text"] == text, "the retained observation keeps the exact name bytes"
    assert retained["transport"]["message"]["attachments"][0]["file_name"] == byte_name


def test_reentry_preserves_archived_words_and_queue_through_short_and_ranged_history(tmp_path):
    from types import SimpleNamespace
    from ouroboros.presence_carrier import _SavedCarrier

    registry, ctx = _actor(tmp_path)
    _append(tmp_path, _row(KEY, "before the yield"))
    binding = _binding(tmp_path, pc._chat_cursor(tmp_path))
    words = "東京\ud800 and caf\udce9 and literal \\ud800"
    binding.event.source_event_id = "wake"
    queue = {"schema_version": 1, "source": "inbox\ud800", "conversation_key": KEY,
             "observed_at": "2026-10-06T10:05:00+00:00", "after_source_event_id": "wake",
             "complete": True, "pending_count": 1, "omitted_count": 0,
             "events": [{"source_event_id": "later", "text": "pending " + words}]}
    binding.event.conversation = {"transport_queue": queue}
    message = _row(KEY, "original", sender_label="Alex\udce9")
    message["text"] = words
    message["transport"]["message"] = {"quote": {"text": "quoted\ud800"}}
    reaction = _row(KEY, "", sender_label="Lee\ud800")
    reaction["transport"]["message"] = {"reaction": {
        "schema_version": 1, "change": "add", "new": [{"value": "star\udce9"}],
        "target": {"message_id": "1", "excerpt": {"text": "excerpt\ud800"}}}}
    receipt = _row(KEY, "", type="presence_delivery", direction="out", client_message_id="receipt")
    receipt["transport"].update(delivery={"state": "delivered"}, message={"reaction": {
        "schema_version": 1, "operation": "add", "effect": "applied", "new": [{"value": "heart\ud800"}]}})
    rows = [message, reaction, receipt]
    _append(tmp_path, raw=b"".join((json.dumps(row) + "\n").encode() for row in rows))

    carrier = _SavedCarrier({"id": ctx.task_id, "_working_recovery": {}}, tmp_path,
                            SimpleNamespace(held=lambda: True), binding, None, binding.event)
    ctx._delivery_candidate = SimpleNamespace(full_text=words, quiet=False)
    messages = []
    carrier.reentered(ctx, messages, answer_ready=True)
    draft, resumed = messages
    assert json.loads(draft["content"].removeprefix("[JSON literal] ").encode("utf-8")) == words
    assert ctx._delivery_candidate.full_text == words
    note = resumed["content"]
    note.encode("utf-8")
    assert all(text in note for text in ["東京", r"Alex\udce9", r"Lee\ud800", r"star\udce9", r"heart\ud800",
                                         r"quoted\ud800", r"inbox\ud800", r"pending 東京\ud800"])
    [delivered] = ctx._presence_delivered
    assert delivered["text"] == words and delivered["actor"]["display_name"] == message["sender_label"]
    assert delivered["message"] == message["transport"]["message"] and not delivered["wake"]
    assert delivered["sender"] == json.dumps(message["sender_label"], ensure_ascii=False)
    arguments = _reader(note)
    retained = _read_all(registry, arguments)
    assert retained["rows"] == rows and retained["transport_queue"]["snapshot"] == queue
    history = {**arguments, "presence_reentry_offset": retained["history"]["start"]}
    short = json.loads(registry.execute("get_task_result", history).encode("utf-8"))["presence_reentry_source"]
    assert short["rows"] == rows and short["interval_exhausted"]
    ranged = json.loads(registry.execute("get_task_result", {
        **history, "source_start_char": 0, "source_end_char": 24_000,
    }).encode("utf-8"))["presence_reentry_source"]
    body = ranged["text"]
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == ranged["complete_sha256"]
    assert len(body) == ranged["complete_chars"] and json.loads(body)["rows"] == rows


def test_ordinary_reentry_snapshot_bytes_are_unchanged_by_the_name_escape(tmp_path):
    """Old digests stay valid: json_dumps_utf8 serializes rows without raw POSIX name bytes byte-
    identically to the previous plain json.dumps, so already-published checkpoints keep hashing equal."""
    from ouroboros.utils import json_dumps_utf8

    snapshot = {"kind": "presence_reentry", "task_id": "t",
                "rows": [{"text": "обычная phrase and padded  name.bin", "ts": "2026-10-06T10:00:00+00:00"},
                         {"attachments": [{"file_name": " report.txt"}]}]}
    assert (json_dumps_utf8(snapshot, ensure_ascii=False, sort_keys=True)
            == json.dumps(snapshot, ensure_ascii=False, sort_keys=True))
