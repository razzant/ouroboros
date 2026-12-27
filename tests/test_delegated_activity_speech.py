"""One engine-keyed utterance from the run journal to every reader that shows it.

The engine names a streamed text block with an opaque ``speech`` key: fragments, then at
most one complete text, or an abandon statement; the typed final answer is never keyed
(Claudexor's speech interface contract, v2). These tests serve such journals through
the real gateway, wait, carrier, delivery and history read, and check what each reader
shows: one utterance per (run, actor, key), equal words under other keys kept, the typed
final answer apart, and every original line retained. Hand-written journals pin the edge
cases; the engine's own normalized journals of four recorded CLI 2.1.311 streams
(``tests/fixtures/claudexor_speech``, provenance beside them) are served verbatim, split
at every poll boundary, through the exact and window paths and the wait's delivery.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import delegate_activity, delegate_progress
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateways.claudexor_run_events import RunEvent, RunEventsRead
from ouroboros.subagent_messages import delegated_activity_meta
from ouroboros.utils import truncate_within_limit
from supervisor import events_chat_delivery, message_bus
from tests import _dialogue as dialogue_test
from tests.test_delegated_activity import Daemon, _agent, _ctx, _gateway, _harness, _records, _run_event
from tests._cases import case_folders, chosen_rows

CLAUDE = ("claude", "a01")
# The adapter's key shape (consumers compare it whole and never parse it).
K1, K2, K3 = "claude:ses-1:1:0", "claude:ses-1:2:0", "claude:ses-1:3:0"


def _said(seq, text, key, op, *, actor=CLAUDE):
    event = _harness(seq, "message", text=text, actor=actor, delta=op == "fragment")
    event["payload"]["speech"] = {"key": key, "op": op}
    return event


def _stream(first_seq, pieces, key, *, complete=None, actor=CLAUDE):
    """Fragments of one block, then its complete text (default: the fragments joined)."""
    events = [_said(first_seq + i, piece, key, "fragment", actor=actor) for i, piece in enumerate(pieces)]
    if complete is not False:
        events.append(_said(first_seq + len(pieces), "".join(pieces) if complete is None else complete, key, "complete",
                            actor=actor))
    return events


def _final(seq, text, *, actor=CLAUDE, source="result"):
    event = _harness(seq, "message", text=text, actor=actor)
    event["payload"].update(final=True, payload={"final_source": source})
    return event


def _abandoned(seq, key, *, actor=CLAUDE):
    event = _harness(seq, "status", actor=actor)
    event["payload"].update(speech={"key": key, "op": "abandoned"},
                            payload={"code": "speech_abandoned", "from_block_index": 0})
    return event


def _tool(seq, name="Read"):
    return _harness(seq, "tool_call", tool={"name": name, "target": "blog/rss_import.py"})


def _one(tmp_path, events):
    daemon = Daemon([events])
    daemon.revealed = 1
    record, = _records(_ctx(tmp_path, []), _gateway(daemon), events[-1]["seq"])
    return record


def _read(ctx, daemon, gateway, step, through, after=0):
    """The records of one advance once the journal holds ``step`` steps (no detail poll here)."""
    daemon.revealed = step
    return _records(ctx, gateway, through, after=after)


def _speech_lines(record):
    return [line for line in delegate_activity.progress_text(record).splitlines()[1:]
            if line.startswith("claude") or line.startswith("codex")]


PARAGRAPH = ("Both duplicates come from one feed item: the importer keys entries by title, and the feed "
             "renamed that item. I will key them by GUID and re-run the import tests.")


def _pieces(text, n):
    size = -(-len(text) // n)
    return [text[i:i + size] for i in range(0, len(text), size)]


def test_a_keyed_stream_and_its_complete_text_are_one_utterance_with_every_original_kept(tmp_path):
    from ouroboros.artifacts import read_actor_source_bytes

    pieces = _pieces(PARAGRAPH, 12)
    events = [_tool(1), _harness(2, "tool_result", tool={"name": "Read", "status": "ok"}),
              *_stream(3, pieces, K1), _tool(16, "Edit")]
    record = _one(tmp_path, events)
    part, = record["parts"]
    assert part == {"kind": "message", "actor": "claude/a01", "text": PARAGRAPH, "speech": {"key": K1, "op": "complete"},
                    "seq": 3, "last_seq": 15, "fragments": 12, "chars": len(PARAGRAPH)}, "no cuts: the text is the complete one"
    assert record["technical"]["count"] == 3 and record["technical"]["seqs"] == [[1, 2], [16, 16]]
    assert _speech_lines(record) == [f"claude · a01: {PARAGRAPH}"], "the frame text says it once"
    assert delegate_activity.card_text(record, 650).count(PARAGRAPH) == 1
    assert delegated_activity_meta(record, task_id="child") == record
    original = read_actor_source_bytes(tmp_path, "child", record["source"]["ref"]).decode().splitlines()
    assert [json.loads(line) for line in original] == events, "the draft and the complete text both stay in the source"


@pytest.mark.parametrize("pieces,complete,updated", [
    (["teh", " cat"], "the cat", True),           # a correction of equal length
    (["the", " cat"], "the cat", False),
    (["the", " cat"], "the cat.", True),
])
def test_a_complete_text_differing_from_its_stream_is_updated_whatever_its_length(tmp_path, pieces, complete, updated):
    record = _one(tmp_path, _stream(1, pieces, K1, complete=complete))
    part, = record["parts"]
    assert part["text"] == complete and part.get("updated", False) is updated
    assert _speech_lines(record) == [f"claude · a01{' (updated)' if updated else ''}: {complete}"]


def test_equal_words_under_other_keys_actors_or_unkeyed_events_stay_distinct(tmp_path):
    again = "Re-running the import tests."
    events = [*_stream(1, ["Re-running", " the import tests."], K1), _tool(4, "Bash"),
              *_stream(5, ["Re-running", " the import tests."], K2),
              *_stream(8, ["Re-running", " the import tests."], K1, actor=("claude", "a02")),
              _harness(11, "message", text="Re-running", delta=True), _harness(12, "message", text=again)]
    record = _one(tmp_path, events)
    assert [(p["actor"], p.get("speech", {}).get("key"), p["text"]) for p in record["parts"]] == [
        ("claude/a01", K1, again), ("claude/a01", K2, again), ("claude/a02", K1, again),
        ("claude/a01", None, "Re-running"), ("claude/a01", None, again)], \
        "identity is the key within its run and actor; unkeyed text keeps the delta rule"
    assert len(_speech_lines(record)) == 5


def test_a_joined_snapshot_stays_unkeyed_beside_the_drafts_it_repeats(tmp_path):
    # Citations mode: each block's fragments are keyed, no block completes, and the CLI's joined
    # snapshot of both blocks arrives unkeyed after them. Nothing links it to the drafts.
    events = [_said(1, "Part one.", K1, "fragment"), _said(2, " Part two.", K2, "fragment"),
              _harness(3, "message", text="Part one. Part two.")]
    record = _one(tmp_path, events)
    assert [(p.get("speech"), p["text"]) for p in record["parts"]] == [
        ({"key": K1, "op": "fragment"}, "Part one."), ({"key": K2, "op": "fragment"}, " Part two."),
        (None, "Part one. Part two.")], "equal words never stand in for the identity the engine did not give"


def test_technical_frames_between_fragments_neither_split_nor_join_the_utterance(tmp_path):
    events = [_said(1, "Checking the", K1, "fragment"),
              _harness(2, "tool_call", tool={"name": "Task"}),                 # a subagent's frame: unkeyed
              _harness(3, "message", text="sub-agent words", delta=True),
              _harness(4, "status"),
              _said(5, " importer.", K1, "fragment"), _said(6, "Checking the importer.", K1, "complete")]
    record = _one(tmp_path, events)
    assert [(p.get("speech"), p["text"], p.get("seq"), p.get("last_seq")) for p in record["parts"]] == [
        ({"key": K1, "op": "complete"}, "Checking the importer.", 1, 6), (None, "sub-agent words", 3, 3)]
    assert record["technical"]["seqs"] == [[2, 2], [4, 4]]


@pytest.mark.parametrize("complete,updated", [(PARAGRAPH, False), (PARAGRAPH.replace("GUID", "guid"), True)])
def test_a_split_poll_completes_the_draft_the_previous_record_showed(tmp_path, complete, updated):
    pieces = _pieces(PARAGRAPH, 6)
    daemon = Daemon([[_tool(1), *_stream(2, pieces[:3], K1, complete=False)],
                     [*_stream(5, pieces[3:], K1, complete=complete), _tool(9, "Edit")]])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    draft, = _read(ctx, daemon, gateway, 1, 4)
    done, = _read(ctx, daemon, gateway, 2, 9, after=4)
    assert draft["parts"][0]["speech"] == {"key": K1, "op": "fragment"} and draft["parts"][0]["delta"] is True
    assert draft["parts"][0]["text"] == "".join(pieces[:3])
    part, = done["parts"]
    assert (part["speech"], part["text"], part["seq"], part.get("updated", False)) == (
        {"key": K1, "op": "complete"}, complete, 5, updated), "the whole draft is compared across records"


def test_a_helpers_line_takes_a_message_once_it_is_whole_and_never_a_draft(tmp_path):
    """A long message reaches the card in several records. A piece of it is no word yet: the draft can be withdrawn, and
    after a word of the helper's own the next piece is the middle of a sentence. An older engine names no messages, and
    its pieces are all there is to say."""
    from ouroboros.task_activity_facts import record_narration
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(tmp_path, "child", "running", chat_id=1)
    pieces = _pieces(PARAGRAPH, 6)
    steps = [([_harness(1, "message", text="Reading.")], "Reading."),
             ([_tool(2), _said(3, "I will delete ", K3, "fragment")], "Reading."),
             ("Retaining this file.", "Retaining this file."),
             ([_said(4, "the backup", K3, "fragment")], "Retaining this file."),
             ([_abandoned(5, K3)], "Retaining this file."),
             (_stream(6, pieces[:3], K1, complete=False), "Retaining this file."),
             (_stream(9, pieces[3:], K1, complete=PARAGRAPH), PARAGRAPH),
             ([_tool(13), _harness(14, "thinking", text="Maybe the feed itself.")], PARAGRAPH),
             ([_harness(15, "tool_result", tool={"name": "Bash", "status": "error"}, error="exit 1")], PARAGRAPH),
             ([_said(16, "Ran the tests.", K2, "complete"), _said(17, "Now I", "claude:ses-1:4:0", "fragment")], "Ran the tests."),
             ([_harness(18, "message", text="Both are", delta=True)], "Both are"),
             ([_final(19, "Both duplicates are gone.")], "Both duplicates are gone.")]
    daemon = Daemon([events for events, _line in steps if isinstance(events, list)])
    gateway, ctx, after, step = _gateway(daemon), _ctx(tmp_path, []), 0, 0
    for second, (told, line) in enumerate(steps):
        row = {"task_id": "child", "delegation_role": "subagent", "ts": f"2026-12-26T10:00:{second:02d}Z"}
        if isinstance(told, str):
            row.update(narration=True, text=told)
        else:
            step += 1
            row["delegated_activity"], = _read(ctx, daemon, gateway, step, told[-1]["seq"], after=after)
            after = told[-1]["seq"]
        record_narration(tmp_path, row)
        assert load_task_result(tmp_path, "child")["last_line"] == line, second


@pytest.mark.parametrize("lose", ["restart", "eviction"])
def test_a_draft_begun_before_this_process_never_reads_as_updated(tmp_path, lose):
    pieces = _pieces(PARAGRAPH, 4)
    daemon = Daemon([_stream(1, pieces[:2], K1, complete=False), _stream(3, pieces[2:], K1, complete=False),
                     [_said(5, PARAGRAPH, K1, "complete"), _tool(6),
                      *_stream(7, ["Next", " block."], K2, complete="Next block, revised.")]])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    _read(ctx, daemon, gateway, 1, 2)
    _read(ctx, daemon, gateway, 2, 4, after=2)
    if lose == "restart":
        delegate_activity.reset_process_memo()
    else:
        for index in range(delegate_activity._MEMO_LIMIT):
            delegate_activity._memo("child", f"other-{index}")
    record, = _read(ctx, daemon, gateway, 3, 9, after=4)
    assert record["after_seq"] == 2, "it re-reads the last retained range, not the draft's beginning"
    first, second = record["parts"]
    assert first["text"] == PARAGRAPH and not {"updated", "carried"} & first.keys(), \
        "only half the draft was seen here: a difference is unknown, never invented"
    assert _speech_lines(record)[0] == f"claude · a01: {PARAGRAPH}", "unknown keeps every word, claims nothing"
    assert second["updated"] is True, "a later block of an actor this process saw began in its view"


def test_an_abandoned_draft_is_marked_and_a_replay_with_the_same_words_stays_its_own(tmp_path):
    events = [*_stream(1, ["Checking", " the"], K1, complete=False), _abandoned(3, K1), _harness(4, "status"),
              *_stream(5, ["Checking", " the", " file first."], K2), _tool(9)]
    record = _one(tmp_path, events)
    assert [(p["speech"], p["text"]) for p in record["parts"]] == [
        ({"key": K1, "op": "fragment"}, "Checking the"), ({"key": K2, "op": "complete"}, "Checking the file first.")]
    assert record["speech_abandoned"] == [{"actor": "claude/a01", "key": K1, "seq": 3}]
    assert record["technical"]["seqs"] == [[3, 4], [9, 9]], "the statement stays a counted event"
    assert _speech_lines(record) == ["claude · a01 (abandoned): Checking the", "claude · a01: Checking the file first."]
    assert delegated_activity_meta(record, task_id="child") == record


def test_an_abandon_read_after_its_draft_marks_it_from_the_later_record(tmp_path):
    daemon = Daemon([_stream(1, ["Checking", " the"], K1, complete=False), [_abandoned(3, K1), _tool(4)]])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    draft, = _read(ctx, daemon, gateway, 1, 2)
    marked, = _read(ctx, daemon, gateway, 2, 4, after=2)
    assert draft["parts"][0]["speech"]["op"] == "fragment" and "speech_abandoned" not in draft
    assert marked["parts"] == [] and marked["speech_abandoned"] == [{"actor": "claude/a01", "key": K1, "seq": 3}]
    assert delegate_activity._memo("child", "run-1").drafts["claude/a01"] == {K1: (None, 0, 0)}, "ended, nothing to skip"


ANSWER = "Fixed the duplicate posts; all 15 import tests pass."


@pytest.mark.parametrize("reply,final,lines", [
    pytest.param(_stream(1, ["Fixed the duplicate posts;", " all 15 import tests pass."], K1), _final(4, ANSWER),
                 [f"claude · a01: {ANSWER}", f"claude · a01 (answer): {ANSWER}"], id="streamed"),
    pytest.param([_said(1, "Done.", K1, "complete")], _final(2, ANSWER),
                 ["claude · a01: Done.", f"claude · a01 (answer): {ANSWER}"], id="unique-words"),
    pytest.param([], _final(1, ANSWER), [f"claude · a01 (answer): {ANSWER}"], id="result-only"),
])
def test_the_typed_final_answer_is_its_own_part_and_keeps_its_words_for_text_readers(tmp_path, reply, final, lines):
    record = _one(tmp_path, [*reply, final])
    answer = record["parts"][-1]
    assert answer["final"] is True and answer["text"] == final["payload"]["text"] and "speech" not in answer, \
        "chosen by type, never by comparing words; never keyed"
    assert _speech_lines(record) == lines, "a text-only reader cannot open the card's folded answer"
    assert final["payload"]["text"] in delegate_activity.card_text(record, 650)


@pytest.mark.parametrize("split", [None, 2, 3])          # 3: the answer alone in a later poll
def test_the_answer_line_is_the_same_whichever_poll_carries_it(tmp_path, split):
    events = [*_stream(1, ["Fixed the duplicate posts;", " all 15 import tests pass."], K1), _final(4, ANSWER)]
    steps = [events] if split is None else [events[:split], events[split:]]
    daemon = Daemon(steps)
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    records, after = [], 0
    for step in range(1, len(steps) + 1):
        records += _read(ctx, daemon, gateway, step, steps[step - 1][-1]["seq"], after=after)
        after = steps[step - 1][-1]["seq"]
    answers = [line for record in records for line in _speech_lines(record) if "(answer)" in line]
    assert answers == [f"claude · a01 (answer): {ANSWER}"], "the poll boundary never decides whether its words are shown"
    assert sum(delegate_activity.progress_text(record).count(f"(answer): {ANSWER}") for record in records) == 1


def test_window_rows_carry_the_key_whole_and_fold_one_utterance(tmp_path):
    key = "claude:" + "s" * 400 + ":1:0"            # longer than the row label bound: compared whole
    detail = {"lastSeq": 5, "timeline": [
        {"type": "harness.event", "title": "Check", "detail": "Check", "textKind": "message", "textDelta": True,
         "speechKey": key, "speechOp": "fragment", "harnessId": "claude", "attemptId": "a01"},
        {"type": "harness.event", "title": "ing", "detail": "ing", "textKind": "message", "textDelta": True,
         "speechKey": key, "speechOp": "fragment", "harnessId": "claude", "attemptId": "a01"},
        {"type": "harness.event", "title": "Checking.", "detail": "Checking.", "textKind": "message",
         "speechKey": key, "speechOp": "complete", "harnessId": "claude", "attemptId": "a01"},
        {"type": "harness.event", "title": "status", "speechKey": "claude:x:2:0", "speechOp": "abandoned",
         "harnessId": "claude", "attemptId": "a01"},
        {"type": "harness.event", "title": "Checking.", "detail": "Checking.", "textKind": "message", "textFinal": True,
         "harnessId": "claude", "attemptId": "a01"},
    ]}
    advance = delegate_progress.WindowObservations().record(detail, 5)
    assert [row.get("speechKey") for row in advance.events] == [key, key, key, "claude:x:2:0", None]
    assert advance.events[-1]["textFinal"] is True and "textFinal" not in advance.events[0]
    daemon = Daemon([[_harness(1, "message", text="x")]], stream=False)
    daemon.revealed = 1
    record, = _records(_ctx(tmp_path, []), _gateway(daemon), 5, rows=advance.events)
    assert record["source"]["kind"] == "timeline_window"
    assert [(p.get("speech"), p.get("final"), p["text"]) for p in record["parts"]] == [
        ({"key": key, "op": "complete"}, None, "Checking."), (None, True, "Checking.")]
    assert "updated" not in record["parts"][0], "bounded window labels are never compared"
    assert record["speech_abandoned"] == [{"actor": "claude/a01", "key": "claude:x:2:0"}]


@pytest.mark.parametrize("draft,complete,updated", [
    (["🛰", "️ ok"], "🛰️ ok", False),
    (["a" * 4000, "😀" * 3000], "a" * 4000 + "😀" * 3000, False),
    (["a" * 4000, "😀" * 3000], "a" * 4000 + "😀" * 2999 + "🙂", True),   # differs only past the preview
], ids=["split-cluster", "long-same", "long-differs-past-preview"])  # generated ids overflow Windows' env limit
def test_unicode_and_preview_cuts_never_decide_whether_a_complete_text_differs(tmp_path, draft, complete, updated):
    record = _one(tmp_path, _stream(1, draft, K1, complete=complete))
    part, = record["parts"]
    assert part.get("updated", False) is updated and part["chars"] == len(complete)
    assert bool(part.get("truncated")) is (len(complete) > 6000)


class Lossy(Daemon):
    """``Daemon`` whose stream never serves the ``missing`` seqs and breaks the ``unreadable`` lines."""

    def __init__(self, steps, *, missing=(), unreadable=(), **kwargs):
        super().__init__(steps, **kwargs)
        self.missing, self.unreadable = set(missing), set(unreadable)

    def handler(self, request):
        if request.url.path != f"/v2/runs/{self.run_id}/events":
            return super().handler(request)
        after, body = int(request.headers.get("last-event-id") or 0), ": connected\n\n"
        for event in self.journal:
            if event["seq"] > after and event["seq"] not in self.missing:
                data = '{"seq": ' if event["seq"] in self.unreadable else json.dumps(event)
                body += f"id: {event['seq']}\nevent: {event['type']}\ndata: {data}\n\n"
        end = "event: end\ndata: {}\n\n" if self.revealed == len(self.steps) else ""
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body + end)


@pytest.mark.parametrize("lose", ["missing", "unreadable"])
def test_a_draft_with_a_fragment_that_never_passed_here_is_not_proven_either_way(tmp_path, lose):
    daemon = Lossy([_stream(1, ["the", " big", " cat"], K1),                     # seq 2, " big", is lost
                    _stream(5, ["Next", " block."], K2, complete="Next block, revised."),
                    _stream(8, ["Last", " one."], K3, complete="Last one, revised.")], **{lose: [2]})
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    records = _read(ctx, daemon, gateway, 1, 4)
    speech = [(record, part) for record in records for part in record["parts"]]
    assert [(part["speech"]["op"], part["text"]) for _, part in speech] == (
        [("fragment", "the"), ("complete", "the big cat")] if lose == "unreadable" else [("complete", "the big cat")])
    lost, part = speech[-1]
    assert part["text"] == "the big cat" and not {"updated", "carried"} & part.keys(), \
        "an exact range that lost an event proves no draft whole: unknown, never a difference or an equality"
    assert _speech_lines(lost) == ["claude · a01: the big cat"], "its words stay whole for text readers"
    _read(ctx, daemon, gateway, 2, 7, after=4)
    proven, = _read(ctx, daemon, gateway, 3, 10, after=7)
    assert proven["parts"][0]["updated"] is True, "a later block begun behind one seen whole is proven again"


LOST = [_said(1, "the", K1, "fragment"), _said(2, " big", K1, "fragment"), _said(3, " cat", K1, "fragment"), _tool(4)]


@pytest.mark.parametrize(("lose", "bounds"), [
    pytest.param("missing", [4], id='missing-one-poll'),
    pytest.param("unreadable", [1, 4], id='unreadable-across-polls'),
])
def test_words_are_never_joined_across_an_event_this_reader_did_not_get_whole(tmp_path, lose, bounds):
    steps = [[event for event in LOST if low < event["seq"] <= high] for low, high in zip([0, *bounds], bounds)]
    daemon = Lossy(steps, **{lose: [2]})                                # " big" never reaches the reader whole
    gateway, ctx, records = _gateway(daemon), _ctx(tmp_path, []), []
    for step, (after, through) in enumerate(zip([0, *bounds], bounds), start=1):
        records += _read(ctx, daemon, gateway, step, through, after=after)
    assert [part["text"] for record in records for part in record["parts"]] == ["the", " cat"], \
        "the words on either side stay apart, never 'the cat'"
    reason = "not_served" if lose == "missing" else "unreadable"
    [(record, gap)] = [(record, gap) for record in records for gap in record.get("gaps", [])]
    assert gap == {"after_seq": 1, "through_seq": 2, "reason": reason}, "the record names what it lost"
    if lose == "unreadable":
        assert (record["after_seq"], record["through_seq"], record["parts"]) == (1, 2, [])
    assert f"not read whole: seq 2–2 ({reason})" in delegate_activity.progress_text(record)
    assert all(delegated_activity_meta(record, task_id="child") == record for record in records)


def test_a_window_that_moved_the_cursor_leaves_no_earlier_draft_proven(tmp_path):
    from ouroboros.gateways import claudexor_run_events

    daemon = Daemon([[_said(1, "the", K1, "fragment")], [_said(2, " big", K1, "fragment"), _said(3, " cat", K1, "fragment")],
                     [_said(4, "the big cat", K1, "complete"), _tool(5)]])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    _read(ctx, daemon, gateway, 1, 1)
    # Another engine build without the stream serves the next advance as bounded window rows only.
    daemon.stream, daemon.revealed = False, 2
    claudexor_run_events._SUPPORT.clear()
    rows = [{"type": "harness.event", "title": text, "textKind": "message", "textDelta": True, "speechKey": K1,
             "speechOp": "fragment", "harnessId": "claude", "attemptId": "a01"} for text in (" big", " cat")]
    window, = _records(ctx, gateway, 3, after=1, rows=rows)
    assert (window["source"]["kind"], window["through_seq"]) == ("timeline_window", 3)
    daemon.stream = True
    claudexor_run_events._SUPPORT.clear()
    record, = _read(ctx, daemon, gateway, 3, 5, after=3)
    part, = record["parts"]
    assert (record["after_seq"], part["text"]) == (3, "the big cat")
    assert not {"updated", "carried"} & part.keys(), "the window's words never passed the digest: unknown"


K4 = "claude:ses-1:4:0"
# Two blocks of one actor; the second loses " block." (seq 5) on the way, or the window kept no row for it.
TWO_KEYS = [*_stream(1, ["Checking", " the file."], K1), *_stream(4, ["Next", " block."], K2)]
TWO_KEY_ROWS = [{"type": "harness.event", "title": text, "textKind": "message", "textDelta": op == "fragment",
                 "speechKey": key, "speechOp": op, "harnessId": "claude", "attemptId": "a01"}
                for text, key, op in (("Checking", K1, "fragment"), (" the file.", K1, "fragment"),
                                      ("Checking the file.", K1, "complete"), ("Next", K2, "fragment"),
                                      ("Next block.", K2, "complete"))]
LATER_KEYS = [*_stream(7, ["Last", " one."], K3, complete="Last one, revised."),
              *_stream(10, ["Done", "."], K4, complete="Done, revised.")]


@pytest.mark.parametrize("coverage", ["missing", "unreadable", "window"])
def test_no_key_of_a_record_without_exact_coverage_is_proven_either_way(tmp_path, coverage):
    """An earlier key proves nothing about a block whose fragments cross a gap or appear only in a window.
    A split at an unreadable event preserves exact neighbors: the complete text beyond it is whole without
    proving its own draft, and establishes a boundary for the next key."""
    from ouroboros.gateways import claudexor_run_events

    lossy = coverage in ("missing", "unreadable")
    daemon = (Lossy([TWO_KEYS, LATER_KEYS], **{coverage: [5]}) if lossy
              else Daemon([TWO_KEYS, LATER_KEYS], stream=False))
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    daemon.revealed = 1
    records = _records(ctx, gateway, 6, rows=[] if lossy else TWO_KEY_ROWS)
    assert {record["source"]["kind"] for record in records} == {"run_events" if lossy else "timeline_window"}
    parts = [p for record in records for p in record["parts"]]
    expected = [(K1, "complete", "Checking the file."), (K2, "complete", "Next block.")]
    if coverage == "unreadable":
        expected.insert(1, (K2, "fragment", "Next"))
    assert [(p["speech"]["key"], p["speech"]["op"], p["text"]) for p in parts] == expected
    assert not any({"updated", "carried"} & part.keys() for part in parts), \
        "K2's incomplete draft cannot be compared; neither key is falsely marked revised or already carried"
    gaps = [gap for record in records for gap in record.get("gaps", [])]
    assert gaps == ([{"after_seq": 4, "through_seq": 5, "reason": "not_served" if coverage == "missing" else "unreadable"}]
                    if lossy else [])
    assert [line for record in records for line in _speech_lines(record)][-1] == "claude · a01: Next block.", \
        "its complete words stay whole for text readers"
    if coverage == "window":
        daemon.stream = True
        claudexor_run_events._SUPPORT.clear()
    later, = _read(ctx, daemon, gateway, 2, 12, after=6)
    third, fourth = later["parts"]
    if coverage == "unreadable":
        assert third["updated"] is True, "the exact K2 completion after the gap anchors K3's draft"
    else:
        assert "updated" not in third, "without an exact record after the gap, K3's beginning remains unknown"
    assert fourth["updated"] is True, "a later block begun behind one seen whole is proven again"


@pytest.mark.parametrize("space", [" ", "\n\n"], ids=["space", "paragraph"])
@pytest.mark.parametrize("done", [False, True], ids=["unfinished", "completed"])
def test_a_poll_holding_only_the_space_between_words_keeps_it_in_the_utterance(tmp_path, space, done):
    """The engine streams words and the space between them as fragments, and a poll can hold only the space. The
    record carries that fragment, whose seq it read, so the card joins across it with the space; no text reader
    prints an empty line for it, and the run's latest words stay the last visible ones."""
    steps = [[_said(1, "the", K1, "fragment")], [_said(2, space, K1, "fragment")],
             [_said(3, "cat", K1, "fragment"), *([_said(4, f"the{space}cat", K1, "complete")] if done else []),
              _tool(5 if done else 4)]]
    daemon = Daemon(steps)
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    first, = _read(ctx, daemon, gateway, 1, 1)
    blank, = _read(ctx, daemon, gateway, 2, 2, after=1)
    assert [(p["text"], p["seq"], p["speech"]) for p in blank["parts"]] == [(space, 2, {"key": K1, "op": "fragment"})]
    assert delegated_activity_meta(blank, task_id="child") == blank
    assert _speech_lines(blank) == [] and "claude · a01:" not in delegate_activity.progress_text(blank)
    assert delegate_activity.card_text(blank, 650).splitlines()[0] == "claude · a01 (earlier): the"
    assert delegate_activity._memo("child", "run-1").latest_message["text"] == "the"
    last, = _read(ctx, daemon, gateway, 3, steps[2][-1]["seq"], after=2)
    if done:
        part, = last["parts"]
        assert (part["text"], part.get("updated"), part.get("carried")) == (f"the{space}cat", None, len("the" + space))
        assert _speech_lines(last) == ["claude · a01 (continued, complete): cat"], "each earlier piece was shown"
    else:
        assert "".join(record["parts"][0]["text"] for record in (first, blank, last)) == f"the{space}cat"


LEFT_OUT = {"actor": "claude/a01", "key": K1}


@pytest.mark.parametrize("others,left_out", [(40, True), (39, False)], ids=["part-count", "control"])
def test_a_keyed_piece_the_preview_leaves_out_is_named_so_no_reader_joins_across_it(tmp_path, others, left_out):
    """The reported case: a poll whose 40 other messages fill the preview's part count leaves the draft's ' big ' out.
    The record still claims every seq it read, so it names that piece by key and seq: a reader joining the words on
    either side across it would show 'thecat'. With one message fewer the piece is in the preview and nothing is named."""
    steps = [[_said(1, "the", K1, "fragment")],
             [*(_harness(2 + i, "message", text=f"Note {i}.") for i in range(others)), _said(2 + others, " big ", K1, "fragment")],
             [_said(3 + others, "cat", K1, "fragment")]]
    daemon = Daemon(steps)
    gateway, ctx, records = _gateway(daemon), _ctx(tmp_path, []), []
    for step, (after, through) in enumerate(((0, 1), (1, 2 + others), (2 + others, 3 + others)), start=1):
        records += _read(ctx, daemon, gateway, step, through, after=after)
    middle = records[1]
    assert delegated_activity_meta(middle, task_id="child") == middle
    if left_out:
        assert (middle["omitted"], middle["speech_omitted"]) == ({"message": 1}, [{**LEFT_OUT, "seq": 42, "last_seq": 42}])
        assert " big " not in [part["text"] for part in middle["parts"]]
    else:
        assert not {"omitted", "speech_omitted"} & middle.keys() and middle["parts"][-1]["text"] == " big "


@pytest.mark.parametrize("bound", ["characters", "carrier"])
def test_a_keyed_piece_left_out_by_a_size_bound_is_named_too(tmp_path, bound):
    """The speech budget (four whole previews spend it) and the carrier bound (three previews whose JSON escapes pass it,
    shed from the end) leave a keyed piece out the same way, and name it the same way."""
    unit, count = ("w", 4) if bound == "characters" else ("\x00", 3)
    filler = [_harness(1 + i, "message", text=unit * 6000) for i in range(count)]
    record = _one(tmp_path, [*filler, _said(count + 1, " big ", K1, "fragment"), _tool(count + 2)])
    assert record["speech_omitted"] == [{**LEFT_OUT, "seq": count + 1, "last_seq": count + 1}]
    assert record["omitted"]["message"] == (1 if bound == "characters" else len(filler) + 1 - len(record["parts"]))
    assert len(json.dumps(record, ensure_ascii=False)) <= delegate_activity._RECORD_CHARS
    assert delegated_activity_meta(record, task_id="child") == record


def test_more_left_out_pieces_than_the_list_holds_say_so(tmp_path):
    """Past its bound the list says it is incomplete, so a reader joins nothing across the record."""
    record = _one(tmp_path, [*(_harness(1 + i, "message", text=f"Note {i}.") for i in range(40)),
                             *(_said(41 + i, "x", f"claude:ses-1:9:{i}", "fragment") for i in range(41))])
    assert (len(record["speech_omitted"]), record["speech_omitted_truncated"], record["omitted"]) == (40, True, {"message": 41})


# -- the frame log: each word once ---------------------------------------------------------

@pytest.mark.parametrize("complete,updated", [(PARAGRAPH, False), (PARAGRAPH.replace("GUID", "guid"), True)])
def test_the_frame_log_prints_a_complete_texts_new_words_after_its_proven_draft(tmp_path, complete, updated):
    pieces = _pieces(PARAGRAPH, 6)
    daemon = Daemon([[_tool(1), *_stream(2, pieces[:3], K1, complete=False)],
                     [*_stream(5, pieces[3:], K1, complete=complete), _tool(9, "Edit")]])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    head = "".join(pieces[:3])
    draft, = _read(ctx, daemon, gateway, 1, 4)
    done, = _read(ctx, daemon, gateway, 2, 9, after=4)
    assert _speech_lines(draft) == [f"claude · a01: {head}"]
    assert _speech_lines(done) == ([f"claude · a01 (updated): {complete}"] if updated else
                                   [f"claude · a01 (continued, complete): {PARAGRAPH[len(head):]}"]), \
        "an equal complete adds only its new words; a changed one is printed whole and says so"
    assert done["parts"][0]["text"] == complete, "the record keeps the whole complete text for the card and history"
    assert delegate_activity.card_text(done, 650).count(complete) == 1, "a card shows one record: the words whole"


NOTES = [f"Note {index}." for index in range(40)]                   # with the draft, 41 parts: one is omitted
LONG = ["L" * 550] * 4                                                   # their lines alone pass the frame's 2000


@pytest.mark.parametrize("before,draft,rest,shown", [
    pytest.param([], ["Checking the file."], [], True, id="shown-whole"),
    pytest.param([], ["w" * 700], [], False, id="line-bound"),          # its line keeps 600 code points
    pytest.param(NOTES, ["Checking the file."], [], False, id="part-bound"),
    pytest.param(LONG, ["Checking the file."], [], False, id="frame-bound"),
    pytest.param([], ["😀" * 599], ["é ok"], True, id="astral-whole"),   # code points, not UTF-16 units
    pytest.param([], ["😀" * 601], ["é ok"], False, id="astral-cut"),
])
def test_the_frame_log_skips_only_words_its_earlier_lines_showed_whole(tmp_path, before, draft, rest, shown):
    first = [_harness(index + 1, "message", text=text) for index, text in enumerate(before)]
    first += [_said(len(first) + 1 + index, piece, K1, "fragment") for index, piece in enumerate(draft)]
    complete = "".join(draft + rest)
    second = [_said(len(first) + 1 + index, piece, K1, "fragment") for index, piece in enumerate(rest)]
    second += [_said(len(first) + len(second) + 1, complete, K1, "complete"), _tool(len(first) + len(second) + 2)]
    daemon = Daemon([first, second])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    streamed, = _read(ctx, daemon, gateway, 1, len(first))
    done, = _read(ctx, daemon, gateway, 2, second[-1]["seq"], after=len(first))
    assert ("".join(draft) in delegate_activity.progress_text(streamed)) is shown, "the control: did that frame show it?"
    part = next(part for part in done["parts"] if part.get("speech"))
    assert part["text"] == complete and "updated" not in part
    line, = _speech_lines(done)
    if not shown:
        assert "carried" not in part and f"claude · a01: {truncate_within_limit(complete, 600)}" in \
            delegate_activity.progress_text(done), "printed again from the start, inside the line's disclosed bound"
    else:
        assert line == (f"claude · a01 (continued, complete): {''.join(rest)}" if rest
                        else "claude · a01 (complete as streamed above)"), "each word once, none skipped unseen"


def test_a_complete_text_that_adds_nothing_is_a_completion_fact_in_the_frame_log(tmp_path):
    daemon = Daemon([_stream(1, ["Checking", " the file."], K1, complete=False),
                     [_said(3, "Checking the file.", K1, "complete"), _tool(4)]])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    _read(ctx, daemon, gateway, 1, 2)
    done, = _read(ctx, daemon, gateway, 2, 4, after=2)
    assert done["parts"][0]["carried"] == len("Checking the file.")
    assert _speech_lines(done) == ["claude · a01 (complete as streamed above)"]
    assert delegate_activity.card_text(done, 650).splitlines()[0] == "claude · a01: Checking the file."


def test_a_later_records_recap_keeps_the_abandon_and_the_answer_it_recalls(tmp_path):
    daemon = Daemon([_stream(1, ["Checking", " the"], K1, complete=False), [_abandoned(3, K1), _tool(4)], [_tool(5)],
                     [_final(6, ANSWER)], [_run_event(7, "run.completed")]])
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    _read(ctx, daemon, gateway, 1, 2)
    late, = _read(ctx, daemon, gateway, 2, 4, after=2)
    quiet, = _read(ctx, daemon, gateway, 3, 5, after=4)
    for record in (late, quiet):
        assert delegate_activity.card_text(record, 650).splitlines()[0] == "claude · a01 (earlier, abandoned): Checking the"
    _read(ctx, daemon, gateway, 4, 6, after=5)
    ended, = _read(ctx, daemon, gateway, 5, 7, after=6)
    assert delegate_activity.card_text(ended, 650).splitlines()[0] == f"claude · a01 (earlier, answer): {ANSWER}"
    assert all(delegated_activity_meta(record, task_id="child") == record for record in (late, quiet, ended))


def _waited(tmp_path, monkeypatch, daemon):
    """The frames the body's follow of ``daemon``'s run hands to the progress transport (``delegate_feed``)."""
    from tests.test_delegated_activity import _followed

    ctx = SimpleNamespace(task_id="child", task_attempt=0, drive_root=tmp_path, task_metadata={})
    _agent_obj, events = _agent(ctx)
    _followed(ctx, daemon)
    return [row for row in (events.get_nowait() for _ in range(events.qsize())) if row["type"] == "send_message"]


def _delivered(tmp_path, monkeypatch, frames):
    """The same frames through supervisor delivery: live broadcast, bus, stored progress and history, while the child
    and its root run."""
    from supervisor import queue as task_queue

    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "chat.jsonl").touch()
    live, outbound = [], []
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = live.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda _topic, event: outbound.append(event))
    monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *_: 0)
    task = {"id": "child", "_attempt": 0, "delegation_role": "subagent",
            "root_task_id": "root", "parent_task_id": "root", "model": "coordinator-model"}
    delivery = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"child": {"task": task}},
                               send_with_budget=message_bus.send_with_budget,
                               append_jsonl=lambda *_: pytest.fail("delivery raised"))
    monkeypatch.setattr(task_queue, "RUNNING", {**delivery.RUNNING, "root": {"task": {"id": "root"}}})
    for frame in frames:
        events_chat_delivery._handle_send_message(frame, delivery)
    stored = dialogue_test.log_rows(tmp_path / "logs" / "progress.jsonl")
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"limit": "50"})))
    replay = [row for row in json.loads(response.body)["messages"] if row.get("is_progress")]
    return live, outbound, stored, replay


def _retained(drive_root, activities):
    from ouroboros.artifacts import read_actor_source_bytes

    return b"".join(read_actor_source_bytes(drive_root, "child", activity["source"]["ref"]) for activity in activities)


def test_the_wait_delivers_one_utterance_live_to_history_and_the_text_readers(tmp_path, monkeypatch):
    pieces = _pieces(PARAGRAPH, 6)
    steps = [[_tool(1), *_stream(2, pieces[:3], K1, complete=False)],
             [*_stream(5, pieces[3:], K1, complete=PARAGRAPH), _tool(9, "Edit"),
              *_stream(10, ["Checking", " the"], K2, complete=False),
              _abandoned(12, K2)],
             [_final(13, PARAGRAPH), _run_event(14, "run.completed")]]
    frames = _waited(tmp_path, monkeypatch, Daemon(steps))
    activities = [frame["progress_meta"]["delegated_activity"] for frame in frames]
    assert [[(p.get("speech", {}).get("op"), p.get("final"), p["text"]) for p in a["parts"]] for a in activities] == [
        [("fragment", None, "".join(pieces[:3]))],
        [("complete", None, PARAGRAPH), ("fragment", None, "Checking the")],
        [(None, True, PARAGRAPH)]]
    assert activities[1]["speech_abandoned"] == [{"actor": "claude/a01", "key": K2, "seq": 12}]
    assert [frame["text"].count(PARAGRAPH) for frame in frames] == [0, 0, 1], "the log never prints the paragraph twice"
    head = "".join(pieces[:3])
    assert f"claude · a01: {head}" in frames[0]["text"]
    assert f"claude · a01 (continued, complete): {PARAGRAPH[len(head):]}" in frames[1]["text"]
    assert "claude · a01 (abandoned): Checking the" in frames[1]["text"]
    assert f"claude · a01 (answer): {PARAGRAPH}" in frames[2]["text"]
    for rows in _delivered(tmp_path, monkeypatch, frames):
        assert [row["delegated_activity"] for row in rows] == activities
    retained = [json.loads(line) for line in _retained(tmp_path, activities).decode().splitlines()]
    assert retained == [event for step in steps for event in step], "every original line, both forms of the words"


# -- the engine's own normalized journals --------------------------------------------------

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "claudexor_speech"
SCENARIOS = ("messages", "multiblock", "replay", "joined")


def engine_journal(name):
    """The engine's served lines for ``name``, verbatim, with its timeline rows and answer,
    checked against the export's digests (``provenance.json``)."""
    provenance = json.loads((FIXTURES / "provenance.json").read_text(encoding="utf-8"))
    digests = next(row["files"] for row in provenance["scenarios"] if row["scenario"] == name)
    raw = {name_: (FIXTURES / name / name_).read_bytes() for name_ in digests}
    assert {name_: hashlib.sha256(data).hexdigest() for name_, data in raw.items()} == digests, "fixture bytes drifted"
    lines = raw["events.ndjson"].decode("utf-8").removesuffix("\n").split("\n")
    return SimpleNamespace(raw=raw["events.ndjson"], lines=lines, events=[json.loads(line) for line in lines],
                           timeline=json.loads(raw["timeline.json"]), answer=json.loads(raw["answer.json"]))


class Verbatim(Daemon):
    """``Daemon`` serving each journal event as the exact line the engine wrote, revealed in steps."""

    def __init__(self, journal, cuts):
        bounds, steps, first = [*cuts, journal.events[-1]["seq"]], [], 0
        for bound in bounds:
            steps.append([event for event in journal.events if first < event["seq"] <= bound])
            first = bound
        super().__init__(steps, run_id=journal.events[0]["run_id"])
        self.bounds = bounds
        self.line = {event["seq"]: line for event, line in zip(journal.events, journal.lines)}

    def handler(self, request):
        if request.url.path != f"/v2/runs/{self.run_id}/events":
            return super().handler(request)
        after = int(request.headers.get("last-event-id") or 0)
        body = ": connected\n\n" + "".join(f"id: {e['seq']}\nevent: {e['type']}\ndata: {self.line[e['seq']]}\n\n"
                                           for e in self.journal if e["seq"] > after)
        end = "event: end\ndata: {}\n\n" if self.revealed == len(self.steps) else ""
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body + end)


def _splits(count, *, most=None):
    """No cut, every single cut, and a cut every third event (each part at most ``most`` long)."""
    cuts = [(), *((k,) for k in range(1, count)), tuple(range(3, count, 3))]
    return [c for c in cuts if most is None or all(b - a <= most for a, b in zip((0, *c), (*c, count)))]


def _speech_facts(journal):
    """Per key, the engine's joined fragments and complete text; abandoned keys; unkeyed words."""
    keys, abandoned, unkeyed = {}, [], []
    for event in journal.events:
        payload = event["payload"]
        speech = payload.get("speech") or {}
        if speech.get("op") == "abandoned":
            abandoned.append(speech["key"])
        elif payload.get("type") == "message" and speech:
            entry = keys.setdefault(speech["key"], {"draft": "", "complete": None})
            if speech["op"] == "fragment":
                entry["draft"] += payload["text"]
            else:
                entry["complete"] = payload["text"]
        elif payload.get("type") == "message" and not payload.get("final"):
            unkeyed.append(payload["text"])
    return keys, abandoned, unkeyed


def _logged(records):
    """Each message part with the words its record's frame log prints for it."""
    out = []
    for record in records:
        lines, messages = _speech_lines(record), [part for part in record["parts"] if part["kind"] == "message"]
        assert len(lines) == len(messages), lines
        out += [(part, line.partition(": ")[2]) for part, line in zip(messages, lines)]
    return out


def _one_utterance_per_key(journal, records, *, exact=True):
    """What every reader of these records may rely on, however the polls cut the journal."""
    keys, abandoned, unkeyed = _speech_facts(journal)
    for key, facts in keys.items() if exact else ():
        words = "".join(text for part, text in _logged(records) if (part.get("speech") or {}).get("key") == key)
        assert words == (facts["draft"] if facts["complete"] is None else facts["complete"]), \
            (key, words, "the frame log prints each word of an utterance it saw whole once")
    parts = [part for record in records for part in record["parts"]]
    for record in records:
        named = [part["speech"]["key"] for part in record["parts"] if part.get("speech")]
        assert len(named) == len(set(named)), "a key is one part in a record"
    for key, facts in keys.items():
        mine = [part for part in parts if (part.get("speech") or {}).get("key") == key]
        drafts = "".join(part["text"] for part in mine if part["speech"]["op"] == "fragment")
        completes = [part["text"] for part in mine if part["speech"]["op"] == "complete"]
        assert completes == ([facts["complete"]] if facts["complete"] is not None else []), key
        assert facts["draft"].startswith(drafts) and (facts["complete"] is not None or drafts == facts["draft"]), key
        assert not any(part.get("updated") for part in mine), "the engine's complete texts equal their drafts"
    marks = [mark["key"] for record in records for mark in record.get("speech_abandoned", [])]
    assert marks == abandoned and not any((part.get("speech") or {}).get("op") == "complete"
                                          for part in parts if (part.get("speech") or {}).get("key") in abandoned)
    assert [part["text"] for part in parts if not part.get("speech") and not part.get("final")
            and part["kind"] == "message"] == unkeyed, "unkeyed words stay as they came, linked to nothing"
    finals = [part["text"] for part in parts if part.get("final")]
    assert finals == [journal.answer["text"]], "the typed final is the engine's answer, once"
    answers = [line for record in records for line in delegate_activity.progress_text(record).splitlines()
               if "(answer)" in line]
    assert answers == [f"claude · a01 (answer): {journal.answer['text']}"], "its words reach text readers whole"


@pytest.mark.parametrize("name", chosen_rows(SCENARIOS, 0, 1, 3))
def test_the_engines_journals_read_as_one_utterance_per_key_however_the_polls_cut_them(tmp_path, name):
    journal = engine_journal(name)
    assert journal.answer["hasFinal"] is True
    for cuts in _splits(len(journal.events)):
        delegate_activity.reset_process_memo()
        root = tmp_path / ("cut-" + "-".join(map(str, cuts)))
        daemon = Verbatim(journal, cuts)
        gateway, ctx, records, after = _gateway(daemon), _ctx(root, []), [], 0
        for step, bound in enumerate(daemon.bounds, start=1):
            daemon.revealed = step
            records += _records(ctx, gateway, bound, after=after, run_id=daemon.run_id)
            after = bound
        assert [(r["after_seq"], r["source"]["read_through"]) for r in records] == list(zip((0, *cuts), daemon.bounds))
        assert all(delegated_activity_meta(record, task_id="child") == record for record in records)
        assert _retained(root, records) == journal.raw, "the engine's lines are retained byte for byte"
        _one_utterance_per_key(journal, records)


def test_the_engines_timeline_rows_fold_the_same_way_in_the_window_view(subtests, tmp_path):
    case_paths = case_folders(tmp_path)
    for name in SCENARIOS:
        tmp_path = next(case_paths)
        with subtests.test(name=name):
            journal = engine_journal(name)
            rows = journal.timeline
            for cuts in _splits(len(rows), most=12):        # a window batch shows its last 12 rows
                delegate_activity.reset_process_memo()
                daemon = Daemon([[_harness(1, "message", text="x")]], stream=False, run_id=journal.events[0]["run_id"])
                daemon.revealed = 1
                gateway, ctx = _gateway(daemon), _ctx(tmp_path / ("cut-" + "-".join(map(str, cuts))), [])
                seen, records = delegate_progress.WindowObservations(), []
                for index, bound in enumerate((*cuts, len(rows))):
                    advance = seen.record({"timeline": rows[:bound], "lastSeq": bound}, bound)
                    assert not advance.events_omitted
                    records += _records(ctx, gateway, bound, rows=advance.events, run_id=daemon.run_id)
                assert all(record["source"]["kind"] == "timeline_window" for record in records)
                _one_utterance_per_key(journal, records, exact=False)


def test_the_engines_journal_through_the_wait_bus_and_history(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for name in SCENARIOS:
        tmp_path = next(case_paths)
        with subtests.test(name=name), monkeypatch.context() as monkeypatch:
            journal = engine_journal(name)
            count = len(journal.events)
            daemon = Verbatim(journal, (count // 3, 2 * count // 3))
            frames = _waited(tmp_path, monkeypatch, daemon)
            activities = [frame["progress_meta"]["delegated_activity"] for frame in frames]
            _one_utterance_per_key(journal, activities)
            assert sum(frame["text"].count(f"(answer): {journal.answer['text']}") for frame in frames) == 1
            for rows in _delivered(tmp_path, monkeypatch, frames):
                assert [row["delegated_activity"] for row in rows] == activities
            assert _retained(tmp_path, activities) == journal.raw


# -- a text naming the drafts it joins (Claude's citations mode) -------------------------------

def _joins(seq, text, names, *, actor=CLAUDE):
    """The CLI's one frame for a run of text blocks that no key completes, as the engine names that run."""
    event = _harness(seq, "message", text=text, actor=actor)
    event["payload"]["payload"] = {"joined_speech_keys": names}
    return event


def named_journal():
    """The recorded ``joined`` journal as the pinned adapter writes it: each joined frame also names the drafts since the
    last one. Derived here (the recording predates the field) from the stream the adapter's own test normalizes."""
    journal, run = engine_journal("joined"), []
    for event in journal.events:
        payload = event["payload"]
        if payload.get("speech"):
            run = list(dict.fromkeys([*run, payload["speech"]["key"]]))
        elif payload.get("type") == "message" and not payload.get("final"):
            payload["payload"], run = {"joined_speech_keys": run}, []
    lines = [json.dumps(event, ensure_ascii=False, separators=(",", ":")) for event in journal.events]
    return SimpleNamespace(events=journal.events, lines=lines, raw="".join(line + "\n" for line in lines).encode(),
                           answer=journal.answer)


def _read_in(tmp_path, steps, *, restart=None, **lost):
    """Every record of a journal revealed in ``steps``, one read each; ``restart`` forgets the process before that step."""
    delegate_activity.reset_process_memo()
    daemon, records, after = Lossy(steps, **lost), [], 0
    gateway, ctx = _gateway(daemon), _ctx(tmp_path, [])
    for step, events in enumerate(steps, start=1):
        if step == restart:
            delegate_activity.reset_process_memo()
        records += _read(ctx, daemon, gateway, step, events[-1]["seq"], after=after)
        after = events[-1]["seq"]
    assert all(delegated_activity_meta(record, task_id="child") == record for record in records)
    return records


def _printed(records):
    """The executor's words in the order the frame log prints them, without the typed answer's own line."""
    return "".join(line.partition(": ")[2] for record in records for line in _speech_lines(record) if "(answer)" not in line)


def _joined_texts(records):
    return [(part["text"], part["speech"]["joined"]) for record in records for part in record["parts"]
            if "joined" in part.get("speech", {})]


def _reads_once(journal, records):
    """However the polls cut it: two utterances and the answer, each word printed once, every line retained."""
    keys = [event["payload"]["speech"]["key"] for event in journal.events if event["payload"].get("speech")]
    assert _joined_texts(records) == [("Part one. Part two.", keys[:2]), ("Done.", keys[2:3])]
    assert _printed(records) == "Part one. Part two.Done."
    parts = [part for record in records for part in record["parts"] if part["kind"] == "message"]
    assert [part["text"] for part in parts if not part.get("speech")] == ["Done."] and parts[-1]["final"] is True, \
        "only the typed answer is outside a keyed utterance"
    for joined in (part for part in parts if "joined" in part.get("speech", {})):
        earlier = "".join(part["text"] for part in parts if part.get("speech", {}).get("op") == "fragment"
                          and part["speech"]["key"] in joined["speech"]["joined"])
        assert earlier == joined["text"][:joined.get("carried", 0)], \
            "a draft an earlier record read stays there; one read with its joined text gives it its place"
    for record in records:
        card = delegate_activity.card_text(record, 650)
        assert max(card.count(words) for words in ("Part one.", " Part two.")) <= 1, card


def test_a_named_joined_text_and_its_drafts_read_once_however_the_polls_cut_them(tmp_path):
    journal = named_journal()
    for cuts in _splits(len(journal.events)):
        delegate_activity.reset_process_memo()
        root, daemon, records, after = tmp_path / ("cut-" + "-".join(map(str, cuts))), Verbatim(journal, cuts), [], 0
        gateway, ctx = _gateway(daemon), _ctx(root, [])
        for step, bound in enumerate(daemon.bounds, start=1):
            daemon.revealed = step
            records += _records(ctx, gateway, bound, after=after, run_id=daemon.run_id)
            after = bound
        _reads_once(journal, records)
        assert _retained(root, records) == journal.raw, "both forms of the words stay in the source, byte for byte"
        assert all(delegated_activity_meta(record, task_id="child") == record for record in records)


def test_the_named_journal_reads_once_live_on_the_bus_stored_and_from_history(tmp_path, monkeypatch):
    journal = named_journal()
    frames = _waited(tmp_path, monkeypatch, Verbatim(journal, (2, 3, 8)))      # the page's sequence, part by part
    activities = [frame["progress_meta"]["delegated_activity"] for frame in frames]
    _reads_once(journal, activities)
    assert [frame["text"].count("(complete as streamed above)") for frame in frames] == [0, 0, 1, 1]
    for rows in _delivered(tmp_path, monkeypatch, frames):
        assert [row["delegated_activity"] for row in rows] == activities


RUN = [_said(1, "Part one.", K1, "fragment"), _said(2, " Part two.", K2, "fragment")]
WHOLE, OTHER = "Part one. Part two.", "claude:ses-2:1:0"


@pytest.mark.parametrize("events", [
    # In these three the words are right, so only the order of the keys refuses the text.
    pytest.param([_said(1, "Again.", K1, "fragment"), _said(2, "Again.", K2, "fragment"), _joins(3, "Again.Again.", [K2, K1])],
                 id="other-order"),
    pytest.param([*RUN, _joins(3, "Part one.", [K1])], id="run-half-named"),
    pytest.param([*RUN, _said(3, " Part three.", K3, "fragment"), _joins(4, "Part one. Part three.", [K1, K3])],
                 id="one-inside-unnamed"),
    pytest.param([*RUN, _joins(3, WHOLE, [OTHER, K1, K2])], id="key-never-seen"),
    pytest.param([*RUN, _joins(3, "Part one. Part 2.", [K1, K2])], id="other-words"),
    pytest.param([RUN[0], _harness(2, "message", text="A sub-agent's words."), _said(3, " Part two.", K2, "fragment"),
                  _joins(4, WHOLE, [K1, K2])], id="unkeyed-words-inside"),
    pytest.param([*RUN, _harness(3, "message", text="Other words."), _joins(4, WHOLE, [K1, K2])], id="unkeyed-words-after"),
    pytest.param([RUN[0], _said(2, "Another session.", OTHER, "fragment"), _said(3, " Part two.", K2, "fragment"),
                  _joins(4, WHOLE, [K1, K2])], id="sessions-interleaved"),
    pytest.param([RUN[0], _said(2, " Part two.", K2, "fragment", actor=("claude", "a02")), _joins(3, WHOLE, [K1, K2])],
                 id="other-actor"),
    pytest.param([*RUN, _abandoned(3, K2), _joins(4, WHOLE, [K1, K2])], id="abandoned"),
    pytest.param([_said(1, "Part one.", K1, "complete"), _said(2, " Part two.", K2, "fragment"), _joins(3, WHOLE, [K1, K2])],
                 id="already-complete"),
    *(pytest.param([*RUN, _joins(3, WHOLE, names)], id=f"names-{index}")
      for index, names in enumerate(([], None, K1, {K1: 1}, 2, [K1, None], [[K1], K2]))),
])
def test_a_joined_text_without_whole_proof_leaves_every_word_as_it_was_read(tmp_path, events):
    """One read or one per event: each message stays its own part with its own words, and none is called a repeat."""
    said = [(event["payload"].get("speech"), event["payload"]["text"]) for event in events
            if event["payload"]["type"] == "message"]
    for index, steps in enumerate(([events], [[event] for event in events])):
        parts = [part for record in _read_in(tmp_path / str(index), steps) for part in record["parts"]]
        assert [(part.get("speech"), part["text"]) for part in parts] == said
        assert not any({"joined", "carried", "updated"} & part.keys() for part in parts)


@pytest.mark.parametrize("steps,lost", [
    pytest.param([[RUN[0], _tool(2), _said(3, " Part two.", K2, "fragment"), _joins(4, WHOLE, [K1, K2])]], {"missing": [2]},
                 id="gap-in-one-read"),
    pytest.param([[RUN[0]], [_tool(2), _said(3, " Part two.", K2, "fragment")], [_joins(4, WHOLE, [K1, K2])]],
                 {"unreadable": [2]}, id="gap-between-reads"),
    pytest.param([[RUN[0]], [RUN[1]], [_joins(3, WHOLE, [K1, K2])]], {"restart": 3}, id="restart"),
    pytest.param([[RUN[0]], [_said(2, " More.", K1, "fragment")], [_joins(3, " More.", [K1])]], {"restart": 3},
                 id="restart-inside-a-draft"),
])
def test_a_joined_text_whose_drafts_did_not_all_pass_here_stays_beside_them(tmp_path, steps, lost):
    records = _read_in(tmp_path, steps, **lost)
    joined = steps[-1][-1]["payload"]["text"]
    assert _joined_texts(records) == [] and records[-1]["parts"][-1]["text"] == joined
    assert "speech" not in records[-1]["parts"][-1] and "carried" not in records[-1]["parts"][-1]
    assert joined in delegate_activity.progress_text(records[-1]), "text readers keep every word too"


def test_a_repeated_joined_frame_and_a_later_run_stay_their_own_utterances(tmp_path):
    """The run is named once: its second copy joins nothing, whatever it names, and the next run starts afresh. A frame
    naming only the latest drafts joins those and leaves the earlier one a draft; a delta after it has no key left and
    stays its own words."""
    events = [*RUN, _joins(3, WHOLE, [K1, K2]), _joins(4, WHOLE, [K1, K2]), _joins(5, " Part two.", [K2]),
              _said(6, "Earlier.", K3, "fragment"), _said(7, "Later.", K4, "fragment"), _joins(8, "Later.", [K4]),
              _harness(9, "message", text=" And more.", delta=True), _tool(10)]
    for index, steps in enumerate(([events], [[event] for event in events])):
        records = _read_in(tmp_path / str(index), steps)
        assert _joined_texts(records) == [(WHOLE, [K1, K2]), ("Later.", [K4])]
        unkeyed = [part["text"] for record in records for part in record["parts"] if "speech" not in part]
        assert unkeyed == [WHOLE, " Part two.", " And more."]
        assert _printed(records) == WHOLE + WHOLE + " Part two." + "Earlier.Later. And more."


def test_a_joined_text_takes_its_drafts_place_in_their_own_read_and_moves_nothing_else(tmp_path):
    """Read together with its drafts, the text stands where the first of them began. Another attempt's block of the same
    key, the problem, the thinking, the counted call and equal words no key names keep their places and their seqs."""
    events = [_harness(1, "message", text="Reading the feed."), _said(2, "Part one.", K1, "fragment"),
              _said(3, "Another attempt.", K2, "fragment", actor=("claude", "a02")), _tool(4),
              _harness(5, "tool_result", tool={"name": "Bash", "status": "error", "error_summary": "exit 1"}),
              _harness(6, "thinking", text="The feed renamed it."), _said(7, " Part two.", K2, "fragment"),
              _joins(8, WHOLE, [K1, K2]), _harness(9, "message", text=WHOLE)]
    record, = _read_in(tmp_path, [events])
    assert [(part["kind"], part["actor"], part["text"], part["seq"], part.get("last_seq")) for part in record["parts"]] == [
        ("message", "claude/a01", "Reading the feed.", 1, 1), ("message", "claude/a01", WHOLE, 2, 8),
        ("message", "claude/a02", "Another attempt.", 3, 3), ("problem", "claude/a01", "exit 1", 5, None),
        ("thinking", "claude/a01", "The feed renamed it.", 6, 6), ("message", "claude/a01", WHOLE, 9, 9)]
    assert _joined_texts([record]) == [(WHOLE, [K1, K2])] and not {"omitted", "speech_omitted"} & record.keys()
    assert record["technical"]["seqs"] == [[4, 4]]
    assert [json.loads(line) for line in _retained(tmp_path, [record]).decode().splitlines()] == events, \
        "the drafts it stands for stay in the source"


def test_a_streamed_block_is_remembered_by_digest_and_lengths_and_only_the_latest_of_a_run(tmp_path, monkeypatch):
    """However long a run streams, none of its words stay here, and past the bound its earliest block goes: a text naming
    that block is unproven and stays as it was read."""
    _read_in(tmp_path / "held", [[RUN[0]], [_said(2, " Part", K2, "fragment")], [_said(3, " two.", K2, "fragment")]])
    held = delegate_activity._memo("child", "run-1").drafts["claude/a01"]
    assert {key: (digest.digest(), chars, shown) for key, (digest, chars, shown) in held.items()} == {
        K1: (hashlib.sha256(b"Part one.").digest(), 9, 9), K2: (hashlib.sha256(b" Part two.").digest(), 10, 10)}
    monkeypatch.setattr(delegate_activity, "_MAX_CUTS", 2)
    run = [*RUN, _said(3, " Part three.", K3, "fragment")]
    for names, proven in (([K1, K2, K3], False), ([K2, K3], True)):
        text = "".join(event["payload"]["text"] for event in run[-len(names):])
        records = _read_in(tmp_path / str(len(names)), [run, [_joins(4, text, names)]])
        assert _joined_texts(records) == ([(text, names)] if proven else []) and records[-1]["parts"][0]["text"] == text


@pytest.mark.parametrize("joined", [False, True], ids=["own-complete", "joined"])
def test_the_frame_log_goes_on_from_the_first_words_it_did_not_show_whole(tmp_path, joined):
    """The middle piece passes a line's bound, so the complete text is printed from there, after the words shown whole."""
    middle = " " + "w" * 700
    text = f"the{middle} cat"
    end = _joins(4, text, [K1]) if joined else _said(4, text, K1, "complete")
    records = _read_in(tmp_path, [[_said(1, "the", K1, "fragment")], [_said(2, middle, K1, "fragment")],
                                  [_said(3, " cat", K1, "fragment"), end]])
    part, = records[-1]["parts"]
    assert (part["text"], part["speech"]["op"], part["carried"]) == (text, "complete", len("the"))
    assert f"claude · a01 (continued, complete): {truncate_within_limit(text[len('the'):], 600)}" in \
        delegate_activity.progress_text(records[-1])


@pytest.mark.parametrize(("before", "drafts", "errors", "line"), [
    pytest.param([], ["A", "B"], 39, "(complete as streamed above)", id="cut-below-them"),       # one error is left out
    pytest.param(["n" * 550] * 3, ["A", "w" * 500], 0, f"(continued, complete): {'w' * 500}", id="cut-in-the-second"),
    pytest.param([], ["A", " ", "B"], 0, "(complete as streamed above)", id="blank-between"),
])
def test_a_joined_text_prints_again_only_what_no_earlier_line_showed_whole(tmp_path, before, drafts, errors, line):
    """A frame past its bound still showed the messages that stand whole above the cut; a blank draft has no line to show."""
    first = [_harness(1 + index, "message", text=text) for index, text in enumerate(before)]
    first += [_said(len(first) + 1 + index, text, key, "fragment") for index, (text, key) in enumerate(zip(drafts, (K1, K2, K3)))]
    first += [_harness(len(first) + 1 + index, "tool_result", tool={"name": "Bash", "status": "error", "error_summary": "e" * 25})
              for index in range(errors)]
    streamed, done = _read_in(tmp_path, [first, [_joins(len(first) + 1, "".join(drafts), [K1, K2, K3][:len(drafts)])]])
    frame, whole = delegate_activity.progress_text(streamed), delegate_activity.progress_text({**streamed, "omitted": {}})
    assert ("OMISSION NOTE" in frame, "OMISSION NOTE" in whole) == (bool(before or errors), bool(before)), \
        "the control: the note on the error left out is what takes the first of these frames past its bound"
    assert _speech_lines(done) == [f"claude · a01 {line}"]


def _cited(count, first=1):
    """A cited report's shape: ``count`` short blocks from seq ``first``, 300 code points each, their keys and joined text."""
    pieces = [f"[{index:03}] " + "w" * 294 for index in range(count)]
    keys = [f"claude:ses-1:5:{index}" for index in range(count)]
    return [_said(first + i, piece, key, "fragment") for i, (piece, key) in enumerate(zip(pieces, keys))], keys, "".join(pieces)


def test_a_long_joined_text_is_shown_whole_beside_the_answer_streamed_or_read_at_once(tmp_path):
    """Its 13 500 code points pass an ordinary preview, which would cut it and hide words of the drafts it stands for."""
    drafts, keys, text = _cited(45)
    ends = [_joins(46, text, keys), _final(47, text)]
    for name, steps in (("streamed", [drafts[:20], drafts[20:40], [*drafts[40:], *ends]]), ("at-once", [[*drafts, *ends]])):
        last = _read_in(tmp_path / name, steps)[-1]
        joined, answer = last["parts"]
        assert _joined_texts([last]) == [(text, keys)] and joined["chars"] == len(text) and "truncated" not in joined
        assert answer["final"] is True and answer["truncated"] is True and "omitted" not in last
        assert len(json.dumps(last, ensure_ascii=False)) <= delegate_activity._RECORD_CHARS


def test_a_row_without_room_for_a_joined_text_leaves_out_that_copy_alone_and_names_it(tmp_path):
    """The copy is shown whole or not at all. Left out, it is counted and named, and the drafts that hold its words, the
    other messages and the answer keep their places."""
    # A 6 000 note and the answer's preview leave 12 000: enough for 38 drafts, not for their joined text and its 38 keys.
    drafts, keys, text = _cited(38, first=2)
    crowded, = _read_in(tmp_path / "crowded", [[_harness(1, "message", text="n" * 6000), *drafts, _joins(40, text, keys),
                                                _final(41, text)]])
    *others, answer = crowded["parts"]
    assert [part["text"] for part in others] == ["n" * 6000, *(event["payload"]["text"] for event in drafts)]
    assert answer["final"] is True and _joined_texts([crowded]) == []
    assert (crowded["omitted"], crowded["speech_omitted"]) == (
        {"message": 1}, [{"actor": "claude/a01", "key": keys[0], "seq": 40, "last_seq": 40}])
    assert delegate_activity.card_text(crowded, 650).endswith("Not in this card: 1 message")
    beyond = [_said(1, "a" * 12_000, K1, "fragment"), _said(2, "b" * 12_001, K2, "fragment"),
              _joins(3, "a" * 12_000 + "b" * 12_001, [K1, K2])]                                  # longer than any row
    for index, steps in enumerate(([beyond], [[event] for event in beyond])):
        records = _read_in(tmp_path / f"beyond-{index}", steps)
        assert [(part["speech"], part["chars"]) for record in records for part in record["parts"]] == [
            ({"key": K1, "op": "fragment"}, 12_000), ({"key": K2, "op": "fragment"}, 12_001)]
        assert (records[-1]["omitted"], records[-1]["speech_omitted"]) == (
            {"message": 1}, [{**LEFT_OUT, "seq": 3, "last_seq": 3}])
    # The frame text says so too, and where the message is whole, however much else it had to cut.
    for record in (crowded, records[-1]):
        text = delegate_activity.progress_text(record)
        assert text.endswith(f"\nnot shown here: 1 message (whole in the source)\nsource: artifact_store:{record['source']['ref']['path']}")
        assert len(text) <= delegate_activity._PROGRESS_TEXT_CHARS


@pytest.mark.parametrize(("problem", "where"), [
    (None, "on the run's journal"), ({"code": "run_expired_by_retention", "retryable": False}, "they can no longer be read"),
    ({"code": "store_busy", "retryable": True}, "not read yet"),
], ids=["served", "refused-for-good", "refused-this-time"])
def test_a_message_left_out_of_a_frame_without_a_source_is_promised_only_where_it_can_be_read(tmp_path, monkeypatch, problem, where):
    """The source was not kept, so the frame says what Logs and the card say: the journal has it unless the engine refused it."""
    monkeypatch.setattr(delegate_activity, "_persist", lambda *_a, **_kw: {})
    delegate_activity.reset_process_memo()
    values = [_harness(seq, "message", text=f"Note {seq}.") for seq in range(1, 42)]
    read = RunEventsRead(events=[RunEvent(value["seq"], value["type"], json.dumps(value), value) for value in values],
                         through_seq=41, problem=problem and {**problem, "required_actions": []})
    (record, _commit), = delegate_activity.stream_observations(_ctx(tmp_path, []), "run-1", read, after=0)
    assert record["omitted"] == {"message": 1} and record["source"].get("retryable") is (problem or {}).get("retryable")
    assert delegate_activity.progress_text(record).endswith(f": Note 40.\nnot shown here: 1 message ({where})")


def test_a_refusal_for_good_decides_where_left_out_words_are_in_whatever_order_it_stands():
    """One record can name both a refusal for now and one for good: the journal is then gone, whichever comes first."""
    def ending(source, *gaps):
        rows = [{"after_seq": seq, "through_seq": seq + 1, "reason": "stream_error:x", "retryable": again}
                for seq, again in enumerate(gaps, 7)]
        return delegate_activity.progress_text({"run_id": "run-1", "through_seq": 9, "source": source, "gaps": rows,
                                                "omitted": {"message": 1}}).rpartition("not shown here: ")[2]

    now, gone = {"retryable": True}, {"retryable": False}
    assert [ending(now, False), ending(gone, True), ending({}, True, False), ending({}, False, True)] == [
        "1 message (they can no longer be read)"] * 4
    assert ending(now, True) == "1 message (not read yet)"


def test_placing_joined_texts_reads_each_part_a_fixed_number_of_times():
    """A catch-up can bring a thousand of them in one read; twice the messages take twice the work."""
    class Part(dict):
        reads = 0

        def __getitem__(self, key):
            Part.reads += 1
            return super().__getitem__(key)

        def get(self, key, default=None):
            Part.reads += 1
            return super().get(key, default)

    def reads(messages):
        parts = []
        for index in range(messages):
            keys, seq = [f"claude:ses-1:{index}:0", f"claude:ses-1:{index}:1"], 3 * index + 1
            for offset, (words, speech) in enumerate([("one", {"key": keys[0], "op": "fragment"}), (" two", {"key": keys[1], "op": "fragment"}),
                                                      ("one two", {"key": keys[0], "op": "complete", "joined": keys})]):
                parts.append(Part(kind="message", actor="claude/a01", text=words, seq=seq + offset, last_seq=seq + offset, speech=speech))
        Part.reads = 0
        kept, left = delegate_activity._bounded(parts)
        assert [part["text"] for part in kept] == ["one two"] * min(messages, 40) and len(left) == 3 * max(0, messages - 40)
        return Part.reads

    assert reads(400) < 3 * reads(200)
