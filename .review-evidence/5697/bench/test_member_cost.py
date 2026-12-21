"""One-off synthetic cost witness for chronicle members reads (#5697).

From each isolated checkout (copy the exact same file into both):
    python scripts/run_tests.py -p tests.ci_evidence -s -n 0 .review-evidence/5697/bench/test_member_cost.py

Optional environment: MEMBER_COST_SIZES=0,256,2048 (increasing noise counts),
MEMBER_COST_REPEATS=3 (CPU samples per case), MEMBER_COST_STRICT=1 (require
recovery, intended for the candidate). Run serially, same Python/SQLite and
sizes on both revisions; record each checkout's SHA outside the benchmark.
Lines prefixed MEMBER_COST are JSON. Compare like noise/size/case keys. A
recoverable_gap is a cheaper or costlier *failed recovery*, not a successful
read to compare as equivalent work. No live data, filesystem-cache flush or
wall-time threshold. The fixture exercises the real resumed import, then
writes retained record shapes directly; current writer behavior has its own tests.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import statistics
import time
import tracemalloc
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ouroboros import chat_chain, dialogue_import, dialogue_store, store
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.projects_registry import create_project
from ouroboros.tool_access import canonical_data_root
from ouroboros.tools.chronicle import _memory_read
from ouroboros.tools.tool_context import ToolContext
from tests import _dialogue

MAIN = "1"
STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)
WRITER = {"kind": "mind", "task_id": "witness-writer", "focus": {"role": "root", "task_id": "witness-writer"}}
OLD_SHAPES = ("clipped_span", "reversed_span", "clipped_no_span", "reversed_no_span")
READER = re.compile(r"memory_read\(room_id='([^']+)', rows=true, from='([^']+)', to='([^']+)'\)")
ROW = re.compile(r"^\[[^\n]*?; (row:-?\d+@[^\s;\]]+#[0-9a-f]{12})\] (.*)$")
COUNTS = re.compile(r"\broom:1 (\d+) recorded, (\d+) found, (\d+) missing\b")


def _message(i, room=1):
    return {"ts": (STAMP + timedelta(seconds=i)).isoformat(), "chat_id": room,
            "direction": "out", "text": f"Synthetic line {i}."}


def _addr(row):
    return chat_chain.format_address(chat_chain.row_address(row))


def _read_printed(ctx, room, first, last):
    text = _memory_read(ctx, room_id=room, rows=True, **{"from": first, "to": last})
    head, continuation, *_ = (text.splitlines() + [""])[:2]
    assert head.startswith(f"room {room}; rows") and "incomplete:" not in head, text
    assert continuation.startswith("complete: no further rows"), text
    return [(room, m[1], m[2]) for line in text.splitlines()[2:] if (m := ROW.match(line))]


def _resumed_dialogue(root, monkeypatch, delayed, fresh):
    def interrupt(*_args):
        raise SystemExit("synthetic interruption")

    dialogue_import.cutover(root)
    dialogue_store.append(root, "chat", _message(0), emit_live=False)
    dialogue_import.export_for_older_body(root)
    _dialogue.seed(root, live={"chat": delayed})
    with monkeypatch.context() as stopped:
        stopped.setattr(dialogue_import, "import_segment", interrupt)
        with pytest.raises(SystemExit, match="synthetic interruption"):
            dialogue_import.cutover(root)
    store.close_connections()
    seqs = {}
    for row in fresh:
        seqs[_addr(row)] = dialogue_store.append(root, "chat", row, emit_live=False).seq
    dialogue_import.cutover(root)
    return seqs


def _record_id(result):
    assert result.ok, result
    return result.record["id"]


def _witnesses(root, monkeypatch, ctx):
    normal = [_message(i) for i in (100, 101, 103)]
    edited = [_message(i) for i in (110, 111, 112)]
    old = {shape: [_message(10 + i), _message(20 + 2 * i), _message(21 + 2 * i)]
           for i, shape in enumerate(OLD_SHAPES)}
    seqs = _resumed_dialogue(root, monkeypatch, [rows[0] for rows in old.values()],
                             [*(row for rows in old.values() for row in rows[1:]),
                              *normal[:2], _message(102), normal[2], *edited])
    chronicle = ChronicleStore(root)
    assert chronicle.ensure_activated()["kind"] == "activation"
    assert chronicle.publish([], scan_state={"legacy_frontier": {"status": "exact", "pos": 0}}).ok
    entries = list(chat_chain.iter_room_rows(root, MAIN))
    by_address = {chat_chain.format_address(address): (address, pos) for address, _row, pos in entries}

    def coordinates(rows):
        addresses, positions = zip(*(by_address[_addr(row)] for row in rows))
        return addresses, [min(positions), max(positions)]

    def expected(rows):
        return Counter((MAIN, _addr(row), row["text"]) for row in rows)

    def page(name, rows):
        addresses, span = coordinates(rows)
        return _record_id(chronicle.publish_page(room_id=MAIN, text=f"Synthetic {name}.", author=WRITER, covers={
            "mode": "range", "rows": [a["row_sha256"] for a in addresses], "stream_span": span,
            "first": addresses[0], "last": addresses[-1], "count": len(rows),
        }))

    gone = chat_chain.source_row_id(edited[1])
    cases = {"bounded_page": (page("bounded page", normal), expected(normal), None),
             "edited_member": (page("page before edit", edited), expected((edited[0], edited[2])), gone)}
    revised = dialogue_store.revise_text(root, "chat", seqs[_addr(edited[1])], "Synthetic replacement.")
    assert chat_chain.source_row_id(revised) != gone
    assert chat_chain.resolve_row(root, _addr(edited[1]))[0] is None
    assert _read_printed(ctx, MAIN, _addr(revised), _addr(revised)) == [(MAIN, _addr(revised), revised["text"])]
    for shape, rows in old.items():
        addresses, span = coordinates(rows)
        a, b, c = map(_addr, rows)
        assert by_address[a][1] > max(by_address[b][1], by_address[c][1]), "fixture lost the pos/seq inversion"
        # The unaltered, truthful physical range can read the sources. It can
        # include unrelated rows; membership readers must not return those.
        actual = _read_printed(ctx, MAIN, a, c)
        assert [entry for entry in actual if entry in expected(rows)] == list(expected(rows))
        first, last = (a, b) if shape.startswith("clipped") else (b, a)
        scope = {"conversations": ["room:1"], "rooms": {MAIN: {"from": first, "to": last}}}
        if not shape.endswith("no_span"):
            scope["stream_span"] = span
        node = _record_id(chronicle.publish_telling(room_id=MAIN, text=f"Retained synthetic {shape}.", author=WRITER,
                                                    rooms={MAIN: [r["row_sha256"] for r in addresses]}, scope=scope))
        cases[shape] = (node, expected(rows), None)
    child_ids = (cases["clipped_span"][0], cases["reversed_no_span"][0])
    parent = _record_id(chronicle.publish_telling(room_id=MAIN, text="Two synthetic source records.",
                                                 author=WRITER, tellings=child_ids))
    context_rows = cases["clipped_span"][1] + cases["reversed_no_span"][1]
    cases["two_nested"] = (parent, context_rows, None)
    return chronicle.log_path, cases, child_ids


def _measure(read, repeats, monkeypatch):
    # Warm, then three separate observations so allocation tracing and the
    # observer do not inflate the CPU figures. Setup and link-following are out.
    expected = read()
    cpu = []
    for _ in range(repeats):
        started = time.process_time_ns()
        text = read()
        cpu.append(time.process_time_ns() - started)
        assert text == expected
    assert not tracemalloc.is_tracing(), "run without a pre-existing tracemalloc tracer"
    tracemalloc.start()
    try:
        text = read()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert text == expected

    decoded = 0
    original = dialogue_store._row

    def observe(record):
        nonlocal decoded
        if record["stream"] == "chat":
            decoded += 1
        return original(record)

    with monkeypatch.context() as spy:
        spy.setattr(dialogue_store, "_row", observe)
        assert read() == expected
    # Count every chat-body materialization through dialogue_store._row, including
    # repeated visits and address probes. Excludes SQL-only index/metadata work.
    return expected, {"cpu_ns_median": int(statistics.median(cpu)), "cpu_ns_samples": cpu,
                      "python_peak_bytes": peak, "chat_bodies_materialized": decoded}


def _classify(text, rendered, *, name, wanted, gone, children):
    old = name in OLD_SHAPES or name == "two_nested"
    expected_gap = False
    lines = text.splitlines()
    assert lines[0].startswith("members of ") and lines[1].endswith("; complete"), text
    counts = COUNTS.search(lines[0])
    if name == "two_nested":
        for node in children:
            # A nested record with no runs is still rendered if it names missing refs.
            assert f"under telling {node}:" in text, text
    else:
        wanted_count = sum(wanted.values()) + bool(gone)
        shown_count = sum(rendered.values())
        assert counts and tuple(map(int, counts.groups())) == (wanted_count, shown_count, wanted_count - shown_count), text
        if gone:
            assert gone[:12] in text, text  # stored SHA is explicitly named as missing, despite the replacement's presence
            expected_gap = True
    assert not rendered - wanted, f"{name}: emitted readers returned extra or repeated rows: {rendered - wanted}"
    if rendered == wanted:
        return "edited_sha_gap" if expected_gap else "exact"
    assert old, f"{name}: emitted readers lost {wanted - rendered}"
    return "recoverable_gap"


@pytest.mark.parametrize("noise", ["same_room", "foreign_room"])
def test_member_cost(tmp_path, monkeypatch, noise):
    owned = os.environ.get("OUROBOROS_TEST_TEMP_ROOT")
    assert owned and tmp_path.resolve().is_relative_to(Path(owned).resolve()), "use scripts/run_tests.py"
    sizes = [int(x) for x in os.getenv("MEMBER_COST_SIZES", "0,256,2048").split(",")]
    repeats = int(os.getenv("MEMBER_COST_REPEATS", "3"))
    strict = os.getenv("MEMBER_COST_STRICT", "0")
    assert sizes[0] == 0 and sizes == sorted(set(sizes)) and 1 <= repeats <= 20 and strict in {"0", "1"}

    _dialogue.confirm_first_use(tmp_path)
    foreign = int(create_project(tmp_path, "synthetic-neighbour", name="Synthetic neighbour")["chat_id"])
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="witness-reader", current_chat_id=1)
    assert canonical_data_root(ctx) == tmp_path.resolve()
    journal, cases, children = _witnesses(tmp_path, monkeypatch, ctx)
    original = journal.read_bytes()
    growth_room = 1 if noise == "same_room" else foreign
    unresolved = []
    previous = 0
    for size in sizes:
        for i in range(previous, size):
            dialogue_store.append(tmp_path, "chat", _message(1000 + i, growth_room), emit_live=False)
        previous = size
        if size:
            last = _message(999 + size, growth_room)
            assert _read_printed(ctx, str(growth_room), _addr(last), _addr(last)) == [
                (str(growth_room), _addr(last), last["text"]),
            ]
            if noise == "foreign_room":
                assert not _read_printed(ctx, MAIN, _addr(last), _addr(last))
        for name, (node, wanted, gone) in cases.items():
            text, sample = _measure(lambda: _memory_read(ctx, node_id=node, members=True), repeats, monkeypatch)
            calls = READER.findall(text)
            rendered = Counter(row for args in calls for row in _read_printed(ctx, *args))
            outcome = _classify(text, rendered, name=name, wanted=wanted, gone=gone, children=children)
            assert journal.read_bytes() == original, "reading members or their rows changed the chronicle journal"
            print("MEMBER_COST " + json.dumps({"noise": noise, "noise_rows": size, "case": name, "status": outcome,
                                             "expected_readable": sum(wanted.values()), "known_missing": int(bool(gone)),
                                             "returned": sum(rendered.values()), "printed_readers": len(calls),
                                             "sqlite": sqlite3.sqlite_version, **sample}, separators=(",", ":")), flush=True)
            if outcome == "recoverable_gap":
                unresolved.append((size, name))
    if strict == "1":
        assert not unresolved, f"{noise}: recoverable sources still missing: {unresolved}"
