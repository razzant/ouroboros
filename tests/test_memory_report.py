"""``devtools/memory_report.py`` over small synthetic logs: each section's counts, joins and unmatched lines."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from devtools import memory_report


def at(minute: int, day: str = "2026-12-05") -> str:
    return f"{day}T10:{minute:02d}:00+00:00"


def view(task: str, role: str, room: int, need: int, lowered: bool, minute: int) -> dict:
    return {"ts": at(minute), "type": "context_memory_view", "task_id": task, "role": role, "room_id": room,
            "floor": {"mode_switch": {"from": "max", "to": "low"} if lowered else None,
                      "holding": {"tokens": {"old story": need // 10}}},
            "max_room": {"window": 1000, "need": need + 500, "telling_need": need}}


def fold(task: str, minute: int, freed: int) -> dict:
    return {"ts": at(minute), "type": "task_checkpoint", "checkpoint_kind": "context_view", "task_id": task,
            "round": 2, "status": "applied", "reclaimed_tokens": freed, "fit_after": {"window": {"usable": 1000}}}


def model_round(task: str, minute: int, prompt: int, cached: int) -> dict:
    return {"ts": at(minute), "type": "llm_round", "task_id": task, "prompt_tokens": prompt, "cached_tokens": cached}


def call(task: str, minute: int, tool: str, args: dict, **more) -> dict:
    return {"ts": at(minute), "type": "tool_call", "tool": tool, "task_id": task, "args": args, **more}


def write(task: str, minute: int, kind: str, node: str, effect: str, rows: int) -> dict:
    preview = json.dumps({"effect": effect, "kind": kind, "node_id": node, "ok": True, "rows": rows})
    return call(task, minute, "chronicle_write", {"kind": kind, "text": "secret words"}, result_preview=preview)


def put(path: Path, rows: list, extra: str = "") -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + extra, encoding="utf-8")


def sizes(kind: str, own: str, told: str, rest: str = "") -> str:
    return f"the {kind}'s own words: {own} tokens; its 4 rows' own words: {told} tokens{rest}"


def make_root(tmp_path: Path) -> Path:
    later = {**view("main", "integrator", 7, 5000, True, 0), "ts": at(0, "2026-12-06")}
    events = [
        view("main", "integrator", 7, 1200, True, 0),
        view("main", "integrator", 7, 800, False, 1),
        view("wake", "consciousness", 9, 900, False, 2),
        view("helper", "nanny", 7, 100, False, 3),
        view("writer", "integrator", 7, 950, False, 3),
        later,  # past --until
        model_round("main", 9, 900, 800),
        fold("main", 11, 300),
        model_round("main", 12, 600, 100),
        fold("main", 18, 200),
        model_round("main", 19, 700, 600),
        {**fold("main", 50, 0), "reclaimed_tokens": None},  # no compact_context call of its own
        {**fold("main", 51, 9), "status": "no_op"},
        model_round("idle", 9, 500, 0),
        fold("idle", 11, 100),  # its next request is missing, and it has no tool calls
    ]
    source = {"source_ref": {"path": "kept/1"}}
    calls = [
        call("main", 1, "read_file", {"path": "a.py"}),
        call("main", 2, "read_file", {"path": "b.py"}),
        call("main", 3, "memory_read", source),
        call("main", 4, "edit_text", {"path": "a.py"}),  # not a read
        call("main", 10, "compact_context", {"keep_last_n": 2, "working_note": "secret words"}),
        call("main", 13, "read_file", {"path": "a.py", "start_line": 5}),  # asked again
        call("main", 14, "read_file", {"path": "c.py"}),
        call("main", 15, "run_command", {"cmd": "ls"}),
        call("main", 16, "memory_read", source),  # asked again
        call("main", 17, "compact_context", {"keep_last_n": 1.5}),  # an odd selector
        *[call("main", minute, "read_file", {"path": "a.py"}) for minute in range(20, 42)],  # 22, past the cap
        write("writer", 20, "page", "p1", sizes("page", "100", "1,000"), 4),
        write("writer", 21, "page", "p1", sizes("page", "100", "1,000"), 4),  # the same record again
        write("writer", 22, "page", "p2", sizes("page", "10", "20", ", 1 size not read"), 1),
        write("writer", 23, "decision", "d1", sizes("page", "10", "20"), 0),  # reprints another record's sizes
        call("writer", 24, "chronicle_write", {"kind": "page"}, result_preview="[1]"),  # no object
        call("writer", 25, "chronicle_write", {"kind": "page"}, result_preview=json.dumps({"repeated": True})),
        write("wake", 26, "telling", "t1", "the telling's own words: 50 tokens; the words it stands over: 150 tokens", 0),
        write("helper", 27, "page", "h1", sizes("page", "10", "30"), 4),
        write("ghost", 28, "page", "g1", sizes("page", "10", "30"), 4),  # no view receipt
        call("wake", 29, "chronicle_write", {"kind": "page"}, is_error=True, result_preview="refused"),
        {**write("writer", 30, "page", "late", sizes("page", "1", "9"), 4), "ts": at(30, "2026-12-06")},
    ]
    put(tmp_path / "archive" / "events_20261205T110000.jsonl", events, '{"type": "llm_round", broken\n')
    put(tmp_path / "logs" / "tools.jsonl", calls)
    return tmp_path


def test_sections_count_join_and_name_what_is_unmatched(tmp_path: Path) -> None:
    result = memory_report.report(make_root(tmp_path), "2026-12-05", "2026-12-05")

    assert result["broken_lines"] == 1
    starts = result["starts"]
    assert (starts["starts"], starts["lowered"], starts["short"], starts["rooms"]) == (4, 1, 1, 2)
    assert (starts["median_need"], starts["median_window"], starts["median_headroom"]) == (925, 1000, 75)
    assert (starts["top_room"]["starts"], starts["other_rooms"]["starts"]) == (3, 1)
    assert starts["other_role_starts"] == {"nanny": 1}
    assert starts["holding"] == [{"kind": "old story", "starts": 4, "median_tokens": 92.5}]

    acts = result["long_term_acts"]
    assert [(g["kind"], g["role"], g["acts"], g["sized"], g["told_minus_own"]) for g in acts["by_kind_and_role"]] == [
        ("decision", "integrator", 1, 0, 0), ("page", "child", 1, 1, 20), ("page", "integrator", 3, 1, 900),
        ("page", "unknown", 1, 1, 20), ("telling", "consciousness", 1, 1, 100)]
    assert (acts["writing_works"], acts["median_compression"], acts["compressions"]) == (4, 3.0, 4)
    assert acts["unmatched"] == {"writer_role": 1, "failed_calls": 1, "repeated_receipts": 2}

    folds = result["folds"]
    assert (folds["folds"], folds["works"], folds["compact_context_calls"]) == (4, 2, 2)
    assert folds["other_statuses"] == {"no_op": 1}
    assert folds["selectors"] == {"keep_last_n": {"folds": 2, "median_number": 2, "numbers": 1}}
    assert folds["median_input_share_of_usable"] == 0.65
    assert (folds["median_tokens_freed"], folds["freed_measured"], folds["median_next_uncached_input"]) == (200, 3, 300)
    # neither window reaches past the neighbouring fold, and both stop at 20 calls
    assert folds["asked_again"]["after"] == {"again": 22, "named": 23, "calls": 24, "rate": 0.9565}
    assert folds["asked_again"]["before"] == {"again": 22, "named": 26, "calls": 28, "rate": 0.8462}
    assert folds["unmatched"] == {"input_share": 0, "next_request": 2, "compact_context_call": 2, "tool_calls": 1}


def test_output_prints_no_text_or_identity_and_writes_nothing(tmp_path: Path, capsys) -> None:
    root = make_root(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    assert memory_report.main(["--data", str(root)]) == 0
    text = capsys.readouterr().out
    assert memory_report.main(["--data", str(root), "--json"]) == 0
    both = text + capsys.readouterr().out

    assert not any(word in both for word in ("secret", "a.py", "kept/1", "p1\"", "ghost", "main"))
    assert "STARTS:" in text and "LONG TERM ACTS:" in text and "FOLDS:" in text
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_period_selects_archives_by_name_and_refuses_a_bad_one(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    for stamp in ("20261101T000000", "20261210T000000", "20261215T000000"):
        put(root / "archive" / f"events_{stamp}.jsonl", [])

    names = [p.name for p in memory_report.log_files(root, "2026-12-05", "2026-12-05")]
    assert names == ["events_20261205T110000.jsonl", "events_20261210T000000.jsonl", "tools.jsonl"]
    for bad in (["--since", "yesterday"], ["--since", "2026-12-06", "--until", "2026-12-05"]):
        with pytest.raises(SystemExit):
            memory_report.main(["--data", str(root), *bad])
