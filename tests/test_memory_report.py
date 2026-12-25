"""``devtools/memory_report.py`` over small synthetic logs: each section's counts, joins and what it leaves unknown."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from devtools import memory_report

DAY = "2026-12-05"


def at(minute: int, day: str = DAY) -> str:
    return f"{day}T10:{minute:02d}:00+00:00"


def view(task: str, role: str, room: int, minute: int, *, telling: int | None = None, chosen: str = "max", day: str = DAY) -> dict:
    """A start receipt: Max held (no ``telling``), Max lowered, or a chosen Low, where no gate was measured."""
    gate = {"window": 1000, "need": 900, "story": 300, "room": 200}
    if telling is not None:
        gate.update(need=5000, telling=telling, telling_need=telling + 600)
    lowered = telling is not None
    return {"ts": at(minute, day), "type": "context_memory_view", "task_id": task, "role": role, "room_id": room,
            "blocks": {"story_tokens": 60, "room_tokens": 40},
            "floor": {"mode": "low" if lowered else chosen, "mode_switch": {"from": "max", "to": "low"} if lowered else None},
            "max_room": gate if chosen == "max" else None}


def model_call(task: str, minute: int, prompt: int, cached: int, model: str = "acme::m1", source: str = "loop") -> dict:
    return {"ts": at(minute), "type": "llm_usage", "source": source, "task_id": task, "model": model,
            "prompt_tokens": prompt, "cached_tokens": cached}


def outcome(task: str, minute: int, status: str, freed: int | None) -> dict:
    return {"ts": at(minute), "type": "task_checkpoint", "checkpoint_kind": "context_view", "task_id": task,
            "status": status, "reclaimed_tokens": freed}


def call(task: str, minute: int, tool: str, args: dict, **more) -> dict:
    return {"ts": at(minute), "type": "tool_call", "tool": tool, "task_id": task, "args": args, **more}


def record(ident: str, kind: str, minute: int, role: str = "root", day: str = DAY, **more) -> dict:
    return {"id": ident, "kind": kind, "ts": at(minute, day), "text": more.pop("text", "x" * 38),
            "author": {"kind": "mind", "focus": {"role": role}}, **more}


def telling(ident: str, minute: int, over: int, **more) -> dict:
    facts = {"over_tokens": over, "unsized": 0, "by_author": {"human": 1, "ouroboros": 2}}
    return record(ident, "telling", minute, metadata={"coverage_facts": facts, **({"candidate": True} if more.pop("offer", False) else {})}, **more)


def put(path: Path, rows: list, extra: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + extra, encoding="utf-8")


def make_root(tmp_path: Path) -> Path:
    events = [
        view("main", "integrator", 7, 0, telling=1200),
        view("main", "integrator", 7, 1, telling=800),
        view("guest", "presence", 7, 2, telling=1000),  # a person's room: Presence integrates too
        view("wake", "consciousness", 9, 2),  # Max held: its whole memory was weighed
        view("other", "integrator", 9, 3, chosen="low"),  # no gate was measured
        view("helper", "nanny", 7, 3),
        view("main", "integrator", 7, 0, telling=5000, day="2026-12-06"),  # past --until
        model_call("main", 9, 900, 90, "acme@secret-account::m1"),
        model_call("main", 9, 77, 0, source="safety_check"),  # not the work's own call
        outcome("main", 11, "applied", 300),
        model_call("main", 12, 600, 100),
        outcome("main", 18, "no_op", 0),
        model_call("main", 19, 700, 800, "m2"),  # a provider's count above the input is the whole input
        model_call("idle", 9, 500, 0),
    ]
    calls = [
        call("main", 1, "read_file", {"path": "a.py"}),
        call("main", 2, "read_file", {"path": "b.py"}),
        call("main", 3, "memory_read", {"node_id": "kept"}),
        call("main", 4, "edit_text", {"path": "a.py"}),  # not a read
        call("main", 5, "compact_context", {"inspect": True}),
        call("main", 6, "compact_context", {"keep_last_n": 1}, is_error=True),
        call("main", 10, "compact_context", {"keep_last_n": 2, "working_note": "secret words"}),
        call("main", 13, "read_file", {"path": "a.py", "start_line": 5}),  # the same source, another part
        call("main", 14, "read_file", {"path": "c.py"}),
        call("main", 15, "run_command", {"cmd": "ls"}),
        call("main", 16, "memory_read", {"node_id": "kept"}),  # exactly the same call
        call("main", 17, "compact_context", {"keep_unit_ids": [], "replace_note_ids": ["n1", "n2"]}),
        *[call("main", minute, "read_file", {"path": "a.py"}) for minute in range(20, 42)],  # 22, past the cap
        call("idle", 11, "compact_context", {"keep_last_n": 0}),  # no later call, no outcome, no other tool
        call("main", 50, "chronicle_write", {"kind": "telling"}, result_preview="the widest receipt … cut in the log"),
        call("main", 51, "chronicle_write", {"kind": "page"}, is_error=True),
    ]
    offered = telling("o1", 20, 700, role="child", offer=True, text="secret words")
    chronicle = [[telling("t1", 50, 1000)], [offered, telling("o2", 21, 50, role="child", offer=True)],
                 [{**record("d1", "decision", 40), "text": "", "accepted": True, "target_id": "o1"}, telling("t2", 40, 200)],
                 [{**record("d2", "decision", 41), "accepted": False, "target_id": "t0"}],
                 [record("p1", "page", 42, "presence", metadata={"coverage_facts": {"rows": 4}})],
                 [telling("late", 0, 9999, day="2026-12-06")]]
    put(tmp_path / "archive" / "events_20261205T110000.jsonl", events, '{"type": "llm_usage", broken\n')
    put(tmp_path / "logs" / "tools.jsonl", calls)
    put(tmp_path / "memory" / "chronicle" / "records.jsonl", [{"kind": "transaction", "records": records} for records in chronicle])
    return tmp_path


def test_a_day_line_follows_one_room_and_sections_name_what_is_unknown(tmp_path: Path) -> None:
    result = memory_report.report(make_root(tmp_path), DAY, DAY)

    assert result["broken_lines"] == 1
    assert result["days"] == {DAY: {
        "receipts": 5, "in_max": 1, "room_receipts": 3, "room_memory": 1000, "room_memory_sent": 100,
        "cached_share": round(890 / 2700, 4), "first_cached_share": round(90 / 1400, 4), "told_tokens": 1900, "fold_requests": 3}}

    starts = result["starts"]
    assert starts["all"]["modes"] == {"max to low": 3, "max": 1, "low": 1}
    assert (starts["all"]["works"], starts["all"]["gate_measured"], starts["all"]["short"], starts["all"]["rooms"]) == (4, 4, 3, 2)
    assert (starts["presence"]["median_memory"], starts["consciousness"]["median_memory"]) == (1000, 500)
    assert (starts["other_rooms"]["receipts"], starts["delegated_receipts"]) == (2, {"nanny": 1})

    cache = result["cache"]
    assert [(m["model"], m["calls"], m["cached_share"], m["first_requests"]) for m in cache["by_model"]] == [
        ("acme::m1", 3, 0.095, 2), ("m2", 1, 1.0, 0)]


def test_a_chosen_low_prints_the_memory_as_sent_and_no_gate(tmp_path: Path) -> None:
    put(tmp_path / "logs" / "events.jsonl", [view("only", "integrator", 1, 0, chosen="low")])

    result = memory_report.report(tmp_path)

    assert result["days"][DAY]["room_memory"] is None and result["days"][DAY]["room_memory_sent"] == 100
    assert result["starts"]["all"]["modes"] == {"low": 1} and result["starts"]["all"]["gate_measured"] == 0
    assert result["long_term"]["chronicle"] == "not found under --data"
    assert "room_memory -, room_memory_sent 100" in memory_report.render(result)


def test_tellings_are_sized_by_the_chronicle_and_offers_stand_apart(tmp_path: Path) -> None:
    long_term = memory_report.report(make_root(tmp_path), DAY, DAY)["long_term"]

    assert (long_term["told_tokens"], long_term["offers_accepted"], long_term["rejected_or_withdrawn"]) == (1900, 1, 1)
    assert long_term["refused_writes"] == 1
    rows = {(row["kind"], row["role"]): row for row in long_term["by_kind_and_role"]}
    assert (rows["telling", "root"]["acts"], rows["telling", "root"]["told_tokens"], rows["telling", "root"]["rows"]) == (2, 1200, 6)
    assert (rows["telling offered", "child"]["acts"], rows["telling offered", "child"]["told_tokens"]) == (2, 750)
    assert rows["telling", "root"]["own_tokens"] == 20 and rows["telling", "root"]["median_compression"] == 60
    assert rows["page", "presence"] == {"kind": "page", "role": "presence", "acts": 1, "rows": 4, "own_tokens": 10}


def test_folds_are_requests_with_the_outcomes_these_logs_hold(tmp_path: Path) -> None:
    folds = memory_report.report(make_root(tmp_path), DAY, DAY)["folds"]

    assert (folds["requests"], folds["works"], folds["inspected"], folds["refused"]) == (3, 2, 1, 1)
    assert folds["selectors"] == [{"selector": "keep_last_n", "requests": 2, "median_number": 1.0},
                                  {"selector": "keep_unit_ids", "requests": 1, "median_number": 0},
                                  {"selector": "replace_note_ids", "requests": 1, "median_number": 2}]
    assert folds["outcomes"] == {"applied": 1, "no_op": 1, "outcome_not_in_these_logs": 1}
    assert folds["median_tokens_freed"] == 300
    assert folds["next_uncached_by_model"] == [{"model": "acme::m1", "requests": 1, "median": 500},
                                               {"model": "m2", "requests": 1, "median": 0}]
    assert folds["next_call_missing"] == 1
    # neither window reaches past the neighbouring fold, and both stop at 20 calls
    after, before = folds["asked_again"]["after"], folds["asked_again"]["before"]
    assert (after["calls"], after["named"], after["same_source"], after["same_call"]) == (24, 23, 22, 21)
    assert (before["calls"], before["named"], before["same_source"], before["same_call"]) == (8, 6, 2, 1)


def test_a_fold_past_the_period_still_bounds_the_one_inside(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    put(root / "logs" / "tools.jsonl", [
        {**call("main", 58, "compact_context", {"keep_last_n": 0}), "ts": f"{DAY}T23:58:00+00:00"},
        {**call("main", 1, "read_file", {"path": "a.py"}), "ts": at(1, "2026-12-06")},
        {**call("main", 2, "compact_context", {"keep_last_n": 0}), "ts": at(2, "2026-12-06")},
        {**call("main", 3, "read_file", {"path": "a.py"}), "ts": at(3, "2026-12-06")}])

    folds = memory_report.report(root, DAY, DAY)["folds"]

    assert folds["requests"] == 1 and folds["asked_again"]["after"]["calls"] == 1


def test_output_prints_no_text_or_identity_and_writes_nothing(tmp_path: Path, capsys) -> None:
    root = make_root(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    assert memory_report.main(["--data", str(root)]) == 0
    text = capsys.readouterr().out
    assert memory_report.main(["--data", str(root), "--room", "9", "--json"]) == 0
    named = json.loads(capsys.readouterr().out)

    assert not any(word in text + json.dumps(named) for word in ("secret", "a.py", "kept", "t1\"", "idle", "main"))
    assert all(title in text for title in ("DAYS:", "STARTS:", "CACHE:", "LONG TERM:", "FOLDS:"))
    assert named["period"]["room"] == "named" and named["days"][DAY]["room_receipts"] == 2  # the room asked for, not the busiest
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
