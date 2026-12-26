"""``devtools/memory_report.py`` over small synthetic logs: each section's counts, joins and what it leaves unknown."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from devtools import memory_report

DAY = "2026-12-05"


def at(minute: int, day: str = DAY) -> str:
    return f"{day}T10:{minute:02d}:00+00:00"


def view(task: str, role: str, room: int, minute: int, *, telling: int | None = None, chosen: str = "max", day: str = DAY,
         window: int | None = 1000) -> dict:
    """A start receipt: Max held (no ``telling``), Max lowered, a chosen Low, or Max on a route that named no window."""
    gate = {"window": 1000, "need": 900, "story": 300, "room": 200}
    if telling is not None:
        gate.update(need=5000, telling=telling, telling_need=telling + 600)
    lowered = telling is not None
    return {"ts": at(minute, day), "type": "context_memory_view", "task_id": task, "role": role, "room_id": room,
            "blocks": {"story_tokens": 60, "room_tokens": 40},
            "floor": {"mode": "low" if lowered else chosen, "mode_switch": {"from": "max", "to": "low"} if lowered else None,
                      "window_tokens": window, "holding": {"tokens": {"tellings": minute + 10}}},
            "max_room": gate if chosen == "max" and window else None}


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
        view("blind", "integrator", 9, 3, window=None),  # nothing was weighed: never a held Max
        view("helper", "nanny", 7, 3),
        view("main", "integrator", 7, 0, telling=5000, day="2026-12-06"),  # past --until
        model_call("main", 9, 900, 90, "acme@secret-account::m1"),
        model_call("main", 9, 77, 0, source="safety_check"),  # not the work's own call
        outcome("main", 11, "applied", 300),
        model_call("main", 12, 600, 100),
        outcome("main", 18, "no_op", 0),
        model_call("main", 19, 700, 800, "m2"),  # more cached than sent: unreadable, never a full hit
        model_call("idle", 9, 500, 0),
    ]
    calls = [
        call("main", 1, "read_file", {"path": "a.py"}),
        call("main", 2, "read_file", {"path": "b.py"}),
        call("main", 3, "memory_read", {"node_id": "kept"}),
        call("main", 4, "edit_text", {"path": "a.py"}),  # not a read
        call("main", 5, "compact_context", {"inspect": True}),
        call("main", 6, "compact_context", {"keep_last_n": 1}, is_error=True),
        call("main", 7, "compact_context", {"view_address": ["mode:max"]}),  # folds nothing
        call("main", 8, "compact_context", {"working_note": "a note alone"}),  # nor does this
        call("main", 10, "compact_context", {"keep_last_n": 2, "working_note": "secret words"}),
        call("main", 13, "read_file", {"path": "a.py", "start_line": 5}),  # the same source, another part
        call("main", 14, "read_file", {"path": "c.py"}),
        call("main", 15, "run_command", {"cmd": "ls"}),
        call("main", 16, "memory_read", {"node_id": "kept"}),  # exactly the same call
        call("main", 17, "compact_context", {"keep_unit_ids": [], "replace_note_ids": ["n1", "n2"], "working_note": "w"}),
        *[call("main", minute, "read_file", {"path": "a.py"}) for minute in range(20, 42)],  # 22, past the cap
        call("idle", 11, "compact_context", {"keep_last_n": 0, "working_note": "w"}),  # no later call, no outcome, no other tool
        call("main", 50, "chronicle_write", {"kind": "telling"}, result_preview="the widest receipt … cut in the log"),
        call("main", 51, "chronicle_write", {"kind": "page"}, is_error=True),
        call("guest", 42, "chronicle_write", {"kind": "page"}, result_preview=json.dumps({"effect": (
            "the page's own words: 9 tokens; its 4 rows' own words: 3,000 tokens … the log cut the id")}),
            tool_result_meta={"chronicle_record_id": "p1"}),
        call("guest", 43, "chronicle_write", {"kind": "page"}, result_preview=json.dumps({"effect": (
            "its 5 rows' own words: 80 tokens, 1 size not read"), "node_id": "p2", "ok": True})),
    ]
    offered = telling("o1", 20, 700, role="child", offer=True, text="secret words")
    chronicle = [[telling("t1", 50, 1000)], [offered, telling("o2", 21, 50, role="child", offer=True)],
                 [{**record("d1", "decision", 40), "text": "", "accepted": True, "target_id": "o1"}, telling("t2", 40, 200)],
                 [{**record("d2", "decision", 41), "accepted": False, "target_id": "t0"}],
                 [record("p1", "page", 42, "presence", metadata={"coverage_facts": {"rows": 4}})],
                 [record("p2", "page", 43, "light", covers={"rows": ["a", "b", "note:n"]}, metadata={"candidate": True})],
                 [record("part", "part", 44, covers={"member_ids": ["p1", "p2"]})],
                 [telling("late", 0, 9999, day="2026-12-06")]]
    put(tmp_path / "archive" / "events_20261205T110000.jsonl", events, '{"type": "llm_usage", broken\n')
    put(tmp_path / "logs" / "tools.jsonl", calls)
    put(tmp_path / "memory" / "chronicle" / "records.jsonl", [{"kind": "transaction", "records": records} for records in chronicle])
    return tmp_path


def test_a_day_line_follows_one_room_and_sections_name_what_is_unknown(tmp_path: Path) -> None:
    result = memory_report.report(make_root(tmp_path), DAY, DAY)

    assert result["broken_lines"] == 1
    assert result["days"] == {DAY: {
        "receipts": 6, "held_max": 1, "room_receipts": 3, "room_memory_whole": 500, "room_memory_told": 1000, "room_memory_sent": 100,
        "room_talk_since": None, "cached_share": round(190 / 2000, 4), "first_cached_share": round(90 / 1400, 4), "told_tokens": 4900, "told_unsized": 2,
        "fold_requests": 3}}

    starts = result["starts"]
    assert starts["all"]["modes"] == {"max to low": 3, "max": 1, "low": 1, "max, window unknown": 1}
    assert (starts["all"]["works"], starts["all"]["gate_measured"], starts["all"]["held_max"], starts["all"]["rooms"]) == (5, 4, 1, 2)
    assert (starts["consciousness"]["median_memory_whole"], starts["consciousness"]["median_memory_told"]) == (500, None)
    assert starts["presence"]["median_memory_told"] == 1000 and starts["delegated_receipts"] == {"nanny": 1}
    assert starts["holding"] == [{"kind": "tellings", "receipts": 3, "median_tokens": 11}]

    cache = result["cache"]
    assert cache["calls_without_readable_counts"] == 1
    assert [(m["model"], m["calls"], m["cached_share"], m["first_requests"]) for m in cache["by_model"]] == [("acme::m1", 3, 0.095, 2)]


def test_only_the_days_asked_for_get_a_line(tmp_path: Path) -> None:
    """An offer accepted on another day tells nothing here: that day has no line, not a line of zeros."""
    assert set(memory_report.report(make_root(tmp_path), "2026-12-06", "2026-12-06")["days"]) == {"2026-12-06"}


def test_a_view_of_an_unknown_window_does_not_say_what_holds_the_room(tmp_path: Path) -> None:
    result = memory_report.report(make_root(tmp_path), DAY, DAY, room="9")

    assert result["days"][DAY]["room_receipts"] == 3
    assert [row["receipts"] for row in result["starts"]["holding"]] == [2]  # nothing of the third was weighed or cut


def test_the_whole_and_the_told_memory_are_two_series(tmp_path: Path) -> None:
    """Memory that outgrows the window starts a second figure; the first goes on, so growth never reads as a fall."""
    put(tmp_path / "logs" / "events.jsonl", [view("a", "integrator", 1, 0), view("b", "integrator", 1, 1, telling=90, day="2026-12-06")])

    days = memory_report.report(tmp_path)["days"]

    assert [(row["room_memory_whole"], row["room_memory_told"], row["held_max"]) for row in days.values()] == [(500, None, 1), (500, 90, 0)]


def test_a_day_says_since_when_the_rooms_conversation_stands_whole(tmp_path: Path) -> None:
    """The middle of the day's starts: nothing whole, then a time, then all; a start that did not say it is no answer."""
    def start(minute: int, day: str, room: int = 1, **said) -> dict:
        row = view(f"w{minute}", "integrator", room, minute, day=day)
        return {**row, "floor": {**row["floor"], **said}}

    early, late = "2026-12-01 08:00Z", "2026-12-04 18:00Z"
    put(tmp_path / "logs" / "events.jsonl", [
        start(0, "2026-12-05", talk_since=late), start(1, "2026-12-05", talk_since=None), start(2, "2026-12-05", talk_since=early),
        start(3, "2026-12-05"), start(4, "2026-12-05", room=9, talk_since=""),  # one that said nothing, and another room
        start(0, "2026-12-06", talk_since=""), start(1, "2026-12-06", talk_since=""), start(2, "2026-12-06", talk_since=late),
        start(0, "2026-12-07", talk_since=None), start(0, "2026-12-08")])

    result = memory_report.report(tmp_path, "2026-12-05", "2026-12-08")

    assert result["period"] == {"since": "2026-12-05", "until": "2026-12-08", "room": "busiest"}
    assert [day["room_talk_since"] for day in result["days"].values()] == [late, "none", "all", None]
    assert f"room_talk_since {late}" in memory_report.render(result)


def test_a_chosen_low_prints_the_memory_as_sent_and_no_gate(tmp_path: Path) -> None:
    put(tmp_path / "logs" / "events.jsonl", [view("only", "integrator", 1, 0, chosen="low")])

    result = memory_report.report(tmp_path)

    day = result["days"][DAY]
    assert (day["room_memory_whole"], day["room_memory_told"], day["room_memory_sent"], day["held_max"]) == (None, None, 100, 0)
    assert day["told_tokens"] is None  # unread, never "nothing was told"
    assert result["starts"]["all"]["modes"] == {"low": 1} and result["starts"]["all"]["gate_measured"] == 0
    assert result["long_term"]["chronicle"] == "not found under --data"
    assert "room_memory_told -, room_memory_sent 100" in memory_report.render(result)


def test_tellings_are_sized_by_the_chronicle_and_offers_stand_apart(tmp_path: Path) -> None:
    long_term = memory_report.report(make_root(tmp_path), DAY, DAY)["long_term"]

    assert (long_term["told_tokens"], long_term["offers_accepted"], long_term["rejected_or_withdrawn"]) == (4900, 1, 1)
    assert long_term["refused_writes"] == 1
    rows = {(row["kind"], row["role"]): row for row in long_term["by_kind_and_role"]}
    own, offered = rows["telling", "root"], rows["telling offered", "child"]
    assert (own["acts"], own["told_tokens"], own["rows"], own["own_tokens"], own["median_compression"]) == (2, 1200, 6, 20, 60)
    assert (offered["acts"], offered["told_tokens"]) == (2, 750)
    assert rows["page", "presence"]["told_tokens"] == 3000 and rows["page", "presence"]["unsized"] == 0
    assert (rows["page", "light"]["rows"], rows["page", "light"]["told_tokens"], rows["page", "light"]["unsized"]) == (2, 0, 1)
    assert (rows["part", "root"]["rows"], rows["part", "root"]["records"]) == (0, 2)


def test_folds_are_requests_with_the_outcomes_these_logs_hold(tmp_path: Path) -> None:
    folds = memory_report.report(make_root(tmp_path), DAY, DAY)["folds"]

    assert (folds["requests"], folds["works"], folds["inspected"], folds["refused"], folds["folded_nothing"]) == (3, 2, 1, 1, 2)
    assert folds["selectors"] == [{"selector": "keep_last_n", "requests": 2, "median_number": 1.0},
                                  {"selector": "keep_unit_ids", "requests": 1, "median_number": 0},
                                  {"selector": "replace_note_ids", "requests": 1, "median_number": 2}]
    assert folds["outcomes"] == {"applied": 1, "no_op": 1, "not_in_these_logs": 1}
    assert folds["median_tokens_freed"] == 300
    assert folds["next_uncached_by_model"] == [{"model": "acme::m1", "requests": 1, "median": 500}]
    assert folds["next_call_missing"] == 1  # what follows the one that did not apply is no consequence of a fold
    assert folds["asked_again"]["after"]["calls"] == 0  # too early in their works to look equally far back


def test_an_outcome_after_the_next_model_call_is_another_folds(tmp_path: Path) -> None:
    """A fold is applied before the call that sees it: a checkpoint after that call says nothing of this one."""
    put(tmp_path / "logs" / "tools.jsonl", [call("w", 1, "compact_context", {"keep_last_n": 0, "working_note": "n"})])
    for minute, outcomes in ((2, {"applied": 1}), (4, {"not_in_these_logs": 1})):
        (tmp_path / "logs" / "events.jsonl").unlink(missing_ok=True)
        put(tmp_path / "logs" / "events.jsonl", [model_call("w", 3, 600, 100), outcome("w", minute, "applied", 300)])
        assert memory_report.report(tmp_path)["folds"]["outcomes"] == outcomes


def test_steady_reading_shows_no_difference_around_a_fold(tmp_path: Path) -> None:
    """Three calls of four name a source read four calls earlier, before the fold as after it: both sides look equally far
    back, so a fold that changed nothing shows nothing."""
    def reads(first: int, last: int, day: str) -> list:
        return [call("w", i % 60, "read_file", {"path": f"{i % 4}.py" if i % 4 else f"new{i}.py", "start_line": i % 8}) for i in range(first, last)]

    rows = [{**row, "ts": f"{DAY}T{10 + i // 60}:{i % 60:02d}:00+00:00"} for i, row in enumerate(reads(0, 120, DAY))]
    fold = {**call("w", 0, "compact_context", {"keep_last_n": 0, "working_note": "n"}), "ts": f"{DAY}T11:20:30+00:00"}
    early = {**fold, "ts": f"{DAY}T10:12:30+00:00"}  # its calls cannot look forty back: counted on neither side
    put(tmp_path / "logs" / "tools.jsonl", [*rows, fold, early])

    again = memory_report.report(tmp_path)["folds"]["asked_again"]

    assert again["before"] == again["after"] == {"calls": 20, "named": 20, "same_source": 15, "same_call": 15,
                                                 "source_share": 0.75, "call_share": 0.75}


def test_a_start_under_a_preparation_limit_was_weighed(tmp_path: Path) -> None:
    """Claude Code names no window but a limit: such a start was priced and cut, unlike one nothing was known about."""
    row = view("w", "integrator", 1, 0, window=None)
    limited = {**row, "floor": {**row["floor"], "preparation_limit_tokens": 1000}, "max_room": view("w", "integrator", 1, 0)["max_room"]}
    put(tmp_path / "logs" / "events.jsonl", [limited])

    result = memory_report.report(tmp_path)

    assert result["starts"]["all"]["modes"] == {"max": 1}
    assert (result["days"][DAY]["held_max"], result["days"][DAY]["room_memory_sent"]) == (1, 100)


def test_a_fold_past_the_period_still_bounds_the_one_inside(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    before = [{**call("main", 0, "run_command", {"cmd": "ls"}), "ts": f"{DAY}T09:{i:02d}:00+00:00"} for i in range(40)]
    put(root / "logs" / "tools.jsonl", [
        *before,
        {**call("main", 58, "compact_context", {"keep_last_n": 0, "working_note": "w"}), "ts": f"{DAY}T23:58:00+00:00"},
        {**call("main", 1, "read_file", {"path": "a.py"}), "ts": at(1, "2026-12-06")},
        {**call("main", 2, "compact_context", {"keep_last_n": 0, "working_note": "w"}), "ts": at(2, "2026-12-06")},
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
    assert named["period"]["room"] == "named" and named["days"][DAY]["room_receipts"] == 3  # the room asked for, not the busiest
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
