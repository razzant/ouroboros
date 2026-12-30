"""Focus-only turns at the Main send boundary, with a real task record and a scripted provider."""

import json

import pytest

from ouroboros import context_compaction
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.task_results import write_task_result
from tests._main_loop import call, main_loop  # noqa: F401


def _updates(turn, count):
    batch = call("update_focus", {"text": f"stage {turn}"}, f"focus-{turn}")
    if turn == 19:
        batch = call("call_tool", {"name": "update_focus", "arguments": {"text": "stage 19"}}, "wrapped")
    for index in range(1, count):
        batch["tool_calls"] += call("update_focus", {"text": f"stage {turn}.{index}"},
                                    f"focus-{turn}-{index}")["tool_calls"]
    return batch


@pytest.mark.parametrize("retained", [True, False])
def test_automatic_recovery(main_loop, monkeypatch, retained):
    from ouroboros.task_results import load_task_result

    if not retained:
        monkeypatch.setattr(context_compaction, "_persist_reclaim_checkpoint", lambda *a, **kw: None)
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "30")
    f = main_loop
    f.ctx.task_metadata = {"root_task_id": "authored-main", "delegation_role": "root"}
    write_task_result(f.ctx.drive_root, "authored-main", "running")
    mixed = call("read_file", {"path": "evidence.txt"}, "read")
    mixed["tool_calls"] += _updates(17, 1)["tool_calls"]

    prefix = [call("read_file", {"path": "evidence.txt"}, f"prior-{i}") for i in range(16)] if retained else []
    offset = len(prefix)

    def inspect(request):
        assert len(f.inputs) == offset + 6
        before = f.inputs[offset + 4]
        assert "Host focus recovery" not in str(before["messages"])
        assert request["tools"] == before["tools"]
        rows = request["messages"]
        ids = [c["id"] for row in rows for c in row.get("tool_calls", [])]
        assert ids == [row["tool_call_id"] for row in rows if row["role"] == "tool"]
        if retained:
            assert ids == [f"prior-{i}" for i in range(16)] + ["read", "focus-17"]
            notice = next(str(row.get("content") or "") for row in rows
                          if "[Host focus recovery]" in str(row.get("content") or ""))
            assert "R18-R21: 7 successful update_focus calls in 4 rounds" in notice
            assert '"stage 18"' in notice and '"stage 19"' in notice and '"stage 21.1"' in notice
            assert "All 7 calls returned ok (R21 results shown here)." in notice
            assert "unread" not in notice
            assert "Previous non-focus tool: read_file" in notice
            ref = load_task_result(f.ctx.drive_root, "authored-main")["focus_recovery"]["checkpoint_ref"]
            original = json.loads(read_actor_source_bytes(f.ctx.drive_root, "authored-main", ref))["messages"]
            assert len([r for r in original if r["role"] == "tool"]) == offset + 9
            assert original[-1]["tool_call_id"] == "focus-21-1"
            from ouroboros.working_checkpoint import read_working
            _, saved = read_working(f.ctx.drive_root, "authored-main", 1)
            assert "[Host focus recovery]" in str(saved["messages"])
            route = saved.get("route") or {}
            assert all(route.get(k) is None for k in ("active_model_override", "active_use_local_override", "active_role_override"))
        else:
            assert len(ids) == 9
        return _updates(22, 1)

    f.run([*prefix, mixed, *[_updates(n, count) for n, count in enumerate([2, 1, 2, 2], 18)],
           inspect, *[_updates(n, 1) for n in range(23, 27)], {"content": "done"}])
    assert len(f.inputs) == offset + 11
    assert str(f.inputs[offset + 9]["messages"]).count("[Host focus recovery]") == int(retained)
    assert "focus-22" in str(f.inputs[offset + 9]["messages"])
    assert not any(c["function"]["name"] == "compact_context"
                   for req in f.inputs for row in req["messages"] for c in row.get("tool_calls", []))
    record = load_task_result(f.ctx.drive_root, "authored-main")
    events_path = f.ctx.drive_root / "logs" / "events.jsonl"
    emitted = ([json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
               if events_path.exists() else [])
    if retained:
        assert any(ev.get("checkpoint_kind") == "focus_recovery" and ev.get("calls") == 7 for ev in emitted)
        breaks = [ev for ev in emitted if ev.get("checkpoint_kind") == "prompt_prefix_break"]
        assert breaks and any(ev.get("sanctioned_by") == "focus_recovery" for ev in breaks)
    else:
        assert "focus_recovery" not in record
        assert not any(ev.get("checkpoint_kind") == "focus_recovery" for ev in emitted)


def _history(counts=(1, 1, 1, 1), *, other="", failed=False):
    from ouroboros.context_budget import bound_host_row
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record

    rows = [{"role": "user", "content": "Check progress."}]
    for n, count in enumerate(counts, 18):
        batch = _updates(n, count)
        if n == 21 and other:
            batch["tool_calls"] += call(other, {}, "other")["tool_calls"]
        rows.extend([bound_host_row(CONTEXT_FACTS_NAME, f"round {n}"),
                     bound_host_row(CLOCK_ROW_NAME, f"time {n}"), batch])
        for item in batch["tool_calls"]:
            key = item["id"]
            error = failed and n == 21
            result = {"tool_call_id": key, "invocation_id": f"inv-{key}", "fn_name": "update_focus" if key == "wrapped" else item["function"]["name"],
                      "round_id": f"run:round:{n}"}
            record = make_tool_result_record(result, "result", facts={"status": "error" if error else "ok",
                                                                      "is_error": error})
            rows.append({"role": "tool", "tool_call_id": key, "content": "result", TOOL_RESULT_RECORD_KEY: record})
    return rows


def _fact(rows, execution="run", next_round=22):
    from ouroboros.focus_recovery import focus_streak
    from ouroboros.tools.compact_context import foldable_tool_units

    return focus_streak(rows, foldable_tool_units(rows), execution, next_round)


def test_round_identity_and_reentry():
    rows = _history()
    first = _fact(rows)
    assert first == 4
    assert _fact(rows) == first
    assert not _fact(rows, execution="other")
    assert not _fact(rows, next_round=23)
    assert not _fact(_history((1, 12, 1)), next_round=21)
    assert not _fact(_history(other="sleep"))
    assert not _fact(_history(other="read_file"))
    assert not _fact(_history(failed=True))


def test_arrivals_and_unverified_results_break_the_run():
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY

    for role in ("assistant", "user", "tool"):
        rows = _history()
        rows.insert(-3, {"role": role, "content": "New result"})
        assert not _fact(rows)
    rows = _history()
    rows[-3]["content"] = "clock changed"
    assert not _fact(rows)
    rows = _history()
    rows[-1][TOOL_RESULT_RECORD_KEY]["invocation"]["invocation_id"] = "inv-wrapped"
    assert not _fact(rows)
    rows = _history()
    rows[-1]["content"] = "changed"
    assert not _fact(rows)
    del rows[-1][TOOL_RESULT_RECORD_KEY]
    assert not _fact(rows)


def test_task_bound_reentry_and_guards(main_loop, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    from ouroboros import artifacts, loop_nudges
    from ouroboros.context_budget import bound_host_row
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.focus import normalize_focus
    from ouroboros.focus_recovery import recover_focus
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from ouroboros.task_results import load_task_result
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record

    slot = main_loop.ctx
    root = slot.drive_root
    slot.task_metadata = {"root_task_id": "authored-main", "delegation_role": "root"}
    for task in ("authored-main", "other"):
        write_task_result(root, task, "running", focus=normalize_focus("stage 21", task_id=task))
    rows = _history()
    ctx = SimpleNamespace(round_idx=22, messages=deepcopy(rows), tools=main_loop.registry,
                          task_id="authored-main", accumulated_usage={"execution_id": "run"}, context_fit_plan=None)
    for name, value in [("_running_children", ["child"]), ("_open_delegated_runs", 1)]:
        with monkeypatch.context() as patch:
            patch.setattr(loop_nudges, name, lambda *args: value)
            recover_focus(ctx)
            assert ctx.messages == rows
    mixed_wait = deepcopy(rows)
    mixed_call = call("sleep", {}, "wait-sleep")
    mixed_call["tool_calls"] += call("read_file", {"path": "evidence.txt"}, "after-wait")["tool_calls"]
    mixed_wait[1:1] = [
        mixed_call,
        {"role": "tool", "tool_call_id": "wait-sleep", "content": "slept",
         TOOL_RESULT_RECORD_KEY: make_tool_result_record(
             {"tool_call_id": "wait-sleep", "invocation_id": "inv-sleep", "fn_name": "sleep", "round_id": "run:round:17"},
             "slept", facts={"status": "ok", "is_error": False})},
        {"role": "tool", "tool_call_id": "after-wait", "content": "data",
         TOOL_RESULT_RECORD_KEY: make_tool_result_record(
             {"tool_call_id": "after-wait", "invocation_id": "inv-after-wait", "fn_name": "read_file", "round_id": "run:round:17"},
             "data", facts={"status": "ok", "is_error": False})},
    ]
    ctx.messages = deepcopy(mixed_wait)
    recover_focus(ctx)
    assert ctx.messages == mixed_wait
    assert "focus_recovery" not in load_task_result(root, "authored-main")
    for wait_tool in ("await_messages", "delegate_wait"):
        wait_rows = deepcopy(rows)
        wait_call = call(wait_tool, {}, f"wait-{wait_tool}")
        wait_rec = make_tool_result_record(
            {"tool_call_id": f"wait-{wait_tool}", "invocation_id": f"inv-{wait_tool}",
             "fn_name": wait_tool, "round_id": "run:round:17"}, "waited",
            facts={"status": "ok", "is_error": False})
        wait_rows[1:1] = [wait_call, {"role": "tool", "tool_call_id": f"wait-{wait_tool}",
                                      "content": "waited", TOOL_RESULT_RECORD_KEY: wait_rec}]
        ctx.messages = deepcopy(wait_rows)
        recover_focus(ctx)
        assert ctx.messages == wait_rows
        assert "focus_recovery" not in load_task_result(root, "authored-main")
    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "read_actor_source_bytes", lambda *args: b'{"messages":[]}')
        ctx.messages = deepcopy(rows)
        recover_focus(ctx)
        assert ctx.messages == rows
    ctx.defer_resource_wait = True
    recover_focus(ctx)
    assert ctx.messages == rows
    ctx.defer_resource_wait = None
    arrival_rows = [*deepcopy(rows), {"role": "user", "content": "Owner update"}]
    ctx.messages = deepcopy(arrival_rows)
    recover_focus(ctx)
    assert ctx.messages == arrival_rows
    trailing_rows = [*deepcopy(rows),
                     bound_host_row(CONTEXT_FACTS_NAME, "facts 21"),
                     bound_host_row(CLOCK_ROW_NAME, "clock 21")]
    ctx.messages = deepcopy(trailing_rows)
    recover_focus(ctx)
    assert "4 successful update_focus" in str(ctx.messages)
    assert "focus_recovery" not in load_task_result(root, "other")
    ctx.messages = deepcopy(rows)
    recover_focus(ctx)
    assert ctx.messages == rows
    rows[-2]["content"] = "Message for the owner"
    assert not _fact(rows)
    from ouroboros.context_budget import FACTS_DELTA_KEY, facts_delta_baseline
    fact_row = bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] mode max")
    fact_row[FACTS_DELTA_KEY] = {"mode": "mode max", "over_target_active": True, "over_target_cue_shown": "cue"}
    assert facts_delta_baseline([fact_row]) == ({"mode": "mode max"}, True, "cue")
    assert facts_delta_baseline([fact_row, bound_host_row("focus_recovery", "[Host focus recovery]")]) == ({}, False, "")


def test_middle_focus_dedup_and_nonstandard_ok(main_loop, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "30")
    f = main_loop
    f.ctx.task_metadata = {"root_task_id": "authored-main", "delegation_role": "root"}
    write_task_result(f.ctx.drive_root, "authored-main", "running")
    mixed = call("read_file", {"path": "evidence.txt"}, "read")
    mixed["tool_calls"] += call("update_focus", {"text": "init"}, "focus-17")["tool_calls"]
    prefix = [call("read_file", {"path": "evidence.txt"}, f"prior-{i}") for i in range(16)]
    r18 = call("update_focus", {"text": "waiting for build"}, "focus-18")
    r19 = call("update_focus", {"text": "waiting for build"}, "focus-19")
    r20 = call("update_focus", {"text": "stopped build"}, "focus-20")
    r21 = call("update_focus", {"text": "waiting for build", "work_name": "ignored-name"}, "focus-21")
    seen_notice = {}

    def inspect(request):
        notice = next(str(row.get("content") or "") for row in request["messages"]
                      if "[Host focus recovery]" in str(row.get("content") or ""))
        seen_notice["text"] = notice
        return {"content": "done"}

    f.run([*prefix, mixed, r18, r19, r20, r21, inspect])
    notice = seen_notice["text"]
    assert '- R18-R19 (2x): "waiting for build"' in notice
    assert '- R20: "stopped build"' in notice
    assert '- R21: "waiting for build"' in notice
    assert "All 4 calls returned ok (R21 results shown here). Non-standard ok results (data):" in notice
    assert "- R21:" in notice and "work_name ignored" in notice
    assert "unread" not in notice
