"""A timed-out call's later settlement reaches the next authorized turn (#1376, owner decision A).

One slow handler (its sentinel sits after 2000 characters) times out at a scaled 1 s and settles
later, exactly once, through the real dispatcher. The next assembled model request of the same
running task, of its Resume from the saved working state and of a Continue successor carries one
exact locator; the standard ``get_task_result`` reads the complete result; another task, attempt,
invocation, digest, a reused provider call id and an unbound manifest are refused or kept apart;
arrival changes no status and schedules nothing; the source survives its child drive's disposal.
Every settled call reaches one request; an unreadable record neither ends the round nor counts as
absent; a handler's own timely TOOL_TIMEOUT is never watched. A forced wrap-up is such a request
too, priced with its locator; a rail that sends nothing leaves the locator for the next one.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

import ouroboros.loop_tool_execution as lte
from ouroboros import loop
from ouroboros.late_tool_results import late_hint, record_call_id
from ouroboros.observability import call_manifest_path
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tool_call_log import worker_phrase
from ouroboros.tools.registry import ToolEntry
from tests.test_configured_session_restore import InputReached

SENTINEL = "SENTINEL_AFTER_2000"
BODY = "A" * 2100 + SENTINEL + "Z" * 40
TASK = "late-task"


class Slow:
    """A slow handler held until released; it counts its executions."""

    def __init__(self, guard=20.0):
        self.release, self.calls, self.guard = threading.Event(), 0, guard

    def __call__(self, ctx, **_kwargs):
        self.calls += 1
        assert self.release.wait(self.guard), "the fixture never released the slow handler"
        return BODY


def _entry(name, handler):
    return ToolEntry(name, {"name": name, "description": "fixture",
                            "parameters": {"type": "object", "properties": {}, "required": []}},
                     handler, timeout_sec=1, safety_policy="skip")


def _fast(name, handler):
    """A fast fixture with a window no load reaches: a call past its window would be a real late result."""
    return replace(_entry(name, handler), timeout_sec=60)


def _tools(registry, monkeypatch, slow):
    """The saved tool timeout and the slow entry's window are scaled to one second."""
    for module in ("ouroboros.loop_tool_execution", "ouroboros.tools.shell_process"):
        monkeypatch.setattr(f"{module}.load_settings", lambda: {"OUROBOROS_TOOL_TIMEOUT_SEC": 1})
    monkeypatch.delenv("OUROBOROS_TOOL_TIMEOUT_SEC", raising=False)
    registry.register(_entry("slow_probe", slow))
    registry.register(_fast("fast_probe", lambda ctx, **_: "FAST_RESULT"))
    return registry


def _rows(logs):
    path = logs / "tools.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _settled(logs, tool="slow_probe", timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = [row for row in _rows(logs) if row["type"] == "tool_call" and row["tool"] == tool]
        if rows:
            return rows[-1]
        time.sleep(0.05)
    raise AssertionError(f"{tool} never settled")


def _read(ctx, task_id, ref, **ranges):
    from ouroboros.tools.control_task_results import _get_task_result

    return _get_task_result(ctx, task_id=task_id, call_id=ref["call_id"], manifest_sha256=ref["sha256"], **ranges)


def _late_text(ctx, task_id, ref):
    """The complete late source through the standard reader: length first, then the exact text."""
    meta = json.loads(_read(ctx, task_id, ref))["call_source"]
    text = json.loads(_read(ctx, task_id, ref, source_start_char=0,
                            source_end_char=meta["complete_chars"]))["call_source"]["text"]
    return json.loads(text)["result"]


def _call(name, call_id="call-late"):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}]}


def _loop_registry(tmp_path, monkeypatch, task_id=TASK, attempt=1, slow=None):
    from tests.test_working_checkpoint import _registry

    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", lambda *a, **k: pytest.fail("no provider call"))
    if load_task_result(tmp_path, task_id) is None:
        write_task_result(tmp_path, task_id, "running")
    return _tools(_registry(tmp_path, monkeypatch, task_id, attempt), monkeypatch, slow or Slow())


def _run(tmp_path, registry, task_id, dispatch, monkeypatch):
    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    with pytest.raises(InputReached):
        loop.run_llm_loop(messages=[{"role": "user", "content": "go"}], tools=registry,
                          llm=SimpleNamespace(default_model=lambda: "fixture-model"), drive_logs=tmp_path / "logs",
                          emit_progress=lambda *_a, **_k: None, incoming_messages=queue.Queue(), task_id=task_id,
                          drive_root=tmp_path)


def _locators(messages):
    return [str(row.get("content") or "") for row in messages if "[LATE_TOOL_RESULT]" in str(row.get("content") or "")]


def _handled(registry, logs, *calls):
    """``(tool, provider id)`` calls through the loop's real tool handling; returns their trace."""
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls

    message = {"role": "assistant", "content": "", "tool_calls": [
        _call(name, call_id)["tool_calls"][0] for name, call_id in calls]}
    trace = {"tool_calls": []}
    handle_tool_calls(message["tool_calls"], registry, logs, TASK, StatefulToolExecutor(),
                      [{"role": "user", "content": "go"}, message], trace, lambda *_a, **_k: None)
    return trace


def _round(registry, trace, logs):
    """The late-result notes the loop's own per-round seam adds to the next request."""
    from ouroboros.loop_nudges import _inject_round_checkpoints

    messages = [{"role": "user", "content": "go"}]
    _inject_round_checkpoints(round_idx=2, messages=messages, accumulated_usage={}, tools=registry,
                              event_queue=None, task_id=TASK, drive_logs=logs, llm_trace=trace)
    return _locators(messages)


@pytest.mark.parametrize("settle_first", [False, True], ids=["settles-after-the-timeout-record",
                                                              "settles-before-the-timeout-record"])
def test_the_next_round_of_the_running_task_carries_one_exact_locator(tmp_path, monkeypatch, settle_first):
    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs, rounds = tmp_path / "logs", []
    if settle_first:  # the worker settles before the wait-end is even recorded
        real = lte._make_timeout_result

        def timeout_after_settlement(*args, **kwargs):
            slow.release.set()
            # The wait end snapshots the worker's own completion (``_worker_done``).
            kwargs["invocation"]["_worker_future"].result(timeout=15)
            return real(*args, **kwargs)

        monkeypatch.setattr(lte, "_make_timeout_result", timeout_after_settlement)

    def dispatch(call, *_args, **_kwargs):
        rounds.append([dict(row) for row in call.messages])
        if len(rounds) == 1:
            return _call("slow_probe"), 0.0
        if len(rounds) == 2:
            assert bool(_locators(call.messages)) is settle_first
            slow.release.set()
            _settled(logs)
            return _call("fast_probe"), 0.0  # a later call reusing the provider's id
        if len(rounds) == 3:
            return _call("fast_probe", "call-next"), 0.0
        raise InputReached

    _run(tmp_path, registry, TASK, dispatch, monkeypatch)
    settled = _settled(logs)
    ref = settled["result_ref"]
    seen = rounds[1] if settle_first else rounds[2]
    (note,) = _locators(seen)
    assert f"call_id={ref['call_id']!r}" in note and f"manifest_sha256={ref['sha256']!r}" in note
    assert f"task_id={TASK!r}" in note and "provider call call-late" in note and "slow_probe" in note
    assert "afterwards" not in note, "the note claims no settlement order"
    assert all(len(_locators(messages)) == 1 for messages in rounds[rounds.index(seen):]), "announced once"
    assert slow.calls == 1, "the handler ran once; nothing re-ran it"
    same_id = [row["content"] for row in rounds[-1] if row.get("role") == "tool" and row.get("tool_call_id") == "call-late"]
    assert len(same_id) == 2 and "TOOL_TIMEOUT" in same_id[0], "the recorded timeout is never rewritten"
    assert "FAST_RESULT" in same_id[1] and SENTINEL not in same_id[1], "the reused id keeps its own result"
    # What the model read at the wait end: what was seen then, and the later address only as a possibility.
    assert (hint := late_hint(None, settled)) and same_id[0].endswith(hint)
    assert (worker_phrase({"worker_at": "settled as its wait ended"}) in same_id[0]) is settle_first, "what was seen"
    timeout_rows = [row for row in _rows(logs) if row["type"] == "tool_call_timeout"]
    assert [row["invocation_id"] for row in timeout_rows] == [settled["invocation_id"]]
    assert _late_text(registry._ctx, TASK, ref) == BODY and BODY.index(SENTINEL) > 2000


@pytest.mark.parametrize("why", ["unsaved-wait-end-record", "live-call-round"])
def test_the_wait_end_names_no_late_address_where_no_turn_can_get_one(tmp_path, monkeypatch, why):
    """Without a saved wait-end record nothing pairs a later result (it is never watched, so no round announces it,
    even if the result is saved); a live call's tool round runs no per-round delivery. Neither wait end names a later
    address, and the answer, the trace and the wait-end row still say one same thing."""
    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs = tmp_path / "logs"
    if why == "unsaved-wait-end-record":
        real = lte.persist_call

        def refuse_the_wait_end(*args, **kwargs):
            if kwargs.get("call_type") == "tool_timeout":
                raise OSError("disk full")
            return real(*args, **kwargs)

        monkeypatch.setattr(lte, "persist_call", refuse_the_wait_end)
    else:
        registry._ctx._live_tool_step = f"{TASK}:call-tools:1"  # as ``live_tool_lane`` marks its rounds
    trace = _handled(registry, logs, ("slow_probe", "call-late"))
    slow.release.set()  # the wait has ended: the worker settles before any assertion could strand it
    _settled(logs)
    [entry], [waited] = trace["tool_calls"], [row for row in _rows(logs) if row["type"] == "tool_call_timeout"]
    from ouroboros.post_task_synthesis import task_tool_metrics
    assert task_tool_metrics(trace)["wait_ended_invocation_ids"] == [waited["invocation_id"]]
    assert (hint := late_hint(None, waited)) and hint not in entry["result"], "no later address named"
    assert entry["result"] == waited["result_preview"] and "TOOL_TIMEOUT" in entry["result"]
    if why == "unsaved-wait-end-record":
        assert "late_watch" not in entry and _round(registry, trace, logs) == [], "and none can follow"
        # The wait end is one answer everywhere: typed text, the text the model reads
        # and the persisted row agree, and no row names a result address.
        direct = lte._make_timeout_result(
            "slow_probe", "call-x", False,
            {"id": "call-x", "type": "function", "function": {"name": "slow_probe", "arguments": "{}"}},
            logs, 1, task_id=TASK, tools=registry,
            invocation={"invocation_id": "b" * 32, "task_attempt": 1})
        logged = [row for row in _rows(logs) if row["type"] == "tool_call_timeout"][-1]
        assert direct["tool_result"].text == direct["result"] == logged["result_preview"]
        assert hint not in direct["result"] and direct["result_meta"]["status"] == "timeout"
        assert waited["result_ref"] is None and logged["result_ref"] is None


@pytest.mark.parametrize("arguments, readable", [
    ("{}", True), ("", True), ({}, True), ('{"a": 1}', True),
    ('"text"', False), ('[["a", 1]]', False), ('{"a": 1, "a": 2}', False),
    ("not-json", False), ("  ", False), ({"a": 1}, False),
])
def test_a_wait_end_names_a_later_result_only_where_a_reader_can_get_one(tmp_path, arguments, readable):
    """Only calls whose arguments dispatch accepts can yield a later result address.
    An object with unique keys and both empty argument forms are valid. A JSON scalar,
    a list of pairs or a repeated key leads to a separate argument error instead."""
    from types import SimpleNamespace

    result = lte._make_timeout_result(
        "probe", "call-x", False,
        {"id": "call-x", "type": "function", "function": {"name": "probe", "arguments": arguments}},
        tmp_path / "logs", 1, task_id="late-task", tools=SimpleNamespace(_ctx=None),
        invocation={"invocation_id": "a" * 32, "task_attempt": 1})
    hint = late_hint(None, {"invocation_id": "a" * 32})
    assert hint
    assert (hint in result["result"]) is readable, result["result"]
    assert result["result"] == result["tool_result"].text and "TOOL_TIMEOUT" in result["result"]
    if isinstance(arguments, dict):  # only an empty raw mapping is accepted
        assert result["args_for_log"] == {} and result["result"].startswith("⚠️ TOOL_TIMEOUT (probe)")


def test_the_reader_admits_only_the_bound_late_settlement(tmp_path, monkeypatch):
    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs = tmp_path / "logs"
    outer = lte._get_tool_timeout(registry, "slow_probe", {})
    result = lte._execute_with_timeout(registry, _call("slow_probe")["tool_calls"][0], logs, outer, task_id=TASK)
    assert result["tool_result"].code == "TOOL_TIMEOUT" and outer == 1
    fast = lte._execute_with_timeout(registry, _call("fast_probe", "call-late")["tool_calls"][0], logs,
                                     lte._get_tool_timeout(registry, "fast_probe", {}), task_id=TASK)
    assert fast["result"] == "FAST_RESULT"
    slow.release.set()
    ref = _settled(logs)["result_ref"]
    ctx = registry._ctx
    assert _late_text(ctx, TASK, ref) == BODY

    write_task_result(tmp_path, "other-task", "running")
    refusals = {
        "other task": _read(ctx, "other-task", ref),
        "other digest": _read(ctx, TASK, {**ref, "sha256": "0" * 64}),
        "other invocation (a call that never timed out)": _read(ctx, TASK, _settled(logs, "fast_probe")["result_ref"]),
    }
    path = call_manifest_path(tmp_path, TASK, ref["call_id"])
    original = path.read_bytes()
    for label, change in (("other attempt", {"task_attempt": 7}), ("unbound (no invocation id)", {"invocation_id": None})):
        forged = {**json.loads(original), **change}
        path.write_text(json.dumps(forged), encoding="utf-8")
        refusals[label] = _read(ctx, TASK, {**ref, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    path.write_bytes(original)
    refused = ("call identity is neither published by this task result "
               "nor the later settlement of one of its timed-out calls")
    assert {label: text for label, text in refusals.items() if text != refused} == {}, refusals
    assert _late_text(ctx, TASK, ref) == BODY, "the genuine pair still reads after the forgeries"
    assert slow.calls == 1


def test_resume_from_the_saved_working_state_announces_a_result_that_settled_while_down(tmp_path, monkeypatch):
    from ouroboros import working_checkpoint as wc

    slow = Slow()
    first = _loop_registry(tmp_path, monkeypatch, slow=slow)

    def attempt_one(call, *_args, **_kwargs):
        if not any(row.get("role") == "tool" for row in call.messages):
            return _call("slow_probe"), 0.0
        assert not _locators(call.messages)
        raise InputReached  # the worker dies here; its saved state names the timed-out call

    _run(tmp_path, first, TASK, attempt_one, monkeypatch)
    write_task_result(tmp_path, TASK, "paused")
    slow.release.set()
    ref = _settled(tmp_path / "logs")["result_ref"]
    assert load_task_result(tmp_path, TASK)["status"] == "paused", "arrival changes no status, starts nothing"
    write_task_result(tmp_path, TASK, "running")  # the owner's Resume, not the arrival
    task: dict = {"id": TASK}
    assert wc.attach_recovery(tmp_path, task, source_task_id=TASK, from_attempt=1, cause="worker_crash")
    resumed = _loop_registry(tmp_path, monkeypatch, attempt=2, slow=slow)
    resumed._ctx.working_recovery = task["_working_recovery"]
    seen = []

    def attempt_two(call, *_args, **_kwargs):
        seen.append(_locators(call.messages))
        raise InputReached

    _run(tmp_path, resumed, TASK, attempt_two, monkeypatch)
    (note,) = seen[0]
    assert f"call_id={ref['call_id']!r}" in note and "attempt 1" in note
    assert _late_text(resumed._ctx, TASK, ref) == BODY and slow.calls == 1


def test_a_continue_successor_gets_its_predecessors_late_result(tmp_path, monkeypatch):
    slow = Slow()
    predecessor = _loop_registry(tmp_path, monkeypatch, task_id="pred-task", slow=slow)

    def interrupted(call, *_args, **_kwargs):
        if not any(row.get("role") == "tool" for row in call.messages):
            return _call("slow_probe"), 0.0
        raise InputReached

    _run(tmp_path, predecessor, "pred-task", interrupted, monkeypatch)
    write_task_result(tmp_path, "pred-task", "failed", reason_code="provider_unavailable")
    # Continue admission holds until the timed-out call settles (``test_late_tool_result_lineage``).
    slow.release.set()
    ref = _settled(tmp_path / "logs")["result_ref"]
    successor = _loop_registry(tmp_path, monkeypatch, task_id="succ-task", slow=slow)
    successor._ctx.task_metadata = {"continuation": {"predecessor_task_id": "pred-task"}}
    seen = []

    def successor_rounds(call, *_args, **_kwargs):
        seen.append(_locators(call.messages))
        if len(seen) == 1:
            return _call("fast_probe", "succ-call"), 0.0
        raise InputReached

    _run(tmp_path, successor, "succ-task", successor_rounds, monkeypatch)
    (note,) = seen[0]
    assert "task_id='pred-task'" in note and f"manifest_sha256={ref['sha256']!r}" in note
    assert seen[1] == [note], "announced in the first request, once"
    assert _late_text(successor._ctx, "pred-task", ref) == BODY
    assert load_task_result(tmp_path, "pred-task")["status"] == "failed" and slow.calls == 1


def test_the_late_source_survives_its_child_drive_disposal(tmp_path, monkeypatch):
    from ouroboros import headless
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.tools.registry import ToolRegistry

    parent = tmp_path / "parent"
    child = parent / "task_drives" / TASK
    (child / "logs").mkdir(parents=True)
    write_task_result(parent, TASK, "completed", result="done", artifact_status="ready",
                      headless_child_drive_root=str(child),
                      child_ref_promotion={"schema_version": 1, "status": "complete", "pending_refs": []})
    slow = Slow()
    registry = _tools(ToolRegistry(repo_dir=tmp_path, drive_root=child), monkeypatch, slow)
    registry._ctx.task_id, registry._ctx.budget_drive_root = TASK, parent
    result = lte._execute_with_timeout(registry, _call("slow_probe")["tool_calls"][0], child / "logs",
                                       lte._get_tool_timeout(registry, "slow_probe", {}), task_id=TASK)
    assert result["tool_result"].code == "TOOL_TIMEOUT"
    slow.release.set()
    settled = _settled(child / "logs")
    ref = settled["result_ref"]
    assert _late_text(registry._ctx, TASK, ref) == BODY, "the live child reads its own drive's record"
    assert settle_child_drive(parent, TASK, child, live=lambda _: False)["reason"] == "call_inventory_pending"
    headless.retry_child_task_refs(parent, child, TASK)
    assert settle_child_drive(parent, TASK, child, live=lambda _: False)["status"] == "removed"
    assert not child.exists()
    registry._ctx.drive_root = parent  # a reader of the canonical store, the child drive gone
    assert _late_text(registry._ctx, TASK, ref) == BODY, "the original digest reads the retained version"
    from ouroboros.late_tool_results import late_settlement

    found = late_settlement([parent], TASK, "slow_probe", settled["invocation_id"])
    assert found and found["call_id"] == ref["call_id"], "the canonical copy is found by its own address"


def test_every_settled_call_reaches_one_request(tmp_path, monkeypatch):
    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    monkeypatch.setattr(lte, "_get_tool_timeout", lambda *_a, **_k: 0.2)  # nine scaled waits
    logs = tmp_path / "logs"
    trace = _handled(registry, logs, *[("slow_probe", f"call-{index}") for index in range(9)])
    assert [row["tool_result_code"] for row in trace["tool_calls"]] == ["TOOL_TIMEOUT"] * 9
    slow.release.set()
    deadline = time.monotonic() + 15
    while len([row for row in _rows(logs) if row["type"] == "tool_call"]) < 9 and time.monotonic() < deadline:
        time.sleep(0.05)
    refs = [row["result_ref"] for row in _rows(logs) if row["type"] == "tool_call"]
    (note,) = _round(registry, trace, logs)  # none waits for a model round that may never come
    assert len(refs) == 9 and note.count("\n- slow_probe") == 9
    assert all(f"call_id={ref['call_id']!r}, manifest_sha256={ref['sha256']!r}" in note for ref in refs)
    assert _round(registry, trace, logs) == [] and slow.calls == 9, "announced once"


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs POSIX permissions")
def test_an_unreadable_record_keeps_its_watch_and_the_round_goes_on(tmp_path, monkeypatch):
    notices = []
    append = loop._append_or_merge_user_message

    def observe(messages, text, **kwargs):
        notices.append(text)
        return append(messages, text, **kwargs)

    monkeypatch.setattr(loop, "_append_or_merge_user_message", observe)
    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs = tmp_path / "logs"
    trace = _handled(registry, logs, ("slow_probe", "call-late"))
    assert trace["tool_calls"][-1]["tool_result_code"] == "TOOL_TIMEOUT"
    slow.release.set()
    ref = _settled(logs)["result_ref"]
    folder = call_manifest_path(tmp_path, TASK, ref["call_id"]).parent
    folder.chmod(0)  # the file system refuses the probe; no reader admission is involved
    try:
        assert _round(registry, trace, logs) == [], "unreadable now: no locator, no absence, no crash"
        assert _round(registry, trace, logs) == [], "unchanged gaps do not flood the next context"
        gaps = [text for text in notices if "[LATE_TOOL_RESULT_UNAVAILABLE]" in text]
        assert len(gaps) == 1 and TASK in gaps[0] and "unknown" in gaps[0]
        assert trace["tool_calls"][-1]["late_watch"]["invocation_id"] in gaps[0]
    finally:
        folder.chmod(0o700)
    wait_end = folder / f"{record_call_id('tool_timeout', trace['tool_calls'][-1]['late_watch']['invocation_id'])}.json"
    wait_end.chmod(0)
    try:  # the reader too names the failure: neither an access block nor a refused identity
        assert _read(registry._ctx, TASK, ref) == "Retained call source is unreadable or failed verification."
    finally:
        wait_end.chmod(0o600)
    (note,) = _round(registry, trace, logs)
    assert f"call_id={ref['call_id']!r}" in note and slow.calls == 1


def test_a_handlers_own_timely_timeout_is_never_watched(tmp_path, monkeypatch):
    from ouroboros import late_tool_results

    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    registry.register(_fast("timely_probe", lambda ctx, **_: "⚠️ TOOL_TIMEOUT (timely_probe): its own child timed out"))
    logs = tmp_path / "logs"
    trace = _handled(registry, logs, ("timely_probe", "call-timely"), ("slow_probe", "call-late"))
    real, probes = late_tool_results._manifest_at, []

    def probe(roots, task_id, call_id, *args):
        probes.append(call_id)
        return real(roots, task_id, call_id, *args)

    try:
        timely, waited = trace["tool_calls"]
        assert timely["tool_result_code"] == waited["tool_result_code"] == "TOOL_TIMEOUT"
        assert "late_watch" not in timely and waited["late_watch"]["invocation_id"], "only an ended outer wait"
        monkeypatch.setattr(late_tool_results, "_manifest_at", probe)
        assert [_round(registry, trace, logs) for _ in range(3)] == [[], [], []]
        # Each round checks the waited call's own result addresses (now, then as written before #4930), nothing else.
        invocation = waited["late_watch"]["invocation_id"]
        assert probes == [record_call_id("tool_call", invocation), f"tool_slow_probe_{invocation}"] * 3, probes
    finally:
        slow.release.set()
    _settled(logs)


def _forced_send(sent):
    """``call_llm_with_retry`` at a forced rail: keeps the request it was handed to price, seal and send."""

    def send(_llm, messages, *_args, initial_messages=None, **_kwargs):
        sent.append(json.loads(json.dumps(messages if initial_messages is None else initial_messages)))
        raise InputReached

    return send


def _settled_watch(registry, logs, slow):
    """One call whose wait ended in the loop's real tool handling and that settled since:
    ``(trace, transcript, result ref)``."""
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls

    messages, trace = [{"role": "user", "content": "go"}, _call("slow_probe")], {"tool_calls": []}
    handle_tool_calls(messages[-1]["tool_calls"], registry, logs, TASK, StatefulToolExecutor(), messages, trace,
                      lambda *_a, **_k: None)
    assert trace["tool_calls"][-1]["late_watch"], "the wait ended"
    slow.release.set()
    return trace, messages, _settled(logs)["result_ref"]


def _limit_ctx(registry, trace, messages, logs):
    """The round-limit context the loop hands a forced rail (``_finalize_limit_ctx``)."""
    ctx = loop._RoundLimitContext(
        messages, SimpleNamespace(default_model=lambda: "fixture-model"), "fixture-model", "medium", 1, logs,
        TASK, 2, None, {}, "task", False, 1, drive_root=registry._ctx.drive_root, incoming_messages=queue.Queue(),
        owner_msg_seen=set())
    return loop._finalize_limit_ctx(ctx, registry, trace)


def test_a_round_limit_wrap_up_is_sent_with_the_locator_of_an_already_settled_result(tmp_path, monkeypatch):
    """With OUROBOROS_MAX_ROUNDS=1 the next authorized turn is the forced wrap-up, which takes the
    forced rail before the round's own notices: it still carries the locator, ahead of its prompt."""
    from ouroboros.late_tool_results import DELIVERED_KEY

    slow = Slow(60)
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "1")
    logs, sent = tmp_path / "logs", []
    real = lte._make_timeout_result

    def timeout_after_settlement(*args, **kwargs):  # the worker settles as the loop's wait ends
        slow.release.set()
        _settled(logs)
        return real(*args, **kwargs)

    forced, delivered = _forced_send(sent), []

    def send(*args, **kwargs):  # the live trace as the request leaves
        delivered.extend(registry._ctx._execution_trace.get(DELIVERED_KEY) or [])
        return forced(*args, **kwargs)

    monkeypatch.setattr(lte, "_make_timeout_result", timeout_after_settlement)
    monkeypatch.setattr(loop, "call_llm_with_retry", send)
    try:
        _run(tmp_path, registry, TASK, lambda *_a, **_k: (_call("slow_probe"), 0.0), monkeypatch)
    finally:
        slow.release.set()
    settled = _settled(logs)
    ref = settled["result_ref"]
    (request,) = sent
    (note,) = _locators(request)
    assert f"call_id={ref['call_id']!r}" in note and f"manifest_sha256={ref['sha256']!r}" in note
    contents = [str(row.get("content") or "") for row in request]
    assert "[ROUND_LIMIT]" in contents[-1] and contents.index(note) < len(contents) - 1, "the prompt stays the tail"
    assert any(row.get("role") == "tool" and "TOOL_TIMEOUT" in str(row.get("content")) for row in request)
    assert [row["invocation_id"] for row in delivered] == [settled["invocation_id"]], "announced once"
    assert _late_text(registry._ctx, TASK, ref) == BODY and slow.calls == 1


def test_an_admitted_budget_wrap_up_is_priced_with_the_locator_it_sends(tmp_path, monkeypatch):
    """A budget wrap-up is priced before it is sent: the priced copy carries the locator, the admitted
    send is those bytes with no second one, and the live transcript a drifted resend uses agrees."""
    from ouroboros import budget_pause, task_pacing
    from ouroboros.late_tool_results import DELIVERED_KEY
    from tests.test_tree_cost_ceiling import EXPLICIT_50

    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs = tmp_path / "logs"
    trace, messages, ref = _settled_watch(registry, logs, slow)
    priced, sent, request = [], [], object()

    def price(_ctx, prospective, **_kwargs):
        priced.append(json.loads(json.dumps(prospective)))
        return request, prospective

    monkeypatch.setattr(budget_pause, "request_pause", lambda *_a, **_k: None)  # the pause seed is not the subject
    monkeypatch.setattr(loop, "_prepare_forced_prompt", lambda _ctx, prompt, _trace: prompt)
    monkeypatch.setattr(task_pacing, "prepared_wrapup_candidate", price)
    monkeypatch.setattr(task_pacing, "wrapup_reservation_fits", lambda **_k: True)
    monkeypatch.setattr(loop, "_loop_tree_accounting", lambda **_k: None)
    monkeypatch.setattr(loop, "call_llm_with_retry", _forced_send(sent))
    ctx = _limit_ctx(registry, trace, messages, logs)
    with pytest.raises(InputReached):
        loop._soft_land_exhausted_ceiling(ctx, task_pacing.resolve_cost_ceiling(100.0, EXPLICIT_50, root_cap_usd=0.5))
    assert sent == priced and "[BUDGET LIMIT]" in str(sent[0][-1]["content"])
    (note,) = _locators(sent[0])
    assert f"call_id={ref['call_id']!r}" in note and f"manifest_sha256={ref['sha256']!r}" in note
    assert _locators(ctx.messages) == [note]
    assert [row["call_id"] for row in trace[DELIVERED_KEY]] == [ref["call_id"]]


def test_a_refused_forced_send_keeps_the_locator_and_its_bookkeeping_together(tmp_path, monkeypatch):
    """The dispatch fence refuses the forced send before a byte leaves and the rail hands the refusal to
    the loop's authority rail: the transcript and trace any saved state takes hold the locator and its
    once-per-context record together, never the record alone."""
    from ouroboros import usage_accounting
    from ouroboros.late_tool_results import DELIVERED_KEY

    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs = tmp_path / "logs"
    trace, messages, ref = _settled_watch(registry, logs, slow)

    def refused(*_a, **_k):
        raise usage_accounting.ControlAuthorityUnavailable("unreadable fence", cause="dispatch_document_unreadable")

    monkeypatch.setattr(loop, "call_llm_with_retry", refused)
    ctx = _limit_ctx(registry, trace, messages, logs)
    with pytest.raises(usage_accounting.ControlAuthorityUnavailable):
        loop._handle_round_limit(ctx)
    (note,) = _locators(ctx.messages)
    assert f"call_id={ref['call_id']!r}" in note
    assert [row["call_id"] for row in trace[DELIVERED_KEY]] == [ref["call_id"]] and slow.calls == 1


@pytest.mark.parametrize("rail,source", [("owner_stop_now", "owner_stopped_direct_turn"),
                                         ("deadline_elapsed", "round_limit_window_elapsed"),
                                         ("timeout_repeat_spent", "timeout_repeat_spent_no_resend")])
def test_a_forced_rail_that_sends_nothing_leaves_the_locator_for_the_next_authorized_turn(
        tmp_path, monkeypatch, rail, source):
    from ouroboros.late_tool_results import DELIVERED_KEY
    from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    slow = Slow()
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs = tmp_path / "logs"
    trace, messages, ref = _settled_watch(registry, logs, slow)
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: pytest.fail("a no-call rail sent a request"))
    ctx = _limit_ctx(registry, trace, messages, logs)
    if rail == "owner_stop_now":
        loop._handle_forced_finalization(ctx, REASON_OWNER_STOPPED_DIRECT_TURN)
    else:
        if rail == "deadline_elapsed":
            ctx.deadline_ts = time.time() - 1
        else:
            ctx.accumulated_usage[TIMEOUT_REPEAT_KEY] = {"state": "spent", "repeat": {"failure_code": "timeout"}}
        loop._handle_round_limit(ctx)
    assert trace["forced_finalization"]["source"] == source, "the rail's own no-call guard ended it"
    assert not _locators(ctx.messages) and DELIVERED_KEY not in trace, "nothing was sent, nothing was announced"
    (note,) = _round(registry, trace, logs)
    assert f"call_id={ref['call_id']!r}" in note and slow.calls == 1


@pytest.mark.parametrize("admitted,fits", [(False, True), (True, True), (True, False)])
def test_forced_warm_resume_refreshes_and_reprices_the_late_result(tmp_path, monkeypatch, admitted, fits):
    from ouroboros import task_pacing
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
    from ouroboros.model_wait import ModelWaitInterrupted

    slow = Slow(60)
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    logs = tmp_path / "logs"
    messages, trace = [{"role": "user", "content": "go"}, _call("slow_probe")], {"tool_calls": []}
    handle_tool_calls(messages[-1]["tool_calls"], registry, logs, TASK, StatefulToolExecutor(), messages, trace,
                      lambda *_a, **_k: None)
    assert trace["tool_calls"][-1]["late_watch"]
    sent, priced, checked = [], [], []
    balances = {"root_cap_usd": 1.0, "deciding_usd": 0.5}
    request = object()

    def send(_llm, live, *_a, initial_messages=None, **_k):
        sent.append(json.loads(json.dumps(live if initial_messages is None else initial_messages)))
        if len(sent) == 1:
            raise ModelWaitInterrupted("pause")
        raise InputReached

    def resumed(_ctx, _error):
        slow.release.set()
        _settled(logs)
        return None  # only the existing control owner authorizes this Resume

    def price(_ctx, prospective, **_k):
        priced.append(json.loads(json.dumps(prospective)))
        return request, prospective

    def fits_budget(**kwargs):
        checked.append(kwargs)
        return fits

    monkeypatch.setattr(loop, "call_llm_with_retry", send)
    monkeypatch.setattr(loop, "_handle_model_wait_control", resumed)
    monkeypatch.setattr(task_pacing, "prepared_wrapup_candidate", price)
    monkeypatch.setattr(task_pacing, "wrapup_reservation_fits", fits_budget)
    ctx = _limit_ctx(registry, trace, messages, logs)
    kwargs = {"prompt": "[ROUND_LIMIT] Wrap up", "fallback_text": "retained", "reason_code": "round_limit",
              "_prompt_prepared": True}
    if admitted:
        kwargs.update(_admitted_request=object(), _initial_messages=list(messages), _admission=balances)
    try:
        if fits:
            with pytest.raises(InputReached):
                loop._forced_final_answer(ctx, **kwargs)
        else:
            loop._forced_final_answer(ctx, **kwargs)
    finally:
        slow.release.set()
    assert not _locators(sent[0])
    if fits:
        assert len(sent) == 2 and len(_locators(sent[1])) == 1
    else:
        assert len(sent) == 1 and trace["forced_finalization"]["source"] == "budget_wrapup_unaffordable"
    if admitted:
        assert len(priced) == len(checked) == 1 and len(_locators(priced[0])) == 1
        assert checked[0] == {"request": request, **balances}
        if fits:
            assert sent[1] == priced[0]
    assert len(_locators(ctx.messages)) == 1 and slow.calls == 1


def _slow_registry(tmp_path, monkeypatch, name, slow):
    registry = _loop_registry(tmp_path, monkeypatch, slow=slow)
    if name != "slow_probe":
        registry.register(_entry(name, slow))
    return registry


@pytest.mark.parametrize("name", ["slow_probe", "slow_probe_" + "x" * 220], ids=["short", "past-a-file-name"])
def test_both_records_of_a_timed_out_call_are_addressed_by_its_invocation_alone(tmp_path, monkeypatch, name):
    """#4930: the wait end and the result are ``tool_timeout_<id>`` and ``tool_call_<id>``, so a name too long
    for a file name loses neither; the name stays inside both records, and the watch, the next round's locator,
    ``get_task_result`` and a Continue's scan all reach the pair."""
    from ouroboros.late_tool_results import _own_timeouts

    slow = Slow()
    registry, logs = _slow_registry(tmp_path, monkeypatch, name, slow), tmp_path / "logs"
    trace = _handled(registry, logs, (name, "call-late"))
    slow.release.set()
    settled = _settled(logs, tool=name)
    invocation, ref, [entry] = settled["invocation_id"], settled["result_ref"], trace["tool_calls"]
    wait_end = entry["trace_ref"]["manifest_ref"]
    assert entry["late_watch"]["invocation_id"] == invocation
    assert [wait_end["call_id"], ref["call_id"]] == [record_call_id(kind, invocation) for kind in ("tool_timeout", "tool_call")]
    assert [json.loads(call_manifest_path(tmp_path, TASK, record["call_id"]).read_text(encoding="utf-8"))["tool"]
            for record in (wait_end, ref)] == [name, name]
    (note,) = _round(registry, trace, logs)
    assert f"call_id={ref['call_id']!r}" in note and _late_text(registry._ctx, TASK, ref) == BODY
    [own] = _own_timeouts([tmp_path], TASK)
    assert own["tool"] == name and own["timeout_ref"]["call_id"] == wait_end["call_id"] and slow.calls == 1


def test_a_timed_out_mcp_shaped_name_past_the_bare_token_bound_is_named_by_its_length_but_recorded_exactly(
        tmp_path, monkeypatch):
    """A model pasted values into an MCP-shaped name past the bare-token bound, and its catalog lookup waited behind
    the manager's lock past the call's wait: the wait end and the next round's note name the call by its length and
    repeat nothing from it, while both manifests and the delivered bookkeeping keep the exact request, and
    ``get_task_result`` reads the worker's own later answer."""
    from ouroboros import config, mcp_client
    from ouroboros.late_tool_results import DELIVERED_KEY
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls

    canary = "CANARY_7f3a9e"
    name = "mcp_fixture__" + (canary + "_") * 10  # MCP wire-name shape, 153 characters
    label = f"<a {len(name)}-character name, not one bare token; not repeated>"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    config.SETTINGS_PATH.write_text(json.dumps({"MCP_ENABLED": True, "MCP_SERVERS": []}), encoding="utf-8")
    mcp_client.reset_manager_for_tests()
    try:
        registry, logs = _loop_registry(tmp_path, monkeypatch), tmp_path / "logs"
        monkeypatch.setattr(lte, "_get_tool_timeout", lambda *_a, **_k: 0.2)
        message = _call(name)
        messages, trace = [{"role": "user", "content": "go"}, message], {"tool_calls": []}
        with mcp_client.get_manager()._lock:  # the worker's lookup waits here; this thread's own reads re-enter
            handle_tool_calls(message["tool_calls"], registry, logs, TASK, StatefulToolExecutor(), messages, trace,
                              lambda *_a, **_k: None)
        settled = _settled(logs, tool=name)
        invocation, ref, [entry] = settled["invocation_id"], settled["result_ref"], trace["tool_calls"]
        [waited] = [row["content"] for row in messages if row.get("role") == "tool"]
        assert entry["tool_result_code"] == "TOOL_TIMEOUT" and entry["late_watch"]["invocation_id"] == invocation
        assert f"⚠️ TOOL_TIMEOUT ({label}): no answer within 0.2s" in waited and canary not in waited
        (note,) = _round(registry, trace, logs)
        assert f"\n- {label} (provider call call-late, " in note and f"call_id={ref['call_id']!r}" in note
        assert canary not in note
        wait_end = entry["trace_ref"]["manifest_ref"]
        assert [json.loads(call_manifest_path(tmp_path, TASK, record["call_id"]).read_text(encoding="utf-8"))["tool"]
                for record in (wait_end, ref)] == [name, name]
        assert [row["tool"] for row in trace[DELIVERED_KEY]] == [name]
        assert _late_text(registry._ctx, TASK, ref).startswith(f"⚠️ MCP_TOOL_NOT_FOUND: {label} is not in ")
    finally:
        mcp_client.reset_manager_for_tests()


@pytest.mark.parametrize("name", ["slow_probe", "slow_probe_" + "x" * 80], ids=["short", "84-plus"])
def test_a_saved_watch_of_a_pair_written_under_the_tool_named_addresses_still_reaches_the_next_turn(
        tmp_path, monkeypatch, name):
    """A trace saved while addresses still named the tool (``tool_timeout_<tool>_<id>`` / ``tool_<tool>_<id>``)
    keeps the watch it was given then: the next round announces that pair, ``get_task_result`` reads it whole and a
    Continue's scan finds its wait end. The current body watches only the record it has just written."""
    from ouroboros.late_tool_results import _own_timeouts
    from ouroboros.observability import new_call_id

    def earlier(kind, invocation_id):  # the writer before #4930
        return new_call_id(f"tool_{name}" if kind == "tool_call" else f"tool_timeout_{name}", invocation_id)

    slow = Slow()
    registry, logs = _slow_registry(tmp_path, monkeypatch, name, slow), tmp_path / "logs"
    monkeypatch.setattr(lte, "record_call_id", earlier)
    trace = _handled(registry, logs, (name, "call-late"))
    [entry], [waited] = trace["tool_calls"], [row for row in _rows(logs) if row["type"] == "tool_call_timeout"]
    invocation = waited["invocation_id"]
    assert entry["trace_ref"]["manifest_ref"]["call_id"] == earlier("tool_timeout", invocation)
    assert "late_watch" not in entry
    entry["late_watch"] = {"task_id": TASK, "invocation_id": invocation, "task_attempt": 1}  # as that body saved it
    saved = json.loads(json.dumps(trace))
    slow.release.set()
    ref = _settled(logs, tool=name)["result_ref"]
    assert ref["call_id"] == earlier("tool_call", invocation)
    (note,) = _round(registry, saved, logs)
    assert f"call_id={ref['call_id']!r}" in note and f"manifest_sha256={ref['sha256']!r}" in note
    assert _late_text(registry._ctx, TASK, ref) == BODY
    [own] = _own_timeouts([tmp_path], TASK)
    assert own["timeout_ref"]["call_id"] == earlier("tool_timeout", invocation) and slow.calls == 1


def test_an_earlier_pair_of_a_timed_out_name_that_is_no_bare_token_is_announced_and_read_by_its_invocation(
        tmp_path, monkeypatch):
    """A model pasted values into an MCP-shaped name past the bare-token bound while addresses still named the tool,
    so its earlier pair's addresses spell those values: the next round's note names the call by its length and gives
    the invocation's own result address, repeating nothing from the name, and ``get_task_result`` reads the worker's
    own answer by that address and by the earlier literal one alike."""
    from ouroboros import config, mcp_client
    from ouroboros.late_tool_results import DELIVERED_KEY
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
    from ouroboros.observability import new_call_id

    name = "mcp_fixture__" + "CANARY_7f3a9e_" * 10  # MCP wire-name shape, 153 characters
    label = f"<a {len(name)}-character name, not one bare token; not repeated>"

    def earlier(kind, invocation_id):  # the writer before #4930
        return new_call_id(f"tool_{name}" if kind == "tool_call" else f"tool_timeout_{name}", invocation_id)

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    config.SETTINGS_PATH.write_text(json.dumps({"MCP_ENABLED": True, "MCP_SERVERS": []}), encoding="utf-8")
    mcp_client.reset_manager_for_tests()
    try:
        registry, logs = _loop_registry(tmp_path, monkeypatch), tmp_path / "logs"
        monkeypatch.setattr(lte, "_get_tool_timeout", lambda *_a, **_k: 0.2)
        monkeypatch.setattr(lte, "record_call_id", earlier)
        message = _call(name)
        messages, trace = [{"role": "user", "content": "go"}, message], {"tool_calls": []}
        with mcp_client.get_manager()._lock:  # the worker's lookup waits here; this thread's own reads re-enter
            handle_tool_calls(message["tool_calls"], registry, logs, TASK, StatefulToolExecutor(), messages, trace,
                              lambda *_a, **_k: None)
        [entry] = trace["tool_calls"]
        settled = _settled(logs, tool=name)
        invocation, ref = settled["invocation_id"], settled["result_ref"]
        assert ref["call_id"] == earlier("tool_call", invocation) and "canary" in ref["call_id"]
        entry["late_watch"] = {"task_id": TASK, "invocation_id": invocation, "task_attempt": 1}  # as that body saved it
        opaque, saved = record_call_id("tool_call", invocation), json.loads(json.dumps(trace))
        (note,) = _round(registry, saved, logs)
        assert f"\n- {label} (provider call call-late, " in note and f"call_id={opaque!r}" in note
        assert f"manifest_sha256={ref['sha256']!r}" in note and "canary" not in note.lower()
        assert [row["call_id"] for row in saved[DELIVERED_KEY]] == [ref["call_id"]]  # the bookkeeping keeps it exactly
        for address in ({"call_id": opaque, "sha256": ref["sha256"]}, ref):
            assert _late_text(registry._ctx, TASK, address).startswith(f"⚠️ MCP_TOOL_NOT_FOUND: {label} is not in ")
            assert json.loads(_read(registry._ctx, TASK, address))["call_source"]["call_id"] == address["call_id"]
    finally:
        mcp_client.reset_manager_for_tests()


def test_an_invocation_address_reaches_only_its_own_exact_earlier_pair(tmp_path):
    """The invocation's own result address reaches an earlier pair read-only, and only that pair at that digest: a
    wrong digest, a result whose wait end is missing, or another invocation's address is refused; the earlier literal
    address still reads as before."""
    from ouroboros.late_tool_results import _note, _record_pairs, late_call_ref, late_settlement

    invocation, tool = "0123456789abcdef0123456789abcdef", 'read_file{"path": "CANARY-7f3a9e"}'
    root, opaque = tmp_path / "drive", record_call_id("tool_call", invocation)
    result_id, timeout_id = _record_pairs(tool, invocation)[1]
    assert "canary" in result_id and "canary" in timeout_id  # what the earlier writer spelled into both addresses
    ref = _record(root, result_id, "tool_call", tool, invocation)
    _record(root, timeout_id, "tool_timeout", tool, invocation)
    row = late_settlement([root], TASK, tool, invocation)
    assert row["call_id"] == result_id
    note = _note([row])
    assert f"call_id={opaque!r}" in note and "canary" not in note.lower()
    assert late_call_ref(root, TASK, opaque, ref["sha256"]) == ref == late_call_ref(root, TASK, result_id, ref["sha256"])
    for call_id, digest in ((opaque, "0" * 64), (record_call_id("tool_call", "f" * 32), ref["sha256"])):
        with pytest.raises(PermissionError):
            late_call_ref(root, TASK, call_id, digest)
    call_manifest_path(root, TASK, timeout_id).unlink()
    for call_id in (opaque, result_id):
        with pytest.raises(PermissionError):
            late_call_ref(root, TASK, call_id, ref["sha256"])


def test_an_earlier_pair_is_found_past_an_unlistable_place_and_never_replaces_an_unreadable_record(
        tmp_path, monkeypatch):
    """A call folder that cannot be listed now (any file system error, its refusal too: a listing is not admitted) is
    unknown, never absent: a healthy earlier pair in the task's retained placement still reads by the invocation's
    own address, and without one the answer is ``OSError``, not a refusal. ``admit``'s own refusal still ends the
    read at once, and a record that cannot be read at the address asked for is never replaced by an earlier pair."""
    import errno

    from ouroboros import observability
    from ouroboros.late_tool_results import _record_pairs, late_call_ref

    invocation, tool = "0123456789abcdef0123456789abcdef", 'read_file{"path": "CANARY-7f3a9e"}'
    opaque, (result_id, timeout_id) = record_call_id("tool_call", invocation), _record_pairs(tool, invocation)[1]
    unlistable, scandir = [], os.scandir

    def listing(path="."):
        if unlistable and path == unlistable[0][0]:
            raise type(unlistable[0][1])(*unlistable[0][1].args)
        return scandir(path)

    monkeypatch.setattr(os, "scandir", listing)
    for failure in (OSError(errno.EIO, "Input/output error"), PermissionError(errno.EACCES, "Permission denied")):
        root = tmp_path / type(failure).__name__ / "drive"
        placement, folder = root / "task_drives" / TASK, call_manifest_path(root, TASK, opaque).parent
        folder.mkdir(parents=True)
        ref = _record(placement, result_id, "tool_call", tool, invocation)
        wait_end = _record(placement, timeout_id, "tool_timeout", tool, invocation)["path"]
        unlistable[:] = [(folder, failure)]  # the first root's call folder; the healthy pair is in the placement
        assert late_call_ref(root, TASK, opaque, ref["sha256"]) == ref

        def admit(path, wait_end=wait_end):
            if str(path) == wait_end:
                raise PermissionError("not admitted")

        with pytest.raises(PermissionError, match="not admitted"):
            late_call_ref(root, TASK, opaque, ref["sha256"], admit=admit)
        os.remove(ref["path"])  # no healthy copy left
        with pytest.raises(OSError, match="unreadable now") as unknown:
            late_call_ref(root, TASK, opaque, ref["sha256"])
        assert not isinstance(unknown.value, PermissionError)
        unlistable.clear()  # the same folder listed: the missing result is refused
        with pytest.raises(PermissionError, match="neither published"):
            late_call_ref(root, TASK, opaque, ref["sha256"])
    root = tmp_path / "unreadable" / "drive"
    ref = _record(root, result_id, "tool_call", tool, invocation)
    _record(root, timeout_id, "tool_timeout", tool, invocation)
    reader = observability.read_call_manifest_ref

    def failing(drive_root, address, **kwargs):  # the record at the address asked for cannot be read now
        if address["call_id"] == opaque:
            raise OSError(errno.EIO, "Input/output error")
        return reader(drive_root, address, **kwargs)

    monkeypatch.setattr(observability, "read_call_manifest_ref", failing)
    with pytest.raises(OSError, match="unreadable now") as unknown:
        late_call_ref(root, TASK, opaque, ref["sha256"])
    assert not isinstance(unknown.value, PermissionError)
    monkeypatch.setattr(observability, "read_call_manifest_ref", reader)
    assert late_call_ref(root, TASK, opaque, ref["sha256"]) == ref


def _record(root, call_id, call_type, tool, invocation):
    """A manifest as a loop writer leaves it, written in place: its ref."""
    path = call_manifest_path(root, TASK, call_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"schema_version": 1, "task_id": TASK, "call_id": call_id, "call_type": call_type, "tool": tool,
                      "invocation_id": invocation, "tool_call_id": "call-late", "task_attempt": 1}).encode("utf-8")
    path.write_bytes(raw)
    return {"path": str(path), "call_id": call_id, "sha256": hashlib.sha256(raw).hexdigest()}


def test_an_earlier_pair_is_read_where_it_could_have_been_written(tmp_path):
    """The earlier pair is the earlier writer's exact ids, read after the current one: ``call`` shares the current
    result id and is tried with both wait ends; ``dispatch`` had a random result id and has none; a wait end past
    one 255-byte file name could never be written and is never probed, so a 600-character name's unsettled call is
    simply unsettled, never an unreadable record."""
    from ouroboros.late_tool_results import _own_timeouts, _record_pairs, late_call_ref, late_settlement

    invocation = "0123456789abcdef0123456789abcdef"
    current = (record_call_id("tool_call", invocation), record_call_id("tool_timeout", invocation))
    assert current == (f"tool_call_{invocation}", f"tool_timeout_{invocation}")
    with pytest.raises(ValueError):
        record_call_id("tool_read_file", invocation)
    assert _record_pairs("Search-Arxiv", invocation) == [
        current, (f"tool_search_arxiv_{invocation}", f"tool_timeout_search_arxiv_{invocation}")]
    assert _record_pairs("dispatch", invocation) == [current]
    edge = "s" * (255 - len(f"tool_timeout__{invocation}.json"))
    assert len(f"{_record_pairs(edge, invocation)[1][1]}.json") == 255 and _record_pairs(edge + "s", invocation) == [current]
    for tool in ("call", edge):
        root = tmp_path / tool[:8]
        result_id, timeout_id = _record_pairs(tool, invocation)[1]
        ref = _record(root, result_id, "tool_call", tool, invocation)
        _record(root, timeout_id, "tool_timeout", tool, invocation)
        assert late_settlement([root], TASK, tool, invocation)["call_id"] == result_id
        assert late_call_ref(root, TASK, result_id, ref["sha256"])["call_id"] == result_id
        assert [own["timeout_ref"]["call_id"] for own in _own_timeouts([root], TASK)] == [timeout_id]
    long, root = "g" * 600, tmp_path / "long"
    _record(root, current[1], "tool_timeout", long, invocation)
    assert _record_pairs(long, invocation) == [current] and late_settlement([root], TASK, long, invocation) is None
    ref = _record(root, current[0], "tool_call", long, invocation)
    assert late_settlement([root], TASK, long, invocation)["call_id"] == current[0]
    assert late_call_ref(root, TASK, current[0], ref["sha256"])["call_id"] == current[0]
