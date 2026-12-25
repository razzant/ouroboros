"""The record passport (ouroboros/contracts/record_contract.py) states only what the writers write.

Every guaranteed field of every anchor row is proved against its real writer: by the dict
literals in the named writer modules, or, for tools rows (composed from several dicts plus
lineage), by driving the real tool loop. Within a contract version the guaranteed fields are
fixed; a new field is optional.
"""
from __future__ import annotations

import ast
import contextlib
import contextvars
import json
import pathlib
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros.contracts import record_contract as rc
from ouroboros.event_usage import event_token_counts
from ouroboros.tools.tool_result import ToolResult
from ouroboros.utils import error_fields
from tests._tool_call_log_shared import _Registry, _call, _rows

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("fails", "lineage"), [
    (False, None),
    pytest.param(False, {"root_task_id": "root", "parent_task_id": "parent"}, id='False-lineage2'),
    pytest.param(True, {"root_task_id": "root"}, id='True-lineage1'),
])
def test_round_and_error_rows_keep_only_known_scope_lineage(tmp_path, monkeypatch, lineage, fails):
    from ouroboros import loop_llm_call as loop, usage_accounting as ua

    logs, owner = tmp_path / "child" / "logs", tmp_path / "canonical"
    monkeypatch.setattr(loop, "canonical_owner_root", lambda _root: owner)
    monkeypatch.setattr(loop, "has_log_sink", lambda: False)
    live = []
    monkeypatch.setattr(loop, "emit_log_event", lambda _queue, event, **_kw: live.append(event))
    def chat(**_kwargs):
        if fails:
            raise RuntimeError("recorded provider failure")
        return {"role": "assistant", "content": "answer"}, {"cost": 0.0, "prompt_tokens": 1, "completion_tokens": 1}
    def invoke():
        with ua.usage_scope(ua.UsageScope(task_id="child", **lineage)) if lineage else contextlib.nullcontext():
            return loop.call_llm_with_retry(SimpleNamespace(chat=chat), [{"role": "user", "content": "hi"}],
                "test-model", None, "low", 1, logs, "child", 1, None, {})
    message, _cost = contextvars.Context().run(invoke)
    assert (message is None) is fails
    kind = "llm_api_error" if fails else "llm_round"
    rows = [json.loads(line) for line in (logs / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    [row] = [item for item in rows if item.get("type") == kind]
    assert {key: row[key] for key in ("root_task_id", "parent_task_id") if key in row} == (lineage or {})
    _assert_row(row)
    if fails:
        assert json.loads((owner / "logs" / "events.jsonl").read_text(encoding="utf-8")) == row
        assert [event for event in live if event.get("type") == kind] == [row]


@pytest.mark.parametrize("kind,fields", [("llm_api_error", {"root_task_id", "parent_task_id"}),
                                       ("task_metrics_event", {"task_attempt"})])
def test_recorded_lineage_fields_are_optional(kind, fields):
    row = rc.ANCHOR_BY_TYPE[kind]
    assert fields <= row.optional and fields.isdisjoint(row.guaranteed)

# Where each anchor row is written. Kept here, not in the protected contract, so moving a
# writer never needs a contract edit; the parity tests below fail if a writer leaves.
WRITERS = {
    "task_received": ("ouroboros/agent.py",),
    "task_done": ("supervisor/events_task_done.py",),
    "task_error": ("ouroboros/agent.py",),
    "task_metrics_event": ("supervisor/events_worker_reports.py",),
    "task_cost_finalized": ("supervisor/events_task_done.py", "ouroboros/post_task_checkpoint.py"),
    "llm_round": ("ouroboros/llm_observability.py",),
    "llm_usage": ("supervisor/events_budget.py", "ouroboros/delegate_collection.py"),
    "llm_api_error": ("ouroboros/loop_llm_call.py",),
    "worker_crash": ("supervisor/worker_process.py",),
    "worker_dead_detected": ("supervisor/worker_health.py",),
    "supervisor_loop_stall": ("ouroboros/server_liveness.py",),
    "supervisor_loop_stall_end": ("ouroboros/server_liveness.py",),
}

# The guaranteed fields of version 1. Within a version they are fixed: a new field is optional.
_VERSION_1_GUARANTEED = {
    "task_received": "ts type task",
    "task_done": "ts type task_id task_type chat_id status reason_code",
    "task_error": "ts type task_id error",
    "task_metrics_event": "ts type task_id task_type duration_sec tool_calls tool_errors reason_code",
    "task_cost_finalized": "ts type task_id root_task_id",
    "llm_round": "ts type task_id execution_id round_id llm_call_id round model provider prompt_tokens "
                 "completion_tokens cached_tokens cache_write_tokens duration_ms ledger_attempt_ids "
                 "physical_attempt_id",
    "llm_usage": "ts type task_id root_task_id parent_task_id delegation_role category model provider prompt_tokens "
                 "completion_tokens cached_tokens cache_write_tokens accounting_authority ledger_attempt_ids",
    "llm_api_error": "ts type task_id execution_id round_id llm_call_id round attempt model error error_kind "
                     "status_code ledger_attempt_ids",
    "tool_call_started": "ts type task_id tool invocation_id",
    "tool_call": "ts type task_id tool invocation_id elapsed_ms is_error status",
    "tool_call_timeout": "ts type task_id tool invocation_id timeout_sec waited_ms",
    "worker_crash": "ts type worker_id pid phase error",
    "worker_dead_detected": "ts type worker_id exitcode busy_task_id",
    "supervisor_loop_stall": "ts type stalled_sec",
    "supervisor_loop_stall_end": "ts type stalled_sec phase",
}
_VERSION_2_GUARANTEED = {
    **_VERSION_1_GUARANTEED,
    **{name: _VERSION_1_GUARANTEED[name] + " record_contract_version"
       for name in ("llm_round", "llm_usage")},
}
_TOOL_ROWS = {"tool_call_started", "tool_call", "tool_call_timeout"}


def _literal_keys(source: str, type_value: str, **arguments: ast.Dict) -> list[set[str]]:
    """Constant keys of every dict literal whose ``"type"`` is ``type_value``; a ``**name``
    spread resolves to a local dict literal or a literal supplied by the caller."""
    tree = ast.parse(source)

    def keys_of(node: ast.AST, assigns: dict) -> set[str]:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "event_token_counts":
                # The shared normalizer guarantees all four keys even with no
                # evidence. Its nullable behavior is exercised below/at runtime.
                return set(event_token_counts({}))
            if isinstance(node.func, ast.Name) and node.func.id == "error_fields":
                return set(error_fields(ValueError("x")))  # the masked error always, a traceback where one is given
            return set()
        if not isinstance(node, ast.Dict):
            return set()
        keys: set[str] = set()
        for key, value in zip(node.keys, node.values):
            if key is None:
                if isinstance(value, ast.Name) and value.id in assigns:
                    keys |= keys_of(assigns[value.id], assigns)
                elif isinstance(value, ast.Name) and value.id in arguments:
                    keys |= keys_of(arguments[value.id], {})
                elif isinstance(value, (ast.Dict, ast.Call)):
                    keys |= keys_of(value, assigns)
                elif isinstance(value, ast.DictComp) and len(value.generators) == 1:
                    # Only an unconditional projection over a fixed tuple promises every key.
                    gen = value.generators[0]
                    if (not gen.ifs and isinstance(gen.iter, ast.Tuple) and isinstance(gen.target, ast.Name)
                            and isinstance(value.key, ast.Name) and value.key.id == gen.target.id):
                        keys.update(k.value for k in gen.iter.elts if isinstance(k, ast.Constant) and isinstance(k.value, str))
            elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
        return keys

    found: dict[int, set[str]] = {}
    for scope in [tree, *[n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]]:
        assigns = {node.targets[0].id: node.value for node in ast.walk(scope)
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and isinstance(node.value, (ast.Dict, ast.Call))}
        for node in ast.walk(scope):
            if isinstance(node, ast.Dict) and any(
                    isinstance(k, ast.Constant) and k.value == "type" and isinstance(v, ast.Constant)
                    and v.value == type_value for k, v in zip(node.keys, node.values)):
                found[node.lineno] = found.get(node.lineno, set()) | keys_of(node, assigns)
    return list(found.values())


def test_the_passport_is_well_formed():
    assert rc.RECORD_CONTRACT_VERSION == 2
    types = [row.type for row in rc.ANCHOR_ROWS]
    assert len(types) == len(set(types)) and set(rc.ANCHOR_BY_TYPE) == set(types)
    used = set()
    for row in rc.ANCHOR_ROWS:
        assert row.log in {"events", "tools", "supervisor"} and row.plane in rc.PLANES, row.type
        assert {"ts", "type"} <= row.guaranteed and not row.guaranteed & row.optional, row.type
        assert row.nullable <= row.guaranteed and row.content <= row.guaranteed | row.optional, row.type
        assert row.natural_key and set(row.natural_key) <= row.guaranteed, row.type
        assert not row.metadata & row.content and row.meaning, row.type
        used |= row.guaranteed | row.optional
    assert set(WRITERS) == set(types) - _TOOL_ROWS
    assert all((REPO / writer).is_file() for writers in WRITERS.values() for writer in writers)
    assert set(rc.CORRELATION_IDS) <= used | {"pid"}
    assert {row.plane for row in rc.ANCHOR_ROWS} == set(rc.PLANES)


def test_the_guaranteed_fields_are_fixed_within_a_version():
    assert rc.RECORD_CONTRACT_VERSION == 2, "a new version needs its own snapshot here"
    assert set(_VERSION_2_GUARANTEED) == set(rc.ANCHOR_BY_TYPE), "an anchor came or went within version 2"
    for type_value, names in _VERSION_2_GUARANTEED.items():
        assert rc.ANCHOR_BY_TYPE[type_value].guaranteed == frozenset(names.split()), (
            f"{type_value}: guaranteed fields changed within version 2; a new field is optional")


def test_v2_declares_each_token_counter_nullable_and_legacy_zeros_ambiguous():
    counters = {"prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens"}
    for name in ("llm_round", "llm_usage"):
        assert counters <= rc.ANCHOR_BY_TYPE[name].nullable
        assert "record_contract_version" in rc.ANCHOR_BY_TYPE[name].guaranteed
    assert "version-1 zero" in rc.LEGACY_RULE and "ambiguous" in rc.LEGACY_RULE
    assert "Never relabel or rewrite" in rc.LEGACY_RULE
    assert "lower bound" in rc.LEGACY_RULE


def _writer_keys(writer: str, kind: str):
    source = (REPO / writer).read_text(encoding="utf-8")
    if kind != "llm_round":
        return _literal_keys(source, kind)
    # The loop passes provider and duration in the third argument of each round writer call.
    loop = ast.parse((REPO / "ouroboros/loop_llm_call.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(loop) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "emit_main_round_finished"]
    assert calls and all(isinstance(call.args[2], ast.Dict) for call in calls)
    return [keys for call in calls for keys in _literal_keys(source, kind, facts=call.args[2])]


def test_every_writer_literal_carries_the_guaranteed_fields(subtests):
    for row in [row for row in rc.ANCHOR_ROWS if row.type not in _TOOL_ROWS]:
        with subtests.test(row=row.type):  # not the row: each process prints its sets in another order, and so the case's name
            literals = [keys for writer in WRITERS[row.type] for keys in _writer_keys(writer, row.type)]
            assert literals, f"no {row.type!r} row literal in {WRITERS[row.type]}: renamed or moved writer"
            for keys in literals:
                assert row.guaranteed <= keys, f"{row.type}: writer lacks {sorted(row.guaranteed - keys)}"


def test_the_literal_check_sees_a_missing_field_and_a_resolved_spread():
    source = (
        "def write():\n"
        "    base = {'ts': 1, 'task_id': 't'}\n"
        "    append({'type': 'task_error', **base, 'error': 'x'})\n"
        "    append({'type': 'task_error', 'ts': 2, 'task_id': 't'})\n"
    )
    complete, partial = _literal_keys(source, "task_error")
    row = rc.ANCHOR_BY_TYPE["task_error"]
    assert row.guaranteed <= complete and row.guaranteed - partial == {"error"}

    facts = ast.parse("{'ts': 1}", mode="eval").body
    spread = "{'type': 'task_error', **facts, **{k: row[k] for k in ('task_id', 'error')}}"
    assert _literal_keys(spread, "task_error", facts=facts) == [set(row.guaranteed)]
    filtered = "{'type': 'task_error', **facts, **{k: row[k] for k in ('task_id', 'error') if k in row}}"
    assert _literal_keys(filtered, "task_error", facts=facts) == [{"type", "ts"}]


def _assert_row(row: dict) -> None:
    anchor = rc.ANCHOR_BY_TYPE[row["type"]]
    assert anchor.guaranteed <= set(row), f"{row['type']} lacks {sorted(anchor.guaranteed - set(row))}"
    assert all(row[name] is not None for name in anchor.guaranteed - anchor.nullable), row["type"]


def test_tool_rows_from_the_real_loop_carry_the_guaranteed_fields_in_both_planes(tmp_path):
    registry = _Registry(tmp_path, lambda *_: ToolResult(status="ok", code="OK", text="contents"))
    _, logs = _call(registry, tmp_path)
    drive, canonical = _rows(logs / "tools.jsonl"), _rows(tmp_path / "canonical" / "logs" / "tools.jsonl")
    assert [row["type"] for row in drive] == ["tool_call_started", "tool_call"]
    assert drive == canonical  # the replica rule: the same row in both planes
    for row in drive:
        _assert_row(row)


def test_the_named_outcome_fields_of_a_settlement_come_from_the_real_loop(tmp_path):
    """The exact result code and a control's reason are optional metadata of a settlement (owner,
    12.11.2026): the passport names them, the real loop writes them where they apply and omits them
    where they do not, and the guaranteed fields hold on both paths."""
    from ouroboros.model_wait import ModelWaitInterrupted

    named, anchor = {"tool_result_code", "control_reason"}, rc.ANCHOR_BY_TYPE["tool_call"]
    assert named <= anchor.optional and named <= anchor.metadata and not named & anchor.guaranteed

    ok = _Registry(tmp_path / "ok", lambda *_: ToolResult(status="ok", code="OK", text="contents"))
    settled = _rows(_call(ok, tmp_path / "ok")[1] / "tools.jsonl")[-1]
    assert settled["tool_result_code"] == "OK" and "control_reason" not in settled

    def paused(_name, _args):
        raise ModelWaitInterrupted("owner_pause")

    with pytest.raises(ModelWaitInterrupted):
        _call(_Registry(tmp_path / "paused", paused), tmp_path / "paused")
    [cut] = [row for row in _rows(tmp_path / "paused" / "child" / "logs" / "tools.jsonl") if row["type"] == "tool_call"]
    assert (cut["status"], cut["control_reason"]) == ("interrupted", "owner_pause") and "tool_result_code" not in cut
    _assert_row(cut)


def test_a_timed_out_tool_writes_the_wait_end_and_then_its_settlement(tmp_path):
    release = threading.Event()

    def slow(_name, _args):
        release.wait(timeout=10)
        return ToolResult(status="ok", code="OK", text="late")

    registry = _Registry(tmp_path, slow)
    _, logs = _call(registry, tmp_path, timeout=1)
    release.set()
    deadline = time.monotonic() + 30  # generous under a loaded host; the loop ends at the third row
    while time.monotonic() < deadline and len(_rows(logs / "tools.jsonl")) < 3:
        time.sleep(0.05)
    rows = _rows(logs / "tools.jsonl")
    assert [row["type"] for row in rows] == ["tool_call_started", "tool_call_timeout", "tool_call"]
    assert len({(row["invocation_id"], row["type"]) for row in rows}) == 3  # the replica rule's key is unique
    for row in rows:
        _assert_row(row)


def test_a_refused_browser_call_settles_with_the_guaranteed_fields(tmp_path):
    """A call whose browser generation was retired before it started settles as a host
    refusal without arguments: the guaranteed fields still hold on that path."""
    from ouroboros import loop_tool_execution as execution

    registry = _Registry(tmp_path, lambda *_: pytest.fail("a refused call never runs"))
    registry._ctx.browser_state = object()
    logs = tmp_path / "child" / "logs"
    logs.mkdir(parents=True)
    invocation = execution.new_invocation("", registry._ctx._current_llm_call_meta, 2)
    execution._execute_browser_tool_bound(
        registry, {"id": "", "function": {"name": "browse_page", "arguments": "{}"}}, logs, "task-1",
        object(), invocation)
    [row] = _rows(logs / "tools.jsonl")
    assert row["type"] == "tool_call" and row["status"] == "refused"
    assert "args" not in row and "tool_call_id" not in row  # both optional: absent on this path
    _assert_row(row)


def test_unknown_tool_counts_are_written_as_null_and_declared_nullable(tmp_path):
    """A task that ended without loop evidence has unknown tool counts: the metrics row carries
    null, never 0, so the passport must declare those guaranteed fields nullable."""
    from types import SimpleNamespace

    from ouroboros.post_task_synthesis import task_tool_metrics
    from ouroboros.utils import append_jsonl
    from supervisor.events_worker_reports import _handle_task_metrics

    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[], append_jsonl=append_jsonl,
                          bridge=SimpleNamespace(push_log=lambda _row: None))
    _handle_task_metrics({"task_id": "t1", **task_tool_metrics({"loop_evidence_unavailable": True})}, ctx)
    [row] = _rows(tmp_path / "logs" / "supervisor.jsonl")
    assert row["tool_calls"] is None and row["tool_errors"] is None
    _assert_row(row)


def test_the_rules_name_the_accounting_views_by_api_and_forbid_summing_projections():
    rule = rc.ACCOUNTING_RULE
    assert "/api/state" in rule and "/api/cost-breakdown" in rule and "/api/tasks/" in rule
    assert "Never sum llm_usage" in rule and "never $0" in rule
    assert "usage_attempts" not in rule and "sqlite" not in rule.lower()  # storage is an implementation detail
    assert json.dumps(rc.PLANES) and all(isinstance(gap, str) and gap for gap in rc.COVERAGE_GAPS)
