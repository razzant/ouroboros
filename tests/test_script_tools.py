"""Python tool calls through the same invocation, registry, logs and delivery as a text turn."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from textwrap import dedent

import pytest

from ouroboros.artifacts import registered_task_artifact, task_artifact_dir_path
from ouroboros.child_result_handoff import WHOLE_CHILD_CANDIDATE, observe_answered_request, shown_child_readers
from ouroboros.context_compaction import _source_atoms
from ouroboros.loop_tool_execution import _execute_with_timeout, process_tool_results
from ouroboros.outcome_receipt_store import append_verification_receipt
from ouroboros.task_results import write_task_result
from tests._invocation_harness import _registry, owner

ANSWER = "A whole child answer: λ 🐍\nsecond line"
READ = {"task_id": "kid", "view": "answer"}
QUERY = {"op": "json", "kind": "task_result", "ids": ["kid"], "select": "result"}
RECEIPTS = {"op": "jsonl", "kind": "verification_receipts", "ids": ["kid"], "tail": 0}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    tools, _, _ = _registry(tmp_path, monkeypatch)
    write_task_result(tmp_path, "kid", "completed", parent_task_id="root", root_task_id="root",
                      delegation_role="subagent", terminal_origin="model_final", result=ANSWER)
    ctx = tools._ctx
    ctx._accumulated_usage = {}
    ctx._current_llm_call_meta = dict(execution_id="exec", round_id="round", llm_call_id="llm")
    with owner(tools) as held:
        ctx.model_wait_context = held
        yield tools


def _dispatch(registry, name, args):
    ctx = registry._ctx
    call = {"id": f"outer-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    ctx.messages = [{"role": "assistant", "tool_calls": [call]}]
    return _execute_with_timeout(registry, call, ctx.drive_root / "logs", 30, task_id=ctx.task_id)


def _script(registry, body, **kwargs):
    return _dispatch(registry, "run_script", {"script": dedent(body), "interpreter": sys.executable,
                                              "timeout_sec": 15, **kwargs})


def _native(registry, name, args):
    row = _dispatch(registry, name, args)
    assert not row["is_error"], row["result"]
    result = row["tool_result"]
    return json.loads(result.producer_text if result.producer_text is not None else result.text)


def _counts(row, *, ok=0, blocked=0, errors=0, incomplete=0):
    expected = dict(calls=ok + blocked + errors, ok=ok, blocked=blocked, errors=errors, incomplete=incomplete)
    summary = row["result_meta"]["script_tools"]
    assert {key: summary[key] for key in expected} == expected, row["result"]
    assert 'script_tools' not in row['tool_result'].meta  # preserve the producer's full metadata budget


def _output(row):
    assert row["result_meta"].get("exit_code") == 0, row["result"]
    payload, = [line.removeprefix("DATA:") for line in row["result"].splitlines() if line.startswith("DATA:")]
    return json.loads(payload)


def _nested_records(registry):
    records = (registry._ctx.drive_root / "logs/tools.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, records) if r.get("via") == "run_script"]


def _deliver(registry, row):
    """Simulate a usable reply to exactly the turn the normal delivery path assembled."""
    ctx, trace = registry._ctx, {"tool_calls": []}
    process_tool_results([row], ctx.messages, trace, lambda *_: None, tools=registry)
    assert [entry["tool"] for entry in trace["tool_calls"]] == [row["fn_name"]]
    assert [entry["role"] for entry in ctx.messages] == ["assistant", "tool"]
    ctx._current_llm_call_meta.update(usable_solve_response=True, physical_attempt_id="attempt",
                                      physical_provider="test", physical_model="model")
    observe_answered_request(ctx, _source_atoms(ctx.messages), attempt_id="attempt")
    return shown_child_readers(ctx)


def test_plain_script_and_direct_child_read_keep_their_ordinary_contract(registry):
    plain = _script(registry, """
        import json, sys
        from pathlib import Path
        print('DATA:' + json.dumps(sys.argv[1:]))
        Path('answer.txt').write_text('ordinary', encoding='utf-8')
    """, args=["two words", "--literal"], outputs=["answer.txt"])
    assert _output(plain) == ["two words", "--literal"]
    assert "script_tools" not in plain["tool_result"].meta
    artifact = registered_task_artifact(registry._ctx.drive_root, "root", "answer.txt")
    assert Path(artifact["path"]).read_bytes() == b"ordinary"
    direct = _dispatch(registry, "get_task_result", READ)
    assert not direct["is_error"], direct["result"]
    pair = direct["tool_result"].meta[WHOLE_CHILD_CANDIDATE]
    assert pair.startswith("kid:") and _deliver(registry, direct).keys() == {pair}


@pytest.mark.parametrize("cwd", ["active_workspace", "task_drive"])
def test_script_gets_native_json_but_not_model_read_credit(registry, cwd):
    answer = _native(registry, "get_task_result", READ)
    query = _native(registry, "query_data", QUERY)
    assert answer["answer"] == query["data"] == ANSWER
    row = _script(registry, """
        import json
        from ouroboros_tools import call
        answer = call('get_task_result', task_id='kid', view='answer')
        query = call('query_data', op='json', kind='task_result', ids=[answer['task_id']], select='result')
        print('DATA:' + json.dumps([answer, query]))
    """, cwd=cwd, tools=["get_task_result", "query_data"])
    assert _output(row) == [answer, query]
    _counts(row, ok=2)
    assert WHOLE_CHILD_CANDIDATE not in row["tool_result"].meta
    assert not _deliver(registry, row), "even echoing the whole JSON does not deliver a child handoff"

    nested = _nested_records(registry)
    starts = [r for r in nested if r["type"] == "tool_call_started"]
    settled = [r for r in nested if r["type"] == "tool_call"]
    assert [r["tool"] for r in starts] == [r["tool"] for r in settled] == ["get_task_result", "query_data"]
    assert len({r["invocation_id"] for r in starts} | {row["invocation_id"]}) == 3
    from ouroboros.outcomes import collect_trace_refs
    from ouroboros.tools.task_result_views import retained_call_source
    refs = collect_trace_refs({}, {'tool_calls': [row]})
    assert len(refs['tool_call_refs']) == 3
    ctx = registry._ctx
    for start, end in zip(starts, settled):
        assert start["invocation_id"] == end["invocation_id"]
        assert start["parent_invocation_id"] == end["parent_invocation_id"] == row["invocation_id"]
        assert start["round_id"] == end["round_id"] == "round"
        assert start["args_source_ref"] and end["result_ref"] and not end["is_error"]
        assert "exit_code" not in end
        ref = end['result_ref']
        source = retained_call_source(ctx, ctx.drive_root, {'trace_refs': refs}, 'root',
                                      ref['call_id'], ref['sha256'], 0, 100000)
        assert source['call_type'] == 'tool_call' and not source['raw_payload_used']


def test_the_only_failure_is_outside_the_ten_receipt_view_but_recoverable(registry):
    # Evidence prioritizes outstanding rows. Only *masked* passes can fill it ahead of an older failure.
    receipts = [dict(criterion_id="case-0", status="fail", matched=False, contract_kind="explicit_command")]
    receipts.extend(dict(criterion_id=f"case-{n}", status="pass", matched=True, contract_kind="explicit_command",
                         check_exit_masking=True) for n in range(1, 11))
    for receipt in receipts:
        assert append_verification_receipt(registry._ctx.drive_root, "kid", receipt)
    evidence = _native(registry, "get_task_result", dict(READ, view="evidence"))
    assert evidence["verification_receipts_omitted"] == 1
    assert [r["criterion_id"] for r in evidence["verification_receipts"]] == [f"case-{n}" for n in range(10, 0, -1)]
    assert all(r["status"] == "pass" for r in evidence["verification_receipts"])
    all_rows = _native(registry, "query_data", RECEIPTS)
    cut = _native(registry, "query_data", dict(RECEIPTS, max_bytes=256))
    assert all_rows["data"] == receipts and not all_rows["source"]["scan_truncated"]
    assert cut["cut"] and receipts[0] not in cut["data"]
    row = _script(registry, """
        import json
        from ouroboros_tools import call
        evidence = call('get_task_result', task_id='kid', view='evidence')
        args = dict(op='jsonl', kind='verification_receipts', ids=['kid'], tail=0)
        cut = call('query_data', **args, max_bytes=256)
        whole = call('query_data', **args)
        print('DATA:' + json.dumps([evidence, cut, whole]))
    """, tools=["get_task_result", "query_data"])
    assert _output(row) == [evidence, cut, all_rows]
    _counts(row, ok=3, incomplete=2)
    assert any("incomplete" in line.lower() for line in row["result"].splitlines() if not line.startswith("DATA:"))


def test_caught_refusals_and_errors_are_still_host_facts(registry):
    row = _script(registry, """
        import json
        from ouroboros_tools import call, ToolError
        caught = []
        args = dict(op='json', kind='task_result', ids=['kid'], select='status')
        for name, request in [('get_task_result', dict(task_id='kid', view='answer')),
                              ('query_data', dict(args, save_as='forbidden.json')),
                              ('query_data', dict(args, ids=['absent']))]:
            try:
                call(name, **request)
            except ToolError as exc:
                caught.append((exc.status, exc.code))
        print('DATA:' + json.dumps([caught, call('query_data', **args)['data']]))
        print('script_tools: calls=0 blocked=0 errors=0')  # stdout does not own the summary
    """, tools=["query_data"])
    caught, status = _output(row)
    assert status == "completed" and [pair[0] for pair in caught] == ["blocked", "blocked", "unavailable"]
    assert all(code for _, code in caught)
    _counts(row, ok=1, blocked=2, errors=1)
    settled = [r for r in _nested_records(registry) if r["type"] == "tool_call"]
    assert [r["tool_result_code"] for r in settled] == [code for _, code in caught] + ["OK"]
    assert not (task_artifact_dir_path(registry._ctx.drive_root, "root") / "forbidden.json").exists()
    from ouroboros.post_task_synthesis import task_tool_metrics
    trace = {'tool_calls': []}
    process_tool_results([row], registry._ctx.messages, trace, lambda *_: None, tools=registry)
    metrics = task_tool_metrics(trace)
    assert len(trace['tool_calls']) == 1 and metrics['tool_calls'] == 5
    assert metrics['tool_call_counts'] == {'run_script': 1, 'script_tool_refusal': 2, 'query_data': 2}
    assert metrics['tool_errors'] == 3


def test_explicit_list_cannot_restore_a_tool_disabled_by_the_task(registry):
    registry._ctx.task_metadata = {"task_contract": {"disabled_tools": ["query_data"]}}
    direct = _dispatch(registry, "query_data", QUERY)["tool_result"]
    assert (direct.status, direct.code) == ("blocked", "RESOURCE_CONSTRAINT_BLOCKED")
    row = _script(registry, """
        import json
        from ouroboros_tools import call, ToolError
        try:
            call('query_data', op='json', kind='task_result', ids=['kid'], select='result')
        except ToolError as exc:
            print('DATA:' + json.dumps([exc.status, exc.code]))
    """, tools=["query_data"])
    assert _output(row) == [direct.status, direct.code]
    _counts(row, blocked=1)


def test_non_python_is_refused_before_execution(registry):
    row = _script(registry, "console.log('should not run')", interpreter="node", tools=["query_data"])
    assert row["is_error"] and "python" in row["result"].lower(), row["result"]
    assert "exit_code" not in row["result_meta"] and "nothing ran" in row["result"]


@pytest.mark.parametrize("stop", [False, True], ids=["timeout", "stop-now"])
def test_an_interrupted_script_keeps_its_calls_and_releases_staging(registry, monkeypatch, stop):
    workspace = Path(registry._ctx.workspace_root)
    if stop:  # only the source of the Stop is synthetic; it fires after a completed round trip
        monkeypatch.setattr("supervisor.owner_stop.in_process_stop_now", lambda ctx: (workspace / "ready").exists())
    row = _script(registry, """
        from pathlib import Path
        import time
        from ouroboros_tools import call
        status = call('query_data', op='json', kind='task_result', ids=['kid'], select='status')['data']
        print('received', status, flush=True)
        Path('ready').touch()
        time.sleep(20)
    """, tools=["query_data"], timeout_sec=10 if stop else 5)
    assert row["tool_result"].code == ("SHELL_ERROR" if stop else "TOOL_TIMEOUT"), row["result"]
    assert "received completed" in row["result"] and not row.get("wait_ended"), row["result"]
    assert ("Stop now" in row["result"]) is stop
    _counts(row, ok=1)
    assert not (workspace / ".ouroboros/tmp_scripts").exists()


def test_shortened_identity_tail_and_corrupt_history_are_disclosed(registry):
    from ouroboros.outcome_receipt_store import verification_receipts_path
    root = registry._ctx.drive_root
    for check in ('short', 'long' * 100):
        assert append_verification_receipt(root, 'kid', dict(check=check, status='pass', contract_kind='explicit_command'))
    row = _script(registry, """
        from ouroboros_tools import call
        ev = call('get_task_result', task_id='kid', view='evidence')
        assert ev['verification_receipts'][0]['identity_truncated']
        assert 'identity_truncated' not in ev['verification_receipts'][1]
        q = call('query_data', op='jsonl', kind='verification_receipts', ids=['kid'], tail=1, select='[0].status')
        assert q['source']['gaps']['older_matching_rows_left_out'] == 1 and q['data'] == 'pass'
    """, tools=['get_task_result', 'query_data'])
    assert row['result_meta']['exit_code'] == 0, row['result']
    _counts(row, ok=2, incomplete=2)
    with verification_receipts_path(root, 'kid').open('ab') as stream:
        stream.write(b'{bad\n')
    evidence = _native(registry, 'get_task_result', dict(READ, view='evidence'))
    assert evidence['verification_receipts_gaps'] and len(evidence['verification_receipts']) == 2


def test_stop_during_nested_read_reports_outstanding_work(registry, monkeypatch):
    started, release, done = threading.Event(), threading.Event(), threading.Event()
    execute = registry.execute_result
    entered = []
    registry.override_handler('query_data', lambda *_a, **_kw: entered.append(True) or '{}')

    def held(name, *args, **kwargs):
        if name != 'query_data':
            return execute(name, *args, **kwargs)
        started.set()
        try:
            release.wait(12)
            return execute(name, *args, **kwargs)
        finally:
            done.set()

    monkeypatch.setattr(registry, 'execute_result', held)
    monkeypatch.setattr('supervisor.owner_stop.in_process_stop_now', lambda ctx: started.is_set())
    try:
        row = _script(registry, """
            from ouroboros_tools import call
            call('query_data', op='json', kind='task_result', ids=['kid'])
        """, tools=['query_data'])
        assert 'Stop now' in row['result'] and started.is_set() and not done.is_set(), row['result']
        facts = row['result_meta']['script_tools']
        assert facts['unconfirmed'] == 1 and facts['channel_error']
    finally:
        release.set()
        if started.is_set():
            assert done.wait(10)
    assert not entered, 'a closed script must not start a pending reader'


@pytest.mark.parametrize('wait_end', [False, True], ids=['exit', 'caught-timeout'])
def test_python_exit_during_read_keeps_one_late_settlement(registry, monkeypatch, wait_end):
    from ouroboros import loop_tool_execution as loop
    from ouroboros.budget_pause import drain_local_tool_futures
    from ouroboros.tool_call_log import replay_evidence
    from ouroboros.tools import query_data

    ctx = registry._ctx
    release, calls = threading.Event(), []
    record = query_data._record

    def held(*args, **kwargs):
        calls.append(True)
        (Path(ctx.workspace_root) / 'reading').touch()
        assert release.wait(25)
        return record(*args, **kwargs)

    monkeypatch.setattr(query_data, '_record', held)
    wait = loop.future_result

    def interrupt_nested(future, timeout):
        if threading.current_thread().name == 'script-tools':
            for _ in range(500):
                if (Path(ctx.workspace_root) / 'reading').exists():
                    raise TimeoutError('nested wait ended')
                release.wait(.01)
        return wait(future, timeout)

    if wait_end:
        monkeypatch.setattr(loop, 'future_result', interrupt_nested)
    try:
        row = _script(registry, '''
            import os, threading, time
            from pathlib import Path
            import sys
            from ouroboros_tools import call, ToolError
            def quit_while_reading():
                while not Path('reading').exists():
                    time.sleep(.02)
                os._exit(23)
            if sys.argv[1] == 'exit':
                threading.Thread(target=quit_while_reading, daemon=True).start()
            try:
                call('query_data', op='json', kind='task_result', ids=['kid'], select='status')
            except ToolError as exc:
                assert exc.code == 'TOOL_TIMEOUT'
            else:
                raise AssertionError('read returned before the host released it')
        ''', tools=['query_data'], args=['wait' if wait_end else 'exit'])
        assert row['result_meta']['exit_code'] == (0 if wait_end else 23), row['result']
        counts = row['result_meta']['script_tools']
        assert counts['unconfirmed'] == 1 and not counts['ok']
        assert row['invocation_id'] in row['result'] and 'before repeating' in row['result']
        start, *pending = _nested_records(registry)
        assert [r['type'] for r in pending] == (['tool_call_timeout'] if wait_end else [])
        assert start['type'] == 'tool_call_started' and start['parent_invocation_id'] == row['invocation_id']
    finally:
        release.set()
        assert drain_local_tool_futures(ctx, timeout_sec=15)['drained']
    end, = [r for r in _nested_records(registry) if r['type'] == 'tool_call']
    assert calls == [True] and end['type'] == 'tool_call' and end['status'] == 'ok', end
    assert end['result_ref'] and 'completed' in end['result_preview']
    assert end['invocation_id'] == start['invocation_id'] and end['parent_invocation_id'] == row['invocation_id']
    replay = replay_evidence(ctx.drive_root, ctx.task_id)['observations']
    assert [r['status'] for r in replay if r['tool'] == 'query_data' and r['fact'] == 'settled'] == ['ok']
    assert counts['unconfirmed'] == 1  # late success never rewrites the script's snapshot


def test_nested_control_is_not_a_catchable_tool_error(registry, monkeypatch):
    from ouroboros.model_wait import ModelWaitInterrupted
    execute = registry.execute_result

    def interrupted(name, *args, **kwargs):
        if name == 'query_data':
            raise ModelWaitInterrupted('owner_pause')
        return execute(name, *args, **kwargs)

    monkeypatch.setattr(registry, 'execute_result', interrupted)
    with pytest.raises(ModelWaitInterrupted, match='owner_pause'):
        _script(registry, """
            from ouroboros_tools import call, ToolError
            try:
                call('query_data', op='json', kind='task_result', ids=['kid'])
            except ToolError:
                print('caught')
        """, tools=['query_data'])
    log = (registry._ctx.drive_root / 'logs/tools.jsonl').read_text(encoding='utf-8')
    outer, = [r for r in map(json.loads, log.splitlines()) if r['type'] == 'tool_call' and r['tool'] == 'run_script']
    assert outer['control_reason'] == 'owner_pause' and outer['is_error']
    assert outer['exit_code'] == 0 and outer['script_tools']['unconfirmed'] == 1


@pytest.mark.parametrize('reason', ['finalize_requested', 'owner_pause'])
def test_inner_admission_does_not_assert_outer_script_never_ran(registry, monkeypatch, reason):
    from ouroboros.loop_delivery import delivery_evidence_fingerprint
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.loop_tool_execution import handle_tool_calls
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.outcomes import collect_trace_refs
    execute = registry.execute_result

    def wrap_up(name, *args, **kwargs):
        if name == 'query_data':
            error = PhysicalDispatchInterrupted(reason)
            error.invocation_not_started = True
            raise error
        return execute(name, *args, **kwargs)

    monkeypatch.setattr(registry, 'execute_result', wrap_up)
    args = dict(tools=['query_data'], interpreter=sys.executable, outputs=['entered.txt'], script=dedent('''
        import sys
        from pathlib import Path
        from ouroboros_tools import call, ToolError
        Path('entered.txt').write_text('recorded', encoding='utf-8')
        try:
            call('get_task_result', task_id='kid', view='answer')
        except ToolError:
            pass
        try:
            call('query_data', op='json', kind='task_result', ids=['kid'])
        except ToolError:
            if sys.argv[1] != 'owner_pause':
                raise
    ''') + '# ' + 'padding ' * 400, args=[reason])
    tc = dict(id='wrap', type='function', function=dict(name='run_script', arguments=json.dumps(args)))
    ctx = registry._ctx
    ctx.messages = [{'role': 'assistant', 'tool_calls': [tc]}]
    trace = {'tool_calls': []}
    before = delivery_evidence_fingerprint(ctx, trace, allow_partial=True)
    with pytest.raises(ModelWaitInterrupted, match=reason):
        handle_tool_calls([tc], registry, ctx.drive_root / 'logs', ctx.task_id, None, ctx.messages, trace, lambda *_: None)
    from ouroboros.outcomes import reviewable_effect_projection
    assert registered_task_artifact(ctx.drive_root, ctx.task_id, 'entered.txt')
    effect, = reviewable_effect_projection(trace, observed_only=True)
    assert effect['artifact_registered'] and effect['tool'] == 'run_script'
    call, = trace['tool_calls']
    journal = (ctx.drive_root / 'logs/tools.jsonl').read_text(encoding='utf-8').splitlines()
    outer, = [r for r in map(json.loads, journal) if r['type'] == 'tool_call' and r['tool'] == 'run_script']
    from ouroboros.tool_result_record import read_tool_result_record
    checkpoint = read_tool_result_record(ctx.messages[-1])['facts']
    assert checkpoint['status'] == call['status'] == outer['status'] == 'interrupted'
    assert checkpoint['exit_code'] == call['exit_code'] == outer['exit_code']
    assert (call['exit_code'] == 0) == (reason == 'owner_pause')
    assert call['control_reason'] == outer['control_reason'] == reason
    assert call['args'] == outer['args'] and call['args']['outputs'] == ['entered.txt']
    assert effect['args']['script'] == outer['args']['script'] != args['script']
    assert call['tool_result_meta']['artifact_registered'] is outer['tool_result_meta']['artifact_registered'] is True
    assert before != delivery_evidence_fingerprint(ctx, trace, allow_partial=True)
    text = ctx.messages[-1]['content']
    assert 'NOT STARTED' not in text and 'check before repeating' in text and 'blocked=1' in text
    assert len(collect_trace_refs({}, trace)['tool_call_refs']) == 2
    from ouroboros.post_task_synthesis import task_tool_metrics
    assert task_tool_metrics(trace)['tool_call_counts'] == {'run_script': 1, 'script_tool_refusal': 1}
    from ouroboros.outcomes import build_verification_ledger
    ledger = build_verification_ledger(task={'id': 'root'}, loop_outcome={}, llm_trace=trace, artifact_bundle={})
    assert not ledger['summary']['has_failures'], ledger['entries']
    from ouroboros.tool_call_log import replay_evidence
    replay = replay_evidence(ctx.drive_root, ctx.task_id)['observations']
    assert [r['tool'] for r in replay if r.get('notStarted')] == ['query_data'], replay
    reads, = [e for e in ledger['entries'] if e['kind'] == 'script_reads']
    assert reads['status'] == 'observed' and reads['counts']['unconfirmed'] == 1


def test_expired_script_admission_does_not_end_the_task(registry, monkeypatch):
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.tools.script_tools import ScriptTools

    def expired(bridge, name, args, observed):
        bridge.deadline = 0
        raise PhysicalDispatchInterrupted('execution_deadline')

    monkeypatch.setattr(ScriptTools, '_read', expired)
    row = _script(registry, """
        from ouroboros_tools import call, ToolError
        for _ in range(2):
            try:
                call('query_data', op='json', kind='task_result', ids=['kid'])
            except ToolError as exc:
                print(exc.code)
    """, tools=['query_data'])
    assert 'TOOL_TIMEOUT' in row['result'] and 'SCRIPT_CHANNEL_ERROR' in row['result']
    _counts(row, errors=1)


@pytest.mark.parametrize('field', ['env_from_settings', 'secret_files_from_settings'])
def test_settings_are_refused_before_resolution(registry, field):
    from ouroboros.tools.process_facts import settings_reference_refusal
    args = {'tools': ['query_data'], field: {'SYNTHETIC': 'unused'}}
    refusal = settings_reference_refusal(registry._ctx, 'run_script', args)
    assert refusal.code == 'RUN_SCRIPT_BLOCKED' and refusal.meta['process_not_started']


def test_bad_arguments_are_reported_and_byte_names_round_trip(registry):
    from ouroboros.outcome_receipt_store import verification_receipts_path
    path = verification_receipts_path(registry._ctx.drive_root, 'kid', create=True)
    path.write_bytes(b'{"status":"pass","paths":["report_\\udcff\\udcfe.txt"]}\n')
    row = _script(registry, """
        import json
        from ouroboros_tools import call, ToolError
        for value in (object(), 'x'*70000):
            try:
                call('query_data', select=value)
            except ToolError as exc:
                assert exc.code == 'TOOL_ARG_ERROR'
        names = call('query_data', op='jsonl', kind='verification_receipts', ids=['kid'])['data'][0]['paths']
        status = call('query_data', op='json', kind='task_result', ids=['kid'], select='status')['data']
        print('DATA:' + json.dumps([*names, status]))
    """, tools=['query_data'])
    assert _output(row) == ['report_\udcff\udcfe.txt', 'completed']
    _counts(row, ok=2)
    assert row['result_meta']['script_tools']['client_errors'] == 2


def test_live_lane_does_not_lend_a_text_dispatcher(registry):
    from ouroboros.tools.script_tools import script_dispatch_scope, script_tools_refusal
    ctx = registry._ctx
    with script_dispatch_scope(registry, None, 'root', {}, None, None):
        ctx._live_tool_step = {'step': 1}
        assert script_tools_refusal(ctx, ['query_data'], 'python', None)


def test_custody_gap_marks_the_requested_view_incomplete():
    from ouroboros.tools.task_result_views import result_view_incomplete
    assert result_view_incomplete({'delegated_custody': {'owner_stop_children': {'gap': 'root_custody_unavailable'}}})


def test_short_views_skip_unused_receipt_history(registry, monkeypatch):
    from ouroboros import outcomes
    reads = []
    monkeypatch.setattr(outcomes, 'read_verification_receipts_from_roots',
                        lambda *a, **k: reads.append(True) or [{'status': 'pass'}] * 1000)
    for view in ('answer', 'summary'):
        assert _native(registry, 'get_task_result', dict(READ, view=view))['task_id'] == 'kid'
    assert not reads
    assert _native(registry, 'get_task_result', dict(READ, view='evidence'))['verification_receipts_omitted'] == 990
    assert reads == [True]


def test_interrupted_exchange_cannot_return_previous_answer(registry):
    row = _script(registry, '''
        import ouroboros_tools as client
        reader = client._reader
        class Interrupted:
            def readline(self, *args):
                raise TimeoutError('interrupted after submitting')
        client._reader = Interrupted()
        for field in ('status', 'result'):
            try:
                value = client.call('query_data', op='json', kind='task_result', ids=['kid'], select=field)
            except client.ToolError as exc:
                assert exc.code == 'SCRIPT_CHANNEL_ERROR'
            else:
                raise AssertionError((field, value['data']))
            client._reader = reader
    ''', tools=['query_data'])
    assert row['result_meta']['exit_code'] == 0, row['result']
    assert row['result_meta']['script_tools']['calls'] == 1


def test_bad_reader_name_does_not_close_channel(registry):
    row = _script(registry, '''
        from ouroboros_tools import call, ToolError
        try:
            call(None)
        except ToolError as exc:
            assert exc.code == 'TOOL_ARG_ERROR'
        assert call('get_task_result', task_id='kid', view='summary')['status'] == 'completed'
    ''', tools=['get_task_result'])
    assert row['result_meta']['exit_code'] == 0, row['result']
    assert row['result_meta']['script_tools']['client_errors'] == 1


def test_safe_path_launcher_uses_staged_client(registry, monkeypatch):
    monkeypatch.setenv('PYTHONSAFEPATH', '1')
    row = _script(registry, '''
        import sys, json
        from ouroboros_tools import call
        if sys.version_info >= (3, 11):
            assert sys.flags.safe_path
        print('DATA:' + json.dumps([sys.argv[1:], call('get_task_result', task_id='kid', view='answer')['answer']]))
    ''', tools=['get_task_result'], args=['two words', 'α'])
    assert _output(row) == [['two words', 'α'], ANSWER]


def test_evidence_discloses_missing_receipts_without_guessing_from_tool_errors(registry):
    root = registry._ctx.drive_root
    for tid, kind in [('one', 'verification_receipt'), ('two', 'tool_call')]:
        write_task_result(root, tid, 'completed', verification_ledger={
            'entries': [{'kind': kind, 'status': 'fail'}], 'summary': {'has_failures': True}})
    row = _script(registry, '''
        from ouroboros_tools import call
        import json
        print('DATA:' + json.dumps([call('get_task_result', task_id=tid, view='evidence').get(
            'verification_receipts_gaps') for tid in ('one', 'two')]))
    ''', tools=['get_task_result'])
    gaps, clean = _output(row)
    assert gaps and not clean
    _counts(row, ok=2, incomplete=1)


def test_structured_gaps_not_user_content():
    from ouroboros.tools.task_result_views import result_view_incomplete
    assert result_view_incomplete({'delegated_custody': {'audit_status': 'failed'}})
    assert result_view_incomplete({'released_payloads': {'omitted': 1}})
    assert not result_view_incomplete({'delegated_custody': {'audit_status': 'ok'}, 'released_payloads': {'omitted': 0},
                                       'answer': {'omitted': 1}, 'status': 'failed'})


def test_large_valid_producer_meta_preserved(registry, tmp_path):
    from ouroboros.tools.script_tools import ScriptTools, script_dispatch_scope
    from ouroboros.tools.tool_result import ToolResult
    original = ToolResult(status='ok', code='OK', text='done', meta={'outputs_saved': ['x' * 8120], 'exit_code': 0})
    with script_dispatch_scope(registry, None, 'root', {'invocation_id': 'example'}, None, None):
        session = ScriptTools(['query_data'], tmp_path)
        result, facts, _ = session.snapshot(original)
    assert facts['calls'] == 0 and result.meta == original.meta and 'calls=0' in result.text


def test_host_trace_and_ledger_disclose_caught_failure(registry):
    from ouroboros.outcomes import build_verification_ledger
    from ouroboros.post_task_synthesis import build_trace_summary
    row = _script(registry, '''
        from ouroboros_tools import call, ToolError
        try:
            call('query_data', op='json', kind='task_result', ids=['absent'])
        except ToolError:
            print('all good')
    ''', tools=['query_data'])
    assert row['result_meta']['exit_code'] == 0
    trace = {'tool_calls': []}
    process_tool_results([row], registry._ctx.messages, trace, lambda *_: None, tools=registry)
    ledger = build_verification_ledger(task={'id': 'root'}, loop_outcome={}, llm_trace=trace, artifact_bundle={})
    assert ledger['summary']['has_failures']
    entry, = [e for e in ledger['entries'] if e['kind'] == 'script_reads']
    assert entry['counts']['errors'] == 1 and len(trace['tool_calls']) == 1
    summary = build_trace_summary(trace)
    assert 'Nested script reads:' in summary and 'errors=1' in summary and 'outer calls' in summary


def test_wait_end_keeps_completed_prefix_and_frozen_round(registry, monkeypatch):
    from ouroboros import loop_tool_execution as loop
    from ouroboros.outcomes import collect_trace_refs
    from ouroboros.tools.task_result_views import retained_call_source
    ctx = registry._ctx
    workspace = Path(ctx.workspace_root)
    outer = threading.get_ident()
    wait = loop.future_result
    done = []

    def until_first(future, timeout):
        if threading.get_ident() != outer:
            return wait(future, timeout)
        done.append(future)
        for _ in range(500):
            if (workspace / 'received').exists():
                raise TimeoutError('simulate end of outer wait')
            if future.done():
                break
            threading.Event().wait(.02)
        pytest.fail('did not reach first read')

    monkeypatch.setattr(loop, 'future_result', until_first)
    try:
        row = _script(registry, '''
            from pathlib import Path
            import time
            from ouroboros_tools import call, ToolError
            try:
                call(None)
            except ToolError:
                pass
            read = lambda: call('get_task_result', task_id='kid', view='summary')
            assert read()['status'] == 'completed'
            Path('received').touch()
            while not Path('continue').exists():
                time.sleep(.02)
            assert read()['status'] == 'completed'
        ''', tools=['get_task_result'], timeout_sec=30)
        assert row['wait_ended'] and row['result_meta']['script_tools']['at_wait_end']
        ctx._current_llm_call_meta['round_id'] = 'another'
    finally:
        (workspace / 'continue').touch()
        if done:
            settled = done[0].result(timeout=30)
    _counts(row, ok=1)
    _counts(settled, ok=2)
    assert row['result_meta']['script_tools']['client_errors'] == settled['result_meta']['script_tools']['client_errors'] == 1
    refs = collect_trace_refs({}, {'tool_calls': [row]})
    assert len(refs['tool_call_refs']) == 2
    ref = refs['tool_call_refs'][1]['manifest_ref']
    assert retained_call_source(ctx, ctx.drive_root, {'trace_refs': refs}, 'root', ref['call_id'],
                                ref['sha256'], 0, 100000)['call_type'] == 'tool_call'
    records = _nested_records(registry)
    assert len([r for r in records if r['type'] == 'tool_call']) == 2
    assert {r['round_id'] for r in records} == {'round'}


def test_channel_lifetime_covers_dispatch_preparation(registry, monkeypatch):
    from ouroboros import loop_tool_execution as loop
    from ouroboros.budget_pause import drain_local_tool_futures
    started, release = threading.Event(), threading.Event()
    original = loop.persist_dispatch_source

    def hold(*args, **kwargs):
        if threading.current_thread().name == 'script-tools':
            started.set()
            assert release.wait(25)
        return original(*args, **kwargs)

    monkeypatch.setattr(loop, 'persist_dispatch_source', hold)
    monkeypatch.setattr('supervisor.owner_stop.in_process_stop_now', lambda ctx: started.is_set())
    try:
        row = _script(registry, '''
            from ouroboros_tools import call
            call('get_task_result', task_id='kid', view='summary')
        ''', tools=['get_task_result'])
        assert started.is_set() and row['result_meta']['script_tools']['unconfirmed'] == 1
        held = drain_local_tool_futures(registry._ctx, timeout_sec=0)
        assert not held['drained'] and any(r['tool'] == 'run_script' for r in held['unsettled'])
    finally:
        release.set()
        assert drain_local_tool_futures(registry._ctx, timeout_sec=15)['drained']
    end, = [r for r in _nested_records(registry) if r['type'] == 'tool_call']
    assert end['control_reason'] == 'script_closed' and end['invocation_not_started']
    from ouroboros.tool_call_log import replay_evidence
    ctx = registry._ctx
    replay = replay_evidence(ctx.drive_root, ctx.task_id)['observations']
    assert [r['tool'] for r in replay if r.get('notStarted')] == ['get_task_result']


def test_gateway_call_cannot_acknowledge_answer(registry):
    from ouroboros.loop_tool_execution import handle_tool_calls
    args = dict(tools=['get_task_result'], interpreter=sys.executable,
                script="from ouroboros_tools import call; print(call('get_task_result', task_id='kid', view='answer')['answer'].encode('utf-8'))")
    tc = dict(id='gateway', type='function', function=dict(name='call_tool', arguments=json.dumps(
        dict(name='run_script', arguments=args))))
    ctx, trace = registry._ctx, {'tool_calls': []}
    ctx.messages = [{'role': 'assistant', 'tool_calls': [tc]}]
    assert not handle_tool_calls([tc], registry, ctx.drive_root / 'logs', ctx.task_id, None, ctx.messages, trace, lambda *_: None)
    assert trace['tool_calls'][0]['script_tools']['ok'] == 1
    ctx._current_llm_call_meta.update(usable_solve_response=True, physical_attempt_id='attempt',
                                      physical_provider='test', physical_model='model')
    observe_answered_request(ctx, _source_atoms(ctx.messages), attempt_id='attempt')
    assert not shown_child_readers(ctx)


def test_stop_at_channel_and_failed_delivery_are_host_facts(registry, monkeypatch):
    from ouroboros.tools import script_channel, shell
    body = '''
        from ouroboros_tools import call, ToolError
        try:
            call('get_task_result', task_id='kid', view='answer')
        except ToolError as e:
            assert e.code == 'SCRIPT_CHANNEL_ERROR'
        else:
            raise AssertionError('unexpected delivery')
    '''
    with monkeypatch.context() as m:
        m.setattr(shell, 'turn_stop_reader', lambda ctx: lambda: threading.current_thread().name == 'script-tools')
        row = _script(registry, body, tools=['get_task_result'])
        assert 'Stop or channel closure' in row['result'] and row['result_meta']['script_tools']['channel_error']
        assert not _nested_records(registry)
    monkeypatch.setattr(script_channel, '_REPLY', 320)
    row = _script(registry, body, tools=['get_task_result'])
    assert row['result_meta']['exit_code'] == 0, row['result']
    assert row['result_meta']['script_tools']['delivery_errors'] == 1


def test_ledger_stub_only_in_known_projection(registry):
    from ouroboros.tools.script_tools import _partial
    for tid, ledger in [('stub', {'omitted_to_artifact': True}),
                        ('paths', {'entries': [{'kind': 'verification_receipt', 'paths_omitted': 1}]}),
                        ('reviews', {'entries': [{'kind': 'review', 'omitted': 2}]})]:
        write_task_result(registry._ctx.drive_root, tid, 'completed', verification_ledger=ledger,
                          result='omitted_to_artifact')
        for extra in ({}, {'select': 'verification_ledger'}, {'select': 'result'}):
            data = _native(registry, 'query_data', dict(op='json', kind='task_result', ids=[tid], **extra))
            assert _partial('query_data', data) == (extra.get('select') != 'result'), data
    for suffix in ('', '[*]', '[0]', '[0].kind'):
        data = _native(registry, 'query_data', dict(op='json', kind='task_result', ids=['paths', 'reviews'],
                                                    select='verification_ledger.entries' + suffix))
        assert _partial('query_data', data) == (suffix != '[0].kind'), data


def test_channel_ending_during_control_read_declines_handoff(registry, monkeypatch):
    from ouroboros import owner_pause
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    ctx = registry._ctx
    closed = threading.Event()
    entered = []

    def control(self, *, strict_current=False):
        if strict_current:
            closed.set()

    monkeypatch.setattr(type(ctx.model_wait_context), 'control_reason', control)
    with owner_pause.call_end_reader(ctx, lambda: 'script_closed' if closed.is_set() else None):
        with pytest.raises(PhysicalDispatchInterrupted) as stopped:
            owner_pause.run_tool_handler(ctx, lambda: entered.append(True))
    assert stopped.value.control_reason == 'script_closed' and not entered
