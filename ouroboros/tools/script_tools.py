"""One Python script's borrowed, read-only calls. Only the text loop lends its dispatcher.

The child gets a JSON projection of the producer's answer, not the ToolResult
or its delivery capabilities. The host owns the summary, even on script errors.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import time
from dataclasses import replace

from ouroboros.tools.tool_result import ToolResult

_BINDING = contextvars.ContextVar('script_dispatch', default=None)
READERS = ('get_task_result', 'query_data')


@contextlib.contextmanager
def script_dispatch_scope(registry, logs, task_id, invocation, timeout_for, execute):
    """The ordinary single-call executor, never the loop's batch/delivery step."""
    token = _BINDING.set((registry, logs, task_id, invocation, timeout_for, execute))
    try:
        yield
    finally:
        _BINDING.reset(token)


def script_tools_refusal(ctx, names, family, executor):
    from ouroboros import work_domain

    if (not isinstance(names, list) or not names or any(name not in READERS for name in names)
            or len(set(names)) != len(names)):
        return 'tools needs a nonempty list of distinct names from get_task_result and query_data.'
    if family != 'python' or work_domain.managed() or (executor is not None and executor.kind != 'local'):
        return 'tools requires local Python, not a remote or managed executor.'
    binding = _BINDING.get()
    if not binding or binding[0]._ctx is not ctx or not binding[2] or getattr(ctx, '_live_tool_step', None):
        return 'tools needs a text task with a bound loop dispatcher.'
    return ''


def _allowed(name, args):
    if name == 'get_task_result':
        return (args.keys() <= {'task_id', 'view', 'presence_scope'}
                and args.get('view') in ('answer', 'summary', 'evidence'))
    return (args.keys() <= {'op', 'kind', 'ids', 'select', 'filter', 'tail', 'max_bytes', 'child_task_id'}
            and (args.get('op'), args.get('kind')) in (
                ('json', 'task_result'), ('jsonl', 'verification_receipts')))


def _partial(name, data):
    from ouroboros.tools.task_result_views import ledger_incomplete, result_view_incomplete
    # Only the host's envelope, not arbitrary fields of a selected document.
    if name == 'query_data':
        source = data['source']
        if data.get('cut') or source.get('scan_truncated') or source.get('gaps'):
            return True
        if source.get('kind') != 'task_result':
            return False
        values = data['data'].values() if len(source['ids']) > 1 else [data['data']]
        return any(ledger_incomplete(value, selection=source.get('select') or '') for value in values)
    return result_view_incomplete(data)


def interrupted_script(row, invocation):
    """Keep the batch's interruption warning, plus what the program had already done."""
    if facts := (invocation or {}).get('script_interrupted'):
        note, observed, logged_args, trace = facts
        row['result'] += '\n' + note
        # A control owns the interruption, not the process exit or the outputs already captured.
        row['result_meta'] = {**observed, **row['result_meta']}
        # This replacement has no ToolResult. Its checkpoint must not call a caught interruption a success.
        row['result_meta'].pop('tool_result_status', None)
        row['args_for_log'] = logged_args
        row['trace_ref'] = trace
    return row


class ScriptTools:
    def __init__(self, names, directory):
        self.registry, self.logs, self.task_id, invocation, self.timeout_for, self.execute = _BINDING.get()
        self.parent = invocation['invocation_id']
        self.origin = {k: invocation[k] for k in ('invocation_id', 'task_attempt', 'execution_id', 'llm_call_id', 'round_id') if k in invocation}
        self.lock = threading.Lock()
        self.refs = []
        self.metrics = []
        self.allowed = frozenset(names)
        self.directory = directory
        self.counts = dict(calls=0, ok=0, blocked=0, errors=0, incomplete=0, audit_gaps=0)
        self.problem = ''
        self.channel = None
        self.control = None
        self.closed = False
        invocation['script_session'] = self

    def launcher(self):
        # Import (and consume the one-use channel credential) before the program runs.
        path = self.directory / 'launch.py'
        path.write_text('''import importlib.util, os, runpy, sys
client = os.path.join(os.path.dirname(__file__), 'ouroboros_tools.py')
spec = importlib.util.spec_from_file_location('ouroboros_tools', client)
module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name='__main__')
''', encoding='utf-8')
        return str(path)

    @contextlib.contextmanager
    def open(self, timeout, stop):
        from ouroboros.tools.script_channel import script_channel
        self.deadline = time.monotonic() + timeout
        channel = None
        try:
            with script_channel(self.directory, self.dispatch, stop) as channel:
                self.channel = channel
                try:
                    yield channel.env
                finally:
                    self.closed = True
        finally:
            with self.lock:
                self.problem = channel.problem if channel else 'Channel did not open.'
                for field in ('client_errors', 'delivery_errors'):
                    if value := getattr(channel, field, 0):
                        self.counts[field] = value
                self.channel = None

    def dispatch(self, name, args):
        from ouroboros.llm_attempt import refused_by_own_window
        from ouroboros.model_wait import ModelWaitInterrupted, typed_model_control
        from ouroboros.owner_pause import OwnerPauseRefused
        from ouroboros.usage_accounting import UsageAccountingError

        with self.lock:
            self.counts['calls'] += 1
        observed = {}
        reply = None
        try:
            reply = self._read(name, args, observed)
        except (OwnerPauseRefused, ModelWaitInterrupted, UsageAccountingError) as exc:
            self.closed = True
            if (getattr(exc, 'control_reason', '') == 'script_closed'
                    or refused_by_own_window(exc, own_window_spent=time.monotonic() >= self.deadline)):
                reply = dict(status='timeout', code='TOOL_TIMEOUT', message='Script time expired during dispatch.')
            else:
                # The nested admission can prove its own handler never entered. The script already ran.
                self.control = typed_model_control(exc)
                self.control.invocation_not_started = self.control.effect_not_started = False
                # The outer loop owns this control. End the exchange without reporting a transport fault.
        except Exception as exc:
            # A damaged reply or a failed submission is never an empty set of records.
            observed['gap'] = True
            reply = dict(status='error', code='EXECUTOR_ERROR', message=type(exc).__name__)
        finally:
            # One atomic publication; a timeout snapshots the completed prefix without waiting for I/O.
            with self.lock:
                if metric := observed.get('metric'):
                    self.metrics.append(metric)
                if ref := observed.get('ref'):
                    self.refs.append(ref)
                self.counts['audit_gaps'] += int(bool(observed.get('gap')))
                self.counts['incomplete'] += int(bool(observed.get('partial')))
                if reply is not None and not (metric and metric.get('wait_ended_invocation_id')):
                    self.counts[{'ok': 'ok', 'blocked': 'blocked'}.get(reply['status'], 'errors')] += 1
        return reply

    def _admission(self, refusal):
        # Preparing the dispatch record or waiting for the worker may outlive the script.
        if refusal is None and (self.closed or time.monotonic() >= self.deadline):
            from ouroboros.llm_attempt import PhysicalDispatchInterrupted
            ended = PhysicalDispatchInterrupted('script_closed')
            ended.invocation_not_started = True
            raise ended
        return refusal

    def _read(self, name, args, observed):
        from ouroboros.model_wait import execution_deadline_scope, monotonic_now
        from ouroboros.owner_pause import call_end_reader
        from ouroboros.tool_call_log import append_failed, batch_member_settlement
        from ouroboros.tools.extension_dispatch import extension_call_scope

        refusal = None
        if name not in self.allowed or not _allowed(name, args):
            # Never log an unadmitted name as an invocation of that tool.
            name, args = 'script_tool_refusal', {'requested': name, 'arguments': args}
            refusal = ToolResult(status='blocked', code='ACCESS_BLOCKED', text=(
                'Outside this script’s tools or read modes. Use get_task_result with a short view or '
                'query_data for task_result JSON or verification_receipts JSONL, without save_as.'))
        tc = {'id': f"script_{self.parent}_{self.counts['calls']}", 'via': 'run_script',
              'function': {'name': name, 'arguments': json.dumps(args, allow_nan=False)}}
        slot = {}
        with extension_call_scope():
            limit = self.timeout_for(self.registry, name, args) if refusal is None else None
            remaining = self.deadline - time.monotonic()
            if self.closed or remaining <= 0:
                observed['gap'] = True  # expired before a dispatch record could be issued
                return dict(status='timeout', code='TOOL_TIMEOUT', message='Script channel closed.')
            # Text only. The caller context survives registry preparation up to the handler handoff.
            with execution_deadline_scope(monotonic_now() + remaining), call_end_reader(
                    self.registry._ctx, lambda: 'script_closed' if self.closed else None):
                metric = observed['metric'] = {'tool': name}
                try:
                    row = self.execute(self.registry, tc, self.logs, min(limit or remaining, remaining), self.task_id,
                                       slot=slot, script_call=(self.origin, lambda: self._admission(refusal)))
                except Exception as exc:
                    metric.update(batch_member_settlement(exc, started=getattr(exc, 'invocation_not_started', None) is not True))
                    raise
        metric.update(is_error=row['is_error'], status=row['result_meta']['status'])
        if row.get('wait_ended'):
            metric['wait_ended_invocation_id'] = slot['invocation']['invocation_id']
        inv = slot['invocation']
        observed['ref'] = row.get('trace_ref')
        log_key = 'wait_log' if row.get('wait_ended') else 'settlement_log'
        observed['gap'] = (inv.get('args_source_status') != 'ready' or not observed['ref']
                           or append_failed(inv.get('start_log', {})) or append_failed(inv.get(log_key, {})))
        result = row.get('tool_result')
        if not result or result.status == 'timeout':
            self.closed = True
            return dict(status='timeout', code='TOOL_TIMEOUT', message='Read not confirmed; channel closed.')
        if result.status != 'ok':
            return dict(status=result.status, code=result.code, message=result.text)
        data = json.loads(result.producer_text if result.producer_text is not None else result.text)
        if not isinstance(data, dict):
            raise ValueError('Expected an object from a structured reader')
        observed['partial'] = _partial(name, data)
        return dict(status='ok', code=result.code, data=data)

    def snapshot(self, prior, *, waiting=False):
        # Host counters live beside producer metadata, which may have no bytes left.
        with self.lock:
            counts, problem = dict(self.counts), self.problem
            if self.channel is not None:
                problem = self.channel.problem
                for field in ('client_errors', 'delivery_errors'):
                    if value := getattr(self.channel, field):
                        counts[field] = value
            trace = {'script_refs': list(self.refs), 'script_invocations': list(self.metrics)}
        if waiting:
            counts['at_wait_end'] = True
        if pending := counts['calls'] - sum(counts[k] for k in ('ok', 'blocked', 'errors')):
            counts['unconfirmed'] = pending
        summary = ', '.join(f'{key}={value}' for key, value in counts.items())
        note = f'[Host: script tools {self.parent}: {summary}. Program reads only.]'
        if pending or waiting or problem:
            note += ' Check tools.jsonl by parent_invocation_id before repeating the script; no automatic retry.'
        if problem:
            note += f' Channel: {problem}'
            counts['channel_error'] = True
        result = replace(prior, text=prior.text + '\n' + note, host_annotations=(*prior.host_annotations, note),
                         producer_text=prior.producer_text if prior.producer_text is not None else prior.text)
        return result, counts, trace


def script_snapshot(invocation, result, *, waiting=False):
    session = (invocation or {}).get('script_session')
    if session is None:
        return result, {}, {}, None
    result, counts, trace = session.snapshot(result, waiting=waiting)
    return result, {'script_tools': counts}, trace, session.control
