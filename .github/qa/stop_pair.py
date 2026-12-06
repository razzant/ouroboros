"""Observe and export only the synthetic B5/B7 pair; never change a pytest result."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from math import isfinite
from pathlib import Path
import json
import os
import re
import time

# CostMeter replaces module aliases; these closures keep the raw doors.
def _raw_doors(open_file=open, decode=json.loads, encode=json.dumps):
    def read(path):
        with open_file(path, 'r', encoding='utf-8') as stream:
            return decode(stream.read())

    def append(path, row):
        with open_file(path, 'a', encoding='utf-8') as stream:
            stream.write(encode(row, sort_keys=True, allow_nan=False) + '\n')

    return read, append


_read, _append = _raw_doors()
_mono = time.monotonic
_wall = time.time
RESPONSE = ('ok', 'task_id', 'status', 'cascade', 'cancel_state', 'reason_code', 'request_id', 'stop_policy')
INTENT = ('task_id', 'scope', 'state', 'requested_at', 'request_id', 'generation', 'source')
SQL = {'connect', 'statements', 'begins', 'commits', 'writes', 'vm_steps', 'task_body_reads', 'usage_row_reads'}
STOP = 'D:cancel_intent_sweep:'
B7 = ('first', 'rest', 'unrelated', 'money', 'drive', 'work')
REQUIRED = {('B5', 'response'), ('B5', 'after')} | {(STOP+p, e) for p in B7 for e in ('before', 'after')}
CANCEL_TASKS = {'cur-pend-root', 'cur-pend-child', 'cur-cancel-me'}
DELIVERY_TASKS = CANCEL_TASKS | {'cur-owes-delivery', 'cur-owes-projection', 'cur-run-root', 'cur-run-child',
                                'cur-run-p1', 'cur-paused-root', 'cur-asks-later'}
MISSING = {'absent', 'unreported_shape'}
CODE = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}\Z')
REQUEST_ID = re.compile(r'ci_[0-9a-f]{12}\Z')
ISO_UTC = re.compile(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)\Z')
CALLERS = re.compile(r'(?:[A-Za-z0-9_.<>]+ <- )*[A-Za-z0-9_.<>?]+\Z')
EVENTS = 'stop-pair-events.jsonl'
PHASES = 'pytest-phases.jsonl'
_started = set()
_entered = []
_b5 = None


def _record(filename, row):
    path = os.environ.get('OUROBOROS_TEST_EVIDENCE_ROOT')
    if path:
        try:
            _append(Path(path) / filename, row)
        except (OSError, ValueError):
            pass  # independently checked by export; never replace the test outcome


def emit(k, kind, **fields):
    _record(EVENTS, dict(k=k, kind=kind, **fields))


def entered(phase):
    _entered.append(phase)


def is_b7(phase):
    return (isinstance(phase, str) and phase.startswith(STOP)
            and (phase[len(STOP):] in B7 or re.fullmatch(r'settle[1-9][0-9]?', phase[len(STOP):]) is not None))


def count(value):
    return type(value) is int and value >= 0


def picked(row, keys):
    def valid(key, value):
        if value is None or isinstance(value, str) and value in MISSING:
            return True
        if key in {'ok', 'cascade'}:
            return type(value) is bool
        if key == 'generation':
            return count(value)
        if not isinstance(value, str):
            return False
        if key == 'task_id':
            return value in CANCEL_TASKS
        if key == 'request_id':
            return bool(REQUEST_ID.fullmatch(value))
        if key == 'requested_at':
            return bool(ISO_UTC.fullmatch(value))
        return bool(CODE.fullmatch(value))

    return {key: (row[key] if valid(key, row[key]) else 'unreported_shape') if key in row else 'absent'
            for key in keys}


def registry(root, name):
    try:
        document = _read(root / 'state' / name)
    except FileNotFoundError:
        return 'file_absent', None
    except (OSError, ValueError):
        return 'unreadable', None
    return ('read', document) if isinstance(document, dict) else ('unreadable', None)


def delivery_id(task_id, value):
    return value if re.fullmatch(f'final:{task_id}:[0-9a-f]{{16}}', value) else 'unreported_shape'


def projection(root, now):
    intent_state, document = registry(root, 'cancel_intents.json')
    intents = None
    if document is not None:
        rows = document.get('intents')
        if rows is None:
            intent_state = 'intents_member_absent'
        elif isinstance(rows, dict):
            intents = []
            for key in sorted(CANCEL_TASKS & rows.keys()):
                row = rows[key]
                if not isinstance(row, dict):
                    intent_state = 'partial_unreadable_rows'
                    intents.append(dict(key=key, state='unreadable_row'))
                    continue
                entity = picked(row, INTENT)
                try:
                    age = now - datetime.fromisoformat(entity['requested_at'].replace('Z', '+00:00')).timestamp()
                except (AttributeError, ValueError, OverflowError, OSError):
                    age = None
                intents.append(dict(key=key, age_at_snapshot_s=age, **entity))
        else:
            intent_state = 'intents_member_unreadable'

    delivery_state, document = registry(root, 'terminal_deliveries.json')
    deliveries = None
    if document is not None:
        pending, delivered = document.get('pending'), document.get('delivered', [])
        if pending is None:
            delivery_state = 'pending_member_absent'
        elif (not isinstance(pending, dict) or not isinstance(delivered, list)
              or not all(isinstance(item, str) for item in delivered)):
            delivery_state = 'pending_or_delivered_unreadable'
        else:
            sent = set(delivered)
            deliveries = []
            for did, row in sorted(pending.items()):
                if not isinstance(row, dict):
                    delivery_state = 'partial_unreadable_rows'
                    continue
                tid = row.get('task_id')
                if (isinstance(tid, str) and tid in DELIVERY_TASKS
                        and (did not in sent or row.get('terminal_projection_token'))):
                    deliveries.append(dict(task_id=tid, delivery_id=delivery_id(tid, did),
                                           already_delivered=did in sent,
                                           terminal_projection_owed=bool(row.get('terminal_projection_token'))))
    return dict(intent_registry=intent_state, intents=intents,
                delivery_registry=delivery_state, pending=deliveries)


def counters(summary):
    return dict(counts={name: n for name, n in summary['counts'].items() if count(n) and (
        name in SQL or name.partition(':')[0] in SQL and name.partition(':')[2] in {'current', 'dialog', 'usage', 'other'})},
                callers={name: n for name, n in summary['callers'].items() if count(n)
                         and name.partition(' <- ')[0] in SQL and len(name) <= 1000 and CALLERS.fullmatch(name)})


def observe(boundary, k, root, phase, range_edge, *, response=None, **fields):
    # No application readers or connections. Use real time, outside the measured tag.
    token = boundary.set('QA:stop-pair')
    try:
        now, wall = _mono(), _wall()
        scratch = os.environ.get('OUROBOROS_TEST_TEMP_ROOT')
        if not scratch or not root.is_relative_to(Path(scratch)) or root == Path(scratch):
            emit(k, 'observer_gap', phase=phase, edge=range_edge, error_type='not_synthetic_root')
            return
        fields.update(projection(root, wall))
        if response is not None:
            try:
                payload = response.json()
                body_state = 'object' if isinstance(payload, dict) else 'non_object'
            except (ValueError, UnicodeError):
                payload, body_state = None, 'non_json'
            fields.update(status=response.status_code, body_state=body_state,
                          body=picked(payload if isinstance(payload, dict) else {}, RESPONSE))
        emit(k, 'snapshot', phase=phase, edge=range_edge, snapshot_at_unix_s=wall,
             elapsed_after_b5_s=None if _b5 is None else now - _b5, **fields)
    except Exception as exc:
        emit(k, 'observer_gap', phase=phase, edge=range_edge, error_type=type(exc).__name__)
    finally:
        boundary.reset(token)


def b5_response(boundary, k, root, response):
    global _b5
    _b5 = _mono()
    entered('B5')
    observe(boundary, k, root, 'B5', 'response', response=response)


def b5_counts(boundary, k, summary):
    token = boundary.set('QA:stop-pair')
    try:
        emit(k, 'b5_counts', phase='B5', edge='after', sql=counters(summary))
    except Exception as exc:
        emit(k, 'observer_gap', phase='B5', edge='after', error_type=type(exc).__name__)
    finally:
        boundary.reset(token)


def driver_written(k, result):
    # Independent of snapshot writes: entries at the driver boundaries and original _mark after drain.
    # Called only after the normal measured.json write, even if drive() then raises in pytest setup.
    marked = [p for p in result.get('marks', {}) if p == 'B5' or is_b7(p)]
    emit(k, 'driver_return', entered=list(_entered), marked=marked, reported_errors=len(result['errors']))


def pytest_fixture_setup(fixturedef, request):
    module = getattr(fixturedef.func, '__module__', '')
    if module not in {'tests.test_cost_contract', 'test_cost_contract'}:
        return None
    stage = fixturedef.argname
    k = 1 if stage in {'built_small', 'small'} else getattr(request, 'param', 0) if stage == 'measured' else 0
    if k in {1, 30}:
        _started.add(k)
        emit(k, 'native_fixture_enter', stage=stage)
    return None


def pytest_sessionfinish(session, exitstatus):
    # A setup failure can suppress native k30. This is a driver observation, not a pytest result.
    if exitstatus != 1 or _started != {1}:
        return
    from tests._stand_cache import measuring

    emit(30, 'diagnostic_fixture_enter', reason='native_k30_unreached')
    try:
        with measuring(30):
            pass
    except Exception as exc:
        emit(30, 'diagnostic_fixture_exit', outcome='failed', error_type=type(exc).__name__)
    else:
        emit(30, 'diagnostic_fixture_exit', outcome='observed')
    # Do not change session.exitstatus.


TESTS = {
    'test_b5_stop_of_a_tree_is_flat': 'k30',
    'test_b7_each_duty_rests_on_its_second_pass': 'k30-cancel_intent_sweep',
    'test_b7_each_duty_works_again_when_its_input_changes': 'k30-cancel_intent_sweep',
}
ACTIVITY_TEST = 'test_b7_each_duty_costs_the_same_after_unrelated_activity'


def public_phase(row):
    if set(row) != {'nodeid', 'phase', 'outcome'} or not all(isinstance(x, str) for x in row.values()):
        return False
    name, opening, params = row['nodeid'].removeprefix('tests/test_cost_contract.py::').partition('[')
    if not row['nodeid'].startswith('tests/test_cost_contract.py::') or not opening or not params.endswith(']'):
        return False
    parts = sorted(params[:-1].split('-'))  # pytest can order fixture and own parameters differently
    if name == ACTIVITY_TEST:
        matched = any(parts == sorted(['k30', 'cancel_intent_sweep', p]) for p in ('unrelated', 'money', 'drive'))
    else:
        matched = name in TESTS and parts == sorted(TESTS[name].split('-'))
    return (matched and row['phase'] in {'setup', 'call', 'teardown'}
            and row['outcome'] in {'passed', 'failed', 'skipped', 'xfailed', 'xpassed'})


def pytest_runtest_logreport(report):
    outcome = report.outcome
    if hasattr(report, 'wasxfail'):
        outcome = {'skipped': 'xfailed', 'passed': 'xpassed'}.get(outcome, outcome)
    row = dict(nodeid=report.nodeid, phase=report.when, outcome=outcome)
    if public_phase(row):
        _record(PHASES, row)


def _number(value):
    return value is None or type(value) in {float, int} and isfinite(value)


def _sql_public(value):
    return set(value) == {'counts', 'callers'} and value == counters(value)


def public_event(row):
    """Recheck the writer's schema before carrying any bytes out of raw safe_test evidence."""
    k, kind = row['k'], row['kind']
    if type(k) is not int or k not in {1, 30}:
        return False
    keys = set(row) - {'k', 'kind'}
    if kind == 'native_fixture_enter':
        return keys == {'stage'} and row['stage'] in ({'built_small', 'small'} if k == 1 else {'measured'})
    if kind == 'diagnostic_fixture_enter':
        return k == 30 and keys == {'reason'} and row['reason'] == 'native_k30_unreached'
    if kind == 'diagnostic_fixture_exit':
        return k == 30 and (keys == {'outcome'} and row['outcome'] == 'observed'
                            or keys == {'outcome', 'error_type'} and row['outcome'] == 'failed'
                            and CODE.fullmatch(row['error_type']))
    if kind == 'driver_return':
        return (keys == {'entered', 'marked', 'reported_errors'} and count(row['reported_errors'])
                and all(isinstance(row[key], list) and all(p == 'B5' or is_b7(p) for p in row[key])
                        for key in ('entered', 'marked')))
    phase, edge = row['phase'], row['edge']
    keys -= {'phase', 'edge'}
    if not ((phase == 'B5' and edge in {'response', 'after'}) or (is_b7(phase) and edge in {'before', 'after'})):
        return False
    if kind == 'observer_gap':
        return keys == {'error_type'} and CODE.fullmatch(row['error_type'])
    if phase == 'B5' and edge == 'after':
        return kind == 'b5_counts' and keys == {'sql'} and _sql_public(row['sql'])
    if kind != 'snapshot':
        return False
    if phase == 'B5':
        keys -= {'status', 'body_state', 'body'}
        if not (type(row['status']) is int and 100 <= row['status'] <= 599
                and row['body_state'] in {'object', 'non_object', 'non_json'}
                and row['body'] == picked(row['body'], RESPONSE)):
            return False
    elif edge == 'after':
        keys -= {'sql', 'drain_delivery_wake_reads'}
        wake = row['drain_delivery_wake_reads']
        if not (_sql_public(row['sql']) and isinstance(wake, list) and len(wake) <= 3
                and all(type(item) is bool for item in wake)):
            return False
    return (keys == {'snapshot_at_unix_s', 'elapsed_after_b5_s', 'intent_registry', 'intents', 'delivery_registry', 'pending'}
            and _number(row['snapshot_at_unix_s']) and _number(row['elapsed_after_b5_s'])
            and PROJECTION_STATES.issuperset((row['intent_registry'], row['delivery_registry']))
            and (row['intents'] is None or isinstance(row['intents'], list) and all(_intent_public(r) for r in row['intents']))
            and (row['pending'] is None or isinstance(row['pending'], list) and all(_delivery_public(r) for r in row['pending'])))


PROJECTION_STATES = {'read', 'file_absent', 'unreadable', 'intents_member_absent', 'intents_member_unreadable',
                     'pending_member_absent', 'pending_or_delivered_unreadable', 'partial_unreadable_rows'}


def _intent_public(row):
    key = row['key']
    if key not in CANCEL_TASKS:
        return False
    return row == dict(key=key, state='unreadable_row') or (
        _number(row['age_at_snapshot_s']) and row == dict(key=key, age_at_snapshot_s=row['age_at_snapshot_s'],
                                                         **picked(row, INTENT)))


def _delivery_public(row):
    tid, did = row['task_id'], row['delivery_id']
    return (tid in DELIVERY_TASKS and did == delivery_id(tid, did)
            and set(row) == {'task_id', 'delivery_id', 'already_delivered', 'terminal_projection_owed'}
            and type(row['already_delivered']) is type(row['terminal_projection_owed']) is bool)


def read_checked(path, check):
    """Keep only complete, validated lines. A missing or torn log is a coverage gap."""
    try:
        with path.open('rb') as stream:
            raw = stream.read(4 * 1024 * 1024 + 1)
    except FileNotFoundError:
        return [], 'absent', 0
    except OSError:
        return [], 'unreadable', 0
    if len(raw) > 4 * 1024 * 1024:
        return [], 'oversize', 0
    rows, rejected = [], 0
    for line in raw.splitlines(keepends=True):
        try:
            record = json.loads(line)
            if not line.endswith(b'\n') or not isinstance(record, dict) or not check(record):
                raise ValueError('not a public row')
            rows.append(record)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            rejected += 1
    return rows, 'read', rejected


def coverage(k, events, log_ok):
    rows = [r for r in events if r['k'] == k]
    footers = [r for r in rows if r['kind'] == 'driver_return']
    starts = [r['stage'] for r in rows if r['kind'] == 'native_fixture_enter']
    diagnostic = [r['outcome'] for r in rows if r['kind'] == 'diagnostic_fixture_exit']
    diagnostic_start = any(r['kind'] == 'diagnostic_fixture_enter' for r in rows)
    mode = ('conflict' if starts and diagnostic_start else 'native' if starts else 'diagnostic' if diagnostic_start
            else 'not_observed')
    expected = None
    consistent = False
    if len(footers) == 1:
        entry, marked = (footers[0][name] for name in ('entered', 'marked'))
        expected = Counter((p, 'response' if p == 'B5' else 'before') for p in entry)
        expected.update((p, 'after') for p in marked)
        consistent = (len(entry) == len(set(entry)) and len(marked) == len(set(marked)) and set(marked) <= set(entry))
    observed = Counter((r['phase'], r['edge']) for r in rows if r['kind'] in {'snapshot', 'b5_counts'})
    gaps = [(r['phase'], r['edge']) for r in rows if r['kind'] == 'observer_gap']
    registry_gaps = [[r['phase'], r['edge'], key, r[key]] for r in rows if r['kind'] == 'snapshot'
                     for key in ('intent_registry', 'delivery_registry') if r[key] != 'read']
    missing = None if expected is None else sorted((expected - observed).elements())
    extra = None if expected is None else sorted((observed - expected).elements())
    covered = log_ok and consistent and mode in {'native', 'diagnostic'} and not (missing or extra or gaps)
    unavailable = sorted(REQUIRED - observed.keys())
    return dict(mode=mode, native_fixture_stages=starts, diagnostic_exit=diagnostic,
                written_driver_reports=len(footers), driver_reported_errors=[r['reported_errors'] for r in footers],
                required=len(REQUIRED), required_not_observed=unavailable,
                expected_reached=None if expected is None else expected.total(), observed=observed.total(),
                missing_reached=missing, extra_observations=extra, explicit_gaps=gaps, registry_gaps=registry_gaps,
                reached_capture_complete=covered, full_required_coverage=covered and not unavailable)


ARM_HEADS = {'base': '34c0ac3f4e47e11b68de98d42a46414832f888c9', 'product': '17f8da98274cbc374448b0870a0fac6fa5e69661'}
OVERLAY = ''.join(r'tests/' + name + r'\.py [0-9a-f]{64}\n'
                  for name in ('_cost_driver', 'test_cost_contract', '_qa_stop_pair'))


def export(raw, public):
    # The uploader sees only this new tree; never give it raw stdout, JUnit, SQL, or paths.
    public.mkdir()
    result = {}
    for arm, head in ARM_HEADS.items():
        source, dest = raw / arm, public / arm
        dest.mkdir()
        for name, pattern in (('product-head.txt', head + '\n'), ('overlay.sha256', OVERLAY),
                              ('exit.txt', r'[0-9]{1,3}\n')):
            try:
                with (source / name).open('rb') as stream:
                    text = stream.read(512).decode('ascii')
                if re.fullmatch(pattern, text):
                    (dest / name).write_text(text, encoding='ascii')
            except (OSError, UnicodeError):
                pass
        runs = sorted(p for p in source.glob('run-*') if p.is_dir())
        if len(runs) == 1:
            events, state, rejected = read_checked(runs[0] / EVENTS, public_event)
            phases, phase_state, phase_rejected = read_checked(runs[0] / PHASES, public_phase)
        else:
            events, phases, rejected, phase_rejected = [], [], 0, 0
            state = phase_state = 'no_run' if not runs else 'ambiguous_runs'
        for filename, rows in ((EVENTS, events), (PHASES, phases)):
            if rows:
                (dest / filename).write_text(''.join(json.dumps(r, sort_keys=True, allow_nan=False) + '\n' for r in rows),
                                             encoding='utf-8')
        exit_path = dest / 'exit.txt'
        result[arm] = dict(safe_test_exit=int(exit_path.read_text()) if exit_path.exists() else None,
                           event_log=state, rejected_event_rows=rejected, pytest_phase_log=phase_state,
                           rejected_pytest_rows=phase_rejected,
                           observed_setup_errors=sum(r['phase'] == 'setup' and r['outcome'] == 'failed' for r in phases),
                           observed_calls=sum(r['phase'] == 'call' for r in phases),
                           k={k: coverage(k, events, state == 'read' and rejected == 0) for k in (1, 30)})
    (public / 'completeness.json').write_text(json.dumps(result, sort_keys=True, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    import sys

    if len(sys.argv) != 4 or sys.argv[1] != 'export':
        raise SystemExit('usage: stop_pair.py export RAW_DIR PUBLIC_DIR')
    export(Path(sys.argv[2]), Path(sys.argv[3]))
