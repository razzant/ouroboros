"""One-shot observer for the two unchanged B2 k30 tests. No application imports."""

import io
import json
from pathlib import Path
import sys

MODULE = 'tests/test_cost_contract.py'
NODES = dict(zip((
    MODULE + '::test_b2_publication_to_dialogue_is_flat[k30]',
    MODULE + '::test_b2_publication_to_supervisor_ready_is_flat[k30]',
), ('B2_dialogue', 'B2_ready'), strict=True))
ARGS = ('-q', '-o', 'addopts=', '-m', 'scale and not integration', *NODES)
PHASES = ('setup', 'call', 'teardown')
OUTCOMES = ('passed', 'failed', 'skipped')
ASSERTIONS = (
    'missing_b2', 'missing_child_headers', 'child_header_contract',
    'response_parity', 'ordinary_growth', 'other_call_error',
)
# Fixed against the identical test_cost_contract.py blob in the two pinned trees.
LOCATIONS = ('root', 'archive', 'headless', 'task_drives', 'task_results', 'packs', 'execution', 'outside')
METADATA = ('stat', 'scandir', 'listdir', 'dir_entries', 'open', 'os_open', 'read_bytes')
WORK = (
    'connect', 'statements', 'begins', 'commits', 'writes', 'json_loads', 'json_chars', 'popen',
    'thread_start', 'lock_acquired', 'rows_decoded', 'network_refused', 'vm_steps',
    *(f'{kind}:{where}' for kind in ('connect', *METADATA) for where in LOCATIONS),
)
B2_EXTRA = ('usage_row_reads', 'task_body_reads', 'statements:usage')
HEADER_KEYS = (*METADATA, *WORK, 'read_bytes:fd', 'read_bytes:other')
HEADER_WINDOWS = ('stat', 'scandir', 'listdir', 'dir_entries', 'open', 'os_open', 'read_bytes:headless')
READER_PREFIXES = (
    ('usage_store', ('ouroboros.usage_store.', 'ouroboros._usage_open_sets.')),
    ('usage_accounting', ('ouroboros.usage_accounting.', 'ouroboros.usage_summary.')),
    ('store_journal', ('ouroboros.store_journal.',)),
    ('child_index', ('ouroboros.evidence_index_retry.', 'ouroboros.evidence_packs.')),
    ('current_store', ('ouroboros.store_import.', 'ouroboros.store_switch.', 'ouroboros.store.')),
    ('supervisor', ('supervisor.',)),
    ('boot', ('server.', 'ouroboros.server_boot.', 'ouroboros.server_liveness.')),
)
READER_GROUPS = (*(label for label, _ in READER_PREFIXES), 'other')
METRICS = ('b2_observed', 'child_headers_observed', 'b2_counts', 'child_headers', 'header_facts',
           'ordinary_reader_counts', 'responses_equal', 'complete')
INVALID = (OSError, ValueError, TypeError, KeyError, AttributeError, AssertionError)


def number(value):
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError('non-count value')
    return value


def assertion_at(item, call):
    if call.excinfo is None:
        return None
    error = call.excinfo.value
    tb = error.__traceback__
    while tb and tb.tb_next:
        tb = tb.tb_next
    if tb:
        code, line = tb.tb_frame.f_code, tb.tb_lineno
        functions = item.obj.__globals__
        site = (code, line)
        if isinstance(error, AssertionError):
            for fn, lineno, label in (
                ('boundary', 199, 'missing_b2'),
                ('assert_publication_flat', 232, 'child_header_contract'),
                ('assert_publication_flat', 234, 'child_header_contract'),
                ('assert_flat', 243, 'response_parity'),
                ('assert_flat', 255, 'ordinary_growth'),
            ):
                if site == (functions[fn].__code__, lineno):
                    return label
        if (isinstance(error, KeyError) and error.args == ('child_headers',)
                and site == (functions['assert_publication_flat'].__code__, 231)):
            return 'missing_child_headers'
    return 'other_call_error'


def pair(counts, keys, allowance):
    rows = {}
    for key in dict.fromkeys(keys):
        k1, k30 = [number(c.get(key, 0)) if c is not None else None for c in counts]
        if (k1, k30) != (0, 0):
            rows[key] = [k1, k30, None if None in (k1, k30) else k30 - k1, allowance(key)]
    return rows


def header_facts(entry, root, test):
    children = number(root['facts']['child_drives'])
    depth = len(Path(root['root']).parts)
    sizes = {'stat': (children + 1) * (2 * depth + 32),
             'scandir': 2 * (children + 1), 'listdir': 2 * (children + 1),
             'dir_entries': 2 * (children + 1), 'open': 6 * children,
             'os_open': 16 * (children + 1), 'read_bytes:headless': 2 * io.DEFAULT_BUFFER_SIZE * children}
    counts = entry['counts']
    forbidden_counts = sum(1 for key, count in counts.items() if count and (
        key.split(':')[0] not in METADATA or key.endswith((':archive', ':task_results'))))
    breaches = test['child_header_breaches'](entry, children, depth)
    return {
        'children': children, 'root_depth': number(depth), 'maxima': sizes,
        'read_bytes_headless_minimum': 100 * children,
        'headless_bytes': number(counts.get('read_bytes:headless', 0)),
        'forbidden_nonzero_counter_count': forbidden_counts,
        'unexpected_byte_reader_count': sum(key.startswith('read_bytes:') and ' <- ' in key for key in breaches),
        'breach_count': len(breaches),
    }


def reader_counts(entries, breaches):
    """Return numbers under fixed names; a raw stack or filename never leaves the runner."""
    observed = {key: {label: [0, 0] for label in READER_GROUPS} for key in sorted(breaches)[:16]}
    for arm, entry in enumerate(entries):
        for source, amount in entry.get('callers', {}).items():
            counter, separator, stack = source.partition(' <- ')
            if not separator:
                continue
            keys = set((counter, counter.partition(':')[0])) & observed.keys()
            if not keys:
                continue
            label = next((label for frame in stack.split(' <- ') for label, prefixes in READER_PREFIXES
                          if frame.startswith(prefixes)), 'other')
            for key in keys:
                observed[key][label][arm] += number(amount)
    return {key: {label: pair for label, pair in row.items() if any(pair)} for key, row in observed.items()}


def observe(item, tag):
    # All instrumented child interpreters have finished; only their frozen fixture is read.
    measured = item.funcargs['measured']
    if measured['large'] != 30:
        raise ValueError('wrong scale')
    roots = [measured[k] for k in (1, 30)]
    entries = [root.get(tag) for root in roots]
    headers = [entry.get('child_headers') if entry is not None else None for entry in entries]
    b2_counts = [entry.get('counts') if entry is not None else None for entry in entries]
    header_counts = [entry.get('counts') if entry is not None else None for entry in headers]
    test = item.obj.__globals__

    def allowance(key):
        if key == 'vm_steps':
            return number(test['vm_allowance'](30))
        if key not in test['WORK']:
            return None
        return number(test['BYTE_JITTER'] if key in test['BYTE_KEYS'] else test['COUNT_JITTER'])

    answers = [{key: value for key, value in (root.get('responses', {}).get(tag) or {}).items()
                if key in ('status', 'echo')} for root in roots]
    breaches = test['contract_breaches'](*b2_counts, 30) if all(c is not None for c in b2_counts) else {}
    return {
        'b2_observed': [counts is not None for counts in b2_counts],
        'child_headers_observed': [counts is not None for counts in header_counts],
        'b2_counts': pair(b2_counts, (*WORK, *B2_EXTRA), allowance),
        'child_headers': pair(header_counts, HEADER_KEYS, lambda _key: None),
        'header_facts': [header_facts(row, root, test) if counts is not None else None
                         for row, root, counts in zip(headers, roots, header_counts, strict=True)],
        'ordinary_reader_counts': reader_counts(entries, breaches) if breaches else {},
        'responses_equal': answers[0] == answers[1],
        'complete': all(value is not None for value in (*b2_counts, *header_counts)),
    }


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(path)


def run(out):
    # Match `python -m pytest` search order without placing the probe inside either checkout.
    sys.path[0] = str(Path.cwd())
    import pytest

    class Observer:
        def __init__(self):
            self.report = {'selection_exact': False, 'pytest_exit': None, 'boundaries': {
                tag: {'node': node, 'phases': {phase: [] for phase in PHASES},
                      'assertion': None, 'measurement': None} for node, tag in NODES.items()
            }}

        def checkpoint(self):
            try:
                write(out, self.report)
            except OSError:
                pass  # Evidence may be incomplete; the original pytest outcome stays intact.

        def pytest_collection_finish(self, session):
            self.report['selection_exact'] = (
                [item.nodeid for item in session.items] == list(NODES)
                and session.config.option.markexpr == ARGS[4]
            )
            self.checkpoint()

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_runtest_makereport(self, item, call):
            report = (yield).get_result()
            tag = NODES.get(item.nodeid)
            if tag is None or report.when not in PHASES or report.outcome not in OUTCOMES:
                return
            row = self.report['boundaries'][tag]
            phases = row['phases'][report.when]
            if len(phases) < 2:
                phases.append(report.outcome)
            if report.when == 'call' and len(phases) == 1:
                try:
                    row['assertion'] = assertion_at(item, call)
                    row['measurement'] = observe(item, tag)
                except INVALID:
                    pass  # A shape gap is visible as a missing measurement, never a pytest failure.
            self.checkpoint()

    observer = Observer()
    rc = int(pytest.main(list(ARGS), plugins=[observer]))
    observer.report['pytest_exit'] = rc
    observer.checkpoint()
    return rc


def read(path, limit=32 << 10):
    with path.open('rb') as data:
        raw = data.read(limit + 1)
    assert len(raw) <= limit
    result = json.loads(raw)
    assert isinstance(result, dict)
    return result


def check_observation(data):
    assert set(data) == {'selection_exact', 'pytest_exit', 'boundaries'}
    assert type(data['selection_exact']) is bool
    assert data['pytest_exit'] is None or number(data['pytest_exit']) <= 6
    assert set(data['boundaries']) == set(NODES.values())
    for node, tag in NODES.items():
        row = data['boundaries'][tag]
        assert set(row) == {'node', 'phases', 'assertion', 'measurement'} and row['node'] == node
        assert set(row['phases']) == set(PHASES) and row['assertion'] in (None, *ASSERTIONS)
        assert all(isinstance(v, list) and len(v) <= 2 and all(out in OUTCOMES for out in v)
                   for v in row['phases'].values())
        value = row['measurement']
        if value is None:
            continue
        assert set(value) == set(METRICS)
        assert type(value['complete']) is type(value['responses_equal']) is bool
        observed = (value['b2_observed'], value['child_headers_observed'])
        assert all(isinstance(v, list) and len(v) == 2 and all(type(x) is bool for x in v) for v in observed)
        assert value['complete'] == all(observed[0] + observed[1])
        groups = value['ordinary_reader_counts']
        assert len(groups) <= 16 and groups.keys() <= set(WORK)
        for group in groups.values():
            assert group.keys() <= set(READER_GROUPS)
            for lo, hi in group.values():
                number(lo)
                number(hi)
        for (field, keys), presence in zip((('b2_counts', (*WORK, *B2_EXTRA)),
                                            ('child_headers', HEADER_KEYS)), observed, strict=True):
            assert value[field].keys() <= set(keys)
            for cells in value[field].values():
                lo, hi, delta, limit = cells
                assert [lo is not None, hi is not None] == presence
                assert all(n is None or number(n) >= 0 for n in (lo, hi, limit))
                if None in (lo, hi):
                    assert delta is None
                else:
                    assert type(delta) is int and delta == hi - lo
        facts = value['header_facts']
        assert isinstance(facts, list) and len(facts) == 2
        assert [fact is not None for fact in facts] == observed[1]
        for fact in facts:
            if fact is None:
                continue
            assert set(fact) == {'children', 'root_depth', 'maxima', 'read_bytes_headless_minimum', 'headless_bytes',
                                 'unexpected_byte_reader_count', 'forbidden_nonzero_counter_count', 'breach_count'}
            assert all(number(v) >= 0 for k, v in fact.items() if k != 'maxima')
            assert set(fact['maxima']) == set(HEADER_WINDOWS) and all(number(v) >= 0 for v in fact['maxima'].values())
    return data


def receipt(label, sha, tree, rc, work, out, *argv):
    rc, work = int(rc), Path(work)
    proof = dict.fromkeys(('executed', 'reaped', 'scratch_released', 'source_matches', 'command_matches',
                           'clean_exit_record', 'stopped'), False)
    try:
        result_path, = (work / 'safe').glob('run-*/result.json')
        result = read(result_path, 1 << 20)
        proof['executed'] = result['execution'] == 'executed'
        proof['reaped'] = proof['executed'] and result['containment_error'] == ''
        proof['stopped'] = bool(result['stopped'])
        cleanup = result['cleanup']
        proof['scratch_released'] = (isinstance(cleanup['released'], list) and bool(cleanup['released']) and
                                     cleanup['retained'] == result['kept'] == [])
        proof['clean_exit_record'] = (type(result['returncode']) is int and result['returncode'] == rc and
                                      all(result[key] == '' for key in ('launch_error', 'evidence_error',
                                                                       'evidence_fallback', 'source_gap')))
        owner = read(result_path.parent / 'owner.json')
        proof['command_matches'] = (result['command'] == owner['command'] == list(argv) and
                                    result['scratch'] == owner['scratch'])
        source = read(result_path.parent / 'source/source.json', 1 << 20)
        proof['source_matches'] = (source['source_snapshot'] == 'complete' and source['gaps'] == source['untracked'] == []
                                   and source['head'] == sha and source['repository'] == str(Path.cwd().resolve())
                                   and source['base']['tree'] == source['index']['tree'] == source['worktree']['tree'] == tree
                                   and source['index']['unmerged'] is False and not source['worktree'].get('error'))
    except INVALID:
        pass
    try:
        data = check_observation(read(work / 'observed.json'))
    except INVALID:
        data = None
    safe = all(value for key, value in proof.items() if key != 'stopped') and not proof['stopped']
    rows = list(data['boundaries'].values()) if data else []
    calls = [row['phases']['call'] for row in rows]
    calls_complete = bool(rows) and all(out in (['passed'], ['failed']) for out in calls)
    phase_complete = calls_complete and all(row['phases'][phase] == ['passed'] for row in rows
                                           for phase in ('setup', 'teardown'))
    expected_exit = int(['failed'] in calls)
    complete = (safe and bool(data) and data['selection_exact'] and phase_complete and rc == data['pytest_exit'] == expected_exit
                and all(row['measurement'] and row['measurement']['complete'] for row in rows))
    write(Path(out), {'label': label, 'sha': sha, 'tree': tree, 'safe_test_exit': rc,
                      'scope': 'fresh_interpreter_boot', 'already_running_measured': False,
                      'pytest_recipe': 'serial_scale_nonintegration_two_exact_k30_nodes',
                      'counter_columns': ['k1', 'k30', 'signed_delta', 'ordinary_max_delta'],
                      'zero_pairs_omitted': True, 'header_facts_order': [1, 30],
                      'safe_test': proof, 'pytest': data,
                      'status': ('red' if rc else 'pass') if complete else 'incomplete'})
    return (rc if complete else 2) if safe else 3


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'run':
        raise SystemExit(run(Path(args[0])))
    assert command == 'receipt'
    raise SystemExit(receipt(*args))
