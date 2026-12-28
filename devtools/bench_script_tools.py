"""Offline comparison: python -B devtools/bench_script_tools.py [--count 1000].

Use a non-serving checkout. A temporary drive holds synthetic records only,
with the fresh-install Outgoing (light) Safety profile and no provider keys. One
bulk task has N receipts, N known tasks use batches of up to 32, and eight
branches reveal the next ID only after reading the previous check. GET uses the
real task and artifact handlers on an ephemeral loopback port, not the live app.
The bulk tool read takes raw JSONL; GET follows any ledger artifact. Known and
chain reads use inline ledgers. The pre-exported JSON baseline excludes export
time and requires file access. Each method must find exactly the same red checks.

Times include dispatch, logging, script startup and reduction, not fixture setup,
server startup or an LLM. Direct calls are timed serially; rounds are dependency
lower bounds (excluding a final answer), NOT one model turn per independent call.
Bytes count outer tool arguments and returned text before context fitting, not
transport overhead, provider tokens or cost. One fixed-order pass; bulk includes
first-use costs. Repeat runs to gauge timing noise.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def gateway(data):
    import uvicorn
    from starlette.applications import Starlette
    from starlette.routing import Route

    from ouroboros.gateway.tasks import api_task_artifact, api_task_get

    app = Starlette(routes=[Route('/api/tasks/{task_id}', api_task_get),
                            Route('/api/tasks/{task_id}/artifacts/{name}', api_task_artifact)])
    app.state.drive_root = data
    config = uvicorn.Config(app, host='127.0.0.1', port=0, log_level='error', ws='none', lifespan='off')
    server = uvicorn.Server(config)
    with config.bind_socket() as sock:
        thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError('loopback gateway did not start')
                time.sleep(.01)
            yield sock.getsockname()[1]
        finally:
            server.should_exit = True
            thread.join(10)
            if thread.is_alive():
                raise RuntimeError('loopback gateway did not stop')


def cases(data, workspace, count):
    from ouroboros._outcome_receipts import unreconciled_failed
    from ouroboros.outcome_receipt_store import append_verification_receipt
    from ouroboros.outcomes import build_verification_ledger, maybe_write_verification_artifact
    from ouroboros.task_results import write_task_result

    def receipt(key, status='pass', **extra):
        return dict(criterion_id=key, status=status, contract_kind='explicit_command', **extra)

    failed = receipt('A', 'fail')
    greens = [receipt(f'M{i}') for i in range(10)]
    # The evidence projection prioritizes outstanding rows: ten *masked*
    # passes can hide a still-red A. Ordinary greens cannot.
    hidden = [failed] + [dict(row, check_exit_masking=True) for row in greens]
    recovered = [failed, receipt('A'), *greens]
    examples = [hidden, recovered, [], [failed, receipt('B')], [receipt('A')]]
    known = [f't{i:04d}' for i in range(count)]
    chain = [f'c{i}' for i in random.Random(42).sample(range(10000), 8)]
    bulk = [failed, receipt('A'), receipt('B', 'fail')] + [receipt('C')] * count
    for case, ids in [('bulk', ['bulk']), ('known', known), ('chain', chain)]:
        exported, red, checks = {}, {}, 0
        for i, tid in enumerate(ids + (['trap'] if case == 'chain' else [])):
            rows = bulk[:count] if case == 'bulk' else examples[i % len(examples)]
            if case == 'bulk':
                for row in rows:
                    if not append_verification_receipt(data, tid, row):
                        raise RuntimeError(f'could not seed {tid}')
            calls = [] if rows else [dict(tool='run_script', status='error', exit_code=1)]
            ledger = build_verification_ledger(task={'id': tid}, loop_outcome={}, artifact_bundle={},
                                               llm_trace={'tool_calls': calls, 'verification_receipts': rows})
            if not rows and not ledger['summary']['has_failures']:
                raise AssertionError('missing non-check failure control')
            capture = maybe_write_verification_artifact(data, tid, ledger)
            if capture['artifact'] and case != 'bulk':
                raise AssertionError('known and chain fixtures must be inline')
            branches = ['trap', 'trap']
            if tid != 'trap':
                checks += len(rows)
                outstanding = sorted(r['criterion_id'] for r in unreconciled_failed(rows))
                if outstanding:
                    red[tid] = outstanding
                if case == 'chain':
                    branches[bool(outstanding)] = ids[i + 1] if i + 1 < len(ids) else None
            answer = json.dumps(branches) if case == 'chain' else 'synthetic'
            write_task_result(data, tid, 'completed', verification_ledger=capture['inline'], result=answer,
                              artifacts=[capture['artifact']] if capture['artifact'] else [])
            exported[tid] = dict(verification_ledger=ledger, result=answer)
        (workspace / f'{case}.json').write_text(json.dumps(exported), encoding='utf-8')
        path = ids if case == 'chain' else []
        yield case, (ids[:1] if path else ids), dict(red=red, checks=checks, path=path)


# Shared with the staged scripts via inspect.getsource. The fixture has short,
# explicit criterion IDs only; this reducer is not for arbitrary historic checks.
def query(ids, case, call):
    args = dict(op='json', kind='task_result', ids=ids, max_bytes=1048576)
    if case == 'bulk':
        args.update(op='jsonl', kind='verification_receipts', tail=0)
    elif case == 'known':
        args.update(select='verification_ledger')
    reply = call('query_data', **args)
    source = reply['source']
    if (reply['status'] != 'ok' or 'cut' in reply or source['ids'] != ids
            or source.get('scan_truncated') or source.get('gaps')):
        raise ValueError('incomplete query')
    values = {ids[0]: reply['data']} if len(ids) == 1 else reply['data']
    if set(values) != set(ids):
        raise ValueError('unexpected IDs')
    if case == 'bulk':
        return {ids[0]: dict(verification_ledger=dict(task_id=ids[0], entries=reply['data']))}
    if case == 'known':
        return {key: dict(verification_ledger=value) for key, value in values.items()}
    return values


def solve(case, ids, fetch):
    checks, red, path = 0, {}, []
    while ids:
        batch, ids = ids[:32], ids[32:]
        records = fetch(batch)
        for tid in batch:
            ledger = records[tid]['verification_ledger']
            if ledger['task_id'] != tid or ledger.get('omitted_to_artifact'):
                raise ValueError('wrong or incomplete ledger')
            pending = set()
            for row in ledger['entries']:
                if row.get('kind', 'verification_receipt') != 'verification_receipt':
                    continue
                checks += 1
                if row['status'] == 'fail':
                    pending.add(row['criterion_id'])
                elif row['status'] == 'pass':
                    pending.discard(row['criterion_id'])
            if pending:
                red[tid] = sorted(pending)
            if case == 'chain':
                if tid in path:
                    raise ValueError('cycle')
                path.append(tid)
                next_id = json.loads(records[tid]['result'])[bool(pending)]
                ids = [next_id] if next_id else []
    return dict(red=red, checks=checks, path=path)


def http_reader(port):
    import hashlib
    import http.client
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=15)

    def get(path):
        fetch.requests += 1
        conn.request('GET', '/api/tasks/' + path)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError((path, response.status))
        return response.read()

    def read(tid):
        doc = json.loads(get(tid))
        if doc['verification_ledger'].get('omitted_to_artifact'):
            item, = (a for a in doc['artifacts'] if a['kind'] == 'verification_ledger')
            raw = get(tid + '/artifacts/' + item['name'])
            if len(raw) != item['size'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError('ledger artifact mismatch')
            doc['verification_ledger'] = json.loads(raw)
        return doc

    def fetch(batch):
        return {tid: read(tid) for tid in batch}

    fetch.requests = 0
    return fetch


def measure(registry, port, case, ids, expected, method):
    from ouroboros.loop_tool_execution import _execute_with_timeout, _get_tool_timeout

    metrics = dict(case=case, method=method, outer=0, argument_bytes=0, result_bytes=0)

    def dispatch(name, **args):
        raw = json.dumps(args, separators=(',', ':'))
        metrics['outer'] += 1
        metrics['argument_bytes'] += len(raw.encode())
        tc = dict(id=f"{case}-{method}-{metrics['outer']}", function=dict(name=name, arguments=raw))
        ctx = registry._ctx
        row = _execute_with_timeout(registry, tc, ctx.drive_root / 'logs',
                                    _get_tool_timeout(registry, name, args), ctx.task_id)
        result = row['tool_result']
        if result.status != 'ok' or row['is_error']:
            raise RuntimeError(result.text)
        metrics['result_bytes'] += len(result.text.encode())
        if name == 'query_data':
            return json.loads(result.text)
        if result.meta.get('exit_code') != 0:
            raise RuntimeError(result.text)
        if method == 'ptc':
            facts = row['result_meta']['script_tools']
            n = len(expected['path']) or (len(ids) + 31) // 32
            if facts['calls'] != n or facts['ok'] != n or any(v for k, v in facts.items() if k not in ('calls', 'ok')):
                raise AssertionError(facts)
            metrics['nested'] = n
        return json.loads(result.text.split('BENCH=', 1)[1].splitlines()[0])

    script = f'import json\ncase={case!r}\nids={ids!r}\n' + inspect.getsource(solve)
    if method == 'ptc':
        script += 'from ouroboros_tools import call\n' + inspect.getsource(query)
        script += 'fetch = lambda batch: query(batch, case, call)\n'
    elif method == 'http':
        script += inspect.getsource(http_reader) + f'fetch = http_reader({port})\n'
    elif method == 'export':
        script += "with open(case+'.json', encoding='utf-8') as f: docs = json.load(f)\nfetch = lambda batch: docs\n"
    script += 'answer = solve(case, ids, fetch)\n'
    if method == 'http':
        script += "answer['http_gets'] = fetch.requests\n"
    script += "print('BENCH=' + json.dumps(answer, separators=(',', ':')))\n"
    start = time.perf_counter()
    if method == 'direct':
        observed = solve(case, ids, lambda batch: query(batch, case, dispatch))
    else:
        observed = dispatch('run_script', interpreter=sys.executable, script=script,
                            **({'tools': ['query_data']} if method == 'ptc' else {}))
    metrics['seconds'] = round(time.perf_counter() - start, 4)
    if method == 'http':
        metrics['http_gets'] = observed.pop('http_gets')
    if observed != expected:
        raise AssertionError((case, method, observed, expected))
    metrics.update(total_bytes=metrics['argument_bytes'] + metrics['result_bytes'],
                   rounds_min=metrics['outer'] if case == 'chain' else 1,
                   checks=observed['checks'], tasks_with_open_failures=len(observed['red']))
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--baseline-only', action='store_true', help='omit PTC for comparison on older checkouts')
    args = parser.parse_args()
    if not 1 <= args.count <= 1000:
        parser.error('count must be 1..1000')
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from devtools.benchmarks.common.run_roots import assert_outside_repo
    temp = assert_outside_repo(Path(tempfile.gettempdir()), repo)
    if os.environ.get('OUROBOROS_DEPLOYMENT_POLICY'):
        parser.error('use a standalone, unmanaged checkout')
    with tempfile.TemporaryDirectory(dir=temp) as root:
        home = Path(root)
        data, work = home / 'data', home / 'workspace'
        work.mkdir()
        (data / 'logs').mkdir(parents=True)
        # Standalone process only. Set private roots before any runtime import.
        for key in list(os.environ):
            if key.upper() not in {'PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'LANG', 'LC_ALL'}:
                del os.environ[key]
        os.environ.update(HOME=root, USERPROFILE=root, TMP=root, TEMP=root, TMPDIR=root,
                          OUROBOROS_DATA_DIR=str(data), OUROBOROS_SETTINGS_PATH=str(data / 'settings.json'),
                          OUROBOROS_REPO_DIR=str(home / 'repo'), OUROBOROS_SAFETY_MODE='light',
                          PYTHONDONTWRITEBYTECODE='1')
        from ouroboros.store import close_connections_under
        from ouroboros.store_import import ensure_current_store
        from ouroboros.tools.registry import ToolRegistry
        try:
            ensure_current_store(data, with_children=False)
            registry = ToolRegistry(repo_dir=home / 'repo', drive_root=data)
            ctx = registry._ctx
            ctx.task_id = ctx.root_task_id = 'bench-reader'
            ctx.task_metadata = {'work_kind': 'owner'}  # synthetic owner job, not a consciousness wake
            ctx.workspace_mode, ctx.workspace_root = 'external', work
            with gateway(data) as port:
                for case, ids, expected in cases(data, work, args.count):
                    for method in ['direct', 'http', 'export'] + ([] if args.baseline_only else ['ptc']):
                        measure(registry, port, case, ids, expected, method)
        finally:
            close_connections_under(data)


if __name__ == '__main__':
    main()
