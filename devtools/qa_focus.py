"""One-use observer for the G42 follow-up check; runs only as the child of scripts/safe_test.py.

    qa_focus.py chromium|webkit|python|size OUT_DIR
    qa_focus.py receipt PHASE EXIT OUT_DIR EVIDENCE_DIR COMMAND...    (after safe_test has ended)

Writes OUT_DIR/<mode>.json (cases, phases, failure type and place; never exception text); a passed
engine case's one synthetic frame waits in focus-private until `receipt` affirms the outer run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import pytest

PASSED = dict.fromkeys(('setup', 'call', 'teardown'), 'passed')
ENGINES = ('chromium', 'webkit')
PROBE = Path(__file__).resolve().with_name('test_activity_stage.py')
PROBE_CASE = 'test_activity_keeps_the_readers_word_and_a_hold_detail_as_written_through_a_dictionary'
CONTINUE = 'tests/test_continue_stable_name.py::test_continue_authored_name_replaces_the_clocks_title_proof'
REPLAY = 'tests/test_task_done_durable_vs_transport.py::test_replay_keeps_the_terminal_notice_own_incident'
PYTHON_CASES = (
    'tests/test_main_card_convertibility.py::'
    'test_copied_root_receipt_reads_its_attempts_current_ending_not_its_frozen_sending',
    *(f'{CONTINUE}[{name}]' for name in ('None', 'Own time', 'Evening notes')),
    f'{REPLAY}[missing-result]', f'{REPLAY}[later-success]',
)
SIZE_CASES = (
    *(f'tests/test_smoke.py::test_{name}' for name in (
        'no_oversized_modules', 'size_ratchet_manifest_matches_live_tree',
        'size_ratchet_transition_against_explicit_base', 'no_extremely_oversized_functions')),
    'tests/test_repo_health_smoke.py::test_checked_in_manifest_generator_check_is_exact',
    *(f'tests/test_reference_book_budgets.py::test_{name}' for name in (
        'a_change_does_not_grow_the_body_map', 'every_book_chapter_fits_one_default_read',
        'a_change_does_not_grow_bible_or_the_prompts')),
)


class Observer:
    def __init__(self, engine, expected, report, save):
        self.engine, self.expected, self.report, self.save = engine, expected, report, save
        self.labels, self.row = {}, None

    def pytest_collection_finish(self, session):
        found = [(item, item.nodeid.partition('::')[2]) for item in session.items]
        labels = [self.expected.get((item.path.resolve(), name)) for item, name in found]
        if (None in labels or sorted(labels) != sorted(self.expected.values())
                or self.engine and not all(item.get_closest_marker('ui_browser') for item, _ in found)):
            self.report['problem'] = {'selection': sorted(f'{item.path.name}::{name}' for item, name in found)}
            self.save()
            raise pytest.UsageError('the collected tests are not the expected ones')
        self.labels = {item.nodeid: label for (item, _), label in zip(found, labels)}

    def pytest_runtest_logstart(self, nodeid, location):
        self.row = self.report['cases'][self.labels[nodeid]]

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        if report.failed and call.excinfo is not None:
            roots = [Path.cwd() / name for name in ('tests', 'ouroboros', 'supervisor')] + [PROBE.parent]
            places = [f'{Path(str(entry.path)).name}:{entry.lineno + 1}' for entry in call.excinfo.traceback
                      if any(root in Path(str(entry.path)).parents for root in roots)]
            self.report['cases'][self.labels[item.nodeid]]['failures'][call.when] = {
                'type': call.excinfo.typename, 'at': places[-3:]}

    def pytest_runtest_logreport(self, report):
        outcome = 'xfail_or_xpass' if hasattr(report, 'wasxfail') else report.outcome
        self.report['cases'][self.labels[report.nodeid]]['phases'][report.when] = outcome
        self.save()


def engine_patches(observer, engine):
    """The browser that is really launched, and the one behind every http(s) page the test opens."""
    from playwright.sync_api import BrowserType, Page

    real_launch, real_goto = BrowserType.launch, Page.goto
    launched = WeakKeyDictionary()

    def stop(problem):
        observer.report['problem'] = problem
        observer.save()
        pytest.exit(problem, returncode=3)

    def launch(browser_type, *args, **kwargs):
        if (observer.row is None or browser_type.name != engine or args or not kwargs.get('headless', True)
                or any(kwargs.get(key) for key in ('channel', 'executable_path', 'args', 'ignore_default_args'))):
            stop('unexpected_engine_or_launch_options')
        if engine == 'chromium':
            # Never fall back to --no-sandbox on a runner that cannot launch.
            if not kwargs.get('chromium_sandbox', True):
                stop('chromium_sandbox_required')
            kwargs['chromium_sandbox'] = True
        try:
            browser = real_launch(browser_type, **kwargs)
        except Exception:
            stop('browser_launch_failed')
        launched[browser] = {'name': browser.browser_type.name, 'version': browser.version}
        observer.row['launches'].append(launched[browser])
        observer.save()
        return browser

    def goto(page, *args, **kwargs):
        response = real_goto(page, *args, **kwargs)
        if observer.row is not None and response is not None and urlsplit(page.url).scheme in ('http', 'https'):
            owner = page.context.browser
            fact = (launched.get(owner) if owner is not None else None) or {'name': 'unconfirmed'}
            if fact not in observer.row['pages']:
                observer.row['pages'].append(fact)
                observer.save()
        return response

    return patch.object(BrowserType, 'launch', launch), patch.object(Page, 'goto', goto)


def publish_frame(engine, out):
    name = f'activity-stage1-{engine}.png'
    found = list(Path(os.environ['OUROBOROS_TEST_EVIDENCE_ROOT']).glob(f'activity-r2-stage1-{engine}/*/{name}'))
    if len(found) != 1 or found[0].is_symlink() or not found[0].is_file():
        return None
    data = found[0].read_bytes()
    if (len(data) > 2 << 20 or not data.startswith(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR')
            or not data.endswith(b'\x00\x00\x00\x00IEND\xaeB`\x82')):
        return None
    (out.with_name('focus-private') / name).write_bytes(data)
    return {'name': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def receipt(phase, code, out_dir, evidence, *command):
    """safe_test exits with the command's status even when its own receipt records a gap."""
    out, code = Path(out_dir), int(code)
    try:
        [path] = Path(evidence).glob('run-*/result.json')
        data = json.loads(path.read_text(encoding='utf-8'))
        checks = {'execution': data.get('execution') == 'executed', 'returncode': data.get('returncode') == code,
                  'command': data.get('command') == list(command), 'cleanup': isinstance(data.get('cleanup'), dict)}
        checks.update({key: not data.get(key) for key in (
            'stopped', 'launch_error', 'containment_error', 'source_gap', 'evidence_error',
            'evidence_fallback', 'interrupt_escalation', 'retention_reason')})
        bad = [key for key, ok in checks.items() if not ok]
    except (OSError, ValueError):
        bad = ['result_json_missing_or_unreadable']
    (out / f'{phase}.receipt.json').write_text(json.dumps(
        {'exit': code, 'receipt': 'not_affirmed' if bad else 'affirmed', 'fields': bad}) + '\n', encoding='utf-8')
    if phase in ENGINES and not bad and code == 0:
        report = json.loads((out / f'{phase}.json').read_text(encoding='utf-8'))
        if report['status'] != 'passed':
            return 1
        name = report['frame']['name']
        (out.with_name('focus-private') / name).rename(out / name)
    return 1 if bad else 0


def main(mode, out_dir):
    out, repo = Path(out_dir), Path.cwd().resolve()
    engine = mode if mode in ENGINES else ''
    if engine:
        name = f'{PROBE_CASE}[{engine}]'
        expected = {(PROBE, name): f'{PROBE.name}::{name}'}
        targets = [f'{PROBE}::{name}']
    else:
        ids = {'python': PYTHON_CASES, 'size': SIZE_CASES}[mode]
        expected = {((repo / node.partition('::')[0]).resolve(), node.partition('::')[2]): node for node in ids}
        targets = list(ids) if mode == 'python' else [
            '-m', 'size_ratchet', *dict.fromkeys(node.partition('::')[0] for node in ids)]
    report = {'mode': mode, 'status': 'started', 'product': os.environ['QA_PRODUCT'], 'tree': os.environ['QA_TREE'],
              'cases': {label: {'phases': {}, 'failures': {}, 'launches': [], 'pages': []}
                        for label in expected.values()}}

    def save():
        (out / f'{mode}.json').write_text(json.dumps(report, indent=1, sort_keys=True) + '\n', encoding='utf-8')

    save()
    source = json.loads((Path(os.environ['OUROBOROS_TEST_EVIDENCE_ROOT']) / 'source' / 'source.json')
                        .read_text(encoding='utf-8'))
    boundary = {
        'assertions_on': __debug__,
        'test_temp_root': bool(os.environ.get('OUROBOROS_TEST_TEMP_ROOT')),
        'ui_smoke': not engine or os.environ.get('OUROBOROS_RUN_UI_SMOKE') == '1',
        'engine_env': not engine or os.environ.get('OUROBOROS_UI_BROWSER_ENGINE') == engine,
        'snapshot': source.get('source_snapshot') == 'complete',
        'head': source.get('head') == report['product'],
        'tree': source.get('index', {}).get('tree') == report['tree'],
        'repository': Path(source.get('repository', '')).resolve() == repo,
        'clean': source.get('untracked') == source.get('gaps') == [],
    }
    if not all(boundary.values()):
        report.update(status='failed', problem={'boundary': [key for key, ok in boundary.items() if not ok]})
        save()
        return 2

    sys.path.insert(0, str(repo))
    options = ['-c', 'pyproject.toml', '--rootdir', '.', '-o', 'addopts=', '-p', 'no:xdist',
               '-p', 'no:cacheprovider', '--maxfail=0', '--tb=short', '-q']
    observer = Observer(engine, expected, report, save)
    if engine:
        os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
        options += ['--noconftest', '-p', 'tests.conftest', '-p', 'pytest_timeout', '--timeout=120']
        for patcher in engine_patches(observer, engine):
            patcher.start()
    code = int(pytest.main([*options, *targets], plugins=[observer]))

    ok = code == 0
    for row in report['cases'].values():
        passed = row['phases'] == PASSED and (not engine or all(
            seen and all(fact['name'] == engine for fact in seen) for seen in (row['launches'], row['pages'])))
        row['status'] = 'passed' if passed else 'not_passed'
        ok = ok and passed
    if ok and engine:
        report['frame'] = publish_frame(engine, out)
        ok = report['frame'] is not None
    report.update(status='passed' if ok else 'failed', pytest_returncode=code)
    save()
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(receipt(*sys.argv[2:]) if sys.argv[1] == 'receipt' else main(*sys.argv[1:]))
