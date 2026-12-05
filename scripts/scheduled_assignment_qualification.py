"""One-off hosted Ubuntu qualification. Copy outside Git before checking out the product."""
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess as sp
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET


CORE = """
 tests/test_schedule_park_responsiveness.py::test_schedule_store_write_does_not_hold_up_history_inputs
 tests/test_schedule_park_responsiveness.py::test_schedule_edits_serialize_behind_the_sidecar_without_holding_queue
 tests/test_peer_letters_api.py tests/test_peer_effective_permissions.py
 tests/test_peer_words_boundary.py::test_admit_words_enforces_confirmed_link_unreadable_panic_and_standing_rules
 tests/test_peer_words_boundary.py::test_external_readers_require_explicit_root_and_link_and_withhold_without_safety_or_regen
 tests/test_peer_links.py::test_my_humans_reactivation_of_a_links_place_returns_only_what_that_link_is_owed
 tests/test_consciousness_view.py tests/test_consciousness_details.py tests/test_state_publication.py
 tests/test_telegram_mind_switch.py tests/test_own_schedule_wait.py tests/test_owner_words_carried.py
 tests/test_owner_words_identity.py tests/test_schedule_edit_words.py tests/test_schedule_text_supplier.py
 tests/test_schedule_continue_basis.py tests/test_schedule_update_tool.py tests/test_schedule_patch.py
 tests/test_schedule_followup.py::test_schedule_followup_registration_surfaces
 tests/test_schedule_view.py tests/test_delegated_owner_projection.py tests/test_telegram_i18n.py
 tests/test_telegram_health_tasks.py tests/test_telegram_child_reports.py tests/test_ui_control_commands.py
 tests/test_scheduled_subagents_auto.py tests/test_ui_translation.py
 tests/test_builtin_skill_source.py::test_a_bundled_skill_payload_changes_only_with_its_version
 tests/test_generated_inventories.py::test_ui_control_text_inventory_is_byte_identical
 tests/test_docs_sync.py
""".split()
NODE = 'activity_schedule_rows activity_schedule_delete consciousness_dashboard consciousness_status state_read_consumers'.split()
SIZE = 'tests/test_smoke.py tests/test_reference_book_budgets.py tests/test_repo_health_smoke.py'.split()
PYTEST = [sys.executable, '-B', '-m', 'pytest', '-o', 'addopts=', '-p', 'no:cacheprovider', '-q', '--tb=short', '-rf']
ENGINES = ('chromium', 'webkit')
FRAMES = {f'{engine}-{frame}.png' for engine in ENGINES for frame in (
    'confirm', 'confirm-related', 'confirm-older-note', 'owner-off', 'linked-off',
    'confirm-linked', 'own-off', 'own-on',
)}
BROWSER_TEST = 'test_activity_assigns_future_runs_only_after_separate_confirmation'


def check(ok, message):
    if not ok:
        raise SystemExit(message)


def git(*args):
    return sp.check_output(['git', *args], timeout=30)


def subject(product, base, tree):
    check(git('rev-list', '--parents', '-n', '1', 'HEAD').decode().split() == [product, base],
          'Product commit or its sole parent changed')
    check(git('rev-parse', 'HEAD^{tree}').decode().strip() == tree, 'Product tree mismatch')
    check(not git('status', '--porcelain', '--untracked-files=all'), 'Dirty product checkout')


def run_safe(q, stage, args, seconds):
    print(f'Focused stage: {stage}', flush=True)
    return sp.run([
        sys.executable, '-I', '-S', 'scripts/safe_test.py', '--temp-parent', '/tmp',
        '--evidence-dir', str(q / 'private' / stage), '--timeout', str(seconds), '--', *args,
    ], check=False).returncode


def record(q, name, facts):
    (q / f'{name}.json').write_text(json.dumps(facts), encoding='utf-8')


def core(q, product, base, tree):
    commands = {
        'python': PYTEST + CORE,
        'node': ['node', '--test', '--test-concurrency=1', '--test-reporter=dot',
                 *(f'web/tests/{name}.test.js' for name in NODE)],
        'reseed': [sys.executable, '-B', __file__, 'reseed', product, base, tree],
        # safe_test scrubs OUROBOROS test/lane controls. Supply exact base *inside* it.
        'size': ['env', f'OURO_SIZE_RATCHET_BASE_REF={base}', *PYTEST, '-m', 'size_ratchet', *SIZE],
    }
    results = {}
    for name, args in commands.items():
        subject(product, base, tree)
        results[name] = run_safe(q, name, args, 600 if name == 'python' else 180)
        record(q, 'core-status', results)
    subject(product, base, tree)
    return int(any(results.values()))


def reseed(product, base, tree):
    repo = Path.cwd().resolve()
    subject(product, base, tree)
    scratch = Path(os.environ['OUROBOROS_TEST_TEMP_ROOT']).resolve()
    data = Path(os.environ['OUROBOROS_DATA_DIR']).resolve()
    assert scratch != repo and data.is_relative_to(scratch) and Path.home().resolve().is_relative_to(scratch)
    sys.path.insert(0, str(repo))
    from ouroboros import config
    from ouroboros.skill_builtin import install_builtin_skill, reseed_changed_builtins
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.skill_loader import compute_content_hash, find_skill, load_enabled, save_enabled
    from ouroboros.tools.followup import get_tools

    assert Path(config.DATA_DIR).resolve() == data and Path(config.SETTINGS_PATH).resolve().is_relative_to(scratch)
    schemas = {entry.name: entry.schema for entry in get_tools()}
    for name in ('schedule_followup', 'manage_schedules'):
        props = schemas[name]['parameters']['properties']
        mine, owner = props['mine']['description'], props['owner_words']['description']
        assert all(value in mine for value in ('while Consciousness is off', 'wake', 'uncited'))
        assert all(value in owner for value in ('independent', 'does not wait'))
        if name == 'schedule_followup':
            assert 'Cite only a real request for this assignment' in owner
        else:
            assert 'read the whole message and cite the request that assigns the new objective or context' in owner
            assert 'Two separate requests can come from one message' in owner
    with tempfile.TemporaryDirectory(prefix='g44-seed-', dir=scratch) as t:
        old = Path(t) / 'old'
        source = repo / 'skills' / 'telegram'
        with tarfile.open(fileobj=io.BytesIO(git('archive', '--format=tar', base + ':skills/telegram')), mode='r:') as ar:
            for member in ar:
                rel = PurePosixPath(member.name)
                assert not rel.is_absolute() and '..' not in rel.parts
                if member.isdir():
                    continue
                assert member.isreg()
                dest = old / 'telegram' / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with ar.extractfile(member) as stream:
                    dest.write_bytes(stream.read())
        first = install_builtin_skill('telegram', drive_root=data, seed_dir=old, turn_on_when_ready=False)
        assert first['ok'], first
        assert find_skill(data, 'telegram').manifest.version == '1.6.3'
        save_enabled(data, 'telegram', False, actor='owner_ui')
        state = data / 'state' / 'skills' / 'telegram'
        (state / 'settings.json').write_text('{"test_marker":"g44"}', encoding='utf-8')
        before = {key: (state / key).read_bytes() for key in ('settings.json', 'enabled.json')}
        problems = []
        assert reseed_changed_builtins(data, seed_dir=source.parent, failures=problems) == 1 and not problems, problems
        now = find_skill(data, 'telegram')
        receipt = read_install_record(data, 'telegram')
        assert now.manifest.version == '1.6.4' and not now.load_error
        assert now.content_hash == compute_content_hash(source) == receipt['release']['digest']
        assert now.content_hash != first['digest'] and not load_enabled(data, 'telegram')
        assert before == {key: (state / key).read_bytes() for key in before}
        assert (Path(now.skill_dir) / 'lib' / 'telegram_mind.py').read_bytes() == (source / 'lib' / 'telegram_mind.py').read_bytes()
    print('Focused seed and schema checks passed', flush=True)


def browser(q, product, base, tree):
    subject(product, base, tree)
    xml = q / 'browser-private.xml'
    rc = run_safe(q, 'browser', PYTEST + ['-m', 'ui_browser', f'--junitxml={xml}',
                  'tests/test_schedule_assignment_browser.py'], 780)
    expected = {f'{BROWSER_TEST}[chromium-1050-679]', f'{BROWSER_TEST}[webkit-390-844]'}
    try:
        cases = list(ET.parse(xml).iter('testcase'))
    except (FileNotFoundError, ET.ParseError):
        cases = []
    names = [case.get('name') for case in cases]
    passed = [case.get('name') for case in cases if len(case) == 0]
    strict = len(cases) == len(expected) and set(names) == expected and set(passed) == expected
    record(q, 'browser-status', {'exit': rc, 'cases': len(cases), 'passed': sorted(set(passed) & expected),
                                  'both_engines_passed': rc == 0 and strict})
    subject(product, base, tree)
    check(rc == 0 and strict, 'Focused browser proof requires both exact cases, no failures or skips')
    return 0


def directory(path):
    return path.exists() and stat.S_ISDIR(path.lstat().st_mode)


def regular(path):
    return path.exists() and stat.S_ISREG(path.lstat().st_mode)


def export(q, product, base, tree):
    public = q / 'public'
    evidence = q / 'private' / 'browser'
    frames, duplicates = {}, set()
    if directory(evidence):
        for run in evidence.iterdir():
            if not directory(run) or not regular(run / 'OUROBOROS_TEST_EVIDENCE_RUN.txt'):
                continue
            family = run / 'schedule-assignment'
            if not directory(family):
                continue
            for producer in family.iterdir():
                if not re.fullmatch(r'[a-f0-9]{16}', producer.name) or not directory(producer):
                    continue
                if not regular(producer / 'OUROBOROS_TEST_DIAGNOSTICS_PUBLISHED.txt'):
                    continue
                for name in FRAMES:
                    png = producer / name
                    if not regular(png) or not 8 < png.stat().st_size <= 12 * 1024 * 1024:
                        continue
                    with png.open('rb') as stream:
                        if stream.read(8) != b'\x89PNG\r\n\x1a\n':
                            continue
                    if name in frames:
                        duplicates.add(name)
                    frames[name] = png
    for name in sorted(frames.keys() - duplicates):
        shutil.copyfile(frames[name], public / name)
    def read(name):
        path = q / f'{name}.json'
        return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    outcomes = {key: os.environ[key + '_OUTCOME'] for key in (
        'SETUP_PYTHON', 'SETUP_NODE', 'CORE', 'INSTALL_BROWSERS', 'BROWSER',
    )}
    summary = {'qualification_commit': os.environ['GITHUB_SHA'], 'product_commit': product,
               'product_parent': base, 'product_tree': tree, 'step_outcomes': outcomes,
               'core_exit_by_stage': read('core-status'), 'browser': read('browser-status'),
               'frames': sorted(frames.keys() - duplicates), 'missing_frames': sorted(FRAMES - frames.keys()),
               'ambiguous_frames_omitted': sorted(duplicates)}
    (public / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    check(outcomes['BROWSER'] != 'success' or set(frames) == FRAMES and not duplicates,
          'Both browser cases passed but the focused frame evidence is incomplete')
    return 0


if __name__ == '__main__':
    mode, *args = sys.argv[1:]
    if mode == 'reseed':
        reseed(*args)
    else:
        check(not args and mode in {'core', 'browser', 'export'}, 'Expected core, browser or export')
        location = Path(os.environ['QUAL_DIR']).resolve()
        check(Path(__file__).resolve().parent == location, 'Verifier must be carried outside the checkout')
        identifiers = [os.environ[key] for key in ('PRODUCT_SHA', 'PRODUCT_BASE', 'PRODUCT_TREE')]
        check(all(re.fullmatch(r'[a-f0-9]{40}', item) for item in identifiers), 'Invalid product identifiers')
        raise SystemExit({'core': core, 'browser': browser, 'export': export}[mode](location, *identifiers))
