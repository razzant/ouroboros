"""Run the selected preview checks in order; keep the result of every stage."""
from pathlib import Path
import hashlib
import json
import os
import subprocess as sp
import sys
import xml.etree.ElementTree as ET

BASE = 'adf8b35875dd1acb74be14a591a6d447f65c9a5a'
TREE = '4ee2993f6c4bbc96fa6345f0d26e3f8ba017b72a'
PR_PARENT = '1e85a544a41c38f20dd9323b97fccfd75573b7fb'
PY = sys.executable
HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
result = []


def bind():
    def git(*args):
        return sp.check_output(['git', *args], text=True).strip()
    assert git('write-tree') == TREE
    assert git('show', '-s', '--format=%P') == BASE + ' ' + PR_PARENT
    assert not git('diff', '--name-only') and not git('ls-files', '--others', '--exclude-standard')


def run(name, args, *, seconds=210, engine=None, xml=None, count=None, node=False):
    bind()
    envs = ['OURO_SIZE_RATCHET_BASE_REF=' + BASE]
    if engine:
        envs += ['PLAYWRIGHT_BROWSERS_PATH=' + os.environ['PLAYWRIGHT_BROWSERS_PATH'],
                 'OUROBOROS_RUN_UI_SMOKE=1', 'OUROBOROS_UI_BROWSER_ENGINE=' + engine]
    if xml:
        args = [PY, '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider', '--junitxml=' + str(xml), *args]
    stream = OUT / (name + '.log')
    print('START', name, flush=True)
    with stream.open('x') as f:
        code = sp.run([PY, '-I', '-S', 'scripts/safe_test.py', '--timeout', str(seconds), '--', 'env', *envs, *args], stdout=f, stderr=sp.STDOUT).returncode
    report = {'stage': name, 'tree': TREE, 'exit': code, 'log_sha256': hashlib.sha256(stream.read_bytes()).hexdigest()}
    if xml and xml.is_file():
        cases = list(ET.parse(xml).iter('testcase'))
        report.update(cases=len(cases), skipped=[x.get('name') for x in cases if x.find('skipped') is not None],
                      failed=[x.get('name') for x in cases if x.find('failure') is not None or x.find('error') is not None])
    text = stream.read_text(errors='replace')
    if node:
        for line in text.splitlines():
            bits = line.split()
            if len(bits) == 3 and bits[0] == '#' and bits[1] in ('tests', 'pass', 'fail', 'skipped') and bits[2].isdigit():
                report[bits[1]] = int(bits[2])
    passed = (code == 0 and (not xml or (report.get('cases', 0) > 0 and (count is None or report['cases'] == count)
              and not report['skipped'] and not report['failed'])) and (not node or (report.get('tests', 0) > 0 and report['tests'] == report.get('pass'))))
    report['passed'] = passed
    result.append(report)
    print(json.dumps(report), flush=True)
    if not passed:
        print(text[-4500:], flush=True)
    with (OUT / 'results.jsonl').open('a') as f:
        f.write(json.dumps(report) + '\n')


if sys.argv[1] == 'checks':
    run('client', ['node', '--test', '--test-reporter=tap', '--test-concurrency=1', *['web/tests/' + name + '.test.js' for name in (
        'tool_call_record', 'chat_headline_reconciliation', 'task_episodes', 'room_work', 'work_portal', 'progress_narration_voice', 'settings_tools_models', 'wire_contract')]], node=True)
    run('projections', ['tests/test_gateway_history.py::test_completion_gist_is_short_on_cards_room_rows_and_live_frames',
        'tests/test_gateway_history.py::test_the_record_says_on_every_carrier_whether_its_name_stands_in_for_its_sentence',
        'tests/test_continue_stable_name.py::test_a_gist_of_several_sentences_leaves_its_first_as_a_name_a_continue_replaces',
        'tests/test_project_completion_mirror.py::test_a_portal_says_its_closing_line_once_only_on_its_producers_word_on_the_real_mirror_path',
        'tests/test_mcp_api.py::test_settings_mcp_flags_survive_browser_json',
        'tests/test_continue_stable_name.py::test_late_coined_name_reopens_over_its_terminal_publication',
        'tests/test_review_record_card_projection.py::test_legacy_nested_acceptance_keeps_only_witnessed_models',
        'tests/test_client_contract_doc.py::test_every_named_websocket_type_is_indexed_and_every_section_reference_exists',
        'tests/test_mcp_ui_static.py::test_mcp_cards_show_catalog_estimates_and_schema_timing',
        'tests/test_mcp_ui_static.py::test_mcp_estimates_follow_a_language_switch_on_the_open_page_and_keep_an_unsaved_pin',
        'tests/test_gateway_client_contract.py::test_every_ws_type_the_builtin_client_consumes_is_published',
        'tests/test_continue_stable_name.py::test_a_turn_completed_before_naming_announces_its_coined_name_live',
        'tests/test_contracts.py::test_gateway_declares_task_named_outbound',
        'tests/test_contracts.py::test_chat_outbound_declares_progress_meta_keys_used_by_runtime'], xml=OUT/'projections.xml')
    run('size', ['-m', 'size_ratchet', 'tests/test_smoke.py', 'tests/test_reference_book_budgets.py',
        'tests/test_repo_health_smoke.py::test_checked_in_manifest_generator_check_is_exact'], seconds=850, xml=OUT/'size.xml', count=8)
elif sys.argv[1] == 'browser':
    for eng in ('chromium', 'webkit'):
        for tag in ('names', 'room', 'main', 'mcp'):
            stage = eng + '-' + tag
            run(stage, [PY, str(HERE / (tag + '.py')), str(OUT / stage), TREE, eng], engine=eng)
        run(eng + '-episodes', ['-m', 'ui_browser', *['tests/test_task_episode_history_browser.py::' + name + '[' + eng + ']'
            for name in ('test_an_adoption_announced_before_its_card_mounts_keeps_the_head', 'test_physical_episode_content_survives_continue')]],
            engine=eng, xml=OUT/(eng + '-episodes.xml'), count=2)
else:
    raise ValueError(sys.argv[1])
bind()
if not all(r['passed'] for r in result):
    raise SystemExit(1)
print('WORK_PREVIEW_CHECKS_OK', sys.argv[1], TREE)
