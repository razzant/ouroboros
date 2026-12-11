"""Test only the SSH text-file writers on synthetic files before and after the fixture fix."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

PRODUCT = Path('product').resolve()
PATCH = Path(__file__).with_name('fixtures.patch').resolve()
BASE = '94ae798d136ffe9ba583488d9fd63ccd89bb96c3'
AFTER_TREE = '837615e99896115572d5f1a22c8f2627922b3e83'
CASES = (
    'tests/test_win_hosting_windows.py::test_config_block_keeps_the_files_bytes[plain]',
    'tests/test_win_hosting_windows.py::test_config_block_keeps_the_files_bytes[bom]',
    'tests/test_win_hosting_keys.py::test_python_and_ps_writer_agree_on_fixtures',
)

def git(*args):
    return subprocess.check_output(['git', *args], cwd=PRODUCT, text=True).strip()

def measure(directory):
    xml = directory / 'results.xml'
    proc = subprocess.run([sys.executable, '-m', 'pytest', '-o', 'addopts=', '-p', 'no:cacheprovider', '-q',
                           '--tb=short', '--timeout=180', f'--junitxml={xml}', *CASES], cwd=PRODUCT,
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    names = [case.split('::')[1] for case in CASES]
    rows = []
    for case in ET.parse(xml).getroot().iter('testcase'):
        name = case.attrib['name']
        if name not in names or any(row['case'] == name for row in rows):
            raise RuntimeError('unexpected or duplicate case')
        status = 'pass'
        hints = []
        for elem in case:
            if elem.tag in ('skipped', 'failure', 'error'):
                status = elem.tag
                text = (elem.text or '') + ' ' + elem.get('message', '')
                hints = [tag for tag in ('Write-FileBytes', 'CommandNotFoundException', 'not recognized', 'others',
                                         'utf16le_bom', 'Replace', 'ArgumentException') if tag in text]
                hints += [f'{file}:{line}' for file, line in re.findall(r'(test_win_hosting_(?:keys|windows)\.py):(\d+)', text)]
                break
        rows.append(dict(case=name, status=status, hints=sorted(set(hints))))
    if {r['case'] for r in rows} != set(names):
        raise RuntimeError('not all three cases returned')
    return dict(exit=proc.returncode, cases=rows)

def main():
    assert os.name == 'nt' and os.environ.get('OURO_WIN_HOSTING_MUTATE') != '1'
    assert git('rev-parse', 'HEAD') == BASE and git('write-tree') == '7deaa63abc64a7c3a21f12bd2bf96ef47f8cd32f'
    git('diff-files', '--quiet')
    assert hashlib.sha256(PATCH.read_bytes()).hexdigest() == '02c050d5cbc420da50049c79d770daff0eba844f2028840acc3c212bef85103c'
    out = dict(base=BASE, candidate_tree=AFTER_TREE, qa_commit=os.environ['GITHUB_SHA'])
    report = Path('file-fixture-results.json')
    with tempfile.TemporaryDirectory() as temp:
        out['before'] = measure(Path(temp))
        report.write_text(json.dumps(out, indent=2), encoding='utf-8')
    git('apply', '--cached', str(PATCH))
    assert git('write-tree') == AFTER_TREE
    git('checkout-index', '--force', '--index', '--', 'tests/test_win_hosting_keys.py', 'tests/test_win_hosting_windows.py')
    git('diff-files', '--quiet')
    with tempfile.TemporaryDirectory() as temp:
        out['after'] = measure(Path(temp))
    report.write_text(json.dumps(out, indent=2), encoding='utf-8')
    return 0 if out['after']['exit'] == 0 and all(r['status'] == 'pass' for r in out['after']['cases']) else 1

if __name__ == '__main__':
    raise SystemExit(main())
