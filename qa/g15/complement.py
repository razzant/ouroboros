"""One hosted G15 check: run the unobserved/affected cases of the frozen product tree."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest


def digest(nodeid):
    return sha256(nodeid.encode('utf-8')).hexdigest()


def main(manifest_path, receipt_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    reusable = set(manifest['reused_from_mac'])
    needed = set(manifest['must_pass_functions'])
    assert len(reusable) == len(manifest['reused_from_mac']) and needed
    selection = {}
    must_pass = set()
    phases = defaultdict(list)

    class Complement:
        @pytest.hookimpl(trylast=True)
        def pytest_collection_modifyitems(self, config, items):
            counts = Counter(digest(item.nodeid) for item in items)
            # Only carry an exact, unambiguous matching prior pass. Others run or remain absent on this OS.
            reusable_here = {key for key in reusable if counts[key] == 1}
            run, carry = [], []
            available = set()
            for item in items:
                function = item.nodeid.split('[', 1)[0]
                if function in needed:
                    available.add(function)
                    must_pass.add(item.nodeid)
                    run.append(item)
                else:
                    (carry if digest(item.nodeid) in reusable_here else run).append(item)
            if needed - available:
                pytest.exit('Required G15 controls were not collected: ' + ', '.join(sorted(needed - available)),
                            returncode=4)
            assert run and len(run) + len(carry) == len(items) and len(carry) <= len(reusable)
            selection.update(collected=len(items), ran_selection=len(run), reused_from_mac=len(carry),
                             mac_passes_not_reused=len(reusable) - len(carry), required_cases=len(must_pass))
            config.hook.pytest_deselected(items=carry)
            items[:] = run
            print(f'G15 selected: {len(run)} to run, {len(carry)} witnessed on the Mac', flush=True)

        def pytest_runtest_logreport(self, report):
            if report.nodeid in must_pass and not hasattr(report, 'context'):
                phases[report.nodeid].append((report.when, report.outcome))

    sys.path.insert(0, str(Path.cwd()))
    status = int(pytest.main(['-o', 'addopts=', '-q', '--tb=short', '--timeout=300',
                              *manifest['modules']], plugins=[Complement()]))
    missing = [name for name in sorted(must_pass)
               if phases[name] != [(phase, 'passed') for phase in ('setup', 'call', 'teardown')]]
    receipt = {**selection, 'pytest_exit': status, 'required_cases_without_three_passes': missing,
               'python': sys.version.split()[0], 'platform': sys.platform}
    Path(receipt_path).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, sort_keys=True), flush=True)
    return status or (1 if not selection or not must_pass or missing else 0)


if __name__ == '__main__':
    raise SystemExit(main(*sys.argv[1:]))
