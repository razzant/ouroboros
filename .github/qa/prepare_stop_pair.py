"""Validate and overlay two pinned test files in a disposable Actions checkout."""
from __future__ import annotations

import hashlib
from pathlib import Path

EXPECTED = {
    'tests/_cost_driver.py': 'bfe83461e4fb3e43402a647546a3f748fe3ac4712478dcf6842d3df0e4959655',
    'tests/test_cost_contract.py': '1d7ab8ec0ea0c4f182166fe0f2c96a044b17b331e0d9ddf95f5c7edd5100a8c2',
    'tests/_stand_cache.py': 'b01020d32437e10a98b2b9ea09874d3a3f809427021aaa4feb34ec9a58d943e9',
    'tests/_cost_meter.py': '26632e09569516350d272567e485ad4faa82ed1db741fc9e552653c64441ae77',
}


def replace(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError('expected one exact QA anchor: ' + anchor.splitlines()[0])
    return text.replace(anchor, replacement, 1)


def overlay(inputs, observer):
    if any(hashlib.sha256(inputs[name]).hexdigest() != digest for name, digest in EXPECTED.items()):
        raise ValueError('QA source identity changed')
    driver = inputs['tests/_cost_driver.py'].decode()
    driver = replace(driver, 'from tests._cost_meter import BOUNDARY, CostMeter, tag_of, tagged',
                     'from tests import _qa_stop_pair\nfrom tests._cost_meter import BOUNDARY, CostMeter, tag_of, tagged')
    a = '    response = client.request(method, path, headers={"x-cost-boundary": tag}, **kwargs)\n'
    driver = replace(driver, a, a + '''    if tag == "B5":
        _qa_stop_pair.b5_response(BOUNDARY, result["facts"]["k"],
                                  pathlib.Path(os.environ["OUROBOROS_DATA_DIR"]), response)
''')
    a = '    result.setdefault("responses", {})[tag] = {"status": response.status_code, "bytes": len(response.content)}\n'
    driver = replace(driver, a, a + '''    if tag == "B5":
        _qa_stop_pair.b5_counts(BOUNDARY, result["facts"]["k"], result[tag])
''')
    a = '''    spawned = len(result.get("child_spawns", ()))
    try:
        tagged(tag, one)
'''
    driver = replace(driver, a, '''    watch = tag.startswith(_qa_stop_pair.STOP)
    if watch:
        k = result["facts"]["k"]
        _qa_stop_pair.entered(tag)
        _qa_stop_pair.observe(BOUNDARY, k, root, tag, "before")
    wake_facts = [] if watch else None
''' + a)
    a = '''    _drain(meter, tag, sm, root, stop, result, spawned)
    _mark(result, tag)
    return _summary(meter, tag)
'''
    driver = replace(driver, a, '''    _drain(meter, tag, sm, root, stop, result, spawned, wake_facts=wake_facts)
    _mark(result, tag)
    summary = _summary(meter, tag)
    if watch:
        _qa_stop_pair.observe(BOUNDARY, k, root, tag, "after", sql=_qa_stop_pair.counters(summary),
                              drain_delivery_wake_reads=wake_facts)
    return summary
''')
    a = '           result: Dict[str, Any], spawned: int) -> None:\n'
    driver = replace(driver, a, '           result: Dict[str, Any], spawned: int, *, wake_facts: list | None = None) -> None:\n')
    a = '        if sm._DELIVERY_WAKE.is_set() and not tag.startswith("D:terminal_delivery_replay"):\n'
    driver = replace(driver, a, '''        delivery_wake = sm._DELIVERY_WAKE.is_set()
        if wake_facts is not None:
            wake_facts.append(delivery_wake)
        if delivery_wake and not tag.startswith("D:terminal_delivery_replay"):
''')
    a = '''    pathlib.Path(argv[1]).write_text(json.dumps(result, indent=1, sort_keys=True, default=str), encoding="utf-8")
    return 0
'''
    driver = replace(driver, a, a.removesuffix('    return 0\n') + '''    _qa_stop_pair.driver_written(spec["facts"]["k"], result)
    return 0
''')
    tests = inputs['tests/test_cost_contract.py'].decode()
    tests = replace(tests, 'from tests._stand_cache import STAND_MARKS, measuring',
                    'from tests._stand_cache import STAND_MARKS, measuring, stand')
    a = '''def built_small() -> Dict[str, Any]:
    """The first drive of the stand, over the build itself where this module comes first, as it does in collection order."""
    with measuring(K_SMALL) as counted:
        return counted
'''
    tests = replace(tests, a, '''def built_small() -> Dict[str, Any]:
    """Build and snapshot once; the selected tests only consume small's restored drive."""
    with stand(K_SMALL):
        return {}  # the unselected build-vs-restore test is outside this QA run
''')
    result = {'tests/_cost_driver.py': driver.encode(), 'tests/test_cost_contract.py': tests.encode(),
              'tests/_qa_stop_pair.py': observer}
    for name, data in result.items():
        compile(data, name, 'exec')
    return result


if __name__ == '__main__':
    import os
    import subprocess
    import sys

    if os.environ.get('GITHUB_ACTIONS') != 'true' or len(sys.argv) != 2:
        raise SystemExit('refusing to apply the QA overlay outside its Actions step')
    root = Path.cwd().resolve()
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if head != sys.argv[1] or head not in {
        '34c0ac3f4e47e11b68de98d42a46414832f888c9', '17f8da98274cbc374448b0870a0fac6fa5e69661',
    }:
        raise SystemExit('unexpected product HEAD')
    result = overlay({name: (root / name).read_bytes() for name in EXPECTED},
                     Path(__file__).with_name('stop_pair.py').read_bytes())
    if (root / 'tests/_qa_stop_pair.py').exists():
        raise SystemExit('unexpected pre-existing QA observer')
    for name, data in result.items():
        (root / name).write_bytes(data)
        print(f'{name} {hashlib.sha256(data).hexdigest()}')
