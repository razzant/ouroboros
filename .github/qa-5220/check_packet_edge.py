"""Qualification only: run the repository's own packet test at its last accepted and first refused fixture sizes."""
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

NODE = 'tests/test_two_part_brief.py::test_a_tool_less_packet_delivers_at_least_its_measured_delivery'


class PacketEdge:
    def pytest_collection_modifyitems(self, items):
        assert len(items) == 1 and items[0].nodeid == NODE
        module = items[0].module
        rows = [row for row in module.MEASURED_DELIVERY if row[:3] in ((150, 564, 100_000), (150, 565, 100_000))]
        assert [row[-1] for row in rows] == ['diff', 'refused'], rows
        module.MEASURED_DELIVERY = rows  # Select rows only; retain their original expected values and assertions.
        original_freeze = module.freeze_subject

        def observe_freeze(ctx, spec):
            blob = subprocess.check_output(['git', 'show', ':web/modules/fixture.js'], cwd=ctx.repo_dir)
            expected = module._fixture_js(150) + b'// Review one trailing comment.\n'
            assert blob == expected, f'fixture drift: {len(blob)} bytes; {blob.count(bytes([13]))} carriage returns'
            self.seen += 1
            print('Frozen source', rows[self.seen - 1], 'bytes', len(blob), 'sha256', hashlib.sha256(blob).hexdigest(), flush=True)
            return original_freeze(ctx, spec)

        module.freeze_subject = observe_freeze

    def __init__(self):
        self.seen = 0


if __name__ == '__main__':
    sys.path.insert(0, str(Path.cwd()))
    observer = PacketEdge()
    result = pytest.main(['-o', 'addopts=', '-p', 'no:xdist', '-v', '-s', '--tb=short', NODE], plugins=[observer])
    if result:
        raise SystemExit(result)
    assert observer.seen == 2, observer.seen
