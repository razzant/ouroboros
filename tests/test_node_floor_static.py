"""A selected run's Node floor names the web tests that read sources outside the lane's own inputs (#5253).

``test_selection.NODE_FLOOR_TESTS`` runs on every selected change; any change under web/, skills/ or
tests/fixtures/ runs every web test. A web test reading anything else (Python, above all) belongs in the floor,
or a change to what it reads would select none of it. A cheap ratchet, no dependency analysis: it reads the
``../../`` paths (web/tests up to the repository) each web test spells, so a path built some other way at run
time escapes it, and a test it flags may still read nothing that a floor member does not.
"""
from pathlib import Path
import re

from ouroboros import test_selection

ROOT = Path(__file__).resolve().parents[1]
_ABOVE_WEB = re.compile(r"""\.\./\.\./([^'"`\s)]*)""")
_LANE_INPUTS = ("skills/", "tests/fixtures/", "web/")
# Web tests that open the repository root itself but read only the lane's own inputs, by review.
_ROOT_READERS_OF_INPUTS = {"tests/settings_paths.test.js": "walks web/modules, web/app.js and skills/ only"}


def _reads_beyond_inputs(path: Path) -> list:
    return sorted({target for target in _ABOVE_WEB.findall(path.read_text(encoding="utf-8"))
                   if not target.startswith(_LANE_INPUTS)})


def test_every_web_test_reading_beyond_the_lane_inputs_is_in_the_node_floor():
    unclassified = {}
    for path in sorted((ROOT / "web" / "tests").glob("*.test.js")):
        name = path.relative_to(ROOT / "web").as_posix()
        if name in test_selection.NODE_FLOOR_TESTS or name in _ROOT_READERS_OF_INPUTS:
            continue
        if beyond := _reads_beyond_inputs(path):
            unclassified[name] = beyond
    assert not unclassified, (
        "these web tests read outside web/, skills/ and tests/fixtures/, so a selected run of a change to what "
        f"they read runs none of them: add each to test_selection.NODE_FLOOR_TESTS ({unclassified})")


def test_each_floor_member_and_reviewed_root_reader_is_still_what_it_is_named_for():
    """A floor member that stops reading beyond the inputs, or vanishes, is a stale entry to remove."""
    for name, reads in {**test_selection.NODE_FLOOR_TESTS, **_ROOT_READERS_OF_INPUTS}.items():
        path = ROOT / "web" / name
        assert path.is_file() and reads, name
        assert _reads_beyond_inputs(path), f"{name} no longer reads beyond the Node lane's inputs"
