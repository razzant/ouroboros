"""Which browser tests a change touches (scripts/browser_select.py), and which jobs its check needs: browserless, over a
small real checkout."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from ouroboros.preflight_runner import LANE_EXCLUSION_EXPR
from scripts import browser_select as sel
from tests.test_preflight_runner import _make_repo

ROOT = Path(__file__).resolve().parents[1]
UI = "import pytest\npytestmark = [pytest.mark.ui_browser]\n"
ROOM, CARDS, HELPED = "tests/test_room_work_browser.py", "tests/test_living_cards_browser.py", "tests/test_capsules_browser.py"
MIXED, PLAIN = "tests/test_mixed.py", "tests/test_plain.py"


@pytest.fixture
def change(tmp_path, monkeypatch):
    """``change(files)`` edits the checkout over its one commit and answers ``plan``."""
    repo = _make_repo(tmp_path, {
        ROOM: UI + "# drives room_work.js\ndef test_room(): pass\n", CARDS: UI + "# reads web/modules/chat_cards.js\ndef test_cards(): pass\n",
        HELPED: UI + "from tests import capsule_support\ndef test_capsule(): pass\n", PLAIN: "def test_x(): pass\n",
        MIXED: "import pytest\n\n@pytest.mark.ui_browser\ndef test_page(): pass\n\ndef test_words(): pass\n",
        **{f"tests/test_hub_{n}_browser.py": UI + "# style.css\ndef test_x(): pass\n" for n in range(sel.WIDE + 1)}, "web/room_work.css": "a {}\n"})
    monkeypatch.setattr(sel, "REPO", repo)
    monkeypatch.setattr(sel, "SENTINELS", (f"{CARDS}::test_cards",))

    def plan(**files):
        subprocess.run(["git", "checkout", "-q", "--", "."], cwd=repo, check=True)
        subprocess.run(["git", "clean", "-fdq"], cwd=repo, check=True)
        for path, text in files.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text, encoding="utf-8")
        return sel.plan("HEAD")
    return plan


def test_a_browser_test_is_one_whose_code_carries_the_marker():
    kept = {
        "a list": UI + "def test_x(): pass\n", "one mark": "pytestmark = pytest.mark.ui_browser\ndef test_x(): pass\n",
        "its own": "@pytest.mark.ui_browser\ndef test_x(): pass\n", "called": "@marks.ui_browser()\ndef test_x(): pass\n",
        "its class": "@pytest.mark.ui_browser\nclass TestK:\n    def test_x(self): pass\n",
        "a class attribute": "class TestK:\n    pytestmark = mark.ui_browser\n    def test_x(self): pass\n",
        "beside parameters": "pytestmark = [mark.ui_browser, mark.parametrize('e', ENGINES)]\ndef test_x(e): pass\n"}
    for how, text in kept.items():
        assert list(sel.lane_tests(text).values()) == [{"screens"}], how
    for text in ('UI = "pytestmark = [pytest.mark.ui_browser]"\ndef test_x(): pass\n', "# pytest.mark.ui_browser\ndef test_x(): pass\n"):
        assert list(sel.lane_tests(text).values()) == [{"systems"}], text
    one = "@pytest.mark.parametrize('e', [0, pytest.param(1, marks=pytest.mark.ui_browser)])\ndef test_x(e): pass\n"
    assert sel.lane_tests(one) == {"test_x": {"screens", "systems"}}  # its other parameters run where the rest does
    assert sel.lane_tests("@pytest.mark.ui_browser_docker\ndef test_x(): pass\n") == {"test_x": set()}  # in neither job
    assert sel.lane_tests("@pytest.mark.ui_browser\ndef helper(): pass\n") == {} and sel.lane_tests("def test_x(:") is None
    assert LANE_EXCLUSION_EXPR == " and ".join(f"not {mark}" for mark in ("integration", "browser", "ui_browser", *sel.ELSEWHERE[2:]))


def test_a_change_runs_the_screens_it_names_and_what_names_it(change):
    cards = f"{CARDS}::test_cards"  # the sentinel: with whatever touches the interface
    assert change(**{"web/room_work.css": "b {}\n"}) == ([cards, ROOM], [])  # called after it
    assert change(**{"web/modules/chat_cards.js": "1\n"}) == ([CARDS, cards], [])  # names it; the file is untracked
    assert change(**{"tests/capsule_support.py": "x = 1\n"}) == ([HELPED, cards], [])  # a helper it imports
    assert change(**{ROOM: UI + "def test_room(): assert 1\n"}) == ([cards, ROOM], [])
    assert change(**{"tests/test_torn_browser.py": UI + "def test_x(:\n"}) == ([cards, "tests/test_torn_browser.py"], [])
    assert change(**{"tests/conftest.py": "", "docs/x.md": ""}) == ([cards], [])  # what every browser test loads


def test_a_name_too_many_modules_hold_selects_none_of_them_and_says_so(change):
    chosen, (note,) = change(**{"web/style.css": "b {}\n"})
    assert chosen == [f"{CARDS}::test_cards"] and note.startswith(f"{sel.WIDE + 1} browser modules name web/style.css")
    chosen, _notes = change(**{"tests/common.py": "x = 1\n", **{
        f"tests/test_hub_{n}_browser.py": UI + "import tests.common\ndef test_x(): pass\n" for n in range(sel.WIDE + 1)}})
    assert f"{CARDS}::test_cards" in chosen  # a helper too common to say which test it touches still asks for the screens
    chosen, _notes = change(**{"web/hub_3.css": "b {}\n", "tests/test_hub_3_browser.py": UI + "# hub_3.css, style.css\ndef test_x(): pass\n"})
    assert "tests/test_hub_3_browser.py" in chosen


def test_a_change_that_touches_no_screen_runs_none(change):
    for path in ("docs/x.md", "loop.py", PLAIN, "web/tests/chat.test.js", "uv.lock", "scripts/run_tests.py"):
        assert change(**{path: "x = 1\n"}) == ([], []), path
        assert sel.legs("HEAD", ["linux", "windows"], []) == ["linux", "windows"], path
    change(**{"web/room_work.css": "b {}\n"})
    assert sel.legs("HEAD", ["linux", "windows"], []) == ["linux", "windows", "screens"]


@pytest.mark.parametrize("named,jobs", [
    ([PLAIN], ["windows"]), ([ROOM], ["screens"]), ([ROOM, PLAIN], ["windows", "screens"]),
    ([MIXED], ["windows", "screens"]),  # one browser test must not take the others off their system
    ([f"{MIXED}::test_page[webkit]"], ["screens"]), ([f"{MIXED}::test_words"], ["windows"]),
    (["web/tests/chat.test.js"], ["windows"]), (["tests/test_gone.py"], ["windows"])])
def test_named_tests_go_where_each_of_them_runs(change, named, jobs):
    assert sel.legs("HEAD", ["windows"], named) == jobs


def test_the_sentinels_are_tests_of_this_repository():
    for sentinel in sel.SENTINELS:
        module, _, test = sentinel.partition("::")
        assert sel.lane_tests((ROOT / module).read_text(encoding="utf-8"))[test] == {"screens"}


def test_the_workflow_asks_for_its_jobs_on_a_bare_interpreter():
    done = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "scripts/browser_select.py"), "--base", "HEAD",
                           "--systems", "linux", "--tests=" + PLAIN], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout) == (0, 'legs=["linux"]\n'), done.stderr
