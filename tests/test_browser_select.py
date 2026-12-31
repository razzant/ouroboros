"""Which browser tests a change touches (scripts/browser_select.py), and which jobs its check needs: browserless, over a
small real checkout."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ouroboros.preflight_runner import LANE_EXCLUSION_EXPR
from scripts import browser_select as sel

ROOT = Path(__file__).resolve().parents[1]
UI = "import pytest\npytestmark = [pytest.mark.ui_browser]\n"
ROOM, CARDS, HELPED = "tests/test_room_work_browser.py", "tests/test_living_cards_browser.py", "tests/test_capsules_browser.py"
MIXED, PLAIN = "tests/test_mixed.py", "tests/test_plain.py"
AGENT = "tests/test_agent_actions.py"
CASES = """from pytest import mark as m, param as case
import pytest

screen = m.browser
@m.parametrize("engine", [
    case(0, marks=[screen], id="remote"),
    pytest.param(1, marks=m.integration, id="paid"),
    pytest.param(2, id="default"),
])
class TestActions:
    def test_one(self, engine):
        from ouroboros.tools import browser
        browser.open(engine)

@pytest.fixture(params=[case("small"), case("live", marks=m.integration)])
def stand(request): return request.param

def test_stand(stand): pass
"""


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    files = {
        ROOM: UI + "# drives room_work.js\ndef test_room(): pass\n", CARDS: UI + "# reads web/modules/chat_cards.js\ndef test_cards(): pass\n",
        HELPED: UI + "from tests import capsule_support\ndef test_capsule(): pass\n", PLAIN: "def test_x(): pass\n",
        MIXED: "import pytest\n@pytest.mark.ui_browser\n@pytest.mark.parametrize('e', ['webkit'])\ndef test_page(e): pass\n\ndef test_words(): pass\n",
        AGENT: CASES + "# drives target.js and uses action_helper\n", "web/tests/chat.test.js": "test('sends', () => {})",
        **{f"tests/test_hub_{n}_browser.py": UI + "from ouroboros import common\n# style.css\ndef test_x(): pass\n"
           for n in range(sel.WIDE + 1)}, "web/room_work.css": "a {}\n"}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    monkeypatch.setattr(sel, "REPO", tmp_path)
    monkeypatch.setattr(sel, "SENTINELS", (f"{CARDS}::test_cards",))
    return files


@pytest.fixture
def change(checkout):
    """Only the diff tests need Git. Compare edits and untracked files with one immutable tree."""
    repo = sel.REPO
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    base = subprocess.check_output(["git", "write-tree"], cwd=repo, text=True).strip()
    edited = set()

    def plan(**files):
        for path in edited - files.keys():
            if path in checkout:
                (repo / path).write_text(checkout[path], encoding="utf-8")
            else:
                (repo / path).unlink()
        edited.clear()
        edited.update(files)
        for path, text in files.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text, encoding="utf-8")
        return sel.plan(base)
    plan.base = base
    return plan


def test_a_browser_test_is_one_whose_code_carries_the_marker():
    kept = {
        "a list": UI + "def test_x(): pass\n", "one mark": "pytestmark = pytest.mark.ui_browser\ndef test_x(): pass\n",
        "its own": "@pytest.mark.ui_browser\ndef test_x(): pass\n", "called": "@marks.ui_browser()\ndef test_x(): pass\n",
        "its class": "@pytest.mark.ui_browser\nclass TestK:\n    def test_x(self): pass\n",
        "a class attribute": "class TestK:\n    pytestmark = mark.ui_browser\n    def test_x(self): pass\n",
        "beside parameters": "pytestmark = [mark.ui_browser, mark.parametrize('e', ENGINES)]\ndef test_x(e): pass\n",
        "browser alias": "from pytest import mark as tag\n@tag.browser\nclass TestK:\n    def test_x(self): pass\n",
        "assigned": "on_page = pytest.mark.browser\npytestmark = [on_page]\ndef test_x(): pass\n",
        "all parameters": "@m.parametrize('e', [pytest.param(0, marks=m.browser)])\ndef test_x(e): pass\n"}
    for how, text in kept.items():
        assert list(sel.lane_tests(text).values()) == [{"screens"}], how
    for text in ('UI = "pytestmark = [pytest.mark.ui_browser]"\ndef test_x(): pass\n', "# pytest.mark.ui_browser\ndef test_x(): pass\n",
                 "@patch.object(app.browser, 'enter')\ndef test_x(): pass\n",
                 "@mark.parametrize('e', [app.browser, app.ui_browser])\ndef test_x(e): pass\n"):
        assert list(sel.lane_tests(text).values()) == [{"systems"}], text
    one = "@pytest.mark.parametrize('e', [0, pytest.param(1, marks=pytest.mark.ui_browser)])\ndef test_x(e): pass\n"
    assert sel.lane_tests(one) == {"test_x": {"screens", "systems"}}  # its other parameters run where the rest does
    assert sel.lane_tests("@pytest.mark.ui_browser_docker\ndef test_x(): pass\n") == {"test_x": set()}  # in neither job
    assert sel.lane_tests("@pytest.mark.ui_browser\ndef helper(): pass\n") == {} and sel.lane_tests("def test_x(:") is None
    assert LANE_EXCLUSION_EXPR == " and ".join(f"not {mark}" for mark in (sel.ELSEWHERE[0], *sel.SCREENS, *sel.ELSEWHERE[1:]))


def test_a_change_runs_the_screens_it_names_and_what_names_it(change):
    cards = f"{CARDS}::test_cards"  # the sentinel: with whatever touches the interface
    assert change(**{"web/room_work.css": "b {}\n"}) == ([cards, ROOM], [])  # called after it
    assert change(**{"web/modules/chat_cards.js": "1\n"}) == ([CARDS, cards], [])  # names it; the file is untracked
    assert change(**{"tests/capsule_support.py": "x = 1\n"}) == ([HELPED, cards], [])  # a helper it imports
    assert change(**{ROOM: UI + "def test_room(): assert 1\n"}) == ([cards, ROOM], [])
    assert change(**{"tests/test_torn_browser.py": UI + "def test_x(:\n"}) == ([cards, "tests/test_torn_browser.py"], [])
    assert change(**{"tests/conftest.py": "", "docs/x.md": ""}) == ([cards], [])  # what every browser test loads
    for path, text in ((AGENT, CASES), ("web/target.js", "1"), ("tests/action_helper.py", "pass")):
        assert change(**{path: text}) == ([AGENT, cards], [])
    torn = "tests/test_new.py"
    assert change(**{torn: "pytestmark = pytest.mark.browser\ndef test_x(:\n"}) == ([cards, torn], [])


def test_browser_tool_edits_find_imports_and_calls_without_other_screens(checkout, monkeypatch):
    consumers = ["from ouroboros.tools.browser import _ensure_browser", "import ouroboros.tools.browser_session as session",
                 "from ouroboros import chromium_runtime as runtime",
                 "from ouroboros import config, browser_policy", "tools.execute('browse_page', page)",
                 "tools.execute_result(name='browser_action', args={})", "steps = [{'tool': 'browser_action', 'arguments': {}}]"]
    expected = [AGENT, f"{CARDS}::test_cards"]
    for index, use in enumerate(consumers):
        path = f"tests/test_consumer_{index}.py"
        (sel.REPO / path).write_text(UI + f"def test_x(): {use}\n", encoding="utf-8")
        expected.append(path)
    (sel.REPO / ROOM).write_text(UI + "# from ouroboros.tools import browser\ndef test_x(): page.goto('about:blank')\n",
                                 encoding="utf-8")
    for path in ("ouroboros/tools/browser.py", "ouroboros/tools/browser_session.py", "ouroboros/browser_policy.py",
                 "ouroboros/chromium_runtime.py", "ouroboros/tools/browser_quiet.js", "ouroboros/tools/registry.py"):
        monkeypatch.setattr(sel, "changed_files", lambda base: [path])
        assert sel.plan("HEAD") == (sorted(expected) if path != "ouroboros/tools/registry.py" else [], []), path


def test_a_name_too_many_modules_hold_selects_none_of_them_and_says_so(change):
    chosen, (note,) = change(**{"web/style.css": "b {}\n"})
    assert chosen == [f"{CARDS}::test_cards"] and note.startswith(f"{sel.WIDE + 1} browser modules name web/style.css")
    chosen, _notes = change(**{"tests/common.py": "x = 1\n", **{
        f"tests/test_hub_{n}_browser.py": UI + "import tests.common\ndef test_x(): pass\n" for n in range(sel.WIDE + 1)}})
    assert f"{CARDS}::test_cards" in chosen  # a helper too common to say which test it touches still asks for the screens
    chosen, _notes = change(**{"web/hub_3.css": "b {}\n", "tests/test_hub_3_browser.py": UI + "# hub_3.css, style.css\ndef test_x(): pass\n"})
    assert "tests/test_hub_3_browser.py" in chosen


def test_a_shared_fixture_keeps_its_small_group_of_importers(checkout, monkeypatch):
    helper = "tests/test_shared.py"
    (sel.REPO / helper).write_text("import pytest\n@pytest.fixture\ndef page(): pass\n", encoding="utf-8")
    monkeypatch.setattr(sel, "changed_files", lambda base: [helper])
    use = "from tests.test_shared import page as view\ndef test_x(view): pass\n"
    (sel.REPO / HELPED).write_text(UI + use, encoding="utf-8")
    others = [f"tests/test_other_{i}.py" for i in range(sel.WIDE + 1)]
    for module in others:
        (sel.REPO / module).write_text("import pytest\npytestmark = pytest.mark.browser\n" + use, encoding="utf-8")
    chosen, (note,) = sel.plan("HEAD")
    assert chosen == [HELPED, f"{CARDS}::test_cards"]
    assert helper in note and str(len(others)) in note
    (sel.REPO / others.pop()).unlink()
    assert sel.plan("HEAD") == (sorted([*chosen, *others]), [])


def test_a_change_that_touches_no_screen_runs_none(change):
    for path in ("docs/x.md", "loop.py", PLAIN, "web/tests/chat.test.js", "uv.lock", "scripts/run_tests.py",
                 "ouroboros/common.py", "supervisor/actions.py"):  # marker text or the right stem in another package
        assert change(**{path: "x = 1\n"}) == ([], []), path
        assert sel.legs(change.base, ["linux", "windows"], []) == ["linux", "windows"], path
    change(**{"web/room_work.css": "b {}\n"})
    assert sel.legs(change.base, ["linux", "windows"], []) == ["linux", "windows", "screens"]


@pytest.mark.parametrize("named,jobs", [
    ([PLAIN], ["windows"]), ([ROOM], ["screens"]), ([ROOM, PLAIN], ["windows", "screens"]),
    ([MIXED], ["windows", "screens"]),  # one browser test must not take the others off their system
    ([f"{MIXED}::test_page[webkit]"], ["screens"]), ([f"{MIXED}::test_words"], ["windows"]),
    (["web/tests/chat.test.js"], ["windows"]), (["web/tests/chat.test.js::sends"], ["windows"]),
    ([AGENT + "::TestActions"], ["windows", "screens"]), ([AGENT + "::test_stand[small]"], ["windows"]),
    ([AGENT + "::TestActions::test_one[remote]"], ["screens"]), ([AGENT + "::TestActions::test_one[default]"], ["windows"])])
def test_named_tests_go_where_each_of_them_runs(checkout, named, jobs):
    assert sel.legs("HEAD", ["windows"], named) == jobs


def test_an_ambiguous_case_needs_the_whole_function(checkout, capsys):
    (sel.REPO / MIXED).write_text("""import pytest
kinds = [pytest.param('agent', marks=pytest.mark.browser), 'plain']

@pytest.mark.parametrize('kind', kinds)
def test_request(kind, tmp_path): pass

@pytest.mark.parametrize('kind', kinds, ids=str.upper)
def test_generated(kind): pass

@pytest.fixture(name='route', params=kinds)
def route_fixture(request): return request.param

def test_route(route): pass

@pytest.mark.parametrize('mode', ['fast'])
@pytest.mark.parametrize('kind', kinds)
def test_composite(kind, mode): pass
""", encoding="utf-8")
    route = MIXED + "::test_route"
    assert sel.named_jobs([route + "[agent]", route + "[plain]"]) == {
        route + "[agent]": {"screens"}, route + "[plain]": {"systems"}}
    for case in ("test_request[agent]", "test_generated[PLAIN]", "test_composite[agent-fast]"):
        name = f"{MIXED}::{case}"
        function = name.partition("[")[0]
        assert sel.legs("HEAD", ["linux"], [function]) == ["linux", "screens"]
        with pytest.raises(ValueError) as refused:
            sel.named_jobs([name])  # --whose asks here before starting either job
        assert name in str(refused.value) and function in str(refused.value).split()

    bad = [MIXED + "::test_request[plain]", "tests/test_gone.py", AGENT + "::test_stand[live]", MIXED + "::test_absent"]
    assert sel.main(["--base", "HEAD", "--tests", " ".join([PLAIN, *bad])]) == 2
    captured = capsys.readouterr()
    assert not captured.out and PLAIN not in captured.err and all(name in captured.err for name in bad)


def test_pytest_owns_composite_generated_and_escaped_case_ids(checkout):
    (sel.REPO / "tests/support.py").write_text(
        "import pytest\n@pytest.fixture(params=['chromium', 'webkit'])\ndef engine(request): return request.param\n",
        encoding="utf-8")
    (sel.REPO / MIXED).write_text("""import pytest
from tests.support import engine

@pytest.mark.ui_browser
@pytest.mark.parametrize("layout", ["phone", "desk"])
def test_layout(engine, layout): pass

@pytest.mark.ui_browser
@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_motion(engine, tmp_path, motion): pass

@pytest.mark.browser
@pytest.mark.parametrize("name", ["webkit", "chromium"])
def test_tool(tmp_path, name): pass
""", encoding="utf-8")
    names = [f"{MIXED}::{case}" for case in ("test_layout[chromium-phone]", "test_motion[webkit-no-preference]", "test_tool[webkit]")]
    assert sel.named_jobs(names) == {name: {"screens"} for name in names}
    for case, source in [
        ("small-chromium", "@pytest.fixture(params=['small'])\ndef stand(request, engine): pass\ndef test_x(stand): pass"),
        ("a0", "@pytest.mark.parametrize('x', ['a', pytest.param('a', marks=pytest.mark.integration)])\ndef test_x(x): pass"),
        (r"\xe9", "@pytest.mark.parametrize('x', [pytest.param('é', marks=pytest.mark.browser)])\ndef test_x(x): pass"),
        ("compact-phone", "@pytest.mark.usefixtures('layout')\n@pytest.mark.parametrize('x', ['compact'])\ndef test_x(x): pass"),
    ]:
        assert sel.lane_tests(UI + source, case) == {"test_x": {"screens"}}, case


def test_the_sentinels_are_tests_of_this_repository():
    for sentinel in sel.SENTINELS:
        module, _, test = sentinel.partition("::")
        assert sel.lane_tests((ROOT / module).read_text(encoding="utf-8"))[test] == {"screens"}


def test_the_workflow_asks_for_its_jobs_on_a_bare_interpreter(checkout, capsys):
    script = sel.REPO / "scripts/browser_select.py"
    script.parent.mkdir()
    script.write_bytes((ROOT / "scripts/browser_select.py").read_bytes())
    (sel.REPO / "tests/test_operator.py").write_text("pytestmark = pytest.mark.skill_smoke\ndef test_skill(): pass\n", encoding="utf-8")
    (sel.REPO / PLAIN).write_text("@patch.object(app.browser, 'open')\ndef test_x(): pass\n", encoding="utf-8")

    def ask(*names):
        return subprocess.run([sys.executable, "-I", "-S", str(script), "--base", "HEAD", "--systems", "linux",
                               "--tests=" + " ".join(names)], cwd=sel.REPO, capture_output=True, text=True, timeout=120)

    assert sel.main(["--base", "HEAD", "--systems", "linux", "--tests", PLAIN]) == 0
    assert capsys.readouterr().out == 'legs=["linux"]\n'
    remote = AGENT + "::TestActions::test_one[remote]"
    done = ask(PLAIN, remote)
    assert (done.returncode, done.stdout) == (0, 'legs=["linux", "screens"]\n'), done.stderr
    unsupported = ["tests/test_operator.py", MIXED + "::test_gone", MIXED + "::test_words[absent]", AGENT + "::test_stand[live]",
                   AGENT + "::TestActions::test_one[paid]", AGENT + "::TestActions::test_one[unknown]"]
    missing = [*unsupported, "tests/test_gone.py"]
    assert sel.main(["--base", "HEAD", "--tests", " ".join(missing)]) == 2
    captured = capsys.readouterr()
    assert not captured.out and all(name in captured.err for name in missing)
    done = ask(PLAIN, remote, *unsupported)
    assert done.returncode != 0 and not done.stdout  # stdout goes straight into GITHUB_OUTPUT
    assert all(name in done.stderr for name in unsupported) and PLAIN not in done.stderr and remote not in done.stderr
