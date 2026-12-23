"""Which browser tests a change touches (scripts/browser_select.py): deterministic and browserless.

What chooses a module, what narrows it to some of its tests, what the full browser lane keeps for itself, and which jobs
of .github/workflows/change-check.yml a change needs.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

from scripts import browser_select as sel

ROOT = Path(__file__).resolve().parents[1]
UI = "import pytest\npytestmark = [pytest.mark.ui_browser]\n"
LIVING, ROOM = sel.SENTINELS
LIVING_TEST, ROOM_TEST = (scenario.split("[", 1)[0] for scenario in (LIVING, ROOM))  # what runs: every engine


def defining(test: str) -> str:
    return f"\n\ndef {test.split('::')[-1]}(engine):\n    assert engine\n"


MODULES = {
    "tests/test_room_work_browser.py": UI + "# drives room_work.js\n" + defining(ROOM_TEST),
    "tests/test_living_cards_browser.py": UI + "# reads web/modules/chat_cards.js\n" + defining(LIVING_TEST),
    "tests/test_composer_capsules_browser.py": UI + "from tests import separate_ui_helper\n",
    **{f"tests/test_hub_{n}_browser.py": UI + "# style.css\n" for n in range(11)},
}
def commits(*files_per_commit):
    return [{"sha": f"{index:040x}", "files": list(files)} for index, files in enumerate(files_per_commit, 1)]


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def repository(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@example.invalid")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "tests").mkdir()
    return tmp_path


# --- selection --------------------------------------------------------------------------------------------------

def test_a_browser_module_is_one_whose_code_declares_the_marker():
    texts = {
        "tests/test_listed.py": UI,
        "tests/test_single.py": "import pytest\npytestmark = pytest.mark.ui_browser\n",
        "tests/test_function.py": "import pytest\n\n@pytest.mark.ui_browser\ndef test_x():\n    pass\n",
        "tests/test_class.py": "import pytest\n\n@pytest.mark.ui_browser\nclass TestK:\n    def test_x(self):\n        pass\n",
        "tests/test_method.py": "from pytest import mark\n\nclass TestK:\n    @mark.ui_browser\n    def test_x(self):\n        pass\n",
        "tests/test_param.py": ("import pytest\n\n@pytest.mark.parametrize('e', [pytest.param(1, marks=pytest.mark.ui_browser)])\n"
                                "def test_x(e):\n    pass\n"),
        "tests/test_broken.py": "import pytest\npytestmark = [pytest.mark.ui_browser\n",  # does not parse: its text
        # A mention declares nothing: this file's own fixtures, a comment, a non-test helper, the Docker lane's marker.
        "tests/test_string.py": 'UI = "import pytest\\npytestmark = [pytest.mark.ui_browser]\\n"\n',
        "tests/test_comment.py": "# pytest.mark.ui_browser runs in the UI lane\ndef test_x():\n    pass\n",
        "tests/test_helper.py": "import pytest\n\n@pytest.mark.ui_browser\ndef helper():\n    pass\n",
        "tests/test_docker.py": "import pytest\npytestmark = [pytest.mark.ui_browser_docker]\n",
        "tests/helpers.py": UI,  # not a test module
    }
    assert set(sel.ui_modules(texts)) == {"tests/test_listed.py", "tests/test_single.py", "tests/test_function.py",
                                          "tests/test_class.py", "tests/test_method.py", "tests/test_param.py",
                                          "tests/test_broken.py"}
    # This very module names the marker in its strings only: it is no browser module, and touching it applies nothing.
    own = (ROOT / "tests/test_browser_select.py").read_text(encoding="utf-8")
    assert "pytest.mark.ui_browser" in own and not sel.declares_ui_browser(own)


def test_a_marker_through_any_name_of_pytest_mark_declares_a_browser_module():
    """Round 6 (b1): `from pytest import mark as m` with `@m.ui_browser` or `pytestmark = m.ui_browser` (listed or
    called) marks the module whatever the base name is; the lane keeps those tests and the window applies."""
    alias = "from pytest import mark as m\n"
    texts = {"tests/test_alias_decorator.py": alias + "\n@m.ui_browser\ndef test_x():\n    pass\n",
             "tests/test_alias_single.py": alias + "pytestmark = m.ui_browser\n\n\ndef test_x():\n    pass\n",
             "tests/test_alias_listed.py": alias + "pytestmark = [m.ui_browser]\n\n\ndef test_x():\n    pass\n",
             "tests/test_alias_called.py": ("import pytest\nmarks = pytest.mark\n\n\nclass TestK:\n    @marks.ui_browser()\n"
                                            "    def test_x(self):\n        pass\n"),
             "tests/test_alias_docker.py": alias + "pytestmark = [m.ui_browser_docker]\n"}
    found = sel.ui_modules(texts)
    assert set(found) == set(texts) - {"tests/test_alias_docker.py"}
    for path, text in found.items():
        assert all(lane for _, _, _, lane in sel.lane_tests(path, text)), path
    assert sel.applicability(["tests/test_alias_decorator.py"], found)[0]


def test_only_interface_changes_apply_and_nothing_else_is_green():
    modules = sel.ui_modules({**MODULES, "tests/test_plain.py": "def test_x(): pass\n"})
    assert set(modules) == set(MODULES)
    plan = sel.select(commits(["docs/x.md", "ouroboros/loop.py"]), modules)
    assert plan["applicable"] is False and plan["args"] == [] and "no commit of the change" in plan["reason"]
    assert sel.select(commits(["web/tests/chat.test.js"]), modules)["applicable"] is True
    assert sel.select(commits(["tests/test_room_work_browser.py"]), modules)["applicable"] is True
    assert sel.select(commits(["tests/separate_ui_helper.py"]), modules)["applicable"] is True  # a helper they name
    assert sel.select(commits(["tests/test_plain.py"]), modules)["applicable"] is False  # an ordinary module
    gone = sel.select(commits(["tests/test_gone_browser.py"]), modules, base_modules={"tests/test_gone_browser.py"})
    assert gone["applicable"] is True


def test_a_change_to_the_shared_browser_infrastructure_runs_the_sentinels_and_says_why():
    for path in ("tests/conftest.py", "tests/browser_lane.py", "conftest.py"):
        plan = sel.select(commits([path]), MODULES)
        assert plan["applicable"] is True and plan["shared"] == [path], path
        assert plan["selected"] == [] and plan["args"] == [LIVING_TEST, ROOM_TEST], path
        assert "shared browser infrastructure" in plan["reason"]


def test_dependencies_and_the_runners_touch_no_screen():
    """The scope is web/, browser tests, their helpers and the browser lane. Dependencies, CI runners and the setup
    action stay with the release and manual lanes (findings 4 and 14)."""
    for path in ("uv.lock", "pyproject.toml", "scripts/ci_retry.py", "scripts/run_tests.py", "tests/ci_evidence.py",
                 "tests/ci_verdicts.py", "tests/ci_accepted.py", ".github/actions/setup-python-env/action.yml",
                 "tests/system_e2e/conftest.py", "scripts/browser_select.py"):
        assert sel.select(commits([path]), MODULES)["applicable"] is False, path


def test_tiers_order_changed_tests_then_name_stems_then_narrow_mentions_and_hubs_select_nothing():
    plan = sel.select(commits(["web/style.css", "web/modules/chat_cards.js"], ["web/room_work.css"],
                              ["tests/test_composer_capsules_browser.py"]), MODULES)
    rows = {row["module"]: row for row in plan["selected"]}
    assert [row["module"] for row in plan["selected"]] == [
        "tests/test_composer_capsules_browser.py", "tests/test_room_work_browser.py", "tests/test_living_cards_browser.py"]
    assert [rows[module]["tier"] for module in rows] == [1, 2, 3]
    assert plan["wide"] == [{"file": "web/style.css", "modules": 11, "by": "mention"}]  # a hub: the full lane's
    assert not any("hub" in module for module in rows)


def test_a_hub_stem_selects_only_the_module_named_exactly_after_it():
    modules = {**{f"tests/test_chat_{n}_browser.py": UI for n in range(11)}, "tests/test_chat_browser.py": UI}
    plan = sel.select(commits(["web/modules/chat.js"]), modules)
    assert [row["module"] for row in plan["selected"]] == ["tests/test_chat_browser.py"]
    assert plan["wide"] == [{"file": "web/modules/chat.js", "modules": 12, "by": "name"}]


def test_the_commits_of_a_change_take_turns_within_a_tier_and_the_cap_names_what_it_leaves_out():
    modules = {f"tests/test_{name}_browser.py": UI for name in ("a1", "a2", "a3", "b")}
    plan = sel.select(commits(["tests/test_a1_browser.py", "tests/test_a2_browser.py", "tests/test_a3_browser.py"],
                              ["tests/test_b_browser.py"]), modules, max_modules=2)
    # By name alone a1 and a2 would run, and the other commit's only test would not.
    assert [row["module"] for row in plan["selected"]] == ["tests/test_a1_browser.py", "tests/test_b_browser.py"]
    assert [(row["module"], row["why"]) for row in plan["dropped"]] == [
        (f"tests/test_{name}_browser.py", "over the cap of 2 modules") for name in ("a2", "a3")]


K_TEXT = ("import pytest\npytestmark = [pytest.mark.ui_browser]\n\n\n@pytest.fixture\ndef page():\n    return 1\n\n\n"
          "@pytest.mark.parametrize('engine', ['chromium', 'webkit'])\ndef test_x(page, engine):\n    assert page\n\n\n"
          "def test_y(page):\n    assert page\n\n\nclass TestK:\n    def test_m(self):\n        assert True\n")
K = "tests/test_k_browser.py"


def test_a_module_chosen_only_for_its_own_change_runs_the_tests_that_hold_it():
    assert sel.changed_tests(K, K_TEXT, {12}) == [f"{K}::test_x"]
    assert sel.changed_tests(K, K_TEXT, {10}) == [f"{K}::test_x"]  # its decorator
    assert sel.changed_tests(K, K_TEXT, {12, 21}) == [f"{K}::TestK::test_m", f"{K}::test_x"]
    assert sel.changed_tests(K, K_TEXT, {7}) is None  # the fixture: every test may read it
    assert sel.changed_tests(K, K_TEXT, set()) is None and sel.changed_tests(K, K_TEXT, None) is None  # unknown lines
    helper = K_TEXT + "\n\ndef testing_helper():\n    return 2\n\n\nclass Helper:\n    def test_n(self):\n        pass\n"
    assert sel.changed_tests(K, helper, {25}) is None and sel.changed_tests(K, helper, {30}) is None
    assert [name for _, _, name in sel.collectable_spans(K, helper)] == [
        f"{K}::test_x", f"{K}::test_y", f"{K}::TestK::test_m"]  # what pytest collects, nothing else
    plan = sel.select(commits([K]), {K: K_TEXT}, lines={K: {12}})
    assert plan["selected"][0]["tests"] == plan["args"] == [f"{K}::test_x"]  # with every parameter it declares


def test_a_test_edit_never_narrows_what_an_independent_product_change_selects():
    """The scopes of every reason are joined: a product file that selects the whole module keeps it
    whole, however narrow the edit of one of its tests was."""
    module = "tests/test_room_work_browser.py"
    alone = sel.select(commits([module]), MODULES, lines={module: {7}})  # a line of the sentinel test's body
    assert alone["selected"][0]["tests"] == [ROOM_TEST]
    both = sel.select(commits(["web/room_work.css"], [module]), MODULES, lines={module: {7}})
    [row] = both["selected"]
    assert row["tests"] is None and row["whole"] is True and row["tier"] == 1
    assert both["args"] == [LIVING_TEST, module]


def test_a_helper_change_in_a_browser_module_reaches_the_modules_that_import_it():
    defining_module = "tests/test_storage_manual_browser.py"
    modules = {defining_module: UI + "\n\ndef _no_overflow(page):\n    return page\n\n\ndef test_manual():\n    pass\n",
               "tests/test_storage_payloads_browser.py": UI + "from tests.test_storage_manual_browser import _no_overflow\n",
               "tests/test_other_browser.py": UI}
    helper = sel.select(commits([defining_module]), modules, lines={defining_module: {5}})
    assert [row["module"] for row in helper["selected"]] == [defining_module, "tests/test_storage_payloads_browser.py"]
    assert helper["selected"][1]["reasons"] == ["imports from test_storage_manual_browser.py"]
    # A change confined to one of its tests reaches no importer.
    body = sel.select(commits([defining_module]), modules, lines={defining_module: {10}})
    assert [row["module"] for row in body["selected"]] == [defining_module]


def test_changed_lines_and_the_base_modules_read_both_revisions(tmp_path):
    repo = repository(tmp_path)
    (repo / "tests/test_k_browser.py").write_text("a\nb\nc\nd\n")
    (repo / "tests/test_gone_browser.py").write_text(UI)
    (repo / "tests/test_unmarked_browser.py").write_text(UI)
    (repo / "tests/test_mention.py").write_text('TEXT = "pytestmark = [pytest.mark.ui_browser]"\n')
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    (repo / "tests/test_k_browser.py").write_text("a\nB\nc\nd\ne\n")
    (repo / "tests/test_unmarked_browser.py").write_text("def test_x():\n    pass\n")
    git(repo, "rm", "-q", "tests/test_gone_browser.py", "tests/test_mention.py")
    git(repo, "commit", "-qam", "head")
    # Line 2 replaces a base line that no base test holds: line 0, the module runs whole (Carbon, round 4).
    assert sel.changed_lines(base, "HEAD", {"tests/test_k_browser.py"}, cwd=repo) == {"tests/test_k_browser.py": {0, 2, 5}}
    assert sel.changed_lines(base, "HEAD", set(), cwd=repo) == {}
    changed = ["tests/test_gone_browser.py", "tests/test_k_browser.py", "tests/test_mention.py",
               "tests/test_unmarked_browser.py"]
    # Deleted or unmarked by the change, a browser module of the base applies; a mention in a string never did.
    assert sel.base_modules(base, changed, {}, cwd=repo) == {"tests/test_gone_browser.py",
                                                             "tests/test_unmarked_browser.py"}


def test_the_sentinels_always_run_and_no_test_is_named_twice():
    plan = sel.select(commits(["web/tests/x.test.js"]), MODULES)
    assert plan["selected"] == [] and plan["args"] == [LIVING_TEST, ROOM_TEST]  # as tests: never a stale param id
    whole = sel.select(commits(["web/room_work.css"]), MODULES)
    assert whole["args"] == [LIVING_TEST, "tests/test_room_work_browser.py"]  # the room sentinel: inside its module


def test_a_sentinel_the_head_no_longer_defines_is_named_and_never_passed():
    renamed = {**MODULES, "tests/test_room_work_browser.py": UI + defining("tests/x.py::test_renamed")}
    plan = sel.select(commits(["web/tests/x.test.js"]), renamed)
    assert plan["args"] == [LIVING_TEST]  # pytest would refuse the whole session over a test it cannot find
    assert [(row["test"], row["present"]) for row in plan["sentinels"]] == [(LIVING_TEST, True), (ROOM_TEST, False)]


CLIENT = "tests/test_client_views_browser.py"
CLIENT_TEXT = UI + "".join(f"\n\ndef {name}():\n    pass\n" for name in (
    "test_example_message_ids_work_on_insecure_and_secure_origins",
    "test_independent_pages_sign_in_configure_and_use_the_real_core",
    "test_copied_builtin_parent_recovers_a_broken_selected_setup",
    "test_builtin_recovery_is_a_whole_working_page_before_and_after_auth"))


def test_only_the_tests_that_start_a_caddy_stay_with_the_full_lane():
    """Decision 7 (A6): the separate-interface module needs Caddy whole; in tests/test_client_views_browser.py only the
    three tests that start a Caddy proxy do, and the rest runs by its ids on its declared engines."""
    caddy = sel.select(commits(["tests/test_separate_ui_browser.py"]), {**MODULES, "tests/test_separate_ui_browser.py": UI})
    assert caddy["selected"] == [] and caddy["excluded"] == [{"module": "tests/test_separate_ui_browser.py",
                                                              "why": sel.CADDY}]
    proxied = [f"{CLIENT}::{name}" for name in ("test_independent_pages_sign_in_configure_and_use_the_real_core",
                                                "test_copied_builtin_parent_recovers_a_broken_selected_setup",
                                                "test_builtin_recovery_is_a_whole_working_page_before_and_after_auth")]
    for lines in (None, {CLIENT: {1}}):  # the module whole (a change outside its tests), and that same reach by line
        plan = sel.select(commits([CLIENT]), {**MODULES, CLIENT: CLIENT_TEXT}, lines=lines)
        [row] = [row for row in plan["selected"] if row["module"] == CLIENT]
        assert row["tests"] == [f"{CLIENT}::test_example_message_ids_work_on_insecure_and_secure_origins"]
        assert row["tests"][0] in plan["args"] and CLIENT not in plan["args"]
        assert sorted(item["module"] for item in plan["excluded"]) == sorted(proxied)
    narrowed = sel.select(commits([CLIENT]), {**MODULES, CLIENT: CLIENT_TEXT}, lines={CLIENT: {9}})  # in a Caddy test
    assert all(row["module"] != CLIENT for row in narrowed["selected"]) and narrowed["excluded"] == [
        {"module": proxied[0], "why": sel.CADDY}]


DOCKER = ("import pytest\n\n\n@pytest.mark.ui_browser\ndef test_page():\n    pass\n\n\n"
          "@pytest.mark.ui_browser_docker\ndef test_docker():\n    pass\n")
D = "tests/test_smoke_browser.py"


def test_a_changed_test_the_lane_deselects_is_excluded_by_the_lane_and_never_passed():
    """Finding 9: a Docker-only test of a browser module (tests/test_ui_smoke_playwright.py) is named as excluded by
    the lane; it is neither run (`-m ui_browser` deselects it) nor counted green."""
    assert [(name, marked) for _, _, name, marked in sel.lane_tests(D, DOCKER)] == [
        (f"{D}::test_page", True), (f"{D}::test_docker", False)]
    only = sel.select(commits([D]), {**MODULES, D: DOCKER}, lines={D: {10}})
    assert only["selected"] == [] and only["excluded"] == [{"module": f"{D}::test_docker", "why": sel.DESELECTED}]
    assert only["args"] == [LIVING_TEST, ROOM_TEST]
    both = sel.select(commits([D]), {**MODULES, D: DOCKER}, lines={D: {6, 10}})
    assert both["selected"][0]["tests"] == [f"{D}::test_page"] and f"{D}::test_page" in both["args"]


def test_a_hunk_that_only_deletes_lines_runs_its_module_whole(tmp_path):
    """Findings 5 and 19: a deleted helper or fixture after a test leaves `@@ -a,n +b,0 @@`, whose line b is the last
    line of the test before it; that test alone would leave the deletion's other readers unrun."""
    repo = repository(tmp_path)
    text = UI + "\n\ndef test_a():\n    pass\n\n\ndef test_b():\n    assert helper()\n"
    (repo / K).write_text(text + "\n\ndef helper():\n    return True\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    (repo / K).write_text(text)
    git(repo, "commit", "-qam", "head")
    lines = sel.changed_lines(base, "HEAD", {K}, cwd=repo)
    assert lines == {K: {0}} and sel.changed_tests(K, text, lines[K]) is None
    plan = sel.select(commits([K]), {**MODULES, K: text}, lines=lines)
    [row] = plan["selected"]
    assert row["module"] == K and row["tests"] is None and K in plan["args"]
    # An ordinary edit inside one test keeps the narrow path.
    (repo / K).write_text(text.replace("assert helper()", "assert helper() is True"))
    git(repo, "commit", "-qam", "edit")
    edited = sel.changed_lines("HEAD~1", "HEAD", {K}, cwd=repo)
    assert sel.changed_tests(K, text, edited[K]) == [f"{K}::test_b"]


def test_a_hunk_that_removes_a_base_helper_beside_a_test_runs_its_module_whole(tmp_path):
    """Round 4 advisory (Carbon 5): `-4,2 +4` deletes a module-level line and rewrites a test's first line; the head
    side alone lies in that test, but the removed base line lies in no base test: the module runs whole."""
    repo = repository(tmp_path)
    (repo / K).write_text(UI + "\nY = 2\ndef test_a():\n    assert True\n\n\ndef test_b():\n    assert Y\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    text = UI + "\ndef test_a(page=None):\n    assert True\n\n\ndef test_b():\n    assert Y\n"
    (repo / K).write_text(text)
    git(repo, "commit", "-qam", "head")
    lines = sel.changed_lines(base, "HEAD", {K}, cwd=repo)
    assert 0 in lines[K] and sel.changed_tests(K, text, lines[K]) is None


def test_an_unparseable_mixed_module_runs_whole():
    """Decisions 3 and 10 (round 4, Astra 3, Neon 10): tests/test_client_views_browser.py, whose three Caddy tests
    the lane excludes, does not parse: it stays a candidate, passed whole (no per-test exclusion it could not
    compute), so its collection error is the session's to report."""
    mixed = "tests/test_client_views_browser.py"
    broken = UI + "\ndef test_independent_pages_sign_in_configure_and_use_the_real_core(:\n    pass\n"
    plan = sel.select(commits([mixed]), {**MODULES, mixed: broken}, lines={mixed: {4}})
    [row_] = [row_ for row_ in plan["selected"] if row_["module"] == mixed]
    assert row_["tests"] is None and mixed in plan["args"]
    assert not any(excluded["module"].startswith(mixed) for excluded in plan["excluded"])


def test_a_base_browser_module_the_head_cannot_parse_runs_whole(tmp_path, monkeypatch):
    """Round 6 (b2): a browser module at the base that the head breaks, with a marker its text test misses
    (`pytest.mark .ui_browser`), is planned whole, so its collection error surfaces."""
    repo = repository(tmp_path)
    for module in ("tests/test_room_work_browser.py", "tests/test_living_cards_browser.py"):
        (repo / module).write_text(MODULES[module])
    broken = "tests/test_broken_browser.py"
    (repo / broken).write_text(UI + "\n\ndef test_a():\n    pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    (repo / broken).write_text("import pytest\npytestmark = [pytest.mark .ui_browser]\n\n\ndef test_a(:\n    pass\n")
    git(repo, "commit", "-qam", "head")
    plan = _in(repo, monkeypatch).plan(base, "HEAD")
    assert plan["applicable"] and broken in plan["args"], plan["args"]
    assert [row_["tests"] for row_ in plan["selected"] if row_["module"] == broken] == [None]


def test_non_ascii_and_control_character_paths_are_read_whole_and_outputs_stay_one_line(tmp_path):
    """Decision 5 (round 4, Astra 5): git quotes such paths in its display format; `-z` reads them as they are, and
    a path written into a single-line Actions output is escaped."""
    repo = repository(tmp_path)
    (repo / "web").mkdir()
    (repo / "web/a.css").write_text("0")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    # A TAB is not a legal Windows file name character, and git for Windows refuses it in the index: build the head
    # commit from tree objects only (`mktree -z`, `commit-tree`), so git holds the exact path bytes the parser must
    # read whole on every platform without the file ever existing on disk or in an index.
    def plumbing(*args, data=b""):
        return subprocess.run(["git", *args], cwd=repo, input=data, check=True, capture_output=True).stdout.decode().strip()

    def blob(text):
        return plumbing("hash-object", "-w", "--stdin", data=text.encode())

    def tree(*entries):
        return plumbing("mktree", "-z", data=b"".join(
            f"{mode} {kind} {sha}\t{name}".encode() + b"\0" for mode, kind, sha, name in entries))

    web = tree(("100644", "blob", blob("0"), "a.css"), ("100644", "blob", blob("1"), "настройки.css"),
               ("100644", "blob", blob("1"), "tab\tname.css"))
    head = plumbing("commit-tree", "-p", base, "-m", "head", tree(("040000", "tree", web, "web")))
    [commit] = sel.window_commits(base, head, cwd=repo)
    assert commit["files"] == ["web/tab\tname.css", "web/настройки.css"]
    applies, why = sel.applicability(["web/a\nb=1.css"], {})
    assert applies and "\n" not in sel.one_line(why) and sel.one_line(why).endswith("web/a\\nb=1.css")
    assert sel.one_line("a\\b\x01") == "a\\\\b\\x01"


def _in(repo, monkeypatch):
    """The selector over another checkout, as a checkout's own copy reads its own."""
    import importlib.util

    (repo / "scripts").mkdir(exist_ok=True)
    shutil.copy(ROOT / "scripts/browser_select.py", repo / "scripts")
    spec = importlib.util.spec_from_file_location("browser_select_of_a_change", repo / "scripts/browser_select.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(repo)
    return module


def test_a_check_asks_only_for_the_jobs_its_tests_need(tmp_path, monkeypatch):
    repo = repository(tmp_path)
    (repo / K).write_text(UI + "\n\ndef test_a():\n    pass\n")
    (repo / "tests/test_plain.py").write_text("def test_x():\n    pass\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    (repo / "loop.py").write_text("x = 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "no screen")
    chosen, both = _in(repo, monkeypatch), ["linux", "windows"]
    assert chosen.legs(base, "HEAD", both, [])[0] == both
    assert chosen.legs(base, "HEAD", both, ["tests/test_plain.py"])[0] == both
    assert chosen.legs(base, "HEAD", both, [K])[0] == ["screens"]  # its tests run in no default lane
    assert chosen.legs(base, "HEAD", ["linux"], [K, "tests/test_plain.py"])[0] == ["linux", "screens"]
    (repo / "web").mkdir()
    (repo / "web/a.css").write_text("a {}\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "a screen")
    assert chosen.legs(base, "HEAD", both, [])[0] == [*both, "screens"]


def test_the_workflow_asks_for_its_jobs_on_a_bare_interpreter():
    done = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "scripts/browser_select.py"), "legs", "--base", "HEAD",
                           "--head", "HEAD", "--systems", "linux", "--tests", ""], cwd=ROOT, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0 and done.stdout.startswith('legs=["linux"]\nwhy='), done.stdout + done.stderr
