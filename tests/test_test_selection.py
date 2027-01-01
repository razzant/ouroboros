"""The deterministic minimum and author widening on candidate-owned source."""
from fnmatch import fnmatch
import json
import os
from pathlib import Path

import pytest

from ouroboros import test_selection as selection
import subprocess


def write(repo, path, text="def test_ok(): pass\n", newline=None):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline=newline)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(selection, "FLOOR_TESTS", {"tests/test_floor.py": "a verification invariant"})
    write(tmp_path, "tests/test_floor.py")
    write(tmp_path, "tests/test_direct.py", "from ouroboros import leaf\n")
    write(tmp_path, "tests/test_nested.py", "def test_x():\n    import ouroboros.leaf as x\n")
    write(tmp_path, "tests/test_unrelated.py", "import ouroboros.leafish\n")
    write(tmp_path, "tests/test_indirect.py", "from ouroboros import consumer\n")
    write(tmp_path, "ouroboros/consumer.py", "from ouroboros import leaf\n")
    return tmp_path


def test_leaf_selects_only_direct_importers_and_changed_tests_above_floor(repo):
    result = selection.select_from_paths(repo, ["ouroboros/leaf.py", "tests/test_indirect.py"], base="base")
    assert result.tier == "selected"
    assert set(result.files) == {"tests/test_floor.py", "tests/test_direct.py", "tests/test_nested.py", "tests/test_indirect.py"}
    assert result.record()["omitted_files"] == 1
    assert result.policy and result.base == "base"


@pytest.mark.parametrize("path", [
    "tests/conftest.py", "pyproject.toml", "tests/fixtures/sample.json",
    "ouroboros/preflight_probe.py", "ouroboros/test_bytecode.py",  # the gate's plugin and its warm: apparatus too
    "ouroboros/preflight_packages.py",  # what a packaged gate's passes import
    "ouroboros/host_memory.py",  # the memory reading behind test admission and the overload stop
])
def test_verification_changes_require_full(repo, path):
    result = selection.select_from_paths(repo, [path], base="base")
    assert result.tier == "full"
    assert len(result.files) == result.available
    assert (path, "verification apparatus changed") in result.reasons


def test_a_changed_helper_selects_what_reaches_it_through_other_helpers_and_nothing_else(repo):
    write(repo, "tests/_world.py", "world = 1\n")
    write(repo, "tests/_stand.py", "from tests._world import world\n")
    write(repo, "tests/fixtures/rows.py", "from tests import _stand\n")
    write(repo, "tests/_other.py", "other = 1\n")
    importers = {
        "tests/test_direct.py": "from tests._world import world\n",
        "tests/test_through.py": "from tests._stand import world\n",
        "tests/test_deep.py": "def test_x():\n    from tests.fixtures import rows\n",
    }
    for path, source in {**importers, "tests/test_other.py": "from tests._other import other\n"}.items():
        write(repo, path, source)
    result = selection.select_from_paths(repo, ["tests/_world.py"], base="base")
    assert result.tier == "selected"
    assert set(result.files) == {"tests/test_floor.py", *importers}
    assert ("tests/test_through.py", "direct import: tests._stand") in result.reasons


@pytest.mark.parametrize("configuration", ["tests/conftest.py", "tests/system_e2e/conftest.py", "tests/ci_evidence.py"])
def test_a_helper_pytest_configuration_loads_is_full_and_a_test_only_helper_is_not(repo, configuration):
    """The fixture a configuration file reaches runs for every test, through another helper too."""
    write(repo, "tests/_guard.py", "guard = 1\n")
    write(repo, "tests/_bridge.py", "from tests._guard import guard\n")
    write(repo, "tests/test_guarded.py", "from tests._guard import guard\n")
    assert selection.select_from_paths(repo, ["tests/_guard.py"], base="base").tier == "selected"
    write(repo, configuration, "from tests._bridge import guard\n")
    result = selection.select_from_paths(repo, ["tests/_guard.py"], base="base")
    assert result.tier == "full" and ("tests/_guard.py", "verification apparatus changed") in result.reasons


def test_a_child_script_nothing_imports_is_full_and_a_deleted_helper_selects_stale_importers(repo):
    """A test starts it by path: its consumers cannot be traced, and the floor alone would prove nothing."""
    write(repo, "tests/_child.py", "print('started by path')\n")
    write(repo, "tests/_only_for_child.py", "value = 1\n")
    write(repo, "tests/s1_host.py", "from tests._only_for_child import value\n")
    for path in ("tests/_child.py", "tests/_only_for_child.py"):
        assert selection.select_from_paths(repo, [path], base="base").tier == "full"
    write(repo, "tests/test_stale.py", "from tests._gone import helper\n")
    result = selection.select_from_paths(repo, ["tests/_gone.py"], base="base")
    assert result.tier == "selected" and "tests/test_stale.py" in result.files


def test_a_broken_helper_refuses_the_graph_only_when_a_helper_must_be_traced(repo):
    write(repo, "tests/_broken.py", "def broken(:\n")
    write(repo, "tests/_fine.py", "fine = 1\n")
    assert selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base").tier == "selected"
    with pytest.raises(ValueError, match="import scan unavailable for tests/_broken.py"):
        selection.select_from_paths(repo, ["tests/_fine.py"], base="base")
    assert selection.select_from_paths(repo, ["tests/_fine.py", "pyproject.toml"], base="base").tier == "full"


def test_no_product_hub_or_fraction_threshold(repo):
    for i in range(12):
        write(repo, f"tests/test_hub_{i}.py", "from ouroboros.leaf import api\n")
    result = selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base")
    assert result.tier == "selected"
    assert len(result.files) == 15


def test_a_changed_test_module_selects_its_direct_importers_and_no_other_consumer(repo):
    write(repo, "tests/test_hub.py")
    write(repo, "tests/test_hub_extra.py")
    importers = {
        "tests/test_by_from.py": "from tests.test_hub import helper\n",
        "tests/test_by_module.py": "import tests.test_hub as hub\n",
        "tests/test_by_package.py": "from tests import test_hub\n",
        "tests/test_by_function.py": "def test_x():\n    from tests.test_hub import helper\n",
        **{f"tests/test_fan_{i}.py": "from tests.test_hub import helper\n" for i in range(12)},  # no fan-out threshold
    }
    for path, source in importers.items():
        write(repo, path, source)
    write(repo, "tests/test_lookalike.py", "from tests.test_hub_extra import helper\n")  # shares the hub's prefix only
    write(repo, "tests/test_transitive.py", "from tests.test_by_from import helper\n")  # imports an importer
    result = selection.select_from_paths(repo, ["tests/test_hub.py"], base="base")
    assert result.tier == "selected"
    assert set(result.files) == {"tests/test_floor.py", "tests/test_hub.py", *importers}
    assert ("tests/test_hub.py", "changed test module") in result.reasons
    assert all((path, "direct import: tests.test_hub") in result.reasons for path in importers)


def test_reasons_name_every_changed_module_an_importer_binds_and_an_unimported_test_stays_alone(repo):
    write(repo, "tests/test_hub.py")
    write(repo, "tests/test_both.py", "from ouroboros import leaf\nfrom tests.test_hub import helper\n")
    ordinary = selection.select_from_paths(repo, ["tests/test_unrelated.py"], base="base")
    assert ordinary.files == ("tests/test_floor.py", "tests/test_unrelated.py")
    result = selection.select_from_paths(repo, ["ouroboros/leaf.py", "tests/test_hub.py"], base="base")
    assert ("tests/test_direct.py", "direct import: ouroboros.leaf") in result.reasons
    assert ("tests/test_both.py", "direct import: ouroboros.leaf, tests.test_hub") in result.reasons


def test_an_unreadable_module_blocks_a_test_only_change_unless_full_is_requested(repo):
    write(repo, "tests/test_hub.py")
    write(repo, "tests/test_broken.py", "not python !!!")
    with pytest.raises(ValueError, match="import scan unavailable for tests/test_broken.py"):
        selection.select_from_paths(repo, ["tests/test_hub.py"], base="base")
    full = selection.select_from_paths(repo, ["tests/test_hub.py"], base="base", full_tests=True, test_reason="repair pending")
    assert full.tier == "full"


@pytest.mark.parametrize("apparatus", ["tests/conftest.py", "tests/test_floor.py", "server.py"])
def test_a_changed_test_module_never_narrows_a_full_escalation(repo, apparatus):
    write(repo, "tests/test_hub.py")
    write(repo, "tests/test_by_from.py", "from tests.test_hub import helper\n")
    result = selection.select_from_paths(repo, ["tests/test_hub.py", apparatus], base="base")
    assert result.tier == "full" and len(result.files) == result.available


@pytest.mark.parametrize("path", ["server.py", "ouroboros/__init__.py", "supervisor/update_merge.py"])
def test_body_cutover_and_recovery_changes_require_full(repo, path):
    # The package init carries the adoption hook: it is cutover, not an ordinary hub of imports.
    result = selection.select_from_paths(repo, [path], base="base")
    assert result.tier == "full" and (path, "body cutover/recovery changed") in result.reasons
    assert selection.select_from_paths(repo, ["ouroboros/body_candidate.py"], base="base").tier == "selected"


def test_inherited_widening_keeps_present_consumers_declared_full_and_both_reasons(repo):
    earlier = {"extra_tests": ["tests/test_indirect.py", "tests/test_deleted.py"], "full_tests": False,
               "test_reason": "reads leaf by path"}
    joined = selection.inherit_widening(repo, {"extra_tests": ("tests/test_direct.py",), "full_tests": False,
                                               "test_reason": "dynamic consumer"}, earlier)
    assert joined == {"extra_tests": ("tests/test_direct.py", "tests/test_indirect.py"), "full_tests": False,
                      "test_reason": "dynamic consumer; reads leaf by path"}
    assert selection.inherit_widening(repo, dict(extra_tests=(), full_tests=False, test_reason=""),
                                      {"full_tests": True, "test_reason": "broad"})["full_tests"] is True
    assert selection.inherit_widening(repo, dict(extra_tests=(), full_tests=False, test_reason=""), {}) == {
        "extra_tests": (), "full_tests": False, "test_reason": ""}


def test_author_can_widen_dynamic_consumers_or_request_full(repo):
    result = selection.select_from_paths(repo, ["prompts/SYSTEM.md"], base="base",
                                         extra_tests=["tests/test_indirect.py"], test_reason="dynamic consumer")
    assert result.files == ("tests/test_floor.py", "tests/test_indirect.py")
    assert ("tests/test_indirect.py", "author widening: dynamic consumer") in result.reasons
    full = selection.select_from_paths(repo, [], base="base", full_tests=True, test_reason="unknown impact")
    assert full.tier == "full" and ("*", "author requested full: unknown impact") in full.reasons


@pytest.mark.parametrize("extra,full,reason", [
    (["tests/test_direct.py"], False, ""), ([], True, ""),
    (["tests/missing.py"], False, "consumer"), (["../tests/test_direct.py"], False, "consumer"),
    ([], "yes", "consumer"), ([], False, None),
])
def test_invalid_widening_fails_before_execution(repo, extra, full, reason):
    with pytest.raises(ValueError):
        selection.select_from_paths(repo, [], base="base", extra_tests=extra, full_tests=full, test_reason=reason)


def test_a_missing_floor_is_a_block_even_for_full(repo):
    (repo / "tests/test_floor.py").unlink()
    with pytest.raises(ValueError, match="required gate floor is missing"):
        selection.select_from_paths(repo, ["uv.lock"], base="base")


def test_an_unparseable_import_graph_requires_explicit_widening(repo):
    write(repo, "tests/test_direct.py", "not python !!!")
    with pytest.raises(ValueError, match="import scan unavailable"):
        selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base")
    assert selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base",
                                       full_tests=True, test_reason="inspect collection failure").tier == "full"


def test_repeated_selection_parses_only_modules_whose_content_changed(repo, monkeypatch):
    parsed = []
    scan = selection.direct_imports
    monkeypatch.setattr(selection, "_IMPORT_SCANS", {})
    monkeypatch.setattr(selection, "direct_imports", lambda source, path: parsed.append(path) or scan(source, path))
    first = selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base")
    assert len(parsed) == 5  # every test module once
    assert selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base") == first and len(parsed) == 5
    write(repo, "tests/test_unrelated.py", "from ouroboros import leaf\n")  # an edit is read again
    assert "tests/test_unrelated.py" in selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base").files
    assert parsed[5:] == ["tests/test_unrelated.py"]


def test_git_candidate_includes_dirty_untracked_deleted_and_renamed_inputs(repo):
    """#5253: these Python changes alone keep the Node lane its floor; an untracked and then a renamed web test, each
    read while it is the lane's only changed input, run every web test."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode().strip()

    def node_inputs(selected):  # the changes that made every web test run
        return {path for path, reason in selected.reasons if reason == "Node lane input changed: every web test runs"}
    git("init", "-q")
    git("config", "user.email", "selection@example.invalid")
    git("config", "user.name", "Selection tests")
    write(repo, "ouroboros/leaf.py", "before = 1\n")
    web_suite(repo)
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    git("mv", "ouroboros/leaf.py", "ouroboros/renamed.py")
    write(repo, "tests/test_new.py")
    write(repo, "tests/test_indirect.py", "def test_changed(): pass\n")
    result = selection.select_tests(repo)
    assert result.base == base
    assert set(result.changed) == {"ouroboros/leaf.py", "ouroboros/renamed.py", "tests/test_new.py", "tests/test_indirect.py"}
    assert {"tests/test_direct.py", "tests/test_nested.py", "tests/test_new.py"} <= set(result.files)
    assert result.node_tests == NODE_FLOOR and not node_inputs(result)  # Python only, a deleted module included
    assert selection.refresh_selection(repo, result) == result
    write(repo, "web/tests/new.test.js", "// untracked\n")
    untracked = selection.select_tests(repo)
    assert untracked.node_tests is None and node_inputs(untracked) == {"web/tests/new.test.js"}
    (repo / "web/tests/new.test.js").unlink()
    git("mv", "web/tests/sentinel.test.js", "web/tests/moved.test.js")
    renamed = selection.select_tests(repo)
    assert renamed.node_tests is None
    assert node_inputs(renamed) == {"web/tests/sentinel.test.js", "web/tests/moved.test.js"}  # both sides of the rename
    assert selection.refresh_selection(repo, renamed) == renamed
    with pytest.raises(subprocess.CalledProcessError):
        selection.select_tests(repo, base="missing-base")


def test_each_commit_still_selects_a_change_a_later_commit_reverted(repo):
    """A post-merge window spans first-parent commits (``--each-commit``): an edit to a test module that a later commit
    restores leaves the range's net diff, yet the red it exposed still fails at the head."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode().strip()
    git("init", "-q")
    git("config", "user.email", "selection@example.invalid")
    git("config", "user.name", "Selection tests")
    git("add", ".")
    git("commit", "-qm", "base")
    base, original = git("rev-parse", "HEAD"), (repo / "tests/test_unrelated.py").read_text(encoding="utf-8")
    for text in ("def test_exposed(): assert False\n", original):  # the edit, then its revert
        write(repo, "tests/test_unrelated.py", text)
        git("commit", "-qam", "change")
    assert selection.select_tests(repo, base=base).changed == ()
    result = selection.select_tests(repo, base=base, each_commit=True)
    assert result.changed == ("tests/test_unrelated.py",) and "tests/test_unrelated.py" in result.files


@pytest.mark.parametrize("action", ["rename", "remove"])
def test_a_removed_or_renamed_test_module_selects_the_importers_it_would_break(repo, action):
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode().strip()
    write(repo, "tests/test_hub.py")
    write(repo, "tests/test_by_from.py", "from tests.test_hub import helper\n")
    git("init", "-q")
    git("config", "user.email", "selection@example.invalid")
    git("config", "user.name", "Selection tests")
    git("add", ".")
    git("commit", "-qm", "base")
    if action == "rename":
        git("mv", "tests/test_hub.py", "tests/test_hub_renamed.py")
    else:
        git("rm", "-q", "tests/test_hub.py")
    result = selection.select_tests(repo)
    assert "tests/test_hub.py" in result.changed
    assert "tests/test_by_from.py" in result.files  # its import of the old name no longer resolves
    assert "tests/test_hub.py" not in result.files  # a removed module has nothing to run
    assert set(result.files) == {"tests/test_floor.py", "tests/test_by_from.py", *(
        ["tests/test_hub_renamed.py"] if action == "rename" else [])}


@pytest.mark.parametrize("eol", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("autocrlf", ["false", "true"])
def test_a_release_bump_alone_stays_selected_but_other_carrier_edits_run_full(repo, eol, autocrlf):
    def write_carrier(path, text):
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.replace("\n", eol).encode("utf-8"))

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode().strip()
    git("init", "-q")
    git("config", "user.email", "selection@example.invalid")
    git("config", "user.name", "Selection tests")
    git("config", "core.autocrlf", autocrlf)
    git("config", "core.safecrlf", "false")
    project = '[project]\nname = "ouroboros"\nversion = "{}"\ndependencies = [{}]\n'
    write_carrier("VERSION", "7.7.0-rc.1\n")
    dependency = '"example==7.7.0rc1"'
    write_carrier("pyproject.toml", project.format("7.7.0rc1", dependency))
    write_carrier("web/package.json", '{\n  "version": "7.7.0-rc.1"\n}\n')
    git("add", ".")
    git("commit", "-qm", "base")
    write_carrier("VERSION", "7.7.0-rc.2\n")  # P9: every numbered release bumps the carriers
    write_carrier("pyproject.toml", project.format("7.7.0rc2", dependency))
    write_carrier("web/package.json", '{\n  "version": "7.7.0-rc.2"\n}\n')
    base = git("rev-parse", "HEAD")
    write_carrier("pyproject.toml", project.format("7.7.0rc2", '"example==7.7.0rc2"'))
    assert selection.select_tests(repo).tier == "full"
    write_carrier("pyproject.toml", project.format("7.7.0rc2", dependency))
    assert selection.select_tests(repo).tier == "selected"
    git("commit", "-qam", "version only")
    assert selection.select_tests(repo, base=base, each_commit=True).tier == "selected"
    write_carrier("pyproject.toml", project.format("7.7.0rc2", '"requests"'))
    result = selection.select_tests(repo)
    assert result.tier == "full" and ("pyproject.toml", "verification apparatus changed") in result.reasons
    git("commit", "-qam", "dependency")
    write_carrier("pyproject.toml", project.format("7.7.0rc2", dependency))
    git("commit", "-qam", "restore dependencies")
    assert selection.select_tests(repo, base=base).tier == "selected"
    replay = selection.select_tests(repo, base=base, each_commit=True)
    assert replay.tier == "full" and ("pyproject.toml", "verification apparatus changed") in replay.reasons


def test_the_whole_suites_list_is_every_test_module_pytest_finds_in_this_checkout(pytestconfig):
    """A long run starts in parts made of this list alone (`preflight_inventory.parts`). A module behind a linked folder is
    not in it, and every part would skip it in silence; on Windows one named in capitals would run in every part."""
    root = Path(selection.__file__).resolve().parents[1]
    found = {Path(folder, name).relative_to(root).as_posix() for folder, _, names in os.walk(root / "tests", followlinks=True)
             for name in names if fnmatch(name.lower(), "test_*.py")}
    assert found == set(selection.select_from_paths(root, [], base="HEAD", full_tests=True, test_reason="its list").files)
    assert pytestconfig.getini("python_files") == ["test_*.py"]  # a module of another pattern would run in every part


def test_floor_exists_in_this_checkout():
    root = Path(__file__).resolve().parents[1]
    assert all((root / path).is_file() and invariant for path, invariant in selection.FLOOR_TESTS.items())


def test_a_change_an_inventory_reads_as_data_runs_its_pin_and_stays_selected():
    """An inventory reads its sources as data, so changing them selects its pin through no import: a book
    chapter (#3187), a new folder named like a data-layout entry (#3235) and a control's text (#3207) each
    left the target red while the selection of its merge never named the pin. The pin runs for every change
    now (source checks for architecture, byte equality for UI), and these changes still select nothing else
    and never escalate to full: beside it a book chapter runs the book witnesses (#5178) and the chapter
    witnesses (#6754), and a file of the interface its static witnesses and every web test."""
    root = Path(__file__).resolve().parents[1]
    witnesses = {path.relative_to(root).as_posix() for path in (root / "tests").glob("test_*_static.py")}
    for change, beside, node in (("docs/architecture/01-high-level-architecture.md",
                                  set(selection.BOOK_WITNESSES) | set(selection.CHAPTER_WORDS_WITNESSES),
                                  tuple(sorted(selection.NODE_FLOOR_TESTS))),
                                 ("docs/llm-rating/data/latest.json", set(), tuple(sorted(selection.NODE_FLOOR_TESTS))),
                                 ("web/modules/onboarding_wizard.js", witnesses, None)):
        result = selection.select_from_paths(root, [change], base="base")
        assert "tests/test_generated_inventories.py" in result.files, change
        assert result.tier == "selected" and set(result.files) == set(selection.FLOOR_TESTS) | beside, change
        assert result.node_tests == node, change


def test_the_named_witnesses_exist_in_this_checkout():
    """A renamed witness would silently stop running (absent ones are skipped for synthetic trees); the Node floor's
    own check is tests/test_node_floor_static.py."""
    root = Path(__file__).resolve().parents[1]
    assert all((root / path).is_file() for path in (*selection.BOOK_WITNESSES, *selection.DOMAIN_WITNESSES,
                                                      *selection.CHAPTER_WORDS_WITNESSES, selection.BOOT_WITNESS))


NODE_FLOOR = tuple(sorted(selection.NODE_FLOOR_TESTS))


def web_suite(repo):
    """Every Node floor member and a sentinel as the web tests of ``repo``."""
    for name in (*NODE_FLOOR, "tests/sentinel.test.js"):
        write(repo, f"web/{name}", "// a web test\n")


def test_a_selected_run_takes_the_node_floor_and_the_lanes_own_inputs_run_every_web_test(repo):
    """#5253: the whole Node lane took most of a selected run; its floor covers readers of files outside the lane."""
    web_suite(repo)
    write(repo, "tests/test_rows.py", "from tests.fixtures import rows\n")
    write(repo, "tests/fixtures/rows.py", "rows = 1\n")
    narrow = selection.select_from_paths(repo, ["ouroboros/leaf.py", "docs/DESIGN.md", "prompts/SYSTEM.md"], base="b")
    assert narrow.tier == "selected" and narrow.node_tests == NODE_FLOOR
    assert all(dict(narrow.reasons)[f"web/{path}"] == "Node floor: reads " + reads
               for path, reads in selection.NODE_FLOOR_TESTS.items())
    assert narrow.record()["node_tests"] == list(NODE_FLOOR) and narrow.scope().keys() == {
        "base", "policy", "changed", "extra_tests", "full_tests", "test_reason"}  # the scope a receipt binds
    # The record a run keeps in memory is the one its JSON copies read back (selection.json, events, exhibits).
    assert narrow.record() == json.loads(json.dumps(narrow.record())) and narrow.record()["reasons"][0] == list(
        narrow.reasons[0])
    for change in ("web/app.js", "web/tests/sentinel.test.js", "skills/call/widget.js", "tests/fixtures/rows.py",
                   *sorted(selection._NODE_RUNTIME)):  # the pin and what `resolve_node` reaches it through
        result = selection.select_from_paths(repo, [change, "ouroboros/leaf.py"], base="b")
        assert result.tier == "selected" and result.node_tests is None, change
        assert (change, "Node lane input changed: every web test runs") in result.reasons, change
    # A full tier, the author's full_tests, each commit's history and a --defer-full leg run every web test, with no
    # Node reason; the leg's Python scope stays the plain selection's.
    plain = selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="b")
    deferred = selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="b", whole_node=True)
    assert (deferred.tier, deferred.files) == (plain.tier, plain.files) and plain.node_tests == NODE_FLOOR
    for result in (selection.select_from_paths(repo, ["pyproject.toml"], base="b"),
                   selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="b", full_tests=True, test_reason="x"),
                   selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="b", each_commit=True), deferred):
        assert result.node_tests is None and not any(path.startswith("web/") for path, _ in result.reasons)


def test_a_tree_without_a_node_floor_member_runs_every_web_test_and_one_without_web_tests_none(repo):
    web_suite(repo)
    (repo / "web" / NODE_FLOOR[0]).unlink()
    result = selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="b")
    assert result.node_tests is None
    assert (f"web/{NODE_FLOOR[0]}", "Node floor member missing: every web test runs") in result.reasons
    for path in (repo / "web" / "tests").iterdir():
        path.unlink()
    # No suite: no lane, nothing to name, and never the whole one a record could take for every web test run.
    bare = selection.select_from_paths(repo, ["web/app.js"], base="b", whole_node=True)
    assert bare.node_tests == () and bare.record()["node_tests"] == []  # selection.json: [], never null
    assert not any(path.startswith("web/") for path, _ in bare.reasons)
    assert selection.node_scope(["ouroboros/leaf.py"], ()) == selection.node_scope([], (), whole=True) == ((), [])


def test_the_policy_digest_binds_the_node_floor(monkeypatch):
    before = selection.policy_digest()
    monkeypatch.setattr(selection, "NODE_FLOOR_TESTS", {**selection.NODE_FLOOR_TESTS, "tests/extra.test.js": "x"})
    assert selection.policy_digest() != before


@pytest.mark.parametrize("change,books", [
    ("BIBLE.md", True), ("docs/DESIGN.md", True), ("docs/architecture/06-4-self-change-and-review.md", True),
    ("prompts/SYSTEM.md", True), ("prompts/notes/extra.txt", True), ("ouroboros/domains.toml", True),
    ("README.md", False), ("docs/llm-rating/data/latest.json", False), ("ouroboros/prompts.py", False),
])
def test_a_runtime_book_runs_the_book_witnesses_and_the_domain_manifest_its_own(repo, change, books):
    """#5178: the books the body reads at run time are data to their witnesses, which no import selects."""
    present = (*selection.BOOK_WITNESSES, *selection.DOMAIN_WITNESSES)
    for path in present:
        write(repo, path)
    result = selection.select_from_paths(repo, [change], base="b")
    expected = (set(selection.BOOK_WITNESSES) | (set(selection.DOMAIN_WITNESSES) if change.endswith(".toml") else set())
                if books else set())
    assert result.tier == "selected" and set(result.files) == {"tests/test_floor.py"} | expected
    assert all(dict(result.reasons)[path].startswith(("book witness", "domain witness")) for path in expected)
    # A full run names none of them, and a tree without them (a synthetic one) skips them.
    full = selection.select_from_paths(repo, [change, "pyproject.toml"], base="b")
    assert not any(reason.startswith(("book witness", "domain witness")) for _, reason in full.reasons)
    for path in present:
        (repo / path).unlink()
    assert set(selection.select_from_paths(repo, [change], base="b").files) == {"tests/test_floor.py"}


def test_an_edited_handbook_chapter_selects_the_chapter_words_witnesses_and_a_full_run_names_none(repo):
    """#6754: the tests that ask a chapter for its own words read the handbooks as data — most through
    tests/_governance_docs_shared.py — which no import of theirs names: a chapter edited alone selected
    none of them and left the modules that pin their words red only after the merge. A changed handbook
    chapter or entrypoint selects the witnesses beside the ordinary scope; a book or a prompt the
    witnesses do not read does not, a full run names no witness, and a tree without them (a synthetic
    one) skips them."""
    for witness in selection.CHAPTER_WORDS_WITNESSES:
        write(repo, witness)
    for change in ("docs/architecture/01-high-level-architecture.md", "docs/development/01-role-and-authority.md",
                   "docs/ARCHITECTURE.md", "docs/DEVELOPMENT.md"):
        result = selection.select_from_paths(repo, [change], base="base")
        assert result.tier == "selected", change
        assert set(result.files) == {"tests/test_floor.py"} | set(selection.CHAPTER_WORDS_WITNESSES), change
        assert all((witness, "chapter witness: a handbook chapter changed") in result.reasons
                   for witness in selection.CHAPTER_WORDS_WITNESSES), change
    for change in ("BIBLE.md", "prompts/SYSTEM.md", "docs/DESIGN.md", "ouroboros/domains.toml"):
        assert not set(selection.CHAPTER_WORDS_WITNESSES) & set(
            selection.select_from_paths(repo, [change], base="base").files), change
    full = selection.select_from_paths(repo, ["docs/architecture/01-high-level-architecture.md", "pyproject.toml"],
                                       base="base")
    assert full.tier == "full" and not any("chapter witness" in reason for _, reason in full.reasons)
    for witness in selection.CHAPTER_WORDS_WITNESSES:
        (repo / witness).unlink()
    assert set(selection.select_from_paths(repo, ["docs/architecture/01-high-level-architecture.md"], base="base").files) == {
        "tests/test_floor.py"}


def test_a_real_chapter_edit_selects_the_chapter_words_witnesses_in_this_checkout():
    """The proof on the living tree (#6754): a chapter of either handbook and its entrypoint each select
    the witnesses beside the ordinary scope; a book the witnesses do not read names none of them as a
    chapter witness (one of them is a floor member, so the reasons tell the two apart)."""
    root = Path(__file__).resolve().parents[1]
    for change in ("docs/architecture/13-live-calls-and-built-in-skills.md", "docs/development/01-role-and-authority.md",
                   "docs/ARCHITECTURE.md", "docs/DEVELOPMENT.md"):
        result = selection.select_from_paths(root, [change], base="base")
        assert set(selection.CHAPTER_WORDS_WITNESSES) <= set(result.files), change
        assert all((witness, "chapter witness: a handbook chapter changed") in result.reasons
                   for witness in selection.CHAPTER_WORDS_WITNESSES), change
    for change in ("BIBLE.md", "prompts/SYSTEM.md", "docs/DESIGN.md"):
        result = selection.select_from_paths(root, [change], base="base")
        assert not any(reason.startswith("chapter witness") for _, reason in result.reasons), change


def test_a_change_to_the_interface_runs_its_static_witnesses_and_nothing_else_does(repo):
    """The interface's static witnesses read web/ as data, so no import selects them: a stylesheet edited alone
    ran none and left the target red after its merge (#3308, #3311). A stylesheet, a module, the page or a Node
    fixture under web/ selects every tests/test_*_static.py by name; a document, product code or another kind of
    file does not, and a change that already runs everything names no witness."""
    write(repo, "tests/test_shell_static.py")
    write(repo, "tests/test_marks_static.py")
    write(repo, "tests/test_statically.py")
    write(repo, "tests/system_e2e/test_deep_static.py")
    witnesses = {"tests/test_shell_static.py", "tests/test_marks_static.py"}
    for change in ("web/ui.css", "web/modules/pages.js", "web/index.html", "web/tests/dom_fixture.js"):
        result = selection.select_from_paths(repo, [change], base="base")
        assert result.tier == "selected" and set(result.files) == {"tests/test_floor.py"} | witnesses, change
        assert all("static witness of the interface" in dict(result.reasons)[path] for path in witnesses), change
    for change in ("docs/DESIGN.md", "ouroboros/unused.py", "web/fonts/readme.txt", "site/app.js"):
        result = selection.select_from_paths(repo, [change], base="base")
        assert set(result.files) == {"tests/test_floor.py"}, change
    everything = selection.select_from_paths(repo, ["web/ui.css", "server.py"], base="base")
    assert everything.tier == "full" and not any("static witness" in reason for _, reason in everything.reasons)


def test_one_changed_runtime_python_source_selects_the_voice_census_and_a_full_run_names_no_witness(repo):
    """#5639: the voice census reads the runtime Python roots as data, which no import traces: one changed
    producer under them — an existing module, a new or deleted one, one under supervisor/ — selects it
    beside the ordinary scope and nothing else; a full escalation runs everything and names no witness,
    and a tree without the census (a synthetic one) skips it."""
    census = selection.VOICE_CENSUS
    write(repo, census)
    floor = {"tests/test_floor.py"}
    for change, importers in (("ouroboros/consumer.py", {"tests/test_indirect.py"}),
                              ("ouroboros/new_sender.py", set()), ("ouroboros/gone.py", set()),
                              ("supervisor/controls.py", set()), ("supervisor/deep/notice.py", set())):
        result = selection.select_from_paths(repo, [change], base="base")
        assert result.tier == "selected", change
        assert set(result.files) == floor | importers | {census}, change
        assert (census, "voice census: a scanned runtime Python source changed") in result.reasons, change
    (repo / census).unlink()
    for change in ("ouroboros/leaf.py", "supervisor/controls.py"):
        assert census not in selection.select_from_paths(repo, [change], base="base").files, change
    full = selection.select_from_paths(repo, ["ouroboros/leaf.py", "pyproject.toml"], base="base")
    assert full.tier == "full" and not any("voice census" in reason for _, reason in full.reasons)


def test_changes_outside_the_census_roots_select_no_census(repo):
    """A script, the interface, a book, a prompt and a runtime pin the census does not parse: none reach it."""
    write(repo, selection.VOICE_CENSUS)
    for change in ("scripts/context_gate.py", "web/modules/pages.js", "docs/DESIGN.md", "prompts/SYSTEM.md",
                   "ouroboros/claudexor_runtime_pin.json"):
        result = selection.select_from_paths(repo, [change], base="base")
        assert selection.VOICE_CENSUS not in result.files, change


def test_a_real_sender_edit_selects_the_census_in_this_checkout():
    """The proof on the living tree: the module that sent the unlocalized row (#5639) and a not-yet-existing
    producer each select the census; a script and an interface module do not."""
    root = Path(__file__).resolve().parents[1]
    for change in ("ouroboros/gateway/owner_settings.py", "ouroboros/new_sender.py"):
        assert selection.VOICE_CENSUS in selection.select_from_paths(root, [change], base="base").files, change
    for change in ("scripts/context_gate.py", "web/modules/pages.js"):
        assert selection.VOICE_CENSUS not in selection.select_from_paths(root, [change], base="base").files, change


def test_the_census_selection_covers_exactly_the_sources_the_census_scans():
    """The scan domain is the census's own (E owns tests/test_host_message_voice.py); the selector states it
    once and this pin refuses silent divergence when the census starts scanning other roots."""
    root = Path(__file__).resolve().parents[1]
    from tests import test_host_message_voice as census

    covered = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
               if selection.voice_census_input(p.relative_to(root).as_posix())}
    assert covered == {p.relative_to(root).as_posix() for p in census._runtime_paths()}


def test_a_changed_source_of_the_core_selects_the_reason_code_guard(repo):
    """#6805: the guard reads ouroboros/ as text, so a new reason code without a recorded decision was red only
    after the merge. A changed, new or deleted source there selects it; one the guard does not read does not, a
    full run names no witness, and a tree without the guard skips it."""
    guard = selection.REASON_CODE_GUARD
    write(repo, guard)
    for change in ("ouroboros/leaf.py", "ouroboros/new_producer.py", "ouroboros/tools/gone.py"):
        result = selection.select_from_paths(repo, [change], base="base")
        assert result.tier == "selected" and guard in result.files, change
        assert (guard, "reason-code guard: a Python source it reads changed") in result.reasons, change
    for change in ("supervisor/controls.py", "scripts/context_gate.py", "ouroboros/claudexor_runtime_pin.json"):
        assert guard not in selection.select_from_paths(repo, [change], base="base").files, change
    full = selection.select_from_paths(repo, ["ouroboros/leaf.py", "pyproject.toml"], base="base")
    assert full.tier == "full" and not any("reason-code guard" in reason for _, reason in full.reasons)
    (repo / guard).unlink()
    assert guard not in selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="base").files


def test_reviewed_tool_binds_widening_and_force_uses_full(repo, monkeypatch):
    from types import SimpleNamespace
    from ouroboros.tools import git, review_helpers

    ctx = SimpleNamespace(repo_dir=repo)
    seen = []
    monkeypatch.setattr(git, "_repo_commit_push", lambda c, message, *a, **kw: seen.append(dict(c._commit_test_request)) or "ok")
    monkeypatch.setattr(git, "name_review_record", lambda c, result: result)
    assert git._commit_reviewed(ctx, "commit", extra_tests=["tests/test_indirect.py"], test_reason="runtime lookup") == "ok"
    assert seen == [{"extra_tests": ("tests/test_indirect.py",), "full_tests": False, "test_reason": "runtime lookup"}]
    runs = []
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")
    monkeypatch.setattr("ouroboros.preflight_runner.run_hermetic_pytest", lambda *a, **kw: runs.append(kw))
    review_helpers._run_review_preflight_tests(ctx)
    review_helpers._run_review_preflight_tests(ctx, force=True)
    assert runs[0]["selected"] is True and runs[0]["extra_tests"] == ("tests/test_indirect.py",)
    assert not runs[1].get("selected")
    assert "base" not in runs[0]  # an unbound pre-commit run keeps its HEAD base
    schema = next(t.schema for t in git.get_tools() if t.name == "commit_reviewed")
    assert {"extra_tests", "full_tests", "test_reason"} <= schema["parameters"]["properties"].keys()


def test_a_bound_candidates_post_commit_and_forced_runs_stay_selected_with_its_qualification_scope(monkeypatch):
    from types import SimpleNamespace
    from ouroboros import body_candidate

    request = {"extra_tests": (), "full_tests": False, "test_reason": ""}
    ctx = SimpleNamespace(_commit_test_request=request)
    scoped = {**request, "base": "fork", "extra_tests": ("tests/test_inherited.py",), "test_reason": "earlier"}
    monkeypatch.setattr(body_candidate, "qualification_request", lambda c, r: dict(scoped))
    monkeypatch.setattr(body_candidate, "is_bound", lambda c: False)
    assert selection.commit_test_options(ctx, post_commit=True) == {"selected": True, **request}
    assert selection.commit_test_options(ctx, force=True, post_commit=True) == {}  # serving evolution
    monkeypatch.setattr(body_candidate, "is_bound", lambda c: True)
    assert selection.commit_test_options(ctx) == {"selected": True, **request}  # pre-commit: review admission
    assert selection.commit_test_options(ctx, post_commit=True) == {"selected": True, **scoped}
    assert selection.commit_test_options(ctx, force=True, post_commit=True) == {"selected": True, **scoped}
    assert selection.commit_test_options(SimpleNamespace(), force=True, post_commit=True) == {}  # never requested


def test_an_official_updates_resolution_stays_selected_whoever_forces_its_tests(monkeypatch):
    from types import SimpleNamespace
    from ouroboros.tools import registry_guards

    request = {"extra_tests": ("tests/test_indirect.py",), "full_tests": False, "test_reason": "runtime lookup"}
    for resolving, forced in ((True, {"selected": True, **request}), (False, {})):
        monkeypatch.setattr(registry_guards, "_authorized_managed_update_resolver", lambda ctx, answer=resolving: answer)
        for post_commit in (False, True):
            ctx = SimpleNamespace(_commit_test_request=dict(request))
            assert selection.commit_test_options(ctx, force=True, post_commit=post_commit) == forced
            assert selection.commit_test_options(SimpleNamespace(), force=True, post_commit=post_commit) == (
                {"selected": True} if resolving else {})  # never requested: a run before any commit call


def test_an_official_update_is_measured_from_the_version_it_merges_and_no_file_asks_for_the_whole_suite(repo):
    """Owner's choice A, 23.12.2026: what this installation has apart from the official version, plus the floor. A file that
    gives an ordinary change the whole suite is one more changed file there, and the record says so."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode().strip()

    for path in ("server.py", "official.py"):
        write(repo, path, "value = 1\n")
    write(repo, "tests/test_server.py", "import server\n")
    write(repo, "tests/test_official.py", "import official\n")
    write(repo, selection.BOOT_WITNESS)
    git("init", "-q")
    git("config", "user.email", "selection@example.invalid")
    git("config", "user.name", "Selection tests")
    git("add", ".")
    git("commit", "-qm", "the version both started from")
    trunk = git("symbolic-ref", "--short", "HEAD")
    git("checkout", "-qb", "official")
    write(repo, "official.py", "value = 2\n")
    git("commit", "-qam", "official")
    official = git("rev-parse", "HEAD")
    git("checkout", "-q", trunk)
    for path in ("server.py", "ouroboros/leaf.py", "tests/conftest.py"):
        write(repo, path, "value = 3\n")
    git("add", ".")
    git("commit", "-qm", "mine")
    git("merge", "-q", "--no-commit", "official")

    own = {"server.py", "ouroboros/leaf.py", "tests/conftest.py"}
    chosen = selection.select_tests(repo, base=official, official=True)
    assert (chosen.tier, set(chosen.changed)) == ("selected", own)
    assert set(chosen.files) == {"tests/test_floor.py", "tests/test_server.py", "tests/test_direct.py", "tests/test_nested.py",
                                 selection.BOOT_WITNESS}  # what would undo a body that does not start starts with it
    spared = {path: reason for path, reason in chosen.reasons if reason.endswith("does not ask for the whole suite here")}
    assert set(spared) == {"server.py", "tests/conftest.py"} and "cutover" in spared["server.py"]
    record = chosen.record()
    assert record["rule"].startswith(selection.OFFICIAL_RULE + "a real start of the server + floor") and record["official"] is True
    assert record["rule"].endswith(selection.NOT_CHOSEN) and not chosen.unstarted
    assert selection.refresh_selection(repo, chosen) == chosen
    assert chosen.scope()["policy"] not in ("", selection.policy_digest())  # no adoption takes it for its own selected run
    # A tree that has no such test is told apart: the installed version named it, and a later one may call it otherwise.
    (repo / selection.BOOT_WITNESS).unlink()
    blind = selection.select_tests(repo, base=official, official=True)
    assert blind.unstarted and f"NO proof that the server starts, for this tree lacks {selection.BOOT_WITNESS}" in blind.record()["rule"]
    assert selection.select_tests(repo, base=official, official=True, full_tests=True, test_reason="x").unstarted
    write(repo, selection.BOOT_WITNESS)
    # The person's own line would run what the update brought instead, and an ordinary change of these files everything.
    assert set(selection.select_tests(repo).changed) == {"official.py"}
    ordinary = selection.select_tests(repo, base=official)
    assert ordinary.tier == "full" and ordinary.record()["rule"] == selection.SELECTION_RULE and ordinary != chosen
    assert selection.BOOT_WITNESS not in selection.select_tests(repo).files
    # The resolver still widens to everything where it judges the impact broad.
    asked = selection.select_tests(repo, base=official, official=True, full_tests=True, test_reason="both rewrote the loop")
    assert asked.tier == "full" and ("*", "author requested full: both rewrote the loop") in asked.reasons
    assert not [reason for _path, reason in asked.reasons if "does not ask" in reason]  # everything ran
    wider = selection.select_tests(repo, base=official, official=True, extra_tests=["tests/test_official.py"], test_reason="x")
    for held, request, covered in ((chosen, None, True), (chosen, {"extra_tests": ["tests/test_official.py"]}, False), (
            wider, {"extra_tests": ["tests/test_official.py"]}, True), (wider, {"full_tests": True}, False), (
            asked, {"full_tests": True}, True), (None, {"full_tests": True}, True)):
        assert selection.covers_request(held, request) is covered, (held and held.tier, request)


def test_a_floor_module_the_official_version_retired_is_not_owed_by_its_update(repo, monkeypatch):
    """The body that resolves an update still holds the older floor. A module both versions lack stops no update; one the
    resolution itself drops still does."""
    monkeypatch.setattr(selection, "FLOOR_TESTS", {**selection.FLOOR_TESTS, "tests/test_retired.py": "an older witness"})
    kept = selection.select_from_paths(repo, ["ouroboros/leaf.py"], base="b", escalate=False)
    assert "tests/test_floor.py" in kept.files and "tests/test_retired.py" not in kept.files
    assert "not owed" in dict(kept.reasons)["tests/test_retired.py"]
    for paths, escalate in ((["ouroboros/leaf.py"], True), (["tests/test_retired.py"], False)):
        with pytest.raises(ValueError, match="floor is missing: tests/test_retired.py"):
            selection.select_from_paths(repo, paths, base="b", escalate=escalate)


def test_extra_tests_the_preflight_cannot_run_are_skipped_with_a_note_not_a_refusal(repo):
    """06.11: the schema names what the tests preflight runs; another entry is disclosed, never a refused commit."""
    skipped = []
    kept = selection.validate_widening(repo, ["tests/test_direct.py", "web/tests/chat.test.js", "tests/test_missing.py"],
                                       reason="consumers", skipped=skipped)
    assert kept == ("tests/test_direct.py",) and skipped == ["web/tests/chat.test.js", "tests/test_missing.py"]
    with pytest.raises(ValueError):  # a caller without ``skipped`` refuses, as before
        selection.validate_widening(repo, ["web/tests/chat.test.js"], reason="consumers")

