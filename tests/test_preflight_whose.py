"""Whose a red test is (``preflight_whose``): the change's, or red before it (owner's choice A of 22.12.2026).

«Тест, красный и без правки, не мешает; сломанный правкой останавливает». The cases below run the real gate over a real
tiny repository: real Git, xdist, pytest-timeout and Node. The comparison's own rules are pure and are checked apart.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from ouroboros import body_adoption, body_candidate, preflight_receipts as receipts, preflight_runner as pr, preflight_whose as whose
from ouroboros.preflight_lanes import SHARED_BY_THE_RUN
from tests._preflight_gate import (  # noqa: F401 -- the gate's shared fixtures
    _ctx, _git, _receipt_files, _tiny_repo, _usable_node, gate_env, receipt_python,
)

# Red on this computer whatever the change does: one more name in its list is a text, not another failure.
HOST = '''import pathlib
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def names():
    return sorted(path.name for path in ROOT.glob("*.missing"))


def test_this_computer_lacks_a_file():
    assert names() == []


def test_a_worker_dies():
    import os
    os._exit(7)


@pytest.mark.exclusive
def test_alone_and_red():
    raise OSError("no such device here")


@pytest.fixture
def left():
    yield
    raise RuntimeError("the teardown leaves something")


def test_red_after_it_passed(left):
    assert True


@pytest.mark.parametrize("n", range(6))
def test_queued_behind_the_dead_worker(n):
    assert n < 6
'''
UNLOADED = "web/tests/unloadable.test.js"
UNIMPORTABLE = "import a_module_this_computer_lacks\n\n\ndef test_never_collected():\n    pass\n"
# Red the first time it runs in a gate's own scratch, green ever after.
FLAKY = '''import pathlib

SEEN = pathlib.Path(__file__).resolve().parents[2] / "seen-once"


def test_red_once():
    first = not SEEN.exists()
    SEEN.touch()
    assert not first
'''
SOUND = '''import os
import pathlib

import pytest

from product import alone, answer, read, ready, start


def test_the_answer():
    assert answer() == 42


def test_red_here_too():
    assert answer() == 42 and False, "red before any change"


@pytest.mark.exclusive
def test_in_the_one_process_pass():
    assert alone() == 42


def test_the_service_starts():
    assert start()


def wait(step):
    assert ready(step), "condition not reached"


def test_waits_twice_through_one_helper():
    wait("first")
    wait("second")


def test_every_kind_is_read(subtests):
    for kind in ("device", "picture"):
        with subtests.test(kind=kind):
            assert read(kind) == kind


def test_a_copy_laid_out_once_per_run():  # as tests/_worlds.py lays one
    shared = pathlib.Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"], "worlds")
    if not shared.is_dir():
        shared.mkdir()
        (shared / "OUROBOROS_TEST_SCRATCH.txt").write_text("process-temp\\n''' + SHARED_BY_THE_RUN + '''worlds of this run\\n")
        (shared / "copy").write_text(pathlib.Path(__file__).parents[1].joinpath("product.py").read_text())
    assert "def answer():\\n    return 42" in (shared / "copy").read_text()
'''
PRODUCT = """import os


def answer():
    return 42


def alone():
    return 42


def read(kind):
    return None if kind == "device" else kind


def ready(step):
    return step == "first"


def start(port="port"):
    try:
        raise {"port": OSError("no such device")}[port]
    except Exception as why:
        raise RuntimeError("the service did not start") from why
"""
WEB = '''const test = require('node:test');
const assert = require('node:assert');
const saves = true, speaks = false;
test('this computer lacks a font', () => assert.strictEqual('Arial', 'Inter'));
test('saves, then speaks', () => {
  assert.equal(saves, true);
  assert.equal(speaks, true);
});
for (const _size of [1, 2]) test('one title of a table', () => assert.ok(true));
'''
UNLOADABLE = "require('../the_module_this_computer_lacks.js');\n"
# A check of the whole session, as the project's own on files its tests left in the repository.
CONFTEST = '''import pathlib


def pytest_sessionfinish(session):
    if not hasattr(session.config, "workerinput") and pathlib.Path(__file__).with_name("left-behind").exists():
        print("LEFT BEHIND")
        session.exitstatus = 1
'''


@pytest.fixture
def repo(tmp_path):
    """A clean starting commit that is already red on this computer in every way a test can be."""
    repo = _tiny_repo(tmp_path, web=_usable_node())
    for name, text in {"tests/test_host.py": HOST, "tests/test_unimportable.py": UNIMPORTABLE, "tests/test_flaky.py": FLAKY,
                       "tests/test_sound.py": SOUND, "tests/conftest.py": CONFTEST, "product.py": PRODUCT, "a.missing": "",
                       **({"web/tests/host.test.js": WEB, UNLOADED: UNLOADABLE} if _usable_node() else {})}.items():
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "red on this computer")
    return repo


@pytest.fixture
def gate(tmp_path, repo, monkeypatch):
    monkeypatch.setattr(receipts, "_baseline", "")
    monkeypatch.setattr(receipts, "_baseline", receipts.capture_executing_source_baseline() or receipts.executing_source_digest())

    def run(phase=pr.PRE_COMMIT_PHASE, **options):
        ctx = _ctx(repo, tmp_path / "canonical")
        return pr.run_hermetic_pytest(repo, ctx=ctx, phase=phase, max_output=20_000, **options), ctx
    return run


def _whose(ctx) -> dict:
    return json.loads((pathlib.Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))["whose"]


def _ids(rows) -> set:
    return {row["id"].split("::", 1)[-1] for row in rows}


HERE = {"test_this_computer_lacks_a_file", "test_a_worker_dies", "test_alone_and_red", "test_red_after_it_passed",
        "test_red_here_too", "test_every_kind_is_read", "test_the_service_starts", "test_waits_twice_through_one_helper",
        "tests/test_unimportable.py"}


def test_a_sound_change_on_a_red_computer_is_accepted_and_every_red_is_named(repo, gate, tmp_path, monkeypatch):
    (repo / "b.missing").write_text("", encoding="utf-8")  # one more name in a list that was red already
    # An argument gets a better name on the way to a failure that was there before.
    (repo / "product.py").write_text(PRODUCT.replace("start(port=", "start(name=").replace("[port]", "[name]"), encoding="utf-8")
    (repo / "tests" / "test_new.py").write_text("def test_new():\n    assert True\n", encoding="utf-8")
    verdict, ctx = gate()
    assert verdict is None, verdict
    record = _whose(ctx)
    assert record["broken"] == record["unsettled"] == []
    assert _ids(record["before"]) == HERE | ({"this computer lacks a font", "saves, then speaks", UNLOADED} if _usable_node() else set())
    assert len(record["before"]) == len(_ids(record["before"]))  # both passes met the module that does not import
    assert _ids(record["flaky"]) == {"test_red_once"}
    assert record["starts"] == [_git(repo, "rev-parse", "HEAD")]

    # Nobody downstream reads "passed": the durable record, the seats' exhibit and the author's answer say what is red.
    (path,) = _receipt_files(tmp_path / "canonical")
    document = json.loads(path.read_text(encoding="utf-8"))
    kept = document["not_this_change"]
    assert document["result"] == receipts.NO_NEW_RED and {said.partition(" (its")[0] for said in kept["before"]} == {
        row["id"] for row in record["before"]}
    assert "tests/test_host.py::test_a_worker_dies (its worker died on both; nothing more is known)" in kept["before"]
    exhibit = receipts.execution_exhibit(ctx)
    assert exhibit["status"] == receipts.NO_NEW_RED and "gate passed" not in receipts.execution_section(exhibit)
    tested = ctx._preflight_test_proof.head
    assert f"({len(record['before'])} red without this change too: " in receipts.reds_note(ctx, tested)
    assert receipts.reds_note(ctx, "a later commit, whose tests were skipped") == ""
    unnamed = {**document, "not_this_change": {**kept, "starts": []}}
    assert receipts._record_problem(unnamed, document["identity"], ()) == "the accepted red tests are not named"
    (moved,) = document["not_this_change"]["reads_otherwise"]
    assert "b.missing" in moved["now"] and "b.missing" not in moved["without"]
    # The author after the commit and the person at the adoption hear of it as the seats do, and of nothing without it.
    caveat, unmoved = "judge whether this change added a failure of its own: " + moved["id"], dict(kept)
    del unmoved["reads_otherwise"]
    assert caveat in receipts.reds_note(ctx, tested) and caveat in body_adoption.tests_text({"not_this_change": kept})
    assert "judge" not in body_adoption.tests_text({"not_this_change": unmoved})

    # The same candidate asks no test again, and says the same of itself.
    _none, again = gate()
    assert _none is None and again._preflight_test_disclosure["receipt"]["status"] == "reused"
    assert receipts.accepted_reds(again) == receipts.accepted_reds(ctx)
    # A proof whose reds were red on another commit is no proof here, so nothing of it is taken over, its packages neither.
    for starts, reused in ((record["starts"], True), (["another commit"], False)):
        monkeypatch.setattr(pr, "_starting_commits", lambda *_args, starts=starts: (starts, None))
        monkeypatch.setattr(pr.preflight_packages, "RunPackages", lambda *args: pytest.fail(f"taken over: {args[-2] is not None}"))
        with pytest.raises(pytest.fail.Exception, match=f"taken over: {reused}"):
            pr.run_hermetic_pytest(repo, ctx=ctx, phase=pr.PRE_COMMIT_PHASE)


def test_what_the_change_broke_stops_it_beside_the_reds_that_were_there(repo, gate, tmp_path):
    for name, text in {
            "product.py": PRODUCT.replace("    return 42\n", "    raise KeyError('gone')\n", 1).replace(
                "return 42", "return 42 if 'PYTEST_XDIST_WORKER' in os.environ else 41").replace("else kind", "else None").replace(
                '="port"', '="prt"').replace('step == "first"', "step is None"),
            "tests/test_new.py": "def test_new():\n    assert not 'red from birth'\n",
            "tests/test_unimportable.py": "import the_module_this_change_forgot\n" + UNIMPORTABLE,
            **({UNLOADED: "throw new RangeError('this change');\n" + UNLOADABLE,
                "web/tests/host.test.js": WEB.replace("saves = true", "saves = false")} if _usable_node() else {})}.items():
        (repo / name).write_text(text, encoding="utf-8")
    verdict, ctx = gate()
    record = _whose(ctx)
    without = {row["id"].split("::")[-1]: list(row["without"].values()) for row in record["broken"]}
    # A test that was red already and now fails another way was broken too: a name alone would have excused it.
    assert without == {
        "test_the_answer": ["passes"], "test_red_here_too": ["fails another way"], "test_new": ["no such test (new, or renamed)"],
        "test_in_the_one_process_pass": ["passes"],  # asked again on an xdist worker it would pass
        "test_every_kind_is_read": ["fails another way"],  # one of its cases was red already, not this one
        "test_the_service_starts": ["fails another way"],  # the same words over another first error
        "test_waits_twice_through_one_helper": ["fails another way"],  # the same words of its other step
        "test_a_copy_laid_out_once_per_run": ["passes"],  # the copy the changed code laid out answers for no commit before it
        "tests/test_unimportable.py": ["fails another way"],
        **({UNLOADED: ["fails another way"], "saves, then speaks": ["fails another way"]} if _usable_node() else {})}
    assert _ids(record["before"]) == HERE - set(without) | ({"this computer lacks a font"} if _usable_node() else set())
    assert record["unsettled"] == []
    broken, _heading, rest = verdict.partition("RED WITHOUT THIS CHANGE TOO")
    assert f"BROKEN BY THIS CHANGE ({len(without)})" in broken and "KeyError" in broken and "test_alone_and_red" in rest
    assert ctx._preflight_tests_passed is False and not _receipt_files(tmp_path / "canonical")


def test_a_red_session_no_test_owns_stops_the_change_whatever_else_is_red(repo, gate):
    (repo / "tests" / "left-behind").write_text("", encoding="utf-8")
    verdict, ctx = gate()
    assert "LEFT BEHIND" in verdict and ctx._preflight_tests_passed is False
    result = json.loads((pathlib.Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))
    assert result["block_cause"] == "pytest_exit" and "whose" not in result  # nothing was excused: no test was asked


def test_a_starting_commit_that_cannot_be_asked_stops_without_blaming(repo, gate, monkeypatch):
    from ouroboros import preflight_lanes

    monkeypatch.setattr(preflight_lanes.Lanes, "_set_to", lambda self, commit: "the disk is full")
    (repo / "notes.md").write_text("a sound change\n", encoding="utf-8")
    verdict, ctx = gate()
    record = _whose(ctx)
    assert record["broken"] == [] and HERE <= _ids(record["unsettled"]) and "BROKEN" not in verdict
    assert "NOT ESTABLISHED WHOSE" in verdict and "could not be asked (the disk is full)" in verdict
    assert ctx._preflight_tests_passed is False


@pytest.mark.parametrize("resolving", [True, False])
def test_an_official_updates_resolution_answers_for_neither_parents_reds(repo, gate, monkeypatch, resolving):
    """The person's HEAD and the official version are both starting commits of an update's resolution; what an ordinary
    merge brings in is its own change."""
    from ouroboros.tools import registry_guards

    main = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "checkout", "-qb", "official")
    (repo / "tests" / "test_official.py").write_text("def test_red_in_the_official_version_here():\n    assert 0\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "official")
    _git(repo, "checkout", "-q", main)
    (repo / "mine.md").write_text("mine\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "mine")
    _git(repo, "merge", "-q", "--no-edit", "official")
    monkeypatch.setattr(registry_guards, "_authorized_managed_update_resolver", lambda ctx: resolving)
    verdict, ctx = gate(phase="post_commit")
    record, red = _whose(ctx), "test_red_in_the_official_version_here"
    assert (verdict is None) is resolving and (red in _ids(record["before"])) is resolving
    assert (red in _ids(record["broken"])) is not resolving
    assert record["starts"] == [_git(repo, "rev-parse", f"HEAD^{n}") for n in ((1, 2) if resolving else (1,))]


def test_a_candidate_starts_at_the_serving_head_not_at_its_own_last_commit(repo, gate, monkeypatch):
    serving = _git(repo, "rev-parse", "HEAD")
    (repo / "product.py").write_text(PRODUCT.replace("42", "41", 1), encoding="utf-8")
    _git(repo, "commit", "-qam", "a break committed past the gate")
    (repo / "notes.md").write_text("an unrelated edit\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "and one more commit")
    _verdict, ctx = gate(phase="post_commit")
    assert "test_the_answer" in _ids(_whose(ctx)["before"])  # red before the last commit
    verdict, ctx = gate(phase="post_commit", base=serving)
    assert "test_the_answer" in _ids(_whose(ctx)["broken"]) and verdict  # and new to the serving body
    # Before its commit too: the seats must not hear "red before" of what the candidate itself broke.
    monkeypatch.setattr(body_candidate, "is_bound", lambda ctx: True)
    monkeypatch.setattr(body_candidate, "adoption_base", lambda ctx: serving)
    assert pr._starting_commits(repo, pr.PRE_COMMIT_PHASE, None, ctx) == ([serving], None)
    monkeypatch.setattr(body_candidate, "adoption_base", lambda ctx: "")
    assert pr._starting_commits(repo, pr.PRE_COMMIT_PHASE, None, ctx) == ([], None)  # unknown, never its own last commit


@pytest.mark.parametrize("phase", [pr.PRE_COMMIT_PHASE, "post_commit"])
def test_an_official_updates_tests_are_chosen_from_the_version_it_merges(repo, gate, monkeypatch, phase):
    """Before its commit and after it alike, whatever base the caller names; a version Git cannot name leaves everything."""
    from ouroboros import test_selection
    from ouroboros.tools import registry_guards

    main = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _git(repo, "checkout", "-qb", "official")
    (repo / "theirs.md").write_text("theirs\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "official")
    official = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", main)
    (repo / "mine.md").write_text("mine\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "mine")
    _git(repo, "merge", "-q", "--no-commit", "official")
    if phase == "post_commit":
        _git(repo, "commit", "-qm", "resolved")
    monkeypatch.setattr(registry_guards, "_authorized_managed_update_resolver", lambda ctx: True)
    asked = []

    def scope(_tree, **request):
        asked.append(request)
        raise ValueError("enough was seen")

    monkeypatch.setattr(test_selection, "select_tests", scope)
    words = {"extra_tests": ("tests/test_sound.py",), "test_reason": "a reader no import shows"}
    gate(phase=phase, selected=True, base="HEAD", **words)
    assert asked.pop() == {"base": official, "official": True, "full_tests": False, **words}
    _git(repo, "reset", "-q", "--hard", main if phase == pr.PRE_COMMIT_PHASE else "HEAD^1")  # no merge to name it from
    gate(phase=phase, selected=True, **words)
    assert asked[0]["full_tests"] is True and "could not name the official version" in asked[0]["test_reason"]


def test_a_checkout_the_owner_keeps_is_never_set_to_a_starting_commit(tmp_path):
    from ouroboros import preflight_lanes
    from ouroboros.test_environment import declare_scratch, retain_tree
    from tests._shared import retire_synthetic_retention

    lanes = preflight_lanes.Lanes({"path": tmp_path}, tmp_path / "repo", tmp_path, None, 8000,
                                  run_pytest=None, run_web=None, run_git=lambda args: pytest.fail(f"git {args}"))
    assert retain_tree(tmp_path, "explicit preflight debug retention")
    assert "kept for you" in lanes._set_to("a starting commit")
    retire_synthetic_retention(tmp_path, "explicit preflight debug retention")
    # What sessions built for each other goes, unless a folder in it is held too.
    for name in ("worlds", "stands"):
        (tmp_path / name / "trace").mkdir(parents=True)
        declare_scratch(tmp_path / name, "process-temp", owner=f"{SHARED_BY_THE_RUN}{name} of this run")
    assert lanes._forget_built() == "" and not (tmp_path / "worlds").exists() and not (tmp_path / "stands").exists()
    (tmp_path / "worlds" / "trace").mkdir(parents=True)
    declare_scratch(tmp_path / "worlds", "process-temp", owner=f"{SHARED_BY_THE_RUN}worlds of this run")
    assert retain_tree(tmp_path / "worlds" / "trace", "an explicit diagnostic destination")
    assert "kept for you: trace" in lanes._forget_built() and (tmp_path / "worlds" / "trace").exists()
    retire_synthetic_retention(tmp_path / "worlds" / "trace", "an explicit diagnostic destination")


# --- the comparison's own rules -------------------------------------------------------------------------------------

BUG = ["call", ["AssertionError", "tests/t.py::test: assert found == []"], "assert ['a'] == []"]
MORE = ["call", BUG[1], "assert ['a', 'b'] == []"]
OTHER = ["call", ["KeyError", "tests/t.py::test: assert found == []", "product.py::found: raise KeyError()"], "KeyError"]
UNREAD = ["call", [], "its failure could not be read (AssertionError)"]
DIED, ENDED = ["crash", ["worker lost"], ""], ["crash", ["worker lost", "at the test's time limit"], ""]


def _raised(*steps, words="no such device"):
    """A failure whose steps are ``(function, the statement it stood at, what else the function holds)``."""
    return ["call", ["OSError", *(f"{name}: {at}" for name, at, *_rest in steps)], words,
            ["", *(" ".join((*rest, at)) for _name, at, *rest in steps)]]


DEVICE = ("product.py::device", "raise OSError(WHY)")
HERE_BEFORE = _raised(("product.py::start", "return device(port)"), DEVICE)
EDITED = _raised(("product.py::start", "return device(number)"), DEVICE)  # a clearer name on the way
OTHER_WORDS = _raised(("product.py::start", "return device(number)"), DEVICE, words="no such port")
OTHER_PLACE = _raised(("product.py::begin", "return device(number)"), DEVICE)
# Two steps of one function, or of one test through one helper, that give up with the same words.
SECOND = _raised(("t.py::test", "wait(second)", "wait(first)"), ("help.py::wait", "raise OSError(WHY)"))
FIRST = _raised(("t.py::test", "wait(first)", "wait(second)"), ("help.py::wait", "raise OSError(WHY)"))
KEY, NEW_KEY = _raised(("product.py::card", "host = device['id']")), _raised(("product.py::card", "user = profile['id']", "host = device['id']"))
LONGER = _raised(("product.py::card", "host = device['id'].strip()"))
# Web tests record no functions beside their steps, so there two statements are two failures whatever they say.
WEB_SPEAKS, WEB_SAVES = ([*_raised(("web/a.test.js::", at))[:3], []] for at in ("assert.ok(speaks)", "assert.ok(saves)"))


def _judge(seen, *starts, unanswered=()):
    record = whose.judge({"t": [(kind, [failure] if failure else []) for kind, failure in seen]}, unanswered,
                         [(f"start{n}", {"t": (kind, [failure] if failure else [])} if kind else {})
                          for n, (kind, failure) in enumerate(starts)])
    return next((key for key in ("broken", "before", "flaky", "unsettled") if record[key]), ""), record


def test_a_failure_seen_once_beside_a_known_one_is_named():
    _answer, record = _judge([("red", OTHER), ("red", BUG)], ("red", BUG))
    assert _ids(record["before"]) == _ids(record["flaky"]) == {"t"} and record["flaky"][0]["failures"] == [OTHER]


def test_a_refusal_shows_the_case_that_broke_not_the_one_that_was_red_already():
    device, picture = (["call of kind=" + kind, BUG[1], f"assert None == '{kind}'"] for kind in ("device", "picture"))
    record = whose.judge({"t": [("red", [device, picture])] * 2}, [], [("start", {"t": ("red", [device])})])
    text = whose.render({**record, "starts": ["start"]}, 2000)
    # Two failures that end in one helper with one text are told apart by the call that differs.
    twice = whose.judge({"t": [("red", [FIRST])] * 2}, [], [("start", {"t": ("red", [SECOND])})])
    said = whose.render({**twice, "starts": ["start"]}, 2000)
    assert "no such device [t.py::test: wait(first)]" in said and "no such device [t.py::test: wait(second)]" in said
    assert "call of kind=picture" in text and "assert None == 'picture' [tests/t.py::test: assert found == []]" in text
    assert "device" not in text


@pytest.mark.parametrize("seen,starts,answer", [
    ([("red", BUG), ("red", BUG)], [("red", BUG)], "before"),
    ([("red", MORE), ("red", MORE)], [("red", BUG)], "before"),  # another value of the same failure
    ([("red", BUG), ("red", BUG)], [("passed", None)], "broken"),
    ([("red", BUG), ("red", BUG)], [("absent", None)], "broken"),
    ([("red", BUG), ("red", BUG)], [("skipped", None)], "broken"),
    ([("red", OTHER), ("red", OTHER)], [("red", BUG)], "broken"),  # the known red masks nothing
    ([("red", BUG), ("red", OTHER)], [("red", BUG)], "broken"),  # what it says alone is what the start is asked about
    ([("red", ["call", ["Timeout"], "Timeout (>300s)"]), ("red", BUG)], [("red", BUG)], "before"),  # a crowded first run
    ([("red", BUG), ("passed", None)], [], "flaky"),
    ([("red", BUG), ("skipped", None)], [("red", BUG)], "unsettled"),
    ([("red", BUG)], [("red", BUG)], "unsettled"),  # never asked again: the budget ended
    ([("red", BUG), ("red", BUG)], [], "unsettled"),
    ([("red", BUG), ("red", BUG)], [(None, None)], "unsettled"),  # the starting commit gave no answer
    ([("red", BUG), ("red", BUG)], [("passed", None), ("red", BUG)], "before"),  # either parent explains it
    ([("red", BUG), ("red", BUG)], [("passed", None), (None, None)], "unsettled"),
    ([("red", UNREAD), ("red", UNREAD)], [("red", UNREAD)], "unsettled"),  # two unread failures are no known one
    ([("red", BUG), ("red", BUG)], [("red", UNREAD)], "unsettled"),
    ([("red", UNREAD), ("red", UNREAD)], [("passed", None)], "broken"),
    ([("red", EDITED), ("red", EDITED)], [("red", HERE_BEFORE)], "before"),
    ([("red", OTHER_WORDS), ("red", OTHER_WORDS)], [("red", HERE_BEFORE)], "broken"),
    ([("red", OTHER_PLACE), ("red", OTHER_PLACE)], [("red", HERE_BEFORE)], "broken"),
    ([("red", FIRST), ("red", FIRST)], [("red", SECOND)], "broken"),
    ([("red", NEW_KEY), ("red", NEW_KEY)], [("red", KEY)], "broken"),  # a new step before the one that was red
    ([("red", KEY), ("red", KEY)], [("red", NEW_KEY)], "broken"),  # and a step that passed before, once that one is gone
    ([("red", LONGER), ("red", LONGER)], [("red", KEY)], "before"),  # the same step, rewritten around its old words
    ([("red", WEB_SAVES), ("red", WEB_SAVES)], [("red", WEB_SPEAKS)], "broken"),
    ([("red", WEB_SPEAKS), ("red", WEB_SPEAKS)], [("red", WEB_SPEAKS)], "before"),
    ([("red", DIED), ("passed", None)], [], "unsettled"),  # another test may have killed it (CHECKLISTS, Pre-Commit 18)
    ([("red", DIED), ("red", BUG)], [("red", BUG)], "unsettled"),
    ([("red", DIED), ("red", DIED)], [("red", DIED)], "before"),
    ([("red", DIED), ("red", DIED)], [("passed", None)], "broken"),
    ([("red", ENDED), ("passed", None)], [], "flaky"),  # its time limit did, as it fails the test elsewhere
    ([("passed", None)], [], ""),
])
def test_the_answer_to_whose_a_red_is(seen, starts, answer):
    found, record = _judge(seen, *starts)
    assert found == answer and whose.stops(record) is (answer in ("broken", "unsettled"))
    assert bool(whose.excused(record)) is (answer in ("before", "flaky"))


def test_an_interpreter_kept_inside_the_checkout_is_no_part_of_a_failure(tmp_path, monkeypatch):
    """A checkout's own `.venv` puts pytest's frames under its root, and a copy beside it has none of them: counted as
    the tree's statements, they made a red that was there before read as another failure (run 51206147363)."""
    import runpy
    import sys
    from types import SimpleNamespace

    from ouroboros import preflight_inventory as inventory

    inventory.selection_passes(None, temp_root=tmp_path / "scratch")
    (path,) = sorted(pr.probe_dir(tmp_path / "scratch").glob(f"{inventory.MODULE}_*.py"))[:1]
    root = tmp_path / "checkout"
    installed, own, elsewhere = files = [root / ".venv/lib/python3.12/site-packages/_pytest/runner.py", root / "tests/test_a.py",
                                         tmp_path / "elsewhere/test_a.py"]
    for file in files:
        file.parent.mkdir(parents=True)
        file.touch()
    monkeypatch.setattr(sys, "prefix", str(root / ".venv"))
    monkeypatch.chdir(root)
    plugin = runpy.run_path(str(path))
    plugin["pytest_configure"](SimpleNamespace(invocation_params=SimpleNamespace(dir=root)))
    assert plugin["_source_of"](own) == "tests/test_a.py"
    assert {plugin["_source_of"](place) for place in (installed, elsewhere, "<frozen importlib._bootstrap>")} == {""}
    # A worker pytest-timeout ended is told from one the test itself killed.
    ended, died = (plugin["_failure"](SimpleNamespace(failed=True, when="???", ci_timeout_callback=seconds)) for seconds in (300.0, None))
    assert not whose.same_failure([["crash", died["cause"], ""]], [["crash", ended["cause"], ""]])
    # A report another hook made a failure afterwards is told by its words, not as a lost worker.
    skipped = SimpleNamespace(failed=True, when="setup", longrepr="UI_BROWSER_SKIPPED: no Caddy here")
    assert plugin["_failure"](skipped)["cause"] == ["no exception", skipped.longrepr]

    # An error no statement of the tree led to is told by its words, a group by each of its errors, and words by what
    # stays the same in a copy of the tree elsewhere.
    class Group(Exception):
        exceptions = (OSError("left open"), KeyError("name"))
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(tmp_path / "run"))
    cause, within, words = plugin["_cause"](Group(
        f"\x1b[91m<f at 0x7f1a>\x1b[39;49;00m of {root / 'tests/test_a.py'} in {tmp_path / 'run/w/gw3/out.txt'}"))
    assert words.endswith(f"Group: <f at 0x> of {pathlib.Path('tests/test_a.py')} in out.txt; over OSError: left open; over KeyError: 'name'")
    assert cause[2:] == ["OSError", "OSError: left open", "KeyError", "KeyError: 'name'"] and len(within) == len(cause)
    # An error under another one, which no statement of the tree led to, is its type: a library's words name a port.
    outer = ValueError("the service did not answer")
    outer.__cause__ = OSError("port=56392")
    assert plugin["_cause"](outer)[0] == ["ValueError", "ValueError: the service did not answer", "OSError"]
    outer.__cause__ = Group("port=56559")  # nor do the members of a group that lies there
    assert plugin["_cause"](outer)[0] == ["ValueError", "ValueError: the service did not answer", "Group", "OSError", "KeyError"]
    # Two methods of one name are told apart by their classes, and a test by each of the names it may be asked by.
    source = root / "product.py"
    source.write_text("class Backup:\n    def name(self): raise KeyError('name')\nclass Folder(Backup): pass\n", encoding="utf-8")
    classes: dict = {}
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), classes)
    steps = []
    for owner in ("Backup", "Folder"):
        with pytest.raises(KeyError) as raised:
            classes[owner]().name()
        steps.append(plugin["_cause"](raised.value)[0][-1])
    assert steps == [f"product.py::{owner}.name: def name(self): raise KeyError('name')" for owner in ("Backup", "Folder")]
    assert plugin["_names"]("t.py::TestK::test_x[a::b]") == {"t.py", "t.py::TestK", "t.py::TestK::test_x", "t.py::TestK::test_x[a::b]"}


ROWS = [{"event": "collection", "ids": ["t.py::red", "t.py::green"]},
        {"event": "report", "nodeid": "t.py::red", "when": "call", "outcome": "failed", "cause": BUG[1], "text": "\u2028"},
        {"event": "report", "nodeid": "t.py::red", "when": "teardown", "outcome": "passed"},
        {"event": "report", "nodeid": "t.py::green", "when": "teardown", "outcome": "passed"}]
END = {"event": "finish", "exitcode": 1}


@pytest.mark.parametrize("rows,returncode,answers", [
    ([*ROWS, END], 1, ("red", "passed", "absent")),
    ([*ROWS, {**END, "exitcode": None}], 1, ("red", "passed", "absent")),  # Node's reporter does not know its exit status
    ([*ROWS, END], None, ("red", "none", "none")),  # its time ended while it was closing
    ([*ROWS, END], 2, ("red", "none", "none")),  # its launcher found processes left behind
    (ROWS, 1, ("red", "none", "none")),  # it died at its end
    ([*ROWS, {**END, "session_red": True}], 1, ("red", "none", "none")),  # red for more than the tests it names
    ([*ROWS[:1], {"event": "collection", "ids": ["t.py::red"]}, *ROWS[1:], END], 1, ("red", "none", "none")),
    ([ROWS[0], *ROWS[3:], END], 1, ("none", "none", "none")),  # red for nothing it names
    ([ROWS[0], *ROWS[3:], {**END, "exitcode": 0}], 0, ("none", "passed", "absent")),
    ([*ROWS, ROWS[-1], END], 1, ("red", "none", "none")),  # a test reported twice, and a session without its collection
    ([*ROWS[1:], END], 1, ("red", "none", "none")),
    ([*ROWS, {**ROWS[-1], "event": "collector", "nodeid": "t.py::gone", "outcome": "skipped"}, END], 1, ("red", "passed", "skipped")),
])
def test_only_a_session_that_came_to_its_own_end_says_a_test_passed_or_is_not_there(tmp_path, rows, returncode, answers):
    journal = tmp_path / "inventory.jsonl"
    journal.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    session = whose.read_session(journal, returncode)
    assert tuple(session.answer(f"t.py::{name}")[0] for name in ("red", "green", "gone")) == answers
    assert (whose.red_session(returncode, journal) is not None) is (returncode == 1 and answers[1] == "passed")


def test_what_a_recovered_module_brings_is_asked_too_even_when_its_session_ended_early():
    """The module does not import at first; its repeat collects two tests and a dead worker takes the second unrun."""
    red = whose.Session(failures={"t.py": [["collect", ["ImportError"], ""]]}, collected=True, whole=True)
    early = whose.Session(expected=frozenset({"t.py::a", "t.py::b"}), finished=frozenset({"t.py::a"}), collected=True, whole=True)
    asked = []

    def alone(ids):
        asked.append(ids)
        return early if ids == ["t.py"] else early._replace(expected=frozenset(ids), finished=frozenset(ids))
    tries, unanswered = whose.attempts(red, None, alone)
    assert asked == [["t.py"], ["t.py::b"]] and unanswered == [] and tries["t.py::b"] == [("passed", [])]


NOTES = '''const test = require('node:test');
test('a note of its own', (t) => t.diagnostic(`took ${process.pid} ${process.hrtime()} ms`));
Promise.reject(new TypeError('nobody took this'));
'''


@pytest.mark.skipif(not _usable_node(), reason="needs the gate's Node")
def test_a_web_file_is_told_by_the_promise_nobody_took_not_by_what_its_tests_note(tmp_path):
    from ouroboros.preflight_node import resolve_node

    (tmp_path / "web/tests").mkdir(parents=True)
    (tmp_path / "gate.mjs").write_text(whose.NODE_REPORTER, encoding="utf-8")
    seen = []
    for text in (NOTES, NOTES.replace("\ntest", "\n\n\ntest"), NOTES.replace("this'", "that'")):  # again, some lines lower, another one
        (tmp_path / "web/tests/notes.test.js").write_text(text, encoding="utf-8")
        journal = tmp_path / f"journal-{len(seen)}.jsonl"
        done = subprocess.run([resolve_node(), "--test", f"--test-reporter={(tmp_path / 'gate.mjs').as_uri()}",
                               f"--test-reporter-destination={journal}", "tests/notes.test.js"], cwd=tmp_path / "web", timeout=120)
        session = whose.read_session(journal, done.returncode)
        assert session.whole, session
        seen.append(session.failures["web/tests/notes.test.js"])
    assert whose.same_failure(seen[1], seen[0]) and not whose.same_failure(seen[2], seen[0])


def test_a_test_that_never_ran_with_the_change_stops_it():
    record = whose.judge({}, ["t"], [])
    assert whose.stops(record) and record["unsettled"] == [{"id": "t", "why": "it never ran with the change"}]


def test_an_accepted_run_answers_only_for_the_commit_its_reds_were_asked_on():
    before, flaky = ({"starts": ["s1"], "before": ["t"]}, {"starts": [], "flaky": ["t"]})
    assert whose.still_holds(before, ["s1"]) and whose.still_holds(before, ["s1", "s2"])
    assert not whose.still_holds(before, ["s2"]) and not whose.still_holds(before, [])
    assert whose.still_holds(flaky, []) and whose.still_holds(None, [])


def test_a_long_list_is_counted_never_cut_silently():
    rows = [{"id": f"tests/t.py::test_{n}", "failures": [BUG], "without": {"s": "passes"}} for n in range(50)]
    text = whose.render({"starts": ["s"], "broken": rows, "before": [], "flaky": [], "unsettled": []}, 1000)
    shown = text.count("tests/t.py::test_")
    assert len(text) <= 1000 and shown and f"and {50 - shown} more" in text and "(50)" in text
