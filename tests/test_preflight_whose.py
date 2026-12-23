"""Whose a red test is (``preflight_whose``): the change's, or red before it (owner's choice A of 22.12.2026).

«Тест, красный и без правки, не мешает; сломанный правкой останавливает». The cases below run the real gate over a real
tiny repository: real Git, xdist, pytest-timeout and Node. The comparison's own rules are pure and are checked apart.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from ouroboros import preflight_receipts as receipts, preflight_runner as pr, preflight_whose as whose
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


@pytest.mark.serial("exclusive")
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
UNIMPORTABLE = "import a_module_this_computer_lacks\n\n\ndef test_never_collected():\n    pass\n"
# Red the first time it runs in a gate's own scratch, green ever after.
FLAKY = '''import pathlib

SEEN = pathlib.Path(__file__).resolve().parents[2] / "seen-once"


def test_red_once():
    first = not SEEN.exists()
    SEEN.touch()
    assert not first
'''
SOUND = '''from product import answer


def test_the_answer():
    assert answer() == 42


def test_red_here_too():
    assert answer() == 42 and False, "red before any change"
'''
WEB = '''const test = require('node:test');
const assert = require('node:assert');
test('this computer lacks a font', () => assert.strictEqual('Arial', 'Inter'));
test('sound', () => assert.ok(true));
'''


@pytest.fixture
def repo(tmp_path):
    """A clean starting commit that is already red on this computer in every way a test can be."""
    repo = _tiny_repo(tmp_path, web=_usable_node())
    for name, text in {"tests/test_host.py": HOST, "tests/test_unimportable.py": UNIMPORTABLE, "tests/test_flaky.py": FLAKY,
                       "tests/test_sound.py": SOUND, "product.py": "def answer():\n    return 42\n",
                       "a.missing": "", **({"web/tests/host.test.js": WEB} if _usable_node() else {})}.items():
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
        "test_red_here_too", "tests/test_unimportable.py"}


def test_a_sound_change_on_a_red_computer_is_accepted_and_every_red_is_named(repo, gate, tmp_path):
    (repo / "b.missing").write_text("", encoding="utf-8")  # one more name in a list that was red already
    (repo / "tests" / "test_new.py").write_text("def test_new():\n    assert True\n", encoding="utf-8")
    verdict, ctx = gate()
    assert verdict is None, verdict
    record = _whose(ctx)
    assert record["broken"] == record["unsettled"] == []
    assert _ids(record["before"]) == HERE | ({"this computer lacks a font"} if _usable_node() else set())
    assert _ids(record["flaky"]) == {"test_red_once"}
    assert record["starts"] == [_git(repo, "rev-parse", "HEAD")]

    # Nobody downstream reads "passed": the durable record, the seats' exhibit and the author's answer say what is red.
    (path,) = _receipt_files(tmp_path / "canonical")
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["result"] == receipts.NO_NEW_RED and set(document["not_this_change"]["before"]) == {
        row["id"] for row in record["before"]}
    exhibit = receipts.execution_exhibit(ctx)
    assert exhibit["status"] == receipts.NO_NEW_RED and "gate passed" not in receipts.execution_section(exhibit)
    assert f"{len(record['before'])} red without this change too: tests/test_host.py::" in receipts.reds_note(ctx)
    (moved,) = document["not_this_change"]["reads_otherwise"]
    assert "b.missing" in moved["now"] and "b.missing" not in moved["without"]

    # The same candidate asks no test again, and says the same of itself.
    _none, again = gate()
    assert _none is None and again._preflight_test_disclosure["receipt"]["status"] == "reused"
    assert receipts.accepted_reds(again) == receipts.accepted_reds(ctx)


def test_what_the_change_broke_stops_it_beside_the_reds_that_were_there(repo, gate, tmp_path):
    (repo / "product.py").write_text("def answer():\n    raise KeyError('gone')\n", encoding="utf-8")
    (repo / "tests" / "test_new.py").write_text("def test_new():\n    assert not 'red from birth'\n", encoding="utf-8")
    verdict, ctx = gate()
    record = _whose(ctx)
    # A test that was red already and now fails another way was broken too: a name alone would have excused it.
    assert _ids(record["broken"]) == {"test_the_answer", "test_red_here_too", "test_new"}
    assert _ids(record["before"]) >= HERE - {"test_red_here_too"} and record["unsettled"] == []
    without = {row["id"].split("::")[-1]: list(row["without"].values()) for row in record["broken"]}
    assert without == {"test_the_answer": ["passes"], "test_red_here_too": ["fails another way"], "test_new": ["no such test"]}
    broken, _heading, rest = verdict.partition("RED WITHOUT THIS CHANGE TOO")
    assert "BROKEN BY THIS CHANGE (3)" in broken and "KeyError" in broken and "test_alone_and_red" in rest
    assert ctx._preflight_tests_passed is False and not _receipt_files(tmp_path / "canonical")


def test_a_starting_commit_that_cannot_be_asked_stops_without_blaming(repo, gate, monkeypatch):
    from ouroboros import preflight_lanes

    monkeypatch.setattr(preflight_lanes.Lanes, "_set_to", lambda self, commit: "the disk is full")
    (repo / "notes.md").write_text("a sound change\n", encoding="utf-8")
    verdict, ctx = gate()
    record = _whose(ctx)
    assert record["broken"] == [] and HERE <= _ids(record["unsettled"]) and "BROKEN" not in verdict
    assert "NOT ESTABLISHED WHOSE" in verdict and "could not be checked out (the disk is full)" in verdict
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


def test_a_candidate_starts_at_the_serving_head_not_at_its_own_last_commit(repo, gate):
    serving = _git(repo, "rev-parse", "HEAD")
    (repo / "product.py").write_text("def answer():\n    return 41\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "a break committed past the gate")
    (repo / "notes.md").write_text("an unrelated edit\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "and one more commit")
    _verdict, ctx = gate(phase="post_commit")
    assert "test_the_answer" in _ids(_whose(ctx)["before"])  # red before the last commit
    verdict, ctx = gate(phase="post_commit", base=serving)
    assert "test_the_answer" in _ids(_whose(ctx)["broken"]) and verdict  # and new to the serving body


# --- the comparison's own rules -------------------------------------------------------------------------------------

BUG = ["call", ["AssertionError", "tests/t.py::test: assert found == []"], "assert ['a'] == []"]
MORE = ["call", BUG[1], "assert ['a', 'b'] == []"]
OTHER = ["call", ["KeyError", "tests/t.py::test: assert found == []", "product.py::found: raise KeyError()"], "KeyError"]


def _judge(seen, *starts, unanswered=()):
    record = whose.judge({"t": [(kind, [failure] if failure else []) for kind, failure in seen]}, unanswered,
                         [(f"start{n}", {"t": (kind, [failure] if failure else [])} if kind else {})
                          for n, (kind, failure) in enumerate(starts)])
    (answer,) = [key for key in ("broken", "before", "flaky", "unsettled") if record[key]] or [""]
    return answer, record


@pytest.mark.parametrize("seen,starts,answer", [
    ([("red", BUG), ("red", BUG)], [("red", BUG)], "before"),
    ([("red", MORE), ("red", MORE)], [("red", BUG)], "before"),  # another value of the same failure
    ([("red", BUG), ("red", BUG)], [("passed", None)], "broken"),
    ([("red", BUG), ("red", BUG)], [("absent", None)], "broken"),
    ([("red", BUG), ("red", BUG)], [("skipped", None)], "broken"),
    ([("red", OTHER), ("red", OTHER)], [("red", BUG)], "broken"),  # the known red masks nothing
    ([("red", BUG), ("red", OTHER)], [("red", BUG)], "broken"),  # every failure seen with the change must be known
    ([("red", BUG), ("passed", None)], [], "flaky"),
    ([("red", BUG), ("skipped", None)], [("red", BUG)], "unsettled"),
    ([("red", BUG)], [("red", BUG)], "unsettled"),  # never asked again: the budget ended
    ([("red", BUG), ("red", BUG)], [], "unsettled"),
    ([("red", BUG), ("red", BUG)], [(None, None)], "unsettled"),  # the starting commit gave no answer
    ([("red", BUG), ("red", BUG)], [("passed", None), ("red", BUG)], "before"),  # either parent explains it
    ([("red", BUG), ("red", BUG)], [("passed", None), (None, None)], "unsettled"),
    ([("passed", None)], [], ""),
])
def test_the_answer_to_whose_a_red_is(seen, starts, answer):
    found, record = _judge(seen, *starts)
    assert found == answer and whose.stops(record) is (answer in ("broken", "unsettled"))
    assert bool(whose.excused(record)) is (answer in ("before", "flaky"))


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
