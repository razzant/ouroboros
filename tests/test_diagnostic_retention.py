"""#1908 producer contract: a declared diagnostic destination outlives the scratch release.

A producer states where its own diagnostics go before the work starts. The launcher's shared
channel keeps that destination outside the disposable scratch its owner releases on green AND
red; an explicit operator destination stays exactly where it was exported. These are contract
and real-producer checks; the browser lane proves the same seam end to end under safe_test.
A pytest session's own selected report keeps only the folder holding it, never its healthy siblings (#5072).
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import test_environment as te
from ouroboros.test_environment import DIAGNOSTIC_OUTPUT_KEYS
from tests._shared import producer_evidence_dir, retire_synthetic_retention, suite_python
from tests._cases import case_folders

REPO = Path(__file__).resolve().parents[1]
_LAUNCHER = [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py")]


def test_managed_launchers_preserve_explicit_producer_destinations(tmp_path, monkeypatch):
    """Exercise the actual scrub/launcher, not just a producer in the parent env."""
    import json
    import sys
    from ouroboros.preflight_runner import _preflight_env
    from ouroboros.test_evidence import diagnostic_directory
    from ouroboros.test_environment import DIAGNOSTIC_OUTPUT_KEYS
    from tests.test_test_storage import REPO, _safe

    chosen = diagnostic_directory(tmp_path / "selected", "explicit-output-contract")
    selected = {key: str(chosen / key) for key in DIAGNOSTIC_OUTPUT_KEYS}
    for key, path in selected.items():
        monkeypatch.setenv(key, path)
    monkeypatch.setenv("OUROBOROS_MODEL", "must-not-cross-test-boundary")
    env = _preflight_env(tmp_path / "native", REPO)
    assert {key: env[key] for key in selected} == selected
    assert "OUROBOROS_MODEL" not in env
    script = ("import json,os; from pathlib import Path; "
              f"keys={list(selected)!r}; "
              "out={key:os.environ[key] for key in keys}; "
              "assert 'OUROBOROS_MODEL' not in os.environ; print(json.dumps(out))")
    result, evidence = _safe(tmp_path, [sys.executable, "-c", script])
    assert result.returncode == 0, result.stderr
    raw = next(evidence.glob("command-*/stdout.bin")).read_text(encoding="utf-8")
    assert json.loads(raw) == selected


def test_native_explicit_output_in_scratch_retains_it(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for key in DIAGNOSTIC_OUTPUT_KEYS:
        tmp_path = next(case_paths)
        with subtests.test(key=key), monkeypatch.context() as monkeypatch:
            from ouroboros.preflight_runner import _preflight_env
            from ouroboros.test_environment import RETENTION_MARKER
            root = tmp_path / "native"
            monkeypatch.setenv(key, str(root / "chosen"))
            _preflight_env(root, tmp_path)
            marker = root / RETENTION_MARKER
            assert key in marker.read_text(encoding="utf-8")
            # This test spawned no process and wrote no diagnostic; retire its synthetic marker.
            marker.unlink()


@pytest.mark.parametrize("fault", ["injected", "real"])
def test_failed_export_keeps_the_producers_tree_not_the_whole_run(tmp_path, monkeypatch, fault):
    """#1908: a test's injected export fault never holds the battery; a real one still keeps it."""
    import tests.skill_smoke_author as author
    from ouroboros.safe_test_supervisor import release_scratch
    from ouroboros.test_environment import RETENTION_MARKER, declare_scratch
    from tests._shared import retire_synthetic_retention

    run = tmp_path / "run"  # the launcher's root of a whole battery
    (run / "b0").mkdir(parents=True)
    declare_scratch(run / "b0", "pytest-basetemp")
    producer = run / "b0" / "t" / "author"  # one test's own tree
    producer.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(run))
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    if fault == "injected":
        def fail(*_args):
            raise OSError("synthetic export failure")
        monkeypatch.setattr(author, "write_record", fail)
    else:  # the durable destination is a file, so the export cannot be created
        (tmp_path / "evidence").write_text("not a directory", encoding="utf-8")
    errors = author.persist_author_evidence(producer, {"task_id": "probe"}, "credential")
    reasons = [f"test diagnostics incomplete: {error}" for error in errors]
    try:
        assert errors and (producer / RETENTION_MARKER).read_text(encoding="utf-8").splitlines() == reasons
        assert not (run / RETENTION_MARKER).exists(), "the producer kept the whole run"
        if fault == "injected":
            # What the test that injected it does; nothing else may be left holding the run.
            assert retire_synthetic_retention(producer, *reasons)
        released = release_scratch(run)
        assert released["retained"] == ([] if fault == "injected" else [str(run)]), released
        assert run.exists() is (fault == "real")
    finally:
        retire_synthetic_retention(producer, *reasons)  # this test is the real producer's only consumer


def test_a_producer_whose_own_tree_cannot_be_marked_keeps_the_run(tmp_path, monkeypatch):
    from ouroboros.test_environment import RETENTION_MARKER
    from ouroboros.test_evidence import diagnostics_incomplete

    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(run))
    diagnostics_incomplete("export: OSError: disk full", tmp_path / "vanished")
    marker = run / RETENTION_MARKER
    assert marker.read_text(encoding="utf-8") == "test diagnostics incomplete: export: OSError: disk full\n"
    marker.unlink()  # this test's own synthetic run root


def test_explicit_destination_wins_over_the_shared_channel(tmp_path, monkeypatch):
    chosen = (tmp_path / "chosen").resolve()
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(tmp_path / "channel"))
    monkeypatch.setenv("FAMILY_EVIDENCE_DIR", str(chosen))
    assert producer_evidence_dir(tmp_path / "fallback", "family", env="FAMILY_EVIDENCE_DIR") == chosen


def test_channel_keeps_a_producer_destination_outside_released_scratch(tmp_path, monkeypatch):
    scratch, evidence = (tmp_path / "scratch").resolve(), (tmp_path / "evidence").resolve()
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(scratch))
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(evidence))
    destination = producer_evidence_dir(scratch / "tmp-path", "family", env="FAMILY_EVIDENCE_DIR")
    assert destination.is_relative_to(evidence)
    assert not destination.is_relative_to(scratch)


def test_one_invocation_shares_a_destination_and_workers_do_not(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    first = producer_evidence_dir(tmp_path / "worker0/test0", "family")
    assert first == producer_evidence_dir(tmp_path / "worker0/test0", "family")
    assert first != producer_evidence_dir(tmp_path / "worker1/test0", "family")


def test_bare_pytest_keeps_the_producers_own_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_TEST_EVIDENCE_ROOT", raising=False)
    monkeypatch.delenv("FAMILY_EVIDENCE_DIR", raising=False)
    destination = producer_evidence_dir(tmp_path / "fallback", "family", env="FAMILY_EVIDENCE_DIR")
    assert destination.name == "fallback" and destination.is_dir()


def test_real_project_card_producer_resolves_outside_scratch(tmp_path, monkeypatch):
    from tests.test_project_work_card_browser import _evidence_dir

    scratch, evidence = (tmp_path / "scratch").resolve(), (tmp_path / "evidence").resolve()
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(scratch))
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(evidence))
    monkeypatch.delenv("OUROBOROS_BROWSER_EVIDENCE_OUT", raising=False)
    assert _evidence_dir(scratch / "tmp-path").is_relative_to(evidence)


def test_real_history_producer_resolves_outside_scratch(tmp_path, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    from tests.test_chat_history_paging_browser import _evidence_dir

    scratch, evidence = (tmp_path / "scratch").resolve(), (tmp_path / "evidence").resolve()
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(scratch))
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(evidence))
    monkeypatch.delenv("HISTORY_UI_EVIDENCE_DIR", raising=False)
    assert _evidence_dir(scratch / "tmp-path").is_relative_to(evidence)


@pytest.mark.parametrize("family", ["main", "skill", "quiz-response"])
def test_main_and_quiz_producers_keep_the_shared_and_explicit_destinations(tmp_path, monkeypatch, family):
    from tests.test_main_consumer_journeys_browser import _controls_evidence
    from tests.test_ui_quiz_comment_only_browser import _evidence_dir
    from tests.test_ui_smoke_skill_lifecycle import _evidence_dir as skill_evidence
    from tests.test_quiz_response_browser import _evidence_dir as response_evidence

    def destination():
        if family == "main":
            return _controls_evidence(tmp_path / "scratch", "stage")
        if family == "quiz-response":
            return response_evidence(tmp_path / "scratch")
        return (skill_evidence if family == "skill" else _evidence_dir)(tmp_path / "scratch")

    key = "OUROBOROS_UI_SCREENSHOT_DIR" if family == "skill" else "OUROBOROS_BROWSER_EVIDENCE_OUT"
    if family == "quiz-response":
        key = "QUIZ_BROWSER_EVIDENCE"
    monkeypatch.delenv(key, raising=False)
    shared = tmp_path / "shared"
    monkeypatch.setenv("OUROBOROS_TEST_EVIDENCE_ROOT", str(shared))
    path = destination()
    assert path.is_relative_to(shared) and path == destination()
    explicit = tmp_path / "selected"
    monkeypatch.setenv(key, str(explicit))
    assert destination() == (explicit / "stage" if family == "main" else explicit)


def test_managed_launchers_do_not_enable_optional_outputs(tmp_path, monkeypatch):
    import json
    import sys
    from ouroboros.preflight_runner import _preflight_env
    from tests.test_test_storage import REPO, _safe

    optional = set(DIAGNOSTIC_OUTPUT_KEYS) - {"OUROBOROS_UI_EVIDENCE_DIR"}
    for key in DIAGNOSTIC_OUTPUT_KEYS:
        monkeypatch.delenv(key, raising=False)
    assert optional.isdisjoint(_preflight_env(tmp_path / "native", REPO))
    script = ("import json,os; "
              f"keys={sorted(optional)!r}; "
              "print(json.dumps([key for key in keys if key in os.environ]))")
    result, evidence = _safe(tmp_path, [sys.executable, "-c", script])
    assert result.returncode == 0, result.stderr
    raw = next(evidence.glob("command-*/stdout.bin")).read_text(encoding="utf-8")
    assert json.loads(raw) == []


# ---- #5072: an explicitly selected pytest report keeps only what holds it, never its healthy siblings -------------

def _run_root(tmp_path):
    root = tmp_path / "run"
    (root / "p1" / "tmp").mkdir(parents=True)
    for name, role in (("p1", "pytest-session"), ("b0", "pytest-basetemp")):
        (root / name).mkdir(exist_ok=True)
        te.declare_scratch(root / name, role)
    return root.resolve()


def _case_alias(root, path):
    """PATH spelled with ROOT's own name in the other case, when this volume ignores case (APFS, NTFS), else None."""
    alias = root.with_name(root.name.swapcase()) / Path(path).relative_to(root)
    return alias if root.name.swapcase() != root.name and os.path.lexists(alias.parent.parent) else None


def _teardown(tmp, run_root) -> bool:
    """What a passed test's own teardown does with TMP, a test that started nothing (``release_passed``): True when
    the folder went. The calling test's own custody and counts are put back after."""
    from tests import _test_folders as folders

    custody, counts = dict(vars(folders.custody)), folders.counts.copy()
    try:
        folders.begin()
        folders.release_passed(tmp, run_root=str(run_root), child_seam=True)
    finally:
        vars(folders.custody).update(custody)
        folders.counts.clear()
        folders.counts.update(counts)
    return not os.path.lexists(tmp)


def test_a_selected_report_marks_the_nearest_folder_above_it_whatever_its_spelling(tmp_path):
    root = _run_root(tmp_path)
    tests = [root / "b0" / "t" / "test_probe0", root / "b0" / "t" / "popen-gw1" / "test_probe0",
             root / "chosen-base" / "test_probe0",  # an explicit --basetemp: undeclared, as conftest leaves it
             root / "b0" / "t" / "test_sibling0"]
    for folder in tests:
        folder.mkdir(parents=True)
    assert te.retain_selected_output(root, tmp_path / "elsewhere") == ()
    # Inside a test's folder, whatever its session's basetemp: a marker there, which that test's own teardown sees
    # (``_test_folders.release_passed``); nothing is made at the destination.
    for probe in tests[:3]:
        destination = probe / "evidence" / "base"
        assert te.retain_selected_output(root, destination) == (str(probe),)
        assert te.retention_markers(root) == [probe / te.RETENTION_MARKER] and not destination.exists()
        os.unlink(probe / te.RETENTION_MARKER)
    # The same folder by another spelling: ROOT's name in the other case on a case-insensitive volume.
    alias = _case_alias(root, tests[0] / "evidence")
    if alias is not None:
        (held,) = te.retain_selected_output(root, alias)
        assert os.path.samefile(held, tests[0]) and te.retention_markers(root) == [tests[0] / te.RETENTION_MARKER]
        os.unlink(tests[0] / te.RETENTION_MARKER)
    # Links and ``..`` outside ROOT (as macOS spells /tmp) are no one's to release: the spelling's own holder, and
    # a chain of links that ends outside ROOT holds nothing.
    (tmp_path / "away").mkdir()
    outside = [tmp_path / "away" / ".." / "run" / "b0" / "t" / "test_probe0" / "evidence"]
    if os.name != "nt":  # directory symlinks need a privilege on Windows
        (tmp_path / "mid").symlink_to(root, target_is_directory=True)
        (tmp_path / "hop").symlink_to(tmp_path / "mid", target_is_directory=True)
        (tmp_path / "out-hop").symlink_to(tmp_path / "away", target_is_directory=True)
        outside.append(tmp_path / "hop" / "b0" / "t" / "test_probe0" / "evidence")
        assert te.retain_selected_output(root, tmp_path / "out-hop" / "report") == ()
    for destination in outside:
        (held,) = te.retain_selected_output(root, destination)
        assert os.path.samefile(held, tests[0]) and te.retention_markers(root) == [tests[0] / te.RETENTION_MARKER]
        os.unlink(tests[0] / te.RETENTION_MARKER)
    # A spelling that takes a link or ``..`` inside ROOT is read later through the folder where that step sits, so
    # that folder is kept with the one holding the report, whichever is the report's own link (a folder or a file).
    # Windows reads ``..`` by name before it opens anything: there it passes no folder.
    probe, other = tests[0], root / "b0" / "t" / "test_other0"
    (probe / "real").mkdir()
    other.mkdir()
    crossing = {spelled: ({probe} if os.name == "nt" else {probe, way},) * 2  # spelling: (marked, kept)
                for spelled, way in ((other / ".." / "test_probe0" / "out", other),
                                     (root / "p1" / ".." / "b0" / "t" / "test_probe0" / "out", root / "p1"))}
    if os.name != "nt":  # directory symlinks need a privilege on Windows
        (other / "alias").symlink_to(probe / "real", target_is_directory=True)  # an alias in another test's folder
        (root / "p1" / "hop").symlink_to(Path("..") / "b0" / "t" / "test_other0" / "alias")  # a link to a link
        (probe / "out-hop").symlink_to(tmp_path / "out-hop")  # in this test's folder, out of ROOT through a chain
        (probe / "real" / "file").write_bytes(b"")
        (other / "junit.xml").symlink_to(probe / "real" / "file")  # an existing link selected as the report file
        crossing.update({other / "alias" / "out": ({probe / "real", other}, {probe, other}),
                         other / "alias": ({probe, other}, {probe, other}),  # the link is the report folder itself
                         other / "junit.xml": ({probe / "real", other}, {probe, other}),
                         root / "p1" / "hop" / "out": ({probe / "real", other, root / "p1"}, {probe, other, root / "p1"}),
                         probe / "out-hop" / "report": ({probe}, {probe})})
    for spelled, (holders, kept) in crossing.items():
        assert set(te.retain_selected_output(root, spelled)) == set(map(str, holders)), spelled
        assert set(te.retention_markers(root)) == {folder / te.RETENTION_MARKER for folder in holders}, spelled
        assert set(te.retained_folders(root)) == kept, spelled
        for folder in holders:
            os.unlink(folder / te.RETENTION_MARKER)
    # The outer session's own temp: its folder there, so the run keeps that session's root and nothing else.
    outputs = {tests[1] / "evidence": tests[1], root / "p1" / "tmp" / "report": root / "p1" / "tmp",
               root / "p1" / "tmp" / "private" / "junit.xml": root / "p1" / "tmp"}
    for destination, holder in outputs.items():
        assert te.retain_selected_output(root, destination) == (str(holder),)
    for destination in outputs:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"report\n")
    kept = te.retained_folders(root)
    assert sorted(kept) == [tests[1], root / "p1"]
    released = te.release_except_retained(root, kept, shutil.rmtree, declared_only=True)
    assert sorted(released) == sorted(map(str, (probe, tests[3], other)))  # chosen-base is no declared scratch
    assert all(destination.read_bytes() == b"report\n" for destination in outputs)
    for destination, holder in outputs.items():
        retire = [te.SELECTED_OUTPUT_REASON + str(path) for path, place in outputs.items() if place == holder]
        assert retire_synthetic_retention(holder, *retire)


def test_a_report_whose_holder_is_ambiguous_keeps_the_whole_root_and_a_failed_marker_is_loud(tmp_path, monkeypatch):
    root = _run_root(tmp_path)
    probe = root / "b0" / "t" / "test_probe0"
    for folder in (probe / "real", root / "repo"):
        folder.mkdir(parents=True)
    (root / "repo" / ".git").write_text("gitdir: elsewhere\n")  # a gate's candidate checkout: no file may appear
    ambiguous = [root,  # ROOT itself selected
                 root / "report",  # its folder is ROOT itself
                 root / "absent" / "deeper",  # nothing between it and ROOT exists yet
                 root / "repo" / "evidence"]
    if os.name != "nt":  # directory symlinks need a privilege on Windows
        (root / "top").symlink_to(probe / "real", target_is_directory=True)
        (probe / "loop").symlink_to(probe / "loop")
        ambiguous += [root / "top" / "out",  # a link that sits in ROOT itself
                      probe / "loop" / "out"]  # a way that cannot be read
    for destination in ambiguous:
        assert te.retain_selected_output(root, destination) == (str(root),), destination
        assert te.retention_markers(root) == [root / te.RETENTION_MARKER]
        os.unlink(root / te.RETENTION_MARKER)
    # A test's own folder selected as the report folder: held from its basetemp by a marker naming that one folder.
    basetemp = root / "b0" / "t"
    assert te.retain_selected_output(root, probe) == (str(basetemp),)
    assert te.retained_folders(root) == {probe: [basetemp / te.RETENTION_MARKER]}
    sibling = basetemp / "test_sibling0"
    sibling.mkdir()
    assert _teardown(sibling, root) and not _teardown(probe, root)
    assert retire_synthetic_retention(basetemp, te.selected_child_reason(probe, probe))
    other = basetemp / "test_other0"
    other.mkdir()
    assert te.retain_selected_output(root, other) == (str(basetemp),) and set(te.retained_folders(root)) == {other}
    te.retain_selected_output(root, probe)  # two existing folders named in the same basetemp: both are kept
    assert set(te.retained_folders(root)) == {other, probe}
    assert retire_synthetic_retention(basetemp, te.selected_child_reason(other, other),
                                      te.selected_child_reason(probe, probe))
    assert te.retain_selected_output(root, probe) == (str(basetemp),)
    assert te.retain_tree(basetemp, "process 7 not proven gone") and set(te.retained_folders(root)) == {basetemp}
    os.unlink(basetemp / te.RETENTION_MARKER)
    monkeypatch.setattr(te, "retain_tree", lambda *_args: False)  # the marker write failed, on any OS and uid
    with pytest.raises(OSError, match="cannot retain"):
        te.retain_selected_output(root, root / "p1" / "tmp" / "report")


def test_a_report_reached_through_a_folder_not_made_yet_and_dot_dot_is_held_where_it_will_be(tmp_path):
    root = _run_root(tmp_path)
    first, second = root / "b0" / "t" / "test_first0", root / "b0" / "t" / "test_second0"
    for folder in (first, second):
        folder.mkdir(parents=True)
    # ``new`` is not there yet, so the nearest folder that exists now is FIRST; ``../..`` from it still leaves for
    # SECOND. Windows reads ``..`` by name before it opens anything, so there the way passes no FIRST.
    destination = first / "new" / ".." / ".." / "test_second0" / "report"
    held = [second] if os.name == "nt" else [first, second]
    assert te.retain_selected_output(root, destination) == tuple(map(str, held))
    assert set(te.retained_folders(root)) == set(held)
    (first / "new").mkdir()  # what its producer does once the hold is in place: makes its way, then writes
    destination.write_bytes(b"report\n")
    released = te.release_except_retained(root, te.retained_folders(root), shutil.rmtree, declared_only=True)
    assert sorted(released) == sorted(str(folder) for folder in (root / "p1", first) if folder not in held)
    assert destination.read_bytes() == (second / "report").read_bytes() == b"report\n"
    for folder in held:
        assert retire_synthetic_retention(folder, te.SELECTED_OUTPUT_REASON + str(destination))


def test_a_folder_that_cannot_take_its_marker_is_held_from_the_root_instead(tmp_path, monkeypatch):
    root = _run_root(tmp_path)
    real = te.retain_tree
    monkeypatch.setattr(te, "retain_tree", lambda folder, reason: real(folder, reason) if folder == root else False)
    assert te.retain_selected_output(root, root / "p1" / "tmp" / "report") == (str(root),)
    assert te.retained_folders(root) == {root: [root / te.RETENTION_MARKER]}
    assert retire_synthetic_retention(root, (root / te.RETENTION_MARKER).read_text(encoding="utf-8").strip())


@pytest.mark.skipif(os.name == "nt", reason="Windows reads .. by name: the way passes no second holder")
def test_a_report_is_not_told_kept_when_a_second_holder_and_the_root_both_refuse_a_marker(tmp_path, monkeypatch):
    root = _run_root(tmp_path)
    first, second = root / "b0" / "t" / "test_first0", root / "b0" / "t" / "test_second0"
    for folder in (first, second):
        folder.mkdir(parents=True)
    destination = first / "new" / ".." / ".." / "test_second0" / "report"
    real = te.retain_tree
    monkeypatch.setattr(te, "retain_tree", lambda folder, reason: real(folder, reason) if folder == first else False)
    with pytest.raises(OSError, match="cannot retain") as caught:
        te.retain_selected_output(root, destination)
    assert "test_second0" in str(caught.value) and "test_first0" not in str(caught.value)
    assert te.retention_markers(root) == [first / te.RETENTION_MARKER]
    assert retire_synthetic_retention(first, te.SELECTED_OUTPUT_REASON + str(destination))


def test_a_nested_session_holds_a_report_in_the_outer_folder_only_under_that_folders_run_owner(tmp_path):
    from tests import _test_folders as folders

    run, outer = tmp_path / "run", tmp_path / "outer"
    run.mkdir()
    outer.mkdir()
    named = {folders.ACTIVE_FOLDER_KEY: str(outer), folders.ACTIVE_OWNER_KEY: str(run)}
    assert folders.shared_active_folder(str(run), named) == str(outer)
    assert folders.shared_active_folder(str(tmp_path / "other"), named) == ""
    assert folders.shared_active_folder("", named) == ""
    assert folders.shared_active_folder(str(run), {folders.ACTIVE_FOLDER_KEY: str(outer)}) == ""
    for folder in (str(outer / "gone"), "relative"):
        assert folders.shared_active_folder(str(run), {**named, folders.ACTIVE_FOLDER_KEY: folder}) == ""
    if os.name != "nt":  # directory symlinks need a privilege on Windows
        (tmp_path / "link").symlink_to(outer, target_is_directory=True)
        assert folders.shared_active_folder(str(run), {**named, folders.ACTIVE_FOLDER_KEY: str(tmp_path / "link")}) == ""
    saved = folders.custody.token, folders.custody.folder, folders.custody.owner
    try:
        folders.custody.folder, folders.custody.owner = str(outer), str(run)
        folders.custody.token = folders.custody_prefix() + "active"
        assert folders.child_env() == {folders.custody.token: "1", **named}
        folders.custody.token = ""
        assert folders.child_env() == named
        folders.custody.folder = ""
        assert folders.child_env() == {}
    finally:
        folders.custody.token, folders.custody.folder, folders.custody.owner = saved


def test_two_explicit_reports_in_one_test_folder_are_both_readable_after_release(tmp_path):
    root = _run_root(tmp_path)
    probe = root / "b0" / "t" / "test_probe0"
    probe.mkdir(parents=True)
    ci, junit = probe / "ci", probe / "junit.xml"
    assert te.retain_selected_output(root, ci) == (str(probe),)
    assert te.retain_selected_output(root, junit) == (str(probe),)
    ci.mkdir()
    (ci / "results.json").write_bytes(b"{}\n")
    junit.write_bytes(b"<testsuite/>\n")
    released = te.release_except_retained(root, te.retained_folders(root), shutil.rmtree, declared_only=True)
    assert released == [str(root / "p1")]
    assert (ci / "results.json").read_bytes() == b"{}\n" and junit.read_bytes() == b"<testsuite/>\n"
    assert retire_synthetic_retention(probe, te.SELECTED_OUTPUT_REASON + str(ci), te.SELECTED_OUTPUT_REASON + str(junit))


def test_a_test_folder_selected_as_report_and_a_file_inside_it_are_both_kept(tmp_path):
    root = _run_root(tmp_path)
    probe = root / "b0" / "t" / "test_probe0"
    probe.mkdir(parents=True)
    sibling = root / "b0" / "t" / "test_sibling0"
    sibling.mkdir()
    junit = probe / "junit.xml"
    assert te.retain_selected_output(root, probe) == (str(root / "b0" / "t"),)
    assert te.retain_selected_output(root, junit) == (str(probe),)
    assert set(te.retained_folders(root)) == {probe}
    junit.write_bytes(b"<testsuite/>\n")
    released = te.release_except_retained(root, te.retained_folders(root), shutil.rmtree, declared_only=True)
    assert sorted(released) == sorted([str(root / "p1"), str(sibling)])
    assert junit.read_bytes() == b"<testsuite/>\n"
    assert retire_synthetic_retention(root / "b0" / "t", te.selected_child_reason(probe, probe))
    assert retire_synthetic_retention(probe, te.SELECTED_OUTPUT_REASON + str(junit))


def test_a_test_folder_selected_in_another_case_is_named_as_its_basetemp_lists_it(tmp_path):
    """On a volume that ignores case (APFS, NTFS) a report may spell a test's folder in another case: the child
    marker names the folder as its basetemp lists it, and the run's release and the test's own teardown, given
    either spelling, keep it with the bytes written there."""
    root = _run_root(tmp_path)
    basetemp = root / "b0" / "t"
    probe, sibling = basetemp / "test_probe0", basetemp / "test_sibling0"
    for folder in (probe, sibling):
        folder.mkdir(parents=True)
    alias = basetemp / probe.name.upper()
    if not os.path.isdir(alias):
        pytest.skip("this volume tells names apart by case")
    named = te.selected_child_reason(probe, alias)  # the name its basetemp lists, the destination as spelled
    assert te.retain_selected_output(root, alias) == (str(basetemp),)
    assert te.kept_facts(te.retained_folders(root)) == [{"path": str(probe), "reasons": [named]}]
    report = b'<testsuite name="synthetic" tests="1"/>\n'
    (alias / "junit.xml").write_bytes(report)  # its producer writes by the spelling it was given
    assert _teardown(sibling, root) and not _teardown(alias, root) and not _teardown(probe, root)
    assert te.release_except_retained(root, te.retained_folders(root), shutil.rmtree, declared_only=True) == [
        str(root / "p1")]
    assert (alias / "junit.xml").read_bytes() == (probe / "junit.xml").read_bytes() == report
    assert retire_synthetic_retention(basetemp, named)


@pytest.mark.skipif(os.name == "nt", reason="directory symlinks need a privilege on Windows")
def test_a_root_spelled_through_a_link_and_by_its_real_path_reads_one_hold_alike(tmp_path):
    """As macOS spells /tmp through a link: the run's record and release, and a test's own teardown, find the one
    test folder a child marker names, whichever spelling of the root and of the folder each is given."""
    root = _run_root(tmp_path)
    basetemp = root / "b0" / "t"
    probe, sibling, after = basetemp / "test_probe0", basetemp / "test_sibling0", basetemp / "test_after0"
    for folder in (probe, sibling, after):
        folder.mkdir(parents=True)
    linked = tmp_path / "linked"
    linked.symlink_to(root, target_is_directory=True)
    through = linked / "b0" / "t"
    assert te.retain_selected_output(linked, through / probe.name) == (str(basetemp),)
    kept = te.retained_folders(linked)
    assert kept == {through / probe.name: [through / te.RETENTION_MARKER]}
    assert not _teardown(probe, linked) and not _teardown(through / probe.name, root) and _teardown(sibling, linked)
    released = te.release_except_retained(linked, kept, shutil.rmtree, declared_only=True)
    assert sorted(released) == sorted(map(str, (linked / "p1", through / after.name))) and probe.is_dir()
    assert retire_synthetic_retention(basetemp, te.selected_child_reason(probe, through / probe.name))


@pytest.mark.parametrize("tag, link", [(0x80000013, False), (0x9000001A, False), (0xA0000003, True),
                                       (0xA000000C, True)], ids=["deduplicated", "cloud", "junction", "symlink"])
def test_only_a_name_surrogate_reparse_point_on_the_way_is_read_as_a_link(tmp_path, monkeypatch, tag, link):
    """Windows marks a deduplicated or a cloud file with a reparse point too, and ``readlink`` refuses it: only a name
    surrogate (a junction, a symlink) leads elsewhere, and a junction's ``\\\\?\\`` target is placed by identity.
    The lstat of a folder outside the run is faked, so every OS reads the same rule."""
    root = _run_root(tmp_path)
    probe, away = root / "b0" / "t" / "test_probe0", tmp_path / "away"
    for folder in (probe, away):
        folder.mkdir(parents=True)
    real_lstat, real_readlink = os.lstat, os.readlink

    def lstat(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path) == away:
            return SimpleNamespace(st_mode=0o040755, st_file_attributes=0x410, st_reparse_tag=tag)
        return real_lstat(path, *args, **kwargs)

    def readlink(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path) == away:
            return ("\\\\?\\" if os.name == "nt" else "") + str(probe)
        return real_readlink(path, *args, **kwargs)

    destination = away / "report"
    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        patch.setattr(os, "readlink", readlink)
        assert te.retain_selected_output(root, destination) == ((str(probe),) if link else ())
    assert retire_synthetic_retention(probe, te.SELECTED_OUTPUT_REASON + str(destination))


def test_a_junction_is_never_walked_or_read_for_a_declaration_and_goes_only_as_a_link(tmp_path, monkeypatch):
    """Windows: ``os.walk`` and ``DirEntry.is_dir(follow_symlinks=False)`` take a junction for a folder. The walk for
    holds, the declared-only release's declaration check and the release itself read each entry by its own lstat
    (``_linked``) instead: a junction is never listed, its target's declaration and hold count for nothing here, one
    no declaration names stays, and one in a released folder goes as a link; a declaration file that is itself
    a link names nothing either: its folder stays unreleased, its depth is ROOT's direct child, its quiescent
    check stays retained and a nested hold never touches the target; a deduplicated folder, an ordinary
    reparse point, is the folder it is. Only the lstat of these folders and that one declaration file is faked,
    inside ``test_environment`` alone, and a junction's unlink and utime are recorded, never done, so every OS
    runs the same rule on this test's own folders. A declaration whose metadata cannot be read is no answer either:
    a nested hold is not reported as published to it and a declared-only release stops, with a consumer that
    removes nothing."""
    root = _run_root(tmp_path)
    basetemp = root / "b0" / "t"
    junction, outside, dedup, passed, declared, linked = (basetemp / "test_junction0", root / "outside-link",
                                                          basetemp / "test_dedup0", basetemp / "test_passed0",
                                                          root / "d1", root / "d2")
    for folder in (junction, outside, dedup, passed, declared, linked):
        folder.mkdir(parents=True)
    (linked / "sub").mkdir()
    for target in (junction, outside):  # what a junction shows of another tree: a declaration, a hold and data
        te.declare_scratch(target, "pytest-basetemp")
        te.retain_tree(target, "another tree's hold")
        (target / "foreign.bin").write_bytes(b"foreign data")
    te.retain_tree(dedup, "process 7 not proven gone")
    te.declare_scratch(declared, "process-temp")
    te.declare_scratch(linked, "pytest-basetemp")  # a real declaration file, faked into a junction's lstat below
    tags = {junction: 0xA0000003, outside: 0xA0000003, dedup: 0x80000013, declared: 0x80000013,
            linked / te.SCRATCH_MARKER: 0xA0000003}
    real_lstat, real_scandir, real_unlink, real_walk, real_utime = (os.lstat, os.scandir, os.unlink, os.walk,
                                                                    os.utime)
    listed, unlinked, removed, touched = [], [], [], []

    def lstat(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path) in tags:
            return SimpleNamespace(st_mode=0o040755, st_file_attributes=0x410, st_reparse_tag=tags[Path(path)])
        return real_lstat(path, *args, **kwargs)

    def scandir(path="."):
        listed.append(Path(path))
        return real_scandir(path)

    def walk(top, **kwargs):  # each folder the walk for holds lists, its pruning passed through unchanged
        for step in real_walk(top, **kwargs):
            listed.append(Path(step[0]))
            yield step

    def unlink(path, *args, **kwargs):
        if Path(path) in tags:
            return unlinked.append(Path(path))  # recorded only
        return real_unlink(path, *args, **kwargs)

    def utime(path, *args, **kwargs):
        if Path(path) in tags:
            return touched.append(Path(path))  # recorded only: a linked declaration is never touched
        return real_utime(path, *args, **kwargs)

    def remove(path):
        removed.append(Path(path))
        shutil.rmtree(path)

    with monkeypatch.context() as patch:
        patch.setattr(te, "os", SimpleNamespace(**{**vars(os), "lstat": lstat, "scandir": scandir, "unlink": unlink,
                                                   "utime": utime, "walk": walk}))
        assert te.retention_markers(root) == [dedup / te.RETENTION_MARKER]
        kept = te.retained_folders(root)
        assert kept == {dedup: [dedup / te.RETENTION_MARKER]}
        released = te.release_except_retained(root, kept, remove, declared_only=True)
        assert sorted(released) == sorted(map(str, (junction, passed, root / "p1", declared)))
        assert unlinked == [junction] and sorted(removed) == sorted([passed, root / "p1", declared])
        # A folder whose declaration is itself a link is no declared scratch: it stays with its contents, its
        # depth is ROOT's direct child, its quiescent check stays retained and a nested hold touches no target.
        assert str(linked) not in released and linked.is_dir() and (linked / te.SCRATCH_MARKER).is_file()
        assert te._test_depth(root, (linked.name,)) == 1
        assert te.scratch_retention(linked, classify=True)["retained"] is True
        assert te.retain_tree(linked / "sub", "probe nested hold") and touched == []
        os.unlink(linked / "sub" / te.RETENTION_MARKER)
        unlinked.clear()  # without declared_only, a link at the top goes too, as a link
        assert sorted(te.release_except_retained(root, kept, remove)) == sorted(
            map(str, (junction, outside, linked)))
        assert sorted(unlinked) == sorted([junction, outside]) and sorted(removed) == sorted(
            [passed, root / "p1", declared, linked])
    assert not {junction, outside} & set(listed) and dedup in listed
    for target in (junction, outside):
        assert (target / "foreign.bin").read_bytes() == b"foreign data"
        assert retire_synthetic_retention(target, "another tree's hold")
    assert retire_synthetic_retention(dedup, "process 7 not proven gone")
    # A declaration whose metadata cannot be read is no answer either: a nested hold is not reported as published
    # to it, and a declared-only release stops instead of taking a folder it cannot confirm. Only that one lstat
    # fails here; the consumer records and removes nothing.
    unconfirmed = tmp_path.resolve() / "unconfirmed"
    (unconfirmed / "c0" / "sub").mkdir(parents=True)
    te.declare_scratch(unconfirmed / "c0", "process-temp")
    unreadable = unconfirmed / "c0" / te.SCRATCH_MARKER
    assert te._declared_scratch(unreadable) is True  # the ordinary local file, before the read error

    def failing_lstat(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path) == unreadable:
            raise OSError("synthetic unreadable declaration")
        return real_lstat(path, *args, **kwargs)

    taken = []
    with monkeypatch.context() as patch:
        patch.setattr(te, "os", SimpleNamespace(**{**vars(os), "lstat": failing_lstat}))
        assert te.retain_tree(unconfirmed / "c0" / "sub", "probe nested hold") is False
        with pytest.raises(OSError):
            te.release_except_retained(unconfirmed, {}, taken.append, declared_only=True)
    assert taken == [] and (unconfirmed / "c0" / "sub").is_dir()
    assert retire_synthetic_retention(unconfirmed / "c0" / "sub", "probe nested hold")


def test_an_outer_tests_folder_outside_the_run_is_held_from_its_basetemp_never_from_inside(tmp_path):
    """Under an outer session's explicit ``--basetemp`` outside the run, the outer test's folder ACTIVE, as the report
    or holding it, is held by a child marker in that basetemp: nothing is written into the report, a healthy sibling
    there still goes, and a way that crosses between ACTIVE and the run through a link also holds the run's side.
    A session that does not share ACTIVE's run is not told about it and holds nothing outside the run."""
    root = _run_root(tmp_path)
    base = tmp_path / "chosen-base"
    active, sibling, inner = base / "test_outer0", base / "test_sibling0", root / "b0" / "t" / "test_inner0"
    for folder in (active, sibling, inner):
        folder.mkdir(parents=True)
    selected = {active: [], active / "evidence" / "base": []}  # spelling: the folders it holds inside the run
    if os.name != "nt":  # directory symlinks need a privilege on Windows
        (active / "into").symlink_to(inner, target_is_directory=True)
        (inner / "out").symlink_to(active, target_is_directory=True)
        selected.update({active / "into" / "report": [inner], inner / "out" / "report": [inner]})
    assert te.retain_selected_output(root, active) == ()
    for destination, inside in selected.items():
        assert set(te.retain_selected_output(root, destination, active=str(active))) == {str(base), *map(str, inside)}
        assert te.retention_markers(active) == []
        assert te.retention_markers(root) == [folder / te.RETENTION_MARKER for folder in inside]
        assert retire_synthetic_retention(inner, te.SELECTED_OUTPUT_REASON + str(destination))
    assert _teardown(sibling, root) and not _teardown(active, root)
    assert retire_synthetic_retention(base, *(te.selected_child_reason(active, path) for path in selected))


def test_only_a_controller_holds_the_reports_its_session_selects(tmp_path, monkeypatch):
    """Only the controller writes the JUnit, and its xdist workers write their sidecars into its own results directory
    (``tests/ci_evidence.py``): a worker's configure holds nothing. The JUnit is held where its writer puts it, its
    variables expanded."""
    from tests import _test_folders as folders
    from tests.conftest import _hold_selected_reports

    root = _run_root(tmp_path)
    probe = root / "b0" / "t" / "test_probe0"
    probe.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(probe))
    for key in (folders.ACTIVE_FOLDER_KEY, folders.ACTIVE_OWNER_KEY):
        monkeypatch.delenv(key, raising=False)
    option = SimpleNamespace(ci_evidence_dir=str(probe / "ci"), xmlpath="$TMPDIR/junit.xml")
    _hold_selected_reports(SimpleNamespace(option=option, workerinput={}), root=str(root))
    assert te.retention_markers(root) == []
    _hold_selected_reports(SimpleNamespace(option=option), root=str(root))
    assert te.retention_markers(root) == [probe / te.RETENTION_MARKER]
    assert retire_synthetic_retention(probe, *(te.SELECTED_OUTPUT_REASON + str(probe / name)
                                               for name in ("ci", "junit.xml")))


def test_the_retention_guard_passes_a_selected_output_hold_and_names_anything_beside_it(tmp_path):
    from tests._shared import retention_left_in

    held = tmp_path / "held"
    held.mkdir()
    te.retain_tree(held, te.SELECTED_OUTPUT_REASON + "first")
    te.retain_tree(held, te.SELECTED_OUTPUT_REASON + "second")
    te.retain_tree(held, te.selected_child_reason(held / "test_report0", "third"))  # a child mark is one too
    assert retention_left_in(tmp_path) == ""
    te.retain_tree(held, "process 7 not proven gone")  # a real hold in the same marker is never masked
    assert retention_left_in(tmp_path) == f"{held} (process 7 not proven gone)"
    (held / te.RETENTION_MARKER).write_bytes(b"\xff")
    assert retention_left_in(tmp_path) == f"{held} (unreadable)"
    os.unlink(held / te.RETENTION_MARKER)


def test_an_undeclared_child_holding_a_deeper_hold_is_left_whole_and_only_the_active_test_is_named(tmp_path):
    """#5072 findings 1 and 4, from the real producer: a command's own folder, which no declaration names, holds an
    explicit ``--basetemp`` under it, and the outer test's own folder is the selected report. The hold names that one
    test at its basetemp (its healthy sibling goes at its teardown), and the declared-only release never enters the
    command's folder: its file and its non-empty subdirectory stay, whatever a hold beneath it protects."""
    root = _run_root(tmp_path)
    home = root / "home"
    (home / "neighbour").mkdir(parents=True)
    (home / "neighbour" / "data.bin").write_bytes(b"independent command data")
    (home / "unique").write_bytes(b"unique command data")
    base = home / "chosen-base"  # an explicit --basetemp: undeclared, as conftest leaves it
    probe, sibling = base / "test_probe0", base / "test_sibling0"
    for folder in (probe, sibling):
        folder.mkdir(parents=True)
    assert te.retain_selected_output(root, probe, active=str(probe)) == (str(base),)
    kept = te.retained_folders(root)
    assert set(kept) == {probe} and te.retention_markers(probe) == []
    assert _teardown(sibling, root) and not _teardown(probe, root)
    released = te.release_except_retained(root, kept, shutil.rmtree, declared_only=True)
    assert set(released) == {str(root / "p1"), str(root / "b0")}  # declared scratch beside it still goes
    assert (home / "unique").read_bytes() == b"unique command data"
    assert (home / "neighbour" / "data.bin").read_bytes() == b"independent command data"
    assert probe.is_dir() and base.is_dir()
    assert retire_synthetic_retention(base, te.selected_child_reason(probe, probe))


def test_ordinary_text_and_older_formats_are_never_read_as_a_child_marker(tmp_path, monkeypatch):
    """#5072 finding 3: only a whole line ``selected_child_reason`` wrote names one folder; its first words are not a
    plain hold's, and every destination is written on one line (``one_line``). A destination spelled as either
    marker's own words or with line breaks, the older tab and NUL formats, a name no line can carry and a second
    kind of hold in the same marker keep the whole folder, so the real report folder is never the one let go."""
    root = _run_root(tmp_path)
    holder = root / "p1" / "tmp"
    (holder / "report").mkdir()  # a neighbour the plain reason's words could seem to name
    (holder / "report" / "results.json").write_bytes(b"neighbour\n")
    monkeypatch.chdir(holder)
    assert te.retain_selected_output(root, "child=report") == (str(holder),)  # the real producer, ordinary text
    assert set(te.retained_folders(root)) == {root / "p1"}
    (holder / "child=report").mkdir()  # what its producer then writes
    (holder / "child=report" / "results.json").write_bytes(b"real report\n")
    assert te.release_except_retained(root, te.retained_folders(root), shutil.rmtree, declared_only=True) == [
        str(root / "b0")]
    assert (holder / "child=report" / "results.json").read_bytes() == b"real report\n"
    assert retire_synthetic_retention(holder, te.SELECTED_OUTPUT_REASON + "child=report")
    # The released basetemp comes back as a session makes it, declared. A real child marker names its folder; a
    # mixed marker, the older formats and a plain hold spelling a child line hold the whole basetemp.
    basetemp = root / "b0" / "t"
    probe, sibling = basetemp / "test_probe0", basetemp / "test_sibling0"
    for folder in (probe, sibling):
        folder.mkdir(parents=True)
    te.declare_scratch(root / "b0", "pytest-basetemp")
    assert te.retain_selected_output(root, probe) == (str(basetemp),) and set(te.retained_folders(root)) == {probe}
    te.retain_tree(basetemp, "process 7 not proven gone")  # a second, ordinary hold in the same marker
    assert set(te.retained_folders(root)) == {basetemp}
    os.unlink(basetemp / te.RETENTION_MARKER)
    for older in (te.SELECTED_OUTPUT_REASON + "child=" + probe.name + "\t" + str(probe),  # the tab format
                  te.SELECTED_OUTPUT_REASON + "child=\x00" + probe.name + "\x00" + str(probe),  # the NUL format
                  te.SELECTED_OUTPUT_REASON + te.selected_child_reason(probe, probe)):  # a plain hold's words
        te.retain_tree(basetemp, older)
        assert set(te.retained_folders(root)) == {basetemp}, older
        os.unlink(basetemp / te.RETENTION_MARKER)
    if os.name != "nt":  # a tab is legal in a POSIX name; no child line carries it, so its basetemp is held whole
        tabbed = basetemp / "test\ttab0"
        tabbed.mkdir()
        with pytest.raises(ValueError):
            te.selected_child_reason(tabbed, tabbed)
        assert te.retain_selected_output(root, tabbed) == (str(basetemp),)
        assert set(te.retained_folders(root)) == {basetemp}
        assert retire_synthetic_retention(basetemp, te.SELECTED_OUTPUT_REASON + te.one_line(tabbed))
        te.retain_tree(basetemp, te.SELECTED_CHILD_REASON + tabbed.name + "/ for " + str(tabbed))
        assert set(te.retained_folders(root)) == {basetemp}
        os.unlink(basetemp / te.RETENTION_MARKER)
        tabbed.rmdir()
    # A spelling with NUL cannot be read and keeps the root; it and its line breaks, U+2028 among them, are written
    # escaped, so the marker holds one line, which no reader splits into a child line.
    spelled = str(probe) + "\n" + te.selected_child_reason(sibling, sibling) + "\u2028\r\x00x"
    assert te.retain_selected_output(root, spelled) == (str(root),)
    assert te.retained_folders(root) == {root: [root / te.RETENTION_MARKER]}
    line = te.SELECTED_OUTPUT_REASON + te.one_line(spelled)
    assert (root / te.RETENTION_MARKER).read_text(encoding="utf-8").splitlines() == [line] and line.isprintable()
    assert retire_synthetic_retention(root, line)
    assert te.retain_selected_output(root, probe) == (str(basetemp),) and set(te.retained_folders(root)) == {probe}
    assert _teardown(sibling, root) and not _teardown(probe, root)
    assert retire_synthetic_retention(basetemp, te.selected_child_reason(probe, probe))


def _owner_env(**extra):
    dropped = {"OUROBOROS_TEST_TEMP_ROOT", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_TESTRUNUID",
               "OUROBOROS_TEST_EVIDENCE_ROOT"}
    return {**{key: value for key, value in os.environ.items() if key not in dropped}, **extra}


# A real outer session under safe_test: one test runs a real nested pytest CLI session (the repository's conftest)
# and reads its export; healthy siblings record their folders. "owned":
# the nested session runs in a run of the test's own (owned_process_temp),
# since the test needs the report only until its end. "shared": the outer session has an explicit
# --basetemp, and the nested one, under the shared owner, exports its results into the test's folder (spelled with
# the run root's name in the other case where the volume ignores case) and its raw JUnit into the outer session's temp
# (on POSIX through a link there back into the test's folder). "declared": no --basetemp, and the nested session
# takes the outer test's own existing folder as its report folder. "external": the outer session's --basetemp is
# outside the run's root, and the nested session takes the outer test's folder there as its report folder. "home":
# that --basetemp is under the launcher's undeclared HOME inside the run's root. PROBE_PHASE starts the nested
# session in the call phase (default), in a fixture's setup or in its finalizer.
_PROBE = '''
import hashlib, json, os, pathlib, subprocess, sys, tempfile
import pytest
from ouroboros.test_environment import owned_process_temp

REPO, OUT = pathlib.Path(os.environ["PROBE_REPO"]), pathlib.Path(os.environ["PROBE_OUT"])
MODE, NESTED_EXIT = os.environ["PROBE_MODE"], int(os.environ["NESTED_EXIT"])
PHASE = os.environ.get("PROBE_PHASE", "call")


def _note(name, value):
    with (OUT / "notes.txt").open("a") as stream:
        stream.write(f"{name} {value}\\n")


def _digests(path):
    files = sorted(path.rglob("*")) if path.is_dir() else [path]
    return {str(item): hashlib.sha256(item.read_bytes()).hexdigest() for item in files if item.is_file()}


def test_a_sibling_before(tmp_path):
    (tmp_path / "bytes").write_text("healthy")
    _note("folder", tmp_path)


def _nested(tmp_path):
    tree, evidence, extra = tmp_path / "tree", tmp_path / "evidence" / "base", []
    (tree / "tests").mkdir(parents=True)
    (tree / "tests" / "test_inner.py").write_text(f"def test_nested():\\n    assert {NESTED_EXIT} == 0\\n")
    run = owned_process_temp() if MODE == "owned" else None
    if MODE == "declared":  # the outer test's own folder, one that exists, as the report folder
        evidence = tmp_path
    if MODE == "external":  # the outer test's own folder, under the outer session's basetemp outside the run's root
        evidence = tmp_path
    if MODE == "home":  # the outer test's own folder, under an explicit basetemp in the launcher's undeclared HOME
        evidence = tmp_path
        home = pathlib.Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"], "home")
        (home / "neighbour").mkdir(exist_ok=True)
        (home / "neighbour" / "data.bin").write_bytes(b"independent command data")
        (home / "unique").write_bytes(b"unique command data")
    if MODE == "shared":
        root = pathlib.Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"])
        alias_root = root.with_name(root.name.swapcase())
        if alias_root.name != root.name and alias_root.is_dir() and alias_root.samefile(root):
            evidence = alias_root / tmp_path.relative_to(root) / "evidence" / "base"
        temp = pathlib.Path(tempfile.gettempdir())
        junit = temp / "private" / "junit.xml"
        if os.name != "nt":  # on POSIX through a link in the outer session's temp to this test's folder
            (tmp_path / "second").mkdir()
            (temp / "second-report").symlink_to(tmp_path / "second", target_is_directory=True)
            junit = temp / "second-report" / "junit.xml"
        extra = [f"--junitxml={junit}"]
    entry = tmp_path / "run_pytest.py"
    owner = f"os.environ['OUROBOROS_TEST_TEMP_ROOT'] = {str(run)!r}\\n" if run else ""
    entry.write_text(f"import os, sys\\n{owner}sys.path.insert(0, {str(REPO)!r})\\nimport pytest\\n"
                     f"raise SystemExit(pytest.main(['-p', 'tests.conftest', '-o', 'addopts=', '--rootdir', {str(tree)!r},"
                     f" '--confcutdir', {str(tree)!r}, '-p', 'no:cacheprovider', *sys.argv[1:]]))\\n")
    code = subprocess.call([sys.executable, str(entry), "-q", f"--ci-evidence-dir={evidence}", *extra], cwd=tree)
    assert code == NESTED_EXIT, code
    assert json.loads((evidence / "results.json").read_text())["selected_nodeids"] == ["tests/test_inner.py::test_nested"]
    for report in (evidence, *(pathlib.Path(arg.split("=", 1)[1]) for arg in extra)):
        _note("report", json.dumps(_digests(report)))
    _note("folder", tmp_path)
    assert os.environ["OUTER_FAILS"] == "0"


@pytest.fixture
def deferred(tmp_path):
    """A fixture's SETUP or its finalizer starts the nested session, instead of the call phase (#5072)."""
    if PHASE == "setup":
        _nested(tmp_path)
    yield
    if PHASE == "finalizer":
        _nested(tmp_path)


def test_nested_probe(deferred, tmp_path):
    if PHASE == "call":
        _nested(tmp_path)


def test_a_sibling_after(tmp_path):
    (tmp_path / "bytes").write_text("healthy")
    _note("folder", tmp_path)
'''

_OUTER = '''
import os, sys, pytest
basetemp = {"shared": f"--basetemp={os.path.join(os.environ['OUROBOROS_TEST_TEMP_ROOT'], 'chosen-base')}",
            "external": f"--basetemp={os.path.join(os.environ['PROBE_OUTSIDE'], 'chosen-base')}",
            "home": f"--basetemp={os.path.join(os.environ['OUROBOROS_TEST_TEMP_ROOT'], 'home', 'chosen-base')}"}.get(
    os.environ["PROBE_MODE"])
sys.exit(pytest.main(["-p", "tests.conftest", "-o", "addopts=", "-p", "no:cacheprovider", "-q", *sys.argv[1:],
                      *([basetemp] if basetemp else [])]))
'''


def _probe_run(tmp_path, *, unselected=False, **env):
    probe, out, parent, evidence = (tmp_path / name for name in ("probe", "out", "parent", "evidence"))
    for path in (probe, out, parent, evidence):
        path.mkdir()
    (tmp_path / "outside").mkdir()
    (probe / "test_probe.py").write_text(_PROBE, encoding="utf-8")
    command = [suite_python(), "-c", _OUTER, "--rootdir", str(probe), "--confcutdir", str(probe),
               str(probe / "test_probe.py")]
    chosen = [] if unselected else ["--temp-parent", str(parent)]  # unselected: the launcher's own choice of parent
    result = subprocess.run([*_LAUNCHER, *chosen, "--evidence-dir", str(evidence), "--", *command],
                            cwd=REPO, text=True, capture_output=True, timeout=600,
                            env=_owner_env(PROBE_REPO=str(REPO), PROBE_OUT=str(out), PROBE_OUTSIDE=str(tmp_path / "outside"),
                                          **env))
    written = out / "notes.txt"
    notes = [line.split(" ", 1) for line in written.read_text().splitlines()] if written.is_file() else []
    lines = [line for line in result.stderr.splitlines() if line.startswith(("SAFE_TEST_RETAINED ", "SAFE_TEST_RELEASED "))]
    assert len(lines) == 1, result.stdout + result.stderr
    word, root = lines[0].split(" ", 1)
    (record,) = evidence.glob("*/result.json")  # safe_test's own, in the fresh directory it made
    return (result, [Path(value) for name, value in notes if name == "folder"],
            [json.loads(value) for name, value in notes if name == "report"], word, Path(root),
            json.loads(record.read_text(encoding="utf-8")))


@pytest.mark.parametrize("nested_exit, outer_fails", [(0, 0), (1, 0), (0, 1)],
                         ids=["green", "nested-red", "outer-red"])
def test_a_nested_session_in_a_run_of_the_tests_own_holds_nothing_of_the_enclosing_run(tmp_path, nested_exit,
                                                                                       outer_fails):
    result, folders, reports, word, root, record = _probe_run(
        tmp_path, PROBE_MODE="owned", NESTED_EXIT=str(nested_exit), OUTER_FAILS=str(outer_fails))
    assert result.returncode == outer_fails, result.stdout + result.stderr
    assert len(folders) == 3 and len(reports) == 1, (folders, reports)
    # Before #5072 the nested session's marker held the whole root: every later passed folder waited, and the run
    # ended retained. With the nested session in its own run, each passed folder goes at its teardown (a failed one
    # waits for the run's own release, which takes it on red as on green), and the run is released.
    assert f"test folders: {3 - outer_fails} released, {outer_fails} waited" in result.stdout, result.stdout
    assert word == "SAFE_TEST_RELEASED" and not root.exists(), record
    assert record["cleanup"]["retained"] == [] and record["kept"] == [], record
    assert not any(folder.exists() for folder in folders)


def test_reports_a_nested_session_selects_under_the_shared_owner_are_read_after_it_byte_for_byte(tmp_path):
    result, folders, reports, word, root, record = _probe_run(tmp_path, PROBE_MODE="shared", NESTED_EXIT="0",
                                                              OUTER_FAILS="0")
    assert result.returncode == 0, result.stdout + result.stderr  # a selected output's hold is no leaked retention
    assert word == "SAFE_TEST_RETAINED" and len(reports) == 2, (record, reports)
    for digests in reports:  # each read by the spelling its session was given: the results and the raw JUnit
        assert digests and {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in digests} == digests
    # The results keep the probe's folder (inside the undeclared explicit basetemp, which the run then keeps); the
    # JUnit keeps the outer session's root, where it or its link sits, and on POSIX the probe's folder it links to.
    # Both healthy siblings go at their teardown, the nested session's root at the run's release.
    assert "test folders: 2 released, 1 waited" in result.stdout, result.stdout
    before, probe, after = folders
    junit = Path(next(iter(reports[1])))
    session = root / junit.relative_to(root).parts[0]
    assert sorted(fact["path"] for fact in record["kept"]) == sorted([str(root / "chosen-base"), str(session)]), record
    assert sorted(path.name for path in root.iterdir()) == sorted(["chosen-base", session.name]), list(root.iterdir())
    assert probe.is_dir() and not before.exists() and not after.exists()
    # The results were exported and read through whichever spelling the nested session was actually given: the alias
    # root's whenever this volume ignores case (APFS, NTFS), the probe folder's own otherwise. Before #5072 a
    # last-name guard never chose the alias. Components compare as strings; Path equality folds case on Windows.
    alias_root = root.with_name(root.name.swapcase())
    caseless = alias_root.name != root.name and alias_root.is_dir() and alias_root.samefile(root)
    spelled = (alias_root if caseless else probe).parts
    assert all(Path(name).parts[:len(spelled)] == spelled for name in reports[0]), reports[0]
    markers = te.retention_markers(root)
    expected = [probe, junit.parent.parent, *([probe / "second"] if os.name != "nt" else [])]
    assert sorted(found.parent for found in markers) == sorted(expected), markers
    for found in markers:
        reasons = [line for line in found.read_text(encoding="utf-8").splitlines()
                   if line.startswith((te.SELECTED_OUTPUT_REASON, te.SELECTED_CHILD_REASON))]
        assert retire_synthetic_retention(found.parent, *reasons)  # the nested session is gone


def test_a_nested_session_may_take_the_outer_tests_own_folder_as_its_report_folder(tmp_path):
    """The outer session claims its basetemp (no ``--basetemp``); the nested one, sharing the run, selects the outer
    test's own folder, which exists. Its marker sits in the basetemp and names that one folder: the folder waits,
    its healthy siblings still go, and the run keeps that folder alone."""
    result, folders, reports, word, root, record = _probe_run(tmp_path, PROBE_MODE="declared", NESTED_EXIT="0",
                                                              OUTER_FAILS="0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert word == "SAFE_TEST_RETAINED" and len(reports) == 1, (record, reports)
    for digests in reports:
        assert digests and {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in digests} == digests
    assert "test folders: 2 released, 1 waited" in result.stdout, result.stdout
    before, probe, after = folders
    assert probe.is_dir() and (probe / "results.json").is_file() and not before.exists() and not after.exists()
    assert [fact["path"] for fact in record["kept"]] == [str(probe)], record
    assert sorted(path.name for path in root.iterdir()) == ["b0"], list(root.iterdir())
    assert [found.parent for found in te.retention_markers(root)] == [root / "b0" / "t"]
    assert retire_synthetic_retention(root / "b0" / "t", te.selected_child_reason(probe, probe))


def test_a_nested_session_under_a_basetemp_outside_the_run_keeps_its_report_in_the_outer_tests_folder(tmp_path):
    """The outer session's explicit ``--basetemp`` is outside the run's root, so the run's own release never
    reaches the test's folder there: only that folder's own teardown. The nested session, sharing the run, takes the
    folder as its report folder; a child marker in that basetemp names it, and no file of ours appears in the
    report."""
    result, folders, reports, word, root, record = _probe_run(tmp_path, PROBE_MODE="external", NESTED_EXIT="0",
                                                             OUTER_FAILS="0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert word == "SAFE_TEST_RELEASED" and not root.exists() and record["kept"] == [], record
    assert len(reports) == 1, reports
    for digests in reports:
        assert digests and {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in digests} == digests
    assert "test folders: 2 released, 1 waited" in result.stdout, result.stdout
    before, probe, after = folders
    assert probe.is_dir() and (probe / "results.json").is_file() and not before.exists() and not after.exists()
    assert te.retention_markers(probe) == []  # nothing of ours in the report
    assert te.retention_markers(probe.parent) == [probe.parent / te.RETENTION_MARKER]
    assert retire_synthetic_retention(probe.parent, te.selected_child_reason(probe, probe))


@pytest.mark.parametrize("mode, phase", [("home", "setup"), ("home", "finalizer"),
                                        ("external", "setup"), ("external", "finalizer")])
def test_a_fixture_phase_selecting_the_active_folder_names_only_that_test(tmp_path, mode, phase):
    """#5072 findings 1, 2 and 4 in real runs: a fixture's SETUP or finalizer starts the nested pytest, which takes the
    outer test's own folder as its report folder, under an explicit ``--basetemp`` outside the run's root
    ("external") or under the launcher's undeclared HOME inside it ("home"). Only that test is named at its basetemp
    and the healthy siblings go at their teardown; in "home" the run's release leaves HOME whole, its file and its
    non-empty subdirectory. The launcher chooses its own parent (no ``--temp-parent``). Only once all of that holds
    is the one selected line retired (its nested session is gone) and, in "home", the run nothing else holds freed;
    a failure leaves the run and every marker as they are, for a reader."""
    result, folders, reports, word, root, record = _probe_run(
        tmp_path, unselected=True, PROBE_MODE=mode, PROBE_PHASE=phase, NESTED_EXIT="0", OUTER_FAILS="0")
    assert result.returncode == 0, result.stdout + result.stderr
    before, probe, after = folders
    assert len(reports) == 1 and reports[0], reports
    for name, digest in reports[0].items():  # the report's bytes, read after the run
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    assert json.loads((probe / "results.json").read_text())["selected_nodeids"] == [
        "tests/test_inner.py::test_nested"]
    assert "test folders: 2 released, 1 waited" in result.stdout, result.stdout
    assert probe.is_dir() and not before.exists() and not after.exists()
    assert te.retention_markers(probe) == []  # nothing of ours in the report
    assert te.retention_markers(probe.parent) == [probe.parent / te.RETENTION_MARKER]
    if mode == "home":
        assert word == "SAFE_TEST_RETAINED" and root.is_dir(), record
        assert [fact["path"] for fact in record["kept"]] == [str(probe)], record
        assert record["kept"][0]["reasons"] == [te.selected_child_reason(probe, probe)]
        home = root / "home"
        assert (home / "unique").read_bytes() == b"unique command data"
        assert (home / "neighbour" / "data.bin").read_bytes() == b"independent command data"
        assert sorted(path.name for path in root.iterdir()) == ["home"], list(root.iterdir())
    else:
        assert word == "SAFE_TEST_RELEASED" and not root.exists() and record["kept"] == [], record
    assert retire_synthetic_retention(probe.parent, te.selected_child_reason(probe, probe))
    if mode == "home":
        assert te.retention_markers(root) == []
        shutil.rmtree(root)  # this test's own run under the launcher's parent, which nothing holds any more


def test_a_junit_file_spelled_with_an_environment_variable_is_held_where_its_writer_puts_it(tmp_path):
    """``--junitxml`` names a file as the JUnit writer reads it: variables and ``~`` expanded first. A real test
    runs, the XML is written, and the owner's release keeps it readable at that expanded path."""
    home, data, temp, run, tree = (tmp_path / name for name in ("home", "data", "temp", "run", "tree"))
    for path in (home, data, temp, run / "tmp", tree):
        path.mkdir(parents=True)
    (tree / "test_junit.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    env = _owner_env(OUROBOROS_ALLOW_LIVE_DATA_TESTS="1", HOME=str(home), OUROBOROS_DATA_DIR=str(data),
                     OUROBOROS_SETTINGS_PATH=str(data / "settings.json"), OUROBOROS_TEST_TEMP_ROOT=str(run),
                     TMPDIR=str(run / "tmp"))
    result = subprocess.run([suite_python(), "-m", "pytest", "-p", "tests.conftest", "-o", "addopts=",
                             "-p", "no:cacheprovider", "--rootdir", str(tree), "--confcutdir", str(tree),
                             "--junitxml=$TMPDIR/junit.xml", str(tree)],
                            cwd=REPO, text=True, capture_output=True, timeout=120, env=env)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr
    (xml,) = run.rglob("junit.xml")
    assert xml.parent == run / "tmp" and b"test_ok" in xml.read_bytes()
    te.release_except_retained(run, te.retained_folders(run), shutil.rmtree)
    assert xml.is_file() and b"test_ok" in xml.read_bytes()
    assert retire_synthetic_retention(run / "tmp", te.SELECTED_OUTPUT_REASON + str(xml))


def test_a_live_data_session_under_an_owner_keeps_its_selected_report(tmp_path):
    """The live-data opt-in skips the hermetic boundary in tests/conftest.py, never this hold. Everything it could
    reach is this test's: a synthetic HOME, data root and temp; ``--help`` configures the session and runs nothing."""
    home, data, temp, run, tree = (tmp_path / name for name in ("home", "data", "temp", "run", "tree"))
    for path in (home, data, temp, run / "tmp", tree):
        path.mkdir(parents=True)
    destination = run / "tmp" / "report"
    env = _owner_env(OUROBOROS_ALLOW_LIVE_DATA_TESTS="1", HOME=str(home), OUROBOROS_DATA_DIR=str(data),
                     OUROBOROS_SETTINGS_PATH=str(data / "settings.json"), OUROBOROS_TEST_TEMP_ROOT=str(run),
                     TMPDIR=str(temp))
    result = subprocess.run([suite_python(), "-m", "pytest", "-p", "tests.conftest", "-o", "addopts=",
                             "-p", "no:cacheprovider", "--rootdir", str(tree), "--confcutdir", str(tree),
                             f"--ci-evidence-dir={destination}", "--help", str(tree)],
                            cwd=REPO, text=True, capture_output=True, timeout=120, env=env)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr
    assert te.retention_markers(run) == [run / "tmp" / te.RETENTION_MARKER]
    assert retire_synthetic_retention(run / "tmp", te.SELECTED_OUTPUT_REASON + str(destination))
