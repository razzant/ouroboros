"""Focused tests for ouroboros.code_search_rg.

Which files a search may read (regular, in-root, admitted by the gate), how they
reach ripgrep in batches while the walk goes on, and what the answer keeps and
says when a cap, the clock or ripgrep itself ends the scan early, a folder cannot
be listed or a file's name cannot be written.
"""
import base64
import errno
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import ouroboros.code_search_rg as rg
from ouroboros import work_domain
from ouroboros.tools import core
from ouroboros.tools.registry import ToolContext


def _install_fake_rg(tmp_path, monkeypatch):
    """Install an executable stand-in rg: emits an rg-JSON match per path with the needle."""
    fake = tmp_path / "fake_rg.py"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "needle = args[args.index('--') + 1]\n"
        "paths = args[args.index('--') + 2:]\n"
        "for p in paths:\n"
        "    try:\n"
        "        text = pathlib.Path(p).read_text(errors='replace')\n"
        "    except Exception:\n"
        "        continue\n"
        "    if needle in text:\n"
        "        line = (text.splitlines() or [''])[0]\n"
        "        print(json.dumps({'type': 'match', 'data': {'path': {'text': p}, 'line_number': 1, 'lines': {'text': line + '\\n'}}}))\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    if os.name == "nt":
        wrapper = tmp_path / "fake_rg.cmd"
        wrapper.write_text(f"@echo off\r\n\"{sys.executable}\" \"{fake}\" %*\r\n", encoding="utf-8")
        target = wrapper
    else:
        target = fake
    monkeypatch.setattr(rg, "_rg_binary", lambda: str(target))


@pytest.mark.skipif(os.name == "nt", reason="os.mkfifo is POSIX-only")
def test_is_search_skippable_rejects_non_regular_files(tmp_path):
    regular = tmp_path / "code.py"
    regular.write_text("x = 1\n", encoding="utf-8")
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    try:
        assert rg.is_search_skippable(regular) is False
        # FIFOs/devices report st_size 0 and read_text() never terminates — must skip.
        assert rg.is_search_skippable(fifo) is True
    finally:
        fifo.unlink()


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
def test_is_search_skippable_rejects_symlinks(tmp_path):
    # A symlink inside an allowed root can point outside it; search_code must never
    # follow it (resource-confinement). is_search_skippable rejects symlinks outright.
    outside = tmp_path / "outside.txt"
    outside.write_text("secret needle\n", encoding="utf-8")
    link = tmp_path / "inside_link.txt"
    link.symlink_to(outside)
    assert rg.is_search_skippable(link) is True


def test_format_search_result_surfaces_file_cap_note():
    # No matches + capped scan: the cap MUST be disclosed (else "no matches" misleads).
    empty = rg.RgSearchResult(matches=[], truncated=False, file_capped=True)
    out = rg.format_search_result(
        display_path="active_workspace", root_name="active_workspace",
        root_path=pathlib.Path("/repo"), query="needle",
        regex=False, max_results=200, result=empty,
    )
    assert "scan stopped" in out.lower()


def test_search_with_rg_spans_batch_boundary(tmp_path, monkeypatch):
    # Force a tiny argv budget so each file lands in its own batch; the only match
    # lives in the LAST file, so finding it proves search_with_rg collects matches
    # across batch boundaries. (Driving this via the budget rather than hundreds of
    # files keeps each invocation's argv tiny — safe under the Windows test wrapper's
    # cmd.exe ~8191-char command-line limit.)
    monkeypatch.setattr(rg, "_ARGV_CHAR_BUDGET", 1)
    for i in range(5):
        (tmp_path / f"f{i}.txt").write_text(
            "needle here\n" if i == 4 else "nothing\n", encoding="utf-8"
        )
    _install_fake_rg(tmp_path, monkeypatch)
    result = rg.search_with_rg(tmp_path, "needle", regex=False, include="*.txt")
    assert isinstance(result, rg.RgSearchResult)
    assert any(m.path.name == "f4.txt" for m in result.matches)
    assert result.file_capped is False


def test_search_with_rg_caps_file_scan_and_reports(tmp_path, monkeypatch):
    for i in range(10):
        (tmp_path / f"f{i}.txt").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr(rg, "MAX_SEARCH_FILES_SCANNED", 3)
    _install_fake_rg(tmp_path, monkeypatch)
    result = rg.search_with_rg(tmp_path, "needle", regex=False, include="*.txt")
    assert result.file_capped is True  # os.walk stopped at MAX_SEARCH_FILES_SCANNED
    rendered = rg.format_search_result(
        display_path="active_workspace", root_name="active_workspace",
        root_path=tmp_path, query="needle", regex=False, max_results=200, result=result,
    )
    assert "scan stopped" in rendered.lower()


def _needles(tmp_path, *names):
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in names:
        (repo / name).write_text("needle\n", encoding="utf-8")
    return repo, ToolContext(repo_dir=repo, drive_root=tmp_path / "data")


ELSEWHERE = "/elsewhere/closed.txt"  # a path only ripgrep's own messages hold


def _hit(path, line=1):
    raw = path.encode("utf-8", "surrogateescape")
    try:
        named = {"text": raw.decode("utf-8")}
    except UnicodeDecodeError:  # rg's own rule for a path
        named = {"bytes": base64.b64encode(raw).decode("ascii")}
    return json.dumps({"type": "match", "data": {
        "path": named, "line_number": line, "lines": {"text": "needle\n"}}}) + "\n"


def _stand_in_rg(monkeypatch, log, answer=lambda path: (_hit(path), 0)):
    """One file per batch, each answered in-process: ``answer(path)`` gives (stdout, exit code) or raises."""
    def run(cmd, *, timeout, **_kwargs):
        (path,) = cmd[cmd.index("--") + 2:]
        log.extend([("rg", pathlib.Path(path).name), ("limit", timeout)])
        stdout, code = answer(path)
        return subprocess.CompletedProcess(cmd, code, stdout, f"rg: {ELSEWHERE}: Permission denied" if code else "")

    monkeypatch.setattr(rg, "_rg_binary", lambda: "rg")
    monkeypatch.setattr(rg, "_ARGV_CHAR_BUDGET", 1)
    monkeypatch.setattr(rg.subprocess, "run", run)


def test_rg_reads_admitted_files_in_walk_order_before_the_walk_ends(tmp_path, monkeypatch):
    """Matches of a large tree must not wait for its whole walk; a refused file reaches neither rg nor the answer."""
    repo, _ctx = _needles(tmp_path, "a.txt", "b.txt", "c.txt", "d.txt")
    log = []
    _stand_in_rg(monkeypatch, log, lambda path: (_hit(path) + _hit(str(repo / "b.txt")), 0))
    result = rg.search_with_rg(repo, "needle", regex=False,
                               path_allowed=lambda path: log.append(("gate", path.name)) or path.name != "b.txt")
    assert [name for what, name in log if what == "rg"] == ["a.txt", "c.txt", "d.txt"]
    assert log.index(("rg", "a.txt")) < log.index(("gate", "d.txt")), log
    assert [match.path.name for match in result.matches] == ["a.txt", "c.txt", "d.txt"]
    assert (result.files_selected, result.walk_cut) == (3, False)


def test_every_match_is_admitted_anew_and_a_refusal_ends_its_file(tmp_path, monkeypatch):
    """Rights can change while rg reads: an admission covers one match, the first refusal all that follow it."""
    repo, _ctx = _needles(tmp_path, "a.txt")
    _stand_in_rg(monkeypatch, [], lambda path: ("".join(_hit(path, line) for line in (1, 2, 3)), 0))
    decisions = [True, True, False, True]  # one before rg reads the file, then one per match until a refusal
    result = rg.search_with_rg(repo, "needle", regex=False, path_allowed=lambda _path: decisions.pop(0))
    assert [match.line for match in result.matches] == [1]
    assert decisions == [True]


@pytest.mark.parametrize("backend", ["rg", "python", "rg-then-python", pytest.param(
    "work-root", marks=pytest.mark.skipif(os.name == "nt", reason="a work domain needs a POSIX host"))])
def test_a_folder_that_cannot_be_listed_is_unknown_and_costs_the_others_nothing(tmp_path, monkeypatch, backend):
    """A walk passes such a folder over without a word. What it holds is unknown, so it is no file of the total: it is
    told apart and unnamed, once even when Python repeats rg's walk, and the folders beside it are searched."""
    repo, ctx = _needles(tmp_path, "a.txt")
    for folder in ("locked", "open"):
        (repo / folder).mkdir()
        (repo / folder / "b.txt").write_text("needle\n", encoding="utf-8")
    (repo / "big.txt").write_bytes(b"x" * (rg.MAX_FILE_SIZE_BYTES + 1))
    if backend.startswith("rg"):
        _stand_in_rg(monkeypatch, [], lambda path: (_hit(path), 0) if backend == "rg" else ("", 2))
    else:
        monkeypatch.setattr(rg, "_rg_binary", lambda: "")
    if backend == "work-root":  # a managed deployment's folder: never rg's, walked by held descriptors
        monkeypatch.setattr(work_domain, "_domain", lambda: SimpleNamespace(work_roots=[(str(repo), "/work")]))
    whole = core._code_search(ctx, "needle")
    assert "locked/b.txt:1: needle" in whole and "folder(s)" not in whole, whole

    def refusing(listing):
        def look(path=".", **kwargs):
            if os.path.basename(str(path)) == "locked":
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return listing(path, **kwargs)
        return look

    for owner, name in ((os, "scandir"), (work_domain, "entries")):
        monkeypatch.setattr(owner, name, refusing(getattr(owner, name)))
    told = "1 folder(s) could not be listed: what they hold is unknown and was not searched"
    result = core._code_search(ctx, "needle")
    assert "a.txt:1: needle" in result and "open/b.txt:1: needle" in result and "locked" not in result, result
    assert f"1 file(s) were present but not searched (oversized=1). {told}" in result, result
    if backend == "rg":  # which folder it was goes to the search of archives alone, so that it counts none again
        assert rg.search_with_rg(repo, "needle", regex=False).unlisted == (str(repo / "locked"),)
    alone = core._code_search(ctx, "needle", path="locked")
    assert alone.startswith("No matches found") and told in alone, alone


BYTE_NAMES = pytest.mark.skipif(os.name == "nt", reason="a Windows name holds no undecodable bytes")


@BYTE_NAMES
@pytest.mark.parametrize("backend", ["rg", "python"])
def test_a_match_is_told_under_its_files_exact_name_or_without_any(tmp_path, monkeypatch, backend):
    """A trailing space belongs to a name. A name that is not UTF-8 would spoil the whole answer, which is: its file is
    told as one that matched, however many of its lines did, and takes no result from the others."""
    repo, ctx = _needles(tmp_path)
    unwritable, read_bytes = os.fsdecode(b"a\xff.txt"), pathlib.Path.read_bytes
    # Stand-ins for the disk: this volume need not store such names.
    monkeypatch.setattr(os, "walk", lambda top, **_kwargs: iter([(str(top), [], [unwritable, "b.txt "])]))
    monkeypatch.setattr(core, "_search_file_facts", lambda _path, **_kwargs: ("", 14))
    monkeypatch.setattr(pathlib.Path, "read_bytes",
                        lambda path: b"needle\nneedle\n" if path.parent == repo else read_bytes(path))
    if backend == "rg":
        _stand_in_rg(monkeypatch, [], lambda path: (_hit(path) + _hit(path, 2), 0))
    else:
        monkeypatch.setattr(rg, "_rg_binary", lambda: "")
    result = core._code_search(ctx, "needle", max_results=2)
    header, rows = result.encode("utf-8").decode("utf-8").split("\n\n")
    assert rows.splitlines() == ["active_workspace:b.txt :1: needle", "active_workspace:b.txt :2: needle"], result
    assert "1 file(s) hold a match but are not shown" in header and ".txt" not in header, result


@BYTE_NAMES
def test_a_byte_name_above_the_search_hides_nothing_and_the_gate_comes_first(tmp_path, monkeypatch):
    """rg then gives every path as bytes. The gate judges the very path rg read, and a file it refuses by then is not even
    told as one that matched. An answer never writes the name of the folder above, so the other files keep their matches."""
    root = tmp_path / os.fsdecode(b"caf\xe9")  # constructed: this volume need not store it
    refused, unwritable, plain = (root / name for name in (os.fsdecode(b"a\xff.txt"), os.fsdecode(b"b\xff.txt"), "c.txt"))
    is_dir, asked, dropped = pathlib.Path.is_dir, [], {}
    monkeypatch.setattr(pathlib.Path, "is_dir", lambda path, **kwargs: path == root or is_dir(path, **kwargs))
    monkeypatch.setattr(os, "walk", lambda top, **_kwargs: iter([(top, [], [refused.name, unwritable.name, plain.name])]))
    _stand_in_rg(monkeypatch, [])

    def gate(path):
        asked.append(path)
        return path != refused or asked.count(path) == 1

    result = rg.search_with_rg(root, "needle", regex=False, path_allowed=gate, dropped=dropped)
    assert [match.path for match in result.matches] == [plain] and dropped == {"unwritable_names": 1}
    assert len(asked) == 6 and [asked.count(path) for path in (refused, unwritable, plain)] == [2, 2, 2], asked


def test_a_full_answer_ends_the_walk_and_its_counts_say_so(tmp_path, monkeypatch):
    """Once max_results is reached the rest of the tree is neither walked nor claimed as counted."""
    _repo, ctx = _needles(tmp_path, *(f"f{i}.txt" for i in range(6)))
    log, real_facts = [], core._search_file_facts
    _stand_in_rg(monkeypatch, log)
    monkeypatch.setattr(core, "_search_file_facts",
                        lambda path, **kwargs: log.append(("gate", path.name)) or real_facts(path, **kwargs))
    result = core._code_search(ctx, "needle", max_results=2)
    assert [name for what, name in log if what == "rg"] == ["f0.txt", "f1.txt"]
    assert ("gate", "f3.txt") not in log, log
    assert "truncated at 2 results" in result and "2 file(s) selected" in result, result
    assert "not reached are not counted" in result, result


@pytest.mark.parametrize("regex", [False, True], ids=["literal", "regex"])
def test_rg_reports_one_line_more_than_the_answer_can_take(tmp_path, monkeypatch, regex):
    """One admitted file can repeat a short match half a million times: the rest of it is not reported, and that
    extra line still tells a cut answer from a full one."""
    if not rg._rg_binary():
        pytest.skip("ripgrep is not installed")
    repo, _ctx = _needles(tmp_path, "a.txt")
    (repo / "b.txt").write_text("needle\n" * 30, encoding="utf-8")
    everything = [("a.txt", 1), *(("b.txt", line) for line in range(1, 31))]
    real_run, reported = subprocess.run, []

    def run(cmd, **kwargs):
        proc = real_run(cmd, **kwargs)
        reported.append(proc.stdout.count('"type":"match"'))
        return proc

    monkeypatch.setattr(rg, "_ARGV_CHAR_BUDGET", 1)  # one file per call: the second is asked only for what is left
    monkeypatch.setattr(rg.subprocess, "run", run)
    for wanted in (1, 2, 30, 31, 32):
        reported.clear()
        result = rg.search_with_rg(repo, "needle", regex=regex, max_results=wanted)
        assert [(match.path.name, match.line) for match in result.matches] == everything[:wanted], wanted
        assert result.truncated == (wanted < 31) and sum(reported) <= wanted + 1, (wanted, reported)


def test_a_file_refused_once_rg_has_read_it_is_counted_not_passed_over(tmp_path, monkeypatch):
    """Refused lines can use up all that was asked of their file: the answer is still no clean "no matches", and
    one file counts once, however many of its lines rg printed."""
    if not rg._rg_binary():
        pytest.skip("ripgrep is not installed")
    repo, ctx = _needles(tmp_path, "a.txt")
    (repo / "a.txt").write_text("needle\n" * 5, encoding="utf-8")
    decisions = iter([("", 35)])  # admitted for rg, refused ever after
    monkeypatch.setattr(core, "_search_file_facts", lambda _path, **_kwargs: next(decisions, ("stat_error", 0)))
    result = core._code_search(ctx, "needle", max_results=1)
    assert result.startswith("No matches found") and "not searched (stat_error=1)" in result, result


def test_a_batch_output_is_let_go_before_the_next_call(tmp_path, monkeypatch):
    """The walk to the next batch can be long and its own output large: the previous one, raw or parsed, is not held."""
    repo, _ctx = _needles(tmp_path, "a.txt", "b.txt", "c.txt")
    held, crowded = [], [{"match": {"text": "n"}, "start": 0, "end": 1}] * 5000  # one line with that many matches

    def answer(path):
        search = sys._getframe()
        while search.f_code is not rg.search_with_rg.__code__:
            search = search.f_back
        held.append(len(repr(search.f_locals)))  # what the search itself still refers to, under whatever name
        event = json.loads(_hit(path))
        event["data"]["submatches"] = crowded
        return json.dumps(event) + '\n{"type": "summary"}\n', 0  # over 200,000 characters

    _stand_in_rg(monkeypatch, [], answer)
    assert len(rg.search_with_rg(repo, "needle", regex=False).matches) == 3
    assert len(held) == 3 and max(held) < 20_000, held


def _rg_by_call(monkeypatch, byte_budget):
    """Files answered in-process in rg's event shape, every match of a line named; returns the names of each call."""
    calls = []

    def events(path):
        offset = 0
        for number, line in enumerate(re.findall(rb"[^\n]*\n|[^\n]+", pathlib.Path(path).read_bytes()), 1):  # LF alone
            yield json.dumps({"type": "match", "data": {
                "path": {"text": path}, "lines": {"text": line.decode()}, "line_number": number,
                "absolute_offset": offset,
                "submatches": [{"match": {"text": "needle"}, "start": found.start(), "end": found.end()}
                               for found in re.finditer(b"needle", line)]}}) + "\n"
            offset += len(line)

    def run(cmd, **_kwargs):
        paths = cmd[cmd.index("--") + 2:]
        calls.append([pathlib.Path(path).stem for path in paths])
        return subprocess.CompletedProcess(cmd, 0, "".join(event for path in paths for event in events(path)), "")

    monkeypatch.setattr(rg, "_rg_binary", lambda: "rg")
    monkeypatch.setattr(rg, "_BATCH_BYTE_BUDGET", byte_budget)
    monkeypatch.setattr(rg.subprocess, "run", run)
    return calls


def test_files_of_dense_long_lines_share_a_call_only_within_the_byte_budget(tmp_path, monkeypatch):
    """By path length alone hundreds of such files fit one call, and rg names every match in them. The split loses
    nothing: each file is searched once, an empty one is still admitted, one over the whole budget goes alone."""
    repo, ctx = _needles(tmp_path)
    dense = b"needle " * 2000 + b"\n"  # bytes, so that a line is as long on Windows
    for name, lines in {"a": 1, "b": 1, "c": 0, "d": 3, "e": 1, "f": 1}.items():
        (repo / f"{name}.txt").write_bytes(dense * lines)
    calls = _rg_by_call(monkeypatch, 2 * len(dense))
    result = core._code_search(ctx, "needle")
    assert calls == [["a", "b", "c"], ["d"], ["e", "f"]]
    assert re.findall(r"(\w)\.txt:(\d): needle .*; first of 2000 matches at char 0 ", result) == [
        ("a", "1"), ("b", "1"), ("d", "1"), ("d", "2"), ("d", "3"), ("e", "1"), ("f", "1")], result
    assert "6 file(s) selected" in result and "truncated" not in result, result


def test_one_dense_line_is_made_into_no_more_rows_than_the_answer_takes(tmp_path, monkeypatch):
    """Without an LF a file is one line to rg, while read_file ends a line at every bare CR: half a million of them can
    match. Each row shown still counts all its matches, and one row more tells a cut answer from a full one."""
    repo, _ctx = _needles(tmp_path, "a.txt")
    (repo / "b.txt").write_bytes(b"needle needle needle\r" * 50)
    _rg_by_call(monkeypatch, rg._BATCH_BYTE_BUDGET)
    made, window = [], rg.match_window
    monkeypatch.setattr(rg, "match_window",
                        lambda *args, **kwargs: made.append(kwargs["read_line"]) or window(*args, **kwargs))
    everything = [("a.txt", 1), *(("b.txt", line) for line in range(1, 51))]
    for wanted in (1, 2, 50, 51, 52):
        made.clear()
        result = rg.search_with_rg(repo, "needle", regex=False, max_results=wanted)
        assert [(match.path.name, match.line) for match in result.matches] == everything[:wanted], wanted
        assert all("; first of 3 matches at char 0 " in match.text for match in result.matches[1:]), result.matches
        assert result.truncated == (wanted < 51) and len(made) == min(wanted, 50), (wanted, made)


@pytest.mark.parametrize(("gate", "expected"), [
    pytest.param(lambda path: rg.Admitted({"a": 3, "b": 0, "c": 4, "d": 9, "e": 1}[path.stem]),
                 [["a", "b", "c"], ["d"], ["e"]], id="named"),
    pytest.param(lambda _path: True, [["a"], ["b"], ["c"], ["d"], ["e"]], id="plain-true"),
])
def test_a_call_is_filled_by_the_sizes_the_gate_names(tmp_path, monkeypatch, gate, expected):
    """The gate has just looked at the file, so its number is taken as it is: the disk holds none of these. A plain
    ``True`` names no number and counts as the largest file a search admits."""
    repo, _ctx = _needles(tmp_path, *(f"{name}.txt" for name in "abcde"))
    calls = _rg_by_call(monkeypatch, 7)
    result = rg.search_with_rg(repo, "needle", regex=False, path_allowed=gate)
    assert calls == expected
    assert [match.path.stem for match in result.matches] == list("abcde") and result.files_selected == 5


@pytest.mark.parametrize(("backend", "slow", "found"), [
    pytest.param("rg", "f1.txt", [], id="rg-before-its-first-batch"),
    pytest.param("rg", "f2.txt", ["f0.txt"], id="rg-after-one-batch"),
    pytest.param("python", "f2.txt", ["f0.txt", "f1.txt"], id="python"),
])
def test_a_budget_spent_inside_one_folder_keeps_what_was_found(tmp_path, monkeypatch, backend, slow, found):
    """One folder can hold the whole tree: past the deadline no ripgrep starts, and no match found by then is lost."""
    _repo, ctx = _needles(tmp_path, *(f"f{i}.txt" for i in range(6)))
    log = []
    if backend == "rg":
        _stand_in_rg(monkeypatch, log)
    else:
        monkeypatch.setattr(rg, "_rg_binary", lambda: "")
    real_clock, real_facts, spent = time.monotonic, core._search_file_facts, {"sec": 0}

    def slow_file(path, **kwargs):
        if path.name == slow:
            spent["sec"] = 1e6
        return real_facts(path, **kwargs)

    monkeypatch.setattr(core, "_search_file_facts", slow_file)
    monkeypatch.setattr(time, "monotonic", lambda: real_clock() + spent["sec"])
    result = core._code_search(ctx, "needle")
    assert backend == "python" or [name for what, name in log if what == "rg"] == found, log
    assert all(f"{name}:1: needle" in result for name in found), result
    assert not any(f"f{i}.txt" in result for i in (3, 4, 5)), result
    assert "stopped at the time budget" in result, result


def test_one_ripgrep_call_gets_the_rest_of_the_budget_and_at_most_a_minute(tmp_path, monkeypatch):
    """No second is granted past the deadline, and a large budget does not let one call run on."""
    repo, _ctx = _needles(tmp_path, "f0.txt", "f1.txt", "f2.txt")
    log, now = [], [0.0]

    def answer(path):
        now[0] = {"f0.txt": 299.75, "f1.txt": 300.0}[pathlib.Path(path).name]
        return _hit(path), 0

    _stand_in_rg(monkeypatch, log, answer)
    monkeypatch.setattr(rg, "_search_wall_clock_sec", lambda: 300.0)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    result = rg.search_with_rg(repo, "needle", regex=False)
    assert [limit for what, limit in log if what == "limit"] == [60.0, 0.25]
    assert [match.path.name for match in result.matches] == ["f0.txt", "f1.txt"]
    assert (result.deadline_hit, result.walk_cut, result.files_selected) == (True, False, 3)


@pytest.mark.parametrize(("failure", "found", "said"), [
    pytest.param("deadline", 2, "stopped at the time budget", id="deadline"),
    pytest.param("one-call", 2, "one call ran over 60 seconds", id="one-call"),
    pytest.param("crash", 2, "exit code -9", id="crash"),
    pytest.param("exec", 1, "OSError", id="exec"),
])
def test_held_matches_outlive_a_later_ripgrep_failure(tmp_path, monkeypatch, failure, found, said):
    """A batch that times out, dies or cannot start costs no match printed by then; why is said without rg's words."""
    _repo, ctx = _needles(tmp_path, "f0.txt", "f1.txt", "f2.txt")
    monkeypatch.setenv("OUROBOROS_SEARCH_CODE_WALL_SEC", "300" if failure == "one-call" else "45")

    def answer(path):
        if path.endswith("f0.txt"):
            return _hit(path), 0
        if failure == "crash":
            return _hit(path), -9
        if failure == "exec":
            raise OSError(errno.E2BIG, "Argument list too long", ELSEWHERE)
        raise subprocess.TimeoutExpired(["rg", ELSEWHERE], 1, output=(_hit(path) + _hit(path)[:20]).encode())

    _stand_in_rg(monkeypatch, [], answer)
    result = core._code_search(ctx, "needle")
    assert [f"f{i}.txt:1: needle" in result for i in range(3)] == [i < found for i in range(3)], result
    assert said in result and "not reached are not counted" in result, result
    assert ("time budget" in result) == (failure == "deadline"), result
    assert not [word for word in ("elsewhere", "denied", "too long") if word in result], result


def test_a_call_stopped_at_its_own_limit_with_nothing_held_is_answered_by_python(tmp_path, monkeypatch):
    """That is not the deadline: the rest of the budget goes to the Python scan instead of an empty partial answer."""
    _repo, ctx = _needles(tmp_path, "f0.txt", "f1.txt")
    monkeypatch.setenv("OUROBOROS_SEARCH_CODE_WALL_SEC", "300")

    def answer(_path):
        raise subprocess.TimeoutExpired("rg", 60)

    _stand_in_rg(monkeypatch, [], answer)
    result = core._code_search(ctx, "needle")
    assert "(2 files searched)" in result and "f1.txt:1: needle" in result and "time budget" not in result, result


def test_a_file_gone_before_rg_reads_it_costs_no_match_and_is_not_named(tmp_path, monkeypatch):
    """Real ripgrep exits 2 for one unreadable file: the others' matches stay and the gap is said, without its path."""
    if not rg._rg_binary():
        pytest.skip("ripgrep is not installed")
    _repo, ctx = _needles(tmp_path, "gone.txt", "kept.txt")
    real_facts = core._search_file_facts

    def admit_then_lose(path, **kwargs):
        facts = real_facts(path, **kwargs)
        if path.name == "gone.txt":
            path.unlink(missing_ok=True)
        return facts

    monkeypatch.setattr(core, "_search_file_facts", admit_then_lose)
    result = core._code_search(ctx, "needle")
    assert "(ripgrep)" in result and "kept.txt:1: needle" in result, result
    assert "could not read every selected file (exit code 2)" in result, result
    assert "gone.txt" not in result and str(tmp_path) not in result, result


def test_a_regex_only_python_knows_is_still_answered_by_python(tmp_path):
    """Real ripgrep refuses look-around before it holds a match: the whole search is repeated in Python."""
    if not rg._rg_binary():
        pytest.skip("ripgrep is not installed")
    _repo, ctx = _needles(tmp_path, "a.txt")
    result = core._code_search(ctx, "need(?=le)", regex=True)
    assert "a.txt:1: needle" in result and "(1 files searched)" in result, result
