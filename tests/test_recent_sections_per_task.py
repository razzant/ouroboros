"""Recent-activity sections are each task's OWN newest rows (razzant/ouroboros#131).

Two-sided pins: the interleaved case that the global-tail-then-filter reader
lost, the quiet single-task case that must render exactly as before, the
refusals the tools quota must keep, and the coverage line the
header must carry (BIBLE P1: a bounded window is disclosed, never silent).
"""

from __future__ import annotations

import json
import pathlib

from ouroboros.context import build_recent_sections
from ouroboros.memory import Memory
from tests._dialogue import import_all


def _write(path: pathlib.Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _interleaved(root: pathlib.Path) -> None:
    """Task A's rows sit BEFORE a burst of 250 rows from a busy neighbour."""
    tools = [{"ts": f"2026-09-21T20:00:{i % 60:02d}", "task_id": "task-a", "tool": "read_file",
              "args": {"path": f"a-{i}.py"}, "result_preview": "ok"} for i in range(30)]
    tools += [{"ts": "2026-09-21T21:00:00", "task_id": "task-b", "tool": "run_command",
               "args": {"cmd": f"b-{i}"}, "result_preview": "ok"} for i in range(250)]
    progress = [{"ts": "t", "task_id": "task-a", "text": f"a-step-{i}"} for i in range(60)]
    progress += [{"ts": "t", "task_id": "task-b", "text": f"b-step-{i}"} for i in range(250)]
    events = [{"ts": "t", "task_id": "task-a", "type": "llm_round"} for _ in range(40)]
    events += [{"ts": "t", "task_id": "task-b", "type": "tool_error", "error": "boom"} for _ in range(250)]
    _write(root / "logs" / "tools.jsonl", tools)
    _write(root / "logs" / "progress.jsonl", progress)
    _write(root / "logs" / "events.jsonl", events)


def _section(sections, header):
    return next(s for s in sections if s.startswith(header))


def test_task_sees_its_own_newest_rows_behind_a_busy_neighbour(tmp_path):
    _interleaved(tmp_path)
    sections = build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a")
    tools = _section(sections, "## Recent tools")
    assert "a-29.py" in tools and "a-20.py" in tools and "b-" not in tools
    progress = _section(sections, "## Recent progress")
    assert "a-step-59" in progress and "a-step-10" in progress and "b-step" not in progress
    events = _section(sections, "## Recent events")
    assert "llm_round: 40" in events and "tool_error" not in events


def test_single_task_log_renders_exactly_as_before(tmp_path):
    rows = [{"ts": "t", "task_id": "task-a", "tool": "shell", "args": {"cmd": f"c{i}"},
             "result_preview": "ok"} for i in range(5)]
    _write(tmp_path / "logs" / "tools.jsonl", rows)
    memory = Memory(drive_root=tmp_path)
    tools = _section(build_recent_sections(memory, env=None, task_id="task-a"), "## Recent tools")
    assert tools.split("\n\n", 1)[1] == memory.summarize_tools(rows)
    assert "task task-a: all 5 matching calls; window: whole live file of logs/tools.jsonl" in tools.splitlines()[0]


def test_no_task_id_keeps_the_global_tail(tmp_path):
    rows = [{"ts": "t", "task_id": f"task-{i % 3}", "text": f"row-{i}"} for i in range(30)]
    _write(tmp_path / "logs" / "progress.jsonl", rows)
    progress = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None), "## Recent progress")
    assert "row-29" in progress and "row-0" in progress
    assert "all tasks: all 30 matching rows" in progress.splitlines()[0]


def _settled(tool, preview, *, status="ok", code="OK", is_error=False, **args):
    """A settlement row as ``loop_tool_execution`` records it: the outcome is typed beside the preview."""
    return {"ts": "t", "type": "tool_call", "task_id": "task-a", "tool": tool, "args": args, "result_preview": preview,
            "is_error": is_error, "status": status, "tool_result_code": code}


def test_an_outcome_is_the_calls_own_record_never_a_word_in_what_it_read(tmp_path):
    """Reading, searching or printing a text that names a refusal is a good read. A commit that was not made, whichever
    check stopped it, and a refused review keep their outcome and their words from positions eleven to twenty; earlier
    good calls, ordinary failures and a failed look into Git stay out."""
    quoted = "docs: `REVIEW_BLOCKED`, TESTS_FAILED, REVIEW_MAX_ITERATIONS and COMMIT_BLOCKED are refusals"
    refusal, told = "⚠️ REVIEW_BLOCKED: Only 1 of 3\n  reviewers answered.", "⚠️ REVIEW_BLOCKED: Only 1 of 3 reviewers answered."
    rows = [_settled("commit_reviewed", refusal, status="review_blocked", code="REVIEW_BLOCKED", commit_message="First\n\nWhy."),
            _settled("read_file", quoted, path="early.md"),
            _settled("run_command", "exit 1", status="non_zero_exit", code="NON_ZERO_EXIT", is_error=True, cmd="make"),
            _settled("vcs_read", "⚠️ GIT_ERROR: unknown revision", status="git_error", code="GIT_ERROR"),
            _settled("commit_reviewed", "⚠️ TESTS_PREFLIGHT_BLOCKED: two tests fail", status="blocked", code="LEGACY_BLOCKED",
                     is_error=True, commit_message="Red"),
            _settled("review_change", refusal, status="review_blocked", code="REVIEW_BLOCKED"),
            _settled("commit_reviewed", refusal, status="review_blocked", code="REVIEW_BLOCKED", commit_message="Again")]
    rows += [_settled("read_file", quoted, path=f"f{i}.md") for i in range(5)]
    rows += [_settled("search_code", quoted, query=f"q{i}") for i in range(6)]
    _write(tmp_path / "logs" / "tools.jsonl", rows)
    tools = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a"), "## Recent tools")
    header, lines = tools.splitlines()[0], tools.split("\n\n", 1)[1].splitlines()
    assert "(10 rendered; of the 8 before them only: a commit call that did not end well, a refused review, a commit kept with a test warning)" in header
    assert lines == ["review_blocked commit_reviewed commit_message=First Why.",  # one line a call, whatever it said
                     "· commit_reviewed commit_message=Red: ⚠️ TESTS_PREFLIGHT_BLOCKED: two tests fail",
                     "review_blocked review_change",  # the same words once, on the newest call that has them
                     f"review_blocked commit_reviewed commit_message=Again: {told}",
                     *(f"✓ read_file path=f{i}.md" for i in range(1, 5)), *(f"✓ search_code query=q{i}" for i in range(6))]


def test_a_kept_commit_reports_failed_or_interrupted_tests_wherever_it_stands(tmp_path):
    """A kept commit's test warning survives the ten-call cutoff, even when the preview ends before the warning."""
    kept = {**_settled("commit_reviewed", "OK: committed\n\n⚠️ TESTS_FAILED (commit preserved): test_bar", commit_message="Kept"),
            "tool_result_meta": {"post_commit_tests": "failed"}}
    stopped = {**_settled("commit_reviewed", "OK: committed"), "tool_result_meta": {"post_commit_tests": "memory_stop"}}
    rows = [kept, stopped, *(_settled("read_file", "ok", path=f"f{i}") for i in range(9)), kept, _settled("read_file", "ok", path="last")]
    _write(tmp_path / "logs" / "tools.jsonl", rows)
    tools = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a"), "## Recent tools")
    lines = tools.split("\n\n", 1)[1].splitlines()
    said = "✓ commit_reviewed commit_message=Kept (commit kept, its tests failed)"
    assert lines == [said, "✓ commit_reviewed (commit kept, tests interrupted by low memory): OK: committed",
                     *(f"✓ read_file path=f{i}" for i in range(1, 9)),
                     said + ": OK: committed ⚠️ TESTS_FAILED (commit preserved): test_bar", "✓ read_file path=last"]


def test_an_untyped_row_of_an_older_log_keeps_its_own_reading(tmp_path):
    """A row written before outcomes were typed has only its text: the ⚠️ it opens with says it failed, and a refusal
    word further in says nothing."""
    legacy = {"ts": "t", "task_id": "task-a", "args": {}}
    rows = [{**legacy, "tool": "commit_reviewed", "result_preview": "⚠️ REVIEW_BLOCKED: tests red"}]
    rows += [{**legacy, "tool": "read_file", "result_preview": "see REVIEW_BLOCKED"} for _ in range(9)]
    _write(tmp_path / "logs" / "tools.jsonl", rows)
    tools = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a"), "## Recent tools")
    assert tools.split("\n\n", 1)[1].splitlines() == [
        "· commit_reviewed: ⚠️ REVIEW_BLOCKED: tests red", *["✓ read_file"] * 9]


def test_coverage_line_discloses_bounded_archives_and_gaps(tmp_path):
    logs = tmp_path / "logs"
    archive = tmp_path / "archive"
    for i in range(5):
        _write(archive / f"tools_2026090{i}T000000.jsonl",
               [{"ts": "t", "task_id": "task-a", "tool": "t", "args": {}, "result_preview": "ok"}])
    _write(logs / "tools.jsonl", [{"ts": "t", "task_id": "task-a", "tool": "live", "args": {}, "result_preview": "ok"}])
    rows, coverage = Memory(drive_root=tmp_path).read_task_recent("tools.jsonl", "task-a", 20)
    assert len(rows) == 4 and coverage["archives"] == 3 and coverage["archives_available"] == 5
    assert coverage["archives_bounded"] and not coverage["quota_met"]
    header = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a"),
                      "## Recent tools").splitlines()[0]
    assert "3 of 5 newest archives" in header and "older archives not opened" in header
    assert "of logs/tools.jsonl" in header


def test_unreadable_archive_directory_is_a_disclosed_gap(tmp_path, monkeypatch):
    """Portable stand-in for an EACCES archive directory (chmod is not a Windows fact)."""
    import os as _os

    _write(tmp_path / "logs" / "tools.jsonl", [{"ts": "t", "task_id": "task-a", "tool": "live", "args": {}, "result_preview": "ok"}])
    (tmp_path / "archive").mkdir()
    real_scandir = _os.scandir

    def denied(path, *args, **kwargs):
        if str(path).endswith("archive"):
            raise PermissionError(13, "denied", str(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(_os, "scandir", denied)
    rows, coverage = Memory(drive_root=tmp_path).read_task_recent("tools.jsonl", "task-a", 20)
    assert [r["tool"] for r in rows] == ["live"] and coverage["gaps"] == ["unreadable_source"]


def test_coverage_line_never_says_all_under_a_bounded_window(tmp_path):
    from ouroboros.jsonl_tail import coverage_line

    padded = [{"ts": "t", "task_id": "task-b", "text": "x" * 4000} for _ in range(400)]  # > 512 KB
    padded += [{"ts": "t", "task_id": "task-a", "text": f"a-{i}"} for i in range(51)]
    _write(tmp_path / "logs" / "progress.jsonl", padded)
    import_all(tmp_path)
    rows, coverage = Memory(drive_root=tmp_path).read_task_recent("progress.jsonl", "task-a", 50)
    assert len(rows) == 50 and coverage["older_available"]
    line = coverage_line(coverage)
    assert "all " not in line and "newest 50 matching rows in the window" in line
    assert "SQL coordinates" in line and "of state/dialog.sqlite (progress)" in line
    assert "older matching rows available" in line
    assert coverage_line({"task_id": "t", "shown": 0, "matched": 0, "gaps": ["read_failed"]}).endswith(
        "window: unread; gaps: read_failed")


def test_dialogue_reader_never_reopens_imported_files_for_a_task_tail(tmp_path, monkeypatch):
    from ouroboros import jsonl_tail

    rows = [{"ts": "t", "task_id": "task-a", "text": "x" * 2000} for _ in range(1500)]  # ~3 MB
    _write(tmp_path / "logs" / "progress.jsonl", rows)
    import_all(tmp_path)
    windows = []
    original = jsonl_tail.iter_jsonl_objects

    def spy(path, *args, **kwargs):
        windows.append(kwargs.get("tail_bytes"))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(jsonl_tail, "iter_jsonl_objects", spy)
    shown, coverage = Memory(drive_root=tmp_path).read_task_recent("progress.jsonl", "task-a", 50)
    assert len(shown) == 50 and windows == []
    assert coverage["older_available"] and coverage["live_window"] < coverage["live_size"]


def test_invalid_import_never_claims_all_matching_rows(tmp_path):
    from ouroboros import dialogue_store
    from ouroboros.jsonl_tail import coverage_line

    before, after = ({"task_id": "task-a", "text": "readable before the break"},
                     {"task_id": "task-a", "text": "readable after the break"})
    _write(tmp_path / "logs/progress.jsonl", [before])
    with (tmp_path / "logs/progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("{invalid\n" + json.dumps(after) + "\n")
    import_all(tmp_path)
    rows, coverage = Memory(drive_root=tmp_path).read_task_recent("progress.jsonl", "task-a", 50)
    # #4012: every readable row keeps its data and gains the store's own name for it (``dialogue_store.Row.history_id``,
    # "<stream>:<seq>", the line's own coordinate); the broken line between them keeps its own, so the second row's
    # coordinate is not the first's successor, and the invalid interval stays a gap the window still names while it
    # holds exactly the two readable rows, in their own order and words.
    stored = {entry.row["text"]: entry for entry in
              dialogue_store.probe_rows(tmp_path, "progress", [("task_id", "task-a")], limit=5)}
    assert rows == [{**before, "history_id": stored[before["text"]].history_id},
                    {**after, "history_id": stored[after["text"]].history_id}], "both genuine pairs, in order"
    first, second = stored[before["text"]].seq, stored[after["text"]].seq
    assert first == 0 and first < second
    assert dialogue_store.range_coverage(tmp_path, "progress", lower=first, upper=second)["gaps"] >= 1, (
        "the broken line's interval stays between the two readable coordinates"
    )
    assert coverage["shown"] == coverage["matched"] == 2 and coverage["gaps"] == ["recorded invalid intervals"]
    assert "recorded invalid intervals" in coverage_line(coverage)
    assert "all 2 matching rows" not in coverage_line(coverage)
    clean = {**coverage, "gaps": []}
    assert "all 2 matching rows" in coverage_line(clean)


def test_malformed_only_log_still_discloses_its_gap(tmp_path):
    (tmp_path / "logs").mkdir(parents=True)
    (tmp_path / "logs" / "tools.jsonl").write_text("{not json}\n", encoding="utf-8")
    sections = build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a")
    tools = _section(sections, "## Recent tools")
    assert "no matching calls" in tools and "gaps: malformed_jsonl" in tools
    # A log with neither rows nor gaps stays silent, as before.
    (tmp_path / "logs" / "tools.jsonl").write_text("", encoding="utf-8")
    assert not [s for s in build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a")
                if s.startswith("## Recent tools")]


def test_the_boot_row_is_the_runtime_vitals_not_a_supervisor_section(tmp_path):
    """The ``## Supervisor`` section (one boot line behind a 200-row read) is gone; the same row
    reaches the mind inside the Runtime section's ``vitals`` (``context_runtime_facts.vitals_fact``)."""
    from ouroboros.context_runtime_facts import vitals_fact

    _write(tmp_path / "logs" / "supervisor.jsonl", [{"ts": "2026-09-22T00:00:00Z", "type": "boot", "branch": "ouroboros", "sha": "abcdef123456"}])
    assert not [s for s in build_recent_sections(Memory(drive_root=tmp_path), env=None) if s.startswith("## Supervisor")]
    assert vitals_fact(tmp_path, observed_at="2026-09-23T10:00:00+00:00")["boot"] == "09-22 00:00 ouroboros@abcdef123456"
    assert vitals_fact(tmp_path, observed_at="2026-09-22T10:00:00+00:00")["boot"] == "00:00 ouroboros@abcdef123456"


def test_bounded_window_with_no_matching_rows_is_still_disclosed(tmp_path):
    """The task's only row sits in the fourth-oldest archive: the window is empty
    AND incomplete, and the section must say so (scope finding, 2026-09-22)."""
    archive = tmp_path / "archive"
    _write(archive / "tools_20260901T000000.jsonl",
           [{"ts": "t", "task_id": "task-a", "tool": "old", "args": {}, "result_preview": "ok"}])
    for i in range(2, 5):
        _write(archive / f"tools_2026090{i}T000000.jsonl",
               [{"ts": "t", "task_id": "task-b", "tool": "b", "args": {}, "result_preview": "ok"}])
    _write(tmp_path / "logs" / "tools.jsonl", [{"ts": "t", "task_id": "task-b", "tool": "live", "args": {}, "result_preview": "ok"}])
    tools = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a"), "## Recent tools")
    header = tools.splitlines()[0]
    assert "no matching calls" in header and "older archives not opened" in header and "3 of 4 newest archives" in header
    assert tools.strip() == header  # nothing rendered below the disclosure


def test_tools_header_says_how_many_rows_are_rendered(tmp_path):
    rows = [{"ts": "t", "task_id": "task-a", "tool": "shell", "args": {"cmd": f"c{i}"}, "result_preview": "ok"}
            for i in range(30)]
    _write(tmp_path / "logs" / "tools.jsonl", rows)
    tools = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a"), "## Recent tools")
    assert "newest 20 of 30 matching calls in the window (10 rendered; of the 10 before them only: a commit call that did not end well, a refused review, a commit kept with a test warning)" in tools.splitlines()[0]
    assert tools.count("shell cmd=") == 10


def test_unreadable_live_file_is_disclosed_as_unread(tmp_path, monkeypatch):
    """A live log that cannot be read is never called "whole live file" (BIBLE P1)."""
    _write(tmp_path / "logs" / "tools.jsonl",
           [{"ts": "t", "task_id": "task-a", "tool": "shell", "args": {}, "result_preview": "ok"}])
    real_stat = pathlib.Path.stat

    def denied(self, *args, **kwargs):
        if self.name == "tools.jsonl":
            raise PermissionError(13, "simulated EACCES", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "stat", denied)
    header = _section(build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a"),
                      "## Recent tools").splitlines()[0]
    assert "window: unread of logs/tools.jsonl" in header and "unreadable_source" in header
    assert "whole live file" not in header and "no matching calls" in header
    monkeypatch.setattr(pathlib.Path, "stat", real_stat)
    # A log that was never written is an empty window, not a gap: no section at all.
    (tmp_path / "logs" / "tools.jsonl").unlink()
    sections = build_recent_sections(Memory(drive_root=tmp_path), env=None, task_id="task-a")
    assert not any(s.startswith("## Recent tools") for s in sections)


def test_no_task_headers_do_not_overclaim_what_was_scanned(tmp_path):
    """Without a task id the global 200-row tail is kept; progress renders 50 of it and
    tools renders 10 and looks at only the 10 before them, and the headers say exactly that."""
    _write(tmp_path / "logs" / "progress.jsonl", [{"ts": "t", "task_id": "t", "text": f"p{i}"} for i in range(260)])
    _write(tmp_path / "logs" / "tools.jsonl",
           [{"ts": "t", "task_id": "t", "tool": "shell", "args": {"cmd": f"c{i}"}, "result_preview": "ok"} for i in range(260)])
    sections = build_recent_sections(Memory(drive_root=tmp_path), env=None)
    progress = _section(sections, "## Recent progress").splitlines()[0]
    assert "(newest 50 rendered of 200 loaded)" in progress and "before them" not in progress
    tools = _section(sections, "## Recent tools").splitlines()[0]
    assert "(10 rendered; of the 10 before them only: a commit call that did not end well, a refused review, a commit kept with a test warning)" in tools and "190 before" not in tools


def _repo_and_drive(tmp_path):
    repo_dir = tmp_path / "repo"
    drive_root = tmp_path / "drive"
    (repo_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (repo_dir / "docs").mkdir(parents=True, exist_ok=True)
    (drive_root / "memory" / "knowledge").mkdir(parents=True, exist_ok=True)
    (drive_root / "logs").mkdir(parents=True, exist_ok=True)
    (drive_root / "state").mkdir(parents=True, exist_ok=True)
    (repo_dir / "prompts" / "SYSTEM.md").write_text("System prompt", encoding="utf-8")
    (repo_dir / "BIBLE.md").write_text("Bible", encoding="utf-8")
    (repo_dir / "VERSION").write_text("1.2.3", encoding="utf-8")
    (repo_dir / "pyproject.toml").write_text('version = "1.2.3"', encoding="utf-8")
    (repo_dir / "README.md").write_text("README", encoding="utf-8")
    (repo_dir / "docs" / "ARCHITECTURE.md").write_text("# Ouroboros v1.2.3", encoding="utf-8")
    (repo_dir / "docs" / "DEVELOPMENT.md").write_text(
        "### File Size Budgets\n| Path | Budget chars |\n|------|--------------|\n| memory/identity.md | 1000 |\n",
        encoding="utf-8",
    )
    (drive_root / "state" / "state.json").write_text('{"spent_usd": 0, "budget_drift_alert": false}', encoding="utf-8")
    (drive_root / "memory" / "identity.md").write_text("x" * 950, encoding="utf-8")
    (drive_root / "memory" / "scratchpad.md").write_text("scratchpad", encoding="utf-8")
    for name in ("chat", "supervisor", "task_reflections"):
        (drive_root / "logs" / f"{name}.jsonl").write_text("", encoding="utf-8")

    class FakeEnv:
        def drive_path(self, p):
            return drive_root / p

        def repo_path(self, p):
            return repo_dir / p

        @property
        def repo_dir(self):
            return repo_dir

        @property
        def drive_root(self):
            return drive_root

    return repo_dir, drive_root, FakeEnv()


def test_child_reads_its_own_drive_beside_working_sources(tmp_path):
    """A subagent gets its process memory from its execution drive (owner decision 2026-09-22)."""
    from ouroboros.context import build_llm_messages

    repo_dir, canonical, env = _repo_and_drive(tmp_path)
    child_drive = tmp_path / "child"
    (child_drive / "logs").mkdir(parents=True)
    # Canonical logs: the parent's traffic plus the child's mirrored tool rows and its progress.
    _write(canonical / "logs" / "tools.jsonl",
           [{"ts": "t", "task_id": "parent", "tool": "parent_tool", "args": {}, "result_preview": "ok"}] * 5
           + [{"ts": "t", "task_id": "child", "tool": "mirrored", "args": {}, "result_preview": "ok"}])
    _write(canonical / "logs" / "events.jsonl",
           [{"ts": "t", "task_id": "child", "type": "delegate_supervision_wait_renewed"}] * 3)
    _write(canonical / "logs" / "progress.jsonl",
           [{"ts": "t", "task_id": "parent", "text": "parent-step"}, {"ts": "t", "task_id": "child", "text": "child-step"}])
    # The child's own drive: exactly its worker rows.
    _write(child_drive / "logs" / "tools.jsonl",
           [{"ts": "t", "task_id": "child", "tool": "own_tool", "args": {"path": "x.py"}, "result_preview": "ok"}])
    _write(child_drive / "logs" / "events.jsonl", [{"ts": "t", "task_id": "child", "type": "llm_round"}] * 4)

    messages, _cap = build_llm_messages(
        env=env, memory=Memory(drive_root=child_drive, repo_dir=repo_dir),
        task={"id": "child", "type": "task", "text": "work", "delegation_role": "subagent",
              "parent_task_id": "parent", "root_task_id": "parent", "budget_drive_root": str(canonical)},
    )
    dynamic = messages[0]["content"][-1]["text"]
    assert "## Working sources" in dynamic and "your own recent process" in dynamic
    tools = dynamic[dynamic.index("## Recent tools"):].split("\n## ", 1)[0]
    assert "own_tool" in tools and "parent_tool" not in tools and "mirrored" not in tools
    assert "of task drive logs/tools.jsonl" in tools.splitlines()[0]
    events = dynamic[dynamic.index("## Recent events"):].split("\n## ", 1)[0]
    assert "llm_round: 4" in events and "delegate_supervision" not in events
    assert "host-side rows such as waits stay in the canonical log" in events.splitlines()[0]
    progress = dynamic[dynamic.index("## Recent progress"):].split("\n## ", 1)[0]
    assert "child-step" in progress and "parent-step" not in progress
    assert "of canonical state/dialog.sqlite (progress)" in progress.splitlines()[0]
    # The Working sources block precedes the child's own windows.
    assert dynamic.index("## Working sources") < dynamic.index("## Recent progress")


def test_child_without_its_own_drive_reads_the_canonical_filtered_windows(tmp_path):
    from ouroboros.context import build_llm_messages

    repo_dir, canonical, env = _repo_and_drive(tmp_path)
    _write(canonical / "logs" / "tools.jsonl",
           [{"ts": "t", "task_id": "parent", "tool": "parent_tool", "args": {}, "result_preview": "ok"}] * 5
           + [{"ts": "t", "task_id": "child", "tool": "shared_drive_tool", "args": {}, "result_preview": "ok"}])
    for name in ("events", "progress"):
        (canonical / "logs" / f"{name}.jsonl").write_text("", encoding="utf-8")
    messages, _cap = build_llm_messages(
        env=env, memory=Memory(drive_root=canonical, repo_dir=repo_dir),
        task={"id": "child", "type": "task", "text": "work", "delegation_role": "subagent",
              "parent_task_id": "parent", "root_task_id": "parent"},
    )
    dynamic = messages[0]["content"][-1]["text"]
    tools = dynamic[dynamic.index("## Recent tools"):].split("\n## ", 1)[0]
    assert "shared_drive_tool" in tools and "parent_tool" not in tools
    assert "of logs/tools.jsonl" in tools.splitlines()[0] and "task drive" not in tools.splitlines()[0]
