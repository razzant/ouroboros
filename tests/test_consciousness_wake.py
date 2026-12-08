"""The wake-up message, its physical-window observation and envelope (Background Consciousness),
and the server's projection of the alarm clock's snapshot into one honest status line."""

from __future__ import annotations

import hashlib
import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import consciousness_wake as wake, dialogue_store as ds
from tests._bindings import load_bindings, save_bindings
from tests._dialogue import import_all
from tests._store_shared import read_result, result_exists, seed_result
from tests._wake_summary_shared import seed_wake
from tests import test_consciousness as clock_tests

REPO = pathlib.Path(__file__).resolve().parents[1]
T0 = 1_800_000_000.0
clock = clock_tests.clock


@pytest.mark.parametrize("summary", ["Проверил состояние системы.", "Проверил состояние системы. Нашёл 42 строки. Дальше шаг владельца.", ""])
@pytest.mark.parametrize("callback", ["own_clock", "focus", "other-task"])
@pytest.mark.parametrize("title", ["", "Authored title. Keep its detail."])
def test_finished_wake_publishes_its_own_title_once(clock, monkeypatch, summary, callback, title):
    from supervisor import worker_chat_lane

    row = seed_wake(clock.root, title=title, **({"wake_summary": summary, "suggested_name": title or summary} if summary else {}))
    task_id = row["task_id"]
    clock.clock._own_wake = {"task_id": task_id, "wake_cause": "own_clock", "initiator": "consciousness"}
    frames = []
    monkeypatch.setattr(worker_chat_lane, "_broadcast_task_named", frames.append)
    for _ in range(2):
        clock.clock._wake_finished("other" if callback == "other-task" else task_id, True,
            metadata={"wake_cause": callback, "initiator": "consciousness"})
    assert frames == ([{"type": "task_named", "task_id": task_id, "suggested_name": "Проверил состояние системы."}]
                      if summary and callback == "own_clock" and not title else [])


@pytest.mark.parametrize("summary", ["Проверил состояние системы.", "Проверил состояние системы.\n\nНашёл 42 строки. Дальше шаг владельца.", ""])
def test_previous_wake_reads_one_document_and_keeps_the_whole_note(tmp_path, monkeypatch, summary):
    from ouroboros import task_store

    row = seed_wake(tmp_path, **({"wake_summary": summary} if summary else {}))
    row["result"] += "\n\n" + "Своя мысль с {daily_usd}. " * 3000 + "\nLast whole line."
    seed_result(tmp_path, row["task_id"], row)
    reads, original = [], task_store.read_document

    def read(root, task_id):
        reads.append(task_id)
        return original(root, task_id)

    monkeypatch.setattr(task_store, "read_document", read)
    now = wake._parse_iso(row["terminal_time"]["occurred_at"]) + 3600
    previous = wake.previous_wake_text(tmp_path, row["task_id"], now=now)
    assert reads == [row["task_id"]]
    assert previous == (f"{row['task_id']}, Done 1 h 0 min ago; its line: "
        + (f"«{summary}»" if summary else "no line") + f"; its note: «{row['result']}»")
    text = wake.render_wake_message(REPO, drive_root=tmp_path, reason="heartbeat", last_wake_at=now - 3600, now=now,
        level="act", disabled_tools=[], spent_usd=0, daily_usd=20, running=0, max_tasks=2,
        interval=3600, events="nothing new", previous_wake=previous)
    assert f"- previous wake: {previous}\n" in text
    assert row["result"] in text and "{daily_usd}" in text, "authored placeholders are not rendered again"


@pytest.mark.parametrize("status,word", [("completed", "Done"), ("failed", "Failed"),
                                        ("cancelled", "Stopped")])
def test_previous_wake_uses_card_outcome_words_and_never_guesses_completion_time(tmp_path, status, word):
    row = seed_wake(tmp_path, status=status, outcome_axes={}, terminal_time=None)
    previous = wake.previous_wake_text(tmp_path, row["task_id"], now=T0)
    assert previous.startswith(f"{row['task_id']}, {word} at an unknown time; its line: no line;")
    assert previous.endswith(f"its note: «{row['result']}»")


def test_previous_wake_distinguishes_absence_and_unreadability(tmp_path, monkeypatch):
    from ouroboros import task_store
    from ouroboros.store import StoreError

    assert wake.previous_wake_text(tmp_path, "missing", now=T0) == (
        "missing, unreadable; get_task_result(task_id='missing') reads it")
    reads = []

    def broken(root, task_id):
        reads.append(task_id)
        raise StoreError("unreadable task")

    monkeypatch.setattr(task_store, "read_document", broken)
    assert wake.previous_wake_text(tmp_path, "", now=T0) == "none"
    assert reads == []
    assert wake.previous_wake_text(tmp_path, "previous", now=T0) == (
        "previous, unreadable; get_task_result(task_id='previous') reads it")
    assert reads == ["previous"]


@pytest.mark.parametrize("failure", ["read", "projection", "none"])
def test_previous_wake_failure_does_not_block_launch(clock, monkeypatch, caplog, failure):
    from ouroboros import task_store, terminal_time

    row = seed_wake(clock.root, result="The whole previous note.\nLast line.")
    clock.clock._last_wake_task_id = row["task_id"]
    clock.root.joinpath("repo/prompts/CONSCIOUSNESS.md").write_text(
        "- previous wake: {previous_wake}\n", encoding="utf-8")

    def broken(*args, **kwargs):
        raise ValueError("previous wake unavailable")

    if failure == "read":
        monkeypatch.setattr(task_store, "read_document", broken)
    elif failure == "projection":
        monkeypatch.setattr(terminal_time, "terminal_time_fact", broken)
    with caplog.at_level("DEBUG", logger="ouroboros.consciousness_wake"):
        assert clock.clock.tick(clock.clock.next_wake_at) == "launched"
    text = clock.launches[-1]["text"]
    if failure == "none":
        assert row["result"] in text and "unreadable" not in text
    else:
        task_id = row["task_id"]
        assert f"- previous wake: {task_id}, unreadable; get_task_result(task_id='{task_id}') reads it\n" in text
        assert any(row["task_id"] in record.message and record.exc_info for record in caplog.records)


@pytest.mark.parametrize(("failure", "restart"), [("write", False), ("readback", True)])
def test_next_wake_reads_last_admitted_note_even_when_its_input_source_failed(clock, monkeypatch, failure, restart):
    from ouroboros import artifacts, chat_chain, knowledge
    from ouroboros.consciousness import BackgroundConsciousness, OBSERVATION_STATE_KEY, OWN_WAKE_STATE_KEY

    template = REPO.joinpath("prompts/CONSCIOUSNESS.md").read_text(encoding="utf-8")
    clock.root.joinpath("repo/prompts/CONSCIOUSNESS.md").write_text(template, encoding="utf-8")
    assert clock.clock.tick(T0 + clock_tests.FLOOR) == "launched"
    # A's carrier accepted the boundary; it rides A's row to the clock at A's terminal.
    launched_a = clock.launches[-1]["task"]["metadata"]
    accepted_a = launched_a["wake_observation"]["accepted_boundary"]
    assert OBSERVATION_STATE_KEY not in clock.store
    seed_wake(clock.root, task_id="wake0001", result="A's whole note.", wake_summary="A's line.",
              metadata=launched_a)
    clock.finish("wake0001", True)  # the carrier's terminal settles the wake and lays A's boundary
    assert clock.store[OBSERVATION_STATE_KEY] == accepted_a
    target = knowledge.resolve_knowledge_address(clock.root, "between-wakes", "global")
    note = knowledge.write_knowledge_note(target, "Written after the accepted wake.").current
    reader = f"knowledge_read(topic='between-wakes', scope='global', version='{note.revision}')"
    clock.receipt["task_id"] = "wake0002"
    clock.clock._next_wake_at = T0 + 2 * clock_tests.FLOOR
    with monkeypatch.context() as fault:
        if failure == "write":
            def failed_write(*a, **kw):
                raise OSError("input source write failed")
            fault.setattr(chat_chain, "retain_memory_source", failed_write)
        else:
            read = artifacts.read_actor_source_bytes
            fault.setattr(artifacts, "read_actor_source_bytes", lambda root, task, ref:
                          read(root, task, ref) if task == "wake0001" else b"bad readback")
        assert clock.clock.tick(T0 + 2 * clock_tests.FLOOR) == "launched"
    assert reader in clock.launches[-1]["text"]
    assert clock.store[OBSERVATION_STATE_KEY] == accepted_a
    assert clock.store[OWN_WAKE_STATE_KEY]["task_id"] == "wake0002"
    seed_wake(clock.root, task_id="wake0002", status="interrupted", outcome_axes={}, terminal_time=None,
              result="B's whole note.\n\nStill unfinished.", wake_summary="B's line.")
    seed_wake(clock.root, task_id="newer-foreign", result="Never use the newest task's note.")
    clock.finish("wake0002", True)
    assert clock.store[OBSERVATION_STATE_KEY] == accepted_a
    if restart:
        clock.clock = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7,
                                              now=T0 + 2 * clock_tests.FLOOR)
        assert clock.clock._last_wake_task_id == "wake0002"
    clock.receipt["task_id"] = "wake0003"
    now = T0 + 3 * clock_tests.FLOOR
    clock.clock._next_wake_at = now
    expected = wake.previous_wake_text(clock.root, "wake0002", now=now)
    assert "Interrupted" in expected and "B's whole note.\n\nStill unfinished." in expected
    assert clock.clock.tick(now) == "launched"
    launch = clock.launches[-1]
    assert reader in launch["text"]  # failed acceptance did not consume the write, even across restart
    clock.finish("wake0003", True, alarm=clock.clock)
    assert clock.store[OBSERVATION_STATE_KEY]["knowledge"]["global"]["offset"] > 0
    for rendered in (launch["text"], launch["task"]["metadata"]["wake_observation"]["projection_text"]):
        assert f"- previous wake: {expected}\n" in rendered
        assert "A's whole note." not in rendered and "Never use the newest task's note." not in rendered


@pytest.mark.parametrize("has_previous", [True, False])
def test_launch_captures_previous_wake_before_binding_the_new_id(clock, has_previous):
    row = seed_wake(clock.root, wake_summary="Проверил состояние системы.") if has_previous else None
    clock.clock._last_wake_task_id = row["task_id"] if row else ""
    template = REPO.joinpath("prompts/CONSCIOUSNESS.md").read_text(encoding="utf-8")
    clock.root.joinpath("repo/prompts/CONSCIOUSNESS.md").write_text(template, encoding="utf-8")
    now = clock_tests.T0 + clock_tests.FLOOR
    expected = wake.previous_wake_text(clock.root, clock.clock._last_wake_task_id, now=now)
    assert clock.clock.tick(now=now) == "launched"
    launch = clock.launches[-1]
    assert clock.clock._last_wake_task_id == clock.receipt["task_id"]
    assert f"- previous wake: {expected}\n" in launch["text"]
    assert f"- previous wake: {expected}\n" in launch["task"]["metadata"]["wake_observation"]["projection_text"]


_AUTHOR_STOP = {"lifecycle": {"status": "completed"}, "objective": {"status": "fail", "source": "task_completion",
                                                                     "reason": "author_stop"},
                "execution": {"status": "ok", "task_completion": {"action": "stop", "rationale": "It waits on an Allow."}}}


@pytest.mark.parametrize(("summary", "announced", "stopped"), [
    ("Проверил состояние системы: всё спокойно.", True, False), ("", False, False), ("", False, True)])
def test_only_direct_turns_with_a_line_or_an_open_continue_join_the_observation_text(tmp_path, announced, summary,
                                                                                      stopped):
    """A finished turn's exchange is the dialogue itself, so it is counted; an authored line, or an open Continue (a
    stop with work left, which the dialogue does not show), lists it."""
    row = seed_wake(tmp_path, **({"wake_summary": summary} if summary else {}),
                    **({"outcome_axes": _AUTHOR_STOP} if stopped else {}))
    now = wake._parse_iso(row["terminal_time"]["occurred_at"]) + 60
    if announced:
        _chat(tmp_path, _summary(row["task_id"], now - 30))
    observation = wake.observe_wake(tmp_path, boundary=None, since=now - 3600, now=now, reason="heartbeat")
    line = next(line for kind, _, line in observation.events if kind.startswith("direct_turn"))
    assert (line in observation.full_text()) is bool(summary or stopped)
    assert line.endswith(" · Continue open (author_stop)") is stopped
    if summary:
        assert line.endswith(": " + summary)
    else:
        assert row["result"] not in line
    assert row["result"] not in observation.full_text(), "the whole note has its separate previous-wake slot"


@pytest.mark.parametrize("summary", ["Checked the disk: 30 GiB free.", ""])
def test_a_scheduled_runs_sentence_joins_its_terminal_line_and_its_note_stays_out(tmp_path, summary):
    since = T0 - 3600
    seed_result(tmp_path, "sched1", {"task_id": "sched1", "status": "completed", "ts": _iso(since + 5),
        "updated_at": _iso(since + 5), "_schema_version": 1, "description": "Daily check", "metadata": {},
        "result": "Private note.", "wake_silent": True, **({"wake_summary": summary} if summary else {})})
    _chat(tmp_path, _summary("sched1", since + 10))
    observation = _observe(tmp_path)
    line = next(line for kind, _, line in observation.events if kind == "task_terminal" and "sched1" in line)
    assert line.endswith(": Daily check" + (f": {summary}" if summary else ""))
    assert "Private note." not in observation.full_text()


def _iso(ts):
    return wake._iso(ts)


def _result(root, task_id, *, status="completed", ts, cost=1.25, direct=False, quizzes=None, description="",
            project_id=""):
    (root / "task_results").mkdir(exist_ok=True)
    row = {"task_id": task_id, "status": status, "ts": _iso(ts), "updated_at": _iso(ts), "_schema_version": 1,
           "accounted_upper_bound_usd": cost, "description": description or f"do {task_id}",
           "metadata": {}, "_is_direct_chat": direct}
    if project_id:
        row["project_id"] = project_id
    if quizzes:
        row["owner_quiz"] = quizzes
    seed_result(root, task_id, row)


def test_wake_task_metadata_carries_origin_level_and_tree_cap(monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_AUTONOMY", "act")
    meta = wake.wake_task_metadata("observe", "heartbeat", root_cost_ceiling_usd=3.5)
    assert meta["initiator"] == "consciousness" and meta["usage_category"] == "consciousness"
    assert meta["consciousness_autonomy"] == "observe" and meta["runtime_mode_cap"] == "light"
    assert meta["model_role"] == "consciousness" and meta["wake_reason"] == "heartbeat"
    # P3e: the cap the wake's own root scope binds, never the non-root member ceiling.
    assert "start_task" in meta["disabled_tools"] and meta["root_cost_ceiling_usd"] == 3.5
    assert "root_limit_usd" not in meta
    full = wake.wake_task_metadata("full", "event:x")
    assert full["disabled_tools"] == [] and full["runtime_mode_cap"] == "" and "root_cost_ceiling_usd" not in full
    # A non-positive cap is not stamped: it would read as "no narrowing" downstream and
    # the alarm never launches on an exhausted allowance anyway.
    assert "root_cost_ceiling_usd" not in wake.wake_task_metadata("act", "heartbeat", root_cost_ceiling_usd=0.0)
    assert wake.wake_task_metadata("bogus", "")["consciousness_autonomy"] == "act"  # falls back to the setting
    # Which limit set the ceiling is observed beside it, only beside a stamped ceiling and only in its own words.
    for source in ("allowance", "per_task_cap", "both"):
        stamped = wake.wake_task_metadata("act", "heartbeat", root_cost_ceiling_usd=2.99, root_cost_ceiling_source=source)
        assert stamped["root_cost_ceiling_source"] == source and stamped["root_cost_ceiling_usd"] == 2.99
    assert "root_cost_ceiling_source" not in meta  # no source given: none is guessed
    assert "root_cost_ceiling_source" not in wake.wake_task_metadata(
        "act", "heartbeat", root_cost_ceiling_usd=0.0, root_cost_ceiling_source="allowance")
    assert "root_cost_ceiling_source" not in wake.wake_task_metadata(
        "act", "heartbeat", root_cost_ceiling_usd=1.0, root_cost_ceiling_source="guess")


def _chat(root, *rows, archive: str = ""):
    """Append rows to the live chat log, or write them as one rotated archive segment."""
    path = root / ("archive" if archive else "logs") / (f"chat_{archive}.jsonl" if archive else "chat.jsonl")
    if ds.present(root):
        for row in rows:
            ds.append(root, "chat", row)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def _owner(text, ts, *, chat_id=1, cmid="m"):
    return {"ts": _iso(ts), "direction": "in", "chat_id": chat_id, "user_id": 1, "text": text,
            "source": "web", "client_message_id": cmid, "ingress_accepted": True}


def _summary(task_id, ts, *, status="completed", **extra):
    return {"ts": _iso(ts), "direction": "system", "type": "task_summary", "task_id": task_id,
            "status": status, "chat_id": 1, "text": f"{task_id} {status}", **extra}


def _observe(root, *, boundary=None, since=T0 - 3600, reason="heartbeat"):
    return wake.observe_wake(root, boundary=boundary, since=since, now=T0, reason=reason)


def _lines(observation):
    """The listed events (own direct turns are counted, not listed)."""
    return [line for kind, _offset, line in observation.events if kind != "direct_turn"]


def test_knowledge_changes_list_each_page_with_all_other_foci_and_the_latest_reader(tmp_path, monkeypatch):
    from ouroboros import knowledge, knowledge_versions
    from ouroboros.tools.knowledge import _knowledge_read
    from ouroboros.tools.registry import ToolContext
    from tests._knowledge_history_shared import printed_call

    old = knowledge.resolve_knowledge_address(tmp_path, "earlier", "global")
    assert knowledge.write_knowledge_note(old, "Before the baseline.").ok
    first = _observe(tmp_path)
    assert first.events == () and "knowledge" not in first.full_text()
    accepted, _task = _bind(tmp_path, first, "wake-base")
    expected = {}
    for scope in ("global", "project:fixture-shelf"):
        target = knowledge.resolve_knowledge_address(tmp_path, "notes/river", scope)
        expected[scope] = []
        revision = None
        for index, role in enumerate(["root", "presence", "main", "child", "nanny", "consciousness", "unknown"] * 3):
            text = f"{scope}: {role} wrote revision {index}.\n"
            monkeypatch.setattr(knowledge, "utc_now_iso", lambda: _iso(T0 + index))
            focus = {"role": role, "task_id": f"writer-{role}", "room_id": "fixture-room"}
            result = knowledge.write_knowledge_note(target, text, expected_revision=revision,
                focus=focus if role != "unknown" else None)
            assert result.ok, result.reason
            revision = result.current.revision
            if role != "consciousness":
                expected[scope].append((text, revision))
        # The index's own retained source is not a note version, even without a publication stamp.
        with knowledge_versions.journal_path(target).open("a", encoding="utf-8") as journal:
            journal.write(json.dumps({"type": "knowledge_index_source", "old_content": "index"}) + "\n")
    observation = _observe(tmp_path, boundary=accepted)
    assert observation.counts().get("knowledge_change") == len(expected)
    assert f"{len(expected)} changed knowledge pages" in observation.full_text()
    assert observation.full_text().count("Knowledge changed by other foci after the accepted journal positions:") == 1
    assert "Recorded in task results" not in observation.full_text()
    ctx = ToolContext(repo_dir=REPO, drive_root=tmp_path, task_id="reader")
    for (kind, offset, line), (scope, writes) in zip(observation.events, expected.items()):
        assert kind == "knowledge_change" and offset is None
        writers = ", ".join(f"{role} task_id=writer-{role} room_id=fixture-room"
                            for role in ("root", "presence", "main", "child", "nanny")) + ", unknown"
        assert line.startswith(f"- knowledge {scope}/notes/river: 18 writes; by {writers}; ")
        assert f"first {_iso(T0)}; last {_iso(T0 + 20)}; " in line
        text, revision = writes[-1]
        tool, arguments = printed_call(line.split("; ")[-1])
        assert tool == "knowledge_read" and arguments == {"topic": "notes/river", "scope": scope, "version": revision}
        assert _knowledge_read(ctx, **arguments).endswith(text)
        for text, revision in writes:  # every earlier version stays readable at its own address
            assert _knowledge_read(ctx, topic="notes/river", scope=scope, version=revision).endswith(text)
    assert _observe(tmp_path, boundary=accepted).events == observation.events  # not accepted: delivered again
    committed, _task = _bind(tmp_path, observation, "wake-next")
    assert _observe(tmp_path, boundary=committed).events == ()


def test_empty_knowledge_baseline_keeps_the_wake_text_and_observes_the_first_later_write(tmp_path):
    from ouroboros import knowledge

    first = _observe(tmp_path)
    unchanged_text = "\n- wake cause: the scheduled wake time; events never move it, they are listed as observed"
    assert first.full_text() == unchanged_text
    assert _observe(tmp_path, boundary=first.boundary).full_text() == unchanged_text
    assert "then memory changes; then outstanding cards)" in first.overview_text({})
    assert "knowledge" not in first.overview_text({})
    assert not (tmp_path / "memory").exists()
    target = knowledge.resolve_knowledge_address(tmp_path, "first-note", "global")
    note = knowledge.write_knowledge_note(target, "The first knowledge write.").current
    later = _observe(tmp_path, boundary=first.boundary)
    assert later.counts().get("knowledge_change") == 1 and "1 changed knowledge page;" in later.full_text()
    assert f"version='{note.revision}'" in later.full_text()
    assert "then memory and knowledge changes; then outstanding cards)" in later.overview_text({})
    assert _observe(tmp_path, boundary=later.boundary).full_text() == unchanged_text


@pytest.mark.parametrize("scope", ["global", "project:fixture-recovery"])
@pytest.mark.parametrize("damage", [b'{"torn":', b'not JSON\n', b'[]\n', b'\xff\n'])
def test_a_wake_reads_both_sides_of_a_broken_knowledge_row_and_names_it_once(tmp_path, scope, damage):
    from ouroboros import knowledge, knowledge_versions
    from ouroboros.tools.knowledge import _knowledge_read
    from ouroboros.tools.registry import ToolContext
    from tests._knowledge_history_shared import printed_call

    target = knowledge.resolve_knowledge_address(tmp_path, "recovery", scope)
    a = knowledge.write_knowledge_note(target, "# A\n").current
    accepted, _task = _bind(tmp_path, _observe(tmp_path), "wake-before-damage")
    b = knowledge.write_knowledge_note(target, "# B\n", expected_revision=a.revision).current
    journal = knowledge_versions.journal_path(target)
    intact = journal.read_bytes()
    c = knowledge.write_knowledge_note(target, "# C\n", expected_revision=b.revision).current
    journal.write_bytes(intact + damage)
    d = knowledge.write_knowledge_note(target, "# D\n", expected_revision=c.revision).current
    skipped_end = len(intact) + len(damage) + (not damage.endswith(b"\n"))
    raw = journal.read_bytes()
    assert raw[skipped_end - 1:skipped_end] == b"\n"  # the real writer separates a torn record

    observed = _observe(tmp_path, boundary=accepted)
    calls = [printed_call(line.split("; ")[-1])[1] for line in _lines(observed)]
    assert calls == [{"topic": "recovery", "scope": scope, "version": d.revision}]
    assert f"- knowledge {scope}/recovery: 2 writes;" in _lines(observed)[0]
    ctx = ToolContext(repo_dir=REPO, drive_root=tmp_path, task_id="fixture-reader")
    assert _knowledge_read(ctx, **calls[0]).endswith(d.text)
    assert _knowledge_read(ctx, topic="recovery", scope=scope, version=b.revision).endswith(b.text)
    assert len(observed.gaps) == 1
    gap = observed.gaps[0]
    assert str(journal.relative_to(tmp_path)) in gap and f"bytes {len(intact)}..{skipped_end}" in gap
    assert "invalid row skipped" in gap and observed.full_text().count(gap) == 1
    assert observed.boundary["knowledge"][scope]["offset"] == len(raw)
    assert journal.read_bytes() == raw  # reading does not repair or rewrite the journal
    retry = _observe(tmp_path, boundary=accepted)
    assert retry.events == observed.events and retry.gaps == observed.gaps  # unaccepted: still owed
    committed, _task = _bind(tmp_path, observed, "wake-after-damage")
    again = _observe(tmp_path, boundary=committed)
    assert again.events == () and not again.gaps
    e = knowledge.write_knowledge_note(target, "# E\n", expected_revision=d.revision).current
    complete_end = journal.stat().st_size
    with journal.open("ab") as stream:
        stream.write(b'{"unfinished":')
    later = _observe(tmp_path, boundary=committed)
    assert len(later.events) == 1 and e.revision in later.full_text()
    assert len(later.gaps) == 1 and gap not in later.gaps and "incomplete row pending" in later.gaps[0]
    assert later.boundary["knowledge"][scope]["offset"] == complete_end


@pytest.mark.parametrize("fault", ["missing", "shortened", "empty"])
def test_a_lost_knowledge_journal_is_named_once_and_later_writes_are_seen(tmp_path, fault):
    import shutil
    from ouroboros import knowledge, knowledge_versions

    scope = "project:fixture-returning"
    target = knowledge.resolve_knowledge_address(tmp_path, "returning", scope)
    a = knowledge.write_knowledge_note(target, "# Before\n").current
    journal = knowledge_versions.journal_path(target)
    prefix = journal.read_bytes()
    b = knowledge.write_knowledge_note(target, "# Accepted\n", expected_revision=a.revision).current
    healthy = knowledge.resolve_knowledge_address(tmp_path, "healthy", "global")
    first = knowledge.write_knowledge_note(healthy, "# Before\n").current
    accepted, _task = _bind(tmp_path, _observe(tmp_path), "wake-before-loss")
    if fault == "missing":
        shutil.rmtree(target.shelf.parent)
    else:
        journal.write_bytes(prefix if fault == "shortened" else b"")
    changed = knowledge.write_knowledge_note(healthy, "# After\n", expected_revision=first.revision).current

    observed = _observe(tmp_path, boundary=accepted)
    assert len(observed.events) == 1 and changed.revision in observed.full_text()
    assert len(observed.gaps) == 1 and scope in observed.gaps[0]
    assert str(journal.relative_to(tmp_path)) in observed.gaps[0]
    if fault == "missing":
        assert scope not in observed.boundary["knowledge"] and "cursor dropped" in observed.gaps[0]
    else:
        assert observed.boundary["knowledge"][scope]["offset"] == journal.stat().st_size
        assert "shortened" in observed.gaps[0] and "re-baselined" in observed.gaps[0]
    assert scope in accepted["knowledge"]  # observation never mutates its accepted input
    committed, _task = _bind(tmp_path, observed, "wake-after-loss")
    again = _observe(tmp_path, boundary=committed)
    assert again.events == () and not again.gaps
    returned = knowledge.write_knowledge_note(target, "# Returned\n",
        expected_revision=None if fault == "missing" else b.revision).current
    later = _observe(tmp_path, boundary=committed)
    assert len(later.events) == 1 and returned.revision in later.full_text() and not later.gaps


def test_one_unpositionable_knowledge_journal_does_not_block_the_other_baselines(tmp_path):
    from ouroboros import knowledge, knowledge_versions

    scopes = ("global", "project:fixture-idle", "project:fixture-working")
    targets = [knowledge.resolve_knowledge_address(tmp_path, "baseline", scope) for scope in scopes]
    notes = [knowledge.write_knowledge_note(target, f"# Before: {scope}\n").current
             for scope, target in zip(scopes, targets)]
    idle = knowledge_versions.journal_path(targets[1])
    idle.write_bytes(idle.read_bytes()[:-1])
    first = _observe(tmp_path)
    assert first.events == () and len(first.gaps) == 1
    accepted, _task = _bind(tmp_path, first, "wake-partial-baseline")
    assert set(accepted.get("knowledge", {})) == {scopes[0], scopes[2]}
    assert "project:fixture-idle" in first.gaps[0] and "journal skipped" in first.gaps[0]
    for index in (0, 2):
        assert accepted["knowledge"][scopes[index]]["offset"] == knowledge_versions.journal_path(targets[index]).stat().st_size
    changed = [knowledge.write_knowledge_note(targets[index], f"# After: {scopes[index]}\n",
               expected_revision=notes[index].revision).current for index in (0, 2)]
    later = _observe(tmp_path, boundary=accepted)
    assert len(later.events) == 2 and all(note.revision in later.full_text() for note in changed)
    assert all(note.revision not in later.full_text() for note in notes)  # the other shelves did baseline


def test_every_event_of_the_window_is_observed_without_a_count_cut(tmp_path):
    """No ten-line window, no four-card cap, no 512 KB human tail: all of it, in append order."""
    since = T0 - 3600
    for index in range(15):
        _result(tmp_path, f"t{index:02d}", ts=since + index, description=f"work {index}")
    _result(tmp_path, "asker", ts=since - 500, status="running", quizzes={
        f"c{i}": {"state": "open", "asked_at": _iso(since - 1000 + i), "question": f"q{i}?"} for i in range(7)})
    filler = [{"ts": _iso(since + 1), "direction": "out", "chat_id": 1, "text": "x" * 4000} for _ in range(160)]
    _chat(tmp_path, *filler, _owner("first human line", since + 2, cmid="h1"),
          *[_summary(f"t{index:02d}", since + 10 + index) for index in range(15)],
          *filler, _owner("second human line", since + 40, cmid="h2"))
    assert (tmp_path / "logs" / "chat.jsonl").stat().st_size > 1_000_000
    observation = _observe(tmp_path)
    kinds = [kind for kind, _offset, _line in observation.events]
    assert kinds == ["owner_message"] + ["task_terminal"] * 15 + ["owner_message"]
    lines = _lines(observation)
    assert lines[0].startswith('- owner message in Main, ') and lines[0].endswith('] first human line')
    assert [line.split()[2] for line in lines[1:16]] == [f"t{index:02d}" for index in range(15)]
    assert "- task t14 Done, $1.25" in lines[15] and "work 14" in lines[15]
    assert len(observation.outstanding) == 7  # every answerable card, newest first
    assert [line.split()[3] for line in observation.outstanding] == [f"c{i}" for i in reversed(range(7))]
    text = observation.full_text()
    assert ("2 owner messages (counted, not listed: my view holds the words), 15 task terminals, "
            "7 outstanding cards") in text
    assert "first human line" not in text and "- task t14 Done, $1.25" in text  # my human's words are in my view
    assert "(+" not in text and "more; see" not in text


def test_the_boundary_is_the_accepted_position_not_the_alarm_finish(tmp_path):
    """Rows appended during a wake — even with an older stamp — belong to the next wake."""
    since = T0 - 3600
    _chat(tmp_path, _owner("before the first wake", since + 10, cmid="a"))
    first = _observe(tmp_path)
    assert _lines(first) and first.window["basis"] == "time_bootstrap"
    accepted = first.boundary
    # While that wake runs: an owner line, a child's terminal written late with an OLD stamp.
    _chat(tmp_path, _owner("during the wake", T0 - 5, cmid="b"), _summary("late", since - 900))
    second = _observe(tmp_path, boundary=accepted, since=T0)  # the alarm's finish time is irrelevant now
    assert second.window["basis"] == "accepted_boundary" and second.window["lower"] == accepted["upper"]
    lines = _lines(second)
    assert len(lines) == 2 and "during the wake" in lines[0] and "task late completed" in lines[1]
    assert "before the first wake" not in second.full_text()
    # Nothing new since: an empty window, and the same accepted position again.
    third = _observe(tmp_path, boundary=second.boundary, since=T0)
    assert third.events == () and third.full_text() == "\n- wake cause: the scheduled wake time; events never move it, they are listed as observed"
    assert third.boundary["upper"] == second.boundary["upper"]


def test_the_boundary_survives_rotation_and_a_replaced_chain_is_disclosed(tmp_path):
    since = T0 - 3600
    live = _chat(tmp_path, _owner("old line", since + 5, cmid="a"))
    accepted = _observe(tmp_path).boundary
    # Rotation renames the live generation into the archive, byte for byte.
    (tmp_path / "archive").mkdir(exist_ok=True)
    live.rename(tmp_path / "archive" / "chat_20270115T100000.jsonl")
    _chat(tmp_path, _owner("after rotation", T0 - 20, cmid="b"))
    rotated = _observe(tmp_path, boundary=accepted)
    assert rotated.window["basis"] == "accepted_boundary"
    assert [line.rsplit("] ", 1)[-1] for line in _lines(rotated)] == ["after rotation"]
    # A chain whose segment at the boundary no longer starts with the same line is not trusted.
    (tmp_path / "archive" / "chat_20270115T100000.jsonl").write_text(
        json.dumps(_owner("rewritten history", since + 5, cmid="z")) + "\n", encoding="utf-8")
    replaced = _observe(tmp_path, boundary=accepted, since=T0 - 60)
    assert replaced.window["basis"] == "accepted_boundary"
    assert "accepted_boundary_no_longer_matches_chat_chain" not in replaced.gaps
    assert [line.rsplit("] ", 1)[-1] for line in _lines(replaced)] == ["after rotation"]


# --- canonical transitions: task results by identity, whether or not a chat row announced them ---


def _write(root, task_id, **fields):
    """A task result row exactly as stored (``ts`` is the first write; nothing else is inferred)."""
    (root / "task_results").mkdir(exist_ok=True)
    row = read_result(root, task_id) if result_exists(root, task_id) else {
        "task_id": task_id, "_schema_version": 1, "metadata": {}, "description": f"do {task_id}"}
    row.update(fields)
    seed_result(root, task_id, row)
    return row


def _wake(root, boundary, now):
    return wake.observe_wake(root, boundary=boundary, since=T0 - 3600, now=now, reason="heartbeat")


def _promoted_turn(root, task_id, *, placement=True, **fields):
    """My human's Main turn their move took to a project (the move's own binding, ``move_task_to_project``), ended as
    ``fields`` say. ``placement=False``: a turn typed in the project room, bound as its admission binds it
    (``worker_chat_lane``: no placement)."""
    from ouroboros.project_admission import direct_turn_basis
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(root, "fixture-project", name="Fixture project")
    text = "Please take this conversation work into a project."
    ref = {"chat_id": 1, "ts": _iso(T0 - 300), "client_message_id": "origin",
           "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    birth = {"_is_direct_chat": True, "chat_id": project["chat_id"], "ts": _iso(T0 - 300),
             "updated_at": _iso(T0 - 30), "status": "failed", "description": "Fixture report",
             "reason_code": "provider_unavailable", "terminal_origin": "host_notice",
             "_execution_owner": {"kind": "direct", "lane": "project", "executor": "worker"}}
    if placement:
        move_task_to_project(root, task_id, project["id"], origin={"ref": ref, "text": text}, initiated_by="owner",
                             basis=placement_basis(root, task_id, project["id"]), running={}, pending=[])
    else:
        bind_task_to_project(root, task_id, project["id"], project["chat_id"],
                             origin={"ref": {**ref, "chat_id": project["chat_id"]}},
                             admission_basis=direct_turn_basis(root, project["id"]))
    return _write(root, task_id, **{**birth, **fields})


_TYPED_REFUSAL = {"reason_code": "resource_refusal_no_resend", "outcome_axes": {
    "execution": {"status": "infra_failed", "reason_code": "resource_refusal_no_resend"}}}


@pytest.mark.parametrize(("receipt_state", "delivery", "extra", "offer"), [
    ("delivered", "confirmed", {}, "Continue open (provider_unavailable)"),
    ("exhausted", "unconfirmed (automatic attempts given up)", {}, "Continue open (provider_unavailable)"),
    ("owed", "pending", {}, "Continue open (provider_unavailable)"),
    ("wrong-answer", "unknown", _TYPED_REFUSAL, "Continue refused (resource_refusal_continue_unconfirmed)"),
    ("file-only", "unknown", {"continued_by": {"successor_task_id": "fixture-next", "state": "bound"}},
     "Continue admission unconfirmed (successor fixture-next)"),
    ("file-only", "unknown", {"continued_by": {"successor_task_id": "fixture-next", "state": "admitted"}},
     "Continue refused (already_continued; successor fixture-next)"),
])
def test_moved_failed_turn_names_the_answer_receipt_and_continue_separately(tmp_path, receipt_state, delivery, extra, offer):
    """The project room's answer by its own receipt (given-up automatic attempts are no proof it never arrived) and
    the Continue offer exactly as the card offers it (``offer_view``): a bound claim's same retry, an admitted
    successor's refusal named. My human's turn has no place, so no place reply is said."""
    from supervisor.terminal_delivery import delivery_id_for

    tid, answer = "fixturework001", "The selected model answer."
    state = {} if receipt_state == "file-only" else {"terminal_origin": "model_final", "result": answer}
    row = _promoted_turn(tmp_path, tid, **{**state, **extra})
    if state:
        _write(tmp_path, tid, terminal_delivery={"state": "delivered" if receipt_state == "wrong-answer" else receipt_state,
                                                "delivery_id": delivery_id_for(tid, "Earlier answer" if receipt_state == "wrong-answer" else answer),
                                                "chat_id": row["chat_id"]})
    else:  # A file can land via its tool; this is no receipt for a final answer.
        _chat(tmp_path, {"type": "presence_delivery", "direction": "out", "task_id": tid, "chat_id": row["chat_id"],
                         "ts": _iso(T0 - 25), "text": "Fixture attachment delivered"})
    _chat(tmp_path, _summary(tid, T0 - 24, status="failed"), _summary(tid, T0 - 23, status="failed"))
    observation = _wake(tmp_path, None, T0)
    lines = [line for kind, _, line in observation.events if kind == "interrupted_project_turn"]
    assert len(lines) == 1 and f"; project room answer {delivery}; {offer}; get_task_result(" in lines[0]
    assert row["reason_code"] in lines[0] and "Fixture report" in lines[0] and "Fixture project" in lines[0]
    assert "place reply" not in lines[0]
    assert f"get_task_result(task_id='{tid}')" in lines[0]
    assert all(text.count(lines[0]) == 1 for text in (observation.full_text(), observation.overview_text({}),
                                                    observation.overview_text({}, mine=False)))
    assert lines[0] not in _wake(tmp_path, observation.boundary, T0 + 25).full_text()


@pytest.mark.parametrize(("origin", "legacy", "expected"), [
    ("model_final", False, "confirmed"), ("host_salvage", False, "unknown"), ("model_final", True, "unknown"),
], ids=["native-final", "host-salvage", "legacy-without-room-proof"])
def test_recovered_project_receipt_only_confirms_a_model_final(tmp_path, monkeypatch, origin, legacy, expected):
    from ouroboros.consciousness_observation_views import interrupted_project_turn
    from ouroboros.task_finalization import prepare_terminal_send_event, register_final_answer_owed
    from ouroboros.task_status import execution_owner_record
    from ouroboros.terminal_time import source_task_attempt
    from ouroboros.working_checkpoint import adopt_registered_answer
    from supervisor import events_chat_delivery, terminal_delivery
    from tests._cancel_intents_shared import local_answer_host

    tid, text = "fixture-recovery", "Synthetic result before the crash."
    host, sent = local_answer_host(tmp_path, monkeypatch)
    owner = execution_owner_record(tmp_path, {"id": tid, "_attempt": 1}, "pooled")
    row = _promoted_turn(tmp_path, tid, status="running", task_attempt=1, _execution_owner=owner)
    assert row["terminal_origin"] == "host_notice"  # an earlier stamp must not label an unconfirmed send
    task = {**row, "id": tid, "type": "task", "_attempt": 1}
    # The pipeline stamps the producing attempt on the base event before projecting the public words.
    event = prepare_terminal_send_event(tmp_path, task, text, {"terminal_origin": origin}, {
        "type": "send_message", "task_id": tid, "chat_id": row["chat_id"], "text": text,
        "task_attempt": source_task_attempt(task)}, presence=False)
    assert register_final_answer_owed(task, event, env_drive_root=tmp_path) == "registered"
    if legacy:
        send = host.send_with_budget

        def sent_without_receipt(*args, **kwargs):
            send(*args, **kwargs)  # an older adapter does not return the room it persisted

        host.send_with_budget = sent_without_receipt
    assert events_chat_delivery._handle_send_message(event, host)
    # A salvage publishes the host's notice in the room; only a model final publishes its original text.
    assert (event["text"] == text) is (origin == "model_final")
    assert [frame["chat_id"] for frame in sent if frame.get("content") == event["text"]] == [row["chat_id"]]
    (receipt,) = terminal_delivery.terminal_answer_receipts(tmp_path, tid)["delivered"]
    assert receipt.get("resolved_chat_id") == (None if legacy else row["chat_id"])
    stored = adopt_registered_answer(tmp_path, task, tid, attempt=1, cause="worker_crash")
    assert stored["finalization_recovery"]["answer"] == "delivered"
    if legacy:
        assert not stored.get("terminal_origin") and stored["result"] == stored["terminal_host_notice"]
        assert stored["finalization_recovery"]["delivery_bound"] is False
    else:
        assert stored["terminal_origin"] == origin
    assert (event.get("role") == "system") is (origin == "host_salvage")
    assert f"; project room answer {expected}; " in interrupted_project_turn(tmp_path, tid, stored, {}, "just now")


@pytest.mark.parametrize("stored", ["integer", "fraction", "text"])
def test_the_bound_project_room_is_matched_only_by_the_integer_its_sender_wrote(tmp_path, stored):
    """The sender's receipt (``register_delivery`` capturing ``_capture_emitted_answer``) keeps the room as an
    integer. Read at the project room the move bound, only that integer confirms the answer: a damaged copy of the
    same room in the receipt (a JSON real, its text) is never rounded into it. Readers without an explicit room keep
    their own reading of ``admitted_chat``."""
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_projection import current_answer_delivery
    from supervisor import terminal_delivery
    from supervisor.terminal_delivery import _registry_path, delivery_id_for

    tid, answer = "fixturework001", "The selected model answer."
    row = _promoted_turn(tmp_path, tid, terminal_origin="model_final", result=answer)
    room, did = row["chat_id"], delivery_id_for(tid, answer)
    assert load_bindings(tmp_path)["bindings"][tid]["project_chat_id"] == room
    assert terminal_delivery.register_delivery(tmp_path, did, emitted={
        "type": "send_message", "task_id": tid, "chat_id": room, "text": answer})
    path = _registry_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert type(data["receipts"][did]["chat_id"]) is int and data["receipts"][did]["chat_id"] == room
    if stored != "integer":
        data["receipts"][did]["chat_id"] = room + 0.5 if stored == "fraction" else str(room)
        path.write_text(json.dumps(data), encoding="utf-8")
    line, = (line for kind, _, line in _wake(tmp_path, None, T0).events if kind == "interrupted_project_turn")
    assert f"; project room answer {'confirmed' if stored == 'integer' else 'unknown'}; " in line
    assert current_answer_delivery(tmp_path, {**load_task_result(tmp_path, tid), "task_id": tid}) == {"state": "delivered"}


@pytest.mark.parametrize("binding_chat", ["missing", "damaged", "different"])
def test_project_delivery_never_falls_back_to_the_original_chat(tmp_path, binding_chat):
    """A receipt at the chat the work began in never confirms its project room's answer: not beside a binding that names
    that room, nor beside a held row that names no room address (none, or a damaged one: a JSON ``true`` is no chat 1).
    Such an address is unavailable to the strict reader of a delivery's room, never unbound and never the task's own
    chat; the wake still names the project the row holds."""
    from ouroboros.store import StoreError
    from supervisor.terminal_delivery import delivery_id_for, lineage_chat_id

    tid, answer = "fixture-destination", "Synthetic answer for the original chat."
    row = _promoted_turn(tmp_path, tid, chat_id=1, terminal_origin="model_final", result=answer, terminal_delivery={
        "state": "delivered", "delivery_id": delivery_id_for(tid, answer), "chat_id": 1})
    data = load_bindings(tmp_path)
    binding = data["bindings"][tid]
    if binding_chat == "different":
        assert lineage_chat_id(tmp_path, row, tid) == binding["project_chat_id"] != row["chat_id"]
    else:
        if binding_chat == "missing":
            del binding["project_chat_id"]
        else:
            binding["project_chat_id"] = True
        save_bindings(tmp_path, data)
        with pytest.raises(StoreError, match=f"Project binding of task {tid} is unavailable"):
            lineage_chat_id(tmp_path, row, tid)
    line, = (line for kind, _, line in _wake(tmp_path, None, T0).events if kind == "interrupted_project_turn")
    assert f"({tid}) in \"Fixture project\", " in line and "; project room answer unknown; " in line


@pytest.mark.parametrize(("names", "expected"), [
    ({"title": "Authored title", "suggested_name": "Another label"}, "Authored title"),
    ({"suggested_name": "Coined name"}, "Coined name"),
    ({}, "Fixture report "),
], ids=["authored", "coined", "request"])
def test_interrupted_project_work_keeps_a_bounded_name_in_all_wake_forms(tmp_path, names, expected):
    from ouroboros.projects_registry import PROJECT_NAME_MAX

    tid = "fixturework001"
    description = "**Fixture report** " + "first line " * 25 + "first tail\nSecond line of the work order."
    _promoted_turn(tmp_path, tid, description=description, **names)
    observation = _wake(tmp_path, None, T0)
    line, = [line for kind, _, line in observation.events if kind == "interrupted_project_turn"]
    name, _ = json.JSONDecoder().raw_decode(line.removeprefix("- Interrupted project work "))
    assert 0 < len(name) <= PROJECT_NAME_MAX
    if names:
        assert name == expected
    else:
        assert name.startswith(expected) and name.endswith("…")
    for form in (observation.full_text(), observation.overview_text({}), observation.overview_text({}, mine=False)):
        assert line in form and "first tail" not in form and "Second line of the work order" not in form
    assert f"get_task_result(task_id={tid!r})" in line


def test_moved_project_signal_follows_the_placement_never_a_call_a_wake_a_stop_or_an_unmoved_turn(tmp_path):
    """The recorded move decides, not the carrier: a moved turn a degraded inline carrier ran is named. A live call (its
    carrier or transport), an own-clock wake, my human's Stop, a normal finish, a child and a turn never moved (unbound,
    or bound in the room it was typed in) keep their earlier event."""
    for task_id, patch in [
        ("inline", {"_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "inline_degraded"}}),
        ("call", {"_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "inline_call"}}),
        ("transport", {"metadata": {"execution_transport": {"kind": "live_conversation"}}}),
        ("own-clock", {"metadata": wake.wake_task_metadata("act", "heartbeat")}),
        ("cached-stop", {"status": "cancelled", "cancel_origin": {"source": "owner"}}),
        ("panic", {"status": "cancelled", "cancel_origin": {"source": "panic"}}),
        ("done", {"status": "completed", "reason_code": ""}),
        ("child", {"parent_task_id": "other-fixture"}),
    ]:
        _promoted_turn(tmp_path, task_id, **patch)
    _promoted_turn(tmp_path, "typed-here", placement=False)
    _write(tmp_path, "never-moved", status="failed", reason_code="provider_unavailable",
           _is_direct_chat=True, ts=_iso(T0 - 100), updated_at=_iso(T0 - 50),
           _execution_owner={"kind": "direct", "executor": "worker", "lane": "conversation"})
    result = _wake(tmp_path, None, T0)
    named = [line for kind, _, line in result.events if kind == "interrupted_project_turn"]
    assert len(named) == 1 and "(inline) in \"Fixture project\"" in named[0]
    assert len(result.events) == 10  # every other terminal keeps its own carrier: one event per transition


def _moved_focus_turn(root, monkeypatch, *, carrier="pool", move=True, call=False, peer=False):
    """A place focus turn (consciousness work, ``wake_cause`` focus) from its real producers (``tests.test_place_focus``'s
    ``focus``), the row its first attempt left (``_boot_window_row``) and an attachment that attempt sent; my human's
    move (``move_task_to_project``) unless ``move`` is False; its next attempt as ``carrier`` takes it: the pool
    (``worker_assignment._mirror_assigned_running_status``) or an inline carrier of its conversation. ``call``: a live
    call's turn (its ``execution_transport``). ``peer``: a linked Ouroboros place, the waking message itself naming
    the message a reply answers. Returns the turn's id; it is still running."""
    from dataclasses import replace

    from ouroboros import places
    from ouroboros.gateway.projects import _owner_task_origin
    from ouroboros.presence_admission import admit_presence_turn
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import PresenceTurnEvent, _build_task
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.task_status import execution_owner_record
    from supervisor.worker_assignment import _mirror_assigned_running_status
    from tests.test_presence_moved_lifecycle import _boot_window_row

    monkeypatch.setattr("ouroboros.presence_admission.focus_enabled", lambda _root: True)
    monkeypatch.setattr("ouroboros.presence_admission.focus_allowance",
                        lambda _root: {"status": "available", "remaining_usd": 2, "settled_usd": 1})
    monkeypatch.setattr("ouroboros.presence_context._own_work_section", lambda *_args: "")
    connector, provider = ("ouroboros", "ouroboros") if peer else ("bridge", "chat")
    places.connect_place(root, connector=connector, provider=provider, account_id="fixture-account",
                         conversation_id="fixture-room", wakes=["mention"])
    event = PresenceTurnEvent("fixture-event", provider, "fixture-account", "fixture-room", "",
                              conversation_key(provider, "fixture-account", "fixture-room", ""),
                              {"platform_actor_id": "fixture-person"}, conversation={},
                              message={"message_id": "fixture-parent"} if peer else {},
                              text="Synthetic words of a correspondent.", facts=("mention",))
    admission = admit_presence_turn(drive_root=root, authenticated_transport_skill=connector, provider=provider,
                                    account_id="fixture-account", conversation_id="fixture-room")
    built = _build_task(replace(admission, allowance={"status": "available", "remaining_usd": 2}), event,
                        drive_root=root, staged_files=())
    if call:
        built["metadata"]["execution_transport"] = {"kind": "live_conversation"}
    tid = built["id"]
    # The reply reader targets the message the waking event itself names, so the real producer's storage of that
    # field is asserted here, on the built task's own row, before any later reader or receipt comparison.
    stored_event = built["metadata"]["presence"]["event"]
    assert stored_event["conversation"] == {} and stored_event["message"] == (
        {"message_id": "fixture-parent"} if peer else {})
    _boot_window_row(root, tid, built, move=False)
    create_project(root, "fixture-moved", name="Fixture moved work")
    if move:
        move_task_to_project(root, tid, "fixture-moved", initiated_by="owner", origin=_owner_task_origin(root, tid),
                             basis=placement_basis(root, tid, "fixture-moved"), running={}, pending=[])
    _chat(root, {"type": "presence_delivery", "direction": "out", "task_id": tid, "chat_id": built["chat_id"],
                 "ts": _iso(T0 - 600), "text": "Synthetic attachment of the first attempt."})
    task = {**built, "drive_root": str(root), "budget_drive_root": str(root), "_attempt": 2}
    if carrier == "pool":
        _mirror_assigned_running_status(task)
    else:
        owner = execution_owner_record(root, {**task, "_execution_owner": {"lane": "conversation", "executor": carrier}},
                                       "presence")
        write_task_result(root, tid, "running", execution_owner=owner, task_attempt=2)
    return tid


def _end_technically(root, tid):
    """The end its attempt records: a typed temporary refusal no route recovered, its words kept by the host."""
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.task_results import write_task_result

    draft = "Synthetic draft the host kept."
    outcome = derive_loop_outcome(draft, {"execution_status": "infra_failed",
                                          "reason_code": "resource_refusal_no_resend"}, {})
    write_task_result(root, tid, "failed", reason_code="resource_refusal_no_resend", terminal_origin="host_salvage",
                      result=draft, outcome_axes=outcome["outcome_axes"])


@pytest.mark.parametrize("carrier", ["pool", "inline_degraded"])
def test_a_moved_place_focus_turn_that_ended_technically_is_named_once_after_the_accepted_wake(
        tmp_path, monkeypatch, carrier):
    """#3070's own case: a focus turn is a consciousness turn (``initiator`` and ``work_kind`` consciousness,
    ``wake_cause`` focus) and a Presence one. My human moved it to a project; it ended technically on the pool's
    worker or a degraded inline carrier. The next wake names it once in every form, its first attempt's attachment no
    receipt of this answer and its Continue as recorded; the wake after accepting that one does not repeat it."""
    from ouroboros.presence_carrier import moved_text_turn
    from ouroboros.task_results import load_task_result

    tid = _moved_focus_turn(tmp_path, monkeypatch, carrier=carrier)
    accepted, _ = _bind(tmp_path, _wake(tmp_path, None, T0), "fixture-wake-a")
    _end_technically(tmp_path, tid)
    row = load_task_result(tmp_path, tid)
    meta, owner = row["metadata"], row["execution_owner"]
    assert (meta["initiator"], meta["work_kind"], meta["wake_cause"], row["source"], row["_is_direct_chat"]) == (
        "consciousness", "consciousness", "focus", "presence", True)
    assert moved_text_turn(tmp_path, tid, meta) and "execution_transport" not in meta and owner["task_attempt"] == 2
    assert (owner["kind"], owner["lane"], owner["executor"]) == (
        ("pooled", "project", "worker") if carrier == "pool" else ("presence", "conversation", carrier))
    observation = _wake(tmp_path, accepted, T0 + 60)
    line, = (line for kind, _, line in observation.events if kind == "interrupted_project_turn")
    assert line.startswith("- Interrupted project work ") and f"({tid}) in \"Fixture moved work\"" in line
    assert (": resource_refusal_no_resend; project room answer unknown; place reply outcome not recorded; "
            "final words unknown; ") in line
    assert line.endswith(f"Continue refused (resource_refusal_continue_unconfirmed); get_task_result(task_id={tid!r})")
    assert not any(private in line for private in ("fixture-account", "fixture-room", "fixture-person", "Synthetic"))
    forms = observation.full_text(), observation.overview_text({}), observation.overview_text({}, mine=False)
    assert [form.count(line) for form in forms] == [1, 1, 1]
    accepted, _ = _bind(tmp_path, observation, "fixture-wake-b")
    assert "Interrupted project work" not in _wake(tmp_path, accepted, T0 + 120).full_text()


@pytest.mark.parametrize("variant", ["unmoved", "origin_bound", "conflicting_placement", "live_call"])
def test_a_focus_turn_without_a_provable_move_keeps_its_earlier_event(tmp_path, monkeypatch, variant):
    """Never moved (a plain degraded inline turn), an origin-bound row (a conversion gate's fact, never a binding), a
    placement that names another project than its binding, a live call: no project line, the earlier accounting."""
    from ouroboros.presence_carrier import moved_text_turn
    from ouroboros.task_results import load_task_result

    tid = _moved_focus_turn(tmp_path, monkeypatch, move=variant != "unmoved", call=variant == "live_call",
                            carrier="inline_call" if variant == "live_call" else "inline_degraded")
    if variant in {"origin_bound", "conflicting_placement"}:
        data = load_bindings(tmp_path)
        binding = data["bindings"][tid]
        if variant == "origin_bound":
            binding["origin_bound"] = True
        else:
            binding["placement_admission"] = {**binding["placement_admission"], "project_id": "fixture-other"}
        save_bindings(tmp_path, data)
    accepted, _ = _bind(tmp_path, _wake(tmp_path, None, T0), "fixture-wake-a")
    _end_technically(tmp_path, tid)
    observation = _wake(tmp_path, accepted, T0 + 60)
    assert [kind for kind, _offset, _line in observation.events] == ["direct_turn"]
    assert moved_text_turn(tmp_path, tid, load_task_result(tmp_path, tid)["metadata"]) is (
        variant == "conflicting_placement")  # the Presence lifecycle reads the binding; this line needs its placement


def _final_words(root, tid, *, output_ref="", second_input=False):
    """The moved turn ends technically with its selected final: the project room's copy of it bound by its own receipt
    (``terminal_delivery`` at the chat the move bound), its place result recorded as the producer stamps it: no
    selected-input anchor is invented, the reply reader targets the message the stored waking event names.
    ``second_input``: a version-2 turn whose output covered a second arrival; its producer's own selection
    (``presence_continuation.reply_anchor``, kept as ``presence_reply_anchor``) names that arrival instead."""
    from ouroboros.presence_continuation import EARLY_CONTINUATION_VERSION, reply_anchor
    from ouroboros.task_results import load_task_result
    from supervisor.terminal_delivery import delivery_id_for, lineage_chat_id

    answer, row = "Synthetic selected answer.", load_task_result(root, tid)
    metadata = {**row["metadata"], "presence": {**row["metadata"]["presence"], "delivery_reporting_version": 1},
                "presence_outcome": "message", "presence_result_text": answer,
                **({"presence_output_ref": output_ref} if output_ref else {})}
    if second_input:
        arrival = {"source_event_id": "fixture-second-event", "message": {"message_id": "fixture-second-input"}}
        metadata["presence_continuation_version"] = EARLY_CONTINUATION_VERSION
        metadata["presence_reply_anchor"] = reply_anchor(
            SimpleNamespace(_presence_delivered=[arrival], _presence_covered=1), metadata)
        assert metadata["presence_reply_anchor"] == arrival
    _write(root, tid, status="failed", reason_code="llm_api_error", terminal_origin="model_final", result=answer,
           metadata=metadata, terminal_delivery={"state": "delivered", "delivery_id": delivery_id_for(tid, answer),
                                                 "chat_id": lineage_chat_id(root, row, tid)})
    return answer


def test_a_moved_presence_turns_place_words_stay_unconfirmed_beside_its_confirmed_project_answer(tmp_path,
                                                                                                    monkeypatch):
    """#3070 with both destinations ``emit_task_results`` gives a moved Presence root: the project room's final,
    confirmed by its own receipt, and the place reply, said apart by its recorded outcome. The connector's real v1
    receipts of the same words, task, event and conversation (an earlier released selection's) and of a tool's file
    send name no output or attempt: the final words stay unconfirmed, and neither is counted or quoted."""
    from ouroboros.consciousness_standing import continue_offer_words
    from ouroboros.owner_continue import offer_view
    from ouroboros.presence_delivery import PresenceDeliveryRecorder
    from ouroboros.task_results import load_task_result

    tid = _moved_focus_turn(tmp_path, monkeypatch)
    accepted, _ = _bind(tmp_path, _wake(tmp_path, None, T0), "fixture-wake-a")
    answer = _final_words(tmp_path, tid)
    for delivery_id, kind, text in (("fixture-earlier-selection", "automatic", answer),
                                    ("fixture-file", "tool", "Synthetic attachment of the first attempt.")):
        assert PresenceDeliveryRecorder(tmp_path).record("bridge", {
            "schema_version": 1, "delivery_id": delivery_id, "part_id": "0", "state": "delivered", "provider": "chat",
            "account_id": "fixture-account", "conversation_id": "fixture-room", "thread_id": "", "text": text,
            "format": "markdown", "message": {},
            "origin": {"kind": kind, "task_id": tid, "source_event_id": "fixture-event"}})["recorded"]
    line, = (line for kind, _, line in _wake(tmp_path, accepted, T0 + 60).events if kind == "interrupted_project_turn")
    offer = continue_offer_words(offer_view(load_task_result(tmp_path, tid), tid))
    assert (f": llm_api_error; project room answer confirmed; place reply outcome message; final words unconfirmed; "
            f"{offer}; get_task_result(task_id={tid!r})") in line
    assert not any(private in line for private in (answer, "Synthetic attachment", "fixture-room", "fixture-account",
                                                   "fixture-event", "tool"))


@pytest.mark.parametrize(("receipt", "state"), [
    ("exact", "delivered (its own receipt)"),
    ("exact-uncertain", "unconfirmed (its receipt uncertain)"),
    ("earlier-selection", "unconfirmed"),
    ("other-words", "unconfirmed"),
    ("tool-with-same-key-and-words", "unconfirmed"),
    ("other-source", "unconfirmed"),
    ("other-target", "unconfirmed"),
    ("legacy-key", "unconfirmed"),
    ("exact-after-disconnect", "delivered (its own receipt)"),
    ("second-input-after-disconnect", "delivered (its own receipt)"),
    ("waking-parent-beside-second-input", "unconfirmed"),
])
def test_only_the_linked_ouroboros_receipt_of_that_very_output_confirms_its_final_words(tmp_path, monkeypatch,
                                                                                        receipt, state):
    """A linked Ouroboros's letter is sent under the identity of the very output it carries (``peer_replies``:
    ``message_letter_id`` of the link and that output's ref) and its receipt is read back by that identity: only it,
    at that link and of exactly the final words, confirms them. The same words under an earlier selection's letter, or
    wrong provenance or address under this one, never do. The place and receipt are read through their real stores;
    old task-only letter keys do not prove the final selection. My human's Disconnect removes the place from today's
    configuration, not the receipt: it is read at the address the turn kept at admission. A version-2 output that
    answered a second arrival is confirmed at that arrival, never at the waking message."""
    from ouroboros import peer_replies, places
    from ouroboros.presence_continuation import output_ref
    from ouroboros.task_results import load_task_result

    tid = _moved_focus_turn(tmp_path, monkeypatch, peer=True)
    accepted, _ = _bind(tmp_path, _wake(tmp_path, None, T0), "fixture-wake-a")
    presence = load_task_result(tmp_path, tid)["metadata"]["presence"]
    key = presence["event"]["conversation_key"]
    assert (presence["place"]["place_id"], presence["place"]["conversation_id"]) == (presence["place_id"], "fixture-room")
    second = receipt in {"second-input-after-disconnect", "waking-parent-beside-second-input"}
    answer = _final_words(tmp_path, tid, output_ref="" if receipt == "legacy-key" else output_ref(tid, "terminal", key),
                          second_input=second)
    selection = "earlier-selection" if receipt == "earlier-selection" else "terminal"
    letter = peer_replies.message_letter_id("fixture-room", f"{tid}:terminal" if receipt == "legacy-key" else
                                           output_ref(tid, selection, key))
    assert peer_replies.record_receipt(
        tmp_path, "fixture-room", "fixture-account", letter, "uncertain" if receipt == "exact-uncertain" else
        "delivered", text="Synthetic other words." if receipt == "other-words" else answer,
        reply_to={"other-target": "other-parent", "second-input-after-disconnect": "fixture-second-input"}.get(
            receipt, "fixture-parent"),
        origin={"kind": "tool" if receipt == "tool-with-same-key-and-words" else "automatic", "task_id": tid,
                "source_event_id": "earlier-event" if receipt == "other-source" else "fixture-event"})
    if receipt.endswith("after-disconnect"):
        monkeypatch.setattr("ouroboros.peer_ssh_manager.sync_place", lambda *_args, **_kwargs: None)
        assert places.edit_place(tmp_path, presence["place_id"], "disconnect", author=places.AUTHOR_OWNER) is None
        assert presence["place_id"] not in places.place_records(tmp_path).places
    line, = (line for kind, _, line in _wake(tmp_path, accepted, T0 + 60).events if kind == "interrupted_project_turn")
    assert f"; project room answer confirmed; place reply outcome message; final words {state}; " in line
    assert answer not in line and "fixture-room" not in line and letter not in line


@pytest.mark.parametrize(("presence", "answer_fields", "expected"), [
    pytest.param({"presence_outcome": "deferred", "presence_work_ref": "fixture-child"}, {},
                 "place reply outcome deferred, work fixture-child; final words unknown", id="deferred"),
    pytest.param({"presence_outcome": "message", "presence_result_text": "Synthetic reply words.",
                  "presence_work_ref": "fixture-child"}, {"terminal_origin": "model_final"},
                 "place reply outcome message, work fixture-child; final words unconfirmed", id="message-with-work"),
    pytest.param({"presence_outcome": "message"}, {"terminal_origin": "model_final", "result": "Synthetic reply words."},
                 "place reply outcome message; final words unconfirmed", id="legacy-result-text"),
    pytest.param({"presence_outcome": "message", "presence_result_text": ""},
                 {"terminal_origin": "model_final", "result": "Synthetic reply words."},
                 "place reply outcome message; no final words", id="explicit-empty"),
    pytest.param({"presence_outcome": "message"}, {"result": "Synthetic host notice."},
                 "place reply outcome message; no final words selected", id="host-legacy-result"),
    pytest.param({"presence_outcome": "tool_delivered"}, {}, "place reply outcome tool_delivered; no final words",
                 id="tool-delivered"),
    pytest.param({"presence_work_ref": "fixture-child",
                  "presence_unknown_outcome": {"source": "fixture-source", "error_kind": "fixture-error"}}, {},
                 "place reply outcome not recorded, work fixture-child, outcome unknown (source fixture-source, "
                 "error_kind fixture-error); final words unknown", id="unknown-outcome"),
    pytest.param({"presence_outcome": "silent", "continuation": {"child_work_ref": "fixture-child-2",
                                                                  "initial": {"work_ref": "fixture-child-1"}}}, {},
                 "place reply outcome silent, work fixture-child-2; no final words", id="continuation-child"),
])
def test_a_moved_correspondents_turn_keeps_its_recorded_place_outcome_and_work(tmp_path, presence, answer_fields, expected):
    """A correspondent's own turn (no focus: not consciousness work) that a move took to a project and that ended
    technically keeps the facts its earlier line gave: its recorded outcome, its owed work wherever its row keeps it
    (``retained_turn_facts``: the stamp, else its continuation's child) and an unknown outcome's typed facts, never
    its words, event or conversation."""
    tid, presence = "fixturework001", dict(presence)
    continuation = presence.pop("continuation", None)
    event = {"source_event_id": "fixture-event", "conversation_key": "chat:fixture-account:fixture-room",
             "provider": "chat", "account_id": "fixture-account", "conversation_id": "fixture-room", "thread_id": ""}
    metadata = {"presence": {"event": event, "observed_text": "Synthetic words of a correspondent.",
                             "delivery_reporting_version": 1}, **presence}
    _promoted_turn(tmp_path, tid, metadata=metadata, source="presence",
                   _execution_owner={"kind": "presence", "lane": "project", "executor": "worker"},
                   **({"presence_continuation": continuation} if continuation else {}), **answer_fields)
    line, = (line for kind, _, line in _wake(tmp_path, None, T0).events if kind == "interrupted_project_turn")
    assert f"): provider_unavailable; project room answer unknown; {expected}; " in line
    assert not any(private in line for private in ("Synthetic words", "Synthetic reply words", "Synthetic host notice", "fixture-event",
                                                   "fixture-room", "fixture-account", "chat:"))


@pytest.mark.parametrize(("fields", "named"), [
    ({"reason_code": "billing_authority_refused", "outcome_axes": {"execution": {
        "status": "infra_failed", "reason_code": "billing_authority_refused"}}}, "billing_authority_refused"),
    ({"reason_code": "", "outcome_axes": {"execution": {"status": "infra_failed", "reason_code": ""}}},
     "cause not recorded"),
    ({"status": "cancelled", "reason_code": "", "cancel_origin": {"source": "owner_restart"}}, "owner_restart"),
    ({"reason_code": "fixture_untyped_cause"}, None),
    ({"status": "cancelled", "reason_code": "", "cancel_origin": {"source": "agent_tool"}}, None),
], ids=["typed-billing", "typed-unrecorded", "technical-cancel", "untyped", "tool-cancel"])
def test_a_moved_ending_is_technical_by_its_typed_record_never_by_a_guess(tmp_path, fields, named):
    """A typed ``infra_failed`` end outside the named catalogues stays (its cause as recorded, or said unrecorded); a
    technical cancel source too. An untyped cause and another actor's cancel keep their earlier event."""
    tid = "fixturework001"
    _promoted_turn(tmp_path, tid, **fields)
    lines = [line for kind, _, line in _wake(tmp_path, None, T0).events if kind == "interrupted_project_turn"]
    assert len(lines) == (named is not None)
    if named:
        assert f"): {named}; project room answer unknown; " in lines[0]
    if named == "billing_authority_refused":
        assert "; Continue refused (billing_lineage_refused); get_task_result(" in lines[0]


@pytest.mark.parametrize(("reason", "extracted", "moved", "expected"), [
    ("budget_exhausted", True, True, True),
    ("deadline_local", True, True, True),
    ("owner_requested_finalization", True, True, False),
    ("budget_exhausted", True, False, False),
    ("budget_exhausted", False, True, False),
], ids=["budget", "deadline", "wrap-up", "unmoved", "without-best-effort-axis"])
def test_a_partial_answer_at_a_hard_limit_keeps_its_cause_and_continue_refusal(
        tmp_path, reason, extracted, moved, expected):
    from ouroboros.outcomes import derive_loop_outcome

    tid, answer = "fixturework001", "Synthetic selected answer."
    outcome = derive_loop_outcome(answer, {"execution_status": "failed", "reason_code": reason,
                                          "_best_effort_extracted": extracted}, {})
    assert (outcome["outcome_axes"]["execution"]["status"] == "best_effort") == extracted
    _promoted_turn(tmp_path, tid, placement=moved, status="completed", reason_code=reason,
                   terminal_origin="model_final", result=answer, outcome_axes=outcome["outcome_axes"])
    lines = [line for kind, _, line in _wake(tmp_path, None, T0).events if kind == "interrupted_project_turn"]
    assert len(lines) == int(expected)
    if expected:
        assert f"): {reason}; project room answer unknown; Continue refused (hard_limit_reached); " in lines[0]


@pytest.mark.parametrize("reason", ["provider_unavailable", "round_limit"])
def test_a_named_moved_work_still_stands_without_a_second_copy_of_its_line(tmp_path, reason):
    """The same root ended technically in this window and stands as a work that ended without success: the standing
    row points at the one detailed line and reader. The transition retains the author's summary even at a round
    limit; the next wake lists the standing row with its own reader again."""
    tid = "fixturework001"
    summary = "A synthetic authored summary.\nThe second line is still mine."
    _promoted_turn(tmp_path, tid, reason_code=reason, wake_summary=summary)
    observation = _wake(tmp_path, None, T0)
    line, = (line for kind, _, line in observation.events if kind == "interrupted_project_turn")
    stands, = next(section for section in observation.standing if section.kind == "fallen_work").lines
    reader = f"get_task_result(task_id='{tid}')"
    assert stands.startswith(f"- task {tid} ") and reader not in stands
    assert "title, cause, Continue and reader on its interrupted project work line above" in stands
    assert "Fixture report" not in stands and "Continue" not in stands.split("line above")[1]
    for form in (observation.full_text(), observation.overview_text({})):
        assert form.count("Continue ") >= 1 and stands in form and line in form
        assert form.count(reader) == 1 and form.count(json.dumps(summary)) == 1
    if reason == "provider_unavailable":
        assert line.count("Continue open (provider_unavailable)") == 1
    assert f": {reason}; " in line and "author's summary " + json.dumps(summary) in line
    assert line in observation.overview_text({}, mine=False)
    accepted, _ = _bind(tmp_path, observation, "fixture-wake-a")
    later = _wake(tmp_path, accepted, T0 + 60)
    whole, = next(section for section in later.standing if section.kind == "fallen_work").lines
    assert "Interrupted project work" not in later.full_text() and "Fixture report" in whole
    assert f"; cause {reason}; Continue " in whole and reader in whole


def test_an_unreadable_project_binding_is_a_gap_and_only_that_transition_is_asked_again(tmp_path, monkeypatch):
    """A strict binding read that fails names a gap with the work's reader, never a guessed move; only that terminal
    leaves the accepted inventory (and its task's signature, so the unchanged-result reuse reads it again). The next
    wake, the binding readable, names the work once; an unrelated terminal is not repeated."""
    from ouroboros import projects_registry

    tid = "fixturework001"
    _promoted_turn(tmp_path, tid)
    _write(tmp_path, "neighbour", status="completed", ts=_iso(T0 - 200), updated_at=_iso(T0 - 40),
           description="Synthetic neighbour work")
    original = projects_registry.project_binding_for_task

    def unreadable(root, task_id, *, strict=False, **kwargs):
        if strict and task_id == tid:
            raise OSError("fixture: bindings unreadable")
        return original(root, task_id, strict=strict, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(projects_registry, "project_binding_for_task", unreadable)
        first = _wake(tmp_path, None, T0)
    assert "interrupted_project_turn" not in [kind for kind, _, _ in first.events]
    gap, = (gap for gap in first.gaps if gap.startswith(f"project binding of {tid} unreadable (OSError)"))
    assert gap.endswith(f"get_task_result(task_id='{tid}')")
    assert gap in first.full_text() and gap in first.overview_text({}, mine=False)
    state = first.boundary["transitions"]
    assert not any(key.startswith(f"terminal:{tid}:") for key in state["inventory"][tid])
    assert tid not in state["signatures"] and "neighbour" in state["signatures"]
    assert "Synthetic neighbour work" in first.full_text()
    accepted, _ = _bind(tmp_path, first, "fixture-wake-a")
    second = _wake(tmp_path, accepted, T0 + 60)
    named = [line for kind, _, line in second.events if kind == "interrupted_project_turn"]
    assert len(named) == 1 and f"({tid}) in \"Fixture project\"" in named[0]
    assert "Synthetic neighbour work" not in second.full_text()
    assert not any(gap.startswith("project binding of") for gap in second.gaps)
    accepted, _ = _bind(tmp_path, second, "fixture-wake-b")
    assert "Interrupted project work" not in _wake(tmp_path, accepted, T0 + 120).full_text()


def _telegram_fixture(ident, text, *, account="47", room="-620", thread="", actor=52, **message):
    """A place row as ``presence_runner._log_dialogue`` stores the telegram-bot (0.13.1) ``parse_telegram_update``
    event of a group: its actor and message facts with every key that producer always writes."""
    sent = int(T0 - 100 + ident)
    return {"ts": _iso(T0 - (100 - ident)), "direction": "in", "chat_id": 803, "source": "presence:telegram",
            "text": text, "context_source_ref": {"kind": "chat_row"},
            "transport": {"provider": "telegram", "account_id": account, "conversation_id": room, "thread_id": thread,
                          "actor": {"platform": "telegram", "platform_actor_id": str(actor), "username": "",
                                    "first_name": "A", "last_name": "", "language_code": "", "is_bot": False},
                          "message": {"event_kind": "message", "message_id": ident, "sent_at_epoch": sent,
                                      "sent_at": _iso(sent), "reply_to_message_id": None, "attachments": [],
                                      **message}}}


def _telegram_reply(parent):
    transport = parent["transport"]
    message, actor = transport["message"], transport["actor"]
    return {"message_id": message["message_id"], "date": message["sent_at_epoch"], "text": parent["text"],
            "from": {"id": int(actor["platform_actor_id"]), "is_bot": False, "first_name": actor["first_name"]},
            "chat": {"id": int(transport["conversation_id"])}}


def _read_wake_ref(root, line):
    import re

    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    ref = json.loads(re.search(r"memory_read\(source_ref=(\{[^\n]*?\})\)", line)[1])
    return _memory_read(ToolContext(repo_dir=root, drive_root=root, task_id="wakereader001", current_chat_id=1),
                        source_ref=ref)


def test_wake_reuses_a_listed_reply_parent_but_keeps_the_selection_and_its_row(tmp_path, monkeypatch):
    body = "Начало принадлежит автору. " + " Original plain text." * 150
    parent = _telegram_fixture(1, body)
    reply = _telegram_fixture(2, "This answer is independent.", actor=54, reply_to_message_id=1,
                              reply_to_message=_telegram_reply(parent), quote={"text": "Начало принадлежит автору."})
    unique = "ONE UNIQUE MESSAGE. " + "Unique not repeated. " * 200 + " ITS END."
    _chat(tmp_path, parent, reply, _telegram_fixture(3, unique))
    full = _wake(tmp_path, None, T0).full_text()
    line = next(line for line in full.splitlines() if "same words are shown above" in line)
    assert "Original plain text" not in line and "Quotes from it: \"Начало принадлежит автору.\"" in full
    assert full.count(body) == 1 and unique in full and "This answer is independent." in full
    assert body in _read_wake_ref(tmp_path, line)
    with monkeypatch.context() as patch:
        patch.setattr(wake.WakeMessageViews, "presentation", lambda *_: {})
        old = _wake(tmp_path, None, T0).full_text()
    before, after = len(old.encode()), len(full.encode())
    print(f"Telegram + unique message UTF-8: {before} -> {after}; unique {len(unique.encode())} bytes unchanged")
    assert old.count(body) == 2 and after < before


@pytest.mark.parametrize("difference", ["account", "room", "thread", "author", "words", "entities", "date", "edited",
                                         "revised-same-text", "reply-forward", "reply-caption", "no-row", "later-row",
                                         "no-reader", "own"])
def test_wake_keeps_reply_parent_when_its_full_same_projection_is_unproved(tmp_path, difference):
    parent = _telegram_fixture(1, "Full reply parent remains unless proven identical. " * 12)
    facts = _telegram_reply(parent)
    reply = _telegram_fixture(2, "Response", actor=54, reply_to_message_id=1, reply_to_message=facts)
    if difference in {"account", "room", "thread"}:
        reply["transport"][{"account": "account_id", "room": "conversation_id", "thread": "thread_id"}[difference]] = "123"
    elif difference == "author":
        facts["from"]["id"] = 555
    elif difference == "words":
        facts["text"] += " A revised condition."
    elif difference == "date":
        facts["date"] -= 1
    elif difference == "entities":
        facts["entities"] = [{"type": "bold", "offset": 0, "length": 1}]
    elif difference == "edited":
        parent["transport"]["message"]["event_kind"] = "edited_message"
    elif difference == "reply-forward":  # a field ``_reply_context`` copies and this row does not show
        facts["forward_origin"] = {"type": "hidden_user", "sender_user_name": "Fixture"}
    elif difference == "reply-caption":
        facts["caption"] = facts.pop("text")
    elif difference == "no-reader":
        parent["ts"] = ""
    elif difference == "own":
        parent["transport"]["actor"]["platform_actor_id"] = parent["transport"]["account_id"]
        facts["from"]["id"] = int(parent["transport"]["account_id"])
    preceding = [] if difference in {"no-row", "later-row"} else [parent]
    following = [parent] if difference == "later-row" else []
    if difference == "revised-same-text":
        following = [{**parent, "ts": _iso(T0 - 5), "transport": {**parent["transport"], "message": {
            **parent["transport"]["message"], "event_kind": "edited_message"}}}]
    _chat(tmp_path, *preceding, reply, *following)
    text = _wake(tmp_path, None, T0).full_text()
    words = facts.get("text") or facts["caption"]
    assert "same words are shown above" not in text
    assert any(words.strip() in line for line in text.splitlines() if "Replies to message 1" in line)


def test_wake_keeps_a_short_reply_parent_whose_reader_would_be_longer(tmp_path):
    """A listed parent of a few words: its reader would be longer than the words, so they stay inline."""
    parent = _telegram_fixture(1, "Да, ок.")
    reply = _telegram_fixture(2, "Response", actor=54, reply_to_message_id=1, reply_to_message=_telegram_reply(parent))
    _chat(tmp_path, parent, reply)
    text = _wake(tmp_path, None, T0).full_text()
    assert "same words are shown above" not in text
    assert any('"Да, ок."' in line for line in text.splitlines() if "Replies to message 1" in line)


def _red_issue_fixture(body, *, bot=True, action="observed", chat=903, kind="issue", writer="40"):
    """A place row as the github connector (0.2.0, ``gh_presence.events.make_event``) reports an issue the post-merge
    bot opened: its first observed words, or (``edited``) a revision whose editor GitHub's records leave unknown, its
    words' origin then reported as their first author's (``word_origin``). The dispatch snapshots its verified App
    writer separately from the installation account (``connector_identity``, then ``presence_runner._log_dialogue``)."""
    author = {"platform": "github", "platform_actor_id": "91", "username": "fixture-bot[bot]",
              "display_name": "fixture-bot[bot]", "is_bot": bot}
    edited = action == "edited"
    raw = {"title": "Synthetic issue", "body": body, "number": 11,
           "user": {"login": author["username"], "id": 91, "type": "Bot" if bot else "User"}}
    message = {"kind": kind, "action": action, "revision": 2 if edited else 1, "raw": raw, "original_author": author,
               "sent_at": _iso(T0 - 900), **({"edited_at": _iso(T0 - 60), "forward_origin": {"sender_user": {
                   "id": "91", "username": author["username"], "display_name": author["display_name"]}}}
                                              if edited else {})}
    return {"ts": _iso(T0 - 50), "chat_id": chat, "source": "presence:github", "direction": "in",
            "text": "Synthetic issue\n\n" + body, "context_source_ref": {"kind": "chat_row"},
            "transport": {"provider": "github", "account_id": "gh1." + b"https://example.test".hex() + ".app.12.installation.23",
                          "identity": {"sends_as": {"id": writer, "label": "fixture-writer[bot]", "kind": "bot"}},
                          "conversation_id": "repo.23", "thread_id": "issue.11", "message": message,
                          "actor": {"platform": "github", "attribution": "unknown"} if edited else author}}


@pytest.mark.parametrize("action", ["observed", "edited"])
def test_wake_removes_only_the_ordered_red_ids_and_keeps_other_machine_facts(tmp_path, monkeypatch, action):
    """The post-merge bot's issue lists each test once as words and once in its machine record (``issue_body``). In its
    first words or in a revision whose editor is unknown, the wake keeps the words, every other machine field and the
    reported word origin, and points at the whole row instead of the record's copy of the list."""
    from scripts.post_merge_routing import issue_body

    ids = [f"tests/test_synthetic.py::test_fixture_{i:03d}[{'param' * 12}]" for i in range(259)]
    ids[1] = "tests/test_synthetic.py::test_sample[<value>]"  # a literal `<` inside the ID's own code span
    block = {"base": "0" * 40, "format": 1, "ids": ids, "kind": "unattributed", "os": "linux"}
    body = issue_body(block, head="f" * 40, run_url="https://example.test/runs/1")
    row = _red_issue_fixture(body, action=action)
    unique = "Completely different GitHub issue. " + "One-only body. " * 300
    _chat(tmp_path, row, _red_issue_fixture(unique, chat=904))
    full = _wake(tmp_path, None, T0).full_text()
    assert unique in full and '"base": "' + "0" * 40 + '", "format": 1, "kind": "unattributed", "os": "linux"}' in full
    assert all(full.count(f"- `{nodeid}`") == 1 for nodeid in ids) and '"ids": [' not in full
    line = next(line for line in full.splitlines() if "repeats the visible list in order" in line)
    assert "whole block" in line and "bot" not in line.lower()  # nothing said about who wrote the revision
    assert ("Reported text origin: " in full) is (action == "edited")  # the connector's own fact, kept
    assert "Synthetic issue" in _read_wake_ref(tmp_path, line)
    from ouroboros.chat_chain import context_address, recorded_context

    assert json.loads(recorded_context(tmp_path, context_address(row))[1])["transport"]["message"]["raw"]["body"] == body
    with monkeypatch.context() as patch:
        patch.setattr(wake.WakeMessageViews, "presentation", lambda *_: {})
        old = _wake(tmp_path, None, T0).full_text()
    before, after = len(old.encode()), len(full.encode())
    print(f"GitHub {action} 259 ids + unique issue UTF-8: {before} -> {after}; unique {len(unique.encode())} bytes unchanged")
    assert '"ids": [' in old and after < before and full.startswith(old[:old.index('"ids": [')])


@pytest.mark.parametrize("difference", ["not-bot", "own", "own-observed", "own-editor", "no-identity", "unknown-author",
                                         "comment", "words", "order", "multiplicity", "only-prose", "two-blocks",
                                         "duplicate-key", "compact-writer", "number-spelling", "missing-reader",
                                         "malformed-action", "hidden-comment", "html-block", "inline-details", "fence",
                                         "angle-suffix", "angle-prose"])
def test_wake_keeps_the_original_machine_block_without_a_matching_visible_list(tmp_path, difference):
    """Ids long enough that the reference would be shorter: each difference alone keeps the block."""
    from scripts.post_merge_routing import machine_block

    ids = [f"tests/test_fixture.py::case_{index}[{'p' * 150}]" for index in (1, 2)]
    prose = "Names already mentioned: " + ", ".join(ids)
    if difference == "angle-prose":  # a `<` in prose code words is no bullet's ID: unproved, keeps the block
        prose += "\nrun `<value>` before the list"
    display = ids[::-1] if difference == "order" else ids + ids[:1] if difference == "multiplicity" else ids
    machine = machine_block({"format": 1, "ids": ids, "kind": "unattributed"})
    # A multiline comment, a raw HTML block or a fence around the list's own paragraph: nothing proves it shown.
    wrap = {"hidden-comment": ("<!--\n\n", "\n\n-->"), "html-block": ("<details>\n\n", "\n\n</details>"),
            "inline-details": ("Details: <details>\n\n", "\n\nEnd </details>"),
            "fence": ("```text\n\n", "\n\n```")}.get(difference, ("", ""))
    if difference == "duplicate-key":
        machine = machine.replace('"ids":', '"ids": [], "ids":')
    elif difference == "compact-writer":  # the same record by another writer's spacing
        machine = machine.replace(", ", ",").replace(": ", ":")
    elif difference == "number-spelling":
        machine = machine.replace('"format": 1', '"format": 1.00')  # a spelling json.dumps never writes
    angle = " <outside-the-id>" if difference == "angle-suffix" else ""  # after the closing backtick: unproved
    listed = wrap[0] + "\n".join(f"- `{n}`{angle}" for n in display) + wrap[1]
    body = (prose + "\n\n" + ("" if difference == "only-prose" else listed + "\n\n")
            + (machine + "\n\n" if difference == "two-blocks" else "") + machine)
    row = _red_issue_fixture(body, bot=difference != "not-bot", action="observed" if difference == "own-observed" else "edited",
                             kind="comment" if difference == "comment" else "issue",
                             writer="91" if difference in {"own", "own-observed"} else "40")
    if difference == "missing-reader":
        row["chat_id"] = "903"
    elif difference == "malformed-action":  # a connector's stored value the view cannot hash: whole, never a crash
        row["transport"]["message"]["action"] = ["edited"]
    elif difference == "words":  # a row whose text is not the object's words (a connector's placeholder)
        row["text"] = "[GitHub structured observation: issue]\n" + body
    elif difference == "own-editor":  # The foreign bot opened the issue, but the connector names my app as its editor.
        row["transport"]["actor"] = {"platform": "github", "platform_actor_id": "40", "is_bot": True}
    elif difference == "no-identity":  # A retained dispatch may predate the connector's sending identity snapshot.
        del row["transport"]["identity"]
    elif difference == "unknown-author":  # The connector knows the object's author was a bot, but not its numeric ID.
        author = row["transport"]["message"]["original_author"]
        del author["platform_actor_id"]
        author["attribution"] = "unknown"
        del row["transport"]["message"]["raw"]["user"]["id"]
    _chat(tmp_path, row)
    shown = _wake(tmp_path, None, T0).full_text()
    assert "repeats the visible list in order" not in shown and machine in shown


@pytest.mark.parametrize("width", [2, 150])
def test_wake_removes_a_machine_list_only_where_its_reference_is_shorter(tmp_path, width):
    """The producer's own body (``issue_body``): two short ids stay whole, as the reader would be longer; the same
    list of long ids is replaced by it."""
    from scripts.post_merge_routing import issue_body

    ids = [f"tests/test_fixture.py::case_{index}[{'p' * width}]" for index in (1, 2)]
    body = issue_body({"format": 1, "ids": ids, "kind": "unattributed", "os": "linux"}, head="f" * 40,
                      run_url="https://example.test/runs/1")
    _chat(tmp_path, _red_issue_fixture(body))
    shown = _wake(tmp_path, None, T0).full_text()
    assert ("repeats the visible list in order" in shown) is (width == 150)
    assert all(shown.count(f"- `{nodeid}`") == 1 for nodeid in ids)


def test_terminals_no_chat_row_announced_reach_the_next_wake_once(tmp_path):
    """An orphan-swept child and a root whose task_done was lost write no chat row: the task
    results record them, so the wake reports them by identity — once — and an old task whose
    ``updated_at`` merely moved is never re-reported as a completion."""
    _write(tmp_path, "root1", status="running", ts=_iso(T0 - 900), updated_at=_iso(T0 - 900))
    _write(tmp_path, "kid1", status="running", ts=_iso(T0 - 800), updated_at=_iso(T0 - 800),
           parent_task_id="root1", delegation_role="subagent", description="child work")
    _write(tmp_path, "old", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 86000))
    first = _wake(tmp_path, None, T0)
    assert first.window["transitions_basis"] == "time_bootstrap"
    state = first.boundary["transitions"]
    assert set(state["inventory"]) == {"root1", "kid1", "old"}  # closed tasks can receive new review facts
    # While/after that wake: the sweep settles the child, the root settles with no task_done
    # row, and enrichment bumps the old task's updated_at. No chat row anywhere.
    _write(tmp_path, "kid1", status="failed", updated_at=_iso(T0 + 100), reason_code="orphaned_running_after_worker_restart")
    _write(tmp_path, "root1", status="completed", updated_at=_iso(T0 + 200))
    _write(tmp_path, "old", updated_at=_iso(T0 + 300), accounted_upper_bound_usd=2.0)
    second = _wake(tmp_path, first.boundary, T0 + 600)
    assert second.window["transitions_basis"] == "accepted_inventory"
    assert [(kind, offset) for kind, offset, _line in second.events] == [("task_terminal", None)] * 2
    lines = _lines(second)
    assert lines[0].startswith("- child task kid1 of root1 Failed, completion time not recorded (last updated 8 min ago)")
    assert lines[1].startswith("- task root1 Done, completion time not recorded (last updated 6 min ago)")
    assert "Recorded in task results with no chat row in this window" in second.full_text()
    assert not any("old" in line.split()[2] for line in lines)
    assert set(second.boundary["transitions"]["inventory"]) == {"root1", "kid1", "old"}
    # Accepted: the next wake finds nothing new, however often the rows are rewritten.
    _write(tmp_path, "root1", updated_at=_iso(T0 + 700))
    assert _wake(tmp_path, second.boundary, T0 + 1200).events == ()


def test_the_wake_line_of_a_helper_whose_first_coding_attempt_failed_states_only_that(tmp_path):
    """The wake reads the stored typed fact through the shared verdict: no claim about later runs, the answer or the whole work."""
    _write(tmp_path, "root1", status="running", ts=_iso(T0 - 900), updated_at=_iso(T0 - 900))
    _write(tmp_path, "kid1", status="running", ts=_iso(T0 - 800), updated_at=_iso(T0 - 800),
           parent_task_id="root1", delegation_role="subagent", description="child work")
    first = _wake(tmp_path, None, T0)
    fact = {"status": "incomplete", "reason": "initial_execution_unresolved",
            "initial_execution": {"state": "failed", "run_id": "run-1", "invocation_id": "inv-1"}}
    _write(tmp_path, "kid1", status="completed", updated_at=_iso(T0 + 100), reason_code="configured_actor_incomplete",
           outcome_axes={"execution": {"status": "degraded", "reason_code": "configured_actor_incomplete",
                                       "actor_first_terminal": fact}})
    line = _lines(_wake(tmp_path, first.boundary, T0 + 600))[0]
    assert line.startswith("- child task kid1 of root1 Done with warnings")
    assert "(First coding attempt failed.)" in line
    assert "no such run" not in line and "came without" not in line


def test_a_task_first_recorded_after_the_scan_is_new_and_a_proven_terminal_keeps_its_own_stamp(tmp_path):
    _write(tmp_path, "seed", status="running", ts=_iso(T0 - 10), updated_at=_iso(T0 - 10))
    first = _wake(tmp_path, None, T0)
    second = _wake(tmp_path, first.boundary, T0 + 600)  # prior_scan_at = T0 from here on
    assert second.events == ()
    # Created, run and settled between two wakes; its first write is in flight during the scan
    # (stamped before it, visible after): the one-scan overlap still finds it.
    _write(tmp_path, "brief", status="completed", ts=_iso(T0 + 590), updated_at=_iso(T0 + 900),
           canonical_terminal_projection_ready={"task_done_ts": _iso(T0 + 880)})
    third = _wake(tmp_path, second.boundary, T0 + 1200)
    assert _lines(third) == ["- task brief Done, 5 min ago: do brief"]  # its task_done stamp, proven
    assert "terminal:brief:" in " ".join(third.boundary["transitions"]["inventory"]["brief"])
    # Reported once: the carried key keeps the overlap from reporting it again.
    assert _wake(tmp_path, third.boundary, T0 + 1800).events == ()


def test_an_expired_card_is_a_transition_and_stays_answerable_in_the_inventory(tmp_path):
    _write(tmp_path, "asker", status="running", ts=_iso(T0 - 900), updated_at=_iso(T0 - 900), owner_quiz={
        "q1": {"quiz_id": "q1", "state": "open", "asked_at": _iso(T0 - 800), "question": "Ship it?"}})
    first = _wake(tmp_path, None, T0)
    assert first.boundary["transitions"]["inventory"] == {"asker": []}
    from ouroboros.owner_quiz import reconcile_terminal

    _write(tmp_path, "asker", status="failed", updated_at=_iso(T0 + 60))
    assert reconcile_terminal(tmp_path, "asker") == ["q1"]  # the sweep's own card leg, no chat row
    second = _wake(tmp_path, first.boundary, T0 + 600)
    kinds = [kind for kind, _offset, _line in second.events]
    assert sorted(kinds) == ["card_state", "task_terminal"]
    card = next(line for kind, _o, line in second.events if kind == "card_state")
    assert card.startswith("- owner card q1 on task asker: Unanswered · task finished")
    assert "Ship it?" in card
    assert len(second.outstanding) == 1 and "q1" in second.outstanding[0]  # still answerable
    assert "1 card closed unanswered" in second.full_text()
    # The owner answers late: that is the next transition, the expiry is not repeated.
    row = read_result(tmp_path, "asker")
    row["owner_quiz"]["q1"].update(state="answered", answered_at=_iso(T0 + 700), comment="yes")
    seed_result(tmp_path, "asker", row)
    third = _wake(tmp_path, second.boundary, T0 + 1200)
    assert [kind for kind, _o, _l in third.events] == ["card_answer"]
    assert "answered in own words: yes" in _lines(third)[0] and third.outstanding == ()


def test_a_transition_takes_the_position_of_the_row_that_announced_it_once(tmp_path):
    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 900), updated_at=_iso(T0 - 900))
    first = _wake(tmp_path, None, T0)
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 90))
    # A pre-fold acceptance_late_settlement row stays ordinary chat history, never a wake event.
    late_row = {"ts": _iso(T0 + 61), "direction": "system", "type": "acceptance_late_settlement", "task_id": "rv",
                "text": "On the reviewed version…", "card_row": "reviews", "card_row_id": "acceptance-late:rk-9"}
    summary = _summary("kid", T0 + 95)
    _chat(tmp_path, _owner("hello", T0 + 30, cmid="h"), late_row, summary, dict(summary))
    second = _wake(tmp_path, first.boundary, T0 + 600)
    assert [kind for kind, _o, _l in second.events] == ["owner_message", "task_terminal"]
    assert all(offset is not None for _k, offset, _l in second.events)  # each at its announcing row, once
    assert "no chat row in this window" not in second.full_text()
    assert "- task kid Done" in _lines(second)[1]
    assert "On the reviewed version" not in second.full_text()


def test_a_result_first_written_late_under_an_old_stamp_is_found_through_its_row(tmp_path):
    """The compatibility terminal persist may create a row after the scan with the task's
    original (older) ``ts``: its first observed identity counts, at its announcing row."""
    _write(tmp_path, "seed", status="running", ts=_iso(T0 - 10), updated_at=_iso(T0 - 10))
    second = _wake(tmp_path, _wake(tmp_path, None, T0).boundary, T0 + 600)
    _write(tmp_path, "revived", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 + 700))
    _chat(tmp_path, _summary("revived", T0 + 700))
    third = _wake(tmp_path, second.boundary, T0 + 1200)
    assert [kind for kind, offset, _l in third.events if offset is not None] == ["task_terminal"]
    assert "- task revived Done" in _lines(third)[0]


def test_an_unreadable_task_store_keeps_the_accepted_inventory(tmp_path, monkeypatch):
    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 900), updated_at=_iso(T0 - 900))
    first = _wake(tmp_path, None, T0)
    real = wake._task_window
    monkeypatch.setattr(wake, "_task_window", lambda *_args, **_kw: (_ for _ in ()).throw(OSError("busy")))
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 60))
    blind = _wake(tmp_path, first.boundary, T0 + 600)
    assert blind.boundary["transitions"] == first.boundary["transitions"]  # nothing consumed
    assert "task_results unreadable: OSError" in blind.gaps
    monkeypatch.setattr(wake, "_task_window", real)
    assert "- task kid Done" in _lines(_wake(tmp_path, blind.boundary, T0 + 1200))[0]


def test_unfinished_and_malformed_lines_are_gaps_not_silence(tmp_path):
    since = T0 - 3600
    path = _chat(tmp_path, _owner("complete", since + 1, cmid="a"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json}\n")
        handle.write(json.dumps(_owner("unfinished", since + 2, cmid="b"))[:-1])
    first = _observe(tmp_path)
    assert [line.rsplit("] ", 1)[-1] for line in _lines(first)] == ["complete"]
    assert any("jsonl_malformed" in gap for gap in first.gaps)
    ds.append(tmp_path, "chat", _owner("unfinished", since + 2, cmid="b"))
    second = _observe(tmp_path, boundary=first.boundary)
    assert [line.rsplit("] ", 1)[-1] for line in _lines(second)] == ["unfinished"]


def test_invalid_only_import_has_an_explicit_gap_and_later_sql_row_keeps_its_old_stamp(tmp_path):
    path = _chat(tmp_path)
    row = _owner("old timestamp, newly complete", T0 - 100, cmid="partial")
    path.write_text(json.dumps(row)[:-1], encoding="utf-8")
    first = wake.observe_wake(tmp_path, boundary=None, since=T0 - 500, now=T0)
    assert not first.events and first.gaps and first.boundary["upper"] > 0
    ds.append(tmp_path, "chat", row)
    second = wake.observe_wake(tmp_path, boundary=first.boundary, since=T0 + 10, now=T0 + 100)
    assert len(second.events) == 1 and second.events[0][2].endswith("newly complete")  # recorded whole, counted
    assert "1 owner message (counted, not listed" in second.full_text()
    assert second.window["basis"] == "accepted_boundary" and not second.gaps
    assert wake.observe_wake(tmp_path, boundary=second.boundary, since=T0 + 110, now=T0 + 200).events == ()


def test_pending_import_does_not_advance_an_accepted_wake_boundary(tmp_path):
    from tests._dialogue import seed

    seed(tmp_path, archives={"chat_20261016T000000.jsonl": [_owner("pending", T0 - 100)]})
    first = _observe(tmp_path)
    assert any("still importing" in gap for gap in first.gaps)
    assert "upper" not in first.boundary
    import_all(tmp_path)
    assert any(line.endswith("] pending") for _kind, _offset, line in _observe(tmp_path, boundary=first.boundary).events)


def test_human_input_is_classified_by_producer_provenance(tmp_path):
    since = T0 - 3600
    presence_chat = 2 ** 41
    block = {"quiz_id": "q9", "state": "answered", "asked_at": _iso(since), "answered_at": _iso(since + 30),
             "options": ["Keep", "Drop"], "answered_index": 0, "question": "Keep the chain?"}
    _chat(tmp_path,
          _owner("from the owner", since + 1, cmid="a"),
          {**_owner("from a correspondent", since + 2), "source": "presence:telegram", "chat_id": presence_chat,
           "transport": {"actor": {"kind": "user"}}},
          {**_owner("I opened this cycle", since + 3), "source": "presence:telegram", "chat_id": presence_chat,
           "transport": {"actor": {"kind": "proactive_initiation"}}},
          {**_owner("machine traffic", since + 4), "chat_id": -5, "source": "skill:a2a"},
          {"ts": _iso(since + 30), "direction": "system", "type": "quiz_answer", "task_id": "asker", "quiz": block},
          {**_owner("Keep", since + 30), "client_message_id": "quiz_late_answer:asker:q9"},
          {"ts": _iso(since + 40), "direction": "out", "chat_id": 1, "text": "my reply"},
          # A pre-fold late acceptance row exactly as its retired producer wrote it (``log_chat``).
          {"ts": _iso(since + 50), "direction": "system", "type": "acceptance_late_settlement", "task_id": "t1",
           "text": "Late review of an earlier revision: 2 findings", "card_row": "reviews",
           "card_row_id": "acceptance-late:rk-1"},
          {"ts": _iso(since + 60), "direction": "system", "type": "task_error", "task_id": "w1",
           "text": "⚠️ Error: RuntimeError: boom", "task_terminal_status": "failed"})
    observation = _observe(tmp_path)
    assert [kind for kind, _o, _l in observation.events] == [
        "owner_message", "correspondent_message", "card_answer", "task_error"]
    lines = _lines(observation)
    assert lines[1].startswith("- message in a place in ") and lines[1].endswith("] from a correspondent")
    assert lines[2].startswith("- owner card q9 on task asker: answered") and (
        "The owner pressed option 1 and wrote no words. The label «Keep» is the text of task asker") in lines[2]
    assert "task w1 runner failed" in lines[3]
    text = observation.full_text()
    assert "I opened this cycle" not in text and "machine traffic" not in text and "my reply" not in text
    # A pre-fold acceptance_late_settlement row is ordinary history of its chat, never a wake event.
    assert "Late review of an earlier revision" not in text


@pytest.mark.parametrize("status, origin", [("failed", "host_notice"), ("cancelled", ""),
                                           ("completed", "host_notice")])
def test_failed_inline_presence_is_visible_on_regular_wake_without_reviving_owner_turns(tmp_path, status, origin):
    from ouroboros.presence_runner import _build_task
    from ouroboros.task_results import write_task_result
    from tests.test_presence_runner import _admission, _event

    task = _build_task(_admission(), _event(), drive_root=tmp_path, staged_files=())
    assert task["_is_direct_chat"] is True
    metadata = {**task["metadata"], "presence_outcome": "deferred", "presence_result_text": "",
                "presence_work_ref": "still-running-child"}
    write_task_result(tmp_path, task["id"], status, _is_direct_chat=True, metadata=metadata,
                      terminal_origin=origin, result="Host diagnostic remains available in the task.")
    _result(tmp_path, "owner-turn", ts=T0, direct=True, status="failed")
    _chat(tmp_path, _summary(task["id"], T0 - 60, status=status), _summary("owner-turn", T0 - 30, status="failed"))
    observation = _observe(tmp_path, since=0)
    fact = next(line for line in _lines(observation) if task["id"] in line)
    assert fact.startswith(f"- Presence turn {task['id']} {status}") and "Presence outcome=deferred" in fact
    assert "get_task_result" in fact
    # The owner's own direct turn is counted, not listed: its exchange is the dialogue itself.
    assert not any("owner-turn" in line for line in _lines(observation))
    assert "1 own direct turn ended (counted, not listed" in observation.full_text()
    metadata["initiator"] = "consciousness"  # a wake's own turn is a direct turn, counted not listed
    write_task_result(tmp_path, task["id"], status, _is_direct_chat=True, metadata=metadata, terminal_origin=origin)
    assert not any(task["id"] in line for line in _lines(_observe(tmp_path, since=0)))


def test_answered_cards_of_the_window_render_their_whole_answer(tmp_path):
    since = T0 - 3600
    long_comment = "Keep the old parser.\n\nReason: " + "the migration cost is too high; " * 120 + "END-OF-COMMENT"
    block = {"quiz_id": "qown", "state": "answered", "asked_at": _iso(since + 60), "answered_at": _iso(since + 2400),
             "options": ["A", "B"], "comment": long_comment, "question": "Which parser?"}
    _chat(tmp_path, {"ts": _iso(since + 2400), "direction": "system", "type": "quiz_answer",
                     "task_id": "asker", "quiz": block})
    own = _lines(_observe(tmp_path))[0]
    assert own.startswith("- owner card qown on task asker: answered 20 min ago; asked 59 min ago; "
                          "answered in own words: Keep the old parser.")
    assert long_comment in own and "END-OF-COMMENT; question: Which parser?" in own  # whole, never clipped
    assert not any(word in own for word in ("understood", "confused", "misunderstood"))


def test_answered_card_line_renders_mixed_answers_and_missing_facts_honestly():
    now = T0
    both = wake._answered_card_line("t1", "q1", {
        "answered_at": _iso(now - 120), "asked_at": _iso(now - 240), "options": ["Go", "Stop"],
        "answered_index": 0, "comment": "but only on weekdays", "question": "Deploy?"}, now=now)
    assert both == ("- owner card q1 on task t1: answered 2 min ago; asked 4 min ago; The owner pressed option 1 "
                    "(«Go», the text of task t1) and wrote: but only on weekdays; question: Deploy?")
    bare = wake._answered_card_line("t1", "q2", {"answered_at": "not a stamp", "answered_index": 5}, now=now)
    assert bare == ("- owner card q2 on task t1: answered at an unknown time; asked at an unknown time; The owner "
                    "pressed option 6, whose label is not recorded, and wrote no words.; question: question text "
                    "unavailable")
    empty = wake._answered_card_line("t1", "q3", {"answered_at": _iso(now - 60)}, now=now)
    assert "answer text unavailable" in empty

def test_a_project_task_is_an_observed_event_not_a_wake_cause(tmp_path):
    """#1603: a project digest no longer names itself as the wake's cause; the settled
    project task reaches the scheduled wake as an observed transition, the cause line is
    the schedule, and the outstanding cards still follow the events."""
    since = T0 - 3600
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "projects.json").write_text(json.dumps({
        "projects": [{"id": "p1", "name": "System audit", "chat_id": 42, "lifecycle": "active"}],
    }), encoding="utf-8")
    _result(tmp_path, "finished", ts=since + 10, project_id="p1", description="audit completed")
    _result(tmp_path, "card-task", ts=since - 100, status="running",
            quizzes={"q1": {"state": "expired_terminal", "asked_at": _iso(since - 50),
                              "question": "Should the audit continue?"}})
    observation = _observe(tmp_path, since=since)
    assert observation.trigger == "- wake cause: the scheduled wake time; events never move it, they are listed as observed"
    assert any("finished" in line and "audit completed" in line for line in _lines(observation))
    card = observation.outstanding[0]
    assert card.startswith("- owner card q1 on task card-task: Unanswered · task finished")
    text = observation.full_text()
    assert text.index(observation.trigger) < text.index("Outstanding owner cards (1):") < text.index(card)


def test_trigger_stays_first_when_task_results_are_unreadable(tmp_path, monkeypatch):
    def broken(*_args, **_kw):
        raise OSError("broken task store")

    monkeypatch.setattr(wake, "_task_window", broken)
    observation = _observe(tmp_path, since=T0 - 1)
    assert observation.trigger == "- wake cause: the scheduled wake time; events never move it, they are listed as observed"
    assert observation.gaps == ("task_results unreadable: OSError",)
    assert observation.full_text().split("\n")[1:] == [
        "- wake cause: the scheduled wake time; events never move it, they are listed as observed",
        "Observation coverage: chat log bytes 0–0 (empty chain); task results: unreadable, the accepted "
        "inventory is kept for the next wake; gaps: task_results unreadable: OSError"]


def test_render_substitutes_every_placeholder_and_keeps_every_event(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "prompts").mkdir(parents=True)
    (repo / "prompts" / "CONSCIOUSNESS.md").write_text(
        (REPO / "prompts" / "CONSCIOUSNESS.md").read_text(encoding="utf-8"), encoding="utf-8")
    for index in range(15):
        _result(tmp_path, f"t{index:02d}", ts=T0 - 100 + index)
    _chat(tmp_path, *[_summary(f"t{index:02d}", T0 - 100 + index) for index in range(15)])
    observation = _observe(tmp_path, since=T0 - 5400)
    text = wake.render_wake_message(
        repo, drive_root=tmp_path, reason="heartbeat", last_wake_at=T0 - 5400, now=T0,
        level="act", disabled_tools=["toggle_evolution", "request_restart"], spent_usd=4.0, daily_usd=20.0,
        running=1, max_tasks=2, interval=3300, events=observation.full_text())
    for key in wake.PLACEHOLDERS:
        assert "{" + key + "}" not in text, key
    opening = (repo / "prompts/CONSCIOUSNESS.md").read_text(encoding="utf-8").split("\n\n", 1)[0]
    assert text.startswith(opening + "\n\n"), "the actual prompt's complete opening reaches the consumer"
    assert "1 h 30 min ago" in text and "autonomy: Acts — Also acts on its own:" in text
    assert "toggle_evolution, request_restart" in text
    assert "allowance known spend (last 24 h): 4.00 / 20.00 USD" in text and "own tasks: 1/2" in text
    assert "next interval: 3300 s" in text
    assert "previous_wake" in wake.PLACEHOLDERS and "- previous wake: none" in text
    assert "- wake cause: the scheduled wake time; events never move it, they are listed as observed" in text
    assert text.count("- task t") == 15 and "more; see" not in text  # every terminal stays an event
    quiet = wake.render_wake_message(
        repo, drive_root=tmp_path / "empty", reason="heartbeat", last_wake_at=0.0, now=T0, level="full",
        disabled_tools=[], spent_usd=None, daily_usd=0, running=0, max_tasks=0, interval=900,
        events=_observe(tmp_path / "empty", since=T0 + 1).full_text())
    assert "no wake since this process started" in quiet and "wake cause: the scheduled wake time" in quiet
    assert "unavailable tools: none" in quiet and "allowance known spend (last 24 h): unknown / 0.00 USD" in quiet
    assert "Also its own code, its settings and connecting new places." in quiet


def test_render_survives_a_missing_template_and_an_unreadable_task_store(tmp_path):
    (tmp_path / "task_results").mkdir()
    (tmp_path / "task_results" / "broken.json").write_text("{not json", encoding="utf-8")
    text = wake.render_wake_message(
        tmp_path / "no-repo", drive_root=tmp_path, reason="heartbeat", last_wake_at=0.0, now=T0, level="act",
        disabled_tools=[], spent_usd=0.0, daily_usd=20.0, running=0, max_tasks=2, interval=3300,
        events=_observe(tmp_path, since=T0 - 1).full_text())
    assert text.startswith("[Wake-up · heartbeat]") and "{" not in text


def test_template_parameters_and_the_explicitly_retained_lookahead():
    template = (REPO / "prompts" / "CONSCIOUSNESS.md").read_text(encoding="utf-8")
    import re

    assert set(re.findall(r"\{([a-z_]+)\}", template)) == set(wake.PLACEHOLDERS)
    # The owner chose to retain this exact tested hint in the first delivery. Other prose's meaning
    # belongs to review; render_substitutes above tests delivery rather than a second copy of that prose.
    assert "If you cannot say from something recent when your human is next expected by someone, look before you finish." in template
    assert "what you heard and did" in (REPO / "prompts/FOCUS.md").read_text(encoding="utf-8")


# --- the server projection --------------------------------------------------------


@pytest.fixture
def describe(monkeypatch):
    import server
    from ouroboros import consciousness_view

    holder = {}
    monkeypatch.setattr(consciousness_view, "time", SimpleNamespace(time=lambda: wake._parse_iso("2027-01-15T12:00:00Z")))
    monkeypatch.setattr(server, "_consciousness", SimpleNamespace(status_snapshot=lambda: dict(holder)))
    monkeypatch.setattr(server, "_supervisor_ready", SimpleNamespace(is_set=lambda: True))
    return lambda snapshot, enabled=True: (holder.clear(), holder.update(snapshot), server._describe_bg_consciousness_state(enabled))[2]


BASE = {"enabled": True, "level": "act", "next_wake_at": "2027-01-15T12:30:00+00:00",
        "last_wake_at": "", "last_wake_task_id": "", "last_wake_outcome": "", "last_error": "",
        "spent_24h_usd": 1.0, "daily_usd": 20.0, "allowance_resets_at": "", "tasks_running": 0, "max_tasks": 2,
        "live_wake_task_id": ""}


def test_projection_names_every_honest_status(describe):
    import server

    assert describe(BASE, enabled=False)["status"] == "disabled"
    assert describe(BASE, enabled=False)["enabled"] is False  # the caller's flag, not the snapshot's
    sleeping = describe(BASE)
    # The time is the server's, and the sentence names that zone (a UTC server is not the reader's morning).
    assert sleeping["status"] == "sleeping" and sleeping["detail"] == (
        f"Sleeping until {server._clock_of(BASE['next_wake_at'])}.")
    assert sleeping["next_wake_at"] == BASE["next_wake_at"] and sleeping["enabled"] is True
    # #1603: no early wake exists, so even a stale snapshot key is never rendered as one.
    stale = describe({**BASE, "pending_reason": "task_finished:a:completed"})
    assert "Early wake" not in stale["detail"] and stale["detail"] == sleeping["detail"]
    thinking = describe({**BASE, "live_wake_task_id": "wake0001"})
    assert thinking["status"] == "thinking" and "wake0001" in thinking["detail"]
    unread = describe({**BASE, "last_wake_outcome": "skipped:owner_chat_unknown", "last_error": "runtime state unavailable"})
    assert unread["status"] == "owner_chat_unknown"  # unknown, never "no chat yet": a known empty slot wakes in Main
    assert unread["detail"].startswith("The owner chat could not be read (runtime state unavailable); retry ")
    exhausted = describe({**BASE, "last_wake_outcome": "skipped:allowance_exhausted", "spent_24h_usd": 21.5,
                          "allowance_resets_at": "2027-01-15T18:00:00+00:00",
                          "next_wake_at": "2027-01-15T18:00:00+00:00"})  # a real skip waits no sooner than its reset
    assert exhausted["status"] == "allowance_exhausted"
    assert "$21.50 of $20.00" in exhausted["detail"] and server._clock_of("2027-01-15T18:00:00+00:00") in exhausted["detail"]
    assert "at least" not in exhausted["detail"] and "degraded" not in exhausted["detail"]
    # PLAN 5.5: an unmetered or quarantined ledger makes the number a floor, and the status says so.
    floor = describe({**BASE, "last_wake_outcome": "skipped:allowance_exhausted", "spent_24h_usd": 21.5,
                      "unknown_unmetered": 2, "integrity_degraded": True})
    assert "at least $21.50 of $20.00" in floor["detail"] and "ledger integrity degraded" in floor["detail"]
    unknown = describe({**BASE, "last_wake_outcome": "skipped:allowance_unknown", "last_error": "OSError: ledger"})
    assert unknown["status"] == "allowance_unknown" and "OSError: ledger" in unknown["detail"]
    rejected = describe({**BASE, "last_wake_outcome": "rejected:budget_exhausted"})
    assert rejected["status"] == "wake_rejected" and "budget_exhausted" in rejected["detail"]
    failed = describe({**BASE, "last_wake_outcome": "failed", "last_error": "wake-up w1 failed in its runner"})
    assert failed["status"] == "wake_failed" and "backing off" in failed["detail"]
    done = describe({**BASE, "last_wake_outcome": "done", "last_wake_at": "2027-01-15T11:35:00+00:00"})
    assert done["status"] == "sleeping"


def test_projection_without_a_constructed_clock_says_why_and_is_never_running(monkeypatch):
    import server

    monkeypatch.setattr(server, "_consciousness", None)
    monkeypatch.setattr(server, "_supervisor_error", None)
    starting = server._describe_bg_consciousness_state(True)
    assert starting["status"] == "starting" and starting["detail"] == "Waits for Ouroboros to finish starting."
    assert starting["enabled"] is None and starting["saved_enabled"] is True
    monkeypatch.setattr(server, "_supervisor_error", "Supervisor init failed: boom")
    failed = server._describe_bg_consciousness_state(True)
    assert failed["status"] == "stopped" and failed["detail"].endswith("Restart Ouroboros.")
    assert failed["enabled"] is None and failed["saved_enabled"] is True
    assert server._describe_bg_consciousness_state(False)["status"] == "disabled"


def test_render_substitutes_placeholders_in_one_pass(tmp_path):
    """A task title that happens to contain "{daily_usd}" is a fact, not a placeholder."""
    since = T0 - 3600
    repo = tmp_path / "repo"
    (repo / "prompts").mkdir(parents=True)
    (repo / "prompts" / "CONSCIOUSNESS.md").write_text("spent {spent_usd} / {daily_usd}; events: {events}", encoding="utf-8")
    _result(tmp_path, "odd01", ts=since + 10, status="completed", cost=0.1, description="check {daily_usd} later")
    _chat(tmp_path, _summary("odd01", since + 10))
    events = _observe(tmp_path, since=since).full_text()
    text = wake.render_wake_message(repo, drive_root=tmp_path, reason="heartbeat", last_wake_at=since, now=T0, level="act",
                                    disabled_tools=[], spent_usd=1.0, daily_usd=20.0, running=0, max_tasks=2,
                                    interval=900, events=events)
    assert text.startswith("spent 1.00 / 20.00;") and "check {daily_usd} later" in text
    floor = wake.render_wake_message(repo, drive_root=tmp_path, reason="heartbeat", last_wake_at=since, now=T0, level="act",
                                     disabled_tools=[], spent_usd=1.0, daily_usd=20.0, running=0, max_tasks=2,
                                     interval=900, events=events, spent_is_floor=True)
    assert floor.startswith("spent at least 1.00 / 20.00;")


def test_new_result_with_old_timestamps_and_no_chat_row_is_observed_once(tmp_path):
    first = _wake(tmp_path, None, T0)
    _write(tmp_path, "late-write", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 80000))
    second = _wake(tmp_path, first.boundary, T0 + 600)
    assert [(kind, offset) for kind, offset, _ in second.events] == [("task_terminal", None)]
    assert "late-write Done" in second.full_text()
    assert _wake(tmp_path, second.boundary, T0 + 1200).events == ()


def test_partial_old_inventory_upgrades_with_explicit_coverage_gap(tmp_path):
    _write(tmp_path, "old", status="completed", ts=_iso(T0 - 86400))
    boundary = _wake(tmp_path, None, T0).boundary
    boundary["transitions"] = {"version": 1, "inventory": {}, "observed": [], "scan_at": _iso(T0)}
    second = _wake(tmp_path, boundary, T0 + 600)
    assert second.window["transitions_basis"] == "partial_inventory_upgrade"
    assert second.gaps and "task old Done" in second.full_text()
    assert _wake(tmp_path, second.boundary, T0 + 1200).events == ()


def test_wake_scan_reads_each_result_and_project_registry_once(tmp_path, monkeypatch):
    from collections import Counter
    from ouroboros import projects_registry as projects, store, task_store

    total = 240
    for index in range(total):
        _write(tmp_path, f"t{index:04d}", status="completed", ts=_iso(T0 - 10), updated_at=_iso(T0 - 10), project_id="p1")
    reads, project_reads = Counter(), []
    real_decode, real_body = task_store._decode, store.Txn.body_text

    def decode(*args):  # every body the scan decodes, by task
        rows = real_decode(*args)
        for row in rows:
            reads[row["task_id"]] += 1
        return rows

    def body_text(self, task_id):
        reads[task_id] += 1
        return real_body(self, task_id)

    monkeypatch.setattr(task_store, "_decode", decode)
    monkeypatch.setattr(store.Txn, "body_text", body_text)
    monkeypatch.setattr(projects, "list_reserved_projects", lambda _root: project_reads.append(True) or [
        {"id": "p1", "name": "Project", "chat_id": 42, "lifecycle": "active"}])
    observed = _wake(tmp_path, None, T0)
    assert len(observed.events) == total
    assert len(reads) == total and set(reads.values()) == {1}
    assert project_reads == [True]


def test_first_wake_uses_late_publication_when_old_readiness_debt_remains(tmp_path):
    _write(tmp_path, "late", status="failed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 10),
           canonical_terminal_projection_ready={"task_done_ts": _iso(T0 - 86400)},
           canonical_terminal_projection={"written_at": _iso(T0 - 10)},
           terminal_time={"occurred_at": _iso(T0 - 86400), "source": "executor_terminal"})
    first = _wake(tmp_path, None, T0)
    assert len(first.events) == 1 and first.events[0][0] == "task_terminal"
    assert "task late Failed" in first.events[0][2]
    assert _wake(tmp_path, first.boundary, T0 + 600).events == ()


def test_projection_discloses_parked_wake_and_unknown_outcome(describe):
    for outcome in ("paused", "pausing"):
        value = describe({**BASE, "last_wake_outcome": outcome, "tasks_running": 1})
        assert value["status"] == "wake_paused"
        assert outcome in value["detail"] and "returned while" in value["detail"]
        assert value["tasks_running"] == 1
    completed_since = describe({**BASE, "last_wake_outcome": "paused", "tasks_running": 0})
    assert "still occupies" not in completed_since["detail"] and completed_since["tasks_running"] == 0
    unknown = describe({**BASE, "last_wake_outcome": "unknown"})
    assert unknown["status"] == "wake_outcome_unknown" and "unconfirmed" in unknown["detail"]


def test_narrow_task_window_equals_full_scan_and_reads_only_selected_bodies(tmp_path, monkeypatch):
    from ouroboros import task_store, task_results

    for tid, status in (("unchanged", "completed"), ("settling", "running"), ("changed", "completed"),
                        ("chat-addressed", "running"), ("open-card", "running")):
        _write(tmp_path, tid, status=status, ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    _write(tmp_path, "open-card", owner_quiz={"q": {"state": "open", "question": "Still open?"}})
    first = _wake(tmp_path, None, T0)
    # Backdated changes and newly inserted results must still be selected.
    _write(tmp_path, "settling", status="completed", updated_at=_iso(T0 - 600))
    _write(tmp_path, "changed", owner_quiz={"closed": {"state": "closed", "question": "Old?",
                                                     "closed_at": _iso(T0 - 600)}})
    _write(tmp_path, "new-old-date", status="failed", ts=_iso(T0 - 900), updated_at=_iso(T0 - 900))
    _chat(tmp_path, _summary("chat-addressed", T0 + 10))
    selected = []
    original_decode = task_store._decode
    def decode(*args):
        rows = original_decode(*args)
        selected.extend(row["task_id"] for row in rows)
        return rows
    monkeypatch.setattr(task_store, "_decode", decode)
    narrow = _wake(tmp_path, first.boundary, T0 + 60)
    assert set(selected) == {"settling", "changed", "new-old-date", "open-card", "chat-addressed"}
    assert len(selected) == 5

    def full(root, _prior, _chat):
        rows = task_results.list_task_results(root, strict=True)
        with task_store.open_store(root, write=False) as txn:
            signatures = {tid: list(stamp) for tid, stamp in txn.write_seqs().items()}
        return rows, signatures, {}
    monkeypatch.setattr(wake, "_task_window", full)
    reference = _wake(tmp_path, first.boundary, T0 + 60)
    assert narrow == reference
    assert narrow.source_bytes() == reference.source_bytes()
    assert narrow.full_text() == reference.full_text()


def test_the_question_read_walks_no_task_row_and_keeps_an_underived_flag_unknown(tmp_path, monkeypatch):
    """The question read is two indexed arms, so a wake no longer walks every task row for it: each SCAN or SEARCH
    of the plan of the statement the wake itself sends, on a store the ordinary writers built (their derivation keeps
    ``tasks_underived_flags``), names an index. An unchanged row is read for its flag alone: 1 and NULL (an older
    writer's row, not derived yet: unknown is never absence) are selected, 0 is not."""
    import contextlib

    from ouroboros import task_store

    for tid in ("asked", "plain", "old-writer"):
        _write(tmp_path, tid, status="completed", ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    _write(tmp_path, "asked", owner_quiz={"q": {"state": "open", "question": "Still open?"}})
    first = _wake(tmp_path, None, T0)
    with task_store.open_store(tmp_path, write=True) as txn:  # as a body older than the column leaves its row
        txn.conn.execute("UPDATE tasks SET has_owner_questions=NULL WHERE task_id='old-writer'")
    with task_store.open_store(tmp_path, write=False) as txn:
        flags = dict(txn.conn.execute("SELECT task_id, has_owner_questions FROM tasks"))
    assert flags == {"asked": 1, "plain": 0, "old-writer": None}
    prior, _chain = wake.accepted_transitions(tmp_path, first.boundary)
    executed, opened = [], task_store.open_store

    @contextlib.contextmanager
    def traced(root, **kwargs):  # the statements the wake's own read sends, as SQLite runs them
        with opened(root, **kwargs) as txn:
            txn.conn.set_trace_callback(executed.append)
            try:
                yield txn
            finally:
                txn.conn.set_trace_callback(None)

    monkeypatch.setattr(task_store, "open_store", traced)
    rows, _signatures, retained = wake._task_window(tmp_path, prior, [])
    assert {row["task_id"] for row in rows} == {"asked", "old-writer"} and set(retained) == {"plain"}
    asked = [sql for sql in executed if "has_owner_questions" in sql]
    with opened(tmp_path, write=False) as txn:
        plan = [row[3] for sql in asked for row in txn.conn.execute("EXPLAIN QUERY PLAN " + sql)]
    walks = [line for line in plan if line.startswith(("SCAN", "SEARCH"))]
    assert asked and walks and all("INDEX" in line for line in walks), (asked, plan)


def test_boundary_without_signatures_reads_once_then_preserves_inventory(tmp_path, monkeypatch):
    from ouroboros import task_store
    _write(tmp_path, "old", status="completed", ts=_iso(T0 - 10), updated_at=_iso(T0 - 10))
    first = _wake(tmp_path, None, T0)
    first.boundary["transitions"].pop("signatures")
    selected = []
    original = task_store._decode
    def decode(*args):
        rows = original(*args)
        selected.extend(row["task_id"] for row in rows)
        return rows
    monkeypatch.setattr(task_store, "_decode", decode)
    second = _wake(tmp_path, first.boundary, T0 + 60)
    assert selected == ["old"] and second.events == ()
    selected.clear()
    third = _wake(tmp_path, second.boundary, T0 + 120)
    assert selected == [] and third.events == ()
    assert third.boundary["transitions"]["inventory"] == first.boundary["transitions"]["inventory"]


# --- the accepted transition chain: a base and exact changes beside the observation ---


def _bind(root, observation, task_id):
    """Bind ``observation`` under the wake ``task_id`` as its carrier does: ``(accepted boundary, task)``."""
    task = {"id": task_id, "metadata": {}}
    return wake.bind_wake_observation(root, task, observation, lambda events: events), task


def _source_header(root, task):
    from ouroboros.artifacts import read_actor_source_bytes

    source = task["metadata"][wake.WAKE_OBSERVATION_KEY]["source"]
    return read_actor_source_bytes(root, source["task_id"], source).splitlines()[0]


def test_the_source_header_stays_small_and_the_next_wake_reads_the_whole_state_from_the_chain(tmp_path, monkeypatch):
    """However many tasks the store holds, the wake source keeps a small header: no inventory, no signatures, its
    boundary naming the chain link. The next wake reads the complete accepted state from that link: a known key is not
    fresh, a new one is, an unchanged task keeps its key without its body being read, and the text is the one the same
    state gives inline."""
    from ouroboros import task_store
    from ouroboros.consciousness_transitions import read_chain

    for index in range(300):
        _write(tmp_path, f"old{index:03d}", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 86400))
    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    first = _wake(tmp_path, None, T0)
    accepted, task = _bind(tmp_path, first, "wake-a")
    header = _source_header(tmp_path, task)
    assert len(header) < 2048 < len(json.dumps(first.boundary["transitions"]))  # what the header no longer carries
    assert b'"inventory"' not in header and b'"signatures"' not in header
    assert json.loads(header)["boundary"]["transition_chain"] == accepted["transition_chain"]
    assert "transitions" not in accepted
    assert read_chain(tmp_path, accepted["transition_chain"]).state == first.boundary["transitions"]
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 100))  # a known task's new terminal
    _write(tmp_path, "late", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 86400))  # new, old stamps
    decoded, original = [], task_store._decode

    def decode(*args):
        rows = original(*args)
        decoded.extend(row["task_id"] for row in rows)
        return rows

    monkeypatch.setattr(task_store, "_decode", decode)
    second = _wake(tmp_path, accepted, T0 + 600)
    assert second.window["transitions_basis"] == "accepted_inventory" and not second.gaps
    assert sorted(decoded) == ["kid", "late"]  # the 300 unchanged tasks keep their keys unread
    assert sorted(line.split()[2] for line in _lines(second)) == ["kid", "late"]
    assert second.boundary["transitions"]["inventory"]["old000"] == first.boundary["transitions"]["inventory"]["old000"]
    inline = _wake(tmp_path, first.boundary, T0 + 600)
    assert second.events == inline.events and second.full_text() == inline.full_text()


def test_changes_read_back_as_the_newest_state_and_a_base_comes_when_they_reach_the_base(tmp_path):
    """A base, then exact changes (a task added, one changed, one gone as ``null``) read back as the newest whole state.
    The change that would bring the chain's changes, each counted as at least one block, to its base's bytes is written
    as a new base, so reading a chain never costs more than two bases. A window that changes nothing writes no file."""
    from ouroboros import consciousness_transitions as ct

    directory = tmp_path / ct.CHAIN_REL
    inventory = {f"t{index:04d}": [f"terminal:t{index:04d}:completed:{index:016x}"] for index in range(200)}
    state = {"version": ct.TRANSITIONS_VERSION, "scan_at": _iso(T0), "inventory": inventory,
             "signatures": {task: [index, _iso(T0 - index)] for index, task in enumerate(inventory)}}
    chain = ct.read_chain(tmp_path, ct.bind_link(tmp_path, None, state))
    data = (directory / f"{chain.link}.json").read_bytes()
    assert chain.state == state and len(chain.names) == 1 and chain.change_bytes == 0
    assert hashlib.sha256(data).hexdigest() == chain.link and data == json.dumps(
        {**state, "version": 3}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    files = sorted(directory.iterdir())
    assert ct.bind_link(tmp_path, chain, {**state, "scan_at": _iso(T0 + 60)}) == {"version": 3, "link": chain.link}
    assert sorted(directory.iterdir()) == files  # nothing changed: no file, the same link
    changes = -(-chain.base_bytes // ct.BLOCK_BYTES) - 1  # each counted as one block, together below the base
    assert changes >= 2
    kinds, parent = [], chain.link
    for step in range(1, changes + 2):
        added, gone = f"n{step:04d}", f"t{step:04d}"
        state = {**state, "scan_at": _iso(T0 + step),
                 "inventory": {**{k: v for k, v in state["inventory"].items() if k != gone}, added: []},
                 "signatures": {**{k: v for k, v in state["signatures"].items() if k != gone}, added: [step, _iso(T0)],
                                "t0199": [1000 + step, _iso(T0 + step)]}}
        chain = ct.read_chain(tmp_path, ct.bind_link(tmp_path, chain, state))
        assert chain.state == state and chain.change_bytes < chain.base_bytes
        kinds.append("base" if len(chain.names) == 1 else "change")
        if step == 1:
            record = json.loads((directory / f"{chain.link}.json").read_bytes())
            assert record["parent"] == parent and record["inventory"] == {added: [], gone: None}
            assert record["signatures"] == {added: [step, _iso(T0)], gone: None, "t0199": [1001, _iso(T0 + 1)]}
    assert kinds == ["change"] * changes + ["base"]


def test_a_previous_form_boundary_reads_its_source_and_its_wake_writes_a_base(tmp_path):
    """A boundary an older body accepted names its state in the wake source's header (``transitions.source_ref``):
    the next wake reads it there with the result the same state gives inline, and writes a base of the chain."""
    from ouroboros.chat_chain import retain_memory_source
    from ouroboros.consciousness_transitions import CHAT_BOUNDARY_KEYS, read_chain

    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    _write(tmp_path, "old", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 86400))
    first = _wake(tmp_path, None, T0)
    header = {"kind": "wake_observation", "captured_at": first.captured_at, "window": first.window,
              "gaps": list(first.gaps), "composition": first.counts(), "trigger": first.trigger, "boundary": first.boundary}
    data = (json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    source = retain_memory_source(SimpleNamespace(drive_root=tmp_path, task_id="wake-old"), "wake_observation", data,
                                  extension="jsonl")
    previous = {**{key: first.boundary[key] for key in (*CHAT_BOUNDARY_KEYS, "memory") if key in first.boundary},
                "transitions": {"version": 2, "source_ref": source}, "task_id": "wake-old",
                "captured_at": first.captured_at}
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 100))
    upgraded, inline = _wake(tmp_path, previous, T0 + 600), _wake(tmp_path, first.boundary, T0 + 600)
    assert upgraded.window["transitions_basis"] == "accepted_inventory" and not upgraded.gaps
    assert upgraded.events == inline.events and upgraded.full_text() == inline.full_text()
    accepted, _task = _bind(tmp_path, upgraded, "wake-new")
    chain = read_chain(tmp_path, accepted["transition_chain"])
    assert len(chain.names) == 1 and chain.state == upgraded.boundary["transitions"]  # a base of the whole state
    assert _wake(tmp_path, accepted, T0 + 1200).events == ()


@pytest.mark.parametrize("fault", ["missing", "foreign_bytes"])
def test_an_accepted_link_that_cannot_be_read_is_a_disclosed_gap_and_offers_no_boundary(tmp_path, fault):
    """A link that is gone, or holds other bytes than its name, is the unreadable source: the gap is named, no
    boundary is offered and nothing is guessed by time. The same link intact reads and advances."""
    from ouroboros.consciousness_transitions import CHAIN_REL

    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    accepted, _task = _bind(tmp_path, _wake(tmp_path, None, T0), "wake-a")
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 100))
    healthy = _wake(tmp_path, accepted, T0 + 600)
    assert healthy.boundary is not None and not healthy.gaps and "- task kid Done" in _lines(healthy)[0]
    link = tmp_path / CHAIN_REL / f"{accepted['transition_chain']['link']}.json"
    if fault == "missing":
        link.unlink()
    else:
        link.write_bytes(b'{"inventory":{},"signatures":{},"version":3}')
    blind = _wake(tmp_path, accepted, T0 + 600)
    assert blind.boundary is None and blind.window["transitions_basis"] == "unreadable_transition_source"
    assert any(gap.startswith("unreadable_transition_source: ") for gap in blind.gaps)
    assert "accepted inventory source unreadable; boundary unchanged" in blind.full_text()
    assert _bind(tmp_path, blind, "wake-b")[0] is None


@pytest.mark.parametrize("fault", ["write", "readback"])
def test_a_link_that_cannot_be_written_or_read_back_is_a_source_error_and_accepts_nothing(tmp_path, monkeypatch, fault):
    """The link is written before the source; when it cannot be written, or reads back other bytes, the wake keeps its
    full input and accepts no boundary (``source_error``), as when its source cannot be bound."""
    from ouroboros import consciousness_transitions as ct

    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    accepted, _task = _bind(tmp_path, _wake(tmp_path, None, T0), "wake-a")
    assert accepted is not None and "transition_chain" in accepted
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 100))
    real = ct.write_bytes_atomic

    def write(path, data, *, fsync=False):
        if fault == "write":
            raise OSError("disk full")
        real(path, data + b" ", fsync=fsync)  # other bytes than the ones written

    monkeypatch.setattr(ct, "write_bytes_atomic", write)
    refused, task = _bind(tmp_path, _wake(tmp_path, accepted, T0 + 600), "wake-b")
    facts = task["metadata"][wake.WAKE_OBSERVATION_KEY]
    assert refused is None and "source" not in facts
    assert facts["source_error"] == ("OSError: disk full" if fault == "write"
                                     else "ValueError: transition link readback mismatch")


def test_reading_the_accepted_chain_removes_every_other_file_and_an_unreadable_chain_removes_nothing(tmp_path):
    """Once a wake has read its accepted chain it removes what no boundary will name: a link of a wake whose boundary
    was never accepted, the lineage before the newest base, a leftover temporary file; the chain's own links stay. A
    chain that cannot be read removes nothing."""
    from ouroboros import consciousness_transitions as ct

    directory = tmp_path / ct.CHAIN_REL
    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    accepted, _task = _bind(tmp_path, _wake(tmp_path, None, T0), "wake-a")
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 100))
    unaccepted, _task = _bind(tmp_path, _wake(tmp_path, accepted, T0 + 600), "wake-b")  # its terminal never came
    (directory / ".leftover.json.tmp").write_bytes(b"partial")
    kept = {f"{accepted['transition_chain']['link']}.json"}
    stray = {f"{unaccepted['transition_chain']['link']}.json", ".leftover.json.tmp"}
    assert {path.name for path in directory.iterdir()} == kept | stray
    blind = _wake(tmp_path, {**accepted, "transition_chain": {"version": 3, "link": "f" * 64}}, T0 + 600)
    assert blind.boundary is None and {path.name for path in directory.iterdir()} == kept | stray
    again = _wake(tmp_path, accepted, T0 + 600)
    assert not again.gaps and again.boundary is not None and {path.name for path in directory.iterdir()} == kept
    base = ct.bind_link(tmp_path, None, again.boundary["transitions"])  # a newer base, as after a previous-form boundary
    _wake(tmp_path, {**accepted, "transition_chain": base}, T0 + 1200)
    assert {path.name for path in directory.iterdir()} == {f"{base['link']}.json"}


def test_the_export_for_an_older_body_writes_the_previous_form_it_reads_with_the_same_state(tmp_path, monkeypatch):
    """Before a switch to a body without the chain reader, the accepted chain is written back as the wake source a
    previous-form boundary names: the reader of that form (the code the older body runs) gets the state the chain
    assembles, and the boundary names no chain. A previous-form boundary, or none, has nothing to export."""
    from ouroboros import consciousness_transitions as ct
    from ouroboros.consciousness import OBSERVATION_STATE_KEY
    from supervisor import state as runtime_state

    store = {}
    monkeypatch.setattr(runtime_state, "load_state", lambda: dict(store))
    monkeypatch.setattr(runtime_state, "update_state", lambda mutator, **_kw: mutator(store) or dict(store))
    assert ct.export_for_older_body(tmp_path) == {"status": "nothing_to_export"}
    for index in range(60):  # a base above one block, so the next window is a change
        _write(tmp_path, f"old{index:02d}", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 86400))
    _write(tmp_path, "kid", status="running", ts=_iso(T0 - 600), updated_at=_iso(T0 - 600))
    accepted, _task = _bind(tmp_path, _wake(tmp_path, None, T0), "wake-a")
    _write(tmp_path, "kid", status="completed", updated_at=_iso(T0 + 100))
    accepted, _task = _bind(tmp_path, _wake(tmp_path, accepted, T0 + 600), "wake-b")
    chain = ct.read_chain(tmp_path, accepted["transition_chain"])
    assert len(chain.names) == 2  # a base and one change
    store[OBSERVATION_STATE_KEY] = accepted
    assert ct.export_for_older_body(tmp_path)["status"] == "exported"
    older = store[OBSERVATION_STATE_KEY]
    assert "transition_chain" not in older and older["transitions"]["version"] == 2
    assert older == {**{key: value for key, value in accepted.items() if key != "transition_chain"},
                     "transitions": {"version": 2, "source_ref": older["transitions"]["source_ref"]}}
    assert ct.read_source_transitions(tmp_path, older) == chain.state
    from ouroboros.artifacts import read_actor_source_bytes

    header = json.loads(read_actor_source_bytes(tmp_path, older["task_id"],
                                               older["transitions"]["source_ref"]).splitlines()[0])
    assert "knowledge" in header["boundary"]
    assert header["boundary"]["knowledge"] == accepted["knowledge"]
    assert ct.export_for_older_body(tmp_path) == {"status": "nothing_to_export"}
    _write(tmp_path, "late", status="completed", ts=_iso(T0 - 86400), updated_at=_iso(T0 - 86400))
    through_source, through_chain = _wake(tmp_path, older, T0 + 1200), _wake(tmp_path, accepted, T0 + 1200)
    assert through_source.full_text() == through_chain.full_text() and "- task late Done" in _lines(through_source)[0]


def test_wake_observes_standalone_host_notices_coalesces_machine_repeats_and_keeps_source_lossless(tmp_path):
    """Background Consciousness wakes observe standalone System rows (without requiring 'role' or a
    hardcoded allowlist), coalesce identical machine repeats in full_text(), keep signed/distinct
    rows individual, preserve every raw occurrence in source_bytes(), and never replay pre-boundary rows."""
    from ouroboros import host_notice
    from ouroboros.dialogue_store import append as ds_append

    drift_1 = host_notice.notice("worker_checkout_drift", step="restart", details="state baseline 6fbb, observed cc93")
    drift_2 = host_notice.notice("worker_checkout_drift", step="restart", details="state baseline 7f60, observed cc93")
    # Pre-boundary notice must never replay after upgrade:
    ds_append(tmp_path, "chat", {"ts": _iso(T0 - 300), "direction": "system", "chat_id": 1,
                                 "type": "worker_readiness_notice", "task_id": "", "text": "Pre-boundary drift.",
                                 "notice": drift_1})
    first_obs = _wake(tmp_path, None, T0)
    accepted, _task = _bind(tmp_path, first_obs, "wake-0")

    # Post-boundary rows: 3 interleaved identical drift_1, 1 distinct drift_2, 2 identical reminders,
    # 1 unknown future standalone host notice, and 1 card_row=True (excluded):
    post_rows = [
        {"ts": _iso(T0 + 10), "direction": "system", "chat_id": 1, "type": "worker_readiness_notice",
         "task_id": "", "text": "Recorded commit could not be compared.", "notice": drift_1},
        {"ts": _iso(T0 + 20), "direction": "in", "chat_id": 1, "text": "owner hello"},
        {"ts": _iso(T0 + 30), "direction": "system", "chat_id": 1, "type": "worker_readiness_notice",
         "task_id": "", "text": "Recorded commit could not be compared.", "notice": drift_1},
        {"ts": _iso(T0 + 40), "direction": "system", "chat_id": 1, "type": "worker_readiness_notice",
         "task_id": "", "text": "Recorded commit could not be compared.", "notice": drift_2},
        {"ts": _iso(T0 + 50), "direction": "system", "chat_id": 1, "type": "worker_readiness_notice",
         "task_id": "", "text": "Recorded commit could not be compared.", "notice": drift_1},
        {"ts": _iso(T0 + 60), "direction": "system", "role": "system", "chat_id": 1, "type": "reminder",
         "task_id": "", "text": "Reminder · Ouroboros · check status"},
        {"ts": _iso(T0 + 70), "direction": "system", "role": "system", "chat_id": 1, "type": "reminder",
         "task_id": "", "text": "Reminder · Ouroboros · check status"},
        {"ts": _iso(T0 + 80), "direction": "system", "chat_id": 1, "type": "future_standalone_notice",
         "task_id": "", "text": "Future host event visible automatically"},
        {"ts": _iso(T0 + 85), "direction": "system", "chat_id": 1, "type": "steer_not_delivered",
         "task_id": "t-steer", "text": "Your steering message could not be delivered"},
        {"ts": _iso(T0 + 88), "direction": "system", "chat_id": 1, "type": "task_not_started",
         "task_id": "t-unstarted", "text": "Budget exhausted so this task did not start"},
        {"ts": _iso(T0 + 90), "direction": "system", "chat_id": 1, "type": "task_pause_notice",
         "task_id": "t-card", "card_row": "timeline", "text": "Card row should stay out of host_notice"},
    ]
    for row in post_rows:
        ds_append(tmp_path, "chat", row)

    obs = _wake(tmp_path, accepted, T0 + 120)
    full = obs.full_text()
    assert "Pre-boundary drift." not in full
    assert "Repeated ×3 in this wake window" in full
    assert "state baseline 6fbb, observed cc93" in full
    assert "state baseline 7f60, observed cc93" in full
    assert full.count("Reminder · Ouroboros · check status") == 2
    assert "Future host event visible automatically" in full
    assert "Your steering message could not be delivered" in full
    assert "Budget exhausted so this task did not start" in full
    assert "Card row should stay out of host_notice" not in full
    assert obs.counts()["host_notice"] == 9  # 3 drift_1 + 1 drift_2 + 2 reminders + 1 future + steer + not_started

    # Lossless source_bytes preserves all 9 raw host_notice occurrences individually:
    source_rows = [json.loads(line) for line in obs.source_bytes().decode("utf-8").splitlines()]
    host_source = [r for r in source_rows[1:] if r.get("kind") == "host_notice"]
    assert len(host_source) == 9
    assert all(isinstance(r.get("row"), dict) and isinstance(r.get("chat_offset"), int) for r in host_source)

