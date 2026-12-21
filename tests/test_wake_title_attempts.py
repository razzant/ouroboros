"""Cause titles precede wake work; only this attempt's accepted sentence can replace them."""
import queue
from types import SimpleNamespace

import pytest

from ouroboros.task_finalization import terminal_result_fields, wake_cause_title
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import worker_chat_lane as lane
from tests import test_consciousness as clock_tests, test_place_focus as focus_tests
from tests._wake_summary_shared import seed_wake

clock = clock_tests.clock
focus = focus_tests.focus


def _drain(bus):
    frames = []
    while not bus.empty():
        frames.append(bus.get_nowait())
    return frames


@pytest.mark.parametrize("summary", ["Проверил состояние системы.", "Own time", ""])
def test_wake_cause_title_is_the_carriers_first_frame_and_finish_replaces_only_with_summary(clock, monkeypatch, summary):
    """The door publishes the start receipt and no title; the carrier coins the cause title as its first
    frame, before any work; the pooled terminal lets the clock replace it only with this attempt's summary."""
    from ouroboros import project_naming
    from supervisor import conversation_lane, message_bus, state, workers
    from supervisor import queue as supervisor_queue
    from supervisor.consciousness_carriers import finish_pooled_wake
    from tests.conversation_carrier_support import carry, install_lane_spare

    bus, frames, namers = queue.Queue(), [], []
    monkeypatch.setattr(workers, "DRIVE_ROOT", clock.root)
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", clock.root)
    monkeypatch.setattr(supervisor_queue, "QUEUE_SNAPSHOT_PATH", clock.root / "state" / "queue_snapshot.json")
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "get_event_q", lambda: bus)
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: pytest.fail("the server constructed an agent"))
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(project_naming, "spawn_turn_namer", lambda *a, **kw: namers.append(1))
    bridge = SimpleNamespace(broadcast=frames.append, send_chat_action=lambda *a, **kw: frames.append({"type": "activity"}))
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(lane, "_WORKER_BUS", None)
    workers.open_repo_writer_admission()
    spare = install_lane_spare(workers, 90)  # the idle carrier the wake takes
    install_lane_spare(workers, 91)  # the owner's reserved spare: a wake never takes the last idle carrier (4A)

    def handle(task):
        task_id = task["id"]
        row = load_task_result(clock.root, task_id)
        assert row["suggested_name"] == "Own time" and not row.get("title")  # the title precedes the body
        assert row["own_time_title"] is True
        actor._event_queue.put({"type": "log_event", "data": {
            "type": "tool_call_started", "task_id": task_id, "tool": "read_file"}})
        seed_wake(clock.root, task_id=task_id, status="running", metadata=task["metadata"],
                  suggested_name=row["suggested_name"], own_time_title=True, title="",
                  execution_owner=task["_execution_owner"])
        write_task_result(clock.root, task_id, "completed", result="Whole note.",
                          **terminal_result_fields({"wake_summary": summary} if summary else {}, metadata=task["metadata"]))
        return []

    actor = SimpleNamespace(handle_task=handle)

    def bind(task):
        clock.clock._own_wake = {"task_id": task["id"], "initiator": "consciousness", "wake_cause": "own_clock"}

    receipt = lane.handle_wake_direct(7, "Wake", {"initiator": "consciousness", "wake_cause": "own_clock"},
                                      bind_input=bind,
                                      on_finished=lambda *a: pytest.fail("the door calls no finish callback"))
    task_id = receipt["task_id"]
    assert receipt["admitted"] and frames == [{"type": "activity"}]  # the door's receipt; the title is the carrier's
    assert not load_task_result(clock.root, task_id)  # the door wrote no row and coined nothing
    carry(workers, spare, actor, out_q=bus)
    carried = _drain(bus)
    assert carried[0]["type"] == "task_named" and carried[0]["suggested_name"] == "Own time", \
        "the title is the carrier's first frame, before its first work"
    named = [frame for frame in carried if frame["type"] == "task_named"]
    assert [frame["suggested_name"] for frame in named] == ["Own time"]
    for frame in named:  # the server rebroadcasts the carrier's title as its own door once did
        conversation_lane.handle_task_named(frame, SimpleNamespace(bridge=bridge))
    # The end is the pooled terminal: the clock replaces the cause title only with this attempt's accepted summary.
    finish_pooled_wake(SimpleNamespace(consciousness=clock.clock), task_id, load_task_result(clock.root, task_id),
                       workers.RUNNING[task_id]["task"])
    expected = [{"type": "task_named", "task_id": task_id, "suggested_name": "Own time", "own_time_title": True}]
    if summary:
        expected.append({"type": "task_named", "task_id": task_id, "suggested_name": summary})
    assert [frame for frame in frames if frame["type"] == "task_named"] == expected
    assert namers == []
    row = load_task_result(clock.root, task_id)
    assert row["suggested_name"] == (summary or "Own time") and not row.get("title")
    assert (row.get("own_time_title") is True) is (not summary)
    assert "summary" not in row


def test_owner_admission_leaves_title_empty_and_still_names_on_first_work(monkeypatch, tmp_path):
    from ouroboros import project_naming
    from supervisor import workers
    from tests.conversation_carrier_support import carry
    from tests.test_consciousness_wake_lane import _lane

    bus = queue.Queue()
    spare = _lane(monkeypatch, tmp_path, event_q=bus)
    namers = []
    monkeypatch.setattr(project_naming, "spawn_turn_namer", lambda *a, **kw: namers.append(a))

    def handle(task):
        actor._event_queue.put({"type": "log_event", "data": {
            "type": "tool_call_started", "task_id": task["id"], "tool": "read_file"}})
        return []

    actor = SimpleNamespace(handle_task=handle)
    lane.handle_chat_direct(7, "Owner work", None, task_metadata={"initiator": "owner"})
    task_id = spare.busy_task_id
    assert task_id and not load_task_result(tmp_path, task_id)  # the door writes no row and coins no title
    assert _drain(bus) == []
    carry(workers, spare, actor, out_q=bus)
    assert len(namers) == 1 and [frame for frame in _drain(bus) if frame["type"] == "task_named"] == []


@pytest.mark.parametrize("summary", ["Прочитал обсуждение и ответил.", ""])
@pytest.mark.parametrize("title", ["", "The owner's title"])
def test_focus_runner_names_its_place_then_its_accepted_summary(focus, monkeypatch, summary, title):
    from ouroboros import presence_runner as runner

    root, place, admission, event = focus
    frames = []
    monkeypatch.setattr(lane, "_broadcast_task_named", frames.append)

    def handle(task):
        task_id = task["id"]
        row = load_task_result(root, task_id)
        assert row["suggested_name"] == place.label and not row.get("title")
        metadata = {**task["metadata"], "presence_outcome": "message", "presence_result_text": "Answer"}
        seed_wake(root, task_id=task_id, status="running", metadata=metadata,
                  suggested_name=row["suggested_name"], title=title)
        write_task_result(root, task_id, "completed", result="Answer", terminal_origin="model_final",
                          **terminal_result_fields({"wake_summary": summary} if summary else {},
                                                   metadata=task["metadata"], title=title))
        return [{"type": "presence_result", "task_id": task_id, "outcome": "message", "text": "Answer"}]

    result = runner.run_presence_turn(admission=admission, event=event, repo_dir=root, drive_root=root,
                                     agent_factory=lambda **_: SimpleNamespace(handle_task=handle))
    assert result.outcome == "message"
    assert [frame["suggested_name"] for frame in frames] == [place.label] + ([summary] if summary and not title else [])
    assert {frame["type"] for frame in frames} == {"task_named"}
    stored = load_task_result(root, result.task_id)
    assert stored["suggested_name"] == (summary if summary and not title else place.label)
    assert stored.get("title", "") == title


@pytest.mark.parametrize("metadata,expected", [
    ({"wake_cause": "own_clock"}, "Own time"),
    ({"wake_cause": "focus", "focus": {"place_id": "place-1", "label": "Research room"}}, "Research room"),
    ({"wake_cause": "focus", "focus": {"place_id": "place-1"},
      "presence": {"place": {"place_id": "place-1", "label": "Lab"}}}, "Lab"),
    ({"initiator": "owner"}, ""),
    ({"initiator": "consciousness", "consciousness_cause": "started"}, ""),
])
def test_admission_titles_use_only_typed_wake_causes_and_place_labels(metadata, expected):
    assert wake_cause_title(metadata) == expected


@pytest.mark.parametrize("field,text", [("title", "Own time"), ("suggested_name", "Own time"),
                                       ("suggested_name", "  Мой заголовок  ")])
def test_clock_does_not_infer_title_origin_on_readmission(tmp_path, field, text):
    task = {"id": "214a31b6", "metadata": {"initiator": "consciousness", "wake_cause": "own_clock"}}
    seed_wake(tmp_path, status="running", metadata=task["metadata"], **{field: text})
    frames = []
    lane.name_wake_on_admission(tmp_path, task, frames.append)
    assert frames == [{"type": "task_named", "task_id": task["id"], "suggested_name": text}]
    stored = load_task_result(tmp_path, task["id"])
    assert stored[field] == text and "own_time_title" not in stored


@pytest.mark.parametrize("metadata,fields,expected,clock_title", [({"initiator": "owner"}, {}, "Old coined title", False),
    ({"initiator": "consciousness", "wake_cause": "own_clock"}, {}, "Own time", True),
    # A schedule-born root's sentence goes with its attempt; the schedule's authored name comes back.
    ({"schedule_occurrence": {"schedule_id": "daily-check", "token": "t1"}},
     {"title": "Daily check", "wake_summary": "Checked the disk: 30 GiB free."}, "Daily check", False)])
def test_new_attempt_resets_a_wakes_legacy_name_but_preserves_owner_naming(tmp_path, metadata, fields,
                                                                            expected, clock_title):
    seed_wake(tmp_path, status="running", metadata=metadata, task_attempt=1, suggested_name="Old coined title", **fields)
    row = write_task_result(tmp_path, "214a31b6", "running", task_attempt=2)
    assert row["suggested_name"] == expected and not row.get("wake_summary")
    assert (row.get("own_time_title") is True) is clock_title


@pytest.mark.parametrize("author_writes,old_stamp", [(False, False), (True, False), (True, True)])
def test_new_attempt_does_not_stamp_a_same_name_legacy_or_authored_title(tmp_path, author_writes, old_stamp):
    meta = {"initiator": "consciousness", "wake_cause": "own_clock"}
    seed_wake(tmp_path, status="running", metadata=meta, task_attempt=1,
              suggested_name="Own time", **({"own_time_title": True} if old_stamp else {}))
    authored = {"suggested_name": "Own time"} if author_writes else {}
    row = write_task_result(tmp_path, "214a31b6", "running", task_attempt=2, **authored)
    assert row["suggested_name"] == "Own time"
    assert row.get("own_time_title") is not True


@pytest.mark.parametrize("summary", ["Прочитал обсуждение: всё спокойно.", ""])
@pytest.mark.parametrize("direct", [False, True])
def test_focus_event_line_keeps_its_summary_on_both_terminal_carriers(focus, summary, direct):
    from ouroboros import consciousness_wake

    root, _, _, _ = focus
    task = focus_tests.task_for(focus)
    row = seed_wake(root, task_id=task["id"], metadata=task["metadata"], source="presence",
                    _is_direct_chat=direct, wake_summary=summary)
    now = consciousness_wake._parse_iso(row["terminal_time"]["occurred_at"]) + 60
    observation = consciousness_wake.observe_wake(root, boundary=None, since=now - 3600, now=now)
    line = next(line for _, _, line in observation.events if task["id"] in line)
    assert line.endswith(": " + summary) if summary else not line.endswith(": ")
    assert (line in observation.full_text()) is (bool(summary) or not direct)
    assert row["result"] not in observation.full_text()


def test_ordinary_owner_direct_turn_stays_counted_without_a_summary(tmp_path):
    from ouroboros import consciousness_wake

    row = seed_wake(tmp_path, task_id="owner-turn", metadata={"initiator": "owner"})
    now = consciousness_wake._parse_iso(row["terminal_time"]["occurred_at"]) + 60
    observation = consciousness_wake.observe_wake(tmp_path, boundary=None, since=now - 3600, now=now)
    assert any(kind == "direct_turn" and "owner-turn" in line for kind, _, line in observation.events)
    assert "owner-turn" not in observation.full_text() and row["result"] not in observation.full_text()
