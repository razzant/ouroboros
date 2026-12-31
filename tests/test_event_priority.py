"""Cross-lane ordering at the production queue and real manager endpoint."""
from __future__ import annotations

import multiprocessing
from functools import partial
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from ouroboros.owner_stop_receipt import EVENT_FIELD
from ouroboros.runtime_limits import MAX_SUBAGENT_DEPTH_HARD_CAP
from supervisor import event_observation
from supervisor.event_observation import (
    PROGRESS_ANCESTORS_FIELD, EventQueueManager, ObservedEventQueue, PresenceReadyHint, ProgressRetryWait, event_lane,
)
from supervisor.event_taxonomy import CONTROL_LANE, PRESENCE_EARLY_ACK_FIELD, PROGRESS_LANE, TELEMETRY_LANE


def _step(n, task, chat, **fields):
    return {"type": "send_message", "n": n, "is_progress": True, "task_id": task, "chat_id": chat, **fields}


def _numbers(batch):
    return [event["n"] for event, *_ in batch]


def _filled(*events):
    bus = ObservedEventQueue()
    for event in events:
        bus.put(event)
    return bus


def test_commands_follow_control_fifo_even_when_same_room_progress_is_waiting():
    controls = ("schedule_subagent", "acceptance_fence", "steer_task", "typing_start", "task_focus_updated",
                "task_message_injected", "mind_task_control", "cancel_task", "budget_pause")
    bus = _filled(*(_step(n, "target", 1) for n in range(20)),
                  *({"type": kind, "n": 20 + i, "task_id": "target", "chat_id": 1} for i, kind in enumerate(controls)),
                  {"type": ["malformed", "event"], "n": 90})
    batch, remaining, late = bus.drain_pass_batch(10, None, split_telemetry=True)
    assert _numbers(batch) == [*range(20, 29), 90] and remaining and not late
    tail, remaining, late = bus.drain_pass_batch(21, remaining, split_telemetry=True)
    assert _numbers(tail) == list(range(20)) and not remaining and not late


@pytest.mark.parametrize("fields", [
    {"delivery_id": "merge-receipt:target"},
    {"terminal_custody_notice": "open run"},
    {EVENT_FIELD: {"text": "saved output"}},
    {"progress_meta": {"terminal_receipt": "retained_work"}},
])
def test_owed_progress_remains_fifo_with_controls_and_other_deliveries(fields):
    owed = _step(3, "b", 10, **fields)
    bus = _filled(_step(1, "a", 10), _step(2, "b", 10), owed,
                  {"type": "mind_task_control", "n": 4, "task_id": "b"})
    assert event_lane(owed) == CONTROL_LANE
    assert _numbers(bus.drain(4)) == [2, 3, 4, 1]


@pytest.mark.parametrize("kind", [
    "send_message", "send_photo", "send_video", "send_document", "send_quiz", "send_quiz_state",
    "send_card", "send_links", "task_done",
])
def test_delivery_pulls_own_and_descendant_progress_but_not_a_sibling_or_room_neighbor(kind):
    bus = _filled(
        _step(1, "foreign", 101),
        _step(2, "addressed", 102),
        _step(3, "sibling", 103, progress_meta={"root_task_id": "tree", "narration": False}),
        _step(4, "neighbor", "17"),
        _step(5, "", 888),
        _step(6, "descendant", 0, progress_meta={"parent_task_id": "addressed", "root_task_id": "tree"}),
        {"type": kind, "n": 7, "task_id": "addressed", "chat_id": 17,
         "progress_meta": {"root_task_id": "tree"}},
        _step(8, "addressed", 17),
    )
    batch, rest, late = bus.drain_pass_batch(4, None, split_telemetry=True)
    assert _numbers(batch) == [2, 5, 6, 7] and rest and not late
    assert _numbers(bus.drain_pass_batch(4, rest, split_telemetry=True)[0]) == [1, 3, 4, 8]


def test_project_closure_without_task_id_waits_only_for_unattributed_progress():
    bus = _filled(_step(1, "main", 1), _step(2, "hidden", "0"), _step(3, "unplaced", ""), _step(4, "", 17),
                  {"type": "send_message", "system_type": "project_closure", "n": 5, "chat_id": 0,
                   "delivery_id": "project:closed:example"})
    assert _numbers(bus.drain(5)) == [4, 5, 1, 2, 3]


def test_a_reaped_terminal_uses_its_own_task_id_even_with_nested_root_lineage():
    bus = _filled(_step(1, "foreign", 0), _step(2, "root", 61),
                  _step(3, "leaf", 3, progress_meta={"parent_task_id": "middle", "root_task_id": "root"}),
                  _step(4, "sibling", 3, progress_meta={"root_task_id": "root"}),
                  {"type": "send_message", "task_id": "middle", "n": 5, "progress_meta": {"root_task_id": "root"}},
                  {"type": "task_done", "task_id": "middle", "n": 6, "metadata": {"root_task_id": "root"}},
                  {"type": "send_message", "task_id": "root", "n": 7},
                  {"type": "task_done", "task_id": "root", "n": 8})
    assert _numbers(bus.drain(8)) == [3, 5, 6, 2, 4, 7, 8, 1]


@pytest.mark.parametrize("producer", ["worker", "reused_worker", "feed", "reaper"])
@pytest.mark.parametrize("depth", [3, MAX_SUBAGENT_DEPTH_HARD_CAP])
def test_earlier_deep_progress_precedes_mid_tree_done_after_parent_progress_was_taken(
    monkeypatch, tmp_path, producer, depth,
):
    from supervisor.log_addressing import task_event_queue
    from supervisor.task_dispatch import admitted_child_progress_ancestors

    clock = [100.0]
    monkeypatch.setattr(event_observation, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    bus = _filled(_step(1, "independent", 1), _step(2, "sibling", 1, parent_task_id="R", root_task_id="R"),
                  _step(3, "B", 1, parent_task_id="A", root_task_id="R"),
                  {"type": "send_message", "n": 4, "task_id": "B"})
    assert _numbers(bus.drain(2)) == [3, 4]  # no B envelope remains to infer the later leaf's parents
    wire = SimpleNamespace(put=lambda event: bus.put({"n": 5, **event}))
    row = {"id": "R"}
    for tid in ["A", "B", *[f"level-{n}" for n in range(3, depth)], "C"]:
        row = {"id": tid, "parent_task_id": row["id"], "root_task_id": "R", "chat_id": 1, "_attempt": 2,
               "delegation_role": "subagent", PROGRESS_ANCESTORS_FIELD: admitted_child_progress_ancestors(row["id"], row, {})}

    endpoint = task_event_queue(wire, row)
    if producer == "worker":
        endpoint.put(_step(5, "C", 1))
    elif producer == "reused_worker":
        from ouroboros.agent import OuroborosAgent

        agent = SimpleNamespace(_event_queue=endpoint, _current_chat_id=1, _current_task_metadata=row)
        agent._bind_task_progress = partial(OuroborosAgent._bind_task_progress, agent)
        agent._emit_progress = partial(OuroborosAgent._emit_progress, agent)
        emit = OuroborosAgent._bind_task_progress_for_task(agent, row)
        agent._event_queue = task_event_queue(wire, {"id": "sibling"})
        emit("old worker's callback")
    elif producer == "feed":
        from ouroboros import delegate_feed
        from supervisor import queue

        monkeypatch.setattr(queue, "RUNNING", {})
        monkeypatch.setattr(queue, "PENDING", [row])
        monkeypatch.setattr(delegate_feed, "_bus", lambda: wire)
        delegate_feed.publisher("C", delegate_feed.live_tasks(["C"])["C"])("parked run activity")
    else:
        from ouroboros import owner_mailbox
        from supervisor import task_reaper, workers

        monkeypatch.setattr(workers, "get_event_q", lambda: wire)
        monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *_a, **_kw: True)
        task_reaper.request_finalization_grace(tmp_path, "C", "deadline", chat_id=9, stamp=1, task=row)

    bus.put({"type": "task_done", "n": 6, "task_id": "A", "chat_id": 88})
    endpoint.put(_step(7, "C", 1))  # a later step must stay after the barrier
    first, cut, _ = bus.drain_pass_batch(2, None, split_telemetry=True)
    assert _numbers(first) == [5, 6] and cut
    assert first[0][0].get("task_id") == "C"
    assert PROGRESS_ANCESTORS_FIELD not in first[0][0].get("progress_meta", {})
    before, seq = first[0][1], first[0][3]
    wait = bus.restore_front(seq, retry_first=True)
    deferred, retry, _ = bus.drain_pass_batch(10, cut, split_telemetry=True)
    assert not deferred and isinstance(retry, ProgressRetryWait) and wait == retry.seconds > 0
    clock[0] += wait + 0.01
    restored, cut, _ = bus.drain_pass_batch(10, cut, split_telemetry=True)
    assert _numbers(restored) == [5] and (restored[0][1], restored[0][3]) == (before, seq)
    tail, cut, _ = bus.drain_pass_batch(10, cut, split_telemetry=True)
    assert _numbers(tail) == [6, 1, 2, 7] and not cut
    assert not bus._progress_by_scope


def test_control_fifo_does_not_overtake_a_delivery_and_its_own_predecessor():
    bus = _filled(_step(1, "foreign", 1), _step(2, "own", 1),
                  {"type": "send_message", "task_id": "own", "chat_id": 1, "n": 3},
                  {"type": "mind_task_control", "task_id": "foreign", "n": 4},
                  {"type": "task_done", "task_id": "own", "n": 5})
    assert _numbers(bus.drain(5)) == [2, 3, 4, 5, 1]


@pytest.fixture
def skill_review_producer(tmp_path, monkeypatch):
    from ouroboros import skill_mcp, skill_review_runner
    from ouroboros.skill_review import SkillReviewOutcome

    skill_dir = tmp_path / "checkout" / "queue-order-review"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: queue-order-review\ndescription: Example skill.\nversion: 0.1.0\ntype: instruction\n"
        "---\nReview order fixture.\n", encoding="utf-8")
    # Neither extension setup nor MCP discovery is part of publishing a review's lifecycle.
    monkeypatch.setattr(skill_review_runner, "_finish_review_setup", lambda *_a: None)
    monkeypatch.setattr(skill_mcp, "lifecycle_settled", lambda *_a, **_kw: None)

    def review(context, name):
        return SkillReviewOutcome(skill_name=name, content_hash=context._skill_review_content_hash,
                                  status="pass", reviewer_models=["fixture"], findings=[], error="")

    return skill_dir.name, {"repo_path": str(skill_dir.parent), "review_impl": review}


@pytest.mark.parametrize("operation", ["install", "review"])
@pytest.mark.parametrize(("kind", "target"), [
    ("ensure_project_scope", "skill-author"), ("send_message", "skill-parent"), ("task_done", "skill-root"),
    ("task_done", "skill-ancestor"),
])
def test_worker_skill_progress_is_ordered_under_its_current_work(
    tmp_path, monkeypatch, skill_review_producer, operation, kind, target,
):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking
    from ouroboros.skill_source_install import run_in_lane
    from supervisor import worker_chat_lane

    skill_name, review_kwargs = skill_review_producer
    task = {"id": "skill-author", "parent_task_id": "skill-parent", "root_task_id": "skill-root", "chat_id": 1,
            PROGRESS_ANCESTORS_FIELD: ("skill-parent", "skill-ancestor", "skill-root")}
    ctx = SimpleNamespace(
        task_id=task["id"], drive_root=tmp_path, repo_dir=tmp_path, current_chat_id=1, messages=[],
        task_metadata={"parent_task_id": task["parent_task_id"], "root_task_id": task["root_task_id"],
                       "origin_task_id": "past-author", "origin_root_task_id": "past-root"},
    )
    bus = _filled(_step(1, "neighbor", 1))
    monkeypatch.setattr(worker_chat_lane, "_WORKER_BUS", bus)
    with task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=bus, worker_slot_held=True):
        if operation == "review":
            result = run_skill_review_lifecycle_blocking(ctx, skill_name, source="tool", **review_kwargs)
            assert result["job_id"].startswith("skill-job-")
        else:
            # The install tool's production lifecycle adapter advertises source="skills";
            # the runner alone is replaced so no payload is downloaded or installed.
            assert run_in_lane(tmp_path, "install", skill_name, lambda: {"ok": True}, chat_id=1) == {"ok": True}

    for tid in ("past-author", "past-root", "unrelated"):
        bus.put({"type": "task_done", "task_id": tid})
    bus.put({"type": kind, "task_id": target, "chat_id": 1})
    rows = [event for event, *_ in bus.drain(30)]
    assert [row["task_id"] for row in rows[:3]] == ["past-author", "past-root", "unrelated"]
    progress = rows[3:-2]
    lifecycle = [row["progress_meta"]["lifecycle"] for row in progress]
    assert lifecycle[0]["phase"] == "queued" and lifecycle[-1]["phase"] == "completed"
    if operation == "review":
        expected = ("skill-author", "skill-root", "past-author", "past-root", "skill-root")
        assert lifecycle[0]["id"] == result["job_id"]
    else:
        expected = ("", "", "", "", "")
        assert all(job["source"] == "skills" for job in lifecycle)
    assert {tuple(job[k] for k in ("task_id", "root_task_id", "origin_task_id", "origin_root_task_id",
                                  "presentation_owner_task_id")) for job in lifecycle} == {expected}
    assert {row["task_id"] for row in progress} == {f"skill_lifecycle_{operation}_{skill_name}_{lifecycle[0]['id']}"}
    assert (rows[-2]["type"], rows[-2]["task_id"], rows[-1]["n"]) == (kind, target, 1)


def test_panel_skill_review_retains_manual_provenance_without_worker_order(
    tmp_path, monkeypatch, skill_review_producer,
):
    import asyncio

    from ouroboros.gateway.extensions import _ApiReviewCtx
    from ouroboros.skill_review_runner import run_skill_review_lifecycle
    from supervisor import message_bus, worker_chat_lane

    skill_name, review_kwargs = skill_review_producer
    ctx = _ApiReviewCtx(tmp_path, tmp_path)
    forwarded, direct = [], []
    monkeypatch.setattr(worker_chat_lane, "_WORKER_BUS", None)
    forward = worker_chat_lane.forward_worker_event

    def observe(event):
        forwarded.append(event)
        return forward(event)

    monkeypatch.setattr(worker_chat_lane, "forward_worker_event", observe)
    monkeypatch.setattr(message_bus, "send_with_budget", lambda chat, text, **fields: direct.append((chat, fields)))
    result = asyncio.run(run_skill_review_lifecycle(ctx, skill_name, source="skills", **review_kwargs))
    assert len(forwarded) == len(direct) >= 3
    assert all(row["chat_id"] == 0 and "metadata" not in row for row in forwarded)
    for chat, fields in direct:
        job = fields["progress_meta"]["lifecycle"]
        assert chat == 0 and fields["task_id"] == f"skill_lifecycle_review_{skill_name}_{result['job_id']}"
        assert job["group_id"] == f"manual:{skill_name}" and job["task_id"] == ctx.task_id
        assert not any(job[key] for key in ("root_task_id", "origin_task_id", "origin_root_task_id",
                                           "presentation_owner_task_id"))


def test_placement_waits_for_its_subtree_but_not_its_source_room():
    bus = _filled(
        _step(1, "neighbor", 1),
        _step(2, "root-work", 1),
        _step(3, "grandchild", 12, progress_meta={"root_task_id": "root-work", "parent_task_id": "middle"}),
        _step(4, "grandchild", None, progress_meta={"root_task_id": "root-work", "parent_task_id": "middle"}),
        _step(5, "foreign-unknown", None),
        {"type": "ensure_project_scope", "n": 6, "task_id": "root-work", "chat_id": 1},
        _step(7, "post-placement", 12, root_task_id="root-work"),
    )
    assert _numbers(bus.drain(7)) == [2, 3, 4, 6, 1, 5, 7]


def test_start_task_promotion_names_the_new_work_not_the_author_in_that_room():
    bus = _filled(_step(1, "author", 1), _step(2, "", 12),
                  {"type": "promote_chat_to_task", "n": 3, "task_id": "new", "chat_id": 1})
    assert _numbers(bus.drain(3)) == [2, 3, 1]


def test_subtree_match_cannot_skip_earlier_progress_from_that_task_without_lineage():
    bus = _filled(_step(1, "neighbor", 319), _step(2, "moved", 1),
                  _step(3, "moved", 319, progress_meta={"root_task_id": "target"}),
                  {"type": "send_message", "n": 4, "task_id": "target", "chat_id": 319},
                  _step(5, "moved", 319))
    assert _numbers(bus.drain(5)) == [2, 3, 4, 1, 5]


def test_subagent_metadata_names_the_work_when_the_top_level_task_is_absent():
    bus = _filled(_step(1, "sibling", 1, root_task_id="root"),
                  _step(2, "child", 1),
                  _step(3, "", 0, progress_meta={"subagent_task_id": "child", "root_task_id": "root"}),
                  {"type": "task_done", "n": 4, "progress_meta": {"subagent_task_id": "child", "root_task_id": "root"}})
    assert _numbers(bus.drain(4)) == [2, 3, 4, 1]


@pytest.mark.parametrize("lineage", [("root_task_id", "root"), ("parent_task_id", "root")])
def test_barrier_falls_back_to_lineage_when_the_task_address_is_absent(lineage):
    field, owner = lineage
    bus = _filled(_step(1, "neighbor", 1), _step(2, "child", 318, **{field: owner}),
                  {"type": "task_done", "n": 3, "metadata": {field: owner}})
    assert _numbers(bus.drain(3)) == [2, 3, 1]


@pytest.mark.parametrize("late_control", [False, True])
def test_pass_never_absorbs_handler_retries_or_late_producers(late_control):
    bus = _filled(_step(1, "work", 10), _step(2, "work", 10))
    batch, cut, late = bus.drain_pass_batch(1, None, split_telemetry=True)
    assert _numbers(batch) == [1] and cut and not late
    bus.put(_step(3, "work", 10))
    if late_control:
        bus.put({"type": "mind_task_control", "n": 4, "task_id": "work"})
        assert bus.drain_pass_batch(10, cut, split_telemetry=True) == ([], cut, True)
        assert _numbers(bus.drain_pass_batch(10, None, split_telemetry=True)[0]) == [4, 2, 3]
    else:
        batch, remaining, late = bus.drain_pass_batch(10, cut, split_telemetry=True)
        assert _numbers(batch) == [2] and not remaining and not late
        assert _numbers(bus.drain_pass_batch(10, None, split_telemetry=True)[0]) == [3]


def test_a_control_seen_after_the_cut_signals_backlog_even_after_the_old_prefix_finishes():
    bus = _filled({"type": "acceptance_fence", "n": 1}, {"type": "typing_start", "n": 2})
    _, cut, _ = bus.drain_pass_batch(1, None, split_telemetry=True)
    bus.put({"type": "mind_task_control", "n": 3})
    batch, remaining, late = bus.drain_pass_batch(10, cut, split_telemetry=True)
    assert _numbers(batch) == [2] and not remaining and late
    assert _numbers(bus.drain_pass_batch(1, None, split_telemetry=True)[0]) == [3]


def test_partial_priority_take_restores_stamps_age_membership_and_unselected_predecessors(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(event_observation, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    did = "final:work:0123456789abcdef"
    bus = ObservedEventQueue()
    for n, event in enumerate([
        _step(1, "older", 51), _step(2, "work", 51),
        {"type": "steer_task", "n": 3, "task_id": "work"},
        {"type": "send_message", "n": 4, "task_id": "work", "chat_id": 52,
         "delivery_id": did, "progress_meta": {"answers_owner_rows": ["row"]}},
    ]):
        clock[0] = 100.0 + n
        bus.put(event)
    batch, cut, _ = bus.drain_pass_batch(3, None, split_telemetry=True)
    assert _numbers(batch) == [3, 2, 4] and cut
    assert bus.pending_idle_inputs() == {"older"}
    assert bus.delivery_outstanding(did) and bus.answers_delivery_outstanding("work")
    clock[0] = 106.0
    bus.put(_step(5, "newer", 51))
    bus.restore_front(batch[1][3])
    assert bus.lane_facts()[PROGRESS_LANE] == {"depth": 3, "oldest_age_sec": 6.0}
    assert bus.pending_idle_inputs() == {"older", "work", "newer"}
    assert not bus.put_unless_outstanding({"type": "send_message", "delivery_id": did})
    second, cut, _ = bus.drain_pass_batch(4, None, split_telemetry=True)
    assert _numbers(second) == [2, 4, 1, 5] and not cut
    assert [(row[1], row[3]) for row in second[:2]] == [(row[1], row[3]) for row in batch[1:]]
    bus.release_delivery(did)
    bus.release_answers_delivery("work")
    assert not bus.delivery_outstanding(did) and not bus.answers_delivery_outstanding("work")


def test_unrelated_backlog_need_not_be_scanned_and_drained_scope_keys_leave():
    class NoScan(dict):
        def __iter__(self):
            raise AssertionError("ordering scanned the whole progress queue")

        def items(self):
            return iter(self)

        def values(self):
            return iter(self)

    bus = _filled(*(_step(n, f"other{n}", n) for n in range(1000)),
                  _step(1000, "mine", 17), {"type": "send_message", "n": 1001, "task_id": "mine", "chat_id": 1001})
    bus._progress = NoScan(bus._progress)
    assert _numbers(bus.drain_pass_batch(2, None, split_telemetry=True)[0]) == [1000, 1001]
    assert len(bus.drain(1000)) == 1000
    assert not bus._progress_by_scope and bus.qsize() == 0


def _beat(n, ts, attempt=0):
    return {"type": "task_heartbeat", "n": n, "ts": ts, "task_id": "work", "task_attempt": attempt}


def test_pending_heartbeat_is_the_newest_source_stamp_per_attempt_even_across_batches():
    now = "2026-12-01T13:00:03+01:00"
    before = "2026-12-01T12:00:02Z"
    bus = _filled(_beat(1, now), _beat(2, before), _beat(3, before, attempt=1), _beat(4, "invalid"))
    expected = {0: now, 1: before}

    def pending():
        return {row["task_attempt"]: row["ts"] for row in bus.pending_heartbeats() if row["task_id"] == "work"}

    assert pending() == expected
    assert _numbers(bus.drain_telemetry(1)) == [1]
    assert pending() == expected, "a taken newer beat still protects liveness while its handler may be blocked"
    assert _numbers(bus.drain_telemetry(1)) == [2]
    assert pending() == {0: before, 1: before}
    assert _numbers(bus.drain_telemetry(10)) == [3, 4]
    assert pending() == {1: before}
    assert bus.drain_telemetry(10) == [] and pending() == {}


def test_combined_drain_restore_keeps_heartbeats_by_original_sequence():
    before = "2026-12-01T12:00:02Z"
    after = "2026-12-01T12:00:03Z"
    bus = _filled(_beat(1, after), _beat(2, before))
    batch = bus.drain(2)
    bus.restore_front(batch[1][3])
    assert bus.pending_heartbeats() == [{"task_id": "work", "ts": after, "task_attempt": 0}]
    bus.drain(0)  # retires the served beat, only the returned beat still waits
    assert bus.pending_heartbeats() == [{"task_id": "work", "ts": before, "task_attempt": 0}]
    [restored] = bus.drain(1)
    assert restored[0]["n"] == 2 and restored[3] == batch[1][3]


def test_stopping_wakes_an_idle_telemetry_consumer_without_delivering_control(monkeypatch):
    bus = ObservedEventQueue()
    waiting = Event()
    received = []
    wait_for = bus._telemetry_ready.wait_for

    def observe_wait(predicate, timeout):
        waiting.set()  # still holding the condition mutex until wait_for enters its wait
        return wait_for(predicate, timeout)

    monkeypatch.setattr(bus._telemetry_ready, "wait_for", observe_wait)
    thread = Thread(target=lambda: received.append(bus.drain_telemetry(1, timeout=None)), daemon=True)
    thread.start()
    try:
        assert waiting.wait(5)
        bus.put({"type": "mind_task_control", "n": 1})
    finally:
        bus.stop_telemetry()
        thread.join(5)
    assert not thread.is_alive() and received == [[]]
    assert _numbers(bus.drain_pass_batch(1, None, split_telemetry=True)[0]) == [1]


def test_presence_hint_preserves_the_restored_control_prefix_and_telemetry_cut():
    ready = {"type": "presence_turn_initial", "n": 3, "task_id": "work",
             PRESENCE_EARLY_ACK_FIELD: True, "return_capacity": False}
    bus = _filled({"type": "mind_task_control", "n": 1}, _step(2, "work", 1), ready,
                  {"type": "presence_turn_settled", "task_id": "work", "n": 4})
    assert bus.qsize() == 4 and bus.lane_facts()[TELEMETRY_LANE]["depth"] == 0
    batch, _, _ = bus.drain_pass_batch(4, None, split_telemetry=True)
    assert _numbers(batch) == [1, 2, 3, 4]
    bus.restore_front(batch[1][3])  # main cut here after serving only the first row
    bus.put({**ready, "n": 5})
    bus.stop_telemetry()
    bus.put({**ready, "n": 6})
    bus.put({"type": "log_event", "n": 7})
    for expected in (3, 5):
        [(hint, put_at, _wait)] = bus.drain_telemetry(1)
        assert isinstance(hint, PresenceReadyHint) and hint.frame["n"] == expected
        if expected == 3:
            assert put_at == batch[2][1]
    assert bus.drain_telemetry(1) == []  # later hints and ordinary telemetry are both past the cut
    again, _, _ = bus.drain_pass_batch(6, None, split_telemetry=True)
    assert _numbers(again) == [2, 3, 4, 5, 6]
    assert again[1][1:4:2] == batch[2][1:4:2]
    assert bus.lane_facts()[TELEMETRY_LANE]["depth"] == 1

    # If ordered control finishes first, its already served hint need not take a later batch slot.
    second = _filled(ready, {"type": "log_event", "n": 8})
    assert _numbers(second.drain_pass_batch(1, None, split_telemetry=True)[0]) == [3]
    second.drain_pass_batch(0, 0, split_telemetry=True)
    assert _numbers(second.drain_telemetry(1)) == [8]


def test_manager_concurrently_serves_main_and_telemetry_and_stops_at_its_cut():
    context = multiprocessing.get_context("spawn")
    with EventQueueManager(ctx=context) as manager:
        bus = manager.Queue()
        entered, first, finish = Event(), Event(), Event()
        observed = []

        def telemetry_consumer():
            entered.set()
            observed.append(bus.drain_telemetry(2, timeout=None))
            first.set()
            if finish.wait(10):
                observed.append(bus.drain_telemetry(2, timeout=None))
                observed.append(bus.drain_telemetry(2, timeout=None))

        thread = Thread(target=telemetry_consumer, daemon=True)
        thread.start()
        try:
            assert entered.wait(5)
            # Main is serviceable while the other manager call blocks on its own lane.
            bus.put(_step(1, "foreign", 90))
            bus.put({"type": "mind_task_control", "n": 2, "task_id": "work"})
            bus.put(_step(3, "work", 91))
            bus.put({"type": "send_message", "n": 4, "task_id": "work", "chat_id": 91})
            batch, cut, late = bus.drain_pass_batch(3, None, split_telemetry=True)
            assert _numbers(batch) == [2, 3, 4] and cut and not late
            stamp = "2026-12-01T12:00:03Z"
            heartbeat = _beat(5, stamp)
            bus.put(heartbeat)
            assert first.wait(5) and len(observed[0]) == 1
            assert observed[0][0][0] == heartbeat and len(observed[0][0]) == 3
            assert bus.pending_heartbeats() == [{"task_id": "work", "ts": stamp, "task_attempt": 0}]
            bus.put(_step(6, "foreign", 90))
            bus.restore_front(batch[1][3])  # still exact after an independent drain and concurrent put
            restored, cut, late = bus.drain_pass_batch(6, None, split_telemetry=True)
            assert _numbers(restored) == [3, 4, 1, 6] and not cut and not late
            assert [(row[1], row[3]) for row in restored[:2]] == [(row[1], row[3]) for row in batch[1:]]
            bus.put({"type": "llm_usage", "n": 7, "task_id": "work"})
            assert bus.drain_pass_batch(2, None, split_telemetry=True) == ([], 0, False)
            initial = {"type": "presence_turn_initial", "n": 9, "return_capacity": False, PRESENCE_EARLY_ACK_FIELD: True}
            bus.put(initial)
            bus.stop_telemetry()
            bus.put({"type": "log_event", "n": 8, "data": {"type": "nested"}})
            bus.stop_telemetry()  # a repeat does not extend the cut
        finally:
            bus.stop_telemetry()
            finish.set()
            thread.join(10)
        assert not thread.is_alive() and len(observed) == 3
        assert _numbers(observed[0]) == [5] and observed[2] == []
        assert observed[1][0][0] == PresenceReadyHint(initial) and _numbers(observed[1][1:]) == [7]
        assert _numbers(bus.drain_pass_batch(1, None, split_telemetry=True)[0]) == [9]
        assert bus.pending_heartbeats() == [] and bus.pending_idle_inputs() == set()
        assert bus.lane_facts()[TELEMETRY_LANE]["depth"] == 1, "late puts remain outside the teardown drain"
