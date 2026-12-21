"""A schedule's watch trigger: what starts work, what never does, and who may bind its read (ARCHITECTURE §5).

Only the bound adapter (``ouroboros.watch_reader``) is a stand-in here; the table, the reader duty, the admission pass
and both tools are the real ones."""
from __future__ import annotations

import copy
import datetime
import json
import sys
import types
from types import SimpleNamespace

import pytest

from ouroboros.schedule_contract import WATCH_TRIGGER_KEYS, normalize_watch, watch_definition_error
from supervisor import schedule_watch as w
from tests.test_schedule_occurrence import q as queue_fixture

q = queue_fixture
UTC = datetime.timezone.utc
NOW = datetime.datetime(2030, 5, 6, 12, 0, tzinfo=UTC)
GRANT, BOX, RAW = "grant-7f3a", "box-of-ann", "raw-value-51"  # the private read, and a value its source returned
K1, K2, K3 = ("1" * 32, "2" * 32, "3" * 32)
SPEC = {"tool": "read_feed", "arguments": {"box": BOX}, "label": "New letters from Ann", "interval_minutes": 15,
        "mode": "change"}


def at(minutes, base=NOW):
    return base + datetime.timedelta(minutes=minutes)


def ready(*windows, observed=NOW, valid=5, state="ready"):
    """The prepared answer of mode 'windows': ``(key, due, end)`` in minutes from ``observed``."""
    return {"state": state, "observed_at": observed.isoformat(), "valid_until": at(valid, observed).isoformat(),
            "windows": [{"key": key, "due_at": at(due, observed).isoformat(), "not_after": at(end, observed).isoformat()}
                        for key, due, end in windows]}


def record(**over):
    """A bound watch row as the table holds it, outside any table."""
    wanted = normalize_watch({**SPEC, **over})
    return {"id": "w", "enabled": True, "trigger": wanted["trigger"],
            "watch": {"arguments": wanted["arguments"], "binding": {"grant": GRANT},
                      **({"equals": wanted["equals"]} if "equals" in wanted else {})}}


def admit(row, token="t1"):
    """One confirmed admission of everything that is live now, through the same two calls the occurrence makes."""
    occ = {"token": token, "task_id": f"run-{token}", "watch": w.claim_payload(row)}
    w.advance(row, occ)
    return occ["watch"]


@pytest.fixture
def clock(monkeypatch):
    held = SimpleNamespace(now=NOW)
    monkeypatch.setattr(w, "_now", lambda: held.now)
    return held


# --- definition ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("over, words", [
    ({"tool": "read feed!"}, "exact name"), ({"arguments": "box"}, "must be an object"),
    ({"arguments": {"blob": "x" * 9000}}, "8 KiB"), ({"label": "x"}, "specific subject"),
    ({"interval_minutes": 0}, "interval_minutes"), ({"interval_minutes": True}, "interval_minutes"),
    ({"max_runs": -1}, "max_runs"), ({"mode": "poll"}, "watch.mode"), ({"path": ["a", -1]}, "watch.path"),
    ({"path": [True]}, "watch.path"), ({"equals": 1}, "applies only"), ({"mode": "equals"}, "needs watch.equals"),
    ({"mode": "equals", "equals": [1]}, "JSON scalar"), ({"every": 5}, "unknown field"),
])
def test_an_unusable_definition_says_what_to_fix(over, words):
    with pytest.raises(ValueError, match=words):
        normalize_watch({**SPEC, **over})


def test_a_partial_edit_keeps_the_read_and_names_when_a_new_one_must_be_bound():
    row = record(max_runs=0, path=["items"])
    assert normalize_watch(SPEC)["trigger"]["max_runs"] == 1, "one run by default; 0 is an explicit 'until stopped'"
    edited = normalize_watch({"interval_minutes": 5}, row["trigger"], row["watch"])
    assert not edited["rebind"] and edited["trigger"] == {**row["trigger"], "interval_minutes": 5}
    assert normalize_watch({"tool": "read_feed", "arguments": {"box": "other"}}, row["trigger"], row["watch"])["rebind"]
    with pytest.raises(ValueError, match="together"):
        normalize_watch({"tool": "read_mail"}, row["trigger"], row["watch"])
    with pytest.raises(ValueError, match="needs .*arguments"):
        normalize_watch({"tool": "read_mail", "label": "Letters"}, {"type": "cron", "expr": "* * * * *"}, None)
    assert watch_definition_error(row) == ""
    assert watch_definition_error({**row, "watch": {**row["watch"], "binding": {}}}), "an unbound read is never runnable"


# --- observation --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("over, answers, counts", [
    ({}, ["a", "a", "b", "a"], [0, 0, 1, 2]),  # A -> B -> A is two changes
    ({"mode": "equals", "equals": "done"}, ["done", "run", "done", "run", "done"], [0, 0, 1, 1, 2]),
    ({"mode": "equals", "equals": 1}, [0, True, "1", 1.0], [0, 0, 0, 1]),  # true and "1" are not the number 1
    ({"mode": "key"}, [[], ["m1"], ["m1"], ["m2", "m1", "m3"]], [0, 1, 1, 3]),  # an empty first list is a baseline
    ({"mode": "key"}, [[{"id": 1}], [{"id": 1}, {"id": "1"}]], [0, 1]),  # 1 and "1" are two ids
    ({"mode": "key"}, [[{"id": 7, "n": 1}], [{"id": 7, "n": 2}], []], [0, 0, 0]),  # the same item, edited or gone
    ({"path": ["items", 0, "state"]}, [{"items": [{"state": RAW}]}, {"items": [{"state": "b"}]}], [0, 1]),
])
def test_only_a_transition_after_the_baseline_is_owed(clock, over, answers, counts):
    row, seen = record(**over), []
    for step, answer in enumerate(answers):
        clock.now = at(step)
        assert w.observe(row, answer) is None
        seen.append(sum(item["count"] for item in row["watch_state"].get("pending") or []))
        assert bool(w.due_at(row)) is bool(seen[-1])
    assert seen == counts
    state = json.dumps(row["watch_state"])
    assert RAW not in state and '"m1"' not in state, "fingerprints, never a value or an id"


def test_arrivals_while_busy_are_all_counted_and_a_run_takes_only_what_it_saw(clock):
    row = record(mode="key", max_runs=0)
    w.observe(row, [])
    for step in range(40):  # 4 new items an answer: more answers than the batches kept apart
        clock.now = at(step)
        w.observe(row, [f"m{n}" for n in range(step * 4, step * 4 + 4)])
    claimed = {"token": "t1", "task_id": "run-1", "watch": w.claim_payload(row)}
    assert claimed["watch"]["count"] == 160 and len(row["watch_state"]["pending"]) == 16
    clock.now = at(41)
    w.observe(row, ["late-1", "late-2"])  # arrives between the claim and its admission
    w.advance(row, claimed)
    w.advance(row, claimed)  # the same receipt read twice counts one run
    assert row["watch_state"]["runs"] == 1
    assert w.claim_payload(row)["count"] == 2 and w.due_at(row) == at(41).isoformat()
    full = [f"z{n}" for n in range(1024)]
    w.observe(row, full)
    w.observe(row, [*full, "one-more"])  # 1025 items: refused whole, nothing already owed is lost
    status = w.status(row)
    assert status["state"] == "unavailable" and status["reason"] and "1025" not in status["reason"]
    assert "1025" in status["detail"]
    assert sum(item["count"] for item in row["watch_state"]["pending"]) == 2 + 1024


def test_a_failed_or_unusable_read_never_wakes_and_repeats_no_source_text(clock):
    row = record(path=["value"], max_runs=0)
    w.observe(row, {"value": "a"})
    w.observe(row, {"value": "b"})
    for trouble in (lambda: w.observe(row, {RAW: 1}), lambda: w.fail(row, RuntimeError(RAW)),
                    lambda: w.observe(row, {"value": float("nan")})):
        clock.now += datetime.timedelta(minutes=1)
        assert trouble() is None, "no known due time was missed: a visible reason is enough"
        assert row["watch_state"]["state"] == "unavailable" and row["watch_state"]["reason"]
        assert w.due_at(row) == "" and RAW not in json.dumps(row["watch_state"])
    w.observe(row, {"value": "b"})
    assert w.claim_payload(row)["count"] == 1, "what was owed before the outage fires after a good read"


# --- windows ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    ready((K1, 0, 30), observed=at(1)),  # observed in the future
    ready((K1, 0, 30), observed=at(-6)), ready((K1, 0, 30), observed=at(-5)),  # no longer valid, also at valid_until
    ready((K1, 0, 30), valid=11),  # valid for longer than ten minutes
    ready((K1, 0, 0)), ready((K1, 5, 4)),  # zero and negative length
    ready((K1, 0, 30), (K1, 0, 40)), ready(("A" * 32, 0, 30)), ready(*((f"{n:032x}", 0, 9) for n in range(129))),
    {**ready((K1, 0, 30)), "observed_at": "2030-05-06T12:00:00"},  # a naive time
    {"state": "ready"}, ["x"], ready((K1, 0, 30), state="unavailable"), {"state": "unavailable"},
])
def test_only_a_fresh_whole_answer_makes_a_window_due(clock, answer):
    row = record(mode="windows")
    w.observe(row, answer)
    assert row["watch_state"]["state"] == "unavailable" and w.due_at(row) == ""
    assert not row.get("completed_at")


def test_a_window_fires_only_from_an_answer_observed_once_it_is_due(clock):
    row = record(mode="windows", max_runs=0, interval_minutes=240)
    w.observe(row, ready((K1, 10, 40), (K2, 300, 330)))
    state = row["watch_state"]
    assert w.due_at(row) == "" and state["next_check_at"] == at(10).isoformat(), "the window's own time, not the interval"
    assert w.status(row)["due_at"] == at(10).isoformat()
    clock.now = at(12)
    late = ready((K1, 0, 30), observed=at(10))  # arrives two minutes later, still valid
    w.observe(row, late)
    assert w.due_at(row) == at(10).isoformat()
    assert w.claim_payload(row)["windows"] == [{"key": K1, "due_at": at(10).isoformat(), "not_after": at(40).isoformat()}]
    clock.now = at(15)
    assert w.due_at(row) == "", "valid_until is already too late for an admission: the reader looks again first"
    # Due passes while the kept answer was observed before it: looked at again at once, not after the meeting.
    row = record(mode="windows", interval_minutes=240)
    clock.now = at(3)
    w.observe(row, ready((K1, 2, 60)))
    assert w.due_at(row) == "" and row["watch_state"]["next_check_at"] <= at(4).isoformat()


def test_a_started_slot_never_starts_again_however_it_moves(clock):
    row = record(mode="windows", max_runs=0)
    w.observe(row, ready((K1, 0, 60)))
    assert [item["key"] for item in admit(row)["windows"]] == [K1]
    for days in (1, 8):  # past its original end, by a day and by more than a week
        clock.now = at(days * 1440)
        w.observe(row, ready(observed=clock.now))  # and absent in between
        w.observe(row, ready((K1, 0, 60), (K2, 0, 60), observed=clock.now))
        assert [item["key"] for item in w.claim_payload(row)["windows"]] == [K2]
    assert row["watch_state"]["runs"] == 1 and K1 not in json.dumps(row["watch_state"]["admitted"])


def test_a_run_takes_exactly_the_windows_its_claim_carried(clock):
    row = record(mode="windows", max_runs=0)
    w.observe(row, ready((K1, 0, 1), (K2, 0, 60)))
    clock.now = at(2)  # K1 ended unstarted: the claim is for K2 alone
    claimed = {"token": "t1", "task_id": "run-1", "watch": w.claim_payload(row)}
    assert [item["key"] for item in claimed["watch"]["windows"]] == [K2]
    w.observe(row, ready((K1, -2, 60), (K2, -2, 60), (K3, -2, 60), observed=clock.now))  # K1 moved, K3 due as K2 was
    w.advance(row, claimed)
    assert {item["key"] for item in w.claim_payload(row)["windows"]} == {K1, K3}


def test_a_claim_no_longer_owed_is_dropped_before_its_admission(clock):
    def claimed(**over):
        row = record(mode="windows", max_runs=0, **over)
        clock.now = NOW
        w.observe(row, ready((K1, 0, 60)))
        return row, {"token": "t", "task_id": "run", "watch": w.claim_payload(row)}

    row, occ = claimed()
    assert w.claim_live(row, occ)
    clock.now = at(5)
    assert not w.claim_live(row, occ), "its answer is valid until now, not at it"
    moved = ready((K1, 5, 60), observed=at(1))
    for answer, why in ((moved, "moved later"), (ready(observed=at(1)), "cancelled"),
                        (ready(observed=at(1), state="ended"), "the source ended")):
        row, occ = claimed()
        clock.now = at(1)
        w.observe(row, answer)
        assert not w.claim_live(row, occ) and w.due_at(row) == "", why
    assert row["completed_at"] and w.status(row)["state"] == "ended" and not row["enabled"]
    assert "owner's request" in w.over(row) and w.over({"trigger": {"type": "once"}}) == ""


@pytest.mark.parametrize("answer", [
    ready(observed=at(-4), state="ended"),  # older than the answer already folded
    ready(observed=at(-6), state="ended"), ready(observed=at(1), state="ended"),  # expired, and from the future
])
def test_a_stale_end_neither_cancels_nor_consumes(clock, answer):
    row = record(mode="windows")
    w.observe(row, ready((K1, 0, 60), observed=at(-1)))
    w.observe(row, ready((K1, -1, 60)))
    owed = copy.deepcopy(row["watch_state"]["pending"])
    w.observe(row, answer)
    assert not row.get("completed_at") and row["watch_state"]["pending"] == owed


def test_an_older_answer_frees_nothing_after_a_restart_pause_or_edit(clock, monkeypatch):
    row = record(mode="windows")
    w.observe(row, ready((K1, 0, 60)))
    assert w.due_at(row)
    for change in (lambda: monkeypatch.setattr(w, "_BOOT", "another-process"),
                   lambda: row.update(updated_at="paused and restored, or an edit undone")):
        change()
        assert w.due_at(row) == "" and w._check_timing(row, clock.now)[0] == clock.now, "read again first"
        w.observe(row, ready((K1, 1, 60), observed=at(-1)))
        assert w.due_at(row) == "", "observed before the answer already folded"
        w.observe(row, ready((K1, 0, 60)))
        assert w.due_at(row)


def test_full_memory_of_started_windows_ends_visibly_instead_of_repeating_one(clock, monkeypatch):
    monkeypatch.setattr(w, "_MAX_ADMITTED", 2)
    row = record(mode="windows", max_runs=0)
    assert (w.status(row)["windows_used"], w.status(row)["window_limit"]) == (0, 2)
    w.observe(row, ready((K1, 0, 60), (K2, 0, 60), (K3, 0, 60)))
    assert [item["key"] for item in admit(row)["windows"]] == [K1, K2]
    assert w.exhausted(row) and not row["enabled"] and row["completed_at"]
    status = w.status(row)
    assert (status["windows_used"], status["window_limit"]) == (2, 2)
    assert status["state"] == "limit-reached" and "new watch" in status["reason"] == row["last_error"]
    assert "already triggered" in status["reason"]
    row["trigger"]["max_runs"] = 50
    assert w.due_at(row) == "" and w.exhausted(row), "raising max_runs does not forget them"


def test_one_notice_per_action_until_recovery_and_only_for_lost_access_or_a_missed_due_time(clock):
    lost = ValueError(f"token of {RAW} expired")
    lost.code = "access_lost"
    row = record(mode="windows", max_runs=0)
    w.observe(row, ready((K1, 10, 60)))
    assert w.fail(row, RuntimeError("down")) is None, "nothing is due yet"
    assert row["watch_state"]["next_check_at"] <= at(10).isoformat(), "a known window keeps its own time"
    clock.now = at(11)
    notice = w.fail(row, RuntimeError("down"))
    assert notice["kind"] == "outage" and (notice["due_at"], notice["label"]) == (at(10).isoformat(), SPEC["label"])
    assert w.status(row)["state"] == "unavailable" and w.status(row)["due_at"] == at(10).isoformat()
    assert w.fail(row, RuntimeError("down")) is None
    assert w.fail(row, lost)["kind"] == "access_lost"
    assert w.fail(row, lost) is None
    rebind = {"state": "unavailable", "rebind": True, "reason": RAW}
    assert w.observe(row, rebind)["kind"] == "rebind"
    assert w.fail(row, lost) is None and w.observe(row, rebind) is None
    assert w.fail(row, RuntimeError("down")) is None
    w.observe(row, ready((K1, 0, 49), observed=at(11)))
    again = w.fail(row, lost)
    assert again["kind"] == "access_lost" and RAW not in json.dumps([again, row["watch_state"]])
    assert w.status(row)["state"] == "unavailable" and "access" in w.status(row)["reason"]


def test_outage_observes_cadence_and_other_windows_while_a_meeting_is_due(clock):
    row = record(mode="windows", interval_minutes=15, max_runs=0)
    w.observe(row, ready((K1, 5, 800), (K2, 25, 27)))
    assert w.status(row)["next_check_at"] == at(5).isoformat()
    for minute, expected in [(5, 20), (20, 25), (25, 26.5), (26.5, 41.5), (41.5, 56.5)]:
        clock.now = at(minute)
        notice = w.fail(row, ValueError("down"))
        assert bool(notice) == (minute == 5)
        assert w.status(row)["next_check_at"] == at(expected).isoformat()
        assert not w.due_at(row)


def test_a_cached_answer_before_opening_prompts_only_one_early_recheck(clock):
    row = record(mode="windows", interval_minutes=15)
    answer = ready((K1, 1, 100), observed=NOW, valid=10)
    clock.now = at(2)
    w.observe(row, answer)
    assert w.status(row)["next_check_at"] == at(2.5).isoformat()
    clock.now = at(2.5)
    w.observe(row, answer)
    assert w.status(row)["next_check_at"] == at(17.5).isoformat()
    assert not w.due_at(row)


# --- the table, the reader and the admission pass ----------------------------------------------------------

@pytest.fixture
def feed(q, monkeypatch):
    """The bound adapter's stand-in: what a read answers, what was asked and what the host said."""
    monkeypatch.setattr(w, "_LOOK", {})
    monkeypatch.setattr(w, "_DEFER", {})
    monkeypatch.setattr(w, "_OWED", {})
    monkeypatch.setattr(w, "_IN_FLIGHT", {})
    world = SimpleNamespace(answer=None, during=None, before=None, reads=[], binds=[], sent=[], allowed=[])

    def bind_watch(ctx, tool, arguments):
        if tool != SPEC["tool"]:
            raise ValueError(f"{tool} is not a read tool this task has")
        world.binds.append((ctx.task_id, tool, arguments))
        return {"grant": GRANT}

    def read_watch(root, binding, tool, arguments, *, still_allowed=None):
        """The adapter's order: its preparation (``before``), the host's last word, then the one call it sends."""
        assert binding == {"grant": GRANT} and tool == SPEC["tool"]
        world.allowed.append(still_allowed)
        if world.before is not None:
            world.before()
        if still_allowed is not None and not still_allowed():
            refused = ValueError("not sent")
            refused.code = "read_cancelled"
            raise refused
        world.reads.append(arguments["box"])
        answer = world.answer(arguments) if callable(world.answer) else copy.deepcopy(world.answer)
        if world.during is not None:
            world.during()
        if isinstance(answer, Exception):
            raise answer
        return answer

    adapter = types.ModuleType("ouroboros.watch_reader")
    adapter.bind_watch, adapter.read_watch = bind_watch, read_watch
    monkeypatch.setitem(sys.modules, "ouroboros.watch_reader", adapter)
    monkeypatch.setattr("supervisor.message_bus.send_with_budget",
                        lambda chat, text, **facts: world.sent.append((chat, text, facts)))
    return world


def put(q, sid="w", *, box=BOX, mine=False, row=None, followup=None, **over):
    from ouroboros.consciousness_authority import declared_own_origin

    wanted = normalize_watch({**SPEC, "arguments": {"box": box}, **over})
    q.queue.upsert_scheduled_task(
        {"id": sid, "name": "Letters", "enabled": True, "source": "task_followup", "trigger": wanted["trigger"],
         "task": {"type": "task", "text": "Tell me what changed", "chat_id": 1,
                  "metadata": {"resource_intent": {"kind": "system_repo"}}}, **(row or {})},
        drive_root=q.root, actor="agent", writer_kind="consciousness" if mine else "owner", declare=mine,
        writer_metadata=declared_own_origin({"task_id": "wake"}) if mine else {},
        host_followup=followup or {"followup_relation": {"kind": "independent"},
                                   "followup_origin": {"task_id": "", "root_task_id": ""}},
        host_watch={"arguments": wanted["arguments"], "binding": {"grant": GRANT},
                    **({"equals": wanted["equals"]} if "equals" in wanted else {})})


def stored(q, sid="w"):
    return next(row for row in q.queue.load_schedule_store(q.root)["tasks"] if row["id"] == sid)


def rewrite(q, change, sid="w"):
    from supervisor.queue_schedules import _write_scheduled_tasks

    data = q.queue.load_schedule_store(q.root)
    change(next(row for row in data["tasks"] if row["id"] == sid))
    _write_scheduled_tasks(data, q.root)


def look(q, feed, answer=None, *, sid="w", stop=lambda: False):
    """One reader pass with the row's next check already due (time is not waited for here)."""
    feed.answer = answer
    if (stored(q, sid).get("watch_state") or {}).get("next_check_at"):
        rewrite(q, lambda row: row["watch_state"].update(next_check_at="2000-01-01T00:00:00+00:00"), sid)
    w.read_pass(q.root, stop)


def finish(q):
    from ouroboros.task_results import write_task_result

    for task in list(q.pending):
        write_task_result(q.root, task["id"], "completed", result="done")
    q.pending.clear()


def edit(q, patch, sid="w", **kw):
    return q.queue.patch_scheduled_task(sid, patch, reason="edit", actor="agent", drive_root=q.root, **kw)


def act(q, action, sid="w"):
    return q.queue.mutate_scheduled_task(action, sid, reason="asked", actor="owner:test", drive_root=q.root)


def test_a_change_starts_its_work_once_with_labelled_facts_and_then_the_watch_is_over(q, feed):
    put(q)
    look(q, feed, {"value": "a"})
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and w.status(stored(q))["state"] == "ready", "a baseline starts nothing"
    look(q, feed, {"value": RAW})
    assert w.status(stored(q))["runs"] == 0, "an observed change is not a run"
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    carried = task["metadata"]["schedule_occurrence"]["watch"]
    assert set(carried) == {"label", "tool", "mode", "seq", "count", "first_seen_at", "last_seen_at"}
    assert carried["count"] == 1 and carried["label"] == SPEC["label"] and task["text"] == "Tell me what changed"
    assert RAW not in json.dumps(task) and GRANT not in json.dumps(task) and BOX not in json.dumps(task)
    from ouroboros.context_runtime_facts import task_schedule_fact

    assert task_schedule_fact(task)["schedule_occurrence"]["watch"] == {k: v for k, v in carried.items() if k != "seq"}
    row = stored(q)
    assert row["watch_state"]["runs"] == 1 and row["completed_at"] and not row["enabled"]
    over = w.status(row)["reason"]
    assert w.status(row)["state"] == "limit-reached" and "raise" in over and "task limit" in over and "max_runs" not in over
    finish(q)
    reads = len(feed.reads)
    w.read_pass(q.root)
    assert len(feed.reads) == reads, "a finished watch reads nothing more"
    # Restore does not bring it back; a higher max_runs my human asked for does, its count kept and a new baseline.
    refused = act(q, "restore")
    assert refused["status"] == "consumed_not_rearmed" and refused["detail"] == over
    assert edit(q, {"trigger": {**row["trigger"], "max_runs": 2}})["status"] == "watch_unbound"
    assert stored(q) == row and _change(_root(q), {"max_runs": 2}, "Follow Ann's letters")["ok"]
    row = stored(q)
    assert row["enabled"] and not row.get("completed_at") and row["watch_state"]["runs"] == 1
    assert w.status(row)["state"] == "pending"
    look(q, feed, {"value": "c"})
    q.queue.check_scheduled_tasks()
    assert q.pending == []
    look(q, feed, {"value": "d"})
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1 and stored(q)["watch_state"]["runs"] == 2 and stored(q)["completed_at"]


def test_a_watch_its_source_ended_looks_again_only_when_asked_for_anew(q, feed):
    put(q, mode="windows")
    look(q, feed, ready(observed=datetime.datetime.now(UTC) - datetime.timedelta(seconds=1), state="ended"))
    assert stored(q)["completed_at"] and act(q, "restore")["status"] == "consumed_not_rearmed"
    assert edit(q, {"trigger": {**stored(q)["trigger"], "interval_minutes": 60}})["status"] == "updated"
    assert stored(q)["completed_at"] and not stored(q)["enabled"], "less is not a request to look again"
    assert _change(_root(q), {"interval_minutes": 60}, "Follow Ann's letters")["ok"]
    assert stored(q)["enabled"] and len(feed.binds) == 1, "looking again on a new request binds its read once"
    assert w.status(stored(q)) == {"state": "pending", "runs": 0, "window_limit": 1024, "windows_used": 0}


def test_what_arrives_while_a_run_is_busy_waits_for_the_next_one(q, feed):
    put(q, mode="key", max_runs=0)
    look(q, feed, [])
    look(q, feed, ["m1"])
    q.queue.check_scheduled_tasks()
    [first] = q.pending
    look(q, feed, [f"m{n}" for n in range(1, 201)])
    look(q, feed, [f"m{n}" for n in range(150, 302)])
    q.queue.check_scheduled_tasks()
    assert q.pending == [first], "one run of a schedule at a time"
    finish(q)
    q.queue.check_scheduled_tasks()
    [second] = q.pending
    assert first["metadata"]["schedule_occurrence"]["watch"]["count"] == 1
    assert second["metadata"]["schedule_occurrence"]["watch"]["count"] == 300
    assert stored(q)["watch_state"]["runs"] == 2 and stored(q)["enabled"], "0 runs until stopped"


@pytest.mark.parametrize("change", [
    lambda q: edit(q, {"name": "Letters, renamed"}),
    lambda q: (edit(q, {"trigger": {**stored(q)["trigger"], "label": "Another"}}),
               edit(q, {"trigger": {**stored(q)["trigger"], "label": SPEC["label"]}})),
    lambda q: (act(q, "disable"), act(q, "restore")),
    lambda q: act(q, "disable"),
    lambda q: act(q, "delete"),
])
def test_an_answer_to_a_read_the_row_outlived_changes_nothing(q, feed, change):
    put(q, max_runs=0)
    look(q, feed, "a")
    feed.during = lambda: change(q)
    look(q, feed, "b")
    feed.during = None
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and not stored(q)["watch_state"].get("pending")
    if stored(q)["enabled"] and not stored(q).get("delete_requested_at"):
        look(q, feed, "b")  # read again as the row now stands: the change is still found
        q.queue.check_scheduled_tasks()
        assert len(q.pending) == 1


def test_an_observed_change_waits_for_a_new_read_after_a_restart(q, feed, monkeypatch):
    put(q)
    look(q, feed, "a")
    look(q, feed, "b")
    monkeypatch.setattr(w, "_BOOT", "another-process")
    monkeypatch.setattr(w, "_LOOK", {})
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and w.reads_due(q.root, datetime.datetime.now(UTC).timestamp()), "the pass wakes the reader"
    feed.answer = "b"
    w.read_pass(q.root)
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1


def test_a_claim_interrupted_before_admission_is_dropped_when_its_window_is_gone(q, feed):
    from supervisor import schedule_occurrence

    real = datetime.datetime.now(UTC) - datetime.timedelta(seconds=1)
    put(q, mode="windows")
    look(q, feed, ready((K1, 0, 60), observed=real))
    rewrite(q, lambda row: schedule_occurrence.claim(row, w.due_at(row)))  # the process went between claim and admission
    assert stored(q)["occurrence"]["watch"]["windows"][0]["key"] == K1
    look(q, feed, ready(observed=datetime.datetime.now(UTC) - datetime.timedelta(milliseconds=1)))  # cancelled
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and not stored(q).get("occurrence") and not stored(q)["watch_state"].get("runs")
    real = datetime.datetime.now(UTC) - datetime.timedelta(milliseconds=1)
    look(q, feed, ready((K1, 0, 60), observed=real))
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert task["metadata"]["schedule_occurrence"]["watch"]["windows"] == ready((K1, 0, 60), observed=real)["windows"]


def test_each_read_asks_again_for_stop_panic_own_time_and_holds(q, feed, monkeypatch):
    from supervisor import state

    def own_time(on):
        state.update_state(lambda st: st.update(bg_consciousness_enabled=on), confirm=("bg_consciousness_enabled",))

    own_time(True)
    put(q, "own-1", box="1", mine=True)
    put(q, "own-2", box="2", mine=True)
    feed.answer, feed.during = "a", lambda: own_time(False)  # switched off while the first read runs
    w.read_pass(q.root)
    assert feed.reads == ["1"], "the second is the mind's own too"
    put(q, "theirs", box="3")
    feed.during = None
    w.read_pass(q.root)
    assert feed.reads == ["1", "3"], "my human's watch does not depend on that switch"
    put(q, "next", box="4")
    stopped = []
    for press, stop in ((lambda: stopped.append(True), lambda: bool(stopped)), (lambda: monkeypatch.setattr(
            "ouroboros.consciousness.panic_blocks_wake", lambda root: True), lambda: False)):
        w._LOOK.clear()
        feed.during = press  # pressed while the read runs
        w.read_pass(q.root, stop)
        assert "watch_state" not in stored(q, "next"), "an answer after Stop or Panic is discarded"
    feed.during = None
    w._LOOK.clear()
    w.read_pass(q.root)
    assert feed.reads == ["1", "3", "4", "4"], "and while it holds nothing is read"


def test_more_rows_than_one_pass_reads_are_read_in_turn(q, feed):
    for n in range(10):
        put(q, f"w{n}", box=str(n))
    feed.answer = lambda arguments: TimeoutError() if arguments["box"] < "8" else "a"
    w.read_pass(q.root)
    assert len(feed.reads) == w.READS_PER_PASS
    assert w.reads_due(q.root, datetime.datetime.now(UTC).timestamp()), "the rest are owed at once"
    w.read_pass(q.root)
    assert sorted(feed.reads) == [str(n) for n in range(10)], "eight failing rows do not starve the others"
    feed.answer = AssertionError("nothing is due")
    w.read_pass(q.root)
    assert len(feed.reads) == 10


@pytest.mark.parametrize("recorded", [True, False])
def test_a_watch_set_while_another_read_is_blocked_is_still_looked_at(q, feed, recorded, monkeypatch):
    put(q, box="slow")

    def meanwhile():
        put(q, "new", box="new")
        q.queue.check_scheduled_tasks()  # the admission pass notes the newer table while the reader waits

    feed.answer, feed.during = "a", meanwhile
    with monkeypatch.context() as patch:
        if not recorded:  # the reader then knows only the table as it was before the new watch
            patch.setattr(w, "observe", lambda *args: (_ for _ in ()).throw(OSError("the answer was not written")))
        w.read_pass(q.root)
    feed.during = None
    assert w.reads_due(q.root, datetime.datetime.now(UTC).timestamp())
    w.read_pass(q.root)
    assert feed.reads == ["slow", "new"]


def test_without_a_watch_the_reader_opens_nothing(q, feed, monkeypatch):
    q.queue.upsert_scheduled_task({"id": "daily", "trigger": {"type": "cron", "expr": "0 9 * * *"},
                                   "task": {"text": "Morning"}}, drive_root=q.root, writer_kind="owner")
    q.queue.check_scheduled_tasks()
    assert not w.reads_due(q.root, 9e12), "no thread is started"
    monkeypatch.setattr("supervisor.queue_schedules.load_schedule_store", lambda root: pytest.fail("the table was read"))
    w.read_pass(q.root)


def test_an_outage_is_said_once_without_a_model(q, feed):
    put(q)
    lost = ValueError(f"{RAW} refused")
    lost.code = "access_lost"
    for _ in range(3):
        look(q, feed, lost)
    [(chat, text, facts)] = feed.sent
    assert chat == 1 and SPEC["label"] in text and (facts["role"], facts["system_type"]) == ("system", "schedule_watch_notice")
    assert RAW not in json.dumps([text, facts], default=str) and RAW not in json.dumps(stored(q))
    q.queue.check_scheduled_tasks()
    assert q.pending == []
    look(q, feed, "a")
    look(q, feed, lost)
    assert len(feed.sent) == 2, "a new outage after a good read"


@pytest.mark.parametrize("already_admitted", [False, True], ids=["missed", "already-admitted"])
def test_read_timeout_crossing_a_known_window_notifies_once_without_admission(q, feed, clock, monkeypatch, already_admitted):
    from tests._schedule_inputs import _clock

    put(q, mode="windows", max_runs=0)
    look(q, feed, ready((K1, 1, 2), (K2, 20, 30)))
    clock.now = at(1)
    if already_admitted:
        rewrite(q, lambda row: row["watch_state"].update(admitted=[w._digest(K1)]))
    error = TimeoutError(RAW)
    error.code = "read_timeout"
    feed.during = lambda: setattr(clock, "now", at(2.25))
    look(q, feed, error)  # the adapter returns the same typed error as the duty's 75-second timeout
    feed.during = None
    clock.now = at(3)
    look(q, feed, error)
    _clock(monkeypatch).instant = clock.now
    q.queue.check_scheduled_tasks()
    assert not q.pending and not w.due_at(stored(q))
    if already_admitted:
        assert not feed.sent
    else:
        [(_, _, facts)] = feed.sent
        notice = facts["progress_meta"]["notice"]
        assert notice["code"] == "schedule_watch_outage" and notice["step"] == "retry_self"
        assert at(1).isoformat() in notice["details"] and at(2).isoformat() in notice["details"]


def test_changed_binding_needs_rebind_but_a_temporarily_disabled_read_can_recover(q, feed):
    put(q)
    before = stored(q)["watch"]
    look(q, feed, "baseline")
    lost, changed = ValueError(RAW), ValueError(RAW)
    lost.code, changed.code = "access_lost", "binding_changed"
    look(q, feed, lost)
    look(q, feed, "baseline")  # same saved binding is usable again
    assert w.status(stored(q))["state"] == "ready"
    look(q, feed, changed)
    look(q, feed, changed)
    assert [facts["progress_meta"]["notice"]["step"] for _, _, facts in feed.sent] == ["restore_access", "rebind_watch"]
    assert stored(q)["watch"] == before and RAW not in json.dumps(feed.sent, default=str)
    q.queue.check_scheduled_tasks()
    assert not q.pending


def test_rebind_notifies_before_the_first_window_and_keeps_polling(q, feed, clock, monkeypatch):
    from ouroboros.host_notice import notice_line

    put(q, mode="windows", max_runs=0)
    before = stored(q)
    feed.answer = {"state": "unavailable", "rebind": True, "reason": RAW, "windows": [RAW]}
    w.read_pass(q.root)
    [(chat, text, facts)] = feed.sent
    assert chat == 1 and (facts["role"], facts["system_type"]) == ("system", "schedule_watch_notice")
    row = {"text": text, **facts, **facts["progress_meta"]}
    assert row["notice"]["code"] == "schedule_watch_rebind"
    assert row["notice"]["step"] == "rebind_watch"
    assert SPEC["label"] in notice_line(row, "") and "set up this subscription again" in notice_line(row, "")
    first = stored(q)
    status = w.status(first)
    assert status["state"] == "unavailable" and status["runs"] == 0 and "due_at" not in status
    assert first["trigger"] == before["trigger"] and first["watch"] == before["watch"]
    assert first["enabled"] and not first.get("completed_at")
    assert RAW not in json.dumps([first, row, status], default=str)
    assert status["next_check_at"] == at(15).isoformat()
    clock.now = at(14)
    w.read_pass(q.root)
    assert feed.reads == [BOX]
    clock.now = at(15)
    w.read_pass(q.root)
    assert feed.reads == [BOX, BOX] and len(feed.sent) == 1
    monkeypatch.setattr(w, "_BOOT", "after-restart")
    w._LOOK.clear()
    w.read_pass(q.root)
    assert feed.reads == [BOX, BOX, BOX] and len(feed.sent) == 1
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and not w.due_at(stored(q))

    rebind = feed.answer
    look(q, feed, ready((K1, 0, 60), observed=clock.now))
    assert [item["key"] for item in w.claim_payload(stored(q))["windows"]] == [K1]
    look(q, feed, rebind)
    assert len(feed.sent) == 2 and w.due_at(stored(q)) == ""
    assert w.status(stored(q))["runs"] == 0 and not stored(q).get("completed_at")


def test_lost_selection_escalates_one_due_outage_without_starting_work(q, feed, clock):
    put(q, mode="windows", max_runs=0)
    look(q, feed, ready((K1, 5, 60)))
    outage = TimeoutError(RAW)
    rebind = {"state": "unavailable", "rebind": True, "reason": RAW}
    outage_code, rebind_code = "schedule_watch_outage", "schedule_watch_rebind"
    steps = [
        (4, outage, []),
        (5, outage, [outage_code]),
        (6, rebind, [outage_code, rebind_code]),
        (7, outage, [outage_code, rebind_code]),
        (8, rebind, [outage_code, rebind_code]),
        (9, rebind, [outage_code, rebind_code]),
        (10, ready(observed=at(10)), [outage_code, rebind_code]),
        (11, rebind, [outage_code, rebind_code, rebind_code]),
    ]
    for minute, answer, expected in steps:
        clock.now = at(minute)
        look(q, feed, answer)
        assert [facts["progress_meta"]["notice"]["code"] for _, _, facts in feed.sent] == expected
        q.queue.check_scheduled_tasks()
        assert q.pending == [] and not w.due_at(stored(q))

    assert feed.sent[1][2]["progress_meta"]["notice"]["step"] == "rebind_watch"
    assert RAW not in json.dumps([feed.sent, stored(q)], default=str)


@pytest.mark.parametrize("window_due", [None, 8, 5], ids=["no-window", "before-due", "after-due-outage"])
def test_prepared_access_loss_notifies_once_per_outage_and_rebind_takes_priority(q, feed, clock, window_due):
    put(q, mode="windows", max_runs=0)
    before = stored(q)
    unavailable = {"state": "unavailable", "reason": RAW, "windows": [RAW]}
    lost = {**unavailable, "access_lost": True}
    outage, access, rebind = "retry_self", "restore_access", "rebind_watch"
    steps = []
    expected = []
    if window_due is not None:
        look(q, feed, ready((K1, window_due, 60)))
    if window_due == 5:
        steps.extend([(4, unavailable, []), (5, unavailable, [outage])])
        expected = [outage]
    steps.extend([
        (6, lost, [*expected, access]),
        (7, lost, [*expected, access]),
        (8, unavailable, [*expected, access]),
        (9, {**lost, "rebind": True}, [*expected, access, rebind]),
        (10, ready(observed=at(10)), [*expected, access, rebind]),
        (11, lost, [*expected, access, rebind, access]),
    ])
    for minute, answer, expected_steps in steps:
        clock.now = at(minute)
        look(q, feed, answer)
        assert [facts["progress_meta"]["notice"]["step"] for _, _, facts in feed.sent] == expected_steps
        q.queue.check_scheduled_tasks()
        assert q.pending == [] and not w.due_at(stored(q))

    for chat, _, facts in feed.sent:
        notice = facts["progress_meta"]["notice"]
        if notice["step"] != access:
            continue
        assert (chat, facts["role"], facts["system_type"]) == (1, "system", "schedule_watch_notice")
        assert notice["code"] == "schedule_watch_access_lost"
        assert "access to this read was lost" in notice["details"] and "Due:" not in notice["details"]
    after = stored(q)
    assert after["watch"] == before["watch"] and after["enabled"]
    assert w.status(after)["state"] == "unavailable" and RAW not in json.dumps([feed.sent, after], default=str)


@pytest.mark.parametrize("mode,fields", [
    ("windows", {}), ("windows", {"rebind": False}), ("windows", {"rebind": 1}),
    ("windows", {"rebind": "true"}), ("windows", {"rebind": None}), ("change", {"rebind": True}),
])
def test_only_literal_rebind_true_on_unavailable_windows_notifies_early(clock, mode, fields):
    row = record(mode=mode)
    assert w.observe(row, {"state": "unavailable", **fields}) is None

    window = record(mode="windows")
    assert w.observe(window, {**ready(), "rebind": True}) is None
    assert w.status(window)["state"] == "ready"


@pytest.mark.parametrize("flag", [False, 1, "true", None])
def test_non_true_access_flag_retries_and_notifies_only_when_due(clock, flag):
    row = record(mode="windows")
    w.observe(row, ready((K1, 5, 60)))
    ordinary = {"state": "unavailable", "access_lost": flag}
    assert w.observe(row, ordinary, now=at(4)) is None
    assert w.status(row)["state"] == "unavailable"
    notice = w.observe(row, ordinary, now=at(5))
    assert notice["kind"] == "outage" and notice["due_at"] == at(5).isoformat()
    assert w.observe(row, ordinary, now=at(6)) is None


def test_literal_access_flag_is_only_meaningful_on_unavailable_windows(clock):
    scalar = record(mode="change")
    assert w.observe(scalar, {"state": "unavailable", "access_lost": True}) is None
    assert w.status(scalar)["state"] == "ready"
    window = record(mode="windows")
    assert w.observe(window, {**ready(), "access_lost": True}) is None
    assert w.status(window)["state"] == "ready"


# --- what every reader of the table sees -------------------------------------------------------------------

def _client(q):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway import schedules
    from ouroboros.gateway.state import api_contract

    app = Starlette(routes=[Route("/api/contract", endpoint=api_contract, methods=["GET"]),
                            Route("/api/schedules", endpoint=schedules.api_schedules_list, methods=["GET"]),
                            Route("/api/schedules", endpoint=schedules.api_schedules_upsert, methods=["POST"]),
                            Route("/api/schedules/{schedule_id}/action", endpoint=schedules.api_schedules_action,
                                  methods=["POST"])])
    app.state.drive_root = q.root
    return TestClient(app)


@pytest.mark.parametrize("phase", ["new", "ready", "claimed", "held", "disabled", "withdrawn", "over", "ended",
                                   "interval-edited", "re-enabled", "other-process"])
def test_every_projection_shows_the_state_and_never_the_read(q, feed, monkeypatch, phase):
    from ouroboros.tools.followup import _manage_schedules
    from supervisor import schedule_occurrence
    from supervisor.schedule_view import decorate, digest, lifecycle_receipt_row
    from tests.test_schedule_followup import _ctx

    put(q, mode="windows")
    real = datetime.datetime.now(UTC) - datetime.timedelta(seconds=1)
    if phase != "new":
        look(q, feed, ready((K1, 0 if phase in ("claimed", "over") else 30, 60), observed=real))
    if phase == "claimed":
        rewrite(q, lambda row: schedule_occurrence.claim(row, w.due_at(row)))
    elif phase == "held":
        rewrite(q, lambda row: row.update(followup_hold={"hold_id": "h", "reason": "origin_stopped"}))
    elif phase == "disabled":
        act(q, "disable")
    elif phase == "withdrawn":
        act(q, "delete")
    elif phase == "over":
        q.queue.check_scheduled_tasks()
        assert len(q.pending) == 1
    elif phase == "ended":
        look(q, feed, ready(observed=real, state="ended"))
    elif phase == "interval-edited":
        assert edit(q, {"trigger": {**stored(q)["trigger"], "interval_minutes": 30}})["status"] == "updated"
    elif phase == "re-enabled":
        act(q, "disable")
        act(q, "restore")
        assert stored(q)["enabled"]
    elif phase == "other-process":  # the tool views are a worker's; the HTTP door is in the reader's own process
        monkeypatch.setattr(w, "_BOOT", "a-worker-not-the-reader")
    row, client, now = stored(q), _client(q), datetime.datetime.now(UTC)
    [listed] = client.get("/api/schedules").json()["tasks"]
    ctx = _ctx(q.root.parent)
    got = json.loads(_manage_schedules(ctx, "get", schedule_id="w"))["schedule"]
    [mine] = json.loads(_manage_schedules(ctx, "list"))["tasks"]
    pending = phase in ("new", "disabled", "withdrawn", "interval-edited", "re-enabled")
    state = "pending" if pending else {"over": "limit-reached", "ended": "ended"}.get(phase, "ready")
    for view in (listed, got, mine):
        assert view["trigger"] == row["trigger"] == {"type": "watch", "tool": "read_feed", "mode": "windows",
            "interval_minutes": 30 if phase == "interval-edited" else 15, "max_runs": 1, "label": SPEC["label"]}
        status = view["watch_status"]
        said = "pending" if phase == "other-process" and view is listed else state  # no read since this boot
        assert status["state"] == said and status["runs"] == (1 if phase == "over" else 0)
        assert set(status) <= {"state", "last_checked_at", "last_success_at", "next_check_at", "due_at", "runs",
                               "last_triggered_at", "reason", "window_limit", "windows_used"}
        assert status["window_limit"] == 1024 and status["windows_used"] == (1 if phase == "over" else 0)
        assert bool(status.get("reason")) is (phase in ("over", "ended"))
        assert bool(status.get("due_at")) is (said == "ready" and phase != "held")
        if phase in ("interval-edited", "re-enabled"):
            assert "next_check_at" not in status and status["last_success_at"] == row["watch_state"]["last_success_at"]
    receipt = client.post("/api/schedules/w/action", json={"action": "disable", "reason": "enough"}).json()
    assert receipt["schedule"]["watch_status"]["state"] == (state if phase in ("over", "ended") else "pending")
    surfaces = [listed, got, mine, receipt, decorate(row, now), digest([row], now), json.loads(_manage_schedules(ctx, "list")),
                lifecycle_receipt_row(row, agent=True), lifecycle_receipt_row(row, agent=False),
                *[path.read_text(encoding="utf-8") for path in (q.root / "logs").rglob("*") if path.is_file()]]
    for surface in surfaces:
        text = surface if isinstance(surface, str) else json.dumps(surface, default=str)
        assert not [private for private in (GRANT, BOX, K1, "watch_state", w._digest(K1)) if private in text], text[:400]


def test_after_a_restart_the_http_list_owes_a_recheck_until_a_new_answer(q, feed, monkeypatch):
    """A worker or a tool cannot know the reader's boot; GET runs in the reader's process and can. The past check
    times stay, the old ready word and its future times do not, and nothing is written by looking."""
    put(q, mode="windows", max_runs=0)
    real = datetime.datetime.now(UTC) - datetime.timedelta(seconds=1)
    look(q, feed, ready((K1, 30, 60), observed=real))
    before, client = stored(q), _client(q)

    def shown():
        [row] = client.get("/api/schedules").json()["tasks"]
        return row["watch_status"]

    first = shown()
    assert first["state"] == "ready" and first["due_at"] and first["next_check_at"]
    monkeypatch.setattr(w, "_BOOT", "after-restart")
    status = shown()
    assert status["state"] == "pending" and "due_at" not in status and "next_check_at" not in status
    for key in ("last_checked_at", "last_success_at"):
        assert status[key] == first[key] == before["watch_state"][key]
    assert stored(q) == before, "a look writes nothing"
    assert w.status(before)["state"] == "ready", "a process that is not the reader keeps the stored word"

    def owner(action):  # an agent's restore would make the row wait for my own time
        return q.queue.mutate_scheduled_task(action, "w", reason="asked", actor="owner:test", drive_root=q.root,
                                             writer_kind="owner")

    owner("disable")
    assert shown()["state"] == "pending" and shown()["last_success_at"] == first["last_success_at"]
    owner("restore")
    assert stored(q)["enabled"]
    status = shown()
    assert status["state"] == "pending" and "due_at" not in status
    w._LOOK.clear()
    look(q, feed, ready((K1, 30, 60), observed=real))
    assert shown()["state"] == "ready" and shown()["due_at"]


# --- who may set a watch -----------------------------------------------------------------------------------

ASK = "Follow Ann's letters for me and tell me when something new comes."


def _root(q, *, words=ASK, metadata=None):
    from ouroboros.loop_messages import _initialize_owner_directives
    from tests.test_owner_words_carried import _owner_root

    ctx = _owner_root(q.root.parent, {"origin_message_ref": {"chat_id": 1, "client_message_id": "m-1"}, **(metadata or {})})
    ctx.current_chat_id = 1
    _initialize_owner_directives(ctx, [{"role": "user", "content": words}])
    return ctx


def _set(ctx, **over):
    from ouroboros.tools.followup import _handle_schedule_followup

    return _handle_schedule_followup(ctx, **{"relation": "independent", "objective": "Tell what came.", "watch": SPEC,
                                             "owner_words": "Follow Ann's letters", **over})


def test_my_humans_words_bind_one_exact_read(q, feed):
    reply = _set(_root(q))
    assert reply.startswith("FOLLOWUP_SCHEDULED")
    assert all(fact in reply for fact in ("watch", SPEC["label"], "read_feed", "15 min"))
    assert "only the baseline" in reply and "at most 1 time(s)" in reply and BOX not in reply
    assert feed.binds == [("root-1", "read_feed", {"box": BOX})]
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    assert row["watch"]["arguments"] == {"box": BOX} and row["watch"]["binding"] == {"grant": GRANT}
    assert row["watch"]["bound_by"]["cited"] == "Follow Ann's letters" and row["writer_kind"] == "owner"
    assert "until stopped" in _set(_root(q), watch={**SPEC, "max_runs": 0})


def _change(ctx, watch, words="", sid="w"):
    from ouroboros.tools.followup import _manage_schedules

    return json.loads(_manage_schedules(ctx, "update", schedule_id=sid, reason="asked", watch=watch, owner_words=words))


@pytest.mark.parametrize("more", [
    {"interval_minutes": 14}, {"max_runs": 3}, {"max_runs": 0}, {"path": ["items", 1]}, {"equals": "open"},
    {"mode": "change"}, {"tool": "read_feed", "arguments": {"box": "other"}}])
def test_asking_for_more_takes_my_humans_words_and_asking_for_less_does_not(q, feed, more):
    put(q, mode="equals", equals="done", path=["items", 0], max_runs=2)
    before, ctx = stored(q), _root(q)
    trigger = {**before["trigger"], **{key: value for key, value in more.items() if key in WATCH_TRIGGER_KEYS}}
    if trigger != before["trigger"]:  # the Schedules form and any writer without the cite: the same refusal
        form = _client(q).post("/api/schedules", json={"id": "w", "trigger": trigger, "task": {"text": "x"}})
        assert form.status_code == 400 and form.json()["error"]
        assert edit(q, {"trigger": trigger})["status"] in ("watch_unbound", "invalid_template")
    if "tool" not in more:  # another read is refused before the row is even written (FOLLOWUP_WATCH_OWNER_WORDS)
        assert _change(ctx, more)["status"] == "watch_unbound"
    assert stored(q) == before and feed.binds == []
    assert _change(ctx, more, "Follow Ann's letters")["ok"] and len(feed.binds) == 1, "a cited widening binds once"
    row = stored(q)
    assert row["watch"]["bound_by"]["cited"] == "Follow Ann's letters" and row["watch"]["binding"] == {"grant": GRANT}
    less = {"interval_minutes": 60, "max_runs": 1, "label": "Ann's letters"}
    assert _change(ctx, less)["ok"] and stored(q)["watch"] == row["watch"]


@pytest.mark.parametrize("over, words", [
    ({"owner_words": ""}, "FOLLOWUP_WATCH_OWNER_WORDS"), ({"owner_words": "Read everything"}, "OWNER_WORDS_UNVERIFIED"),
    ({"watch": {**SPEC, "tool": "send_letter"}}, "send_letter is not a read tool"),
    ({"watch": {**SPEC, "arguments": None}}, "FOLLOWUP_WATCH_INVALID"), ({"watch": "Ann"}, "FOLLOWUP_WATCH_INVALID"),
    ({"cron": "0 9 * * *"}, "FOLLOWUP_TRIGGER_REQUIRED"), ({"notify": True}, "FOLLOWUP_NOTIFY_WATCH"),
])
def test_a_refused_watch_writes_nothing(q, feed, over, words):
    assert words in _set(_root(q), **over)
    assert q.queue.load_schedule_store(q.root)["tasks"] == [] and feed.binds == []


LETTER = {"peer_letter": {"place_id": "b", "link_id": "link-0001", "letter_id": "l", "sender_label": "Laptop"}}


@pytest.mark.parametrize("metadata, contract", [
    ({"delegation_role": "subagent", "parent_task_id": "p"}, {"delegation_role": "subagent"}),
    ({"presence": {"binding_id": "place-1"}}, {}),
    ({"presence_binding_authority": {"binding_id": "place-1"}}, {"capability_ceiling": {}}), (LETTER, {}),
])
def test_no_delegated_place_or_letter_work_sets_or_changes_a_watch(q, feed, metadata, contract):
    from ouroboros.tools.followup import _manage_schedules
    from ouroboros.tools.followup_trigger import _door

    put(q)
    ctx = _root(q, metadata=metadata)
    ctx.task_contract = {**ctx.task_contract, **contract}
    before = stored(q)
    assert _door(ctx) and not _door(_root(q)), "refused where a read is bound, whatever its callers check first"
    assert not _set(ctx, destination="place").startswith("FOLLOWUP_SCHEDULED")
    assert not _set(ctx, relation="related").startswith("FOLLOWUP_SCHEDULED")
    _manage_schedules(ctx, "update", schedule_id="w", reason="mine now", owner_words="Follow Ann's letters",
                      watch={"tool": "read_feed", "arguments": {"box": "elsewhere"}})
    assert feed.binds == [] and q.queue.load_schedule_store(q.root)["tasks"] == [before]


def test_neither_a_form_nor_a_template_mints_or_changes_a_read(q, feed):
    client, trigger = _client(q), {"type": "watch", **{k: v for k, v in SPEC.items() if k != "arguments"}, "max_runs": 1}
    body = {"id": "forged", "trigger": trigger, "task": {"text": "x"},
            "watch": {"arguments": {"box": BOX}, "binding": {"grant": GRANT}},
            "watch_state": {"state": "ready", "pending": [{"seq": 1, "at": NOW.isoformat(), "count": 1}]}}
    refused = client.post("/api/schedules", json=body)
    assert refused.status_code == 400 and "owner's words" in refused.json()["error"]
    from supervisor.queue_schedules import ScheduleRefused

    with pytest.raises(ScheduleRefused, match="owner's words"):
        q.queue.upsert_scheduled_task(body, drive_root=q.root, actor="agent")
    assert q.queue.load_schedule_store(q.root)["tasks"] == []
    put(q)
    private, task = stored(q)["watch"], {"text": "Tell me what changed", "chat_id": 1}
    kept = client.post("/api/schedules", json={**body, "id": "w", "trigger": {**trigger, "interval_minutes": 60}, "task": task})
    assert kept.status_code == 200 and GRANT not in kept.text and stored(q)["trigger"]["interval_minutes"] == 60
    assert stored(q)["watch"] == private and not (stored(q).get("watch_state") or {}).get("pending")
    assert client.post("/api/schedules", json={**body, "id": "w", "trigger": trigger}).status_code == 400, "faster again"
    assert stored(q)["watch"] == private and stored(q)["trigger"]["interval_minutes"] == 60


def test_the_published_contract_describes_an_existing_watch_edit_the_gateway_accepts(q):
    from ouroboros.gateway.client_contracts import ScheduleUpsertRequest
    from ouroboros.gateway.schema import validate_ingress

    put(q, path=["runs", 0, "state"])
    original = stored(q)
    body = {"id": "w", "name": original["name"], "task": {"text": original["task"]["text"], "chat_id": 1},
            "trigger": {**original["trigger"], "interval_minutes": 60, "label": "Letters to review"}}
    client = _client(q)
    response = client.get("/api/contract")
    assert response.status_code == 200
    document = response.json()
    endpoint = next(row for row in document["http"] if (row["method"], row["path"]) == ("POST", "/api/schedules"))
    [name] = endpoint["request"]["schemas"]
    shape = document["schemas"][name]["properties"]["trigger"]
    assert shape["required"] == ["type"]
    assert shape["properties"]["type"]["enum"] == ["cron", "once", "watch"]
    assert shape["properties"].keys() - {"expr", "run_at"} == set(WATCH_TRIGGER_KEYS)
    assert not {"arguments", "binding", "watch", "watch_state", "equals"} & document["schemas"][name]["properties"].keys()
    assert not validate_ingress(body, ScheduleUpsertRequest)
    assert validate_ingress({**body, "trigger": {**body["trigger"], "path": [True]}}, ScheduleUpsertRequest)
    edited = client.post("/api/schedules", json=body)
    assert edited.status_code == 200 and edited.json()["ok"]
    assert edited.json()["schedule"]["trigger"] == body["trigger"]
    assert stored(q)["watch"] == original["watch"] and GRANT not in edited.text and BOX not in edited.text


def test_the_next_edit_wins_over_one_prepared_from_an_older_watch(q, feed):
    put(q)
    basis = w.edit_basis(stored(q))
    edit(q, {"trigger": {**stored(q)["trigger"], "interval_minutes": 60}})
    late = edit(q, {"trigger": stored(q)["trigger"], "watch": {"basis": basis, "private": stored(q)["watch"]}})
    assert late["status"] == "watch_changed" and late["changed"] is False


def _owner_dm_followup(q):
    """The row to migrate: independent owner work begun in the owner's confirmed DM, with its stored delivery binding."""
    from ouroboros.owner_words import PLACE_CONFIRMED
    from ouroboros.presence_authority import presence_ceiling_payload
    from ouroboros.tools.followup import _handle_schedule_followup
    from tests.test_presence_own_work import _ceiling
    from tests.test_safety_schedule_kinds import _focus_origin

    ctx = _root(q, words="(a confirmed account wrote)", metadata={
        **_focus_origin(), "presence": {"binding_id": "owner-dm", "conversation_key": "tg:1:1:0",
                                        "actor": {"owner_confirmed": True}}})
    ctx.task_contract = {**ctx.task_contract, "capability_ceiling": presence_ceiling_payload(_ceiling())}
    ctx._owner_directives = [{"source": PLACE_CONFIRMED, "content": "Prepare me for my meetings here", "msg_id": "dm-1"}]
    reply = _handle_schedule_followup(ctx, relation="independent", destination="place", cron="*/15 * * * *",
                                      objective="Prepare me for the next meeting.", owner_words="Prepare me for my meetings")
    assert reply.startswith("FOLLOWUP_SCHEDULED"), reply
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    return ctx, row


def test_an_existing_follow_up_of_the_owners_dm_changes_only_its_trigger(q, feed):
    from ouroboros.presence_context import _own_promises_section
    from ouroboros.tools.followup import _manage_schedules
    from supervisor.queue_schedules import _task_from_schedule

    place_ctx, before = _owner_dm_followup(q)
    assert before["writer_kind"] == "owner" and before["task"]["metadata"]["presence"]["binding_id"] == "owner-dm"
    presence = {"place": {}, "event": {"conversation_key": "tg:1:1:0"}}
    assert "cron */15 * * *" in _own_promises_section(q.root, presence, "owner-dm")
    ctx = _root(q, words="Make it a subscription: check my calendar and wake only when a meeting needs preparing.")
    watch = {"tool": "read_feed", "arguments": {"box": BOX}, "label": "Meetings to prepare for", "interval_minutes": 10,
             "mode": "windows", "max_runs": 0}
    ask = {"schedule_id": before["id"], "reason": "My human chose subscriptions", "watch": watch}
    assert "FOLLOWUP_WATCH_OWNER_WORDS" in _manage_schedules(ctx, "update", **ask)
    assert q.queue.load_schedule_store(q.root)["tasks"] == [before]
    reply = _manage_schedules(ctx, "update", owner_words="check my calendar", **ask)
    answer = json.loads(reply)
    assert answer["ok"] and answer["changed_fields"] == ["trigger", "watch"] and "author_changed" not in answer
    assert GRANT not in reply and BOX not in reply
    assert answer["schedule"]["watch_status"] == {"state": "pending", "runs": 0, "window_limit": 1024, "windows_used": 0}
    after = stored(q, before["id"])
    moved = {"trigger", "watch", "watch_state", "updated_at", "next_run_at"}
    assert {k: v for k, v in after.items() if k not in moved} == {k: v for k, v in before.items() if k not in moved}
    assert _task_from_schedule(after)["metadata"]["presence"] == before["task"]["metadata"]["presence"]
    section = _own_promises_section(q.root, presence, "owner-dm")
    assert f"- {before['id']} [active; watch " in section and "cron None" not in section
    assert 'watch {"label": "Meetings to prepare for", "tool": "read_feed", "mode": "windows", ' \
           '"interval_minutes": 10, "state": "pending", "runs": 0}' in section
    assert 'action="delete"' in section and "withdraw" in section and "future runs" in section
    assert all(fact in section for fact in ("edit a watch", "owner", "private root work"))
    assert not any(secret in section for secret in (BOX, GRANT, "arguments", "binding"))
    assert not _own_promises_section(q.root, presence, "other-dm")
    # Its interval alone changes with no new words, and binds nothing again.
    assert json.loads(_manage_schedules(ctx, "update", schedule_id=before["id"], reason="Less often",
                                        watch={"interval_minutes": 20}))["changed_fields"] == ["trigger"]
    assert len(feed.binds) == 1 and stored(q, before["id"])["watch"] == after["watch"]
    # The work learns which window it is for; the read stays private in its own schedule too.
    real = datetime.datetime.now(UTC) - datetime.timedelta(milliseconds=1)
    look(q, feed, ready((K1, 0, 60), (K2, 90, 120), observed=real), sid=before["id"])
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert task["metadata"]["presence"]["binding_id"] == "owner-dm" and task["text"] == before["task"]["text"]
    facts = task["metadata"]["schedule_occurrence"]["watch"]
    assert facts["windows"] == ready((K1, 0, 60), observed=real)["windows"] and facts["label"] == watch["label"]
    assert set(facts) == {"label", "tool", "mode", "seq", "windows", "observed_at"}
    seen = _manage_schedules(ctx, "get", schedule_id=before["id"])
    assert not [private for private in (GRANT, BOX, K1, K2) if private in seen]
    section = _own_promises_section(q.root, presence, "owner-dm")
    assert '"interval_minutes": 20, "state": "ready", "runs": 1' in section
    assert not any(secret in section for secret in (BOX, GRANT, K1, K2))
    rewrite(q, lambda row: w.observe(row, {"state": "unavailable", "reason": RAW}), sid=before["id"])
    section = _own_promises_section(q.root, presence, "owner-dm")
    assert '"state": "unavailable", "runs": 1, "reason": "the source reported it is unavailable"' in section
    assert RAW not in section
    receipt = json.loads(_manage_schedules(place_ctx, "delete", schedule_id=before["id"], reason="No more prep"))
    assert receipt["status"] == "withdrawn" and receipt["changed"] is True
    assert not _own_promises_section(q.root, presence, "owner-dm")
    assert q.pending == [task], "withdrawal leaves the already admitted work alone"


# --- the reader's boundaries (kernel review r3: #3, #4, #5, #6, #16, #18, #19, #21, #22, #23) ------------------

def _restart_episode(q):
    from supervisor.followup_policy import record_restart

    record_restart(q.root)


def test_compaction_keeps_a_claimed_count_on_its_side_of_the_claim(clock):
    """#6: the row write after an admission was lost, so its claim stays while 16 more arrive; its recovery takes
    away what the claim carried and leaves the 16 later ones, never 17."""
    row = record(mode="key", max_runs=0)
    w.observe(row, [])
    w.observe(row, ["m0"])
    row["occurrence"] = {"token": "t1", "task_id": "run-t1", "phase": "claimed", "watch": w.claim_payload(row)}
    assert row["occurrence"]["watch"]["seq"] == row["watch_state"]["pending"][0]["seq"]
    for step in range(16):  # one new item an answer
        clock.now = at(step + 1)
        w.observe(row, [f"m{n}" for n in range(step + 2)])
    assert len(row["watch_state"]["pending"]) == 16
    w.advance(row, row.pop("occurrence"))
    assert sum(item["count"] for item in row["watch_state"]["pending"]) == 16 and row["watch_state"]["runs"] == 1


def test_the_shown_reason_is_plain_and_field_diagnostics_stay_beside_it(clock):
    row = record(path=["value"], max_runs=0)
    notice = w.observe(row, {"other": 1})
    unusable = w.status(row)
    assert notice is None and unusable["reason"] and "value" not in unusable["reason"], "no field name in the reason"
    assert "['value']" in unusable["detail"]
    w.fail(row, RuntimeError(RAW))
    failed = w.status(row)
    assert failed["reason"] not in ("", unusable["reason"]) and RAW not in failed["reason"] and "detail" not in failed
    windows = record(mode="windows")
    unbound = w.status({**windows, "watch": {**windows["watch"], "binding": {}}})
    assert "ask Ouroboros" in unbound["reason"] and "detail" not in unbound, "the next step, with nothing to diagnose"


@pytest.mark.parametrize("code, words", [
    ("access_lost", "access to this read was lost"), ("read_refused", "refused this read"),
    ("incomplete_answer", "incomplete answer"), ("not_json", "not plain JSON"),
    ("reader_unavailable", "could not be reached"), ("read_timeout", "did not finish in time"),
    ("", "the read failed"), ("Not A Code!", "the read failed"),
])
def test_a_failed_read_says_its_typed_code_in_owner_words_never_its_class_or_text(clock, code, words):
    """#21: the adapter's ``code``, never ``the read failed (_Refusal)`` or what the source said."""
    row, refused = record(), type("_Refusal", (ValueError,), {})(RAW)
    if code:
        refused.code = code
    w.fail(row, refused)
    status = w.status(row)
    assert status["state"] == "unavailable" and words in status["reason"]
    assert "_Refusal" not in status["reason"] and RAW not in json.dumps(row)


def test_a_row_never_held_keeps_its_revision_and_each_hold_or_release_changes_it(clock):
    """#16: a hold and its release each move the revision on, never back to one an answer was read under."""
    row = record(mode="windows")
    assert w.revision(row) == w._digest([row.get(key) for key in (
        "trigger", "watch", "enabled", "delete_requested_at", "completed_at", "updated_at")]), "stored reads stay valid"
    w.observe(row, ready((K1, 0, 60)))
    assert w.due_at(row)
    seen = {w.revision(row)}
    for _ in range(2):  # held, then released
        w.restricted(row)
        assert w.revision(row) not in seen and w.due_at(row) == "" and w._check_timing(row, clock.now)[0] == clock.now
        seen.add(w.revision(row))
    clock.now = at(1)
    w.observe(row, ready((K1, -1, 59), observed=at(1)))
    assert w.due_at(row), "a read after the release counts"


def test_an_answer_read_across_a_hold_and_its_release_is_dropped(q, feed):
    """#16: a Pause or Stop held and released while one read runs: the answer is not folded, the next read is."""
    put(q, max_runs=0)
    look(q, feed, "a")
    feed.during = lambda: (rewrite(q, w.restricted), rewrite(q, w.restricted))  # held, then released
    look(q, feed, "b")
    feed.during = None
    assert stored(q)["watch_state"]["baseline"] == {"digest": w._digest("a")} and stored(q)["watch_state"]["control"] == 2
    look(q, feed, "b")
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1


def _running_origin(q, origin):
    from ouroboros.task_results import write_task_result

    binding = {"billing_group_id": origin, "billing_group_limit_usd": 10.0,
               "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "watch-v1"}
    write_task_result(q.root, origin, "running", root_task_id=origin, billing_group=binding)
    return {
        "followup_origin": {"task_id": origin, "root_task_id": origin},
        "followup_relation": {"kind": "related", "billing_group": binding, "revision": "watch-v1"},
    }


def test_a_stop_of_the_origins_running_work_during_a_read_folds_nothing_until_restore(q, feed):
    """A Stop of running work writes the control, not the schedule table: the fold asks the controls again."""
    from ouroboros.cancel_intents import request_cancel

    origin = "watch-origin"
    put(q, max_runs=0, followup=_running_origin(q, origin))
    look(q, feed, "a")
    before = stored(q)
    feed.during = lambda: request_cancel(q.root, origin, source="owner_stop", requested_by="owner", reason="enough")
    look(q, feed, "b")
    feed.during = None
    after = stored(q)
    assert len(feed.reads) == 2 and after["watch_state"]["baseline"] == before["watch_state"]["baseline"]
    assert after["watch_state"]["last_checked_at"] == before["watch_state"]["last_checked_at"]
    assert not after["watch_state"].get("pending")
    w._DEFER.clear()
    look(q, feed, "b")
    assert len(feed.reads) == 2, "held: not read at all"
    q.queue.check_scheduled_tasks()
    hold = stored(q)["followup_hold"]
    assert hold["reason"] == "origin_stopped" and not q.pending
    restored = q.queue.mutate_scheduled_task("restore", "w", reason="go on", actor="owner:test", drive_root=q.root,
                                             expected_hold_id=hold["hold_id"], writer_kind="owner")
    assert restored["status"] == "hold_released"
    w._DEFER.clear()
    look(q, feed, "b")
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1


@pytest.mark.parametrize("case", ["missed", "not-yet-checked", "admitted", "row-held", "process-held", "replaced",
                                  "restored", "waiting", "waiting-restored", "origin-paused", "related",
                                  "origin-paused-renamed", "waiting-origin-paused-renamed", "related-renamed"])
def test_a_check_owed_before_a_window_closed_reports_it_once_and_starts_nothing(q, feed, clock, monkeypatch, case):
    """Two watches due at minute 10, the window closing at 11: the first read holds the reader 75 seconds, so the
    second starts after the window. Only a check that was due inside it, and not held, was missed. One my human
    switched off and on again meanwhile is another revision: it owes nothing from before, whether that happens
    during the first read or while the cap leaves its check to the next pass ("waiting"). Renaming before the
    reader's first pass must not hide a subsequent Pause of the origin, or excuse a missed read on its own."""
    put(q, "a-slow", box="slow", mode="windows", max_runs=0)
    origin = "watch-origin"
    origin_paused = "origin-paused" in case
    related = _running_origin(q, origin) if origin_paused or case.startswith("related") else None
    put(q, "b-late", box="late", mode="windows", max_runs=0, interval_minutes=10, followup=related)
    feed.answer = lambda args: ready((K1, 10 if args["box"] == "slow" else 10.5, 11), (K2, 100, 110))
    w.read_pass(q.root)
    w.read_pass(q.root)
    assert not feed.sent and [w.status(stored(q, sid))["next_check_at"] for sid in ("a-slow", "b-late")] == [
        at(10).isoformat()] * 2
    if case == "not-yet-checked":  # a new process: nothing is current, both are owed since its first look
        monkeypatch.setattr(w, "_BOOT", "after-restart")
        w._LOOK.clear()
    elif case == "admitted":
        rewrite(q, lambda row: row["watch_state"].update(admitted=[w._digest(K1)]), "b-late")
    elif case == "replaced":
        rewrite(q, lambda row: row["watch"].update(arguments={"box": "late", "page": 2}), "b-late")
    down = TimeoutError(RAW)
    down.code = "read_timeout"

    def off_and_on():
        clock.now = at(10) + datetime.timedelta(seconds=5)
        if origin_paused:  # no schedule sweep between Pause and Resume
            from ouroboros.owner_pause import install_fence, release_fence

            install_fence(q.root, origin, request_id="while-waiting", by={"actor": "owner"})
            clock.now = at(11) + datetime.timedelta(seconds=5)
            release_fence(q.root, origin, reason="owner_resume", _wake=False)
        else:
            act(q, "disable", "b-late")
            clock.now = at(11) + datetime.timedelta(seconds=5)
            act(q, "restore", "b-late")

    def answer(arguments):
        if arguments["box"] == "slow" and not case.startswith("waiting"):
            if (case == "restored" or origin_paused) and clock.now == at(10):
                off_and_on()
            clock.now = max(at(11.25), clock.now)
        return down

    feed.answer = answer
    clock.now = at(10)
    if case.endswith("renamed"):
        row = stored(q, "b-late")
        renamed = edit(q, {"trigger": {**row["trigger"], "label": "Renamed watch"}}, "b-late")
        assert renamed["status"] == "updated" and renamed["watch_state"] == row["watch_state"]
        assert w.revision(renamed) != w.revision(row) and w.source_revision(renamed) == w.source_revision(row)
    if case == "process-held":  # Stop, Panic or a Restart holds every read until the window is over
        w._LOOK.clear()
        w.read_pass(q.root, lambda: True)
        clock.now = at(12)  # no sweep captured the end of the hold
        w._LOOK.clear()
    elif case == "row-held":  # its own controls deny the second row when its turn comes
        real = w._available_generation
        monkeypatch.setattr(w, "_available_generation",
                            lambda root, data, row, reading=None:
                            None if row["id"] == "b-late" else real(root, data, row, reading))
        w.read_pass(q.root)
        monkeypatch.setattr(w, "_available_generation", real)
        clock.now, w._DEFER[str(q.root)] = at(12), {}
        w._LOOK.clear()
    elif case.startswith("waiting"):
        with monkeypatch.context() as first_pass:
            first_pass.setattr(w, "READS_PER_PASS", 1)
            w.read_pass(q.root)
        assert feed.reads[-1] == "slow", "the second check is left owed"
        if case == "waiting-restored" or origin_paused:
            off_and_on()
        clock.now = at(11.25)
    first_read = len(feed.reads)
    w.read_pass(q.root)
    if case.endswith("restored") or origin_paused:  # it was read after its return; only the notice is not owed
        assert "late" in feed.reads[first_read:] and w.status(stored(q, "b-late"))["state"] == "unavailable"

    def said():
        return [facts["progress_meta"]["notice"] for _, _, facts in feed.sent
                if "b-late" in facts["progress_meta"]["notice"]["details"]]

    notices = 1 if case in ("missed", "not-yet-checked", "waiting", "related", "related-renamed") else 0
    assert len(said()) == notices
    if said():
        assert at(10.5).isoformat() in said()[0]["details"] and at(11).isoformat() in said()[0]["details"]
    clock.now = at(40)
    w._LOOK.clear()
    w._DEFER.clear()
    w.read_pass(q.root)
    assert len(said()) == notices, "never repeated"
    q.queue.check_scheduled_tasks()
    assert not q.pending and not w.due_at(stored(q, "b-late"))


@pytest.mark.parametrize("boundary", ["provider", "admission"])
def test_related_watch_rechecks_after_pause_and_resume_without_an_intermediate_sweep(q, feed, monkeypatch, boundary):
    from ouroboros.owner_pause import install_fence, release_fence
    from supervisor import schedule_occurrence

    origin = "watch-origin"
    put(q, mode="windows", max_runs=0, followup=_running_origin(q, origin))
    instant = datetime.datetime.now(UTC) - datetime.timedelta(seconds=1)
    look(q, feed, ready(observed=instant))

    def cycle():
        before = stored(q)
        paused, created = install_fence(q.root, origin, request_id="watch-pause", by={"actor": "owner"})
        assert created
        released = release_fence(q.root, origin, reason="owner_resume", _wake=False)
        assert paused["generation"] == released["generation"] == 1 and stored(q) == before

    due = ready((K1, 0, 60), observed=instant)
    if boundary == "provider":
        feed.during = cycle
        look(q, feed, due)
        feed.during = None
        assert len(feed.reads) == 2 and not stored(q)["watch_state"]["pending"]
    else:
        look(q, feed, due)
        assert w.due_at(stored(q))
        prepare = schedule_occurrence.prepare

        def prepare_across_pause(claim):
            prepared = prepare(claim)
            cycle()  # the claim is on disk; a fresh policy read is required before it can be admitted
            return prepared

        with monkeypatch.context() as during:
            during.setattr(schedule_occurrence, "prepare", prepare_across_pause)
            q.queue.check_scheduled_tasks()

    [shown] = _client(q).get("/api/schedules").json()["tasks"]
    assert shown["watch_status"]["state"] == "pending" and "due_at" not in shown["watch_status"]
    q.queue.check_scheduled_tasks()
    assert not q.pending and not stored(q).get("last_task_id")
    look(q, feed, ready(observed=instant))  # the source withdrew the first window during Pause
    q.queue.check_scheduled_tasks()
    assert not q.pending
    look(q, feed, ready((K2, 0, 60), observed=instant))
    q.queue.check_scheduled_tasks()
    [permitted] = q.pending
    assert [item["key"] for item in permitted["metadata"]["schedule_occurrence"]["watch"]["windows"]] == [K2]


def test_a_finished_restart_holds_no_read_and_one_begun_meanwhile_drops_the_answer(q, feed):
    """#3: the episode a Restart leaves in the table holds nothing; a Restart whose door is not yet through holds
    the reader, and an answer read across a new episode is not folded."""
    from ouroboros.delegate_recovery import consume_owner_restart, prepare_owner_restart
    from supervisor.followup_policy import record_restart

    put(q, max_runs=0)
    door = prepare_owner_restart(q.root, legacy=True)
    look(q, feed, "a")
    assert feed.reads == [], "a Restart under way holds every read"
    record_restart(q.root)
    consume_owner_restart(q.root, door)
    w._LOOK.clear()
    look(q, feed, "a")
    assert feed.reads == [BOX], "after it, its episode in the table holds nothing"
    feed.during = lambda: _restart_episode(q)  # another Restart's episode begins while this read runs
    look(q, feed, "b")
    feed.during = None
    assert feed.reads == [BOX, BOX] and stored(q)["watch_state"]["baseline"] == {"digest": w._digest("a")}
    look(q, feed, "b")
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1


def test_a_new_watch_is_read_while_older_ones_are_always_due(q, feed, clock):
    """#4: sixteen one-minute watches whose reads take ten seconds each are always due; a watch set after them keeps
    the time it was first owed and is read within two passes, not overtaken pass after pass."""
    for n in range(16):
        put(q, f"w{n:02}", box=f"b{n:02}", interval_minutes=1, max_runs=0)
    feed.answer = "a"
    feed.during = lambda: setattr(clock, "now", clock.now + datetime.timedelta(seconds=10))
    w.read_pass(q.root)
    put(q, "zz", box="new", interval_minutes=1, max_runs=0)
    for _ in range(2):
        w.read_pass(q.root)
    assert "new" in feed.reads and len(feed.reads) == 3 * w.READS_PER_PASS


def test_a_read_that_hangs_holds_neither_the_others_nor_their_notices_and_never_runs_twice(q, feed, monkeypatch):
    """#5: one read is waited for at most _READ_SEC; it keeps its row's slot until it returns, the call it had not
    yet sent is never sent, its late answer is dropped, and the rows after it are read and said meanwhile."""
    import threading

    monkeypatch.setattr(w, "_READ_SEC", 2.0)
    gate, said_first = threading.Event(), []
    lost = ValueError("refused")
    lost.code = "access_lost"
    put(q, "a-quick", box="quick")
    put(q, "b-slow", box="slow")

    def answer(arguments):
        if arguments["box"] == "quick":
            return lost
        said_first.append(len(feed.sent))
        gate.wait(30)
        return "late"

    feed.answer = answer
    try:
        w.read_pass(q.root)
        assert feed.reads == ["quick", "slow"] and said_first == [1], "its notice went out before the hung read"
        assert "did not finish in time" in w.status(stored(q, "b-slow"))["reason"]
        assert feed.allowed[-1]() is False, "a call not sent when the wait ended is never sent"
        w._LOOK.clear()
        rewrite(q, lambda row: row["watch_state"].update(next_check_at="2000-01-01T00:00:00+00:00"), "b-slow")
        w.read_pass(q.root)
        assert feed.reads.count("slow") == 1, "never twice at once"
    finally:
        gate.set()
        for thread in list((w._IN_FLIGHT.get(str(q.root)) or {}).values()):
            thread.join(10)
    assert not w._IN_FLIGHT.get(str(q.root)), "its slot is free once it returned"
    assert w.status(stored(q, "b-slow"))["state"] == "unavailable", "the late answer is dropped"
    w._DEFER.clear()
    look(q, feed, "b", sid="b-slow")
    assert feed.reads.count("slow") == 2 and w.status(stored(q, "b-slow"))["state"] == "ready"


@pytest.mark.parametrize("change", [
    lambda q: act(q, "disable"), lambda q: act(q, "delete"), lambda q: edit(q, {"name": "Letters, renamed"}),
    _restart_episode,
], ids=["disabled", "deleted", "edited", "restarted"])
def test_a_change_while_the_read_is_prepared_sends_no_call_and_records_nothing(q, feed, change):
    """#18: the adapter's last question before tools/call or extension dispatch (``still_allowed``) sees a change
    made while it prepared: the private arguments never go out and the attempt changes nothing."""
    put(q, max_runs=0)
    look(q, feed, "a")
    before = stored(q)["watch_state"]
    feed.before = lambda: change(q)
    look(q, feed, "b")
    feed.before = None
    assert feed.reads == [BOX], "the call was not sent"
    after = stored(q)["watch_state"]
    assert after["baseline"] == before["baseline"] and after["last_checked_at"] == before["last_checked_at"]


def test_the_last_check_before_the_call_opens_the_table_only_after_a_write(q, feed, monkeypatch):
    """#18, #22: an unchanged table is not read again for that last check: the pass's own snapshot answers it."""
    from supervisor import queue_schedules

    put(q, max_runs=0)
    loads, marks, real = [], [], queue_schedules.load_schedule_store
    monkeypatch.setattr(queue_schedules, "load_schedule_store", lambda *a, **k: (loads.append(1), real(*a, **k))[1])
    feed.before = lambda: marks.append(len(loads))
    feed.during = lambda: marks.append(len(loads))
    look(q, feed, "a")
    assert feed.reads == [BOX] and len(marks) == 2 and marks[0] == marks[1]


def test_held_own_watches_cost_one_table_read_and_one_switch_look_a_pass(q, feed, monkeypatch):
    """#22: with own time off, a pass over many of the mind's own watches reads the table once and the switch once,
    not once per row."""
    from supervisor import consciousness_carriers, queue_schedules, state

    def own_time(on):
        state.update_state(lambda st: st.update(bg_consciousness_enabled=on), confirm=("bg_consciousness_enabled",))

    own_time(True)
    for n in range(12):
        put(q, f"own-{n:02}", box=f"o{n:02}", mine=True)
    own_time(False)
    loads, looks = [], []
    real_load, real_on = queue_schedules.load_schedule_store, consciousness_carriers.own_time_enabled
    monkeypatch.setattr(queue_schedules, "load_schedule_store",
                        lambda *a, **k: (loads.append(1), real_load(*a, **k))[1])
    monkeypatch.setattr(consciousness_carriers, "own_time_enabled", lambda *a, **k: (looks.append(1), real_on(*a, **k))[1])
    w.read_pass(q.root)
    assert feed.reads == [] and (len(loads), len(looks)) == (1, 1)


def test_a_claim_whose_answer_expires_while_it_is_prepared_is_not_admitted(q, feed, clock):
    """#19: the last clock check before enqueue asks claim_live again, not only whether the opening has come."""
    from supervisor import schedule_occurrence

    observed = datetime.datetime.now(UTC) - datetime.timedelta(minutes=8)  # valid for five: over three minutes ago
    clock.now = at(1, observed)  # the reader and the claim still saw it current
    put(q, mode="windows", max_runs=0)
    look(q, feed, ready((K1, 0, 60), observed=observed))
    rewrite(q, lambda row: schedule_occurrence.claim(row, w.due_at(row)))
    assert stored(q)["occurrence"]["watch"]["windows"][0]["key"] == K1
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and not stored(q).get("occurrence") and not stored(q)["watch_state"].get("runs")


def test_a_watch_whose_project_was_deleted_is_not_read_until_an_edit(q, feed):
    """#23: the definitive refusal of a deleted project suspends the reads visibly, history kept; an ordinary hold
    keeps reading, and an edit lifts the suspension."""
    from supervisor import schedule_occurrence

    put(q, max_runs=0)
    look(q, feed, "a")
    rewrite(q, lambda row: schedule_occurrence._refused(row, "project_routing_fence", {"_admission_detail": "busy"}))
    look(q, feed, "a")
    assert feed.reads == [BOX, BOX], "an ordinary hold keeps reading"
    rewrite(q, lambda row: schedule_occurrence._refused(row, "project_routing_fence", {
        "_project_lifecycle": "tombstoned", "_project_id": "gone"}))
    look(q, feed, "b")
    row = stored(q)
    assert feed.reads == [BOX, BOX], "not read while its project is deleted"
    assert row["enabled"] and "was deleted" in row["last_error"] and "deleted" in w.status(row)["reason"]
    assert not {"next_check_at", "due_at"} & set(w.status(row)), "no check or task time is promised meanwhile"
    assert row["watch_state"]["baseline"] == {"digest": w._digest("a")}, "its history stays"
    assert edit(q, {"name": "Letters, renamed"})["status"] == "updated"
    look(q, feed, "b")
    assert feed.reads == [BOX, BOX, BOX] and "next_check_at" in w.status(stored(q))
