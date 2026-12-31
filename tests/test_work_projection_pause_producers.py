"""The work projection of a settling owner Pause, read through its real producers.

The census (``gateway/state.py``), the members' park (``budget_pause.enter_owner_pause`` and the
supervisor's ``install_exact_budget_pause``) and the stop observation each Pause records drive
``work_projection.works_snapshot`` directly: only what still executes is said as working, and a run
whose stop nobody could confirm is said as unconfirmed, never as still working.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue, _loop_ctx
from tests.test_owner_pause import _live_tree, _owner_park

_OWNER = {"actor": "owner", "text": "", "at": "2026-10-20T00:43:00Z"}


def _works(root):
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot

    raw, owners = {}, []
    _chat_activities_snapshot_safe(root, work_facts=raw, decision_owners=owners)
    return works_snapshot(root, owners, raw)["works"]


def test_a_warm_sleep_waits_only_on_its_current_attempt_and_a_pause_still_wins(tmp_path, monkeypatch):
    from ouroboros import owner_pause, owner_wait
    from ouroboros.task_results import write_task_result

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    task = {"id": "sleeper", "type": "task", "chat_id": 7, "root_task_id": "sleeper"}
    write_task_result(tmp_path, "sleeper", "running", chat_id=7)
    wait = owner_wait.set_owner_wait(tmp_path, "sleeper", {
        "state": "waiting", "reason": "sleep", "sleep": {"mode": "warm"}, "task_attempt": 1})
    workers.RUNNING["sleeper"] = {"task": task, "attempt": 1, "owner_wait": wait}
    [work] = _works(tmp_path)
    assert (work["activity"], work["live"], work["release"], work["turn"]) == ("waiting", False, "self", [])
    assert work["because"][0]["code"] == "sleeping"
    # Hurry and Wrap up wake a warm sleep (model_sleep), so the sleeper keeps them beside Pause.
    assert {"wrap_up", "hurry", "pause"} <= {control["action"] for control in work["controls"]}
    assert "resume" not in {control["action"] for control in work["controls"]}

    # The durable result still holds the older wait; the live worker's new observation wins.
    for changed in ({"state": "resumed"}, {"task_attempt": 2}):
        workers.RUNNING["sleeper"]["owner_wait"] = {**wait, **changed}
        [work] = _works(tmp_path)
        assert (work["activity"], work["live"]) == ("working", True)
        assert work["because"] == []

    workers.RUNNING["sleeper"]["owner_wait"] = wait
    fence, _ = owner_pause.install_fence(tmp_path, "sleeper", request_id="pause-sleeper", by=_OWNER)
    owner_pause.set_fence_state(tmp_path, "sleeper", fence_id=fence["fence_id"], state="paused")
    [work] = _works(tmp_path)
    assert (work["activity"], work["live"]) == ("paused", False)
    assert work["because"][0]["code"] == "paused_by_owner"
    assert "resume" in {control["action"] for control in work["controls"]}
    assert not {"wrap_up", "hurry"} & {control["action"] for control in work["controls"]}


def test_a_sleeping_then_queued_child_keeps_its_own_external_run(tmp_path, monkeypatch):
    from ouroboros import delegate_custody

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _live_tree(tmp_path, workers)
    run = {"run_id": "native-1", "task_id": "child-run", "root_task_id": "root-1"}
    assert delegate_custody.emit(tmp_path, delegate_custody.STARTED, run)
    worker = workers.RUNNING["child-run"]
    worker["owner_wait"] = {"state": "waiting", "reason": "sleep", "task_attempt": 1,
                            "sleep": {"mode": "warm", "runs": ["native-1"]}}

    def check(activity, reason, open_run=True):
        [work] = _works(tmp_path)
        states = work["members"]["states"]
        child = states["child-run"]
        assert (child["activity"], child["live"], child["call"], child["mark"]) == (activity, False, "", "still")
        assert [entry["code"] for entry in child["because"]] == [reason]
        if reason == "sleeping":
            assert child["because"][0]["wake"] == [{"kind": "runs", "count": 1}]
        assert [(t["code"], t["ids"]) for t in child["tails"]] == (
            [("external_runs_unconfirmed", ["native-1"])] if open_run else [])
        assert [rid for tail in work["tails"] for rid in tail["ids"]] == (["native-1"] if open_run else [])
        assert states["root-1"]["tails"] == []
        assert (states["child-new"]["activity"], states["child-new"]["live"], states["child-new"]["tails"]) == (
            "queued", False, [])
        assert work["activity"] == "working" and {c["target"] for c in work["controls"]} == {"root-1"}

    check("waiting", "sleeping")
    task = workers.RUNNING.pop("child-run")["task"]
    task["_budget_pause"] = {"rail": "model_sleep", "reason": "sleep", "exact_continuation": True,
                             "sleep": {"mode": "cold", "runs": ["native-1"]}}
    workers.PENDING.append(task)
    check("waiting", "sleeping")
    task["_budget_pause_resume"] = {"selected_by": "sleep_wake", "pause": task.pop("_budget_pause"),
                                    "external_runs": {"custody_read": "ok", "runs": [{**run, "state": "running"}]}}
    check("queued", "queued")
    # The old observation on the wake grant cannot outlive the engine's terminal observation.
    assert delegate_custody.emit(tmp_path, delegate_custody.TERMINAL_OBSERVED, {
        **run, "state": "succeeded", "observation_seq": 1, "source_ref": {"sha256": "0" * 64}})
    check("queued", "queued", open_run=False)


def test_nested_runs_need_a_current_observation_of_their_own_executor(tmp_path, monkeypatch):
    from ouroboros import budget_pause, delegate_collection, delegate_custody, delegate_feed, external_runs
    from ouroboros.gateway.work_projection import unconfirmed_stops

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _live_tree(tmp_path, workers)
    a = {"task_id": "child-run", "run_id": "job-a", "invocation_id": "inv-a", "root_task_id": "root-1"}
    b = {"task_id": "child-new", "run_id": "run-b", "invocation_id": "inv-b", "root_task_id": "root-1"}
    workers.RUNNING["root-1"]["owner_wait"] = {
        "state": "waiting", "reason": "sleep", "task_attempt": 1, "sleep": {"mode": "warm"}}
    for run in (a, b):  # a jobId-only receipt uses that id as its custody run_id
        assert delegate_custody.emit(tmp_path, delegate_custody.STARTED, run)
    workers.RUNNING["child-run"]["owner_wait"] = {
        "state": "waiting", "reason": "sleep", "task_attempt": 1, "sleep": {"mode": "warm", "runs": ["job-a"]}}
    failed = external_runs.observe_task_runs(tmp_path, "child-run", request_stop=False, read_error="unavailable")
    assert failed["custody_read"] == "failed" and failed["runs"] == []
    budget_pause.set_budget_pause(tmp_path, "child-run", {"state": budget_pause.STATE_PAUSED,
                                                         "pause_id": "a", "external_runs": failed})
    assert unconfirmed_stops(tmp_path, a["task_id"]) is None
    assert unconfirmed_stops(tmp_path, b["task_id"]) == frozenset()
    now = 100.0
    monkeypatch.setattr(delegate_feed, "time", SimpleNamespace(monotonic=lambda: now))
    seen = {"run-b": {**b, "run_state": "running", "answered": True, "at": now}}
    monkeypatch.setattr(delegate_collection, "body_runtime", lambda root: SimpleNamespace(
        observation=lambda rid: seen.get(rid, {})))

    def check(a_state, b_state):
        [work] = _works(tmp_path)
        states = work["members"]["states"]
        for run, state, reason in ((a, a_state, "sleeping"), (b, b_state, "queued")):
            member = states[run["task_id"]]
            assert not member["live"] and member["because"][0]["code"] == reason
            assert [(tail["state"], tail["ids"]) for tail in member["tails"]] == [(state, [run["run_id"]])]
        assert not states["root-1"]["tails"]
        assert {rid: tail["state"] for tail in work["tails"] for rid in tail["ids"]} == {
            a["run_id"]: a_state, b["run_id"]: b_state}
        assert work["live"] is ("live" in (a_state, b_state))
        assert [c for c in work["controls"] if c["action"] == "stop"] == [
            {"action": "stop", "target": "root-1", "scope": "cascade"}]

    check("unknown", "live")
    fresh = {**a, "answered": True, "run_state": "running", "at": now}
    for mismatch in ({"task_id": "child-new"}, {"run_id": "run-b"}, {"invocation_id": "old"},
                     {"answered": False}, {"at": now - delegate_feed._OBSERVATION_CURRENT_SEC - 1}):
        seen["job-a"] = {**fresh, **mismatch}
        check("unknown", "live")
    seen["job-a"] = {**fresh, "run_state": "queued"}
    seen["run-b"]["waiting_on_user"] = True
    check("open", "open")
    seen.pop("job-a")
    check("unknown", "open")
    seen["job-a"] = fresh
    seen["run-b"]["async_questions_only"] = True
    check("live", "live")


def test_a_settling_pause_says_what_still_executes_and_a_stop_nobody_confirmed(tmp_path, monkeypatch):
    from ouroboros import budget_pause, delegate_custody
    from supervisor.events_budget import install_exact_budget_pause
    from supervisor.owner_pause_control import request_owner_pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _live_tree(tmp_path, workers)  # a RUNNING root and child, and a child that never started
    delegate_custody.emit(tmp_path, delegate_custody.STARTED,
                          {"run_id": "run-1", "task_id": "child-run", "root_task_id": "root-1"})
    assert request_owner_pause("root-1", request_id="p", by=_OWNER)["ok"]
    [work] = _works(tmp_path)
    # The root and the running child finish their step; the child that never started is queued, not working.
    assert (work["activity"], work["transition"], work["live"]) == ("working", "pausing", True)
    assert [(tail["code"], tail["state"], tail["ids"]) for tail in work["tails"]] == [
        ("helpers_running", "live", ["child-run"]), ("external_runs_unconfirmed", "unknown", ["run-1"])]

    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          WORKERS=workers.WORKERS, sort_pending=lambda: None,
                          persist_queue_snapshot=queue.persist_queue_snapshot, bridge=None)
    # The child parks while the harness gateway cannot confirm its run's stop, then the root parks: the Pause
    # still settles (that run is unresolved), and nothing executes any more.
    unconfirmed = [{"run_id": "run-1", "state": "stop_unknown", "stop_outcome": "not_issued_gateway_unavailable"}]
    for task_id, runs in (("child-run", unconfirmed), ("root-1", [])):
        saved = _owner_park(tmp_path, monkeypatch, task_id, runs)
        install_exact_budget_pause(ctx, task_id, budget_pause.exact_pause_marker(saved)["checkpoint"])
    assert not workers.RUNNING
    [work] = _works(tmp_path)
    assert (work["activity"], work["transition"], work["live"]) == ("paused", "none", False)
    assert [(tail["code"], tail["state"], tail["ids"]) for tail in work["tails"]] == [
        ("external_runs_unconfirmed", "unknown", ["run-1"])]
    states = work["members"]["states"]
    assert (states["child-run"]["activity"], states["child-run"]["live"], states["child-run"]["tails"]) == (
        "paused", False, work["tails"])
    assert states["root-1"]["tails"] == states["child-new"]["tails"] == []
    assert {"stop", "resume"} <= {control["action"] for control in work["controls"]}, "its Stop still reaches that run"
    assert "unbound_start" not in work, "a bound run nobody confirmed is not an unbound start"


def test_a_warm_park_executes_nothing_and_its_unconfirmed_stop_stays_unconfirmed(tmp_path, monkeypatch):
    """A helper whose launched review the Pause lets finish parks warm: it keeps its worker while its stack waits,
    and the stop of its own run it could not confirm is recorded on its stored result, not on a pause row."""
    from ouroboros import delegate_custody, external_runs, owner_pause, owner_wait, peer_roster
    from supervisor.owner_pause_control import request_owner_pause, warm_paused_member

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _live_tree(tmp_path, workers)
    assert request_owner_pause("root-1", request_id="p", by=_OWNER)["ok"]
    for run_id, source in (("own-run", "delegated_subagent"), ("review-run", "review_substrate")):
        delegate_custody.emit(tmp_path, delegate_custody.STARTED,
                              {"run_id": run_id, "task_id": "child-run", "root_task_id": "root-1", "source": source})
    child, limit = _loop_ctx(tmp_path, "child-run")
    child.root_task_id = "root-1"

    def retained(ctx, checkpoint):  # the worker keeps the stack; only its blocking wait is stood in for
        wait = owner_wait.set_owner_wait(tmp_path, "child-run", {**checkpoint, "state": "waiting"})
        workers.RUNNING["child-run"]["owner_wait"] = dict(wait)
        return "retained"

    child.owner_wait_callback = retained
    observed = {"custody_read": "ok", "runs": [
        {"run_id": "own-run", "state": "stop_unknown", "stop_outcome": "not_issued_gateway_unavailable"},
        {"run_id": "review-run", "state": "running", "source": "review_substrate"}]}
    monkeypatch.setattr(external_runs, "observe_task_runs", lambda *args, **kwargs: observed)
    owner_wait.park_owner_pause_warm(limit, child, fence=owner_pause.read_fence(tmp_path, "root-1"),
                                     detached=[{"operation_id": "review-op"}])
    assert warm_paused_member(workers.RUNNING["child-run"])
    [work] = _works(tmp_path)
    # The root still finishes its step. The warm helper is not said as working: its review finishes beside the
    # work, and its own run is the one nobody can confirm.
    assert (work["activity"], work["transition"], work["live"]) == ("working", "pausing", True)
    assert [(tail["code"], tail["state"], tail["ids"]) for tail in work["tails"]] == [
        ("review_work_finishing", "live", ["review-run"]), ("external_runs_unconfirmed", "unknown", ["own-run"])]
    states = work["members"]["states"]
    assert states["child-run"]["tails"] == work["tails"]
    assert states["root-1"]["tails"] == states["child-new"]["tails"] == []
    # Ouroboros's own roster reads the same tree the same way.
    queue.persist_queue_snapshot(reason="warm-park")
    tree = peer_roster._live_trees(tmp_path, peer_roster._load_queue_snapshot(tmp_path))["root-1"]
    assert tree["running"] == [] and tree["pending"] == 2
    tails = peer_roster._tree_tails(tmp_path, tree, owner_pause.read_fence(tmp_path, "root-1"))
    assert [(tail["code"], tail["state"]) for tail in tails] == [
        ("review_work_finishing", "live"), ("external_runs_unconfirmed", "unknown")]

    # The root parks cold and the helper's custody review settles, while a native review it already sent still runs:
    # its work says that review and stays live; once it ends, only the unconfirmed run remains.
    from ouroboros import budget_pause, review_operation
    from supervisor.events_budget import install_exact_budget_pause

    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          WORKERS=workers.WORKERS, sort_pending=lambda: None,
                          persist_queue_snapshot=queue.persist_queue_snapshot, bridge=None)
    saved = _owner_park(tmp_path, monkeypatch, "root-1", [])
    install_exact_budget_pause(ctx, "root-1", budget_pause.exact_pause_marker(saved)["checkpoint"])
    assert delegate_custody.emit(tmp_path, delegate_custody.SETTLED,
                                 {"run_id": "review-run", "task_id": "child-run", "state": "succeeded"})
    native = {"child-run"}
    monkeypatch.setattr(review_operation, "task_has_live_review_operation",
                        lambda root, task_id, sent_only=False, **_: task_id in native)
    [work] = _works(tmp_path)
    assert work["live"] is True
    assert [(tail["code"], tail["state"]) for tail in work["tails"]] == [
        ("review_work_finishing", "live"), ("external_runs_unconfirmed", "unknown")]
    native.clear()
    [work] = _works(tmp_path)
    assert work["live"] is False
    assert [(tail["code"], tail["state"]) for tail in work["tails"]] == [("external_runs_unconfirmed", "unknown")]


def test_an_answered_roots_late_work_under_a_settling_pause_executes_and_keeps_its_identity(tmp_path, monkeypatch):
    """An answered Continue episode whose post-answer synthesis is still in flight when the owner pauses: the census
    lists it as settling and running, and its work keeps the id and name of the work it continues."""
    from ouroboros import post_task_checkpoint
    from ouroboros.task_results import write_task_result
    from supervisor.owner_pause_control import request_owner_pause

    _install_queue(tmp_path, monkeypatch)
    write_task_result(tmp_path, "ans", "completed", chat_id=0, root_phase_checkpoint={"post_task_synthesis": "pending_once"},
                      metadata={"continuation": {"predecessor_task_id": "prev", "work_id": "prev",
                                                 "work_name": "Whole work"}})
    monkeypatch.setattr(post_task_checkpoint, "post_task_synthesis_in_flight", lambda root, task_id: task_id == "ans")
    assert request_owner_pause("ans", request_id="p", by=_OWNER)["ok"]
    [work] = _works(tmp_path)
    assert (work["work_id"], work["name"]) == ("prev", "Whole work")
    assert (work["activity"], work["transition"], work["live"]) == ("working", "pausing", True)


def test_a_tail_only_work_on_an_unreadable_record_is_deferred_not_drawn(tmp_path, monkeypatch):
    """The failed read could not say which work this tail stands for. Drawing the episode as its own
    work -- room=None, a work-level Stop, a `place_turn`-less phantom in room "0" -- would rest on the very
    read that failed (#3428): the address is deferred instead. The gap says it with the root's name, the read
    is incomplete. The verified side is the same incident one read later: when the read succeeds, the episode's
    own record vouches for its identity, and the work of its open run keeps its confirmed row, its room and
    its Stop."""
    from ouroboros.gateway import work_projection
    from ouroboros import task_results
    from tests._owner_pause_ended_helpers import _snapshot, _tail_tree

    _tail_tree(tmp_path, monkeypatch, root_status="completed", chat_id=41)
    work_projection._RESULTS.clear()  # force the read of the tail root this projection would memoize
    real = task_results.load_task_result

    def refused(root, task_id, *args, **kwargs):
        if str(task_id) == "root-1":
            raise RuntimeError("store busy")
        return real(root, task_id, *args, **kwargs)

    monkeypatch.setattr("ouroboros.task_results.load_task_result", refused)
    snapshot = work_projection.works_snapshot(tmp_path, [], {}, complete=True)
    assert snapshot["works_complete"] is False, snapshot["works_gaps"]
    assert all(work["work_id"] != "root-1" for work in snapshot["works"]), \
        "an unverified tail-only address is not drawn as a work"
    assert "0" not in snapshot["rooms"], "a deferred work leaves no phantom room either"
    assert any(gap.get("task_id") == "root-1" and gap.get("reason") == "episode_record_unavailable"
               for gap in snapshot["works_gaps"]), snapshot["works_gaps"]
    # Verified side, same incident one read later: when the read succeeds, the episode's own record
    # vouches for its identity -- the work keeps its confirmed row, room and Stop.
    work_projection._RESULTS.clear()
    monkeypatch.setattr("ouroboros.task_results.load_task_result", real)  # the read succeeds again
    _, kept = _snapshot(tmp_path)
    assert kept["works_complete"] is True, kept["works_gaps"]
    [verified] = kept["works"]
    assert (verified["work_id"], verified["room"], verified["confirmed"]) == ("root-1", 41, True)
    assert {"action": "stop", "target": "root-1", "scope": "cascade"} in verified["controls"], \
        "a confirmed work keeps its Stop while the unverified one is deferred"


@pytest.mark.parametrize("census", ["identity", "execution_only"])
def test_a_live_episode_with_an_unreadable_record_keeps_its_row_and_stop(tmp_path, monkeypatch, census):
    """A census row vouches for the episode itself, so a failed read of its record cannot defer the live work:
    the row stays, says its addressed gap and reads unconfirmed -- the owner keeps Stop beside the fact that
    the read failed (#3428), whichever read asked for the record: the row's own (``identity``: the census names
    the episode, as the state read builds it) or the identity walk's (``execution_only``: a census entry that only
    says the episode runs). The accepted start its finished helper holds stays shown beside that live work. Once
    the record reads again, the same work is confirmed and the projection complete."""
    from ouroboros.gateway import work_projection
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros import task_results
    from ouroboros.task_results import write_task_result
    from tests._owner_pause_ended_helpers import _decide, _pending, _tail_tree

    def accepted(root):
        assert _decide(root, _pending(root, "child-dead", "lost"))

    _tail_tree(tmp_path, monkeypatch, root_status="running", tail=accepted, chat_id=41)
    write_task_result(tmp_path, "root-1", "running", chat_id=41)
    raw, owners = {}, []
    _chat_activities_snapshot_safe(tmp_path, work_facts=raw, decision_owners=owners)
    assert raw["root-1"].get("root_task_id") == "root-1", "the state read's census names the episode"
    if census == "execution_only":
        raw = {task: {key: value for key, value in facts.items() if key in work_projection._EXECUTION_FACTS}
               for task, facts in raw.items()}
    work_projection._RESULTS.clear()
    real = task_results.load_task_result

    def refused(root, task_id, *args, **kwargs):
        if str(task_id) == "root-1":
            raise RuntimeError("store busy")
        return real(root, task_id, *args, **kwargs)

    monkeypatch.setattr("ouroboros.task_results.load_task_result", refused)
    snapshot = work_projection.works_snapshot(tmp_path, owners, raw)
    assert snapshot["works_complete"] is False
    [work] = snapshot["works"]
    assert (work["work_id"], work["room"], work["confirmed"]) == ("root-1", 41, False), \
        "the live episode stands with its census-vouched room, marked unconfirmed"
    assert work["gaps"] == [{"reason": "episode_record_unavailable", "task_id": "root-1"}], work["gaps"]
    assert "stop" in {control["action"] for control in work["controls"]}, "the owner keeps its Stop"
    assert [(tail["state"], tail["ids"]) for tail in work["tails"]] == [("unknown", ["lost"])]
    assert work["unbound_start"] is True, "the Stop confirmation reads this fact (task_control_menu.js)"

    work_projection._RESULTS.clear()
    monkeypatch.setattr("ouroboros.task_results.load_task_result", real)  # the read succeeds again
    kept = work_projection.works_snapshot(tmp_path, owners, raw)
    [read] = kept["works"]
    assert (kept["works_complete"], read["confirmed"], read.get("gaps")) == (True, True, None), kept["works_gaps"]


def test_an_unreadable_earlier_episode_propagates_the_unverified_address(tmp_path, monkeypatch):
    """The mark is not the failed read's own episode alone: when a readable episode stands in for an EARLIER
    record this read could not open, that standing address is unverified too, and a tail-only group with it
    defers rather than drawing itself a confirmed-looking work (#3428)."""
    from ouroboros.gateway import work_projection
    from ouroboros import task_results
    from ouroboros.task_results import write_task_result
    from tests._owner_pause_ended_helpers import _snapshot, _tail_tree

    _tail_tree(tmp_path, monkeypatch, root_status="completed", chat_id=41)
    write_task_result(tmp_path, "root-1", "completed", chat_id=41,
                      metadata={"continuation": {"predecessor_task_id": "first"}})
    work_projection._RESULTS.clear()
    real = task_results.load_task_result

    def flaky(root, task_id, *args, **kwargs):
        if str(task_id) == "first":
            raise RuntimeError("store busy")
        return real(root, task_id, *args, **kwargs)

    monkeypatch.setattr("ouroboros.task_results.load_task_result", flaky)
    _, snapshot = _snapshot(tmp_path)
    assert snapshot["works_complete"] is False
    assert all(work["work_id"] != "root-1" for work in snapshot["works"]), \
        "the chain's failed edge unverified this standing address; it defers"
    assert any(gap.get("task_id") == "first" for gap in snapshot["works_gaps"]), snapshot["works_gaps"]
    assert any(gap.get("task_id") == "root-1" and gap.get("reason") == "episode_record_unavailable"
               for gap in snapshot["works_gaps"]), snapshot["works_gaps"]


def _snapshot_with_failed_read(root, monkeypatch, *episodes, visit_first=None):
    from ouroboros import task_results
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_projection import works_snapshot

    real = task_results.load_task_result

    def refused(drive, task_id, *args, **kwargs):
        if task_id in episodes:
            raise RuntimeError("store busy")
        return real(drive, task_id, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(task_results, "load_task_result", refused)
        raw, owners = {}, []
        _chat_activities_snapshot_safe(root, work_facts=raw, decision_owners=owners)
        if visit_first:
            owners.sort(key=lambda row: row["activity_id"] != visit_first)
            assert owners[0]["activity_id"] == visit_first
        return works_snapshot(root, owners, raw)


def _stop_targets(work):
    return {control["target"] for control in work["controls"] if control["action"] == "stop"}


def test_an_unreadable_episode_that_still_holds_a_run_keeps_an_ended_chain_unconfirmed(tmp_path, monkeypatch):
    """Only A and B hold runs; the forward claim is the only evidence of B left on the work."""
    from ouroboros import delegate_custody, task_results
    from tests._owner_pause_ended_helpers import _snapshot

    first, middle, last = "first", "middle", "last"
    queue, _, _ = _install_queue(tmp_path, monkeypatch)
    for record in _admitted_chain([first, middle, last]).values():
        task_results.write_task_result(tmp_path, **record)
    for root in (first, middle):
        assert delegate_custody.emit(tmp_path, delegate_custody.STARTED,
                                     {"run_id": f"{root}-run", "task_id": root, "root_task_id": root})
    assert queue.persist_queue_snapshot(reason="admitted Continue")

    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, middle)
    [work] = snapshot["works"]
    assert (work["work_id"], work["episode"]) == (first, {"task_id": first, "live": False})
    assert (work["confirmed"], work["convertible_to_project"], snapshot["works_complete"]) == (False, False, False)
    assert "outcome" not in work, "B's unreadable claim leaves what the work ended with unknown"
    gap = {"reason": "episode_record_unavailable", "task_id": middle}
    assert gap in work["gaps"] and gap in snapshot["works_gaps"], (work["gaps"], snapshot["works_gaps"])
    assert _stop_targets(work) == {first}, "B's run is unplaced: its Stop is not invented"
    assert "first-run" in {rid for tail in work["tails"] for rid in tail["ids"]}, "A's own run stays in the work"

    _, healed = _snapshot(tmp_path)
    [work] = healed["works"]
    assert (work["confirmed"], healed["works_complete"], healed["works_gaps"]) == (True, True, [])
    assert work.get("gaps", []) == [] and _stop_targets(work) == {first, middle}
    assert {"first-run", "middle-run"} <= {rid for tail in work["tails"] for rid in tail["ids"]}


@pytest.mark.parametrize("open_run", [False, True], ids=["provisional-address", "participating-root"])
def test_a_failed_first_read_still_matters_for_identity_or_an_active_root(tmp_path, monkeypatch, open_run):
    """The unreadable first episode is not just a name: it can change the address or own a Stop target."""
    from ouroboros import delegate_custody, task_results

    first, prior, current = "first-episode", "prior-episode", "current-episode"
    _, _, workers = _install_queue(tmp_path, monkeypatch)
    chain = [first, current] if open_run else [first, prior, current]
    records = _admitted_chain(chain, {current: "running"}, chat_id=1)
    if open_run:
        records[current]["metadata"]["continuation"]["work_id"] = first
    for record in records.values():
        task_results.write_task_result(tmp_path, **record)
    task = {"id": current, "type": "task", "chat_id": 1,
            "root_task_id": current, "metadata": records[current]["metadata"]}
    workers.RUNNING[current] = {"task": task, "attempt": 1}
    if open_run:
        assert delegate_custody.emit(tmp_path, delegate_custody.STARTED,
                                     {"run_id": "earlier-run", "task_id": first, "root_task_id": first})
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, first)
    [work] = snapshot["works"]
    assert work["episode"] == {"task_id": current, "live": True}
    address = first if open_run else prior
    assert work["work_id"] == address and work["confirmed"] is False
    assert work["gaps"] == [{"reason": "episode_record_unavailable", "task_id": address}]
    if not open_run:
        assert {"reason": "episode_record_unavailable", "task_id": first} in snapshot["works_gaps"]
    assert snapshot["works_complete"] is False and work["convertible_to_project"] is False
    assert _stop_targets(work) == ({first, current} if open_run else {current})


@pytest.mark.parametrize("stage", ["queued", "running", "recorded"])
def test_api_work_id_hint_is_not_a_continue_stamp_across_a_failed_read(tmp_path, monkeypatch, stage):
    """An API task can reach the queue before its durable admission receipt."""
    from ouroboros import task_results

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    metadata = {"continuation": {"work_id": "hint"}}
    if stage == "recorded":
        task_results.write_task_result(tmp_path, "api-root", "running", chat_id=1, metadata=metadata,
                                       api_admission={"token": "press", "status": "accepted"})
    task = {"id": "api-root", "root_task_id": "api-root", "type": "task", "chat_id": 1, "metadata": metadata}
    if stage == "queued":
        workers.PENDING.append({**task, "_attempt": 1})
    else:
        workers.RUNNING["api-root"] = {"task": task, "attempt": 1}
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, "hint")
    [work] = snapshot["works"]
    assert work["work_id"] == "api-root" and work["episode"] == {"task_id": "api-root", "live": True}
    assert (work["confirmed"], work["convertible_to_project"], snapshot["works_complete"]) == (False, False, False)
    assert work["gaps"] == [{"reason": "episode_record_unavailable", "task_id": "hint"}]
    assert _stop_targets(work) == {"api-root"}
    assert all(control["target"] != "hint" for control in work["controls"]), "the hint opens no door"


@pytest.mark.parametrize("open_run,project,extra", [
    (False, False, None), (True, False, None), (True, True, None),
    (True, False, "readable"), (True, False, "unreadable"), (True, True, "unreadable"),
])
def test_unreadable_middle_episode_with_or_without_a_stop_target(tmp_path, monkeypatch, open_run, project, extra):
    """A → B → [quiet episode] → C: Stop(C) is not a complete offer when B owns an unplaced run."""
    from ouroboros import delegate_custody, task_results
    from tests._owner_pause_ended_helpers import _snapshot

    first, middle, current = "first-episode", "middle-episode", "current-episode"
    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    home = {"chat_id": 32001234, "project_id": "notes"} if project else {"chat_id": 1}
    chain = [first, middle, "quiet", current] if extra else [first, middle, current]
    records = _admitted_chain(chain, {current: "running"}, chat_id=home["chat_id"])
    records[first]["title"] = "Read the notes"
    for episode in chain[1:]:
        records[episode]["metadata"]["continuation"]["work_id"] = first
    for record in records.values():
        record.update(home)
        task_results.write_task_result(tmp_path, **record)
    task = {"id": current, "type": "task", **home, "root_task_id": current,
            "metadata": records[current]["metadata"]}
    workers.RUNNING[current] = {"task": task, "attempt": 1}
    assert queue.persist_queue_snapshot(reason="admitted Continue")
    if open_run:
        assert delegate_custody.emit(tmp_path, delegate_custody.STARTED,
                                     {"run_id": "middle-run", "task_id": middle, "root_task_id": middle})

    def drawn(snapshot):
        [work] = snapshot["works"]
        assert work["work_id"] == first and bool(work["project_id"]) is project
        return work, _stop_targets(work)

    failed = (middle, "quiet") if extra == "unreadable" else (middle,)
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, *failed)
    work, targets = drawn(snapshot)
    assert (work["episode"], work["confirmed"]) == ({"task_id": current, "live": True}, not open_run)
    assert targets == {current}, "only the Stop whose target this read proves; none is invented for B"
    assert work["convertible_to_project"] is False and snapshot["works_complete"] is False
    if open_run:
        gap = {"reason": "episode_record_unavailable", "task_id": middle}
        assert work["gaps"] == [gap] and gap in snapshot["works_gaps"]
        assert not any(c["action"] == "stop_earlier" for c in work["controls"])
    else:
        assert "gaps" not in work
        assert snapshot["works_gaps"] == [{"reason": "conversion_rooms_unavailable", "task_id": current}]

    _, healed = _snapshot(tmp_path)
    work, targets = drawn(healed)
    assert (work["confirmed"], healed["works_complete"], healed["works_gaps"]) == (True, True, [])
    assert "gaps" not in work and work["convertible_to_project"] is (not project)
    assert targets == ({middle, current} if open_run else {current})
    if open_run:
        assert "middle-run" in {rid for tail in work["tails"] for rid in tail["ids"]}, "the run is back inside the work"


def test_a_start_that_binds_between_the_roster_reads_never_loses_its_run(tmp_path, monkeypatch):
    """The roster's tails read the tree's starts from the SAME custody read as its bound runs (#3428): when the
    engine's late answer binds the accepted start after that read, the paused tree still names the run nobody
    can confirm — a second read answering with neither form cannot stand for this snapshot."""
    from ouroboros import owner_pause, peer_roster
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _decide, _pending, _run, _tail_tree

    def accepted(root):
        assert _decide(root, _pending(root, "child-dead", "lost"))

    queue, _workers, _engine = _tail_tree(tmp_path, monkeypatch, root_status="running", tail=accepted, chat_id=1)
    assert request_owner_pause("root-1", request_id="press", by=_OWNER)["ok"]
    queue.persist_queue_snapshot(reason="the roster reads the queue snapshot")
    tree = peer_roster._live_trees(tmp_path, peer_roster._load_queue_snapshot(tmp_path))["root-1"]
    assert [invocation for invocation, lookup in tree["starts"] if lookup] == ["lost"], "the snapshot names the start"

    # The start answer arrives late: one commit moves the request into the run, after the roster's snapshot.
    _run(tmp_path, run_id="run-late", invocation_id="lost")

    unavailable = {}
    tails = peer_roster._tree_tails(tmp_path, tree, owner_pause.read_fence(tmp_path, "root-1"), "root-1",
                                    unavailable=unavailable)
    assert unavailable == {}, "the coherent snapshot names no gap"
    assert ("external_runs_unconfirmed", "unknown", ["lost"]) in [
        (tail["code"], tail["state"], tail["ids"]) for tail in tails], \
        "the snapshot's accepted start survives the bind; the next render says the run"


def test_an_ordinary_unaccepted_start_on_a_paused_tree_needs_no_second_read(tmp_path, monkeypatch):
    """Production does not reach that recorded set only through the accepted decision: `_live_trees` answers
    EVERY tree this read knows -- a paused root whose only start is ordinary pending included -- so `_tree_tails`
    says the card's paused set from the same snapshot and a start binding after it still keeps its unconfirmed
    form instead of falling out of both reads at once (#3428)."""
    from ouroboros import owner_pause, peer_roster
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _pending, _run, _tail_tree

    def ordinary(root):
        _pending(root, "child-dead", "early")

    queue, _workers, _engine = _tail_tree(tmp_path, monkeypatch, root_status="running", tail=ordinary, chat_id=1)
    assert request_owner_pause("root-1", request_id="press", by=_OWNER)["ok"]
    queue.persist_queue_snapshot(reason="the roster reads the queue snapshot")
    tree = peer_roster._live_trees(tmp_path, peer_roster._load_queue_snapshot(tmp_path))["root-1"]
    assert tree["starts"] == [("early", False)], "the ordinary pending start is recorded from this same read"

    _run(tmp_path, run_id="run-late", invocation_id="early")  # it binds only after the roster's custody read

    def boom(*_a, **_k):
        raise AssertionError("the recorded snapshot answers; no second read")

    monkeypatch.setattr("ouroboros.gateway.work_projection.unbound_run_tails", boom)
    unavailable = {}
    tails = peer_roster._tree_tails(tmp_path, tree, owner_pause.read_fence(tmp_path, "root-1"), "root-1",
                                    unavailable=unavailable)
    assert unavailable == {}, unavailable
    assert ("external_runs_unconfirmed", "unknown", ["early"]) in [
        (tail["code"], tail["state"], tail["ids"]) for tail in tails], \
        "the bind after the snapshot still names the run nobody can confirm"

    # The NEXT roster read answers the same root with a now-empty start set (the request left custody for the
    # run): the recorded empty set answers without any second read (boom above stays silent).
    tree_after = peer_roster._live_trees(tmp_path, peer_roster._load_queue_snapshot(tmp_path))["root-1"]
    assert tree_after["starts"] == [], "a start this read no longer sees leaves an ANSWERED empty set"
    peer_roster._tree_tails(tmp_path, tree_after, owner_pause.read_fence(tmp_path, "root-1"), "root-1",
                            unavailable={})


def test_an_ordinary_pending_start_lists_no_roster_row(tmp_path, monkeypatch):
    """Recording ordinary starts changes ANSWERS, not doors: an ended tree held only by unaccepted pending
    starts opens no Stop, draws no roster row and no card work (an accepted one neither:
    ``test_settled_tree_run_stop``), and the empty answered set costs no extra read."""
    from ouroboros import peer_roster
    from ouroboros.live_works import live_works_present
    from tests._owner_pause_ended_helpers import _pending, _snapshot, _tail_tree

    def ordinary(root):
        _pending(root, "child-dead", "ghost")

    queue, _workers, _engine = _tail_tree(tmp_path, monkeypatch, root_status="completed", tail=ordinary, chat_id=1)
    queue.persist_queue_snapshot(reason="the roster reads the queue snapshot")
    assert not live_works_present(tmp_path).get("other_live_work"), "an unaccepted pending start lists no work"
    roster = peer_roster.independent_roots(tmp_path)
    assert not any(row["task_id"] == "root-1" for row in roster["roots"]), "its completed root is not a live root"
    _census, snapshot = _snapshot(tmp_path)
    assert all(work["work_id"] != "root-1" for work in snapshot["works"])


def test_an_answered_continue_with_its_predecessors_run_open_keeps_its_doors_and_says_its_own_outcome(
        tmp_path, monkeypatch):
    """The earlier episode was cut off with a run nobody has settled; its Continue was admitted and answered.
    The work's episode is that answered Continue, so its card is the one the owner reads, and the word is that
    episode's own, never the cut-off one's. The open run keeps the Pause and the single Stop its custody owner
    holds."""
    from ouroboros.gateway import work_projection
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from tests._owner_pause_ended_helpers import _snapshot, _tail_tree

    _tail_tree(tmp_path, monkeypatch, root_status="failed", chat_id=41)
    [before] = _snapshot(tmp_path)[1]["works"]
    assert (before["episode"], before["outcome"]) == ({"task_id": "root-1", "live": False}, "cancelled")

    binding = {"verb": "continue", "predecessor_task_id": "root-1", "successor_task_id": "root-1-c",
               "action_nonce": "nonce-1234"}
    write_task_result(tmp_path, "root-1", "failed", chat_id=41, continued_by={
        "successor_task_id": "root-1-c", "action_nonce": "nonce-1234", "binding": binding,
        "binding_sha256": binding_sha(binding), "state": "admitted"})
    write_task_result(tmp_path, "root-1-c", "completed", chat_id=41, root_task_id="root-1-c", delegation_role="root",
                      continuation_admission={"binding": binding, "binding_sha256": binding_sha(binding)},
                      metadata={"continuation": {"predecessor_task_id": "root-1"}})
    work_projection._RESULTS.clear()  # the next read sees the new records
    _, snapshot = _snapshot(tmp_path)
    [answered] = snapshot["works"]
    assert (answered["work_id"], answered["episode"], answered["outcome"]) == (
        "root-1", {"task_id": "root-1-c", "live": False}, "completed")
    assert answered["controls"] == [{"action": "pause", "target": "root-1"},
                                    {"action": "stop", "target": "root-1", "scope": "cascade"}]
    assert snapshot["works_complete"] is True and snapshot["works_gaps"] == [], snapshot["works_gaps"]


def test_the_same_writer_wait_refreshes_its_resume_check_only_after_publication(tmp_path, monkeypatch):
    """A separate ordinary run settles, while an earlier read-only request still has no outcome."""
    from ouroboros import delegate_custody as dc
    from ouroboros.work_stop import hold_fact
    from supervisor.continuation_admission import release_settled_continuations
    from tests.test_continue_independent_review import _rows
    from tests.test_resume_attempt_history import _settle_leaf, _work
    from tests.test_successor_start_choice import LOST, PRED, _held_continue

    queue, workers, successor = _held_continue(tmp_path, monkeypatch, before=lambda root: _rows(root, review=False))
    row = next(item for item in workers.PENDING if item["id"] == successor)
    before = hold_fact(row)
    assert {b.get("run_id") or b.get("invocation_id") for b in before["blockers"]} == {"run-leaf", LOST}
    resume = {"action": "resume", "target": successor}
    assert resume not in _work(tmp_path, successor)["controls"]
    _settle_leaf(tmp_path)

    reasons, publish = [], queue.publish_queue_snapshot

    def refuse_first_change(reason=""):
        reasons.append(reason)
        if reason == "continuation_writer_evidence_changed" and reasons.count(reason) == 1:
            return False
        return publish(reason=reason)

    monkeypatch.setattr(queue, "publish_queue_snapshot", refuse_first_change)
    assert release_settled_continuations(PRED) == []
    assert hold_fact(row) == before and resume not in _work(tmp_path, successor)["controls"]
    assert set(reasons) == {"continuation_writer_evidence_changed", "continuation_writer_evidence_withdrawn"}

    assert release_settled_continuations(PRED) == []
    after = hold_fact(row)
    blocker, = after["blockers"]
    assert (blocker["invocation_id"], blocker["stop_outcome"]) == (LOST, "pending_invocation_unbound")
    assert {**after, "blockers": before["blockers"]} == before, "same wait, not a new decision or generation"
    assert resume in _work(tmp_path, successor)["controls"]
    assert not dc.invocation_record(tmp_path, LOST).get("resume_decisions")
    assert successor not in workers.RUNNING, "an offer to check does not select or dispatch"

    published = reasons.copy()
    assert release_settled_continuations(PRED) == []
    assert reasons == published and hold_fact(row) == after, "unchanged evidence needs no publication"


@pytest.mark.parametrize("case", ["at-limit", "too-long", "cycle", "unreadable"])
def test_the_ended_work_projection_uses_the_admission_episode_bound_and_names_the_gap(case):
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS, binding_sha
    from tests._work_projection_shared import work_fields

    first, limit = "episode-0", WORK_CHAIN_MAX_HOPS
    ids = [f"episode-{i}" for i in range(limit + (case in {"too-long", "unreadable"}))]
    records = {ep: {"task_id": ep, "chat_id": 41, "status": "completed"} for ep in ids}
    successors = ids[1:] + ([first] if case == "cycle" else [])
    for predecessor, successor in zip(ids, successors):
        binding = {"verb": "continue", "predecessor_task_id": predecessor, "successor_task_id": successor,
                   "action_nonce": "nonce-1234"}
        recorded = {"binding": binding, "binding_sha256": binding_sha(binding)}
        records[predecessor]["continued_by"] = {**recorded, "successor_task_id": successor,
                                             "action_nonce": "nonce-1234", "state": "admitted"}
        records[successor]["continuation_admission"] = recorded
    if case == "unreadable":
        del records[ids[-1]]

    projected = work_fields([], results=records, held={first: ["run-open"]})
    [work] = projected["works"]
    assert work["work_id"] == first and work["episode"] == {"task_id": ids[limit - 1], "live": False}
    pause = {"action": "pause", "target": first}
    stop = {"action": "stop", "target": first, "scope": "cascade"}
    # Both Stop controls would govern only `first`, whether the latest episode's outcome is proven or not: drop the
    # duplicate `stop_earlier`, keep the earlier root's Pause for its proven ordinary run, and invent no later target.
    assert work["controls"] == [pause, stop]
    if case == "at-limit":
        assert work["outcome"] == "completed" and projected["works_gaps"] == []
    else:
        gap, named = {"too-long": ("episode_chain_depth_exceeded", ids[-1]),
                      "cycle": ("episode_chain_cycle", first),
                      "unreadable": ("episode_record_unavailable", ids[-1])}[case]
        assert "outcome" not in work, "the preceding episode's recorded word is not the work's outcome"
        assert {"reason": gap, "task_id": named} in projected["works_gaps"]


def _admitted_chain(ids, statuses=None, *, chat_id=41):
    from ouroboros.owner_continue import binding_sha

    statuses = statuses or {}
    records = {ep: {"task_id": ep, "chat_id": chat_id, "status": statuses.get(ep, "completed")} for ep in ids}
    for predecessor, successor in zip(ids, ids[1:]):
        binding = {"verb": "continue", "predecessor_task_id": predecessor, "successor_task_id": successor,
                   "action_nonce": "nonce-1234"}
        recorded = {"binding": binding, "binding_sha256": binding_sha(binding)}
        records[predecessor]["continued_by"] = {**recorded, "successor_task_id": successor,
                                                "action_nonce": "nonce-1234", "state": "admitted"}
        records[successor]["continuation_admission"] = recorded
        records[successor]["metadata"] = {"continuation": {"predecessor_task_id": predecessor}}
    return records


def test_answered_continue_keeps_earlier_pause_and_deduplicates_identical_stop_targets(tmp_path):
    """An earlier helper can stay in the census while Stop has already been recorded on its ended root."""
    from ouroboros import cancel_intents
    from ouroboros.gateway.work_projection import works_snapshot
    from ouroboros.task_results import write_task_result

    for record in _admitted_chain(["p", "s"], {"p": "failed", "s": "completed"}).values():
        write_task_result(tmp_path, **record)
    helper = {"activity_id": "h", "root_task_id": "p", "parent_task_id": "p", "chat_id": 41,
              "kind": "managed_task", "phase": "working", "live": True, "task_attempt": 1, "started_at": 100.0}
    available = [
        {"action": "pause", "target": "p"},
        {"action": "stop", "target": "p", "scope": "cascade"},
    ]

    def controls():
        [work] = works_snapshot(tmp_path, [helper], {})["works"]
        assert (work["work_id"], work["episode"], work["outcome"], work["activity"]) == (
            "p", {"task_id": "s", "live": False}, "completed", "working")
        return work["controls"]

    assert controls() == available
    request = cancel_intents.request_cancel(tmp_path, "p", source="http_cascade", requested_by="owner",
                                            scope=cancel_intents.SCOPE_CASCADE, allow_settled_target=True)
    assert controls() == available[1:], "a Stop pending on p hides only p's Pause"
    assert cancel_intents.settle_intent(tmp_path, "p", outcome=cancel_intents.SETTLED_ALREADY_SETTLED,
                                        request_id=request["request_id"], allow_cascade_scope=True)
    # Feed the same census on purpose: the display check follows the active intent, not its retained history.
    assert controls() == available


def test_answered_continue_projects_unambiguous_controls_across_earlier_tails():
    from tests._work_projection_shared import work_fields

    # Unknown outcome (`t` unreadable) + earlier review-only run: no duplicate `stop_earlier`, no Pause, no outcome.
    broken = _admitted_chain(["p", "s", "t"], {"p": "completed", "s": "completed", "t": "completed"})
    del broken["t"]
    snap_review = work_fields([], results=broken, held={"p": [{"run_id": "run-rv", "task_id": "p", "source": "review_substrate"}]})
    [review_only] = snap_review["works"]
    assert review_only["episode"] == {"task_id": "s", "live": False} and "outcome" not in review_only
    assert review_only["controls"] == [{"action": "stop", "target": "p", "scope": "cascade"}]
    assert {"reason": "episode_record_unavailable", "task_id": "t"} in snap_review["works_gaps"]

    # Non-terminal/legacy latest status + owner-stopped earlier root: single Stop only (no duplicate, no Pause).
    stopped_prev = _admitted_chain(["p", "s"], {"p": "cancelled", "s": "done"})
    stopped_prev["p"]["cancel_origin"] = {"request_id": "stop-1"}
    [owner_stopped_work] = work_fields([], results=stopped_prev, held={"p": ["run-open"]})["works"]
    assert owner_stopped_work["controls"] == [{"action": "stop", "target": "p", "scope": "cascade"}]

    # Two independent pausable earlier roots behind an answered Continue: single Stop over both, no ambiguous Pause.
    two_earlier = _admitted_chain(["p1", "p2", "s"], {"p1": "completed", "p2": "completed", "s": "completed"})
    [two_roots] = work_fields([], results=two_earlier, held={"p1": ["run-1"], "p2": ["run-2"]})["works"]
    assert two_roots["episode"] == {"task_id": "s", "live": False}
    assert [(c["action"], c["target"]) for c in two_roots["controls"]] == [("stop", "p1"), ("stop", "p2")]


def test_unproven_continue_over_an_open_run_keeps_one_stop_and_unknown_outcome(tmp_path, monkeypatch):
    """When an open run outlives a Continue chain whose latest successor cannot be read, the work stays unknown
    (never declared completed) and offers its run's Pause and one Stop, without a duplicate `stop_earlier`."""
    from ouroboros.gateway import work_projection
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from tests._owner_pause_ended_helpers import _snapshot, _tail_tree

    _tail_tree(tmp_path, monkeypatch, root_status="failed", chat_id=41)
    first_binding = {"verb": "continue", "predecessor_task_id": "root-1", "successor_task_id": "root-1-c",
                     "action_nonce": "nonce-1"}
    second_binding = {"verb": "continue", "predecessor_task_id": "root-1-c", "successor_task_id": "root-1-c2",
                      "action_nonce": "nonce-2"}
    write_task_result(tmp_path, "root-1", "failed", chat_id=41, continued_by={
        "successor_task_id": "root-1-c", "action_nonce": "nonce-1", "binding": first_binding,
        "binding_sha256": binding_sha(first_binding), "state": "admitted"})
    write_task_result(tmp_path, "root-1-c", "completed", chat_id=41, root_task_id="root-1-c", delegation_role="root",
                      continuation_admission={"binding": first_binding, "binding_sha256": binding_sha(first_binding)},
                      metadata={"continuation": {"predecessor_task_id": "root-1"}},
                      continued_by={"successor_task_id": "root-1-c2", "action_nonce": "nonce-2",
                                    "binding": second_binding, "binding_sha256": binding_sha(second_binding),
                                    "state": "admitted"})
    work_projection._RESULTS.clear()
    _, snapshot = _snapshot(tmp_path)
    [work] = snapshot["works"]
    assert (work["work_id"], work["episode"], work["live"]) == (
        "root-1", {"task_id": "root-1-c", "live": False}, False)
    assert "outcome" not in work, "an unreadable later episode is never declared completed"
    assert (work["activity"], work["controls"]) == ("unknown", [{"action": "pause", "target": "root-1"},
                                                         {"action": "stop", "target": "root-1", "scope": "cascade"}])
    assert {"reason": "episode_record_unavailable", "task_id": "root-1-c2"} in snapshot["works_gaps"]


def _live_chain(tmp_path, monkeypatch, chain, *, live=None, runs=(), origin=None, home=None):
    """An admitted chain whose successors carry the first episode's work id; ``live`` is its RUNNING successor."""
    home = home or {"chat_id": 1}
    records = _admitted_chain(chain, {live: "running"} if live else {}, chat_id=home["chat_id"])
    for episode, record in records.items():
        if origin or episode != chain[0]:
            record.setdefault("metadata", {}).setdefault("continuation", {})["work_id"] = origin or chain[0]
        record["billing_group"] = {"billing_group_id": chain[0], "billing_group_limit_usd": 5.0}
        record.update(home)
    return _chain_tree(tmp_path, monkeypatch, records, live=[live] if live else [], runs=runs)


@pytest.mark.parametrize("stranger", ["none", "open", "settled"])
def test_a_quiet_unreadable_episode_is_no_gap_of_a_chain_beside_an_unrelated_one(tmp_path, monkeypatch, stranger):
    """A and C both name B. A separate unreadable run root cannot hide C's Activity row."""
    from ouroboros import delegate_custody, task_results
    from tests._owner_pause_ended_helpers import _snapshot

    first, middle, current = "first-episode", "middle-episode", "current-episode"
    runs = [(current, "current-run")] + ([("stranger", "stranger-run")] if stranger != "none" else [])
    _live_chain(tmp_path, monkeypatch, [first, middle, current], runs=runs,
                home={"chat_id": 32001234, "project_id": "notes"})
    if stranger != "none":
        task_results.write_task_result(tmp_path, "stranger", "completed", chat_id=1)
        if stranger == "settled":
            assert delegate_custody.emit(tmp_path, delegate_custody.SETTLED,
                                         {"run_id": "stranger-run", "task_id": "stranger", "state": "succeeded"})
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, middle, "stranger")
    [work] = snapshot["works"]
    assert (work["work_id"], work["episode"], work["confirmed"], work.get("gaps")) == (
        first, {"task_id": current, "live": False}, True, None), "B holds nothing: its failed read is not C's gap"
    assert (work["project_id"], _stop_targets(work)) == ("notes", {current}), snapshot["works_gaps"]
    gap = {"reason": "episode_record_unavailable", "task_id": "stranger"}
    assert (gap in snapshot["works_gaps"]) is (stranger == "open"), snapshot["works_gaps"]
    assert snapshot["works_complete"] is (stranger != "open")
    healed = next(work for work in _snapshot(tmp_path)[1]["works"] if work["work_id"] == first)
    assert (healed["confirmed"], _stop_targets(healed)) == (True, {current})


@pytest.mark.parametrize("carried", [False, True])
def test_missing_middle_start_only_leaves_a_work_gap_if_not_carried(tmp_path, monkeypatch, carried):
    """A → B → C: B accepted a start for itself. Only C's own choice can preserve that warning without B."""
    from ouroboros.delegate_resume import _record
    from tests._owner_pause_ended_helpers import _decide, _pending, _snapshot

    first, middle, current = "first-episode", "middle-episode", "current-episode"
    _live_chain(tmp_path, monkeypatch, [first, middle, current], live=current)
    start = _pending(tmp_path, middle, "lost", tree=middle)
    assert _decide(tmp_path, start)
    if carried:
        assert _record(tmp_path, start, current, {"actor": "owner"}, "Resume the Continue", successor_of=middle)
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, middle)
    [work] = snapshot["works"]
    assert (work["episode"], _stop_targets(work)) == ({"task_id": current, "live": True}, {current})
    gap = {"reason": "episode_record_unavailable", "task_id": middle}
    assert (work["confirmed"], snapshot["works_complete"]) == (carried, False), snapshot["works_gaps"]
    assert gap in snapshot["works_gaps"] and work.get("gaps", []) == ([] if carried else [gap])
    if carried:
        assert work["unbound_start"] and [rid for tail in work["tails"] for rid in tail["ids"]] == ["lost"]
    [healed] = _snapshot(tmp_path)[1]["works"]
    assert (healed["confirmed"], healed["unbound_start"], _stop_targets(healed)) == (True, True, {current})
    assert "lost" in {rid for tail in healed["tails"] for rid in tail["ids"]}


@pytest.mark.parametrize("memo", [False, True], ids=["cold", "memo"])
def test_an_api_root_naming_a_live_continue_inherits_nothing_of_its_work(tmp_path, monkeypatch, memo):
    """Look up the API hint before and after the real Continue in a single projection."""
    first, current, hinted = "first-episode", "current-episode", "z-api-root" if memo else "a-api-root"
    workers = _live_chain(tmp_path, monkeypatch, [first, current], live=current)
    workers.PENDING.append({"id": hinted, "root_task_id": hinted, "type": "task", "chat_id": 1, "_attempt": 1,
                            "metadata": {"continuation": {"predecessor_task_id": current}}})
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, first, visit_first=current if memo else hinted)
    works = {work["episode"]["task_id"]: work for work in snapshot["works"]}
    assert set(works) == {current, hinted}, [(row["work_id"], _stop_targets(row)) for row in works.values()]
    live, queued = works[current], works[hinted]
    assert (live["work_id"], live["confirmed"], live.get("gaps")) == (first, True, None)
    assert _stop_targets(live) == {current} and hinted not in live["members"]["ids"]
    assert (queued["work_id"], queued["confirmed"], queued["convertible_to_project"]) == (hinted, False, False)
    assert snapshot["works_complete"] is False, snapshot["works_gaps"]
    assert queued["gaps"] == [{"reason": "episode_record_unavailable", "task_id": first}]
    assert _stop_targets(queued) == {hinted}
    assert not {first, current} & {control["target"] for control in queued["controls"]}, "no shared Stop"


def test_an_unreceipted_predecessor_with_a_run_leaves_a_gap_on_its_continue(tmp_path, monkeypatch):
    """D names A by metadata alone. E has a receipt for D → E and carries A. D's run must be accounted for."""
    from tests._owner_pause_ended_helpers import _snapshot

    first, prior, current = "first-episode", "unreceipted", "current-episode"
    _live_chain(tmp_path, monkeypatch, [prior, current], live=current, origin=first, runs=[(prior, "d-run")])
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, first)
    [live] = snapshot["works"]
    assert (live["work_id"], live["confirmed"], snapshot["works_complete"]) == (prior, False, False)
    assert live["gaps"] == [{"reason": "episode_record_unavailable", "task_id": first}]
    assert _stop_targets(live) == {prior, current}, "the receipt and claim prove D → E only"
    assert all(control["target"] != first for control in live["controls"])
    [healed] = _snapshot(tmp_path)[1]["works"]
    assert healed["confirmed"] and _stop_targets(healed) == {prior, current}


def _chain_tree(root, monkeypatch, records, live=(), runs=()):
    """Stored records of Continue episodes, the open runs each ``(owner, run id)`` left and the episodes that run now."""
    from ouroboros import delegate_custody, task_results

    queue, _, workers = _install_queue(root, monkeypatch)
    for record in records.values():
        task_results.write_task_result(root, **record)
    for owner, run_id in runs:
        assert delegate_custody.emit(root, delegate_custody.STARTED,
                                     {"run_id": run_id, "task_id": owner, "root_task_id": owner})
    for task_id in live:
        record = records[task_id]
        task = {key: record[key] for key in ("chat_id", "project_id", "metadata") if key in record}
        task.update(id=task_id, type="task", root_task_id=task_id)
        workers.RUNNING[task_id] = {"task": task, "attempt": 1}
    assert queue.persist_queue_snapshot(reason="admitted Continue")
    return workers


def _works_by_episode(snapshot):
    return {work["episode"]["task_id"]: work for work in snapshot["works"]}


@pytest.mark.parametrize("visit_first", ["continue", "admitted"])
def test_an_admitted_continue_that_inherits_a_callers_unreadable_work_id_shares_nothing_with_its_namesake(
        tmp_path, monkeypatch, visit_first):
    """A → C is a real Continue whose first record cannot be read. D is an API task whose caller alone named A,
    and the host's D → E admission stamped that name on E. The pairs are unrelated: E never takes A as its
    address, each episode's work offers its own doors only, and C keeps the confirmation its receipt earned."""
    first, current, api = "first", "continue", "api-root"
    successor = "z-api-continue" if visit_first == "continue" else "a-api-continue"
    records = {**_admitted_chain([first, current], {current: "running"}, chat_id=1),
                **_admitted_chain([api, successor], {successor: "running"}, chat_id=1)}
    records[current]["metadata"]["continuation"]["work_id"] = first
    records[successor]["metadata"]["continuation"]["work_id"] = first
    records[api].update(metadata={"continuation": {"work_id": first}},
                        api_admission={"token": "press", "status": "accepted"},
                        billing_group={"billing_group_id": api, "billing_group_limit_usd": 5.0})
    _chain_tree(tmp_path, monkeypatch, records, live=(current, successor))
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, first,
                                          visit_first={"continue": current, "admitted": successor}[visit_first])
    works = _works_by_episode(snapshot)
    assert set(works) == {current, successor}, [(work["work_id"], _stop_targets(work)) for work in works.values()]
    assert (works[current]["confirmed"], _stop_targets(works[current])) == (True, {current})
    assert works[successor]["work_id"] != first, "the caller's unreadable name is not E's address"
    for own, work in works.items():
        assert {control["target"] for control in work["controls"]} == {own}, work["controls"]
    assert snapshot["works_complete"] is False
    assert not works[successor]["confirmed"] and not works[successor]["convertible_to_project"]
    assert {"reason": "episode_record_unavailable", "task_id": first} in works[successor]["gaps"]


@pytest.mark.parametrize("visit_first", ["namesake", "admitted"])
def test_an_inherited_intermediary_cannot_separate_a_receipted_predecessor_from_its_continue(
        tmp_path, monkeypatch, visit_first):
    """A → B and D → E are proven. When A cannot be read, B remains a caller's hint on D and E only."""
    from tests._owner_pause_ended_helpers import _decide, _pending, _snapshot

    first, api, successor = "first", "api-root", "api-continue"
    named = "a-namesake" if visit_first == "namesake" else "z-namesake"
    home = {"chat_id": 32001234, "project_id": "notes"}
    records = {**_admitted_chain([first, named], {named: "running"}, chat_id=home["chat_id"]),
               **_admitted_chain([api, successor], {api: "interrupted", successor: "running"}, chat_id=home["chat_id"])}
    for task_id, row in records.items():
        row.update(home, billing_group={"billing_group_id": first if task_id in {first, named} else api,
                                        "billing_group_limit_usd": 5.0})
    records[named]["metadata"]["continuation"]["work_id"] = first
    records[successor]["metadata"]["continuation"]["work_id"] = named
    records[api].update(metadata={"continuation": {"work_id": named}},
                        api_admission={"token": "press", "status": "accepted"})
    _chain_tree(tmp_path, monkeypatch, records, live=(named, successor), runs=[(api, "api-run")])
    assert _decide(tmp_path, _pending(tmp_path, api, "api-start", tree=api))
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, first,
                                          visit_first={"namesake": named, "admitted": successor}[visit_first])
    gap = {"reason": "episode_record_unavailable", "task_id": first}
    recovered = _snapshot(tmp_path)[1]
    for current, address, gaps in ((snapshot, api, [gap]), (recovered, named, [])):
        works = _works_by_episode(current)
        assert set(works) == {named, successor} and current["works_complete"] is (not gaps), current["works_gaps"]
        unrelated, admitted = works[named], works[successor]
        assert (unrelated["work_id"], unrelated["confirmed"], _stop_targets(unrelated)) == (first, True, {named})
        assert not unrelated.get("unbound_start")
        assert "api-run" not in {rid for tail in unrelated["tails"] for rid in tail["ids"]}
        assert (admitted["work_id"], admitted["confirmed"], admitted.get("gaps", [])) == (address, not gaps, gaps)
        assert _stop_targets(admitted) == {api, successor}
        assert {control["target"] for control in admitted["controls"]} == {api, successor}
        assert admitted["unbound_start"]
        assert {"api-run", "api-start"} <= {rid for tail in admitted["tails"] for rid in tail["ids"]}


@pytest.mark.parametrize("link", ["work-id-hint", "predecessor-only"])
@pytest.mark.parametrize("visit_first", ["named", "api"])
def test_an_api_hint_to_a_task_that_only_names_an_unreadable_work_borrows_nothing_of_it(
        tmp_path, monkeypatch, link, visit_first):
    """X is an API task whose caller named D. D itself names the unreadable A by a work-id hint alone or by a
    predecessor link alone: neither is a proof. D and X stay two works, each with a Stop for itself alone and
    no door into the other or into A, whichever the projection resolves first."""
    from ouroboros.task_results import write_task_result

    first, named, api = "first", "named", "z-api-root" if visit_first == "named" else "a-api-root"
    metadata = {"continuation": {"work_id": first} if link == "work-id-hint" else {"predecessor_task_id": first}}
    write_task_result(tmp_path, first, "completed", chat_id=1)  # stored, but its read fails below
    workers = _chain_tree(tmp_path, monkeypatch, {named: {"task_id": named, "chat_id": 1, "status": "running",
                                                           "metadata": metadata}}, live=(named,))
    workers.PENDING.append({"id": api, "root_task_id": api, "type": "task", "chat_id": 1, "_attempt": 1,
                            "metadata": {"continuation": {"work_id": named}}})
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, first,
                                          visit_first=api if visit_first == "api" else named)
    works = _works_by_episode(snapshot)
    assert set(works) == {named, api}, [(work["work_id"], _stop_targets(work)) for work in works.values()]
    for own, work in works.items():
        assert (_stop_targets(work), {control["target"] for control in work["controls"]}) == ({own}, {own})
    assert not any(w["confirmed"] or w["convertible_to_project"] for w in works.values())
    assert not snapshot["works_complete"]


@pytest.mark.parametrize("held", ["open-run", "accepted-start"])
def test_an_unplaced_successor_behind_an_unreadable_middle_leaves_its_origins_run_unconfirmed(
        tmp_path, monkeypatch, held):
    """A → B → C: B cannot be read, A's own run is open, and readable C names B by its predecessor link alone.
    C cannot be placed in A's work, so A is not said confirmed with a Stop that reaches A alone; no door is
    invented for B or C. Once B reads again, C is back inside the work."""
    from tests._owner_pause_ended_helpers import _decide, _pending, _snapshot

    first, middle, current = "first", "middle", "current"
    runs = [(first, "a-run")] + ([(current, "c-run")] if held == "open-run" else [])
    records = _admitted_chain([first, middle, current], chat_id=1)
    for row in records.values():
        row["billing_group"] = {"billing_group_id": first, "billing_group_limit_usd": 5.0}
    _chain_tree(tmp_path, monkeypatch, records, runs=runs)
    if held == "accepted-start":
        assert _decide(tmp_path, _pending(tmp_path, current, "lost", tree=current))
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, middle)
    [work] = [work for work in snapshot["works"] if work["work_id"] == first]
    assert (work["confirmed"], _stop_targets(work)) == (False, {first})
    assert {"reason": "episode_record_unavailable", "task_id": middle} in work["gaps"]
    assert snapshot["works_complete"] is False
    assert {"reason": "episode_record_unavailable", "task_id": current} in snapshot["works_gaps"]
    assert not {middle, current} & {control["target"] for control in work["controls"]}
    _, healed = _snapshot(tmp_path)
    [work] = [work for work in healed["works"] if work["work_id"] == first]
    assert (healed["works_complete"], work["confirmed"]) == (True, True)
    if held == "open-run":
        assert _stop_targets(work) == {first, current}
    else:
        assert work["unbound_start"] and "lost" in {rid for tail in work["tails"] for rid in tail["ids"]}


def test_a_chain_longer_than_the_gap_walk_keeps_the_live_episode_unconfirmed_over_an_unreadable_run(tmp_path, monkeypatch):
    """The bounded gap walk must not lose an anchor or its immediate predecessor at either end."""
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS

    first, live = "first-episode", "live-episode"
    chain = [first, *(f"middle-{n}" for n in range(WORK_CHAIN_MAX_HOPS)), live]
    prior = chain[-2]
    _live_chain(tmp_path, monkeypatch, chain, live=live, runs=[(prior, "prior-run")])
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, prior)
    [work] = snapshot["works"]
    assert (work["work_id"], work["episode"]) == (first, {"task_id": live, "live": True})
    assert work["confirmed"] is False and snapshot["works_complete"] is False
    assert {"reason": "episode_record_unavailable", "task_id": prior} in work["gaps"]
    assert _stop_targets(work) == {live}


@pytest.mark.parametrize("earlier_first", [True, False], ids=["earlier-first", "latest-first"])
def test_cycle_keeps_receipted_stop_targets_together(tmp_path, monkeypatch, earlier_first):
    """Two API hints close a cycle through real Continue edges without joining their controls."""
    from ouroboros import owner_wait, task_results

    origin, unrelated = "api-origin", "z-api-root"
    earlier, latest = ("a-episode", "b-episode") if earlier_first else ("b-episode", "a-episode")
    home = {"chat_id": 32001234, "project_id": "notes"}
    records = _admitted_chain([origin, earlier, latest], {latest: "running"}, chat_id=home["chat_id"])
    records[unrelated] = {"task_id": unrelated, "status": "running"}
    for task_id, target in ((origin, unrelated), (unrelated, latest)):
        records[task_id].update(metadata={"continuation": {"work_id": target}},
                                api_admission={"token": task_id, "status": "accepted"})
    for task_id, record in records.items():
        record.update(home, billing_group={"billing_group_id": unrelated if task_id == unrelated else origin,
                                           "billing_group_limit_usd": 5.0})
    for task_id in (earlier, latest):
        records[task_id]["metadata"]["continuation"]["work_id"] = unrelated

    workers = _chain_tree(tmp_path, monkeypatch, records, live=(latest, unrelated))
    helpers = {"root_task_id": earlier, "parent_task_id": earlier}
    helper = "earlier-helper"
    task_results.write_task_result(tmp_path, helper, "running", **home, **helpers, delegation_role="subagent")
    workers.RUNNING[helper] = {"task": {"id": helper, "type": "task", **home, **helpers}, "attempt": 1}
    workers.RUNNING[latest]["owner_wait"] = owner_wait.set_owner_wait(tmp_path, latest, {
        "state": "waiting", "reason": "sleep", "sleep": {"mode": "warm"}, "task_attempt": 1})

    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch)
    works = _works_by_episode(snapshot)
    assert set(works) == {latest, unrelated}
    continued = works[latest]
    assert _stop_targets(continued) == {earlier, latest}
    assert helper in continued["members"]["ids"]
    assert (continued["work_id"], continued["confirmed"], continued["convertible_to_project"]) == (origin, False, False)
    assert {control["target"] for control in continued["controls"]} == {earlier, latest}
    separate = works[unrelated]
    assert (separate["work_id"], separate["confirmed"]) == (unrelated, False)
    assert _stop_targets(separate) == {unrelated}
    assert {control["target"] for control in separate["controls"]} == {unrelated}
    assert snapshot["works_complete"] is False
    assert {"reason": "episode_chain_cycle", "task_id": min(earlier, latest)} in snapshot["works_gaps"]


@pytest.mark.parametrize("observation", ["latest-first", "earlier-first", "tail-only"])
def test_a_bounded_identity_walk_keeps_its_stop_targets_provisional_until_recovery(tmp_path, monkeypatch, observation):
    """With the origin unreadable, a checked immediate edge to the frontier gives controls, not a confirmed address."""
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS
    from ouroboros.task_results import write_task_result
    from tests._owner_pause_ended_helpers import _snapshot

    first, live = "first-episode", "live-episode"
    chain = [first, *(f"middle-{n}" for n in range(WORK_CHAIN_MAX_HOPS)), live]
    earlier = chain[1]
    home = {"chat_id": 32001234, "project_id": "notes"}
    tail_only = observation == "tail-only"
    workers = _live_chain(tmp_path, monkeypatch, chain, live=None if tail_only else live,
                          runs=[(live, "latest-run")] if tail_only else [(earlier, "earlier-run")], home=home)
    visit_first = None
    if not tail_only:
        helper = "earlier-helper"
        write_task_result(tmp_path, helper, "running", **home, root_task_id=earlier,
                          parent_task_id=earlier, delegation_role="subagent")
        workers.RUNNING[helper] = {"task": {"id": helper, "type": "task", **home,
                                            "root_task_id": earlier, "parent_task_id": earlier}, "attempt": 1}
        visit_first = live if observation == "latest-first" else helper
    snapshot = _snapshot_with_failed_read(tmp_path, monkeypatch, first, visit_first=visit_first)
    assert snapshot["works_complete"] is False
    assert {"reason": "episode_chain_depth_exceeded", "task_id": earlier} in snapshot["works_gaps"]
    expected_stop = {live} if tail_only else {earlier, live}
    if tail_only:
        assert snapshot["works"] == [], "an unverified tail cannot offer a standalone Stop"
    else:
        [work] = snapshot["works"]
        assert (work["work_id"], work["confirmed"], _stop_targets(work)) == (earlier, False, expected_stop)
        assert work["gaps"] == [{"reason": "episode_record_unavailable", "task_id": earlier}]
        assert work["convertible_to_project"] is False

    _, healed = _snapshot(tmp_path)
    [work] = healed["works"]
    assert (work["work_id"], work["confirmed"], _stop_targets(work)) == (first, True, expected_stop)
    assert work["episode"] == {"task_id": live, "live": not tail_only}
    assert healed["works_complete"] is True and healed["works_gaps"] == []
