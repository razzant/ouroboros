"""Cold transfer through real pause, queue, wake and continuation consumers."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _fast_hold, _install_queue, _loop_ctx, _own_start, _supervisor_ctx
from tests._run_wait_shared import held_run



class Runtime:
    def __init__(self, identity="first"):
        self.active, self.calls, self.name, self.holds = True, [], identity, [["run-one", "invoke-one"]]

    def ensure_runs(self, pairs, *, task_id=""):
        self.calls.append((copy.deepcopy(pairs), task_id))
        return self.active and sorted(pairs) == self.holds and task_id == "sleeper"

    def identity(self):
        return {"runtime_id": self.name, "active": self.active}


def _setup(tmp_path, monkeypatch, *, direct=False, access="workspace_write", own=False, attempt=1):
    from ouroboros import budget_pause as bp, delegate_custody as custody, sleep_custody as sc
    from ouroboros.task_results import write_task_result

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda **_k: True)
    ctx, limit = _loop_ctx(tmp_path, "sleeper", direct=direct, attempt=attempt)
    ctx.project_id = "project"
    ctx.task_metadata = {"root_task_id": "sleeper", "project_id": "project"}
    limit.messages = [{"role": "user", "content": "original intent"}]
    folder = tmp_path / "project-folder"  # the folder its runs write in: the lane its custody keeps
    folder.mkdir(parents=True, exist_ok=True)  # callers may pass a store folder not made yet
    ctx.workspace_root, ctx.workspace_mode = str(folder), "external"  # as its row records it (#4538: the lane)
    task = {"id": "sleeper", "type": "task", "chat_id": 0, "root_task_id": "sleeper", "_attempt": attempt,
            "project_id": "project", "workspace_root": str(folder), "workspace_mode": "external",
            "budget_drive_root": str(tmp_path), "_is_direct_chat": direct}
    write_task_result(tmp_path, "sleeper", "running", chat_id=0, project_id="project", root_task_id="sleeper",
                      task_attempt=attempt)
    assert custody.emit(tmp_path, custody.STARTED, {"run_id": "run-one", "invocation_id": "invoke-one",
        "task_id": "sleeper", "root_task_id": "sleeper", "route": "route", "source": "delegate_start",
        "access": access, **(_own_start(tmp_path, task) if own else {})})
    if not direct:
        workers.RUNNING["sleeper"] = {"task": task, "worker_id": 0, "attempt": attempt}
        workers.WORKERS[0] = SimpleNamespace(busy_task_id="sleeper")
    runtime = Runtime()
    monkeypatch.setattr(sc, "_runtime", lambda _root: runtime)
    _fast_hold(monkeypatch, bp)
    return SimpleNamespace(q=q, state=state, workers=workers, ctx=ctx, limit=limit, task=task, runtime=runtime)


def _park(env, tmp_path, monkeypatch, *, direct=False, selected=None, run_until_park=None):
    from ouroboros import budget_pause as bp, model_sleep, sleep_custody as sc
    from supervisor.events_budget import install_exact_budget_pause

    if run_until_park is None:
        chosen = model_sleep.selectors(env.ctx, **({"runs": ["run-one"]} if selected is None else selected))
        armed = model_sleep.request_sleep(env.ctx, chosen, "cold")
        assert armed["reason"] == "sleep_armed", armed

        def run_until_park():
            bp.enter_cold_sleep(env.limit)

    observed_before_release = []

    def host_tick(ctx):
        assert ctx is env.ctx
        sc.reconcile(env.q, direct=[env.task] if direct else (), runtime=env.runtime)
        row = bp.budget_pause_row(tmp_path, "sleeper")
        if row.get("external_custody", {}).get("state") == "accepted":
            observed_before_release.append(row)
        return ""

    with monkeypatch.context() as transfer:
        transfer.setattr(bp, "_hold_control_reason", host_tick)
        try:
            with pytest.raises(bp.BudgetPauseRequested) as raised:
                run_until_park()
            row = raised.value.pause
            assert observed_before_release and sc.accepted_receipt("sleeper", row)
            assert observed_before_release[-1]["external_custody"] == row["external_custody"]
            assert "settlement" not in row
            sup = _supervisor_ctx(tmp_path, env.workers, env.q, [], [])
            event = bp.pause_event(env.task, row)
            if not direct:
                # The worker puts its slot id on the returned event, not on the task packet.
                event["worker_id"] = env.workers.RUNNING["sleeper"]["worker_id"]
            install_exact_budget_pause(sup, "sleeper", bp.exact_pause_marker(row)["checkpoint"], evt=event)
        finally:
            bp.end_dispatch_fence("sleeper")
    return bp.budget_pause_row(tmp_path, "sleeper")


def _park_warm(env, tmp_path, **hold):
    """The warm sleep a stop of its worker saved: its checkpoint and that stop's hold, no accepted transfer."""
    from ouroboros import budget_pause as bp, model_sleep, owner_wait
    from supervisor.restart_retention import park_saved_pause

    assert model_sleep.request_sleep(env.ctx, model_sleep.selectors(env.ctx), "warm")["reason"] == "sleep_armed"
    model_sleep.begin(env.ctx)
    saved = owner_wait.checkpoint_owner_wait(env.ctx, env.limit.messages, {}, {}, 1, [], set())
    owner_wait.set_owner_wait(tmp_path, "sleeper", {**saved, "state": "waiting"})
    task = park_saved_pause(env.task, env.task["_attempt"], tmp_path, pause_source="test_kept_sleep", **hold)
    assert task["_budget_pause"]["reason"] == "sleep" and task["_budget_pause_hold"]
    assert not bp.budget_pause_row(tmp_path, "sleeper").get("external_custody"), "warm sleep did not transfer"
    env.workers.RUNNING.pop("sleeper")
    env.workers.PENDING.append(task)
    return task


def _own_session(env, root, run_id, **facts):
    """A session this attempt starts beside ``run-one``: the real claim names the attempt on its start row."""
    from ouroboros.delegate_start_claims import claimed_start_request

    binding = _own_start(root, env.task)
    assert claimed_start_request(root, actor_ctx=env.ctx, first_start=True, task_id="sleeper", root_task_id="sleeper",
                                 invocation_id=f"invoke-{run_id}", route="route", request={"prompt": "the order"},
                                 **binding) == (True, {})
    held_run(root, run_id, "sleeper", access="workspace_write", **binding, **facts)
    env.runtime.holds.append([run_id, f"invoke-{run_id}"])


def _adopted_first_session(root, *, by):
    """``run-one``, started by the work's first attempt, as attempt ``by`` recorded its adoption."""
    from ouroboros import delegate_recovery

    delegate_recovery._write(root, {
        "schema": 2, "task_id": "sleeper", "status": "adopted", "cause": delegate_recovery.CAUSE_WORKER_CRASH,
        "old_attempt": by - 1, "new_attempt": by,
        "holders": [{"run_id": "run-one", "pending_invocation_id": "", "status": "adopted"}]})


def _sweep_cannot_read(root, error=None):
    """The fault ``run-one`` keeps after the real sweep cannot read it."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_custody_reconcile import _reconcile_one
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    def unanswered(_run_id):
        raise error or ClaudexorUnavailable("daemon_not_answering", "the engine did not answer this read")

    assert _reconcile_one(root, SimpleNamespace(get_run=unanswered), run(root, "run-one"))["action"] == "unreadable"
    return run(root, "run-one").containment_fault


def _resume_transport(monkeypatch):
    """Log real observer transport calls without a daemon. A requested stop does not settle either run."""
    from ouroboros.gateways import claudexor

    calls = []

    class Gateway:
        def handshake(self):
            return {"compatible": True}

        def cancel_run(self, rid, reason=""):
            calls.append(("cancel", rid))
            return {"accepted": True, "status": "accepted"}

        def get_run(self, rid):
            calls.append(("get", rid))
            return {"summary": {"state": "running"}}

        def close(self):
            pass

    monkeypatch.setattr(claudexor, "ClaudexorGateway", Gateway)
    return calls


@pytest.mark.parametrize(("terminal", "direct"), [(False, False), (True, True)])
@pytest.mark.parametrize("door", ["wake", "explicit"])
def test_exact_cold_transfer_park_wake_and_same_author_restore(tmp_path, monkeypatch, direct, terminal, door):
    from ouroboros import budget_pause as bp, delegate_custody_current as current, owner_wait
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.project_lease import candidate_is_leasable, lane_holders
    from supervisor.sleep_wake import wake_ready_sleepers

    env = _setup(tmp_path, monkeypatch, direct=direct)
    pause = _park(env, tmp_path, monkeypatch, direct=direct)
    assert pause["state"] == "paused" and env.workers.RUNNING == {}
    task = env.workers.PENDING[0]
    holders = lane_holders(env.workers.RUNNING.values(), env.workers.PENDING)
    assert holders == {("folder", task["workspace_root"]): {"sleeper"}}
    foreign = {"id": "foreign", "project_id": "project", "workspace_root": task["workspace_root"],
               "workspace_mode": "external"}
    assert not candidate_is_leasable(foreign, holders)
    assert candidate_is_leasable(task, holders)
    run = current.run(tmp_path, "run-one")
    assert not run.settled
    if terminal:
        # Exercise the additive current field before collection code is integrated.
        original = current._decode
        monkeypatch.setattr(current, "_decode", lambda raw: _terminal(original(raw)))
    else:
        assert write_owner_message(tmp_path, "come back", "sleeper", msg_id="owner-wake")
    if door == "explicit":
        from supervisor.restart_retention import HOLD_SAVED_SLEEP_RECOVERY, hold_after_stop

        hold_after_stop(task, tmp_path, HOLD_SAVED_SLEEP_RECOVERY)
        assert task["_budget_pause_hold"] and not wake_ready_sleepers(env.q)[0]["ok"]
        controls = _resume_transport(monkeypatch)
        env.runtime.active = False
        refused = env.q.resume_budget_paused_task("sleeper")
        assert refused["error"] == "external_runs_unsettled" and not controls, refused
        assert "_budget_pause_resume" not in task and not current.run(tmp_path, "run-one").settled
        env.runtime.active = True  # the same binding comes back under body responsibility
        resumed = env.q.resume_budget_paused_task("sleeper")
        assert resumed["ok"] and not controls, (resumed, controls)
    else:
        out = wake_ready_sleepers(env.q)
        assert out[0]["ok"], out
        assert out[0]["ready"]["reason"] == ("run:run-one" if terminal else "owner_text")
    handoff = task["_budget_pause_resume"]
    assert handoff["authority"] == ("sleep_readiness" if door == "wake" else "explicit_resume")
    assert handoff["external_runs"]["body_custody"]["runs"] == [["run-one", "invoke-one"]]
    fresh_ctx, _ = _loop_ctx(tmp_path, "sleeper", direct=direct)
    fresh_ctx.budget_pause_resume = handoff
    saved = bp.load_budget_pause(fresh_ctx)
    assert saved["task_id"] == "sleeper" and saved["task_attempt"] == 1
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a: (None, "max"))
    messages, usage = [], {}
    bp.resume_paused_loop(SimpleNamespace(_ctx=fresh_ctx), saved, messages, {}, usage, set(),
                          budget_remaining_usd=5.0)
    assert messages[0]["content"] == "original intent"
    assert fresh_ctx.task_id == run.task_id == "sleeper"
    assert fresh_ctx.active_model == "m" and fresh_ctx.active_effort == "high"
    assert bp.budget_pause_row(tmp_path, "sleeper")["grant"]["consumed_at"]
    assert "body retained your exact external runs" in messages[-1]["content"]
    assert not current.run(tmp_path, "run-one").settled, "return never invents collection or stop"


@pytest.mark.parametrize(("door", "recovery", "registered"), [
    ("wake", "live", True), ("explicit", "live", True), ("wake", "restore", True), ("explicit", "restore", True),
    ("explicit", "damaged", True), ("wake", "restore", False),
])
def test_moved_cold_api_work_returns_on_its_retained_folder(tmp_path, monkeypatch, door, recovery, registered):
    """A Project-scoped API task has no task-to-room binding until conversion; keep its already-retained lane. So does
    one admitted under an id no Project had (not ``registered``) and moved into the Project registered under it since."""
    import asyncio
    from pathlib import Path

    from ouroboros import budget_pause as bp, delegate_custody as custody, sleep_custody as sc
    from ouroboros.gateway.projects import api_project_from_task
    from ouroboros.gateway.tasks import api_tasks_create
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.project_lease import lane_holders
    from ouroboros.project_placement import pending_placement
    from ouroboros.projects_registry import _registry_path, create_project, project_binding_for_task
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.control_task_results import await_messages_entry
    from supervisor import workspace_preparation
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._budget_pause_exact_helpers import _idle_worker
    from tests.test_project_lease_ui_conversion import _request

    root, old, new, repo = (tmp_path / name for name in ("data", "old", "new", "body"))
    for folder in (root, old, new, repo):
        folder.mkdir()
    q, state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", root / "settings.json")
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setattr(workers, "REPO_DIR", repo)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    if recovery == "live":
        monkeypatch.setattr(q, "persist_queue_snapshot", lambda **_k: True)
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda _event: None))
    old_room = create_project(root, "project", working_dir=str(old))
    new_room = create_project(root, "new-room", working_dir=str(new)) if registered else {"id": "new-room"}
    scope = old_room["id"] if registered else new_room["id"]
    inbox = []
    _idle_worker(workers, inbox)
    worker = workers.WORKERS[0]
    request = _request(root, {"task_id": "sleeper", "description": "keep the bound run", "project_id": scope,
                              "workspace_root": str(old), "memory_mode": "empty"})
    request.app.state.repo_dir = repo
    created = asyncio.run(api_tasks_create(request))
    assert created.status_code == 200, created.body
    assert project_binding_for_task(root, "sleeper") is None
    workers.assign_tasks()
    [first] = inbox
    inbox.clear()
    assert first["project_id"] == scope and first["workspace_root"] == str(old)
    assert custody.emit(root, custody.STARTED, {"run_id": "run-one", "invocation_id": "invoke-one",
        "task_id": "sleeper", "root_task_id": "sleeper", "route": "route", "source": "delegate_start",
        "access": "workspace_write"})
    runtime = Runtime()
    monkeypatch.setattr(sc, "_runtime", lambda address: runtime if Path(address) == root else None)
    ctx, limit = _loop_ctx(root, "sleeper")
    ctx.drive_root, ctx.project_id = Path(first["drive_root"]), first["project_id"]
    ctx.workspace_root, ctx.workspace_mode = old, first["workspace_mode"]
    limit.messages = [{"role": "user", "content": "keep the bound run"}]
    limit.tool_schemas = [{"type": "function", "function": await_messages_entry().schema}]
    limit.accumulated_usage, limit.llm_trace = {}, {"tool_calls": []}
    env = SimpleNamespace(q=q, workers=workers, ctx=ctx, limit=limit, task=first, runtime=runtime)
    _fast_hold(monkeypatch, bp)
    pause = _park(env, root, monkeypatch)
    assert worker.busy_task_id is None
    [parked] = q.PENDING
    receipt = sc.carrier_receipt(parked)
    assert receipt == pause["external_custody"] and receipt["retains_project_lane"]

    if not registered:
        create_project(root, "new-room", working_dir=str(new))
    moved = asyncio.run(api_project_from_task(_request(root, {"task_id": "sleeper", "id": new_room["id"]})))
    assert moved.status_code == 200, moved.body
    assert project_binding_for_task(root, "sleeper")["project_id"] == new_room["id"]
    assert sc.carrier_receipt(parked) == receipt
    assert not sc.carrier_receipt({**parked, "project_id": "another-room"})
    assert not sc.carrier_receipt({**parked, "id": "peer"})
    if recovery != "live":
        registry = _registry_path(root)
        original = registry.read_bytes()
        before = load_task_result(root, "sleeper", strict=True)["status"]
        assert q.publish_queue_snapshot(reason="test_before_registry_unreadable") is True
        registry.write_text("{torn", encoding="utf-8")
        q.PENDING.clear()
        q.restore_pending_from_snapshot()  # the refused enqueue retains the row without counting it as admitted
        [parked] = q.PENDING
        assert parked["id"] == "sleeper"
        assert parked["_project_admission_restore_hold"]["reason"] == "project_routing_fence_lookup_failed"
        assert sc.carrier_receipt(parked) == receipt
        for key in ("project_id", "workspace_root", "workspace_mode", "_project_admission"):
            assert parked[key] == first[key]
        assert q.publish_queue_snapshot(reason="test_project_hold_round_trip") is True
        [entry] = load_queue_document(root)["pending"]
        image = entry["task"]
        assert image["id"] == "sleeper" and image.get("_budget_pause_resume") is None
        assert image["_project_admission_restore_hold"] == parked["_project_admission_restore_hold"]
        assert image["_budget_pause"]["external_custody"] == receipt
        workers.assign_tasks()
        assert not inbox and parked.get("_terminalization_retry") is None
        registry.write_bytes(original)
        workers.assign_tasks()
        assert not inbox and parked["_project_admission_restore_hold"] and parked.get("_terminalization_retry") is None
        assert load_task_result(root, "sleeper", strict=True)["status"] == before
    peer_request = _request(root, {"task_id": "peer", "description": "other tree", "project_id": old_room["id"],
                                   "workspace_root": str(old), "memory_mode": "empty"})
    peer_request.app.state.repo_dir = repo
    peer_created = asyncio.run(api_tasks_create(peer_request))
    assert peer_created.status_code == 200 and load_task_result(root, "peer", strict=True)["status"] == "scheduled"

    if door == "wake":
        assert ctx.drive_root != root  # empty-memory work reads its own mailbox, not the payer's store
        assert write_owner_message(ctx.drive_root, "wake", "sleeper", msg_id="after-placement")

    def resume():
        if door == "wake":
            outcomes = wake_ready_sleepers(q, only="sleeper")
            assert len(outcomes) == 1, outcomes
            [outcome] = outcomes
            assert outcome["ready"]["reason"] == "owner_text", outcome
            return outcome
        return q.resume_budget_paused_task("sleeper")

    controls = _resume_transport(monkeypatch)
    runtime.active = False
    denied = resume()
    assert denied["error"] == "external_runs_unsettled" and parked.get("_budget_pause_resume") is None, denied
    denied_pause = bp.budget_pause_row(root, "sleeper")
    assert denied_pause["state"] == "paused" and not denied_pause.get("grant")
    assert sc.accepted_receipt("sleeper", denied_pause) == receipt  # missing live proof does not discard custody
    workers.assign_tasks()
    assert not inbox and not workers.RUNNING and worker.busy_task_id is None
    runtime.active = True
    assert resume()["ok"] and not controls
    # Advance the actual managed assignment lane through its late final check immediately before put.
    jobs = []
    generation = SimpleNamespace(launches_closed=lambda: False, closed=lambda: False,
                                 wait_store=lambda fn, **_: fn(), submit=lambda fn, _lane: jobs.append(fn) or True)
    monkeypatch.setattr(workspace_preparation, "current_generation", lambda: generation)
    if recovery == "damaged":
        # Isolate an unreadable carrier copy, not a failed grant: its independently verified receipt still stands.
        with monkeypatch.context() as damage:
            marker = parked["_budget_pause_resume"]["pause"]
            damage.delitem(marker, "external_custody")
            durable = bp.budget_pause_row(root, "sleeper")
            assert durable["state"] == "resume_granted" and sc.accepted_receipt("sleeper", durable) == receipt
            assert not sc.carrier_receipt(parked)
            workers.assign_tasks()
            assert not inbox and not jobs and not workers.RUNNING and worker.busy_task_id is None
            assert parked["_project_admission_restore_hold"] and parked.get("_terminalization_retry") is None
            assert (parked["project_id"], parked["workspace_root"]) == (old_room["id"], str(old))
            assert {row["id"] for row in q.PENDING} == {"sleeper", "peer"}
            assert lane_holders(workers.RUNNING.values(), q.PENDING)[("folder", str(old))] == {"sleeper"}
            assert sc.accepted_owner_ids(q) == {"sleeper"}
            assert not sc.carrier_keeps_custody({**parked, "id": "peer"})
            runtime.calls.clear()
            assert sc.reconcile(q, runtime=runtime) == {"sleeper"}
            assert runtime.calls == [([["run-one", "invoke-one"]], "sleeper")]

    workers.assign_tasks()
    if recovery != "live":
        assert parked.get("_project_admission_restore_hold") is None and parked.get("_terminalization_retry") is None
    assert not inbox
    [launch] = jobs
    launch()
    [packet] = inbox
    assert (packet["id"], packet["_attempt"], packet["project_id"], packet["chat_id"]) == (
        "sleeper", first["_attempt"], scope, old_room["chat_id"] if registered else first["chat_id"])
    for key in ("workspace_root", "workspace_mode", "task_contract", "_project_admission"):
        assert packet[key] == first[key]
    assert packet["_phase_generation"] == workers.RUNNING["sleeper"]["phase_generation"]
    assert packet["_phase_generation"] and "_launch_claim" not in packet
    handoff = packet["_budget_pause_resume"]
    assert handoff["authority"] == ("sleep_readiness" if door == "wake" else "explicit_resume")
    assert handoff["pause"]["external_custody"] == receipt
    assert handoff["external_runs"]["body_custody"] == {
        "active": True, "binding": receipt["binding"], "runs": receipt["runs"]}
    assert pending_placement(root, packet)["project_id"] == new_room["id"]
    assert not packet.get("placement_applied_at")
    assert lane_holders(workers.RUNNING.values(), q.PENDING)[("folder", str(old), "acting")] == {"sleeper"}
    assert {row["id"] for row in q.PENDING} == {"peer"}

    if door == "explicit":  # no readiness mail to wake the second park immediately
        second = _repark_after_explicit_return(env, root, monkeypatch, packet, repo, old, new_room["id"])
        assert second["state"] == "paused" and second["project_id"] == old_room["id"]
        assert second["pause_id"] != pause["pause_id"] and second["pause_generation"] == pause["pause_generation"] + 1
        assert second["source_ref"]["sha256"] != pause["source_ref"]["sha256"]
        returned = next(row for row in q.PENDING if row["id"] == "sleeper")
        assert returned["workspace_root"] == str(old) and "_budget_pause_resume" not in returned
        second_receipt = sc.carrier_receipt(returned)
        assert second_receipt == second["external_custody"] and second_receipt["retains_project_lane"]
        assert second_receipt["runs"] == receipt["runs"] == [["run-one", "invoke-one"]]
        assert not sc.accepted_receipt("sleeper", {**second, "external_custody": receipt})
        assert not sc.carrier_receipt({**returned, "project_id": new_room["id"]})
        assert not sc.carrier_receipt({**returned, "id": "peer"})
        assert not workers.RUNNING and worker.busy_task_id is None
        holders = lane_holders(workers.RUNNING.values(), q.PENDING)
        assert {key: trees for key, trees in holders.items() if key[0] == "folder"} == {
            ("folder", str(old)): {"sleeper"}}
        assert not controls


def _repark_after_explicit_return(env, root, monkeypatch, packet, repo, old, room_id):
    """A scripted model receives the restored input and chooses cold sleep via the real tool loop."""
    from pathlib import Path
    from queue import Queue

    from ouroboros import budget_pause as bp, loop, owner_wait
    from ouroboros.agent import OuroborosAgent, _settle_start_origin
    from ouroboros.artifacts import read_actor_source_bytes
    from supervisor.events_budget import fold_consumed_resume
    from tests.test_placement_pinned_resources import _started

    def no_warm_park(*_args):
        pytest.fail("the worker's continuation owner must not be called for a cold park")

    # _started builds the context but does not attach the worker's continuation owner.
    with monkeypatch.context() as worker:
        worker.setattr(OuroborosAgent, "owner_wait_callback", staticmethod(no_warm_park), raising=False)
        actor, fresh = _started(repo, Path(packet["drive_root"]), packet, monkeypatch)
    assert actor.tools._ctx is fresh and fresh.owner_wait_callback is no_warm_park
    assert fresh.project_id == room_id and fresh.workspace_root == old.resolve()
    handoff = packet["_budget_pause_resume"]
    assert fresh.budget_pause_resume == handoff and Path(fresh.budget_drive_root) == root
    fresh.task_started_at = _settle_start_origin(dict(packet))

    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a: (None, "max"))
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *_a, **kw: (None, kw["start_mode"]))
    returned = False

    def resumed_model(call):
        nonlocal returned
        assert not returned, (call.accumulated_usage.get("exact_pause_unavailable"), call.messages[-5:])
        assert call.tools._ctx is fresh and fresh.budget_pause_resume is None
        consumed = bp.budget_pause_row(root, "sleeper")
        assert consumed["state"] == "resumed" and consumed["grant"]["consumed_at"]
        assert consumed["grant"]["grant_id"] == handoff["grant_id"]
        assert fold_consumed_resume(env.workers.RUNNING["sleeper"], root)
        text = [m.get("content") for m in call.messages]
        assert "keep the bound run" in text and any("body retained your exact external runs" in str(m) for m in text)
        returned = True
        reply = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "sleep-again", "type": "function", "function": {
                "name": "await_messages", "arguments": '{"mode":"cold","runs":["run-one"]}'}}]}
        return reply, 0.0, call.active_context_mode

    monkeypatch.setattr(loop, "_call_round_model", resumed_model)
    # Fail rather than making a network call if any other rail reaches the model client.
    llm = SimpleNamespace(default_model=lambda: "m")

    def run_until_park():
        loop.run_llm_loop([], actor.tools, llm, fresh.drive_root / "logs", lambda *_a, **_k: None, Queue(),
                          task_type="task", task_id="sleeper", budget_remaining_usd=5.0, drive_root=fresh.drive_root)

    env.ctx, env.task = fresh, packet
    row = _park(env, root, monkeypatch, run_until_park=run_until_park)
    assert returned
    source = json.loads(read_actor_source_bytes(root, "sleeper", row["source_ref"]))
    [result] = [m for m in source["messages"] if m.get("tool_call_id") == "sleep-again"]
    armed = json.loads(result["content"])
    assert (armed["reason"], armed["sleep_id"]) == ("sleep_armed", row["sleep"]["sleep_id"])
    return row


@pytest.mark.parametrize("case", ["warm_with_writer", "warm_independent_only", "money"])
def test_explicit_resume_of_saved_sleep_observes_while_money_still_requests_stops(tmp_path, monkeypatch, case):
    from tests._usage_store_testing import fresh_tariff_reads

    fresh_tariff_reads(monkeypatch)  # #5062: a door at the spent limit reads this test's own empty catalog

    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run
    from tests._budget_pause_exact_helpers import _parked

    if case == "money":
        q, state, _workers = _install_queue(tmp_path, monkeypatch)
        monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
        with monkeypatch.context() as initial_park:
            task, _ = _parked(tmp_path, initial_park, task_id="sleeper")
        held = {"task_id": "sleeper", "root_task_id": "sleeper", "route": "route"}
        assert custody.emit(tmp_path, custody.STARTED, {**held, "run_id": "run-one", "invocation_id": "invoke-one",
                                                       "source": "delegate_start", "access": "workspace_write"})
    else:
        env = _setup(tmp_path, monkeypatch)
        q, task = env.q, _park_warm(env, tmp_path)

    assert custody.emit(tmp_path, custody.STARTED, {"run_id": "panel-run", "invocation_id": "invoke-panel",
        "task_id": "sleeper", "root_task_id": "sleeper", "route": "route", "source": "review_substrate",
        "authority_source": "readonly", "access": "readonly"})
    if case == "warm_independent_only":
        assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "run-one", "task_id": "sleeper", "state": "succeeded"})

    transport = _resume_transport(monkeypatch)
    result = q.resume_budget_paused_task("sleeper")
    if case == "money":
        assert result["error"] == "external_runs_unsettled" and "_budget_pause_resume" not in task, result
        assert sorted(transport) == [("cancel", "panel-run"), ("cancel", "run-one"),
                                     ("get", "panel-run"), ("get", "run-one")]
    else:
        assert transport == [], "the sleep return neither cancels nor becomes a second review observer"
        if case == "warm_with_writer":
            assert result["error"] == "external_runs_unsettled", result
            assert result["action"] == "wait_for_delegated_runs_to_settle" and not result.get("acceptable_unknown")
            assert [item["run_id"] for item in result["runs"]] == ["run-one"] and "_budget_pause_resume" not in task
        else:
            assert result["ok"] and task["_budget_pause_resume"]["authority"] == "explicit_resume", result
    assert run(tmp_path, "panel-run").review_owned and not run(tmp_path, "panel-run").settled


@pytest.mark.parametrize("beside", ["nothing", "second_own_run", "ended_uncollected_run", "engine_unread_once",
                                    "adopted_by_this_retry", "independent_review"])
def test_explicit_resume_returns_a_saved_warm_sleep_to_every_own_open_run(tmp_path, monkeypatch, beside):
    """Its worker's stop saved this sleep, so no receipt names its runs: the binding each start recorded proves them,
    for this one Resume. The runs go on untouched and stay this work's own until it runs again; a review that cannot
    change the work stays with its controller."""
    from ouroboros import budget_pause as bp, sleep_custody as sc
    from ouroboros.delegate_custody_current import run
    from supervisor.sleep_wake import wake_ready_sleepers

    retry = beside == "adopted_by_this_retry"
    env = _setup(tmp_path, monkeypatch, own=True, attempt=2 if retry else 1)
    own = env.runtime.holds
    if beside in {"second_own_run", "ended_uncollected_run"} or retry:
        _own_session(env, tmp_path, "run-two", ended="succeeded" if beside == "ended_uncollected_run" else "")
    if retry:
        _adopted_first_session(tmp_path, by=2)
    elif beside == "engine_unread_once":  # no later read of the run clears this passing sweep's note
        assert _sweep_cannot_read(tmp_path)["reason"] == "reconcile_unreadable"
    elif beside == "independent_review":
        held_run(tmp_path, "panel-run", "sleeper", source="review_substrate", authority_source="readonly")
    task, transport = _park_warm(env, tmp_path), _resume_transport(monkeypatch)
    assert not any(woken["ok"] for woken in wake_ready_sleepers(env.q)) and env.runtime.calls == []

    env.runtime.active = False  # the body cannot answer for them yet
    refused = env.q.resume_budget_paused_task("sleeper")
    assert refused["error"] == "external_runs_unsettled" and "_budget_pause_resume" not in task, refused
    env.runtime.active, waiting = True, copy.deepcopy(task)
    with monkeypatch.context() as unwritten:  # a grant the saved queue does not hold is taken back whole
        unwritten.setattr(env.q, "persist_queue_snapshot", lambda **_k: False)
        assert env.q.resume_budget_paused_task("sleeper")["error"] == "snapshot_not_persisted"
    assert {key: value for key, value in task.items() if value is not None} == waiting
    returned = env.q.resume_budget_paused_task("sleeper")
    assert returned["ok"], returned
    handoff = task["_budget_pause_resume"]
    assert handoff["authority"] == "explicit_resume"
    assert sorted(handoff["external_runs"]["body_custody"]["runs"]) == own
    assert transport == [] and not any(run(tmp_path, run_id).settled for run_id, _invocation in own)
    assert not bp.budget_pause_row(tmp_path, "sleeper").get("external_custody"), "one Resume's proof is no receipt"
    assert sc.accepted_owner_ids(env.q) == {"sleeper"}, "no orphan sweep collects them before its worker starts"


@pytest.mark.parametrize("case", ["other_authority", "part_of_a_binding", "unknown_start", "accepted_unknown_start",
                                  "writing_panel", "earlier_attempt", "unconfirmed_stop", "stop_owed_by_panic",
                                  "unread_by_an_older_build", "unproved_absence", "another_wait", "owner_restart", "panic",
                                  "panic_not_received", "owner_pause"])
def test_a_saved_warm_sleep_gets_no_live_run_without_proof_or_over_a_stop(tmp_path, monkeypatch, case):
    """One open run without the proof returns none, the task's own included: an earlier attempt's, or one whose stop
    nobody confirmed, too. A later sweep that cannot read the engine leaves such a stop standing; an older build's
    note of one may have replaced it. My human's Restart and a Panic end delegated runs, and a closed Pause waits for
    those it stopped."""
    from ouroboros import delegate_custody as custody, owner_pause, owner_wait
    from ouroboros.control_actor import owner_door
    from ouroboros.delegate_custody_current import run
    from ouroboros.installation_stop import write_panic_input
    from ouroboros.remote_stops import PANIC_STOP_UNCONFIRMED
    from supervisor.events_budget import HOLD_OWNER_RESTART, HOLD_PANIC, budget_hold_fact
    from tests._owner_pause_ended_helpers import _pending

    env = _setup(tmp_path, monkeypatch, own=True, attempt=3 if case == "earlier_attempt" else 1)
    proof = _own_start(tmp_path, env.task)
    second = {"other_authority": {**proof, "authority_fingerprint": "f" * 64},
              "part_of_a_binding": {"authority_fingerprint": proof["authority_fingerprint"]},
              "accepted_unknown_start": {**proof, "resume_start_state": "unknown"},
              "writing_panel": {**proof, "source": "review_substrate"}}
    standing = {"unconfirmed_stop": "cancel_unverified", "stop_owed_by_panic": PANIC_STOP_UNCONFIRMED,
                "unread_by_an_older_build": "reconcile_unreadable"}
    if case in second:
        held_run(tmp_path, "run-two", "sleeper", access="workspace_write", **second[case])
    elif case == "unknown_start":
        _pending(tmp_path, "sleeper", "invoke-lost", tree="sleeper")
    elif case == "earlier_attempt":
        _adopted_first_session(tmp_path, by=2)  # the retry before this one had it
    elif case == "unproved_absence":
        from tests._shared import run_absent_in

        custody.bind_daemon_store(tmp_path, SimpleNamespace(store_identity="home"), run(tmp_path, "run-one"))
        assert _sweep_cannot_read(tmp_path)["reason"] == "reconcile_unreadable"
        assert _sweep_cannot_read(tmp_path, run_absent_in("other"))["reason"] == "run_absence_identity_unproven"
    elif case in standing:
        assert custody.record_containment_fault(tmp_path, run(tmp_path, "run-one"), standing[case])
        assert _sweep_cannot_read(tmp_path)["reason"] == standing[case]
    door = {"owner_restart": HOLD_OWNER_RESTART, "panic": HOLD_PANIC}.get(case)
    task = _park_warm(env, tmp_path, **({"sleep_hold_reason": door} if door else {}))
    if case == "another_wait":
        owner_wait.set_owner_wait(tmp_path, "sleeper", lambda wait: {**wait, "wait_id": "another-wait"})
    elif case == "owner_pause":
        owner_pause.install_fence(tmp_path, "sleeper", request_id="owner-pause")
    elif case == "panic_not_received":  # pressed after this work was saved, and still on
        write_panic_input(tmp_path)
    transport = _resume_transport(monkeypatch)
    with owner_door("api_task_resume"):
        refused = env.q.resume_budget_paused_task("sleeper")
    assert not refused["ok"] and "_budget_pause_resume" not in task and budget_hold_fact(task), refused
    if case == "panic_not_received":
        assert refused["error"] == "installation_panic_pending", refused
    else:
        assert case == "owner_pause" or refused["error"] == "external_runs_unsettled", refused
        assert env.runtime.calls == []
    assert not [call for call in transport if call[0] == "cancel"]


def test_a_move_beside_a_granted_warm_return_leaves_its_folder_until_this_execution_ends(tmp_path, monkeypatch):
    """Its runs were proved against the folder and contract the work stopped with, so a move made before its worker
    starts gives it its room now and its folder only after this execution. Without that grant it takes both."""
    from ouroboros import sleep_custody as sc
    from ouroboros.project_lease import wait_folders
    from ouroboros.project_placement import (
        execution_placement, move_task_to_project, placement_basis, queued_lane_folders, refresh_pending_placement)
    from ouroboros.projects_registry import create_project, project_binding_for_task
    from ouroboros.task_results import load_task_result
    from tests._budget_pause_exact_helpers import _idle_worker

    env = _setup(tmp_path, monkeypatch, own=True)
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda _event: None))
    proof, task = _own_start(tmp_path, env.task), _park_warm(env, tmp_path)
    old, new = task["workspace_root"], tmp_path / "new-folder"
    new.mkdir()
    create_project(tmp_path, "project", working_dir=old)
    create_project(tmp_path, "new-room", working_dir=str(new))
    assert env.q.resume_budget_paused_task("sleeper")["ok"]
    proved = {key: copy.deepcopy(task[key]) for key in ("workspace_root", "workspace_mode", "task_contract")}
    move_task_to_project(tmp_path, "sleeper", "new-room", origin={"absent": "mid_task_no_origin"},
                         basis=placement_basis(tmp_path, "sleeper", "new-room"),
                         running=env.workers.RUNNING, pending=env.workers.PENDING)
    assert project_binding_for_task(tmp_path, "sleeper")["project_id"] == "new-room"
    ungranted = {key: value for key, value in task.items() if key != "_budget_pause_resume"}
    assert execution_placement(tmp_path, ungranted) and queued_lane_folders(tmp_path, ungranted)[0] != wait_folders(task)

    assert refresh_pending_placement(tmp_path, task) and task["project_id"] == "new-room"
    assert queued_lane_folders(tmp_path, task) == (wait_folders(task), "") and sc.accepted_owner_ids(env.q) == {"sleeper"}
    inbox = []
    _idle_worker(env.workers, inbox)
    env.workers.assign_tasks()
    [packet] = inbox
    assert {key: packet[key] for key in proved} == proved and packet["project_id"] == "new-room"
    record = load_task_result(tmp_path, "sleeper")
    assert sc.recorded_authority(tmp_path, packet, record)[1] == proof["authority_fingerprint"], "its next Resume too"


@pytest.mark.parametrize(("door", "lost"), [
    ("saved_sleep_recovery", "before_dispatch"), ("owner_restart_hold", "before_dispatch"),
    ("panic_hold", "before_dispatch"), ("owner_restart_hold", "with_its_worker"),
    ("owner_restart_hold", "with_the_server"), ("owner_restart_hold", "beside_a_newer_grant"),
    ("panic_hold", "revocation_unwritten"),
    ("saved_sleep_recovery", "granted_by_an_older_build"), ("saved_sleep_recovery", "without_its_handoff")])
def test_an_unused_resume_of_a_saved_warm_sleep_returns_to_the_stop_it_lifted(tmp_path, monkeypatch, door, lost):
    """The Resume was taken back before the work ran, so a message that would wake a free sleeper must not wake this
    one, and my human's Restart or a Panic stays what stopped it. No worker is sent the queue's own rollback. A queue
    row that names no stop, or an older grant than the saved one, still returns under a hold."""
    from ouroboros import delegate_custody as custody
    from ouroboros.control_actor import owner_door
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.task_results import load_task_result
    from supervisor import restart_retention, worker_health
    from supervisor.budget_resume import revoke_exact_budget_resume
    from supervisor.events_budget import budget_hold_fact
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._budget_pause_exact_helpers import _idle_worker

    env = _setup(tmp_path, monkeypatch, own=True)
    task = _park_warm(env, tmp_path, sleep_hold_reason=door)
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "run-one", "task_id": "sleeper", "state": "succeeded"})
    stop, card = copy.deepcopy(budget_hold_fact(task)), load_task_result(tmp_path, "sleeper")["resource_limit"]

    def resume():
        with owner_door("api_task_resume"):
            resumed = env.q.resume_budget_paused_task("sleeper")
        assert resumed["ok"] and budget_hold_fact(task) is None, resumed

    resume()
    assert stop["reason"] == door
    if lost in {"with_its_worker", "with_the_server", "without_its_handoff"}:
        inbox = []
        _idle_worker(env.workers, inbox)
        env.workers.assign_tasks()
        assert "released_hold" not in inbox[0]["_budget_pause_resume"]
        meta = env.workers.RUNNING["sleeper"]
    if lost == "with_the_server":  # an ordinary stop finds the row at its worker, the grant unused
        assert restart_retention.park_saved_running_rows(
            env.workers.RUNNING, env.workers.PENDING, (), tmp_path) == ["sleeper"]
    elif lost in {"with_its_worker", "without_its_handoff"}:
        monkeypatch.setattr(worker_health, "_dead_job_is_current", lambda _job: True)
        if lost == "without_its_handoff":  # the reaper then rebuilds it from the saved grant
            del meta["task"]["_budget_pause_resume"]
        job = {"worker": env.workers.WORKERS[0], "worker_id": 0, "task_id": "sleeper", "meta": meta, "exitcode": 1,
               "task": copy.deepcopy(meta["task"]), "drive_root": str(tmp_path)}  # the reaper works on its own copy
        assert worker_health._complete_exact_budget_pause_after_death(
            job, tmp_path, job["task"], "sleeper", meta["attempt"]) == (True, True)
    elif lost == "beside_a_newer_grant":  # the saved queue still holds the first of two Resumes
        first = copy.deepcopy(task)
        assert revoke_exact_budget_resume(task, "budget_exhausted_before_dispatch")
        resume()
        env.workers.PENDING[:] = [first]
        assert not revoke_exact_budget_resume(first, "restart_before_dispatch"), "its own grant was already revoked"
    elif lost == "revocation_unwritten":
        from ouroboros.work_stop import continuation_refusal

        def unavailable(*args, **kwargs):
            raise OSError("revocation could not be saved")

        with monkeypatch.context() as failure:
            failure.setattr("ouroboros.budget_pause.set_budget_pause", unavailable)
            assert not revoke_exact_budget_resume(task, "restart_before_dispatch")
        assert continuation_refusal(task)["reason"] == "restart_revocation_unwritten"
    else:
        if lost == "granted_by_an_older_build":  # its grant names no stop
            del task["_budget_pause_resume"]["released_hold"]
        assert revoke_exact_budget_resume(task, "budget_exhausted_before_dispatch")
    [parked] = env.workers.PENDING
    if lost in {"granted_by_an_older_build", "without_its_handoff"}:
        assert budget_hold_fact(parked)["reason"] == door
    else:
        assert budget_hold_fact(parked) == stop and load_task_result(tmp_path, "sleeper")["resource_limit"] == card
    assert write_owner_message(tmp_path, "come back", "sleeper", msg_id="owner-wake")
    assert not any(woken["ok"] for woken in wake_ready_sleepers(env.q)) and "_budget_pause_resume" not in parked
    if lost == "revocation_unwritten":
        assert env.q.resume_budget_paused_task("sleeper")["error"] == "panic_requires_owner_resume"
        resume()


@pytest.mark.parametrize(("lifted", "found"), [
    ("owner_restart_hold", "queued"), ("panic_hold", "queued"), ("owner_restart_hold", "at_its_worker"),
    ("panic_hold", "at_boot")])
def test_a_panic_over_an_unused_resume_holds_the_work_under_its_own_press(tmp_path, monkeypatch, lifted, found):
    """The Resume had lifted an older stop, and a Panic came before the work ran. Restoring the old stop would refuse
    the new hold, and an answer to the old one could then release the work. So the Panic writes only its own, whether
    it finds the grant queued, at a worker that has not used it, or first at the next boot."""
    from ouroboros import delegate_custody as custody, server_control
    from ouroboros.control_actor import owner_door
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import panic_hold_id
    from supervisor import events_budget, queue
    from tests._budget_pause_exact_helpers import _idle_worker
    from tests._work_stop_helpers import live_panic
    from tests._worker_recovery_helpers import _pool_events

    persist = queue.persist_queue_snapshot
    env = _setup(tmp_path, monkeypatch, own=True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", persist)  # the boot below reads what the stop saved
    _pool_events(env.workers, monkeypatch)
    task = _park_warm(env, tmp_path, sleep_hold_reason=lifted)
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "run-one", "task_id": "sleeper", "state": "succeeded"})
    old, old_press = copy.deepcopy(events_budget.budget_hold_fact(task)), panic_hold_id(task)
    project, written = events_budget.project_hold_result, []
    with owner_door("api_task_resume"):
        assert env.q.resume_budget_paused_task("sleeper")["ok"] and old["reason"] == lifted
    if found == "at_its_worker":
        _idle_worker(env.workers, [])
        env.workers.assign_tasks()
        assert "sleeper" in env.workers.RUNNING
    monkeypatch.setattr(events_budget, "project_hold_result",
                        lambda root, task_id, hold, **kw: written.append(hold) or project(root, task_id, hold, **kw))
    (tmp_path / "state" / "panic_stop.flag").write_text("panic")
    if found != "at_boot":
        live_panic(tmp_path, monkeypatch)
        env.workers.WORKERS[0] = SimpleNamespace(wid=0, proc=SimpleNamespace(
            pid=None, is_alive=lambda: False, terminate=lambda: None, join=lambda **_kw: None))
        assert env.workers.kill_workers(force=True, archive_service_logs=False, reconcile_delegate_custody=False,
                                        reconcile_review_custody=False)
        press = panic_hold_id(env.workers.PENDING[0])
        monkeypatch.setattr(server_control, "_restart_stop_requested", False)  # the next process has not stopped
    env.workers.PENDING.clear()
    env.workers.RUNNING.clear()
    assert env.q.restore_pending_from_snapshot() == 1
    [parked] = env.workers.PENDING
    current = events_budget.budget_hold_fact(parked)
    assert current["reason"] == "panic_hold" and not parked.get("_budget_pause_resume"), current
    assert panic_hold_id(parked) not in {"", old_press} and old not in written
    assert found == "at_boot" or panic_hold_id(parked) == press, "the boot keeps the stop's own hold"
    assert load_task_result(tmp_path, "sleeper")["resource_limit"]["held_at"] == current["held_at"] != old["held_at"]


def _terminal(run):
    run.terminal_state = "succeeded"
    return run


def test_lost_hint_and_runtime_replacement_rebind_the_existing_receipt(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, sleep_custody as sc
    env = _setup(tmp_path, monkeypatch, direct=True)
    row = _park(env, tmp_path, monkeypatch, direct=True)
    old = copy.deepcopy(row["external_custody"])
    replacement = Runtime("successor")
    assert sc.reconcile(env.q, runtime=replacement) == {"sleeper"}
    assert replacement.calls == [([["run-one", "invoke-one"]], "sleeper")]
    assert bp.budget_pause_row(tmp_path, "sleeper")["external_custody"] == old
    assert sc.carrier_receipt(env.workers.PENDING[0]), "runtime id is provenance, not validity"
    replacement.active = False
    assert sc.reconcile(env.q, runtime=replacement) == {"sleeper"}, "outage must not invent an orphan"


def test_question_wakes_an_active_transferred_run(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, delegate_custody_current as current, owner_wait, sleep_custody as sc
    from ouroboros.model_sleep import wake_reason
    from supervisor.sleep_wake import wake_ready_sleepers
    env = _setup(tmp_path, monkeypatch)
    _park(env, tmp_path, monkeypatch)
    real = current._decode

    def question(raw):
        run = real(raw)
        run.pending_interaction_ids = ["question-1"]
        run.interaction_source = {"artifact": "question-source", "sha256": "source-hash"}
        return run

    monkeypatch.setattr(current, "_decode", question)
    result = wake_ready_sleepers(env.q)
    assert result[0]["ok"] and result[0]["ready"]["reason"] == "run_question:run-one"
    assert current.run(tmp_path, "run-one").terminal_state == ""
    ctx, _limit = _loop_ctx(tmp_path, "sleeper")
    ctx.budget_pause_resume = env.workers.PENDING[0]["_budget_pause_resume"]
    saved = bp.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a: (None, "max"))
    messages, usage = [], {}
    bp.resume_paused_loop(SimpleNamespace(_ctx=ctx), saved, messages, {}, usage, set(), budget_remaining_usd=5.0)
    assert ctx._sleep_interaction_seen == {"run-one": ["question-1"]}
    retained = owner_wait.continuation_state(ctx, messages, {}, usage, 4, [], set())
    restored, _ = _loop_ctx(tmp_path, "sleeper")
    owner_wait.restore_continuation_state(SimpleNamespace(_ctx=restored), retained, [], {}, {}, set())
    chosen = {"body_runs": [["run-one", "invoke-one"]], "any_mail": False,
              "interaction_seen": sc.seen_interactions(restored, [["run-one", "invoke-one"]])}
    assert wake_reason(restored, chosen) == "", "the delivered question notice does not buy another wake"
    restored._sleep_interaction_seen = {"other-run": ["question-1"]}
    chosen["interaction_seen"] = {}
    assert wake_reason(restored, chosen) == "run_question:run-one", "ids are scoped by run"


@pytest.mark.parametrize("route", ["budget", "custody", "stale"])
def test_received_grant_precedes_an_answer_during_the_next_exact_pause(tmp_path, monkeypatch, route):
    from contextlib import closing
    from queue import Queue
    from ouroboros import budget_pause, owner_quiz, owner_wait, owner_wait_store
    from tests._budget_pause_exact_helpers import _quiet_external
    from tests._store_journal_shared import write_hold

    monkeypatch.setattr(owner_wait_store, "_pending", {})
    monkeypatch.setattr(owner_quiz, "_DELIVERED", {})

    env = _setup(tmp_path, monkeypatch)
    ctx = env.ctx
    ctx.event_queue = Queue()
    owner_quiz.record_asked(tmp_path, ctx.task_id, quiz_id="q", question="Proceed?", options=[],
                            wait_for_answer=True, assumption="Keep draft")
    owner_quiz.request_quiz_wait(ctx, "q")
    wait = owner_wait.checkpoint_owner_wait(ctx, [], {}, {}, 4, [], set())
    owner_wait.set_owner_wait(tmp_path, ctx.task_id, {**wait, "state": "waiting"})
    granted = owner_wait.set_owner_wait(tmp_path, ctx.task_id, {**wait, "state": "resumed",
                                       "resume_reason": "timeout", "resume_grant_id": "grant"})
    with closing(write_hold(tmp_path / "state/current.sqlite")):
        owner_wait_store.confirm_question_return(ctx, wait, "timeout", "grant", (Queue(), {}))
        owner_wait_store.announce_wait_ended(tmp_path, ctx.task_id, "q", 1, ended_at=granted["wait_ended_at"],
                                            receipt=ctx._received_owner_grant)
        owner_wait_store.retry_wait_writes()
        assert owner_wait_store._pending and owner_quiz.quiz_states(tmp_path, ctx.task_id)["q"]["wait_for_answer"]
    owner_quiz._DELIVERED.clear()  # the worker has its own receipt, independent of the server's memory
    if route == "stale":
        owner_wait.set_owner_wait(tmp_path, ctx.task_id, {**granted, "resume_grant_id": "different"})
    if route == "custody":
        _park(env, tmp_path, monkeypatch)
    else:
        _quiet_external(monkeypatch, budget_pause)
        try:
            with pytest.raises(budget_pause.BudgetPauseRequested):
                budget_pause.request_pause(env.limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED,
                                           scope="global", reason_text="budget")
        finally:
            budget_pause.end_dispatch_fence(ctx.task_id)
    owner_wait_store._pending.clear()
    assert budget_pause.budget_pause_row(tmp_path, ctx.task_id)["source_ref"]
    answer = owner_quiz.record_answered(tmp_path, ctx.task_id, quiz_id="q", request_id="r", option_index=None, comment="Yes")
    assert answer["ok"]
    assert ("Keep draft" in owner_quiz.recorded_answer_frame(answer["block"])) == (route != "stale")
    assert answer["block"].get("wait_ended_at") == (None if route == "stale" else granted["wait_ended_at"])


def test_confirmation_expiry_withdraws_exact_unaccepted_seed(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, model_sleep, routing_wait, sleep_custody as sc
    env = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _bound: 0)
    model_sleep.request_sleep(env.ctx, model_sleep.selectors(env.ctx, runs=["run-one"]), "cold")
    bp.enter_cold_sleep(env.limit)
    row = bp.budget_pause_row(tmp_path, "sleeper")
    assert row["state"] == "abandoned" and not bp.dispatch_fenced("sleeper")
    assert env.ctx._model_sleep is None
    assert sc.reconcile(env.q, runtime=env.runtime) == set()
    assert bp.budget_pause_row(tmp_path, "sleeper")["state"] == "abandoned"
    assert "not confirmed" in env.limit.messages[-1]["content"]


def test_acceptance_racing_withdrawal_wins_without_returning_awake(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, model_sleep, routing_wait, sleep_custody as sc
    env = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _bound: 0)
    real = sc._replace
    raced = []

    def replace(root, tid, expected, replacement):
        if replacement.get("state") == "abandoned" and not raced:
            raced.append(True)
            sc.reconcile(env.q, runtime=env.runtime)
        return real(root, tid, expected, replacement)

    monkeypatch.setattr(sc, "_replace", replace)
    model_sleep.request_sleep(env.ctx, model_sleep.selectors(env.ctx, runs=["run-one"]), "cold")
    with pytest.raises(bp.BudgetPauseRequested) as result:
        bp.enter_cold_sleep(env.limit)
    assert raced and sc.accepted_receipt("sleeper", result.value.pause)
    bp.end_dispatch_fence("sleeper")


def test_owner_pause_routes_real_stop_for_a_cold_receipt_without_sleep_settlement_flag(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, owner_pause, delegate_custody as custody
    from ouroboros.gateways import claudexor
    from supervisor.owner_pause_control import _record_settled_member
    env = _setup(tmp_path, monkeypatch)
    _park(env, tmp_path, monkeypatch)
    owner_pause.install_fence(tmp_path, "sleeper", request_id="owner-pause")
    calls, reads = [], []

    class Gateway:
        def handshake(self):
            pass

        def get_run(self, rid):
            reads.append(rid)
            return {"summary": {"state": "running"}}

        def close(self):
            pass

    def cancel(root, gateway, run, reason):
        calls.append((run.run_id, reason))
        return {"outcome": custody.CANCEL_REQUESTED}

    monkeypatch.setattr(claudexor, "ClaudexorGateway", Gateway)
    monkeypatch.setattr(custody, "cancel_and_verify", cancel)
    _record_settled_member(env.q, env.workers.PENDING[0])
    _record_settled_member(env.q, env.workers.PENDING[0])
    assert calls == [("run-one", "owner_pause_settlement_check")]
    assert reads == ["run-one"], "repeated Pause observation must not resend the control"
    row = bp.budget_pause_row(tmp_path, "sleeper")
    assert row["external_runs"]["runs"][0]["state"] == "stop_requested"
    assert "settlement" not in row

    monkeypatch.setattr(owner_pause, "member_fence", lambda _ctx: {"state": "unknown"})
    _record_settled_member(env.q, env.workers.PENDING[0])
    assert len(reads) == 1, "unknown Pause authority cannot authorize another control"


def test_an_owner_pause_over_a_cold_sleep_is_named_when_the_sleep_wakes(tmp_path, monkeypatch):
    """R1 #1562: the owner's Pause stopped a cold sleeper's own run. The sleep keeps its reason and
    its own notices, and its wake also names what became of that run: the Pause's participants,
    associated by the record the Pause wrote, not by the checkpoint's reason."""
    from ouroboros import budget_pause as bp, owner_pause, owner_wait
    from ouroboros.gateways import claudexor
    from supervisor.owner_pause_control import _record_settled_member
    from supervisor.sleep_wake import wake_ready_sleepers

    env = _setup(tmp_path, monkeypatch)
    _park(env, tmp_path, monkeypatch)
    fence = owner_pause.install_fence(tmp_path, "sleeper", request_id="owner-pause")

    class Daemon:
        def handshake(self, **_kw):
            return {"compatible": True}

        def cancel_run(self, run_id, reason=""):
            return {"accepted": True, "status": "accepted"}

        def get_run(self, run_id, **_kw):
            return {"lastSeq": 4, "summary": {"state": "cancelled", "spendUsd": 0.0,
                                              "outcomeFacts": {"reason": "host_cancelled"},
                                              "resumable": {"cause": "cancelled"}}}

        def close(self):
            return None

    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: Daemon())
    _record_settled_member(env.q, env.workers.PENDING[0])
    row = bp.budget_pause_row(tmp_path, "sleeper")
    assert row["reason"] == "sleep", "the sleep keeps its own reason"
    assert [(item["run_id"], item["stop_outcome"]) for item in row["episode_runs"]] == [("run-one", "confirmed")]
    assert "episode_runs_partial" not in row, "this Pause's own first observation starts its list"
    owner_pause.release_fence(tmp_path, "sleeper", reason="owner_resume")
    assert not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, "sleeper")), fence
    out = wake_ready_sleepers(env.q)
    assert out and out[0]["ok"], out
    ctx, _ = _loop_ctx(tmp_path, "sleeper")
    ctx.budget_pause_resume = env.workers.PENDING[0]["_budget_pause_resume"]
    saved = bp.load_budget_pause(ctx)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a: (None, "max"))
    messages: list = []
    bp.resume_paused_loop(SimpleNamespace(_ctx=ctx), saved, messages, {}, {}, set(), budget_remaining_usd=5.0)
    texts = [str(message.get("content") or "") for message in messages]
    assert any("body retained your exact external runs" in text for text in texts), "sleep notices stay"
    named = [line for text in texts for line in text.splitlines() if line.startswith("- run run-one")]
    assert len(named) == 1, f"the wake names the run the owner's Pause stopped, once: {texts}"
    line = named[0]
    assert "this Pause requested its stop (stop outcome: confirmed)" in line
    assert "engine terminal: cancelled (host_cancelled)" in line


def test_retained_lane_dependency_blocks_cold_but_unencumbered_cold_survives(tmp_path, monkeypatch):
    from ouroboros import model_sleep, delegate_custody as custody
    from ouroboros.task_results import write_task_result
    env = _setup(tmp_path, monkeypatch)
    folder = env.task["workspace_root"]  # the folder its retained custody keeps (#4538: a lane is a shared folder)
    write_task_result(tmp_path, "other-root", "scheduled", project_id="project", root_task_id="other-root")
    other = {"id": "other-root", "root_task_id": "other-root", "workspace_root": folder, "workspace_mode": "external"}
    (tmp_path / "state" / "queue_snapshot.json").write_text(json.dumps({"pending": [{"id": "other-root", "task": other}],
                                                                       "running": []}))
    selected = model_sleep.selectors(env.ctx, tasks=["other-root"])
    with pytest.raises(ValueError, match="keeps the lane of your folder"):
        model_sleep.request_sleep(env.ctx, selected, "cold")
    custody.emit(tmp_path, custody.SETTLED, {"run_id": "run-one", "task_id": "sleeper", "state": "succeeded"})
    assert model_sleep.request_sleep(env.ctx, selected, "cold")["reason"] == "sleep_armed"


def test_unaccepted_request_never_releases_worker_and_new_scope_never_borrows_receipt(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, sleep_custody as sc
    from supervisor.events_budget import install_exact_budget_pause
    env = _setup(tmp_path, monkeypatch)
    row = _park(env, tmp_path, monkeypatch)
    accepted = copy.deepcopy(row)
    assert sc.accepted_receipt("sleeper", accepted)
    for field, changed in [("task_attempt", 2), ("pause_generation", 999), ("source_ref", {"sha256": "other"})]:
        assert not sc.accepted_receipt("sleeper", {**accepted, field: changed})
    assert not sc.accepted_receipt("foreign", accepted)
    env.workers.PENDING.clear()
    env.workers.RUNNING["sleeper"] = {"task": env.task, "worker_id": 0, "attempt": 1}
    bp.set_budget_pause(tmp_path, "sleeper", {**row, "state": "pausing",
                        "external_custody": {**row["external_custody"], "state": "requested"}})
    with pytest.raises(ValueError, match="no exact body acceptance"):
        install_exact_budget_pause(_supervisor_ctx(tmp_path, env.workers, env.q, [], []), "sleeper",
                                   bp.exact_pause_marker(row)["checkpoint"])
    assert "sleeper" in env.workers.RUNNING and not env.workers.PENDING


def test_open_custody_keeps_the_tree_lane_whatever_its_runs_may_write(tmp_path, monkeypatch):
    """No writer/reader split: an accepted readonly run is open custody, so the sleeping root keeps its lane."""
    from ouroboros.project_lease import candidate_is_leasable, lane_holders
    env = _setup(tmp_path, monkeypatch, access="readonly")
    row = _park(env, tmp_path, monkeypatch)
    assert row["external_custody"]["state"] == "accepted" and row["external_custody"]["retains_project_lane"]
    folder = env.task["workspace_root"]
    foreign = {"id": "foreign", "project_id": "project", "workspace_root": folder, "workspace_mode": "external"}
    holders = lane_holders(env.workers.RUNNING.values(), env.workers.PENDING)
    assert holders == {("folder", folder): {"sleeper"}} and not candidate_is_leasable(foreign, holders)
    env.workers.PENDING[0]["_budget_pause"].pop("external_custody")  # no open custody, no live member: released
    holders = lane_holders(env.workers.RUNNING.values(), env.workers.PENDING)
    assert holders == {} and candidate_is_leasable(foreign, holders)


@pytest.mark.parametrize("first", ["its custody", "its writer"])
def test_a_projects_cold_custody_and_its_delegated_writer_each_keep_the_folder(tmp_path, monkeypatch, first):
    """#6932: a Project's sleeper keeps its folder by its accepted custody, and a run of its own that writes there keeps
    it by itself: another room's work waits until both ended, whichever ends first."""
    from ouroboros import delegate_custody as custody
    from ouroboros.task_results import write_task_result
    from supervisor import dispatch_choice

    env = _setup(tmp_path, monkeypatch)
    folder = env.task["workspace_root"]
    _own_session(env, tmp_path, "run-two", resource_ref={"workspace_kind": "git", "strategy": "in_place"},
                 target_root=folder, execution_root=folder)
    assert _park(env, tmp_path, monkeypatch)["external_custody"]["retains_project_lane"]
    [sleeper] = env.workers.PENDING
    write_task_result(tmp_path, "foreign", "scheduled", chat_id=0, project_id="other", root_task_id="foreign")
    foreign = {"id": "foreign", "type": "task", "chat_id": 0, "root_task_id": "foreign", "_attempt": 1,
               "project_id": "other", "workspace_root": folder, "workspace_mode": "external",
               "budget_drive_root": str(tmp_path), "admitted_dispatch": "none"}
    env.workers.PENDING.append(foreign)
    ends = {"its custody": lambda: sleeper["_budget_pause"].pop("external_custody"),
            "its writer": lambda: custody.emit(tmp_path, custody.SETTLED, {
                "run_id": "run-two", "task_id": "sleeper", "state": "succeeded"})}
    assert dispatch_choice.choose(env.q, 5.0, ()) == []
    assert ends.pop(first)()
    assert dispatch_choice.choose(env.q, 5.0, ()) == []
    assert ends.popitem()[1]()
    assert dispatch_choice.choose(env.q, 5.0, ()) == [foreign]


def test_accepted_owner_projection_is_passive_and_does_not_protect_all_pending(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, sleep_custody as sc
    env = _setup(tmp_path, monkeypatch)
    _park(env, tmp_path, monkeypatch)
    env.workers.PENDING.append({"id": "unrelated", "_budget_pause": {"reason": "sleep"}})
    monkeypatch.setattr(bp, "budget_pause_row", lambda *_a: pytest.fail("passive census opened a document"))
    monkeypatch.setattr(sc, "_runtime", lambda *_a: pytest.fail("passive census touched runtime"))
    assert sc.accepted_owner_ids(env.q) == {"sleeper"}


def test_cold_rebind_reads_only_active_and_accepted_pending_carriers(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, sleep_custody as sc
    env = _setup(tmp_path, monkeypatch)
    _park(env, tmp_path, monkeypatch)
    env.workers.PENDING.extend({"id": f"queued-{i}"} for i in range(100))
    from ouroboros import store_hot_facts

    original, read = store_hot_facts.cold_custody_rows, []

    def exact(root, task_ids):
        read.append(sorted(task_ids))
        return original(root, task_ids)

    monkeypatch.setattr(store_hot_facts, "cold_custody_rows", exact)
    monkeypatch.setattr(bp, "budget_pause_row", lambda *_a: pytest.fail("one row, one read: the selection serves it"))
    assert sc.reconcile(env.q, runtime=env.runtime) == {"sleeper"}
    assert read == [["sleeper"]]


def test_body_acceptance_keeps_an_ended_members_late_local_writer_as_its_actual_hold(tmp_path, monkeypatch):
    from ouroboros import budget_pause as bp, sleep_custody as sc
    from ouroboros.task_results import write_task_result

    env = _setup(tmp_path, monkeypatch)
    pause = _park(env, tmp_path, monkeypatch)
    handoff = {"local": {"tool": "opaque"}}
    # A live child's handoff is its own actor's, and its queued row keeps the tree's lane: no hold here.
    write_task_result(tmp_path, "child", "scheduled", root_task_id="sleeper", launch_handoffs=handoff)
    assert sc.confirm_release(env.ctx, pause, pause, control=lambda _ctx: "") == pause
    # An ended child's open handoff has no queued row to keep that lane: it holds the release.
    write_task_result(tmp_path, "child", "failed", root_task_id="sleeper", launch_handoffs=handoff)
    with pytest.raises(bp.ColdSleepWritersUnsettled, match="local custody"):
        sc.confirm_release(env.ctx, pause, pause, control=lambda _ctx: "")
    assert sc.accepted_receipt("sleeper", bp.budget_pause_row(tmp_path, "sleeper"))
    write_task_result(tmp_path, "child", "failed", launch_handoffs={})
    assert sc.confirm_release(env.ctx, pause, pause, control=lambda _ctx: "") == pause
