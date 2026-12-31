"""A retained working run never defeats a later control on its sleeping author."""
import pytest

from tests.test_reply_preparation import world, body, _Supervisor, _observed, _chats, _intent  # noqa: F401



@pytest.mark.parametrize("control", ["owner_pause", "stop", "restart"])
def test_cold_retained_run_obeys_later_control(world, body, monkeypatch, control):  # noqa: F811
    from ouroboros import budget_pause as bp, model_sleep, sleep_custody as sc
    from ouroboros.cancel_intents import STOP_POLICY_IMMEDIATE
    from ouroboros.owner_pause import install_fence
    from supervisor.events_budget import install_exact_budget_pause
    from tests import test_cold_external_custody as cold
    from tests._budget_pause_exact_helpers import _supervisor_ctx

    env = cold._setup(world.root, monkeypatch)
    monkeypatch.setattr(sc, "_runtime", lambda _root: body.runtime)
    monkeypatch.setattr(world.workers, "get_event_q", lambda **_kw: _Supervisor(world))
    env.task.update(chat_id=6, metadata={"origin_message_ref": {
        "chat_id": 6, "client_message_id": "m-control", "ts": "2026-10-17T00:00:00+00:00"}})
    assert _observed(world, "run-one", run_state="running")
    model_sleep.request_sleep(env.ctx, model_sleep.selectors(env.ctx, runs=["run-one"]), "cold")

    def host_tick(_ctx):
        sc.reconcile(env.q, runtime=body.runtime)
        return ""

    monkeypatch.setattr(bp, "_hold_control_reason", host_tick)
    with pytest.raises(bp.BudgetPauseRequested) as raised:
        bp.enter_cold_sleep(env.limit)
    pause = raised.value.pause
    install_exact_budget_pause(_supervisor_ctx(world.root, env.workers, env.q, [], []), "sleeper",
                               bp.exact_pause_marker(pause)["checkpoint"], evt=bp.pause_event(env.task, pause))
    bp.end_dispatch_fence("sleeper")
    [parked] = env.workers.PENDING
    assert sc.carrier_receipt(parked)["runs"] == [["run-one", "invoke-one"]]
    assert _chats(world) == [6]
    if control == "owner_pause":
        install_fence(world.root, "sleeper", request_id="pause-retained-run")
    elif control == "stop":
        _intent(world, "sleeper", policy=STOP_POLICY_IMMEDIATE)
    else:
        # The existing restart carrier; no process restart is simulated here.
        parked["_budget_pause_hold"] = {"reason": "owner_restart_hold"}
    assert _chats(world) == [], "a retained sleep receipt cannot outrank the later control"


def test_retry_uses_logical_root_stop_without_hiding_graceful_summary(world):  # noqa: F811
    from ouroboros.cancel_intents import STOP_POLICY_FINALIZE
    from ouroboros.gateway.tasks import _record_stop
    from ouroboros.task_results import write_task_result
    from tests.test_reply_preparation import _pooled

    old = "logical-root"
    write_task_result(world.root, old, "failed", chat_id=6, root_task_id=old,
                      superseded_by="retry-root", retry_task_id="retry-root", delegation_role="root")
    meta = _pooled(world, "retry-root", chat_id=6)
    lineage = {"root_task_id": old, "original_task_id": old, "timeout_retry_from": old,
               "supersedes_task_id": old, "delegation_role": "root"}
    meta["task"].update(lineage)
    write_task_result(world.root, "retry-root", "running", chat_id=6, **lineage)
    assert _chats(world) == [6]
    _intent(world, old, policy=STOP_POLICY_FINALIZE, scope="cascade")
    assert _chats(world) == [6], "the summary is still being prepared"
    intent = _record_stop("retry-root", cascade=True, stop_action_id="stop-retry")
    assert intent and intent["task_id"] == old, "Stop is retained against the logical root"
    assert _chats(world) == [], "the retry must see its logical root's immediate Stop"


def test_reply_refresh_does_not_load_the_optional_project_question_registry(world, monkeypatch):  # noqa: F811
    from tests.test_reply_preparation import _pooled

    def unwanted_read(*_args, **_kwargs):
        reads.append(True)
        return []

    reads = []
    monkeypatch.setattr("ouroboros.projects_registry.list_reserved_projects", unwanted_read)
    _pooled(world, "one-main-reply", chat_id=1)
    assert _chats(world) == [1]  # first routing read populates the existing project-thread cache
    reads.clear()
    for _ in range(3):
        assert _chats(world) == [1]
    assert reads == [], "typing needs live waits, not the full project/question directory"


def test_display_wait_marks_do_not_spare_idle_without_an_actual_work_lease():
    from supervisor.cognitive_operations import _active_operation_progressing

    leases = {"wait": {"kind": "in_slot_wait", "until_ts": 20},
              "expired": {"kind": "review", "until_ts": 5}}
    meta = {"active_operation_leases": leases}
    assert _active_operation_progressing(meta, 10) is False
    assert "wait" in leases and "expired" not in leases
    leases["tool"] = {"kind": "tool", "until_ts": 20}
    assert _active_operation_progressing(meta, 10) is True
    assert _active_operation_progressing(meta, 21) is False
    assert "active_operation_leases" not in meta


def test_cascade_stop_of_a_waited_helper_fences_its_whole_subtree(world):  # noqa: F811
    import time
    from types import SimpleNamespace
    from ouroboros.gateway.tasks import _record_stop
    from ouroboros.model_sleep import declare_in_slot_wait
    from tests.test_reply_preparation import _pooled

    _pooled(world, "waiting-root", chat_id=3)
    _pooled(world, "working-child", chat_id=3, parent="waiting-root")
    grandchild = _pooled(world, "working-grandchild", chat_id=3, parent="working-child")
    grandchild["task"]["root_task_id"] = "waiting-root"
    ctx = SimpleNamespace(task_id="waiting-root", task_attempt=1, event_queue=_Supervisor(world),
                          current_chat_id=3)
    declare_in_slot_wait(ctx, "tasks:children", time.time() + 60)
    assert _chats(world) == [3]
    assert _record_stop("working-child", cascade=True, stop_action_id="stop-child")
    assert _chats(world) == [], "a subtree Stop fences the helper before its RUNNING row disappears"


def test_a_pass_over_many_awaited_roots_reads_the_stores_as_often_as_over_one(world, monkeypatch):  # noqa: F811
    """The dots are renewed every few seconds while a reply is awaited: the fences, the answer facts and the rooms of
    every root and helper come from one batch each, a retry's logical root (its Pause is that root's) included."""
    from ouroboros import store_bindings, store_hot_facts
    from ouroboros.task_results import write_task_result
    from tests.test_reply_preparation import _pooled

    reads = []
    for module, name in ((store_hot_facts, "_read_rows"), (store_bindings, "_current")):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, real=real, name=name: (reads.append(name), real(*a))[1])

    def one_pass():
        _chats(world)  # the first pass reads each new body once
        reads.clear()
        return _chats(world), sorted(reads)

    _pooled(world, "root-0", chat_id=10)
    chats, alone = one_pass()
    assert chats == [10]
    for n in (1, 2, 3):
        _pooled(world, f"root-{n}", chat_id=10 + n)["owner_wait"] = {
            "wait_id": "w", "state": "waiting", "task_attempt": 1, "reason": "owner", "source_ref": {"x": 1}}
        _pooled(world, f"kid-{n}", chat_id=10 + n, parent=f"root-{n}")
    write_task_result(world.root, "first-try", "failed", chat_id=20, root_task_id="first-try",
                      superseded_by="retry", retry_task_id="retry", delegation_role="root")
    lineage = {"root_task_id": "first-try", "original_task_id": "first-try", "timeout_retry_from": "first-try",
               "supersedes_task_id": "first-try", "delegation_role": "root"}
    _pooled(world, "retry", chat_id=20)["task"].update(lineage)
    write_task_result(world.root, "retry", "running", chat_id=20, **lineage)
    assert one_pass() == ([10, 11, 12, 13, 20], alone)


def test_a_batch_the_store_refused_is_read_by_each_root_itself(world, monkeypatch):  # noqa: F811
    """One busy read must not end every chat's dots: a connector's first look that finds none waits for the next event."""
    from ouroboros import store_hot_facts
    from ouroboros.gateway import reply_preparation as preparation
    from ouroboros.store import StoreBusy
    from tests.test_reply_preparation import _pooled

    for n in (1, 2):
        _pooled(world, f"root-{n}", chat_id=10 + n)
    assert _chats(world) == [11, 12]
    stopped, real, refused = preparation._stopped, store_hot_facts._read_rows, []

    def after_the_census(root):
        def once(txn, ids):
            if not refused:
                refused.append(sorted(ids))
                raise StoreBusy("one busy read")
            return real(txn, ids)
        monkeypatch.setattr(store_hot_facts, "_read_rows", once)
        return stopped(root)

    monkeypatch.setattr(preparation, "_stopped", after_the_census)
    assert _chats(world) == [11, 12] and refused == [["root-1", "root-2"]]


def test_a_pause_pressed_after_the_census_still_ends_the_dots_of_that_pass(world, monkeypatch):  # noqa: F811
    """The batch is its own read after the census, never the census's: an accepted press is seen as early as before."""
    from ouroboros.gateway import state as census
    from ouroboros.owner_pause import install_fence
    from tests.test_reply_preparation import _pooled

    _pooled(world, "root-p", chat_id=3)
    assert _chats(world) == [3]
    real = census._chat_activities_snapshot_safe

    def then_pressed(*args, **kwargs):
        rows = real(*args, **kwargs)
        install_fence(world.root, "root-p", request_id="press")
        return rows

    monkeypatch.setattr(census, "_chat_activities_snapshot_safe", then_pressed)
    assert _chats(world) == []
