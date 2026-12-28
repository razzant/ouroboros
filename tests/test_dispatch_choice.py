"""The dispatcher pays only for free capacity and for what changed (pool-capacity D9, WP7), counted on the real pass.

Counts, never a clock, on the real ``assign_tasks`` with real worker slots (``tests/test_owner_wait_pool.pool``: the
pool's own ``Worker`` rows with live process doubles) over a real store: store transactions are counted at the store's
one connection door (``store.connection``) with whether the queue lock was owned and whether the chooser opened it;
memory-gate calls are spied at the shared predicate, the chooser's walks at ``_collect``. Every guard is shown both ways
in its test.
"""

from __future__ import annotations

import contextlib
import copy
import pathlib
import re
import traceback
from unittest.mock import Mock

import pytest

from supervisor import dispatch_choice, queue, workers
from tests.test_owner_wait_pool import pool as pool  # noqa: F401 -- fixture
from tests.test_workspace_preparation import env as env  # noqa: F401 -- fixture

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def assigning(pool, monkeypatch):  # noqa: F811 -- the imported fixture is this one's input
    from supervisor import evolution_lifecycle, state

    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    return pool


@pytest.fixture
def memory_gate(monkeypatch):
    from supervisor import worker_assignment

    gate = Mock(wraps=worker_assignment._candidate_ineligible)
    monkeypatch.setattr(worker_assignment, "_candidate_ineligible", gate)
    return gate


def task(tid, **fields):
    return {"id": tid, "type": "task", "chat_id": 0, "text": "work", **fields}


def store_transactions(monkeypatch):
    """Every store transaction from here on: whether Q was owned, and whether the chooser opened it."""
    from ouroboros import store

    seen, real = [], store.connection

    @contextlib.contextmanager
    def connection(*args, **kwargs):
        files = [frame.filename for frame in traceback.extract_stack()]
        row = {"under_q": queue._queue_lock._is_owned(),
               "chooser": any(pathlib.PurePath(name).parts[-2:] == ("supervisor", "dispatch_choice.py") for name in files)}
        if any(pathlib.PurePath(name).parts[-2:] == ("ouroboros", "store_bindings.py") for name in files):
            row["bindings"] = True  # the task bindings' revision read (store_bindings), apart from the chooser's reads
        seen.append(row)
        with real(*args, **kwargs) as conn:
            yield conn

    monkeypatch.setattr(store, "connection", connection)
    return seen


def held_prefix(count):
    """Rows the memory gates hold, of three kinds: an owner's hold, a saved pause, and children of one root
    carrying a selection while the root's child limit is reached (their C2 inputs never need a read)."""
    rows = []
    for index in range(count):
        kind = index % 3
        if kind == 0:
            rows.append(task(f"held-{index}", _owner_hold={"reason": "owner"}))
        elif kind == 1:
            rows.append(task(f"paused-{index}", _budget_pause={"reason": "owner", "exact_continuation": True,
                                                               "status": "paused_before_dispatch"}))
        else:
            rows.append(task(f"child-{index}", delegation_role="subagent", root_task_id="owner",
                             parent_task_id="owner", depth=1,
                             _resume_selection={"selected_by": "owner", "grant_id": "grant-1"}))
    return rows


def test_a_full_pool_chooses_nothing_and_reads_nothing_until_a_slot_frees(assigning, monkeypatch, memory_gate):
    """Full pool: no pass, no row looked at, no store transaction by the chooser and none under Q. The tick's
    cancel hygiene keeps its one statuses() SELECT (the disclosed residual), read before Q. Then one slot frees:
    the next tick passes once and launches the first row every gate admits."""
    from ouroboros import config

    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 0)  # every carrier child is held
    workers.PENDING.extend([*held_prefix(30), task("runnable")])
    collect = Mock(wraps=dispatch_choice._collect)
    monkeypatch.setattr(dispatch_choice, "_collect", collect)
    seen = store_transactions(monkeypatch)
    for _tick in range(3):
        workers.assign_tasks()
    assert collect.call_count == memory_gate.call_count == 0  # no walk, no row looked at
    assert [row for row in seen if row["chooser"] or row["under_q"]] == []
    assert len(seen) == 3, seen  # one hygiene statuses() SELECT a tick, outside Q
    assert "runnable" not in workers.RUNNING
    workers.RUNNING.clear()  # the other direction: the parent's slot frees
    assigning.original.busy_task_id = None
    workers.assign_tasks()
    assert collect.call_count >= 1
    assert memory_gate.call_count == 32  # 31 rows walked, then the chosen row revalidated
    assert workers.RUNNING["runnable"]["worker_id"] == 0


@pytest.mark.parametrize("prefix", [100, 1000, 10000])
def test_one_free_slot_walks_a_held_prefix_in_memory_and_reads_only_the_row_it_takes(
        assigning, monkeypatch, prefix, memory_gate):
    """k = 1 behind a long held prefix: each pass costs one memory look per row. The held
    children carrying a selection have C2 decided once, at first sight, with one lineage read for their one root and
    one read-ahead; while that root is unchanged no pass reads for them again. Choosing the eligible row behind them
    costs one read-ahead, the same at every prefix length, and nothing opens the store under Q."""
    from ouroboros import config

    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 0)  # every carrier child is held
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None  # one idle worker, MAX_WORKERS 1: no growth, k = 1
    workers.PENDING.extend(held_prefix(prefix))
    seen = store_transactions(monkeypatch)
    workers.assign_tasks()  # first sight: C2 of the carriers, read once for their one root
    cold = [row for row in seen if row["chooser"] and not row.get("bindings")]
    assert len(cold) == 2 and not any(row["under_q"] for row in seen), seen  # the root's lineage and one read-ahead
    # Each pass with capacity reads the task bindings once (they live in the current store; the walk's placement
    # reads under Q are served from it): one revision read before Q, never a row, never under Q, whatever the prefix.
    once = [{"under_q": False, "chooser": True, "bindings": True}]
    assert [row for row in seen if row.get("bindings")] == once, seen
    assert len(dispatch_choice._ADMITTED) == prefix // 3, "each carrier's admission is kept by its identity"
    del seen[:]
    memory_gate.reset_mock()
    workers.assign_tasks()  # unchanged: the prefix walked once in memory, nothing read for it but the pass's bindings
    assert memory_gate.call_count == prefix
    assert [row for row in seen if (row["chooser"] or row["under_q"]) and not row.get("bindings")] == []
    assert [row for row in seen if row.get("bindings")] == once
    memory_gate.reset_mock()
    workers.PENDING.append(task("eligible"))
    del seen[:]
    chosen = dispatch_choice.choose(queue, 100)
    assert [row["id"] for row in chosen] == ["eligible"]
    assert memory_gate.call_count == prefix + 2  # one look per row and the chosen row's revalidation
    assert [row for row in seen if row["chooser"] and not row.get("bindings")] == [{"under_q": False, "chooser": True}]
    assert [row for row in seen if row.get("bindings")] == once  # the choice's one bindings read, before Q
    assert not any(row["under_q"] for row in seen)
    print(f"DISPATCH_PREFIX {{'prefix': {prefix}, 'rows_examined_per_pass': {prefix + 1}, "
          f"'first_sight_store_transactions': {len(cold)}, 'unchanged_pass_store_transactions': 0, "
          f"'choice_store_transactions': 1}}")
    workers.assign_tasks()  # the real pass takes it on the idle worker
    assert workers.RUNNING["eligible"]["worker_id"] == 0


def test_one_ancestry_index_per_queue_lock_hold_spares_unrelated_children(assigning, monkeypatch):
    from supervisor import task_lifecycle

    def child(tid, parent):
        return task(tid, root_task_id="owner", delegation_role="subagent", parent_task_id=parent)

    monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {"stopped": "then"})
    lookup = Mock(wraps=task_lifecycle._queue_module)
    monkeypatch.setattr(task_lifecycle, "_queue_module", lookup)
    workers.RUNNING["middle"] = {"task": child("middle", "stopped")}
    workers.PENDING.extend(child(f"held-{i}", "middle") for i in range(80))
    # Revalidate several children so rebuilding the index per row would fail in either pass.
    free = [child(f"next-{i}", "owner") for i in range(8)]
    workers.PENDING.extend(free)
    assert dispatch_choice.choose(queue, 100, limit=len(free)) == free
    assert lookup.call_count <= 2, "the walk and its revalidation each see their own live ancestry"
    workers.RUNNING["middle"] = {"task": child("middle", "owner")}
    assert dispatch_choice.choose(queue, 100) == [workers.PENDING[0]]


@pytest.mark.parametrize("conversation", [False, True])
def test_store_refusals_cannot_hide_the_first_eligible_row_on_either_lane(assigning, monkeypatch, conversation):
    from ouroboros import owner_pause
    from ouroboros.task_results import write_task_result
    from tests.conversation_carrier_support import install_lane_spare

    slot = install_lane_spare(workers) if conversation else assigning.original
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    fields = ({"metadata": {"origin_suppressed": True},
               "_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "worker"}}
              if conversation else {})
    held = [task(f"paused-{i}", **fields) for i in range(5)]
    for row in held:
        write_task_result(assigning.root, row["id"], "scheduled")
        owner_pause.install_fence(assigning.root, row["id"], request_id="before-assignment")
    first = task("first", **fields)
    workers.PENDING.extend([*held, first, task("second", **fields)])
    screens = []
    real = dispatch_choice._own_refusal

    def counted(queue, row, held):
        assert not queue._queue_lock._is_owned()
        screens.append(row["id"])
        return real(queue, row, held)

    monkeypatch.setattr(dispatch_choice, "_own_refusal", counted)
    workers.assign_tasks()
    assert slot.busy_task_id == "first"
    assert [row["id"] for row in workers.PENDING] == [*(row["id"] for row in held), "second"]
    assert screens[:len(held)] == [row["id"] for row in held] and len(set(screens)) == len(screens)


def test_first_returned_turn_takes_the_spare_before_the_tail_is_screened(assigning, monkeypatch):
    from supervisor import conversation_lane
    from tests.conversation_carrier_support import install_lane_spare

    slot = install_lane_spare(workers)
    workers.PENDING.extend(task(f"turn-{i}", metadata={"origin_suppressed": True},
                                _execution_owner={"kind": "direct", "lane": "conversation", "executor": "worker"})
                           for i in range(20))
    checked, waiting = [], []

    def check(queue, row, held):
        checked.append((row["id"], slot.busy_task_id))
        return ""

    monkeypatch.setattr(dispatch_choice, "_own_refusal", check)
    monkeypatch.setattr(conversation_lane, "note_returns_waiting", waiting.append)
    workers.assign_tasks()
    assert checked == [("turn-0", None)] + [(f"turn-{i}", "turn-0") for i in range(1, 20)]
    assert waiting == [19]


def test_a_refused_claim_leaves_the_next_writer_its_turn_and_the_same_slot(assigning, monkeypatch):
    from types import SimpleNamespace

    from supervisor import worker_assignment
    from tests.worker_pool_support import affirm_ready

    shared = {"workspace_root": str(assigning.root), "workspace_mode": "external"}
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    workers.WORKERS[1] = affirm_ready(SimpleNamespace(wid=1, busy_task_id=None, in_q=Mock()))
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "2")
    workers.PENDING.extend([task("refused", **shared), task("next", **shared), task("another")])
    claim = worker_assignment._claim_worker_launch

    def refuse_first(queue, row, worker, **options):
        return False if row["id"] == "refused" else claim(queue, row, worker, **options)

    monkeypatch.setattr(worker_assignment, "_claim_worker_launch", refuse_first)
    workers.assign_tasks()
    assert [workers.WORKERS[i].busy_task_id for i in range(2)] == ["next", "another"]
    assert [row["id"] for row in workers.PENDING] == ["refused"]


@pytest.mark.parametrize("gate", ["screen", "claim", "launch_lock"])
@pytest.mark.parametrize("resource", ["folder", "child"])
@pytest.mark.parametrize("grow", [False, True])
def test_contention_preserves_only_the_first_writers_place(assigning, monkeypatch, gate, resource, grow):
    """One idle slot. With growth the contenders meet in one batch, without it in successive batches."""
    from types import SimpleNamespace

    from ouroboros import config, owner_pause, store
    from supervisor import worker_assignment
    from tests.worker_pool_support import affirm_ready

    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "6" if grow else "2")
    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 1)
    idle = workers.WORKERS[1] = affirm_ready(SimpleNamespace(wid=1, busy_task_id=None, in_q=Mock()))
    fields = (dict(workspace_root=str(assigning.root), workspace_mode="external") if resource == "folder"
              else dict(root_task_id="owner", parent_task_id="owner", delegation_role="subagent", depth=1))
    workers.PENDING.extend([task("first", **fields), task("second", **fields), task("free"), task("other")])
    module, name = ((dispatch_choice, "_own_refusal") if gate == "screen"
                    else (worker_assignment, "_launch_attempt"))
    check = getattr(module, name)

    def busy(queue, row, *args, **kwargs):
        if row["id"] == "first":
            if gate == "launch_lock":
                raise owner_pause.LaunchBusy("contention")
            raise store.StoreBusy("held", reason="contention")
        return check(queue, row, *args, **kwargs)

    with monkeypatch.context() as held:
        held.setattr(module, name, busy)
        workers.assign_tasks()
    assert idle.busy_task_id == "free"
    assert [row["id"] for row in workers.PENDING] == ["first", "second", "other"]
    assert len(assigning.created) == (2 if grow else 0), "first and other alone need workers"
    assert dispatch_choice.choose(queue, 100, limit=3) == [workers.PENDING[0], workers.PENDING[-1]]


def test_many_deferred_writers_need_one_worker_for_the_folder(assigning, monkeypatch):
    from ouroboros import store

    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "10")
    workers.PENDING.extend(task(f"busy-{i}", workspace_root=str(assigning.root), workspace_mode="external")
                           for i in range(10))
    workers.PENDING.append(task("free"))
    check = dispatch_choice._own_refusal

    def busy(queue, row, held):
        if row["id"] != "free":
            raise store.StoreBusy("held", reason="contention")
        return check(queue, row, held)

    monkeypatch.setattr(dispatch_choice, "_own_refusal", busy)
    workers.assign_tasks()
    assert len(assigning.created) == 2, "the deferred writer and the independent task"


class CountingPending(list):
    visits = 0

    def __iter__(self):
        for item in super().__iter__():
            if queue._queue_lock._is_owned():
                self.visits += 1
            yield item


@pytest.mark.parametrize("conversation", [False, True])
def test_rejected_prefix_does_not_restart_the_queue_walk_per_screen(assigning, monkeypatch, conversation):
    from tests.conversation_carrier_support import install_lane_spare

    slot = install_lane_spare(workers) if conversation else assigning.original
    if not conversation:
        workers.RUNNING.clear()
        slot.busy_task_id = None
    fields = ({"metadata": {"origin_suppressed": True},
               "_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "worker"}}
              if conversation else {})
    prefix = 512
    pending = CountingPending([task(f"held-{i}", **fields) for i in range(prefix)] + [task("free", **fields)])
    for module in (workers, queue):
        monkeypatch.setattr(module, "PENDING", pending)
    monkeypatch.setattr(dispatch_choice, "_own_refusal",
                        lambda queue, row, held: "" if row["id"] == "free" else "schedule_control")
    workers.assign_tasks()
    print(f"QUEUE_VISITS conversation={conversation} refused={prefix} under_q={pending.visits}")
    assert slot.busy_task_id == "free" and pending.visits < 80 * prefix


@pytest.mark.parametrize("prefix, paired, preview", [
    pytest.param(128, False, False, id="128"), pytest.param(512, False, False, id="512"),
    pytest.param(512, True, False, id="paired"), pytest.param(512, True, True, id="paired-preview"),
    pytest.param(128, "reader", False, id="read-only-helpers"),
])
def test_busy_schedule_table_does_not_rebuild_lanes_per_deferred_root(assigning, monkeypatch, prefix, paired, preview):
    """A later writer passes screening but cannot take the deferred root's folder or delay the helper."""
    from types import SimpleNamespace

    from ouroboros import project_lease
    from supervisor import queue_schedules
    from tests.worker_pool_support import affirm_ready

    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "2")
    idle = workers.WORKERS[1] = affirm_ready(SimpleNamespace(wid=1, busy_task_id=None, in_q=Mock()))
    busy = Mock(side_effect=queue_schedules.ScheduleLockTimeout("held", reason="contention"))
    monkeypatch.setattr(queue_schedules, "schedule_table_transaction", busy)
    waiting = []
    for i in range(prefix):
        folder = dict(workspace_mode="external", workspace_root=str(assigning.root / f"folder-{i}"))
        waiting.append(task(f"root-{i}", metadata={"schedule_id": f"s-{i}"}, **folder))
        if paired == "reader":
            waiting.append(task(f"reader-{i}", metadata={"schedule_id": f"r-{i}"}, delegation_role="subagent",
                                parent_task_id="owner", root_task_id="owner", depth=1, tool_profile="local_readonly_subagent"))
        elif paired:
            waiting.append(task(f"writer-{i}", **folder))
    child = task("helper", delegation_role="subagent", root_task_id="owner", parent_task_id="owner", depth=1)
    pending = CountingPending([*waiting, child])
    for module in (workers, queue):
        monkeypatch.setattr(module, "PENDING", pending)
    builds, lane_holders = [], project_lease.lane_holders

    def counted(running, pending, **kwargs):
        if queue._queue_lock._is_owned():
            builds.append(len(running))
        return lane_holders(running, pending, **kwargs)

    monkeypatch.setattr(project_lease, "lane_holders", counted)
    if preview:
        assert dispatch_choice.choose(queue, 100) == [child]
        assert pending == [*waiting, child] and idle.busy_task_id is None
    else:
        workers.assign_tasks()
        assert pending == waiting and idle.busy_task_id == "helper"
    print(f"DEFERRED_ROOTS prefix={prefix} paired={paired} preview={preview} "
          f"builds={len(builds)} running={sum(builds)} pending={pending.visits}")
    assert busy.call_count == 1
    assert pending.visits < 10 * prefix.bit_length() * (len(waiting) + 1) and sum(builds) < 8 * prefix


def test_child_limit_does_not_scan_unrelated_deferred_roots(assigning, monkeypatch):
    from ouroboros import config
    from supervisor import pool_admission, queue_schedules

    count = 255
    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 1)
    monkeypatch.setattr(queue_schedules, "schedule_table_transaction",
                        Mock(side_effect=queue_schedules.ScheduleLockTimeout("held", reason="contention")))
    workers.PENDING.extend(task(f"root-{i}", metadata={"schedule_id": f"s-{i}"}) for i in range(count))
    children = [task(f"child-{i}", delegation_role="subagent", root_task_id="owner", parent_task_id="owner", depth=1)
                for i in range(count)]
    workers.PENDING.extend(children)
    visits, acting = [], pool_admission.acting_children

    def counted(root, running):
        visits.append(len(running))
        return acting(root, running)

    monkeypatch.setattr(pool_admission, "acting_children", counted)
    assert dispatch_choice.choose(queue, 100, limit=count) == children[:1]
    assert sum(visits) <= 2 * count, "the child limit only needs the helpers of the same root"


@pytest.mark.parametrize("lock", ["table", "origin"])
def test_schedule_contention_keeps_both_places_without_claiming_a_worker(assigning, monkeypatch, lock):
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import config, owner_pause
    from supervisor import queue_schedules

    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 1)
    group = dict(billing_group_limit_source="owner", billing_group_limit_revision=1, billing_group_limit_usd=10)
    relation = dict(kind="related", billing_group=group)
    origin = dict(task_id="owner", root_task_id="owner")
    records = [dict(id=name, source="task_followup", followup_relation=relation, followup_origin=origin)
               for name in ("folder", "child")]
    queue_schedules._write_scheduled_tasks({"tasks": records}, assigning.root)
    fields = [dict(workspace_root=str(assigning.root), workspace_mode="external"),
              dict(root_task_id="owner", parent_task_id="owner", delegation_role="subagent", depth=1)]
    first = [task(r["id"], metadata=dict(schedule_id=r["id"], followup_relation=relation, billing_group=group), **f)
             for r, f in zip(records, fields)]
    free = task("free")
    workers.PENDING.extend([*first, task("later-writer", **fields[0]), task("later-child", **fields[1]), free])
    guard = (queue_schedules.schedule_table_transaction(assigning.root) if lock == "table"
             else owner_pause.launch_lock(assigning.root, "owner"))
    with ThreadPoolExecutor(1) as executor, guard:
        result = executor.submit(dispatch_choice.choose, queue, 100, limit=3).result(timeout=5)
    assert result == [free], [r["id"] for r in result]
    assert dispatch_choice.choose(queue, 100, limit=3) == [*first, free]


def test_refused_followups_share_one_off_lock_schedule_read(assigning, monkeypatch):
    from supervisor import queue_schedules

    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    schedules = [{"id": f"s-{i}", "source": "owner"} for i in range(80)]
    queue_schedules._write_scheduled_tasks({"tasks": schedules}, assigning.root)
    workers.PENDING.extend(task(s["id"], metadata={"schedule_id": s["id"], "followup_relation": {"kind": "related"}})
                           for s in schedules)  # binding differs from the table
    workers.PENDING.append(task("free"))
    load, reads = queue_schedules.load_schedule_store, []

    def observe(root):
        reads.append(queue._queue_lock._is_owned())
        return load(root)

    monkeypatch.setattr(queue_schedules, "load_schedule_store", observe)
    workers.assign_tasks()
    print(f"SCHEDULE_READS refused={len(schedules)} reads={len(reads)} under_q={sum(reads)}")
    assert assigning.original.busy_task_id == "free" and reads == [False]


@pytest.mark.parametrize("change", ["before", "after_screen", "failed_audit"])
def test_schedule_holds_are_rechecked_and_audited_before_launch(assigning, monkeypatch, change):
    from supervisor import queue_schedules

    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    workers.PENDING.extend([task("scheduled", metadata={"schedule_id": "one"}), task("free")])
    initial = {"id": "one", "source": "owner"}
    held = {"id": "one", "source": "task_followup", "followup_relation": {"kind": "unknown"}}
    queue_schedules._write_scheduled_tasks({"tasks": [initial if change == "after_screen" else held]}, assigning.root)
    audit, screen, phases = queue_schedules._audit_schedule_mutation, dispatch_choice._screen, []

    def observe(**kwargs):
        phases.append((kwargs["phase"], queue._queue_lock._is_owned()))
        return change != "failed_audit" and audit(**kwargs)

    def edit_after_preview(*args, **kwargs):
        result = screen(*args, **kwargs)
        if change == "after_screen" and not phases:
            assert not result["refused"] and not queue._queue_lock._is_owned()
            queue_schedules._write_scheduled_tasks({"tasks": [held]}, assigning.root)
        return result

    monkeypatch.setattr(queue_schedules, "_audit_schedule_mutation", observe)
    monkeypatch.setattr(dispatch_choice, "_screen", edit_after_preview)
    workers.assign_tasks()
    assert assigning.original.busy_task_id == "free" and workers.PENDING[0]["id"] == "scheduled"
    assert phases == [(phase, change == "after_screen") for phase in (
        ["intent"] if change == "failed_audit" else ["intent", "outcome"])]
    [saved] = queue_schedules.load_schedule_store(assigning.root)["tasks"]
    assert bool(saved.get("followup_hold")) == (change != "failed_audit")


@pytest.mark.parametrize("held", [1, 3, 80])
def test_store_refusals_spend_no_slot_and_lookahead_is_not_demand(assigning, monkeypatch, held):
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None  # one place under the cap
    prefix = [task(f"held-{i}") for i in range(held)]
    tail = [task(f"later-{i}") for i in range(64)]
    workers.PENDING.extend([*prefix, task("first"), *tail])
    checked = []

    def check(queue, row, _held):
        checked.append(row["id"])
        return "schedule_control" if row["id"].startswith("held-") else ""

    monkeypatch.setattr(dispatch_choice, "_own_refusal", check)
    residual, reading = dispatch_choice.run_pass(queue, 100, ())
    with queue._queue_lock:
        assert residual() == 0 and reading is None
    assert assigning.original.busy_task_id == "first" and workers.PENDING == [*prefix, *tail]
    assert checked[:held] == [row["id"] for row in prefix] and len(set(checked)) == len(checked)
    assert len(checked) <= held + dispatch_choice._LOOKAHEAD, "serve the first opening before reading the tail"


@pytest.mark.parametrize("reason,selected", [
    pytest.param("contention", False, id="contention"),
    pytest.param("uninspectable", False, id="uninspectable"),
    pytest.param("contention", True, id="unread-selection"),
])
def test_a_busy_store_is_tried_once_and_only_its_rows_wait(assigning, monkeypatch, reason, selected):
    from ouroboros import store, store_hot_facts
    from supervisor import worker_assignment

    monkeypatch.setattr(worker_assignment, "_PAID_AT_LIMIT", {})
    monkeypatch.setattr("ouroboros.usage_admission.global_limit_refusals", lambda tasks, **_: dict.fromkeys(tasks, False))
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    busy = assigning.root / "another"
    rows = [task(f"busy-{i}", budget_drive_root=str(busy)) for i in range(256)]
    # The first batch reaches only busy-0. A writer in a later batch must still keep its turn.
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", "1")
    folder = dict(workspace_root=str(assigning.root), workspace_mode="external")
    rows[1].update(folder)
    if selected:
        monkeypatch.setattr(dispatch_choice, "_ADMITTED", {})
        rows[1]["_resume_selection"] = {"selected_by": "owner"}
    writer, free = task("writer", **folder), task("free")
    workers.PENDING.extend([*rows, writer, free])
    reads = []
    real = store_hot_facts.read_ahead

    def read(requests):
        assert not queue._queue_lock._is_owned()
        if names := {name for root, name in requests if root == busy}:
            reads.append(names)
        return {**real([(r, tid) for r, tid in requests if r != busy]),
                **{(str(r), tid): store.StoreBusy("busy", reason=reason) for r, tid in requests if r == busy}}

    with monkeypatch.context() as locked:
        locked.setattr(store_hot_facts, "read_ahead", read)
        workers.assign_tasks()
    assert reads == [{"busy-0"}]
    if selected:
        assert rows[1].get("_resume_selection") == {"selected_by": "owner"} and not dispatch_choice._ADMITTED
    if reason == "contention":
        assert assigning.original.busy_task_id == "free" and workers.PENDING == [*rows, writer]
        assert dispatch_choice.choose(queue, 100, limit=2) == rows[:2], "the first writer has priority on recovery"
    else:
        assert assigning.original.busy_task_id == "writer" and workers.PENDING == [*rows, free]
    assert dispatch_choice.choose(queue, 100) == [rows[0]], "the store is tried again on the next pass"


def test_a_failed_lineage_read_is_shared_by_the_roots_selections_only_this_batch(assigning, monkeypatch):
    from ouroboros import cancel_intents, config, store

    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 0)
    monkeypatch.setattr(dispatch_choice, "_ADMITTED", {})
    workers.PENDING.extend(held_prefix(120))
    failed = Mock(side_effect=store.StoreBusy("busy"))
    with monkeypatch.context() as locked:
        locked.setattr(cancel_intents, "_validated_single_cancel_target", failed)
        assert dispatch_choice.choose(queue, 100) == []
    assert failed.call_count == 1 and not dispatch_choice._ADMITTED
    assert dispatch_choice.choose(queue, 100) == [] and len(dispatch_choice._ADMITTED) == 40


def test_unreadable_lineage_does_not_recollect_eligible_children(assigning, monkeypatch, memory_gate):
    from ouroboros import cancel_intents, config, store

    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 1024)
    monkeypatch.setattr(cancel_intents, "_validated_single_cancel_target", Mock(side_effect=store.StoreBusy("busy")))
    children = held_prefix(1536)[2::3]
    free = task("free")
    workers.PENDING.extend([*children, free])
    assert dispatch_choice.choose(queue, 100) == [free]
    print(f"LINEAGE_VISITS rows={len(workers.PENDING)} gates={memory_gate.call_count}")
    assert memory_gate.call_count <= 2 * len(workers.PENDING), memory_gate.call_count


@pytest.mark.parametrize("stale", [False, True])
def test_late_busy_batch_cannot_replace_the_sleep_grant_read_for_repair(assigning, monkeypatch, stale):
    from ouroboros import store, store_hot_facts
    from ouroboros.task_results import write_task_result
    from supervisor import budget_resume

    grant = dict(grant_id="wake", authority="sleep_readiness", sleep_id="sleep", generation=1)
    sleeper = task("sleeper", _budget_pause_resume=dict(grant, pause_id="pause", grant_generation=1))
    pause = dict(state="resume_granted", reason="sleep", pause_id="pause", sleep_ready=True,
                 grant={**grant, "grant_id": "new" if stale else "wake"})
    write_task_result(assigning.root, "sleeper", "scheduled", budget_pause=pause)
    workers.PENDING.extend([*(task(f"held-{i}") for i in range(47)), sleeper])
    monkeypatch.setattr(dispatch_choice, "_own_refusal",
                        lambda q, row, held: "" if row is sleeper else "schedule_control")
    read, batches = store_hot_facts.read_ahead, []

    def late_busy(requests):
        batches.append({name for _, name in requests})
        if len(batches) == 2:
            return {(str(root), name): store.StoreBusy("busy") for root, name in requests}
        return read(requests)

    revoke = Mock()
    monkeypatch.setattr(dispatch_choice, "_ADMITTED", {})
    monkeypatch.setattr(budget_resume, "revoke_exact_budget_resume", revoke)
    monkeypatch.setattr(store_hot_facts, "read_ahead", late_busy)
    assert dispatch_choice.choose(queue, 100) == []
    assert batches == [{"sleeper"}, {"sleeper"}]
    assert revoke.call_count == int(stale)
    assert ("sleeper" in dispatch_choice._ADMITTED) == (not stale)
    if not stale:
        assert dispatch_choice.choose(queue, 100) == [sleeper]


@pytest.mark.parametrize("prefix,opening", [(46, None), (47, None), (46, "ready"), (47, "contended")])
def test_unreadable_actor_does_not_reserve_a_child_place_across_batches(assigning, monkeypatch, prefix, opening):
    from ouroboros import cancel_intents, config, store, store_hot_facts
    from supervisor import worker_assignment

    monkeypatch.setattr(worker_assignment, "_PAID_AT_LIMIT", {"blocked": False})  # funded on another drive
    monkeypatch.setattr(config, "get_max_active_subagents_per_root", lambda: 1)
    monkeypatch.setattr(cancel_intents, "_validated_single_cancel_target", lambda drive, root: "owner")
    actor, busy = assigning.root / "actor", assigning.root / "busy"
    assigning.meta["task"]["budget_drive_root"] = str(actor)
    fields = dict(delegation_role="subagent", root_task_id="owner", parent_task_id="owner", depth=1)
    selection = {"selected_by": "owner"}
    blocked = task("blocked", budget_drive_root=str(busy), _resume_selection=selection, **fields)
    free = task("free", **fields)
    ahead = [task(f"held-{i}") for i in range(prefix)]
    expected = [free]
    if opening == "ready":  # A real opening cuts the window before the two siblings.
        ahead[30] = task("other")
        expected.insert(0, ahead[30])
    elif opening == "contended":  # The apparent opening loses its folder at the decision.
        folder = dict(workspace_root=str(assigning.root), workspace_mode="external")
        ahead[31:33] = [task("earlier", **folder), task("later", **folder)]
    workers.PENDING.extend([*ahead, blocked, free])

    def refusal(q, row, held):
        if row["id"].startswith("held-"):
            return "schedule_control"
        return "deferred" if row["id"] == "earlier" else ""

    monkeypatch.setattr(dispatch_choice, "_own_refusal", refusal)
    read = store_hot_facts.read_ahead

    def mixed(requests):
        errors = {busy: "contention", actor: "uninspectable"}
        return {**read([(d, t) for d, t in requests if d not in errors]),
                **{(str(d), t): store.StoreBusy("failed", reason=errors[d]) for d, t in requests if d in errors}}

    monkeypatch.setattr(store_hot_facts, "read_ahead", mixed)
    decide = Mock(wraps=dispatch_choice._decide)
    monkeypatch.setattr(dispatch_choice, "_decide", decide)
    choice = dispatch_choice.choose(queue, 100, limit=len(expected))
    assert choice == expected
    decisions = [args[3]["refused"].get(id(blocked)) for args, _ in decide.call_args_list if blocked in args[2]]
    assert decisions == ["unreadable"]
    assert blocked["_resume_selection"] is selection


def test_screening_never_chases_arrivals_past_the_initial_queue(assigning, monkeypatch):
    workers.RUNNING.clear()
    assigning.original.busy_task_id = None
    workers.PENDING.extend(task(f"original-{i}") for i in range(70))
    checked = []

    def reject(queue, row, held):
        checked.append(row["id"])
        if len(checked) <= 70:
            with queue._queue_lock:
                workers.PENDING.append(task(f"new-{len(checked)}"))
        return "schedule_control"

    monkeypatch.setattr(dispatch_choice, "_own_refusal", reject)
    workers.assign_tasks()
    assert checked == [f"original-{i}" for i in range(70)]
    assert not workers.RUNNING and len(workers.PENDING) == 140


def test_a_claimed_folder_is_checked_off_lock_only_once_another_writer_can_run(assigning, monkeypatch):
    from ouroboros import workspace_admission

    held, other = (str(assigning.root / name) for name in ("Shared", "other-name"))
    identities = {held: (1, 1), other: (1, 1)}
    reads = []

    def observe(path):
        assert not queue._queue_lock._is_owned()
        reads.append(str(path))
        return identities.get(str(path))

    monkeypatch.setattr(workspace_admission, "directory_file_id", observe)
    workers.PENDING.append(task("claimed", workspace_mode="external", workspace_root=held,
                                _launch_claim={"token": "reserved"}))
    assert dispatch_choice.choose(queue, 100) == [] and not reads
    waiting = task("waiting", workspace_mode="external", workspace_root=other)
    workers.PENDING.append(waiting)
    assert dispatch_choice.choose(queue, 100) == [] and held in reads
    identities[held] = (1, 2)
    assert dispatch_choice.choose(queue, 100) == [waiting], "a replaced directory releases the old file ID"
    workers.PENDING[0].pop("_launch_claim")
    identities[held] = identities[other]
    assert dispatch_choice.choose(queue, 100, limit=2) == [workers.PENDING[0]], "a choice also holds its aliases"


@pytest.mark.parametrize("control", ["none", "pause_before", "pause_between", "latch_between", "resume_between",
                                     "resume_elsewhere"])
def test_a_pause_or_fence_between_the_chooser_read_and_the_handoff_refuses_the_launch(env, monkeypatch, control):
    """The chooser's read-ahead is a pre-selection, never the authority: an owner Pause installed after it read the
    fence, a root latch after it chose, or the root's money moved by a Resume or Pause after C2 admitted a selection
    made under it, is refused at the launch, which reads again under its own lock and before its put; a Pause the
    chooser already saw is never claimed at all; with nothing between, the same pass launches. A Pause another
    process wrote moves no count this process keeps, so the put's refusal forgets the kept admission and the
    next pass decides C2 from a full read and repairs the selection instead of choosing it again."""
    from ouroboros import owner_pause
    from ouroboros.budget_pause import set_budget_pause
    from supervisor.events_budget import _root_resume_state, _set_root_budget_pause_locked
    from tests.test_launch_outside_q import occupy_lane, scheduled_child
    from tests.test_scheduled_receipt_contention import install_worker
    from tests.test_workspace_preparation import _WAIT_SEC

    worker, delivered = install_worker(env, monkeypatch)
    row = scheduled_child(env)
    if control.startswith("resume_"):  # the owner's choice of this child, made under the root's current money basis
        with queue._queue_lock:
            basis = _root_resume_state(queue, "root", env.data, actor_id="root")["basis"]
            row["_resume_selection"] = {"selected_by": "owner", "root_resume_basis": basis}
    if control == "pause_before":
        owner_pause.install_fence(env.data, "root", request_id="seen-by-the-chooser")
    release = occupy_lane(env.gen)
    workers.assign_tasks()  # chooses (or refuses) from its read-ahead; the launch waits behind the lane
    if control == "pause_before":
        assert worker.busy_task_id is None and "_launch_claim" not in row, "the chooser saw the Pause"
    else:
        assert worker.busy_task_id == "launch-child" and row.get("_launch_claim")
    if control == "pause_between":
        owner_pause.install_fence(env.data, "root", request_id="after-the-read-ahead")
    elif control == "latch_between":
        with queue._queue_lock:
            _set_root_budget_pause_locked("root", {"cause": "owner_pause", "fence_id": "after-the-choice"})
    elif control.startswith("resume_"):  # the root's money pause moves the basis the choice was admitted under
        assert dispatch_choice._ADMITTED.get("launch-child"), "C2 admitted the selection at the choice"
        with monkeypatch.context() as written:
            if control == "resume_elsewhere":  # a worker process's write: this process's control count stands
                from ouroboros import store_hot_facts

                written.setattr(store_hot_facts, "note_written", lambda columns: None)
            set_budget_pause(env.data, "root", {"pause_id": "later", "state": "paused", "reason": "budget",
                                                "pause_generation": 1})
    release.set()
    assert env.gen.wait_idle(_WAIT_SEC)
    if control == "none":
        assert [task["id"] for task in delivered] == ["launch-child"] and "launch-child" in queue.RUNNING
    else:
        assert delivered == [] and "launch-child" not in queue.RUNNING and worker.busy_task_id is None
        assert "_launch_claim" not in row and env.pending_ids() == ["launch-child"]
    if control == "resume_elsewhere":
        assert "launch-child" not in dispatch_choice._ADMITTED, "the put's refusal forgets the kept admission"
        workers.assign_tasks()
        assert env.gen.wait_idle(_WAIT_SEC)
        assert "_resume_selection" not in row and delivered == [], "the next pass repaired the stale selection"


# ---- C2: the in-memory identity decides only whether to read again ---------------------------------------------

def test_every_writer_of_what_the_c2_identity_reads_moves_it(assigning, monkeypatch):
    """R3 item 17: C2's admission is kept while the identity it rested on stands, and every writer of what that
    identity stands for moves it, so the next pass reads again: the root's latch, the owner's hold and a budget hold
    on the root's row, the root's saved pause, its money base and resume grants (``set_budget_pause``), the owner's
    fence and its warm grant, a restored row and a new process. An ordinary write moves nothing (the other way)."""
    from ouroboros import owner_pause, store_hot_facts
    from ouroboros.budget_pause import set_budget_pause
    from ouroboros.task_results import write_task_result
    from supervisor import events_budget
    from supervisor.events_budget import HOLD_ROOT_FENCE_LIFTED, _set_root_budget_pause_locked, hold_budget_row

    root_row = assigning.meta["task"]  # the running root ("owner"), its own physical actor
    child = task("child", delegation_role="subagent", root_task_id="owner", parent_task_id="owner", depth=1,
                 _resume_selection={"selected_by": "owner", "grant_id": "grant-1"})
    workers.PENDING.append(child)
    allowed = Mock(return_value=True)
    monkeypatch.setattr(events_budget, "budget_resume_dispatch_allowed", allowed)

    def identity():
        with queue._queue_lock:
            return dispatch_choice._identity(queue, child, dispatch_choice._index(queue), "owner")

    def chosen():
        return [row["id"] for row in dispatch_choice.choose(queue, 100)]

    assert chosen() == ["child"] and allowed.call_count == 1  # a new process: nothing kept, one full read
    assert chosen() == ["child"] and allowed.call_count == 1, "unchanged: the kept admission stands, nothing is read"
    kept = identity()
    write_task_result(assigning.root, "unrelated", "running", result="progress")  # an ordinary write
    assert identity() == kept and chosen() == ["child"] and allowed.call_count == 1

    writers = {
        "latch": lambda: _set_root_budget_pause_locked("owner", {"fence_id": "money"}),
        "owner_hold": lambda: root_row.__setitem__("_owner_hold", {"reason": "owner"}),
        "budget_hold": lambda: hold_budget_row(root_row, reason=HOLD_ROOT_FENCE_LIFTED, detail="test"),
        "saved_pause": lambda: root_row.__setitem__("_budget_pause", {"reason": "budget"}),
        "money_base_and_grant": lambda: set_budget_pause(assigning.root, "owner", {
            "pause_id": "pause-1", "state": "paused", "reason": "budget", "pause_generation": 1}),
        "owner_fence": lambda: owner_pause.install_fence(assigning.root, "owner", request_id="pause-req"),
        "own_selection": lambda: child.__setitem__("_resume_selection", {"selected_by": "owner", "grant_id": "g2"}),
    }
    for name, write in writers.items():
        before, control_writes = identity(), store_hot_facts.CONTROL_WRITES[0]
        with queue._queue_lock:
            write()
        assert identity() != before, name
        if name in ("money_base_and_grant", "owner_fence"):
            assert store_hot_facts.CONTROL_WRITES[0] > control_writes, name  # a durable writer: counted at the store

    restored = copy.deepcopy(child)  # a snapshot restore replaces the row object
    with queue._queue_lock:
        workers.PENDING[:] = [restored if row is child else row for row in workers.PENDING]
        index = dispatch_choice._index(queue)
        assert dispatch_choice._ADMITTED.get("child") and not dispatch_choice._kept(queue, restored, index, {})
    monkeypatch.setattr(dispatch_choice, "_ADMITTED", {})  # boot: a new process keeps nothing
    with queue._queue_lock:
        assert not dispatch_choice._kept(queue, restored, dispatch_choice._index(queue), {})


def test_the_c2_identity_covers_every_queue_fact_c2_reads():
    """Every task key ``budget_resume_dispatch_allowed`` and the root state it reads take from a queue row is in the
    identity (by value), and every store write of a task document passes the one hook that counts control writes
    (``Txn.store_task`` -> ``obligations.task_written`` -> ``store_hot_facts.note_written``): a new key or a new
    task writer fails here until the identity says how it sees it."""
    import inspect

    from ouroboros import work_stop
    from supervisor import events_budget

    sources = "".join(inspect.getsource(function) for function in (
        events_budget.budget_resume_dispatch_allowed, events_budget._root_resume_state,
        events_budget._root_resume_grants, work_stop.continuation_refusal, work_stop.hold_fact))
    keys = set(re.findall(r"""['"](_[a-z][a-z_]+)['"]""", sources)) | set(work_stop._POINTS)
    assert keys <= set(dispatch_choice._CONTROL_KEYS), sorted(keys - set(dispatch_choice._CONTROL_KEYS))
    assert "BUDGET_ROOT_FENCES" in inspect.getsource(dispatch_choice._identity)  # the latch, by value
    store_source = (REPO / "ouroboros" / "store.py").read_text(encoding="utf-8")
    writers = re.findall(r"(INSERT OR REPLACE INTO tasks|INSERT INTO tasks|UPDATE tasks SET [a-z_]+)", store_source)
    assert writers == ["INSERT OR REPLACE INTO tasks", "UPDATE tasks SET write_seq"], writers
    assert "task_written(self, task_id, columns, current=current, document=document)" in store_source
    obligations = (REPO / "ouroboros" / "obligations.py").read_text(encoding="utf-8")
    assert "note_written(columns)" in obligations


def test_note_written_counts_control_facts_and_only_them():
    from ouroboros import store_hot_facts

    before = store_hot_facts.CONTROL_WRITES[0]
    store_hot_facts.note_written({"owner_pause_facts": "{}", "budget_pause_facts": "{}", "superseded_by": None})
    assert store_hot_facts.CONTROL_WRITES[0] == before
    store_hot_facts.note_written({"budget_pause_facts": '{"state":"paused"}'})
    store_hot_facts.note_written({"retry_task_id": "retry-1"})
    assert store_hot_facts.CONTROL_WRITES[0] == before + 2


def test_a_strict_read_ahead_answers_what_it_read_and_never_opens_the_store(tmp_path):
    from ouroboros import store_hot_facts
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "read", "running", result="x")
    facts = store_hot_facts.read_ahead([(tmp_path, "read")])
    with store_hot_facts.serving(facts, strict=True):
        assert store_hot_facts.read(tmp_path, "read")["status"] == "running"
        with pytest.raises(store_hot_facts.NotRead):
            store_hot_facts.read(tmp_path, "unread")
    with store_hot_facts.serving(facts):  # a lenient serving reads the store for what it lacks
        assert store_hot_facts.read(tmp_path, "unread") is None


def test_statuses_read_ahead_reads_only_rows_queued_since(tmp_path, monkeypatch):
    from ouroboros import store, store_hot_facts
    from ouroboros.task_results import write_task_result

    for tid in ("a", "b"):
        write_task_result(tmp_path, tid, "scheduled", result="x")
    opened, real = [], store.connection

    @contextlib.contextmanager
    def connection(*args, **kwargs):
        opened.append(1)
        with real(*args, **kwargs) as conn:
            yield conn

    monkeypatch.setattr(store, "connection", connection)
    with store_hot_facts.statuses_ahead(tmp_path, ["a"]):
        assert len(opened) == 1
        assert store_hot_facts.statuses(tmp_path, ["a"]) == {"a": "scheduled"} and len(opened) == 1
        assert store_hot_facts.statuses(tmp_path, ["a", "b"]) == {"a": "scheduled", "b": "scheduled"}
        assert len(opened) == 2  # only "b", queued since the read-ahead, was read again
