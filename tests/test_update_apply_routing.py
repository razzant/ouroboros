"""Compact routing and writer-fence tests for managed updates."""

import asyncio
import inspect
import json
import threading
import time
from types import SimpleNamespace

import pytest
from starlette.responses import JSONResponse

from ouroboros.gateway import control


BASE = "a" * 40
TARGET = "b" * 40


@pytest.fixture(autouse=True)
def _reset_writer_admission(monkeypatch):
    import supervisor.restart_retention as retention
    import supervisor.workers as workers
    from supervisor import queue, queue_publication, queue_snapshot, update_merge
    from tests._workspace_git import stub_switch_target

    # Only a conflict compares the two histories, in its preflight and at its resolver's start: no other path here.
    monkeypatch.setattr(update_merge, "detect_duplicate_local_commits",
                        lambda *_a: pytest.fail("this path must not compare histories"))
    monkeypatch.setattr(retention, "_update_returns", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})  # this process's boot owes or failed no restore (#5136)
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue_snapshot, "_RESTORED", {str(queue.QUEUE_SNAPSHOT_PATH.absolute())})
    monkeypatch.setattr(queue_publication, "tick_publisher_alive", lambda: True)
    monkeypatch.setattr(control, "_index_lock_precondition", lambda: None)  # real Git matrix: test_update_preconditions
    # The synthetic SHAs here name no tree: the subject is the ordinary door, whose target
    # carries the store (the authority switch of a store-less target: test_store_activation).
    stub_switch_target(monkeypatch)
    workers.open_repo_writer_admission()
    yield
    workers.open_repo_writer_admission()


@pytest.mark.parametrize("door, strategy, expected", [
    ("smart", "", "apply-1"), ("replace_recovery", "replace", "apply-1"),
    ("manual_rollback", "", ""), ("replace_recovery", "", ""),
])
def test_rollback_preserves_only_the_matching_apply_return_during_marker_cleanup(monkeypatch, door, strategy, expected):
    from supervisor import git_ops_reset, update_merge, workers

    workers.close_repo_writer_admission("managed_update:" + door, "" if door == "manual_rollback" else "apply-1")
    monkeypatch.setattr(git_ops_reset, "_record_checkout_facts", lambda facts: None)
    monkeypatch.setattr(update_merge, "_log_supervisor", lambda event: True)
    seen = []

    def clear():
        seen.append((workers.repo_writer_admission_closed(), workers._repo_writer_return_id))
        return True

    monkeypatch.setattr(update_merge, "clear_update_tx", clear)
    monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort", workers.open_repo_writer_admission)
    ok, _ = update_merge._finish_rollback({"strategy": strategy}, BASE, "ouroboros", "smoke",
                                          update_merge.StashRestoreResult("restored"), True)
    assert ok and seen == [("managed_update:rollback", expected)]
    assert not workers.repo_writer_admission_closed() and not workers._repo_writer_return_id


def _plan(**over):
    plan = {
        "available": True,
        "kind": "clean",
        "local_dirty_count": 0,
        "base_sha": BASE,
        "target_sha": TARGET,
        "target_ref": "managed/main",
        "update_channel": "stable",
        "local_snapshot": BASE,
        "merge_commit": TARGET,
        "code_conflict_paths": [],
        "doc_conflict_paths": [],
        "hot_code_paths": [],
    }
    plan.update(over)
    return plan


class _Request:
    def __init__(self, body=None):
        self._body = body or {}
        self.app = SimpleNamespace(state=SimpleNamespace(request_restart=lambda: None))

    async def json(self):
        return self._body


def _body(response):
    return json.loads(response.body)


def _no_ignored_at_risk(monkeypatch):
    """Stub the ignored-file precheck where fake Git names no tree it could read
    (its real-Git matrix lives in test_git_ops_rescue_snapshot); records each target checked."""
    import supervisor.git_ops_rescue as git_ops_rescue

    checked = []

    def _refusal(target_ref="HEAD", **_kwargs):
        checked.append(target_ref)
        return ""

    monkeypatch.setattr(git_ops_rescue, "ignored_transition_refusal", _refusal)
    return checked


def _review_catalog(*routes):
    """An owner catalog the real pool builder turns into ReviewSlots (#1881)."""
    return json.dumps({"enabled": True, "items": [
        {"subagent_id": f"critic-{index}", "recommended_use": "Reviews diffs.", "review_eligible": True,
         "route": route} for index, route in enumerate(routes)]})


def test_clean_plan_requires_real_zero_and_no_conflicts():
    assert control._plan_is_clean(_plan()) is True
    assert control._plan_is_clean(_plan(local_dirty_count="0")) is False
    assert control._plan_is_clean(_plan(local_dirty_count=None)) is False
    assert control._plan_is_clean(_plan(code_conflict_paths=["BIBLE.md"])) is False
    assert control._plan_is_clean(_plan(merge_commit="c" * 40)) is True
    assert control._plan_is_clean(_plan(merge_commit="")) is False


def test_update_has_no_filename_based_protected_route():
    assert not hasattr(control, "_managed_update_protected_block")
    assert not hasattr(control, "_official_protected_hits")


def test_other_owner_repo_mutations_share_the_managed_update_lock():
    for endpoint in (control.api_reset, control.rollback_through_door, control.api_git_promote):
        assert "_acquire_repo_mutation_lock" in inspect.getsource(endpoint)
    assert "rollback_through_door" in inspect.getsource(control.api_git_rollback)
    # Reset must not unlink the directory containing the lock while holding it.
    reset_source = inspect.getsource(control.api_reset)
    assert '"locks"' not in reset_source


def test_manual_restore_uses_writer_fence_before_reset(monkeypatch):
    import supervisor.git_ops as git_ops

    lock = object()
    released = []
    monkeypatch.setattr(control, "boot_checkout_refusal", lambda _repo: "")  # the writer fence is the unit under test
    monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (lock, None))
    monkeypatch.setattr(control, "_release_repo_mutation_lock", released.append)
    monkeypatch.setattr(
        git_ops, "git_capture", lambda _cmd: (0, TARGET, "")
    )
    checked = _no_ignored_at_risk(monkeypatch)  # synthetic SHA: the precheck is the stub's to clear
    monkeypatch.setattr(
        control, "_quiesce_repo_writers", lambda _reason: ["active:direct_chat"]
    )
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: pytest.fail("nothing was stopped"))
    monkeypatch.setattr(
        git_ops,
        "rollback_to_version",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("reset must not run when writer drain is blocked")
        ),
    )

    response = asyncio.run(control.api_git_rollback(_Request({"target": "v1"})))

    assert response.status_code == 409
    assert _body(response)["reason"] == "update_writer_fence_blocked"
    assert released == [lock]
    assert checked == [TARGET]  # the door checks the exact resolved SHA before stopping any writer


@pytest.mark.parametrize("restore", [True, False], ids=["restore", "replace"])
def test_pending_reset_is_in_the_same_local_read_and_git_details_stay_out_of_the_error(monkeypatch, restore):
    from ouroboros import launch_roots, store_switch
    from supervisor import git_ops, update_merge

    monkeypatch.setattr(launch_roots, "read_witness", lambda *_: (launch_roots.RESETTING, {}))
    monkeypatch.setattr(control, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (None, None))
    monkeypatch.setattr(control, "_refused_stop", lambda *_: pytest.fail("work stopped before reading the target"))
    monkeypatch.setattr(git_ops, "git_capture", lambda _cmd: (0, TARGET, ""))
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda **_kw: _plan())
    batches = []
    diagnostic = "Git cat-file failed for supervisor/state_initialization.py"

    def unreadable(_repo, sha, paths):
        assert sha == TARGET
        batches.append(sorted(paths))
        raise store_switch.TargetReadError(diagnostic)

    monkeypatch.setattr(store_switch, "read_target_files", unreadable)
    if restore:
        response = asyncio.run(control.api_git_rollback(_Request({"target": "previous"})))
    else:
        response = asyncio.run(control.api_update_apply(_Request({
            "strategy": "replace", "confirm_recovery": True, "expected_base_sha": BASE, "expected_target_sha": TARGET,
        })))
    expected = ["ouroboros/store.py", "ouroboros/usage_store.py", "ouroboros/evidence_packs.py",
                "ouroboros/dialogue_store.py", "ouroboros/store_bindings.py", "supervisor/state_initialization.py"]
    expected.append("ouroboros/delegate_restart_records.py" if restore else "BIBLE.md")
    assert batches == [sorted(expected)]
    body = _body(response)
    assert (response.status_code, body["outcome"]) == (409, "not_applied")
    assert body["reason"] == ("restore_not_applied" if restore else "target_unreadable")
    assert body["status"]["details"] == diagnostic and diagnostic not in body["error"]
    assert "selected version" in body["error"] and "Try again" in body["error"]


def test_no_retry_of_a_proven_missing_constitution_or_git_advice_for_a_broken_reset(tmp_path, monkeypatch):
    from ouroboros import launch_roots
    from tests._workspace_git import stub_switch_target

    reads = stub_switch_target(monkeypatch, {"BIBLE.md": None})
    _, missing = control._switch_precondition(tmp_path, tmp_path, TARGET, restore=False)
    assert missing["reason"] == "replace_checkout_refused" and "BIBLE.md" in missing["error"]
    monkeypatch.setattr(launch_roots, "read_witness", lambda *_: ("invalid", {}))
    for restore in (True, False):
        _, broken = control._switch_precondition(tmp_path, tmp_path, TARGET, restore=restore)
        assert broken["reason"] == "reset_record_unreadable" and "initialization record" in broken["error"]
    assert len(reads) == 1


def test_repo_mutation_lock_contention_is_a_clear_409(monkeypatch):
    import supervisor.update_merge as update_merge

    monkeypatch.setattr(
        update_merge,
        "acquire_update_lock",
        lambda: (_ for _ in ()).throw(RuntimeError("held")),
    )

    lock_fh, error = control._acquire_repo_mutation_lock()

    assert lock_fh is None
    assert error.status_code == 409
    assert "already changing" in _body(error)["error"]


def test_repo_mutations_stay_blocked_for_the_full_durable_update(monkeypatch):
    import supervisor.update_merge as update_merge

    lock = object()
    released = []
    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda: lock)
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {"phase": "assisted_resolution"})
    monkeypatch.setattr(update_merge, "release_update_lock", lambda value: released.append(value))

    lock_fh, error = control._acquire_repo_mutation_lock()

    assert lock_fh is None
    assert error.status_code == 409
    assert "transaction is still active" in _body(error)["error"]
    assert released == [lock]


def test_preflight_returns_plan_and_target_bound_effects(monkeypatch):
    import supervisor.update_merge as update_merge

    monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda **_kwargs: _plan())

    payload = _body(asyncio.run(control.api_update_preflight(None)))

    assert payload["merge_plan"] == _plan()
    assert payload["effects"]["target_sha"] == TARGET


def test_preflight_compares_the_histories_of_a_conflict_only(monkeypatch):
    from ouroboros.gateway.contracts import UpdatePreflightResponse
    from ouroboros.gateway.schema import validate_ingress
    from supervisor import update_merge

    found = {"scan": "partial", "matches": [{"sha": "c" * 40, "subject": "feat: tariffs", "kind": "patch"}]}
    compared = []
    monkeypatch.setattr(update_merge, "detect_duplicate_local_commits", lambda *pins: compared.append(pins) or found)
    for kind in ("clean", "current", "unknown", "unavailable", "conflicting"):
        plan = _plan(kind=kind, code_conflict_paths=["odd-\udcff"] if kind == "conflicting" else [])
        monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda **_kwargs: dict(plan))
        payload = _body(asyncio.run(control.api_update_preflight(None)))
        leads = {"duplicate_local_commits": found} if kind == "conflicting" else {}
        assert payload["merge_plan"] == {**plan, **leads}
        assert not validate_ingress(payload, UpdatePreflightResponse)
    assert compared == [(BASE, TARGET)]


def test_fetching_update_endpoints_leave_the_event_loop(monkeypatch):
    loop_thread = threading.get_ident()
    calls = []

    def fetch_payload(*, fetch, include_tags, on_replacement=None):
        assert on_replacement is None, "an ordinary Check must not ask for a replacement witness"
        calls.append((threading.get_ident(), fetch, include_tags))
        return {"available": False}

    monkeypatch.setattr(control, "_managed_update_payload", fetch_payload)
    response = asyncio.run(control.api_update_check(None))

    assert response.status_code == 200
    assert _body(response) == {"available": False}
    [(fetch_thread, fetch, include_tags)] = calls
    assert fetch_thread != loop_thread
    assert fetch is True and include_tags is True


def test_update_apply_keeps_the_event_loop_responsive(monkeypatch):
    import supervisor.update_merge as update_merge

    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})

    def blocked_apply(*_args, **_kwargs):
        started.set()
        assert release.wait(2)
        return JSONResponse({"status": "ok"})

    monkeypatch.setattr(control, "_apply_smart_update_fenced", blocked_apply)

    async def exercise():
        task = asyncio.create_task(control.api_update_apply(_Request({
            "strategy": "auto_merge",
            "expected_base_sha": BASE,
            "expected_target_sha": TARGET,
        })))
        while not started.is_set():
            await asyncio.sleep(0.001)
        await asyncio.sleep(0)
        release.set()
        return await task

    response = asyncio.run(exercise())
    assert _body(response) == {"status": "ok"}


def test_restore_keeps_the_event_loop_responsive(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def blocked_restore(*_args, **_kwargs):
        started.set()
        assert release.wait(2)
        return 200, {"status": "ok"}

    monkeypatch.setattr(control, "rollback_through_door", blocked_restore)

    async def exercise():
        task = asyncio.create_task(control.api_git_rollback(_Request({"target": "v1"})))
        while not started.is_set():
            await asyncio.sleep(0.001)
        await asyncio.sleep(0)
        release.set()
        return await task

    response = asyncio.run(exercise())
    assert _body(response) == {"status": "ok"}


def test_unknown_strategy_is_400_and_never_falls_back_to_replace():
    response = asyncio.run(control.api_update_apply(_Request({"strategy": "force"})))

    assert response.status_code == 400
    assert "strategy must be one of" in _body(response)["error"]


def test_update_apply_rejects_non_object_json():
    response = asyncio.run(control.api_update_apply(_Request(["replace"])))

    assert response.status_code == 400
    assert "must be an object" in _body(response)["error"]


def test_replace_requires_explicit_recovery_confirmation(monkeypatch):
    import supervisor.update_merge as update_merge

    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    response = asyncio.run(control.api_update_apply(_Request({
        "strategy": "replace",
        "expected_base_sha": BASE,
        "expected_target_sha": TARGET,
    })))

    assert response.status_code == 400
    assert "confirm_recovery" in _body(response)["error"]


def test_apply_requires_exact_preflight_pins(monkeypatch):
    import supervisor.update_merge as update_merge

    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    response = asyncio.run(control.api_update_apply(_Request({"strategy": "auto_merge"})))

    assert response.status_code == 400
    assert "base and target SHA" in _body(response)["error"]


def _wire_smart(monkeypatch, plans):
    import supervisor.update_merge as update_merge

    iterator = iter(plans)
    monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda **_kwargs: next(iterator))
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda: object())
    monkeypatch.setattr(update_merge, "release_update_lock", lambda _lock: None)
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _reason: [])
    # Stash-first prologue (Q9): stub the shared stash step and its unwind so
    # routing tests exercise ONLY the lane choice.
    monkeypatch.setattr(
        control,
        "_stash_local_work_fenced",
        lambda **_kwargs: ({"phase": "stashing_local_work", "stash_sha": "", "local_work_carrier": "none"}, None),
    )
    monkeypatch.setattr(control, "_unwind_stashed_update", lambda _tx, _context: "")


def _apply(strategy):
    return asyncio.run(control.api_update_apply(_Request({
        "strategy": strategy, "expected_base_sha": BASE, "expected_target_sha": TARGET,
    })))


@pytest.mark.parametrize("late", [False, True], ids=["before-stop", "after-stash"])
def test_auto_merge_requires_a_new_decision_for_conflicts(monkeypatch, late):
    from supervisor.queue_snapshot import saved_queue_ready

    assert saved_queue_ready()  # refusal must hold even when a resolver could start
    conflict = _plan(kind="conflicting", merge_commit="", code_conflict_paths=["a.txt"])
    first = _plan(local_dirty_count=1, merge_commit="") if late else conflict
    _wire_smart(monkeypatch, [first, conflict])
    events = []
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _: events.append("stop") or [])
    monkeypatch.setattr(control, "_stash_local_work_fenced", lambda **_: ({"stash_sha": "saved"}, None))
    monkeypatch.setattr(control, "_unwind_stashed_update", lambda tx, _: events.append(tx["stash_sha"]) or "restored")
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: events.append("resume"))
    monkeypatch.setattr(control, "_start_assisted_merge_fenced",
                        lambda *_: events.append("resolver") or JSONResponse({"status": "assisted_started"}))

    response = _apply("auto_merge")
    body = _body(response)
    assert response.status_code == 409, (body, events)
    assert (body["outcome"], body["reason"]) == ("not_applied", "assisted_confirmation_required")
    assert body["merge_plan"] == conflict and body["error"]
    assert events == (["stop", "saved", "resume"] if late else [])
    assert body.get("stash_note") == ("restored" if late else None)


@pytest.mark.parametrize("strategy", ["auto_merge", "assisted"])
def test_smart_update_routes_clean_plan_to_supervisor_apply(monkeypatch, strategy):
    first = "conflicting" if strategy == "assisted" else "clean"
    _wire_smart(monkeypatch, [_plan(kind=first, merge_commit=""), _plan()])
    monkeypatch.setattr(
        control,
        "_apply_clean_merge_fenced",
        lambda _request, plan, _tx: JSONResponse({"route": "clean", "target": plan["target_sha"]}),
    )
    monkeypatch.setattr(
        control,
        "_start_assisted_merge_fenced",
        lambda *_args: (_ for _ in ()).throw(AssertionError("assisted should not run")),
    )

    response = _apply(strategy)

    assert _body(response) == {"route": "clean", "target": TARGET}


def test_smart_update_routes_clean_divergence_to_deterministic_git_path(monkeypatch):
    diverged = _plan(merge_commit="c" * 40)
    _wire_smart(monkeypatch, [diverged, diverged])
    monkeypatch.setattr(
        control,
        "_apply_clean_merge_fenced",
        lambda _request, plan, _tx: JSONResponse({"route": "clean", "merge": plan["merge_commit"]}),
    )
    monkeypatch.setattr(
        control,
        "_start_assisted_merge_fenced",
        lambda *_args: (_ for _ in ()).throw(AssertionError("LLM must not run without conflicts")),
    )

    response = _apply("auto_merge")

    assert _body(response) == {"route": "clean", "merge": "c" * 40}


def test_smart_update_routes_conflicting_plan_to_assisted(monkeypatch):
    """Only a confirmed conflict that survives the replan needs the resolver."""
    conflicting = _plan(
        kind="conflicting", merge_commit="", code_conflict_paths=["ouroboros/loop.py"]
    )
    _wire_smart(monkeypatch, [conflicting, conflicting])
    monkeypatch.setattr(
        control,
        "_apply_clean_merge_fenced",
        lambda *_args: (_ for _ in ()).throw(AssertionError("clean apply should not run")),
    )
    monkeypatch.setattr(
        control,
        "_start_assisted_merge_fenced",
        lambda plan, _tx: JSONResponse({"route": "assisted", "conflicts": plan["code_conflict_paths"]}),
    )

    response = _apply("assisted")

    assert _body(response) == {"route": "assisted", "conflicts": ["ouroboros/loop.py"]}


def test_assisted_update_refuses_before_mutation_when_budget_is_exhausted(monkeypatch):
    from tests._usage_store_testing import fresh_tariff_reads

    fresh_tariff_reads(monkeypatch)  # #5062: a door at the spent limit reads this test's own empty catalog

    import supervisor.state as state

    monkeypatch.setattr(state, "load_state", lambda: {})
    monkeypatch.setattr(state, "budget_remaining", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # the live limit too
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    monkeypatch.setattr(
        "supervisor.workers.handoff_repo_writer_admission",
        lambda *_args, **_kwargs: pytest.fail("budget refusal must precede resolver setup"),
    )

    response = control._start_assisted_merge_fenced(_plan(
        kind="conflicting",
        local_dirty_count=1,
        local_snapshot=BASE,
        code_conflict_paths=["local.py"],
    ), {"phase": "stashing_local_work", "stash_sha": "", "local_work_carrier": "none"})

    assert response.status_code == 409
    assert "needs model budget" in _body(response)["error"]


@pytest.mark.parametrize("restore", ["pre_init", "owed", "running", "failed", "after_restore", "finishes_during_unwind"])
def test_assisted_update_waits_for_the_saved_queue_restore_before_any_mutation(monkeypatch, restore):
    """Unwind the refused assisted update without staging conflicts or starting any worker ahead of boot."""
    import supervisor.git_ops as git_ops
    from ouroboros import config
    from supervisor import queue, queue_publication, queue_snapshot, update_merge, workers

    monkeypatch.setattr(config, "load_settings", lambda **_: {}
                        if restore == "pre_init" else {"OPENROUTER_API_KEY": "synthetic-key"})
    key = str(queue.QUEUE_SNAPSHOT_PATH.absolute())
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())  # no restore of this process decided it
    ready = threading.Event()
    monkeypatch.setattr(queue_publication, "tick_publisher_alive", ready.is_set)
    monkeypatch.setattr(workers, "BOOT_POOL_STARTED", False)  # this generation's boot has not spawned its pool yet
    if restore == "pre_init":  # the door serves before workers.init and in a service without a provider: none owed
        monkeypatch.setattr(queue, "INITIALIZED", False)
    elif restore == "failed":
        monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {key: "unreadable"})
    elif restore == "after_restore":
        queue_snapshot._RESTORED.add(key)
    else:  # owed by queue init, or being read on the boot thread
        monkeypatch.setattr(queue_snapshot, "_RESTORING", {key: queue_snapshot._OWED if restore == "owed" else 0})
    restored_stashes, spawned = [], []
    tx = {"phase": "stashing_local_work", "stash_sha": "fixture-stash", "local_work_carrier": "stash"}
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})

    def restore_stash(tx, context):
        restored_stashes.append((tx["stash_sha"], context))
        if restore == "finishes_during_unwind":  # the queue decided; the boot thread still owns its first spawn
            queue_snapshot._RESTORED.add(key)
        return SimpleNamespace(note="local work restored", complete=True)

    monkeypatch.setattr(update_merge, "restore_stash_with_marker", restore_stash)
    monkeypatch.setattr(update_merge, "clear_update_tx", lambda: True)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(workers, "spawn_workers", lambda *args, **kwargs: spawned.append((args, kwargs)))
    monkeypatch.setattr(git_ops, "_create_rescue_snapshot", lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("the saved queue's wait refuses before rescue/materialization")))
    workers.close_repo_writer_admission("managed_update:smart")

    response = control._start_assisted_merge_fenced(_plan(
        kind="conflicting", local_dirty_count=1, code_conflict_paths=["local.py"],
    ), tx)

    needed = "Set up a model provider in Settings" if restore == "pre_init" else "restored its saved task queue"
    assert response.status_code == 409 and needed in _body(response)["error"]
    assert _body(response)["stash_note"] == "local work restored"
    assert restored_stashes == [("fixture-stash", "assisted_admission_failed")]
    assert not workers.repo_writer_admission_closed()
    assert spawned == []

    queue_snapshot._RESTORING.clear()
    queue_snapshot._RESTORE_FAILED.clear()
    queue_snapshot._RESTORED.add(key)
    monkeypatch.setattr(queue, "INITIALIZED", True)
    assert queue_snapshot.saved_queue_decision() is False
    workers.close_repo_writer_admission("managed_update:smart")
    control._respawn_workers_after_failed_update()
    assert spawned == [] and not workers.repo_writer_admission_closed(), "queue decided; boot still owns the first spawn"
    monkeypatch.setattr(workers, "BOOT_POOL_STARTED", True)  # its boot spawned the pool; its loop has not ticked yet
    workers.close_repo_writer_admission("managed_update:smart")
    control._respawn_workers_after_failed_update()
    assert len(spawned) == 1 and not ready.is_set() and not workers.repo_writer_admission_closed()


@pytest.mark.parametrize("queue_state", ["undecided", "pre_init", "after_restore", "providerless"])
@pytest.mark.parametrize("dirty", [0, 2])
def test_smart_apply_refuses_a_conflict_before_stopping_anything_while_the_queue_waits(monkeypatch, queue_state, dirty):
    from ouroboros import config
    from supervisor import queue, queue_publication, queue_snapshot, update_merge

    monkeypatch.setattr(config, "load_settings", lambda **_: {}
                        if queue_state == "providerless" else {"OPENROUTER_API_KEY": "synthetic-key"})
    monkeypatch.setattr(update_merge, "plan_managed_update_merge",
                        lambda **kw: _plan(kind="conflicting", local_dirty_count=dirty))
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda: object())
    monkeypatch.setattr(update_merge, "release_update_lock", lambda lock: None)
    monkeypatch.setattr(control, "_index_lock_precondition", lambda: None)
    if queue_state in ("pre_init", "providerless"):
        monkeypatch.setattr(queue, "INITIALIZED", False)
    elif queue_state == "after_restore":
        monkeypatch.setattr(queue_publication, "tick_publisher_alive", lambda: False)
    else:
        monkeypatch.setattr(queue_snapshot, "saved_queue_decision", lambda: True)
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda *a: pytest.fail("refusal must not prepare a new door"))
    monkeypatch.setattr(control.update_progress, "begin", lambda **kw: pytest.fail("refusal is not an admitted attempt"))
    reply = _apply("assisted")
    needed = "Set up a model provider in Settings" if queue_state == "providerless" else "restored its saved task queue"
    assert reply.status_code == 409 and needed in _body(reply)["error"]


@pytest.mark.parametrize("queue_state", ["undecided", "pre_init", "after_restore"])
def test_a_clean_merge_with_dirty_edits_applies_while_the_queue_waits(monkeypatch, queue_state):
    """Even edits that might conflict on return do not need the resolver's queue (#5136)."""
    from supervisor import queue, queue_publication, queue_snapshot

    if queue_state == "pre_init":
        monkeypatch.setattr(queue, "INITIALIZED", False)
    elif queue_state == "after_restore":
        monkeypatch.setattr(queue_publication, "tick_publisher_alive", lambda: False)
    else:
        monkeypatch.setattr(queue_snapshot, "saved_queue_decision", lambda: True)
    dirty = _plan(local_dirty_count=2, local_snapshot="d" * 40, merge_commit="")
    stops = []
    _wire_smart(monkeypatch, [dirty, _plan()])
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda reason: stops.append(reason) or [])
    monkeypatch.setattr(control, "_apply_clean_merge_fenced",
                        lambda _request, plan, _tx: JSONResponse({"route": "clean", "target": plan["target_sha"]}))
    monkeypatch.setattr(control, "_start_assisted_merge_fenced",
                        lambda *_args: pytest.fail("a clean replan never reaches the assisted lane"))

    response = _apply("auto_merge")

    assert _body(response) == {"route": "clean", "target": TARGET} and stops == ["smart"]


def test_a_conflict_found_only_after_stashing_restarts_the_pool_its_boot_spawned_before_the_first_tick(monkeypatch):
    """A late conflict (e.g. carrier resolution failed on the second pass) meets the queue wait after the stop.
    The unwind restarts the pool exactly once, as no later boot step would (#5136)."""
    from ouroboros import config
    from supervisor import queue_publication, workers

    monkeypatch.setattr(config, "load_settings", lambda **_: {"OPENROUTER_API_KEY": "synthetic-key"})
    monkeypatch.setattr(queue_publication, "tick_publisher_alive", lambda: False)
    monkeypatch.setattr(workers, "BOOT_POOL_STARTED", True)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "RUNNING", {})
    spawned, stops = [], []
    monkeypatch.setattr(workers, "spawn_workers", lambda *args, **kwargs: spawned.append((args, kwargs)))
    conflict = {"kind": "conflicting", "merge_commit": "", "code_conflict_paths": ["ouroboros/loop.py"]}
    _wire_smart(monkeypatch, [_plan(local_dirty_count=2, local_snapshot="d" * 40, merge_commit=""), _plan(**conflict)])

    def quiesce(reason):  # the writer fence stops the pool behind a closed admission, as the real one does
        stops.append(reason)
        workers.close_repo_writer_admission(f"managed_update:{reason}")
        return []

    monkeypatch.setattr(control, "_quiesce_repo_writers", quiesce)

    response = _apply("assisted")

    assert response.status_code == 409 and "restored its saved task queue" in _body(response)["error"]
    assert stops == ["smart"] and len(spawned) == 1 and not workers.repo_writer_admission_closed()


@pytest.mark.parametrize("remaining", [0.4, 0.0])
def test_assisted_update_money_preflight_decides_on_known_room_only(monkeypatch, tmp_path, remaining):
    """#1487: the assisted update's money preflight is the reservation's own rule.
    Known room above zero admits the update even when one estimated review wave
    is larger (that estimate is disclosed, never an earlier refusal); no known room
    refuses BEFORE any repo mutation (rescue included). Readiness, stash and rollback
    stay with their own owners."""
    import ouroboros.usage_admission as usage_admission
    import supervisor.git_ops as git_ops
    import supervisor.state as state
    from tests._usage_store_testing import fresh_tariff_reads

    class Admitted(Exception):
        pass

    monkeypatch.setattr(state, "load_state", lambda: {})
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: remaining)
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: remaining)  # live, too
    fresh_tariff_reads(monkeypatch)  # #5062: no catalog prices its actors, so at no room they pay
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    monkeypatch.setattr("supervisor.queue_snapshot.saved_queue_ready", lambda: True)
    monkeypatch.setattr("supervisor.update_merge.existing_failed_update_ref", lambda *_a, **_kw: "")
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    (tmp_path / "logs").mkdir()
    api_row, priced = {"kind": "api_model", "target_id": "openai/gpt-test"}, []
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", _review_catalog(api_row, api_row))
    monkeypatch.setattr(
        usage_admission,
        "review_wave_admission",
        lambda **kwargs: priced.append(kwargs["models"]) or {
            "fits": kwargs.get("remaining_usd_override", 0) > 0,
            "estimated_wave_usd": 3.21,
            "remaining_usd": kwargs.get("remaining_usd_override"),
        },
    )
    monkeypatch.setattr("supervisor.workers.handoff_repo_writer_admission",
                        lambda *_a, **_kw: (_ for _ in ()).throw(Admitted()))
    plan = _plan(kind="conflicting", code_conflict_paths=["local.py"])
    tx = {"phase": "stashing_local_work", "stash_sha": "", "local_work_carrier": "none"}

    if remaining <= 0:
        response = control._start_assisted_merge_fenced(plan, tx)
        assert response.status_code == 409
        assert "needs model budget" in _body(response)["error"]
        return
    with pytest.raises(Admitted):  # passed money admission; stop before the real resolver setup
        control._start_assisted_merge_fenced(plan, tx)
    events = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()]
    estimate = [e for e in events if e["type"] == "managed_update_wave_estimate"]
    # ONE wave over the pool's paid seats, priced once: both parts of the brief ride each seat.
    assert priced == [["openai/gpt-test", "openai/gpt-test"]]
    assert len(estimate) == 1 and estimate[0]["estimated_wave_usd"] == 3.21
    assert estimate[0]["exceeds_known_remaining"] is True and estimate[0]["remaining_usd"] == 0.4
    assert not [e for e in events if e["type"] == "managed_update_wave_floor_refused"]


def _reach_the_global_limit(root, monkeypatch):
    """$1 known against a $1 TOTAL_BUDGET: the reached global limit at which only paid seats are refused."""
    from ouroboros import usage_accounting as ua, usage_store

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    (root / "state").mkdir(parents=True, exist_ok=True)
    usage_store.migrate_from_journal(root)
    spent = ua.reserve_attempt(ua.AttemptRequest(model="openai/gpt-5.2", provider="openai", reservation_usd=1.0,
                                                 drive_root=root, task_id="spender", root_task_id="spender",
                                                 source="test", global_limit_usd=1.0))
    ua.mark_dispatched(spent)
    ua.settle_attempt(spent, {}, cost_usd=1.0, cost_final=True)


_PRICED_ROW = {"kind": "api_model", "target_id": "openai/gpt-test"}
_UNPRICED_ROW = {"kind": "api_model", "target_id": "openai/gpt-unpriced"}
_SESSION_ROW = {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol"}


@pytest.mark.parametrize(("model", "local", "tier", "pays", "estimate"), [
    ("vendor/fixture", True, "fast", False, 0.0),
    ("vendor/fixture", False, "standard", False, 0.0),
    ("vendor/fixture", False, "fast", True, 0.065536),
    ("vendor/fixture", False, "ultrafast", True, 0.000001 * 65_536 / 1e6),  # positive charge below display precision
    ("vendor/fixture (local)", False, "", True, None),  # explicitly remote despite the model spelling
])
def test_assisted_update_admits_and_prices_the_selected_review_seat(monkeypatch, tmp_path, model, local,
                                                                   tier, pays, estimate):
    from ouroboros import pricing, reviewer_slot_config
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewSlot
    from ouroboros.tools.review_admission import managed_update_wave_estimate
    from supervisor import state

    monkeypatch.setattr("ouroboros.usage_admission.needs_paid_admission", lambda *_a, **_k: False)
    monkeypatch.setattr(state, "DRIVE_ROOT", tmp_path)
    monkeypatch.setenv("OUROBOROS_OR_PROVIDER", "")
    monkeypatch.delenv("OUROBOROS_REVIEW_MAX_TOKENS", raising=False)
    slots = [ReviewSlot("session", "codex=fixture", route=ReviewRouteKind.AGENT_SESSION),
             ReviewSlot("critic", model, use_local=local, processing_preference=tier)]
    monkeypatch.setattr(reviewer_slot_config, "review_pool_slots", lambda: slots)
    key = ("openrouter", "vendor/fixture")
    # Both accelerated tiers can fall back to Standard. Ultra can also fall back to Fast.
    fast_rate = 0.000001 if tier == "ultrafast" else 1
    rows = {mode: pricing.PricingSchedule((0, 0, 0, rate), source={"processing": mode})
            for mode, rate in [("standard", 0), ("fast", fast_rate)]}
    monkeypatch.setattr(pricing, "_cached_pricing", {key: rows})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {key: time.time()})
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *args: pytest.fail(f"unexpected fetch {args}"))
    _reach_the_global_limit(tmp_path, monkeypatch)  # a reached limit asks which seats need paid admission

    assert control._assisted_update_pays() is pays
    event = managed_update_wave_estimate(0.0)
    assert event["estimated_wave_usd"] == estimate
    assert event["unpriced_slots"] == int(estimate is None) and event["session_slots"] == 1


@pytest.mark.parametrize(("seat", "pays"), [("vendor/free-model", False), ("vendor/paid-model", True)])
def test_assisted_update_reads_a_cold_seat_tariff_on_its_request_thread(monkeypatch, tmp_path, seat, pays):
    """#5062: at a reached limit the assisted update reads, on its own request thread, the tariff of an API reviewer
    seat this process does not hold: an all-$0 seat is admitted, a positive one refuses; nothing else reads one."""
    import threading
    from ouroboros import reviewer_slot_config
    from ouroboros.review_substrate import ReviewSlot
    from supervisor import state
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    tariffs = fresh_tariff_reads(monkeypatch, FREE_TARIFFS)
    monkeypatch.setattr(state, "DRIVE_ROOT", tmp_path)
    # The one live limit, read by Main's question and the wave's global axis alike: a zero allowance, reached.
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor::codex=gpt-6-astra")  # Main, its resolver, runs free
    monkeypatch.setenv("OUROBOROS_OR_PROVIDER", "")
    monkeypatch.setattr(reviewer_slot_config, "review_pool_slots",
                        lambda: [ReviewSlot("critic", seat, use_local=False, processing_preference="")])
    assert control._assisted_update_pays() is pays
    assert [(model, thread) for model, thread, _q in tariffs.reads] == [(seat, threading.current_thread().name)]


@pytest.mark.parametrize(("pool", "wave"), [
    ((_SESSION_ROW,), {"estimated_wave_usd": None, "unpriced_slots": 0, "session_slots": 1}),
    # 920K input tokens under the OpenAI-family 1.10 envelope at $1/M + the 65,536-token reserve at $4/M.
    ((_PRICED_ROW, _UNPRICED_ROW, _SESSION_ROW),
     {"estimated_wave_usd": round(1_012_000 / 1e6 + 65_536 * 4 / 1e6, 6), "unpriced_slots": 1, "session_slots": 1}),
])
@pytest.mark.parametrize(("ready", "expected_status"), [(True, 200), (False, 409)])
def test_assisted_resolver_boots_before_conflicts_reach_live_tree(
    monkeypatch, tmp_path, ready, expected_status, pool, wave
):
    import ouroboros.pricing as pricing
    import supervisor.git_ops as git_ops
    import supervisor.state as state
    import supervisor.update_merge as update_merge
    import supervisor.workers as workers

    # The owner's real review pool (#1881), priced offline: an api row on a fixed tariff,
    # an api row with none (unknown, never zero), and an agent-session row counted, not
    # priced (it rides a subscription, not USD budget). No live tariff read, no model call.
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", _review_catalog(*pool))
    monkeypatch.delenv("OUROBOROS_REVIEW_MAX_TOKENS", raising=False)
    monkeypatch.setenv("USE_LOCAL_MAIN", "0")
    key = ("openrouter", _PRICED_ROW["target_id"])
    tariff = pricing.PricingSchedule((1.0, 0.1, None, 4.0), source={"processing": "standard"})
    monkeypatch.setattr(pricing, "_cached_pricing", {key: {"vendor": tariff}})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {key: time.time()})
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *args: pytest.fail(f"unexpected tariff fetch {args}"))
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    (tmp_path / "logs").mkdir()
    calls = []
    monkeypatch.setattr(git_ops, "BRANCH_DEV", "ouroboros")
    monkeypatch.setattr(git_ops, "_create_rescue_snapshot",
                        lambda *_a, **_k: calls.append("rescue") or {"path": str(tmp_path / "rescue")})
    monkeypatch.setattr(
        git_ops, "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros", "dirty_lines": [],
            "unpushed_lines": [], "warnings": [],
        },
    )
    def _capture(cmd):
        if "--abbrev-ref" in cmd:
            return 0, "ouroboros", ""
        if "MERGE_HEAD" in cmd:
            return 1, "", ""
        if cmd[:3] == ["git", "rev-parse", "--verify"]:
            return 0, BASE, ""
        return 0, "", ""

    monkeypatch.setattr(git_ops, "git_capture", _capture)
    checked = _no_ignored_at_risk(monkeypatch)  # synthetic SHAs: the precheck is the stub's to clear
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 1})
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 10.0)
    monkeypatch.setattr(update_merge, "create_rescue_local_ref", lambda _sha: True)
    monkeypatch.setattr(
        update_merge,
        "ensure_assisted_resolver_ready",
        lambda expected_sha: calls.append(f"resolver_ready:{expected_sha}") or ready,
    )
    monkeypatch.setattr(
        update_merge,
        "write_update_tx",
        lambda tx: calls.append(f"tx:{tx['phase']}"),
    )
    monkeypatch.setattr(
        update_merge,
        "materialize_assisted_merge_live",
        lambda *_a: (calls.append("materialize") or True, "ok", "m0tree"),
    )
    import supervisor.worker_chat_lane as worker_chat_lane

    monkeypatch.setattr(
        worker_chat_lane,
        "preload_owner_control_path",
        lambda: calls.append("preload") or [],
    )
    monkeypatch.setattr(update_merge, "detect_duplicate_local_commits", lambda *_a: calls.append("compare"))
    monkeypatch.setattr(
        update_merge,
        "enqueue_assisted_resolution_task",
        lambda _tx: calls.append("enqueue") or "resolver-task",
    )
    monkeypatch.setattr(
        workers,
        "close_repo_writer_admission",
        lambda _reason: calls.append("close_gate"),
    )
    monkeypatch.setattr(
        workers,
        "kill_workers_for_update",
        lambda **_kwargs: calls.append("kill_rejected_worker") or [],
    )
    monkeypatch.setattr(
        control,
        "_respawn_workers_after_failed_update",
        lambda: calls.append("respawn_clean_pool"),
    )

    response = control._start_assisted_merge_fenced(_plan(
        kind="conflicting", local_dirty_count=1,
        local_snapshot=BASE, code_conflict_paths=["ouroboros/config.py"],
        _ignored_merge_tree="d" * 40, _ignored_conflict_trees=("e" * 40, "f" * 40),
    ), {"phase": "stashing_local_work", "stash_sha": "", "local_work_carrier": "none"})

    assert response.status_code == expected_status
    if ready:
        # The owner-control path is preloaded AFTER the resolver proof and BEFORE
        # the first destructive step writes conflict markers into the tree (#283).
        assert calls == [
            "close_gate", f"resolver_ready:{BASE}", "preload", "compare", "rescue", "tx:materializing_assisted",
            "materialize", "tx:assisted_resolution", "enqueue",
        ]
    else:
        assert calls == [
            "close_gate", f"resolver_ready:{BASE}",
            "kill_rejected_worker", "respawn_clean_pool",
        ]
    events = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text().splitlines()]
    [estimate] = [e for e in events if str(e.get("type")).startswith("managed_update_wave_estimate")]
    assert estimate == {"ts": estimate["ts"], "type": "managed_update_wave_estimate",
                        "exceeds_known_remaining": False, "remaining_usd": 10.0, **wave}
    assert checked == (["d" * 40] if ready else [])  # one transition check, not a second check of HEAD


def test_stash_lookup_unknown_keeps_the_durable_tx_for_boot(monkeypatch):
    """A push whose entry exists but cannot be LISTED must keep the
    stashing_local_work tx on disk — boot retries the lookup and restores;
    clearing it would orphan the owner's work behind an HTTP error."""
    import supervisor.git_ops as git_ops
    import supervisor.update_merge as update_merge

    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: (0, " M dirty.txt", ""))
    checked = _no_ignored_at_risk(monkeypatch)  # synthetic dirty tree: stub the precheck
    monkeypatch.setattr("supervisor.git_ops_rescue.checked_update_rescue", lambda *_a: ("/rescue", ""))
    writes, cleared = [], []
    monkeypatch.setattr(update_merge, "write_update_tx", lambda tx: writes.append(dict(tx)))
    monkeypatch.setattr(
        update_merge, "stash_local_changes_for_update",
        lambda _attempt: ("lookup_unknown", "", "storage down"),
    )
    monkeypatch.setattr(
        update_merge, "clear_update_tx",
        lambda: cleared.append(True) or True,
    )
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)

    tx, failure = control._stash_local_work_fenced(
        branch="ouroboros", base_sha=BASE, target_sha=TARGET, plan=_plan(),
    )

    assert tx is None and failure is not None
    assert failure.status_code == 409
    body = _body(failure)
    assert body["reason"] == "stash_lookup_unknown" and body["rescue_path"] == "/rescue"
    assert "untracked" in body["stash_note"] and "normalize" in body["stash_note"]
    assert writes, "the durable stashing_local_work tx was never written"
    assert writes[0]["stash_rescue_path"] == "/rescue"
    assert cleared == [], "the tx was cleared — boot can no longer recover the stash"
    assert checked == ["HEAD"]  # the stash prologue checks HEAD: git stash push -u resets to it


def test_prestash_refusal_uses_stash_order_and_publishes_optional_recovery_fields(monkeypatch):
    from ouroboros.gateway.schema import contract_document
    from supervisor import git_ops, git_ops_rescue, update_merge

    monkeypatch.setattr(git_ops, "git_capture", lambda _cmd: (0, "?? draft.txt", ""))
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    checks = []
    monkeypatch.setattr(git_ops_rescue, "ignored_transition_refusal", lambda **kw: checks.append(kw) or "")
    monkeypatch.setattr(git_ops_rescue, "checked_update_rescue", lambda *_a: ("/partial-rescue", "copy incomplete"))
    monkeypatch.setattr(update_merge, "stash_local_changes_for_update", lambda _id: pytest.fail("unsafe stash started"))

    tx, response = control._stash_local_work_fenced(branch="ouroboros", base_sha=BASE, target_sha=TARGET, plan={})

    assert checks == [{"before_stash": True}]
    assert tx is None and response.status_code == 409
    body = _body(response)
    assert body["rescue_path"] == "/partial-rescue" and body["reason"] == "update_rescue_incomplete"
    schemas = contract_document()["schemas"]
    plan = schemas["UpdatePreflightResponse"]["properties"]["merge_plan"]
    for schema, field in ((schemas["UpdateApplyErrorResponse"], "rescue_path"), (plan, "reason")):
        assert schema["properties"][field]["type"] == "string"
        assert field not in schema.get("required", ())


def test_resolver_fence_blockers_still_unwind_the_stash(monkeypatch):
    """Hung writers after a failed resolver boot must not strand the owner's
    stashed work behind a live tx: the tree was never touched, so the prologue
    is unwound and the fence response discloses the restore."""
    import ouroboros.reviewer_slot_config as reviewer_slot_config
    import supervisor.git_ops as git_ops
    import supervisor.state as state
    import supervisor.update_merge as update_merge
    import supervisor.workers as workers

    monkeypatch.setattr(reviewer_slot_config, "review_pool_slots", lambda **_kw: [])
    monkeypatch.setattr(git_ops, "BRANCH_DEV", "ouroboros")
    monkeypatch.setattr(git_ops, "_create_rescue_snapshot", lambda *_a, **_k: None)
    monkeypatch.setattr(
        git_ops, "_collect_repo_sync_state",
        lambda: {"current_branch": "ouroboros", "dirty_lines": [], "unpushed_lines": [], "warnings": []},
    )
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 1})
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 10.0)
    monkeypatch.setattr(update_merge, "create_rescue_local_ref", lambda _sha: "rescue-local-x")
    monkeypatch.setattr(update_merge, "ensure_assisted_resolver_ready", lambda _sha: False)
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda _reason: None)
    monkeypatch.setattr(workers, "kill_workers_for_update", lambda **_k: ["stuck-writer"])
    unwound = []
    monkeypatch.setattr(
        control, "_unwind_stashed_update",
        lambda _tx, context: unwound.append(context) or "local changes restored",
    )

    response = control._start_assisted_merge_fenced(_plan(
        kind="conflicting", local_dirty_count=0,
        local_snapshot=BASE, code_conflict_paths=["x.py"],
    ), {"phase": "stashing_local_work", "stash_sha": "s" * 40, "local_work_carrier": "stash"})

    assert response.status_code == 409
    body = _body(response)
    assert body["reason"] == "update_writer_fence_blocked"
    assert body["stash_note"] == "local changes restored"
    assert unwound == ["assisted_resolver_fence_blocked"]


def test_unknown_plan_refuses_before_writer_fence(monkeypatch):
    import supervisor.update_merge as update_merge

    monkeypatch.setattr(
        update_merge,
        "plan_managed_update_merge",
        lambda **_kwargs: _plan(kind="unknown", error="status failed"),
    )
    monkeypatch.setattr(
        control,
        "_quiesce_repo_writers",
        lambda _reason: (_ for _ in ()).throw(AssertionError("must not stop workers")),
    )

    response = _apply("auto_merge")

    assert response.status_code == 409
    assert _body(response)["error"] == "status failed"


def test_post_fence_sha_drift_aborts_and_respawns(monkeypatch):
    _wire_smart(monkeypatch, [_plan(merge_commit=""), _plan(target_sha="c" * 40)])
    calls = []
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: calls.append("respawn"))

    response = _apply("auto_merge")

    assert response.status_code == 409
    assert _body(response)["reason"] == "release_moved"
    assert calls == ["respawn"]


def test_late_local_changes_after_stash_abort_the_update(monkeypatch):
    """An edit between the stash and the replan would be at risk on checkout."""
    dirty_plan2 = _plan(local_dirty_count=2, merge_commit="")
    _wire_smart(monkeypatch, [_plan(merge_commit=""), dirty_plan2])
    calls = []
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: calls.append("respawn"))

    response = _apply("auto_merge")

    assert response.status_code == 409
    assert _body(response)["reason"] == "late_local_changes"
    assert calls == ["respawn"]


def test_landed_update_without_restart_callback_is_a_successful_manual_restart_response():
    request = _Request()
    request.app.state = SimpleNamespace()

    response = control._restart_response(request, strategy="auto_merge", plan=_plan())

    assert response.status_code == 200
    assert _body(response)["status"] == "restart_required"


def test_clean_apply_publishes_smoke_proof_only_after_pass(monkeypatch):
    import supervisor.git_ops as git_ops
    import supervisor.update_merge as update_merge

    writes = []
    monkeypatch.setattr(git_ops, "BRANCH_DEV", "ouroboros")
    monkeypatch.setattr(git_ops, "_create_rescue_snapshot", lambda *_a, **_k: {"path": "/rescue"})
    monkeypatch.setattr(
        git_ops, "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros", "dirty_lines": [],
            "unpushed_lines": [], "warnings": [],
        },
    )
    def _capture(cmd):
        if "--abbrev-ref" in cmd:
            return 0, "ouroboros", ""
        if "MERGE_HEAD" in cmd:
            return 1, "", ""
        if cmd[:3] == ["git", "rev-parse", "--verify"]:
            return 0, BASE, ""
        return 0, "", ""

    monkeypatch.setattr(git_ops, "git_capture", _capture)
    checked = _no_ignored_at_risk(monkeypatch)  # synthetic SHAs: the precheck is the stub's to clear
    monkeypatch.setattr(update_merge, "write_update_tx", lambda tx: writes.append(dict(tx)))
    monkeypatch.setattr(update_merge, "apply_managed_merge_update", lambda *_a: (True, "ok"))
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})

    response = control._apply_clean_merge_fenced(
        _Request(), _plan(),
        {"phase": "stashing_local_work", "stash_sha": "", "local_work_carrier": "none",
         "pre_update_sha": BASE, "pre_update_branch": "ouroboros", "attempt_id": "attempt"},
    )

    assert response.status_code == 200
    assert [tx["pre_restart_smoke"] for tx in writes] == ["pending", "passed"]
    assert checked == [TARGET]  # the late check clears the exact merge commit before applying


@pytest.mark.parametrize("failure", [None, "phase_write", "after_write"])
def test_replace_apply_publishes_smoke_proof_only_after_pass(tmp_path, monkeypatch, failure):
    from ouroboros import store_switch
    from supervisor import git_ops, update_merge, update_quiz_turn
    from tests._workspace_git import stub_switch_target

    writes = []
    plans = iter([_plan(), _plan()])
    checked = _no_ignored_at_risk(monkeypatch)
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path / "repo")
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(git_ops, "BRANCH_DEV", "ouroboros")
    write_tx = update_merge.write_update_tx

    def record(tx):
        if failure == "phase_write" and tx["phase"] == "pending_boot_smoke":
            raise OSError("phase write failed")
        write_tx(tx)
        writes.append(dict(tx))

    if failure:
        stub_switch_target(monkeypatch, {"ouroboros/store.py": None})
        monkeypatch.setattr(control, "_rollback_fenced_update", lambda *a, **kw: pytest.fail("switch owns checkout"))
        monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: pytest.fail("writers must wait"))
    if failure == "after_write":
        monkeypatch.setattr(update_quiz_turn, "bind_apply_quiz_reader", lambda _: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(git_ops, "checkout_and_reset", lambda *_a, **_k: (True, "ok"))
    monkeypatch.setattr(
        git_ops,
        "prepare_managed_update",
        lambda *_a, **_k: (True, {"update_intent": {"target_sha": TARGET}}),
    )
    monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda **_k: next(plans))
    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda: object())
    monkeypatch.setattr(update_merge, "release_update_lock", lambda _lock: None)
    monkeypatch.setattr(update_merge, "write_update_tx", record)
    monkeypatch.setattr(update_merge, "update_restart_smoke", lambda: {"ok": True})
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _reason: [])

    response = control._apply_replace_recovery_fenced(
        _Request(),
        expected_base_sha=BASE,
        expected_target_sha=TARGET,
    )

    assert checked == [TARGET]
    if failure:
        body = _body(response)
        assert response.status_code == 500 and body["restart_required"] and body["rolled_back"] is False
        assert "reopen" in body["error"] and "outcome" not in body
        tx = update_merge.active_update_tx()
        assert tx["phase"] == ("applying_replace" if failure == "phase_write" else "pending_boot_smoke")
        assert tx["pre_restart_smoke"] == "pending" and git_ops._read_update_intent()["target_sha"] == TARGET
        intent = store_switch.read_switch_intent(tmp_path, strict=True)
        assert intent["attempt_id"] == tx["attempt_id"] and intent["target_sha"] == TARGET
    else:
        assert response.status_code == 200
        assert [tx["pre_restart_smoke"] for tx in writes] == ["pending", "pending", "passed"]


@pytest.mark.parametrize("service, blocked", [
    ({"state": "stopped"}, False),
    ({"state": "stopped", "cleanup_dispatched": True}, False),
    ({"state": "running"}, True),
    ({"state": "stopped", "cleanup_dispatched": False}, True),
])
def test_writer_fence_order(monkeypatch, service, blocked):
    import ouroboros.maintenance as maintenance
    import ouroboros.process_custody as process_custody
    import ouroboros.tools.services as services
    import supervisor.restart_retention as returns
    import supervisor.workers as workers

    calls, capture = [], returns.capture_update_returns
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda _reason, return_id: calls.append("close"))
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: calls.append("drain") or [])
    # The server's own maintenance yields after the direct drain and before anything is captured or stopped.
    monkeypatch.setattr(maintenance.child, "settle", lambda _window: calls.append("yield") or [])
    monkeypatch.setattr(returns, "capture_update_returns", lambda *a, **kw: calls.append("capture") or capture(*a, **kw))
    monkeypatch.setattr(
        workers,
        "kill_workers_for_update",
        lambda **_kwargs: calls.append("kill_workers") or [],
    )
    monkeypatch.setattr(
        services,
        "kill_all_services",
        lambda *_args, **_kwargs: calls.append("kill_services") or [{"service_id": "test", **service}],
    )
    # The custody sweep is the fence's fifth step and reads
    # supervisor.git_ops.DRIVE_ROOT. The shared pytest bootstrap now rebinds it
    # to a disposable root; before that binding, this order-only test reached the
    # operator's live process ledger: it reported live entries as blockers
    # (any machine running Ouroboros failed this test) and, worse, would have
    # killed a ledgered task/session service that happened to be running.
    monkeypatch.setattr(
        process_custody,
        "quiesce_custodied_services",
        lambda *_args, **_kwargs: (calls.append("quiesce_custody") or (True, [])),
    )

    assert control._quiesce_repo_writers("test") == (["service:test"] if blocked else [])
    assert calls == ["close", "drain", "yield", "capture", "kill_workers", "kill_services", "quiesce_custody"]


def test_failed_direct_turn_drain_does_not_kill_pool(monkeypatch):
    import supervisor.workers as workers

    calls = []
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda _reason, return_id: calls.append("close"))
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: calls.append("drain") or ["direct_chat"])
    monkeypatch.setattr(workers, "open_repo_writer_admission", lambda: calls.append("open"))
    monkeypatch.setattr(
        workers,
        "kill_workers_for_update",
        lambda **_kwargs: calls.append("kill") or [],
    )

    blockers = control._quiesce_repo_writers("test")

    assert blockers == ["active:direct_chat"]
    assert calls == ["close", "drain", "open"]


@pytest.mark.parametrize("held, blockers, returned, restart, says", [
    # An open gate with no teardown: this attempt stopped nothing, whatever the blocker is called.
    (False, ["maintenance:promotion"], None, False, "stopped no work"),
    (False, ["owner_wait_handoff:RuntimeError: boom"], None, False, "stopped no work"),
    (False, ["active:Main conversation"], None, False, "No work was stopped"),
    # A closed gate: work is held, by this attempt's teardown or by an earlier refused stop a second Update met
    # (that one stopped nothing itself, so the sentence names the held work and no stop of this attempt).
    (True, ["custody_service:4242"], None, True, "Work is held"),
    (True, ["worker:7"], None, True, "Work is held"),
    (True, ["saved_work_handoff:RuntimeError: previous update return handoff is still unresolved"], None, True,
     "Work is held"),
    # A return of work after a teardown: its outcome decides.
    (False, ["custody_service:4242 (service:web): still running"], True, False, "back in the queue or wait for Resume"),
    (False, ["room history reader stop unconfirmed"], False, True, "workers did not start again"),
])
def test_a_fence_refusal_reports_what_it_left_behind(held, blockers, returned, restart, says):
    """``restart_required`` follows facts, not the blocker's spelling: the writer gate still closed, or a return
    after teardown that left no pool. A refusal that stopped nothing asks for no restart (razzant/ouroboros#5681),
    and each sentence says only what its facts establish: the instruction to restart exactly with the flag."""
    import supervisor.workers as workers

    if held:
        workers.close_repo_writer_admission("managed_update:smart", "return-id")
    try:
        body = _body(control._fence_failure(blockers, returned=returned))
    finally:
        workers.open_repo_writer_admission()
    assert (body["reason"], body["blockers"], body["restart_required"]) == ("update_writer_fence_blocked", blockers, restart)
    assert says in body["error"], body["error"]
    assert ("Restart Ouroboros to continue" in body["error"]) is restart, body["error"]
    assert "repository was not changed" in body["error"]


def test_a_fence_refusal_beside_a_stash_note_leaves_the_local_files_to_the_note():
    """The stash unwind may have left local files in the stash: its note says where they are, so the sentence
    beside it does not call the repository unchanged (the resolver refusal is the one path that carries a note)."""
    import supervisor.workers as workers

    workers.close_repo_writer_admission("managed_update:smart", "return-id")
    try:
        body = _body(control._fence_failure(["resolver:worker:7"], stash_note="they stay in update stash aaaaaaaaaaaa"))
    finally:
        workers.open_repo_writer_admission()
    assert body["restart_required"] is True and body["stash_note"] == "they stay in update stash aaaaaaaaaaaa"
    assert "Nothing was applied" in body["error"] and "Work is held" in body["error"]
    assert "repository was not changed" not in body["error"]


@pytest.mark.parametrize("reopened, boot_started, start, expected", [
    (True, True, lambda **_kw: True, True),
    (True, False, lambda **_kw: pytest.fail("boot owns the first start"), True),
    (False, True, lambda **_kw: pytest.fail("no pool behind a held gate"), False),
    (True, True, lambda **_kw: False, False),  # the pool stays disabled for another reason
    (True, True, lambda **_kw: (_ for _ in ()).throw(OSError("no process")), False),  # the owed start failed
])
def test_the_abort_recovery_reports_whether_work_can_run_again(monkeypatch, reopened, boot_started, start, expected):
    """A reopened gate is not a working pool: the recovery answers for both, so the refusal after a returned
    teardown keeps Restart on screen when the owed pool start failed."""
    import supervisor.workers as workers

    monkeypatch.setattr(workers, "open_repo_writer_admission_after_update_abort", lambda _reason="": reopened)
    monkeypatch.setattr(workers, "BOOT_POOL_STARTED", boot_started)
    monkeypatch.setattr(workers, "ensure_worker_pool_started", start)
    assert control._respawn_workers_after_failed_update() is expected


def test_unsettled_maintenance_declines_before_any_capture_or_kill(monkeypatch):
    """A helper of the server that will not end costs this one attempt: the gate reopens with no return captured,
    no handoff prepared and no worker touched (razzant/ouroboros#5681)."""
    import ouroboros.maintenance as maintenance
    import supervisor.restart_retention as returns
    import supervisor.workers as workers
    from ouroboros.config import REPO_WRITER_DRAIN_SEC

    calls = []
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda _reason, return_id: calls.append("close"))
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: calls.append("drain") or [])
    monkeypatch.setattr(workers, "open_repo_writer_admission", lambda: calls.append("open"))
    monkeypatch.setattr(maintenance.child, "settle", lambda window: calls.append(("yield", window)) or ["promotion"])
    monkeypatch.setattr(returns, "capture_update_returns", lambda *_a, **_kw: calls.append("capture"))
    monkeypatch.setattr(workers, "kill_workers_for_update", lambda **_kwargs: calls.append("kill") or [])

    assert control._quiesce_repo_writers("test") == ["maintenance:promotion"]
    assert calls == ["close", "drain", ("yield", REPO_WRITER_DRAIN_SEC), "open"]


def test_the_door_asks_no_lane_of_a_maintenance_module_this_process_never_loaded(monkeypatch):
    """A process that never loaded the maintenance module has no lane and no child. The door settles nothing there
    and imports nothing after its gate is closed, so Restore still works on a tree where that module cannot be
    imported; a loaded module's lanes are asked (the order test above)."""
    import sys

    import ouroboros.maintenance as maintenance
    import supervisor.restart_retention as returns
    import supervisor.workers as workers

    calls = []

    def capture(*_a, **_kw):
        calls.append("capture")
        raise RuntimeError("far enough")

    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda _reason, return_id: calls.append("close"))
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: calls.append("drain") or [])
    monkeypatch.setattr(maintenance.child, "settle", lambda _window: pytest.fail("no lane was ever dispatched"))
    monkeypatch.setattr(returns, "capture_update_returns", capture)
    monkeypatch.delitem(sys.modules, "ouroboros.maintenance")

    assert control._quiesce_repo_writers("test") == ["saved_work_handoff:RuntimeError: far enough"]
    assert calls == ["close", "drain", "capture"] and "ouroboros.maintenance" not in sys.modules


def test_durable_assisted_tx_keeps_pending_tasks_behind_the_writer_gate(
    monkeypatch, tmp_path
):
    import supervisor.git_ops as git_ops
    import supervisor.update_merge as update_merge
    import supervisor.workers as workers

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "_git_dir", lambda: repo / ".git")
    workers.open_repo_writer_admission()  # prove the durable marker is sufficient
    tx = {
        "phase": "assisted_resolution",
        "task_id": "resolver-task",
    }
    metadata = {
        "managed_update": {
            "authority_fingerprint": update_merge.assisted_authority_fingerprint(tx),
        }
    }
    update_merge.write_update_tx(tx)

    assert workers.repo_writer_admission_closed().startswith("managed_update_tx:")
    assert workers.repo_writer_task_allowed({"id": "ordinary-pending"}) is False
    assert workers.repo_writer_task_allowed({
        "id": "resolver-task",
        "metadata": metadata,
    }) is True

    assert update_merge.clear_update_tx() is True
    assert workers.repo_writer_admission_closed() == ""
    assert workers.repo_writer_task_allowed({"id": "ordinary-pending"}) is True


def test_assisted_task_end_reopens_only_its_cross_process_writer_gate(
    monkeypatch, tmp_path
):
    import supervisor.git_ops as git_ops
    import supervisor.update_merge as update_merge
    import supervisor.workers as workers

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_git_dir", lambda: repo / ".git")
    tx = {"phase": "assisted_resolution", "task_id": "resolver-task"}
    metadata = {
        "managed_update": {
            "authority_fingerprint": update_merge.assisted_authority_fingerprint(tx),
        }
    }
    reason = update_merge.assisted_writer_gate_reason(tx)
    workers.close_repo_writer_admission(reason)

    assert update_merge.release_assisted_writer_gate_after_task({}) is False
    assert workers.repo_writer_admission_closed() == reason
    update_merge.write_update_tx(tx)
    assert update_merge.release_assisted_writer_gate_after_task(metadata) is False
    assert workers.repo_writer_admission_closed() == reason
    assert update_merge.clear_update_tx() is True
    assert update_merge.release_assisted_writer_gate_after_task(metadata) is True
    assert workers.repo_writer_admission_closed() == ""
