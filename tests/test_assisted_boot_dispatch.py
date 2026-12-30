"""Exercise scoped boot finalization, the retained marker and worker dispatch on a synthetic pool."""

import asyncio
import errno
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import config, server_boot, server_runtime, store_switch
from ouroboros.owner_pause import install_fence
from ouroboros.task_results import write_task_result
from supervisor import git_ops, git_ops_updates, queue_publication, queue_snapshot, update_merge, update_recovery
from supervisor.worker_pool_lifecycle import WORKER_READY_CEILING_SEC
from tests.test_update_abort_retention import _assisted, _system


@pytest.fixture
def assisted_boot(tmp_path, monkeypatch):
    tick_alive = queue_publication.tick_publisher_alive
    system = _system(tmp_path, monkeypatch)
    _, tx, metadata = _assisted(system, monkeypatch)
    tx.update(attempt_id="this-update", resolver_submitted_id="")
    update_merge.write_update_tx(tx)
    monkeypatch.setattr(git_ops_updates, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr(queue_publication, "tick_publisher_alive", tick_alive)
    monkeypatch.setattr(queue_publication, "_PUBLISHER", None)
    monkeypatch.setattr(update_merge, "_server_assisted_authority", None)
    monkeypatch.setattr(update_merge, "_unrecorded_assisted_hold", None)
    monkeypatch.setattr(update_merge, "_observe_assisted_checkout", lambda tx: ("in_progress", tx["target_sha"], []))
    monkeypatch.setattr(system.workers, "ensure_worker_pool_started",
                        lambda **_: pytest.fail("boot recovery tried to start a pool"))
    settings = {}
    monkeypatch.setattr(config, "load_settings", lambda **_kw: settings.copy())
    host = SimpleNamespace(_supervisor_thread=None, _bootstrap_ok=None, _supervisor_ready=threading.Event())
    return system, tx, metadata, settings, host


def _finalize(host, stop, *, ready=True):
    return server_boot._finish_assisted_or_smoke(host, update_merge.finalize_managed_update_on_boot,
                                                ready, stop, stop.is_set)[0]


def _pool_started(system, host):
    host._supervisor_thread, host._bootstrap_ok = threading.current_thread(), True
    system.workers.spawn_workers()  # the ordinary supervisor's boot, not the finalizer
    host._supervisor_ready.set()  # publish init_done, BEFORE the live tick


@pytest.mark.parametrize("scenario", ["settings", "init_before_tick", "healthy", "stop", "withdraw", "cap", "no_marker"])
def test_waits_for_the_exact_live_dispatch_without_spending_or_spawning(assisted_boot, monkeypatch, tmp_path, scenario):
    system, tx, metadata, settings, host = assisted_boot
    tx["phase"] = "materializing_assisted"
    tx["resolution_attempts"] = update_merge._ASSISTED_BOOT_ATTEMPT_CAP if scenario == "cap" else 0
    update_merge.write_update_tx(tx)
    marker = update_merge._update_tx_marker_path()
    original = marker.read_bytes()
    queue_path = str(system.queue.QUEUE_SNAPSHOT_PATH.absolute())
    restored = set()
    monkeypatch.setattr(queue_snapshot, "_RESTORED", restored)
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    rollback, projection, materialization = [], [], []
    monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot", lambda reason: rollback.append(reason) or (True, "restored"))
    monkeypatch.setattr(update_merge, "project_version_carriers", lambda *_a, **_kw: projection.append(1) or (True, "", ""))
    monkeypatch.setattr(update_merge, "live_unmerged_paths", lambda: [])
    monkeypatch.setattr(update_merge, "worktree_snapshot_tree", lambda _ref: ("projected-tree", ""))
    monkeypatch.setattr(update_merge, "materialize_assisted_merge_live",
                        lambda *_a, **_kw: materialization.append(1) or (True, "", "projected-tree"))
    if scenario == "no_marker":
        monkeypatch.setattr(update_merge, "_observe_assisted_checkout", lambda _tx: ("in_progress", "", []))

    def provider():
        settings["OPENROUTER_API_KEY"] = "synthetic-key"

    def restore():
        restored.add(queue_path)  # the restore publisher's outcome; the real queue reader consumes it
        _pool_started(system, host)

    actions = [provider, restore, queue_publication.tick_publisher_started]
    if scenario in ("init_before_tick", "healthy"):
        actions.pop(0)()
        actions.pop(0)()
    if scenario == "healthy":
        actions.pop(0)()
    elif scenario == "stop":
        actions = [lambda: write_task_result(tmp_path, "resolver", "cancelled", cancel_origin={"request_id": "owner-stop"})]
    elif scenario == "withdraw":
        actions = [lambda: update_merge.write_update_tx({**tx, "attempt_id": "another-update"})]
    elif scenario in ("cap", "no_marker"):
        actions = []  # stop the serving boot on its first wait, not the resolver
    steps = []

    class Stop(threading.Event):
        def wait(self, _timeout=None):
            steps.append(len(system.processes))
            assert marker.read_bytes() == original
            assert not rollback and not projection and not materialization
            assert not system.workers.PENDING and not system.workers.RUNNING
            assert not update_merge.authorized_assisted_task("resolver", metadata)
            assert not update_merge.managed_update_lock_held() and store_switch._HISTORY_HANDOFF.get() is None
            if actions:
                actions.pop(0)()
            else:
                assert scenario in ("cap", "no_marker"), "a ready assignment loop never resumed the transaction"
                self.set()
            return self.is_set()

    stop = Stop()
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    outcome = _finalize(host, stop)
    assert not actions
    if scenario == "stop":
        assert outcome["rolled_back"] and rollback == ["assisted_resolution_orphaned"]
        assert not system.processes and not system.workers.PENDING
    elif scenario == "withdraw":
        assert outcome["reason"] == "deferred_assisted_transaction_changed"
        assert update_merge.read_update_tx()["attempt_id"] == "another-update"
        assert not rollback and not system.processes
    elif scenario in ("cap", "no_marker"):
        assert outcome == {} and marker.read_bytes() == original and steps == [0]
        assert not rollback and not system.processes
    else:
        assert outcome == {"finalized": False, "resumed": True, "resolution_attempts": 1}
        assert projection == [1] and not materialization and not rollback
        current = update_merge.read_update_tx()
        assert current["attempt_id"] == "this-update" and current["resolver_submitted_id"] == "resolver"
        [row] = system.workers.PENDING
        assert update_merge.authorized_assisted_task(row["id"], row["metadata"]) == current
        system.workers.assign_tasks()
        assert system.launches[0].get_nowait()["id"] == "resolver"
        assert not system.workers.PENDING and len(system.processes) == 2
        assert steps == {"settings": [0, 0, 2], "init_before_tick": [2], "healthy": []}[scenario]


@pytest.mark.parametrize("owner_stop", [True, False], ids=["owner-stop", "shutdown"])
def test_terminal_arriving_at_enqueue_cannot_reissue_an_owner_stopped_resolver(assisted_boot, monkeypatch, tmp_path, owner_stop):
    from ouroboros import task_results

    system, tx, _, settings, host = assisted_boot
    settings["OPENROUTER_API_KEY"] = "synthetic-key"
    _pool_started(system, host)
    queue_publication.tick_publisher_started()
    tx.update(resolver_submitted_id="resolver", m0_tree="saved-tree")
    update_merge.write_update_tx(tx)
    write_task_result(tmp_path, "resolver", "running")
    read_result, seen, rolled_back = task_results.load_task_result, [], []

    def at_read(root, tid, **kw):
        if tid == "resolver" and kw.get("strict"):
            if len(seen) == 1:  # after assisted_owner_control and before enqueue could mint a fresh id
                stop_fields = {"cancel_origin": {"request_id": "owner-stop"}} if owner_stop else {}
                write_task_result(tmp_path, tid, "cancelled", **stop_fields)
            seen.append(tid)
        return read_result(root, tid, **kw)

    monkeypatch.setattr(task_results, "load_task_result", at_read)
    monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot",
                        lambda reason: rolled_back.append(reason) or (True, "restored"))
    stop = threading.Event()
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    result = _finalize(host, stop)
    assert len(seen) >= 2
    current = update_merge.read_update_tx()
    if owner_stop:
        assert result["rolled_back"] is True and rolled_back == ["assisted_resolution_orphaned"]
        assert current["task_id"] == current["resolver_submitted_id"] == "resolver"
        assert not system.workers.PENDING and not system.workers.RUNNING
    else:
        assert result["resumed"] is True and not rolled_back
        [row] = system.workers.PENDING
        assert current["task_id"] == row["id"] != "resolver"
        assert current["original_root_task_id"] == "resolver"


@pytest.mark.parametrize("phase", ["assisted_resolution", "committing_assisted"])
def test_waiting_resolver_updates_the_real_status_endpoint_without_an_attempt(assisted_boot, monkeypatch, tmp_path, phase):
    from ouroboros import server_process, settings_tier_boot as tier_boot, update_letter
    from ouroboros.gateway import update_progress
    from ouroboros.gateway.owner_settings import _owner_update_settings

    system, tx, _, settings, host = assisted_boot
    tx.update(phase=phase, m0_tree="saved-tree")
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: tx["pre_update_sha"])
    monkeypatch.setattr(tier_boot, "_previous_reader_binds_tiers", lambda _repo, _revision, **_kw: True)
    update_merge.write_update_tx(tx)
    marker = update_merge._update_tx_marker_path()
    original = marker.read_bytes()
    for field, value in (("_current", {}), ("_boot_owner", None), ("_boot_settled", threading.Event()),
                         ("_boot_deferred", [])):
        monkeypatch.setattr(update_progress, field, value)
    path = tmp_path / "settings.json"
    path.write_text('{"TOTAL_BUDGET": 23}', encoding="utf-8")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(tier_boot, "_pending", None)
    monkeypatch.setattr(update_progress, "notify_changed", lambda: None)
    monkeypatch.setattr(update_progress, "_read_saved", lambda: ("absent", {}))
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda **_kw: {"managed": True})
    monkeypatch.setattr(update_letter, "runtime_status", lambda status: status)
    monkeypatch.setattr(update_letter, "project_letter_for_panel", lambda _status: None)

    def get_status():
        reply = asyncio.run(system.control.api_update_status(None))
        assert reply.status_code == 200
        return json.loads(reply.body)

    waiting = []

    class Stop(threading.Event):
        def wait(self, _timeout=None):
            status = get_status()
            assert status["boot_deferred"] is True and status["update_progress"] == {}
            assert status["update_tx"]["attempt_id"] == tx["attempt_id"] and marker.read_bytes() == original
            assert not system.workers.PENDING
            waiting.append(status.get("boot_waiting"))
            if len(waiting) == 1:
                assert waiting == ["assisted_provider"]
                with monkeypatch.context() as mismatch:
                    mismatch.setattr(update_merge, "active_update_tx", lambda: {**tx, "task_id": "another-resolver"})
                    assert "boot_waiting" not in get_status()
                _owner_update_settings(lambda current: {**current, "OPENROUTER_API_KEY": "synthetic-key"},
                                       authored_keys=("OPENROUTER_API_KEY",))
                written = json.loads(path.read_bytes())
                assert written["OPENROUTER_API_KEY"] == "synthetic-key" and written["TOTAL_BUDGET"] == 23
                settings.update(written)
            elif len(waiting) == 2:
                assert waiting[-1] == "assisted_dispatch"
                _pool_started(system, host)
                queue_publication.tick_publisher_started()
            else:
                pytest.fail("the ready resolver did not leave its wait")
            return False

    stop = Stop()
    server_boot.begin_settings_tier_boot(tmp_path, stop)
    update_progress.finalizer_started(stop)
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    assert _finalize(host, stop)["resumed"] is True
    assert waiting == ["assisted_provider", "assisted_dispatch"]
    assert "boot_waiting" not in get_status()
    assert [row["id"] for row in system.workers.PENDING] == ["resolver"]


@pytest.mark.parametrize("at_deadline", ["missing", "late", "pause", "stop"])
def test_only_the_saved_resolver_slot_has_a_readiness_deadline(assisted_boot, monkeypatch, tmp_path, at_deadline):
    system, tx, metadata, settings, host = assisted_boot
    marker = update_merge._update_tx_marker_path()
    merge_head = marker.with_name("MERGE_HEAD")
    merge_head.write_bytes((tx["target_sha"] + "\n").encode())
    kept = marker.read_bytes(), merge_head.read_bytes()
    clock, rollback = [0.0], []
    monkeypatch.setattr(update_recovery, "monotonic", lambda: clock[0], raising=False)
    monkeypatch.setattr(update_merge, "rollback_managed_update_on_boot", lambda reason: rollback.append(reason) or (True, "stopped"))
    _pool_started(system, host)
    queue_publication.tick_publisher_started()
    slot = system.workers.WORKERS[1]
    identity = slot.ready_identity
    slot.ready_identity = None
    if at_deadline != "late":
        slot.proc.alive = False
    waits = []

    class Stop(threading.Event):
        def wait(self, _timeout=None):
            assert not update_merge.managed_update_lock_held() and store_switch._HISTORY_HANDOFF.get() is None
            assert marker.read_bytes() == kept[0] and not system.workers.PENDING
            waits.append(clock[0])
            if len(waits) == 1:
                clock[0] += WORKER_READY_CEILING_SEC + 1  # elapsed without a provider does not count
                settings["OPENROUTER_API_KEY"] = "synthetic-key"
            elif len(waits) == 2:
                clock[0] += WORKER_READY_CEILING_SEC - 1 if at_deadline == "late" else WORKER_READY_CEILING_SEC + 1
                if at_deadline == "late":
                    slot.ready_identity = identity
                elif at_deadline == "pause":
                    write_task_result(tmp_path, "resolver", "running")
                    install_fence(tmp_path, "resolver", request_id="pause-at-slot-deadline")
                elif at_deadline == "stop":
                    write_task_result(tmp_path, "resolver", "cancelled", cancel_origin={"request_id": "stop-at-slot-deadline"})
            else:
                pytest.fail("the ready assignment loop did not decide the missing slot")
            return False

    stop = Stop()
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    result = _finalize(host, stop)
    assert waits == [0, WORKER_READY_CEILING_SEC + 1] and len(system.processes) == 2
    assert merge_head.read_bytes() == kept[1]
    if at_deadline == "late":
        assert result["resumed"] and result["resolution_attempts"] == 1
        system.workers.assign_tasks()
        system.workers.assign_tasks()
        commands, = system.launches
        assert commands.get_nowait()["id"] == "resolver" and commands.empty()
    elif at_deadline == "pause":
        assert result["reason"] == "assisted_precommit_paused" and not system.workers.PENDING
        assert not update_merge.read_update_tx().get("resolution_attempts")
    elif at_deadline == "stop":
        assert result["rolled_back"] and rollback == ["assisted_resolution_orphaned"]
        assert not system.workers.PENDING
    else:
        assert result["reason"] == "unknown_assisted_state" and marker.read_bytes() == kept[0]
        monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda **_kw: {"check_ok": None})
        status = system.control._managed_update_payload(fetch=False, include_tags=False)
        assert status["update_tx"]["assisted_recovery_held"] is True
        assert not update_merge.authorized_assisted_task("resolver", metadata) and not system.workers.PENDING
    assert len(rollback) == (at_deadline == "stop")


def test_provider_appearing_after_an_owner_read_failure_requires_a_fresh_control(assisted_boot, monkeypatch, tmp_path):
    system, _, _, settings, host = assisted_boot
    _pool_started(system, host)
    queue_publication.tick_publisher_started()
    write_task_result(tmp_path, "resolver", "running")
    install_fence(tmp_path, "resolver", request_id="pause-during-providerless-boot")
    control, reads = update_merge.assisted_owner_control, []

    def read_control(*args):
        reads.append(1)
        if len(reads) == 1:
            raise OSError(errno.EIO, "owner control unreadable")
        return control(*args)

    provider_ready = server_runtime.has_startup_ready_provider

    def provider_at_boundary(cfg):
        before = provider_ready(cfg)
        settings["OPENROUTER_API_KEY"] = "synthetic-key"
        return before

    monkeypatch.setattr(update_merge, "assisted_owner_control", read_control)
    monkeypatch.setattr(server_runtime, "has_startup_ready_provider", provider_at_boundary)
    stop = threading.Event()
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    assert _finalize(host, stop)["reason"] == "assisted_precommit_paused"
    assert reads == [1, 1] and not system.workers.PENDING
    assert not update_merge.read_update_tx().get("resolution_attempts")


@pytest.mark.parametrize("failures", [1, 2])
def test_marker_io_failure_on_locked_recheck_is_not_a_replacement(assisted_boot, monkeypatch, failures):
    system, tx, metadata, settings, host = assisted_boot
    marker = update_merge._update_tx_marker_path()
    original, read_text = marker.read_bytes(), type(marker).read_text
    remaining = []

    def read(path, *args, **kwargs):
        if path == marker and remaining and update_merge.managed_update_lock_held():
            remaining.pop()
            raise OSError(errno.EIO, "update transaction unreadable")
        return read_text(path, *args, **kwargs)

    class Stop(threading.Event):
        def wait(self, _timeout=None):
            assert not settings, "the ready loop should not need another wait"
            settings["OPENROUTER_API_KEY"] = "synthetic-key"
            _pool_started(system, host)
            queue_publication.tick_publisher_started()
            remaining.extend(range(failures))
            return False

    monkeypatch.setattr(type(marker), "read_text", read)
    monkeypatch.setattr(update_merge, "quarantine_corrupt_update_tx_marker", lambda: pytest.fail("must keep the tx"))
    stop = Stop()
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    result = _finalize(host, stop)
    assert not remaining and update_merge.read_update_tx()["attempt_id"] == tx["attempt_id"]
    if failures == 1:
        assert result["resumed"] and result["resolution_attempts"] == 1
        system.workers.assign_tasks()
        commands, = system.launches
        assert commands.get_nowait()["id"] == "resolver" and commands.empty()
    else:
        assert result["reason"] == "unknown_assisted_state" and marker.read_bytes() == original
        current = update_merge.read_update_tx()
        assert update_merge.assisted_recovery_held(current)
        assert not update_merge.assisted_recovery_held({**current, "attempt_id": "different-update"})
        assert not update_merge.authorized_assisted_task("resolver", metadata) and not system.workers.PENDING


@pytest.mark.parametrize("failures", [1, 2], ids=["once", "still-unreadable"])
def test_initial_locked_read_cannot_quarantine_a_valid_marker_without_merge_head(assisted_boot, monkeypatch, failures):
    system, tx, _, _, host = assisted_boot
    tx["phase"] = "materializing_assisted"
    update_merge.write_update_tx(tx)
    marker = update_merge._update_tx_marker_path()
    assert not marker.with_name("MERGE_HEAD").exists()
    original, read_text, remaining = marker.read_bytes(), type(marker).read_text, [True] * failures
    waited = []

    def read(path, *args, **kwargs):
        if path == marker and remaining and update_merge.managed_update_lock_held():
            remaining.pop()
            raise OSError(errno.EIO, "first locked marker read unavailable")
        return read_text(path, *args, **kwargs)

    class Stop(threading.Event):
        def wait(self, _timeout=None):
            waited.append(True)
            assert marker.read_bytes() == original
            self.set()
            return True

    monkeypatch.setattr(type(marker), "read_text", read)
    monkeypatch.setattr(update_merge, "_observe_assisted_checkout", lambda _tx: ("in_progress", "", []))
    stop = Stop()
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    result = _finalize(host, stop)
    assert not remaining and marker.read_bytes() == original and not system.workers.PENDING
    assert not list(marker.parent.glob(marker.name + ".corrupt-*"))
    if failures == 1:
        assert result == {} and waited == [True]  # it reached the real deferred dispatch path
    else:
        assert "unreadable tx marker" in result["reason"] and not waited


@pytest.mark.parametrize("boundary", ["precommit_pause", "postcommit_pause", "enqueue"])
def test_retired_lifespan_cannot_grant_saved_resolver_to_its_successor(assisted_boot, monkeypatch, tmp_path, boundary):
    from ouroboros import task_results

    system, tx, metadata, settings, host = assisted_boot
    old, current = threading.Event(), threading.Event()
    settings["OPENROUTER_API_KEY"] = "synthetic-key"
    _pool_started(system, host)
    queue_publication.tick_publisher_started()
    if boundary != "enqueue":
        write_task_result(tmp_path, "resolver", "running")
        install_fence(tmp_path, "resolver", request_id="owner-paused")
    update_merge.set_assisted_admission_generation(serving=True, body_stop=old)
    retired = []

    def replace_lifespan():
        if not retired:
            old.set()
            update_merge.set_assisted_admission_generation(serving=True, body_stop=current)
            retired.append(True)

    if boundary == "postcommit_pause":
        tx.update(phase="committing_assisted", merge_commit="d" * 40,
                  postcommit_resume={"post_fingerprint": {"binding": {"tree_sha": "e" * 40}}})
        update_merge.write_update_tx(tx)
        monkeypatch.setattr(update_merge, "_observe_assisted_checkout", lambda _tx: ("committed", "", []))

        def paused_read(command):
            if command[-1].endswith("^{tree}"):
                replace_lifespan()
                return 0, "e" * 40, ""
            return 0, tx["merge_commit"], ""

        monkeypatch.setattr(git_ops, "rescue_git_capture", paused_read)
    elif boundary == "precommit_pause":
        original = update_merge.assisted_owner_control
        monkeypatch.setattr(update_merge, "assisted_owner_control", lambda *a: replace_lifespan() or original(*a))
    else:
        # Retire A inside enqueue's own prior-result read, AFTER the boot proved eligibility and wrote its spend.
        original = task_results.load_task_result
        reads = []

        def prior(root, tid, **kw):
            if tid == "resolver" and kw.get("strict"):
                reads.append(tid)
                if len(reads) == 2:
                    replace_lifespan()
            return original(root, tid, **kw)

        monkeypatch.setattr(task_results, "load_task_result", prior)

    _finalize(host, old)
    assert retired and not system.workers.PENDING
    assert not update_merge.authorized_assisted_task("resolver", metadata)
    result = _finalize(host, current)
    assert update_merge.authorized_assisted_task("resolver", metadata)
    if boundary == "enqueue":
        assert result["resumed"] and [row["id"] for row in system.workers.PENDING] == ["resolver"]
    else:
        assert result["reason"] == ("assisted_postcommit_paused" if boundary.startswith("post") else "assisted_precommit_paused")
        assert not system.workers.PENDING


def test_providerless_nonassisted_smoke_does_not_wait_for_dispatch(assisted_boot, monkeypatch):
    system, tx, _, _, host = assisted_boot
    update_merge.write_update_tx({**tx, "phase": "pending_boot_smoke"})
    monkeypatch.setattr(update_merge, "_finalize_pending_boot_smoke", lambda _tx, ready: {"finalized": ready, "smoke": True})
    stop = threading.Event()
    update_merge.set_assisted_admission_generation(serving=True, body_stop=stop)
    assert _finalize(host, stop) == {"finalized": True, "smoke": True}
    assert not system.processes and not system.workers.PENDING
