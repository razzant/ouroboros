"""Serve first, admit the dialogue before repairs, phases instead of timers.

The lifespan yields before any data-, extension- or child-proportional work; those run as
named steps of the boot coordinator while ``/api/health`` already answers with the ``boot``
document. The chat bridge is published at the store's publication, so an owner message is
accepted durably while the supervisor is still recovering, and a pooled task start still
waits for ``tasks_ready``. The supervisor's first tick waits for the extensions' subscribers
through an explicit event, not by blocking HTTP.
"""

from __future__ import annotations

import errno
import json
import os
import threading
import time

import pytest


CONTRACT_KEYS = {"phase", "since", "dialogue_ready", "tasks_ready", "steps", "jobs", "error", "supervisor_load"}


def _wait(predicate, timeout=20.0, *, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


# --- the document ---------------------------------------------------------------------------

def test_the_boot_document_is_the_shared_contract_and_its_phases_follow_the_facts():
    from ouroboros.server_liveness import BootDocument

    doc = BootDocument()
    first = doc.snapshot()
    assert set(first) == CONTRACT_KEYS and first["phase"] == "starting" and first["steps"] == [] and first["jobs"] == {}
    doc.serving()
    assert doc.snapshot()["phase"] == "serving"
    with doc.step("one"):
        running = doc.snapshot()["steps"]
        assert running == [{"name": "one", "state": "running", "started_at": running[0]["started_at"], "ended_at": None, "error": None}]
    with pytest.raises(RuntimeError):
        with doc.step("two"):
            raise RuntimeError("boom")
    steps = {row["name"]: row for row in doc.snapshot()["steps"]}
    assert steps["one"]["state"] == "done" and steps["one"]["ended_at"]
    assert steps["two"] == {**steps["two"], "state": "failed", "error": "RuntimeError: boom"}, "a failed step keeps its error"
    assert doc.snapshot()["phase"] == "serving", "a fail-soft step does not fail the phase"
    doc.steps_done()
    assert doc.snapshot()["phase"] == "serving", "steps alone are not readiness"
    assert doc.snapshot(supervisor_done=True, tasks_ready=True)["phase"] == "ready"
    assert doc.snapshot(supervisor_done=True, supervisor_error="Supervisor init failed: x")["phase"] == "failed"
    doc.dialogue_ready()
    doc.fail("current-facts store not published: failed")
    final = doc.snapshot(supervisor_done=True)
    assert final["phase"] == "failed" and final["error"].startswith("current-facts store") and final["dialogue_ready"] is True
    doc.reset()
    assert doc.snapshot()["phase"] == "starting" and doc.snapshot()["error"] is None


def test_job_facts_read_nothing_from_an_unpublished_or_absent_store(tmp_path):
    from ouroboros import maintenance_jobs, store
    from ouroboros.server_liveness import job_facts

    assert job_facts(tmp_path / "nowhere") == {}
    root = tmp_path / "root"
    root.mkdir()
    maintenance_jobs.record(root, "legacy_reconcile", state="running", done=3, total=10)
    recorded = {"state": "running", "done": 3, "total": 10}
    assert job_facts(root)["legacy_reconcile"] == recorded  # beside the store's own import job
    store.begin_import(root)  # the import window: a read must neither wait nor import
    try:
        assert job_facts(root).get("legacy_reconcile", recorded) == recorded
    finally:
        store.end_import(root)


def test_the_coordinator_records_every_step_and_stops_between_steps_only():
    from ouroboros.server_liveness import BootDocument, run_boot_steps

    doc, stop, order = BootDocument(), threading.Event(), []
    doc.serving()

    def failing():
        order.append("b")
        raise ValueError("bad")

    run_boot_steps([("a", lambda: order.append("a")), ("b", failing), ("c", lambda: order.append("c"))], stop=stop.is_set, document=doc)
    assert order == ["a", "b", "c"], "a failed step never hides the next one"
    states = {row["name"]: (row["state"], row["error"]) for row in doc.snapshot()["steps"]}
    assert states == {"a": ("done", None), "b": ("failed", "ValueError: bad"), "c": ("done", None)}
    assert doc.snapshot(supervisor_done=True)["phase"] == "ready"

    doc, order = BootDocument(), []
    doc.serving()
    run_boot_steps([("a", lambda: (order.append("a"), stop.set())), ("b", lambda: order.append("b"))], stop=stop.is_set, document=doc)
    assert order == ["a"], "a stop set during a step ends the walk before the next step"
    assert doc.snapshot(supervisor_done=True)["phase"] == "serving", "a stopped boot never claims its steps are done"


# --- the lifespan ---------------------------------------------------------------------------


def test_real_ui_assets_survive_same_process_child_pressure(boot_app, monkeypatch):
    """Actual routes and StaticFiles worker-thread path, not a replacement HTML app."""
    import os
    import pathlib
    import subprocess
    import sys
    import time
    from starlette.testclient import TestClient
    from ouroboros import platform_layer
    from ouroboros.tools import shell_process as sp
    from tests._shared import wait_test_child_stop

    if os.name == "nt":
        pytest.skip("real POSIX retained leaders; Windows Job tests cover that platform")
    srv, _root = boot_app
    owned = []
    stylesheet = pathlib.Path(__file__).resolve().parents[1] / "web" / "style.css"

    def check(client):
        page = client.get("/")
        assert page.status_code == 200 and "style.css" in page.text
        css = client.get("/static/style.css")
        assert css.status_code == 200 and css.content == stylesheet.read_bytes() and css.content

    with TestClient(srv.app) as client:
        check(client)
        try:
            for _ in range(32):
                with sp.tracked_start() as publish:
                    proc = publish(sp.contained_popen(subprocess.Popen,
                        ["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!; exit 7"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True))
                child = int(proc.stdout.readline())
                owned.append((proc, child))
                assert proc.wait(timeout=5) == 7
                assert not sp.retire_tracked(proc)  # each root leaves a live descendant
            check(client)
            for proc, child in owned:
                platform_layer.request_process_tree_kill(proc)
                assert wait_test_child_stop(child, timeout_sec=5)["child_stopped"]
            # The new launch is in this application process, not a remote test controller.
            deadline = time.monotonic() + 5
            while True:
                assert sp._tracked_subprocess_run([sys.executable, "-c", "pass"], timeout=5).returncode == 0
                if not sys.platform.startswith("linux") or all(proc not in sp._active_subprocesses for proc, _ in owned):
                    break
                assert time.monotonic() < deadline, "spawn retries did not retire quiet trees"
            if sys.platform.startswith("linux"):
                for proc, _ in owned:
                    assert proc not in sp._active_subprocesses and proc.wait() == 7
                    with pytest.raises(ChildProcessError):
                        platform_layer.observe_child_exit(proc.pid)
            check(client)
        finally:
            for proc, child in owned:
                platform_layer.request_process_tree_kill(proc)
                assert wait_test_child_stop(child, timeout_sec=5)["child_stopped"]
                assert sp.retire_tracked(proc)
                proc.stdout.close()
                proc.stderr.close()


@pytest.fixture
def native_head_start():
    """The real ``server_boot.prepare_event_queue``, read before ``boot_app`` replaces it."""
    from ouroboros import server_boot

    return server_boot.prepare_event_queue


@pytest.fixture
def native_boot_update():
    """The real ``server._boot_managed_update_tasks``, read before ``boot_app`` replaces it."""
    import server as srv

    return srv._boot_managed_update_tasks


@pytest.fixture
def boot_app(tmp_path, monkeypatch, request, native_head_start, native_boot_update):
    """The real ASGI app on a temp root, the lifespan's patch helper of the extension tests.

    Its supervisor is each test's stand-in, so a provider-ready lifespan here starts no native event-bus
    manager the stand-in would never use: a test of that transport restores ``native_head_start``. Each
    lifespan begins with no earlier head start to wait for, and leaves none behind."""
    import server as srv
    from tests.test_extensions_api import _patch_lifespan_for_drive_root_test

    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    srv.app.app.state.drive_root = drive_root
    srv.app.app.state.repo_dir = tmp_path / "repo"
    _patch_lifespan_for_drive_root_test(monkeypatch, srv, {}, request)
    monkeypatch.setattr(srv, "_boot_managed_update_tasks", lambda *_: None)
    monkeypatch.setattr("ouroboros.config.get_skills_repo_path", lambda: "")
    monkeypatch.setattr(srv.server_boot, "prepare_event_queue", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv.server_boot, "_head_start", None)
    return srv, drive_root


def _health(client):
    response = client.get("/api/health")
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("ui_choice", ["none", "custom"])
def test_interrupted_reset_serves_recovery_without_opening_the_old_profile(boot_app, monkeypatch, ui_choice, tmp_path):
    from starlette.testclient import TestClient

    from ouroboros import server_liveness
    from ouroboros.gateway import onboarding_host
    from ouroboros.server_liveness import boot_notice
    from supervisor.state_initialization import mark_pending

    srv, root = boot_app
    # The held lifespan writes via server.BOOT; the gateway reads via server_liveness.BOOT.
    # Keep this generation's failed boot out of later fixtures that do not start a lifespan.
    document = server_liveness.BootDocument()
    monkeypatch.setattr(srv, "BOOT", document)
    monkeypatch.setattr(server_liveness, "BOOT", document)
    # A synthetic receipt-less witness, without invoking any Reset action.
    mark_pending(root, origin="owner_reset")
    custom = tmp_path / "custom-ui"
    custom.mkdir()
    (custom / "index.html").write_text("<html><body>saved custom recovery UI</body></html>", encoding="utf-8")
    selected = "none" if ui_choice == "none" else str(custom)
    loads = []

    def read_settings(**kwargs):
        loads.append(kwargs)
        return {"OUROBOROS_UI_DIR": selected}

    monkeypatch.setattr(srv, "load_settings", read_settings)
    applied = []
    real_apply = srv.served_ui.apply
    monkeypatch.setattr(srv.served_ui, "apply",
                        lambda app, settings: applied.append(settings) or real_apply(app, settings))
    monkeypatch.setattr(srv, "admit_data_root", lambda path: None)
    monkeypatch.setattr(srv.server_boot, "prepare_process_scope", lambda path: None)
    monkeypatch.setattr(srv.store_switch, "start", lambda *a, **kw: pytest.fail("opened the old store"))
    monkeypatch.setattr(onboarding_host, "_live_setup", lambda *a: pytest.fail("opened first-run setup"))
    # The held boot still retries the previous generation's stops, as every start does; a double stands in here.
    retried, retry_ran = [], threading.Event()
    monkeypatch.setattr(srv.server_boot, "_retry_previous_stops", lambda path: (retried.append(path), retry_ran.set()))

    with TestClient(srv.app) as client:
        boot = _health(client)["boot"]
        reason = boot["error"]
        assert boot["phase"] == "failed" and not boot["dialogue_ready"] and not boot["tasks_ready"]
        assert "Reset was interrupted" in reason and "Settings → Host computer → About" in reason
        assert retry_ran.wait(5) and retried == [root]
        response = client.get("/api/onboarding")
        assert response.status_code == 409
        assert response.json()["reason_code"] == "reset_interrupted" and response.json()["error"] == reason
        response = client.get("/onboarding", follow_redirects=False)
        assert response.status_code == 303 and response.headers["location"] == "/"
        for path in ("/api/onboarding/bootstrap",):
            response = client.get(path)
            assert response.status_code == 409
            assert response.json()["reason_code"] == "reset_interrupted" and response.json()["error"] == reason
        for path in ("/api/settings", "/api/onboarding/complete",
                     "/api/onboarding/subagents/preview", "/api/onboarding/model-catalog"):
            response = client.post(path, json={})
            assert response.status_code == 409, (path, response.text)
            assert response.json()["reason_code"] == "reset_interrupted" and response.json()["error"] == reason
            assert response.json()["saved"] is False and response.json()["code"] == "reset_interrupted"
        assert not (root / "settings.json").exists(), "a held boot authored no replacement profile"
        assert client.get("/api/reset").json()["status"] == "interrupted"
        text, said = boot_notice(srv.app.app.state)
        assert reason in text and "not saved" in text and said["notice"]["code"] == "boot_held_reset"
        # The held boot applies exactly one read-only UI choice, even a disabled or custom main interface.
        assert loads == [{}], "the held boot requests no settings migration"
        assert applied == [{"OUROBOROS_UI_DIR": selected}]
        page = client.get("/")
        if ui_choice == "none":
            assert page.status_code == 404 and "No main interface is served here" in page.text
        else:
            assert page.status_code == 200 and "saved custom recovery UI" in page.text
    srv.served_ui.apply(srv.app.app, {})  # leave the shared ASGI fixture on its builtin selection


def test_a_boot_held_for_reset_retries_the_previous_stops_through_their_owners(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown, process_custody, server_boot
    from ouroboros.claudexor_daemon import CUSTODY_PURPOSE

    # Passive doubles of the two owners every start calls first: no record is read and no process is signalled.
    calls = []
    monkeypatch.setattr(owned_shutdown, "finish_unconfirmed_stops", lambda root: calls.append(("stops", root)))
    monkeypatch.setattr(process_custody, "reap_orphaned_processes",
                        lambda root, **how: calls.append(("ledger", root, how)) or [])
    server_boot._retry_previous_stops(tmp_path)
    # No task runs in a held boot, and the installation's own engine daemon is never among what ends.
    assert calls == [("stops", tmp_path),
                     ("ledger", tmp_path, {"running_task_ids": set(), "retained_purposes": {CUSTODY_PURPOSE}})]


def test_refused_restart_receipt_remains_refused_across_lifespan_reentry(boot_app, monkeypatch):
    """No Uvicorn or providers: the real lifespan must not cross its pre-serve boundary the second time."""
    import asyncio
    import os

    from ouroboros import delegate_recovery as dr, process_scope, remote_stops, server_entrypoint, server_liveness
    from ouroboros.delegate_restart_records import active_path
    from supervisor.restart_retention import prepare_restart_returns
    from tests.test_saved_queue_custody import _unreadable

    srv, root = boot_app
    monkeypatch.setattr(srv, "BOOT", server_liveness.BootDocument())
    monkeypatch.setattr(srv, "_supervisor_ready", threading.Event())
    monkeypatch.setattr(srv, "_extensions_ready", threading.Event())
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    prepare_restart_returns(root, {}, [], transaction_id="receipt")
    assert dr.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)
    (root / "state/panic_stop.flag").write_bytes(b"panic")
    events = []
    monkeypatch.setattr(process_scope, "initialize_installation_scope", lambda root: events.append("saved panic"))
    monkeypatch.setattr(remote_stops, "close_forwards", lambda root: events.append("local forwards") or {})
    monkeypatch.setattr(srv, "load_settings", lambda **kw: pytest.fail("the refused entry may not reach settings"))

    async def entry():
        with pytest.raises(server_entrypoint.ServerAdmissionRefused, match="Restart return could not be received"):
            async with srv.lifespan(srv.app.app):
                pytest.fail("lifespan should not yield")

    server_entrypoint.release_admission_for_tests()
    try:
        with monkeypatch.context() as fault:
            _unreadable(fault, active_path(root))
            asyncio.run(entry())
        asyncio.run(entry())  # the files read now, but this is not a newly admitted process
        assert events == ["saved panic", "local forwards"]
        assert dr.active_restart_transaction(root)["status"] == "normal_exit_acknowledged"
        server_entrypoint.release_admission_for_tests()
        assert server_entrypoint.admit_data_root(root, wait_sec=0)
        srv.server_boot.prepare_process_scope(root)  # new admission, with both local Panic duties still in front
        assert events == ["saved panic", "local forwards"] * 2
        assert dr.active_restart_transaction(root)["status"] == "return_bound"
    finally:
        server_entrypoint.release_admission_for_tests()


def _ready_supervisor(srv) -> bool:
    """A supervisor whose init ended at once: the readiness latches the real one sets."""
    srv._supervisor_ready.set()
    srv._supervisor_init_done.set()
    return True


@pytest.mark.parametrize("operator", [False, True], ids=["old-projection", "headless-operator"])
def test_first_start_starter_and_wizard_agree_on_effective_provider_access(boot_app, monkeypatch, operator):
    """Drive the lifespan's skills step without starting the other boot services or any provider."""
    from starlette.testclient import TestClient

    from ouroboros import config, server_runtime, skill_starter
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV, PROJECTED_PROPOSALS_ENV

    srv, root = boot_app
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    monkeypatch.delenv(PROJECTED_SETTINGS_ENV, raising=False)
    monkeypatch.delenv(PROJECTED_PROPOSALS_ENV, raising=False)
    key, value = "OPENAI_COMPATIBLE_BASE_URL", "https://headless-catalog.example.invalid/v1"
    if not operator:
        projected = {}
        config.apply_settings_to_env({key: value}, environ=projected)
        monkeypatch.setenv(PROJECTED_SETTINGS_ENV, projected[PROJECTED_SETTINGS_ENV])
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(srv, "load_settings", config.load_settings)
    monkeypatch.setattr(srv, "apply_runtime_provider_defaults", server_runtime.apply_runtime_provider_defaults)
    monkeypatch.setattr(srv, "_apply_settings_to_env", config.apply_settings_to_env)
    monkeypatch.setattr(srv, "has_startup_ready_provider", server_runtime.has_startup_ready_provider)
    monkeypatch.setattr(srv.store_switch, "start", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv.store_switch, "when_ready", lambda *_a: None)
    monkeypatch.setattr(srv, "start_boot_coordinator", lambda steps, *, stop: dict(steps)["skills"]())
    monkeypatch.setattr("ouroboros.skill_install_record.convert_legacy_records", lambda _root: None)
    monkeypatch.setattr("ouroboros.skill_source_install.settle_pending_updates_at_startup", lambda _root: None)
    monkeypatch.setattr("ouroboros.onboarding_connections.settle_later", lambda _root: None)
    scheduled = []
    monkeypatch.setattr(skill_starter, "schedule_starter",
                        lambda _root, ids, *, origin, repo_dir=None: scheduled.append((ids, origin)))
    with TestClient(srv.app) as client:
        setup = client.get("/api/onboarding/bootstrap").json()
        assert setup["ready"] is operator
        assert scheduled == ([(None, "first_start")] if operator else [])
        assert not config.SETTINGS_PATH.exists()


def test_health_answers_with_the_phase_while_slow_boot_steps_still_run(boot_app, monkeypatch):
    from starlette.testclient import TestClient

    from ouroboros import extension_loader

    srv, drive_root = boot_app
    stops_release, stops_entered = threading.Event(), threading.Event()
    reload_release, reload_entered = threading.Event(), threading.Event()
    early_coordinator_step = threading.Event()
    step_started = srv.BOOT.step_started
    usage_boot = []
    migrate = srv.usage_store.migrate_from_journal
    test_thread, boot_stopping = threading.current_thread(), srv._boot_stopping

    def observe_step(name):
        # The store publication callback may cut over the dialogue independently.
        if name not in {"owned_stops", "dialogue_cutover"} and not stops_release.is_set():
            early_coordinator_step.set()
        step_started(name)

    def slow_stops(_root):
        stops_entered.set()
        assert stops_release.wait(30)
        return {"retried": 0}

    def slow_reload(_root, _reader, *, repo_path=None):
        reload_entered.set()
        assert reload_release.wait(30)
        return {}

    def observe_usage(root, **kwargs):
        if kwargs.get("initialize_journal"):
            usage_boot.append((root, kwargs.get("stop_requested")))
        return migrate(root, **kwargs)

    def sample_with_global_stop(stopping, value):
        # Only this synchronous probe sees the override; boot threads keep the real predicate.
        def test_stop(*, include_restart=True):
            if threading.current_thread() is test_thread:
                return value
            return boot_stopping(include_restart=include_restart)

        with monkeypatch.context() as controls:
            controls.setattr(srv, "_boot_stopping", test_stop)
            return stopping()

    monkeypatch.setattr(srv.BOOT, "step_started", observe_step)
    monkeypatch.setattr(srv, "finish_unconfirmed_stops", slow_stops)
    monkeypatch.setattr(extension_loader, "reload_all", slow_reload)
    monkeypatch.setattr(srv.usage_store, "migrate_from_journal", observe_usage)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", lambda _settings: _ready_supervisor(srv))
    try:
        with TestClient(srv.app) as client:
            assert stops_entered.wait(10), "the boot coordinator runs the first step"
            body = _health(client)
            boot = body["boot"]
            assert set(boot) == CONTRACT_KEYS and body["status"] == "ok" and body["runtime_version"]
            assert boot["phase"] == "serving" and boot["error"] is None
            coordinator_steps = [row for row in boot["steps"] if row["name"] != "dialogue_cutover"]
            assert [row["name"] for row in coordinator_steps] == ["owned_stops"]
            assert coordinator_steps[0]["state"] == "running" and coordinator_steps[0]["ended_at"] is None
            assert boot["tasks_ready"] is False
            stops_release.set()
            assert reload_entered.wait(10), "the steps run in order up to the extension reload"
            # The store publishes on its own thread: the dialogue opens while the reload still runs.
            boot = _wait(lambda: (b := _health(client)["boot"])["dialogue_ready"] and b, what="dialogue_ready during the reload")
            states = {row["name"]: row["state"] for row in boot["steps"]}
            assert states["owned_stops"] == "done" and states["extensions"] == "running"
            assert states["usage_store"] == "done"
            assert boot["phase"] == "serving", "the dialogue opened at the store's publication, before the slow steps ended"
            assert boot["tasks_ready"] is False, "readiness waits for the extensions (the first tick's subscribers)"
            reload_release.set()
            final = _wait(lambda: (b := _health(client)["boot"])["phase"] == "ready" and b, what="phase ready")
            assert not early_coordinator_step.is_set(), "a later step started while owned_stops was held"
            states = {row["name"]: row["state"] for row in final["steps"]}
            assert states["extensions"] == "done" and states["store"] == "done" and states["supervisor_outcome"] == "done"
            assert final["tasks_ready"] is True and final["dialogue_ready"] is True
            state = client.get("/api/state").json()
            assert state["supervisor_ready"] is True and state["boot"]["phase"] == "ready"
            [(usage_root, stopping)] = usage_boot
            assert usage_root == drive_root and callable(stopping) and stopping() is False
            assert sample_with_global_stop(stopping, True) is True
        # The callback keeps its own lifespan's stop after the global generation is cleared.
        assert srv._body_stop is None
        assert sample_with_global_stop(stopping, False) is True
    finally:
        stops_release.set()
        reload_release.set()


@pytest.mark.parametrize("stop_kind", ["panic", "exit_signal", "body_stop"])
def test_a_stop_latched_during_usage_preparation_bars_later_boot_steps(boot_app, monkeypatch, stop_kind):
    from starlette.testclient import TestClient

    from ouroboros import server_control, server_liveness

    srv, drive_root = boot_app
    monkeypatch.setattr(srv, "_exit_signalled", threading.Event())
    monkeypatch.setattr(srv.store_switch, "start", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv.store_switch, "when_ready", lambda *_a: None)
    observations, later = [], []

    def exercise(steps, *, stop):
        # The real coordinator sees the real lifespan stop predicate; later steps record
        # attempted admission instead of starting any process or service.
        names = [name for name, _ in steps]
        successors = [(name, lambda name=name: later.append(name))
                      for name in names[names.index("usage_store") + 1:]]
        assert "services" in dict(successors) and "extensions" in dict(successors)
        with monkeypatch.context() as latch:
            latch.setattr(server_control, "_restart_stop_requested", False)

            def interrupted(root, *, initialize_journal, stop_requested):
                observations.append((root, initialize_journal, stop_requested()))
                assert not srv._body_stop.is_set(), "the ASGI lifespan is still serving"
                if stop_kind == "panic":
                    latch.setattr(server_control, "_restart_stop_requested", True)
                elif stop_kind == "exit_signal":
                    srv._exit_signalled.set()  # signal/launcher Quit: irreversible before ASGI teardown
                    assert not srv._body_stop.is_set()
                else:
                    srv._body_stop.set()
                observations.append(stop_requested())

            latch.setattr(srv.usage_store, "migrate_from_journal", interrupted)
            server_liveness.run_boot_steps([("usage_store", dict(steps)["usage_store"]), *successors], stop=stop)

    monkeypatch.setattr(srv, "start_boot_coordinator", exercise)
    with TestClient(srv.app) as client:
        assert observations == [(drive_root, True, False), True]
        assert later == []
        boot = _health(client)["boot"]
        assert boot["phase"] == "serving" and boot["tasks_ready"] is False
        assert [(row["name"], row["state"]) for row in boot["steps"]] == [("usage_store", "done")]


def test_an_owner_message_is_accepted_durably_during_same_root_usage_index_preparation(boot_app, monkeypatch):
    from starlette.testclient import TestClient

    from ouroboros.runtime_limits import USAGE_DISPLAY_LOCK_TIMEOUT_SEC
    from ouroboros.store_access import bounded_wait, published_usage_reads
    from ouroboros.usage_ledger import UsageLockUnavailable
    from supervisor import queue, state
    from tests._dialogue import chat_rows

    srv, root = boot_app
    # Boot an existing SQLite ledger with a cold tier cache, as on a new process.
    usage = srv.usage_store
    marker = [2, 7]
    state.save_state({"usage_ledger_high_water_seq": marker}, drive_root=root)
    usage.migrate_from_journal(root)
    path = root / usage.STORE_REL
    assert str(path) not in usage._READY
    monkeypatch.setattr(srv, "DATA_DIR", root)
    monkeypatch.setattr(state, "DRIVE_ROOT", root)
    monkeypatch.setattr(queue, "DRIVE_ROOT", root)
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 10.0)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)

    entered, release = threading.Event(), threading.Event()
    ensure_index, cutover = usage._ensure_read_index, srv._dialogue_cutover
    start_coordinator = srv.start_boot_coordinator
    coordinators = []

    def usage_only(steps, *, stop):
        coordinators.append(start_coordinator([("usage_store", dict(steps)["usage_store"])], stop=stop))

    def hold_index(index_root, index_path, tier, name, ddl, **kwargs):
        if not entered.is_set():
            assert index_root == root and index_path == path
            entered.set()  # reached after migrate_from_journal really acquired the usage process lock
            assert release.wait(30), "test did not release index preparation"
        return ensure_index(index_root, index_path, tier, name, ddl, **kwargs)

    def gated_cutover(dialogue_root):
        assert dialogue_root == root and entered.wait(15)
        cutover(dialogue_root)

    monkeypatch.setattr(usage, "_ensure_read_index", hold_index)
    monkeypatch.setattr(srv, "_dialogue_cutover", gated_cutover)
    monkeypatch.setattr(srv, "start_boot_coordinator", usage_only)
    try:
        with TestClient(srv.app) as client:
            try:
                assert entered.wait(15)
                lock = usage._process_lock(path)
                if lock.acquire(blocking=False):
                    lock.release()
                    pytest.fail("usage migration did not hold the same-root process lock")
                boot = _wait(lambda: (b := _health(client)["boot"])["dialogue_ready"] and b,
                             timeout=10, what="dialogue accepted while usage migration owns the lock")
                assert boot["phase"] == "serving" and boot["tasks_ready"] is False
                assert {row["name"]: row["state"] for row in boot["steps"]}["usage_store"] == "running"

                # A browser awaits its initial /api/state read before dialing /ws. Observe the actual
                # acquisition door while the migration owns the real lock; stop a regressed 45s read
                # at the door so the negative control does not have to wait for the migration's watchdog.
                acquisitions, real_tier = [], usage._tier_for_hold

                def observe_tier(read_root, wait_sec, migrate, remaining_sec):
                    if read_root == root:
                        acquisitions.append((wait_sec, bounded_wait(wait_sec), migrate, published_usage_reads()))
                        if wait_sec > USAGE_DISPLAY_LOCK_TIMEOUT_SEC:
                            raise UsageLockUnavailable("unexpected exact read during browser startup", reason="contention")
                    return real_tier(read_root, wait_sec, migrate, remaining_sec)

                with monkeypatch.context() as observe:
                    observe.setattr(usage, "_tier_for_hold", observe_tier)
                    response = client.get("/api/state")
                assert response.status_code == 200, response.text
                payload = response.json()
                assert payload["budget_limit"] == 10.0 and payload["spent_usd"] is None
                assert payload["accounting"]["available"] is False
                assert payload["evolution_state"]["cost_accounting_status"] == "unavailable"
                assert payload["evolution_state"]["budget_remaining_usd"] is None
                assert {row["name"]: row["state"] for row in payload["boot"]["steps"]}["usage_store"] == "running"
                assert len(acquisitions) >= 3 and all(
                    0 <= wait <= nominal <= USAGE_DISPLAY_LOCK_TIMEOUT_SEC and not migrate and published
                    for nominal, wait, migrate, published in acquisitions), acquisitions
                assert any(wait == 0.0 for _, wait, _, _ in acquisitions[2:]), acquisitions
                with client.websocket_connect("/ws") as socket:
                    socket.send_json({"type": "chat", "content": "accept before usage is ready", "chat_id": 1,
                                      "client_message_id": "chat-during-usage-index", "sender_session_id": "s1"})
                    echo = socket.receive_json()
                    if echo.get("type") == "connection_profile":
                        echo = socket.receive_json()
                assert echo["role"] == "user" and echo["ingress_accepted"] is True
                assert echo["client_message_id"] == "chat-during-usage-index"
                rows = [r for r in chat_rows(root) if r.get("client_message_id") == "chat-during-usage-index"]
                assert [r["text"] for r in rows] == ["accept before usage is ready"]
                saved = json.loads((root / "state" / "state.json").read_text(encoding="utf-8"))
                assert saved["session_openrouter_settled_snapshot"] is None
                assert saved["openrouter_ledger_settled_usd"] is None
                assert saved["usage_ledger_high_water_seq"] == marker
                assert client.post("/api/tasks", json={"description": "pooled work"}).status_code == 503
            finally:
                release.set()
    finally:
        for coordinator in coordinators:
            coordinator.join(15)
            assert not coordinator.is_alive()


def test_an_owner_message_is_accepted_durably_while_recovery_still_runs_and_a_task_start_still_waits(boot_app, monkeypatch):
    """The supervisor generation (started at publication, after the extensions) is still in its
    startup recovery: the dialogue the boot opened accepts the owner's message durably, while a
    pooled task start answers 503 until the generation's readiness latch."""
    from starlette.testclient import TestClient

    from supervisor import message_bus

    srv, drive_root = boot_app
    recovery_release, recovery_entered = threading.Event(), threading.Event()

    def supervisor_in_recovery(_settings):
        def generation():
            assert srv._dialogue_bridge is not None, "the supervisor attaches to the dialogue the boot opened"
            recovery_entered.set()
            if recovery_release.wait(30):
                _ready_supervisor(srv)

        threading.Thread(target=generation, name="test-supervisor-recovery", daemon=True).start()
        return True

    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", supervisor_in_recovery)
    from tests._dialogue import chat_rows

    def stored():  # the canonical rows live in state/dialog.sqlite
        try:
            return [row for row in chat_rows(srv.DATA_DIR) if row.get("client_message_id") == "boot-readiness-1"]
        except Exception:
            return []

    before = len(stored())
    try:
        with TestClient(srv.app) as client:
            assert recovery_entered.wait(10), "the supervisor started at publication, after the extensions"
            boot = _health(client)["boot"]
            assert boot["dialogue_ready"] is True and boot["tasks_ready"] is False and boot["phase"] == "serving"
            assert message_bus.try_get_bridge() is not None
            with client.websocket_connect("/ws") as socket:
                socket.send_json({"type": "chat", "content": "hello before repairs", "chat_id": 1,
                                  "client_message_id": "boot-readiness-1", "sender_session_id": "s1"})
                echo = socket.receive_json()
                if isinstance(echo, dict) and echo.get("type") == "connection_profile":
                    assert set(echo) == {"type", "profile_scope"}
                    assert isinstance(echo["profile_scope"], str) and bool(echo["profile_scope"])
                    echo = socket.receive_json()
            assert echo["type"] == "chat" and echo["role"] == "user" and echo["ingress_accepted"] is True
            assert echo["client_message_id"] == "boot-readiness-1"
            rows = stored()
            assert len(rows) - before == 1 and rows[-1]["text"] == "hello before repairs", "the canonical row is written"
            [update] = message_bus.try_get_bridge().get_updates(0, timeout=1)
            assert update["message"]["text"] == "hello before repairs", "the turn waits for its executor in the bridge"
            refused = client.post("/api/tasks", json={"description": "pooled work"})
            assert refused.status_code == 503 and "still starting" in refused.text
            recovery_release.set()
            _wait(lambda: _health(client)["boot"]["tasks_ready"], what="tasks_ready after recovery")
    finally:
        recovery_release.set()


def test_the_supervisor_start_waits_for_the_extensions_event_and_the_coordinator_sets_it(boot_app, monkeypatch):
    """Both directions of the ordering guard, at the lifespan: the supervisor start is not called
    while the extension reload still runs, and it is called once the reload ended."""
    from starlette.testclient import TestClient

    from ouroboros import extension_loader

    srv, drive_root = boot_app
    reload_release, reload_entered, started = threading.Event(), threading.Event(), threading.Event()

    def slow_reload(_root, _reader, *, repo_path=None):
        reload_entered.set()
        assert reload_release.wait(30)
        return {}

    monkeypatch.setattr(extension_loader, "reload_all", slow_reload)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", lambda _settings: started.set() or True)
    try:
        with TestClient(srv.app) as client:
            assert reload_entered.wait(10)
            _wait(lambda: _health(client)["boot"]["dialogue_ready"], what="dialogue_ready during the reload")
            assert not started.wait(0.5), "the supervisor must not start before the extensions registered"
            assert srv._extensions_ready.is_set() is False
            reload_release.set()
            assert started.wait(10), "the supervisor starts once the extensions ended"
            assert srv._extensions_ready.is_set() is True
    finally:
        reload_release.set()


def test_the_generation_thread_itself_waits_for_the_extensions_event(monkeypatch):
    """The explicit guard: a generation started by any caller (a settings save during boot)
    enters the supervisor only after ``_extensions_ready``; removing the wait fires this."""
    import server as srv

    entered = threading.Event()
    monkeypatch.setattr(srv, "_run_supervisor", lambda _settings, *, body_stop: entered.set())
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv, "_supervisor_thread", None)
    srv.BOOT.reset()
    srv._extensions_ready.clear()
    try:
        assert srv._start_supervisor_if_needed({}) is True
        assert not entered.wait(0.5), "the generation waited for the extensions"
        srv._extensions_ready.set()
        assert entered.wait(5), "the generation runs once the extensions registered"
    finally:
        srv._extensions_ready.set()
        thread = srv._supervisor_thread
        if thread is not None:
            thread.join(timeout=5)


def test_a_provider_saved_during_providerless_recovery_owns_readiness(boot_app, monkeypatch):
    """A settings save starts a supervisor while the providerless boot still recovers: readiness is that
    generation's alone, never the providerless boot's late latch over a restore that still waits (#5136)."""
    from starlette.testclient import TestClient

    srv, _drive_root = boot_app
    provider, recovering, released, decided, held = [False], *(threading.Event() for _ in range(4))
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: provider[0])
    monkeypatch.setattr(srv, "_run_startup_task_recovery", lambda *_a, **_k: recovering.set() or released.wait(30))
    monkeypatch.setattr(srv.server_boot, "recover_dialogue", lambda *_a: decided.set())
    monkeypatch.setattr(srv, "_run_supervisor", lambda _settings, *, body_stop: held.wait(30) and _ready_supervisor(srv))
    monkeypatch.setattr(srv, "_supervisor_thread", None)
    try:
        with TestClient(srv.app) as client:
            assert recovering.wait(10), "the providerless boot recovers once its extensions registered"
            provider[0] = True
            assert srv.app.app.state.start_supervisor_if_needed({}) is True  # the real door a settings save calls
            released.set()
            assert decided.wait(10) and not srv._supervisor_ready.wait(1.0), "the started generation owns readiness"
            assert _health(client)["boot"]["tasks_ready"] is False
            held.set()
            _wait(lambda: _health(client)["boot"]["tasks_ready"], what="tasks_ready from the started supervisor")
    finally:
        released.set()
        held.set()
        if srv._supervisor_thread is not None:
            srv._supervisor_thread.join(timeout=5)


# --- the notice a frame gets before the dialogue opened -------------------------------------

def test_the_initialization_notice_says_why_the_message_was_not_saved(monkeypatch, tmp_path):
    import types

    from starlette.applications import Starlette
    from starlette.routing import WebSocketRoute
    from starlette.testclient import TestClient

    from ouroboros import i18n_memory, server_control
    from ouroboros.gateway.ws import ws_endpoint
    from ouroboros.server_liveness import BOOT, boot_notice
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: None)
    calls = []
    monkeypatch.setattr(server_control, "request_panic", lambda _bridge, payload, **_kw: calls.append(payload) or True)

    async def confirmed(**_kw):
        return True

    monkeypatch.setattr(server_control, "panic_input_confirmed", confirmed)
    for name in ("current_language", "cached_memory", "record_missing"):
        monkeypatch.setattr(i18n_memory, name, lambda *_a, **_kw: calls.append("i18n"))
    BOOT.reset()
    BOOT.serving()
    state = types.SimpleNamespace(supervisor_ready_event=threading.Event(), supervisor_init_done_event=threading.Event(),
                                  get_supervisor_error=lambda: None)
    app = Starlette(routes=[WebSocketRoute("/ws", ws_endpoint)])
    app.state.drive_root = tmp_path
    app.state.supervisor_ready_event = state.supervisor_ready_event
    app.state.supervisor_init_done_event = state.supervisor_init_done_event
    app.state.get_supervisor_error = state.get_supervisor_error
    try:
        with TestClient(app) as client, client.websocket_connect("/ws") as socket:
            socket.send_json({"type": "chat", "content": "hello", "chat_id": 3, "client_message_id": "cm-early"})
            socket.send_json({"type": "command", "cmd": "/panic"})
            reply = socket.receive_json()
            assert socket.receive_json() == {"type": "panic_accepted", "persisted": True}
        assert calls == ["/panic"], "notice and Panic reached without any i18n read, lookup, or write"
        assert reply["system_type"] == "initialization_notice" and reply["client_message_id"] == "cm-early"
        assert reply["chat_id"] == 3 and "still being prepared" in reply["content"]
        assert reply["notice"]["code"] == "boot_pending" and "line" not in reply["notice"]
        state.get_supervisor_error = lambda: "Supervisor init failed: boot dependency refused"
        BOOT.step_ended("supervisor", error=state.get_supervisor_error())  # as the server records it: failed, not held
        text, said = boot_notice(state)
        assert text.startswith("⚠️ Startup failed") and "boot dependency refused" in text
        assert said["notice"]["values"] == {"error": "Supervisor init failed: boot dependency refused"}
        assert "boot dependency refused" not in said["notice"]["template"]
    finally:
        BOOT.reset()


def test_the_dialogue_cutover_runs_before_the_dialogue_opens_and_a_failure_stays_a_step(tmp_path, monkeypatch):
    import inspect

    import server
    from ouroboros import dialogue_import
    from ouroboros.server_liveness import BOOT

    source = inspect.getsource(server.lifespan)
    assert source.index("_dialogue_cutover(lifespan_drive_root)") < source.index("_open_dialogue(settings")
    BOOT.reset()
    calls = []
    monkeypatch.setattr(dialogue_import, "cutover", lambda root, **kwargs: calls.append((root, kwargs)))
    server._dialogue_cutover(tmp_path)
    steps = {row["name"]: row for row in BOOT.snapshot()["steps"]}
    assert calls == [(tmp_path, {"initialize_journal": True})] and steps["dialogue_cutover"]["state"] == "done"

    def held(_root, **_kwargs):
        raise RuntimeError("append lock held")

    monkeypatch.setattr(dialogue_import, "cutover", held)
    server._dialogue_cutover(tmp_path)  # never raises: the dialogue still opens
    steps = {row["name"]: row for row in BOOT.snapshot()["steps"]}
    assert steps["dialogue_cutover"]["state"] == "failed" and "append lock held" in steps["dialogue_cutover"]["error"]
    BOOT.reset()


@pytest.mark.parametrize("failure", ["busy", "full disk", "full store", "upgrade", "broken change"])
def test_a_message_that_was_not_confirmed_says_why(failure, caplog):
    """A server that has run for days never answers that it is still starting: the sender reads the cause, without a
    path or a value of it, and the log keeps the failure."""
    import asyncio
    import errno
    import json as _json
    import os
    import sqlite3

    from ouroboros.gateway import ws
    from ouroboros.store import StoreBusy, StoreMigrating

    cause, said = {
        "busy": (StoreBusy("dialogue store busy", reason="contention"), "the dialogue store is busy"),
        "full disk": (OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), "/private/owner/dialog.sqlite"), os.strerror(errno.ENOSPC)),
        "full store": (sqlite3.OperationalError("database or disk is full"), "database or disk is full"),
        "upgrade": (StoreMigrating("not published: /private/owner"), "the upgrade of the chat history has not finished"),
        "broken change": (KeyError("a private value"), "KeyError"),
    }[failure]

    sent = []

    class Socket:
        async def send_text(self, text):
            sent.append(_json.loads(text))

    def accept():
        raise RuntimeError("canonical message acceptance could not be persisted") from cause

    asyncio.run(ws._accept_chat_after(Socket(), None, accept, client_message_id="cm-1", chat_id=3))
    asyncio.run(ws._accept_chat_after(Socket(), None, accept))  # a control's command: it has no id a repeat could join
    frame, command = sent
    if failure != "busy":
        assert ("will not double" in frame["content"], "double" in command["content"]) == (True, False)
        assert command["notice"]["code"] == "ws_unconfirmed_send" and said in command["content"]
    assert frame["client_message_id"] == "cm-1" and frame["system_type"] == "initialization_notice"
    assert frame["notice"]["code"] == ("ws_store_busy" if failure == "busy" else "ws_unconfirmed")
    assert said in frame["content"] and "initializing" not in frame["content"] and "private" not in _json.dumps(frame)
    if (writer := ws._LIFECYCLE_LOG.thread) is not None:
        writer.join(10)
    logged = [row for row in caplog.records if "was not confirmed" in row.getMessage()]
    assert [bool(row.exc_text or row.exc_info) for row in logged] == ([] if failure == "busy" else [True, True])


# --- the event bus's head start overlaps registration, never recovery ----------------------------

@pytest.fixture
def fresh_bus(monkeypatch):
    """This process's event bus and the boot's head start as a fresh server process has them."""
    from ouroboros import server_boot
    from supervisor import workers

    for name, value in (("_EVENT_Q", None), ("_EVENT_Q_MANAGER", None), ("_EVENT_Q_SHUTDOWN", False)):
        monkeypatch.setattr(workers, name, value)
    monkeypatch.setattr(server_boot, "_head_start", None)
    return workers


@pytest.mark.parametrize("prewarm", [False, True])
def test_native_transport_overlap_keeps_extension_delivery_and_shutdown(boot_app, monkeypatch, fresh_bus, native_head_start,
                                                                        prewarm):
    """The real manager and its queue RPC, bus subscriber and shutdown, in both schedules; no provider calls.

    False is the old sequential schedule, True the lifespan's: the head start's creation waits
    until registration began (the lifespan starts it a few steps earlier), and registration holds
    until creation began, so their overlap is an ordering fact, never a timing. Only the
    supervisor's costly side effects are substituted: its real admission callback stays behind
    extension registration.
    """
    from starlette.testclient import TestClient
    from ouroboros import extension_loader, server_boot
    from ouroboros.event_bus import EventBus, CHAT_OUTBOUND

    workers = fresh_bus
    srv, root = boot_app
    bus, received, order, managers = EventBus(), [], [], []
    creating, entered = threading.Event(), threading.Event()
    get_queue = workers.get_event_q

    def observed_queue(**kwargs):
        first = workers._EVENT_Q_MANAGER is None
        if first:
            if prewarm:  # the test's hold, never the product's: creation is recorded inside the registration
                assert entered.wait(15), "the extensions began to load while the head start waited"
            order.append("creation began")
            creating.set()
        result = get_queue(**kwargs)
        if first:
            order.append("creation ended")
        return result
    monkeypatch.setattr(workers, "get_event_q", observed_queue)
    if prewarm:  # the lifespan's own schedule; False keeps boot_app's sequential one
        monkeypatch.setattr(server_boot, "prepare_event_queue", native_head_start)

    def reload(_root, _reader, **_kw):
        order.append("registration began")
        entered.set()
        if prewarm:
            assert creating.wait(15), "the head start began while the extensions load"
        bus.subscribe("saved-work-consumer", CHAT_OUTBOUND, received.append)
        order.append("registration ended")
        return {}

    def supervisor(_settings):
        order.append("supervisor began")
        assert srv._extensions_ready.is_set()
        assert server_boot.wait_event_queue(lambda: False)
        queue = workers.get_event_q(drive_root=root)
        managers.append(workers._EVENT_Q_MANAGER)
        queue.put({"type": "send_message", "text": "saved terminal"})
        bus.publish(CHAT_OUTBOUND, queue.get(timeout=5))
        _ready_supervisor(srv)
        return True

    monkeypatch.setattr(extension_loader, "reload_all", reload)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _: True)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", supervisor)
    with TestClient(srv.app) as client:
        assert entered.wait(15)
        if prewarm:
            _wait(lambda: server_boot._head_start is not None, what="head start published")
            endpoint = server_boot._head_start.result(timeout=60)
            assert workers.get_event_q() is endpoint, "the supervisor's ordinary call returns the head start's queue"
        _wait(lambda: _health(client)["boot"]["phase"] == "ready", what="ready after transport and registration")
        assert len(received) == 1 and received[0]["text"] == "saved terminal"
        assert order.index("supervisor began") > order.index("registration ended")
        if prewarm:
            assert order.index("registration began") < order.index("creation began") < order.index("registration ended")
        else:
            assert order.index("creation began") > order.index("supervisor began")
        assert managers[0]._process.is_alive() and len(set(map(id, managers))) == 1
    assert not managers[0]._process.is_alive(), "the lifespan's shutdown joined the one manager"


def test_preparation_stop_before_publication_or_while_waiting_for_lock(tmp_path, monkeypatch, fresh_bus):
    from concurrent.futures import wait
    from ouroboros import server_boot
    from ouroboros.server_liveness import BootDocument
    from supervisor import event_observation

    workers = fresh_bus
    stop, waiting = threading.Event(), threading.Event()
    def importing(*_a, **_kw):
        waiting.set()
        stop.wait(0.01)
        return {"status": "importing"}
    monkeypatch.setattr(server_boot.store_switch, "wait_ready", importing)
    monkeypatch.setattr(event_observation, "EventQueueManager", lambda **_: pytest.fail("no create after Stop"))
    future = server_boot.prepare_event_queue(tmp_path, stop.is_set, BootDocument())
    assert waiting.wait(3)
    stop.set()
    _wait(future.done, timeout=3, what="cancelled preparation thread")
    assert future.cancelled()
    assert server_boot.wait_event_queue(stop.is_set) is False

    stop.clear()
    waiting.clear()
    monkeypatch.setattr(server_boot.store_switch, "wait_ready", lambda *_a, **_kw: {"status": "published"})
    with workers._EVENT_Q_LOCK:
        future = server_boot.prepare_event_queue(tmp_path, stop.is_set, BootDocument())
        stop.set()
    wait([future], timeout=3)
    assert future.done()
    assert server_boot.wait_event_queue(stop.is_set) is False
    assert workers._EVENT_Q_MANAGER is None


class _FakeManagers:
    """Manager doubles in creation order: the first one fails as ``fail_at`` says, later ones work.
    ``stuck`` keeps the first one's process alive through kill and join."""

    def __init__(self, fail_at, stop, *, stuck=False):
        from types import SimpleNamespace

        self.calls, self.made, self.endpoint = [], [], object()
        fakes = self

        class Process:
            def __init__(self, index):
                self.index, self.pid, self.exitcode = index, 0, None
            def kill(self):
                fakes.calls.append(f"kill:{self.index}")
                if not (stuck and self.index == 0):
                    self.exitcode = -9
            def is_alive(self):
                return self.exitcode is None
            def join(self, *_a):
                fakes.calls.append(f"join:{self.index}")

        class Manager:
            def __init__(self, **_kw):
                self.index = len(fakes.made)
                self._process = Process(self.index)
                fakes.made.append(self)
                fakes.calls.append(f"construct:{self.index}")
            def start(self, **_kw):
                fakes.calls.append(f"start:{self.index}")
                if self.index == 0 and fail_at == "start":
                    self._process.exitcode = 1
                    raise TimeoutError("manager start failed")
                if self.index == 0 and fail_at == "stop_during_start":
                    stop.set()  # models the Panic latch independently of the shutdown lock
            def Queue(self):  # noqa: N802 - the registered typeid
                fakes.calls.append(f"queue:{self.index}")
                if self.index == 0 and fail_at in ("queue", "stuck"):
                    raise OSError("queue RPC failed")
                return fakes.endpoint
            def shutdown(self):
                fakes.calls.append(f"shutdown:{self.index}")
                if not (stuck and self.index == 0):
                    self._process.exitcode = 0

        self.Manager = Manager
        self.namespace = SimpleNamespace


@pytest.mark.parametrize("custody_fails", [False, True, "missing-session"])
def test_manager_custody_precedes_a_refused_queue_rpc(tmp_path, monkeypatch, fresh_bus, caplog, custody_fails):
    """A manager writes its own ledger row, under its server's session, before Queue can fail; a refused write remains
    explicit and fail-soft."""
    from ouroboros import process_custody
    from supervisor import event_observation

    fakes = _FakeManagers("queue", threading.Event())
    start = fakes.Manager.start
    records = []

    def started(manager, *, initializer, initargs):
        start(manager)
        initializer(*initargs)  # ``BaseManager`` runs it in the new process before ``start`` returns

    def record(root, **kwargs):
        fakes.calls.append("custody:0")
        records.append((root, kwargs))
        if custody_fails:
            raise OSError("ledger refused")

    if custody_fails == "missing-session":
        monkeypatch.setattr(fresh_bus, "_current_custody_session_id", lambda: "")
    monkeypatch.setattr(fakes.Manager, "start", started)
    monkeypatch.setattr(event_observation, "EventQueueManager", fakes.Manager)
    monkeypatch.setattr(fresh_bus, "_ignore_stop_signals", lambda: fakes.calls.append("ignores stops:0"))
    monkeypatch.setattr(process_custody, "adopt_session_id", lambda value: fakes.calls.append(f"session:{value}"))
    monkeypatch.setattr(process_custody, "record_process", record)
    with pytest.raises(OSError, match="queue RPC failed"):
        fresh_bus.get_event_q(drive_root=tmp_path)
    if custody_fails == "missing-session":
        assert fakes.calls == ["construct:0", "start:0", "ignores stops:0", "queue:0"]
        assert not records and "Failed to custody-track event queue manager" in caplog.text
        return
    assert fakes.calls == ["construct:0", "start:0", "ignores stops:0",
                           f"session:{process_custody.current_custody_session_id()}", "custody:0", "queue:0"]
    assert records == [(tmp_path, {"pid": os.getpid(), "cmd": "multiprocessing SyncManager",
                                  "purpose": "supervisor_event_queue_manager", "scope": "session",
                                  "reap_process_group": False})]
    assert ("Failed to custody-track event queue manager" in caplog.text) is custody_fails
    assert fresh_bus._EVENT_Q is None and fresh_bus._EVENT_Q_MANAGER is fakes.made[0]
    fresh_bus.shutdown_event_q()
    assert not fakes.made[0]._process.is_alive(), "the unpublished attempt is still owned by normal teardown"


@pytest.mark.parametrize("fail_at", ["start", "queue", "stop_during_start"])
def test_a_failed_head_start_is_ended_before_the_supervisor_creates_the_bus(tmp_path, monkeypatch, fresh_bus, fail_at):
    """A failed attempt never published its queue: the supervisor's ordinary call ends its manager
    (journaled), and only then starts the one bus; Stop leaves the killed one to the teardown."""
    import json
    from concurrent.futures import wait
    from ouroboros import server_boot
    from ouroboros.server_liveness import BootDocument
    from supervisor import event_observation

    workers = fresh_bus
    stop = threading.Event()
    fakes = _FakeManagers(fail_at, stop)
    monkeypatch.setattr(event_observation, "EventQueueManager", fakes.Manager)
    monkeypatch.setattr(server_boot.store_switch, "wait_ready", lambda *_a, **_kw: {"status": "published"})
    doc = BootDocument()
    future = server_boot.prepare_event_queue(tmp_path, stop.is_set, doc)
    assert wait([future], timeout=3).done
    assert doc.snapshot()["steps"][0] == {**doc.snapshot()["steps"][0], "name": "startup:event_queue", "state": "failed"}
    first = workers._EVENT_Q_MANAGER
    assert first is fakes.made[0], "the failed attempt's manager stays owned until it is ended"
    if fail_at == "stop_during_start":
        assert server_boot.wait_event_queue(stop.is_set) is False, "a stopping supervisor creates nothing"
        assert "kill:0" in fakes.calls and "queue:0" not in fakes.calls and len(fakes.made) == 1
    else:
        assert server_boot.wait_event_queue(lambda: False) is True, "the head start's failure is not the generation's"
        assert workers.get_event_q(drive_root=tmp_path) is fakes.endpoint
        assert fakes.calls.index("shutdown:0") < fakes.calls.index("construct:1"), "ended before the next one starts"
        assert not first._process.is_alive() and workers._EVENT_Q_MANAGER is fakes.made[1] and len(fakes.made) == 2
        rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [row["generation"] for row in rows if row["type"] == "event_queue_generation_stopped"] == [""]
    workers.shutdown_event_q()
    assert fakes.calls.count("shutdown:0") == 1 and not first._process.is_alive()


def test_a_failed_attempt_whose_manager_will_not_exit_stays_owned_and_refuses(tmp_path, monkeypatch, fresh_bus):
    from concurrent.futures import wait
    from ouroboros import server_boot
    from ouroboros.server_liveness import BootDocument
    from supervisor import event_observation

    workers = fresh_bus
    fakes = _FakeManagers("stuck", threading.Event(), stuck=True)
    monkeypatch.setattr(event_observation, "EventQueueManager", fakes.Manager)
    monkeypatch.setattr(server_boot.store_switch, "wait_ready", lambda *_a, **_kw: {"status": "published"})
    assert wait([server_boot.prepare_event_queue(tmp_path, lambda: False, BootDocument())], timeout=3).done
    for _ in range(2):  # a revival's call meets the same named refusal, never a second manager
        with pytest.raises(RuntimeError, match="did not exit; Restart ends it"):
            workers.get_event_q(drive_root=tmp_path)
    assert len(fakes.made) == 1 and workers._EVENT_Q_MANAGER is fakes.made[0] and fakes.made[0]._process.is_alive()
    workers.shutdown_event_q()  # the teardown still owns it: asked, killed and joined once more
    assert fakes.calls.count("shutdown:0") == 3 and fakes.calls.count("kill:0") == 3


def test_a_head_start_that_cannot_start_leaves_creation_to_the_supervisor(tmp_path, monkeypatch, fresh_bus):
    from ouroboros import server_boot
    def refused(**_kw):
        raise RuntimeError("thread unavailable")
    monkeypatch.setattr(server_boot.threading, "Thread", refused)
    future = server_boot.prepare_event_queue(tmp_path, lambda: False)
    with pytest.raises(RuntimeError, match="thread unavailable"):
        future.result(timeout=1)
    assert server_boot.wait_event_queue(lambda: False) is True and fresh_bus._EVENT_Q_MANAGER is None


@pytest.mark.parametrize("left", ["damaged", "emptied", "a folder in its place"])
def test_a_start_over_settings_that_cannot_be_read_is_held_and_says_why(boot_app, monkeypatch, tmp_path, caplog, left):
    """The key comes from the environment, so a provider is ready. What the person chose is unknown, and the defaults
    (access Advanced, 200 $) are nobody's choice: no store, extension or work begins. The pages stay and say why, and
    no setup is offered over the file. The chat, a command and the log say the same, for whoever has no screen."""
    from starlette.testclient import TestClient

    from ouroboros import config, server_liveness, server_runtime

    srv, root = boot_app
    document = server_liveness.BootDocument()  # a failed boot stays out of later fixtures that start no lifespan
    monkeypatch.setattr(srv, "BOOT", document)
    monkeypatch.setattr(server_liveness, "BOOT", document)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(srv, "load_settings", config.load_settings)  # the real reader of a start
    if left != "a folder in its place":
        config.SETTINGS_PATH.write_text('{"TOTAL_BUDGET": 5,' if left == "damaged" else "", encoding="utf-8")
    else:
        config.SETTINGS_PATH.mkdir()
    owed = []
    monkeypatch.setattr(server_runtime, "_SETTINGS_PATIENCE_SEC", 0)  # its waiting has its own test
    monkeypatch.setattr(srv.server_boot, "_retry_previous_stops", owed.append)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv.store_switch, "start", lambda *_a, **_kw: pytest.fail("a store opened on settings nobody read"))
    monkeypatch.setattr(srv, "_run_supervisor", lambda *_a, **_kw: pytest.fail("work began on limits nobody chose"))
    with TestClient(srv.app) as client:
        boot = _health(client)["boot"]
        kind, cause = {"damaged": ("settings_damaged", "Expecting property name"), "emptied": ("settings_empty", "")}.get(
            left, ("settings_unreadable", os.strerror(errno.EACCES if os.name == "nt" else errno.EISDIR)))
        words, _, why = boot["error"].partition("\n")
        assert boot["phase"] == "failed" and words == server_liveness.HELD_WORDS[kind], "plain words first, the same for everybody"
        assert cause in why and bool(cause) is bool(why), "the technical cause stands apart"
        assert ("delete the file" in words) is (left == "emptied"), "only a file with nothing in it may be given up"
        assert ("anybody can enter until a password is set" in words) is (left == "emptied"), "what goes with it is said there"
        assert str(tmp_path) not in boot["error"], "this answer is open to anybody: the path stays in the log"
        assert client.get("/api/state").json()["supervisor_ready"] is False
        assert client.get("/api/onboarding").status_code == 204
        assert client.get("/onboarding", follow_redirects=False).headers["location"] == "/"
        refused = client.get("/api/onboarding/bootstrap")
        assert (refused.status_code, refused.json()["reason_code"]) == (409, "settings_unreadable")
        text, said = server_liveness.boot_notice(srv.app.app.state)
        assert text == f"⚠️ {words} This message was not saved."
        assert (said["notice"]["code"], said["notice"].get("details", "")) == (f"boot_held_{kind}", why)
        command = client.post("/api/command", json={"cmd": "hello"})
        assert (command.status_code, command.json()["error"]) == (409, boot["error"]), "it named a setup nobody has to do"
    assert [row.getMessage() for row in caplog.records if "settings.json" in row.getMessage() and row.levelname == "ERROR"] == [
        f"{' '.join(filter(None, (words, why)))} ({config.SETTINGS_PATH})"], "one line of the log says it all"
    _wait(lambda: owed == [root])  # what every start owes the one before it


def test_a_failed_boot_begins_no_work_until_a_restart(monkeypatch):
    """The settings were repaired and saved in the page: that start pinned the access from the defaults."""
    import server as srv
    from ouroboros.server_liveness import BootDocument

    monkeypatch.setattr(srv, "BOOT", BootDocument())
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv, "threading", None)  # no generation may even be made
    srv.BOOT.fail("held")
    assert srv._start_supervisor_if_needed({}) is False


def test_providerless_boot_does_not_prepare_a_transport(boot_app, monkeypatch, fresh_bus):
    from starlette.testclient import TestClient
    srv, _root = boot_app
    monkeypatch.setattr(srv.server_boot, "prepare_event_queue", lambda *_a, **_kw: pytest.fail("providerless transport"))
    with TestClient(srv.app) as client:
        _wait(lambda: _health(client)["boot"]["phase"] == "ready")
        assert srv.server_boot._head_start is None


@pytest.fixture
def providerless_history_boot_app(boot_app, monkeypatch):
    from pathlib import Path

    from ouroboros.gateway import history_reader
    from ouroboros.gateway.router import _room_reading_routes
    from supervisor import git_ops

    srv, root = boot_app
    monkeypatch.setattr(history_reader, "reader", history_reader.HistoryReader())
    monkeypatch.setattr(srv, "REPO_DIR", Path(srv.__file__).resolve().parent)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", root)
    git_dir = root.parent / "history-fixture.git"
    git_dir.mkdir()
    monkeypatch.setattr(git_ops, "_git_dir", lambda: git_dir)
    # History captures its root at route construction, unlike request-scoped project routes.
    # Replace the Route itself so its ASGI handler also uses the lifespan's test profile.
    router = srv.app.app.router
    routes = list(router.routes)
    path = "/api/chat/history"
    index, = (i for i, route in enumerate(routes) if getattr(route, "path", None) == path)
    routes[index], = (route for route in _room_reading_routes(root) if route.path == path)
    monkeypatch.setattr(router, "routes", routes)
    return srv, root


def test_a_clean_providerless_profile_reads_main_and_creates_its_first_project_without_history_work(
        providerless_history_boot_app, monkeypatch):
    """The ordinary read path needs no provider: a clean root performs no dialogue cutover,
    opens no owner bridge and starts no supervisor, yet Main and ordinary project admission work."""
    from starlette.testclient import TestClient
    from ouroboros import dialogue_store

    srv, root = providerless_history_boot_app
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: False)
    monkeypatch.setattr(srv, "_dialogue_cutover", lambda *_a, **_kw: pytest.fail("clean-root history work"))
    monkeypatch.setattr(srv, "_open_dialogue", lambda *_a, **_kw: pytest.fail("providerless owner bridge"))
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", lambda *_a: pytest.fail("providerless supervisor"))
    with TestClient(srv.app) as client:
        _wait(lambda: _health(client)["boot"]["phase"] == "ready")
        history = client.get("/api/chat/history")
        assert history.status_code == 200 and history.json()["messages"] == []
        created = client.post("/api/projects", json={"name": "First", "no_folder": True})
        assert created.status_code == 200, created.text
        assert created.json()["project"]["created"] is True and created.json()["project"]["name"] == "First"
        assert client.get("/api/projects").json()["projects"][0]["name"] == "First"
    assert not dialogue_store.path(root).exists(), "no legacy dialogue exists to cut over"
    assert not (root / "settings.json").exists(), "reading does not author a provider profile"


@pytest.mark.parametrize("phase", ["assisted_resolution", "pending_boot_smoke", "probe_error"])
def test_providerless_history_boot_keeps_unavailable_checkout_on_inline_path(
        providerless_history_boot_app, monkeypatch, phase, caplog):
    from starlette.testclient import TestClient

    from ouroboros.gateway import history_reader
    from supervisor import update_merge
    from tests._room_history_lifespan import wait_for_room_history_stop

    srv, root = providerless_history_boot_app
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: False)
    if phase == "probe_error":
        def unreadable_marker():
            raise PermissionError("synthetic checkout metadata error")

        monkeypatch.setattr(update_merge, "_update_tx_marker_path", unreadable_marker)
    else:
        update_merge.write_update_tx({"phase": phase, "pre_update_sha": "a" * 40, "target_sha": "b" * 40})

    # Boot recovery itself is stubbed by boot_app. Only read the synthetic
    # marker and observe the actual startup selection and HTTP read path.
    with TestClient(srv.app) as client:
        _wait(lambda: _health(client)["boot"]["phase"] == "ready")
        instance = history_reader.reader
        if phase == "pending_boot_smoke":
            assert instance.ready.wait(8), instance._failure
        else:
            instance._thread.join(8)
            expected = "checkout_changing" if phase == "assisted_resolution" else "checkout_probe_failed"
            assert instance.pid is None and instance._failure == expected and not instance.live_children()
        response = client.get("/api/chat/history")
        assert response.status_code == 200, response.text
        if phase == "probe_error":
            assert "room_history_reader_fallback cause=checkout_probe_failed" in caplog.text
    # Exit asks it to stop; the launch thread can still be reaping. This test owns the outer wait.
    assert wait_for_room_history_stop(instance) == ""
    assert not instance.live_children()


def test_same_app_serves_history_after_a_fresh_lifespan(providerless_history_boot_app, monkeypatch):
    from starlette.testclient import TestClient
    from ouroboros.gateway import history_reader

    srv, _root = providerless_history_boot_app
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: False)
    previous = None
    for _ in range(2):
        with TestClient(srv.app) as client:
            _wait(lambda: _health(client)["boot"]["phase"] == "ready")
            current = history_reader.reader
            assert current is not previous and current.ready.wait(8), current._failure
            assert client.get("/api/chat/history").json()["messages"] == []
            assert current.pid is not None
        # Teardown only signals the reader (stop() never waits); its launch thread reaps the child.
        # The product's bounded completion signal is wait_stopped(), not an instant poll.
        assert current.wait_stopped() == ""
        assert not current.live_children()
        previous = current


def test_a_providerless_legacy_profile_reaches_main_and_its_first_project_through_the_real_boot(
        providerless_history_boot_app, monkeypatch, request):
    """The migrated history becomes readable through normal boot and maintenance,
    independently of boot phase, the owner bridge and the provider executor."""
    from pathlib import Path

    from starlette.testclient import TestClient
    from ouroboros import maintenance, store
    from tests._dialogue import seed

    srv, root = providerless_history_boot_app
    # Pytest's disposable repo has no code; boot passes REPO_DIR, not app.state.repo_dir, to maintenance.
    monkeypatch.setattr(srv, "REPO_DIR", Path(srv.__file__).resolve().parent)
    seed(root, archives={"chat_20260101T000000.jsonl": [
             {"ts": "2026-01-01T00:00:00Z", "direction": "in", "chat_id": 1, "user_id": 1,
              "source": "web", "text": "Archived before boot"}]},
         live={"chat": [{"ts": "2026-01-02T00:00:00Z", "direction": "in", "chat_id": 1, "user_id": 1,
                         "source": "web", "text": "Live before boot"}]})
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: False)
    monkeypatch.setattr(srv, "_open_dialogue", lambda *_a, **_kw: pytest.fail("providerless owner bridge"))
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", lambda *_a: pytest.fail("providerless supervisor"))
    unit = maintenance.MaintenanceChild()
    monkeypatch.setattr(maintenance, "child", unit)
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", root / "settings.json")
    probes = []
    due = maintenance._dialogue_due

    def first_probe_contended(data_root, *args):
        probes.append(data_root)
        if len(probes) == 1:
            raise store.StoreBusy("test dispatch contention", reason="contention")
        return due(data_root, *args)

    def join_dispatch():
        unit.stop()
        if unit._thread is not None:
            unit._thread.join(10)
            assert not unit._thread.is_alive()

    monkeypatch.setattr(maintenance, "_dialogue_due", first_probe_contended)
    request.addfinalizer(join_dispatch)
    with TestClient(srv.app) as client:
        def history_published():
            history = client.get("/api/chat/history")
            assert history.status_code in (200, 503), history.text
            if history.status_code == 503:
                return False
            texts = {row["text"] for row in history.json()["messages"]}
            return {"Archived before boot", "Live before boot"} <= texts

        _wait(lambda: _health(client)["boot"]["phase"] == "ready")
        _wait(history_published, what="both legacy chain rows in the published Main history")
        _wait(lambda: unit._thread is not None and not unit.live_children(), what="the maintenance pass to settle")
        assert probes == [root, root]
        # Providerless recovery sets the readiness latch without starting the supervisor.
        _wait(lambda: _health(client)["boot"]["tasks_ready"], what="providerless recovery readiness")
        assert not _health(client)["boot"]["dialogue_ready"]
        created = client.post("/api/projects", json={"name": "First", "no_folder": True})
        assert created.status_code == 200, created.text
        assert created.json()["project"]["created"] is True


def test_the_real_supervisor_creates_the_bus_itself_after_a_failed_head_start(tmp_path, monkeypatch, fresh_bus):
    """A generation, and a settings revival after it, are not failed by a failed head start: each
    reaches its ordinary worker start (whose bus call ends that attempt's manager first)."""
    from concurrent.futures import Future
    import server
    from ouroboros import server_boot
    from tests.test_server_shutdown import _supervisor_harness

    workers = fresh_bus
    future = Future()
    future.set_exception(OSError("native queue failed"))
    monkeypatch.setattr(server_boot, "_head_start", future)
    started = []
    for _ in range(2):
        rec = _supervisor_harness(monkeypatch, tmp_path, ["stop"])
        monkeypatch.setattr(workers, "init", lambda **kw: started.append(kw["drive_root"]))
        server._run_supervisor({})
        assert server._supervisor_error is None and server._supervisor_init_done.is_set() and rec.ticks == 1
    assert started == [tmp_path, tmp_path]


def test_stop_before_supervisor_init_closes_the_step_without_releasing_update_finalization(tmp_path, monkeypatch):
    from concurrent.futures import Future
    import server
    from ouroboros import server_boot, server_liveness
    from ouroboros.server_liveness import BootDocument
    from supervisor import workers
    from tests.test_server_shutdown import _supervisor_harness

    rec = _supervisor_harness(monkeypatch, tmp_path, [])
    doc, init_done = BootDocument(), threading.Event()
    monkeypatch.setattr(server, "BOOT", doc)
    monkeypatch.setattr(server_liveness, "BOOT", doc)
    monkeypatch.setattr(server, "_supervisor_init_done", init_done)
    monkeypatch.setattr(server, "_open_dialogue", lambda *_a, **_kw: None)
    monkeypatch.setattr(server.store_switch, "require_published", lambda *_a: None)
    monkeypatch.setattr("ouroboros.store_import.note_current_stamp", lambda *_a: None)
    monkeypatch.setattr(server_boot, "_head_start", Future())  # unfinished, but Stop must not wait for it
    monkeypatch.setattr(workers, "init", lambda **_kw: pytest.fail("no worker init after Stop"))
    rec.stop.set()

    server._run_supervisor({})

    step = next(row for row in doc.snapshot()["steps"] if row["name"] == "supervisor")
    assert step["state"] == "failed" and step["error"] == "stopped before init" and step["ended_at"]
    assert not init_done.is_set() and not rec.ready.is_set() and server._supervisor_error is None
    assert rec.ticks == 0 and not rec.stop.waits and not rec.alerts
    assert rec.watchdog_stops and all(stop.is_set() for stop in rec.watchdog_stops)


@pytest.mark.parametrize("stop_at", [
    "read_stop", "read_panic", "read_notice", "after_apply", "before_ready", "no_stop"])
def test_a_successful_queue_retry_still_obeys_stops_before_apply_and_spawn(tmp_path, monkeypatch, stop_at):
    """The second read returns real saved rows. Stop/Panic during that read or its success notice preserves both
    files without recording a decided restore. Stop after application keeps the restored rows but bars worker spawn;
    one after the spawn still ends the generation before readiness, its watchdog stopped."""
    import os
    import socket
    import subprocess
    from multiprocessing.process import BaseProcess
    from pathlib import Path

    import server
    from ouroboros import server_boot, server_control, server_liveness, usage_store
    from ouroboros.installation_stop import held_input
    from ouroboros.server_liveness import BootDocument
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from supervisor import queue_snapshot
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_server_shutdown import _supervisor_harness

    queue_pkg, _state, workers = _install_queue(tmp_path, monkeypatch)
    usage_store.migrate_from_journal(tmp_path)  # seed admission needs the real ledger before the harness stubs migration
    rec = _supervisor_harness(monkeypatch, tmp_path, ["stop"], restore_saved_queue=True)
    queue_pkg.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})
    doc, init_done = BootDocument(), threading.Event()
    monkeypatch.setattr(server, "BOOT", doc)
    monkeypatch.setattr(server_liveness, "BOOT", doc)
    monkeypatch.setattr(server_liveness, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server, "_supervisor_init_done", init_done)
    monkeypatch.setattr(server_boot, "_head_start", None)
    monkeypatch.setattr(server, "REPO_DIR", tmp_path / "repo")
    monkeypatch.setattr(server, "_open_dialogue", lambda *_a, **_kw: None)
    monkeypatch.setattr(server.store_switch, "require_published", lambda *_a: None)
    monkeypatch.setattr("ouroboros.store_import.note_current_stamp", lambda *_a: None)
    path, reads = queue_pkg.QUEUE_SNAPSHOT_PATH, []
    ids = {"saved-a", "saved-b"}
    for tid in sorted(ids):
        row = queue_pkg.enqueue_task({"id": tid, "type": "task", "chat_id": 0, "root_task_id": tid, "text": tid})
        assert "_admission_blocked" not in row and row["admitted_dispatch"] == "none", row
        write_task_result(tmp_path, tid, STATUS_SCHEDULED)
    assert queue_pkg.persist_queue_snapshot(reason="seed") is True
    saved = path.read_bytes()
    assert {row["id"] for row in json.loads(saved)["pending"]} == ids
    workers.PENDING.clear()  # a fresh generation can recover only what the queue actually published
    # An empty legacy handover receipt is still a file: only a decided restore can consume it.
    fragment = path.with_name("direct_roots.json")
    direct = b'{"roots": [], "incomplete": false}'
    fragment.write_bytes(direct)
    real_read = Path.read_bytes

    def read(candidate):
        if candidate != path:
            return real_read(candidate)
        if not reads:
            reads.append("denied")
            raise PermissionError(13, "transient queue access")
        raw = real_read(candidate)
        if reads == ["denied"]:
            assert raw == saved, "the first error must not change the bytes the retry reads"
            if stop_at == "read_stop":
                rec.stop.set()
            if stop_at == "read_panic":
                monkeypatch.setattr(server_control, "_restart_stop_requested", True)
        reads.append("read")
        return raw

    if stop_at == "read_notice":
        real_notice = server_boot.SavedQueueWait.__call__

        def stop_after_notice(waiter, code, detail):
            proceeded = real_notice(waiter, code, detail)
            if code == "read":
                rec.stop.set()  # even a successful callback may have taken long enough for a Stop
            return proceeded

        monkeypatch.setattr(server_boot.SavedQueueWait, "__call__", stop_after_notice)

    def init_queue(*, drive_root, restore_owed, **_kw):
        assert drive_root == tmp_path and restore_owed is True  # its restore runs next
        queue_pkg.init(drive_root, restore_owed=restore_owed)
        queue_pkg.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)

    def unexpected_effect(*_args, **_kw):
        pytest.fail("the queue witness attempted a real process or network effect")

    def signal_process(pid, signum):
        if (pid, signum) != (os.getpid(), 0):  # a synthetic, non-signaling check for this pytest process only
            unexpected_effect()

    spawned = []
    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(workers, "init", init_queue)
    monkeypatch.setattr(workers, "spawn_workers", lambda: spawned.append({task["id"] for task in workers.PENDING}))
    monkeypatch.setattr(workers, "kill_workers", lambda **_kw: rec.stop.set() if stop_at == "after_apply" else None)
    monkeypatch.setattr(server, "_run_startup_task_recovery", lambda *_a, **_kw: dict(unresolved=[], protected=[], errors=[]))
    monkeypatch.setattr(server, "_startup_worker_pids", lambda _root: {})
    for name in ("_start_preparation_generation", "_startup_environment_review_notice", "publish_supervisor_load"):
        monkeypatch.setattr(server, name, lambda *_a, **_kw: None)
    for name in ("start_queue_writer", "stop_queue_writer", "tick_publisher_started"):
        monkeypatch.setattr(queue_pkg, name, lambda: None)
    monkeypatch.setattr("ouroboros.server_process.record_applied_restart_settings", lambda *_a: None)
    monkeypatch.setattr("supervisor.first_meeting.admit_first_meeting", lambda _root: None)
    monkeypatch.setattr("supervisor.panic_choice.bind_launcher_start",
                        lambda _handler: rec.stop.set() if stop_at == "before_ready" else None)
    monkeypatch.setattr(subprocess.Popen, "__init__", unexpected_effect)
    monkeypatch.setattr(BaseProcess, "start", unexpected_effect)
    monkeypatch.setattr(os, "kill", signal_process)
    if hasattr(os, "killpg"):
        monkeypatch.setattr(os, "killpg", unexpected_effect)
    monkeypatch.setattr(socket.socket, "bind", unexpected_effect)
    monkeypatch.setattr(socket.socket, "connect", unexpected_effect)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected_effect)

    server._run_supervisor({})

    assert reads[:2] == ["denied", "read"] and server._supervisor_error is None, (reads, server._supervisor_error)
    assert queue_pkg.PENDING is workers.PENDING and queue_pkg.RUNNING is workers.RUNNING
    steps = {row["name"]: row for row in doc.snapshot()["steps"]}
    assert "wait" not in steps["startup:queue_restore"]
    if stop_at == "no_stop":
        assert spawned == [ids] and init_done.is_set() and rec.ready.is_set() and rec.ticks == 1
    else:
        assert steps["supervisor"]["error"] == "stopped before init"
        assert spawned == ([ids] if stop_at == "before_ready" else []), spawned
        assert not init_done.is_set() and not rec.ready.is_set() and rec.ticks == 0
    if stop_at.startswith("read_"):
        assert real_read(path) == saved and real_read(fragment) == direct
        assert not workers.PENDING and held_input(tmp_path) is None
        assert queue_pkg.persist_queue_snapshot(reason="stop") is None and real_read(path) == saved
    else:
        assert not fragment.exists() and {task["id"] for task in workers.PENDING} == ids
        assert {row["id"] for row in json.loads(real_read(path))["pending"]} == ids
    assert rec.watchdog_stops and all(stop.is_set() for stop in rec.watchdog_stops)


def test_the_saved_queue_wait_is_named_once_past_a_brief_failure_and_cleared_when_it_reads(tmp_path, monkeypatch):
    """A read failure briefer than 1.5 s shows nowhere; a longer one is named on its running step by its code alone,
    again when its cause changes or the loss warning cleared it. Main gets one row per cause only the owner ends and
    the loss warning, never a retry; ``read`` clears the step's wait and closes in Main what this boot left (#5136)."""
    from types import SimpleNamespace

    from ouroboros import server_boot
    from ouroboros.server_liveness import BootDocument
    from supervisor import schedule_notes

    doc, sent, slept, clock = BootDocument(), [], [], [100.0]

    def sleep(sec):
        slept.append(sec)
        clock[0] += sec

    monkeypatch.setattr(schedule_notes, "owner_chat_id", lambda _root: 7777)  # a transport id a Project can share
    monkeypatch.setattr(server_boot, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(server_boot, "_saved_queue_notice",
                        lambda chat, code, detail, **_kw: sent.append((chat, code, detail)) or True)
    monkeypatch.setattr(server_boot, "_held_boot_stops", lambda root, holding: None)
    monkeypatch.setattr(server_boot, "_defer_update_for_saved_queue", lambda stopping, **_: None)
    monkeypatch.setattr(server_boot, "_owner_step", lambda code, *_held: f"step:{code}")
    doc.step_started("startup:queue_restore")
    live = [clock[0], {}, time.thread_time(), None]
    wait = server_boot.SavedQueueWait(live, lambda: False, doc, drive_root=tmp_path)
    cause, newer = "state/queue_snapshot.json: PermissionError (EACCES)", "state/queue_snapshot.json: _schema_version 9"
    copy = "state/queue_snapshot.corrupt-1.json"
    named = lambda: doc.snapshot()["steps"][0].get("wait")  # noqa: E731
    for _ in range(5):
        assert wait("unreadable", cause) and named() is None
    assert sent == [] and sum(slept) == pytest.approx(1.55) and max(slept) <= 0.1
    assert wait("unreadable", cause) and wait("unreadable", cause)
    assert named() == {"code": "unreadable"} and sent == [], "a cause Ouroboros retries is the status alone"
    assert wait("newer", newer) and named() == {"code": "newer", "step": "step:newer"} and sent == [(1, "newer", newer)]
    assert wait("unreadable", cause) and wait("set_aside", copy) and named() is None and wait.set_aside == copy
    assert wait("unreadable", cause) and named() == {"code": "unreadable"}, "named afresh once the warning cleared it"
    assert wait("newer", newer) and wait("read", "") and named() is None and wait.set_aside == ""
    assert sent == [(1, "newer", newer), (1, "set_aside", copy), (1, "read", "")], "each row once, then closed"
    wait, sent[:] = server_boot.SavedQueueWait(live, lambda: False, doc, drive_root=tmp_path), []
    assert wait("set_aside", copy) and wait("read", "") and sent == [(1, "set_aside", copy), (1, "read", "")]
    doc.step_waiting("startup:queue_restore", {"code": "unreadable"})
    doc.step_ended("startup:queue_restore")
    assert named() is None, "a step that ended waits on nothing"

    # Time spent in the first denied read also counts. A long scheduled sleep reports live slices.
    doc.step_started("startup:queue_restore")
    wait = server_boot.SavedQueueWait(live, lambda: False, doc, drive_root=tmp_path)
    clock[0] += wait.QUIET_SEC + 1
    wait._pause = wait.CAP_SEC
    assert wait("unreadable", cause) and named() == {"code": "unreadable"}
    assert 0 <= clock[0] - live[0] <= 0.11 and live[1]["phase"] == wait.PHASE


def test_a_main_row_the_wait_did_not_store_is_retried_as_one_row_and_only_a_stored_one_is_closed(tmp_path, monkeypatch):
    """A cause only the owner ends is shown once its strict append stored it: each later look retries it with the same
    timestamp, so a retry stays one row, and ``read`` closes only what Main holds. The first named wait starts the
    stops that need no queue, once per boot, held until the steps that read the restart's receipts end (#5136)."""
    from types import SimpleNamespace

    from ouroboros import server_boot
    from ouroboros.server_liveness import BootDocument

    doc, sent, clock, stops, stored = BootDocument(), [], [100.0], [], [False]
    monkeypatch.setattr(server_boot, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda sec: clock.__setitem__(0, clock[0] + sec)))
    monkeypatch.setattr(server_boot, "_saved_queue_notice", lambda chat, code, detail, **kw: sent.append(
        (code, kw.get("ts"), kw.get("step"), detail, chat)) or stored[0])
    monkeypatch.setattr(server_boot, "_held_boot_stops", lambda root, holding: stops.append((root, holding)))
    monkeypatch.setattr(server_boot, "_defer_update_for_saved_queue", lambda stopping, **_: None)
    monkeypatch.setattr(server_boot, "_owner_step", lambda code, *_held: f"step:{code}")
    doc.step_started("startup:queue_restore")
    wait = server_boot.SavedQueueWait([clock[0], {}, time.thread_time(), None], lambda: False, doc, drive_root=tmp_path)
    clock[0] += wait.QUIET_SEC
    assert wait("damaged", "d") and wait("damaged", "different later detail")
    wait._stops.join(5)
    assert [root for root, _ in stops] == [tmp_path] and stops[0][1](), "held while the wait is named"
    assert len(sent) == 2 and sent[0] == sent[1] and sent[0][1] and sent[0][2] == "step:damaged"
    assert wait("read", "") and len(sent) == 2, "nothing stored, nothing to close"
    assert stops[0][1](), "reading the file is not yet a completed restore"
    stored[0] = True
    assert wait("damaged", "d") and wait("damaged", "d") and wait("read", "")
    assert [row[0] for row in sent] == ["damaged"] * 3 + ["read"] and sent[2] == sent[0]
    assert len(stops) == 1
    assert stops[0][1](), "a decided queue still holds them: its restart receipt may wait yet (R4-15)"
    wait.release()
    assert not stops[0][1](), "released once the receipts' steps end: the boot's own sweep goes on"


@pytest.mark.parametrize("panic_input", [{}, {"id": "panic-1"}, None], ids=["none", "unreceived", "unreadable"])
def test_the_stops_a_waiting_boot_owes_need_no_queue_and_judge_no_current_owner(tmp_path, monkeypatch, panic_input):
    """While the saved queue waits, the previous generation's processes end with every current owner unknown. Only a
    Panic input read as one closes controls and mints remote stops; the first failed intent retries, but the model
    cancel does not. An unreadable input mints nothing. The real receipt remains the restore's to take (#5136)."""
    from types import SimpleNamespace

    from ouroboros import installation_stop, process_custody, remote_stops, server_boot
    from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
    from supervisor import state

    calls, clock, holding, left, failing = [], [0.0], [True], [2, 1, 0], ["record_owed_stops"]
    monkeypatch.setattr(server_boot, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda sec: clock.__setitem__(0, clock[0] + sec)))
    monkeypatch.setattr(process_custody, "reap_orphaned_processes",
                        lambda root, **kw: calls.append(("reap", root, kw)) or [])
    monkeypatch.setattr(installation_stop, "door_input", lambda root: panic_input)
    monkeypatch.setattr(installation_stop, "hold_input", lambda *a: calls.append(("received", a)))
    monkeypatch.setattr(state, "update_state_for", lambda root, fn, **kw: calls.append(("controls", clock[0])))
    monkeypatch.setattr(remote_stops, "remote_configured", lambda root: True)
    monkeypatch.setattr(remote_stops, "panic_stop_work", lambda root: calls.append(("unattached", root)))

    def step(name):
        def run(root, **kw):
            calls.append((name, clock[0]))
            if name in failing:
                failing.remove(name)
                raise OSError("custody busy")
            return {"operation": "refused"}
        run.__name__ = name
        return run

    for name in ("record_owed_stops", "cancel_open_model_operations"):
        monkeypatch.setattr(remote_stops, name, step(name))
    monkeypatch.setattr(remote_stops, "deliver_owed_stops", lambda root, delivered, **kw: calls.append(
        ("deliver", clock[0])) or (left.pop(0) if left else holding.__setitem__(0, False) or 0))

    server_boot._held_boot_stops(tmp_path, lambda: holding[0])
    assert calls[0] == ("reap", tmp_path, {"running_task_ids": None, "retained_purposes": {CUSTODY_PURPOSE}})
    delivered = [("deliver", 0.0), ("deliver", 60.0), ("deliver", 180.0)]
    if panic_input:
        assert calls[1:] == [("controls", 0.0), ("record_owed_stops", 0.0), delivered[0], ("cancel_open_model_operations", 0.0),
                             ("record_owed_stops", 60.0), *delivered[1:]]
    else:
        assert calls[1:] == delivered + ([("deliver", 420.0)] if panic_input is None else []), "never minted"


def test_held_boot_sends_only_owed_remote_stops_and_never_treats_a_group_as_complete(tmp_path, monkeypatch):
    """The held boot's delivery (#5136): only what already owes Emergency Stop's stop is asked, through an attach,
    until its engine accepts it; an empty task group proves no absence, a start whose POST never left asks no engine,
    one side that cannot be read keeps the other's stops, and an installation that never reached a remote engine
    reads nothing."""
    from types import SimpleNamespace

    from ouroboros import execution_domain, remote_stops

    ref, fault = {"connection": "lab"}, {"reason": remote_stops.PANIC_STOP_UNCONFIRMED}
    runs = [SimpleNamespace(run_id="r1", engine_ref=ref, containment_fault=fault),
            SimpleNamespace(run_id="r2", engine_ref=ref, containment_fault=None)]
    starts = [{"invocation_id": "i1", "containment_fault": fault, "remote_start_phase": "posting"},
              {"invocation_id": "i2", "containment_fault": fault, "remote_start_phase": "staging"}]
    words, asked, delivered = {"run": ["requested", "accepted"], "start": ["not_found", "accepted", "accepted"]}, [], set()
    monkeypatch.setattr(remote_stops, "_open_remote_runs", lambda root: runs)
    monkeypatch.setattr(remote_stops, "_open_remote_starts", lambda root: starts)
    monkeypatch.setattr(execution_domain, "recorded_ref", lambda record: ref)
    monkeypatch.setattr(remote_stops, "_best_effort_stop", lambda kind, identity, got, **kw: asked.append(
        (kind, identity, got, kw)) or words[kind].pop(0))

    assert remote_stops.deliver_owed_stops(tmp_path, delivered) == 0 and asked == []
    tmp_path.joinpath(*remote_stops.TUNNEL_HOME).mkdir(parents=True)
    attach = {"attach": True, "timeout_sec": 30.0}
    assert remote_stops.deliver_owed_stops(tmp_path, delivered, active=lambda: False) == 0 and asked == []
    assert remote_stops.deliver_owed_stops(tmp_path, delivered) == 2
    assert asked == [("run", "r1", ref, attach), ("start", "i1", ref, attach)]
    assert remote_stops.deliver_owed_stops(tmp_path, delivered) == 1, "an empty group is asked again"
    assert asked[2:] == asked[:2] and len(delivered) == 1
    assert remote_stops.deliver_owed_stops(tmp_path, delivered) == 1
    assert asked[4:] == [asked[1]], "the accepted run is not re-sent, but more members might join an accepted group"

    delivered.clear()
    words["start"].append("accepted")
    monkeypatch.setattr(remote_stops, "_open_remote_runs", lambda root: (_ for _ in ()).throw(OSError("custody")))
    with pytest.raises(OSError):
        remote_stops.deliver_owed_stops(tmp_path, delivered)
    assert asked[5:] == [("start", "i1", ref, attach)], "an unreadable side keeps the other's stops"


def test_a_newer_queue_under_a_pending_update_names_a_step_its_owner_can_take(monkeypatch):
    """Update refuses while its transaction is active, and only this boot's restore would finish it: the newer
    queue's Main row then names restoring a compatible queue. A deployment its administrator replaces asks that
    administrator, as the engine floor does (R4-21), and an installed package names its upgrade (#6067); a failed read
    keeps the step already said (#5136)."""
    from ouroboros import deployment_policy, server_boot
    from supervisor import update_merge

    monkeypatch.setattr(deployment_policy, "body_owner", lambda: "")
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    assert server_boot._owner_step("newer") == "update_ouroboros"
    monkeypatch.setattr(deployment_policy, "body_owner", lambda: "packaged_installation")
    assert server_boot._owner_step("newer") == "upgrade_ouroboros_package"
    monkeypatch.setattr(deployment_policy, "body_owner", lambda: "managed_by_deployment")
    assert server_boot._owner_step("newer") == "deploy_newer_ouroboros"
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {"phase": "pending_boot_smoke"})
    assert server_boot._owner_step("newer") == "restore_saved_queue"
    assert server_boot._owner_step("damaged") == "restore_saved_queue"
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: (_ for _ in ()).throw(OSError("marker unreadable")))
    assert server_boot._owner_step("newer", "restore_saved_queue") == "restore_saved_queue", "the step already said"
    assert server_boot._owner_step("newer") == "update_ouroboros"


def test_a_newer_queues_step_is_asked_at_each_look_and_a_changed_one_is_said_again(tmp_path, monkeypatch):
    """R4-22: the landed update's marker can read absent at the first look and present at a later one, so a newer
    queue's step turns from update_ouroboros to restore_saved_queue while the start waits. The status and Main follow
    the step it asks now, one row per cause and step; a failed read keeps the step already said (#5136)."""
    import itertools
    from types import SimpleNamespace

    from ouroboros import deployment_policy, server_boot, utils
    from ouroboros.server_liveness import BootDocument
    from supervisor import update_merge

    doc, sent, clock, marker, stamps = BootDocument(), [], [100.0], [{}], itertools.count()
    monkeypatch.setattr(utils, "utc_now_iso", lambda *_a, **_kw: f"stamp-{next(stamps)}")
    monkeypatch.setattr(server_boot, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda sec: clock.__setitem__(0, clock[0] + sec)))
    monkeypatch.setattr(server_boot, "_saved_queue_notice", lambda chat, code, detail, **kw: sent.append(
        (code, kw.get("step"), kw.get("ts"))) or True)
    monkeypatch.setattr(server_boot, "_held_boot_stops", lambda root, holding: None)
    monkeypatch.setattr(server_boot, "_defer_update_for_saved_queue", lambda stopping, **_: None)
    monkeypatch.setattr(deployment_policy, "body_owner", lambda: "")

    def active_update_tx():
        if isinstance(marker[0], Exception):
            raise marker[0]
        return marker[0]

    monkeypatch.setattr(update_merge, "active_update_tx", active_update_tx)
    doc.step_started("startup:queue_restore")
    wait = server_boot.SavedQueueWait([clock[0], {}, time.thread_time(), None], lambda: False, doc, drive_root=tmp_path)
    clock[0] += wait.QUIET_SEC
    named = lambda: doc.snapshot()["steps"][0].get("wait")  # noqa: E731
    assert wait("newer", "v9") and named() == {"code": "newer", "step": "update_ouroboros"}
    marker[0] = {"phase": "pending_boot_smoke"}
    assert wait("newer", "v9") and named() == {"code": "newer", "step": "restore_saved_queue"}
    marker[0] = OSError("marker unreadable")
    assert wait("newer", "v9") and named() == {"code": "newer", "step": "restore_saved_queue"}, "a failed read keeps it"
    assert sent == [("newer", "update_ouroboros", "stamp-0"), ("newer", "restore_saved_queue", "stamp-1")], \
        "the corrected step is a row of its own, never a retry of the first one's"


def test_the_delegated_works_restore_waits_for_the_restart_records_on_its_own_step(tmp_path, monkeypatch):
    """R4-03: a restart record the delegated work's restore cannot read yet holds the start on that step, named there
    as ``restart_record`` (never as the queue, and no row in Main), under the boot's one wait and the stops it holds;
    the hold ends with the step (#5136)."""
    from types import SimpleNamespace

    from ouroboros import delegate_recovery, server_boot
    from ouroboros.server_liveness import BootDocument

    doc, clock, reads, holds = BootDocument(), [100.0], [], []
    monkeypatch.setattr(server_boot, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda sec: clock.__setitem__(0, clock[0] + sec)))
    monkeypatch.setattr(server_boot, "_saved_queue_notice", lambda *_a, **_kw: pytest.fail("a row in Main"))
    monkeypatch.setattr(server_boot, "_defer_update_for_saved_queue", lambda stopping, **_: None)
    monkeypatch.setattr(server_boot, "start_held_boot_stops", lambda root, holding: holds.append(holding) or object())
    monkeypatch.setattr(server_boot.SavedQueueWait, "QUIET_SEC", 0)
    named = lambda: next(row.get("wait") for row in doc.snapshot()["steps"]  # noqa: E731
                         if row["name"] == "startup:delegate_pre_adopt")

    def pre_adopt(root, pending):
        assert root == tmp_path and pending == [{"id": "t1"}]
        reads.append(named())
        if len(reads) < 4:
            raise PermissionError(13, "restart record")

    monkeypatch.setattr(delegate_recovery, "pre_adopt_planned_handoffs", pre_adopt)
    doc.step_started("startup:queue_restore")
    wait = server_boot.SavedQueueWait([clock[0], {}, time.thread_time(), None], lambda: False, doc, drive_root=tmp_path)
    assert wait("read", ""), "the queue was read: the restore's own step ends"
    doc.step_ended("startup:queue_restore")
    doc.step_started("startup:delegate_pre_adopt")
    server_boot.restore_delegated_work(tmp_path, [{"id": "t1"}], wait, lambda: False)
    assert reads == [None] + [{"code": "restart_record"}] * 3, reads
    assert len(holds) == 1 and not holds[0](), "the stops held for it end with the step"
    doc.step_ended("startup:delegate_pre_adopt")
    assert named() is None


def test_a_restart_receipt_that_cannot_be_spent_keeps_an_earlier_panics_stops_going(tmp_path, monkeypatch):
    """R4-15: a readable queue under an earlier, unreceived Panic is applied, but its restart receipt cannot be spent
    yet. The start waits on ``restart_record`` while the stops that Panic owes, which need no receipt, are delivered;
    the model is cancelled once and the Panic stays unreceived for the boot's own recovery. The hold ends only with
    the step that releases it (#5136)."""
    import threading

    from ouroboros import delegate_recovery as dr, process_custody, remote_stops, server_boot
    from ouroboros.installation_stop import door_input, write_panic_input
    from ouroboros.server_liveness import BootDocument
    from supervisor import queue_snapshot, restart_returns, restart_retention as rr
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_restart_saved_work import _ack, _working_run

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _working_run(tmp_path, workers, "kept")
    assert rr.prepare_restart_returns(tmp_path, workers.RUNNING, [], transaction_id="original") == {"kept"}
    assert queue.persist_queue_snapshot(reason="first_stop") is True
    _ack(tmp_path, "original")
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    dr.receive_restart_return(tmp_path)
    workers.RUNNING.clear()
    queue_snapshot._RESTORED.clear()
    queue.init(tmp_path, restore_owed=True)
    write_panic_input(tmp_path)
    panic = door_input(tmp_path)
    assert panic, "an earlier Panic this start has not received"

    events, waits, lock, doc = [], [], threading.Lock(), BootDocument()

    def note(name, result=None):
        with lock:
            events.append(name)
        return result

    spend = restart_returns.consume_return_transaction

    def consume(root, row):
        waits.append(doc.snapshot()["steps"][0].get("wait"))
        with lock:
            delivered = "delivered" in events
        if not delivered:
            raise OSError("fixture: the restart receipt cannot be written yet")
        note("receipt_spent")
        return spend(root, row)

    monkeypatch.setattr(process_custody, "reap_orphaned_processes", lambda root, **_kw: [])
    monkeypatch.setattr(remote_stops, "remote_configured", lambda root: True)
    monkeypatch.setattr(remote_stops, "record_owed_stops", lambda root: note("recorded"))
    monkeypatch.setattr(remote_stops, "deliver_owed_stops", lambda root, delivered, **_kw: note("delivered", 0))
    monkeypatch.setattr(remote_stops, "cancel_open_model_operations", lambda root, **_kw: note("model_cancel"))
    monkeypatch.setattr(restart_returns, "consume_return_transaction", consume)
    monkeypatch.setattr(server_boot, "_defer_update_for_saved_queue", lambda stopping, **_: False)
    monkeypatch.setattr(server_boot.SavedQueueWait, "QUIET_SEC", 0)
    deadline = time.monotonic() + 10  # a hold that ended at the read would never deliver: the wait gives up here
    doc.step_started("startup:queue_restore")
    wait = server_boot.SavedQueueWait([time.monotonic(), {}, time.thread_time(), None],
                                      lambda: time.monotonic() > deadline, doc, drive_root=tmp_path)
    restored = queue.restore_pending_from_snapshot(waiting=wait)

    assert restored is not None and "receipt_spent" in events, (restored, events)
    assert events.index("delivered") < events.index("receipt_spent"), events
    assert waits[0] is None and {"code": "restart_record"} in waits[1:], "named as the records' wait, not the queue's"
    assert dr._read_restart_transaction(tmp_path, "original")["returns_restored_at"], "spent once it could be"
    assert "kept" in {row["id"] for row in workers.PENDING}
    held = wait._stops
    wait.release()
    held.join(5)
    assert not held.is_alive()
    assert events.count("model_cancel") == 1, events
    assert door_input(tmp_path) == panic, "the wait received no Panic: the boot's own recovery does"


def test_a_lifespan_entered_again_waits_for_its_own_supervisor_before_its_update_is_judged(
        boot_app, monkeypatch, native_boot_update):
    """R4-08: services start the update finalizer before the extensions let this lifespan's supervisor start. A
    lifespan entered again in one process forgets the earlier generation's init outcome first, so that generation's
    failed init is no second failure of this one: the finalizer judges the outcome this generation's supervisor gives
    (#5136)."""
    from starlette.testclient import TestClient

    from ouroboros import body_adoption, extension_loader
    from ouroboros.gateway import update_progress
    from supervisor import git_ops, git_ops_updates, update_merge

    srv, _drive_root = boot_app
    judged, (reload_release, reload_entered, started) = [], (threading.Event() for _ in range(3))

    def slow_reload(_root, _reader, *, repo_path=None):
        reload_entered.set()
        assert reload_release.wait(30)
        return {}

    def supervisor(_settings):
        started.set()
        srv._bootstrap_ok = True
        return _ready_supervisor(srv)

    monkeypatch.setattr(extension_loader, "reload_all", slow_reload)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _settings: True)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", supervisor)
    monkeypatch.setattr(srv, "_boot_managed_update_tasks", native_boot_update)
    monkeypatch.setattr(git_ops_updates, "colab_checkout_kind", lambda _repo: "")
    monkeypatch.setattr(update_merge, "finalize_managed_update_on_boot", lambda **kw: judged.append(kw) or {})
    monkeypatch.setattr(body_adoption, "settle_on_boot", lambda *_a, **_kw: None)
    monkeypatch.setattr(git_ops, "advance_recovery_point", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv.server_boot, "run_boot_update_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_progress, "_boot_settled", threading.Event())
    monkeypatch.setattr(update_progress, "_boot_deferred", [])
    monkeypatch.setattr(update_progress, "notify_changed", lambda: None)
    # The lifespan before this one, in this process: its supervisor's init failed.
    srv._supervisor_init_done.set()
    monkeypatch.setattr(srv, "_supervisor_error", "Supervisor init failed: the earlier lifespan's")
    monkeypatch.setattr(srv, "_bootstrap_ok", False)
    try:
        with TestClient(srv.app):
            assert reload_entered.wait(10), "services ran: the finalizer is out, the supervisor not yet started"
            assert not srv._supervisor_init_done.is_set()
            assert srv._supervisor_error is None and srv._bootstrap_ok is None
            assert not started.is_set()
            time.sleep(0.6)  # past the finalizer's own 0.5 s look at the outcome
            assert judged == [], "the earlier generation's failure is not this one's"
            reload_release.set()
            assert started.wait(10), "the supervisor starts once the extensions ended"
            _wait(lambda: judged, what="the finalizer's judgement of this generation")
            assert judged == [{"supervisor_ready": True, "check_return_source": update_progress.check_return_source}]
    finally:
        reload_release.set()
        for thread in threading.enumerate():
            if thread.name == "boot-managed-update":
                thread.join(10)


def test_settings_and_chat_survive_a_pending_update_smoke(boot_app, native_boot_update, monkeypatch):
    import json
    from contextlib import nullcontext

    from starlette.testclient import TestClient

    from ouroboros import config, server_process, settings_tier_boot
    from ouroboros.composer_cognition import model_choice_token
    from ouroboros.gateway import settings as settings_gateway, update_progress
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as roles
    from supervisor import git_ops, git_ops_updates, update_merge
    from tests._dialogue import chat_rows

    srv, root = boot_app
    path = root / "settings.json"
    source = "a" * 40
    tx = {"phase": "pending_boot_smoke", "attempt_id": "synthetic-update", "merge_commit": source}
    entered, release, cleared = threading.Event(), threading.Event(), threading.Event()
    path.write_text(json.dumps({"OUROBOROS_RUNTIME_MODE": "cyber_pro", "TOTAL_BUDGET": 200,
                                "OUROBOROS_MODEL": "claudexor::codex=gpt-6.1-sol",
                                "OUROBOROS_MAIN_CHAT_PROCESSING": "standard",
                                roles: json.dumps({"main": "fast"})}), encoding="utf-8")
    monkeypatch.setattr(settings_tier_boot, "_pending", None)
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    monkeypatch.setattr(srv, "DATA_DIR", root)
    monkeypatch.setattr(srv, "load_settings", config.load_settings)
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: source)
    monkeypatch.setattr(update_merge, "read_update_tx_strict",
                        lambda **_: ("absent", {}) if cleared.is_set() else ("valid", tx))
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: tx)
    monkeypatch.setattr(srv.server_boot, "pending_transition", lambda: "update")
    monkeypatch.setattr(srv.store_switch, "capture_history_handoff", nullcontext)
    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _: True)

    def start_supervisor(_settings):
        srv._bootstrap_ok = True
        return _ready_supervisor(srv)

    monkeypatch.setattr(srv, "_start_supervisor_if_needed", start_supervisor)
    monkeypatch.setattr(settings_gateway, "_start_supervisor_if_needed_for_request", lambda *a, **k: False)
    monkeypatch.setattr(srv, "_boot_managed_update_tasks", native_boot_update)
    monkeypatch.setattr(git_ops_updates, "colab_checkout_kind", lambda _: "")
    monkeypatch.setattr(srv.body_adoption, "settle_on_boot", lambda *a, **k: None)
    monkeypatch.setattr(git_ops, "advance_recovery_point", lambda *a, **k: None)
    monkeypatch.setattr(srv.server_boot, "run_boot_update_check", lambda *a, **k: None)
    monkeypatch.setattr(update_progress, "notify_changed", lambda: None)

    async def no_peer(*_args, **_kwargs):
        pass

    def pending(*, supervisor_ready, check_return_source):
        assert supervisor_ready is True
        assert check_return_source is update_progress.check_return_source
        entered.set()
        assert release.wait(30)
        cleared.set()
        return {"finalized": True, "observed": {"outcome": "applied", "attempt_id": tx["attempt_id"],
                                                "commit": source}}

    monkeypatch.setattr(srv.server_boot, "serve_peer_door", no_peer)
    monkeypatch.setattr(srv.server_boot, "serve_host_service", no_peer)
    monkeypatch.setattr(update_merge, "finalize_managed_update_on_boot", pending)

    def save(client, budget):
        response = client.post("/api/settings", json={"TOTAL_BUDGET": budget})
        assert response.is_success, response.text
        disk = json.loads(path.read_text(encoding="utf-8"))
        assert disk["TOTAL_BUDGET"] == budget
        return disk

    try:
        with TestClient(srv.app) as client:
            try:
                assert entered.wait(12), _health(client)["boot"]
                _wait(lambda: _health(client)["boot"]["dialogue_ready"], what="dialogue during Update smoke")
                early = save(client, 201)
                assert settings_tier_boot.preserving(root)
                assert json.loads(early[roles])["main"] == "fast" and "_role_acceleration" not in early
                shown = client.get("/api/state").json()["main_chat"]
                choice = {"scope": "main_chat", "processing": "fast", "if_target": shown["processing_target"]}
                before = path.read_bytes()
                refused = client.post("/api/owner/chat-processing", json=choice)
                assert refused.status_code == 409 and refused.json()["code"] == "processing_update_pending", refused.text
                assert path.read_bytes() == before
                shown = client.get("/api/state").json()["main_chat"]
                with client.websocket_connect("/ws") as ws:
                    ws.send_json({"type": "chat", "content": "keep this text", "chat_id": 1,
                                  "client_message_id": "early-t-1", "sender_session_id": "s1",
                                  "new_work": model_choice_token("", shown["model_choice"])})
                    echo = ws.receive_json()
                    if echo.get("type") == "connection_profile":
                        echo = ws.receive_json()
                rows = [r for r in chat_rows(root) if r.get("client_message_id") == "early-t-1"]
                assert echo["ingress_accepted"] and len(rows) == 1 and rows[0]["text"] == "keep this text"
                assert rows[0]["new_work"]["processing_choice"] == "standard"
            finally:
                release.set()
            _wait(lambda: not settings_tier_boot.preserving(root), what="confirmed Update boot")
            picked = client.post("/api/owner/chat-processing", json=choice)
            assert picked.is_success and picked.json()["processing_choice"] == "fast", picked.text
            late = save(client, 202)
            assert json.loads(late[roles])["main"] is None and late["_role_acceleration"]
    finally:
        release.set()
        for worker in threading.enumerate():
            if worker.name == "boot-managed-update":
                worker.join(5)


def test_only_the_boot_that_loaded_the_pending_updates_commit_can_defer_its_checks(monkeypatch):
    from ouroboros import server_boot, server_process
    from ouroboros.gateway import update_progress
    from supervisor import update_merge

    tx = {"attempt_id": "bound", "phase": "pending_boot_smoke", "merge_commit": "b" * 40}
    published = []
    monkeypatch.setattr(update_progress, "defer_boot", lambda stopped, **kw: published.append(kw["queue_tx"]))
    status = ["valid"]
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: (status[0], tx))
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: "a" * 40)
    server_boot._defer_update_for_saved_queue(lambda: False)
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: tx["merge_commit"])
    for phase, read, stopped in [("applying_replace", "valid", False), ("pending_boot_smoke", "future", False),
                                 ("pending_boot_smoke", "valid", True), ("pending_boot_smoke", "valid", False)]:
        tx["phase"], status[0] = phase, read
        server_boot._defer_update_for_saved_queue(lambda: stopped)
    assert published == [(tx["attempt_id"], tx["merge_commit"])]


def test_an_old_asgi_finalizer_cannot_take_the_successors_init_outcome(boot_app, monkeypatch, native_boot_update):
    """Leave A inside the init wait until B clears the global stop and publishes a known bad init."""
    from contextlib import nullcontext

    from starlette.testclient import TestClient

    from ouroboros.gateway import update_progress
    from supervisor import git_ops, git_ops_updates, update_merge

    srv, _ = boot_app
    first, judged, after_release, initializing_b = [], [], [], threading.Event()
    first_waiting, release_first = threading.Event(), threading.Event()
    real_wait = srv.server_boot.wait_init_outcome

    def wait_init(done, stopping):
        if first:
            return real_wait(done, stopping)
        first.append(threading.current_thread())
        first_waiting.set()
        assert release_first.wait(20), "test did not release A"
        after_release.append((done.is_set(), srv._supervisor_stop.is_set()))
        return done.is_set() and not stopping()

    def initialize(_settings):
        if not initializing_b.is_set():
            return False  # A never produced an init verdict
        srv._supervisor_error = "B failed its own startup"
        srv._bootstrap_ok = False
        srv._supervisor_init_done.set()
        return True

    monkeypatch.setattr(srv, "has_startup_ready_provider", lambda _: True)
    monkeypatch.setattr(srv, "_start_supervisor_if_needed", initialize)
    monkeypatch.setattr(srv, "_boot_managed_update_tasks", native_boot_update)
    monkeypatch.setattr(srv.store_switch, "capture_history_handoff", nullcontext)
    monkeypatch.setattr(srv.server_boot, "wait_init_outcome", wait_init)
    monkeypatch.setattr(srv.server_boot, "run_boot_update_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(srv.body_adoption, "settle_on_boot", lambda *_a, **_kw: None)
    monkeypatch.setattr(git_ops, "advance_recovery_point", lambda *_: None)
    monkeypatch.setattr(git_ops_updates, "colab_checkout_kind", lambda _: "")
    monkeypatch.setattr(update_merge, "finalize_managed_update_on_boot", lambda **kw: judged.append(kw) or {})
    monkeypatch.setattr(update_progress, "notify_changed", lambda: None)
    try:
        with TestClient(srv.app):
            assert first_waiting.wait(10), "A never reached finalization"
        initializing_b.set()
        with TestClient(srv.app):
            _wait(lambda: judged, what="B's own finalization")
            assert judged == [{"supervisor_ready": False}]
            release_first.set()
            first[0].join(10)
            assert not first[0].is_alive()
            assert after_release == [(True, False)], "A saw the shared init set and the shared stop cleared"
            assert judged == [{"supervisor_ready": False}], "A counted B's failed init as a second verdict"
    finally:
        release_first.set()
        for thread in threading.enumerate():
            if thread.name == "boot-managed-update":
                thread.join(10)


def test_stop_during_queue_rpc_and_concurrent_first_callers_share_the_attempt(tmp_path, monkeypatch, fresh_bus):
    from concurrent.futures import wait
    from types import SimpleNamespace
    from ouroboros import server_boot
    from ouroboros.server_liveness import BootDocument
    from supervisor import event_observation

    workers = fresh_bus
    stop, entered, release = threading.Event(), threading.Event(), threading.Event()
    calls, returned, endpoint = [], [], object()
    class Manager:
        _process = SimpleNamespace(pid=0, exitcode=None, is_alive=lambda: False)
        def __init__(self, **_kw):
            calls.append("construct")
        def start(self, **_kw):
            calls.append("start")
        def Queue(self):  # noqa: N802 - the registered typeid
            calls.append("queue")
            entered.set()
            assert release.wait(5)
            return endpoint
        def shutdown(self):
            calls.append("shutdown")
    monkeypatch.setattr(event_observation, "EventQueueManager", Manager)
    monkeypatch.setattr(server_boot.store_switch, "wait_ready", lambda *_a, **_kw: {"status": "published"})
    future = server_boot.prepare_event_queue(tmp_path, stop.is_set, BootDocument())
    assert entered.wait(3)
    legacy = threading.Thread(target=lambda: returned.append(workers.get_event_q()), daemon=True)
    legacy.start()
    stop.set()
    try:
        assert server_boot.wait_event_queue(stop.is_set) is False
        assert not future.done(), "Stop returned while the queue RPC is still held"
    finally:
        release.set()
        legacy.join(5)
        assert wait([future], timeout=5).done
        workers.shutdown_event_q()
    assert future.result() is endpoint and returned == [endpoint]
    assert calls == ["construct", "start", "queue", "shutdown"]


def test_every_start_step_the_ui_names_is_one_the_server_produces():
    """The start's words (web/modules/host_starting_status.js START_STEPS) name only steps a producer records: the
    supervisor's ``run_startup_phase`` sub-steps, the lifespan's coordinator steps and the head start's own step.
    A renamed producer step would otherwise leave the bar saying "finishing startup" over real work."""
    import ast
    import pathlib
    import re

    repo = pathlib.Path(__file__).resolve().parents[1]
    named = set(re.findall(r"\['([^']+)', '[^']+'\]", re.search(
        r"const START_STEPS = \[(.*?)\];", (repo / "web/modules/host_starting_status.js").read_text(encoding="utf-8"),
        re.S).group(1)))
    produced = set()
    for path in ("server.py", "ouroboros/server_boot.py"):
        for node in ast.walk(ast.parse((repo / path).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in {"run_startup_phase", "step"}:
                produced.update(arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
            pair = isinstance(node, ast.Tuple) and len(node.elts) == 2 and isinstance(node.elts[0], ast.Constant)
            if pair and isinstance(node.elts[0].value, str) and isinstance(node.elts[1], (ast.Lambda, ast.Name)):
                produced.add(node.elts[0].value)  # a coordinator step: (name, callable)
    assert {"skills", "extensions", "startup:event_queue", "startup:worker_spawn"} <= produced, sorted(produced)
    assert named and named <= produced, sorted(named - produced)
