"""The local recovery point follows the commits this installation proved, and a fallback to it goes
through the store-switch owner (``supervisor/git_ops_reset.py``). Real Git in tmp.

A ready boot moves ``ouroboros-stable`` (``update-ref``, local, never pushed) to the commit whose import
smoke passed in that process on a clean, launcher-managed dev checkout, an update being finalized
included; never live HEAD. A start whose dev branch fails its smoke never boots a recovery point that
cannot read this installation's stores: it stops with a typed failure; one that can gets the stores
handed off and is checked out as before, the dev branch untouched.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading

import pytest

from ouroboros.dialogue_store import THREAD_FORMAT
from supervisor import git_ops, git_ops_reset
from tests._git_ops_recovery_shared import _git
from tests.test_git_bootstrap_receipt import bootstrap  # noqa: F401 - the shared real-Git fixture

STORES = ("ouroboros/store.py", "ouroboros/usage_store.py", "ouroboros/evidence_packs.py", "ouroboros/dialogue_store.py")


@pytest.fixture
def managed(bootstrap, monkeypatch):  # noqa: F811
    repo, drive, calls = bootstrap
    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")
    monkeypatch.setenv("OUROBOROS_MANAGED_REPO_DIR", str(repo))  # what the launcher passes (git_ops.launcher_managed_repo_matches)
    monkeypatch.setattr(git_ops_reset, "_SMOKED", {})  # one process: one generation
    first = _git(repo, "rev-list", "--max-parents=0", "HEAD")
    _git(repo, "branch", "ouroboros-stable", first)
    return repo, drive, calls, first


def _stable(repo) -> str:
    return _git(repo, "rev-parse", "ouroboros-stable")


@pytest.fixture
def colab_boot(managed, monkeypatch):
    import server
    from supervisor import git_ops_updates

    repo, drive, _calls, first = managed
    monkeypatch.delenv("OUROBOROS_MANAGED_BY_LAUNCHER")
    monkeypatch.delenv("OUROBOROS_MANAGED_REPO_DIR")
    monkeypatch.setattr(git_ops_updates, "LEGACY_COLAB_REPO_DIR", repo.resolve())
    monkeypatch.setattr(server, "REPO_DIR", repo)
    monkeypatch.setattr(server, "DATA_DIR", drive)
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED", False)
    monkeypatch.setattr(git_ops, "BRANCH_STABLE", "ouroboros-stable")
    meta = repo / ".git" / git_ops.MANAGED_REPO_META_NAME
    meta.write_text(json.dumps({
        "schema_version": 1, "colab_source_mode": True, "source_sha": first, "source_branch": "main",
        "managed_remote_name": "managed", "managed_remote_url": "https://example.test/official.git",
        "managed_remote_branch": "main", "managed_local_branch": "ouroboros",
        "managed_local_stable_branch": "ouroboros-stable", "managed_remote_stable_branch": "ouroboros-stable",
    }), encoding="utf-8")
    return server, meta, managed


def _arm_colab_server_phase(server, monkeypatch, repo, drive, served_sha, ready, bootstrap_ok, *, error=None,
                           steps_complete=True):
    from contextlib import nullcontext

    from ouroboros.gateway import update_progress
    from ouroboros.server_liveness import BootDocument
    from supervisor import update_merge

    observed = []
    real_observe = update_progress.observe_boot

    def observe(*args, **kwargs):
        result = real_observe(*args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(server, "REPO_DIR", repo)
    monkeypatch.setattr(server, "DATA_DIR", drive)
    monkeypatch.setattr(server, "_COLAB_BOOT_SOURCE", (repo.resolve(), served_sha))
    monkeypatch.setattr(server, "_LAUNCHER_MANAGED", False)
    monkeypatch.setattr(server, "_bootstrap_ok", bootstrap_ok)
    monkeypatch.setattr(server, "_supervisor_ready", ready)
    done = threading.Event()
    done.set()
    monkeypatch.setattr(server, "_supervisor_init_done", done)
    monkeypatch.setattr(server, "_supervisor_stop", threading.Event())
    monkeypatch.setattr(server, "_supervisor_error", error)
    monkeypatch.setattr(server, "_restart_requested", threading.Event())
    monkeypatch.setattr(server, "_exit_signalled", threading.Event())
    monkeypatch.setattr(server, "_wait_for_supervisor_update_finalize", lambda: True)
    document = BootDocument()
    document.serving()
    if steps_complete:
        document.steps_done()
    monkeypatch.setattr(server.server_boot, "BOOT", document)
    monkeypatch.setattr(server.store_switch, "capture_history_handoff", nullcontext)
    monkeypatch.setattr(server.body_adoption, "settle_on_boot", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_progress, "_boot_settled", threading.Event())
    monkeypatch.setattr(update_progress, "_boot_deferred", [], raising=False)  # absent before the #4742 follow-up
    monkeypatch.setattr(update_progress, "notify_changed", lambda: None)
    monkeypatch.setattr(update_progress, "observe_boot", observe)
    monkeypatch.setattr(update_merge, "external_host_restart_smoke", lambda: {"ok": True})
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda **_: {})
    monkeypatch.setattr(server, "broadcast_ws_sync", lambda *_: None)
    monkeypatch.setattr("ouroboros.update_letter.runtime_status", lambda _: {})
    monkeypatch.setattr("ouroboros.update_letter.refresh_after_check", lambda _: None)
    return observed


@pytest.mark.parametrize("case", ["legacy_idle", "bound_idle", "applied_legacy_tx", "providerless", "unready", "failed_import",
                                  "moved_legacy", "ordinary_source", "wrong_source_snapshot", "wrong_executing_repo",
                                  "not_applied", "pending_store_switch", "git-override-at-finalization"])
def test_colab_recovery_point_follows_only_a_ready_smoked_generation(colab_boot, monkeypatch, case):
    from supervisor import git_ops_updates, update_merge

    server, meta, (repo, drive, calls, first) = colab_boot
    head = _git(repo, "rev-parse", "HEAD")
    assert head != first and not git_ops._is_launcher_managed_repo()
    if case in {"bound_idle", "pending_store_switch"}:
        meta.write_text(json.dumps({**json.loads(meta.read_bytes()), "managed_repo_dir": str(repo.resolve())}), encoding="utf-8")
    elif case == "ordinary_source":
        meta.unlink()
    if case in {"bound_idle", "moved_legacy"}:
        monkeypatch.setattr(git_ops_updates, "LEGACY_COLAB_REPO_DIR", repo / "elsewhere")
    wrong_boot = case in {"wrong_source_snapshot", "wrong_executing_repo"}
    if case in {"applied_legacy_tx", "providerless", "unready", "failed_import"} or wrong_boot:
        stash = {}
        if wrong_boot:
            (repo / "owner.txt").write_text("local work, not restored yet\n", encoding="utf-8")
            status, sha, _error = update_merge.stash_local_changes_for_update("wrong-colab-boot")
            assert status == "ok" and sha and not (repo / "owner.txt").exists()
            stash = {"stash_sha": sha}
            git_ops._write_update_intent({"target_sha": head, "branch": "ouroboros"})
        update_merge.write_update_tx({
            "phase": "pending_boot_smoke", "strategy": "replace", "pre_update_sha": first, "merge_commit": head,
            "target_sha": head, "pre_update_branch": "ouroboros", "pre_restart_smoke": "passed",
            **stash,
        })
        if wrong_boot:
            markers = [repo / ".git" / name for name in
                       (update_merge.UPDATE_TX_MARKER_NAME, git_ops.UPDATE_INTENT_MARKER_NAME)]
            original_markers = [p.read_bytes() for p in markers]
    if case == "legacy_idle":
        assert git_ops.import_test()["ok"]
        monkeypatch.setattr(git_ops_reset, "_SMOKED", {})  # exact durable cache hit on the next generation
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *_: None)
    if case == "failed_import":
        _failing_dev_smoke(monkeypatch, repo, head)
    ok = None
    if case != "providerless":
        ok, detail = server._bootstrap_supervisor_repo({})
        assert ok is (case != "failed_import"), detail
    if case == "legacy_idle":
        assert calls == ["smoke"]

    supervisor_ready = threading.Event()
    if case not in {"unready", "providerless"}:
        supervisor_ready.set()
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive,
        first if case == "wrong_source_snapshot" else head, supervisor_ready, ok,
        error="startup failed" if case == "unready" else None, steps_complete=case != "providerless")
    if case == "wrong_executing_repo":
        monkeypatch.setattr(server, "_COLAB_BOOT_SOURCE", ((repo / "other").resolve(), head))
    settled, sent = [], []
    monkeypatch.setattr(server.body_adoption, "settle_on_boot", lambda *_a, **_kw: settled.append(True))
    monkeypatch.setattr(server, "broadcast_ws_sync", sent.append)
    if case == "providerless":
        initialized = threading.Event()
        initialized.set()
        monkeypatch.setattr(server, "_supervisor_init_done", initialized)

        def publish_after_init(_timeout):
            assert initialized.is_set() and not observed and calls == []
            supervisor_ready.set()  # _after_extensions publishes readiness later
            server.server_boot.BOOT.steps_done()
            return False

        monkeypatch.setattr(server._supervisor_stop, "wait", publish_after_init)
    if case == "not_applied":
        monkeypatch.setattr(update_merge, "_finalize_managed_update_locked", lambda _ready: {
            "finalized": True, "observed": {"outcome": "not_applied", "commit": head},
        })
    if case == "pending_store_switch":
        # A ready generation with independent smoke may still observe an open store transition.
        # It may settle its local Git boot but must not change the intent or endorse a recovery point.
        store_switch = server.store_switch
        store_switch.record_switch_intent(drive, target_sha=first, target_ref=first, reason="test", door="update_replace")
        switch_intent = drive / store_switch.INTENT_REL
        pending = switch_intent.read_bytes()
    if case == "git-override-at-finalization":
        # The launch's witnessed HEAD still matches; the inherited Git target must stop promotion.
        with monkeypatch.context() as redirected:
            redirected.setenv("GIT_DIR", str(repo / ".git"))
            server._boot_managed_update_tasks()
        assert observed == [{"finalized": False, "reason": "colab_boot_source_mismatch"}] and not settled
        assert sent == [{"type": "update_status_ready", "available": False, "check_ok": False}]
    else:
        server._boot_managed_update_tasks()
    assert len(observed) == 1
    if case == "pending_store_switch":
        assert observed[0] == {"finalized": False, "reason": "no pending update"}
        assert calls == ["smoke"] and switch_intent.read_bytes() == pending
    if case == "providerless":
        assert observed[0].get("finalized") is True and calls == ["smoke"]
    if wrong_boot:
        assert observed[0] == {"finalized": False, "reason": "colab_boot_source_mismatch"}
        assert [p.read_bytes() for p in markers] == original_markers
        assert not (repo / "owner.txt").exists() and sha in _git(repo, "stash", "list", "--format=%H")
        # Unproven source: nothing settles, yet the panel's wait for this boot's status is released.
        assert not settled and [m["type"] for m in sent] == ["update_status_ready"]
    promotes = case in {"legacy_idle", "bound_idle", "applied_legacy_tx", "providerless"}
    assert _stable(repo) == (head if promotes else first)
    assert _git(repo, "rev-parse", "HEAD") == head and "reset" not in calls
    tx = update_merge.read_update_tx()
    assert bool(tx) is (wrong_boot or case in {"unready", "failed_import"})
    if case in {"unready", "failed_import"}:
        assert tx.get("boot_attempts", 0) == 1


@pytest.mark.parametrize("outcome", ["ready", "stopped", "store_failed_twice", "smoke_failed_twice", "supervisor_failed_twice"])
def test_colab_landed_update_waits_for_the_document_and_counts_confirmed_boot_failures(colab_boot, monkeypatch, outcome):
    from ouroboros import server_boot, server_liveness
    from supervisor import update_merge

    server, _meta, (repo, drive, calls, first) = colab_boot
    head = _git(repo, "rev-parse", "HEAD")
    git_ops._write_update_intent({"target_sha": head, "branch": "ouroboros"})
    update_merge.write_update_tx({
        "phase": "pending_boot_smoke", "strategy": "replace", "pre_update_sha": first,
        "merge_commit": head, "target_sha": head, "pre_update_branch": "ouroboros", "pre_restart_smoke": "passed",
    })
    tx = update_merge._update_tx_marker_path()
    intent = repo / ".git" / git_ops.UPDATE_INTENT_MARKER_NAME
    files = (repo / "value.txt", tx, intent)
    original = [path.read_bytes() for path in files]
    rollback = []

    def rollback_probe(_tx, reason):
        rollback.append(reason)
        return False, "rollback selected", {}

    monkeypatch.setattr(update_merge, "_boot_smoke_rollback", rollback_probe)
    if outcome == "smoke_failed_twice":
        _failing_dev_smoke(monkeypatch, repo, head)

    for boot_number in range(2 if outcome.endswith("_twice") else 1):
        ready = threading.Event()
        if outcome not in {"store_failed_twice", "supervisor_failed_twice"}:
            ready.set()
        error = "supervisor initialization failed" if outcome == "supervisor_failed_twice" else None
        observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, head, ready, None, error=error, steps_complete=False)
        document = server_boot.BOOT
        stop = server._supervisor_stop
        completed = []
        before_boot = [path.read_bytes() for path in files]

        def complete_boot(_timeout):
            assert [path.read_bytes() for path in files] == before_boot
            assert _stable(repo) == first and not observed
            assert document.phase(supervisor_done=server._supervisor_init_done.is_set()) == "serving"
            completed.append(True)
            if outcome == "stopped":
                stop.set()
                return True

            def optional_step():
                raise RuntimeError("optional MCP is unavailable")

            server_liveness.run_boot_steps([
                ("mcp", optional_step),
                ("store", lambda: server_boot.wait_store_published(drive, stop, document)),
                ("supervisor_outcome", lambda: server_boot.wait_supervisor_outcome(ready, lambda: error, stop, document)),
            ], stop=stop.is_set, document=document)
            return False

        status = "error" if outcome == "store_failed_twice" else "published"
        monkeypatch.setattr(server.store_switch, "wait_ready", lambda *_a, **_kw: {"status": status})
        monkeypatch.setattr(stop, "wait", complete_boot)
        if not ready.is_set():
            # The existing coordinator's wait short-circuits on the failed document.
            monkeypatch.setattr(ready, "wait", lambda _seconds: False)
        server._boot_managed_update_tasks()
        assert completed == [True]  # a task-ready flag alone did not reach the finalizer
        if outcome != "stopped":
            assert document.snapshot(jobs=False)["steps"][0]["state"] == "failed"  # optional failure did not fail the phase
        if outcome in {"stopped", "store_failed_twice"}:
            assert not observed and not rollback and not calls
            assert [path.read_bytes() for path in files] == original and _stable(repo) == first
        elif outcome == "ready":
            assert len(observed) == 1 and observed[0]["finalized"] is True
            assert not tx.exists() and not intent.exists() and _stable(repo) == head
        elif boot_number == 0:
            assert len(observed) == 1 and update_merge.read_update_tx()["boot_attempts"] == 1 and not rollback
        else:
            assert len(observed) == 1 and rollback == ["post_boot_smoke_failed"] and _stable(repo) == first


@pytest.mark.parametrize("entry", ["module", "module_url", "script", "web", "old_web", "stale_script", "worker"])
def test_colab_server_attests_before_other_body_imports(colab_boot, monkeypatch, tmp_path, entry):
    """Real interpreter entries, inert CLI/server. A local ref moves in the very first imported body module.

    ``server.py``, like an ``ouroboros-web`` script an earlier install wrote, compiles ``server.py`` before the
    package: that loaded code must be the witnessed commit's ``server.py``, or there is no witness."""
    import ouroboros
    from ouroboros import server_process

    server, _meta, (repo, _drive, _calls, _first) = colab_boot
    script = repo / "server.py"
    script.write_text("import json, ouroboros\nprint(json.dumps(ouroboros._SERVER_ENTRY_SOURCE))\n", encoding="utf-8")
    _git(repo, "add", "server.py")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "server entry")
    if entry == "stale_script":  # the bytes that run are not the commit HEAD names
        script.write_text(script.read_text(encoding="utf-8") + "STALE = True\n", encoding="utf-8")
    before = _git(repo, "rev-parse", "HEAD")
    after = _git(repo, "commit-tree", "HEAD^{tree}", "-p", before, "-m", "next checkout")
    package = repo / "ouroboros"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").write_bytes(pathlib.Path(ouroboros.__file__).read_bytes())
    (package / "version.py").write_text("import subprocess\n"
        f"subprocess.run(['git', 'update-ref', 'HEAD', '{after}', '{before}'], check=True)\n"
        "def get_version(): return 'fixture'\n", encoding="utf-8")
    (package / "cli.py").write_text("import server\n", encoding="utf-8")
    web, old_web = (tmp_path / folder / "ouroboros-web" for folder in ("bin", "old"))
    for console, module in ((web, "ouroboros.cli"), (old_web, "server")):  # today's entry loads the package first
        console.parent.mkdir()
        console.write_text(f"import {module}\n", encoding="utf-8")
    args = {"module": ["-m", "ouroboros.cli", "server", "--no-ui"],
            "module_url": ["-m", "ouroboros.cli", "--url", "http://127.0.0.1:1", "server"],
            "script": [str(script)], "stale_script": [str(script)], "web": [str(web)], "old_web": [str(old_web)],
            "worker": ["-c", "import runpy,sys; sys.argv=['server.py']; runpy.run_path('server.py')"]}[entry]
    fact = json.loads(subprocess.check_output([sys.executable, "-S", *args], cwd=repo,
                      env={**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"}, text=True))
    assert fact == (None if entry in {"worker", "stale_script"} else [str(repo.resolve()), before])
    assert _git(repo, "rev-parse", "HEAD") == after
    monkeypatch.setattr(ouroboros, "_SERVER_ENTRY_SOURCE", tuple(fact) if fact else None)

    def capture(read):  # the generation-baseline owner's post-import read, then this boot's confirmation
        return lambda _repo, confirm=None: confirm(read)

    served = before if fact else ""
    assert server.server_boot.colab_boot_source(str(script), repo, capture(after)) == (repo.resolve(), "")
    assert server.server_boot.colab_boot_source(str(script), repo, capture(before)) == (repo.resolve(), served)
    monkeypatch.setattr(ouroboros, "_SERVER_ENTRY_SOURCE", (str(repo.resolve()), after))
    # An unreadable ref store (reftable) gets one bounded rev-parse, not a guess.
    assert server.server_boot.colab_boot_source(str(script), repo, capture("")) == (repo.resolve(), after)
    # The running SHA the panel and update facts read is the confirmed one, published by the baseline owner.
    monkeypatch.setattr(server_process, "_source_baseline", None)
    monkeypatch.setattr(ouroboros, "_SERVER_ENTRY_SOURCE", tuple(fact) if fact else None)
    confirmed = server.server_boot.colab_boot_source(str(script), repo, server_process.capture_server_source_baseline)
    assert confirmed == (repo.resolve(), "") and server_process.server_source_baseline() == ""


@pytest.mark.parametrize("providerless", [False, True])
def test_colab_adoption_requires_supervisor_bootstrap(colab_boot, monkeypatch, providerless):
    server, _meta, (repo, drive, calls, _first) = colab_boot
    ready = threading.Event()
    ready.set()  # the providerless store also raises this latch
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, _git(repo, "rev-parse", "HEAD"), ready,
                                       None if providerless else True)
    settlements = []
    monkeypatch.setattr(server.body_adoption, "read", lambda _: {"phase": "switched"})
    monkeypatch.setattr(server.body_adoption, "settle_on_boot", lambda *_a, supervisor_ready: settlements.append(supervisor_ready))
    server._boot_managed_update_tasks()
    assert observed and settlements == [not providerless]
    assert calls == (["smoke"] if providerless else [])


@pytest.mark.parametrize("generation", ["succeeds_after_a_failed_smoke", "succeeds_after_an_unrun_smoke", "bootstrap_fails",
                                        "bootstrap_fails_during_an_unrun_smoke", "fails_before_ready", "stops"])
def test_colab_providerless_smoke_defers_to_a_supervisor_onboarding_starts(colab_boot, monkeypatch, generation):
    """#4742 follow-up: setup saves a provider while the providerless boot smokes its checkout, and starts a supervisor
    (``_start_supervisor_if_needed`` clears its latches). That generation's real outcome decides the pending update:
    a bootstrap that passes over a failed smoke, a failed bootstrap, an init error before ready; a stop hands over.
    A smoke that could not even start its subprocess ("unrun") hides neither a supervisor still starting nor one that
    finished meanwhile."""
    from supervisor import update_merge

    server, _meta, (repo, drive, _calls, first) = colab_boot
    head = _git(repo, "rev-parse", "HEAD")
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "strategy": "replace", "pre_update_sha": first,
        "pre_update_branch": "ouroboros", "merge_commit": head, "target_sha": head, "pre_restart_smoke": "passed"})
    tx = update_merge._update_tx_marker_path().read_bytes()
    ready = threading.Event()
    ready.set()  # the providerless store raised it
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, head, ready, None)
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *_: None)
    real_smoke, started = git_ops.import_test, []

    def smoke_while_setup_starts_a_supervisor(*args, **kwargs):
        if started:
            return real_smoke(*args, **kwargs)
        started.append(True)
        monkeypatch.setattr(server, "_bootstrap_ok", None)
        server._supervisor_ready.clear()
        server._supervisor_init_done.clear()
        if generation == "bootstrap_fails_during_an_unrun_smoke":  # that supervisor finished before the smoke failed
            monkeypatch.setattr(server, "_bootstrap_ok", False)
            server._supervisor_ready.set()
            server._supervisor_init_done.set()
        if "unrun" in generation:
            raise OSError("test: the import subprocess could not start")
        return {"ok": generation != "succeeds_after_a_failed_smoke"}

    def generation_outcome(_timeout):  # the gate's wait while that generation initializes
        assert started and not observed
        if generation == "stops":
            server._restart_requested.set()
            return False
        if generation == "fails_before_ready":
            monkeypatch.setattr(server, "_supervisor_error", "Supervisor init failed: store")
        else:  # _run_supervisor: its real bootstrap of this tree; a failed one still reaches the loop
            ok = generation.startswith("succeeds")
            if ok:
                ok, detail = server._bootstrap_supervisor_repo({})
                assert ok, detail
            monkeypatch.setattr(server, "_bootstrap_ok", ok)
            server._supervisor_ready.set()
        server._supervisor_init_done.set()
        return False

    monkeypatch.setattr(git_ops, "import_test", smoke_while_setup_starts_a_supervisor)
    monkeypatch.setattr(server._supervisor_stop, "wait", generation_outcome)
    server._boot_managed_update_tasks()
    if generation == "stops":
        assert not observed and update_merge._update_tx_marker_path().read_bytes() == tx and _stable(repo) == first
        return
    succeeded = generation.startswith("succeeds")
    assert len(observed) == 1 and observed[0].get("finalized") is succeeded
    assert _stable(repo) == (head if succeeded else first)
    assert (update_merge.read_update_tx() or {}).get("boot_attempts", 0) == (0 if succeeded else 1)


def test_colab_providerless_smoke_that_cannot_run_leaves_update_alone_once(colab_boot, monkeypatch):
    """#4742 follow-up: no supervisor, and the providerless smoke could not start its subprocess. That is an unknown
    outcome, not a failed boot: Update stays alone (no finalize, no spent attempt), the smoke is not repeated, and
    the serving generation's status reports the deferral for a restarting panel."""
    from ouroboros.gateway import update_progress
    from supervisor import update_merge

    server, _meta, (repo, drive, _calls, first) = colab_boot
    head = _git(repo, "rev-parse", "HEAD")
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "strategy": "replace", "pre_update_sha": first,
        "pre_update_branch": "ouroboros", "merge_commit": head, "target_sha": head, "pre_restart_smoke": "passed"})
    tx = update_merge._update_tx_marker_path().read_bytes()
    ready = threading.Event()
    ready.set()  # the providerless store raised it
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, head, ready, None)
    monkeypatch.setattr(server, "setup_remote_if_configured", lambda *_: None)
    attempts = []

    def unrunnable():
        attempts.append(True)
        raise OSError("test: the import subprocess could not start")

    monkeypatch.setattr(git_ops, "import_test", unrunnable)
    server._boot_managed_update_tasks()
    assert attempts == [True] and not observed and update_merge._update_tx_marker_path().read_bytes() == tx
    assert _stable(repo) == first and update_progress.boot_deferred() is True


@pytest.mark.parametrize("generation", ["store_failed", "stopping"])
def test_colab_store_failure_releases_a_restarting_panel_without_reading_it(colab_boot, monkeypatch, generation):
    """#4742 follow-up: the store never published while the server keeps serving. Update stays alone (no finalize,
    no spent attempt, the stash kept) and nothing reads Git, the letter or its record. The serving generation's
    status then reports the deferral, behind the ordinary invalidation cue, for a panel holding "Restarting…" that
    reads it now or after a later reconnect; once it stops, it reports nothing. A stopping generation hands over."""
    from ouroboros import update_letter
    from ouroboros.gateway import update_progress
    from supervisor import update_merge

    server, _meta, (repo, drive, _calls, first) = colab_boot
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "owner.txt").write_text("local work\n", encoding="utf-8")
    status, sha, _error = update_merge.stash_local_changes_for_update("store-failed-boot")
    assert status == "ok" and sha
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "strategy": "replace", "pre_update_sha": first,
        "pre_update_branch": "ouroboros", "merge_commit": head, "target_sha": head, "pre_restart_smoke": "passed",
        "stash_sha": sha})
    tx = update_merge._update_tx_marker_path().read_bytes()
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, head, threading.Event(), None)
    server.server_boot.BOOT.fail("current-facts store not published: import_failed")
    if generation == "stopping":
        server._restart_requested.set()
    sent, touched, settled, cues = [], [], [], []
    monkeypatch.setattr(server, "broadcast_ws_sync", sent.append)
    monkeypatch.setattr(update_progress, "notify_changed", lambda: cues.append(update_progress.boot_deferred()))
    for owner, name in ((git_ops, "compute_managed_update_status"), (update_letter, "refresh_after_check"),
                        (update_letter, "runtime_status"), (update_letter, "read_record")):
        monkeypatch.setattr(owner, name, lambda *_a, _name=name, **_kw: touched.append(_name))
    monkeypatch.setattr(server.body_adoption, "settle_on_boot", lambda *_a, **_kw: settled.append(True))
    server._boot_managed_update_tasks()
    assert not observed and not settled and not touched and update_merge._update_tx_marker_path().read_bytes() == tx
    assert sha in _git(repo, "stash", "list", "--format=%H") and _stable(repo) == first
    assert sent == [] and cues == ([] if generation == "stopping" else [True])
    assert update_progress.boot_deferred() is (generation != "stopping")
    server._exit_signalled.set()
    assert update_progress.boot_deferred() is False  # a stopping generation supplies no result


def _switched_adoption(monkeypatch, repo, drive, *, attested):
    """A ``switched`` handoff on this checkout (the candidate is HEAD) whose kept later edit is a server-side file, and,
    when ``attested``, what the package-init hook records in the process the switch helper handed it to
    (``body_switch._attest_loaded``, the real one). A direct start no helper handed over records nothing."""
    from ouroboros import body_adoption, body_switch

    head = _git(repo, "rev-parse", "HEAD")
    row = {"path": "value.txt", "old_sha": _git(repo, "rev-parse", "HEAD~1:value.txt"), "old_mode": "100644",
           "new_sha": _git(repo, "rev-parse", "HEAD:value.txt"), "new_mode": "100644"}
    helper = body_adoption.helper_dir(drive)
    helper.mkdir(parents=True, exist_ok=True)
    body_switch.write_handoff(str(helper), {
        "id": "adoption-1", "phase": "switched", "cand": head, "old": _git(repo, "rev-parse", "HEAD~1"),
        "repo_dir": str(repo.resolve()), "branch": "ouroboros", "switch": [row], "tests": {"tier": "focused"},
        "events": []})
    (repo / "value.txt").write_text("the owner's later edit\n", encoding="utf-8")  # kept by the switch: no witness
    monkeypatch.setattr(sys, "_ouroboros_body_generation", None, raising=False)
    if attested:
        body_switch._attest_loaded(str(repo), body_adoption.read(drive))
        assert sys._ouroboros_body_generation == {"adoption_id": "adoption-1", "sha": head, "later_edits": ["value.txt"]}
    return head


@pytest.mark.parametrize("case", ["adopted", "unattested", "no_provider", "supervisor_failed", "store_failed"])
def test_colab_adoption_without_a_source_witness_waits_for_its_generation_and_its_own_attestation(
        colab_boot, monkeypatch, case):
    """An adoption whose kept later edit leaves the entry unwitnessed is settled after the REAL supervisor outcome (the
    boot's services come first; nothing reaches the settlement unready) and by adoption's own loaded-generation check.
    The managed Update keeps its source check: the switched handoff refuses its lock, and a source mismatch never
    settles. A direct start no helper handed over, a providerless generation, a failed one and an unpublished store
    adopt nothing."""
    from ouroboros import body_adoption
    from supervisor import update_merge

    server, _meta, (repo, drive, calls, first) = colab_boot
    _switched_adoption(monkeypatch, repo, drive, attested=case != "unattested")
    ready = threading.Event()
    real_settle = body_adoption.settle_on_boot
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, "", ready,
                                       None if case == "no_provider" else True)
    settled = []
    monkeypatch.setattr(server.body_adoption, "settle_on_boot",
                        lambda *a, **kw: settled.append((kw["supervisor_ready"], real_settle(*a, **kw))))
    monkeypatch.setattr("ouroboros.review_overrides.landed_line", lambda *_a, **_kw: "")
    if case == "no_provider":
        ready.set()  # the providerless recovery raised it
    elif case == "store_failed":
        server.server_boot.BOOT.fail("current-facts store not published: import_failed")
    else:
        server._supervisor_init_done.clear()  # the services run first; the supervisor is still initializing

        def generation_outcome(_timeout):
            assert not settled and not observed
            if case == "supervisor_failed":
                monkeypatch.setattr(server, "_supervisor_error", "Supervisor init failed: bootstrap")
            else:
                ready.set()
            server._supervisor_init_done.set()
            return False

        monkeypatch.setattr(server._supervisor_stop, "wait", generation_outcome)
    server._boot_managed_update_tasks()
    assert not update_merge.read_update_tx() and calls == [] and _stable(repo) == first
    if case == "store_failed":
        assert not observed and not settled and body_adoption.read(drive)["phase"] == "switched"
        return
    # The switched handoff owns the checkout: the update lock refuses before the source check, so no Update rides this
    # unwitnessed boot, and only that refusal (never a source mismatch) reaches the adoption's own settlement.
    assert observed == [{"finalized": False, "reason": "managed update lock unavailable"}]
    [(supervisor_ready, result)] = settled
    if case == "adopted":
        assert supervisor_ready is True and result["outcome"] == "adopted" and body_adoption.read(drive) == {}
        assert "Later local edits were kept at: value.txt" in result["note"]
        return
    assert supervisor_ready is (case == "unattested") and result.get("outcome") != "adopted"
    assert body_adoption.read(drive)["phase"] == "switched"


@pytest.mark.parametrize("pending", [False, True])
def test_colab_recovery_point_settles_before_the_next_apply(colab_boot, monkeypatch, pending):
    from supervisor import update_merge

    server, _meta, (repo, drive, _calls, first) = colab_boot
    head = _git(repo, "rev-parse", "HEAD")
    if pending:
        update_merge.write_update_tx({"phase": "pending_boot_smoke", "strategy": "replace", "pre_update_sha": first,
            "pre_update_branch": "ouroboros", "merge_commit": head, "target_sha": head, "pre_restart_smoke": "passed"})
    ready = threading.Event()
    ready.set()
    observed = _arm_colab_server_phase(server, monkeypatch, repo, drive, head, ready, None)
    original_release, released = update_merge.release_update_lock, []

    def next_writer(fh):
        original_release(fh)
        released.append(_stable(repo))
        git_ops._write_update_intent({"branch": "ouroboros", "target_sha": first})

    monkeypatch.setattr(update_merge, "release_update_lock", next_writer)
    server._boot_managed_update_tasks()
    assert len(observed) == 1 and observed[0]["finalized"] is pending
    assert released == [head] and _stable(repo) == head and git_ops._read_update_intent()["target_sha"] == first


@pytest.mark.parametrize("bound", [False, True])
def test_colab_owner_restart_does_not_replay_a_landed_replace(colab_boot, bound):
    from ouroboros.server_restart import _safe_restart_serialized
    from supervisor import update_merge

    _server, meta, (repo, _drive, calls, first) = colab_boot
    if bound:
        meta.write_text(json.dumps({**json.loads(meta.read_bytes()), "managed_repo_dir": str(repo.resolve())}), encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD")
    update_merge.write_update_tx({"phase": "pending_boot_smoke", "strategy": "replace",
                                  "pre_update_sha": first, "pre_update_branch": "ouroboros",
                                  "target_sha": head, "merge_commit": head, "pre_restart_smoke": "passed"})
    git_ops._write_update_intent({"target_sha": head, "target_ref": "managed/ouroboros", "branch": "ouroboros"})
    tracked, untracked = repo / "value.txt", repo / "new.txt"
    tracked.write_bytes(b"index edit\n")
    _git(repo, "add", "value.txt")
    tracked.write_bytes(b"working edit after Apply\n")
    untracked.write_bytes(b"new work after Apply\n")
    tracked_files = (tracked, untracked, update_merge._update_tx_marker_path(),
                     repo / ".git" / git_ops.UPDATE_INTENT_MARKER_NAME)
    original = [path.read_bytes() for path in tracked_files]
    index = _git(repo, "ls-files", "--stage")

    assert _safe_restart_serialized(git_ops.safe_restart, reason="owner_restart", unsynced_policy="rescue_and_reset")[0]

    assert "reset" not in calls and _git(repo, "rev-parse", "HEAD") == head
    assert _git(repo, "symbolic-ref", "--short", "HEAD") == "ouroboros"
    assert [path.read_bytes() for path in tracked_files] == original
    # An observation can refresh the stat cache; compare the indexed content itself.
    assert _git(repo, "ls-files", "--stage") == index and _git(repo, "show", ":value.txt") == "index edit"


def test_direct_colab_restart_keeps_work_and_foreign_record_keeps_pending_evidence(colab_boot):
    from ouroboros.server_restart import _safe_restart_serialized
    from supervisor import update_merge

    _server, meta, (repo, _drive, calls, first) = colab_boot
    head = _git(repo, "rev-parse", "HEAD")
    tracked, untracked = repo / "value.txt", repo / "new.txt"
    tracked.write_bytes(b"staged\n")
    _git(repo, "add", "value.txt")
    tracked.write_bytes(b"unstaged\n")
    untracked.write_bytes(b"untracked\n")
    index = _git(repo, "ls-files", "--stage")
    assert _safe_restart_serialized(git_ops.safe_restart, reason="owner_restart", unsynced_policy="rescue_and_reset")[0]
    assert tracked.read_bytes() == b"unstaged\n" and untracked.read_bytes() == b"untracked\n"
    assert _git(repo, "ls-files", "--stage") == index and "reset" not in calls
    assert _git(repo, "rev-parse", "HEAD") == head and _stable(repo) == first

    meta.write_text(json.dumps({**json.loads(meta.read_bytes()), "managed_repo_dir": str(repo / "other")}), encoding="utf-8")
    tx = repo / ".git" / update_merge.UPDATE_TX_MARKER_NAME
    tx.write_text("{", encoding="utf-8")
    armed = repo / ".git" / git_ops.UPDATE_INTENT_MARKER_NAME
    armed.write_text(json.dumps({"target_sha": first, "branch": "ouroboros"}), encoding="utf-8")
    original = armed.read_bytes()
    assert update_merge.active_update_tx() == {} and git_ops._read_update_intent() == {}
    assert git_ops._clear_update_intent() is False and update_merge.clear_update_tx() is False
    assert not git_ops.checkout_and_reset("ouroboros", reason="ui_update_apply")[0]
    assert _safe_restart_serialized(git_ops.safe_restart, reason="owner_restart", unsynced_policy="rescue_and_reset")[0]
    assert tx.read_text(encoding="utf-8") == "{" and armed.read_bytes() == original
    assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "ls-files", "--stage") == index and "reset" not in calls
    assert not git_ops.compute_managed_update_status(fetch=True)["managed"]
    assert not update_merge.plan_managed_update_merge(fetch=True)["available"]
    assert git_ops.prepare_managed_update(expected_base_sha=head, expected_target_sha=first)[1]["reason"] == "foreign_colab_checkout"
    assert update_merge.finalize_managed_update_on_boot()["reason"] == "foreign_colab_checkout"


def test_a_ready_boot_moves_the_recovery_point_to_the_commit_its_smoke_proved(managed):
    repo, _drive, calls, first = managed
    head = _git(repo, "rev-parse", "HEAD")
    assert git_ops.safe_restart(reason="bootstrap")[0] and "smoke" in calls
    assert git_ops.advance_recovery_point(False) == "" and _stable(repo) == first, "not ready: nothing moves"
    assert git_ops.advance_recovery_point(True) == head and _stable(repo) == head, "the old boot left July's point"
    assert git_ops.advance_recovery_point(True) == "", "already there"
    (repo / "value.txt").write_text("a later commit nobody smoked\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "later")
    assert git_ops.advance_recovery_point(True) == "" and _stable(repo) == head, "never live HEAD"


def test_an_update_being_finalized_counts_though_its_receipt_stays_off(managed):
    repo, drive, _calls, _first = managed
    (repo / ".git" / "ouroboros-update-tx.json").write_text("{}", encoding="utf-8")
    assert git_ops.import_test()["ok"] and not (drive / "state" / "git_bootstrap.json").exists()
    assert git_ops.advance_recovery_point(True) == _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("case", ["dirty", "other_branch", "no_smoke_this_process"])
def test_only_a_clean_managed_dev_smoke_moves_it(managed, monkeypatch, case):
    repo, _drive, _calls, first = managed
    if case == "dirty":
        (repo / "untracked.txt").write_text("owner work\n", encoding="utf-8")
    elif case == "other_branch":
        _git(repo, "checkout", "-q", "-b", "experiment")
    elif case == "unmanaged":
        monkeypatch.delenv("OUROBOROS_MANAGED_BY_LAUNCHER")
        monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {})
    if case != "no_smoke_this_process":
        assert git_ops.import_test()["ok"]
    assert git_ops.advance_recovery_point(True) == "" and _stable(repo) == first


def test_a_commit_landing_during_the_smoke_is_never_promoted(managed, monkeypatch):
    repo, _drive, _calls, first = managed
    run = subprocess.run

    def smoke_then_commit(cmd, **kwargs):
        if len(cmd) == 3 and cmd[1] == "-c" and cmd[2].startswith("import ouroboros,"):
            (repo / "value.txt").write_text("a commit nobody smoked\n", encoding="utf-8")
            _git(repo, "commit", "-qam", "landed while the smoke ran")
        return run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", smoke_then_commit)
    assert git_ops.import_test()["ok"]
    assert git_ops.advance_recovery_point(True) == "" and _stable(repo) == first, "the later, unsmoked SHA moved it"


@pytest.mark.parametrize("case", ["dev", "other_branch", "unmanaged"])
def test_a_ready_boot_whose_receipt_skips_the_smoke_still_advances_a_lagging_point(managed, monkeypatch, case):
    """An earlier boot passed this exact snapshot's smoke and died before it was ready: the receipt now skips the
    smoke, and the recovery point still follows on a clean managed dev checkout (owner 1A: after every start)."""
    repo, _drive, calls, first = managed
    if case == "other_branch":
        _git(repo, "checkout", "-q", "-b", "experiment")
    assert git_ops.import_test()["ok"] and calls == ["smoke"]
    monkeypatch.setattr(git_ops_reset, "_SMOKED", {})  # the next process
    if case == "unmanaged":
        monkeypatch.delenv("OUROBOROS_MANAGED_BY_LAUNCHER")
        monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {})
    assert git_ops.import_test()["skipped"] == "unchanged_bootstrap" and calls == ["smoke"]
    head = _git(repo, "rev-parse", "HEAD")
    expected = (head, head) if case == "dev" else ("", first)
    assert (git_ops.advance_recovery_point(True), _stable(repo)) == expected


def test_a_commit_landing_after_the_receipt_matched_is_never_promoted(managed, monkeypatch):
    repo, _drive, calls, _first = managed
    assert git_ops.import_test()["ok"] and calls == ["smoke"]  # an earlier boot: smoke passed, receipt kept
    proven = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(git_ops_reset, "_SMOKED", {})  # the next process
    receipt = git_ops_reset._bootstrap_receipt

    def receipt_then_commit():
        saved = receipt()
        (repo / "value.txt").write_text("a commit nobody smoked\n", encoding="utf-8")
        _git(repo, "commit", "-qam", "landed after the receipt matched")
        return saved

    monkeypatch.setattr(git_ops_reset, "_bootstrap_receipt", receipt_then_commit)
    assert git_ops.import_test()["skipped"] == "unchanged_bootstrap" and calls == ["smoke"]
    assert git_ops.advance_recovery_point(True) == proven and _stable(repo) == proven, "the unsmoked commit moved it"


def _failing_dev_smoke(monkeypatch, repo, dev_head):
    run = subprocess.run

    def smoke(cmd, **kwargs):
        if len(cmd) == 3 and cmd[1] == "-c" and cmd[2].startswith("import ouroboros,"):
            broken = run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip() == dev_head
            return subprocess.CompletedProcess(cmd, int(broken), "" if broken else "import_ok", "broken dev" if broken else "")
        return run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", smoke)


def test_a_recovery_point_that_cannot_read_the_stores_is_never_started(managed, monkeypatch):
    repo, _drive, _calls, first = managed
    dev_head = _git(repo, "rev-parse", "HEAD")
    _failing_dev_smoke(monkeypatch, repo, dev_head)
    ok, message = git_ops.safe_restart(reason="bootstrap")
    assert not ok and message.startswith("recovery_point_predates_stores:"), message
    assert dev_head[:12] in message and first[:12] in message and "use Restore on the Updates page" in message
    assert _git(repo, "rev-parse", "HEAD") == dev_head, "the old fallback checked July's code out over today's stores"
    assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "ouroboros"


def _store_aware_point(repo, *, reads_references=True):
    """Move the recovery point to a commit that carries the store modules (its dialogue store naming the thread
    format it reads, unless ``reads_references`` is false); dev HEAD and that commit."""
    dev_head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "ouroboros-stable")
    for rel in STORES:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("# a store-aware release\n", encoding="utf-8")
    if reads_references:
        (repo / "ouroboros" / "dialogue_store.py").write_text(f"THREAD_FORMAT = {THREAD_FORMAT!r}\n", encoding="utf-8")
    _git(repo, "add", "ouroboros")
    _git(repo, "commit", "-qm", "store-aware recovery point")
    stable = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "ouroboros")
    return dev_head, stable


@pytest.mark.parametrize("fault", ["tag_only", "missing_blob", "moved", "moved_during_rescue"])
def test_an_unverified_recovery_branch_cannot_start_a_checkout(managed, monkeypatch, fault):
    from ouroboros import store_switch

    repo, _, _, first = managed
    dev_head, stable = _store_aware_point(repo)
    name = "ouroboros-stable"
    _git(repo, "tag", name, stable)
    if fault == "tag_only":
        _git(repo, "branch", "-D", name)
    elif fault == "missing_blob":
        oid = _git(repo, "rev-parse", f"{stable}:ouroboros/store.py")
        (repo / ".git" / "objects" / oid[:2] / oid[2:]).rename(repo / ".git" / "missing-store")
    elif fault == "moved":
        def move(*_args):
            _git(repo, "update-ref", "refs/heads/" + name, first, stable)
            return ""

        monkeypatch.setattr(store_switch, "_hand_off_stores", move)
    else:
        (repo / "value.txt").write_bytes(b"unstaged owner work\n")
        (repo / "draft.txt").write_bytes(b"untracked owner work\n")
        rescue = git_ops._create_rescue_snapshot

        def move_during_rescue(**kwargs):
            saved = rescue(**kwargs)
            _git(repo, "update-ref", "refs/heads/" + name, first, stable)
            return saved

        monkeypatch.setattr(store_switch, "_hand_off_stores", lambda _root: "")
        monkeypatch.setattr(git_ops, "_create_rescue_snapshot", move_during_rescue)
    monkeypatch.setattr(git_ops, "_guard_live_repo_destructive_git", lambda *_: pytest.fail("unverified tree move"))
    if fault in ("tag_only", "missing_blob"):
        monkeypatch.setattr(git_ops, "checkout_and_reset", lambda *_a, **_kw: pytest.fail("unverified checkout"))
        monkeypatch.setattr(store_switch, "_hand_off_stores", lambda *_: pytest.fail("unverified handoff"))
    ok, error = git_ops_reset._recovery_checkout("bootstrap", store_switch.HistoryHandoff())
    assert not ok and name in error, error
    assert _git(repo, "rev-parse", "HEAD") == dev_head
    assert _git(repo, "symbolic-ref", "HEAD") == "refs/heads/ouroboros"
    if fault == "moved_during_rescue":
        assert _git(repo, "rev-parse", "refs/heads/" + name) == first
        assert (repo / "value.txt").read_bytes() == b"unstaged owner work\n"
        assert (repo / "draft.txt").read_bytes() == b"untracked owner work\n"


@pytest.mark.parametrize("change", [
    "during_cleanup", "after_checkout", "same_tree_other_commit", "same_commit_other_branch",
])
def test_fallback_never_smokes_or_rewinds_a_changed_recovery_point(managed, monkeypatch, change):
    repo, _drive, _calls, first = managed
    dev, stable = _store_aware_point(repo)
    stable_ref = "refs/heads/ouroboros-stable"
    _git(repo, "branch", "other", stable)
    replacement = (_git(repo, "commit-tree", f"{stable}^{{tree}}", "-p", stable, "-m", "same tree")
                   if change == "same_tree_other_commit" else first)
    capture, smokes = git_ops.git_capture, []

    def change_branch(cmd, **kwargs):
        result = capture(cmd, **kwargs)
        if change == "during_cleanup" and cmd[1:] == ["clean", "-fd"] and smokes:
            _git(repo, "update-ref", stable_ref, first, stable)
        elif cmd[1] == "checkout" and smokes:
            if change == "same_commit_other_branch":
                _git(repo, "symbolic-ref", "HEAD", "refs/heads/other")
            elif change != "during_cleanup":
                _git(repo, "update-ref", stable_ref, replacement, stable)
        return result

    monkeypatch.setattr(git_ops, "git_capture", change_branch)
    monkeypatch.setattr(git_ops, "import_test", lambda: smokes.append(_git(repo, "rev-parse", "HEAD")) or {"ok": False})
    monkeypatch.setattr("ouroboros.store_switch._hand_off_stores", lambda _root: "")

    ok, message = git_ops.safe_restart(reason="bootstrap")

    assert not ok and "Failed checkout ouroboros-stable" in message, message
    assert smokes == [dev] and _git(repo, "rev-parse", "ouroboros") == dev
    assert _git(repo, "rev-parse", stable_ref) == (stable if change == "same_commit_other_branch" else replacement)
    if change == "during_cleanup":
        assert _git(repo, "rev-parse", "HEAD") == dev
    else:
        assert (repo / "ouroboros" / "store.py").exists()  # no reset to the moved branch
        assert _git(repo, "symbolic-ref", "HEAD") == (
            "refs/heads/other" if change == "same_commit_other_branch" else stable_ref)


def test_recovery_rechecks_the_branch_after_index_lock_refusal(managed, monkeypatch):
    from types import SimpleNamespace

    repo, _, _, _ = managed
    dev, stable = _store_aware_point(repo)
    ref = "refs/heads/ouroboros-stable"
    moved = _git(repo, "commit-tree", f"{stable}^{{tree}}", "-p", stable, "-m", "concurrent advance")
    lock = repo / ".git" / "index.lock"
    lock.touch()

    def advance_during_retry(_seconds):
        _git(repo, "update-ref", ref, moved, stable)
        lock.unlink()

    monkeypatch.setattr(git_ops_reset, "time", SimpleNamespace(sleep=advance_during_retry))
    failure = git_ops_reset._checkout_recovery_branch("ouroboros-stable", stable, dev, "block")

    assert failure and not failure[0] and "ouroboros-stable" in failure[1]
    assert _git(repo, "rev-parse", ref) == moved
    assert _git(repo, "symbolic-ref", "HEAD") == "refs/heads/ouroboros"
    assert _git(repo, "rev-parse", "HEAD") == dev
    assert not (repo / "ouroboros" / "store.py").exists()


def test_a_recovery_point_whose_dialogue_store_reads_no_reference_is_never_started(managed, monkeypatch):
    """Its body would read a thread held by reference as ``{"$shared": …}`` objects: only the switch seam a door's
    restart runs writes those rows whole first, so the fallback refuses it as it refuses any other need."""
    repo, _drive, _calls, _first = managed
    dev_head, stable = _store_aware_point(repo, reads_references=False)
    _failing_dev_smoke(monkeypatch, repo, dev_head)
    ok, message = git_ops.safe_restart(reason="bootstrap")
    assert not ok and message.startswith("recovery_point_predates_stores:") and stable[:12] in message, message
    assert _git(repo, "rev-parse", "HEAD") == dev_head


def test_a_recovery_point_that_reads_the_stores_is_handed_off_and_checked_out_dev_untouched(managed, monkeypatch):
    """A recovery point without the reader of the wake transition chain still reads every store: it is started, and
    the accepted wake transitions are written back in the form it reads first (``store_switch.lacks_wake_chain_reader``)."""
    repo, _drive, _calls, _first = managed
    dev_head, stable = _store_aware_point(repo)
    _git(repo, "tag", "ouroboros-stable", _first)  # a short name would select the store-less tag
    handed, exported = [], []
    monkeypatch.setattr("ouroboros.store_switch._hand_off_stores", lambda root: handed.append(root) or "")
    monkeypatch.setattr("ouroboros.consciousness_transitions.export_for_older_body",
                        lambda root: exported.append(root) or {"status": "nothing_to_export"})
    _failing_dev_smoke(monkeypatch, repo, dev_head)
    assert git_ops.safe_restart(reason="bootstrap") == (True, "OK: fell back to ouroboros-stable")
    assert handed, "the stores were handed off before the checkout"
    assert len(exported) == 1, "the accepted wake transitions were written back for a body without their reader"
    assert _git(repo, "rev-parse", "HEAD") == stable and _git(repo, "rev-parse", "ouroboros") == dev_head
    assert _git(repo, "symbolic-ref", "HEAD") == "refs/heads/ouroboros-stable"



def test_the_fallback_hands_off_this_roots_real_stores_with_the_dialogue_open(managed, monkeypatch):
    """The dialogue opens before repairs (ARCHITECTURE ch.2): its idle handle is this process's own, closed by the
    handoff, and every WAL store leaves WAL before the store-aware recovery point is checked out."""
    import sqlite3

    from ouroboros import dialogue_store, store, usage_store
    from tests.test_store import publish

    repo, drive, _calls, _first = managed
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 53, 1))
    monkeypatch.setattr(store, "_filesystem_type", lambda _path: "apfs")  # the stores open in WAL
    publish(drive)
    usage_store.migrate_from_journal(drive)
    with usage_store.hold(drive) as txn:
        txn.set_meta("retained", 1)
    dialogue_store.ensure(drive)
    dialogue_store.append(drive, "chat", {"direction": "out", "chat_id": 1, "text": "before the repairs"})
    paths = [store.store_path(drive), drive / usage_store.STORE_REL, dialogue_store.path(drive)]
    assert all(store.wal_file(path) for path in paths)
    dev_head, stable = _store_aware_point(repo)
    _failing_dev_smoke(monkeypatch, repo, dev_head)
    try:
        assert git_ops.safe_restart(reason="bootstrap") == (True, "OK: fell back to ouroboros-stable")
        assert not any(store.wal_file(path) for path in paths), "an older body opens no WAL file"
        assert _git(repo, "rev-parse", "HEAD") == stable and _git(repo, "rev-parse", "ouroboros") == dev_head
    finally:
        store.forget_handoffs()
        store.close_connections()


@pytest.mark.parametrize("outcome", ["bootstrap", "deps_refused", "imports_refused", "exit_follows", "reset_unconfirmed"])
def test_stable_checkout_handoff_reopens_inline_history_only_if_serving_continues(managed, monkeypatch, outcome):
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace

    from ouroboros import dialogue_store, store
    from ouroboros.gateway import history_reader
    from ouroboros.gateway.history import make_chat_history_endpoint
    from tests.test_store import publish

    repo, drive, _calls, _first = managed
    dev, stable = _store_aware_point(repo)
    _failing_dev_smoke(monkeypatch, repo, dev)
    if outcome == "deps_refused":
        monkeypatch.setattr(git_ops, "sync_runtime_dependencies", lambda *, reason: (
            (False, "synthetic dependency failure") if reason.endswith("_fallback_stable") else (True, "")))
    if outcome == "imports_refused":
        monkeypatch.setattr(git_ops, "import_test", lambda: {"ok": False})
    if outcome == "reset_unconfirmed":
        from supervisor import git_ops_reset

        checkout = git_ops_reset._checkout_outcome

        def lost_reset_result(branch, reason, unsynced_policy, **kwargs):
            result = checkout(branch, reason, unsynced_policy, **kwargs)
            return (False, "synthetic lost reset result") if branch == git_ops.BRANCH_STABLE else result

        monkeypatch.setattr(git_ops_reset, "_checkout_outcome", lost_reset_result)

    publish(drive)
    dialogue_store.ensure(drive)
    dialogue_store.append(drive, "chat", {"direction": "out", "chat_id": 1, "text": "kept after checkout"})
    reader = history_reader.HistoryReader()
    reader.bind(drive)
    monkeypatch.setattr(history_reader, "reader", reader)
    get_history = make_chat_history_endpoint(drive)

    async def read():
        observed = []
        token = history_reader.READ_PATH.set(observed.append)
        try:
            response = await get_history(SimpleNamespace(query_params={}))
        finally:
            history_reader.READ_PATH.reset(token)
        return response.status_code, response.body, observed

    try:
        status, baseline, _ = asyncio.run(read())
        assert status == 200 and b"kept after checkout" in baseline
        reader.start(drive, Path(__file__).resolve().parents[1])
        assert reader.ready.wait(8), reader._failure
        assert asyncio.run(read()) == (200, baseline, ["child"])
        reason = {"bootstrap": "bootstrap", "imports_refused": "agent_restart_request"}.get(outcome, "owner_restart")
        ok, message = git_ops.safe_restart(reason=reason)
        assert ok is (outcome in {"bootstrap", "exit_follows"}), message
        assert _git(repo, "rev-parse", "HEAD") == stable and _git(repo, "rev-parse", "ouroboros") == dev
        assert not reader.live_children()
        if outcome in {"exit_follows", "reset_unconfirmed"}:
            assert asyncio.run(read())[::2] == (503, ["handoff"])
        else:
            assert asyncio.run(read()) == (200, baseline, ["server"])
        reader.start(drive, repo)
        assert not reader.live_children(), "never start a child from the changed checkout"
    finally:
        reader.stop()
        assert reader.wait_stopped() == ""
        store.forget_handoffs()
        store.close_connections()
