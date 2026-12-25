"""Pending-invocation recovery must preserve one exact physical intention."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros.delegate_shared import _fail, delegate_result
from ouroboros.workspace_preflight import SCRATCH_UNAVAILABLE, SERVICE_DIRECTORIES_UNAVAILABLE
from tests import _legacy_packs as legacy


def _session_snapshot() -> dict:
    from ouroboros.subagent_runtime import select_subagent_snapshot

    settings = {
        "OUROBOROS_SUBAGENTS": json.dumps({
            "enabled": True,
            "items": [{
                "subagent_id": "session-builder",
                "name": "Session builder",
                "recommended_use": "Subscription-backed implementation.",
                "route": {
                    "kind": "agent_session",
                    "target_id": "codex=gpt-5.6-sol",
                    "credential_profile_id": "profile-1",
                },
                "effort": "high",
            }],
        }),
    }
    return select_subagent_snapshot(settings, subagent_id="session-builder")[0]


def _pending_handoff(tmp_path, task_id: str, *, input_files=None, beside=(), gap=""):
    """A crash successor's handoff of one pending start, or of it and the starts ``beside`` it, each its own holder;
    ``gap`` is the code of a preparation that failed for them, recorded beside each request as a start records it."""
    import ouroboros.delegate_recovery as recovery
    from ouroboros import delegate_custody as custody
    from ouroboros.subagent_work_order import work_order_fingerprint

    custody._CUSTODY.clear()
    snapshot = _session_snapshot()
    task = {
        "id": task_id,
        "_attempt": 2,
        "configured_subagent": snapshot,
        "drive_root": str(tmp_path),
        "task_constraint": {},
        "task_contract": {"objective": "Build", "expected_output": "Patch"},
    }
    if input_files is not None:
        task["prepared_input_files"] = input_files
    authority = recovery.authority_fingerprint_from_task(task)
    fingerprint = work_order_fingerprint(task)
    invocation_id = f"inv-{task_id}"
    for token in (invocation_id, *beside):
        assert custody.record_start_requested(
            tmp_path,
            run_id="",
            task_id=task_id,
            invocation_id=token,
            idempotency_key=token,
            max_seconds=60,
            request={"prompt": "stored canonical request"},
            project_id="",
            project_owned=False,
            route="codex",
            selected_subagent_id=snapshot["selected_subagent_id"],
            config_fingerprint=snapshot["config_fingerprint"],
            work_order_fingerprint=fingerprint,
            authority_fingerprint=authority,
            **({"service_gap": gap} if gap else {}),
        )
    handoff = recovery.prepare_handoff(
        tmp_path,
        task,
        cause=recovery.CAUSE_WORKER_CRASH,
        old_attempt=1,
        new_attempt=2,
        worker_id=1,
        exitcode=1,
    )
    assert handoff["pending_invocation_id"] == invocation_id
    return custody, recovery, task, snapshot, invocation_id, fingerprint, authority


def test_exact_pending_retry_bypasses_fresh_zero_run_unknown_fence(
    monkeypatch, tmp_path,
):
    import ouroboros.subagent_runtime as runtime
    import ouroboros.tools.delegate as delegate
    from ouroboros import delegate_custody as custody

    calls = []
    monkeypatch.setattr(
        delegate,
        "_delegate_start",
        lambda _ctx, prompt, _max_seconds, retry_of, **_kwargs: (
            calls.append((prompt, retry_of))
            or delegate_result({"status": "started", "run_id": "run-recovered"})
        ),
    )
    ctx = SimpleNamespace(
        task_id="retry-with-zero-run-gap",
        drive_root=tmp_path,
        budget_drive_root=str(tmp_path),
        _configured_actor_bootstrap={
            "zero_run_evidence_status": "unknown",
            "zero_run_evidence_gaps": ["verification_receipts_incomplete"],
            "exact_start_pending": False,
        },
    )
    assert custody.record_start_requested(
        tmp_path,
        run_id="",
        task_id=ctx.task_id,
        invocation_id="inv-recovery",
        idempotency_key="inv-recovery",
        max_seconds=60,
        request={"prompt": "stored canonical request"},
        project_id="",
        project_owned=False,
        route="codex",
    )

    result = json.loads(runtime.exact_start(
        ctx, "stored canonical request", {"retry_of": "inv-recovery"},
    ).text)

    assert result["status"] == "started"
    assert calls == [("stored canonical request", "inv-recovery")]


def test_unknown_retry_token_cannot_bypass_zero_run_unknown_fence(
    monkeypatch, tmp_path,
):
    import ouroboros.subagent_runtime as runtime
    import ouroboros.tools.delegate as delegate

    monkeypatch.setattr(
        delegate,
        "_delegate_start",
        lambda *_args, **_kwargs: pytest.fail(
            "an unowned or missing retry token must not bypass the zero-run fence"
        ),
    )
    ctx = SimpleNamespace(
        task_id="retry-without-pending-invocation",
        drive_root=tmp_path,
        budget_drive_root=str(tmp_path),
        _configured_actor_bootstrap={
            "zero_run_evidence_status": "unknown",
            "zero_run_evidence_gaps": ["verification_receipts_incomplete"],
            "exact_start_pending": False,
        },
    )

    result = json.loads(runtime.exact_start(
        ctx, "stored canonical request", {"retry_of": "unknown-invocation"},
    ).text)

    assert result["status"] == "refused"
    assert result["reason"] == "zero_run_evidence_unavailable"


def test_retry_refusal_preserves_live_owner_handoff_and_pending_invocation(
    monkeypatch, tmp_path,
):
    import ouroboros.tools.delegate as delegate
    from ouroboros.tools.registry import ToolContext

    custody, recovery, task, _snapshot, invocation_id, _fingerprint, _authority = (
        _pending_handoff(tmp_path, "recovery-deferred", gap=SCRATCH_UNAVAILABLE)
    )
    monkeypatch.setattr(
        delegate,
        "exact_start",
        lambda *_args, **_kwargs: _fail(
            "delegate_start", "subscription_window_exhausted",
            "the engine subscription window is spent",
        ),
    )
    monkeypatch.setattr(
        custody,
        "reconcile_task_runs",
        lambda *_args, **_kwargs: pytest.fail(
            "a live recovery owner must not enter owner-gone reconciliation"
        ),
    )
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
    ctx.budget_drive_root = str(tmp_path)

    result = recovery.adopt_handoff(ctx, task)

    assert result["reason"] == "pending_recovery_deferred"
    assert result["pending_invocation_id"] == invocation_id
    assert result["service_gap"] == SCRATCH_UNAVAILABLE
    assert recovery._read(tmp_path, task["id"])["holders"][0]["status"] == "deferred"
    assert task["id"] in recovery.recoverable_task_ids(tmp_path)
    assert [row["invocation_id"] for row in custody.pending_invocations(tmp_path)] == [
        invocation_id
    ]

    replayed = []

    class OrphanGateway:
        def handshake(self):
            return {}

        def start_run(self, _body, *, idempotency_key):
            replayed.append(idempotency_key)
            return {}

        def close(self):
            pass

    custody.reconcile_orphaned_runs(
        tmp_path,
        running_task_ids=set(),
        recoverable_task_ids=recovery.recoverable_task_ids(tmp_path),
        gateway_factory=lambda: OrphanGateway(),
        replay_pending=lambda: True,  # the admitted sweep is the one surface that replays
    )
    assert replayed == []  # the exact deferred handle remains reserved
    task["_working_recovery"] = {}
    saved = recovery.adopt_handoff(ctx, task)  # the saved path, its start still unbound
    assert (saved["status"], saved["pending_invocation_id"], saved["service_gap"]) == (
        "adopted", invocation_id, SCRATCH_UNAVAILABLE), saved
    custody._CUSTODY.clear()


@pytest.mark.parametrize("state", ["pending", "bound", "mismatched"])
def test_unwritable_adoption_reports_the_matched_starts_service_gap(monkeypatch, tmp_path, state):
    from ouroboros.tools import delegate
    from ouroboros.tools.registry import ToolContext

    custody, recovery, task, snapshot, invocation_id, fingerprint, authority = (
        _pending_handoff(tmp_path, "recovery-unwritable", gap=SCRATCH_UNAVAILABLE)
    )
    if state != "pending":
        assert custody.record_started(tmp_path, custody.RunCustody(
            run_id="run-bound", task_id=task["id"], route_id="codex", invocation_id=invocation_id,
            selected_subagent_id=snapshot["selected_subagent_id"], config_fingerprint=snapshot["config_fingerprint"],
            work_order_fingerprint=fingerprint, authority_fingerprint=authority,
            target_root=str(tmp_path) if state == "mismatched" else "",
        ))
        task["_working_recovery"] = {}  # collect a saved binding without asking the engine

    def unwritable(*_args):
        raise OSError("synthetic handoff write failure")

    monkeypatch.setattr(recovery, "_write", unwritable)
    monkeypatch.setattr(delegate, "exact_start", lambda *_a, **_kw: pytest.fail("unexpected physical retry"))
    monkeypatch.setattr(custody, "reconcile_task_runs", lambda *_a, **_kw: None)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
    ctx.budget_drive_root = str(tmp_path)

    result = recovery.adopt_handoff(ctx, task)

    assert (result["status"], result["reason"]) == ("recovery_required", "adoption_record_unwritable"), result
    [receipt] = result["holders"]
    assert receipt["pending_invocation_id"] == invocation_id
    assert receipt["run_id"] == ("run-bound" if state == "bound" else "")
    if state == "mismatched":
        assert (receipt["status"], receipt["reason"]) == ("refused", "saved_holder_binding_mismatch")
        assert "service_gap" not in receipt
    else:
        assert (receipt["status"], receipt["reason"], receipt["service_gap"]) == (
            "deferred", "adoption_record_unwritable", SCRATCH_UNAVAILABLE)
    custody._CUSTODY.clear()


def test_definite_retry_refusal_retires_handoff_without_false_pending_claim(
    monkeypatch, tmp_path,
):
    import ouroboros.tools.delegate as delegate
    from ouroboros.tools.registry import ToolContext

    custody, recovery, task, _snapshot, invocation_id, _fingerprint, _authority = (
        _pending_handoff(tmp_path, "recovery-definite")
    )

    def refuse_definitely(*_args, **_kwargs):
        assert custody.emit(tmp_path, custody.START_FAILED, {
            "task_id": task["id"],
            "invocation_id": invocation_id,
            "definite": True,
        })
        return _fail("delegate_start", "route_refused", "the engine refused this route")

    monkeypatch.setattr(delegate, "exact_start", refuse_definitely)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
    ctx.budget_drive_root = str(tmp_path)

    result = recovery.adopt_handoff(ctx, task)

    assert result["reason"] == "pending_recovery_definitely_refused"
    assert "pending_invocation_id" not in result
    assert custody.invocation_record(tmp_path, invocation_id)["state"] == "failed_definite"
    assert recovery._read(tmp_path, task["id"])["status"] == "vetoed"
    assert task["id"] not in recovery.recoverable_task_ids(tmp_path)
    custody._CUSTODY.clear()


def test_a_pending_body_that_cannot_be_located_now_defers_the_holder(monkeypatch, tmp_path):
    """The holder's replay reads its pending invocation's stored body. While that body, held only by another task's
    pack, cannot be located (the packs catalog is held), the holder is deferred and kept for the next pass, never
    refused as a missing prompt; once the body reads, the next pass replays exactly that body."""
    import threading

    import ouroboros.tools.delegate as delegate
    from ouroboros import evidence_packs, store
    from ouroboros.tools.registry import ToolContext

    custody, recovery, task, _snapshot, invocation_id, _fingerprint, _authority = (
        _pending_handoff(tmp_path, "recovery-unlocated")
    )
    [ref] = [row["request_ref"] for row in custody._iter_rows(custody.event_log_path(tmp_path))
             if row["type"] == custody.START_REQUESTED]
    from tests._legacy_packs import as_an_earlier_body_wrote_it

    as_an_earlier_body_wrote_it(tmp_path)  # only a pack can then hold the body
    raw = evidence_packs.blob_bytes(tmp_path, {**ref, "encoding": "gzip"})
    legacy.write_pack(tmp_path, "other", 1, [{**{key: ref[key] for key in ("sha256", "kind", "size")}, "data": raw}])
    evidence_packs.ensure_index(tmp_path)
    (tmp_path / "observability" / "blobs" / f"{ref['sha256']}.{ref['kind']}.gz").unlink()
    starts = []
    monkeypatch.setattr(delegate, "exact_start", lambda _ctx, prompt, retry: starts.append(
        (prompt, retry["retry_of"])) or _fail("delegate_start", "subscription_window_exhausted", "spent"))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
    ctx.budget_drive_root = str(tmp_path)
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.name_lock(tmp_path, evidence_packs.INDEX_LOCK_NAME, timeout_sec=5):
            held.set()
            release.wait(600)

    holder = threading.Thread(target=hold, name="packer-holds-index")
    holder.start()
    try:
        assert held.wait(5)
        with store.acquisition_budget(0):
            result = recovery.adopt_handoff(ctx, task)
    finally:
        release.set()
        holder.join(10)
    assert result["status"] == "recovery_required" and result["reason"] == "evidence_unavailable", result
    assert recovery._read(tmp_path, task["id"])["holders"][0]["status"] == "deferred"
    assert starts == [] and task["id"] in recovery.recoverable_task_ids(tmp_path)
    assert [row["invocation_id"] for row in custody.pending_invocations(tmp_path)] == [invocation_id]
    assert recovery.adopt_handoff(ctx, task)["reason"] == "pending_recovery_deferred"
    assert starts == [("stored canonical request", invocation_id)]
    custody._CUSTODY.clear()


def test_started_retry_race_adopts_same_durable_invocation(monkeypatch, tmp_path):
    import ouroboros.claudexor_daemon as daemon
    import ouroboros.tools.delegate as delegate
    from ouroboros.tools.registry import ToolContext

    custody, recovery, task, snapshot, invocation_id, fingerprint, authority = (
        _pending_handoff(tmp_path, "recovery-started-race")
    )

    def expose_started_race(*_args, **_kwargs):
        assert custody.record_started(tmp_path, custody.RunCustody(
            run_id="run-started-race",
            task_id=task["id"],
            route_id="codex",
            invocation_id=invocation_id,
            selected_subagent_id=snapshot["selected_subagent_id"],
            config_fingerprint=snapshot["config_fingerprint"],
            work_order_fingerprint=fingerprint,
            authority_fingerprint=authority,
        ))
        return _fail(
            "delegate_start", "invocation_already_started",
            "that invocation already bound a run", run_id="run-started-race",
        )

    class Gateway:
        def get_run(self, run_id):
            assert run_id == "run-started-race"
            return {"id": run_id, "state": "running"}

        def close(self):
            pass

    monkeypatch.setattr(delegate, "exact_start", expose_started_race)
    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
    ctx.budget_drive_root = str(tmp_path)

    result = recovery.adopt_handoff(ctx, task)

    assert {key: result[key] for key in ("status", "run_id", "cause")} == {
        "status": "adopted",
        "run_id": "run-started-race",
        "cause": recovery.CAUSE_WORKER_CRASH,
    }
    assert recovery._read(tmp_path, task["id"])["status"] == "adopted"
    custody._CUSTODY.clear()


def _recovery_gateway(monkeypatch, state):
    import ouroboros.claudexor_daemon as daemon

    class Gateway:
        def get_run(self, run_id):
            return {"id": run_id, "state": state}

        def close(self):
            pass

    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())


def _first_receipt(tmp_path, task):
    """A crash successor's adoption, read as its first round reads it: (wake receipt, its guidance)."""
    from ouroboros import subagent_bootstrap
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
    ctx.budget_drive_root = str(tmp_path)
    wake = subagent_bootstrap._adopt_recovery_handoff(ctx, task)
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance = messages[0]["content"]
    assert "LIVE" not in guidance and "physical run" not in guidance, guidance
    return json.loads(wake), guidance


@pytest.mark.parametrize("found", ["failed", "running", "failed-collected"])
def test_a_crash_successor_adopting_a_found_failed_command_claims_no_run_it_did_not_see(monkeypatch, tmp_path,
                                                                                         found):
    """A crash successor's replay of its pending start reads and binds the command the engine had accepted. Found
    already failed before any run began and not yet collected, the successor's first receipt keeps what that read saw
    (recovery.lookup: the state and the failure its job recorded) and says the command had already ended, with the
    id whose delegate_wait collects its outcome; found running, it states the acceptance and that delegate_wait reads
    its state, claiming no end; once custody has collected it the receipt names the adopted work and what custody
    recorded of it. None says that a run is live or ran."""
    import ouroboros.tools.delegate as delegate

    custody, recovery, task, snapshot, invocation_id, fingerprint, authority = (
        _pending_handoff(tmp_path, "recovery-found-failed", gap=SCRATCH_UNAVAILABLE))
    state = "running" if found == "running" else "failed"
    problem = {"code": "subscription_window_exhausted", "status": 429}

    def replay_reads(*_args, **_kwargs):  # the replay's lookup binds the accepted job, no run of it began
        assert custody.record_started(tmp_path, custody.RunCustody(
            run_id="job-failed", task_id=task["id"], route_id="codex", invocation_id=invocation_id,
            selected_subagent_id=snapshot["selected_subagent_id"], config_fingerprint=snapshot["config_fingerprint"],
            work_order_fingerprint=fingerprint, authority_fingerprint=authority))
        if found == "failed-collected":  # the body's collection already recorded the job's failure
            assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "job-failed", "task_id": task["id"],
                                                             "state": "failed"})
        return delegate_result({"status": "started", "run_id": "job-failed", "recovered_without_start": True,
                                "lookup": {"lookup": "found", "run_id": "job-failed", "state": state,
                                           **({"problem": problem} if state == "failed" else {})}})

    monkeypatch.setattr(delegate, "exact_start", replay_reads)
    _recovery_gateway(monkeypatch, state)
    receipt, guidance = _first_receipt(tmp_path, task)
    recovered = receipt["recovery"]
    assert (recovered["run_id"], recovered["settled"]) == ("job-failed", found == "failed-collected"), receipt
    assert recovered["lookup"]["state"] == state, "the replay's own read is kept for the first receipt"
    assert recovered["service_gap"] == SCRATCH_UNAVAILABLE, "the first receipt repeats the code its start recorded"
    if found == "failed":
        assert (receipt["status"], recovered["lookup"]["problem"]) == ("configured_session_started", problem), receipt
        assert ("The engine had accepted this start. When the engine was read, the command it accepted had already "
                "ended (failed). The receipt's recovery.lookup.problem is the failure its job recorded. "
                'Use delegate_wait(run_id="job-failed") to collect its outcome; if collection is still pending, the '
                "call may wait.") in guidance, guidance
        assert "delegate_wait reads its state" not in guidance, "a known end is never offered as a state to read"
    elif found == "running":
        assert receipt["status"] == "configured_session_started" and "already ended" not in guidance, receipt
        assert ("The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise "
                "it by, and delegate_wait reads its state.") in guidance, guidance
    else:
        assert (receipt["status"], recovered["terminal_state"]) == ("configured_session_recovered_wake", "failed")
        assert ("The host adopted the work this task's custody already holds: its recovery facts name the id to "
                "supervise (recovery.run_id: a run or a command the engine accepted) and what custody recorded of it "
                "(settled, terminal_state)") in guidance, guidance
    custody._CUSTODY.clear()


@pytest.mark.parametrize("recorded", ["bound_saw_failed", "observed_failed", "bound_saw_running",
                                      "bound_saw_running_successor_read_failed"])
def test_a_crash_successor_adopting_what_another_reader_bound_names_its_recorded_end(monkeypatch, tmp_path,
                                                                                    recorded):
    """Another reader (a sweep) bound the pending start before the crash successor adopted it, so nothing is
    replayed or read again. Its first receipt names the end already recorded on that store and invocation: the
    failure the binding's validated lookup saw (accepted_start_state, on its own STARTED row), or the terminal custody
    observed and has not collected. A binding whose read saw the command running claims no end, unless the
    successor's own one exact read of that job in its own store, made to adopt it, saw it had since failed: that read's validated state rides the receipt (observed_state), unrecorded and uncollected."""
    import ouroboros.claudexor_daemon as daemon
    import ouroboros.tools.delegate as delegate

    custody, recovery, task, snapshot, invocation_id, fingerprint, authority = (
        _pending_handoff(tmp_path, "recovery-bound-elsewhere", gap=SERVICE_DIRECTORIES_UNAVAILABLE))
    successor_read = recorded == "bound_saw_running_successor_read_failed"
    assert custody.record_started(tmp_path, custody.RunCustody(
        run_id="job-bound", task_id=task["id"], route_id="codex", invocation_id=invocation_id,
        selected_subagent_id=snapshot["selected_subagent_id"], config_fingerprint=snapshot["config_fingerprint"],
        work_order_fingerprint=fingerprint, authority_fingerprint=authority,
        daemon_store_id="store-a" if successor_read else ""),
        shape={"accepted_start_lookup": "found", **(
            {"accepted_start_state": "running" if recorded.startswith("bound_saw_running") else "failed"}
            if recorded != "observed_failed" else {})})
    if recorded == "observed_failed":  # observed by its body, not yet collected: no settlement
        assert custody.emit(tmp_path, custody.TERMINAL_OBSERVED, {
            "run_id": "job-bound", "task_id": task["id"], "state": "failed", "observation_seq": 1,
            "source_ref": {"sha256": "a" * 64}})
    monkeypatch.setattr(delegate, "exact_start", lambda *_a, **_k: pytest.fail("bound work is never replayed"))
    reads = []
    if successor_read:  # the engine's own detail of the job, from the store custody bound it in
        class Gateway:
            store_identity = "store-a"

            def get_run(self, run_id):
                reads.append(run_id)
                return {"summary": {"runId": None, "jobId": run_id, "state": "failed"}, "lastSeq": 3}

            def close(self):
                pass

        monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())
    else:
        _recovery_gateway(monkeypatch, "running" if recorded == "bound_saw_running" else "failed")
    receipt, guidance = _first_receipt(tmp_path, task)
    recovered = receipt["recovery"]
    assert (receipt["status"], recovered["run_id"], recovered["settled"]) == (
        "configured_session_started", "job-bound", False), receipt
    # What its start recorded rides along, from the record already read: nothing was replayed or read again for it.
    assert recovered["service_gap"] == SERVICE_DIRECTORIES_UNAVAILABLE, recovered
    wait = ('Use delegate_wait(run_id="job-bound") to collect its outcome; if collection is still pending, the call '
            "may wait.")
    if successor_read:
        assert (recovered["observed_state"], recovered["terminal_state"]) == ("failed", ""), recovered
        assert "accepted_start_state" not in recovered and reads == ["job-bound"], "its one exact read, no other"
        assert ("The engine had accepted this start. When the engine was read, the command it accepted had already "
                f"ended (failed). {wait}") in guidance, guidance
        assert not [row for row in custody.custody_rows(tmp_path) if row.get("type") in (
            custody.SETTLED, custody.TERMINAL_OBSERVED)], "carried to the receipt: never recorded or collected here"
    elif recorded == "bound_saw_failed":
        assert recovered["accepted_start_state"] == "failed" and not recovered["terminal_state"], recovered
        assert ("The engine had accepted this start. When the engine was read to bind it, the command it accepted had "
                f"already ended (failed). {wait}") in guidance, guidance
    elif recorded == "observed_failed":
        assert recovered["terminal_state"] == "failed" and "accepted_start_state" not in recovered, recovered
        assert f"The engine had accepted this start. Custody records that it had already ended (failed). {wait}" in (
            guidance), guidance
    else:
        assert "accepted_start_state" not in recovered and "already ended" not in guidance, recovered
        assert ("The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise "
                "it by, and delegate_wait reads its state.") in guidance, guidance
    assert not [row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.SETTLED], "nothing settles"
    custody._CUSTODY.clear()


@pytest.mark.parametrize("gap", [SCRATCH_UNAVAILABLE, ""])
def test_a_bound_start_its_successor_cannot_read_still_repeats_the_gap_its_request_recorded(monkeypatch, tmp_path,
                                                                                           gap):
    """Another reader bound the pending start before the crash successor adopted it, and the successor's one exact read
    of that job fails (the engine cannot be read, which is not a read that saw the job end), so the work stays
    deferred as unobserved and nothing is replayed. That receipt still repeats the bare code of the preparation that
    failed for the start, which only its request record kept (none when none failed), and states none of the end the
    binding's own read recorded: an unread engine claims nothing about the run's state."""
    import ouroboros.claudexor_daemon as daemon
    import ouroboros.tools.delegate as delegate

    custody, _recovery, task, snapshot, invocation_id, fingerprint, authority = (
        _pending_handoff(tmp_path, "recovery-bound-unobserved", gap=gap))
    assert custody.record_started(tmp_path, custody.RunCustody(
        run_id="job-bound", task_id=task["id"], route_id="codex", invocation_id=invocation_id,
        selected_subagent_id=snapshot["selected_subagent_id"], config_fingerprint=snapshot["config_fingerprint"],
        work_order_fingerprint=fingerprint, authority_fingerprint=authority),
        shape={"accepted_start_lookup": "found", "accepted_start_state": "failed"})
    monkeypatch.setattr(delegate, "exact_start", lambda *_a, **_k: pytest.fail("bound work is never replayed"))
    reads = []

    class Gateway:  # an engine that cannot be reached: the one exact read raises, as no probe that saw the job would
        def get_run(self, run_id):
            reads.append(run_id)
            raise OSError("engine unreachable")

        def close(self):
            pass

    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())
    receipt, _guidance = _first_receipt(tmp_path, task)
    recovered = receipt["recovery"]
    assert (receipt["status"], recovered["status"], recovered["reason"], recovered["run_id"]) == (
        "configured_session_recovery_wake", "recovery_required", "run_unobserved", "job-bound"), receipt
    assert reads == ["job-bound"], "one exact read, which failed"
    assert recovered.get("service_gap", "") == gap, recovered
    assert not {"accepted_start_state", "terminal_state", "settled", "observed_state"} & set(recovered), recovered
    custody._CUSTODY.clear()


@pytest.mark.parametrize("gap", [SCRATCH_UNAVAILABLE, ""])
@pytest.mark.parametrize("held", ["busy", "inputs_unverified", "custody_changed"])
def test_a_start_custody_holds_at_its_handoff_stays_pending_and_repeats_the_gap_it_recorded(held, gap):
    """Custody holding the handoff sent nothing (or, for a changed record, is read and never replayed): each leaves
    the start pending, so each repeats the bare code of the preparation that failed for it, none when none did."""
    from ouroboros.delegate_pending import RETRY_INPUTS_UNVERIFIED
    from ouroboros.delegate_resume import BUSY
    from ouroboros.tools.delegate import _held_start

    code = {"busy": BUSY, "inputs_unverified": RETRY_INPUTS_UNVERIFIED,
            "custody_changed": "delegated_start_custody_changed"}[held]
    refused = json.loads(_held_start(code, "inv-held", {"service_gap": gap} if gap else {}).text)
    assert (refused["reason"], refused["pending_invocation_id"]) == (code, "inv-held"), refused
    assert refused.get("service_gap", "") == gap and "definitely_unrun" not in refused, refused
    assert ("retry_hint" in refused) == (held == "busy"), refused


@pytest.mark.parametrize("gap", [SCRATCH_UNAVAILABLE, ""])
def test_a_refused_claim_of_a_replay_repeats_the_gap_its_pending_start_recorded_a_fresh_one_none(gap):
    """A start claim refused for the replay of a pending start leaves it pending, so it repeats the bare code of the
    preparation that failed for it (none when none did); a fresh start's refusal records no start and carries none."""
    from ouroboros.delegate_start_claims import PENDING_START_RETRY, claim_refusal_fields

    stamped = {"reason": "registration_busy", "detail": "busy", "definitely_unrun": True, "workspace_unprepared": True}
    recorded = {"service_gap": gap} if gap else {}
    assert claim_refusal_fields(stamped, "inv-claim", recorded)[2] == {
        "pending_invocation_id": "inv-claim", "retry_hint": PENDING_START_RETRY, **recorded}
    assert claim_refusal_fields(stamped, "", recorded)[2] == {"definitely_unrun": True, "workspace_unprepared": True}


_ACCEPTED_LEAF = (
    "The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise it by, and "
    "delegate_wait reads its state. The leaf has its assignment and its workspace to read for itself. What it "
    "reports is evidence to check. Waiting is your decision: call delegate_wait when you want its facts; a round you "
    "take while it works re-reads your whole view, at the size your round facts state where measured, and auxiliary "
    "children stay yours to schedule. Never rebuild its work. Replay an unresolved start with retry_of; an explicit "
    "selector and new prompt create an independent run. Every captured result still needs your disposition.")
_ACCEPTED_RECEIPTS = {  # the leaf the host started for a nanny, and a run a crash successor adopted with no end known
    "fresh_start": {"status": "configured_session_started", "startup": {"status": "started", "run_id": "run-1"}},
    "adopted_run": {"status": "configured_session_started", "run_id": "run-1",
                    "recovery": {"status": "adopted", "run_id": "run-1", "liveness": "unobserved"}},
}


@pytest.mark.parametrize("shape", list(_ACCEPTED_RECEIPTS))
def test_an_accepted_leafs_first_note_states_facts_and_leaves_the_wait_to_the_nanny(tmp_path, shape):
    """The note a nanny's first round reads beside the receipt of the leaf the host started for it (or of a run a
    crash successor adopted with no end known) states facts and leaves when to wait to the nanny: the leaf has its
    assignment and its workspace to read for itself, its report is evidence to check, a round taken while it works
    re-reads the whole view at the size the round facts record, and auxiliary children stay the nanny's to schedule.
    It no longer asks the nanny to prepare its verification beside the running leaf (owner, 8 Dec 2026)."""
    from ouroboros import subagent_bootstrap

    raw = json.dumps(_ACCEPTED_RECEIPTS[shape], ensure_ascii=False, indent=2)
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, raw)
    [row] = messages
    head = f"[CONFIGURED SESSION STARTUP / WAKE RECEIPT]\n{raw}\n"
    assert row["content"].startswith(head), row
    guidance = row["content"][len(head):]
    assert guidance == _ACCEPTED_LEAF, guidance
    assert "parallel judgment" not in guidance and "prepare how you will verify" not in guidance, guidance


@pytest.mark.parametrize("shape, held", [
    ("started", "running"), ("started", "succeeded"), ("wake", "succeeded"), ("started", "collected"),
    ("holders", "succeeded"), ("unobserved", "running")])
def test_a_crash_successor_tells_the_command_its_replay_found_apart_from_the_run_it_adopts(monkeypatch, tmp_path,
                                                                                        shape, held):
    """The successor's replay reads its pending start (the real retry's read; nothing is sent). That read was sent to
    store-a, where the start's command is job-1, failed before any run; before its answer left the store was replaced,
    the same key holds another command in store-b (run-2), and another reader bound that one. Custody's run-2 is
    adopted under its own id, and the first receipt never lends it job-1's address or state, nor job-1 its own: both
    are told, job-1 as the engine named it (failed) and run-2 with its own end alone, none while it runs, the one the
    successor's own exact read saw, or the one custody collected, under run_id "run-2". So in every shape that receipt
    takes: ``started`` with no separate wake, over a saved ``wake``, as one of several ``holders`` beside an ordinary
    one whose end stays its own, and ``unobserved``, when run-2 could not be read and stays deferred. Nothing is sent
    and nothing is asked of the engine but the replay's one read per start and the one exact read of what is adopted."""
    from ouroboros import claudexor_daemon, delegate_accepted
    from ouroboros.delegate_accepted import APART
    from ouroboros.tools import delegate, delegate_integration
    from tests._delegated_transport_shared import Engine

    other = ("inv-beside",) if shape == "holders" else ()
    custody, recovery, task, _snapshot, invocation_id, *_binding = _pending_handoff(
        tmp_path, "recovery-apart", beside=other)
    if shape == "wake":
        row = recovery._read(tmp_path, task["id"])
        row["holders"][0]["pending_wake"] = {"wake_id": "wake-1", "attempt_key": "1", "payload": {"status": "progress"}}
        recovery._write(tmp_path, row)
    body = {"prompt": "stored canonical request"}
    problem = {"code": "subscription_window_exhausted", "message": "spent before the run", "status": 429}
    engine = Engine(tmp_path)
    engine.accept(invocation_id, body, run=False, state="failed", spend=None, problem=problem)  # job-1 in store-a
    lookup = engine._lookup

    def outrun(request, key, path):  # the replay's read is in flight: its answer still comes from store-a
        engine._lookup, engine.store = lookup, "store-b"
        engine.accept(invocation_id, body)
        record = {**custody.invocation_record(tmp_path, invocation_id), "invocation_id": invocation_id}
        first, read = delegate_accepted.recover(tmp_path, engine.gateway(), record)
        assert (read["action"], first.run_id, first.daemon_store_id) == ("accepted_start_bound", "run-2", "store-b")
        engine.commands["job-2"]["state"] = "running" if held == "running" else "succeeded"
        if held == "collected":
            assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "run-2", "task_id": task["id"],
                                                             "state": "succeeded"})
        for token in other:  # the ordinary neighbour, accepted where the engine serves from here on
            engine.accept(token, body, run=False, state="failed", spend=None, problem=problem)
        engine.store = "store-a"
        try:
            return lookup(request, key, path)
        finally:
            engine.store = "store-c" if shape == "unobserved" else "store-b"

    engine._lookup = outrun
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", engine.gateway)
    monkeypatch.setattr(delegate, "exact_start", lambda _ctx, _prompt, retry: delegate_integration._accepted_retry(
        tmp_path, retry["retry_of"], custody.invocation_record(tmp_path, retry["retry_of"])))
    receipt, guidance = _first_receipt(tmp_path, task)
    recovered = receipt["recovery"]["holders"][0] if shape == "holders" else receipt["recovery"]
    assert (recovered["run_id"], recovered["start_admitted"]) == (
        "run-2", {"run_id": "job-1", "store_id": "store-a", "state": "failed"}), receipt
    assert {key: recovered["bound_elsewhere"][key] for key in ("run_id", "store_id")} == {
        "run_id": "run-2", "store_id": "store-b"}, receipt
    assert not {"state", "problem", "store_id", *APART} & set(recovered["lookup"]), "told once, never on run-2's read"
    ended = {"running": "", "succeeded": 'When the engine was read, run_id "run-2" had already ended (succeeded). ',
             "collected": 'Custody records that run_id "run-2" had already ended (succeeded). '}[held]
    apart = ('The engine names "job-1" in store "store-a" (failed) as the command it accepted for this start; custody '
             'holds this invocation under run_id "run-2" in store "store-b" (bound_elsewhere), another store, so another '
             f'command. {ended}delegate_wait(run_id="run-2") addresses the saved binding; this receipt gives the '
             'command in store "store-a" no separate address to wait on.')
    assert f"\n{apart} " in guidance, guidance
    said = guidance.split(f"\n{apart} ", 1)[1]  # whatever this shape adds names neither command's end for the other's
    assert "the receipt carries the id to supervise" not in guidance and "the command it accepted had" not in (
        said if shape != "holders" else said.split('For run_id "job-3": ', 1)[0]), guidance
    if shape == "holders":
        assert (receipt["status"], receipt["recovery"]["holders"][1]["run_id"]) == (
            "configured_session_continuation", "job-3"), receipt
        assert said.startswith(
            "This saved episode is continuing; the host did not start another leaf. "
            'For run_id "job-3": When the engine was read, the command it accepted had already ended (failed). '
            "lookup.problem is the failure its job recorded. delegate_wait collects such an outcome; "), said
    elif shape == "unobserved":
        assert (receipt["status"], recovered["status"], recovered["reason"]) == (
            "configured_session_recovery_wake", "recovery_required", "run_unobserved"), receipt
        assert said.startswith("Physical custody is unresolved: "), said
    elif shape == "wake" or held == "collected":
        assert (receipt["status"], receipt["wake"]) == (
            "configured_session_recovered_wake", {"status": "progress"} if shape == "wake" else {}), receipt
        assert said.startswith("The host adopted the work this task's custody already holds: "), said
    else:
        assert receipt["status"] == "configured_session_started", receipt
        assert said == ("Never rebuild its work; an explicit selector and new prompt create an independent run. Every "
                        "captured result still needs your disposition."), said
    assert engine.creates == [] and engine.cancels == [] and len(engine.lookups) == 2 + len(other), "reads alone"
    reads = [path for method, path in engine.paths if method == "GET" and path.startswith("/v2/runs/")]
    assert reads == ([] if held == "collected" else ["/v2/runs/run-2", *("/v2/runs/job-3" for _ in other)]), reads
    assert bool([row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.SETTLED]) is (
        held == "collected"), "an answer settles nothing"
    custody._CUSTODY.clear()


@pytest.mark.parametrize("answer", ["receipt", "refusal"])
def test_a_crash_successor_keeps_what_its_replays_own_post_said_apart_from_the_run_it_adopts(monkeypatch, tmp_path,
                                                                                          answer):
    """A replay the store rule let send: its own receipt names job-1 in store-b, or its reply is lost, while custody
    adopts run-2, which another reader bound in store-a. The first receipt says so in the replay's own words, and never
    offers run-2 as what that POST did."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.delegate_accepted import apart_note

    custody, _recovery, task, snapshot, invocation_id, fingerprint, authority = (
        _pending_handoff(tmp_path, "recovery-own-post"))
    facts = {**({"start_admitted": {"run_id": "job-1", "store_id": "store-b"}} if answer == "receipt" else {}),
             "bound_elsewhere": {"run_id": "run-2", "store_id": "store-a"}}

    def replay(*_args, **_kwargs):
        assert custody.record_started(tmp_path, custody.RunCustody(
            run_id="run-2", task_id=task["id"], route_id="codex", invocation_id=invocation_id,
            selected_subagent_id=snapshot["selected_subagent_id"], config_fingerprint=snapshot["config_fingerprint"],
            work_order_fingerprint=fingerprint, authority_fingerprint=authority, daemon_store_id="store-a"))
        return delegate_result({"status": "started", "run_id": "run-2", **facts}) if answer == "receipt" else _fail(
            "delegate_start", "daemon_unreachable", "the reply was lost", pending_invocation_id=invocation_id, **facts)

    monkeypatch.setattr(delegate, "exact_start", replay)
    _recovery_gateway(monkeypatch, "running")
    receipt, guidance = _first_receipt(tmp_path, task)
    assert (receipt["status"], receipt["recovery"]["run_id"]) == ("configured_session_started", "run-2"), receipt
    assert {key: receipt["recovery"][key] for key in facts} == facts and "lookup" not in receipt["recovery"], receipt
    assert f"\n{apart_note(facts)} Never rebuild its work; " in guidance, guidance
    assert "the receipt carries the id to supervise" not in guidance, guidance
    assert ('The engine names "job-1" in store "store-b"' if answer == "receipt" else
            "What this start's POST did is not known here") in guidance, guidance
    custody._CUSTODY.clear()


def test_a_review_panels_work_never_displaces_the_actors_own_handoff_holder(
    monkeypatch, tmp_path,
):
    """Issue #1006: the handoff holder is the task's OWN delegation. An open
    review run and a pending review invocation registered under the same task id
    belong to their panel: they must neither become the holder nor veto the
    actor's exact binding by counting as a second candidate."""
    import ouroboros.claudexor_daemon as daemon
    import ouroboros.tools.delegate as delegate
    from ouroboros import delegate_custody as dc
    from ouroboros.tools.registry import ToolContext

    task_id = "recovery-beside-review"
    dc._CUSTODY.clear()
    assert dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-panel", task_id=task_id, route_id="codex",
        source="review_substrate", category="task_acceptance_review"))
    assert dc.record_start_requested(
        tmp_path, run_id="", task_id=task_id, invocation_id="inv-panel",
        idempotency_key="inv-panel", request={"prompt": "review packet"},
        route="codex", source="review_substrate.extraction")

    custody, recovery, task, snapshot, invocation_id, fingerprint, authority = (
        _pending_handoff(tmp_path, task_id)
    )

    def expose_started_race(*_args, **_kwargs):
        assert custody.record_started(tmp_path, custody.RunCustody(
            run_id="run-leaf",
            task_id=task["id"],
            route_id="codex",
            invocation_id=invocation_id,
            selected_subagent_id=snapshot["selected_subagent_id"],
            config_fingerprint=snapshot["config_fingerprint"],
            work_order_fingerprint=fingerprint,
            authority_fingerprint=authority,
        ))
        return _fail(
            "delegate_start", "invocation_already_started",
            "that invocation already bound a run", run_id="run-leaf",
        )

    class Gateway:
        def get_run(self, run_id):
            assert run_id == "run-leaf"
            return {"id": run_id, "state": "running"}

        def close(self):
            pass

    monkeypatch.setattr(delegate, "exact_start", expose_started_race)
    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
    ctx.budget_drive_root = str(tmp_path)

    adopted = recovery.adopt_handoff(ctx, task)
    assert {key: adopted[key] for key in ("status", "run_id", "cause")} == {
        "status": "adopted",
        "run_id": "run-leaf",
        "cause": recovery.CAUSE_WORKER_CRASH,
    }
    custody._CUSTODY.clear()


def test_review_substrate_work_does_not_hold_the_actors_zero_run_fence(tmp_path):
    """A pending review invocation and an open review run leave the slot free."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_recovery import unsettled_start_ids
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.verify import _verify_and_record

    custody._CUSTODY.clear()
    (tmp_path / "repo").mkdir(parents=True, exist_ok=True)
    (tmp_path / "drive").mkdir(parents=True, exist_ok=True)
    ctx = ToolContext(
        repo_dir=str(tmp_path / "repo"), drive_root=str(tmp_path / "drive"),
    )
    ctx.task_id = "actor-with-review"
    ctx._configured_actor_bootstrap = {
        "route_id": "session-a",
        "work_order_fingerprint": "a" * 64,
        "physical_started": False,
    }
    drive = custody.custody_root(ctx)
    assert custody.record_start_requested(
        drive,
        run_id="",
        task_id=ctx.task_id,
        invocation_id="inv-review",
        idempotency_key="inv-review",
        request={"prompt": "review packet"},
        route="codex",
        source="review_substrate.extraction",
    )
    custody.record_started(drive, custody.RunCustody(
        run_id="run-review", task_id=ctx.task_id, route_id="codex",
        source="review_substrate",
    ))
    custody._CUSTODY.clear()

    assert unsettled_start_ids(drive, ctx.task_id) == {
        "open_run_ids": [],
        "pending_invocation_ids": [],
        "undisposed_patch_run_ids": [],
    }

    written = _verify_and_record(
        ctx,
        contract_kind="delegation_zero_run",
        zero_run_decision="incomplete",
        zero_run_basis="only read-only review runs remain open",
    )

    assert "zero_run_requires_settlement" not in written
    assert [
        row.get("contract_kind")
        for row in read_verification_receipts(drive, ctx.task_id)
    ] == ["delegation_zero_run"]
    custody._CUSTODY.clear()


def test_a_session_start_keeps_its_held_heads_by_address_and_revision_and_replays_their_exact_text(tmp_path):
    """Both directions of a start's held heads in custody. Without heads the stored envelope is the request's own
    bytes and its row names none. With heads the stored envelope names each head by address, revision and digest
    instead of its text, the text is one blob any start sending it shares, the row and the run's terminal receipt
    name the heads (topic, revision, characters) that reach the parent's outcome, and every replay reads the exact
    request back; a head whose blob is gone leaves the request unknown, never a body with a token in it."""
    import hashlib

    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_invocation import invocation_record
    from ouroboros.delegate_terminal import terminal_custody_disclosure
    from ouroboros.observability import _json_bytes, read_blob_ref
    from ouroboros.tools.control_task_results import _subtask_outcome_summary

    custody._CUSTODY.clear()
    head = "Nova's working head.\nA second line, kept whole.\n"
    revision = "a" * 64
    body = {"prompt": "Build", "instructions": "OWNER RULES\n\n## Held knowledge notes\n\n### Nova\n\n" + head + "\n\n[Host: ...]"}
    heads = [{"topic": "circle/nova", "revision": revision, "chars": len(head), "text": head}]
    facts = [{"topic": "circle/nova", "revision": revision, "chars": len(head)}]
    for invocation, held in (("inv-plain", None), ("inv-held", heads), ("inv-again", heads)):
        assert custody.record_start_requested(
            tmp_path, run_id="", task_id="nanny", invocation_id=invocation, idempotency_key=invocation, max_seconds=60,
            request=body, project_id="", project_owned=False, route="codex", **({"held_heads": held} if held else {}))
        assert custody.record_started(tmp_path, custody.RunCustody(run_id=f"run-{invocation}", task_id="nanny",
                                                                   route_id="codex", invocation_id=invocation))
        assert custody.emit(tmp_path, custody.SETTLED, {"run_id": f"run-{invocation}", "task_id": "nanny", "state": "succeeded"})
    rows = {row["invocation_id"]: row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.START_REQUESTED}
    stored = {key: read_blob_ref(tmp_path, row["request_ref"], expected_kind="json") for key, row in rows.items()}
    assert rows["inv-plain"]["request_ref"]["sha256"] == hashlib.sha256(_json_bytes(body)).hexdigest()
    assert stored["inv-plain"] == body and "held_heads" not in rows["inv-plain"]
    for key in ("inv-held", "inv-again"):
        assert head not in stored[key]["instructions"] and "\x00held head circle/nova@" + revision in stored[key]["instructions"]
        assert rows[key]["held_heads"] == facts and invocation_record(tmp_path, key)["request"] == body
    assert stored["inv-held"] == stored["inv-again"]  # one blob of the head's text, shared
    assert invocation_record(tmp_path, "inv-plain")["request"] == body

    disclosure = terminal_custody_disclosure(tmp_path, "nanny")
    receipts = {row["run_id"]: row for row in disclosure["terminal_runs"]}
    assert "held_heads" not in receipts["run-inv-plain"] and receipts["run-inv-held"]["held_heads"] == facts
    outcome = json.loads(_subtask_outcome_summary({"task_id": "nanny", "delegate_terminal_reconciliation": disclosure}))
    assert {row["run_id"]: row.get("held_heads") for row in outcome["delegated_custody"]["terminal_runs"]}["run-inv-held"] == facts

    (blob,) = (tmp_path / "observability" / "blobs").glob("*.txt.gz")
    blob.unlink()
    assert invocation_record(tmp_path, "inv-held")["request"] is None
    custody._CUSTODY.clear()


def test_a_stored_session_request_always_splices_back_to_its_original_envelope(tmp_path):
    """A start's stored envelope names its held heads by reference only where putting them back gives the original
    envelope. A head whose text stands inside an earlier head's reference (``size=``), or prose shaped like a
    reference (its size past what ``int()`` reads included), stores the envelope whole and the row says so; the
    start records, and every replay reads the original request either way."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_invocation import invocation_record
    from ouroboros.delegate_pending import pending_invocations, request_body
    from ouroboros.observability import read_blob_ref

    custody._CUSTODY.clear()

    def start(*texts, prose=""):
        notes = "".join(f"### Note {number}\n\n{text}\n\n" for number, text in enumerate(texts))
        heads = [{"topic": f"note-{number}", "revision": "a" * 64, "chars": len(text), "text": text}
                 for number, text in enumerate(texts)]
        return {"prompt": "Build", "instructions": prose + "## Held knowledge notes\n\n" + notes + "[Host: ...]"}, heads

    manifest, april = "Use the manifest for the current format.\n", "Keep the April figures.\n"
    quoted = "A mark quotes \x00held head x@r sha256=" + "b" * 64 + " size={}\x00.\n\n"
    starts = {"inv-ordinary": start(manifest, april), "inv-inside": start(manifest, "size="),
              "inv-prose": start(april, prose=quoted.format("5")),
              "inv-digits": start(april, prose=quoted.format("0" * 4_300 + "5"))}  # 4,301 digits
    for invocation, (body, heads) in starts.items():
        assert custody.record_start_requested(
            tmp_path, run_id="", task_id="nanny", invocation_id=invocation, idempotency_key=invocation,
            max_seconds=60, request=body, project_id="", project_owned=False, route="codex", held_heads=heads)
    rows = {row["invocation_id"]: row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.START_REQUESTED}
    stored = {key: read_blob_ref(tmp_path, row["request_ref"], expected_kind="json") for key, row in rows.items()}
    assert manifest not in stored["inv-ordinary"]["instructions"] and "held_heads_inline" not in rows["inv-ordinary"]
    inline = ("inv-inside", "inv-prose", "inv-digits")
    assert [(stored[key], rows[key]["held_heads_inline"]) for key in inline] == [(starts[key][0], True) for key in inline]
    assert {key: row["held_heads"] for key, row in rows.items()} == {key: [
        {name: head[name] for name in ("topic", "revision", "chars")} for head in heads] for key, (_, heads) in starts.items()}
    original = {key: body for key, (body, _heads) in starts.items()}
    assert {row["invocation_id"]: request_body(tmp_path, row) for row in pending_invocations(tmp_path)} == original
    assert {row["invocation_id"]: row["request"] for row in pending_invocations(tmp_path, custody.custody_rows(tmp_path))} == original
    assert {key: invocation_record(tmp_path, key)["request"] for key in starts} == original
    custody._CUSTODY.clear()


def test_only_a_start_whose_row_lists_held_heads_reads_its_envelope_with_head_references(tmp_path):
    """A mark quoting the reference delimiter, in the envelope of a start that sent no held heads (or ran before
    them), replays as written; a start whose row lists its heads still reads them back, also through an open-request
    projection the previous build cached without that list."""
    from ouroboros import delegate_custody as custody
    from ouroboros import store
    from ouroboros.delegate_invocation import invocation_record
    from ouroboros.delegate_pending import pending_invocations, request_body

    custody._CUSTODY.clear()
    example ="\x00held head x@r sha256=" + "b" * 64 + " size=5\x00"
    head = "Nova's working head.\n"
    plain = {"prompt": "Build", "instructions": "A mark quotes the delimiter " + example + " as text."}
    held = {"prompt": "Build", "instructions": "## Held knowledge notes\n\n### Nova\n\n" + head + "\n[Host: ...]"}
    heads = [{"topic": "circle/nova", "revision": "a" * 64, "chars": len(head), "text": head}]
    for invocation, body, extra in (("inv-plain", plain, {}), ("inv-held", held, {"held_heads": heads})):
        assert custody.record_start_requested(
            tmp_path, run_id="", task_id="nanny", invocation_id=invocation, idempotency_key=invocation,
            max_seconds=60, request=body, project_id="", project_owned=False, route="codex", **extra)
    with store.open_store(tmp_path, write=True) as txn:  # the held start's projection as the previous build cached it
        facts = txn.get_row("custody_open", "invocation:inv-held")
        txn.put_row("custody_open", "invocation:inv-held", {**facts, "pending": [
            {key: value for key, value in record.items() if key != "held_heads"} for record in facts["pending"]]})
    assert {row["invocation_id"]: request_body(tmp_path, row) for row in pending_invocations(tmp_path)} == {
        "inv-plain": plain, "inv-held": held}
    chain = pending_invocations(tmp_path, custody.custody_rows(tmp_path))  # a recovery sweep's own projection
    assert {row["invocation_id"]: row["request"] for row in chain} == {"inv-plain": plain, "inv-held": held}
    assert [invocation_record(tmp_path, key)["request"] for key in ("inv-plain", "inv-held")] == [plain, held]
    custody._CUSTODY.clear()
