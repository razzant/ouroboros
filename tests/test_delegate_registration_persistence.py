"""#362: a persistent (stable-target) registration survives every retire path."""
from __future__ import annotations

from tests._bound_registration import BoundRegistry, binding, owner_facts
from ouroboros import delegate_custody as custody
from ouroboros.delegate_registration_policy import persistent_registration


class _Gateway(BoundRegistry):
    def __init__(self):
        self.removals = []

    def handshake(self, **_kw):
        return {}

    def release_registered(self, pid):
        self.removals.append(pid)
        return "released"

    def close(self):
        pass


class _ProcessGateway(BoundRegistry):
    def __init__(self, removals):
        self.removals = removals

    def release_registered(self, pid):
        self.removals.put(pid)
        return "released"


def _settle_shared_project_process(root, run_id, removals, replay_barrier):
    from pathlib import Path
    from ouroboros import delegate_custody as dc
    from ouroboros import delegate_custody_current as current

    original = current.runs

    def synchronized_replay(*args, **kwargs):
        try:
            if len(args) > 1 and args[1] == "project_id=?":
                replay_barrier.wait(timeout=0.5)
        except Exception:
            pass
        return original(*args, **kwargs)

    current.runs = synchronized_replay
    row = dc.replay(Path(root))[run_id]
    dc.settle_run(
        Path(root), _ProcessGateway(removals), row,
        {"summary": {"state": "succeeded"}},
    )


def test_persistent_registration_predicate():
    # Stable execution workspace + the user's own tree => durable identity.
    assert persistent_registration("/home/user/project", "workspace_write") is True
    assert persistent_registration("", "workspace_write") is False  # snapshot route
    assert persistent_registration("/home/user/project", "readonly") is False
    assert persistent_registration("  ", "workspace_write") is False


def test_directory_copy_apply_key_survives_replay_and_duplicate_started(tmp_path):
    """A lost apply response rejoins its recorded intent, with no fake Git identity."""
    row = custody.RunCustody(run_id="copy-apply", task_id="t", route_id="r", model="m",
                            resource_ref={"workspace_kind": "directory", "strategy": "copy"})
    custody.record_started(tmp_path, row)
    assert custody.record_patch_apply_started(tmp_path, row, apply_idempotency_key="apply-1")
    assert row.patch_apply_key == "apply-1"
    custody.record_started(tmp_path, custody.RunCustody(
        run_id="copy-apply", task_id="t", route_id="r", model="m"))
    restored = custody.replay(tmp_path)["copy-apply"]
    assert restored.patch_apply_pending and restored.patch_apply_key == "apply-1"
    assert restored.snapshot_id == ""
    restored.settled = True
    assert custody.undisposed_patches(tmp_path, {restored.run_id: restored}) == [restored]
    restored.resource_ref["strategy"] = "direct"
    assert custody.undisposed_patches(tmp_path, {restored.run_id: restored}) == []
    restored.resource_ref["strategy"] = "copy"
    restored.patch_disposed = "rejected"
    assert custody.undisposed_patches(tmp_path, {restored.run_id: restored}) == []


def test_directory_copy_refusals_keep_receipts_written_paths_and_spent_key(tmp_path):
    """Confirmed refusals resolve their intents with the engine's receipts; the paths they wrote and the count of
    keys they spent accumulate in custody and survive replay and a duplicate STARTED. An older host's refusal row
    names no key, so it spends none, and nothing it wrote is named, so what remains becomes unknown."""
    row = custody.RunCustody(run_id="copy-refused", task_id="t", route_id="r", model="m",
                            resource_ref={"workspace_kind": "directory", "strategy": "copy"})
    custody.record_started(tmp_path, row)
    receipts = []
    for key, written in (("apply-1", ["b.txt"]), ("apply-1:1", ["a.txt", "b.txt"])):
        assert custody.record_patch_apply_started(tmp_path, row, apply_idempotency_key=key)
        receipts.append({"mode": "apply", "applied": False, "refused": True, "appliedPaths": written})
        assert custody.record_patch_apply_resolved(tmp_path, row, reason="engine_refused", engine_receipt=receipts[-1],
                                                   apply_idempotency_key=key, applied_paths=written)
    assert custody.record_patch_apply_started(tmp_path, row, apply_idempotency_key="apply-1:2")
    assert custody.record_patch_apply_resolved(tmp_path, row, reason="engine_refused")  # an older host's row
    assert row.patch_applied_paths == ["a.txt", "b.txt"] and row.patch_apply_refusals == 2 and row.patch_apply_unknown
    custody.record_started(tmp_path, custody.RunCustody(
        run_id="copy-refused", task_id="t", route_id="r", model="m"))
    restored = custody.replay(tmp_path)["copy-refused"]
    assert not restored.patch_apply_pending and restored.patch_apply_key == "apply-1:2"
    assert restored.patch_applied_paths == ["a.txt", "b.txt"] and restored.patch_apply_refusals == 2
    assert restored.patch_apply_unknown
    resolved = [item for item in custody.custody_rows(tmp_path) if item["type"] == custody.PATCH_APPLY_RESOLVED]
    assert [item.get("engine_receipt") for item in resolved] == [*receipts, None]


def test_a_folder_copy_keeps_its_open_request_unfinished_paths_and_spent_discard_keys(tmp_path):
    """A folder copy's open intent keeps its exact request and selection; a refusal keeps what it may have left
    unfinished and that what it found in place only the engine's record names; each discard key the engine answered
    for good is spent once, a replayed row spending nothing more. All of it survives replay, a duplicate STARTED and a
    fresh decode of the stored row."""
    from ouroboros.delegate_custody_current import _decode

    row = custody.RunCustody(run_id="copy-facts", task_id="t", route_id="r", model="m",
                            resource_ref={"workspace_kind": "directory", "strategy": "copy"})
    custody.record_started(tmp_path, row)
    request = {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["box/notes", "created.txt"]}
    assert custody.record_patch_apply_started(tmp_path, row, apply_idempotency_key="k:0", apply_request=request,
                                              apply_selection=["box/notes", "created.txt"])
    assert row.patch_apply_pending and row.patch_delivery == {"request": request, "selection": ["box/notes", "created.txt"]}
    assert custody.record_patch_apply_resolved(tmp_path, row, reason="engine_refused", apply_idempotency_key="k:0",
                                               applied_paths=["created.txt"], uncertain_paths=["box/notes"],
                                               engine_receipt={"applied": False, "refused": True})
    for attempt in (0, 0, 1):  # the second row replays the first and spends nothing more
        assert custody._record(tmp_path, row, custody.PATCH_DISCARD_REFUSED, discard_attempt=attempt, engine_answer={})
    custody.record_started(tmp_path, custody.RunCustody(run_id="copy-facts", task_id="t", route_id="r", model="m"))
    restored = custody.replay(tmp_path)["copy-facts"]
    assert restored.patch_delivery == {"request": request, "selection": ["box/notes", "created.txt"],
                                       "uncertain": ["box/notes"], "made": [], "unread": True, "discards": 2}
    assert restored.patch_applied_paths == ["created.txt"] and restored.patch_apply_refusals == 1
    assert not restored.patch_apply_pending and _decode(vars(restored)).patch_delivery == restored.patch_delivery


def test_what_older_folder_copy_applies_delivered_is_never_known_from_their_writes_alone(tmp_path):
    """An older host's partial delivery names what it wrote in its receipt, never what its selection found already
    holding the run's result: it keeps its writes and its intent's key, which alone can prove its request. A row an
    older reducer kept (only its last key) names nothing, and that unknown is for good: a later list does not clear
    it. This host's partial delivery names every change it covered (``delivered_paths``). The stored facts survive a
    fresh decode; a copy with no apply attempted, or disposed, owes nothing."""
    from ouroboros.delegate_custody_current import _decode

    current = custody.RunCustody(run_id="copy-current", task_id="t", route_id="r", model="m",
                                resource_ref={"workspace_kind": "directory", "strategy": "copy"})
    custody.record_started(tmp_path, current)
    assert custody.record_patch_apply_started(tmp_path, current, apply_idempotency_key="this:0")
    assert custody.record_patch_apply_resolved(tmp_path, current, reason="engine_partial_delivery", applied_paths=[],
                                               delivered_paths=["held.txt"], engine_receipt={"applied": True})
    restored = custody.replay(tmp_path)["copy-current"]
    assert restored.patch_applied_paths == ["held.txt"] and not restored.patch_apply_unknown
    row = custody.RunCustody(run_id="copy-older", task_id="t", route_id="r", model="m",
                            resource_ref={"workspace_kind": "directory", "strategy": "copy"})
    custody.record_started(tmp_path, row)
    for key, receipt in (("older-1", {"applied": True, "appliedPaths": ["a.txt"]}), ("older-2", {"applied": True})):
        assert custody.record_patch_apply_started(tmp_path, row, apply_idempotency_key=key)
        assert custody.record_patch_apply_resolved(tmp_path, row, reason="engine_partial_delivery", engine_receipt=receipt)
        restored = custody.replay(tmp_path)["copy-older"]
        assert restored.patch_applied_paths == ["a.txt"] and not restored.patch_apply_unknown
    assert restored.patch_delivery["older"] == [{"key": "older-1", "written": ["a.txt"]}, {"key": "older-2", "written": []}]
    assert custody.record_patch_apply_started(tmp_path, row, apply_idempotency_key="later:0")
    assert custody.record_patch_apply_resolved(tmp_path, row, reason="engine_partial_delivery", applied_paths=["b.txt"],
                                               delivered_paths=["b.txt"],
                                               engine_receipt={"applied": True, "appliedPaths": ["b.txt"]})
    restored = custody.replay(tmp_path)["copy-older"]
    assert len(restored.patch_delivery["older"]) == 2 and restored.patch_applied_paths == ["a.txt", "b.txt"]
    assert _decode(vars(restored)).patch_delivery == restored.patch_delivery  # the stored facts, decoded again
    older = {name: value for name, value in vars(custody.RunCustody(
        run_id="copy-reduced", task_id="t", route_id="r", model="m", patch_apply_key="older-3",
        resource_ref={"workspace_kind": "directory", "strategy": "copy"})).items()
        if name not in ("patch_applied_paths", "patch_apply_refusals", "patch_apply_unknown")}
    assert _decode(older).patch_apply_unknown and _decode({**older, "patch_apply_pending": True}).patch_apply_unknown
    assert not _decode({**older, "patch_apply_key": ""}).patch_apply_unknown
    assert not _decode({**older, "patch_disposed": "rejected"}).patch_apply_unknown
    assert not _decode({**older, "patch_apply_unknown": False}).patch_apply_unknown  # this host's own row


def test_failed_apply_intent_does_not_replace_existing_rejoin_key(tmp_path, monkeypatch):
    row = custody.RunCustody(run_id="copy-denied", task_id="t", route_id="r", model="m",
                            patch_apply_key="old-intent")
    monkeypatch.setattr(custody, "emit", lambda *args, **kwargs: False)
    assert not custody.record_patch_apply_started(tmp_path, row, apply_idempotency_key="new-intent")
    assert row.patch_apply_key == "old-intent" and not row.patch_apply_pending


def test_registration_survives_settlement(tmp_path):
    """The issue's first regression: settling a run over a persistent
    registration must NOT delete the user's project."""
    dc = custody
    gateway = _Gateway()
    dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-p", task_id="t-p", route_id="r", model="m",
        project_id="prj-user", project_owned=True, **owner_facts(), project_persistent=True,
        ledger_root=str(tmp_path)))
    row = dc._CUSTODY["run-p"]
    dc.retire_project(tmp_path, gateway, row)
    assert gateway.removals == [], "persistent registration must survive retirement"
    assert row.project_owned is False, "ownership duty is discharged without deletion"

    # The durable row and its replay carry the marker (or-merge keeps it).
    dc._CUSTODY.clear()
    replayed = dc.replay(tmp_path)
    assert replayed["run-p"].project_persistent is True

    # settle_run's summary tells the truth: nothing was retired.
    settled = dc.settle_run(tmp_path, gateway, replayed["run-p"], {
        "summary": {"state": "succeeded"},
    })
    assert settled.get("project_persistent") is True
    assert settled.get("project_retired") is False
    assert gateway.removals == []


def test_pending_recovery_retains_the_marker(tmp_path):
    """A pending invocation keeps its persistent-registration marker through replay."""
    dc = custody
    dc.emit(tmp_path, dc.START_REQUESTED, {
        "invocation_id": "inv-1", "task_id": "t-p", "route": "r",
        "project_id": "prj-user", "project_owned": True,
        "project_persistent": True, "idempotency_key": "inv-1",
        "request": {"model": "m"}, "max_seconds": 60,
    })
    from ouroboros.delegate_pending import pending_invocations

    rows = pending_invocations(tmp_path)
    mine = [r for r in rows if r["invocation_id"] == "inv-1"]
    assert mine and mine[0]["project_persistent"] is True


def test_pending_start_does_not_block_an_independent_invocation(tmp_path):
    """#364 remainder: the typed refusal must name the live identity and the
    retry_of escape hatch in its human-readable detail."""
    from ouroboros.delegate_start_claims import claimed_start_request

    dc = custody
    dc.emit(tmp_path, dc.START_REQUESTED, {
        "invocation_id": "inv-busy", "task_id": "t-b", "route": "r",
        "project_id": "", "project_owned": False,
        "idempotency_key": "inv-busy", "request": {"model": "m"},
        "max_seconds": 60,
    })
    ok, refusal = claimed_start_request(
        tmp_path, task_id="t-b", invocation_id="inv-2", route="r",
        request={"model": "m"}, idempotency_key="inv-2",
    )
    assert ok and not refusal
    assert {row["invocation_id"] for row in custody.pending_invocations(tmp_path)} == {"inv-busy", "inv-2"}


def test_orphan_refusal_keeps_persistent_registration(tmp_path):
    """The pre-run refusal path is the same class: a definite refusal must not
    delete the user's stable project either (the f9356572 skip, restored)."""
    from ouroboros.tools.delegate import _retire_orphaned_registration

    gateway = _Gateway()

    class _Ctx:
        drive_root = tmp_path
        task_metadata = {}

    out = _retire_orphaned_registration(
        _Ctx(), gateway, "prj-user", project_persistent=True,
        definite_refusal=True, reason="claim_refused", invocation_id="inv-9")
    assert gateway.removals == []
    assert out["project_retention_reason"] == "persistent_registration"
    # The invocation's fate row still LANDS (definite) — a persistent skip
    # must not leave the id forever-pending and livelock the delegate lane.
    rows = [r for r in custody._iter_rows(custody.event_log_path(tmp_path))
            if r.get("type") == custody.START_FAILED and r.get("invocation_id") == "inv-9"]
    assert rows and rows[0].get("definite") is True

    out = _retire_orphaned_registration(
        _Ctx(), gateway, "prj-tmp", project_persistent=False,
        definite_refusal=True, reason="claim_refused", invocation_id="inv-10", resolution=binding())
    assert gateway.removals == ["prj-tmp"]


def test_sweep_converges_after_persistent_discharge(tmp_path):
    """C1 regression: the persistent discharge is DURABLE — after replay the
    row is no longer owned, so the sweep stops selecting it forever."""
    dc = custody
    gateway = _Gateway()
    dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-p", task_id="t-p", route_id="r", model="m",
        project_id="prj-user", project_owned=True, **owner_facts(), project_persistent=True,
        ledger_root=str(tmp_path)))
    dc.emit(tmp_path, dc.SETTLED, {"run_id": "run-p", "task_id": "t-p", "route": "r"})
    dc._CUSTODY.clear()
    dc.retire_settled_registrations(tmp_path, gateway)
    assert gateway.removals == []
    dc._CUSTODY.clear()
    replayed = dc.replay(tmp_path)
    assert replayed["run-p"].project_owned is False, "discharge must survive replay"
    assert dc.owned_project_registrations(tmp_path) == []


def test_persistent_sharer_shields_a_plain_creator(tmp_path):
    """M1 regression: ANY persistent sharer makes the project undeletable,
    even when the retiring creator's own row is not persistent."""
    dc = custody
    gateway = _Gateway()
    dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-ro", task_id="t-ro", route_id="r", model="m",
        project_id="prj-shared", project_owned=True, **owner_facts(), ledger_root=str(tmp_path)))
    dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-w", task_id="t-w", route_id="r", model="m",
        project_id="prj-shared", project_owned=False, project_persistent=True,
        ledger_root=str(tmp_path)))
    dc.emit(tmp_path, dc.SETTLED, {"run_id": "run-ro", "task_id": "t-ro", "route": "r"})
    dc.emit(tmp_path, dc.SETTLED, {"run_id": "run-w", "task_id": "t-w", "route": "r"})
    dc._CUSTODY.clear()
    dc.retire_settled_registrations(tmp_path, gateway)
    assert gateway.removals == [], "a persistent sharer shields the project"


def test_or_merge_keeps_the_marker_across_duplicate_started(tmp_path):
    dc = custody
    base = dict(run_id="run-d", task_id="t-d", route_id="r", model="m",
                project_id="prj-user", ledger_root=str(tmp_path))
    dc.record_started(tmp_path, dc.RunCustody(project_owned=True, **owner_facts(), project_persistent=True, **base))
    dc.record_started(tmp_path, dc.RunCustody(project_owned=True, **owner_facts(), project_persistent=False, **base))
    dc._CUSTODY.clear()
    assert dc.replay(tmp_path)["run-d"].project_persistent is True


def test_pre_marker_record_falls_back_to_the_stored_request(tmp_path):
    """Upgrade path THROUGH the projections: a legacy durable row without the
    key must reach recovery with the key ABSENT (not a fabricated False), so
    the stored-request fallback protects the stable project."""
    from ouroboros.delegate_pending import pending_invocations
    from ouroboros.delegate_registration_policy import record_persistent

    dc = custody
    stable_request = {
        "access": "workspace_write",
        "execution": {"isolation": "live", "workspaceRoot": "/home/u/proj"},
    }
    # A pre-marker build wrote NO project_persistent key on the row.
    dc.emit(tmp_path, dc.START_REQUESTED, {
        "invocation_id": "inv-legacy", "task_id": "t-l", "route": "r",
        "project_id": "prj-user", "project_owned": True,
        "idempotency_key": "inv-legacy", "request": stable_request,
        "max_seconds": 60,
    })
    record = next(r for r in pending_invocations(tmp_path)
                  if r["invocation_id"] == "inv-legacy")
    assert "project_persistent" not in record, "projection must not fabricate the key"
    assert record_persistent(record) is True
    # The custody twin (the _RetryBinding path) must propagate absence too.
    custody_record = dc.invocation_record(tmp_path, "inv-legacy")
    assert "project_persistent" not in custody_record
    assert record_persistent(custody_record) is True
    # So does the closure of such a start: only a registration its row calls temporary is owed a retirement.
    from ouroboros.delegate_engine_claims import closing_facts

    for marker, owed in (({}, False), ({"project_persistent": False}, True)):
        closed = closing_facts(None, "inv-legacy", "daemon_unreachable", {**custody_record, **marker})
        assert closed["definite"] is True and ("registration_owed" in closed) is owed

    # Direct predicate table (authoritative key beats derivation).
    assert record_persistent({"project_persistent": False, "request": stable_request}) is False
    assert record_persistent({"project_persistent": True}) is True
    assert record_persistent({"request": {"access": "workspace_write",
                                          "execution": {"isolation": "live"}}}) is False
    assert record_persistent({}) is False


def test_concurrent_final_siblings_retire_shared_project_once(tmp_path):
    import json
    import threading

    dc = custody

    class _RacingGateway(BoundRegistry):
        def __init__(self):
            self.calls = []
            self.second_arrived = threading.Event()

        def release_registered(self, project_id):
            self.calls.append(project_id)
            if len(self.calls) == 1:
                self.second_arrived.wait(timeout=0.25)
            else:
                self.second_arrived.set()
            return "released"

    for run_id, task_id in (("run-a", "task-a"), ("run-b", "task-b")):
        dc.record_started(tmp_path, dc.RunCustody(
            run_id=run_id, task_id=task_id, route_id="r", model="m", source="review_substrate",
            project_id="project-race", project_owned=True, **owner_facts(), ledger_root=str(tmp_path),
        ))
        dc.emit(tmp_path, dc.SETTLED, {"run_id": run_id, "task_id": task_id, "route": "r"})
    rows = dc.replay(tmp_path)
    gateway = _RacingGateway()
    threads = [
        threading.Thread(target=dc.retire_project, args=(tmp_path, gateway, rows[run_id]))
        for run_id in ("run-a", "run-b")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in threads)
    assert gateway.calls == ["project-race"]
    retired = [
        row for row in (
            json.loads(line) for line in
            (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ) if row.get("type") == dc.PROJECT_RETIRED
    ]
    assert len(retired) == 1


def test_concurrent_live_settlements_publish_before_last_sibling_retirement(
    tmp_path, monkeypatch,
):
    import threading

    dc = custody
    dc._CUSTODY.clear()
    gateway = _Gateway()
    rows = []
    for run_id, task_id in (("run-live-a", "task-live-a"), ("run-live-b", "task-live-b")):
        row = dc.RunCustody(
            run_id=run_id, task_id=task_id, route_id="r", model="m", source="review_substrate",
            project_id="project-live-race", project_owned=True, **owner_facts(),
            ledger_root=str(tmp_path), ledger_recorded=True,
        )
        dc.record_started(tmp_path, row)
        rows.append(row)

    original_retire = dc.retire_project
    both_pre_settlement_decisions = threading.Barrier(2)

    def _retire_then_release_peer(*args):
        original_retire(*args)
        both_pre_settlement_decisions.wait(timeout=2)

    monkeypatch.setattr(dc, "retire_project", _retire_then_release_peer)
    results = []
    threads = [
        threading.Thread(
            target=lambda row=row: results.append(dc.settle_run(
                tmp_path, gateway, row, {"summary": {"state": "succeeded"}},
            )),
        )
        for row in rows
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)

    assert all(not thread.is_alive() for thread in threads)
    assert len(results) == 2 and all(result["settled"] for result in results)
    assert gateway.removals == ["project-live-race"]


def test_cross_process_settlements_retire_shared_project_once(tmp_path):
    import multiprocessing
    import queue

    dc = custody
    dc._CUSTODY.clear()
    for run_id, task_id in (("run-proc-a", "task-proc-a"), ("run-proc-b", "task-proc-b")):
        dc.record_started(tmp_path, dc.RunCustody(
            run_id=run_id, task_id=task_id, route_id="r", model="m", source="review_substrate",
            project_id="project-process-race", project_owned=True, **owner_facts(),
            ledger_root=str(tmp_path), ledger_recorded=True,
        ))
    process_ctx = multiprocessing.get_context("spawn")
    removals = process_ctx.Queue()
    replay_barrier = process_ctx.Barrier(2)
    processes = [
        process_ctx.Process(
            target=_settle_shared_project_process,
            args=(str(tmp_path), run_id, removals, replay_barrier),
        )
        for run_id in ("run-proc-a", "run-proc-b")
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=10)
    assert [process.exitcode for process in processes] == [0, 0]
    assert removals.get(timeout=1) == "project-process-race"
    try:
        duplicate_removal = removals.get(timeout=0.2)
    except queue.Empty:
        duplicate_removal = None
    assert duplicate_removal is None
    retired = [
        row for row in dc._iter_rows(dc.event_log_path(tmp_path))
        if row.get("type") == dc.PROJECT_RETIRED
    ]
    assert len(retired) == 1
