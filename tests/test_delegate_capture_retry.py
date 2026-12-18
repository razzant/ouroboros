"""Retry facts keep terminal money/output live without repeating unchanged captures."""
from __future__ import annotations

import errno
import json
from types import SimpleNamespace

import pytest

from ouroboros import delegate_capture_job as job, delegate_collection as body
from ouroboros import delegate_custody_current as current, maintenance
from ouroboros.delegate_capture_attempt import collection_due
from ouroboros.delegate_capture_job import request_or_result
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.tools.registry import ToolContext
from tests._delegate_capture_child import capture_child  # noqa: F401
from tests.test_delegate_body_collection import started, terminal
from tests.test_delegate_collection_recovery import driven_runtime  # noqa: F401
from tests.test_delegated_directory import DirectoryEngine


@pytest.mark.parametrize("failure", ["transport", "refusal", "permission"])
def test_directory_capture_uses_typed_retry_facts(tmp_path, monkeypatch, failure):
    from ouroboros import claudexor_daemon

    root, target = tmp_path / "data", tmp_path / "folder"
    target.mkdir()
    entry = started(root, resource_ref={"workspace_kind": "directory", "strategy": "copy"},
                    target_root=str(target))
    engine = DirectoryEngine(target)
    error = ClaudexorUnavailable("daemon_unreachable", "same diagnostic", observation_timeout=True)
    if failure in {"problem", "refusal"}:
        error = ClaudexorUnavailable("engine_answer", "same diagnostic", status_code=503)
        error.problem = {"retryable": failure == "problem"}
    elif failure in {"permission", "sharing"}:
        error = PermissionError(errno.EACCES, "same diagnostic")
        if failure == "sharing":
            error.winerror = 32  # The native Windows sharing signal, distinct from access denied.
    unavailable = [True]
    def gateway():
        if unavailable[0]:
            raise error
        return engine
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", gateway)
    monkeypatch.setattr(maintenance.child, "request", lambda: None)
    # Keep this test on the actual job protocol, without the barrier fixture's transport.
    monkeypatch.setattr(job, "request_or_result", request_or_result)
    monkeypatch.setattr(job, "GENERATION", "child-one")
    body.collect_terminal(root, entry.run_id, detail=terminal(entry.run_id), background=True, generation="body-one")
    assert job.run(root, lambda: False)["items"] == 1
    body.collect_terminal(root, entry.run_id, background=True, generation="body-one")
    failed = current.run(root, entry.run_id)
    transient = failure in {"transport", "problem", "sharing"}
    assert failed.capture_job["retry"] == ("transient" if transient else "changed_input")
    assert current.collection_pending(failed) and not failed.patch_captured
    assert not collection_due(failed, generation="body-one")
    assert collection_due(failed, generation="body-two") is transient
    assert job.run(root, lambda: False)["items"] == 0
    assert not job.due(root, {}, {}, False), "failed capture alone cannot spawn a new child"
    unavailable[0] = False
    monkeypatch.setattr(job, "GENERATION", "child-two")
    assert job.run(root, lambda: False)["items"] == int(transient)
    if not transient:
        assert current.run(root, entry.run_id).capture_job == failed.capture_job
        body.collect_terminal(root, entry.run_id, background=True, generation="body-two", recapture=True)
        assert job.run(root, lambda: False)["items"] == 1
    body.collect_terminal(root, entry.run_id, background=True, generation="body-two")
    final = current.run(root, entry.run_id)
    assert final.patch_captured and not current.collection_pending(final)
    assert not engine.posts and not engine.applies and not engine.decisions
    assert not job.due(root, {}, {}, True)


@pytest.mark.parametrize("case", ["owned-foreign", "owned-unidentified", "work-foreign", "work-unidentified",
                                  "work-policy", "remote-reattached", "remote-rotated", "remote-unidentified",
                                  "remote-address", "remote-home", "remote-principal", "remote-rotated-principal",
                                  "remote-http410", "remote-http413"])
def test_recovered_directory_first_capture_retries_on_bound_store_return(tmp_path, monkeypatch, case):
    from ouroboros import claudexor_daemon, config, remote_engines, remote_returns, usage_accounting
    from ouroboros import delegate_custody as custody, delegate_folder_results as folders, execution_domain as domain
    from ouroboros.delegate_custody_reconcile import recovered_custody
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY
    from ouroboros.gateways import claudexor as wire
    from ouroboros.tools import delegate
    from tests.test_delegated_directory import _kept

    root, target = tmp_path / "data", tmp_path / "folder"
    target.mkdir()
    original = DirectoryEngine(target)
    original.store_identity = "store-a"
    unproven = DirectoryEngine(target, body=b"not this run's file")
    unproven.store_identity = "" if case.endswith("unidentified") else "store-b"
    monkeypatch.setattr(unproven, "get_run", lambda *_a, **_kw: pytest.fail("read from an unproven store"))
    attached, money = [unproven], []
    engine_ref = {}
    restore_route = None
    def not_owned():
        pytest.fail("a bound run must not fall back to the owned engine")

    if case.startswith("work-"):
        engine_ref = {"kind": "work", "descriptor": str(tmp_path / "work-engine.json"), "store": original.store_identity}
        work = SimpleNamespace(engine_descriptor=engine_ref["descriptor"])
        if case == "work-policy":
            work.engine_descriptor += ".changed"
        monkeypatch.setattr(domain, "current", lambda: work)
        monkeypatch.setattr(wire, "_endpoint_from_descriptor", lambda path: path)
        monkeypatch.setattr(domain, "_work_gateway_class", lambda: lambda _endpoint: attached[0])
        restore_route = lambda: setattr(work, "engine_descriptor", engine_ref["descriptor"])
    elif case.startswith("remote-"):
        engine_ref = {"kind": "remote", "connection": "test-remote", "ssh_host": "work@same",
                      "engine_home": "/srv/engine", "remote_root": "/srv/session-copies",
                      "principal": "host-key/501", "store": original.store_identity}
        row = {**engine_ref}
        changes = {"remote-address": {"ssh_host": "work@different"}, "remote-home": {"engine_home": "/elsewhere"}}
        row.update(changes.get(case, {}))
        ref = {**engine_ref, "store": unproven.store_identity}
        if case.endswith("principal"):
            ref["principal"] = "other-key/502"
        unproven.engine_ref, unproven.tunnel = ref, dict(ref)
        monkeypatch.setattr(config, "DATA_DIR", root)
        monkeypatch.setattr(remote_returns.ReturnBudget, "_free", lambda _self, _where=None: 4 << 30)
        monkeypatch.setattr(folders, "_free", lambda _where: 4 << 30)
        monkeypatch.setattr(remote_engines, "engine_connection", lambda name, **_kw: row)

        def connect(name, **_kw):
            assert name == engine_ref["connection"]
            if attached[0] is unproven and case in {"remote-rotated", "remote-unidentified", "remote-rotated-principal"}:
                client = remote_engines.RemoteEngineGateway.__new__(remote_engines.RemoteEngineGateway)
                client.tunnel = {**ref, "store": original.store_identity}
                # The real remote handshake challenges the attached tunnel's recorded store.
                client.handshake()
                pytest.fail("wrong or unproven tunnel store accepted")
            if attached[0] is unproven and case.startswith("remote-http"):
                raise ClaudexorUnavailable("remote_engine_changed", "engine response", status_code=int(case[-3:]))
            return attached[0]

        def answer_handshake(client, **_kw):
            client._store_identity = unproven.store_identity
            return {}

        monkeypatch.setattr(wire.ClaudexorGateway, "handshake", answer_handshake)
        monkeypatch.setattr(remote_engines, "gateway", connect)
        restore_route = lambda: row.update(engine_ref)
    original.engine_ref = engine_ref or None
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", not_owned if engine_ref else lambda: attached[0])
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda *_a, **_kw: pytest.fail("started daemon"))
    monkeypatch.setattr(usage_accounting, "record_subscription_session", lambda *a, **kw: money.append(True))
    monkeypatch.setattr(maintenance.child, "request", lambda: None)
    monkeypatch.setattr(job, "request_or_result", request_or_result)  # drive the real job at exact boundaries
    monkeypatch.setattr(job, "GENERATION", "child-before-return")

    entry, shape = recovered_custody(root, original, {
        "invocation_id": "inv-one", "idempotency_key": "inv-one", "task_id": "task-one", "route": "test",
        "request": {"mode": "agent", "access": "workspace_write", "scope": {"root": str(target)},
                    "execution": {"workspaceKind": "directory", "isolation": "envelope", "delegated": True}},
        "project_id": "project-existing", "project_owned": False, "target_root": str(target),
        "resource_ref": {"workspace_kind": "directory", "strategy": "copy", "scopePaths": ["."],
                         **({"source_root": str(target)} if case.startswith("remote-") else {})},
        "authority_source": INVESTIGATION_AUTHORITY, "engine_ref": engine_ref,
    }, "run-one", original.store_identity)
    assert custody.record_started(root, entry, shape=shape)
    detail = terminal(entry.run_id)
    detail["summary"]["effectiveAccess"] = "workspace_write"
    first = body.collect_terminal(root, entry.run_id, detail=detail, gateway=original, background=True,
                                  generation="body-before-return")
    queued = current.run(root, entry.run_id)
    manifest = custody.delegated_capture_dir(root, entry.task_id, entry.run_id) / "workspace_patch.json"
    assert first["workspace_capture"]["status"] == "pending" and queued.capture_job["state"] == "pending"
    assert queued.output_complete and queued.settled and money == [True]
    assert not queued.patch_captured and not manifest.exists() and not original.streamed

    assert job.run(root, lambda: False)["items"] == 1
    blocked = body.collect_terminal(root, entry.run_id, background=True, generation="body-before-return")
    assert blocked["workspace_capture"]["status"] == "failed"
    waiting = current.run(root, entry.run_id)
    ctx = ToolContext(repo_dir=target, drive_root=root, task_id=entry.task_id)
    answer = json.loads(delegate._read_run(ctx, entry.run_id))
    assert answer["primary_output"]["text"] == "complete answer" and answer["collection"] == {"status": "pending"}
    assert waiting.capture_job["state"] == "consumed" and not waiting.patch_captured and not waiting.patch_disposed
    assert not manifest.exists() and not unproven.streamed and not unproven.decisions
    assert not job.due(root, {}, {}, False), "the refusal alone does not spawn a child"
    assert job.run(root, lambda: False)["items"] == 0, "no retry in the same child generation"

    returned = DirectoryEngine(target)
    returned.store_identity = original.store_identity
    returned.engine_ref = engine_ref or None
    if case.startswith("remote-"):
        returned.tunnel = dict(engine_ref)
        returned.raw = json.dumps({**returned.manifest, "sourceRoot": folders.remote_source(entry)}).encode()
    attached[0] = returned
    if restore_route is not None:
        restore_route()
    monkeypatch.setattr(job, "GENERATION", "child-after-return")
    retry = case not in {"work-policy", "remote-address", "remote-home", "remote-principal",
                         "remote-rotated-principal", "remote-http410", "remote-http413"}
    assert job.run(root, lambda: False)["items"] == int(retry), "only a store refusal on the recorded route may retry"
    if not retry:
        assert waiting.capture_job["retry"] == "changed_input" and not returned.streamed and not returned.decisions
        assert not manifest.exists() and current.run(root, entry.run_id).output_source == queued.output_source
        assert money == [True] and all(not engine.posts and not engine.applies for engine in (original, unproven, returned))
        return
    done = body.collect_terminal(root, entry.run_id, gateway=returned, background=True, generation="body-before-return")
    final = current.run(root, entry.run_id)
    [file] = [row for row in done["workspace_capture"]["file_outputs"] if row.get("side") == "after"]
    assert _kept(file["path"]) == original.body
    assert waiting.capture_job["retry"] == "transient"
    assert final.patch_captured and final.patch_disposed == custody.EVIDENCE_RETAINED
    assert final.output_source == queued.output_source and money == [True] and not current.collection_pending(final)
    assert [operation for operation, _ in returned.decisions] == [{"action": "discard"}]
    assert all(not engine.posts and not engine.applies for engine in (original, unproven, returned))


@pytest.mark.parametrize("debt", ["money", "output"])
def test_body_collects_changed_terminal_but_unchanged_debt_does_not_poll(
        tmp_path, monkeypatch, driven_runtime, debt):  # noqa: F811
    from ouroboros import usage_accounting

    runtime, clock, tick = driven_runtime
    entry = started(tmp_path)
    detail, attempts, reads, broken = [terminal()], [], [], [True]
    class Engine:
        def get_run(self, rid, **kwargs):
            reads.append(rid)
            return detail[0]
        def close(self): pass
    runtime.gateway_factory = Engine
    original = body._retain_output
    def retain(*args, **kwargs):
        attempts.append(debt)
        if broken[0]:
            raise OSError(errno.EBUSY, "retention unavailable")
        return original(*args, **kwargs) if debt == "output" else None
    monkeypatch.setattr(body if debt == "output" else usage_accounting,
                        "_retain_output" if debt == "output" else "record_subscription_session", retain)
    body.observe_run(tmp_path, entry, detail[0])
    tick()
    assert attempts == [debt] and current.run(tmp_path, entry.run_id).collection_attempt["retry"] == "transient"
    broken[0] = False
    clock[0] = 10000
    tick()
    assert not reads and attempts == [debt], "elapsed time earns neither observation nor retention"
    detail[0] = terminal(text="new terminal facts", seq=5)
    assert body.observe_run(tmp_path, entry, detail[0])
    tick()
    tick()
    assert attempts == [debt, debt]
    final = current.run(tmp_path, entry.run_id)
    assert final.settled and final.output_complete and not current.collection_pending(final)
    before = len(reads)
    tick()
    assert len(reads) == before and attempts == [debt, debt]


@pytest.mark.parametrize("surface", ["delivery", "wait", "run_wait"])
def test_explicit_wait_retries_owed_money_with_retained_output(tmp_path, monkeypatch, surface):
    from ouroboros import delegate_supervision, usage_accounting
    from ouroboros.tools import delegate
    from ouroboros.tools.delegate_terminal_evidence import collect_and_deliver_terminal, retained_terminal_result

    entry = started(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=entry.task_id)
    attempts = []
    def money(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError(errno.EBUSY, "ledger unavailable")
    monkeypatch.setattr(usage_accounting, "record_subscription_session", money)
    body.collect_terminal(tmp_path, entry.run_id, detail=terminal())
    first = current.run(tmp_path, entry.run_id)
    assert first.output_complete and not first.settled
    assert retained_terminal_result(ctx, entry.run_id)["settlement"]["settled"] is False
    assert len(attempts) == 1, "a plain retained read is not a retry request"
    if surface == "delivery":
        result = collect_and_deliver_terminal(ctx, entry.run_id, terminal(), body._shape(first), first, None)
    elif surface == "wait":
        result = json.loads(delegate._read_run(ctx, entry.run_id))
    else:
        result = json.loads(delegate_supervision.run_wait(ctx, entry.run_id).text)
    final = current.run(tmp_path, entry.run_id)
    assert result["settlement"]["settled"] and final.settled and len(attempts) == 2
    assert final.output_source == first.output_source
    assert final.collection_attempt == first.collection_attempt, "money-only retry is not a capture attempt"
    assert retained_terminal_result(ctx, entry.run_id)["settlement"]["settled"]
    assert len(attempts) == 2


def test_busy_disposition_lock_opens_no_gateway_and_release_resumes_collection(
        tmp_path, driven_runtime):  # noqa: F811
    from ouroboros import delegate_custody as custody
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    runtime, clock, tick = driven_runtime
    entry = started(tmp_path)
    body.observe_run(tmp_path, entry, terminal())
    opened, factory = [], runtime.gateway_factory
    runtime.gateway_factory = lambda: opened.append(True) or factory()
    lock = custody.disposition_lock_path(tmp_path, entry)
    fd = acquire_exclusive_file_lock(lock, owner_aware_stale=True)
    assert fd is not None
    try:
        for moment in range(10):
            clock[0] = moment * 3000
            tick()
        assert not opened
        assert not current.run(tmp_path, entry.run_id).collection_attempt
    finally:
        release_exclusive_file_lock(lock, fd)
    tick()
    assert opened == [True]
    assert not current.collection_pending(current.run(tmp_path, entry.run_id))
    tick()
    assert opened == [True]
