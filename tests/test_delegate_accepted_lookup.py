"""#3138: a start the engine already accepted is read back and bound once, never sent again.

The engine double serves the declared noncreating reads (``POST /v2/runs/lookup``,
``POST /v2/threads/:id/turns/lookup``: same body, same ``Idempotency-Key``) in the engine's own strict
``ControlStartLookupResponse`` shapes (HTTP 200 ``found`` with ``handle{jobId, runId|null, state, runDir,
taskId, problem?}`` | ``turn_only`` with ``enqueueError`` | ``not_found``, each naming its ``storeId``; typed
ControlProblems otherwise) beside its creating ``POST /v2/runs``, and addresses a command by its job id or
run id as ``GET /v2/runs/:id`` does. Every consumer runs for
real through the production gateway: an explicit ``delegate_start(retry_of=...)``, the admitted
startup/periodic sweep for orphaned and still-owned starts, a review seat's own rejoin and an owner
Pause's settle and Resume pass. Only the engine is scripted; every creating POST is counted, so a
test that must send nothing proves it sent nothing.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from ouroboros import delegate_collection as body, delegate_custody as c, delegate_custody_current as current
from ouroboros import delegate_custody_reconcile as reconcile
from ouroboros.gateways import claudexor as cx
from ouroboros.delegate_custody_usage import run_names
from ouroboros.workspace_preflight import SCRATCH_UNAVAILABLE
from tests._delegated_transport_shared import (  # noqa: F401  (autouse fixture applies on import)
    _owned_gateway_uses_each_test_transport,
    Engine, ENQUEUE_ERROR, LOOKUPS, _delegating, _held, _lost_start, _rows, _start, _sweep,
)
from tests._delegate_plan_shared import plan_setup  # noqa: F401  (fixture: a found agent start in a Git tree)
from tests._review_session_route_shared import fake_route as _fake_route_fixture

fake_route = _fake_route_fixture  # the review seat's scripted engine (FakeGateway), for the panel's own rejoin


def test_recovering_a_pending_binding_keeps_its_first_positive_state_and_fences_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import delegate_accepted, owner_pause
    from ouroboros.task_results import write_task_result
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _pending

    task, token = "root-1", "lost"
    write_task_result(tmp_path, task, "running", root_task_id=task)
    assert _decide(tmp_path, _pending(tmp_path, task, token))
    engine = Engine(tmp_path)
    job = engine.accept(token, REQUEST)
    rid = engine.commands[job]["run"]
    record = {**c.invocation_record(tmp_path, token), "invocation_id": token}
    with engine.gateway() as gateway:
        entry, shape = reconcile.recovered_custody(tmp_path, gateway, record, rid, engine.store)
        emit = c.emit
        with monkeypatch.context() as failed:
            failed.setattr(c, "emit", lambda root, kind, payload: kind != c.STARTED and emit(root, kind, payload))
            assert not delegate_accepted.bind_started(tmp_path, entry, shape=shape).durable
        assert current.run(tmp_path, rid) is None and entry.resume_start_state == "unknown"
        bound, receipt = delegate_accepted.recover(tmp_path, gateway, record)
    assert receipt["action"] == "accepted_start_bound"
    assert bound.resume_start_state == current.run(tmp_path, rid).resume_start_state == "running"
    assert len(engine.lookups) == 1 and not any(method == "GET" and path.endswith(rid) for method, path in engine.paths)
    ctx = SimpleNamespace(drive_root=tmp_path, root_task_id=task, task_id=task)
    with pytest.raises(owner_pause.OwnerPauseRefused):
        owner_pause.run_operation(ctx, lambda: pytest.fail("late active start fenced this dispatch"))


def test_starter_can_stop_its_identified_uncustodied_run_after_store_returns(tmp_path, monkeypatch):
    from ouroboros.owner_pause import read_fence
    from ouroboros.delegate_resume import address
    from tests._owner_pause_ended_helpers import _decide

    registry, engine = _delegating(tmp_path, monkeypatch)
    starter = registry._ctx.task_id

    def accept_risk(job):
        invocation = engine.commands[job]["key"]
        assert _decide(tmp_path, address({"task_id": starter, "invocation_id": invocation}))

    engine.on_accept = accept_risk
    emit = c.emit
    with monkeypatch.context() as failed:
        failed.setattr(c, "emit", lambda root, kind, payload, **kw: kind != c.STARTED and emit(root, kind, payload, **kw))
        started = _start(registry)
    assert started["status"] == "started_uncustodied" and current.run(tmp_path, started["run_id"]) is None
    rid = started["run_id"]
    reply = registry.execute_result("delegate_cancel", {"run_id": rid, "reason": "Stop"}).text
    assert reply.lstrip().startswith("{"), reply
    stop = json.loads(reply)
    assert stop["status"] == c.CANCEL_REQUESTED and stop["run_may_still_be_live"]
    assert engine.cancels == [rid] and len(engine.creates) == 1
    bound = current.run(tmp_path, rid)
    assert bound.invocation_id == started["pending_invocation_id"] and bound._recovered_cancel == c.CANCEL_REQUESTED
    assert read_fence(tmp_path, starter)["active_delegated_start"]["run_id"] == rid


def test_an_explicit_retry_reads_its_accepted_start_before_route_health_and_sends_nothing(tmp_path, monkeypatch):
    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    (job, accepted), = engine.commands.items()
    engine.health, engine.paths[:] = "unavailable", []  # the model route is unhealthy now: accepted work is still read
    payload = _start(registry, retry_of=token)
    assert payload["status"] == "started" and payload["recovered_without_start"] is True, payload
    assert payload["run_id"] == accepted["run"] and payload["idempotent_recovery"] is True
    # The accepted start answers with its receipt, measured from the recorded body it did not send again.
    assert payload["note"].startswith("The engine had already accepted") and "\nreceipt:\n" in payload["note"]
    # A read-only start outside a folderless Project could receive no automatic lineage copies: none is claimed.
    assert "sent: prompt " in payload["note"] and "automatic lineage" not in payload["note"], payload["note"]
    assert ("GET", "/v2/agent-capabilities") not in engine.paths, "no route health is asked of work already accepted"
    assert [(kind, key) for kind, key, _ in engine.lookups] == [("run", token)]
    assert engine.lookups[0][2] == engine.creates[0][2], "the lookup carries the recorded start's exact body"
    assert len(engine.creates) == 1, "the accepted start is read, never sent again"
    held, = _held(tmp_path, token)
    assert (held.run_id, held.daemon_store_id, held.task_id) == (accepted["run"], "store-a", "t-family")
    started, = _rows(tmp_path, c.STARTED, token)
    assert started["accepted_start_lookup"] == "found" and started["recovered_from_pending_invocation"] is True
    assert c.invocation_record(tmp_path, token)["state"] == "started" and c.pending_invocations(tmp_path) == []
    again = _start(registry, retry_of=token)
    assert (again["reason"], again["run_id"]) == ("invocation_already_started", accepted["run"])
    assert all(not {"persistent", "persistent_replacement"} & row.keys() for row in (payload, again))
    assert len(engine.creates) == 1 and len(engine.lookups) == 1


def _persistent_catalog(monkeypatch):
    from tests._delegated_transport_shared import _REAL_GATEWAY

    read = _REAL_GATEWAY.agent_capabilities

    def capabilities(self, **kwargs):
        catalog = read(self, **kwargs)
        return {**catalog, "runControlKeys": ["reasoningMode", "strictModel"],
                "harnesses": [{**row, "reasoningModes": ["persistent"]} for row in catalog["harnesses"]]}

    monkeypatch.setattr(_REAL_GATEWAY, "agent_capabilities", capabilities)


@pytest.mark.parametrize("lookup", [True, False], ids=["accepted-lookup", "physical-replay"])
def test_retry_receipt_preserves_the_persistent_requests_original_provenance(tmp_path, monkeypatch, lookup):
    registry, engine = _delegating(tmp_path, monkeypatch, lookup=lookup)
    _persistent_catalog(monkeypatch)
    token = "persistent-pending"
    request = {"prompt": "Original assignment", "instructions": "Original instructions", "mode": "ask",
               "access": "readonly", "scope": {"kind": "project", "root": str(tmp_path)},
               "harnesses": ["some-route"], "primaryHarness": "some-route", "model": "weak-model",
               "authPreference": "subscription", "reasoningMode": "persistent", "strictModel": True}
    expected = {"requested": "persistent", "submitted": "persistent", "origin": "owner_words",
                "basis": {"source": "initial_user", "msg_id": "original-words"}}
    with engine.gateway() as gateway:
        handle = gateway.start_run(request, idempotency_key=token)
    assert c.record_start_requested(tmp_path, run_id="", task_id=registry._ctx.task_id,
                                    project_id="prj-existing", project_owned=False, route="some-route",
                                    invocation_id=token, idempotency_key=token, request=request, persistent=expected,
                                    daemon_store_id=c.admitted_store_id(handle), store_identity_unproven=False)
    assert c.invocation_record(tmp_path, token)["persistent"] == expected
    engine.paths.clear()
    c._CUSTODY.clear()
    recovered = _start(registry, retry_of=token)
    assert (recovered["status"], recovered["run_id"], recovered["persistent"]) == ("started", handle["runId"], expected)
    assert bool(recovered.get("recovered_without_start")) is lookup
    original = (token, engine.store, request)
    assert engine.creates == [original] * (1 if lookup else 2)
    assert engine.lookups == ([("run", token, request)] if lookup else [])
    if lookup:
        assert ("GET", "/v2/agent-capabilities") not in engine.paths
    c._CUSTODY.clear()
    paths = list(engine.paths)
    already_bound = _start(registry, retry_of=token)
    assert (already_bound["reason"], already_bound["run_id"], already_bound["persistent"]) == (
        "invocation_already_started", handle["runId"], expected)
    assert engine.paths == paths, "the saved receipt must not consult the engine again"


@pytest.mark.parametrize("bind_before_adoption", [False, True], ids=["pending", "bound"])
@pytest.mark.parametrize("choice", ["persistent", "replacement", "ordinary"])
def test_crash_successor_keeps_the_lost_starts_reasoning_choice(tmp_path, monkeypatch, choice, bind_before_adoption):
    """A physical start's reply is lost, and the worker's local handles are gone. The next episode must name only
    the original request's choice, whether the accepted run has since been bound or is still an open invocation."""
    from types import SimpleNamespace

    from ouroboros import delegate_bootstrap_identity, delegate_recovery, subagent_bootstrap
    from ouroboros.persistent_reasoning import persistent_fact
    from ouroboros.tools import delegate

    registry, engine = _delegating(tmp_path, monkeypatch)
    task_id = registry._ctx.task_id
    task = {"id": task_id, "_attempt": 2, "drive_root": str(tmp_path), "_working_recovery": {}}
    successor = SimpleNamespace(task_id=task_id, task_attempt=2, drive_root=tmp_path, budget_drive_root=tmp_path)
    choose = delegate.prepare_delegate_start_actor
    basis = {"source": "initial_user", "msg_id": "owner-mode"}
    if choice == "persistent":
        _persistent_catalog(monkeypatch)

    def actor(ctx, drive, **kwargs):
        selected, refusal = choose(ctx, drive, **kwargs)
        assert not refusal, refusal
        if kwargs.get("recovering"):
            return selected, refusal
        effort = selected.get("effort_fact") or {}
        if choice == "persistent":
            effort = persistent_fact("scheduled", basis)
        elif choice == "replacement":  # what the scheduled actor emits for a later fresh assignment start
            effort = {**effort, "persistent_replacement": True}
        return {**selected, "effort_fact": effort, "work_order_fingerprint": "a" * 64,
                "authority_fingerprint": delegate_recovery.authority_fingerprint_from_task(task)}, refusal

    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", actor)
    engine.lose = 1
    token = _start(registry)["pending_invocation_id"]
    (key, store, wire), = engine.creates
    assert (key, store) == (token, engine.store)
    expected = {}
    if choice == "persistent":
        assert wire["reasoningMode"] == "persistent" and wire["strictModel"] is True and "effort" not in wire
        expected = {"persistent": {"requested": "persistent", "submitted": "persistent",
                                   "origin": "scheduled", "basis": basis}}
    else:
        assert "reasoningMode" not in wire and "strictModel" not in wire and wire["effort"]
        if choice == "replacement":
            expected = {"persistent_replacement": True}
    assert "persistent_replacement" not in wire

    def reasoning(row):
        return {key: row[key] for key in ("persistent", "persistent_replacement") if key in row}

    c._CUSTODY.clear()
    record = c.invocation_record(tmp_path, token)
    assert reasoning(record) == expected
    assert reasoning(c.pending_invocations(tmp_path)[0]) == expected
    if choice == "persistent":  # the first assignment's marker can also be recovered from its durable pending row
        bootstrap = {key: record[key] for key in ("work_order_fingerprint", "selected_subagent_id", "config_fingerprint")}
        before = list(engine.paths)
        unbound = delegate_bootstrap_identity.initial_receipt(successor, bootstrap)
        assert (unbound["invocation_state"], unbound["retry_of"], reasoning(unbound)) == ("pending", token, expected)
        assert engine.paths == before
    reservation = delegate_recovery.prepare_worker_crash_handoff(
        tmp_path, task, old_attempt=1, new_attempt=2, worker_id=1, exitcode=1)
    assert reservation["pending_invocation_id"] == token and not reservation["run_id"]

    if bind_before_adoption:
        accepted = _start(registry, retry_of=token)
        assert accepted["recovered_without_start"] and reasoning(accepted) == expected
        assert engine.lookups == [("run", token, wire)]
        run_id = accepted["run_id"]
        c._CUSTODY.clear()
    paths = list(engine.paths)
    wake = json.loads(subagent_bootstrap._adopt_recovery_handoff(successor, task))
    recovered = wake["recovery"]
    assert wake["status"] == "configured_session_continuation"
    assert recovered["status"] == "adopted" and recovered["liveness"] == "unobserved"
    assert reasoning(recovered) == expected
    if bind_before_adoption:
        assert recovered["run_id"] == run_id
        replied = _start(registry, retry_of=token)
        assert replied["reason"] == "invocation_already_started" and reasoning(replied) == expected
    else:
        assert recovered["pending_invocation_id"] == token and not recovered["run_id"]
    assert engine.paths == paths and len(engine.creates) == 1


@pytest.mark.parametrize("path", ["retry", "sweep"])
def test_credit_start_lookup_miss_cannot_create_again(tmp_path, monkeypatch, path):
    from ouroboros import claudexor_credit_dispatch
    from ouroboros.delegate_resume import LOOKUP_ONLY

    approval = {"client": "ouroboros-fixture", "revisions": ["revision-a"]}
    # This transport double's harness is named some-route; stamp its first
    # body at the exact producer seam to exercise the real recovery consumers.
    def approve(_gateway, request, *, ctx):
        request["creditApproval"] = approval

    monkeypatch.setattr(claudexor_credit_dispatch, "add_session_approval", approve)
    monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", lambda _ctx=None: True)
    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    engine.commands.clear()  # even an authoritative not_found proves no permission to POST here
    engine.lookups.clear()
    if path == "retry":
        assert _start(registry, retry_of=token)["reason"] == LOOKUP_ONLY
    else:
        _sweep(tmp_path, engine)
    assert len(engine.creates) == 1
    assert engine.lookups and all(body == engine.creates[0][2] for _, _, body in engine.lookups)
    assert engine.creates[0][2]["creditApproval"] == approval
    assert c.invocation_record(tmp_path, token)["state"] == "pending"


def test_accepted_lookup_keeps_the_original_named_note_receipt_after_an_edit(tmp_path, monkeypatch):
    from hashlib import sha256

    from ouroboros.knowledge import resolve_knowledge_address
    from ouroboros.subagent_runtime import exact_start
    from ouroboros.subagents import DelegationRoute
    from tests._delegated_transport_shared import _transport_snapshot

    registry, engine = _delegating(tmp_path, monkeypatch)
    address = resolve_knowledge_address(tmp_path, "witness-note", "global")
    address.path.parent.mkdir(parents=True, exist_ok=True)
    # Exercise a Windows-authored note on every platform, without text-mode translation.
    original = "# A synthetic note\r\n\r\nWhole old text.\r\n"
    address.path.write_bytes(original.encode("utf-8"))
    engine.lose = 1
    lost = json.loads(exact_start(registry._ctx, "Read the note.", {
        "snapshot": _transport_snapshot(DelegationRoute("some-route", "weak-model"), "readonly"),
        "knowledge_notes": [{"topic": "witness-note"}],
    }).text)
    token = lost["pending_invocation_id"]
    address.path.write_bytes(b"# Edited later\n")
    c._CUSTODY.clear()
    accepted = _start(registry, retry_of=token)
    revision = sha256(original.encode()).hexdigest()
    assert accepted["recovered_without_start"] and accepted["named_notes"] == {"sent": [{
        "topic": "witness-note", "scope": "global", "revision": revision, "chars": len(original)}]}
    assert f"witness-note (global)@{revision[:12]}" in accepted["note"]
    assert len(engine.creates) == len(engine.lookups) == 1
    assert engine.lookups[0][2] == engine.creates[0][2] and original in engine.lookups[0][2]["instructions"]


@pytest.mark.parametrize("selection", ["selected", "lineage", "empty"])
def test_an_accepted_retry_names_its_recorded_selection_and_lineage_only_where_copies_could_be(
        tmp_path, monkeypatch, selection):
    """A found start answers with what this invocation recorded: its selected copies, from the invocation row (the
    binding this read makes carries no request row), and "no record" of automatic lineage only for a folderless
    read-only start that selected nothing, the one start that could have received such copies."""
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _REAL_GATEWAY

    registry, engine = _delegating(tmp_path, monkeypatch)
    ctx = registry._ctx
    ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}  # Project work without a folder
    # The scripted engine knows one root; the start's own scratch scope registers as a new project. The start reads the
    # registration through its receipt; this one is an engine answer carrying only an id (no ``created``, root or
    # store), so no engine trait is learned for the tests after this one.
    monkeypatch.setattr(_REAL_GATEWAY, "project_registration_receipt", lambda _self, _root: {
        "id": "prj-scratch", "created": None, "registration_root": None, "registration_store_id": None})
    drive = tmp_path / "task_drives" / ctx.task_id
    drive.mkdir(parents=True, exist_ok=True)
    (drive / "one.md").write_text("known", encoding="utf-8")
    engine.lose = 1
    chosen = {} if selection == "lineage" else {
        "input_files": [{"root": "task_drive", "path": "one.md"}] if selection == "selected" else []}
    lost = json.loads(delegate._delegate_start(ctx, "Read it.", max_seconds=120, **chosen).text)
    token = lost.get("pending_invocation_id")
    assert token, json.dumps(lost)
    recorded = c.invocation_record(tmp_path, token).get("input_files")
    c._CUSTODY.clear()  # the worker that held the reply is gone
    answer = _start(registry, retry_of=token)
    assert answer["recovered_without_start"] and len(engine.creates) == len(engine.lookups) == 1, answer
    assert ("input_files" in answer) is (selection != "lineage") and answer.get("input_files") == recorded, answer
    if selection == "selected":
        assert [(row["path"], row["size"]) for row in recorded] == [("one.md", 5)], recorded
        assert "inputs: 1 file, 5 bytes, prepared before the first send" in answer["note"], answer["note"]
        assert "automatic lineage" not in answer["note"], "a nonempty selection replaces lineage copies"
    else:
        assert recorded == ([] if selection == "empty" else None)
        assert "inputs: automatic lineage, no record" in answer["note"], answer["note"]
    paths = engine.paths[:]
    again = _start(registry, retry_of=token)
    assert (again["status"], again["reason"], again["run_id"]) == (
        "refused", "invocation_already_started", answer["run_id"]), again
    assert ("input_files" in again) is (selection != "lineage") and again.get("input_files") == recorded, again
    assert engine.paths == paths, "the already-bound retry does not contact the engine"


@pytest.mark.parametrize("binding", ["retry", "sweep"])
def test_an_accepted_retry_returns_the_staged_range_it_actually_sent(tmp_path, monkeypatch, binding):
    """After restaging, recover the original product rows whether the retry or the sweep binds the run."""
    import subprocess
    from pathlib import Path

    from ouroboros.tools import delegate

    registry, engine = _delegating(tmp_path, monkeypatch)
    repo = tmp_path / "fixture"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.org",
                                        *args], cwd=repo).strip().decode("ascii")

    git("init", "-q")
    selected = repo / "note.txt"
    selected.write_bytes(b"before\n")
    git("add", "--", selected.name)
    base = git("commit-tree", git("write-tree"), "-m", "Synthetic base")
    selected.write_bytes(b"first staging \xff\n")  # a text diff with a lossless UTF-8 companion
    git("add", "--", selected.name)
    engine.lose = 1
    lost = json.loads(delegate._delegate_start(registry._ctx, "Read it.", max_seconds=120, input_files=[{
        "git_range": {"repository": repo.name, "base": base, "head": "[staged]"}}]).text)
    token = lost.get("pending_invocation_id")
    assert token, lost
    recorded = c.invocation_record(tmp_path, token)["input_files"]
    assert {row["path"] for row in recorded} == {"range.json", "range.patch", "range.patch.txt"}, recorded
    frozen = recorded[0]["git_range"]
    assert frozen["kinds"] == {"base": "commit", "head": "staged_index"}
    home = Path(recorded[0]["retained"]).parents[4]
    before = {path: path.read_bytes() for path in home.rglob("*") if path.is_file()}
    patch = next(Path(row["retained"]) for row in recorded if row["path"] == "range.patch")
    assert b"first staging \xff\n" in before[patch]

    selected.write_bytes(b"second staging\n")
    git("add", "--", selected.name)
    assert git("write-tree") != frozen["head"]
    c._CUSTODY.clear()
    if binding == "sweep":
        from tests._delegated_transport_shared import _delegate_registry

        outcome, = _sweep(tmp_path, engine, live={registry._ctx.task_id}, replay=lambda: False)
        assert outcome["action"] == "accepted_start_bound", outcome
        paths = engine.paths[:]
        outsider = _start(_delegate_registry(tmp_path, monkeypatch, task_id="other"), retry_of=token)
        assert outsider["reason"] == "invocation_not_owned" and "input_files" not in outsider, outsider
        monkeypatch.setattr(delegate, "start_inputs", lambda *_a, **_kw: pytest.fail("retried selection preparation"))
    answer = _start(registry, retry_of=token)
    if binding == "sweep":
        assert (answer["status"], answer["reason"], answer["run_id"]) == (
            "refused", "invocation_already_started", outcome["run_id"]), answer
        assert engine.paths == paths, "neither retry looks up or sends again"
    else:
        assert answer["status"] == "started" and answer["recovered_without_start"], answer
    assert answer["input_files"] == recorded
    assert len(engine.creates) == len(engine.lookups) == 1 and engine.lookups[0][2] == engine.creates[0][2]
    assert {path: path.read_bytes() for path in home.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("case", ["drive_untraversable", "moved_to_folderless", "moved_to_folder"])
def test_an_accepted_retry_decides_its_lineage_line_from_its_own_recorded_request(tmp_path, monkeypatch, case):
    """The lineage line of a found start comes from what THAT start's request recorded (its ``scope.root`` is this
    invocation's own preparation address, or not), never from the task's present folder, and nothing touches the
    filesystem before the lookup: a task drive the process cannot traverse still lets the one lookup reach the
    engine; a work moved after its first start keeps the line its first request warrants, in both directions."""
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _REAL_GATEWAY

    registry, engine = _delegating(tmp_path, monkeypatch)
    ctx = registry._ctx
    first_folderless = case != "moved_to_folderless"
    folder = tmp_path.parent / f"folder-{tmp_path.name}"
    folder.mkdir(exist_ok=True)
    ctx.project_id = ctx.task_metadata["project_id"] = "test-project"
    if first_folderless:
        ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    else:
        ctx.workspace_root, ctx.workspace_mode = str(folder), "external"
    monkeypatch.setattr(_REAL_GATEWAY, "project_registration_receipt", lambda _self, _root: {
        "id": "prj-scratch", "created": None, "registration_root": None, "registration_store_id": None})
    drive = tmp_path / "task_drives" / ctx.task_id
    drive.mkdir(parents=True, exist_ok=True)
    (drive / "brief.md").write_text("first attempt", encoding="utf-8")
    engine.lose = 1
    token = json.loads(delegate._delegate_start(ctx, "Read the brief.", max_seconds=120).text)["pending_invocation_id"]
    c._CUSTODY.clear()
    carrier = tmp_path / "task_drives"
    if case == "moved_to_folderless":  # the same work, now in a Project without a folder
        ctx.workspace_root, ctx.workspace_mode = "", ""
        ctx.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    elif case == "moved_to_folder":
        ctx.workspace_root, ctx.workspace_mode = str(folder), "external"
        ctx.task_metadata.pop("resource_intent", None)
    else:
        carrier.chmod(0)
    try:
        answer = _start(registry, retry_of=token)
    finally:
        carrier.chmod(0o755)
    assert answer["recovered_without_start"] and len(engine.creates) == len(engine.lookups) == 1, answer
    assert ("inputs: automatic lineage, no record" in answer["note"]) is first_folderless, answer["note"]


@pytest.mark.parametrize("investigation", [True, False], ids=["investigation", "writer"])
def test_a_start_found_by_its_key_says_when_it_is_an_evidence_only_investigation(plan_setup, monkeypatch, investigation):  # noqa: F811
    """A found agent start reads its recorded purpose: an investigation says, briefly, that nothing from it is
    applied (no promise about its copy); a found writing start, whose diff may land, says no such thing."""
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY

    p = plan_setup
    if investigation:
        p.ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent")
        p.ctx.workspace_mode = "external"
    p.engine.fail_next = True
    token = p.start("Look at the folder", mode="agent")["pending_invocation_id"]
    record = c.invocation_record(p.root, token)
    assert (record["authority_source"] == INVESTIGATION_AUTHORITY) is investigation and record["snapshot_id"], record
    monkeypatch.setattr(p.engine, "operations", lambda: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
    monkeypatch.setattr(p.engine, "lookup_run", lambda body, *, idempotency_key: {
        "status": "found", "storeId": "store-plan", "handle": {
            "jobId": "accepted", "runId": p.engine.accepted[idempotency_key]["runId"], "state": "running"}}, raising=False)
    sent = len(p.engine.calls)
    c._CUSTODY.clear()
    found = p.start("", retry_of=token)
    assert found.get("recovered_without_start") and len(p.engine.calls) == sent, found
    said = "investigation: evidence-only investigation: nothing from it is applied" in found["note"]
    assert said is investigation, found["note"]


@pytest.mark.parametrize("consumer", ["retry", "sweep"])
def test_a_queued_job_with_no_run_yet_is_bound_by_its_job_id_and_settles_once_through_it(tmp_path, monkeypatch, consumer):
    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    engine.queue_runs = True
    engine.commands.clear()
    job = engine.accept(token, engine.creates[0][2], run=False)  # accepted, still queued: no run bound
    if consumer == "retry":
        payload = _start(registry, retry_of=token)
        assert (payload["status"], payload["run_id"], payload["lookup"]["state"]) == ("started", job, "queued"), payload
        assert f'Use delegate_wait(run_id="{job}") to collect its outcome' in payload["note"], payload["note"]
        assert "already ended" not in payload["note"], payload["note"]
    else:  # the owner is live: the sweep reads and binds, never replays, cancels or settles
        outcome, = _sweep(tmp_path, engine, live={"t-family"})
        assert (outcome["action"], outcome["run_id"], outcome["state"]) == ("accepted_start_bound", job, "queued")
    held, = _held(tmp_path, token)
    assert held.run_id == job and not held.settled and engine.cancels == []
    run = engine.bind_run(job, state="succeeded")  # the job's run binds and ends; custody keeps the job's name
    detail = engine.gateway().get_run(job)
    assert run_names(detail) == {job, run}
    for _ in range(2):  # the body's ordinary collection, repeated: one settlement, one cost row
        body.collect_terminal(tmp_path, job, gateway=engine.gateway(), detail=detail)
    settled = current.run(tmp_path, job)
    assert settled.settled and settled.terminal_state == "succeeded" and settled.cost_usd == 0.25
    assert len(_rows(tmp_path, c.SETTLED, run_id=job)) == 1 and len(_rows(tmp_path, c.LEDGER_RECORDED)) == 1
    assert current.run(tmp_path, run) is None and len(engine.creates) == 1


@pytest.mark.parametrize("consumer", ["retry", "sweep"])
def test_a_job_that_failed_before_any_run_settles_as_an_observed_failure_with_unknown_cost(tmp_path, monkeypatch, consumer):
    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    engine.commands.clear()
    failure = {"code": "route_preflight_refused", "safeMessage": "the route refused before any run started"}
    problem = {"message": "the route refused before any run started", "code": "route_preflight_refused", "status": 403,
               "retryable": False, "requiredActions": ["Change the route."], "context": {"detail": "kept"}}
    job = engine.accept(token, engine.creates[0][2], run=False, state="failed", spend=None, failure=failure,
                        problem=problem)
    if consumer == "retry":
        from ouroboros import model_sleep
        from tests._delegated_transport_shared import _delegate_registry

        payload = _start(registry, retry_of=token)
        assert (payload["run_id"], payload["lookup"]["state"]) == (job, "failed"), payload
        assert payload["lookup"]["problem"] == problem, "the job's recorded failure is its outcome, kept whole"
        # Still the accepted start (its custody, money and results unchanged), never polled as live: the note names
        # the command the read found ended (no run began), its recorded failure and when the same id answers.
        said = payload["note"].split("\n", 1)[0]  # the note, before its receipt
        assert payload["status"] == "started" and "its run" not in said, said
        assert ("When the engine was read, the command it accepted had already ended (failed). lookup.problem is "
                f'the failure its job recorded. Use delegate_wait(run_id="{job}") to collect its outcome; if '
                "collection is still pending, the call may wait.") in said, said
        # Called before the collection, the wait does not answer with an outcome: here a parking worker sleeps.
        registry._ctx.owner_wait_callback = lambda *_a, **_k: "unknown"  # a worker that parks its sleep
        registry._ctx.task_attempt = 1  # the attempt the family's running record names
        early = json.loads(registry.execute_result("delegate_wait", {"run_id": job}).text)  # before the collection
        assert (early["reason"], early["slept"], early["runs"]) == ("sleep_armed", False, [job]), early
        assert "failure" not in early and not model_sleep.wake_reason(registry._ctx, {"runs": [job]}), early
        body.collect_terminal(tmp_path, job, gateway=engine.gateway(), detail=engine.gateway().get_run(job))
        assert model_sleep.wake_reason(registry._ctx, {"runs": [job]}), "its collection wakes that sleep"
        later = _delegate_registry(tmp_path, monkeypatch)  # the nanny's next turn, its earlier wait answered
        waited = json.loads(later.execute_result("delegate_wait", {"run_id": job}).text)
        assert (waited["status"], waited["run_id"], waited["state"], waited["failure"]) == (
            "terminal", job, "failed", failure), waited
        assert waited["cost"]["cost_usd"] is None and waited["sleep"]["mode"] == "answered_at_call", waited
    else:  # an orphaned start: bound, then reconciled like any open run of an ended owner
        outcome, = _sweep(tmp_path, engine)
        assert (outcome["run_id"], outcome["action"], outcome["settled"]) == (job, "settle_attempted", True), outcome
        bound, = [row for row in _rows(tmp_path, c.RECONCILED) if row.get("action") == "accepted_start_bound"]
        assert (bound["run_id"], bound["state"], bound["problem"]) == (job, "failed", problem)
    settled = current.run(tmp_path, job)
    assert settled.settled and settled.terminal_state == "failed"
    assert settled.cost_usd is None and not settled.spend_disclosed, "no cost was reported: it stays unknown, never zero"
    row, = _rows(tmp_path, c.SETTLED, run_id=job)
    assert (row["state"], row["failure_code"], row["cost_usd"]) == ("failed", "route_preflight_refused", None)
    # Only the lost POST's own unknown-outcome row: the recovery adds no refusal, definite or not.
    assert [row.get("definite") for row in _rows(tmp_path, c.START_FAILED, token)] == [False]
    assert c.invocation_record(tmp_path, token)["state"] == "started" and len(engine.creates) == 1


def test_a_sweep_that_binds_the_job_while_its_start_waits_converges_with_the_starts_own_receipt(tmp_path, monkeypatch):
    """The ordinary race, recovery first: the original POST waits for its run, the periodic sweep reads the
    accepted job and binds its job id, then the original reply names the run. One custody and cost row."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    engine.queue_runs = True
    seen = {}

    def sweep_while_the_post_waits(job):
        seen["outcomes"] = _sweep(tmp_path, engine, live={"t-family"})
        seen["run"] = engine.bind_run(job)
    engine.on_accept = sweep_while_the_post_waits
    payload = _start(registry)
    (job, _command), = engine.commands.items()
    token = payload["invocation_id"]
    assert [(row["action"], row["run_id"]) for row in seen["outcomes"]] == [("accepted_start_bound", job)]
    assert payload["status"] == "started" and payload["run_id"] == job, "the start answers with the bound run's name"
    held, = _held(tmp_path, token)
    assert held.run_id == job and held.max_seconds == 120, "the start's own facts land on the one row"
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {job}
    assert current.run(tmp_path, seen["run"]) is None and c.invocation_record(tmp_path, token)["run_id"] == job
    engine.commands[job]["state"] = "succeeded"
    for _ in range(2):  # the owner ended: the orphan sweep settles the one row once
        _sweep(tmp_path, engine)
    assert len(_rows(tmp_path, c.SETTLED, run_id=job)) == 1 and len(_rows(tmp_path, c.LEDGER_RECORDED)) == 1
    assert _rows(tmp_path, c.SETTLED, run_id=seen["run"]) == [], "the run's other name holds no second row"
    assert len(engine.creates) == 1


def _short_lock_wait(monkeypatch, bound=0.3):
    """The actor decision lock's real O_EXCL file lock, its contention bound cut from 20 s for a fast test."""
    from ouroboros import platform_layer

    real = platform_layer.acquire_exclusive_file_lock

    def acquire(path, *args, timeout_sec=4.0, **kwargs):
        return real(path, *args, timeout_sec=min(float(timeout_sec), bound), **kwargs)
    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", acquire)


class _DecisionHeld:
    """Another writer of the task still inside its decision, holding the real actor lock until released."""

    def __init__(self, root, task_id):
        self.root, self.task_id = root, task_id
        self.held, self.release = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._hold, daemon=True)

    def _hold(self):
        with c.actor_decision_lock(self.root, self.task_id):
            self.held.set()
            self.release.wait(10)

    def __enter__(self):
        self.thread.start()
        assert self.held.wait(5)
        return self

    def __exit__(self, *_exc):
        self.release.set()
        self.thread.join(10)


@pytest.mark.parametrize("first", ["the_bound_row_settles", "the_in_session_cancel"])
def test_a_start_whose_decision_lock_a_recovery_holds_publishes_no_rival_row(tmp_path, monkeypatch, first):
    """Recovery first: the periodic read binds the queued job's id and is still inside its decision when the
    start's own receipt, naming the run id, cannot take the lock. That receipt publishes nothing: the job's row
    is the one row, the run stays this process's ``started_uncustodied`` handle with its retry token, and money
    is recorded once whichever settles first (``delegate_accepted.deferred_money``)."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    engine.queue_runs = True
    _short_lock_wait(monkeypatch)
    seen = {}

    def read_then_hold(job):
        seen["outcomes"] = _sweep(tmp_path, engine, live={"t-family"})
        seen["run"] = engine.bind_run(job)
        seen["lock"] = _DecisionHeld(tmp_path, "t-family").__enter__()
    engine.on_accept = read_then_hold
    try:
        payload = _start(registry)
    finally:
        seen["lock"].__exit__()
    (job, _command), = engine.commands.items()
    token, run = payload["invocation_id"], seen["run"]
    assert [(row["action"], row["run_id"]) for row in seen["outcomes"]] == [("accepted_start_bound", job)]
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {job}, "no rival row under the run's name"
    assert (payload["status"], payload["run_id"], payload.get("pending_invocation_id")) == ("started_uncustodied", run, token)
    assert current.run(tmp_path, run) is None and c.invocation_record(tmp_path, token)["run_id"] == job
    engine.commands[job]["state"] = "succeeded"
    assert body.record_terminal_money(tmp_path, c._CUSTODY[run], engine._detail(job)) == {
        "settled": False, "ledger_recorded": False, "retried": False, "deferred": "invocation_held_elsewhere",
        "held_by": job}, "the bound row's settlement records it, never this name"

    def cancel():
        return json.loads(registry.execute_result("delegate_cancel", {"run_id": run}).text)
    if first == "the_in_session_cancel":
        assert cancel()["status"] == c.CANCEL_CONFIRMED, "the process-local handle still reaches its run"
        _sweep(tmp_path, engine)  # its owner ended: the one row settles
    else:
        _sweep(tmp_path, engine)
        assert cancel()["status"] == c.CANCEL_CONFIRMED
    assert len(_rows(tmp_path, c.LEDGER_RECORDED)) == 1 and len(_rows(tmp_path, c.SETTLED, run_id=job)) == 1
    assert _rows(tmp_path, c.SETTLED, run_id=run) == [] and current.run(tmp_path, run) is None
    assert len(engine.creates) == 1


def _start_under_a_held_decision(tmp_path, monkeypatch, *, start=_start):
    """A recovery has read the accepted job and is still inside its decision, nothing published yet, when the
    start's own receipt (naming the run id) cannot take the lock: the run stays this process's handle with its
    invocation pending, and the engine then finishes it. The held decision is returned for the test to end."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    _short_lock_wait(monkeypatch)
    seen = {}

    def hold(job):
        seen["job"], seen["decision"] = job, _DecisionHeld(tmp_path, "t-family").__enter__()
    engine.on_accept = hold
    try:
        payload = start(registry)
        run, token, job = payload["run_id"], payload["invocation_id"], seen["job"]
        assert (payload["status"], c.invocation_record(tmp_path, token)["state"]) == ("started_uncustodied", "pending")
    except BaseException:
        if "decision" in seen:
            seen["decision"].__exit__()
        raise
    engine.commands[job]["state"] = "succeeded"
    return registry, engine, run, token, job, seen["decision"]


def _stale_read(engine, job):
    """What the held read saw: the command queued, no run yet."""
    engine.answer = (200, {"status": "found", "storeId": "store-a",
                           "handle": {"jobId": job, "runId": None, "state": "queued"}})


@pytest.mark.parametrize("consumer", ["money_writer", "in_session_cancel", "in_session_wait"])
def test_a_process_local_run_records_no_money_before_the_reads_binding_lands(tmp_path, monkeypatch, consumer):
    """The nanny's repro (2026-11-11, money before the read's publication), through every consumer of the
    handle: the money writer itself, the in-session cancel and the in-session wait meet the terminal while the
    invocation is still pending, so a read may yet bind its other engine name. None records money under the
    run's name; the read's job binding then records it once, and a later wait on the handle delivers the
    answer with no second cost."""
    registry, engine, run, token, job, decision = _start_under_a_held_decision(tmp_path, monkeypatch)

    def wait():
        return json.loads(registry.execute_result("delegate_wait", {"run_id": run}).text)
    try:
        if consumer == "money_writer":
            assert body.record_terminal_money(tmp_path, c._CUSTODY[run], engine._detail(job)) == {
                "settled": False, "ledger_recorded": False, "retried": False,
                "deferred": "custody_publication_unconfirmed"}
        elif consumer == "in_session_cancel":
            cancelled = json.loads(registry.execute_result("delegate_cancel", {"run_id": run}).text)
            assert (cancelled["status"], cancelled["state"]) == (c.CANCEL_CONFIRMED, "succeeded"), cancelled
        else:  # its own supervision save needs the held decision too: typed, nothing recorded yet
            assert wait()["reason"] == "supervision_state_unsaved"
        assert _rows(tmp_path, c.LEDGER_RECORDED) == [] and not c._CUSTODY[run].settled
    finally:
        decision.__exit__()
    _stale_read(engine, job)
    _sweep(tmp_path, engine)  # its owner ended: the read binds the job id and its one row settles
    waited = wait()
    assert (waited.get("collection") or {}).get("reason") == "custody_publication_unconfirmed", waited
    assert "the complete answer" in json.dumps(waited), "the handle still delivers its terminal answer"
    assert [row["run_id"] for row in _rows(tmp_path, c.LEDGER_RECORDED)] == [job]
    assert len(_rows(tmp_path, c.SETTLED, run_id=job)) == 1 and _rows(tmp_path, c.SETTLED, run_id=run) == []
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {job} and len(engine.creates) == 1
    _sweep(tmp_path, engine)
    assert len(_rows(tmp_path, c.LEDGER_RECORDED)) == 1 and current.run(tmp_path, job).settled


def test_a_deferred_run_its_wait_publishes_first_records_once_and_the_stale_read_adopts_it(tmp_path, monkeypatch):
    """The adjacent order: the same handle's cancel defers its money, then the decision ends before any read
    binds. The in-session wait re-publishes the run's own STARTED (its invocation still pending) and records
    the money there; a read listed before, answering the stale queued job, adopts that row. One row, one cost."""
    registry, engine, run, token, job, decision = _start_under_a_held_decision(tmp_path, monkeypatch)
    try:
        assert json.loads(registry.execute_result("delegate_cancel", {"run_id": run}).text)["status"] == c.CANCEL_CONFIRMED
        listed, = [row for row in c.pending_invocations(tmp_path) if row["invocation_id"] == token]
    finally:
        decision.__exit__()
    assert _rows(tmp_path, c.LEDGER_RECORDED) == []
    waited = json.loads(registry.execute_result("delegate_wait", {"run_id": run}).text)
    assert (waited["settlement"]["settled"], waited["settlement"]["ledger_recorded"]) == (True, True), waited
    _stale_read(engine, job)
    outcome = reconcile._observe_pending_invocation(tmp_path, engine.gateway(), listed)
    assert (outcome["action"], outcome["run_id"]) == ("accepted_start_adopted", run), outcome
    _sweep(tmp_path, engine)
    assert [row["run_id"] for row in _rows(tmp_path, c.LEDGER_RECORDED)] == [run]
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {run} and len(engine.creates) == 1


def test_a_process_local_runs_terminal_answer_repeats_the_gap_its_start_recorded(tmp_path, monkeypatch):
    """A start whose scratch failed and whose STARTED publication was deferred (a recovery held the decision) keeps the
    bare ``service_gap`` code beside its handle, so the caller's terminal ``delegate_wait`` line still says it: the
    code only, never a request body, with nothing sent again and no second cost."""
    from ouroboros.tools import delegate
    from ouroboros.workspace_preflight import PREPARATION_FAILURES

    monkeypatch.setattr(delegate, "recorded_beside", lambda _row: {"service_gap": SCRATCH_UNAVAILABLE})
    registry, engine, run, token, job, decision = _start_under_a_held_decision(tmp_path, monkeypatch)
    decision.__exit__()
    assert c._CUSTODY[run].request_event == {"service_gap": SCRATCH_UNAVAILABLE}, "this handle's start metadata only"
    waited = json.loads(registry.execute_result("delegate_wait", {"run_id": run}).text)
    assert f"{SCRATCH_UNAVAILABLE}: the host could not prepare {PREPARATION_FAILURES[SCRATCH_UNAVAILABLE]}" in (
        waited.get("receipt") or ""), waited
    assert len(engine.creates) == 1 and len(_rows(tmp_path, c.LEDGER_RECORDED)) <= 1


def test_uncustodied_persistent_handle_keeps_the_mode_through_a_terminal_read(tmp_path, monkeypatch):
    from ouroboros import subagent_runtime
    from ouroboros.subagents import DelegationRoute
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _transport_snapshot

    _persistent_catalog(monkeypatch)
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)

    def persistent_start(registry):
        ctx = registry._ctx
        words = "Run this one in Persistent mode."
        ctx._owner_directives = [{"source": "initial_user", "content": words, "msg_id": "original-words"}]
        return json.loads(subagent_runtime.exact_start(ctx, "Summarize the layout.", {
            "snapshot": _transport_snapshot(DelegationRoute("some-route", "weak-model"), "readonly"),
            "persistent": words,
        }).text)

    registry, engine, run, token, job, decision = _start_under_a_held_decision(tmp_path, monkeypatch, start=persistent_start)
    decision.__exit__()
    expected = c.invocation_record(tmp_path, token)["persistent"]
    assert (expected["origin"], expected["basis"]["source"]) == ("owner_words", "initial_user")
    assert c._CUSTODY[run].request_event["persistent"] == expected
    assert not c._CUSTODY[run].request_event.get("request"), "the memo needs no original prompt or request body"
    # Only the job name binds. The run's process-local handle must still deliver its own compact evidence.
    _stale_read(engine, job)
    _sweep(tmp_path, engine)
    waited = json.loads(registry.execute_result("delegate_wait", {"run_id": run}).text)
    assert waited["persistent"] == {**expected, "receipt": "missing", "observed": None, "observed_source": None}
    assert {row["run_id"] for row in _rows(tmp_path, c.STARTED, token)} == {job} and len(engine.creates) == 1


@pytest.mark.parametrize("handle_first", [False, True])
def test_a_wait_beside_a_running_process_local_handle_still_delivers_a_ready_durable_terminal(tmp_path, monkeypatch,
                                                                                              handle_first):
    """A wait selecting this process's handle (its invocation pending, its run still running) beside a durable run
    whose terminal the body recorded answers with that terminal in either order, as a wait on it alone would: its
    whole answer, settled once, the handle not even read. Beside a quiet durable run, the handle is the run read.
    The handle is neither published nor charged, and nothing is sent again."""
    registry, engine, run, token, job, decision = _start_under_a_held_decision(tmp_path, monkeypatch)
    decision.__exit__()
    engine.commands[job]["state"] = "running"
    done, quiet = _start(registry)["run_id"], _start(registry)["run_id"]
    done_job = next(name for name, row in engine.commands.items() if row["run"] == done)
    engine.commands[done_job]["state"] = "succeeded"
    assert body.observe_run(tmp_path, current.run(tmp_path, done), engine._detail(done_job))  # as the body records it

    def wait(other):
        engine.paths[:] = []
        selection = [run, other] if handle_first else [other, run]
        return json.loads(registry.execute_result("delegate_wait", {"runs": selection}).text)
    waited = wait(done)
    assert (waited.get("run_id"), (waited.get("sleep") or {}).get("woke_by")) == (done, f"run:{done}"), waited
    assert "the complete answer" in json.dumps(waited) and current.run(tmp_path, done).settled
    assert ("GET", f"/v2/runs/{run}") not in engine.paths
    read = wait(quiet)
    woke = "woke_by" in (read.get("sleep") or {})
    assert (read.get("run_id"), read.get("state"), woke) == (run, "running", False), read
    assert ("GET", f"/v2/runs/{run}") in engine.paths and ("GET", f"/v2/runs/{quiet}") not in engine.paths
    assert [row["run_id"] for row in _rows(tmp_path, c.LEDGER_RECORDED)] == [done] and len(engine.creates) == 3
    assert _rows(tmp_path, c.STARTED, token) == [] and c.invocation_record(tmp_path, token)["state"] == "pending"


@pytest.mark.parametrize("binding", ["unreadable", "missing", "no_invocation"])
def test_process_local_money_waits_wherever_its_invocation_could_still_be_bound(tmp_path, monkeypatch, binding):
    """A run known only to this process: when its invocation's binding cannot be read or has no record, the
    money waits (unknown, never guessed and never a second row); a legacy run with no invocation at all,
    which no read can bind, records under its own name as before."""
    from ouroboros.tools import delegate

    entry = delegate._RunCustody(run_id="run-x", task_id="t-a", route_id="r", model="m", project_id="p",
                                 project_owned=False, root_task_id="t-a", ledger_root=str(tmp_path),
                                 invocation_id="" if binding == "no_invocation" else "inv-x")
    c.record_started(tmp_path, entry, publish=False)
    if binding == "unreadable":
        def unreadable(*_args, **_kwargs):
            raise OSError("the custody store did not answer")
        monkeypatch.setattr(c, "invocation_record", unreadable)
    detail = {"summary": {"runId": "run-x", "state": "succeeded", "spendUsd": 0.25, "spendEstimated": False,
                          "effectiveAccess": "readonly"}, "lastSeq": 2, "pendingInteractions": []}
    money = body.record_terminal_money(tmp_path, entry, detail)
    if binding == "no_invocation":
        assert money["ledger_recorded"] is True, money
        assert [row["run_id"] for row in _rows(tmp_path, c.LEDGER_RECORDED)] == ["run-x"]
    else:
        assert money == {"settled": False, "ledger_recorded": False, "retried": False,
                         "deferred": "custody_publication_unconfirmed"}
        assert _rows(tmp_path, c.LEDGER_RECORDED) == [] and c._CUSTODY["run-x"] is entry and not entry.settled


@pytest.mark.parametrize("fault", ["foreign_store", "custody_reread"])
def test_retry_keeps_its_recorded_claim_acceptance_when_later_proof_is_unavailable(tmp_path, monkeypatch, fault):
    from ouroboros import delegate_engine_claims as claims, execution_domain
    from ouroboros.delegate_invocation import RECEIPT
    from ouroboros.delegate_resume import UNREADABLE
    from tests.test_delegate_engine_claims import ClaimEngine, _tool

    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    token = _start(registry)["pending_invocation_id"]
    initial = c.invocation_record(tmp_path, token)
    engine.settle_result = (200, {"status": "accepted_unretained", "acceptedAs": {"kind": "job", "id": "job-original"}})
    _sweep(tmp_path, engine, live={initial["task_id"]})
    recorded = c.invocation_record(tmp_path, token)
    assert recorded[RECEIPT]["accepted_as"]["id"] == "job-original" and recorded["state"] == "pending"
    settles = list(engine.settle_requests)
    other = None
    if fault == "foreign_store":
        foreign = tmp_path / "foreign"
        foreign.mkdir()
        other = ClaimEngine(foreign, store="store-other")
        monkeypatch.setattr(execution_domain, "start_engine", lambda *_a, **_kw: ({}, other.gateway()))
        reason = "engine_claim_store_mismatch"
    else:
        def failed_reread(*_a, **_kw):
            raise OSError("the claim reread failed after validation")

        monkeypatch.setattr(claims, "_read", failed_reread)
        reason = UNREADABLE

    answer = _start(registry, retry_of=token)
    assert (answer["reason"], answer["pending_invocation_id"]) == (reason, token)
    assert answer["claim_resolution"] == claims.resolution(recorded[RECEIPT])
    assert answer["lookup"]["claim_resolution"] == answer["claim_resolution"]
    assert c.invocation_record(tmp_path, token) == recorded
    assert not _held(tmp_path, token) and len(engine.creates) == 1 and engine.settle_requests == settles
    if other is not None:
        assert not other.creates and not other.settle_requests and not other.lookups


@pytest.mark.parametrize("consumer", ["retry", "sweep"])
@pytest.mark.parametrize("fault", ["decision_lock", "started_publication"])
def test_a_recovery_that_cannot_publish_binds_nothing_and_sends_nothing(tmp_path, monkeypatch, consumer, fault):
    """The read finds accepted work, but either the decision lock or STARTED publication fails. Neither consumer
    claims durable custody or sends again; the pending token survives, and a later read binds it once."""
    from contextlib import nullcontext

    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    _short_lock_wait(monkeypatch)
    with monkeypatch.context() as patch, (_DecisionHeld(tmp_path, "t-family") if fault == "decision_lock" else nullcontext()):
        if fault == "started_publication":
            emit = c.emit
            patch.setattr(c, "emit", lambda root, kind, row: False if kind == c.STARTED else emit(root, kind, row))
        if consumer == "retry":
            result = _start(registry, retry_of=token)
            assert result["reason"] == "accepted_start_unbound" and result["pending_invocation_id"] == token, result
            assert result.get("custody_durable") is not True
            outcome = result["lookup"]
        else:
            outcome, = _sweep(tmp_path, engine)  # its owner ended: an orphan read
    assert (outcome["action"], outcome["reason"], outcome["lookup"]) == (
        "invocation_retained", "accepted_start_unbound", "found"), outcome
    assert _rows(tmp_path, c.STARTED, token) == [] and len(engine.creates) == 1, "no row and no replay"
    assert c.invocation_record(tmp_path, token)["state"] == "pending" and _held(tmp_path, token) == []
    assert _rows(tmp_path, c.LEDGER_RECORDED) == []
    outcome, = _sweep(tmp_path, engine)
    assert outcome["run_id"] == engine.commands["job-1"]["run"] and len(_rows(tmp_path, c.STARTED, token)) == 1


def test_an_orphan_replay_adopts_the_job_bound_while_its_post_waited(tmp_path, monkeypatch):
    """The sweep's liveness snapshot predates an owner's return. A supported legacy replay waits for its
    handle while that owner reads and binds the job; the replay's run id cannot create a second money row."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    token = "legacy-orphan-replay"
    request = {"prompt": "Summarize the layout.", "access": "readonly", "mode": "ask",
               "primaryHarness": "some-route", "maxSeconds": 120}
    assert c.record_start_requested(tmp_path, task_id="t-family", invocation_id=token, idempotency_key=token,
                                    request=request, project_id="", project_owned=False, route="some-route",
                                    store_identity_unproven=False, daemon_store_id=engine.store)
    job = engine.accept(token, request, run=False)

    def returned_owner_reads(job_id):
        payload = _start(registry, retry_of=token)
        assert payload["status"] == "started" and payload["run_id"] == job_id, payload
        engine.bind_run(job_id, state="succeeded")
    engine.on_accept = returned_owner_reads
    outcome, = _sweep(tmp_path, engine, observe=None)  # legacy creating recovery, no preliminary read
    assert outcome["run_id"] == job and outcome["settled"] is True, outcome
    _sweep(tmp_path, engine)
    assert [held.run_id for held in _held(tmp_path, token)] == [job]
    assert [row["run_id"] for row in _rows(tmp_path, c.STARTED, token)] == [job]
    assert [row["run_id"] for row in _rows(tmp_path, c.LEDGER_RECORDED)] == [job]
    assert len(_rows(tmp_path, c.SETTLED, run_id=job)) == 1 and current.run(tmp_path, "run-1") is None
    assert len(engine.creates) == 1 and len(engine.lookups) == 1


def test_an_attach_only_caller_reads_and_settles_accepted_work_with_no_create_ever(tmp_path, monkeypatch):
    """``observe_pending`` without ``replay_pending``: an explicit attach-only recovery caller reads, binds and
    settles the exact found work; a miss is retained, and no create is attempted on any row."""
    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    engine.commands["job-1"]["state"] = "succeeded"
    engine.lose = 1
    missed = _start(registry)["pending_invocation_id"]  # a second lost start the engine forgets entirely
    engine.commands = {job: row for job, row in engine.commands.items() if row["key"] != missed}

    def attach_only():
        gateway = engine.gateway()
        gateway.start_run = lambda *_a, **_k: pytest.fail("an attach-only reader attempted a create")
        return gateway
    outcomes = c.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=attach_only, observe_pending=lambda: True)
    by_invocation = {row.get("invocation_id") or row.get("run_id"): row for row in outcomes}
    settled = next(row for row in outcomes if row.get("action") == "settle_attempted")
    assert settled["settled"] is True and current.run(tmp_path, settled["run_id"]).invocation_id == token
    assert (by_invocation[missed]["reason"], by_invocation[missed]["lookup"]) == ("replay_not_admitted", "not_found")
    assert len(engine.creates) == 2 and len(_rows(tmp_path, c.LEDGER_RECORDED)) == 1


def test_the_creating_replay_alone_reads_nothing(tmp_path, monkeypatch):
    """``replay_pending`` without ``observe_pending`` keeps the legacy creating replay exactly as before:
    no lookup is sent, and the unproven store still refuses the replay."""
    registry, engine, token = _lost_start(tmp_path, monkeypatch)
    outcome, = c.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=engine.gateway, replay_pending=lambda: True)
    assert (outcome["action"], outcome["reason"]) == ("invocation_retained", "invocation_store_unproven"), outcome
    assert engine.lookups == [] and len(engine.creates) == 1 and _rows(tmp_path, c.STARTED, token) == []


@pytest.mark.parametrize("stop_during_lookup", [False, True])
def test_a_creating_replay_rechecks_stop_after_lookup(tmp_path, monkeypatch, stop_during_lookup):
    engine = Engine(tmp_path)
    token = "legacy-missed-start"
    assert c.record_start_requested(tmp_path, run_id="", task_id="gone-owner", invocation_id=token,
                                    idempotency_key=token, request={"prompt": "work", "primaryHarness": "some-route"},
                                    route="some-route", project_id="", project_owned=False,
                                    daemon_store_id=engine.store)  # receipt-bound replay; this test varies Stop
    stopped = False
    lookup = engine._lookup

    def read_then_stop(request, key, path):
        nonlocal stopped
        answer = lookup(request, key, path)
        stopped = stop_during_lookup
        return answer

    monkeypatch.setattr(engine, "_lookup", read_then_stop)
    outcome, = _sweep(tmp_path, engine, observe=lambda: not stopped, replay=lambda: not stopped)
    assert len(engine.lookups) == 1
    if stop_during_lookup:
        assert outcome["reason"] == "replay_not_admitted" and engine.creates == []
        assert c.invocation_record(tmp_path, token)["state"] == "pending" and not _held(tmp_path, token)
    else:
        assert outcome["action"] == "left_live" and len(engine.creates) == 1
        assert len(_held(tmp_path, token)) == 1


def test_a_stop_arriving_mid_pass_admits_no_new_lookup(tmp_path, monkeypatch):
    """One not-stopping predicate, re-asked before each row: the first row is read, the second meets the stop
    and is neither read nor replayed. Every call is pinned: one more ask would exhaust the script."""
    registry, engine, first = _lost_start(tmp_path, monkeypatch)
    engine.lose = 1
    second = _start(registry)["pending_invocation_id"]
    answers = iter([True, True, False])  # the gate, the first row, the stop before the second row
    outcomes = _sweep(tmp_path, engine, observe=lambda: next(answers), replay=lambda: False)
    assert len(engine.lookups) == 1 and len(engine.creates) == 2
    retained, = [row for row in outcomes if row.get("reason") == "replay_not_admitted"]
    read = {first, second} - {retained["invocation_id"]}
    assert len(read) == 1 and len(_rows(tmp_path, c.STARTED, read.pop())) == 1
    assert "lookup" not in retained or retained["lookup"] == "not_read"


@pytest.mark.parametrize("stale", ["job_only", "job_and_run"])
def test_a_read_listed_before_the_starts_receipt_adopts_its_run(tmp_path, monkeypatch, stale):
    """The same race, start first: a sweep listed the start as pending before its receipt landed, then read
    the engine (the command still runless, or already named). It adopts the bound run and writes nothing."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    engine.queue_runs = True
    listed = {}

    def list_then_bind(job):
        listed["rows"] = c.pending_invocations(tmp_path)
        engine.bind_run(job)
    engine.on_accept = list_then_bind
    payload = _start(registry)
    (job, command), = engine.commands.items()
    token, row = payload["invocation_id"], listed["rows"][0]
    assert payload["run_id"] == command["run"] and row["invocation_id"] == token
    if stale == "job_only":
        engine.answer = (200, {"status": "found", "storeId": "store-a",
                               "handle": {"jobId": job, "runId": None, "state": "queued"}})
    outcome = reconcile._observe_pending_invocation(tmp_path, engine.gateway(), row)
    assert (outcome["action"], outcome["run_id"]) == ("accepted_start_adopted", command["run"]), outcome
    assert [held.run_id for held in _held(tmp_path, token)] == [command["run"]]
    assert len(_rows(tmp_path, c.STARTED, token)) == 1, "the adopting reader writes no row of its own"
    assert len(engine.creates) == 1


@pytest.mark.parametrize("drift", ["root_moved", "snapshot_gone", "workspace_inactive"])
def test_accepted_mutating_work_is_bound_whatever_the_present_target_or_snapshot(tmp_path, monkeypatch, drift):
    """A target, snapshot or write-authority check governs only a new POST: the run the engine already accepted
    is live in its recorded snapshot either way, so its retry binds it (custody, never a second writer) and the
    recorded C1 binding rides the row verbatim; the same drift with nothing accepted still refuses typed."""
    from ouroboros.tools import delegate
    from tests._delegated_transport_shared import _delegating_ctx

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    engine = Engine(tmp_path)
    monkeypatch.setattr(cx, "ClaudexorGateway", lambda *_a, **_k: engine.gateway())
    ctx = _delegating_ctx(tmp_path, acting=True)
    target = tmp_path / "moved" if drift == "root_moved" else ctx.workspace_root
    request = {"prompt": "edit the docs", "access": "workspace_write", "mode": "agent",
               "scope": {"kind": "project", "root": str(target)},
               "execution": {"isolation": "live", "delegated": True}, "primaryHarness": "some-route"}
    for token in ("inv-accepted", "inv-unsent"):
        assert c.record_start_requested(
            tmp_path, run_id="", task_id=ctx.task_id, idempotency_key=token, invocation_id=token, request=request,
            project_id="p", project_owned=False, route="some-route", snapshot_id="snap-gone",
            execution_root=str(tmp_path / "exec"), baseline_sha="b" * 40, target_root=str(target),
            authority_source="acting_constraint", handshake_store_id="store-a", store_identity_unproven=True)
    job = engine.accept("inv-accepted", request)
    if drift == "workspace_inactive":
        ctx.workspace_mode = ""
    bound = json.loads(delegate._delegate_start(ctx, "", retry_of="inv-accepted").text)
    assert (bound["status"], bound["run_id"]) == ("started", engine.commands[job]["run"]), bound
    held, = _held(tmp_path, "inv-accepted")
    assert (held.snapshot_id, held.baseline_sha, held.execution_root, held.target_root, held.access) == (
        "snap-gone", "b" * 40, str(tmp_path / "exec"), str(target), "workspace_write")
    refused = json.loads(delegate._delegate_start(ctx, "", retry_of="inv-unsent").text)
    assert refused["reason"] == {"root_moved": "retry_root_divergence", "snapshot_gone": "execution_snapshot_missing",
                                 "workspace_inactive": "workspace_not_active"}[drift], refused
    assert engine.creates == [] and c.invocation_record(tmp_path, "inv-unsent")["state"] == "pending"


def test_a_binding_found_in_another_store_than_the_handshake_names_its_accepting_store(tmp_path, monkeypatch):
    """The store changed after the proving handshake, before the POST landed: the handshake is no admission
    proof, the exact positive binding is, so the run is bound to the store whose answer named it."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    engine.lose, engine.replace_at_post = 1, "store-b"
    token = _start(registry)["pending_invocation_id"]
    assert c.invocation_record(tmp_path, token)["handshake_store_id"] == "store-a"
    payload = _start(registry, retry_of=token)
    assert payload["status"] == "started", payload
    held, = _held(tmp_path, token)
    assert held.daemon_store_id == "store-b" and len(engine.creates) == 1


def test_a_known_admitting_store_refuses_an_answer_from_another_store(tmp_path, monkeypatch):
    registry, engine = _delegating(tmp_path, monkeypatch, store="store-b")
    request = {"prompt": "continue the stopped run", "mode": "ask", "access": "readonly"}
    assert c.record_start_requested(tmp_path, run_id="", task_id="t-gone", invocation_id="inv-known", idempotency_key="k",
                                    request=request, route="some-route", project_id="", project_owned=False,
                                    daemon_store_id="store-a", store_identity_unproven=False)
    engine.accept("inv-known", request, state="succeeded")  # the same key and body, held by store-b
    outcome, = _sweep(tmp_path, engine)
    assert (outcome["action"], outcome["reason"], outcome["lookup"]) == (
        "invocation_retained", "accepted_start_store_mismatch", "store_mismatch"), outcome
    assert _held(tmp_path, "inv-known") == [] and engine.creates == [], "neither adopted nor re-sent"
    assert c.invocation_record(tmp_path, "inv-known")["state"] == "pending"


PREDECESSOR_NOT_RETAINED = (410, {"code": "continuation_predecessor_not_retained", "retryable": False,
                                  "message": "the run this start continues is no longer retained",
                                  "context": {"continueFrom": "run-predecessor"}})  # the engine's exact 410
REFUSED = {"request_conflict", "project_not_registered", "continuation_predecessor_not_retained"}


@pytest.mark.parametrize("case", ["other_store_partition", "request_conflict", "transport_fault", "no_store_identity",
                                  "malformed", "old_route_bare_404", "catalog_without_lookup", "project_not_registered",
                                  "store_identity_unavailable", "recovery_unavailable", "run_id_missing",
                                  "run_id_not_a_name", "state_unknown", "state_missing", "turn_only_for_a_run",
                                  "continuation_predecessor_not_retained"])
def test_every_answer_short_of_a_binding_keeps_the_start_pending_unknown_and_unsent(tmp_path, monkeypatch, case):
    registry, engine, token = _lost_start(tmp_path, monkeypatch, lookup=case != "catalog_without_lookup")
    if case == "other_store_partition":
        engine.store = "store-b"  # the same key lives only in store-a's partition: a scoped miss, never non-dispatch
    elif case == "request_conflict":
        engine.commands["job-1"]["body"] = {**engine.creates[0][2], "prompt": "another request under this key"}
    else:
        engine.answer = {"transport_fault": (503, {"code": "daemon_busy", "message": "busy"}),
                         "no_store_identity": (200, {"status": "found", "handle": {
                             "jobId": "job-1", "runId": "run-1", "state": "running"}}),
                         "malformed": (200, {"status": "found", "storeId": "store-a", "handle": {"runId": "run-1"}}),
                         "old_route_bare_404": (404, None),
                         "project_not_registered": (404, {"code": "project_not_registered", "retryable": False,
                                                          "message": "the run's project root is not registered"}),
                         "store_identity_unavailable": (503, {"code": "store_identity_unavailable", "retryable": True,
                                                              "message": "no store identity"}),
                         "recovery_unavailable": (501, {"code": "thread_recovery_unavailable",
                                                        "message": "no durable thread-turn reads"}),
                         # The strict union's required fields: a missing runId is no explicit null, a state outside
                         # ControlRunState is no command state; neither may bind the job id as an accepted run.
                         "run_id_missing": (200, {"status": "found", "storeId": "store-a", "handle": {
                             "jobId": "job-1", "state": "queued", "runDir": None, "taskId": None}}),
                         "run_id_not_a_name": (200, {"status": "found", "storeId": "store-a", "handle": {
                             "jobId": "job-1", "runId": 7, "state": "running", "runDir": None, "taskId": None}}),
                         "state_unknown": (200, {"status": "found", "storeId": "store-a", "handle": {
                             "jobId": "job-1", "runId": None, "state": "accepted", "runDir": None, "taskId": None}}),
                         "state_missing": (200, {"status": "found", "storeId": "store-a", "handle": {
                             "jobId": "job-1", "runId": None, "runDir": None, "taskId": None}}),
                         "turn_only_for_a_run": (200, {"status": "turn_only", "storeId": "store-a", "threadId": "th-1",
                                                       "turnId": "tn-1", "runId": "run-1", "enqueueError": None}),
                         "continuation_predecessor_not_retained": PREDECESSOR_NOT_RETAINED,
                         }.get(case)
    expected = {"other_store_partition": "not_found", "request_conflict": "refused", "transport_fault": "unavailable",
                "no_store_identity": "unavailable", "malformed": "unavailable", "old_route_bare_404": "unsupported",
                "catalog_without_lookup": "unsupported", "project_not_registered": "refused",
                "store_identity_unavailable": "unavailable", "recovery_unavailable": "unsupported",
                "continuation_predecessor_not_retained": "refused"}.get(case, "unavailable")
    kept = "accepted_start_refused" if case in REFUSED else "invocation_store_unproven"  # a refusal: no replay at all
    outcome, = _sweep(tmp_path, engine)
    assert (outcome["action"], outcome["reason"], outcome["lookup"]) == ("invocation_retained", kept, expected), outcome
    refused = _start(registry, retry_of=token)
    assert refused["reason"] == kept, refused
    assert len(engine.creates) == 1, "a miss never licenses a POST"
    assert len(engine.lookups) == (0 if case == "catalog_without_lookup" else 2)
    assert _held(tmp_path, token) == [] and not any(row.get("definite") for row in _rows(tmp_path, c.START_FAILED, token))
    assert c.invocation_record(tmp_path, token)["state"] == "pending"


@pytest.mark.parametrize("gap", [SCRATCH_UNAVAILABLE, ""])
@pytest.mark.parametrize("refusal", ["store", "route"])
def test_a_retry_refused_before_its_replay_repeats_the_gap_its_pending_start_recorded(tmp_path, monkeypatch, refusal, gap):
    """A refused retry leaves the original start pending and its outcome unknown, so it repeats the bare code of the
    preparation that failed for that start, as its request record kept it (none when none failed): refused by the
    store rule, which no read proved, or by the route check, which runs before it. Nothing is sent either way."""
    from ouroboros import subagents
    from ouroboros.tools import delegate

    with monkeypatch.context() as first:  # the first start records what a failed scratch leaves beside its request
        if gap:
            first.setattr(delegate, "recorded_beside", lambda _row: {"service_gap": gap})
        registry, engine, token = _lost_start(tmp_path, monkeypatch)
    assert c.invocation_record(tmp_path, token).get("service_gap", "") == gap
    engine.answer = (503, {"code": "daemon_busy", "message": "busy"})  # no read binds it or proves its store
    if refusal == "route":
        monkeypatch.setattr(subagents, "route_health", lambda *_a, **_k: ("route_disabled", ""))
    refused = _start(registry, retry_of=token)
    assert (refused["reason"] == "invocation_store_unproven") is (refusal == "store"), refused
    assert refused["pending_invocation_id"] == token and refused["retry_hint"], refused
    assert refused.get("service_gap", "") == gap and "definitely_unrun" not in refused, refused
    assert len(engine.creates) == 1, "a refusal sends nothing"
    assert c.invocation_record(tmp_path, token)["state"] == "pending"


@pytest.mark.parametrize("answer", ["not_found", "continuation_predecessor_not_retained", "request_conflict"])
def test_a_typed_read_refusal_never_falls_through_to_a_replay_its_proven_store_would_allow(tmp_path, monkeypatch, answer):
    """An orphaned continuation start whose admitting store is proven (it names the store its predecessor ran in,
    the store serving now), its reply lost. A plain miss there is replayed, the branch's unchanged rule (control).
    A typed refusal to read it, the engine's 410 for a predecessor no longer retained or a key conflict, sends
    nothing: the same body's create would be refused alike and recorded a definite failure, retiring a start
    the engine may have accepted. It stays pending and unknown."""
    registry, engine = _delegating(tmp_path, monkeypatch)
    request = {"prompt": "continue the stopped run", "mode": "ask", "access": "readonly", "continueFrom": "run-predecessor"}
    assert c.record_start_requested(tmp_path, run_id="", task_id="t-gone", invocation_id="inv-cont", idempotency_key="k",
                                    request=request, route="some-route", project_id="", project_owned=False,
                                    daemon_store_id="store-a", store_identity_unproven=False)
    if answer != "not_found":
        engine.answer = PREDECESSOR_NOT_RETAINED if answer != "request_conflict" else (
            409, {"code": "idempotency_conflict", "message": "the key holds another request", "retryable": False})
        engine.create_refusal = engine.answer  # what the engine's create would answer the same body
    outcome, = _sweep(tmp_path, engine)
    if answer == "not_found":
        assert len(engine.creates) == 1 and len(engine.lookups) == 1, ("the proven store replays a plain miss", outcome)
        return
    assert engine.creates == [] and _rows(tmp_path, c.START_FAILED, "inv-cont") == [], ("no POST, no definite failure",
                                                                                          outcome)
    assert (outcome["action"], outcome["reason"], outcome["lookup"]) == (
        "invocation_retained", "accepted_start_refused", "refused"), outcome
    assert outcome["lookup_detail"].startswith(engine.answer[1]["code"]), outcome
    assert c.invocation_record(tmp_path, "inv-cont")["state"] == "pending"


def test_an_explicit_retry_whose_read_is_refused_sends_nothing_where_its_store_permits_replay(tmp_path, monkeypatch):
    """The explicit retry, in a branch whose store rule permits replay (an engine naming no store identity:
    legacy single-store), reads its start, meets the engine's 410 and refuses typed: no POST, no definite
    failure, the invocation pending and unknown."""
    registry, engine, token = _lost_start(tmp_path, monkeypatch, store="")
    engine.answer = engine.create_refusal = PREDECESSOR_NOT_RETAINED
    refused = _start(registry, retry_of=token)
    assert len(engine.creates) == 1 and len(engine.lookups) == 1, ("only the lost original POST was ever sent", refused)
    assert (refused["reason"], refused["pending_invocation_id"], refused["lookup"]["lookup"]) == (
        "accepted_start_refused", token, "refused"), refused
    assert not any(row.get("definite") for row in _rows(tmp_path, c.START_FAILED, token))
    assert c.invocation_record(tmp_path, token)["state"] == "pending"


def _thread_start(tmp_path, engine, *, invocation_id="inv-turn", run=None, job=False):
    """A recorded thread-turn start whose command the engine no longer retains (or still does)."""
    request = {"prompt": "next turn", "mode": "ask", "access": "readonly", "_use_thread": True, "_thread_id": "th-1",
               "scope": {"kind": "project", "root": str(tmp_path)}, "execution": {"isolation": "envelope"}}
    assert c.record_start_requested(tmp_path, run_id="", task_id="t-gone", invocation_id=invocation_id,
                                    idempotency_key="k-turn", request=request, route="some-route", project_id="",
                                    project_owned=False, handshake_store_id="store-a", store_identity_unproven=True)
    command = engine.accept("unused-key", {}, state="succeeded") if job or run else None
    if run:  # the turn's run outlived its pruned command
        engine.commands[command]["key"] = None
    engine.turns[("store-a", "th-1", invocation_id)] = {
        "turn": "tn-1", "job": command if job else None, "run": engine.commands[command]["run"] if run else None,
        "error": None if run or job else ENQUEUE_ERROR}
    return request


def test_a_runless_retained_turn_stays_named_unknown_and_is_never_enqueued(tmp_path, monkeypatch):
    registry, engine = _delegating(tmp_path, monkeypatch)
    _thread_start(tmp_path, engine)
    outcome, = _sweep(tmp_path, engine)
    assert (outcome["action"], outcome["reason"], outcome["thread_id"], outcome["turn_id"]) == (
        "invocation_retained", "accepted_turn_without_run", "th-1", "tn-1"), outcome
    assert outcome["enqueue_error"] == ENQUEUE_ERROR, "the turn's recorded refusal, kept whole"
    (kind, key, sent), = engine.lookups
    assert (kind, key) == ("th-1", "inv-turn")
    assert "scope" not in sent and "_thread_id" not in sent and sent["execution"] == {"isolation": "envelope"}, (
        "the turn lookup carries the append's own projected body")
    assert engine.creates == [] and _held(tmp_path, "inv-turn") == []
    assert _rows(tmp_path, c.START_FAILED, "inv-turn") == [], "no fabricated failure, job or zero run"
    assert c.invocation_record(tmp_path, "inv-turn")["state"] == "pending"


@pytest.mark.parametrize("retained", ["run", "command"])
def test_a_retained_turn_binds_its_exact_run(tmp_path, monkeypatch, retained):
    registry, engine = _delegating(tmp_path, monkeypatch)
    _thread_start(tmp_path, engine, run=retained == "run", job=retained == "command")
    run = next(iter(engine.commands.values()))["run"]
    outcome, = _sweep(tmp_path, engine)
    assert (outcome["run_id"], outcome["settled"]) == (run, True), outcome
    started, = _rows(tmp_path, c.STARTED, "inv-turn")
    assert started["accepted_start_lookup"] == ("turn_only" if retained == "run" else "found")
    assert engine.creates == []


def test_a_nannys_receipt_over_a_bound_turn_whose_read_names_no_state_claims_no_liveness(tmp_path, monkeypatch):
    """A retained turn's run is accepted work, bound by its run id, but the engine's read names no state for it. The
    start keeps its shape (started on that run, nothing sent again), and the nanny's first receipt over it states the
    acceptance and the id to supervise it by and that delegate_wait reads its state, never that the run is live."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime

    registry, engine = _delegating(tmp_path, monkeypatch)
    request = {"prompt": "next turn", "mode": "ask", "access": "readonly", "_use_thread": True, "_thread_id": "th-1",
               "scope": {"kind": "project", "root": str(tmp_path)}, "execution": {"isolation": "envelope"}}
    assert c.record_start_requested(tmp_path, run_id="", task_id="t-family", invocation_id="inv-turn",
                                    idempotency_key="k-turn", request=request, route="some-route", project_id="",
                                    project_owned=False, handshake_store_id="store-a", store_identity_unproven=True)
    command = engine.accept("unused-key", {}, state="succeeded")
    engine.commands[command]["key"] = None  # the turn's run outlived its pruned command
    run = engine.commands[command]["run"]
    engine.turns[("store-a", "th-1", "inv-turn")] = {"turn": "tn-1", "job": None, "run": run, "error": None}
    retried = registry.execute_result("delegate_start", {"retry_of": "inv-turn"})
    payload = json.loads(retried.text)
    assert (payload["status"], payload["run_id"], payload["lookup"]["lookup"]) == ("started", run, "turn_only"), payload
    assert "state" not in payload["lookup"] and payload["recovered_without_start"] is True
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda *_a: retried)
    wake = subagent_bootstrap._pre_start_leaf(SimpleNamespace(task_id="t-nanny"), {"configured_subagent": {}},
                                              {"canonical_work_order": "next turn"})
    assert json.loads(wake)["status"] == "configured_session_started"
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)),
                                              messages, wake)
    guidance = messages[0]["content"]
    assert "LIVE" not in guidance and "already ended" not in guidance, guidance
    assert ("The engine accepted this start of the exact configured leaf; the receipt carries the id to supervise it "
            "by, and delegate_wait reads its state.") in guidance, guidance
    assert engine.creates == [] and c.invocation_record(tmp_path, "inv-turn")["state"] == "started"


def test_lost_response_then_pause_then_lookup_settles_under_pause_and_resume_returns_the_full_result(
        tmp_path, monkeypatch):
    """The NX shape: an ended member's start was accepted, its reply lost; the owner's Pause holds the tree
    UNKNOWN. The admitted sweep reads and settles that run while the Pause stands; the authorized Resume then
    proceeds with the complete retained output, and nothing was sent again."""
    from ouroboros.gateways import claudexor as gw
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _fence, _kept, _park_root, _tail_tree, _tick

    request = {"prompt": "continue the review", "mode": "ask", "access": "readonly", "continueFrom": "run-earlier",
               "scope": {"kind": "project", "root": str(tmp_path)}, "primaryHarness": "codex", "harnesses": ["codex"]}

    def lost_start(root):
        assert c.record_start_requested(root, run_id="", task_id="child-dead", root_task_id="root-1",
                                        invocation_id="inv-1", idempotency_key="k-1", request=request, route="codex",
                                        project_id="", project_owned=False, continuation_of="run-earlier",
                                        handshake_store_id="store-a", store_identity_unproven=True)
    queue, workers, _stand_in = _tail_tree(tmp_path, monkeypatch, tail=lost_start)
    engine = Engine(tmp_path)
    job = engine.accept("inv-1", request, state="succeeded")
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *_a, **_k: engine.gateway())

    assert request_owner_pause("root-1", request_id="press")["ok"]
    assert _tick(queue) == []
    assert [row["stop_outcome"] for row in _kept(tmp_path)["external_runs"]["runs"]] == ["pending_invocation_unbound"]
    _park_root(tmp_path, monkeypatch, queue, workers)
    refused = queue.resume_budget_paused_task("root-1")
    assert refused["ok"] is False and refused["error"] == "owner_pause_effects_unsettled", refused

    outcome, = c.reconcile_orphaned_runs(tmp_path, set(workers.RUNNING), gateway_factory=engine.gateway,
                                         replay_pending=lambda: True, observe_pending=lambda: True)
    run = engine.commands[job]["run"]
    assert (outcome["run_id"], outcome["action"], outcome["settled"]) == (run, "settle_attempted", True), outcome
    assert _fence(tmp_path)["state"] == "requested", "reading and settling accepted work lifts no Pause"
    _tick(queue)
    assert _fence(tmp_path)["state"] == "paused" and engine.cancels == []
    resumed = queue.resume_budget_paused_task("root-1")
    assert resumed["ok"] is True, resumed
    held = current.run(tmp_path, run)
    assert held.settled and held.terminal_state == "succeeded" and held.cost_usd == 0.25
    assert held.continuation_of == "run-earlier" and held.task_id == "child-dead"
    assert body._read_source(tmp_path, held, held.terminal_source)["primaryOutput"]["text"] == "the complete answer"
    assert engine.creates == [], "no POST at any step: the review is not repeated"


# -- a review seat's own rejoin ---------------------------------------------------------------------------------

def _review_seat(tmp_path, *, operation_id="", generation_end_at="", restore=None, replayable=False):
    """A delegated review seat's pending START: recorded, its POST outcome unknown. ``replayable``: a row
    naming no store, which the store rule lets the seat replay (the earlier single-store behavior)."""
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "t-root", "running", root_task_id="t-root")
    request = {"prompt": "review this", "instructions": "review", "authPreference": "subscription", "mode": "ask",
               "access": "readonly", "scope": {"kind": "project", "root": restore["root"] if restore else "/tmp/fake-repo"},
               "harnesses": ["fake-review"], "primaryHarness": "fake-review", "maxSeconds": 30, "model": "fake-small"}
    assert c.record_start_requested(
        tmp_path, run_id="", task_id="t-b", idempotency_key="k-seat", invocation_id="inv-seat", max_seconds=30,
        request=request, project_id="", project_owned=False, route="fake-review", surface="scope_review",
        slot_id="scope_slot_1", operation_id=operation_id, root_task_id="t-root", source="review_substrate",
        **({"store_identity_unproven": False} if replayable else {"handshake_store_id": "store-a",
                                                                  "store_identity_unproven": True}),
        **({"generation_end_at": generation_end_at} if generation_end_at else {}),
        **({"review_subject_restore": restore} if restore else {}))


def _review_lookup(monkeypatch, gateway_class, *, supported=True, serving_store="store-a"):
    reads = []

    def lookup_run(self, request, *, idempotency_key):
        reads.append((idempotency_key, request))
        return {"status": "found", "storeId": "store-a",
                "handle": {"jobId": "job-seat", "runId": "run-1", "state": "succeeded"}}
    # Lookup's reply identifies the accepting store; the gateway's handshake independently identifies the serving one.
    monkeypatch.setattr(gateway_class, "store_identity", serving_store, raising=False)
    monkeypatch.setattr(gateway_class, "operations", lambda self: LOOKUPS if supported else [], raising=False)
    monkeypatch.setattr(gateway_class, "lookup_run", lookup_run, raising=False)
    return reads


@pytest.mark.parametrize("serving_store", ["store-a", "store-b"])
def test_a_review_seat_rejoins_its_accepted_start_with_no_second_post(tmp_path, monkeypatch, fake_route, serving_store):
    from ouroboros.review_execution import ReviewPollUnavailable
    from tests._review_session_route_shared import _run_session_directly, _terminal_detail

    _review_seat(tmp_path)
    reads = _review_lookup(monkeypatch, fake_route, serving_store=serving_store)
    fake_route.detail = _terminal_detail('{"findings": []}', conformance="passed")
    state = {"pending_invocation_id": "inv-seat"}
    if serving_store != "store-a":
        with pytest.raises(ReviewPollUnavailable) as unavailable:
            _run_session_directly(tmp_path, retry_state=state)
        assert unavailable.value.delegated_run_id == "run-1"
        assert [key for key, _ in reads] == ["inv-seat"] and state["pending_invocation_id"] == "inv-seat"
        assert not any(gateway.run_gets or gateway.start_requests or gateway.cancels for gateway in fake_route.instances)
        assert not _rows(tmp_path, c.SETTLED, run_id="run-1")
        return
    facts = _run_session_directly(tmp_path, retry_state=state)
    assert facts["run_id"] == "run-1" and facts["idempotent_recovery"] is True and '"findings"' in facts["text"]
    assert [key for key, _ in reads] == ["inv-seat"]
    assert [request for gateway in fake_route.instances for request in gateway.start_requests] == []
    started, = _rows(tmp_path, c.STARTED, "inv-seat")
    assert started["accepted_start_lookup"] == "found" and started["source"] == "review_substrate"
    assert c.invocation_record(tmp_path, "inv-seat")["state"] == "started"
    assert "pending_invocation_id" not in state, "the seat's collected result releases its token"


def test_a_review_seat_whose_read_is_refused_sends_nothing_where_its_store_permits_replay(
        tmp_path, monkeypatch, fake_route):
    """The panel's own rejoin, its seat replayable under the store rule: the engine's 410 for the read refuses
    the seat typed, with no second POST and no definite failure, the start kept pending and unknown."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import ReviewRouteUnavailable
    from tests._review_session_route_shared import _run_session_directly

    _review_seat(tmp_path, replayable=True)
    status, problem = PREDECESSOR_NOT_RETAINED

    def refused_read(self, request, *, idempotency_key):
        raise ClaudexorUnavailable(problem["code"], problem["message"], status_code=status)
    monkeypatch.setattr(fake_route, "operations", lambda self: LOOKUPS, raising=False)
    monkeypatch.setattr(fake_route, "lookup_run", refused_read, raising=False)
    try:
        _run_session_directly(tmp_path, retry_state={"pending_invocation_id": "inv-seat"})
        code = ""
    except ReviewRouteUnavailable as exc:
        code = exc.code
    posted = [request for gateway in fake_route.instances for request in gateway.start_requests]
    assert (posted, code) == ([], "accepted_start_refused"), "the seat's read refusal re-sent nothing"
    assert not any(row.get("definite") for row in _rows(tmp_path, c.START_FAILED, "inv-seat"))
    assert c.invocation_record(tmp_path, "inv-seat")["state"] == "pending"


# -- a review's start whose task is over: no panel is left to rejoin it (#5843) -----------------------------------

LEFT = {"prompt": "review this", "mode": "ask", "access": "readonly"}


def _left_start(root, token="left", *, task="t-ended", request=LEFT, source="review_substrate", **extra):
    assert c.record_start_requested(
        root, run_id="", task_id=task, root_task_id=task, invocation_id=token, idempotency_key=token, request=request,
        route="some-route", project_id="", project_owned=False, source=source, surface="plan_review", slot_id="seat",
        operation_id=f"op-{token}", handshake_store_id="store-a", store_identity_unproven=True, **extra)


def _look(root, monkeypatch, engine, *, live=(), admitted=lambda: True):
    from ouroboros.task_results import write_task_result

    write_task_result(root, "t-ended", "completed", result="done")
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    return reconcile.look_up_ended_review_starts(root, lambda task: task in live, admitted)


def test_an_ended_reviews_accepted_start_is_bound_once_and_settled_by_the_sweep(tmp_path, monkeypatch):
    engine = Engine(tmp_path)
    _left_start(tmp_path)
    run = engine.commands[engine.accept("left", LEFT, state="succeeded")]["run"]
    assert _sweep(tmp_path, engine) == [] and engine.lookups == [], "the sweep leaves a review's start to its panel"

    bound, = _look(tmp_path, monkeypatch, engine)
    assert (bound["action"], bound["run_id"]) == ("accepted_start_bound", run)
    assert c.pending_invocations(tmp_path) == [] and not current.run(tmp_path, run).settled
    assert _look(tmp_path, monkeypatch, engine) == []
    outcome, = _sweep(tmp_path, engine)
    held = current.run(tmp_path, run)
    assert outcome["settled"] and held.terminal_state == "succeeded" and held.cost_usd == 0.25 and held.review_owned
    assert len(engine.lookups) == 1 and engine.creates == engine.cancels == []


@pytest.mark.parametrize("request_body, answer, reason", [
    (LEFT, None, "accepted_start_not_found"),
    (LEFT, PREDECESSOR_NOT_RETAINED, "accepted_start_refused"),
    (LEFT, (404, None), "accepted_start_unsupported"),
    ({**LEFT, "_thread_id": "th-1"}, (200, {"status": "turn_only", "storeId": "store-a", "threadId": "th-1",
                                            "turnId": "tn-1", "runId": None, "enqueueError": ENQUEUE_ERROR}),
     "accepted_turn_without_run")], ids=["not_found", "refused", "unsupported", "turn_without_run"])
def test_an_answer_that_leaves_an_ended_reviews_start_unknown_stands_until_another_engine_serves(
        tmp_path, monkeypatch, request_body, answer, reason):
    """No such answer closes the start, whatever its age: it stays pending with what the engine said, read once and not
    asked for again while the same store and engine release serve. Another release or store is asked once more."""
    from ouroboros import observability
    from tests import _delegated_transport_shared as transport

    engine = Engine(tmp_path)
    engine.answer = answer
    _left_start(tmp_path, request=request_body)
    read, bodies = observability.read_blob_ref, []
    monkeypatch.setattr(observability, "read_blob_ref", lambda root, ref, **kw: bodies.append(ref) or read(root, ref, **kw))
    for _pass in range(3):
        assert _look(tmp_path, monkeypatch, engine) == []
    assert len(engine.lookups) == 1 and engine.creates == []
    row, = c.pending_invocations(tmp_path)
    said = row["start_lookup"]
    assert bodies == [row["request_ref"]], "a body can be tens of megabytes: read once, to ask"
    assert (said["store_id"], said["engine_version"], said["reason"]) == ("store-a", transport.CLAUDEXOR_MIN_VERSION, reason)
    assert said["requested_at"] == c.invocation_record(tmp_path, "left")["requested_at"] < said["ts"]
    assert c.invocation_record(tmp_path, "left")["state"] == "pending" and _rows(tmp_path, c.START_FAILED, "left") == []
    chained, = c.pending_invocations(tmp_path, rows=c.custody_rows(tmp_path))
    current.rebuild(tmp_path, replace=True)
    assert c.pending_invocations(tmp_path) == [row] and chained["start_lookup"] == said, "the retained chain says the same"

    monkeypatch.setattr(transport, "CLAUDEXOR_MIN_VERSION", "99.0.0")
    for store, asked in (("store-a", 2), ("store-b", 3), ("store-b", 3)):
        engine.store = store
        if reason == "accepted_turn_without_run":  # the one scripted answer that names its store
            engine.answer = (200, {**answer[1], "storeId": store})
        assert _look(tmp_path, monkeypatch, engine) == [] and len(engine.lookups) == asked


@pytest.mark.parametrize("answer", [
    (503, {"code": "daemon_busy", "message": "busy"}), (200, {"status": "not_found", "storeId": "store-b"})],
    ids=["nobody", "another_store_than_the_one_greeted"])
def test_a_lookup_the_serving_engine_did_not_answer_is_not_remembered(tmp_path, monkeypatch, answer):
    engine = Engine(tmp_path)
    _left_start(tmp_path)
    run = engine.commands[engine.accept("left", LEFT, state="succeeded")]["run"]
    engine.answer = answer
    assert _look(tmp_path, monkeypatch, engine) == [] and "start_lookup" not in c.pending_invocations(tmp_path)[0]
    engine.answer = None
    bound, = _look(tmp_path, monkeypatch, engine)
    assert bound["run_id"] == run


def test_a_review_that_a_continue_of_its_task_may_still_send_is_not_over(tmp_path, monkeypatch):
    """A Continue of an ended task may send its review on, a paused one much later. While it lives, or a review of it runs
    on, nothing is asked, so no early "not found" stands for a start sent after it."""
    from ouroboros.owner_continue import binding_sha
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document
    from tests.test_review_checkout_retirement import _alive_controller

    engine = Engine(tmp_path)
    _left_start(tmp_path)
    binding = {"predecessor_task_id": "t-ended", "successor_task_id": "t-next"}
    write_task_result(tmp_path, "t-ended", "completed", continued_by={
        "successor_task_id": "t-next", "binding": binding, "binding_sha256": binding_sha(binding), "state": "admitted"})
    write_queue_document(tmp_path / "state" / "queue_snapshot.json", {"ts": utc_now_iso(), "pending": [], "running": []})
    write_task_result(tmp_path, "t-next", "running")
    assert _look(tmp_path, monkeypatch, engine, live={"t-next"}) == [] and engine.lookups == []
    failed = {"result_status": "infra_failed", "reason_code": "provider_failure"}  # over, as its copies' proof reads it
    write_task_result(tmp_path, "t-next", "running", **failed, review_operations={
        "op": {"state": "dispatched", "controller": _alive_controller()}})
    assert _look(tmp_path, monkeypatch, engine) == [] and engine.lookups == []
    engine.accept("left", LEFT, state="succeeded")
    write_task_result(tmp_path, "t-next", "running", **failed, review_operations={})
    bound, = _look(tmp_path, monkeypatch, engine)
    assert bound["action"] == "accepted_start_bound"


@pytest.mark.parametrize("lane", ["ended", "reset"])
def test_a_reviews_start_with_a_credit_approval_is_asked_for_at_its_own_store_alone(tmp_path, monkeypatch, lane):
    """Its request carries the owner's approval to spend, so another store never sees it, as its panel never shows it
    there; the start stays unknown to that store, and its own still binds what it accepted."""
    engine = Engine(tmp_path)
    request = {**LEFT, "creditApproval": {"approved": True}}
    _left_start(tmp_path, request=request)
    run = engine.commands[engine.accept("left", request, state="succeeded")]["run"]
    look = {"ended": lambda: _look(tmp_path, monkeypatch, engine),
            "reset": lambda: reconcile.observe_review_pending_starts(tmp_path)}[lane]
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    with monkeypatch.context() as moved:  # greeted, then its descriptor moved: which store reads the request is unproven
        moved.setattr(cx.ClaudexorGateway, "store_identity", property(lambda _gateway: ""))
        look()
        assert engine.lookups == [] and "start_lookup" not in c.pending_invocations(tmp_path)[0]
    engine.store = "store-b"
    look()
    row, = c.pending_invocations(tmp_path)
    assert engine.lookups == engine.creates == []
    if lane == "ended":
        assert (row["start_lookup"]["store_id"], row["start_lookup"]["reason"]) == ("store-b", "accepted_start_store_mismatch")
    engine.store = "store-a"
    bound, = look()
    assert (bound["action"], bound["run_id"]) == ("accepted_start_bound", run) and len(engine.lookups) == 1


def test_only_the_starts_of_ended_reviews_are_asked_for_the_lightest_first(tmp_path, monkeypatch):
    engine = Engine(tmp_path)
    for token, facts in (("living", {"task": "t-living"}), ("ordinary", {"source": "delegated_subagent"})):
        _left_start(tmp_path, token, **facts)
        engine.accept(token, LEFT)
    assert _look(tmp_path, monkeypatch, engine, live={"t-living"}) == [] and engine.lookups == []
    assert {row["invocation_id"] for row in c.pending_invocations(tmp_path)} == {"living", "ordinary"}

    _left_start(tmp_path, "heavy", request={**LEFT, "prompt": "review this " * 500})
    _left_start(tmp_path, "light")
    before = len(engine.paths)
    assert _look(tmp_path, monkeypatch, engine, admitted=lambda: False) == [] and len(engine.paths) == before
    admitted = iter([True, True, True, False])  # the engine, the living task's start, the lightest; then the pass ends
    assert _look(tmp_path, monkeypatch, engine, admitted=lambda: next(admitted)) == []
    assert [key for _route, key, _body in engine.lookups] == ["light"]
    assert _look(tmp_path, monkeypatch, engine) == []
    assert [key for _route, key, _body in engine.lookups] == ["light", "heavy"]


def _claims_engine(root):
    """An engine that keeps start claims and, as the real one, answers a repeated issue with the same claim."""
    from tests.test_delegate_engine_claims import BASE, ClaimEngine

    class Repeating(ClaimEngine):
        def __call__(self, request):
            path, held = request.url.path, self.pending.get(request.headers.get("Idempotency-Key"))
            if held and path.startswith(BASE) and (path == BASE + "/runs" or path.startswith(BASE + "/threads/")):
                self.claim_requests.append(path)
                return httpx.Response(200, json={**held["echo"], "state": "settled" if held["sealed"] else "open",
                                                 "issuedAt": "2026-12-01T00:00:00Z"})
            return super().__call__(request)

    return Repeating(root)


def _on_another_computer(engine):
    """The same engine behind a link that stages a copy of each request on its host."""
    opened = engine.gateway

    def staging():
        gateway = opened()
        gateway.stages_workspace = True
        return gateway

    engine.gateway = staging


@pytest.mark.parametrize("lane", ["ended", "reset"])
@pytest.mark.parametrize("request_body, ending", [
    ({**LEFT, "scope": {"kind": "project", "root": "/a/copy", "ephemeral": True}}, "refused"),
    ({**LEFT, "_thread_id": "th-1"}, "refused"), ({**LEFT, "_thread_id": "th-1"}, "turn_sealed")], ids=["run", "turn", "turn_kept"])
def test_a_start_its_engine_does_not_know_is_sealed_there_and_closes(tmp_path, monkeypatch, lane, request_body, ending):
    """Nobody is left to send it, so the engine is made to decide: it issues the claim the plain create never had, refuses
    it, and that receipt closes the start in every reader. Nothing is created, and the cost stays unknown."""
    engine = _claims_engine(tmp_path)
    if ending == "turn_sealed":
        engine.settle_result = (200, {"status": ending, "turnId": "tn-1", "sealedAt": "2026-12-01T00:00:00Z"})
    _left_start(tmp_path, request=request_body)
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    look = {"ended": lambda: _look(tmp_path, monkeypatch, engine),
            "reset": lambda: reconcile.observe_review_pending_starts(tmp_path)}[lane]
    closed, = look()
    assert (closed["action"], closed["reason"]) == ("invocation_closed", f"engine_claim_{ending}")
    assert [row["body"] for row in engine.pending.values()] == [
        {key: value for key, value in request_body.items() if key != "_thread_id"}] and engine.creates == []
    failed, = _rows(tmp_path, c.START_FAILED, "left")
    record = c.invocation_record(tmp_path, "left")
    assert failed["definite"] is True and failed["engine_claim_receipt"] == record["engine_claim_receipt"]
    assert record["engine_claim_receipt"]["status"] == ending
    assert record["state"] == "failed_definite" and c.pending_invocations(tmp_path) == [] and look() == []
    snapshot = current.task_snapshot(tmp_path, "t-ended", include_closed_cost=True)
    assert snapshot["pending"] == [] and [row[0] for row in snapshot["closed_unpriced"]] == ["left"]
    chain = c.custody_rows(tmp_path)
    assert c.pending_invocations(tmp_path, rows=chain) == [] and c.invocation_record(tmp_path, "left", rows=chain) == record
    current.rebuild(tmp_path, replace=True)
    assert c.invocation_record(tmp_path, "left") == record and len(engine.lookups) == 1


@pytest.mark.parametrize("lane", ["ended", "reset"])
@pytest.mark.parametrize("sender, closes", [("plain", True), ("claimed_dead", True), ("claimed_alive", False)])
def test_a_start_only_reserved_for_a_continuation_is_given_up_without_asking(tmp_path, monkeypatch, lane, sender, closes):
    """Its own record says that no sender ever entered it, which proves more than any engine could: it closes unsent, at
    no cost, and its review can settle the seat as it settles any choice it never sent. A claimed one waits until the
    process that recorded it is dead."""
    from ouroboros import delegate_invocation as inv, review_operation

    controller = {"pid": 1, "started": "then"}
    claimed = {inv.MODE: True, inv.CLAIM_SENDER: controller} if sender != "plain" else {}
    monkeypatch.setattr(review_operation, "controller_state", lambda who: (
        "dead" if who == controller and sender == "claimed_dead" else "alive"))
    engine = _claims_engine(tmp_path)
    _left_start(tmp_path, handoff=inv.HANDOFF_UNSENT, **claimed)
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    outcomes = _look(tmp_path, monkeypatch, engine) if lane == "ended" else reconcile.observe_review_pending_starts(tmp_path)
    assert engine.lookups == engine.claim_requests == engine.creates == []
    record = c.invocation_record(tmp_path, "left")
    if not closes:
        assert record["state"] == "pending" and not any(row["action"] != "invocation_retained" for row in outcomes)
        return
    assert [row["action"] for row in outcomes] == (["invocation_closed_unsent"] if lane == "ended" else [])
    assert record["state"] == "failed_definite" and "engine_claim_receipt" not in record and c.pending_invocations(tmp_path) == []
    assert "closed_unpriced" not in current.task_snapshot(tmp_path, "t-ended", include_closed_cost=True)


@pytest.mark.parametrize("somebody", ["continues_meanwhile", "holds_the_lock"])
def test_a_reservation_somebody_may_still_use_is_neither_given_up_nor_asked_about(tmp_path, monkeypatch, somebody):
    """A Continue that starts while the pass asks about another start of the task may take this one over: the end of the
    review is proven anew for each start, and a lock its sender may hold is not waited for."""
    from ouroboros import delegate_invocation as inv

    engine, live = _claims_engine(tmp_path), set()
    if somebody == "continues_meanwhile":
        _left_start(tmp_path, "plain")
        engine.after_issue = lambda _key: live.add("t-ended")
    _left_start(tmp_path, "reserved", handoff=inv.HANDOFF_UNSENT)
    if somebody == "holds_the_lock":
        lock, waits = c.actor_decision_lock, []
        with monkeypatch.context() as watched, lock(tmp_path, "t-ended"):
            watched.setattr(c, "actor_decision_lock", lambda root, task, *, wait=True: (
                waits.append(wait), lock(root, task, wait=wait))[1])
            assert _look(tmp_path, monkeypatch, engine) == [] and waits == [False]
    else:
        assert _look(tmp_path, monkeypatch, engine, live=live) == []
    assert "reserved" not in [key for _where, key, _body in engine.lookups] and "reserved" not in engine.pending
    record, = (row for row in c.pending_invocations(tmp_path) if row["invocation_id"] == "reserved")
    assert "start_lookup" not in record and inv.start_is_unsent(c.invocation_record(tmp_path, "reserved"))
    live.clear()
    assert "reserved" in [row["invocation_id"] for row in _look(tmp_path, monkeypatch, engine, live=live)]


def test_a_claimed_reservation_entered_while_its_sender_was_judged_is_kept(tmp_path, monkeypatch):
    """A Continue in another process may enter it between the first read and the lock: its first send stands."""
    from ouroboros import delegate_invocation as inv, review_operation
    from ouroboros.delegate_engine_claims import retire_reserved_start

    _left_start(tmp_path, handoff=inv.HANDOFF_UNSENT, **{inv.MODE: True, inv.CLAIM_SENDER: {"pid": 1, "started": "then"}})

    def entered_meanwhile(_sender):
        assert c.emit(tmp_path, c.START_HANDOFF, {
            "invocation_id": "left", "task_id": "t-ended", inv.CLAIM_SENDER: {"pid": 2, "started": "now"}})
        return "dead"

    monkeypatch.setattr(review_operation, "controller_state", entered_meanwhile)
    record, = c.pending_invocations(tmp_path)
    assert retire_reserved_start(tmp_path, record, wait=False) is False
    assert c.invocation_record(tmp_path, "left")["state"] == "pending" and _rows(tmp_path, c.START_UNSENT, "left") == []


def test_a_reserved_start_a_sender_entered_is_decided_by_the_engine(tmp_path, monkeypatch):
    from ouroboros import delegate_invocation as inv

    engine = _claims_engine(tmp_path)
    _left_start(tmp_path, handoff=inv.HANDOFF_UNSENT)
    assert c.emit(tmp_path, c.START_HANDOFF, {"invocation_id": "left", "task_id": "t-ended"})
    closed, = _look(tmp_path, monkeypatch, engine)
    assert closed["reason"] == "engine_claim_refused" and engine.pending["left"]["sealed"]


@pytest.mark.parametrize("arrives", ["pause", "continue"])
def test_what_arrives_while_the_claim_is_issued_still_forbids_the_decision(tmp_path, monkeypatch, arrives):
    """The decision cannot be taken back, so the controls and the end of the review are asked right before it. Issuing
    decided nothing: the next pass is given the same claim."""
    from ouroboros import delegate_engine_claims as claims

    engine, live, held = _claims_engine(tmp_path), set(), []
    _left_start(tmp_path)
    allowed = claims._may_seal
    monkeypatch.setattr(claims, "_may_seal", lambda *args: not held and allowed(*args))
    engine.after_issue = lambda _key: held.append(True) if arrives == "pause" else live.add("t-ended")
    assert _look(tmp_path, monkeypatch, engine, live=live) == []
    assert not engine.pending["left"]["sealed"] and "start_lookup" not in c.pending_invocations(tmp_path)[0]
    held.clear(), live.clear()
    closed, = _look(tmp_path, monkeypatch, engine, live=live)
    assert closed["reason"] == "engine_claim_refused" and len(engine.pending) == 1


def test_work_the_claim_names_after_a_not_found_is_bound(tmp_path, monkeypatch):
    engine = _claims_engine(tmp_path)
    _left_start(tmp_path)
    engine.after_issue = lambda key: engine.pending[key].update(job=engine.accept(key, LEFT, state="succeeded"))
    bound, = _look(tmp_path, monkeypatch, engine)
    assert bound["action"] == "accepted_start_bound" and c.pending_invocations(tmp_path) == []
    assert current.run(tmp_path, bound["run_id"]).invocation_id == "left" and engine.creates == []


@pytest.mark.parametrize("case, reason", [
    ("keeps_no_claims", "accepted_start_not_found"), ("another_store", "accepted_start_not_found"),
    ("another_computer", "accepted_start_not_found"), ("registered_folder", "accepted_start_not_found"),
    ("refuses_the_claim", "engine_claim_issue_refused"), ("forgot_its_run", "accepted_start_unbound"),
    ("paused", ""), ("issue_lost", ""), ("settlement_lost", ""), ("sealed_but_unheard", "")])
def test_a_start_its_engine_cannot_decide_stays_unknown(tmp_path, monkeypatch, case, reason):
    """Only the store it was recorded for, by a settled claim, closes it. The engine's own "no" is kept like any answer; a
    transport fault or a closed Pause is not, and the next pass gets the same claim and its decision."""
    from ouroboros import delegate_engine_claims as claims

    engine = _claims_engine(tmp_path)
    _left_start(tmp_path, request={**LEFT, **{"another_computer": {"_thread_id": "th-1"}, "registered_folder": {
        "scope": {"kind": "project", "root": "/a/folder"}}}.get(case, {})})
    with monkeypatch.context() as fault:
        if case == "keeps_no_claims":
            engine.support = False
        elif case == "another_computer":
            _on_another_computer(engine)
        elif case == "another_store":
            engine.store = "store-b"
        elif case == "paused":
            fault.setattr(claims, "_may_seal", lambda *_args: False)
        elif case == "registered_folder":
            pass  # another project may hold that path by now, so neither answer is about this start for sure
        elif case == "forgot_its_run":
            engine.settle_result = (200, {"status": "accepted_unretained", "acceptedAs": {"kind": "job", "id": "job-1"}})
        elif case in ("settlement_lost", "sealed_but_unheard"):
            engine.settle_result = (503, {})
            if case == "sealed_but_unheard":
                engine.before_settle_reply = lambda _observe: engine.pending["left"].update(sealed=True)
        else:
            answer = (410, "continuation_predecessor_not_retained") if case == "refuses_the_claim" else (503, "daemon_busy")
            issue = claims.wire.issue

            def refused(gateway, *args):
                raise cx.ClaudexorUnavailable(answer[1], "no claim now", status_code=answer[0])

            fault.setattr(claims.wire, "issue", refused if case != "issue_lost" else lambda *args: issue(*args) and refused(*args))
        for _pass in range(2):
            assert _look(tmp_path, monkeypatch, engine) == []
        row, = c.pending_invocations(tmp_path)
        assert (row.get("start_lookup") or {}).get("reason", "") == reason and len(engine.lookups) == (1 if reason else 2)
        assert _rows(tmp_path, c.START_FAILED, "left") == [] and engine.creates == []
        assert any(claim["sealed"] for claim in engine.pending.values()) is (case == "sealed_but_unheard")
        if case in ("keeps_no_claims", "another_store", "another_computer", "registered_folder"):
            assert engine.claim_requests == [], "none of them is asked for a claim"
    engine.settle_result = None
    if not reason:
        closed, = _look(tmp_path, monkeypatch, engine)
        assert closed["reason"] == "engine_claim_refused" and c.pending_invocations(tmp_path) == []


@pytest.mark.parametrize("bound, remote, closes", [(20, False, True), (10 * 1024 * 1024, False, False), (20, True, False)],
                         ids=["over_every_release", "under_it", "another_computer"])
def test_a_request_no_engine_release_reads_was_never_accepted(tmp_path, monkeypatch, bound, remote, closes):
    """An HTTP 413 refuses the request unread, a create's as a lookup's. Over the one bound every release has had, that
    closes the start with nothing owed. A smaller request an engine refuses so may have been read by an earlier one, and an
    engine on another computer was sent a copy, whose size is not this one's."""
    from ouroboros import review_session_preparation

    monkeypatch.setattr(review_session_preparation, "ENGINE_POST_BODY_BYTES", bound)
    engine = _claims_engine(tmp_path)
    engine.answer = (413, {"code": "invalid_request", "message": "request body too large"})
    if remote:
        _on_another_computer(engine)
    _left_start(tmp_path, request={**LEFT, "_thread_id": "th-1"})
    outcomes = _look(tmp_path, monkeypatch, engine)
    assert engine.claim_requests == engine.creates == []
    if not closes:
        row, = c.pending_invocations(tmp_path)
        assert outcomes == [] and row["start_lookup"]["reason"] == "accepted_start_refused"
        return
    failed, = _rows(tmp_path, c.START_FAILED, "left")
    assert [row["reason"] for row in outcomes] == ["engine_request_too_large"] == [failed["reason"]] and failed["status_code"] == 413
    snapshot = current.task_snapshot(tmp_path, "t-ended", include_closed_cost=True)
    assert snapshot["pending"] == [] and "closed_unpriced" not in snapshot


@pytest.mark.parametrize("answer", ["not_found", "too_large"])
def test_a_start_its_panel_sent_again_closes_by_the_same_proofs(tmp_path, monkeypatch, answer):
    """Both sends had one key and one body, so the engine's word holds for either; a sender's word would not
    (``delegate_unsent_start.unsent_admits``)."""
    from ouroboros import delegate_invocation as inv, review_session_preparation, store

    engine = _claims_engine(tmp_path)
    if answer == "too_large":
        monkeypatch.setattr(review_session_preparation, "ENGINE_POST_BODY_BYTES", 20)
        engine.answer = (413, {"code": "invalid_request", "message": "request body too large"})
    for _send in range(2):
        _left_start(tmp_path)
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row(inv.INVOCATIONS, "left")[inv.REPLAYED] is True
    closed, = _look(tmp_path, monkeypatch, engine)
    assert closed["action"] == "invocation_closed" and c.invocation_record(tmp_path, "left")["state"] == "failed_definite"


def test_a_start_another_lane_closed_meanwhile_is_not_closed_twice(tmp_path, monkeypatch):
    from ouroboros import review_session_preparation

    def closed_by_another_lane(_body):
        assert c.emit(tmp_path, c.START_FAILED, {"run_id": "", "invocation_id": "left", "task_id": "t-ended",
                                                 "definite": True, "reason": "another_lane"})
        return b"x" * 21

    monkeypatch.setattr(review_session_preparation, "ENGINE_POST_BODY_BYTES", 20)
    monkeypatch.setattr(review_session_preparation, "_post_body", closed_by_another_lane)
    engine = _claims_engine(tmp_path)
    engine.answer = (413, {"code": "invalid_request", "message": "request body too large"})
    _left_start(tmp_path)
    assert _look(tmp_path, monkeypatch, engine) == []
    assert [row["reason"] for row in _rows(tmp_path, c.START_FAILED, "left")] == ["another_lane"]


def test_what_an_older_body_only_looked_up_is_asked_for_once_more(tmp_path, monkeypatch):
    from tests import _delegated_transport_shared as transport

    engine = _claims_engine(tmp_path)
    _left_start(tmp_path)
    assert c.emit(tmp_path, c.START_LOOKED_UP, {
        "run_id": "", "invocation_id": "left", "task_id": "t-ended", "store_id": "store-a",
        "engine_version": transport.CLAUDEXOR_MIN_VERSION, "reason": "accepted_start_not_found"})
    closed, = _look(tmp_path, monkeypatch, engine)
    assert closed["action"] == "invocation_closed"


LATE_RECEIPT = {"claim_id": "sc-" + "1" * 32, "store_id": "store-a", "operation": "run.create", "thread_id": None,
                "request_digest": "sha256:" + "a" * 64, "status": "refused", "decided_at": "2026-12-25T00:00:00Z"}


@pytest.mark.parametrize("change, bound", [
    ({"store_id": "store-b"}, False), ({"status": "accepted_unretained"}, False), ({"decided_at": ""}, False), ({}, True),
    ({}, False)], ids=["another_store", "no_refusal", "undated", "bound_after_all", "whole"])
def test_only_the_recorded_stores_own_refusal_closes_an_unclaimed_start(tmp_path, change, bound):
    """Also where the start's row says pending beside a run that names it, as a stale partial import leaves it."""
    from ouroboros import store
    from ouroboros.delegate_invocation import INVOCATIONS

    _left_start(tmp_path)
    if bound:
        with store.open_store(tmp_path, write=False) as txn:
            rows = {name: (key, txn.get_row(name, key)) for name, key in (
                ("custody_open", "invocation:left"), (INVOCATIONS, "left"))}
        assert c.record_started(tmp_path, c.RunCustody(run_id="run-1", task_id="t-ended", invocation_id="left"))
        with store.open_store(tmp_path, write=True) as txn:
            for name, (key, row) in rows.items():
                txn.put_row(name, key, row)
    written = c.emit(tmp_path, c.START_FAILED, {
        "run_id": "", "invocation_id": "left", "task_id": "t-ended", "definite": True, "reason": "engine_claim_refused",
        "engine_claim_receipt": {**LATE_RECEIPT, **change}})
    closes = not (change or bound)
    assert bool(written) is closes and len(c.pending_invocations(tmp_path)) == (0 if closes else 1)


@pytest.mark.parametrize("entered", [False, True])
def test_a_reservation_closes_only_as_unsent_and_a_sent_start_never_so(tmp_path, entered):
    from ouroboros import delegate_invocation as inv
    from ouroboros.delegate_accepted import close_unclaimed

    _left_start(tmp_path, handoff=inv.HANDOFF_UNSENT)
    if entered:
        assert c.emit(tmp_path, c.START_HANDOFF, {"invocation_id": "left", "task_id": "t-ended"})
    record = {"invocation_id": "left", "task_id": "t-ended"}
    wrong = {"receipt": LATE_RECEIPT} if not entered else {"unsent": True}
    assert close_unclaimed(tmp_path, None, record, "wrong", **wrong)["action"] == "invocation_retained"
    right = {"receipt": LATE_RECEIPT} if entered else {"unsent": True}
    assert close_unclaimed(tmp_path, None, record, "right", **right)["action"] == "invocation_closed"
    assert [row["reason"] for row in _rows(tmp_path, c.START_FAILED, "left")] == ["right"]


@pytest.mark.parametrize("supported", [True, False])
def test_an_accepted_continuation_is_collected_after_its_window_closed_and_its_checkout_went(
        tmp_path, monkeypatch, fake_route, supported):
    """An explicit continuation's recorded start, its generation window over and its released checkout
    gone. Lookup collects an accepted run. Without it the closed window bars a new POST before restore."""
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_execution import ReviewRouteUnavailable
    from tests._review_session_route_shared import _run_session_directly, _terminal_detail

    closed = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    gone = tmp_path / "released" / "checkout"
    restore = {"root": str(gone), "owner_task": "t-b", "sources": [],
               "subject": {"root": str(tmp_path / "missing-repo"), "base": "0" * 40, "tree_sha": "1" * 40}}
    operation = PREFIX + "seat"
    _review_seat(tmp_path, operation_id=operation, generation_end_at=closed, restore=restore)
    reads = _review_lookup(monkeypatch, fake_route, supported=supported)
    fake_route.detail = _terminal_detail('{"findings": []}', conformance="passed")
    state = {"pending_invocation_id": "inv-seat"}
    if supported:
        facts = _run_session_directly(tmp_path, root=str(gone), retry_state=state, operation_id=operation)
        assert facts["run_id"] == "run-1" and facts["late_success_accepted"] is True
        assert [key for key, _ in reads] == ["inv-seat"]
    else:
        with pytest.raises(ReviewRouteUnavailable) as refused:
            _run_session_directly(tmp_path, root=str(gone), retry_state=state, operation_id=operation)
        assert refused.value.code == "continuation_window_ended"
        assert state["pending_invocation_id"] == "inv-seat"
        assert not any(row.get("definite") for row in _rows(tmp_path, c.START_FAILED, "inv-seat"))
        assert reads == [] and c.invocation_record(tmp_path, "inv-seat")["state"] == "pending"
    assert not gone.exists(), "neither a known run nor an expired send needs the checkout restored"
    assert [request for gateway in fake_route.instances for request in gateway.start_requests] == []


def test_a_delayed_started_receipt_keeps_the_first_optional_facts(tmp_path):
    """A duplicate STARTED row (a delayed receipt following a lookup binding) must not overwrite the
    first recorded window origin, effort or processing facts: the first non-None value wins, and only
    ``resume_start_state`` keeps its own transition rule. Before the fix the reducer dropped the first
    ``window_started_at``/``effort``/``processing`` values, so a review requested at 08:00 with a
    30-second cap acquired an 08:06 window origin and was granted time after its window expired."""
    from ouroboros.delegate_custody_current import run

    first = c.RunCustody(run_id="run-1", task_id="t-1", window_started_at="2026-11-19T08:00:00+00:00",
                         effort="high", row_effort="auto", processing_preference="low", row_processing="fast",
                         resume_start_state="unknown")
    assert c.record_started(tmp_path, first)
    later = c.RunCustody(run_id="run-1", task_id="t-1", window_started_at="2026-11-19T08:06:00+00:00",
                         effort="max", row_effort="max", processing_preference="high", row_processing="slow",
                         resume_start_state="running")
    assert c.record_started(tmp_path, later)
    c._CUSTODY.clear()  # the durable replay is the authority, not the in-process memo
    folded = run(tmp_path, "run-1")
    assert folded.window_started_at == "2026-11-19T08:00:00+00:00"
    assert folded.window_origin == "2026-11-19T08:00:00+00:00"
    assert (folded.effort, folded.row_effort) == ("high", "auto")
    assert (folded.processing_preference, folded.row_processing) == ("low", "fast")
    assert folded.resume_start_state == "running", "the observed state still transitions over 'unknown'"
