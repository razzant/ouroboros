"""Review collection consumes the invocation projection without forensic replay."""
from __future__ import annotations

from dataclasses import asdict
import json

import pytest

from ouroboros import delegate_custody as c
from ouroboros import review_operation
from ouroboros.review_execution import ReviewRouteUnavailable
from ouroboros.review_session_custody import validate_producer_invocation
from tests._review_session_route_shared import _run_session_directly
from tests.test_custody_invocation_record import _legacy_rows, _publish, _request, _started
from tests.test_review_operation_collection import (
    ObservingGateway, PASS, SURFACE, TASK, _collect, _ctx, _observe, _session_run, _verdict, forbid_effects,  # noqa: F401
)

pytestmark = pytest.mark.usefixtures("forbid_effects")


def _history(root, *, multiple=False):
    request = _request(task_id=TASK, root_task_id=TASK, surface=SURFACE, slot_id="s", operation_id="op-session")
    rows = [request, {"type": c.START_FAILED, "invocation_id": "inv", "definite": True},
            {**request, "request": {"prompt": "repeated"}}]
    if multiple:
        rows.append({**_started("a"), "task_id": TASK})
    rows.append({**_started("b"), "task_id": TASK})
    for number, row in enumerate(rows):
        _publish(root, row, number)


@pytest.mark.parametrize("legacy", ["modern", "proven", "gap"])
@pytest.mark.parametrize("tokenless", [False, True])
def test_collection_never_replays_custody_chain(tmp_path, monkeypatch, legacy, tokenless):
    _history(tmp_path, multiple=legacy == "gap")
    if legacy != "modern":
        _legacy_rows(tmp_path, lose_bound_request=True)
    run = _session_run()
    if not tokenless:
        run["actors"][0]["pending_invocation_id"] = "inv"
    calls = _observe(monkeypatch, {"summary": {"state": "succeeded"},
                                   "primaryOutput": {"text": PASS, "truncated": False}})
    replays = []

    def forbidden(*args, **kwargs):
        replays.append(1)
        raise AssertionError("collection replayed the custody chain")

    monkeypatch.setattr(c, "custody_rows", forbidden)
    monkeypatch.setattr(c, "_iter_rows", forbidden)
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    gap = legacy == "gap" or (tokenless and legacy != "modern")
    if gap:
        assert actor["failure_code"] == "review_custody_legacy_gap"
        assert actor["usage"]["custody_state"] == "legacy_gap"
        assert fact == "unavailable" and calls == []
    else:
        assert actor["operation_state"] != "custody_lost"
        assert actor["usage"]["delegated_run_id"] == "b"
        assert _verdict(actor) == "PASS"
        assert fact == "collected"
        assert calls == [("handshake",), ("get_run", "b"), ("close",)]
    assert replays == []


@pytest.mark.parametrize("multiple", [False, True])
def test_completed_producer_uses_last_started_and_names_legacy_gap(tmp_path, multiple):
    _history(tmp_path, multiple=multiple)
    expected = {"task_id": TASK, "root_task_id": TASK, "surface": SURFACE,
                "slot_id": "s", "operation_id": "op-session"}
    payload = {"usage": {"delegated_run_id": "b"}}
    validate_producer_invocation(tmp_path, "inv", expected, payload, {}, error_source=False)
    _legacy_rows(tmp_path, lose_bound_request=True)
    if multiple:
        with pytest.raises(ValueError, match="legacy_gap"):
            validate_producer_invocation(tmp_path, "inv", expected, payload, {}, error_source=False)
    else:
        validate_producer_invocation(tmp_path, "inv", expected, payload, {}, error_source=False)


@pytest.mark.parametrize("surface", ["scope_review", "skill_review"])
def test_session_retry_never_replaces_a_legacy_gap(tmp_path, surface):
    _history(tmp_path, multiple=True)
    _legacy_rows(tmp_path)
    state = {"pending_invocation_id": "inv"}
    with pytest.raises(ReviewRouteUnavailable) as caught:
        _run_session_directly(tmp_path, retry_state=state, surface=surface)
    assert caught.value.code == "review_custody_legacy_gap"
    assert state == {"pending_invocation_id": "inv"}


def test_operation_lookup_keeps_first_matching_repeated_request(tmp_path):
    # The first request of an invocation can belong to another operation. The
    # old chain reader still selected it when a later REQUESTED matched this one.
    _publish(tmp_path, _request(operation_id="earlier"), 0)
    _publish(tmp_path, _request(), 1)
    _publish(tmp_path, _request("other"), 2)
    slot = type("Slot", (), {"slot_id": "slot"})()
    answer = review_operation._invocation_for_operation(tmp_path, slot, "operation", {})
    oracle = c.invocation_record(tmp_path, "inv", rows=list(c.custody_rows(tmp_path)))
    assert answer == {**oracle, "invocation_id": "inv"}


def _referenced_review_start(root, monkeypatch, body):
    from ouroboros import observability

    ref = observability.write_blob(root, body, kind="json")
    original = observability.read_blob_ref
    reads = []

    def counted(drive, address, **kwargs):
        if isinstance(address, dict) and address.get("sha256") == ref["sha256"]:
            reads.append(ref["sha256"])
        return original(drive, address, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", counted)
    owner = {"task_id": TASK, "root_task_id": TASK, "surface": SURFACE, "source": f"review_substrate:{SURFACE}"}
    _publish(root, _request(**owner, slot_id="s", operation_id="op-session", request=None, request_ref=ref), 0)
    _publish(root, {**_started("run-wire"), **owner, "daemon_store_id": "store-wire", "route": "codex"}, 1)
    return reads


def _ended_wire_seat(tmp_path, monkeypatch, poll_receipt, *, paired=False):
    """An ended author's credit seat bound to ``run-wire``: its owed duty, its scripted engine and its read counters.
    ``paired``: the run's clean final beside an earlier answer, a PASS only the request's own schema admits."""
    from types import SimpleNamespace

    from ouroboros import late_review_marks as late, observability, review_pause
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_execution import review_session_output_schema
    from ouroboros.review_records import ReviewRequest, ReviewRouteKind, ReviewSlot
    from ouroboros.review_state import CommitAttemptRecord, update_state
    from ouroboros.task_results import write_task_result

    operation = "op-session"
    schema = review_session_output_schema(SURFACE, "array")
    assert schema
    wire = {"outputSchema": schema, "harnesses": ["codex"],
            "creditApproval": {"client": "test-client", "revisions": ["test-grant"]}}
    body = {**wire, "prompt": "Large exact review input.\n" * 4096}
    reads = _referenced_review_start(tmp_path, monkeypatch, body)

    request = ReviewRequest(surface=SURFACE, task_id=TASK, retry_key="wave-wire", goal="review exact material",
                            subject="subject", policy={"parts": ["result"], "output_shape": "array"})
    slot = ReviewSlot(slot_id="s", model="codex", route=ReviewRouteKind.AGENT_SESSION, session_target="codex")
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=TASK)
    binding = {**review_operation_binding(request, slot, operation), "pending_invocation_id": "inv"}
    observability.persist_call(tmp_path, task_id=TASK, call_id=f"{operation}_prompt", call_type="review_prompt",
                               payload={"request": asdict(request), "slot": asdict(slot)},
                               manifest={"review_operation_binding": binding})
    manifests = [f"{operation}_prompt"]
    if poll_receipt:
        call = f"{operation}_error"
        observability.persist_call(tmp_path, task_id=TASK, call_id=call, call_type="scope_review_error",
            payload={"producer_outcome": {"slot_id": "s", "model": "codex", "status": "error",
                     "error": "The original engine was unreachable at the deadline.", "operation_id": operation,
                     "operation_state": "in_flight", "failure_code": "review_poll_unavailable", "recovery_binding": binding},
                     "usage": {"delegated_run_id": "run-wire", "pending_invocation_id": "inv"}},
            manifest={"producer_complete": True, "review_operation_binding": binding})
        manifests.append(call)
    payload_refs = [observability.read_call_manifest(tmp_path, task_id=TASK, call_id=call)[0]["full_payload_ref"]
                    for call in manifests]
    payload_reads = [0] * len(payload_refs)
    read_blob = observability.read_blob_ref

    def counted_read(root, ref, **kwargs):
        if ref in payload_refs:
            payload_reads[payload_refs.index(ref)] += 1
        return read_blob(root, ref, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", counted_read)
    seat = {"slot_id": "s", "model": "codex", "operation_id": operation, "status": "pending",
            "operation_state": "in_flight", "late_result_pending": True, "recovery_binding": binding}
    update_state(tmp_path, lambda state: state.record_attempt(CommitAttemptRecord(
        ts="2026-10-16T00:00:02Z", commit_message="wire observation", status="reviewing", phase="late_wait",
        task_id=TASK, root_task_id=TASK, repo_key="/fixture", tool_name="review_change", attempt=1, paid=True,
        late_result_pending=True, review_retry_key=request.retry_key, scope_raw_result={"raw_results": [seat]})))
    write_task_result(tmp_path, TASK, "completed", chat_id=1, result="Review author ended.")
    duty = {"surface": "change", "task_id": TASK, "attempt": 1, "retry_key": request.retry_key,
            "drive_root": str(tmp_path), "left": "unwaited"}
    duty_id = review_pause._left_mark_id(duty)
    assert late.owe_after_end(tmp_path, duty_id, {"left_review": duty})

    text = json.dumps({"findings": [] if paired else json.loads(PASS)})
    attempts = [{"attemptId": "a01", "creditAdmissions": [{"client": "test-client", "harnessId": "codex",
                 "profileId": "test-profile", "payerId": "test-payer"}],
                 "usageCost": {"cashKnowledge": "exact", "cashUsd": .37}}]
    detail = {"summary": {"runId": "run-wire", "state": "succeeded", "outputConformance": "passed", "spendUsd": 0},
              "primaryOutput": {"text": text, "truncated": False}, "attemptExecution": attempts}
    earlier = None
    if paired:
        from tests._terminal_answer_pair import A_PATH, B_PATH, meta, opted

        detail["primaryOutput"] = meta(B_PATH, text)
        earlier = opted(detail, meta(A_PATH, json.dumps([{"item": "completeness", "verdict": "FAIL", "severity": "critical",
                                                          "reason": "The initial report found a defect."}])))
    world = SimpleNamespace(reads=reads, payload_reads=payload_reads, calls=[], store=None, live=True, duty_id=duty_id,
                            operation=operation, wire=wire, body=body, text=text, attempts=attempts)

    def attach(**kwargs):
        from tests.test_review_operation_collection import _PairReadingGateway

        if world.store is None:
            raise OSError("engine temporarily unavailable")
        terminal = {"summary": {"state": "running", "runId": "run-wire"}} if world.live else detail
        gateway = (ObservingGateway(terminal, world.calls) if earlier is None
                   else _PairReadingGateway(terminal, world.calls, earlier))
        gateway.store_identity = world.store
        return gateway

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", attach)
    return world


def _settled_with_schema(tmp_path, world):
    from ouroboros import observability, usage_store
    from ouroboros.chronicle_store import ChronicleStore

    mark = ChronicleStore(tmp_path).get(world.duty_id)
    assert mark and mark["room_id"] == "1"
    _, payload, _ = observability.read_call_payload(tmp_path, task_id=TASK, call_id=f"{world.operation}_response")
    assert payload["message"]["session_transcript"] == world.text
    assert payload["producer_outcome"]["outcome"]["answers"]["result"]["verdict"] == "PASS"
    assert (payload["usage"]["verdict_method"], payload["usage"]["requested_route"]) == ("schema", "codex")
    [bill] = [row for row in usage_store.read_usage_records(tmp_path) if row.get("run_id") == "run-wire"]
    assert (bill["task_id"], bill["cost_usd"], bill["cost_final"], bill["attempt_execution"]) == (TASK, .37, True, world.attempts)


@pytest.mark.parametrize("poll_receipt", [False, True], ids=["invocation-only", "poll-unavailable-receipt"])
def test_ended_review_reuses_verified_wire_then_collects_the_original_answer(tmp_path, monkeypatch, poll_receipt):
    from ouroboros import late_review_marks as late, observability, store, usage_store

    world = _ended_wire_seat(tmp_path, monkeypatch, poll_receipt)
    reads, payload_reads, operation, calls = world.reads, world.payload_reads, world.operation, world.calls
    assert reads == []
    sequence = (None, None, "foreign-store", "store-wire", "store-wire") if poll_receipt else (None, None, "foreign-store")
    for index, serving in enumerate(sequence):
        if poll_receipt and index == 2:
            manifest = observability.call_manifest_path(tmp_path, TASK, f"{operation}_error")
            manifest.write_bytes(manifest.read_bytes() + b"\n")  # same payload, newly observed manifest identity
        world.store = serving
        report = late.replay_owed_late_reviews(tmp_path)
        assert (report["waiting"], report["settled"], report["failed"]) == (1, 0, 0), report
        assert len(reads) == 1, "only the first wait reads the referenced wire body"
        assert payload_reads == ([1, 2 if index >= 2 else 1] if poll_receipt else [1])
        with store.open_store(tmp_path, write=False) as txn:
            wait = txn.get_row(late.OWED_SET, world.duty_id)["left_review"]["seat_waits"][operation]
        assert wait["wire"]["body"] == world.wire
        assert ("producer" in wait) is poll_receipt
        assert not [row for row in usage_store.read_usage_records(tmp_path) if row.get("run_id") == "run-wire"]
    reads_before_terminal = [("close",)] + ([("get_run", "run-wire"), ("close",)] * 2 if poll_receipt else [])
    assert calls == reads_before_terminal, "polls still reach the exact admitting store on each live read"

    assert c.invocation_record(tmp_path, "inv")["request"] == world.body
    assert len(reads) == 2, "the ordinary reader still resolves the whole exact request"
    world.store, world.live = "store-wire", False
    report = late.replay_owed_late_reviews(tmp_path)
    assert (report["waiting"], report["settled"], report["failed"]) == (0, 1, 0), report
    assert calls == reads_before_terminal + [("get_run", "run-wire"), ("close",)]
    _settled_with_schema(tmp_path, world)


@pytest.mark.parametrize("fault", ["busy", "eio"])
@pytest.mark.parametrize("paired", [False, True], ids=["single-answer", "paired-answer"])
def test_a_busy_bound_start_body_defers_its_schema_answer_until_the_wire_reads(tmp_path, monkeypatch, paired, fault):
    """The bound run's answer is already terminal, but its START envelope (its output schema) is busy for now, or its
    read fails with an ordinary transient disk error (EIO): the same lookup is deferred, nothing is collected without
    the schema, and the next readable pass settles it. The paired answer is the one a schemaless read gives up
    (``paired_verdict_unavailable``)."""
    import errno

    from ouroboros import delegate_invocation, late_review_marks as late, observability, store
    from ouroboros.evidence_packs import EvidenceUnavailable

    world = _ended_wire_seat(tmp_path, monkeypatch, False, paired=paired)
    world.store, world.live = "store-wire", False
    sha = delegate_invocation.snapshot(tmp_path, ["inv"])["inv"][0]["request"]["request_ref"]["sha256"]
    readable, busy = observability.read_blob_ref, []

    def busy_start(root, ref, **kwargs):
        if isinstance(ref, dict) and ref.get("sha256") == sha:
            busy.append(ref["sha256"])
            if fault == "eio":
                raise OSError(errno.EIO, "Input/output error")
            raise EvidenceUnavailable("the retained START envelope is temporarily busy", reason="busy")
        return readable(root, ref, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(observability, "read_blob_ref", busy_start)
        for _ in range(2):
            report = late.replay_owed_late_reviews(tmp_path)
            assert (report["waiting"], report["settled"], report["failed"]) == (1, 0, 0), report
    assert len(busy) == 2 and world.reads == [] and world.calls == [], "one deferred read per pass, no engine read"
    with store.open_store(tmp_path, write=False) as txn:
        duty = txn.get_row(late.OWED_SET, world.duty_id)["left_review"]
    assert "wire" not in (duty.get("seat_waits") or {}).get(world.operation, {}), "an unread wire is not cached"
    assert not observability.call_manifest_path(tmp_path, TASK, f"{world.operation}_response").exists()
    report = late.replay_owed_late_reviews(tmp_path)
    assert (report["waiting"], report["settled"], report["failed"]) == (0, 1, 0), report
    bound = review_operation._OBSERVE_TIMEOUT_SEC
    earlier = [("catalog", bound), ("get_earlier", "run-wire", bound)] if paired else []
    assert len(world.reads) == 1 and world.calls == [("get_run", "run-wire"), *earlier, ("close",)]
    _settled_with_schema(tmp_path, world)


@pytest.mark.parametrize("token", ["inv", ""])
def test_wait_wire_is_revalidated_when_the_bound_run_changes(tmp_path, monkeypatch, token):
    from ouroboros.delegate_invocation import read_review_invocation

    reads = _referenced_review_start(tmp_path, monkeypatch, {"prompt": "exact", "harnesses": ["codex"]})
    wait = {}
    for run_id, expected_reads in (("run-wire", 1), ("run-wire", 1), ("run-other", 2)):
        if run_id == "run-other":
            _publish(tmp_path, {**_started(run_id), "task_id": TASK, "daemon_store_id": "store-other"}, 2)
        found = read_review_invocation(tmp_path, "op-session", "s", token, wait)
        assert (found["run_id"], wait["wire"]["source"]["run_id"], len(reads)) == (run_id, run_id, expected_reads)


def test_planning_reads_a_starts_state_and_a_strict_read_keeps_a_busy_body_owed(tmp_path, monkeypatch):
    """#3813: the unsent planning of an ended choice reads a start's identity, state, handoff and receipt
    (``invocation_state``), never its body; the locked confirmation keeps the whole record. Without a wait, a strict
    read keeps a busy body owed as a typed gap, where the ordinary reader answers ``request: None``."""
    import errno

    from ouroboros import observability
    from ouroboros.delegate_invocation import invocation_state, read_review_invocation
    from ouroboros.evidence_packs import EvidenceUnavailable

    body = {"prompt": "exact", "harnesses": ["codex"]}
    reads = _referenced_review_start(tmp_path, monkeypatch, body)
    state = invocation_state(tmp_path, "inv")
    assert reads == [] and "request" not in state and invocation_state(tmp_path, "") is None
    whole = c.invocation_record(tmp_path, "inv")
    assert len(reads) == 1 and whole["request"] == body and (state["state"], state["run_id"]) == ("started", "run-wire")
    assert state == {key: whole[key] for key in state}, "the same answer, its body left out"
    readable = observability.read_blob_ref

    def busy(root, ref, **kwargs):
        if isinstance(ref, dict) and ref.get("sha256") == reads[0]:
            raise EvidenceUnavailable("the retained START envelope is temporarily busy", reason="busy")
        return readable(root, ref, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", busy)
    assert read_review_invocation(tmp_path, "op-session", "s", "inv", None)["request"] is None
    with pytest.raises(EvidenceUnavailable):
        read_review_invocation(tmp_path, "op-session", "s", "inv", None, strict=True)
    for error, owed in ((OSError(errno.EIO, "Input/output error"), True), (FileNotFoundError("gone"), False)):
        def failing(*_args, error=error, **_kwargs):
            raise error

        monkeypatch.setattr(observability, "read_blob_ref", failing)
        if owed:  # an ordinary transient disk error keeps the body owed, never ``request: None``
            with pytest.raises(OSError) as raised:
                read_review_invocation(tmp_path, "op-session", "s", "inv", None, strict=True)
            assert raised.value is error
        else:  # a body that is genuinely absent stays the reader's unknown request
            assert read_review_invocation(tmp_path, "op-session", "s", "inv", None, strict=True)["request"] is None
