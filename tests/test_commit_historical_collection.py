"""Real commit consumers collect historical seats without today's Full roster."""
import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody, review_custody
from ouroboros.observability import persist_call, read_call_payload
from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
from ouroboros.review_execution import ReviewRouteKind
from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
from ouroboros.review_substrate import run_review_request as _RUN_REVIEW_REQUEST
from ouroboros.tools.parallel_review import run_parallel_review
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
from tests._review_session_route_shared import (  # noqa: F401 - offline transport fixtures
    FakeGateway, _owned_gateway_uses_each_test_transport, _terminal_detail, fake_route,
)


_TASK = "historical-commit"
_RETRY = "commit_review:original-material"
_CONTRACT = "original-contract"


def _seat(drive, repo, surface, slot_id, *, complete=True, custody=True, evidence=None,
          route=ReviewRouteKind.AGENT_SESSION, raw="[]"):
    slot = ReviewSlot(slot_id=slot_id, model="old-review=old-model", route=route,
                      session_target="old-review=old-model", session_profile="old-account", effort="high",
                      max_tokens=65536, default_temperature=0.2, role_hint="multi-model review", use_local=False)
    request = ReviewRequest(surface=surface, task_id=_TASK, goal="original review", retry_key=_RETRY,
                            call_type=surface, session_root=str(repo), session_task="original paid instructions",
                            evidence=dict(evidence or {}))
    request.reconciliation_identity = review_reconciliation_identity(
        request, [slot], root_task_id=_TASK, contract=_CONTRACT,
    )
    operation, token = f"op-{slot_id}", f"inv-{slot_id}"
    binding = review_operation_binding(request, slot, operation)
    stored_slot = asdict(slot)
    stored_slot.pop("session_access")  # a genuine pre-rights slot meant readonly
    prompt = {"request": asdict(request), "slot": stored_slot}
    persist_call(drive, task_id=_TASK, call_id=f"{operation}_prompt", call_type=f"{surface}_prompt",
                 payload=prompt, manifest={"review_operation_binding": binding})
    if custody:
        delegate_custody.record_start_requested(
            drive, task_id=_TASK, root_task_id=_TASK, surface=surface, slot_id=slot_id,
            operation_id=operation, invocation_id=token, idempotency_key=f"key-{slot_id}",
            run_id="", project_id="old-project", project_owned=False, max_seconds=60, route="old-review",
            request={"prompt": "original paid instructions", "mode": "ask", "access": "readonly",
                     "harnesses": ["old-review"], "scope": {"kind": "project", "root": str(repo)}, "maxSeconds": 60},
        )
    started = {"pending_invocation_id": token} if route == ReviewRouteKind.AGENT_SESSION else {}  # an API seat has none
    row = {"slot_id": slot_id, "model_id": slot.model, "route": route.value, "status": "error",
           "operation_id": operation, "operation_state": "in_flight", "late_result_pending": True,
           **started, "recovery_binding": {**binding, **started}}
    if complete:
        _receipt(drive, row, raw, surface=surface)
    return row, prompt


def _receipt(drive, row, content, *, surface="multi_model_review", stopped=False, binding=None, method="", **beside):
    """The complete producer receipt of ``row``'s operation: its canonical ``content``, what its producer saved
    ``beside`` it and the ``method`` that read it; a ``stopped`` run's error receipt. Returns its reference."""
    bound = binding or row["recovery_binding"]
    failed = {"error": "the run ended cancelled", "failure_code": "review_run_cancelled",
              "transport_status": "interrupted"} if stopped else {}
    actor = ReviewActorRecord(slot_id=row["slot_id"], model=row["model_id"], status="error" if stopped else "ok",
                              raw_text=content, operation_id=row["operation_id"], recovery_binding=bound, **failed)
    return persist_call(drive, task_id=_TASK, call_id=f"{row['operation_id']}_{'error' if stopped else 'response'}",
                        call_type=f"{surface}_response", payload={
                            "producer_outcome": asdict(actor), "message": {"content": content, **beside},
                            "usage": {"invocation_id": row.get("pending_invocation_id", ""),
                                      **({"verdict_method": method} if method else {})}},
                        manifest={"producer_complete": True, "review_operation_binding": bound})


@pytest.fixture
def historical_commit(tmp_path, monkeypatch):
    repo, drive = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    ready, prompt = _seat(drive, repo, "multi_model_review", "old-triad")
    unknown, _ = _seat(drive, repo, "multi_model_review", "old-unknown", complete=False, custody=False)
    scope, _ = _seat(drive, repo, "multi_model_review", "old-peer")
    attempt = SimpleNamespace(task_id=_TASK, review_retry_key=_RETRY, review_contract_fingerprint=_CONTRACT,
                              triad_raw_results=[ready, unknown, scope], scope_raw_result={})
    ctx = SimpleNamespace(repo_dir=repo, drive_root=drive, task_id=_TASK, task_metadata={}, pending_events=[],
                          _pending_review_attempt=attempt, _review_reconcile_only=True, _review_iteration_count=0,
                          _current_review_retry_key=_RETRY, _review_history=[], _review_advisory=[],
                          _review_degraded_reasons=[])
    set_review_pool(monkeypatch, pool_roster(pool_seat("new-review", "new-review=new-model", kind="agent_session")))
    from ouroboros.reviewer_slot_config import commit_triad_delivery
    assert commit_triad_delivery()["session_accesses"] == ["full"]
    review_custody._ACTIVE.clear()
    review_custody._NO_RESEND.clear()

    def no_dispatch(*args, **kwargs):
        pytest.fail("collection must neither assemble today's reviewer roster nor dispatch")

    monkeypatch.setattr("ouroboros.reviewer_slot_config.commit_triad_delivery", no_dispatch)
    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", no_dispatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", no_dispatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", no_dispatch)
    return ctx, ready, unknown, scope, prompt


@pytest.mark.parametrize('child_drive', [False, True])
def test_query_model_collects_pre_rights_cas_under_current_full_slot(historical_commit, monkeypatch, child_drive):
    """Isolate the real rights mismatch before any commit packet/preflight work."""
    import asyncio
    from ouroboros.tools.review_multi_model import _query_model

    ctx, ready, _unknown, _scope, _prompt = historical_commit
    if child_drive:
        ctx.budget_drive_root = ctx.drive_root
        ctx.drive_root = ctx.drive_root / 'child'
        ctx.drive_root.mkdir()
    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", _RUN_REVIEW_REQUEST)
    review_custody.prepare_frozen_review_reconciliation(ctx, ctx._pending_review_attempt)

    async def collect():
        return await _query_model(
            object(), "old-review=old-model", [], asyncio.Semaphore(1), ctx,
            slot_id="old-triad", route=ReviewRouteKind.AGENT_SESSION,
            session_target="old-review=old-model", session_profile="old-account",
            session_task="rebuilt instructions", session_root=str(ctx.repo_dir),
            session_access="full", retry_key=_RETRY, effort="high", use_local=False,
        )

    _model, payload, _headers = asyncio.run(collect())
    assert not payload.get("error"), payload
    assert payload["choices"][0]["message"]["content"] == "[]"
    assert payload["operation_id"] == ready["operation_id"]
    assert payload["recovery_binding"] == ready["recovery_binding"]


def test_commit_collects_old_readonly_cas_and_keeps_unknown_seat_under_new_full_roster(historical_commit):
    ctx, ready, unknown, scope, _prompt = historical_commit
    before = read_call_payload(ctx.drive_root, task_id=_TASK, call_id="op-old-triad_prompt")
    _error, scope_result, _reason, _advisory = run_parallel_review(ctx, "collect the original review")
    triad = {row["slot_id"]: row for row in ctx._last_triad_raw_results}
    assert set(triad) == {"old-triad", "old-unknown", "old-peer"}
    assert triad["old-triad"]["status"] == "responded"
    assert triad["old-triad"]["raw_text"] == "[]"
    for source in (ready, unknown):
        collected = triad[source["slot_id"]]
        assert collected["operation_id"] == source["operation_id"]
        assert collected["recovery_binding"] == source["recovery_binding"]
    assert triad["old-triad"]["pending_invocation_id"] == ""
    assert triad["old-unknown"]["pending_invocation_id"] == unknown["pending_invocation_id"]
    assert triad["old-unknown"]["operation_state"] == "custody_lost"
    assert triad["old-unknown"]["late_result_pending"] is True
    assert triad["old-peer"]["status"] == "responded"
    assert triad["old-peer"]["operation_id"] == scope["operation_id"]
    assert read_call_payload(ctx.drive_root, task_id=_TASK, call_id="op-old-triad_prompt") == before


@pytest.mark.parametrize("damage", ["foreign_task", "foreign_roster", "missing_prompt"])
def test_commit_collection_rejects_foreign_or_missing_original_source(historical_commit, damage):
    ctx, ready, _unknown, _scope, prompt = historical_commit
    if damage == "missing_prompt":
        ready["operation_id"] = "operation-with-no-prompt"
    elif damage == "wrong_token":
        ready["pending_invocation_id"] = "foreign-token"
    else:
        if damage == "foreign_task":
            prompt["request"]["task_id"] = "another-task"
        elif damage == "foreign_slot":
            prompt["slot"]["slot_id"] = "another-slot"
        else:
            prompt["request"]["reconciliation_identity"]["roster_hash"] = "foreign-roster"
        manifest, _payload, _refs = read_call_payload(ctx.drive_root, task_id=_TASK, call_id="op-old-triad_prompt")
        persist_call(ctx.drive_root, task_id=_TASK, call_id="op-old-triad_prompt", call_type="multi_model_review_prompt",
                     payload=prompt, manifest={"review_operation_binding": manifest["review_operation_binding"]})
    run_parallel_review(ctx, "collect only")
    triad = {row["slot_id"]: row for row in ctx._last_triad_raw_results}
    rejected = triad["old-triad"]
    assert rejected["status"] != "responded"
    assert rejected["operation_state"] == "custody_lost" and rejected["late_result_pending"] is True
    assert rejected["operation_id"] == ready["operation_id"]
    assert rejected["pending_invocation_id"] == ready["pending_invocation_id"]
    assert triad["old-peer"]["status"] == "responded"  # independent paid answer survives


@pytest.mark.parametrize('child_drive', [False, True])
def test_commit_pending_start_replays_original_token_request_and_rights(historical_commit, monkeypatch, child_drive):
    ctx, _ready, unknown, _scope, _prompt = historical_commit
    FakeGateway.reset()
    FakeGateway.catalog_entry["id"] = "old-review"
    FakeGateway.detail = _terminal_detail("[]", conformance="passed", model="old-model")
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: FakeGateway())
    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", _RUN_REVIEW_REQUEST)
    raw = {"prompt": "ORIGINAL task password=preserve-me", "instructions": "original instructions",
           "mode": "ask", "access": "readonly", "harnesses": ["old-review"], "primaryHarness": "old-review",
           "scope": {"kind": "project", "root": str(ctx.repo_dir)}, "maxSeconds": 60,
           "authPreference": "subscription"}
    delegate_custody.record_start_requested(
        ctx.drive_root, task_id=_TASK, root_task_id=_TASK, surface="multi_model_review", slot_id="old-unknown",
        operation_id=unknown["operation_id"], invocation_id=unknown["pending_invocation_id"], idempotency_key="original-key",
        run_id="", project_id="old-project", project_owned=False, max_seconds=60, route="old-review", request=raw,
    )
    if child_drive:
        ctx.budget_drive_root = ctx.drive_root
        ctx.drive_root = ctx.drive_root / 'child'
        ctx.drive_root.mkdir()
    run_parallel_review(ctx, "collect only")
    starts = [(key, body) for gateway in FakeGateway.instances for key, body in zip(gateway.start_keys, gateway.start_requests)]
    assert starts == [(unknown["pending_invocation_id"], raw)]
    collected = {row["slot_id"]: row for row in ctx._last_triad_raw_results}["old-unknown"]
    assert collected["operation_id"] == unknown["operation_id"]
    assert collected["recovery_binding"]["pending_invocation_id"] == unknown["pending_invocation_id"]
    assert collected["status"] == "responded"
    assert not any(gateway.cancels for gateway in FakeGateway.instances)


def test_new_explicit_commit_review_uses_new_full_roster_and_new_operation(tmp_path, fake_route, monkeypatch):  # noqa: F811
    import asyncio
    from ouroboros.review_checking import freeze_checking_source
    from ouroboros.reviewer_slot_config import commit_triad_delivery
    from ouroboros.tools.review_multi_model import _query_model

    repo, drive = tmp_path / "new-repo", tmp_path / "new-data"
    repo.mkdir()
    (repo / "source.py").write_text("SOURCE = 'new review'\n")
    set_review_pool(monkeypatch, pool_roster(pool_seat("new-explicit", "fake-review=fake-small", kind="agent_session")))
    plan = commit_triad_delivery()
    FakeGateway.catalog_entry["accessProfilesSupported"] = ["readonly", "workspace_write", "full"]
    FakeGateway.detail = _terminal_detail("[]", conformance="passed")
    original = FakeGateway.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.engine_version = "3.22.0"
        self.ensure_full_access = lambda root: {"allowFullAccess": True}

    monkeypatch.setattr(FakeGateway, "__init__", init)
    ctx = SimpleNamespace(task_id="new-commit", drive_root=drive, repo_dir=repo, task_metadata={}, pending_events=[])
    source = freeze_checking_source(repo, data_root=drive)

    async def send():
        return await _query_model(
            object(), plan["models"][0], [], asyncio.Semaphore(1), ctx,
            slot_id=plan["slot_ids"][0], route=plan["routes"][0],
            session_target=plan["session_targets"][0], session_access=plan["session_accesses"][0],
            session_task="review new material", session_root=str(repo), retry_key="commit_review:new-material",
            checking_source=source,
        )

    _model, payload, _headers = asyncio.run(send())
    assert not payload.get("error"), payload
    requests = [body for gateway in FakeGateway.instances for body in gateway.start_requests]
    assert len(requests) == 1 and requests[0]["access"] == "full"
    assert requests[0]["execution"]["workspaceRoot"] != str(repo)
    assert payload["slot_id"] == "new-explicit"
    assert payload["operation_id"] and payload["operation_id"] != "op-old-triad"


_SUCCESSOR, _DEAD_OWNER = "historical-successor", 4_194_301
_FAKE_SECRET = "ghp_" + "Zx9" * 8  # a credential-shaped string inside an answer is masked as stored projections are
_SUMMARY = "Engine summary: the reviewer read two of the three files before the run was cancelled."


class _Engine:
    """The owned engine as an attach-only reader may see it: the runs' details, read only; a run in ``unreachable``
    is one the engine does not answer for now (its GET fails), a run in ``broken`` one whose output artifact cannot
    be read once its GET answered."""

    def __init__(self, details):
        self.details, self.calls, self.unreachable, self.broken = details, [], set(), set()

    def get_run(self, run_id, *, timeout_sec=None):
        self.calls.append(("get_run", run_id))
        if run_id in self.unreachable:
            raise ConnectionRefusedError(f"the engine did not answer for {run_id}")
        return copy.deepcopy(self.details[run_id])

    def get_run_artifact(self, run_id, path):
        self.calls.append(("artifact", run_id))
        if run_id in self.broken:
            raise ConnectionResetError(f"the artifact read of {run_id} was reset")
        return b""

    def close(self):
        self.calls.append(("close",))

    def gets(self):
        return [call[1] for call in self.calls if call[0] == "get_run"]

    def __getattr__(self, name):
        pytest.fail(f"an attach-only read called engine.{name}")


def _two_part_answer():
    """The two-part answer object (contract B) a multi_model_review seat is asked for, read strictly."""
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    return json.dumps({"change": [], "change_clean": True, "coupling": [
        {"item": item, "verdict": "PASS", "severity": "advisory",
         "reason": f"no finding; the pasted {_FAKE_SECRET} is not part of the change"}
        for item in sorted(SCOPE_REQUIRED_ITEMS)]})


def _ended_wave(tmp_path, monkeypatch, details, *, stop_seen=True):
    """The predecessor's wave as its process ended, read by its verified Continue on its own drive with the old
    checkout gone: delegated runs it held (``run-answer``, ``run-cancelled``, whose cancellation this host had
    recorded when ``stop_seen``), a seat with no recorded start, a seat the host withheld unsent, and an API seat
    that the owner's confirmed death then settled as lost, with no receipt. Every effect a $0 read must never reach
    fails; the engine answers with ``details``."""
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.review_state import CommitAttemptRecord, load_state, update_state
    from ouroboros.tools.review_admission import triad_not_dispatched_records
    from ouroboros.utils import utc_now_iso
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, record_continue

    ctx, canonical = _make_ctx(tmp_path), tmp_path / "canonical"
    successor_root = canonical / "state" / "headless_tasks" / _SUCCESSOR / "data"
    successor_root.mkdir(parents=True)
    old_checkout = tmp_path / "removed-checkout"  # never created: the reader opens no path a row names
    rows = {}  # the predecessor's wave while it ran: its seats' assignments and recorded starts
    for slot, run in (("s-answer", "run-answer"), ("s-cancelled", "run-cancelled"), ("s-unknown", "")):
        rows[slot], _prompt = _seat(canonical, old_checkout, "multi_model_review", slot, complete=False,
                                    custody=bool(run))
        if run:
            assert delegate_custody.emit(canonical, delegate_custody.STARTED, {
                "run_id": run, "task_id": _TASK, "invocation_id": rows[slot]["pending_invocation_id"],
                "surface": "multi_model_review"})
    rows["s-lost"], _prompt = _seat(canonical, old_checkout, "multi_model_review", "s-lost", complete=False,
                                    custody=False, route=ReviewRouteKind.API_CHAT)
    reason = "the assembled packet exceeds this seat's window, so it was withheld unsent"
    [withheld] = triad_not_dispatched_records({"models": ["old-api"], "routes": ["api_chat"],
                                               "slot_ids": ["s-withheld"]}, reason)  # the host's words
    if stop_seen:
        assert delegate_custody.emit(canonical, delegate_custody.TERMINAL_OBSERVED, {
            "run_id": "run-cancelled", "task_id": _TASK, "state": "cancelled", "observation_seq": 1,
            "source_ref": {"sha256": "c" * 64}})
    attempt = CommitAttemptRecord(
        ts=utc_now_iso(), commit_message="the interrupted commit", status="reviewing", phase="review",
        task_id=_TASK, repo_key=str(old_checkout), tool_name="commit_reviewed", attempt=1, paid=True,
        late_result_pending=True, root_task_id=_TASK, pre_review_fingerprint="reviewed-binding",
        review_retry_key=_RETRY, review_contract_fingerprint=_CONTRACT, review_owner_pid=_DEAD_OWNER,
        triad_raw_results=[*rows.values(), withheld])
    update_state(canonical, lambda state: state.record_attempt(attempt))
    review_custody._ACTIVE.clear()  # its process ended: a Restart confirms its owner dead
    review_custody._NO_RESEND.clear()
    assert reconcile_review_custody_after_confirmed_process_deaths(canonical, {_DEAD_OWNER})["reconciled"]
    [reconciled] = load_state(canonical).attempts
    after = {row["slot_id"]: row for row in reconciled.triad_raw_results}
    assert after["s-lost"]["failure_code"] == "process_local_review_worker_lost", after  # tokenless: settled lost
    assert all(after[slot]["pending_invocation_id"] for slot in ("s-answer", "s-cancelled", "s-unknown"))
    record_continue(canonical, _TASK, _SUCCESSOR)
    ctx.task_id, ctx.budget_drive_root, ctx.drive_root = _SUCCESSOR, canonical, successor_root
    engine = _Engine(details)
    forbid_review_effects(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
    return SimpleNamespace(ctx=ctx, canonical=canonical, successor_root=successor_root, rows=rows, reason=reason,
                           reconciled=reconciled, engine=engine, old_checkout=old_checkout)


def _facts(result):
    """Each seat's typed facts as read: unavailable or not, unknown, its own verdict, status, operation state, failure
    code, and which of its text fields it shows."""
    return {seat["seat"]: (seat.get("read"), seat.get("unknown"), seat.get("verdict"), seat.get("status"),
                           seat.get("operation_state"), seat.get("failure_code"),
                           sorted({"answer", "verdict_text"} & set(seat))) for seat in result["seats"]}


def test_an_ended_waves_attempt_reads_each_seat_from_what_was_kept_and_hides_no_neighbour(tmp_path, monkeypatch):
    """``_ended_wave``'s attempt, read at $0 by its verified Continue. The answered run is read attach-only: its PASS,
    the canonical text it was read from and, kept beside it, the run's own output named as such. While the engine does
    not answer for the cancelled run, that seat is unread beside the stop this host recorded; once it answers, the
    stop is the seat's receipt, with the engine's summary kept and named as such and its checking copy's failed
    capture named. The seat with no start and the lost API seat stay unknown, never a reviewer's failure, and the
    withheld seat keeps the host's reason. A repeat reads the runs again, one GET each, with the same words and labels,
    and a busy store on one seat hides no neighbour. Nothing is sent, published, recorded or settled."""
    from ouroboros import review_checking
    from ouroboros.review_ledger import recent_records
    from ouroboros.review_state import load_state
    from ouroboros.store import StoreBusy
    from tests._git_review_pipeline_shared import read_seats, review_status_json

    wave = _ended_wave(tmp_path, monkeypatch, {
        "run-answer": {"summary": {"state": "succeeded", "outputConformance": ""},
                       "primaryOutput": {"text": _two_part_answer(), "truncated": False}},
        "run-cancelled": {"summary": {"state": "cancelled"}, "finalSummary": _SUMMARY}})
    ctx, rows, engine = wave.ctx, wave.rows, wave.engine
    engine.unreachable.add("run-cancelled")
    status = review_status_json(ctx)
    [listed] = status["unrecorded_attempts"]
    address = listed["read_attempt"]
    assert address["repo_key"] == str(wave.old_checkout) and not wave.old_checkout.exists()
    assert address["operations"] == sorted(row["operation_id"] for row in rows.values()) and not listed["this_checkout"]
    assert "review_status(read_attempt=" in status["next_step"], status  # read first, before buying a new panel

    first = review_status_json(ctx, read_attempt=address)
    seats = read_seats(first)
    answered, cancelled = seats["s-answer"], seats["s-cancelled"]
    assert (answered["read_from"], answered["verdict"], answered["verdict_method"]) == (
        "attach_only_read", "PASS", "strict"), answered
    assert answered["read_words"]["session_transcript_source"] == "primary_output" and "answer" not in answered
    assert "***REDACTED***" in answered["verdict_text"] and _FAKE_SECRET not in json.dumps(first), answered
    assert cancelled["read"] == "unavailable" and "ConnectionRefusedError" in cancelled["cause"], cancelled
    assert cancelled["run"] == {"run_id": "run-cancelled", "state": "cancelled", "source": "host_record"}, cancelled
    assert not {"outcome", "verdict", "answer", "verdict_text", "saved_words", "read_words", "original_answer"} & set(cancelled)
    lost = (None, True, None, "error", "custody_lost", "review_custody_lost", [])  # no outcome kept: never sent again
    assert [_facts(first)[slot] for slot in ("s-unknown", "s-lost")] == [lost, lost], first
    unsent = seats["s-withheld"]  # never sent: the host's reason is a fact, never the reviewer's reply
    assert (unsent["operation_state"], _facts(first)["s-withheld"][6]) == ("not_dispatched", []), unsent
    assert wave.reason in unsent["reported_cause"] and (first["unknown_seats"], first["unavailable_seats"]) == (2, 1)

    engine.unreachable.clear()  # the engine answers again: the stop is read, and nothing is kept or released
    with monkeypatch.context() as patched:  # a read never captures or releases a seat's checking copy
        patched.setattr(review_checking, "terminal_seat_evidence",
                        lambda *args, **kwargs: pytest.fail("a read of recorded seats touched a checking copy"))
        second = review_status_json(ctx, read_attempt=address)
    cancelled = read_seats(second)["s-cancelled"]
    assert _facts(second)["s-cancelled"] == (None, False, None, "error", "late_settled", "review_run_cancelled", [])
    assert (cancelled["read_from"], cancelled["transport_status"]) == ("attach_only_read", "interrupted")
    assert "run" not in cancelled and (second["unknown_seats"], second["unavailable_seats"]) == (2, 0), second
    assert not {"checking_evidence", "saved_words"} & set(cancelled), cancelled
    assert cancelled["read_words"] == {"session_transcript": _SUMMARY, "session_transcript_source": "final_summary",
                                       "partial": True}, cancelled  # the engine's own summary, named as such
    neighbours = ("s-answer", "s-unknown", "s-lost", "s-withheld")
    assert {slot: _facts(second)[slot] for slot in neighbours} == {slot: _facts(first)[slot] for slot in neighbours}
    assert engine.gets() == ["run-answer", "run-cancelled"] * 2, engine.calls  # nothing kept: each read GETs both
    for root in (wave.canonical, wave.successor_root):  # a read keeps no producer receipt on either drive
        for slot in ("s-answer", "s-cancelled"):
            with pytest.raises(FileNotFoundError):
                read_call_payload(root, task_id=_TASK, call_id=f"{rows[slot]['operation_id']}_response")
    again = review_status_json(ctx, read_attempt=address)  # a repeat reads the runs again, one GET each, same words
    assert _facts(again) == _facts(second)
    assert engine.gets() == ["run-answer", "run-cancelled"] * 3, engine.calls
    assert [read_seats(again)[slot]["read_words"] for slot in ("s-answer", "s-cancelled")] == [
        read_seats(second)[slot]["read_words"] for slot in ("s-answer", "s-cancelled")], again

    from ouroboros import delegate_invocation  # the passive reader's late lookup, not delegate_custody's re-export

    real = delegate_invocation.invocation_record

    def busy(root, token, *args, **kwargs):  # one seat's custody store is contended while its neighbours read
        if token == rows["s-cancelled"]["pending_invocation_id"]:
            raise StoreBusy("custody store busy", reason="contention")
        return real(root, token, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(delegate_invocation, "invocation_record", busy)
        partial = review_status_json(ctx, read_attempt=address)
    contended = read_seats(partial)["s-cancelled"]
    assert contended["read"] == "unavailable" and "StoreBusy" in contended["cause"], contended
    assert contended["operation_id"] == rows["s-cancelled"]["operation_id"] and partial["unavailable_seats"] == 1
    assert {slot: _facts(partial)[slot] for slot in neighbours} == {slot: _facts(second)[slot] for slot in neighbours}
    [still] = load_state(wave.canonical).attempts
    assert still.triad_raw_results == wave.reconciled.triad_raw_results and not still.review_record_id
    assert not load_state(wave.successor_root).attempts and not recent_records(wave.canonical, _TASK)


def test_a_read_shows_what_its_one_engine_get_returned_for_a_seat_no_receipt_settled(tmp_path, monkeypatch):
    """``_ended_wave`` with no stop recorded by this host, read while one run still runs and the other's output
    cannot be fetched after its GET answered: the running seat stays unknown beside that state, the other unread
    beside the success the GET returned and the failure that followed it. Once the first run has ended, the read
    shows that stop and keeps nothing — the engine's bare stop carries no words, so none are shown — and a store that
    cannot write hides no end it read. Each read makes one GET per run, never a second one to recover a state just
    returned."""
    from ouroboros import observability
    from tests._git_review_pipeline_shared import read_seats, review_status_json

    answer = _two_part_answer()
    wave = _ended_wave(tmp_path, monkeypatch, {
        "run-answer": {"summary": {"state": "succeeded", "outputConformance": ""}, "primaryOutput": {
            "text": answer[:40], "truncated": True, "path": "answer.json", "bytes": len(answer)}},
        "run-cancelled": {"summary": {"state": "running"}}}, stop_seen=False)
    ctx, engine = wave.ctx, wave.engine
    engine.broken.add("run-answer")
    [listed] = review_status_json(ctx)["unrecorded_attempts"]
    address = listed["read_attempt"]

    seats = read_seats(review_status_json(ctx, read_attempt=address))
    running, unfetched = seats["s-cancelled"], seats["s-answer"]
    assert running["unknown"] and running["run"] == {"run_id": "run-cancelled", "state": "running", "source": "engine"}
    assert unfetched["read"] == "unavailable" and unfetched["run"] == {
        "run_id": "run-answer", "state": "succeeded", "source": "engine"}, unfetched
    assert "RuntimeError" in unfetched["cause"] and "ConnectionResetError" in unfetched["cause"], unfetched
    assert engine.gets() == ["run-answer", "run-cancelled"] and ("artifact", "run-answer") in engine.calls

    engine.details["run-cancelled"] = {"summary": {"state": "cancelled"}}
    with monkeypatch.context() as patched:  # a read writes no receipt, so a full store cannot hide the stop it read
        patched.setattr(observability, "persist_call",
                        lambda *args, **kwargs: pytest.fail("a read of recorded seats wrote a call"))
        ended = read_seats(review_status_json(ctx, read_attempt=address))["s-cancelled"]
    assert (ended["read_from"], ended["status"], ended["operation_state"]) == (
        "attach_only_read", "error", "late_settled"), ended
    assert not {"read_words", "saved_words", "run"} & set(ended), ended  # a bare stop carries no words to show
    assert engine.gets() == ["run-answer", "run-cancelled"] * 2, engine.calls


def test_each_seat_shows_its_own_text_and_what_its_receipt_kept_beside_it(tmp_path, monkeypatch):
    """Fictional receipts of one attempt of this task, read twice. A reserved API seat whose receipt kept an unparsed
    reply is unread while that receipt cannot be located now, then shows that reply as its ``answer``; an interrupted
    row's text is the host's ``error``. Seats the gate settled show what each receipt kept beside its canonical text,
    a settled API row's too: a native episode's transcript and the required source it left unread, a session's text
    (its source ``uncertain`` where the receipt records none), a stopped run's partial text or the gap that kept it
    unread. A receipt bound to another roster, one its row names with no assignment to bind it, and one that cannot be
    located now are gaps beside their rows' own outcomes, and no neighbour changes. Nothing is sent or recorded."""
    from ouroboros import observability
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state
    from ouroboros.utils import utc_now_iso
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive, api = _TASK, ctx.drive_root, ReviewRouteKind.API_CHAT
    prose, partial = "No JSON from me: the second return path drops the error.", "Checked the first return so far."
    gap = "RuntimeError: the truncated primary output could not be matched to the size the run reported"
    rows = {"s-api": _seat(drive, ctx.repo_dir, "multi_model_review", "s-api", custody=False, route=api, raw=prose)[0]}
    for slot in ("s-native", "s-session", "s-partial", "s-gap", "s-foreign", "s-noprompt"):
        native = slot == "s-native"
        rows[slot] = _seat(drive, ctx.repo_dir, "multi_model_review", slot, complete=False, custody=not native,
                           route=api if native else ReviewRouteKind.AGENT_SESSION)[0]
    rows["s-noprompt"]["operation_id"] = "op-s-noprompt-kept-no-prompt"  # its prompt write failed, its receipt landed

    def settled(slot, ref, *, stopped=False):  # the row its gate settled, naming the receipt it answered by
        status = "interrupted" if stopped else "responded"
        rows[slot] = {**rows[slot], "status": status, "raw_text": "Error: the run ended cancelled" if stopped else "[]",
                      "operation_state": "late_settled", "late_result_pending": False, "response_ref": ref,
                      **({"failure_code": "review_run_cancelled", "transport_status": "interrupted"} if stopped else {}),
                      "outcome": {"status": status, "parts": ["change"], "answers": {} if stopped else {
                          "change": {"status": "responded", "verdict": "PASS", "findings": []}}}}
    settled("s-native", _receipt(drive, rows["s-native"], "[]", method="light_model_extraction", native_transcript=prose,
                                 native_incomplete="required_source_coverage_incomplete"))
    settled("s-session", _receipt(drive, rows["s-session"], "[]", method="schema", session_transcript='{"findings": []}'))
    settled("s-partial", _receipt(drive, rows["s-partial"], "", stopped=True, session_transcript=partial), stopped=True)
    settled("s-gap", _receipt(drive, rows["s-gap"], "", stopped=True, session_transcript="", session_transcript_gap=gap),
            stopped=True)
    settled("s-foreign", _receipt(drive, rows["s-foreign"], "[]", session_transcript=prose,
                                  binding={**rows["s-foreign"]["recovery_binding"], "roster_hash": "another-roster"}))
    settled("s-noprompt", _receipt(drive, rows["s-noprompt"], "[]", session_transcript=prose))
    host_error = "Error: delegated review run run-stopped ended cancelled"
    rows["s-stopped"] = {"slot_id": "s-stopped", "model_id": "old-review=old-model", "status": "interrupted",
                         "raw_text": host_error, "operation_id": "op-s-stopped", "operation_state": "late_settled",
                         "late_result_pending": False, "transport_status": "interrupted",
                         "failure_code": "review_run_cancelled",
                         "outcome": {"status": "interrupted", "parts": ["change"], "answers": {}}}
    update_state(drive, lambda state: state.record_attempt(CommitAttemptRecord(
        ts=utc_now_iso(), commit_message="the interrupted commit", status="reviewing", phase="review",
        task_id=_TASK, repo_key=make_repo_key(ctx.repo_dir), tool_name="commit_reviewed", attempt=1, paid=True,
        root_task_id=_TASK, pre_review_fingerprint="reviewed-binding", review_retry_key=_RETRY,
        review_contract_fingerprint=_CONTRACT, triad_raw_results=list(rows.values()))))
    forbid_review_effects(monkeypatch)
    [listed] = review_status_json(ctx)["unrecorded_attempts"]
    address = listed["read_attempt"]
    assert listed["this_checkout"] and address["operations"] == sorted(row["operation_id"] for row in rows.values())
    real = observability.read_call_payload

    def packed(drive_root, *, task_id, call_id):  # where two receipts lie cannot be learned now
        if call_id in {"op-s-api_response", "op-s-native_response"}:
            raise EvidenceUnavailable("evidence_unavailable: the evidence index awaits its rebuild", reason="busy")
        return real(drive_root, task_id=task_id, call_id=call_id)
    with monkeypatch.context() as patched:
        patched.setattr(observability, "read_call_payload", packed)
        first = read_seats(review_status_json(ctx, read_attempt=address))
    again = review_status_json(ctx, read_attempt=address)
    seats = read_seats(again)

    unread = first["s-api"]  # its receipt cannot be located now: unavailable, never lost custody or unknown
    assert unread["read"] == "unavailable" and unread["cause"].startswith("EvidenceUnavailable"), unread
    assert not {"unknown", "outcome", "operation_state"} & set(unread), unread
    assert first["s-native"]["saved_words_gap"].startswith("EvidenceUnavailable"), first["s-native"]
    assert "saved_words" not in first["s-native"] and first["s-native"]["verdict_text"] == "[]"  # its row stands
    replied = seats["s-api"]
    assert (replied["answer"], replied["read_from"]) == (prose, "recorded_operation") and "verdict_text" not in replied
    stopped = seats["s-stopped"]  # the host's error, never words; a row that names no receipt adds no gap
    assert (stopped["status"], stopped["error"]) == ("interrupted", host_error), stopped
    assert not {"answer", "verdict_text", "saved_words", "saved_words_gap"} & set(stopped), stopped
    assert {slot: seats[slot].get("saved_words") for slot in ("s-native", "s-session", "s-partial", "s-gap")} == {
        "s-native": {"native_transcript": prose, "native_incomplete": "required_source_coverage_incomplete",
                     "verdict_method": "light_model_extraction"},
        "s-session": {"session_transcript": '{"findings": []}', "session_transcript_source": "uncertain",
                      "verdict_method": "schema"},
        "s-partial": {"session_transcript": partial, "session_transcript_source": "uncertain", "partial": True},
        "s-gap": {"session_transcript_gap": gap, "partial": True}}, seats
    for slot in ("s-native", "s-session", "s-foreign", "s-noprompt"):  # each keeps its row's own canonical text
        assert (seats[slot]["read_from"], seats[slot]["verdict_text"]) == ("attempt_row", "[]"), seats[slot]
    assert "binding mismatch" in seats["s-foreign"]["saved_words_gap"] and "saved_words" not in seats["s-foreign"]
    assert "FileNotFoundError" in seats["s-noprompt"]["saved_words_gap"], seats["s-noprompt"]
    neighbours = ("s-stopped", "s-session", "s-partial", "s-gap", "s-foreign", "s-noprompt")
    assert {slot: first[slot] for slot in neighbours} == {slot: seats[slot] for slot in neighbours}
    assert (again["unknown_seats"], again["unavailable_seats"]) == (0, 0), again


def test_a_packet_receipts_prose_is_the_reviewers_answer_in_its_saved_words(tmp_path, monkeypatch):
    """A pending API packet seat whose producer receipt kept only its prose reply (no transcript, no verdict method):
    the read shows that prose as the reviewer's ``answer`` both as its text and among its receipt's saved words, never
    as a canonical verdict text, and keeps no receipt of its own."""
    from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state
    from ouroboros.utils import utc_now_iso
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    prose = "No JSON from me: the second return path drops the error."
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-packet", custody=False,
                         route=ReviewRouteKind.API_CHAT, raw=prose)
    update_state(drive, lambda state: state.record_attempt(CommitAttemptRecord(
        ts=utc_now_iso(), commit_message="the interrupted commit", status="reviewing", phase="review",
        task_id=_TASK, repo_key=make_repo_key(ctx.repo_dir), tool_name="commit_reviewed", attempt=1, paid=True,
        root_task_id=_TASK, pre_review_fingerprint="reviewed-binding", review_retry_key=_RETRY,
        review_contract_fingerprint=_CONTRACT, triad_raw_results=[row])))
    forbid_review_effects(monkeypatch)
    [listed] = review_status_json(ctx)["unrecorded_attempts"]
    seat = read_seats(review_status_json(ctx, read_attempt=listed["read_attempt"]))["s-packet"]
    assert seat["answer"] == prose and "verdict_text" not in seat, seat
    assert seat["saved_words"] == {"answer": prose}, seat  # the receipt's prose, named as the answer it is


class _PairedEngine(_Engine):
    """``_Engine`` whose catalog announces the earlier-output opt-in (``tests._terminal_answer_pair``): its opt-in
    answer is the same terminal with the run's earlier answer beside the final; for a run in ``late`` that read fails
    for now, a refusal a later read may heal."""

    def __init__(self, details, earlier):
        super().__init__(details)
        self.earlier, self.late = earlier, set()

    def operations(self, *, timeout_sec=None):
        from tests._terminal_answer_pair import ANNOUNCED

        self.calls.append(("catalog",))
        return copy.deepcopy(ANNOUNCED)

    def get_run_with_earlier_output(self, run_id, *, timeout_sec=None):
        from tests._terminal_answer_pair import A_PATH, meta, opted, transient

        self.calls.append(("get_earlier", run_id))
        if run_id in self.late:
            raise transient(f"the earlier answer of {run_id}")
        return opted(self.details[run_id], meta(A_PATH, self.earlier[run_id]))


def test_a_paired_runs_earlier_answer_is_read_beside_its_final_and_a_late_one_is_named(tmp_path, monkeypatch):
    """A delegated seat of an attempt of this task whose run kept an earlier answer (A) beside its final (B), read at
    $0. While the engine cannot serve A now, the read shows the run's success and B with A's gap named beside it; the
    seat stays as recorded, with no verdict, and is never called failed or unanswered. Once A is served, the read shows
    both texts under their own names, B as the session's own output and A beside it, says they yield no verdict without
    inference, and makes no verdict, answer or verdict text of either. A read keeps no receipt and releases no copy, so
    a repeat reads the run again and the verdict stays with the collection that owns the seat."""
    from ouroboros.review_ledger import recent_records
    from ouroboros.review_state import CommitAttemptRecord, load_state, make_repo_key, update_state
    from ouroboros.utils import utc_now_iso
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import A, B, B_PATH, meta

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-pair", complete=False)
    assert delegate_custody.emit(drive, delegate_custody.STARTED, {
        "run_id": "run-pair", "task_id": _TASK, "invocation_id": row["pending_invocation_id"],
        "surface": "multi_model_review"})
    update_state(drive, lambda state: state.record_attempt(CommitAttemptRecord(
        ts=utc_now_iso(), commit_message="the interrupted commit", status="reviewing", phase="review",
        task_id=_TASK, repo_key=make_repo_key(ctx.repo_dir), tool_name="commit_reviewed", attempt=1, paid=True,
        root_task_id=_TASK, pre_review_fingerprint="reviewed-binding", review_retry_key=_RETRY,
        review_contract_fingerprint=_CONTRACT, triad_raw_results=[row])))
    [recorded] = load_state(drive).attempts
    engine = _PairedEngine({"run-pair": {"summary": {"id": "run-pair", "state": "succeeded"}, "lastSeq": 7,
                                         "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": meta(B_PATH, B)}},
                           {"run-pair": A})
    engine.late.add("run-pair")
    forbid_review_effects(monkeypatch)  # no extraction, model call, send, start, record, settlement or publication
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
    [listed] = review_status_json(ctx)["unrecorded_attempts"]
    address = listed["read_attempt"]

    pending = review_status_json(ctx, read_attempt=address)
    owed = read_seats(pending)["s-pair"]
    assert owed["run"] == {"run_id": "run-pair", "state": "succeeded", "source": "engine"}, owed  # the run's end
    assert owed["outcome"].startswith("no verdict yet: its run succeeded") and "failed" not in owed["outcome"], owed
    assert (owed["unknown"], owed["operation_state"], owed["status"]) == (True, "in_flight", "pending"), owed
    assert owed["read_from"] == "recorded_operation" and pending["unknown_seats"] == 1, owed  # nothing settled
    assert not {"verdict", "answer", "verdict_text", "saved_words", "original_answer"} & set(owed), owed
    assert owed["read_words"] == {"session_transcript": B, "session_transcript_source": "primary_output",
                                  "earlier_assistant_output": {"unavailable": "terminal_read_unavailable",
                                                               "retry": "transient"},
                                  "verdict_method": "paired_verdict_unavailable"}, owed  # B shown, A's gap named
    with pytest.raises(FileNotFoundError):  # a read keeps no receipt: the verdict stays with the owning collection
        read_call_payload(drive, task_id=_TASK, call_id=f"{row['operation_id']}_response")
    first = len(engine.calls)

    engine.late.clear()  # the engine serves the earlier answer again
    read = review_status_json(ctx, read_attempt=address)
    pair = read_seats(read)["s-pair"]
    assert (pair["read_from"], pair["status"], pair["unknown"]) == ("attach_only_read", "empty", False), pair
    assert pair["outcome"].startswith("no verdict: its final answer was read beside its earlier answer "), pair
    assert not {"verdict", "answer", "verdict_text", "run", "saved_words", "original_answer"} & set(pair), pair
    assert pair["read_words"] == {"session_transcript": B, "session_transcript_source": "primary_output",
                                  "earlier_assistant_output": {"text": A},
                                  "verdict_method": "paired_verdict_unavailable"}, pair
    assert (read["unknown_seats"], read["unavailable_seats"]) == (0, 0), read
    with pytest.raises(FileNotFoundError):
        read_call_payload(drive, task_id=_TASK, call_id=f"{row['operation_id']}_response")
    assert [call for call in engine.calls[first:] if call != ("handshake",)] == [
        ("get_run", "run-pair"), ("catalog",), ("get_earlier", "run-pair"), ("close",)], engine.calls
    again = read_seats(review_status_json(ctx, read_attempt=address))["s-pair"]
    assert again["read_words"] == pair["read_words"], again  # a repeat reads the run again, the same words
    [still] = load_state(drive).attempts
    assert still.triad_raw_results == recorded.triad_raw_results and not still.review_record_id
    assert not recent_records(drive, _TASK)


def test_a_whole_all_clear_final_keeps_its_verdict_while_its_earlier_answer_is_owed(tmp_path, monkeypatch):
    """A delegated seat whose final is the contract's whole all-clear, read while the engine cannot serve the earlier
    answer beside it: that final alone is the verdict, PASS read strictly as before, with the earlier answer's gap kept
    beside it; the seat is not held back for that answer, and no other read of the run is made."""
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import A, B_PATH, meta

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-clear", complete=False)
    assert delegate_custody.emit(drive, delegate_custody.STARTED, {
        "run_id": "run-clear", "task_id": _TASK, "invocation_id": row["pending_invocation_id"],
        "surface": "multi_model_review"})
    address = _attempt_of(ctx, row)
    engine = _PairedEngine({"run-clear": {"summary": {"id": "run-clear", "state": "succeeded"}, "lastSeq": 7,
                                          "attemptExecution": [{"attemptId": "a01"}],
                                          "primaryOutput": meta(B_PATH, _two_part_answer())}}, {"run-clear": A})
    engine.late.add("run-clear")
    forbid_review_effects(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
    seat = read_seats(review_status_json(ctx, read_attempt=address))["s-clear"]
    assert (seat["verdict"], seat["verdict_method"], seat["read_from"]) == ("PASS", "strict", "attach_only_read"), seat
    assert seat["read_words"]["earlier_assistant_output"] == {"unavailable": "terminal_read_unavailable",
                                                              "retry": "transient"}, seat
    assert not seat["unknown"] and not {"run", "original_answer", "original_answer_gap"} & set(seat), seat
    assert engine.gets() == ["run-clear"], engine.calls


@pytest.mark.parametrize("kept", ["live_checkpoint", "cold_receipt"])
def test_an_answered_seats_late_earlier_answer_is_read_beside_its_unchanged_verdict(tmp_path, monkeypatch, kept):
    """A seat its gate already answered (PASS, read from its whole all-clear final) whose producer receipt kept the
    earlier answer's transient gap beside that final, its row kept as the gate's serializer writes it: no usage, the
    run's invocation named in its binding alone. The final was read by the live reader, which kept its answer
    checkpoint, or by an ordinary cold collection, which keeps none (``review_operation._attach_only_run``): then the
    run's own retained terminal observation holds the final whole and the verified receipt alone names the earlier
    answer owed. Either way the read shows the run's own words beside the unchanged verdict, first with the gap the
    engine still owes, then with the earlier text once the engine serves it. The verdict, the attempt row, the
    producer's receipt and the ledger stay as they were, and this read keeps no receipt of its own."""
    from ouroboros import delegate_collection, delegate_custody_current
    from ouroboros.review_ledger import recent_records
    from ouroboros.review_operation import recorded_review_assignment
    from ouroboros.review_seat_outcome import retain_collected_outcome
    from ouroboros.review_session_custody import full_session_answer, read_session_answer_checkpoint
    from ouroboros.review_state import load_state
    from ouroboros.triad_review import ReviewActorRecord as AttemptRow
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import A, B_PATH, meta

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-answered", complete=False)
    token, run = row["pending_invocation_id"], "run-answered"
    final = _two_part_answer().replace(_FAKE_SECRET, "placeholder")  # nothing to mask: texts compare whole
    assert delegate_custody.emit(drive, delegate_custody.STARTED, {
        "run_id": run, "task_id": _TASK, "invocation_id": token, "surface": "multi_model_review"})
    detail = {"summary": {"id": run, "state": "succeeded"}, "lastSeq": 7,
              "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": meta(B_PATH, final)}
    engine = _PairedEngine({run: detail}, {run: A})
    engine.late.add(run)
    entry = delegate_custody_current.run(drive, run)
    binding = {k: v for k, v in row["recovery_binding"].items() if k != "pending_invocation_id"}
    with monkeypatch.context() as patched:  # the earlier answer is deferred; only the live reader keeps a checkpoint
        patched.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
        text, earlier = full_session_answer(engine, run, detail, checkpoint=(drive, entry, binding)
                                            if kept == "live_checkpoint" else None)
    assert (text, earlier.get("retry")) == (final, "transient"), earlier
    assert (read_session_answer_checkpoint(drive, binding) is None) is (kept == "cold_receipt")
    assert delegate_collection.observe_run(drive, entry, detail)  # the run's terminal, its final whole in it
    request, slot = recorded_review_assignment(drive, task_id=_TASK, surface="multi_model_review", row=row,
                                               retry_key=_RETRY, root_task_id=_TASK, review_contract=_CONTRACT)
    produced = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok", raw_text=final,
                                 usage={"verdict_method": "strict", "delegated_run_id": run, "invocation_id": token},
                                 operation_id=row["operation_id"], operation_state="late_settled",
                                 recovery_binding=row["recovery_binding"])
    assert retain_collected_outcome(drive, request, slot, produced, session_transcript=final,
                                    session_transcript_source="primary_output", earlier_assistant_output=earlier)
    assert produced.outcome["verdict"] == "PASS", produced.outcome  # the final alone, as the gate read it
    answered = AttemptRow(model_id=row["model_id"], status="responded", raw_text=final, slot_id=slot.slot_id,
                          response_ref=produced.response_ref, operation_id=row["operation_id"],
                          operation_state="late_settled", delegated_run_id=run,
                          recovery_binding=row["recovery_binding"], parts=list(produced.outcome["parts"]),
                          answers=dict(produced.outcome["answers"]), outcome=dict(produced.outcome)).to_dict()
    assert "usage" not in answered and not answered["pending_invocation_id"], answered  # the gate's own row shape
    address = _attempt_of(ctx, answered)
    [recorded] = load_state(drive).attempts
    receipt = read_call_payload(drive, task_id=_TASK, call_id=f"{row['operation_id']}_response")
    forbid_review_effects(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])

    owed = read_seats(review_status_json(ctx, read_attempt=address))["s-answered"]
    assert (owed["verdict"], owed["read_from"], owed["verdict_text"]) == ("PASS", "attempt_row", final), owed
    assert owed["saved_words"]["earlier_assistant_output"]["retry"] == "transient", owed  # the receipt's own gap
    assert owed["original_answer"]["text"] == final, owed
    assert owed["original_answer"]["earlier_assistant_output"]["retry"] == "transient", owed
    engine.late.clear()  # the engine serves the earlier answer again; the settled verdict is not revisited
    healed = read_seats(review_status_json(ctx, read_attempt=address))["s-answered"]
    assert (healed["verdict"], healed["read_from"]) == ("PASS", "attempt_row"), healed
    assert healed["original_answer"]["text"] == final, healed
    assert healed["original_answer"]["earlier_assistant_output"]["text"] == A, healed
    [still] = load_state(drive).attempts
    assert still.triad_raw_results == recorded.triad_raw_results and not still.review_record_id
    assert not recent_records(drive, _TASK)
    assert read_call_payload(drive, task_id=_TASK, call_id=f"{row['operation_id']}_response") == receipt


def _cold_collected(tmp_path, monkeypatch, *, end, attempts=True, kept="masked"):
    """An attempt of this task whose delegated seat has only its start on record: no answer checkpoint, no terminal
    observation, no receipt. Its run's final is the contract's whole all-clear, a credential-shaped string in it, its
    one attempt named (none with ``attempts=False``); the engine cannot serve the earlier answer beside it yet. Its
    store masks what it keeps (``kept="masked"``, also under ``"tokenless_row"``: an older row that recorded no
    invocation token, its start found by operation) or keeps it raw (``"keep_raw"``). A $0 read keeps nothing. The
    ordinary cold collector
    (``review_operation.collect_recorded_review_actor``) then reads the run attach-only and keeps the seat's receipt:
    PASS from the final alone, the earlier answer's transient gap beside it. The run's end is kept by the run's own
    poll first (``end="kept_by_its_poll"``) or by no one: this host's store failed writing it (``"store_failed"``) or
    refused it (any other ``end``, as for a receipt that predates any such record). Returns the read's context: the
    attempt's address, the engine, the run, the final and its words as any read shows them (masked), the receipt as
    kept, the attempt as recorded and the GETs made so far."""
    import hashlib

    from ouroboros import delegate_collection, delegate_custody_current
    from ouroboros.redaction import redact_projection
    from ouroboros.review_operation import collect_recorded_review_actor
    from ouroboros.review_state import load_state
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import B_PATH, A, meta

    if kept == "keep_raw":
        monkeypatch.setenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", "1")
    else:
        monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-cold", complete=False)
    token, run, operation = row["pending_invocation_id"], "run-cold", row["operation_id"]
    if kept == "tokenless_row":
        del row["pending_invocation_id"], row["recovery_binding"]["pending_invocation_id"]
    final = _two_part_answer()  # its credential-shaped string is masked wherever its words are kept or shown
    shown = redact_projection({"text": final}).value["text"]
    differs = final != A and shown != final
    assert differs, "SYNTHETIC_FINAL_NOT_MASKED"
    assert delegate_custody.emit(drive, delegate_custody.STARTED, {
        "run_id": run, "task_id": _TASK, "invocation_id": token, "surface": "multi_model_review"})
    detail = {"summary": {"id": run, "state": "succeeded"}, "lastSeq": 7, "primaryOutput": meta(B_PATH, final),
              **({"attemptExecution": [{"attemptId": "a01"}]} if attempts else {})}
    engine = _PairedEngine({run: detail}, {run: A})
    engine.late.add(run)  # only the final can be read now
    address = _attempt_of(ctx, row)
    [recorded] = load_state(drive).attempts
    forbid_review_effects(monkeypatch)  # no extraction, model call, send, start, ledger write or settlement
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
    completed, complete = [], delegate_collection.complete_terminal_facts
    monkeypatch.setattr(delegate_collection, "complete_terminal_facts",  # a remote snapshot: the collector's alone
                        lambda gateway, run_id, detail: completed.append(run_id) or complete(gateway, run_id, detail))

    early = read_seats(review_status_json(ctx, read_attempt=address))["s-cold"]  # a $0 read keeps nothing
    assert (early["verdict"], early["read_from"]) == ("PASS", "attach_only_read"), early
    assert not delegate_custody_current.run(drive, run).terminal_state and not completed, completed
    with pytest.raises(FileNotFoundError):
        read_call_payload(drive, task_id=_TASK, call_id=f"{operation}_response")
    if end == "kept_by_its_poll":
        assert delegate_collection.observe_run(drive, delegate_custody_current.run(drive, run), detail)

    published = []
    with monkeypatch.context() as patched:  # the ordinary collector; the seat it settles is published, recorded here
        patched.setattr("ouroboros.review_seat_outcome.publish_seat_execution",
                        lambda request, slot, actor, usage_ctx, **kw: published.append(actor.operation_id))
        if end != "kept_by_its_poll":  # the store keeps no end of the run: it refuses it, or its write fails
            patched.setattr("ouroboros.delegate_collection.observe_run", _unkept_end(end))
        collected = collect_recorded_review_actor(drive, task_id=_TASK, surface="multi_model_review", row=row,
                                                  retry_key=_RETRY, root_task_id=_TASK, review_contract=_CONTRACT)
    assert (collected["operation_state"], collected["outcome"]["verdict"]) == ("late_settled", "PASS"), collected
    assert published == [operation] and completed == [run], completed
    kept_receipt = read_call_payload(drive, task_id=_TASK, call_id=f"{operation}_response")
    _manifest, payload, _refs = kept_receipt
    gap = {"unavailable": "terminal_read_unavailable", "retry": "transient"}
    as_stored = payload["message"]["session_transcript"] == (final if kept == "keep_raw" else shown)
    assert as_stored and payload["message"]["earlier_assistant_output"] == gap, "COLD_RECEIPT_NOT_AS_ITS_STORE_KEEPS"
    assert payload["usage"]["verdict_provenance"]["raw_transcript_sha256"] == hashlib.sha256(final.encode()).hexdigest()
    assert payload["usage"]["verdict_method"] == "strict", payload["usage"]
    gets = engine.gets()
    assert gets == [run, run], engine.calls  # one GET by the read, one by the collector
    return SimpleNamespace(ctx=ctx, drive=drive, address=address, engine=engine, run=run, token=token, final=final,
                           shown=shown, kept=kept_receipt, recorded=recorded, gets=gets, gap=gap, operation=operation)


def _unkept_end(end):
    """``delegate_collection.observe_run`` as this host's store answers it when it keeps no end of a run."""
    def observe_run(*_args, **_kwargs):
        if end == "store_failed":
            raise OSError("the run's end could not be written")
        return False  # refused: nothing kept, nothing raised
    return observe_run


@pytest.mark.parametrize("end, kept", [
    *((end, kept) for end in ("kept_by_its_poll", "not_recorded", "store_failed", "previewed")
      for kept in ("masked", "keep_raw")), ("not_recorded", "tokenless_row")])
def test_a_cold_collections_late_earlier_answer_is_read_beside_its_verdict(tmp_path, monkeypatch, end, kept):
    """A seat its ordinary cold collection settled (``_cold_collected``). Read again, it keeps that verdict and shows
    its run's final with the earlier answer's gap still owed; once the engine serves the earlier answer, the read shows
    it as the earlier answer and the final as the final, verdict unchanged, whether its store masked the receipt's
    words or kept them raw, and for a row that recorded no token by the one its verified receipt bound. Where no end of
    the run is kept, each read makes the one GET of that run its receipt names, matched to the final its receipt
    measured, and keeps nothing of it; a GET that now reports only a preview of
    that final (``"previewed"``, no end kept) has the final read whole by the strict artifact check first. Each read
    asks the earlier answer once, after the final. Nothing is sent, started or asked of a model, and the attempt row,
    the receipt and the ledger stay as they were."""
    from ouroboros import delegate_custody_current
    from ouroboros.review_ledger import recent_records
    from ouroboros.review_state import load_state
    from tests._git_review_pipeline_shared import read_seats, review_status_json
    from tests._terminal_answer_pair import B_PATH, A, meta

    cold = _cold_collected(tmp_path, monkeypatch, end=end, kept=kept)
    ctx, drive, engine, run, final, shown = cold.ctx, cold.drive, cold.engine, cold.run, cold.final, cold.shown
    if end == "previewed":  # the engine now reports a preview of that final; its file serves the final whole
        engine.details[run]["primaryOutput"] = meta(B_PATH, final, preview=final[:48])
        engine.get_run_artifact = lambda run_id, path, timeout_sec=None: (
            engine.calls.append(("artifact", run_id, path)), final.encode("utf-8"))[1]
    first = len(engine.calls)
    owed = read_seats(review_status_json(ctx, read_attempt=cold.address))["s-cold"]  # checked after the witness
    engine.late.clear()  # the engine serves the earlier answer; the settled verdict is not revisited
    second = len(engine.calls)
    healed = read_seats(review_status_json(ctx, read_attempt=cold.address))["s-cold"]
    words = healed.get("original_answer") or {}
    pair_shown = (words.get("earlier_assistant_output") or {}).get("text") == A and words.get("text") == shown
    assert pair_shown, "COLD_COLLECTION_EARLIER_REPORT_NOT_SHOWN"  # the earlier answer and the final, each its name

    assert (healed["verdict"], healed["read_from"]) == ("PASS", "attach_only_observation"), healed  # unchanged
    assert healed["saved_words"]["session_transcript"] == shown, healed
    assert read_call_payload(drive, task_id=_TASK, call_id=f"{cold.operation}_response") == cold.kept  # as kept
    assert {call[0] for call in engine.calls} <= {"handshake", "get_run", "catalog", "get_earlier", "artifact", "close"}
    # no model submit; the end kept here spares the reads a GET, and with none each read GETs its run once
    assert engine.gets() == cold.gets + ([] if end == "kept_by_its_poll" else [run, run]), engine.calls
    [still] = load_state(drive).attempts
    assert still.triad_raw_results == cold.recorded.triad_raw_results and not still.review_record_id
    assert not recent_records(drive, _TASK)
    ended = delegate_custody_current.run(drive, run)  # the end its poll kept, or none: no read keeps one
    assert ended.invocation_id == cold.token and bool(ended.terminal_source) is (end == "kept_by_its_poll"), ended
    assert ended.terminal_state == ("succeeded" if end == "kept_by_its_poll" else ""), ended
    assert (owed["verdict"], owed["read_from"]) == ("PASS", "attach_only_observation"), owed
    assert owed["saved_words"]["earlier_assistant_output"] == cold.gap, owed  # the receipt's own gap
    assert "original_answer_gap" not in owed and owed["original_answer"]["text"] == shown, owed
    assert owed["original_answer"]["earlier_assistant_output"]["retry"] == "transient", owed
    for calls in (engine.calls[first:second], engine.calls[second:]):  # each read: the final whole, then A once
        assert [call[0] for call in calls if call[0] in ("artifact", "get_earlier")] == (
            ["artifact"] if end == "previewed" else []) + ["get_earlier"], calls
    for seat in (owed, healed):  # the final as the engine delivered it: inline, or its whole file (by its size)
        assert seat["original_answer"]["checked_by"] == ("size" if end == "previewed" else "untruncated"), seat


@pytest.mark.parametrize("now", ["another_final", "same_mask_other_value", "another_attempt", "engine_unreachable",
                                 "unnamed", "attempts_never_known"])
def test_a_cold_receipts_run_that_now_shows_otherwise_leaves_its_saved_words_and_gap(tmp_path, monkeypatch, now):
    """A seat its ordinary cold collection settled with no end of its run kept (``_cold_collected``), read while that
    run's one GET shows another final (one whose only change is a value its masking hides alike included: equal masked
    copies prove no identity) or another attempt than its receipt read, names no run or cannot be answered,
    or whose receipt never knew the run's attempts (none is inferred from their absence). The read shows the receipt's
    saved final and its earlier answer's gap as kept, verdict unchanged, and no words of the run as it reads now: no
    original answer and no earlier answer, not even once the engine would serve it."""
    from ouroboros.redaction import redact_projection
    from ouroboros.review_state import load_state
    from tests._git_review_pipeline_shared import read_seats, review_status_json
    from tests._terminal_answer_pair import B_PATH, A, meta

    cold = _cold_collected(tmp_path, monkeypatch, end="not_recorded", attempts=now != "attempts_never_known")
    engine, run = cold.engine, cold.run
    if now == "another_final":
        engine.details[run]["primaryOutput"] = meta(B_PATH, cold.final.replace("no finding", "a later finding"))
    elif now == "same_mask_other_value":
        other = cold.final.replace(_FAKE_SECRET, "ghp_" + "Qw7" * 8)
        same_mask = other != cold.final and redact_projection({"text": other}).value["text"] == cold.shown
        assert same_mask, "OTHER_VALUE_NOT_HIDDEN_BY_THE_SAME_MASK"
        engine.details[run]["primaryOutput"] = meta(B_PATH, other)
    elif now == "another_attempt":
        engine.details[run]["attemptExecution"].append({"attemptId": "a02"})
    elif now == "unnamed":  # no other run named, yet nothing proves this one: no name is no binding
        engine.details[run]["summary"] = {"state": "succeeded"}
    elif now == "engine_unreachable":
        engine.unreachable.add(run)
    engine.late.clear()  # the earlier answer would be served: none of it may show beside the receipt's final
    first = len(engine.calls)
    seat = read_seats(review_status_json(cold.ctx, read_attempt=cold.address))["s-cold"]
    assert "original_answer" not in seat and A not in json.dumps(seat), seat
    assert (seat["verdict"], seat["read_from"]) == ("PASS", "attach_only_observation"), seat
    assert seat["saved_words"]["session_transcript"] == cold.shown, seat
    assert seat["saved_words"]["earlier_assistant_output"] == cold.gap, seat
    assert ("get_earlier", run) not in engine.calls[first:], engine.calls  # its earlier answer is never asked
    assert read_call_payload(cold.drive, task_id=_TASK, call_id=f"{cold.operation}_response") == cold.kept
    [still] = load_state(cold.drive).attempts
    assert still.triad_raw_results == cold.recorded.triad_raw_results and not still.review_record_id


@pytest.mark.parametrize("now, end, copy_kept", [
    (now, end, copy_kept) for now in ("the_same_final", "same_mask_other_value")
    for end in ("not_recorded", "recorded_without_words") for copy_kept in ("readable", "unreadable_now")])
def test_a_cold_collection_of_a_masked_checkpoint_knows_its_final_again_by_its_delivery(tmp_path, monkeypatch, now,
                                                                                         end, copy_kept):
    """The live reader kept the run's answer checkpoint: its final masked (a credential-shaped string in it), the
    delivery the engine served bound beside it before masking, the earlier answer owed. The ordinary cold collector
    then read that masked copy, its verdict PASS from it, and kept its receipt with the earlier answer's gap. No end of
    the run is kept with its words: none is recorded, or its settlement recorded its success alone. Whether that
    checkpoint reads or only it cannot be read now (every receipt and binding on record, no collected resolution kept),
    the run's one GET, bound by that receipt, still serves the final its delivery bound: the read shows the masked final
    as its words, words and spacing as kept, then the earlier answer beside it once the engine serves it, asked once per
    read; verdict, receipt, attempt and the run's record unchanged. A final whose only change is a value the same mask
    hides is no such delivery: the receipt's saved words and gap stand, beside the copy's own words where the run's
    success is recorded, and nothing of the run as it reads now is shown."""
    import hashlib

    from ouroboros import delegate_custody_current, observability
    from ouroboros.redaction import redact_projection
    from ouroboros.review_ledger import recent_records
    from ouroboros.review_operation import collect_recorded_review_actor
    from ouroboros.review_session_custody import _SESSION_ANSWER, full_session_answer, read_session_answer_checkpoint
    from ouroboros.review_state import load_state
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import A, B_PATH, meta

    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-kept", complete=False)
    token, run, operation = row["pending_invocation_id"], "run-kept", row["operation_id"]
    final = _two_part_answer().replace('"reason": "', '"reason":  "')  # its spacing is part of its words
    shown = redact_projection({"text": final}).value["text"]
    assert shown != final and "  " in shown, "SYNTHETIC_FINAL_NOT_MASKED"
    assert delegate_custody.emit(drive, delegate_custody.STARTED, {
        "run_id": run, "task_id": _TASK, "invocation_id": token, "surface": "multi_model_review"})
    detail = {"summary": {"id": run, "state": "succeeded"}, "lastSeq": 7,
              "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": meta(B_PATH, final)}
    engine = _PairedEngine({run: detail}, {run: A})
    engine.late.add(run)  # only the final can be read now
    binding = {k: v for k, v in row["recovery_binding"].items() if k != "pending_invocation_id"}
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
    text, earlier = full_session_answer(engine, run, detail,  # the live reader, the real checkpoint writer
                                        checkpoint=(drive, delegate_custody_current.run(drive, run), binding))
    assert (text, earlier.get("retry")) == (final, "transient"), earlier
    assert read_session_answer_checkpoint(drive, binding)["text"] == shown
    address = _attempt_of(ctx, row)
    [recorded] = load_state(drive).attempts
    forbid_review_effects(monkeypatch)  # no extraction, model call, send, start, ledger write or settlement
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
    with monkeypatch.context() as patched:  # the ordinary collector; the store keeps no end of the run
        patched.setattr("ouroboros.review_seat_outcome.publish_seat_execution", lambda *_a, **_k: None)
        patched.setattr("ouroboros.delegate_collection.observe_run", _unkept_end("not_recorded"))
        collected = collect_recorded_review_actor(drive, task_id=_TASK, surface="multi_model_review", row=row,
                                                  retry_key=_RETRY, root_task_id=_TASK, review_contract=_CONTRACT)
    assert (collected["operation_state"], collected["outcome"]["verdict"]) == ("late_settled", "PASS"), collected
    kept = read_call_payload(drive, task_id=_TASK, call_id=f"{operation}_response")
    message, usage = kept[1]["message"], kept[1]["usage"]
    gap = {"unavailable": "terminal_read_unavailable", "retry": "transient"}
    assert (message["session_transcript"], message["earlier_assistant_output"]) == (shown, gap), message
    # the verdict's own text is the checkpoint's masked copy, and its provenance measures that copy
    assert usage["verdict_provenance"]["raw_transcript_sha256"] == hashlib.sha256(shown.encode()).hexdigest()
    assert not delegate_custody_current.run(drive, run).terminal_state
    if end == "recorded_without_words":  # its settlement records the run's success; its words are kept nowhere
        assert delegate_custody.emit(drive, delegate_custody.SETTLED, {"run_id": run, "task_id": _TASK,
                                                                         "state": "succeeded"})
    ended = delegate_custody_current.run(drive, run)
    run_record = (ended.terminal_state, ended.terminal_source)
    assert run_record == ("succeeded" if end == "recorded_without_words" else "", {}), ended
    if now == "same_mask_other_value":
        other = final.replace(_FAKE_SECRET, "ghp_" + "Qw7" * 8)
        assert other != final and redact_projection({"text": other}).value["text"] == shown, "NOT_THE_SAME_MASK"
        engine.details[run]["primaryOutput"] = meta(B_PATH, other)
    if copy_kept == "unreadable_now":
        real_read = observability.read_call_payload

        def checkpoint_unavailable(root, *, task_id, call_id, **kwargs):  # this one source only, for now
            if call_id.endswith(f"_{_SESSION_ANSWER}"):
                raise FileNotFoundError(call_id)
            return real_read(root, task_id=task_id, call_id=call_id, **kwargs)

        monkeypatch.setattr(observability, "read_call_payload", checkpoint_unavailable)
    copy_text = (read_session_answer_checkpoint(drive, binding) or {}).get("text")
    assert copy_text == (shown if copy_kept == "readable" else None), copy_text
    first = len(engine.calls)
    owed = read_seats(review_status_json(ctx, read_attempt=address))["s-kept"]
    engine.late.clear()  # the engine serves the earlier answer; the settled verdict is not revisited
    second = len(engine.calls)
    healed = read_seats(review_status_json(ctx, read_attempt=address))["s-kept"]
    for seat in (owed, healed):
        assert (seat["verdict"], seat["read_from"]) == ("PASS", "attach_only_observation"), seat
        assert seat["saved_words"]["session_transcript"] == shown, seat
    assert read_call_payload(drive, task_id=_TASK, call_id=f"{operation}_response") == kept
    [still] = load_state(drive).attempts
    assert still.triad_raw_results == recorded.triad_raw_results and not still.review_record_id
    assert not recent_records(drive, _TASK)
    ended = delegate_custody_current.run(drive, run)  # no read keeps an end of the run
    assert (ended.terminal_state, ended.terminal_source) == run_record, ended
    if now == "same_mask_other_value":  # equal masked copies prove no identity
        assert A not in json.dumps(healed) and ("get_earlier", run) not in engine.calls[first:], engine.calls
        assert healed["saved_words"]["earlier_assistant_output"] == gap, healed
        if (copy_kept, end) == ("readable", "recorded_without_words"):  # the copy's own words stand, beside its gap
            assert healed["original_answer"]["text"] == shown, healed
            assert healed["original_answer"]["earlier_assistant_output"]["retry"] == "transient", healed
        else:
            assert "original_answer" not in healed, healed
        return
    words = healed.get("original_answer") or {}
    pair_shown = (words.get("earlier_assistant_output") or {}).get("text") == A and words.get("text") == shown
    assert pair_shown, "MASKED_CHECKPOINT_FINAL_NOT_KNOWN_AGAIN"  # the late earlier answer beside the kept final
    assert owed["original_answer"]["text"] == shown, owed
    assert owed["original_answer"]["earlier_assistant_output"]["retry"] == "transient", owed
    assert healed["original_answer"]["checked_by"] == "untruncated", healed
    for calls in (engine.calls[first:second], engine.calls[second:]):  # each read: the run's one GET, then A once
        assert [c[0] for c in calls if c[0] in ("get_run", "get_earlier")] == ["get_run", "get_earlier"], calls
    assert usage["verified_answer"] == {"sha256": hashlib.sha256(final.encode()).hexdigest(), "chars": len(final),
                                        "checked_by": "untruncated"}, usage  # the delivery the checkpoint bound


def _attempt_of(ctx, *rows):
    """The one attempt of this task whose recorded roster is ``rows``, and its ``read_attempt`` address."""
    from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state
    from ouroboros.utils import utc_now_iso
    from tests._git_review_pipeline_shared import review_status_json

    update_state(ctx.drive_root, lambda state: state.record_attempt(CommitAttemptRecord(
        ts=utc_now_iso(), commit_message="the interrupted commit", status="reviewing", phase="review",
        task_id=_TASK, repo_key=make_repo_key(ctx.repo_dir), tool_name="commit_reviewed", attempt=1, paid=True,
        root_task_id=_TASK, pre_review_fingerprint="reviewed-binding", review_retry_key=_RETRY,
        review_contract_fingerprint=_CONTRACT, triad_raw_results=list(rows))))
    [listed] = review_status_json(ctx)["unrecorded_attempts"]
    return listed["read_attempt"]


def test_a_settled_api_seats_receipt_prose_is_its_answer_and_a_host_error_never_is(tmp_path, monkeypatch):
    """Two API seats their gate settled (a PASS beside its canonical text), read at $0: the one whose receipt kept the
    reviewer's prose shows it as its ``answer`` among its saved words, and the one whose receipt is the host's error
    for a stopped run shows none. The read is on its own receipt alone and keeps none."""
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive, api = _TASK, ctx.drive_root, ReviewRouteKind.API_CHAT
    prose = "No JSON from me: the second return path drops the error."
    rows = {}
    for slot, stopped, text in (("s-prose", False, prose), ("s-host", True, "Error: the host could not reach the model")):
        row = _seat(drive, ctx.repo_dir, "multi_model_review", slot, complete=False, custody=False, route=api)[0]
        ref = _receipt(drive, row, text, stopped=stopped)
        rows[slot] = {**row, "status": "responded", "raw_text": "[]", "operation_state": "late_settled",
                      "late_result_pending": False, "response_ref": ref,
                      "outcome": {"status": "responded", "parts": ["change"], "verdict": "PASS", "answers": {
                          "change": {"status": "responded", "verdict": "PASS", "findings": []}}}}
    address = _attempt_of(ctx, *rows.values())
    forbid_review_effects(monkeypatch)
    seats = read_seats(review_status_json(ctx, read_attempt=address))
    assert (seats["s-prose"]["verdict"], seats["s-prose"]["read_from"]) == ("PASS", "attempt_row"), seats["s-prose"]
    assert seats["s-prose"]["saved_words"] == {"answer": prose}, seats["s-prose"]
    assert "answer" not in seats["s-prose"] and seats["s-prose"]["verdict_text"] == "[]"
    assert not {"saved_words", "saved_words_gap", "answer"} & set(seats["s-host"]), seats["s-host"]
    for slot in rows:  # a read keeps no receipt of its own: only the one its producer wrote stands
        assert read_call_payload(drive, task_id=_TASK, call_id=f"op-{slot}_error" if slot == "s-host"
                                 else f"op-{slot}_response")[0]["producer_complete"]


def test_a_reply_that_never_became_a_verdict_keeps_its_runs_own_words(tmp_path, monkeypatch):
    """A delegated seat whose recorded outcome is a ``parse_failure`` with no verdict, whose run ended succeeded
    with a reply the gate could not parse: the read shows that run's retained words as its ``original_answer``, makes
    no verdict of them and keeps no receipt. A seat of an older row that names no route is asked the same way, and so
    is one whose two-part answer, kept as the gate's serializer writes it (its invocation in its binding alone), left
    its coupling question unanswered: its recorded outcome stands beside its run's words."""
    from ouroboros import delegate_collection, delegate_custody_current
    from ouroboros.review_operation import recorded_review_assignment
    from ouroboros.review_seat_outcome import finalize_seat_outcome
    from ouroboros.triad_review import ReviewActorRecord as AttemptRow
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import B, B_PATH, meta

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    rows, seated = {}, {}
    for slot in ("s-unparsed", "s-oldrow", "s-partial"):
        seated[slot], _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", slot, complete=False)
        run = f"run-{slot}"
        assert delegate_custody.emit(drive, delegate_custody.STARTED, {
            "run_id": run, "task_id": _TASK, "invocation_id": seated[slot]["pending_invocation_id"],
            "surface": "multi_model_review"})
        detail = {"summary": {"id": run, "state": "succeeded"}, "lastSeq": 7,
                  "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": meta(B_PATH, B)}
        assert delegate_collection.observe_run(drive, delegate_custody_current.run(drive, run), detail)
        rows[slot] = {**seated[slot], "status": "parse_failure", "operation_state": "late_settled",
                      "late_result_pending": False, "raw_text": B, "outcome": {
                          "status": "parse_failure", "parts": ["change"], "verdict": "", "answers": {}}}
    rows["s-oldrow"].pop("route")  # an older row kept no route: its recorded assignment decides
    partial = seated["s-partial"]
    request, assigned = recorded_review_assignment(drive, task_id=_TASK, surface="multi_model_review", row=partial,
                                                   retry_key=_RETRY, root_task_id=_TASK, review_contract=_CONTRACT)
    spoke = ReviewActorRecord(slot_id="s-partial", model=partial["model_id"], status="ok",
                              raw_text=json.dumps({"change": [], "change_clean": True}),  # no coupling block
                              operation_id=partial["operation_id"], operation_state="late_settled",
                              recovery_binding=partial["recovery_binding"])
    outcome = finalize_seat_outcome(request, assigned, spoke)
    assert (outcome["status"], outcome["verdict"]) == ("responded", "unanswered"), outcome  # one question answered
    rows["s-partial"] = AttemptRow(model_id=partial["model_id"], status="responded", raw_text=spoke.raw_text,
                                   slot_id="s-partial", operation_id=partial["operation_id"],
                                   operation_state="late_settled", recovery_binding=partial["recovery_binding"],
                                   parts=list(outcome["parts"]), answers=dict(outcome["answers"]),
                                   outcome=dict(outcome)).to_dict()
    address = _attempt_of(ctx, *rows.values())
    forbid_review_effects(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: pytest.fail("no engine read is due"))
    seats = read_seats(review_status_json(ctx, read_attempt=address))
    for slot in rows:
        seat = seats[slot]
        assert seat["original_answer"]["text"] == B and not seat["unknown"], seat
        assert seat.get("verdict") == ("unanswered" if slot == "s-partial" else None), seat  # its own outcome stands
        assert "original_answer_gap" not in seat, seat
        with pytest.raises(FileNotFoundError):
            read_call_payload(drive, task_id=_TASK, call_id=f"{rows[slot]['operation_id']}_response")


def test_a_rows_own_full_outcome_stands_beside_a_stale_in_flight_marker(tmp_path, monkeypatch):
    """Rows kept as the gate's serializer writes them, each still marked ``in_flight`` beside its own outcome bound to
    its operation and seat. The full one (PASS on both questions it was asked) is read as kept: its verdict shows, it
    is no unknown seat, its marker is shown as recorded and no collection reads its run. A partial one, its coupling
    question unanswered, is no full outcome however truthy its word: it is collected and read as the open seat it is."""
    from ouroboros import review_operation
    from ouroboros.review_seat_outcome import finalize_seat_outcome
    from ouroboros.triad_review import ReviewActorRecord as AttemptRow
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    rows = {}
    answers = {"s-full": _two_part_answer(), "s-partial": json.dumps({"change": [], "change_clean": True})}
    for slot, answer in answers.items():
        seated, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", slot, complete=False)
        request, assigned = review_operation.recorded_review_assignment(
            drive, task_id=_TASK, surface="multi_model_review", row=seated, retry_key=_RETRY, root_task_id=_TASK,
            review_contract=_CONTRACT)
        outcome = finalize_seat_outcome(request, assigned, ReviewActorRecord(
            slot_id=slot, model=seated["model_id"], status="ok", raw_text=answer, operation_id=seated["operation_id"],
            operation_state="late_settled", recovery_binding=seated["recovery_binding"]))
        rows[slot] = AttemptRow(model_id=seated["model_id"], status="responded", raw_text=answer, slot_id=slot,
                                operation_id=seated["operation_id"], operation_state="in_flight",
                                late_result_pending=True, recovery_binding=seated["recovery_binding"],
                                parts=list(outcome["parts"]), answers=dict(outcome["answers"]),
                                outcome=dict(outcome)).to_dict()
    assert [rows[slot]["outcome"]["verdict"] for slot in rows] == ["PASS", "unanswered"], rows
    address = _attempt_of(ctx, *rows.values())
    forbid_review_effects(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: pytest.fail("no engine read is due"))
    collected, real = [], review_operation.collect_recorded_review_actor

    def collect(*args, row, **kwargs):  # the seats this read collects
        collected.append(row["slot_id"])
        return real(*args, row=row, **kwargs)
    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", collect)
    read = review_status_json(ctx, read_attempt=address)
    full, partial = read_seats(read)["s-full"], read_seats(read)["s-partial"]
    assert (full["verdict"], full["unknown"], full["read_from"]) == ("PASS", False, "attempt_row"), full
    assert (full["outcome"], full["operation_state"]) == ("change PASS; coupling PASS", "in_flight"), full
    assert "run" not in full and full["verdict_text"] and collected == ["s-partial"], collected
    assert partial["unknown"] and "verdict" not in partial and read["unknown_seats"] == 1, partial


def test_a_seat_whose_receipt_cannot_be_located_keeps_the_stop_this_host_recorded(tmp_path, monkeypatch):
    """A delegated seat no receipt settled, whose run this host saw cancelled, read while the evidence index cannot
    say where its receipt lies: the seat is unavailable for that cause beside the stop already recorded, never lost
    custody, a failure or an outcome."""
    from ouroboros import observability
    from ouroboros.evidence_packs import EvidenceUnavailable
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-stopped", complete=False)
    assert delegate_custody.emit(drive, delegate_custody.STARTED, {
        "run_id": "run-stopped", "task_id": _TASK, "invocation_id": row["pending_invocation_id"],
        "surface": "multi_model_review"})
    assert delegate_custody.emit(drive, delegate_custody.TERMINAL_OBSERVED, {
        "run_id": "run-stopped", "task_id": _TASK, "state": "cancelled", "observation_seq": 1,
        "source_ref": {"sha256": "c" * 64}})
    address = _attempt_of(ctx, row)
    forbid_review_effects(monkeypatch)
    real = observability.read_call_payload

    def packed(drive_root, *, task_id, call_id):  # where its receipt lies cannot be learned now
        if call_id == f"{row['operation_id']}_response":
            raise EvidenceUnavailable("evidence_unavailable: the evidence index awaits its rebuild", reason="busy")
        return real(drive_root, task_id=task_id, call_id=call_id)
    monkeypatch.setattr(observability, "read_call_payload", packed)
    seat = read_seats(review_status_json(ctx, read_attempt=address))["s-stopped"]
    assert seat["read"] == "unavailable" and seat["cause"].startswith("EvidenceUnavailable"), seat
    assert seat["run"] == {"run_id": "run-stopped", "state": "cancelled", "source": "host_record"}, seat
    assert not {"unknown", "outcome", "verdict", "answer", "verdict_text", "saved_words"} & set(seat), seat


def test_a_seat_whose_receipt_cannot_be_located_keeps_its_bound_runs_end_and_words(tmp_path, monkeypatch):
    """Delegated seats whose runs succeeded and whose output this host retained, with no answer checkpoint (a restart
    came first), read while the evidence index cannot say where their receipts lie. Each row is kept as the gate's
    serializer writes it: no usage, its run's invocation named in its binding alone. Such a seat stays unavailable for
    the receipt's cause, beside the success this host recorded for its run and that run's own retained words as its
    ``original_answer``, each bound by row, assignment, invocation and run; no verdict is made of them and nothing is
    kept. A row whose own token names another seat's invocation shows neither: only its receipt could attest it."""
    from ouroboros import delegate_collection, delegate_custody_current, observability
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.triad_review import ReviewActorRecord as AttemptRow
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import B, B_PATH, meta

    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    rows, tokens = {}, {}
    for slot in ("s-bound", "s-crossed"):
        row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", slot, complete=False)
        tokens[slot], run = row["pending_invocation_id"], f"run-{slot}"
        assert delegate_custody.emit(drive, delegate_custody.STARTED, {
            "run_id": run, "task_id": _TASK, "invocation_id": tokens[slot], "surface": "multi_model_review"})
        detail = {"summary": {"id": run, "state": "succeeded"}, "lastSeq": 7,
                  "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": meta(B_PATH, B)}
        assert delegate_collection.observe_run(drive, delegate_custody_current.run(drive, run), detail)
        rows[slot] = AttemptRow(model_id=row["model_id"], status="error", slot_id=slot,
                                raw_text="The producer ended without a verdict.", operation_id=row["operation_id"],
                                operation_state="custody_lost", late_result_pending=True,
                                failure_code="review_custody_lost", recovery_binding=row["recovery_binding"]).to_dict()
    assert "usage" not in rows["s-bound"] and not rows["s-bound"]["pending_invocation_id"], rows["s-bound"]
    rows["s-crossed"]["pending_invocation_id"] = tokens["s-bound"]  # its own token disagrees with its binding
    address = _attempt_of(ctx, *rows.values())
    forbid_review_effects(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: pytest.fail("no engine read is due"))
    real = observability.read_call_payload

    def packed(drive_root, *, task_id, call_id):  # where the receipts lie cannot be learned now
        if call_id.endswith(("_response", "_error")):
            raise EvidenceUnavailable("evidence_unavailable: the evidence index awaits its rebuild", reason="busy")
        return real(drive_root, task_id=task_id, call_id=call_id)
    monkeypatch.setattr(observability, "read_call_payload", packed)
    read = review_status_json(ctx, read_attempt=address)
    bound, crossed = read_seats(read)["s-bound"], read_seats(read)["s-crossed"]
    for seat in (bound, crossed):  # each receipt's own cause stays named on its seat
        assert seat["read"] == "unavailable" and seat["cause"].startswith("EvidenceUnavailable"), seat
        assert not {"unknown", "outcome", "verdict", "answer", "verdict_text", "saved_words"} & set(seat), seat
    assert bound["run"] == {"run_id": "run-s-bound", "state": "succeeded", "source": "host_record"}, bound
    words = bound["original_answer"]
    assert (words["text"], words["run_id"], words["invocation_id"]) == (B, "run-s-bound", tokens["s-bound"]), bound
    assert "original_answer_gap" not in bound and read["unavailable_seats"] == 2, read
    assert not {"run", "original_answer"} & set(crossed), crossed
    assert crossed["original_answer_gap"].startswith("EvidenceUnavailable"), crossed
    for slot in rows:  # a read keeps no receipt
        with pytest.raises(FileNotFoundError):
            real(drive, task_id=_TASK, call_id=f"{rows[slot]['operation_id']}_response")


def test_an_older_checkpoint_cold_collection_knows_its_owed_earlier_answer(tmp_path, monkeypatch):
    """An older saved checkpoint with a verified final delivery and no ``earlier_assistant_output`` key, collected
    cold while the earlier report is temporarily unavailable, then read passively once the report turns up. The
    ordinary cold collector keeps no end of the run here, so each read makes the one GET the invocation-bound cold
    receipt binds: the reader honors that receipt's transient debt, verifies the same run/attempts/final delivery,
    and shows the masked final beside the earlier answer without changing the verdict or mutating stored history."""
    import hashlib

    from ouroboros import delegate_custody_current
    from ouroboros.redaction import redact_projection
    from ouroboros.review_ledger import recent_records
    from ouroboros.review_operation import collect_recorded_review_actor
    from ouroboros.review_session_custody import _SESSION_ANSWER, read_session_answer_checkpoint
    from ouroboros.review_state import load_state
    from tests._git_review_pipeline_shared import _make_ctx, forbid_review_effects, read_seats, review_status_json
    from tests._terminal_answer_pair import A, B_PATH, meta

    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    ctx = _make_ctx(tmp_path)
    ctx.task_id, drive = _TASK, ctx.drive_root
    row, _prompt = _seat(drive, ctx.repo_dir, "multi_model_review", "s-old-copy", complete=False)
    token, run, operation = row["pending_invocation_id"], "run-old-copy", row["operation_id"]
    final = _two_part_answer()
    shown = redact_projection({"text": final}).value["text"]
    assert shown != final, "SYNTHETIC_FINAL_NOT_MASKED"
    assert delegate_custody.emit(drive, delegate_custody.STARTED, {
        "run_id": run, "task_id": _TASK, "invocation_id": token, "surface": "multi_model_review"})
    binding = {k: v for k, v in row["recovery_binding"].items() if k != "pending_invocation_id"}
    persist_call(drive, task_id=_TASK, call_id=f"{operation}_{_SESSION_ANSWER}", call_type=_SESSION_ANSWER,
                 keep_raw=False, manifest={"review_operation_binding": binding,
                                           "verified_answer": {"sha256": hashlib.sha256(final.encode()).hexdigest(),
                                                               "chars": len(final), "checked_by": "untruncated"}},
                 payload={"run_id": run, "invocation_id": token, "text": final, "conformance_passed": True})
    saved = read_session_answer_checkpoint(drive, binding)
    assert saved["text"] == shown and "earlier_assistant_output" not in saved and saved["verified_answer"], saved
    detail = {"summary": {"id": run, "state": "succeeded"}, "lastSeq": 7,
              "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": meta(B_PATH, final)}
    engine = _PairedEngine({run: detail}, {run: A})
    engine.late.add(run)
    address = _attempt_of(ctx, row)
    [recorded] = load_state(drive).attempts
    forbid_review_effects(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda: (engine.calls.append(("handshake",)), engine)[1])
    with monkeypatch.context() as patched:  # the ordinary collector as it runs, its seat's publication left out
        patched.setattr("ouroboros.review_seat_outcome.publish_seat_execution", lambda *_a, **_k: None)
        collected = collect_recorded_review_actor(drive, task_id=_TASK, surface="multi_model_review", row=row,
                                                  retry_key=_RETRY, root_task_id=_TASK, review_contract=_CONTRACT)
    assert (collected["operation_state"], collected["outcome"]["verdict"]) == ("late_settled", "PASS"), collected
    kept = read_call_payload(drive, task_id=_TASK, call_id=f"{operation}_response")
    assert kept[1]["message"]["earlier_assistant_output"] == {
        "unavailable": "terminal_read_unavailable", "retry": "transient"}, kept[1]["message"]
    ended = delegate_custody_current.run(drive, run)  # the collector kept its receipt and no end of the run here
    assert (ended.terminal_state, ended.terminal_source) == ("", {}), ended
    first = len(engine.calls)
    owed = read_seats(review_status_json(ctx, read_attempt=address))["s-old-copy"]
    engine.late.clear()
    second = len(engine.calls)
    healed = read_seats(review_status_json(ctx, read_attempt=address))["s-old-copy"]
    words = healed.get("original_answer") or {}
    pair_shown = (words.get("earlier_assistant_output") or {}).get("text") == A and words.get("text") == shown
    assert pair_shown, "OLD_CHECKPOINT_COLD_COLLECTION_EARLIER_REPORT_NOT_SHOWN"
    assert owed["original_answer"]["text"] == shown and owed["original_answer"]["earlier_assistant_output"]["retry"] == "transient"
    assert (healed["verdict"], healed["read_from"]) == ("PASS", "attach_only_observation"), healed
    assert healed["original_answer"]["checked_by"] == "untruncated", healed
    assert read_call_payload(drive, task_id=_TASK, call_id=f"{operation}_response") == kept
    [still] = load_state(drive).attempts
    assert still.triad_raw_results == recorded.triad_raw_results and not still.review_record_id
    assert not recent_records(drive, _TASK)
    assert not delegate_custody_current.run(drive, run).terminal_state
    for calls in (engine.calls[first:second], engine.calls[second:]):
        assert [c[0] for c in calls if c[0] in ("get_run", "get_earlier")] == ["get_run", "get_earlier"], calls
