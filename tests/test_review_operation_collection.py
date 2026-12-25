"""Pure collection of an already-paid review seat, and the exact bytes a task emitted.

Collection branches BEFORE the ordinary runner (``review_operation._collect_pending_row``,
which ``collect_recorded_review_actor`` reaches once the original prompt is proven): exact
producer CAS, a live local worker, or an attach-only read of a proven delegated run, parsed
locally. Spies prove no model call, send, re-post, daemon ensure, cancel or retirement.
The send handler's receipts (``terminal_answer_receipts``) are the only proof of which
answer bytes a task emitted.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import review_operation
from ouroboros.review_execution import ReviewRouteKind
from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request
from ouroboros.task_results import write_task_result
from ouroboros.triad_review import parse_review_findings
from tests._cancel_intents_shared import DeliveryBus

TASK = "collect-root"
# A live array-contract surface: the collector is the same for every surface that
# collects a recorded seat (commit gate, plan review, skill review).
SURFACE = "scope_review"
PASS = json.dumps([{"item": "the reviewed answer", "verdict": "PASS", "severity": "advisory",
                    "reason": "Independent review passes"}])


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


@pytest.fixture
def forbid_effects(monkeypatch):
    """Every path that could buy, send, start, cancel, acknowledge or retire fails loudly."""
    def forbidden(name):
        def fail(*_args, **_kwargs):
            pytest.fail(f"pure collection reached {name}")
        return fail

    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", forbidden("the ordinary runner"))
    monkeypatch.setattr("ouroboros.review_substrate.ReviewCoordinator.run", forbidden("the coordinator"))
    monkeypatch.setattr("ouroboros.llm.LLMClient.chat", forbidden("a model call"))
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", forbidden("daemon ensure/start"))
    monkeypatch.setattr("ouroboros.review_verdict_extraction._extract_verdict_via_light_model",
                        forbidden("Light extraction"))


def _ctx(root):
    return SimpleNamespace(task_id=TASK, task_attempt=1, drive_root=root, budget_drive_root=root,
                           task_metadata={}, pending_events=[], event_queue=queue.Queue())


def _collect(run, root, usage_ctx, controller=None):
    """Collect the run's one recorded seat purely, from its recorded request, roster row
    and frozen actor row: returns the actor row and its typed collection fact."""
    request = ReviewRequest(**copy.deepcopy(run["request"]))
    roster = copy.deepcopy(run["slot_roster"][0])
    slot = ReviewSlot(**{**roster, "route": ReviewRouteKind(roster["route"])})
    actor, fact = review_operation._collect_pending_row(
        root, request, slot, copy.deepcopy(run["actors"][0]), usage_ctx, controller)
    return dataclasses.asdict(actor), fact


def _verdict(actor):
    """The verdict a panel reads from a collected answer."""
    return parse_review_findings(actor["raw_text"])[2]


def _session_run(slot_id="s", operation_id="op-session", controller=None):
    request = ReviewRequest(surface=SURFACE, task_id=TASK, goal="goal", subject="reviewed answer A",
                            evidence={"requirement": "exact"}, retry_key="wave-session")
    slot = ReviewSlot(slot_id=slot_id, model="codex", route=ReviewRouteKind.AGENT_SESSION,
                      session_target="codex")
    return json.loads(json.dumps({
        "request": dataclasses.asdict(request), "slot_roster": [dataclasses.asdict(slot)],
        "actors": [{"slot_id": slot_id, "model": "codex", "status": "error", "operation_id": operation_id,
                    "operation_state": "pending_dispatch", "late_result_pending": True,
                    "usage": {"review_controller": controller or {"pid": _dead_pid(), "session": "gone"}}}]}))


class ObservingGateway:
    """The owned daemon as the collector may see it: reads only."""

    engine_ref = None  # The owned engine carries no remote or work-engine binding.

    def __init__(self, detail, calls):
        self.detail, self.calls = detail, calls

    def get_run(self, run_id, *, timeout_sec=None):
        self.calls.append(("get_run", run_id))
        return self.detail

    def get_run_artifact(self, run_id, path):
        self.calls.append(("artifact", path))
        return b""

    def close(self):
        self.calls.append(("close",))

    def __getattr__(self, name):
        pytest.fail(f"pure collection called gateway.{name}")


def _started(root, *, operation_id="op-session", slot_id="s", run_id="", wire_schema=None, requested_access="", source="", **facts):
    accounting = {"source": source, "route": "codex"} if source else {}
    custody.emit(root, custody.START_REQUESTED, {
        "invocation_id": f"inv-{operation_id}", "task_id": TASK, "operation_id": operation_id, "slot_id": slot_id,
        "surface": SURFACE, "root_task_id": TASK, **accounting, "request": {"prompt": "review", "harnesses": ["codex"],
            **({"access": requested_access} if requested_access else {}),
            **({"outputSchema": wire_schema} if wire_schema is not None else {})}})
    if run_id:
        custody.emit(root, custody.STARTED, {"run_id": run_id, "invocation_id": f"inv-{operation_id}",
                                             "task_id": TASK, "surface": SURFACE, **accounting, **facts})


def _observe(monkeypatch, detail, bounds=None):
    """The owned gateway's reads; ``bounds`` receives each handshake's bound."""
    calls = []

    def handshake(**kwargs):
        calls.append(("handshake",))
        if bounds is not None:
            bounds.append(kwargs.get("timeout_sec"))
        return ObservingGateway(detail, calls)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", handshake)
    return calls


def test_pending_invocation_without_run_is_unknown_and_never_reposted(tmp_path, forbid_effects, monkeypatch):
    calls = _observe(monkeypatch, {})
    _started(tmp_path)
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert actor["operation_state"] == "custody_lost" and "never re-posted" in actor["error"]
    assert fact == "unavailable"
    assert calls == [], "an unbound invocation is never even observed, let alone re-POSTed"
    assert actor["operation_state"] not in {"pending_dispatch", "in_flight"}, "a gap is not a live wait"


def test_absent_start_request_is_unknown_and_only_a_definite_refusal_proves_no_send(tmp_path, forbid_effects, monkeypatch):
    calls = _observe(monkeypatch, {})
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert actor["operation_state"] == "custody_lost" and "cannot prove nothing was sent" in actor["error"]
    assert fact == "unavailable" and calls == [], "absence is never proof"
    # The daemon's own definite refusal of this exact invocation is a positive receipt.
    _started(tmp_path)
    custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": "inv-op-session", "task_id": TASK,
                                                  "definite": True, "error": "route refused"})
    refused, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert refused["operation_state"] == "not_dispatched"
    assert fact == "never_dispatched" and calls == []


def test_an_unverifiable_controller_is_never_presumed_dead(tmp_path, forbid_effects, monkeypatch):
    """A live pid whose birth was never recorded may still be the controller: only
    exact proofs settle its rows; nothing becomes an unknown-outcome gap early."""
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        unverifiable = {"pid": worker.pid, "session": "other"}
        calls = _observe(monkeypatch, {"summary": {"state": "running"}})
        _actor, fact = _collect(_session_run(controller=unverifiable), tmp_path, _ctx(tmp_path))
        assert fact == "deferred" and calls == [], "no start on record: still owed"
        _started(tmp_path, run_id="run-proven")
        _actor, fact = _collect(_session_run(controller=unverifiable), tmp_path, _ctx(tmp_path))
        assert fact == "deferred" and ("get_run", "run-proven") in calls
        api = _session_run(controller=unverifiable)
        api["slot_roster"][0]["route"] = ReviewRouteKind.API_CHAT.value
        api["actors"][0]["operation_id"] = "op-api"
        assert _collect(api, tmp_path, _ctx(tmp_path))[1] == "deferred"
    finally:
        worker.kill()
        worker.wait()


@pytest.mark.parametrize("answer, method", [(PASS, "strict"), ("Looks fine overall, no blocking issues.", "parse_unavailable")])
def test_proven_existing_run_is_read_attach_only_and_parsed_locally(tmp_path, forbid_effects, monkeypatch, answer, method):
    detail = {"summary": {"state": "succeeded", "outputConformance": ""},
              "primaryOutput": {"text": answer, "truncated": False}}
    calls = _observe(monkeypatch, detail)
    _started(tmp_path, run_id="run-live")
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert calls == [("handshake",), ("get_run", "run-live"), ("close",)], \
        "one disclosed protocol handshake, then reads only"
    assert actor["usage"]["collection"] == "attach_only_observation"
    assert actor["usage"]["verdict_method"] == method and actor["raw_text"] == answer, "the answer is kept whole"
    if method == "strict":
        assert _verdict(actor) == "PASS" and fact == "collected"
    else:
        assert actor["parse_status"] == "malformed" and not actor.get("semantic_verdict")
    assert actor["operation_state"] not in {"pending_dispatch", "in_flight"}


@pytest.mark.parametrize("heard,said", [
    ("run", ("author_wrote_to_it", 1)), ("stopped run", ("author_wrote_to_it", 1)), ("human", None), ("unreadable", ("messages_unread", None))])
def test_the_pass_that_collects_a_run_says_its_author_wrote_to_the_reviewer(tmp_path, forbid_effects, monkeypatch, heard, said):
    """An answer read after its author's process died still names the words sent into the run (here prepared, so they may
    have landed) or into the stopped run it continues. My human's own words, which the host carries into a /review, are
    not the author's; a journal that cannot be read is said to be unknown and costs the answer nothing."""
    from ouroboros import delegate_message_store as frames
    from ouroboros.store import StoreBusy

    _observe(monkeypatch, {"summary": {"state": "succeeded"}, "primaryOutput": {"text": PASS, "truncated": False}})
    _started(tmp_path, operation_id="op-stopped", run_id="run-stopped")
    _started(tmp_path, run_id="run-live", continuation_of="run-stopped")
    hears = custody.lookup(tmp_path, TASK, "run-stopped" if heard == "stopped run" else "run-live")[1]
    frames.prepare(_ctx(tmp_path), hears, "starter", "Start with the lock.", "", None,
                   {"address": "row:1@now"} if heard == "human" else None)
    if heard == "unreadable":
        def unreadable(*_args, **_kwargs):
            raise StoreBusy("held", reason="contention")
        monkeypatch.setattr(frames, "store", SimpleNamespace(open_store=unreadable))
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert _verdict(actor) == "PASS" and fact == "collected"
    rows = [(row["reason"], row["author_wrote_to_it"]) for row in actor["usage"]["capability_delta"] if "author_wrote_to_it" in row]
    assert rows == ([said] if said else [])


def test_a_stopped_run_with_unreadable_output_keeps_that_named_gap_through_its_cold_receipt_and_recollection(
        tmp_path, forbid_effects, monkeypatch):
    from ouroboros.observability import read_call_payload

    detail = {"summary": {"state": "failed", "outputConformance": "",
                          "failure": {"code": "credential_pool_exhausted", "safeMessage": "Account limit reached"},
                          "resumable": {"cause": "pool_exhausted", "carriers": ["native"]}},
              "primaryOutput": {"text": "PARTIAL PREVIEW", "truncated": True, "bytes": 4096}}  # no full artifact to verify
    calls = _observe(monkeypatch, detail)
    _started(tmp_path, run_id="run-stopped")
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert fact == "collected" and actor["status"] == "error" and actor["raw_text"] == ""
    assert actor["failure_details"]["resumable"]["cause"] == "pool_exhausted"
    assert actor["operation_state"] != "custody_lost"

    def receipt(row):
        return read_call_payload(tmp_path, task_id=TASK, call_id=row["response_ref"]["call_id"])[1]["message"]
    message = receipt(actor)
    assert message["session_transcript"] == "" and "truncated primary output" in message["session_transcript_gap"], message
    assert "PARTIAL PREVIEW" not in json.dumps(message)  # a head-cut preview is never stored as the output
    observed = list(calls)
    again, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))  # a later process reads that very receipt
    assert fact == "collected" and again["response_ref"]["call_id"] == actor["response_ref"]["call_id"]
    assert receipt(again) == message and calls == observed  # nothing generated, nothing read from the engine again


@pytest.mark.parametrize('telemetry', ['observed', 'access_missing', 'missing', 'duplicate_attempt'])
def test_cold_collection_preserves_only_final_attempt_identity(tmp_path, forbid_effects, monkeypatch, telemetry):
    from ouroboros.review_projection import compact_review_projection

    final = tmp_path / 'run' / 'final'
    final.mkdir(parents=True)
    last = {'attempt_id': 'a02', 'harness_id': 'actual-harness',
            'observed_model': 'actual-model', 'profile_id': 'actual-profile'}
    record = {'run_id': 'wrong' if telemetry == 'wrong_run' else 'run-live', 'final_attempt_id': 'a02',
              'attempts': [{'attempt_id': 'a01', 'harness_id': 'prior-harness', 'observed_model': 'prior-model'}, last]}
    if telemetry == 'duplicate_attempt':
        record['attempts'].append(last)
    if telemetry != 'missing':
        (final / 'telemetry.yaml').write_text(json.dumps(record), encoding='utf-8')
    detail = {'summary': {'state': 'succeeded', 'runDir': str(final.parent), 'model': 'request-echo'},
              'primaryOutput': {'text': PASS, 'truncated': False}}
    if telemetry == 'observed':
        detail['summary']['effectiveAccess'] = 'workspace_write'
    calls = _observe(monkeypatch, detail)
    _started(tmp_path, run_id='run-live', requested_access='readonly')
    run = _session_run()
    run['slot_roster'][0].update(model='codex=requested-model', session_target='codex=requested-model')
    actor, _fact = _collect(run, tmp_path, _ctx(tmp_path))
    usage = actor['usage']
    assert _verdict(actor) == 'PASS'
    expected = telemetry in {'observed', 'access_missing'}
    assert usage['applied_access'] == ('workspace_write' if telemetry == 'observed' else '')
    assert usage['resolved_model'] == ('actual-model' if expected else '')
    assert usage['applied_profile'] == ('actual-profile' if expected else '')
    assert usage['delegated_route'] == ('actual-harness' if expected else '')
    assert usage['observed_attempt'] == ({'attempt_id': 'a02', 'harness_id': 'actual-harness',
                                          'model': 'actual-model', 'profile_id': 'actual-profile'} if expected else {})
    reasons = {delta['reason'] for delta in usage['capability_delta']}
    assert reasons == ({'session_ran_off_pinned_route', 'session_route_resolves_its_own_model'} if expected
                       else {'session_route_observation_unavailable'})
    # The panel projection a task result stores names only the final attempt's facts.
    projected = compact_review_projection([{'request': run['request'], 'actors': [actor]}])['panels'][0]['actors'][0]
    assert projected['model'] == ('actual-model' if expected else '')
    assert projected['executions'] == ([{'kind': 'harness', 'harness_id': 'actual-harness', 'model': 'actual-model'}]
                                       if expected else [{'kind': 'harness'}])
    assert calls == [('handshake',), ('get_run', 'run-live'), ('close',)]


def test_a_run_still_in_flight_stays_deferred_and_is_never_cancelled(tmp_path, forbid_effects, monkeypatch):
    calls = _observe(monkeypatch, {"summary": {"state": "running"}})
    _started(tmp_path, run_id="run-busy")
    run = _session_run()
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert fact == "deferred" and actor["operation_state"] in {"pending_dispatch", "in_flight"}
    assert ("get_run", "run-busy") in calls and not [c for c in calls if c[0] not in {"handshake", "get_run", "close"}]
    assert actor["usage"]["review_controller"] == run["actors"][0]["usage"]["review_controller"]


def test_live_process_controller_keeps_the_row_deferred_without_reading_anything(tmp_path, forbid_effects, monkeypatch):
    from ouroboros.platform_layer import process_start_time

    calls = _observe(monkeypatch, {})
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _started(tmp_path, run_id="run-owned-elsewhere")
        exact = {"pid": worker.pid, "birth": process_start_time(worker.pid), "session": "other"}
        _actor, fact = _collect(_session_run(controller=exact), tmp_path, _ctx(tmp_path))
        _reused, reused_fact = _collect(_session_run(controller={**exact, "birth": "another process"}),
                                        tmp_path, _ctx(tmp_path))
    finally:
        worker.kill()
        worker.wait()
    assert fact == "deferred"
    # Only the reused-pid row (its recorded controller proven gone) was read, attach-only;
    # the live exact controller's row was not touched at all.
    assert calls == [("handshake",), ("get_run", "run-owned-elsewhere"), ("close",)]
    assert reused_fact == "deferred", "the run is still running: deferred, never cancelled"


class _HeldModel:
    def __init__(self):
        self.release, self.calls = threading.Event(), 0

    def chat(self, **_kwargs):
        self.calls += 1
        assert self.release.wait(10)
        return {"content": PASS}, {"prompt_tokens": 1, "completion_tokens": 1}


def _released_panel(root, ctx, model, *, retry_key="wave-cas", subject="reviewed answer A"):
    request = ReviewRequest(surface=SURFACE, task_id=TASK, goal="goal", subject=subject,
                            evidence={"requirement": "exact"}, retry_key=retry_key, drain_deadline=time.monotonic())
    first = run_review_request(request, slots=[ReviewSlot(slot_id="a", model="model/a", timeout_sec=20)],
                               drive_root=root, usage_ctx=ctx, llm=model)
    return json.loads(json.dumps(dataclasses.asdict(first)))


def _settle(model, run):
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK

    model.release.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with _ACTIVE_LOCK:
            if not any(entry.operation_id == run["actors"][0]["operation_id"] for entry in _ACTIVE.values()):
                return
        time.sleep(0.01)
    raise AssertionError("worker did not settle")


def test_exact_cas_collection_crosses_processes_and_a_lost_api_worker_is_unknown(tmp_path, monkeypatch):
    model = _HeldModel()
    write_task_result(tmp_path, TASK, "running", chat_id=3)
    run = _released_panel(tmp_path, _ctx(tmp_path), model)
    assert run["actors"][0]["usage"]["review_controller"]["pid"] > 0, "a still-owed row names its controller"
    _settle(model, run)
    forbidden = pytest.fail
    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", lambda *a, **k: forbidden("runner"))
    # A cold context of another process: the exact producer CAS is the whole answer.
    cold = SimpleNamespace(task_id=TASK, task_attempt=1, drive_root=tmp_path, budget_drive_root=tmp_path, task_metadata={})
    actor, fact = _collect(run, tmp_path, cold)
    assert _verdict(actor) == "PASS" and fact == "collected"
    # An API worker killed with its process left no producer: unknown, never re-sent.
    lost = json.loads(json.dumps(run))
    lost["actors"][0].update(operation_id="op-killed", recovery_binding={})
    lost["actors"][0]["usage"]["review_controller"] = {"pid": _dead_pid(), "session": "gone"}
    gap, _fact = _collect(lost, tmp_path, cold)
    assert gap["operation_state"] == "custody_lost" and "never re-sent" in gap["error"]
    assert model.calls == 1


@pytest.fixture
def fresh_sends(monkeypatch):
    """The send handler's process-local dedupe starts empty for each test."""
    import collections

    from supervisor import events_chat_delivery as chat

    monkeypatch.setattr(chat, "_DELIVERED_MESSAGE_IDS", collections.deque(maxlen=256))


def _send_ctx(root, sends, *, fail=False):
    from ouroboros.utils import append_jsonl

    def send(chat_id, text, **_kwargs):
        if fail:
            from ouroboros.store import StoreError

            refused = StoreError("the answer's room cannot be read now")
            refused.before_room_send = True  # the sender's proven pre-effect refusal; a raw error is an unknown effect
            raise refused
        sends.append((chat_id, text))

    return SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, send_with_budget=send, append_jsonl=append_jsonl)


def _answer_event(text):
    from supervisor.terminal_delivery import delivery_id_for

    return {"type": "send_message", "chat_id": 3, "task_id": TASK, "text": text, "format": "markdown",
            "delivery_id": delivery_id_for(TASK, text)}


@pytest.mark.parametrize("sent", ["answer B", "answer A"])
def test_the_send_receipt_names_the_exact_sent_bytes_and_the_routed_room(tmp_path, monkeypatch, fresh_sends, sent):
    """The real send handler is the producer: owed is not delivered; after the send its
    receipt names the exact text and the ROUTED room, retained in the immutable store."""
    from ouroboros.artifacts import read_actor_source_bytes
    from supervisor import events_chat_delivery as chat
    from supervisor.terminal_delivery import register_pending_delivery, terminal_answer_receipts

    # The mutable result points at A whatever was sent; it is never byte proof.
    write_task_result(tmp_path, TASK, "completed", chat_id=3, result="answer A")
    event = _answer_event(sent)
    assert register_pending_delivery(tmp_path, event)
    owed = terminal_answer_receipts(tmp_path, TASK)
    assert owed["state"] == "owed" and owed["delivered"] == []
    # The task was bound to a project room after admission: the send goes there.
    monkeypatch.setattr(chat, "_bound_project_chat_id", lambda *_args: 42)
    sends = []
    chat._handle_send_message(dict(event), _send_ctx(tmp_path, sends))
    assert sends == [(42, sent)]
    emitted = terminal_answer_receipts(tmp_path, TASK)
    assert emitted["state"] == "delivered" and emitted["owed_delivery_ids"] == []
    receipt = emitted["delivered"][0]
    assert receipt["chat_id"] == 42 and receipt["text_sha256"] == hashlib.sha256(sent.encode()).hexdigest()
    retained = json.loads(read_actor_source_bytes(tmp_path, TASK, receipt["source_ref"]))
    assert (retained["text"], retained["chat_id"], retained["delivery_id"]) == (sent, 42, event["delivery_id"])


def test_an_unconfirmed_or_uncaptured_send_proves_no_bytes_and_a_replay_captures_the_same(tmp_path, monkeypatch,
                                                                                         fresh_sends):
    from supervisor import events_chat_delivery as chat
    from supervisor import terminal_delivery as registry
    from supervisor.terminal_delivery import terminal_answer_receipts

    write_task_result(tmp_path, TASK, "completed", chat_id=3, result="answer B")
    event = _answer_event("answer B")
    registry.register_pending_delivery(tmp_path, event)
    # The send was refused before any effect: nothing is registered, the answer stays owed, the version unknown.
    chat._handle_send_message(dict(event), _send_ctx(tmp_path, [], fail=True))
    assert terminal_answer_receipts(tmp_path, TASK)["state"] == "owed"
    # The send landed but capture failed: retain the exact sent obligation, without proof yet.
    sends = []
    with monkeypatch.context() as patched:
        patched.setattr("ouroboros.artifacts.store_actor_source_bytes",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("store unavailable")))
        chat._handle_send_message(dict(event), _send_ctx(tmp_path, sends))
    fact = terminal_answer_receipts(tmp_path, TASK)
    assert sends == [(3, "answer B")] and not registry.already_delivered(tmp_path, event["delivery_id"])
    assert fact["state"] == "owed" and fact["unverified_delivery_ids"] == []
    outbox = DeliveryBus()
    assert registry.replay_pending_deliveries(tmp_path, event_queue=outbox) == [event["delivery_id"]]
    assert outbox.empty() and sends == [(3, "answer B")], "the duty completes capture without another send"
    captured = terminal_answer_receipts(tmp_path, TASK)
    assert captured["state"] == "delivered"
    assert captured["delivered"][0]["text_sha256"] == hashlib.sha256(b"answer B").hexdigest()
    # An owed row replayed through the ordinary outbox reaches the same handler and receipt.
    other = TASK + "-replayed"
    write_task_result(tmp_path, other, "completed", chat_id=3, result="answer C")
    replay = {**_answer_event("answer C"), "task_id": other,
              "delivery_id": registry.delivery_id_for(other, "answer C")}
    registry.register_pending_delivery(tmp_path, replay)
    monkeypatch.setattr(registry, "_replay_due", lambda _row: True)
    outbox = DeliveryBus()  # replay admits a copy only through the bus's membership
    assert registry.replay_pending_deliveries(tmp_path, event_queue=outbox) == [replay["delivery_id"]]
    chat._handle_send_message(outbox.get_nowait(), _send_ctx(tmp_path, sends))
    replayed = terminal_answer_receipts(tmp_path, other)
    assert replayed["state"] == "delivered"
    assert replayed["delivered"][0]["text_sha256"] == hashlib.sha256(b"answer C").hexdigest()
    assert terminal_answer_receipts(tmp_path, TASK) == captured, "receipts are per task and survive rewrites"


@pytest.mark.parametrize("state,error_count", [("cancelled", 0), ("interrupted", 0), ("failed", 1)])
def test_cold_terminal_loss_keeps_its_type_without_blaming_restart_on_reviewer(
        tmp_path, forbid_effects, monkeypatch, state, error_count):
    from ouroboros.review_execution_projection import review_actor_progress_text
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.observability import read_call_payload

    _observe(monkeypatch, {"summary": {"state": state}})
    _started(tmp_path, run_id="run-ended")
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert fact == "collected" and actor["outcome"]["operation_id"] == "op-session"
    assert read_call_payload(tmp_path, **actor["outcome"]["source_ref"])[0]["producer_complete"]
    events = tmp_path / "logs" / "events.jsonl"
    errors = [json.loads(line) for line in events.read_text().splitlines()
              if json.loads(line).get("type") == "review_model_error"] if events.exists() else []
    assert len(errors) == error_count
    if state in {"cancelled", "interrupted"}:
        from ouroboros.review_substrate import compact_review_projection

        assert actor["failure_code"] == "review_run_cancelled"
        assert actor["transport_status"] == actor["outcome"]["status"] == "interrupted"
        card = compact_review_projection([{"request": {"surface": SURFACE}, "actors": [actor]}])["panels"][0]["actors"][0]
        assert card["transport_status"] == "interrupted" and card["parse_status"] == "unavailable"
        assert not card["semantic_verdict"]
        text = review_actor_progress_text(SURFACE, "finished", ReviewSlot("s", "codex"), ReviewActorRecord(**actor))
        assert "answer may be lost" in text and "didn't answer" not in text
    else:
        assert actor["failure_code"] == "review_run_failed"
        assert actor["transport_status"] == "provider_transport_error"


def test_cold_collection_reads_saved_question_and_never_current_contract(tmp_path, forbid_effects, monkeypatch):
    from ouroboros.observability import persist_call
    from ouroboros import triad_review
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity

    run = _session_run()
    request = ReviewRequest(**run["request"])
    request.policy = {"parts": ["result"], "output_shape": "array"}
    slot = ReviewSlot(**{**run["slot_roster"][0], "route": ReviewRouteKind.AGENT_SESSION})
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=TASK)
    binding = review_operation_binding(request, slot, "op-session")
    persist_call(tmp_path, task_id=TASK, call_id="op-session_prompt", call_type="review_prompt",
                 payload={"request": dataclasses.asdict(request), "slot": dataclasses.asdict(slot)},
                 manifest={"review_operation_binding": binding})
    _started(tmp_path, run_id="run-result")
    _observe(monkeypatch, {"summary": {"state": "succeeded"}, "primaryOutput": {"text": "[]\nNO_FINDINGS"}})
    monkeypatch.setitem(triad_review.REVIEW_OUTPUT_SHAPES,
                        SURFACE, "two_part")
    ctx = _ctx(tmp_path)
    actor = review_operation.collect_recorded_review_actor(tmp_path, task_id=TASK, surface=SURFACE,
        row=run["actors"][0], retry_key=request.retry_key, usage_ctx=ctx)
    assert ctx._last_review_slot_executions["s"]["status"] == "ok"
    assert actor["outcome"]["parts"] == ["result"]
    assert actor["outcome"]["answers"]["result"]["verdict"] == "PASS"
    assert actor["parse_status"] == "valid" and actor["usage"]["collection"] == "attach_only_observation"


class _PairReadingGateway(ObservingGateway):
    """The owned daemon of an engine whose catalog announces the earlier-output opt-in: the collector's reads only."""

    def __init__(self, detail, calls, answer, *, catalog=None, read_error=None):
        from tests._terminal_answer_pair import ANNOUNCED

        super().__init__(detail, calls)
        self.answer, self.catalog, self.read_error = answer, ANNOUNCED if catalog is None else catalog, read_error

    def operations(self, *, timeout_sec=None):
        self.calls.append(("catalog", timeout_sec))
        if isinstance(self.catalog, Exception):
            raise self.catalog
        return copy.deepcopy(self.catalog)

    def get_run_with_earlier_output(self, run_id, *, timeout_sec=None):
        self.calls.append(("get_earlier", run_id, timeout_sec))
        if self.read_error is not None:
            raise self.read_error
        return copy.deepcopy(self.answer)


def _paired_terminal(text, earlier, *, conformance=""):
    from tests._terminal_answer_pair import A_PATH, B_PATH, meta, opted

    detail = {"summary": {"id": "run-live", "state": "succeeded", "outputConformance": conformance}, "lastSeq": 17,
              "attemptExecution": [{"attemptId": "a02"}], "primaryOutput": meta(B_PATH, text)}
    return detail, opted(detail, meta(A_PATH, earlier))


@pytest.mark.parametrize("case", ["legacy", "change", "coupling", "narrative"])
def test_cold_paired_output_uses_only_the_saved_question_without_a_model(tmp_path, forbid_effects, monkeypatch, case):
    from ouroboros.observability import read_call_payload
    from ouroboros.tools.scope_review_contract import COUPLING_QUESTION_IDS

    run_id = "run-live"
    part = "coupling" if case == "coupling" else "change"
    earlier = "The latch is missing (critical)."
    if case == "coupling":
        text = json.dumps([{"item": item, "verdict": "PASS", "reason": "Checked consumer"}
                           for item in COUPLING_QUESTION_IDS])
    else:
        text = "Tests: 14 passed." if case == "narrative" else "[]\nNO_FINDINGS"
    detail, opted = _paired_terminal(text, earlier)
    calls = []
    gateway = (ObservingGateway(detail, calls) if case == "legacy"
               else _PairReadingGateway(detail, calls, opted))
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: gateway)
    _started(tmp_path, run_id=run_id)
    run = _session_run()
    run["request"]["policy"] = {"output_shape": "two_part", "parts": [part]}
    actor, _ = _collect(run, tmp_path, _ctx(tmp_path))
    assert actor["outcome"]["parts"] == [part]
    message = read_call_payload(tmp_path, **actor["outcome"]["source_ref"])[1]["message"]
    assert message["session_transcript"] == text
    if case == "legacy":
        assert calls == [("get_run", run_id), ("close",)]
        assert "earlier_assistant_output" not in message
    else:  # the catalog and the opt-in read take the observation's own bound
        bound = review_operation._OBSERVE_TIMEOUT_SEC
        assert calls == [("get_run", run_id), ("catalog", bound), ("get_earlier", run_id, bound), ("close",)]
        assert message["earlier_assistant_output"] == {"text": earlier}
        assert actor["usage"]["verdict_provenance"]["earlier_transcript_chars"] == len(earlier)
    if case == "narrative":
        assert actor["usage"]["verdict_method"] == "paired_verdict_unavailable"
        assert actor["raw_text"] == "" and not actor["quorum_contribution"]
        # #3813 R3 (b): both texts reach the room, voting nothing; the receipt keeps them in its message alone
        assert actor["usage"]["paired_output"] == {"votes": False, "final": {"text": text}, "earlier": {"text": earlier}}
        assert "paired_output" not in read_call_payload(tmp_path, **actor["outcome"]["source_ref"])[1]["usage"]
    else:
        assert actor["usage"]["verdict_method"] == "strict" and "paired_output" not in actor["usage"]
        assert list(actor["outcome"]["answers"]) == [part]
        assert actor["outcome"]["answers"][part]["verdict"] == "PASS"


@pytest.mark.parametrize("conformance", ["passed", ""])
@pytest.mark.parametrize("schema_sent", [True, False])
@pytest.mark.parametrize(("part", "findings", "expected"), [
    ("result", [], "PASS"),
    ("result", [{"item": "latch", "verdict": "FAIL", "severity": "critical", "reason": "Missing latch"}], "FAIL"),
    ("result", [{"item": "completeness", "verdict": "PASS", "reason": "14 tests passed"}], None),
    ("skill", [{"item": "manifest_schema", "verdict": "FAIL", "severity": "critical", "reason": "Bad type"}], "FAIL"),
    ("skill", [{"item": "test_count", "verdict": "FAIL", "severity": "advisory", "reason": "14 tests passed"}], None),
])
def test_cold_collection_takes_a_schema_conformant_final_beside_an_earlier_answer(
        tmp_path, forbid_effects, monkeypatch, part, findings, expected, conformance, schema_sent):
    """Only exact clean and separately proven blockers count; conformance is not scope."""
    from ouroboros.review_execution import review_session_output_schema

    initial = [{"item": "manifest_schema" if part == "skill" else "completeness", "verdict": "FAIL",
                "severity": "critical", "reason": "The initial report found a defect."}]
    detail, opted = _paired_terminal(json.dumps({"findings": findings}), json.dumps(initial), conformance=conformance)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda **_: _PairReadingGateway(detail, [], opted))
    _started(tmp_path, run_id="run-live", wire_schema=review_session_output_schema(SURFACE, "array") if schema_sent else None)
    run = _session_run()
    run["request"]["policy"] = {"output_shape": "array", "parts": [part]}
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert fact == "collected"
    if expected is None or expected == "PASS" and not schema_sent:
        assert actor["usage"]["verdict_method"] == "paired_verdict_unavailable"
        assert not actor["raw_text"] and not actor["quorum_contribution"]
        assert actor["enforcement_impact"] == "abstains"
    else:
        selected = "paired_final_blocker" if expected == "FAIL" else ("schema" if conformance else "strict")
        assert actor["usage"]["verdict_method"] == selected
        assert actor["quorum_contribution"] and json.loads(actor["raw_text"]) == findings
        answer = actor["outcome"]["answers"][part]
        assert answer["verdict"] == expected
        assert bool(answer.get("findings_incomplete")) == (expected == "FAIL")


@pytest.mark.parametrize("failure", ["catalog", "read"])
def test_a_whole_final_settles_cold_collection_while_its_earlier_answer_cannot_be_read_now(
        tmp_path, forbid_effects, monkeypatch, failure):
    """A final complete for the saved question does not wait for its earlier answer; the gap stays named for later."""
    from ouroboros.observability import read_call_payload
    from tests._terminal_answer_pair import transient

    detail, opted = _paired_terminal('[]', "The latch is missing (critical).")
    gateway = _PairReadingGateway(detail, [], opted, catalog=transient() if failure == "catalog" else None,
                                  read_error=transient() if failure == "read" else None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: gateway)
    _started(tmp_path, run_id="run-live")
    run = _session_run()
    run["request"]["policy"] = {"output_shape": "array", "parts": ["result"]}
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert fact == "collected" and actor["usage"]["verdict_method"] == "strict" and actor["quorum_contribution"]
    message = read_call_payload(tmp_path, **actor["outcome"]["source_ref"])[1]["message"]
    assert message["earlier_assistant_output"]["retry"] == "transient"


@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("part", ["result", "skill", "change"])
def test_cold_b_only_blocker_still_fails_a_settled_wave(tmp_path, forbid_effects, monkeypatch, part, sibling):
    from ouroboros.review_ledger import reduce_verdict
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_seat_outcome import finalize_seat_outcome
    from ouroboros.tools.scope_review_contract import COUPLING_QUESTION_IDS
    from tests._terminal_answer_pair import LATCH, transient

    finding = {**LATCH, "item": "manifest_schema"} if part == "skill" else LATCH
    parts, shape = [part], "array"
    # A PASS row without its reason beside the blocker: the gate's reader counts the FAIL, and so does the pair.
    findings, clean = [finding, *([{"item": "tests", "verdict": "PASS"}] if sibling else [])], []
    if part == "change":
        # Change waves also require an answered coupling question. The other seats provide it;
        # the incomplete seat must not manufacture its own coupling PASS from B.
        parts, shape = ["change", "coupling"], "two_part"
        coupling = [{"item": item, "verdict": "PASS", "reason": "Checked consumer"}
                    for item in COUPLING_QUESTION_IDS]
        findings = {"change": findings, "coupling": coupling}
        clean = {"change": [], "change_clean": True, "coupling": coupling}
    final, paired = _paired_terminal(json.dumps(findings), "Unrelated early report.")
    gateway = _PairReadingGateway(final, [], paired, read_error=transient())
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: gateway)
    _started(tmp_path, run_id="run-live")
    run = _session_run()
    run["request"]["policy"] = {"output_shape": shape, "parts": parts}
    blocker, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert fact == "collected" and blocker["quorum_contribution"]
    assert blocker["outcome"]["answers"][part]["findings_incomplete"] is True
    if part == "change":
        assert blocker["outcome"]["answers"]["coupling"]["status"] == "unanswered"
    request = ReviewRequest(**run["request"])
    rows = []
    for model in ("second/model", "third/model"):
        slot = ReviewSlot(slot_id=model, model=model, route=ReviewRouteKind.AGENT_SESSION)
        seat = ReviewActorRecord(slot_id=model, model=model, status="ok", raw_text=json.dumps(clean), operation_id=model)
        rows.append({**finalize_seat_outcome(request, slot, seat), "seat_id": model})
    rows.append({**blocker["outcome"], "seat_id": blocker["slot_id"]})
    wave = reduce_verdict(rows, pending=False)
    assert sorted(wave["per_row"].values()) == ["FAIL", "PASS", "PASS"]
    assert wave["quorum"]["responded"] == 3
    expected = {"change": "FAIL", "coupling": "PASS"} if part == "change" else {part: "FAIL"}
    assert wave["aggregate"] == "FAIL" and wave["per_question"] == expected


@pytest.mark.parametrize("failure", ["catalog", "read"])
@pytest.mark.parametrize("live_producer", [False, True])
def test_an_earlier_answer_that_cannot_be_read_now_defers_cold_collection_until_it_can(
        tmp_path, forbid_effects, monkeypatch, failure, live_producer):
    """A failed earlier lookup defers judgment but keeps the whole final. The next pass retries the earlier lookup
    before the seat settles, without inferring a verdict."""
    from ouroboros.observability import read_call_payload
    from tests._terminal_answer_pair import transient

    early = "The latch is missing (critical)."
    detail, opted = _paired_terminal("Tests: 14 passed.", early)
    calls = []
    broken = _PairReadingGateway(detail, calls, opted, catalog=transient() if failure == "catalog" else None,
                                 read_error=transient() if failure == "read" else None)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: broken)
    _started(tmp_path, run_id="run-live")
    run = _session_run()
    if live_producer:
        monkeypatch.setattr(review_operation, "controller_state", lambda _identity: "alive")
        row = run["actors"][0]
        row.setdefault("usage", {}).update(earlier_answer_read_pending=True, review_controller={"pid": 1})
    _actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert fact == "deferred" and ("catalog", review_operation._OBSERVE_TIMEOUT_SEC) in calls
    healed = _PairReadingGateway(detail, [], opted)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: healed)
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert fact == "collected" and actor["usage"]["verdict_method"] == "paired_verdict_unavailable"
    assert not actor["quorum_contribution"] and [call[0] for call in healed.calls] == [
        "get_run", "catalog", "get_earlier", "close"]
    message = read_call_payload(tmp_path, **actor["outcome"]["source_ref"])[1]["message"]
    assert message["session_transcript"] == "Tests: 14 passed." and message["earlier_assistant_output"] == {"text": early}


@pytest.mark.parametrize("kept", ["before_the_look", "looked_none"])
def test_a_saved_final_counts_only_once_its_earlier_answer_was_looked_for(tmp_path, forbid_effects, monkeypatch, kept):
    """A checkpoint kept before the earlier answer was looked for proves nothing about it: cold collection takes that
    one read against the run's own terminal before the seat counts. One that records its look reads nothing more."""
    from ouroboros.observability import persist_call
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_seat_outcome import SESSION_ANSWER_CHECKPOINT
    from ouroboros.review_session_custody import delivered_answer

    final = json.dumps([{"item": "completeness", "verdict": "PASS", "severity": "advisory", "reason": "14 tests passed"}])
    detail, opted = _paired_terminal(final, "The latch is missing (critical).")
    calls = []
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda **_: _PairReadingGateway(detail, calls, opted))
    _started(tmp_path, run_id="run-live")
    run = _session_run()
    run["request"]["policy"] = {"output_shape": "array", "parts": ["result"]}
    roster = run["slot_roster"][0]
    slot = ReviewSlot(**{**roster, "route": ReviewRouteKind(roster["route"])})
    binding = review_operation_binding(ReviewRequest(**copy.deepcopy(run["request"])), slot, "op-session")
    persist_call(tmp_path, task_id=TASK, call_id=f"op-session_{SESSION_ANSWER_CHECKPOINT}",
                 call_type=SESSION_ANSWER_CHECKPOINT,
                 keep_raw=False, manifest={"review_operation_binding": binding,
                                           "verified_answer": delivered_answer(detail["primaryOutput"], final)},
                 payload={"run_id": "run-live", "invocation_id": "inv-op-session", "text": final,
                          "conformance_passed": False,
                          **({"earlier_assistant_output": {}} if kept == "looked_none" else {})})
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert fact == "collected"
    if kept == "before_the_look":
        assert ("get_earlier", "run-live", review_operation._OBSERVE_TIMEOUT_SEC) in calls
        assert actor["usage"]["verdict_method"] == "paired_verdict_unavailable" and not actor["quorum_contribution"]
    else:
        assert not [call for call in calls if call[0] in {"catalog", "get_earlier"}]
        assert actor["usage"]["verdict_method"] == "strict" and actor["outcome"]["answers"]["result"]["verdict"] == "PASS"


class _FinalArtifactGateway(ObservingGateway):
    """The owned daemon whose artifact reads of the final do in turn what ``served`` holds: raise the exception there,
    else serve those bytes. It offers no earlier-output read, so any look for the earlier answer fails the test."""

    def __init__(self, detail, calls, served):
        super().__init__(detail, calls)
        self.served = served

    def get_run_artifact(self, run_id, path):
        self.calls.append(("artifact", path))
        outcome = self.served.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.mark.parametrize("heal", ["served", "gone"])
def test_a_stopped_runs_whole_output_stays_owed_while_its_artifact_read_may_still_succeed(
        tmp_path, forbid_effects, monkeypatch, heal):
    """#3813: a cancelled run reported its findings truncated, with a valid artifact path, and the artifact GET timed
    out once. That read stays owed at $0: the seat defers without a receipt, and the next pass keeps the whole findings
    as the stop's transcript. An artifact that can never be read still closes the seat with its named gap."""
    from ouroboros.observability import call_manifest_path, read_call_payload
    from tests._terminal_answer_pair import B_PATH, meta, permanent, transient

    findings = "1. lock.py:2 lacks the latch (critical).\n" + "Other notes stay advisory.\n" * 30
    detail = {"summary": {"state": "cancelled", "outputConformance": "",
                          "failure": {"code": "run_cancelled", "safeMessage": "The run was cancelled"}},
              "primaryOutput": meta(B_PATH, findings, preview=findings[:40])}
    calls = []
    second = findings.encode() if heal == "served" else permanent("the stop's artifact")
    gateway = _FinalArtifactGateway(detail, calls, [transient("the stop's artifact"), second])
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: gateway)
    _started(tmp_path, run_id="run-stopped")
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert fact == review_operation.DEFERRED and actor["operation_state"] not in {"custody_lost", "late_settled"}, actor
    for receipt in ("op-session_response", "op-session_error"):
        assert not call_manifest_path(tmp_path, TASK, receipt).exists(), f"an owed read keeps no {receipt}"
    assert not actor.get("quorum_contribution") and not actor.get("raw_text"), "an owed read votes nothing"
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert fact == "collected" and actor["status"] == "error" and actor["failure_code"] == "review_run_cancelled"
    assert not actor["quorum_contribution"], "a stopped run votes nothing"
    message = read_call_payload(tmp_path, task_id=TASK, call_id=actor["response_ref"]["call_id"])[1]["message"]
    if heal == "served":
        assert message["session_transcript"] == findings and not message.get("session_transcript_gap"), message
    else:
        assert message["session_transcript"] == "" and "truncated primary output" in message["session_transcript_gap"]
    assert [call for call in calls if call[0] == "artifact"] == [("artifact", B_PATH)] * 2


@pytest.mark.parametrize("heal", ["served", "gone"])
def test_an_earlier_only_checkpoint_retries_only_its_final_then_settles_without_a_vote(
        tmp_path, forbid_effects, monkeypatch, heal):
    """#3813 R3 (c): the live reader kept the run's earlier answer whole while its final could not be read then, so its
    checkpoint holds the earlier answer beside the final's gap. Cold collection opens that checkpoint once: while the
    final's read fails for now, the seat defers with only that read owed under the checkpoint's digest, run and
    invocation, and an unchanged pass retries the final alone, neither reopening the checkpoint nor looking for the
    earlier answer again. Once the final reads whole, or can never be read, the seat settles without a combined
    verdict, both texts (or the final's gap) reaching its room masked, voting nothing (base: a manifest without a whole
    final was never pinned, so every pass reopened the checkpoint and its earlier words never reached the room)."""
    from ouroboros import observability
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_seat_outcome import SESSION_ANSWER_CHECKPOINT, delivered_answer, read_session_answer_checkpoint
    from tests._terminal_answer_pair import A_PATH, B_PATH, meta, permanent, transient
    from tests._usage_store_testing import ledger_rows

    early = "The latch is missing (critical)."
    final = "Tests: 14 passed. The fixture keeps auth_token = compute_digest(payload) for later.\n" + "No other notes.\n" * 20
    detail = {"summary": {"id": "run-live", "state": "succeeded", "outputConformance": ""}, "lastSeq": 17,
              "attemptExecution": [{"attemptId": "a02"}], "primaryOutput": meta(B_PATH, final, preview=final[:40])}
    calls = []
    gateway = _FinalArtifactGateway(detail, calls, [transient("the final's artifact"), transient("the final's artifact"),
                                                    final.encode() if heal == "served" else permanent("the final's artifact")])
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **_: gateway)
    _started(tmp_path, run_id="run-live", source=f"review_substrate:{SURFACE}")
    run = _session_run()
    request = ReviewRequest(**copy.deepcopy(run["request"]))
    roster = run["slot_roster"][0]
    slot = ReviewSlot(**{**roster, "route": ReviewRouteKind(roster["route"])})
    binding = review_operation_binding(request, slot, "op-session")
    checkpoint = f"op-session_{SESSION_ANSWER_CHECKPOINT}"
    persist_call(tmp_path, task_id=TASK, call_id=checkpoint, call_type=SESSION_ANSWER_CHECKPOINT, keep_raw=False,
                 manifest={"review_operation_binding": binding, "verified_answer": None,
                           "verified_earlier": delivered_answer(meta(A_PATH, early), early)},
                 payload={"run_id": "run-live", "invocation_id": "inv-op-session", "text": "", "conformance_passed": False,
                          "earlier_assistant_output": {"text": early, "official_final_retry": "transient",
                                                       "official_final_unavailable": "daemon_unreachable: no answer"}})
    digest = read_session_answer_checkpoint(tmp_path, binding, manifest_only=True)["manifest_sha256"]
    opened, read_payload, wait = [], observability.read_call_payload, {}

    def counted(*args, **kwargs):
        opened.append(kwargs.get("call_id"))
        return read_payload(*args, **kwargs)

    monkeypatch.setattr(observability, "read_call_payload", counted)

    def collect():
        opened.clear()
        calls.clear()
        actor, fact = review_operation._collect_pending_row(tmp_path, request, slot, copy.deepcopy(run["actors"][0]),
                                                            _ctx(tmp_path), None, wait=wait)
        return dataclasses.asdict(actor), fact, opened.count(checkpoint), [call[0] for call in calls]

    _actor, fact, opened_checkpoint, reads = collect()
    assert (fact, opened_checkpoint, reads) == ("deferred", 1, ["get_run", "artifact", "close"])
    [booked] = [row for row in ledger_rows(tmp_path) if row["kind"] == "subscription_session"]
    assert wait["final_owed"] == [digest, "run-live", "inv-op-session"] and "earlier_owed" not in wait
    _actor, fact, opened_checkpoint, reads = collect()
    assert (fact, opened_checkpoint, reads) == ("deferred", 0, ["get_run", "artifact", "close"])
    actor, fact, opened_checkpoint, reads = collect()
    assert (fact, opened_checkpoint, reads) == ("collected", 1, ["get_run", "artifact", "close"])
    assert actor["status"] == "empty" and not actor["raw_text"] and not actor["quorum_contribution"]
    kept = actor["usage"]["paired_output"]
    assert kept["votes"] is False and kept["earlier"] == {"text": early}
    if heal == "served":
        assert kept["final"] == {"text": final.replace("compute_digest(payload)", "***REDACTED***")}
    else:
        assert set(kept["final"]) == {"gap"} and kept["final"]["gap"].startswith("http_404")
    assert [row for row in ledger_rows(tmp_path) if row["kind"] == "subscription_session"] == [booked]
    assert "paired_output" not in read_call_payload(tmp_path, **actor["outcome"]["source_ref"])[1]["usage"]


def test_an_unreadable_catalog_never_turns_an_older_engines_answer_into_a_pair(tmp_path, forbid_effects, monkeypatch):
    from tests._terminal_answer_pair import permanent

    detail, opted = _paired_terminal("Looks fine overall, no blocking issues.", "unused")
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda **_: _PairReadingGateway(detail, [], opted, catalog=permanent("the catalog")))
    _started(tmp_path, run_id="run-live")
    actor, fact = _collect(_session_run(), tmp_path, _ctx(tmp_path))
    assert fact == "collected" and actor["usage"]["verdict_method"] == "parse_unavailable"
    assert "earlier_transcript_gap" not in actor["usage"]["verdict_provenance"]


@pytest.mark.parametrize("earlier", [False, True])
def test_an_unreadable_original_receipt_stays_a_retryable_gap_and_is_never_re_read_from_the_session(
        tmp_path, forbid_effects, monkeypatch, earlier):
    """#3418 R5: the original producer receipt exists but does not read now (an I/O error, not a missing file). Its dead
    session worker's finished run is NOT observed: that re-read parses without the original extraction and its cold
    receipt would overwrite the original one. The seat is the typed ``review_outcome_unread`` gap, retried at $0; with an
    earlier answer still pending too. A genuinely absent receipt keeps the existing attach-only observation."""
    from ouroboros.review_operation import UNREAD_OUTCOME

    detail = {"summary": {"state": "succeeded", "outputConformance": ""},
              "primaryOutput": {"text": PASS, "truncated": False}}
    calls, observed = _observe(monkeypatch, detail), []
    real_observe = review_operation._observe_delegated_review
    monkeypatch.setattr(review_operation, "_observe_delegated_review",
                        lambda *args, **kw: (observed.append(args[4]), real_observe(*args, **kw))[1])
    _started(tmp_path, run_id="run-done")
    run = _session_run()
    if earlier:
        run["actors"][0]["usage"]["earlier_answer_read_pending"] = True

    def unreadable(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied", "op-session_response")

    monkeypatch.setattr(review_operation, "recover_review_producer", unreadable)
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert (fact, actor["failure_code"], actor["operation_state"]) == ("unavailable", UNREAD_OUTCOME, "custody_lost")
    assert actor["late_result_pending"] and observed == [] and calls == [], "no session re-read over the original"
    monkeypatch.setattr(review_operation, "recover_review_producer", lambda *_args, **_kwargs: None)  # truly absent
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert observed == ["op-session"] and ("get_run", "run-done") in calls, "a missing receipt still attaches"
    assert actor["failure_code"] != UNREAD_OUTCOME


_NEON_ASKED = {'harness_id': 'agy', 'requested_model': 'family/gemini-4-neon'}  # every engine attempt records its request


@pytest.mark.parametrize('target,attempt,reasons,member', [
    ('agy=family/gemini-4-neon', {**_NEON_ASKED, 'observed_model': 'gemini-4-neon-high',
                                  'processing': {'submittedNative': 'gemini-4-neon-high'}}, set(), 'gemini-4-neon-high'),
    ('agy=family/gemini-4-neon', {**_NEON_ASKED, 'observed_model': 'gemini-4-flash',
                                  'processing': {'submittedNative': 'gemini-4-neon-high'}},
     {'family_member_differs'}, 'gemini-4-neon-high'),
    ('agy=family/gemini-4-neon', {**_NEON_ASKED, 'observed_model': 'gemini-4-neon-high'},
     {'family_member_not_recorded'}, ''),
    # A fallback attempt asked for its own model: submitted and observed agree, the family is still not credited.
    ('agy=family/gemini-4-neon', {**_NEON_ASKED, 'requested_model': 'gemini-4-flash', 'observed_model': 'gemini-4-flash',
                                  'processing': {'submittedNative': 'gemini-4-flash'}},
     {'family_request_differs'}, 'gemini-4-flash'),
    # Ordinary controls: a Claude or Codex receipt's processing mode is never a model.
    ('claude=claude-opus-5-5', {'harness_id': 'claude', 'observed_model': 'claude-opus-5-5',
                                'processing': {'submittedNative': 'fast'}}, set(), ''),
    ('codex=gpt-6-astra', {'harness_id': 'codex', 'observed_model': 'gpt-6-astra',
                           'processing': {'submittedNative': 'priority'}}, set(), ''),
])
def test_cold_collection_compares_a_family_through_its_submitted_member(tmp_path, forbid_effects, monkeypatch,
                                                                        target, attempt, reasons, member):
    final = tmp_path / 'run' / 'final'
    final.mkdir(parents=True)
    (final / 'telemetry.yaml').write_text(json.dumps({'run_id': 'run-live', 'final_attempt_id': 'a01', 'attempts': [
        {'attempt_id': 'a01', 'profile_id': 'p', **attempt}]}), encoding='utf-8')
    detail = {'summary': {'state': 'succeeded', 'runDir': str(final.parent), 'model': target.split('=')[1]},
              'primaryOutput': {'text': PASS, 'truncated': False}}
    _observe(monkeypatch, detail)
    _started(tmp_path, run_id='run-live')
    run = _session_run()
    run['slot_roster'][0].update(model=target, session_target=target)
    actor, _fact = _collect(run, tmp_path, _ctx(tmp_path))
    usage = actor['usage']
    assert usage['observed_attempt'].get('submitted_model', '') == member
    assert usage['resolved_model'] == attempt['observed_model'], 'the raw observation stays the resolved model'
    assert {delta['reason'] for delta in usage['capability_delta']} - {'session_ran_off_pinned_route'} == reasons


# --- the late path's collector: an ended author's wave collected unattended (``review_pause``, K04 late) -----------

def _stopped_detail():
    return {"summary": {"state": "failed", "outputConformance": "",
                        "failure": {"code": "credential_pool_exhausted", "safeMessage": "Account limit reached"}},
            "primaryOutput": {"text": "", "truncated": False}}


def test_an_attach_only_read_of_a_stop_is_bounded_and_the_stop_is_the_seats_outcome(tmp_path, forbid_effects,
                                                                                      monkeypatch):
    """The attach-only read's handshake is bounded like the run read; a stopped run's stop is its seat's outcome, with
    the engine's own words, and nothing joins or starts a run."""
    bounds = []
    calls = _observe(monkeypatch, _stopped_detail(), bounds)
    _started(tmp_path, run_id="run-stopped")
    run = _session_run()
    run["actors"][0]["pending_invocation_id"] = "inv-op-session"  # the stopped run's own start
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert bounds and set(bounds) == {review_operation._OBSERVE_TIMEOUT_SEC}
    assert fact == "collected" and actor["status"] == "error" and actor["reported_cause"]
    assert not [call for call in calls if call[0] not in {"handshake", "get_run", "artifact", "close"}]


def test_only_the_final_after_end_collection_leaves_settings_last_execution_alone(tmp_path, monkeypatch):
    """The after-end pass's final collection (``_left_seats(final=True)``) collects unattended and never overwrites the
    catalog seat's last execution in Settings; the living author's left-wave settle and a Continue successor's attach
    (``_left_seats`` with no live context either) record it, as does a collection with a live context."""
    from ouroboros import review_pause

    run = _session_run()
    request = ReviewRequest(**copy.deepcopy(run["request"]))
    roster = copy.deepcopy(run["slot_roster"][0])
    slot = ReviewSlot(**{**roster, "route": ReviewRouteKind(roster["route"])})
    written = []
    monkeypatch.setattr(review_operation, "recorded_review_assignment", lambda *_a, **_k: (request, slot))
    monkeypatch.setattr(review_operation, "_collect_pending_row", lambda *_a, **_k: (
        review_operation._row_actor(slot, "op-session", run["actors"][0], state="custody_lost", reason="x"),
        review_operation.COLLECTED))
    monkeypatch.setattr("ouroboros.reviewer_slot_config.record_reviewer_slot_executions",
                        lambda *a, **k: written.append(a) or {})
    monkeypatch.setattr("ouroboros.subagent_metric_events.review_execution", lambda *_a, **_k: None)
    record, _published = _left_wave(tmp_path, monkeypatch, [{**run["actors"][0], "operation_state": "in_flight",
                                                             "late_result_pending": True}])
    review_pause._left_seats(record, final=True)
    assert written == []
    review_pause._left_seats(record)
    assert len(written) == 1
    review_operation.collect_recorded_review_actor(tmp_path, task_id=TASK, surface=SURFACE, row=run["actors"][0],
                                                   retry_key="wave-session", usage_ctx=_ctx(tmp_path))
    assert len(written) == 2


def _left_wave(tmp_path, monkeypatch, rows):
    """One ended author's wave of ``rows`` (pending seats), its attempt and roster supplied; every other read and the
    room publication are the real ones on an empty data root, the publication itself captured."""
    from ouroboros import review_pause

    for sub in ("logs", "locks", "state"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    attempt = SimpleNamespace(root_task_id=TASK, review_contract_fingerprint="cf", review_record_id="", attempt=1)
    monkeypatch.setattr(review_pause, "_left_attempt", lambda _record, **_: attempt)
    monkeypatch.setattr(review_pause, "_left_rows", lambda _attempt: [("change", row["slot_id"], row) for row in rows])
    published = []
    monkeypatch.setattr("ouroboros.late_review_marks.publish_late_review",
                        lambda _root, mark: published.append(mark) or SimpleNamespace(status="saved", mark_id="m"))
    record = {"surface": "change", "task_id": TASK, "retry_key": "wave-left", "attempt": 1, "left": "uncollected",
              "drive_root": str(tmp_path), "canonical_root": str(tmp_path)}
    return record, published


def _pending(slot_id):
    return {"slot_id": slot_id, "model_id": "m", "status": "error", "operation_id": f"op-{slot_id}",
            "operation_state": "in_flight", "late_result_pending": True}


def test_stop_is_asked_between_the_seats_of_a_final_collection(tmp_path, monkeypatch):
    """The after-end pass hands Stop to its collector: asked before each seat it would read and once after the last,
    it leaves the wave as it was (``waiting``, its duty owed, nothing published); with no Stop the same wave is read
    whole and published."""
    from ouroboros import review_pause

    record, published = _left_wave(tmp_path, monkeypatch, [_pending("s1"), _pending("s2")])
    read = []
    monkeypatch.setattr("ouroboros.review_operation.collect_recorded_review_actor", lambda _root, **identity: read.append(
        identity["row"]["slot_id"]) or {"status": "ok", "raw_text": "[]", "operation_state": "settled"})
    assert review_pause.ended_left_review(record, stop=lambda: bool(read)) == "waiting"
    assert read == ["s1"] and published == []
    read.clear()
    assert review_pause.ended_left_review(record, stop=lambda: read == ["s1", "s2"]) == "waiting"
    assert read == ["s1", "s2"] and published == [], "Stop asked during the last read: nothing published"
    assert review_pause.ended_left_review(record, stop=lambda: False) == "saved"
    assert read == ["s1", "s2", "s1", "s2"] and len(published) == 1


@pytest.mark.parametrize("failure", ["store_busy", "state_unreadable", "row_gone"])
def test_a_read_that_may_succeed_later_keeps_the_final_duty_owed(tmp_path, monkeypatch, failure):
    """A read of the final collection that may succeed later (the store busy on a later seat, a review-state file that
    cannot be read, read strictly) is ``failed``: the duty stays owed and nothing is published or closed on that gap. A
    definite gap (the state reads and the row really is not there) is told in the mark as before."""
    from ouroboros import review_pause
    from ouroboros.store import StoreBusy

    real_attempt = review_pause._left_attempt
    record, published = _left_wave(tmp_path, monkeypatch, [_pending("s1"), _pending("s2")])
    closed = []
    monkeypatch.setattr("ouroboros.tools.review_change_custody.close_recordless_attempt",
                        lambda *a, **_k: closed.append(a))
    if failure == "store_busy":
        def collect(_root, **identity):
            if identity["row"]["slot_id"] == "s2":
                raise StoreBusy("current store busy: database is locked", reason="contention")
            return {"status": "ok", "raw_text": "[]", "operation_state": "settled"}
        monkeypatch.setattr("ouroboros.review_operation.collect_recorded_review_actor", collect)
    else:
        monkeypatch.setattr(review_pause, "_left_attempt", real_attempt)
        if failure == "state_unreadable":
            (tmp_path / "state" / "advisory_review.json").mkdir()
    status = review_pause.ended_left_review(record)
    if failure == "row_gone":
        assert status == "saved" and "could not be read" in published[0]["lines"][0]
    else:
        assert status == "failed" and published == [] and closed == []


def test_a_seat_saved_on_a_remote_engine_is_final_with_its_cause_and_its_wave_is_delivered(tmp_path, monkeypatch):
    """The recorded-assignment reader does not restore a seat on a named remote engine: the late path's collector types
    that seat lost with that cause, the wave's other seats are read, and the mark names the seat and why."""
    from ouroboros import review_pause

    record, published = _left_wave(tmp_path, monkeypatch, [_pending("s1"), _pending("s2")])
    run = _session_run()
    monkeypatch.setattr("ouroboros.observability.read_call_payload", lambda *_a, **_k: (
        {}, {"request": copy.deepcopy(run["request"]), "slot": {**run["slot_roster"][0], "engine": "vps"}}, {}))
    real = review_operation.collect_recorded_review_actor
    monkeypatch.setattr("ouroboros.review_operation.collect_recorded_review_actor", lambda root, **identity: (
        real(root, **identity) if identity["row"]["slot_id"] == "s1"
        else {"status": "ok", "raw_text": "[]", "operation_state": "settled"}))
    assert review_pause.ended_left_review(record) == "saved" and len(published) == 1
    lines = published[0]["lines"]
    remote = next(line for line in lines if "(seat s1)" in line)
    assert "remote engine" in remote, lines
    assert any("(seat s2)" in line and "outcome unknown" not in line for line in lines), lines


def test_a_final_record_keeps_the_engines_reason_and_a_lost_seats_own_cause(tmp_path):
    """The record seat of a stopped run says what the engine reported, not the generic run-ended text; a seat with no
    retained outcome keeps its own cause beside the author's end."""
    from ouroboros import review_ledger as rl
    from ouroboros import review_pause
    from tests.test_review_ledger import _facts, _raw

    for sub in ("logs", "locks", "state"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    raws = [_raw("s1", "m1"), *(_raw(slot, f"m-{slot}", "pending", operation_state="in_flight", late_result_pending=True)
                                for slot in ("s2", "s3"))]
    record = rl.build_wave_record(_facts(raws, task_id=TASK, pending=True), surface="change", drive_root=tmp_path)
    rl.write_record(tmp_path, record)
    seats = [{"slot_id": "s1", "parts": ["change"], "status": "ok", "operation_state": "settled", "raw_text": "[]"},
             {"slot_id": "s2", "parts": ["change"], "status": "error", "operation_state": "late_settled", "raw_text": "",
              "error": "delegated review run r-2 ended failed", "reported_cause": "Account limit reached"},
             {"slot_id": "s3", "parts": ["change"], "status": "error", "operation_state": "custody_lost",
              "late_result_pending": True, "error": "its start was never bound to a run"}]
    settled = review_pause._settle_left_record({"record_id": record.record_id, "task_id": TASK, "drive_root": str(tmp_path)},
                                               seats, final=True)
    rows = {row["seat_id"]: row for row in settled["rows"]}
    assert rows["s2"]["reported_cause"] == "Account limit reached"
    assert rows["s3"]["reported_cause"] == f"its start was never bound to a run; {review_pause.AUTHOR_ENDED_CAUSE}"


def test_the_seat_outcome_module_stands_without_the_session_custody_it_feeds():
    """The whole-answer collector lives beside the reader it calls (``review_session_custody.full_session_answer``), so
    the dependency runs one way: the outcome module loads without session custody, which imports it."""
    probe = ("import sys, ouroboros.review_seat_outcome as outcome\n"
             "assert 'ouroboros.review_session_custody' not in sys.modules\n"
             "assert not hasattr(outcome, 'collected_session_answer')\n"
             "from ouroboros.review_session_custody import collected_session_answer, full_session_answer\n"
             "assert collected_session_answer.__module__ == full_session_answer.__module__\n")
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
