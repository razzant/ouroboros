"""A delegated reviewer whose start reply was lost after its author left only its own wait:
the engine accepted the run, the host never bound it, and the seat's in-rail retry under the
same key found no daemon, so the seat settled in flight with its token.

The left wave's notifier then read that seat cold. An attach-only read cannot bind an unbound start, but the
seat's own row still names it and its exact request is retained: while its author lives, that author's
collection (``review_reference``) replays the request under its original key and binds the accepted run.
The notifier must leave the record owed instead of settling it as failed with an "author's task ended"
cause; once the author really ended, the same seat settles as unknown under that true cause, also when it
ended after reading that notice (the maintenance pass, once no review operation of the task is live). Only
the engine (idempotent admission, one lost reply) and the daemon's availability are scripted here; the
wave, custody, attempt rows, ledger, notifier and collection are real.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import review_custody, review_operation, review_pause
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.late_review_marks import replay_owed_late_reviews
from ouroboros.owner_mailbox import write_owner_message
from ouroboros.review_ledger import ledger_root, load_record
from ouroboros.review_state import load_state
from ouroboros.task_results import write_task_result
# ClaimEngine uses this fixture's real gateway captured before fake_route replaces it.
from tests._delegated_transport_shared import _rows as _custody_rows
from tests._review_session_route_shared import FakeGateway, _owned_gateway_uses_each_test_transport  # noqa: F401
from tests._review_session_route_shared import fake_route as _fake_route
from tests.test_receptive_commit_review import TASK, _join, _notices, _parent, _produce, _read_mail, until
from tests.test_receptive_commit_review import author as _author
from tests.test_receptive_session_seat_checkpoint import SESSION_ANSWER, _payload, _posts, _review_change, _session_row
from tests.test_receptive_session_seat_checkpoint import session_wave as _session_wave
from tests.test_review_operation_collection import forbid_effects as _forbid_effects

author, fake_route, session_wave, forbid_effects = _author, _fake_route, _session_wave, _forbid_effects
AUTHOR_ENDED = "no retained outcome when its author's task ended"
UNBOUND = "A start was requested but no run was ever bound to it; its outcome stays unknown and it is never re-posted."
# The maintenance pass's report over the one owed left-wave duty.
WAITING = {"settled": 0, "waiting": 1, "retired": 0, "failed": 0}
SETTLED = {"settled": 1, "waiting": 0, "retired": 0, "failed": 0}
NOTHING_OWED = {"settled": 0, "waiting": 0, "retired": 0, "failed": 0}


class _Engine:
    """Run admission as the host sees it: one run per Idempotency-Key, an exact replay answers that run and
    the same key with another body is refused. The first reply is lost after its run was accepted, and the
    daemon then misses the host's next ensure until the test restores it."""

    def __init__(self):
        self.runs, self.posts, self.reply_lost, self.daemon_down = {}, [], False, threading.Event()
        self.on_lost_reply = lambda: None

    def start_run(self, gateway, request, *, idempotency_key=""):
        gateway.start_requests.append(dict(request))
        key, body = str(idempotency_key), json.dumps(request, sort_keys=True, default=str)
        self.posts.append((key, body))
        accepted, run_id = self.runs.setdefault(key, (body, f"run-{len(self.runs) + 1}"))
        if accepted != body:
            raise ClaudexorUnavailable("idempotency_conflict", "same key, another request", status_code=409)
        if not self.reply_lost:
            self.reply_lost = True
            self.daemon_down.set()
            self.on_lost_reply()
            raise ClaudexorUnavailable("daemon_unreachable", "Claudexor control POST /v2/runs failed after 60.000s: "
                                       "ReadTimeout", observation_timeout=True,
                                       observation_reason="observation_read_timeout")
        return {"runId": run_id, "runDir": "/tmp/fake-run"}


@pytest.fixture
def lost_reply(session_wave, monkeypatch):
    from ouroboros import claudexor_daemon
    from ouroboros.gateways import claudexor as gateway_module

    engine = _Engine()
    monkeypatch.setattr(FakeGateway, "start_run", lambda self, request, *, idempotency_key="": engine.start_run(
        self, request, idempotency_key=idempotency_key))

    def ensure():
        if engine.daemon_down.is_set():
            raise ClaudexorUnavailable("daemon_not_answering", "owned daemon process is alive but did not answer "
                                       "in this 20.0s wait; retry joins the same daemon", status_code=503)
        return gateway_module.ClaudexorGateway()
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", ensure)
    real_left_seats = review_pause._left_seats

    def after_release(record, **kw):  # the incident's order: the cold read follows the worker's release
        until(lambda: not review_custody._ACTIVE)
        return real_left_seats(record, **kw)
    monkeypatch.setattr(review_pause, "_left_seats", after_release)
    return session_wave, engine


def _leave(a):
    """The author leaves on mail while the delegated seat still prepares its first launch."""
    first = {}
    thread = _review_change(a, first)
    assert a.reviewer.sent["m1"].wait(60) and a.preparing.wait(60)
    write_owner_message(a.data, "Is the review done?", TASK)
    _join(thread)
    assert first["result"].startswith("An addressed message reached you while the reviewers ran"), first
    return _payload(first["result"])["review_reference"]


def _reissue(a, reference, **arguments):
    again = {}

    def collect():
        from ouroboros.tools.review_change import _handle_review_change
        with _parent(a):
            again["result"] = _handle_review_change(a.ctx, review_reference=reference, **arguments)
    return _produce(a, collect), again


def _seat(a, reference, slot_id="second"):
    record = load_record(ledger_root(a.ctx), reference.get("record_id") or reference["review_record_id"])
    return record, {row["seat_id"]: row for row in record["rows"]}[slot_id]


def test_a_lost_start_reply_stays_owed_until_its_living_author_binds_the_accepted_run(lost_reply):
    a, engine = lost_reply
    reference = _leave(a)
    a.reviewer.release()
    a.release.set()  # the seat starts; the engine accepts the run, its reply is lost and the retry finds no daemon
    [notice] = until(lambda: _notices(a, "change"))
    token = _session_row(a)["pending_invocation_id"]
    assert token and [key for key, _body in engine.posts] == [token], "one accepted start; the notifier sent nothing"
    assert custody.invocation_record(a.data, token)["state"] == "pending"
    record, seat = _seat(a, reference)
    assert record["state"] == "pending", (seat.get("operation_state"), seat.get("reported_cause"))
    assert seat["operation_state"] != "custody_lost"
    assert not any(AUTHOR_ENDED in str(row.get("reported_cause") or "") for row in record["rows"])
    assert notice["text"].startswith("[Review custody]") and "review_reference" in notice["text"], notice["text"]
    # #3418: the free read is read=true; the bare reference may send the start its seat carried, as it does below.
    assert "read=true" in notice["text"] and "may first send a start" in notice["text"], notice["text"]
    assert "no second dispatch" not in notice["text"], notice["text"]

    engine.daemon_down.clear()
    _read_mail(a)
    collector, again = _reissue(a, reference)
    _join(collector)
    collected = _payload(again["result"])
    assert (collected["state"], collected["aggregate"]) == ("settled", "PASS"), again["result"]
    assert [key for key, _body in engine.posts] == [token, token], "only the exact start, under its original key"
    assert len({body for _key, body in engine.posts}) == 1 and list(engine.runs) == [token], "one accepted run"
    bound = custody.invocation_record(a.data, token)
    assert (bound["state"], bound["run_id"]) == ("started", engine.runs[token][1]), "the original run is bound"
    assert SESSION_ANSWER in str(_session_row(a).get("raw_text") or ""), "the original run's late answer collects"
    # #3418: that POST may have begun the paid run, so the collection's own price stays unknown, never a known $0.
    assert collected["cost"] == {"usd": 0.0, "unknown": True}, collected


@pytest.mark.parametrize("paid, read, write_error", [
    (False, False, False), (False, True, False), (True, False, False),
    pytest.param(False, False, True, id="paid-write-failed"),
])
def test_a_collection_that_sends_a_carried_start_pays_its_own_row_once_before_that_post(
        lost_reply, monkeypatch, paid, read, write_error):
    """#3418: collection can be first to send a carried start. It stamps the original reservation
    before the same-key POST; a failed stamp forbids that POST. A read sends nothing and an already
    paid reservation needs no second stamp."""
    from ouroboros import review_state

    a, engine = lost_reply
    reference = _leave(a)
    a.reviewer.release()
    a.release.set()
    until(lambda: _notices(a, "change"))
    token, before = _session_row(a)["pending_invocation_id"], len(load_state(a.data).attempts)
    original = load_state(a.data).attempts[-1]
    assert original.review_record_id == reference["record_id"] and original.paid
    if not paid:
        def unpaid(state):
            state.attempts[-1].paid = False
        review_state.update_state(a.data, unpaid)
    failed_writes = []
    if write_error:
        def refuse(root, **coordinates):
            failed_writes.append((root, coordinates))
            raise OSError("injected paid stamp write failure")
        monkeypatch.setattr(review_state, "mark_review_attempt_paid", refuse)
    start, paid_at_post = engine.start_run, []

    def observed(gateway, request, *, idempotency_key=""):
        paid_at_post.append(load_state(a.data).attempts[-1].paid)
        return start(gateway, request, idempotency_key=idempotency_key)
    engine.start_run = observed
    engine.daemon_down.clear()
    _read_mail(a)
    collector, again = _reissue(a, reference, **({"read": True} if read else {}))
    _join(collector)
    assert _payload(again["result"])["record_id"] == original.review_record_id
    posts = not (read or write_error)
    assert token and [key for key, _body in engine.posts] == [token] * (2 if posts else 1), again["result"]
    assert paid_at_post == ([True] if posts else []), "the row is paid before the collection's own POST"
    if write_error:
        assert failed_writes == [(a.data, dict(repo_key=original.repo_key, tool_name=original.tool_name,
            task_id=original.task_id, attempt=original.attempt, review_retry_key=original.review_retry_key))]
    attempts = load_state(a.data).attempts
    assert len(attempts) == before and attempts[-1].review_record_id == original.review_record_id
    assert attempts[-1].paid is (paid or posts), "only a successful stamp can mark the original reservation paid"


@pytest.mark.parametrize("session_wave", ["adviser"], indirect=True)
def test_a_settled_change_recovers_an_advisers_lost_ack_without_reposting(lost_reply, monkeypatch):
    from ouroboros import claudexor_daemon
    from ouroboros.tools import review_change

    a, engine = lost_reply
    monkeypatch.setattr(FakeGateway, "store_identity", "store-a", raising=False)
    monkeypatch.setattr(review_change, "get_runtime_mode", lambda: "cyber_pro")
    ask = {"root": "system_repo", "subject": "index", "goal": "Raise the value.", "scope": "change.py only",
           "reviewers": ["first", "second"], "reason": "Hear a second view outside the vote."}
    a.reviewer.release()
    a.release.set()
    with _parent(a):
        first = _payload(review_change._handle_review_change(a.ctx, **ask))
    until(lambda: not review_custody._ACTIVE)
    ref = first["review_reference"]
    before, adviser = _seat(a, ref)
    token = _session_row(a)["pending_invocation_id"]
    original = custody.invocation_record(a.data, token)
    assert before["state"] == "settled" and before["verdict"]["aggregate"] == "PASS", before
    panel, quorum = before["panel"], before["verdict"]["quorum"]
    assert (panel["assigned"], panel["additional"], panel["seats"], panel["additional_seats"]) == (["first"], ["second"], 1, 1)
    assert (quorum["assigned"], quorum["responded"]) == (1, 1)
    assert adviser["additional"] and adviser["operation_state"] == "in_flight" and original["state"] == "pending"
    assert [key for key, _ in engine.posts] == [token]

    probes = []

    def lookup(_gateway, request, *, idempotency_key):
        assert idempotency_key == token and request == original["request"]
        probes.append(idempotency_key)
        return {"status": "not_found", "storeId": "store-a"} if len(probes) == 1 else {
            "status": "found", "storeId": "store-a", "handle": {
                "jobId": "job-one", "runId": engine.runs[token][1], "state": "succeeded"}}

    monkeypatch.setattr(FakeGateway, "operations", lambda self: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    with _parent(a):
        miss = _payload(review_change._handle_review_change(a.ctx, **ask))
        assert miss["record_id"] == before["record_id"] and miss.get("collection_gap"), miss
        assert custody.invocation_record(a.data, token)["state"] == "pending" and len(engine.posts) == 1
        found = _payload(review_change._handle_review_change(a.ctx, review_reference=ref, read=True))
    record, settled = _seat(a, ref)
    assert (found["record_id"], found["aggregate"], settled["status"], settled["operation_id"]) == (
        before["record_id"], "PASS", "responded", adviser["operation_id"]), found
    assert record["rows"][0] == before["rows"][0] and record["verdict"]["quorum"] == before["verdict"]["quorum"]
    assert custody.invocation_record(a.data, token)["run_id"] == engine.runs[token][1]
    assert probes == [token, token] and len(engine.posts) == 1
    assert [row.review_record_id for row in load_state(a.data).attempts if row.paid] == [before["record_id"]]


@pytest.fixture
def claimed_review(session_wave, monkeypatch, tmp_path):
    """Use the real claim HTTP adapter with the existing review fixture's catalog and answer."""
    from ouroboros import claudexor_daemon
    from tests._claim_engine_shared import ClaimEngine

    engine = ClaimEngine(tmp_path)
    engine.create_result = "not_received"
    engine.settle_result = (503, {})  # the original sender cannot retrieve the answer before leaving

    class ClaimReviewGateway(FakeGateway):
        store_identity = engine.store

        def __init__(self):
            super().__init__()
            self.transport = engine.gateway()

        def _request(self, *args, **kwargs):
            return self.transport._request(*args, **kwargs)

        def operations(self):
            return self.transport.operations()

        def start_run(self, request, *, idempotency_key=""):
            return self.transport.start_run(request, idempotency_key=idempotency_key)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

        def close(self):
            self.transport.close()

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", ClaimReviewGateway)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: ClaimReviewGateway())
    return session_wave, engine


def _settled_adviser(a, monkeypatch):
    from ouroboros.tools import review_change

    monkeypatch.setattr(review_change, "get_runtime_mode", lambda: "cyber_pro")
    ask = {"root": "system_repo", "subject": "index", "goal": "Raise the value.", "scope": "change.py only",
           "reviewers": ["first", "second"], "reason": "Hear a second view outside the vote."}
    a.reviewer.release()
    a.release.set()
    with _parent(a):
        first = _payload(review_change._handle_review_change(a.ctx, **ask))
    until(lambda: not review_custody._ACTIVE)
    ref = first["review_reference"]
    before, adviser = _seat(a, ref)
    token = _session_row(a)["pending_invocation_id"]
    assert (before["state"], before["verdict"]["aggregate"], adviser["additional"], adviser["operation_state"]) == (
        "settled", "PASS", True, "in_flight"), before
    return ref, before, adviser, token


@pytest.mark.parametrize("session_wave", ["adviser"], indirect=True)
@pytest.mark.parametrize("case", ["author", "read-only", "short-roster", "damaged", "sender-dead", "sender-local",
                                  "sender-unknown", "sender-lease-held"])
def test_settled_change_only_its_addressed_author_can_resolve_the_original_adviser(claimed_review, monkeypatch, case):
    from contextlib import nullcontext
    from pathlib import Path

    from ouroboros import delegate_engine_claims as claims, review_state
    from ouroboros.delegate_invocation import CLAIM, CLAIM_FAILURE, CLAIM_RETURNED, CLAIM_SENDER

    a, engine = claimed_review
    return_lost = case in {"sender-dead", "sender-local", "sender-unknown"}
    with monkeypatch.context() as patch:
        if return_lost:
            patch.setattr(claims, "_record_return", lambda *_args: None)
        ref, before, adviser, token = _settled_adviser(a, monkeypatch)
    start = custody.invocation_record(a.data, token)
    assert start["state"] == "pending" and start[CLAIM]
    if return_lost:
        assert CLAIM_RETURNED not in start
    else:
        assert start[CLAIM_RETURNED] is True
    if return_lost:
        [issued] = _custody_rows(a.data, custody.ENGINE_CLAIM, token, task_id=TASK)
        sender = issued[CLAIM_SENDER]
        actual_state = review_operation.controller_state
        measured = {"sender-dead": "dead", "sender-local": "local", "sender-unknown": "unknown"}[case]
        if case == "sender-local":
            assert sender == review_operation.controller_identity()
        monkeypatch.setattr(review_operation, "controller_state", lambda identity, **kw: (
            measured if identity == sender else actual_state(identity, **kw)))
    if case == "short-roster":
        def lose_counted_row(state):
            attempt = state.attempts[-1]
            attempt.triad_raw_results = [row for row in attempt.triad_raw_results if row["slot_id"] == "second"]
        review_state.update_state(a.data, lose_counted_row)
        assert [row["slot_id"] for row in load_state(a.data).attempts[-1].triad_raw_results] == ["second"]
    elif case == "damaged":
        (Path(start["request"]["scope"]["root"]) / "change.py").unlink()
    probes = len(engine.settle_requests)
    engine.settle_result = None
    with (claims._send_lease(a.data, token) if case == "sender-lease-held" else nullcontext("")) as held:
        assert not held
        collector, again = _reissue(a, ref, **({"read": True} if case == "read-only" else {}))
        _join(collector)
    receipt = _payload(again["result"])
    record, seat = _seat(a, ref)
    assert record["rows"][0] == before["rows"][0] and record["verdict"]["quorum"] == before["verdict"]["quorum"]
    assert receipt["aggregate"] == "PASS" and receipt["record_id"] == before["record_id"]
    assert seat["operation_id"] == adviser["operation_id"]
    assert [key for key, *_ in engine.creates] == [token] and not engine.cancels
    assert [row.review_record_id for row in load_state(a.data).attempts if row.paid] == [before["record_id"]]
    if case in {"author", "sender-dead"}:
        assert engine.settle_requests[probes:] == [(token, None)] and engine.pending[token]["sealed"]
        assert custody.invocation_record(a.data, token)["state"] == "failed_definite"
        code = (start.get(CLAIM_FAILURE) or {}).get("code") or "engine_claim_refused"
        assert (seat["status"], seat["operation_state"], seat["failure_code"]) == ("error", "settled", code)
        claim = seat["failure_details"]["claim_resolution"]
        assert (claim["status"], claim["cost_kind"]) == ("refused", "unknown")
        assert receipt["cost"] == {"usd": 0.0, "unknown": False} and receipt["wave_cost"]["unknown"] is True
    else:
        assert engine.settle_requests[probes:] == [(token, True)] and not engine.pending[token]["sealed"]
        assert custody.invocation_record(a.data, token)["state"] == "pending" and seat["operation_state"] == "in_flight"
        if case == "damaged":
            assert "recorded checkout is unavailable" in receipt["collection_gap"]


@pytest.mark.parametrize("session_wave", ["adviser"], indirect=True)
def test_addressed_adviser_recollects_a_closed_empty_claim_after_a_panel_save_gap(claimed_review, monkeypatch):
    import httpx

    from ouroboros import review_ledger
    from ouroboros.delegate_invocation import CLAIM, CLAIM_RETURNED

    a, engine = claimed_review

    def lose_issue_reply(_key):
        raise httpx.ReadTimeout("the issue reply was lost before any create")

    engine.after_issue = lose_issue_reply
    ref, before, adviser, token = _settled_adviser(a, monkeypatch)
    start = custody.invocation_record(a.data, token)
    assert start["state"] == "pending" and start[CLAIM] is None and start[CLAIM_RETURNED] is True
    assert engine.claim_requests == ["/v2/start-claims/runs"] and not engine.creates and not engine.settle_requests
    assert start["processing"]["requested"] == ""
    observations, settle = [], review_ledger.settle_from_collected

    def lose_first_save(root, record_id, outcomes, **kwargs):
        assert record_id == before["record_id"]
        observations.extend(outcomes)
        if len(observations) > 1:
            return settle(root, record_id, outcomes, **kwargs)

    monkeypatch.setattr(review_ledger, "settle_from_collected", lose_first_save)
    collector, _ = _reissue(a, ref)
    _join(collector)
    [lost] = observations
    assert (lost["operation_id"], lost["operation_state"], lost["failure_code"]) == (
        adviser["operation_id"], "not_dispatched", "engine_claim_not_issued")
    closed = custody.invocation_record(a.data, token)
    assert closed["state"] == "failed_definite" and not closed["run_id"]
    assert _seat(a, ref)[1] == adviser, "the invocation closed before the adviser result was saved"

    gateway_count = len(FakeGateway.instances)
    collector, again = _reissue(a, ref)
    _join(collector)
    receipt = _payload(again["result"])
    record, seat = _seat(a, ref)
    assert (receipt["aggregate"], receipt["record_id"], seat["operation_id"],
            seat["operation_state"], seat["failure_code"]) == (
        "PASS", before["record_id"], adviser["operation_id"], "not_dispatched", "engine_claim_not_issued")
    [first, reread] = observations
    for usage in (first["usage"], reread["usage"]):
        assert usage["processing_preference"] == ""
        assert "processing" not in usage.get("review_source_delivery", {})
        assert (usage["engine_claim"], usage["cost"], usage["cost_final"]) == ("unsent", 0.0, True)
    assert record["rows"][0] == before["rows"][0] and record["verdict"]["quorum"] == before["verdict"]["quorum"]
    assert receipt["cost"] == {"usd": 0.0, "unknown": False}
    assert custody.invocation_record(a.data, token) == closed and len(FakeGateway.instances) == gateway_count
    assert engine.claim_requests == ["/v2/start-claims/runs"] and not engine.creates and not engine.settle_requests
    assert not engine.lookups and not engine.cancels and not engine.pending[token]["sealed"]


@pytest.mark.parametrize("session_wave", ["adviser"], indirect=True)
@pytest.mark.parametrize("fault", ["read-before-merge", "write-after-merge"])
@pytest.mark.parametrize("read", [False, True], ids=["author", "read-only"])
def test_addressed_adviser_returns_its_answer_even_when_the_settled_ledger_cannot_save(claimed_review, monkeypatch, fault, read):
    from ouroboros import review_frames, review_ledger, review_waiting

    a, engine = claimed_review
    engine.create_result = "lost"  # accepted already, but the original sender never got the handle
    ref, before, adviser, token = _settled_adviser(a, monkeypatch)
    original = engine.pending[token]
    run_id = engine.commands[original["job"]]["run"]
    engine.settle_result = None
    detail = FakeGateway.detail
    answer = json.loads(detail["primaryOutput"]["text"])
    answer.update(change_clean=False, change=[{"item": "code_quality", "verdict": "FAIL",
                                              "severity": "critical", "reason": SESSION_ANSWER}])
    monkeypatch.setattr(FakeGateway, "detail", {**detail, "primaryOutput": {"text": json.dumps(answer)}})
    ledger = ledger_root(a.ctx)
    path = review_ledger.record_path(ledger, before["record_id"])
    saved_bytes = path.read_bytes()
    attempt = load_state(a.data).attempts[-1]
    read_json, write = review_ledger._read_json, review_ledger.write_text_atomic
    faults, released = [], []
    probes = len(engine.settle_requests)

    def read_record(target, **kwargs):
        if target == path and not faults and any(run_id in gw.run_gets for gw in FakeGateway.instances):
            faults.append(fault)
            raise PermissionError("injected adviser ledger read failure")
        return read_json(target, **kwargs)

    def write_record(target, text, *args, **kwargs):
        if target == path:
            assert SESSION_ANSWER in text, "the locked merge had the actual adviser answer"
            faults.append(fault)
            raise OSError("injected adviser ledger write failure")
        return write(target, text, *args, **kwargs)

    with monkeypatch.context() as patch:
        if fault == "read-before-merge":
            patch.setattr(review_ledger, "_read_json", read_record)
        else:
            patch.setattr(review_ledger, "write_text_atomic", write_record)
        patch.setattr(review_frames, "release_recorded_frames", lambda *_: released.append(True))
        patch.setattr(review_waiting, "publish_delivery", lambda *_a, **_kw: pytest.fail("preview must not certify delivery"))
        collector, result = _reissue(a, ref, read=read)
        _join(collector)

    assert faults == [fault] and not released and a.ctx._left_review_wait is None
    preview = _payload(result["result"])
    assert preview["durable"] is False and any(s.startswith("review_ledger_unwritten:") for s in preview["degraded_reasons"])
    assert preview["review_reference"] == ref and preview["review_wave_id"] == before["review_wave_id"]
    assert (preview["state"], preview["aggregate"], preview["quorum"]) == ("settled", "PASS", before["verdict"]["quorum"])
    seat = next(row for row in preview["rows"] if row["seat_id"] == "second")
    assert (seat["operation_id"], seat["status"]) == (adviser["operation_id"], "responded")
    assert seat["outcome"]["source_ref"]["call_id"] == f"{adviser['operation_id']}_response"
    assert seat["answers"]["change"]["verdict"] == "FAIL"
    assert SESSION_ANSWER in json.dumps(preview["findings"]["additional_findings"])
    assert preview["cost"] == {"usd": 0.0, "unknown": False}
    assert preview["wave_cost"] == {"usd": before["cost"]["usd"], "unknown": True}
    assert preview["continuable_seats"] == [] and "same reference again at $0" in preview["collection_gap"]
    assert path.read_bytes() == saved_bytes and load_state(a.data).attempts[-1].triad_raw_results == attempt.triad_raw_results
    assert custody.invocation_record(a.data, token)["run_id"] == run_id
    if read:
        assert engine.settle_requests[probes:] == [(token, True)] and not original["sealed"]

    collector, result = _reissue(a, ref, read=read)
    _join(collector)
    retry = _payload(result["result"])
    saved, late_seat = _seat(a, ref)
    assert retry.get("durable") is not False and not retry.get("collection_gap")
    assert (retry["state"], retry["aggregate"]) == ("settled", "PASS")
    assert retry["review_reference"] == ref and retry["cost"] == preview["cost"] and retry["wave_cost"] == preview["wave_cost"]
    assert saved["rows"][0] == before["rows"][0] and saved["verdict"]["quorum"] == before["verdict"]["quorum"]
    assert late_seat["operation_id"] == adviser["operation_id"] and late_seat["answers"] == seat["answers"]
    assert SESSION_ANSWER.encode() in review_ledger.read_source(ledger, TASK, review_ledger.seat_text_source(late_seat))
    assert [key for key, *_ in engine.creates] == [token] and len(engine.commands) == 1 and not engine.cancels
    assert [row.review_record_id for row in load_state(a.data).attempts if row.paid] == [before["record_id"]]


@pytest.mark.parametrize("accepted", [False, True], ids=["open-claim", "accepted"])
def test_addressed_change_only_observes_a_claim_whose_original_checkout_is_damaged(claimed_review, accepted):
    from pathlib import Path

    from ouroboros.delegate_invocation import CLAIM_RETURNED
    from ouroboros.review_ledger import seat_open

    a, engine = claimed_review
    if accepted:
        engine.create_result = "lost"
    reference = _leave(a)
    a.reviewer.release()
    a.release.set()
    until(lambda: _notices(a, "change"))
    until(lambda: not review_custody._ACTIVE and not [op for op in review_operation._LIVE.values() if op.task_id == TASK])
    _read_mail(a)
    sender_row = _session_row(a)
    token = sender_row["pending_invocation_id"]
    start = custody.invocation_record(a.data, token)
    before, seat = _seat(a, reference)
    assert start[CLAIM_RETURNED] is True and start["state"] == "pending"
    assert start["operation_id"] == sender_row["operation_id"] == seat["operation_id"]
    # The wait left an open ledger row; the original POST and sender return prove handoff, not its display state.
    assert before["state"] == "pending" and seat_open(seat)
    assert engine.creates == [(token, engine.store, start["request"])]
    original = engine.pending[token]
    assert not original["sealed"] and bool(original["job"]) is accepted
    missing = Path(start["request"]["scope"]["root"]) / "change.py"
    assert str(missing.parent) == before["subject"]["checkout"] and missing.parent != a.repo
    missing.unlink()
    probes = len(engine.settle_requests)
    engine.settle_result = None

    collector, reply = _reissue(a, reference)
    _join(collector)
    receipt = _payload(reply["result"])
    record, final = _seat(a, reference)
    saved = custody.invocation_record(a.data, token)
    assert receipt["record_id"] == before["record_id"] and final["operation_id"] == seat["operation_id"]
    assert engine.settle_requests[probes:] == [(token, True)] and not engine.pending[token]["sealed"]
    assert [key for key, *_ in engine.creates] == [token] and not engine.cancels and not missing.exists()
    if accepted:
        run_id = engine.commands[original["job"]]["run"]
        assert (saved["state"], saved["run_id"]) == ("started", run_id)
        assert {run for gateway in FakeGateway.instances for run in gateway.run_gets} == {run_id}
        assert (record["state"], record["verdict"]["aggregate"], final["status"]) == ("settled", "PASS", "responded")
        assert len(engine.commands) == 1
    else:
        assert saved == start and record["state"] == "pending" and seat_open(final)
        assert not engine.commands and not any(gateway.run_gets for gateway in FakeGateway.instances)
        assert "review_subject_unavailable" in receipt["collection_gap"]


@pytest.mark.parametrize("surface", ["change", "commit"])
def test_a_damaged_checkout_only_looks_up_the_original_start_even_after_a_miss(lost_reply, monkeypatch, surface):
    from pathlib import Path

    from ouroboros import claudexor_daemon
    from tests._review_change_fixtures import returned_reference
    from tests.test_receptive_commit_review import _commit

    a, engine = lost_reply
    monkeypatch.setattr(FakeGateway, "store_identity", "store-a", raising=False)
    if surface == "commit":
        initial = {}
        thread = _commit(a, initial)
        assert a.reviewer.sent["m1"].wait(60) and a.preparing.wait(60)
        write_owner_message(a.data, "Is the review done?", TASK)
        _join(thread)
        reference = returned_reference(initial["result"])
    else:
        reference = _leave(a)
    token = _noticed_and_ended(a, reference, surface)  # the original worker ended, not its author
    operation_id = _seat(a, reference)[1]["operation_id"]
    body = custody.invocation_record(a.data, token)["request"]
    missing = Path(body["scope"]["root"]) / "change.py"
    missing.unlink()
    attempts = []
    visible = False

    def lookup(_gateway, request, *, idempotency_key):
        assert idempotency_key == token and not missing.exists()
        assert request == body
        attempts.append(idempotency_key)
        if not visible:
            return {"status": "not_found", "storeId": "store-a"}
        return {"status": "found", "storeId": "store-a", "handle": {
            "jobId": "job-one", "runId": engine.runs[token][1], "state": "succeeded"}}

    monkeypatch.setattr(FakeGateway, "operations", lambda self: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    def collect():
        _read_mail(a)
        if surface == "commit":
            reply = {}
            _join(_commit(a, reply, review_reference=reference))
        else:
            collecting, reply = _reissue(a, reference)
            _join(collecting)
        return reply

    reply = collect()
    record, seat = _seat(a, reference)
    assert (record["state"], seat["operation_id"]) == ("pending", operation_id), reply
    assert seat["operation_state"] in {"in_flight", "pending_dispatch"}, reply  # change may keep the original wait projection
    assert attempts == [token] and len(engine.posts) == 1 and custody.invocation_record(a.data, token)["state"] == "pending"
    visible = True
    reply = collect()
    record, seat = _seat(a, reference)
    assert (record["state"], record["verdict"]["aggregate"], seat["status"], seat["operation_id"]) == (
        "settled", "PASS", "responded", operation_id), reply
    bound = custody.invocation_record(a.data, token)
    assert bound["state"] == "started" and bound["run_id"] == engine.runs[token][1] and bound["request"] == body
    assert attempts == [token, token] and len(engine.posts) == 1 and not missing.exists()


def test_an_ended_commit_review_with_a_lost_seat_authorizes_no_replacement_wave(lost_reply):
    from tests._review_change_fixtures import returned_reference
    from tests.test_receptive_commit_review import _commit, _git

    a, engine = lost_reply
    initial = {}
    thread = _commit(a, initial)
    assert a.reviewer.sent["m1"].wait(60) and a.preparing.wait(60)
    write_owner_message(a.data, "I need the review later.", TASK)
    _join(thread)
    ref = returned_reference(initial["result"])
    _noticed_and_ended(a, ref, "commit")
    write_task_result(a.data, TASK, "completed", chat_id=1)
    replay_owed_late_reviews(a.data)  # the real final read closes the lifecycle but keeps the lost seat in the outcome
    kept, seat = _seat(a, ref)
    [prior] = [row for row in load_state(a.data).attempts if row.paid]
    assert kept["state"] == "settled" and seat["operation_state"] == "custody_lost", kept
    assert prior.status != "reviewing" and not prior.late_result_pending
    engine.daemon_down.clear()  # a fresh send could now succeed if admission lost the distinction
    head = _git(a.repo, "rev-parse", "HEAD")
    _read_mail(a)
    retried = {}
    _join(_commit(a, retried))  # same-key admission over the retained terminal wave
    assert "REVIEW_BINDING_BLOCKED" in retried["result"], retried
    assert len(engine.posts) == 1 and _git(a.repo, "rev-parse", "HEAD") == head
    assert [row.review_record_id for row in load_state(a.data).attempts if row.paid] == [prior.review_record_id]


def test_an_ended_author_settles_the_same_unbound_start_as_unknown_under_that_true_cause(lost_reply):
    from ouroboros.review_state import _attempt_has_active_review_custody

    a, engine = lost_reply
    reference = _leave(a)
    tokens = []

    def the_author_ends():  # after the seat's start was sent and before its notifier reads it: nobody collects it
        tokens.append(_session_row(a).get("pending_invocation_id"))  # the seat's start, taken before its author ends
        write_task_result(a.data, TASK, "completed", chat_id=7, result="Finished.")
    engine.on_lost_reply = the_author_ends
    a.reviewer.release()
    a.release.set()
    until(lambda: _seat(a, reference)[0]["state"] == "settled")
    record, seat = _seat(a, reference)
    assert seat["operation_state"] == "custody_lost" and seat["reported_cause"].endswith(AUTHOR_ENDED)
    assert {row["seat_id"]: row["status"] for row in record["rows"]}["first"] == "responded"
    until(lambda: not _attempt_has_active_review_custody(load_state(a.data).attempts[-1]))  # the after-end close
    assert tokens[0] and [key for key, _body in engine.posts] == tokens, "nothing re-sent against that start"
    assert not _session_row(a).get("pending_invocation_id"), "the seat released its pending custody"


def _producer(a):
    """The delegated seat's completed producer receipt, read as the maintenance pass reads it."""
    attempt = load_state(a.data).attempts[-1]
    kind, _slot_id, row = next(item for item in review_pause._left_rows(attempt) if item[1] == "second")
    request, slot = review_operation.recorded_review_assignment(
        a.data, task_id=TASK, surface=kind, row=row, retry_key=attempt.review_retry_key,
        root_task_id=attempt.root_task_id, review_contract=attempt.review_contract_fingerprint)
    return review_operation.recover_review_producer(a.data, request, slot, row)


def _noticed_and_ended(a, reference, surface="change"):
    """The living author reads its custody notice (the record stays owed); the seat's worker and its
    operation end, leaving only its completed producer receipt, still in flight. Returns the seat's token."""
    a.reviewer.release()
    a.release.set()
    until(lambda: _notices(a, surface))
    until(lambda: not review_custody._ACTIVE and not [op for op in review_operation._LIVE.values() if op.task_id == TASK])
    assert _seat(a, reference)[0]["state"] == "pending" and _producer(a).operation_state == "in_flight"
    return _session_row(a)["pending_invocation_id"]


def _operation_elsewhere(a):
    """A review operation of the task still live in another process, as a rejoin of the same start
    records it before it sends: its durable pointer names that process and the seat's operation."""
    from ouroboros.platform_layer import process_start_time
    from ouroboros.utils import utc_now_iso

    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    pointer = {"surface": "change", "retry_key": load_state(a.data).attempts[-1].review_retry_key, "task_attempt": 1,
               "controller": {"pid": worker.pid, "birth": process_start_time(worker.pid), "session": "elsewhere"},
               "operations": {"second": _session_row(a)["operation_id"]}, "recorded_at": utc_now_iso(),
               "state": review_operation.OPERATION_DISPATCHED}
    review_operation._update_operations(a.data, TASK, lambda rows: {**rows, "review-operation-elsewhere": pointer},
                                        create=True)
    return worker


@pytest.mark.parametrize("rejoin", [None, "live_elsewhere"])
def test_an_author_ending_after_its_custody_notice_settles_the_unbound_start_once_nothing_live_can_bind_it(
        lost_reply, rejoin):
    """The living author read its custody notice and then ended without re-issuing, its controller process
    alive. Its seat's worker ended in flight and nobody can bind that start now: the maintenance pass
    settles the seat as unknown under that true cause at $0, never re-posted. A review operation of the
    task still live in another process (a rejoin of the same start) keeps the record owed until it ends."""
    a, engine = lost_reply
    reference = _leave(a)
    token = _noticed_and_ended(a, reference)
    worker = _operation_elsewhere(a) if rejoin else None
    try:
        write_task_result(a.data, TASK, "completed", chat_id=1, result="Finished without collecting.")  # a proven room (Main)
        if worker is not None:
            assert review_operation.task_has_live_review_operation(a.data, TASK)
            assert replay_owed_late_reviews(a.data) == WAITING
            record, seat = _seat(a, reference)
            assert record["state"] == "pending" and not seat.get("reported_cause"), seat
    finally:
        if worker is not None:
            worker.kill()
            worker.wait()
    assert replay_owed_late_reviews(a.data) == SETTLED
    record, seat = _seat(a, reference)
    assert record["state"] == "settled" and seat["operation_state"] == "custody_lost"
    assert seat["reported_cause"].endswith(AUTHOR_ENDED)
    assert {row["seat_id"]: row["status"] for row in record["rows"]}["first"] == "responded"
    assert [key for key, _body in engine.posts] == [token], "the one accepted start, never re-posted"
    assert custody.invocation_record(a.data, token)["state"] == "pending", "nothing bound it"
    assert replay_owed_late_reviews(a.data) == NOTHING_OWED, "its duty is discharged"


def test_a_bound_run_still_running_keeps_the_ended_authors_record_owed_until_its_answer_collects(
        lost_reply, monkeypatch):
    """The same post-notice end, but the seat's own invocation is bound to the engine's accepted run
    (custody STARTED, as a worker that lost only its observation leaves it) and that run still runs. The
    maintenance pass reads it attach-only and keeps the record owed, never cancelling or re-posting it;
    once the run ends, its answer settles the record at $0."""
    from ouroboros import claudexor_daemon

    a, engine = lost_reply
    reference = _leave(a)
    token = _noticed_and_ended(a, reference)
    run_id = engine.runs[token][1]
    custody.emit(a.data, custody.STARTED, {"run_id": run_id, "invocation_id": token, "task_id": TASK,
                                           "surface": "change"})
    readers = []
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway",
                        lambda **_kw: readers.append(FakeGateway()) or readers[-1])
    FakeGateway.nonterminal = True
    write_task_result(a.data, TASK, "completed", chat_id=1, result="Finished without collecting.")  # a proven room (Main)
    assert replay_owed_late_reviews(a.data) == WAITING
    record, seat = _seat(a, reference)
    assert record["state"] == "pending" and not seat.get("reported_cause"), seat
    FakeGateway.nonterminal = False  # the run ends
    assert replay_owed_late_reviews(a.data) == SETTLED
    record, seat = _seat(a, reference)
    assert (record["state"], record["verdict"]["aggregate"], seat["status"]) == ("settled", "PASS", "responded")
    assert [reader.run_gets for reader in readers] == [[run_id], [run_id]]
    assert not [call for reader in readers for call in reader.start_requests + reader.cancels]
    assert [key for key, _body in engine.posts] == [token], "the one accepted start, never re-posted"
    assert replay_owed_late_reviews(a.data) == NOTHING_OWED


def _leave_commit(a):
    """The author's paid commit wave, left on mail while the delegated seat still prepares its first launch."""
    from tests.test_receptive_commit_review import _commit

    first = {}
    thread = _commit(a, first)
    assert a.reviewer.sent["m1"].wait(60) and a.preparing.wait(60)
    write_owner_message(a.data, "Is the review done?", TASK)
    _join(thread)
    assert first["result"].startswith("Review outcome returned before commit: reviewers are still running."), first
    return _payload(first["result"])["review_reference"]


def _cold_context(a, task_id, repo=None):
    """A new controller's context for ``task_id``: nothing process-local of the original author's call carried over."""
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=repo or a.repo, drive_root=a.data, task_id=task_id, emit_progress_fn=lambda *_a, **_k: None)
    ctx.task_attempt, ctx.current_task_type, ctx._loop_mailbox_seen_ids = 1, "task", set()
    ctx.branch_dev, ctx.owner_wait_callback, ctx.task_lifecycle_bound = a.ctx.branch_dev, lambda *_a, **_k: "parked", True
    return ctx


@pytest.mark.parametrize("case", ["terminal", "running", "unbound", "original_author", "forged_lineage", "foreign_repo"])
def test_a_recorded_continue_successor_collects_its_predecessors_bound_run_attach_only(lost_reply, monkeypatch,
                                                                                       tmp_path, case):
    """#2901 (Astra, 9 Nov): the predecessor's paid commit wave left a delegated seat whose worker and operation ended
    while its run, bound in custody, went on; the record still reads pending, and the predecessor's task ended. In a new
    controller, the recorded Continue successor's collection of that reference reads the original run attach-only (one
    GET; no POST, no Git) and returns its answer at $0, settling the record and the predecessor's row; the successor
    may then decide. Controls: a run still going stays honestly pending; an unbound start is neither read as an answer
    nor replayed (the daemon answers, so a POST would show); the original author's own collection settles the same run;
    a forged lineage and another repository are refused before any read."""
    from ouroboros import claudexor_daemon
    from ouroboros.owner_continue import binding_sha
    from ouroboros.review_state import _attempt_has_active_review_custody
    from ouroboros.task_store import patch_document
    from tests.test_receptive_commit_review import _commit_count, _git
    from tests.test_review_reference_collection import _record_continue, _successor_scope

    a, engine = lost_reply
    reference = _leave_commit(a)
    token = _noticed_and_ended(a, reference, surface="commit")
    run_id = engine.runs[token][1]
    if case != "unbound":  # a worker that lost only its observation leaves the accepted run bound (custody STARTED)
        surface = str(custody.invocation_record(a.data, token).get("surface") or "multi_model_review")
        custody.emit(a.data, custody.STARTED, {"run_id": run_id, "invocation_id": token, "task_id": TASK,
                                               "surface": surface})
    engine.daemon_down.clear()  # the daemon answers again: a replayed start would reach the engine
    readers = []
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway",
                        lambda **_kw: readers.append(FakeGateway()) or readers[-1])
    FakeGateway.nonterminal = case == "running"

    def sent():
        return list(engine.posts), sum(len(gateway.start_requests) + len(gateway.cancels) for gateway in FakeGateway.instances)

    def predecessor():
        return next(item for item in load_state(a.data).attempts if (item.task_id, item.attempt) == (TASK, reference["attempt"]))
    before, head, index = sent(), _git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "write-tree")
    actor, repo = TASK, a.repo
    if case != "original_author":
        actor = "successor-task"
        write_task_result(a.data, TASK, "completed", chat_id=7, result="Continued by the owner.")
        write_task_result(a.data, actor, "running", chat_id=7)
        if case == "forged_lineage":  # a Continue claim whose hash-bound binding was never recorded
            binding = {"successor_task_id": actor}
            patch_document(a.data, TASK, lambda current: {**current, "continued_by": {
                "successor_task_id": actor, "binding": binding, "binding_sha256": "0" * len(binding_sha(binding)),
                "state": "admitted"}})
        else:
            _record_continue(a, TASK, actor)
        if case == "foreign_repo":
            repo = tmp_path / "foreign"
            repo.mkdir()
            _git(repo, "init", "-q")
    ctx = _cold_context(a, actor, repo)
    with (_parent(a) if actor == TASK else _successor_scope(a, actor)):
        text = a.git._commit_reviewed(ctx, review_reference=reference)

    assert sent() == before, "no POST and no cancel"
    assert (_git(a.repo, "rev-parse", "HEAD"), _commit_count(a)) == (head, 1), "no commit"
    if actor != TASK:
        assert _git(a.repo, "write-tree") == index, "nothing staged"
    record, seat = _seat(a, reference)
    row = next(item for item in predecessor().triad_raw_results if item["slot_id"] == "second")
    if case in {"forged_lineage", "foreign_repo"}:
        assert ("does not name this author's review record" if case == "forged_lineage"
                else "belongs to another repository") in text, text
        assert not readers and record["state"] == "pending" and row["operation_state"] == "in_flight"
        return
    if case == "unbound":
        assert "Review outcomes are pending" in text and "no new reviewer was sent" in text and not readers, text
        assert "still running" not in text, text
        assert record["state"] == "pending" and seat["operation_state"] != "custody_lost", seat
        assert not seat.get("reported_cause"), "an unbound start is no answer"
        assert (row["operation_state"], row["pending_invocation_id"]) == ("in_flight", token), "left as recorded"
        assert custody.invocation_record(a.data, token)["state"] == "pending", "nothing bound or replayed it"
        return
    assert [reader.run_gets for reader in readers] == [[run_id]], "one bounded read of the bound run"
    if case == "running":
        assert "Review outcomes are pending" in text and "no new reviewer was sent" in text, text
        assert record["state"] == "pending" and row["operation_state"] == "in_flight", text
        assert _attempt_has_active_review_custody(predecessor())
        return
    assert (record["state"], record["verdict"]["aggregate"], seat["status"]) == ("settled", "PASS", "responded"), text
    assert SESSION_ANSWER in str(row.get("raw_text") or "") and row["operation_state"] in {"settled", "late_settled"}, row
    settled = predecessor()
    assert (settled.paid, settled.status, settled.phase) == (True, "reviewed", "review_only")
    assert not _attempt_has_active_review_custody(settled)
    if case == "original_author":  # its own gate's handback of the same collected outcome
        assert text.startswith("Review outcome returned before commit.") and SESSION_ANSWER in text, text
        return
    assert text.startswith("Review outcome collected read-only") and "recorded Continue" in text, text
    payload = _payload(text)
    assert payload["state"] == "settled" and payload["cost"]["usd"] == 0, payload
    assert all(payload["review_reference"][key] == value for key, value in reference.items() if key != "shown_outcomes")
    decision = {"disposition": "accepted", "rationale": "I read the predecessor's collected review; landing it."}
    with _successor_scope(a, actor):  # the reference left behind answered less than this collection returned (#2902)
        landed = a.git._commit_reviewed(ctx, "", review_reference=payload["review_reference"], author_disposition=decision)
    assert _commit_count(a) == 2 and sent() == before and [r.run_gets for r in readers] == [[run_id]], landed
    own = [item for item in load_state(a.data).attempts if item.task_id == actor and item.status == "succeeded"]
    assert len(own) == 1 and own[0].author_disposition["review_reference"] == payload["review_reference"]
    assert not predecessor().author_disposition, "the predecessor's row records no decision it never made"


def test_a_reissue_while_the_start_reply_is_outstanding_waits_on_the_live_seat(session_wave, monkeypatch):
    a = session_wave
    posting, reply = threading.Event(), threading.Event()
    real_start = FakeGateway.start_run

    def held(self, request, *, idempotency_key=""):
        posting.set()
        assert reply.wait(60)
        return real_start(self, request, idempotency_key=idempotency_key)
    monkeypatch.setattr(FakeGateway, "start_run", held)
    reference = _leave(a)
    a.reviewer.release()
    a.release.set()
    assert posting.wait(60)  # START_REQUESTED and its checkpoint landed; the POST waits for its reply
    _read_mail(a)
    collector, again = _reissue(a, reference)
    collector.join(1.0)
    assert collector.is_alive(), "the re-issue waits on its live seat instead of settling it from a cold read"
    reply.set()
    _join(collector)
    collected = _payload(again["result"])
    assert (collected["state"], collected["aggregate"]) == ("settled", "PASS"), again["result"]
    assert len(_posts()) == 1, "the live seat's own start, never a second one"


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("unbound", [False, True])
def test_a_lost_seat_names_the_author_ended_cause_only_after_its_author_ended(tmp_path, final, unbound):
    """Its own cause and its start's failed preparation (``service_gap``, from the cold read's
    ``review_source_delivery``) stay on the closed row and in the commit handback; no outcome is invented for it.
    A seat the read leaves open keeps its record row as it was, and that read's answer still says the gap."""
    from ouroboros.review_operation import START_UNBOUND
    from ouroboros.review_projection import seat_verdicts
    from ouroboros.review_session_usage import with_open_gaps
    from ouroboros.tools.review_change import review_result
    from tests.test_review_ledger_settlement import _record
    from tests.test_review_seat_outcome import _body

    record = _record(tmp_path)
    usage = {"pending_invocation_id": "inv-b", "review_source_delivery": {"service_gap": "scratch_unavailable"},
             **({"custody_state": START_UNBOUND} if unbound else {})}
    seats = [{"slot_id": "a", "parts": ["change", "coupling"], "operation_id": "a", "operation_state": "settled",
              "status": "responded", "raw_text": _body()},
             {"slot_id": "b", "parts": ["change", "coupling"], "operation_id": "b", "operation_state": "custody_lost",
              "status": "error", "late_result_pending": True, "failure_code": "review_custody_lost",
              "error": UNBOUND, "usage": usage}]
    settled = review_pause._settle_left_record({"record_id": record["record_id"], "drive_root": str(tmp_path)},
                                               seats, final=final)
    rows = {row["seat_id"]: row for row in settled["rows"]}
    assert rows["a"]["status"] == "responded"
    if unbound and not final:  # its living author's collection can still bind that exact start
        assert settled["state"] == "pending" and rows["b"]["operation_state"] == "in_flight"
        assert not rows["b"].get("reported_cause") and not rows["b"].get("outcome")
        saved = {row["seat_id"]: row for row in load_record(tmp_path, record["record_id"])["rows"]}
        assert "service_gap" not in rows["b"] and "service_gap" not in saved["b"]  # the record stays: no write to say it
        shown = {row["seat_id"]: row for row in with_open_gaps(review_result(settled, reused=True)["rows"], seats)}
        assert (shown["b"]["service_gap"], shown["b"]["operation_id"], shown["b"]["status"]) == (
            "scratch_unavailable", "b", rows["b"]["status"]) and "service_gap" not in shown["a"]
        return
    assert settled["state"] == "settled" and rows["b"]["operation_state"] == "custody_lost"
    assert rows["b"]["reported_cause"] == (f"{UNBOUND}; {AUTHOR_ENDED}" if final else UNBOUND)  # its own cause kept
    assert not rows["b"].get("outcome") and rows["b"]["service_gap"] == "scratch_unavailable"
    assert [seat.get("service_gap", "") for seat in seat_verdicts(settled)] == ["", "scratch_unavailable"]


@pytest.mark.parametrize("row_names", ["nothing", "its_start", "a_start_without_its_body"])
def test_only_a_start_its_own_row_names_with_a_retained_body_is_typed_as_unbound(tmp_path, forbid_effects,
                                                                                   monkeypatch, row_names):
    from ouroboros.review_operation import START_UNBOUND
    from tests.test_review_operation_collection import SURFACE, _collect, _ctx, _observe, _session_run, _started
    from tests.test_review_operation_collection import TASK as COLLECT_TASK

    calls = _observe(monkeypatch, {})
    if row_names == "a_start_without_its_body":
        custody.emit(tmp_path, custody.START_REQUESTED, {
            "invocation_id": "inv-op-session", "task_id": COLLECT_TASK, "operation_id": "op-session",
            "slot_id": "s", "surface": SURFACE, "root_task_id": COLLECT_TASK})
    else:
        _started(tmp_path)  # requested with its exact body, never bound
    run = _session_run()
    if row_names != "nothing":
        run["actors"][0]["pending_invocation_id"] = "inv-op-session"
    actor, fact = _collect(run, tmp_path, _ctx(tmp_path))
    assert (actor["operation_state"], fact) == ("custody_lost", "unavailable") and "never re-posted" in actor["error"]
    assert (actor["usage"].get("custody_state") == START_UNBOUND) is (row_names == "its_start")
    assert calls == [], "an attach-only read neither observes nor re-posts an unbound start"


@pytest.mark.parametrize("owned", [True, False])
def test_a_cold_continuation_lookup_says_only_the_gap_of_a_start_proven_its_own(tmp_path, monkeypatch, owned):
    """A cold foreign continuation whose recorded start binds no run now stays ``START_UNBOUND`` and retryable. Its actor
    says the bare ``service_gap`` that start recorded once ``review_recovery_facts`` proved the start this seat's own,
    beside what its row already said, and nothing for a start it could not verify; the detail never travels."""
    from types import SimpleNamespace

    from ouroboros import delegate_accepted, execution_domain, review_session_custody
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_operation import START_UNBOUND

    start = {"state": "pending", "request": {"prompt": "review"}, "task_id": "task-1", "root_task_id": "task-1",
             "surface": "multi_model_review", "slot_id": "t1", "operation_id": "op-1",
             "work_order_source_request": {"service_gap": "scratch_unavailable: OSError: [Errno 28] /private/seat"}}
    closed = []

    def verify(*_args, **_kwargs):
        if not owned:
            raise ReviewRouteUnavailable("another operation's start", code="review_recovery_request_mismatch")

    monkeypatch.setattr(custody, "invocation_record", lambda *_a: start)
    monkeypatch.setattr(review_session_custody, "review_recovery_facts", verify)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: (None, SimpleNamespace(close=lambda: closed.append(1))))
    monkeypatch.setattr(delegate_accepted, "recover", lambda *_a: (None, {"reason": "not_found", "lookup": "by key"}))
    request = SimpleNamespace(task_id="task-1", surface="multi_model_review", session_root=str(tmp_path), reconciliation_identity={})
    row = {"operation_id": "op-1", "operation_state": "in_flight",
           "pending_invocation_id": "inv-1", "usage": {"review_source_delivery": {"prompt_cache_ttl": "1h"}}}
    bound, actor = review_session_custody.lookup_recorded_continuation_start(
        tmp_path, request, SimpleNamespace(slot_id="t1", model="m"), row, "inv-1")
    assert not bound and (actor.operation_state, actor.operation_id) == ("custody_lost", "op-1")
    assert (actor.usage["custody_state"], actor.usage["pending_invocation_id"]) == (START_UNBOUND, "inv-1")
    assert actor.usage["review_source_delivery"] == (
        {"prompt_cache_ttl": "1h", "service_gap": "scratch_unavailable"} if owned else {"prompt_cache_ttl": "1h"})
    assert closed == ([1] if owned else []) and "/private/seat" not in json.dumps(actor.usage)


@pytest.mark.parametrize("case", ["sender_exited", "sender_returned", "sender_alive", "sender_unknown", "paused", "read_only",
                                  "unattended", "accepted_while_paused", "empty_slot", "no_producer_receipt", "legacy_engine",
                                  "damaged_reader_miss", "damaged_reader_accepts"])
def test_recorded_review_collection_resolves_only_the_admitted_exact_claim(tmp_path, forbid_effects, monkeypatch, case):
    """The real frozen-seat collector reads a saved START, not a fresh review. Mock only the engine and PID evidence.

    An alive panel controller (except in the unattended case) can outlive the distinct sender of the exact START.
    A lookup-only error forbids another create, not the author's resolution of that claim.
    """
    from dataclasses import asdict

    from ouroboros import claudexor_daemon, delegate_invocation as inv, execution_domain, owner_pause
    from ouroboros.gateways import claudexor_start_claims as wire
    from ouroboros.observability import persist_call
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY, observe_recorded_review_start
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.review_change_custody import collect_recorded_commit_actor
    from tests._claim_engine_shared import ClaimEngine
    from tests.test_review_operation_collection import SURFACE, TASK as COLLECT_TASK, _ctx

    token, operation = "original-invocation", "original-review-operation"
    ctx = _ctx(tmp_path)
    request = ReviewRequest(task_id=COLLECT_TASK, surface=SURFACE, goal="Read the original subject",
                            session_root=str(tmp_path), retry_key="original-wave")
    slot = ReviewSlot(slot_id="seat", model="some-route=reviewer", route=ReviewRouteKind.AGENT_SESSION)
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=COLLECT_TASK)
    binding = {**review_operation_binding(request, slot, operation), "pending_invocation_id": token}
    persist_call(tmp_path, task_id=COLLECT_TASK, call_id=f"{operation}_prompt", call_type="review_prompt",
                 payload={"request": asdict(request), "slot": asdict(slot)}, manifest={"review_operation_binding": binding})
    sender, panel = {"pid": 10101, "session": "sender"}, {"pid": 10102, "session": "panel"}
    sender_state = {"sender_alive": "alive", "sender_returned": "alive", "sender_unknown": "unknown"}.get(case, "dead")
    panel_state = "dead" if case == "unattended" else "alive"
    monkeypatch.setattr(review_operation, "controller_state", lambda identity: (
        sender_state if identity == sender else panel_state if identity == panel else "unknown"))
    row = {"slot_id": slot.slot_id, "operation_id": operation, "pending_invocation_id": token,
           "model": slot.model, "route": slot.route.value, "operation_state": "in_flight",
           "usage": {"review_controller": panel}, "late_result_pending": True, "recovery_binding": binding}
    ctx._review_frozen_rows = {SURFACE: {slot.slot_id: row}}
    ctx._review_read_only = case == "read_only"
    write_task_result(tmp_path, COLLECT_TASK, "running", root_task_id=COLLECT_TASK, task_attempt=1)

    engine = ClaimEngine(tmp_path)
    engine.support = case != "legacy_engine"
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: engine.gateway())
    if not engine.support:
        monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: ({}, engine.gateway()))
    body = {"prompt": "The exact paid question", "primaryHarness": "some-route", "harnesses": ["some-route"],
            "scope": {"kind": "project", "root": str(tmp_path)}, "authPreference": "subscription", "mode": "ask", "access": "readonly"}
    assert custody.record_start_requested(tmp_path, task_id=COLLECT_TASK, root_task_id=COLLECT_TASK,
        invocation_id=token, idempotency_key=token, operation_id=operation, slot_id=slot.slot_id, surface=SURFACE,
        request=body, route="some-route", daemon_store_id=engine.store, source=f"review_substrate:{SURFACE}",
        **({inv.MODE: True, inv.CLAIM_SENDER: sender} if engine.support else {}))
    if engine.support and case != "empty_slot":
        with engine.gateway() as gateway:
            claim = wire.issue(gateway, wire.RUN, None, body, token)
        claim.pop("state")
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": token, "task_id": COLLECT_TASK, inv.CLAIM: claim})
    if case == "sender_returned":
        [requested] = _custody_rows(tmp_path, custody.START_REQUESTED, token, task_id=COLLECT_TASK, operation_id=operation)
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM_RETURNED, {"invocation_id": token, "task_id": COLLECT_TASK,
            "request_event_id": requested["event_id"],
            inv.CLAIM: claim, inv.CLAIM_RETURNED: True, inv.CLAIM_SENDER: sender})
    if case not in {"no_producer_receipt", "unattended"}:
        actor = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="error", operation_id=operation,
            operation_state="in_flight", late_result_pending=True, error="Create reply unavailable",
            failure_code=REVIEW_START_LOOKUP_ONLY, recovery_binding=binding)
        persist_call(tmp_path, task_id=COLLECT_TASK, call_id=f"{operation}_error", call_type="review_error",
                     payload={"producer_outcome": asdict(actor), "usage": {"pending_invocation_id": token}},
                     manifest={"review_operation_binding": binding, "producer_complete": True})
    if case in {"paused", "accepted_while_paused"}:
        owner_pause.install_fence(tmp_path, COLLECT_TASK, request_id="claim-recovery-paused")
    if case in {"accepted_while_paused", "damaged_reader_accepts"}:
        job = engine.pending[token]["job"] = engine.accept(token, body, state="running")

    def collect():
        if case.startswith("damaged_reader_"):
            return asdict(observe_recorded_review_start(tmp_path, request, slot, row, usage_ctx=ctx,
                                                       subject_error="the frozen checkout is unavailable"))
        if case == "unattended":
            return review_operation.collect_recorded_review_actor(tmp_path, task_id=COLLECT_TASK, surface=SURFACE,
                row=row, retry_key=request.retry_key, unattended=True)
        return collect_recorded_commit_actor(ctx, SURFACE, slot.slot_id, request.retry_key)

    observed = collect()
    saved = custody.invocation_record(tmp_path, token)
    assert observed["operation_id"] == operation
    assert not engine.creates and not engine.cancels
    if case in {"sender_exited", "sender_returned", "empty_slot", "no_producer_receipt"}:
        assert saved["state"] == "failed_definite" and not saved["run_id"]
        if case == "empty_slot":
            assert not engine.settle_requests and observed["operation_state"] == "not_dispatched"
            assert observed["failure_code"] == "engine_claim_not_issued"
        else:
            assert engine.settle_requests == [(token, None)] and engine.pending[token]["sealed"]
            assert observed["operation_state"] == "settled" and observed["failure_code"] == "engine_claim_refused"
            assert observed["usage"]["claim_resolution"]["cost_kind"] == "unknown"
    elif case in {"accepted_while_paused", "damaged_reader_accepts"}:
        assert engine.settle_requests == [(token, True)] and not engine.pending[token]["sealed"]
        assert (saved["state"], saved["run_id"]) == ("started", engine.commands[job]["run"])
        assert observed["operation_state"] == "in_flight" and observed["usage"]["delegated_run_id"] == saved["run_id"]
    elif case == "damaged_reader_miss":
        assert engine.settle_requests == [(token, True)] and not engine.lookups and not engine.pending[token]["sealed"]
        assert saved["state"] == "pending" and observed["operation_state"] == "in_flight"
        assert observed["failure_code"] == "review_subject_unavailable" and observed["usage"]["engine_claim"] == "unknown"
    elif case == "legacy_engine":
        assert not engine.claim_requests and [lookup[1] for lookup in engine.lookups] == [token]
        assert saved["state"] == "pending" and observed["failure_code"] == REVIEW_START_LOOKUP_ONLY
    else:
        assert engine.settle_requests == [(token, True)] and not engine.pending[token]["sealed"]
        assert saved["state"] == "pending" and observed["operation_state"] == "in_flight"


@pytest.mark.parametrize("reset_at,ending", [
    pytest.param("2026-12-14T22:30:00Z", "closed", id="dated-closed"),
    pytest.param("2026-12-14T22:30:00Z", "refused", id="dated-reconciled"),
    pytest.param("", "closed", id="undated-closed"),
    pytest.param("", "unknown", id="claim-still-unavailable"),
    pytest.param("", "accepted", id="claim-accepted-unretained"),
    pytest.param("", "plan-refused", id="closed-plan-keeps-prompt-page"),
    pytest.param("", "plan-unknown", id="pending-plan-keeps-transport-status"),
])
def test_cold_review_collection_retains_the_original_claim_quota_reset(tmp_path, monkeypatch, reset_at, ending):
    """A real HTTP 429 supplies the reset; cold collection of an unresolved claim can still report its status
    when the sender's settlement failed with a status-less exception and no producer outcome was retained."""
    from dataclasses import asdict
    from types import SimpleNamespace

    import httpx

    from ouroboros import claudexor_daemon, delegate_engine_claims as claims, delegate_invocation as inv, owner_pause
    from ouroboros.gateways.claudexor import ClaudexorSubscriptionWindowExhausted
    from ouroboros.observability import persist_call
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_execution import ReviewRouteKind, ReviewRouteUnavailable
    from ouroboros.review_records import ReviewRequest, ReviewSlot
    from ouroboros.review_session_custody import lookup_recorded_continuation_start, recover_review_start
    from ouroboros.review_state import CommitAttemptRecord, update_state
    from ouroboros.tools.review_change_custody import collect_recorded_commit_actor, repair_held_attempts
    from tests._claim_engine_shared import ClaimEngine
    from tests.test_review_operation_collection import SURFACE, TASK as COLLECT_TASK, _ctx

    close_during_send = ending in {"closed", "plan-refused"}
    surface = "plan_review" if ending.startswith("plan-") else SURFACE
    token, operation, code = "quota-invocation", "quota-review-operation", "subscription_window_exhausted"
    ctx, engine = _ctx(tmp_path), ClaimEngine(tmp_path)
    request = ReviewRequest(task_id=COLLECT_TASK, surface=surface, goal="Read the original subject",
                            session_root=str(tmp_path), retry_key="quota-wave")
    slot = ReviewSlot(slot_id="seat", model="some-route=reviewer", route=ReviewRouteKind.AGENT_SESSION)
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=COLLECT_TASK)
    binding = {**review_operation_binding(request, slot, operation), "pending_invocation_id": token}
    persist_call(tmp_path, task_id=COLLECT_TASK, call_id=f"{operation}_prompt", call_type="review_prompt",
                 payload={"request": asdict(request), "slot": asdict(slot)}, manifest={"review_operation_binding": binding})
    row = {"slot_id": slot.slot_id, "model": slot.model, "route": slot.route.value, "operation_id": operation,
           "pending_invocation_id": token, "operation_state": "in_flight", "late_result_pending": True,
           "recovery_binding": binding}
    ctx._review_frozen_rows = {SURFACE: {slot.slot_id: row}}
    write_task_result(tmp_path, COLLECT_TASK, "running", root_task_id=COLLECT_TASK, task_attempt=1)
    attempt = CommitAttemptRecord("2026-12-14T10:00:00Z", "candidate", "reviewing", task_id=COLLECT_TASK, attempt=1,
                                  paid=True, scope_raw_result={"raw_results": [row]})
    update_state(tmp_path, lambda state: state.record_attempt(attempt))

    body = {"prompt": "Review this candidate", "primaryHarness": "some-route", "harnesses": ["some-route"],
            "scope": {"kind": "project", "root": str(tmp_path)}, "authPreference": "subscription", "mode": "ask", "access": "readonly"}
    delivery = {}
    if ending == "plan-refused":
        from ouroboros.review_execution import SessionInvocation
        from ouroboros.review_session_preparation import prepare_review_session_request

        invocation = SessionInvocation(task_id=COLLECT_TASK, surface=surface, slot_id=slot.slot_id, timeout_sec=90,
                                       instructions="Read the plan.", source_delivery=delivery)
        route = SimpleNamespace(route_id="some-route", model="reviewer", effort="high", profile_id="")
        body = prepare_review_session_request(invocation, route, prompt="ROOM ROW " * 1_000, root=str(tmp_path),
            thread_id="", schema_asked=False, source_root=tmp_path, input_limit={"prompt_budget": 4_000})
        assert delivery["turn_sources"]["prompt"] and "ROOM ROW" not in body["prompt"]
    engine.before_create_reply = lambda *_: httpx.Response(429, json={
        "code": code, "message": "Window spent", **({"context": {"resetsAt": reset_at}} if reset_at else {})})
    if not close_during_send:
        engine.settle_result = (503, {})  # the original sender records the failure, but gets no closure yet
    source = SimpleNamespace(task_id=COLLECT_TASK, root_task_id=COLLECT_TASK, drive_root=tmp_path)
    with engine.gateway() as gateway:
        assert custody.record_start_requested(tmp_path, task_id=COLLECT_TASK, root_task_id=COLLECT_TASK,
            invocation_id=token, idempotency_key=token, operation_id=operation, slot_id=slot.slot_id, surface=surface,
            request=body, route="some-route", daemon_store_id=engine.store, source=f"review_substrate:{surface}",
            work_order_source_request=delivery,
            **claims.opt_in(gateway))
        with pytest.raises(ClaudexorUnavailable) as failure:
            owner_pause.run_operation(source, claims.armed(tmp_path, token, COLLECT_TASK,
                lambda: gateway.start_run(body, idempotency_key=token), first=True, required=True))
    if close_during_send:
        assert isinstance(failure.value, ClaudexorSubscriptionWindowExhausted)
        assert (failure.value.code, failure.value.status_code, failure.value.reset_at) == (code, 429, reset_at)
    else:
        assert failure.value.code == "engine_claim_unsettled"
        assert not failure.value.status_code
    saved = custody.invocation_record(tmp_path, token)
    assert saved["state"] == ("failed_definite" if close_during_send else "pending")
    assert saved[inv.CLAIM_FAILURE] == {"code": code, "status_code": 429, **({"reset_at": reset_at} if reset_at else {})}

    custody._CUSTODY.clear()  # recover from durable request, failure and claim, not the live exception or run cache
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: engine.gateway())
    if ending == "plan-unknown":
        from ouroboros.plan_record import empty_record, participant_patch
        from ouroboros.tools.plan_review import render_record
        from ouroboros.tools.plan_review_runtime import collect_plan_participant, plan_participant_observation

        seat = {**row, "seat_id": slot.slot_id, "status": "pending"}
        pending, _ = collect_plan_participant(tmp_path, COLLECT_TASK, {"retry_key": request.retry_key}, seat, usage_ctx=ctx)
        facts = plan_participant_observation(pending)
        update = participant_patch(seat, facts)
        assert set(update) == {"error"} and update["error"].startswith("Recorded transport status 429. ")
        assert not participant_patch({**seat, **update}, facts)
        assert not participant_patch({**seat, "operation_id": "a later operation"}, facts)
        assert not participant_patch({**seat, "status": "answered"}, facts)
        ask = {"ask_id": "a1", "revision": None, "participants": [{**seat, **update}]}
        assert "dispatch not confirmed (Recorded transport status 429." in render_record({**empty_record(), "asks": [ask]}, {})
        assert engine.creates == [(token, engine.store, body)]
        return
    if ending == "plan-refused":
        from ouroboros.plan_record import participant_patch
        from ouroboros.tools.plan_review_runtime import _plan_row_from_actor

        actor, disposition = review_operation._observe_delegated_review(tmp_path, request, slot, row, operation)
        assert (disposition, actor.operation_state, actor.failure_code) == (review_operation.COLLECTED, "settled", code)
        assert not actor.usage.get("delegated_run_id")
        assert actor.usage["review_source_delivery"]["turn_sources"] == delivery["turn_sources"]
        projected = _plan_row_from_actor(asdict(actor), slot)
        seat = {"status": "pending", "room_delivery": {"conversation_rows": 1, "conversation_inline_rows": 1}}
        assert participant_patch(seat, {"status": "failed", "prompt_paged": projected["prompt_paged"]})["room_delivery"] == {
            "conversation_rows": 1, "conversation_inline_rows": 0, "prepared_inline_rows": 1}
        assert engine.creates == [(token, engine.store, body)] and engine.settle_requests == [(token, None)]
        return
    if ending in {"accepted", "unknown"}:
        if ending == "accepted":
            engine.settle_result = (200, {"status": "accepted_unretained", "acceptedAs": {"kind": "job", "id": "original-job"}})
        for _ in range(2):
            actor = collect_recorded_commit_actor(ctx, SURFACE, slot.slot_id, request.retry_key)
            assert actor["error"].startswith("Recorded transport status 429. "), actor
            assert actor["error"].count("Recorded transport status") == 1
            assert (actor["operation_state"], actor["usage"]["engine_claim"]) == (
                ("custody_lost", "accepted") if ending == "accepted" else ("in_flight", "unknown"))
        assert custody.invocation_record(tmp_path, token)["state"] == "pending"
        assert engine.creates == [(token, engine.store, body)] and not engine.cancels
        return
    engine.settle_result = None
    actor = collect_recorded_commit_actor(ctx, SURFACE, slot.slot_id, request.retry_key)
    assert (actor["operation_state"], actor["failure_code"], actor.get("reset_at", "")) == ("settled", code, reset_at)
    assert not actor["error"].startswith("Recorded transport status")
    assert actor["failure_details"]["claim_resolution"]["cost_kind"] == "unknown"
    observed_settles = list(engine.settle_requests)
    assert observed_settles == [(token, None)] * (1 if close_during_send else 2)

    bound, lookup = lookup_recorded_continuation_start(tmp_path, request, slot, row, token)
    assert not bound and (lookup.operation_state, lookup.failure_code, lookup.reset_at) == ("settled", code, reset_at)
    with pytest.raises(ReviewRouteUnavailable) as recovered:
        recover_review_start(custody, tmp_path, token, COLLECT_TASK, SURFACE, slot_id=slot.slot_id, operation_id=operation)
    assert (recovered.value.code, recovered.value.reset_at, recovered.value.engine_claim) == (code, reset_at, "refused")

    repair_held_attempts(tmp_path, load_state(tmp_path))  # the checkout's maintenance repair, with no producer outcome
    repaired = load_state(tmp_path).attempts[-1].scope_raw_result["raw_results"][0]
    assert (repaired["operation_state"], repaired["failure_code"], repaired.get("reset_at", "")) == ("settled", code, reset_at)
    saved = custody.invocation_record(tmp_path, token)
    assert saved["state"] == "failed_definite" and saved[inv.RECEIPT]["status"] == "refused"
    assert engine.settle_requests == observed_settles and engine.creates == [(token, engine.store, body)]
    assert not engine.commands and not engine.cancels


def test_a_bound_run_supersedes_its_plan_seats_unconfirmed_start_until_the_run_settles(tmp_path, monkeypatch):
    """A lost create left a Plan seat awaiting dispatch beside its recorded transport status. A later read of the same
    operation's claim binds the run while it still runs (``pending_claim_observation``): the seat takes the binding,
    drops the start's diagnostic and stays pending. It never replaces another operation, a settled or unknown outcome
    or another run, and the run's own settlement still lands. A sibling's later callback that replays custody's earlier
    in-flight copy of the seat neither unbinds the run nor restores the start's diagnostic."""
    from dataclasses import asdict
    from types import SimpleNamespace

    from ouroboros import plan_record
    from ouroboros.plan_record import awaits_dispatch, empty_record, participant_patch
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_records import ReviewActorRecord, ReviewSlot
    from ouroboros.review_session_usage import bound_run_pending
    from ouroboros.tools.plan_ask import reply_facts_from_row, settle_released_reply
    from ouroboros.tools.plan_review import render_record
    from ouroboros.tools.plan_review_runtime import collect_plan_participant, plan_participant_observation

    operation = "bound-review-operation"
    slot = ReviewSlot(slot_id="seat", model="some-route=reviewer", route=ReviewRouteKind.AGENT_SESSION)
    stale = "Recorded transport status 429. The engine has not decided this start yet."
    seat = {"seat_id": slot.slot_id, "model": slot.model, "route": slot.route.value, "status": "pending",
            "operation_id": operation, "pending_invocation_id": "bound-invocation", "operation_state": "in_flight",
            "late_result_pending": True, "error": stale}
    ask = {"ask_id": "a1", "revision": None, "retry_key": "bound-wave"}

    def shown(participant):
        return render_record({**empty_record(), "asks": [{**ask, "participants": [participant]}]}, {})

    def still_running(_root, *, row, **_kw):  # the claim's settlement bound the run; its outcome is not available yet
        return asdict(bound_run_pending(review_custody._frozen_actor(row, slot), "run-1", {}, lookup_only=True))

    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", still_running)
    assert awaits_dispatch(seat) and f"dispatch not confirmed ({stale})" in shown(seat)
    row, _ = collect_plan_participant(tmp_path, "task-1", ask, seat, usage_ctx=None)
    facts = plan_participant_observation(row)
    assert participant_patch(seat, facts) == {"delegated_run_id": "run-1", "error": ""}
    bound = {**seat, **participant_patch(seat, facts)}
    assert bound["status"] == "pending" and not awaits_dispatch(bound)
    assert "dispatch not confirmed" not in shown(bound) and "Recorded transport status" not in shown(bound)
    assert not participant_patch(bound, facts)  # a repeat writes nothing
    row, observed = collect_plan_participant(tmp_path, "task-1", ask, bound, usage_ctx=None)
    assert row is None and observed == bound  # nothing new to deliver
    for other in ({"operation_id": "a later operation"}, {"status": "answered"}, {"unresolved": True},
                  {"settlement_deferred": True}, {"delegated_run_id": "run-0"}):
        assert not participant_patch({**seat, **other}, facts), other

    # Recorded: the seat's own callback left it in flight, the free read bound its run, then a sibling settles.
    sibling = ReviewSlot(slot_id="sibling", model="other-route=reviewer", route=ReviewRouteKind.AGENT_SESSION)
    sibling_seat = {"seat_id": sibling.slot_id, "model": sibling.model, "route": sibling.route.value, "status": "pending",
                    "operation_id": "sibling-operation"}
    plan_record.append_ask(tmp_path, "task-1", {**ask, "participants": [seat, sibling_seat]})
    plan_record.update_participant(tmp_path, "task-1", ask_id="a1", seat_id=slot.slot_id, facts=facts, retry_key="bound-wave")
    in_flight = ReviewActorRecord(slot.slot_id, slot.model, "error", error=stale, operation_id=operation,
                                  operation_state="in_flight", late_result_pending=True)
    failed = ReviewActorRecord(sibling.slot_id, sibling.model, "error", error="run ended failed",
                               operation_id="sibling-operation", failure_code="run_failed")
    settle_released_reply(
        SimpleNamespace(drive_root=tmp_path, task_id="task-1"), task_id="task-1", actor=failed,
        request=SimpleNamespace(surface="plan_review", retry_key="bound-wave", reconciliation_identity={"plan_ask_id": "a1"}),
        settled_wave={slot.slot_id: review_custody.RELEASED_UNRESOLVED, sibling.slot_id: "error"},
        settled_actors={slot.slot_id: {"actor": in_flight, "slot": slot}, sibling.slot_id: {"actor": failed, "slot": sibling}})
    recorded = {p["seat_id"]: p for p in plan_record.load_plan_record(tmp_path, "task-1")["asks"][0]["participants"]}
    assert recorded[sibling.slot_id]["status"] == "failed"
    assert {k: recorded[slot.slot_id].get(k) for k in ("status", "delegated_run_id", "error")} == {
        "status": "pending", "delegated_run_id": "run-1", "error": ""}

    reply = '{"prose": "The rollback path is missing.", "objections": [], "withdrawn": []}'
    answer = ReviewActorRecord(slot.slot_id, slot.model, "ok", raw_text=reply, operation_id=operation,
                               usage={"delegated_run_id": "run-1"})
    monkeypatch.setattr(review_operation, "collect_recorded_review_actor", lambda _root, **_kw: asdict(answer))
    row, _ = collect_plan_participant(tmp_path, "task-1", ask, bound, usage_ctx=None)
    settled = participant_patch(bound, reply_facts_from_row(row))
    assert (settled["status"], settled["reply"]["prose"], settled["delegated_run_id"]) == (
        "answered", "The rollback path is missing.", "run-1")
    assert not settled["error"]
