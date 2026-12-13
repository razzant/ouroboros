"""An explicit continuation of a stopped session reviewer, through the public ``review_change`` handler.

A two-seat wave (an API seat and a delegated seat) settles with the delegated run stopped by
the engine with continuable work. Nothing continues it on its own; the result offers the seat.
``review_reference`` + ``continue_seats`` then records one choice in the existing ledger record
and sends ONE successor run of the same seat in the same wave, built from the seat's original
start body. Only the Claudexor engine and the API seat's model are scripted; the wave, attempt
rows, ledger, custody, projections and collection are real.
"""
from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from ouroboros import delegate_custody, review_continuation, review_ledger
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.review_ledger import ledger_root, load_record
from ouroboros.review_state import load_state
from tests._review_session_route_shared import FakeGateway, _owned_gateway_uses_each_test_transport  # noqa: F401
from tests._review_session_route_shared import _terminal_detail, fake_route as _fake_route
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
from tests.test_receptive_commit_review import _git, _join, _parent, _produce
from tests.test_receptive_commit_review import author as _author

author, fake_route = _author, _fake_route
SESSION_ANSWER = "CONTINUED-SEAT-ANSWER"
RESUMABLE = {"cause": "pool_exhausted", "resetsAt": None, "limitWindow": None, "limitEvidence": None,
             "carriers": ["native", "packet"], "limitCode": None, "session": None,
             "workspace": {"kind": "none", "root": None}}


class _Engine:
    """One run per Idempotency-Key; a scripted fate per run: ``stop`` (failed with continuable work and
    partial output) or ``answer``; continuation starts may be refused or lose their reply."""

    def __init__(self):
        self.keys, self.posts, self.fates = {}, [], {"run-1": "stop"}
        self.refuse_next, self.lose_next = None, False
        self.store = ""  # "": an engine whose receipts name no store; else the store that admits every start

    def start(self, gateway, request, idempotency_key):
        gateway.start_requests.append(dict(request))
        self.posts.append((dict(request), str(idempotency_key)))
        if "continueFrom" in request and self.refuse_next is not None:
            refusal, self.refuse_next = self.refuse_next, None
            raise refusal
        run_id = self.keys.setdefault(str(idempotency_key), f"run-{len(self.keys) + 1}")
        self.fates.setdefault(run_id, "answer")
        if "continueFrom" in request and self.lose_next:
            self.lose_next = False
            raise ClaudexorUnavailable("daemon_unreachable", "accepted, reply lost")
        return {"runId": run_id, "runDir": "/tmp/fake-run", **({"storeId": self.store} if self.store else {})}

    def detail(self, gateway, run_id):
        from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

        gateway.run_gets.append(run_id)
        if self.fates.get(run_id) == "stop":
            result = _terminal_detail("PARTIAL: read three files, two left", state="failed", conformance="")
            result["summary"].update(spendUsd=0.25, failure={"code": "credential_pool_exhausted",
                                                             "safeMessage": "Account limit reached during review"},
                                     resumable=copy.deepcopy(RESUMABLE), outcomeFacts={"work_state": "unfinished"})
            return result
        answer = {"change": [], "change_clean": True, "coupling": [
            {"item": item, "verdict": "PASS", "severity": "advisory", "reason": SESSION_ANSWER}
            for item in sorted(SCOPE_REQUIRED_ITEMS)]}
        result = _terminal_detail(json.dumps(answer), conformance="passed")
        result["summary"].update(spendUsd=0.5, continuity=[{"carrier": "native", "cause": "pool_exhausted"}])
        return result


@pytest.fixture
def stopped_wave(author, fake_route, monkeypatch, request):
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools import review
    from ouroboros.triad_review import REVIEW_TWO_PART_OBJECT_CONTRACT

    a = author
    api, session = ReviewRouteKind.API_CHAT, ReviewRouteKind.AGENT_SESSION
    assignments = [("first", "m1", api), ("second", "fake-review=fake-small", session)]
    variant = getattr(request, "param", False)
    access = "workspace_write" if variant == "writable" else "readonly"
    if variant is True:  # a real quorum can settle even with the session seat stopped
        assignments.append(("third", "m2", api))
    slot_ids, models, routes = map(list, zip(*assignments))
    set_review_pool(monkeypatch, pool_roster(*(
        pool_seat(slot, f"test/{model}", delivery="native") if route == api
        else pool_seat(slot, model, kind="agent_session", access=access) for slot, model, route in assignments)))
    n = len(assignments)
    plan = {"models": models, "routes": routes, "efforts": ["high"] * n,
            "slot_ids": slot_ids, "use_local": [False] * n, "subagent_ids": [""] * n,
            "session_targets": [model if route == session else "" for _, model, route in assignments],
            "session_accesses": [access if route == session else "" for _, _, route in assignments],
            "session_profiles": [""] * n, "retrieves": [True] * n, "parts": [("change", "coupling")] * n,
            "session_tasks": ["Review this candidate."] * n,
            "session_policies": [{"output_contract": REVIEW_TWO_PART_OBJECT_CONTRACT}] * n,
            "brief_shas": ["brief-sha"] * n}

    def prepared(ctx, commit_message, review_rebuttal="", repo_dir=None, goal="", scope="", subject=None):
        root = subject.review_root if subject is not None else ctx.repo_dir
        return ({"prompt": "Review this candidate.", "models": list(plan["models"]), "stable_prefix_len": 0,
                 "routes": list(routes), "session_task": "", "target_repo": root,
                 "row_plan": json.loads(json.dumps(plan, default=str)) | {"routes": list(routes)},
                 "layer": "core", "brief_texts": {"brief-sha": "Review this candidate."}}, None, False)
    monkeypatch.setattr(review, "_prepare_unified_review", prepared)
    engine = _Engine()
    monkeypatch.setattr(FakeGateway, "start_run", lambda self, request, *, idempotency_key="": engine.start(
        self, request, idempotency_key))
    monkeypatch.setattr(FakeGateway, "get_run", lambda self, run_id, **_kw: engine.detail(self, run_id))
    monkeypatch.setattr(FakeGateway, "agent_capabilities", lambda self: {
        "harnesses": [dict(FakeGateway.catalog_entry)], "runControlKeys": ["continueFrom"]})
    if variant == "writable":
        monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
        original_init = FakeGateway.__init__

        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.engine_version = "3.22.0"
            self.ensure_full_access = lambda root: {"allowFullAccess": True}

        monkeypatch.setattr(FakeGateway, "__init__", init)
    _git(a.repo, "add", "change.py")
    a.engine = engine
    a.reviewer.release()
    return a


def _call(a, **kwargs):
    from ouroboros.tools.review_change import _handle_review_change

    outcome = {}

    def run():
        with _parent(a):
            outcome["result"] = _handle_review_change(a.ctx, **kwargs)
    _join(_produce(a, run))
    text = outcome["result"]
    return json.JSONDecoder().raw_decode(text, 0 if text.startswith("{") else text.index("\n{") + 1)[0]


def _wave(a):
    return _call(a, root="system_repo", subject="index", goal="Raise the value.", scope="change.py only")


def _seat(a, record_id, seat_id="second"):
    return {row["seat_id"]: row for row in load_record(ledger_root(a.ctx), record_id)["rows"]}[seat_id]


def _session_posts(a):
    return [(body, key) for body, key in a.engine.posts]


def test_a_chosen_stopped_seat_continues_once_in_the_same_wave_from_its_original_request(stopped_wave):
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    assert first["state"] == "settled" and len(a.engine.posts) == 1  # nothing continued the stop on its own
    offer = first["continuable_seats"]
    stopped = _seat(a, record_id)
    assert [item["seat_id"] for item in offer] == ["second"] and offer[0]["operation_id"] == stopped["operation_id"]
    assert offer[0]["run_id"] == "run-1" and offer[0]["engine_stop"]["cause"] == "pool_exhausted"
    revision = load_record(ledger_root(a.ctx), record_id)["revision"]

    continued = _call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    assert continued["state"] == "settled" and continued["reused"] is False, continued
    (original, _key0), (successor, key) = a.engine.posts
    assert successor["continueFrom"] == "run-1"
    changed = {name for name in set(original) | set(successor) if original.get(name) != successor.get(name)}
    assert changed <= {"prompt", "maxSeconds", "continueFrom"}, changed  # every other control byte for byte
    assert "stopped before it finished" in successor["prompt"] and "Account limit reached" in successor["prompt"]
    seat = _seat(a, record_id)
    decision = seat["continuations"][0]
    assert key == decision["invocation_id"] and seat["operation_id"] == decision["operation_id"]
    assert seat["status"] == "responded" and seat["superseded_operation_ids"] == [stopped["operation_id"]]
    assert seat["prior_operations"][0]["operation_id"] == stopped["operation_id"]
    assert seat["prior_operations"][0]["failure_code"] == "credential_pool_exhausted"
    assert seat["outcome"]["usage_ref"]["continuity"] == [{"carrier": "native", "cause": "pool_exhausted"}]
    record = load_record(ledger_root(a.ctx), record_id)
    assert record["revision"] > revision and record["cost"] == review_ledger.record_cost(record["rows"])
    assert any(ref.get("role") == "failure" for ref in seat.get("historical_source_refs") or [])
    attempt_row = next(row for row in load_state(a.data).attempts[-1].triad_raw_results if row["slot_id"] == "second")
    assert attempt_row["operation_id"] == decision["operation_id"]

    # The same choice rejoins its one successor: no send, no new revision.
    again = _call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": stopped["operation_id"]}])
    assert again["continuation"]["continued"][0]["rejoined"] is True
    assert len(a.engine.posts) == 2 and load_record(ledger_root(a.ctx), record_id)["revision"] == record["revision"]
    refused = _call(a, review_reference=reference, continue_seats=[
        {"seat_id": "first", "operation_id": _seat(a, record_id, "first")["operation_id"]}])
    assert refused["status"] == "refused" and refused["reason"] == "not_a_session_route" and len(a.engine.posts) == 2
    answered = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": seat["operation_id"]}])
    assert answered["reason"] == "not_continuable" and len(a.engine.posts) == 2  # its usable verdict stands


def test_a_successor_refused_after_its_post_stays_unknown_and_its_repeat_choice_replays_it(stopped_wave):
    """An engine 404 answering the successor's entered POST is no proof it created nothing (#3138): the successor
    is never ``failed_definite``, the seat stays owed and offers no new choice, and the author's repeated choice
    rejoins it by replaying the same key and bytes (``review_continuation``'s rule for an UNKNOWN send)."""
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    a.engine.refuse_next = ClaudexorUnavailable("predecessor_unknown", "no run owned by this daemon", status_code=404)
    refused = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])
    seat = _seat(a, record_id)
    successor = seat["continuations"][0]["operation_id"]
    token = seat["continuations"][0]["invocation_id"]
    assert delegate_custody.invocation_record(a.data, token)["state"] == "pending"
    assert (refused["state"], refused["continuable_seats"]) == ("pending", [])  # owed, not offered anew
    assert (seat["operation_id"], seat["status"], seat["operation_state"]) == (successor, "pending", "in_flight")
    (_first, _k), (refused_post, refused_key) = a.engine.posts
    rejoined = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])
    assert rejoined["continuation"]["continued"][0]["rejoined"] is True and rejoined["state"] == "settled"
    assert a.engine.posts[-1] == (refused_post, refused_key) == (refused_post, token) and len(a.engine.posts) == 3
    assert delegate_custody.invocation_record(a.data, token)["state"] == "started"
    assert _seat(a, record_id)["status"] == "responded" and len(_seat(a, record_id)["continuations"]) == 1

    answered = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": successor}])
    assert answered["reason"] == "not_continuable" and len(a.engine.posts) == 3  # its usable verdict stands


def test_an_unknown_successor_start_replays_the_same_key_and_bytes_never_a_new_generation(stopped_wave):
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    a.engine.lose_next = True  # the engine accepted the successor; its reply was lost
    answered = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])
    assert answered["state"] == "settled" and _seat(a, record_id)["status"] == "responded"
    (_first, _k), (lost, lost_key), (replayed, replay_key) = a.engine.posts
    assert replay_key == lost_key and replayed == lost and a.engine.keys[lost_key] == "run-2"
    assert len(_seat(a, record_id)["continuations"]) == 1  # one decision, one run; no new generation


def test_an_accepted_successor_whose_reply_was_lost_is_rejoined_with_the_same_key_and_bytes(stopped_wave, monkeypatch, tmp_path):
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    original_detail = a.engine.detail
    models = {"run-1": "fake-stopped-model", "run-2": "fake-successor-model"}

    def detail_with_final_attempt(gateway, run_id):
        detail = original_detail(gateway, run_id)
        run_dir = tmp_path / run_id
        final = run_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        (final / "telemetry.yaml").write_text(json.dumps({
            "run_id": run_id, "final_attempt_id": "a01", "attempts": [{
                "attempt_id": "a01", "harness_id": "fake-review", "observed_model": models[run_id],
            }],
        }), encoding="utf-8")
        detail["summary"].update(runId=run_id, runDir=str(run_dir))
        return detail

    monkeypatch.setattr(a.engine, "detail", detail_with_final_attempt)
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    stopped = _seat(a, record_id)
    published = ledger_record_panel(load_record(ledger_root(a.ctx), record_id))
    assert published["actors"][1]["executions"] == [{"kind": "harness", "harness_id": "fake-review", "model": models["run-1"]}]
    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, [{"seat_id": "second", "operation_id": named}])
    record = load_record(ledger_root(a.ctx), record_id)
    reopened = record["rows"][1]
    decision = reopened["continuations"][0]
    assert "physical_dispatch_observed" not in reopened and reopened["effective"]["source"] == "requested"
    assert ledger_record_panel(record)["actors"][1]["executions"] == []
    assert reopened["prior_operations"][-1]["effective"] == stopped["effective"]
    assert all(ref["role"] == "prompt" for ref in reopened["source_refs"])
    assert any(ref["role"] == "failure" for ref in reopened["historical_source_refs"])
    body = delegate_custody.invocation_record(a.data, decision["invocation_id"])["request"]
    FakeGateway().start_run(body, idempotency_key=decision["invocation_id"])  # accepted; its process ended unbound
    delegate_custody._CUSTODY.clear()
    collected = _call(a, review_reference=reference)
    assert collected["state"] == "settled" and _seat(a, record_id)["status"] == "responded"
    settled = ledger_record_panel(load_record(ledger_root(a.ctx), record_id))
    assert settled["actors"][1]["executions"] == [{"kind": "harness", "harness_id": "fake-review", "model": models["run-2"]}]
    seat = _seat(a, record_id)
    assert seat["operation_id"] == decision["operation_id"] and seat["requested"] == stopped["requested"]
    assert seat["prior_operations"][-1]["effective"] == stopped["effective"]
    (_first, _k), (lost, lost_key), (replayed, replay_key) = a.engine.posts
    assert replay_key == lost_key == decision["invocation_id"] and replayed == lost == body
    assert a.engine.keys[replay_key] == "run-2" and len(_seat(a, record_id)["continuations"]) == 1


@pytest.mark.parametrize("admitted,serving,ephemeral", [
    pytest.param("store-a", "store-a", True, id="store-a-store-a"),
    pytest.param("store-a", "store-b", True, id="store-a-store-b"),
    pytest.param("store-a", "store-b", False, id="store-a-store-b-registered"),
    pytest.param("", "store-b", True, id="-store-b"),
])
def test_a_successor_is_sent_only_into_the_store_that_admitted_its_stopped_run(stopped_wave, monkeypatch,
                                                                               admitted, serving, ephemeral):
    """Wrong store: no START or carried successor, even without registration. Return to A: same token, one POST.
    A predecessor bound to no store keeps the earlier replay rule."""
    from ouroboros import delegate_registration_policy

    a = stopped_wave
    a.engine.store = admitted
    monkeypatch.setattr(delegate_registration_policy, "ephemeral_scope", lambda *_a, **_kw: ephemeral)
    monkeypatch.setattr(FakeGateway, "store_identity", admitted, raising=False)
    looked_up = []

    def lookup(self, _request, *, idempotency_key):
        looked_up.append((self.store_identity, idempotency_key))
        return {"status": "not_found", "storeId": self.store_identity}

    monkeypatch.setattr(FakeGateway, "operations", lambda self: [{"method": "POST", "path": "/v2/runs/lookup"}],
                        raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    assert delegate_custody.replay(a.data)["run-1"].daemon_store_id == admitted
    assert bool(a.engine.posts[0][0]["scope"].get("ephemeral")) is ephemeral
    a.engine.store = serving  # the engine now serves another store, or the same one again
    monkeypatch.setattr(FakeGateway, "store_identity", serving, raising=False)
    before = len(FakeGateway.instances)
    choice = [{"seat_id": "second", "operation_id": named}]
    result = _call(a, review_reference=reference, continue_seats=choice)
    [decision] = _seat(a, record_id)["continuations"]
    token = decision["invocation_id"]
    if admitted and admitted != serving:
        assert (result["status"], result["reason"]) == ("decided_unsent", "invocation_store_unproven"), result
        assert not looked_up and not any(g.project_lookups or g.registrations or g.removals
                                        for g in FakeGateway.instances[before:])
        assert delegate_custody.invocation_record(a.data, token) is None
        row = next(r for r in load_state(a.data).attempts[-1].triad_raw_results if r["slot_id"] == "second")
        assert row["operation_id"] == named  # no carried START that custody could mistake for a possible send
        assert len(a.engine.posts) == 1 and token not in a.engine.keys
        a.engine.store = serving = admitted
        monkeypatch.setattr(FakeGateway, "store_identity", serving)
        result = _call(a, review_reference=reference, continue_seats=choice)
        assert result["continuation"]["continued"][0]["rejoined"] is True, result
    start = delegate_custody.invocation_record(a.data, token)
    assert start["daemon_store_id"] == admitted and start["state"] == "started"
    assert a.engine.posts[1:] == [(start["request"], token)] and start["request"]["continueFrom"] == "run-1"
    assert looked_up == [(serving, token)]
    seat = _seat(a, record_id)
    assert seat["status"] == "responded" and seat["continuations"] == [decision]
    assert _call(a, review_reference=reference, continue_seats=choice)["state"] == "settled"
    assert len(a.engine.posts) == 2
    delegate_custody._CUSTODY.clear()
    successor = a.engine.keys[token]
    assert delegate_custody.replay(a.data)[successor].daemon_store_id == serving  # its own receipt's store


def test_a_pause_before_the_first_post_holds_the_selected_start_and_resume_sends_that_key_once(stopped_wave, monkeypatch):
    """Real transitions on one synthetic wave: the choice records its successor START never handed off, then the
    deciding task enters a budget pause before the first POST. Nothing is sent and the START is held with its exact key
    and bytes. After Resume and a process restart a collection sends that same START once; while it is being sent, a
    competing reader already finds it handed off, so no pause could claim it unsent any more."""
    from ouroboros import budget_pause, review_session_custody

    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    pausing, real = {"on": False}, review_session_custody.prepare_continuation_send

    def pause_then_prepare(*args, **kwargs):  # the step every continuation POST takes after its START exists
        pausing["on"] = True
        return real(*args, **kwargs)
    monkeypatch.setattr(review_session_custody, "prepare_continuation_send", pause_then_prepare)
    monkeypatch.setattr(budget_pause, "dispatch_fenced", lambda task: pausing["on"] and task == a.ctx.task_id)
    _call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    decision = _seat(a, record_id)["continuations"][0]
    token = decision["invocation_id"]
    held = delegate_custody.invocation_record(a.data, token)
    assert pausing["on"] and len(a.engine.posts) == 1, "nothing was POSTed under the pause"
    assert (held["state"], held["handoff"]) == ("pending", "unsent") and held["request"]["continueFrom"] == "run-1"
    assert _seat(a, record_id)["operation_state"] == "in_flight", "held for Resume, not lost"
    pausing["on"] = False  # Resume
    monkeypatch.setattr(review_session_custody, "prepare_continuation_send", real)
    delegate_custody._CUSTODY.clear()  # and a restart
    during, send = [], a.engine.start

    def competing_reader_then_send(gateway, request, key):
        during.append(delegate_custody.invocation_record(a.data, key).get("handoff"))
        return send(gateway, request, key)
    a.engine.start = competing_reader_then_send
    collected = _call(a, review_reference=reference)
    assert collected["state"] == "settled" and SESSION_ANSWER in json.dumps(_seat(a, record_id)), collected
    assert [key for _body, key in a.engine.posts[1:]] == [token] and a.engine.posts[1][0] == held["request"]
    assert during == ["entered"], "handed off before the transport call"
    assert _seat(a, record_id)["continuations"] == [decision]


def test_a_choice_recorded_before_a_crash_is_sent_only_by_an_explicit_collection(stopped_wave, monkeypatch):
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    real = review_continuation._start_requested
    monkeypatch.setattr(review_continuation, "_start_requested", lambda *a_, **k: (_ for _ in ()).throw(
        OSError("process ended after the choice")))
    unsent = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])
    assert unsent["status"] == "decided_unsent" and "OSError" in unsent["message"], unsent  # recorded, not refused
    seat = _seat(a, record_id)
    token = seat["continuations"][0]["invocation_id"]
    assert seat["status"] == "pending" and delegate_custody.invocation_record(a.data, token) is None
    assert len(a.engine.posts) == 1  # decided, never sent
    from ouroboros import review_pause
    stale = [{"slot_id": "second", "operation_id": named, "status": "error", "operation_state": "settled",
              "error": "a stale predecessor read", "parts": ["change", "coupling"]}]
    coordinates = {"record_id": record_id, "drive_root": str(a.data), "canonical_root": str(ledger_root(a.ctx)),
                   "retry_key": load_state(a.data).attempts[-1].review_retry_key}
    assert review_pause._settle_left_record(coordinates, stale, final=False)["state"] == "pending"
    monkeypatch.setattr(review_continuation, "_start_requested", real)
    collected = _call(a, review_reference=reference)
    assert collected["state"] == "settled" and collected["continuation"]["repaired"] == ["second"]
    assert len(a.engine.posts) == 2 and a.engine.posts[1][1] == token


def _waiting_choice(a, monkeypatch, reference, choice):
    """The choice runs as its author's call and is seen to wait on a chosen operation this process still publishes."""
    import threading

    from ouroboros import review_custody
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_receptive_commit_review import _parent

    entry = review_custody.ActiveReviewAttempt(key="still-publishing", operation_id=choice[0]["operation_id"])
    with review_custody._ACTIVE_LOCK:
        review_custody._ACTIVE[entry.key] = entry
    waiting, wait, outcome = threading.Event(), review_continuation._await_publication, {}
    monkeypatch.setattr(review_continuation, "_await_publication", lambda *args: (waiting.set(), wait(*args))[1])

    def run():
        with _parent(a):
            outcome["text"] = _handle_review_change(a.ctx, review_reference=reference, continue_seats=choice)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert waiting.wait(30), "the choice never reached the publication wait"

    def finish():
        thread.join(30)
        assert not thread.is_alive(), "the waiting choice did not end"
        with review_custody._ACTIVE_LOCK:
            review_custody._ACTIVE.pop(entry.key, None)
        return json.loads(outcome["text"])
    return finish


@pytest.mark.parametrize("ending", ["pause", "window"])
def test_a_choice_waiting_on_a_publishing_operation_ends_at_pause_or_its_window_and_decides_nothing(
        stopped_wave, monkeypatch, ending):
    from datetime import timedelta

    from ouroboros import budget_pause, deadline_utils
    from ouroboros.deadline_utils import parse_deadline_ts
    from tests.test_receptive_commit_review import TASK

    a = stopped_wave
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")  # the stopped run had a window to keep
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    choice = [{"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}]
    before = load_record(ledger_root(a.ctx), record_id)
    finish = _waiting_choice(a, monkeypatch, reference, choice)
    if ending == "pause":
        budget_pause.begin_dispatch_fence(TASK)
    else:  # the stopped run's own window, which the choice would continue, ends while it waits
        from ouroboros import delegate_invocation

        end = parse_deadline_ts(review_continuation._window_end(
            delegate_custody.custody_root(a.ctx), delegate_invocation.operation_record(
                delegate_custody.custody_root(a.ctx), choice[0]["operation_id"], "second")))
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: end + timedelta(seconds=1))
    try:
        refused = finish()
    finally:
        budget_pause.end_dispatch_fence(TASK)
    assert refused["status"] == "refused", refused
    assert refused["reason"] == ("stopped_or_paused" if ending == "pause" else "window_spent"), refused
    assert load_record(ledger_root(a.ctx), record_id) == before and len(a.engine.posts) == 1  # decided nothing
    if ending == "window":
        assert not refused["continuable_seats"]
        [gap] = refused["continuation_unavailable"]
        assert (gap["seat_id"], gap["operation_id"], gap["reason"]) == ("second", choice[0]["operation_id"], "window_spent")
        assert "still published its settlement" in refused["message"]
    if ending == "pause":  # after Resume, and once the worker has published, the same choice continues
        continued = _call(a, review_reference=reference, continue_seats=choice)
        assert continued["state"] == "settled" and len(a.engine.posts) == 2, continued


@pytest.mark.parametrize("expires_during_admission", [False, True])
def test_a_choice_at_a_reached_budget_fence_decides_and_sends_nothing_and_with_room_it_continues(
        stopped_wave, monkeypatch, expires_during_admission):
    """No Pause fence anywhere; the task's own known spend has reached its fence. The successor would be new
    generation, so the known-spend admission every review wave rides refuses it at $0 before anything is decided;
    collecting the paid record stays free, and under a raised fence the same choice continues."""
    import threading

    from ouroboros import usage_accounting as ua
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_receptive_commit_review import TASK, _parent

    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    choice = [{"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}]
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 0.5)  # the price catalog only; the rule is the product's

    def scope(fence):
        return ua.UsageScope(drive_root=a.data, task_id=TASK, root_task_id=TASK, root_limit_usd=fence)
    with ua.usage_scope(scope(5.0)):  # a settled row of this task brings its known spend to the $5 fence
        row = ua.reserve_attempt(ua.AttemptRequest(model="test/m1", provider="test", source="main"))
        ua.mark_dispatched(row)
        ua.settle_attempt(row, {"prompt_tokens": 1, "completion_tokens": 1}, cost_usd=5.0, cost_final=True)

    def call(fence, **kwargs):  # the author's call under the task's usage scope, as the loop binds it
        out = {}

        def run():
            with _parent(a), ua.usage_scope(scope(fence)):
                out["text"] = _handle_review_change(a.ctx, review_reference=reference, **kwargs)
        thread = threading.Thread(target=run)
        thread.start()
        thread.join(60)
        text = out["text"]
        return json.JSONDecoder().raw_decode(text, 0 if text.startswith("{") else text.index("\n{") + 1)[0]
    before = load_record(ledger_root(a.ctx), record_id)
    with monkeypatch.context() as timed:
        if expires_during_admission:
            from datetime import timedelta

            from ouroboros import deadline_utils

            end = deadline_utils.utc_now() + timedelta(minutes=10)
            timed.setattr(review_continuation, "_window_end", lambda *_: end.isoformat())
            admit = review_continuation._admit_new_generation

            def expire_when_refused(*args):
                try:
                    return admit(*args)
                except review_continuation.ContinuationRefused:
                    timed.setattr(deadline_utils, "utc_now", lambda: end + timedelta(seconds=1))
                    raise

            timed.setattr(review_continuation, "_admit_new_generation", expire_when_refused)
        refused = call(5.0, continue_seats=choice)
    assert refused["status"] == "refused" and refused["reason"] == "budget_insufficient", refused
    assert "per-task budget fence $5.000000" in refused["message"] and len(a.engine.posts) == 1
    if expires_during_admission:
        assert not refused["continuable_seats"]
        [gap] = refused["continuation_unavailable"]
        assert (gap["seat_id"], gap["operation_id"], gap["reason"]) == ("second", choice[0]["operation_id"], "window_spent")
    else:
        assert refused["continuable_seats"] == first["continuable_seats"]
    assert load_record(ledger_root(a.ctx), record_id) == before  # nothing decided
    assert call(5.0)["state"] == "settled" and len(a.engine.posts) == 1  # collecting the paid record stays free
    continued = call(50.0, continue_seats=choice)
    assert continued["state"] == "settled" and len(a.engine.posts) == 2, continued


def test_an_author_that_ended_never_sends_a_recorded_choice(stopped_wave, monkeypatch):
    from ouroboros import review_pause
    from ouroboros.late_review_marks import OWED_SET, replay_owed_late_reviews
    from ouroboros.store import open_store
    from ouroboros.task_results import write_task_result

    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    retry_key = load_state(a.data).attempts[-1].review_retry_key
    assert review_pause.owe_unwaited_review(a.ctx, surface="change", retry_key=retry_key, record_id=record_id)
    named = first["continuable_seats"][0]["operation_id"]
    monkeypatch.setattr(review_continuation, "_start_requested", lambda *a_, **k: (_ for _ in ()).throw(OSError("ended")))
    assert _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])[
        "status"] == "decided_unsent"
    write_task_result(a.data, a.ctx.task_id, "failed", chat_id=1)
    with open_store(a.data, write=True) as txn:
        for duty_id, row in txn.set_rows(OWED_SET).items():
            txn.put_row(OWED_SET, duty_id, {**row, "controller": {"pid": 999999, "birth": "dead", "session": "dead"}})
    assert replay_owed_late_reviews(a.data)["settled"] == 1
    settled = load_record(ledger_root(a.ctx), record_id)
    seat = {row["seat_id"]: row for row in settled["rows"]}["second"]
    assert settled["state"] == "settled" and seat["operation_state"] == "not_dispatched"
    assert load_state(a.data).attempts[-1].triad_raw_results[1]["operation_state"] == "not_dispatched"
    assert len(a.engine.posts) == 1


@pytest.mark.parametrize("elapsed", [5, 300])
def test_a_lost_original_start_keeps_its_window_when_recovered(stopped_wave, monkeypatch, elapsed):
    """The real public review/continue handlers: an accepted original POST loses its reply. Recovery may
    collect it after expiry, but a continuation gets only the original time remaining, never a fresh cap."""
    from datetime import datetime, timedelta, timezone

    from ouroboros import deadline_utils, review_custody, utils
    from tests._review_session_route_shared import elapse_during_review_preparation

    a = stopped_wave
    a.engine.store = "store-a"
    original = datetime.now(timezone.utc)
    now = {"value": original}
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "30")
    monkeypatch.setattr(delegate_custody, "utc_now_iso", lambda: now["value"].isoformat())
    monkeypatch.setattr(utils, "utc_now_iso", lambda: now["value"].isoformat())
    monkeypatch.setattr(review_custody, "utc_now", lambda: now["value"])
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: now["value"])
    start = a.engine.start

    def lost_initial(gateway, request, key):
        handle = start(gateway, request, key)
        if len(a.engine.posts) == 1:
            now["value"] = original + timedelta(seconds=elapsed)
            raise ClaudexorUnavailable("daemon_unreachable", "accepted original review; reply lost")
        return handle

    def lookup(gateway, request, *, idempotency_key):
        if idempotency_key not in a.engine.keys:  # an explicitly chosen successor has not been submitted yet
            return {"status": "not_found", "storeId": "store-a"}
        return {"status": "found", "storeId": "store-a", "handle": {
            "jobId": "job-original", "runId": a.engine.keys[idempotency_key], "state": "failed"}}

    monkeypatch.setattr(a.engine, "start", lost_initial)
    monkeypatch.setattr(FakeGateway, "store_identity", "store-a", raising=False)
    monkeypatch.setattr(FakeGateway, "operations", lambda self: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    with monkeypatch.context() as first_clock:
        elapse_during_review_preparation(first_clock, 0.0, slot_id="second")
        first = _wave(a)
        if not first.get("continuable_seats"):
            first = _call(a, review_reference=first["review_reference"])
    assert len(a.engine.posts) == 1 and a.engine.posts[0][0]["maxSeconds"] == 30
    held = delegate_custody.replay(a.data)["run-1"]
    assert held.started_ts == now["value"].isoformat(), "publication time is not rewritten as the old request time"
    assert held.window_origin == original.isoformat() and held.max_seconds == 30
    assert first["state"] == "settled", first
    record_id = first["record_id"]
    choice = [{"seat_id": "second", "operation_id": _seat(a, record_id)["operation_id"]}]
    expected = ("second", choice[0]["operation_id"], "run-1")
    if elapsed > 30:
        assert first["continuable_seats"] == [], first
        [gap] = first["continuation_unavailable"]
        assert (gap["seat_id"], gap["operation_id"], gap["run_id"]) == expected and gap["reason"] == "window_spent"
        before = load_record(ledger_root(a.ctx), record_id)
        refused = _call(a, review_reference=first["review_reference"], continue_seats=choice)
        assert (refused["status"], refused["reason"], refused["continuable_seats"]) == ("refused", "window_spent", [])
        assert len(a.engine.posts) == 1 and load_record(ledger_root(a.ctx), record_id) == before
    else:
        [offer] = first["continuable_seats"]
        assert (offer["seat_id"], offer["operation_id"], offer["run_id"]) == expected
        continued = _call(a, review_reference=first["review_reference"], continue_seats=choice)
        assert continued["state"] == "settled" and len(a.engine.posts) == 2, continued
        assert a.engine.posts[1][0]["continueFrom"] == "run-1"
        assert 0 < a.engine.posts[1][0]["maxSeconds"] <= 30 - elapsed


def test_a_spent_original_window_refuses_at_zero_and_writes_nothing(stopped_wave, monkeypatch):
    a = stopped_wave
    first = _wave(a)
    record_id = first["record_id"]
    before = load_record(ledger_root(a.ctx), record_id)
    monkeypatch.setattr(review_continuation, "_remaining_seconds", lambda *_a: 0)
    refused = _call(a, review_reference=first["review_reference"], continue_seats=[
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    assert refused["status"] == "refused" and refused["reason"] == "window_spent"
    assert load_record(ledger_root(a.ctx), record_id) == before and len(a.engine.posts) == 1


def test_stale_writers_keep_a_reopened_seat_and_its_successor(stopped_wave, monkeypatch):
    """The ledger reducers and the attempt-row writers take only the reopened seat's own successor."""
    from ouroboros.review_state_records import _merge_attempt
    from ouroboros.tools.review_change_custody import settle_collected_attempt

    a = stopped_wave
    first = _wave(a)
    record_id = first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    monkeypatch.setattr(review_continuation, "_start_requested", lambda *a_, **k: True)  # recorded, not sent
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference
    root, attempt, record = resolve_reference(a.ctx, first["review_reference"])
    record, attempt, _facts = continue_or_repair(a.ctx, root, attempt, record, [{"seat_id": "second", "operation_id": named}])
    successor = _seat(a, record_id)["operation_id"]
    stale = {"slot_id": "second", "operation_id": named, "status": "ok", "raw_text": "late old answer"}
    assert review_ledger.settle_from_collected(ledger_root(a.ctx), record_id, [stale])["state"] == "pending"
    assert review_ledger.settle_from_collected(ledger_root(a.ctx), record_id, [{**stale, "operation_id": ""}])["state"] == "pending"
    kept = review_ledger.settle_pending_payload(record, {**record, "rows": [
        {**row, "operation_id": ""} if row["seat_id"] == "second" else row for row in record["rows"]]})
    assert {row["seat_id"]: row for row in kept["rows"]}["second"]["operation_id"] == successor
    old_row = {**next(r for r in attempt.triad_raw_results if r["slot_id"] == "second"), "operation_id": named}
    merged = _merge_attempt(attempt, dataclasses.replace(attempt, triad_raw_results=[old_row]))
    assert next(r for r in merged.triad_raw_results if r["slot_id"] == "second")["operation_id"] == successor
    settle_collected_attempt(root, attempt, [{"slot_id": "second", "operation_id": "", "status": "ok"}], record)
    row = next(r for r in load_state(root).attempts[-1].triad_raw_results if r["slot_id"] == "second")
    assert row["operation_id"] == successor and row["operation_state"] == "in_flight"


def _commit_call(a, **kwargs):
    from tests.test_receptive_commit_review import _commit

    outcome = {}
    _join(_commit(a, outcome, **kwargs))
    return outcome["result"]


def _commit_json(text):
    return json.JSONDecoder().raw_decode(text, text.index("{\"review_reference\""))[0]


@pytest.mark.parametrize("changed", [False, True])
def test_a_commit_continuation_continues_the_old_frozen_subject_and_never_commits_by_itself(stopped_wave, changed):
    """An explicit continue_seats continues the seat of the OLD frozen subject: with the reviewed bytes staged it runs in
    the paid gate itself; with the author's later bytes staged it runs read-only (#2797), the files and index left as
    they are. Either way it is one new generation of the same wave, and nothing is committed by it."""
    a = stopped_wave
    head = _git(a.repo, "rev-parse", "HEAD")
    handback = _commit_json(_commit_call(a))
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    assert [item["seat_id"] for item in offer] == ["second"] and len(a.engine.posts) == 1
    if changed:
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")  # other bytes than the paid review saw
    _git(a.repo, "add", "change.py")
    index = _git(a.repo, "write-tree")
    continued = _commit_call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    record_id = reference["review_record_id"]
    assert len(a.engine.posts) == 2 and a.engine.posts[1][0]["continueFrom"] == "run-1", continued
    assert _seat(a, record_id)["status"] == "responded" and len(_seat(a, record_id)["continuations"]) == 1
    assert "no commit, tag or push occurred" in continued or "nothing was staged, committed" in continued, continued
    assert _git(a.repo, "rev-parse", "HEAD") == head
    if changed:
        assert "read-only" in continued and "frozen subject" in continued, continued
        assert _git(a.repo, "write-tree") == index, "the author's staged bytes are untouched"


def test_two_identical_concurrent_choices_record_one_body_clock_and_token(stopped_wave, monkeypatch):
    from ouroboros.delegate_custody import custody_root
    from ouroboros.tools.review_collection import attempt_roster, resolve_reference

    a = stopped_wave
    first = _wave(a)
    record_id = first["record_id"]
    seats = [{"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}]
    root, attempt, record = resolve_reference(a.ctx, first["review_reference"])
    clocks, raced = iter([111, 222]), []  # the late choice's read, then the landed one's (its START reads its instant)
    monkeypatch.setattr(review_continuation, "_remaining_seconds", lambda *_a: next(clocks))
    real_record = review_continuation._record_choice

    def racing(drive, current, choices):  # the other caller's identical choice lands between prepare and record
        if not raced:
            raced.append("first")
            review_continuation.arm(a.ctx, record, attempt_roster(root, attempt), seats,
                                    drive=ledger_root(a.ctx), custody=custody_root(a.ctx))
        return real_record(drive, current, choices)
    monkeypatch.setattr(review_continuation, "_record_choice", racing)
    late = review_continuation.arm(a.ctx, record, attempt_roster(root, attempt), seats,
                                   drive=ledger_root(a.ctx), custody=custody_root(a.ctx))
    seat = _seat(a, record_id)
    assert len(seat["continuations"]) == 1 and seat["continuations"][0]["max_seconds"] == 222
    assert late["continued"][0]["max_seconds"] == 222  # the first recorded clock, never its own 111
    body = delegate_custody.invocation_record(a.data, seat["continuations"][0]["invocation_id"])["request"]
    assert body["maxSeconds"] == 222 and len(a.engine.posts) == 1  # projected once; the collector sends it


def test_a_legacy_automatic_chain_continues_from_its_head_with_the_original_body(stopped_wave):
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    stopped = _seat(a, record_id)
    anchor_token = next(row for row in load_state(a.data).attempts[-1].triad_raw_results
                        if row["slot_id"] == "second")["recovery_binding"]["pending_invocation_id"]
    anchor = delegate_custody.invocation_record(a.data, anchor_token)
    entry = delegate_custody.lookup(a.data, anchor["task_id"], "run-1")[1]
    legacy = delegate_custody.idempotency_key("review_continue", entry.invocation_id, "run-1")
    assert delegate_custody.record_start_requested(a.data, run_id="", task_id=anchor["task_id"], invocation_id=legacy,
        idempotency_key=legacy, operation_id=stopped["operation_id"], request={"continueFrom": "run-1"},
        continuation_of="run-1", surface="multi_model_review", slot_id="second", route=anchor["route"],
        root_task_id=anchor["root_task_id"], max_seconds=0)
    assert delegate_custody.record_started(a.data, delegate_custody.RunCustody(
        run_id="run-head", task_id=anchor["task_id"], invocation_id=legacy, idempotency_key=legacy, continuation_of="run-1",
        route_id=entry.route_id, root_task_id=anchor["root_task_id"], ledger_root=str(a.data)),
        shape={"surface": "multi_model_review", "slot_id": "second"})
    a.engine.fates["run-head"] = "stop"

    def legacy_head(payload):  # what the older transport reported: the chain's last run stopped
        for row in payload["rows"]:
            if row["seat_id"] == "second":
                row["outcome"] = {**row["outcome"], "usage_ref": {**row["outcome"]["usage_ref"], "delegated_run_id": "run-head"}}
        return payload
    review_ledger.revise_record(ledger_root(a.ctx), record_id, legacy_head)
    continued = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": stopped["operation_id"]}])
    assert continued["state"] == "settled"
    (original, _k), (successor, _key) = a.engine.posts
    assert successor["continueFrom"] == "run-head" and successor["prompt"] != original["prompt"]
    assert {k: v for k, v in successor.items() if k not in ("prompt", "maxSeconds", "continueFrom")} == {
        k: v for k, v in original.items() if k not in ("prompt", "maxSeconds")}  # the original body, not the bare one


def test_a_crash_before_the_ledger_write_decides_nothing_and_a_new_call_decides_once(stopped_wave, monkeypatch):
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    before = load_record(ledger_root(a.ctx), record_id)
    real = review_continuation._record_choice
    monkeypatch.setattr(review_continuation, "_record_choice", lambda *a_, **k: (_ for _ in ()).throw(OSError("ended")))
    with pytest.raises(OSError), _parent(a):
        from ouroboros.tools.review_change import _handle_review_change
        _handle_review_change(a.ctx, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])
    assert load_record(ledger_root(a.ctx), record_id) == before and len(a.engine.posts) == 1  # only sources were retained
    monkeypatch.setattr(review_continuation, "_record_choice", real)
    continued = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])
    assert continued["state"] == "settled" and len(_seat(a, record_id)["continuations"]) == 1 and len(a.engine.posts) == 2


class _AnyRoute(dict):
    def get(self, key, default=None):  # every route declares the same text budget
        return dict(self["*"])


def _released_range_wave(a, monkeypatch, budget=1200):
    """A base..head wave read in its isolated checkout, with an engine text budget small enough that the seat's START
    pages its long fields into that checkout's ignored ``.review-drive``; its exit releases the checkout."""
    import subprocess

    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self: _AnyRoute({"*": {"prompt_budget": budget}}),
                        raising=False)
    _git(a.repo, "commit", "-q", "-m", "candidate")
    base, head = (subprocess.run(["git", "rev-parse", rev], cwd=a.repo, capture_output=True, text=True).stdout.strip()
                  for rev in ("HEAD~1", "HEAD"))
    first = _call(a, root="system_repo", subject="base..head", base=base, head=head, goal="Raise the value.",
                  scope="change.py only")
    return first, a.engine.posts[0][0]


def _drive_files(text):
    import re

    from ouroboros.tools.review_subject import _DRIVE_POINTER
    return sorted({f".review-drive/{task}/{digest}.txt" for task, digest in re.findall(_DRIVE_POINTER, text)})


def test_a_released_read_only_checkout_is_materialized_again_from_its_record_before_the_successor_start(
        stopped_wave, monkeypatch):
    """#2796: the read-only seat's START names its wave's isolated checkout, released at the wave's end. Its explicit
    continuation materializes the recorded parent/tree at that path, with every retained ``.review-drive`` source the
    original request names (the paged turn texts), before the successor START is POSTed; today's index never enters."""
    import hashlib
    import pathlib

    a = stopped_wave
    first, original = _released_range_wave(a, monkeypatch)
    root = pathlib.Path(original["scope"]["root"])
    subject = load_record(ledger_root(a.ctx), first["record_id"])["subject"]
    named = _drive_files(json.dumps(original))
    assert named and not root.exists() and first["continuable_seats"], (named, first)
    (a.repo / "change.py").write_text("value = 99\n", encoding="utf-8")  # the author's live edits never become the subject
    _git(a.repo, "add", "change.py")
    seen, real = [], a.engine.start

    def start(gateway, request, key):
        here = pathlib.Path(request["scope"]["root"])
        seen.append({"root": str(here), "tree": _git(here, "write-tree") if here.is_dir() else "",
                     "head": _git(here, "rev-parse", "HEAD") if here.is_dir() else "",
                     "files": {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
                               if (here / name).is_file() else "" for name in named}})
        return real(gateway, request, key)
    a.engine.start = start
    offer = first["continuable_seats"][0]
    out = _call(a, review_reference=first["review_reference"],
                continue_seats=[{"seat_id": "second", "operation_id": offer["operation_id"]}])
    assert out.get("status") not in {"refused", "decided_unsent"}, out
    [post] = seen
    assert post["root"] == str(root) and (post["tree"], post["head"]) == (subject["tree_sha"], subject["base"]), post
    assert all(post["files"][name] == name.rsplit("/", 1)[1][:-4] for name in named), post["files"]
    assert SESSION_ANSWER in json.dumps(_seat(a, first["record_id"]))
    marker = json.loads((root.parent / "checkout.json").read_text(encoding="utf-8"))
    assert marker["task_id"] == a.ctx.task_id, "the checkout pass retires it as any checkout of this task"


def _framed_released_wave(a, monkeypatch, tmp_path, *, recorded=False):
    """``_released_range_wave`` whose session seat's brief names one frozen frame of the author's as a project file
    of the wave's isolated checkout: ``(first, original, exhibit, the frame's project path)``. ``recorded``: the
    wave carries the exhibit as an in-process caller hands it (``_frames``), so its record names the frames."""
    import hashlib

    from ouroboros.review_frames import freeze_frames_manifest, materialize_frames_session_view
    from ouroboros.tools import review, review_change
    from tests.test_commit_review_task_evidence import _frames_manifest, _png

    raw = _png("red")
    exhibit = freeze_frames_manifest(_frames_manifest(tmp_path / "shots", {"after.png": raw}), data_root=a.data,
                                     task_id=a.ctx.task_id)
    (a.repo / ".gitignore").write_text("/.review-drive/\n", encoding="utf-8")  # the reviewed tree ignores the view
    _git(a.repo, "add", ".gitignore")
    inner = review._prepare_unified_review

    def framed(ctx, *args, **kwargs):  # the real preparation's step for a session seat (tools/review.py)
        prepared, early, exited = inner(ctx, *args, **kwargs)
        ctx._commit_review_frames = prepared["authored_frames"] = materialize_frames_session_view(
            exhibit, prepared["target_repo"])
        return prepared, early, exited
    monkeypatch.setattr(review, "_prepare_unified_review", framed)
    if recorded:
        run = review_change.run_review_change
        monkeypatch.setattr(review_change, "run_review_change", lambda ctx, **kwargs: run(ctx, **kwargs, _frames=exhibit))
    first, original = _released_range_wave(a, monkeypatch)
    return first, original, exhibit, f".review-drive/{a.ctx.task_id}/frames/{hashlib.sha256(raw).hexdigest()}.png"


def _frame_at_start(a, relative):
    """Wrap the scripted engine: at each START, the digest of the frame at its project path, or that it is absent."""
    import hashlib
    import pathlib

    seen, real = [], a.engine.start

    def start(gateway, request, key):
        here = pathlib.Path(request["scope"]["root"]) / relative
        seen.append(hashlib.sha256(here.read_bytes()).hexdigest() if here.is_file() else "the frame is not there")
        return real(gateway, request, key)
    a.engine.start = start
    return seen


def test_a_continued_read_only_seat_gets_the_authors_frames_back_with_its_sources(stopped_wave, monkeypatch, tmp_path):
    """The seat's original request names the author's frames as project files of its released checkout. Its
    continuation puts each back at that path from the frozen store copy, byte for byte, before the successor START
    is POSTed, though the author's own files are gone by then."""
    import pathlib
    import shutil

    a = stopped_wave
    first, original, exhibit, relative = _framed_released_wave(a, monkeypatch, tmp_path)
    assert not pathlib.Path(original["scope"]["root"]).exists() and first["continuable_seats"], first
    shutil.rmtree(tmp_path / "shots")
    seen = _frame_at_start(a, relative)
    out = _call(a, review_reference=first["review_reference"], continue_seats=[
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    assert out.get("status") not in {"refused", "decided_unsent"}, out
    assert seen == [exhibit["frames"][0]["sha256"]], "the continued seat reads the frame its original brief names"
    assert SESSION_ANSWER in json.dumps(_seat(a, first["record_id"]))


@pytest.mark.parametrize("gone", ["before_the_choice", "at_the_restoration"])
def test_a_continued_read_only_seat_whose_frozen_frame_is_gone_continues_without_it(
        stopped_wave, monkeypatch, tmp_path, gone):
    """A frame is optional for a continuation. Only its frozen copy is gone, every text source and Git object is
    intact: the checkout is put back without the picture and the successor starts and answers. Both places that read
    the copy: the lookup before the choice is recorded, and the restoration before the POST of a start whose mapping
    still names the frame. (A missing text source stays the refusal of the test below.)"""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools import review_subject

    a = stopped_wave
    first, _original, exhibit, relative = _framed_released_wave(a, monkeypatch, tmp_path)
    frozen = task_artifact_dir_path(a.data, a.ctx.task_id) / exhibit["frames"][0]["ref"]["path"]
    mapped, real = [], review_subject.restore_released_subject
    if gone == "before_the_choice":
        frozen.unlink()
    else:
        def restore(data_root, mapping):  # held when the choice mapped it, unreadable when the checkout is put back
            mapped.append(relative in [view["relative"] for view in mapping["sources"]])
            frozen.unlink(missing_ok=True)
            return real(data_root, mapping)
        monkeypatch.setattr(review_subject, "restore_released_subject", restore)
    seen = _frame_at_start(a, relative)
    out = _call(a, review_reference=first["review_reference"], continue_seats=[
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    assert out.get("status") not in {"refused", "decided_unsent"}, out
    assert seen == ["the frame is not there"] and all(mapped) and bool(mapped) is (gone == "at_the_restoration")
    assert SESSION_ANSWER in json.dumps(_seat(a, first["record_id"]))


def test_an_older_collection_of_the_settled_wave_leaves_a_continued_seats_restored_frame(stopped_wave, monkeypatch, tmp_path):
    """Two calls on one reference. One collects the settled wave and reaches its release of the frames' copies; the
    other continues the stopped seat, which puts the frame back in the restored checkout and STARTs. The first then
    finishes its release: the frame it would take was let go at the wave's settlement, its holder mark with it, so
    the copy the successor reads is not that collection's to take. Ordered by events at the release and at the
    scripted engine's START."""
    import pathlib
    import threading

    from ouroboros import review_frames

    a = stopped_wave
    first, original, _exhibit, relative = _framed_released_wave(a, monkeypatch, tmp_path, recorded=True)
    reference, frame = first["review_reference"], pathlib.Path(original["scope"]["root"]) / relative
    assert first["continuable_seats"] and not frame.exists()
    release, begin = review_frames.release_recorded_frames, a.engine.start
    waiting, started, released = (threading.Event() for _ in range(3))
    at_start = []

    def held_release(*args):  # the first collection stops at its release until the successor has started
        if waiting.is_set():
            return release(*args)
        waiting.set()
        started.wait(60)
        try:
            return release(*args)
        finally:
            released.set()
    monkeypatch.setattr(review_frames, "release_recorded_frames", held_release)

    def start(gateway, request, key):
        before, response = frame.is_file(), begin(gateway, request, key)
        started.set()
        at_start.append((before, released.wait(60), frame.is_file()))
        return response
    a.engine.start = start
    other = copy.copy(a)
    other.ctx = copy.copy(a.ctx)
    older = _produce(a, lambda: _call(other, review_reference=reference))
    try:
        assert waiting.wait(60), "the settled wave's collection reaches its release of the frames"
        _call(a, review_reference=reference, continue_seats=[
            {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    finally:
        started.set()
        _join(older)
    assert at_start == [(True, True, True)], "the frame at the successor's START: before it, released, after the release"
    assert SESSION_ANSWER in json.dumps(_seat(a, first["record_id"]))


def test_a_released_checkout_whose_sources_are_gone_is_refused_before_any_choice(stopped_wave, monkeypatch):
    """The negative control: a retained source the original request names is no longer held, so the subject cannot be
    restored; the choice is refused typed at $0 before it is recorded, and nothing is POSTed."""
    import pathlib
    import shutil

    from ouroboros.artifacts import task_artifact_dir_path

    a = stopped_wave
    first, original = _released_range_wave(a, monkeypatch)
    assert _drive_files(json.dumps(original))
    shutil.rmtree(task_artifact_dir_path(a.data, a.ctx.task_id) / "source_handles")
    posts, before = len(a.engine.posts), _seat(a, first["record_id"])
    out = _call(a, review_reference=first["review_reference"], continue_seats=[
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    assert (out["status"], out["reason"]) == ("refused", "subject_unavailable"), out
    assert len(a.engine.posts) == posts and _seat(a, first["record_id"]) == before
    assert not pathlib.Path(original["scope"]["root"]).exists()


def test_a_recorded_choice_whose_checkout_cannot_be_rebuilt_stays_decided_unsent_until_repeated(stopped_wave, monkeypatch):
    """After the choice is recorded, a failed rebuild is the choice's typed decided-unsent outcome: the choice stands,
    nothing is POSTed, and the same call repeated rebuilds the checkout and sends that very successor."""
    from ouroboros.tools import review_subject

    a = stopped_wave
    first, _original = _released_range_wave(a, monkeypatch)
    choice = [{"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}]
    real = review_subject._materialize_checkout

    def broken(*_args, **_kwargs):
        raise review_subject.StagedDiffUnavailable("injected materialization failure")
    monkeypatch.setattr(review_subject, "_materialize_checkout", broken)
    posts = len(a.engine.posts)
    out = _call(a, review_reference=first["review_reference"], continue_seats=choice)
    assert (out["status"], out["reason"]) == ("decided_unsent", "subject_unavailable"), out
    decided = _seat(a, first["record_id"])["continuations"]
    assert len(decided) == 1 and len(a.engine.posts) == posts
    monkeypatch.setattr(review_subject, "_materialize_checkout", real)
    again = _call(a, review_reference=first["review_reference"], continue_seats=choice)
    assert again.get("status") not in {"refused", "decided_unsent"}, again
    assert len(a.engine.posts) == posts + 1 and _seat(a, first["record_id"])["continuations"] == decided
    assert SESSION_ANSWER in json.dumps(_seat(a, first["record_id"]))


def _root_at_post(a, named):
    """Wrap the scripted engine: what each START's root holds at the moment it is POSTed."""
    import hashlib
    import pathlib

    seen, real = [], a.engine.start

    def start(gateway, request, key):
        here = pathlib.Path((request.get("scope") or {}).get("root") or "")
        seen.append({"key": key, "root": str(here), "tree": _git(here, "write-tree") if here.is_dir() else "",
                     "files": {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
                               if (here / name).is_file() else "" for name in named}})
        return real(gateway, request, key)
    a.engine.start = start
    return seen


def test_a_carried_successor_start_replayed_after_a_restart_restores_its_pruned_checkout_before_the_post(
        stopped_wave, monkeypatch):
    """#2796, crash replay: the successor START was POSTed by a process that then ended unbound, and the checkout was
    removed meanwhile (a pass after the restart). The collection that replays that recorded start, the same key and
    bytes, first puts the checkout back from the START row's exact mapping; no rescan, no new generation."""
    import pathlib
    import shutil

    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    first, original = _released_range_wave(a, monkeypatch)
    subject = load_record(ledger_root(a.ctx), first["record_id"])["subject"]
    named = _drive_files(json.dumps(original))
    reference, record_id = first["review_reference"], first["record_id"]
    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, [
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    decision = _seat(a, record_id)["continuations"][0]
    started = delegate_custody.invocation_record(a.data, decision["invocation_id"])
    mapping = started["review_subject_restore"]
    assert mapping["root"] == original["scope"]["root"] and sorted(v["relative"] for v in mapping["sources"]) == named
    FakeGateway().start_run(started["request"], idempotency_key=decision["invocation_id"])  # POSTed; process ended unbound
    delegate_custody._CUSTODY.clear()
    checkout = pathlib.Path(mapping["root"])
    shutil.rmtree(checkout.parent)  # removed while no process held it
    monkeypatch.setattr("ouroboros.tools.review_subject.released_subject",
                        lambda *_a, **_k: pytest.fail("a replay restores from the recorded mapping, never a rescan"))
    seen = _root_at_post(a, named)
    collected = _call(a, review_reference=reference)
    assert collected["state"] == "settled" and SESSION_ANSWER in json.dumps(_seat(a, record_id)), collected
    [replay] = seen
    assert replay["key"] == decision["invocation_id"] and replay["tree"] == subject["tree_sha"], replay
    assert all(replay["files"][name] == name.rsplit("/", 1)[1][:-4] for name in named), replay["files"]
    assert len(_seat(a, record_id)["continuations"]) == 1


def test_a_replay_whose_checkout_cannot_be_restored_is_not_posted_and_stays_pending(stopped_wave, monkeypatch):
    """The negative control of the replay: the mapping's sources are gone, so the recorded start is not POSTed; it stays
    a decided, pending start (never a definite refusal), and nothing new is chosen."""
    import pathlib
    import shutil

    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    first, _original = _released_range_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, [
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    decision = _seat(a, record_id)["continuations"][0]
    mapping = delegate_custody.invocation_record(a.data, decision["invocation_id"])["review_subject_restore"]
    shutil.rmtree(pathlib.Path(mapping["root"]).parent)
    shutil.rmtree(task_artifact_dir_path(a.data, a.ctx.task_id) / "source_handles")
    posts = len(a.engine.posts)
    _call(a, review_reference=reference)
    assert len(a.engine.posts) == posts, "nothing was POSTed into a missing subject"
    assert delegate_custody.invocation_record(a.data, decision["invocation_id"])["state"] == "pending"
    assert len(_seat(a, record_id)["continuations"]) == 1


def _scope(a, task_id):
    import queue

    from ouroboros import model_wait
    return model_wait.task_model_wait_scope(task={"id": task_id, "chat_id": 7, "_attempt": 1}, drive_root=a.data,
                                            event_queue=queue.Queue(), worker_slot_held=False)


def test_a_recorded_continue_successor_continues_its_predecessors_released_seat_and_owns_the_checkout(stopped_wave, monkeypatch):
    """#2796 with #2901: the predecessor ended; its recorded Continue successor explicitly continues the predecessor's
    stopped seat over the OLD frozen subject (read-only: no Git effect on its files, no landing). The released checkout
    is restored before the POST under a marker naming the deciding successor, so a real checkout pass keeps it while
    that successor lives even though the review's own task is terminal; the same checkout owned by the ended task is
    removed (the negative control of ownership)."""
    import pathlib

    from ouroboros.owner_continue import binding_sha
    from ouroboros.review_checking_prune import prune_review_checkouts
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools.review_subject import CHECKOUT_MARKER

    a = stopped_wave
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
    head = _git(a.repo, "rev-parse", "HEAD")
    handback = _commit_json(_commit_call(a))
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    original = a.engine.posts[0][0]
    checkout = pathlib.Path(original["scope"]["root"])
    named = _drive_files(json.dumps(original))
    assert offer and not checkout.exists(), "the commit gate released its checkout at the wave's end"
    predecessor, successor = a.ctx.task_id, "continued-task"
    write_task_result(a.data, predecessor, "completed", chat_id=7)
    write_task_result(a.data, successor, "running", chat_id=7)
    binding = {"successor_task_id": successor}
    patch_document(a.data, predecessor, lambda current: {**current, "continued_by": {
        "successor_task_id": successor, "binding": binding, "binding_sha256": binding_sha(binding), "state": "admitted"}})
    seen = _root_at_post(a, named)
    a.ctx.task_id = successor
    with _scope(a, successor):
        continued = a.git._commit_reviewed(a.ctx, review_reference=reference, continue_seats=[
            {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    record_id = reference["review_record_id"]
    assert "read-only" in continued and "recorded Continue predecessor" in continued, continued
    [post] = seen
    assert post["root"] == str(checkout) and post["tree"] and all(post["files"][n] for n in named), post
    seat = _seat(a, record_id)
    assert seat["status"] == "responded" and seat["continuations"][0]["decided_by_task"] == successor
    assert _git(a.repo, "rev-parse", "HEAD") == head
    marker = checkout.parent / CHECKOUT_MARKER
    assert json.loads(marker.read_text(encoding="utf-8"))["task_id"] == successor
    kept = prune_review_checkouts(a.data, {successor}, retention_days=0)
    assert checkout.is_dir() and kept["checkouts_kept"] >= 1, kept
    marker.write_text(json.dumps({"task_id": predecessor, "created_at": "2026-01-01T00:00:00+00:00", "schema_version": 1}))
    removed = prune_review_checkouts(a.data, {successor}, retention_days=0)
    assert not checkout.exists() and removed["checkouts_removed"] >= 1, removed


def test_a_pass_that_judged_the_old_checkout_keeps_one_restored_under_the_custody_lock(stopped_wave, monkeypatch):
    """The checkout pass's removal and a continuation's restore share the existing per-task custody lock
    (``owner_keep.gate``): a restore waits for a removal in progress, and a removal that judged the old marker keeps a
    checkout restored since (``rebuilt_since_judged``) or one whose owner's lock is held (``busy``)."""
    import pathlib
    import threading

    from ouroboros.review_checking_prune import _marker_text, _remove_unless_kept
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.tools.review_collection import resolve_reference
    from ouroboros.tools.review_subject import released_subject, restore_released_subject

    a = stopped_wave
    first, original = _released_range_wave(a, monkeypatch)
    _root, _attempt, record = resolve_reference(a.ctx, first["review_reference"])
    from ouroboros.delegate_invocation import operation_record
    origin = delegate_custody.invocation_record(a.data, operation_record(
        a.data, first["continuable_seats"][0]["operation_id"], "second")["invocation_id"]) or {}
    mapping = released_subject(a.data, record, original["scope"]["root"], origin, "deciding-task")
    entry = pathlib.Path(mapping["root"]).parent
    entry.mkdir(parents=True)  # the old checkout a pass judged: an ended task's marker, nothing of the subject left
    (entry / "checkout.json").write_text(json.dumps({"task_id": "ended-task", "created_at": "x", "schema_version": 1}))
    judged = _marker_text(entry)
    released, done = threading.Event(), {}

    def restore():
        done["wrote"] = restore_released_subject(a.data, mapping)
    with task_custody_lock(a.data, "ended-task", timeout_sec=5) as locked:  # a removal in progress holds the old owner
        assert locked
        worker = threading.Thread(target=restore)
        worker.start()
        worker.join(0.5)
        assert worker.is_alive() and not (entry / "repo.noindex").exists(), "the restore waits for that removal"
        released.set()
    worker.join(60)
    assert done["wrote"] is True and (entry / "repo.noindex").is_dir()
    assert _remove_unless_kept(a.data, entry, ((), {}), judged).endswith("rebuilt_since_judged")
    with task_custody_lock(a.data, "deciding-task", timeout_sec=5):
        assert _remove_unless_kept(a.data, entry, ((), {}), _marker_text(entry)).endswith("busy")
    assert (entry / "repo.noindex").is_dir()


@pytest.mark.parametrize("actor", ["successor", "same_owner"])
def test_an_existing_checkout_is_held_for_the_deciding_task_against_a_pass_that_already_judged_it(stopped_wave, monkeypatch, actor):
    """The checkout still EXISTS when the continuation is decided: its wave kept it (``isolated_checkout``'s own
    retention) under its task's marker. A checkout pass that already judged that marker (the predecessor ended, or the
    same task was not live when judged) runs its removal just before the start is POSTed; the continuation took the
    custody locks and rewrote the marker for the deciding task, so the removal keeps it and the POST reads the complete
    frozen subject. The normal retirement still happens once the deciding task ended."""
    import pathlib

    from ouroboros import review_session_custody
    from ouroboros.owner_continue import binding_sha
    from ouroboros.review_checking_prune import (
        _marker_text,
        _remove_unless_kept,
        _review_rounds,
        prune_review_checkouts,
    )
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools import review_subject
    from ouroboros.tools.review_subject import CHECKOUT_MARKER

    a = stopped_wave
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
    with pytest.MonkeyPatch.context() as kept:  # the wave ends with its custody undetermined: isolated_checkout keeps the checkout
        kept.setattr(review_subject, "checkout_retention", lambda _retain: {"custody_undetermined": "scripted"})
        handback = _commit_json(_commit_call(a))
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    original = a.engine.posts[0][0]
    checkout = pathlib.Path(original["scope"]["root"])
    named = _drive_files(json.dumps(original))
    predecessor, successor = a.ctx.task_id, "continued-task"
    assert checkout.is_dir() and named and json.loads((checkout.parent / CHECKOUT_MARKER).read_text())["task_id"] == predecessor
    judged = _marker_text(checkout.parent)  # an already-started pass judged this checkout removable
    if actor == "same_owner":
        successor = predecessor
        # #4987: the handback now keeps the hand-staged reviewed bytes; this case continues on the author's
        # unstaged state, so its index is HEAD's again (the gate path has its own test below)
        _git(a.repo, "reset", "-q", "HEAD", "--", "change.py")
    else:
        write_task_result(a.data, predecessor, "completed", chat_id=7)
        write_task_result(a.data, successor, "running", chat_id=7)
        binding = {"successor_task_id": successor}
        patch_document(a.data, predecessor, lambda current: {**current, "continued_by": {
            "successor_task_id": successor, "binding": binding, "binding_sha256": binding_sha(binding), "state": "admitted"}})
    removals, real_prepare = [], review_session_custody.prepare_continuation_send

    def removal_then_send(invocation, data_root, record, run_id):
        removals.append(_remove_unless_kept(a.data, checkout.parent, _review_rounds(a.data), judged))
        return real_prepare(invocation, data_root, record, run_id)
    monkeypatch.setattr(review_session_custody, "prepare_continuation_send", removal_then_send)  # the recovered seat's one send step
    seen = _root_at_post(a, named)
    a.ctx.task_id = successor
    with _scope(a, successor):
        continued = a.git._commit_reviewed(a.ctx, review_reference=reference, continue_seats=[
            {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    assert removals and removals[0].endswith("rebuilt_since_judged"), (removals, continued)
    [post] = seen
    assert post["root"] == str(checkout) and post["tree"] and all(post["files"][n] for n in named), post
    assert json.loads((checkout.parent / CHECKOUT_MARKER).read_text())["task_id"] == successor
    assert prune_review_checkouts(a.data, {successor}, retention_days=0)["checkouts_kept"] >= 1 and checkout.is_dir()
    write_task_result(a.data, successor, "completed", chat_id=7)
    assert prune_review_checkouts(a.data, set(), retention_days=0)["checkouts_removed"] >= 1 and not checkout.exists()


def test_a_gate_continuation_on_the_reviewed_bytes_posts_with_every_paged_view(stopped_wave, monkeypatch):
    """The commit gate's own path (the reviewed bytes staged again): the gate re-freezes its round's checkout from the
    index, which restores the tree but none of the paged ``.review-drive`` views the original START named; the
    continuation's send restores them from its START row's mapping before the POST."""
    import pathlib

    a = stopped_wave
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
    handback = _commit_json(_commit_call(a))
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    original = a.engine.posts[0][0]
    named = _drive_files(json.dumps(original))
    assert named and not pathlib.Path(original["scope"]["root"]).exists()
    _git(a.repo, "add", "change.py")
    seen = _root_at_post(a, named)
    continued = _commit_call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    [post] = seen
    assert post["root"] == original["scope"]["root"] and post["tree"], (post, continued)
    assert all(post["files"][name] == name.rsplit("/", 1)[1][:-4] for name in named), post["files"]
    assert "read-only" not in continued, "the exact bytes continue inside the paid gate itself"


def test_an_exact_gate_continuation_left_unobserved_keeps_its_checkout_until_its_seat_settles(stopped_wave, monkeypatch):
    """#4987, the gate's own non-terminal exit: with the reviewed bytes staged the continued seat runs in the gate's
    re-frozen checkout. After run-2 is POSTed no reply about it arrives and the deadline cancel reaches no daemon, so
    what run-2 does stays unobserved: its poll ends ``in_flight`` (``ReviewPollUnavailable``, never resent) and the
    ordinary gate returns the author. That exit, and a retirement pass while the seat is unsettled, leave the
    checkout, its marker, the prepared source, every paged view and the author's hand-staged Git byte for byte.
    Collecting the same reference once run-2's answer can be read starts nothing, settles the seat and lets the gate's
    own exit release the checkout."""
    import hashlib
    import pathlib
    import subprocess
    import threading

    from ouroboros import claudexor_daemon, review_execution
    from ouroboros.review_checking_prune import prune_review_checkouts
    from ouroboros.tools.review_subject import CHECKOUT_MARKER
    from tests.test_receptive_commit_review import TASK

    a = stopped_wave
    # A real margin for preparing the continuation before its POST; only run-2's poll budget is spent (below).
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
    # Attach-only collection opens its own read connection to the engine: the same scripted one.
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    # The author's own Git before any gate: HEAD, the hand-staged index and its blob B, byte for byte.
    head, staged = _git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "ls-files", "-s")
    staged_b = subprocess.run(["git", "show", ":change.py"], cwd=a.repo, check=True, capture_output=True).stdout
    handback = _commit_json(_commit_call(a))
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    record_id = reference["review_record_id"]
    original = a.engine.posts[0][0]
    checkout, named = pathlib.Path(original["scope"]["root"]), _drive_files(json.dumps(original))
    marker = checkout.parent / CHECKOUT_MARKER
    assert named and not checkout.exists()
    assert _git(a.repo, "ls-files", "-s") == staged, "the handback kept the hand-staged reviewed bytes"
    rounds, lost, answered = sorted(a.reviewer.rounds), threading.Event(), a.engine.detail
    lost.set()
    blind, reads, cancels, budgets = [], [], [], []
    real_cancel, real_poll = FakeGateway.cancel_run, review_execution._poll_session_terminal

    def detail(gateway, run_id):  # while lost, no reply about run-2 arrives
        if run_id == "run-2" and lost.is_set():
            blind.append(run_id)
            raise ClaudexorUnavailable("daemon_unreachable", "this poll reply about run-2 was lost")
        reads.append(run_id)
        return answered(gateway, run_id)

    def cancel(gateway, run_id, *, reason=""):  # the deadline cancel reaches no daemon either
        if run_id == "run-2" and lost.is_set():
            cancels.append(reason)
            raise ClaudexorUnavailable("daemon_unreachable", "the deadline cancel was not delivered")
        return real_cancel(gateway, run_id, reason=reason)

    def poll(gateway, custody, custody_drive, entry, run_id, seconds):  # run-2's poll budget alone has run out
        if run_id == "run-2" and lost.is_set():
            budgets.append((seconds, len(a.engine.posts)))
            seconds = 0.0
        return real_poll(gateway, custody, custody_drive, entry, run_id, seconds)
    a.engine.detail = detail
    monkeypatch.setattr(FakeGateway, "cancel_run", cancel)
    monkeypatch.setattr(review_execution, "_poll_session_terminal", poll)

    def held():  # what run-2 reads (the marker as data, the source and views as bytes) beside the author's Git
        return {"marker": json.loads(marker.read_text(encoding="utf-8")), "source": (checkout / "change.py").read_bytes(),
                "views": {name: hashlib.sha256((checkout / name).read_bytes()).hexdigest() for name in named},
                "head": _git(a.repo, "rev-parse", "HEAD"), "index": _git(a.repo, "ls-files", "-s")}

    def states():  # the ledger's own seat beside the attempt and its raw seat row: separate records of one seat
        [attempt] = [row for row in load_state(a.data).attempts if row.review_record_id == record_id]
        [row] = [row for row in attempt.triad_raw_results if row["slot_id"] == "second"]
        seat = _seat(a, record_id)
        return {"ledger": {"status": seat["status"], "operation_state": seat.get("operation_state"),
                           "failure_code": seat.get("failure_code"),
                           "continuations": [c["invocation_id"] for c in seat["continuations"]]},
                "attempt": (attempt.attempt, attempt.status, attempt.phase),
                "seat": {key: row.get(key) for key in ("status", "operation_state", "late_result_pending",
                                                        "failure_code", "pending_invocation_id", "delegated_run_id")}}
    left = _commit_call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    assert left.startswith("Review outcome returned before commit: reviewers are still running."), left
    assert budgets and all(0 < budget <= 600 and posted == 2 for budget, posted in budgets), (
        "each run-2 poll began after its POST with real budget left, which the test alone spent", budgets)
    assert blind and not reads and cancels and set(cancels) == {"review_slot_timeout"}, (blind, reads, cancels)
    [choice] = _seat(a, record_id)["continuations"]
    assert [key for _body, key in a.engine.posts][1:] == [choice["invocation_id"]]
    assert a.engine.posts[1][0]["continueFrom"] == "run-1" and 0 < a.engine.posts[1][0]["maxSeconds"] <= 600
    assert [post[0]["scope"]["root"] for post in a.engine.posts] == [str(checkout)] * 2
    waiting = states()
    assert waiting == {"ledger": {"status": "pending", "operation_state": "in_flight", "failure_code": "review_poll_unavailable",
                                  "continuations": [choice["invocation_id"]]},
                       "attempt": (1, "reviewing", "late_wait"),
                       "seat": {"status": "pending", "operation_state": "in_flight", "late_result_pending": True,
                                "failure_code": "review_poll_unavailable",
                                "pending_invocation_id": choice["invocation_id"], "delegated_run_id": "run-2"}}, waiting
    kept = held()
    assert kept == {"marker": kept["marker"], "source": staged_b, "head": head, "index": staged,
                    "views": {name: name.rsplit("/", 1)[1][:-4] for name in named}}, kept
    assert kept["marker"]["task_id"] == TASK, kept["marker"]
    # The author has returned and run-2 is unobserved: a retirement pass holds everything it reads, unchanged.
    swept = prune_review_checkouts(a.data, {TASK}, retention_days=0)
    assert (swept["checkouts_kept"], swept["checkouts_removed"]) == (1, 0), swept
    assert [hold["class"] for hold in swept["holds"]] == ["review_custody_active"], swept
    assert held() == kept and states() == waiting
    lost.clear()  # replies about run-2 arrive again, and it has answered
    collected = _commit_call(a, review_reference=reference)
    assert collected.startswith("Review outcome returned before commit.") and "still running" not in collected, collected
    assert "run-2" in reads and len(a.engine.posts) == 2 and sorted(a.reviewer.rounds) == rounds, "collected, never sent"
    settled = states()
    assert settled == {"ledger": {"status": "responded", "operation_state": "late_settled", "failure_code": "",
                                  "continuations": [choice["invocation_id"]]},
                       "attempt": (1, "reviewed", "review_only"),
                       "seat": {"status": "responded", "operation_state": "late_settled",
                                "late_result_pending": False, "failure_code": "", "pending_invocation_id": "",
                                "delegated_run_id": "run-2"}}, settled
    assert _git(a.repo, "rev-parse", "HEAD") == head and _git(a.repo, "ls-files", "-s") == staged
    # Nothing reads it any more: the collecting gate's own exit released the checkout.
    assert not checkout.exists() and not marker.exists()


def test_a_reopened_seat_leaves_its_stopped_starts_preparation_gap_with_that_operation():
    """The bare ``service_gap`` its ledger row keeps is the stopped start's fact: the successor operation does not
    inherit it, and the superseded one keeps it in the seat's history."""
    seat = {"seat_id": "second", "operation_id": "op-1", "status": "error", "parts": ["change"],
            "requested": {"route": "agent_session", "model": "m"}, "service_gap": "scratch_unavailable"}
    review_continuation._reopen(seat, {"operation_id": "op-2", "supersedes": "op-1"})
    assert seat["operation_id"] == "op-2" and "service_gap" not in seat
    assert seat["prior_operations"][-1]["service_gap"] == "scratch_unavailable"
