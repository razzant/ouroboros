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
from contextlib import contextmanager
from functools import partial

import pytest

from ouroboros import delegate_custody, review_continuation, review_ledger
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.review_ledger import ledger_root, load_record
from ouroboros.review_state import load_state
from tests._review_session_route_shared import FakeGateway, _owned_gateway_uses_each_test_transport  # noqa: F401
from tests._review_session_route_shared import _terminal_detail, fake_route as _fake_route
from tests._review_wait import HANG_GUARD_SEC, HOLD_SEC, join_author, until as wait_until
from tests._slow_git import posix_git, slow_git  # noqa: F401
from tests._task_controls import ask_to_stop, forget, running
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool
from tests.test_receptive_commit_review import _git, _parent, _produce
from tests.test_receptive_commit_review import author as _author

author, fake_route = _author, _fake_route
_join = partial(join_author, timeout=HANG_GUARD_SEC)
until = partial(wait_until, timeout=HANG_GUARD_SEC)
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
        self.trust, self.denied = [], False  # its scoped trust reads; ``denied``: the owner's denial written since

    def trust_read(self, root, temporary=False):
        """A source-naming engine's trust answer for a scope: an absent record, or the denial written since."""
        self.trust.append((str(root), temporary))
        if self.denied:
            raise ClaudexorUnavailable("trust_full_access_required", "denied since the seat began", status_code=403)
        return {"repoRoot": str(root), "allowFullAccess": False, "source": "default"}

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
    access = {"writable": "workspace_write", "full": "full"}.get(variant, "readonly")
    if variant is True:  # a real quorum can settle even with the session seat stopped
        assignments.append(("third", "m2", api))
    elif variant == "two-sessions":
        assignments.append(("third", "fake-review=fake-small", session))
    slot_ids, models, routes = map(list, zip(*assignments))
    additional = [variant == "adviser" and slot == "second" for slot in slot_ids]
    set_review_pool(monkeypatch, pool_roster(*(
        pool_seat(slot, f"test/{model}", delivery="native") if route == api
        else pool_seat(slot, model, kind="agent_session", access=access, marked=not adviser)
        for (slot, model, route), adviser in zip(assignments, additional))))
    n = len(assignments)
    plan = {"models": models, "routes": routes, "efforts": ["high"] * n,
            "slot_ids": slot_ids, "use_local": [False] * n, "subagent_ids": [""] * n,
            "session_targets": [model if route == session else "" for _, model, route in assignments],
            "session_accesses": [access if route == session else "" for _, _, route in assignments],
            "session_profiles": [""] * n, "retrieves": [True] * n, "parts": [("change", "coupling")] * n,
            "session_tasks": ["Review this candidate."] * n,
            "session_policies": [{"output_contract": REVIEW_TWO_PART_OBJECT_CONTRACT}] * n,
            "brief_shas": ["brief-sha"] * n, "additional": additional}

    def prepared(ctx, commit_message, review_rebuttal="", repo_dir=None, goal="", scope="", subject=None):
        root = subject.review_root if subject is not None else ctx.repo_dir
        return ({"prompt": "Review this candidate.", "models": list(plan["models"]), "stable_prefix_len": 0,
                 "routes": list(routes), "session_task": "", "target_repo": root,
                 "row_plan": json.loads(json.dumps(plan, default=str)) | {"routes": list(routes)},
                 "layer": "core", "brief_texts": {"brief-sha": "Review this candidate."}}, None, False)
    monkeypatch.setattr(review, "_prepare_unified_review", prepared)
    engine = _Engine()
    if variant == "two-sessions":
        engine.fates["run-2"] = "stop"
    monkeypatch.setattr(FakeGateway, "start_run", lambda self, request, *, idempotency_key="": engine.start(
        self, request, idempotency_key))
    monkeypatch.setattr(FakeGateway, "get_run", lambda self, run_id, **_kw: engine.detail(self, run_id))
    monkeypatch.setattr(FakeGateway, "agent_capabilities", lambda self: {
        "harnesses": [dict(FakeGateway.catalog_entry)], "runControlKeys": ["continueFrom"]})
    if variant in ("writable", "full"):
        monkeypatch.setitem(FakeGateway.catalog_entry, "accessProfilesSupported", ["readonly", "workspace_write", "full"])
        original_init = FakeGateway.__init__

        def init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.engine_version = "3.22.0"
            self.ensure_full_access = lambda root: {"allowFullAccess": True}
            if variant == "full":  # its trust answer names its source: the checkout's trust is only read
                self.engine_version, self.trust_source_named = "5.1.0", True
                self.ensure_full_access = engine.trust_read

        monkeypatch.setattr(FakeGateway, "__init__", init)
    _git(a.repo, "add", "change.py")
    a.engine = engine
    a.reviewer.release()
    return a


def _change(a, outcome, **kwargs):
    from ouroboros.tools.review_change import _handle_review_change

    def run():
        with _parent(a):
            outcome["result"] = _handle_review_change(a.ctx, **kwargs)
    return _produce(a, run)


def _review_json(text):
    return json.JSONDecoder().raw_decode(text, 0 if text.startswith("{") else text.index("\n{") + 1)[0]


def _call(a, **kwargs):
    outcome = {}
    _join(_change(a, outcome, **kwargs))
    return _review_json(outcome["result"])


INDEX_REVIEW = {"root": "system_repo", "subject": "index", "goal": "Raise the value.", "scope": "change.py only"}


def _wave(a):
    return _call(a, **INDEX_REVIEW)


def _selected(offer):
    return [{key: offer[key] for key in ("seat_id", "operation_id")}]


def _seat(a, record_id, seat_id="second"):
    return {row["seat_id"]: row for row in load_record(ledger_root(a.ctx), record_id)["rows"]}[seat_id]


def _record_id(reference):  # a change reference names record_id, a commit handback review_record_id
    return reference.get("record_id") or reference["review_record_id"]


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
    from ouroboros.review_price import retained_bill

    assert continued["cost"] == retained_bill(record, {decision["operation_id"]})  # the successor's own share only
    assert any(ref.get("role") == "failure" for ref in seat.get("historical_source_refs") or [])
    attempt_row = next(row for row in load_state(a.data).attempts[-1].triad_raw_results if row["slot_id"] == "second")
    assert attempt_row["operation_id"] == decision["operation_id"]

    # The same choice rejoins its one successor: no send, no new revision.
    again = _call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": stopped["operation_id"]}])
    assert again["continuation"]["continued"][0]["rejoined"] is True
    assert again["cost"] == {"usd": 0.0, "unknown": False}  # the repeated choice sent, and so bills, nothing
    assert len(a.engine.posts) == 2 and load_record(ledger_root(a.ctx), record_id)["revision"] == record["revision"]
    refused = _call(a, review_reference=reference, continue_seats=[
        {"seat_id": "first", "operation_id": _seat(a, record_id, "first")["operation_id"]}])
    assert refused["status"] == "refused" and refused["reason"] == "not_a_session_route" and len(a.engine.posts) == 2
    answered = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": seat["operation_id"]}])
    assert answered["reason"] == "not_continuable" and len(a.engine.posts) == 2  # its usable verdict stands


@pytest.mark.parametrize("prior_price", ["exact", "unpriced", "included"])
def test_continued_review_card_keeps_prior_wave_charges_and_coverage(stopped_wave, monkeypatch, prior_price):
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.usage_accounting import last_physical_attempt_capture
    from tests.test_review_record_card_projection import _render

    a = stopped_wave
    terminal = a.engine.detail
    respond = a.reviewer.chat
    admission = {"client": "review", "harnessId": "codex", "profileId": "profile", "payerId": "payer"}

    def chat(*args, **kwargs):
        # The fixture's actual API send settles $0.01 before returning. Give its
        # ordinary successful reply that exact receipt as the real adapter does.
        answer, usage = respond(*args, **kwargs)
        attempt = last_physical_attempt_capture()
        assert attempt.state == "settled"
        return answer, {**usage, "cost": 0.01, "cost_final": True, "ledger_attempt_ids": [attempt.attempt_id]}

    def detail(gateway, run_id):
        row = terminal(gateway, run_id)
        cash = 0.37 if run_id == "run-1" else 0.42
        if run_id == "run-1" and prior_price == "included":
            row["summary"].pop("spendUsd")  # ordinary included usage, no cash report and no credit selection
        else:
            bill = ({"cashKnowledge": "unknown"} if run_id == "run-1" and prior_price == "unpriced" else
                    {"cashKnowledge": "exact", "cashUsd": cash})
            row["attemptExecution"] = [{"attemptId": "a01", "creditAdmissions": [admission], "usageCost": bill}]
        return row

    monkeypatch.setattr(a.engine, "detail", detail)
    monkeypatch.setattr(a.reviewer, "chat", chat)
    first = _wave(a)
    stopped = first["continuable_seats"][0]
    continued = _call(a, review_reference=first["review_reference"], continue_seats=_selected(stopped))
    record = load_record(ledger_root(a.ctx), first["record_id"])
    seat = next(row for row in record["rows"] if row["seat_id"] == "second")
    (prior,) = seat["prior_operations"]
    assert prior["operation_id"] == stopped["operation_id"] != seat["operation_id"]
    assert prior["cost_kind"] == {"exact": "measured", "unpriced": "unknown", "included": "subscription"}[prior_price]
    assert continued["cost"] == {"usd": 0.42, "unknown": False} and len(a.engine.posts) == 2

    panel = ledger_record_panel(record)
    current = next(actor for actor in panel["actors"] if actor["slot_id"] == "second")
    assert current["cost"] == {"kind": "usd", "usd": 0.42}  # only the successor's execution
    other = next(actor["cost"] for actor in panel["actors"] if actor["slot_id"] == "first")
    assert other["kind"] == "usd"
    amount = round(other["usd"] + (0.79 if prior_price == "exact" else 0.42), 6)
    partial = prior_price == "unpriced"
    assert panel["cost"] == {"usd": amount, "seats": {"usd": 1 if partial else 2, "subscription": 0,
                                                     "unknown": int(partial)}, **({"partial": True} if partial else {})}
    assert panel["cost"]["usd"] == continued["wave_cost"]["usd"]
    words = f"Wave total: ${amount:.2f}" + (" in known charges · 1 seat cost unknown" if partial else "")
    assert words in _render(a.ctx.task_id, {"panels": [panel]})["card"].splitlines()
    # A repeated copy of the same archived operation does not become a second charge or seat.
    seat["prior_operations"].append(copy.deepcopy(prior))
    assert ledger_record_panel(record)["cost"] == panel["cost"]


@pytest.mark.parametrize("accepted", [False, True], ids=["not-bound", "reply-lost"])
def test_a_successor_refused_after_its_post_stays_unknown_and_its_repeat_choice_replays_it(stopped_wave, monkeypatch, accepted):
    """An engine 404 answering the successor's entered POST is no proof it created nothing (#3138): the successor
    is never ``failed_definite``, the seat stays owed and offers no new choice, and the author's repeated choice
    rejoins it by replaying the same key and bytes (``review_continuation``'s rule for an UNKNOWN send)."""
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    refusal = ClaudexorUnavailable("predecessor_unknown", "no run owned by this daemon", status_code=404)
    if accepted:
        send = a.engine.start

        def lose_reply(gateway, body, key):
            handle = send(gateway, body, key)
            if len(a.engine.posts) == 2:
                raise refusal  # an ambiguous reply can follow a real accepted run
            return handle

        monkeypatch.setattr(a.engine, "start", lose_reply)
    else:
        a.engine.refuse_next = refusal
    refused = _call(a, review_reference=reference, continue_seats=[{"seat_id": "second", "operation_id": named}])
    seat = _seat(a, record_id)
    successor = seat["continuations"][0]["operation_id"]
    token = seat["continuations"][0]["invocation_id"]
    assert delegate_custody.invocation_record(a.data, token)["state"] == "pending"
    assert (refused["state"], refused["continuable_seats"]) == ("pending", [])  # owed, not offered anew
    assert (seat["operation_id"], seat["status"], seat["operation_state"]) == (successor, "pending", "in_flight")
    (_first, _k), (refused_post, refused_key) = a.engine.posts
    assert (refused_key in a.engine.keys) is accepted
    assert refused["collection_gap"].startswith("Review start not confirmed for second (predecessor_unknown)"), refused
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


def _final_attempt_models(engine, monkeypatch, directory, models):
    """Run the real final-attempt reader against distinct observed names, never the requested model label."""
    original_detail = engine.detail

    def detail_with_final_attempt(gateway, run_id):
        detail = original_detail(gateway, run_id)
        run_dir = directory / run_id
        final = run_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        (final / "telemetry.yaml").write_text(json.dumps({
            "run_id": run_id, "final_attempt_id": "a01", "attempts": [{
                "attempt_id": "a01", "harness_id": "fake-review", "observed_model": models[run_id],
            }],
        }), encoding="utf-8")
        detail["summary"].update(runId=run_id, runDir=str(run_dir))
        return detail

    monkeypatch.setattr(engine, "detail", detail_with_final_attempt)


def test_an_accepted_successor_whose_reply_was_lost_is_rejoined_with_the_same_key_and_bytes(stopped_wave, monkeypatch, tmp_path):
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    models = {"run-1": "fake-stopped-model", "run-2": "fake-successor-model"}
    _final_attempt_models(a.engine, monkeypatch, tmp_path, models)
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


@pytest.mark.parametrize("reissue,mail,unreadable", [
    (False, True, False), (True, True, False), (False, False, False), (True, False, False), (True, True, True),
], ids=["reference", "identical-round", "reference-completed", "identical-round-completed", "unreadable"])
def test_a_pause_before_the_first_post_holds_the_selected_start_and_resume_sends_that_key_once(
        stopped_wave, monkeypatch, reissue, mail, unreadable):
    """Real transitions on one synthetic wave: the choice records its successor START never handed off, then the
    deciding task enters a budget pause before the first POST. Nothing is sent and the START is held with its exact key
    and bytes. After Resume and a process restart a call sends that same START once; while it is being sent, a
    competing reader already finds it handed off, so no pause could claim it unsent any more. With ``mail`` a new owner
    message returns that author while the run is held. The successor's price is the sending call's, which handed it off
    first: known once its run returned, unknown while it may still pay; never the choice's that only recorded it, nor a
    later read's, which shows the purchase's whole bill at $0."""
    import threading

    from ouroboros import budget_pause, review_session_custody
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
    from ouroboros.review_price import retained_bill
    from ouroboros.task_results import load_task_result
    from tests.test_receptive_commit_review import TASK

    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    pausing, real = {"on": False}, review_session_custody.prepare_continuation_send

    def pause_then_prepare(*args, **kwargs):  # the step every continuation POST takes after its START exists
        pausing["on"] = True
        return real(*args, **kwargs)
    monkeypatch.setattr(review_session_custody, "prepare_continuation_send", pause_then_prepare)
    monkeypatch.setattr(budget_pause, "dispatch_fenced", lambda task: pausing["on"] and task == a.ctx.task_id)
    chose = _call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}])
    assert chose["cost"] == {"usd": 0.0, "unknown": False}, "recording and carrying a START hands nothing off"
    decision = _seat(a, record_id)["continuations"][0]
    token = decision["invocation_id"]
    held = delegate_custody.invocation_record(a.data, token)
    assert pausing["on"] and len(a.engine.posts) == 1, "nothing was POSTed under the pause"
    assert (held["state"], held["handoff"]) == ("pending", "unsent") and held["request"]["continueFrom"] == "run-1"
    assert _seat(a, record_id)["operation_state"] == "in_flight", "held for Resume, not lost"
    pausing["on"] = False  # Resume
    monkeypatch.setattr(review_session_custody, "prepare_continuation_send", real)
    delegate_custody._CUSTODY.clear()  # and a restart
    read = _call(a, review_reference=reference, read=True)
    assert read["state"] == "pending" and len(a.engine.posts) == 1
    assert delegate_custody.invocation_record(a.data, token) == held
    during, send, detail = [], a.engine.start, a.engine.detail
    running, release, outcome = threading.Event(), threading.Event(), {}

    def competing_reader_then_send(gateway, request, key):
        during.append(delegate_custody.invocation_record(a.data, key).get("handoff"))
        return send(gateway, request, key)

    def delayed_answer(gateway, run_id):
        if run_id == "run-2" and not release.is_set():
            running.set()
            return _terminal_detail("", state="running")
        return detail(gateway, run_id)

    a.engine.start = competing_reader_then_send
    a.engine.detail = delayed_answer
    if not mail:
        release.set()  # the resumed run answers while its sending call still waits
    if unreadable:
        from ouroboros.tools import review_change

        original_revision = review_change.revise_record

        def unavailable(drive, address, merge):
            assert address == record_id
            raise PermissionError("review ledger is unavailable at settlement")

        monkeypatch.setattr(review_change, "revise_record", unavailable)
    thread = _change(a, outcome, **(INDEX_REVIEW if reissue else {"review_reference": reference}))
    try:
        if mail:
            assert running.wait(HANG_GUARD_SEC), outcome
            pointers = load_task_result(a.data, TASK).get("review_operations", {}).values()
            assert any(p["operations"] == {"second": decision["operation_id"]} for p in pointers)
            message = "Can I answer while this reviewer works?"
            write_owner_message(a.data, message, TASK)
            thread.join(HANG_GUARD_SEC)
            assert not thread.is_alive(), "the author remained blocked on its own resumed review_change"
            pending = _review_json(outcome["result"])
            assert pending["state"] == "pending" and pending["record_id"] == record_id, pending
            assert pending["cost"]["unknown"] is True, "its own run has not returned: what it pays is not known yet"
            if unreadable:
                assert pending["durable"] is False and a.ctx._left_review_wait is None
                assert not pending["continuable_seats"]
                assert any(reason.startswith("review_ledger_unwritten") for reason in pending["degraded_reasons"])
                monkeypatch.setattr(review_change, "revise_record", original_revision)
            assert [entry["text"] for entry in drain_owner_entries(
                a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)] == [message]
    finally:
        release.set()
    _join(thread)
    sent = _review_json(outcome["result"])
    collected = _call(a, review_reference=reference)
    assert collected["state"] == "settled" and SESSION_ANSWER in json.dumps(_seat(a, record_id)), collected
    assert [key for _body, key in a.engine.posts[1:]] == [token] and a.engine.posts[1][0] == held["request"]
    assert during == ["entered"], "handed off before the transport call"
    assert _seat(a, record_id)["continuations"] == [decision]
    record = load_record(ledger_root(a.ctx), record_id)
    share = retained_bill(record, {decision["operation_id"]})  # the successor alone, not the stopped run it continues
    assert share == {"usd": 0.5, "unknown": False} and collected["wave_cost"] == retained_bill(record), collected
    if not mail:  # the call that handed the START off first, its run returned
        assert sent["cost"] == share and sent["wave_cost"] == retained_bill(record), sent
    assert collected["cost"] == {"usd": 0.0, "unknown": False} and len(a.engine.posts) == 2  # a later read sends nothing


def _interrupt_before_start(*_args, **_kwargs):
    raise OSError("process ended after the choice")


def test_a_choice_recorded_before_a_crash_is_sent_only_by_an_explicit_collection(stopped_wave, monkeypatch):
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    named = first["continuable_seats"][0]["operation_id"]
    real = review_continuation._start_requested
    monkeypatch.setattr(review_continuation, "_start_requested", _interrupt_before_start)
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


@contextmanager
def _waiting_choice(a, monkeypatch, reference, choice):
    """The choice runs as its author's call and is seen to wait on a chosen operation this process still publishes."""
    import threading

    from ouroboros import review_custody
    from ouroboros.tools.review_change import _handle_review_change

    entry = review_custody.ActiveReviewAttempt(key="still-publishing", operation_id=choice[0]["operation_id"])
    waiting, wait, outcome = threading.Event(), review_continuation._await_publication, {}
    monkeypatch.setattr(review_continuation, "_await_publication", lambda *args: (waiting.set(), wait(*args))[1])

    def run():
        try:
            with _parent(a):
                outcome["text"] = _handle_review_change(a.ctx, review_reference=reference, continue_seats=choice)
        except BaseException as exc:
            outcome["error"] = exc

    thread = None
    with review_custody._ACTIVE_LOCK:
        assert entry.key not in review_custody._ACTIVE
        review_custody._ACTIVE[entry.key] = entry
    try:
        thread = _produce(a, run)
        until(lambda: waiting.is_set() or not thread.is_alive())
        if "error" in outcome:
            raise outcome["error"]
        assert waiting.is_set(), outcome
        yield outcome
        _join(thread)  # Pause or the window must end the wait while the publisher is still present.
        if "error" in outcome:
            raise outcome["error"]
    finally:
        with review_custody._ACTIVE_LOCK:
            if review_custody._ACTIVE.get(entry.key) is entry:
                del review_custody._ACTIVE[entry.key]
        if thread is not None and thread.is_alive():
            _join(thread)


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
    try:
        with _waiting_choice(a, monkeypatch, reference, choice) as outcome:
            if ending == "pause":
                budget_pause.begin_dispatch_fence(TASK)
            else:  # the stopped run's own window ends while the choice waits
                from ouroboros import delegate_invocation

                end = parse_deadline_ts(review_continuation._window_end(
                    delegate_custody.custody_root(a.ctx), delegate_invocation.operation_record(
                        delegate_custody.custody_root(a.ctx), choice[0]["operation_id"], "second")))
                monkeypatch.setattr(deadline_utils, "utc_now", lambda: end + timedelta(seconds=1))
        refused = json.loads(outcome["text"])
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
        _join(thread)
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
    payload = _review_json(text)
    assert payload.get("review_reference"), text
    return payload


@pytest.mark.parametrize("changed", [False, True])
def test_a_commit_continuation_continues_the_old_frozen_subject_and_never_commits_by_itself(
        stopped_wave, changed, monkeypatch, tmp_path):
    """An explicit continue_seats continues the seat of the OLD frozen subject: with the reviewed bytes staged it runs in
    the paid gate itself; with the author's later bytes staged it runs read-only (#2797), the files and index left as
    they are. Either way it is one new generation of the same wave, and nothing is committed by it."""
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions

    a = stopped_wave
    models = {"run-1": "fake-stopped-model", "run-2": "fake-successor-model"}
    if not changed:
        _final_attempt_models(a.engine, monkeypatch, tmp_path, models)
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
    if not changed:  # the gate's ledger reads the continued run's own execution, which its collector copy received
        seat = _seat(a, record_id)
        assert (seat["effective"]["source"], seat["observed_model"]) == ("reviewer_slot_last_execution", models["run-2"]), seat
        last = reviewer_slot_last_executions()["second"]
        assert (last["review_record_id"], last["effective"]["model"]) == (record_id, models["run-2"]), last
    assert "no commit, tag or push occurred" in continued or "nothing was staged, committed" in continued, continued
    assert _git(a.repo, "rev-parse", "HEAD") == head
    if changed:
        assert "read-only" in continued and "recorded subject" in continued, continued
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

    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self, *, capabilities=None: _AnyRoute({"*": {"prompt_budget": budget}}),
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
        def restore(data_root, mapping, **kwargs):  # mapped at the choice, unreadable when the checkout is put back
            mapped.append(relative in [view["relative"] for view in mapping["sources"]])
            frozen.unlink(missing_ok=True)
            return real(data_root, mapping, **kwargs)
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
        started.wait(HOLD_SEC)
        try:
            return release(*args)
        finally:
            released.set()
    monkeypatch.setattr(review_frames, "release_recorded_frames", held_release)

    def start(gateway, request, key):
        before, response = frame.is_file(), begin(gateway, request, key)
        started.set()
        at_start.append((before, released.wait(HANG_GUARD_SEC), frame.is_file()))
        return response
    a.engine.start = start
    other = copy.copy(a)
    other.ctx = copy.copy(a.ctx)
    older = _produce(a, lambda: _call(other, review_reference=reference))
    try:
        assert waiting.wait(HANG_GUARD_SEC), "the settled wave's collection reaches its release of the frames"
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


@posix_git
@pytest.mark.parametrize("ending", ["stop", "window"])
def test_a_recorded_choice_ends_with_its_stop_or_its_window_while_its_checkout_is_written_back(
        stopped_wave, monkeypatch, slow_git, ending):  # noqa: F811
    """Its author is an ordinary pooled worker. The copy is written no longer than the stopped run's own window, and a
    Stop is called a Stop: the choice stands, nothing was started, and its repeat sends that very successor."""
    from datetime import timedelta

    from ouroboros import deadline_utils
    from ouroboros.tools.review_change import _handle_review_change

    a, now = stopped_wave, deadline_utils.utc_now
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")  # the stopped run had a window to keep
    first, _original = _released_range_wave(a, monkeypatch)

    def choose():
        with running(a.ctx, a.data, a.ctx.task_id):
            return _review_json(_handle_review_change(a.ctx, review_reference=first["review_reference"],
                                                      continue_seats=_selected(first["continuable_seats"][0])))
    slow_git.mode("waiting")
    if ending == "stop":
        slow_git.once_writing(lambda: ask_to_stop(a.data, a.ctx.task_id))
    else:
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: now() + timedelta(seconds=700 if slow_git.writing else 0))
    out = choose()
    seat = _seat(a, first["record_id"])
    [decision] = seat["continuations"]
    assert not delegate_custody.invocation_record(a.data, decision["invocation_id"]) and len(a.engine.posts) == 1, out
    if ending == "window":
        assert (seat["operation_id"], seat["failure_code"]) == (decision["operation_id"], review_continuation.WINDOW_SPENT), seat
        return
    assert (out["status"], out["reason"]) == ("decided_unsent", "stopped_or_paused"), out
    forget(a.data, a.ctx)
    slow_git.mode("plain")
    choose()
    assert _seat(a, first["record_id"])["continuations"] == [decision]
    assert [key for _body, key in a.engine.posts[1:]] == [decision["invocation_id"]]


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


def test_a_legacy_system_index_uses_its_intact_checkout_when_its_diff_spelling_is_gone(stopped_wave, monkeypatch):
    """A real legacy c/i patch can't be rendered today; its original checkout and request still identify the subject.

    An altered work file is refused before the choice. A crash replay of the saved START checks the same checkout
    and exact paged views before repeating its original transport key and bytes, never the author's current tree.
    """
    import hashlib
    import pathlib
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_session_custody import prepare_continuation_send
    from ouroboros.tools import review_subject
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference
    from tests.test_review_change_end_to_end import _legacy_system_index_patch

    a = stopped_wave
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self, *, capabilities=None: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
    with monkeypatch.context() as legacy:
        digest = _legacy_system_index_patch(legacy, a.repo)
        legacy.setattr(review_subject, "checkout_retention", lambda _retain: {"custody_undetermined": True})
        first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    original = a.engine.posts[0][0]
    checkout = pathlib.Path(original["scope"]["root"])
    subject = first["subject"]
    named = _drive_files(json.dumps(original))
    assert checkout.is_dir() and named and digest == subject["diff_sha"]
    _git(a.repo, "config", "diff.mnemonicPrefix", "false")
    _git(a.repo, "config", "core.abbrev", "14")
    with pytest.raises(review_subject.StagedReviewBindingMismatch):
        review_subject._patch(a.repo, subject["base"], subject["tree_sha"], expected_sha=digest)

    change = checkout / "change.py"
    saved = change.read_bytes()
    marker = checkout.parent / review_subject.CHECKOUT_MARKER
    before = marker.read_bytes(), _seat(a, record_id)
    chosen = [{"seat_id": "second", "operation_id": before[1]["operation_id"]}]
    change.write_bytes(b"not the reviewed file\n")
    refusal = _call(a, review_reference=reference, continue_seats=chosen)
    assert (refusal["status"], refusal["reason"]) == ("refused", "subject_unavailable"), refusal
    assert (marker.read_bytes(), _seat(a, record_id), len(a.engine.posts)) == (*before, 1)
    change.write_bytes(saved)
    (a.repo / "change.py").write_bytes(b"today = 99\n")
    _git(a.repo, "add", "change.py")
    assert _call(a, review_reference=reference, read=True)["continuable_seats"]
    assert (marker.read_bytes(), _seat(a, record_id), len(a.engine.posts)) == (*before, 1)

    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, chosen)
    [decision] = _seat(a, record_id)["continuations"]
    token = decision["invocation_id"]
    start = delegate_custody.invocation_record(a.data, token)
    assert start["review_subject_restore"]["subject"]["diff_sha"] == digest and len(a.engine.posts) == 1
    change.unlink()
    with pytest.raises(ReviewRouteUnavailable) as refusal:
        prepare_continuation_send(SimpleNamespace(operation_id=decision["operation_id"]), a.data, start, "")
    assert refusal.value.code == "review_subject_unavailable" and len(a.engine.posts) == 1
    assert not change.exists() and delegate_custody.invocation_record(a.data, token)["request"] == start["request"]
    change.write_bytes(saved)
    FakeGateway().start_run(start["request"], idempotency_key=token)  # accepted while the author died before binding
    delegate_custody._CUSTODY.clear()
    seen = _root_at_post(a, [*named, "change.py"])
    final = _call(a, review_reference=reference)
    assert final["state"] == "settled" and SESSION_ANSWER in json.dumps(_seat(a, record_id)), final
    [post] = seen
    assert (post["key"], post["root"], post["tree"]) == (token, str(checkout), subject["tree_sha"]), post
    assert all(post["files"][name] == name.rsplit("/", 1)[1][:-4] for name in named), post
    assert post["files"]["change.py"] == hashlib.sha256(saved).hexdigest()
    assert a.engine.posts[-1] == a.engine.posts[-2] and len(_seat(a, record_id)["continuations"]) == 1


@pytest.mark.parametrize("case", ["partial-kept-at-choice", "partial-before-start", "partial-before-replay", "intact-kept"])
def test_a_reproducible_diff_does_not_prove_its_retained_working_files(stopped_wave, monkeypatch, case):
    """A legacy finished marker and Git index survived a removal, the reviewed file did not.

    Keep changes whether we may rebuild, never whether a complete copy may be read. The replay case deletes
    the file after a START exists, and observes the recovered request at the fake engine's transport boundary.
    """
    import hashlib
    import pathlib

    from ouroboros import owner_keep
    from ouroboros.tools import review_subject
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    with monkeypatch.context() as retained:
        retained.setattr(review_subject, "checkout_retention", lambda _retain: {"custody_undetermined": True})
        first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    subject = first["subject"]
    checkout = pathlib.Path(a.engine.posts[0][0]["scope"]["root"])
    marker, edit = checkout.parent / review_subject.CHECKOUT_MARKER, checkout / "change.py"
    prior = edit.read_bytes()
    marker.write_text(json.dumps({"schema_version": 1, "task_id": a.ctx.task_id, "created_at": "2026-01-01T00:00:00+00:00"}),
                      encoding="utf-8")
    assert first["continuable_seats"] and _git(checkout, "write-tree") == subject["tree_sha"] and len(a.engine.posts) == 1
    review_subject._patch(a.repo, subject["base"], subject["tree_sha"], expected_sha=subject["diff_sha"])
    if case.endswith("kept") or "kept-at" in case:
        monkeypatch.setattr(owner_keep, "is_kept", lambda _root, task: task == a.ctx.task_id)
    choice = [{"seat_id": "second", "operation_id": first["continuable_seats"][0]["operation_id"]}]
    if case == "partial-before-replay":
        root, attempt, record = resolve_reference(a.ctx, reference)
        continue_or_repair(a.ctx, root, attempt, record, choice)
        [decision] = _seat(a, record_id)["continuations"]
        start = delegate_custody.invocation_record(a.data, decision["invocation_id"])
        assert start["state"] == "pending" and "retained_index" not in start["review_subject_restore"]
        delegate_custody._CUSTODY.clear()
    if case != "intact-kept":
        edit.unlink()
        assert (checkout / ".git").is_file() and _git(checkout, "write-tree") == subject["tree_sha"]

    if case == "partial-kept-at-choice":
        assert not _call(a, review_reference=reference, read=True)["continuable_seats"]
        old = marker.read_bytes(), _seat(a, record_id)
        refused = _call(a, review_reference=reference, continue_seats=choice)
        assert (refused["status"], refused["reason"]) == ("refused", "subject_unavailable"), refused
        assert (marker.read_bytes(), _seat(a, record_id)) == old and not edit.exists() and len(a.engine.posts) == 1
        return

    seen = _root_at_post(a, ["change.py"])
    kwargs = {} if case == "partial-before-replay" else {"continue_seats": choice}
    out = _call(a, review_reference=reference, **kwargs)
    assert out["state"] == "settled" and SESSION_ANSWER in json.dumps(_seat(a, record_id)), out
    [post] = seen
    assert post["tree"] == subject["tree_sha"] and post["files"]["change.py"] == hashlib.sha256(prior).hexdigest(), post
    if case == "partial-before-replay":
        assert post["key"] == decision["invocation_id"] and a.engine.posts[-1][0] == start["request"]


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
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self, *, capabilities=None: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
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

    from ouroboros.review_checking_prune import _remove_unless_kept
    from ouroboros.tools.review_checkout import _checkout_marker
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
    judged = _checkout_marker(entry)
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
    _join(worker)
    assert done["wrote"] is True and (entry / "repo.noindex").is_dir()
    assert _remove_unless_kept(a.data, entry, ((), {}), judged).endswith("rebuilt_since_judged")
    with task_custody_lock(a.data, "deciding-task", timeout_sec=5):
        assert _remove_unless_kept(a.data, entry, ((), {}), _checkout_marker(entry)).endswith("busy")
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
        _remove_unless_kept,
        _review_rounds,
        prune_review_checkouts,
    )
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.tools import review_subject
    from ouroboros.tools.review_checkout import CHECKOUT_MARKER, _checkout_marker

    a = stopped_wave
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self, *, capabilities=None: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
    with pytest.MonkeyPatch.context() as kept:  # the wave ends with its custody undetermined: isolated_checkout keeps the checkout
        kept.setattr(review_subject, "checkout_retention", lambda _retain: {"custody_undetermined": "scripted"})
        handback = _commit_json(_commit_call(a))
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    original = a.engine.posts[0][0]
    checkout = pathlib.Path(original["scope"]["root"])
    named = _drive_files(json.dumps(original))
    predecessor, successor = a.ctx.task_id, "continued-task"
    assert checkout.is_dir() and named and json.loads((checkout.parent / CHECKOUT_MARKER).read_text())["task_id"] == predecessor
    judged = _checkout_marker(checkout.parent)  # an already-started pass judged this checkout removable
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

    def removal_then_send(invocation, data_root, record, run_id, **kwargs):
        removals.append(_remove_unless_kept(a.data, checkout.parent, _review_rounds(a.data), judged))
        return real_prepare(invocation, data_root, record, run_id, **kwargs)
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


@pytest.mark.parametrize("restaged", [False, True], ids=["released", "retained-and-restaged"])
def test_a_gate_continuation_on_the_reviewed_bytes_posts_with_every_paged_view(stopped_wave, monkeypatch, restaged):
    """Continue the original staged gate and read its paged views. Its retained tree must stay intact even if the
    live index changes after the continuation is armed; the released one is restored only by the saved START."""
    import pathlib

    from ouroboros.tools import git_review_cycle, review_subject

    a = stopped_wave
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self, *, capabilities=None: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
    with monkeypatch.context() as retained:
        if restaged:
            retained.setattr(review_subject, "checkout_retention", lambda _retain: {"custody_undetermined": True})
        handback = _commit_json(_commit_call(a))
    reference, offer = handback["review_reference"], handback["continuable_seats"]
    original = a.engine.posts[0][0]
    named = _drive_files(json.dumps(original))
    checkout = pathlib.Path(original["scope"]["root"])
    assert named and checkout.exists() == restaged
    _git(a.repo, "add", "change.py")
    original_tree = _git(a.repo, "write-tree")
    if restaged:
        real, path = git_review_cycle._receptive_wave, a.repo / "change.py"
        saved = path.read_bytes()
        def interleave(*args, **kwargs):
            path.write_bytes(b"intervening = True\n")
            _git(a.repo, "add", "change.py")
            try:
                entered = real(*args, **kwargs)
                assert _git(checkout, "write-tree") == original_tree and (checkout / "change.py").read_bytes() == saved
                return entered
            finally:
                path.write_bytes(saved)
                _git(a.repo, "add", "change.py")
        monkeypatch.setattr(git_review_cycle, "_receptive_wave", interleave)
    seen = _root_at_post(a, named)
    continued = _commit_call(a, review_reference=reference, continue_seats=[
        {"seat_id": "second", "operation_id": offer[0]["operation_id"]}])
    [post] = seen
    assert post["root"] == original["scope"]["root"] and post["tree"] == original_tree, (post, continued)
    assert all(post["files"][name] == name.rsplit("/", 1)[1][:-4] for name in named), post["files"]
    assert "read-only" not in continued, "the exact bytes continue inside the paid gate itself"


@pytest.fixture
def held_commit_successor(stopped_wave, monkeypatch):
    """Gate the synthetic engine's answer and the step before its successor POST, not the author drain."""
    import pathlib
    import subprocess
    import threading
    from types import SimpleNamespace

    from ouroboros import claudexor_daemon, review_session_custody
    from ouroboros.tools.review_subject import CHECKOUT_MARKER

    a = stopped_wave
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    handback = _commit_json(_commit_call(a))
    reference, [offer] = handback["review_reference"], handback["continuable_seats"]
    choice = [{key: offer[key] for key in ("seat_id", "operation_id")}]
    checkout = pathlib.Path(a.engine.posts[0][0]["scope"]["root"])
    assert "review_checkouts" in checkout.parts and len(a.engine.posts) == 1
    index = _git(a.repo, "ls-files", "-s")
    head = _git(a.repo, "rev-parse", "HEAD")
    tags = _git(a.repo, "tag", "--list")
    # The reviewed bytes exactly as staged (a Windows text write stages CRLF here), never a literal.
    staged = subprocess.run(["git", "show", ":change.py"], cwd=a.repo, check=True, capture_output=True).stdout
    preparing, may_post, running, may_answer = (threading.Event() for _ in range(4))
    source_reads = []
    real_prepare, answered = review_session_custody.prepare_continuation_send, a.engine.detail

    def prepare(invocation, root, record, run_id, **kwargs):
        if not run_id:
            preparing.set()
            assert may_post.wait(HOLD_SEC), "the test did not release preparation"
        return real_prepare(invocation, root, record, run_id, **kwargs)

    def detail(gateway, run_id):
        if run_id == "run-2":
            running.set()
            if not may_answer.is_set():
                return _terminal_detail("", state="running")
            source_reads.append((checkout / "change.py").read_bytes())
        return answered(gateway, run_id)

    monkeypatch.setattr(review_session_custody, "prepare_continuation_send", prepare)
    a.engine.detail = detail
    held = SimpleNamespace(a=a, reference=reference, choice=choice, record_id=reference["review_record_id"],
                           checkout=checkout, marker=checkout.parent / CHECKOUT_MARKER, source_reads=source_reads,
                           staged=staged, index=index, head=head, tags=tags, rounds=list(a.reviewer.rounds),
                           preparing=preparing, may_post=may_post, running=running, may_answer=may_answer)
    try:
        yield held
    finally:
        may_post.set()
        may_answer.set()


def _pending_commit_handback(held, thread, outcome, *, mail):
    """The consumer returns while the successor is held; neither a timeout nor an answer can satisfy this."""
    from ouroboros import review_pause

    thread.join(HANG_GUARD_SEC)
    assert not thread.is_alive(), "the author remained blocked on the held successor"
    handback = _commit_json(outcome["result"])
    returned, attempt = handback["review_reference"], handback["review_outcome"]
    assert (attempt["status"], attempt["phase"], attempt["paid"], attempt["late_result_pending"]) == (
        "reviewing", "late_wait", True, True), attempt
    assert {key: value for key, value in returned.items() if key != "shown_outcomes"} == {
        key: value for key, value in held.reference.items() if key != "shown_outcomes"}
    seat = _seat(held.a, held.record_id)
    [choice] = seat["continuations"]
    assert seat["status"] == "pending" and seat["operation_id"] == choice["operation_id"]
    left = [row["reason"] for row in held.a.ctx._review_detached_operations if row["operation_id"] == choice["operation_id"]]
    assert left == [review_pause.ADDRESSED_EVENT if mail else "owner_pause"], left  # why the author left, not its words
    assert held.marker.is_file() and (held.checkout / "change.py").read_bytes() == held.staged
    return choice


def _left_row(held):
    """The attempt row the author left: still the late wait whatever the held reviewer's send later stamps."""
    [row] = [row for row in load_state(held.a.data).attempts if row.review_record_id == held.record_id]
    return row.paid, row.phase, row.late_result_pending


def _collect_answer_without_new_commit(held, choice):
    a = held.a
    assert _git(a.repo, "ls-files", "-s") == held.index
    held.may_answer.set()
    answer = _commit_call(a, review_reference=held.reference)
    assert SESSION_ANSWER in answer, answer
    assert held.source_reads and set(held.source_reads) == {held.staged}
    seat = _seat(a, held.record_id)
    assert seat["status"] == "responded" and seat["continuations"] == [choice]
    assert seat["operation_id"] == choice["operation_id"]
    [attempt] = [row for row in load_state(a.data).attempts if row.review_record_id == held.record_id]
    assert (attempt.attempt, attempt.paid) == (held.reference["attempt"], True)
    assert len(a.engine.posts) == 2 and a.engine.posts[1][1] == choice["invocation_id"]
    assert [body["scope"]["root"] for body, _ in a.engine.posts] == [str(held.checkout)] * 2
    assert a.engine.posts[1][0]["continueFrom"] == "run-1"
    assert list(a.reviewer.rounds) == held.rounds, "the other seat did not run again"
    assert not any(g.cancels for g in FakeGateway.instances), "neither mail nor Pause cancels a sent reviewer"
    assert _git(a.repo, "rev-parse", "HEAD") == held.head and _git(a.repo, "tag", "--list") == held.tags
    assert _git(a.repo, "ls-files", "-s") == held.index and not a.pushes


@pytest.mark.parametrize("arrival", ["mail-running", "mail-preparing", "mail-preparing-reused", "mail-preparing-resume", "pause-running"])
def test_unchanged_commit_continuation_can_leave_the_wait_without_leaving_its_reviewer(held_commit_successor, arrival):
    """``mail-preparing-reused``: the author's next call on the same context is refused before any wave, then the held
    successor sends; its paid stamp names the row it was installed for, never that later call's cleared state."""
    from ouroboros import owner_pause, review_pause
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
    from ouroboros.review_checking_prune import prune_review_checkouts
    from tests.test_receptive_commit_review import TASK, _commit

    held, outcome = held_commit_successor, {}
    a, before = held.a, arrival.startswith("mail-preparing")
    if not before:
        held.may_post.set()
    thread = _commit(a, outcome, review_reference=held.reference, continue_seats=held.choice)
    assert (held.preparing if before else held.running).wait(HANG_GUARD_SEC), outcome
    assert len(a.engine.posts) == (1 if before else 2)
    marker = held.marker.read_bytes()
    mailed = arrival != "pause-running"
    if mailed:
        write_owner_message(a.data, "Let me respond before this reviewer finishes", TASK)
    else:
        owner_pause.install_fence(a.data, TASK, request_id="pause-continued-review-after-post")
    try:
        choice = _pending_commit_handback(held, thread, outcome, mail=mailed)
        if mailed:
            messages = drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)
            assert [entry["text"] for entry in messages] == ["Let me respond before this reviewer finishes"]
        if arrival.endswith("reused"):
            refused = _commit_call(a, message="Another change", review_reference=held.reference)
            assert "cannot change its commit message" in refused and len(a.engine.posts) == 1, refused
        swept = prune_review_checkouts(a.data, {TASK}, retention_days=0)
        assert swept["checkouts_removed"] == 0 and held.marker.read_bytes() == marker
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")  # working bytes only; index stays exact
        if arrival.endswith("resume"):
            from ouroboros.budget_pause import enter_owner_pause
            from ouroboros.delegate_invocation import HANDOFF_UNSENT
            from tests._budget_pause_exact_helpers import _loop_ctx

            ctx, limit = _loop_ctx(a.data, TASK, direct=True)
            [operation] = review_pause.live_detached_operations(TASK)
            fence, _ = owner_pause.install_fence(a.data, TASK, request_id="pause-after-mail")

            def resume_from_park(_ctx, checkpoint):
                pause = checkpoint["owner_pause"]
                assert pause["fence_id"] == fence["fence_id"] and pause["detached_reviews"] == [operation]
                assert not held.may_post.is_set() and len(a.engine.posts) == 1
                owner_pause.release_fence(a.data, TASK, reason="owner_resume")
                return "control:owner_resume"

            ctx.owner_wait_callback = resume_from_park
            assert enter_owner_pause(limit) and not owner_pause.member_fence(ctx)
            held.may_answer.set()  # even on a regression, let an incorrectly started reviewer settle
            held.may_post.set()
            until(lambda: review_pause.review_operation_state(operation["owner_id"]) == "closed")
            assert len(a.engine.posts) == 1, "the old worker sent its first POST after the author resumed"
            saved = delegate_custody.invocation_record(a.data, choice["invocation_id"])
            assert (saved["state"], saved["handoff"]) == ("pending", HANDOFF_UNSENT)
            first = outcome["result"]  # the first pending reply advised the re-issue that sends this start: it may charge
            assert "may send an unsent review and incur a charge" in first and "(no second dispatch)" not in first, first
            # The closed wait's custody notice reaches the author's next round before it collects.
            until(lambda: drain_owner_entries(a.data, TASK, set(a.ctx._loop_mailbox_seen_ids), 1))
            [notice] = drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)
            assert (notice["kind"], notice["provenance"], notice["source_task_id"]) == ("task_message", "system", TASK)
            # The saved handoff is unsent; collection below exercises the possible send.
            text = notice["text"]
            assert "saved verdict costs $0" in text, text
            assert "may send an unsent review and incur a charge" in text, text
            assert "first Light reading may also cost" in text, text
        else:
            held.may_post.set()  # mail alone must not fence the physical send
            assert held.running.wait(HANG_GUARD_SEC), outcome
        assert _left_row(held) == (True, "late_wait", True)
    finally:
        if not mailed or arrival.endswith("resume"):
            owner_pause.release_fence(a.data, TASK, reason="owner_resume")
    _collect_answer_without_new_commit(held, choice)


@pytest.mark.parametrize("was_projected", [False, True], ids=["recover-choice", "resume-unsent-start"])
def test_own_recovered_commit_successor_hears_mail_but_read_only_collection_never_sends(
        held_commit_successor, monkeypatch, was_projected):
    from ouroboros import owner_pause
    from ouroboros.delegate_invocation import HANDOFF_UNSENT
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK
    from tests.test_receptive_commit_review import TASK, _commit

    held, outcome = held_commit_successor, {}
    a = held.a
    if was_projected:
        thread = _commit(a, outcome, review_reference=held.reference, continue_seats=held.choice)
        assert held.preparing.wait(HANG_GUARD_SEC), outcome
        owner_pause.install_fence(a.data, TASK, request_id="pause-continued-review-before-post")
        try:
            choice = _pending_commit_handback(held, thread, outcome, mail=False)
            [attempt] = [row for row in load_state(a.data).attempts if row.review_record_id == held.record_id]
            [seat_row] = [row for row in attempt.triad_raw_results if row.get("slot_id") == "second"]
            # Pause holds this worker's launch; the original start remains collectable.
            assert seat_row["operation_state"] == "in_flight", seat_row
            held.may_post.set()

            def worker_left():
                with _ACTIVE_LOCK:
                    return not any(e.operation_id == choice["operation_id"] for e in _ACTIVE.values())

            until(worker_left)
            saved = delegate_custody.invocation_record(a.data, choice["invocation_id"])
            assert (saved["state"], saved["handoff"]) == ("pending", HANDOFF_UNSENT)
        finally:
            owner_pause.release_fence(a.data, TASK, reason="owner_resume")
    else:
        def stop_before_start(*_args, **_kwargs):
            raise OSError("simulation: stopped after recording the choice")

        with monkeypatch.context() as m:
            m.setattr(review_continuation, "_start_requested", stop_before_start)
            blocked = _commit_call(a, review_reference=held.reference, continue_seats=held.choice)
        assert "REVIEW_CONTINUATION_UNSENT" in blocked, blocked
        [choice] = _seat(a, held.record_id)["continuations"]
        saved = None
        assert delegate_custody.invocation_record(a.data, choice["invocation_id"]) is None

    # Actual read-only collection, NOT an exact-stage rejoin or explicit continue over different bytes.
    # No Pause remains to mask a mistaken submission. The same ToolContext has already made a choice.
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    moved = _git(a.repo, "write-tree")
    readback = _commit_call(a, review_reference=held.reference)
    assert "collected read-only" in readback and "no new reviewer was sent" in readback, readback
    assert _git(a.repo, "write-tree") == moved and len(a.engine.posts) == 1
    assert delegate_custody.invocation_record(a.data, choice["invocation_id"]) == saved
    assert _seat(a, held.record_id)["status"] == "pending"

    (a.repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    held.may_post.set()
    # Exercise both entry paths without a second choice: exact reference and a plain identical retry.
    recovered = {}
    thread = _commit(a, recovered, **({"review_reference": held.reference} if was_projected else {}))
    assert held.running.wait(HANG_GUARD_SEC), recovered
    write_owner_message(a.data, "An update while the recovered reviewer runs", TASK)
    assert _pending_commit_handback(held, thread, recovered, mail=True) == choice
    messages = drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)
    assert [entry["text"] for entry in messages] == ["An update while the recovered reviewer runs"]
    _collect_answer_without_new_commit(held, choice)


@pytest.mark.parametrize("surface", ["commit", "change"])
@pytest.mark.parametrize("second", ["plain", "read-only-mail", "read-only-pause"])
def test_plain_collection_of_entered_continuation_yields_to_two_messages(stopped_wave, monkeypatch, surface, second):
    """A lost continuation POST reply, then two waits over one accepted run; read-only does not mute the second."""
    import threading

    from ouroboros import claudexor_daemon, owner_pause, review_custody, review_pause
    from ouroboros.delegate_invocation import HANDOFF_ENTERED
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
    from ouroboros.review_operation import drain_local_review_attempts
    from ouroboros.review_wave import ReviewWave
    from ouroboros.task_results import load_task_result
    from tests.test_receptive_commit_review import TASK, _commit

    a = stopped_wave
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    a.engine.store = "store-a"
    monkeypatch.setattr(FakeGateway, "store_identity", a.engine.store, raising=False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    start, call = (_commit, _commit_call) if surface == "commit" else (_change, _call)
    first = _commit_json(call(a)) if surface == "commit" else _wave(a)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    record_id, send = _record_id(reference), a.engine.start
    rounds = list(a.reviewer.rounds)
    assert first["code_review_allowance"]["paid"] == 1

    def lose_reply(gateway, body, key):
        handle = send(gateway, body, key)
        if len(a.engine.posts) == 2:
            raise ClaudexorUnavailable("predecessor_unknown", "reply lost after admission", status_code=404)
        return handle

    monkeypatch.setattr(a.engine, "start", lose_reply)
    returned = call(a, review_reference=reference, continue_seats=_selected(offer))
    if surface == "commit":  # This handback omits the offer key when there are no stopped candidates.
        handback = _commit_json(returned)
        assert handback.get("continuable_seats", []) == [], returned
    else:
        handback = returned
        assert handback["continuable_seats"] == [], returned
    assert _record_id(handback["review_reference"]) == record_id
    decision, = _seat(a, record_id)["continuations"]
    token, op = decision["invocation_id"], decision["operation_id"]
    body, key = a.engine.posts[1]
    saved = delegate_custody.invocation_record(a.data, token)
    assert (saved["state"], saved["handoff"], key, len(a.engine.posts)) == ("pending", HANDOFF_ENTERED, token, 2)
    if surface == "change":
        assert call(a, review_reference=reference, read=True)["state"] == "pending"
        assert delegate_custody.invocation_record(a.data, token) == saved and len(a.engine.posts) == 2

    polling, release, joined = (threading.Event() for _ in range(3))
    detail, collect, lookups = a.engine.detail, ReviewWave.collect, []
    waits = [(threading.Event(), []) for _ in range(2)]

    def lookup(_gateway, request, *, idempotency_key):
        lookups.append((request, idempotency_key))
        return {"status": "found", "storeId": a.engine.store,
                "handle": {"jobId": "continued", "runId": a.engine.keys[idempotency_key], "state": "running"}}

    def held_detail(gateway, run_id):
        if run_id == "run-2" and not release.is_set():
            polling.set()
            return _terminal_detail("", state="running")
        return detail(gateway, run_id)

    def observe(wave, request, entries, deadlines, immediate, result_queue, **kwargs):
        with monkeypatch.context() as local:
            entry = next((e for e in entries.values() if e.operation_id == op), None)
            if entry is not None:
                again = entry.detached_custodian is not None
                if again:
                    joined.set()  # the second drain found the very worker the first one left
                polled, times = waits[int(again)]
                get = result_queue.get

                def read(block=True, timeout=None):
                    times.append(timeout if block else None)
                    polled.set()
                    return get(block, timeout=timeout)

                local.setattr(result_queue, "get", read)
            return collect(wave, request, entries, deadlines, immediate, result_queue, **kwargs)

    monkeypatch.setattr(FakeGateway, "operations", lambda _self: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    monkeypatch.setattr(ReviewWave, "collect", observe)
    a.engine.detail = held_detail
    head = _git(a.repo, "rev-parse", "HEAD")
    try:
        for idx, reached in enumerate((polling, joined)):
            result = {}
            polled, slices = waits[idx]
            args = {} if surface == "commit" and idx == 0 else {"review_reference": reference}
            read_only, pause = idx == 1 and second != "plain", idx == 1 and second == "read-only-pause"
            if read_only and surface == "change":
                args["read"] = True
            elif read_only:
                (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
                _git(a.repo, "add", "change.py")  # moved index reads the original reference, never the current gate
            index = _git(a.repo, "write-tree")
            thread = start(a, result, **args)
            assert reached.wait(HANG_GUARD_SEC), result
            assert polled.wait(HANG_GUARD_SEC), result
            mail = f"Owner update {idx + 1} before the same reviewer finishes"
            if pause:
                owner_pause.install_fence(a.data, TASK, request_id="pause-during-read-only-rejoin")
            else:
                write_owner_message(a.data, mail, TASK)
            thread.join(HANG_GUARD_SEC)
            assert not thread.is_alive() and not release.is_set(), "author did not leave the running reviewer"
            assert slices and all(t is not None and 0 <= t <= review_pause.DETACH_POLL_SEC for t in slices), slices
            handback = _review_json(result["result"])
            assert _record_id(handback["review_reference"]) == record_id
            assert handback["code_review_allowance"]["paid"] == 1 and a.reviewer.rounds == rounds
            if read_only and surface == "commit":
                assert "collected read-only" in result["result"] and "no new reviewer was sent" in result["result"]
            assert (_git(a.repo, "write-tree"), _git(a.repo, "rev-parse", "HEAD")) == (index, head)
            left, = a.ctx._review_detached_operations
            assert (left["operation_id"], left["reason"]) == (op, "owner_pause" if pause else review_pause.ADDRESSED_EVENT), left
            with review_custody._ACTIVE_LOCK:
                worker = review_custody._ACTIVE[left["attempt_key"]]
                assert worker.operation is None and worker.detached_custodian.owner_id == left["owner_id"]
                assert not worker.returned.is_set(), "the author is back while its reviewer still runs"
            assert left["owner_id"] not in (load_task_result(a.data, TASK).get("review_operations") or {})
            assert [row["operation_id"] for row in drain_local_review_attempts(TASK, timeout_sec=0, spare_detached=True)["spared"]] == [op]
            assert [row["text"] for row in drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)] == ([] if pause else [mail])
            assert lookups == [(body, token)] and len(a.engine.posts) == 2
    finally:
        if second == "read-only-pause":
            owner_pause.release_fence(a.data, TASK, reason="test_cleanup")
        release.set()
    finished = call(a, review_reference=reference)
    seat = _seat(a, record_id)
    assert (seat["operation_id"], seat["status"], seat["continuations"]) == (op, "responded", [decision]), finished
    answer = _commit_json(finished) if surface == "commit" else finished
    assert _record_id(answer["review_reference"]) == record_id
    assert SESSION_ANSWER in json.dumps(answer), answer
    assert answer["code_review_allowance"]["paid"] == 1 and a.reviewer.rounds == rounds
    bound = delegate_custody.invocation_record(a.data, token)
    assert (bound["run_id"], bound["daemon_store_id"]) == ("run-2", a.engine.store)
    assert lookups == [(body, token)] and len(a.engine.posts) == 2 and not a.pushes
    assert not any(g.cancels for g in FakeGateway.instances)
    until(lambda: review_pause.review_operation_state(left["owner_id"]) == "closed")


@pytest.mark.parametrize("terminal", ["succeeded", "failed"])
def test_change_read_crosses_lookup_only_settlement(stopped_wave, monkeypatch, terminal):
    """A live rejoin whose CAS read crosses local settlement keeps the key, then observes its bound run at $0."""
    import threading

    from ouroboros import claudexor_daemon, observability, owner_pause, review_custody
    from ouroboros.delegate_invocation import HANDOFF_ENTERED
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_receptive_commit_review import TASK, _parent

    a = stopped_wave
    # Use the real loose CAS for this interleaving; SQLite descriptor contention (#5400) is a separate failure.
    store_bodies = observability._store_bodies
    monkeypatch.setattr(observability, "_store_bodies", lambda root, task, bodies, **kw: store_bodies(
        root, "" if root == a.data and task == TASK else task, bodies, **kw))
    a.engine.store = "settlement-race-store"
    monkeypatch.setattr(FakeGateway, "store_identity", a.engine.store, raising=False)
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    first = _wave(a)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    record_id = _record_id(reference)
    send = a.engine.start

    def accept_without_reply(gateway, body, key):
        handle = send(gateway, body, key)
        if "continueFrom" in body:
            raise ClaudexorUnavailable("predecessor_unknown", "reply lost after admission", status_code=404)
        return handle

    monkeypatch.setattr(a.engine, "start", accept_without_reply)
    _call(a, review_reference=reference, continue_seats=_selected(offer))
    [decision] = _seat(a, record_id)["continuations"]
    token, op = decision["invocation_id"], decision["operation_id"]
    posts = list(a.engine.posts)
    original = delegate_custody.invocation_record(a.data, token)
    assert (len(posts), original["state"], original["handoff"], a.engine.keys[token]) == (2, "pending", HANDOFF_ENTERED, "run-2")

    old_blocked, old_go, cas_read, collector_go, found, finish = (threading.Event() for _ in range(6))
    lookups, observed = [], []
    register, recover, detail = delegate_custody.record_start_requested, review_custody.recover_review_producer, a.engine.detail

    def lookup(_gateway, request, *, idempotency_key):
        lookups.append((idempotency_key, request))
        if found.is_set():
            return {"status": "found", "storeId": a.engine.store,
                    "handle": {"jobId": "run-2", "runId": "run-2", "state": "running"}}
        return {"status": "not_found", "storeId": a.engine.store}

    def before_register(*args, **kwargs):
        if kwargs["invocation_id"] == token:
            old_blocked.set()
            assert old_go.wait(HOLD_SEC), "test never let the old replay reach its fence"
        return register(*args, **kwargs)

    def cross_after_read(root, request, slot, row):
        actor = recover(root, request, slot, row)
        if row.get("operation_id") == op:
            observed.append(getattr(actor, "failure_code", ""))
            cas_read.set()  # _run_custodied_review_slots has read CAS but not yet looked under _ACTIVE_LOCK
            assert collector_go.wait(HOLD_SEC), "test never released the resumed collector"
        return actor

    def hold_terminal(gateway, run_id):
        if run_id == "run-2" and not finish.is_set():
            return _terminal_detail("", state="running")
        return detail(gateway, run_id)

    monkeypatch.setattr(FakeGateway, "operations", lambda _self: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    monkeypatch.setattr(delegate_custody, "record_start_requested", before_register)
    a.engine.detail = hold_terminal
    left, resumed, crossed = {}, {}, None
    left_ready, end_author = threading.Event(), threading.Event()

    def old_author():
        with _parent(a) as parent:
            parent.tool_context = a.ctx
            left["result"] = _handle_review_change(a.ctx, review_reference=reference)
            left_ready.set()
            assert end_author.wait(HOLD_SEC), "test closed the old author frame before its launch fence was checked"

    old = _produce(a, old_author)
    try:
        assert old_blocked.wait(HANG_GUARD_SEC), left
        with review_custody._ACTIVE_LOCK:
            [entry] = [e for e in review_custody._ACTIVE.values() if e.operation_id == op]
        assert entry.operation is None and not owner_pause.episode_armed(entry.episode)
        owner_pause.install_fence(a.data, TASK, request_id="pause-before-replay-registration")
        assert left_ready.wait(HANG_GUARD_SEC) and a.ctx._review_detached_operations[0]["reason"] == "owner_pause", left
        # Deliberately release at the control store to select the interleaving; this does not simulate grant consumption.
        owner_pause.release_fence(a.data, TASK, reason="test_quick_release")
        with monkeypatch.context() as during:
            during.setattr(review_custody, "recover_review_producer", cross_after_read)
            crossed = _change(a, resumed, review_reference=reference)
            assert cas_read.wait(HANG_GUARD_SEC), resumed
            assert observed != [REVIEW_START_LOOKUP_ONLY]
            old_go.set()
            until(lambda: entry.returned.is_set() and entry.key not in review_custody._ACTIVE)
            assert (entry.actor.failure_code, entry.actor.operation_state) == (REVIEW_START_LOOKUP_ONLY, "in_flight")
            collector_go.set()
            _join(crossed)
    finally:
        old_go.set()
        collector_go.set()
        end_author.set()
        if crossed is not None:
            _join(crossed)
        _join(old)
        owner_pause.release_fence(a.data, TASK, reason="test_cleanup")
    lookup_fact = (token, original["request"])
    assert lookups == [lookup_fact] and a.engine.posts == posts
    crossed_payload = _review_json(resumed["result"])
    assert crossed_payload["state"] == "pending" and REVIEW_START_LOOKUP_ONLY in crossed_payload["collection_gap"]
    assert _seat(a, record_id)["status"] == "pending"
    missed = _call(a, review_reference=reference)
    assert missed["state"] == "pending" and lookups == [lookup_fact, lookup_fact] and a.engine.posts == posts

    found.set()
    for read in (False, True, False):  # lookup once, then both passive and explicit observation of the bound run
        pending = _call(a, review_reference=reference, read=read)
        row = next(row for row in pending["rows"] if row["seat_id"] == "second")
        assert pending["state"] == "pending" and not pending.get("collection_gap"), pending
        assert row["operation_id"] == op and row["usage_ref"]["delegated_run_id"] == "run-2", row
        assert row.get("failure_code") != REVIEW_START_LOOKUP_ONLY and row["status"] == "pending", row
    assert delegate_custody.invocation_record(a.data, token)["run_id"] == "run-2"
    if terminal == "failed":
        a.engine.fates["run-2"] = "stop"
    finish.set()
    final = _call(a, review_reference=reference, read=True)
    seat = _seat(a, record_id)
    assert final["state"] == "settled" and seat["operation_id"] == op
    if terminal == "succeeded":
        assert seat["status"] == "responded" and SESSION_ANSWER in json.dumps(final)
    else:
        assert seat["status"] == "error" and seat["failure_code"] == "review_run_failed", seat
    assert lookups == [lookup_fact] * 3 and a.engine.posts == posts and final["code_review_allowance"]["paid"] == 1


@pytest.mark.parametrize("moved_index", [False, True], ids=["exact-gate", "recorded-fan-out"])
def test_one_pause_holds_every_continued_start_of_the_wave_through_a_quick_resume(stopped_wave, monkeypatch, moved_index):
    """Two continued seats share one wave and Pause comes while both prepare their first POST. Only one drain observes
    it; the other leaves with the wave's shared detach. Each seat's own recorded start is held all the same, so a
    Resume that lands before either preparation ends sends neither, and both starts stay unsent for the same request."""
    import threading

    from ouroboros import owner_pause, review_session_custody
    from ouroboros.delegate_invocation import HANDOFF_UNSENT
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK
    from tests.test_receptive_commit_review import TASK, _commit
    from tests.test_review_continue_separate_drive import _two_session_seats

    a = stopped_wave
    _two_session_seats(a, monkeypatch)
    handback = _commit_json(_commit_call(a))
    reference, offers = handback["review_reference"], handback["continuable_seats"]
    assert sorted(offer["seat_id"] for offer in offers) == ["second", "third"] and len(a.engine.posts) == 2, offers
    if moved_index:  # same old frozen subject, but this public entry now takes review_collection.collect_wave
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
        _git(a.repo, "add", "change.py")
    head, index = _git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "ls-files", "-s")
    record_id, preparing, may_post = reference["review_record_id"], [], threading.Event()
    real_prepare = review_session_custody.prepare_continuation_send

    def prepare(invocation, root, record, run_id, **kwargs):
        if not run_id:
            preparing.append(invocation)
            assert may_post.wait(HOLD_SEC), "the test did not release preparation"
        return real_prepare(invocation, root, record, run_id, **kwargs)

    monkeypatch.setattr(review_session_custody, "prepare_continuation_send", prepare)
    outcome = {}
    thread = _commit(a, outcome, review_reference=reference,
                     continue_seats=[{key: offer[key] for key in ("seat_id", "operation_id")} for offer in offers])
    try:
        until(lambda: len(preparing) == 2)
        owner_pause.install_fence(a.data, TASK, request_id="pause-two-continued-seats")
        try:
            thread.join(HANG_GUARD_SEC)
            assert not thread.is_alive(), outcome
            [attempt] = [row for row in load_state(a.data).attempts if row.review_record_id == record_id]
            held = [row for row in attempt.triad_raw_results if row.get("slot_id") in ("second", "third")]
            assert len(held) == 2 and all(row["operation_state"] == "in_flight" for row in held), held
            assert {r["reason"] for r in a.ctx._review_detached_operations} == {"owner_pause"}
            if moved_index:
                readback = _commit_json(outcome["result"])
                assert (readback["state"], readback["record_id"]) == ("pending", record_id), readback
                assert "Review outcomes are pending" in outcome["result"] and "still running" not in outcome["result"]
            else:
                assert "review is still pending" in outcome["result"]
        finally:
            owner_pause.release_fence(a.data, TASK, reason="owner_resume")  # before either preparation ends
    finally:
        may_post.set()
    choices = {seat: _seat(a, record_id, seat)["continuations"] for seat in ("second", "third")}
    operations = {choice["operation_id"] for [choice] in choices.values()}

    def workers_left():
        with _ACTIVE_LOCK:
            return not any(entry.operation_id in operations for entry in _ACTIVE.values())

    until(workers_left)
    assert len(a.engine.posts) == 2, a.engine.posts  # neither the observing seat nor the other one sent
    assert sorted(invocation.operation_id for invocation in preparing) == sorted(operations), (
        "a typed Pause must not run the held UNSENT preparation again as a provider retry")
    assert (_git(a.repo, "rev-parse", "HEAD"), _git(a.repo, "ls-files", "-s")) == (head, index)
    for seat, [choice] in choices.items():
        saved = delegate_custody.invocation_record(a.data, choice["invocation_id"])
        assert (saved["state"], saved["handoff"]) == ("pending", HANDOFF_UNSENT), (seat, saved)


def test_a_late_replay_drain_inherits_the_waves_pause_without_owning_a_send(stopped_wave):
    """After Resume, a newly registered worker may observe an earlier start but cannot submit a POST from this wait."""
    from types import SimpleNamespace

    from ouroboros import owner_pause, review_pause
    from ouroboros.review_custody import ActiveReviewAttempt
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_wave import ReviewWave
    from tests.test_receptive_commit_review import TASK

    a = stopped_wave
    wave = ReviewWave()
    wave.register(ActiveReviewAttempt(key="earlier", operation_id="earlier"))
    observer = SimpleNamespace(wait=SimpleNamespace(tool_context=a.ctx), author_detached=False)
    owner_pause.install_fence(a.data, TASK, request_id="pause-before-replay-registered")
    try:
        assert wave.observe_detach(observer, review_pause.author_detaches)
    finally:
        owner_pause.release_fence(a.data, TASK, reason="owner_resume")
    retry = {"pending_invocation_id": "unconfirmed-start", "service_gap": "scratch_unavailable"}
    late = ActiveReviewAttempt(key="late", operation_id="late", retry_state=retry, operation=None)
    wave.register(late)  # new local worker after Resume, not proof of what that token did earlier
    assert not owner_pause.member_fence(a.ctx)
    with review_pause.slot_episode(late, a.ctx):
        with pytest.raises(owner_pause.OwnerPauseRefused):
            with owner_pause.operation_start(a.ctx):
                pytest.fail("the left worker was admitted to submit a launch after Resume")

    def pending(slot, error, operation, state):
        return ReviewActorRecord(slot.slot_id, "m", "error", error=error, operation_id=operation, operation_state=state)

    row = review_pause.detached_actor(SimpleNamespace(slot_id="second"), late, pending, usage_ctx=None,
                                      request=None, operation=None)
    assert row.operation_state == "in_flight" and row.late_result_pending
    assert row.usage["pending_invocation_id"] == retry["pending_invocation_id"]
    assert row.usage["review_source_delivery"] == {"service_gap": "scratch_unavailable"}
    assert "unsent" not in row.error and "running" not in row.error, row.error  # neither claim is witnessed


@pytest.mark.parametrize(("only_replay", "moved_index"), [
    pytest.param(False, False, id="both-running"),
    pytest.param(True, False, id="selected-returned-before-replay"),
    pytest.param(True, True, id="recorded-fan-out"),
])
def test_mail_returns_the_author_from_a_mixed_wave_whose_owed_replay_has_no_operation_of_its_own(
        stopped_wave, monkeypatch, only_replay, moved_index):
    """``second``'s chosen successor met an ambiguous 404 and stays owed; the author then continues ``third`` on the same
    staged bytes. ``second``'s permitted same-key replay runs in that wave with no operation of this author (neither
    chosen now nor proven unsent), ``third`` with its own. Mail ends the author's wait: the replay's drain leaves with the
    wave's shared detach even if ``third`` returned before the replay registered. The replay retains custody of its
    frozen reader and the same unchanged request collects both answers without another POST. A repeated explicit choice
    must leave a fresh wait even if this live replay has not returned its start handle and owns no execution operation."""
    import pathlib
    import subprocess
    import threading

    from ouroboros import claudexor_daemon, review_custody, review_operation, review_pause, review_seat_outcome
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
    from ouroboros.review_wave import producers_reading
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions
    from ouroboros.tools import review_change_custody
    from tests.test_receptive_commit_review import TASK, _commit
    from tests.test_review_continue_separate_drive import _two_session_seats

    a = stopped_wave
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    _two_session_seats(a, monkeypatch)
    handback = _commit_json(_commit_call(a))
    reference, record_id = handback["review_reference"], handback["review_reference"]["review_record_id"]
    offers = {offer["seat_id"]: {key: offer[key] for key in ("seat_id", "operation_id")}
              for offer in handback["continuable_seats"]}
    staged = subprocess.run(["git", "show", ":change.py"], cwd=a.repo, check=True, capture_output=True).stdout
    if moved_index:
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
        _git(a.repo, "add", "change.py")
    index = _git(a.repo, "ls-files", "-s")
    a.engine.refuse_next = ClaudexorUnavailable("predecessor_unknown", "no run owned by this daemon", status_code=404)
    _commit_call(a, review_reference=reference, continue_seats=[offers["second"]])
    [owed] = _seat(a, record_id)["continuations"]
    assert _seat(a, record_id)["status"] == "pending" and a.engine.posts[2][1] == owed["invocation_id"], a.engine.posts
    assert reviewer_slot_last_executions()["second"]["review_record_id"] == record_id
    release, allow_replay, chosen_returned = threading.Event(), threading.Event(), threading.Event()
    in_transport, repeat_collecting = threading.Event(), threading.Event()
    running, answered, outcome = set(), a.engine.detail, {}
    published = threading.Event()
    publish = review_seat_outcome.publish_seat_execution
    collect = review_change_custody.collect_recorded_commit_actor
    send = a.engine.start

    def collect_seat(ctx, surface, slot_id, retry_key):
        if only_replay and slot_id == "second":
            if in_transport.is_set():
                repeat_collecting.set()
            assert allow_replay.wait(HOLD_SEC), "the test did not let the owed replay register"
        actor = collect(ctx, surface, slot_id, retry_key)
        if slot_id == "third" and actor["status"] == "ok":
            chosen_returned.set()  # its drain and operation scope already returned
        return actor

    def capture_execution(request, slot, actor, ctx, **kwargs):
        publish(request, slot, actor, ctx, **kwargs)
        if actor.operation_id == owed["operation_id"] and actor.status == "ok":
            published.set()

    def start(gateway, request, key):
        handle = send(gateway, request, key)
        if only_replay and key == owed["invocation_id"]:
            in_transport.set()  # engine accepted; the host has seen neither the handle nor a verdict
            assert release.wait(HOLD_SEC), "the test did not release the late start handle"
        return handle

    def detail(gateway, run_id):
        if run_id not in ("run-1", "run-2") and not only_replay and not release.is_set():
            running.add(run_id)
            return _terminal_detail("", state="running")
        return answered(gateway, run_id)

    a.engine.detail = detail
    monkeypatch.setattr(a.engine, "start", start)
    monkeypatch.setattr(review_change_custody, "collect_recorded_commit_actor", collect_seat)
    monkeypatch.setattr(review_seat_outcome, "publish_seat_execution", capture_execution)
    thread = _commit(a, outcome, review_reference=reference, continue_seats=[offers["third"]])
    try:
        if only_replay:
            assert chosen_returned.wait(HANG_GUARD_SEC), outcome
            allow_replay.set()
            assert in_transport.wait(HANG_GUARD_SEC), outcome
        else:
            until(lambda: len(running) == 2)
        with review_custody._ACTIVE_LOCK:
            [replay] = [entry for entry in review_custody._ACTIVE.values() if entry.operation_id == owed["operation_id"]]
            assert replay.operation is None  # no dispatch authority or clocks borrowed from the selected seat
            assert not only_replay or not replay.retry_state.get("delegated_run_id")
            original_deadline = replay.logical_deadline
        mail = "Can you answer before the owed review finishes?"
        write_owner_message(a.data, mail, TASK)
        thread.join(HANG_GUARD_SEC)
        assert not thread.is_alive(), "the owed replay's drain held the author for its whole window"
        returned = _commit_json(outcome["result"])
        assert (returned["state"] == "pending" if moved_index else returned["review_outcome"]["late_result_pending"])
        assert returned["review_reference"]["review_record_id"] == record_id
        left = {row["slot_id"]: row for row in a.ctx._review_detached_operations}
        expected = {"second"} if only_replay else {"second", "third"}
        assert set(left) == expected and all(row["reason"] == review_pause.ADDRESSED_EVENT for row in left.values()), left
        owner_id = left["second"]["owner_id"]
        assert review_pause.review_operation_state(owner_id) == "running", left
        assert (owner_id, "second") in review_pause.local_panel_seats(TASK)[0]
        drain = review_operation.drain_local_review_attempts(TASK, timeout_sec=0, spare_detached=True)
        assert drain["drained"] and {row["operation_id"] for row in drain["spared"]} == {
            row["operation_id"] for row in left.values()}, drain
        checkout = a.engine.posts[2][0]["scope"]["root"]
        assert (pathlib.Path(checkout) / "change.py").read_bytes() == staged
        assert replay.operation_id in producers_reading(TASK, checkout)["producers_reading"]
        messages = drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)
        assert [entry["text"] for entry in messages] == [mail]
        if only_replay:
            count = len(a.engine.posts)
            repeated = {}
            later = _commit(a, repeated, review_reference=reference, continue_seats=[offers["second"]])
            assert repeat_collecting.wait(HANG_GUARD_SEC), repeated
            followup = "I have another question before the start reply"
            write_owner_message(a.data, followup, TASK)
            later.join(HANG_GUARD_SEC)
            assert not later.is_alive(), "the repeated choice waited for the old replay to finish"
            repeat = _commit_json(repeated["result"])
            assert (repeat["state"] == "pending" if moved_index else repeat["review_outcome"]["late_result_pending"])
            assert repeat["review_reference"]["review_record_id"] == record_id
            assert [(r["owner_id"], r["reason"], r["operation_id"]) for r in a.ctx._review_detached_operations] == [
                (owner_id, review_pause.ADDRESSED_EVENT, owed["operation_id"])], a.ctx._review_detached_operations
            assert not release.is_set() and len(a.engine.posts) == count
            assert replay.operation is None and replay.logical_deadline == original_deadline
            assert [entry["text"] for entry in drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)] == [followup]
        refused = _commit_call(a, message="Another change", review_reference=reference)
        assert "cannot change its commit message" in refused and a.ctx._last_review_slot_executions == {}, refused
    finally:
        release.set()
        allow_replay.set()
    assert published.wait(HANG_GUARD_SEC), "the owed replay never published its execution"
    until(lambda: review_pause.review_operation_state(owner_id) == "closed")
    assert a.ctx._last_review_slot_executions == {}, "the old reviewer wrote into the next call's execution rows"
    assert reviewer_slot_last_executions()["second"]["review_record_id"] == record_id
    [chosen] = _seat(a, record_id, "third")["continuations"]
    answer = _commit_call(a, review_reference=reference)
    assert SESSION_ANSWER in answer, answer
    assert sorted(key for _body, key in a.engine.posts[3:]) == sorted([owed["invocation_id"], chosen["invocation_id"]])
    assert [body for body, key in a.engine.posts[3:] if key == owed["invocation_id"]] == [a.engine.posts[2][0]]
    assert all(_seat(a, record_id, seat)["status"] == "responded" for seat in ("second", "third")), answer
    assert _git(a.repo, "ls-files", "-s") == index and not a.pushes


@pytest.mark.parametrize(("control", "boundary"), [
    pytest.param("stop-after-mail", "launch", id="stop-after-mail"),
    pytest.param("quick-resume", "launch", id="quick-resume"),
    pytest.param("quick-resume", "register", id="quick-resume-at-start-registration"),
])
def test_an_unbound_replay_cannot_create_after_stop_or_pause(stopped_wave, monkeypatch, control, boundary):
    """A replay of a continuation that entered transport is not proven unsent. Stop must fence its actual POST even
    while the original author frame lives. Pause fences the replay through Resume, but an earlier accepted start can
    still be seen under its original key after a temporary lookup miss."""
    import threading

    from ouroboros import claudexor_daemon, execution_domain, owner_pause, review_custody, review_execution, review_operation, review_pause
    from ouroboros.cancel_intents import cancel_pending, request_cancel
    from ouroboros.delegate_invocation import HANDOFF_ENTERED
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
    from ouroboros.tools import review_change_custody
    from tests.test_receptive_commit_review import TASK
    from tests.test_review_continue_separate_drive import _two_session_seats

    a = stopped_wave
    paused = control == "quick-resume"
    _two_session_seats(a, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    a.engine.store = "held-start-store"
    monkeypatch.setattr(FakeGateway, "store_identity", a.engine.store, raising=False)
    handback = _commit_json(_commit_call(a))
    reference, record_id = handback["review_reference"], handback["review_reference"]["review_record_id"]
    offers = {row["seat_id"]: {key: row[key] for key in ("seat_id", "operation_id")}
              for row in handback["continuable_seats"]}

    refusal = ClaudexorUnavailable("predecessor_unknown", "start reply not bound by this daemon", status_code=404)
    if paused:
        send = a.engine.start

        def accepted_without_reply(gateway, body, key):
            handle = send(gateway, body, key)
            if body.get("continueFrom") and len(a.engine.posts) == 3:
                raise refusal  # admission and its authenticated lookup can disagree temporarily
            return handle

        monkeypatch.setattr(a.engine, "start", accepted_without_reply)
    else:
        a.engine.refuse_next = refusal  # this time no run was created: another POST really would create one
    _commit_call(a, review_reference=reference, continue_seats=[offers["second"]])
    [owed] = _seat(a, record_id)["continuations"]
    token, op = owed["invocation_id"], owed["operation_id"]
    original = delegate_custody.invocation_record(a.data, token)
    assert (original["state"], original["handoff"], token in a.engine.keys) == ("pending", HANDOFF_ENTERED, paused)

    reached, resume_worker, handed_back, end_author, reveal = (threading.Event() for _ in range(5))
    lookups, opens, collected, outcome = [], [], [], {}
    acquire, checkpoint = execution_domain.seat_gateway, review_execution.checkpoint_pending_invocation

    collect = review_change_custody.collect_recorded_commit_actor

    def observed_collection(ctx, surface, slot, retry_key):
        actor = collect(ctx, surface, slot, retry_key)
        collected.append((slot, {key: actor.get(key) for key in ("status", "failure_code", "operation_state", "error")}))
        return actor

    monkeypatch.setattr(review_change_custody, "collect_recorded_commit_actor", observed_collection)

    def seat_gateway(record, *args, **kw):
        if paused and record and record.get("operation_id") == op:
            opens.append(op)
            if len(opens) == 1:
                raise ClaudexorUnavailable("daemon_not_answering", "temporarily unavailable", status_code=503)
        return acquire(record, *args, **kw)

    def block_this_replay(invocation_id):
        if invocation_id == token:
            reached.set()
            assert resume_worker.wait(HOLD_SEC), "the test did not release the recorded start's local launch"

    def before_post(**kwargs):
        checkpoint(**kwargs)
        block_this_replay(kwargs["invocation_id"])

    record_start = delegate_custody.record_start_requested

    def before_register(*args, **kwargs):
        block_this_replay(kwargs["invocation_id"])
        return record_start(*args, **kwargs)

    def lookup(_gateway, body, *, idempotency_key=""):
        lookups.append((idempotency_key, body))
        if reveal.is_set() and idempotency_key == token:
            run = a.engine.keys[token]
            return {"status": "found", "storeId": a.engine.store,
                    "handle": {"jobId": run, "runId": run, "state": "succeeded"}}
        return {"status": "not_found", "storeId": a.engine.store}

    monkeypatch.setattr(execution_domain, "seat_gateway", seat_gateway)
    if boundary == "launch":
        monkeypatch.setattr(review_execution, "checkpoint_pending_invocation", before_post)
    else:
        monkeypatch.setattr(delegate_custody, "record_start_requested", before_register)
    monkeypatch.setattr(FakeGateway, "operations", lambda _self: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)

    def author_call():
        with _parent(a) as parent:
            parent.tool_context = a.ctx
            outcome["result"] = a.git._commit_reviewed(a.ctx, "Change value", paths=["change.py"],
                skip_advisory_review=True, review_reference=reference, continue_seats=[offers["third"]])
            handed_back.set()
            assert end_author.wait(HOLD_SEC), "the test exited before the old author frame could close"

    thread = _produce(a, author_call)
    try:
        assert reached.wait(HANG_GUARD_SEC), outcome
        with review_custody._ACTIVE_LOCK:
            [entry] = [e for e in review_custody._ACTIVE.values() if e.operation_id == op]
            assert entry.operation is None and not owner_pause.episode_armed(entry.episode)
        # This is a mixed wave with an authorized choice, not just the unowned replay. Receipt of
        # third's POST is earlier than settlement of its drain. Finish that unrelated setup before
        # testing either control at second's fixed boundary; surface a refused setup as such.
        [third] = _seat(a, record_id, "third")["continuations"]
        third_key = third["invocation_id"]
        until(lambda: any(slot == "third" for slot, _ in collected) or handed_back.is_set())
        third_result = next((actor for slot, actor in collected if slot == "third"), {})
        assert third_key in a.engine.keys and third_result.get("status") == "ok", (outcome, third_result, opens)
        if paused:
            # The chosen fresh third seat checks its own key before sending.
            assert opens == [op, op] and sorted(key for key, _ in lookups) == sorted([token, third_key]), (opens, lookups)
            assert dict(lookups)[token] == original["request"]
            owner_pause.install_fence(a.data, TASK, request_id=control)
        else:
            write_owner_message(a.data, "Leave this wait; I want to stop the work", TASK)
        assert handed_back.wait(HANG_GUARD_SEC) and thread.is_alive(), outcome
        detached = {r["operation_id"]: r["reason"] for r in a.ctx._review_detached_operations}
        assert detached[op] == ("owner_pause" if paused else review_pause.ADDRESSED_EVENT)
        if paused:
            owner_pause.release_fence(a.data, TASK, reason="owner_resume")
            assert not owner_pause.member_fence(a.ctx)
        else:
            request_cancel(a.data, TASK, reason="Stop before the replay POST", source="owner",
                           requested_by="owner", requested_stop_policy="immediate")
            assert cancel_pending(a.data, TASK, strict=True)
        resume_worker.set()
        until(lambda: entry.key not in review_custody._ACTIVE)
        assert [key for _body, key in a.engine.posts].count(token) == 1, a.engine.posts
        retained = delegate_custody.invocation_record(a.data, token)
        for key in ("state", "handoff", "request", "generation_end_at", "requested_at", "daemon_store_id", "task_id"):
            assert retained.get(key) == original.get(key), (key, retained)
        if not paused:
            assert token not in a.engine.keys and entry.actor.failure_code == "review_replay_author_fenced"
            return
        assert (entry.actor.operation_state, entry.actor.failure_code, entry.retry_state["pending_invocation_id"]) == (
            "in_flight", REVIEW_START_LOOKUP_ONLY, token)
    finally:
        if paused:
            owner_pause.release_fence(a.data, TASK, reason="test_cleanup")
        resume_worker.set()
        end_author.set()
        _join(thread)

    posts = list(a.engine.posts)
    assert [key for _, key in posts[2:]] == [token, third_key], posts
    lookups.clear()
    [attempt] = [row for row in load_state(a.data).attempts if row.review_record_id == record_id]
    [row] = [row for row in attempt.triad_raw_results if row.get("operation_id") == op]
    passive = review_operation.collect_recorded_review_actor(
        a.data, task_id=TASK, surface="multi_model_review", row=row, retry_key=attempt.review_retry_key,
        root_task_id=attempt.root_task_id, review_contract=attempt.review_contract_fingerprint, attempt=attempt)
    assert (passive["failure_code"], passive["usage"]["custody_state"]) == (REVIEW_START_LOOKUP_ONLY, review_operation.START_UNBOUND)
    assert passive["usage"]["pending_invocation_id"] == token and not lookups and a.engine.posts == posts
    collected.clear()
    missed = _commit_call(a, review_reference=reference)
    lookup = (token, original["request"])
    assert lookups == [lookup] and a.engine.posts == posts, (missed, opens, collected)
    assert _commit_json(missed)["review_outcome"]["late_result_pending"], missed
    assert _seat(a, record_id)["status"] == "pending"
    reveal.set()
    answer = _commit_call(a, review_reference=reference)
    assert SESSION_ANSWER in answer and a.engine.posts == posts and lookups == [lookup, lookup]
    seat, bound = _seat(a, record_id), delegate_custody.invocation_record(a.data, token)
    assert (seat["status"], seat["operation_id"], seat["continuations"]) == ("responded", op, [owed])
    assert (bound["state"], bound["run_id"], bound.get("generation_end_at"), bound["daemon_store_id"]) == (
        "started", a.engine.keys[token], original.get("generation_end_at"), a.engine.store)


@pytest.mark.parametrize("stopped_wave", ["adviser"], indirect=True)
def test_leaving_a_continued_adviser_wait_still_notifies_without_reopening_quorum(stopped_wave, monkeypatch):
    import threading

    from ouroboros import claudexor_daemon, review_pause
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
    from ouroboros.reviewer_slot_config import reviewer_slot_last_executions
    from tests.test_receptive_commit_review import TASK, _commit, _notices

    a = stopped_wave
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: FakeGateway())
    handback = _commit_json(_commit_call(a, reviewers=["first", "second"], reason="An additional reader"))
    reference, [offer] = handback["review_reference"], handback["continuable_seats"]
    record_id = reference["review_record_id"]
    ledger = ledger_root(a.ctx)
    original = load_record(ledger, record_id)

    def counted(record):
        verdict = record["verdict"]
        return (verdict["aggregate"], verdict["quorum"], verdict["per_question"],
                [(row["seat_id"], row["additional"]) for row in record["rows"]])

    counted_before = counted(original)
    aggregate, quorum, _, roster = counted_before
    assert original["state"] == "settled" and aggregate == "PASS", original
    assert (quorum["assigned"], quorum["responded"]) == (1, 1) and roster == [("first", False), ("second", True)]
    running, release, answer, outcome = threading.Event(), threading.Event(), a.engine.detail, {}

    def detail(gateway, run_id):
        if run_id != "run-2":
            return answer(gateway, run_id)
        if not release.is_set():
            running.set()
            return _terminal_detail("", state="running")
        terminal = answer(gateway, run_id)
        # A late dissenting adviser must be heard without changing the counted PASS.
        terminal["primaryOutput"]["text"] = json.dumps(json.loads(terminal["primaryOutput"]["text"]) | {
            "change_clean": False, "change": [{"item": "code_quality", "verdict": "FAIL", "severity": "critical",
                                               "reason": SESSION_ANSWER}]})
        return terminal

    a.engine.detail = detail
    thread = _commit(a, outcome, review_reference=reference,
                     continue_seats=[{key: offer[key] for key in ("seat_id", "operation_id")}])
    try:
        assert running.wait(HANG_GUARD_SEC), outcome
        mail = "Please answer before the adviser finishes"
        write_owner_message(a.data, mail, TASK)
        thread.join(HANG_GUARD_SEC)
        assert not thread.is_alive(), "the last adviser held the author's wait"
        returned = _commit_json(outcome["result"])["review_outcome"]
        assert (returned["status"], returned["phase"], returned["late_result_pending"]) == ("reviewed", "review_only", True)
        waiting = load_record(ledger, record_id)
        # Explicit continuation reopens physical custody; the counted panel already answered.
        assert waiting["state"] == "pending" and counted(waiting) == counted_before, waiting
        _, adviser = waiting["rows"]
        [choice] = adviser["continuations"]
        assert (adviser["status"], adviser["operation_id"]) == ("pending", choice["operation_id"])
        assert [(row["operation_id"], row["reason"]) for row in a.ctx._review_detached_operations] == [
            (choice["operation_id"], review_pause.ADDRESSED_EVENT)]
        assert [entry["text"] for entry in drain_owner_entries(a.data, TASK, a.ctx._loop_mailbox_seen_ids, 1)] == [mail]
        wait = a.ctx._left_review_wait
        assert wait["record_id"] == record_id and not wait["done"] and not _notices(a)
    finally:
        release.set()
    [notice] = until(lambda: _notices(a))
    feedback = notice["review_feedback"]
    assert notice["msg_id"] == wait["msg_id"] and feedback["review_reference"] == wait["review_reference"]
    assert (feedback["settled"], feedback["record_id"], feedback["attempt"]) == (True, record_id, reference["attempt"])
    settled = load_record(ledger, record_id)
    assert settled["state"] == "settled" and counted(settled) == counted_before, settled
    assert settled["verdict"]["per_row"] == {"first": "PASS", "second": "FAIL"}
    assert settled["revision"] >= feedback["revision"] > waiting["revision"]
    assert reviewer_slot_last_executions()["second"]["review_record_id"] == record_id  # before explicit collection

    collected = _commit_call(a, review_reference=reference)
    assert SESSION_ANSWER in collected, collected
    readback = json.JSONDecoder().raw_decode(collected, collected.index("\n{") + 1)[0]["review_reference"]
    identity = {key: value for key, value in reference.items() if key != "shown_outcomes"}
    assert {key: readback[key] for key in identity} == identity, readback
    adviser = _seat(a, record_id)
    assert (adviser["status"], adviser["operation_id"], adviser["continuations"]) == (
        "responded", choice["operation_id"], [choice])
    (_first, _), (successor, invocation_id) = a.engine.posts
    assert (successor["continueFrom"], invocation_id) == (offer["run_id"], choice["invocation_id"])
    assert a.reviewer.rounds == ["m1"] and _notices(a) == [notice] and not a.pushes


@pytest.mark.parametrize(("folder", "gap"), [("repo.noindex", ""), ("repo", ""), ("another", "outside"), (None, "unknown")])
def test_commit_rejoin_requires_the_exact_recorded_open_reader(tmp_path, monkeypatch, folder, gap):
    from types import SimpleNamespace

    from ouroboros import review_pause
    from ouroboros.tools import review_change_custody, review_subject

    checkout = tmp_path / "round" / "repo.noindex"
    opened = {"slot_id": "legacy", "operation_id": "open", "operation_state": "in_flight"}
    closed = {"slot_id": "api", "operation_id": "closed", "operation_state": "settled"}
    ctx = SimpleNamespace(_pending_review_attempt=SimpleNamespace(review_record_id="record", triad_raw_results=[closed],
                                                                 scope_raw_result=opened))  # legacy single-scope shape
    seen, restored = [], {"selection": "recorded"}

    def recorded(_ctx, surface, row):
        seen.append((surface, row["operation_id"]))
        if folder is None or row["operation_id"] == "closed":
            raise OSError("source unreadable")
        return (SimpleNamespace(session_root=str(checkout.with_name(folder)), task_id="task", retry_key="key"),
                SimpleNamespace(retrieves=True))

    monkeypatch.setattr(review_subject, "round_checkout_repo", lambda *_args: checkout)
    monkeypatch.setattr(review_change_custody, "recorded_commit_assignment", recorded)
    monkeypatch.setattr(review_pause, "rejoin_binding", lambda _ctx, record, _binding: restored if record == "record" else None)
    binding, reason = review_pause.recorded_rejoin_binding(ctx, {})
    assert seen == [("scope_review", "open")], seen
    if gap:
        assert binding is None and gap in reason
    else:
        assert binding is restored and not reason


def _live_stop(a, monkeypatch, *, commit=False):
    from ouroboros.tools import review_subject

    def unavailable(*_args, **_kwargs):
        raise review_subject.StagedDiffUnavailable("checkout could not be created")

    with monkeypatch.context() as m:
        m.setattr(review_subject, "_materialize_checkout", unavailable)
        stopped = _commit_json(_commit_call(a)) if commit else _wave(a)
    live = a.engine.posts[0][0]["scope"]["root"]
    assert "review_checkouts" not in live, live
    return stopped, live


@pytest.mark.parametrize("surface", ["commit", "change-reference", "change-round"])
def test_a_rejoin_whose_recorded_reader_read_live_files_keeps_the_synchronous_wait(stopped_wave, monkeypatch, surface):
    """The first wave could not freeze its subject, so its stopped seat read the live repository, and its continuation
    keeps that reader. Mail never returns the author while it runs, even when an identical reissue can prepare a
    separate checkout this time. The answer arrives in the same call."""
    import threading

    from ouroboros import review_custody
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.tools import review_subject
    from tests.test_receptive_commit_review import TASK, _commit

    a, commit = stopped_wave, surface == "commit"
    handback, live = _live_stop(a, monkeypatch, commit=commit)
    reference, [offer] = handback["review_reference"], handback["continuable_seats"]
    options = {"review_reference": reference, "continue_seats": _selected(offer)}
    if surface == "change-round":
        with monkeypatch.context() as m:
            m.setattr(review_continuation, "_start_requested", _interrupt_before_start)
            assert _call(a, **options)["status"] == "decided_unsent"
        options = INDEX_REVIEW
    retry_key = load_state(a.data).attempts[-1].review_retry_key
    checkout = review_subject.round_checkout_repo(a.ctx, retry_key, TASK)  # where a restore would put it
    mailed, looked, release, seen, outcome = threading.Event(), threading.Event(), threading.Event(), [], {}
    mail_returns = []
    answered, real_detaches = a.engine.detail, review_custody.author_detaches

    def detail(gateway, run_id):
        if run_id == "run-2" and not release.is_set():
            seen.append(checkout.exists())
            return _terminal_detail("", state="running")
        return answered(gateway, run_id)

    def detaches(operation, entries):  # a drain slice that began after the mail has read the author's wait
        after = mailed.is_set()
        left = real_detaches(operation, entries)
        if after:
            mail_returns.append(left)
            looked.set()
        return left

    a.engine.detail = detail
    monkeypatch.setattr(review_custody, "author_detaches", detaches)
    thread = (_commit if commit else _change)(a, outcome, **options)
    try:
        until(lambda: seen)
        write_owner_message(a.data, "Status?", TASK)
        mailed.set()
        assert looked.wait(HANG_GUARD_SEC), "no drain slice read the author's wait after the mail"
        assert not any(mail_returns) and thread.is_alive(), "mail returned the author from a reader of live files"
    finally:
        release.set()
    _join(thread)
    result = _commit_json(outcome["result"])["review_outcome"] if commit else _review_json(outcome["result"])
    assert (not result["late_result_pending"] if commit else result["state"] == "settled"), result
    assert any(r.startswith("receptive_wait_unavailable:") for r in result["degraded_reasons"]), result
    assert _seat(a, _record_id(reference))["status"] == "responded", outcome["result"]
    assert len(a.engine.posts) == 2 and a.engine.posts[1][0]["scope"]["root"] == live, a.engine.posts[1][0]["scope"]
    if surface != "change-round":
        assert seen and not any(seen), "a reference collection made a second checkout"


@pytest.mark.parametrize("surface", ["commit", "change"])
def test_live_reader_refuses_drift_before_deciding_a_successor(stopped_wave, monkeypatch, surface):
    a, commit = stopped_wave, surface == "commit"
    first, _ = _live_stop(a, monkeypatch, commit=commit)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    rid = _record_id(reference)
    before = _seat(a, rid)
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    if commit:  # changes the staged tree and selects read_only_collection; change alone edits working bytes only
        _git(a.repo, "add", "change.py")
    if commit:
        refused = _review_json(_commit_call(a, review_reference=reference, continue_seats=_selected(offer)))
        observed = _commit_json(_commit_call(a, review_reference=reference))
    else:
        refused = _call(a, review_reference=reference, continue_seats=_selected(offer))
        observed = _call(a, review_reference=reference, read=True)
    assert (refused["status"], refused["reason"], refused["continuable_seats"]) == ("refused", "subject_unavailable", [])
    assert _record_id(observed["review_reference"]) == rid
    assert _seat(a, rid) == before and len(a.engine.posts) == 1, refused


@pytest.mark.parametrize("stage", ["choice-only", "start-carried"])
def test_live_reader_drift_does_not_send_a_saved_unsent_choice(stopped_wave, monkeypatch, stage):
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    first, _ = _live_stop(a, monkeypatch)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    root, attempt, record = resolve_reference(a.ctx, reference)
    rid = reference["record_id"]
    if stage == "choice-only":
        with monkeypatch.context() as m:
            m.setattr(review_continuation, "_start_requested", _interrupt_before_start)
            assert _call(a, review_reference=reference, continue_seats=_selected(offer))["status"] == "decided_unsent"
    else:  # project the actual START but simulate an interruption before entering the transport
        continue_or_repair(a.ctx, root, attempt, record, _selected(offer))
    [decision] = _seat(a, rid)["continuations"]
    token = decision["invocation_id"]
    start = delegate_custody.invocation_record(a.data, token)
    if stage == "start-carried":
        assert (start["state"], start["handoff"]) == ("pending", "unsent")
    reviewed = (a.repo / "change.py").read_bytes()
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _git(a.repo, "add", "change.py")
    returned = _call(a, review_reference=reference)
    if stage == "choice-only":
        assert (returned["status"], returned["reason"]) == ("decided_unsent", "subject_unavailable"), returned
        assert delegate_custody.invocation_record(a.data, token) is None
    else:
        assert returned["state"] == "pending" and "subject_unavailable" in json.dumps(returned), returned
        held = delegate_custody.invocation_record(a.data, token)
        assert (held["state"], held["handoff"], held["request"]) == ("pending", "unsent", start["request"])
    assert _seat(a, rid)["continuations"] == [decision] and len(a.engine.posts) == 1, returned
    if stage == "start-carried":  # the reviewed bytes back: the same held START goes once, nothing is re-decided
        (a.repo / "change.py").write_bytes(reviewed)
        _git(a.repo, "add", "change.py")
        recovered = _call(a, review_reference=reference)
        assert recovered["state"] == "settled" and "collection_gap" not in recovered, recovered
        assert a.engine.posts[1:] == [(start["request"], token)] and _seat(a, rid)["status"] == "responded"


def test_live_reader_drift_does_not_block_lookup_of_its_already_accepted_run(stopped_wave, monkeypatch):
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    a.engine.store = "store-a"
    monkeypatch.setattr(FakeGateway, "store_identity", "store-a", raising=False)
    first, _ = _live_stop(a, monkeypatch)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, _selected(offer))
    [decision] = _seat(a, reference["record_id"])["continuations"]
    token = decision["invocation_id"]
    body = delegate_custody.invocation_record(a.data, token)["request"]
    assert delegate_custody.emit(a.data, delegate_custody.START_HANDOFF, {"invocation_id": token, "task_id": a.ctx.task_id})
    run = FakeGateway().start_run(body, idempotency_key=token)["runId"]  # accepted; the host lost the reply
    (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    monkeypatch.setattr(FakeGateway, "operations", lambda _self: [{"method": "POST", "path": "/v2/runs/lookup"}],
                        raising=False)
    def lookup(_gateway, request, *, idempotency_key):
        assert (request, idempotency_key) == (body, token)
        return {"status": "found", "storeId": "store-a", "handle": {"jobId": "job-continued", "runId": run, "state": "succeeded"}}

    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    result = _call(a, review_reference=reference)
    assert result["state"] == "settled" and _seat(a, reference["record_id"])["status"] == "responded", result
    assert len(a.engine.posts) == 2 and delegate_custody.invocation_record(a.data, token)["run_id"] == run


# --- a full seat on its review checkout: the trust its scope may have been denied since (claudexor#772) --------------

def _lookup_answers(monkeypatch, answer, lookups):
    monkeypatch.setattr(FakeGateway, "operations", lambda _self: [{"method": "POST", "path": "/v2/runs/lookup"}],
                        raising=False)

    def lookup(_gateway, request, *, idempotency_key):
        lookups.append((idempotency_key, request))
        return answer

    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)


@pytest.mark.parametrize("stopped_wave", ["full"], indirect=True)
def test_a_full_successor_denied_before_its_first_post_is_held_and_sent_once_when_allowed(stopped_wave):
    """The checkout is a folder this installation made, so its trust is only read: when the seat began and before the
    successor's first POST. A denial written since sends nothing and keeps that START unsent and resumable under its
    key, read once per call (the wave's second attempt would meet the same denial); allowed again, a collection sends
    the same START once."""
    a = stopped_wave
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    [offer] = first["continuable_seats"]
    checkout = a.engine.posts[0][0]["scope"]["root"]
    assert a.engine.posts[0][0]["access"] == "full" and a.engine.trust == [(checkout, True)]  # read, never granted
    a.engine.denied = True
    held = _call(a, review_reference=reference, continue_seats=_selected(offer))
    [decision] = _seat(a, record_id)["continuations"]
    token = decision["invocation_id"]
    start = delegate_custody.invocation_record(a.data, token)
    assert held["state"] == "pending" and "trust_full_access_required" in json.dumps(held), held
    assert held["cost"] == {"usd": 0.0, "unknown": False}, "a refused send hands nothing off and prices nothing"
    assert (start["state"], start["handoff"]) == ("pending", "unsent") and len(a.engine.posts) == 1
    assert a.engine.trust == [(checkout, True)] * 2  # read again before the POST, and only once
    seat = _seat(a, record_id)
    assert (seat["operation_id"], seat["status"], seat["operation_state"]) == (
        decision["operation_id"], "pending", "in_flight")
    a.engine.denied = False
    sent = _call(a, review_reference=reference)
    assert sent["state"] == "settled" and _seat(a, record_id)["status"] == "responded", sent
    assert a.engine.posts[1:] == [(start["request"], token)] and a.engine.trust == [(checkout, True)] * 3
    assert _seat(a, record_id)["continuations"] == [decision]  # one decision, one run


@pytest.mark.parametrize("stopped_wave", ["full"], indirect=True)
def test_a_full_successor_replayed_after_a_lookup_miss_reads_a_new_denial_and_is_only_looked_up(
        stopped_wave, monkeypatch):
    """An entered successor's POST answered 404 (#3138); the author's repeated choice may replay it under its key once
    the engine's lookup misses. A denial written since refuses that replay before any POST, and its earlier handoff is
    never called unsent: the START stays pending and entered, and is from then on only looked up."""
    from ouroboros.delegate_invocation import HANDOFF_ENTERED
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY

    a = stopped_wave
    a.engine.store = "store-a"
    monkeypatch.setattr(FakeGateway, "store_identity", "store-a", raising=False)
    first = _wave(a)
    reference, record_id = first["review_reference"], first["record_id"]
    [offer] = first["continuable_seats"]
    checkout = a.engine.posts[0][0]["scope"]["root"]
    a.engine.refuse_next = ClaudexorUnavailable("predecessor_unknown", "no run owned by this daemon", status_code=404)
    refused = _call(a, review_reference=reference, continue_seats=_selected(offer))
    [decision] = _seat(a, record_id)["continuations"]
    token = decision["invocation_id"]
    entered = delegate_custody.invocation_record(a.data, token)
    assert (entered["state"], entered["handoff"]) == ("pending", HANDOFF_ENTERED) and len(a.engine.posts) == 2, refused
    lookups, reads = [], len(a.engine.trust)
    _lookup_answers(monkeypatch, {"status": "not_found", "storeId": "store-a"}, lookups)
    a.engine.denied = True
    replay = _call(a, review_reference=reference, continue_seats=_selected(offer))
    assert len(a.engine.posts) == 2 and lookups and {key for key, _body in lookups} == {token}, replay
    assert all(body == entered["request"] for _key, body in lookups)
    assert len(a.engine.trust) > reads and set(a.engine.trust) == {(checkout, True)}  # read before the replay's POST
    after = delegate_custody.invocation_record(a.data, token)
    assert (after["state"], after["handoff"], after["request"]) == ("pending", HANDOFF_ENTERED, entered["request"])
    assert REVIEW_START_LOOKUP_ONLY in json.dumps(replay) and replay["cost"] == {"usd": 0.0, "unknown": False}, replay
    seat = _seat(a, record_id)
    assert (seat["operation_id"], seat["status"], seat["operation_state"]) == (
        decision["operation_id"], "pending", "in_flight")


@pytest.mark.parametrize("stopped_wave", ["full"], indirect=True)
def test_a_full_successor_the_engine_already_accepted_is_collected_without_another_trust_read(stopped_wave, monkeypatch):
    """Accepted work is only observed: a denial written since does not stop collecting the run the engine accepted
    under the successor's key, and nothing reads its scope's trust for it."""
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference

    a = stopped_wave
    a.engine.store = "store-a"
    monkeypatch.setattr(FakeGateway, "store_identity", "store-a", raising=False)
    first = _wave(a)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    checkout = a.engine.posts[0][0]["scope"]["root"]
    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, _selected(offer))
    [decision] = _seat(a, reference["record_id"])["continuations"]
    token = decision["invocation_id"]
    body = delegate_custody.invocation_record(a.data, token)["request"]
    assert delegate_custody.emit(a.data, delegate_custody.START_HANDOFF, {"invocation_id": token, "task_id": a.ctx.task_id})
    run = FakeGateway().start_run(body, idempotency_key=token)["runId"]  # accepted; the host lost the reply
    lookups = []
    _lookup_answers(monkeypatch, {"status": "found", "storeId": "store-a", "handle": {
        "jobId": "job-continued", "runId": run, "state": "succeeded"}}, lookups)
    a.engine.denied = True
    result = _call(a, review_reference=reference)
    assert result["state"] == "settled" and _seat(a, reference["record_id"])["status"] == "responded", result
    assert len(a.engine.posts) == 2 and delegate_custody.invocation_record(a.data, token)["run_id"] == run
    assert lookups and a.engine.trust == [(checkout, True)]  # read once, when the seat began


@pytest.mark.parametrize(("store", "replay"), [
    pytest.param("live-reader-store", "moved", id="named-store-moved"),
    pytest.param("live-reader-store", "unchanged", id="named-store-unchanged"),
    pytest.param("live-reader-store", "already-accepted", id="already-accepted"),
    pytest.param("", "moved", id="identity-less-moved"),
    pytest.param("", "unchanged", id="identity-less-unchanged"),
    pytest.param("", "missing-record", id="identity-less-missing-git-record"),
    pytest.param("", "stop", id="identity-less-stop-during-git"),
    pytest.param("", "stop-contention", id="identity-less-stop-under-launch-contention"),
    pytest.param("", "stop-second-git", id="identity-less-stop-during-second-git"),
    pytest.param("", "pause", id="identity-less-pause-during-git"),
    pytest.param("", "resumed", id="identity-less-pause-and-resume-during-git"),
])
def test_mixed_wave_checks_the_original_live_start_as_well_as_the_selected_successor(stopped_wave, monkeypatch, store,
                                                                                     replay):
    """The original live start lost its reply; the other seat's chosen successor is saved unsent. A named store's miss
    proves no admission, so that start is never re-sent there and only its accepted run is bound. An engine naming no
    store keeps the legacy same-key replay, which meets the live reader's check as the successor does: unchanged staged
    bytes send both, moved or unproved ones neither. A control received before the Git proof returns still fences
    A's replay, even for a synchronous live reader that could miss a quick Pause/Resume in its drain. A Stop stays that
    refusal when the launch admission is busy or when it arrives during the reread inside the send."""
    from threading import Lock, get_ident

    from ouroboros import owner_pause, review_custody, review_operation, review_substrate
    from ouroboros.cancel_intents import cancel_pending, request_cancel
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference
    from ouroboros.tools import review_subject
    from tests.test_receptive_commit_review import TASK
    from tests.test_review_continue_separate_drive import _two_session_seats

    a = stopped_wave
    _two_session_seats(a, monkeypatch)
    if store:  # without one: no store identity and no lookup, the legacy single-store engine
        a.engine.store = store
        monkeypatch.setattr(FakeGateway, "store_identity", store, raising=False)
        monkeypatch.setattr(FakeGateway, "operations", lambda _self: [{"method": "POST", "path": "/v2/runs/lookup"}],
                            raising=False)
    send, lock, lost, lookups = a.engine.start, Lock(), [], []

    def start(gateway, body, key):
        with lock:
            if lost:
                return send(gateway, body, key)
            lost.append(key)
            if replay == "already-accepted":
                run = send(gateway, body, key)["runId"]
                a.engine.fates[run] = "answer"
            else:
                a.engine.posts.append((dict(body), key))
            raise ClaudexorUnavailable("predecessor_unknown", "the first start reply was ambiguous", status_code=404)

    def lookup(_gateway, body, *, idempotency_key):
        lookups.append((body, idempotency_key))
        if exposed and (found := a.engine.keys.get(idempotency_key)):
            return {"status": "found", "storeId": a.engine.store,
                    "handle": {"jobId": found, "runId": found, "state": "succeeded"}}
        return {"status": "not_found", "storeId": a.engine.store}

    exposed = False
    monkeypatch.setattr(a.engine, "start", start)
    monkeypatch.setattr(FakeGateway, "lookup_run", lookup, raising=False)
    first, live = _live_stop(a, monkeypatch)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    rid, [key] = reference["record_id"], lost
    original = delegate_custody.invocation_record(a.data, key)
    assert original["state"] == "pending" and original["request"]["scope"]["root"] == live
    assert len(a.engine.posts) == 2 and (key in a.engine.keys) is (replay == "already-accepted")
    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, _selected(offer))  # saved START, no POST for B yet
    [decision] = _seat(a, rid, offer["seat_id"])["continuations"]
    successor = delegate_custody.invocation_record(a.data, decision["invocation_id"])
    assert successor["handoff"] == "unsent"
    if replay in {"moved", "already-accepted"}:
        (a.repo / "change.py").write_text("value = 3\n", encoding="utf-8")
        _git(a.repo, "add", "change.py")
    if replay == "missing-record":
        monkeypatch.setattr(review_substrate.ReviewCoordinator, "_rejoined_record_id", lambda *_args: "")
    blocked, prove = [], review_subject.require_live_index_reader
    stops, proofs, stopped_on = {"stop", "stop-contention", "stop-second-git"}, [], []

    def control_during_proof(subject, body):
        prove(subject, body)
        if body != original["request"]:
            return
        proofs.append(True)
        if len(proofs) != (2 if replay == "stop-second-git" else 1):
            return  # inject once, while still running every real Git proof
        with review_custody._ACTIVE_LOCK:
            [entry] = [e for e in review_custody._ACTIVE.values() if e.operation_id == original["operation_id"]]
        blocked.append(entry)
        if replay in stops:
            request_cancel(a.data, TASK, reason="Stop while the live reader checks Git", source="owner",
                           requested_by="owner", requested_stop_policy="immediate")
            assert cancel_pending(a.data, TASK, strict=True)
            stopped_on.append(get_ident())
        else:
            owner_pause.install_fence(a.data, TASK, request_id="pause-while-checking-git")
            if replay == "resumed":
                owner_pause.release_fence(a.data, TASK, reason="owner_resume")
                assert not owner_pause.fence_closed(owner_pause.read_fence(a.data, TASK))

    controlled = replay in stops | {"pause", "resumed"}
    if controlled:
        monkeypatch.setattr(review_subject, "require_live_index_reader", control_during_proof)
    if replay == "stop-contention":  # this replay's launch admission is busy once: its wait is what reads the Stop
        # The other seat can already own the lock, so inject at acquisition, before validation.
        acquire, busy = owner_pause.launch_lock, []

        def busy_once(root_drive, root_task_id, *, wait=True):
            if not wait and not busy and stopped_on == [get_ident()]:
                busy.append(True)
                raise owner_pause.LaunchBusy("contention")
            return acquire(root_drive, root_task_id, wait=wait)

        monkeypatch.setattr(owner_pause, "launch_lock", busy_once)
        monkeypatch.setattr(review_operation, "_CONTROL_RECHECK_SEC", 0)
    exposed = True
    lookups.clear()
    try:
        final = _call(a, review_reference=reference)
        if controlled:
            [entry] = blocked  # the real reread passed, and only this replay was delayed
            until(entry.event.is_set)
            assert [posted for _, posted in a.engine.posts].count(key) == 1, a.engine.posts
            if replay == "stop-contention":
                assert busy == [True]
            code = "review_replay_author_fenced" if replay in stops else REVIEW_START_LOOKUP_ONLY
            assert entry.actor.failure_code == code and entry.retry_state["pending_invocation_id"] == key
            assert delegate_custody.invocation_record(a.data, key)["state"] == "pending"
            assert delegate_custody.invocation_record(a.data, key)["request"] == original["request"]
            if replay in stops:  # a later collection may not replay it either
                monkeypatch.setattr(review_subject, "require_live_index_reader", prove)
                again = {}
                _join(_change(a, again, review_reference=reference))
                assert [posted for _, posted in a.engine.posts].count(key) == 1, a.engine.posts
                assert "result" in again
            return
    finally:
        if replay == "pause":
            owner_pause.release_fence(a.data, TASK, reason="test_cleanup")
    gap, a_seat, b_seat = final.get("collection_gap", ""), original["slot_id"], offer["seat_id"]
    a_row = {row["seat_id"]: row for row in load_record(ledger_root(a.ctx), rid)["rows"]}[a_seat]
    assert ((original["request"], key) in lookups) if store else not lookups, lookups  # this engine declares none
    if replay == "unchanged":
        sent = {decision["invocation_id"]: successor["request"], **({} if store else {key: original["request"]})}
        assert len(a.engine.posts) == 2 + len(sent) and {k: b for b, k in a.engine.posts[2:]} == sent, a.engine.posts
    else:
        assert len(a.engine.posts) == 2 and final["state"] == "pending", final
        assert f"{b_seat} (review_subject_unavailable)" in gap, gap
        assert delegate_custody.invocation_record(a.data, decision["invocation_id"])["handoff"] == "unsent"
    if replay == "already-accepted":
        assert a_row["status"] == "responded", a_row
        assert delegate_custody.invocation_record(a.data, key)["run_id"] == a.engine.keys[key]
        return
    if store:  # the store's miss proves no admission: the start is never re-sent there and stays unknown
        assert a_row["failure_code"] == "invocation_store_unproven" and key not in a.engine.keys, a_row
    elif replay in {"moved", "missing-record"}:
        assert f"{a_seat} ({REVIEW_START_LOOKUP_ONLY})" in gap, gap
    else:
        assert final["state"] == "settled" and not gap, final
        return
    assert delegate_custody.invocation_record(a.data, key)["state"] == "pending"


@pytest.mark.parametrize("boundary", ["before-handoff", "after-handoff"])
def test_a_stop_of_the_deciding_author_before_a_successors_first_post_never_sends_it(stopped_wave, monkeypatch,
                                                                                     boundary):
    """Stopped before the local handoff, the chosen successor stays unsent. Stopped after that mark and before its
    POST, nothing is POSTed either and the recorded handoff is kept."""
    from ouroboros import review_custody, review_session_custody
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.review_operation import current_review_operation
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference
    from tests.test_receptive_commit_review import TASK

    a = stopped_wave
    first = _wave(a)
    reference, [offer] = first["review_reference"], first["continuable_seats"]
    root, attempt, record = resolve_reference(a.ctx, reference)
    continue_or_repair(a.ctx, root, attempt, record, _selected(offer))  # saved START, not sent
    [decision] = _seat(a, reference["record_id"])["continuations"]
    token = decision["invocation_id"]
    start = delegate_custody.invocation_record(a.data, token)
    assert start["handoff"] == "unsent" and len(a.engine.posts) == 1
    seen = []

    def stop():
        author = getattr(current_review_operation(), "continuation_author", None)
        with review_custody._ACTIVE_LOCK:
            entries = [e for e in review_custody._ACTIVE.values() if e.operation_id == start["operation_id"]]
        seen.append((getattr(author, "task_id", None),
                     delegate_custody.invocation_record(a.data, token)["handoff"], entries))
        request_cancel(a.data, TASK, reason="owner Stop", source="owner", requested_by="owner",
                       requested_stop_policy="immediate")

    if boundary == "before-handoff":
        check = review_session_custody._check_review_send

        def check_then_stop(*args, **kwargs):
            check(*args, **kwargs)  # after the earlier author check and the last Git read
            if not seen:
                stop()

        monkeypatch.setattr(review_session_custody, "_check_review_send", check_then_stop)
    else:
        emit = delegate_custody.emit

        def emit_then_stop(drive_root, kind, payload, **kwargs):
            written = emit(drive_root, kind, payload, **kwargs)
            if kind == delegate_custody.START_HANDOFF and payload.get("invocation_id") == token:
                stop()
            return written

        monkeypatch.setattr(delegate_custody, "emit", emit_then_stop)
    _call(a, review_reference=reference)
    until(lambda: seen)
    [(author, at_stop, [entry])] = seen  # the Stop met this successor's own send, under its deciding author
    assert (author, at_stop) == (a.ctx.task_id, "unsent" if boundary == "before-handoff" else "entered")
    until(entry.event.is_set)
    assert token not in [key for _body, key in a.engine.posts] and len(a.engine.posts) == 1, a.engine.posts
    assert entry.actor.failure_code == "review_continuation_author_fenced"
    kept = delegate_custody.invocation_record(a.data, token)
    assert (kept["state"], kept["handoff"], kept["request"]) == ("pending", at_stop, start["request"])
    again = {}
    _join(_change(a, again, review_reference=reference))
    assert len(a.engine.posts) == 1, a.engine.posts
    assert "result" in again


@pytest.mark.parametrize("when", ["offer", "start"])
def test_a_partial_checkout_with_unreadable_pinned_source_is_not_sent(stopped_wave, monkeypatch, when):
    """Git ended removing files, but the path and its index live on. The source can go dark after the choice too."""
    import pathlib
    import subprocess

    from ouroboros import review_continuation
    from ouroboros.tools import review_checkout, review_subject
    from tests.test_review_checkout_retirement import _fault

    a = stopped_wave
    with monkeypatch.context() as kept:
        kept.setattr(review_subject, "checkout_retention", lambda _retain: {"custody_undetermined": True})
        first, original = _released_range_wave(a, monkeypatch)
    reference, record_id = first["review_reference"], first["record_id"]
    offer = first["continuable_seats"][0]
    choice = [{"seat_id": "second", "operation_id": offer["operation_id"]}]
    checkout = pathlib.Path(original["scope"]["root"])
    subject = load_record(ledger_root(a.ctx), record_id)["subject"]
    assert (checkout / "change.py").is_file() and _git(checkout, "write-tree") == subject["tree_sha"]

    def interrupted_removal(_real):
        (checkout / "change.py").unlink(missing_ok=True)
        ended = subprocess.SubprocessError("fixture: remove ended after unlink")
        ended.tree_ended = True
        raise ended

    with monkeypatch.context() as fault:
        _fault(fault, "worktree remove", interrupted_removal, times=9)
        assert "remove ended after unlink" in review_checkout._discard_checkout(
            str(a.repo), checkout.parent, checkout, task_id=a.ctx.task_id)
    marker = review_checkout._checkout_marker(checkout.parent)
    assert marker["removal_ended"] and (checkout / ".git").is_file() and not (checkout / "change.py").exists()

    if when == "offer":
        # Unlike the measured partial removal, a still-unknown removal or an unreadable marker can't be replaced
        # even with completely readable Git objects. A passive read and a stale explicit selection both refuse.
        from ouroboros.utils import atomic_write_json

        path = checkout.parent / review_checkout.CHECKOUT_MARKER
        before = path.read_bytes(), _seat(a, record_id)
        atomic_write_json(path, {**marker, "removal_unconfirmed": marker["removal_ended"], "materializing": True})
        for body, expected in (
            (path.read_bytes(), "whose end no wave confirmed"),
            (b"{torn", "its checkout.json is unreadable"),
        ):
            path.write_bytes(body)
            read = _call(a, review_reference=reference, read=True)
            assert not read["continuable_seats"] and read["continuation_unavailable"][0]["reason"] == "subject_unavailable", read
            assert expected in read["continuation_unavailable"][0]["message"], read
            out = _call(a, review_reference=reference, continue_seats=choice)
            assert (out["status"], out["reason"]) == ("refused", "subject_unavailable"), out
            assert expected in out["message"], out
            assert (path.read_bytes(), _seat(a, record_id), len(a.engine.posts)) == (body, before[1], 1)
        path.write_bytes(before[0])

    def unavailable(*args, **kwargs):
        raise ValueError("fixture: exact Git parent temporarily unreadable")

    with monkeypatch.context() as fault:
        if when == "offer":
            fault.setattr(review_subject, "_patch", unavailable)
            read = _call(a, review_reference=reference, read=True)
            assert not read["continuable_seats"] and read["continuation_unavailable"][0]["reason"] == "subject_unavailable", read
        else:
            start = review_continuation._start_requested

            def after_choice(*args, **kwargs):
                with monkeypatch.context() as dark:
                    dark.setattr(review_subject, "_patch", unavailable)
                    return start(*args, **kwargs)

            fault.setattr(review_continuation, "_start_requested", after_choice)
        out = _call(a, review_reference=reference, continue_seats=choice)
        assert (out["status"], out["reason"]) == (
            "refused" if when == "offer" else "decided_unsent", "subject_unavailable"), out
        assert len(a.engine.posts) == 1 and review_checkout._checkout_marker(checkout.parent) == marker
        decisions = _seat(a, record_id).get("continuations") or []
        assert len(decisions) == (when == "start")
        if decisions:
            assert delegate_custody.invocation_record(a.data, decisions[0]["invocation_id"]) is None

    named = _drive_files(json.dumps(original)) + ["change.py"]
    seen = _root_at_post(a, named)
    repaired = _call(a, review_reference=reference, continue_seats=choice)
    assert repaired["state"] == "settled" and len(a.engine.posts) == 2, repaired
    [post] = seen
    assert post["tree"] == subject["tree_sha"] and post["root"] == str(checkout) and all(post["files"].values()), post
    if decisions:
        assert post["key"] == decisions[0]["invocation_id"]


@pytest.mark.parametrize("stopped_wave", ["two-sessions"], indirect=True)
@pytest.mark.parametrize("phase", ["choice", "interrupted", "post", "unknown-reader"])
def test_two_selected_seats_share_one_restored_checkout(stopped_wave, monkeypatch, phase):
    """Two decisions are not two readers. Before POST even a registered preparer can be proven unsent."""
    import subprocess
    import threading
    from pathlib import Path

    from ouroboros import review_session_custody
    from ouroboros.tools import review_checkout, review_subject
    from ouroboros.tools.review_collection import continue_or_repair, resolve_reference
    from tests.test_review_checkout_retirement import _fault

    a = stopped_wave
    with monkeypatch.context() as kept:
        kept.setattr(review_subject, "checkout_retention", lambda _retain: {"custody_undetermined": True})
        first, original = _released_range_wave(a, monkeypatch)
    ref, rid = first["review_reference"], first["record_id"]
    choice = [{"seat_id": offer["seat_id"], "operation_id": offer["operation_id"]} for offer in first["continuable_seats"]]
    assert {selected["seat_id"] for selected in choice} == {"second", "third"}
    assert len(a.engine.posts) == 2
    copy_root = Path(original["scope"]["root"])
    subject = load_record(ledger_root(a.ctx), rid)["subject"]
    original_files = {a.engine.keys[key]: {*_drive_files(json.dumps(body)), "change.py"} for body, key in a.engine.posts}
    named = sorted(set().union(*original_files.values()))

    if phase in {"post", "unknown-reader"}:
        root, attempt, record = resolve_reference(a.ctx, ref)
        continue_or_repair(a.ctx, root, attempt, record, choice)  # real STARTs and roster; no POST
        if phase == "unknown-reader":
            token = _seat(a, rid, "third")["continuations"][-1]["invocation_id"]
            assert delegate_custody.emit(a.data, delegate_custody.START_HANDOFF,
                                         {"invocation_id": token, "task_id": a.ctx.task_id})

    def interrupted_removal(_real):
        (copy_root / "change.py").unlink(missing_ok=True)
        exc = subprocess.SubprocessError("fixture: measured partial removal")
        exc.tree_ended = True
        raise exc

    with monkeypatch.context() as fault:
        _fault(fault, "worktree remove", interrupted_removal, times=9)
        assert "measured partial removal" in review_checkout._discard_checkout(
            str(a.repo), copy_root.parent, copy_root, task_id=a.ctx.task_id)
    assert review_checkout._checkout_marker(copy_root.parent)["removal_ended"]
    assert (copy_root / ".git").is_file() and not (copy_root / "change.py").exists()

    if phase == "interrupted":
        real = review_continuation._start_requested
        def second_projection_lost(custody, owner, seat, *args):
            if seat == choice[1]["seat_id"]:
                raise OSError("fixture: while projecting the second seat")
            return real(custody, owner, seat, *args)
        with monkeypatch.context() as failure:
            failure.setattr(review_continuation, "_start_requested", second_projection_lost)
            reply = _call(a, review_reference=ref, continue_seats=choice)
        assert reply["status"] == "decided_unsent" and len(a.engine.posts) == 2

    if phase == "post":
        prepared, real = threading.Barrier(2), review_session_custody.prepare_continuation_send
        def both_registered(*args, **kwargs):
            prepared.wait(HANG_GUARD_SEC)
            return real(*args, **kwargs)
        monkeypatch.setattr(review_session_custody, "prepare_continuation_send", both_registered)
    seen = _root_at_post(a, named)
    result = _call(a, review_reference=ref, **({"continue_seats": choice} if phase in {"choice", "interrupted"} else {}))
    if phase == "unknown-reader":
        assert not seen and len(a.engine.posts) == 2 and not (copy_root / "change.py").exists(), result
        return
    assert result["state"] == "settled" and len(seen) == 2, result
    seats = [_seat(a, rid, selected["seat_id"]) for selected in choice]
    expected = {seat["continuations"][0]["invocation_id"]: original_files[seat["continuations"][0]["continues_run"]]
                for seat in seats}
    assert {post["key"] for post in seen} == expected.keys()
    for post in seen:
        assert post["root"] == str(copy_root) and post["tree"] == subject["tree_sha"], post
        assert all(post["files"][name] for name in expected[post["key"]]), post
    assert all(seat["status"] == "responded" for seat in seats)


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
    monkeypatch.setattr(FakeGateway, "ask_input_limits", lambda self, *, capabilities=None: _AnyRoute({"*": {"prompt_budget": 1200}}), raising=False)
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
    assert _commit_json(left)["review_outcome"]["late_result_pending"], left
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
