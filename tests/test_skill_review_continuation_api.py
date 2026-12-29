"""The Skills page continues its own stopped reviewer through ``POST /api/skills/{skill}/review``.

The real door, lifecycle job, review wave, ledger, custody and collector; only the engine is scripted
(the session's first run stops with continuable work, every later run answers clean). The ordinary call
with no body choice stays a new review. ``SkillReviewRequest`` names the page's own record, its reviewed
bytes and the seats its card row offered: the continuation runs as a lifecycle job, sends ONE successor
from the original start body, and projects the verdict onto those bytes. A malformed, partial or
unknown body is refused before any job; a foreign record is neither offered nor continued; a stale
choice is refused at $0 inside the job.
"""
from __future__ import annotations

import json

import pytest

from ouroboros import review_ledger
from ouroboros.skill_loader import load_review_state
from tests._delegated_transport_shared import Engine as HttpEngine
from tests._skill_source_fixtures import write_skill
from tests.review_pool_rosters import pool_seat
from tests.test_skill_review_usage_events import server_bus as _server_bus, skill_door as _skill_door

server_bus, skill_door = _server_bus, _skill_door  # fixtures by name
URL = "/api/skills/weather/review"
OFFER_LEAD = "Continuable stopped seats (skill_review(skill, review_reference=that reference, continue_seats=[{seat_id, operation_id}])): "


def _engine(tmp_path, monkeypatch, *, successor_answer='{"findings": []}', stopped_runs=("run-1",), witnessed=False,
            writable=False):
    from ouroboros import delegate_custody as custody
    from tests._review_session_route_shared import FakeGateway, _terminal_detail

    posts, runs = [], {}

    class Engine(FakeGateway):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if writable:
                self.engine_version = "3.22.0"  # accepts delegated workspaceRoot

        def start_run(self, request, *, idempotency_key=""):
            super().start_run(request, idempotency_key=idempotency_key)
            posts.append((dict(request), str(idempotency_key)))
            return {"runId": runs.setdefault(str(idempotency_key), f"run-{len(runs) + 1}"), "runDir": str(FakeGateway.run_dir)}

        def get_run(self, run_id, **_kw):
            self.run_gets.append(run_id)
            if run_id not in stopped_runs:
                detail = _terminal_detail(successor_answer, conformance="passed")
            else:
                detail = _terminal_detail("PARTIAL: two of five files read", state="failed")
                detail["summary"].update(failure={"code": "credential_pool_exhausted", "safeMessage": "Account limit reached"},
                                         resumable={"cause": "pool_exhausted", "carriers": ["native"]})
            if witnessed:  # the engine's telemetry names the harness each run's attempt ran on
                (final := FakeGateway.run_dir / "final").mkdir(parents=True, exist_ok=True)
                (final / "telemetry.yaml").write_text(json.dumps({"run_id": run_id, "final_attempt_id": "a01", "attempts": [{
                    "attempt_id": "a01", "harness_id": "fake-review", "observed_model": "fake-small", "profile_id": None}]}),
                    encoding="utf-8")
                detail["summary"]["runDir"] = str(FakeGateway.run_dir)
            return detail

    FakeGateway.reset()
    monkeypatch.setattr(FakeGateway, "run_dir", tmp_path / "review-run")
    monkeypatch.setattr("ouroboros.gateways.claudexor.ClaudexorGateway", Engine)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: Engine())
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: Engine())
    custody._CUSTODY.clear()
    return posts


def _card_row(door, record_id):
    skills = door.client.get("/api/extensions").json()["skills"]
    history = next(skill for skill in skills if skill["name"] == "weather")["skill_review"]["history"]
    return next(row for row in history if row.get("record_id") == record_id)


def _set_actor(door, record_id, task_id):
    review_ledger.revise_record(door.drive, record_id, lambda record: {**record, "task_id": task_id})


def test_cached_skill_history_drops_the_offer_when_its_ledger_record_disappears(skill_door, monkeypatch, tmp_path):
    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    posts = _engine(tmp_path, monkeypatch)
    record_id = door.client.post(URL, json={}).json()["record_id"]
    row = _card_row(door, record_id)  # warm the projection cache with a real offer
    [offer] = row["continuable_seats"]
    index = review_ledger.index_path(door.drive)
    original_index = index.read_bytes(), index.stat().st_mtime_ns
    path = review_ledger.record_path(door.drive, record_id)
    original = path.read_bytes()
    for content in (b"{broken", None):
        if content is None:
            path.unlink()
        else:
            path.write_bytes(content)
        response = door.client.get("/api/extensions")
        assert response.status_code == 200
        current = _card_row(door, record_id)
        assert "continuable_seats" not in current and current["status"] == row["status"]
        [gap] = current["continuation_unavailable"]
        assert gap["reason"] == "ledger_unavailable"
        assert all(gap[k] == offer[k] for k in ("seat_id", "operation_id", "run_id"))
        assert (path.read_bytes() if path.exists() else None) == content
        assert (index.read_bytes(), index.stat().st_mtime_ns) == original_index and len(posts) == 1
    path.write_bytes(original)
    assert _card_row(door, record_id)["continuable_seats"] == [offer]


def test_skill_catalog_reads_attempts_once_and_rechecks_each_seat_after_a_busy_timing_read(skill_door, monkeypatch, tmp_path):
    from ouroboros import delegate_custody, review_state, store

    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    write_skill(door.drive / "skills" / "external", "calendar_fixture")
    posts = _engine(tmp_path, monkeypatch, stopped_runs=("run-1", "run-2"))
    names = {"weather": URL, "calendar_fixture": "/api/skills/calendar_fixture/review"}
    load_state, run_timing = review_state.load_state, delegate_custody.run_timing
    reads, timing_reads = [], []

    def state(root):
        reads.append(root)
        return load_state(root)

    def timing(root, run_id, *, window=False):
        timing_reads.append(run_id)
        if run_id == "run-1":
            raise store.StoreBusy("/private/store/fixture")
        return run_timing(root, run_id, window=window)

    def listing():
        response = door.client.get("/api/extensions")
        assert response.status_code == 200, response.text
        return {skill["name"]: skill["skill_review"].get("history", [])
                for skill in response.json()["skills"] if skill["name"] in names}

    monkeypatch.setattr(review_state, "load_state", state)
    assert listing() == {name: [] for name in names} and not reads
    first = {name: door.client.post(url, json={}).json() for name, url in names.items()}
    assert len(posts) == 2 and first["weather"]["record_id"] != first["calendar_fixture"]["record_id"]
    reads.clear()
    with monkeypatch.context() as busy:
        busy.setattr(delegate_custody, "run_timing", timing)
        shown = listing()
        assert reads == [door.drive] and sorted(timing_reads) == ["run-1", "run-2"]
        [weather] = shown["weather"]
        [other] = shown["calendar_fixture"]
        [gap] = weather["continuation_unavailable"]
        assert gap["reason"] == "window_unreadable" and gap["run_id"] == "run-1"
        assert "continuable_seats" not in weather and "/private/store/fixture" not in json.dumps(shown)
        assert other["continuable_seats"][0]["run_id"] == "run-2"
        body = first["weather"]
        refused = door.client.post(URL, json={
            "review_reference": {key: body[key] for key in ("content_hash", "record_id")},
            "continue_seats": [{key: gap[key] for key in ("seat_id", "operation_id")}],
        }).json()
        assert refused["status"] == "pending" and refused["continuation_unavailable"] == [gap], refused
        assert not refused.get("continuable_seats") and len(posts) == 2
    reads.clear()
    shown = listing()
    assert reads == [door.drive] and shown["weather"][0]["continuable_seats"][0]["run_id"] == "run-1"


def test_the_skills_page_continues_its_own_stopped_seat_on_the_reviewed_bytes_and_nothing_else(
        skill_door, monkeypatch, tmp_path):
    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    from tests._usage_store_testing import ledger_rows
    from tests.test_skill_review_usage_events import _PhysicalSend

    extraction = _PhysicalSend(content="[]")  # what the light model is asked for when the story says "no findings"
    monkeypatch.setattr("ouroboros.review_substrate.LLMClient", lambda: extraction)
    posts = _engine(tmp_path, monkeypatch, successor_answer="I finished reviewing the skill and found no issues.")
    for raw in (b"{not json", b"[]", b'{"continue_seat": []}', b'{"review_reference": {"record_id": "x"}}',
                b'{"review_reference": {"record_id": "x"}, "continue_seats": [{"seat_id": "s"}]}'):
        refused = door.client.post(URL, content=raw, headers={"Content-Type": "application/json"})
        assert refused.status_code == 400, (raw, refused.json())
    assert not posts and not review_ledger.recent_records(door.drive, "api_skill_review", limit=5), "no job, no send"

    first = door.client.post(URL, json={}).json()  # the ordinary call: a new review of the current bytes
    record_id, content_hash = first["record_id"], first["content_hash"]
    assert first["status"] != "clean" and len(posts) == 1, first
    offer = _card_row(door, record_id)["continuable_seats"]
    assert [seat["seat_id"] for seat in offer] == ["review-s"] and offer[0]["run_id"] == "run-1", offer
    choice = {"review_reference": {"record_id": record_id, "content_hash": content_hash},
              "continue_seats": [{"seat_id": "review-s", "operation_id": offer[0]["operation_id"]}]}

    # Another worker holds the same skill. Neither matching files nor today's revision
    # are evidence that it owns the requested record.
    import os
    from ouroboros.skill_review_runner import _write_review_job, review_job_state_path
    from ouroboros.utils import utc_now_iso

    checkpoint = review_job_state_path(door.drive, "weather")
    finished_job = json.loads(checkpoint.read_text())
    current = {"status": "running", "job_id": "other-job", "record_id": "other-wave",
               "pid": os.getppid(), "last_heartbeat_at": utc_now_iso(), "content_hash": content_hash}
    _write_review_job(checkpoint, current)
    busy = door.client.post(URL, json=choice)
    assert busy.status_code == 409 and busy.json()["code"] == "skill_review_busy"
    assert not busy.json().get("record_id") and len(posts) == 1
    assert door.client.post(URL, json={}).json()["record_id"] == "other-wave"
    _write_review_job(checkpoint, finished_job)
    _set_actor(door, record_id, "some-task")  # the same record as a task's own review: not the page's to continue
    assert "continuable_seats" not in _card_row(door, record_id)
    from tests.test_client_contract_bindings import assert_bound

    refused = door.client.post(URL, json=choice)
    assert assert_bound("POST /api/skills/{skill}/review", refused) == "SkillReviewResponse"
    foreign = refused.json()
    assert foreign["dispatch_refusal_code"] == "TOOL_ARG_ERROR"
    assert foreign["status"] == "pending" and "this author's review record" in foreign["error"], foreign
    _set_actor(door, record_id, "api_skill_review")
    stale = door.client.post(URL, json={**choice, "continue_seats": [{"seat_id": "review-s", "operation_id": "op-gone"}]}).json()
    assert stale["status"] == "pending" and "not_current" in stale["error"] and len(posts) == 1, stale

    continued = door.client.post(URL, json=choice).json()
    assert continued["status"] == "clean" and continued["record_id"] == record_id, continued
    record = review_ledger.load_record(door.drive, record_id)
    [charge] = [row for row in ledger_rows(door.drive) if row["attempt_id"] in extraction.attempts]
    assert (charge["review_skill"], charge["review_wave_id"], charge["review_slot_id"]) == (
        "weather", record["review_wave_id"], "review-s")
    assert float(charge["cost_usd"]) == continued["total_usd"] == record["cost"]["usd"] == 0.02
    (original, _key0), (successor, key) = posts
    assert successor["continueFrom"] == "run-1" and {k for k in set(original) | set(successor)
                                                      if original.get(k) != successor.get(k)} <= {"prompt", "maxSeconds", "continueFrom"}
    seat = review_ledger.load_record(door.drive, record_id)["rows"][0]
    assert seat["status"] == "responded" and seat["continuations"][0]["invocation_id"] == key
    review = load_review_state(door.drive, "weather")
    assert (review.status, review.record_id, review.content_hash) == ("clean", record_id, content_hash)
    assert "continuable_seats" not in _card_row(door, record_id)  # answered: nothing left to continue
    again = door.client.post(URL, json=choice).json()  # the same choice rejoins its answered successor at $0
    assert again["status"] == "clean" and len(posts) == 2, again
    assert json.loads(json.dumps(continued))["record_id"] == again["record_id"]


def _skill_choice(door, first):
    ref = {key: first[key] for key in ("record_id", "content_hash")}
    [offer] = _card_row(door, ref["record_id"])["continuable_seats"]

    def send_offered(row):
        return door.client.post(URL, json={"review_reference": ref,
            "continue_seats": [{key: row[key] for key in ("seat_id", "operation_id")}]}).json()

    return ref["record_id"], offer, send_offered


def _interrupt_successor(monkeypatch, send_offered, offer, fault):
    from ouroboros import review_continuation

    prepare = review_continuation._start_requested

    def crash_before_dispatch(*args, **kwargs):
        if fault in {"recorded-start-refused", "recorded-start-pending"}:
            prepare(*args, **kwargs)
        raise OSError("isolated test: process died before carrying the next START")

    with monkeypatch.context() as cut:
        boundary = "transfer_checking_copy" if fault == "before-transfer" else "_start_requested"
        cut.setattr(review_continuation, boundary, crash_before_dispatch)
        return send_offered(offer)


@pytest.mark.parametrize("fault", ["before-start", "recorded-start-refused"])
def test_unlimited_skill_offer_survives_retirement_while_its_successor_has_not_started(
        skill_door, monkeypatch, tmp_path, fault):
    from ouroboros.delegate_custody_reconcile import retire_registrations
    from ouroboros.gateways import claudexor
    from tests._bound_registration import enable_start_registry
    from tests._review_session_route_shared import FakeGateway

    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    posts = _engine(tmp_path, monkeypatch)
    enable_start_registry(monkeypatch, FakeGateway)
    monkeypatch.setattr(FakeGateway, "project_unregistered", True)
    engine = claudexor.ClaudexorGateway()
    engine.canonical_root = None
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda **kw: engine)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **kw: engine)
    post = engine.start_run

    def still_on_original(request, **kw):
        assert not request.get("continueFrom") or engine.canonical_root is not None, "the engine archived the stopped run"
        return {**post(request, **kw), "storeId": engine.store_identity}

    engine.start_run = still_on_original
    first = door.client.post(URL, json={}).json()
    [origin] = posts
    assert first["status"] != "clean" and not origin[0].get("maxSeconds") and not engine.removals, first
    record_id, offer, send_offered = _skill_choice(door, first)
    interrupted = _interrupt_successor(monkeypatch, send_offered, offer, fault)
    saved = review_ledger.load_record(door.drive, record_id)["rows"][0]
    assert saved["continuations"] and len(posts) == 1, interrupted
    retire_registrations(door.drive, lambda: (set(), ()), gateway_factory=lambda: engine)
    assert not engine.removals and engine.canonical_root is not None
    if fault == "recorded-start-refused":
        not_sent = send_offered(offer)  # settle the uncarried START as a definite non-send
        assert len(posts) == 1 and not_sent["status"] != "clean", not_sent
        [choice] = _card_row(door, record_id)["continuable_seats"]
        assert not choice["run_id"] and choice["continues_run"] == offer["run_id"] == "run-1"
        retire_registrations(door.drive, lambda: (set(), ()), gateway_factory=lambda: engine)
        assert not engine.removals
    else:
        from ouroboros.delegate_invocation import invocation_state

        assert review_ledger.seat_open(saved) and saved["operation_state"] in {"in_flight", "pending_dispatch"}
        assert invocation_state(door.drive, saved["continuations"][-1]["invocation_id"]) is None
        choice = offer  # same choice repairs the one already-written continuation
    finished = send_offered(choice)
    assert finished["record_id"] == record_id and finished["status"] == "clean", finished
    assert len(posts) == 2 and posts[-1][0]["continueFrom"] == "run-1"
    retire_registrations(door.drive, lambda: (set(), ()), gateway_factory=lambda: engine)
    assert engine.removals == ["proj-new"]


def _stopped_skill_copy(door, monkeypatch, tmp_path):
    from pathlib import Path
    from time import time
    from types import SimpleNamespace

    from ouroboros import review_checking
    from ouroboros.review_checking_prune import prune_review_checkouts

    task = "api_skill_review"
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="workspace_write"), api=False)
    posts = _engine(tmp_path, monkeypatch, writable=True)
    first = door.client.post(URL, json={}).json()
    assert len(posts) == 1, first
    [(request, _)] = posts
    assert request["access"] == "workspace_write", first
    record_id, offer, send_offered = _skill_choice(door, first)
    original = offer["operation_id"]
    area = Path(request["execution"]["workspaceRoot"]).resolve()
    receipt = review_checking._receipt(door.drive, task, original)
    assert area.is_relative_to(door.drive.resolve() / "state" / "review_checkouts") and area.is_dir()
    assert receipt["status"] == "retained"
    summary = Path(receipt["evidence_dir"]) / "summary.json"
    before = summary.read_bytes()

    def prune():
        # Age the copy past retention independently of the reviewer's own clock.
        report = prune_review_checkouts(door.drive, set(), now=time() + 400 * 86400)
        assert review_checking._receipt(door.drive, task, original) == receipt and summary.read_bytes() == before
        return report

    return SimpleNamespace(posts=posts, area=area, prune=prune, record_id=record_id, offer=offer, send=send_offered)


def _retire_skill_start(door, review):
    from ouroboros import delegate_custody

    unsent = review.send(review.offer)  # recover the START which never reached the engine
    [decision] = review_ledger.load_record(door.drive, review.record_id)["rows"][0]["continuations"]
    assert delegate_custody.invocation_record(door.drive, decision["invocation_id"])["state"] == "failed_definite", unsent
    [choice] = _card_row(door, review.record_id)["continuable_seats"]
    assert choice["operation_id"] == decision["operation_id"] != review.offer["operation_id"]
    assert not choice["run_id"] and choice["continues_run"] == review.offer["run_id"] == "run-1"
    return choice


@pytest.mark.parametrize("handed_on", [False, True], ids=["original", "unsent"])
@pytest.mark.parametrize("compact", [False, True], ids=["resume", "compact"])
def test_prune_keeps_the_unlimited_skill_copy_until_its_offer_closes(
        skill_door, monkeypatch, tmp_path, handed_on, compact):
    from ouroboros import review_checking, review_state

    door = skill_door
    if compact:
        write_skill(door.drive / "skills" / "external", "calendar_fixture")
    review = _stopped_skill_copy(door, monkeypatch, tmp_path)
    posts, area, record_id = review.posts, review.area, review.record_id
    assert not posts[0][0].get("maxSeconds")
    choice = review.offer
    if handed_on:
        _interrupt_successor(monkeypatch, review.send, choice, "recorded-start-refused")
        choice = _retire_skill_start(door, review)

    held = review.prune()
    assert held["kept"] == 1 and area.is_dir() and len(posts) == 1, held
    assert _card_row(door, record_id)["continuable_seats"] == [choice]
    if handed_on:
        assert not review_checking._receipt(door.drive, "api_skill_review", choice["operation_id"])

    if compact:
        with monkeypatch.context() as history:
            history.setattr(review_state, "_MAX_ATTEMPT_HISTORY", 1)
            newer = door.client.post("/api/skills/calendar_fixture/review", json={}).json()
        assert newer["status"] == "clean" and len(posts) == 2, newer
        [old] = [a for a in review_state.load_state(door.drive).attempts if a.review_record_id == record_id]
        row = _card_row(door, record_id)
        if not handed_on:
            assert old.raw_stripped and not row.get("continuable_seats"), row
            assert row["continuation_unavailable"][0]["reason"] == "roster_unavailable"
            refused = review.send(choice)
            assert refused["status"] == "pending" and "roster_unavailable" in refused["error"] and len(posts) == 2, refused
            assert area.is_dir()
            released = review.prune()
            assert released["released"] == 1 and not area.exists(), (released["holds"], released["errors"])
            return
        assert old.owed_roster_publication and not old.raw_stripped
        assert row["continuable_seats"] == [choice]
        held = review.prune()
        assert held["kept"] == 1 and area.is_dir(), held

    finished = review.send(choice)
    assert finished["status"] == "clean" and len(posts) == (3 if compact else 2), finished
    assert posts[-1][0]["continueFrom"] == "run-1"


def _rejoin_claimed_start(door, review, monkeypatch, tmp_path, token, *, unsent):
    """Collect the page's interrupted decision by reference, without selecting it again.

    This exercises the recorded sender. Explicit taskless Continue with claims is separate (#6789).
    """
    import httpx

    from ouroboros import claudexor_daemon, delegate_invocation as inv
    from ouroboros.gateway.extensions import _ApiReviewCtx
    from ouroboros.gateways import claudexor, claudexor_start_claims as wire
    from ouroboros.tools.review_collection import collect_change

    calls = []
    claim_id = "sc-" + "1" * 32
    base = "/v2/start-claims"
    issue, create, settle = f"{base}/runs", f"{base}/{claim_id}/runs", f"{base}/{claim_id}/settle"

    class Claims(HttpEngine):
        def __call__(self, request):
            path = request.url.path
            if path == "/v2/operations":
                return httpx.Response(200, json={"operations": [{"method": m, "path": p} for m, p in wire.ROUTES]})
            if not path.startswith(base + "/"):
                return super().__call__(request)
            calls.append((path, request.headers["Idempotency-Key"]))
            echo = {"claimId": claim_id, "storeId": self.store, "operation": wire.RUN,
                    "requestDigest": "sha256:" + "a" * 64, "threadId": None}
            stamp = "2026-12-12T12:00:00Z"
            if path == issue:
                return httpx.Response(200, json={**echo, "issuedAt": stamp, "state": "open"})
            if path == create:
                return httpx.Response(429, json={"code": "subscription_window_exhausted", "message": "Window spent"})
            assert path == settle
            return httpx.Response(200, json={**echo, "status": "refused", "decidedAt": stamp})

    def before_issue(request, *, idempotency_key):
        calls.append(("before_issue", idempotency_key))
        raise claudexor.ClaudexorUnavailable("local_refusal", "Nothing left the host")

    api, facts = Claims(tmp_path), claudexor.ClaudexorGateway()

    def gateway(**_kwargs):
        # Each caller closes its own connection. Keep issue, create and settlement on the same mock store.
        client = api.gateway()
        client.agent_capabilities, client.harnesses = facts.agent_capabilities, facts.harnesses
        client.find_project_id, client.get_run = facts.find_project_id, facts.get_run
        if unsent:
            client.start_run = before_issue
        return client

    with monkeypatch.context() as transport:
        transport.setattr(claudexor_daemon, "ensure_owned_gateway", gateway)
        transport.setattr(claudexor_daemon, "read_owned_gateway", gateway)
        ctx = _ApiReviewCtx(door.drive, door.client.app.app.state.repo_dir)
        result = collect_change(ctx, {"record_id": review.record_id})

    assert result["state"] == "settled" and not api.creates, result
    [seat] = review_ledger.load_record(door.drive, review.record_id)["rows"]
    start = inv.invocation_state(door.drive, token)
    assert start["state"] == "failed_definite" and start["handoff"] == inv.HANDOFF_ENTERED, start
    assert start["operation_id"] == seat["operation_id"] and not start["run_id"]
    details = seat["failure_details"]
    if unsent:
        assert calls == [("before_issue", token)] and start[inv.CLAIM] is None and inv.RECEIPT not in start
        assert seat["status"] == seat["operation_state"] == "not_dispatched" and details["engine_claim"] == "unsent"
    else:
        assert calls == [(issue, token), (create, token), (settle, token)]
        assert start[inv.CLAIM_FAILURE]["status_code"] == 429 and start[inv.RECEIPT]["claim_id"] == claim_id
        assert seat["status"] == "error" and details["engine_claim"] == "refused"
        assert details["claim_resolution"]["status"] == "refused"


@pytest.mark.parametrize("unsent", [False, True], ids=["refused", "unsent"])
def test_claim_closed_before_the_skill_outcome_was_published(skill_door, monkeypatch, tmp_path, unsent):
    from ouroboros import deadline_utils, delegate_invocation as inv

    door = skill_door
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    review = _stopped_skill_copy(door, monkeypatch, tmp_path)
    _interrupt_successor(monkeypatch, review.send, review.offer, "before-start")
    pending = review_ledger.load_record(door.drive, review.record_id)
    [decision] = pending["rows"][0]["continuations"]
    token = decision["invocation_id"]
    _rejoin_claimed_start(door, review, monkeypatch, tmp_path, token, unsent=unsent)
    # Keep the real custody closure but expose only the ledger written before it.
    monkeypatch.setattr(review_ledger, "load_record", lambda *_: pending)
    assert review.prune()["kept"] == 1 and review.area.is_dir()
    end = deadline_utils.parse_deadline_ts(decision["window_end"])
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: end)
    start, bound = inv.snapshot(door.drive, [token])[token]
    del start[inv.CLAIM if unsent else inv.RECEIPT]
    with monkeypatch.context() as gap:
        gap.setattr(inv, "snapshot", lambda *_: {token: (start, bound)})
        assert review.prune()["kept"] == 1 and review.area.is_dir()
    assert review.prune()["released"] == 1 and not review.area.exists() and len(review.posts) == 1


def test_a_decided_skill_rejoin_can_still_send_after_registration_release(skill_door, monkeypatch, tmp_path):
    from ouroboros import delegate_custody as custody, delegate_custody_current as current

    review = _stopped_skill_copy(skill_door, monkeypatch, tmp_path)
    _interrupt_successor(monkeypatch, review.send, review.offer, "before-start")
    assert custody.emit(skill_door.drive, custody.PROJECT_RETIRED, {"run_id": "run-1", "task_id": "api_skill_review"})
    assert current.run(skill_door.drive, "run-1").registration_outcome == "retired"
    assert review.prune()["kept"] == 1 and review.area.is_dir()
    finished = review.send(review.offer)
    assert finished["status"] == "clean" and review.posts[-1][0]["continueFrom"] == "run-1", finished


@pytest.mark.parametrize("stage", ["before-transfer", "after-transfer", "another-choice"])
def test_prune_follows_a_skill_choice_settled_without_a_start(skill_door, monkeypatch, tmp_path, stage):
    from datetime import timedelta

    from ouroboros import deadline_utils, delegate_invocation, review_continuation, review_pause

    door = skill_door
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "" if stage == "before-transfer" else "600")
    review = _stopped_skill_copy(door, monkeypatch, tmp_path)
    _interrupt_successor(monkeypatch, review.send, review.offer, stage)
    record = review_ledger.load_record(door.drive, review.record_id)
    [decision] = record["rows"][0]["continuations"]
    assert review.prune()["kept"] == 1
    # Exercise the final collector's actual roster CAS and ledger settlement, with no START on either side.
    duty = {"surface": "skill", "drive_root": door.drive, "task_id": record["task_id"],
            "record_id": review.record_id, "retry_key": record["fingerprints"]["retry_key"]}
    attempt, seats, gap = review_pause._left_seats(duty, final=True)
    assert not gap
    settled = review_pause._settle_left_record(duty, seats, final=True, attempt=attempt, prior=record)
    assert settled["rows"][0]["failure_code"] == review_continuation.START_UNSENT
    assert delegate_invocation.invocation_state(door.drive, decision["invocation_id"]) is None
    row = _card_row(door, review.record_id)
    if stage == "before-transfer":
        [gap] = row["continuation_unavailable"]
        assert gap["reason"] == "checking_progress_unavailable" and not decision["window_end"]
        refused = review.send(gap)
        assert "checking_progress_unavailable" in refused["error"], refused
        review.send(review.offer)  # the old choice can only rejoin the settled non-send
        assert delegate_invocation.invocation_state(door.drive, decision["invocation_id"]) is None
    else:
        assert review.prune()["kept"] == 1 and review.area.is_dir()
        [choice] = row["continuable_seats"]
        if stage == "another-choice":
            _interrupt_successor(monkeypatch, review.send, choice, "before-start")
            first, later = review_ledger.load_record(door.drive, review.record_id)["rows"][0]["continuations"]
            assert later["supersedes"] == first["operation_id"] and later["predecessor_invocation_id"] == ""
            assert review.prune()["kept"] == 1
        end = deadline_utils.parse_deadline_ts(decision["window_end"])
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: end + timedelta(seconds=1))
    report = review.prune()
    assert report["released"] == 1 and not review.area.exists() and len(review.posts) == 1, report


@pytest.mark.parametrize("fault", ["before-start", "recorded-start-refused", "recorded-start-pending",
                                   "claim-refused", "claim-unsent", "legacy-wave"])
def test_prune_captures_a_transferred_skill_copy_after_the_original_window_only_if_unsent(
        skill_door, monkeypatch, tmp_path, fault):
    from datetime import timedelta
    from pathlib import Path

    from ouroboros import deadline_utils, review_checking, review_continuation
    from ouroboros.delegate_invocation import invocation_state

    door, task = skill_door, "api_skill_review"
    monkeypatch.setenv("OUROBOROS_REVIEW_MODEL_TIMEOUT_SEC", "600")
    if fault == "legacy-wave":
        from dataclasses import replace

        from ouroboros.tools import review_change

        prepare = review_change._prepare_wave

        def old_wave(*args, **kwargs):
            wave = prepare(*args, **kwargs)
            return replace(wave, usage_wave_id=wave.retry_key)

        monkeypatch.setattr(review_change, "_prepare_wave", old_wave)
    review = _stopped_skill_copy(door, monkeypatch, tmp_path)
    assert 0 < review.posts[0][0]["maxSeconds"] <= 600
    if fault == "legacy-wave":
        record = review_ledger.load_record(door.drive, review.record_id)
        assert record["review_wave_id"] == record["fingerprints"]["retry_key"] != review.record_id
        assert review.prune()["kept"] == 1
        with monkeypatch.context() as gap:
            record["rows"][0]["failure_details"] = None
            gap.setattr(review_ledger, "load_record", lambda *_: record)
            held = review.prune()
            assert held["kept"] == 1 and not held["errors"], held
    claimed = fault in {"claim-refused", "claim-unsent"}
    _interrupt_successor(monkeypatch, review.send, review.offer, "before-start" if claimed else fault)
    [seat] = review_ledger.load_record(door.drive, review.record_id)["rows"]
    [decision] = seat["continuations"]
    holder, token = decision["operation_id"], decision["invocation_id"]
    end = deadline_utils.parse_deadline_ts(decision["window_end"])
    assert end and end > deadline_utils.utc_now()
    assert holder != review.offer["operation_id"] and review_continuation.checking_copy_holder(door.drive, task, holder)[0]
    area = review.area
    (area / "residual.txt").write_bytes(b"after handoff")
    choice = _retire_skill_start(door, review) if fault == "recorded-start-refused" else None
    if claimed:
        assert review_ledger.seat_open(seat) and invocation_state(door.drive, token) is None
        _rejoin_claimed_start(door, review, monkeypatch, tmp_path, token, unsent=fault == "claim-unsent")
        [choice] = _card_row(door, review.record_id)["continuable_seats"]
        assert choice["operation_id"] == holder and not choice["run_id"] and choice["continues_run"] == "run-1"

    held = review.prune()
    assert held["kept"] == 1 and area.is_dir() and len(review.posts) == 1, held
    assert not review_checking._receipt(door.drive, task, holder)
    if choice is not None:
        assert _card_row(door, review.record_id)["continuable_seats"] == [choice]
    else:
        # Repeating the API call here would repair the still-open decision.
        [seat] = review_ledger.load_record(door.drive, review.record_id)["rows"]
        assert review_ledger.seat_open(seat) and seat["operation_id"] == holder
        state = invocation_state(door.drive, token)
        if fault in {"before-start", "legacy-wave"}:
            assert state is None
        else:
            assert state["state"] == "pending"

    monkeypatch.setattr(deadline_utils, "utc_now", lambda: end + timedelta(seconds=1))
    if choice is not None:
        expired = _card_row(door, review.record_id)
        assert not expired.get("continuable_seats") and expired["continuation_unavailable"][0]["reason"] == "window_spent"
        refused = review.send(choice)
        assert refused["status"] == "pending" and "window_spent" in refused["error"], refused
    assert len(review.posts) == 1 and area.is_dir()
    if fault == "claim-refused":
        from ouroboros import delegate_invocation

        # A 429 with another claim's receipt is still an unknown outcome for this copy.
        start, bound = delegate_invocation.snapshot(door.drive, [token])[token]
        start[delegate_invocation.RECEIPT]["claim_id"] = "sc-" + "9" * 32
        with monkeypatch.context() as gap:
            gap.setattr(delegate_invocation, "snapshot", lambda *_: {token: (start, bound)})
            held = review.prune()
            assert held["kept"] == 1 and not held["errors"] and area.is_dir(), held
            assert not review_checking._receipt(door.drive, task, holder)
    report = review.prune()
    assert len(review.posts) == 1
    if fault == "recorded-start-pending":
        assert report["kept"] == 1 and area.is_dir() and not review_checking._receipt(door.drive, task, holder)
        return
    assert report["released"] == 1 and not area.exists(), (report["holds"], report["errors"])
    saved = review_checking._receipt(door.drive, task, holder)
    assert saved["status"] == "retained"
    assert (Path(saved["evidence_dir"]) / "files" / "residual.txt").read_bytes() == b"after handoff"


def test_the_skill_review_tool_answer_alone_lets_its_author_continue_the_stopped_seat(skill_door, monkeypatch, tmp_path):
    """The task-owned path (the Skills page lists only its own reviews): the author reads the sole offered tuple and the
    reference from the tool's own text, sends them back through the same tool, and gets one successor in the same wave."""
    import server as srv

    from ouroboros.tools import skill_exec
    from ouroboros.tools.registry import ToolContext
    from tests.test_skill_review_runner import _reset_queue

    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    posts = _engine(tmp_path, monkeypatch)
    system = srv.app.app.state.repo_dir
    ctx = ToolContext(repo_dir=system, system_repo_dir=system, drive_root=door.drive, task_id="skill-author-task")
    _reset_queue()
    try:
        first = skill_exec._handle_review_skill(ctx, skill="weather")
        assert len(posts) == 1 and OFFER_LEAD in first, first
        offers = json.loads(first.split(OFFER_LEAD, 1)[1].split("\n", 1)[0])
        reference = json.loads(first.split("Review reference: ", 1)[1].split("\n", 1)[0])
        assert [offer["seat_id"] for offer in offers] == ["review-s"] and offers[0]["run_id"] == "run-1", offers
        choice = [{key: offers[0][key] for key in ("seat_id", "operation_id")}]
        records = review_ledger.recent_records(door.drive, "skill-author-task", limit=5)

        with monkeypatch.context() as guard:
            guard.setattr(skill_exec, "build_resolved_resource_binding",
                          lambda *a, **kw: pytest.fail("mixed reference request reached filesystem binding"))
            for extras in ({"review_rebuttal": "Recheck the finding"}, {"reviewers": ["review-s"]}, {"reason": "retry"}):
                ctx._active_builtin_tool_result = None
                skill_exec._handle_review_skill(ctx, skill="weather", review_reference=reference, continue_seats=choice, **extras)
                assert ctx._active_builtin_tool_result.code == "TOOL_ARG_ERROR"
        assert len(posts) == 1
        refused = skill_exec._handle_review_skill(ctx, skill="weather", review_reference=reference,
                                                 continue_seats=[{"seat_id": "review-s", "operation_id": "op-gone"}])
        assert "not_current" in refused and len(posts) == 1
        refused_ref = json.loads(refused.split("Review reference: ", 1)[1].split("\n", 1)[0])
        assert "job_id" in refused_ref and "record_id" not in refused_ref
        continued = skill_exec._handle_review_skill(ctx, skill="weather", review_reference=reference, continue_seats=choice)
        refusal_receipt = skill_exec._handle_review_skill(ctx, skill="weather", review_reference=refused_ref)
        assert "not_current" in refusal_receipt and "read at $0" in refusal_receipt
        assert OFFER_LEAD not in continued, continued  # answered: nothing left to continue
        (original, _key0), (successor, key) = posts
        assert successor["continueFrom"] == "run-1" and {k for k in set(original) | set(successor)
                                                         if original.get(k) != successor.get(k)} <= {"prompt", "maxSeconds", "continueFrom"}
        successor_ref = json.loads(continued.split("Review reference: ", 1)[1].split("\n", 1)[0])
        assert successor_ref["record_id"] == reference["record_id"]
        from ouroboros.skill_review_runner import read_review_job
        saved = read_review_job(door.drive, "weather")
        wave = review_ledger.load_record(door.drive, reference["record_id"])
        assert saved["job_id"] not in {reference["job_id"], refused_ref["job_id"]}
        assert (saved["record_id"], saved["wave_id"]) == (successor_ref["record_id"], wave["review_wave_id"])
        readback = skill_exec._handle_review_skill(ctx, skill="weather", review_reference=successor_ref)
        assert readback.startswith("Recorded skill review read at $0"), readback
        assert len(posts) == 2
        seat = review_ledger.load_record(door.drive, reference["record_id"])["rows"][0]
        assert seat["status"] == "responded" and seat["continuations"][0]["invocation_id"] == key
        assert load_review_state(door.drive, "weather").status == "clean"
        assert [row["record_id"] for row in review_ledger.recent_records(door.drive, "skill-author-task", limit=5)] == [
            row["record_id"] for row in records]  # the same wave: no fresh record
        skill_exec._handle_review_skill(ctx, skill="weather", review_reference=reference, continue_seats=choice)
        assert len(posts) == 2  # the repeat rejoins its answered successor at $0
    finally:
        _reset_queue()


def test_a_skill_continuation_waiting_on_its_reviewer_lends_the_lifecycle_lane(skill_door, monkeypatch, tmp_path):
    """As the ordinary skill wave does, a continuation lends the global lifecycle lane while its reviewer works: an
    unrelated lifecycle job runs while the continued reviewer is still held, and the projection follows only after
    the lane is taken back (the reviewed bytes and the job that owns the review are checked there, as before)."""
    import threading
    import time

    import server as srv

    from ouroboros import skill_lifecycle_queue
    from ouroboros.gateways import claudexor as gateway_module
    from ouroboros.tools import skill_exec
    from ouroboros.tools.registry import ToolContext
    from tests.test_skill_review_runner import _reset_queue

    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    posts = _engine(tmp_path, monkeypatch)
    release, engine = threading.Event(), gateway_module.ClaudexorGateway

    class Held(engine):
        def get_run(self, run_id, **kw):
            if run_id != "run-1" and not release.is_set():  # the continued reviewer is still working
                return {"summary": {"state": "running"}, "lastSeq": 1}
            return super().get_run(run_id, **kw)
    monkeypatch.setattr("ouroboros.gateways.claudexor.ClaudexorGateway", Held)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: Held())
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: Held())
    system = srv.app.app.state.repo_dir
    ctx = ToolContext(repo_dir=system, system_repo_dir=system, drive_root=door.drive, task_id="skill-lane-task")
    _reset_queue()
    continuing, out, unrelated = None, {}, {}
    try:
        first = skill_exec._handle_review_skill(ctx, skill="weather")
        offer = json.loads(first.split(OFFER_LEAD, 1)[1].split("\n", 1)[0])[0]
        reference = json.loads(first.split("Review reference: ", 1)[1].split("\n", 1)[0])
        continuing = threading.Thread(target=lambda: out.update(text=skill_exec._handle_review_skill(
            ctx, skill="weather", review_reference=reference,
            continue_seats=[{key: offer[key] for key in ("seat_id", "operation_id")}])), daemon=True)
        continuing.start()
        deadline = time.monotonic() + 30
        while len(posts) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(posts) == 2, "the continued reviewer never started"
        conflicting = door.client.post(URL, json={
            "review_reference": {"record_id": "different-wave", "content_hash": reference["content_hash"]},
            "continue_seats": [{"seat_id": offer["seat_id"], "operation_id": offer["operation_id"]}],
        })
        assert conflicting.status_code == 409 and conflicting.json()["code"] == "skill_review_busy"
        assert len(posts) == 2
        other = threading.Thread(target=lambda: unrelated.update(result=skill_lifecycle_queue.run_lifecycle_job_blocking(
            kind="toggle", target="an-unrelated-skill", runner=lambda: "ran")), daemon=True)
        other.start()
        other.join(15)
        assert unrelated.get("result") == "ran" and continuing.is_alive(), (unrelated, out)
    finally:
        release.set()
        if continuing is not None:
            continuing.join(60)
        _reset_queue()
    assert "Review reference" in out.get("text", "") and load_review_state(door.drive, "weather").status == "clean", out


@pytest.mark.parametrize("consumer", ["page", "tool"])
def test_a_repeated_continuation_of_earlier_files_joins_under_the_reviewed_bytes(skill_door, monkeypatch, tmp_path, consumer):
    """Review A leaves record R with a stopped seat, the installed files become B, and R continues on A's bytes. While
    that reviewer works, the same valid request joins it under the readable (R, hash_A) reference, and an ordinary
    review of B is told the skill is busy instead of joining A (the Skills page and the tool alike). The installed
    hash stays the job's own fact: A's verdict still never lands on B."""
    import threading
    import time

    import server as srv

    from ouroboros.gateways import claudexor as gateway_module
    from ouroboros.skill_loader import find_skill
    from ouroboros.tools import skill_exec
    from ouroboros.tools.registry import ToolContext
    from tests.test_review_skill import _at_once
    from tests.test_skill_review_runner import _reset_queue

    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"), api=False)
    posts = _engine(tmp_path, monkeypatch)
    release, engine = threading.Event(), gateway_module.ClaudexorGateway

    class Held(engine):
        def get_run(self, run_id, **kw):
            if run_id != "run-1" and not release.is_set():  # the continued reviewer is still working
                return {"summary": {"state": "running"}, "lastSeq": 1}
            return super().get_run(run_id, **kw)
    monkeypatch.setattr("ouroboros.gateways.claudexor.ClaudexorGateway", Held)
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: Held())
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: Held())
    system = srv.app.app.state.repo_dir

    def reference_in(text):
        return json.loads(text.split("Review reference: ", 1)[1].split("\n", 1)[0]) if "Review reference: " in text else {}

    def ask(**choice):  # one call of this consumer: (busy?, the reference it was given, the answer)
        if consumer == "page":
            answer = door.client.post(URL, json=choice)
            body = answer.json()
            return answer.status_code == 409, {k: body[k] for k in ("record_id", "content_hash") if k in body}, body
        text = skill_exec._handle_review_skill(ToolContext(repo_dir=system, system_repo_dir=system, drive_root=door.drive,
                                                           task_id="skill-author-task"), skill="weather", **choice)
        return "Review these files after the current review ends." in text, reference_in(text), text

    _reset_queue()
    continuing = None
    try:
        _busy, reference, first = ask()
        offers = _card_row(door, reference["record_id"])["continuable_seats"] if consumer == "page" else json.loads(
            first.split(OFFER_LEAD, 1)[1].split("\n", 1)[0])
        record_id, hash_a = reference["record_id"], reference["content_hash"]
        choice = {"review_reference": {"record_id": record_id, "content_hash": hash_a},
                  "continue_seats": [{key: offers[0][key] for key in ("seat_id", "operation_id")}]}
        (find_skill(door.drive, "weather", repo_path="").skill_dir / "new.txt").write_text("release B", encoding="utf-8")
        hash_b = find_skill(door.drive, "weather", repo_path="").content_hash
        assert hash_b and hash_b != hash_a
        continuing = threading.Thread(target=lambda: ask(**choice), daemon=True)
        continuing.start()
        deadline = time.monotonic() + 30
        while len(posts) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(posts) == 2, "the continued reviewer never started"
        busy, joined, answer = ask(**choice)
        assert not busy and joined == {"record_id": record_id, "content_hash": hash_a}, answer
        assert review_ledger.load_record(door.drive, record_id)["subject"]["tree_sha"] == joined["content_hash"]
        if consumer == "tool":  # the printed reference reads the record at $0 while the continued reviewer works
            read = _at_once(lambda: ask(review_reference=joined)[2])
            assert read.startswith("Recorded skill review read at $0"), read
            assert json.loads(read.split("\n", 1)[1])["state"] == "pending", read
        busy, ordinary, answer = ask()  # a new review of B
        assert busy and "record_id" not in ordinary, answer
        if consumer == "page":
            assert (answer["busy_content_hash"], answer["content_hash"]) == (hash_a, hash_b), answer
        assert len(posts) == 2
    finally:
        release.set()
        if continuing is not None:
            continuing.join(60)
        _reset_queue()
    assert continuing is not None and not continuing.is_alive()
    assert load_review_state(door.drive, "weather").content_hash != hash_b  # the verdict of A never lands on B


@pytest.mark.parametrize("ending", ["synchronous", "late"])
def test_a_continuation_job_names_only_its_own_executor_while_the_record_keeps_every_answer(
        skill_door, monkeypatch, tmp_path, ending):
    """J1's two API seats answer and its session seat stops; J2 continues that seat from the page. J2's job (its
    checkpoint, its answer and the card's current row) names only the executor it ran, also when its verdict lands
    after the call returned (``project_settled_skill_review``); the record's history keeps every answer."""
    import time

    from ouroboros.skill_review_runner import read_review_job
    from ouroboros.tools import review_collection

    door = skill_door
    door.pool(pool_seat("review-s", "fake-review=fake-small", kind="agent_session", access="readonly"))
    posts = _engine(tmp_path, monkeypatch, witnessed=True)
    first = door.client.post(URL, json={}).json()
    record_id, content_hash = first["record_id"], first["content_hash"]
    j1 = read_review_job(door.drive, "weather")
    # Its two API seats answered (neither reported a model: one identity); its session run stopped on a witnessed harness.
    assert {e["kind"] for e in first["executions"]} == {"api", "harness"} and len(posts) == 1, first
    [offer] = _card_row(door, record_id)["continuable_seats"]
    if ending == "late":  # the call returns while its seat still answers; the job lands the settled record later
        collect = review_collection.collect_change
        monkeypatch.setattr(review_collection, "collect_change", lambda *a, **kw: {**collect(*a, **kw), "state": "pending"})
    continued = door.client.post(URL, json={"review_reference": {"record_id": record_id, "content_hash": content_hash},
                                            "continue_seats": [{k: offer[k] for k in ("seat_id", "operation_id")}]}).json()
    deadline = time.monotonic() + 30
    while not (j2 := read_review_job(door.drive, "weather")).get("finished_at") and time.monotonic() < deadline:
        time.sleep(0.05)
    assert j2["job_id"] not in {"", j1["job_id"]} and j2["record_id"] == record_id and len(posts) == 2, (j2, continued)
    assert [e["kind"] for e in j2["executions"]] == ["harness"], j2["executions"]
    if ending == "synchronous":
        assert continued["status"] == "clean" and continued["executions"] == j2["executions"], continued
    current = next(skill for skill in door.client.get("/api/extensions").json()["skills"]
                   if skill["name"] == "weather")["skill_review"]["current"]
    assert current["job_id"] == j2["job_id"] and current["executions"] == j2["executions"], current
    record = review_ledger.load_record(door.drive, record_id)
    assert {row["seat_id"]: row["status"] for row in record["rows"]} == {
        "review-1": "responded", "review-2": "responded", "review-s": "responded"}, record["rows"]
    assert {e["kind"] for e in _card_row(door, record_id)["executions"]} == {"api", "harness"}


def test_skills_post_joins_a_live_worker_and_reports_changed_files(skill_door):
    import os
    from ouroboros import skill_review_runner as runner
    from ouroboros.skill_loader import find_skill
    from ouroboros.utils import utc_now_iso
    from tests.test_client_contract_bindings import assert_bound

    door = skill_door
    skill = find_skill(door.drive, "weather", repo_path="")
    digest = skill.content_hash
    path = runner.review_job_state_path(door.drive, "weather")
    now = utc_now_iso()
    runner._write_review_job(path, {"status": "running", "pid": os.getppid(), "job_id": "worker-job",
                                   "started_at": now, "content_hash": digest, "last_heartbeat_at": now})
    before = path.read_bytes()
    response = door.client.post(URL, json={})
    assert response.status_code == 200 and response.json()["job_id"] == "worker-job"
    assert "record_id" not in response.json()
    route = "POST /api/skills/{skill}/review"
    assert assert_bound(route, response) == "SkillReviewResponse"
    (skill.skill_dir / "new.txt").write_text("new revision", encoding="utf-8")
    response = door.client.post(URL, json={})
    assert response.status_code == 409 and assert_bound(route, response) == "SkillReviewResponse"
    busy = response.json()
    assert busy["code"] == "skill_review_busy" and not door.transport.attempts
    assert busy["error"] == "Review these files after the current review ends."
    assert busy["busy_content_hash"] == digest and busy["content_hash"] != digest
    assert not busy.get("job_id") and path.read_bytes() == before
    expired = runner.read_review_job(door.drive, "weather")
    runner._write_review_job(path, {**expired, "last_heartbeat_at": "2000-01-01T00:00:00+00:00"})
    response = door.client.post(URL, json={})
    assert response.status_code == 200
    retried = response.json()
    assert retried["status"] == "clean" and retried["job_id"] != "worker-job"
    assert retried["content_hash"] == busy["content_hash"] and door.transport.attempts
