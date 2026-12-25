"""Credit consent at delegated and reviewer session sends, over an offline control API."""

import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import (
    claudexor_credits,
    claudexor_daemon,
    delegate_collection,
    delegate_registration_policy,
    install_identity,
    review_continuation,
)
from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros import usage_accounting as ua
from ouroboros.cancel_intents import request_cancel
from ouroboros.config import CLAUDEXOR_PROTOCOL_MAJOR
from ouroboros.delegate_interactions import _delegate_answer
from ouroboros.delegate_invocation import HANDOFF_ENTERED, HANDOFF_UNSENT
from ouroboros.gateways import claudexor_metadata as gateway_metadata
from ouroboros.gateways import claudexor_start_claims as claim_wire
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable, DaemonEndpoint
from ouroboros.observability import persist_call
from ouroboros.owner_pause import install_fence, launch_lock, release_fence, review_episode
from ouroboros.review_custody import _worker_exception_operation_state, retryable_review_exception
from ouroboros.review_cycles import paid_review_pool
from ouroboros.review_dispatch import ReviewPaidStamp, review_operation_binding, review_reconciliation_identity
from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
from ouroboros.review_session_preparation import review_first_start_window
from ouroboros.review_state import CommitAttemptRecord, _utc_now, mark_review_attempt_paid, update_state
from ouroboros.subagent_runtime import exact_start
from ouroboros.subagents import DelegationRoute
from ouroboros.task_results import write_task_result
from tests._delegated_transport_shared import _delegating_ctx, _transport_snapshot
from tests._review_session_route_shared import _agent_request, _agent_slot, _terminal_detail
from tests.fixtures_usage_store import _settle, data_root  # noqa: F401
from tests.test_delegate_engine_claims import BASE as CLAIM_BASE
from tests.test_delegate_engine_claims import ClaimEngine

CODEX = "codex"
MODEL = "weak-model"
CREDIT = "/v2/account-credits"
THREAD = "/v2/threads/thread-credit"
TURN = THREAD + "/turns"
RUNS = "/v2/runs"
STORE = "credit-fixture-store"
ACCOUNT = {"harnessId": CODEX, "profileId": "account-a", "mode": "native_credits", "payerId": "payer-a",
           "payerLabel": "Synthetic A", "enabled": True, "revision": "revision-a", "eligible": True, "reason": None}
CREDIT_OPERATIONS = [{"method": method, "path": CREDIT} for method in ("GET", "PATCH")]
QUESTIONS = [{"id": "q1", "kind": "text", "prompt": "Which file?", "options": [], "allow_text": True}]


def _wire_identity(body):
    # CX hashes parsed JSON with recursively sorted object keys. Require an exact wire shape here,
    # without its schema defaults or the Python equality of e.g. True and 1.
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


class Engine:
    """Only the engine side is synthetic; starts, lookups and readers use the real HTTP gateway."""

    def __init__(self, root):
        self.root = root
        self.repo = root / "repo"
        self.repo.mkdir()
        self.catalog = [*CREDIT_OPERATIONS, {"method": "POST", "path": "/v2/threads/:id/turns/lookup"},
                        {"method": "POST", "path": RUNS + "/lookup"}]
        self.accounts = [dict(ACCOUNT)]
        self.credit_read_error = False
        self.credit_reads = []
        self.posts, self.lookups, self.turns = [], [], []
        self.starts, self.runs = {}, {}
        self.lose_next_reply = self.hide_accepted = self.stop_next_run = False
        self.engine_ref = None
        self.unreached = None  # the error that ends the next creating POST before this engine receives anything
        self.before_post = self.on_credit_read = lambda: None

    def _start(self, request, body):
        key, path = request.headers["Idempotency-Key"], request.url.path
        self.posts.append((path, key, body))
        saved = custody.invocation_record(self.root, key)
        assert saved and saved["state"] == "pending", "the wire key must name a durable START before send"
        self.before_post()
        if saved.get("operation_id", "").startswith(review_continuation.PREFIX):
            assert saved["handoff"] == HANDOFF_ENTERED, "the worker must wait for the checked handoff"
        assert key not in self.starts, "a second creating POST reached the engine"
        rid = f"run-{len(self.starts) + 1}"
        handle = {"runId": rid}
        if path == TURN:
            handle["turnId"] = f"turn-{len(self.turns) + 1}"
            self.turns.append({"id": handle["turnId"], "runId": rid})
        self.starts[key] = (path, _wire_identity(body), handle)
        state = "failed" if self.stop_next_run else "succeeded"
        detail = _terminal_detail('{"findings": []}', state=state, model=MODEL)
        detail["summary"].update(runId=rid, effectiveAccess=body["access"])
        if self.stop_next_run:
            detail["summary"]["resumable"] = {"cause": "pool_exhausted", "carriers": ["auto"]}
            self.stop_next_run = False
        if body["mode"] == "plan":
            detail.update(planQuestions=QUESTIONS, planReadiness={"state": "needs_answers", "questionCount": 1})
        self.runs[rid] = detail
        if self.lose_next_reply:
            self.lose_next_reply = False
            raise httpx.ReadTimeout("lost reply after acceptance", request=request)
        return httpx.Response(200, json=handle)

    def serve(self, request):
        method, path = request.method, request.url.path
        if (method, path) == ("POST", "/v2/handshake"):
            assert request.headers["x-claudexor-store-identity"] == "1"
            payload = {"compatible": True, "protocolMajor": CLAUDEXOR_PROTOCOL_MAJOR,
                       "engine": {"version": "99.0.0"}, "storeId": STORE}
        elif (method, path) == ("GET", "/v2/operations"):
            payload = {"operations": self.catalog}
        elif (method, path) == ("GET", CREDIT):
            params = dict(request.url.params)
            self.credit_reads.append(params)
            self.on_credit_read()
            if self.credit_read_error:
                return httpx.Response(403, json={"code": "credit_read_refused"})
            payload = {"client": params["client"], "accounts": self.accounts}
        elif (method, path) == ("GET", "/v2/agent-capabilities"):
            payload = {"modes": ["ask", "plan", "agent"], "harnesses": [
                {"id": harness, "enabled": True, "status": "ok", "accessProfilesSupported": ["readonly"]}
                for harness in (CODEX, "claude")]}
        elif (method, path) == ("GET", "/v2/quota"):
            payload = {"snapshots": [], "absences": []}
        elif (method, path) == ("GET", "/v2/projects"):
            payload = {"projects": [{"id": "proj-existing", "root": str(self.repo)}]}
        elif (method, path) == ("POST", "/v2/projects"):
            assert json.loads(request.content)["root"] == str(self.repo)
            payload = {"id": "proj-existing", "root": str(self.repo), "created": False}
        elif (method, path) == ("POST", "/v2/threads"):
            payload = {"id": "thread-credit"}
        elif (method, path) == ("GET", THREAD):
            payload = {"thread": {"id": "thread-credit", "repoRoot": str(self.repo),
                                  "headRunId": self.turns[-1]["runId"] if self.turns else ""}, "turns": self.turns}
        elif method == "POST" and path in (RUNS, TURN):
            if self.unreached is not None:
                failure, self.unreached = self.unreached, None
                raise failure
            return self._start(request, json.loads(request.content))
        elif method == "POST" and path in (RUNS + "/lookup", TURN + "/lookup"):
            key = request.headers["Idempotency-Key"]
            body = json.loads(request.content)
            self.lookups.append((path, key, _wire_identity(body)))
            if self.hide_accepted or key not in self.starts:
                payload = {"status": "not_found", "storeId": STORE}
            else:
                start_path, original, handle = self.starts[key]
                if (path, _wire_identity(body)) != (start_path + "/lookup", original):
                    return httpx.Response(409, json={"code": "idempotency_conflict"})
                payload = {"status": "found", "storeId": STORE,
                           "handle": {**handle, "jobId": handle["runId"], "state": "succeeded"}}
        elif method == "GET" and path.startswith("/v2/runs/"):
            rid, _, artifact = path.removeprefix("/v2/runs/").partition("/artifacts/")
            assert rid in self.runs, path
            if artifact == "final/plan.md":
                return httpx.Response(200, text="# Frozen plan\nChoose a file.\n")
            if artifact == "final/questions.json":
                return httpx.Response(200, json={"parse": "found", "questions": QUESTIONS})
            if artifact:
                return httpx.Response(404, json={"code": "artifact_not_found"})
            payload = self.runs[rid]
        else:
            raise AssertionError(f"unexpected control operation {method} {path}")
        return httpx.Response(200, json=payload)


@pytest.fixture
def engine(data_root, monkeypatch):  # noqa: F811
    fake = Engine(data_root)
    descriptor = data_root / "control-api.json"
    descriptor.write_text("{}", encoding="utf-8")
    endpoint = DaemonEndpoint("127.0.0.1", 1, "synthetic", str(descriptor), gateway_metadata.descriptor_stamp(descriptor))
    with ExitStack() as stack:
        stack.enter_context(install_identity.acting_as(data_root))
        install_identity.initialize_install()
        assert claudexor_credits.credit_client().startswith("ouroboros-")
        # Each caller may close its gateway. No instance or class-level session state is reused.
        def gateway(*, timeout_sec=None, **_kw):
            gw = ClaudexorGateway(endpoint)
            headers = dict(gw._client.headers)
            gw.close()
            gw._client = stack.enter_context(httpx.Client(
                base_url="http://127.0.0.1:1", headers=headers, transport=httpx.MockTransport(fake.serve)))
            gw.engine_ref = fake.engine_ref
            gw.handshake(timeout_sec=timeout_sec)
            return gw

        monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", gateway)
        monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", gateway)
        # Do not clear another test's state or leave this module's custody cache behind.
        monkeypatch.setattr(custody, "_CUSTODY", {})
        monkeypatch.setattr(delegate_registration_policy, "_CREATED_REPORTED", {})
        fake.gateway = gateway
        yield fake


class CreditClaimEngine(ClaimEngine):
    def __init__(self, root):
        super().__init__(root)
        self.accounts, self.credit_reads = [dict(ACCOUNT)], []
        self.report_consumed = False

    def __call__(self, request):
        path = request.url.path
        if path == "/v2/operations":
            return httpx.Response(200, json={"operations": [*CREDIT_OPERATIONS, *(
                {"method": method, "path": route} for method, route in claim_wire.ROUTES)]})
        if path == CREDIT:
            self.credit_reads.append(request.url.params["client"])
            return httpx.Response(200, json={"client": self.credit_reads[-1], "accounts": self.accounts})
        if path == "/v2/agent-capabilities":
            return httpx.Response(200, json={"harnesses": [
                {"id": CODEX, "enabled": True, "status": "ok", "accessProfilesSupported": ["readonly"]}]})
        response = super().__call__(request)
        if self.report_consumed and path == CLAIM_BASE + "/runs":
            # Model an accepted run already recorded on this claim when issue returns.
            key = request.headers["Idempotency-Key"]
            row = self.pending[key]
            row["job"] = self.accept(key, row["body"], state="succeeded")
            return httpx.Response(200, json={**response.json(), "state": "consumed"})
        return response


def _approval(revision="revision-a"):
    return {"client": claudexor_credits.credit_client(), "revisions": [revision]}


def _scope(engine, task_id):
    write_task_result(engine.root, "t-root", "running", root_task_id="t-root")
    parent = "t-root" if task_id != "t-root" else ""
    if parent:
        write_task_result(engine.root, task_id, "running", root_task_id="t-root", parent_task_id=parent)
    return ua.usage_scope(ua.UsageScope(drive_root=engine.root, task_id=task_id, root_task_id="t-root",
                                        parent_task_id=parent))


def _delegate(ctx, *, model=MODEL, harness=CODEX, profile="", mode="ask", **options):
    snapshot = _transport_snapshot(DelegationRoute(harness, model, profile_id=profile), "readonly")
    return json.loads(exact_start(ctx, "Read the README", {"snapshot": snapshot, "mode": mode, **options}).text)


def _assert_send(engine, post, *, path, token, approval):
    sent_path, key, sent = post
    assert (sent_path, key) == (path, token)
    saved = custody.invocation_record(engine.root, key)["request"]
    assert saved["authPreference"] == sent["authPreference"] == "subscription"
    if approval is None:
        assert "creditApproval" not in saved and "creditApproval" not in sent
    else:
        assert saved["creditApproval"] == sent["creditApproval"] == approval
    assert saved["prompt"] == sent["prompt"]
    if path == TURN:
        assert saved["_thread_id"] == "thread-credit"
        assert "scope" not in sent and "_thread_id" not in sent
    return saved, sent


@pytest.mark.parametrize("case", ["admitted", "old-engine", "grant-off", "payer-changed", "remote-engine", "claude"])
def test_delegated_start_carries_only_a_current_native_grant(engine, case):
    if case == "old-engine":
        engine.catalog.remove(CREDIT_OPERATIONS[1])
    if case == "grant-off":
        engine.accounts[0].update(enabled=False, revision="revision-revoked", eligible=False, reason="disabled")
    if case == "payer-changed":
        engine.accounts[0].update(eligible=False, reason="payer_changed")
    if case == "remote-engine":
        # A nonlocal gateway, without connecting to any remote computer.
        engine.engine_ref = {"kind": "remote", "connection": "synthetic"}
    ctx = _delegating_ctx(engine.root, acting=False)
    with _scope(engine, ctx.task_id):
        result = _delegate(ctx, harness="claude" if case == "claude" else CODEX)
    assert result["status"] == "started", result
    [post] = engine.posts
    _assert_send(engine, post, path="/v2/runs", token=result["invocation_id"],
                 approval=_approval() if case == "admitted" else None)
    assert engine.credit_reads == ([{"client": _approval()["client"], "model": MODEL}]
                                   if case in {"admitted", "grant-off", "payer-changed"} else [])


def test_delegated_start_matches_the_pinned_account_only(engine):
    engine.accounts.append({**ACCOUNT, "profileId": "account-b", "payerId": "payer-b", "revision": "revision-b"})
    ctx = _delegating_ctx(engine.root, acting=False)
    with _scope(engine, ctx.task_id):
        result = _delegate(ctx, profile="account-b")
    assert result["status"] == "started", result
    [post] = engine.posts
    saved, sent = _assert_send(engine, post, path="/v2/runs", token=result["invocation_id"], approval=_approval("revision-b"))
    assert saved["credentialProfileId"] == sent["credentialProfileId"] == "account-b"


@pytest.mark.parametrize("case", ["narrowed", "late-disabled", "late-failed", "unbounded"])
def test_delegated_start_freezes_one_final_cap_after_credit_preparation(engine, monkeypatch, case):
    from ouroboros import deadline_utils

    ctx = _delegating_ctx(engine.root, acting=False)
    clock = [deadline_utils.utc_now()]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: clock[0])
    if case != "unbounded":
        ctx.task_metadata["deadline_at"] = (clock[0] + timedelta(seconds=30)).isoformat()
    if case == "late-disabled":
        engine.accounts[0].update(enabled=False, eligible=False, reason="disabled")
    engine.credit_read_error = case == "late-failed"

    def read_credit():
        clock[0] += timedelta(seconds=29.5 if case.startswith("late-") else 2)

    engine.on_credit_read = read_credit
    with _scope(engine, ctx.task_id):
        result = _delegate(ctx, max_seconds=None if case == "unbounded" else 30)
    assert len(engine.credit_reads) == 1
    if case.startswith("late-"):
        assert result["reason"] == "task_deadline_too_close" and result["definitely_unrun"]
        assert not engine.posts and not engine.lookups
        return
    assert result["status"] == "started", result
    [post] = engine.posts
    token = result["invocation_id"]
    saved, wire = _assert_send(engine, post, path=RUNS, token=token, approval=_approval())
    start, run = custody.invocation_record(engine.root, token), current.run(engine.root, result["run_id"])
    rows, _ = custody.rows_after(custody.event_log_path(engine.root), 0)
    [started] = [row for row in rows if row["type"] == custody.STARTED and row.get("invocation_id") == token]
    seconds, basis = ((0, "unbounded") if case == "unbounded" else (27, "requested_clamped_by_deadline"))
    assert result["max_seconds"] == start["max_seconds"] == started["max_seconds"] == run.max_seconds == seconds
    assert result["max_seconds_basis"] == start["max_seconds_basis"] == started["max_seconds_basis"] == basis
    if seconds:
        assert saved["maxSeconds"] == wire["maxSeconds"] == seconds
    else:
        assert "maxSeconds" not in saved and "maxSeconds" not in wire


@pytest.mark.parametrize("case", ["still-fits", "rounding-tick", "narrower-cap", "expired", "stop", "pause"])
def test_delegated_credit_start_checks_controls_again_after_final_money_read(engine, monkeypatch, case):
    from ouroboros import claudexor_credit_dispatch, deadline_utils
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import task_model_wait_scope

    ctx = _delegating_ctx(engine.root, acting=False)
    clock = [deadline_utils.utc_now()]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: clock[0])
    ctx.task_metadata["deadline_at"] = (clock[0] + timedelta(seconds=30)).isoformat()
    money = claudexor_credit_dispatch.paid_dispatch_allowed
    at_final = []

    def money_with_late_change(tool_ctx):
        allowed = money(tool_ctx)
        pending = [row for row in custody.pending_invocations(engine.root) if row["task_id"] == ctx.task_id]
        if pending:  # the earlier grant's money read precedes START_REQUESTED
            [row] = pending
            saved = custody.invocation_record(engine.root, row["invocation_id"])
            assert allowed and saved["request"]["creditApproval"] == _approval()
            at_final.append(row["invocation_id"])
            if case == "stop":
                request_cancel(engine.root, ctx.task_id, reason="owner stop", source="owner", requested_by="owner")
            elif case == "pause":
                install_fence(engine.root, "t-root", request_id="late-pause")
            else:
                clock[0] += timedelta(seconds={"expired": 31, "rounding-tick": 0.001}.get(case, 2))
        return allowed

    monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", money_with_late_change)
    with _scope(engine, ctx.task_id), task_model_wait_scope(
            task={"id": ctx.task_id, "root_task_id": "t-root", "_attempt": 1},
            drive_root=engine.root, event_queue=None, worker_slot_held=False):
        if case == "stop":
            with pytest.raises(PhysicalDispatchInterrupted) as refused:
                _delegate(ctx, max_seconds=10)
            assert refused.value.control_reason == "cancelled"
        else:
            result = _delegate(ctx, max_seconds=30 if case in {"narrower-cap", "rounding-tick"} else 10)

    [token] = at_final
    assert not engine.lookups
    saved = custody.invocation_record(engine.root, token)
    if case in {"still-fits", "rounding-tick"}:
        assert result["status"] == "started" and result["invocation_id"] == token
        assert result["max_seconds"] == saved["request"]["maxSeconds"] == (10 if case == "still-fits" else 29)
        [post] = engine.posts
        _assert_send(engine, post, path=RUNS, token=token, approval=_approval())
    else:
        assert engine.posts == [] and saved["state"] == "failed_definite"
        assert saved["request"]["maxSeconds"] == (29 if case == "narrower-cap" else 10)
        if case != "stop":
            assert result["definitely_unrun"] and not result.get("pending_invocation_id"), result
            reasons = {"narrower-cap": "task_start_cap_changed", "expired": "task_deadline_too_close", "pause": "owner_pause"}
            assert result["reason"] == reasons[case]


@pytest.mark.parametrize("case", ["still-fits", "narrower-cap", "expired", "stop", "pause", "budget"])
def test_delegated_credit_start_rechecks_money_after_launch_contention(engine, monkeypatch, case):
    from ouroboros import claudexor_credit_dispatch, deadline_utils, queue_observation
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import task_model_wait_scope

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    ctx = _delegating_ctx(engine.root, acting=False)
    clock = [deadline_utils.utc_now()]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: clock[0])
    ctx.task_metadata["deadline_at"] = (clock[0] + timedelta(seconds=30)).isoformat()
    money = claudexor_credit_dispatch.paid_dispatch_allowed
    final_reads, waits = [], []

    with ExitStack() as held:
        def read_money(tool_ctx):
            allowed = money(tool_ctx)
            pending = [row for row in custody.pending_invocations(engine.root) if row["task_id"] == ctx.task_id]
            if pending:  # the first grant read runs before START_REQUESTED
                [row] = pending
                final_reads.append((row["invocation_id"], allowed))
                if len(final_reads) == 1:
                    held.enter_context(launch_lock(engine.root, "t-root", wait=False))
            return allowed

        def clear_contention(_seconds):
            assert not waits and not engine.posts and not engine.lookups
            waits.append(True)
            held.close()
            if case == "stop":
                request_cancel(engine.root, ctx.task_id, reason="owner stop", source="owner", requested_by="owner")
            elif case == "pause":
                install_fence(engine.root, "t-root", request_id="pause-during-launch-contention")
            elif case == "budget":
                ua.record_subscription_session("previous", drive_root=engine.root, route="claudexor:codex",
                                               task_id="t-root", root_task_id="t-root", spend_usd=2.0)
            else:
                clock[0] += timedelta(seconds={"narrower-cap": 2, "expired": 31}.get(case, 0.25))

        monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", read_money)
        monkeypatch.setattr(queue_observation, "_sleep", clear_contention)
        with _scope(engine, ctx.task_id), task_model_wait_scope(
                task={"id": ctx.task_id, "root_task_id": "t-root", "_attempt": 1},
                drive_root=engine.root, event_queue=None, worker_slot_held=False):
            seconds = 30 if case == "narrower-cap" else 10
            if case == "stop":
                with pytest.raises(PhysicalDispatchInterrupted) as refused:
                    _delegate(ctx, max_seconds=seconds)
                assert refused.value.control_reason == "cancelled"
            else:
                result = _delegate(ctx, max_seconds=seconds)

    assert waits == [True] and len(engine.credit_reads) == 1 and not engine.lookups
    token = final_reads[0][0]
    assert final_reads == [(token, True), (token, case != "budget")]
    rows, _ = custody.rows_after(custody.event_log_path(engine.root), 0)
    events = [row["type"] for row in rows if row.get("invocation_id") == token]
    assert events.count(custody.START_REQUESTED) == 1
    saved = custody.invocation_record(engine.root, token)
    assert saved["request"]["maxSeconds"] == (29 if case == "narrower-cap" else 10)
    if case == "still-fits":
        assert result["status"] == "started" and result["invocation_id"] == token
        [post] = engine.posts
        _assert_send(engine, post, path=RUNS, token=token, approval=_approval())
        assert post[2]["maxSeconds"] == 10
    else:
        assert not engine.posts and saved["state"] == "failed_definite"
        assert events.count(custody.START_UNSENT) == 1
        if case != "stop":
            reasons = {"narrower-cap": "task_start_cap_changed", "expired": "task_deadline_too_close",
                       "pause": "owner_pause", "budget": "credit_dispatch_not_admitted"}
            assert result["reason"] == reasons[case] and result["definitely_unrun"], result
            assert not result.get("pending_invocation_id")


@pytest.mark.parametrize("failure", ["lock-contention", "store-busy"])
def test_delegated_credit_start_closes_a_preworker_refusal_when_custody_recovers(engine, monkeypatch, failure):
    from contextlib import contextmanager

    from ouroboros import delegate_resume, store

    ctx = _delegating_ctx(engine.root, acting=False)
    admit = delegate_resume._admit_start
    attempts = []

    @contextmanager
    def admit_after_one_busy_read(root, member, iid):
        attempts.append(iid)
        if len(attempts) == 1:
            def busy(*_args, **_kwargs):
                if failure == "lock-contention":
                    raise custody.ActorDecisionLockUnavailable({"reason": "contention"}, 20)
                raise store.StoreBusy("contended", reason="contention")

            with monkeypatch.context() as fault:
                owner, method = ((custody, "actor_decision_lock") if failure == "lock-contention"
                                 else (store, "open_store"))
                fault.setattr(owner, method, busy)
                with admit(root, member, iid):
                    pytest.fail("the first handoff should be refused")
        else:
            with admit(root, member, iid):
                yield

    monkeypatch.setattr(delegate_resume, "_admit_start", admit_after_one_busy_read)
    with _scope(engine, ctx.task_id):
        refused = _delegate(ctx)
        [token, closed] = attempts
        assert closed == token and refused["reason"] == delegate_resume.BUSY
        assert refused["definitely_unrun"] and not refused.get("pending_invocation_id")
        assert not engine.posts and not engine.lookups
        record = custody.invocation_record(engine.root, token)
        assert record["state"] == "failed_definite" and record["request"]["creditApproval"] == _approval()
        retry = json.loads(exact_start(ctx, "", {"retry_of": token}).text)
        assert retry["reason"] == "invocation_definitely_refused" and not engine.lookups
        fresh = _delegate(ctx)
    assert fresh["status"] == "started" and fresh["invocation_id"] != token
    [post] = engine.posts
    _assert_send(engine, post, path=RUNS, token=fresh["invocation_id"], approval=_approval())


@pytest.mark.parametrize("mode", ["ask", "plan"], ids=["run", "thread-turn"])
def test_delegated_credit_start_that_never_connected_closes_and_its_approval_goes_nowhere(engine, mode):
    ctx = _delegating_ctx(engine.root, acting=False)
    engine.unreached = httpx.ConnectTimeout("no connection")
    with _scope(engine, ctx.task_id):
        refused = _delegate(ctx, mode=mode)
        [start] = [row for row in custody.custody_rows(engine.root) if row["type"] == custody.START_REQUESTED]
        token = start["invocation_id"]
        assert (refused["reason"], refused["definitely_unrun"]) == ("daemon_unreachable", True), refused
        record = custody.invocation_record(engine.root, token)
        assert record["state"] == "failed_definite" and record["request"]["creditApproval"] == _approval()
        retry = json.loads(exact_start(ctx, "", {"retry_of": token}).text)
        assert retry["reason"] == "invocation_definitely_refused" and not engine.posts
        engine.accounts[0]["revision"] = "revision-later"
        fresh = _delegate(ctx, mode=mode)
    assert fresh["status"] == "started" and fresh["invocation_id"] != token
    [post] = engine.posts
    _assert_send(engine, post, path=TURN if mode == "plan" else RUNS, token=fresh["invocation_id"],
                 approval=_approval("revision-later"))


def test_delegated_start_stays_subscription_only_when_known_spend_reaches_budget(engine, monkeypatch):
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    ctx = _delegating_ctx(engine.root, acting=False)
    with _scope(engine, ctx.task_id):
        _settle(engine.root, cost=2, cost_final=True, task_id="earlier", root_task_id="t-root")
        result = _delegate(ctx)
    assert result["status"] == "started", result
    [post] = engine.posts
    assert engine.credit_reads
    _assert_send(engine, post, path="/v2/runs", token=result["invocation_id"], approval=None)


def test_addressed_plan_answer_sends_a_new_turn_with_its_own_credit_revision(engine):
    ctx = _delegating_ctx(engine.root, acting=False)
    with _scope(engine, ctx.task_id):
        first = _delegate(ctx, mode="plan")
        assert first["status"] == "started", first
        rid = first["run_id"]
        [first_post] = engine.posts
        _assert_send(engine, first_post, path=TURN, token=first["invocation_id"], approval=_approval())
        with engine.gateway() as gateway:
            result = delegate_collection.collect_terminal(engine.root, rid, detail=gateway.get_run(rid), gateway=gateway)
        assert result["status"] == "collected", result
        entry = current.run(engine.root, rid)
        plan = delegate_collection.retained_payload(engine.root, entry)["plan"]
        args = {"answers": [{"question_id": "q1", "free_text": "README.md"}]}
        engine.accounts[0]["revision"] = "revision-answer"
        wrong = _delegate_answer(ctx, rid, reply_to={**plan["reply_to"], "question_ids": ["wrong"]}, **args)
        assert json.loads(wrong.text)["reason"] == "reply_to_mismatch"
        assert engine.posts == [first_post]  # a wrong question cannot create a paid answer turn
        engine.unreached = httpx.ConnectTimeout("no connection")
        unsent = json.loads(_delegate_answer(ctx, rid, reply_to=plan["reply_to"], **args).text)
        assert unsent["definitely_unrun"] and engine.posts == [first_post], unsent  # the plan stands, still unanswered
        answer = json.loads(_delegate_answer(ctx, rid, reply_to=plan["reply_to"], **args).text)
    assert answer["status"] == "started", answer
    assert answer["invocation_id"] != first["invocation_id"]
    _, answer_post = engine.posts
    saved, sent = _assert_send(engine, answer_post, path=TURN, token=answer["invocation_id"],
                               approval=_approval("revision-answer"))
    assert saved["answersPlanRunId"] == sent["answersPlanRunId"] == rid
    assert sent["mode"] == "plan" and sent["access"] == "readonly" and "README.md" in sent["prompt"]


def _review(engine, invocation, prompt="review this"):
    return run_delegated_review_session(invocation=invocation, prompt=prompt, root=str(engine.repo), custody_drive=engine.root)


def _review_invocation(*, threaded=True):
    return SessionInvocation(task_id="t-review", surface="plan_review" if threaded else "skill_review",
                             slot_id="scope_slot_1", timeout_sec=30,
                             use_thread=threaded, session_route=DelegationRoute(CODEX, MODEL), operation_id="old-review")


def _review_wave(engine, *, during_stamp=None, after_stamp=None):
    """Use the attempt store and the same once-only paid callback a counted wave binds."""
    tool = "review_skill"
    coords = dict(repo_key=str(engine.repo), tool_name=tool, task_id="t-review", attempt=1, review_retry_key="review-key")
    row = CommitAttemptRecord(ts=_utc_now(), commit_message="", status="reviewing", root_task_id="t-root", **coords)
    update_state(engine.root, lambda state: state.record_attempt(row))
    ctx = SimpleNamespace(drive_root=engine.root, task_id="t-review")

    def stamp():
        if during_stamp:
            during_stamp()
        mark_review_attempt_paid(engine.root, **coords)
        if after_stamp:
            after_stamp()

    return ReviewPaidStamp(stamp, fail_closed=True), lambda: paid_review_pool(ctx, "t-root", tool)[0]


@pytest.mark.parametrize("change", ["admitted", "late-budget", "withdrawn"])
def test_fresh_review_claim_prices_only_creating_handoff(engine, monkeypatch, change):
    from ouroboros import execution_domain
    from ouroboros.delegate_invocation import CLAIM, CLAIM_RETURNED

    claimed = CreditClaimEngine(engine.root)
    review = SimpleNamespace(root=engine.root, repo=engine.root)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: ({}, claimed.gateway()))
    stamp, waves = _review_wave(review)
    state = {}
    invocation = replace(_review_invocation(threaded=False), retry_state=state, dispatch_stamp=stamp)

    def after_issue(key):
        assert custody.invocation_record(engine.root, key)["request"]["creditApproval"] == _approval()
        assert not claimed.creates and not stamp.fired and waves() == 0
        if change == "late-budget":
            monkeypatch.setenv("TOTAL_BUDGET", "1")
        elif change == "withdrawn":
            claimed.accounts.clear()

    def accept(key, body):
        assert stamp.fired and waves() == 1
        assert body["creditApproval"] == _approval()
        job = claimed.pending[key]["job"] = claimed.accept(key, body, state="succeeded")
        return httpx.Response(200, json={**claimed._handle(job), "storeId": claimed.store})

    claimed.after_issue, claimed.before_create_reply = after_issue, accept
    with _scope(engine, invocation.task_id):
        if change == "late-budget":
            _settle(engine.root, cost=2, cost_final=True, task_id="earlier", root_task_id="t-root")
        if change == "admitted":
            result = _review(review, invocation)
            assert result["custody_durable"] and result["spend"] == 0.25
            assert len(claimed.creates) == 1 and waves() == 1
        else:
            with pytest.raises(ReviewRouteUnavailable) as refused:
                _review(review, invocation)
            assert refused.value.code == "credit_dispatch_not_admitted"
            assert not claimed.creates and not stamp.fired and waves() == 0
            start = custody.invocation_record(engine.root, state["pending_invocation_id"])
            assert start["state"] == "pending" and start[CLAIM_RETURNED] is True and start[CLAIM]
    assert not claimed.lookups and not claimed.settle_requests


@pytest.mark.parametrize("change", ["still-fits", "stop", "pause-resume", "window-shorter", "window-ended",
                                   "window-at-final-admission", "stop-at-final-admission",
                                   "budget-at-final-admission", "clear-at-final-admission"])
def test_fresh_review_claim_rechecks_controls_after_paid_stamp(engine, monkeypatch, change):
    from ouroboros import execution_domain, queue_observation
    from ouroboros.delegate_invocation import CLAIM, CLAIM_RETURNED
    from ouroboros.owner_pause import episode_armed

    claimed = CreditClaimEngine(engine.root)
    review = SimpleNamespace(root=engine.root, repo=engine.root)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: ({}, claimed.gateway()))
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    contended = change.endswith("-at-final-admission")
    admitted = change in {"still-fits", "clear-at-final-admission"}
    clock, stamps, waits = [100.0], [], []

    def release_after_contention(_seconds):
        assert contended and not waits and not claimed.creates
        assert not episode_armed(episode) and stamp.fired
        waits.append(True)
        final_lock.close()
        if change == "window-at-final-admission":
            clock[0] += 2.0  # Only this case makes the frozen 29 s cap exceed the remaining window.
        elif change == "stop-at-final-admission":
            request_cancel(engine.root, invocation.task_id, reason="owner stop", source="owner", requested_by="owner")
        elif change == "budget-at-final-admission":
            ua.record_subscription_session("settled-during-launch", drive_root=engine.root, route="claudexor:codex",
                                           task_id="t-root", root_task_id="t-root", spend_usd=2.0)

    def after_stamp():
        [token] = claimed.pending
        start = custody.invocation_record(engine.root, token)
        assert start[CLAIM] and start["request"]["maxSeconds"] == 29 and waves() == 1
        with launch_lock(engine.root, "t-root", wait=False):
            assert not episode_armed(episode) and not claimed.creates
        stamps.append((token, start[CLAIM]))
        if change == "stop":
            request_cancel(engine.root, invocation.task_id)
        elif change == "pause-resume":
            install_fence(engine.root, "t-root", request_id="pause-during-claim-stamp")
            release_fence(engine.root, "t-root", reason="test-resume", _wake=False)
        elif contended:
            final_lock.enter_context(launch_lock(engine.root, "t-root", wait=False))
        else:
            clock[0] += {"still-fits": 0.25, "window-shorter": 2.0, "window-ended": 30.0}[change]

    stamp, waves = _review_wave(review, after_stamp=after_stamp)
    retry_state = {}
    invocation = replace(_review_invocation(threaded=False), retry_state=retry_state, dispatch_stamp=stamp)

    def accept(key, body):
        assert episode_armed(episode) and stamp.fired and [token for token, _ in stamps] == [key]
        assert body["creditApproval"] == _approval() and body["maxSeconds"] == 29
        job = claimed.pending[key]["job"] = claimed.accept(key, body, state="succeeded")
        return httpx.Response(200, json={**claimed._handle(job), "storeId": claimed.store})

    claimed.before_create_reply = accept
    if contended:
        monkeypatch.setattr(queue_observation, "_sleep", release_after_contention)
    with (ExitStack() as final_lock, _scope(engine, invocation.task_id), review_episode("t-root") as episode,
          review_first_start_window(30.0, 100.0, lambda: clock[0])):
        if admitted:
            result = _review(review, invocation)
        else:
            with pytest.raises(ReviewRouteUnavailable) as refused:
                _review(review, invocation)

    [(token, stamped_claim)] = stamps
    start = custody.invocation_record(engine.root, token)
    assert stamp.fired and waves() == 1  # the actual durable stamp remains; it never proves a create
    assert not claimed.lookups and not claimed.settle_requests
    assert bool(waits) == contended
    if contended and change != "window-at-final-admission":
        assert clock[0] == 100.0
    if admitted:
        assert result["custody_durable"] and result["answer_read_invocation_id"] == token
        assert start["state"] == "started" and len(claimed.creates) == len(claimed.commands) == 1
        assert not retry_state
    else:
        assert refused.value.code == {
            "stop": "stopped", "stop-at-final-admission": "stopped", "pause-resume": REVIEW_START_LOOKUP_ONLY,
            "budget-at-final-admission": "credit_dispatch_not_admitted",
        }.get(change, "deadline_exhausted")
        if change == "pause-resume":
            assert str(refused.value.__cause__) == "owner_pause_before_review_launch"
        assert not episode_armed(episode) and not claimed.creates and not claimed.commands
        assert claimed.claim_requests == [CLAIM_BASE + "/runs"]
        assert start["state"] == "pending" and start[CLAIM_RETURNED] is True and start[CLAIM] == stamped_claim
        assert not start["run_id"]
        assert retry_state["pending_invocation_id"] == token and refused.value.engine_claim == "unknown"
        assert _worker_exception_operation_state(refused.value, retry_state) == "in_flight"


@contextmanager
def _hold_review_clock_in_sibling(monkeypatch, owner):
    """A second seat reads the same clock owner and holds its real lock across admission."""
    from contextvars import copy_context
    from threading import Event, Thread

    from ouroboros import model_wait

    sibling = copy_context()
    ready, release, watchdog = Event(), Event(), Event()
    reads = []
    paused_seconds = owner.paused_seconds

    def read(*args, **kwargs):
        # A pre-sleep control read may legitimately need this lock off the launch locks.
        # The old blocking admission also reaches here; let it finish so the test fails on behavior.
        if ready.is_set():
            release.set()
        return paused_seconds(*args, **kwargs)

    def hold():
        with owner.lock:
            reads.append((sibling.run(model_wait.current_model_wait),
                          sibling.run(model_wait.monotonic_now, "scope_slot_2")))
            ready.set()
            if not release.wait(10):
                watchdog.set()

    with monkeypatch.context() as patch:
        patch.setattr(owner, "paused_seconds", read)
        reader = Thread(target=hold, daemon=True)
        reader.start()
        try:
            assert ready.wait(10) and reads == [(owner, 100.0)]
            if owner.lock.acquire(blocking=False):
                owner.lock.release()
                pytest.fail("the sibling did not hold the review clock at the creating gate")
            yield
        finally:
            release.set()
            reader.join(10)
            assert not reader.is_alive() and not watchdog.is_set()


@pytest.mark.parametrize(("contention", "change"), [
    pytest.param("clock", "clear", id="clock-clear"),
    pytest.param("clock", "stop", id="clock-stop"),
    pytest.param("clock", "expired", id="clock-expired"),
    pytest.param("stop-read", "clear", id="stop-read-clear"),
    pytest.param("stop-read", "stop", id="stop-read-stop"),
    pytest.param("stop-read", "expired", id="stop-read-expired"),
    pytest.param("operation-stop-read", "clear", id="operation-stop-read-clear"),
    pytest.param("retry-alias-read", "clear", id="retry-alias-read-clear"),
    pytest.param("retry-alias-read", "stop", id="retry-alias-read-stop"),
])
def test_fresh_review_claim_retries_contention_at_creating_egress(engine, monkeypatch, contention, change):
    from ouroboros import cancel_intents, execution_domain, model_wait, owner_pause, queue_observation, task_results
    from ouroboros.delegate_invocation import CLAIM, CLAIM_RETURNED
    from ouroboros.store import StoreBusy
    from tests.test_delegate_engine_claims import _accept_one_claim

    claimed = CreditClaimEngine(engine.root)
    review = SimpleNamespace(root=engine.root, repo=engine.root)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: ({}, claimed.gateway()))
    # Only the time input is synthetic. The review callback still reads TaskModelWait's per-seat clock.
    clock = [100.0]
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(monotonic=lambda: clock[0], time=model_wait.time.time))
    stamps, arms, waits, busy_reads = [], [], [], []
    reads_in_final_probe = None

    def after_stamp():
        [token] = claimed.pending
        start = custody.invocation_record(engine.root, token)
        assert start[CLAIM] and start["request"]["maxSeconds"] == 29 and waves() == 1
        stamps.append((token, start[CLAIM]))

    stamp, waves = _review_wave(review, after_stamp=after_stamp)
    retry_state = {}
    invocation = replace(_review_invocation(threaded=False), retry_state=retry_state, dispatch_stamp=stamp)
    admit, arm, cancel_pending = owner_pause.admitted_again, owner_pause.arm_review_episode, cancel_intents.cancel_pending

    def final_gate(*, create=False, before_admission=None, before_arm=None, **kwargs):
        def account_then_hold():
            before_admission()
            if not waits:
                assert model_wait.current_model_wait() is owner
                sibling.enter_context(_hold_review_clock_in_sibling(monkeypatch, owner))

        def read_final_stop():
            nonlocal reads_in_final_probe
            reads_in_final_probe = 0
            try:
                before_arm()
            finally:
                reads_in_final_probe = None

        if create:
            assert before_admission is not None and before_arm is not None
            assert stamp.fired and not claimed.creates and not owner_pause.episode_armed(episode)
            if contention == "clock":
                return admit(create=True, before_admission=account_then_hold, before_arm=before_arm, **kwargs)
            return admit(create=True, before_admission=before_admission, before_arm=read_final_stop, **kwargs)
        return admit(create=False, before_admission=before_admission, before_arm=before_arm, **kwargs)

    def strict_stop(root, task_id, **kwargs):
        nonlocal reads_in_final_probe
        if reads_in_final_probe is not None and task_id == invocation.task_id and kwargs.get("strict") is True:
            reads_in_final_probe += 1
            # The second read is operation_stop_state's fallback after review_stop_cause reads clear.
            if not busy_reads and reads_in_final_probe == (2 if contention == "operation-stop-read" else 1):
                busy_reads.append(reads_in_final_probe)
                raise StoreBusy("test: final strict Stop read contended", reason="contention")
        return cancel_pending(root, task_id, **kwargs)

    load_task_result = task_results.load_task_result

    def strict_alias_load(root, task_id, *, strict=False, **kwargs):
        nonlocal reads_in_final_probe
        if reads_in_final_probe is not None and task_id == invocation.task_id and strict:
            reads_in_final_probe += 1
            # The first load is cancel_pending; the real alias validator wraps the second.
            if reads_in_final_probe == 2 and not busy_reads:
                busy_reads.append(reads_in_final_probe)
                raise StoreBusy("test: final strict retry-alias load contended", reason="contention")
        return load_task_result(root, task_id, strict=strict, **kwargs)

    def after_contention(_seconds):
        assert not waits and len(stamps) == 1
        assert not arms and not claimed.creates
        # Both real admission locks must already be free before anything can wait or change a decision.
        with custody.actor_decision_lock(engine.root, invocation.task_id, wait=False), launch_lock(
                engine.root, "t-root", wait=False):
            waits.append(True)
        sibling.close()
        if change == "stop":
            request_cancel(engine.root, invocation.task_id, reason="owner stop", source="owner", requested_by="owner")
        elif change == "expired":
            clock[0] += 2.0 if contention == "clock" else 30.0

    def arm_episode(source):
        armed = owner_pause.episode_armed(episode)
        arm(source)
        if not armed and owner_pause.episode_armed(episode):
            arms.append(True)

    def accept(key, body):
        assert arms == waits == [True] and body["creditApproval"] == _approval() and body["maxSeconds"] == 29
        return _accept_one_claim(claimed, key, body)

    monkeypatch.setattr(owner_pause, "admitted_again", final_gate)
    monkeypatch.setattr(owner_pause, "arm_review_episode", arm_episode)
    monkeypatch.setattr(queue_observation, "_sleep", after_contention)
    if contention == "retry-alias-read":
        monkeypatch.setattr(task_results, "load_task_result", strict_alias_load)
    elif contention != "clock":
        monkeypatch.setattr(cancel_intents, "cancel_pending", strict_stop)
    claimed.before_create_reply = accept
    with (_scope(engine, invocation.task_id), review_episode("t-root") as episode,
          model_wait.task_model_wait_scope(task={"id": invocation.task_id, "root_task_id": "t-root"},
                                           drive_root=engine.root, event_queue=None, worker_slot_held=False) as owner,
          ExitStack() as sibling,
          review_first_start_window(30.0, clock[0], lambda: model_wait.monotonic_now(invocation.slot_id))):
        if change == "clear":
            result = _review(review, invocation)
        else:
            with pytest.raises(ReviewRouteUnavailable) as refused:
                _review(review, invocation)

    [(token, stamped_claim)] = stamps
    start = custody.invocation_record(engine.root, token)
    assert waits == [True] and stamp.fired and waves() == 1
    assert busy_reads == {"clock": [], "stop-read": [1], "operation-stop-read": [2], "retry-alias-read": [2]}[contention]
    assert not claimed.lookups and not claimed.settle_requests
    if change == "clear":
        assert claimed.claim_requests == [CLAIM_BASE + "/runs", claim_wire.create_path(stamped_claim)]
        assert result["custody_durable"] and result["answer_read_invocation_id"] == token and not retry_state
        assert start["state"] == "started" and len(claimed.creates) == len(claimed.commands) == len(arms) == 1
    else:
        assert claimed.claim_requests == [CLAIM_BASE + "/runs"]
        assert refused.value.code == ("stopped" if change == "stop" else "deadline_exhausted")
        assert not arms and not owner_pause.episode_armed(episode) and not claimed.creates and not claimed.commands
        assert start["state"] == "pending" and start[CLAIM_RETURNED] is True and start[CLAIM] == stamped_claim
        assert not start["run_id"] and retry_state["pending_invocation_id"] == token
        assert refused.value.engine_claim == "unknown"


def test_claimed_credit_review_observes_consumed_claim_after_grant_withdrawal(engine, monkeypatch):
    from ouroboros import execution_domain
    from ouroboros.delegate_invocation import CLAIM
    from ouroboros.review_session_custody import fresh_credit_start_matches

    claimed = CreditClaimEngine(engine.root)
    claimed.report_consumed = True
    review = SimpleNamespace(root=engine.root, repo=engine.root)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: ({}, claimed.gateway()))
    stamp, waves = _review_wave(review)
    invocation = replace(_review_invocation(threaded=False), dispatch_stamp=stamp)
    claimed.after_issue = lambda _key: claimed.accounts.clear()

    def settling(_observe):
        [token] = claimed.pending
        start = custody.invocation_record(engine.root, token)
        binding = {field: start[field] for field in ("task_id", "root_task_id", "surface", "slot_id", "operation_id")}
        assert start[CLAIM] and not fresh_credit_start_matches(start, binding)
        assert not stamp.fired and not claimed.creates

    claimed.before_settle_reply = settling
    with _scope(engine, invocation.task_id):
        result = _review(review, invocation)

    [token] = claimed.pending
    assert result["custody_durable"] and result["answer_read_invocation_id"] == token and result["spend"] == 0.25
    assert claimed.settle_requests == [(token, None)] and not claimed.creates and not claimed.lookups
    assert not stamp.fired and waves() == 0 and len(claimed.commands) == 1


@pytest.mark.parametrize("threaded", [False, True], ids=["run", "thread-turn"])
@pytest.mark.parametrize("case", ["fresh", "late-budget", "no-connection", "lost-reply"])
def test_fresh_review_has_one_durable_credit_bearing_send(engine, monkeypatch, threaded, case):
    invocation = _review_invocation(threaded=threaded)
    cell = {}
    stamp, waves = _review_wave(engine)
    invocation = replace(invocation, retry_state=cell, dispatch_stamp=stamp)
    paid_at_post = []

    def before_post():
        # The fixture receives a creating HTTP request, not just the local executor submission.
        with launch_lock(engine.root, "t-root", wait=False):
            paid_at_post.append(waves())

    engine.before_post = before_post
    with _scope(engine, invocation.task_id):
        if case == "late-budget":
            tokens = []

            def close_after_freeze(token):
                assert custody.invocation_record(engine.root, token)["request"]["creditApproval"] == _approval()
                tokens.append(token)
                monkeypatch.setenv("TOTAL_BUDGET", "1")

            _settle(engine.root, cost=2, cost_final=True, task_id="earlier", root_task_id="t-root")
            with pytest.raises(ReviewRouteUnavailable) as refused:
                _review(engine, replace(invocation, pending_invocation_checkpoint=close_after_freeze))
            assert refused.value.code == "credit_dispatch_not_admitted" and not engine.posts
            [token] = tokens
            assert custody.invocation_record(engine.root, token)["state"] == "failed_definite"
            assert _worker_exception_operation_state(refused.value, cell) == "not_dispatched"
            assert not cell and not stamp.fired and waves() == 0
            return
        if case == "no-connection":  # that start closes; what is sent below is another, under its own approval
            engine.unreached = httpx.ConnectTimeout("no connection")
            with pytest.raises(ClaudexorUnavailable) as unsent:
                _review(engine, invocation)
            [start] = [row for row in custody.custody_rows(engine.root) if row["type"] == custody.START_REQUESTED]
            saved = custody.invocation_record(engine.root, start["invocation_id"])
            assert saved["state"] == "failed_definite" and saved["request"]["creditApproval"] == _approval()
            assert _worker_exception_operation_state(unsent.value, cell) == "not_dispatched"
            assert not cell and not engine.posts and not engine.lookups and waves() == 1
        if case == "lost-reply":
            engine.lose_next_reply = engine.hide_accepted = True
            with pytest.raises(ReviewRouteUnavailable) as lost:
                _review(engine, invocation)
            assert lost.value.code == REVIEW_START_LOOKUP_ONLY and lost.value.__cause__.code == "daemon_unreachable"
            [post] = engine.posts
            path, token, sent = post
            assert cell["pending_invocation_id"] == token
            start = custody.invocation_record(engine.root, token)
            assert start["state"] == "pending" and not start.get("run_id")
            assert _worker_exception_operation_state(lost.value, cell) == "in_flight"
            assert waves() == 1
            assert not retryable_review_exception(lost.value, None)
            reads = list(engine.credit_reads)
            engine.accounts.clear()  # a revoked grant cannot prevent reading an already accepted request
            with pytest.raises(ReviewRouteUnavailable) as lookup_only:
                _review(engine, invocation)
            assert lookup_only.value.code == REVIEW_START_LOOKUP_ONLY and engine.posts == [post]
            assert cell["pending_invocation_id"] == token
            assert custody.invocation_record(engine.root, token)["state"] == "pending"
            assert not getattr(lookup_only.value, "delegated_start_attempted", False)
            engine.hide_accepted = False
            wrong = {**sent, "creditApproval": _approval("revision-other")}
            with engine.gateway() as gateway, pytest.raises(ClaudexorUnavailable) as changed:
                if threaded:
                    gateway.lookup_thread_turn("thread-credit", wrong, idempotency_key=token)
                else:
                    gateway.lookup_run(wrong, idempotency_key=token)
            assert changed.value.status_code == 409
        if case == "lost-reply":
            # Accepted work can bind on its exact key even after the fresh slot window has ended.
            with review_first_start_window(1.0, 100.0, lambda: 120.0):
                result = _review(engine, invocation)
        else:
            result = _review(engine, invocation)
        if case == "lost-reply":
            assert result["idempotent_recovery"] and engine.credit_reads == reads
            assert result["run_id"] == engine.starts[token][2]["runId"] and set(engine.runs) == {result["run_id"]}
            assert result["turn_id"] == engine.starts[token][2].get("turnId", "")
            admitted = current.run(engine.root, result["run_id"])
            assert (admitted.invocation_id, admitted.daemon_store_id) == (token, STORE)
            assert engine.lookups == [(path + "/lookup", token, _wire_identity(body)) for body in (sent, wrong, sent)]
    assert result["custody_durable"] and result["text"]
    assert paid_at_post == [1] and waves() == 1
    [post] = engine.posts
    _assert_send(engine, post, path=TURN if threaded else "/v2/runs",
                 token=result["answer_read_invocation_id"], approval=_approval())
    assert case != "no-connection" or post[1] != start["invocation_id"]


@pytest.mark.parametrize("case", ["smaller-wire-cap", "single-second", "included", "expired-enabled", "expired-disabled",
                                  "expired-failed", "unbounded"])
def test_fresh_review_measures_the_window_after_its_grant_read(engine, monkeypatch, case):
    from ouroboros import review_execution

    stamp, waves = _review_wave(engine)
    clock = [100.0]
    spent = case.startswith("expired-")
    if case in {"included", "expired-disabled"}:
        engine.accounts[0].update(enabled=False, eligible=False, reason="disabled")
    engine.credit_read_error = case == "expired-failed"

    def read_credit():
        with launch_lock(engine.root, "t-root", wait=False):
            clock[0] += 30.0 if spent else 0.25 if case == "single-second" else 2.0

    caps = {"smaller-wire-cap": 27, "single-second": 1, "included": 28}
    delays = {"smaller-wire-cap": 0.75, "single-second": 0.5}
    poll = review_execution._poll_session_terminal
    polls = []

    def poll_with_budget(gateway, custody, drive, entry, run_id, seconds):
        polls.append(seconds)
        return poll(gateway, custody, drive, entry, run_id, seconds)

    def checkpoint(token):
        assert custody.invocation_record(engine.root, token)["request"].get("maxSeconds") == caps.get(case)
        clock[0] += delays.get(case, 0)

    engine.on_credit_read = read_credit
    monkeypatch.setattr(review_execution, "_poll_session_terminal", poll_with_budget)
    invocation = replace(_review_invocation(threaded=False), dispatch_stamp=stamp)
    window = None if case == "unbounded" else 1.0 if case == "single-second" else 30.0
    invocation = replace(invocation, timeout_sec=window, pending_invocation_checkpoint=checkpoint)
    with _scope(engine, invocation.task_id), review_first_start_window(window, 100.0, lambda: clock[0]):
        if spent:
            with pytest.raises(ReviewRouteUnavailable) as refused:
                _review(engine, invocation)
            assert refused.value.code == "deadline_exhausted"
            assert not engine.posts and waves() == 0
        else:
            _review(engine, invocation)
            [post] = engine.posts
            assert waves() == 1
            assert post[2].get("maxSeconds") == caps.get(case)
            assert ("creditApproval" in post[2]) is (case != "included")
            assert polls == [{"smaller-wire-cap": 27.25, "single-second": 0.25, "included": 30.0,
                              "unbounded": float("inf")}[case]]
    assert len(engine.credit_reads) == 1


@pytest.mark.parametrize(("site", "interrupt"), [
    ("money", "pause-resume"), ("money", "stop"), ("money", "window-ended"),
    ("checkpoint", "window-shorter"), ("stamp-lock", "pause-resume"), ("stamp-lock", "window-ended"),
    ("stamp", "stop"), ("stamp", "window-ended"), ("after-stamp", "window-shorter"),
    ("after-stamp", "stop"), ("after-stamp", "window-ended"), ("after-stamp", "pause-resume"),
    ("egress-read", "window-shorter"), ("egress-read", "window-ended"),
])
def test_fresh_credit_review_still_meets_late_controls(engine, monkeypatch, interrupt, site):
    from ouroboros import claudexor_credit_dispatch

    clock, at_gate, tokens = [100.0], [], []
    first_seat = True
    original = claudexor_credit_dispatch.require_paid_dispatch

    def advance():
        with launch_lock(engine.root, "t-root", wait=False):
            assert not engine.posts
        if interrupt == "pause-resume":
            install_fence(engine.root, "t-root", request_id=f"pause-during-{site}")
            release_fence(engine.root, "t-root", reason="test-resume", _wake=False)
        elif interrupt == "stop":
            request_cancel(engine.root, invocation.task_id)
        else:
            clock[0] += 20.0 if interrupt == "window-shorter" else 30.0

    def check(request, **kwargs):
        original(request, **kwargs)
        at_gate.append(request["maxSeconds"])
        if site == "money":
            advance()

    def checkpoint(token):
        tokens.append(token)
        if site == "checkpoint":
            advance()

    def during_stamp():
        if first_seat:
            advance()

    stamp, waves = _review_wave(engine, during_stamp=during_stamp if site == "stamp" else None,
                               after_stamp=advance if site == "after-stamp" else None)
    if site == "stamp-lock":
        # Deterministically age this seat while it enters the shared in-process stamp lock.
        from contextlib import contextmanager

        @contextmanager
        def contended():
            advance()
            yield

        stamp._lock = contended()
    invocation = replace(_review_invocation(threaded=site != "money"), retry_state={}, dispatch_stamp=stamp,
                         pending_invocation_checkpoint=checkpoint)
    monkeypatch.setattr(claudexor_credit_dispatch, "require_paid_dispatch", check)
    if site == "egress-read":
        from ouroboros import review_session_custody

        read = review_session_custody.require_review_start_current

        def read_then_age(*args, **kwargs):
            read(*args, **kwargs)
            if "continuing" in kwargs:
                advance()

        monkeypatch.setattr(review_session_custody, "require_review_start_current", read_then_age)
    with (_scope(engine, invocation.task_id), review_episode("t-root"),
          review_first_start_window(30.0, 100.0, lambda: clock[0])):
        with pytest.raises(ReviewRouteUnavailable) as error:
            _review(engine, invocation)
    assert error.value.code == {"pause-resume": "owner_pause_before_review_launch", "stop": "stopped",
                                "window-ended": "deadline_exhausted", "window-shorter": "deadline_exhausted"}[interrupt]
    [token] = tokens
    start = custody.invocation_record(engine.root, token)
    assert start["state"] == "failed_definite" and start["request"]["maxSeconds"] == 29
    assert at_gate == [29] and not engine.posts and not engine.lookups and not invocation.retry_state
    # A refusal before mutation never spends a wave. An already written stamp
    # survives the refusal rather than retracting a sibling's possible dispatch.
    stamped = site in {"after-stamp", "egress-read"}
    assert stamp.fired is stamped and waves() == int(stamped)
    assert _worker_exception_operation_state(error.value, invocation.retry_state) == "not_dispatched"

    if site == "stamp" and interrupt == "window-ended":
        # The sibling retries the same stamp, but not the first seat's injected delay.
        first_seat = False
        with _scope(engine, invocation.task_id), review_first_start_window(60., clock[0], lambda: clock[0]):
            _review(engine, replace(invocation, operation_id="sibling", slot_id="scope_slot_2",
                                    pending_invocation_checkpoint=None))
        [post] = engine.posts
        assert post[2]["maxSeconds"] == 59 and stamp.fired and waves() == 1


@pytest.mark.parametrize(("site", "interruption"), [
    pytest.param("first-money", "settled-cancel", id="settled-cancel-before-stamp"),
    pytest.param("after-stamp", "settled-cancel", id="settled-cancel-before-create"),
    pytest.param("first-money", "restart", id="restart-before-stamp"),
    pytest.param("after-stamp", "restart", id="restart-before-create"),
    pytest.param("last-money", "active-stop", id="active-stop-last-money"),
    pytest.param("last-money", "settled-cancel", id="settled-cancel-last-money"),
    pytest.param("last-money", "restart", id="restart-last-money"),
    pytest.param("last-money", "clear", id="clear-last-money"),
])
def test_detached_fresh_credit_seat_checks_settled_stop_and_restart(engine, monkeypatch, site, interruption):
    import multiprocessing
    from threading import Event

    from ouroboros import claudexor_credit_dispatch, review_operation, server_restart
    from ouroboros.cancel_intents import cancel_pending

    tokens, money_reads = [], []
    invocation = _review_invocation(threaded=False)
    parent = SimpleNamespace(task_id=invocation.task_id, task={"root_task_id": "t-root"}, tool_context=None,
                             canonical_root=engine.root, author_detached=True)
    operation = review_operation.ReviewOperation(parent=parent, request=invocation, task_id=invocation.task_id,
                                                 result_root=engine.root, wait_only=True)
    restart = Event()
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)
    monkeypatch.setattr(server_restart, "DATA_DIR", engine.root)
    monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", restart)
    monkeypatch.setattr(review_operation, "_CONTROL_RECHECK_SEC", float("inf"))

    def stop():
        if interruption == "active-stop":
            request_cancel(engine.root, invocation.task_id)
        elif interruption == "settled-cancel":
            write_task_result(engine.root, invocation.task_id, "cancelled")
        else:
            restart.set()
        assert cancel_pending(engine.root, invocation.task_id, strict=True) is (interruption == "active-stop")
        assert operation.control() is None  # The observer's earlier clear read has not expired.

    stamp, waves = _review_wave(engine, after_stamp=stop if site == "after-stamp" else None)
    invocation = replace(invocation, retry_state={}, dispatch_stamp=stamp, pending_invocation_checkpoint=tokens.append)
    original = claudexor_credit_dispatch.require_paid_dispatch

    def check_money(request, **kwargs):
        original(request, **kwargs)
        money_reads.append(request["creditApproval"])
        if site == "first-money":
            stop()
        elif len(money_reads) == 2:
            # This is the worker's last budget decision, after local admission and before the creating POST.
            with launch_lock(engine.root, "t-root", wait=False):
                assert stamp.fired and not engine.posts
            if interruption != "clear":
                stop()

    monkeypatch.setattr(claudexor_credit_dispatch, "require_paid_dispatch", check_money)
    with (_scope(engine, invocation.task_id), review_operation.bind_review_operation(operation), review_episode("t-root")):
        assert operation.author_detached and operation.control() is None
        if interruption == "clear":
            result = _review(engine, invocation)
        else:
            with pytest.raises(ReviewRouteUnavailable) as error:
                _review(engine, invocation)
    [token] = tokens
    assert money_reads == [_approval()] * (2 if site == "last-money" else 1)
    assert not engine.lookups and not invocation.retry_state
    assert stamp.fired is (site != "first-money") and waves() == int(site != "first-money")
    if interruption == "clear":
        [post] = engine.posts
        _assert_send(engine, post, path=RUNS, token=token, approval=_approval())
        assert result["custody_durable"] and result["answer_read_invocation_id"] == token
    else:
        assert error.value.code == ("owner_restart" if interruption == "restart" else "stopped")
        assert custody.invocation_record(engine.root, token)["state"] == "failed_definite"
        assert not engine.posts and not engine.runs
        assert _worker_exception_operation_state(error.value, invocation.retry_state) == "not_dispatched"


def test_refusal_of_a_fresh_credit_seat_does_not_erase_a_sibling_send(engine, monkeypatch):
    stamp, waves = _review_wave(engine)
    invocation = replace(_review_invocation(threaded=False), dispatch_stamp=stamp)

    def close_after_freeze(token):
        assert custody.invocation_record(engine.root, token)["request"]["creditApproval"] == _approval()
        monkeypatch.setenv("TOTAL_BUDGET", "1")

    with _scope(engine, invocation.task_id):
        _settle(engine.root, cost=2, cost_final=True, task_id="earlier", root_task_id="t-root")
        _review(engine, replace(invocation, operation_id="sibling", slot_id="scope_slot_2"))
        [sibling] = engine.posts
        with pytest.raises(ReviewRouteUnavailable) as error:
            _review(engine, replace(invocation, pending_invocation_checkpoint=close_after_freeze))
    assert error.value.code == "credit_dispatch_not_admitted" and engine.posts == [sibling]
    assert stamp.fired and waves() == 1


def test_ambiguous_start_write_keeps_its_stamp_without_creating_a_credit_run(engine, monkeypatch):
    stamp, waves = _review_wave(engine)
    invocation = replace(_review_invocation(threaded=False), dispatch_stamp=stamp)
    write = custody.record_start_requested
    written = []

    def lose_ack(*args, **kwargs):
        assert write(*args, **kwargs)
        written.append(kwargs["invocation_id"])
        raise OSError("durable START acknowledgement was lost")

    monkeypatch.setattr(custody, "record_start_requested", lose_ack)
    with _scope(engine, invocation.task_id), pytest.raises(OSError, match="acknowledgement") as failure:
        _review(engine, invocation)
    [token] = written
    assert "creditApproval" in custody.invocation_record(engine.root, token)["request"]
    assert not getattr(failure.value, "delegated_start_unsent", False) and not engine.posts
    assert stamp.fired and waves() == 1


def _prepare_continuation(engine, *, threaded, revoke_before_prepare=False):
    previous = _review_invocation(threaded=threaded)
    engine.stop_next_run = True
    with pytest.raises(ClaudexorUnavailable) as stopped:
        _review(engine, previous)
    assert stopped.value.delegated_run_started and stopped.value.review_run_state == "failed", stopped.value
    rid = stopped.value.delegated_run_id
    [post] = engine.posts
    token = current.run(engine.root, rid).invocation_id
    _assert_send(engine, post, path=TURN if threaded else RUNS, token=token, approval=_approval())

    request = _agent_request(task_id=previous.task_id, surface=previous.surface, session_root=str(engine.repo))
    slot = _agent_slot(model=MODEL)
    request = replace(request, reconciliation_identity=review_reconciliation_identity(request, [slot], root_task_id="t-root"))
    binding = review_operation_binding(request, slot, previous.operation_id)
    persist_call(engine.root, task_id=previous.task_id, call_id=f"{previous.operation_id}_prompt",
                 call_type="plan_review_prompt", payload={"request": asdict(request), "slot": asdict(slot)},
                 manifest={"review_operation_binding": binding})
    row = {"slot_id": slot.slot_id, "operation_id": previous.operation_id, "pending_invocation_id": token,
           "recovery_binding": binding, "route": "agent_session", "status": "failed"}
    seat = {"seat_id": slot.slot_id, "operation_id": previous.operation_id, "requested": {"route": "agent_session"},
            "status": "failed", "operation_state": "settled", "usage_ref": {"delegated_run_id": rid},
            "failure_details": stopped.value.failure_details}
    roster = review_continuation.Roster(previous.task_id, request.retry_key, {slot.slot_id: (previous.surface, row)},
                                        None, None, root_task_id="t-root")
    ctx = SimpleNamespace(task_id=previous.task_id, drive_root=engine.root, task_metadata={"root_task_id": "t-root"})
    engine.accounts[0]["revision"] = "revision-current"
    if revoke_before_prepare:
        engine.accounts[0].update(enabled=False, eligible=False, reason="disabled")
    record = {"record_id": "review-fixture", "rows": [seat]}
    choice = review_continuation._prepare(ctx, engine.root, record, roster, slot.slot_id, previous.operation_id)
    assert "creditApproval" not in choice.body  # the original durable body above contained revision-a
    review_continuation._retain_sources(engine.root, previous.task_id, [choice])
    assert review_continuation._start_requested(engine.root, previous.task_id, slot.slot_id, choice.entry,
                                                 record, None, ctx)
    successor = replace(previous, operation_id=choice.entry["operation_id"],
                        retry_state={"pending_invocation_id": choice.entry["invocation_id"]})
    return successor, choice.body["prompt"]


@pytest.mark.parametrize(("threaded", "case"), [(True, case) for case in
    ("fresh", "revoked-before-prepare", "revision-replaced", "late-budget", "lost-reply")]
    + [(False, "fresh"), (False, "lost-reply"), (False, "handoff-raced")])
def test_continued_review_uses_only_its_frozen_grant_and_never_reposts(engine, monkeypatch, threaded, case):
    with _scope(engine, "t-review"):
        invocation, prompt = _prepare_continuation(engine, threaded=threaded,
                                                   revoke_before_prepare=case == "revoked-before-prepare")
        token = invocation.retry_state["pending_invocation_id"]
        saved = custody.invocation_record(engine.root, token)
        approval = None if case == "revoked-before-prepare" else _approval("revision-current")
        assert saved["idempotency_key"] == token and saved["handoff"] == HANDOFF_UNSENT
        assert saved["request"].get("creditApproval") == approval
        if case == "revision-replaced":
            engine.accounts[0]["revision"] = "revision-after-freeze"
        elif case == "late-budget":
            # Invoked after the recovered grant was re-read, before the physical callback.
            at_gate = []

            def exhaust_budget(checkpoint_token):
                at_gate.append(checkpoint_token)
                monkeypatch.setenv("TOTAL_BUDGET", "1")

            invocation = replace(invocation, pending_invocation_checkpoint=exhaust_budget)
            _settle(engine.root, cost=2, cost_final=True, task_id="earlier", root_task_id="t-root")
        elif case == "lost-reply":
            engine.lose_next_reply = engine.hide_accepted = True
        elif case == "handoff-raced":
            def enter_other_handoff(checkpoint_token):
                assert checkpoint_token == token
                with custody.actor_decision_lock(engine.root, invocation.task_id):
                    assert custody.emit(engine.root, custody.START_HANDOFF, {
                        "invocation_id": token, "task_id": invocation.task_id})

            with pytest.raises(ReviewRouteUnavailable) as raced:
                _review(engine, replace(invocation, pending_invocation_checkpoint=enter_other_handoff), prompt)
            assert raced.value.code == REVIEW_START_LOOKUP_ONLY
            assert len(engine.posts) == 1  # no POST from this caller; the competing handoff's effect is unknown
            assert custody.invocation_record(engine.root, token)["handoff"] == HANDOFF_ENTERED
            return

        if case in {"late-budget", "revision-replaced"}:
            for _ in range(2):  # recover exactly the same START, not a new subscription-only turn
                with pytest.raises(ReviewRouteUnavailable) as refused:
                    _review(engine, invocation, prompt)
                assert refused.value.code == "credit_dispatch_not_admitted" and refused.value.held_before_send
            assert len(engine.posts) == 1  # only the predecessor
            if case == "late-budget":
                assert at_gate == [token]
            after = custody.invocation_record(engine.root, token)
            assert after["handoff"] == HANDOFF_UNSENT and after["request"] == saved["request"]
            return
        if case == "lost-reply":
            with pytest.raises(ReviewRouteUnavailable) as lost:
                _review(engine, invocation, prompt)
            assert lost.value.code == REVIEW_START_LOOKUP_ONLY and lost.value.__cause__.code == "daemon_unreachable"
            after = custody.invocation_record(engine.root, token)
            assert after["state"] == "pending" and after["handoff"] == HANDOFF_ENTERED
            with pytest.raises(ReviewRouteUnavailable) as lookup_only:
                _review(engine, invocation, prompt)
            assert lookup_only.value.code == REVIEW_START_LOOKUP_ONLY
            assert len(engine.posts) == 2  # the first successor POST left; the retry never creates another
            engine.hide_accepted = False
        result = _review(engine, invocation, prompt)
    assert result["custody_durable"] and result["text"]
    _, continued = engine.posts
    _, wire = _assert_send(engine, continued, path=TURN if threaded else RUNS, token=token, approval=approval)
    if not threaded:
        assert wire["continueFrom"] == "run-1"
    assert all(lookup == (continued[0] + "/lookup", token, _wire_identity(wire)) for lookup in engine.lookups)
    if case == "lost-reply":
        assert result["run_id"] == engine.starts[token][2]["runId"] and len(engine.lookups) >= 2
        admitted = current.run(engine.root, result["run_id"])
        assert (admitted.invocation_id, admitted.daemon_store_id) == (token, STORE)
