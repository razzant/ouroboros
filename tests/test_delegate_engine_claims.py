"""#5147 through the real task tool, custody transaction, review rejoin and HTTP adapter.

Only the engine or a specific failure boundary is simulated. No live engine.
"""
from __future__ import annotations

import errno
import json
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import delegate_custody as custody, delegate_custody_current as current, store
from ouroboros import delegate_engine_claims as claims, delegate_invocation as inv
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.gateways import claudexor_start_claims as wire
from tests import _delegated_transport_shared as transport
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401
from tests.fixtures_usage_store import data_root  # noqa: F401

NOW = "2026-12-13T12:01:01.000Z"
CLAIM_ID = "sc-" + "1" * 32
DIGEST = "sha256:" + "e" * 64
BASE = "/v2/start-claims"


class ClaimEngine(transport.Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = {}
        self.claim_requests = []
        self.settle_requests = []
        self.support = True
        self.after_issue = None
        self.issue_state = "open"
        self.before_create_reply = None
        self.before_settle_reply = None
        self.create_result = "lost"
        self.settle_result = None

    def __call__(self, request):
        path = request.url.path
        if path == "/v2/operations" and self.support:
            return httpx.Response(200, json={"operations": [*transport.LOOKUPS, *(
                {"method": method, "path": route} for method, route in wire.ROUTES)]})
        if not path.startswith(BASE):
            return super().__call__(request)
        key = request.headers["Idempotency-Key"]
        self.claim_requests.append(path)
        body = json.loads(request.read())
        if path == BASE + "/runs" or path.startswith(BASE + "/threads/"):
            thread = path.split("/")[-2] if "/threads/" in path else None
            claim_id = CLAIM_ID if not self.pending else f"sc-{len(self.pending) + 1:032x}"
            echo = {"claimId": claim_id, "storeId": self.store,
                    "operation": wire.TURN if thread else wire.RUN, "threadId": thread, "requestDigest": DIGEST}
            assert key not in self.pending, "a new sender issued this key twice"
            self.pending[key] = {"echo": echo, "body": body, "job": None, "sealed": False}
            if self.after_issue is not None:
                self.after_issue(key)
            return httpx.Response(200, json={**echo, "state": self.issue_state, "issuedAt": NOW})
        row = self.pending[key]
        echo = row["echo"]
        claim_id = echo["claimId"]
        if path == f"{BASE}/{claim_id}/settle":
            observe = body.pop("observeOnly", None)
            assert observe in (None, True)
            self.settle_requests.append((key, observe))
            assert body == {name: value for name, value in echo.items() if name != "claimId"}
            if self.before_settle_reply is not None:
                self.before_settle_reply(observe)
            if self.settle_result is not None:
                code, alteration = self.settle_result
                return httpx.Response(code, json={**echo, "status": "refused", "decidedAt": NOW, **alteration})
            if row["job"] is None:
                if observe:
                    return httpx.Response(409, json={"code": "start_claim_pending", "retryable": True, "message": "pending"})
                row["sealed"] = True
                return httpx.Response(200, json={**echo, "status": "refused", "decidedAt": NOW})
            addressed = ({"threadId": echo["threadId"], "turnId": "turn-1"} if echo["threadId"] else {})
            return httpx.Response(200, json={**echo, "status": "accepted", "decidedAt": NOW,
                                             "handle": self._handle(row["job"], **addressed)})
        thread = echo["threadId"]
        assert path == (f"{BASE}/{claim_id}/threads/{thread}/turns" if thread else f"{BASE}/{claim_id}/runs")
        assert row["body"] == body and not row["sealed"], "create was for different bytes or an already sealed claim"
        assert row["job"] is None, "a claimed create was re-sent"
        self.creates.append((key, self.store, body))
        if self.before_create_reply is not None:
            return self.before_create_reply(key, body)
        if self.create_result != "not_received":
            row["job"] = self.accept(key, body, state="succeeded")
        if self.create_result == "5xx":
            return httpx.Response(503, json={"code": "unavailable", "message": "reply lost"})
        raise httpx.ReadTimeout("the create reply was lost")


def _tool(tmp_path, monkeypatch, engine_class=ClaimEngine):
    monkeypatch.setattr(transport, "Engine", engine_class)
    return transport._delegating(tmp_path, monkeypatch)


@pytest.mark.parametrize("result", ["lost", "5xx"])
def test_a_lost_claimed_create_binds_the_original_job_once(tmp_path, monkeypatch, result):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result = result
    started = transport._start(registry)
    assert started["status"] == "started", started
    token = started["invocation_id"]
    assert engine.claim_requests == [BASE + "/runs", f"{BASE}/{CLAIM_ID}/runs", f"{BASE}/{CLAIM_ID}/settle"]
    assert len(engine.creates) == len(engine.commands) == 1
    assert c_record(tmp_path, token)["state"] == "started"
    assert transport._start(registry, retry_of=token)["reason"] == "invocation_already_started"
    assert len(transport._rows(tmp_path, custody.STARTED, token)) == 1


def _credit_tool(tmp_path, monkeypatch, *, claimed=True):
    from ouroboros import claudexor_credits
    from tests.test_credit_session_flow import CREDIT_OPERATIONS, CreditClaimEngine

    class LegacyCreditEngine(CreditClaimEngine):
        def __call__(self, request):
            if request.url.path == "/v2/operations":
                return httpx.Response(200, json={"operations": [*CREDIT_OPERATIONS, *transport.LOOKUPS]})
            return super().__call__(request)

    registry, engine = _tool(tmp_path, monkeypatch, CreditClaimEngine if claimed else LegacyCreditEngine)
    approval = {"client": "ouroboros-" + "a" * 32, "revisions": ["revision-a"]}
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "codex=weak-model:low")
    monkeypatch.setattr(claudexor_credits, "credit_client", lambda: approval["client"])
    return registry, engine, approval


@contextmanager
def _contend_at_claim_create(monkeypatch, root, root_task_id, during_wait):
    """Block the creating gate once, delegating both admission and retry to the real lock code."""
    from ouroboros import owner_pause, queue_observation

    admit = owner_pause.admitted_again
    held = waited = False
    with ExitStack() as lock, monkeypatch.context() as inject:
        def admit_with_lock(*, create=False, **kwargs):
            nonlocal held
            if create and not held:
                lock.enter_context(owner_pause.launch_lock(root, root_task_id, wait=False))
                held = True
            return admit(create=create, **kwargs)

        def after_contention(_seconds):
            nonlocal waited
            assert held and not waited, "only the final claim admission should have to wait"
            waited = True
            lock.close()
            during_wait()

        inject.setattr(owner_pause, "admitted_again", admit_with_lock)
        inject.setattr(queue_observation, "_sleep", after_contention)
        yield lambda: waited


def _accept_one_claim(engine, key, body):
    job = engine.pending[key]["job"] = engine.accept(key, body, state="succeeded")
    return httpx.Response(200, json={**engine._handle(job), "storeId": engine.store})


@pytest.mark.parametrize("change", ["budget", "clear"])
def test_delegated_credit_claim_rechecks_budget_at_creating_egress(data_root, monkeypatch, change):  # noqa: F811
    from datetime import timedelta

    from ouroboros import claudexor_credit_dispatch as credits, deadline_utils, usage_accounting as ua

    registry, engine, approval = _credit_tool(data_root, monkeypatch)
    ctx = registry._ctx
    member = ctx.task_id
    now = deadline_utils.utc_now()
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: now)
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    ctx.task_metadata["deadline_at"] = (now + timedelta(seconds=300)).isoformat()
    claim_at_wait = []

    def after_wait():
        [key] = engine.pending
        start = c_record(data_root, key)
        assert start["state"] == "pending" and start[inv.CLAIM]["claim_id"] == CLAIM_ID
        assert start["request"]["creditApproval"] == approval and not engine.creates
        assert credits.paid_dispatch_allowed(ctx)
        claim_at_wait.append((key, start[inv.CLAIM]))
        if change == "budget":
            ua.record_subscription_session("settled-during-claim-launch", drive_root=data_root, route="claudexor:codex",
                                           task_id=member, root_task_id=member, spend_usd=2.0)
            assert not credits.paid_dispatch_allowed(ctx)

    engine.before_create_reply = lambda key, body: _accept_one_claim(engine, key, body)
    with (ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id=member, root_task_id=member)),
          _contend_at_claim_create(monkeypatch, data_root, member, after_wait) as waited):
        result = transport._start(registry)

    assert waited() and not engine.lookups and not engine.settle_requests
    [(key, claim)] = claim_at_wait
    start = c_record(data_root, key)
    if change == "clear":
        assert (result["status"], result["invocation_id"]) == ("started", key), result
        assert engine.claim_requests == [BASE + "/runs", f"{BASE}/{CLAIM_ID}/runs"]
        assert start["state"] == "started" and len(engine.creates) == len(engine.commands) == 1
        assert engine.creates[0][2]["creditApproval"] == approval
    else:
        assert (result["reason"], result["pending_invocation_id"]) == ("credit_dispatch_not_admitted", key), result
        assert start["state"] == "pending" and start[inv.CLAIM_RETURNED] is True and start[inv.CLAIM] == claim
        assert not result.get("definitely_unrun") and not start["run_id"]
        assert not engine.creates and not engine.commands and engine.claim_requests == [BASE + "/runs"]


@pytest.mark.parametrize("case", ["budget-after-issue", "clock-during-money", "lost-create", "consumed-on-issue"])
def test_credit_claim_checks_policy_before_create_but_never_blocks_settlement(tmp_path, monkeypatch, case):
    from datetime import timedelta

    from ouroboros import claudexor_credit_dispatch as credits, deadline_utils
    from ouroboros.usage_accounting import UsageScope, usage_scope

    registry, engine, approval = _credit_tool(tmp_path, monkeypatch)
    ctx = registry._ctx
    clock = [deadline_utils.utc_now()]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: clock[0])
    ctx.task_metadata["deadline_at"] = (clock[0] + timedelta(seconds=300)).isoformat()
    allowed = True

    def money(_ctx):
        if case == "clock-during-money" and engine.pending:
            clock[0] += timedelta(seconds=301)
        return allowed

    def change_policy():
        nonlocal allowed
        allowed = False
        # A late reader must neither refresh the old approval nor use this different payer's grant.
        engine.accounts[0].update(payerId="payer-b", revision="revision-b")

    def issue(key):
        assert c_record(tmp_path, key)["request"]["creditApproval"] == approval
        if case == "consumed-on-issue":
            engine.issue_state = "consumed"
            row = engine.pending[key]
            row["job"] = engine.accept(key, row["body"], state="succeeded")
        if case in {"budget-after-issue", "consumed-on-issue"}:
            change_policy()

    def lose_reply(key, body):
        engine.pending[key]["job"] = engine.accept(key, body, state="succeeded")
        change_policy()
        raise httpx.ReadTimeout("create accepted before its reply was lost")

    monkeypatch.setattr(credits, "paid_dispatch_allowed", money)
    engine.after_issue = issue
    if case == "lost-create":
        engine.before_create_reply = lose_reply
        engine.settle_result = (503, {})  # even the first settlement reply is unusable

    with usage_scope(UsageScope(drive_root=tmp_path, task_id=ctx.task_id, root_task_id=ctx.task_id)):
        result = transport._start(registry)
        [key] = engine.pending
        saved = c_record(tmp_path, key)
        assert saved["request"]["creditApproval"] == engine.pending[key]["body"]["creditApproval"] == approval
        assert saved["request"]["authPreference"] == engine.pending[key]["body"]["authPreference"] == "subscription"
        if case in {"budget-after-issue", "clock-during-money"}:
            reason = "credit_dispatch_not_admitted" if case == "budget-after-issue" else "task_deadline_too_close"
            assert (result["status"], result["reason"], result["pending_invocation_id"]) == ("refused", reason, key)
            assert "definitely_unrun" not in result and "claim_resolution" not in result
            assert engine.claim_requests == [BASE + "/runs"] and not engine.creates and not engine.commands
            assert saved["state"] == "pending" and saved[inv.CLAIM_RETURNED] is True
            assert saved[inv.CLAIM]["claim_id"] == CLAIM_ID and not saved["run_id"] and inv.RECEIPT not in saved
            assert not transport._rows(tmp_path, custody.START_UNSENT, key)
            assert not transport._rows(tmp_path, custody.STARTED, key)
            # A local create veto reports its cause; the filled claim still needs an engine decision to close.
            [failure] = transport._rows(tmp_path, custody.START_FAILED, key)
            assert (failure["reason"], failure["run_id"]) == (reason, "") and failure["definite"] is False
            assert inv.RECEIPT not in failure
        elif case == "lost-create":
            assert result["pending_invocation_id"] == key and saved["state"] == "pending"
            assert not transport._rows(tmp_path, custody.STARTED, key)
            engine.settle_result = None
            result = transport._start(registry, retry_of=key)
            assert result["recovered_without_start"] and len(engine.settle_requests) == 2

    assert engine.credit_reads == [approval["client"]]  # exactly one fresh read, never reboot/retry approval
    assert not engine.lookups and ("POST", "/v2/runs") not in engine.paths
    assert len(engine.creates) == int(case == "lost-create")
    if case in {"lost-create", "consumed-on-issue"}:
        [command] = engine.commands.values()
        assert (result["status"], result["run_id"], result["invocation_id"]) == ("started", command["run"], key)
        assert command["body"]["creditApproval"] == approval
        assert len(transport._rows(tmp_path, custody.STARTED, key)) == 1


def test_legacy_credit_retry_uses_only_lookup_after_miss_and_payer_change(tmp_path, monkeypatch):
    from ouroboros import claudexor_credit_dispatch as credits
    from ouroboros.usage_accounting import UsageScope, usage_scope

    registry, engine, approval = _credit_tool(tmp_path, monkeypatch, claimed=False)
    member = registry._ctx.task_id
    monkeypatch.setattr(credits, "paid_dispatch_allowed", lambda _ctx: True)
    engine.lose = 1
    with usage_scope(UsageScope(drive_root=tmp_path, task_id=member, root_task_id=member)):
        first = transport._start(registry)
        key = first["pending_invocation_id"]
        [(sent_key, _, sent)] = engine.creates
        assert sent_key == key and sent["creditApproval"] == approval
        assert c_record(tmp_path, key)["request"]["creditApproval"] == approval
        engine.accounts[0].update(payerId="payer-b", revision="revision-b")
        engine.answer = (200, {"status": "not_found", "storeId": engine.store})
        missing = transport._start(registry, retry_of=key)
        assert missing["reason"] == "delegated_start_lookup_only" and missing["pending_invocation_id"] == key
        assert not missing.get("definitely_unrun") and len(engine.creates) == 1
        engine.answer = None
        found = transport._start(registry, retry_of=key)

    [command] = engine.commands.values()
    assert found["recovered_without_start"] and found["run_id"] == command["run"]
    assert engine.lookups == [("run", key, sent), ("run", key, sent)] and not engine.claim_requests
    assert engine.credit_reads == [approval["client"]] and len(engine.creates) == 1
    assert len(transport._rows(tmp_path, custody.STARTED, key)) == 1


@pytest.mark.parametrize("settlement_available", [True, False], ids=["sealed", "read-gap"])
def test_full_temporary_scope_denied_after_issue_closes_only_by_exact_settlement(tmp_path, settlement_available):
    from ouroboros import owner_pause
    from ouroboros.delegate_pending import submit_start
    from ouroboros.task_results import write_task_result

    task, key = "ordinary-owner", "full-start"
    scope = str(tmp_path / "task_drives" / task / "inputs")
    reads, create_entries = [], []

    class ScopedEngine(ClaimEngine):
        def __call__(self, request):
            if request.url.path == "/v2/handshake":
                answer = super().__call__(request).json()
                return httpx.Response(200, json={**answer, "engine": {"version": "6.8.0"}})
            if request.url.path == "/v2/trust":
                assert request.method == "GET" and request.url.params["repoRoot"] == scope
                saved = c_record(tmp_path, key)
                assert saved[inv.CLAIM]["claim_id"] == CLAIM_ID, "trust must be checked after saving the issued tuple"
                reads.append(request.method)
                return httpx.Response(200, json={"entries": [{"repoRoot": scope, "path": "fixture.yaml",
                    "source": "file", "allowFullAccess": False, "accessDefault": "workspace_write"}]})
            return super().__call__(request)

    engine = ScopedEngine(tmp_path)
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)
    if not settlement_available:
        engine.settle_result = (503, {})
    source = SimpleNamespace(task_id=task, root_task_id=task, drive_root=tmp_path)
    body = {"prompt": "Read this temporary scope.", "mode": "agent", "access": "full",
            "scope": {"kind": "project", "root": scope, "ephemeral": True},
            "execution": {"delegated": True, "isolation": "live"}}
    with engine.gateway() as gateway:
        with claims.ordinary_sender(tmp_path, key, task, claims.opt_in(gateway)) as (sender, fields):
            assert custody.record_start_requested(tmp_path, task_id=task, root_task_id=task, invocation_id=key,
                idempotency_key=key, request=body, route="some-route", handshake_store_id=engine.store, **fields)

            def submit():
                claims.before_create(key, on_create=lambda: create_entries.append(key))
                return submit_start(source, tmp_path, gateway, key, body, recovering=False, evidence=None,
                                    held=None, linked={}, workspace="")

            with pytest.raises(ClaudexorUnavailable) as refused:
                owner_pause.run_operation(source, claims.armed(tmp_path, key, task, submit,
                                          first=True, required=True, ordinary=sender))
        assert refused.value.code == "trust_full_access_required" and not refused.value.status_code
        saved = c_record(tmp_path, key)
        assert saved[inv.CLAIM_FAILURE] == {"code": "trust_full_access_required"}
        assert engine.settle_requests == [(key, None)] and reads == ["GET"]
        assert engine.claim_requests == [BASE + "/runs", f"{BASE}/{CLAIM_ID}/settle"]
        assert not create_entries and not engine.creates and not engine.commands and not engine.lookups
        if not settlement_available:
            assert saved["state"] == "pending" and saved[inv.CLAIM_RETURNED] is True
            assert refused.value.engine_claim == "unknown" and not getattr(refused.value, "claim_resolution", None)
            engine.settle_result = None
            held, decision = claims.settle_saved(tmp_path, gateway, {**saved, "invocation_id": key})
            assert held is None and decision["reason"] == "trust_full_access_required"
            assert decision["claim_resolution"]["cost_kind"] == "unknown"
            assert reads == ["GET"] and engine.settle_requests == [(key, None), (key, None)]
        else:
            assert refused.value.engine_claim == "refused" and refused.value.claim_resolution["cost_kind"] == "unknown"
        assert c_record(tmp_path, key)["state"] == "failed_definite" and engine.pending[key]["sealed"]
        assert not create_entries and not engine.creates and not transport._rows(tmp_path, custody.STARTED, key)


_PERSISTENT_WORDS = "Use Persistent for this run."
_PERSISTENT_START = {"requested": "persistent", "submitted": "persistent", "origin": "owner_words",
                     "basis": {"source": "initial_user", "msg_id": "msg claimed-opt-in"}}


class _PersistentClaimEngine(ClaimEngine):
    supports_persistent = True
    telemetry_root = None

    def __call__(self, request):
        if request.url.path == "/v2/agent-capabilities" and self.supports_persistent:
            self.paths.append((request.method, request.url.path))
            return httpx.Response(200, json={"runControlKeys": ["reasoningMode", "strictModel"], "harnesses": [
                {"id": "some-route", "enabled": True, "status": "ok", "accessProfilesSupported": ["readonly"],
                 "reasoningModes": ["persistent"]}]})
        return super().__call__(request)

    def _detail(self, job):
        detail = super()._detail(job)
        if self.telemetry_root is not None:
            detail["summary"]["runDir"] = str(self.telemetry_root)
        return detail


def _persistent_claim_tool(tmp_path, monkeypatch, engine_class=_PersistentClaimEngine):
    from ouroboros import subagent_runtime
    from ouroboros.tools import delegate
    from tests._helper_owner_words_shared import _session_row, _settings

    registry, engine = _tool(tmp_path, monkeypatch, engine_class)
    row = {**_session_row("claim-fixture", target="some-route=weak-model", effort=""), "access": "readonly"}
    settings = _settings(row)
    monkeypatch.setattr(subagent_runtime, "runtime_subagent_settings", lambda **_: settings)
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    registry._ctx._owner_directives = [{"source": "initial_user", "content": _PERSISTENT_WORDS,
                                       "msg_id": "claimed-opt-in"}]
    return registry, engine


def _start_claim_fixture(registry, *, persistent=True):
    return json.loads(registry.execute_result("delegate_start", {
        "subagent_id": "claim-fixture", "prompt": "Summarize the layout.",
        **({"persistent": _PERSISTENT_WORDS} if persistent else {}),
    }).text)


def _lost_public_claim(tmp_path, monkeypatch, *, persistent):
    registry, engine = _persistent_claim_tool(tmp_path, monkeypatch)
    engine.settle_result = (503, {})  # Create ran; neither its reply nor the first settlement came back usable.
    first = _start_claim_fixture(registry, persistent=persistent)
    assert first["reason"] == "engine_claim_unsettled" and not first.get("definitely_unrun"), first
    key = first["pending_invocation_id"]
    [(created_key, created_store, body)] = engine.creates
    assert (created_key, created_store, body) == (key, engine.store, engine.pending[key]["body"])
    assert (body["harnesses"], body["model"], body["authPreference"]) == (["some-route"], "weak-model", "subscription")
    pending = c_record(tmp_path, key)
    assert pending["state"] == "pending" and pending[inv.CLAIM]["claim_id"] == CLAIM_ID
    assert not transport._rows(tmp_path, custody.STARTED, key)
    if persistent:
        assert body["reasoningMode"] == "persistent" and body["strictModel"] is True and "effort" not in body
        assert pending["persistent"] == _PERSISTENT_START
    else:
        assert {"reasoningMode", "strictModel"}.isdisjoint(body) and body.get("effort")
        assert "persistent" not in pending

    engine.settle_result = None
    engine.supports_persistent = False  # Recover accepted work without approving or rendering any new send.
    registry._ctx._owner_directives = []
    custody._CUSTODY.clear()
    engine.paths.clear()
    [accepted] = engine.commands.values()
    return registry, engine, key, accepted


@pytest.mark.parametrize("observed", ["native", "missing", "ordinary"])
def test_public_claim_retry_recovers_the_original_reasoning_receipt(tmp_path, monkeypatch, observed):
    persistent = observed != "ordinary"
    registry, engine, key, accepted = _lost_public_claim(tmp_path, monkeypatch, persistent=persistent)
    run = accepted["run"]
    retry = transport._start(registry, retry_of=key)
    assert (retry["status"], retry["run_id"], retry["invocation_id"]) == ("started", run, key), retry
    assert retry["recovered_without_start"] and retry["custody_durable"]
    assert ("GET", "/v2/agent-capabilities") not in engine.paths and not engine.lookups
    assert retry.get("persistent") == (_PERSISTENT_START if persistent else None)
    assert current.run(tmp_path, run).request_event.get("persistent") == retry.get("persistent")
    again = transport._start(registry, retry_of=key)
    assert again["reason"] == "invocation_already_started" and again["run_id"] == run
    assert again.get("persistent") == retry.get("persistent")
    _assert_public_claim_terminal(tmp_path, registry, engine, key, accepted, observed)


def test_periodic_claim_recovery_keeps_the_original_persistent_receipt(tmp_path, monkeypatch):
    from ouroboros import claudexor_daemon, server_maintenance

    registry, engine, key, accepted = _lost_public_claim(tmp_path, monkeypatch, persistent=True)
    task_id, run = registry._ctx.task_id, accepted["run"]
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_: engine.gateway())

    def live_task_ids():
        return {task_id}

    # The periodic service sees an owner still live. It observes and binds the original claim, never sends it again.
    server_maintenance._reconcile_delegated_runs(live_task_ids)
    bound = c_record(tmp_path, key)
    assert (bound["state"], bound["run_id"], bound["persistent"]) == ("started", run, _PERSISTENT_START)
    assert engine.settle_requests[-1] == (key, True)  # observeOnly, not the explicit retry's decision path
    assert ("GET", "/v2/agent-capabilities") not in engine.paths
    server_maintenance._reconcile_delegated_runs(live_task_ids)
    _assert_public_claim_terminal(tmp_path, registry, engine, key, accepted, "native")


def _assert_public_claim_terminal(tmp_path, registry, engine, key, accepted, observed):
    from ouroboros.delegate_collection import observe_run

    run = accepted["run"]
    bound = current.run(tmp_path, run)
    persistent = observed != "ordinary"
    assert bound is not None and bound.invocation_id == key
    assert bound.request_event.get("persistent") == (_PERSISTENT_START if persistent else None)

    if observed == "native":
        engine.telemetry_root = tmp_path / run
        telemetry = engine.telemetry_root / "final" / "telemetry.yaml"
        telemetry.parent.mkdir(parents=True)
        telemetry.write_text(json.dumps({"schema_version": 2, "run_id": run, "final_attempt_id": "a01", "attempts": [{
            "attempt_id": "a01", "harness_id": "some-route", "observed_model": "weak-model", "effort_resolution": {
                "requested": "persistent", "submitted": "persistent", "observed": "persistent",
                "parameter": "effort", "source": "adapter", "resolution": "exact",
                "observedSource": "codex.turn_context.effort"}}]}), encoding="utf-8")
    custody._CUSTODY.clear()
    # A STARTED receipt does not wake a wait even if the engine's command has ended. This fixture has no
    # background observer thread: feed the real observation from the admitting mock transport before waiting.
    with engine.gateway() as gateway:
        assert observe_run(tmp_path, bound, gateway.get_run(run))
    waited = json.loads(registry.execute_result("delegate_wait", {"run_id": run, "sleep_mode": "warm"}).text)
    assert (waited["status"], waited["state"], waited["run_id"]) == ("terminal", "succeeded", run), waited
    assert waited["primary_output"]["text"] == accepted["text"]
    if persistent:
        assert waited["persistent"] == {**_PERSISTENT_START, "receipt": "confirmed" if observed == "native" else "missing",
            "observed": "persistent" if observed == "native" else None,
            "observed_source": "codex.turn_context.effort" if observed == "native" else None}
    else:
        assert "persistent" not in waited
    create_path, settle_path = f"{BASE}/{CLAIM_ID}/runs", f"{BASE}/{CLAIM_ID}/settle"
    assert engine.claim_requests == [BASE + "/runs", create_path, settle_path, settle_path]
    [started] = transport._rows(tmp_path, custody.STARTED)
    assert (started["invocation_id"], started["run_id"]) == (key, run)
    assert len(engine.creates) == len(engine.commands) == 1 and not engine.cancels and not engine.lookups
    assert [row["run_id"] for row in transport._rows(tmp_path, custody.LEDGER_RECORDED)] == [run]
    assert current.run(tmp_path, run).cost_usd == 0.25


def test_persistent_claim_rechecks_source_after_issue_before_create(tmp_path, monkeypatch):
    from ouroboros import dialogue_store, knowledge
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.places import connect_place, conversation_chat_id, edit_place
    from ouroboros.presence_bindings import conversation_key

    registry, engine = _persistent_claim_tool(tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    registry._ctx.task_metadata["situation_names"] = ["room:1"]
    dialogue_store.ensure(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    route = {"provider": "chat", "account_id": "T", "conversation_id": "C", "thread_id": ""}
    connect_place(tmp_path, connector="fixture", provider="chat", account_id="T", conversation_id="C",
                  scope="conversation", place_id="team-room")
    note = knowledge.resolve_knowledge_address(tmp_path, "team-page", "global")
    linked = knowledge.write_knowledge_note(note,
        "---\nclaims: ['room:1']\nsources: [{source: 'conversation:chat/T/C', to: 'room:1'}]\n---\n"
        "Synthetic working fact.\n", writer="turn")
    assert linked.ok, linked.reason
    source_text = "SYNTHETIC_LINKED_START_WORDS"
    room = conversation_chat_id(conversation_key(**route))
    actor = {"platform": "chat", "platform_actor_id": "52", "first_name": "Person", "is_bot": False}
    dialogue_store.append(tmp_path, "chat", {
        "ts": NOW, "direction": "in", "source": "presence:chat", "chat_id": room, "text": source_text,
        "transport": {**route, "actor": actor, "message": {"event_kind": "message", "message_id": 1}},
    })

    def withdraw(key):
        [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
        assert requested["linked_source_bindings"] and requested["persistent"] == _PERSISTENT_START
        assert source_text in engine.pending[key]["body"]["prompt"] and not engine.creates
        edit_place(tmp_path, "team-room", "disconnect", author="owner")  # same held revision; only its linked source changed

    engine.after_issue = withdraw
    refused = _start_claim_fixture(registry)
    assert refused["reason"] == "retry_linked_inputs_unverified" and not refused.get("definitely_unrun"), refused
    key = refused["pending_invocation_id"]
    assert c_record(tmp_path, key)[inv.CLAIM]["claim_id"] == CLAIM_ID
    assert engine.claim_requests == [BASE + "/runs"] and not engine.settle_requests
    # Only an exact settlement answers the still-pending slot; it carries no withdrawn source words.
    retry = transport._start(registry, retry_of=key)
    assert retry["reason"] == "engine_claim_refused" and retry["definitely_unrun"], retry
    assert retry["claim_resolution"]["cost_kind"] == "unknown"
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert engine.settle_requests == [(key, None)] and not engine.creates and not engine.commands and not engine.lookups


@pytest.mark.parametrize("bound_first", [False, True])
def test_a_claimed_create_error_keeps_the_accepted_commands_terminal_receipt(tmp_path, monkeypatch, bound_first):
    registry, engine = _tool(tmp_path, monkeypatch)
    problem = {"code": "subscription_window_exhausted", "status": 429, "message": "window spent"}

    def accept_then_refuse(key, body):
        engine.pending[key]["job"] = engine.accept(key, body, run=False, state="failed", spend=None, problem=problem)
        if bound_first:
            transport._sweep(tmp_path, engine, live={registry._ctx.task_id})
        return httpx.Response(429, json=problem)

    engine.before_create_reply = accept_then_refuse
    answer = transport._start(registry)
    assert answer["status"] == "started" and answer["run_id"] == "job-1", answer
    if bound_first:
        assert answer["accepted_start_state"] == "failed"
        assert answer["lookup"]["lookup"] == "not_read"
    else:
        assert answer["lookup"]["state"] == "failed" and answer["lookup"]["problem"] == problem
    assert answer["lookup"]["start_refusal"] == {"code": problem["code"], "status": 429}
    assert len(engine.settle_requests) == len(engine.creates) == 1 and not engine.lookups
    started, = transport._rows(tmp_path, custody.STARTED, answer["invocation_id"])
    assert started["accepted_start_state"] == "failed"


@pytest.mark.parametrize("corruption", [None, (201, {}), (404, {}), (409, {}), (200, {"storeId": "foreign"}),
    (200, {"claimId": "sc-" + "2" * 32}), (200, {"operation": wire.TURN}), (200, {"threadId": "other"}),
    (200, {"requestDigest": "sha256:" + "f" * 64}), (200, {"decidedAt": "not-a-timestamp"})])
def test_only_exact_http_200_sealed_refusal_closes_the_start(tmp_path, monkeypatch, corruption):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result, engine.settle_result = "not_received", corruption
    answer = transport._start(registry)
    token = next(iter(engine.pending))
    assert bool(answer.get("definitely_unrun")) is (corruption is None), answer
    if corruption is not None:
        assert answer["pending_invocation_id"] == token
        assert c_record(tmp_path, token)["state"] == "pending"
        assert transport._start(registry, retry_of=token)["pending_invocation_id"] == token
        engine.settle_result = None
        answer = transport._start(registry, retry_of=token)
        assert answer["definitely_unrun"] is True
    assert c_record(tmp_path, token)["state"] == "failed_definite"
    with store.open_store(tmp_path, write=False) as view:
        failure = view.get_row("custody_refused", token)["failure"]
    assert failure[claims.RECEIPT]["claim_id"] == CLAIM_ID and not failure.get("start_sent")
    assert answer["claim_resolution"]["cost_kind"] == "unknown"
    assert len(engine.creates) == 1 and not engine.commands


def c_record(root, token):
    return custody.invocation_record(root, token)


@pytest.fixture
def assigned_start(tmp_path, monkeypatch):
    from ouroboros import artifacts, knowledge, subagent_bootstrap as bootstrap, subagent_runtime as runtime
    from ouroboros.delegate_readonly_inputs import schedule_selected_inputs
    from tests._delegate_documents_shared import BRIEF, IMPORT_DESCRIPTOR, DocumentEngine
    from tests._helper_owner_words_shared import _session_row, _settings

    class Engine(_PersistentClaimEngine):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.docs = DocumentEngine(store=self.store)

        def __call__(self, request):
            path = request.url.path
            if path.startswith("/v2/uploads/"):
                if request.method == "PUT":
                    return httpx.Response(200, json=self.docs._bytes(path.split("/")[-2], request.read()))
                return httpx.Response(200, json=self.docs._import(json.loads(request.read()), request.headers["Idempotency-Key"]))
            response = super().__call__(request)
            if path == "/v2/operations":
                return httpx.Response(200, json={"operations": [*response.json()["operations"], IMPORT_DESCRIPTOR]})
            if path == "/v2/agent-capabilities":
                catalog = response.json()
                catalog["harnesses"][0]["attachmentInputs"] = self.docs.inputs
                return httpx.Response(200, json=catalog)
            return response

    registry, engine = _persistent_claim_tool(tmp_path, monkeypatch, Engine)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    task_id = registry._ctx.task_id
    source_dir = tmp_path / "task_drives" / task_id
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "selected.txt").write_bytes(b"scheduled copy\x00\n")
    prepared = schedule_selected_inputs(registry._ctx, [{"root": "task_drive", "path": "selected.txt"}], task_id)
    (source_dir / "selected.txt").write_bytes(b"original changed\n")
    source = tmp_path / "brief.md"
    source.write_bytes(BRIEF)
    attached = artifacts.stage_task_attachments(tmp_path, task_id, [{"path": str(source), "label": "brief.md"}])
    contract = {**artifacts.attachment_manifest_projection(tmp_path, task_id, attached), "objective": "Review the materials."}
    note = {"topic": "assigned-note", "scope": "global"}
    assert knowledge.write_knowledge_note(knowledge.resolve_knowledge_address(tmp_path, note["topic"], "global"),
                                          "The assigned fixture note.").ok
    row = {**_session_row("claim-fixture", target="some-route=weak-model", effort=""), "access": "readonly"}
    snapshot, _ = runtime.select_subagent_snapshot(_settings(row), subagent_id="claim-fixture")
    task = {"id": task_id, "configured_subagent": snapshot, "delegated_mode": "ask", "task_contract": contract,
            "prepared_input_files": prepared, "attachment_paths": ["attachments/brief.md"], "knowledge_notes": [note]}
    dispatch = SimpleNamespace(executor="harness", blocked=False, availability={})

    def episode(*, persistent=True, registry=registry):
        ctx = registry._ctx
        ctx.task_metadata.update(task_contract=contract, prepared_input_files=prepared, knowledge_notes=[note])
        work = {**task, **({"effort_source": "persistent", "persistent": {"origin": "scheduled"}} if persistent else {})}
        wake = json.loads(bootstrap.bootstrap_before_context(ctx, work, dispatch))
        return registry, wake["startup"]

    def restored(*, persistent=True):
        return episode(persistent=persistent, registry=transport._delegate_registry(tmp_path, monkeypatch, task_id))

    return engine, task_id, episode, restored


def _assert_assigned_body(body, payload, *, persistent=True, selected=True):
    from pathlib import Path

    assert (body.get("reasoningMode") == "persistent") is persistent
    if persistent:
        assert body["strictModel"] is True and "effort" not in body
    else:
        assert body.get("effort") and "strictModel" not in body
    assert body.get("attachments", []) == ([{"resourceId": "res_1"}] if selected else [])
    assert ("The assigned fixture note." in body["instructions"]) is selected
    if selected:
        [file] = payload["input_files"]
        assert file["local"] in body["instructions"] and Path(file["local"]).read_bytes() == b"scheduled copy\x00\n"
    else:
        assert not payload.get("input_files")


@pytest.mark.parametrize("restored, persistent, clear", [
    (False, True, False), (True, True, False), (True, False, False), (True, False, True),
])
def test_explicit_assignment_start_after_engine_claim_refusal_preserves_first_inputs(
        tmp_path, assigned_start, restored, persistent, clear):
    from ouroboros.delegate_bootstrap_identity import read_identity

    engine, task_id, initial, restore = assigned_start
    engine.create_result = "not_received"
    registry, first = initial(persistent=persistent)
    assert first["definitely_unrun"] and first["claim_resolution"] == {
        "status": "refused", "decided_at": NOW, "cost_kind": "unknown"}, first
    old = read_identity(tmp_path, task_id)["invocation_id"]
    [failure] = transport._rows(tmp_path, custody.START_FAILED, old)
    assert old == engine.creates[0][0] and not engine.commands
    engine.create_result = "lost"  # the next explicit invocation will be accepted
    if restored:
        registry, receipt = restore(persistent=persistent)
        assert receipt["invocation_state"] == "failed_definite" and receipt["physical_start"] == "not_repeated", receipt
        assert read_identity(tmp_path, task_id)["invocation_id"] == old and len(engine.creates) == 1
    retry = transport._start(registry, retry_of=old)
    assert retry["claim_resolution"] == first["claim_resolution"] and len(engine.creates) == 1

    args = {key: [] for key in ("attachment_paths", "input_files", "knowledge_notes")} if clear else {}
    result = json.loads(registry.execute_result("delegate_start", args).text)
    assert result["status"] == "started" and len(engine.creates) == 2, result
    new, _, body = engine.creates[-1]
    assert new == result["invocation_id"] == read_identity(tmp_path, task_id)["invocation_id"] != old
    _assert_assigned_body(body, result, persistent=persistent, selected=not clear)
    assert len(engine.docs.resources) == 1 and len(engine.docs.of("put")) == 1
    assert transport._rows(tmp_path, custody.START_FAILED, old) == [failure]
    assert not transport._rows(tmp_path, custody.STARTED, old)
    assert old in {row[0] for row in current.task_snapshot(tmp_path, task_id, include_closed_cost=True)["closed_unpriced"]}
    assert not transport._rows(tmp_path, custody.LEDGER_RECORDED, old)

    # Once that invocation starts, not even a new process can silently take the saved defaults again.
    registry, receipt = restore(persistent=persistent)
    assert receipt["run_id"] == result["run_id"] and receipt["invocation_id"] == new
    replacement = json.loads(registry.execute_result("delegate_start", {"prompt": "Start one more pass."}).text)
    assert replacement["status"] == "started" and len(engine.creates) == 3, replacement
    _assert_assigned_body(engine.creates[-1][2], replacement, persistent=False, selected=False)


def test_empty_opening_selection_keeps_addressed_files_on_first_start_after_claim_refusal(tmp_path, monkeypatch):
    from pathlib import Path

    from ouroboros import artifacts, delegate_bootstrap_identity, dialogue_store, subagent_bootstrap, subagent_runtime
    from ouroboros.chat_uploads import store_upload, upload_specs
    from ouroboros.config import CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION
    from ouroboros.held_note_sources import chat_upper
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso

    class FolderlessClaimEngine(_PersistentClaimEngine):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path == "/v2/handshake":
                # Unlike the other claim fixtures, this run's scope is a fresh host-minted folder.
                handshake = response.json()
                handshake["engine"]["version"] = CLAUDEXOR_EPHEMERAL_SCOPE_MIN_VERSION
                return httpx.Response(200, json=handshake)
            return response

    registry, engine = _persistent_claim_tool(tmp_path, monkeypatch, FolderlessClaimEngine)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    ctx, parent = registry._ctx, "t-parent"
    # The child's root exists before it runs and supplies the billing authority.
    write_task_result(tmp_path, parent, "running", root_task_id=parent)

    def owner_upload(name, data):
        _, upload = store_upload(data, name, data_dir=tmp_path)
        entry = dialogue_store.append(tmp_path, "chat", {
            "chat_id": 1, "source": "web", "direction": "in", "ts": utc_now_iso(),
            "client_message_id": name, "text": f"Read {name}.", "attachments": [upload],
        })
        [staged] = artifacts.stage_task_attachments(tmp_path, parent, upload_specs(entry.row, tmp_path))
        assert staged["status"] == "staged", staged
        return entry, Path(staged["abs_path"]).resolve(), staged

    opening_bytes = b"Excluded at schedule time.\n"
    opening, excluded, _ = owner_upload("opening.txt", opening_bytes)
    cut = chat_upper(tmp_path)
    assert opening.seq < cut
    contract = {"inherited_attachment_paths": [], "input_sources": "shared", "objective": "Read the late note."}
    ctx.task_metadata.update(task_contract=contract, resource_intent={"kind": "explicit_none"},
                             parent_task_id=parent, root_task_id=parent, **{ATTACHMENT_SELECTION_UPPER: cut})
    snapshot, _ = subagent_runtime.select_subagent_snapshot(
        subagent_runtime.runtime_subagent_settings(), subagent_id="claim-fixture")
    task = {"id": ctx.task_id, "configured_subagent": snapshot, "delegated_mode": "ask", "task_contract": contract,
            "effort_source": "persistent", "persistent": {"origin": "scheduled"}}
    dispatch = SimpleNamespace(executor="harness", blocked=False, availability={})

    def delivered(body):
        assert body["mode"] == "ask" and body["scope"]["ephemeral"] is True, body
        scope = Path(body["scope"]["root"])
        manifest = json.loads((scope / "inputs.json").read_text(encoding="utf-8"))
        return scope, {Path(row["source"]): (scope / row["local"]).read_bytes()
                       for row in manifest if Path(row["source"]).parent.name == "attachments"}

    engine.create_result = "not_received"
    wake = subagent_bootstrap.bootstrap_before_context(ctx, task, dispatch)
    assert wake, getattr(ctx, "_configured_startup_refusal", None)
    first = json.loads(wake)["startup"]
    assert first["reason"] == "daemon_unreachable" and first["definitely_unrun"], first
    assert first["claim_resolution"]["status"] == "refused" and not engine.commands, first
    old = delegate_bootstrap_identity.read_identity(tmp_path, ctx.task_id)["invocation_id"]
    [(first_key, _, first_body)] = engine.creates
    assert first_key == old
    _assert_assigned_body(first_body, first, selected=False)
    first_scope, first_copies = delivered(first_body)
    assert not first_copies

    late_bytes = b"Addressed after the refusal.\n"
    late, addressed, staged = owner_upload("late.txt", late_bytes)
    assert cut <= late.seq
    ref, text = owner_row_source(late.row)
    assert write_owner_message(tmp_path, text, parent, client_message_id=late.row["client_message_id"],
                               origin_message_ref=ref, attachment_manifest=[staged])
    engine.create_result = "lost"
    result = json.loads(registry.execute_result("delegate_start", {}).text)
    assert result["status"] == "started", result
    new = result["invocation_id"]
    assert new == delegate_bootstrap_identity.read_identity(tmp_path, ctx.task_id)["invocation_id"] != old
    assert [item[0] for item in engine.creates] == [old, new]
    body = engine.creates[-1][2]
    _assert_assigned_body(body, result, selected=False)
    scope, copies = delivered(body)
    assert scope != first_scope and copies == {addressed: late_bytes}
    assert excluded.read_bytes() == opening_bytes and addressed.read_bytes() == late_bytes
    [accepted] = engine.commands.values()
    assert (accepted["key"], accepted["run"]) == (new, result["run_id"])


@pytest.mark.parametrize("fate", ["pending", "started"])
def test_assignment_claim_pending_or_accepted_cannot_reopen_first_start(tmp_path, assigned_start, fate):
    from ouroboros.delegate_bootstrap_identity import read_identity

    engine, task_id, initial, restore = assigned_start
    if fate == "pending":
        engine.settle_result = (200, {"requestDigest": "sha256:" + "a" * 64})
    initial()
    old = read_identity(tmp_path, task_id)["invocation_id"]
    registry, receipt = restore()
    assert receipt["invocation_state"] == fate and len(engine.creates) == 1, receipt
    again = json.loads(registry.execute_result("delegate_start", {}).text)
    assert again["reason"] == "replacement_requires_settlement", again
    # A continuation without words is no replacement: its own source decides, as its field says.
    continued = json.loads(registry.execute_result("delegate_start", {"continue_from": "run-elsewhere"}).text)
    assert continued["status"] != "started" and continued["reason"] != "replacement_requires_settlement", continued
    assert read_identity(tmp_path, task_id)["invocation_id"] == old and len(engine.creates) == 1


def test_overlapping_explicit_assignment_starts_replace_the_same_refusal_once(tmp_path, monkeypatch, assigned_start):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.delegate_shared import delegate_payload
    from ouroboros.subagent_runtime import delegate_start_entry
    from ouroboros.tools import delegate

    engine, task_id, initial, restore = assigned_start
    engine.create_result = "not_received"
    first, receipt = initial()
    assert receipt["claim_resolution"]["status"] == "refused"
    old = read_identity(tmp_path, task_id)["invocation_id"]
    second, _ = restore()
    engine.create_result = "lost"
    rendezvous, claim = Barrier(2, timeout=20), delegate.claimed_start_request

    def overlap(*args, **kwargs):
        assert kwargs["request"].get("reasoningMode") == "persistent"
        rendezvous.wait()
        return claim(*args, **kwargs)

    monkeypatch.setattr(delegate, "claimed_start_request", overlap)
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(lambda reg: delegate_payload(delegate_start_entry(reg._ctx)), (first, second)))
    [winner] = [item for item in results if item["status"] == "started"]
    [loser] = [item for item in results if item["status"] == "refused"]
    new = winner["invocation_id"]
    assert (loser["reason"], loser["invocation_id"]) == ("initial_start_already_claimed", new), loser
    assert [item[0] for item in engine.creates] == [old, new]
    assert [row["invocation_id"] for row in transport._rows(tmp_path, custody.START_REQUESTED)] == [old, new]


@pytest.mark.parametrize("second", ["accepted", "pending", "independent"])
def test_restore_does_not_reopen_first_inputs_over_another_assignment_start(tmp_path, assigned_start, second):
    from ouroboros.delegate_bootstrap_identity import read_identity

    engine, task_id, initial, restore = assigned_start
    invalid_settlement = (200, {"requestDigest": "sha256:" + "a" * 64})
    engine.create_result, engine.settle_result = "not_received", invalid_settlement
    registry, first = initial()
    old = first["pending_invocation_id"]
    _assert_assigned_body(engine.creates[0][2], c_record(tmp_path, old))

    args = {"prompt": "Check a different aspect."}
    if second == "independent":
        # Even identical assignment text does not turn this explicit new job into a replacement.
        args = {"subagent_id": "claim-fixture", "prompt": registry._ctx._configured_actor_bootstrap["canonical_work_order"]}
    if second != "pending":
        engine.create_result, engine.settle_result = "lost", None
    sibling = json.loads(registry.execute_result("delegate_start", args).text)
    sibling_id = sibling.get("pending_invocation_id") if second == "pending" else sibling["invocation_id"]
    assert c_record(tmp_path, sibling_id)["state"] == ("pending" if second == "pending" else "started")
    assert c_record(tmp_path, old)["state"] == "pending"
    assert sibling_id != old and len(engine.creates) == 2
    _assert_assigned_body(engine.creates[-1][2], sibling, persistent=False, selected=False)
    assert c_record(tmp_path, sibling_id)["work_order_fingerprint"] == c_record(tmp_path, old)["work_order_fingerprint"]

    engine.create_result, engine.settle_result = "lost", None
    resolved = transport._start(registry, retry_of=old)
    assert resolved["claim_resolution"]["status"] == "refused" and c_record(tmp_path, old)["state"] == "failed_definite"
    registry, receipt = restore()
    assert receipt["invocation_id"] == old and receipt["claim_resolution"]["status"] == "refused"
    assert len(engine.creates) == 2, "restore only observes"
    next_start = json.loads(registry.execute_result("delegate_start", {"prompt": "Check the final aspect."}).text)
    assert next_start["status"] == "started" and len(engine.creates) == 3, next_start
    selected = second == "independent"
    _assert_assigned_body(engine.creates[-1][2], next_start, persistent=selected, selected=selected)
    assert read_identity(tmp_path, task_id)["invocation_id"] == (next_start["invocation_id"] if selected else old)


def test_reopening_first_inputs_rechecks_new_assignment_custody_at_claim(tmp_path, monkeypatch, assigned_start):
    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.tools import delegate

    engine, task_id, initial, restore = assigned_start
    engine.create_result = "not_received"
    _, first = initial()
    assert first["claim_resolution"]["status"] == "refused"
    old = read_identity(tmp_path, task_id)["invocation_id"]
    registry, _ = restore()
    original = delegate.claimed_start_request
    sibling = "another-assignment-invocation"

    def accepted_by_host_first(drive, **kwargs):
        assert kwargs["after_initial_refusal"] == old and kwargs["request"]["reasoningMode"] == "persistent"
        # B prepared an ordinary request while A was pending. Its durable request lands after C selected defaults.
        with custody.actor_decision_lock(drive, task_id):
            assert custody.record_start_requested(drive, invocation_id=sibling, request={"prompt": "Check another aspect."},
                                                  **{key: kwargs[key] for key in (
                                                      "run_id", "task_id", "root_task_id", "parent_task_id", "route",
                                                      "selected_subagent_id", "config_fingerprint", "work_order_fingerprint",
                                                      "authority_fingerprint")})
        return original(drive, **kwargs)

    monkeypatch.setattr(delegate, "claimed_start_request", accepted_by_host_first)
    result = json.loads(registry.execute_result("delegate_start", {"prompt": "Check the final aspect."}).text)
    assert (result["reason"], result.get("invocation_id")) == ("initial_start_already_claimed", sibling), result
    assert read_identity(tmp_path, task_id)["invocation_id"] == old
    assert c_record(tmp_path, sibling)["state"] == "pending" and len(engine.creates) == 1
    assert [row["invocation_id"] for row in transport._rows(tmp_path, custody.START_REQUESTED)] == [old, sibling]


@pytest.mark.parametrize("fault", ["billing", "ambiguous-write"])
def test_only_pre_row_billing_refusal_preserves_the_previous_assignment_pointer(tmp_path, monkeypatch, assigned_start, fault):
    from ouroboros import usage_admission
    from ouroboros.delegate_bootstrap_identity import read_identity
    from ouroboros.usage_ledger import BillingAuthorityUnavailable

    engine, task_id, initial, restore = assigned_start
    engine.create_result = "not_received"
    registry, first = initial()
    assert first["claim_resolution"]["status"] == "refused"
    old = read_identity(tmp_path, task_id)
    old_id = old["invocation_id"]
    record = custody.record_start_requested
    claim_calls = list(engine.claim_requests)
    attempted = []

    def record_with_fault(drive, **kwargs):
        attempted.append(kwargs["invocation_id"])
        assert kwargs["request"]["reasoningMode"] == "persistent"
        if fault == "billing":
            with monkeypatch.context() as fault_scope:
                def unavailable(task, *_args):
                    assert task["id"] == task_id
                    raise BillingAuthorityUnavailable("Synthetic pre-row billing refusal.")

                fault_scope.setattr(usage_admission, "task_billing_fields", unavailable)
                return record(drive, **kwargs)
        assert record(drive, **kwargs)
        raise OSError("START_REQUESTED may have landed.")

    with monkeypatch.context() as fault_scope:
        fault_scope.setattr(custody, "record_start_requested", record_with_fault)
        result = json.loads(registry.execute_result("delegate_start", {}).text)
    [attempt] = attempted
    assert attempt != old_id
    assert engine.claim_requests == claim_calls and [item[0] for item in engine.creates] == [old_id]
    assert not engine.commands and not transport._rows(tmp_path, custody.STARTED, attempt)
    reason = "billing_authority_unavailable" if fault == "billing" else "replacement_custody_unknown"
    assert (result["status"], result["reason"]) == ("refused", reason), result
    assert "definitely_unrun" not in result and "claim_resolution" not in result, result
    assert "retry_hint" not in result and "pending_invocation_id" not in result, result
    [failure] = transport._rows(tmp_path, custody.START_FAILED, attempt)
    assert failure["definite"] is True and (failure["reason"], failure["run_id"]) == (reason, "")
    assert inv.RECEIPT not in failure

    requested = [row["invocation_id"] for row in transport._rows(tmp_path, custody.START_REQUESTED)]
    marker = read_identity(tmp_path, task_id)
    if fault == "ambiguous-write":
        # The request landed, but its empty claim slot was closed locally before POST.
        assert marker["invocation_id"] == attempt and requested == [old_id, attempt]
        refused = c_record(tmp_path, attempt)
        assert (refused["state"], refused["run_id"], refused[inv.CLAIM]) == ("failed_definite", "", None)
        assert inv.RECEIPT not in refused
        return
    # Publishing START_FAILED for a pre-row refusal does not create a readable request.
    assert result["billing_authority"] == "unreadable", result
    assert requested == [old_id] and c_record(tmp_path, attempt) is None
    assert marker == old
    registry, receipt = restore()
    assert receipt["invocation_id"] == old_id and [item[0] for item in engine.creates] == [old_id]
    engine.create_result = "lost"
    started = json.loads(registry.execute_result("delegate_start", {}).text)
    assert started["status"] == "started", started
    new = started["invocation_id"]
    assert new not in (attempt, old_id) and [item[0] for item in engine.creates] == [old_id, new]
    assert read_identity(tmp_path, task_id)["invocation_id"] == new
    _assert_assigned_body(engine.creates[-1][2], started)


@pytest.mark.parametrize("fault, reason", [
    ("body-storage", "start_request_row_unwritable"),
    ("pause-before-row", "owner_pause"),
    ("permission-before-row", "start_request_row_unwritable"),
    ("probe-before-row", "start_request_row_unwritable"),
    ("mkdir-before-row", "start_request_row_unwritable"),
    ("false-after-row", "start_request_row_unwritable"),
    ("permission-after-commit", "start_request_row_unwritable"),
    ("mkdir-after-commit", "start_request_row_unwritable"),
], ids=["body-storage", "pause-before-row", "permission-before-row", "probe-before-row", "mkdir-before-row",
        "false-after-row", "permission-after-commit", "mkdir-after-commit"])
def test_assignment_pointer_uses_start_request_write_boundary(tmp_path, monkeypatch, request, fault, reason):
    from contextlib import contextmanager
    from pathlib import Path

    from ouroboros import observability, owner_pause, platform_layer
    from ouroboros.delegate_bootstrap_identity import read_identity

    name_tier = fault.startswith(("permission-", "mkdir-"))
    publication_fault = name_tier or fault == "probe-before-row"
    if name_tier:
        from tests.test_store import publish

        publish(tmp_path, tier=store.TIER_NAME)
    engine, task_id, initial, restore = request.getfixturevalue("assigned_start")
    engine.create_result = "not_received"
    registry, first = initial()
    assert first["claim_resolution"]["status"] == "refused", first
    old = read_identity(tmp_path, task_id)
    old_id = old["invocation_id"]
    record, emit = custody.record_start_requested, custody.emit
    claim_calls = list(engine.claim_requests)
    attempted = []
    publications, denials = [], []

    def fail_body_storage(*_args, **_kwargs):
        raise OSError("Fixture could not save request bytes.")

    def lose_write_ack(drive, kind, payload, **kwargs):
        assert kind == custody.START_REQUESTED and payload["invocation_id"] == attempted[0]
        assert emit(drive, kind, payload, **kwargs)
        return False  # The local writer committed, even though this caller did not see success.

    def fail_at_publication(drive, kind, payload, **kwargs):
        assert kind == custody.START_REQUESTED and payload["invocation_id"] == attempted[0]
        publications.append(payload["event_id"])
        acquire, open_store = platform_layer.acquire_exclusive_file_lock, store.open_store
        file_identity = store.file_identity
        name_lock, mkdir = store.name_lock, Path.mkdir

        def fail_probe_once(path):
            if path == store.store_path(tmp_path) and not denials:
                denials.append(payload["invocation_id"])
                # Real probe types this as uninspectable, without a rollback receipt.
                raise OSError(errno.EMFILE, "Fixture could not inspect the current store.")
            return file_identity(path)

        def deny_once(path, *, outcome=None, **options):
            if path == tmp_path / "state" / store.LOCK_NAME and not denials:
                denials.append(payload["invocation_id"])
                outcome["reason"] = "permission"
                return None
            return acquire(path, outcome=outcome, **options)

        @contextmanager
        def fail_mkdir_at_name_lock(root, filename, **options):
            def fail_mkdir_once(path, *args, **kwargs):
                if path == tmp_path / "state" and not denials:
                    denials.append(payload["invocation_id"])
                    raise OSError(errno.EIO, "Fixture could not inspect the name lock's parent.")
                return mkdir(path, *args, **kwargs)

            with monkeypatch.context() as lock:
                if root == tmp_path and filename == store.LOCK_NAME:
                    lock.setattr(Path, "mkdir", fail_mkdir_once)
                with name_lock(root, filename, **options):
                    yield

        @contextmanager
        def committed_then_denied(root, **options):
            with open_store(root, **options) as txn:
                yield txn
            # Same lock failures, but from a lock taken after this row's COMMIT.
            with monkeypatch.context() as lock:
                if fault == "permission-after-commit":
                    lock.setattr(platform_layer, "acquire_exclusive_file_lock", deny_once)
                acquire_name = fail_mkdir_at_name_lock if fault == "mkdir-after-commit" else name_lock
                with acquire_name(root, store.LOCK_NAME, timeout_sec=0):
                    pytest.fail("The post-commit lock should have refused.")

        with monkeypatch.context() as patch:
            if fault == "permission-before-row":
                patch.setattr(platform_layer, "acquire_exclusive_file_lock", deny_once)
            elif fault == "probe-before-row":
                patch.setattr(store, "file_identity", fail_probe_once)
            elif fault == "mkdir-before-row":
                patch.setattr(store, "name_lock", fail_mkdir_at_name_lock)
            else:
                patch.setattr(store, "open_store", committed_then_denied)
            return emit(drive, kind, payload, **kwargs)

    def fault_at_request(drive, **kwargs):
        attempted.append(kwargs["invocation_id"])
        assert kwargs["request"]["reasoningMode"] == "persistent"
        with monkeypatch.context() as patch:
            if fault == "body-storage":
                patch.setattr(observability, "write_blob", fail_body_storage)
            elif fault == "pause-before-row":
                # Before the launch gate yields, as if Pause arrived during preparation.
                patch.setattr(owner_pause, "member_fence", lambda *_a, **_kw: {
                    "state": owner_pause.FENCE_REQUESTED, "reason": "owner_pause"})
            elif publication_fault:
                patch.setattr(custody, "emit", fail_at_publication)
            else:
                patch.setattr(custody, "emit", lose_write_ack)
            return record(drive, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(custody, "record_start_requested", fault_at_request)
        failed = json.loads(registry.execute_result("delegate_start", {}).text)
    [attempt] = attempted
    assert (failed["status"], failed["reason"]) == ("refused", reason), failed
    assert not {"pending_invocation_id", "retry_hint", "claim_resolution"}.intersection(failed), failed
    assert attempt != old_id and engine.claim_requests == claim_calls and not engine.commands
    assert [item[0] for item in engine.creates] == [old_id]
    if name_tier:
        assert store.probe(tmp_path) == ("present", store.TIER_NAME)
    if publication_fault:
        assert len(publications) == 1 and denials == [attempt], (publications, denials)
        assert failed["definitely_unrun"] is True

    pre_row = fault != "false-after-row" and not fault.endswith("-after-commit")
    expected = old_id if pre_row else attempt
    requested = [row["invocation_id"] for row in transport._rows(tmp_path, custody.START_REQUESTED)]
    assert requested == ([old_id] if pre_row else [old_id, attempt])
    marker = read_identity(tmp_path, task_id)
    assert marker["invocation_id"] == expected
    if pre_row:
        assert marker == old and c_record(tmp_path, attempt) is None
    else:
        assert c_record(tmp_path, attempt)["state"] == "failed_definite"

    registry, receipt = restore()
    assert receipt["invocation_id"] == expected and receipt["physical_start"] == "not_repeated", receipt
    assert [item[0] for item in engine.creates] == [old_id]
    engine.create_result = "lost"
    started = json.loads(registry.execute_result("delegate_start", {}).text)
    assert started["status"] == "started", started
    new = started["invocation_id"]
    assert new not in (old_id, attempt) and [item[0] for item in engine.creates] == [old_id, new]
    _assert_assigned_body(engine.creates[-1][2], started, persistent=pre_row, selected=pre_row)
    assert read_identity(tmp_path, task_id)["invocation_id"] == (new if pre_row else attempt)


@pytest.mark.parametrize("fault", ["admission", "first-read", "second-read"])
def test_first_tool_sender_returns_even_if_its_handoff_is_refused(tmp_path, monkeypatch, fault):
    from contextlib import contextmanager

    from ouroboros import delegate_resume, review_operation

    registry, engine = _tool(tmp_path, monkeypatch)
    real_read, real_admit = claims._read, delegate_resume._admit_start
    reads = 0

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("fixture store busy", reason="contention")

    @contextmanager
    def admit(*args):
        with monkeypatch.context() as patch:
            patch.setattr(inv, "_read", busy)
            with real_admit(*args):
                yield

    def read(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == (1 if fault == "first-read" else 2):
            busy()
        return real_read(*args, **kwargs)

    if fault == "admission":
        monkeypatch.setattr(delegate_resume, "_admit_start", admit)
    else:
        monkeypatch.setattr(claims, "_read", read)
    answer = transport._start(registry)
    key = answer["pending_invocation_id"]
    assert answer["reason"] == (delegate_resume.BUSY if fault == "admission" else delegate_resume.UNREADABLE)
    record = c_record(tmp_path, key)
    assert record["state"] == "pending" and record[inv.CLAIM] is None
    assert record[inv.CLAIM_RETURNED] is True
    [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert returned["request_event_id"] == requested["event_id"]
    assert returned["task_id"] == requested["task_id"] == record["task_id"] == registry._ctx.task_id
    sender = requested[inv.CLAIM_SENDER]
    assert sender == review_operation.controller_identity() == returned[inv.CLAIM_SENDER]
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    closed, = transport._sweep(tmp_path, engine)
    assert closed["action"] == "invocation_closed" and closed["reason"] == "engine_claim_not_issued"
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert not engine.claim_requests and not engine.creates and not engine.cancels


@pytest.mark.parametrize("request_kind", ["own", "different-event", "reserved"])
def test_ordinary_sender_lease_and_request_identity(tmp_path, monkeypatch, request_kind):
    from ouroboros.tools import delegate

    registry, engine = _tool(tmp_path, monkeypatch)
    register = delegate.claimed_start_request
    normal_operation = delegate.run_operation
    sender_events = []

    def publish(root, **facts):
        sender_events.append(facts.get("event_id"))
        if request_kind == "different-event":
            facts["event_id"] = "another-start-request"
        elif request_kind == "reserved":
            facts["handoff"] = inv.HANDOFF_UNSENT
        return register(root, **facts)

    def operation(source, function):
        [record] = custody.pending_invocations(tmp_path)
        key = record["invocation_id"]
        assert inv.CLAIM_RETURNED not in c_record(tmp_path, key)
        with engine.gateway() as gateway:
            _, observed = claims.settle_saved(tmp_path, gateway, record)
        assert observed["reason"] == ("engine_claim_first_handoff_reserved" if request_kind == "reserved"
                                      else "engine_claim_sender_active")
        return normal_operation(source, function)

    monkeypatch.setattr(delegate, "claimed_start_request", publish)
    monkeypatch.setattr(delegate, "run_operation", operation)
    result = transport._start(registry)
    if request_kind != "own":
        assert result.get("reason") == "engine_claim_lookup_only", result
        key = result["pending_invocation_id"]
        record = c_record(tmp_path, key)
        [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
        [sender_event] = sender_events
        assert sender_event and sender_event != "another-start-request"
        assert requested["event_id"] == ("another-start-request" if request_kind == "different-event" else sender_event)
        assert claims.first_handoff(record) is (request_kind == "reserved")
        assert record["state"] == "pending" and inv.CLAIM_RETURNED not in record
        assert not transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
        assert not engine.claim_requests and not engine.creates
    else:
        assert result["status"] == "started" and len(engine.creates) == len(engine.commands) == 1


class RegistrationClaimEngine(ClaimEngine):
    """Adds the addressed registry API to the same in-memory engine/store."""

    PROJECT = "prj-temporary"
    REGISTRY = "/v2/projects"

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        self.projects, self.releases, self.refused_releases = {}, [], 0

    def __call__(self, request):
        path, method = request.url.path, request.method
        if path == "/v2/operations":
            operations = super().__call__(request).json()["operations"]
            return httpx.Response(200, json={"operations": [*operations,
                {"method": "GET", "path": f"{self.REGISTRY}/:id/registration"},
                {"method": "POST", "path": f"{self.REGISTRY}/:id/release"}]})
        if path == self.REGISTRY:
            if method == "GET":
                return httpx.Response(200, json={"projects": [
                    {"id": project, "root": root} for root, project in self.projects.items()]})
            assert method == "POST" and request.headers["Idempotency-Key"]
            root = json.loads(request.read())["root"]
            created = root not in self.projects
            return httpx.Response(200, json={"id": self.projects.setdefault(root, self.PROJECT),
                                             "root": root, "storeId": self.store, "created": created})
        if path.startswith(self.REGISTRY + "/"):
            _, _, _, project, operation = path.split("/")
            fields = json.loads(request.read()) if method == "POST" else request.url.params
            root = fields["expectedRoot"]
            assert fields["expectedStoreId"] == self.store and self.projects[root] == project
            receipt = {"projectId": project, "root": root, "storeId": self.store}
            if operation == "release":
                assert method == "POST" and set(fields) == {"expectedRoot", "expectedStoreId"}
                if any(job["state"] in ("queued", "running") and pending["job"] == job_id
                       and pending["body"]["execution"]["workspaceRoot"] == root
                       for job_id, job in self.commands.items() for pending in self.pending.values()):
                    self.refused_releases += 1
                    return httpx.Response(409, json={"code": "project_has_active_run", "message": "unfinished work"})
                self.releases.append(project)
                del self.projects[root]
                return httpx.Response(200, json={**receipt, "state": "released"})
            assert operation == "registration" and method == "GET" and set(fields) == {"expectedRoot", "expectedStoreId"}
            return httpx.Response(200, json={**receipt, "state": "present"})
        return super().__call__(request)


def _shared_start_without_reply(root, engine, scope, workspace, task, key):
    """A different project's start in the registered folder; custody is committed before any wire send."""
    from ouroboros.task_results import write_task_result

    write_task_result(root, task, "running", root_task_id=task)
    request = {"prompt": task, "mode": "agent", "access": "workspace_write", "primaryHarness": "some-route",
               "scope": {"kind": "project", "root": scope},
               "execution": {"isolation": "live", "delegated": True, "workspaceRoot": workspace}}
    with engine.gateway() as gateway:
        mode = claims.opt_in(gateway)
        assert mode[inv.MODE] is True
        assert custody.record_start_requested(root, gateway=gateway, task_id=task, root_task_id=task,
            invocation_id=key, idempotency_key=key, route="some-route", request=request,
            project_id=engine.projects[scope], project_owned=False, project_persistent=True,
            daemon_store_id=engine.store, **mode)
        claim = wire.issue(gateway, wire.RUN, None, request, key)
        claim.pop("state")
        assert custody.emit(root, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(gateway, claim, request, key)


def test_claim_refusal_releases_one_registration_once_no_accepted_work_is_in_its_folder(tmp_path, monkeypatch):
    """The creator's own unanswered claim holds its registration here; another project's running work there makes the
    engine refuse the release; another project's START nobody accepted holds nothing on either side."""
    from ouroboros import delegate_registration_policy
    from ouroboros.task_results import write_task_result

    monkeypatch.setattr(delegate_registration_policy, "_CREATED_REPORTED", {})
    tmp_path = tmp_path.resolve()
    registry, engine = _tool(tmp_path, monkeypatch, RegistrationClaimEngine)
    folder = str(tmp_path)
    other = tmp_path / "other-project"
    other.mkdir()
    scope, project = str(other), engine.PROJECT
    engine.projects[scope] = "prj-existing"
    file = tmp_path / "keep.txt"
    file.write_text("the shared folder remains", encoding="utf-8")
    engine.create_result, engine.settle_result = "not_received", (503, {})
    creator = transport._start(registry)["pending_invocation_id"]
    owner = c_record(tmp_path, creator)["task_id"]
    key = current.owed_key(project, {"daemon_store_id": engine.store})

    def registration_rows(*, released=False):
        with store.open_store(tmp_path, write=False) as view:
            duties = view.set_rows(current.OWED)
        assert set(duties) == (set() if released else {key})
        if not released:
            assert (duties[key]["invocation_id"], duties[key]["registration_root"]) == (creator, folder)
        assert engine.releases == ([project] if released else [])
        assert engine.projects == ({scope: "prj-existing"} if released else {scope: "prj-existing", folder: project})

    # An unanswered settle cannot retire even an otherwise unused registration.
    write_task_result(tmp_path, owner, "completed", root_task_id=owner)
    held, = transport._sweep(tmp_path, engine)
    assert (held["invocation_id"], held["action"], held["reason"]) == (
        creator, "invocation_retained", "engine_claim_unsettled")
    assert engine.settle_requests[-1] == (creator, None)
    assert c_record(tmp_path, creator)["state"] == "pending"
    registration_rows()
    assert not engine.refused_releases, "its own unanswered claim holds it here: the engine is not asked"

    _shared_start_without_reply(tmp_path, engine, scope, folder, "live-owner", "live-use")
    job = engine.accept("live-use", engine.pending["live-use"]["body"], state="running")
    engine.pending["live-use"]["job"] = job
    engine.settle_result = None
    transport._sweep(tmp_path, engine, live={"live-owner"})
    assert engine.pending[creator]["sealed"] and c_record(tmp_path, creator)["state"] == "failed_definite"
    live, = transport._held(tmp_path, "live-use")
    assert not live.settled and engine.settle_requests[-1] == ("live-use", True)
    registration_rows()
    assert engine.refused_releases, "the engine refuses while the accepted run works in the folder"

    # Once that run ends, another start nobody accepted needs only the folder, which no release touches.
    _shared_start_without_reply(tmp_path, engine, scope, folder, "unknown-owner", "unknown-use")
    engine.commands[job]["state"] = "succeeded"
    write_task_result(tmp_path, "live-owner", "completed", root_task_id="live-owner")
    transport._sweep(tmp_path, engine, live={"unknown-owner"})
    assert current.run(tmp_path, live.run_id).settled
    assert engine.settle_requests[-1] == ("unknown-use", True)
    assert c_record(tmp_path, "unknown-use")["state"] == "pending"
    registration_rows(released=True)

    write_task_result(tmp_path, "unknown-owner", "completed", root_task_id="unknown-owner")
    closed, = transport._sweep(tmp_path, engine)
    assert (closed["invocation_id"], closed["action"], closed["claim_resolution"]["status"]) == (
        "unknown-use", "invocation_closed", "refused")
    assert engine.settle_requests[-1] == ("unknown-use", None) and engine.pending["unknown-use"]["sealed"]
    assert custody.pending_invocations(tmp_path) == []
    registration_rows(released=True)
    assert transport._sweep(tmp_path, engine) == []
    registration_rows(released=True)
    [retired] = transport._rows(tmp_path, custody.PROJECT_RETIRED)
    assert (retired["project_id"], retired["removal_outcome"]) == (project, "removed")
    assert [request[0] for request in engine.creates] == [creator, "live-use", "unknown-use"]
    assert list(engine.commands) == [job] and not engine.cancels
    assert file.read_text(encoding="utf-8") == "the shared folder remains"


@pytest.mark.parametrize("fault, explicit_retry", [
    ("claim_rollback", False), ("claim_ack_lost", False), ("return_rollback", False), ("return_ack_lost", False),
    ("claim_ack_lost", True),
])
def test_a_transient_custody_failure_leaves_the_return_available_to_recovery(tmp_path, monkeypatch, fault, explicit_retry):
    from ouroboros import review_operation

    registry, engine = _tool(tmp_path, monkeypatch)
    real_emit = custody.emit
    engine.create_result, engine.settle_result = "not_received", (503, {})
    affected = custody.ENGINE_CLAIM if fault.startswith("claim_") else custody.ENGINE_CLAIM_RETURNED
    fault_injected = False

    def failed_publication(root, kind, payload, **kwargs):
        nonlocal fault_injected
        if kind != affected or fault_injected:
            return real_emit(root, kind, payload, **kwargs)
        fault_injected = True
        if fault.endswith("ack_lost"):
            assert real_emit(root, kind, payload, **kwargs)
        return False

    monkeypatch.setattr(custody, "emit", failed_publication)
    held = transport._start(registry)
    key = held["pending_invocation_id"]
    saved = c_record(tmp_path, key)[inv.CLAIM]
    assert fault_injected and (saved is None if fault == "claim_rollback" else saved["claim_id"] == CLAIM_ID)
    creates = int(fault.startswith("return_"))
    assert len(engine.creates) == creates  # even a successful claim read-back after a lost ACK grants no create
    assert custody.pending_invocations(tmp_path)[0][inv.CLAIM] == saved
    opened = current.fold(custody.custody_rows(tmp_path))["open"][f"invocation:{key}"]
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert opened[inv.CLAIM] == saved and opened[inv.CLAIM_RETURNED] is True
    sender = review_operation.controller_identity()
    assert returned[inv.CLAIM_SENDER] == sender
    # A different controller, with no local sender state, knows the process still lives.
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    engine.settle_result = None
    if explicit_retry:
        closed = transport._start(registry, retry_of=key)
        assert closed["definitely_unrun"] is True and closed["claim_resolution"]["status"] == "refused"
    else:
        closed, = transport._sweep(tmp_path, engine)
        assert closed["action"] == "invocation_closed"
    assert len(engine.creates) == creates
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert bool(engine.pending[key]["sealed"]) is (saved is not None)


@pytest.mark.parametrize("closed_before_drain", [False, True], ids=["retry-local-write", "already-closed"])
def test_a_repeated_store_busy_owes_only_the_original_sender_return(tmp_path, monkeypatch, closed_before_drain):
    from ouroboros import custody_owed, review_operation

    registry, engine = _tool(tmp_path, monkeypatch)
    monkeypatch.setattr(custody_owed, "_FACTS", {})
    monkeypatch.setattr(custody_owed, "_wake", None)
    sender = review_operation.controller_identity()
    engine.create_result, engine.settle_result = "not_received", (503, {})
    real_publish = current.publish

    def busy(root, event, **kwargs):
        if event["type"] == custody.ENGINE_CLAIM_RETURNED:
            raise store.StoreBusy("fixture return write busy", reason="contention")
        return real_publish(root, event, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(current, "publish", busy)
        key = transport._start(registry)["pending_invocation_id"]
        assert custody_owed.labels() == [key]
        assert custody_owed.drain() == custody_owed.drain() == 1
        assert not transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    with monkeypatch.context() as observer:
        observer.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
        observer.setattr(review_operation, "controller_state", lambda _: "alive")
        engine.settle_result = (200, {}) if closed_before_drain else None
        transport._sweep(tmp_path, engine)
        assert engine.settle_requests[-1] == (key, True)  # no return proof from a failed local write
        before = c_record(tmp_path, key)
        assert before["state"] == ("failed_definite" if closed_before_drain else "pending")
    assert custody_owed.drain() == 0  # the real worker drains from the still-alive original process
    after = c_record(tmp_path, key)
    if closed_before_drain:
        assert after == before  # a durable closure wins; its earlier receipt is not rewritten
        assert not transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    else:
        assert after[inv.CLAIM_RETURNED] is True
        assert len(transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)) == 1
        monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
        monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
        transport._sweep(tmp_path, engine)
        assert engine.settle_requests[-1] == (key, None)
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert len(engine.creates) == 1 and not engine.commands and not engine.cancels


def test_another_producer_cannot_save_the_same_claim_or_seal_it_mid_issue(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    original = custody.emit

    def compete_at_commit(root, kind, payload, **kwargs):
        ok = original(root, kind, payload, **kwargs)
        if kind == custody.ENGINE_CLAIM and ok:
            # Same exact values, a different event id/sender. That transition
            # cannot give both callers authority to send the create.
            assert not original(root, kind, payload, **kwargs)
        return ok

    monkeypatch.setattr(custody, "emit", compete_at_commit)

    def competing_reader(key):
        # The second transport has no saved outcome of its own. Even explicitly joining
        # an existing key in this process cannot complete the active producer's start.
        record = {**c_record(tmp_path, key), "invocation_id": key}
        with engine.gateway() as gateway:
            _, read = claims.settle_saved(tmp_path, gateway, record)
        assert read["reason"] == "engine_claim_sender_active"

    engine.after_issue = competing_reader
    first = transport._start(registry)
    assert first["status"] == "started" and len(engine.creates) == 1
    assert len(transport._rows(tmp_path, custody.ENGINE_CLAIM)) == 1


def _pending(root, engine, *, scope="", handoff=None):
    from ouroboros.task_results import write_task_result

    write_task_result(root, "t-root", "running", root_task_id="t-root")
    kwargs = ({"handoff": handoff} if handoff else {})
    request = {"prompt": "Read without writing", "mode": "ask", "access": "readonly", "_thread_id": "th-1"} if scope else {
        "prompt": "Read without writing", "mode": "ask", "access": "readonly"}
    with engine.gateway() as gateway:
        claim_mode = claims.opt_in(gateway)
    assert claim_mode[inv.MODE] is True
    assert custody.record_start_requested(root, task_id="t-owner", root_task_id="t-root", invocation_id="pending",
        idempotency_key="pending", request=request, route="some-route", handshake_store_id=engine.store,
        source="review_substrate" if scope else "delegated_subagent", surface=scope, **claim_mode, **kwargs)
    return {**c_record(root, "pending"), "invocation_id": "pending"}


@pytest.mark.parametrize("projection", ["custody_open", inv.INVOCATIONS])
@pytest.mark.parametrize("damage", ["missing", "invalid", "legacy"])
def test_missing_or_damaged_projection_is_not_proof_of_no_create(tmp_path, projection, damage):
    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine)
    key = "invocation:pending" if projection == "custody_open" else "pending"
    with store.open_store(tmp_path, write=True) as txn:
        row = txn.get_row(projection, key)
        if damage == "legacy":
            txn.delete_row(projection, key)
        else:
            if damage == "missing":
                row.pop(inv.CLAIM)
            else:
                row[inv.CLAIM] = {"claim_id": "bad"}
            txn.put_row(projection, key, row)
    with engine.gateway() as gateway:
        _, answer = claims.settle_saved(tmp_path, gateway, record)
    assert answer["reason"] == "engine_claim_custody_unproven" and not engine.claim_requests


def test_the_sweep_watches_a_live_owner_even_with_no_local_worker(tmp_path, monkeypatch):
    from ouroboros import review_operation

    engine = ClaimEngine(tmp_path)
    _pending(tmp_path, engine)
    # The maintenance process has its own memory and an identity different from
    # the author who just committed the request and has not issued the claim yet.
    observed = dict(review_operation.controller_identity(), pid=99999)
    monkeypatch.setattr(review_operation, "controller_identity", lambda: observed)
    with monkeypatch.context() as m:
        m.setattr(review_operation, "controller_state", lambda sender: "alive")
        transport._sweep(tmp_path, engine, live={"t-owner"})
        assert c_record(tmp_path, "pending")["state"] == "pending"
        transport._sweep(tmp_path, engine, live=())  # even a missing supervisor row is not proof of worker exit
        assert c_record(tmp_path, "pending")["state"] == "pending"
    monkeypatch.setattr(review_operation, "controller_state", lambda sender: "dead")
    transport._sweep(tmp_path, engine, live=())
    assert c_record(tmp_path, "pending")["state"] == "failed_definite"
    assert not engine.claim_requests and not engine.creates


def test_pause_after_issue_leaves_the_saved_claim_without_a_create(tmp_path, monkeypatch):
    from ouroboros import owner_pause

    registry, engine = _tool(tmp_path, monkeypatch)
    original = owner_pause.admitted_again
    paused = False

    def pause(_key):
        nonlocal paused
        paused = True

    def gate(*, create=False):
        if paused:
            raise owner_pause.OwnerPauseRefused("owner_pause")
        original(create=create)

    engine.after_issue = pause
    monkeypatch.setattr(owner_pause, "admitted_again", gate)
    held = transport._start(registry)
    key = held["pending_invocation_id"]
    assert engine.claim_requests == [BASE + "/runs"] and not engine.creates
    assert c_record(tmp_path, key)[inv.CLAIM]["store_id"] == engine.store
    assert c_record(tmp_path, key)[inv.CLAIM_RETURNED] is True


@pytest.mark.parametrize("stage", ["before_issue", "before_create", "after_create"])
def test_a_control_refusal_never_seals_in_the_sender(tmp_path, monkeypatch, stage):
    from ouroboros import owner_pause

    registry, engine = _tool(tmp_path, monkeypatch)
    original = owner_pause.admitted_again
    paused = stage == "before_issue"

    def pause(*_args):
        nonlocal paused
        paused = True
        return httpx.Response(429, json={"code": "subscription_window_exhausted", "message": "spent",
                                         "context": {"resetsAt": NOW}})

    def gate(*, create=False):
        if paused:
            raise owner_pause.OwnerPauseRefused("owner_pause", held=True)
        original(create=create)

    if stage == "before_create":
        engine.after_issue = pause
    elif stage == "after_create":
        engine.before_create_reply = pause
    monkeypatch.setattr(owner_pause, "admitted_again", gate)
    result = transport._start(registry)
    assert not engine.settle_requests
    if stage == "before_issue":
        assert result["definitely_unrun"] and not engine.claim_requests
        assert len(transport._rows(tmp_path, custody.START_UNSENT)) == 1
    else:
        key = result["pending_invocation_id"]
        record = c_record(tmp_path, key)
        assert record["state"] == "pending" and record[inv.CLAIM_RETURNED]
        assert len(engine.creates) == (stage == "after_create")
        if stage == "after_create":
            assert record[inv.CLAIM_FAILURE]["status_code"] == 429
            assert record[inv.CLAIM_FAILURE]["reset_at"] == NOW


def test_dated_refusal_keeps_its_type_and_actions_beside_turn_closure(tmp_path):
    from ouroboros.gateways.claudexor import ClaudexorSubscriptionWindowExhausted
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_thread_continuity import start_review_thread_turn

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine, scope="scope_review")
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    engine.before_create_reply = lambda *_: httpx.Response(429, json={
        "code": "subscription_window_exhausted", "message": "window spent", "context": {"resetsAt": NOW},
        "requiredActions": ["Wait for the subscription reset"]})
    engine.settle_result = (200, {"status": "turn_sealed", "turnId": "turn-42", "sealedAt": NOW})
    with engine.gateway() as gateway, pytest.raises(ClaudexorSubscriptionWindowExhausted) as failed:
        def send():
            return start_review_thread_turn(gateway, "th-1", record["request"], idempotency_key="pending")

        run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=True))
    refusal = failed.value
    assert refusal.code == "subscription_window_exhausted" and refusal.reset_at == NOW and refusal.status_code == 429
    assert refusal.required_actions == ("Wait for the subscription reset",)
    assert refusal.claim_resolution["status"] == "turn_sealed" and refusal.claim_resolution["decided_at"] == NOW
    with store.open_store(tmp_path, write=False) as txn:
        saved = txn.get_row("custody_refused", "pending")["failure"]
    assert saved[inv.CLAIM_FAILURE]["code"] == refusal.code
    assert saved[inv.RECEIPT]["sealed_at"] == NOW and saved[inv.RECEIPT]["turn_id"] == "turn-42"


def test_a_foreign_observer_needs_the_send_return_not_the_worker_exit(tmp_path, monkeypatch):
    from ouroboros import review_operation
    from ouroboros.owner_pause import run_operation

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine)
    old = review_operation.controller_identity()
    foreign = dict(old, pid=99999)
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    engine.create_result, engine.settle_result = "not_received", (503, {})
    with engine.gateway() as gateway, pytest.raises(ClaudexorUnavailable, match="still pending"):
        def send():
            return gateway.start_run(record["request"], idempotency_key="pending")

        run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=True))
    assert c_record(tmp_path, "pending")[inv.CLAIM_RETURNED]
    rows = custody.custody_rows(tmp_path)
    with store.open_store(tmp_path, write=True) as txn:
        current.write_fold(txn, current.fold(r for r in rows if r["type"] != custody.ENGINE_CLAIM_RETURNED), replace=True)
    monkeypatch.setattr(review_operation, "controller_identity", lambda: foreign)
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "alive")
    engine.settle_result = None
    with engine.gateway() as gateway:
        _, read = claims.settle_saved(tmp_path, gateway, record)
        assert read["reason"] == "engine_claim_sender_unproven"
        assert engine.settle_requests[-1] == ("pending", True)
        with store.open_store(tmp_path, write=True) as txn:
            current.write_fold(txn, current.fold(rows), replace=False)
        _, read = claims.settle_saved(tmp_path, gateway, record)
    assert read["action"] == "invocation_closed"
    assert engine.settle_requests[-1] == ("pending", None) and len(engine.creates) == 1


def _paused_foreign_sender(root, busy, allow_return, returned, keep_alive):
    from ouroboros.owner_pause import OwnerPauseRefused, run_operation

    engine = ClaimEngine(root)
    record = _pending(root, engine)
    source = SimpleNamespace(drive_root=root, task_id="t-owner", root_task_id="t-root")
    try:
        with engine.gateway() as gateway:
            def hold_create(*_a):
                busy.set()  # wire.create has entered over the durably saved slot
                assert allow_return.wait(20)
                raise OwnerPauseRefused("owner_pause", held=True)

            engine.before_create_reply = hold_create
            run_operation(source, claims.armed(root, "pending", "t-owner", lambda: gateway.start_run(
                record["request"], idempotency_key="pending"), first=True))
    except OwnerPauseRefused:
        returned.set()
        assert keep_alive.wait(40)


def test_live_foreign_process_hands_back_only_its_finished_send(tmp_path):
    import multiprocessing

    runtime = multiprocessing.get_context("spawn")
    busy, release, returned, finish = (runtime.Event() for _ in range(4))
    child = runtime.Process(target=_paused_foreign_sender, args=(tmp_path, busy, release, returned, finish))
    child.start()
    try:
        assert busy.wait(20) and child.is_alive()
        record = c_record(tmp_path, "pending")
        engine = ClaimEngine(tmp_path)
        with engine.gateway() as gateway:
            wire.issue(gateway, wire.RUN, None, record["request"], "pending")  # the same fixture's recorded tuple
            _, active = claims.settle_saved(tmp_path, gateway, {**record, "invocation_id": "pending"})
            assert active["reason"] == "engine_claim_sender_unproven"
            assert engine.settle_requests == [("pending", True)]
            release.set()
            assert returned.wait(20) and child.is_alive()
            _, orphan = claims.settle_saved(tmp_path, gateway, {**record, "invocation_id": "pending"})
            assert orphan["action"] == "invocation_closed" and engine.settle_requests[-1] == ("pending", None)
    finally:
        release.set()
        finish.set()
        child.join(10)
        if child.is_alive():
            child.terminate()  # exact spawned fixture, never a name/PID scan
            child.join(5)
    assert child.exitcode == 0


@pytest.mark.parametrize("bad_context", [False, True])
def test_only_a_bound_superseded_reply_adds_the_head_to_a_definite_refusal(tmp_path, bad_context):
    from ouroboros.owner_pause import run_operation

    engine = ClaimEngine(tmp_path)
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-owner")
    body = {"prompt": "Continue", "continueFrom": "run-old", "mode": "ask", "access": "readonly"}
    engine.before_create_reply = lambda *_: httpx.Response(409, json={
        "code": "continuation_superseded", "retryable": False, "message": "superseded",
        "context": {"runId": "run-old", "head": "run-current", **({"storeId": "foreign"} if bad_context else {})}})
    with engine.gateway() as gateway:
        assert custody.record_start_requested(tmp_path, task_id="t-owner", invocation_id="pending",
            idempotency_key="pending", request=body, route="some-route", daemon_store_id=engine.store,
            continuation_of="run-old", **claims.opt_in(gateway))
        with pytest.raises(ClaudexorUnavailable) as error:
            run_operation(source, claims.armed(tmp_path, "pending", "t-owner", lambda: gateway.start_run(
                body, idempotency_key="pending"), first=True))
    assert error.value.status_code == 409 and error.value.claim_resolution["status"] == "refused"
    facts = claims.closed_result(c_record(tmp_path, "pending"))["facts"]
    assert facts.get("superseded_by_head") == (None if bad_context else "run-current")
    assert len(engine.creates) == 1 and engine.settle_requests == [("pending", None)]


def test_an_accepted_start_can_resume_its_cost_collection_after_lost_create_and_settle(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.settle_result = (503, {})
    payload = transport._start(registry)
    token = payload["pending_invocation_id"]
    assert c_record(tmp_path, token)["state"] == "pending" and not transport._held(tmp_path, token)
    engine.settle_result = None
    first = transport._sweep(tmp_path, engine)  # owner gone: settle, bind and read the real cost once
    transport._sweep(tmp_path, engine)
    held, = transport._held(tmp_path, token)
    assert first[0]["settled"] and held.cost_usd == 0.25
    assert len(engine.commands) == len(engine.creates) == 1
    assert len(transport._rows(tmp_path, custody.STARTED, token)) == 1


def test_refusal_releases_ended_members_start_without_resuming_its_owner(tmp_path, monkeypatch):
    from ouroboros import claudexor_daemon
    from ouroboros.control_actor import owner_door
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _fence, _park_root, _tail_tree, _tick

    engine = ClaimEngine(tmp_path)

    def lost(root):
        request = {"prompt": "lost reply", "mode": "ask", "access": "readonly"}
        with engine.gateway() as gateway:
            claim_mode = claims.opt_in(gateway)
            assert custody.record_start_requested(root, task_id="child-dead", root_task_id="root-1",
                invocation_id="lost", idempotency_key="lost", request=request, route="some-route",
                handshake_store_id=engine.store, **claim_mode)
            issued = wire.issue(gateway, wire.RUN, None, request, "lost")  # the sender died after saving, before create
        assert custody.emit(root, custody.ENGINE_CLAIM, {"invocation_id": "lost", "task_id": "child-dead",
            inv.CLAIM: {name: value for name, value in issued.items() if name != "state"}})

    queue, workers, _ = _tail_tree(tmp_path, monkeypatch, tail=lost)
    assert request_owner_pause("root-1", request_id="press")["ok"]
    assert _tick(queue) == []
    _park_root(tmp_path, monkeypatch, queue, workers)
    assert queue.resume_budget_paused_task("root-1")["error"] == "owner_pause_effects_unsettled"
    transport._sweep(tmp_path, engine, live=workers.RUNNING)
    assert engine.settle_requests == [("lost", True)] and not engine.creates
    assert _fence(tmp_path)["state"] == "requested" and c_record(tmp_path, "lost")["state"] == "pending"
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", engine.gateway)
    with owner_door("api_task_resume"):
        queue.resume_budget_paused_task("root-1")
    assert c_record(tmp_path, "lost")["state"] == "failed_definite"
    assert engine.settle_requests[-1] == ("lost", None) and not engine.creates and not engine.cancels


def _paused_lost_claim(root, monkeypatch, *, child=False, sender_returned=True, owner_ended=True):
    from ouroboros import claudexor_daemon, review_operation, server_maintenance
    from ouroboros.owner_pause import run_operation
    from ouroboros.task_results import write_task_result
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _park_root, _tail_tree, _tick

    member = "child-dead" if child else "root-1"
    source = SimpleNamespace(drive_root=root, task_id=member, root_task_id="root-1")
    engine = ClaimEngine(root)
    engine.create_result, engine.settle_result = "not_received", (503, {})

    def lost(_root):
        request = {"prompt": "one original start", "mode": "ask", "access": "readonly"}
        with engine.gateway() as gateway:
            assert custody.record_start_requested(root, task_id=member, root_task_id="root-1", invocation_id="lost",
                idempotency_key=custody.idempotency_key("ordinary", member), request=request, route="some-route",
                source="delegated_subagent",
                daemon_store_id=engine.store, **claims.opt_in(gateway))
            with monkeypatch.context() as sender, pytest.raises(ClaudexorUnavailable, match="still pending"):
                if not sender_returned:
                    sender.setattr(claims, "_record_return", lambda *_: None)  # that sender's return was never proved
                run_operation(source, claims.armed(root, "lost", member,
                    lambda: gateway.start_run(request, idempotency_key="lost"), first=True))

    queue, workers, _ = _tail_tree(root, monkeypatch, owner_status="running" if child else "failed", tail=lost)
    assert c_record(root, "lost").get(inv.CLAIM_RETURNED, False) is sender_returned
    if owner_ended:
        write_task_result(root, member, "completed", result="The answer was delivered.", _terminal_observed=True)
        if not child:
            workers.RUNNING.pop(member)
    assert request_owner_pause("root-1", request_id="press")["ok"]
    assert _tick(queue) == []
    if child:
        with monkeypatch.context() as park:
            _park_root(root, park, queue, workers)
    engine.settle_requests.clear()
    engine.settle_result = None
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "alive")
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_: engine.gateway())
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", engine.gateway)
    return queue, engine, server_maintenance


def test_periodic_pause_resolves_a_completed_roots_real_delegate_start(tmp_path, monkeypatch):
    from functools import partial

    from ouroboros import claudexor_daemon, review_operation, server_maintenance
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.owner_pause_control import request_owner_pause
    from tests._owner_pause_ended_helpers import _fence, _tail_tree, _tick

    queue, workers, _ = _tail_tree(tmp_path, monkeypatch, tail=lambda _: None)
    monkeypatch.setattr(transport, "_delegate_registry", partial(transport._delegate_registry, task_id="root-1"))
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    key = transport._start(registry)["pending_invocation_id"]
    record = c_record(tmp_path, key)
    [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert requested["task_id"] == record["task_id"] == record["root_task_id"] == "root-1"
    assert returned["request_event_id"] == requested["event_id"] and record[inv.CLAIM_RETURNED] is True
    host_key = record["idempotency_key"]
    assert host_key == requested["idempotency_key"] and host_key != key
    assert len(host_key) == 64 and len(key) == 32
    assert engine.creates == [(key, engine.store, record["request"])]
    write_task_result(tmp_path, "root-1", "completed", result="Already answered.", _terminal_observed=True)
    workers.RUNNING.pop("root-1")
    assert request_owner_pause("root-1", request_id="after-answer")["ok"]
    assert _tick(queue) == [] and _fence(tmp_path)["state"] == "requested"
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_: engine.gateway())
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", engine.gateway)
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    engine.settle_result = None
    engine.settle_requests.clear()
    server_maintenance._reconcile_delegated_runs(server_maintenance._live_task_ids)
    assert engine.settle_requests == [(key, None)]
    assert engine.pending[key]["sealed"] and c_record(tmp_path, key)["state"] == "failed_definite"
    assert claims.closed_result(c_record(tmp_path, key))["facts"]["claim_resolution"]["cost_kind"] == "unknown"
    _tick(queue)
    assert _fence(tmp_path)["release_reason"] == "late_work_settled" and not queue.RUNNING
    assert load_task_result(tmp_path, "root-1", strict=True)["result"] == "Already answered."
    assert len(engine.creates) == 1 and not engine.commands and not engine.cancels


@pytest.mark.parametrize("child", [False, True], ids=["answered-root", "ended-child-only"])
def test_periodic_pause_settles_the_returned_claim_without_resuming_any_member(tmp_path, monkeypatch, child):
    from ouroboros.task_results import load_task_result
    from tests._owner_pause_ended_helpers import _fence, _tick

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch, child=child)
    assert _fence(tmp_path)["state"] == "requested" and c_record(tmp_path, "lost")["state"] == "pending"
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert engine.settle_requests == [("lost", None)]
    assert c_record(tmp_path, "lost")["state"] == "failed_definite"
    with store.open_store(tmp_path, write=False) as txn:
        refusal = txn.get_row("custody_refused", "lost")["failure"]
    assert refusal[inv.RECEIPT]["claim_id"] == CLAIM_ID and refusal[inv.RECEIPT]["status"] == "refused"
    assert claims.closed_result(c_record(tmp_path, "lost"))["facts"]["claim_resolution"]["cost_kind"] == "unknown"
    _tick(queue)
    fence = _fence(tmp_path)
    assert fence["state"] == ("paused" if child else "released") and not fence.get("resume_grant")
    if child:
        assert [row["id"] for row in queue.PENDING] == ["root-1"] and "root-1" in queue.BUDGET_ROOT_FENCES
    else:
        assert fence["release_reason"] == "late_work_settled" and "root-1" not in queue.BUDGET_ROOT_FENCES
        assert load_task_result(tmp_path, "root-1", strict=True)["result"] == "The answer was delivered."
    assert len(engine.creates) == 1 and not engine.commands and not engine.cancels
    assert not queue.RUNNING


@pytest.mark.parametrize("change", ["owner_running", "sender_unreturned", "lease_busy", "fence_replaced", "fence_released",
    "same_fence_grant", "wrong_owner", "wrong_host_key", "foreign_store", "cancel", "panic", "generation_stopping"])
def test_periodic_pause_observes_without_deciding_when_handoff_proof_changes(tmp_path, monkeypatch, change):
    from contextlib import nullcontext
    from threading import Event

    from ouroboros import claudexor_daemon, task_store
    from ouroboros.owner_pause import launch_lock, next_fence, release_fence
    from tests._owner_pause_ended_helpers import _fence

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch, owner_ended=change != "owner_running",
                                                    sender_returned=change != "sender_unreturned")
    old = _fence(tmp_path)
    generation = Event()
    if change in ("wrong_owner", "wrong_host_key"):
        pending = custody.pending_invocations
        moved = {"task_id": "child-dead"} if change == "wrong_owner" else {"idempotency_key": custody.idempotency_key("another-request")}
        monkeypatch.setattr(custody, "pending_invocations", lambda root: [
            {**row, **moved} if row["invocation_id"] == "lost" else row for row in pending(root)])

    def gateway(**_):  # candidate was read; the final local gate must notice what changed before POST
        if change == "fence_replaced":
            with launch_lock(tmp_path, "root-1"):
                moved = next_fence("root-1", old, "next", {})
                task_store.patch_document(tmp_path, "root-1", lambda row: {**row, "owner_pause": moved})
                queue.BUDGET_ROOT_FENCES["root-1"]["fence_id"] = moved["fence_id"]
        elif change == "fence_released":
            with launch_lock(tmp_path, "root-1"):
                release_fence(tmp_path, "root-1", reason="owner_resume_tree", _wake=False)
        elif change == "same_fence_grant":
            with launch_lock(tmp_path, "root-1"):
                grant = {"grant_id": "grant-new", "owner_pause_fence_id": old["fence_id"], "authority": "explicit_resume"}
                task_store.patch_document(tmp_path, "root-1", lambda row: {
                    **row, "budget_pause": {"state": "resume_granted", "grant": grant}})
        elif change == "foreign_store":
            engine.store = "another-store"
        elif change == "cancel":
            from ouroboros.cancel_intents import active_intent, request_cancel

            request_cancel(tmp_path, "root-1", source="owner", allow_settled_target=True, scope="cascade")
            assert active_intent(tmp_path, "root-1", strict=True)
        elif change == "panic":
            from ouroboros.installation_stop import write_panic_input

            write_panic_input(tmp_path)  # only the test installation's durable signal, no worker to stop
        elif change == "generation_stopping":
            generation.set()
        return engine.gateway()

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", gateway)
    with (claims._send_lease(tmp_path, "lost") if change == "lease_busy" else nullcontext()):
        maintenance._reconcile_delegated_runs(maintenance._live_task_ids, stop_event=generation)
    expected = [] if change in ("wrong_owner", "wrong_host_key", "foreign_store", "generation_stopping") else [("lost", True)]
    assert engine.settle_requests == expected
    assert c_record(tmp_path, "lost")["state"] == "pending"
    assert _fence(tmp_path)["state"] == ("released" if change == "fence_released" else "requested")
    assert len(engine.creates) == 1 and not engine.cancels


def test_periodic_pause_claim_reads_durable_authority_off_the_queue_lock(tmp_path, monkeypatch):
    from ouroboros import cancel_intents, delegate_recovery, delegate_terminal, installation_stop, owner_pause, task_store

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch)
    reads, checks, sends = [], [], []
    prepare_check = claims.paused_sweep_check

    def watch_decision(*args):
        check = prepare_check(*args)
        if check is None:
            return None

        def checked(raw):
            start = len(reads)
            allowed = check(raw)
            checks.append((allowed, start, len(reads)))
            return allowed

        return checked

    def watch(module, name):
        original = getattr(module, name)

        def checked(*args, **kwargs):
            reads.append((name, queue._queue_lock._is_owned()))
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, checked)

    probes = ((delegate_recovery, "owner_has_reserved_custody"), (owner_pause, "launch_lock"),
              (claims, "_current"), (owner_pause, "read_fence"), (owner_pause, "answered_phase_work"),
              (task_store, "signature"), (cancel_intents, "active_intents"), (installation_stop, "installation_panic"))
    for module, name in probes:
        watch(module, name)
    watch(delegate_terminal, "_refresh_custody_cost")
    monkeypatch.setattr(claims, "paused_sweep_check", watch_decision)
    engine.before_settle_reply = lambda _: sends.append((len(reads), queue._queue_lock._is_owned()))
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)

    assert engine.settle_requests == [("lost", None)]
    assert c_record(tmp_path, "lost")["state"] == "failed_definite"
    (sent_at, locked_at_send), = sends
    assert not locked_at_send
    # Include preparation, but require each proof to be read again at the actual decision.
    assert not [name for name, owned in reads[:sent_at] if owned]
    (allowed, first, last), = checks
    assert allowed is True and last <= sent_at
    assert {name for name, _ in reads[first:last]} == {name for _, name in probes}
    # Terminal cost reconciliation still runs; its later ownership checks are not admission reads.
    assert "_refresh_custody_cost" in {name for name, _ in reads[sent_at:]}


@pytest.mark.parametrize("moved", ["latch_removed", "latch_replaced", "member_parked", "durable_released"])
def test_periodic_pause_claim_rechecks_authority_at_the_handoff(tmp_path, monkeypatch, moved):
    from ouroboros import installation_stop, owner_pause
    from tests._owner_pause_ended_helpers import _fence

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch)
    old = _fence(tmp_path)
    original = installation_stop.installation_panic

    def later_panic_read(root, **kwargs):
        if moved == "durable_released":  # A census can publish this without the launch lock, before removing Q's latch.
            owner_pause.set_fence_state(root, "root-1", fence_id=old["fence_id"], state="released",
                                        expected_state=old["state"], release_reason="late_work_settled")
            return original(root, **kwargs)
        # Change only Q's facts, during a file-backed control read. Durable fence and signatures still match.
        with queue._queue_lock:
            if moved == "latch_removed":
                queue.BUDGET_ROOT_FENCES.pop("root-1", None)
            elif moved == "latch_replaced":
                queue.BUDGET_ROOT_FENCES["root-1"]["fence_id"] = "replacement"
            else:
                queue.PENDING.append({"id": "root-1", "root_task_id": "root-1"})
        return original(root, **kwargs)

    monkeypatch.setattr(installation_stop, "installation_panic", later_panic_read)
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert engine.settle_requests == [("lost", True)]
    assert c_record(tmp_path, "lost")["state"] == "pending"
    assert len(engine.creates) == 1 and not engine.cancels


@pytest.mark.parametrize("accepted", [False, True], ids=["sealed-refusal", "late-acceptance"])
def test_periodic_pause_keeps_the_exact_reply_after_the_handoff_even_if_pause_releases(tmp_path, monkeypatch, accepted):
    from ouroboros.owner_pause import launch_lock, release_fence
    from tests._owner_pause_ended_helpers import _fence

    queue, engine, maintenance = _paused_lost_claim(tmp_path, monkeypatch)
    if accepted:
        claim = engine.pending["lost"]
        claim["job"] = engine.accept("lost", claim["body"], state="running")

    def owner_control_after_handoff(observe):
        assert observe is None and not queue._queue_lock._is_owned()
        with launch_lock(tmp_path, "root-1", wait=False):
            release_fence(tmp_path, "root-1", reason="owner_resume_tree", _wake=False)

    engine.before_settle_reply = owner_control_after_handoff
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert _fence(tmp_path)["release_reason"] == "owner_resume_tree"
    assert engine.settle_requests == [("lost", None)] and not engine.cancels and len(engine.creates) == 1
    assert c_record(tmp_path, "lost")["state"] == ("started" if accepted else "failed_definite")
    kind = custody.STARTED if accepted else custody.START_FAILED
    assert len(transport._rows(tmp_path, kind, "lost")) == 1
    if accepted:
        held, = transport._held(tmp_path, "lost")
        assert not held.settled  # binding is a fact, not a stale Pause's stop
        engine.commands[engine.pending["lost"]["job"]]["state"] = "succeeded"
    maintenance._reconcile_delegated_runs(maintenance._live_task_ids)
    assert len(transport._rows(tmp_path, kind, "lost")) == 1 and engine.settle_requests == [("lost", None)]


def test_a_selected_review_handoff_can_send_once_and_then_rejoin(tmp_path):
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_operation import controller_identity
    from ouroboros.review_session_custody import rejoin_recorded_review
    from ouroboros.review_thread_continuity import start_review_thread_turn, thread_turn_request

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine, scope="scope_review", handoff=inv.HANDOFF_UNSENT)
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    invocation = SimpleNamespace(retry_state={"pending_invocation_id": "pending"}, operation_id="")
    with engine.gateway() as gateway:
        _, holding = claims.settle_saved(tmp_path, gateway, record)
        assert holding["reason"] == "engine_claim_first_handoff_reserved"
        engine.settle_result = (503, {})

        def send():
            assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": "pending", "task_id": "t-owner",
                                                                   inv.CLAIM_SENDER: controller_identity()})
            return start_review_thread_turn(gateway, "th-1", record["request"], idempotency_key="pending")

        with pytest.raises(ClaudexorUnavailable, match="still pending"):
            run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=False, required=True))
        engine.settle_result = None
        current_record = c_record(tmp_path, "pending")
        run, held, _ = rejoin_recorded_review(invocation, tmp_path, gateway, current_record, "", None)
    assert run == held.run_id and len(engine.creates) == 1
    assert engine.creates[0][2] == thread_turn_request(record["request"])


def test_reset_only_retires_an_empty_review_reservation_after_its_sender_died(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_reconcile, review_operation

    engine = ClaimEngine(tmp_path)
    _pending(tmp_path, engine, scope="scope_review", handoff=inv.HANDOFF_UNSENT)
    monkeypatch.setattr(delegate_custody_reconcile, "attach_only_gateway", engine.gateway)
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "alive")
    delegate_custody_reconcile.observe_review_pending_starts(tmp_path)
    assert c_record(tmp_path, "pending")["state"] == "pending"
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: "dead")
    delegate_custody_reconcile.observe_review_pending_starts(tmp_path)
    assert c_record(tmp_path, "pending")["state"] == "failed_definite"
    assert not engine.claim_requests and len(transport._rows(tmp_path, custody.START_UNSENT)) == 1


@pytest.mark.parametrize("sender, claim, state", [
    ("dead", "open", "failed_definite"), ("dead", "consumed", "started"), ("dead", "", "failed_definite"),
    ("alive", "open", "pending")], ids=["refused", "accepted", "never-saved", "still-sending"])
def test_an_ended_reviews_lost_claim_ends_by_its_own_decision(tmp_path, monkeypatch, sender, claim, state):
    """A start that creates only through a claim ends by it once its sender is proven gone: the engine seals its refusal,
    which closes the start, or names the run it accepted; a claim never saved created nothing and closes it with no
    settlement asked. A sender that may still create is only watched."""
    from ouroboros import delegate_custody_reconcile, review_operation
    from ouroboros.task_results import write_task_result

    engine = ClaimEngine(tmp_path)
    body = _pending(tmp_path, engine, scope="plan_review")["request"]
    write_task_result(tmp_path, "t-owner", "completed", result="done")
    if claim:
        with engine.gateway() as gateway:
            issued = wire.issue(gateway, wire.TURN, "th-1", body, "pending")
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": "pending", "task_id": "t-owner",
            inv.CLAIM: {name: value for name, value in issued.items() if name != "state"}})
    if claim == "consumed":
        engine.pending["pending"]["job"] = engine.accept("pending", body, state="succeeded")
    monkeypatch.setattr(delegate_custody_reconcile, "attach_only_gateway", engine.gateway)
    server = dict(review_operation.controller_identity(), pid=99999)  # not the process that recorded this start
    monkeypatch.setattr(review_operation, "controller_identity", lambda: server)
    monkeypatch.setattr(review_operation, "controller_state", lambda _sender: sender)

    outcomes = delegate_custody_reconcile.look_up_ended_review_starts(tmp_path, lambda _task: False, lambda: True)
    assert [row["action"] for row in outcomes] == {
        "failed_definite": ["invocation_closed"], "started": ["accepted_start_bound"], "pending": []}[state]
    assert c_record(tmp_path, "pending")["state"] == state and not engine.creates and not engine.lookups
    assert engine.settle_requests == ([("pending", True if sender == "alive" else None)] if claim else [])
    assert all("start_lookup" not in row for row in custody.pending_invocations(tmp_path))


def test_an_accepted_claims_kept_receipt_beside_a_failed_read_is_no_new_answer(tmp_path, monkeypatch):
    """The engine accepted the start and no longer keeps its command: that stands until another release serves. A read that
    release does not answer yet repeats the kept receipt, says nothing new, and the start is asked for again."""
    from ouroboros import delegate_custody_reconcile
    from ouroboros.gateways.claudexor import ClaudexorGateway
    from ouroboros.task_results import write_task_result
    from tests import _delegated_transport_shared as transport

    engine = ClaimEngine(tmp_path)
    body = _pending(tmp_path, engine, scope="plan_review")["request"]
    write_task_result(tmp_path, "t-owner", "completed", result="done")
    with engine.gateway() as gateway:
        issued = wire.issue(gateway, wire.TURN, "th-1", body, "pending")
    assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": "pending", "task_id": "t-owner",
        inv.CLAIM: {name: value for name, value in issued.items() if name != "state"}})
    monkeypatch.setattr(delegate_custody_reconcile, "attach_only_gateway", engine.gateway)

    def look():
        outcomes = delegate_custody_reconcile.look_up_ended_review_starts(tmp_path, lambda _task: False, lambda: True)
        return outcomes, [row["start_lookup"] for row in custody.pending_invocations(tmp_path)], len(engine.settle_requests)

    engine.settle_result = (200, {"status": "accepted_unavailable", "acceptedAs": {"kind": "job", "id": "job-1"},
                                  "turnId": "turn-1", "reason": "generation_unavailable"})
    outcomes, [said], asked = look()
    assert (outcomes, said["reason"], asked) == ([], "accepted_start_unbound", 1) and look() == ([], [said], 1)
    monkeypatch.setattr(transport, "CLAUDEXOR_MIN_VERSION", "99.0.0")
    engine.settle_result = (503, {})
    assert look() == ([], [said], 2)
    with monkeypatch.context() as moved:  # greeted, then its descriptor moved: the claim's own store was not asked at all
        greeted = iter([engine.store])
        moved.setattr(ClaudexorGateway, "store_identity", property(lambda _gateway: next(greeted, "")))
        assert look() == ([], [said], 2)
    engine.settle_result = None
    engine.pending["pending"]["job"] = engine.accept("pending", body, state="succeeded")
    [bound], left, asked = look()
    assert (bound["action"], left, asked) == ("accepted_start_bound", [], 3) and not engine.creates


@pytest.mark.parametrize("match", [True, False])
def test_remote_stop_placeholder_allows_only_the_same_accepted_job_to_be_recovered(tmp_path, match):
    from ouroboros.execution_domain import REMOTE_ENGINE
    from ouroboros.remote_stops import PANIC_STOP_UNCONFIRMED

    engine = ClaimEngine(tmp_path)
    ref = {"kind": REMOTE_ENGINE, "connection": "test", "store": engine.store}
    body = {"prompt": "test", "mode": "ask", "access": "readonly"}
    with engine.gateway() as gateway:
        gateway.engine_ref = ref
        assert custody.record_start_requested(tmp_path, task_id="t-owner", invocation_id="pending",
            idempotency_key="pending", request=body, route="some-route", daemon_store_id=engine.store,
            engine_ref=ref, **claims.opt_in(gateway))
        issued = wire.issue(gateway, wire.RUN, None, body, "pending")
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": "pending", "task_id": "t-owner",
            inv.CLAIM: {k: v for k, v in issued.items() if k != "state"}})
        job = engine.pending["pending"]["job"] = engine.accept("pending", body, run=False)
        assert custody.emit(tmp_path, custody.CONTAINMENT_FAULT, {"invocation_id": "pending", "task_id": "t-owner",
            "run_id": job if match else "job-other", "engine_ref": ref, "reason": PANIC_STOP_UNCONFIRMED})
        run = engine.bind_run(job)
        record = {**c_record(tmp_path, "pending"), "invocation_id": "pending"}
        accepted, outcome = claims.settle_saved(tmp_path, gateway, record, bind=False)
        if match:
            assert accepted.run_id == job != run
            assert accepted.facts["jobId"] == job and accepted.facts["runId"] == run
        else:
            assert accepted is None and outcome["reason"] == "engine_claim_malformed_handle"
        assert engine.settle_requests == [("pending", True)]
        engine.settle_result = (200, {})  # a refusal must never erase its provisional stop
        assert claims.settle_saved(tmp_path, gateway, record, bind=False)[0] is None
        assert c_record(tmp_path, "pending")["state"] == "pending"


@pytest.mark.parametrize("flavor", ["ordinary", "connection-test", "old-connection-test-placeholder"])
def test_a_verified_remote_stop_keeps_its_job_until_started_and_bills_the_binding_once(tmp_path, monkeypatch, flavor):
    from ouroboros import execution_domain, remote_deadline, remote_stops, usage_store
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    class ImmediateStop(ClaimEngine):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path.endswith("/control"):
                self.commands[self.cancels[-1]].update(state="cancelled", seq=17)
            return response

    engine = ImmediateStop(tmp_path)
    ref = {"kind": execution_domain.REMOTE_ENGINE, "connection": "test", "store": engine.store,
           "ssh_host": "fixture", "engine_home": "/fixture", "principal": "SHA256:fixture-host-key/1000"}
    body = {"prompt": "test", "mode": "ask", "access": "readonly", "model": "my-model"}
    # As Settings' test_session submits it: the invocation is its owner, with no queue task.
    probe = flavor != "ordinary"
    task = "test-connection" if probe else "t-owner"
    key = task if probe else "pending"
    category = "connection_test" if probe else "subagent"
    source = remote_stops.SWEEP_OWNED_SOURCE if probe else "delegated_subagent"

    def gateway():
        client = engine.gateway()
        client.engine_ref = ref
        return client

    monkeypatch.setattr(execution_domain, "engine_factory", lambda *_a, **_kw: gateway)
    monkeypatch.setattr(remote_deadline, "mark_owed", lambda *_a: None)
    monkeypatch.setattr(remote_deadline, "note_stop_requested", lambda *_a, **_kw: "recorded")
    monkeypatch.setattr(remote_stops, "grant_found", lambda *_a: "marked")
    if not probe:
        write_task_result(tmp_path, task, "running", root_task_id=task)

    def lose_queued_reply(key, request):
        engine.pending[key]["job"] = engine.accept(key, request, run=False)
        raise httpx.ReadTimeout("the queued job's create reply was lost")

    engine.before_create_reply = lose_queued_reply
    with gateway() as client:
        with usage_scope(UsageScope(task_id=task, root_task_id=task, category=category, source=source,
                                    non_task_operation=probe)):
            assert custody.record_start_requested(tmp_path, task_id=task, root_task_id=task, invocation_id=key,
                idempotency_key=key, request=body, route="some-route", daemon_store_id=engine.store,
                engine_ref=ref, category=category, source=source, **claims.opt_in(client))
        issued = wire.issue(client, wire.RUN, None, body, key)
        claim = {name: value for name, value in issued.items() if name != "state"}
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(client, claim, body, key)
    job = engine.pending[key]["job"]
    remote_stops.record_owed_stops(tmp_path, runs=[], starts=custody.pending_invocations(tmp_path))
    real_emit = custody.emit
    monkeypatch.setattr(remote_stops, "_LOOKED_UP", {})

    def attempts(root):
        if not (root / usage_store.STORE_REL).exists():
            return []  # This fixture has no legacy money journal to import.
        with usage_store.hold(root, write=False, migrate=False) as ledger:
            rows = ledger.attempt_rows()
        return usage_store.decode_attempts(rows)

    binding_attempts = []

    def refuse_binding_after_stop(root, kind, payload, **kw):
        if kind == custody.STARTED:
            binding_attempts.append((engine.cancels.copy(), attempts(root)))
            return False
        return real_emit(root, kind, payload, **kw)

    with monkeypatch.context() as fault:
        fault.setattr(custody, "emit", refuse_binding_after_stop)
        transport._sweep(tmp_path, engine)  # the Stop reaches the job despite the refusal to publish STARTED
    assert binding_attempts == [([job], [])]
    placeholder = current.run(tmp_path, job)
    assert placeholder is not None and placeholder._pending_stop_binding and not remote_stops.owed(placeholder)
    assert not placeholder.started_ts and engine.cancels == [job]
    assert placeholder.terminal_state == "cancelled" and placeholder.terminal_source
    assert not placeholder.ledger_recorded and c_record(tmp_path, key)["state"] == "pending"
    assert not attempts(tmp_path)
    transport._sweep(tmp_path, engine)  # the invocation lookup is paced; do not repeat the confirmed Stop
    stop = current.run(tmp_path, job)
    assert stop._pending_stop_binding and not remote_stops.owed(stop)
    assert stop.terminal_state == "cancelled" and stop.terminal_source
    assert not stop.ledger_recorded and c_record(tmp_path, key)["state"] == "pending"
    assert not transport._rows(tmp_path, custody.STARTED, key) and engine.cancels == [job]
    if flavor == "old-connection-test-placeholder":
        with store.open_store(tmp_path, write=True) as txn:
            saved = txn.custody_row(job)
            txn.put_custody(job, {**saved, "category": "subagent"}, state=current.HELD)

    original = read_actor_source_bytes(tmp_path, stop.task_id, stop.terminal_source)
    observed = json.loads(original)
    assert observed == engine._detail(job) and observed["summary"]["runId"] is None
    assert not attempts(tmp_path)

    run = engine.bind_run(job, state="cancelled")
    refreshed = engine._detail(job)

    def bind_over_the_saved_end(root, kind, payload, **kw):
        if kind != custody.STARTED:
            return real_emit(root, kind, payload, **kw)
        assert payload["run_id"] == job and payload["invocation_id"] == key
        # The run sweep precedes the pending-start sweep. It may refresh the job's
        # terminal observation before STARTED, but must not book the provisional job.
        before = current.run(root, job)
        assert before._pending_stop_binding and not before.started_ts and not remote_stops.owed(before)
        assert before.terminal_state == "cancelled" and before.observation_seq == refreshed["lastSeq"]
        assert before.observation_seq > stop.observation_seq and before.terminal_source != stop.terminal_source
        prior = read_actor_source_bytes(root, before.task_id, before.terminal_source)
        assert json.loads(prior) == refreshed and refreshed["summary"]["runId"] == run
        assert not before.settled and not before.ledger_recorded and not attempts(root)

        landed = real_emit(root, kind, payload, **kw)
        assert landed
        bound = current.run(root, job)  # before any post-bind remote read can refresh it
        assert (bound.terminal_state, bound.terminal_reason, bound.observation_seq, bound.terminal_source) == (
            before.terminal_state, before.terminal_reason, before.observation_seq, before.terminal_source)
        assert bound.started_ts and not getattr(bound, "_pending_stop_binding", False) and not remote_stops.owed(bound)
        assert not bound.settled and not bound.ledger_recorded and not attempts(root)
        assert read_actor_source_bytes(root, bound.task_id, bound.terminal_source) == prior
        return landed

    monkeypatch.setattr(custody, "emit", bind_over_the_saved_end)
    monkeypatch.setattr(remote_stops, "_LOOKED_UP", {})  # next due lookup, now returns job and its assigned run
    transport._sweep(tmp_path, engine)
    transport._sweep(tmp_path, engine)
    result = c_record(tmp_path, key)
    assert (result["state"], result["run_id"], result["accepted_start_state"]) == ("started", job, "cancelled")
    assert custody.pending_invocations(tmp_path) == [] and current.run(tmp_path, run) is None
    final = current.run(tmp_path, job)
    assert final.settled and final.ledger_recorded and final.terminal_state == "cancelled"
    assert final.route_id == "some-route" and final.cost_usd == 0.25
    assert read_actor_source_bytes(tmp_path, stop.task_id, stop.terminal_source) == original
    kinds = (custody.TERMINAL_OBSERVED, custody.STARTED, custody.LEDGER_RECORDED, custody.SETTLED)
    chain = [row for row in custody.custody_rows(tmp_path) if row.get("run_id") == job and row["type"] in kinds]
    assert [row["type"] for row in chain] == [custody.TERMINAL_OBSERVED, *kinds]
    assert chain[0]["source_ref"] == stop.terminal_source and chain[1]["source_ref"] == final.terminal_source
    [charge] = attempts(tmp_path)
    assert (charge["run_id"], charge["subscription_route"], charge["cost_usd"]) == (job, "some-route", 0.25)
    assert (charge["kind"], charge["state"], charge["cost_final"]) == ("subscription_session", "settled", True)
    assert (charge["task_id"], charge["root_task_id"]) == (task, task)
    assert charge["category"] == final.category == category and charge["source"] == final.source == source
    assert placeholder.category == ""  # no category on a transient Stop row before STARTED
    assert engine.cancels == [job] and engine.creates == [(key, engine.store, body)]
    assert [path for path in engine.claim_requests if not path.endswith("/settle")] == [
        f"{BASE}/runs", f"{BASE}/{CLAIM_ID}/runs"]


def test_an_older_engine_still_uses_plain_start(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.support = False
    result = transport._start(registry)
    assert result["status"] == "started" and len(engine.creates) == 1
    assert not engine.claim_requests and inv.MODE not in c_record(tmp_path, result["invocation_id"])


@pytest.mark.parametrize("fault", ["admission", "first-claim-read", "second-claim-read", "accepted"])
def test_fresh_review_sender_returns_its_exact_start_even_before_claim_entry(tmp_path, monkeypatch, fault):
    from contextlib import contextmanager

    from ouroboros import delegate_resume, execution_domain, review_operation
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result

    task = "review-owner"
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)
    engine = ClaimEngine(tmp_path)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    real_admit, real_read = delegate_resume._admit_start, claims._read
    stamps, tokens = [], []
    reads = 0

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("fixture store busy", reason="contention")

    @contextmanager
    def admit(*args, wait=True):
        with monkeypatch.context() as patch:
            patch.setattr(inv, "_read", busy)
            with real_admit(*args, wait=wait):
                yield

    def read(*args, **kwargs):
        nonlocal reads
        if tokens:
            reads += 1
            if reads == (1 if fault == "first-claim-read" else 2):
                busy()
        return real_read(*args, **kwargs)

    def checkpoint(key):
        assert stamps == ["paid"]
        record = c_record(tmp_path, key)
        assert record[inv.CLAIM] is None and not record.get(inv.CLAIM_RETURNED)
        # An adviser may observe the slot but cannot close it while this sender owns submission.
        with engine.gateway() as gateway:
            _, live = claims.settle_saved(tmp_path, gateway, {**record, "invocation_id": key}, adviser_check=lambda: True)
        assert live["action"] == "invocation_retained"
        tokens.append(key)

    if fault == "admission":
        monkeypatch.setattr(delegate_resume, "_admit_start", admit)
    elif fault != "accepted":
        monkeypatch.setattr(claims, "_read", read)

    state = {}
    invocation = SessionInvocation(task, "scope_review", "seat", 10, operation_id="review-op", retry_state=state,
                                   session_route=DelegationRoute("some-route"),
                                   dispatch_stamp=lambda: stamps.append("paid"), pending_invocation_checkpoint=checkpoint)
    launch = {"prompt": "Read this frozen subject", "root": str(tmp_path), "custody_drive": tmp_path,
              "invocation": invocation}
    if fault == "accepted":
        result = run_delegated_review_session(**launch)  # engine accepts once, loses the create reply; settle recovers it
        assert (result["run_id"], result["text"], result["spend"]) == ("run-1", "the complete answer", 0.25)
        assert len(engine.creates) == len(engine.commands) == 1 and state == {}
        [key] = tokens
        assert engine.creates[0][0] == key and engine.creates[0][2]["access"] == "readonly"
        assert not transport._rows(tmp_path, custody.START_UNSENT, key)
        return

    with pytest.raises(ReviewRouteUnavailable) as refusal:
        run_delegated_review_session(**launch)
    assert refusal.value.code == (delegate_resume.BUSY if fault == "admission" else delegate_resume.UNREADABLE)
    assert refusal.value.engine_claim == "unknown"  # a sender return isn't itself a closure
    [key] = tokens
    assert state["pending_invocation_id"] == key
    record = c_record(tmp_path, key)
    assert record["state"] == "pending" and record[inv.CLAIM] is None
    assert record[inv.CLAIM_RETURNED] is True
    [request] = transport._rows(tmp_path, custody.START_REQUESTED, key)
    [returned] = transport._rows(tmp_path, custody.ENGINE_CLAIM_RETURNED, key)
    assert (returned["request_event_id"], returned["task_id"], returned[inv.CLAIM_SENDER]) == (
        request["event_id"], task, request[inv.CLAIM_SENDER])

    sender = request[inv.CLAIM_SENDER]
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "pid": sender["pid"] + 1})
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    record = {**record, "invocation_id": key}
    with engine.gateway() as gateway:
        _, passive = claims.settle_saved(tmp_path, gateway, record, decide=False)
        assert passive["action"] == "invocation_retained"  # the return is evidence, not authority to close
        _, closed = claims.settle_saved(tmp_path, gateway, record, adviser_check=lambda: True)
    assert closed["action"] == "invocation_closed" and closed["reason"] == "engine_claim_not_issued"
    assert c_record(tmp_path, key)["state"] == "failed_definite"
    assert not engine.claim_requests and not engine.creates and not engine.cancels


@pytest.mark.parametrize("arrival", [
    "ordinary-after-start-row", "claimed-issue-wait-exit", "claimed-after-issue", "claimed-create-wait",
])
def test_a_stop_before_a_fresh_reviews_next_engine_effect_prevents_it(tmp_path, monkeypatch, arrival):
    from ouroboros import execution_domain, owner_pause, review_operation
    from ouroboros.cancel_intents import cancel_pending, request_cancel
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result

    task = "review-owner"
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)
    engine = ClaimEngine(tmp_path)
    engine.support = arrival.startswith("claimed")
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    stops = []

    def stop(*_args):
        assert not stops
        intent = request_cancel(tmp_path, task, reason="owner Stop", source="owner", requested_by="owner",
                                requested_stop_policy="immediate")
        assert intent["request_id"] and cancel_pending(tmp_path, task, strict=True)
        stops.append(intent["request_id"])

    if arrival == "claimed-issue-wait-exit":
        admit = owner_pause.admitted_again

        def admit_then_stop(**kwargs):
            admit(**kwargs)
            if not kwargs.get("create"):
                stop()

        monkeypatch.setattr(owner_pause, "admitted_again", admit_then_stop)
    elif arrival == "claimed-after-issue":
        engine.after_issue = stop
    elif arrival == "claimed-create-wait":
        start = owner_pause.operation_start

        @contextmanager
        def stop_on_create_admission(*args, **kwargs):
            with start(*args, **kwargs):
                # admitted_again passes both explicitly, including on its plain create path.
                if kwargs.get("arm_review") is True and "wait" in kwargs:
                    stop()
                yield

        monkeypatch.setattr(owner_pause, "operation_start", stop_on_create_admission)

    state = {}
    invocation = SessionInvocation(
        task, "scope_review", "seat", 10, operation_id="review-op", retry_state=state,
        session_route=DelegationRoute("some-route"),
        pending_invocation_checkpoint=stop if arrival == "ordinary-after-start-row" else None,
    )
    operation = review_operation.ReviewOperation(
        parent=SimpleNamespace(task_id=task, task={"root_task_id": task}, tool_context=None, canonical_root=tmp_path),
        request=invocation, task_id=task, result_root=tmp_path, wait_only=True)
    operation.continuation_author = None
    refusal = None
    with review_operation.bind_review_operation(operation):
        try:
            run_delegated_review_session(prompt="Read this frozen subject", root=str(tmp_path), custody_drive=tmp_path,
                                         invocation=invocation)
        except ReviewRouteUnavailable as exc:
            refusal = exc

    issued = arrival in {"claimed-after-issue", "claimed-create-wait"}
    assert len(stops) == 1
    assert not engine.creates and not engine.settle_requests, (engine.creates, engine.settle_requests)
    assert engine.claim_requests == ([BASE + "/runs"] if issued else [])
    code = "review_claim_author_fenced" if arrival == "claimed-after-issue" else "stopped"
    assert refusal is not None and refusal.code == code, refusal
    [request] = transport._rows(tmp_path, custody.START_REQUESTED)
    key = request["invocation_id"]
    record = c_record(tmp_path, key)
    assert not record.get("run_id") and not transport._rows(tmp_path, custody.STARTED, key)
    if issued:
        assert refusal.engine_claim == "unknown" and state["pending_invocation_id"] == key
        assert record["state"] == "pending" and record[inv.CLAIM]["store_id"] == engine.store
        assert record[inv.CLAIM_RETURNED] is True
        assert not transport._rows(tmp_path, custody.START_UNSENT, key)
        assert not transport._rows(tmp_path, custody.START_FAILED, key)
    else:
        assert record["state"] == "failed_definite" and "pending_invocation_id" not in state
        closing = custody.START_UNSENT if engine.support else custody.START_FAILED
        [closed] = transport._rows(tmp_path, closing, key)
        assert closed["reason"] == code and closed["definite"] is True
        if engine.support:
            assert refusal.engine_claim == "unsent" and record[inv.CLAIM] is None
        else:
            from ouroboros.review_custody import _worker_exception_operation_state
            assert _worker_exception_operation_state(refusal, state) == "not_dispatched"


@pytest.mark.parametrize("other_run_id", ["run-1", "different-run"])
def test_review_claim_immediate_acceptance_requires_local_binding(tmp_path, monkeypatch, other_run_id):
    from ouroboros import execution_domain, usage_store
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    task = "review-owner"
    engine = ClaimEngine(tmp_path)
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    foreign = custody.RunCustody(run_id=other_run_id, task_id="other-owner", invocation_id="other-invocation",
                                 daemon_store_id="store-b")
    assert custody.record_started(tmp_path, foreign)
    with store.open_store(tmp_path, write=False) as txn:
        before = txn.custody_row(other_run_id)
    usage = usage_store.read_usage_records(tmp_path)
    state = {}
    invocation = SessionInvocation(task, "scope_review", "seat", 10, operation_id="review-op", retry_state=state,
                                   session_route=DelegationRoute("some-route"))
    launch = {"prompt": "Read this frozen subject", "root": str(tmp_path), "custody_drive": tmp_path,
              "invocation": invocation}
    with usage_scope(UsageScope(drive_root=tmp_path, task_id=task, root_task_id=task, source="review_substrate")):
        if other_run_id == "run-1":
            with pytest.raises(ReviewRouteUnavailable) as unbound:
                run_delegated_review_session(**launch)
            assert unbound.value.code == "accepted_start_unbound" and unbound.value.engine_claim == "accepted"
            assert not getattr(unbound.value, "delegated_run_id", "")
        else:
            result = run_delegated_review_session(**launch)
            assert result["custody_durable"] and (result["run_id"], result["text"], result["spend"]) == (
                "run-1", "the complete answer", 0.25)

    [(key, _, _)] = engine.creates
    assert engine.settle_requests == [(key, None)] and not engine.cancels and not engine.lookups
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.custody_row(other_run_id) == before
    assert custody._CUSTODY[other_run_id] is foreign
    if other_run_id == "run-1":
        assert state == {"pending_invocation_id": key} and c_record(tmp_path, key)["state"] == "pending"
        assert not any(path.startswith("/v2/runs/") for _, path in engine.paths)
        assert not transport._rows(tmp_path, custody.STARTED, key)
        assert usage_store.read_usage_records(tmp_path) == usage
    else:
        [started] = transport._rows(tmp_path, custody.STARTED, key)
        assert started["source"] == "review_substrate" and started["daemon_store_id"] == engine.store
        assert started["window_started_at"] == c_record(tmp_path, key)["requested_at"]
        assert c_record(tmp_path, key)["state"] == "started" and state == {}


def test_first_full_review_does_not_create_after_its_window_ends_during_trust(tmp_path, monkeypatch):
    from ouroboros import execution_domain
    from ouroboros.owner_pause import episode_armed, review_episode
    from ouroboros.review_checking import freeze_checking_source
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.review_session_preparation import review_first_start_window
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    task, clock, trust_reads = "review-owner", [100.0], []
    root = tmp_path / "task_drives" / task / "subject"
    root.mkdir(parents=True)
    (root / "README.md").write_text("A frozen review subject.", encoding="utf-8")

    class FullReviewEngine(ClaimEngine):
        def __call__(self, request):
            path = request.url.path
            if path == "/v2/handshake":
                answer = super().__call__(request).json()
                return httpx.Response(200, json={**answer, "engine": {"version": "6.8.0"}})
            if path == "/v2/agent-capabilities":
                return httpx.Response(200, json={"harnesses": [{"id": "some-route", "enabled": True, "status": "ok",
                    "accessProfilesSupported": ["readonly", "workspace_write", "full"]}]})
            if path == "/v2/trust":
                assert request.method == "GET" and request.url.params["repoRoot"] == str(root)
                trust_reads.append(bool(self.pending))
                if self.pending:
                    [key] = self.pending
                    record = c_record(tmp_path, key)
                    assert record[inv.CLAIM] and record["request"]["access"] == "full"
                    assert record["request"]["maxSeconds"] == 20 and "creditApproval" not in record["request"]
                    clock[0] += 20  # the successful, post-issue GET uses the remainder of the original slot
                return httpx.Response(200, json={"entries": [{"repoRoot": str(root), "path": "fixture.yaml",
                    "source": "default", "allowFullAccess": False, "accessDefault": "workspace_write"}]})
            return super().__call__(request)

    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)
    engine, state = FullReviewEngine(tmp_path), {}
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_kw: ({}, engine.gateway()))
    invocation = SessionInvocation(task, "scope_review", "seat", 20, operation_id="review-op", retry_state=state,
                                   access="full", checking_source=freeze_checking_source(root, data_root=tmp_path),
                                   session_route=DelegationRoute("some-route"))
    with (usage_scope(UsageScope(drive_root=tmp_path, task_id=task, root_task_id=task)),
          review_episode(task) as episode, review_first_start_window(20.0, 100.0, lambda: clock[0]),
          pytest.raises(ReviewRouteUnavailable) as refused):
        run_delegated_review_session(prompt="Review the frozen subject", root=str(root),
                                     custody_drive=tmp_path, invocation=invocation)
    assert trust_reads == [False, True]
    assert refused.value.code == "deadline_exhausted" and not episode_armed(episode)
    assert not engine.creates and not engine.commands and not engine.settle_requests
    [key] = engine.pending
    assert key == state["pending_invocation_id"] and c_record(tmp_path, key)[inv.CLAIM_RETURNED] is True


def test_review_claim_rejoins_with_its_measured_remote_body(tmp_path, monkeypatch):
    """#5537 composition: stand in for mapping only, not the actual meter, claim transport or custody."""
    from dataclasses import replace

    from ouroboros import execution_domain, usage_store
    from ouroboros.review_execution import SessionInvocation, run_delegated_review_session
    from ouroboros.review_session_preparation import measure_first_send
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    task = "review-owner"
    delivery = {"first_send_basis": "remote_body_unobserved", "input_limit": {"prompt_budget": 1000}}
    tokens, stamps, bodies = [], [], []

    class Engine(ClaimEngine):
        def __call__(self, request):
            if request.url.path == f"{BASE}/{CLAIM_ID}/runs":
                bodies.append(request.content)
            return super().__call__(request)

    engine = Engine(tmp_path)
    write_task_result(tmp_path, task, "running", root_task_id=task, task_attempt=1)

    def gateway(*_args, **_kwargs):
        client = engine.gateway()
        start = client.start_run

        def mapped(request, **kwargs):
            body = {**request, "instructions": "Read the copy under /engine/雪/report."}
            measure_first_send(delivery, body)
            return start(body, **kwargs)

        client.start_run = mapped
        return {}, client

    monkeypatch.setattr(execution_domain, "seat_gateway", gateway)
    invocation = SessionInvocation(task, "result", "seat", 10, operation_id="review-op", source_delivery=delivery,
                                   session_route=DelegationRoute("some-route"),
                                   pending_invocation_checkpoint=tokens.append, dispatch_stamp=lambda: stamps.append("paid"))
    scope = UsageScope(drive_root=tmp_path, task_id=task, root_task_id=task, source="review_substrate")
    launch = dict(prompt="Read this frozen result", root=str(tmp_path), custody_drive=tmp_path)
    with usage_scope(scope):
        result = run_delegated_review_session(**launch, invocation=invocation)
        [key], [wire_body] = tokens, bodies
        [requested] = transport._rows(tmp_path, custody.START_REQUESTED, key)
        [started] = transport._rows(tmp_path, custody.STARTED, key)
        seen, mapped_body = result["review_source_delivery"], json.loads(wire_body)
        assert (seen["first_send_basis"], seen["first_send_chars"], seen["first_send_bytes"]) == (
            "remote_http_body", len(wire_body.decode("utf-8")), len(wire_body))
        assert seen["first_send_chars"] < seen["first_send_bytes"]
        assert seen["input_limit"]["prompt_chars"] == len(mapped_body["prompt"]) + len(mapped_body["instructions"])
        assert requested["work_order_source_request"]["first_send_basis"] == "remote_body_unobserved"
        assert started["work_order_source_request"] == seen == current.run(tmp_path, result["run_id"]).work_order_source_request
        assert started["daemon_store_id"] == engine.store and started["window_started_at"] == requested["ts"]
        usage = usage_store.read_usage_records(tmp_path)
        custody._CUSTODY.clear()
        recovered = run_delegated_review_session(**launch, invocation=replace(invocation, source_delivery={},
            retry_state={"pending_invocation_id": key}, reconcile_only=True))
    assert result["custody_durable"] and recovered["idempotent_recovery"]
    assert (recovered["run_id"], recovered["text"], recovered["spend"]) == (
        result["run_id"], "the complete answer", 0.25)
    assert recovered["review_source_delivery"] == seen
    assert usage_store.read_usage_records(tmp_path) == usage
    assert stamps == ["paid"] and len(bodies) == len(engine.creates) == len(engine.commands) == 1
    assert engine.settle_requests == [(key, None)] and not engine.lookups and not engine.cancels


def _continued_review(root, engine, monkeypatch, *, already_entered=False, surface="scope_review",
                      credit_approval=None, window_sec=180):
    from datetime import timedelta

    from ouroboros import execution_domain, review_custody, review_ledger
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_execution import SessionInvocation, run_delegated_review_session
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import review_helpers, review_subject

    task, key, slot, operation = "review-owner", "continued-start", "seat", PREFIX + "decision"
    write_task_result(root, task, "running", root_task_id=task, task_attempt=1)
    subject_reads = []
    subject = {"kind": review_subject.SUBJECT_KIND_INDEX}
    monkeypatch.setattr(review_ledger, "load_record", lambda _root, record_id: (
        {"task_id": task, "surface": "commit_gate", "subject": subject} if record_id == "original-review" else None))
    monkeypatch.setattr(review_subject, "require_live_index_reader", lambda *a: subject_reads.append(a))
    monkeypatch.setattr(review_helpers, "review_wave_budget_gate", lambda *_a, **_k: None)
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    request = {"prompt": "Read the recorded index", "mode": "ask", "access": "readonly",
               "scope": {"kind": "project", "root": str(root)}, "primaryHarness": "some-route",
               "harnesses": ["some-route"], "authPreference": "subscription", "model": "review-model"}
    if credit_approval is not None:
        request.update(primaryHarness="codex", harnesses=["codex"], creditApproval=credit_approval)
    with engine.gateway() as gateway:
        mode = claims.opt_in(gateway)
    end = review_custody.utc_now() + timedelta(seconds=-60 if already_entered else window_sec)
    assert custody.record_start_requested(root, task_id=task, root_task_id=task, invocation_id=key,
        idempotency_key=key, request=request, route=request["primaryHarness"], daemon_store_id=engine.store,
        source="deep_self_review" if surface == "deep_self_review" else f"review_substrate:{surface}",
        operation_id=operation, surface=surface,
        slot_id=slot, generation_end_at=end.isoformat(),
        handoff=inv.HANDOFF_UNSENT, **mode)

    def run(state):
        return run_delegated_review_session(prompt=request["prompt"], root=str(root), custody_drive=root,
            invocation=SessionInvocation(task, surface, slot, 10, retry_state=state, reconcile_only=True,
                                         first_send_only=True, operation_id=operation, review_record_id="original-review"))

    return task, key, request, run, subject_reads


@pytest.mark.parametrize("change", ["expired", "clear", "budget"])
def test_continued_credit_claim_rechecks_original_window_at_creating_egress(data_root, monkeypatch, change):  # noqa: F811
    import time

    from ouroboros import owner_pause, review_custody
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.usage_accounting import UsageScope, record_subscription_session, usage_scope

    _, engine, approval = _credit_tool(data_root, monkeypatch)
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    now, clock_offset, window_sec = review_custody.utc_now(), [0.0], 30
    monotonic = time.monotonic
    monkeypatch.setattr(review_custody, "utc_now", lambda: now)
    monkeypatch.setattr(time, "monotonic", lambda: monotonic() + clock_offset[0])
    task, key, body, run, _ = _continued_review(data_root, engine, monkeypatch, credit_approval=approval,
                                               window_sec=window_sec)
    state = {"pending_invocation_id": key}
    original = c_record(data_root, key)
    claim_at_wait = []

    def after_wait():
        start = c_record(data_root, key)
        assert start["state"] == "pending" and start["handoff"] == inv.HANDOFF_ENTERED
        assert start["generation_end_at"] == original["generation_end_at"]
        assert start[inv.CLAIM]["claim_id"] == CLAIM_ID and start["request"] == original["request"]
        assert not owner_pause.episode_armed(episode) and not engine.creates
        claim_at_wait.append(start[inv.CLAIM])
        if change == "expired":
            clock_offset[0] += window_sec + 1  # Age the saved monotonic window while wall time stays fixed.
        elif change == "budget":
            record_subscription_session("settled-during-continuation", drive_root=data_root, route="claudexor:codex",
                                        task_id=task, root_task_id=task, spend_usd=2.0)

    def accept(key, body):
        assert owner_pause.episode_armed(episode)
        return _accept_one_claim(engine, key, body)

    engine.before_create_reply = accept
    with (usage_scope(UsageScope(drive_root=data_root, task_id=task, root_task_id=task)),
          owner_pause.review_episode(task) as episode,
          _contend_at_claim_create(monkeypatch, data_root, task, after_wait) as waited):
        if change != "clear":
            with pytest.raises(ReviewRouteUnavailable) as refused:
                run(state)
        else:
            result = run(state)

    assert waited() and not engine.lookups and not engine.settle_requests
    [claim] = claim_at_wait
    start = c_record(data_root, key)
    assert start["generation_end_at"] == original["generation_end_at"] and start["request"] == original["request"] == body
    if change != "clear":
        assert refused.value.code == {"expired": "continuation_window_ended", "budget": "credit_dispatch_not_admitted"}[change]
        assert refused.value.held_before_send is False and refused.value.engine_claim == "unknown"
        assert not owner_pause.episode_armed(episode) and not engine.creates and not engine.commands
        assert state["pending_invocation_id"] == key and engine.claim_requests == [BASE + "/runs"]
        assert start["state"] == "pending" and start[inv.CLAIM_RETURNED] is True and start[inv.CLAIM] == claim
        assert start["handoff"] == inv.HANDOFF_ENTERED and not start["run_id"]
    else:
        assert result["custody_durable"] and result["answer_read_invocation_id"] == key
        assert owner_pause.episode_armed(episode) and len(engine.creates) == len(engine.commands) == 1
        assert engine.claim_requests == [BASE + "/runs", f"{BASE}/{CLAIM_ID}/runs"]
        assert start["state"] == "started" and engine.creates[0][2]["creditApproval"] == approval


@pytest.mark.parametrize("fence", ["pause", "pause_resume", "source_changed"])
def test_continued_claim_issue_does_not_launch_and_create_checks_again(tmp_path, monkeypatch, fence):
    from ouroboros import owner_pause
    from ouroboros.review_execution import ReviewRouteUnavailable

    engine = ClaimEngine(tmp_path)
    task, key, body, run, reads = _continued_review(tmp_path, engine, monkeypatch)
    state = {"pending_invocation_id": key}

    def interrupt(issued_key):
        assert issued_key == key and not owner_pause.episode_armed(episode)
        assert reads and reads[-1][1] == body
        if fence == "source_changed":
            from ouroboros.tools import review_subject

            def edited(*_args):
                raise ValueError("the live reviewed index moved")

            monkeypatch.setattr(review_subject, "require_live_index_reader", edited)
        else:
            owner_pause.install_fence(tmp_path, task, request_id="during-claim-issue")
            if fence == "pause_resume":
                owner_pause.release_fence(tmp_path, task, reason="owner_resume")

    engine.after_issue = interrupt
    with owner_pause.review_episode(task) as episode:
        with pytest.raises((ReviewRouteUnavailable, ClaudexorUnavailable)):
            run(state)
        assert not owner_pause.episode_armed(episode)
    assert engine.claim_requests[0] == BASE + "/runs" and not engine.creates and not engine.commands
    assert not engine.settle_requests  # the engine would have sealed it if asked
    assert state["pending_invocation_id"] == key and c_record(tmp_path, key)[inv.CLAIM]["claim_id"] == CLAIM_ID
    assert c_record(tmp_path, key)["state"] == "pending" and not transport._held(tmp_path, key)


@pytest.mark.parametrize("claimed", [True, False])
def test_paused_expired_continuation_joins_original_receipt_without_reader_or_send(tmp_path, monkeypatch, claimed):
    from ouroboros import execution_domain, owner_pause, usage_store
    from ouroboros.review_execution import ReviewPollUnavailable

    engine = ClaimEngine(tmp_path)
    engine.support = claimed
    task, key, body, run, reads = _continued_review(tmp_path, engine, monkeypatch, already_entered=True)
    assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": key, "task_id": task})
    if claimed:
        with engine.gateway() as gateway:
            claim = wire.issue(gateway, wire.RUN, None, body, key)
            claim.pop("state")
            assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
            with pytest.raises(ClaudexorUnavailable):  # the original create reached the engine, its reply did not
                wire.create(gateway, claim, body, key)
    else:
        with engine.gateway() as gateway:
            original = gateway.start_run(body, idempotency_key=key)
        engine.commands[original["jobId"]]["state"] = "succeeded"
    before = list(engine.creates)
    owner_pause.install_fence(tmp_path, task, request_id="after-accepted-create")
    for index in range(2):
        if index and claimed:
            other_root = tmp_path / "other-store"
            other_root.mkdir()
            other = ClaimEngine(other_root, store="store-b")
            foreign = other.commands[other.accept("unrelated", body, state="succeeded", spend=9.0)]
            foreign["text"] = "a different review in another store"
            assert foreign["run"] == c_record(tmp_path, key)["run_id"]
            usage = usage_store.read_usage_records(tmp_path)
            cell = {"pending_invocation_id": key}
            with monkeypatch.context() as moved, owner_pause.review_episode(task) as episode:
                moved.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, other.gateway()))
                with pytest.raises(ReviewPollUnavailable) as unavailable:
                    run(cell)
                assert unavailable.value.delegated_run_id == foreign["run"]
                assert cell["pending_invocation_id"] == key and not owner_pause.episode_armed(episode)
            assert other.paths == [("POST", "/v2/handshake")]
            assert not other.claim_requests and not other.cancels
            assert usage_store.read_usage_records(tmp_path) == usage
        with owner_pause.review_episode(task) as episode:
            result = run({"pending_invocation_id": key})
            assert not owner_pause.episode_armed(episode)
        assert result["run_id"] == "run-1" and result["text"] == "the complete answer" and result["spend"] == 0.25
    assert engine.creates == before and len(engine.commands) == 1 and not engine.cancels and not reads
    assert len(transport._rows(tmp_path, custody.STARTED, key)) == 1


def _lose_review_create_reply(tmp_path, engine, task, key, body):
    assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": key, "task_id": task})
    with engine.gateway() as gateway:
        claim = wire.issue(gateway, wire.RUN, None, body, key)
        claim.pop("state")
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": key, "task_id": task, inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(gateway, claim, body, key)


@pytest.mark.parametrize("surface", ["scope_review", "deep_self_review"])
def test_review_reconciliation_and_stop_do_not_touch_a_foreign_store_with_the_same_run_id(tmp_path, monkeypatch, surface):
    from ouroboros import usage_store
    from ouroboros.task_results import STATUS_CANCELLED, STATUS_INTERRUPTED

    engine = ClaimEngine(tmp_path)
    task, key, body, _, _ = _continued_review(tmp_path, engine, monkeypatch, already_entered=True, surface=surface)
    _lose_review_create_reply(tmp_path, engine, task, key, body)
    panel = surface == "scope_review"
    if panel:  # only its own panel reads this invocation
        with engine.gateway() as gateway:
            _, receipt = claims.settle_saved(tmp_path, gateway, {**c_record(tmp_path, key), "invocation_id": key}, decide=False)
    else:  # the single system review session can be observed by the body, with no panel ownership
        [receipt] = transport._sweep(tmp_path, engine, live={task})
    assert receipt["action"] == "accepted_start_bound"
    held = current.run(tmp_path, receipt["run_id"])
    assert held.review_owned is panel and held.resume_start_state is None and not held.settled
    assert held.window_started_at is not None
    assert held.daemon_store_id == engine.store

    other_root = tmp_path / "other-store"
    other_root.mkdir()
    other = ClaimEngine(other_root, store="store-b")
    foreign = other.commands[other.accept("unrelated", body, state="succeeded", spend=9.0)]
    foreign["text"] = "not the content from the original review"
    assert foreign["run"] == held.run_id
    usage = usage_store.read_usage_records(tmp_path)

    reason = "review_run_store_mismatch" if panel else "run_store_mismatch"
    deliberate_terminal = STATUS_CANCELLED if panel else STATUS_INTERRUPTED
    [observed] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=other.gateway)
    assert observed["action"] == "unreadable" and observed["reason"] == reason
    foreign["state"] = "running"
    [stopped] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=other.gateway,
                                           deliberate_terminal=deliberate_terminal)
    assert stopped["action"] == "cancel_pending" and stopped["reason"] == reason
    assert other.paths and set(other.paths) == {("POST", "/v2/handshake")}
    assert not other.claim_requests and not other.cancels and not other.creates
    assert not current.run(tmp_path, held.run_id).settled
    assert usage_store.read_usage_records(tmp_path) == usage

    # Returning to the admitting store allows the same Stop, and only A's terminal can settle it.
    [original] = engine.commands.values()
    original["state"] = "running"
    [stopping] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=engine.gateway,
                                            deliberate_terminal=deliberate_terminal)
    assert stopping["outcome"] == custody.CANCEL_REQUESTED and engine.cancels == [held.run_id]
    original["state"] = "succeeded"
    [settled] = custody.reconcile_task_runs(tmp_path, task, gateway_factory=engine.gateway)
    assert settled["action"] == "settle_attempted" and current.run(tmp_path, held.run_id).settled
    assert current.run(tmp_path, held.run_id).cost_usd == 0.25
    assert len(engine.creates) == 1 and engine.settle_requests == [(key, True)]


@pytest.mark.parametrize("surface", ["delegate", "deep_self_review"])
def test_claimed_adoption_observation_and_wait_read_only_its_store(tmp_path, monkeypatch, surface):
    from ouroboros import usage_store
    from ouroboros.gateways import claudexor
    from ouroboros.tools.delegate import _read_run
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests.test_delegate_store_identity import runtime

    if surface == "delegate":
        registry, engine = _tool(tmp_path, monkeypatch)
        engine.create_result, engine.settle_result = "not_received", (503, {})
        key = transport._start(registry)["pending_invocation_id"]
        task = registry._ctx.task_id
        claim = engine.pending[key]
        body = claim["body"]
        claim["job"] = engine.accept(key, body, state="succeeded")
        engine.settle_result = None
    else:
        engine = ClaimEngine(tmp_path)
        task, key, body, _, _ = _continued_review(tmp_path, engine, monkeypatch, already_entered=True, surface=surface)
        _lose_review_create_reply(tmp_path, engine, task, key, body)
    [bound] = transport._sweep(tmp_path, engine, live={task})
    assert bound["action"] == "accepted_start_bound"
    entry = current.run(tmp_path, bound["run_id"])
    assert entry.daemon_store_id == engine.store and entry.window_started_at is not None
    assert entry.resume_start_state is None and not entry.review_owned and not entry.terminal_source

    other_root = tmp_path / "other-store"
    other_root.mkdir()
    other = ClaimEngine(other_root, store="store-b")
    foreign = other.commands[other.accept("unrelated", body, state="succeeded", spend=9.0)]
    foreign["text"] = "foreign answer"
    assert foreign["run"] == entry.run_id
    usage = usage_store.read_usage_records(tmp_path)
    ctx, _ = _loop_ctx(tmp_path, task)
    observer = runtime(tmp_path, other.gateway)
    try:
        with pytest.raises(ClaudexorUnavailable) as exc:
            observer._observe(entry)
        assert exc.value.code == "run_store_mismatch"
        with other.gateway() as gateway:
            answer = json.loads(_read_run(ctx, entry.run_id, gateway=gateway))
        assert answer["status"] == "refused" and answer["reason"] == "run_store_mismatch"
        with monkeypatch.context() as restored:
            restored.setattr(claudexor, "ClaudexorGateway", other.gateway)
            assert json.loads(_read_run(ctx, entry.run_id))["reason"] == "run_store_mismatch"
        assert other.paths == [("POST", "/v2/handshake")] * 3
        assert not current.run(tmp_path, entry.run_id).terminal_source
        assert usage_store.read_usage_records(tmp_path) == usage
    finally:
        observer._drop_observer_gateway()

    with engine.gateway() as gateway:
        answer = json.loads(_read_run(ctx, entry.run_id, gateway=gateway))
    assert answer["status"] == "terminal" and answer["primary_output"]["text"] == "the complete answer"
    assert current.run(tmp_path, entry.run_id).cost_usd == 0.25
    assert len(engine.creates) == 1 and not engine.cancels and not other.cancels and not other.creates


@pytest.mark.parametrize("collides", [True, False])
def test_accepted_review_recovery_preserves_a_locally_bound_run_from_another_store(tmp_path, monkeypatch, collides):
    from ouroboros import usage_store

    engine = ClaimEngine(tmp_path)
    task, key, body, _, _ = _continued_review(tmp_path, engine, monkeypatch, already_entered=True, surface="deep_self_review")
    _lose_review_create_reply(tmp_path, engine, task, key, body)
    [accepted] = engine.commands.values()
    run_id = accepted["run"]
    foreign = custody.RunCustody(run_id=run_id if collides else "different-run", task_id="other-owner",
                                 invocation_id="other-invocation", daemon_store_id="store-b")
    assert custody.record_started(tmp_path, foreign)
    with store.open_store(tmp_path, write=False) as txn:
        before = txn.custody_row(foreign.run_id)
    usage = usage_store.read_usage_records(tmp_path)

    result = transport._sweep(tmp_path, engine, live={task, foreign.task_id})
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.custody_row(foreign.run_id) == before
    assert custody._CUSTODY[foreign.run_id] is foreign
    assert len(engine.creates) == 1 and engine.settle_requests == [(key, True)] and not engine.cancels
    assert usage_store.read_usage_records(tmp_path) == usage
    if collides:
        assert not result and not transport._rows(tmp_path, custody.STARTED, key)
        assert c_record(tmp_path, key)["state"] == "pending"
    else:
        assert len(result) == 1 and result[0]["action"] == "accepted_start_bound"
        assert c_record(tmp_path, key)["state"] == "started"
        entry = current.run(tmp_path, run_id)
        assert (entry.invocation_id, entry.daemon_store_id) == (key, engine.store)


def test_live_sweep_observes_pending_then_binds_late_acceptance(tmp_path, monkeypatch):
    registry, engine = _tool(tmp_path, monkeypatch)
    # The engine did not finish accepting during the submitter's wait.
    engine.create_result, engine.settle_result = "not_received", (503, {})
    held = transport._start(registry)
    key = held["pending_invocation_id"]
    owner = c_record(tmp_path, key)["task_id"]
    engine.settle_result = None
    posted = list(engine.creates)
    transport._sweep(tmp_path, engine, live={owner})
    assert engine.settle_requests[-1] == (key, True)
    assert not engine.pending[key]["sealed"]
    assert c_record(tmp_path, key)["state"] == "pending"
    engine.pending[key]["job"] = engine.accept(key, engine.pending[key]["body"], state="succeeded")
    transport._sweep(tmp_path, engine, live={owner})
    bound, = transport._held(tmp_path, key)
    assert c_record(tmp_path, key)["state"] == "started" and bound.run_id
    assert engine.settle_requests[-1] == (key, True) and engine.creates == posted
    transport._sweep(tmp_path, engine, live={owner})
    assert len(transport._rows(tmp_path, custody.STARTED, key)) == 1


@pytest.mark.parametrize("decision", ["accepted_unavailable", "accepted_unretained"])
def test_unreachable_original_job_never_adopts_current_generation_match(tmp_path, monkeypatch, decision):
    registry, engine = _tool(tmp_path, monkeypatch)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    initial = transport._start(registry)
    key = initial["pending_invocation_id"]
    owner = c_record(tmp_path, key)["task_id"]
    # A new registration in the same engine/store has the same body/key but a different command.
    engine.accept(key, engine.pending[key]["body"], state="succeeded")
    engine.settle_result = (200, {"status": decision, "acceptedAs": {"kind": "job", "id": "job-original"},
                                  **({"reason": "generation_unavailable"} if decision == "accepted_unavailable" else {})})
    transport._sweep(tmp_path, engine, live={owner})
    assert engine.settle_requests[-1] == (key, True)
    assert not transport._held(tmp_path, key) and len(engine.creates) == 1
    observed = c_record(tmp_path, key)[claims.RECEIPT]
    assert observed["accepted_as"]["id"] == "job-original"
    assert c_record(tmp_path, key)["state"] == "pending"
    assert custody.invocation_record(tmp_path, key, rows=custody.custody_rows(tmp_path))[claims.RECEIPT] == observed
    engine.settle_result = (404, {})
    retried = transport._start(registry, retry_of=key)
    assert retried["claim_resolution"]["accepted_as"]["id"] == "job-original"
    assert retried["pending_invocation_id"] == key and len(engine.creates) == 1
    from ouroboros import execution_domain

    def unavailable(*_a, **_k):
        raise ClaudexorUnavailable("daemon_unreachable", "owned engine disconnected")

    monkeypatch.setattr(execution_domain, "start_engine", unavailable)
    during_outage = transport._start(registry, retry_of=key)
    assert during_outage["claim_resolution"]["accepted_as"]["id"] == "job-original"
    assert during_outage["pending_invocation_id"] == key and len(engine.creates) == 1


def test_turn_seal_closes_original_command_and_remembers_turn_after_retry(tmp_path):
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_operation import controller_identity
    from ouroboros.review_thread_continuity import start_review_thread_turn

    engine = ClaimEngine(tmp_path)
    record = _pending(tmp_path, engine, scope="scope_review", handoff=inv.HANDOFF_UNSENT)
    engine.create_result = "not_received"
    engine.settle_result = (200, {"status": "turn_sealed", "turnId": "retained-turn", "sealedAt": NOW})
    source = SimpleNamespace(drive_root=tmp_path, task_id="t-owner", root_task_id="t-root")
    with engine.gateway() as gateway:
        def send():
            assert custody.emit(tmp_path, custody.START_HANDOFF, {"invocation_id": "pending", "task_id": "t-owner",
                                                                   inv.CLAIM_SENDER: controller_identity()})
            return start_review_thread_turn(gateway, "th-1", record["request"], idempotency_key="pending")

        with pytest.raises(ClaudexorUnavailable, match="recorded the turn") as exc:
            run_operation(source, claims.armed(tmp_path, "pending", "t-owner", send, first=False, required=True))
        assert exc.value.claim_resolution == {"status": "turn_sealed", "thread_id": "th-1", "turn_id": "retained-turn",
                                               "sealed_at": NOW, "decided_at": NOW, "cost_kind": "unknown"}
    assert not custody.pending_invocations(tmp_path)
    assert not transport._held(tmp_path, "pending")
    # An explicit Retry's accepted job is a different key. No new call or bound run for the sealed invocation.
    engine.accept("separate-retry", {"prompt": "Read without writing"}, state="succeeded")
    saved = c_record(tmp_path, "pending")
    assert claims.closed_result(saved)["facts"]["claim_resolution"]["turn_id"] == "retained-turn"
    assert len(engine.creates) == 1 and not transport._rows(tmp_path, custody.STARTED, "pending")


def test_owed_remote_stop_does_not_search_a_new_registration(tmp_path, monkeypatch):
    from ouroboros import execution_domain, remote_deadline, remote_stops

    engine = ClaimEngine(tmp_path)
    ref = {"kind": execution_domain.REMOTE_ENGINE, "connection": "test", "store": engine.store}
    body = {"prompt": "test", "mode": "ask", "access": "readonly"}
    monkeypatch.setattr(remote_deadline, "mark_owed", lambda *_a: None)

    def different_generation(*_args):
        pytest.fail("the current task group cannot identify this claim's old job")

    def lose_create_reply(key, request):
        engine.pending[key]["job"] = engine.accept(key, request, run=False)
        raise httpx.ReadTimeout("the old generation's create reply was lost")

    monkeypatch.setattr(remote_stops, "find_started_runs", different_generation)
    engine.before_create_reply = lose_create_reply
    with engine.gateway() as gateway:
        gateway.engine_ref = ref
        assert custody.record_start_requested(tmp_path, task_id="t-owner", invocation_id="pending",
            idempotency_key="pending", request=body, route="some-route", daemon_store_id=engine.store,
            engine_ref=ref, **claims.opt_in(gateway))
        issued = wire.issue(gateway, wire.RUN, None, body, "pending")
        claim = {key: value for key, value in issued.items() if key != "state"}
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {"invocation_id": "pending", "task_id": "t-owner",
            inv.CLAIM: claim})
        with pytest.raises(ClaudexorUnavailable):
            wire.create(gateway, claim, body, "pending")
        job = engine.pending["pending"]["job"]
        remote_stops.record_owed_stops(tmp_path, runs=[], starts=custody.pending_invocations(tmp_path))
        engine.settle_result = (200, {"status": "accepted_unavailable", "reason": "generation_unavailable",
                                      "acceptedAs": {"kind": "job", "id": job}})
        [pending] = custody.pending_invocations(tmp_path)
        read, = remote_stops.resolve_owed_start(tmp_path, gateway, pending)
    assert read["action"] == "invocation_retained" and not engine.cancels
    assert read["claim_resolution"]["accepted_as"]["id"] == job
    assert len(engine.creates) == 1 and c_record(tmp_path, "pending")["state"] == "pending"


@pytest.mark.parametrize(("target", "scope", "held"), [
    pytest.param("review-parent", "cascade", True, id="ancestor-cascade"),
    pytest.param("review-parent", "single", False, id="parent-single"),
    pytest.param("other-root", "cascade", False, id="other-tree"),
])
def test_ancestor_stop_before_child_review_post(tmp_path, monkeypatch, target, scope, held):
    from ouroboros import execution_domain
    from ouroboros.cancel_intents import active_intent, cancel_pending, request_cancel
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.subagents import DelegationRoute
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    root, parent, child = "review-root", "review-parent", "review-owner"
    for task, above, tree in [
        (root, "", root), (parent, root, root), (child, parent, root), ("other-root", "", "other-root"),
    ]:
        write_task_result(tmp_path, task, "running", root_task_id=tree, parent_task_id=above, task_attempt=1)

    engine = ClaimEngine(tmp_path)
    engine.support = False
    engine.on_accept = lambda job: engine.bind_run(job, "succeeded")
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *_a, **_k: ({}, engine.gateway()))
    state, checkpoints = {}, []

    def stop(token):
        request_cancel(tmp_path, target, scope=scope, reason="owner Stop", source="owner",
                       requested_by="owner", requested_stop_policy="immediate")
        assert active_intent(tmp_path, target, strict=True)["scope"] == scope
        assert not cancel_pending(tmp_path, child, strict=True)
        assert not engine.creates
        checkpoints.append(token)

    invocation = SessionInvocation(child, "scope_review", "seat", 10, operation_id="review-op", retry_state=state,
                                   session_route=DelegationRoute("some-route"), pending_invocation_checkpoint=stop)
    launch = dict(prompt="Read this frozen subject", root=str(tmp_path), custody_drive=tmp_path, invocation=invocation)
    with usage_scope(UsageScope(drive_root=tmp_path, task_id=child, root_task_id=root, parent_task_id=parent)):
        if held:
            with pytest.raises(ReviewRouteUnavailable) as refusal:
                run_delegated_review_session(**launch)
        else:
            result = run_delegated_review_session(**launch)

    [token] = checkpoints
    if held:
        assert not engine.creates
        assert refusal.value.code == "stopped"
        assert c_record(tmp_path, token)["state"] == "failed_definite"
        assert "pending_invocation_id" not in state
    else:
        assert len(engine.creates) == 1 and result["text"] == "the complete answer"
