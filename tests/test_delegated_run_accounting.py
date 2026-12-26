"""What a delegated run costs, and when that cost becomes durable.

Split verbatim out of ``tests/test_delegated_subagent_transport.py`` by theme. This
module owns subscription-session accounting, the agent-facing cost projection and the
ledger row it must agree with, the settlement receipt and its retry, and the start
request whose claimed substrate the durable record later has to match.
"""

from __future__ import annotations

import json
import pytest
from ouroboros import (
    delegate_custody as dcust,
    usage_accounting as ua,
)

from tests._delegated_transport_shared import (  # noqa: F401  (autouse fixture applies on import)
    _owned_gateway_uses_each_test_transport,
    _plain_ctx,
    _select_transport_access,
)
from tests._usage_store_testing import ledger_rows


def test_a_subscription_session_settles_at_zero_and_keeps_the_projection_final(tmp_path):
    """A DISCLOSED zero is the free-session case: the money was spent when the plan was
    bought, so the row is final at 0.0 and the projection stays final.

    An UNDISCLOSED spend is not the same fact and must not be written as one. The engine's
    default auth preference is subscription-first with fallback to a paid key, and a route
    can bill by construction — settling those at a confident 0.0/final would hide real
    money from every budget fence while asserting the projection was complete.
    """
    from ouroboros.usage_accounting import record_subscription_session, usage_projection

    disclosed = tmp_path / "disclosed"
    record_subscription_session("s-free", drive_root=disclosed, route="r", task_id="t1",
                                root_task_id="t1", spend_usd=0.0)
    rows = ledger_rows(disclosed)
    row = next(r for r in rows if r.get("kind") == "subscription_session")
    assert row["cost_usd"] == 0.0 and row["cost_final"] is True
    assert usage_projection(disclosed)["cost_final"] is True

    charged = tmp_path / "charged"
    record_subscription_session("s-billed", drive_root=charged, route="r", task_id="t1",
                                root_task_id="t1", spend_usd=4.10)
    rows = ledger_rows(charged)
    row = next(r for r in rows if r.get("kind") == "subscription_session")
    assert row["cost_usd"] == 4.10, "a real charge must ride the ledger as money"
    assert row["cost_final"] is True

    unknown = tmp_path / "unknown"
    record_subscription_session("s-quiet", drive_root=unknown, route="r", task_id="t1",
                                root_task_id="t1")
    rows = ledger_rows(unknown)
    row = next(r for r in rows if r.get("kind") == "subscription_session")
    assert row["cost_final"] is False, "an undisclosed spend is not a proven zero"
    assert row["pricing_known"] is False
    # UNKNOWN must be None, not 0.0. A `cost_final=False` row costing 0.0 adds zero to
    # the projection's `estimated` total, and `not 0.0` is True — so the honest per-row
    # disclosure was invisible one layer up, which reported `cost_final: True` anyway.
    assert row["cost_usd"] is None
    projection = usage_projection(unknown)
    assert projection["cost_final"] is False, "an unknown session must drop finality"
    assert projection["unknown_unmetered"] == 1


def test_the_unmetered_external_row_would_have_dropped_cost_final(tmp_path):
    # The exact reason record_unmetered_external_dispatch must NOT be reused: one such
    # row makes the WHOLE projection non-final.
    ua.record_unmetered_external_dispatch("d1", drive_root=tmp_path, task_id="t1", root_task_id="t1")
    assert ua.usage_projection(tmp_path, root_task_id="t1")["cost_final"] is False


def test_a_session_is_not_counted_as_a_physical_provider_call(tmp_path):
    ua.record_subscription_session("run-2", drive_root=tmp_path, route="some-route", task_id="t2", root_task_id="t2")
    breakdown = ua.usage_breakdown(tmp_path, root_task_id="t2")
    assert breakdown["physical_calls"] == 0
    assert breakdown["subscription_sessions"] == 1


@pytest.mark.parametrize("spend_field, expected, final", [
    ({"spendUsd": 4.10}, 4.10, True), ({}, None, False), ({"spendUsd": 0.0}, 0.0, True),
])
def test_the_agent_facing_cost_tells_the_same_story_as_the_ledger(tmp_path, monkeypatch, spend_field, expected, final):
    """`_terminal_payload` is what the nanny RELAYS to its parent, so it must not
    contradict the row. It used to hardcode `$0.00 / final` — the exact shape the
    settlement fix exists to eliminate — so a billed run settled honestly in the ledger
    and then told the reasoning path the work was free.

    This drives the real transport: a stubbed gateway returns a terminal detail carrying
    a spend, and the assertion is on what `delegate_wait` actually returned.
    """
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw
    from ouroboros.tools.registry import ToolContext

    def _wait_with_spend(spend_field):
        class _Stub:
            def handshake(self, **_kw): return {}
            def get_run(self, rid, **_kw):
                return {"lastSeq": 9, "summary": {"state": "succeeded", **spend_field}}
            def close(self): pass

        monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
        delegate._CUSTODY.clear()
        delegate._CUSTODY["run-1"] = delegate._RunCustody(
            task_id="t-a", route_id="r", model="m", project_id="p", project_owned=False)
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
        ctx.task_id = "t-a"
        ctx.task_metadata = {"root_task_id": "t-a"}
        out = json.loads(delegate._read_run(ctx, "run-1"))
        delegate._CUSTODY.clear()
        return out

    # These are independent physical runs, not three contradictory replies
    # for an already-settled identity whose retained source remains authoritative.
    cost = _wait_with_spend(spend_field)["cost"]
    assert cost["cost_usd"] == expected and cost["cost_final"] is final
    if expected:
        assert "BILLED" in cost["note"], "a billed run must not be relayed as free"


def test_settlement_reads_the_harnesss_own_spend_field(tmp_path, monkeypatch):
    """Drives `_settle` through the real transport instead of calling the recorder.

    The round-1 test for this called `record_subscription_session(spend_usd=4.10)`
    directly — it constructed the very value it asserted and never entered `_settle`, so
    renaming the wire field to `totallyWrongFieldName` left the suite green. This one
    reads the ledger row that a delegated run actually produced.
    """
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw
    from ouroboros.tools.registry import ToolContext

    retired = []

    class _Stub:
        def handshake(self, **_kw): return {}
        def get_run(self, rid, **_kw):
            return {"lastSeq": 9, "summary": {"state": "succeeded", "spendUsd": 4.10,
                                              "inputTokens": 10, "outputTokens": 5}}
        def remove_project(self, pid): retired.append(pid)
        def close(self): pass

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    row = delegate._RunCustody(run_id="run-1", task_id="t-a", route_id="r",
        model="m", project_id="prj-ours", project_owned=True)
    dcust.record_started(tmp_path, row)
    delegate._CUSTODY["run-1"] = row
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id = "t-a"
    ctx.task_metadata = {"root_task_id": "t-a"}

    json.loads(delegate._read_run(ctx, "run-1"))
    delegate._CUSTODY.clear()

    rows = ledger_rows(tmp_path)
    row = next(r for r in rows if r.get("kind") == "subscription_session")
    assert row["cost_usd"] == 4.10, "the harness's reported spend must reach the ledger"
    assert row["cost_final"] is True
    assert retired == [], "settlement keeps the registration for the owner's continuation"


def test_d29_applied_credential_profile_reaches_the_durable_record(tmp_path, monkeypatch):
    """D29: the APPLIED credential-profile id + access profile the engine's
    authRoute receipt discloses must land in the durable ledger row AND the
    settled event by default — 'which account paid' answered from the record."""
    payload, row, event = _settled_run(tmp_path, monkeypatch, {
        "state": "succeeded", "spendUsd": 2.5,
        "authRoute": {"profileId": "lagoon", "requested": "subscription"},
        "effectiveAccess": "readonly",
    })
    assert row["credential_profile_id"] == "lagoon"
    assert row["access_profile"] == "readonly"
    assert event["credential_profile_id"] == "lagoon"
    assert event["access_profile"] == "readonly"


def test_d29_absent_authroute_records_empty_never_invented(tmp_path, monkeypatch):
    """Telemetry that predates the receipt records an empty applied profile —
    the fact is disclosed as unknown, never fabricated."""
    _payload, row, event = _settled_run(tmp_path, monkeypatch, {
        "state": "succeeded", "spendUsd": 0.0})
    assert row["credential_profile_id"] == ""
    assert event["credential_profile_id"] == ""


@pytest.mark.parametrize("observed", [
    {"harness_id": "actual-route", "observed_model": "actual-model", "profile_id": "actual-profile"},
    {},
])
def test_final_attempt_identity_survives_settlement_and_parent_delivery(tmp_path, monkeypatch, observed):
    from ouroboros.subagents import subagent_last_delegation

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    payload, ledger, event = _settled_run(tmp_path, monkeypatch, {
        "state": "succeeded", "spendUsd": 0.0, "model": "request-echo",
        "authRoute": {"profileId": "old-profile"}, "effectiveAccess": "readonly",
    }, observed=observed)
    for row in [payload, ledger, event]:
        assert row["model"] == observed.get("observed_model", "")
    assert ledger["credential_profile_id"] == observed.get("profile_id", "")
    assert event["credential_profile_id"] == observed.get("profile_id", "")
    assert event["observed_attempt"] == payload["observed_attempt"]
    assert payload["observed_attempt"]["attempt_id"] == "a02"
    assert ledger["cost_usd"] == 0.0 and ledger["cost_final"] is True
    record = subagent_last_delegation()
    assert record["requested_model"] == "m"
    assert record["applied_model"] == observed.get("observed_model", "")
    assert record["applied_profile"] == observed.get("profile_id", "")


def test_the_durable_access_profile_is_the_receipt_never_our_own_request(tmp_path, monkeypatch):
    """The daemon computes `access` as `effectiveAccess ?? the client's own parsed
    request`, so it is our ask reflected back, not a witness. Reading it as a fallback
    wrote the REQUEST into a durable column that promises applied facts."""
    _payload, row, event = _settled_run(tmp_path, monkeypatch, {
        "state": "succeeded", "spendUsd": 0.0, "access": "workspace_write"})
    assert row["access_profile"] == ""
    assert event["access_profile"] == ""


def _observed_summary(tmp_path, summary, observed=None):
    """Give existing positive fixtures a separate engine telemetry artifact.

    The summary values used by the old tests describe the intended observation;
    new mismatch/unknown scenarios pass an independent observation explicitly.
    """
    final = tmp_path / "engine-run" / "final"
    final.mkdir(parents=True, exist_ok=True)
    if observed is None:
        observed = {"harness_id": "r", "observed_model": summary.get("model"),
                    "profile_id": (summary.get("authRoute") or {}).get("profileId")}
    (final / "telemetry.yaml").write_text(json.dumps({
        "run_id": "run-1", "final_attempt_id": "a02",
        "attempts": [{"attempt_id": "a01", "harness_id": "old-route",
                      "observed_model": "old-model", "profile_id": "old-profile"},
                     {"attempt_id": "a02", **observed}],
    }), encoding="utf-8")
    return {**summary, "runDir": str(final.parent)}


def _settled_run(tmp_path, monkeypatch, summary, observed=None):
    """Drive a real `_settle` for `summary`; return (agent payload, ledger row, envelope).

    The `delegate_run_settled` envelope is returned too because it RE-DERIVES the row's
    finality instead of being handed it, so the only thing keeping the two from drifting
    is a test that reads both from the same run.
    """
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw
    from ouroboros.tools.registry import ToolContext

    summary = _observed_summary(tmp_path, summary, observed)
    class _Stub:
        def handshake(self, **_kw): return {}
        def get_run(self, rid, **_kw): return {"lastSeq": 9, "summary": dict(summary)}
        def remove_project(self, pid): pass
        def close(self): pass

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    delegate._CUSTODY["run-1"] = delegate._RunCustody(
        run_id="run-1", task_id="t-a", route_id="r", model="m", project_id="p", project_owned=True)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id = "t-a"
    ctx.task_metadata = {"root_task_id": "t-a"}
    payload = json.loads(delegate._read_run(ctx, "run-1"))
    delegate._CUSTODY.clear()
    rows = ledger_rows(tmp_path)
    events = [json.loads(line) for line
              in (tmp_path / "logs" / "events.jsonl").read_text().splitlines()]
    return (payload,
            next(r for r in rows if r.get("kind") == "subscription_session"),
            next(e for e in events if e.get("type") == "delegate_run_settled"))


def _waited_run(tmp_path, monkeypatch, summary, requested_model="m", observed=None, *, refused_room=False):
    """Drive one terminal `delegate_wait` for `summary`; return the agent payload.

    Same transport walk as `_settled_run`, with the custody row's REQUESTED
    model under test-control — the requested-vs-applied disclosure compares it
    against the engine summary's own `model`."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw
    from ouroboros.tools.registry import ToolContext

    summary = _observed_summary(tmp_path, summary, observed)
    class _Stub:
        def handshake(self, **_kw): return {}
        def get_run(self, rid, **_kw): return {"lastSeq": 9, "summary": dict(summary)}
        def remove_project(self, pid): pass
        def close(self): pass

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    delegate._CUSTODY["run-1"] = delegate._RunCustody(
        run_id="run-1", task_id="t-a", route_id="r", model=requested_model,
        project_id="p", project_owned=False)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id = "t-a"
    ctx.task_metadata = {"root_task_id": "t-a"}
    if refused_room:
        ctx.is_direct_chat = True
        ctx.task_metadata["_project_room_note"] = "The project folder was refused"
    payload = json.loads(delegate._read_run(ctx, "run-1"))
    delegate._CUSTODY.clear()
    return payload


def test_refused_room_still_collects_a_legacy_terminal_run(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "canonical")
    payload = _waited_run(tmp_path / "run", monkeypatch, {
        "state": "succeeded", "spendUsd": 0.0, "effectiveAccess": "workspace_write",
    }, refused_room=True)
    assert payload["status"] == "terminal" and payload["state"] == "succeeded", payload


def test_the_terminal_payload_carries_the_applied_model_and_the_mismatch_delta(tmp_path, monkeypatch):
    """(owner, 2026-08-04, option A) The APPLIED model from the run summary
    reaches the nanny payload, and a requested≠applied pair — both non-empty —
    is an ADVISORY capability_delta in the review lane's own lexicon, never a
    failure: the run completes on what the engine gave, and engine aliases
    ('sonnet' beside 'claude-opus-5') make strict equality advisory-only."""
    # The settle seam also writes the last-delegation projection into the
    # canonical data plane; isolate it per-test (xdist workers share the
    # pytest-global OUROBOROS_DATA_DIR).
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "proj-data")
    mismatched = _waited_run(tmp_path / "mm", monkeypatch,
                             {"state": "succeeded", "spendUsd": 0.0, "model": "claude-opus-5"},
                             requested_model="sonnet")
    assert mismatched["state"] == "succeeded", "disclosed, never failed"
    assert mismatched["model"] == "claude-opus-5"
    assert mismatched["capability_delta"] == [{
        "kind": "capability_delta",
        "requested": "model sonnet",
        "effective": "model claude-opus-5",
        "reason": "session_route_resolves_its_own_model",
        "note": "The engine names the model it ran by its own alias; the names differ, capabilities were "
                "not compared. A disclosure, not a failure.",
    }]

    # Agreement (or aliases matching exactly): no delta is invented.
    agreed = _waited_run(tmp_path / "ok", monkeypatch,
                         {"state": "succeeded", "spendUsd": 0.0, "model": "sonnet"},
                         requested_model="sonnet")
    assert agreed["model"] == "sonnet" and "capability_delta" not in agreed

    # An engine that disclosed no model: absence stays absence — empty model,
    # no delta, the requested value never dressed up as the applied one.
    silent = _waited_run(tmp_path / "sil", monkeypatch,
                         {"state": "succeeded", "spendUsd": 0.0},
                         requested_model="sonnet")
    assert silent["model"] == "" and "capability_delta" not in silent


def test_the_last_delegation_projection_is_written_at_the_settle_seam(tmp_path, monkeypatch):
    """The Subagents section's «last delegated run» receipt: {ts, route,
    requested_model, applied_model, run_id} in the canonical data plane, and
    the gateway status payload serves it back even with the daemon down."""
    from ouroboros.subagents import subagent_last_delegation

    # Isolated data plane: the projection is keyed off config.DATA_DIR, which
    # xdist workers would otherwise share (and the sibling test writes it too).
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "proj")
    _waited_run(tmp_path / "proj", monkeypatch,
                {"state": "succeeded", "spendUsd": 0.0, "model": "claude-opus-5"},
                requested_model="sonnet")
    record = subagent_last_delegation()
    assert record["route"] == "r" and record["run_id"] == "run-1"
    assert record["requested_model"] == "sonnet"
    assert record["applied_model"] == "claude-opus-5"
    assert record["ts"]

    # Idempotent per run: re-reading the SAME terminal run (a parent polling an
    # already-settled delegate_wait) must not re-stamp `ts` — the "N ago" line
    # would otherwise call an old run fresh.
    from ouroboros.subagents import record_last_delegation
    record_last_delegation(route="r", requested_model="sonnet",
                           applied_model="claude-opus-5", run_id="run-1")
    assert subagent_last_delegation()["ts"] == record["ts"]

    # The status endpoint's payload carries the projection unconditionally —
    # it is Ouroboros state, not daemon truth (daemon down ≠ receipt gone).
    from ouroboros.gateway.claudexor_accounts import _status_payload

    payload = _status_payload(False)
    assert payload["subagent_last_delegation"]["run_id"] == "run-1"


def test_no_receipt_on_a_failed_settlement_and_one_after_the_successful_retry(tmp_path, monkeypatch):
    """Negative pin (delta gate 2026-08-05): a settlement whose durable
    obligations FAILED must not mint the last-delegation receipt (it would be
    re-minted on every retry with a fresh ts); the receipt appears exactly when
    a retry settles successfully."""
    import ouroboros.delegate_custody as custody_mod
    from ouroboros.subagents import subagent_last_delegation

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "w1")

    real_emit = custody_mod.emit
    outcomes = iter([False, True])

    def flaky_emit(drive_root, kind, payload):
        if kind == custody_mod.SETTLED and not next(outcomes):
            return False
        return real_emit(drive_root, kind, payload)

    monkeypatch.setattr(custody_mod, "emit", flaky_emit)

    _waited_run(tmp_path / "w1", monkeypatch,
                {"state": "succeeded", "spendUsd": 0.0, "model": "claude-opus-5"},
                requested_model="sonnet")
    assert subagent_last_delegation() == {}, "receipt minted on a FAILED settlement"

    # The terminal owner retries settlement independently of an already-ready
    # foreground answer. No extra runtime or second physical run is created.
    custody_mod.release_task_runs(tmp_path / "w1", "t-a")
    _waited_run(tmp_path / "w1", monkeypatch,
                {"state": "succeeded", "spendUsd": 0.0, "model": "claude-opus-5"},
                requested_model="sonnet")
    record = subagent_last_delegation()
    assert record.get("run_id") == "run-1"
    assert record.get("applied_model") == "claude-opus-5"


def test_an_estimated_spend_is_not_a_settled_one(tmp_path, monkeypatch):
    """`spendUsd` is half the disclosure; `spendEstimated` is the other half.

    The engine really populates it (`packages/schema/src/control.ts`: "True when settled
    cash is estimated rather than exact"), and 8 of 60 live `/v2/runs` rows carried it —
    all of them as an estimated ZERO, which is the trap: reading the amount alone wrote a
    charge nobody had settled into the ledger as `cost_final=True` and relayed it to the
    agent as an already-paid subscription session, final.

    All three surfaces are asserted, because the defect this replaces was a fix that
    landed on one of them. The estimated-ZERO case in particular is what proves the
    projection: an estimated $0.00 adds nothing to `estimated_usd`, so a finality test
    that sums dollars instead of counting rows keeps reporting `cost_final: True`.

    Both AMOUNTS are asserted, because the harm this commit names is an estimated CHARGE
    written as already-paid. Testing only the estimated zero left the fix scoped to it:
    `if estimated and spend == 0`, `not (spend_estimated and spend_usd == 0.0)` and an
    `estimated_rows` that only counts free rows all passed a zero-only suite, so a build
    that still relayed an estimated $4.10 as a closed book was green on every surface.
    """
    estimated, row, _ = _settled_run(tmp_path / "est", monkeypatch, {
        "state": "succeeded", "spendUsd": 0, "spendEstimated": True,
        "inputTokens": 800318, "outputTokens": 4851})
    assert row["cost_usd"] == 0.0, "the amount is still the best fact anyone has"
    assert row["cost_final"] is False, "an ESTIMATED charge is not a settled one"
    assert estimated["cost"]["cost_final"] is False
    assert "ESTIMAT" in estimated["cost"]["note"].upper()
    assert ua.usage_projection(tmp_path / "est")["cost_final"] is False, \
        "one non-final row means the projection is not final, however little it cost"
    assert ua.usage_projection(tmp_path / "est")["estimated_usd"] == 0.0, \
        "and it is not final BECAUSE of the row, not because of the dollars"

    # The MONEY half of the same defect. An estimate with a real amount must ride the
    # ledger as money and still refuse finality on all three surfaces.
    charged, row, _ = _settled_run(tmp_path / "chg", monkeypatch, {
        "state": "succeeded", "spendUsd": 4.10, "spendEstimated": True,
        "inputTokens": 800318, "outputTokens": 4851})
    assert row["cost_usd"] == 4.10, "an estimate is still the best fact anyone has"
    assert row["cost_final"] is False, "and $4.10 unsettled is not $4.10 paid"
    assert charged["cost"]["cost_usd"] == 4.10
    assert charged["cost"]["cost_final"] is False
    charged_projection = ua.usage_projection(tmp_path / "chg")
    assert charged_projection["estimated_usd"] == 4.10, "it lands in the estimated bucket"
    assert charged_projection["confirmed_usd"] == 0.0, "and never in the confirmed one"
    assert charged_projection["cost_final"] is False

    # The control: the same amount, SETTLED, is the free-session case this row kind was
    # created for and must still leave the projection final.
    settled, row, _ = _settled_run(tmp_path / "set", monkeypatch, {
        "state": "succeeded", "spendUsd": 0, "spendEstimated": False,
        "inputTokens": 800318, "outputTokens": 4851})
    assert row["cost_final"] is True and row["cost_usd"] == 0.0
    assert settled["cost"]["cost_final"] is True
    assert ua.usage_projection(tmp_path / "set")["cost_final"] is True


@pytest.mark.parametrize("summary, cost_usd, final, disclosed, estimated", [
    # UNDISCLOSED: no amount. The envelope must not invent a zero, and the flag beside it
    # must be a definite False rather than whatever silence happened to produce.
    ({"state": "succeeded"}, None, False, False, False),
    ({"state": "succeeded", "spendUsd": 0, "spendEstimated": True}, 0.0, False, True, True),
    ({"state": "succeeded", "spendUsd": 0}, 0.0, True, True, False),
    ({"state": "succeeded", "spendUsd": 4.10}, 4.10, True, True, False),
])
def test_the_settled_envelope_tells_the_same_story_as_the_row(
        tmp_path, monkeypatch, summary, cost_usd, final, disclosed, estimated):
    """`delegate_run_settled` RE-DERIVES the finality the recorder just decided.

    Nothing in the tree referenced `delegate_run_settled`, `spend_estimated` or
    `spend_disclosed` — `grep -rn` over `tests/` returned nothing — so re-zeroing an
    undisclosed `cost_usd`, dropping `not estimated` from the envelope's finality, and
    deleting the `spend_estimated` field ALL passed. Two writers of one fact with no
    reader watching is the drift this pins shut: the envelope is asserted against the row
    from the SAME run, in every cash state, so the two cannot part company silently.
    """
    _, row, envelope = _settled_run(tmp_path, monkeypatch, summary)
    assert envelope["cost_usd"] == cost_usd, "the envelope reports the row's own amount"
    assert envelope["cost_final"] is final
    assert envelope["spend_disclosed"] is disclosed
    assert envelope["spend_estimated"] is estimated
    assert envelope["cost_usd"] == row["cost_usd"], "one envelope, one story"
    assert envelope["cost_final"] == row["cost_final"], "and one finality"


def _wait_through(tmp_path, monkeypatch, replies):
    """One ``delegate_wait`` read per engine reply; return each payload with the session rows and receipts so far."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw
    from ouroboros.tools.registry import ToolContext

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "proj-data")
    current = {}
    class _Stub:
        def handshake(self, **_kw): return {}
        def get_run(self, rid, **_kw): return {"lastSeq": 9, **current}
        def remove_project(self, pid): pass
        def close(self): pass

    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    delegate._CUSTODY["run-1"] = delegate._RunCustody(run_id="run-1", task_id="t-a", root_task_id="t-a", route_id="r")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_metadata = "t-a", {"root_task_id": "t-a"}
    seen = []
    for reply in replies:
        current.clear()
        current.update(reply)
        payload = json.loads(delegate._read_run(ctx, "run-1"))
        log = tmp_path / "logs" / "events.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        seen.append((payload, [row for row in ledger_rows(tmp_path) if row.get("kind") == "subscription_session"],
                     [event for event in events if event.get("type") == "delegate_run_settled"]))
    delegate._CUSTODY.clear()
    return seen


@pytest.mark.parametrize("spend, estimated", [(4.10, False), (4.10, True), (0, False)], ids=["exact", "estimated", "zero"])
def test_a_live_runs_unknown_cash_leaves_its_later_receipt_to_be_booked_once(tmp_path, monkeypatch, spend, estimated):
    from tests.test_session_cost_coverage import cash_reply, unknown_cash_reply

    receipt = cash_reply(spend, estimated=estimated, cashKnowledge="estimated" if estimated else "exact")
    live, first, again, changed = _wait_through(tmp_path, monkeypatch, [
        unknown_cash_reply("running"), receipt, receipt, unknown_cash_reply("succeeded")])
    assert live[0]["status"] != "terminal" and "cost" not in live[0] and live[1] == live[2] == []
    for payload, rows, receipts in (first, again, changed):
        (row,), (envelope,) = rows, receipts
        assert payload["cost"]["cost_usd"] == row["cost_usd"] == envelope["cost_usd"] == spend
        assert payload["cost"]["cost_final"] is row["cost_final"] is envelope["cost_final"] is not estimated
    assert ua.usage_projection(tmp_path, global_limit_usd=10)["remaining_known_usd"] == pytest.approx(10 - spend)


def _retained_answer(root):
    """The exact bytes custody keeps as this run's full answer, and the engine's own reply they were built from."""
    from ouroboros import delegate_collection, delegate_custody_current as current

    entry = current.run(root, "run-1")
    return (delegate_collection.retained_payload(root, entry, require_complete=False),
            delegate_collection._read_source(root, entry, entry.terminal_source))


def _long_answer(reply, spilled):
    from ouroboros.tools.delegate import tool_result_limit

    text = "answer " * (tool_result_limit("delegate_wait") // 7 + 1) if spilled else "answer"
    return {**reply, "primaryOutput": {"kind": "report", "text": text, "bytes": len(text), "truncated": False}}


@pytest.mark.parametrize("spilled", [False, True], ids=["inline", "spilled"])
@pytest.mark.parametrize("booked", [False, True])
def test_a_run_of_unknown_cash_is_unknown_on_every_surface(tmp_path, monkeypatch, booked, spilled):
    """``booked``: its row was written before a crash lost the custody mark, and the engine now names an amount."""
    from tests.test_session_cost_coverage import cash_reply, unknown_cash_reply

    if booked:
        ua.record_subscription_session("run-1", drive_root=tmp_path, route="r", task_id="t-a", root_task_id="t-a",
                                       budget=unknown_cash_reply()["budget"])
    reply = _long_answer(cash_reply(5) if booked else unknown_cash_reply("succeeded"), spilled)
    [(payload, (row,), (envelope,))] = _wait_through(tmp_path, monkeypatch, [reply])
    full, engine = _retained_answer(tmp_path)
    assert payload["output_delivery"]["inline_is_preview"] is spilled
    assert payload["cost"]["cost_usd"] is full["cost"]["cost_usd"] is row["cost_usd"] is envelope["cost_usd"] is None
    assert payload["cost"]["cost_final"] is full["cost"]["cost_final"] is row["cost_final"] is envelope["cost_final"] is False
    assert envelope["spend_disclosed"] is envelope["spend_estimated"] is False
    assert engine["summary"]["spendUsd"] == reply["summary"]["spendUsd"], "the engine's own figure stays as evidence"
    assert full["primary_output"]["text"] == reply["primaryOutput"]["text"]


@pytest.mark.parametrize("spilled", [False, True], ids=["inline", "spilled"])
def test_an_unreadable_booked_row_withholds_the_price_and_never_the_answer(tmp_path, monkeypatch, spilled):
    from ouroboros import usage_store
    from ouroboros.store import StoreBusy
    from tests.test_session_cost_coverage import cash_reply, unknown_cash_reply

    ua.record_subscription_session("run-1", drive_root=tmp_path, route="r", task_id="t-a", root_task_id="t-a",
                                   budget=unknown_cash_reply()["budget"])
    reply = _long_answer(cash_reply(5), spilled)
    booked, blocked = ledger_rows(tmp_path), []

    def busy(*_args, **_kwargs):
        blocked.append(True)
        raise StoreBusy("synthetic ledger contention", reason="contention")

    with monkeypatch.context() as patch:
        patch.setattr(usage_store, "read", busy)
        patch.setattr("tests.test_delegated_run_accounting.ledger_rows", lambda _root: booked)
        [(payload, _rows, receipts)] = _wait_through(tmp_path, monkeypatch, [reply])
        assert blocked and receipts == [] and payload["settlement"]["settled"] is False
    full, _engine = _retained_answer(tmp_path)
    for told in (payload, full):
        assert (told["cost"]["cost_usd"], told["cost"]["cost_final"]) == (None, False)
    assert payload["status"] == "terminal" and full["primary_output"]["text"] == reply["primaryOutput"]["text"]
    assert payload["output_delivery"]["complete"] is not spilled
    [(again, (row,), (envelope,))] = _wait_through(tmp_path, monkeypatch, [reply])
    assert again["settlement"]["settled"] is True
    assert again["cost"]["cost_usd"] is row["cost_usd"] is envelope["cost_usd"] is None


def test_a_crashed_runs_payment_is_told_as_a_known_part(tmp_path, monkeypatch):
    """Its attempts were rebuilt from events and carry no processing, basis, programs or model."""
    from tests.test_session_cost_coverage import crashed, unknown_cash_reply, usage_cost

    reply = unknown_cash_reply(attempts=crashed(usage_cost(0, "exact"), usage_cost(2, "estimated", unknown=.5)))
    seen = _wait_through(tmp_path, monkeypatch, [reply, reply])
    assert seen[0][1:] == seen[1][1:]
    for payload, (row,), (envelope,) in seen:
        assert payload["cost"]["cost_usd"] == row["cost_usd"] == envelope["cost_usd"] == 2
        assert payload["cost"]["cost_final"] is row["cost_final"] is envelope["cost_final"] is False
        assert payload["cost"]["cost_partial"] is True and row["reservation_upper_bound_usd"] is None
        assert row["attempt_execution"] == reply["attemptExecution"] and row["model"] == ""


@pytest.mark.parametrize("attempt", ["ORDINARY", "PROVEN_ZERO"])
def test_plan_work_under_an_unknown_total_is_never_told_as_an_exact_zero(tmp_path, monkeypatch, attempt):
    from supervisor.state import reconstruct_task_cost
    from tests import test_session_cost_coverage as samples

    reply = samples.unknown_cash_reply("succeeded", source="decision", attempts=[getattr(samples, attempt)])
    [(payload, (row,), (envelope,))] = _wait_through(tmp_path, monkeypatch, [reply])
    assert payload["cost"]["cost_usd"] is row["cost_usd"] is envelope["cost_usd"] is None
    assert payload["cost"]["cost_final"] is row["cost_final"] is envelope["cost_final"] is False
    assert envelope["spend_disclosed"] is False
    fields = reconstruct_task_cost("t-a", fields=True, drive_root=tmp_path)
    assert fields["cost_final"] is False and fields["cost_presentation"]["has_unpriced"] is True


def test_an_unreported_token_count_is_unknown_not_zero(tmp_path, monkeypatch):
    """The control schema: "null until a harness reported it — never render null as 0".

    Live `/v2/runs` rows really carry `inputTokens: null`, and `int(x or 0)` made a run
    that reported nothing indistinguishable in the ledger from one that genuinely used
    zero. Same rule v6.87.35 established for cost, one axis over.

    That schema sentence governs THREE fields, and `cachedInputTokens` is the third: 28 of
    60 rows on a live `/v2/runs` page carry it non-null, 27 of them non-zero (one at
    34.8M). Reading only two left the row with no `cached_tokens` key at all, which
    `_breakdown_bucket` renders as 0 beside a six-figure prompt count — exactly the
    render-unknown-as-zero shape its two siblings had just stopped doing.
    """
    _, silent, _ = _settled_run(tmp_path / "silent", monkeypatch, {
        "state": "succeeded", "spendUsd": 0, "inputTokens": None, "outputTokens": None,
        "cachedInputTokens": None})
    assert silent["prompt_tokens"] is None and silent["completion_tokens"] is None, \
        "a run that reported nothing must not be written as a run that used zero"
    assert silent["cached_tokens"] is None, "and the third field obeys the same sentence"

    _, real_zero, _ = _settled_run(tmp_path / "zero", monkeypatch, {
        "state": "succeeded", "spendUsd": 0, "inputTokens": 0, "outputTokens": 0, "cachedInputTokens": 0,
        "inputTokenUsage": {"total_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}})
    assert real_zero["prompt_tokens"] == 0 and real_zero["completion_tokens"] == 0, \
        "a disclosed zero is a fact and must survive as 0, not become None"
    assert real_zero["cached_tokens"] == 0

    # A harness's own counters differ in meaning (this one counts the uncached rest, 10, beside
    # 34.8M cache reads); the ledger's input axes are its normalized split, a direct call's meaning.
    harness = {"inputTokens": 10, "outputTokens": 5, "cachedInputTokens": 34808493}
    _, counted, _ = _settled_run(tmp_path / "counted", monkeypatch, {
        "state": "succeeded", "spendUsd": 0, **harness,
        "inputTokenUsage": {"total_tokens": 34808503, "cache_read_tokens": 34808493, "cache_write_tokens": None}})
    assert (counted["prompt_tokens"], counted["completion_tokens"]) == (34808503, 5)
    assert counted["cached_tokens"] == 34808493 and counted["cache_write_tokens"] is None, \
        "a reported cache hit is real usage and must reach the ledger, not be dropped"
    assert counted["harness_tokens"] == {"prompt_tokens": 10, "cached_tokens": 34808493}
    # It reaches the reader that renders it, and is NOT folded into the grand total:
    # cached is a part of the whole input, which the total already counts.
    bucket = ua.usage_breakdown(tmp_path / "counted")
    assert bucket["cached_tokens"] == 34808493
    assert bucket["total_tokens"] == 34808508

    _, unsplit, _ = _settled_run(tmp_path / "unsplit", monkeypatch, {"state": "succeeded", "spendUsd": 0, **harness})
    assert unsplit["prompt_tokens"] is None and unsplit["cached_tokens"] is None, \
        "without the split the input is unknown, never a harness counter of another meaning"
    assert unsplit["completion_tokens"] == 5 and unsplit["harness_tokens"] == counted["harness_tokens"]
    from supervisor.state import reconstruct_task_cost
    task = reconstruct_task_cost("t-a", fields=True, drive_root=tmp_path / "unsplit")
    assert task["prompt_tokens"] is None and task["completion_tokens"] == 5, "the task total keeps unknown, never 0"
    assert reconstruct_task_cost("t-a", fields=True, drive_root=tmp_path / "counted")["prompt_tokens"] == 34808503


def test_the_start_request_asks_for_the_substrate_it_claims(tmp_path, monkeypatch):
    """`authPreference` defaults to `auto` = subscription-first WITH fallback to a paid
    key. Asking explicitly is the difference between claiming a free session and getting
    one. Round 1 asserted this nowhere — `grep authPreference tests/` returned nothing."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw

    seen = {}

    class _Stub:
        def handshake(self, **_kw): return {}
        def agent_capabilities(self):
            return {"harnesses": [{"id": "some-route", "enabled": True, "status": "ok",
                                   "accessProfilesSupported": ["readonly"]}]}
        def quota_snapshots(self): return []
        def find_project_id(self, root): return "prj-existing"
        def start_run(self, request, *, idempotency_key=""):
            seen["request"] = request
            return {"runId": "run-1"}
        def close(self): pass

    # A READ-ONLY child (the stub serves readonly only): technical access alone decides
    # the run shape now (#1609); the billing substrate asked for is the same either way.
    _select_transport_access(monkeypatch, "readonly")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    delegate._delegate_start(_plain_ctx(tmp_path), "x")
    delegate._CUSTODY.clear()
    assert seen["request"]["authPreference"] == "subscription"
    # And the configured route is PINNED as the explicit one-element pool:
    # `primaryHarness` alone only fronts the engine's auto-pool, so without
    # this the child could fail over onto a harness the owner never named.
    assert seen["request"]["harnesses"] == ["some-route"]
    assert seen["request"]["primaryHarness"] == "some-route"


def test_a_202_handle_without_a_run_id_is_a_live_run_not_a_failure(tmp_path, monkeypatch):
    """A 202 answers with `jobId` and no `runId` when the run has not bound a run dir
    inside the daemon's start timeout. The run IS enqueued and will execute; discarding
    the handle left it live, unwaitable and uncancellable, and invited a duplicate."""
    import ouroboros.tools.delegate as delegate
    from ouroboros.gateways import claudexor as gw

    class _Stub:
        def handshake(self, **_kw): return {}
        def agent_capabilities(self):
            return {"harnesses": [{"id": "some-route", "enabled": True, "status": "ok",
                                   "accessProfilesSupported": ["readonly"]}]}
        def quota_snapshots(self): return []
        def find_project_id(self, root): return "prj-existing"
        def start_run(self, request, *, idempotency_key=""): return {"jobId": "job-42"}   # 202: no runId yet
        def close(self): pass

    _select_transport_access(monkeypatch, "readonly")   # a read-only child (#1609)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    delegate._CUSTODY.clear()
    out = json.loads(delegate._delegate_start(_plain_ctx(tmp_path), "x").text)
    assert out["status"] == "started", out
    assert out["run_id"] == "job-42"
    assert "job-42" in delegate._CUSTODY, "the run must be in custody or nobody can cancel it"
    delegate._CUSTODY.clear()


def test_a_failed_ledger_write_leaves_the_session_retryable(tmp_path, monkeypatch):
    """The ledger lock can time out under worker concurrency. That is a transient, not a
    decision: an explicit wait retries owed money even when output is already retained."""
    import ouroboros.tools.delegate as delegate
    import ouroboros.usage_accounting as ua
    from ouroboros.gateways import claudexor as gw
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_result
    from ouroboros.tools.registry import ToolContext

    retired = []

    class _Stub:
        def handshake(self, **_kw): return {}
        def get_run(self, rid, **_kw):
            return {"lastSeq": 9, "summary": {"state": "succeeded", "spendUsd": 0.0}}
        def remove_project(self, pid): retired.append(pid)
        def close(self): pass

    def _boom(*a, **k):
        raise ua.UsageAccountingError("usage accounting lock unavailable")

    record_session = ua.record_subscription_session
    monkeypatch.setattr(gw, "ClaudexorGateway", lambda *a, **k: _Stub())
    monkeypatch.setattr(ua, "record_subscription_session", _boom)
    delegate._CUSTODY.clear()
    custody = delegate._RunCustody(run_id="run-1", task_id="t-a", route_id="r",
        model="m", project_id="prj-ours", project_owned=True)
    dcust.record_started(tmp_path, custody)
    delegate._CUSTODY["run-1"] = custody
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id = "t-a"
    ctx.task_metadata = {"root_task_id": "t-a"}

    failed = json.loads(delegate._read_run(ctx, "run-1"))
    assert failed["output_delivery"]["complete"] and not failed["settlement"]["settled"]
    assert custody.settled is False, "a lost write must stay retryable"
    pending = dcust.replay(tmp_path)["run-1"]
    assert not pending.settled and not pending.ledger_recorded
    assert not [row for row in ledger_rows(tmp_path) if row.get("kind") == "subscription_session"]
    assert retired == [], "failed accounting must preserve the continuation's project"
    monkeypatch.setattr(ua, "record_subscription_session", record_session)
    assert not retained_terminal_result(ctx, "run-1")["settlement"]["settled"], "a plain read does not retry money"
    ready = json.loads(delegate._read_run(ctx, "run-1"))
    assert ready["output_delivery"]["complete"] and ready["settlement"]["settled"]
    assert ready["settlement"]["ledger_recorded"] and not ready["settlement"]["project_retired"]
    custody = dcust.replay(tmp_path)["run-1"]
    assert custody.settled and custody.ledger_recorded
    assert custody.project_id == "prj-ours" and custody.project_owned
    sessions = [row for row in ledger_rows(tmp_path) if row.get("kind") == "subscription_session"]
    assert len(sessions) == 1 and sessions[0]["cost_final"] is True
    dcust.release_task_runs(tmp_path, "t-a", gateway_factory=_Stub)
    assert [row for row in ledger_rows(tmp_path) if row.get("kind") == "subscription_session"] == sessions
    assert retired == [], "successful retry still defers retirement to the owner-line sweep"
    delegate._CUSTODY.clear()
