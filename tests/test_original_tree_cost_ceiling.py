"""The original early threshold survives actual scheduler/payload/scope handoffs."""

import queue
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import task_pacing, usage_accounting as accounting
from ouroboros.contracts.task_contract import build_task_contract, normalize_budget_profile
from ouroboros.task_results import load_task_result
from ouroboros.tools import control
from ouroboros.tools.control_scheduling import _schedule_task
from ouroboros.tools.registry import ToolContext
from ouroboros.usage_admission import optional_paid_dispatch_allowed
from supervisor.task_dispatch import build_scheduled_task_payload
from tests.test_available_subagents_runtime import _api_row, _settings


def _schedule(ctx):
    result = _schedule_task(ctx, subagent_id="api-builder", objective="continue the work",
                            expected_output="report", memory_mode="empty")
    assert not result.startswith("⚠️"), result
    event = ctx.event_queue.get_nowait()
    stored = load_task_result(ctx.budget_drive_root or ctx.drive_root, event["task_id"])
    assert stored["root_cost_ceiling_usd"] == event["root_cost_ceiling_usd"]
    payload = build_scheduled_task_payload({**event, "tid": event["task_id"],
        "parent_id": ctx.task_id, "text": event["objective"], "desc": event["objective"]})
    assert payload["metadata"]["root_cost_ceiling_usd"] == event["root_cost_ceiling_usd"]
    return payload


@pytest.mark.parametrize(("pct", "wallet_recovers"), [(0, False), (20, True), (50, False)])
def test_three_generations_share_the_original_threshold_while_wallet_changes(tmp_path, monkeypatch, wallet_recovers, pct):
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    profile = normalize_budget_profile({"cost_hard_stop_pct": pct})
    contract = build_task_contract({"id": "root", "type": "task", "task_contract": {"budget_profile": profile}})
    scope = accounting.UsageScope(drive_root=tmp_path, task_id="root", root_task_id="root",
                                  global_limit_usd=200.0, root_limit_usd=500.0)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_contract, ctx.event_queue = "root", contract, queue.Queue()
    ctx.task_metadata = {"root_task_id": "root", "task_contract": contract}
    ceilings = []
    hold = None
    for depth in range(3):
        if depth == 1:
            with accounting.usage_scope(scope):
                hold = accounting.reserve_attempt(accounting.AttemptRequest(model="fixture", provider="openai",
                    reservation_usd=40.0, task_id="other", root_task_id="other"))
        elif depth == 2:
            with accounting.usage_scope(scope):
                if wallet_recovers:
                    accounting.release_attempt(hold, "controlled never-sent hold")
                accounting.reserve_attempt(accounting.AttemptRequest(model="fixture", provider="openai",
                    reservation_usd=4.0 if wallet_recovers else 20.0, task_id="other2", root_task_id="other2"))
        with accounting.usage_scope(scope):
            wallet = accounting.usage_projection(tmp_path, global_limit_usd=200.0)["remaining_known_usd"]
            ctx._cost_ceiling = task_pacing.resolve_task_cost_ceiling(ctx, wallet)
            ceilings.append(ctx._cost_ceiling)
            if depth < 2:
                payload = _schedule(ctx)
        if depth < 2:
            scope = replace(scope, task_id=payload["id"], parent_task_id=ctx.task_id,
                            root_cost_ceiling_usd=payload["root_cost_ceiling_usd"])
            ctx.task_id, ctx.task_depth = payload["id"], depth + 1
            ctx.task_metadata, ctx.task_contract = payload["metadata"], payload["task_contract"]
            ctx.drive_root, ctx.budget_drive_root = Path(payload["drive_root"]), tmp_path
    assert [c.ceiling_usd for c in ceilings] == [None if pct == 0 else 200.0 * pct / 100] * 3
    assert all(c.state == ("disabled" if pct == 0 else "active") for c in ceilings)
    if pct:
        assert all("root_resolved_ceiling" in c.basis for c in ceilings[1:])


def test_legacy_child_never_labels_its_own_fallback_as_the_original_root(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_depth, ctx.event_queue = "legacy-child", 1, queue.Queue()
    ctx.task_metadata = {"root_task_id": "root"}
    explicit = normalize_budget_profile({"cost_hard_stop_pct": 50})
    ctx._cost_ceiling = task_pacing.resolve_cost_ceiling(160.0, explicit, non_root_member=True)
    assert ctx._cost_ceiling.ceiling_usd == 80.0
    assert "original_root_ceiling_unavailable" in ctx._cost_ceiling.basis
    assert _schedule(ctx)["root_cost_ceiling_usd"] is None


def test_an_ordinary_root_hands_its_children_no_number(tmp_path, monkeypatch):
    """Owner 2026-10-07: an ordinary root has no early stop, so the real scheduler
    stamps nothing a child could later mistake for an authored ceiling."""
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    contract = build_task_contract({"id": "root", "type": "task"})
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_contract, ctx.event_queue = "root", contract, queue.Queue()
    ctx.task_metadata = {"root_task_id": "root", "task_contract": contract}
    scope = accounting.UsageScope(drive_root=tmp_path, task_id="root", root_task_id="root",
                                  global_limit_usd=480.0, root_limit_usd=400.0)
    with accounting.usage_scope(scope):
        ctx._cost_ceiling = task_pacing.resolve_task_cost_ceiling(ctx, 480.0)
        payload = _schedule(ctx)
    assert ctx._cost_ceiling.state == task_pacing.COST_CEILING_DISABLED
    assert payload["root_cost_ceiling_usd"] is None


def _root_row(tmp_path, *, profile=None, metadata=None, contract=True, **row_fields):
    """The canonical RUNNING row a root's start writes (``agent._persist_running_record``)."""
    from ouroboros.task_results import write_task_result

    fields = {"metadata": dict(metadata or {})}
    if contract:
        fields["task_contract"] = build_task_contract(
            {"id": "root", "type": "task", "task_contract": {"budget_profile": profile or {}}})
    write_task_result(tmp_path, "root", "running", **fields, **row_fields)


def _member(tmp_path, inherited):
    """A child scheduled before the upgrade: an inherited number, no percentage of its own."""
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id, ctx.task_contract = "child", build_task_contract({"id": "child", "type": "task"})
    ctx.budget_drive_root, ctx.task_metadata = tmp_path, {"root_task_id": "root"}
    scope = _member_scope(tmp_path, inherited)
    with accounting.usage_scope(scope):
        ctx._cost_ceiling = task_pacing.resolve_task_cost_ceiling(ctx, 480.0)
    return ctx, ctx._cost_ceiling


def _member_scope(tmp_path, inherited):
    return accounting.UsageScope(drive_root=tmp_path, task_id="child", root_task_id="root", parent_task_id="root",
                                 root_limit_usd=400.0, root_cost_ceiling_usd=inherited)


def _charge_root(scope, charged):
    """An already billed root receipt, including when the next dispatch is a member's."""
    with accounting.usage_scope(replace(scope, task_id=scope.root_task_id, parent_task_id="")):
        accounting.record_received_attempt(accounting.AttemptRequest(model="earlier-call", provider="openai"),
                                           {}, cost_usd=charged)


@pytest.fixture
def credit_wallet(monkeypatch):
    # The installed limit is an input; all spend, cap and wallet-room reads remain real.
    limit = 108.0

    def set_limit(value):
        nonlocal limit
        limit = value

    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: limit)
    return set_limit


def _detach_credit_reviewer(ctx, scope):
    from ouroboros.model_wait import operation_wait_scope, task_model_wait_scope
    from ouroboros.review_operation import ReviewOperation
    from ouroboros.review_substrate import build_review_usage_scope

    with task_model_wait_scope(task={"id": ctx.task_id, "_attempt": 1}, drive_root=scope.drive_root,
                               event_queue=None, worker_slot_held=False) as author:
        author.tool_context = ctx
        author.author_detached = True
        op = ReviewOperation(parent=author, request=SimpleNamespace(surface="plan_review"),
                             task_id=ctx.task_id, result_root=scope.drive_root)
        reviewer_scope = build_review_usage_scope(ctx, drive_root=scope.drive_root, surface="plan_review")
        assert op.wait.tool_context is None and reviewer_scope.root_cost_ceiling_usd == scope.root_cost_ceiling_usd
    return reviewer_scope, operation_wait_scope(op.wait)


@pytest.mark.parametrize("sender", ["root", "member", "detached-review"])
def test_credits_follow_the_explicit_stop_a_graceful_resume_refreshed(tmp_path, credit_wallet, sender):
    """A member's old $7 must not veto its refreshed stop; detached review carries the same stop,
    but must still read new spend. An explicit percentage is over only strictly past its point."""
    from ouroboros import budget_pause

    _root_row(tmp_path, profile={"cost_hard_stop_pct": 20})
    if sender == "root":
        credit_wallet(35.0)
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
        ctx.task_id, ctx.task_metadata = "root", {"root_task_id": "root"}
        ctx.task_contract = load_task_result(tmp_path, "root")["task_contract"]
        scope = replace(_member_scope(tmp_path, None), task_id="root", parent_task_id="")
        with accounting.usage_scope(scope):
            wallet = accounting.usage_projection(tmp_path)["remaining_known_usd"]
            ctx._cost_ceiling = task_pacing.resolve_task_cost_ceiling(ctx, wallet)
        credit_wallet(108.0)
    else:
        ctx, _ = _member(tmp_path, 7.0)
        scope = _member_scope(tmp_path, 7.0)
    assert ctx._cost_ceiling.ceiling_usd == 7.0
    _charge_root(scope, 8.0)

    wait = nullcontext()
    with accounting.usage_scope(scope):
        assert not optional_paid_dispatch_allowed(ctx), "the old explicit stop binds before refresh"
        refresh = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=35.0)
        assert refresh["refreshed"] is True
        assert refresh["spent_usd"] == 8.0 and refresh["global_remaining_usd"] == 100.0
        assert refresh["root_cap_usd"] == 400.0
        assert ctx._cost_ceiling.ceiling_usd == 28.0
        if sender == "detached-review":
            scope, wait = _detach_credit_reviewer(ctx, scope)

    with accounting.usage_scope(scope), wait:
        caller = None if sender == "detached-review" else ctx
        assert optional_paid_dispatch_allowed(caller), "$8 is above the old $7 but below the refreshed stop"
        _charge_root(scope, 20.0)
        assert optional_paid_dispatch_allowed(caller), "$28 is exactly the explicit stop"
        _charge_root(scope, 0.001)
        assert not optional_paid_dispatch_allowed(caller), "$28.001 is past the explicit stop"


@pytest.mark.parametrize(("sender", "root_pct", "member_pct", "producer"), [
    ("root", 20, None, 9.0),
    ("member", 20, None, 9.0),
    ("detached-review", 20, None, 9.0),
    ("member", None, 20, 9.0),
    ("member", None, 20, None),
])
def test_explicit_refresh_does_not_replace_a_separate_producer_allowance(
        tmp_path, credit_wallet, sender, root_pct, member_pct, producer):
    from ouroboros import budget_pause
    from ouroboros.usage_admission import set_work_cap
    from ouroboros.usage_origin import task_usage_scope

    group = {"billing_group_id": "root", "billing_group_limit_usd": 10.0,
             "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "2026-01-01"}
    _root_row(tmp_path, profile={"cost_hard_stop_pct": root_pct}, billing_group=group, root_task_id="root",
              metadata={"root_cost_ceiling_usd": producer} if producer is not None else {})
    row = load_task_result(tmp_path, "root", strict=True)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_metadata = {"root_task_id": "root"}
    ctx.budget_drive_root = tmp_path
    root_billing = {**group, "root_limit_usd": 10.0}  # ordinary, not an independently fixed hard root limit
    scope = task_usage_scope({**row, "id": "root"}, drive_root=tmp_path, root_task_id="root",
                             parent_task_id="", billing=root_billing)
    assert scope.root_cost_ceiling_usd == producer
    if sender == "root":
        ctx.task_id, ctx.task_contract = "root", row["task_contract"]
    else:
        ctx.task_id = "child"
        ctx.task_contract = build_task_contract({"id": "child", "type": "task",
            "task_contract": {"budget_profile": {"cost_hard_stop_pct": member_pct}}})
        # Same old carrier in the with/without-producer cases; only the root's row distinguishes them.
        scope = replace(scope, task_id="child", parent_task_id="root", root_cost_ceiling_usd=6.0)
    credit_wallet(30.0)
    with accounting.usage_scope(scope):
        wallet = accounting.usage_projection(tmp_path)["remaining_known_usd"]
        ctx._cost_ceiling = task_pacing.resolve_task_cost_ceiling(ctx, wallet)
    assert ctx._cost_ceiling.ceiling_usd == 6.0
    _charge_root(scope, 8.0)
    credit_wallet(108.0)
    raised = set_work_cap(tmp_path, row, "root", limit_usd=400.0, by={"actor": "owner", "task_id": "test"},
                          basis={"kind": "owner_words", "source": {"ts": "2026-01-01T00:00:00Z"}})
    assert raised["ok"] and raised["previous_limit_usd"] == 10.0, raised
    wait = nullcontext()
    with accounting.usage_scope(scope):
        assert not optional_paid_dispatch_allowed(ctx), "raising the hard cap is not a percentage refresh"
        refresh = budget_pause._refresh_planning_threshold(ctx, budget_remaining_usd=30.0)
        assert refresh["refreshed"] and refresh["root_cap_usd"] == 400.0 and refresh["ceiling_usd"] == 28.0
        if sender == "detached-review":
            scope, wait = _detach_credit_reviewer(ctx, scope)
    with accounting.usage_scope(scope), wait:
        caller = None if sender == "detached-review" else ctx
        assert optional_paid_dispatch_allowed(caller), "$8 is below either real stop"
        _charge_root(scope, 0.999)
        assert optional_paid_dispatch_allowed(caller), "$8.999 is below the producer stop"
        _charge_root(scope, 0.001)
        assert optional_paid_dispatch_allowed(caller) is (producer is None), "only the genuine $9 stop binds at equality"
        _charge_root(scope, 19.0)
        assert optional_paid_dispatch_allowed(caller) is (producer is None), "$28 is exactly the explicit stop"
        _charge_root(scope, 0.001)
        assert not optional_paid_dispatch_allowed(caller), "$28.001 is beyond the explicit stop"


@pytest.mark.parametrize(("charged", "allowed"), [(7.0, True), (7.001, False)])
def test_an_unrefreshed_explicit_member_keeps_its_inherited_stop(tmp_path, credit_wallet, charged, allowed):
    """No Resume refreshed this member: its $7 stays the stop, strictly past it for credits too."""
    _root_row(tmp_path, profile={"cost_hard_stop_pct": 20})
    ctx, ceiling = _member(tmp_path, 7.0)
    assert ceiling.ceiling_usd == 7.0
    scope = _member_scope(tmp_path, 7.0)
    _charge_root(scope, charged)
    with accounting.usage_scope(scope):
        assert optional_paid_dispatch_allowed(ctx) is allowed


@pytest.mark.parametrize(("charged", "allowed"), [(8.999, True), (9.0, False)])
def test_a_producers_allowance_stops_credits_once_reached(tmp_path, credit_wallet, charged, allowed):
    """A producer allowance is spent once known spend reaches it, as the loop paces it: exactly at $9."""
    _root_row(tmp_path, metadata={"root_cost_ceiling_usd": 9.0, "initiator": "consciousness"})
    ctx, ceiling = _member(tmp_path, 6.0)
    assert ceiling.ceiling_usd == 9.0
    scope = _member_scope(tmp_path, 6.0)
    _charge_root(scope, charged)
    with accounting.usage_scope(scope):
        assert optional_paid_dispatch_allowed(ctx) is allowed


def test_a_pre_upgrade_child_of_an_ordinary_root_loses_the_removed_default(tmp_path):
    """The #1128 shape: $239.66 was half the wallet the ROOT saw. The root's own
    canonical contract proves it had no explicit percentage and no producer, so the
    child keeps no hidden ceiling; only the hard limits bind."""
    _root_row(tmp_path)
    ctx, ceiling = _member(tmp_path, 239.66)
    assert ceiling.state == task_pacing.COST_CEILING_DISABLED
    assert ceiling.basis == task_pacing.COST_BASIS_NO_DEFAULT_STOP
    assert task_pacing.cost_stop_authority(ctx) == task_pacing.COST_STOP_NONE


def test_a_child_of_an_explicit_root_keeps_the_inherited_number(tmp_path):
    _root_row(tmp_path, profile={"cost_hard_stop_pct": 20})
    ctx, ceiling = _member(tmp_path, 39.0)
    assert ceiling.state == task_pacing.COST_CEILING_ACTIVE and ceiling.ceiling_usd == 39.0
    assert "root_resolved_ceiling" in ceiling.basis
    policy = task_pacing.cost_stop_policy(ctx)
    assert policy["authority"] == task_pacing.COST_STOP_EXPLICIT
    assert policy["profile"]["cost_hard_stop_pct"] == 20  # the Resume refresh's percentage


def test_a_child_of_a_wake_uses_the_producer_allowance_not_an_old_margin(tmp_path):
    """A wake started with $9 of allowance; the pre-upgrade child inherited $6 ($9 minus
    the old margin). The real restriction is the producer's $9, never widened further."""
    _root_row(tmp_path, metadata={"root_cost_ceiling_usd": 9.0, "initiator": "consciousness"})
    ctx, ceiling = _member(tmp_path, 6.0)
    assert ceiling.state == task_pacing.COST_CEILING_ACTIVE and ceiling.ceiling_usd == 9.0
    assert ceiling.planning_margin_usd is None
    assert task_pacing.cost_stop_authority(ctx) == task_pacing.COST_STOP_PRODUCER


@pytest.mark.parametrize("damage", ["missing", "no_contract", "unreadable"])
def test_unreadable_root_authority_keeps_the_inherited_number_provisionally(tmp_path, monkeypatch, damage):
    """Neither the default removed on a guess nor an authored stop widened: the
    member keeps the number it already carries, labelled ``legacy_policy_unverified``,
    and the next start re-reads the root once it is readable again."""
    from tests._store_shared import delete_result, unreadable_result

    switch = None
    if damage == "no_contract":
        _root_row(tmp_path, contract=False)
    elif damage == "unreadable":
        _root_row(tmp_path)
        switch = unreadable_result(monkeypatch, "root")  # the store cannot answer for the root's row
    ctx, ceiling = _member(tmp_path, 239.66)
    assert ceiling.state == task_pacing.COST_CEILING_ACTIVE and ceiling.ceiling_usd == 239.66
    assert ceiling.basis == task_pacing.COST_BASIS_POLICY_UNVERIFIED
    assert ceiling.root_cap_usd == 400.0 and ceiling.planning_margin_usd is None
    assert task_pacing.cost_stop_authority(ctx) == task_pacing.COST_STOP_UNKNOWN
    assert "legacy_policy_unverified" in task_pacing.cost_ceiling_disclosure(ceiling)["rule"]
    # Once the root's authority is readable (an ordinary root), the next start drops it.
    if switch is not None:
        switch["on"] = False
    delete_result(tmp_path, "root")
    _root_row(tmp_path)
    _ctx, later = _member(tmp_path, 239.66)
    assert later.state == task_pacing.COST_CEILING_DISABLED


def test_an_unreadable_root_with_no_inherited_number_invents_no_ceiling(tmp_path):
    """Nothing inherited, nothing to keep: the member resolves like any ordinary task
    (no stop), without reading the missing root at all."""
    ctx, ceiling = _member(tmp_path, None)
    assert ceiling.state == task_pacing.COST_CEILING_DISABLED and ceiling.ceiling_usd is None
    assert ceiling.basis == task_pacing.COST_BASIS_NO_DEFAULT_STOP
    assert task_pacing.cost_stop_authority(ctx) == task_pacing.COST_STOP_NONE
