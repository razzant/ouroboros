"""Owner 2A and 4A (04.11): a reached GLOBAL limit refuses paid admission only, and queued work that
already dispatched is held with its saved work instead of failing.

2A: an attempt is refused at the reached global limit iff its reservation bound is known and above
zero, or its price is unknown on an API provider; the subscription engine's unknown-priced attempt is
admitted (refused again once that route's own receipts carried cash), a known $0 (the local lane) is
admitted, and root/group caps keep refusing everything. 4A: a non-replay-safe queued row is held under
the budget-pause marker when it carries saved work, and the existing Resume door releases it; a row
with nothing saved keeps the honest terminal (holding is no permission to replay).
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from ouroboros import usage_accounting as ua
from tests._usage_store_testing import ledger_rows
from tests.worker_pool_support import affirm_ready

SUBSCRIPTION = "claudexor::codex=gpt-6-astra"
PAID_API = "openai::gpt-5.2"  # a direct API route no catalog prices: unknown, so it pays at a reached limit


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    (root / "state").mkdir(parents=True)
    ua._reset_task_cache_splits()
    return root


def _paid(data_root, **overrides):
    values = {"model": "openai/gpt-5.2", "provider": "openai", "reservation_usd": 0.5, "drive_root": data_root,
              "task_id": "child", "root_task_id": "root", "source": "test", "global_limit_usd": 1.0}
    values.update(overrides)
    return ua.AttemptRequest(**values)


def _subscription(data_root, model=SUBSCRIPTION, **overrides):
    """``llm_claudexor``'s own reservation shape: provider claudexor, an opaque unknown bound."""
    return _paid(data_root, model=model, provider="claudexor", reservation_usd=None,
                 force_unknown_reservation=True, **overrides)


def _reach_global_limit(data_root):
    spent = ua.reserve_attempt(_paid(data_root, reservation_usd=1.0, task_id="spender"))
    ua.mark_dispatched(spent)
    ua.settle_attempt(spent, {}, cost_usd=1.0, cost_final=True)


def _row(data_root, reservation):
    return next(row for row in ledger_rows(data_root) if row["attempt_id"] == reservation.attempt_id)


@pytest.mark.parametrize("provider, bound, billed, paid", [
    ("claudexor", None, False, False),  # the subscription engine, price unknown before its receipt
    ("claudexor", None, True, True),    # ... whose own receipts already carried cash
    ("local", None, False, False),      # the local lane
    ("openai", 0.0, False, False),      # a known $0 price
    ("openai", 0.0, True, True),        # ... whose route's receipts carried cash after all: refused from the next call
    ("openai", None, False, True),      # an unknown price on an API route
    ("claudexor", 0.2, False, True),    # a known price decides, whatever the route
])
def test_paid_admission_is_the_one_rule(provider, bound, billed, paid):
    assert ua.paid_admission(provider, bound, billed=billed) is paid


def test_reached_limit_admits_a_subscription_attempt_that_settles_from_its_receipt(data_root):
    _reach_global_limit(data_root)
    reservation = ua.reserve_attempt(_subscription(data_root))
    ua.mark_dispatched(reservation)  # the dispatch recheck reads the same predicate
    ua.settle_attempt(reservation, {"prompt_tokens": 10, "completion_tokens": 2})  # no cash disclosed
    row = _row(data_root, reservation)
    # Unknown stays unknown: no $0 is invented on the reservation or the settlement.
    assert row["state"] == "settled" and row["reservation_upper_bound_usd"] is None
    assert row["pricing_known"] is False and row.get("cost_usd") is None
    assert ua.usage_projection(data_root, global_limit_usd=1.0)["settled_usd"] == 1.0


@pytest.mark.parametrize("request_kind", ["priced", "unknown_on_api_provider"])
def test_reached_limit_still_refuses_paid_admission(data_root, request_kind):
    _reach_global_limit(data_root)
    request = (_paid(data_root, reservation_usd=0.01) if request_kind == "priced" else
               _paid(data_root, model="vendor/unpriced", provider="openrouter", reservation_usd=None,
                     force_unknown_reservation=True))
    with pytest.raises(ua.BudgetExceeded) as refused:
        ua.reserve_attempt(request)
    assert refused.value.limit_scope == "global"
    assert [row["task_id"] for row in ledger_rows(data_root)] == ["spender"]  # nothing reserved


def test_a_subscription_route_that_billed_is_refused_from_the_next_call(data_root):
    """The owner's 2A cost: a call counted free that turns out paid is known only from its receipt,
    and the limit then refuses that route from the next call; an unbilled route keeps running."""
    first = ua.reserve_attempt(_subscription(data_root))
    ua.mark_dispatched(first)
    _reach_global_limit(data_root)
    ua.settle_attempt(first, {}, cost_usd=0.3, cost_final=True)  # the engine billed a key after all
    with pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(_subscription(data_root))
    other = ua.reserve_attempt(_subscription(data_root, model="claudexor::codex=gpt-6-sol"))
    assert _row(data_root, other)["state"] == "reserved"


@pytest.mark.parametrize("model, limit, fits", [
    (SUBSCRIPTION, 1.0, False),
    ("claudexor::codex=gpt-6-sol", 1.0, True),
    (SUBSCRIPTION, 2.0, True),
])
def test_wave_and_reservation_use_the_same_models_cash_at_the_global_limit(data_root, monkeypatch, model, limit, fits):
    from ouroboros import usage_store

    billed = ua.reserve_attempt(_subscription(data_root))
    ua.mark_dispatched(billed)
    ua.settle_attempt(billed, {}, cost_usd=1.0, cost_final=True)
    before = ledger_rows(data_root)
    model_reads = []
    bucket = usage_store.Txn.bucket

    def read_bucket(view, scope, key=""):
        if scope == "model":
            model_reads.append(key)
        return bucket(view, scope, key)

    with monkeypatch.context() as patch:
        patch.setattr(usage_store.Txn, "bucket", read_bucket)
        wave = ua.review_wave_admission(data_root, models=[model], root_task_id="review", prompt_chars=40,
                                       use_local=False, processing_preferences="standard", global_limit_usd=limit)
    assert model_reads == ([model] if limit == 1.0 else [])
    assert wave["slot_bounds"] == [None] and wave["unpriced_slots"] == 1
    assert wave["estimated_wave_usd"] is None and wave["fits"] is fits
    assert ledger_rows(data_root) == before
    request = _subscription(data_root, model=model, root_task_id="review", global_limit_usd=limit)
    if fits:
        assert _row(data_root, ua.reserve_attempt(request))["reservation_upper_bound_usd"] is None
    else:
        with pytest.raises(ua.BudgetExceeded) as refused:
            ua.reserve_attempt(request)
        assert refused.value.limit_scope == wave["binding_axis"] == "global"


def test_unreadable_model_cash_matters_only_if_it_can_decide_the_wave(data_root, monkeypatch):
    from ouroboros import usage_store

    _reach_global_limit(data_root)
    bucket = usage_store.Txn.bucket
    reads = []

    def unavailable(view, scope, key=""):
        if scope == "model":
            reads.append(key)
            raise ua.UsageAccountingError("model summary unavailable")
        return bucket(view, scope, key)

    monkeypatch.setattr(usage_store.Txn, "bucket", unavailable)
    options = dict(root_task_id="review", use_local=False, prompt_chars=40, global_limit_usd=1.0)
    paid = ua.review_wave_admission(data_root, models=[SUBSCRIPTION, "openai::uncatalogued"], **options)
    assert paid["fits"] is False and reads == []
    unknown = ua.review_wave_admission(data_root, models=[SUBSCRIPTION], **options)
    assert reads == [SUBSCRIPTION] and unknown["fits"] is None
    assert unknown["admission_unknown"] == "UsageAccountingError"


@pytest.mark.parametrize("name, tier, custom_endpoint, bound", [
    ("free", "standard", False, 0.0),
    ("metered", "standard", False, 0.005),
    ("uncatalogued", "standard", False, None),
    ("free", "fast", False, 0.0),  # Cloud.ru omits a tier it cannot carry: the ordinary request it sends (#5202)
    ("metered", "fast", False, 0.005),
    ("free", "priority", False, None),  # a word the send refuses is never priced as another tier
    ("free", "standard", True, None),
])
def test_a_review_prices_the_fieldless_request_only_the_selected_cloudru_route_sends(
        data_root, monkeypatch, name, tier, custom_endpoint, bound):
    import time
    from dataclasses import replace
    from ouroboros import pricing
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import _attempt_request
    from ouroboros.llm_pricing import cloudru_catalog
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_slots import CALL_TIERS

    _reach_global_limit(data_root)
    settings = {"CLOUDRU_FOUNDATION_MODELS_API_KEY": "offline-test"}
    public = cloudru_catalog(settings=settings).cache_key
    # The first tuple is the cached tariff for an is_billable=false catalog row.
    monkeypatch.setattr(pricing, "_cached_pricing", {public: {
        "cloudru/free": (0.0, 0.0, 0.0, 0.0), "cloudru/metered": (0.0, None, None, 5.0)}})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {public: time.time()})
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *args: pytest.fail("unexpected catalog fetch"))
    if custom_endpoint:
        settings["CLOUDRU_FOUNDATION_MODELS_BASE_URL"] = "https://private.invalid/v1"
    model = f"cloudru::{name}"
    target = resolve_target(model, settings)
    before = ledger_rows(data_root)
    wave = ua.review_wave_admission(data_root, root_task_id="review", models=[model], use_local=False,
                                   prompt_chars=100, max_completion_tokens=1000, processing_preferences=tier,
                                   resolve_target_for_model=lambda value: resolve_target(value, settings),
                                   global_limit_usd=1.0, allow_live_fetch=True)
    assert wave["slot_bounds"] == [bound] and wave["estimated_wave_usd"] == bound
    assert wave["unpriced_slots"] == int(bound is None)
    assert wave["binding_axis"] == "global" and wave["fits"] is (bound == 0.0)
    assert ledger_rows(data_root) == before

    if tier in CALL_TIERS:  # the physical request the send builds reserves exactly the review's bound
        target["processing_preference"] = tier
        payload = LLMClient()._build_remote_kwargs(target, [{"role": "user", "content": "test"}], "medium",
                                                   1000, "auto", None, None, skip_capability_fetch=True)
        physical = replace(_attempt_request(target, payload), drive_root=data_root, root_task_id="review",
                           global_limit_usd=1.0, allow_live_fetch=False)
        assert physical.submitted_processing_mode == ""
        assert ua._reservation_cost(physical) == bound
        if bound == 0.0:
            assert _row(data_root, ua.reserve_attempt(physical))["reservation_upper_bound_usd"] == 0.0
        else:
            with pytest.raises(ua.BudgetExceeded) as refused:
                ua.reserve_attempt(physical)
            assert refused.value.limit_scope == "global"


@pytest.mark.parametrize("tier", ["standard", "fast"])
def test_a_review_tier_on_a_transport_with_unknown_carriers_stays_unpriced(data_root, monkeypatch, tier):
    """#5202: a known transport omits a tier it cannot carry and sends the ordinary request, which the review prices as
    the update door does; a transport whose tier carriers are unknown may still bill the preference, so its review
    seat stays unpriced while the update door's projection prices the request as sent."""
    import time
    from ouroboros import llm_routing, pricing
    from ouroboros.llm_pricing import cloudru_catalog
    from ouroboros.llm_routing import resolve_target
    from ouroboros.usage_admission import projected_pricing_request

    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "offline-test")
    key = cloudru_catalog().cache_key
    monkeypatch.setattr(pricing, "_cached_pricing", {key: {"cloudru/free": (0.0, 0.0, 0.0, 0.0)}})
    monkeypatch.setattr(pricing, "_pricing_fetched_at", {key: time.time()})
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *args: pytest.fail("unexpected catalog fetch"))

    def bound(review):
        return ua._reservation_cost(projected_pricing_request(
            "cloudru::free", tier, resolve_target, review=review, use_local=False,
            prompt_tokens_estimate=25, max_completion_tokens=1000))

    assert bound(review=True) == bound(review=False) == 0.0
    monkeypatch.setattr(llm_routing, "processing_transport_modes", lambda _target: None)
    assert bound(review=True) is None and bound(review=False) == 0.0


@pytest.mark.parametrize("root_cap, group_cap, axis, fits", [
    (2.0, 2.0, "group", True),
    (0.0, 2.0, "root", False),
    (2.0, 1.0, "group", False),
])
def test_session_only_wave_at_global_limit_still_checks_its_root_and_original_group(
        data_root, root_cap, group_cap, axis, fits):
    _reach_global_limit(data_root)  # the original root and its billing group have spent $1
    # A session-only wave draws no paid admission, so the reached global wallet stays disclosed
    # beside it but never binds it: its own root and original-group fences decide.
    before = ledger_rows(data_root)
    successor = ua.UsageScope(drive_root=data_root, task_id="review", root_task_id="review",
                              billing_group_id="root", billing_group_limit_usd=group_cap)
    with ua.usage_scope(successor):
        wave = ua.review_wave_admission(data_root, root_task_id="review", task_id="review", models=[],
                                       session_slots=1, prompt_chars=0, global_limit_usd=1.0, root_limit_usd=root_cap)
    assert (wave["fits"], wave["binding_axis"], wave["slot_bounds"]) == (fits, axis, [])
    assert ledger_rows(data_root) == before


def test_the_dispatch_recheck_follows_the_same_predicate(data_root):
    subscription = ua.reserve_attempt(_subscription(data_root))
    paid = ua.reserve_attempt(_paid(data_root, reservation_usd=0.2))
    _reach_global_limit(data_root)  # known spend reaches the limit between reservation and dispatch
    ua.mark_dispatched(subscription)
    with pytest.raises(ua.BudgetExceeded, match="changed before dispatch"):
        ua.mark_dispatched(paid)
    assert _row(data_root, subscription)["state"] == "dispatched"
    assert _row(data_root, paid)["state"] == "reserved"


def test_a_known_zero_price_is_admitted_and_root_caps_still_refuse_everything(data_root):
    _reach_global_limit(data_root)
    local = ua.reserve_attempt(ua.AttemptRequest(model="local-model", provider="local", drive_root=data_root,
                                                 task_id="local", root_task_id="local", global_limit_usd=1.0))
    assert _row(data_root, local)["reservation_upper_bound_usd"] == 0.0
    with pytest.raises(ua.BudgetExceeded) as refused:  # 2A is the global limit's rule, not a root cap's
        ua.reserve_attempt(_subscription(data_root, task_id="capped", root_task_id="capped", root_limit_usd=0))
    assert refused.value.limit_scope == "root"


def test_a_doors_read_of_the_global_limit_is_the_reservations(data_root, monkeypatch):
    """What a door asks before it opens new work (``usage_admission.global_limit_reached``) is the fact a paid
    reservation is refused on: the live limit over this root's known spend. No limit is never reached; a quick read
    that gets no answer in its wait leaves the decision to the exact read; an unreadable ledger is no answer."""
    from ouroboros import usage_store
    from ouroboros.usage_admission import global_limit_reached

    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", data_root / "settings.json")  # none saved: the env answers
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    paid = _paid(data_root, reservation_usd=0.01, global_limit_usd=None)  # the reservation reads the live limit too
    assert global_limit_reached(data_root) is False
    ua.release_attempt(ua.reserve_attempt(paid))  # room: the paid reservation passes
    _reach_global_limit(data_root)
    assert global_limit_reached(data_root) is True
    with pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(paid)
    monkeypatch.setenv("TOTAL_BUDGET", "1.0000000005")  # within the predicate's allowance of $1 known: reached for both
    assert global_limit_reached(data_root) is True
    with pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(paid)
    from ouroboros import settings_setup_contract
    # The quick read, then the bracket around the deciding snapshot: raised between its two samples, it pins again.
    resolve, limits = settings_setup_contract.resolve_total_budget_usd, iter([1.0, 1.0, 5.0, 5.0, 5.0])
    monkeypatch.setattr(settings_setup_contract, "resolve_total_budget_usd", lambda: next(limits))
    assert global_limit_reached(data_root) is False  # raised while the door read: the deciding read counts the new limit
    monkeypatch.setattr(settings_setup_contract, "resolve_total_budget_usd", resolve)
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # a non-positive budget is the owner's "no global limit"
    assert global_limit_reached(data_root) is False
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    exact = usage_store.read

    def busy_display(root, *, allow_stale=False):
        if allow_stale:
            raise ua.UsageLockUnavailable("display wait elapsed", reason="contention")
        return exact(root)

    monkeypatch.setattr(usage_store, "read", busy_display)
    assert global_limit_reached(data_root) is True

    def unreadable(root, *, allow_stale=False):
        raise ua.UsageLedgerCorrupt("usage store unreadable")

    monkeypatch.setattr(usage_store, "read", unreadable)
    with pytest.raises(ua.UsageLedgerCorrupt):
        global_limit_reached(data_root)


def test_a_deciding_read_pins_again_when_the_limit_moved_under_it(data_root, monkeypatch):
    """D2 (W3, #5062): a settlement and a raise both land while a door's snapshot is pinned. Pairing the pinned spend
    with the raised limit would admit on a wallet spent at every instant; the limit is sampled before the pin and
    inside it, and a change pins again (within the read's one deadline), so the decision sees both together."""
    import contextlib
    from ouroboros import settings_setup_contract, usage_admission, usage_store
    from ouroboros.usage_admission import global_limit_reached

    class Snapshot:
        def __init__(self, spend):
            self.spend = spend

        def exceeds_limit(self, limit):
            return self.spend >= limit - 1e-9

    pinned, pins = iter([0.30, 1.30]), []  # the second pin sees the settlement that landed meanwhile

    @contextlib.contextmanager
    def hold(root, **kwargs):
        pins.append(kwargs["remaining_sec"]())
        yield Snapshot(next(pinned))

    @contextlib.contextmanager
    def display(root, *, allow_stale=False):
        yield Snapshot(0.30)

    limits = iter([0.30, 0.30, 1.0, 1.0, 1.0])  # the quick read; before and inside pin 1 (raised); pin 2
    monkeypatch.setattr(settings_setup_contract, "resolve_total_budget_usd", lambda: next(limits))
    monkeypatch.setattr(usage_store, "read", display)
    monkeypatch.setattr(usage_store, "hold", hold)
    assert global_limit_reached(data_root) is True  # $1.30 against $1: no longer admitted
    assert len(pins) == 2 and all(0 < left <= usage_admission.USAGE_LOCK_TIMEOUT_SEC for left in pins)


def test_a_limit_that_keeps_moving_is_the_doors_typed_unavailable(data_root, monkeypatch):
    """No retry count: the deciding read re-pins within its one deadline, then says ``UsageLockUnavailable``."""
    import itertools
    from ouroboros import settings_setup_contract, usage_admission

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    _reach_global_limit(data_root)
    limits = itertools.cycle([1.0, 2.0])
    monkeypatch.setattr(settings_setup_contract, "resolve_total_budget_usd", lambda: next(limits))
    monkeypatch.setattr(usage_admission, "USAGE_LOCK_TIMEOUT_SEC", 0.2)
    with pytest.raises(ua.UsageLockUnavailable):
        usage_admission.global_limit_reached(data_root)


def test_a_fractional_limit_leaves_no_room_where_the_fence_says_reached(data_root, monkeypatch):
    """R4: $0.30 settled against TOTAL_BUDGET = repr(0.1 + 0.2): the reservation's predicate says reached, and the
    projection's room says 0 with it, so every ``remaining <= 0`` reader agrees with the fence and the doors."""
    from ouroboros.usage_admission import global_limit_reached

    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", data_root / "settings.json")  # none saved: the env answers
    monkeypatch.setenv("TOTAL_BUDGET", repr(0.1 + 0.2))
    spent = ua.reserve_attempt(_paid(data_root, reservation_usd=0.3, task_id="spender", global_limit_usd=None))
    ua.mark_dispatched(spent)
    ua.settle_attempt(spent, {}, cost_usd=0.3, cost_final=True)
    projection = ua.usage_projection(data_root, global_limit_usd=0.1 + 0.2)
    assert projection["settled_usd"] == 0.3 and projection["remaining_known_usd"] == 0.0
    assert global_limit_reached(data_root) is True
    with pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(_paid(data_root, reservation_usd=0.01, global_limit_usd=None))


# ---- the one question every door asks (#5062): the reservation's own evidence, tariffs read only at the limit ------

@pytest.fixture
def tariffs(monkeypatch):
    """A fresh process's catalog, counted (``tests._usage_store_testing.fresh_tariff_reads``)."""
    from tests._usage_store_testing import FREE_TARIFFS, fresh_tariff_reads

    return fresh_tariff_reads(monkeypatch, FREE_TARIFFS)


@pytest.mark.parametrize("main, local, refused, reads", [
    ("vendor/free-model", "", False, 1),  # every endpoint bills $0 at every length: it runs at the reached limit
    ("vendor/paid-model", "", True, 1),  # one positive endpoint pays
    ("vendor/unlisted-model", "", True, 1),  # a read with no rows: unknown pays
    (PAID_API, "", True, 0),  # no catalog prices a direct API route: unknown pays, nothing to read
    (SUBSCRIPTION, "", False, 0),  # the subscription engine whose receipts carried no cash
    ("local-model", "true", False, 0),  # the local lane
    ("claudexor@gone::codex=gpt-6-astra", "", True, 0),  # an unresolvable engine never passes as unbilled
])
def test_the_one_question_at_a_reached_limit(data_root, monkeypatch, tariffs, main, local, refused, reads):
    from ouroboros.usage_admission import global_limit_refuses

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", main)
    monkeypatch.setenv("USE_LOCAL_MAIN", local)
    _reach_global_limit(data_root)
    assert global_limit_refuses({"metadata": {}}, root=data_root, read="fetch") is refused
    assert len(tariffs.reads) == reads
    assert global_limit_refuses({"metadata": {}}, root=data_root, read="fetch") is refused
    assert len(tariffs.reads) == reads  # once per route and process: fresh rows, or a failed read's cooldown


def test_a_route_whose_receipts_carried_cash_is_refused_and_its_neighbour_runs(data_root, monkeypatch, tariffs):
    """R3 at the door: the evidence is the route's own ``model`` summary, read in the same snapshot as the limit."""
    from ouroboros.usage_admission import global_limit_refusals

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    billed = ua.reserve_attempt(_subscription(data_root))
    ua.mark_dispatched(billed)
    ua.settle_attempt(billed, {}, cost_usd=1.0, cost_final=True)  # the engine billed a key after all
    works = {"billed": (SUBSCRIPTION, False, "", True), "other": ("claudexor::codex=gpt-6-sol", False, "", True)}
    assert global_limit_refusals(works, root=data_root, read="fetch") == {"billed": True, "other": False}
    monkeypatch.setenv("TOTAL_BUDGET", "5")  # raised: nothing is refused, and nothing is read
    assert global_limit_refusals(works, root=data_root, read="fetch") == {"billed": False, "other": False}
    assert tariffs.reads == []


def test_a_known_zero_tariff_that_settled_cash_is_refused_from_its_next_call(data_root, tariffs):
    """R3 at the reservation and at a review wave's $0 seat (amendment 2): a cached zero admits at the reached limit
    until the route's own receipt shows a charge; then its next call is refused, so a tariff that turns paid overshoots
    by one call, never by a TTL."""
    from ouroboros.pricing import tariff_read_pending

    assert tariff_read_pending("vendor/free-model", provider="openrouter", processing_mode="ordinary", warm=True)
    assert tariffs.settled()
    _reach_global_limit(data_root)
    request = _paid(data_root, model="vendor/free-model", provider="openrouter", reservation_usd=None,
                    estimate_ordinary_pool=True, allow_live_fetch=False)
    wave = dict(models=["vendor/free-model"], root_task_id="review", prompt_chars=40, use_local=False,
                global_limit_usd=1.0)
    assert ua.review_wave_admission(data_root, **wave)["fits"] is True  # a known $0 seat, its model never charged
    first = ua.reserve_attempt(request)
    assert _row(data_root, first)["reservation_upper_bound_usd"] == 0.0
    ua.mark_dispatched(first)
    ua.settle_attempt(first, {}, cost_usd=0.5, cost_final=True)
    refused_wave = ua.review_wave_admission(data_root, **wave)
    assert (refused_wave["fits"], refused_wave["binding_axis"], refused_wave["slot_bounds"]) == (False, "global", [0.0])
    with pytest.raises(ua.BudgetExceeded) as refused:
        ua.reserve_attempt(request)
    assert refused.value.limit_scope == "global" and len(tariffs.reads) == 1


def test_the_server_search_add_on_leaves_a_free_route_unknown(data_root, monkeypatch, tariffs):
    """The sender gives a loop round on OpenRouter its configured server web search, an add-on no tariff bounds: a
    task whose contract allows the network reads as unknown (paid); one that forbids it keeps its free tariff."""
    from ouroboros.usage_admission import global_limit_refuses

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-model")
    monkeypatch.setenv("OUROBOROS_MAIN_WEB_SEARCH", "on")
    _reach_global_limit(data_root)
    assert global_limit_refuses({"metadata": {}}, root=data_root, read="fetch") is True
    assert tariffs.reads == []
    offline = {"metadata": {}, "task_contract": {"allowed_resources": {"web": False}}}
    assert global_limit_refuses(offline, root=data_root, read="fetch") is False
    assert len(tariffs.reads) == 1


def test_a_door_prices_its_text_projection_and_reads_a_non_text_fact_as_the_reservation(data_root, monkeypatch,
                                                                                        tariffs):
    """#5144 at the door (#5062): a $0 text tariff stating a conditional media meter runs at the reached limit on the
    doors' own projection, which carries no message content (a task row holds its images as a field or file
    references, so an image turn is priced by its text tariff and its media call meets the reservation's gate); a
    projection that carries non-text input reads that same gate: unknown, so refused."""
    from dataclasses import replace
    from ouroboros import usage_admission
    from ouroboros.pricing import PricingSchedule

    tariffs.lists["vendor/free-vision"] = {"vendor": PricingSchedule((0.0, None, None, 0.0), source={
        "endpoint_tag": "vendor", "service_tier": None, "processing": "standard", "conditional_charges": ["image"]})}
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-vision")
    _reach_global_limit(data_root)
    image_turn = {"metadata": {}, "attachment_images": [{"relpath": "attachments/a.png", "is_image": True}]}
    assert usage_admission.global_limit_refuses(image_turn, root=data_root, read="fetch") is False
    projected = usage_admission.projected_pricing_request
    monkeypatch.setattr(usage_admission, "projected_pricing_request",
                        lambda *args, **kwargs: replace(projected(*args, **kwargs), has_nontext_input=True))
    assert usage_admission.global_limit_refuses(image_turn, root=data_root, read="fetch") is True
    assert len(tariffs.reads) == 1


@pytest.mark.parametrize("budget", ["100", "0"], ids=["room", "no-limit"])
def test_with_room_or_no_limit_no_door_reads_a_tariff(data_root, monkeypatch, tariffs, budget):
    from ouroboros.usage_admission import global_limit_refuses

    monkeypatch.setenv("TOTAL_BUDGET", budget)
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/paid-model")
    _reach_global_limit(data_root)  # $1 known
    for read in ("fetch", "warm", "cache"):
        assert global_limit_refuses({"metadata": {}}, root=data_root, read=read) is False
    assert tariffs.reads == []


@pytest.mark.parametrize("budget, model, refused, reads", [
    ("100", "vendor/paid-model", False, 0),  # room: the exact read admits, and no tariff is read
    ("1", "vendor/free-model", False, 1),  # reached: the tariff is read once, after the money, and decides
    ("1", "vendor/paid-model", True, 1),
], ids=["funded", "reached-free", "reached-paid"])
def test_a_quick_read_that_cannot_answer_decides_the_money_before_any_tariff(data_root, monkeypatch, tariffs, budget,
                                                                             model, refused, reads):
    """F2 (#5062): a quick display read held off by a real SQLite commit lock is no reached limit. The door decides the
    money with the exact read first, so a funded door admits with no tariff read; only a reached limit goes on to the
    tariff and the deciding read."""
    import threading
    from ouroboros.usage_admission import global_limit_refuses
    from tests.test_usage_projection_contention import _held_exclusive

    monkeypatch.setenv("TOTAL_BUDGET", budget)
    monkeypatch.setenv("OUROBOROS_MODEL", model)
    _reach_global_limit(data_root)  # $1 known
    answer = []
    door = threading.Thread(target=lambda: answer.append(global_limit_refuses({"metadata": {}}, root=data_root,
                                                                              read="fetch")), daemon=True)
    with _held_exclusive(data_root):
        door.start()
        door.join(1.5)  # past the quick read's display wait: the door waits for its exact read
        assert door.is_alive() and answer == [] and tariffs.reads == []
    door.join(30)
    assert answer == [refused] and len(tariffs.reads) == reads


@contextlib.contextmanager
def _inaccessible_ledger(data_root):
    """While held, this process cannot enter the ledger's directory (no chmod): the store's file identity
    (``store.file_identity``, an ``os.stat`` of ``state/usage.sqlite``) meets the native ``PermissionError``."""
    import errno
    import os

    ledger, stat = os.fspath(data_root / "state" / "usage.sqlite"), os.stat

    def refused(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) == ledger:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), ledger)
        return stat(path, *args, **kwargs)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "stat", refused)
        yield


@pytest.mark.parametrize("read, late", [("fetch", False), ("fetch", True), ("cache", False)],
                         ids=["quick-read", "deciding-read", "display-read"])
def test_a_ledger_this_process_cannot_enter_is_unreadable_typed_at_each_money_read(data_root, monkeypatch, tariffs,
                                                                                   read, late):
    """B (#5062, third review): the store's file identity raises a native ``OSError`` for anything but a missing file.
    Met by any of the one question's money reads (the quick read; the deciding read, the directory turning
    inaccessible once the quick read answered; a display's read), it is the typed unreadable ledger each door answers
    as unavailable money authority: an ``UsageAccountingError`` that is neither lock contention to wait out nor a
    spent budget. The same read on the readable store answers."""
    from ouroboros import usage_admission

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", PAID_API)  # no catalog prices it: unknown, so it pays, and nothing is read
    _reach_global_limit(data_root)
    works = {"main": {"metadata": {}}}
    assert usage_admission.global_limit_refusals(works, root=data_root, read=read) == {"main": True}
    shut = contextlib.ExitStack()  # the directory turns inaccessible at once, or once the quick read has answered
    if late:
        deciding = usage_admission._deciding_read

        def inaccessible_then_decide(root, decide):
            shut.enter_context(_inaccessible_ledger(data_root))
            return deciding(root, decide)
        monkeypatch.setattr(usage_admission, "_deciding_read", inaccessible_then_decide)
    else:
        shut.enter_context(_inaccessible_ledger(data_root))
    with shut, pytest.raises(ua.UsageAccountingError) as unreadable:
        usage_admission.global_limit_refusals(works, root=data_root, read=read)
    assert isinstance(unreadable.value.__cause__, PermissionError)
    assert not isinstance(unreadable.value, (ua.UsageLockUnavailable, ua.BudgetExceeded))
    assert tariffs.reads == []


def test_a_door_that_may_read_joins_a_read_in_flight_and_a_loop_door_skips_it(data_root, monkeypatch, tariffs):
    """While a background read of a cold tariff is in flight, a loop door answers None (skip this tick, never a
    refusal) and a door that may read waits for that read and decides on its rows: no ``{}`` verdict, one read."""
    import threading
    from ouroboros.usage_admission import global_limit_refuses

    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-model")
    _reach_global_limit(data_root)
    tariffs.gate.clear()
    assert global_limit_refuses({"metadata": {}}, root=data_root, read="warm") is None  # claimed and started
    answer = []
    door = threading.Thread(target=lambda: answer.append(global_limit_refuses({"metadata": {}}, root=data_root,
                                                                              read="fetch")))
    door.start()
    door.join(0.3)
    assert door.is_alive() and answer == []  # waiting for the read in flight
    assert global_limit_refuses({"metadata": {}}, root=data_root, read="cache") is True  # a display: unknown pays
    tariffs.gate.set()
    door.join(5)
    assert answer == [False] and [read[1] for read in tariffs.reads] == ["pricing-warm"]
    assert global_limit_refuses({"metadata": {}}, root=data_root, read="warm") is False


# ---- the queue (pre-worker hold, owner 2A) and saved work at the limit (owner 4A) ----------------------

def _install_queue(tmp_path, monkeypatch):
    from supervisor import queue, state, workers

    state.init(tmp_path)
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    queue.init(tmp_path)
    workers.DRIVE_ROOT = tmp_path
    queue.DRIVE_ROOT = tmp_path
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.BUDGET_ROOT_FENCES.clear()
    queue.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 0})
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_kwargs: 0.0)
    # The live limit every door's one question reads is reached too: a zero allowance, no ledger spend needed.
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)
    sent = []
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(
        wid=0, busy_task_id=None, reaping=False, in_q=SimpleNamespace(put=lambda task: sent.append(dict(task)))))
    return queue, state, workers, sent


@pytest.mark.parametrize("main, local, dispatched", [
    (SUBSCRIPTION, "", True),
    ("some-local-model", "true", True),
    (PAID_API, "", False),  # paid admission: paused before dispatch, as before
])
def test_at_the_limit_the_queue_pauses_only_work_that_needs_paid_admission(
        tmp_path, monkeypatch, main, local, dispatched):
    monkeypatch.setenv("OUROBOROS_MODEL", main)
    monkeypatch.setenv("USE_LOCAL_MAIN", local)
    queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    workers.PENDING.append({"id": "root", "admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1})
    workers.assign_tasks()
    if dispatched:
        assert [task["id"] for task in sent] == ["root"] and workers.PENDING == []
    else:
        assert sent == [] and workers.PENDING[0]["_budget_pause"]["status"] == "paused_before_dispatch"


def test_at_the_limit_a_row_its_admission_holds_is_neither_paused_nor_given_a_card(tmp_path, monkeypatch):
    """#2799: a row whose admission's receipt is unknown (``ADMISSION_RECEIPT_HOLD``) stays as its admission left it
    at the money limit: no pause and no card stand in for its receipt, while an ordinary paid row beside it pauses."""
    from ouroboros.task_results import load_task_result
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD

    monkeypatch.setenv("OUROBOROS_MODEL", PAID_API)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    _queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    workers.PENDING.append({"id": "root", "admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1})
    workers.PENDING.append({"id": "held", "admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1,
                            ADMISSION_RECEIPT_HOLD: "an-admission"})
    workers.assign_tasks()
    rows = {row["id"]: row for row in workers.PENDING}
    assert sent == [] and rows["root"]["_budget_pause"]["status"] == "paused_before_dispatch"
    assert "_budget_pause" not in rows["held"] and rows["held"][ADMISSION_RECEIPT_HOLD] == "an-admission"
    assert load_task_result(tmp_path, "held") is None


@pytest.mark.parametrize("hold", ["receipt", "hold", "refusal"])
def test_at_the_limit_the_pre_pass_asks_nothing_about_a_row_another_hold_keeps(tmp_path, monkeypatch, hold):
    """L1 (#5062): the pause sweep and the chooser skip a row another hold keeps before they read the tick's answer, so
    the pre-pass resolves no route for it (an unresolvable one would log every tick); an ordinary row beside it is
    asked and, its route unresolvable at the reached limit, paused."""
    from ouroboros import usage_admission
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD

    held = {"receipt": {ADMISSION_RECEIPT_HOLD: "an-admission"},  # an admission whose receipt is unknown
            "hold": {"_budget_pause_hold": {"reason": "saved_work_hold", "door": "panic"}},  # an explicit hold
            "refusal": {"_owner_hold": True}}[hold]  # a continuation refusal
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor@gone::codex=gpt-6-astra")  # an engine that does not resolve
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    _queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    asked, route = [], usage_admission.task_route
    monkeypatch.setattr(usage_admission, "task_route", lambda task: asked.append(task.get("id")) or route(task))
    row = {"admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1}
    workers.PENDING.extend([{"id": "held", **row, **held}, {"id": "ordinary", **row}])
    workers.assign_tasks()
    assert asked == ["ordinary"] and sent == []
    rows = {task["id"]: task for task in workers.PENDING}
    assert "_budget_pause" not in rows["held"]
    assert rows["ordinary"]["_budget_pause"]["status"] == "paused_before_dispatch"


PLACE_ROW = {"_is_direct_chat": True, "_presence_turn": True, "budget_resumed_at": "2026-12-09T00:00:00+00:00",
             "metadata": {"presence": {}}}


@pytest.mark.parametrize("row, project, outcome", [
    ({"_is_direct_chat": True, "_conversation_prepare": {"quiet": False}}, "", "gate"),  # a message saved for after Restart
    ({"_is_direct_chat": True, "budget_resumed_at": "2026-12-09T00:00:00+00:00"}, "", "gate"),  # paused before its body
    (PLACE_ROW, "moved-room", "pause"),  # my human moved it to a Project: their Resume is there
    (PLACE_ROW, "", "end"),  # a stop returned it to its own place
    ({}, "", "pause"),  # ordinary queued work
], ids=["restart_saved_message", "resumed_before_body", "place_turn", "returned_place_turn", "ordinary"])
def test_at_the_limit_the_queue_leaves_the_owners_fresh_input_to_its_start_gate(tmp_path, monkeypatch, row, project, outcome):
    """B1 (#5062): the owner's fresh direct input on the queue (``usage_admission.start_gate_owns``) is its worker's
    start gate's to decide: at a reached limit the pre-pass asks nothing about it, the sweep writes no pause over it
    and the chooser dispatches it, so that gate concludes it with the spent-budget notice when its route pays (owner
    answer 1A). Ordinary queued work and a place turn moved to a Project that pay keep the queue's pause before dispatch.
    One that came back to its own place ends: nobody there could press Resume, so a pause would hold it for good."""
    from ouroboros import usage_admission
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import load_task_result

    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor@gone::codex=gpt-6-astra")  # pays, with no tariff to read
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    _queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    asked, route = [], usage_admission.task_route
    monkeypatch.setattr(usage_admission, "task_route", lambda task: asked.append(task.get("id")) or route(task))
    if project:
        bind_task_to_project(tmp_path, "queued", project, origin={"absent": "post_hoc_unresolved"})
    workers.PENDING.append({"id": "queued", "admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1,
                            **row})
    workers.assign_tasks()
    if outcome == "gate":
        assert asked == [] and [task["id"] for task in sent] == ["queued"] and workers.PENDING == []
        return
    assert asked == ["queued"] and sent == []
    if outcome == "pause":
        assert workers.PENDING[0]["_budget_pause"]["status"] == "paused_before_dispatch"
    else:
        ended = load_task_result(tmp_path, "queued")
        assert workers.PENDING == [] and (ended["status"], ended["reason_code"]) == ("failed", "budget_exhausted")


def test_an_unresolvable_route_logs_its_traceback_once_per_work_and_error(data_root, monkeypatch, caplog):
    """L1 (#5062): a loop door asks about an unresolvable route on every pass while the limit stays reached; its
    traceback is logged once per work and error in this process, its repeats at debug."""
    import logging
    from ouroboros import usage_admission

    monkeypatch.setattr(usage_admission, "_UNRESOLVED_LOGGED", set())
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", "claudexor@gone::codex=gpt-6-astra")
    _reach_global_limit(data_root)
    with caplog.at_level(logging.DEBUG, logger=usage_admission.__name__):
        for _ in range(2):
            assert usage_admission.global_limit_refusals({"queued": {"id": "queued", "metadata": {}}}, root=data_root,
                                                         read="warm") == {"queued": True}
    said = [(record.levelno, bool(record.exc_info)) for record in caplog.records if "unresolved" in record.getMessage()]
    assert said == [(logging.WARNING, True), (logging.DEBUG, False)]


def _scheduled_child(kind, target, parent_route, tid="child", root="root"):
    """A configured child exactly as the scheduler queues it (``build_scheduled_task_payload``): its frozen row and
    the parent's frozen cognition, no resolved model (dispatch resolves it later)."""
    import json
    from ouroboros.subagent_runtime import select_subagent_snapshot
    from ouroboros.supervisor_route import validate_cognitive_route
    from supervisor.task_dispatch import build_scheduled_task_payload

    row = {"subagent_id": "builder", "name": "Builder", "recommended_use": "Exact actor.", "effort": "high",
           "route": {"kind": kind, "target_id": target, **({"credential_profile_id": "p"} if kind == "agent_session"
                                                           else {})}}
    snapshot = select_subagent_snapshot({"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [row]})},
                                        subagent_id="builder")[0]
    model, chosen_by = parent_route
    cognition = validate_cognitive_route({
        "schema": 2, "model": model, "effort": "high", "use_local_model": False, "source_role": "main",
        "credential_profile_id": "", "processing_preference": "", "chosen_by": chosen_by,
        "follows_role": "main" if chosen_by == "inherited" else ""})
    return build_scheduled_task_payload({"tid": tid, "parent_id": root, "root_task_id": root, "depth": 1,
                                         "delegation_role": "subagent", "configured_subagent": snapshot,
                                         "parent_cognitive_route": cognition})


@pytest.mark.parametrize("main, kind, target, parent_route, paid", [
    (PAID_API, "api_model", SUBSCRIPTION, (PAID_API, "inherited"), False),
    # A nanny supervises its run on the parent's cognition: a parent that chose its own route hands that route down.
    (PAID_API, "agent_session", "codex=gpt-6-astra", (SUBSCRIPTION, "parent_switch"), False),
    # ... a parent following Main hands Main down, live.
    (PAID_API, "agent_session", "codex=gpt-6-astra", (PAID_API, "inherited"), True),
])
def test_a_queued_childs_paid_admission_is_its_own_routes_not_mains(monkeypatch, main, kind, target, parent_route,
                                                                    paid):
    """The pre-worker gate reads the route the child's dispatch will resolve from its frozen row, so a free child of
    a paid Main runs at the reached limit and a paid child of a free Main is held before dispatch."""
    from ouroboros.provider_models import provider_for_model
    from ouroboros.subagent_runtime import resolve_configured_actor_dispatch
    from ouroboros.usage_admission import needs_paid_admission

    monkeypatch.setenv("OUROBOROS_MODEL", main)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setattr("ouroboros.settings_setup_contract.resolve_total_budget_usd", lambda: 0.0)  # spent
    child = _scheduled_child(kind, target, parent_route)
    assert "model" not in child["metadata"] and "model" not in child  # the queue holds intent only
    assert needs_paid_admission(child) is paid
    if kind == "api_model":  # the same route the worker's own dispatch resolves
        lane = resolve_configured_actor_dispatch(child, task_type="task").lane
        assert ua.paid_admission("local" if lane.use_local_model else provider_for_model(lane.model), None) is paid


def test_at_the_limit_the_queue_runs_a_free_child_of_a_paid_main(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL", PAID_API)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    _queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    free = _scheduled_child("api_model", SUBSCRIPTION, (PAID_API, "inherited"))
    workers.PENDING.append({**free, "admitted_dispatch": "none", "priority": 1})
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["child"] and workers.PENDING == []


def test_the_queue_decides_off_its_lock_and_waits_while_a_tariff_is_read(tmp_path, monkeypatch, tariffs):
    """At a reached limit one pre-pass per tick answers every queued row off Q (``_price_queue_at_limit``): a cold
    tariff is read on a short-lived thread, never on the loop or under Q, and its row waits that tick (neither
    dispatched nor paused); a read that completed with no price pauses it (unknown pays); a zero tariff dispatches."""
    import threading

    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/unlisted-model")
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    _queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    tariffs.gate.clear()
    workers.PENDING.append({"id": "root", "admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1})
    workers.assign_tasks()
    assert sent == [] and "_budget_pause" not in workers.PENDING[0]  # its tariff is being read: it waits
    tariffs.gate.set()
    assert tariffs.settled()
    workers.assign_tasks()  # the read found no price: unknown pays
    assert sent == [] and workers.PENDING[0]["_budget_pause"]["status"] == "paused_before_dispatch"
    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-model")
    workers.PENDING.append({"id": "free", "admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1})
    workers.assign_tasks()
    assert sent == [] and tariffs.settled()
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["free"]
    assert [read[0] for read in tariffs.reads] == ["vendor/unlisted-model", "vendor/free-model"]
    loop = threading.current_thread().name
    assert all(thread == "pricing-warm" != loop and not under_q for _model, thread, under_q in tariffs.reads)


@pytest.mark.parametrize("model, dispatched", [("vendor/free-model", True), ("vendor/unlisted-model", False)],
                         ids=["free-rows", "failed-read"])
def test_a_read_that_completes_between_the_ticks_two_looks_decides_this_tick(tmp_path, monkeypatch, tariffs, model,
                                                                             dispatched):
    """F1 (#5062): the tick looks at the cached tariff, then asks whether a read is pending. A read in flight (another
    door's, or the last tick's) that completes between the two left its rows settled: the tick answers from them, so a
    free row dispatches instead of being paused as unknown; a read that completed with no price still pays."""
    from ouroboros import pricing

    monkeypatch.setenv("OUROBOROS_MODEL", model)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    _queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    tariffs.gate.clear()
    assert pricing.tariff_read_pending(model, provider="openrouter", processing_mode="ordinary", warm=True)
    pending = pricing.tariff_read_pending

    def completed_first(*args, **kwargs):  # the read in flight completes after the tick's first look at the cache
        tariffs.gate.set()
        assert tariffs.settled()
        return pending(*args, **kwargs)

    monkeypatch.setattr(pricing, "tariff_read_pending", completed_first)
    workers.PENDING.append({"id": "root", "admitted_dispatch": "none", "type": "task", "chat_id": 0, "priority": 1})
    workers.assign_tasks()
    if dispatched:
        assert [task["id"] for task in sent] == ["root"] and workers.PENDING == []
    else:
        assert sent == [] and workers.PENDING[0]["_budget_pause"]["status"] == "paused_before_dispatch"
    assert [read[0] for read in tariffs.reads] == [model]  # the one read, completed before the tick decided


def test_a_status_display_reads_no_tariff_and_starts_no_read(tmp_path, monkeypatch, tariffs):
    """The evolution status asks the one question at a reached limit as a display: Main's cold tariff stays unread,
    neither on the GET's thread nor in the background."""
    from ouroboros import pricing

    monkeypatch.setenv("OUROBOROS_MODEL", "vendor/free-model")
    queue, _state, _workers, _sent = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(queue, "budget_remaining", lambda _st, **_kwargs: 0.0)  # the display's own binding: reached
    assert queue.get_evolution_status_snapshot()["budget_remaining_usd"] == 0.0  # so it asks
    assert tariffs.reads == [] and pricing._pricing_fetch_in_progress == set()


def _prior_dispatch(tmp_path, task_id):
    held = ua.reserve_attempt(ua.AttemptRequest(model="openai/gpt-5.2", provider="openai", reservation_usd=0.1,
                                                drive_root=tmp_path, task_id=task_id, root_task_id=task_id,
                                                global_limit_usd=100.0))
    ua.mark_dispatched(held)
    ua.settle_attempt(held, {}, cost_usd=0.1, cost_final=True)


def test_a_dispatched_row_with_saved_work_is_held_and_resumes_not_failed(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result
    from supervisor import task_admission

    monkeypatch.setenv("OUROBOROS_MODEL", PAID_API)
    queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    _prior_dispatch(tmp_path, "saved")
    workers.PENDING.append({"id": "saved", "type": "task", "chat_id": 0, "priority": 1, "_attempt": 2,
                            "_working_recovery": {"source_task_id": "saved", "from_attempt": 1}})
    workers.assign_tasks()
    [row] = workers.PENDING
    pause = row["_budget_pause"]
    assert sent == [] and pause["status"] == "paused_before_dispatch" and pause["continuation"] == "working"
    assert pause["replay_safe"] is False and pause["physical_calls"] == 1 and pause["auto_resume"] is False
    assert load_task_result(tmp_path, "saved")["status"] == "scheduled"  # nonterminal, never FAILED

    # The existing Resume door revalidates the saved source: unreadable keeps the hold, valid releases it.
    refused = queue.resume_budget_paused_task("saved")
    assert refused["ok"] is False and refused["error"] == "dispatch_outcome_unknown"
    assert refused["refusal_basis"] == "saved_work_unverified"
    assert "_budget_pause" in workers.PENDING[0]
    monkeypatch.setattr(task_admission, "working_resume_refusal", lambda *_a, **_k: "")
    assert queue.resume_budget_paused_task("saved")["ok"] is True
    assert "_budget_pause" not in workers.PENDING[0] and workers.PENDING[0]["_working_recovery"]


def test_a_dispatched_row_with_nothing_saved_keeps_the_honest_terminal(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result

    monkeypatch.setenv("OUROBOROS_MODEL", PAID_API)
    _queue, _state, workers, sent = _install_queue(tmp_path, monkeypatch)
    _prior_dispatch(tmp_path, "retry")
    workers.PENDING.append({"id": "retry", "type": "task", "chat_id": 0, "priority": 1, "_attempt": 2,
                            "timeout_retry_from": "retry"})
    workers.assign_tasks()
    stored = load_task_result(tmp_path, "retry")
    assert sent == [] and workers.PENDING == []
    assert stored["status"] == "failed" and "after prior dispatch" in stored["result"]


# ---- doors that start several actors at the reached limit (owner 2A): the assisted update, an answered root's Resume

_SESSION_ROW = {"kind": "agent_session", "target_id": "codex=gpt-6-astra"}


@pytest.mark.parametrize("main, pool, admitted", [
    (SUBSCRIPTION, ({"kind": "api_model", "target_id": SUBSCRIPTION}, _SESSION_ROW), True),  # every actor is free
    (SUBSCRIPTION, ({"kind": "api_model", "target_id": "openai/gpt-test"}, _SESSION_ROW), False),  # a paid seat
    ("openai/gpt-test", (_SESSION_ROW,), False),  # its resolver opens on a paid Main
    (SUBSCRIPTION, (_SESSION_ROW,), None),  # F4: Main's one question cannot read the ledger
])
def test_at_the_limit_an_assisted_update_starts_only_when_every_actor_is_free(data_root, monkeypatch, main, pool,
                                                                              admitted):
    """The update's resolver and every seat of its commit-review wave are the actors it starts: all free, it goes
    on at the reached limit (the wave answered by the reservation's own ``review_wave_admission``); a paid one keeps
    the refusal before anything is changed; a ledger the one question cannot read (``admitted`` None) is the door's
    own answer that the budget authority is unavailable, never a spent budget."""
    import json
    import ouroboros.pricing as pricing
    import supervisor.git_ops as git_ops
    import supervisor.state as state
    from ouroboros.gateway import control

    class Admitted(Exception):
        pass

    _reach_global_limit(data_root)  # $1 known against the $1 limit
    monkeypatch.setenv("TOTAL_BUDGET", "1")  # the live limit the one question reads
    monkeypatch.setattr(state, "DRIVE_ROOT", data_root)
    monkeypatch.setattr(state, "load_state", lambda: {})
    assert state.budget_remaining({}, strict=True) == 0.0
    monkeypatch.setenv("OUROBOROS_MODEL", main)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps({"enabled": True, "items": [
        {"subagent_id": f"critic-{index}", "recommended_use": "Reviews diffs.", "review_eligible": True,
         "route": route} for index, route in enumerate(pool)]}))
    for name in ("_cached_pricing", "_pricing_fetched_at", "_pricing_retry_after"):
        monkeypatch.setattr(pricing, name, {})
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_a, **_k: {"openai/gpt-test": (1.0, 0.1, None, 4.0)})
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", data_root)
    monkeypatch.setattr("supervisor.queue_snapshot.saved_queue_ready", lambda: True)  # isolate money admission
    (data_root / "logs").mkdir(exist_ok=True)
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    monkeypatch.setattr("supervisor.update_merge.existing_failed_update_ref", lambda *_a, **_kw: "")
    # The writer handoff follows money admission and precedes resolver startup and rescue.
    monkeypatch.setattr("supervisor.workers.handoff_repo_writer_admission",
                        lambda *_a, **_kw: (_ for _ in ()).throw(Admitted()))
    if admitted is None:
        from ouroboros import usage_admission

        def unreadable(_root, _decide):  # the deciding read's own typed answer at its deadline
            raise ua.UsageLockUnavailable("usage store busy", reason="contention")
        monkeypatch.setattr(usage_admission, "_deciding_read", unreadable)
    plan = {"base_sha": "a" * 40, "target_sha": "b" * 40, "local_snapshot": "a" * 40, "code_conflict_paths": ["x.py"]}
    tx = {"phase": "stashing_local_work", "stash_sha": "", "local_work_carrier": "none"}
    if admitted:
        with pytest.raises(Admitted):
            control._start_assisted_merge_fenced(plan, tx)
    else:
        response = control._start_assisted_merge_fenced(plan, tx)
        said = "budget authority is unavailable" if admitted is None else "needs model budget"
        assert response.status_code == 409 and said in json.loads(response.body)["error"]


def _cloudru_reviewer(monkeypatch, billable):
    """One API reviewer seat on the public built-in Cloud.ru connection, whose catalog the production
    parser reads from an offline ``/models`` answer billing it as ``billable[0]`` says; returns each read's billing."""
    import json
    import requests
    from unittest.mock import MagicMock
    from ouroboros import pricing

    for name in ("_cached_pricing", "_pricing_fetched_at", "_pricing_observed_at", "_pricing_retry_after"):
        monkeypatch.setattr(pricing, name, {})
    monkeypatch.setattr(pricing, "_pricing_fetch_in_progress", set())
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "offline-test")
    monkeypatch.setenv("OUROBOROS_RUB_USD_RATE", "100")
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps({"enabled": True, "items": [
        {"subagent_id": "critic", "recommended_use": "Reviews diffs.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "cloudru::reviewer"}}]}))
    reads = []

    def get(url, **_kwargs):
        assert url == "https://foundation-models.api.cloud.ru/v1/models", url
        reads.append(billable[0])
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {"data": [{"id": "reviewer", "metadata": {
            "is_billable": billable[0], "prompt_tokens_cost": 100, "generated_tokens_cost": 200}}]}
        return response
    monkeypatch.setattr(requests, "get", get)
    return reads


def _at_the_update_door(data_root, monkeypatch):
    """The assisted update's money door at the reached $1 limit, its resolver opening on the subscription Main."""
    import supervisor.state as state

    monkeypatch.setenv("TOTAL_BUDGET", "1")  # the one live limit: Main's room and each seat's question read it
    _reach_global_limit(data_root)
    monkeypatch.setattr(state, "DRIVE_ROOT", data_root)
    monkeypatch.setattr(state, "load_state", lambda: {})
    monkeypatch.setenv("OUROBOROS_MODEL", SUBSCRIPTION)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")


@pytest.mark.parametrize("previous, current, expired, pays, reads", [
    (True, False, True, False, 1),  # an expired catalog whose seat is now free: read once, admitted
    (False, True, True, True, 1),  # ... whose seat is now paid: read once, refused
    (True, True, False, True, 0),  # a fresh positive tariff: refused, nothing read
    (False, False, False, False, 0),  # a fresh zero: admitted, nothing read
], ids=["expired-now-free", "expired-now-paid", "fresh-paid", "fresh-zero"])
def test_the_update_door_decides_each_seat_by_its_fresh_size_free_tariff(data_root, monkeypatch, previous, current,
                                                                        expired, pays, reads):
    """U + A (#5062): before any packet exists the update door asks each API seat the one question, so a provider-wide
    catalog past its TTL decides nothing: read once on this request's thread, its current price decides."""
    from ouroboros import pricing
    from ouroboros.gateway import control

    _at_the_update_door(data_root, monkeypatch)
    billable = [previous]
    catalog_reads = _cloudru_reviewer(monkeypatch, billable)
    assert pricing.get_pricing(provider="cloudru")["cloudru/reviewer"][0] == float(previous) and catalog_reads
    if expired:
        from ouroboros.llm_pricing import cloudru_catalog

        pricing._pricing_fetched_at[cloudru_catalog().cache_key] -= pricing._pricing_ttl_sec() + 1
    billable[0] = current
    assert control._assisted_update_pays() is pays
    assert catalog_reads == [previous] + [current] * reads


def test_the_update_door_refuses_a_seat_free_only_below_a_band_its_packet_may_reach(data_root, monkeypatch, tariffs):
    """U (#5062): a tariff free up to 950,000 prompt tokens and paid past them is paid at the door, whatever the packet
    will be; the numeric estimate at the wave's sample size still says $0 and only discloses."""
    import json
    from ouroboros.gateway import control
    from ouroboros.pricing import PricingSchedule
    from ouroboros.tools.review_admission import managed_update_wave_estimate, managed_update_wave_inputs

    _at_the_update_door(data_root, monkeypatch)
    band = PricingSchedule((0.0, None, None, 0.0), ((950_000, (1.0, None, None, 2.0)),),
                           source={"endpoint_tag": "vendor", "service_tier": None, "processing": "standard"})
    tariffs.lists["vendor/banded"] = {"vendor": band}
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps({"enabled": True, "items": [
        {"subagent_id": "critic", "recommended_use": "Reviews diffs.", "review_eligible": True,
         "route": {"kind": "api_model", "target_id": "vendor/banded"}}]}))
    assert managed_update_wave_inputs()["prompt_chars"] // 4 < 950_000  # the sample sits in the free band
    assert control._assisted_update_pays() is True
    assert managed_update_wave_estimate(0.0)["estimated_wave_usd"] == 0.0 and len(tariffs.reads) == 1


@pytest.mark.parametrize("case", ["free", "paid", "unreadable-before-a-tariff", "unreadable-after-a-fetched-zero",
                                  "inaccessible-before-a-tariff", "inaccessible-after-a-fetched-zero", "roster"])
def test_the_update_door_keeps_unreadable_money_a_spent_budget_and_a_bad_roster_apart(data_root, monkeypatch,
                                                                                      tariffs, case):
    """B (#5062): at the reached limit the update door keeps three outcomes apart. A seat's ledger read that fails (a
    real SQLite hold, or a ledger directory this process can no longer enter, whose file identity raises a native
    PermissionError; before any tariff or after a fetched zero) is the existing 'budget authority is unavailable'
    409; a paid seat is 'needs model budget'; both unwind the stash. A roster the review pool rejects is no money
    answer: it leaves the door as its own error, for the update's error path. A free seat goes on."""
    import contextlib
    import json
    import supervisor.git_ops as git_ops
    from ouroboros import pricing, usage_admission, usage_store
    from ouroboros.gateway import control
    from tests.test_usage_projection_contention import _held_exclusive

    class Admitted(Exception):
        pass

    _at_the_update_door(data_root, monkeypatch)
    monkeypatch.setattr("supervisor.queue_snapshot.saved_queue_ready", lambda: True)  # isolate money admission
    route = ({"kind": "agent_session", "target_id": "off", "credential_profile_id": "p"} if case == "roster" else
             {"kind": "api_model", "target_id": "vendor/paid-model" if case == "paid" else "vendor/free-model"})
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps({"enabled": True, "items": [
        {"subagent_id": "critic", "recommended_use": "Reviews diffs.", "review_eligible": True, "route": route}]}))
    unwound = []
    monkeypatch.setattr(control, "_unwind_stashed_update", lambda _tx, context: unwound.append(context) or "")
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", data_root)
    monkeypatch.setattr("supervisor.update_merge.existing_failed_update_ref", lambda *_a, **_kw: "")
    monkeypatch.setattr("supervisor.workers.handoff_repo_writer_admission",
                        lambda *_a, **_kw: (_ for _ in ()).throw(Admitted()))
    for module in (usage_admission, usage_store):  # every ledger wait this door may meet, scaled
        monkeypatch.setattr(module, "USAGE_LOCK_TIMEOUT_SEC", 0.3)
    plan = {"base_sha": "a" * 40, "target_sha": "b" * 40, "local_snapshot": "a" * 40, "code_conflict_paths": ["x.py"]}
    tx = {"phase": "stashing_local_work", "stash_sha": "", "local_work_carrier": "none"}
    with contextlib.ExitStack() as held:
        holding, decide, fetch = [], usage_admission._deciding_read, pricing._fetch_live_rows

        def hold_once():  # from here on the ledger cannot be read: a real SQLite hold, or its directory shut
            if not holding:
                holding.append(held.enter_context(_held_exclusive(data_root) if case.startswith("unreadable")
                                                  else _inaccessible_ledger(data_root)))

        if case.endswith("-before-a-tariff"):  # from just after Main's deciding read
            monkeypatch.setattr(usage_admission, "_deciding_read",
                                lambda root, decision: (decide(root, decision), hold_once())[0])
        elif case.endswith("-after-a-fetched-zero"):  # from just after the seat's catalog read
            monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *args: (fetch(*args), hold_once())[0])
        if case == "free":
            with pytest.raises(Admitted):
                control._start_assisted_merge_fenced(plan, tx)
        elif case == "roster":
            with pytest.raises(ValueError, match="concrete harness route"):  # not money: the update's own error path
                control._start_assisted_merge_fenced(plan, tx)
        else:
            response = control._start_assisted_merge_fenced(plan, tx)
            said = "needs model budget" if case == "paid" else "budget authority is unavailable"
            assert response.status_code == 409 and said in json.loads(response.body)["error"]
    assert unwound == ([] if case in ("free", "roster") else ["assisted_admission_failed"])
    assert len(tariffs.reads) == (0 if case == "roster" or case.endswith("-before-a-tariff") else 1)


@pytest.mark.parametrize("budget, model, admitted, reads", [
    ("1", "vendor/free-model", True, 1),  # reached, a free seat this worker never priced: read once, admitted
    ("1", "vendor/paid-model", False, 1),  # reached, a paid seat: read once, refused
    ("100", "vendor/paid-model", True, 0),  # funded: cached tariffs only, nothing read
], ids=["reached-free", "reached-paid", "funded"])
def test_the_commit_gates_wave_reads_an_unknown_seats_tariff_once_before_refusing(data_root, monkeypatch, tariffs,
                                                                                  budget, model, admitted, reads):
    """F5 (#5062): a worker's tariff cache is its own, so the commit review of an update the server admitted on a free
    seat's tariff starts cold there. At the reached limit the binding commit-gate wave reads each unknown seat's tariff
    once, on its own thread, before refusing; a funded wave reads none."""
    import threading
    from types import SimpleNamespace
    from ouroboros.tools import review_admission, review_helpers

    monkeypatch.setenv("TOTAL_BUDGET", budget)
    _reach_global_limit(data_root)  # $1 known
    monkeypatch.setattr(review_helpers, "emit_review_event", lambda _ctx, _event: None)
    seat = {"surface": "commit_review", "slot_id": "critic", "model": model, "prompt_chars": 400,
            "max_completion_tokens": 100, "use_local": False, "processing_preference": ""}
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id="resolver", root_task_id="resolver")):
        refusal = review_admission.admit_commit_gate_wave(SimpleNamespace(task_id="resolver"), [seat])
    assert (refusal is None) is admitted, refusal
    assert [(read[0], read[1]) for read in tariffs.reads] == [(model, threading.current_thread().name)] * reads


@pytest.mark.parametrize("budget, previous, current, expired, admitted, reads", [
    ("1", True, False, True, True, 1),  # reached, an expired catalog whose seat is now free: read once, admitted
    ("1", False, True, True, False, 1),  # ... whose seat is now paid: read once, refused
    ("1", True, True, False, False, 0),  # reached, a fresh positive price: refused, nothing read
    ("1", False, False, False, True, 0),  # reached, a fresh zero: admitted, nothing read
    ("100", False, True, True, True, 0),  # funded, an expired catalog: admitted, nothing read
], ids=["reached-expired-now-free", "reached-expired-now-paid", "reached-fresh-paid", "reached-fresh-zero",
        "funded-expired"])
def test_the_commit_gates_binding_wave_never_prices_by_an_expired_catalog(data_root, monkeypatch, budget, previous,
                                                                          current, expired, admitted, reads):
    """A (#5062): the commit gate's binding wave prices its packets by fresh rows only. A provider-wide catalog past
    its TTL is unknown there, so at the reached limit its second look reads it once on this thread and the current
    price decides; a funded wave reads nothing, and a passive estimate keeps the cached price, stale or not."""
    from ouroboros import pricing
    from ouroboros.tools import review_admission, review_helpers

    monkeypatch.setenv("TOTAL_BUDGET", budget)
    _reach_global_limit(data_root)  # $1 known
    monkeypatch.setattr(review_helpers, "emit_review_event", lambda _ctx, _event: None)
    billable = [previous]
    catalog_reads = _cloudru_reviewer(monkeypatch, billable)
    assert pricing.get_pricing(provider="cloudru")["cloudru/reviewer"][0] == float(previous) and catalog_reads
    if expired:
        from ouroboros.llm_pricing import cloudru_catalog

        pricing._pricing_fetched_at[cloudru_catalog().cache_key] -= pricing._pricing_ttl_sec() + 1
    billable[0] = current
    passive = ua.review_wave_admission(data_root, models=["cloudru::reviewer"], root_task_id="display",
                                       prompt_chars=400, max_completion_tokens=100, use_local=False)
    stale = passive["slot_bounds"][0]
    assert stale is not None and (stale > 0) is previous  # the cached price, stale or not, and nothing read
    seat = {"surface": "commit_review", "slot_id": "critic", "model": "cloudru::reviewer", "prompt_chars": 400,
            "max_completion_tokens": 100, "use_local": False, "processing_preference": ""}
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id="resolver", root_task_id="resolver")):
        refusal = review_admission.admit_commit_gate_wave(SimpleNamespace(task_id="resolver"), [seat])
    assert (refusal is None) is admitted, refusal
    assert catalog_reads == [previous] + [current] * reads


@pytest.mark.parametrize("budget, root_cap, model, admitted, reads", [
    ("1", None, "vendor/free-model", True, 1),  # reached, a free seat this worker never priced: read once, admitted
    ("1", None, "vendor/paid-model", False, 1),  # reached, a paid seat: read once, refused
    ("100", 1.0, "vendor/free-model", False, 0),  # the work's own spent cap refuses a known $0 too: nothing read
    ("100", None, "vendor/paid-model", True, 0),  # funded: cached tariffs only, nothing read
], ids=["reached-free", "reached-paid", "task-cap-free", "funded"])
def test_a_plan_asks_wave_reads_an_unknown_seats_tariff_once_before_refusing(data_root, monkeypatch, tariffs, budget,
                                                                             root_cap, model, admitted, reads):
    """#5202: a plan ask's admission binds (a refused ask writes nothing, its plan included) and its worker starts with
    no reviewer tariff, so at the reached global limit it reads each unknown API seat's tariff once on the tool's
    thread, as the commit gate does. A reached per-task cap still refuses every seat; a funded ask reads none."""
    import threading
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools import review_helpers
    from ouroboros.tools.plan_review_runtime import plan_wave_budget_gate

    monkeypatch.setenv("TOTAL_BUDGET", budget)
    _reach_global_limit(data_root)  # $1 known, spent under the root "root"
    monkeypatch.setattr(review_helpers, "emit_review_event", lambda _ctx, _event: None)
    seat = SimpleNamespace(slot_id="critic", model=model, route=ReviewRouteKind.API_CHAT, use_local=False,
                           processing_preference="")
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id="planner", root_task_id="root",
                                      root_limit_usd=root_cap)):
        admission = plan_wave_budget_gate(SimpleNamespace(task_id="planner"), [seat], {}, 400)
    assert (admission is None) is admitted, admission
    assert [(read[0], read[1]) for read in tariffs.reads] == [(model, threading.current_thread().name)] * reads


@pytest.mark.parametrize("member_routes, refused", [
    ((), False),  # review-only late work: the answered root runs nothing again, its unsent review is never sent
    ((SUBSCRIPTION, "small-model (local)"), False),  # every member it lets start is free
    ((SUBSCRIPTION, PAID_API), True),  # a member that pays: the mixed Resume stays refused
])
def test_at_the_limit_an_answered_roots_resume_refuses_only_work_that_needs_paid_admission(
        tmp_path, monkeypatch, member_routes, refused):
    """The Resume of an answered root's Pause (its late phase or its tree) asks the global limit about what it
    starts: the tree's queued and warm members, each by its own route; it stays an explicit Resume per root."""
    from supervisor import budget_resume, continuation_admission

    queue, _state, workers, _sent = _install_queue(tmp_path, monkeypatch)  # remaining $0
    monkeypatch.setenv("OUROBOROS_MODEL", SUBSCRIPTION)
    monkeypatch.setenv("USE_LOCAL_MAIN", "")
    monkeypatch.setattr(budget_resume, "_restart_or_update_refusal", lambda *_a: None)
    monkeypatch.setattr("ouroboros.cancel_intents.has_active_intent", lambda *_a, **_k: False)
    monkeypatch.setattr(continuation_admission, "action_writers", lambda *_a, **_k: [])
    for index, target in enumerate(member_routes):
        workers.PENDING.append({**_scheduled_child("api_model", target, (SUBSCRIPTION, "inherited"),
                                                   tid=f"member-{index}", root="answered"), "priority": 1})
    refusal = budget_resume._late_phase_refusal(queue, tmp_path, "answered", {"status": "completed"},
                                                {"fence_id": "fence"})
    assert (refusal or {}).get("error") == ("budget_still_exhausted" if refused else None)


def test_at_the_limit_the_owners_resume_of_an_answered_roots_unsent_late_review_proceeds(tmp_path, monkeypatch):
    """Through the real door (``resume_budget_paused_task`` -> ``resume_late_phase``): the Pause of an answered root
    whose only late work is a review never sent (a preparation pointer: it is never sent again) starts nothing that
    pays, so at the reached global limit its explicit Resume releases the Pause."""
    from ouroboros import owner_pause
    from ouroboros.review_operation import _update_operations
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result
    from ouroboros.utils import utc_now_iso
    from supervisor.owner_pause_control import refresh_owner_pause_tree

    queue, _state, _workers, sent = _install_queue(tmp_path, monkeypatch)  # remaining $0
    write_task_result(tmp_path, "answered", STATUS_COMPLETED, result="The answer.")
    _update_operations(tmp_path, "answered", lambda rows: {**rows, "late-review": {
        "surface": "commit_review", "retry_key": "k", "task_attempt": 1, "controller": {}, "operations": {"s": "op"},
        "recorded_at": utc_now_iso(), "state": "preparing"}}, create=True)
    fence, created = owner_pause.install_fence(tmp_path, "answered", request_id="pause-answered", late_work=True)
    assert created and owner_pause.fence_closed(fence)
    assert refresh_owner_pause_tree("answered") == owner_pause.FENCE_PAUSED  # the tick's census settles the Pause
    outcome = queue.resume_budget_paused_task("answered")
    assert outcome.get("ok") is True and outcome.get("late_phase") == "resumed", outcome
    assert not owner_pause.fence_closed(owner_pause.read_fence(tmp_path, "answered")) and sent == []


@pytest.mark.parametrize("model, admitted", [("vendor/free-model", True), ("vendor/paid-model", False)])
def test_the_reservation_prices_an_unknown_ordinary_bound_once_more_at_a_reached_limit(data_root, tariffs, model,
                                                                                       admitted):
    """R6: a fresh worker holds no endpoint list and the ordinary pool's reservation reads none, so its bound is
    unknown; refused at the reached limit, it reads the tariff once outside the money transaction and decides again.
    With room nothing is read."""
    request = _paid(data_root, model=model, provider="openrouter", reservation_usd=None, estimate_ordinary_pool=True,
                    prompt_tokens_estimate=1000, max_completion_tokens=100)
    ua.release_attempt(ua.reserve_attempt(request))  # room: no second look, no read
    assert tariffs.reads == []
    _reach_global_limit(data_root)
    if admitted:
        assert _row(data_root, ua.reserve_attempt(request))["reservation_upper_bound_usd"] == 0.0
    else:
        with pytest.raises(ua.BudgetExceeded):
            ua.reserve_attempt(request)
    assert [read[0] for read in tariffs.reads] == [model]


@pytest.mark.parametrize("nontext, admitted", [(False, True), (True, False)], ids=["text-only", "non-text"])
def test_the_second_look_keeps_the_media_gate(data_root, tariffs, nontext, admitted):
    """#5144 x R6: the reservation's one second look prices with the request's own non-text fact, so a $0 text tariff
    stating a conditional media meter is admitted at the reached limit for a text-only call, while a call carrying
    non-text input stays unknown after its read and, on an API route, pays (R3): refused."""
    from ouroboros.pricing import PricingSchedule

    tariffs.lists["vendor/free-vision"] = {"vendor": PricingSchedule((0.0, None, None, 0.0), source={
        "endpoint_tag": "vendor", "service_tier": None, "processing": "standard", "conditional_charges": ["image"]})}
    request = _paid(data_root, model="vendor/free-vision", provider="openrouter", reservation_usd=None,
                    estimate_ordinary_pool=True, prompt_tokens_estimate=1000, max_completion_tokens=100,
                    has_nontext_input=nontext)
    _reach_global_limit(data_root)
    if admitted:
        assert _row(data_root, ua.reserve_attempt(request))["reservation_upper_bound_usd"] == 0.0
    else:
        with pytest.raises(ua.BudgetExceeded) as refused:
            ua.reserve_attempt(request)
        assert refused.value.limit_scope == "global"
    assert [read[0] for read in tariffs.reads] == ["vendor/free-vision"]  # the second look read it, once


def _store_busy_once(monkeypatch, step, meanwhile):
    """``ua.<step>`` finds the money store busy once; ``meanwhile`` is what happens while its caller waits for it."""
    from ouroboros import queue_observation
    from ouroboros.store import StoreBusy

    original, busy = getattr(ua, step), [StoreBusy("another writer", reason="contention")]

    def once(*args, **kwargs):
        if busy:
            raise busy.pop()
        return original(*args, **kwargs)

    monkeypatch.setattr(ua, step, once)
    monkeypatch.setattr(queue_observation, "_sleep", lambda _seconds: meanwhile())


@pytest.mark.parametrize("stands", [True, False], ids=["stands", "withdrawn"])
def test_a_reservation_that_waited_is_admitted_again_before_it_reads_a_cloudru_tariff(data_root, monkeypatch, tariffs,
                                                                                      stands):
    """What admitted the request can be withdrawn while its reservation waits for the store, and a Cloud.ru tariff is
    read from the recipient itself: its caller is asked again first, and a refusal keeps its type with nothing read
    and nothing reserved."""
    from ouroboros.llm_pricing import cloudru_catalog
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission

    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "offline-test")
    catalog, admissions, gone = cloudru_catalog(), [], []
    tariffs.lists[catalog] = {"cloudru/reviewer": (0.0, 0.0, 0.0, 0.0)}
    request = _paid(data_root, model="cloudru::reviewer", provider="cloudru", reservation_usd=None,
                    cloudru_catalog=catalog)

    def admission():
        admissions.append(len(tariffs.reads))  # the reads made before it
        if gone:
            raise LinkedRowsWithheld("withdrawn")

    _store_busy_once(monkeypatch, "_merge_scope", lambda: None if stands else gone.append("withdrawn"))
    with with_queue_wait_admission(admission):
        if stands:
            assert _row(data_root, ua.reserve_attempt(request))["reservation_upper_bound_usd"] == 0.0
        else:
            with pytest.raises(LinkedRowsWithheld):
                ua.reserve_attempt(request)
            assert ledger_rows(data_root) == []
    assert admissions == [0] and [read[0] for read in tariffs.reads] == [catalog] * stands


@pytest.mark.parametrize("case, asynchronous, waited", [
    ("funded", False, ""), ("free", False, ""), ("free", True, ""), ("paid", False, ""), ("paid", True, ""),
    ("free", False, "stands"), ("free", True, "stands"),
    ("free", False, "gone waiting"), ("free", True, "gone waiting"),
    ("free", False, "gone reading"), ("free", True, "gone reading"),
])
def test_ordinary_chat_second_look_reseals_one_unsent_attempt(data_root, monkeypatch, tariffs, case, asynchronous,
                                                              waited):
    """``waited``: the first reservation waited for the money store. Its caller is asked again before the second look
    reads the catalogue, and the copy resealed by that catalogue still knows its call waited: it is asked once more
    before it is reserved and before it is sent. A call that did not wait is asked nothing."""
    from ouroboros import pricing
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm_attempt import recipient_scope
    from ouroboros.physical_attempt_context import LinkedRowsWithheld, with_queue_wait_admission
    from ouroboros.pricing import PricingSchedule
    from ouroboros.request_wire_contract import physical_candidate_sha256
    from ouroboros.request_wire_recovery import current_wire_candidate
    from ouroboros.response_limits import ResponseLimit
    from ouroboros.utils import utc_now_iso
    from tests._openrouter_wire import completion, run_driver

    _reach_global_limit(data_root)
    monkeypatch.setenv("TOTAL_BUDGET", "100" if case == "funded" else "1")
    model, asked = "vendor/new-endpoint", 393_216
    target = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "model": model,
              "usage_model": model, "resolved_model": model, "supports_openrouter_extensions": True, "api_key": "fixture",
              "_raised_openrouter_parameters": frozenset({"max_tokens", "reasoning"})}
    scope, stamped = recipient_scope(target), utc_now_iso()
    assert scope  # otherwise Main cannot take the raised path even when the first quote is unknown
    window = WindowLimit(1_048_576, "total", "provider_metadata", stamped)
    context = ua.PhysicalAttemptContext("owner_max", "max", "fresh_route_usage", scope, "exec:round:1", None,
        window.tokens, False, False, measurement_density=1.0, window_observation_fp=scope,
        window_record=WindowRecord(scope, total=window, reserve=65_536))
    limit = ResponseLimit(asked, "asserted", "owner_ack", stamped)
    monkeypatch.setattr("ouroboros.response_limits.response_limit_for_target", lambda _target: limit)
    monkeypatch.setattr("ouroboros.request_wire_contract.canonical_wire_evidence_root", lambda: data_root)
    tariffs.lists[model] = {"only-endpoint": PricingSchedule((0.0, None, None, float(case == "paid")), source={
        "endpoint_tag": "only-endpoint", "processing": "standard", "service_tier": None,
        "max_completion_tokens": 131_072, "context_length": 1_048_576})}
    kwargs = {"model": model, "messages": [{"role": "user", "content": "describe"}], "max_tokens": asked,
              "extra_body": {"reasoning": {"effort": "high"}}}
    sent, admissions, gone = [], [], []

    def create(**payload):
        sent.append((payload, current_wire_candidate().candidate_sha256))
        return completion(model=model, usage={"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0})

    def admission():
        admissions.append(len(tariffs.reads))  # the reads made before it
        if gone:
            raise LinkedRowsWithheld("withdrawn")

    if waited:
        _store_busy_once(monkeypatch, "_locked", lambda: gone.append(True) if waited == "gone waiting" else None)
    if waited == "gone reading":
        fetch = pricing._fetch_live_rows
        monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *read: gone.append(True) or fetch(*read))
    with (ua.usage_scope(ua.UsageScope(drive_root=data_root)), ua.bind_physical_attempt_context(context),
          ua.physical_attempt_limit(1), with_queue_wait_admission(admission)):
        if waited.startswith("gone"):
            with pytest.raises(LinkedRowsWithheld):
                run_driver(create, kwargs, target, asynchronous=asynchronous)
        elif case == "paid":
            with pytest.raises(ua.BudgetExceeded) as refused:
                run_driver(create, kwargs, target, asynchronous=asynchronous)
            assert refused.value.limit_scope == "global"
        else:
            run_driver(create, kwargs, target, asynchronous=asynchronous)
    assert [read[0] for read in tariffs.reads] == ([] if case == "funded" or waited == "gone waiting" else [model])
    assert admissions == {"stands": [0, 1, 1], "gone waiting": [0], "gone reading": [0, 1]}.get(waited, [])
    attempts = [row for row in ledger_rows(data_root) if row["model"] == model]
    if case == "paid" or waited.startswith("gone"):
        assert not sent and not attempts
    else:
        (payload, signature), = sent
        attempt, = attempts
        assert payload["max_tokens"] == (asked if case == "funded" else 131_072)
        assert "service_tier" not in payload and "service_tier" not in payload["extra_body"]
        assert attempt["candidate_raw_sha256"] == physical_candidate_sha256(payload) == signature
        assert attempt["reservation_upper_bound_usd"] == (None if case == "funded" else 0.0)
