"""Ordinary quota observations and credit preflight on a mixed pool (Claudexor #842).

A spent login that may run on credits must not be hidden by a sibling in
cooldown; a cooldown on the pinned login itself stays the engine's hard
refusal. Passive readers keep their verdicts. The engine alone admits the
paid start. Offline fixtures only: no daemon, account or network.
"""

from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from ouroboros.claudexor_observations import quota_availability
from ouroboros.delegate_shared import delegate_payload
from ouroboros.gateways.claudexor import ClaudexorSubscriptionWindowExhausted
from ouroboros.review_session_preparation import _require_route_headroom
from ouroboros.subagent_route_health import check_start_route
from ouroboros.subagents import DelegationRoute, delegated_run_shape, route_health
from ouroboros.subscription_census import body_text, build_census
from ouroboros.usage_accounting import UsageScope, usage_scope

SPENT, SOON, LATE = "2099-08-03T12:00:00Z", "2099-08-03T10:00:00Z", "2099-08-03T16:00:00Z"
HARNESS = "codex"
MODEL = "gpt-6.3-astra"
CLIENT = "ouroboros-test"


def _row(profile, state, reset, *, freshness="fresh"):
    return {"subject": {"harness": HARNESS, "subject_id": profile}, "freshness": freshness,
            "constraints": [{"used_ratio": 0.4 if state == "available" else 1.0, "resets_at": reset}],
            "availability": {"state": state, "resets_at": reset}}


def _envelope(*rows, model=MODEL):
    return {"snapshots": list(rows), "absences": [],
            "availability_scope": {"model": model, "requestKind": "text", "basis": "quota_block"}}


def _ordinary_denial():
    row = _row("account-a", "exhausted", None)
    row["subject"]["credential_route"] = "vendor_native"
    row["availability"]["blocking_constraints"] = ["codex:ordinary_usage_denied"]
    row["constraints"][0].update(used_ratio=0.9, resets_at=LATE, freshness="fresh", window_seconds=604_800)
    return row


def _undated_full_window(*, exhausted=False, window_id="codex:primary"):
    row = _row("account-a", "exhausted" if exhausted else "available", None)
    row["subject"]["credential_route"] = "vendor_native"
    row["availability"]["blocking_constraints"] = [window_id] if exhausted else []
    row["constraints"] = [{"id": window_id, "used_ratio": 1,
                           "window_seconds": 604_800 if window_id == "codex:secondary" else 18_000,
                           "resets_at": None, "cooldown_until": None,
                           "freshness": "fresh", "applies_to_request_kinds": ["text"]}]
    return row


class _Gateway:
    engine_version = "9.9.9"

    def __init__(self, *rows):
        self._rows = list(rows)
        self.accounts = [{"harnessId": HARNESS, "profileId": "account-a", "mode": "native_credits",
                          "payerId": "payer-a", "payerLabel": "Fixture payer", "enabled": True,
                          "revision": "revision-a", "eligible": True, "reason": None}]
        self.credit_reads = 0

    def agent_capabilities(self):
        return {"harnesses": [{"id": HARNESS, "enabled": True,
                               "accessProfilesSupported": ["readonly", "workspace_write"]}]}

    def quota_state(self, *, view, model, request_kind):
        assert (view, model, request_kind) == ("resources_freshness", MODEL, "text")
        return _envelope(*self._rows, model=model)

    def operations(self, *, timeout_sec):
        assert timeout_sec > 0
        return [{"method": method, "path": "/v2/account-credits"} for method in ("GET", "PATCH")]

    def _request(self, method, path, *, timeout_sec):
        target = urlsplit(path)
        assert (method, target.path) == ("GET", "/v2/account-credits")
        assert parse_qs(target.query) == {"client": [CLIENT], "model": [MODEL]}
        assert timeout_sec > 0
        self.credit_reads += 1
        return {"client": CLIENT, "accounts": self.accounts}


@pytest.fixture
def approval_scope(monkeypatch, tmp_path):
    """Use actual approval selection without consulting the installation or wallet."""
    monkeypatch.setattr("ouroboros.claudexor_credits.credit_client", lambda: CLIENT)
    monkeypatch.setattr("ouroboros.claudexor_credit_dispatch.paid_dispatch_allowed", lambda ctx: True)
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="fixture-work", root_task_id="fixture-work")):
        yield


def test_a_cooldown_sibling_does_not_hide_the_login_that_may_run_on_credits():
    mixed = _envelope(_row("account-a", "exhausted", SPENT), _row("account-b", "cooldown", SOON))
    # A passive reader keeps its verdict: some quota is spent, recheck at the earliest reset.
    passive = quota_availability(mixed, HARNESS, model=MODEL)
    assert (passive["state"], passive["resets_at"]) == ("exhausted", SOON)
    # Dispatch: account-a is pure spent quota, so the route is credit-eligible.
    pure = quota_availability(mixed, HARNESS, model=MODEL, pure_quota=True)
    assert (pure["state"], pure["resets_at"]) == ("exhausted", SOON)


def test_fresh_ordinary_denial_overrides_neither_measured_windows_nor_other_logins():
    denied, available = _ordinary_denial(), _row("account-b", "available", SOON)
    mixed = _envelope(denied, available)
    assert quota_availability(mixed, HARNESS, model=MODEL)["state"] == "available"
    assert quota_availability(mixed, HARNESS, model=MODEL, profile="account-b")["state"] == "available"
    assert quota_availability(mixed, HARNESS, model=MODEL, profile="account-a") == {
        "state": "exhausted", "resets_at": None, "execution_guaranteed": False,
    }
    assert (denied["constraints"][0]["used_ratio"], denied["constraints"][0]["resets_at"]) == (0.9, LATE)
    unknown = _row("account-b", "available", SOON, freshness="stale")
    assert quota_availability(_envelope(denied, unknown), HARNESS, model=MODEL)["state"] == "unknown"


@pytest.mark.parametrize("invalid", ["stale", "untyped", "missing", "invalid", "past", "image", "legacy", "wrong_scope",
                                    "wrong_route", "wrong_harness", "no_profile"])
def test_only_a_fresh_typed_named_codex_text_denial_is_undated_evidence(invalid):
    row = _ordinary_denial()
    envelope = _envelope(row)
    harness, request_kind = HARNESS, "text"
    if invalid == "stale":
        row["freshness"] = "stale"
    elif invalid == "untyped":
        row["availability"]["blocking_constraints"] = ["secondary"]
    elif invalid == "missing":
        del row["availability"]["resets_at"]
    elif invalid in ("invalid", "past"):
        row["availability"]["resets_at"] = {"invalid": "2099-02-30T12:00:00Z", "past": "1970-01-01T00:00:00Z"}[invalid]
    elif invalid == "image":
        request_kind = envelope["availability_scope"]["requestKind"] = "image"
    elif invalid == "legacy":
        del envelope["availability_scope"]
    elif invalid == "wrong_scope":
        envelope["availability_scope"]["model"] = None
    elif invalid == "wrong_route":
        row["subject"]["credential_route"] = "managed_api_key"
    elif invalid == "wrong_harness":
        harness = row["subject"]["harness"] = "claude"
    else:
        row["subject"]["subject_id"] = None
    verdict = quota_availability(envelope, harness, model=MODEL, request_kind=request_kind, now=3600)
    assert (verdict["state"], verdict["resets_at"]) == ("unknown", None)


def test_live_dated_cooldown_on_the_same_subject_wins_over_ordinary_denial():
    denied, cooldown = _ordinary_denial(), _row("account-a", "cooldown", SOON, freshness="stale")
    cooldown["subject"]["credential_route"] = "vendor_native"
    for pure in (False, True):
        verdict = quota_availability(_envelope(denied, cooldown), HARNESS, model=MODEL, pure_quota=pure)
        assert (verdict["state"], verdict["resets_at"]) == ("cooldown", SOON)


@pytest.mark.parametrize("exhausted", [False, True], ids=["legacy-conflict", "engine-bound-refusal"])
@pytest.mark.parametrize("beside_low", [False, True], ids=["only-window", "two-counters"])
@pytest.mark.parametrize("window_id,other_id", [("codex:primary", "codex:secondary"), ("codex:secondary", "codex:primary")])
def test_full_undated_window_needs_engine_refusal_and_never_blocks_on_a_date(exhausted, beside_low, window_id, other_id):
    row = _undated_full_window(exhausted=exhausted, window_id=window_id)
    if beside_low:
        low = _undated_full_window(window_id=other_id)["constraints"][0]
        low.update(used_ratio=0.31, resets_at=LATE)
        row["constraints"].insert(int(other_id == "codex:secondary"), low)
    verdict = quota_availability(_envelope(row), HARNESS, model=MODEL)
    assert (verdict["state"], verdict["resets_at"]) == ("exhausted" if exhausted else "unknown", None)
    gateway, shape = _Gateway(row), delegated_run_shape(False)
    route = DelegationRoute(HARNESS, MODEL, "high", profile_id="account-a")
    _require_route_headroom(gateway, route, shape)
    assert route_health(gateway, HARNESS, shape, route_model=MODEL, pinned_profile="account-a",
                        for_dispatch=True) == ("", "")
    assert gateway.credit_reads == 0


@pytest.mark.parametrize("window_edit", [
    {"id": "other"}, {"freshness": "stale"}, {"used_ratio": 0.9}, {"applies_to_models": [MODEL]},
    {"applies_to_request_kinds": ["image"]}, {"resets_at": LATE}, {"cooldown_until": LATE},
])
def test_undated_refusal_needs_the_same_applicable_fresh_full_window(window_edit):
    row = _undated_full_window(exhausted=True)
    row["constraints"][0].update(window_edit)
    assert quota_availability(_envelope(row), HARNESS, model=MODEL)["state"] == "unknown"


def test_undated_refusal_joins_the_named_window_not_another_full_counter():
    row = _undated_full_window(exhausted=True)
    primary = row["constraints"][0]
    secondary = _undated_full_window(window_id="codex:secondary")["constraints"][0]
    row["constraints"].append(secondary)
    assert quota_availability(_envelope(row), HARNESS, model=MODEL)["state"] == "exhausted"
    row["availability"]["blocking_constraints"] = ["codex:secondary"]
    secondary["used_ratio"] = 0.31
    assert quota_availability(_envelope(row), HARNESS, model=MODEL)["state"] == "unknown"
    primary["used_ratio"] = 0.31
    row["availability"].update(state="available", blocking_constraints=[])
    assert quota_availability(_envelope(row), HARNESS, model=MODEL)["state"] == "available"


def test_undated_named_window_does_not_need_a_known_id_or_widen_to_images():
    row = _undated_full_window(exhausted=True, window_id="new-engine-window")
    assert quota_availability(_envelope(row), HARNESS, model=MODEL)["state"] == "exhausted"
    envelope = _envelope(row, model="gpt-image-2")
    envelope["availability_scope"]["requestKind"] = "image"
    assert quota_availability(envelope, HARNESS, model="gpt-image-2", request_kind="image")["state"] == "unknown"
    row["availability"].update(state="available", blocking_constraints=[])
    row["constraints"].append({"id": "image-window", "used_ratio": 0.5, "freshness": "fresh",
                               "applies_to_request_kinds": ["image"]})
    assert quota_availability(envelope, HARNESS, model="gpt-image-2", request_kind="image")["state"] == "available"


def test_auto_does_not_invent_an_ordinary_denial_reset_from_a_cooldown_sibling():
    denied, cooldown = _ordinary_denial(), _row("account-b", "cooldown", SOON)
    gateway, shape = _Gateway(denied, cooldown), delegated_run_shape(False)
    # The passive pool is known blocked, but must not borrow a deadline from B.
    verdict = quota_availability(_envelope(denied, cooldown), HARNESS, model=MODEL)
    assert (verdict["state"], verdict["resets_at"]) == ("exhausted", None)
    for pin in ("", "account-a"):
        _require_route_headroom(gateway, DelegationRoute(HARNESS, MODEL, "high", profile_id=pin), shape)
        assert route_health(gateway, HARNESS, shape, route_model=MODEL, pinned_profile=pin) == ("", "")
    assert gateway.credit_reads == 0


def test_census_counts_the_undated_denial_without_a_reset_or_freshness_loss():
    denied = _ordinary_denial()
    payload = {"profiles": {"profiles": [{"profile": {"harness_id": HARNESS, "profile_id": "account-a",
               "credential_kind": "config_dir_login", "enabled": True}}]}, "quota": [denied],
               "availability_scope": _envelope(model=None)["availability_scope"]}
    families = build_census(payload, now=3600)
    assert body_text(families) == "codex 1 at limit"
    assert families[HARNESS]["earliest_reset"] is None and families[HARNESS]["windows"] == []


def test_a_cooldown_on_the_same_login_is_not_pure_quota():
    # Two live blocks of ONE login: spent quota beside a cooldown. In Auto a
    # spent sibling still qualifies; pinned, that login alone is judged.
    rows = [_row("account-a", "exhausted", SPENT), _row("account-a", "cooldown", SOON),
            _row("account-b", "exhausted", LATE)]
    assert quota_availability(_envelope(*rows), HARNESS, model=MODEL, pure_quota=True)["state"] == "exhausted"
    pinned = quota_availability(_envelope(*rows), HARNESS, model=MODEL, profile="account-a", pure_quota=True)
    assert (pinned["state"], pinned["resets_at"]) == ("cooldown", SOON)
    spent = quota_availability(_envelope(*rows), HARNESS, model=MODEL, profile="account-b", pure_quota=True)
    assert (spent["state"], spent["resets_at"]) == ("exhausted", LATE)
    # Two spent blocks of one login are one pure subject at its earliest reset.
    both = _envelope(_row("account-a", "exhausted", SPENT), _row("account-a", "exhausted", SOON))
    assert quota_availability(both, HARNESS, model=MODEL, profile="account-a", pure_quota=True)["resets_at"] == SOON


def test_dispatch_preflight_clears_the_wait_only_with_an_eligible_grant(approval_scope):
    mixed = _Gateway(_row("account-a", "exhausted", SPENT), _row("account-b", "cooldown", SOON))
    shape = delegated_run_shape(False)

    assert route_health(mixed, HARNESS, shape, route_model=MODEL, for_dispatch=True) == ("", "")
    assert mixed.credit_reads == 1

    # The passive readers (deep self-review's slot screen, the scheduled start's
    # availability) still carry the dated recheck.
    assert route_health(mixed, HARNESS, shape, route_model=MODEL) == ("", SOON)
    assert mixed.credit_reads == 1

    mixed.accounts[0].update(eligible=False, reason="credits_unconfirmed")
    assert route_health(mixed, HARNESS, shape, route_model=MODEL, for_dispatch=True) == ("", SOON)
    mixed.accounts[0].update(enabled=False, reason="not_enabled")
    assert route_health(mixed, HARNESS, shape, route_model=MODEL, for_dispatch=True) == ("", SOON)
    assert mixed.credit_reads == 3


def test_available_quota_and_a_pinned_cooldown_never_ask_for_a_grant(approval_scope):
    shape = delegated_run_shape(False)
    live = _Gateway(_row("account-a", "exhausted", SPENT), _row("account-b", "available", SOON))
    assert route_health(live, HARNESS, shape, route_model=MODEL, for_dispatch=True) == ("", "")
    cooling = _Gateway(_row("account-a", "cooldown", SOON), _row("account-a", "exhausted", SPENT),
                       _row("account-b", "exhausted", SPENT))
    assert route_health(cooling, HARNESS, shape, route_model=MODEL, pinned_profile="account-a",
                        for_dispatch=True) == ("", SOON)
    assert live.credit_reads == cooling.credit_reads == 0


def test_start_consumers_block_only_without_the_grant(approval_scope, monkeypatch):
    """The readers that gate a send: delegate start and a review seat's headroom."""
    monkeypatch.setattr("ouroboros.subscription_census.note_limit_failure", lambda code: None)
    monkeypatch.setattr("ouroboros.delegate_evidence.record_start_blocked", lambda ctx, task_id, reason: None)
    monkeypatch.setattr("ouroboros.engine_facts.engine_pool_line", lambda: "fixture pool")
    gateway = _Gateway(_row("account-a", "exhausted", SPENT), _row("account-b", "cooldown", SOON))
    shape = delegated_run_shape(False)
    route = DelegationRoute(HARNESS, MODEL, "high")
    ctx = SimpleNamespace(task_id="fixture-work")

    _require_route_headroom(gateway, route, shape)
    refusal, catalog = check_start_route(ctx, gateway, route, shape, "", {}, actor={}, request=None)
    assert refusal is None and catalog == gateway.agent_capabilities()
    assert gateway.credit_reads == 2

    gateway.accounts.clear()
    with pytest.raises(ClaudexorSubscriptionWindowExhausted) as error:
        _require_route_headroom(gateway, route, shape)
    assert (error.value.code, error.value.reset_at) == ("subscription_window_exhausted", SOON)
    result, catalog = check_start_route(ctx, gateway, route, shape, "", {}, actor={}, request=None)
    assert catalog is None
    refusal = delegate_payload(result)
    assert (refusal["reason"], refusal["reset_at"]) == ("subscription_window_exhausted", SOON)
    assert refusal["definitely_unrun"] is True
    assert gateway.credit_reads == 4


def test_persistent_preflight_shares_admitted_catalog_without_credit_reads_on_retry(approval_scope, monkeypatch):
    gateway = _Gateway(_row("account-a", "exhausted", SPENT), _row("account-b", "cooldown", SOON))
    ctx = SimpleNamespace(task_id="fixture-work")
    route, shape = DelegationRoute(HARNESS, MODEL), delegated_run_shape(False)
    catalog = gateway.agent_capabilities()
    catalog["runControlKeys"] = ["reasoningMode", "strictModel"]
    catalog["harnesses"][0]["reasoningModes"] = ["persistent"]
    catalog_reads = []

    def read_catalog():
        catalog_reads.append(catalog)
        return catalog

    monkeypatch.setattr(gateway, "agent_capabilities", read_catalog)
    monkeypatch.setattr("ouroboros.claudexor_credit_dispatch.paid_dispatch_allowed", lambda value: value is ctx)
    monkeypatch.setattr("ouroboros.subscription_census.note_limit_failure", lambda code: None)
    monkeypatch.setattr("ouroboros.delegate_evidence.record_start_blocked", lambda ctx, task_id, reason: None)
    monkeypatch.setattr("ouroboros.engine_facts.engine_pool_line", lambda: "fixture pool")
    refusal, admitted = check_start_route(ctx, gateway, route, shape, "", {},
                                          actor={"effort_fact": {"source": "persistent"}}, request=None)
    assert refusal is None and admitted is catalog
    assert len(catalog_reads) == gateway.credit_reads == 1

    body = {"reasoningMode": "persistent", "strictModel": True}
    refusal, admitted = check_start_route(ctx, gateway, route, shape, "pending", {}, actor={}, request=body)
    facts = delegate_payload(refusal)
    assert admitted is None and facts["pending_invocation_id"] == "pending"
    assert (facts["reason"], facts["reset_at"]) == ("subscription_window_exhausted", SOON)
    assert not facts.get("definitely_unrun") and body == {"reasoningMode": "persistent", "strictModel": True}
    assert len(catalog_reads) == 2 and gateway.credit_reads == 1
