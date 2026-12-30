"""The route inspector can price a different model's input without reading or changing a live route."""
from __future__ import annotations

import contextlib
import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, config, context_window, route_inspection

MODEL = "claudexor::codex=sample"
SPELLED = "claudexor@default::codex=sample"
REMOTE = "claudexor@away::codex=sample"
CLAUDE = "claudexor::claude=alias"


def _ago(seconds):
    return (ce.utc_now() - timedelta(seconds=seconds)).isoformat()


def _account(data, profile, tokens, *, age, model=MODEL, identity="", accepted=0, refused=0):
    options = dict(source_id=model.split("::")[1].split("=")[0], credential_profile_id=profile,
                   account_fingerprint=identity or "private-" + profile)
    fp = ce.route_fingerprint(provider="claudexor", model=model, options=options)
    row = ce.CapabilityEvidence(tokens, ce.STATUS_CONFIRMED if tokens else ce.STATUS_UNPROBEABLE,
        ce.SOURCE_PROVIDER_METADATA, fp, model, "claudexor", ts=_ago(age), **options,
        detail="private-detail", provenance="private-catalog").to_json()
    data.setdefault("probes", {})[fp] = row
    rows = data.setdefault("main_windows", {}).setdefault(fp, {"observations": []})["observations"]
    if accepted:
        rows.append(dict(accepted=accepted, kind="input", ts=_ago(age), sequence=1))
    if refused:
        rows.append(dict(refused=refused, kind="total", basis="provider_stated", ts=_ago(age), sequence=2))
    return fp


@pytest.fixture
def reader(tmp_path, monkeypatch):
    from ouroboros.llm import LLMClient

    settings = {"OUROBOROS_MODEL": MODEL}
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    # Stub the existing quota reader separately. The window projection must issue no query.
    gateway = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("ouroboros.llm_claudexor.metadata_gateway", lambda *a, **kw: gateway)
    monkeypatch.setattr("ouroboros.remote_engines.gateway", lambda *a, **kw: gateway)
    monkeypatch.setattr("ouroboros.gateways.claudexor_routing.read_routing_observations", lambda gw: None)
    ctx = SimpleNamespace(drive_root=tmp_path / "child", active_model=MODEL, active_context_mode="max",
                          task_metadata={}, context_fit_plan=SimpleNamespace(model_role="main", accepted=9_999_999))
    path = ce._store_path(tmp_path)
    path.parent.mkdir(exist_ok=True)
    data = {}

    def forbid(*a, **kw):
        pytest.fail("Window inspection tried a live read or write")

    def inspect(**selector):
        if data:
            ce.atomic_write_json(path, data)
        original = path.read_bytes() if path.exists() else None
        reads = []
        load = ce._read

        def read(root):
            reads.append(root)
            return load(root)

        with monkeypatch.context() as patch:
            patch.setattr(ce, "_read", read)
            for name in ("_save", "_store_evidence", "_local_health_window", "_claudexor_metadata_evidence", "probe"):
                patch.setattr(ce, name, forbid)
            patch.setattr("ouroboros.local_model.get_manager", forbid)
            patch.setattr("ouroboros.server_window.ollama_window_request", forbid)
            patch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(forbid))
            patch.setattr(LLMClient, "chat", forbid)
            patch.setattr(context_window, "_publish_read", forbid)
            result = json.loads(route_inspection.inspect_route_tool(ctx, **selector))
        assert reads in ([], [tmp_path])
        assert (path.read_bytes() if path.exists() else None) == original
        window = result["context_window"]
        assert "private-" not in json.dumps(window)
        return window

    return SimpleNamespace(settings=settings, ctx=ctx, data=data, inspect=inspect)


@pytest.mark.parametrize("accepted,learned", [(20_000, True), (43_000, False)])
def test_inspect_pinned_catalog_and_smaller_refusal_through_the_writers(reader, tmp_path, monkeypatch, accepted, learned):
    from ouroboros.llm import LLMClient

    profile = "private-pinned"
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": profile}
    catalog = {"source": "codex", "credentialProfileId": profile, "accountFingerprint": "private-identity",
               "observedAt": _ago(60), "provenance": "private-catalog",
               "models": [{"id": "sample", "maxContextWindow": 72_000, "maxOutputTokens": 12_000}]}
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(lambda *a, **kw: catalog))
    probe = ce.probe(tmp_path, provider="claudexor", model=MODEL,
                     options=ce.model_account_options(MODEL, role="main", settings=reader.settings))
    context_window.record_observation(tmp_path, probe.route_fp, accepted=accepted)
    known = reader.inspect()
    assert (known["inspection"], known["role"], known["account"]) == ("acting", "main", "pinned")
    assert known["reported_window"]["observed_at"] == catalog["observedAt"]
    assert (known["reserve_tokens"], known["start_input_tokens"], known["under_way_input_tokens"]) == (
        12_000, 60_000, 72_000 - 8192)
    plan = SimpleNamespace(provider="claudexor", model=MODEL, route_fp=probe.route_fp,
                           account_pin=profile, window_witness_bound=True)
    usage = {"_last_llm_provider_message": "maximum context length is 32768 tokens"}
    assert context_window.record_refusal(usage, plan) is learned
    reduced = reader.inspect(role="main")
    assert reduced["largest_accepted_input"]["tokens"] == accepted
    if not learned:  # A smaller statement on a gateway can size this round alone.
        assert reduced["recent_refusal"] is None
        assert reduced["limits"]["total"]["source"] == ce.SOURCE_PROVIDER_METADATA
        assert reduced["start_input_tokens"] == known["start_input_tokens"]
        return
    assert reduced["recent_refusal"]["tokens"] == 32_768
    assert reduced["recent_refusal"]["basis"] == "provider_stated"
    assert reduced["start_input_tokens"] == reduced["under_way_input_tokens"] == 20_768
    assert reduced["limits"]["total"]["source"] == "refusal"
    assert reduced["reported_window"]["tokens"] == 72_000
    assert "fit" not in reduced and "refused" in reduced["on_switch"]


def test_pin_uses_date_of_catalog_read_inside_confirmation_then_newer_probe(reader, tmp_path, monkeypatch):
    from ouroboros.llm import LLMClient

    profile = "private-pinned"
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": profile}
    catalog = dict(source="codex", credentialProfileId=profile, accountFingerprint="private-before",
                   observedAt=_ago(100), provenance="private-catalog", models=[dict(id="sample", contextWindow=72_000)])
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(lambda *a, **kw: catalog))
    route = dict(provider="claudexor", model=MODEL, options=ce.model_account_options(MODEL, credential_profile_id=profile))
    first = ce.probe(tmp_path, **route)
    context_window.record_observation(tmp_path, first.route_fp, accepted=50_000)
    catalog.update(accountFingerprint="private-after", observedAt=_ago(50), models=[dict(id="sample", contextWindow=220_000)])
    ack = ce.record_owner_ack(tmp_path, **{**route, "options": dict(route["options"], account_fingerprint="private-after")},
                              window_tokens=180_000, note="private-note")
    current = reader.inspect()
    assert current["largest_accepted_input"] is None
    assert current["reported_window"]["observed_at"] == catalog["observedAt"]
    assert current["limits"]["total"]["observed_at"] == ack["ts"]
    assert current["start_input_tokens"] == 180_000 - 65_536
    # A later sighting of the first account (with no new window) outranks the binding in the confirmation.
    # Its date still predates the save itself. Neither date can replace the window's own date.
    catalog.update(accountFingerprint="private-before", observedAt=_ago(10), models=[])
    ce.probe(tmp_path, **route, force=True)
    back = reader.inspect()
    assert back["reported_window"]["observed_at"] == first.ts
    assert back["largest_accepted_input"]["tokens"] == 50_000 and "owner_ack" not in back


def test_acting_keeps_exclusion_without_consuming_it_or_pinning_an_auto_receipt(reader):
    from ouroboros.compatible_profiles import carry_excluded_pin, settings_pin

    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-b"}
    _account(reader.data, "private-a", 240_000, age=20)
    _account(reader.data, "private-b", 90_000, age=10)
    carried = settings_pin("private-a", (MODEL, False, "private-a"), verified_retry=True, restore_none=True,
                           ignored_slot=("main", MODEL, False, "private-b"))
    carry_excluded_pin(reader.ctx, "main", (MODEL, False), carried)
    reader.ctx._unsettled_busy_entries = {"main": {"private-marker": True}}
    assert reader.inspect()["reported_window"]["tokens"] == 240_000
    assert reader.ctx._unsettled_busy_entries["main"]["private-marker"]
    assert reader.inspect(route=MODEL, role="main")["reported_window"]["tokens"] == 90_000
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {}
    reader.ctx.context_fit_plan.model_route = dict(source="codex", model="sample", credentialProfileId="private-a",
                                                  accountFingerprint="private-before")
    auto = reader.inspect()
    assert auto["account"] == "auto" and auto["reported_window"] is None
    # GET /api/route-observation has no running work behind it. It reads Main as Settings have it.
    free = route_inspection.inspect_route()["context_window"]
    assert (free["inspection"], free["role"], free["account"]) == ("configured_role", "main", "auto")
    assert [example["reported_window"]["tokens"] for example in free["examples"]] == [90_000]


def test_auto_keeps_three_separate_examples_and_never_assigns_them_to_the_next_login(reader):
    reader.settings.update(OUROBOROS_MODEL_ACCOUNTS={"main": "private-a"},
                           OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": 200_000})
    newest = _account(reader.data, "private-a", 960_000, age=10, accepted=50_000)
    _account(reader.data, "private-b", 880_000, age=80, accepted=780_000)
    _account(reader.data, "private-c", 96_000, age=150, refused=68_000)
    _account(reader.data, "private-d", 80_000, age=300)
    _account(reader.data, "private-e", 1_500_000, age=1, accepted=1_400_000, model=REMOTE)
    _account(reader.data, "private-f", 1_500_000, age=1, accepted=1_400_000, model=MODEL + "-other")
    bad = _account(reader.data, "private-g", 1_500_000, age=1, accepted=1_400_000)
    reader.data["probes"][bad]["account_fingerprint"] = "private-foreign"
    got = reader.inspect(route=MODEL)
    assert (got["inspection"], got["role"], got["account"]) == ("new_primary", "lead", "auto")
    assert "temporary" in got["assumption"] and "Next account unknown" in got["account_scope"]
    assert got["reported_window"] is got["role_window"] is got["start_input_tokens"] is None
    assert got["largest_accepted_input"] is got["recent_refusal"] is got["live_model_version"] is None
    capacity, history, refusal = got["examples"]
    assert capacity["reported_window"]["observed_at"] == reader.data["probes"][newest]["ts"]
    assert capacity["reported_window"]["tokens"] == 960_000
    assert (capacity["start_input_tokens"], capacity["under_way_input_tokens"]) == (960_000 - 65_536, 960_000 - 8192)
    assert history["largest_accepted_input"]["tokens"] == 780_000
    assert history["reported_window"]["tokens"] == 880_000
    assert refusal["reported_window"]["tokens"] == 96_000 and refusal["recent_refusal"]["tokens"] == 68_000
    assert refusal["start_input_tokens"] == refusal["under_way_input_tokens"] == 68_000 - 65_536
    assert newest not in json.dumps(got)
    assert reader.inspect(route=REMOTE)["examples"][0]["largest_accepted_input"]["tokens"] == 1_400_000
    explicit = reader.inspect(route=SPELLED)["examples"][0]
    assert explicit["recorded_under"] == MODEL and explicit["reported_window"]["tokens"] == 960_000


def test_auto_shows_a_dated_confirmation_of_a_login_whose_catalog_states_no_window(reader, tmp_path, monkeypatch):
    from ouroboros.llm import LLMClient

    binding = dict(source_id="codex", credential_profile_id="private-d", account_fingerprint="private-confirmed")
    catalog = dict(source="codex", credentialProfileId="private-d", accountFingerprint="private-confirmed",
                   observedAt=_ago(100), provenance="private-catalog", models=[])
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(lambda *a, **kw: catalog))
    ack = ce.record_owner_ack(tmp_path, provider="claudexor", model=MODEL, options=binding, window_tokens=180_000)
    reader.data.update(ce._load(tmp_path))
    _account(reader.data, "private-a", 960_000, age=10)
    _account(reader.data, "private-b", 880_000, age=80, accepted=780_000)
    _account(reader.data, "private-c", 96_000, age=150, refused=68_000)
    got = reader.inspect(route=MODEL)
    assert [example["shows"] for example in got["examples"]] == [
        ["reported_window"], ["largest_accepted_input"], ["recent_refusal"], ["owner_ack"]]
    confirmed = got["examples"][-1]
    assert (confirmed["owner_ack"]["tokens"], confirmed["owner_ack"]["observed_at"]) == (180_000, ack["ts"])
    assert confirmed["reported_window"] is None and confirmed["start_input_tokens"] == 180_000 - 65_536
    assert "Next account unknown" in got["account_scope"]
    assert got["start_input_tokens"] is None and got["limits"] == {} and "owner_ack" not in got


def test_another_spelling_of_the_route_is_dated_history_and_sets_no_limit(reader):
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-a"}
    fp = _account(reader.data, "private-a", 240_000, age=20, accepted=50_000)
    reader.data["owner_acks"] = {fp: dict(route_fp=fp, window_tokens=180_000, ts=_ago(40), note="private-note")}
    assert reader.inspect(route=MODEL, role="main")["start_input_tokens"] == 180_000 - 65_536
    got = reader.inspect(route=SPELLED, role="main")
    assert got["account"] == "pinned" and "set no limit here" in got["account_scope"]
    assert got["reported_window"] is got["largest_accepted_input"] is got["start_input_tokens"] is None
    assert got["limits"] == {} and "owner_ack" not in got
    example, = got["examples"]
    assert example["recorded_under"] == MODEL
    assert example["shows"] == ["reported_window", "largest_accepted_input", "owner_ack"]
    assert set(example) == {"recorded_under", "shows", *example["shows"]}
    assert [example[field]["tokens"] for field in example["shows"]] == [240_000, 50_000, 180_000]
    _account(reader.data, "private-a", 210_000, age=10, model=SPELLED)
    exact = reader.inspect(route=SPELLED, role="main")
    assert exact["start_input_tokens"] == 210_000 - 65_536
    assert "examples" not in exact and "owner_ack" not in exact


def test_each_effective_limit_keeps_its_date_and_basis_when_another_login_refused_last(reader):
    fp = _account(reader.data, "private-a", 240_000, age=10)
    rows = reader.data["main_windows"][fp]["observations"]
    rows.extend([dict(refused=120_000, kind="total", ts=_ago(60), sequence=1, basis="provider_stated"),
                 dict(refused=70_000, kind="input", ts=_ago(50), sequence=2, basis="anchored_estimate")])
    other = _account(reader.data, "private-b", 95_000, age=30, refused=80_000)
    reader.data["main_windows"][other]["observations"][0]["basis"] = "private-unrecognized"
    first, second = reader.inspect(route=MODEL)["examples"]
    assert first["shows"] == ["reported_window"] and first["recent_refusal"]["tokens"] == 70_000
    assert first["start_input_tokens"] == 120_000 - 65_536
    for row in rows:
        limit = first["limits"][row["kind"]]
        assert limit["source"] == "refusal" and limit["tokens"] == row["refused"]
        assert (limit["observed_at"], limit["basis"]) == (row["ts"], row["basis"])
    assert second["recent_refusal"]["basis"] == second["limits"]["total"]["basis"] == "unrecorded"


def test_wait_card_fallback_explicit_role_inheritance_and_conflicting_engine(reader):
    reader.settings.update(OUROBOROS_MODEL_ACCOUNTS={"main": "private-a", "light": "private-b"},
                           OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": 800_000})
    _account(reader.data, "private-a", 900_000, age=80)
    _account(reader.data, "private-b", 400_000, age=30)
    reader.ctx.route_choice = {"source": "fallback"}
    reader.ctx._lead_role = "fallback:1"
    reader.ctx.active_context_mode = "nano"
    reader.ctx.model_wait_context = SimpleNamespace(overrides={
        "fallback:1": {"model": MODEL, "model_account_override": "private-b"}})
    live = reader.inspect()
    assert live["role"] == "fallback:1" and live["context_mode"] == "nano"
    assert live["account"] == "pinned" and live["start_input_tokens"] == 400_000 - 8192
    main = reader.inspect(route=MODEL, role="main")
    assert main["inspection"] == "route_for_role" and main["start_input_tokens"] == 800_000 - 8192
    light = reader.inspect(route=MODEL, role="light")
    assert light["role_window"] == {"tokens": 800_000, "from_role": "main"}
    assert light["inheritance_limited_by_account"]
    assert light["limits"]["total"]["tokens"] == 400_000
    assert reader.inspect(route=REMOTE, role="main")["account"] == "incompatible"
    assert reader.inspect(route=CLAUDE, role="main")["account"] == "incompatible"
    reader.ctx.active_model_override = CLAUDE
    assert reader.inspect()["account"] == "incompatible"


def test_wait_card_account_or_auto_holds_for_another_model_of_the_same_subscription(reader):
    acting = MODEL + "-next"
    _account(reader.data, "private-a", 300_000, age=30, model=acting)
    reader.ctx.active_model = acting
    card = {"model": MODEL, "model_account_override": "private-a"}
    reader.ctx.model_wait_context = SimpleNamespace(overrides={"main": card})
    pinned = reader.inspect()
    assert pinned["account"] == "pinned" and pinned["reported_window"]["tokens"] == 300_000
    card["model_account_override"] = ""
    auto = reader.inspect()
    assert auto["account"] == "auto" and auto["reported_window"] is None
    assert auto["examples"][0]["reported_window"]["tokens"] == 300_000
    for other in (CLAUDE, REMOTE):
        for account in ("private-a", ""):
            card.update(model=other, model_account_override=account)
            assert reader.inspect()["account"] == "incompatible"


def test_held_send_takes_the_role_of_the_chooser_of_that_attempt(reader):
    from ouroboros.lead_fact import hand_over_held

    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-a"}
    _account(reader.data, "private-a", 900_000, age=80)
    _account(reader.data, "private-b", 400_000, age=30)
    role = "fallback:1"
    reader.ctx.model_wait_context = SimpleNamespace(overrides={
        role: {"model": MODEL, "model_account_override": "private-b"}})
    reader.ctx.route_choice = {"source": "owner_words"}
    hand_over_held(reader.ctx, role, (MODEL, False, "private-b"), {"source": "fallback"})
    reader.ctx._switch_role = None  # The loop took the switch. The work's policy is still the owner's words.
    assert reader.ctx.route_choice == {"source": "owner_words", "attempt_source": "fallback"}
    held = reader.inspect()
    assert (held["role"], held["account"], held["reported_window"]["tokens"]) == (role, "pinned", 400_000)
    reader.ctx.route_choice = {"source": "fallback", "attempt_source": "wait_card"}
    chosen = reader.inspect()
    assert (chosen["role"], chosen["reported_window"]["tokens"]) == ("main", 900_000)


def test_profile_change_and_expiry_are_scoped_to_the_same_engine_and_selector(reader):
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-a"}
    _account(reader.data, "private-a", 310_000, age=90_000, accepted=270_000, refused=200_000)
    _account(reader.data, "private-a", 320_000, age=120, identity="new", model=REMOTE)
    stale = reader.inspect()
    assert stale["start_input_tokens"] is None
    example, = stale["examples"]
    assert example["reported_window"]["stale"] and example["reported_window"]["age_seconds"] >= 90_000
    assert example["largest_accepted_input"]["tokens"] == 270_000 and "recent_refusal" not in example
    _account(reader.data, "private-a", 510_000, age=50, model=MODEL + "-other")
    identified = reader.inspect()
    assert identified["reported_window"]["stale"] and identified["reported_window"]["tokens"] == 310_000
    assert identified["start_input_tokens"] is None and identified["largest_accepted_input"]["tokens"] == 270_000
    _account(reader.data, "private-a", 0, age=30, identity="new", model=MODEL + "-other")
    changed = reader.inspect()
    assert changed["reported_window"] is None and changed["examples"] == []
    _account(reader.data, "private-a", 0, age=20, identity="new", accepted=111_000)
    unknown = reader.inspect()
    assert unknown["reported_window"] is unknown["start_input_tokens"] is None
    assert unknown["largest_accepted_input"]["tokens"] == 111_000


def test_pin_recovers_only_the_exact_acceptance_after_its_catalog_entry_expires(reader, tmp_path, monkeypatch):
    from ouroboros.llm import LLMClient

    profile, other = "private-a", MODEL + "-other"
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": profile}
    catalog = dict(source="codex", credentialProfileId=profile, accountFingerprint="private-login",
                   observedAt=_ago(90_000), provenance="private-catalog", models=[])
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(lambda *a, **kw: catalog))
    options = ce.model_account_options(MODEL, credential_profile_id=profile)
    probe = ce.probe(tmp_path, provider="claudexor", model=MODEL, options=options)
    assert probe.status == ce.STATUS_UNPROBEABLE and probe.route_fp in ce._load(tmp_path)["probes"]
    context_window.record_observation(tmp_path, probe.route_fp, accepted=780_000)
    catalog.update(observedAt=_ago(60), models=[dict(id="sample-other", contextWindow=990_000, maxOutputTokens=9000)])
    ack = ce.record_owner_ack(tmp_path, provider="claudexor", model=other, window_tokens=950_000,
                              options=dict(options, account_fingerprint="private-login"))
    context_window.record_observation(tmp_path, ack["route_fp"], accepted=920_000)
    context_window.record_observation(tmp_path, ack["route_fp"], refused=940_000)
    reader.data.update(ce._load(tmp_path))
    assert probe.route_fp not in reader.data["probes"]
    accepted, = reader.data["main_windows"][probe.route_fp]["observations"]
    # Newer sightings of the same profile name elsewhere cannot replace this engine's sign-in.
    for foreign in (REMOTE, CLAUDE):
        _account(reader.data, profile, 880_000, age=5, model=foreign, identity="private-elsewhere", accepted=830_000)
    _account(reader.data, "private-b", 850_000, age=1, model=other, identity="private-login")
    got = reader.inspect()
    history = got["largest_accepted_input"]
    assert (history["tokens"], history["observed_at"]) == (780_000, accepted["ts"])
    assert got["reported_window"] is got["start_input_tokens"] is got["under_way_input_tokens"] is None
    assert got["recent_refusal"] is None and got["limits"] == {} and "owner_ack" not in got
    assert got["reserve_tokens"] == 65_536 and reader.inspect(route=MODEL)["largest_accepted_input"] is None
    assert reader.inspect(route=SPELLED, role="main")["largest_accepted_input"] is None
    # Two different accounts at the latest instant, then only a stale observation.
    conflict = _account(reader.data, profile, 0, age=60, model=other, identity="private-conflict")
    reader.data["probes"][conflict]["ts"] = catalog["observedAt"]
    assert reader.inspect()["largest_accepted_input"] is None
    del reader.data["probes"][conflict]
    reader.data["owner_acks"][ack["route_fp"]]["binding_evidence"]["ts"] = _ago(90_000)
    assert reader.inspect()["largest_accepted_input"] is None


def test_acting_and_return_share_one_pass_over_subscription_records(reader, monkeypatch):
    from ouroboros import route_window

    spare = MODEL + "-spare"
    reader.ctx.primary_route = dict(model=MODEL, use_local=False, role="main")
    reader.ctx.active_model, reader.ctx._lead_role = spare, "fallback:0"
    reader.ctx.route_choice = {"source": "fallback"}
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-a"}
    for i in range(1000):
        _account(reader.data, "private-b", 80_000, age=10, model=f"{MODEL}-{i}")
    _account(reader.data, "private-c", 150_000, age=60, model=spare)
    fp = _account(reader.data, "private-a", 240_000, age=20)
    reader.data["owner_acks"] = {fp: dict(route_fp=fp, window_tokens=180_000, ts=_ago(30),
                                          binding_evidence=reader.data["probes"].pop(fp))}
    visits = []
    rows = route_window._catalog_rows

    def counted(data):
        for key, row in rows(data):
            visits.append(key)
            yield key, row

    monkeypatch.setattr(route_window, "_catalog_rows", counted)
    got = reader.inspect()
    assert got["examples"][0]["reported_window"]["tokens"] == 150_000
    assert got["retry_target"]["owner_ack"]["tokens"] == 180_000
    assert len(visits) == len(set(visits)) == 1002


def test_claude_alias_usage_sums_and_session_history_cannot_supply_model_input(reader, monkeypatch):
    _account(reader.data, "private-a", 120_000, age=20, accepted=100_000, model=CLAUDE + "-version")
    missing = _account(reader.data, "private-a", 600_000, age=10, accepted=500_000, model=CLAUDE)
    del reader.data["probes"][missing]["account_fingerprint"]
    monkeypatch.setattr(route_inspection, "_empirical_route_stats", lambda *a, **kw: {
        "accepted_calls": 2, "prompt_tokens": 600_000, "upstreams": [{"prompt_tokens": 600_000}]})
    reader.settings.update(OUROBOROS_MODEL=CLAUDE, OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": 240_000})
    got = reader.inspect(route=CLAUDE)
    assert got["role_window"] == {"tokens": 240_000, "from_role": "main"}
    assert got["reported_window"] is got["largest_accepted_input"] is got["live_model_version"] is None
    assert got["examples"] == [] and got["start_input_tokens"] == 240_000 - 65_536
    actor = {"configured": {"route": {"kind": "session", "target_id": "codex=sample"}},
             "measurements": {"prompt_tokens": 999_999}, "start": {}}
    monkeypatch.setattr("ouroboros.subagent_inspection.inspect_subagent", lambda *a, **kw: actor)
    session = reader.inspect(subagent_id="helper")
    assert session["inspection"] == "agent_session" and "reserve_tokens" not in session
    actor["configured"]["route"] = {"kind": "api_model", "target_id": CLAUDE + "-version",
                                     "credential_profile_id": "private-a"}
    api = reader.inspect(subagent_id="helper")
    assert api["inspection"] == "subagent_model" and api["largest_accepted_input"]["tokens"] == 100_000


def test_claude_reply_sizes_only_its_own_anonymous_example(reader, tmp_path, monkeypatch):
    from ouroboros.llm import LLMClient

    reader.settings.update(OUROBOROS_MODEL=CLAUDE, OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": 820_000})
    stamp = _ago(7200)
    catalog = dict(source="claude", credentialProfileId="private-login", provenance="private-catalog",
                   observedAt=_ago(10), models=[dict(id="alias", contextWindow=200_000, maxOutputTokens=12_000,
                   limitsObservation=dict(model="private-resolved-model", observedAt=stamp))])
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(lambda *a, **kw: catalog))
    reply = ce.probe(tmp_path, provider="claudexor", model=CLAUDE, options=ce.model_account_options(CLAUDE))
    assert reply.ts == stamp and not reply.account_fingerprint
    # Even if this key holds old statistics it cannot witness an account.
    context_window.record_observation(tmp_path, reply.route_fp, accepted=530_000)
    context_window.record_observation(tmp_path, reply.route_fp, refused=50_000)
    got = reader.inspect(route=CLAUDE)
    assert got["role_window"] == {"tokens": 820_000, "from_role": "main"}
    assert got["account"] == "auto" and got["reported_window"] is got["largest_accepted_input"] is None
    example, = got["examples"]
    assert example["shows"] == ["reported_window"]
    assert example["reported_window"]["from_reply"] and example["reported_window"]["observed_at"] == stamp
    assert example["limits"]["total"]["tokens"] == 200_000
    assert example["start_input_tokens"] == 200_000 - 12_000
    assert reader.inspect(route=CLAUDE + "-other")["examples"] == []
    assert reader.inspect(route=CLAUDE.replace("::", "@away::"))["examples"] == []
    renamed, = reader.inspect(route=CLAUDE.replace("::", "@default::"))["examples"]
    assert renamed["recorded_under"] == CLAUDE and set(renamed) == {"recorded_under", "shows", "reported_window"}
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-other"}
    assert reader.inspect(route=CLAUDE, role="main")["examples"] == []
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-login"}
    pinned = reader.inspect(route=CLAUDE, role="main")
    assert pinned["reported_window"] is None and pinned["examples"][0]["reported_window"]["tokens"] == 200_000
    assert reply.route_fp not in json.dumps(pinned)
    assert pinned["examples"][0]["reserve_tokens"] == 12_000
    reader.data.update(ce._load(tmp_path))
    row = reader.data["probes"][reply.route_fp]
    row["response_limit"]["stale"] = True
    historical, = reader.inspect(route=CLAUDE, role="main")["examples"]
    assert not historical["reported_window"]["stale"] and historical["reserve_tokens"] == 65_536
    row["response_limit"].pop("stale")
    row["ts"] = row["response_limit"]["observed_at"] = _ago(90_000)
    expired, = reader.inspect(route=CLAUDE, role="main")["examples"]
    assert expired["reported_window"]["stale"] and expired["reserve_tokens"] == 65_536


def _ollama(reader, monkeypatch, tmp_path, *, windows, maximum, shown=30, port=11434):
    """Main and Light share one fictional Ollama server. Its saved manifest states ``maximum``."""
    from ouroboros import llm_ollama_policy as ollama, llm_routing

    model = "openai-compatible::sample"
    reader.settings.update(OUROBOROS_MODEL=model, OUROBOROS_MODEL_LIGHT=model, USE_LOCAL_LIGHT=False,
                           OPENAI_COMPATIBLE_BASE_URL=f"http://localhost:{port}/v1",
                           OUROBOROS_MODEL_CONTEXT_WINDOWS=windows)
    monkeypatch.setattr(llm_routing, "runtime_setting", reader.settings.get)
    reader.ctx.active_model = model
    target, stamp = llm_routing.resolve_target(model), _ago(shown)
    key = ollama.native_target_key(target)
    assert key != "ollama:" and ce._store_evidence(tmp_path, "native_protocols", key,
                                                   dict(protocol="ollama", maximum=maximum, shown_at=stamp))
    return target, key.removeprefix("ollama:"), stamp


@pytest.mark.parametrize("maximum,shown,confirmed,limit,source,basis,own_limit", [
    (65_536, 30, 100_000, 65_536, ce.SOURCE_SERVER_METADATA, "model_maximum", 65_536),
    (262_144, 30, 300_000, 200_000, ce.SOURCE_USER_SETTING, "requested_load", 150_000),
    (65_536, 90_000, 100_000, 100_000, ce.SOURCE_OWNER_ACK, None, 150_000)])
def test_ollama_limit_names_what_cut_the_confirmed_number_and_keeps_it_raw(
        reader, tmp_path, monkeypatch, maximum, shown, confirmed, limit, source, basis, own_limit):
    from ouroboros import llm_ollama_policy as ollama

    target, _, stamp = _ollama(reader, monkeypatch, tmp_path, windows={"light": 200_000}, maximum=maximum, shown=shown)
    model = reader.ctx.active_model
    assert ollama.record_window(target, 32_768, requested=32_768, root=tmp_path)  # an old load of another size
    ack = ce.record_owner_ack(tmp_path, provider="openai-compatible", model=model, window_tokens=confirmed,
                              base_url=target["capability_route"]["base_url"], headers=target.get("default_headers"))
    got = reader.inspect(route=model, role="main")
    total, load = got["limits"]["total"], got["native_load"]
    date = {ce.SOURCE_SERVER_METADATA: stamp, ce.SOURCE_USER_SETTING: None, ce.SOURCE_OWNER_ACK: ack["ts"]}[source]
    assert (total["tokens"], total["source"], total.get("basis"), total["observed_at"]) == (limit, source, basis, date)
    assert (got["start_input_tokens"], got["under_way_input_tokens"]) == (limit - 65_536, limit - 8192)
    assert (got["owner_ack"]["tokens"], got["owner_ack"]["observed_at"]) == (confirmed, ack["ts"])
    assert (load["requested_tokens"], load["requested_by"]) == (200_000, "settings") and load["condition"]
    assert (load["model_maximum"]["tokens"], load["model_maximum"]["observed_at"]) == (maximum, stamp)
    assert load["model_maximum"]["stale"] is (shown == 90_000)
    assert got["reported_window"] is got["role_window"] is None
    reader.settings["OUROBOROS_MODEL_CONTEXT_WINDOWS"] = {"main": 150_000, "light": 200_000}
    own = reader.inspect(route=model, role="main")
    assert own["role_window"] == {"tokens": 150_000, "from_role": "main"}
    assert own["owner_ack"]["tokens"] == confirmed and own["limits"]["total"]["tokens"] == own_limit


def test_acting_ollama_work_keeps_its_load_until_its_role_or_server_changes(reader, tmp_path, monkeypatch):
    from ouroboros import llm_ollama_policy as ollama

    windows = {"main": 110_000, "light": 120_000}
    target, scope, _ = _ollama(reader, monkeypatch, tmp_path, windows=windows, maximum=131_072)
    model, fp = ollama._window_route(target)
    planned = ce.with_role_window(ollama.planned_window(80_000, 80_000, fp, model, "openai-compatible"), 60_000)
    record = context_window.resolve_window(planned, 65_536, root=tmp_path, observation_fp=scope, publish=False, load=80_000)
    plan = SimpleNamespace(model=model, model_role="main", window_record=record, requested_load_window=record.load)
    kept = context_window.native_load_window_binding(plan)
    assert kept == {"scope": scope, "role": "main", "load": 80_000, "cap": 60_000}

    def sizes(**selector):
        got = reader.inspect(**selector)
        load = got["native_load"]
        return got, (load["requested_tokens"], load["requested_by"], got["limits"]["total"]["tokens"])

    reader.ctx.context_fit_plan = plan
    acting, sized = sizes()
    assert (acting["inspection"], acting["role"], sized) == ("acting", "main", (80_000, "this_work", 60_000))
    assert acting["native_load"]["kept_role_window_tokens"] == 60_000 and acting["role_window"]["tokens"] == 110_000
    assert (acting["start_input_tokens"], acting["under_way_input_tokens"]) == (0, 60_000 - 8192)
    assert sizes(route=model, role="main")[1] == (120_000, "settings", 110_000)
    reader.ctx.active_role_override = "light"  # A pending role takes what Settings say now.
    assert sizes()[1] == (120_000, "settings", 120_000)
    reader.ctx.active_role_override = None
    # A cold continuation carries the same binding before its first plan.
    reader.ctx.context_fit_plan = SimpleNamespace(model_role="main")
    reader.ctx._restored_native_load_window = kept
    assert sizes()[1] == (80_000, "this_work", 60_000)
    # The server then loads less than this work asked for. Another request learns nothing from it.
    assert ollama.record_window(target, 50_000, requested=80_000, root=tmp_path)
    reader.ctx.context_fit_plan = plan
    loaded, sized = sizes()
    assert sized == (80_000, "this_work", 50_000) and loaded["reported_window"]["tokens"] == 50_000
    assert loaded["limits"]["total"]["source"] == ce.SOURCE_SERVER_METADATA and "condition" not in loaded["native_load"]
    other, sized = sizes(route=model, role="main")
    assert other["reported_window"] is None and sized == (120_000, "settings", 110_000)
    _ollama(reader, monkeypatch, tmp_path, windows=windows, maximum=131_072, port=11435)
    assert sizes()[1] == (120_000, "settings", 110_000)


def test_ollama_old_load_and_its_outcomes_do_not_size_a_different_request(reader, tmp_path, monkeypatch):
    from ouroboros import llm_ollama_policy as ollama, llm_routing

    model = "openai-compatible::sample"
    reader.settings.update(OUROBOROS_MODEL=model, OPENAI_COMPATIBLE_BASE_URL="http://localhost:11434/v1",
                           OUROBOROS_MODEL_CONTEXT_WINDOWS={"main": 80_000})
    monkeypatch.setattr(llm_routing, "runtime_setting", reader.settings.get)
    target = llm_routing.resolve_target(model)
    key = ollama.native_target_key(target)
    scope = key.removeprefix("ollama:")
    assert scope and ce._store_evidence(tmp_path, "native_protocols", key,
                                         dict(protocol="ollama", maximum=128_000, shown_at=_ago(30)))
    order = ollama.record_window(target, 80_000, requested=80_000, root=tmp_path)
    assert order
    context_window.record_observation(tmp_path, scope, accepted=60_000, read_sequence=order)
    context_window.record_observation(tmp_path, scope, refused=75_000, basis="provider_stated", read_sequence=order)
    old = reader.inspect(route=model, role="main")
    assert old["reported_window"]["tokens"] == 80_000 and old["recent_refusal"]["tokens"] == 75_000
    assert old["largest_accepted_input"]["tokens"] == 60_000
    for requested, expected, source in ((120_000, 120_000, ce.SOURCE_USER_SETTING),
                                        (150_000, 128_000, ce.SOURCE_SERVER_METADATA)):
        reader.settings["OUROBOROS_MODEL_CONTEXT_WINDOWS"] = {"main": requested}
        new = reader.inspect(route=model, role="main")
        assert new["reported_window"] is new["recent_refusal"] is new["largest_accepted_input"] is None
        assert new["limits"]["total"]["source"] == source
        assert new["start_input_tokens"] == expected - 65_536


def test_local_and_api_input_only_without_live_discovery(reader, monkeypatch):
    from ouroboros.llm_routing import resolve_target

    local = reader.inspect(route="local::sample")
    assert local["reported_window"] is None and local["reserve_tokens"] == 2048
    model = "openai::sample"
    monkeypatch.setenv("OPENAI_API_KEY", "private-key")
    target = resolve_target(model)
    scope = context_window.bound_target_scope(target, model)
    assert scope
    fp = ce.route_fingerprint(provider="openai", model=model, base_url=target["capability_route"]["base_url"])
    reader.data["probes"] = {fp: ce.CapabilityEvidence(95_000, ce.STATUS_CONFIRMED, ce.SOURCE_PROVIDER_METADATA,
        fp, model, "openai", ts=_ago(25), window_kind="input").to_json()}
    reader.data["main_windows"] = {scope: {"observations": [
        dict(refused=75_000, kind="input", ts=_ago(90), sequence=1),
        dict(accepted=90_000, kind="input", ts=_ago(35), sequence=2)]}}
    got = reader.inspect(route=model)
    assert got["start_input_tokens"] == got["under_way_input_tokens"] == 95_000
    assert got["reported_window"]["kind"] == "input" and got["recent_refusal"] is None
    assert got["largest_accepted_input"]["tokens"] == 90_000 and got["under_way_charge_tokens"] == 0
    monkeypatch.setenv("OPENAI_API_KEY", "private-replacement")
    assert reader.inspect(route=model)["largest_accepted_input"] is None


@pytest.mark.parametrize("model", ["google/fictional", "openrouter::z-ai/fictional"])
def test_recorded_openrouter_catalog_sizes_both_spellings_with_its_own_date(reader, tmp_path, monkeypatch, model):
    from ouroboros import openrouter_attribution
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import resolve_target

    monkeypatch.setenv("OPENROUTER_API_KEY", "private-key")
    for name in ("_fetch_openrouter_capabilities", "_adopt_recorded_catalog"):
        monkeypatch.setattr(LLMClient, name, classmethod(lambda cls: pytest.fail("Inspection fetched or adopted a catalog")))
    path, native = tmp_path / "state" / "openrouter_models.json", model.removeprefix("openrouter::")

    def record(tokens, age):
        ce.atomic_write_json(path, {"observed_at": _ago(age), "models": {native: {"context_length": tokens}}})
        return json.loads(path.read_text())["observed_at"]

    assert reader.inspect(route=model)["reported_window"] is None
    stamp = record(200_000, 3600)
    original = path.read_bytes()
    got = reader.inspect(route=model)
    window = got["reported_window"]
    assert (window["tokens"], window["observed_at"], window["from_catalog"], window["stale"]) == (200_000, stamp, True, False)
    assert got["limits"]["total"]["observed_at"] == stamp and got["start_input_tokens"] == 200_000 - 65_536
    # A fresh read saved for this exact name stands, as in a plan. Past a day the newer catalog replaces it.
    base = resolve_target(model)["capability_route"]["base_url"]
    fp = ce.route_fingerprint(provider="openrouter", model=model, base_url=base)
    row = ce.CapabilityEvidence(150_000, ce.STATUS_CONFIRMED, ce.SOURCE_PROVIDER_METADATA, fp, model, "openrouter",
                                ts=_ago(7200)).to_json()
    reader.data["probes"] = {fp: row}
    saved = reader.inspect(route=model)
    assert saved["reported_window"]["tokens"] == 150_000 and "from_catalog" not in saved["reported_window"]
    row["ts"] = _ago(90_000)
    assert reader.inspect(route=model)["reported_window"]["tokens"] == 200_000
    assert path.read_bytes() == original
    record(300_000, 100_000)  # Older than the saved read, which keeps its own date.
    assert reader.inspect(route=model)["reported_window"]["tokens"] == 150_000
    reader.data["probes"] = {}
    old = reader.inspect(route=model)
    assert old["reported_window"]["stale"] and old["reported_window"]["tokens"] == 300_000
    assert old["limits"] == {} and old["start_input_tokens"] is None
    # A private gateway serves its own sizes.
    monkeypatch.setattr(openrouter_attribution, "is_public_openrouter_api", lambda url: False)
    assert reader.inspect(route=model)["reported_window"] is None


def test_literal_local_suffix_never_joins_two_engines(reader):
    owned, remote = MODEL + " (local)", REMOTE + " (local)"
    _account(reader.data, "private-a", 240_000, age=60, model=owned)
    _account(reader.data, "private-a", 90_000, age=20, model=remote, identity="private-elsewhere", accepted=70_000)
    for model, tokens in ((owned, 240_000), (remote, 90_000)):
        example, = reader.inspect(route=model)["examples"]
        assert example["reported_window"]["tokens"] == tokens and "recorded_under" not in example
        reader.settings.update(OUROBOROS_MODEL=model, OUROBOROS_MODEL_ACCOUNTS={"main": "private-a"})
        pinned = reader.inspect(route=model, role="main")
        assert pinned["account"] == "pinned" and pinned["reported_window"]["tokens"] == tokens


def test_example_keeps_the_refusal_behind_its_charge_and_tells_how_many_logins_it_stands_for(reader):
    fp = _account(reader.data, "private-a", 400_000, age=10)
    reader.data["owner_acks"] = {fp: dict(route_fp=fp, window_tokens=100_000, ts=_ago(40), note="private-note")}
    charged = dict(refused=120_000, kind="total", ts=_ago(60), sequence=1, basis="provider_stated")
    reader.data["main_windows"][fp]["observations"] = [charged, dict(
        refused=90_000, kind="input", ts=_ago(50), sequence=2, basis="provider_stated")]
    _account(reader.data, "private-b", 95_000, age=30, refused=80_000)
    _account(reader.data, "private-c", 70_000, age=300)
    got = reader.inspect(route=MODEL)
    first, second = got["examples"]
    assert first["shows"] == ["reported_window", "owner_ack"] and second["shows"] == ["recent_refusal"]
    assert first["limits"]["total"]["source"] == ce.SOURCE_OWNER_ACK and first["limits"]["total"]["tokens"] == 100_000
    # The numeric limit is the owner's. The older total refusal alone explains the whole reply in the charge.
    assert (first["recent_refusal"]["tokens"], first["recent_refusal"]["observed_at"]) == (120_000, charged["ts"])
    assert first["limits"]["input"]["tokens"] == 90_000
    selection = got["examples_selection"]
    assert (selection["sign_ins_with_evidence"], selection["shown"]) == (3, 2) and "newest" in selection["chosen_by"]
    del reader.data["main_windows"][fp]["observations"][0]
    uncharged = reader.inspect(route=MODEL)["examples"][0]
    assert uncharged["recent_refusal"]["tokens"] == 90_000
    assert uncharged["under_way_input_tokens"] >= first["under_way_input_tokens"]


def test_fallback_shows_where_return_goes_beside_the_acting_route(reader):
    from ouroboros.owner_model import primary_action

    spare = MODEL + "-spare"
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-a"}
    _account(reader.data, "private-a", 900_000, age=80)
    _account(reader.data, "private-b", 400_000, age=30)
    _account(reader.data, "private-s", 95_000, age=20, model=spare)
    assert "retry_target" not in reader.inspect()  # a work with no primary has nowhere to return
    reader.ctx.primary_route = {"model": MODEL, "use_local": False, "role": "main"}
    assert "retry_target" not in reader.inspect()  # and one on its primary needs no Return
    reader.ctx.active_model, reader.ctx.active_context_mode = spare, "low"
    reader.ctx.route_choice, reader.ctx._lead_role = {"source": "fallback"}, "fallback:0"
    before = json.dumps(vars(reader.ctx), default=str)
    acting = reader.inspect()
    assert (acting["inspection"], acting["role"]) == ("acting", "fallback:0")
    assert acting["examples"][0]["reported_window"]["tokens"] == 95_000
    back = acting["retry_target"]
    assert (back["model"], back["use_local"], back["role"], back["account"]) == (MODEL, False, "main", "pinned")
    assert back["reported_window"]["tokens"] == 900_000
    reader.ctx.model_wait_context = SimpleNamespace(overrides={"main": {"model": MODEL, "model_account_override": "private-b"}})
    chosen = reader.inspect()["retry_target"]
    assert (chosen["account"], chosen["reported_window"]["tokens"]) == ("pinned", 400_000)
    assert reader.inspect(role="main")["reported_window"]["tokens"] == 900_000  # Settings, as before
    assert "retry_target" not in reader.inspect(role="main") and "retry_target" not in reader.inspect(route=MODEL)
    del reader.ctx.model_wait_context
    assert json.dumps(vars(reader.ctx), default=str) == before
    # After a real Return the acting inspection gives the numbers that were announced.
    reader.ctx.model_wait_context = SimpleNamespace(overrides={"main": {"model": MODEL, "model_account_override": "private-b"}})
    reader.ctx.task_metadata = {"delegation_role": "subagent"}
    primary_action(reader.ctx, "return")
    after = reader.inspect()
    assert after["role"] == "main" and "retry_target" not in after
    assert {key: after[key] for key in chosen if key in after} == {key: chosen[key] for key in chosen if key in after}


def test_return_target_reads_the_role_the_work_follows_now(reader, monkeypatch):
    from ouroboros import route_choice
    from ouroboros.compatible_profiles import carry_excluded_pin, settings_pin
    from ouroboros.route_choice import live_route_scope

    saved = MODEL + "-saved"
    _account(reader.data, "private-a", 900_000, age=80)
    _account(reader.data, "private-n", 300_000, age=20, model=saved)
    ctx = reader.ctx
    ctx.primary_route, ctx.route_choice = {"model": MODEL, "use_local": False, "role": "main"}, {"source": "fallback"}
    ctx.active_model, ctx._lead_role, ctx.task_metadata = MODEL + "-spare", "fallback:0", {}
    assert reader.inspect()["retry_target"]["model"] == MODEL
    reader.settings["OUROBOROS_MODEL"] = saved  # Main is saved anew while the work is on its fallback.
    back = reader.inspect()["retry_target"]
    assert (back["model"], back["role"]) == (saved, "main") and "300000" in json.dumps(back) and "900000" not in json.dumps(back)
    assert ctx.primary_route["model"] == MODEL  # asking moved nothing
    ctx.model_wait_context = SimpleNamespace(overrides={"main": {"model": MODEL}})
    assert reader.inspect()["retry_target"]["model"] == MODEL  # the wait card's choice comes first
    del ctx.model_wait_context
    ctx.task_model_override = MODEL  # A work with a model of its own does not follow Main.
    assert reader.inspect()["retry_target"]["model"] == MODEL
    del ctx.task_model_override
    # A saved switch that this work could not apply stays out of Return too.
    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-n"}
    carry_excluded_pin(ctx, "main", (MODEL, False), settings_pin(
        "private-a", (MODEL, False, "private-a"), verified_retry=True, ignored_slot=("main", saved, False, "private-n")))
    before = json.dumps(vars(ctx), default=str)
    kept = reader.inspect()["retry_target"]
    assert (kept["model"], kept["reported_window"]["tokens"]) == (MODEL, 900_000)
    assert json.dumps(vars(ctx), default=str) == before
    del ctx._carried_excluded_pins
    # The loop's own next step binds the same primary.
    with live_route_scope(read_only_settings=reader.settings):
        monkeypatch.setattr(route_choice, "live_route_scope", contextlib.nullcontext)
        route_choice.round_route(ctx, None, (ctx.active_model, False))
    assert (ctx.primary_route["model"], ctx.primary_route["use_local"]) == (back["model"], back["use_local"])


def test_return_target_resumes_the_held_ollama_load_and_releases_nothing(reader, tmp_path, monkeypatch):
    from ouroboros import llm_ollama_policy as ollama

    target, scope, _ = _ollama(reader, monkeypatch, tmp_path, windows={"main": 110_000}, maximum=131_072)
    model, fp = ollama._window_route(target)
    planned = ce.with_role_window(ollama.planned_window(80_000, 80_000, fp, model, "openai-compatible"), 60_000)
    record = context_window.resolve_window(planned, 65_536, root=tmp_path, observation_fp=scope, publish=False, load=80_000)
    held = ((model, False), SimpleNamespace(model=model, model_role="main", window_record=record, core_sha256="core",
                                            requested_load_window=record.load, initial_mode="max"))
    ctx = reader.ctx
    ctx.primary_route, ctx._primary_view = {"model": model, "use_local": False, "role": "main"}, held
    ctx.active_model, ctx.active_context_mode = "local-spare", "low"
    ctx.active_use_local, ctx.route_choice, ctx._lead_role = True, {"source": "fallback"}, "fallback:0"
    ctx.context_fit_plan = SimpleNamespace(model="local-spare", model_role="fallback:0", core_sha256="core")
    acting = reader.inspect()
    back = acting["retry_target"]
    assert (acting["context_mode"], back["context_mode"], back["role"]) == ("low", "max", "main")
    assert (back["native_load"]["requested_tokens"], back["native_load"]["requested_by"]) == (80_000, "this_work")
    assert back["limits"]["total"]["tokens"] == 60_000 and ctx._primary_view is held
    settings = reader.inspect(route=model, role="main")
    assert (settings["native_load"]["requested_tokens"], settings["native_load"]["requested_by"]) == (110_000, "settings")
    ctx.context_fit_plan.core_sha256 = "another"  # The loop would drop this view. Asking about it does not.
    moved = reader.inspect()["retry_target"]
    assert (moved["context_mode"], moved["native_load"]["requested_by"]) == ("low", "settings")
    assert ctx._primary_view is held


def test_output_maximum_confirmed_for_another_login_names_nobody_and_joins_no_calculation(reader, tmp_path, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.response_limits import record_response_ack

    reader.settings["OUROBOROS_MODEL_ACCOUNTS"] = {"main": "private-a"}
    _account(reader.data, "private-a", 300_000, age=60, identity="private-before")
    before = reader.inspect(role="main")
    ce.atomic_write_json(ce._store_path(tmp_path), reader.data)
    catalog = dict(source="codex", credentialProfileId="private-a", accountFingerprint="private-after", observedAt=_ago(5),
                   provenance="private-catalog", models=[dict(id="sample", contextWindow=90_000, maxOutputTokens=9_000)])
    monkeypatch.setattr(LLMClient, "claudexor_model_catalog", staticmethod(lambda *a, **kw: catalog))
    record_response_ack(tmp_path, provider="claudexor", model=MODEL, max_output_tokens=9_000, options=dict(
        source_id="codex", credential_profile_id="private-a", account_fingerprint="private-after"))
    saved = ce._load(tmp_path)
    # The confirmation keeps a digest of its login, never the login, so no reader can tell whose newer read it was.
    assert "private-after" not in json.dumps(saved)
    reader.data.clear()
    reader.data.update(saved)
    after = reader.inspect(role="main")
    assert after["reserve_tokens"] == before["reserve_tokens"] == 65_536
    assert after["reported_window"]["tokens"] == 300_000
