"""One rule places an agent row in every role it serves (``remote_placement.onto_engine``), over a ready pair of
different engines: This Mac's and a server ``vps``, each with its own catalog and accounts. On This Mac codex offers
Standard and Fast and the account ``mac-pin``; on ``vps`` codex offers Standard only, and a same-named ``mac-pin``
there would be another account. Synthetic offline fixtures only: no engine, SSH, process or account is reached."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import remote_placement as placement
from ouroboros.route_choice import processing_carrier
from ouroboros.route_spec import RouteSpec
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture

REMOTE = "claudexor@vps::codex=gpt-6"
SESSION = {"kind": "agent_session", "target_id": "codex=gpt-6", "credential_profile_id": "mac-pin"}
SUBSCRIPTION = {"kind": "api_model", "target_id": "claudexor::codex=gpt-6", "credential_profile_id": "mac-pin"}
OPENROUTER = {"kind": "api_model", "target_id": "anthropic/claude-opus-5.5"}
OPENROUTER_NAMED = {"kind": "api_model", "target_id": "openrouter::anthropic/claude-opus-5.5"}
CATALOGS = {"": {"sources": [{"id": "codex", "processingPreferences": ["standard", "fast"]}]},
            "vps": {"sources": [{"id": "codex", "processingPreferences": ["standard"]}]}}


def _row(row_id, route, **extra):
    row = {"subagent_id": row_id, "recommended_use": f"{row_id} work", "route": dict(route), **extra}
    if route["kind"] == "agent_session":
        row.setdefault("access", "full")
    return row


def _settings(*rows, computers=None, default=""):
    return {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": list(rows)}),
            placement.COMPUTERS_KEY: json.dumps(computers or {}), placement.NEW_SESSIONS_KEY: default}


def _reads(monkeypatch, settings):
    """The placement levels a start reads now (``_read`` of the live document), from ``settings``."""
    monkeypatch.setattr(placement, "_read", lambda _settings, key: settings.get(key))


def _trust(monkeypatch, settings, name="vps"):
    """A real connection and trust pair in an in-memory settings view."""
    ref = {"kind": "remote", "connection": name, "ssh_host": "unit.example", "engine_home": "/home/test/engine",
           "store": "11111111-2222-4333-8444-555555555555", "principal": "uid:1001"}
    settings["OUROBOROS_ENGINE_CONNECTIONS"] = [
        {"name": name, "trusted": True, "ssh_host": ref["ssh_host"], "engine_home": ref["engine_home"]}]
    settings["OUROBOROS_ENGINE_TRUST"] = {name: {"store": ref["store"], "principal": ref["principal"]}}
    monkeypatch.setattr("ouroboros.route_choice.route_settings_view", lambda: (settings, {}))
    return ref


# --- the rule ------------------------------------------------------------------------------------------------------

def test_one_rule_places_a_route_and_the_pin_rides_only_on_this_mac():
    assert placement.onto_engine(SESSION, "vps") == {**SESSION, "engine": "vps", "credential_profile_id": ""}
    assert placement.onto_engine({**SESSION, "engine": "vps", "workspace": "/srv/p"}, "") == SESSION
    assert placement.onto_engine(SUBSCRIPTION, "vps") == {**SUBSCRIPTION, "target_id": REMOTE, "credential_profile_id": ""}
    assert placement.onto_engine(SUBSCRIPTION, "") == SUBSCRIPTION
    # A model paid by key stays direct; a route naming its engine and the local model keep where they run.
    for kept in (OPENROUTER, OPENROUTER_NAMED, {"kind": "api_model", "target_id": "claudexor@lab::codex=gpt-6"},
                 {"kind": "api_model", "target_id": "qwen-3 (local)"}):
        assert placement.onto_engine(kept, "vps") is None


@pytest.mark.parametrize("route", [SESSION, SUBSCRIPTION])
def test_comparison_uses_effective_ordinary_placement_on_a_default_only_save(route):
    from ouroboros.configured_subagents import (
        SUBAGENTS_SETTING, parse_configured_subagents, roster_engine_keys, roster_save_error, validate_unique_engines,
    )
    from ouroboros.gateway.owner_settings import settings_roster_error

    settings = _settings(_row("follows", route), _row("at-home", route),
                         computers={"at-home": "local"}, default="vps")
    raw = settings[SUBAGENTS_SETTING]
    config = parse_configured_subagents(raw)
    helper_keys = roster_engine_keys(config, settings)
    review_keys = roster_engine_keys(config, settings, review=True)
    assert helper_keys[0] != helper_keys[1]
    assert review_keys[0] == review_keys[1]  # both seats stay home
    validate_unique_engines(config, settings)
    default_only = {placement.NEW_SESSIONS_KEY: "local"}
    assert "runs the same engine" in roster_save_error(raw, settings, default_only)
    assert "runs the same engine" in settings_roster_error(raw, settings, default_only)
    assert settings_roster_error(raw, settings, {placement.NEW_SESSIONS_KEY: "vps"}) == ""


@pytest.mark.parametrize("route", [SESSION, SUBSCRIPTION])
def test_comparison_folds_two_mac_pins_when_both_ask_remote_auto(route):
    from ouroboros.configured_subagents import (
        SUBAGENTS_SETTING, parse_configured_subagents, roster_engine_keys, validate_unique_engines,
    )

    rows = (_row("first", route), _row("second", {**route, "credential_profile_id": "mac-other"}))
    settings = _settings(*rows, computers={"first": "vps", "second": "vps"})
    config = parse_configured_subagents(settings[SUBAGENTS_SETTING])
    for review in (False, True):
        keys = roster_engine_keys(config, settings, review=review)
        assert keys[0] == keys[1] and "/on:vps" in keys[0][1]
        assert "@mac" not in keys[0][1]
    with pytest.raises(ValueError, match="runs the same engine"):
        validate_unique_engines(config, settings)

    local_settings = _settings(*rows, computers={"first": "local", "second": "local"}, default="vps")
    validate_unique_engines(config, local_settings)  # the same pins do ride at home


def test_comparison_leaves_keyed_api_rows_alone_and_keeps_a_bound_legacy_pin():
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, parse_configured_subagents, roster_engine_keys

    settings = _settings(_row("api", OPENROUTER_NAMED), _row("legacy", {**SESSION, "engine": "vps"}),
                         _row("normal", SESSION), computers={"api": "vps", "normal": "vps"}, default="vps")
    config = parse_configured_subagents(settings[SUBAGENTS_SETTING])
    keys = roster_engine_keys(config, settings, review=True)
    assert keys[0] == ("api_model", OPENROUTER_NAMED["target_id"])
    assert keys[1][1].endswith("/on:vps/@mac-pin")
    assert keys[2][1].endswith("/on:vps")


# --- an ordinary start: request -> agent -> Settings --------------------------------------------------------------

def _start(monkeypatch, row, *, computers=None, default="", computer=None):
    """A fresh start as ``schedule_subagent`` makes it: the real snapshot (the roster overlay already names the
    agent's computer in it), then its placement."""
    from ouroboros.subagent_runtime import select_subagent_snapshot

    settings = _settings(row, computers=computers, default=default)
    if row.get("processing_preference") == "fast":
        _trust(monkeypatch, settings)
        placement.bind_agent_fast(settings, row["subagent_id"], {})
    _reads(monkeypatch, settings)
    snapshot = select_subagent_snapshot(settings, subagent_id=row["subagent_id"])[0]
    return snapshot, placement.place_delegated(SimpleNamespace(project_id="p"), snapshot, computer=computer)


def test_a_session_on_its_agents_computer_asks_that_computers_auto_account(monkeypatch):
    """Regression: the overlay put ``engine: vps`` in the snapshot already, and the pin of This Mac used to ride along."""
    frozen, placed = _start(monkeypatch, _row("builder", SESSION), computers={"builder": "vps"})
    assert frozen["route"]["engine"] == "vps" and frozen["route"]["credential_profile_id"] == "mac-pin"
    assert placed["route"]["engine"] == "vps" and placed["route"]["credential_profile_id"] == ""
    assert placed["placement"] == {"by": "agent", "engine": "vps", "row_account": "mac-pin"}
    _snapshot, home = _start(monkeypatch, _row("builder", SESSION), computers={"builder": "vps"}, computer="local")
    assert "engine" not in home["route"] and home["route"]["credential_profile_id"] == "mac-pin"  # a request wins
    _snapshot, default = _start(monkeypatch, _row("builder", SESSION), default="vps")
    assert default["route"]["engine"] == "vps" and default["route"]["credential_profile_id"] == ""
    assert default["placement"]["by"] == "settings"


def test_a_subscription_model_moves_with_its_agent_and_a_key_stays_direct(monkeypatch):
    _snapshot, moved = _start(monkeypatch, _row("api", SUBSCRIPTION), computers={"api": "vps"})
    assert moved["route"]["target_id"] == REMOTE and moved["route"]["credential_profile_id"] == ""
    for route in (OPENROUTER, OPENROUTER_NAMED):  # paid by key: Ouroboros calls it from this Mac, at every level
        for levels in ({"computers": {"keyed": "vps"}}, {"default": "vps"}, {"computer": "vps"}):
            frozen, placed = _start(monkeypatch, _row("keyed", route), **levels)
            assert placed == frozen and placed["route"]["target_id"] == route["target_id"]


@pytest.mark.parametrize("route", [SESSION, SUBSCRIPTION])
@pytest.mark.parametrize("computer,default,requested,expected", [
    ("", "", None, "fast"),
    ("", "vps", None, ""),
    ("vps", "", None, "fast"),
    ("vps", "", "local", ""),
    ("local", "vps", None, "fast"),
    ("local", "", "vps", ""),
])
def test_the_rows_own_fast_stays_on_its_engine_after_placement(monkeypatch, route, computer, default, requested, expected):
    from ouroboros.subagent_runtime import run_processing
    from ouroboros.supervisor_route import actor_processing, with_work_tier

    row = _row("builder", route, processing_preference="fast")
    computers = {"builder": computer} if computer else {}
    settings = _settings(row, computers=computers, default=default)
    _, placed = _start(monkeypatch, row, computers=computers, default=default, computer=requested)
    selected = with_work_tier(SimpleNamespace(), placed, settings)
    assert selected["processing_preference"] == "fast"
    assert run_processing(selected) == expected
    # A different profile or model on the original engine is still the same subscription.
    home = REMOTE if computer == "vps" else SUBSCRIPTION["target_id"]
    assert actor_processing(selected, (home + "-other", False, "other")) == "fast"
    assert actor_processing(selected, ("claudexor::claude=other", False)) == ""
    assert actor_processing(selected, ("openai::paid", False)) == ""
    assert run_processing(selected) == expected


@pytest.mark.parametrize("destination,kept", [
    ({"target_id": "codex=other"}, True),
    ({"credential_profile_id": "other"}, True),
    ({"target_id": "another=other"}, False),
    ({"computer": "vps"}, False),
])
def test_saving_an_agent_leaves_fast_with_its_own_program_and_engine(destination, kept):
    from ouroboros.remote_recipients import judge_settings_write

    def settings(route, computer="local"):
        return _settings(_row("worker", route, processing_preference="fast"),
                         _row("reader", OPENROUTER, processing_preference="economy"),
                         computers={"worker": computer})

    stored = settings(SESSION)
    placement.bind_agent_fast(stored, "worker", {})
    prepared = settings({**SESSION, **{k: v for k, v in destination.items() if k != "computer"}},
                        destination.get("computer", "local"))
    judge_settings_write(stored, prepared)
    worker, reader = json.loads(prepared["OUROBOROS_SUBAGENTS"])["items"]
    assert worker["processing_preference"] == ""  # an older reader has no permission to request Fast
    assert reader["processing_preference"] == "economy"
    assert placement.agent_fast_status(prepared) == {"worker": "active" if kept else "held"}
    returned = settings(SESSION)
    judge_settings_write(prepared, returned)
    assert returned == stored
    assert placement.agent_fast_status(returned) == {"worker": "active"}


def test_an_old_fast_row_cannot_grant_itself_a_subscription_on_load_or_an_ordinary_save(monkeypatch):
    from ouroboros.remote_recipients import judge_settings_write
    from ouroboros.subagent_runtime import run_processing, select_subagent_snapshot

    stored = _settings(_row("worker", SESSION, processing_preference="fast"))
    proposed = {**stored, placement.AGENT_FAST: {"worker": {"processing_chosen_on": [SUBSCRIPTION["target_id"], False]}}}
    judge_settings_write(stored, proposed)
    assert proposed == stored
    assert placement.agent_fast_status(proposed) == {"worker": "unbound"}
    snapshot = select_subagent_snapshot(proposed, subagent_id="worker")[0]
    assert snapshot["processing_preference"] == "fast" and run_processing(snapshot) == ""
    _trust(monkeypatch, proposed)
    proposed[placement.COMPUTERS_KEY] = json.dumps({"worker": "vps"})
    placement.bind_agent_fast(proposed, "worker", {})
    assert placement.agent_fast_status(proposed) == {"worker": "active"}
    proposed["OUROBOROS_ENGINE_TRUST"]["vps"]["principal"] = "uid:1010"
    assert placement.agent_fast_status(proposed) == {"worker": "held"}


def test_an_old_agent_record_keeps_its_choice_but_cannot_supply_a_missing_source():
    from ouroboros.supervisor_route import actor_processing

    old = {"processing_preference": "fast", "route": SUBSCRIPTION}
    assert actor_processing(old) == "fast"
    for chosen in (None, [], [SUBSCRIPTION["target_id"]], [SUBSCRIPTION["target_id"], None]):
        assert actor_processing({**old, "processing_chosen_on": chosen}, (SUBSCRIPTION["target_id"], False)) == ""
    assert actor_processing({**old, "work_processing": "standard"}, (REMOTE, False)) == "standard"


@pytest.mark.parametrize("tier", ["fast", "ultrafast", "standard", "economy"])
def test_the_open_engine_must_still_be_the_one_the_session_was_placed_on(tier, monkeypatch):
    from ouroboros.delegate_start_claims import _recipient_digest

    ref = _trust(monkeypatch, {})
    actor = {"route": SimpleNamespace(engine="", route_id="codex"), "processing_preference": tier,
             "processing_source": {"processing_chosen_on": ["claudexor@vps::codex=auto", False],
                                   "processing_recipient": _recipient_digest(ref)}}
    here = {"engine_ref": ref}
    for other in ({}, {"engine_ref": {"kind": "work"}}, {"engine_ref": {**ref, "connection": "lab"}},
                  {"engine_ref": {**ref, "store": "other"}}, {"engine_ref": {**ref, "ssh_host": "other.invalid"}}):
        effective = placement.session_on_engine(actor, other)
        assert effective["processing_preference"] == ("" if tier in ("fast", "ultrafast") else tier)
    assert placement.session_on_engine(actor, here)["processing_preference"] == tier


def test_session_processing_on_auto_for_a_reviewer_and_a_helper_requires_the_same_engine_and_program():
    chosen = ["claudexor::codex=auto", False]
    assert placement.session_processing("fast", "codex", {}, chosen_on=chosen) == "fast"
    assert placement.session_processing("fast", "codex", {}, chosen_on=[]) == ""
    assert placement.session_processing("fast", "claude", {}, chosen_on=chosen) == ""
    assert placement.session_processing("fast", "codex", {"engine_ref": {"kind": "work"}}, chosen_on=chosen) == ""


def test_a_continuation_asks_what_its_predecessor_asked_where_it_ran(monkeypatch):
    from ouroboros import delegate_custody, delegate_custody_current

    prior = SimpleNamespace(engine_ref={"kind": "remote", "connection": "vps"}, profile_id="")
    monkeypatch.setattr(delegate_custody, "custody_root", lambda ctx: "custody")
    monkeypatch.setattr(delegate_custody_current, "run", lambda root, token: prior)
    overlaid = {"selected_subagent_id": "builder", "route": {**SESSION, "engine": "vps"}}
    placed = placement.place_delegated(SimpleNamespace(), overlaid, "run-1")
    assert placed["route"]["engine"] == "vps" and placed["route"]["credential_profile_id"] == ""
    assert placed["placement"] == {"by": "predecessor", "engine": "vps", "row_account": "mac-pin"}
    prior.profile_id = "srv-main"
    assert placement.place_delegated(SimpleNamespace(), overlaid, "run-1")["route"]["credential_profile_id"] == "srv-main"
    prior.engine_ref, prior.profile_id = {}, "mac-pin"  # This Mac's run continued on This Mac: the row as saved
    local = {"selected_subagent_id": "builder", "route": dict(SESSION)}
    assert placement.place_delegated(SimpleNamespace(), local, "run-1") == local


# A PR-era session row as its roster still holds it before any Settings write: its own engine and that server's pin.
PR_ERA = {**SESSION, "engine": "vps", "credential_profile_id": "srv-pin"}


@pytest.mark.parametrize("saved, computers, computer, engine, pin", [
    (PR_ERA, {}, None, "vps", "srv-pin"),                 # on the engine it was saved for, that pin is an account
    (PR_ERA, {}, "local", "", ""),                        # a one-time request for This Mac carries no server pin
    (PR_ERA, {"builder": "local"}, None, "", ""),         # the agent's place changed, no write migrated the row yet
    (PR_ERA, {"builder": "lab"}, None, "lab", ""),        # another server: that computer's Auto
    (SESSION, {"builder": "vps"}, None, "vps", ""),       # a v5 row's pin is This Mac's; the overlay only names vps
    (SESSION, {"builder": "vps"}, "local", "", "mac-pin"),  # back on This Mac it rides again
])
def test_a_pin_rides_only_on_the_engine_it_was_saved_for(monkeypatch, saved, computers, computer, engine, pin):
    """The real roster -> snapshot -> placement, apart from the migration a Settings write makes."""
    _snapshot, placed = _start(monkeypatch, _row("builder", saved), computers=computers, computer=computer)
    assert (placed["route"].get("engine", ""), placed["route"]["credential_profile_id"]) == (engine, pin)
    assert "pin_engine" not in placed["route"]


# --- what a start gets, beside the saved choice (the catalog and inspect_subagent) ----------------------------------

def test_the_catalog_says_what_a_start_gets_beside_the_saved_choice():
    from ouroboros.subagent_runtime import model_visible_subagent_catalog

    rows = (_row("there", SESSION), _row("reviewer", {**SESSION, "target_id": "codex=gpt-6.1"}, review_eligible=True),
            _row("home", {**SESSION, "target_id": "codex=gpt-6.2"}), _row("old", {**PR_ERA, "target_id": "codex=gpt-6.3"}))
    catalog = model_visible_subagent_catalog(_settings(*rows, computers={"there": "vps", "home": "local"}, default="vps"))
    seen = {row["requested_target"]: row for row in catalog["rows"]}
    there = seen["codex=gpt-6"]  # the handle and the saved pin stay their own facts; the start asks Auto on vps
    assert there["subagent_id"] == "codex=gpt-6/on:vps/@mac-pin" and "credential_profile_id" not in there
    assert {key: there[key] for key in ("runs_on", "runs_on_by", "account", "row_account")} == {
        "runs_on": "vps", "runs_on_by": "agent", "account": "auto", "row_account": "mac-pin"}
    reviewer = seen["codex=gpt-6.1"]  # Settings' default moves its starts, never its review seat
    assert (reviewer["runs_on"], reviewer["runs_on_by"], reviewer["review_runs_on"]) == ("vps", "settings", "local")
    home = seen["codex=gpt-6.2"]
    assert home["credential_profile_id"] == "mac-pin" and not {"runs_on", "row_account"} & set(home)
    old = seen["codex=gpt-6.3"]  # a PR-era pin rides on the engine it was saved for
    assert (old["runs_on"], old["credential_profile_id"]) == ("vps", "srv-pin") and "row_account" not in old
    # No account is claimed for every computer at once: each row says the one its start asks.
    assert catalog["computers"] == {"names": ["vps"], "refused_there": list(placement.REMOTE_SESSION_LIMITS)}


@pytest.mark.parametrize("route, computers, default, expected", [
    # The agents' level is unreadable: a start refuses, so where it runs and on which account stay unknown.
    (RouteSpec("agent_session", "codex=gpt-6", "mac-pin"), "{not json", "vps",
     {"runs_on": None, "runs_on_by": "placement_unreadable", "row_account": "mac-pin"}),
    # The agent names its computer: a broken Settings default below it changes nothing.
    (RouteSpec("agent_session", "codex=gpt-6", "mac-pin"), '{"builder": "vps"}', "Not A Name",
     {"runs_on": "vps", "runs_on_by": "agent", "account": "auto", "row_account": "mac-pin"}),
    # Settings would decide and cannot be read; the review seat, which never reads it, stays on This Mac.
    (RouteSpec("agent_session", "codex=gpt-6", "mac-pin"), "{}", "Not A Name",
     {"runs_on": None, "runs_on_by": "placement_unreadable", "row_account": "mac-pin", "review_runs_on": "local"}),
    # A PR-era row (as the overlay reads it) is decided by its own engine, where its server pin is an account.
    (RouteSpec("agent_session", "codex=gpt-6", "srv-pin", engine="vps", pin_engine="vps"), "{}", "Not A Name",
     {"runs_on": "vps", "runs_on_by": "agent"}),
    # A row paid by key reads no level at all.
    (RouteSpec("api_model", OPENROUTER["target_id"]), "{not json", "Not A Name", {}),
])
def test_a_start_is_projected_from_the_level_that_decides_it(route, computers, default, expected):
    settings = {placement.COMPUTERS_KEY: computers, placement.NEW_SESSIONS_KEY: default}
    assert placement.row_runs_on("builder", route, settings, review=True) == expected


def test_inspect_claims_no_computers_facts_where_the_start_cannot_be_placed(monkeypatch, tmp_path):
    from ouroboros import subagent_inspection
    from ouroboros.gateway import claudexor_passive

    settings = {**_settings(_row("builder", SESSION)), placement.COMPUTERS_KEY: "{not json"}
    monkeypatch.setattr(subagent_inspection, "runtime_subagent_settings", lambda: settings)
    monkeypatch.setattr(claudexor_passive, "_quota_payload", lambda **kw: pytest.fail("this Mac's facts were read"))
    result = subagent_inspection.inspect_subagent("builder", drive_root=tmp_path)
    assert result["start"] == {"runs_on": None, "runs_on_by": "placement_unreadable", "row_account": "mac-pin"}
    assert result["availability"] == {"state": "unknown", "reason": "placement_unreadable"}
    assert "engine" not in result and "computer" not in result


def _inspect(monkeypatch, tmp_path, *rows, computers=None, payload=None):
    from ouroboros import remote_engines, subagent_inspection
    from ouroboros.gateway import claudexor_passive

    settings = _settings(*rows, computers=computers)
    monkeypatch.setattr(subagent_inspection, "runtime_subagent_settings", lambda: settings)
    monkeypatch.setattr(remote_engines, "status", lambda settings=None: [
        {"name": "vps", "observation": {"state": "connected"}}, {"name": "lab", "observation": {"state": "offline"}}])
    monkeypatch.setattr(claudexor_passive, "_quota_payload",
                        (lambda **kw: payload) if payload else (lambda **kw: pytest.fail("this Mac's facts were read")))
    return subagent_inspection.inspect_subagent(rows[0]["subagent_id"], drive_root=tmp_path)


@pytest.mark.parametrize("row, computers", [
    (_row("builder", SESSION), {"builder": "vps"}),                                    # placed on vps by its agent
    (_row("builder", {**SUBSCRIPTION, "target_id": REMOTE, "credential_profile_id": ""}), {}),  # a route naming vps
])
def test_inspect_reads_no_facts_of_this_mac_for_another_computer(monkeypatch, tmp_path, row, computers):
    result = _inspect(monkeypatch, tmp_path, row, computers=computers)
    assert result["availability"] == {"state": "unknown", "reason": "remote_engine_unobserved"} and "engine" not in result
    assert result["computer"] == {"name": "vps", "observation": {"state": "connected"}}  # its own passive fact only
    assert result["configured"]["route"]["target_id"] == row["route"]["target_id"]  # the saved choice, as saved


def test_inspect_on_this_mac_never_reads_a_servers_pin_as_this_macs(monkeypatch, tmp_path):
    profiles = [{"profile": {"harness_id": "codex", "profile_id": name}} for name in ("srv-pin", "other")]
    payload = {"reads": {}, "read_errors": {}, "timings_ms": {}, "profiles": {"profiles": profiles},
               "quota": [], "quota_absences": [], "resources": []}
    result = _inspect(monkeypatch, tmp_path, _row("builder", PR_ERA), computers={"builder": "local"}, payload=payload)
    assert result["start"] == {"account": "auto", "row_account": "srv-pin"}
    assert result["configured"]["route"]["credential_profile_id"] == "srv-pin"  # saved, shown apart
    assert len(result["engine"]["profiles"]) == 2  # This Mac's facts on Auto: no same-named account picked


# --- review, deep review --------------------------------------------------------------------------------------------

REVIEWERS = (_row("rev-api", SUBSCRIPTION, review_eligible=True),
             _row("rev-session", SESSION, review_eligible=True, access="readonly"),
             _row("rev-key", OPENROUTER, review_eligible=True))


def test_a_review_seat_runs_where_its_agent_runs_on_that_computers_auto_account():
    from ouroboros.configured_subagents import parse_configured_subagents, roster_handles
    from ouroboros.reviewer_slot_config import catalog_review_row

    settings = _settings(*REVIEWERS, computers={"rev-api": "vps", "rev-session": "vps", "rev-key": "vps"})
    api = catalog_review_row(settings, "rev-api")
    assert (api.target_id, api.profile_id, api.engine) == (REMOTE, "", "")  # an API seat names it in its model
    session = catalog_review_row(settings, "rev-session")
    assert (session.engine, session.profile_id, session.session_target) == ("vps", "", "codex=gpt-6")
    keyed = catalog_review_row(settings, "rev-key")
    assert (keyed.target_id, keyed.engine, keyed.profile_id) == (OPENROUTER["target_id"], "", "")
    # The handle the catalog shows (the roster overlay) still names the seat.
    shown = roster_handles(placement.with_computers(parse_configured_subagents(settings["OUROBOROS_SUBAGENTS"]),
                                                    settings), settings)["rev-session"]
    assert catalog_review_row(settings, shown).engine == "vps"
    # The Settings default never seats a reviewer elsewhere, and on This Mac the row's pin rides.
    home = {**settings, placement.COMPUTERS_KEY: '{"rev-session": "local"}', placement.NEW_SESSIONS_KEY: "vps"}
    here = catalog_review_row(home, "rev-api")
    assert (here.target_id, here.profile_id) == ("claudexor::codex=gpt-6", "mac-pin")
    assert (catalog_review_row(home, "rev-session").engine, catalog_review_row(home, "rev-session").profile_id) == (
        "", "mac-pin")


@pytest.mark.parametrize("route", [SESSION, {**SESSION, "target_id": "codex"}, SUBSCRIPTION])
def test_review_and_delegation_apply_only_the_saved_computers_fast(monkeypatch, route):
    from ouroboros.configured_subagents import parse_configured_subagents, roster_handles
    from ouroboros.reviewer_slot_config import catalog_review_row, review_pool_rows
    from ouroboros.supervisor_route import actor_processing, row_processing

    settings = _settings(_row("critic", route, review_eligible=True, processing_preference="fast"),
                         computers={"critic": "vps"})
    _trust(monkeypatch, settings)
    assert review_pool_rows(settings)[0].processing_preference == ""
    placement.bind_agent_fast(settings, "critic", {})
    roster = placement.with_computers(parse_configured_subagents(settings["OUROBOROS_SUBAGENTS"]), settings)
    assert roster.items[0].processing_preference == ""  # normalized row, original choice beside it
    intent = row_processing(roster.items[0], settings)
    handle = roster_handles(roster, settings)["critic"]
    row = catalog_review_row(settings, handle)
    assert row.processing_preference == "fast"
    options = {}
    assert actor_processing(intent, (REMOTE, False), options=options, settings=settings) == "fast"
    assert options == {"processing_connection": ("remote:" + placement.processing_recipient("vps", settings), "")}
    if not row.is_session:
        assert row.held_processing.revision == options["processing_connection"][0]
    settings["OUROBOROS_ENGINE_TRUST"]["vps"]["principal"] = "uid:1002"
    assert review_pool_rows(settings)[0].processing_preference == ""
    options = {}
    assert actor_processing(intent, (REMOTE, False), options=options, settings=settings) == ""
    assert options == {}


def test_a_seat_whose_placement_cannot_be_read_is_refused_never_run_here():
    from ouroboros.reviewer_slot_config import catalog_review_row

    unread = {**_settings(*REVIEWERS), placement.COMPUTERS_KEY: "{not json"}
    for row_id in ("rev-api", "rev-session"):
        with pytest.raises(ValueError, match="placement_unreadable"):
            catalog_review_row(unread, row_id)
    assert catalog_review_row(unread, "rev-key").target_id == OPENROUTER["target_id"]  # a key needs no placement


def test_a_deep_review_on_a_named_row_runs_there_or_names_why_not(monkeypatch):
    from ouroboros import remote_engines
    from ouroboros.deep_self_review import deep_review_route
    from ouroboros.reviewer_slot_config import catalog_review_row

    row = catalog_review_row(_settings(*REVIEWERS, computers={"rev-api": "vps"}), "rev-api")
    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "vps", "ssh_host": "build.invalid"}]))
    assert deep_review_route(row) == ("", REMOTE)
    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, "[]")
    reason, model = deep_review_route(row)
    assert model is None and REMOTE in reason  # refused by name, never sent on This Mac in its place


# --- the Safety Supervisor's second check ---------------------------------------------------------------------------

def _second_check(route=None):
    return {"enabled": True, "items": [_row("second", route or SUBSCRIPTION, effort="high", delivery="packet",
                                            rechecks_flags=True)]}


@pytest.mark.parametrize("computers", ['{"second": "vps"}', "{not json"])
def test_the_second_check_of_an_agent_on_another_computer_is_refused_before_any_send(supervisor, computers):
    h = supervisor
    h.values.update({"OUROBOROS_SUBAGENTS": json.dumps(_second_check()), placement.COMPUTERS_KEY: computers})
    h.replies.append({"status": "DANGEROUS", "reason": "first flag"})
    ok, message = h.module.check_safety("place_reply", {"text": "hi"}, ctx=h.ctx)
    assert not ok and "first: DANGEROUS — first flag" in message
    assert len(h.calls) == 1  # nothing sent there, and nothing read here in its place
    failed = [event["error"] for event in h.events if event["type"] == "safety_second_check_failed"]
    assert len(failed) == 1 and ("runs on vps" in failed[0] or "placement_unreadable" in failed[0])


def test_the_second_check_reads_here_on_this_macs_engine_or_a_key(supervisor):
    h = supervisor
    h.values.update({"OUROBOROS_SUBAGENTS": json.dumps(_second_check()), placement.NEW_SESSIONS_KEY: "vps",
                     placement.COMPUTERS_KEY: '{"second": "local"}'})  # the Settings default never moves it
    h.replies.extend([{"status": "DANGEROUS", "reason": "first"}, {"status": "SAFE", "reason": "fine after all"}])
    assert h.module.check_safety("write_remote", {"x": 1}, ctx=h.ctx)[0]
    assert (h.calls[1]["light_model"], h.calls[1]["account"]) == ("claudexor::codex=gpt-6", "mac-pin")
    h.values.update({"OUROBOROS_SUBAGENTS": json.dumps(_second_check(OPENROUTER)),
                     placement.COMPUTERS_KEY: '{"second": "vps"}'})  # a key uses no engine, wherever its agent runs
    h.replies.extend([{"status": "DANGEROUS", "reason": "first"}, {"status": "SAFE", "reason": "fine after all"}])
    assert h.module.check_safety("write_remote", {"x": 2}, ctx=h.ctx)[0]
    assert h.calls[-1]["light_model"] == OPENROUTER["target_id"]


# --- processing parameters: the engine that serves the call ---------------------------------------------------------

def test_processing_tiers_come_from_the_engine_that_serves_the_call(monkeypatch):
    from ouroboros import llm_claudexor, remote_engines
    from ouroboros.gateways import claudexor_metadata

    asked = []
    proven = {"ssh_host": "build.invalid", "engine_home": "~/.claudexor/v3", "store": "srv-store",
              "engine_version": "6.4.0", "engine_build_sha": "same-build"}
    published = {"vps": proven}
    monkeypatch.setattr(llm_claudexor, "_PROCESSING_PREFERENCES", {})
    monkeypatch.setattr(claudexor_metadata, "current_engine", lambda: ("6.4.0", "same-build"))  # the same build as vps
    monkeypatch.setattr(remote_engines, "published", lambda name: published.get(name))
    monkeypatch.setattr(llm_claudexor, "model_sources",
                        lambda *, processing_view=False, engine="": (asked.append(engine), CATALOGS[engine])[1])
    target = {"source": "codex", "processing_preference": "fast"}
    for _ in range(2):
        assert llm_claudexor.prepare_processing_target(dict(target))["processing_preferences"] == ["standard", "fast"]
        assert llm_claudexor.prepare_processing_target({**target, "connection": "vps"})[
            "processing_preferences"] == ["standard"]
    assert asked == ["", "vps"]  # each engine read once; neither answers for the other, even on one build
    published.clear()  # an engine whose build this Mac has not proven is asked each time, and remembered by nobody
    for _ in range(2):
        llm_claudexor.prepare_processing_target({**target, "connection": "vps"})
    assert asked == ["", "vps", "vps", "vps"]


# --- what a save may name: Main alone, at every writer --------------------------------------------------------------

def test_the_wait_card_saves_a_model_on_another_computer_for_main_alone():
    from ouroboros.model_slots import apply_model_role_override

    saved = apply_model_role_override({}, role="main", model=REMOTE, credential_profile_id="srv-main", use_local=False)
    assert saved["OUROBOROS_MODEL"] == REMOTE
    for role in ("light", "safety", "fallback:0"):
        with pytest.raises(ValueError, match="a model on another computer is chosen for Main or a room only"):
            apply_model_role_override({"OUROBOROS_MODEL_FALLBACKS": "openrouter::a/b"}, role=role, model=REMOTE,
                                      credential_profile_id="", use_local=False)
    roster = {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [REVIEWERS[0]]})}
    with pytest.raises(ValueError, match="agent 'rev-api' names a model on another computer"):
        apply_model_role_override(roster, role="reviewer:rev-api", model=REMOTE, credential_profile_id="",
                                  use_local=False)
    kept = apply_model_role_override(roster, role="reviewer:rev-api", model="claudexor::claude=opus",
                                     credential_profile_id="", use_local=False)
    assert json.loads(kept["OUROBOROS_SUBAGENTS"])["items"][0]["route"]["target_id"] == "claudexor::claude=opus"


def test_every_writer_judges_a_save_as_settings_does():
    from ouroboros.settings_setup_contract import validate_setup_payload

    assert placement.save_route_error({"OUROBOROS_MODEL": REMOTE}) == ""
    assert "OUROBOROS_MODEL_SAFETY" in placement.save_route_error({"OUROBOROS_MODEL_SAFETY": REMOTE})
    pr_era = json.dumps({"enabled": True, "items": [_row("rev-api", {**SUBSCRIPTION, "target_id": REMOTE})]})
    assert "agent 'rev-api'" in placement.save_route_error({"OUROBOROS_SUBAGENTS": pr_era}, {})
    # A PR-era row the stored file holds moves beside the roster, as every write moves it: nothing to refuse.
    assert placement.save_route_error({"OUROBOROS_SUBAGENTS": pr_era}, {"OUROBOROS_SUBAGENTS": pr_era}) == ""
    payload = {"OPENROUTER_API_KEY": "sk-or-fixture", "OUROBOROS_MODEL": "openai/gpt-5.6-luna"}
    assert validate_setup_payload(payload, {})[1] is None
    assert validate_setup_payload({**payload, "OUROBOROS_MODEL": REMOTE}, {})[1] is None  # Main names its computer
    assert "OUROBOROS_MODEL_LIGHT" in validate_setup_payload({**payload, "OUROBOROS_MODEL_LIGHT": REMOTE}, {})[1]
    assert "agent 'rev-api'" in validate_setup_payload({**payload, "OUROBOROS_SUBAGENTS": pr_era}, {})[1]


def test_a_pr_era_rows_pin_leaves_with_its_engine():
    """A pin saved beside a row's own ``route.engine`` was that engine's account: moved beside the roster, the row
    keeps no pin, so a later start on This Mac never asks a same-named account there."""
    roster = json.dumps({"enabled": True, "items": [_row("remote", {**SESSION, "engine": "vps"}), _row("plain", SESSION)]})
    settings = {"OUROBOROS_SUBAGENTS": roster}
    assert placement.carry_legacy_computers(settings, {"OUROBOROS_SUBAGENTS": roster}) is True
    routes = {row["subagent_id"]: row["route"] for row in json.loads(settings["OUROBOROS_SUBAGENTS"])["items"]}
    assert routes["remote"] == {"kind": "agent_session", "target_id": "codex=gpt-6", "credential_profile_id": ""}
    assert routes["plain"]["credential_profile_id"] == "mac-pin"
    assert json.loads(settings[placement.COMPUTERS_KEY]) == {"remote": "vps"}


@pytest.mark.parametrize("sent_pin, kept", [
    ("srv-pin", ""),         # only the description changed: the server's pin comes back as loaded and leaves
    ("mac-pin", "mac-pin"),  # the owner chose an account of This Mac in this save: theirs, it stays
])
def test_a_save_without_the_engine_still_leaves_that_engines_pin(monkeypatch, sent_pin, kept):
    """Settings › Agents never sends a PR-era row's ``route.engine`` back (``canonicalRow``), so its first save carries
    the row without it. The server's pin still leaves with that engine: when the owner later picks This Mac's engine
    for the agent, its start asks This Mac's automatic account, never a same-named one; a pin chosen anew rides."""
    from ouroboros.subagent_runtime import select_subagent_snapshot

    stored = {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [_row("builder", PR_ERA)]})}
    sent = _row("builder", {**SESSION, "credential_profile_id": sent_pin}, recommended_use="edited")
    settings = {"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": [sent]})}
    assert placement.carry_legacy_computers(settings, stored) is True
    row = json.loads(settings["OUROBOROS_SUBAGENTS"])["items"][0]
    assert row["recommended_use"] == "edited" and row["route"]["credential_profile_id"] == kept
    assert "engine" not in row["route"] and json.loads(settings[placement.COMPUTERS_KEY]) == {"builder": "vps"}
    saved = {**settings, placement.COMPUTERS_KEY: json.dumps({"builder": "local"}), placement.NEW_SESSIONS_KEY: ""}
    _reads(monkeypatch, saved)
    snapshot = select_subagent_snapshot(saved, subagent_id="builder")[0]
    placed = placement.place_delegated(SimpleNamespace(project_id="p"), snapshot)
    assert placed["route"].get("engine", "") == "" and placed["route"].get("credential_profile_id", "") == kept


# --- factory and wizard rows, a nanny's cognition -------------------------------------------------------------------

def test_no_factory_or_wizard_row_follows_a_role_onto_another_computer():
    from ouroboros.provider_models import claudexor_engine
    from ouroboros.subscription_install_presets import (
        _row_binding,
        compile_available_subagents,
        factory_review_rows,
        role_route_binding,
    )

    remote_main = {"OUROBOROS_MODEL": REMOTE, "OUROBOROS_MODEL_LIGHT": "",
                   "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "srv-main"}),
                   "OUROBOROS_ENGINE_CONNECTIONS": [{"name": "vps", "ssh_host": "build.invalid"}]}
    assert role_route_binding(remote_main, "main")["route"]["target_id"] == REMOTE  # Main's own, offered in memory
    assert _row_binding(remote_main, "main") == {}
    assert compile_available_subagents((), remote_main)[0] is None
    sessions, _diagnostics = compile_available_subagents([{"harness": "codex", "target_id": "codex=gpt-6"}], remote_main)
    assert [row.route.target_id for row in sessions.items] == ["codex=gpt-6"]
    assert all(not claudexor_engine(row["route"]["target_id"]) for row in factory_review_rows(remote_main))
    local_main = {**remote_main, "OUROBOROS_MODEL": "claudexor::codex=gpt-6"}
    assert _row_binding(local_main, "main")["route"]["target_id"] == "claudexor::codex=gpt-6"


@pytest.mark.parametrize("own,source,expected", [
    ("fast", "", "fast"), ("", REMOTE, "fast"), ("", SUBSCRIPTION["target_id"], ""),
])
def test_a_named_supervisor_thinks_where_its_agent_runs(monkeypatch, own, source, expected):
    from ouroboros.subagent_runtime import SubagentSelectionError
    from ouroboros.supervisor_route import actor_processing, capture_cognitive_route
    from tests.test_available_subagents_runtime import _session_row

    settings = {**_settings(_session_row(), _row("cognition", SUBSCRIPTION, effort="high", processing_preference=own),
                            computers={"cognition": "vps"}),
                "OUROBOROS_ENGINE_CONNECTIONS": [{"name": "vps", "ssh_host": "build.invalid"}]}
    _trust(monkeypatch, settings)
    if own == "fast":
        placement.bind_agent_fast(settings, "cognition", {})
    _reads(monkeypatch, settings)
    leaf = {"route": {"kind": "agent_session", "target_id": "codex=gpt-5.6-sol"}}
    parent = SimpleNamespace(task_metadata={}, active_model="claudexor::codex=gpt-6", active_effort="high",
                             active_use_local=False)
    if source:
        parent.task_metadata["processing"] = processing_carrier(
            "owner", "fast", [source, False], recipient=placement.processing_recipient("vps", settings) if source == REMOTE else None)
    route = capture_cognitive_route(parent, leaf, settings, supervisor="cognition")
    assert route["model"] == REMOTE and route["credential_profile_id"] == ""
    assert route["processing_preference"] == expected
    assert actor_processing(route, (SUBSCRIPTION["target_id"], False)) == ""
    assert actor_processing(route, (REMOTE, False)) == expected
    assert route["selected_supervisor_snapshot"]["placement"] == {"by": "agent", "engine": "vps",
                                                                   "row_account": "mac-pin"}
    settings[placement.COMPUTERS_KEY] = "{not json"
    with pytest.raises(SubagentSelectionError) as refused:
        capture_cognitive_route(parent, leaf, settings, supervisor="cognition")
    assert refused.value.code == "supervisor_placement_unreadable"



def _one_request_setup(monkeypatch, tmp_path, *, tier=""):
    from ouroboros import engine_facts, execution_domain, remote_engines, settings_integrity, subagent_runtime
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import control
    from ouroboros.tools.registry import ToolRegistry

    repo, root = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    settings = _settings(_row("builder", {**SESSION, "target_id": "some-route=weak-model"},
                              access="readonly", processing_preference=tier),
                         computers={"builder": "local"})
    _trust(monkeypatch, settings)
    if tier == "fast":
        placement.bind_agent_fast(settings, "builder", {})
    _reads(monkeypatch, settings)
    monkeypatch.setattr(execution_domain, "native_gateway", lambda **_kw: pytest.fail("no live engine is available"))
    monkeypatch.setattr(engine_facts, "engine_pool_line", lambda *_a: "test pool")
    monkeypatch.setattr(settings_integrity, "live_subagents_mode", lambda: "auto")
    monkeypatch.setattr(settings_integrity, "actor_subagents_availability", lambda: "enabled")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snapshots"))
    monkeypatch.setattr(control, "load_settings", lambda: settings)
    monkeypatch.setattr(subagent_runtime, "runtime_subagent_settings", lambda **_kw: settings)
    trust = {"label": "Test Linux", "ssh_host": "unit.example", "engine_home": "/home/test/engine",
             "trusted_store": "11111111-2222-4333-8444-555555555555", "trusted_principal": "uid:1001"}
    monkeypatch.setattr(remote_engines, "engine_connection", lambda name: dict(trust) if name == "vps" else None)
    registry = ToolRegistry(repo_dir=repo, drive_root=root)
    registry._ctx.task_id, registry._ctx.current_chat_id = "parent", 1
    registry._ctx.owner_wait_callback = lambda *a, **kw: None  # an addressable card; do not enter the wait
    registry._ctx.task_metadata = {"root_task_id": "parent"}
    write_task_result(root, "parent", "running", root_task_id="parent", task_attempt=1)
    return registry, root, trust


def _approve_one_request(ctx, root, result):
    from ouroboros.owner_quiz import mark_published, record_answered, record_publication

    quiz = ctx._owner_wait_requested
    assert quiz and quiz in result and "computer_confirmation_required" in result, result
    block = record_publication(root, ctx.task_id, quiz, ctx.current_chat_id)
    assert block["options"][0] == "Run once on this computer" and "Test Linux" in block["question"]
    mark_published(root, ctx.task_id, quiz)
    assert record_answered(root, ctx.task_id, quiz_id=quiz, option_index=0, request_id="button-press")["ok"]
    ctx._owner_wait_requested = ""
    return quiz


@pytest.mark.parametrize("door", ["delegate_start", "schedule_subagent"])
def test_a_computer_answer_does_not_approve_a_different_tier(monkeypatch, tmp_path, door):
    from ouroboros import subagent_runtime

    registry, root, _ = _one_request_setup(monkeypatch, tmp_path)
    ctx = registry._ctx
    ctx.task_metadata["processing"] = processing_carrier("owner", "standard")
    args = {"subagent_id": "builder", "computer": "vps", "access": "readonly"}

    def attempt():
        if door == "schedule_subagent":
            return registry.execute(door, {**args, "objective": "Read a synthetic note.", "expected_output": "A count."})
        return subagent_runtime.delegate_start_entry(ctx, "Read a synthetic note.", **args).text

    args["computer_confirmation"] = _approve_one_request(ctx, root, attempt())
    ctx.task_metadata["processing"] = processing_carrier("owner", "economy")
    assert "computer_selection_changed" in attempt()
    assert not any(event["type"] == "schedule_subagent" for event in ctx.pending_events)


def test_same_fast_on_a_different_payer_needs_a_new_computer_answer(monkeypatch, tmp_path):
    from ouroboros.delegate_start_claims import ComputerRefusal, confirm_computer

    registry, root, _ = _one_request_setup(monkeypatch, tmp_path)
    ctx, args = registry._ctx, {"computer": "vps", "objective": "Read a synthetic note."}
    actor = {"selected_subagent_id": "builder", "route": SESSION, "placement": {"recipient_digest": "approved"},
             "processing_preference": "fast", "processing_chosen_on": ["claudexor@vps::codex=auto", False]}
    supervisor = {"processing_preference": "fast", "processing_chosen_on": ["openai/helper", False],
                  "processing_connection": "api:openrouter#" + "a" * 32}

    def confirm(child=actor, parent=supervisor):
        return confirm_computer(ctx, child, "Test Linux", door="schedule_subagent", args=args,
                                geometry=("",), supervisor=parent)

    with pytest.raises(ComputerRefusal) as offer:
        confirm()
    args["computer_confirmation"] = _approve_one_request(ctx, root, offer.value.delegate_result().text)
    for child, parent in (
        ({**actor, "processing_chosen_on": ["claudexor::codex=auto", False]}, supervisor),
        (actor, {**supervisor, "processing_connection": "api:openrouter#" + "b" * 32}),
    ):
        with pytest.raises(ComputerRefusal) as refused:
            confirm(child, parent)
        assert refused.value.code == "computer_selection_changed"
    assert confirm({**actor, "selected_at": "later"}) is not None


def test_schedule_uses_saved_engine_and_one_confirmed_override_keeps_one_child(monkeypatch, tmp_path):
    from ouroboros.task_store import read_document

    registry, root, _trust = _one_request_setup(monkeypatch, tmp_path)
    args = {"subagent_id": "builder", "objective": "Read a synthetic note.", "expected_output": "A count."}
    scheduled = registry.execute_result("schedule_subagent", args)
    assert scheduled.status == "ok", scheduled.text
    assert not getattr(registry._ctx, "_owner_wait_requested", "")
    assert "send_quiz" not in {event.get("type") for event in registry._ctx.pending_events}
    requested = {**args, "computer": "vps"}
    before = len([e for e in registry._ctx.pending_events if e["type"] == "schedule_subagent"])
    offer = registry.execute("schedule_subagent", requested)
    quiz = _approve_one_request(registry._ctx, root, offer)
    approved = {**requested, "computer_confirmation": quiz}
    accepted = registry.execute_result("schedule_subagent", approved)
    assert accepted.status == "ok", accepted.text
    events = [e for e in registry._ctx.pending_events if e["type"] == "schedule_subagent"]
    assert len(events) == before + 1
    child = read_document(root, events[-1]["task_id"])
    assert child["configured_subagent"]["route"]["engine"] == "vps"
    assert child["configured_subagent"]["route"]["credential_profile_id"] == ""
    readback = registry.execute("schedule_subagent", approved)
    assert "computer_already_claimed" in readback and child["parent_task_id"] == "parent"
    assert events == [e for e in registry._ctx.pending_events if e["type"] == "schedule_subagent"]


@pytest.mark.parametrize("state", ["started", "pending"])
@pytest.mark.parametrize("gap", ["scratch_unavailable", ""])
def test_a_consumed_confirmations_readback_repeats_the_gap_its_recorded_start_kept(monkeypatch, state, gap):
    """The already-used Run once answer is the caller's first receipt of a start whose scratch failed: it repeats the
    bare code the recorded invocation kept, and none where none failed."""
    from ouroboros import delegate_invocation
    from ouroboros.delegate_start_claims import ComputerChoice, _recipient_digest

    record = {"task_id": "parent", "state": state, "run_id": "run-1", "request": {"prompt": "x"},
              **({"service_gap": gap} if gap else {})}
    monkeypatch.setattr(delegate_invocation, "invocation_record", lambda _root, _id: record)
    choice = ComputerChoice(root=None, task_id="parent", chat=1, quiz_id="q", door="delegate_start", fingerprint="f",
                            recipient=_recipient_digest(None))  # this computer: no engine_ref
    refusal = choice._used("inv-1")
    assert refusal.code == "computer_already_claimed", refusal.facts
    assert refusal.facts.get("service_gap", "") == gap, refusal.facts
    assert ("run_id" if state == "started" else "pending_invocation_id") in refusal.facts


@pytest.mark.parametrize("door", ["delegate_start", "schedule_subagent"])
@pytest.mark.parametrize("own,chosen,expected", [
    ("fast", "", ""),  # row chosen on this computer
    ("", "claudexor::some-route=other", ""),
    ("", "claudexor@vps::some-route=other", "fast"),
    ("economy", "claudexor@vps::some-route=other", "economy"),
])
def test_delegate_start_on_confirmed_recipient_records_one_ordinary_start(
        monkeypatch, tmp_path, door, own, chosen, expected):
    from ouroboros import execution_domain, subagent_runtime
    from tests._delegate_documents_shared import DocumentEngine
    from tests._delegated_transport_shared import _plain_ctx

    registry, root, trust = _one_request_setup(monkeypatch, tmp_path, tier=own)
    engine = DocumentEngine(store=trust["trusted_store"])
    capabilities = engine.agent_capabilities()
    capabilities["harnesses"][0]["processingPreferences"] = ["fast", "economy"]
    monkeypatch.setattr(engine, "agent_capabilities", lambda **kw: capabilities)
    engine.engine_ref = {"kind": "remote", "connection": "vps", "ssh_host": trust["ssh_host"],
                         "engine_home": trust["engine_home"], "store": trust["trusted_store"],
                         "principal": trust["trusted_principal"]}
    reached = []

    def gateway(**kw):
        reached.append(kw["engine"])
        return engine  # memory-only control double; never a socket or external program

    monkeypatch.setattr(execution_domain, "native_gateway", gateway)
    ctx = registry._ctx
    if chosen:
        ctx.task_metadata["processing"] = processing_carrier(
            "owner", "fast", [chosen, False],
            recipient=placement.processing_recipient("vps") if chosen.startswith("claudexor@vps::") else None)
    args = {"subagent_id": "builder", "computer": "vps", "access": "readonly"}
    prompt = "Count the words in this prompt."
    if door == "schedule_subagent":
        args.update(objective=prompt, expected_output="A count.")
        quiz = _approve_one_request(ctx, root, registry.execute(door, args))
        approved = {**args, "computer_confirmation": quiz}
        assert registry.execute_result(door, approved).status == "ok"
        assert "computer_already_claimed" in registry.execute(door, approved)
        event, = [event for event in ctx.pending_events if event["type"] == "schedule_subagent"]
        frozen = json.loads(json.dumps(event["configured_subagent"]))
        assert subagent_runtime.run_processing(frozen) == expected
        result = json.loads(subagent_runtime.exact_start(_plain_ctx(root), prompt, {"snapshot": frozen}).text)
    else:
        offer = subagent_runtime.delegate_start_entry(ctx, prompt, **args)
        quiz = _approve_one_request(ctx, root, offer.text)
        approved = {**args, "computer_confirmation": quiz}
        result = json.loads(subagent_runtime.delegate_start_entry(ctx, prompt, **approved).text)
        again = json.loads(subagent_runtime.delegate_start_entry(ctx, prompt, **approved).text)
        assert again["reason"] == "computer_already_claimed" and again["run_id"] == result["run_id"], again
    assert result["run_id"] == "run-1", result
    assert reached == ["vps"] and len(engine.of("run")) == 1
    body = engine.of("run")[0][2]
    assert body.get("processingPreference", "") == expected
    assert body["authPreference"] == "subscription" and not body.get("credentialProfileId")
    assert body["access"] == "readonly"
