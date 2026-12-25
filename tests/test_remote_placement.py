"""Where a new agent session runs (``ouroboros.remote_placement``): the three levels, the settings that survive a
rollback to an older Ouroboros, and the move of a PR-era ``route.engine`` beside the roster."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import remote_placement as placement

SESSION = {"kind": "agent_session", "target_id": "codex=gpt-6", "credential_profile_id": "mac-pin"}
SUBSCRIPTION = {"kind": "api_model", "target_id": "claudexor::codex=gpt-6", "credential_profile_id": "mac-pin"}
KEYED = {"kind": "api_model", "target_id": "openrouter::anthropic/claude-opus-5.5"}


def _snapshot(route, subagent_id="worker"):
    return {"selected_subagent_id": subagent_id, "route": dict(route)}


def test_the_stored_choices_are_shape_checked_and_local_names_this_computer():
    assert placement.normalize_computer("") == ("", "")
    assert placement.normalize_computer(" build-box ") == ("build-box", "")
    assert placement.normalize_computer("local") == ("local", "")
    assert placement.normalize_computer("Build Box")[1]
    assert placement.normalize_computer("default")[1]  # the owned engine's spelling is never a computer
    mapping, text, error = placement.normalize_subagent_computers('{"b": "vps", "a": "local", "c": ""}')
    assert (mapping, error) == ({"b": "vps", "a": "local"}, "") and text == '{"a":"local","b":"vps"}'
    assert placement.normalize_subagent_computers('{"a": 3}')[2]
    assert placement.normalize_subagent_computers("[1]")[2]


@pytest.mark.parametrize("levels, expected", [
    ({"requested": "vps", "agent": "local", "default": "local"}, ("vps", "request")),
    ({"requested": "local", "agent": "vps", "default": "vps"}, ("", "request")),
    ({"agent": "vps", "default": "local"}, ("vps", "agent")),
    ({"agent": "local", "default": "vps"}, ("", "agent")),
    ({"default": "vps"}, ("vps", "settings")),
    ({}, ("", "none")),
])
def test_a_request_wins_then_the_agent_then_settings(levels, expected):
    """A request in chat, then the agent, then Settings; no room level."""
    settings = {placement.COMPUTERS_KEY: {"worker": levels.get("agent")},
                placement.NEW_SESSIONS_KEY: levels.get("default")}
    assert placement.resolve_computer("worker", SESSION, settings, requested=levels.get("requested", "")) == (*expected, "")
    assert placement.ORDER_SENTENCE == "Who decides where it runs: a request in chat first, then the agent, then Settings."


def test_a_reviewer_never_follows_the_settings_default():
    settings = {placement.NEW_SESSIONS_KEY: "vps"}
    assert placement.resolve_computer("worker", SESSION, settings, agent_only=True) == ("", "none", "")
    settings[placement.COMPUTERS_KEY] = {"worker": "vps"}
    assert placement.resolve_computer("worker", SESSION, settings, agent_only=True) == ("vps", "agent", "")


def _place(monkeypatch, snapshot, *, computer=None, agents=None, default=""):
    settings = {placement.COMPUTERS_KEY: json.dumps(agents or {}), placement.NEW_SESSIONS_KEY: default}
    monkeypatch.setattr(placement, "_read", lambda _settings, key: settings.get(key))
    return placement.place_delegated(SimpleNamespace(project_id="p1"), snapshot, computer=computer)


def test_a_session_and_a_subscription_model_move_but_a_model_paid_by_key_stays(monkeypatch):
    placed = _place(monkeypatch, _snapshot(SESSION), default="vps")
    assert placed["route"]["engine"] == "vps" and placed["route"]["credential_profile_id"] == ""
    assert placed["placement"] == {"by": "settings", "engine": "vps", "row_account": "mac-pin"}
    moved = _place(monkeypatch, _snapshot(SUBSCRIPTION), agents={"worker": "vps"})
    assert moved["route"]["target_id"] == "claudexor@vps::codex=gpt-6" and moved["placement"]["by"] == "agent"
    keyed = _snapshot(KEYED)
    assert _place(monkeypatch, keyed, computer="vps") == keyed


def test_the_agents_own_engine_beats_settings_and_a_request_beats_the_agent(monkeypatch):
    own = _place(monkeypatch, _snapshot(SESSION), agents={"worker": "vps"}, default="local")
    assert own["route"]["engine"] == "vps" and own["placement"]["by"] == "agent"
    # The roster overlay (``with_computers``) already put the agent's computer into its snapshot.
    asked = _place(monkeypatch, _snapshot({**SESSION, "engine": "vps"}), computer="local", agents={"worker": "vps"})
    # Back on This Mac the row's own pin rides again: it is an account of This Mac's engine (``onto_engine``).
    assert "engine" not in asked["route"] and asked["route"]["credential_profile_id"] == "mac-pin"
    assert asked["placement"] == {"by": "request", "engine": ""}
    nothing = _place(monkeypatch, _snapshot(SESSION))
    assert nothing == _snapshot(SESSION)
    with pytest.raises(ValueError, match="computer"):
        _place(monkeypatch, _snapshot(SESSION), computer="Not A Name")


def test_an_unreadable_placement_refuses_a_new_start_instead_of_moving_it_to_this_mac(monkeypatch):
    settings = {placement.COMPUTERS_KEY: "{not json", placement.NEW_SESSIONS_KEY: ""}
    monkeypatch.setattr(placement, "_read", lambda _settings, key: settings.get(key))
    ctx = SimpleNamespace(project_id="p1")
    with pytest.raises(ValueError, match="placement_unreadable"):
        placement.place_delegated(ctx, _snapshot(SESSION))
    asked = placement.place_delegated(ctx, _snapshot(SESSION), computer="vps")  # the request's own choice still goes
    assert asked["route"]["engine"] == "vps" and asked["placement"]["by"] == "request"
    settings.update({placement.COMPUTERS_KEY: "{}", placement.NEW_SESSIONS_KEY: "Not A Name"})
    with pytest.raises(ValueError, match="placement_unreadable"):
        placement.place_delegated(ctx, _snapshot(SESSION))


def test_only_the_level_that_decides_is_read_and_a_route_that_needs_none_reads_none(monkeypatch):
    ctx = SimpleNamespace(project_id="p1")
    settings = {placement.COMPUTERS_KEY: '{"worker": "vps"}', placement.NEW_SESSIONS_KEY: "Not A Name"}
    read = []
    monkeypatch.setattr(placement, "_read", lambda _settings, key: (read.append(key), settings.get(key))[1])
    keyed = _snapshot(KEYED)
    assert placement.place_delegated(ctx, keyed) == keyed and read == []  # a model paid by key needs no engine
    named = _snapshot({"kind": "api_model", "target_id": "claudexor@lab::codex=gpt-6"})
    assert placement.place_delegated(ctx, named) == named and read == []  # its route already names its engine
    own = placement.place_delegated(ctx, _snapshot(SESSION))  # the agent's own Engine; the bad default is not read
    assert own["route"]["engine"] == "vps" and own["placement"]["by"] == "agent"
    assert read == [placement.COMPUTERS_KEY]
    settings[placement.COMPUTERS_KEY] = "{not json"
    read.clear()
    asked = placement.place_delegated(ctx, _snapshot(SESSION), computer="lab")  # a request reads no stored level
    assert asked["route"]["engine"] == "lab" and read == []
    with pytest.raises(ValueError, match="placement_unreadable.*OUROBOROS_SUBAGENT_COMPUTERS"):
        placement.place_delegated(ctx, _snapshot(SESSION))  # the agent level is needed and unreadable: no fallback
    assert read == [placement.COMPUTERS_KEY]
    settings[placement.COMPUTERS_KEY] = '{"other": "vps"}'
    read.clear()
    with pytest.raises(ValueError, match="placement_unreadable.*OUROBOROS_NEW_SESSIONS_COMPUTER"):
        placement.place_delegated(ctx, _snapshot(SESSION))  # no agent choice: Settings decides, and it is unreadable
    assert read == [placement.COMPUTERS_KEY, placement.NEW_SESSIONS_KEY]
    settings[placement.NEW_SESSIONS_KEY] = "lab"
    read.clear()
    default = placement.place_delegated(ctx, _snapshot(SESSION))
    assert default["route"]["engine"] == "lab" and default["placement"]["by"] == "settings"
    assert read == [placement.COMPUTERS_KEY, placement.NEW_SESSIONS_KEY]
    read.clear()
    assert placement.place_delegated(ctx, keyed) == keyed and read == []


def test_the_list_says_ready_only_for_the_engine_its_last_check_judged(monkeypatch):
    """A connected tunnel alone is ``unchecked``; Check's verdict counts only for the store and engine version it read."""
    from types import SimpleNamespace as NS

    from ouroboros import remote_deadline
    from ouroboros import remote_engines as engines

    monkeypatch.setenv(engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "vps", "ssh_host": "build.invalid"}]))
    live = {"connection": "vps", "ssh_host": "build.invalid", "engine_home": engines.DEFAULT_ENGINE_HOME,
            "store": "s1", "engine_version": "6.4.0", "transport_uid": 1000, "engine_owner_uid": 1000}
    for attr, value in (("published", lambda name: dict(live)), ("_alive", lambda current: True), ("_FIT", {}),
                        ("_STATUS", {})):
        monkeypatch.setattr(engines, attr, value)
    monkeypatch.setattr("ouroboros.remote_stops.owed_stop_counts", lambda root: {})
    seen = lambda: engines.status()[0]["observation"]["sessions"]  # noqa: E731
    assert seen() == "unchecked"
    client = NS(tunnel=dict(live), deadline_capable=True, deadline_clock=NS(grace=15), deadline_boundary="cgroup",
                harnesses=lambda: [], list_model_sources=lambda: {"sources": []}, close=lambda: None)
    monkeypatch.setattr(engines, "gateway", lambda name, **kw: client)
    monkeypatch.setattr(remote_deadline, "settled_problem", lambda gateway: ("", ""))
    assert engines.check("vps")["ok"] is True and seen() == "fit"
    live["engine_version"] = "6.5.0"
    assert seen() == "unchecked"  # another engine behind the same store: its verdict is not this one's
    live["engine_version"] = "6.4.0"
    monkeypatch.setattr(remote_deadline, "settled_problem", lambda gateway: ("remote_engine_boundary_weak", "marker"))
    engines.check("vps")
    assert seen() == "refused"


def test_the_catalog_names_every_computer_its_agents_start_on_not_only_the_last():
    rows = [{"subagent_id": "a", "runs_on": "vps", "runs_on_by": "agent"}, {"subagent_id": "b"},
            {"subagent_id": "c", "runs_on": "lab", "runs_on_by": "settings"}, {"subagent_id": "d", "runs_on": "vps"}]
    facts = placement.catalog_facts(rows)["computers"]
    assert facts["names"] == ["vps", "lab"] and facts["refused_there"] == list(placement.REMOTE_SESSION_LIMITS)
    assert placement.catalog_facts([{"subagent_id": "b"}]) == {}


def test_a_start_whose_placement_cannot_be_read_is_refused_unrun(monkeypatch):
    settings = {placement.COMPUTERS_KEY: "{not json", placement.NEW_SESSIONS_KEY: ""}
    monkeypatch.setattr(placement, "_read", lambda _settings, key: settings.get(key))
    options = {"computer": None}
    snapshot, refused = placement.place_start(SimpleNamespace(project_id="p1"), _snapshot(SESSION), options)
    assert snapshot is None and "computer" not in options
    assert "computer_invalid" in str(refused) and "placement_unreadable" in str(refused)


def test_a_pr_era_route_engine_moves_beside_the_roster_on_the_next_write():
    roster = {"enabled": True, "items": [
        {"subagent_id": "remote", "recommended_use": "x", "access": "full",
         "route": {**SESSION, "engine": "vps", "workspace": "/srv/p"}},
        {"subagent_id": "named", "recommended_use": "y", "access": "full", "route": {**SESSION, "engine": "vps"}},
        {"subagent_id": "plain", "recommended_use": "z", "access": "full", "route": dict(SESSION)},
        {"subagent_id": "model", "recommended_use": "m", "route": {"kind": "api_model",
                                                                   "target_id": "claudexor@vps::codex=gpt-6"}}]}
    settings = {"OUROBOROS_SUBAGENTS": json.dumps(roster), placement.COMPUTERS_KEY: '{"named": "local"}'}
    sent = dict(settings)
    assert placement.carry_legacy_computers(sent, {}) is True  # a write's own remote target is not moved quietly
    assert placement.remote_route_error(sent).startswith("OUROBOROS_SUBAGENTS: agent 'model'")
    assert placement.carry_legacy_computers(settings, dict(settings)) is True  # the stored PR-era file is migrated
    assert json.loads(settings[placement.COMPUTERS_KEY]) == {"model": "vps", "named": "local", "remote": "vps"}
    written = json.loads(settings["OUROBOROS_SUBAGENTS"])
    assert all("engine" not in row["route"] and "workspace" not in row["route"] for row in written["items"])
    assert written["items"][3]["route"]["target_id"] == "claudexor::codex=gpt-6"
    # A write that does not carry the roster still moves what the stored file holds.
    later = {"OUROBOROS_MODEL": "x"}
    assert placement.carry_legacy_computers(later, {"OUROBOROS_SUBAGENTS": json.dumps(roster)}) is True
    assert json.loads(later[placement.COMPUTERS_KEY]) == {"model": "vps", "named": "vps", "remote": "vps"}
    assert "OUROBOROS_SUBAGENTS" not in later
    assert placement.carry_legacy_computers({"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": []})}, {}) is False


def test_joint_agent_save_can_clear_an_embedded_engine_without_losing_other_assignments():
    stored = {"OUROBOROS_SUBAGENTS": {"items": [
        {"subagent_id": "helper", "route": {"engine": "vps", "credential_profile_id": "old-pin"}},
        {"subagent_id": "other", "route": {"engine": "lab"}},
    ]}}
    proposed = {"OUROBOROS_SUBAGENTS": {"items": [
        {"subagent_id": "helper", "route": {"credential_profile_id": "old-pin"}},
        {"subagent_id": "other", "route": {"engine": "lab"}},
    ]}, placement.COMPUTERS_KEY: {"helper": ""}}
    assert placement.carry_legacy_computers(proposed, stored)
    assert json.loads(proposed[placement.COMPUTERS_KEY]) == {"other": "lab"}
    assert proposed["OUROBOROS_SUBAGENTS"]["items"][0]["route"]["credential_profile_id"] == ""
    no_legacy = {placement.COMPUTERS_KEY: {"helper": ""}}
    assert placement.carry_legacy_computers(no_legacy, {})
    assert json.loads(no_legacy[placement.COMPUTERS_KEY]) == {}


def test_the_roster_overlay_is_memory_only_and_reviewers_take_their_own_row(monkeypatch):
    from ouroboros.configured_subagents import configured_subagents_dict
    from ouroboros.reviewer_slot_config import _parse_catalog

    roster = {"enabled": True, "items": [{"subagent_id": "rev", "recommended_use": "review", "access": "readonly",
                                          "review_eligible": True, "route": dict(SESSION)}]}
    settings = {"OUROBOROS_SUBAGENTS": json.dumps(roster), placement.COMPUTERS_KEY: '{"rev": "vps"}',
                placement.NEW_SESSIONS_KEY: "other"}
    seated = _parse_catalog(settings)
    assert seated.items[0].route.engine == "vps"
    assert "engine" not in configured_subagents_dict(seated)["items"][0]["route"]
    plain = _parse_catalog({**settings, placement.COMPUTERS_KEY: "{}"})
    assert plain.items[0].route.engine == ""  # the Settings default never places a reviewer


def test_no_room_level_remains_anywhere_a_placement_is_read():
    """A room keeps its model; where its sessions run is the request's, the agent's or Settings'."""
    from ouroboros import composer_cognition, projects_registry

    assert not hasattr(placement, "room_computer") and not hasattr(composer_cognition, "project_computer_choice")
    assert placement.PLACEMENT_KEYS == (placement.COMPUTERS_KEY, placement.NEW_SESSIONS_KEY)
    assert "computer_choice" not in pathlib.Path(projects_registry.__file__).read_text(encoding="utf-8")


def test_trust_is_bound_to_the_proven_store_and_a_change_takes_nothing_new(monkeypatch):
    from ouroboros import remote_engines
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    row = {"name": "vps", "ssh_host": "a.invalid", "trusted": True}
    key, trust = remote_engines.ENGINE_CONNECTIONS_KEY, remote_engines.TRUST_KEY
    who, other = "SHA256:test-host-key/1000", "SHA256:test-host-key/0"  # the SSH principal: host key and login uid
    settings = {key: [row], trust: json.dumps({"vps": {"store": "store-1", "principal": who}})}
    assert remote_engines.admit_new_work("vps", "store-1", who, settings=settings)["trusted_store"] == "store-1"
    for store, principal in (("store-2", who), ("", who), ("store-1", other), ("store-1", "")):
        with pytest.raises(ClaudexorUnavailable) as refused:
            remote_engines.admit_new_work("vps", store, principal, settings=settings)
        assert refused.value.code == "remote_engine_identity_changed"
    unbound = {key: [row]}  # a PR-era flag without a proven store is no consent
    for loose in (unbound, {key: [row], trust: '{"vps": "store-1"}'}):  # nor a store saved without its principal
        with pytest.raises(ClaudexorUnavailable, match="not trusted"):
            remote_engines.admit_new_work("vps", "store-1", who, settings=loose)
    off = {**settings, key: [{**row, "enabled": False}]}
    with pytest.raises(ClaudexorUnavailable) as refused:
        remote_engines.admit_new_work("vps", "store-1", who, settings=off)
    assert refused.value.code == "remote_engine_disabled"
    # A consent given in the request itself (Add engine's test session) is bound the same way.
    assert remote_engines.admit_new_work("vps", "store-9", who, consent=("store-9", who), settings=unbound)
    for store, principal in (("store-1", who), ("store-9", other)):
        with pytest.raises(ClaudexorUnavailable):
            remote_engines.admit_new_work("vps", store, principal, consent=("store-9", who), settings=unbound)
    # The rows themselves stay the shape an older body reads strictly: the binding lives beside them.
    assert remote_engines.normalize_engine_connections([{**row, "trusted_store": "x"}])[1]


def test_a_save_keeps_trust_only_for_the_store_this_mac_proves(monkeypatch):
    from ouroboros import remote_engines

    who = "SHA256:test-host-key/1000"
    live = {"vps": {"ssh_host": "a.invalid", "engine_home": remote_engines.DEFAULT_ENGINE_HOME, "store": "store-1",
                    "principal": who}}
    monkeypatch.setattr(remote_engines, "published", lambda name: live.get(name))
    row = {"name": "vps", "ssh_host": "a.invalid", "trusted": True}
    key, trust = remote_engines.ENGINE_CONNECTIONS_KEY, remote_engines.TRUST_KEY
    pair = {"store": "store-1", "principal": who}
    body = {key: [dict(row)], trust: {"vps": pair}}
    assert placement.placement_save_error(body, {}) == ("", "")  # proven now: kept
    assert json.loads(body[trust]) == {"vps": pair}
    for asked in ({**pair, "store": "store-2"}, {**pair, "principal": "SHA256:test-host-key/0"}, "store-1"):
        message, code = placement.placement_save_error({key: [dict(row)], trust: {"vps": asked}}, {})
        assert code == "engine_trust_unproven" and "Nothing was saved" in message
    stored = {key: [row], trust: json.dumps({"vps": pair})}
    moved = {key: [{**row, "ssh_host": "b.invalid"}]}  # re-pointed and nothing proven there: refused, never kept
    assert placement.placement_save_error(moved, stored)[1] == "engine_trust_unproven"
    untrusted = {key: [{**row, "trusted": False}]}  # untrusted now: its consent goes with it
    assert placement.placement_save_error(untrusted, stored) == ("", "") and json.loads(untrusted[trust]) == {}
    live.clear()  # the same store already saved for the same address stays without a live tunnel
    same = {key: [dict(row)]}
    assert placement.placement_save_error(same, stored) == ("", "") and json.loads(same[trust]) == {"vps": pair}


def test_a_model_on_another_computer_is_saved_for_main_and_rooms_only():
    assert placement.remote_route_error({"OUROBOROS_MODEL": "claudexor@vps::codex=gpt-6"}) == ""
    assert "OUROBOROS_MODEL_LIGHT" in placement.remote_route_error({"OUROBOROS_MODEL_LIGHT": "claudexor@vps::codex=m"})
    assert placement.remote_route_error({"OUROBOROS_MODEL_FALLBACKS": "openrouter::a/b,claudexor@vps::codex=m"})
    assert placement.remote_route_error({"OUROBOROS_MODEL_LIGHT": "claudexor::codex=m"}) == ""
    body = {"OUROBOROS_MODEL_LIGHT": "claudexor@vps::codex=m"}
    assert placement.placement_save_error(body, {})[1] == "remote_route_role_invalid"


def _fake_cli(tmp_path, answers):
    """A synthetic stand-in for this Mac's Claudexor CLI: prints the JSON set for its subcommand and records argv."""
    import sys as _sys

    script = tmp_path / "claudexor-cli.py"
    record = tmp_path / "cli-calls.jsonl"
    script.write_text(
        "import json, sys\n"
        f"open({str(record)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"answers = {json.dumps(answers)!r}\n"
        "print(json.loads(answers).get(sys.argv[2], ''))\n", encoding="utf-8")
    return [_sys.executable, str(script)], record


def _install_world(tmp_path, monkeypatch, answers):
    from ouroboros import claudexor_runtime, remote_engines
    from ouroboros.gateway import engine_connections as ec

    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "vps", "ssh_host": "build.invalid"}]))
    monkeypatch.setattr(ec, "_SHOWN", {})
    monkeypatch.setattr(ec, "_UNKNOWN_INSTALLS", {})
    monkeypatch.setattr(ec, "_INSTALLING", set())
    command, record = _fake_cli(tmp_path, answers)
    monkeypatch.setattr(claudexor_runtime.ClaudexorRuntimeManager, "resolve_cli_command", lambda self, **kw: list(command))
    monkeypatch.setattr(remote_engines, "check", lambda name, **kw: {"name": name, "ok": False,
                                                                      "code": "remote_engine_not_running", "target": _REACHED})
    return ec, record


_KEYS = [{"type": "ssh-ed25519", "fingerprint": "SHA256:" + "k" * 43}]  # a preflight names host keys, never raw ones
_SERVER_FACTS = {"hostname": "build.invalid", "user": "ouro", "uid": 1000, "home": "/home/ouro", "target": "linux-x64",
                 "hostKeys": _KEYS}
_DIGEST = "c" * 64  # Claudexor's preflight digest: a SHA-256 in hex
_RUNTIME = {"version": "6.4.0", "buildSha": "b", "protocolMajor": 3, "target": "linux-x64",
            "pointer": "6.4.0-aaaaaaaaaaaa-" + "0" * 32}  # unique to its install's own flow
_REACHED = {"user": "ouro", "hostname": "build.invalid", "principal": _KEYS[0]["fingerprint"] + "/1000"}


def _empty(digest=_DIGEST, **extra):
    return json.dumps({"ok": True, "state": "empty", "destination": "build.invalid", "server": _SERVER_FACTS,
                       "digest": digest, "runtime": None, "problem": None,
                       "install": {"version": "6.4.0", "buildSha": "b", "archiveSha256": "a" * 64,
                                   "root": "/home/ouro/.claudexor/remote", "sudo": False}, **extra})


def _installed(runtime=_RUNTIME, server=_SERVER_FACTS):
    return {"ok": True, "state": "installed", "destination": "build.invalid", "server": server, "runtime": runtime,
            "install": None, "digest": None, "problem": None}


def test_install_names_only_the_digest_shown_and_an_unknown_outcome_is_never_sent_again(tmp_path, monkeypatch):
    ec, record = _install_world(tmp_path, monkeypatch, {
        "preflight": _empty(), "install": json.dumps({"ok": False, "code": "install_outcome_unknown", "message": "lost"})})
    assert ec.install_engine("vps", _DIGEST)["code"] == "preflight_changed"  # nothing was shown yet: nothing runs
    seen = ec.preflight("vps")
    assert seen["state"] == "empty" and seen["digest"] == _DIGEST and seen["server"]["user"] == "ouro"
    assert seen["destination"] == "build.invalid" and seen["install"]["sudo"] is False
    assert ec.install_engine("vps", "sha256:" + "d" * 64)["code"] == "preflight_changed"  # not the one shown
    lost = ec.install_engine("vps", _DIGEST)
    assert lost["code"] == "install_outcome_unknown"
    again = ec.install_engine("vps", _DIGEST)  # an unknown outcome is read back, never installed twice
    assert again["code"] == "install_outcome_unknown"
    assert ec.preflight("vps").get("after_unknown") is True  # the read-back says what it reads back
    calls = [json.loads(line) for line in record.read_text().splitlines()]
    assert calls == [["remote", "preflight", "build.invalid", "--json"],
                     ["remote", "install", "build.invalid", "--digest", _DIGEST, "--json"],
                     ["remote", "preflight", "build.invalid", "--json"]]
    assert ec.install_engine("vps", "-x")["code"] == "preflight_changed"  # never a flag


def test_a_success_is_installed_not_running_and_carries_no_daemon_or_token(tmp_path, monkeypatch):
    runtime = {"version": "6.4.0", "buildSha": "b", "protocolMajor": 3, "target": "linux-x64", "pointer": "/p"}
    ec, record = _install_world(tmp_path, monkeypatch, {"preflight": _empty(), "install": json.dumps({
        "ok": True, "outcome": "installed", "destination": "build.invalid", "server": _SERVER_FACTS, "runtime": runtime,
        "daemon": {"bearer": "secret-token"}})})
    ec.preflight("vps")
    done = ec.install_engine("vps", _DIGEST)
    assert done["ok"] is True and done["outcome"] == "installed" and done["runtime"]["version"] == "6.4.0"
    assert done["check"]["code"] == "remote_engine_not_running"  # installed is not an available engine
    assert "daemon" not in done and "secret-token" not in json.dumps(done)
    assert ec.install_engine("vps", _DIGEST)["code"] == "preflight_changed"  # one press per shown check


def _install_then(monkeypatch, result, *, saved_anew=None):
    from ouroboros import remote_engines
    from ouroboros.gateway import engine_connections as ec

    installed = {"ok": True, "outcome": "installed", "destination": "build.invalid", "server": _SERVER_FACTS,
                 "runtime": _RUNTIME}
    _cli_answers(monkeypatch, ec, {"preflight": [json.loads(_empty())], "install": [installed]},
                 [{"name": "vps", "ssh_host": "build.invalid"}])
    cli, asked = ec._cli, []

    def _cli(name, args, wait, **kw):
        if args[0] == "install" and saved_anew is not None:
            monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps(saved_anew))
        return cli(name, args, wait, **kw)

    def _check(name, **kw):
        asked.append(name)
        return dict(result)

    monkeypatch.setattr(ec, "_cli", _cli)
    monkeypatch.setattr(remote_engines, "check", _check)
    ec.preflight("vps")
    return ec.install_engine("vps", _DIGEST), asked


def test_the_check_after_an_install_is_said_with_it_only_from_that_server_and_login(monkeypatch):
    stopped = {"name": "vps", "ok": False, "code": "remote_engine_not_running", "target": _REACHED}
    assert _install_then(monkeypatch, stopped)[0]["check"] == stopped
    running = {"name": "vps", "ok": True, "engine_version": "6.4.0", "target": _REACHED}
    assert _install_then(monkeypatch, running)[0]["check"] == running
    for other in ("SHA256:" + "z" * 43 + "/1000", _KEYS[0]["fingerprint"] + "/0", ""):
        done, asked = _install_then(monkeypatch, {**running, "target": {**_REACHED, "principal": other}})
        assert done["ok"] is True and done["outcome"] == "installed" and asked == ["vps"]
        assert "check" not in done, other
    assert "check" not in _install_then(monkeypatch, {"ok": False, "code": "remote_ssh_failed"})[0]


def test_a_row_saved_anew_while_installing_is_checked_only_by_the_owner(monkeypatch):
    done, asked = _install_then(monkeypatch, {"ok": True, "target": _REACHED},
                                saved_anew=[{"name": "vps", "ssh_host": "other.invalid"}])
    assert done["ok"] is True and done["destination"] == "build.invalid" and "check" not in done
    assert asked == []


def test_the_check_after_an_install_reads_the_snapshot_its_row_was_compared_in(monkeypatch):
    from ouroboros import remote_engines
    from ouroboros.gateway import engine_connections as ec

    row = {"name": "vps", "ssh_host": "build.invalid", "engine_home": "/srv/first"}
    installed = {"ok": True, "outcome": "installed", "destination": "build.invalid", "server": _SERVER_FACTS,
                 "runtime": _RUNTIME}
    _cli_answers(monkeypatch, ec, {"preflight": [json.loads(_empty())], "install": [installed]}, [row])

    def _check(name, *, settings=None):
        monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{**row, "engine_home": "/srv/second"}]))
        assert remote_engines.engine_connection(name, settings, new_work=False)["engine_home"] == "/srv/first"
        return {"name": name, "ok": False, "code": "remote_engine_not_running", "target": _REACHED}

    monkeypatch.setattr(remote_engines, "check", _check)
    ec.preflight("vps")
    assert ec.install_engine("vps", _DIGEST)["check"]["target"] == _REACHED


def test_an_install_answer_that_is_not_its_json_is_unknown_not_failed(tmp_path, monkeypatch):
    ec, _record = _install_world(tmp_path, monkeypatch, {"preflight": _empty(), "install": "Segmentation fault"})
    ec.preflight("vps")
    assert ec.install_engine("vps", _DIGEST)["code"] == "install_outcome_unknown"


def _calls(record):
    return [json.loads(line) for line in record.read_text().splitlines()]


def test_a_refusal_passes_on_only_what_claudexor_proved_and_is_never_resent(tmp_path, monkeypatch):
    ec, record = _install_world(tmp_path, monkeypatch, {"preflight": _empty(), "install": json.dumps({
        "ok": False, "code": "install_in_progress", "message": "another install holds the install lock; this install "
        "activated nothing", "context": {"step": "install", "activated": False, "reason": "locked", "stderr": "x"}})})
    ec.preflight("vps")
    cut = ec.install_engine("vps", _DIGEST)
    assert cut["code"] == "install_in_progress" and cut["context"] == {"step": "install", "activated": False}
    assert ec.install_engine("vps", _DIGEST)["code"] == "preflight_changed"  # spent: a new read comes first
    assert [call[1] for call in _calls(record)] == ["preflight", "install"]
    assert "after_unknown" not in ec.preflight("vps")  # it activated nothing: no unknown install to read back


def test_a_read_back_proves_an_unknown_install_only_by_its_own_server_and_runtime(monkeypatch):
    """Claudexor's PROVE: only exactly its context.server (keys, user, uid, home) and context.runtime, pointer
    included, shows that install completed; the same version at the same address, other keys or a failed read never
    do, and a failed read says it confirmed nothing."""
    from ouroboros.gateway import engine_connections as ec

    lost = {"ok": False, "code": "install_outcome_unknown", "message": "the result of the verify step is unknown",
            "context": {"step": "verify", "pointer": _RUNTIME["pointer"], "activated": True, "reread": "reset",
                        "server": _SERVER_FACTS, "runtime": _RUNTIME}}
    other_keys = {**_SERVER_FACTS, "hostKeys": [{"type": "ssh-ed25519", "fingerprint": "SHA256:" + "z" * 43}]}
    with_raw_key = {**_SERVER_FACTS, "hostKeys": [{**_KEYS[0], "blob": "AAAA-raw-key"}]}
    answers = {"install": [lost], "preflight": [
        json.loads(_empty()), _installed({**_RUNTIME, "pointer": "6.4.0-aaaaaaaaaaaa-" + "f" * 32}),
        {"ok": False, "code": "ssh_unavailable", "message": "connection reset"}, _installed(server=other_keys),
        _installed(server=with_raw_key), _installed()]}
    calls = _cli_answers(monkeypatch, ec, answers, [{"name": "vps", "ssh_host": "build.invalid"}])
    ec.preflight("vps")
    said = ec.install_engine("vps", _DIGEST)
    assert said["code"] == "install_outcome_unknown" and said["context"] == {"step": "verify", "activated": True}
    assert ec.install_engine("vps", _DIGEST)["code"] == "install_outcome_unknown"  # never sent a second time
    same_version = ec.preflight("vps")  # the same version at the same address, under another install's pointer
    assert (same_version["read_back"], same_version["after_activated"]) == ("unproven", True)
    failed = ec.preflight("vps")
    assert (failed["ok"], failed["after_unknown"], failed["read_back"]) == (False, True, "unread")
    assert ec.preflight("vps")["read_back"] == "unproven"  # another server's keys behind the same address
    proven = ec.preflight("vps")
    assert proven["read_back"] == "completed" and proven["server"]["hostKeys"] == _KEYS
    assert "AAAA-raw-key" not in json.dumps(proven)
    assert "after_unknown" not in ec.preflight("vps")  # proven: nothing is left unknown
    assert [call[0] for call in calls] == ["preflight", "install", *["preflight"] * 5]


def test_a_lost_cli_answer_is_unknown_not_a_failure(tmp_path, monkeypatch):
    ec, _record = _install_world(tmp_path, monkeypatch, {"preflight": _empty(), "install": ""})  # prints nothing
    ec.preflight("vps")
    lost = ec.install_engine("vps", _DIGEST)
    assert lost["code"] == "install_outcome_unknown" and "context" not in lost


def _cli_answers(monkeypatch, ec, answers, rows):
    """In-process stand-in for the CLI (no process): each call answers the next dict set for its subcommand."""
    from ouroboros import remote_engines

    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps(rows))
    for table in ("_SHOWN", "_UNKNOWN_INSTALLS"):
        monkeypatch.setattr(ec, table, {})
    monkeypatch.setattr(ec, "_INSTALLING", set())
    calls = []
    monkeypatch.setattr(ec, "_cli", lambda name, args, wait, **kw: (calls.append(list(args)), answers[args[0]].pop(0))[1])
    return calls


@pytest.mark.parametrize("hole", ["hostname", "user", "hostKeys", "version"])
def test_install_is_offered_only_with_the_facts_it_shows_as_its_basis(monkeypatch, hole):
    from ouroboros.gateway import engine_connections as ec

    body = json.loads(_empty())
    (body["install"] if hole == "version" else body["server"]).pop(hole)
    calls = _cli_answers(monkeypatch, ec, {"preflight": [body]}, [{"name": "vps", "ssh_host": "build.invalid"}])
    read = ec.preflight("vps")
    assert read["ok"] is False and read["code"] == "install_answer_unreadable" and "nothing to confirm" in read["message"]
    assert ec.install_engine("vps", _DIGEST)["code"] == "preflight_changed"  # nothing shown, nothing to press
    assert [call[0] for call in calls] == ["preflight"]


def test_an_unknown_install_belongs_to_its_destination_not_the_row_name(monkeypatch):
    from ouroboros import remote_engines
    from ouroboros.gateway import engine_connections as ec

    lost = {"ok": False, "code": "install_outcome_unknown", "message": "", "context": {"activated": True}}
    answers = {"preflight": [json.loads(_empty()), json.loads(_empty()), json.loads(_empty())], "install": [lost]}
    _cli_answers(monkeypatch, ec, answers, [{"name": "vps", "ssh_host": "build.invalid"}])
    ec.preflight("vps")
    assert ec.install_engine("vps", _DIGEST)["context"]["activated"] is True
    # The same row re-pointed to another server: that earlier activation is not this server's fact.
    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "vps", "ssh_host": "other.invalid"}]))
    elsewhere = ec.preflight("vps")
    assert "after_unknown" not in elsewhere and "after_activated" not in elsewhere
    # Renamed, still pointing at the first server: the fact stays with it.
    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "box", "ssh_host": "build.invalid"}]))
    back = ec.preflight("box")
    assert back["after_unknown"] is True and back["after_activated"] is True


def test_an_empty_preflight_without_a_digest_or_without_sudo_false_installs_nothing(tmp_path, monkeypatch):
    ec, _record = _install_world(tmp_path, monkeypatch, {"preflight": _empty(digest="")})
    assert ec.preflight("vps")["code"] == "install_answer_unreadable"
    body = json.loads(_empty())
    body["install"]["sudo"] = True
    ec, _record = _install_world(tmp_path, monkeypatch, {"preflight": json.dumps(body)})
    assert ec.preflight("vps")["code"] == "install_answer_unreadable"
    assert ec.install_engine("vps", _DIGEST)["code"] == "preflight_changed"


def _offline_preparation(monkeypatch) -> list:
    """This Mac has no Claudexor CLI and preparing one fails as it does offline; the presses that tried are counted."""
    from ouroboros import claudexor_runtime

    prepared = []

    def offline(self):
        prepared.append(1)
        raise claudexor_runtime.ClaudexorRuntimeError("runtime_download_failed", "offline: the release host is unreachable")

    monkeypatch.setattr(claudexor_runtime.ClaudexorRuntimeManager, "resolve_cli_command", lambda self, **kw: [])
    monkeypatch.setattr(claudexor_runtime.ClaudexorRuntimeManager, "ensure", offline)
    return prepared


def test_a_missing_install_command_is_never_a_success(tmp_path, monkeypatch):
    from ouroboros import claudexor_runtime, remote_engines
    from ouroboros.gateway import engine_connections as ec

    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "vps", "ssh_host": "build.invalid"}]))
    _offline_preparation(monkeypatch)
    assert ec.preflight("vps")["code"] == "engine_install_unavailable"
    command, _record = _fake_cli(tmp_path, {})  # an older CLI: prints nothing a preflight reads
    monkeypatch.setattr(claudexor_runtime.ClaudexorRuntimeManager, "resolve_cli_command", lambda self, **kw: list(command))
    unread = ec.preflight("vps")
    assert unread["ok"] is False and unread["code"] in ("engine_install_unavailable", "install_answer_unreadable")


def test_a_missing_local_command_is_prepared_by_the_press_and_a_failure_says_what_failed(monkeypatch):
    """Check is an explicit owner action: a missing CLI is prepared by the press itself (the runtime manager's
    ``ensure``), never by a detour through Accounts; a preparation that fails is the press's typed refusal naming what
    failed and the way that remains, and nothing runs on the server."""
    from ouroboros import remote_engines
    from ouroboros.gateway import engine_connections as ec

    monkeypatch.setenv(remote_engines.ENGINE_CONNECTIONS_KEY, json.dumps([{"name": "vps", "ssh_host": "build.invalid"}]))
    prepared = _offline_preparation(monkeypatch)
    monkeypatch.setattr(ec, "_SHOWN", {})
    monkeypatch.setattr(ec, "_UNKNOWN_INSTALLS", {})
    monkeypatch.setattr(remote_engines, "run_tracked", lambda *a, **kw: pytest.fail("an unprepared command runs nothing"))

    result = ec.preflight("vps")
    assert result["ok"] is False and result["code"] == "engine_install_unavailable" and prepared == [1]
    assert "runtime_download_failed: offline: the release host is unreachable" in result["message"]
    assert "Nothing was run on the server" in result["message"]
    assert "install Claudexor separately on the server" in result["message"]
    assert "Check accounts" not in result["message"] and "Accounts and keys" not in result["message"]
