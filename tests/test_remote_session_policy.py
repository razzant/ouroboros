"""Per-engine startup preference for new ordinary remote agent sessions (``OUROBOROS_ENGINE_SESSION_POLICIES``).

Covers validation, per-engine fail-closed reads with malformed sibling preservation, pruning on engine removal,
repoint, or trust loss/rebind, strict scope (only fresh ordinary non-continuation delegates), single admitted config
read, anchored original authority bounds (late prep / spent bound), honest requested-vs-engine-confirmed startup
policy, renewal, per-session overrides, Stop/Panic, connection test probes, and continuations.
"""

from __future__ import annotations

import json
import subprocess
import time

import pytest

from ouroboros import remote_deadline as deadline
from ouroboros import remote_session_policy as policy_mod
from tests._remote_engine_stand import PRINCIPAL, STORE

pytest_plugins = ("tests._remote_engine_stand",)


# --- Pure normalization, fail-closed reads, and clamping -----------------------------------------------------------

def _subject(ssh_host="ops@box1", engine_home="~/.claudexor/v3", store=STORE, principal=PRINCIPAL):
    return {"ssh_host": ssh_host, "engine_home": engine_home, "store": store, "principal": principal}


def _host_subject(host):
    return _subject(ssh_host="ouroboros@vds", engine_home=str(host.engine_home), store=STORE, principal=PRINCIPAL)


def test_normalize_engine_session_policies_validates_bounds_subject_and_omits_default_stop():
    subj = _subject()
    assert policy_mod.normalize_engine_session_policies(None) == ({}, "{}", "")
    assert policy_mod.normalize_engine_session_policies("") == ({}, "{}", "")
    assert policy_mod.normalize_engine_session_policies('{"vps": {"policy": "stop"}}') == ({}, "{}", "")
    mapping, text, err = policy_mod.normalize_engine_session_policies(
        {"vps": {"policy": "finish_until", "duration_sec": 28800, "subject": subj}, "lab": {"policy": "stop"}})
    assert err == ""
    assert mapping == {"vps": {"policy": "finish_until", "duration_sec": 28800, "subject": subj}}
    assert json.loads(text) == mapping
    for bad, needle in (
        ("not-json", "JSON object"),
        ([], "must be an object"),
        ({"default": {"policy": "finish_until", "duration_sec": 7200, "subject": subj}}, "not an engine connection name"),
        ({"local": {"policy": "finish_until", "duration_sec": 7200, "subject": subj}}, "not an engine connection name"),
        ({"vps": "finish_until"}, "must be an object"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": subj, "extra": 1}}, "unknown field(s) extra"),
        ({"vps": {"policy": "stop", "duration_sec": 7200}}, "only with policy 'finish_until'"),
        ({"vps": {"policy": "stop", "subject": subj}}, "only with policy 'finish_until'"),
        ({"vps": {"policy": "unlimited"}}, "must be 'stop' or 'finish_until'"),
        ({"vps": {"policy": "finish_until", "duration_sec": True, "subject": subj}}, "whole seconds"),
        ({"vps": {"policy": "finish_until", "duration_sec": 900, "subject": subj}}, "from 1800 to 86400"),
        ({"vps": {"policy": "finish_until", "duration_sec": 86401, "subject": subj}}, "from 1800 to 86400"),
        ({"vps": {"policy": "finish_until", "subject": subj}}, "from 1800 to 86400"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200}}, "subject must name"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": {"ssh_host": "ops@box1"}}}, "subject must name"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": {**subj, "extra": "x"}}}, "subject must name"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": {**subj, "ssh_host": "-oBad=1"}}}, "subject must name"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": {**subj, "engine_home": "relative/path"}}}, "subject must name"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": {**subj, "store": ""}}}, "subject must name"),
        ({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": {**subj, "principal": "bad space"}}}, "subject must name"),
    ):
        found, canonical, error = policy_mod.normalize_engine_session_policies(bad)
        assert found == {} and canonical == "{}" and needle in error, (bad, error)


def test_per_engine_reads_isolate_malformed_sibling_enforce_subject_and_clamp_to_bound():
    subj = _subject()
    other_subj = _subject(ssh_host="ops@box2")
    assert policy_mod.engine_session_policies({policy_mod.SESSION_POLICIES_KEY: "{broken"}) == {}
    assert policy_mod.startup_policy_for("vps", {policy_mod.SESSION_POLICIES_KEY: "{broken"}, subject=subj) == {
        "policy": "stop", "duration_sec": None}
    mixed = {
        "OUROBOROS_ENGINE_CONNECTIONS": [{"name": "vps", "ssh_host": "ops@box1", "trusted": True}],
        "OUROBOROS_ENGINE_TRUST": json.dumps({"vps": {"store": STORE, "principal": PRINCIPAL}}),
        policy_mod.SESSION_POLICIES_KEY: json.dumps({
            "vps": {"policy": "finish_until", "duration_sec": 28800, "subject": subj},
            "unbound": {"policy": "finish_until", "duration_sec": 28800},
            "broken": {"policy": "finish_until", "duration_sec": 900, "subject": subj},
            "weird": "not-an-object",
        }),
    }
    assert policy_mod.engine_session_policies(mixed) == {
        "vps": {"policy": "finish_until", "duration_sec": 28800, "subject": subj}}
    assert policy_mod.startup_policy_for("vps", mixed) == {
        "policy": "finish_until", "duration_sec": 28800, "subject": subj}
    assert policy_mod.startup_policy_for("vps", mixed, subject=other_subj) == {"policy": "stop", "duration_sec": None}
    assert policy_mod.startup_policy_for("unbound", mixed, subject=subj) == {"policy": "stop", "duration_sec": None}
    assert policy_mod.startup_policy_for("broken", mixed, subject=subj) == {"policy": "stop", "duration_sec": None}
    assert policy_mod.startup_policy_for("weird", mixed, subject=subj) == {"policy": "stop", "duration_sec": None}
    # Without matching saved connection/trust (unknown recipient), startup_policy_for fails closed to stop.
    assert policy_mod.startup_policy_for("vps", {policy_mod.SESSION_POLICIES_KEY: mixed[policy_mod.SESSION_POLICIES_KEY]}) == {
        "policy": "stop", "duration_sec": None}

    now = 1_700_000_000.0
    admitted = {"policy": "finish_until", "duration_sec": 28800, "subject": subj}
    assert policy_mod.resolve_start_policy(admitted, bound_at=None, now=now, subject=subj) == ("finish_until", now + 28800.0)
    assert policy_mod.resolve_start_policy(admitted, bound_at=now + 3600.0, now=now, subject=subj) == ("finish_until", now + 3600.0)
    assert policy_mod.resolve_start_policy(admitted, bound_at=now + 90000.0, now=now, subject=subj) == ("finish_until", now + 28800.0)
    # Missing grant subject, missing target subject, or any single subject field mismatch fails closed to stop.
    assert policy_mod.resolve_start_policy({"policy": "finish_until", "duration_sec": 28800}, bound_at=None, now=now, subject=subj) == ("stop", None)
    assert policy_mod.resolve_start_policy(admitted, bound_at=None, now=now, subject=None) == ("stop", None)
    for field, wrong in (("ssh_host", "ops@other"), ("engine_home", "/srv/other"), ("store", "store-other"), ("principal", "SHA256:other/1000")):
        assert policy_mod.resolve_start_policy(admitted, bound_at=None, now=now, subject={**subj, field: wrong}) == ("stop", None), field
    assert policy_mod.resolve_start_policy(None, bound_at=None, now=now, subject=subj) == ("stop", None)
    assert policy_mod.resolve_start_policy({"policy": "stop", "duration_sec": None}, bound_at=None, now=now, subject=subj) == (
        "stop", None)


def test_placement_save_validates_prunes_trust_changes_subject_mismatch_and_preserves_malformed_sibling(monkeypatch):
    from ouroboros import remote_engines
    from ouroboros.remote_placement import placement_save_error

    row = {"name": "vps", "ssh_host": "ops@box1", "engine_home": "~/.claudexor/v3", "trusted": True}
    sib = {"name": "lab", "ssh_host": "ops@lab", "engine_home": "~/.claudexor/v3", "trusted": True}
    vps_subj = _subject(ssh_host="ops@box1", engine_home="~/.claudexor/v3", store=STORE, principal=PRINCIPAL)
    trust = json.dumps({"vps": {"store": STORE, "principal": PRINCIPAL},
                        "lab": {"store": "store-lab", "principal": PRINCIPAL}})
    saved_policy = json.dumps({"vps": {"policy": "finish_until", "duration_sec": 14400, "subject": vps_subj}})
    stored = {"OUROBOROS_ENGINE_CONNECTIONS": [row, sib], "OUROBOROS_ENGINE_TRUST": trust,
              policy_mod.SESSION_POLICIES_KEY: saved_policy}

    # Explicit save for trusted engine with exact matching subject succeeds and canonicalizes.
    body = {policy_mod.SESSION_POLICIES_KEY: json.dumps({"vps": {"policy": "finish_until", "duration_sec": 28800, "subject": vps_subj}})}
    assert placement_save_error(body, stored) == ("", "")
    assert json.loads(body[policy_mod.SESSION_POLICIES_KEY]) == {
        "vps": {"policy": "finish_until", "duration_sec": 28800, "subject": vps_subj}}

    # Explicit save without subject or with stale/mismatched subject refuses.
    no_subj = {policy_mod.SESSION_POLICIES_KEY: json.dumps({"vps": {"policy": "finish_until", "duration_sec": 7200}})}
    msg, code = placement_save_error(no_subj, stored)
    assert code == "engine_session_policies_invalid" and "subject" in msg
    wrong_subj = {policy_mod.SESSION_POLICIES_KEY: json.dumps({
        "vps": {"policy": "finish_until", "duration_sec": 7200, "subject": {**vps_subj, "store": "store-other"}}})}
    msg, code = placement_save_error(wrong_subj, stored)
    assert code == "engine_session_policies_invalid" and "does not match" in msg

    # Explicit save naming an unconfigured engine refuses.
    bad_body = {policy_mod.SESSION_POLICIES_KEY: json.dumps({"ghost": {"policy": "finish_until", "duration_sec": 7200, "subject": vps_subj}})}
    msg, code = placement_save_error(bad_body, stored)
    assert code == "engine_session_policies_invalid" and "ghost" in msg

    # Explicit opt-in on an untrusted engine refuses.
    untrusted_stored = {**stored, "OUROBOROS_ENGINE_CONNECTIONS": [{**row, "trusted": False}, sib],
                        policy_mod.SESSION_POLICIES_KEY: "{}"}
    untrusted_body = {policy_mod.SESSION_POLICIES_KEY: json.dumps({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": vps_subj}})}
    msg, code = placement_save_error(untrusted_body, untrusted_stored)
    assert code == "engine_session_policies_invalid" and "trust" in msg.lower()

    # Label-only or enabled toggle keeps the saved policy without rewriting unnecessarily.
    rename_body = {"OUROBOROS_ENGINE_CONNECTIONS": [{**row, "label": "Renamed", "enabled": False}, sib]}
    assert placement_save_error(rename_body, stored) == ("", "")
    assert policy_mod.SESSION_POLICIES_KEY not in rename_body

    # Removing the engine prunes its policy.
    remove_body = {"OUROBOROS_ENGINE_CONNECTIONS": [sib]}
    assert placement_save_error(remove_body, stored) == ("", "")
    assert remove_body[policy_mod.SESSION_POLICIES_KEY] == "{}"

    # Re-pointing ssh_host or engine_home resets the opt-in back to default short leash.
    for moved in ({**row, "ssh_host": "ops@box2", "trusted": False},
                  {**row, "engine_home": "/srv/other-home", "trusted": False}):
        repoint_body = {"OUROBOROS_ENGINE_CONNECTIONS": [moved, sib]}
        assert placement_save_error(repoint_body, stored) == ("", "")
        assert repoint_body[policy_mod.SESSION_POLICIES_KEY] == "{}"

    # Clearing trust or re-establishing trust with another (store, principal) clears prior opt-in and never reattaches.
    clear_trust = {"OUROBOROS_ENGINE_CONNECTIONS": [{**row, "trusted": False}, sib]}
    assert placement_save_error(clear_trust, stored) == ("", "")
    assert clear_trust[policy_mod.SESSION_POLICIES_KEY] == "{}"

    drop_pair = {"OUROBOROS_ENGINE_TRUST": json.dumps({"lab": {"store": "store-lab", "principal": PRINCIPAL}})}
    assert placement_save_error(drop_pair, stored) == ("", "")
    assert drop_pair[policy_mod.SESSION_POLICIES_KEY] == "{}"

    monkeypatch.setattr(remote_engines, "published", lambda n: (
        {"ssh_host": "ops@box1", "engine_home": "~/.claudexor/v3", "store": "store-other-2", "principal": PRINCIPAL}
        if n == "vps" else None))
    rebound_store = {"OUROBOROS_ENGINE_TRUST": json.dumps({
        "vps": {"store": "store-other-2", "principal": PRINCIPAL},
        "lab": {"store": "store-lab", "principal": PRINCIPAL},
    })}
    assert placement_save_error(rebound_store, stored) == ("", "")
    assert rebound_store[policy_mod.SESSION_POLICIES_KEY] == "{}"

    monkeypatch.setattr(remote_engines, "published", lambda n: (
        {"ssh_host": "ops@box1", "engine_home": "~/.claudexor/v3", "store": STORE, "principal": "SHA256:otherkey/1000"}
        if n == "vps" else None))
    rebound_principal = {"OUROBOROS_ENGINE_TRUST": json.dumps({
        "vps": {"store": STORE, "principal": "SHA256:otherkey/1000"},
        "lab": {"store": "store-lab", "principal": PRINCIPAL},
    })}
    assert placement_save_error(rebound_principal, stored) == ("", "")
    assert rebound_principal[policy_mod.SESSION_POLICIES_KEY] == "{}"

    # A rolled-back/out-of-band stored policy whose subject no longer matches the row is pruned on the next save.
    stale_stored = {**stored, policy_mod.SESSION_POLICIES_KEY: json.dumps({
        "vps": {"policy": "finish_until", "duration_sec": 14400, "subject": {**vps_subj, "ssh_host": "ops@old-box"}}})}
    nudge = {"OUROBOROS_ENGINE_CONNECTIONS": [{**row, "label": "Nudge"}, sib]}
    assert placement_save_error(nudge, stale_stored) == ("", "")
    assert nudge[policy_mod.SESSION_POLICIES_KEY] == "{}"

    # Malformed sibling entry does not block saving another engine and is preserved untouched.
    corrupt_sib = json.dumps({"vps": {"policy": "finish_until", "duration_sec": 7200, "subject": vps_subj}, "lab": "corrupt-sibling"})
    stored_with_sib = {**stored, policy_mod.SESSION_POLICIES_KEY: corrupt_sib}
    update_vps = {policy_mod.SESSION_POLICIES_KEY: json.dumps({
        "vps": {"policy": "finish_until", "duration_sec": 14400, "subject": vps_subj}, "lab": "corrupt-sibling"})}
    assert placement_save_error(update_vps, stored_with_sib) == ("", "")
    assert json.loads(update_vps[policy_mod.SESSION_POLICIES_KEY]) == {
        "vps": {"policy": "finish_until", "duration_sec": 14400, "subject": vps_subj}, "lab": "corrupt-sibling"}

    # Restored (unset) settings still validate remote routes, prune policies when trust is unset, and do not
    # re-populate OUROBOROS_ENGINE_SESSION_POLICIES when that key itself is being unset.
    unset_trust: dict = {}
    assert placement_save_error(unset_trust, stored, restored={"OUROBOROS_ENGINE_TRUST": "{}"}) == ("", "")
    assert unset_trust[policy_mod.SESSION_POLICIES_KEY] == "{}"

    unset_both: dict = {}
    assert placement_save_error(
        unset_both, stored, restored={"OUROBOROS_ENGINE_TRUST": "{}", policy_mod.SESSION_POLICIES_KEY: "{}"}
    ) == ("", "")
    assert policy_mod.SESSION_POLICIES_KEY not in unset_both

    restored_route: dict = {}
    msg, code = placement_save_error(
        restored_route, stored, restored={"OUROBOROS_MODEL_LIGHT": "claudexor@vps::claude=sonnet"}
    )
    assert code == "remote_route_role_invalid" and msg


# --- Remote engine stand integration -------------------------------------------------------------------------------

@pytest.fixture
def _own_records(tmp_path, monkeypatch):
    from ouroboros import config

    folder = tmp_path / "permissions"
    monkeypatch.setattr(deadline, "_dir", lambda root=None: folder)
    monkeypatch.setattr(deadline, "_panicked", lambda root=None: (tmp_path / "panic_stop.flag").exists())
    monkeypatch.setattr(deadline, "RECHECK_SEC", 0.0)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _copy(tmp_path, name="copy"):
    copy = tmp_path / "local" / name
    copy.mkdir(parents=True)
    _git(copy.parent, "init", "-q", str(copy))
    (copy / "a.txt").write_text("alpha\n")
    _git(copy, "add", "-A")
    _git(copy, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    return copy


def _start(tmp_path, key="inv-p", copy_name=None, *, allow_silent_finish=False, bound_at=None,
           recovering=False, **extra):
    from ouroboros import execution_domain as domain

    gateway = domain.native_gateway(engine="vps")
    try:
        handle = gateway.start_run({"prompt": "p", "instructions": "i", "harnesses": ["codex"],
                                    "scope": {"kind": "project", "root": str(_copy(tmp_path, copy_name or key))},
                                    **extra}, idempotency_key=key, recovering=recovering,
                                   allow_silent_finish=allow_silent_finish, bound_at=bound_at)
        return gateway, handle
    finally:
        gateway.close()


def _posts(host):
    return [call for call in host.state["calls"] if call["path"] == "/v2/runs" and call["method"] == "POST"]


def _gateway_for(_record):
    from ouroboros import execution_domain as domain

    return domain.native_gateway(engine="vps")


def _set_engine_policy(monkeypatch, mapping):
    raw = json.dumps(mapping)
    monkeypatch.setattr(policy_mod, "_read", lambda settings=None: raw if settings is None else settings.get(
        policy_mod.SESSION_POLICIES_KEY))


def test_engine_opt_in_applies_only_to_explicit_fresh_ordinary_starts_and_keeps_it_on_renewal(
        host, tmp_path, _own_records, monkeypatch):
    from ouroboros import remote_engines

    subj = _host_subject(host)
    _set_engine_policy(monkeypatch, {"vps": {"policy": "finish_until", "duration_sec": 28800, "subject": subj}})
    assert remote_engines.status()[0]["session_policy"] == {
        "policy": "finish_until", "duration_sec": 28800, "subject": subj}

    # Default start_run (reviews, helper calls, other callers without allow_silent_finish=True) stays short.
    before_default = time.time()
    _start(tmp_path, key="inv-default-short")
    default_rec = deadline.read("inv-default-short")
    assert default_rec["policy"] == deadline.POLICY_STOP and default_rec["finish_until"] is None
    assert deadline._epoch(_posts(host)[0]["body"]["deadline"]["at"]) <= before_default + deadline.PERIOD_SEC + 30

    # Explicit fresh ordinary delegate start uses the admitted row's session_policy once and confirms on receipt.
    real_admit = remote_engines.RemoteEngineGateway.admit_new

    def change_preference_after_admission(gateway):
        admitted = real_admit(gateway)
        # A fresh read during permission creation would now yield stop. The actual launch
        # must use the earlier row that proved this recipient; prior setup reads are irrelevant.
        _set_engine_policy(monkeypatch, {})
        return admitted

    monkeypatch.setattr(remote_engines.RemoteEngineGateway, "admit_new", change_preference_after_admission)
    before = time.time()
    _gw, _handle = _start(tmp_path, key="inv-optin", allow_silent_finish=True)
    post = _posts(host)[-1]
    assert "allow_silent_finish" not in post["body"] and "bound_at" not in post["body"]
    record = deadline.read("inv-optin")
    assert record["policy"] == deadline.POLICY_FINISH
    assert "startup_policy" not in record
    assert before + 28790 <= record["finish_until"] <= time.time() + 28805
    assert record["bound_at"] is None
    at = deadline._epoch(post["body"]["deadline"]["at"])
    assert before + 28750 <= at <= time.time() + 28805
    view = deadline.view(record)
    assert view["policy"] == deadline.POLICY_FINISH and view["confirmed"] is True and view["change"] is None
    assert before + 28750 <= view["ends_at"] <= record["finish_until"] + 1

    # Renewal while awake keeps the opted-in finite deadline without sending a PATCH or shortening back to 15 min.
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for).get("inv-optin") == "kept"
    renewed = {change["run"] for change in host.state.get("deadline_sets", [])}
    assert record["run_id"] not in renewed and default_rec["run_id"] in renewed

    # Per-session override back to short leash still works immediately.
    short = deadline.change_policy("inv-optin", deadline.POLICY_STOP, gateway_for=_gateway_for)
    assert short["outcome"] == "set" and short["view"]["policy"] == deadline.POLICY_STOP
    assert short["view"]["ends_at"] < time.time() + deadline.PERIOD_SEC + 30


def test_engine_opt_in_anchors_bound_at_clamps_late_prep_and_freezes_per_invocation(
        host, tmp_path, _own_records, monkeypatch):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    _set_engine_policy(monkeypatch, {"vps": {"policy": "finish_until", "duration_sec": 28800,
                                             "subject": _host_subject(host)}})
    # Anchored bound_at reflects prep/wait already consumed from the original maxSeconds ceiling.
    anchored = time.time() + 1200.0
    _gw, _handle = _start(tmp_path, key="inv-clamped", allow_silent_finish=True, maxSeconds=1800, bound_at=anchored)
    record = deadline.read("inv-clamped")
    assert record["policy"] == deadline.POLICY_FINISH
    assert record["bound_at"] == pytest.approx(anchored, abs=0.5)
    assert record["finish_until"] == pytest.approx(anchored, abs=0.5)
    assert deadline.view(record)["ends_at"] <= anchored + 1.0

    # A spent anchored bound_at refuses unsent before staging or posting anything.
    posts_before = len(_posts(host))
    with pytest.raises(ClaudexorUnavailable) as spent:
        _start(tmp_path, key="inv-spent", allow_silent_finish=True, maxSeconds=1800, bound_at=time.time() - 5.0)
    assert spent.value.code == "remote_deadline_already_reached"
    assert len(_posts(host)) == posts_before

    # Changing the engine preference back to stop does NOT alter the active session; a NEW session uses stop.
    _set_engine_policy(monkeypatch, {})
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-clamped": "kept"}
    assert deadline.read("inv-clamped")["policy"] == deadline.POLICY_FINISH

    _start(tmp_path, key="inv-short-after", allow_silent_finish=True)
    after = deadline.read("inv-short-after")
    assert after["policy"] == deadline.POLICY_STOP and after["finish_until"] is None

    # Already-posted invocation is never resent under its key.
    with pytest.raises(ClaudexorUnavailable) as replay:
        _start(tmp_path, key="inv-clamped", copy_name="inv-clamped-2", allow_silent_finish=True)
    assert replay.value.code == "remote_start_not_replayed"


def test_unsent_retry_keeps_frozen_startup_policy_and_rejects_unbound_or_mismatched_subject(
        host, tmp_path, _own_records, monkeypatch):
    from ouroboros import execution_domain as domain

    subj = _host_subject(host)
    gw = domain.native_gateway(engine="vps")
    try:
        req = {"prompt": "p", "instructions": "i", "harnesses": ["codex"],
               "scope": {"kind": "project", "root": str(_copy(tmp_path, "retry"))}}
        deadline.start_deadline(gw, req, "inv-retry",
                                startup_policy={"policy": "finish_until", "duration_sec": 14400, "subject": subj})
        frozen = deadline.read("inv-retry")
        assert frozen["policy"] == deadline.POLICY_STOP and frozen["finish_until"] is None
        assert frozen["startup_policy"] == deadline.POLICY_FINISH and frozen["startup_finish_until"] is not None
        # Preference changes before an unsent retry of the same invocation: frozen startup request is preserved.
        deadline.start_deadline(gw, req, "inv-retry", startup_policy={"policy": "stop", "duration_sec": None})
        again = deadline.read("inv-retry")
        assert again["startup_policy"] == deadline.POLICY_FINISH
        assert again["startup_finish_until"] == frozen["startup_finish_until"]

        # Unbound or mismatched startup_policy subject fails closed to short default at start_deadline.
        deadline.start_deadline(gw, req, "inv-no-subj",
                                startup_policy={"policy": "finish_until", "duration_sec": 14400})
        assert "startup_policy" not in deadline.read("inv-no-subj")
        deadline.start_deadline(gw, req, "inv-wrong-subj",
                                startup_policy={"policy": "finish_until", "duration_sec": 14400,
                                                "subject": {**subj, "store": "store-other"}})
        assert "startup_policy" not in deadline.read("inv-wrong-subj")
    finally:
        gw.close()


def test_unbound_or_mismatched_saved_policy_fails_closed_at_status_and_launch(
        host, tmp_path, _own_records, monkeypatch):
    from ouroboros import remote_engines

    subj = _host_subject(host)
    cases = [
        ("unbound", {"policy": "finish_until", "duration_sec": 28800}),
        ("ssh_host", {"policy": "finish_until", "duration_sec": 28800, "subject": {**subj, "ssh_host": "ouroboros@other"}}),
        ("engine_home", {"policy": "finish_until", "duration_sec": 28800, "subject": {**subj, "engine_home": "/srv/other"}}),
        ("store", {"policy": "finish_until", "duration_sec": 28800, "subject": {**subj, "store": "store-other"}}),
        ("principal", {"policy": "finish_until", "duration_sec": 28800, "subject": {**subj, "principal": "SHA256:other/1000"}}),
    ]
    for label, entry in cases:
        _set_engine_policy(monkeypatch, {"vps": entry})
        assert remote_engines.status()[0]["session_policy"] == {"policy": "stop", "duration_sec": None}, label
        before = time.time()
        _start(tmp_path, key=f"inv-mismatch-{label}", allow_silent_finish=True)
        rec = deadline.read(f"inv-mismatch-{label}")
        assert rec["policy"] == deadline.POLICY_STOP and rec["finish_until"] is None, label
        assert deadline._epoch(_posts(host)[-1]["body"]["deadline"]["at"]) <= before + deadline.PERIOD_SEC + 30, label

    # Short-default renewal rhythm still renews those failed-closed sessions.
    outcomes = deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for)
    assert outcomes.get("inv-mismatch-unbound") == "set"


def test_panic_and_cancel_still_control_confirmed_opt_in_session(host, tmp_path, _own_records, monkeypatch):
    from ouroboros import execution_domain as domain

    _set_engine_policy(monkeypatch, {"vps": {"policy": "finish_until", "duration_sec": 14400,
                                             "subject": _host_subject(host)}})
    _gw, handle = _start(tmp_path, key="inv-panic", allow_silent_finish=True)
    assert deadline.mark_owed() == 1
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {}
    [summary] = deadline.panic_summary()
    assert summary["unconfirmed"] == 1 and summary["finishing"] == 1 and summary["latest_end"] is not None
    with pytest.raises(ValueError, match="stop was asked"):
        deadline.change_policy("inv-panic", deadline.POLICY_STOP, gateway_for=_gateway_for)
    gw2 = domain.native_gateway(engine="vps")
    try:
        receipt = gw2.cancel_run(handle["runId"], reason="owner stop")
        assert receipt["accepted"] is True and receipt["stopIntent"] in ("recorded", "marked")
        assert handle["runId"] in host.state["cancels"]
        assert deadline.view(deadline.read("inv-panic"))["stop_requested"] is True
    finally:
        gw2.close()


def test_unconfirmed_startup_policy_never_claims_allowed_to_finish_until_engine_confirms(
        host, tmp_path, _own_records, monkeypatch):
    from ouroboros import remote_engines

    _set_engine_policy(monkeypatch, {"vps": {"policy": "finish_until", "duration_sec": 28800,
                                             "subject": _host_subject(host)}})
    host.state["start_without_deadline"] = True
    host.state["deadline_absent"] = "GET"
    _gw, _handle = _start(tmp_path, key="inv-unconf", allow_silent_finish=True)

    rec = deadline.read("inv-unconf")
    assert rec["policy"] == deadline.POLICY_STOP and rec["finish_until"] is None
    assert rec["confirmed"] is None and rec["startup_policy"] == deadline.POLICY_FINISH
    view = deadline.view(rec)
    assert view["policy"] == deadline.POLICY_STOP and view["confirmed"] is False
    assert view["change"]["policy"] == deadline.POLICY_FINISH and view["change"]["state"] == "unconfirmed"
    [summary] = deadline.panic_summary()
    assert summary["unconfirmed"] == 1 and summary["finishing"] == 0 and summary["ends_unknown"] == 1
    report = remote_engines.downgrade_report(frozenset(), settings={})
    assert all("allowed to finish" not in line for line in report["lines"])

    # Once the engine confirms the revision-0 deadline matching requested_at, the policy promotes honestly.
    host.state["deadline_absent"] = False
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-unconf": "kept"}
    confirmed = deadline.read("inv-unconf")
    assert confirmed["policy"] == deadline.POLICY_FINISH and "startup_policy" not in confirmed
    assert deadline.view(confirmed)["change"] is None
    assert deadline.panic_summary()[0]["finishing"] == 1


def test_delayed_rev0_confirmation_with_refused_or_unknown_owner_press_reports_finish_until(
        host, tmp_path, _own_records, monkeypatch):
    from ouroboros import remote_engines
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    _set_engine_policy(monkeypatch, {"vps": {"policy": "finish_until", "duration_sec": 28800,
                                             "subject": _host_subject(host)}})

    # 1. Delayed rev-0 confirmation arrives during an owner press that the engine refuses (409).
    host.state["start_without_deadline"] = True
    host.state["deadline_absent"] = "GET"
    before = time.time()
    _start(tmp_path, key="inv-delay-refused", allow_silent_finish=True)
    host.state["deadline_absent"] = False
    host.state["patch_refusal"] = (409, "run_deadline_frozen")

    refused = deadline.change_policy("inv-delay-refused", deadline.POLICY_STOP, gateway_for=_gateway_for)
    assert refused["outcome"] == "refused" and refused["code"] == "run_deadline_frozen"
    rec = deadline.read("inv-delay-refused")
    assert rec["policy"] == deadline.POLICY_FINISH and "startup_policy" not in rec
    assert rec["confirmed"]["revision"] == 0
    assert before + 28790 <= rec["finish_until"] <= time.time() + 28805
    view = refused["view"]
    assert view["policy"] == deadline.POLICY_FINISH and view["confirmed"] is True
    assert before + 28750 <= view["ends_at"] <= rec["finish_until"] + 1
    assert view["change"]["policy"] == deadline.POLICY_STOP
    assert view["change"]["state"] == "not_applied" and view["change"]["code"] == "run_deadline_frozen"
    [summary] = deadline.panic_summary()
    assert summary["finishing"] == 1 and summary["ends_unknown"] == 0
    assert before + 28750 <= summary["latest_end"] <= rec["finish_until"] + 1
    report = remote_engines.downgrade_report(frozenset(), settings={})
    assert any("allowed to finish" in line for line in report["lines"])
    # Subsequent renewal keeps the confirmed long deadline without shortening it.
    host.state["patch_refusal"] = None
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-delay-refused": "kept"}
    assert deadline.read("inv-delay-refused")["policy"] == deadline.POLICY_FINISH
    deadline.end("inv-delay-refused", "closed")

    # 2. Owner press while unreachable BEFORE rev-0 arrives keeps startup_policy until rev-0 lands on renewal.
    host.state["deadline_absent"] = "GET"
    _start(tmp_path, key="inv-delay-offline", allow_silent_finish=True)

    def offline_gateway(_record):
        raise ClaudexorUnavailable("remote_engine_unreachable", "offline", status_code=0)

    offline = deadline.change_policy("inv-delay-offline", deadline.POLICY_STOP, gateway_for=offline_gateway)
    assert offline["outcome"] == "unreachable" and offline["view"]["confirmed"] is False
    assert deadline.read("inv-delay-offline")["startup_policy"] == deadline.POLICY_FINISH

    host.state["deadline_absent"] = False
    host.state["patch_refusal"] = (409, "run_deadline_frozen")
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {
        "inv-delay-offline": "run_deadline_frozen"}
    offline_rec = deadline.read("inv-delay-offline")
    offline_view = deadline.view(offline_rec)
    assert offline_rec["policy"] == deadline.POLICY_FINISH and "startup_policy" not in offline_rec
    assert offline_rec["confirmed"]["revision"] == 0
    assert offline_view["change"]["policy"] == deadline.POLICY_STOP
    assert offline_view["change"]["state"] == "not_applied"
    assert offline_view["change"]["code"] == "run_deadline_frozen"
    assert deadline.panic_summary()[0]["finishing"] == 1
    assert deadline.panic_summary()[0]["ends_unknown"] == 0
    host.state["patch_refusal"] = None
    sets_before = len(host.state.get("deadline_sets", []))
    assert deadline.renew_due(now=time.time() + 500, gateway_for=_gateway_for) == {"inv-delay-offline": "kept"}
    assert len(host.state.get("deadline_sets", [])) == sets_before
    deadline.end("inv-delay-offline", "closed")

    # 3. Delayed rev-0 confirmation + lost PATCH answer (unknown outcome) then engine moves on.
    host.state["deadline_absent"] = "GET"
    _gw, handle = _start(tmp_path, key="inv-delay-unknown", allow_silent_finish=True)
    host.state["deadline_absent"] = False
    real_set_remote = deadline.set_remote

    def lost_patch(*_args, **_kwargs):
        raise ClaudexorUnavailable("run_deadline_outcome_unknown", "answer lost", status_code=0)

    monkeypatch.setattr(deadline, "set_remote", lost_patch)
    lost = deadline.change_policy("inv-delay-unknown", deadline.POLICY_STOP, gateway_for=_gateway_for)
    assert lost["outcome"] == "unconfirmed"
    lost_rec = deadline.read("inv-delay-unknown")
    assert lost_rec["policy"] == deadline.POLICY_FINISH and "startup_policy" not in lost_rec
    assert isinstance(lost_rec.get("asked"), dict)
    assert lost["view"]["policy"] == deadline.POLICY_FINISH and lost["view"]["confirmed"] is True
    assert lost["view"]["ends_at"] is None and lost["view"]["change"]["state"] == "unconfirmed"
    [lost_summary] = deadline.panic_summary()
    assert lost_summary["finishing"] == 1 and lost_summary["ends_unknown"] == 1 and lost_summary["latest_end"] is None

    # Engine moves past rev 1 (rev 2), renewal retries once (lost again), then engine moves to rev 4 -> unknown/moved.
    rev2_ts = time.time() + 10800
    host.state["deadlines"][handle["runId"]].update(at=deadline._iso(rev2_ts), revision=2)
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-delay-unknown": "unconfirmed"}
    assert deadline.read("inv-delay-unknown")["change"]["code"] == "moved"

    rev4_ts = time.time() + 7200
    host.state["deadlines"][handle["runId"]].update(at=deadline._iso(rev4_ts), revision=4)
    monkeypatch.setattr(deadline, "set_remote", real_set_remote)
    assert deadline.renew_due(now=time.time() + 400, gateway_for=_gateway_for) == {"inv-delay-unknown": "kept"}
    moved_rec = deadline.read("inv-delay-unknown")
    moved_view = deadline.view(moved_rec)
    assert moved_rec["policy"] == deadline.POLICY_FINISH and "asked" not in moved_rec
    assert moved_view["change"]["state"] == "unknown" and moved_view["change"]["code"] == "moved"
    assert rev4_ts - 30 <= moved_view["ends_at"] <= rev4_ts + 30
    [moved_summary] = deadline.panic_summary()
    assert moved_summary["finishing"] == 1 and moved_summary["ends_unknown"] == 0
    assert rev4_ts - 30 <= moved_summary["latest_end"] <= rev4_ts + 30
    deadline.end("inv-delay-unknown", "closed")

    # 4. Delayed rev-0 confirmation + owner press "stop" succeeding at rev 1 lands cleanly on stop.
    host.state["deadline_absent"] = "GET"
    _start(tmp_path, key="inv-delay-ok", allow_silent_finish=True)
    host.state["deadline_absent"] = False
    ok = deadline.change_policy("inv-delay-ok", deadline.POLICY_STOP, gateway_for=_gateway_for)
    assert ok["outcome"] == "set" and ok["view"]["policy"] == deadline.POLICY_STOP and ok["view"]["change"] is None
    assert deadline.read("inv-delay-ok")["finish_until"] is None
    assert deadline.panic_summary()[0]["finishing"] == 0


def test_shorter_inherited_or_engine_clamped_deadline_is_not_claimed_as_finish_until(
        host, tmp_path, _own_records, monkeypatch):
    _set_engine_policy(monkeypatch, {"vps": {"policy": "finish_until", "duration_sec": 28800,
                                             "subject": _host_subject(host)}})
    parent_at = deadline._iso(time.time() + 600)
    host.state["inherit"] = {"from": "run-parent-1", "at": parent_at}
    _start(tmp_path, key="inv-inh", allow_silent_finish=True)
    rec = deadline.read("inv-inh")
    assert rec["policy"] == deadline.POLICY_STOP and rec["finish_until"] is None
    assert rec["deadline_origin"] == "inherited" and rec["confirmed"]["at"] == parent_at
    assert "startup_policy" not in rec
    assert deadline.renew_due(now=time.time() + 120, gateway_for=_gateway_for) == {"inv-inh": "kept"}
    assert deadline.panic_summary()[0]["finishing"] == 0

    # Non-inherited shorter engine clamp also stays POLICY_STOP rather than claiming finish_until.
    now = time.time()
    clamped_rec = {"invocation_id": "inv-clamp-unit", "policy": deadline.POLICY_STOP, "finish_until": None,
                   "startup_policy": deadline.POLICY_FINISH, "startup_finish_until": now + 28800,
                   "requested_at": deadline._iso(now + 28790), "state": "unconfirmed"}
    clock = deadline.ServerClock(offset=0.0, margin=1.0, grace=5.0)
    deadline._confirm(clamped_rec, {"at": deadline._iso(now + 1800), "revision": 0, "state": "armed",
                                    "stopGraceSec": 5}, clock)
    assert clamped_rec["policy"] == deadline.POLICY_STOP and clamped_rec["finish_until"] is None
    assert "startup_policy" not in clamped_rec


def test_non_ordinary_starts_stay_short_and_cgroup_boundary_still_binds(
        host, tmp_path, _own_records, monkeypatch):
    from ouroboros.gateway.engine_connections import test_session
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    _set_engine_policy(monkeypatch, {"vps": {"policy": "finish_until", "duration_sec": 28800,
                                             "subject": _host_subject(host)}})
    host.state["run_state"] = "succeeded"
    result = test_session("vps", "codex", store=STORE, principal=PRINCIPAL, wait_sec=20)
    assert result["ok"] is True
    [test_rec] = deadline.records()
    assert test_rec["policy"] == deadline.POLICY_STOP and test_rec["finish_until"] is None

    # Non-fresh / non-ordinary starts stay on the short 15-min leash even if allow_silent_finish=True is passed.
    host.state["run_state"] = "running"
    _gw, first = _start(tmp_path, key="inv-first", allow_silent_finish=True)
    for label, extra in (
        ("cont", {"continueFrom": first["runId"]}),
        ("carrier", {"continueCarrier": "session-1"}),
        ("delegated", {"delegatedFromRunId": first["runId"]}),
        ("kind", {"kind": "review"}),
        ("plan", {"mode": "plan"}),
    ):
        before_non = time.time()
        _start(tmp_path, key=f"inv-non-{label}", allow_silent_finish=True, **extra)
        non = deadline.read(f"inv-non-{label}")
        assert non["policy"] == deadline.POLICY_STOP and non["finish_until"] is None, label
        assert deadline._epoch(_posts(host)[-1]["body"]["deadline"]["at"]) <= before_non + deadline.PERIOD_SEC + 30, label

    # Thread starts are refused unsent and never stage a startup finish_until preference.
    prior_posts = len(_posts(host))
    with pytest.raises(ClaudexorUnavailable) as threaded:
        _start(tmp_path, key="inv-non-thread", allow_silent_finish=True, threadId="thread-1")
    assert threaded.value.code == "remote_thread_unsupported"
    assert len(_posts(host)) == prior_posts
    assert "startup_policy" not in (deadline.read("inv-non-thread") or {})

    # Without positive proof of an unposted staging, recovery sends nothing, even with an opt-in.
    prior_posts = len(_posts(host))
    with pytest.raises(ClaudexorUnavailable) as unresolved:
        _start(tmp_path, key="inv-recov", allow_silent_finish=True, recovering=True)
    assert unresolved.value.code == "remote_start_not_replayed"
    assert len(_posts(host)) == prior_posts and deadline.read("inv-recov") is None

    # Weak boundary (marker instead of cgroup) still refuses unsent even with an engine opt-in.
    host.state["boundary"] = "marker"
    with pytest.raises(ClaudexorUnavailable) as weak:
        _start(tmp_path, key="inv-weak", allow_silent_finish=True)
    assert weak.value.code == "remote_engine_boundary_weak"
    assert len(_posts(host)) == prior_posts and deadline.read("inv-weak") is None


def test_queued_offline_press_settles_on_definitive_patch_refusal_only(_own_records):
    """Non-networked in-memory regression for queued offline press settlement on definitive PATCH refusal."""
    import httpx

    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    ref = {"kind": "remote", "connection": "vps", "ssh_host": "ops@box1", "engine_home": "~/.claudexor/v3",
           "store": STORE, "principal": PRINCIPAL}
    now_ts = time.time()

    class _MemoryGateway:
        tunnel = {"connection": "vps"}
        engine_ref = dict(ref)
        deadline_capable = True
        deadline_boundary = "cgroup"

        def __init__(self, state):
            self.state = state
            self.deadline_clock = deadline.ServerClock(offset=0.0, margin=deadline.SAFETY_SEC, grace=5.0)

        def _request(self, method, path, **kwargs):
            body = kwargs.get("json_body")
            self.state["calls"].append((method, path, body))
            snap = {"at": self.state["at"], "revision": self.state["revision"],
                    "serverNow": deadline._iso(time.time()), "state": "armed", "stopGraceSec": 5}
            if method == "GET":
                if err := self.state.get("get_error"):
                    raise err
                return snap
            if method == "PATCH":
                if callable(hook := self.state.get("on_patch")):
                    hook(body)
                if err := self.state.get("patch_error"):
                    raise err
                self.state["at"] = body["at"]
                self.state["revision"] += 1
                return {**snap, "at": self.state["at"], "revision": self.state["revision"]}
            raise AssertionError(f"unexpected {method} {path}")

        def close(self):
            pass

    def _problem(status, code, snap=None):
        exc = ClaudexorUnavailable(code, f"engine refused ({code})", status_code=status)
        exc.problem = {"code": code, "message": f"engine refused ({code})",
                       **({"context": {"deadline": snap}} if snap else {})}
        return exc

    def _offline(_record):
        raise ClaudexorUnavailable("remote_engine_unreachable", "offline", status_code=0)

    def _seed(inv):
        state = {"at": "", "revision": 0, "calls": []}
        gw = _MemoryGateway(state)
        deadline.start_deadline(gw, {}, inv, now=now_ts,
                                startup_policy={"policy": "finish_until", "duration_sec": 28800, "subject": _subject()})
        posted = deadline.note_posting(gw, inv, now=now_ts)
        state["at"] = posted["at"]
        deadline.note_started(inv, {"runId": f"run-{inv}"}, clock=gw.deadline_clock)
        return state

    # 1. Intended offline flow: rev-0 confirms 8h, fresh PATCH gets 409 run_deadline_frozen -> change settles
    #    as not_applied/run_deadline_frozen and later renewals send no repeated PATCH without a new press.
    st = _seed("inv-mem-frozen")
    queued = deadline.change_policy("inv-mem-frozen", deadline.POLICY_STOP, gateway_for=_offline)
    assert queued["outcome"] == "unreachable" and queued["view"]["confirmed"] is False
    assert queued["view"]["change"]["state"] == "unconfirmed"
    assert queued["view"]["change"]["code"] == "remote_engine_unreachable"

    st["patch_error"] = _problem(409, "run_deadline_frozen", {"at": st["at"], "revision": 0, "state": "armed", "stopGraceSec": 5})
    assert deadline.renew_due(now=now_ts + 400, gateway_for=lambda _r: _MemoryGateway(st)) == {
        "inv-mem-frozen": "run_deadline_frozen"}
    assert [m for m, _p, _b in st["calls"]] == ["GET", "PATCH"]
    rec = deadline.read("inv-mem-frozen")
    view = deadline.view(rec)
    assert rec["policy"] == deadline.POLICY_FINISH and "startup_policy" not in rec and "asked" not in rec
    assert view["confirmed"] is True and now_ts + 28750 <= view["ends_at"] <= rec["finish_until"] + 5
    assert view["refused_code"] == "run_deadline_frozen"
    assert view["change"]["policy"] == deadline.POLICY_STOP
    assert view["change"]["state"] == "not_applied" and view["change"]["code"] == "run_deadline_frozen"
    [summary] = deadline.panic_summary()
    assert summary["finishing"] == 1 and summary["ends_unknown"] == 0

    st["patch_error"] = None
    assert deadline.renew_due(now=now_ts + 700, gateway_for=lambda _r: _MemoryGateway(st)) == {"inv-mem-frozen": "kept"}
    assert [m for m, _p, _b in st["calls"]] == ["GET", "PATCH", "GET"]
    assert deadline.view(deadline.read("inv-mem-frozen"))["change"]["state"] == "not_applied"
    deadline.end("inv-mem-frozen", "closed")

    # 2. Read-only GET refusal does not settle a queued press.
    st_get = _seed("inv-mem-get")
    deadline.change_policy("inv-mem-get", deadline.POLICY_STOP, gateway_for=_offline)
    st_get["get_error"] = _problem(409, "run_deadline_frozen")
    assert deadline.renew_due(now=now_ts + 400, gateway_for=lambda _r: _MemoryGateway(st_get)) == {
        "inv-mem-get": "run_deadline_frozen"}
    assert [m for m, _p, _b in st_get["calls"]] == ["GET"]
    assert deadline.view(deadline.read("inv-mem-get"))["change"]["state"] == "unconfirmed"
    assert deadline.view(deadline.read("inv-mem-get"))["change"]["code"] == "remote_engine_unreachable"
    deadline.end("inv-mem-get", "closed")

    # 3. Pre-send transport hardship drops asked without settling the queued press.
    st_pre = _seed("inv-mem-presend")
    deadline.change_policy("inv-mem-presend", deadline.POLICY_STOP, gateway_for=_offline)
    pre_err = ClaudexorUnavailable("daemon_unreachable", "connect failed", status_code=0)
    pre_err.__cause__ = httpx.ConnectError("connect failed")
    st_pre["patch_error"] = pre_err
    assert deadline.renew_due(now=now_ts + 400, gateway_for=lambda _r: _MemoryGateway(st_pre)) == {
        "inv-mem-presend": "daemon_unreachable"}
    pre_rec = deadline.read("inv-mem-presend")
    assert "asked" not in pre_rec and pre_rec["change"]["state"] == "unconfirmed"
    assert pre_rec["change"]["code"] == "remote_engine_unreachable"
    deadline.end("inv-mem-presend", "closed")

    # 4. Ambiguous PATCH answer leaves asked held and change unconfirmed; a later replacement PATCH
    #    carrying prior for the same press that gets 409 run_deadline_frozen restores prior and stays unconfirmed.
    st_amb = _seed("inv-mem-amb")
    deadline.change_policy("inv-mem-amb", deadline.POLICY_STOP, gateway_for=_offline)
    st_amb["patch_error"] = ClaudexorUnavailable("run_deadline_outcome_unknown", "lost", status_code=0)
    assert deadline.renew_due(now=now_ts + 400, gateway_for=lambda _r: _MemoryGateway(st_amb)) == {
        "inv-mem-amb": "unconfirmed"}
    first_ask = deadline.read("inv-mem-amb")["asked"]
    assert first_ask["press_id"] == deadline.read("inv-mem-amb")["press_id"]
    assert deadline.read("inv-mem-amb")["change"]["state"] == "unconfirmed"

    st_amb["patch_error"] = _problem(409, "run_deadline_frozen")
    assert deadline.renew_due(now=now_ts + 1400, gateway_for=lambda _r: _MemoryGateway(st_amb)) == {
        "inv-mem-amb": "run_deadline_frozen"}
    amb_rec = deadline.read("inv-mem-amb")
    assert amb_rec["asked"]["id"] == first_ask["id"]
    assert amb_rec["change"]["state"] == "unconfirmed"
    deadline.end("inv-mem-amb", "closed")

    # 5. Retryable optimistic revision conflict never settles the queued press as not_applied.
    st_rev = _seed("inv-mem-rev")
    deadline.change_policy("inv-mem-rev", deadline.POLICY_STOP, gateway_for=_offline)
    st_rev["patch_error"] = _problem(409, "run_deadline_revision_conflict")
    assert deadline.renew_due(now=now_ts + 400, gateway_for=lambda _r: _MemoryGateway(st_rev)) == {
        "inv-mem-rev": "conflict"}
    assert [m for m, _p, _b in st_rev["calls"]].count("PATCH") == 2
    assert deadline.read("inv-mem-rev")["change"]["state"] == "unconfirmed"
    deadline.end("inv-mem-rev", "closed")

    # 6. A definitive refusal for an earlier press cannot overwrite a newer press registered in flight.
    st_new = _seed("inv-mem-newer")
    deadline.change_policy("inv-mem-newer", deadline.POLICY_STOP, gateway_for=_offline)
    press_1 = deadline.read("inv-mem-newer")["press_id"]
    newer_until = now_ts + 7200.0

    def _register_newer_press(_body):
        st_new["on_patch"] = None
        deadline.change_policy("inv-mem-newer", deadline.POLICY_FINISH, finish_until=newer_until, gateway_for=_offline)

    st_new["on_patch"] = _register_newer_press
    st_new["patch_error"] = _problem(409, "run_deadline_frozen")
    assert deadline.renew_due(now=now_ts + 400, gateway_for=lambda _r: _MemoryGateway(st_new)) == {
        "inv-mem-newer": "run_deadline_frozen"}
    newer_rec = deadline.read("inv-mem-newer")
    assert newer_rec["press_id"] != press_1
    assert newer_rec["change"]["policy"] == deadline.POLICY_FINISH
    assert newer_rec["change"]["state"] == "unconfirmed"
    assert newer_rec["change"]["code"] == "remote_engine_unreachable"

    st_new["patch_error"] = None
    assert deadline.renew_due(now=now_ts + 500, gateway_for=lambda _r: _MemoryGateway(st_new)) == {
        "inv-mem-newer": "set"}
    applied = deadline.read("inv-mem-newer")
    assert applied["policy"] == deadline.POLICY_FINISH and "change" not in applied
    assert applied["finish_until"] == pytest.approx(newer_until, abs=1.0)
    deadline.end("inv-mem-newer", "closed")
