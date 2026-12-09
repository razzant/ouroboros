"""Windows hosting: unelevated detection and the readiness items the Host computer card shows.

Detection reads files in-process and asks one unelevated PowerShell probe for the service, the firewall rule, the
network profiles and the OpenSSH Users members; it never runs ``sshd -T`` (that needs host keys only an administrator
reads). ``readiness`` turns those facts into items that are ready, missing, unknown, unknown_needs_admin or
not_applicable; anything unread is never ready. Portable: the prober, the paths and the account are injected.
"""

from __future__ import annotations

import base64
import json
import pathlib
import shutil
import subprocess

import pytest

from ouroboros import win_hosting, win_hosting_script
from ouroboros import win_hosting_setup as hosting_setup

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "win_hosting"
PRISTINE = (FIXTURES / "sshd_config.pristine").read_text(encoding="ascii")
USER_SID = "S-1-5-21-1004336348-1177238915-682003330-1001"
KEY = (FIXTURES / "client_keys.pub").read_text(encoding="ascii").splitlines()[0]

ADMIN = {"sid": USER_SID, "name": "anton", "domain": "DESKTOP-WP6", "profile": r"C:\Users\anton",
         "elevation_type": 3, "member_admins": False, "admins_deny_only": True, "groups": [], "error": ""}
STANDARD = {**ADMIN, "name": "kid", "elevation_type": 1, "admins_deny_only": False}


def _facts(**overrides) -> dict:
    """A computer where an administrator's hosting is fully set up on a server Ouroboros installed."""
    facts = {
        "sshd_exe": True,
        "service": {"exists": True, "status": "Running", "start_type": "Automatic"},
        "rule": {"exists": True, "enabled": True, "direction": "Inbound", "action": "Allow", "protocol": "TCP",
                 "local_ports": ["22"], "profiles": ["Domain", "Private"]},
        "profiles": [{"index": 7, "alias": "Ethernet", "name": "Home", "category": "Private"}],
        "members_585": [],
        "computer_name": "DESKTOP-WP6",
        "config": {"text": "\r\n".join(win_hosting_script.CONFIG_BLOCK) + "\r\n" + PRISTINE},
        "config_default": {"text": PRISTINE},
        "admin_keys": True,
        "user_keys": {"data": None, "problem": ""},
        "host_fingerprints": ["SHA256:00lGyKOqwgve88gJDAvoyWMEL/J/JvcBziWvCnhilAs"],
        "account": dict(ADMIN),
        "cli": {"state": "ready", "code": "installed"},
        "sign_in": {"state": "on"},
        "background": {"state": "on"},
    }
    facts.update(overrides)
    return facts


OWN_STATE = {"version": 1, "hosting": True, "readable": True,
             "receipt": {"version": 1, "op": "setup", "target_sid": USER_SID, "own_install": True, "server": "installed",
                         "key_lines_added": {"admin": [win_hosting.line_sha256(KEY)], "user": []}}}
NO_STATE = {"version": 1, "hosting": False, "readable": True, "receipt": None}


def _items(view: dict) -> dict:
    return {item["id"]: item for item in view["items"]}


def _state(view: dict, item: str) -> tuple[str, str]:
    found = _items(view)[item]
    return found["state"], found["code"]


def test_off_windows_detect_reports_unsupported(tmp_path, monkeypatch):
    monkeypatch.setattr(win_hosting, "supported", lambda: False)
    probes = []
    assert win_hosting.detect(tmp_path, prober=lambda argv, timeout: probes.append(argv)) == {"supported": False}
    assert probes == []


def test_readiness_lists_only_missing_items():
    ready = win_hosting.readiness(_facts(), OWN_STATE)
    assert ready["supported"] is True and ready["hosting"] is True and ready["receipt_present"] is True
    assert [item["id"] for item in ready["items"]] == list(win_hosting.ITEM_ORDER)
    assert win_hosting.pending_items(ready) == []
    assert ready["first_connect"] == {"user": "anton", "computer": "DESKTOP-WP6", "state": "ready",
                                      "fingerprints": ["SHA256:00lGyKOqwgve88gJDAvoyWMEL/J/JvcBziWvCnhilAs"]}
    gaps = win_hosting.readiness(_facts(
        service={"exists": True, "status": "Stopped", "start_type": "Manual"},
        sign_in={"state": "off"}), {**OWN_STATE, "hosting": False})
    assert [item["id"] for item in win_hosting.pending_items(gaps)] == [
        "service_running_auto", "starts_at_sign_in", "hosting_on"]
    assert _state(gaps, "service_running_auto") == ("missing", "not_running")
    assert _state(gaps, "hosting_on") == ("missing", "off")
    # Not applicable is never listed: a source install has no packaged command and no sign-in entry.
    source = win_hosting.readiness(_facts(cli={"state": "not_applicable", "code": "source_install"},
                                          sign_in={"state": "unavailable", "reason": "packaged desktop app"},
                                          background={"state": "unavailable", "reason": "packaged desktop app"}),
                                   OWN_STATE)
    assert win_hosting.pending_items(source) == []
    assert _state(source, "starts_at_sign_in") == ("not_applicable", "not_packaged_desktop")
    assert _state(source, "keeps_running") == ("not_applicable", "not_packaged_desktop")


def test_unreadable_config_or_keys_is_unknown_never_ready():
    cases = {
        "config": _facts(config={"error": "access denied"}),
        "service": _facts(service={"error": "probe_failed"}),
        "rule": _facts(rule={"error": "probe_failed"}),
        "profiles": _facts(profiles={"error": "probe_failed"}),
        "members": _facts(account=dict(STANDARD), members_585=None),
        "user_keys": _facts(account=dict(STANDARD), members_585=[USER_SID], user_keys={"error": "access denied"}),
        "admin_keys": _facts(admin_keys=None),
        "state": _facts(),
    }
    for name, facts in cases.items():
        state = {**OWN_STATE, "readable": False, "hosting": False} if name == "state" else OWN_STATE
        view = win_hosting.readiness(facts, state)
        unread = [item for item in view["items"] if item["state"] in ("unknown", "unknown_needs_admin")]
        assert unread, name
        for item in unread:
            assert item["state"] != "ready", (name, item)
    assert _state(win_hosting.readiness(cases["config"], OWN_STATE), "account_allowed") == (
        "unknown_needs_admin", "config_unreadable")
    assert _state(win_hosting.readiness(cases["config"], OWN_STATE), "password_login_off") == (
        "unknown_needs_admin", "config_unreadable")
    assert _state(win_hosting.readiness(cases["rule"], OWN_STATE), "firewall_rule") == ("unknown", "rule_unreadable")
    assert _state(win_hosting.readiness(cases["members"], OWN_STATE), "account_allowed") == (
        "unknown", "membership_unreadable")
    assert _state(win_hosting.readiness(cases["user_keys"], OWN_STATE), "key_authorized") == (
        "unknown", "keys_unreadable")
    assert _state(win_hosting.readiness(cases["state"], {**OWN_STATE, "readable": False}), "hosting_on") == (
        "unknown", "state_unreadable")
    # A key file sshd would refuse (a foreign write grant or owner) is missing, not ready.
    custody = _facts(account=dict(STANDARD), members_585=[USER_SID],
                     user_keys={"data": (KEY + "\r\n").encode(), "problem": "another account may write it"})
    assert _state(win_hosting.readiness(custody, OWN_STATE), "key_authorized") == ("missing", "keys_file_custody")


def test_admin_target_keys_file_present_is_unknown_needs_admin():
    present = win_hosting.readiness(_facts(admin_keys=True), NO_STATE | {"hosting": True})
    assert _state(present, "key_authorized") == ("unknown_needs_admin", "admin_keys_unreadable")
    # The one exception: a key line this computer's setup wrote, recorded by its receipt.
    written = win_hosting.readiness(_facts(admin_keys=True), OWN_STATE)
    assert _state(written, "key_authorized") == ("ready", "authorized_by_receipt")


def test_admin_target_keys_file_absent_is_missing():
    absent = win_hosting.readiness(_facts(admin_keys=False), OWN_STATE)
    assert _state(absent, "key_authorized") == ("missing", "admin_keys_absent")


def test_d5_stock_pristine_config_allows_admins_and_585():
    access = win_hosting.parse_sshd_access(PRISTINE)
    assert access["state"] == "known"
    assert access["allow_groups"] == ["administrators", "openssh users"] and access["allow_users"] == []
    assert access["password_authentication"] is None and access["kbd_interactive_authentication"] is None
    assert _state(win_hosting.readiness(_facts(config={"text": PRISTINE}), OWN_STATE), "account_allowed") == (
        "ready", "allowed")
    member = _facts(config={"text": PRISTINE}, account=dict(STANDARD), members_585=[USER_SID],
                    user_keys={"data": (KEY + "\r\n").encode(), "problem": ""})
    assert _state(win_hosting.readiness(member, OWN_STATE), "account_allowed") == ("ready", "allowed")
    assert _state(win_hosting.readiness(member, OWN_STATE), "key_authorized") == ("ready", "keys_present")
    outsider = _facts(config={"text": PRISTINE}, account=dict(STANDARD), members_585=["S-1-5-21-1-2-3-1002"])
    assert _state(win_hosting.readiness(outsider, OWN_STATE), "account_allowed") == ("missing", "not_in_openssh_users")
    # The token's own groups count when the member list cannot be read.
    token = _facts(config={"text": PRISTINE}, account={**STANDARD, "groups": [win_hosting_script.SID_OPENSSH_USERS]},
                   members_585=None)
    assert _state(win_hosting.readiness(token, OWN_STATE), "account_allowed") == ("ready", "allowed")
    # The first value of a directive outside every Match block wins, as in sshd.
    ours = win_hosting.parse_sshd_access("\r\n".join(win_hosting_script.CONFIG_BLOCK) + "\r\n" + PRISTINE)
    assert ours["password_authentication"] == "no" and ours["kbd_interactive_authentication"] == "no"
    later = win_hosting.parse_sshd_access("PasswordAuthentication yes\r\nPasswordAuthentication no\r\n")
    assert later["password_authentication"] == "yes"
    assert win_hosting.parse_sshd_access("AllowGroups=administrators\n")["allow_groups"] == ["administrators"]


@pytest.mark.parametrize("variant,code", [("include", "include"), ("match_allow", "match_access"),
                                          ("deny", "deny"), ("custom_group", "custom_access")])
def test_d5_include_match_deny_or_custom_group_is_unknown_needs_admin(variant, code):
    text = (FIXTURES / f"sshd_config.{variant}").read_text(encoding="ascii")
    access = win_hosting.parse_sshd_access(text)
    assert access == {**access, "state": "unknown_needs_admin", "code": code}
    view = win_hosting.readiness(_facts(config={"text": text}), OWN_STATE)
    assert _state(view, "account_allowed") == ("unknown_needs_admin", code)


def _probe_output(document: dict) -> str:
    return base64.b64encode(json.dumps(document).encode("utf-8")).decode("ascii") + "\r\n"


def _windows_tree(tmp_path: pathlib.Path) -> dict:
    system, data = tmp_path / "Windows", tmp_path / "ProgramData"
    (system / "System32" / "OpenSSH").mkdir(parents=True)
    (data / "ssh").mkdir(parents=True)
    (system / "System32" / "OpenSSH" / "sshd.exe").write_bytes(b"MZ")
    shutil.copy(FIXTURES / "sshd_config.pristine", system / "System32" / "OpenSSH" / "sshd_config_default")
    shutil.copy(FIXTURES / "sshd_config.pristine", data / "ssh" / "sshd_config")
    shutil.copy(FIXTURES / "ssh_host_ed25519_key.pub", data / "ssh" / "ssh_host_ed25519_key.pub")
    return win_hosting.windows_paths(system_root=str(system), program_data=str(data))


def test_detection_never_runs_sshd_T_unelevated(tmp_path, monkeypatch):
    monkeypatch.setattr(win_hosting, "supported", lambda: True)
    monkeypatch.setattr(win_hosting, "_cli_fact", lambda: {"state": "ready", "code": "installed"})
    monkeypatch.setattr(win_hosting, "_sign_in_fact", lambda: {"state": "on"})
    monkeypatch.setattr(win_hosting, "_background_fact", lambda: {"state": "on"})

    def no_subprocess(*_args, **_kwargs):
        raise AssertionError("detection starts no process except through the prober")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)
    seen = []

    def prober(argv, timeout):
        seen.append((list(argv), timeout))
        return _probe_output({"service": {"exists": True, "status": "Running", "start_type": "Automatic"},
                              "rule": {"exists": False}, "profiles": [], "members_585": [],
                              "computer_name": "DESKTOP-WP6"})

    paths = _windows_tree(tmp_path)
    view = win_hosting.detect(tmp_path / "data", prober=prober, paths=paths, account=dict(ADMIN))
    assert len(seen) == 1
    argv, timeout = seen[0]
    assert argv[0] == paths["powershell"] and timeout == 30
    assert argv[1:6] == ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand"]
    script = base64.b64decode(argv[6]).decode("utf-16-le")
    assert "sshd.exe" not in script.lower() and " -T" not in script and "-T " not in script
    assert "PSModulePath" in script
    assert all("sshd" not in part.lower() for part in argv[1:6])
    # The facts it read: the stock config text, the absent admin keys file, the host key fingerprint.
    assert _state(view, "account_allowed") == ("ready", "allowed")
    assert _state(view, "key_authorized") == ("missing", "admin_keys_absent")
    assert _state(view, "firewall_rule") == ("missing", "rule_absent")
    assert view["first_connect"]["fingerprints"] == ["SHA256:00lGyKOqwgve88gJDAvoyWMEL/J/JvcBziWvCnhilAs"]
    # A probe that fails or times out leaves its items unknown.
    broken = win_hosting.detect(tmp_path / "data", prober=lambda argv, timeout: "not json", paths=paths,
                                account=dict(ADMIN))
    assert _state(broken, "service_running_auto") == ("unknown", "service_unreadable")
    assert _state(broken, "firewall_rule") == ("unknown", "rule_unreadable")

    def slow(argv, timeout):
        raise subprocess.TimeoutExpired(argv, timeout)

    timed_out = win_hosting.detect(tmp_path / "data", prober=slow, paths=paths, account=dict(ADMIN))
    assert _state(timed_out, "network_category") == ("unknown", "profiles_unreadable")


@pytest.mark.parametrize("elevation_type,member,deny_only,expected", [
    (3, False, True, True), (3, False, False, True), (3, True, False, True),  # Limited: a split-token admin
    (2, True, False, False), (2, False, False, False),  # Full: already elevated
    (1, False, True, True),  # Default with Administrators present only for deny: UAC filtered it
    (1, True, False, False),  # Default and a member: UAC off or the built-in administrator
    (1, False, False, False),  # Default, no Administrators at all: a standard user
])
def test_uac_admin_truth_table(elevation_type, member, deny_only, expected):
    assert win_hosting.uac_admin(elevation_type, member, deny_only) is expected
    account = {**ADMIN, "elevation_type": elevation_type, "member_admins": member, "admins_deny_only": deny_only}
    view = win_hosting.readiness(_facts(account=account), OWN_STATE)
    assert view["account"]["uac_admin"] is expected
    assert view["account"]["is_admin_target"] is (expected or member)
    assert view["account"]["elevation_type"] == elevation_type and view["account"]["sid"] == USER_SID


def test_public_profile_offers_private_domainauthenticated_never():
    profiles = [{"index": 7, "alias": "Wi-Fi", "name": "Cafe Guest", "category": "Public"},
                {"index": 9, "alias": "Ethernet", "name": "corp.example", "category": "DomainAuthenticated"},
                {"index": 11, "alias": "Ethernet 2", "name": "Home", "category": "Private"}]
    view = win_hosting.readiness(_facts(profiles=profiles), OWN_STATE)
    item = _items(view)["network_category"]
    assert (item["state"], item["code"]) == ("missing", "public_network")
    assert item["offer"] == [{"index": 7, "alias": "Wi-Fi", "name": "Cafe Guest", "to": "Private"}]
    plan = hosting_setup.plan_setup(view, interfaces=[7, 9, 11, 42])
    assert plan["params"]["interfaces"] == [7]  # only a ticked Public network, never a domain one
    assert "network_private" in plan["actions"]
    assert hosting_setup.plan_setup(view, interfaces=[])["params"]["interfaces"] == []
    assert "network_private" not in hosting_setup.plan_setup(view, interfaces=[])["actions"]
    domain_only = win_hosting.readiness(_facts(profiles=profiles[1:]), OWN_STATE)
    assert _state(domain_only, "network_category") == ("ready", "private_or_domain")
    assert _state(win_hosting.readiness(_facts(profiles=[]), OWN_STATE), "network_category") == (
        "unknown", "no_network")
    open_on_public = _facts(rule={**_facts()["rule"], "profiles": ["Any"]})
    assert _state(win_hosting.readiness(open_on_public, OWN_STATE), "firewall_rule") == ("missing", "open_on_public")
    private_closed = _facts(rule={**_facts()["rule"], "profiles": ["Domain"]})
    assert _state(win_hosting.readiness(private_closed, OWN_STATE), "firewall_rule") == ("missing", "private_closed")


def test_server_ownership_ours_adoptable_foreign_unknown():
    def ownership(facts, state=NO_STATE):
        view = win_hosting.readiness(facts, state)
        return view["server"]["ownership"], _state(view, "server_ownership")

    stock = dict(config={"text": PRISTINE}, admin_keys=False)
    assert ownership(_facts(**stock)) == ("adoptable", ("ready", "adoptable"))
    assert ownership(_facts(config={"absent": True}, admin_keys=False)) == ("adoptable", ("ready", "adoptable"))
    assert ownership(_facts(config={"text": PRISTINE + "Port 2222\r\n"}, admin_keys=False)) == (
        "foreign", ("not_applicable", "foreign_server"))
    assert ownership(_facts(config={"text": PRISTINE}, admin_keys=True)) == (
        "foreign", ("not_applicable", "foreign_server"))
    assert ownership(_facts()) == ("foreign", ("not_applicable", "foreign_server"))
    assert ownership(_facts(), OWN_STATE) == ("ours", ("ready", "ours"))
    adopted = {**OWN_STATE, "receipt": {**OWN_STATE["receipt"], "own_install": False, "server": "adopted"}}
    assert ownership(_facts(**stock), adopted) == ("ours", ("ready", "ours"))
    assert ownership(_facts(config={"error": "denied"}, admin_keys=False)) == (
        "unknown_needs_admin", ("unknown_needs_admin", "unreadable"))
    assert ownership(_facts(config_default={"error": "denied"}, config={"text": PRISTINE}, admin_keys=False)) == (
        "unknown_needs_admin", ("unknown_needs_admin", "unreadable"))
    absent = _facts(sshd_exe=False, service={"exists": False}, config={"absent": True},
                    config_default={"absent": True}, admin_keys=False)
    assert ownership(absent) == ("absent", ("not_applicable", "not_installed"))
    view = win_hosting.readiness(absent, NO_STATE)
    assert _state(view, "server_installed") == ("missing", "not_installed")
    assert _state(view, "password_login_off") == ("missing", "after_install")
    assert hosting_setup.plan_setup(view)["actions"][:3] == ["install_capability", "service", "firewall"]
    assert "password_off" in hosting_setup.plan_setup(view)["actions"]


def test_password_item_not_applicable_on_foreign_server():
    foreign = win_hosting.readiness(_facts(), NO_STATE)
    assert _state(foreign, "password_login_off") == ("not_applicable", "foreign_server")
    adoptable = win_hosting.readiness(_facts(config={"text": PRISTINE}, admin_keys=False), NO_STATE)
    item = _items(adoptable)["password_login_off"]
    assert (item["state"], item["code"]) == ("not_applicable", "adopted_server")
    assert "password_off" not in hosting_setup.plan_setup(adoptable)["actions"]
    own_on = win_hosting.readiness(_facts(config={"text": PRISTINE}), OWN_STATE)
    assert _state(own_on, "password_login_off") == ("missing", "password_on")
    assert "password_off" in hosting_setup.plan_setup(own_on)["actions"]
    own_off = win_hosting.readiness(_facts(), OWN_STATE)
    assert _state(own_off, "password_login_off") == ("ready", "password_off")
    only_one = win_hosting.readiness(_facts(config={"text": "PasswordAuthentication no\r\n" + PRISTINE}), OWN_STATE)
    assert _state(only_one, "password_login_off") == ("missing", "password_on")


def test_host_key_fingerprints_are_omitted_when_unreadable():
    view = win_hosting.readiness(_facts(host_fingerprints=None), OWN_STATE)
    assert view["first_connect"] == {"user": "anton", "computer": "DESKTOP-WP6", "fingerprints": [],
                                     "state": "unknown"}
    absent = win_hosting.readiness(_facts(sshd_exe=False, service={"exists": False}, config={"absent": True},
                                          config_default={"absent": True}, admin_keys=False), NO_STATE)
    assert absent["first_connect"] is None
