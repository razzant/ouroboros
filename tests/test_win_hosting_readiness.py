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

from ouroboros import win_hosting, win_hosting_copy, win_hosting_script
from ouroboros import win_hosting_setup as hosting_setup

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "win_hosting"
PRISTINE = (FIXTURES / "sshd_config.pristine").read_text(encoding="ascii")
USER_SID = "S-1-5-21-1004336348-1177238915-682003330-1001"
KEY = (FIXTURES / "client_keys.pub").read_text(encoding="ascii").splitlines()[0]

ADMIN = {"sid": USER_SID, "name": "example", "domain": "DESKTOP-WP6", "profile": r"C:\Users\example",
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
    assert ready["first_connect"] == {"user": "example", "computer": "DESKTOP-WP6", "state": "ready",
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
    profiles = [{"index": 7, "alias": "Wi-Fi", "name": "Cafe Guest", "category": "Public", "instance_id": "{7}"},
                {"index": 9, "alias": "Ethernet", "name": "corp.example", "category": "DomainAuthenticated",
                 "instance_id": "{9}"},
                {"index": 11, "alias": "Ethernet 2", "name": "Home", "category": "Private", "instance_id": "{11}"}]
    view = win_hosting.readiness(_facts(profiles=profiles), OWN_STATE)
    item = _items(view)["network_category"]
    assert (item["state"], item["code"]) == ("missing", "public_network")
    assert item["offer"] == [{"id": "{7}", "name": "Cafe Guest", "alias": "Wi-Fi", "index": 7, "to": "Private"}]
    plan = hosting_setup.plan_setup(view, interfaces=["{7}", "{9}", "{11}", "{42}"])
    assert plan["params"]["networks"] == [{"id": "{7}", "name": "Cafe Guest"}]  # a ticked Public one, never a domain one
    assert "network_private" in plan["actions"]
    assert hosting_setup.plan_setup(view, interfaces=[])["params"]["networks"] == []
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
    assert view["first_connect"] == {"user": "example", "computer": "DESKTOP-WP6", "fingerprints": [],
                                     "state": "unknown"}
    absent = win_hosting.readiness(_facts(sshd_exe=False, service={"exists": False}, config={"absent": True},
                                          config_default={"absent": True}, admin_keys=False), NO_STATE)
    assert absent["first_connect"] is None


def test_key_item_reads_active_entries_only():
    """Astra A17: a key line without a comment is a key; a commented-out line is not."""
    bare = " ".join(KEY.split()[:2])

    def key_item(text: str) -> tuple[str, str]:
        facts = _facts(account=dict(STANDARD), members_585=[USER_SID],
                       user_keys={"data": text.encode("ascii"), "problem": ""})
        return _state(win_hosting.readiness(facts, OWN_STATE), "key_authorized")

    assert key_item(f"{bare}\r\n") == ("ready", "keys_present")
    assert key_item(f"# {KEY}\r\n") == ("missing", "no_keys")
    assert key_item(f'no-pty,from="10.0.0.1 10.0.0.2" {KEY}\r\n') == ("ready", "keys_present")


def test_token_user_buffer_stays_alive_until_its_sid_is_copied(monkeypatch):
    """Astra A15: the TOKEN_USER buffer the SID points into is kept until the SID bytes are copied out."""
    import ctypes

    from ouroboros import platform_layer, platform_tcp_owner

    freed, buffers = set(), {}

    class Tracked(ctypes.c_char * 256):
        def __del__(self):
            freed.add(id(self))

    def make(size):
        assert size <= 256
        return Tracked()

    class Advapi:
        def OpenProcessToken(self, process, access, token):
            return 1

        def GetTokenInformation(self, token, info_class, buffer, size, returned):
            if buffer is None:
                returned._obj.value = 64
                return 0
            buffers[info_class] = id(buffer)
            if info_class == 1:
                ctypes.c_void_p.from_buffer(buffer).value = ctypes.addressof(buffer) + 16
            elif info_class == 18:
                ctypes.c_uint32.from_buffer(buffer).value = 3
            return 1

    class Kernel:
        def GetCurrentProcess(self):
            return 0

        def CloseHandle(self, handle):
            return 1

    def sid_at(address):
        assert buffers[1] not in freed, "the TOKEN_USER buffer was freed before its SID was copied"
        return win_hosting.sid_bytes(USER_SID)

    monkeypatch.setattr(ctypes, "create_string_buffer", make)
    monkeypatch.setattr(platform_layer, "_advapi32", Advapi(), raising=False)
    monkeypatch.setattr(platform_layer, "_kernel32", Kernel(), raising=False)
    monkeypatch.setattr(platform_tcp_owner, "_sid_bytes", sid_at)
    facts = win_hosting._token_facts()
    assert facts["sid"] == USER_SID and facts["elevation_type"] == 3 and facts["groups"] == []


def test_password_off_needs_all_three_directives():
    """Carbon C6 / Neon N8.2: before OpenSSH 8.7 ChallengeResponseAuthentication turns keyboard-interactive login
    back on, so it is read on its own and all three must say no."""
    text = "\r\n".join(win_hosting_script.PASSWORD_LINES[:2]) + "\r\nChallengeResponseAuthentication yes\r\n" + PRISTINE
    access = win_hosting.parse_sshd_access(text)
    assert access["kbd_interactive_authentication"] == "no"
    assert access["challenge_response_authentication"] == "yes"
    assert _state(win_hosting.readiness(_facts(config={"text": text}), OWN_STATE), "password_login_off") == (
        "missing", "password_on")
    assert _state(win_hosting.readiness(_facts(), OWN_STATE), "password_login_off") == ("ready", "password_off")


def test_key_file_follows_the_effective_authorized_keys_file():
    """Astra A3: the key file Setup writes is the one sshd reads for this account; anything else is not written."""
    custom = PRISTINE.replace("__PROGRAMDATA__/ssh/administrators_authorized_keys", "C:/keys/%u")
    access = win_hosting.parse_sshd_access(custom)
    assert (access["admin_keys_file"], access["user_keys_file"]) == ("custom", "own")
    assert access["admin_keys_value"] == "C:/keys/%u"
    view = win_hosting.readiness(_facts(config={"text": custom}), OWN_STATE)
    assert _state(view, "key_authorized") == ("missing", "custom_key_file")
    assert view["account"]["key_file"] == "custom"
    plan = hosting_setup.plan_setup(view, key_line=KEY)
    assert "admin_key" not in plan["actions"] and plan["key_by_hand"] is True
    assert win_hosting.parse_sshd_access(PRISTINE.split("Match Group")[0])["admin_keys_file"] == "custom"
    assert win_hosting.parse_sshd_access(PRISTINE)["admin_keys_file"] == "administrators"
    elsewhere = PRISTINE.replace("AuthorizedKeysFile\t.ssh/authorized_keys", "AuthorizedKeysFile\t.ssh/keys_%u")
    standard = win_hosting.readiness(_facts(config={"text": elsewhere}, account=dict(STANDARD), members_585=[USER_SID],
                                            user_keys={"data": (KEY + "\r\n").encode(), "problem": ""}), OWN_STATE)
    assert _state(standard, "key_authorized") == ("missing", "custom_key_file")
    assert hosting_setup.plan_setup(standard, key_line=KEY)["user_key"] is False
    included = (FIXTURES / "sshd_config.include").read_text(encoding="ascii")
    assert _state(win_hosting.readiness(_facts(config={"text": included}), OWN_STATE), "key_authorized") == (
        "unknown_needs_admin", "key_file_unknown")
    # A fresh install reads the stock configuration: the administrators' file.
    absent = win_hosting.readiness(_facts(sshd_exe=False, service={"exists": False}, config={"absent": True},
                                          config_default={"absent": True}, admin_keys=False), NO_STATE)
    assert absent["account"]["key_file"] == "administrators"
    assert "admin_key" in hosting_setup.plan_setup(absent, key_line=KEY)["actions"]


def test_key_files_set_per_match_block_name_no_file_for_this_account():
    """RR2 A3: when another Match block sets AuthorizedKeysFile, which file sshd reads depends on that block; neither
    the view nor Copy commands name one of them as this account's file, and Copy commands point at ``sshd -T``."""
    by_match = PRISTINE + "Match User build\r\n    AuthorizedKeysFile C:/ci/keys_%u\r\n"
    access = win_hosting.parse_sshd_access(by_match)
    assert access["keys_by_match"] is True and (access["admin_keys_value"], access["user_keys_value"]) == ("", "")
    assert (access["admin_keys_file"], access["user_keys_file"]) == ("custom", "custom")
    for account in (ADMIN, STANDARD):
        view = win_hosting.readiness(_facts(config={"text": by_match}, account=dict(account), members_585=[USER_SID]),
                                     OWN_STATE)
        assert view["account"]["key_file"] == "custom" and view["account"]["key_file_value"] == ""
        assert view["account"]["key_file_by_match"] is True
        plan = hosting_setup.plan_setup(view, key_line=KEY)
        assert plan["key_by_hand"] is True and "admin_key" not in plan["actions"] and plan["user_key"] is False
        text = win_hosting_copy.copy_commands(plan)
        assert "C:/ci/keys_%u" not in text and "reads this account's keys from" not in text
        assert "inside a Match block" in text and "-T -C 'user=" in text and "Select-String authorizedkeysfile" in text
        assert '"' not in text
    plain = win_hosting.parse_sshd_access(PRISTINE)
    assert plain["keys_by_match"] is False
    assert plain["admin_keys_value"] == "__PROGRAMDATA__/ssh/administrators_authorized_keys"


def test_only_a_rule_for_exactly_tcp_22_counts():
    """Astra A8: a rule that also lets other ports in is not the SSH server's rule."""
    wider = _facts(rule={**_facts()["rule"], "local_ports": ["22", "2222"]})
    assert _state(win_hosting.readiness(wider, OWN_STATE), "firewall_rule") == ("missing", "rule_not_tcp22")
    assert _state(win_hosting.readiness(_facts(), OWN_STATE), "firewall_rule") == ("ready", "domain_private")


def test_network_consent_names_the_network_not_the_interface():
    """Astra A9: the ticked network is the profile's id and name; an interface index alone is never consent."""
    profiles = [{"index": 7, "alias": "Wi-Fi", "name": "Cafe Guest", "category": "Public",
                 "instance_id": "{5C1A4B4E-0D35-4E8E-9A51-3F1C0A1D2B3C}"},
                {"index": 8, "alias": "Wi-Fi 2", "name": "No id", "category": "Public", "instance_id": "bad id!"}]
    view = win_hosting.readiness(_facts(profiles=profiles), OWN_STATE)
    item = _items(view)["network_category"]
    assert item["offer"] == [{"id": "{5C1A4B4E-0D35-4E8E-9A51-3F1C0A1D2B3C}", "name": "Cafe Guest", "alias": "Wi-Fi",
                              "index": 7, "to": "Private"}]
    plan = hosting_setup.plan_setup(view, interfaces=["{5C1A4B4E-0D35-4E8E-9A51-3F1C0A1D2B3C}", 7, "bad id!"])
    assert plan["params"]["networks"] == [{"id": "{5C1A4B4E-0D35-4E8E-9A51-3F1C0A1D2B3C}", "name": "Cafe Guest"}]
    assert "network_private" in plan["actions"]
    assert "network_private" not in hosting_setup.plan_setup(view, interfaces=[7])["actions"]


def test_a_server_ouroboros_installed_stays_its_own_after_undo():
    """Carbon C4: Undo keeps the record that Ouroboros installed this server, so the next Setup turns password login
    off again instead of adopting it as somebody else's."""
    stock = _facts(config={"text": PRISTINE}, admin_keys=False)
    view = win_hosting.readiness(stock, {**NO_STATE, "installed_by_ouroboros": True})
    assert (view["server"]["ownership"], view["server"]["own_install"]) == ("ours", True)
    assert _state(view, "password_login_off") == ("missing", "password_on")
    assert "password_off" in hosting_setup.plan_setup(view)["actions"]
    assert win_hosting.readiness(stock, NO_STATE)["server"]["ownership"] == "adoptable"


def test_readiness_reports_what_setup_checks_again_under_elevation():
    """Astra A7: the elevated step compares the service, the configuration and whether the administrators' key file
    exists (it alone turns a stock server into one set up by hand) with what this check saw."""
    import hashlib

    view = win_hosting.readiness(_facts(config={"text": PRISTINE, "sha256": hashlib.sha256(b"x").hexdigest()}),
                                 OWN_STATE)
    assert view["server"]["service_exists"] is True
    assert view["server"]["config_sha256"] == hashlib.sha256(b"x").hexdigest()
    absent = win_hosting.readiness(_facts(sshd_exe=False, service={"exists": False}, config={"absent": True},
                                          config_default={"absent": True}, admin_keys=False), NO_STATE)
    assert (absent["server"]["service_exists"], absent["server"]["config_sha256"]) == (False, "")
    unread = win_hosting.readiness(_facts(config={"error": "denied"}), OWN_STATE)
    assert unread["server"]["config_sha256"] is None
    assert absent["server"]["admin_keys_exists"] is False and view["server"]["admin_keys_exists"] is not None
    plan = hosting_setup.plan_setup(absent)
    assert plan["params"]["expect"] == {"service_exists": False, "config_sha256": "", "admin_keys_exists": False}
    assert plan["params"]["own_install"] is True


def test_one_network_on_two_connections_is_offered_planned_and_judged_once():
    """Carbon RR1 N1: a network the computer reaches through two interfaces is one connection profile with one row
    per interface. It is offered once, naming both interfaces, planned once, and stays missing while any of its rows
    is still Public."""
    rows = [{"index": 7, "alias": "Ethernet", "name": "Home LAN", "category": "Public", "instance_id": "{7}"},
            {"index": 12, "alias": "Wi-Fi", "name": "Home LAN", "category": "Public", "instance_id": "{7}"},
            {"index": 9, "alias": "Wi-Fi 2", "name": "Cafe", "category": "Public", "instance_id": "{9}"}]
    view = win_hosting.readiness(_facts(profiles=rows), OWN_STATE)
    offer = _items(view)["network_category"]["offer"]
    assert [(entry["id"], entry["name"], entry["alias"]) for entry in offer] == [
        ("{7}", "Home LAN", "Ethernet, Wi-Fi"), ("{9}", "Cafe", "Wi-Fi 2")]
    plan = hosting_setup.plan_setup(view, interfaces=["{7}", "{7}"])
    assert plan["params"]["networks"] == [{"id": "{7}", "name": "Home LAN"}]
    half = [{**rows[0], "category": "Private"}, rows[1]]
    assert hosting_setup._still_missing(win_hosting.readiness(_facts(profiles=half), OWN_STATE), plan) == [
        "network_private"]
    both = [{**rows[0], "category": "Private"}, {**rows[1], "category": "Private"}]
    assert hosting_setup._still_missing(win_hosting.readiness(_facts(profiles=both), OWN_STATE), plan) == []


def test_a_server_now_set_up_by_hand_is_never_called_ouroboros_installed(tmp_path):
    """Neon RR1 N4: Ouroboros installed this server once and Undo ran; the owner then changed sshd_config, so the
    server is somebody else's. A key authorized now records no install, and readiness (which the Undo dialog reads)
    never calls that server Ouroboros's install."""
    sid, line = USER_SID, KEY
    win_hosting.save_state(tmp_path, hosting=False, receipt=None, installed_by_ouroboros=True)
    hosting_setup._record_user_key(tmp_path, sid, {"sha": win_hosting.line_sha256(line)})
    recorded = win_hosting.load_state(tmp_path)["receipt"]
    assert (recorded["server"], recorded["own_install"]) == ("untouched", False)
    blank = hosting_setup._blank_receipt(sid)
    keys_only = {"version": 2, "kind": "setup", "complete": True, "outcome": "applied", "error": "", "errors": {},
                 "actions": {"admin_key": "applied"}, "key_lines_added": [win_hosting.line_sha256(line)],
                 "changes": {"installed": False, "service_before": None, "rule_created": False, "rule_before": None,
                             "network_before": [], "group_added": False, "admin_keys_existed": True},
                 "config_lines_added": [], "sshd_config_sha256_before": "", "sshd_config_sha256_after": ""}
    merged = hosting_setup._merge_result(None, keys_only, target_sid=sid, own_install=True)
    assert (merged["server"], merged["own_install"]) == ("untouched", False)
    started = {**keys_only, "actions": {"service": "applied"}, "key_lines_added": [],
               "changes": {**keys_only["changes"], "service_before": {"start_type": "Disabled", "status": "Stopped"}}}
    assert hosting_setup._merge_result(None, started, target_sid=sid, own_install=True)["own_install"] is True
    assert hosting_setup._merge_result(None, started, target_sid=sid, own_install=False)["own_install"] is False
    edited = _facts(config={"text": "PasswordAuthentication no\r\n" + PRISTINE}, admin_keys=False)
    old = {**blank, "own_install": True, "key_lines_added": {"admin": [], "user": [win_hosting.line_sha256(line)]}}
    for receipt in (None, {**blank, "key_lines_added": old["key_lines_added"]}, old):
        state = {**NO_STATE, "installed_by_ouroboros": True, "receipt": receipt}
        view = win_hosting.readiness(edited, state)
        assert (view["server"]["ownership"], view["server"]["own_install"]) == ("foreign", False), receipt
