"""Windows hosting: the elevated PowerShell, its bootstrap, the quoting helpers and Copy commands.

The setup and undo scripts are constants; everything that varies travels in params.json, which the bootstrap
checks by SHA-256 together with the script before running anything. Copy commands repeat the same steps for an
administrator PowerShell window without a double quote, with SIDs instead of localized group names and with keys
written as ASCII by Set-Content.
"""

from __future__ import annotations

import base64
import hashlib
import json
import pathlib
import re

import pytest

from ouroboros import win_hosting
from ouroboros import win_hosting_script as script
from ouroboros import win_hosting_setup as hosting_setup

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "win_hosting"
KEYS = [line for line in (FIXTURES / "client_keys.pub").read_text(encoding="ascii").splitlines() if line]
USER_SID = "S-1-5-21-1004336348-1177238915-682003330-1001"
STAGE = r"C:\Users\O'Brien Ünal\AppData\Roaming\Ouroboros\data\state\win_hosting_stage\0123456789abcdef"
ELEVATED = ("install_capability", "service", "firewall", "network_private", "add_585", "admin_key", "password_off")


def _view(*missing, admin=True, ownership="ours", own_install=True, offer=()):
    items = [{"id": name, "state": "missing", "code": "x"} for name in missing]
    for item in items:
        if item["id"] == "network_category":
            item["offer"] = [{"index": index, "alias": f"if{index}", "name": f"net{index}", "to": "Private"}
                             for index in offer]
        if item["id"] == "account_allowed":
            item["code"] = "not_in_openssh_users"
        if item["id"] == "server_installed":
            item["code"] = "not_installed"
    return {"supported": True, "items": items, "hosting": False, "receipt_present": False,
            "account": {"sid": USER_SID, "name": "anton", "is_admin_target": admin, "uac_admin": admin,
                        "elevation_type": 3 if admin else 1},
            "server": {"ownership": ownership, "own_install": own_install}}


EVERYTHING = _view("server_installed", "service_running_auto", "firewall_rule", "network_category",
                   "key_authorized", "password_login_off", ownership="absent", own_install=False, offer=(7,))


def _plans():
    yield "admin", hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=[7])
    standard = _view("service_running_auto", "firewall_rule", "account_allowed", "key_authorized",
                     admin=False, ownership="adoptable", own_install=False)
    yield "standard", hosting_setup.plan_setup(standard, key_line=KEYS[1])
    foreign = _view("service_running_auto", "firewall_rule", "account_allowed", "network_category",
                    admin=False, ownership="foreign", own_install=False, offer=(3,))
    yield "foreign", hosting_setup.plan_setup(foreign, key_line=KEYS[4], interfaces=[3])
    for line in KEYS:
        yield line.split()[0], hosting_setup.plan_setup(_view("key_authorized"), key_line=line)


def _commands():
    for name, plan in _plans():
        yield name, script.copy_commands(plan)


def test_bootstrap_embeds_script_and_params_sha256_and_checks_before_setup():
    script_sha, params_sha = "ab" * 32, "cd" * 32
    text = script.bootstrap(STAGE, script_sha, params_sha)
    assert '"' not in text
    assert "$env:PSModulePath = $env:SystemRoot + '\\System32\\WindowsPowerShell\\v1.0\\Modules;' + " \
           "$env:ProgramFiles + '\\WindowsPowerShell\\Modules'" in text
    assert text.index("$env:PSModulePath") < text.index("$ErrorActionPreference = 'Stop'")
    for name in ("script.ps1", "params.json", "result.json"):
        assert script.ps_quote(STAGE + "\\" + name) in text  # the path, quoted, its quote doubled
    assert "O''Brien" in text and "O'Brien" not in text.replace("O''Brien", "")
    assert script_sha.upper() in text.upper() and params_sha.upper() in text.upper()
    assert text.count("[IO.File]::ReadAllBytes(") == 2
    tamper = text.index("script_tampered")
    assert tamper < text.index("[ScriptBlock]::Create(")
    assert re.search(r"script_tampered.*?exit 3", text, re.S)
    run = text[text.index("[ScriptBlock]::Create("):]
    assert "-ParamsJson $paramsText" in run and "-ResultPath " + script.ps_quote(STAGE + "\\result.json") in run
    # The setup and undo scripts receive only those two values.
    for body in (script.SETUP_PS, script.UNDO_PS):
        assert re.search(r"param\(\s*\[string\]\$ParamsJson,\s*\[string\]\$ResultPath\s*\)", body)


def test_key_never_interpolated_into_script_bootstrap_or_argv(tmp_path):
    before = hashlib.sha256(script.SETUP_PS.encode("utf-8")).hexdigest()
    plan = hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=[7])
    staged = hosting_setup.stage_files(tmp_path, "setup", plan["params"])
    key_b64 = base64.b64encode(KEYS[0].encode("ascii")).decode("ascii")
    blob = KEYS[0].split()[1]
    assert hashlib.sha256(script.SETUP_PS.encode("utf-8")).hexdigest() == before
    assert (tmp_path / "script.ps1").read_bytes() == b"\xef\xbb\xbf" + script.SETUP_PS.encode("utf-8")
    params = json.loads((tmp_path / "params.json").read_bytes())
    assert params["key_b64"] == key_b64 and base64.b64decode(params["key_b64"]).decode("ascii") == KEYS[0]
    assert (tmp_path / "result.json").read_bytes() == b""
    assert staged["script_sha256"] == hashlib.sha256((tmp_path / "script.ps1").read_bytes()).hexdigest()
    assert staged["params_sha256"] == hashlib.sha256((tmp_path / "params.json").read_bytes()).hexdigest()
    argv_text = hosting_setup.shell_parameters(staged["bootstrap"])
    decoded = base64.b64decode(argv_text.split()[-1]).decode("utf-16-le")
    for text in (script.SETUP_PS, script.UNDO_PS, staged["bootstrap"], argv_text, decoded):
        assert blob not in text and key_b64 not in text and KEYS[0] not in text
    assert argv_text.split()[:5] == ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand"]
    # Nothing in the params is a path or a command: the elevated script derives every path itself.
    for name, value in params.items():
        for text in (value if isinstance(value, list) else [value]):
            assert not re.search(r"[A-Za-z]:\\|\\\\|\.ps1|\.exe", str(text)), (name, text)
    assert set(params) <= script.SETUP_PARAM_KEYS


def test_copy_commands_contain_no_double_quote():
    for name, text in _commands():
        assert text.strip(), name
        assert not re.search("[\"\u201c\u201d\u201e]", text), name


def test_copy_commands_use_sids_not_localized_names():
    texts = dict(_commands())
    admin, standard = texts["admin"], texts["standard"]
    assert "*S-1-5-32-544" in admin and "*S-1-5-18" in admin
    assert "/setowner *S-1-5-32-544" in admin and "/inheritance:r" in admin
    assert "-SID 'S-1-5-32-585'" in standard and f"-Member '{USER_SID}'" in standard
    for name, text in texts.items():
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        assert not re.search(r"\b(Administrators|SYSTEM|BUILTIN|NT AUTHORITY|OpenSSH Users|Everyone)\b",
                             code, re.I), name


def test_copy_commands_never_use_append_redirect_or_add_content():
    for name, text in _commands():
        assert ">>" not in text and "Add-Content" not in text and "Out-File" not in text, name
        assert not re.search(r"(?<![-=<])>(?!=)", text.replace("->", "")), name
        writes = [line for line in text.splitlines() if "Set-Content" in line]
        assert writes, name
        assert all("-Encoding ascii" in line for line in writes), name
        assert "[Convert]::FromBase64String(" in text and "[Text.Encoding]::ASCII.GetString(" in text, name


def test_ps_call_form_is_ampersand_single_quoted_exit_lastexitcode():
    sshd = r"C:\Windows\System32\OpenSSH\sshd.exe"
    assert script.ps_call(sshd, "-T -C user=anton,host=localhost,addr=127.0.0.1") == (
        "& 'C:\\Windows\\System32\\OpenSSH\\sshd.exe' -T -C user=anton,host=localhost,addr=127.0.0.1; "
        "exit $LASTEXITCODE")
    assert script.ps_call(sshd, ["-t"]) == "& 'C:\\Windows\\System32\\OpenSSH\\sshd.exe' -t; exit $LASTEXITCODE"
    for bad in ("-T; Remove-Item x", "$x", "a'b", 'a"b', "a`b", "(x)", "a|b", "a&b", "-T  -C", ""):
        with pytest.raises(ValueError):
            script.ps_call(sshd, bad)
    found = script.ps_discover_call("peer-accept --check")
    assert '"' not in found
    assert found.endswith("if ($c) { & $c peer-accept --check; exit $LASTEXITCODE } else "
                          "{ [Console]::Error.WriteLine('ouroboros_cli_not_found'); exit 127 }")
    locations = [found.index(part) for part in ("'Ouroboros\\bin\\ouroboros.cmd'",
                                                 "'Programs\\Ouroboros\\bin\\ouroboros.cmd'",
                                                 "$env:ProgramFiles", "Get-Command")]
    assert locations == sorted(locations)
    with pytest.raises(ValueError):
        script.ps_discover_call("x; y")


def test_ps_quote_doubles_single_quote_and_refuses_newline_nul():
    assert script.ps_quote("O'Brien") == "'O''Brien'"
    assert script.ps_quote("") == "''"
    # PowerShell reads the typographic single quotes as quotes too.
    assert script.ps_quote("a\u2019b\u2018c") == "'a\u2019\u2019b\u2018\u2018c'"
    assert script.ps_quote("Ünal $x `n") == "'Ünal $x `n'"
    for bad in ("a\nb", "a\rb", "a\x00b"):
        with pytest.raises(ValueError):
            script.ps_quote(bad)
    assert script.ps_encoded("Write-Output 1") == base64.b64encode("Write-Output 1".encode("utf-16-le")).decode()


def test_no_clientaliveinterval_anywhere():
    word = re.compile("clientalive", re.I)
    for text in (script.SETUP_PS, script.UNDO_PS, script.KEYS_PS, script.DETECT_PS,
                 *(text for _name, text in _commands())):
        assert not word.search(text)
    for module in (win_hosting, hosting_setup, script):
        assert not word.search(pathlib.Path(module.__file__).read_text(encoding="utf-8"))


def test_password_off_sets_both_directives_only_when_own_install():
    """Password and keyboard-interactive login go off together. Before OpenSSH 8.7 (the server Windows 10, Windows 11
    before 24H2 and Windows Server 2022 install) ChallengeResponseAuthentication, on by default, turns
    keyboard-interactive back on whatever KbdInteractiveAuthentication says; from 8.7 it is another name for
    KbdInteractiveAuthentication. So the block sets it too, and a rerun compares every line of the block."""
    assert script.CONFIG_BLOCK == ("# Added by Ouroboros hosting setup", "PasswordAuthentication no",
                                   "KbdInteractiveAuthentication no", "ChallengeResponseAuthentication no")
    for line in script.CONFIG_BLOCK:
        assert script.ps_quote(line) in script.SETUP_PS and script.ps_quote(line) in script.UNDO_PS
    assert "Select-Object -First $Block.Count" in script.CONFIG_PS and "-First 3" not in script.CONFIG_PS
    ours = win_hosting.parse_sshd_access("\r\n".join(script.CONFIG_BLOCK) + "\r\nChallengeResponseAuthentication yes\r\n")
    assert (ours["password_authentication"], ours["kbd_interactive_authentication"]) == ("no", "no")
    own = hosting_setup.plan_setup(_view("password_login_off"))
    assert own["actions"] == ["password_off"]
    adopted = hosting_setup.plan_setup(_view("password_login_off", own_install=False))
    assert adopted["actions"] == []
    fresh = hosting_setup.plan_setup(EVERYTHING)
    assert "install_capability" in fresh["actions"] and "password_off" in fresh["actions"]
    text = script.copy_commands(own)
    assert all(line in text for line in script.PASSWORD_LINES)
    # An adoptable server keeps its password login; the lines that would turn it off are shown, not run.
    adoptable = hosting_setup.plan_setup(_view("firewall_rule", ownership="adoptable", own_install=False))
    offered = script.copy_commands(adoptable)
    assert "password_off" not in adoptable["actions"] and "add these lines" in offered
    for line in script.PASSWORD_LINES:
        assert all(row.lstrip().startswith("#") for row in offered.splitlines() if line in row)
        assert line in offered


def test_foreign_server_plan_excludes_service_rule_and_config_actions():
    foreign = _view("service_running_auto", "firewall_rule", "password_login_off", "account_allowed",
                    "network_category", "key_authorized", admin=False, ownership="foreign", own_install=False,
                    offer=(4,))
    plan = hosting_setup.plan_setup(foreign, key_line=KEYS[0], interfaces=[4])
    assert plan["actions"] == ["network_private", "add_585"]
    assert plan["user_key"] is True and plan["foreign"] is True
    assert set(plan["manual"]) == {"service_running_auto", "firewall_rule"}
    admin_foreign = hosting_setup.plan_setup(_view("service_running_auto", "firewall_rule", "key_authorized",
                                                 ownership="foreign", own_install=False), key_line=KEYS[0])
    assert admin_foreign["actions"] == ["admin_key"]
    for name in ("install_capability", "service", "firewall", "password_off"):
        assert name not in plan["actions"] and name not in admin_foreign["actions"]
    # Run as copied commands, the owner's own choice, those steps stay visible but marked.
    text = script.copy_commands(plan)
    assert "Set-Service" in text and text.index("set up outside Ouroboros") < text.index("Set-Service")


def test_cmd_template_is_encodedcommand_without_quotes():
    ps = script.ps_call(r"C:\Windows\System32\OpenSSH\sshd.exe", "-t")
    line = script.cmd_template(ps)
    head, encoded = line.rsplit(" ", 1)
    assert head == "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand"
    assert base64.b64decode(encoded).decode("utf-16-le") == ps
    assert '"' not in line and "'" not in line


def _receipt(**changes):
    receipt = {
        "version": 1, "op": "setup", "at": "2026-12-09T10:00:00Z", "target_sid": USER_SID, "server": "installed",
        "own_install": True, "capability_installed_by_us": True, "service_existed": False,
        "start_type_before": None, "status_before": None, "rule_name": script.RULE_NAME, "rule_existed": False,
        "rule_enabled_before": None, "rule_profile_before": None, "admin_keys_existed": False,
        "network_before": [{"index": 7, "alias": "Wi-Fi", "category": "Public"}], "group_added": False,
        "key_lines_added": {"admin": [win_hosting.line_sha256(KEYS[0])], "user": []},
        "config_lines_added": list(script.CONFIG_BLOCK),
        "sshd_config_sha256_before": "", "sshd_config_sha256_after": "ef" * 32,
    }
    receipt.update(changes)
    return receipt


def test_undo_params_come_from_a_validated_receipt():
    params = hosting_setup.undo_params(_receipt(), USER_SID)
    assert params["kind"] == "undo" and params["target_sid"] == USER_SID
    assert params["network_before"] == [{"index": 7, "category": "Public"}]
    assert params["key_sha_admin"] == [win_hosting.line_sha256(KEYS[0])] and params["remove_config_block"] is True
    assert params["admin_keys_existed"] is False
    assert set(params) <= script.UNDO_PARAM_KEYS
    for name, value in params.items():
        assert not re.search(r"[A-Za-z]:\\|\\\\", json.dumps(value)), name


def test_undo_removes_an_administrators_key_file_it_created_once_no_key_is_left():
    """Setup records whether administrators_authorized_keys existed. Undo deletes a file Setup created once no key
    line is left in it (that file alone marks a server set up outside Ouroboros), and keeps one that existed before
    or still holds other keys."""
    assert "$B.admin_keys_existed = [bool](Test-Path -LiteralPath $AdminKeys -PathType Leaf)" in script.SETUP_PS
    assert "admin_keys_existed" in script.UNDO_PARAM_KEYS
    removal = re.search(r"if \(-not \$P\.admin_keys_existed -and @\(Read-KeyLines \$AdminKeys\)\.Count -eq 0\) "
                        r"\{ Remove-Item -LiteralPath \$AdminKeys -Force \}", script.UNDO_PS)
    assert removal and script.UNDO_PS.index("Update-KeysFile $AdminKeys ''") < removal.start()
    assert "$D.admin_keys_file = " in script.UNDO_PS


@pytest.mark.parametrize("change", [
    {"extra": 1},
    {"rule_name": "Remote Desktop - User Mode (TCP-In)"},
    {"network_before": [{"index": 7, "alias": "Wi-Fi", "category": "DomainAuthenticated"}]},
    {"sshd_config_path": r"C:\ProgramData\ssh\sshd_config"},
    {"start_type_before": r"C:\Windows\System32\cmd.exe"},
    {"target_sid": "S-1-5-21-1-2-3-1002"},
    {"target_sid": "S-1-5-32-544"},
    {"key_lines_added": {"admin": ["not-a-hash"], "user": []}},
    {"key_lines_added": {"admin": [], "user": [], "other": []}},
    {"config_lines_added": ["PermitRootLogin yes"]},
    {"rule_profile_before": ["Domain", "Everywhere"]},
    {"admin_keys_existed": "no"},
    {"network_before": [{"index": "7; Stop-Computer", "alias": "x", "category": "Public"}]},
    {"version": 2},
])
def test_tampered_receipt_is_refused_before_elevation(change):
    with pytest.raises(win_hosting.HostingError) as caught:
        hosting_setup.undo_params(_receipt(**change), USER_SID)
    assert caught.value.code == "receipt_invalid" and caught.value.status == 409
