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
            item["offer"] = [{"id": f"{{{index}}}", "name": f"net{index}", "alias": f"if{index}", "index": index,
                              "to": "Private"} for index in offer]
        if item["id"] == "account_allowed":
            item["code"] = "not_in_openssh_users"
        if item["id"] == "server_installed":
            item["code"] = "not_installed"
    return {"supported": True, "items": items, "hosting": False, "receipt_present": False,
            "account": {"sid": USER_SID, "name": "anton", "is_admin_target": admin, "uac_admin": admin,
                        "elevation_type": 3 if admin else 1, "key_file": "administrators" if admin else "own",
                        "key_file_value": ""},
            "server": {"ownership": ownership, "own_install": own_install, "service_exists": ownership != "absent",
                       "config_sha256": "" if ownership == "absent" else "ab" * 32}}


EVERYTHING = _view("server_installed", "service_running_auto", "firewall_rule", "network_category",
                   "key_authorized", "password_login_off", ownership="absent", own_install=False, offer=(7,))


def _plans():
    yield "admin", hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"])
    standard = _view("service_running_auto", "firewall_rule", "account_allowed", "key_authorized",
                     admin=False, ownership="adoptable", own_install=False)
    yield "standard", hosting_setup.plan_setup(standard, key_line=KEYS[1])
    foreign = _view("service_running_auto", "firewall_rule", "account_allowed", "network_category",
                    admin=False, ownership="foreign", own_install=False, offer=(3,))
    yield "foreign", hosting_setup.plan_setup(foreign, key_line=KEYS[4], interfaces=["{3}"])
    for line in KEYS:
        yield line.split()[0], hosting_setup.plan_setup(_view("key_authorized"), key_line=line)


def _commands():
    for name, plan in _plans():
        yield name, script.copy_commands(plan)


def test_bootstrap_embeds_script_and_params_sha256_and_checks_before_setup():
    script_sha, params_sha = "ab" * 32, "cd" * 32
    text = script.bootstrap(STAGE, script_sha, params_sha, USER_SID)
    assert '"' not in text
    assert "$env:PSModulePath = " + script.MODULE_PATH in text
    assert text.index("$env:PSModulePath") < text.index("$ErrorActionPreference = 'Stop'")
    for name in ("script.ps1", "params.json", "result.json"):
        assert script.ps_quote(STAGE + "\\" + name) in text  # the path, quoted, its quote doubled
    assert "O''Brien" in text and "O'Brien" not in text.replace("O''Brien", "")
    assert script_sha.upper() in text.upper() and params_sha.upper() in text.upper()
    assert "ReadAllBytes(" not in text  # both staged files are read through the handles that hold them
    tamper = text.index("script_tampered")
    assert tamper < text.index("[ScriptBlock]::Create(")
    assert re.search(r"script_tampered.*?exit 3", text, re.S)
    run = text[text.index("[ScriptBlock]::Create("):]
    assert "-ParamsJson $paramsText" in run and f"-ParamsSha '{params_sha}'" in run and "-Result $Result" in run
    # The setup and undo scripts receive only those three values.
    for body in (script.SETUP_PS, script.UNDO_PS):
        assert re.search(r"param\(\s*\[string\]\$ParamsJson,\s*\[string\]\$ParamsSha,\s*\[IO\.FileStream\]\$Result\s*\)",
                         body)


def test_key_never_interpolated_into_script_bootstrap_or_argv(tmp_path):
    before = hashlib.sha256(script.SETUP_PS.encode("utf-8")).hexdigest()
    plan = hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"])
    staged = hosting_setup.stage_files(tmp_path, "setup", plan["params"])
    key_b64 = base64.b64encode(KEYS[0].encode("ascii")).decode("ascii")
    blob = KEYS[0].split()[1]
    assert hashlib.sha256(script.SETUP_PS.encode("utf-8")).hexdigest() == before
    assert (tmp_path / "script.ps1").read_bytes() == b"\xef\xbb\xbf" + script.SETUP_PS.encode("utf-8")
    params = json.loads((tmp_path / "params.json").read_bytes())
    assert params["key_b64"] == key_b64 and base64.b64decode(params["key_b64"]).decode("ascii") == KEYS[0]
    assert not (tmp_path / "result.json").exists()  # the elevated bootstrap creates it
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
    plan = hosting_setup.plan_setup(foreign, key_line=KEYS[0], interfaces=["{4}"])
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
        "version": 2, "op": "setup", "at": "2026-12-09T10:00:00Z", "target_sid": USER_SID, "server": "installed",
        "own_install": True, "installed": True, "service_before": None, "rule_name": script.RULE_NAME,
        "rule_created": True, "rule_before": None, "admin_keys_existed": False,
        "network_before": [{"id": "{7}", "name": "net7", "category": "Public"}], "group_added": False,
        "key_lines_added": {"admin": [win_hosting.line_sha256(KEYS[0])], "user": []}, "keys_set_aside": [],
        "config_lines_added": list(script.CONFIG_BLOCK),
        "sshd_config_sha256_before": "", "sshd_config_sha256_after": "ef" * 32,
    }
    receipt.update(changes)
    return receipt


def test_undo_params_come_from_a_validated_receipt():
    params = hosting_setup.undo_params(_receipt(), USER_SID)
    assert params["kind"] == "undo" and params["target_sid"] == USER_SID
    assert params["networks"] == [{"id": "{7}", "category": "Public"}]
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
    {"network_before": [{"id": "{7}", "name": "net7", "category": "DomainAuthenticated"}]},
    {"sshd_config_path": r"C:\ProgramData\ssh\sshd_config"},
    {"service_before": {"start_type": r"C:\Windows\System32\cmd.exe", "status": "Stopped"}},
    {"target_sid": "S-1-5-21-1-2-3-1002"},
    {"target_sid": "S-1-5-32-544"},
    {"key_lines_added": {"admin": ["not-a-hash"], "user": []}},
    {"key_lines_added": {"admin": [], "user": [], "other": []}},
    {"config_lines_added": ["PermitRootLogin yes"]},
    {"rule_created": False, "rule_before": {"enabled": True, "profile": ["Domain", "Everywhere"]}},
    {"admin_keys_existed": "no"},
    {"network_before": [{"id": "{7}'; Stop-Computer; '", "name": "x", "category": "Public"}]},
    {"version": 1},
    {"server": "foreign"},
    {"rule_before": {"enabled": True, "profile": ["Private"]}},  # recorded as both created and changed
    {"server": "untouched"},  # an install recorded for a server left alone
    {"admin_keys_existed": None},  # administrator keys without whether their file existed
    {"keys_set_aside": [""]},
])
def test_tampered_receipt_is_refused_before_elevation(change):
    with pytest.raises(win_hosting.HostingError) as caught:
        hosting_setup.undo_params(_receipt(**change), USER_SID)
    assert caught.value.code == "receipt_invalid" and caught.value.status == 409


def test_staging_writes_no_result_and_the_bootstrap_creates_it_new(tmp_path):
    """Astra A2: the elevated side never follows a name the account could plant. Staging leaves no result file;
    the bootstrap pins both staged files, refuses reparse points, creates the result with CreateNew, owned by
    Administrators and readable by the account, and writes through that one handle, also when it refuses."""
    plan = hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"])
    staged = hosting_setup.stage_files(tmp_path, "setup", plan["params"])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["params.json", "script.ps1"]
    text = staged["bootstrap"]
    assert "[IO.FileMode]::CreateNew" in text and "Truncate" not in text and "ReadAllBytes" not in text
    assert f"O:BAD:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FR;;;{USER_SID})" in text
    assert text.count("[IO.FileShare]::Read") == 2 and "ReparsePoint" in text
    assert text.index("ReparsePoint") < text.index("[IO.FileMode]::CreateNew") < text.index("script_tampered")
    assert re.search(r"\btry \{.*\} catch \{ exit 3 \}", text, re.S)
    tamper = text[text.index("script_tampered") - 200:text.index("exit 3", text.index("script_tampered"))]
    assert "$Result.Write(" in tamper and "params_sha256" in tamper
    run = text[text.index("[ScriptBlock]::Create("):]
    assert "-ParamsJson $paramsText" in run and f"-ParamsSha '{staged['params_sha256']}'" in run
    assert "-Result $Result" in run
    for body in (script.SETUP_PS, script.UNDO_PS):
        assert re.search(r"param\(\s*\[string\]\$ParamsJson,\s*\[string\]\$ParamsSha,\s*\[IO\.FileStream\]\$Result\s*\)",
                         body)
        assert "$R.params_sha256 = $ParamsSha" in body and "Truncate" not in body
    with pytest.raises(ValueError):
        script.bootstrap(str(tmp_path), "ab" * 32, "cd" * 32, "S-1-5-32-544")


def test_module_path_comes_from_the_system_folders():
    """Neon N8.3: the module path of the elevated bootstrap and the probe is built from the system's own folders,
    never from environment variables a caller could set."""
    assert script.MODULE_PATH == ("[Environment]::SystemDirectory + '\\WindowsPowerShell\\v1.0\\Modules;' + "
                                  "[Environment]::GetFolderPath('ProgramFiles') + '\\WindowsPowerShell\\Modules'")
    for text in (script.DETECT_PS, script.bootstrap(STAGE, "ab" * 32, "cd" * 32, USER_SID)):
        assert "$env:PSModulePath = " + script.MODULE_PATH in text and "$env:SystemRoot" not in text


def test_one_firewall_implementation_for_setup_and_copy():
    """Astra A8, A11: Setup and Copy commands share one rule snippet; it changes only an inbound allow rule for
    TCP port 22 exactly, never its direction or action, and records every field it changes as an array."""
    rule = script.RULE_PS
    assert rule.strip() in script.SETUP_PS
    assert "function Test-SshRule" in rule and "function Set-SshRule" in rule
    for check in ("[string]$Rule.Direction -ceq 'Inbound'", "[string]$Rule.Action -ceq 'Allow'",
                  "[string]$f.Protocol -ceq 'TCP'", "$ports.Count -eq 1", "$ports[0] -ceq '22'"):
        assert check in rule, check
    for text in (script.SETUP_PS, rule, *(text for _name, text in _commands())):
        for line in text.splitlines():
            if "Set-NetFirewallRule" in line:
                assert "-Direction" not in line and "-Action" not in line, line
    assert "profile = @(" in rule and "$(if ($rule) { @(" not in script.SETUP_PS
    admin = script.copy_commands(hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"]))
    assert "function Set-SshRule" in admin and "Set-SshRule" in admin.split("function Set-SshRule", 1)[1]


def test_network_steps_select_the_network_by_its_identity():
    """Astra A9: the consent names a network (its profile InstanceID and name), not an interface index; the script
    re-selects that network and leaves a changed one alone; Undo finds it by the same identity."""
    plan = hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"])
    assert plan["params"]["networks"] == [{"id": "{7}", "name": "net7"}]
    for body in (script.SETUP_PS, script.UNDO_PS):
        assert "-InterfaceIndex" not in body
        assert "InstanceID -ceq" in body
    assert "Name -ceq" in script.SETUP_PS and "skipped:network_changed" in script.SETUP_PS
    assert "Set-NetConnectionProfile -InputObject" in script.SETUP_PS
    text = script.copy_commands(plan)
    assert "InstanceID -ceq '{7}'" in text and "net7" not in text and "-InterfaceIndex" not in text
    for bad in ("{7}'; Stop-Computer; '", "x" * 65, ""):
        with pytest.raises(ValueError):
            script.copy_commands({**plan, "networks": [{"id": bad, "name": "x"}]})


def test_setup_rechecks_ownership_and_orders_the_server_steps():
    """Astra A7, Neon N5: under elevation Setup first re-reads the service and sshd_config it was planned from and
    changes nothing when they differ; the restrictions and the rule come before the service starts, which happens only
    when every earlier step and the verification passed; a failed verification after its edit puts the old bytes back."""
    body = script.SETUP_PS
    recheck = body.index("changed_since_check")
    for later in ("Add-WindowsCapability", "Add-ConfigBlock $Config", "Set-SshRule", "Set-Service -Name sshd",
                  "Restart-Service"):
        assert recheck < body.index(later), later
    order = [body.index(marker) for marker in ("$Actions -ccontains 'install_capability'",
                                               "$Actions -ccontains 'password_off'", "$Actions -ccontains 'admin_key'",
                                               "$Actions -ccontains 'add_585'", "$Actions -ccontains 'network_private'",
                                               "$Actions -ccontains 'firewall'", "'-T'", "$Actions -ccontains 'service'")]
    assert order == sorted(order)
    assert "skipped:earlier_failure" in body
    service = body[body.index("$Actions -ccontains 'service'"):]
    assert "Restart-Service" in service and "Restart-Service" not in body[:body.index("$Actions -ccontains 'service'")]
    assert "$PreEdit = [IO.File]::ReadAllBytes($Config)" in body
    assert body.index("$PreEdit = [IO.File]::ReadAllBytes($Config)") < body.index("Add-ConfigBlock $Config")
    assert "[IO.File]::WriteAllBytes($Config, $PreEdit)" in body


def test_config_block_keeps_a_byte_order_mark():
    """Carbon C4: the block goes after a UTF-8 byte order mark, and Undo gives back the file byte for byte, mark
    included."""
    add = script.CONFIG_PS[script.CONFIG_PS.index("function Add-ConfigBlock"):script.CONFIG_PS.index(
        "function Remove-ConfigBlock")]
    assert "[Array]::Copy($old, 0, $out, 0, $skip)" in add
    remove = script.CONFIG_PS[script.CONFIG_PS.index("function Remove-ConfigBlock"):]
    assert "$skip" in remove


def test_copy_commands_write_the_accounts_own_key_in_its_own_window():
    """Astra A2: the administrator block touches system paths only; the account's own key file is written by a
    separate block for a normal PowerShell window of that account, which refuses to run as anyone else or elevated."""
    standard = _view("service_running_auto", "firewall_rule", "account_allowed", "key_authorized", admin=False,
                     ownership="adoptable", own_install=False)
    text = script.copy_commands(hosting_setup.plan_setup(standard, key_line=KEYS[1]))
    admin, user = text.split("\n& {\n")[1:3] if text.count("\n& {\n") == 2 else ("", "")
    assert admin and user, text
    assert "$HOME" not in admin and "ProfileList" not in text and "/setowner" not in user
    assert f"[Security.Principal.WindowsIdentity]::GetCurrent().User.Value -cne '{USER_SID}'" in user
    assert "IsInRole([Security.Principal.SecurityIdentifier]'S-1-5-32-544')" in user
    assert "Join-Path $HOME '.ssh'" in user and f"*{USER_SID}:F" in user
    assert text.index("Run as administrator") < text.index("normal PowerShell window")


def test_a_custom_key_file_gets_no_written_key_and_copy_commands_name_it():
    """Astra A3: when sshd reads this account's keys from a file Setup does not write, neither Setup nor Copy
    commands write the key; Copy commands name the configured value and the line to add by hand."""
    view = _view("key_authorized")
    view["account"].update({"key_file": "custom", "key_file_value": "C:/keys/%u"})
    plan = hosting_setup.plan_setup(view, key_line=KEYS[0])
    assert plan["actions"] == [] and plan["key_by_hand"] is True and plan["user_key"] is False
    text = script.copy_commands(plan)
    assert "C:/keys/%u" in text and "administrators_authorized_keys" not in text
    assert any(line.startswith("#") and KEYS[0].split()[1] in line for line in text.splitlines())


def _between(body: str, start: str, end: str) -> str:
    return body[body.index(start):body.index(end, body.index(start))]


def test_every_connection_of_a_ticked_network_is_changed_and_checked():
    """Carbon RR1 N1: one network can show as several connection rows (one per interface). Setup changes and checks
    every row of the ticked network and Undo puts back and checks every row; a count other than one is never by
    itself a changed network, and a row still Private after Undo is a difference. One implementation serves both."""
    assert "function Get-NetworkRows" in script.NETWORK_PS
    for body in (script.SETUP_PS, script.UNDO_PS):
        assert script.NETWORK_PS.strip() in body
    setup = _between(script.SETUP_PS, "$Actions -ccontains 'network_private'", "$Actions -ccontains 'firewall'")
    assert "Set-NetworkPrivate" in setup and ".Count -ne 1" not in setup and "$p[0]" not in setup
    private = _between(script.NETWORK_PS, "function Set-NetworkPrivate", "\n}\n")
    assert "foreach ($row in" in private and "Get-NetworkRows" in private
    assert private.count("Get-NetworkRows") >= 2  # changed, then read again
    undo = script.UNDO_PS[script.UNDO_PS.index("foreach ($n in $P.networks)"):]
    assert "Set-NetworkPublic" in undo and "Get-NetworkDifference" in undo
    assert ".Count -ne 1" not in undo and ".Count -eq 1" not in undo and "$p[0]" not in undo
    difference = _between(script.NETWORK_PS, "function Get-NetworkDifference", "\n}\n")
    assert "Where-Object" in difference and ".Count -eq 1" not in difference


def test_a_new_servers_first_start_closes_only_an_inbound_tcp_22_rule():
    """Neon RR1 N2: before a freshly installed server's first start, Setup and Copy commands turn off a rule named
    OpenSSH-Server-In-TCP only when Test-SshRule finds it is the inbound allow rule for TCP port 22, and record its
    earlier state only then; any other rule of that name stays exactly as it was."""
    close = _between(script.RULE_PS, "function Close-SshRule", "\n}\n")
    assert close.index("Test-SshRule") < close.index("-Enabled False")
    assert close.index("Get-RuleBefore") < close.index("-Enabled False")
    first = _between(script.SETUP_PS, "if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) {",
                     "Start-Service -Name sshd")
    assert "Close-SshRule" in first and "-Enabled False" not in first and "Get-RuleBefore" not in first
    plan = hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"])
    text = script.copy_commands(plan)
    start = next(line for line in text.splitlines() if "Start-Service -Name sshd; Stop-Service" in line)
    assert "Close-SshRule" in start and "-Enabled False" not in start
    assert text.index("function Close-SshRule") < text.index(start)
    only_install = script.copy_commands({**plan, "actions": ["install_capability"]})
    assert "function Test-SshRule" in only_install and "function Close-SshRule" in only_install
