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
import shutil
import subprocess
import sys

import pytest

from ouroboros import win_hosting, win_hosting_copy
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
            "account": {"sid": USER_SID, "name": "example", "is_admin_target": admin, "uac_admin": admin,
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
        yield name, win_hosting_copy.copy_commands(plan)


def _generated():
    """Every PowerShell text Ouroboros produces whole: the elevated scripts, the probe, a bootstrap and the Copy
    commands of each plan (an own server's password and start steps, and a key file named in a Match block, too)."""
    yield from (("setup", script.SETUP_PS), ("undo", script.UNDO_PS), ("detect", script.DETECT_PS),
                ("bootstrap", script.bootstrap(STAGE, "ab" * 32, "cd" * 32, USER_SID)))
    yield from ((f"copy-{name}", text) for name, text in _commands())
    own = hosting_setup.plan_setup(_view("service_running_auto", "password_login_off"), key_line=KEYS[0])
    by_hand = {**hosting_setup.plan_setup(_view("key_authorized", admin=False), key_line=KEYS[1]),
               "key_by_hand": True, "key_file_by_match": True, "login_name": "example"}
    yield from (("copy-own", win_hosting_copy.copy_commands(own)), ("copy-by-hand", win_hosting_copy.copy_commands(by_hand)))


# The end of RULE_PS before RR2 fix 3: a function's leftover tail after Get-SshExposure (a quoted rule name, a
# return and a brace). The parser must report it, so a run that reports nothing proves the parser really read.
_BROKEN_TAIL = "    return ''\n}\nOpenSSH-Server-In-TCP' -Enabled False\n    return $before\n}\n"


def _powershell() -> str:
    """On Windows, the Windows PowerShell 5.1 the elevated step and the owner's window use; elsewhere a real ``pwsh``
    when one is installed, else ``""``."""
    if sys.platform == "win32":
        return win_hosting.windows_paths()["powershell"]
    return shutil.which("pwsh") or ""


_PARSE_ONLY = r"""[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::Out.WriteLine('version:' + $PSVersionTable.PSVersion.Major)
foreach ($path in $paths) {
    $tokens, $errors = $null, $null
    $null = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)
    foreach ($e in $errors) { [Console]::Out.WriteLine((Split-Path -Leaf $path) + ':' + $e.Extent.StartLineNumber + ': ' + $e.Message) }
}
"""


@pytest.mark.skipif(not _powershell(), reason="no PowerShell on this computer (Windows always has Windows PowerShell 5.1)")
def test_the_powershell_parser_reads_every_generated_script_without_an_error(tmp_path):
    """RR2 fix 3: PowerShell's own language parser reads each complete generated text (Setup, Undo, the probe, a
    bootstrap and the Copy commands of every plan) from a file and reports its syntax errors; nothing is run
    (``Parser.ParseFile`` only builds the syntax tree; the paths travel in an encoded command, so no script file runs).
    On Windows that is Windows PowerShell 5.1. The broken tail is the control."""
    texts = dict(_generated())
    assert {"setup", "undo", "detect", "bootstrap", "copy-admin", "copy-own", "copy-by-hand"} <= set(texts)
    paths = []
    for name, text in [*texts.items(), ("control", "function Get-SshExposure {\n" + _BROKEN_TAIL)]:
        path = tmp_path / f"{name}.ps1"
        path.write_text(text, encoding="utf-8-sig")
        paths.append(script.ps_quote(str(path)))
    command = "$paths = @(" + ", ".join(paths) + ")\n" + _PARSE_ONLY
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    done = subprocess.run([_powershell(), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                          capture_output=True, encoding="utf-8", errors="replace", timeout=120,
                          stdin=subprocess.DEVNULL, check=True)
    rows = [row for row in done.stdout.splitlines() if row.strip()]
    assert rows and rows[0].startswith("version:"), (rows, done.stderr)
    if sys.platform == "win32":
        assert rows[0] == "version:5", rows[0]
    errors = rows[1:]
    assert errors and all(row.startswith("control.ps1:") for row in errors), errors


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
        assert "Set-Content" not in text, name  # a key file is written by Update-KeysFile, byte for byte
        assert "[Convert]::FromBase64String(" in text and "[Text.Encoding]::ASCII.GetString(" in text, name


def test_ps_call_form_is_ampersand_single_quoted_exit_lastexitcode():
    sshd = r"C:\Windows\System32\OpenSSH\sshd.exe"
    assert script.ps_call(sshd, "-T -C user=example,host=localhost,addr=127.0.0.1") == (
        "& 'C:\\Windows\\System32\\OpenSSH\\sshd.exe' -T -C user=example,host=localhost,addr=127.0.0.1; "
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
    text = win_hosting_copy.copy_commands(own)
    assert all(line in text for line in script.PASSWORD_LINES)
    # An adoptable server keeps its password login; the lines that would turn it off are shown, not run.
    adoptable = hosting_setup.plan_setup(_view("firewall_rule", ownership="adoptable", own_install=False))
    offered = win_hosting_copy.copy_commands(adoptable)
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
    text = win_hosting_copy.copy_commands(plan)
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
        "key_lines_added": {"admin": [win_hosting.line_sha256(KEYS[0])], "user": []}, "rule_scope_sha256": "",
        "config_lines_added": list(script.CONFIG_BLOCK),
        "sshd_config_sha256_before": "", "sshd_config_sha256_after": "ef" * 32,
    }
    receipt.update(changes)
    return receipt


def test_undo_params_come_from_a_validated_receipt():
    params = hosting_setup.undo_params(_receipt(rule_scope_sha256="ab" * 32), USER_SID)
    assert params["kind"] == "undo" and params["target_sid"] == USER_SID and params["rule_scope_sha256"] == "ab" * 32
    assert params["networks"] == [{"id": "{7}", "name": "net7", "category": "Public"}]  # RR2 A12: by identity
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
    # The removal happens inside the writer, under its lock, only for a file Setup created and none of whose lines
    # holds anything but blanks.
    assert "Update-KeysFile $AdminKeys '' $shas -DropEmpty:(-not $P.admin_keys_existed)" in script.UNDO_PS
    writer = _between(script.KEYS_PS, "function Update-KeysFile", "\n}\n")
    assert "$dropped = [bool]($DropEmpty -and $existed -and -not $added -and $left -eq 0)" in writer
    assert writer.index("$lock = Lock-KeysFile $Path") < writer.index("Remove-Item -LiteralPath $Path -Force")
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
    {"rule_scope_sha256": "not-a-hash"},
    {"rule_created": False, "rule_scope_sha256": "ab" * 32},  # a rule's scope without a change to that rule
    {"keys_set_aside": "C:/Users/example/.ssh/authorized_keys.set-aside"},
    {"keys_set_aside": ["x" * 1025]},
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
    admin = win_hosting_copy.copy_commands(hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"]))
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
    text = win_hosting_copy.copy_commands(plan)
    assert "InstanceID -ceq '{7}'" in text and "net7" not in text and "-InterfaceIndex" not in text
    for bad in ("{7}'; Stop-Computer; '", "x" * 65, ""):
        with pytest.raises(ValueError):
            win_hosting_copy.copy_commands({**plan, "networks": [{"id": bad, "name": "x"}]})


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
    assert "Write-FileBytes $Config $PreEdit" in body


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
    text = win_hosting_copy.copy_commands(hosting_setup.plan_setup(standard, key_line=KEYS[1]))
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
    text = win_hosting_copy.copy_commands(plan)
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


def test_a_new_server_gets_its_configuration_before_it_first_starts_and_starts_only_when_unexposed():
    """RR2 A7 (replaces Neon RR1 N2's start-with-the-rule-closed): Setup and Copy commands never start a freshly
    installed server to make it write its configuration. They write sshd_config from the shipped default (a file
    already there is kept) and the host keys, owner Administrators with SYSTEM and Administrators only, then check the
    configuration with sshd -t and look for anything that would let it answer on a public network before the first
    Start-Service. On a finding the server stays stopped and the step left is named; no rule is touched for it."""
    init = script.INIT_PS
    assert "if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { Copy-Item" in init and "-Force" not in init
    assert "& $Keygen -A" in init and "ssh_host_*_key" in init
    assert f"/inheritance:r /grant:r '*{script.SID_ADMINS}:F' /grant:r '*{script.SID_SYSTEM}:F'" in init
    exposure = _between(script.RULE_PS, "function Get-SshExposure", "\n}\n")
    # What it decides is checked against stand-in cmdlets on Windows (test_win_hosting_windows); here, that every
    # read it makes stops on an error, which the one catch turns into a reason to stay stopped (RR2 fix 3).
    for read in ("Get-NetFirewallProfile -Name Public -PolicyStore ActiveStore -ErrorAction Stop",
                 "Get-NetFirewallRule -PolicyStore ActiveStore -ErrorAction Stop",
                 "Get-NetFirewallPortFilter -ErrorAction Stop", "Get-NetFirewallApplicationFilter -ErrorAction Stop",
                 "Get-SshPorts $Sshd"):
        assert read in exposure, read
    assert "SilentlyContinue" not in exposure and exposure.count("catch {") == 1
    assert "Set-NetFirewallRule" not in exposure and "Disable-NetFirewallRule" not in exposure
    # A Public setting left NotConfigured counts only as what the firewall service reports it applies; the rule Setup
    # sets is read like every other rule, so a narrower Private-only one is never sent back to Setup to be widened.
    assert "@('Block', 'NotConfigured')" not in exposure and "Get-WindowsPublicDefault" in exposure
    assert "Test-SetupRule" not in exposure and "Get-SshRule" not in exposure
    applied = _between(script.RULE_PS, "function Get-WindowsPublicDefault", "\n}\n")
    assert "HNetCfg.FwPolicy2 -ErrorAction Stop" in applied and "(4)" in applied and "Set" not in applied
    body = script.SETUP_PS
    assert "Close-SshRule" not in body and "Stop-Service" not in body
    install = _between(body, "$Actions -ccontains 'install_capability'", "$Actions -ccontains 'password_off'")
    assert "Initialize-SshServer" in install and "Start-Service" not in install
    gate = body.index("Get-SshExposure $Sshd")
    assert body.index("$P.own_install -and $Actions -ccontains 'service'") < body.index("@('-t')") < gate
    assert gate < body.index("Start-Service -Name sshd") and "skipped:unresolved" in body
    plan = hosting_setup.plan_setup(EVERYTHING, key_line=KEYS[0], interfaces=["{7}"])
    text = win_hosting_copy.copy_commands(plan)
    assert "Close-SshRule" not in text and "Stop-Service" not in text
    steps = [text.index(marker) for marker in ("Add-WindowsCapability", "Initialize-SshServer '", "-t; if (",
                                               "$open = Get-SshExposure", "Start-Service -Name sshd")]
    assert steps == sorted(steps), steps
    adopted = _view("service_running_auto", admin=True, ownership="adoptable", own_install=False)
    assert "Get-SshExposure '" not in win_hosting_copy.copy_commands(hosting_setup.plan_setup(adopted, key_line=KEYS[0]))


def test_one_trust_rule_guards_every_key_file_write_in_setup_and_copy_commands():
    """RR2 A4: Setup and both Copy blocks check a key file under the one rule ``win_hosting.keys_file_problem``
    encodes (owner trusted, no other account may write, Owner Rights trusted) before ``Update-KeysFile`` carries its
    lines on. Either file then stays as it is and the block stops before any change: nothing is renamed or set aside
    (review of 4edd823d, finding 1)."""
    rule = _between(script.KEYS_PS, "function Get-KeysFileProblem", "function Update-KeysFile")
    assert f"0x{win_hosting._WRITE_BITS:08X}" in rule and "'S-1-3-4'" in rule and "GetOwner(" in rule
    setup = _between(script.SETUP_PS, "if ($Actions -ccontains 'admin_key')", "Update-KeysFile $AdminKeys")
    assert "Get-KeysFileProblem $AdminKeys" in setup and "throw (" in setup
    for trusted in (script.SID_SYSTEM, script.SID_ADMINS):
        assert trusted in setup
    plans = dict(_plans())
    admin = win_hosting_copy.copy_commands(plans["admin"]).split("\n& {\n")[1]
    user = win_hosting_copy.copy_commands(plans["standard"]).split("\n& {\n")[2]
    for block in (admin, user):
        assert block.index("Get-KeysFileProblem $f") < block.index("Update-KeysFile $f"), block
        guard = block[block.index("Get-KeysFileProblem $f"):block.index("Update-KeysFile $f")]
        assert "throw (" in guard and f"'{USER_SID}'" in guard and f"'{script.SID_SYSTEM}'" in guard
        assert "Rename-Item" not in block and "set-aside" not in block


def test_undo_changes_back_only_what_is_still_as_setup_left_it():
    """RR2 A12: Undo picks each recorded network by its id and recorded name and reports one that is gone or renamed;
    it removes or restores the firewall rule only while it is still the inbound TCP 22 rule Setup left, with the scope, Enabled and
    Profile Setup recorded, and reports a replacement of the same name, a missing rule or a missing service as a
    difference instead of success."""
    body = script.UNDO_PS
    assert "Set-NetworkPublic ([string]$n.id) ([string]$n.name)" in body
    assert "Get-NetworkDifference ([string]$n.id) ([string]$n.category) ([string]$n.name)" in body
    rows = _between(script.NETWORK_PS, "function Set-NetworkPublic", "\n}\n")
    assert "Get-NetworkRows $Id $Name" in rows and "skipped:network_changed" in rows
    assert "absent_or_renamed" in _between(script.NETWORK_PS, "function Get-NetworkDifference", "\n}\n")
    rule = _between(body, "if ($P.rule_created -or $P.rule_before) {", "$wantType, $wantStatus")
    ours = rule.index("$ours = $same -and (Test-SshRule $rule) -and (Test-RuleState $rule $P.rule_after)")
    assert ours < rule.index("Remove-NetFirewallRule") and ours < rule.index("Set-NetFirewallRule")
    assert "Test-SetupRule" not in script.UNDO_PS and "@('Any')" not in rule  # no profile set is assumed
    assert "$D.rule_changed" in rule and "$D.rule = [ordered]@{ expected = 'present'; observed = 'absent' }" in rule
    assert "if (-not $svc -and $P.service_before) { $D.service = " in body
    state = _between(script.RULE_PS, "function Test-RuleState", "\n}\n")
    assert "[bool]$State.enabled" in state and "@($State.profile) | Sort-Object" in state


def test_an_undo_run_leaves_in_the_receipt_only_what_it_did_not_put_back():
    """RR2 A12: after an incomplete Undo the receipt keeps each part with a difference or an error, drops each part
    put back and read again unchanged, and stays a receipt that passes every check."""
    receipt = _receipt(network_before=[{"id": "{7}", "name": "net7", "category": "Public"},
                                       {"id": "{8}", "name": "net8", "category": "Public"}], group_added=True)
    result = {"outcome": "undo_incomplete", "errors": {"add_585": "access denied"},
              "actions": {"admin_key": "applied", "password_off": "applied", "network_{7}": "applied",
                          "network_{8}": "skipped:network_changed", "firewall": "skipped:rule_changed",
                          "add_585": "failed"},
              "differences": {"network_{8}": {"expected": "Public", "observed": "absent_or_renamed"},
                              "rule_changed": {"expected": "the rule Setup left", "observed": {}}}}
    left = hosting_setup._prune_receipt(receipt, result)
    assert left["key_lines_added"]["admin"] == [] and left["admin_keys_existed"] is None
    assert left["config_lines_added"] == [] and left["sshd_config_sha256_after"] == ""
    assert [n["id"] for n in left["network_before"]] == ["{8}"]
    assert left["rule_created"] is True and left["group_added"] is True and left["installed"] is True
    assert hosting_setup._receipt_problem(left, USER_SID) == ""
    adopted = _receipt(installed=False, server="adopted", own_install=False, rule_created=False,
                       rule_before={"enabled": True, "profile": ["Any"]}, network_before=[], config_lines_added=[],
                       sshd_config_sha256_after="", key_lines_added={"admin": [], "user": ["ab" * 32]},
                       admin_keys_existed=None)
    clean = hosting_setup._prune_receipt(adopted, {"outcome": "undone", "errors": {}, "differences": {},
                                                   "actions": {"firewall": "applied"}})
    assert (clean["server"], clean["rule_before"], clean["key_lines_added"]["user"]) == ("untouched", None,
                                                                                         ["ab" * 32])
    assert hosting_setup._receipt_problem(clean, USER_SID) == ""


# --- review of 4edd823d: firewall scope, key file size, Copy commands' recheck ----------------------------------------

_NO_RULE_CHANGE = {"installed": False, "service_before": None, "rule_created": False, "rule_before": None,
                   "network_before": [], "group_added": False, "admin_keys_existed": None}
_LEFT = {"enabled": True, "profile": ["Domain", "Private"]}


def test_undo_recognises_the_rule_setup_left_by_the_scope_windows_reports_for_it():
    """Finding 3: Setup records the SHA-256 of what Windows reports for the rule besides Enabled and Profile (its
    direction, action, owner and every filter: address, port, program, service, interface, security). Undo changes or
    removes the rule only when that digest still matches, so a namesake rule an administrator scoped to other
    addresses or a program stays; a rule already as it was before reads as already back; an unrecorded or unreadable
    scope keeps the rule."""
    scope = _between(script.RULE_PS, "function Get-RuleScope", "\n}\n")
    for cmdlet in ("Get-NetFirewallAddressFilter", "Get-NetFirewallPortFilter", "Get-NetFirewallApplicationFilter",
                   "Get-NetFirewallServiceFilter", "Get-NetFirewallInterfaceTypeFilter", "Get-NetFirewallInterfaceFilter",
                   "Get-NetFirewallSecurityFilter"):
        assert f"$Rule | {cmdlet}" in scope, cmdlet
    for fact in ("'RemoteAddress'", "'LocalAddress'", "'Program'", "'Direction'", "'Owner'", "'RemoteUser'"):
        assert fact in scope, fact
    assert "Enabled" not in scope and "Profile" not in scope  # the two fields Setup and Undo change
    setup = script.SETUP_PS
    recorded = setup.index("$B.rule_scope_sha256 = Get-RuleScope $rule")
    assert setup.index("$fw = Set-SshRule") < recorded and "rule_scope_sha256 = ''" in setup
    rule = _between(script.UNDO_PS, "if ($P.rule_created -or $P.rule_before) {", "$wantType, $wantStatus")
    same = rule.index("$same = [bool]($rule -and [string]$P.rule_scope_sha256 -and $P.rule_after -and "
                      "(Get-RuleScope $rule) -ceq")
    assert same < rule.index("Remove-NetFirewallRule") and same < rule.index("Set-NetFirewallRule")
    assert "$ours = $same -and" in rule and "$back = $rule -and $P.rule_before -and (Test-RuleState $rule " \
        "$P.rule_before)" in rule  # back: nothing runs
    assert "if ($back) { $R.actions.firewall = 'already' }" in rule
    assert "rule_scope_sha256" in script.UNDO_PARAM_KEYS
    # The receipt keeps the digest and the Enabled and Profile of the latest run that changed the rule; a pruned rule
    # takes them along.
    left_it = {"enabled": True, "profile": "Private"}  # PowerShell 5.1 writes a one-element list as that element
    created = {"installed": False, "service_before": None, "rule_created": True, "rule_before": None,
               "rule_scope_sha256": "cd" * 32, "rule_after": left_it, "network_before": [], "group_added": False,
               "admin_keys_existed": None}
    receipt = hosting_setup._merge_result(None, {"changes": created, "actions": {"firewall": "applied"}},
                                          target_sid=USER_SID)
    assert receipt["rule_scope_sha256"] == "cd" * 32 and hosting_setup._receipt_problem(receipt, USER_SID) == ""
    assert receipt["rule_after"] == {"enabled": True, "profile": ["Private"]}
    later = hosting_setup._merge_result(receipt, {"changes": {**created, "rule_scope_sha256": "ef" * 32,
                                                              "rule_after": {"enabled": True, "profile": ["Any"]}}},
                                        target_sid=USER_SID)
    assert (later["rule_scope_sha256"], later["rule_after"]["profile"]) == ("ef" * 32, ["Any"])
    untouched = hosting_setup._merge_result(receipt, {"changes": {**_NO_RULE_CHANGE, "rule_after": None}},
                                            target_sid=USER_SID)
    assert (untouched["rule_scope_sha256"], untouched["rule_after"]) == ("cd" * 32, receipt["rule_after"])
    assert hosting_setup.undo_params(receipt, USER_SID)["rule_scope_sha256"] == "cd" * 32
    left = hosting_setup._prune_receipt(receipt, {"actions": {"firewall": "applied"}, "differences": {}})
    assert (left["rule_created"], left["rule_scope_sha256"], left["rule_after"]) == (False, "", None)
    kept = hosting_setup._prune_receipt(receipt, {"actions": {"firewall": "skipped:rule_changed"},
                                                  "differences": {"rule_changed": {}}})
    assert kept["rule_scope_sha256"] == "cd" * 32
    unread = hosting_setup._merge_result(None, {"changes": {**created, "rule_scope_sha256": ""}}, target_sid=USER_SID)
    assert unread["rule_created"] is True and (unread["rule_scope_sha256"], unread["rule_after"]) == ("", None)


def test_both_key_writers_size_the_whole_result_before_any_change():
    """Finding 5: a key file is written only while the reader that Undo uses could read the result back: 1 MiB
    exactly is written, one byte more is refused before the write (Python ``normalise_keys``, PowerShell
    ``Update-KeysFile``), and the file stays as it is."""
    writer = _between(script.KEYS_PS, "function Update-KeysFile", "\n}\n")
    check = writer.index("$keep.Length -gt 1048576) { throw")
    assert check < writer.index("Write-FileBytes $Path") and check < writer.index("Remove-Item -LiteralPath")
    assert 1048576 == win_hosting._READ_LIMIT
    added = f"{KEYS[0]}\r\n".encode("ascii")
    for over in (0, 1):
        room = win_hosting._READ_LIMIT - len(added) + over
        data = b"#" + b"x" * (room - 2) + b"\n"
        if over:
            with pytest.raises(ValueError, match="would grow over 1 MiB"):
                win_hosting.normalise_keys(data, add=KEYS[0])
        else:
            written = win_hosting.normalise_keys(data, add=KEYS[0])["data"]
            assert len(written) == win_hosting._READ_LIMIT and win_hosting.key_file_lines(written)[-1] == added
    present = b"#" + b"x" * (win_hosting._READ_LIMIT - len(added) - 2) + b"\n" + added
    assert len(present) == win_hosting._READ_LIMIT  # a key already there changes nothing and needs no room
    assert win_hosting.normalise_keys(present, add=KEYS[0])["changed"] is False


def test_copy_commands_recheck_the_computer_with_setups_own_check_before_their_first_change():
    """Finding 6: the elevated block starts with the check Setup runs (``Test-ChangedSinceCheck``, one function in
    ``EXPECT_PS``) on the facts the plan was read from, and stops before any change when the sshd service appeared
    or went or sshd_config changed, so commands copied earlier never edit a server set up since."""
    assert script.EXPECT_PS.strip() in script.SETUP_PS
    setup = script.SETUP_PS
    assert setup.index("Test-ChangedSinceCheck $P.expect.service_exists $P.expect.config_sha256 $Config") \
        < setup.index("Add-WindowsCapability -Online")
    for name, plan in _plans():
        text = win_hosting_copy.copy_commands(plan)
        if not plan["actions"]:
            assert "Test-ChangedSinceCheck" not in text
            continue
        admin = text.split("\n& {\n", 1)[1]
        expect = plan["params"]["expect"]
        wanted = {True: "$true", False: "$false", None: "$null"}[expect["service_exists"]]
        call = f"if (Test-ChangedSinceCheck {wanted} '{expect['config_sha256']}' "
        assert call in admin, (name, admin[:400])
        first = min(admin.index(marker) for marker in ("Add-WindowsCapability", "Initialize-SshServer '",
                                                       "Update-KeysFile $f", "Set-SshRule\n", "$fw = Set-SshRule",
                                                       "Add-LocalGroupMember", "Set-NetConnectionProfile",
                                                       "Add-ConfigBlock '", "Set-Service")
                    if marker in admin)
        assert admin.index(call) < first, name
        assert "press Copy commands again" in admin
    unread = {**dict(_plans())["admin"]}
    unread["params"] = {**unread["params"], "expect": {"service_exists": None, "config_sha256": None}}
    assert "if (Test-ChangedSinceCheck $null $null " in win_hosting_copy.copy_commands(unread)


def test_a_record_the_public_draft_stored_stays_readable_and_undo_claims_nothing_it_cannot_tell():
    """The public draft (1407d66df) stored records without the firewall rule's scope and with ``keys_set_aside``.
    Such a record still drives Undo as stored: every recorded change but the rule is put back as usual; the rule,
    whose scope it does not hold, stays as it is with the step named for the owner, and the files it set aside are
    named, never moved. A record with neither field is no record any version wrote."""
    from ouroboros import win_hosting_consent as consent

    draft = {**_receipt(), "keys_set_aside": [r"C:\Users\example\.ssh\authorized_keys.set-aside-20261208T101500Z"]}
    del draft["rule_scope_sha256"]
    assert hosting_setup._receipt_problem(draft, USER_SID) == ""
    params = hosting_setup.undo_params(draft, USER_SID)
    assert params["rule_scope_sha256"] == "" and params["rule_created"] is True and params["remove_config_block"]
    neither = {name: value for name, value in draft.items() if name != "keys_set_aside"}
    assert hosting_setup._receipt_problem(neither, USER_SID) == "it holds unexpected fields"
    assert hosting_setup._records_nothing({**hosting_setup._blank_receipt(USER_SID), **{"keys_set_aside": ["p"]}}) \
        is False  # a record that only names set-aside files is kept until Undo, which names them
    lines = consent.summary({"kind": "undo", "receipt": draft, "elevated": True})
    text = "\n".join(lines)
    assert "Remove the firewall rule it added" not in text
    assert f"Leave the firewall rule {script.RULE_NAME} (OpenSSH SSH Server) as it is" in text and "remove it in " \
        "Windows Defender Firewall yourself" in text
    assert "authorized_keys.set-aside-20261208T101500Z" in text and "leaves those files where they are" in text
    changed = {**draft, "rule_created": False, "rule_before": {"enabled": False, "profile": ["Public"]}}
    assert hosting_setup._receipt_problem(changed, USER_SID) == ""
    assert "set it back to off for Public networks" in "\n".join(consent.summary(
        {"kind": "undo", "receipt": changed, "elevated": True}))
    current = consent.summary({"kind": "undo", "receipt": _receipt(rule_scope_sha256="ab" * 32, rule_after=_LEFT),
                               "elevated": True})
    assert "- Remove the firewall rule it added, unless it changed since." in current
    assert not any("Leave the firewall rule" in line or "set this account's key file aside" in line for line in current)


def test_a_recorded_line_takes_out_one_line_and_every_copy_made_since_stays_byte_for_byte():
    """Review of 4edd823d, finding 2: Ouroboros adds a line only while no entry with its key is there, so its record
    owns one line per SHA. Removing it (Remove and Undo, both writers) takes out one line with that SHA, the one
    written exactly as Ouroboros writes it when there is one; a copy with the same text, made by hand, stays with
    its own bytes and line end."""
    ours, sha = f"{KEYS[0]}\r\n".encode("ascii"), win_hosting.line_sha256(KEYS[0])
    for before, after in [
        (b"# mine\n" + ours, b"# mine\n"),
        (ours + ours, ours),  # byte for byte the same: one goes
        (f"{KEYS[0]}  \n".encode("ascii") + ours, f"{KEYS[0]}  \n".encode("ascii")),  # the exact one goes
        (ours + f"\t{KEYS[0]}".encode("ascii"), f"\t{KEYS[0]}".encode("ascii")),
        (f"{KEYS[0]}\n".encode("ascii"), b""),  # the only one, its line end changed since: it is the recorded one
    ]:
        written = win_hosting.normalise_keys(before, remove_sha=[sha, sha])
        assert (written["data"], written["removed"]) == (after, 1), before
    assert win_hosting.normalise_keys(b"# mine\n", remove_sha={sha}) == {
        "changed": False, "data": None, "added_sha": "", "removed": 0, "created": False, "empty": False}
    two = win_hosting.normalise_keys(ours + f"{KEYS[1]}\r\n".encode("ascii") + ours,
                                     remove_sha=[sha, win_hosting.line_sha256(KEYS[1])])
    assert (two["data"], two["removed"]) == (ours, 2)
    for unkeepable in (ours + b"\x00", ours + b"\xff\xfe", ours * (win_hosting._READ_LIMIT // len(ours) + 1)):
        with pytest.raises(ValueError):
            win_hosting.normalise_keys(unkeepable, remove_sha=[sha])
    writer = _between(script.KEYS_PS, "function Update-KeysFile", "\n}\n")
    owned = _between(script.KEYS_PS, "function Get-OwnedLines", "\n}\n")
    assert "$owned = Get-OwnedLines $lines $RemoveSha" in writer and "$owned.ContainsKey($i)" in writer
    counted = writer.split("$RemoveSha -ccontains")
    assert len(counted) == 2 and counted[1].split("\n")[0].endswith("{ $same++ }")  # only counted, never removed
    assert "Select-Object -Unique" in owned and "-eq 13" in owned and "-eq 10" in owned


# --- review of c51edd09: duplicates, the rule Setup left, safe writes, both Copy blocks ---------------------------------

def test_undo_checks_the_count_its_removal_left_and_records_what_it_took_out():
    """Finding 2: Undo takes out one line per recorded SHA and checks the count of lines with that text the removal
    left, so an identical copy that stays is no difference; once a write took the lines out (``admin_key`` applied or
    already), their SHAs leave the record whatever else the run left, so no later Undo names them again."""
    writer = _between(script.KEYS_PS, "function Update-KeysFile", "\n}\n")
    assert "same_left = $same" in writer
    body = script.UNDO_PS
    assert "$sameLeft = [int]$w.same_left" in body and "$R.actions.admin_key = 'already'; $sameLeft = 0" in body
    check = _between(body, "if ($shas.Count) {\n        try {", "} catch { $D.key_lines")
    assert "if ($left.Count -ne $want) { $D.key_lines" in check and "if ($left.Count) {" not in check
    result = {"outcome": "undo_incomplete", "errors": {"firewall": "denied"},
              "actions": {"admin_key": "applied", "firewall": "failed"},
              "differences": {"key_lines": {"expected": 1, "observed": 2}}}
    left = hosting_setup._prune_receipt(_receipt(), result)
    assert left["key_lines_added"]["admin"] == [] and left["admin_keys_existed"] is None and left["rule_created"]
    failed = hosting_setup._prune_receipt(_receipt(), {**result, "errors": {"admin_key": "denied"},
                                                       "actions": {"admin_key": "failed"}})
    assert failed["key_lines_added"]["admin"] == _receipt()["key_lines_added"]["admin"]


def test_a_rule_is_recognised_only_as_setup_left_it_and_a_record_without_that_keeps_it():
    """Finding 3: Setup records the rule's Enabled and Profile as it left them beside the scope; Undo removes or sets
    back only that rule (an administrator's later change to Any or any other profile keeps it, and the record keeps
    the step). A record from an earlier version without them stays readable and keeps the rule, named in the preview,
    while every other change is undone; a malformed or unattached state is refused."""
    from ouroboros import win_hosting_consent as consent

    setup = script.SETUP_PS
    assert "$B.rule_scope_sha256 = Get-RuleScope $rule; $B.rule_after = Get-RuleBefore $rule" in setup
    assert "rule_after" in script.UNDO_PARAM_KEYS
    earlier = _receipt(rule_scope_sha256="ab" * 32)  # an earlier version's record: scope, no rule_after
    assert "rule_after" not in earlier and hosting_setup._receipt_problem(earlier, USER_SID) == ""
    params = hosting_setup.undo_params(earlier, USER_SID)
    assert params["rule_after"] is None and params["remove_config_block"] and params["key_sha_admin"]
    text = "\n".join(consent.summary({"kind": "undo", "receipt": earlier, "elevated": True}))
    assert f"Leave the firewall rule {script.RULE_NAME} (OpenSSH SSH Server) as it is" in text
    current = _receipt(rule_scope_sha256="ab" * 32, rule_after=_LEFT)
    assert hosting_setup.undo_params(current, USER_SID)["rule_after"] == _LEFT
    kept = hosting_setup._prune_receipt(current, {"actions": {"firewall": "skipped:rule_changed"},
                                                  "differences": {"rule_changed": {"observed": {"profile": ["Any"]}}}})
    assert (kept["rule_created"], kept["rule_after"]) == (True, _LEFT)
    for bad in ({"enabled": True, "profile": ["Everywhere"]}, {"enabled": "yes", "profile": ["Private"]}):
        assert hosting_setup._receipt_problem({**current, "rule_after": bad}, USER_SID) != ""
    assert hosting_setup._receipt_problem({**current, "rule_created": False}, USER_SID) != ""


def test_every_rewrite_of_an_existing_file_goes_through_a_temporary_file_that_replaces_it():
    """Safe writes: key files and sshd_config are rewritten by one function that writes a temporary file beside the
    file, lets it replace the file (keeping its access list) and reads the result back; a failure before the replace
    leaves the file's bytes and rights and removes the temporary file. Copy commands carry that function too."""
    write = _between(script.WRITE_PS, "function Write-FileBytes", "\n}\n")
    order = [write.index(step) for step in ("[IO.File]::WriteAllBytes($tmp, $Bytes)",
                                             "[IO.File]::Replace($tmp, $Path, [NullString]::Value)",
                                             "} finally {", "Remove-Item -LiteralPath $tmp", "did not read back")]
    assert order == sorted(order) and '"' not in script.WRITE_PS and ">" not in script.WRITE_PS
    for name in ("KEYS_PS", "CONFIG_PS", "SETUP_PS", "UNDO_PS"):
        body = getattr(script, name).replace(script.WRITE_PS.strip(), "")
        assert "WriteAllBytes" not in body, name
    for name in ("SETUP_PS", "UNDO_PS"):
        assert script.WRITE_PS.strip() in getattr(script, name)
    for name, plan in _plans():
        text = win_hosting_copy.copy_commands(plan)
        if "Update-KeysFile $f" in text or "Add-ConfigBlock '" in text:
            first = min(text.index(use) for use in ("Update-KeysFile $f", "Add-ConfigBlock '") if use in text)
            assert text.index("function Write-FileBytes") < first, name


def test_both_copy_blocks_recheck_the_facts_their_change_depends_on():
    """Finding 6: the check before the first change includes whether the administrators' key file exists (it alone
    turns a stock server into one set up by hand), in Setup and in the elevated block; the account's own block runs
    the same check before it writes, so after sshd_config changed (another AuthorizedKeysFile) it writes nothing.
    When the elevated block before it installs the server or edits sshd_config, the account's block checks the
    administrators' key file only, the rest being what that block leaves."""
    assert "Test-ChangedSinceCheck $P.expect.service_exists $P.expect.config_sha256 $Config " \
           "$P.expect.admin_keys_exists $AdminKeys" in script.SETUP_PS
    assert "[bool]$AdminKeysExist -ne (Test-Path -LiteralPath $AdminKeys)" in script.EXPECT_PS
    seen = set()
    for name, plan in _plans():
        text = win_hosting_copy.copy_commands(plan)
        blocks = text.split("\n& {\n")[1:]
        admin, user = (blocks[0] if plan["actions"] else None), (blocks[-1] if plan["user_key"] else None)
        expect = plan["params"]["expect"]
        if admin is not None:
            assert f"{win_hosting_copy._literal(expect.get('admin_keys_exists'))} " \
                   f"{script.ps_quote(plan['paths']['admin_keys'])}) {{ throw" in admin, name
        if user is not None:
            seen.add(name)
            check = user.index("if (Test-ChangedSinceCheck ")
            assert check < user.index("Update-KeysFile $f") and "press Copy commands again" in user, name
            edits = {"install_capability", "password_off"} & set(plan["actions"])
            server = "$null $null" if edits else f"{win_hosting_copy._literal(expect.get('service_exists'))} " \
                f"{win_hosting_copy._literal(expect.get('config_sha256'))}"
            assert user[check:].startswith(f"if (Test-ChangedSinceCheck {server} "), (name, user[check:check + 120])
    assert seen, "a plan with the account's own block"


# --- review of 32bb6ceb, residuals 2 and 6 -------------------------------------------------------------------------------

def test_a_key_file_replaced_but_not_read_back_counts_as_edited():
    """Residual 2: ``Write-FileBytes`` names the file in ``$script:Written`` once its new bytes are in place, before it
    reads them back. Undo then reports a failure after that point as its one edit done with a difference (never as
    failed, which would keep the SHAs and let a retry take an identical copy, nor as success); Setup records the
    added line before anything after the write can fail, so Undo can take it out."""
    write = script.WRITE_PS
    assert write.index("[IO.File]::Replace(") < write.index("$script:Written = $Path") < write.index("ReadAllBytes($Path)")
    assert write.index("[IO.File]::Move(") < write.index("$script:Written = $Path")
    undo = _between(script.UNDO_PS, "$script:Written = ''", "$configChanged = $false")
    assert undo.index("$script:Written = ''") < undo.index("Update-KeysFile $AdminKeys")
    caught = undo[undo.index("} catch {"):]
    written, other = caught.split("else { Set-Failed 'admin_key' $_ }")[0], caught.split("else {")[1]
    assert "if ($script:Written -ceq $AdminKeys) { $R.actions.admin_key = 'applied'; $D.key_lines = " in written
    assert "Set-Failed" not in written and "Set-Failed 'admin_key' $_" in other
    setup = _between(script.SETUP_PS, "if ($Actions -ccontains 'admin_key')", "if ($Actions -ccontains 'add_585')")
    added = setup.index("if ($w.added) { $R.key_lines_added += $w.added }")
    assert setup.index("Update-KeysFile $AdminKeys") < added < setup.index("Invoke-Native $Icacls")
    assert setup.count("$R.key_lines_added +=") == 2  # once from the writer's answer, once when only its read failed
    assert "if ($script:Written -ceq $AdminKeys) { $R.key_lines_added += Get-ByteSha (" in setup
    for body in (script.SETUP_PS, script.UNDO_PS):
        assert script.WRITE_PS.strip() in body and "Write-FileBytes" in script.KEYS_PS


def _own_key_plans():
    yield "installs the server", hosting_setup.plan_setup(_view(
        "server_installed", "service_running_auto", "firewall_rule", "account_allowed", "key_authorized",
        admin=False, ownership="absent", own_install=False), key_line=KEYS[1])
    yield "turns password sign-in off", hosting_setup.plan_setup(_view(
        "service_running_auto", "firewall_rule", "account_allowed", "key_authorized", "password_login_off",
        admin=False, ownership="ours", own_install=True), key_line=KEYS[1])


def test_the_own_key_block_after_a_server_edit_comes_only_from_a_fresh_copy():
    """Residual 6: when the elevated block installs the server or edits sshd_config, the key file sshd will read and
    the facts the account's block checks are those that block leaves, so this Copy gives no account block: it says to
    press Copy commands again once the elevated block has run. Every account block it does give runs the full check
    on the facts its plan was read from (no part of it switched off) before its first write."""
    for name, plan in _own_key_plans():
        assert plan["user_key"] and set(plan["actions"]) & {"install_capability", "password_off"}, name
        text = win_hosting_copy.copy_commands(plan)
        assert text.count("\n& {\n") == 1 and "normal PowerShell window" not in text, name
        assert "Join-Path $HOME '.ssh'" not in text and "Update-KeysFile $f" not in text, name
        assert "press Copy commands again in Ouroboros for that block" in text, name
    checked = 0
    for name, plan in [*_plans(), *[("after the server edit", hosting_setup.plan_setup(_view(
            "account_allowed", "key_authorized", admin=False, ownership="ours", own_install=True), key_line=KEYS[1]))]]:
        text = win_hosting_copy.copy_commands(plan)
        if text.count("\n& {\n") != 2:
            continue
        user = text.split("\n& {\n")[2]
        expect = plan["params"]["expect"]
        wanted = {True: "$true", False: "$false", None: "$null"}[expect["service_exists"]]
        call = f"if (Test-ChangedSinceCheck {wanted} '{expect['config_sha256']}' "
        assert call in user and user.index(call) < user.index("Update-KeysFile $f"), name
        assert "Test-ChangedSinceCheck $null $null" not in user, name
        checked += 1
    assert checked >= 2  # the standard plan and the one read after the server edit
