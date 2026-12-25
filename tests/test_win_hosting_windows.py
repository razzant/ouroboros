"""Windows hosting on a real Windows: detection, the token facts, the elevated Setup and Undo and their file custody.

Windows only. A test that changes this computer's OpenSSH Server, firewall rule, local accounts or the
administrators' key file also needs ``OURO_WIN_HOSTING_MUTATE=1``, set only on a disposable machine, and puts the
computer back as it found it. Where the process already holds a full administrator token (a hosted runner),
``runas`` starts without a prompt: these tests prove the scripts and the file custody, not the UAC prompt, which needs
an interactive Windows 11. Run them serially.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import pathlib
import re
import secrets
import subprocess
import sys
import uuid

import pytest

from ouroboros import win_hosting
from ouroboros import win_hosting_script as script
from ouroboros import win_hosting_setup as hosting_setup

pytestmark = [pytest.mark.skipif(sys.platform != "win32", reason="the real Windows OpenSSH Server, firewall and tokens"),
              pytest.mark.serial("windows_openssh_server")]
mutating = pytest.mark.skipif(os.environ.get("OURO_WIN_HOSTING_MUTATE") != "1",
                              reason="changes this computer's OpenSSH Server, firewall and accounts: "
                                     "OURO_WIN_HOSTING_MUTATE=1 on a disposable machine only")
REPO = pathlib.Path(__file__).resolve().parents[1]
WAIT = 1800  # a capability install from Windows Update can take minutes
FULL, MODIFY, READ = 0x1F01FF, 0x1301BF, 0x120089
SYSTEM, ADMINS, OWNER_RIGHTS = script.SID_SYSTEM, script.SID_ADMINS, "S-1-3-4"

_FACTS = r"""
$s = Get-Service -Name sshd -ErrorAction SilentlyContinue
$service = $null
if ($s) { $service = [ordered]@{ status = [string]$s.Status; start_type = [string]$s.StartType } }
$rule = $null
$r = Get-NetFirewallRule -Name '""" + script.RULE_NAME + r"""' -ErrorAction SilentlyContinue
if ($r) {
    $f = $r | Get-NetFirewallPortFilter
    $a = $r | Get-NetFirewallAddressFilter
    $rule = [ordered]@{ enabled = [string]$r.Enabled; profile = [string]$r.Profile; direction = [string]$r.Direction;
        action = [string]$r.Action; protocol = [string]$f.Protocol; display_name = [string]$r.DisplayName;
        local_port = @($f.LocalPort | ForEach-Object { [string]$_ });
        remote_address = @($a.RemoteAddress | ForEach-Object { [string]$_ }) }
}
$profiles = @(Get-NetConnectionProfile -ErrorAction SilentlyContinue | Sort-Object InterfaceIndex | ForEach-Object {
    [ordered]@{ index = [int]$_.InterfaceIndex; category = [string]$_.NetworkCategory } })
$members = $null
try { $members = @(Get-LocalGroupMember -SID '""" + script.SID_OPENSSH_USERS + r"""' | ForEach-Object { [string]$_.SID.Value } | Sort-Object) } catch { }
$out = [ordered]@{ service = $service; rule = $rule; profiles = $profiles; members_585 = $members }
"""

_SECURITY = r"""
$a = Get-Acl -LiteralPath $env:OURO_TEST_PATH
$out = [ordered]@{ sddl = $a.GetSecurityDescriptorSddlForm('Owner, Access'); protected = $a.AreAccessRulesProtected;
    owner = $a.GetOwner([Security.Principal.SecurityIdentifier]).Value;
    aces = @($a.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]) | ForEach-Object {
        [ordered]@{ sid = $_.IdentityReference.Value; rights = [int]$_.FileSystemRights;
                    allow = ([string]$_.AccessControlType -eq 'Allow') } }) }
"""

_NEW_USER = r"""
$p = ConvertTo-SecureString $env:OURO_TEST_PASSWORD -AsPlainText -Force
New-LocalUser -Name $env:OURO_TEST_USER -Password $p -AccountNeverExpires -PasswordNeverExpires -UserMayNotChangePassword | Out-Null
try { Add-LocalGroupMember -SID 'S-1-5-32-545' -Member $env:OURO_TEST_USER }
catch { if ([string]$_.FullyQualifiedErrorId -notlike 'MemberExists*') { throw } }
$out = (Get-LocalUser -Name $env:OURO_TEST_USER).SID.Value
"""

_REMOVE_USER = r"""
foreach ($g in @('""" + script.SID_OPENSSH_USERS + r"""', 'S-1-5-32-545')) { try { Remove-LocalGroupMember -SID $g -Member $env:OURO_TEST_SID } catch { } }
Get-CimInstance -ClassName Win32_UserProfile -ErrorAction SilentlyContinue | Where-Object { $_.SID -eq $env:OURO_TEST_SID } | Remove-CimInstance -ErrorAction SilentlyContinue
Remove-LocalUser -SID $env:OURO_TEST_SID
"""

# What a standard account's own Ouroboros process does: write its key file and read the card, unelevated.
_CHILD = r"""
import json, pathlib, sys
args = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, args["repo"])
out = {}
try:
    from ouroboros import win_hosting, win_hosting_setup
    account = win_hosting.read_account()
    out["account"] = {"sid": account["sid"], "error": account["error"], "groups": account["groups"]}
    if args["key"]:
        out["written"] = win_hosting_setup._write_user_key(account, args["key"])["sha"]
    out["view"] = win_hosting.detect(pathlib.Path(account["profile"]) / "ouroboros-hosting-test")
except Exception as exc:
    out["error"] = repr(exc)
pathlib.Path(args["result"]).write_text(json.dumps(out), encoding="utf-8")
"""


# --- helpers ----------------------------------------------------------------------------------------------------------

def _ps(text: str, *, env: dict | None = None, timeout: int = 900):
    """Run Windows PowerShell 5.1 (module path reset, errors stop it); the JSON value ``text`` leaves in ``$out``.

    PowerShell 5.1 turns ``$null`` into no JSON at all (QUAL-18: GetBytes on null), so a script that sets no
    ``$out`` returns ``None`` through the literal ``null``.
    """
    body = "\n".join(("$env:PSModulePath = " + script.MODULE_PATH, "$ErrorActionPreference = 'Stop'",
                      "$ProgressPreference = 'SilentlyContinue'", "$out = $null", text,
                      "$json = [string](ConvertTo-Json -InputObject $out -Depth 6 -Compress)",
                      "if ($json.Length -eq 0) { $json = 'null' }",
                      "[Console]::Out.Write([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($json)))"))
    argv = [win_hosting.windows_paths()["powershell"], "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-EncodedCommand", script.ps_encoded(body)]
    base = {name: value for name, value in os.environ.items() if name.upper() != "PSMODULEPATH"}
    done = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                          env={**base, **(env or {})})
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-3000:]
    return json.loads(base64.b64decode("".join(done.stdout.decode("ascii", "replace").split())))


def _bytes(path: str) -> bytes | None:
    try:
        return pathlib.Path(path).read_bytes()
    except FileNotFoundError:
        return None


def _snapshot() -> dict:
    """The server as PowerShell and the files show it: service, rule, profiles, OpenSSH Users, config, admin keys."""
    paths = win_hosting.windows_paths()
    return {**_ps(_FACTS), "config": _bytes(paths["sshd_config"]), "admin_keys": _bytes(paths["admin_keys"])}


def _restore(before: dict) -> None:
    """Put the server back as ``before`` found it; a server installed since stays installed, stopped and disabled."""
    paths = win_hosting.windows_paths()
    for name, path in (("config", paths["sshd_config"]), ("admin_keys", paths["admin_keys"])):
        if before[name] is None:
            pathlib.Path(path).unlink(missing_ok=True)
        elif _bytes(path) != before[name]:
            pathlib.Path(path).write_bytes(before[name])
    rule, service, name = before["rule"], before["service"], script.ps_quote(script.RULE_NAME)
    if rule is None:
        lines = [f"Remove-NetFirewallRule -Name {name} -ErrorAction SilentlyContinue"]
    else:
        shape = (f"-Enabled {rule['enabled']} -Direction {rule['direction']} -Action {rule['action']} "
                 f"-Profile {script.ps_quote(rule['profile'])}")
        ports = "@(" + ", ".join(script.ps_quote(port) for port in rule["local_port"]) + ")"
        lines = [f"if (Get-NetFirewallRule -Name {name} -ErrorAction SilentlyContinue) {{ "
                 f"Set-NetFirewallRule -Name {name} {shape} }} else {{ New-NetFirewallRule -Name {name} "
                 f"-DisplayName {script.ps_quote(rule['display_name'])} -Protocol {rule['protocol']} "
                 f"-LocalPort {ports} {shape} | Out-Null }}"]
    if service:
        if service["start_type"] in ("Automatic", "Manual", "Disabled"):
            lines.append(f"Set-Service -Name sshd -StartupType {service['start_type']}")
        lines.append("Restart-Service -Name sshd -Force" if service["status"] == "Running" else
                     "Stop-Service -Name sshd -Force")
    else:
        lines.append("if (Get-Service -Name sshd -ErrorAction SilentlyContinue) { Stop-Service -Name sshd -Force; "
                     "Set-Service -Name sshd -StartupType Disabled }")
    _ps("\n".join(lines))


def _security(path) -> dict:
    """Owner SID, protection and allow/deny entries (SID, rights) of a file, as Windows reports them."""
    return _ps(_SECURITY, env={"OURO_TEST_PATH": str(path)})


def _entries(security: dict) -> list[tuple]:
    return sorted((ace["sid"], ace["rights"], ace["allow"]) for ace in security["aces"])


def _items(view: dict) -> dict:
    return {item["id"]: (item["state"], item["code"]) for item in view["items"]}


def _finish() -> dict:
    assert hosting_setup.wait_operation(WAIT), "the Windows hosting step did not end in time"
    return hosting_setup.operation_view()


def _approved(subject: dict) -> None:
    """The ``consent`` of these direct core calls: the qualifying owner approved each change (the approval itself is
    tests/test_win_hosting_consent.py)."""


def _setup(root, **kw) -> dict:
    hosting_setup.start_setup(root, **kw, consent=_approved)
    return _finish()


def _undo(root) -> dict:
    hosting_setup.start_undo(root, consent=_approved)
    return _finish()


def _keypair(folder: pathlib.Path, name: str) -> tuple[pathlib.Path, str]:
    """A new ed25519 key without a passphrase, readable by this account and SYSTEM only (ssh.exe insists)."""
    key = folder / name
    keygen = pathlib.Path(win_hosting.windows_paths()["sshd"]).with_name("ssh-keygen.exe")
    subprocess.run([str(keygen), "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(key)], check=True,
                   capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
    user = win_hosting.read_account()["sid"]
    hosting_setup._set_security(key, f"O:{user}D:P(A;;FA;;;{user})(A;;FA;;;SY)")
    return key, key.with_name(name + ".pub").read_text(encoding="ascii").strip()


def _ssh(user: str, folder: pathlib.Path, *options: str, key: pathlib.Path | None = None):
    """``whoami`` over a loopback SSH login as ``user``, never prompting."""
    ssh = pathlib.Path(win_hosting.windows_paths()["sshd"]).with_name("ssh.exe")
    argv = [str(ssh), "-F", "none", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
            "-o", f"UserKnownHostsFile={folder / 'known_hosts'}", "-o", "ConnectTimeout=30", *options]
    if key:
        argv += ["-o", "IdentitiesOnly=yes", "-i", str(key)]
    return subprocess.run([*argv, "-T", f"{user}@127.0.0.1", "whoami"], capture_output=True, timeout=180,
                          stdin=subprocess.DEVNULL)


def _sshd_effective(login: str) -> list[str]:
    done = subprocess.run([win_hosting.windows_paths()["sshd"], "-T", "-C",
                           f"user={login},host=localhost,addr=127.0.0.1"], capture_output=True, timeout=120,
                          stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout.decode("utf-8", "replace").splitlines()


def _same_key(line: str, lines: list[str]) -> bool:
    return any(found.split()[:2] == line.split()[:2] for found in lines)


def _run_as(user: str, password: str, *args: str, timeout: int = 300) -> None:
    """Run this Python with ``args`` as ``user`` in a fresh logon with its own profile (CreateProcessWithLogonW)."""
    import ctypes
    import ctypes.wintypes as wt

    class StartupInfo(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("reserved", wt.LPWSTR), ("desktop", wt.LPWSTR), ("title", wt.LPWSTR),
                    ("x", wt.DWORD), ("y", wt.DWORD), ("width", wt.DWORD), ("height", wt.DWORD),
                    ("columns", wt.DWORD), ("rows", wt.DWORD), ("fill", wt.DWORD), ("flags", wt.DWORD),
                    ("show", wt.WORD), ("reserved2", wt.WORD), ("reserved3", ctypes.c_void_p),
                    ("stdin", wt.HANDLE), ("stdout", wt.HANDLE), ("stderr", wt.HANDLE)]

    class ProcessInformation(ctypes.Structure):
        _fields_ = [("process", wt.HANDLE), ("thread", wt.HANDLE), ("pid", wt.DWORD), ("tid", wt.DWORD)]

    advapi32, kernel32 = ctypes.WinDLL("advapi32", use_last_error=True), ctypes.WinDLL("kernel32")
    advapi32.CreateProcessWithLogonW.argtypes = (
        wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, wt.LPCWSTR, wt.LPWSTR, wt.DWORD, ctypes.c_void_p, wt.LPCWSTR,
        ctypes.POINTER(StartupInfo), ctypes.POINTER(ProcessInformation))
    kernel32.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    kernel32.GetExitCodeProcess.argtypes = (wt.HANDLE, ctypes.POINTER(wt.DWORD))
    kernel32.TerminateProcess.argtypes = (wt.HANDLE, wt.UINT)
    kernel32.CloseHandle.argtypes = (wt.HANDLE,)
    command = ctypes.create_unicode_buffer(subprocess.list2cmdline([sys.executable, "-I", *args]))  # 1024 at most
    startup, process = StartupInfo(cb=ctypes.sizeof(StartupInfo), flags=0x1), ProcessInformation()  # hidden window
    if not advapi32.CreateProcessWithLogonW(user, ".", password, 0x1, None, command, 0x10 | 0x400, None,
                                            os.environ.get("SystemRoot", "C:\\Windows"), ctypes.byref(startup),
                                            ctypes.byref(process)):  # LOGON_WITH_PROFILE; new console, Unicode env
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        waited, code = kernel32.WaitForSingleObject(process.process, timeout * 1000), wt.DWORD(1)
        if waited:
            kernel32.TerminateProcess(process.process, 1)
        kernel32.GetExitCodeProcess(process.process, ctypes.byref(code))
        assert waited == 0 and code.value == 0, f"the process as {user} ended with {code.value} (wait {waited})"
    finally:
        kernel32.CloseHandle(process.process)
        kernel32.CloseHandle(process.thread)


def _as_user(user: str, password: str, folder: pathlib.Path, *, key: str = "") -> dict:
    """What the standard account's own process reads (and, with ``key``, writes) without elevation."""
    name = uuid.uuid4().hex[:8]
    args, result = folder / f"args-{name}.json", folder / f"result-{name}.json"
    args.write_text(json.dumps({"repo": str(REPO), "key": key, "result": str(result)}), encoding="utf-8")
    _run_as(user, password, str(folder / "child.py"), str(args))
    out = json.loads(result.read_text(encoding="utf-8"))
    assert "error" not in out, out
    return out


# --- unelevated reads (no change to the computer) ---------------------------------------------------------------------

def test_detect_unelevated_reads_service_rule_profile_and_config(tmp_path):
    """Detection reads the sshd service, the OpenSSH rule, the connection profiles, sshd_config and the host key
    fingerprints without asking for elevation, agrees with PowerShell, ssh-keygen and the files, and changes nothing.
    Where this process holds a full token, a standard account's own reads are checked by
    test_standard_user_refused_then_admitted_after_585."""
    before = _snapshot()
    view = win_hosting.detect(tmp_path / "data")
    items, paths = _items(view), win_hosting.windows_paths()
    service, rule = before["service"], before["rule"]
    assert items["server_installed"][0] == ("ready" if service else "missing")
    if service:
        expected = ("ready", "running_automatic") if service == {"status": "Running", "start_type": "Automatic"} else \
            ("missing", "not_automatic" if service["status"] == "Running" else "not_running")
        assert items["service_running_auto"] == expected
    if rule is None:
        assert items["firewall_rule"] == ("missing", "rule_absent")
    else:
        profiles = set(re.split(r",\s*", rule["profile"]))
        open_here = (rule["enabled"], rule["direction"], rule["action"], rule["protocol"].upper()) == \
            ("True", "Inbound", "Allow", "TCP") and "22" in rule["local_port"]
        assert (items["firewall_rule"][0] == "ready") == (open_here and "Private" in profiles
                                                          and not profiles & {"Public", "Any"})
    public = [profile["index"] for profile in before["profiles"] if profile["category"] == "Public"]
    offer = next(item for item in view["items"] if item["id"] == "network_category")["offer"]
    assert sorted(entry["index"] for entry in offer) == sorted(public)
    assert all(win_hosting.NETWORK_ID.fullmatch(entry["id"]) for entry in offer), offer  # Astra A9
    if before["profiles"]:
        assert items["network_category"][0] == ("missing" if public else "ready")
    default = _bytes(paths["sshd_config_default"])
    if not service:
        ownership = "absent"
    elif not os.path.isfile(paths["sshd"]) or os.path.exists(paths["admin_keys"]):
        ownership = "foreign"
    else:
        ownership = "adoptable" if before["config"] is None or before["config"] == default else "foreign"
    assert view["server"]["ownership"] == ownership
    keygen = pathlib.Path(paths["sshd"]).with_name("ssh-keygen.exe")
    printed = sorted(subprocess.run([str(keygen), "-l", "-f", str(pub)], capture_output=True, check=True,
                                    timeout=60, stdin=subprocess.DEVNULL).stdout.decode("ascii").split()[1]
                     for pub in pathlib.Path(paths["ssh_dir"]).glob("ssh_host_*_key.pub"))
    if view["first_connect"] is not None:
        assert sorted(view["first_connect"]["fingerprints"]) == printed
    assert _snapshot() == before


def _whoami(*args: str) -> list[dict]:
    whoami = pathlib.Path(os.environ.get("SystemRoot", "C:\\Windows"), "System32", "whoami.exe")
    done = subprocess.run([str(whoami), *args, "/fo", "csv"], capture_output=True, check=True, timeout=60,
                          stdin=subprocess.DEVNULL)
    return list(csv.DictReader(io.StringIO(done.stdout.decode("ascii", "replace"))))


def test_uac_admin_reads_real_token(tmp_path):
    """This token's user SID, Administrators (enabled or for deny only) and elevation type agree with whoami and
    the integrity level, and the card's administrator facts follow ``uac_admin``. A hosted runner's token is Default
    with Administrators enabled, so there this proves that case only; a Limited token needs an interactive Windows."""
    account = win_hosting.read_account()
    assert not account["error"], account
    assert account["sid"] == _whoami("/user")[0]["SID"]
    groups = {row["SID"]: row["Attributes"] for row in _whoami("/groups")}
    admins = groups.get(ADMINS, "")
    assert account["member_admins"] == ("Enabled group" in admins and "deny only" not in admins)
    assert account["admins_deny_only"] == ("Group used for deny only" in admins)
    assert account["elevation_type"] in (1, 2, 3)
    high = "S-1-16-12288" in groups
    assert high is ({2: True, 3: False}.get(account["elevation_type"], high))
    view = win_hosting.detect(tmp_path / "data")["account"]
    filtered = win_hosting.uac_admin(account["elevation_type"], account["member_admins"], account["admins_deny_only"])
    assert view["uac_admin"] is filtered and view["is_admin_target"] is (filtered or account["member_admins"])
    assert view["elevation_type"] == account["elevation_type"] and view["sid"] == account["sid"]
    if account["elevation_type"] == 1 and account["member_admins"]:
        assert filtered is False and view["is_admin_target"] is True


# --- the elevated steps (changes the computer, then puts it back) -----------------------------------------------------

# A stand-in for the elevated launch (``_launch_elevated``): nothing is started, elevated or not. It answers as the
# bootstrap's checks before the script promise to, from the SHA-256 values pinned in the bootstrap text: a staged file
# that no longer matches them, or a result.json already in the folder (``CreateNew`` fails), ends with exit code 3 and
# no script runs. Whether the real elevated bootstrap keeps that promise is read from its text in
# tests/test_win_hosting_script.py (test_staging_writes_no_result_and_the_bootstrap_creates_it_new); it is not run here.
_PINS = re.compile(r"\$scriptHash -ne '([0-9a-f]{64})' -or \$paramsHash -ne '([0-9a-f]{64})'")


def _bootstrap_refusal(seen: list):
    def launch(stage, bootstrap):
        stage = pathlib.Path(stage)
        script_sha, params_sha = _PINS.search(bootstrap).groups()
        staged = tuple(hashlib.sha256((stage / name).read_bytes()).hexdigest() for name in ("script.ps1", "params.json"))
        seen.append({"pinned": staged == (script_sha, params_sha), "result_there": (stage / "result.json").exists()})
        assert not seen[-1]["pinned"] or seen[-1]["result_there"], "the stand-in never runs a staged script"
        return {"error": 0, "exit_code": 3}
    return launch


@mutating
def test_bootstrap_tampered_script_fails_before_any_setup_command(tmp_path, monkeypatch):
    """Staged bytes changed after staging (an inert comment line in the script, one more action in the params) no
    longer match what the bootstrap pins, so its refusal (exit code 3, nothing run) is what the app sees: the outcome
    is script_tampered, no receipt is kept and the server reads exactly as it did. No elevated step runs."""
    before = _snapshot()
    _, line = _keypair(tmp_path, "admin_ed25519")  # an administrator key keeps one elevated action in every plan
    seen: list = []
    refusal = _bootstrap_refusal(seen)

    def tampered(name: str):
        def launch(stage, bootstrap):
            staged = pathlib.Path(stage) / name
            if name == "script.ps1":
                staged.write_bytes(staged.read_bytes() + b"# changed after staging\r\n")
            else:
                params = json.loads(staged.read_bytes())
                staged.write_bytes(json.dumps({**params, "actions": [*params["actions"], "password_off"]}).encode())
            return refusal(stage, bootstrap)
        return launch

    for name in ("script.ps1", "params.json"):
        monkeypatch.setattr(hosting_setup, "_launch_elevated", tampered(name))
        root = tmp_path / f"tampered-{name.split('.')[0]}"
        op = _setup(root, key=line)
        assert (op["state"], op["outcome"]) == ("failed", "script_tampered"), (name, op)
        assert win_hosting.load_state(root)["receipt"] is None
        assert _snapshot() == before, name
    assert seen == [{"pinned": False, "result_there": False}] * 2


@pytest.fixture(scope="module")
def hosted(tmp_path_factory):
    """One Setup by this account from the computer as found, with an administrator key; the result file's security
    is read before the stage folder goes. Undone, if still set up, and put back when the module ends."""
    folder = tmp_path_factory.mktemp("hosting")
    root, before, seen = folder / "data", _snapshot(), {}
    real = hosting_setup._read_result

    def read(stage, user_sid, params_sha):
        seen["result"] = _security(pathlib.Path(stage) / "result.json")
        return real(stage, user_sid, params_sha)

    try:
        ownership = win_hosting.detect(root)["server"]["ownership"]
        key, line = _keypair(folder, "admin_ed25519")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(hosting_setup, "_read_result", read)
            op = _setup(root, key=line)
        yield {"folder": folder, "root": root, "before": before, "ownership_before": ownership, "key": key,
               "line": line, "op": op, "receipt": win_hosting.load_state(root)["receipt"],
               "result": seen.get("result"), "login": win_hosting.detect(root)["account"]["name"]}
    finally:
        try:
            if win_hosting.load_state(root)["receipt"] is not None:
                _undo(root)
        finally:
            _restore(before)


@mutating
def test_elevated_setup_applies_on_adoptable_or_own_server(hosted):
    """Setup leaves sshd Running and Automatic, the OpenSSH rule open on Domain and Private but not Public, the
    administrator key authorized (a loopback login works), and password and keyboard-interactive login off, the
    directives first in sshd_config, exactly when Ouroboros installed the server itself; sshd -T agrees."""
    op, receipt, paths = hosted["op"], hosted["receipt"], win_hosting.windows_paths()
    assert (op["state"], op["outcome"]) == ("done", "applied"), op
    if hosted["ownership_before"] not in ("absent", "adoptable"):
        pytest.skip(f"this server was {hosted['ownership_before']} before Setup, not one Ouroboros may set up")
    own = receipt["own_install"]
    assert receipt["server"] == ("installed" if own else "adopted")
    facts = _ps(_FACTS)
    assert facts["service"] == {"status": "Running", "start_type": "Automatic"}
    rule, profiles = facts["rule"], set(re.split(r",\s*", facts["rule"]["profile"]))
    assert (rule["enabled"], rule["direction"], rule["action"]) == ("True", "Inbound", "Allow"), rule
    assert "Private" in profiles and not profiles & {"Public", "Any"}, rule
    config = _bytes(paths["sshd_config"]) or b""
    assert receipt["sshd_config_sha256_after"] == hashlib.sha256(config).hexdigest()
    effective = _sshd_effective(hosted["login"])
    if own:
        assert config.decode("latin-1").splitlines()[:len(script.CONFIG_BLOCK)] == list(script.CONFIG_BLOCK)
        assert {"passwordauthentication no", "kbdinteractiveauthentication no"} <= set(effective)
        # OpenSSH before 8.7 prints ChallengeResponseAuthentication on its own line; it must be off there too.
        assert all(line == "challengeresponseauthentication no" for line in effective
                   if line.startswith("challengeresponseauthentication "))
    else:
        assert script.MARKER.encode("ascii") not in config
    assert _same_key(hosted["line"], win_hosting.decode_key_lines(_bytes(paths["admin_keys"])))
    view = win_hosting.detect(hosted["root"])
    items = _items(view)
    assert view["server"]["ownership"] == "ours" and view["receipt_present"] is True
    for name in ("server_installed", "service_running_auto", "firewall_rule", "account_allowed"):
        assert items[name][0] == "ready", (name, items[name])
    assert items["key_authorized"] == ("ready", "authorized_by_receipt")
    assert items["password_login_off"] == (("ready", "password_off") if own else ("not_applicable", "adopted_server"))
    login = _ssh(hosted["login"], hosted["folder"], key=hosted["key"])
    assert login.returncode == 0, login.stderr.decode("utf-8", "replace")


@mutating
def test_admin_keys_file_sddl_is_O_BA_PAI_SY_BA(hosted):
    """administrators_authorized_keys: owner Administrators, protected, full control for SYSTEM and Administrators
    only (``O:BAD:PAI(A;;FA;;;SY)(A;;FA;;;BA)``)."""
    security = _security(win_hosting.windows_paths()["admin_keys"])
    assert security["owner"] == ADMINS and security["protected"], security["sddl"]
    assert _entries(security) == sorted([(SYSTEM, FULL, True), (ADMINS, FULL, True)]), security["sddl"]


@mutating
def test_result_file_owner_is_administrators_and_receipt_owner_only(hosted):
    """Astra A2: the elevated bootstrap created the result file itself: owned by Administrators (which only an
    elevated process can name), writable by SYSTEM and Administrators only, readable by this account; the receipt
    lives in a file only its owner may open."""
    from ouroboros.platform_tcp_owner import verify_windows_private_handle

    user, result = win_hosting.read_account()["sid"], hosted["result"]
    assert result is not None, "the result file was not read"
    assert result["owner"] == ADMINS and result["protected"], result["sddl"]
    assert _entries(result) == sorted([(user, READ, True), (SYSTEM, FULL, True), (ADMINS, FULL, True)]), \
        result["sddl"]
    state = hosted["root"] / "state" / win_hosting.STATE_NAME
    receipt = _security(state)
    assert receipt["owner"] in (user, ADMINS) and receipt["protected"], receipt["sddl"]
    assert _entries(receipt) == [(OWNER_RIGHTS, FULL, True)], receipt["sddl"]
    with open(state, "rb") as handle:
        verify_windows_private_handle(handle.fileno())


@mutating
def test_rerun_is_noop(hosted):
    """A second Setup with the same key runs elevated, reports every step as already done and changes no byte,
    service, rule or receipt field (other than its time)."""
    before = _snapshot()
    receipt = win_hosting.load_state(hosted["root"])["receipt"]
    op = _setup(hosted["root"], key=hosted["line"])
    assert (op["state"], op["outcome"]) == ("done", "applied"), op
    assert op["actions"] and {row["result"] for row in op["actions"]} == {"already"}, op["actions"]
    assert _snapshot() == before
    after = win_hosting.load_state(hosted["root"])["receipt"]
    assert {**after, "at": ""} == {**receipt, "at": ""}


@mutating
def test_password_and_kbdinteractive_refused_after_own_install(hosted):
    """After Ouroboros installed the server itself, the server offers neither password nor keyboard-interactive login,
    only keys. A server Ouroboros adopted keeps its password setting; the run where the server is installed by Setup
    covers this test."""
    if not hosted["receipt"]["own_install"]:
        pytest.skip("Ouroboros adopted this server, so password login stays as it was")
    effective = _sshd_effective(hosted["login"])
    assert {"passwordauthentication no", "kbdinteractiveauthentication no"} <= set(effective)
    refused = _ssh(hosted["login"], hosted["folder"], "-o", "PubkeyAuthentication=no",
                   "-o", "PreferredAuthentications=password,keyboard-interactive")
    methods = re.search(rb"Permission denied \(([^)]*)\)", refused.stderr)
    assert refused.returncode == 255 and methods and methods.group(1).split(b",") == [b"publickey"], refused.stderr


@mutating
def test_standard_user_refused_then_admitted_after_585(hosted, tmp_path):
    """A standard account whose own process wrote its key file unelevated is refused while the stock AllowGroups
    requires OpenSSH Users, and admitted once the elevated step adds it to S-1-5-32-585. That step answers into a
    result file the standard account owns, as an administrator approving for it would. The account's own unelevated
    reads of the service, rule, profiles and sshd_config agree with the card."""
    paths = win_hosting.windows_paths()
    text = _bytes(paths["sshd_config"]) or _bytes(paths["sshd_config_default"]) or b""
    if "openssh users" not in win_hosting.parse_sshd_access(text.decode("latin-1"))["allow_groups"]:
        pytest.skip("this server's configuration does not limit logins to OpenSSH Users")
    user, password = "ouro" + secrets.token_hex(4), "Aa1!" + secrets.token_urlsafe(18)
    sid = _ps(_NEW_USER, env={"OURO_TEST_USER": user, "OURO_TEST_PASSWORD": password})
    try:
        key, line = _keypair(tmp_path, "standard_ed25519")
        shared = tmp_path / "child"
        shared.mkdir()
        hosting_setup._set_security(shared, f"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;{sid})")
        (shared / "child.py").write_text(_CHILD, encoding="utf-8")
        first = _as_user(user, password, shared, key=line)
        assert first["account"]["sid"] == sid and first["written"], first
        assert _items(first["view"])["account_allowed"] == ("missing", "not_in_openssh_users")
        assert _items(first["view"])["key_authorized"] == ("ready", "keys_present")
        refused = _ssh(user, tmp_path, key=key)
        assert refused.returncode == 255, refused.stderr.decode("utf-8", "replace")
        stage = tmp_path / "stage"
        stage.mkdir()
        params = {"version": 2, "kind": "setup", "operation": "standard-585", "actions": ["add_585"],
                  "target_sid": sid, "is_admin_target": False, "key_b64": "", "networks": [], "own_install": False,
                  "expect": {"service_exists": True, "config_sha256": None}}
        staged = hosting_setup.stage_files(stage, "setup", params)
        assert hosting_setup._launch_elevated(stage, staged["bootstrap"]) == {"error": 0, "exit_code": 0}
        result = hosting_setup._read_result(stage, sid, staged["params_sha256"])
        assert result and result["outcome"] == "applied" and result["actions"] == {"add_585": "applied"}, result
        security = _security(stage / "result.json")
        assert security["owner"] == ADMINS and (sid, READ, True) in _entries(security), security["sddl"]
        second = _as_user(user, password, shared)
        assert _items(second["view"])["account_allowed"] == ("ready", "allowed")
        admitted = _ssh(user, tmp_path, key=key)
        assert admitted.returncode == 0, admitted.stderr.decode("utf-8", "replace")
        assert admitted.stdout.decode("utf-8", "replace").strip().lower().endswith("\\" + user)
        items = _items(second["view"])
        assert items["server_installed"] == ("ready", "installed")
        assert items["service_running_auto"] == ("ready", "running_automatic")
        assert items["firewall_rule"] == ("ready", "domain_private")
        assert items["network_category"][0] in ("ready", "missing")
    finally:
        _ps(_REMOVE_USER, env={"OURO_TEST_SID": sid})


@mutating
def test_undo_restores_baseline_differences_empty(hosted):
    """Undo reports no difference and returns the server to the computer as found: service, rule, administrators'
    key file and OpenSSH Users as before; a server Setup installed stays installed, stopped and disabled; sshd_config
    without the block Setup added. The card reads the server as before, and a second Undo is refused."""
    before = hosted["before"]
    receipt = win_hosting.load_state(hosted["root"])["receipt"]
    op = _undo(hosted["root"])
    assert (op["state"], op["outcome"], op.get("differences")) == ("done", "undone", []), op
    now = _snapshot()
    installed = receipt["installed"]
    assert now["service"] == ({"status": "Stopped", "start_type": "Disabled"} if installed else before["service"])
    assert now["rule"] == before["rule"]
    assert now["admin_keys"] == before["admin_keys"]
    assert now["members_585"] == before["members_585"]
    if before["config"] is not None:
        assert now["config"] == before["config"]
    else:
        assert script.MARKER.encode("ascii") not in (now["config"] or b"")
    view = win_hosting.detect(hosted["root"])
    assert view["receipt_present"] is False
    # A server this Ouroboros installed stays its own after Undo (Carbon C4), so a later Setup turns password login off.
    assert view["server"]["ownership"] == ("ours" if installed else hosted["ownership_before"])
    with pytest.raises(win_hosting.HostingError) as again:
        hosting_setup.start_undo(hosted["root"], consent=_approved)
    assert again.value.code == "receipt_missing"


@mutating
def test_pre_existing_foreign_server_config_and_rule_byte_identical(tmp_path):
    """A10: on a server set up outside Ouroboros (its own sshd_config, its rule open everywhere, its service
    stopped), Setup changes only what was asked that is not the server's own configuration, here an administrator
    key. sshd_config stays byte for byte, the rule and the service state for state, through Setup and Undo."""
    before = _snapshot()
    if before["service"] is None:
        pytest.skip("no OpenSSH Server on this computer to stand for one set up outside Ouroboros")
    paths, name = win_hosting.windows_paths(), script.ps_quote(script.RULE_NAME)
    try:
        own = (before["config"] or _bytes(paths["sshd_config_default"]) or b"") + b"\r\n# Set up by its administrator\r\n"
        pathlib.Path(paths["sshd_config"]).write_bytes(own)
        _ps(f"if (Get-NetFirewallRule -Name {name} -ErrorAction SilentlyContinue) {{ "
            f"Set-NetFirewallRule -Name {name} -Enabled True -Profile Any }} else {{ New-NetFirewallRule -Name {name} "
            f"-DisplayName 'OpenSSH Server' -Enabled True -Direction Inbound -Protocol TCP -LocalPort 22 -Action Allow "
            f"-Profile Any | Out-Null }}\nSet-Service -Name sshd -StartupType Manual\nStop-Service -Name sshd -Force")
        configured = _snapshot()
        root = tmp_path / "data"
        assert win_hosting.detect(root)["server"]["ownership"] == "foreign"
        _, line = _keypair(tmp_path, "admin_ed25519")
        op = _setup(root, key=line)
        assert (op["state"], op["outcome"]) == ("done", "applied"), op
        assert [row["name"] for row in op["actions"]] == ["admin_key"], op["actions"]
        assert win_hosting.load_state(root)["receipt"]["server"] == "untouched"  # Neon N3: a key adopts nothing
        after = _snapshot()
        assert {k: after[k] for k in ("config", "rule", "service")} == {k: configured[k] for k in ("config", "rule",
                                                                                                    "service")}
        assert _same_key(line, win_hosting.decode_key_lines(after["admin_keys"]))
        undone = _undo(root)
        assert (undone["state"], undone["outcome"]) == ("done", "undone"), undone
        final = _snapshot()
        assert {k: final[k] for k in ("config", "rule", "service")} == {k: configured[k] for k in ("config", "rule",
                                                                                                    "service")}
        assert (final["admin_keys"] is None) == (configured["admin_keys"] is None)
        assert win_hosting.decode_key_lines(final["admin_keys"]) == win_hosting.decode_key_lines(configured["admin_keys"])
    finally:
        _restore(before)


# --- fix round 1 (inbound review): Windows-only checks of the assumptions the portable tests cannot see -------------

def test_an_open_file_pins_its_folder_chain(tmp_path):
    """Astra A2: the bootstrap keeps script.ps1 and params.json open without delete sharing. While one is open,
    neither the stage folder nor its parent can be renamed, so the folder it checked is the one it creates the result
    in. Once closed, both can."""
    parent = tmp_path / "win_hosting_stage"
    stage = parent / "operation"
    stage.mkdir(parents=True)
    (stage / "script.ps1").write_bytes(b"x")
    with open(stage / "script.ps1", "rb"):
        for folder in (stage, parent):
            with pytest.raises(PermissionError):
                os.rename(folder, folder.with_name(folder.name + "-moved"))
    os.rename(stage, stage.with_name("operation-moved"))


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"], ids=["plain", "bom"])
def test_config_block_keeps_the_files_bytes(tmp_path, bom):
    """Carbon C4: Add-ConfigBlock puts the block after a UTF-8 byte order mark; Remove-ConfigBlock gives back the
    file byte for byte."""
    path = tmp_path / "sshd_config"
    original = bom + b"# stock\r\nAllowGroups administrators\r\n"
    path.write_bytes(original)
    env = {"OURO_TEST_PATH": str(path)}
    config = script.WRITE_PS + script.CONFIG_PS
    _ps(config + "\n$out = Add-ConfigBlock $env:OURO_TEST_PATH", env=env)
    block = ("\r\n".join(script.CONFIG_BLOCK) + "\r\n").encode("ascii")
    assert path.read_bytes() == bom + block + original[len(bom):]
    _ps(config + "\n$out = Remove-ConfigBlock $env:OURO_TEST_PATH", env=env)
    assert path.read_bytes() == original


def test_token_user_sid_survives_garbage_collection():
    """Astra A15: the TOKEN_USER buffer stays alive until its SID is copied, under collection pressure too."""
    import gc

    expected = _whoami("/user")[0]["SID"]
    for _ in range(200):
        gc.collect()
        assert win_hosting._token_facts()["sid"] == expected


def test_a_single_firewall_profile_serializes_as_a_list():
    """Astra A11: the rule's earlier profile is a list in the JSON Windows PowerShell 5.1 writes, one profile too."""
    out = _ps(script.RULE_PS + "\n$out = Get-RuleBefore ([pscustomobject]@{ Enabled = 'False'; Profile = 'Any' })")
    assert out == {"enabled": False, "profile": ["Any"]}


@mutating
def test_a_result_file_the_account_created_first_is_never_read(tmp_path, monkeypatch):
    """Astra A2, Neon N2: a result.json this account put in the stage folder before the launch (made-up data bound to
    the right params, saying applied) is never read as the answer: the bootstrap could not create its own (the
    stand-in ends with 3, nothing run), and the real custody check refuses the file this account owns. No receipt is
    kept and nothing on the computer changes. No elevated step runs."""
    before = _snapshot()
    _, line = _keypair(tmp_path, "admin_ed25519")
    seen: list = []
    refusal = _bootstrap_refusal(seen)

    def launch(stage, bootstrap):
        stage = pathlib.Path(stage)
        sha = hashlib.sha256((stage / "params.json").read_bytes()).hexdigest()
        planted = {"version": 2, "kind": "setup", "complete": True, "outcome": "applied", "error": "", "errors": {},
                   "params_sha256": sha, "actions": {"admin_key": "applied"}}
        (stage / "result.json").write_bytes(json.dumps(planted).encode("utf-8"))
        return refusal(stage, bootstrap)

    monkeypatch.setattr(hosting_setup, "_launch_elevated", launch)
    root = tmp_path / "data"
    op = _setup(root, key=line)
    assert (op["state"], op["outcome"]) == ("failed", "script_tampered"), op
    assert seen == [{"pinned": True, "result_there": True}]
    assert win_hosting.load_state(root)["receipt"] is None
    assert _snapshot() == before


# Stand-ins for the network and firewall cmdlets: a function shadows the cmdlet of its name, so the shared PowerShell
# steps run against these rows and change nothing on this computer.
_NETWORK_STUBS = r"""
$script:Rows = @(
    [pscustomobject]@{ InstanceID = '{7}'; Name = 'Home LAN'; InterfaceIndex = 7; NetworkCategory = 'Public' },
    [pscustomobject]@{ InstanceID = '{7}'; Name = 'Home LAN'; InterfaceIndex = 12; NetworkCategory = 'Public' },
    [pscustomobject]@{ InstanceID = '{9}'; Name = 'Cafe'; InterfaceIndex = 9; NetworkCategory = 'Public' })
function Get-NetConnectionProfile { $script:Rows }
function Set-NetConnectionProfile($InputObject, $NetworkCategory) { $InputObject.NetworkCategory = [string]$NetworkCategory }
function Get-Categories { return ,@($script:Rows | ForEach-Object { [string]$_.NetworkCategory }) }
"""


def test_two_connections_of_one_network_change_and_check_together():
    """Carbon RR1 N1: Setup changes every row of the ticked network (recording its earlier category once, before the
    change) and reads them again; Undo puts every row back, and a row left Private is a difference."""
    out = _ps(_NETWORK_STUBS + script.NETWORK_PS + r"""
$record = [ordered]@{ network_before = @() }
$set = Set-NetworkPrivate ([pscustomobject]@{ id = '{7}'; name = 'Home LAN' }) $record
$gone = Set-NetworkPrivate ([pscustomobject]@{ id = '{42}'; name = 'Gone' }) $record
$after = Get-Categories
$script:Rows[1].NetworkCategory = 'Public'
$half = Get-NetworkDifference '{7}' 'Public'
$renamed = [ordered]@{ set = (Set-NetworkPublic '{7}' 'Other LAN'); diff = (Get-NetworkDifference '{7}' 'Public' 'Other LAN') }
$back = Set-NetworkPublic '{7}' 'Home LAN'
$out = [ordered]@{ set = $set; gone = $gone; record = $record.network_before; after = $after; half = $half; back = $back;
    clean = (Get-NetworkDifference '{7}' 'Public' 'Home LAN'); absent = (Set-NetworkPublic '{42}' 'Gone');
    renamed = $renamed; final = (Get-Categories) }
""")
    assert (out["set"], out["gone"]) == ("applied", "skipped:network_changed")
    assert out["record"] == [{"id": "{7}", "name": "Home LAN", "category": "Public"}]
    assert out["after"] == ["Private", "Private", "Public"]
    assert out["half"] == {"expected": "Public", "observed": "Private"}
    assert (out["back"], out["clean"], out["absent"]) == ("applied", None, "skipped:network_changed")
    # RR2 A12: Undo names a network by its identity and name; a profile renamed since Setup is not changed back and
    # reads as a difference, so its record stays for the owner.
    assert out["renamed"] == {"set": "skipped:network_changed",
                              "diff": {"expected": "Public", "observed": "absent_or_renamed"}}
    assert out["final"] == ["Public", "Public", "Public"]


# Stand-ins for the firewall cmdlets, the firewall service's own Public default and the server's ports, as
# Get-SshExposure reads them: only these rows exist. RULE_PS defines Get-SshPorts (a real sshd -T) and
# Get-WindowsPublicDefault (the firewall service), and a later function of the same name replaces an earlier one, so
# these stand-ins are defined after RULE_PS; the cmdlet stand-ins would shadow the cmdlets in either order.
_EXPOSURE_STUBS = r"""
function Get-NetFirewallProfile { [CmdletBinding()] param($Name, $PolicyStore) if ($script:Broken -ceq 'profile') { throw 'access denied' }; $script:Public }
function Get-NetFirewallRule { [CmdletBinding()] param($Name, $PolicyStore)
    if ($script:Broken -ceq 'rules' -and -not $Name) { throw 'the policy store could not be read' }
    $script:Rules | Where-Object { -not $Name -or $_.Name -ceq $Name } }
function Get-NetFirewallPortFilter { [CmdletBinding()] param([Parameter(ValueFromPipeline = $true)]$InputObject) process { $InputObject.Filter } }
function Get-NetFirewallApplicationFilter { [CmdletBinding()] param([Parameter(ValueFromPipeline = $true)]$InputObject) process { [pscustomobject]@{ Program = $InputObject.Program } } }
function Get-SshPorts([string]$Sshd) { if ($script:Broken -ceq 'ports') { throw 'sshd -T exited with code 1' }; $script:Ports }
function Get-WindowsPublicDefault { if ($script:Broken -ceq 'service') { throw 'the firewall service did not answer' }; $script:Applied }
function New-Rule($Name, $Profile, $Protocol, $Port, $Program = 'Any', $Action = 'Allow') {
    [pscustomobject]@{ Name = $Name; DisplayName = $Name; Enabled = 'True'; Direction = 'Inbound'; Action = $Action;
        Profile = $Profile; Program = $Program; Filter = [pscustomobject]@{ Protocol = $Protocol; LocalPort = @($Port) } }
}
"""
_SSHD = r"C:\Windows\System32\OpenSSH\sshd.exe"
_UNKNOWN = "Windows does not report whether its firewall is on and blocks incoming connections on public networks"


@pytest.mark.parametrize("other,setting,found", [
    (None, None, ""),
    (("Wide", "Public", "TCP", "20-25"), None, "admits SSH on public networks"),
    (("Every port", "Any", "6", "Any"), None, "admits SSH on public networks"),
    (("Only sshd", "Domain, Private, Public", "TCP", "22", _SSHD), None, "admits SSH on public networks"),
    (("Keyword", "Public", "TCP", "RPC"), None, "admits ports this check cannot read (RPC)"),
    (("Datagrams", "Public", "UDP", "22"), None, ""),
    (("Below", "Public", "TCP", "1-21"), None, ""),
    (("Home", "Private", "TCP", "22"), None, ""),
    (("Another program", "Public", "TCP", "22", r"C:\Tools\other.exe"), None, ""),
    (("Blocked", "Public", "TCP", "22", "Any", "Block"), None, ""),
    ((script.RULE_NAME, "Private", "TCP", "22"), None, ""),
    ((script.RULE_NAME, "Domain, Private, Public", "TCP", "22"), None, "admits SSH on public networks"),
    (None, "$script:Ports = @('2222')", "listen on port 2222"),
    (None, "$script:Public.Enabled = 'False'", "off for public networks"),
    (None, "$script:Public.DefaultInboundAction = 'Allow'", "lets connections in on public networks"),
    (None, "$script:Public.DefaultInboundAction = 'Block'; $script:Broken = 'service'", ""),
    (None, "$script:Applied.DefaultInboundAction = 1", "lets connections in on public networks"),
    (None, "$script:Applied.DefaultInboundAction = $null", _UNKNOWN),
    (None, "$script:Applied.DefaultInboundAction = 2", _UNKNOWN),
    (None, "$script:Public.Enabled = 'NotConfigured'", ""),
    (None, "$script:Public.Enabled = 'NotConfigured'; $script:Applied.Enabled = $false", "off for public networks"),
    (None, "$script:Public.Enabled = 'NotConfigured'; $script:Applied.Enabled = 'True'", _UNKNOWN),
    (None, "$script:Broken = 'service'", "could not be read (the firewall service did not answer)"),
    (None, "$script:Broken = 'ports'", "could not be read (sshd -T exited with code 1)"),
    (None, "$script:Broken = 'rules'", "could not be read (the policy store could not be read)"),
    (None, "$script:Broken = 'profile'", "could not be read (access denied)"),
], ids=["clean", "range", "any-port", "program", "keyword", "udp", "range-below", "private", "other-program",
        "block-rule", "own-rule-private-only", "own-rule-public", "port-2222", "firewall-off", "default-allow",
        "default-block-set", "default-unset-allow", "default-unset-unreported", "default-unset-unexpected",
        "enabled-unset-on", "enabled-unset-off", "enabled-unset-unreported", "service-unreadable",
        "ports-unreadable", "rules-unreadable", "profile-unreadable"])
def test_a_new_server_starts_only_when_nothing_admits_it_on_a_public_network(other, setting, found):
    """RR2 A7 and fix 3 (replaces Neon RR1 N2's Close-SshRule): Get-SshExposure reads the server's ports, the Public
    profile's policy and every enabled inbound allow rule of the effective policy, port ranges and Any included; a
    port entry it cannot evaluate, and a reading that fails, are reasons to stay stopped. A Public setting the
    effective policy leaves NotConfigured is read from the firewall service; one it does not report keeps the server
    stopped. The rule Setup sets is read like any other, so a narrower Private-only one passes. Stand-in cmdlets
    only: nothing on this computer is read or changed."""
    rows = [] if other and other[0] == script.RULE_NAME else ["(New-Rule '" + script.RULE_NAME + "' 'Domain, Private' 'TCP' '22')"]
    if other:
        rows.append("(New-Rule " + " ".join(script.ps_quote(value) for value in other) + ")")
    out = _ps(script.RULE_PS + _EXPOSURE_STUBS + f"""
$script:Public = [pscustomobject]@{{ Enabled = 'True'; DefaultInboundAction = 'NotConfigured' }}
$script:Applied = [pscustomobject]@{{ Enabled = $true; DefaultInboundAction = 0 }}
$script:Rules = @({", ".join(rows)})
$script:Ports = @('22')
$script:Broken = ''
{setting or ""}
$out = Get-SshExposure {script.ps_quote(_SSHD)}
""")
    assert (found in out) if found else out == "", out
