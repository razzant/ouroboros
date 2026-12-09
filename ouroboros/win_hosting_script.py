"""Windows hosting: the elevated setup and undo PowerShell, its bootstrap, the D7 quoting helpers and Copy commands.

The setup and undo scripts are fixed text. What varies (the actions, the target account's SID, a base64 key, the
interface indices, the validated undo record) travels in ``params.json``; every path is derived inside the script from
the system's own folders and that SID, so no path, command or directive comes from the params. The bootstrap is the
only text built per launch: it resets ``PSModulePath``, reads both staged files into memory, compares their SHA-256 to
the values the medium-integrity process computed, and runs the script only when both match. Copy commands perform
the same steps for an administrator PowerShell window, with no double quote, SIDs instead of localized group names,
and keys written as ASCII by ``Set-Content``.
"""

from __future__ import annotations

import base64
import ntpath
import re
from typing import Any, Iterable

RULE_NAME = "OpenSSH-Server-In-TCP"
CAPABILITY = "OpenSSH.Server~~~~0.0.1.0"
SID_OPENSSH_USERS = "S-1-5-32-585"
SID_ADMINS = "S-1-5-32-544"
SID_SYSTEM = "S-1-5-18"
ADMIN_KEYS_SDDL = "O:BAD:PAI(A;;FA;;;SY)(A;;FA;;;BA)"
MARKER = "# Added by Ouroboros hosting setup"
# Before OpenSSH 8.7 ChallengeResponseAuthentication (on by default) turns keyboard-interactive login back on whatever
# KbdInteractiveAuthentication says; from 8.7 it is another name for it. Setting both covers either version.
PASSWORD_LINES = ("PasswordAuthentication no", "KbdInteractiveAuthentication no", "ChallengeResponseAuthentication no")
CONFIG_BLOCK = (MARKER, *PASSWORD_LINES)
KEY_TYPES = ("ssh-ed25519", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521",
             "sk-ssh-ed25519@openssh.com", "sk-ecdsa-sha2-nistp256@openssh.com", "ssh-rsa")
ELEVATED_ACTIONS = ("install_capability", "service", "firewall", "network_private", "add_585", "admin_key",
                    "password_off")
SETUP_PARAM_KEYS = frozenset({"version", "kind", "actions", "target_sid", "is_admin_target", "key_b64", "interfaces"})
UNDO_PARAM_KEYS = frozenset({"version", "kind", "target_sid", "capability_installed_by_us", "service_existed",
                             "start_type_before", "status_before", "rule_existed", "rule_enabled_before",
                             "rule_profile_before", "admin_keys_existed", "network_before", "group_added",
                             "key_sha_admin", "remove_config_block", "sshd_config_sha256_after", "server_changes"})
MODULE_PATH = "$env:SystemRoot + '\\System32\\WindowsPowerShell\\v1.0\\Modules;' + $env:ProgramFiles + " \
              "'\\WindowsPowerShell\\Modules'"

_QUOTES = "'‘’‚‛"  # PowerShell reads all four as a single quote
_ARG = re.compile(r"[A-Za-z0-9_.:=/,-]+")


def ps_quote(text: Any) -> str:
    """``text`` as a PowerShell single-quoted literal: every single-quote character doubled; a line break or NUL is
    refused rather than escaped."""
    value = str(text)
    if any(ch in value for ch in "\r\n\x00"):
        raise ValueError("a PowerShell literal cannot hold a line break or NUL")
    return "'" + "".join(ch * 2 if ch in _QUOTES else ch for ch in value) + "'"


def _args(args: str | Iterable[str]) -> str:
    tokens = args.split(" ") if isinstance(args, str) else list(args)
    if not tokens or not all(isinstance(token, str) and _ARG.fullmatch(token) for token in tokens):
        raise ValueError("native arguments are plain words of letters, digits and _ . : = / , -")
    return " ".join(tokens)


def ps_call(path: str, args: str | Iterable[str]) -> str:
    """The D7 form of one native call: ``& '<path>' <args>; exit $LASTEXITCODE``."""
    return f"& {ps_quote(path)} {_args(args)}; exit $LASTEXITCODE"


_SHIMS = (("$env:LOCALAPPDATA", "Ouroboros\\bin\\ouroboros.cmd"),
          ("$env:LOCALAPPDATA", "Programs\\Ouroboros\\bin\\ouroboros.cmd"),
          ("$env:ProgramFiles", "Ouroboros\\bin\\ouroboros.cmd"))


def ps_discover_call(args: str | Iterable[str]) -> str:
    """The D7 discovery form: the first packaged ``ouroboros.cmd`` in the fixed locations, else PATH."""
    found = ", ".join(f"(Join-Path {root} {ps_quote(tail)})" for root, tail in _SHIMS)
    return (f"$c = @({found}) | Where-Object {{ Test-Path -LiteralPath $_ }} | Select-Object -First 1; "
            "if (-not $c) { $c = (Get-Command ouroboros.cmd -CommandType Application -ErrorAction SilentlyContinue "
            "| Select-Object -First 1).Source }; "
            f"if ($c) {{ & $c {_args(args)}; exit $LASTEXITCODE }} else "
            "{ [Console]::Error.WriteLine('ouroboros_cli_not_found'); exit 127 }")


def ps_encoded(text: str) -> str:
    """The ``-EncodedCommand`` value: base64 of the UTF-16LE text."""
    return base64.b64encode(text.encode("utf-16-le")).decode("ascii")


def cmd_template(ps_text: str) -> str:
    """One cmd line that runs ``ps_text``; nothing in it is quoted."""
    return ("powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand "
            + ps_encoded(ps_text))


_BLOCK = "$Block = @(" + ", ".join(ps_quote(line) for line in CONFIG_BLOCK) + ")"

# The normalising writer: UTF-8 (BOM or none) or UTF-16 (BOM or none) in, ASCII with CRLF and a final newline out;
# blank lines dropped; a key compared by its type and blob, whatever its comment. ``ouroboros.win_hosting`` holds the
# same algorithm in Python. No double quote and no ``>``: Copy commands include it verbatim.
KEYS_PS = r"""
function Read-KeyLines([string]$Path) {
    $text = ''
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        $b = [IO.File]::ReadAllBytes($Path)
        if ($b.Length -ge 3 -and $b[0] -eq 239 -and $b[1] -eq 187 -and $b[2] -eq 191) { $text = [Text.Encoding]::UTF8.GetString($b, 3, $b.Length - 3) }
        elseif ($b.Length -ge 2 -and $b[0] -eq 255 -and $b[1] -eq 254) { $text = [Text.Encoding]::Unicode.GetString($b, 2, $b.Length - 2) }
        elseif ($b.Length -ge 2 -and $b[0] -eq 254 -and $b[1] -eq 255) { $text = [Text.Encoding]::BigEndianUnicode.GetString($b, 2, $b.Length - 2) }
        elseif ($b.Length -ge 2 -and $b[0] -ne 0 -and $b[1] -eq 0) { $text = [Text.Encoding]::Unicode.GetString($b) }
        elseif ($b.Length -ge 2 -and $b[0] -eq 0 -and $b[1] -ne 0) { $text = [Text.Encoding]::BigEndianUnicode.GetString($b) }
        else { $text = [Text.Encoding]::UTF8.GetString($b) }
    }
    $out = @()
    foreach ($l in [regex]::Split($text, '\r?\n')) {
        $t = $l.Trim([char[]]@(32, 9, 13))
        if ($t -ne '') { $out += $t }
    }
    return $out
}
function Get-KeyId([string]$Line) {
    $p = @($Line -split '\s+')
    for ($i = 0; $i -lt $p.Count - 1; $i++) { if ($p[$i] -cmatch '^(ssh-|ecdsa-|sk-)') { return $p[$i] + ' ' + $p[$i + 1] } }
    return $Line
}
function Get-LineSha([string]$Line) {
    $h = [Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::ASCII.GetBytes($Line))
    return ([BitConverter]::ToString($h) -replace '-', '').ToLowerInvariant()
}
function Update-KeysFile([string]$Path, [string]$Add, [string[]]$RemoveSha) {
    $existed = Test-Path -LiteralPath $Path -PathType Leaf
    $keep = @()
    $removed = 0
    foreach ($l in (Read-KeyLines $Path)) {
        if ($RemoveSha -and ($RemoveSha -ccontains (Get-LineSha $l))) { $removed++ } else { $keep += $l }
    }
    $added = ''
    if ($Add) {
        $id = Get-KeyId $Add
        if (@($keep | Where-Object { (Get-KeyId $_) -ceq $id }).Count -eq 0) { $keep += $Add; $added = Get-LineSha $Add }
    }
    if (($added -or $removed) -and $keep.Count) { Set-Content -LiteralPath $Path -Value $keep -Encoding ascii }
    elseif ($removed) { [IO.File]::WriteAllBytes($Path, [byte[]]@()) }
    if ($added) {
        $check = Read-KeyLines $Path
        $first = [IO.File]::ReadAllBytes($Path)
        if (@($check | Where-Object { (Get-KeyId $_) -ceq $id }).Count -eq 0 -or $first.Length -eq 0 -or $first[0] -eq 0) {
            throw 'the key file did not read back as written'
        }
    }
    return [ordered]@{ added = $added; removed = $removed; created = [bool]($added -and -not $existed) }
}
"""

# Our directives with their marker, prepended to sshd_config so they come before every Match block and win as first
# values; removed byte for byte on Undo. The rest of the file is never rewritten.
CONFIG_PS = _BLOCK + r"""
function Find-Bytes([byte[]]$Hay, [byte[]]$Needle) {
    for ($i = 0; $i -le $Hay.Length - $Needle.Length; $i++) {
        $j = 0
        while ($j -lt $Needle.Length -and $Hay[$i + $j] -eq $Needle[$j]) { $j++ }
        if ($j -eq $Needle.Length) { return $i }
    }
    return -1
}
function Add-ConfigBlock([string]$Path) {
    $old = [IO.File]::ReadAllBytes($Path)
    $skip = 0
    if ($old.Length -ge 3 -and $old[0] -eq 239 -and $old[1] -eq 187 -and $old[2] -eq 191) { $skip = 3 }
    $nl = [string][char]13 + [string][char]10
    $first = @([regex]::Split([Text.Encoding]::UTF8.GetString($old, $skip, $old.Length - $skip), '\r?\n') | Select-Object -First $Block.Count)
    $same = $first.Count -eq $Block.Count
    for ($i = 0; $same -and $i -lt $Block.Count; $i++) { $same = $first[$i] -ceq $Block[$i] }
    if ($same) { return $false }
    $head = [Text.Encoding]::ASCII.GetBytes(($Block -join $nl) + $nl)
    $out = New-Object byte[] ($head.Length + $old.Length - $skip)
    [Array]::Copy($head, 0, $out, 0, $head.Length)
    [Array]::Copy($old, $skip, $out, $head.Length, $old.Length - $skip)
    [IO.File]::WriteAllBytes($Path, $out)
    return $true
}
function Remove-ConfigBlock([string]$Path) {
    $old = [IO.File]::ReadAllBytes($Path)
    foreach ($nl in @(([string][char]13 + [string][char]10), [string][char]10)) {
        $needle = [Text.Encoding]::ASCII.GetBytes(($Block -join $nl) + $nl)
        $at = Find-Bytes $old $needle
        if ($at -ge 0) {
            $out = New-Object byte[] ($old.Length - $needle.Length)
            [Array]::Copy($old, 0, $out, 0, $at)
            [Array]::Copy($old, $at + $needle.Length, $out, $at, $old.Length - $at - $needle.Length)
            [IO.File]::WriteAllBytes($Path, $out)
            return $true
        }
    }
    return $false
}
"""

# The unelevated probe: the sshd service, the OpenSSH firewall rule, the connection profiles, the OpenSSH Users
# members and the computer's name, printed as one base64 line of UTF-8 JSON (the console code page cannot bend it).
# It reads nothing an administrator alone may read and starts no SSH program.
DETECT_PS = "$env:PSModulePath = " + MODULE_PATH + r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$out = [ordered]@{ computer_name = [Environment]::MachineName }
try {
    $s = Get-Service -Name sshd
    $out.service = [ordered]@{ exists = $true; status = [string]$s.Status; start_type = [string]$s.StartType }
} catch {
    if ($_.CategoryInfo.Category -eq 'ObjectNotFound') { $out.service = [ordered]@{ exists = $false } }
    else { $out.service = [ordered]@{ error = [string]$_.Exception.Message } }
}
try {
    $r = Get-NetFirewallRule -Name '""" + RULE_NAME + r"""'
    $f = $r | Get-NetFirewallPortFilter
    $out.rule = [ordered]@{ exists = $true; enabled = ([string]$r.Enabled -eq 'True'); direction = [string]$r.Direction;
        action = [string]$r.Action; protocol = [string]$f.Protocol; local_ports = @($f.LocalPort | ForEach-Object { [string]$_ });
        profiles = @(([string]$r.Profile) -split ',\s*') }
} catch {
    if ($_.CategoryInfo.Category -eq 'ObjectNotFound') { $out.rule = [ordered]@{ exists = $false } }
    else { $out.rule = [ordered]@{ error = [string]$_.Exception.Message } }
}
try {
    $out.profiles = @(Get-NetConnectionProfile | ForEach-Object { [ordered]@{ index = [int]$_.InterfaceIndex;
        alias = [string]$_.InterfaceAlias; name = [string]$_.Name; category = [string]$_.NetworkCategory } })
} catch {
    if ($_.CategoryInfo.Category -eq 'ObjectNotFound') { $out.profiles = @() }
    else { $out.profiles = [ordered]@{ error = [string]$_.Exception.Message } }
}
try { $out.members_585 = @(Get-LocalGroupMember -SID '""" + SID_OPENSSH_USERS + r"""' | ForEach-Object { [string]$_.SID.Value }) }
catch { $out.members_585 = $null }
$json = ConvertTo-Json -InputObject $out -Depth 6 -Compress
[Console]::Out.Write([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($json)))
"""

# Shared by the setup and undo scripts: the params check, the target account and every path, derived here.
_PRELUDE = r"""param([string]$ParamsJson, [string]$ResultPath)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
function Save-Result {
    $bytes = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject $R -Depth 8 -Compress))
    $s = [IO.File]::Open($ResultPath, [IO.FileMode]::Truncate, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $s.Write($bytes, 0, $bytes.Length) } finally { $s.Dispose() }
}
function Get-FileSha([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return '' }
    $h = [Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($Path))
    return ([BitConverter]::ToString($h) -replace '-', '').ToLowerInvariant()
}
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { $lines = @(& $Exe @Arguments 2>&1 | ForEach-Object { [string]$_ }); $code = $LASTEXITCODE }
    finally { $ErrorActionPreference = $old }
    return [ordered]@{ code = $code; output = ($lines -join [string][char]10) }
}
function Get-Rule { Get-NetFirewallRule -Name '""" + RULE_NAME + r"""' -ErrorAction SilentlyContinue }
function Set-Failed([string]$Name, $Problem) { $R.actions[$Name] = 'failed'; $R.errors[$Name] = [string]$Problem.Exception.Message }
$P = ConvertFrom-Json -InputObject $ParamsJson
if ([string]$P.target_sid -cnotmatch '^S-1-(5-21|12-1)(-\d{1,10}){4}$') { throw 'the target account is not a user SID' }
$TargetSid = [Security.Principal.SecurityIdentifier]::new([string]$P.target_sid)
$Account = $TargetSid.Translate([Security.Principal.NTAccount]).Value
$Domain, $Leaf = $Account.Split([char]92, 2)
$LoginName = $Account
if ($Domain -ieq [Environment]::MachineName) { $LoginName = $Leaf }
$System32 = [Environment]::SystemDirectory
$SshDir = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'ssh'
$Sshd = Join-Path $System32 'OpenSSH\sshd.exe'
$Config = Join-Path $SshDir 'sshd_config'
$AdminKeys = Join-Path $SshDir 'administrators_authorized_keys'
$Icacls = Join-Path $System32 'icacls.exe'
"""

SETUP_PS = _PRELUDE + KEYS_PS + CONFIG_PS + r"""
$R = [ordered]@{ version = 1; kind = 'setup'; complete = $false; outcome = 'error'; error = ''; actions = [ordered]@{};
    errors = [ordered]@{}; baseline = [ordered]@{}; key_lines_added = @(); config_lines_added = @();
    sshd_config_sha256_before = ''; sshd_config_sha256_after = ''; sshd_T = ''; admin_keys_sddl = '' }
try {
    if ($P.version -ne 1 -or [string]$P.kind -cne 'setup') { throw 'these params are not a setup request' }
    $Actions = @($P.actions | ForEach-Object { [string]$_ })
    $B = $R.baseline
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    $rule = Get-Rule
    $B.capability_installed_by_us = $false
    $B.own_install = $false
    $B.service_existed = [bool]$svc
    $B.start_type_before = $(if ($svc) { [string]$svc.StartType } else { $null })
    $B.status_before = $(if ($svc) { [string]$svc.Status } else { $null })
    $B.rule_existed = [bool]$rule
    $B.rule_enabled_before = $(if ($rule) { [string]$rule.Enabled -eq 'True' } else { $null })
    $B.rule_profile_before = $(if ($rule) { @(([string]$rule.Profile) -split ',\s*') } else { $null })
    $B.admin_keys_existed = [bool](Test-Path -LiteralPath $AdminKeys -PathType Leaf)
    $B.network_before = @()
    $B.group_added = $false
    $R.sshd_config_sha256_before = Get-FileSha $Config
    if ($Actions -ccontains 'install_capability') {
        if ($svc -and (Test-Path -LiteralPath $Sshd)) { $R.actions.install_capability = 'already' }
        else {
            try {
                Add-WindowsCapability -Online -Name '""" + CAPABILITY + r"""' | Out-Null
                if (-not (Test-Path -LiteralPath $Sshd) -or -not (Get-Service -Name sshd -ErrorAction SilentlyContinue)) { throw 'the OpenSSH Server is still absent after the install' }
                $R.actions.install_capability = 'applied'
                $B.capability_installed_by_us = $true
                $B.own_install = $true
            } catch {
                Set-Failed 'install_capability' $_
                $R.outcome = 'capability_install_failed'
                $R.error = [string]$_.Exception.Message
                $R.complete = $true
                Save-Result
                exit 1
            }
        }
    }
    if ($Actions -ccontains 'service') {
        try {
            $svc = Get-Service -Name sshd
            $changed = $false
            if ([string]$svc.StartType -cne 'Automatic') { Set-Service -Name sshd -StartupType Automatic; $changed = $true }
            if ([string]$svc.Status -cne 'Running') { Start-Service -Name sshd; $changed = $true }
            $R.actions.service = $(if ($changed) { 'applied' } else { 'already' })
        } catch { Set-Failed 'service' $_ }
    }
    if ($Actions -ccontains 'firewall') {
        try {
            $rule = Get-Rule
            if (-not $rule) {
                New-NetFirewallRule -Name '""" + RULE_NAME + r"""' -DisplayName 'OpenSSH SSH Server (sshd)' -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -Profile Domain,Private | Out-Null
                $R.actions.firewall = 'applied'
            } else {
                $f = $rule | Get-NetFirewallPortFilter
                $profiles = @(([string]$rule.Profile) -split ',\s*')
                if ([string]$f.Protocol -cne 'TCP' -or -not (@($f.LocalPort | ForEach-Object { [string]$_ }) -ccontains '22')) { $R.actions.firewall = 'skipped:rule_not_tcp22' }
                elseif ([string]$rule.Enabled -eq 'True' -and [string]$rule.Direction -eq 'Inbound' -and [string]$rule.Action -eq 'Allow' -and ($profiles -ccontains 'Private') -and -not ($profiles -ccontains 'Public') -and -not ($profiles -ccontains 'Any')) { $R.actions.firewall = 'already' }
                else {
                    Set-NetFirewallRule -Name '""" + RULE_NAME + r"""' -Enabled True -Direction Inbound -Action Allow -Profile Domain,Private
                    $R.actions.firewall = 'applied'
                }
            }
        } catch { Set-Failed 'firewall' $_ }
    }
    if ($Actions -ccontains 'network_private') {
        try {
            $changed = $false
            foreach ($i in @($P.interfaces)) {
                $p = Get-NetConnectionProfile -InterfaceIndex ([int]$i) -ErrorAction SilentlyContinue
                if ($p -and [string]$p.NetworkCategory -ceq 'Public') {
                    $B.network_before += [ordered]@{ index = [int]$i; alias = [string]$p.InterfaceAlias; category = 'Public' }
                    Set-NetConnectionProfile -InterfaceIndex ([int]$i) -NetworkCategory Private
                    $changed = $true
                }
            }
            $R.actions.network_private = $(if ($changed) { 'applied' } else { 'already' })
        } catch { Set-Failed 'network_private' $_ }
    }
    if ($Actions -ccontains 'add_585') {
        try {
            Add-LocalGroupMember -SID '""" + SID_OPENSSH_USERS + r"""' -Member $TargetSid.Value
            $B.group_added = $true
            $R.actions.add_585 = 'applied'
        } catch {
            if ([string]$_.FullyQualifiedErrorId -like 'MemberExists*') { $R.actions.add_585 = 'already' } else { Set-Failed 'add_585' $_ }
        }
    }
    if ($Actions -ccontains 'admin_key') {
        try {
            $key = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String([string]$P.key_b64))
            if (-not (Test-Path -LiteralPath $SshDir)) { New-Item -ItemType Directory -Path $SshDir | Out-Null }
            $w = Update-KeysFile $AdminKeys $key @()
            $owner = Invoke-Native $Icacls @($AdminKeys, '/setowner', '*""" + SID_ADMINS + r"""')
            $acl = Invoke-Native $Icacls @($AdminKeys, '/inheritance:r', '/grant:r', '*""" + SID_ADMINS + r""":F', '/grant:r', '*""" + SID_SYSTEM + r""":F')
            if ($owner.code -ne 0 -or $acl.code -ne 0) { throw ('icacls failed: ' + $owner.output + ' ' + $acl.output) }
            $sddl = (Get-Acl -LiteralPath $AdminKeys).GetSecurityDescriptorSddlForm([Security.AccessControl.AccessControlSections]'Owner, Access')
            $R.admin_keys_sddl = $sddl
            $aces = (@([regex]::Matches($sddl, '\(([^)]*)\)') | ForEach-Object { $_.Groups[1].Value }) | Sort-Object) -join '|'
            if (-not $sddl.StartsWith('O:BAD:P') -or $aces -cne 'A;;FA;;;BA|A;;FA;;;SY') { throw ('unexpected access on the administrators key file: ' + $sddl) }
            if ($w.added) { $R.key_lines_added += $w.added; $R.actions.admin_key = 'applied' } else { $R.actions.admin_key = 'already' }
        } catch { Set-Failed 'admin_key' $_ }
    }
    if ($Actions -ccontains 'password_off') {
        try {
            if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { $R.actions.password_off = 'skipped:config_absent' }
            elseif (Add-ConfigBlock $Config) { $R.config_lines_added = $Block; $R.actions.password_off = 'applied' }
            else { $R.actions.password_off = 'already' }
        } catch { Set-Failed 'password_off' $_ }
    }
    $R.sshd_config_sha256_after = Get-FileSha $Config
    try {
        if (Test-Path -LiteralPath $Sshd) {
            $t = Invoke-Native $Sshd @('-T', '-C', ('user=' + $LoginName + ',host=localhost,addr=127.0.0.1'))
            $R.sshd_T = (@($t.output -split '\n' | Where-Object { $_ -match '^(passwordauthentication|kbdinteractiveauthentication|allowgroups|allowusers|denygroups|denyusers|authorizedkeysfile) ' }) -join [string][char]10)
            if ($t.code -ne 0) { $R.errors.verify = ('sshd -T exited ' + $t.code) }
            elseif ($Actions -ccontains 'password_off' -and ($R.sshd_T -notmatch '(?m)^passwordauthentication no' -or $R.sshd_T -notmatch '(?m)^kbdinteractiveauthentication no')) {
                $R.errors.verify = 'password login is still on in the effective configuration'
            }
        }
    } catch { $R.errors.verify = [string]$_.Exception.Message }
    try {
        if ($R.actions.password_off -eq 'applied' -and [string](Get-Service -Name sshd).Status -eq 'Running') { Restart-Service -Name sshd }
    } catch { $R.errors.restart = [string]$_.Exception.Message }
    $R.outcome = $(if ($R.errors.Count) { 'incomplete' } else { 'applied' })
    $R.complete = $true
    Save-Result
    exit 0
} catch {
    $R.error = [string]$_.Exception.Message
    $R.outcome = 'error'
    $R.complete = $true
    Save-Result
    exit 2
}
"""

UNDO_PS = _PRELUDE + KEYS_PS + CONFIG_PS + r"""
$R = [ordered]@{ version = 1; kind = 'undo'; complete = $false; outcome = 'error'; error = ''; actions = [ordered]@{};
    errors = [ordered]@{}; differences = [ordered]@{}; config_changed_since = $false }
try {
    if ($P.version -ne 1 -or [string]$P.kind -cne 'undo') { throw 'these params are not an undo request' }
    $D = $R.differences
    $shas = @($P.key_sha_admin | ForEach-Object { [string]$_ })
    if ($shas.Count -and (Test-Path -LiteralPath $AdminKeys -PathType Leaf)) {
        try {
            $w = Update-KeysFile $AdminKeys '' $shas
            if (-not $P.admin_keys_existed -and @(Read-KeyLines $AdminKeys).Count -eq 0) { Remove-Item -LiteralPath $AdminKeys -Force }
            $R.actions.admin_key = $(if ($w.removed) { 'applied' } else { 'already' })
        } catch { Set-Failed 'admin_key' $_ }
    }
    $configChanged = $false
    if ($P.remove_config_block -and (Test-Path -LiteralPath $Config -PathType Leaf)) {
        try {
            if ((Get-FileSha $Config) -cne [string]$P.sshd_config_sha256_after) { $R.config_changed_since = $true }
            $configChanged = Remove-ConfigBlock $Config
            $R.actions.password_off = $(if ($configChanged) { 'applied' } else { 'already' })
        } catch { Set-Failed 'password_off' $_ }
    }
    if ($P.group_added) {
        try { Remove-LocalGroupMember -SID '""" + SID_OPENSSH_USERS + r"""' -Member $TargetSid.Value; $R.actions.add_585 = 'applied' }
        catch { if ([string]$_.FullyQualifiedErrorId -like 'MemberNotFound*') { $R.actions.add_585 = 'already' } else { Set-Failed 'add_585' $_ } }
    }
    foreach ($n in @($P.network_before)) {
        try {
            $category = [string]$n.category
            if ($category -cne 'Public' -and $category -cne 'Private') { throw 'a network category Undo does not set' }
            $p = Get-NetConnectionProfile -InterfaceIndex ([int]$n.index) -ErrorAction SilentlyContinue
            if (-not $p) { $R.actions['network_' + [int]$n.index] = 'skipped:interface_absent' }
            elseif ([string]$p.NetworkCategory -ceq $category) { $R.actions['network_' + [int]$n.index] = 'already' }
            else { Set-NetConnectionProfile -InterfaceIndex ([int]$n.index) -NetworkCategory $category; $R.actions['network_' + [int]$n.index] = 'applied' }
        } catch { Set-Failed ('network_' + [string]$n.index) $_ }
    }
    if ($P.server_changes) {
        try {
            $rule = Get-Rule
            if (-not $P.rule_existed) {
                if ($rule) { Remove-NetFirewallRule -Name '""" + RULE_NAME + r"""'; $R.actions.firewall = 'applied' } else { $R.actions.firewall = 'already' }
            } elseif ($rule) {
                $restore = @{ Name = '""" + RULE_NAME + r"""'; Enabled = $(if ($P.rule_enabled_before) { 'True' } else { 'False' }) }
                if ($P.rule_profile_before) { $restore.Profile = (@($P.rule_profile_before) -join ',') }
                Set-NetFirewallRule @restore
                $R.actions.firewall = 'applied'
            } else { $R.actions.firewall = 'skipped:rule_absent' }
        } catch { Set-Failed 'firewall' $_ }
    }
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    $wantType = $null
    $wantStatus = $null
    if ($P.server_changes -and $P.capability_installed_by_us) { $wantType = 'Disabled'; $wantStatus = 'Stopped' }
    elseif ($P.server_changes -and $P.service_existed) {
        $wantType = [string]$P.start_type_before
        $wantStatus = $(if ([string]$P.status_before -ceq 'Running') { 'Running' } else { 'Stopped' })
    }
    if ($svc -and $wantStatus) {
        try {
            if ($wantStatus -ceq 'Stopped' -and [string]$svc.Status -cne 'Stopped') { Stop-Service -Name sshd -Force }
            if (@('Automatic', 'Manual', 'Disabled') -ccontains $wantType -and [string]$svc.StartType -cne $wantType) { Set-Service -Name sshd -StartupType $wantType }
            if ($wantStatus -ceq 'Running') {
                if ([string](Get-Service -Name sshd).Status -cne 'Running') { Start-Service -Name sshd }
                elseif ($configChanged) { Restart-Service -Name sshd }
            }
            $R.actions.service = 'applied'
        } catch { Set-Failed 'service' $_ }
    }
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if ($svc -and $wantType -and @('Automatic', 'Manual', 'Disabled') -ccontains $wantType -and [string]$svc.StartType -cne $wantType) { $D.service_start_type = [ordered]@{ expected = $wantType; observed = [string]$svc.StartType } }
    if ($svc -and $wantStatus -and [string]$svc.Status -cne $wantStatus) { $D.service_status = [ordered]@{ expected = $wantStatus; observed = [string]$svc.Status } }
    $rule = $(if ($P.server_changes) { Get-Rule } else { $null })
    if (-not $P.rule_existed -and $rule) { $D.rule = [ordered]@{ expected = 'absent'; observed = 'present' } }
    if ($P.rule_existed -and $rule) {
        $profiles = @(([string]$rule.Profile) -split ',\s*')
        if ($P.rule_profile_before -and (($profiles | Sort-Object) -join ',') -cne ((@($P.rule_profile_before) | Sort-Object) -join ',')) { $D.rule_profile = [ordered]@{ expected = @($P.rule_profile_before); observed = $profiles } }
        if (([string]$rule.Enabled -eq 'True') -ne [bool]$P.rule_enabled_before) { $D.rule_enabled = [ordered]@{ expected = [bool]$P.rule_enabled_before; observed = ([string]$rule.Enabled -eq 'True') } }
    }
    foreach ($n in @($P.network_before)) {
        $p = Get-NetConnectionProfile -InterfaceIndex ([int]$n.index) -ErrorAction SilentlyContinue
        if ($p -and [string]$p.NetworkCategory -cne [string]$n.category) { $D['network_' + [int]$n.index] = [ordered]@{ expected = [string]$n.category; observed = [string]$p.NetworkCategory } }
    }
    if ($P.group_added) {
        $members = @(Get-LocalGroupMember -SID '""" + SID_OPENSSH_USERS + r"""' -ErrorAction SilentlyContinue | ForEach-Object { [string]$_.SID.Value })
        if ($members -ccontains $TargetSid.Value) { $D.group = [ordered]@{ expected = 'not_member'; observed = 'member' } }
    }
    if ($shas.Count) {
        $left = @(Read-KeyLines $AdminKeys | Where-Object { $shas -ccontains (Get-LineSha $_) })
        if ($left.Count) { $D.key_lines = [ordered]@{ expected = 0; observed = $left.Count } }
        if (-not $P.admin_keys_existed -and (Test-Path -LiteralPath $AdminKeys -PathType Leaf) -and @(Read-KeyLines $AdminKeys).Count -eq 0) { $D.admin_keys_file = [ordered]@{ expected = 'absent'; observed = 'present' } }
    }
    if ($P.remove_config_block -and (Test-Path -LiteralPath $Config -PathType Leaf)) {
        $text = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($Config))
        if ($text.Contains($Block[0])) { $D.config_block = [ordered]@{ expected = 'absent'; observed = 'present' } }
    }
    $R.outcome = $(if ($D.Count -eq 0) { 'undone' } else { 'undo_incomplete' })
    $R.complete = $true
    Save-Result
    exit 0
} catch {
    $R.error = [string]$_.Exception.Message
    $R.outcome = 'error'
    $R.complete = $true
    Save-Result
    exit 2
}
"""


def bootstrap(stage_dir: str, script_sha256: str, params_sha256: str) -> str:
    """The encoded command of the elevated PowerShell: reset ``PSModulePath``, read the staged script and params into
    memory, refuse both unless their SHA-256 match (``script_tampered``, exit 3, before any setup command), then run
    the script with the params text and the result path."""
    if not (re.fullmatch(r"[0-9a-fA-F]{64}", script_sha256) and re.fullmatch(r"[0-9a-fA-F]{64}", params_sha256)):
        raise ValueError("the staged files are named by their SHA-256")
    script_path, params_path, result_path = (ps_quote(ntpath.join(stage_dir, name))
                                             for name in ("script.ps1", "params.json", "result.json"))
    return "\n".join((
        "$env:PSModulePath = " + MODULE_PATH,
        "$ErrorActionPreference = 'Stop'",
        "$ProgressPreference = 'SilentlyContinue'",
        f"$scriptBytes = [IO.File]::ReadAllBytes({script_path})",
        f"$paramsBytes = [IO.File]::ReadAllBytes({params_path})",
        "$sha = [Security.Cryptography.SHA256]::Create()",
        "$scriptHash = [BitConverter]::ToString($sha.ComputeHash($scriptBytes)).Replace('-', '')",
        "$paramsHash = [BitConverter]::ToString($sha.ComputeHash($paramsBytes)).Replace('-', '')",
        f"if ($scriptHash -ne '{script_sha256.lower()}' -or $paramsHash -ne '{params_sha256.lower()}') {{",
        "    $t = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject ([ordered]@{ version = 1; "
        "outcome = 'script_tampered'; complete = $true }) -Compress))",
        f"    $s = [IO.File]::Open({result_path}, [IO.FileMode]::Truncate, [IO.FileAccess]::Write, [IO.FileShare]::None)",
        "    try { $s.Write($t, 0, $t.Length) } finally { $s.Dispose() }",
        "    exit 3",
        "}",
        "$text = [Text.Encoding]::UTF8.GetString($scriptBytes, 3, $scriptBytes.Length - 3)",
        "$paramsText = [Text.Encoding]::UTF8.GetString($paramsBytes)",
        f"& ([ScriptBlock]::Create($text)) -ParamsJson $paramsText -ResultPath {result_path}",
        "exit $LASTEXITCODE",
    ))


def _comment(text: str) -> str:
    return "# " + text


def _key_lines(plan: dict, target: str) -> list[str]:
    key_b64 = plan["key_b64"]
    return [f"$k = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String({ps_quote(key_b64)}))",
            f"$f = {target}",
            "$null = Update-KeysFile $f $k @()"]


def _checked(path: str, args: str, what: str) -> str:
    """One native call in the Copy block (fixed arguments); a non-zero exit code stops the block, where ``exit``
    would close the administrator window."""
    return f"& {ps_quote(path)} {args}; if ($LASTEXITCODE) {{ throw ('{what} exited with code ' + $LASTEXITCODE) }}"


def _icacls(paths: dict, *args: str) -> str:
    return _checked(paths["icacls"], " ".join(args), "icacls")


def _rule_lines() -> list[str]:
    return [f"$rule = Get-NetFirewallRule -Name {ps_quote(RULE_NAME)} -ErrorAction SilentlyContinue",
            f"if ($rule) {{ Set-NetFirewallRule -Name {ps_quote(RULE_NAME)} -Enabled True -Direction Inbound "
            "-Action Allow -Profile Domain,Private }",
            f"else {{ New-NetFirewallRule -Name {ps_quote(RULE_NAME)} -DisplayName 'OpenSSH SSH Server (sshd)' "
            "-Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -Profile Domain,Private "
            "| Out-Null }"]


_SERVICE_LINES = ["Set-Service -Name sshd -StartupType Automatic", "Start-Service -Name sshd"]


def copy_commands(plan: dict) -> str:
    """The Copy commands block for an administrator PowerShell window: the elevated steps of ``plan`` (and the
    standard account's own key file) in the setup script's order, each safe to run again. The steps run as one script
    block, so a failed step stops the rest and leaves the window open; it holds no blank line, which would end a
    pasted block early."""
    paths, sid = plan["paths"], plan["target_sid"]
    actions = list(plan["actions"])
    head = [_comment("Ouroboros: let your other computers connect to this one over SSH."),
            _comment("Open PowerShell with Run as administrator, paste this block and press Enter."),
            _comment("Each step checks what is already in place and can run again; a failed step stops the rest."),
            "& {", "$ErrorActionPreference = 'Stop'"]
    lines: list[str] = []
    keyed = "admin_key" in actions or plan.get("user_key")
    if keyed:
        lines += [_comment("The key file writer Ouroboros uses: one key per line, ASCII, never UTF-16."),
                  *KEYS_PS.strip().splitlines()]
    if "password_off" in actions:
        lines += CONFIG_PS.strip().splitlines()
    if "install_capability" in actions:
        lines += [_comment("Install the OpenSSH Server that comes with Windows."),
                  f"if (-not (Test-Path -LiteralPath {ps_quote(paths['sshd'])})) "
                  f"{{ Add-WindowsCapability -Online -Name {ps_quote(CAPABILITY)} | Out-Null }}"]
    if "service" in actions:
        lines += [_comment("Start the SSH server now and whenever Windows starts."), *_SERVICE_LINES]
    if "firewall" in actions:
        lines += [_comment("Open TCP port 22 on home and work networks only, never on public ones."), *_rule_lines()]
    if "network_private" in actions:
        for index in plan["interfaces"]:
            lines += [_comment(f"Mark the network on interface {int(index)} as a home or work (Private) network."),
                      f"Set-NetConnectionProfile -InterfaceIndex {int(index)} -NetworkCategory Private"]
    if "add_585" in actions:
        lines += [_comment("Let this account sign in over SSH: add it to the OpenSSH Users group, by SID."),
                  f"try {{ Add-LocalGroupMember -SID {ps_quote(SID_OPENSSH_USERS)} -Member {ps_quote(sid)} }} "
                  "catch { if ([string]$_.FullyQualifiedErrorId -notlike 'MemberExists*') { throw } }"]
    if "admin_key" in actions:
        lines += [_comment("Authorize the other computer's key for this administrator account."),
                  *_key_lines(plan, ps_quote(paths["admin_keys"])),
                  _icacls(paths, "$f", "/setowner", f"*{SID_ADMINS}"),
                  _icacls(paths, "$f", "/inheritance:r", "/grant:r", f"*{SID_ADMINS}:F", "/grant:r", f"*{SID_SYSTEM}:F")]
    if plan.get("user_key"):
        if not re.fullmatch(r"S-1-(5-21|12-1)(-\d{1,10}){4}", sid):
            raise ValueError("the target account is not a user SID")
        profile = ps_quote("HKLM:\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\ProfileList\\" + sid)
        lines += [_comment("Authorize the other computer's key for this account, in its own profile."),
                  f"$userDir = (Get-ItemProperty -LiteralPath {profile}).ProfileImagePath",
                  "$sshDir = Join-Path $userDir '.ssh'",
                  "if (-not (Test-Path -LiteralPath $sshDir)) { New-Item -ItemType Directory -Path $sshDir | Out-Null }",
                  *_key_lines(plan, "Join-Path $sshDir 'authorized_keys'"),
                  _icacls(paths, "$f", "/setowner", f"*{sid}"),
                  _icacls(paths, "$f", "/inheritance:r", "/grant:r", f"*{sid}:F", "/grant:r", f"*{SID_SYSTEM}:F",
                          "/grant:r", f"*{SID_ADMINS}:F")]
    if "password_off" in actions:
        lines += [_comment("Turn off password login on the SSH server Ouroboros installed."),
                  f"if (Add-ConfigBlock {ps_quote(paths['sshd_config'])}) {{ Restart-Service -Name sshd }}",
                  _checked(paths["sshd"], "-t", "sshd -t")]
    manual = [item for item in plan.get("manual", ()) if item in ("service_running_auto", "firewall_rule")]
    if manual:
        lines += [_comment("This SSH server was set up outside Ouroboros, which leaves it as it is."),
                  _comment("To change it yourself, run these lines without the leading # in this window:")]
        if "service_running_auto" in manual:
            lines += [_comment(line) for line in _SERVICE_LINES]
        if "firewall_rule" in manual:
            lines += [_comment(line) for line in _rule_lines()]
    if plan.get("ownership") in ("adoptable", "ours") and not plan.get("own_install"):
        lines += [_comment("Password login on this SSH server stays as it was. To turn it off, add these lines"),
                  _comment(f"at the top of {paths['sshd_config']} and restart the sshd service:"),
                  *(_comment("  " + line) for line in PASSWORD_LINES)]
    tail = ["}", _comment("Then open Ouroboros, Settings, Host computer: the card reads this computer again.")]
    return "\n".join(head + lines + tail) + "\n"
