"""Windows hosting: the elevated setup and undo PowerShell, its bootstrap, the D7 quoting helpers and Copy commands.

The setup and undo scripts are fixed text. What varies (the actions, the target account's SID, a base64 key, the
networks by profile identity, the validated undo record) travels in ``params.json``; every path is derived inside the
script from the system's own folders and that SID, so no path, command or directive comes from the params. The
bootstrap is the only text built per launch: it resets ``PSModulePath``, keeps both staged files open while it reads
them, refuses links, creates the result file itself (owned by Administrators, readable by the account), compares the
SHA-256 of both files to the values the medium-integrity process computed, and runs the script only when both match.
Copy commands perform the same steps: system paths in a block for an administrator PowerShell window, the account's
own key file in a block for its own normal window, with no double quote, SIDs instead of localized group names, and
keys written as ASCII by ``Set-Content``.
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
SETUP_PARAM_KEYS = frozenset({"version", "kind", "operation", "actions", "target_sid", "is_admin_target", "key_b64",
                              "networks", "own_install", "expect"})
UNDO_PARAM_KEYS = frozenset({"version", "kind", "operation", "target_sid", "installed", "service_before", "rule_created",
                             "rule_before", "networks", "group_added", "key_sha_admin", "admin_keys_existed",
                             "remove_config_block", "sshd_config_sha256_after"})
MODULE_PATH = ("[Environment]::SystemDirectory + '\\WindowsPowerShell\\v1.0\\Modules;' + "
               "[Environment]::GetFolderPath('ProgramFiles') + '\\WindowsPowerShell\\Modules'")
NETWORK_ID = re.compile(r"[A-Za-z0-9{}-]{1,64}")  # a connection profile's InstanceID, as the probe reports it
USER_SID = re.compile(r"S-1-(5-21|12-1)(-\d{1,10}){4}")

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
    $t = $Line.Trim([char[]]@(32, 9, 13))
    if ($t -eq '' -or $t.StartsWith('#')) { return '' }
    $type = '^(ssh-|ecdsa-|sk-)[A-Za-z0-9@._+-]+$'
    if (@($t -split '\s+', 2)[0] -cnotmatch $type) {
        $q = $false
        $i = 0
        while ($i -lt $t.Length -and ($q -or ($t[$i] -ne [char]32 -and $t[$i] -ne [char]9))) {
            if ($q -and $t[$i] -eq [char]92 -and $i + 1 -lt $t.Length) { $i += 2; continue }
            if ($t[$i] -eq [char]34) { $q = -not $q }
            $i++
        }
        if ($q) { return '' }
        $t = $t.Substring($i).TrimStart([char[]]@(32, 9))
    }
    $p = @($t -split '\s+', 3)
    if ($p.Count -lt 2 -or $p[0] -cnotmatch $type -or $p[1] -cnotmatch '^[A-Za-z0-9+/]+={0,3}$') { return '' }
    return $p[0] + ' ' + $p[1]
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
        if (-not $id -or @($keep | Where-Object { (Get-KeyId $_) -ceq $id }).Count -eq 0) { $keep += $Add; $added = Get-LineSha $Add }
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

# Our directives with their marker, put at the top of sshd_config (after a UTF-8 byte order mark, which stays) so they
# come before every Match block and win as first values; removed byte for byte on Undo. The rest is never rewritten.
CONFIG_PS = _BLOCK + r"""
function Find-Bytes([byte[]]$Hay, [byte[]]$Needle, [int]$From) {
    for ($i = $From; $i -le $Hay.Length - $Needle.Length; $i++) {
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
    $out = New-Object byte[] ($old.Length + $head.Length)
    [Array]::Copy($old, 0, $out, 0, $skip)
    [Array]::Copy($head, 0, $out, $skip, $head.Length)
    [Array]::Copy($old, $skip, $out, $skip + $head.Length, $old.Length - $skip)
    [IO.File]::WriteAllBytes($Path, $out)
    return $true
}
function Remove-ConfigBlock([string]$Path) {
    $old = [IO.File]::ReadAllBytes($Path)
    $skip = 0
    if ($old.Length -ge 3 -and $old[0] -eq 239 -and $old[1] -eq 187 -and $old[2] -eq 191) { $skip = 3 }
    foreach ($nl in @(([string][char]13 + [string][char]10), [string][char]10)) {
        $needle = [Text.Encoding]::ASCII.GetBytes(($Block -join $nl) + $nl)
        $at = Find-Bytes $old $needle $skip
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

# The one firewall implementation, for Setup and Copy commands. A rule named OpenSSH-Server-In-TCP is changed only when
# it is an inbound allow rule for TCP port 22 exactly, and then only its Enabled and Profile fields, whose earlier
# values ``Get-RuleBefore`` returns (the profiles as a list, also when there is one). Readiness applies the same test.
RULE_PS = r"""
function Get-SshRule { Get-NetFirewallRule -Name '""" + RULE_NAME + r"""' -ErrorAction SilentlyContinue }
function Get-RuleBefore($Rule) {
    $before = [ordered]@{ enabled = ([string]$Rule.Enabled -eq 'True'); profile = @(([string]$Rule.Profile) -split ',\s*') }
    return $before
}
function Test-SshRule($Rule) {
    $f = $Rule | Get-NetFirewallPortFilter
    $ports = @($f.LocalPort | ForEach-Object { [string]$_ })
    return ([string]$Rule.Direction -ceq 'Inbound' -and [string]$Rule.Action -ceq 'Allow' -and [string]$f.Protocol -ceq 'TCP' -and $ports.Count -eq 1 -and $ports[0] -ceq '22')
}
function Set-SshRule {
    $rule = Get-SshRule
    if (-not $rule) {
        New-NetFirewallRule -Name '""" + RULE_NAME + r"""' -DisplayName 'OpenSSH SSH Server (sshd)' -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 -Profile Domain,Private | Out-Null
        return [ordered]@{ result = 'applied'; created = $true; before = $null }
    }
    if (-not (Test-SshRule $rule)) { return [ordered]@{ result = 'skipped:rule_not_tcp22'; created = $false; before = $null } }
    $profiles = @(([string]$rule.Profile) -split ',\s*')
    if ([string]$rule.Enabled -eq 'True' -and ($profiles -ccontains 'Private') -and -not ($profiles -ccontains 'Public') -and -not ($profiles -ccontains 'Any')) {
        return [ordered]@{ result = 'already'; created = $false; before = $null }
    }
    $before = Get-RuleBefore $rule
    Set-NetFirewallRule -Name '""" + RULE_NAME + r"""' -Enabled True -Profile Domain,Private
    return [ordered]@{ result = 'applied'; created = $false; before = $before }
}
function Close-SshRule {
    $rule = Get-SshRule
    if (-not $rule -or [string]$rule.Enabled -ne 'True' -or -not (Test-SshRule $rule)) { return $null }
    $before = Get-RuleBefore $rule
    Set-NetFirewallRule -Name '""" + RULE_NAME + r"""' -Enabled False
    return $before
}
"""

# The one network profile implementation, for Setup and Undo. One Windows network profile can appear on several
# connections (one row per interface, same InstanceID): Setup changes and re-reads every row of a ticked profile,
# and Undo puts back and checks every row.
NETWORK_PS = r"""
function Get-NetworkRows([string]$Id, $Name = $null) {
    @(Get-NetConnectionProfile -ErrorAction SilentlyContinue | Where-Object {
        [string]$_.InstanceID -ceq $Id -and ($null -eq $Name -or [string]$_.Name -ceq [string]$Name)
    })
}
function Set-NetworkPrivate($Want, $Record) {
    $id, $name = [string]$Want.id, [string]$Want.name
    $rows = @(Get-NetworkRows $id $name)
    if ($rows.Count -eq 0) { return 'skipped:network_changed' }
    $changed = $false
    foreach ($row in $rows) {
        if ([string]$row.NetworkCategory -ceq 'Public') {
            if (-not $changed -and @($Record.network_before | Where-Object { [string]$_.id -ceq $id }).Count -eq 0) {
                $Record.network_before = @($Record.network_before) + @([ordered]@{ id = $id; name = $name; category = 'Public' })
            }
            Set-NetConnectionProfile -InputObject $row -NetworkCategory Private
            $changed = $true
        }
    }
    $after = @(Get-NetworkRows $id $name)
    if ($after.Count -eq 0) { return 'skipped:network_changed' }
    if (@($after | Where-Object { [string]$_.NetworkCategory -ceq 'Public' }).Count -gt 0) {
        throw ('network ' + $id + ' is still Public on one or more connections')
    }
    return $(if ($changed) { 'applied' } else { 'already' })
}
function Set-NetworkPublic([string]$Id) {
    $rows = @(Get-NetworkRows $Id)
    if ($rows.Count -eq 0) { return 'skipped:network_absent' }
    $changed = $false
    foreach ($row in $rows) {
        if ([string]$row.NetworkCategory -cne 'Public') {
            Set-NetConnectionProfile -InputObject $row -NetworkCategory Public
            $changed = $true
        }
    }
    return $(if ($changed) { 'applied' } else { 'already' })
}
function Get-NetworkDifference([string]$Id, [string]$Expected) {
    $bad = @(Get-NetworkRows $Id | Where-Object { [string]$_.NetworkCategory -cne $Expected })
    if ($bad.Count -gt 0) { return [ordered]@{ expected = $Expected; observed = [string]$bad[0].NetworkCategory } }
    return $null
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
        alias = [string]$_.InterfaceAlias; name = [string]$_.Name; category = [string]$_.NetworkCategory;
        instance_id = [string]$_.InstanceID } })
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
# ``$Result`` is the file the bootstrap created and holds open: the answer is written through that one handle.
_PRELUDE = r"""param([string]$ParamsJson, [string]$ParamsSha, [IO.FileStream]$Result)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
function Save-Result {
    $R.params_sha256 = $ParamsSha
    $bytes = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject $R -Depth 8 -Compress))
    $Result.SetLength(0)
    $Result.Position = 0
    $Result.Write($bytes, 0, $bytes.Length)
    $Result.Flush()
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
$R = [ordered]@{ version = 2; kind = 'setup'; complete = $false; outcome = 'error'; error = ''; actions = [ordered]@{};
    errors = [ordered]@{}; changes = [ordered]@{ installed = $false; service_before = $null; rule_created = $false;
    rule_before = $null; network_before = @(); group_added = $false; admin_keys_existed = $null };
    key_lines_added = @(); config_lines_added = @(); sshd_config_sha256_before = ''; sshd_config_sha256_after = '';
    sshd_T = ''; admin_keys_sddl = '' }
try {
    if ($P.version -ne 2 -or [string]$P.kind -cne 'setup') { throw 'these params are not a setup request' }
    $Actions = @($P.actions | ForEach-Object { [string]$_ })
    $B = $R.changes
    # The service and sshd_config the plan was made from, read again here: when they differ, nothing changes.
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    $R.sshd_config_sha256_before = Get-FileSha $Config
    $expect = $P.expect
    if (($null -ne $expect.service_exists -and [bool]$expect.service_exists -ne [bool]$svc) -or ($null -ne $expect.config_sha256 -and [string]$expect.config_sha256 -cne $R.sshd_config_sha256_before)) {
        $R.outcome = 'changed_since_check'
        $R.complete = $true
        Save-Result
        exit 0
    }
""" + RULE_PS.lstrip("\n") + NETWORK_PS.lstrip("\n") + r"""    $hadRule = [bool](Get-SshRule)
    $B.admin_keys_existed = [bool](Test-Path -LiteralPath $AdminKeys -PathType Leaf)
    $PreEdit = $null
    if ($Actions -ccontains 'install_capability') {
        if ($svc -and (Test-Path -LiteralPath $Sshd)) { $R.actions.install_capability = 'already' }
        else {
            try {
                Add-WindowsCapability -Online -Name '""" + CAPABILITY + r"""' | Out-Null
                if (-not (Test-Path -LiteralPath $Sshd) -or -not (Get-Service -Name sshd -ErrorAction SilentlyContinue)) { throw 'the OpenSSH Server is still absent after the install' }
                $R.actions.install_capability = 'applied'
                $B.installed = $true
                if (-not $hadRule -and (Get-SshRule)) { $B.rule_created = $true }
            } catch {
                Set-Failed 'install_capability' $_
                $R.outcome = 'capability_install_failed'
                $R.error = [string]$_.Exception.Message
                $R.complete = $true
                Save-Result
                exit 1
            }
            # A new server writes its sshd_config and host keys on its first start: it starts once with its rule
            # closed, so it listens on no network before the steps below; the firewall step opens the rule.
            if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) {
                try {
                    $closed = Close-SshRule
                    if ($closed -and -not $B.rule_created -and -not $B.rule_before) { $B.rule_before = $closed }
                    Start-Service -Name sshd
                    Stop-Service -Name sshd -Force
                    if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { throw 'the new server did not write its sshd_config' }
                } catch { $R.errors.first_start = [string]$_.Exception.Message }
            }
        }
    }
    if ($Actions -ccontains 'password_off') {
        try {
            if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { $R.actions.password_off = 'skipped:config_absent' }
            else {
                $PreEdit = [IO.File]::ReadAllBytes($Config)
                if (Add-ConfigBlock $Config) { $R.config_lines_added = $Block; $R.actions.password_off = 'applied' }
                else { $R.actions.password_off = 'already' }
            }
        } catch { Set-Failed 'password_off' $_ }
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
    if ($Actions -ccontains 'add_585') {
        try {
            Add-LocalGroupMember -SID '""" + SID_OPENSSH_USERS + r"""' -Member $TargetSid.Value
            $B.group_added = $true
            $R.actions.add_585 = 'applied'
        } catch {
            if ([string]$_.FullyQualifiedErrorId -like 'MemberExists*') { $R.actions.add_585 = 'already' } else { Set-Failed 'add_585' $_ }
        }
    }
    if ($Actions -ccontains 'network_private') {
        try {
            $state = 'already'
            foreach ($want in $P.networks) {
                $one = Set-NetworkPrivate $want $B
                if ($one -ceq 'applied') { $state = 'applied' }
                elseif ($one -like 'skipped*' -and $state -cne 'applied') { $state = $one }
            }
            $R.actions.network_private = $state
        } catch { Set-Failed 'network_private' $_ }
    }
    if ($Actions -ccontains 'firewall') {
        try {
            $fw = Set-SshRule
            $R.actions.firewall = $fw.result
            if ($fw.created) { $B.rule_created = $true }
            elseif ($fw.before -and -not $B.rule_created -and -not $B.rule_before) { $B.rule_before = $fw.before }
        } catch { Set-Failed 'firewall' $_ }
    }
    # The effective configuration for this account. It must show password login off when the block is in effect;
    # otherwise it is only recorded (a server that never started has no host keys for sshd -T yet).
    $R.sshd_config_sha256_after = Get-FileSha $Config
    try {
        if (Test-Path -LiteralPath $Sshd) {
            $t = Invoke-Native $Sshd @('-T', '-C', ('user=' + $LoginName + ',host=localhost,addr=127.0.0.1'))
            $R.sshd_T = (@($t.output -split '\n' | Where-Object { $_ -match '^(passwordauthentication|kbdinteractiveauthentication|challengeresponseauthentication|allowgroups|allowusers|denygroups|denyusers|authorizedkeysfile) ' }) -join [string][char]10)
            if (@('applied', 'already') -ccontains [string]$R.actions.password_off) {
                if ($t.code -ne 0) { $R.errors.verify = ('sshd -T exited ' + $t.code) }
                elseif ($R.sshd_T -notmatch '(?m)^passwordauthentication no' -or $R.sshd_T -notmatch '(?m)^kbdinteractiveauthentication no' -or $R.sshd_T -match '(?m)^challengeresponseauthentication yes') {
                    $R.errors.verify = 'password login is still on in the effective configuration'
                }
            }
        }
    } catch { $R.errors.verify = [string]$_.Exception.Message }
    if ($R.errors.verify -and $R.actions.password_off -ceq 'applied') {
        try {
            [IO.File]::WriteAllBytes($Config, $PreEdit)
            $R.actions.password_off = 'failed'
            $R.config_lines_added = @()
            $R.sshd_config_sha256_after = Get-FileSha $Config
        } catch { $R.errors.restore = [string]$_.Exception.Message }
    }
    # The server starts, or restarts after our edit, only now: a failure above leaves a stopped server stopped.
    $restart = $R.actions.password_off -ceq 'applied' -and -not $R.errors.verify
    if ($Actions -ccontains 'service' -and -not $R.errors.Count) {
        try {
            $svc = Get-Service -Name sshd
            $type, $status = [string]$svc.StartType, [string]$svc.Status
            if ($type -cne 'Automatic' -or $status -cne 'Running' -or $restart) {
                if (-not $B.installed -and -not $B.service_before) { $B.service_before = [ordered]@{ start_type = $type; status = $status } }
                if ($type -cne 'Automatic') { Set-Service -Name sshd -StartupType Automatic }
                if ($status -cne 'Running') { Start-Service -Name sshd } elseif ($restart) { Restart-Service -Name sshd }
                $R.actions.service = 'applied'
            } else { $R.actions.service = 'already' }
        } catch { Set-Failed 'service' $_ }
    } else {
        if ($Actions -ccontains 'service') { $R.actions.service = 'skipped:earlier_failure' }
        try { if ($restart -and [string](Get-Service -Name sshd).Status -ceq 'Running') { Restart-Service -Name sshd } }
        catch { $R.errors.restart = [string]$_.Exception.Message }
    }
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

# Undo changes back exactly what the params (the validated record of earlier runs) name, then reads each of those
# properties again; ``undone`` only when none differs and no step failed.
UNDO_PS = _PRELUDE + KEYS_PS + CONFIG_PS + RULE_PS + NETWORK_PS + r"""
$R = [ordered]@{ version = 2; kind = 'undo'; complete = $false; outcome = 'error'; error = ''; actions = [ordered]@{};
    errors = [ordered]@{}; differences = [ordered]@{}; config_changed_since = $false }
try {
    if ($P.version -ne 2 -or [string]$P.kind -cne 'undo') { throw 'these params are not an undo request' }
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
    foreach ($n in $P.networks) {
        $name = 'network_' + [string]$n.id
        try {
            if ([string]$n.category -cne 'Public') { throw 'a network category Undo does not set' }
            $R.actions[$name] = Set-NetworkPublic ([string]$n.id)
        } catch { Set-Failed $name $_ }
    }
    if ($P.rule_created -or $P.rule_before) {
        try {
            $rule = Get-SshRule
            if ($P.rule_created) {
                if ($rule) { Remove-NetFirewallRule -Name '""" + RULE_NAME + r"""'; $R.actions.firewall = 'applied' } else { $R.actions.firewall = 'already' }
            } elseif ($rule) {
                $enabled = $(if ($P.rule_before.enabled) { 'True' } else { 'False' })
                Set-NetFirewallRule -Name '""" + RULE_NAME + r"""' -Enabled $enabled -Profile (@($P.rule_before.profile) -join ',')
                $R.actions.firewall = 'applied'
            } else { $R.actions.firewall = 'skipped:rule_absent' }
        } catch { Set-Failed 'firewall' $_ }
    }
    $wantType, $wantStatus = $null, $null
    if ($P.installed) { $wantType, $wantStatus = 'Disabled', 'Stopped' }
    elseif ($P.service_before) {
        $wantType = [string]$P.service_before.start_type
        $wantStatus = $(if ([string]$P.service_before.status -ceq 'Running') { 'Running' } else { 'Stopped' })
    }
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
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
    } elseif ($svc -and $configChanged -and [string]$svc.Status -ceq 'Running') {
        try { Restart-Service -Name sshd; $R.actions.service = 'applied' } catch { Set-Failed 'service' $_ }
    }
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if ($svc -and @('Automatic', 'Manual', 'Disabled') -ccontains $wantType -and [string]$svc.StartType -cne $wantType) { $D.service_start_type = [ordered]@{ expected = $wantType; observed = [string]$svc.StartType } }
    if ($svc -and $wantStatus -and [string]$svc.Status -cne $wantStatus) { $D.service_status = [ordered]@{ expected = $wantStatus; observed = [string]$svc.Status } }
    if ($P.rule_created -or $P.rule_before) {
        $rule = Get-SshRule
        if ($P.rule_created -and $rule) { $D.rule = [ordered]@{ expected = 'absent'; observed = 'present' } }
        if (-not $P.rule_created -and $rule) {
            $profiles = @(([string]$rule.Profile) -split ',\s*')
            if ((($profiles | Sort-Object) -join ',') -cne ((@($P.rule_before.profile) | Sort-Object) -join ',')) { $D.rule_profile = [ordered]@{ expected = @($P.rule_before.profile); observed = $profiles } }
            if (([string]$rule.Enabled -eq 'True') -ne [bool]$P.rule_before.enabled) { $D.rule_enabled = [ordered]@{ expected = [bool]$P.rule_before.enabled; observed = ([string]$rule.Enabled -eq 'True') } }
        }
    }
    foreach ($n in $P.networks) {
        $diff = Get-NetworkDifference ([string]$n.id) ([string]$n.category)
        if ($diff) { $D['network_' + [string]$n.id] = $diff }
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
    $R.outcome = $(if ($D.Count -eq 0 -and $R.errors.Count -eq 0) { 'undone' } else { 'undo_incomplete' })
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


def bootstrap(stage_dir: str, script_sha256: str, params_sha256: str, user_sid: str) -> str:
    """The encoded command of the elevated PowerShell. It resets ``PSModulePath``, opens ``script.ps1`` and
    ``params.json`` and keeps them open (no writer, no rename of them or their folders while it runs), refuses a link
    in either file or any folder above them, creates ``result.json`` itself (``CreateNew``: owned by Administrators,
    full control for SYSTEM and Administrators, read for ``user_sid``), and runs the script with the params text and
    that one handle only when both files match their SHA-256. A mismatch answers ``script_tampered`` through the same
    handle; any other failure before the script ends with exit code 3."""
    if not (re.fullmatch(r"[0-9a-fA-F]{64}", script_sha256) and re.fullmatch(r"[0-9a-fA-F]{64}", params_sha256)):
        raise ValueError("the staged files are named by their SHA-256")
    if not (isinstance(user_sid, str) and USER_SID.fullmatch(user_sid)):
        raise ValueError("the result file is readable by one user account, named by its SID")
    script_path, params_path, result_path = (ps_quote(ntpath.join(stage_dir, name))
                                             for name in ("script.ps1", "params.json", "result.json"))
    expected = params_sha256.lower()
    return "\n".join((
        "$env:PSModulePath = " + MODULE_PATH,
        "$ErrorActionPreference = 'Stop'",
        "$ProgressPreference = 'SilentlyContinue'",
        "try {",
        f"    $scriptFile = [IO.FileStream]::new({script_path}, [IO.FileMode]::Open, [IO.FileAccess]::Read, "
        "[IO.FileShare]::Read)",
        f"    $paramsFile = [IO.FileStream]::new({params_path}, [IO.FileMode]::Open, [IO.FileAccess]::Read, "
        "[IO.FileShare]::Read)",
        f"    foreach ($f in @({script_path}, {params_path})) "
        "{ if ([IO.File]::GetAttributes($f) -band [IO.FileAttributes]::ReparsePoint) { exit 3 } }",
        f"    $d = [IO.DirectoryInfo]::new({ps_quote(stage_dir)})",
        "    while ($d) { if ($d.Attributes -band [IO.FileAttributes]::ReparsePoint) { exit 3 }; $d = $d.Parent }",
        "    $sec = [Security.AccessControl.FileSecurity]::new()",
        f"    $sec.SetSecurityDescriptorSddlForm('O:BAD:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FR;;;{user_sid})')",
        f"    $Result = [IO.FileStream]::new({result_path}, [IO.FileMode]::CreateNew, "
        "[Security.AccessControl.FileSystemRights]::Write, [IO.FileShare]::None, 4096, [IO.FileOptions]::None, $sec)",
        "    $buffer = [IO.MemoryStream]::new()",
        "    $scriptFile.CopyTo($buffer)",
        "    $scriptBytes = $buffer.ToArray()",
        "    $buffer = [IO.MemoryStream]::new()",
        "    $paramsFile.CopyTo($buffer)",
        "    $paramsBytes = $buffer.ToArray()",
        "    $sha = [Security.Cryptography.SHA256]::Create()",
        "    $scriptHash = [BitConverter]::ToString($sha.ComputeHash($scriptBytes)).Replace('-', '')",
        "    $paramsHash = [BitConverter]::ToString($sha.ComputeHash($paramsBytes)).Replace('-', '')",
        f"    if ($scriptHash -ne '{script_sha256.lower()}' -or $paramsHash -ne '{expected}') {{",
        "        $t = [Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject ([ordered]@{ version = 1; "
        f"outcome = 'script_tampered'; complete = $true; params_sha256 = '{expected}' }}) -Compress))",
        "        $Result.Write($t, 0, $t.Length)",
        "        $Result.Flush()",
        "        exit 3",
        "    }",
        "    $text = [Text.Encoding]::UTF8.GetString($scriptBytes, 3, $scriptBytes.Length - 3)",
        "    $paramsText = [Text.Encoding]::UTF8.GetString($paramsBytes)",
        f"    & ([ScriptBlock]::Create($text)) -ParamsJson $paramsText -ParamsSha '{expected}' -Result $Result",
        "    exit $LASTEXITCODE",
        "} catch { exit 3 }",
    ))


def _comment(text: str) -> str:
    return "# " + text


def _key_lines(plan: dict, target: str) -> list[str]:
    return [f"$k = [Text.Encoding]::ASCII.GetString([Convert]::FromBase64String({ps_quote(plan['key_b64'])}))",
            f"$f = {target}",
            "$null = Update-KeysFile $f $k @()"]


def _checked(path: str, args: str, what: str) -> str:
    """One native call in the Copy block (fixed arguments); a non-zero exit code stops the block, where ``exit``
    would close the administrator window."""
    return f"& {ps_quote(path)} {args}; if ($LASTEXITCODE) {{ throw ('{what} exited with code ' + $LASTEXITCODE) }}"


def _icacls(paths: dict, *args: str) -> str:
    return _checked(paths["icacls"], " ".join(args), "icacls")


_SERVICE_LINES = ["Set-Service -Name sshd -StartupType Automatic", "Start-Service -Name sshd"]
_WRITER = "# The key file writer Ouroboros uses: one key per line, ASCII, never UTF-16."


def _admin_lines(plan: dict) -> list[str]:
    """The elevated steps of ``plan`` in the setup script's order, on system paths only."""
    paths, sid, actions = plan["paths"], plan["target_sid"], list(plan["actions"])
    lines: list[str] = []
    if "admin_key" in actions:
        lines += [_WRITER, *KEYS_PS.strip().splitlines()]
    if "password_off" in actions:
        lines += CONFIG_PS.strip().splitlines()
    if "firewall" in actions or "install_capability" in actions:
        lines += RULE_PS.strip().splitlines()
    if "install_capability" in actions:
        lines += [_comment("Install the OpenSSH Server that comes with Windows. On its first start it writes its"),
                  _comment("configuration and host keys; it starts once with its firewall rule closed."),
                  f"if (-not (Test-Path -LiteralPath {ps_quote(paths['sshd'])})) "
                  f"{{ Add-WindowsCapability -Online -Name {ps_quote(CAPABILITY)} | Out-Null }}",
                  f"if (-not (Test-Path -LiteralPath {ps_quote(paths['sshd_config'])})) {{ $null = Close-SshRule; "
                  "Start-Service -Name sshd; Stop-Service -Name sshd -Force }"]
    if "password_off" in actions:
        lines += [_comment("Turn off password login on the SSH server Ouroboros installed."),
                  f"$edited = Add-ConfigBlock {ps_quote(paths['sshd_config'])}"]
    if "admin_key" in actions:
        lines += [_comment("Authorize the other computer's key for every administrator account on this computer."),
                  *_key_lines(plan, ps_quote(paths["admin_keys"])),
                  _icacls(paths, "$f", "/setowner", f"*{SID_ADMINS}"),
                  _icacls(paths, "$f", "/inheritance:r", "/grant:r", f"*{SID_ADMINS}:F", "/grant:r", f"*{SID_SYSTEM}:F")]
    if "add_585" in actions:
        lines += [_comment("Let this account sign in over SSH: add it to the OpenSSH Users group, by SID."),
                  f"try {{ Add-LocalGroupMember -SID {ps_quote(SID_OPENSSH_USERS)} -Member {ps_quote(sid)} }} "
                  "catch { if ([string]$_.FullyQualifiedErrorId -notlike 'MemberExists*') { throw } }"]
    if "network_private" in actions:
        for network in plan["networks"]:
            ident = network.get("id") if isinstance(network, dict) else None
            if not (isinstance(ident, str) and NETWORK_ID.fullmatch(ident)):
                raise ValueError("a network is named by its connection profile id")
            lines += [_comment("Mark a network you ticked as a home or work (Private) network."),
                      f"Get-NetConnectionProfile | Where-Object {{ [string]$_.InstanceID -ceq {ps_quote(ident)} -and "
                      "[string]$_.NetworkCategory -ceq 'Public' } | Set-NetConnectionProfile -NetworkCategory Private"]
    if "firewall" in actions:
        lines += [_comment("Open TCP port 22 on home and work networks only, never on public ones."),
                  "$fw = Set-SshRule",
                  "if ($fw.result -like 'skipped*') { Write-Warning ('the firewall rule ' + "
                  f"{ps_quote(RULE_NAME)} + ' is not an inbound rule for TCP port 22 only, so it stays as it is') }}"]
    if "password_off" in actions:
        lines += [_comment("Check the configuration before the server runs with it."),
                  _checked(paths["sshd"], "-t", "sshd -t")]
    if "service" in actions:
        restart = " elseif ($edited) { Restart-Service -Name sshd }" if "password_off" in actions else ""
        lines += [_comment("Start the SSH server now and whenever Windows starts."), _SERVICE_LINES[0],
                  "if ([string](Get-Service -Name sshd).Status -cne 'Running') { Start-Service -Name sshd }" + restart]
    elif "password_off" in actions:
        lines.append("if ($edited -and [string](Get-Service -Name sshd).Status -ceq 'Running') "
                     "{ Restart-Service -Name sshd }")
    return lines


def _user_lines(plan: dict) -> list[str]:
    """The account's own key file, written by that account in its own unelevated window."""
    paths, sid = plan["paths"], plan["target_sid"]
    if not USER_SID.fullmatch(sid):
        raise ValueError("the target account is not a user SID")
    return ["$ErrorActionPreference = 'Stop'",
            f"if ([Security.Principal.WindowsIdentity]::GetCurrent().User.Value -cne {ps_quote(sid)}) "
            "{ throw 'this block is for the account Ouroboros sets up: open PowerShell as that account' }",
            "if (([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole("
            "[Security.Principal.SecurityIdentifier]'S-1-5-32-544')) "
            "{ throw 'this block runs in a normal PowerShell window, without Run as administrator' }",
            _WRITER, *KEYS_PS.strip().splitlines(),
            "$sshDir = Join-Path $HOME '.ssh'",
            "if (-not (Test-Path -LiteralPath $sshDir)) { New-Item -ItemType Directory -Path $sshDir | Out-Null }",
            *_key_lines(plan, "Join-Path $sshDir 'authorized_keys'"),
            _icacls(paths, "$f", "/inheritance:r", "/grant:r", f"*{sid}:F", "/grant:r", f"*{SID_SYSTEM}:F",
                    "/grant:r", f"*{SID_ADMINS}:F")]


def _note_lines(plan: dict) -> list[str]:
    """Comment lines for what Copy commands leave to the owner: a server set up outside Ouroboros, password login
    on a server it adopted, and a key file Ouroboros does not write."""
    paths, lines = plan["paths"], []
    manual = [item for item in plan.get("manual", ()) if item in ("service_running_auto", "firewall_rule")]
    if manual:
        lines += [_comment("This SSH server was set up outside Ouroboros, which leaves it as it is."),
                  _comment("To change it yourself, in a PowerShell window opened with Run as administrator:")]
        if "service_running_auto" in manual:
            lines += [_comment("  " + line) for line in _SERVICE_LINES]
        if "firewall_rule" in manual:
            lines.append(_comment(f"  let the firewall rule {RULE_NAME} admit inbound TCP port 22 on Domain and "
                                  "Private networks only."))
    if plan.get("ownership") in ("adoptable", "ours") and not plan.get("own_install"):
        lines += [_comment("Password login on this SSH server stays as it was. To turn it off, add these lines"),
                  _comment(f"at the top of {paths['sshd_config']} and restart the sshd service:"),
                  *(_comment("  " + line) for line in PASSWORD_LINES)]
    if plan.get("key_by_hand"):
        if plan.get("key_file") != "unknown":  # a custom file, or an administrator's own file without the Match block
            lines += [_comment(f"sshd reads this account's keys from {plan.get('key_file_value') or 'another file'},"
                               " a file Ouroboros does not write."),
                      _comment("To let the other computer sign in, add this line to that file:")]
        else:
            lines += [_comment("Ouroboros could not read which key file sshd uses for this account, so it writes no"
                               " key."),
                      _comment("The AuthorizedKeysFile lines of sshd_config name it; add this line to that file:")]
        lines.append(_comment("  " + " ".join(str(plan.get("key_line", "")).split()[:2])))
    return lines


def copy_commands(plan: dict) -> str:
    """The Copy commands for ``plan``: the elevated steps in a block for a PowerShell window opened with Run as
    administrator (system paths only, in the setup script's order), then the account's own key file in a block for a
    normal window of that account. Each block runs as one script block, so a failed step stops the rest and leaves the
    window open; neither holds a blank line, which would end a pasted block early."""
    admin = _admin_lines(plan)
    lines = [_comment("Ouroboros: let your other computers connect to this one over SSH.")]
    if admin:
        lines += [_comment("Open PowerShell with Run as administrator, paste this block and press Enter."),
                  _comment("Each step checks what is already in place and can run again; a failed step stops the rest."),
                  "& {", "$ErrorActionPreference = 'Stop'", *admin, "}"]
    lines += _note_lines(plan)
    if plan.get("user_key"):
        lines += [_comment(("Then open" if admin else "Open") + " a normal PowerShell window as this account, without"
                           " Run as administrator,"),
                  _comment("paste this block and press Enter: it writes the key file in this account's own profile."),
                  "& {", *_user_lines(plan), "}"]
    lines.append(_comment("Then open Ouroboros, Settings, Host computer: the card reads this computer again."))
    return "\n".join(lines) + "\n"
