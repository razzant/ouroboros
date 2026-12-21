"""Windows hosting: the elevated setup and undo PowerShell, its bootstrap and the D7 quoting helpers.

The setup and undo scripts are fixed text. What varies (the actions, the target account's SID, a base64 key, the
networks by profile identity, the validated undo record) travels in ``params.json``; every path is derived inside the
script from the system's own folders and that SID, so no path, command or directive comes from the params. The
bootstrap is the only text built per launch: it resets ``PSModulePath``, keeps both staged files open while it reads
them, refuses links, creates the result file itself (owned by Administrators, readable by the account), compares the
SHA-256 of both files to the values the medium-integrity process computed, and runs the script only when both match.
``win_hosting_copy`` builds the Copy commands from the same functions.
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
                             "rule_before", "rule_scope_sha256", "rule_after", "networks", "group_added", "key_sha_admin",
                             "admin_keys_existed",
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

# The one way the scripts and Copy commands rewrite an existing file (a key file, sshd_config): the new bytes go to a
# temporary file beside it, which then takes its place (``File.Replace`` keeps the replaced file's access list and
# attributes), and the result is read back. A failure before the replace leaves the file's bytes and rights as they
# were and removes the temporary file; ``$script:Written`` names the file once its new bytes are in place. No double
# quote and no ``>``: Copy commands include it verbatim.
WRITE_PS = r"""
function Write-FileBytes([string]$Path, [byte[]]$Bytes) {
    $tmp = Join-Path (Split-Path -Parent $Path) ('.' + (Split-Path -Leaf $Path) + '.ouroboros-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
    try {
        [IO.File]::WriteAllBytes($tmp, $Bytes)
        if (Test-Path -LiteralPath $Path -PathType Leaf) { [IO.File]::Replace($tmp, $Path, [NullString]::Value) }
        else { [IO.File]::Move($tmp, $Path) }
        $script:Written = $Path  # the new bytes are in place: a failure from here on is of the reading back only
    } finally {
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
    }
    if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($Path)) -cne [Convert]::ToBase64String($Bytes)) { throw 'the file did not read back as written' }
}
"""

# The key file writer: one ASCII line added or the listed lines removed, every other line kept as its exact bytes and
# line end; a file with bytes UTF-8 text never holds (UTF-16) or over 1 MiB is refused, never rewritten. A key is
# compared by its type and blob, whatever its options and comment. One writer at a time across every installation and
# window: ``Lock-KeysFile``. ``ouroboros.win_hosting`` holds the same algorithm in Python (``normalise_keys``). No double
# quote and no ``>``: Copy commands include it verbatim.
KEYS_PS = r"""
function Read-KeyBytes([string]$Path) {
    if (Test-Path -LiteralPath $Path -PathType Leaf) { return ,[IO.File]::ReadAllBytes($Path) }
    return ,([byte[]]@())
}
function Split-KeyBytes([byte[]]$Bytes) {
    if ($Bytes.Length -gt 1048576) { throw 'the key file is over 1 MiB, so it stays as it is' }
    foreach ($b in @(0, 254, 255)) {
        if ([Array]::IndexOf($Bytes, [byte]$b) -ge 0) { throw 'the key file holds bytes UTF-8 text never does (it may be UTF-16), and sshd reads UTF-8 only: save it as UTF-8, then run this again' }
    }
    $lines = New-Object Collections.Generic.List[object]
    $start = 0
    while ($start -lt $Bytes.Length) {
        $end = [Array]::IndexOf($Bytes, [byte]10, $start)
        if ($end -lt 0) { $end = $Bytes.Length - 1 }
        $line = New-Object byte[] ($end - $start + 1)
        [Array]::Copy($Bytes, $start, $line, 0, $line.Length)
        $lines.Add($line)
        $start = $end + 1
    }
    return ,$lines
}
function Get-LineCore([byte[]]$Line) {
    $a, $z = 0, $Line.Length
    while ($z -gt $a -and @(9, 10, 13, 32) -contains $Line[$z - 1]) { $z-- }
    while ($a -lt $z -and @(9, 10, 13, 32) -contains $Line[$a]) { $a++ }
    $core = New-Object byte[] ($z - $a)
    [Array]::Copy($Line, $a, $core, 0, $core.Length)
    return ,$core
}
function Get-ByteSha([byte[]]$Bytes) {
    $h = [Security.Cryptography.SHA256]::Create().ComputeHash($Bytes)
    return ([BitConverter]::ToString($h) -replace '-', '').ToLowerInvariant()
}
function Get-KeyShas([string]$Path) {
    foreach ($l in (Split-KeyBytes (Read-KeyBytes $Path))) {
        $c = Get-LineCore $l
        if ($c.Length) { Get-ByteSha $c }
    }
}
function Lock-KeysFile([string]$Path, [int]$Seconds = 30) {
    $lock = Join-Path (Split-Path -Parent $Path) '.ouroboros-keys.lock'
    $until = [DateTime]::UtcNow.AddSeconds($Seconds)
    while ($true) {
        try { return [IO.FileStream]::new($lock, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None, 1, [IO.FileOptions]::DeleteOnClose) }
        catch [IO.IOException], [UnauthorizedAccessException] {
            if ([DateTime]::UtcNow -gt $until) { throw 'another Ouroboros is changing this key file, or its lock file cannot be opened: run this again in a minute' }
            Start-Sleep -Milliseconds 100
        }
    }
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
function Get-KeysFileProblem([string]$Path, [string[]]$Trusted) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return '' }
    $acl = Get-Acl -LiteralPath $Path
    if ($Trusted -cnotcontains [string]$acl.GetOwner([Security.Principal.SecurityIdentifier]).Value) { return 'the key file is owned by another account' }
    foreach ($r in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
        $who = [string]$r.IdentityReference.Value
        if ([string]$r.AccessControlType -ceq 'Allow' -and ([int64]$r.FileSystemRights -band 0x500D0116) -and $who -cne 'S-1-3-4' -and $Trusted -cnotcontains $who) { return 'another account may write the key file' }
    }
    return ''
}
# The lines a record of $Shas owns: per SHA one line with it, the last written exactly as Ouroboros writes one (its
# bytes and CRLF) or else the last; another line with the same text stays (win_hosting._owned_lines).
function Get-OwnedLines($Lines, [string[]]$Shas) {
    $owned = @{}
    if (-not $Shas) { return $owned }
    $digests = @(foreach ($l in $Lines) { $c = Get-LineCore $l; if ($c.Length) { Get-ByteSha $c } else { '' } })
    foreach ($s in @($Shas | Select-Object -Unique)) {
        $pick, $exact = -1, -1
        for ($i = 0; $i -lt $digests.Count; $i++) {
            if (-not $digests[$i] -or $digests[$i] -cne $s) { continue }
            $pick = $i
            $l = $Lines[$i]
            if ($l.Length -eq (Get-LineCore $l).Length + 2 -and $l[$l.Length - 2] -eq 13 -and $l[$l.Length - 1] -eq 10) { $exact = $i }
        }
        if ($exact -ge 0) { $owned[$exact] = $true } elseif ($pick -ge 0) { $owned[$pick] = $true }
    }
    return $owned
}
function Update-KeysFile([string]$Path, [string]$Add, [string[]]$RemoveSha, [switch]$DropEmpty) {
    if ($Add -cnotmatch '^[ -~]*$') { throw 'a key line Ouroboros adds is printable ASCII' }
    $lock = Lock-KeysFile $Path
    try {
        $existed = Test-Path -LiteralPath $Path -PathType Leaf
        $id = $(if ($Add) { Get-KeyId $Add } else { '' })
        $keep = New-Object IO.MemoryStream
        $removed, $found, $left, $last, $same = 0, $false, 0, 10, 0
        $lines = Split-KeyBytes (Read-KeyBytes $Path)
        $owned = Get-OwnedLines $lines $RemoveSha
        for ($i = 0; $i -lt $lines.Count; $i++) {
            $l = $lines[$i]
            if ($owned.ContainsKey($i)) { $removed++; continue }
            $c = Get-LineCore $l
            if ($c.Length) { $left++ }
            if ($c.Length -and $RemoveSha -and $RemoveSha -ccontains (Get-ByteSha $c)) { $same++ }
            if ($id -and $c.Length -and (Get-KeyId ([Text.Encoding]::UTF8.GetString($c).TrimStart([char]0xFEFF))) -ceq $id) { $found = $true }
            $keep.Write($l, 0, $l.Length)
            $last = $l[$l.Length - 1]
        }
        $added = ''
        if ($Add -and -not $found) {
            if ($keep.Length -and $last -ne 10) { $keep.Write([byte[]]@(13, 10), 0, 2) }
            $b = [Text.Encoding]::ASCII.GetBytes($Add + [char]13 + [char]10)
            $keep.Write($b, 0, $b.Length)
            $added = Get-ByteSha ([Text.Encoding]::ASCII.GetBytes($Add))
        }
        if (($added -or $removed) -and $keep.Length -gt 1048576) { throw 'the key file would grow over 1 MiB, so it stays as it is' }
        $dropped = [bool]($DropEmpty -and $existed -and -not $added -and $left -eq 0)
        if ($dropped) { Remove-Item -LiteralPath $Path -Force }
        elseif ($added -or $removed) { Write-FileBytes $Path $keep.ToArray() }
        # same_left: the lines with a removed line's text that stay (copies another writer put there), for Undo's check.
        return [ordered]@{ added = $added; removed = $removed; created = [bool]($added -and -not $existed); dropped = $dropped; same_left = $same }
    } finally { $lock.Dispose() }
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
    Write-FileBytes $Path $out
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
            Write-FileBytes $Path $out
            return $true
        }
    }
    return $false
}
"""

# The one firewall implementation, for Setup and Copy commands. A rule named OpenSSH-Server-In-TCP is changed only when
# it is an inbound allow rule for TCP port 22 exactly, and then only its Enabled and Profile fields, whose earlier
# values ``Get-RuleBefore`` returns (the profiles as a list, also when there is one). Readiness applies the same test.
# ``Get-RuleScope`` is the SHA-256 of everything else Windows reports for the rule (its direction, action and owner and
# its address, port, program, service, interface and security filters): Setup records it with the Enabled and Profile
# it left (``Get-RuleBefore`` read after the change), and Undo changes or removes the rule only while all of them are
# the same (``Test-RuleState``), so a rule an administrator changed since, even only its profiles, stays as it is.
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
function Get-RuleScope($Rule) {
    $facts = [ordered]@{}
    foreach ($n in @('Direction', 'Action', 'EdgeTraversalPolicy', 'Owner')) { $facts[$n] = $Rule.$n }
    $f = $Rule | Get-NetFirewallAddressFilter
    foreach ($n in @('LocalAddress', 'RemoteAddress')) { $facts[$n] = $f.$n }
    $f = $Rule | Get-NetFirewallPortFilter
    foreach ($n in @('Protocol', 'LocalPort', 'RemotePort', 'IcmpType', 'DynamicTarget')) { $facts[$n] = $f.$n }
    $f = $Rule | Get-NetFirewallApplicationFilter
    foreach ($n in @('Program', 'Package')) { $facts[$n] = $f.$n }
    $facts.Service = ($Rule | Get-NetFirewallServiceFilter).Service
    $facts.InterfaceType = ($Rule | Get-NetFirewallInterfaceTypeFilter).InterfaceType
    $facts.InterfaceAlias = ($Rule | Get-NetFirewallInterfaceFilter).InterfaceAlias
    $f = $Rule | Get-NetFirewallSecurityFilter
    foreach ($n in @('Authentication', 'Encryption', 'OverrideBlockRules', 'LocalUser', 'RemoteUser', 'RemoteMachine')) { $facts[$n] = $f.$n }
    $text = (@($facts.Keys | ForEach-Object { $_ + '=' + ((@($facts[$_]) | ForEach-Object { [string]$_ }) -join ',') }) -join [string][char]10)
    $h = [Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($text))
    return ([BitConverter]::ToString($h) -replace '-', '').ToLowerInvariant()
}
function Test-RuleState($Rule, $State) {
    if (-not $Rule -or -not $State) { return $false }
    $profiles = (@(([string]$Rule.Profile) -split ',\s*') | Sort-Object) -join ','
    return ((([string]$Rule.Enabled -eq 'True') -eq [bool]$State.enabled) -and $profiles -ceq ((@($State.profile) | Sort-Object) -join ','))
}
function Get-SshPorts([string]$Sshd) {
    $lines = @(& $Sshd -T)
    if ($LASTEXITCODE -ne 0) { throw ('sshd -T exited with code ' + $LASTEXITCODE) }
    return @($lines | Where-Object { $_ -cmatch '^port \d+$' } | ForEach-Object { $_.Substring(5) })
}
function Find-Port22([string[]]$Ports) {
    foreach ($p in $Ports) {
        if ($p -ceq 'Any' -or $p -ceq '22') { return 'yes' }
        if ($p -cmatch '^(\d{1,5})-(\d{1,5})$') { if ([int]$Matches[1] -le 22 -and [int]$Matches[2] -ge 22) { return 'yes' } }
        elseif ($p -cnotmatch '^\d{1,5}$') { return $p }
    }
    return ''
}
function Get-WindowsPublicDefault {
    # What the firewall service applies on public networks (NET_FW_PROFILE2_PUBLIC = 4) for a setting the effective
    # policy leaves NotConfigured, so that neither local nor Group Policy set it and Windows' own default applies.
    $fw = New-Object -ComObject HNetCfg.FwPolicy2 -ErrorAction Stop
    return [pscustomobject]@{ Enabled = $fw.FirewallEnabled(4); DefaultInboundAction = $fw.DefaultInboundAction(4) }
}
function Get-SshExposure([string]$Sshd) {
    # Why the server Ouroboros installed, starting now, could answer on a public network, with what to do; '' when
    # nothing does (RR2 A7). It reads the server's effective ports (sshd -T) and the firewall's effective policy
    # (ActiveStore: local and Group Policy rules) once, before the first start; a reading it cannot complete or a
    # port entry it cannot evaluate is a reason too. It sees neither another firewall product, nor rules added later,
    # nor address translation in front of this computer.
    $again = ', then run Setup again'
    try {
        $ports = @(Get-SshPorts $Sshd)
        if ($ports.Count -eq 0 -or @($ports | Where-Object { $_ -cne '22' }).Count) { return ('the SSH server is set to listen on port ' + ($ports -join ', ') + ' and Setup opens port 22 only: set Port 22 in sshd_config' + $again) }
        $public = Get-NetFirewallProfile -Name Public -PolicyStore ActiveStore -ErrorAction Stop
        $enabled, $inbound = [string]$public.Enabled, [string]$public.DefaultInboundAction
        if ($enabled -ceq 'NotConfigured' -or $inbound -ceq 'NotConfigured') {
            $applied = Get-WindowsPublicDefault
            if ($enabled -ceq 'NotConfigured') { $enabled = $(if ($applied.Enabled -is [bool]) { [string]$applied.Enabled } else { 'unknown' }) }
            if ($inbound -ceq 'NotConfigured') {
                $v = $applied.DefaultInboundAction
                $inbound = $(if ($null -eq $v -or $v -is [string]) { 'unknown' } elseif ([int]$v -eq 0) { 'Block' } elseif ([int]$v -eq 1) { 'Allow' } else { 'unknown' })
            }
        }
        if ($enabled -ceq 'unknown' -or $inbound -ceq 'unknown') { return ('Windows does not report whether its firewall is on and blocks incoming connections on public networks, so the server stays stopped: turn the firewall on for public networks with inbound connections set to Block' + $again) }
        if ($enabled -cne 'True') { return ('the Windows Firewall is off for public networks: turn it on' + $again) }
        if ($inbound -cne 'Block') { return ('the Windows Firewall lets connections in on public networks unless a rule blocks them: set it to block them' + $again) }
        # Every enabled inbound allow rule is read alike, the one Setup sets included: a rule kept to Domain or Private
        # networks passes, whatever narrower set of them it holds.
        foreach ($r in @(Get-NetFirewallRule -PolicyStore ActiveStore -ErrorAction Stop)) {
            $profiles = @(([string]$r.Profile) -split ',\s*')
            if ([string]$r.Direction -cne 'Inbound' -or [string]$r.Action -cne 'Allow' -or [string]$r.Enabled -cne 'True' -or -not (($profiles -ccontains 'Public') -or ($profiles -ccontains 'Any'))) { continue }
            $f = $r | Get-NetFirewallPortFilter -ErrorAction Stop
            if (@('TCP', '6', 'Any') -cnotcontains [string]$f.Protocol) { continue }
            $port = Find-Port22 @($f.LocalPort | ForEach-Object { [string]$_ })
            $program = [Environment]::ExpandEnvironmentVariables([string]($r | Get-NetFirewallApplicationFilter -ErrorAction Stop).Program)
            if (-not $port -or ($program -cne 'Any' -and $program -ne $Sshd)) { continue }
            $what = $(if ($port -ceq 'yes') { 'admits SSH' } else { 'admits ports this check cannot read (' + $port + ')' })
            return ('the firewall rule ' + [string]$r.DisplayName + ' ' + $what + ' on public networks: make it apply to Domain or Private networks only, or turn it off' + $again)
        }
    } catch { return ('the firewall or the SSH server configuration could not be read (' + [string]$_.Exception.Message + '), so the server stays stopped: run Setup again') }
    return ''
}
"""

# A new server has no sshd_config and no host keys until something writes them. Ouroboros writes both before the server
# first starts (RR2 A7), so it never listens with a configuration nobody checked; an existing configuration is kept.
INIT_PS = r"""
function Initialize-SshServer([string]$Dir, [string]$Config, [string]$Default, [string]$Keygen, [string]$Icacls) {
    if (-not (Test-Path -LiteralPath $Dir)) {
        $sec = New-Object Security.AccessControl.DirectorySecurity
        $sec.SetSecurityDescriptorSddlForm('O:BAD:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1200a9;;;AU)')
        $null = [IO.Directory]::CreateDirectory($Dir, $sec)
    }
    if (-not (Test-Path -LiteralPath $Config -PathType Leaf)) { Copy-Item -LiteralPath $Default -Destination $Config }
    $null = & $Keygen -A
    if ($LASTEXITCODE -ne 0) { throw ('ssh-keygen -A exited with code ' + $LASTEXITCODE) }
    $keys = @(Get-ChildItem -LiteralPath $Dir -Filter 'ssh_host_*_key' -File)
    if ($keys.Count -eq 0) { throw 'ssh-keygen -A wrote no host key' }
    foreach ($key in $keys) {
        $null = & $Icacls $key.FullName /setowner '*""" + SID_ADMINS + r"""'
        if ($LASTEXITCODE -ne 0) { throw ('icacls could not set the owner of ' + $key.Name) }
        $null = & $Icacls $key.FullName /inheritance:r /grant:r '*""" + SID_ADMINS + r""":F' /grant:r '*""" + SID_SYSTEM + r""":F'
        if ($LASTEXITCODE -ne 0) { throw ('icacls could not limit access to ' + $key.Name) }
    }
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
function Set-NetworkPublic([string]$Id, $Name) {
    $rows = @(Get-NetworkRows $Id $Name)
    if ($rows.Count -eq 0) { return 'skipped:network_changed' }
    $changed = $false
    foreach ($row in $rows) {
        if ([string]$row.NetworkCategory -cne 'Public') {
            Set-NetConnectionProfile -InputObject $row -NetworkCategory Public
            $changed = $true
        }
    }
    return $(if ($changed) { 'applied' } else { 'already' })
}
function Get-NetworkDifference([string]$Id, [string]$Expected, $Name = $null) {
    $rows = @(Get-NetworkRows $Id $Name)
    if ($null -ne $Name -and $rows.Count -eq 0) { return [ordered]@{ expected = $Expected; observed = 'absent_or_renamed' } }
    $bad = @($rows | Where-Object { [string]$_.NetworkCategory -cne $Expected })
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

# What a Setup plan was made from, read again before its first change, by the elevated Setup and by both blocks of the
# Copy commands alike: whether the sshd service exists, the SHA-256 of sshd_config ('' when absent; it decides which
# key file sshd reads for the account) and whether the administrators' key file exists (it alone makes a stock server
# one set up by hand). These decide the server's ownership and so what a plan may change. ``$null`` was not read.
EXPECT_PS = r"""
function Get-FileSha([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return '' }
    $h = [Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($Path))
    return ([BitConverter]::ToString($h) -replace '-', '').ToLowerInvariant()
}
function Test-ChangedSinceCheck($ServiceExists, $ConfigSha, [string]$Config, $AdminKeysExist, [string]$AdminKeys) {
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    return (($null -ne $ServiceExists -and [bool]$ServiceExists -ne [bool]$svc) -or ($null -ne $ConfigSha -and [string]$ConfigSha -cne (Get-FileSha $Config)) -or ($null -ne $AdminKeysExist -and [bool]$AdminKeysExist -ne (Test-Path -LiteralPath $AdminKeys)))
}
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
""" + EXPECT_PS.lstrip("\n") + WRITE_PS.lstrip("\n") + r"""function Invoke-Native([string]$Exe, [string[]]$Arguments) {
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
$ConfigDefault = Join-Path $System32 'OpenSSH\sshd_config_default'
$Keygen = Join-Path $System32 'OpenSSH\ssh-keygen.exe'
$AdminKeys = Join-Path $SshDir 'administrators_authorized_keys'
$Icacls = Join-Path $System32 'icacls.exe'
"""

SETUP_PS = _PRELUDE + KEYS_PS + CONFIG_PS + INIT_PS + r"""
$R = [ordered]@{ version = 2; kind = 'setup'; complete = $false; outcome = 'error'; error = ''; actions = [ordered]@{};
    errors = [ordered]@{}; changes = [ordered]@{ installed = $false; service_before = $null; rule_created = $false;
    rule_before = $null; rule_scope_sha256 = ''; rule_after = $null; network_before = @(); group_added = $false;
    admin_keys_existed = $null };
    key_lines_added = @(); config_lines_added = @(); sshd_config_sha256_before = ''; sshd_config_sha256_after = '';
    sshd_T = ''; admin_keys_sddl = '' }
try {
    if ($P.version -ne 2 -or [string]$P.kind -cne 'setup') { throw 'these params are not a setup request' }
    $Actions = @($P.actions | ForEach-Object { [string]$_ })
    $B = $R.changes
    # The service and sshd_config the plan was made from, read again here: when they differ, nothing changes.
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    $R.sshd_config_sha256_before = Get-FileSha $Config
    if (Test-ChangedSinceCheck $P.expect.service_exists $P.expect.config_sha256 $Config $P.expect.admin_keys_exists $AdminKeys) {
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
            # The new server does not start to write its configuration: Ouroboros writes it (INIT_PS).
            try { Initialize-SshServer $SshDir $Config $ConfigDefault $Keygen $Icacls }
            catch { $R.errors.first_start = [string]$_.Exception.Message }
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
            $bad = Get-KeysFileProblem $AdminKeys @('""" + SID_SYSTEM + "', '" + SID_ADMINS + r"""', $TargetSid.Value)
            if ($bad) { throw ('the administrators key file stays as it is: ' + $bad) }
            if (-not (Test-Path -LiteralPath $SshDir)) { New-Item -ItemType Directory -Path $SshDir | Out-Null }
            $script:Written = ''
            try { $w = Update-KeysFile $AdminKeys $key @() }
            catch { if ($script:Written -ceq $AdminKeys) { $R.key_lines_added += Get-ByteSha ([Text.Encoding]::ASCII.GetBytes($key)) }; throw }
            if ($w.added) { $R.key_lines_added += $w.added }  # in the file now: recorded whatever fails below
            $owner = Invoke-Native $Icacls @($AdminKeys, '/setowner', '*""" + SID_ADMINS + r"""')
            $acl = Invoke-Native $Icacls @($AdminKeys, '/inheritance:r', '/grant:r', '*""" + SID_ADMINS + r""":F', '/grant:r', '*""" + SID_SYSTEM + r""":F')
            if ($owner.code -ne 0 -or $acl.code -ne 0) { throw ('icacls failed: ' + $owner.output + ' ' + $acl.output) }
            $sddl = (Get-Acl -LiteralPath $AdminKeys).GetSecurityDescriptorSddlForm([Security.AccessControl.AccessControlSections]'Owner, Access')
            $R.admin_keys_sddl = $sddl
            $aces = (@([regex]::Matches($sddl, '\(([^)]*)\)') | ForEach-Object { $_.Groups[1].Value }) | Sort-Object) -join '|'
            if (-not $sddl.StartsWith('O:BAD:P') -or $aces -cne 'A;;FA;;;BA|A;;FA;;;SY') { throw ('unexpected access on the administrators key file: ' + $sddl) }
            $R.actions.admin_key = $(if ($w.added) { 'applied' } else { 'already' })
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
    # The rule as this run leaves it, its scope and its Enabled and Profile, for Undo to recognise (none recorded:
    # Undo keeps the rule).
    if ($B.rule_created -or $B.rule_before) {
        try { $rule = Get-SshRule; if ($rule) { $B.rule_scope_sha256 = Get-RuleScope $rule; $B.rule_after = Get-RuleBefore $rule } }
        catch { $R.errors.rule_scope = [string]$_.Exception.Message; $B.rule_scope_sha256 = ''; $B.rule_after = $null }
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
            Write-FileBytes $Config $PreEdit
            $R.actions.password_off = 'failed'
            $R.config_lines_added = @()
            $R.sshd_config_sha256_after = Get-FileSha $Config
        } catch { $R.errors.restore = [string]$_.Exception.Message }
    }
    # A server Ouroboros installed starts only when its configuration checks and nothing found lets it answer on a
    # public network; otherwise it stays stopped and the step that is left is named (RR2 A7).
    if ($P.own_install -and $Actions -ccontains 'service' -and -not $R.errors.Count) {
        try {
            $check = Invoke-Native $Sshd @('-t')
            if ($check.code -ne 0) { throw ('sshd -t exited ' + $check.code + ': ' + $check.output) }
            $open = Get-SshExposure $Sshd
            if ($open) { throw $open }
        } catch { $R.errors.exposure = [string]$_.Exception.Message; $R.actions.service = 'skipped:unresolved' }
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
        if ($Actions -ccontains 'service' -and -not $R.actions.Contains('service')) { $R.actions.service = 'skipped:earlier_failure' }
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
    $sameLeft = $null
    if ($shas.Count -and (Test-Path -LiteralPath $AdminKeys -PathType Leaf)) {
        $script:Written = ''
        try {
            $w = Update-KeysFile $AdminKeys '' $shas -DropEmpty:(-not $P.admin_keys_existed)
            $sameLeft = [int]$w.same_left
            $R.actions.admin_key = $(if ($w.removed) { 'applied' } else { 'already' })
        } catch {
            # The file took the one edit (a line per recorded SHA out) and only its reading back failed: the lines are
            # out of the record, so a retry never takes a copy, and the unread file is a difference, never success.
            if ($script:Written -ceq $AdminKeys) { $R.actions.admin_key = 'applied'; $D.key_lines = [ordered]@{ expected = 'read back as written'; observed = [string]$_.Exception.Message } }
            else { Set-Failed 'admin_key' $_ }
        }
    } elseif ($shas.Count) { $R.actions.admin_key = 'already'; $sameLeft = 0 }
    $configChanged = $false
    if ($P.remove_config_block -and (Test-Path -LiteralPath $Config -PathType Leaf)) {
        try {
            if ((Get-FileSha $Config) -cne [string]$P.sshd_config_sha256_after) { $R.config_changed_since = $true }
            $configChanged = Remove-ConfigBlock $Config
            $R.actions.password_off = $(if ($configChanged) { 'applied' } else { 'already' })
        } catch { Set-Failed 'password_off' $_ }
    } elseif ($P.remove_config_block) { $R.actions.password_off = 'already' }
    if ($P.group_added) {
        try { Remove-LocalGroupMember -SID '""" + SID_OPENSSH_USERS + r"""' -Member $TargetSid.Value; $R.actions.add_585 = 'applied' }
        catch { if ([string]$_.FullyQualifiedErrorId -like 'MemberNotFound*') { $R.actions.add_585 = 'already' } else { Set-Failed 'add_585' $_ } }
    }
    foreach ($n in $P.networks) {
        $name = 'network_' + [string]$n.id
        try {
            if ([string]$n.category -cne 'Public') { throw 'a network category Undo does not set' }
            $R.actions[$name] = Set-NetworkPublic ([string]$n.id) ([string]$n.name)
        } catch { Set-Failed $name $_ }
    }
    if ($P.rule_created -or $P.rule_before) {
        try {
            $rule = Get-SshRule
            # Only the rule Setup left, recognised by the scope, Enabled and Profile it recorded; a rule changed since
            # in any of them, or one a record does not describe whole (an earlier version's), stays as it is. A rule
            # already as it was before is back, whoever put it back: nothing runs.
            $same = [bool]($rule -and [string]$P.rule_scope_sha256 -and $P.rule_after -and (Get-RuleScope $rule) -ceq [string]$P.rule_scope_sha256)
            $ours = $same -and (Test-SshRule $rule) -and (Test-RuleState $rule $P.rule_after)
            $back = $rule -and $P.rule_before -and (Test-RuleState $rule $P.rule_before)
            if ($back) { $R.actions.firewall = 'already' }
            elseif ($rule -and -not $ours) { $R.actions.firewall = 'skipped:rule_changed'; $D.rule_changed = [ordered]@{ expected = 'the rule Setup left'; observed = (Get-RuleBefore $rule) } }
            elseif ($P.rule_created) {
                if ($rule) { Remove-NetFirewallRule -Name '""" + RULE_NAME + r"""'; $R.actions.firewall = 'applied' } else { $R.actions.firewall = 'already' }
            } elseif ($rule) {
                $enabled = $(if ($P.rule_before.enabled) { 'True' } else { 'False' })
                Set-NetFirewallRule -Name '""" + RULE_NAME + r"""' -Enabled $enabled -Profile (@($P.rule_before.profile) -join ',')
                $R.actions.firewall = 'applied'
            } else { $R.actions.firewall = 'skipped:rule_absent'; $D.rule = [ordered]@{ expected = 'present'; observed = 'absent' } }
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
    } elseif (-not $svc -and $P.installed) { $R.actions.service = 'already' }
    $svc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if (-not $svc -and $P.service_before) { $D.service = [ordered]@{ expected = 'present'; observed = 'absent' } }
    if ($svc -and @('Automatic', 'Manual', 'Disabled') -ccontains $wantType -and [string]$svc.StartType -cne $wantType) { $D.service_start_type = [ordered]@{ expected = $wantType; observed = [string]$svc.StartType } }
    if ($svc -and $wantStatus -and [string]$svc.Status -cne $wantStatus) { $D.service_status = [ordered]@{ expected = $wantStatus; observed = [string]$svc.Status } }
    if ($P.rule_created -or $P.rule_before) {
        $rule = Get-SshRule
        if ($P.rule_created -and $rule -and -not $D.rule_changed) { $D.rule = [ordered]@{ expected = 'absent'; observed = 'present' } }
        if (-not $P.rule_created -and $rule -and -not $D.rule_changed) {
            $profiles = @(([string]$rule.Profile) -split ',\s*')
            if ((($profiles | Sort-Object) -join ',') -cne ((@($P.rule_before.profile) | Sort-Object) -join ',')) { $D.rule_profile = [ordered]@{ expected = @($P.rule_before.profile); observed = $profiles } }
            if (([string]$rule.Enabled -eq 'True') -ne [bool]$P.rule_before.enabled) { $D.rule_enabled = [ordered]@{ expected = [bool]$P.rule_before.enabled; observed = ([string]$rule.Enabled -eq 'True') } }
        }
    }
    foreach ($n in $P.networks) {
        $diff = Get-NetworkDifference ([string]$n.id) ([string]$n.category) ([string]$n.name)
        if ($diff) { $D['network_' + [string]$n.id] = $diff }
    }
    if ($P.group_added) {
        $members = @(Get-LocalGroupMember -SID '""" + SID_OPENSSH_USERS + r"""' -ErrorAction SilentlyContinue | ForEach-Object { [string]$_.SID.Value })
        if ($members -ccontains $TargetSid.Value) { $D.group = [ordered]@{ expected = 'not_member'; observed = 'member' } }
    }
    if ($shas.Count) {
        try {
            # Undo takes out one line per recorded SHA; another line with the same text stays, so the check is the count
            # the removal left (same_left), never that no line with that text remains.
            $all = @(Get-KeyShas $AdminKeys)
            $left = @($all | Where-Object { $shas -ccontains $_ })
            $want = $(if ($null -ne $sameLeft) { $sameLeft } else { 0 })
            if ($left.Count -ne $want) { $D.key_lines = [ordered]@{ expected = $want; observed = $left.Count } }
            if (-not $P.admin_keys_existed -and (Test-Path -LiteralPath $AdminKeys -PathType Leaf) -and $all.Count -eq 0) { $D.admin_keys_file = [ordered]@{ expected = 'absent'; observed = 'present' } }
        } catch { $D.key_lines = [ordered]@{ expected = 0; observed = 'unreadable' } }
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
