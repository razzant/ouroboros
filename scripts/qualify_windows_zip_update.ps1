# Disposable Windows #5396 qualification. No package modifications except fixture ADS/sentinel;
# no product hooks, external browser, global input, registry changes or process sweeps/kills.
[CmdletBinding()]
param([Parameter(Mandatory)][ValidateSet('control', 'candidate')][string]$Leg)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version Latest
if ($env:OS -ne 'Windows_NT' -or $env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or
    $env:GITHUB_EVENT_NAME -ne 'workflow_dispatch' -or $env:GITHUB_REPOSITORY -ne 'razzant/ouroboros' -or
    $env:GITHUB_REF -cne 'refs/heads/qualification/windows-zip-5396' -or
    $PSVersionTable.PSVersion.Major -ne 5 -or $PSVersionTable.PSVersion.Minor -ne 1) {
    throw 'Hosted Windows qualification only.'
}

$old = '44fa42539058f1c80a62204feadeb36ab1c6ffd0'
$control = '01bf36b2fe65f7d211e591d4b40b00be500d013d'
$zipHash = 'd2d6d9bd7065158be8a4f3ca07f054cfcf05dc5e6243e0d6e04f0236077cfd23'
$remote = 'https://github.com/razzant/ouroboros.git'
$repoSource = (Resolve-Path "$PSScriptRoot\..").Path
$root = Join-Path $env:RUNNER_TEMP ('zip5396-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
$evidence = Join-Path $env:RUNNER_TEMP 'windows-zip-5396-evidence'
New-Item -ItemType Directory -Path $root, $evidence | Out-Null
$phase = 'inputs'
$report = [ordered]@{leg=$Leg; boot_sha=$old; status='unconfirmed'; image=$env:ImageVersion; powershell=$PSVersionTable.PSVersion.ToString(); events=@()}
$utf8 = [Text.UTF8Encoding]::new($false)
$legTimer = [Diagnostics.Stopwatch]::StartNew()
$gitExe = (Get-Command git.exe -CommandType Application | Select-Object -First 1).Source

function Mark([string]$Name, $Facts) {
    $report.events += [ordered]@{name=$Name; utc=[DateTime]::UtcNow.ToString('o'); facts=$Facts}
    [IO.File]::WriteAllText((Join-Path $evidence 'result.json'), ($report | ConvertTo-Json -Depth 12), $utf8)
    Write-Host $Name
}
function Git([string]$Directory, [string[]]$Arguments) {
    $out = & $gitExe -C $Directory @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Git $($Arguments[0]) exited $LASTEXITCODE" }
    $out
}
function Wait-For([string]$Label, [int]$Seconds, [scriptblock]$Probe) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        $value = & $Probe
        if ($value) { return $value }
        Start-Sleep -Milliseconds 500
    } while ($timer.Elapsed.TotalSeconds -lt $Seconds -and $legTimer.Elapsed.TotalMinutes -lt 38)
    throw "Unconfirmed: $Label"
}
function Text([string]$Path) {
    try {
        $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
        try {
            $reader = [IO.StreamReader]::new($stream, $utf8, $true, 1024, $true)
            try { return $reader.ReadToEnd() } finally { $reader.Dispose() }
        } finally { $stream.Dispose() }
    } catch [IO.IOException] { return '' }
}
function Json([string]$Path) { try { return ((Text $Path) | ConvertFrom-Json) } catch { return $null } }
function Prop($Object, [string]$Name) {
    if ($null -ne $Object -and $null -ne $Object.PSObject.Properties[$Name]) { return $Object.$Name }
}
function Digest([string]$Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant() }
function Save-Tail([string]$Path, [string]$Name) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        [void]$stream.Seek([Math]::Max(0, $stream.Length - 32768), [IO.SeekOrigin]::Begin)
        $buffer = [byte[]]::new(32768)
        $read = $stream.Read($buffer, 0, $buffer.Length)
        [IO.File]::WriteAllText((Join-Path $evidence $Name), $utf8.GetString($buffer, 0, $read), $utf8)
    } finally { $stream.Dispose() }
}

function FixtureRows([string[]]$Paths) {
    $wql = ($Paths | ForEach-Object { "ExecutablePath = '$($_.Replace('\','\\').Replace("'", "\'"))'" }) -join ' OR '
    Get-CimInstance Win32_Process -Filter $wql | Where-Object { $_.SessionId -eq $sessionId }
}
function OwnedProcess([int]$ProcessId, [string]$Role) {
    if ($ProcessId -le 0) { return }
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId"
    if ($null -eq $proc -or -not $proc.ExecutablePath -or $proc.SessionId -ne $sessionId -or
        $proc.CreationDate.ToUniversalTime() -lt $fixtureStartedUtc) { return }
    if ($Role -eq 'frozen') {
        if ($proc.ExecutablePath -ieq $exe) { return $proc }
        return
    }
    $scriptPath = if ($Role -eq 'server') { Join-Path $managed 'server.py' } else { Join-Path $managed 'launcher.py' }
    if ($proc.ExecutablePath -in $pyExecutables -and $proc.CommandLine -and
        $proc.CommandLine.IndexOf($scriptPath, [StringComparison]::OrdinalIgnoreCase) -ge 0 -and
        ($Role -eq 'server' -or ($proc.CommandLine -match '(?:^|\s)--seed-bundle(?:=|\s)' -and
        $proc.CommandLine.IndexOf($seed, [StringComparison]::OrdinalIgnoreCase) -ge 0))) { return $proc }
}
function Window([string]$Role, [string]$Version) {
    # WMI enumeration is narrowed to the literal fixture paths and never used to kill anything.
    $paths = if ($Role -eq 'frozen') { @($exe) } else { $pyExecutables }
    foreach ($row in @(FixtureRows $paths)) {
        $owner = OwnedProcess $row.ProcessId $Role
        if (-not $owner) { continue }
        $process = Get-Process -Id $owner.ProcessId -ErrorAction SilentlyContinue
        if (-not $process) { continue }
        $hwnd = $process.MainWindowHandle
        if ($hwnd -eq [IntPtr]::Zero -or $process.MainWindowTitle -cne "Ouroboros v$Version" -or
            -not [Zip5396Native]::IsWindowVisible($hwnd)) { continue }
        [uint32]$windowPid = 0
        [void][Zip5396Native]::GetWindowThreadProcessId($hwnd, [ref]$windowPid)
        if ($windowPid -eq $owner.ProcessId) {
            return [PSCustomObject]@{handle=$hwnd; id=[int]$windowPid; birth=$owner.CreationDate; role=$Role}
        }
    }
}
function Bound($Window) {
    [uint32]$windowPid = 0
    [void][Zip5396Native]::GetWindowThreadProcessId($Window.handle, [ref]$windowPid)
    if ($windowPid -ne $Window.id -or -not [Zip5396Native]::IsWindowVisible($Window.handle)) { return $false }
    $owner = OwnedProcess $Window.id $Window.role
    return ($null -ne $owner -and $owner.CreationDate -eq $Window.birth)
}
function UI($Window, [string]$Id, [string]$Name, [switch]$Button) {
    if (-not (Bound $Window)) { return }
    if ($Id) { $condition = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::AutomationIdProperty, $Id) }
    else { $condition = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, $Name) }
    try {
        $tree = [Windows.Automation.AutomationElement]::FromHandle($Window.handle)
        $hits = @($tree.FindAll([Windows.Automation.TreeScope]::Descendants, $condition) | Where-Object {
            $current = $_.Current
            (-not $Name -or $current.Name -ceq $Name) -and
                (-not $Button -or $current.ControlType -eq [Windows.Automation.ControlType]::Button) -and
                -not $current.IsOffscreen -and $current.IsEnabled -and -not $current.BoundingRectangle.IsEmpty
        })
    } catch [Windows.Automation.ElementNotAvailableException] { return }
    if ($hits.Count -eq 1) { return $hits[0] }
}
function Click($Window, $Element, [string]$Label, [switch]$CanClose) {
    if (-not (Bound $Window)) { throw 'Unconfirmed: native window identity changed before action' }
    $pattern = $null
    if ($Element.TryGetCurrentPattern([Windows.Automation.InvokePattern]::Pattern, [ref]$pattern)) {
        Mark "${Label}_requested" @{pid=$Window.id}
        try { $pattern.Invoke() } catch {
            # Apply may tear down WebView during UIA Invoke. Do not click again;
            # only the fresh exact operation and checkout below can confirm it.
            if (-not $CanClose) { throw }
            Mark "${Label}_uia_return_unconfirmed" @{error=$_.Exception.Message}
            return
        }
    }
    elseif (-not $CanClose -and $Element.TryGetCurrentPattern([Windows.Automation.SelectionItemPattern]::Pattern, [ref]$pattern)) { $pattern.Select() }
    else { throw "Unconfirmed: no UIA action for $Label" }
    Mark $Label @{pid=$Window.id}
}
function Save-Image($Window, [string]$Name) {
    if (-not (Bound $Window)) { throw 'Unconfirmed: cannot capture a window of unknown birth' }
    $rect = New-Object Zip5396Native+RECT
    if (-not [Zip5396Native]::GetWindowRect($Window.handle, [ref]$rect)) { throw 'Unconfirmed: native frame dimensions' }
    $w = $rect.Right - $rect.Left; $h = $rect.Bottom - $rect.Top
    if ($w -lt 300 -or $h -lt 200 -or $w -gt 10000 -or $h -gt 10000) { throw 'Unconfirmed: unusable native frame dimensions' }
    $image = [Drawing.Bitmap]::new($w, $h)
    $graphics = [Drawing.Graphics]::FromImage($image)
    try {
        $dc = $graphics.GetHdc()
        try { $ok = [Zip5396Native]::PrintWindow($Window.handle, $dc, 2) } finally { $graphics.ReleaseHdc($dc) }
        if (-not $ok -or -not (Bound $Window)) { throw 'Unconfirmed: PrintWindow or frame ownership failed' }
        $ink = @{}
        for ($y = 50; $y -lt ($h - 25); $y += 16) {
            for ($x = 25; $x -lt ($w - 25); $x += 16) { $ink[$image.GetPixel($x,$y).ToArgb()] = $true }
        }
        if ($ink.Count -lt 4) { throw 'Unconfirmed: native frame is blank or nearly uniform' }
        # This is evidence to inspect, not a proof of rendering; UIA effects are the positive oracle.
        $image.Save((Join-Path $evidence "$Name.png"), [Drawing.Imaging.ImageFormat]::Png)
    } finally { $graphics.Dispose(); $image.Dispose() }
    Mark $Name @{pid=$Window.id; width=$w; height=$h; sampled_colors=$ink.Count}
}
function Image($Window, [string]$Name) {
    # A compositor can deny the optional capture even after the required UI action worked.
    try { Save-Image $Window $Name } catch {
        Mark "${Name}_screenshot_unavailable" @{error=$_.Exception.Message; fallback='UI Automation evidence only; no native frame proof'}
    }
}
function Release-Relative([string]$Path) {
    $prefix = (Split-Path $exe -Parent) + '\'
    if ($Path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        return $Path.Substring($prefix.Length).Replace('\','/')
    }
}
function Native-Loader($Window) {
    try {
        if (-not (Bound $Window)) { return @{status='unavailable'; reason='source window no longer bound'} }
        $loader = @(Get-Process -Id $Window.id -Module -ErrorAction Stop |
            Where-Object { $_.ModuleName -ieq 'WebView2Loader.dll' })
        if (-not (Bound $Window)) { return @{status='unavailable'; reason='source window changed during module read'} }
        if ($loader.Count -ne 1) { return @{status='unavailable'; reason='expected one mapped WebView2Loader.dll'; matches=$loader.Count} }
        $relative = Release-Relative $loader[0].FileName
        if (-not $relative) { return @{status='outside_release'; reason='mapped loader has no release-relative path'} }
        return @{status='observed'; release_relative_path=$relative}
    } catch {
        return @{status='unavailable'; reason='module enumeration failed'; exception=$_.Exception.GetType().Name}
    }
}
function Listener {
    $portText = (Text (Join-Path $data 'state\server_port')).Trim()
    if ($portText -notmatch '^[1-9][0-9]{0,4}$' -or [int]$portText -gt 65535) { return }
    $port = [int]$portText
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
    if ($listeners.Count -ne 1 -or $listeners[0].LocalAddress -ne '127.0.0.1') { return }
    $owner = OwnedProcess $listeners[0].OwningProcess 'server'
    $record = Json (Join-Path $data 'state\server_process.json')
    if ($owner -and (Prop $record 'pid') -eq $owner.ProcessId -and (Prop $record 'port') -eq $port -and
        (Prop $record 'server_path') -ieq (Join-Path $managed 'server.py')) {
        return [PSCustomObject]@{port=$port; id=$owner.ProcessId; birth=$owner.CreationDate; parent=$owner.ParentProcessId}
    }
}
function Assert-Renderer($Window, $Server) {
    $now = Listener
    if (-not (Bound $Window) -or -not $now -or $now.id -ne $Server.id -or $now.birth -ne $Server.birth -or
        $now.port -ne $Server.port -or $now.parent -ne $Window.id) {
        throw 'Unconfirmed: window or listener identity changed during native proof'
    }
}
function Api([string]$Path) {
    $before = Listener
    if (-not $before) { return }
    # Fixed relative read routes only, and no proxy, redirect, Windows credentials or model key.
    try { $payload = $http.GetStringAsync("http://127.0.0.1:$($before.port)$Path").GetAwaiter().GetResult() | ConvertFrom-Json }
    catch { return }
    $after = Listener
    if ($after -and $before.id -eq $after.id -and $before.birth -eq $after.birth -and $before.port -eq $after.port) { return $payload }
}
function Log-Cursor {
    Wait-For 'readable nonempty launcher log baseline' 10 {
        $text = Text $launcherLog
        if (-not [string]::IsNullOrWhiteSpace($text) -and $text.EndsWith("`n")) { return $text }
    }
}
function NewLog([string]$Before) {
    # A rotation invalidates our cursor: don't attribute an older exception to this launch.
    if ([string]::IsNullOrWhiteSpace($Before)) { throw 'Unconfirmed: no launcher log baseline' }
    $now = Text $launcherLog
    if (-not $now.StartsWith($Before, [StringComparison]::Ordinal)) { return '' }
    return $now.Substring($Before.Length)
}
function Attempt {
    Prop (Json (Join-Path $data 'state\state.json')) 'managed_update_attempt'
}
function Observed-Head {
    # Checkout can be between ref updates. Only polling and failure diagnostics may lose a read.
    try { Git $managed @('rev-parse','HEAD') } catch { return }
}
function Failure-Facts {
    $snapshot = @{phase=$phase}
    if (Get-Variable -Name managed -Scope Script -ErrorAction SilentlyContinue) {
        $a = Attempt
        $details = @{}
        foreach ($field in @('operation_id','base_sha','target_sha','stage','active','outcome','result','concluded_by','reason','error')) {
            $value = Prop $a $field
            if ($value -is [string]) { $details[$field] = $value.Substring(0, [Math]::Min($value.Length, 1000)) }
            elseif ($value -is [bool]) { $details[$field] = $value }
        }
        $snapshot.attempt = $details
        if (Test-Path -LiteralPath (Join-Path $managed '.git')) { $snapshot.head = Observed-Head }
        if (Get-Variable -Name fixtureStartedUtc -Scope Script -ErrorAction SilentlyContinue) {
            $snapshot.fixture_processes = @(FixtureRows (@($exe) + $pyExecutables) | Select-Object -First 12 |
                Select-Object -Property @('ProcessId','ParentProcessId','CreationDate','Name'))
        }
    }
    Mark 'failure_snapshot' $snapshot
}
function UpdatedOffer {
    $s = Api '/api/update/status'
    if ((Prop $s 'running_sha') -eq $old -and (Prop $s 'current_sha') -eq $old -and
        (Prop $s 'latest_sha') -eq $target -and (Prop $s 'checked_target_sha') -eq $target -and
        (Prop $s 'update_channel') -eq 'development' -and (Prop $s 'target_ref') -ceq 'managed/ouroboros' -and
        (Prop $s 'available') -eq $true -and
        (Prop $s 'safe_to_apply') -eq $true) { return $s }
}
function Wait-UpdateOffer($Window) {
    $ready = Wait-For 'exact boot offer or visible plain Check control' 120 {
        if (UpdatedOffer) { return @{button=$null} }
        $check = UI $Window 'nav-version-check' '' -Button
        if ($check) { return @{button=$check} }
    }
    if ($ready.button -and -not (UpdatedOffer)) {
        try { Click $Window $ready.button 'plain_check_invoked' }
        catch [Windows.Automation.ElementNotAvailableException] {
            # Boot's own check can replace this control with its offer at any point.
            Mark 'plain_check_disappeared' @{error=$_.Exception.Message}
        }
    }
    Wait-For 'old checkout offers the exact target' 120 { UpdatedOffer } | Out-Null
}
function Assert-Marks([string]$Stage) {
    $same = @{}
    foreach ($file in $marked.Keys) {
        $ads = Get-Content -LiteralPath $file -Stream Zone.Identifier -Raw -Encoding Ascii -ErrorAction Stop
        if ($ads -cne $zone -or (Digest $file) -ne $marked[$file]) {
            throw "Changed Zone.Identifier or payload: $([IO.Path]::GetFileName($file)) ($Stage)"
        }
        $same[[IO.Path]::GetFileName($file)] = $marked[$file]
    }
    foreach ($file in $bundleHashes.Keys) {
        if ((Digest $file) -ne $bundleHashes[$file]) { throw "Changed original packaged bytes ($Stage)" }
    }
    Mark "ads_$Stage" @{zone_id=3; unchanged=$same; original_bytes_unchanged=$true}
}
function Own-Launch {
    # No arguments: the old, unchanged PyInstaller desktop entry decides whether to hand off.
    $process = Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe) -PassThru
    Mark 'portable_exe_launched' @{pid=$process.Id; exe_sha256=(Digest $exe)}
}
function Show-Updates($Window, $Server, [string]$Shot) {
    Assert-Renderer $Window $Server
    try {
        $dash = Wait-For 'rendered Dashboard control' 65 { UI $Window '' 'Dashboard' -Button }
        Click $Window $dash 'dashboard_invoked'
        $updates = Wait-For 'rendered Updates tab after Dashboard' 25 { UI $Window 'dashboard-tab-updates' '' }
        Click $Window $updates 'updates_invoked'
        # A generic HTML id can disappear when Chromium flattens it; the kicker is exposed as text.
        Wait-For 'newly visible Updates content' 35 { UI $Window '' 'Official updates' } | Out-Null
        Image $Window $Shot
    } catch {
        if (Bound $Window) {
            Image $Window "$Shot-navigation-failed"
            try {
                $tree = [Windows.Automation.AutomationElement]::FromHandle($Window.handle)
                $condition = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::IsControlElementProperty, $true)
                $controls = @($tree.FindAll([Windows.Automation.TreeScope]::Descendants, $condition) |
                    Select-Object -First 40 | ForEach-Object {
                        $current = $_.Current
                        @{id=$current.AutomationId; name=$current.Name; type=$current.ControlType.ProgrammaticName; offscreen=$current.IsOffscreen}
                    })
                if (Bound $Window) { Mark 'fixture_navigation_controls' @{pid=$Window.id; controls=$controls} }
            } catch { Mark 'fixture_navigation_controls_unavailable' @{error=$_.Exception.Message} }
        }
        throw
    }
    Assert-Renderer $Window $Server
}
function Source-Handoff([string]$Before) {
    $chunk = NewLog $Before
    foreach ($interpreter in $pyExecutables) {
        if ($chunk -match [regex]::Escape("Loading managed source launcher through $interpreter")) { return $chunk }
    }
}
function Prove-Candidate([string]$Before, [string]$Shot) {
    $win = Wait-For 'new source launcher window' 130 { Window 'source' $version }
    $live = Wait-For 'source window child owns the new serving HTTP generation' 75 {
        $l = Listener
        if ($l -and $l.parent -eq $win.id -and (Prop (Api '/api/health') 'runtime_version') -ceq $version) { $l }
    }
    $chunk = Source-Handoff $Before
    if (-not $chunk) { throw 'Unconfirmed: no fresh old-EXE handoff trace' }
    $marker = 'Loaded packaged WebView2 assemblies: '
    $records = @($chunk -split '\r?\n' | Where-Object { $_.Contains($marker) })
    if ($records.Count -ne 1) { throw 'Unconfirmed: need one fresh CLR location record' }
    $locations = @($records[0].Substring($records[0].IndexOf($marker) + $marker.Length) -split ', ')
    if ($locations.Count -ne $originalPair.Count) { throw 'Unexpected CLR assembly count' }
    for ($i = 0; $i -lt $locations.Count; $i++) {
        if ($locations[$i] -ine $originalPair[$i]) { throw 'Unexpected CLR assembly path' }
    }
    if ($chunk -match '0x80131515|FileLoadException:.*Microsoft\.Web\.WebView2') { throw 'Unexpected CLR failure on candidate' }
    Show-Updates $win $live $Shot
    $loader = Native-Loader $win
    Assert-Renderer $win $live
    Mark 'source_renderer_proved' @{launcher_pid=$win.id; launcher_birth=$win.birth; server_pid=$live.id; server_birth=$live.birth; version=$version;
        clr_locations=@($locations | ForEach-Object { Release-Relative $_ }); native_loader=$loader}
    return [PSCustomObject]@{window=$win; server=$live}
}

try {
    Mark 'started' @{zip_sha256=$zipHash; runner_label='windows-2025'; dispatched_sha=$env:GITHUB_SHA}
    $subject = Git $repoSource @('rev-list','--parents','-n','1','HEAD')
    $parts = $subject.Split(' ')
    if ($parts.Count -ne 2 -or $parts[0] -cne $env:GITHUB_SHA -or $parts[1] -notmatch '^[a-f0-9]{40}$') { throw 'Invalid subject: expected dispatch SHA with one product parent' }
    $product = $parts[1]
    $changed = @(Git $repoSource @('diff','--name-only',$product,$parts[0]) | Sort-Object)
    if (($changed -join '|') -cne '.github/workflows/desktop-window.yml|scripts/qualify_windows_zip_update.ps1') { throw 'QA commit must change exactly the two files; never test the QA commit as product' }
    $target = if ($Leg -eq 'candidate') { $product } else { $control }
    if ($product -eq $control -or $product -eq $old) { throw 'Candidate and control must be distinct' }
    if ((Git $repoSource @('rev-parse','v7.13.2^{commit}')) -cne $old -or (Git $repoSource @('rev-parse','v7.13.3^{commit}')) -cne $control) { throw 'Release refs do not match pins' }
    Git $repoSource @('merge-base','--is-ancestor',$old,$target)
    $version = Git $repoSource @('show',"${target}:VERSION")
    if ($version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(?:-alpha\.[0-9]+)?$') { throw 'Missing pinned target version' }
    $report.target_sha = $target; $report.target_version = $version; $report.product_parent = $product

    $phase = 'fixture'
    $sessionId = (Get-Process -Id $PID).SessionId
    if (-not [Environment]::UserInteractive -or $sessionId -eq 0) { throw 'Unconfirmed: no interactive Windows desktop' }
    Add-Type -AssemblyName @('UIAutomationClient', 'UIAutomationTypes', 'System.Drawing', 'WindowsBase')
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class Zip5396Native {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hwnd, out RECT rect);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hwnd, IntPtr hdc, uint flags);
}
'@
    Add-Type -AssemblyName System.Net.Http
    $handler = [Net.Http.HttpClientHandler]::new()
    $handler.UseProxy = $false; $handler.AllowAutoRedirect = $false; $handler.UseDefaultCredentials = $false
    $http = [Net.Http.HttpClient]::new($handler); $http.Timeout = [TimeSpan]::FromSeconds(3)
    $zip = Join-Path $root '7.13.2.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/razzant/ouroboros/releases/download/v7.13.2/Ouroboros-7.13.2-windows-x64.zip' -OutFile $zip -TimeoutSec 300
    if ((Digest $zip) -cne $zipHash) { throw '7.13.2 Windows ZIP digest mismatch' }
    $expanded = Join-Path $root 'zip'; Expand-Archive -LiteralPath $zip -DestinationPath $expanded
    $exes = @(Get-ChildItem -LiteralPath $expanded -File -Recurse -Filter 'Ouroboros.exe')
    if ($exes.Count -ne 1) { throw 'Expected one real packaged Ouroboros.exe' }
    $exe = $exes[0].FullName; $seed = Join-Path $exes[0].DirectoryName '_internal'
    $manifest = Json (Join-Path $seed 'repo_bundle_manifest.json')
    if ((Prop $manifest 'source_sha') -cne $old -or (Prop $manifest 'app_version') -cne '7.13.2' -or
        (Prop $manifest 'managed_remote_name') -cne 'managed' -or
        -not (@($remote, $remote.Substring(0, $remote.Length - 4)) -ccontains (Prop $manifest 'managed_remote_url'))) { throw 'Unexpected official ZIP manifest' }
    $pyDir = Join-Path $seed 'python-standalone'
    $pyExecutables = @(@('python.exe','pythonw.exe') | ForEach-Object { Join-Path $pyDir $_ } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
    if ($pyExecutables.Count -eq 0) { throw 'Missing original packaged Python' }
    $secondary = Join-Path $pyDir 'Lib\site-packages\webview\lib'
    $pair = @('Microsoft.Web.WebView2.Core.dll','Microsoft.Web.WebView2.WinForms.dll')
    $originalPair = @($pair | ForEach-Object { Join-Path $seed "webview\lib\$_" })
    $bundleHashes = @{$exe=(Digest $exe)}
    $marked = @{}
    $zone = "[ZoneTransfer]`r`nZoneId=3`r`n"
    foreach ($name in $pair) {
        $original = Join-Path $seed "webview\lib\$name"; $copy = Join-Path $secondary $name
        $hash = Digest $copy
        if ((Digest $original) -ne $hash) { throw 'Original and secondary package assemblies differ' }
        if (Get-Item -LiteralPath $original -Stream Zone.Identifier -ErrorAction SilentlyContinue) { throw 'Unexpected original assembly zone before fixture' }
        $bundleHashes[$original] = $hash; $marked[$copy] = $hash
    }
    $sentinel = Join-Path $secondary 'qa-5396-unrelated.dll'
    if (Test-Path -LiteralPath $sentinel) { throw 'Sentinel path already exists' }
    [IO.File]::WriteAllText($sentinel, 'Synthetic unrelated file, never loaded.', $utf8)
    $marked[$sentinel] = Digest $sentinel
    foreach ($file in $marked.Keys) {
        Set-Content -LiteralPath $file -Stream Zone.Identifier -Value $zone -NoNewline -Encoding Ascii
    }
    Assert-Marks 'initial'

    # Read only our local mirror with the test app's Git. The real repo inside the
    # package remains exact, and the app itself performs Git fetch/prepare/apply/restart.
    $mirror = Join-Path $root 'mirror.git'
    Git $repoSource @('clone','--quiet','--bare','--shared',$repoSource,$mirror)
    foreach ($ref in @(Git $mirror @('for-each-ref','--format=%(refname)'))) {
        if ($ref -and $ref -notin @('refs/tags/v7.13.2','refs/tags/v7.13.3')) { Git $mirror @('update-ref','-d',$ref) }
    }
    Git $mirror @('update-ref','refs/heads/main',$old)
    Git $mirror @('update-ref','refs/heads/ouroboros-stable',$old)
    Git $mirror @('update-ref','refs/heads/ouroboros',$target)
    Git $mirror @('symbolic-ref','HEAD','refs/heads/ouroboros')
    $mirrorUrl = ([Uri]::new($mirror)).AbsoluteUri
    # Strip inherited product/provider/Git controls before supplying this isolated profile.
    Get-ChildItem Env: | Where-Object { $_.Name -match '^(OUROBOROS_|GIT_|PYTHON|PYINSTALLER_|_PYI_|PYWEBVIEW_|WEBVIEW2_|KDE_FULL_SESSION$|CLAUDEXOR_|GH_TOKEN$|GITHUB_TOKEN$|OPENAI_|OPENROUTER_|ANTHROPIC_|GEMINI_|GOOGLE_|XAI_|DEEPSEEK_|MOONSHOT_|PIP_)' } |
        ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
    $env:GIT_CONFIG_NOSYSTEM = '1'; $env:GIT_TERMINAL_PROMPT = '0'; $env:GIT_ALLOW_PROTOCOL = 'file'
    $env:GIT_CONFIG_GLOBAL = Join-Path $root 'empty.gitconfig'
    [IO.File]::WriteAllText($env:GIT_CONFIG_GLOBAL, '', $utf8)
    $env:GIT_CONFIG_COUNT = '2'
    $env:GIT_CONFIG_KEY_0 = "url.$mirrorUrl.insteadOf"; $env:GIT_CONFIG_VALUE_0 = $remote
    $env:GIT_CONFIG_KEY_1 = $env:GIT_CONFIG_KEY_0; $env:GIT_CONFIG_VALUE_1 = $remote.Substring(0, $remote.Length - 4)
    $minGit = Join-Path $seed 'git-standalone\cmd\git.exe'
    if (-not (Test-Path -LiteralPath $minGit -PathType Leaf)) { throw 'Pinned old release MinGit is missing' }
    foreach ($git in @($gitExe, $minGit)) {
        $advertisement = & $git -C $repoSource ls-remote (Prop $manifest 'managed_remote_url') refs/heads/ouroboros
        if ($LASTEXITCODE -ne 0 -or $advertisement -cne "$target`trefs/heads/ouroboros") {
            throw 'System Git or shipped MinGit did not resolve exactly the intended local development head'
        }
    }
    $fixtureProfile = Join-Path $root 'profile'; $data = Join-Path $fixtureProfile 'data'; $managed = Join-Path $fixtureProfile 'repo'
    $launcherLog = Join-Path $data 'logs\launcher.log'
    $env:OUROBOROS_APP_ROOT = $fixtureProfile; $env:OUROBOROS_DATA_DIR = $data; $env:OUROBOROS_REPO_DIR = $managed
    # The launcher cleans stale ouroboros-open-* folders in tempfile.gettempdir().
    $env:TEMP = Join-Path $root 'tmp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    # Both target locks differ from the old lock. Keep normal public dependency sync, without prompts.
    $env:PIP_DISABLE_PIP_VERSION_CHECK = '1'; $env:PIP_NO_INPUT = '1'
    New-Item -ItemType Directory -Path $data, $env:TEMP | Out-Null
    # A keyless loopback configuration merely admits a normal dashboard, with no tasks/inference.
    $settings = @{OUROBOROS_MODEL='openai-compatible::zip5396-fixture'; OUROBOROS_MODEL_LIGHT=''; OUROBOROS_MODEL_FALLBACKS='';
        OPENAI_COMPATIBLE_BASE_URL='http://127.0.0.1:1/v1'; OPENAI_COMPATIBLE_API_KEY='';
        OUROBOROS_UPDATE_CHANNEL='development'; OUROBOROS_DESKTOP_KEEP_RUNNING='false'; OUROBOROS_UI_LANGUAGE='en'}
    [IO.File]::WriteAllText((Join-Path $data 'settings.json'), ($settings | ConvertTo-Json), $utf8)
    Mark 'fixtures_ready' @{target_sha=$target; version=$version; source='local pinned mirror'; profile='fresh'}

    $phase = 'old_window'
    if (@(FixtureRows (@($exe) + $pyExecutables)).Count -ne 0) { throw 'Fixture is not fresh; refusing to invoke its UI' }
    $fixtureStartedUtc = [DateTime]::UtcNow.AddSeconds(-1)
    Own-Launch
    $oldWindow = Wait-For '7.13.2 frozen native window' 480 { Window 'frozen' '7.13.2' }
    $oldServer = Wait-For 'old window child owns the fixture listener' 75 {
        $l = Listener
        if ($l -and $l.parent -eq $oldWindow.id -and (Prop (Api '/api/health') 'runtime_version') -ceq '7.13.2') { $l }
    }
    if ((Git $managed @('rev-parse','HEAD')) -cne $old) { throw 'Wrong installed starting repo HEAD' }
    Assert-Marks 'old_window'
    $phase = 'check_update'
    Wait-UpdateOffer $oldWindow
    Show-Updates $oldWindow $oldServer 'old-dashboard-updates'
    $update = Wait-For 'pinned Update to target' 30 { UI $oldWindow 'btn-update-primary' "Update to $version" -Button }
    Click $oldWindow $update 'update_preflight_invoked'
    Wait-For 'real Update now dialog' 160 { UI $oldWindow '' 'Update now' -Button } | Out-Null
    Image $oldWindow 'old-confirmation'
    $confirm = Wait-For 'real Update now after reading preflight' 15 { UI $oldWindow '' 'Update now' -Button }
    $applyCursor = Log-Cursor
    $opBefore = Prop (Attempt) 'operation_id'
    Assert-Renderer $oldWindow $oldServer
    if (-not (UpdatedOffer) -or (Git $managed @('rev-parse','HEAD')) -cne $old) { throw 'Offer changed before Apply' }
    Mark 'preflight_ready_for_clean_update' @{base_sha=$old; target_sha=$target; proof='exact offer before Apply; admitted action checked separately'}
    $phase = 'dashboard_apply'
    Click $oldWindow $confirm 'update_now_invoked_once' -CanClose
    $applied = Wait-For 'fresh exact managed update operation' 90 {
        $a = Attempt
        if ((Prop $a 'operation_id') -and (Prop $a 'operation_id') -ne $opBefore -and
            (Prop $a 'base_sha') -eq $old -and (Prop $a 'target_sha') -eq $target) { return $a }
    }
    $operation = Prop $applied 'operation_id'
    Mark 'exact_update_admitted' @{operation_id=$operation; target_sha=$target}
    $phase = 'update_handoff'
    Wait-For 'landed target and fresh handoff from the old EXE' 600 {
        if ((Prop (Attempt) 'operation_id') -ceq $operation -and (Observed-Head) -ceq $target) { Source-Handoff $applyCursor }
    } | Out-Null
    Mark 'exact_update_landed' @{operation_id=$operation; target_sha=$target}

    if ($Leg -eq 'control') {
        $phase = 'control_clr_failure'
        # A startup timeout or headless server alone is never the negative control. Require
        # a fresh exact handoff AND the CLR exception for this leg's marked secondary Core.
        Wait-For 'original 0x80131515 for the marked Core assembly after real handoff' 130 {
            $chunk = Source-Handoff $applyCursor
            if ($chunk -and ($chunk -match ('(?is)System\.IO\.FileLoadException:.{0,1000}' +
                    [regex]::Escape((Join-Path $secondary $pair[0])) + '.{0,1600}0x80131515'))) { return $Matches[0] }
        } | Out-Null
        $absence = [Diagnostics.Stopwatch]::StartNew()
        do {
            if ((Window 'source' $version) -or (Bound $oldWindow)) { throw 'Unexpected native main window after control CLR failure' }
            Start-Sleep -Milliseconds 500
        } while ($absence.Elapsed.TotalSeconds -lt 8)
        Assert-Marks 'control_failure'
        Mark 'expected_control_failure_confirmed' @{exception='System.IO.FileLoadException'; hresult='0x80131515'; assembly='python-standalone/Lib/site-packages/webview/lib/Microsoft.Web.WebView2.Core.dll'; no_main_window_for_seconds=8}
    } else {
        $phase = 'candidate_new_window'
        $first = Prove-Candidate $applyCursor 'candidate-after-update'
        if ((Bound $oldWindow) -or ($first.server.id -eq $oldServer.id -and $first.server.birth -eq $oldServer.birth)) {
            throw 'Update retained the old window or serving child'
        }
        Wait-For 'candidate update confirmed by serving boot' 120 {
            $a = Attempt
            (Prop $a 'operation_id') -ceq $operation -and
            (Prop $a 'base_sha') -eq $old -and (Prop $a 'target_sha') -eq $target -and
            (Prop $a 'outcome') -eq 'applied' -and (Prop $a 'concluded_by') -eq 'boot'
        } | Out-Null
        Assert-Marks 'after_update'
        $phase = 'candidate_cold_relaunch'
        # Close only our proven HWND normally and await our exact process births' exit.
        if (-not (Bound $first.window)) { throw 'Unconfirmed: source window identity lost before close' }
        $windowElement = [Windows.Automation.AutomationElement]::FromHandle($first.window.handle)
        $closing = $null
        if (-not $windowElement.TryGetCurrentPattern([Windows.Automation.WindowPattern]::Pattern, [ref]$closing)) { throw 'Unconfirmed: owned native WindowPattern missing' }
        try { $closing.Close() } catch {
            # It may already have closed. Accept only the measured exit below, never retry Close.
            Mark 'close_uia_return_unconfirmed' @{reason=$_.Exception.Message}
        }
        Wait-For 'source shell and its serving child both exited' 65 {
            $sameWindow = OwnedProcess $first.window.id 'source'; $sameServer = OwnedProcess $first.server.id 'server'
            (-not $sameWindow -or $sameWindow.CreationDate -ne $first.window.birth) -and
            (-not $sameServer -or $sameServer.CreationDate -ne $first.server.birth) -and -not (Listener)
        } | Out-Null
        $coldCursor = Log-Cursor
        Own-Launch
        $second = Prove-Candidate $coldCursor 'candidate-cold-relaunch'
        if ($second.window.birth -eq $first.window.birth -or $second.server.birth -eq $first.server.birth -or
            (Git $managed @('rev-parse','HEAD')) -cne $target) { throw 'Unconfirmed: cold relaunch reused prior birth or changed Git HEAD' }
        Assert-Marks 'cold_relaunch'
    }
    if ((Git $managed @('rev-parse','HEAD')) -cne $target) { throw 'Managed HEAD changed after proof' }
    $report.status = if ($Leg -eq 'control') {'expected_failure_observed'} else {'candidate_window_and_cold_relaunch_observed'}
    Mark 'finished' @{target_sha=$target}
} catch {
    $report.status = 'unconfirmed_or_failed'
    Mark 'aborted' @{phase=$phase; reason=$_.Exception.Message}
    try { Failure-Facts } catch { Mark 'failure_snapshot_unavailable' @{reason=$_.Exception.Message} }
    throw
} finally {
    # No sweeping, killing, or deleting anything. The disposable VM owns final teardown.
    # Only bounded tails from the fresh keyless profile. No settings, env, tasks or profile archive.
    if (Get-Variable launcherLog -ErrorAction SilentlyContinue) {
        try {
            Save-Tail $launcherLog 'launcher-tail.log'
            if ($report.status -eq 'unconfirmed_or_failed') {
                Save-Tail (Join-Path $data 'logs\agent_stdout.log') 'server-output-tail.log'
            }
        } catch { Mark 'log_tail_unavailable' @{reason=$_.Exception.Message} }
    }
    if (Get-Variable http -ErrorAction SilentlyContinue) { $http.Dispose() }
}
