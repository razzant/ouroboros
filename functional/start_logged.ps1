# Start a long-lived harness process on the Windows runner so that it outlives its step and keeps its output.
# Run 1's Windows side was started with Start-Process -RedirectStandardOutput/-RedirectStandardError: it left
# both files empty and was gone when the job ended, while qemu and the seed server, started by plain
# Start-Process (their own hidden console), were still alive. So the process starts here through a .cmd
# wrapper launched by plain Start-Process; cmd itself redirects the output to <RUNNER_TEMP>\<Name>.out/.err.
# The wrapper's PID goes to GITHUB_ENV as <NAME>_WRAPPER_PID (the watch checks it; collection stops its child).
param(
  [Parameter(Mandatory = $true)][string]$Name,
  [Parameter(Mandatory = $true)][string]$Line,
  [string]$Cwd = ''
)
$ErrorActionPreference = 'Stop'
$cmd = Join-Path $env:RUNNER_TEMP "$Name.cmd"
$out = Join-Path $env:RUNNER_TEMP "$Name.out"
$err = Join-Path $env:RUNNER_TEMP "$Name.err"
$body = "@echo off`r`n"
if ($Cwd) { $body += "cd /d `"$Cwd`"`r`n" }
$body += "$Line > `"$out`" 2> `"$err`" < NUL`r`n"
Set-Content -Path $cmd -Value $body -Encoding ascii -NoNewline
$p = Start-Process -FilePath $cmd -WindowStyle Hidden -PassThru
$var = ($Name.ToUpper() -replace '[^A-Z0-9]', '_') + '_WRAPPER_PID'
"$var=$($p.Id)" | Out-File -Append -Encoding utf8 $env:GITHUB_ENV
Write-Host "started $Name through $cmd (wrapper pid $($p.Id)); output $out / $err"
Write-Host "  $Line"
