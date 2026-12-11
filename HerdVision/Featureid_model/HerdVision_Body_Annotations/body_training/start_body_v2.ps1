$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '..\..\..\Counting_Model\training\.venv-yolo\Scripts\python.exe'
if ($env:HERDVISION_PYTHON) { $python = $env:HERDVISION_PYTHON }
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
foreach ($relative in @('runs\body_v2', 'runs\body_v2_baseline')) {
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot $relative)) { throw "Output exists: $relative" }
}
$statusPath = Join-Path $PSScriptRoot 'logs\body_v2.status.json'
if (Test-Path -LiteralPath $statusPath) {
    $state = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    if ((Get-Process -Id $state.pid -ErrorAction SilentlyContinue)) { throw 'Previous PID may be active.' }
}
New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot 'logs') -Force | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$out = Join-Path $PSScriptRoot "logs\body_v2.$stamp.out.log"
$err = Join-Path $PSScriptRoot "logs\body_v2.$stamp.err.log"
$job = Start-Process -FilePath $python -ArgumentList @('-B','-u','train_body_v2.py') -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
Write-Output "Launcher PID: $($job.Id)"
Write-Output "Status: $statusPath"
Write-Output "Output: $out"
Write-Output "Progress/errors: $err"
