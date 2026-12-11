param([string]$Name = 'body_v1', [int]$Epochs = 60, [int]$Batch = 8, [int]$Workers = 2, [string]$Resume = '')
$ErrorActionPreference = 'Stop'
if ($Name -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run name.' }
$python = Join-Path $PSScriptRoot '..\..\..\Counting_Model\training\.venv-yolo\Scripts\python.exe'
if ($env:HERDVISION_PYTHON) { $python = $env:HERDVISION_PYTHON }
if (-not (Test-Path -LiteralPath $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
$statusPath = Join-Path $PSScriptRoot "logs\$Name.status.json"
if (Test-Path -LiteralPath $statusPath) {
    $state = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    if ($state.state -in @('starting','training','evaluating','creating_label_suggestions')) {
        $running = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
        if ($running) { throw "A run may still be active: PID $($state.pid)." }
    }
}
if (-not $Resume -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot "runs\$Name"))) { throw 'Run exists; use another name or resume.' }
New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot 'logs') -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot 'logs') -Force | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$out = Join-Path $PSScriptRoot "logs\$Name.$stamp.out.log"
$err = Join-Path $PSScriptRoot "logs\$Name.$stamp.err.log"
$trainingArgs = @('-u','train_body.py','--name',$Name,'--epochs',$Epochs,'--batch',$Batch,'--workers',$Workers)
if ($Resume) { $trainingArgs += @('--resume', ('"' + $Resume + '"')) }
$job = Start-Process -FilePath $python -ArgumentList $trainingArgs -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
Write-Output "Launcher PID: $($job.Id)"
Write-Output "Status: $statusPath"
Write-Output "Output: $out"
Write-Output "Errors: $err"
