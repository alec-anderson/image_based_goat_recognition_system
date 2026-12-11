param(
    [string]$Name = 'goat_count_scratch',
    [int]$Epochs = 300,
    [int]$Batch = 4,
    [int]$Workers = 4,
    [switch]$Smoke,
    [string]$Resume = ''
)
$ErrorActionPreference = 'Stop'
if ($Smoke -and -not $PSBoundParameters.ContainsKey('Name')) { $Name = 'smoke' }
if ($Name -notmatch '^[A-Za-z0-9_-]+$') { throw 'Name may contain only letters, numbers, underscores and hyphens.' }
$trainingRoot = $PSScriptRoot
$venvPython = Join-Path $trainingRoot '.venv-yolo\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) { throw 'Run setup_training.ps1 first.' }
if (-not $Resume -and (Test-Path -LiteralPath (Join-Path $trainingRoot "runs\$Name"))) {
    throw "Run $Name already exists. Use -Resume or choose a new -Name."
}
$logs = Join-Path $trainingRoot 'logs'
New-Item -ItemType Directory -Path $logs -Force | Out-Null
$pidPath = Join-Path $logs "$Name.pid"
if (Test-Path -LiteralPath $pidPath) {
    $previousPid = [int](Get-Content -LiteralPath $pidPath)
    if (Get-Process -Id $previousPid -ErrorAction SilentlyContinue) {
        throw "Process $previousPid is still running. Check it before starting another job."
    }
}
$trainingArgs = @('-u', 'train_goats.py', '--name', $Name, '--epochs', $Epochs, '--batch', $Batch, '--workers', $Workers)
if ($Smoke) { $trainingArgs += '--smoke' }
if ($Resume) { $trainingArgs += @('--resume', ('"' + $Resume + '"')) }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $logs "$Name.$stamp.out.log"
$stderr = Join-Path $logs "$Name.$stamp.err.log"
$job = Start-Process -FilePath $venvPython -ArgumentList $trainingArgs -WorkingDirectory $trainingRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
$job.Id | Set-Content -LiteralPath $pidPath
Write-Output "Started PID $($job.Id)"
Write-Output "Status: $(Join-Path $logs "$Name.status.json")"
Write-Output "Output: $stdout"
Write-Output "Progress: $stderr"
