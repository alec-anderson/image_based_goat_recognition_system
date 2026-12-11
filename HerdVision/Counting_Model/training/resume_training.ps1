param([Parameter(Mandatory=$true)][string]$Checkpoint, [int]$Batch=4, [int]$Workers=4)
& (Join-Path $PSScriptRoot 'start_training.ps1') -Resume $Checkpoint -Batch $Batch -Workers $Workers
