param(
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$trainingRoot = $PSScriptRoot
$venvRoot = Join-Path $trainingRoot '.venv-yolo'
$venvPython = Join-Path $venvRoot 'Scripts\python.exe'

if (-not (Test-Path -LiteralPath $venvPython)) {
    & $Python -m venv $venvRoot
    if ($LASTEXITCODE -ne 0) { throw 'Creating the Python environment failed.' }
}
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Updating pip failed.' }
# This matched CUDA pair provides Windows CPython 3.14 wheels.
& $venvPython -m pip install 'torch==2.10.0' 'torchvision==0.25.0' --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw 'Installing CUDA PyTorch failed.' }
& $venvPython -m pip install 'ultralytics==8.4.215'
if ($LASTEXITCODE -ne 0) { throw 'Installing Ultralytics failed.' }
& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
& $venvPython -c "import torch,torchvision; print('PyTorch:',torch.__version__); print('CUDA:',torch.version.cuda); assert torch.cuda.is_available(), 'CUDA not available'; print('GPU:',torch.cuda.get_device_name(0)); x=torch.randn(128,128,device='cuda'); print('GPU matmul:',(x@x).mean().item()); print('GPU NMS:',torchvision.ops.nms(torch.tensor([[0.,0.,10.,10.]],device='cuda'),torch.tensor([0.9],device='cuda'),0.5).tolist())"
if ($LASTEXITCODE -ne 0) { throw 'GPU verification failed.' }
& $venvPython -m pip freeze | Set-Content -LiteralPath (Join-Path $trainingRoot 'requirements-lock.txt') -Encoding UTF8
Write-Output "Environment ready: $venvPython"
