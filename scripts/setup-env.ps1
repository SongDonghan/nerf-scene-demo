# setup-env.ps1 - 可复现的 Python 侧环境搭建（无需管理员）
# 用法：在 nerf-scene-demo 目录下打开 PowerShell：
#   powershell -ExecutionPolicy Bypass -File scripts\setup-env.ps1
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

# 全部缓存/解释器都放在仓库内，避免写系统目录（也便于整体删除）
$env:UV_CACHE_DIR        = Join-Path (Get-Location) '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Get-Location) '.uv-python'
$env:UV_LINK_MODE        = 'copy'

Write-Host '[1/4] uv python install 3.10' -ForegroundColor Cyan
uv python install 3.10

Write-Host '[2/4] create venv .venv' -ForegroundColor Cyan
uv venv --python 3.10 .venv

$py = Join-Path (Get-Location) '.venv\Scripts\python.exe'
Write-Host '[3/4] torch + torchvision (cu128)' -ForegroundColor Cyan
uv pip install --python $py torch torchvision --index-url https://download.pytorch.org/whl/cu128

Write-Host '[4/4] torch 自检' -ForegroundColor Cyan
& $py -c "import torch;print('torch',torch.__version__);print('cuda',torch.version.cuda);print('avail',torch.cuda.is_available());print('cap',torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"

Write-Host ''
Write-Host '下一步（需要管理员先装好 MSVC + CUDA 12.8）：' -ForegroundColor Yellow
Write-Host '  $env:CUDA_HOME="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"'
Write-Host '  $env:TORCH_CUDA_ARCHITECTURES="120"; $env:DISTUTILS_USE_SDK="1"; $env:MAX_JOBS="8"'
Write-Host ("  uv pip install --python .venv\Scripts\python.exe nerfstudio")
Write-Host ("  .venv\Scripts\ns-install-cli.exe")
