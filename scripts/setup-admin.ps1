#Requires -RunAsAdministrator
<#
  setup-admin.ps1 - 需要以管理员身份运行一次
  安装：VS Build Tools 2022 (VCTools) + CMake + Ninja + CUDA Toolkit 12.8

  用法（请在普通 PowerShell 窗口里右键"以管理员身份运行"，不要在 DSH 会话里跑）：
    Set-ExecutionPolicy Bypass -Scope Process -Force
    cd D:\Document\Github\nerf-scene-demo\scripts
    .\setup-admin.ps1

  背景：本机的 Schannel 在 DSH 沙箱内不可用（curl.exe / Invoke-WebRequest / .NET 全部
  报 SEC_E_NO_CREDENTIALS），因此本脚本对所有下载都优先走 Python(OpenSSL)，
  choco 失败时给出离线安装指引。
#>
$ErrorActionPreference = 'Continue'

function Info($m) { Write-Host "[INFO] $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "[ OK ] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "[WARN] $m" -ForegroundColor Yellow }
function Bad($m)  { Write-Host "[FAIL] $m" -ForegroundColor Red }

$repo   = Split-Path -Parent $PSScriptRoot
$py     = Join-Path $repo '.venv\Scripts\python.exe'
$tools  = Join-Path $repo 'tools'
New-Item -ItemType Directory -Force -Path $tools | Out-Null

$isAdmin = (New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) { Bad '需要管理员权限：右键 PowerShell -> 以管理员身份运行'; exit 1 }
Ok '已获得管理员权限'

# 用 Python(OpenSSL) 下载，绕开本机不可用的 Schannel
function Get-FilePython($url, $dest) {
  if (Test-Path $dest) { Ok ("已存在，跳过下载：" + $dest); return $true }
  if (Test-Path $py) {
    Info ("Python 下载：" + $url)
    & $py -c "import sys,urllib.request,shutil;
url,dest=sys.argv[1],sys.argv[2]
with urllib.request.urlopen(url,timeout=120) as r, open(dest,'wb') as f: shutil.copyfileobj(r,f,1<<20)
print('downloaded', dest)" $url $dest
    if (Test-Path $dest) { Ok '下载完成'; return $true }
  }
  Warn 'Python 下载失败，尝试 Invoke-WebRequest'
  try { Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing; Ok 'IWR 下载完成'; return $true }
  catch { Bad ('下载失败：' + $_.Exception.Message); return $false }
}

# ---------- 1. MSVC 编译工具链 ----------
$choco = 'C:\ProgramData\chocolatey\bin\choco.exe'
$hasCl = $false
$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
  $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if ($inst) { $hasCl = $true; Ok ("已装 MSVC：" + $inst) }
}
if (-not $hasCl) {
  if (Test-Path $choco) {
    Info 'choco 安装 VS Build Tools 2022 + cmake + ninja（约 4GB，10~30 分钟）'
    & $choco install -y visualstudio2022buildtools visualstudio2022-workload-vctools cmake ninja --no-progress
    if ($LASTEXITCODE -ne 0) { Warn ('choco 返回 ' + $LASTEXITCODE + '（很可能是本机 Schannel 无法下载），改用离线安装') }
  }
  if (Test-Path $vswhere) {
    $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($inst) { $hasCl = $true; Ok ("MSVC 就绪：" + $inst) }
  }
  if (-not $hasCl) {
    $vs = Join-Path $tools 'vs_BuildTools.exe'
    if (Get-FilePython 'https://aka.ms/vs/17/release/vs_BuildTools.exe' $vs) {
      Info '启动 VS Build Tools 安装器（勾选"使用 C++ 的桌面开发"，含 MSVC + Windows SDK + CMake）'
      Start-Process -FilePath $vs -Wait -ArgumentList '--add','Microsoft.VisualStudio.Workload.VCTools','--includeRecommended','--quiet','--wait','--norestart'
    }
  }
}
# cmake / ninja（VS 的 includeRecommended 里已含 CMake，ninja 单独兜底）
if (-not (Get-Command ninja.exe -ErrorAction SilentlyContinue)) { Warn 'ninja 未找到，稍后用 pip 安装：uv pip install ninja' }

# ---------- 2. CUDA Toolkit 12.8（与已装 13.4 并存，跳过驱动） ----------
$cuda128 = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
if (Test-Path (Join-Path $cuda128 'bin\nvcc.exe')) {
  Ok 'CUDA 12.8 已存在'
} else {
  $exe = Join-Path $tools 'cuda_12_8_1_win.exe'
  if (Get-FilePython 'https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_572.61_windows.exe' $exe) {
    Info '静默安装 CUDA 12.8（只装 nvcc/cudart/cublas/curand，不装显卡驱动）'
    & $exe -s nvcc_12.8 cudart_12.8 cublas_12.8 cublas_dev_12.8 curand_12.8 curand_dev_12.8
    if (Test-Path (Join-Path $cuda128 'bin\nvcc.exe')) { Ok 'CUDA 12.8 安装完成' } else { Bad 'CUDA 12.8 安装后仍找不到 nvcc，请手动安装' }
  }
}

# ---------- 3. 持久化环境变量 ----------
Info '写入编译用环境变量'
[Environment]::SetEnvironmentVariable('CUDA_HOME', $cuda128, 'User')
[Environment]::SetEnvironmentVariable('CUDA_PATH_V12_8', $cuda128, 'Machine')
[Environment]::SetEnvironmentVariable('TORCH_CUDA_ARCHITECTURES', '120', 'User')
[Environment]::SetEnvironmentVariable('DISTUTILS_USE_SDK', '1', 'User')
[Environment]::SetEnvironmentVariable('MAX_JOBS', '8', 'User')

$path = [Environment]::GetEnvironmentVariable('Path', 'User')
foreach ($p in @((Join-Path $cuda128 'bin'), 'C:\Program Files\CMake\bin', 'C:\ProgramData\chocolatey\bin')) {
  if ((Test-Path $p) -and ($path -notlike "*$p*")) { $path = "$p;$path" }
}
[Environment]::SetEnvironmentVariable('Path', $path, 'User')
Ok '环境变量已写入（新开终端生效）'

# ---------- 4. 验证 ----------
Write-Host ''
Info '验证'
if (Test-Path $vswhere) {
  $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if ($inst) { Ok ("MSVC: " + $inst) } else { Bad 'MSVC 未安装' }
} else { Bad 'vswhere 缺失（VS Build Tools 未安装）' }
if (Test-Path (Join-Path $cuda128 'bin\nvcc.exe')) { & (Join-Path $cuda128 'bin\nvcc.exe') -V | Select-String 'release' } else { Bad 'nvcc 12.8 缺失' }
$cm = Get-Command cmake.exe -ErrorAction SilentlyContinue
if ($cm) { Ok ('cmake ' + (& $cm.Source --version | Select-Object -First 1)) } else { Warn 'cmake 未找到（VS 里可能已装但未刷新 PATH，新开终端再试）' }
$nj = Get-Command ninja.exe -ErrorAction SilentlyContinue
if ($nj) { Ok ('ninja ' + (& $nj.Source --version)) } else { Warn 'ninja 未找到，用 uv pip install ninja' }
Write-Host ''
Ok '完成。回到 DSH 会话告诉 agent "admin setup done"，接着编译 nerfacc / gsplat / tiny-cuda-nn'
