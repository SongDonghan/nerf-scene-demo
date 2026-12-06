# 人体系环境（Anny / warp / Blender-MPFB2）—— 用前先 dot-source：
#   . ./scripts/anny-env.ps1
$root = Split-Path -Parent $PSScriptRoot
$env:ANNY_CACHE_DIR = Join-Path $root ".tools/anny-cache"
$env:WARP_CACHE_PATH = Join-Path $root ".tools/warp-cache"
$env:BLENDER_USER_RESOURCES = Join-Path $root ".tools/blender-user"
$env:BLENDER_EXE = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
foreach ($d in @($env:ANNY_CACHE_DIR, $env:WARP_CACHE_PATH, $env:BLENDER_USER_RESOURCES)) {
  if (-not (Test-Path $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
}
Write-Host "ANNY_CACHE_DIR        = $env:ANNY_CACHE_DIR"
Write-Host "WARP_CACHE_PATH       = $env:WARP_CACHE_PATH"
Write-Host "BLENDER_USER_RESOURCES= $env:BLENDER_USER_RESOURCES"
Write-Host "python                = $root\.venv\Scripts\python.exe"
