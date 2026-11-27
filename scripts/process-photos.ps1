# Turn a folder of photos (or a video) into a nerfstudio-format dataset with COLMAP.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\process-photos.ps1 -Images D:\nerf-data\my_scene
#   powershell -ExecutionPolicy Bypass -File scripts\process-photos.ps1 -Video D:\nerf-data\my_scene.mp4
param(
    [string]$Images = "",
    [string]$Video = "",
    [string]$Out = "data\scene",
    [int]$Frames = 120
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# COLMAP 4.x renamed several 3.x options; the shim maps them back so nerfstudio works unchanged.
$env:PATH = (Join-Path $root "tools\colmap-shim") + ";" + (Join-Path $root "tools\colmap\bin") + ";" + $env:PATH
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$ns = Join-Path $root ".venv\Scripts\ns-process-data.exe"
if (-not (Test-Path $ns)) { throw "ns-process-data missing: nerfstudio is not installed in .venv" }

if ($Images -ne "") {
    & $ns images --data $Images --output-dir $Out --num-downscales 2 --matching-method exhaustive
} elseif ($Video -ne "") {
    & $ns video --data $Video --output-dir $Out --num-frames-target $Frames --num-downscales 2 --matching-method exhaustive
} else {
    throw "pass -Images <folder> or -Video <file>"
}

$tf = Join-Path $Out "transforms.json"
if (Test-Path $tf) {
    Write-Host "[ok] dataset ready:" $tf
    Write-Host "[next] powershell -ExecutionPolicy Bypass -File scripts\run-demo.ps1 -Data $Out -Render"
} else {
    Write-Host "[fail] no transforms.json - check the COLMAP registration rate above"
}
