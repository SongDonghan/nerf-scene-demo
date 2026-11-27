# Train + (optionally) render a turntable with the pure-PyTorch mininerf.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run-demo.ps1 -Data data\synthetic -Out outputs\demo -Render
param(
    [string]$Data = "data\synthetic",
    [string]$Out = "outputs\demo",
    [int]$Iters = 20000,
    [int]$Batch = 4096,
    [int]$Downscale = 1,
    [int]$Hidden = 128,
    [int]$Layers = 6,
    [switch]$NoBf16,
    [switch]$Render
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = "src"
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "venv missing: run scripts\setup-env.ps1 first" }

$trainArgs = @(
    "-m", "mininerf.train",
    "--data", $Data, "--out", $Out,
    "--iters", $Iters, "--batch", $Batch, "--downscale", $Downscale,
    "--hidden", $Hidden, "--layers", $Layers,
    "--log-every", "200", "--save-every", "2000"
)
if (-not $NoBf16) { $trainArgs += "--bf16" }
Write-Host "[train]" $py @trainArgs
& $py @trainArgs

if ($Render) {
    $renderArgs = @(
        "-m", "mininerf.render",
        "--ckpt", (Join-Path $Out "checkpoint.pt"),
        "--data", $Data,
        "--out", "renders\demo_orbit.mp4",
        "--frames", "120"
    )
    Write-Host "[render]" $py @renderArgs
    & $py @renderArgs
}
