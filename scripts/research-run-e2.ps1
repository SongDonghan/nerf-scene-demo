<#
.SYNOPSIS
  覆盖度曲线（E2）：对 data\subsets\sweep_XX 逐个训练 splatfacto，再用统一 120 视角网格评测。

.DESCRIPTION
  每一步都只是转调现成脚本，失败不会中断后续：
    训练  -> scripts\ns-run.py --model splatfacto --all-frames（进度条 + status.json）
    评测  -> scripts\research-cross-eval.py --eval-data data\eval_grid_120 --ceiling --no-lpips
  结果写 results\cross_sweep_XX.json，日志写 logs\e2_XX.log。

.EXAMPLE
  pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\research-run-e2.ps1
  pwsh -NoProfile -ExecutionPolicy Bypass -File .\scripts\research-run-e2.ps1 -Ks 6,15 -Iters 3000 -SkipTrain
#>
param(
    [int[]]$Ks = @(6, 10, 15, 20, 25, 30),
    [int]$Iters = 7000,
    [switch]$SkipTrain,
    [switch]$SkipEval
)

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path (Join-Path $root "logs") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $root "results") | Out-Null
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$summary = @()
foreach ($k in $Ks) {
    $tag = "{0:D2}" -f $k
    $data = Join-Path $root "data\subsets\sweep_$tag"
    $log = Join-Path $root "logs\e2_$tag.log"
    if (-not (Test-Path (Join-Path $data "transforms.json"))) {
        Write-Host "[跳过] 缺少子集：$data" -ForegroundColor Yellow
        continue
    }
    Write-Host ""
    Write-Host "=== k=$k  ($data)" -ForegroundColor Cyan

    if (-not $SkipTrain) {
        Write-Host "[训练] splatfacto $Iters 迭代，日志 $log"
        & $py "scripts\ns-run.py" --model splatfacto --data $data --iters $Iters `
            --experiment-name "sweep-$tag" `
            --extra=--pipeline.model.num-downscales --extra=0 `
            --all-frames 2>&1 | Tee-Object -FilePath $log
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[失败] 训练退出码 $LASTEXITCODE，继续下一个" -ForegroundColor Red
            $summary += [pscustomobject]@{ k = $k; stage = "train"; code = $LASTEXITCODE }
            continue
        }
    }

    if ($SkipEval) { continue }

    $expDir = Join-Path $root "outputs\ns\sweep-$tag"
    $cfg = Get-ChildItem -Path $expDir -Recurse -Filter "config.yml" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $cfg) {
        Write-Host "[跳过] 找不到 $expDir 下的 config.yml" -ForegroundColor Yellow
        $summary += [pscustomobject]@{ k = $k; stage = "eval"; code = "no config" }
        continue
    }

    $out = Join-Path $root "results\cross_sweep_$tag.json"
    Write-Host "[评测] $($cfg.FullName)"
    & $py "scripts\research-cross-eval.py" `
        --load-config $cfg.FullName `
        --eval-data "data\eval_grid_120" `
        --out $out `
        --train-meta (Join-Path $data "_coverage.json") `
        --ceiling --no-lpips 2>&1 | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host "[失败] 评测退出码 $code" -ForegroundColor Red
        $summary += [pscustomobject]@{ k = $k; stage = "eval"; code = $code }
    } else {
        $summary += [pscustomobject]@{ k = $k; stage = "ok"; code = 0; json = $out }
    }
}

Write-Host ""
Write-Host "=== 汇总" -ForegroundColor Cyan
$summary | Format-Table -AutoSize
Write-Host "逐次结果在 results\cross_sweep_XX.json；用 scripts\research-report.py（待写）可汇总成表。"
