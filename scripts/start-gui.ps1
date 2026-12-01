# 启动训练控制台（零依赖本地网页服务，替代旧的 Streamlit 版）
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root

$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    Write-Host '缺少 .venv，先按 README 建环境' -ForegroundColor Yellow
    exit 1
}
$port = 8501
Write-Host ""
Write-Host "  控制台地址： http://127.0.0.1:$port" -ForegroundColor Cyan
Write-Host "  训练在独立进程里跑，关掉浏览器标签页不会中断训练。" -ForegroundColor DarkGray
Write-Host ""
& $py (Join-Path $root 'scripts\ns-gui.py') --port $port
