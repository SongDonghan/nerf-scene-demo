# 启动 Streamlit 训练控制台
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root
$streamlit = Join-Path $root '.venv\Scripts\streamlit.exe'
if (-not (Test-Path $streamlit)) {
    Write-Host '缺少 streamlit，先执行：uv pip install streamlit' -ForegroundColor Yellow
    exit 1
}
Write-Host "控制台地址： http://localhost:8501" -ForegroundColor Cyan
& $streamlit run (Join-Path $root 'scripts\ns-gui.py') --server.port 8501 --server.headless true --browser.gatherUsageStats false
