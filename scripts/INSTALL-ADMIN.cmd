@echo off
REM One-click: install MSVC Build Tools + CMake + Ninja + CUDA 12.8 for nerfstudio on native Windows.
REM Run this by double-clicking, or right-click -> Run as administrator.
setlocal
cd /d "%~dp0.."
echo === nerf-scene-demo admin setup ===
net session >nul 2>&1
if errorlevel 1 (
  echo Requesting administrator rights...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
echo [admin OK] running setup-admin.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup-admin.ps1" %*
echo.
echo === finished; log above. press any key ===
pause >nul
