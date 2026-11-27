@echo off
call "D:\Document\Github\nerf-scene-demo\scripts\_env.bat"
cd /d D:\Document\Github\nerf-scene-demo
echo [env] CUDA_HOME=%CUDA_HOME%
".venv\Scripts\python.exe" -u "D:\Document\Github\nerf-scene-demo\scripts\build-nerfacc-manual.py"
echo === rc=%ERRORLEVEL% ===