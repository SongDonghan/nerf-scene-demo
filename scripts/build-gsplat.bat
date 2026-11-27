@echo off
call "D:\Document\Github\nerf-scene-demo\scripts\_env.bat"
set MAX_JOBS=4
echo === building gsplat 1.4.0 ===
uv pip install --python ".venv\Scripts\python.exe" --no-build-isolation --no-cache "gsplat==1.4.0"
echo === rc=%ERRORLEVEL% ===
".venv\Scripts\python.exe" -c "import gsplat; print('gsplat', gsplat.__version__)"