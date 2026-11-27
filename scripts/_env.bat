@echo off
chcp 936 >nul
call "D:\Document\Github\nerf-scene-demo\tools\VS2022\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set ROOT=D:\Document\Github\nerf-scene-demo
set CUDA_HOME=%ROOT%\tools\cuda-12.8
set CUDA_PATH=%CUDA_HOME%
set PATH=%ROOT%\.venv\Scripts;%CUDA_HOME%\bin;%CUDA_HOME%\nvvm\bin;%PATH%
set TORCH_CUDA_ARCHITECTURES=120
set DISTUTILS_USE_SDK=1
set MSSdk=1
set MAX_JOBS=6
set TORCH_EXTENSIONS_DIR=%ROOT%\.torch-extensions
set UV_CACHE_DIR=D:/Document/Github/nerf-scene-demo/.uv-cache
set UV_LINK_MODE=copy
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set VSLANG=1033
if not exist "%ROOT%\.tmp" mkdir "%ROOT%\.tmp"
set TEMP=%ROOT%\.tmp
set TMP=%ROOT%\.tmp
set TMPDIR=%ROOT%\.tmp
cd /d %ROOT%
