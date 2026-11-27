@echo off
call "%~dp0_env.bat" >nul 2>&1
set TCNN_CUDA_ARCHITECTURES=120
set TORCH_CUDA_ARCH_LIST=12.0
set NVCC_FLAGS=-Xcompiler /permissive- -Xcompiler /wd4819 -Xcompiler /bigobj
echo === building tiny-cuda-nn (encodings only, --no-networks) ===
echo ROOT=%ROOT%
echo TEMP=%TEMP%
pushd "%ROOT%\tools\src\tiny-cuda-nn\bindings\torch"
"%ROOT%\.venv\Scripts\python.exe" setup.py bdist_wheel --no-networks --dist-dir "%ROOT%\tools\wheels"
set RC=%ERRORLEVEL%
popd
echo === setup_rc=%RC% ===
exit /b %RC%
