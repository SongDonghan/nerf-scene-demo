$ErrorActionPreference = 'Continue'
$ROOT = 'D:\Document\Github\nerf-scene-demo'
$CUDA = Join-Path $ROOT 'tools\cuda-12.8'
$vcvars = Join-Path $ROOT 'tools\VS2022\VC\Auxiliary\Build\vcvars64.bat'
$tmp = Join-Path $ROOT 'tools\_cudacheck'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$cu = Join-Path $tmp 'add.cu'
Set-Content -Path $cu -Value 'extern "C" __global__ void addk(float* a) { int i = threadIdx.x; a[i] = a[i] + 1.0f; }' -Encoding ascii
$bat = Join-Path $tmp 'run.bat'
$bl = @(
  ('call "' + $vcvars + '" >nul'),
  ('set CUDA_PATH=' + $CUDA),
  ('set CUDA_HOME=' + $CUDA),
  ('set PATH=' + $CUDA + '\bin;' + $CUDA + '\nvvm\bin;%PATH%'),
  'echo --- nvcc --version ---',
  'nvcc --version',
  'echo --- compile test ---',
  ('cd /d "' + $tmp + '"'),
  'nvcc -arch=sm_120 -c add.cu -o add.obj',
  'echo rc=%ERRORLEVEL%',
  'dir /b add.obj'
)
Set-Content -Path $bat -Value $bl -Encoding ascii
$out = cmd.exe /c $bat 2>&1 | Out-String
Write-Output $out