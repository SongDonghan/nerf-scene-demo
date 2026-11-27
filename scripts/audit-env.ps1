$ErrorActionPreference = 'Continue'
$root = 'D:\Document\Github\nerf-scene-demo'
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'

function Probe($label, $sb) {
    try { $v = & $sb 2>&1 | Out-String; $v = ($v -split "`n" | Where-Object { $_.Trim() -ne '' } | Select-Object -First 2) -join ' '; Write-Output ("[OK]   {0}: {1}" -f $label, $v.Trim()) }
    catch { Write-Output ("[MISS] {0}" -f $label) }
}

Write-Output '=== python packages ==='
& $py -c "import torch,sys;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available(),'cap',torch.cuda.get_device_capability(0))"
& $py -c "import importlib;[print(m, 'ok' if importlib.util.find_spec(m) else 'MISSING') for m in ['nerfstudio','tinycudann','nerfacc','gsplat','cv2','rawpy','imageio','PIL','numpy']]"
Write-Output '=== cli ==='
& $py -m mininerf.train --help 2>&1 | Select-Object -First 1
Write-Output ('ns-process-data: ' + (Test-Path (Join-Path $root '.venv\Scripts\ns-process-data.exe')))
Write-Output ('ns-train: ' + (Test-Path (Join-Path $root '.venv\Scripts\ns-train.exe')))
Write-Output '=== native tools ==='
$tools = @{
  'colmap' = (Join-Path $root 'tools\colmap\bin\colmap.exe')
  'colmap-shim' = (Join-Path $root 'tools\colmap-shim\colmap.cmd')
  'brush' = (Join-Path $root 'tools\brush\brush_app.exe')
  'cl.exe' = (Get-ChildItem (Join-Path $root 'tools\VS2022') -Recurse -Filter cl.exe -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
  'cmake' = (Get-Command cmake -ErrorAction SilentlyContinue).Source
  'ninja' = (Get-Command ninja -ErrorAction SilentlyContinue).Source
  'nvcc' = (Get-Command nvcc -ErrorAction SilentlyContinue).Source
  'ffmpeg' = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
}
foreach ($k in $tools.Keys) { if ($tools[$k]) { Write-Output ("[OK]   {0}: {1}" -f $k, $tools[$k]) } else { Write-Output ("[MISS] {0}" -f $k) } }
if ($tools['nvcc']) { & $tools['nvcc'] -V 2>&1 | Select-String 'release' | Select-Object -First 1 | ForEach-Object { Write-Output ('       ' + $_.ToString().Trim()) } }
Write-Output '=== disk ==='
Get-PSDrive C, D | ForEach-Object { Write-Output ("{0}: free {1:N1} GB" -f $_.Name, ($_.Free/1GB)) }
Write-Output '=== data / outputs ==='
Get-ChildItem (Join-Path $root 'data') -Directory -ErrorAction SilentlyContinue | ForEach-Object { Write-Output ('data/' + $_.Name) }
Get-ChildItem (Join-Path $root 'outputs') -Directory -ErrorAction SilentlyContinue | ForEach-Object { Write-Output ('outputs/' + $_.Name) }
