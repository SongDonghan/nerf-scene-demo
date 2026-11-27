$ErrorActionPreference = 'Continue'
$vs = 'D:\Document\Github\nerf-scene-demo\tools\VS2022'
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
Write-Output ('vcvars exists: ' + (Test-Path $vcvars))

$tmp = 'D:\Document\Github\nerf-scene-demo\tools\_sdkcheck'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Set-Content -Path (Join-Path $tmp 't.c') -Value '#include <stdio.h>' -Encoding ascii
Add-Content -Path (Join-Path $tmp 't.c') -Value 'int main(void){printf("hi");return 0;}'

Write-Output '=== run vcvars64 then cl ==='
$bat = Join-Path $tmp 'run.bat'
$bl = @(
  ('call "' + $vcvars + '"'),
  'echo ---INCLUDE---',
  'echo %INCLUDE%',
  'echo ---LIB---',
  'echo %LIB%',
  ('cd /d "' + $tmp + '"'),
  'cl /nologo t.c'
)
Set-Content -Path $bat -Value $bl -Encoding ascii
$out = cmd.exe /c $bat 2>&1 | Out-String
Write-Output $out

Write-Output '=== Windows Kits Include dir ==='
$inc = 'C:\Program Files (x86)\Windows Kits\10\Include'
if (Test-Path $inc) { Get-ChildItem $inc | ForEach-Object { Write-Output ('  ' + $_.Name) } } else { Write-Output '  MISSING Include dir' }

Write-Output '=== Windows Kits Lib dir ==='
$lib = 'C:\Program Files (x86)\Windows Kits\10\Lib'
if (Test-Path $lib) { Get-ChildItem $lib | ForEach-Object { Write-Output ('  ' + $_.Name) } } else { Write-Output '  MISSING Lib dir' }
