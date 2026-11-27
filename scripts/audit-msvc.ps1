$ErrorActionPreference = 'Continue'
Write-Output '=== VS2022 install dir top level ==='
$vs = 'D:\Document\Github\nerf-scene-demo\tools\VS2022'
if (Test-Path $vs) { Get-ChildItem $vs | ForEach-Object { Write-Output ('  ' + $_.Name) } } else { Write-Output '  MISSING' }

Write-Output '=== SDK-looking dirs inside VS install ==='
Get-ChildItem $vs -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'SDK|Kits' } | ForEach-Object { Write-Output ('  ' + $_.FullName) }
if (Test-Path (Join-Path $vs 'SDK')) {
    Get-ChildItem (Join-Path $vs 'SDK') | ForEach-Object { Write-Output ('  SDK/' + $_.Name) }
}

Write-Output '=== Windows Kits registry ==='
foreach ($k in @('HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots','HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots')) {
    if (Test-Path $k) {
        $p = Get-ItemProperty $k
        foreach ($n in $p.PSObject.Properties) {
            if ($n.Name -match 'KitsRoot|WindowsSdkVersion|SDKVersion') { Write-Output ('  ' + $k + ' :: ' + $n.Name + ' = ' + $n.Value) }
        }
    } else { Write-Output ('  absent: ' + $k) }
}

Write-Output '=== Windows Kits dirs on disk ==='
foreach ($d in @('C:\Program Files (x86)\Windows Kits\10','C:\Program Files\Windows Kits\10')) {
    if (Test-Path $d) { Write-Output ('  EXISTS ' + $d) } else { Write-Output ('  missing ' + $d) }
}

Write-Output '=== MSVC toolset ==='
$msvc = Get-ChildItem (Join-Path $vs 'VC\Tools\MSVC') -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if ($msvc) {
    Write-Output ('  version: ' + $msvc.Name)
    foreach ($sub in @('bin\Hostx64\x64\cl.exe','include\vcruntime.h','lib\x64\libcmt.lib')) {
        $p = Join-Path $msvc.FullName $sub
        if (Test-Path $p) { Write-Output ('  OK   ' + $sub) } else { Write-Output ('  MISS ' + $sub) }
    }
} else { Write-Output '  no MSVC toolset dir' }

Write-Output '=== try compile a trivial C file ==='
$tmp = 'D:\Document\Github\nerf-scene-demo\tools\_sdkcheck'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Set-Content -Path (Join-Path $tmp 't.c') -Value '#include <stdio.h>' -Encoding ascii
Add-Content -Path (Join-Path $tmp 't.c') -Value 'int main(void){printf("hi\n");return 0;}'
if ($msvc) {
    $cl = Join-Path $msvc.FullName 'bin\Hostx64\x64\cl.exe'
    Push-Location $tmp
    $out = & $cl /nologo t.c 2>&1 | Out-String
    Pop-Location
    Write-Output ($out.Trim() -split "`n" | Select-Object -First 6 | Out-String)
} else { Write-Output '  skipped' }
