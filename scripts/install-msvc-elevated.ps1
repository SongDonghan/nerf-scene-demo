$ErrorActionPreference = 'Continue'
$root = 'D:\Document\Github\nerf-scene-demo'
$log  = Join-Path $root 'tools\msvc-install.log'
$id = [Security.Principal.WindowsIdentity]::GetCurrent()
$admin = (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Start-Process powershell -Verb RunAs -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',$PSCommandPath) -Wait -WindowStyle Hidden; exit 0 }

"[elevated] start $(Get-Date -Format o)" | Out-File -FilePath $log -Encoding utf8
$exe = Join-Path $root 'tools\vs_BuildTools.exe'
$installPath = Join-Path $root 'tools\VS2022'
$argList = @('--quiet','--wait','--norestart','--nocache','--add','Microsoft.VisualStudio.Workload.VCTools','--includeRecommended','--installPath',$installPath)
"[run] $exe $($argList -join ' ')" | Out-File -Append -FilePath $log -Encoding utf8
$p = Start-Process -FilePath $exe -ArgumentList $argList -PassThru -WindowStyle Hidden
"[pid] $($p.Id)" | Out-File -Append -FilePath $log -Encoding utf8
# watchdog: log exit code when it finishes
$w = Start-Job -ScriptBlock { param($pid_, $log_) while (Get-Process -Id $pid_ -ErrorAction SilentlyContinue) { Start-Sleep 10 }; "[exited] $(Get-Date -Format o)" | Add-Content $log_ } -ArgumentList $p.Id, $log
Start-Sleep -Seconds 3
"[spawned] installer running pid=$($p.Id)" | Out-File -Append -FilePath $log -Encoding utf8
exit 0
