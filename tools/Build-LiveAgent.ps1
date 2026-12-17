param(
    [string]$OutputDirectory = $PSScriptRoot,
    [switch]$OfflineTests
)
$ErrorActionPreference = 'Stop'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$arguments = @('/nologo', '/platform:x64', '/optimize+', '/r:System.Web.Extensions.dll', '/r:System.Windows.Forms.dll')
$sources = @((Join-Path $PSScriptRoot 'UmxLiveShowAgent.cs'), (Join-Path $PSScriptRoot 'XSchedule.cs'), (Join-Path $PSScriptRoot 'DownlightClock.cs'))
if ($OfflineTests) {
    $sources += Join-Path $PSScriptRoot '..\tests\XScheduleSmoke.cs'
    $arguments += @('/target:exe', '/define:XS_OFFLINE', '/main:UmxLiveShowAgent.XScheduleSmoke')
    $name = 'XScheduleSmoke.exe'
} else {
    $arguments += '/target:winexe'
    $name = 'UmxLiveShowAgent.exe'
}
$out = Join-Path $OutputDirectory $name
if (-not (Test-Path -LiteralPath $OutputDirectory)) {
    New-Item -ItemType Directory -Path $OutputDirectory -ErrorAction Stop | Out-Null
}
& $compiler @arguments "/out:$out" @sources
if ($LASTEXITCODE -ne 0) { throw "Live Agent build failed ($LASTEXITCODE)" }
Get-FileHash -Algorithm SHA256 -LiteralPath $out
