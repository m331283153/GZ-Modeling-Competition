param(
  [string]$ImageName = "agent-arena-contestant-demo:latest",
  [string]$OutputFile = "dist/agent-arena-contestant-demo.tar.gz"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir
$OutputPath = Join-Path $ProjectDir $OutputFile
$OutputDir = Split-Path -Parent $OutputPath

if (-not (Test-Path $OutputDir)) {
  New-Item -ItemType Directory -Path $OutputDir | Out-Null
}

docker save $ImageName -o "$OutputPath.tmp.tar"
gzip -f "$OutputPath.tmp.tar"

$GzipPath = "$OutputPath.tmp.tar.gz"
if (Test-Path $OutputPath) {
  Remove-Item -LiteralPath $OutputPath -Force
}
Move-Item -LiteralPath $GzipPath -Destination $OutputPath

Write-Host "Exported image: $OutputPath"
