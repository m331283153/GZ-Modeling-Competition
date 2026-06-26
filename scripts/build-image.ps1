param(
  [string]$ImageName = "agent-arena-contestant-demo:latest",
  [string]$Platform = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

if ([string]::IsNullOrWhiteSpace($Platform)) {
  docker build -t $ImageName $ProjectDir
} else {
  docker build --platform $Platform -t $ImageName $ProjectDir
}

Write-Host "Built image: $ImageName"
if (-not [string]::IsNullOrWhiteSpace($Platform)) {
  Write-Host "Platform: $Platform"
}
