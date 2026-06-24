param(
  [string]$ImageName = "agent-arena-contestant-demo:latest",
  [int]$BatchSize = 1
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir
$InputDir = Join-Path $ProjectDir "examples/input"
$OutputDir = Join-Path $ProjectDir "examples/output"

if (-not (Test-Path $OutputDir)) {
  New-Item -ItemType Directory -Path $OutputDir | Out-Null
}
Get-ChildItem -Path $OutputDir -Filter "result-*.json" -File -ErrorAction SilentlyContinue |
  Remove-Item -Force
$LegacyResultFile = Join-Path $OutputDir "result.json"
if (Test-Path -LiteralPath $LegacyResultFile) {
  Remove-Item -LiteralPath $LegacyResultFile -Force
}

docker run --rm `
  --name agent-arena-contestant-demo-local `
  -e ARENA_TASK=/arena/input/task.json `
  -e ARENA_DATASET=/arena/input/dataset.jsonl `
  -e ARENA_INPUT_DIR=/arena/input `
  -e ARENA_OUTPUT_DIR=/arena/output `
  -e ARENA_BATCH_SIZE=$BatchSize `
  -v "${InputDir}:/arena/input:ro" `
  -v "${OutputDir}:/arena/output:rw" `
  $ImageName

Write-Host "Local result:"
$ResultFile = Get-ChildItem -Path $OutputDir -Filter "result-*.json" -File | Select-Object -First 1
Get-Content -Path $ResultFile.FullName
