<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# scripts

## Purpose
Shell and PowerShell scripts for building, running, and exporting the Docker image. Provides cross-platform (Linux/macOS/Windows) tooling for the complete development workflow.

## Key Files
| File | Description |
|------|-------------|
| `build-image.sh` | Linux/macOS script to build Docker image |
| `build-image.ps1` | Windows PowerShell script to build Docker image |
| `export-image.sh` | Linux/macOS script to export built image to `.tar.gz` |
| `export-image.ps1` | Windows PowerShell script to export built image to `.tar.gz` |
| `run-local.sh` | Linux/macOS script to run the Docker container locally with test data |
| `run-local.ps1` | Windows PowerShell script to run the Docker container locally with test data |

## For AI Agents

### Working In This Directory
- All `.sh` scripts work on Linux, macOS, and Git Bash on Windows
- All `.ps1` scripts require PowerShell (Windows or PowerShell Core on Linux/macOS)
- `.sh` and `.ps1` variants perform the same operations — pick the right one for your platform

### Testing Requirements
- Verify Docker is installed before running any script
- Run `build-image.sh`/`build-image.ps1` before `run-local.sh`/`run-local.ps1`

### Common Patterns
- Scripts support custom image names and platform architecture parameters
- `build-image.ps1` supports `-ImageName` and `-Platform` parameters
- `export-image.ps1` supports `-ImageName` and `-OutputFile` parameters

<!-- MANUAL: -->
