<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# examples

## Purpose
Local testing fixtures for Docker image development. Provides simulated input data and expected output examples so contestants can validate their predictor logic without connecting to the Agent Arena platform.

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `input/` | Simulated Agent Arena task input package (see `input/AGENTS.md`) |
| `output/` | Generated result files from local testing (see `output/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- Test your changes by running `scripts/run-local.sh` or `scripts/run-local.ps1`
- Check `output/` for generated results after testing
- Add more test samples to `input/dataset.jsonl` for better coverage

<!-- MANUAL: -->
