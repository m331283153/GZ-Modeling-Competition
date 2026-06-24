<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# output

## Purpose
Output directory for locally generated result files during Docker image development and smoke testing. Simulates the `/arena/output/` directory in the Agent Arena production environment.

## Key Files
| File | Description |
|------|-------------|
| `result.example.json` | Example correct output showing expected JSON result structure |

## For AI Agents

### Working In This Directory
- Result files are generated automatically by `src/main.py` when running `run-local.sh` / `run-local.ps1`
- File naming is determined by `task.json.resultFileName` or `ARENA_RESULT` environment variable
- Verify generated JSON is valid and contains all expected `sampleId` values after testing

<!-- MANUAL: -->
