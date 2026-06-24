<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# files

## Purpose
Container directory for sample attachment files used in local Docker testing. Mirrors the `/arena/input/files/` structure that Agent Arena provides during production evaluation.

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `sample-001/` | Sample attachment data (see `sample-001/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- This directory is mounted at `/arena/input/files/` in production
- File paths are resolved relative to `ARENA_INPUT_DIR` in `main.py`

<!-- MANUAL: -->
