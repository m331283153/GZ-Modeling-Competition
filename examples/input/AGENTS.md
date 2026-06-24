<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# input

## Purpose
Simulated Agent Arena task input package for local Docker testing. Contains task metadata, dataset samples, and attachment files that mimic the production `/arena/input/` mount structure.

## Key Files
| File | Description |
|------|-------------|
| `task.json` | Task metadata (attemptId, resultFileName, workId, etc.) |
| `dataset.jsonl` | Sample dataset in JSONL format with test questions |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `files/` | Simulated attachment files directory (see `files/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- Modify `dataset.jsonl` to add or change test samples for local validation
- Modify `task.json` to test different result file naming scenarios
- This directory maps to `ARENA_INPUT_DIR` in the Docker environment

### Common Patterns
- Each line in `dataset.jsonl` is a JSON object with `sampleId`, `question`, `attachments`, etc.
- Attachments use relative paths like `files/sample-001/1_sample.txt`

<!-- MANUAL: -->
