<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# src

## Purpose
Python source code for the Agent Arena Docker image. Contains the main entry point that orchestrates dataset reading, batch prediction, and result writing, along with the predictor module that contestants modify to implement their classification logic.

## Key Files
| File | Description |
|------|-------------|
| `main.py` | Container entry point — reads dataset JSONL, resolves attachments, calls `predict_batch`, writes result JSON |
| `predictor.py` | Contestant-facing prediction module — implement `predict()` or `predict_batch()` for the classification model |

## For AI Agents

### Working In This Directory
- **Modify `predictor.py`** to implement the classification model — this is the primary file contestants change
- **Do NOT modify `main.py`** unless you need to change the batch processing pipeline
- `main.py` reads environment variables: `ARENA_TASK`, `ARENA_DATASET`, `ARENA_INPUT_DIR`, `ARENA_OUTPUT_DIR`, `ARENA_BATCH_SIZE`, `ARENA_RESULT`
- The container runs `run.sh` which executes `python /app/src/main.py`

### Testing Requirements
- Test locally with `scripts/run-local.sh`/`scripts/run-local.ps1` before building Docker image
- Verify result JSON covers all samples and has correct structure

### Common Patterns
- `predict(sample, attachment_paths)` returns a single answer string per sample
- `predict_batch(batch)` can be overridden for GPU batch inference
- Results must include every `sampleId` from the dataset exactly once

## Dependencies

### Internal
- `predictor.py` depends on `main.py` for the batch processing orchestration

### External
- Python 3.11 — Runtime environment (defined in Dockerfile)
- Standard library only: `json`, `os`, `sys`, `pathlib`, `typing` (no external deps in template)

<!-- MANUAL: -->
