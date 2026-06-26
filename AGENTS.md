<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# docker模板

## Purpose
Docker image development template for the Agent Arena competition platform. Provides a complete project skeleton for building offline batch-processing AI/ML containers that read datasets, run predictions, and output structured JSON results.

## Key Files
| File | Description |
|------|-------------|
| `Dockerfile` | Python 3.11-slim container definition with entry point |
| `README.md` | Comprehensive development guide and documentation |
| `requirements.txt` | Python package dependencies (empty by default — add your own) |
| `run.sh` | Container startup script (runs `python /app/src/main.py`) |
| `.dockerignore` | Ignore rules for Docker image build context |

## Subdirectories
| Directory | Purpose |
|-----------|---------|
| `src/` | Python source code — main entry point and predictor module (see `src/AGENTS.md`) |
| `scripts/` | Build, run, and export helper scripts for Linux and Windows (see `scripts/AGENTS.md`) |
| `examples/` | Local testing fixtures with sample input data and expected output (see `examples/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- The primary development workflow: modify `src/predictor.py` → test locally → build Docker image → export `.tar.gz`
- Add external dependencies to `requirements.txt` (e.g., PyTorch, scikit-learn, transformers)
- The Docker container reads from `/arena/input/` and writes to `/arena/output/`
- No HTTP server, no port listening — this is an offline batch processing container

### Testing Requirements
- Run locally with `scripts/run-local.sh` or `scripts/run-local.ps1`
- Verify result JSON in `examples/output/` has all required fields
- Build with `scripts/build-image.sh` / `scripts/build-image.ps1`
- Export with `scripts/export-image.sh` / `scripts/export-image.ps1`

### Common Patterns
- Modify only `src/predictor.py` for classification logic
- Use `ARENA_BATCH_SIZE` environment variable to control batch processing
- Attachments are accessed via local file paths (not HTTP URLs)

## Dependencies

### Internal
- All source files in `src/` are the application core
- `run.sh` is the Docker ENTRYPOINT that launches the application

### External
- Python 3.11 — Runtime (slim Debian base image)
- Docker — Required for building and testing the image

<!-- MANUAL: -->
