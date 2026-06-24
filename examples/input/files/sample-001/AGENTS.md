<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-06-14 | Updated: 2026-06-14 -->

# sample-001

## Purpose
Sample attachment data directory for local smoke testing. Contains a single text file used as a simulated attachment to validate the Docker image's attachment processing pipeline.

## Key Files
| File | Description |
|------|-------------|
| `1_sample.txt` | Sample attachment text file used as input for local testing |

## For AI Agents

### Working In This Directory
- This is test fixture data, not production input
- Adding more sample files here helps validate attachment path resolution in `main.py`

### Common Patterns
- Attachments are referenced by `attachments[].url` in the dataset as `files/sample-001/1_sample.txt`

<!-- MANUAL: -->
