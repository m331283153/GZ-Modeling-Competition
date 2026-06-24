#!/bin/sh
set -eu

IMAGE_NAME="${1:-agent-arena-contestant-demo:latest}"
ARENA_BATCH_SIZE="${ARENA_BATCH_SIZE:-1}"
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

mkdir -p "$PROJECT_DIR/examples/output"
rm -f "$PROJECT_DIR/examples/output/result.json"
rm -f "$PROJECT_DIR/examples/output"/result-*.json

docker run --rm \
  --name agent-arena-contestant-demo-local \
  -e ARENA_TASK=/arena/input/task.json \
  -e ARENA_DATASET=/arena/input/dataset.jsonl \
  -e ARENA_INPUT_DIR=/arena/input \
  -e ARENA_OUTPUT_DIR=/arena/output \
  -e ARENA_BATCH_SIZE="$ARENA_BATCH_SIZE" \
  -v "$PROJECT_DIR/examples/input:/arena/input:ro" \
  -v "$PROJECT_DIR/examples/output:/arena/output:rw" \
  "$IMAGE_NAME"

echo "Local result:"
RESULT_FILE="$(find "$PROJECT_DIR/examples/output" -maxdepth 1 -type f -name 'result-*.json' | head -n 1)"
cat "$RESULT_FILE"
