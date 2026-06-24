#!/bin/sh
set -eu

IMAGE_NAME="${1:-agent-arena-contestant-demo:latest}"
OUTPUT_FILE="${2:-dist/agent-arena-contestant-demo.tar.gz}"
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"
mkdir -p "$(dirname "$OUTPUT_FILE")"

docker save "$IMAGE_NAME" | gzip > "$OUTPUT_FILE"

echo "Exported image: $OUTPUT_FILE"
