#!/bin/sh
set -eu

IMAGE_NAME="${1:-agent-arena-contestant-demo:latest}"
PLATFORM="${2:-}"
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

if [ -n "$PLATFORM" ]; then
  docker build --platform "$PLATFORM" -t "$IMAGE_NAME" "$PROJECT_DIR"
else
  docker build -t "$IMAGE_NAME" "$PROJECT_DIR"
fi

echo "Built image: $IMAGE_NAME"
if [ -n "$PLATFORM" ]; then
  echo "Platform: $PLATFORM"
fi
