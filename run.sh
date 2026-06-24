#!/bin/sh
set -eu

# Ensure model cache directory exists and has proper permissions
if [ -n "${MODEL_CACHE_DIR:-}" ]; then
    mkdir -p "${MODEL_CACHE_DIR}"
    chmod -R 755 "${MODEL_CACHE_DIR}"
    echo "[Setup] Model cache directory: ${MODEL_CACHE_DIR}"
fi

# Run the main program
python /app/src/main.py
