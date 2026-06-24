@echo off
cd /d "%~dp0"

echo ========================================
echo   Harmful Content Classifier
echo   Multilingual: Chinese, English, Uyghur, Tibetan
echo ========================================
echo.

REM Input/Output paths
set ARENA_TASK=input\task.json
set ARENA_DATASET=input\dataset.jsonl
set ARENA_INPUT_DIR=input
set ARENA_OUTPUT_DIR=output

REM Model cache directory (for persistent model storage)
set MODEL_CACHE_DIR=models

REM LLM API Config
set QWEN_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
set QWEN_API_KEY=sk-987acade7d5a40c394267f7e0d04c770
set QWEN_MODEL=qwen-plus

REM Batch size (提高批处理大小以提升性能)
set ARENA_BATCH_SIZE=64

REM LLM Concurrency (baseline, auto-adjusts between MIN and MAX)
set LLM_CONCURRENCY=16
set LLM_MIN_CONCURRENCY=8
set LLM_MAX_CONCURRENCY=32

REM Create output and model cache directories if not exist
if not exist "%ARENA_OUTPUT_DIR%" mkdir "%ARENA_OUTPUT_DIR%"
if not exist "%MODEL_CACHE_DIR%" mkdir "%MODEL_CACHE_DIR%"

echo Config:
echo   Input: %ARENA_DATASET%
echo   Output: %ARENA_OUTPUT_DIR%
echo   Model Cache: %MODEL_CACHE_DIR%
echo   LLM Model: %QWEN_MODEL%
echo.

echo Processing...
echo.
python src\main.py

echo.
echo ========================================
echo Done! Results saved to: %ARENA_OUTPUT_DIR%
echo ========================================
pause