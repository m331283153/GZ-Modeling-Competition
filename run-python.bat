@echo off
REM 设置环境变量
set QWEN_API_BASE=http://10.11.204.167:1087/v1
set QWEN_API_KEY=你的API密钥
set QWEN_MODEL=你的模型名称

REM 设置输入输出路径
set INPUT_DIR=%~dp0input
set OUTPUT_DIR=%~dp0output

REM 创建输入输出目录
if not exist "%INPUT_DIR%" mkdir "%INPUT_DIR%"
if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM 运行 Python 程序
python-3.11.9-embed-amd64\python.exe src\main.py

echo 分类完成，结果保存在: %OUTPUT_DIR%
pause