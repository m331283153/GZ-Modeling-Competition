import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 设置默认环境变量
if "QWEN_API_BASE" not in os.environ or "dashscope" in os.environ.get("QWEN_API_BASE", ""):
    os.environ["QWEN_API_BASE"] = "http://10.11.204.167:1087/v1"
if "QWEN_API_KEY" not in os.environ:
    os.environ["QWEN_API_KEY"] = "rpMRMToMMtddGVIHXj2qr1AdbMBM1d4oXRk73pPYKDj6srilasIrrXl8Ln9aHe4S"
if "QWEN_MODEL" not in os.environ:
    os.environ["QWEN_MODEL"] = "Qwen3.6-27B"
if "MODEL_CACHE_DIR" not in os.environ:
    os.environ["MODEL_CACHE_DIR"] = "models"

# 导入并运行主程序
from src.main import main
sys.exit(main())