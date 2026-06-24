# Docker镜像构建 - AMD64架构版
# 支持 Ubuntu AMD64 环境

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    MODEL_CACHE_DIR=/app/models \
    HF_HUB_CACHE=/app/models/hub \
    TRANSFORMERS_CACHE=/app/models/transformers

# 安装基础构建工具
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 安装 PyTorch CPU 版本（AMD64）
RUN pip install --no-cache-dir torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cpu && \
    python3 -c "import torch; print(f'torch {torch.__version__} CPU-only OK')" && \
    rm -rf /root/.cache/pip

# 安装其他依赖（确保版本兼容）
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt && \
    pip install --no-cache-dir numpy==1.26.4 transformers==4.39.0 safetensors==0.4.1 && \
    rm -rf /root/.cache/pip && \
    find /usr/local/lib/python3.11/site-packages -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

# 复制量化后的模型（支持中、英、藏、维四种语言，~550MB）
COPY models/finetuned_quantized /app/models/fallback_model/finetuned

# 复制源代码
COPY src/predictor.py /app/src/predictor.py
COPY src/main.py /app/src/main.py

COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

ENTRYPOINT ["/app/run.sh"]