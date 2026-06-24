# 违法有害信息智能分类 — Docker 镜像使用说明

## 项目简介

本项目实现 7 类违法有害信息的**多语言文本分类**，支持中文、英语、维吾尔语、藏语等 100+ 种语言，基于《公安机关网安部门网络信息安全全流程执法工作规范》分类标准：

| ID | 类别 | 说明 |
|:--:|------|------|
| 1 | 涉警 | 冒充警察/造谣攻击警察执法/干扰办案 |
| 2 | 邪教迷信 | 破坏宗教政策/宣扬邪教/非法传教 |
| 3 | 社会稳定 | 煽动非法集会/游行/示威 |
| 4 | 民族 | 民族仇恨/歧视/破坏民族团结 |
| 5 | 危安 | 危害国家安全/煽动颠覆/分裂 |
| 6 | 警务秘密 | 泄露警务工作秘密 |
| 7 | 恐怖极端 | 宣扬恐怖主义/极端主义 |

## 技术架构

```
LLM API (gemma4-31B)  →  主分类器（带 few-shot + 优先级规则）
    ↓ API 不可用时
Multilingual Model (xlm-roberta-base)  →  本地兜底（100+ 语言支持）
    ↓ 模型不可用时
规则关键词匹配  →  最后防线（7 类 70+ 关键词）
    ↓ 全失败
默认 "3" (社会稳定)
```

### 模型

- **LLM**: 通过 OpenAI 兼容 API 调用，默认 `gemma4-31B`
- **Multilingual Model**: `xlm-roberta-base`，支持 100+ 种语言（包括中文、英语、维语、藏语）
- **模型下载**: 首次运行自动从 HuggingFace Hub 下载，后续本地缓存

## 镜像版本

| Tag | 大小 | 说明 |
|------|------|------|
| `harmful-classifier:3.0` | ~600MB | 多语言版本，< 1GB ✅ |

> 镜像大小 < 1GB 符合规范，模型首次运行自动下载。

## 环境变量

| 变量 | 必填 | 说明 |
|------|:----:|------|
| `QWEN_API_BASE` | ✅ | LLM API 地址（如 `http://api.example.com/v1`）|
| `QWEN_API_KEY` | ✅ | LLM API 密钥（如 `sk-xxx`）|
| `QWEN_MODEL` | ❌ | 模型名，默认 `gemma4-31B` |
| `FRAUD_ENABLE_LLM` | ❌ | 是否启用 LLM，`1`（默认）/ `0` |
| `FRAUD_ENABLE_MODEL` | ❌ | 是否启用多语言模型，`1`（默认）/ `0` |
| `FRAUD_ENABLE_RULES` | ❌ | 是否启用规则，`1`（默认）/ `0` |
| `LLM_TIMEOUT` | ❌ | LLM 超时（秒），默认 60 |
| `MODEL_CACHE_DIR` | ❌ | 模型缓存目录，默认 `/app/models` |

## 运行命令

### 1. 在线模式（推荐：LLM API + 多语言模型兜底）

```bash
docker run --rm \
  -e QWEN_API_BASE=http://your-api:8000/v1 \
  -e QWEN_API_KEY=sk-your-key \
  -e QWEN_MODEL=gemma4-31B \
  -v /arena/input:/arena/input:ro \
  -v /arena/output:/arena/output:rw \
  -v /path/to/models:/app/models:rw \
  harmful-classifier:3.0
```

> 注意：挂载 `/app/models` 目录实现模型持久化，避免重复下载

### 2. 离线模式（无 API，纯多语言模型 + 规则）

```bash
docker run --rm \
  -e FRAUD_ENABLE_LLM=0 \
  -v /arena/input:/arena/input:ro \
  -v /arena/output:/arena/output:rw \
  -v /path/to/models:/app/models:rw \
  harmful-classifier:3.0
```

### 3. 自定义 batch 大小

```bash
docker run --rm \
  -e QWEN_API_BASE=http://your-api:8000/v1 \
  -e QWEN_API_KEY=sk-your-key \
  -e ARENA_BATCH_SIZE=8 \
  -v /arena/input:/arena/input:ro \
  -v /arena/output:/arena/output:rw \
  -v /path/to/models:/app/models:rw \
  harmful-classifier:3.0
```

## 输入输出

### 输入格式（`/arena/input/dataset.jsonl`）

每行一个 JSON 对象：
```json
{"sampleId": "sample-001", "question": "要分类的文本内容"}
```

### 输出格式（`/arena/output/result-*.json`）

```json
{
  "workId": "work-demo",
  "attemptId": "attempt-demo",
  "results": [
    {"sampleId": "sample-001", "answer": "3"}
  ]
}
```

`answer` 字段为类别 ID（"1"-"7"）。

## 镜像加载

```bash
# 从 tar.gz 加载
docker load -i harmful-classifier-2.0-linux-amd64.tar.gz

# 验证
docker images | grep harmful-classifier
```

## 项目结构

```
docker模板/
├── Dockerfile              # 镜像构建文件（torch CPU-only + transformers）
├── requirements.txt        # Python 依赖
├── run.sh                  # 容器启动脚本
├── .dockerignore           # 排除 AI 工具痕迹
├── src/
│   ├── main.py             # 模板主程序（未修改）
│   └── predictor.py        # 分类主逻辑（LLM + Multilingual Model + Rules）
├── examples/               # 本地测试用例
└── USAGE.md                # 本文件
```

## 模型下载

首次运行时，系统会自动从 HuggingFace Hub 下载 `xlm-roberta-base` 模型（约 270MB）。

### 预下载模型（可选）

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('xlm-roberta-base', cache_dir='./models')"
```

### 模型缓存位置

- **Docker 环境**: `/app/models/xlm-roberta-base/`
- **本地环境**: 由 `MODEL_CACHE_DIR` 环境变量指定（默认 `./models`）

## 支持的语言

系统支持 100+ 种语言，包括：

| 语言 | 支持情况 |
|---|---|
| 中文 | ✅ |
| 英语 | ✅ |
| 维吾尔语 | ✅ |
| 藏语 | ✅ |
| 其他 96+ 语言 | ✅ |
