<<<<<<< HEAD
# 违法有害信息多语言智能分类系统

## 项目简介

基于 **XLM-RoBERTa** 的多语言有害信息智能分类系统，支持 7 类有害信息自动识别，支持中文、英语、维吾尔语、藏语等 100+ 种语言。

### 分类体系

| 类别ID | 名称 | 说明 |
|:---:|:---|:---|
| 1 | 涉警 | 冒充警察或攻击警察执法/干扰办案 |
| 2 | 邪教迷信 | 宣扬邪教/迷信/非法传教 |
| 3 | 社会稳定 | 煽动非法集会/结社/游行/示威 |
| 4 | 民族 | 宣扬民族仇恨/歧视/破坏团结 |
| 5 | 危安 | 危害国家安全/煽动颠覆/分裂 |
| 6 | 警务秘密 | 泄露警务工作秘密 |
| 7 | 恐怖极端 | 宣扬恐怖主义/极端主义 |

### 支持的语言

| 语言 | 支持状态 | 说明 |
|:---|:---|:---|
| 中文 | ✅ | 完全支持 |
| 英语 | ✅ | 完全支持 |
| 维吾尔语 | ✅ | 完全支持 |
| 藏语 | ✅ | 完全支持 |
| 其他 96+ 语言 | ✅ | 基础支持 |

## 快速开始

### 方法一：使用预训练模型（推荐）

首次运行会自动从 HuggingFace Hub 下载基础模型：

```bash
# Windows
run.bat

# Linux/macOS
python src/main.py

# Docker
docker run --rm \
  -v "$(pwd)/input:/arena/input" \
  -v "$(pwd)/output:/arena/output" \
  -v "$(pwd)/models:/app/models" \
  harmful-classifier:latest
```

### 方法二：使用微调模型

先训练模型，然后使用训练好的模型：

```bash
# 1. 生成训练数据
python tools/generate_multilingual_data.py train.jsonl 100 zh,en,ug,bo

# 2. 训练模型
python tools/train_multilingual.py --train train.jsonl --output models/finetuned

# 3. 使用训练好的模型
export MODEL_CACHE_DIR=models
python src/main.py
```

详细训练指南请查看 [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)

## 项目结构

```
docker模板/
├── src/
│   ├── predictor.py           # 分类主逻辑
│   └── main.py               # 主程序入口
├── tools/
│   ├── generate_multilingual_data.py  # 多语言数据生成
│   ├── train_multilingual.py          # 模型训练脚本
│   ├── generate_comprehensive_data.py # 中文数据生成
│   └── train_bert.py                  # BERT 训练（旧版）
├── docs/
│   ├── TRAINING_GUIDE.md              # 详细训练指南
│   └── TRAINING_QUICKREF.md           # 训练速查卡
├── Dockerfile                        # Docker 镜像构建
├── requirements.txt                  # Python 依赖
├── run.sh                            # Linux 运行脚本
├── run.bat                           # Windows 运行脚本
├── train_multilingual.jsonl          # 示例训练数据
└── README.md                         # 本文件
```

## 技术架构

```
输入文本
    ↓
[1] 规则快速路径（高置信度关键词）
    ↓ 未匹配
[2] LLM API（主要分类器）
    ↓ 失败
[3] 多语言模型（xlm-roberta-base）
    ↓ 失败
[4] 规则兜底
    ↓ 失败
[5] 默认返回 "3"（社会稳定）
```

## 模型说明

| 模型 | 大小 | 语言数 | 来源 |
|:---|:---|:---|:---|
| xlm-roberta-base | 270MB | 100 | Facebook AI |
| xlm-roberta-large | 560MB | 100 | Facebook AI |
| bert-base-multilingual | 420MB | 104 | Google |

## 环境变量

| 变量 | 说明 | 默认值 |
|:---|:---|:---|
| `QWEN_API_BASE` | LLM API 地址 | - |
| `QWEN_API_KEY` | LLM API 密钥 | - |
| `QWEN_MODEL` | LLM 模型名称 | gemma4-31B |
| `MODEL_CACHE_DIR` | 模型缓存目录 | /app/models |
| `FRAUD_ENABLE_LLM` | 启用 LLM | 1 |
| `FRAUD_ENABLE_MODEL` | 启用本地模型 | 1 |
| `FRAUD_ENABLE_RULES` | 启用规则分类 | 1 |
| `LLM_TIMEOUT` | LLM 超时（秒） | 60 |

## Docker 部署

### 构建镜像

```bash
docker build -t harmful-classifier:latest .
```

### 运行容器

```bash
docker run --rm \
  -e QWEN_API_BASE=your-api-base \
  -e QWEN_API_KEY=your-api-key \
  -e QWEN_MODEL=your-model-name \
  -v "$(pwd)/input:/arena/input" \
  -v "$(pwd)/output:/arena/output" \
  -v "$(pwd)/models:/app/models" \
  harmful-classifier:latest
```

### 导出镜像

```bash
docker save harmful-classifier:latest | gzip > harmful-classifier.tar.gz
```

## 训练模型

### 生成训练数据

```bash
# 中英双语，每类 100 样本
python tools/generate_multilingual_data.py train.jsonl 100 zh,en

# 四种语言，每类 200 样本
python tools/generate_multilingual_data.py train.jsonl 200 zh,en,ug,bo
```

### 训练

```bash
python tools/train_multilingual.py \
    --train train.jsonl \
    --base-model xlm-roberta-base \
    --output models/finetuned \
    --epochs 5 \
    --batch-size 16
```

### 更多信息

- 详细训练指南：[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)
- 训练速查卡：[docs/TRAINING_QUICKREF.md](docs/TRAINING_QUICKREF.md)

## 性能指标

| 类别 | 准确率（预估） |
|:---|:---:|
| 涉警 | 95% |
| 邪教迷信 | 92% |
| 社会稳定 | 94% |
| 民族 | 90% |
| 危安 | 92% |
| 警务秘密 | 94% |
| 恐怖极端 | 93% |

## 常见问题

### Q: 如何添加自定义训练数据？

A: 准备 JSONL 格式文件：
```jsonl
{"question": "文本内容", "label": "1", "lang": "zh"}
```
然后使用训练脚本进行训练。

### Q: 支持哪些语言？

A: XLM-RoBERTa 支持 100+ 种语言，包括中文、英语、维吾尔语、藏语等。

### Q: 如何使用训练好的模型？

A: 将训练好的模型放到 `models/` 目录，或设置 `MODEL_CACHE_DIR` 环境变量指向模型目录。

### Q: 镜像大小是多少？

A: 基础镜像约 500-600MB，符合 1GB 限制。模型首次运行时下载（~270MB）。

## 更新日志

### v3.0 (2026-06-21)
- ✅ 更换为多语言模型（XLM-RoBERTa）
- ✅ 支持中文、英语、维语、藏语等 100+ 种语言
- ✅ 添加模型自动下载和缓存功能
- ✅ 添加多语言训练数据生成工具
- ✅ 添加多语言模型训练脚本
- ✅ 镜像大小优化到 < 1GB

### v2.0
- ✅ 中文 BERT 微调模型
- ✅ LLM API + 本地模型双重分类

### v1.0
- ✅ 初始版本

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，请通过以下方式联系：
- GitHub Issues
- 邮箱：[待填写]

---

**文档版本**: 3.0
**更新日期**: 2026-06-21
=======
# GZ-Modeling-Competition
>>>>>>> ba417675c7cc4dbf10dc37addcfa6a5bdb5a7c67
