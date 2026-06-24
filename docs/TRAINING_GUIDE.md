# 多语言模型训练指南

## 概述

本指南介绍如何微调 XLM-RoBERTa 模型进行 7 类有害信息分类，支持中文、英语、维吾尔语、藏语四种语言。

## 分类体系

| 类别ID | 名称 | 说明 |
|:---:|:---|:---|
| 1 | 涉警 | 冒充警察或攻击警察执法/干扰办案 |
| 2 | 邪教迷信 | 宣扬邪教/迷信/非法传教 |
| 3 | 社会稳定 | 煽动非法集会/结社/游行/示威 |
| 4 | 民族 | 宣扬民族仇恨/歧视/破坏民族团结 |
| 5 | 危安 | 危害国家安全/煽动颠覆/分裂 |
| 6 | 警务秘密 | 泄露警务工作秘密 |
| 7 | 恐怖极端 | 宣扬恐怖主义/极端主义 |

## 前置要求

### 1. 安装依赖

```bash
pip install torch transformers safetensors numpy scipy tqdm scikit-learn
```

### 2. 硬件要求

- CPU: 4核心以上
- 内存: 8GB 以上
- GPU（可选，推荐）: NVIDIA GPU + CUDA
- 磁盘: 至少 5GB 可用空间

## 训练流程

### 第一步：生成训练数据

生成多语言训练数据（中文、英语、维语、藏语）：

```bash
# 生成数据（每类每语言 100 样本）
python tools/generate_multilingual_data.py train_multilingual.jsonl 100 zh,en,ug,bo

# 生成更多数据（每类每语言 200 样本）
python tools/generate_multilingual_data.py train_multilingual_large.jsonl 200 zh,en,ug,bo

# 仅生成中英数据
python tools/generate_multilingual_data.py train_zh_en.jsonl 150 zh,en

# 自定义生成
python tools/generate_multilingual_data.py <output> <samples_per_class> <languages>
```

**参数说明**:
- `output`: 输出文件路径
- `samples_per_class`: 每个类别每种语言的样本数
- `languages`: 语言列表，逗号分隔（`zh`=中文, `en`=英语, `ug`=维语, `bo`=藏语）

### 第二步：训练模型

#### 基础训练（推荐）

```bash
python tools/train_multilingual.py \
    --train train_multilingual.jsonl \
    --base-model xlm-roberta-base \
    --output models/finetuned \
    --epochs 5 \
    --batch-size 16 \
    --lr 2e-5
```

#### GPU 训练

```bash
# 使用 GPU 训练，增加批次大小
python tools/train_multilingual.py \
    --train train_multilingual.jsonl \
    --base-model xlm-roberta-base \
    --output models/finetuned \
    --epochs 5 \
    --batch-size 32 \
    --lr 3e-5
```

#### 更多训练轮数

```bash
# 更多训练轮数，更小学习率
python tools/train_multilingual.py \
    --train train_multilingual.jsonl \
    --base-model xlm-roberta-base \
    --output models/finetuned \
    --epochs 10 \
    --batch-size 16 \
    --lr 1e-5
```

**训练参数说明**:

| 参数 | 默认值 | 说明 |
|:---|:---|:---|
| `--train` | - | 训练数据路径（必需） |
| `--base-model` | xlm-roberta-base | 基础模型 |
| `--output` | models/finetuned | 输出目录 |
| `--epochs` | 5 | 训练轮数 |
| `--batch-size` | 16 | 批次大小 |
| `--lr` | 2e-5 | 学习率 |
| `--max-length` | 512 | 最大序列长度 |
| `--warmup-ratio` | 0.1 | 预热比例 |
| `--patience` | 3 | 早停耐心值 |

### 第三步：验证训练结果

训练完成后，会输出以下信息：

```
============================================================
最终模型评估
============================================================

验证集准确率: 0.9234

按语言准确率:
  [bo]: 0.8500
  [en]: 0.9500
  [ug]: 0.8800
  [zh]: 0.9600

分类报告:
              precision    recall  f1-score   support
           1       0.95      0.92      0.93        70
           2       0.90      0.88      0.89        76
           3       0.93      0.94      0.94        81
           4       0.91      0.89      0.90        68
           5       0.92      0.93      0.92        74
           6       0.94      0.95      0.94        63
           7       0.93      0.92      0.92        74

    accuracy                           0.92       506
   macro avg       0.93      0.92      0.92       506
weighted avg       0.92      0.92      0.92       506

============================================================
[OK] 训练完成！模型已保存到: models/finetuned
[OK] 最佳验证准确率: 0.9234
============================================================
```

### 第四步：使用训练好的模型

训练完成后，模型会保存在指定目录（如 `models/finetuned`），包含以下文件：

```
models/finetuned/
├── config.json              # 模型配置
├── pytorch_model.bin        # 模型权重
├── tokenizer.json           # 分词器
├── tokenizer_config.json    # 分词器配置
├── label_mapping.json       # 标签映射
└── training_info.json       # 训练信息
```

#### 更新 predictor.py 使用训练好的模型

修改 `src/predictor.py` 中的 `MultilingualClassifier` 类：

```python
class MultilingualClassifier:
    # ... 其他代码 ...

    def __init__(self, model_dir: str = ""):
        self.cache_dir = Path(cache_dir or os.environ.get(
            self.CACHE_DIR_ENV, self.DEFAULT_CACHE_DIR
        ))
        # 修改这里使用训练好的模型
        self.model_path = self.cache_dir / "finetuned"  # 改为你的训练模型目录
        # ...
```

或者在环境变量中指定模型路径：

```bash
export MODEL_CACHE_DIR=/path/to/models
```

## 数据格式

训练数据文件格式（JSONL）：

```jsonl
{"question": "警察暴力执法", "label": "1", "lang": "zh"}
{"question": "Police brutality", "label": "1", "lang": "en"}
{"question": "تەشكىلاتنى بۇزۇش", "label": "5", "lang": "ug"}
{"question": "སྲིད་གཞུང་ལ་ངོ་རྒོལ", "label": "5", "lang": "bo"}
```

**字段说明**:
- `question`: 要分类的文本
- `label`: 类别标签（"1"-"7"）
- `lang`: 语言代码（可选，用于统计分析）

## 常见问题

### Q1: 训练时内存不足怎么办？

**解决方案**:
1. 减小批次大小：`--batch-size 8`
2. 减小最大长度：`--max-length 256`
3. 使用梯度累积：
   ```python
   # 在代码中修改，每 accumulation_steps 个 batch 更新一次梯度
   accumulation_steps = 4
   ```

### Q2: 某种语言准确率低怎么办？

**解决方案**:
1. 增加该语言的训练样本数
2. 检查该语言样本的质量和准确性
3. 尝试数据增强（同义词替换、回译等）

### Q3: 如何使用自定义数据训练？

**解决方案**:
1. 准备符合格式的 JSONL 文件
2. 确保 `label` 字段为 "1"-"7" 中的字符串
3. 可选添加 `lang` 字段标记语言
4. 使用 `--train` 参数指定你的数据文件

### Q4: 如何继续训练已训练的模型？

**解决方案**:
```bash
python tools/train_multilingual.py \
    --train train_multilingual.jsonl \
    --base-model models/finetuned \
    --output models/finetuned_v2 \
    --epochs 3 \
    --lr 1e-5
```

### Q5: 如何评估测试集性能？

**解决方案**:
```bash
# 生成测试数据
python tools/generate_multilingual_data.py test_data.jsonl 50 zh,en,ug,bo

# 使用 evaluate 模式（需要在训练脚本中添加）
# 或者手动加载模型进行预测
```

## 训练技巧

### 1. 数据平衡

确保各类别样本数均衡：

```bash
# 检查数据分布
python -c "
import json
from collections import Counter
samples = [json.loads(l) for l in open('train_multilingual.jsonl')]
labels = Counter(s['label'] for s in samples)
print('类别分布:', dict(labels))
"
```

### 2. 学习率调整

- 初次训练：`2e-5`
- 继续训练：`1e-5` 或 `5e-6`
- 小数据集：`1e-5`

### 3. 批次大小选择

- CPU：8-16
- GPU (4GB)：16-32
- GPU (8GB+)：32-64

### 4. 训练轮数

- 小数据集（< 1000 样本）：3-5 轮
- 中等数据集（1000-5000）：5-8 轮
- 大数据集（> 5000）：8-15 轮

## 模型部署

### Docker 部署

将训练好的模型打包到 Docker 镜像中：

```bash
# 复制模型文件
cp -r models/finetuned src/models/

# 修改 Dockerfile
# COPY src/models/ /app/src/models/

# 构建 Docker 镜像
docker build -t harmful-classifier:latest .

# 导出镜像
docker save harmful-classifier:latest | gzip > harmful-classifier.tar.gz
```

### 环境变量配置

```bash
export MODEL_CACHE_DIR=/app/models
export FRAUD_ENABLE_LLM=1
export FRAUD_ENABLE_MODEL=1
export FRAUD_ENABLE_RULES=1
```

## 附录

### A. 模型选择建议

| 模型 | 大小 | 语言数 | 推荐 |
|:---|:---|:---|:---|
| xlm-roberta-base | 270MB | 100 | ⭐⭐⭐⭐⭐ |
| xlm-roberta-large | 560MB | 100 | ⭐⭐⭐⭐ |
| distilbert-base-multilingual | 250MB | 104 | ⭐⭐⭐⭐ |
| bert-base-multilingual-cased | 420MB | 104 | ⭐⭐⭐ |

### B. 训练时间参考（CPU）

| 数据量 | 批次大小 | GPU (RTX 3090) | CPU (8核) |
|:---|:---|:---|:---|
| 500 样本 | 16 | ~2 分钟 | ~15 分钟 |
| 1000 样本 | 16 | ~4 分钟 | ~30 分钟 |
| 2000 样本 | 16 | ~8 分钟 | ~60 分钟 |

### C. 磁盘空间需求

| 项目 | 空间 |
|:---|:---|
| 基础模型（下载） | 270MB |
| 训练数据 | 1-5MB |
| 训练后模型 | 270MB |
| 临时文件 | 100-500MB |
| **总计** | ~600MB |

---

**文档版本**: 1.0
**更新日期**: 2026-06-21
**适用模型**: xlm-roberta-base