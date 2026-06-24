# 多语言模型训练速查卡

## 快速开始

```bash
# 1. 生成训练数据
python tools/generate_multilingual_data.py train.jsonl 100 zh,en,ug,bo

# 2. 训练模型
python tools/train_multilingual.py --train train.jsonl --output models/finetuned

# 3. 完成！模型保存在 models/finetuned/
```

## 训练命令模板

```bash
python tools/train_multilingual.py \
    --train <训练数据> \
    --base-model xlm-roberta-base \
    --output <输出目录> \
    --epochs 5 \
    --batch-size 16 \
    --lr 2e-5
```

## 数据生成命令

```bash
# 中英双语，每类 100 样本
python tools/generate_multilingual_data.py train.jsonl 100 zh,en

# 四种语言，每类 200 样本
python tools/generate_multilingual_data.py train.jsonl 200 zh,en,ug,bo

# 仅中文
python tools/generate_multilingual_data.py train.jsonl 150 zh
```

## 常用参数

| 参数 | 值 | 说明 |
|:---|:---|:---|
| `--base-model` | xlm-roberta-base | 基础模型 |
| `--epochs` | 5 | 训练轮数 |
| `--batch-size` | 16 | 批次大小 |
| `--lr` | 2e-5 | 学习率 |
| `--max-length` | 512 | 序列长度 |

## 语言代码

| 代码 | 语言 |
|:---|:---|
| `zh` | 中文 |
| `en` | 英语 |
| `ug` | 维吾尔语 |
| `bo` | 藏语 |

## 分类标签

| 标签 | 类别 |
|:---:|:---|
| 1 | 涉警 |
| 2 | 邪教迷信 |
| 3 | 社会稳定 |
| 4 | 民族 |
| 5 | 危安 |
| 6 | 警务秘密 |
| 7 | 恐怖极端 |

## 训练时间估算

| 数据量 | GPU | CPU |
|:---|:---|:---|
| 500 | 2 分钟 | 15 分钟 |
| 1000 | 4 分钟 | 30 分钟 |
| 2000 | 8 分钟 | 60 分钟 |

## 问题排查

| 问题 | 解决方案 |
|:---|:---|
| 内存不足 | `--batch-size 8` |
| 准确率低 | 增加 `--epochs` |
| 过拟合 | 减小 `--lr` |
| 训练慢 | 使用 GPU |