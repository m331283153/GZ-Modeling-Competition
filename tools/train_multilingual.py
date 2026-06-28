"""
多语言模型微调训练脚本

用于微调 xlm-roberta-base 模型进行 7 类有害信息分类

用法:
    # 生成训练数据
    python tools/generate_multilingual_data.py train_multilingual.jsonl 100 zh,en,ug,bo

    # 训练模型
    python tools/train_multilingual.py \
        --train train_multilingual.jsonl \
        --base-models xlm-roberta-base \
        --output models/finetuned \
        --epochs 5 \
        --batch-size 16 \
        --lr 2e-5

    # 测试模型
    python tools/test_model.py --models models/finetuned --test test_data.jsonl
"""
import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# 设置 HuggingFace 镜像站（国内可用）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
import numpy as np


# ============================================================================
# 数据集类
# ============================================================================

class MultilingualTextDataset(Dataset):
    """多语言文本分类数据集"""

    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        # 读取数据
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    self.samples.append(item)

        # 标签映射 (字符串标签 "1"-"7" 映射到 0-6)
        self.labels = sorted(set(str(s["label"]) for s in self.samples))
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}

        # 语言统计
        self.lang_dist = {}
        for s in self.samples:
            lang = s.get("lang", "unknown")
            self.lang_dist[lang] = self.lang_dist.get(lang, 0) + 1

        print(f"  加载数据集: {len(self.samples)} 样本")
        print(f"  标签映射: {self.label_to_id}")
        print(f"  语言分布: {self.lang_dist}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        text = str(item["question"])
        label = self.label_to_id[str(item["label"])]

        # 使用 tokenizer 编码文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors=None,
        )

        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "label": label,
            "lang": item.get("lang", "unknown"),
        }


def collate_fn(batch):
    """自定义批处理函数"""
    input_ids = torch.stack([torch.tensor(item["input_ids"]) for item in batch])
    attention_mask = torch.stack([torch.tensor(item["attention_mask"]) for item in batch])
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "langs": [item["lang"] for item in batch],
    }


# ============================================================================
# 训练函数
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in progress_bar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # 前向传播
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        loss = outputs.loss
        logits = outputs.logits

        # 反向传播
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # 统计
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        # 更新进度条
        progress_bar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct / total:.4f}",
        })

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total

    return avg_loss, accuracy


def evaluate(model, dataloader, device):
    """评估模型"""
    model.eval()

    all_preds = []
    all_labels = []
    all_langs = []

    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs.loss
            logits = outputs.logits

            total_loss += loss.item()

            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_langs.extend(batch["langs"])

    # 计算指标
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    # 按语言统计准确率
    lang_accuracy = {}
    for lang in set(all_langs):
        mask = np.array(all_langs) == lang
        if mask.sum() > 0:
            lang_labels = np.array(all_labels)[mask]
            lang_preds = np.array(all_preds)[mask]
            lang_accuracy[lang] = accuracy_score(lang_labels, lang_preds)

    # 分类报告
    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "lang_accuracy": lang_accuracy,
        "report": report,
        "preds": all_preds,
        "labels": all_labels,
    }


def train(args):
    """训练模型"""
    print("=" * 70)
    print("多语言模型微调训练")
    print("=" * 70)
    print(f"  训练数据: {args.train}")
    print(f"  基础模型: {args.base_model}")
    print(f"  输出目录: {args.output}")
    print(f"  训练轮数: {args.epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  学习率: {args.lr}")
    print(f"  最大长度: {args.max_length}")
    print("=" * 70)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")

    # 加载 tokenizer
    print(f"\n加载 tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    # 加载数据集
    print(f"\n加载训练数据: {args.train}")
    full_dataset = MultilingualTextDataset(args.train, tokenizer, args.max_length)

    # 分层划分：按语言和标签分组，确保每组都有训练和验证样本
    from collections import defaultdict

    # 按语言和标签分组
    groups = defaultdict(list)
    for idx, sample in enumerate(full_dataset.samples):
        lang = sample.get("lang", "unknown")
        label = sample["label"]
        groups[(lang, label)].append(idx)

    train_indices = []
    val_indices = []

    # 对每组进行 9:1 划分
    for (lang, label), indices in groups.items():
        import random
        random.Random(42).shuffle(indices)
        split_point = max(1, int(0.7 * len(indices)))  # 7:3 训练/验证划分
        train_indices.extend(indices[:split_point])
        val_indices.extend(indices[split_point:])

    # 创建子数据集
    from torch.utils.data import Subset
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # 加载模型
    print(f"\n加载模型: {args.base_model}")

    # 检查本地缓存
    from pathlib import Path
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_cache = cache_dir / f"models--{args.base_model.replace('/', '--')}"

    if model_cache.exists():
        print(f"  [本地缓存] 检测到模型已下载: {model_cache}")
        print(f"  [本地缓存] 从本地加载，无需网络下载")
        load_source = "本地缓存"
    else:
        print(f"  [网络下载] 本地未检测到模型")
        print(f"  [网络下载] 将从 HuggingFace Hub 下载（~270MB）")
        load_source = "网络下载"

    # 添加加载进度回调
    from transformers import logging
    logging.set_verbosity_info()

    print(f"  正在加载 {load_source}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(full_dataset.labels),
        problem_type="single_label_classification",
    )
    print(f"  [完成] 模型加载成功")

    # 调整词表大小（如果需要）
    if len(tokenizer) != model.config.vocab_size:
        print(f"  调整词表大小: {model.config.vocab_size} -> {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))

    model.to(device)
    print(f"  [完成] 模型已加载到设备: {device}")

    # 优化器和调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"\n训练配置:")
    print(f"  总步数: {total_steps}")
    print(f"  预热步数: {warmup_steps}")

    # 训练
    best_val_accuracy = 0.0
    patience_counter = 0

    print("\n" + "=" * 70)
    print("开始训练")
    print("=" * 70)

    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")

        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")

        # 验证
        val_metrics = evaluate(model, val_loader, device)
        print(f"  验证 - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")

        # 按语言准确率
        if val_metrics["lang_accuracy"]:
            print("  按语言准确率:")
            for lang, acc in sorted(val_metrics["lang_accuracy"].items()):
                print(f"    [{lang}]: {acc:.4f}")

        # 保存最佳模型
        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            patience_counter = 0

            print(f"  ✓ 保存最佳模型 (验证准确率: {best_val_accuracy:.4f})")

            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)

            model.save_pretrained(str(output_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(output_dir))

            # 保存标签映射
            label_mapping_path = output_dir / "label_mapping.json"
            with open(label_mapping_path, "w", encoding="utf-8") as f:
                json.dump(full_dataset.id_to_label, f, ensure_ascii=False, indent=2)

            # 保存训练信息
            training_info = {
                "base_model": args.base_model,
                "epochs_trained": epoch,
                "best_val_accuracy": float(best_val_accuracy),
                "label_to_id": full_dataset.label_to_id,
                "id_to_label": full_dataset.id_to_label,
                "num_classes": len(full_dataset.labels),
                "max_length": args.max_length,
            }

            info_path = output_dir / "training_info.json"
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(training_info, f, ensure_ascii=False, indent=2)

        else:
            patience_counter += 1
            print(f"  验证准确率未提升 ({patience_counter}/{args.patience})")

            if patience_counter >= args.patience:
                print(f"\n早停！{args.patience} 轮验证准确率未提升")
                break

    # 最终评估
    print("\n" + "=" * 70)
    print("最终模型评估")
    print("=" * 70)

    from safetensors.torch import load_file
    model.load_state_dict(load_file(Path(args.output) / "models.safetensors"))
    final_metrics = evaluate(model, val_loader, device)

    print(f"\n验证集准确率: {final_metrics['accuracy']:.4f}")

    if final_metrics["lang_accuracy"]:
        print("\n按语言准确率:")
        for lang, acc in sorted(final_metrics["lang_accuracy"].items()):
            print(f"  [{lang}]: {acc:.4f}")

    # 分类报告
    print("\n分类报告:")
    label_names = [full_dataset.id_to_label[i] for i in range(len(full_dataset.labels))]
    print(classification_report(final_metrics["labels"], final_metrics["preds"],
                                target_names=label_names, zero_division=0))

    print("\n" + "=" * 70)
    print(f"✓ 训练完成！模型已保存到: {args.output}")
    print(f"✓ 最佳验证准确率: {best_val_accuracy:.4f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="多语言模型微调训练")

    # 数据参数
    parser.add_argument("--train", type=str, required=True, help="训练数据 JSONL 路径")
    parser.add_argument("--val", type=str, default=None, help="验证数据路径（可选，默认从训练集划分）")

    # 模型参数
    parser.add_argument("--base-models", type=str, default="xlm-roberta-base",
                        help="基础模型名称（默认: xlm-roberta-base）")
    parser.add_argument("--output", type=str, default="models/finetuned",
                        help="输出目录（默认: models/finetuned）")

    # 训练参数
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数（默认: 5）")
    parser.add_argument("--batch-size", type=int, default=16, help="批次大小（默认: 16）")
    parser.add_argument("--lr", type=float, default=2e-5, help="学习率（默认: 2e-5）")
    parser.add_argument("--max-length", type=int, default=512, help="最大序列长度（默认: 512）")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="预热比例（默认: 0.1）")
    parser.add_argument("--patience", type=int, default=3, help="早停耐心值（默认: 3）")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()