"""
多模型对比训练脚本

训练多个小模型进行7类有害信息分类
支持中文、英文、藏语、维语等100+种语言

推荐模型（从HuggingFace下载）:
- xlm-roberta-base: 270MB, 100+语言
- xlm-roberta-tiny: ~50MB, 轻量级
- distilbert-base-multilingual-cased: ~500MB, 优化版
- facebook/mbart-large-50-many-to-many-mmt: 通用多语言

用法:
    python tools/train_multi_model.py --all-models
    python tools/train_multi_model.py --models xlm-roberta-base distilbert-base-multilingual-cased
"""
import argparse
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

# 设置HuggingFace镜像站（国内可用）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 设置模型缓存目录到项目目录（不使用C盘）
PROJECT_DIR = Path("F:/docker模板")
MODELS_DIR = PROJECT_DIR / "new_models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# 设置HuggingFace缓存目录
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(MODELS_DIR / "hf_home")
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm
import numpy as np


# ============================================================================
# 推荐模型配置
# ============================================================================

RECOMMENDED_MODELS = {
    "xlm-roberta-base": {
        "description": "XLM-RoBERTa Base - 支持100+语言，标准多语言BERT",
        "size_mb": 270,
        "languages": ["zh", "en", "ug", "bo", "100+"],
    },
    "xlm-roberta-tiny": {
        "description": "XLM-RoBERTa Tiny - 轻量级版本",
        "size_mb": 50,
        "languages": ["zh", "en", "ug", "bo"],
    },
    "distilbert-base-multilingual-cased": {
        "description": "DistilBERT多语言 - 优化版BERT",
        "size_mb": 500,
        "languages": ["zh", "en", "ug", "bo"],
    },
    "facebook/mbart-large-50-many-to-many-mmt": {
        "description": "mBART Large - 50语言翻译模型",
        "size_mb": 2500,
        "languages": ["zh", "en", "ug", "bo"],
    },
}


# ============================================================================
# 数据集类
# ============================================================================

class TextClassificationDataset(Dataset):
    """文本分类数据集"""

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

        # 标签映射
        self.labels = sorted(set(str(s["label"]) for s in self.samples))
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}

        print(f"  加载数据集: {len(self.samples)} 样本")
        print(f"  标签分布:")
        for label in sorted(self.labels):
            count = sum(1 for s in self.samples if str(s["label"]) == label)
            print(f"    类别 {label}: {count} 样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        text = str(item["question"])
        label = self.label_to_id[str(item["label"])]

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
    }


# ============================================================================
# 训练函数
# ============================================================================

def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=False)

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # 统计
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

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

    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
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

    # 计算指标
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "preds": all_preds,
        "labels": all_labels,
    }


def train_model(model_name: str, train_data: str, val_data: str, output_dir: Path,
                epochs: int, batch_size: int, lr: float, max_length: int) -> Dict:
    """训练单个模型"""
    print("\n" + "=" * 70)
    print(f"训练模型: {model_name}")
    print("=" * 70)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载tokenizer
    print(f"加载tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=str(HF_CACHE_DIR),
        use_fast=True,
    )

    # 加载数据集
    print(f"加载训练数据: {train_data}")
    train_dataset = TextClassificationDataset(train_data, tokenizer, max_length)
    print(f"加载验证数据: {val_data}")
    val_dataset = TextClassificationDataset(val_data, tokenizer, max_length)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # 加载模型
    print(f"加载模型: {model_name}")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(train_dataset.labels),
        problem_type="single_label_classification",
        cache_dir=str(HF_CACHE_DIR),
    )

    # 调整词表大小（如果需要）
    if len(tokenizer) != model.config.vocab_size:
        print(f"调整词表大小: {model.config.vocab_size} -> {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))

    model.to(device)

    # 优化器和调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"训练配置:")
    print(f"  总步数: {total_steps}")
    print(f"  预热步数: {warmup_steps}")

    # 训练
    best_val_accuracy = 0.0
    training_history = []

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} ---")

        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        print(f"  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")

        # 验证
        val_metrics = evaluate(model, val_loader, device)
        print(f"  验证 - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, "
              f"F1(macro): {val_metrics['f1_macro']:.4f}, F1(weighted): {val_metrics['f1_weighted']:.4f}")

        training_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics['loss'],
            "val_acc": val_metrics['accuracy'],
            "val_f1_macro": val_metrics['f1_macro'],
            "val_f1_weighted": val_metrics['f1_weighted'],
        })

        # 保存最佳模型
        if val_metrics['accuracy'] > best_val_accuracy:
            best_val_accuracy = val_metrics['accuracy']

            print(f"  保存最佳模型 (验证准确率: {best_val_accuracy:.4f})")

            output_dir.mkdir(parents=True, exist_ok=True)

            # 保存模型（使用safe_serialization减小体积）
            model.save_pretrained(str(output_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(output_dir))

            # 保存标签映射
            label_mapping_path = output_dir / "label_mapping.json"
            with open(label_mapping_path, "w", encoding="utf-8") as f:
                json.dump(train_dataset.id_to_label, f, ensure_ascii=False, indent=2)

            # 保存训练信息
            training_info = {
                "model_name": model_name,
                "epochs_trained": epoch,
                "best_val_accuracy": float(best_val_accuracy),
                "best_val_f1_macro": float(val_metrics['f1_macro']),
                "best_val_f1_weighted": float(val_metrics['f1_weighted']),
                "label_to_id": train_dataset.label_to_id,
                "id_to_label": train_dataset.id_to_label,
                "num_classes": len(train_dataset.labels),
                "max_length": max_length,
                "training_history": training_history,
            }

            info_path = output_dir / "training_info.json"
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(training_info, f, ensure_ascii=False, indent=2)

    training_time = time.time() - start_time

    # 加载最佳模型进行最终评估
    print("\n加载最佳模型进行最终评估...")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(output_dir),
        cache_dir=str(HF_CACHE_DIR),
    )
    model.to(device)

    final_metrics = evaluate(model, val_loader, device)

    # 分类报告
    label_names = [train_dataset.id_to_label[i] for i in range(len(train_dataset.labels))]
    report = classification_report(
        final_metrics["labels"],
        final_metrics["preds"],
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    result = {
        "model_name": model_name,
        "best_val_accuracy": float(best_val_accuracy),
        "final_accuracy": float(final_metrics['accuracy']),
        "final_f1_macro": float(final_metrics['f1_macro']),
        "final_f1_weighted": float(final_metrics['f1_weighted']),
        "training_time_seconds": training_time,
        "classification_report": report,
        "training_history": training_history,
    }

    print(f"\n训练完成! 耗时: {training_time:.1f}秒")
    print(f"最佳验证准确率: {best_val_accuracy:.4f}")

    return result


def main():
    parser = argparse.ArgumentParser(description="多模型对比训练脚本")

    parser.add_argument("--models", type=str, nargs="+",
                        default=["xlm-roberta-base", "distilbert-base-multilingual-cased"],
                        help="要训练的模型列表")
    parser.add_argument("--all-models", action="store_true",
                        help="训练所有推荐的模型")
    parser.add_argument("--train", type=str,
                        default="F:/docker模板/tools/output/dataset_7class_train.jsonl",
                        help="训练数据路径")
    parser.add_argument("--val", type=str,
                        default="F:/docker模板/tools/output/dataset_7class_val.jsonl",
                        help="验证数据路径")
    parser.add_argument("--epochs", type=int, default=3,
                        help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="学习率")
    parser.add_argument("--max-length", type=int, default=128,
                        help="最大序列长度")

    args = parser.parse_args()

    if args.all_models:
        args.models = list(RECOMMENDED_MODELS.keys())

    print("=" * 70)
    print("多模型对比训练")
    print("=" * 70)
    print(f"模型列表: {args.models}")
    print(f"训练数据: {args.train}")
    print(f"验证数据: {args.val}")
    print(f"训练参数: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}")
    print(f"模型保存目录: {MODELS_DIR}")
    print(f"HuggingFace缓存目录: {HF_CACHE_DIR}")
    print("=" * 70)

    # 显示推荐模型信息
    print("\n推荐模型信息:")
    for model_name, info in RECOMMENDED_MODELS.items():
        if model_name in args.models:
            print(f"  [{model_name}]")
            print(f"    描述: {info['description']}")
            print(f"    大小: ~{info['size_mb']}MB")
            print(f"    语言: {', '.join(info['languages'])}")

    # 训练所有模型
    all_results = []

    for model_name in args.models:
        try:
            # 创建模型输出目录（使用安全的文件名）
            safe_model_name = model_name.replace("/", "--").replace(":", "--")
            output_dir = MODELS_DIR / safe_model_name

            # 训练模型
            result = train_model(
                model_name=model_name,
                train_data=args.train,
                val_data=args.val,
                output_dir=output_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                max_length=args.max_length,
            )

            all_results.append(result)

        except Exception as e:
            print(f"\n模型 {model_name} 训练失败: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                "model_name": model_name,
                "error": str(e),
            })

    # 保存对比结果
    results_file = MODELS_DIR / "training_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("训练结果对比")
    print("=" * 70)

    # 排序并显示结果
    valid_results = [r for r in all_results if "error" not in r]
    sorted_results = sorted(valid_results, key=lambda x: x['final_f1_weighted'], reverse=True)

    for i, result in enumerate(sorted_results, 1):
        print(f"\n{i}. {result['model_name']}")
        print(f"   验证准确率: {result['final_accuracy']:.4f}")
        print(f"   F1(macro): {result['final_f1_macro']:.4f}")
        print(f"   F1(weighted): {result['final_f1_weighted']:.4f}")
        print(f"   训练时间: {result['training_time_seconds']:.1f}秒")

    print(f"\n详细结果已保存到: {results_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()