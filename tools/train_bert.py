"""
微调BERT模型用于7分类。

用法:
  # 先蒸馏数据
  python tools/distill_data.py train_data.jsonl 200

  # 再训练
  python tools/train_bert.py \
    --train train_data.jsonl \
    --base-models hfl/rbt3 \
    --output src/fallback_model/finetuned \
    --epochs 3
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm


class TextClassificationDataset(Dataset):
    """Simple dataset for text classification."""

    def __init__(self, data_path: str, tokenizer, max_length: int = 256):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    self.samples.append(item)

        self.labels = sorted(set(s["label"] for s in self.samples))
        self.label_to_id = {l: i for i, l in enumerate(self.labels)}
        print(f"  Labels: {self.label_to_id}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        text = item["question"]
        label = self.label_to_id[item["label"]]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


def train(args):
    print(f"=== BERT Fine-tuning ===")
    print(f"  Train data: {args.train}")
    print(f"  Base models: {args.base_model}")
    print(f"  Output: {args.output}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    # Load dataset
    dataset = TextClassificationDataset(args.train, tokenizer)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True
    )

    # Load models
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(dataset.labels),
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(dataloader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    # Train
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0
        correct = 0
        total = 0
        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for batch in progress:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs.loss
            total_loss += loss.item()

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            # Accuracy
            preds = torch.argmax(outputs.logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            progress.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{correct / total:.4f}",
            })

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        print(f"  Epoch {epoch + 1}: loss={avg_loss:.4f}, acc={accuracy:.4f}")

    # Save
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))

    # Save label mapping
    id_to_label = {v: k for k, v in dataset.label_to_id.items()}
    mapping_path = output_dir / "label_mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(id_to_label, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Model saved to {output_dir}")
    print(f"  Label mapping: {id_to_label}")

    # Save as pretrained fallback as well (clean copy for Docker)
    pretrained_dir = output_dir.parent / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(pretrained_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(pretrained_dir))
    print(f"✓ Also saved to {pretrained_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune BERT for 7-class classification")
    parser.add_argument("--train", type=str, required=True, help="Training data JSONL")
    parser.add_argument("--base-models", type=str, default="hfl/rbt3", help="Base models name")
    parser.add_argument("--output", type=str, default="src/fallback_model/finetuned",
                        help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    args = parser.parse_args()

    train(args)
