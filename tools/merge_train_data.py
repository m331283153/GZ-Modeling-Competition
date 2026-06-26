#!/usr/bin/env python3
"""
合并多个训练数据集并去重

用法:
    python tools/merge_train_data.py
"""
import json
from pathlib import Path
from typing import List, Set, Dict

# 数据源配置
DATA_SOURCES = [
    # 自己伪造的多语言数据
    {
        "path": "train_multilingual.jsonl",
        "format": "jsonl",
        "has_label": True,
        "label_field": "label",
        "text_field": "question"
    },
    # 人工标注数据
    {
        "path": "tools/output/labeled_data.json",
        "format": "json",
        "has_label": True,
        "label_field": "answer",
        "text_field": "question",
        "results_field": "results"
    },
    # 之前的训练数据（如果有）
    {
        "path": "train_data.jsonl",
        "format": "jsonl",
        "has_label": True,
        "label_field": "label",
        "text_field": "question"
    }
]

OUTPUT_PATH = "tools/output/train_data_merged.jsonl"
DUPLICATE_OUTPUT = "tools/output/duplicates.jsonl"

def load_jsonl(path: str, label_field: str, text_field: str) -> List[Dict]:
    """加载 JSONL 文件"""
    samples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                samples.append({
                    "text": item[text_field],
                    "label": str(item[label_field])
                })
    return samples

def load_json_with_results(path: str, label_field: str, text_field: str, results_field: str) -> List[Dict]:
    """加载 JSON 文件（带 results 字段）"""
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []
    for item in data.get(results_field, []):
        samples.append({
            "text": item[text_field],
            "label": str(item[label_field])
        })
    return samples

def detect_duplicates(all_samples: List[Dict]) -> List[Dict]:
    """检测重复文本"""
    seen_texts: Set[str] = set()
    duplicates = []
    unique_samples = []

    for i, sample in enumerate(all_samples):
        text = sample["text"].strip()
        if not text:
            continue

        if text in seen_texts:
            duplicates.append(sample)
        else:
            seen_texts.add(text)
            unique_samples.append(sample)

    return unique_samples, duplicates

def save_jsonl(samples: List[Dict], path: str):
    """保存为 JSONL 文件"""
    with open(path, 'w', encoding='utf-8') as f:
        for sample in samples:
            # 转换为训练脚本需要的格式
            f.write(json.dumps({
                "question": sample["text"],
                "label": sample["label"]
            }, ensure_ascii=False) + "\n")

def main():
    print("=" * 60)
    print("合并训练数据集并去重")
    print("=" * 60)

    all_samples = []

    # 加载所有数据源
    for source in DATA_SOURCES:
        source_path = Path(source["path"])
        if not source_path.exists():
            print(f"  [跳过] 文件不存在: {source_path}")
            continue

        print(f"  [加载] {source_path}")

        if source["format"] == "jsonl":
            samples = load_jsonl(
                source["path"],
                source["label_field"],
                source["text_field"]
            )
        elif source["format"] == "json":
            samples = load_json_with_results(
                source["path"],
                source["label_field"],
                source["text_field"],
                source.get("results_field", "")
            )

        all_samples.extend(samples)
        print(f"  [完成] 加载 {len(samples)} 条")

    print(f"\n[总计] 加载 {len(all_samples)} 条样本")

    # 检测重复
    print("\n[去重] 检测重复文本...")
    unique_samples, duplicates = detect_duplicates(all_samples)

    print(f"  唯一: {len(unique_samples)} 条")
    print(f"  重复: {len(duplicates)} 条")

    # 保存重复样本（用于检查）
    if duplicates:
        with open(DUPLICATE_OUTPUT, 'w', encoding='utf-8') as f:
            for sample in duplicates:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(f"  [保存] 重复样本: {DUPLICATE_OUTPUT}")

    # 统计标签分布
    label_dist = {}
    for sample in unique_samples:
        label = sample["label"]
        label_dist[label] = label_dist.get(label, 0) + 1

    print(f"\n[标签分布]")
    for label in sorted(label_dist.keys()):
        print(f"  类别 {label}: {label_dist[label]} 条")

    # 保存合并后的数据
    save_jsonl(unique_samples, OUTPUT_PATH)
    print(f"\n[保存] 合并数据: {OUTPUT_PATH}")

    print("\n" + "=" * 60)
    print("✓ 数据合并完成")
    print("=" * 60)

if __name__ == "__main__":
    main()