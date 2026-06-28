#!/usr/bin/env python3
"""
按分类随机抽样脚本（人工标注工具）
读取 jsonl 格式的数据集，根据 answer 字段对每种分类随机抽样指定数量的样本。
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_jsonl(file_path: str):
    """逐行读取 jsonl 文件，返回样本列表"""
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] 第 {line_no} 行 JSON 解析失败: {e}")
                continue
            if "answer" not in obj:
                print(f"[WARN] 第 {line_no} 行缺少 answer 字段，已跳过")
                continue
            samples.append(obj)
    return samples


def group_by_answer(samples):
    """按 answer 分组"""
    groups = defaultdict(list)
    for s in samples:
        groups[str(s["answer"])].append(s)
    return groups


def sample_per_category(groups, per_category: int, seed: int | None = None):
    """每个分类随机抽样"""
    if seed is not None:
        random.seed(seed)
    sampled = {}
    stats = {}
    for ans, items in groups.items():
        if len(items) <= per_category:
            chosen = items[:]
            stats[ans] = (len(chosen), len(items), False)
        else:
            chosen = random.sample(items, per_category)
            stats[ans] = (len(chosen), len(items), True)
        sampled[ans] = chosen
    return sampled, stats


def write_jsonl(file_path: str, samples):
    """写出 jsonl"""
    with open(file_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="按分类随机抽样工具")
    parser.add_argument(
        "input",
        help="输入 jsonl 文件路径",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="输出 jsonl 文件路径（默认：<input>_sampled.jsonl）",
    )
    parser.add_argument(
        "-n", "--per-category",
        type=int,
        default=300,
        help="每个分类抽样条数（默认 300）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子（可复现）",
    )
    parser.add_argument(
        "--shuffle-output",
        action="store_true",
        help="打乱输出顺序（默认按分类顺序输出）",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}_sampled.jsonl")
    )

    print(f"[1/4] 读取: {input_path}")
    samples = load_jsonl(str(input_path))
    print(f"      共 {len(samples)} 条有效样本")

    print(f"[2/4] 按 answer 分组")
    groups = group_by_answer(samples)
    print(f"      共 {len(groups)} 个分类: {sorted(groups.keys())}")

    print(f"[3/4] 每个分类抽样 {args.per_category} 条 (seed={args.seed})")
    sampled, stats = sample_per_category(groups, args.per_category, args.seed)
    print("      抽样统计:")
    for ans in sorted(stats.keys(), key=lambda x: int(x) if x.isdigit() else x):
        got, total, is_sampled = stats[ans]
        flag = "✓" if is_sampled else "⚠ 全部"
        print(f"        answer={ans}: 抽样 {got}/{total} {flag}")

    out_samples = []
    for ans in sorted(sampled.keys(), key=lambda x: int(x) if x.isdigit() else x):
        out_samples.extend(sampled[ans])
    if args.shuffle_output:
        random.shuffle(out_samples)

    print(f"[4/4] 写出: {output_path}")
    write_jsonl(str(output_path), out_samples)
    print(f"      共写出 {len(out_samples)} 条")


if __name__ == "__main__":
    main()