#!/usr/bin/env python3
"""
歧义复核效果对比测试脚本

用法：
python compare_ambiguity_review.py
"""
import json
import os
import sys
import time
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any
import subprocess

# 配置路径
SCRIPT_DIR = Path(__file__).parent
SRC_DIR = SCRIPT_DIR.parent / "src"
DATA_DIR = SCRIPT_DIR / "output"
OUTPUT_DIR = SCRIPT_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# 添加 src 到路径
sys.path.insert(0, str(SRC_DIR))

# 在导入前设置详细日志环境变量
if "ENABLE_VERBOSE_LOG" not in os.environ:
    os.environ["ENABLE_VERBOSE_LOG"] = "1"

from predictor import (
    predict_batch,
    get_comparison_data
)

# 配置参数
MODEL_CONCURRENCY = 12
AMBIGUITY_GAP_THRESHOLD = 0.05
LLM_API_KEY = os.environ.get("QWEN_API_KEY", "")
LLM_API_BASE = os.environ.get("QWEN_API_BASE", "")
LLM_MODEL = os.environ.get("QWEN_MODEL", "Qwen3.5-27B")

# 类别标签（根据项目实际分类：1-7）
CATEGORIES = ["1", "2", "3", "4", "5", "6", "7"]


def load_dataset_with_labels(dataset_path: Path) -> List[Dict[str, Any]]:
    """加载数据集和标注答案"""
    samples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            samples.append(data)
    return samples


def prepare_batch(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """准备符合项目输入格式的batch数据"""
    return [{"sample": s} for s in samples]


def run_inference(samples: List[Dict[str, Any]], enable_ambiguity_review: bool, label: str) -> List[Dict[str, Any]]:
    """
    运行推理

    Args:
        samples: 样本列表
        enable_ambiguity_review: 是否启用歧义复核
        label: 配置标签（用于日志）

    Returns:
        预测结果列表 [{"sampleId": str, "answer": str}]
    """
    # 设置环境变量
    os.environ["MODEL_CONCURRENCY"] = str(MODEL_CONCURRENCY)
    os.environ["AMBIGUITY_GAP_THRESHOLD"] = str(AMBIGUITY_GAP_THRESHOLD)
    os.environ["FRAUD_ENABLE_AMBIGUITY_REVIEW"] = "1" if enable_ambiguity_review else "0"

    # 准备batch数据
    batch = prepare_batch(samples)

    # 运行预测
    print(f"\n[{label}] 开始推理 (样本数: {len(samples)}, 歧义复核: {'开启' if enable_ambiguity_review else '关闭'})...")
    start_time = time.time()

    _ = predict_batch(batch)  # 返回的是List[str]，但我们用get_comparison_data获取详细数据

    # 获取详细比对数据
    comparison_data = get_comparison_data()

    end_time = time.time()
    elapsed_time = end_time - start_time

    print(f"[{label}] 推理完成，耗时: {elapsed_time:.2f}s")

    # 转换为期望的格式
    results = [{"sampleId": d["sample_id"], "answer": d["final_result"]} for d in comparison_data]

    return results


def calculate_metrics(predictions: List[Dict[str, Any]], ground_truth: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    计算评估指标

    Args:
        predictions: 预测结果列表
        ground_truth: 标注答案列表

    Returns:
        评估指标字典
    """
    # 构建 sampleId 到预测结果的映射
    pred_map = {p["sampleId"]: p["answer"] for p in predictions}

    # 构建 sampleId 到标注答案的映射
    gt_map = {g["sampleId"]: g["answer"] for g in ground_truth}

    # 统计
    total = len(gt_map)
    correct = 0

    # 按类别统计
    category_stats = {
        cat: {"total": 0, "correct": 0} for cat in CATEGORIES
    }

    for sample_id, gt_answer in gt_map.items():
        pred_answer = pred_map.get(sample_id, None)

        if pred_answer == gt_answer:
            correct += 1
            category_stats[gt_answer]["correct"] += 1

        category_stats[gt_answer]["total"] += 1

    # 计算指标
    accuracy = correct / total if total > 0 else 0

    category_accuracies = {}
    for cat, stats in category_stats.items():
        if stats["total"] > 0:
            category_accuracies[cat] = stats["correct"] / stats["total"]
        else:
            category_accuracies[cat] = 0

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "category_stats": category_stats,
        "category_accuracies": category_accuracies
    }


def print_metrics(metrics: Dict[str, Any], label: str):
    """打印评估指标"""
    print(f"\n{'='*60}")
    print(f"{label} 评估结果")
    print(f"{'='*60}")
    print(f"总样本数: {metrics['total']}")
    print(f"正确数量: {metrics['correct']}")
    print(f"总体正确率: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")

    print(f"\n各分类标签正确率:")
    for cat in CATEGORIES:
        stats = metrics['category_stats'][cat]
        acc = metrics['category_accuracies'][cat]
        if stats['total'] > 0:
            print(f"  类别 {cat}: {acc:.4f} ({acc*100:.2f}%) - {stats['correct']}/{stats['total']}")
        else:
            print(f"  类别 {cat}: 无数据")
    print(f"{'='*60}")


def compare_results(default_metrics: Dict[str, Any], ambiguity_metrics: Dict[str, Any]):
    """对比两种配置的结果"""
    print(f"\n{'='*60}")
    print("对比分析")
    print(f"{'='*60}")

    # 总体对比
    default_acc = default_metrics['accuracy']
    ambiguity_acc = ambiguity_metrics['accuracy']
    acc_diff = ambiguity_acc - default_acc
    acc_diff_percent = acc_diff * 100

    print(f"\n总体正确率对比:")
    print(f"  默认配置（歧义复核关闭）: {default_acc:.4f} ({default_acc*100:.2f}%)")
    print(f"  开启歧义复核:           {ambiguity_acc:.4f} ({ambiguity_acc*100:.2f}%)")
    print(f"  差异:                    {acc_diff:+.4f} ({acc_diff_percent:+.2f}%)")

    # 各类别对比
    print(f"\n各分类标签正确率对比:")
    for cat in CATEGORIES:
        default_cat_acc = default_metrics['category_accuracies'][cat]
        ambiguity_cat_acc = ambiguity_metrics['category_accuracies'][cat]
        cat_diff = ambiguity_cat_acc - default_cat_acc
        cat_diff_percent = cat_diff * 100

        default_stats = default_metrics['category_stats'][cat]
        ambiguity_stats = ambiguity_metrics['category_stats'][cat]

        if default_stats['total'] > 0:
            print(f"  类别 {cat}:")
            print(f"    默认: {default_cat_acc:.4f} ({default_cat_acc*100:.2f}%) - {default_stats['correct']}/{default_stats['total']}")
            print(f"    开启: {ambiguity_cat_acc:.4f} ({ambiguity_cat_acc*100:.2f}%) - {ambiguity_stats['correct']}/{ambiguity_stats['total']}")
            print(f"    差异: {cat_diff:+.4f} ({cat_diff_percent:+.2f}%)")

    print(f"{'='*60}")


def save_comparison_report(
    predictions_default: List[Dict[str, Any]],
    predictions_ambiguity: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
    default_metrics: Dict[str, Any],
    ambiguity_metrics: Dict[str, Any]
):
    """保存对比报告"""
    report = {
        "config": {
            "model_concurrency": MODEL_CONCURRENCY,
            "ambiguity_gap_threshold": AMBIGUITY_GAP_THRESHOLD,
            "llm_api_base": LLM_API_BASE,
            "llm_model": LLM_MODEL
        },
        "metrics": {
            "default": {
                "total": default_metrics['total'],
                "correct": default_metrics['correct'],
                "accuracy": default_metrics['accuracy'],
                "category_stats": default_metrics['category_stats'],
                "category_accuracies": default_metrics['category_accuracies']
            },
            "ambiguity_review": {
                "total": ambiguity_metrics['total'],
                "correct": ambiguity_metrics['correct'],
                "accuracy": ambiguity_metrics['accuracy'],
                "category_stats": ambiguity_metrics['category_stats'],
                "category_accuracies": ambiguity_metrics['category_accuracies']
            },
            "comparison": {
                "accuracy_diff": ambiguity_metrics['accuracy'] - default_metrics['accuracy'],
                "accuracy_diff_percent": (ambiguity_metrics['accuracy'] - default_metrics['accuracy']) * 100,
                "category_accuracy_diff": {
                    cat: ambiguity_metrics['category_accuracies'][cat] - default_metrics['category_accuracies'][cat]
                    for cat in CATEGORIES
                }
            }
        }
    }

    report_path = OUTPUT_DIR / "ambiguity_review_comparison_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n对比报告已保存至: {report_path}")


def main():
    print("="*60)
    print("歧义复核效果对比测试")
    print("="*60)

    # 检查环境变量
    if not LLM_API_KEY or not LLM_API_BASE:
        print("错误: 请设置环境变量 QWEN_API_KEY 和 QWEN_API_BASE")
        return

    # 加载数据集和标注答案
    dataset_path = DATA_DIR / "dataset_all(1).jsonl"  # 使用带标注的文件
    print(f"\n加载数据集: {dataset_path}")

    samples = load_dataset_with_labels(dataset_path)
    print(f"数据集大小: {len(samples)}")

    if not samples:
        print("错误: 数据集为空")
        return

    # 保存 ground truth 用于后续对比
    ground_truth = samples.copy()

    # 第一次运行：默认配置（歧义复核关闭）
    print("\n" + "="*60)
    print("第一次运行：默认配置（歧义复核关闭）")
    print("="*60)

    predictions_default = run_inference(samples, enable_ambiguity_review=False, label="默认配置")
    default_metrics = calculate_metrics(predictions_default, ground_truth)
    print_metrics(default_metrics, "默认配置")

    # 保存默认配置结果
    default_result_path = OUTPUT_DIR / "predictions_default.json"
    with open(default_result_path, 'w', encoding='utf-8') as f:
        json.dump(predictions_default, f, ensure_ascii=False, indent=2)
    print(f"默认配置结果已保存至: {default_result_path}")

    # 第二次运行：开启歧义复核
    print("\n" + "="*60)
    print("第二次运行：开启歧义复核")
    print("="*60)

    predictions_ambiguity = run_inference(samples, enable_ambiguity_review=True, label="歧义复核")
    ambiguity_metrics = calculate_metrics(predictions_ambiguity, ground_truth)
    print_metrics(ambiguity_metrics, "歧义复核")

    # 保存歧义复核结果
    ambiguity_result_path = OUTPUT_DIR / "predictions_ambiguity.json"
    with open(ambiguity_result_path, 'w', encoding='utf-8') as f:
        json.dump(predictions_ambiguity, f, ensure_ascii=False, indent=2)
    print(f"歧义复核结果已保存至: {ambiguity_result_path}")

    # 对比结果
    compare_results(default_metrics, ambiguity_metrics)

    # 保存对比报告
    save_comparison_report(
        predictions_default,
        predictions_ambiguity,
        ground_truth,
        default_metrics,
        ambiguity_metrics
    )


if __name__ == "__main__":
    main()