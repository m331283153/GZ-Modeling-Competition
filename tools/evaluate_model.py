#!/usr/bin/env python3
"""测试量化模型在人工标注数据集上的正确率"""

import json
import torch
import time
from pathlib import Path
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from collections import Counter

# 配置
BASE_DIR = Path(__file__).parent.parent.absolute()
MODEL_PATH = str(BASE_DIR / "models" / "finetuned")
LABEL_DATA_PATH = str(BASE_DIR / "tools" / "output" / "labeled_data_fixed.json")

# 7个类别标签
CATEGORIES = {
    "1": "涉警",
    "2": "邪教迷信",
    "3": "社会稳定",
    "4": "民族",
    "5": "危安",
    "6": "警务秘密",
    "7": "恐怖极端"
}

def load_model(model_path):
    """加载模型和tokenizer"""
    print(f"[加载] 模型路径: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    return tokenizer, model

def predict(text, tokenizer, model):
    """预测单个文本"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class_id = logits.argmax(-1).item()
        # 模型输出是 0-6，需要转换为 1-7
        return str(predicted_class_id + 1)

def main():
    print("=" * 60)
    print("原始微调模型正确率测试")
    print("=" * 60)

    # 加载模型
    load_start = time.time()
    tokenizer, model = load_model(MODEL_PATH)
    load_time = time.time() - load_start
    print(f"[加载] 模型加载耗时: {load_time:.2f}秒\n")

    # 加载标注数据
    print(f"[加载] 标注数据: {LABEL_DATA_PATH}")
    with open(LABEL_DATA_PATH, 'r', encoding='utf-8') as f:
        labeled_data = json.load(f)

    samples = labeled_data.get("results", [])
    total_count = len(samples)
    print(f"[数据] 总样本数: {total_count}\n")

    # 预测并统计
    predict_start = time.time()
    correct = 0
    correct_by_category = Counter()
    total_by_category = Counter()
    errors = []

    for i, sample in enumerate(samples, 1):
        sample_id = sample["sampleId"]
        question = sample["question"]
        true_label = sample["answer"]

        # 预测
        predicted_label = predict(question, tokenizer, model)

        # 统计
        is_correct = predicted_label == true_label
        if is_correct:
            correct += 1
        else:
            errors.append({
                "sampleId": sample_id,
                "question": question,
                "true_label": true_label,
                "predicted_label": predicted_label
            })

        # 按类别统计
        true_category_name = CATEGORIES.get(true_label, f"未知({true_label})")
        total_by_category[true_category_name] += 1
        if is_correct:
            correct_by_category[true_category_name] += 1

        # 每100条输出进度
        if i % 100 == 0:
            print(f"[进度] 处理 {i}/{total_count}...")

    predict_time = time.time() - predict_start
    avg_time_per_sample = (predict_time / total_count) if total_count > 0 else 0

    # 计算正确率
    accuracy = (correct / total_count) * 100 if total_count > 0 else 0

    # 输出结果
    print("\n" + "=" * 60)
    print("测试结果")
    print("=" * 60)
    print(f"总正确率: {accuracy:.2f}% ({correct}/{total_count})")
    print(f"模型加载耗时: {load_time:.2f}秒")
    print(f"预测总耗时: {predict_time:.2f}秒")
    print(f"平均每条耗时: {avg_time_per_sample*1000:.2f}毫秒")
    print(f"预估处理速度: {total_count/predict_time:.2f}条/秒")
    print(f"\n各分类正确率:")
    for category in sorted(CATEGORIES.values()):
        cat_correct = correct_by_category[category]
        cat_total = total_by_category[category]
        cat_accuracy = (cat_correct / cat_total * 100) if cat_total > 0 else 0
        print(f"  {category}: {cat_accuracy:.2f}% ({cat_correct}/{cat_total})")

    # 输出错误样本（前20个）
    if errors:
        print(f"\n错误样本（共{len(errors)}个，显示前20个）:")
        for err in errors[:20]:
            print(f"  [{err['sampleId']}] 真实={err['true_label']}({CATEGORIES.get(err['true_label'], '?')}) 预测={err['predicted_label']}({CATEGORIES.get(err['predicted_label'], '?')})")

    # 保存详细结果
    output_path = Path("tools/output/evaluation_result.json")
    result = {
        "total_samples": total_count,
        "correct": correct,
        "accuracy": round(accuracy, 2),
        "by_category": {
            category: {
                "correct": int(correct_by_category[category]),
                "total": int(total_by_category[category]),
                "accuracy": round((correct_by_category[category] / total_by_category[category] * 100) if total_by_category[category] > 0 else 0, 2)
            }
            for category in sorted(CATEGORIES.values())
        },
        "errors": errors[:50]  # 保存前50个错误样本
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[保存] 详细结果: {output_path}")

if __name__ == "__main__":
    main()