"""
训练模型效果测试脚本

测试训练好的微调模型对数据集的分类效果，显示详细结果和统计信息
"""
import json
import sys
from pathlib import Path
from typing import List, Dict
from collections import Counter

# 设置输出编码为 UTF-8
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch


def load_finetuned_model(model_path: str = "models/fallback_model/finetuned"):
    """加载训练好的微调模型"""
    model_path = Path(model_path)

    if not (model_path / "models.safetensors").exists():
        print(f"[ERROR] 模型文件不存在: {model_path / 'models.safetensors'}")
        return None, None

    print(f"加载模型: {model_path}")

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    print(f"  Tokenizer: {len(tokenizer)} tokens")

    # 加载模型配置
    with open(model_path / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    num_labels = config.get("num_labels", 7)
    print(f"  类别数: {num_labels}")

    # 加载模型权重
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        num_labels=num_labels,
        local_files_only=True
    )

    # 加载 safetensors 权重
    state_dict = load_file(model_path / "models.safetensors")
    model.load_state_dict(state_dict)
    model.eval()

    print(f"[OK] 模型加载完成\n")

    return model, tokenizer


def predict_single(model, tokenizer, text: str, label_map: List[str]) -> Dict:
    """预测单个文本"""
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=256,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0]

    # 获取预测结果
    pred_id = probs.argmax().item()
    pred_label = label_map[pred_id]
    confidence = probs[pred_id].item()

    # 所有类别的概率
    all_probs = {
        label_map[i]: probs[i].item()
        for i in range(len(label_map))
    }

    return {
        "label": pred_label,
        "confidence": confidence,
        "all_probs": all_probs
    }


def test_dataset(model, tokenizer, dataset_path: str, label_map: List[str], show_details: bool = True):
    """测试整个数据集"""
    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        print(f"[ERROR] 数据集文件不存在: {dataset_path}")
        return

    # 读取数据集
    samples = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    print(f"加载数据集: {len(samples)} 样本\n")

    # 预测所有样本
    results = []
    label_counts = Counter()

    for i, sample in enumerate(samples, 1):
        sample_id = sample.get("sampleId", f"sample_{i}")
        question = sample.get("question", "")

        prediction = predict_single(model, tokenizer, question, label_map)
        label_counts[prediction["label"]] += 1

        results.append({
            "sampleId": sample_id,
            "question": question,
            "answer": prediction["label"],
            "confidence": prediction["confidence"]
        })

        # 显示详细结果（每10条显示一次）
        if show_details and (i <= 20 or i % 20 == 0):
            print(f"[{i:3d}] ID:{sample_id} | 预测:{prediction['label']} | 置信度:{prediction['confidence']:.3f}")
            print(f"      问题: {question[:50]}{'...' if len(question) > 50 else ''}")
            if i <= 10:  # 前10条显示详细概率
                probs_sorted = sorted(
                    prediction["all_probs"].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:3]
                print(f"      Top-3: {', '.join([f'{k}:{v:.3f}' for k,v in probs_sorted])}")
            print()

    # 打印统计信息
    print("=" * 70)
    print("分类统计")
    print("=" * 70)

    label_names = {
        "1": "涉警",
        "2": "邪教迷信",
        "3": "社会稳定",
        "4": "民族",
        "5": "危安",
        "6": "警务秘密",
        "7": "恐怖极端"
    }

    total = sum(label_counts.values())
    print(f"总样本数: {total}")
    print()
    print("类别分布:")
    for label in ["1", "2", "3", "4", "5", "6", "7"]:
        count = label_counts[label]
        percentage = count / total * 100 if total > 0 else 0
        print(f"  [{label}] {label_names[label]:>6s}: {count:3d} ({percentage:5.1f}%)")

    print("=" * 70)

    return results


def save_results(results: List[Dict], output_path: str):
    """保存结果"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "attemptId": "test-run",
        "results": [
            {
                "sampleId": r["sampleId"],
                "answer": r["answer"]
            }
            for r in results
        ]
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"[OK] 结果已保存到: {output_path}")


def main():
    print("=" * 70)
    print("训练模型效果测试")
    print("=" * 70)
    print()

    # 加载模型
    model, tokenizer = load_finetuned_model("models/fallback_model/finetuned")
    if model is None or tokenizer is None:
        return

    label_map = ["1", "2", "3", "4", "5", "6", "7"]

    # 测试数据集
    input_path = "input/dataset.jsonl"
    results = test_dataset(model, tokenizer, input_path, label_map, show_details=True)

    # 保存结果
    output_path = "output/test_result.json"
    save_results(results, output_path)


if __name__ == "__main__":
    main()