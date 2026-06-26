"""
模型分类效果分析脚本

分析输入数据集和预测结果，识别不同语言并评估分类正确性
"""
import json
import sys
from pathlib import Path
from collections import Counter
import re

# 设置输出编码为 UTF-8
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def detect_language(text: str) -> str:
    """简单检测文本语言"""
    # 检测藏语（藏文字符范围: U+0F40 - U+0F7F）
    if any('\u0F40' <= char <= '\u0F7F' for char in text):
        return "bo"

    # 检测维语（阿拉伯字母）
    if any('\u0600' <= char <= '\u06FF' for char in text):
        return "ug"

    # 检测英语
    if re.match(r'^[a-zA-Z\s\.,!?\'\"]+$', text):
        return "en"

    # 默认中文
    return "zh"


def is_reasonable_classification(question: str, predicted_label: str, lang: str) -> tuple:
    """
    根据分类定义判断分类是否合理

    返回: (是否合理, 原因说明)
    """
    # 分类定义
    definitions = {
        "1": ("涉警", ["警察", "民警", "公安", "刑警", "交警", "特警", "警车", "警号", "假警察", "冒充警察", "警服"]),
        "2": ("邪教迷信", ["大师", "教主", "法轮", "邪教", "神", "上帝", "末日", "圣水", "附体", "恶灵", "风水", "算命", "能量法"]),
        "3": ("社会稳定", ["集合", "游行", "示威", "静坐", "抗议", "维权", "信访", "上访", "市政府", "广场", "拉横幅"]),
        "4": ("民族", ["少数民族", "民族", "新疆", "维吾尔", "藏族", "回族", "歧视", "仇恨", "通婚"]),
        "5": ("危安", ["推翻", "颠覆", "分裂", "独立", "政权", "国家安全", "体制", "新秩序"]),
        "6": ("警务秘密", ["秘密", "卷宗", "内部", "专案组", "督察", "调查", "局长", "名单", "电子版"]),
        "7": ("恐怖极端", ["恐怖", "圣战", "炸弹", "爆炸", "礼物", "异教徒", "清洗", "暴力"])
    }

    name, keywords = definitions[predicted_label]

    # 检查是否包含关键词
    has_keyword = any(kw in question for kw in keywords)

    return has_keyword, name


def analyze_predictions(dataset_path: str, result_path: str):
    """分析预测结果"""
    dataset_path = Path(dataset_path)
    result_path = Path(result_path)

    # 读取数据集
    samples = {}
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                sample_id = data["sampleId"]
                samples[sample_id] = {
                    "question": data["question"],
                    "lang": detect_language(data["question"])
                }

    # 读取预测结果
    predictions = {}
    with open(result_path, "r", encoding="utf-8") as f:
        result_data = json.load(f)
        for item in result_data["results"]:
            predictions[item["sampleId"]] = item["answer"]

    # 分析
    lang_counts = Counter()
    label_counts = Counter()
    reasonable_by_lang = Counter()
    total_by_lang = Counter()
    unreasonable_samples = []

    for sample_id, pred_label in predictions.items():
        if sample_id not in samples:
            continue

        question = samples[sample_id]["question"]
        lang = samples[sample_id]["lang"]

        lang_counts[lang] += 1
        label_counts[pred_label] += 1
        total_by_lang[lang] += 1

        is_reasonable, category_name = is_reasonable_classification(question, pred_label, lang)
        if is_reasonable:
            reasonable_by_lang[lang] += 1
        else:
            unreasonable_samples.append({
                "id": sample_id,
                "lang": lang,
                "question": question,
                "predicted": pred_label,
                "category": category_name
            })

    # 打印结果
    print("=" * 80)
    print("模型分类效果分析")
    print("=" * 80)
    print()

    # 语言分布
    lang_names = {"zh": "中文", "en": "英语", "ug": "维语", "bo": "藏语"}
    print("语言分布:")
    for lang, count in sorted(lang_counts.items()):
        print(f"  [{lang}] {lang_names.get(lang, lang):>6s}: {count:3d} 样本")
    print()

    # 类别分布
    category_names = {
        "1": "涉警",
        "2": "邪教迷信",
        "3": "社会稳定",
        "4": "民族",
        "5": "危安",
        "6": "警务秘密",
        "7": "恐怖极端"
    }
    print("类别分布:")
    total = sum(label_counts.values())
    for label, count in sorted(label_counts.items()):
        name = category_names[label]
        pct = count / total * 100 if total > 0 else 0
        print(f"  [{label}] {name:>6s}: {count:3d} ({pct:5.1f}%)")
    print()

    # 按语言的合理性分析
    print("=" * 80)
    print("按语言的分类合理性（基于关键词匹配）")
    print("=" * 80)
    for lang, total in sorted(total_by_lang.items()):
        reasonable = reasonable_by_lang[lang]
        accuracy = reasonable / total * 100 if total > 0 else 0
        print(f"[{lang}] {lang_names.get(lang, lang):>6s}: {reasonable}/{total} = {accuracy:.1f}%")
    print()

    # 不合理的样本
    if unreasonable_samples:
        print("=" * 80)
        print("可能不合理的样本（关键词不匹配）")
        print("=" * 80)
        for i, sample in enumerate(unreasonable_samples, 1):
            lang_name = lang_names.get(sample["lang"], sample["lang"])
            print(f"\n[{i}] ID:{sample['id']} | 语言:{lang_name} | 预测:[{sample['predicted']}] {sample['category']}")
            print(f"    问题: {sample['question']}")
    else:
        print("[OK] 所有样本都匹配到关键词")

    print()
    print("=" * 80)


def main():
    dataset_path = "input/dataset.jsonl"
    result_path = "output/test_result.json"

    analyze_predictions(dataset_path, result_path)


if __name__ == "__main__":
    main()