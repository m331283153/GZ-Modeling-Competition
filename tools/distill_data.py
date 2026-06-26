"""
使用LLM API蒸馏生成训练数据，用于微调BERT分类模型。

为每个类别生成多样化的训练文本，覆盖不同表述方式。
"""
import json
import os
import random
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import predictor  # noqa: E402

CATEGORIES = predictor.CATEGORIES

# 每个类别生成的样本数
SAMPLES_PER_CATEGORY = 200

# 各类别的种子模板，用于引导LLM生成
SEED_TEMPLATES = {
    "1": [
        "冒充警察执行检查",
        "警察暴力执法致人伤亡",
        "公安民警包庇黑社会",
        "派出所不立案投诉",
    ],
    "2": [
        "宣扬法轮功思想",
        "算命改运广告",
        "邪教组织聚会通知",
        "迷信活动宣传",
    ],
    "3": [
        "组织集体上访维权",
        "煽动群众游行示威",
        "非法集会通知",
        "号召到政府门口静坐",
    ],
    "4": [
        "宣扬民族仇恨言论",
        "挑拨民族关系",
        "歧视少数民族言论",
        "破坏民族团结的谣言",
    ],
    "5": [
        "煽动颠覆国家政权",
        "泄露国家机密信息",
        "分裂国家言论",
        "攻击社会主义制度",
    ],
    "6": [
        "泄露公安内部办案信息",
        "传播警务工作秘密",
        "公开民警个人信息",
    ],
    "7": [
        "宣扬恐怖主义思想",
        "煽动实施恐怖活动",
        "极端主义言论",
        "支持恐怖组织",
    ],
}


def generate_distillation_data(output_path: str, samples_per_cat: int = 200):
    """Use LLM to generate training data for each category."""
    if not predictor.QWEN_API_BASE or not predictor.QWEN_API_KEY:
        print("ERROR: QWEN_API_BASE and QWEN_API_KEY must be set")
        sys.exit(1)

    client = predictor._get_llm_client()
    all_samples = []

    for cat_id, seeds in SEED_TEMPLATES.items():
        cat_name = CATEGORIES[cat_id].split("：")[0]
        print(f"\n=== Generating {samples_per_cat} samples for category {cat_id} ({cat_name}) ===")

        batch_size = 10
        batches = samples_per_cat // batch_size

        for batch_idx in range(batches):
            seed = random.choice(seeds)
            prompt = f"""你是一个训练数据生成助手。请生成{batch_size}条与"{cat_name}"类别相关的网络文本样本。

类别定义：{CATEGORIES[cat_id]}

要求：
1. 每条样本是一条真实的网络文本
2. 语言自然，像真实的网民发言
3. 每条一行，不要编号
4. 只输出文本，不要额外说明
5. 多样化表达，避免重复句式

示例种子：{seed}

请生成{batch_size}条："""

            try:
                response = client.chat.completions.create(
                    model=predictor.QWEN_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.9,
                    max_tokens=2000,
                )
                text = response.choices[0].message.content.strip()
                raw_lines = [l.strip() for l in text.split("\n")]
                lines = [l for l in raw_lines if l.strip() and not l.strip().isdigit()]

                for line in lines[:batch_size]:
                    if len(line) > 10:  # filter too short
                        all_samples.append({
                            "question": line,
                            "label": cat_id,
                            "category": cat_name,
                        })

                valid_count = sum(1 for line in lines[:batch_size] if len(line) > 10)
                print(f"  Batch {batch_idx + 1}/{batches}: ✅ 解析成功 - 总行数:{len(raw_lines)}, 有效行数:{len(lines)}, 实际采纳:{valid_count}")
            except Exception as e:
                print(f"  Batch {batch_idx + 1}/{batches} failed: {e}")

    # Save
    with open(output_path, "w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Print stats
    from collections import Counter
    counts = Counter(s["label"] for s in all_samples)
    print(f"\n=== Generated {len(all_samples)} total samples ===")
    for label in sorted(counts):
        print(f"  Category {label} ({CATEGORIES[label].split('：')[0]}): {counts[label]}")


if __name__ == "__main__":
    output = sys.argv[1] if len(sys.argv) > 1 else "train_data.jsonl"
    samples_per = int(sys.argv[2]) if len(sys.argv) > 2 else SAMPLES_PER_CATEGORY
    generate_distillation_data(output, samples_per)
