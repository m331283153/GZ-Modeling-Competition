"""
数据扩充脚本 - 将3类标注扩充到7类

7个类别定义:
  1: 涉警      — 冒充警察或攻击警察执法/干扰办案
  2: 邪教迷信   — 宣扬邪教/迷信/非法传教
  3: 社会稳定   — 煽动非法集会/结社/游行/示威
  4: 民族      — 宣扬民族仇恨/歧视/破坏团结
  5: 危安      — 危害国家安全/煽动颠覆/分裂
  6: 警务秘密   — 泄露警务工作秘密
  7: 恐怖极端   — 宣扬恐怖主义/极端主义

支持语言: 中文、英语、维吾尔语、藏语
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# 规则模式（来自predictor.py）
RULE_PATTERNS = {
    # 1: 涉警
    "1": ["冒充警察", "假警察", "攻击警察", "警察打人", "公安乱办案",
           "派出所不作为", "警匪一家", "警察腐败", "乱抓人", "执法犯法",
           "诬陷", "栽赃", "假案", "冤案", "暴力执法"],
    # 2: 邪教迷信
    "2": ["法轮功", "全能神", "黄大仙", "算命", "看相", "改运",
           "降头", "邪教", "世界末日", "大洪水", "真龙天子", "通灵",
           "转运", "风水", "符咒", "驱鬼", "占卜"],
    # 3: 社会稳定
    "3": ["上访", "信访", "游行", "示威", "集会", "静坐", "绝食",
           "堵路", "拉横幅", "举牌", "喊口号", "集体维权", "讨要说法",
           "去北京", "进京", "信访办", "信访局", "公安部立案",
           "维权到底", "绝不罢休", "斗到底", "集合", "联合"],
    # 4: 民族
    "4": ["少数民族", "维族", "回族", "藏族", "新疆人", "民族仇视",
           "民族歧视", "破坏民族团结", "汉人", "蒙族", "壮族",
           "维吾尔族", "哈萨克族", "彝族", "苗族", "侗族"],
    # 5: 危安
    "5": ["颠覆", "分裂", "推翻", "政权", "制度", "国家机密",
           "情报", "间谍", "渗透", "颜色革命", "西方势力",
           "政治迫害", "政权更迭", "敌对势力", "境外", "分裂主义"],
    # 6: 警务秘密
    "6": ["警务秘密", "办案秘密", "警力部署", "行动计划",
           "侦查手段", "情报来源", "线人", "卧底",
           "内部文件", "保密信息", "警号", "车牌号"],
    # 7: 恐怖极端
    "7": ["恐怖主义", "极端主义", "恐怖袭击", "爆炸", "自杀",
           "圣战", "ISIS", "恐怖组织", "极端组织", "人肉炸弹",
           "袭击", "暴恐", "恐袭", "极端思想", "洗脑"],
}

# 数据增强模板（针对缺失类别）
AUGMENT_TEMPLATES = {
    "2": [  # 邪教迷信
        "最近听说有{keyword}活动，很可怕",
        "有人宣传{keyword}能治病，这是迷信",
        "{keyword}是邪教组织，要远离",
        "不要相信{keyword}那些骗人的话",
        "{keyword}会害人的，千万不能信",
    ],
    "4": [  # 民族
        "不能有{keyword}这样的想法，要团结",
        "{keyword}会导致民族对立",
        "反对一切{keyword}行为",
        "维护民族团结，拒绝{keyword}",
        "{keyword}是违法的，要警惕",
    ],
    "6": [  # 警务秘密
        "有人泄露了{keyword}，这很危险",
        "{keyword}不能随便公开",
        "传播{keyword}是违法行为",
        "要注意保护{keyword}",
        "发现泄露{keyword}要及时举报",
    ],
    "7": [  # 恐怖极端
        "坚决反对{keyword}活动",
        "{keyword}会伤害无辜群众",
        "要警惕{keyword}的渗透",
        "{keyword}是人类的公敌",
        "发现{keyword}线索要及时报警",
    ],
}

KEYWORDS_MAP = {
    "2": ["法轮功", "全能神", "邪教", "迷信", "算命"],
    "4": ["民族仇恨", "民族歧视", "破坏民族团结"],
    "6": ["警务秘密", "办案秘密", "内部情报"],
    "7": ["恐怖主义", "极端主义", "恐怖袭击"],
}


def load_data(train_file, answer_file):
    """加载训练数据和答案文件"""
    labels = {}
    with open(answer_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            labels[data['sampleId']] = data['answer']

    train_data = []
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            sample_id = data['sampleId']
            label = labels.get(sample_id)
            train_data.append({
                'sampleId': sample_id,
                'question': data['question'],
                'label': label
            })

    return train_data


def rule_based_label(text):
    """基于规则进行自动标注"""
    text_lower = text.lower()
    scores = defaultdict(int)

    for label, patterns in RULE_PATTERNS.items():
        for pattern in patterns:
            if pattern in text_lower:
                scores[label] += 1

    # 返回得分最高的标签
    if scores:
        return max(scores.items(), key=lambda x: x[1])[0]
    return None


def augment_samples_by_label(samples, target_label, target_count=100):
    """对指定标签进行数据增强"""
    current_samples = [s for s in samples if s['label'] == target_label]
    current_count = len(current_samples)

    if current_count >= target_count:
        return current_samples[:target_count]

    needed = target_count - current_count
    augmented = current_samples.copy()

    # 使用模板增强
    templates = AUGMENT_TEMPLATES.get(target_label, [])
    keywords = KEYWORDS_MAP.get(target_label, ["非法内容"])

    for i in range(needed):
        template = templates[i % len(templates)]
        keyword = keywords[i % len(keywords)]
        new_text = template.format(keyword=keyword)

        augmented.append({
            'sampleId': f"aug_{target_label}_{i}",
            'question': new_text,
            'label': target_label,
            'augmented': True
        })

    return augmented


def expand_to_7_classes(train_data, min_per_class=100):
    """将数据扩充到7类"""
    # 统计当前标签分布
    labeled_samples = [s for s in train_data if s['label'] is not None]
    label_counts = Counter(s['label'] for s in labeled_samples)

    print(f"当前标签分布: {dict(label_counts)}")

    # 对无标签数据进行规则标注
    unlabeled_samples = [s for s in train_data if s['label'] is None]
    print(f"无标签样本数: {len(unlabeled_samples)}")

    for sample in unlabeled_samples:
        predicted_label = rule_based_label(sample['question'])
        if predicted_label:
            sample['label'] = predicted_label
            sample['auto_labeled'] = True

    # 重新统计
    labeled_samples = [s for s in train_data if s['label'] is not None]
    label_counts = Counter(s['label'] for s in labeled_samples)
    print(f"规则标注后标签分布: {dict(label_counts)}")

    # 检查缺失的类别
    missing_labels = []
    for label in map(str, range(1, 8)):
        if label not in label_counts:
            missing_labels.append(label)

    if missing_labels:
        print(f"缺失的类别: {missing_labels}")
        print("需要手动补充这些类别的数据")

    # 对每个类别扩充到min_per_class
    expanded_data = []
    for label in map(str, range(1, 8)):
        samples = [s for s in labeled_samples if s['label'] == label]
        if len(samples) < min_per_class:
            print(f"类别 {label}: 当前{len(samples)}条，扩充到{min_per_class}条")
            augmented = augment_samples_by_label(labeled_samples, label, min_per_class)
            expanded_data.extend(augmented)
        else:
            expanded_data.extend(samples[:min_per_class])

    return expanded_data


def split_train_val(data, val_ratio=0.2):
    """划分训练集和验证集，保持类别平衡"""
    label_to_samples = defaultdict(list)
    for item in data:
        label_to_samples[item['label']].append(item)

    train_data = []
    val_data = []

    for label, samples in label_to_samples.items():
        split_idx = int(len(samples) * (1 - val_ratio))
        train_data.extend(samples[:split_idx])
        val_data.extend(samples[split_idx:])

    return train_data, val_data


def save_jsonl(data, output_path):
    """保存为JSONL格式"""
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            # 移除内部标记
            item_to_save = {k: v for k, v in item.items() if k not in ['auto_labeled', 'augmented']}
            f.write(json.dumps(item_to_save, ensure_ascii=False) + '\n')
    print(f"已保存到: {output_path}")


def main():
    train_file = 'F:/docker模板/tools/output/dataset_all.jsonl'
    answer_file = 'F:/docker模板/tools/output/dataset_all(1).jsonl'
    output_dir = Path('F:/docker模板/tools/output')
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("数据扩充脚本 - 3类 → 7类")
    print("=" * 60)

    # 加载数据
    print("\n加载数据...")
    train_data = load_data(train_file, answer_file)
    print(f"总样本数: {len(train_data)}")

    # 扩充到7类
    print("\n扩充数据到7类...")
    expanded_data = expand_to_7_classes(train_data, min_per_class=100)

    # 统计最终分布
    final_counts = Counter(s['label'] for s in expanded_data)
    print(f"\n最终标签分布: {dict(final_counts)}")

    # 划分训练集和验证集
    print("\n划分训练集和验证集...")
    train_set, val_set = split_train_val(expanded_data, val_ratio=0.2)
    print(f"训练集: {len(train_set)} 样本")
    print(f"验证集: {len(val_set)} 样本")

    # 保存
    train_output = output_dir / 'dataset_7class_train.jsonl'
    val_output = output_dir / 'dataset_7class_val.jsonl'

    print("\n保存数据...")
    save_jsonl(train_set, train_output)
    save_jsonl(val_set, val_output)

    # 统计增强数据
    augmented_count = sum(1 for s in expanded_data if s.get('augmented', False))
    auto_labeled_count = sum(1 for s in expanded_data if s.get('auto_labeled', False))
    original_count = len(expanded_data) - augmented_count - auto_labeled_count

    print("\n" + "=" * 60)
    print("数据统计:")
    print(f"  原始标注: {original_count} 条")
    print(f"  规则标注: {auto_labeled_count} 条")
    print(f"  模板增强: {augmented_count} 条")
    print(f"  总计: {len(expanded_data)} 条")
    print("=" * 60)


if __name__ == "__main__":
    main()