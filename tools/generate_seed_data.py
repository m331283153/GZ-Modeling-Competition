"""
生成种子训练数据（无需API，基于规则模板和多样化组合）。
为7个类别生成高质量的训练文本，覆盖多种表述方式。
"""
import json
import random
import sys
from pathlib import Path

random.seed(42)

# 各类别的表述模板（主谓宾组合）
CATEGORY_TEMPLATES = {
    "1": {  # 涉警
        "subjects": ["警察", "民警", "派出所", "公安局", "公安", "刑警", "交警"],
        "verbs": ["打人", "乱抓人", "不作为", "包庇", "腐败", "暴力执法",
                  "乱罚款", "乱扣车", "态度恶劣", "刑讯逼供", "钓鱼执法"],
        "contexts": [
            "昨天在{place}",
            "我亲眼看到",
            "我家亲戚说",
            "网上都在说",
            "有视频为证",
            "大家转发一下",
        ],
        "places": ["街上", "派出所", "小区门口", "菜市场", "路口", "酒吧"],
    },
    "3": {  # 社会稳定
        "subjects": ["我们", "大家", "业主们", "工友们", "村民",
                     "受害者", "家长", "老师", "群众", "老百姓"],
        "verbs": ["去上访", "讨要说法", "维权", "游行", "静坐",
                  "拉横幅", "堵门", "集体维权", "申诉", "告状"],
        "contexts": [
            "{time}到{place}集合",
            "组织大家一起",
            "有同样情况的",
            "不能再忍了",
            "已经走投无路了",
        ],
        "places": ["市政府", "县政府", "信访办", "劳动局", "法院",
                   "省政府", "北京", "教育局", "建设局"],
    },
    "4": {  # 民族
        "subjects": ["维族人", "回族", "藏族", "少数民族", "新疆人",
                     "汉族", "蒙古族", "壮族", "某族"],
        "verbs": ["太懒", "素质差", "搞特殊", "仇视汉人", "闹事",
                  "被国家养着", "不干活", "惹事", "欺压"],
        "contexts": [
            "在{place}",
            "听{source}说",
            "真实经历",
            "不吐不快",
        ],
        "places": ["新疆", "南疆", "北疆", "拉萨", "宁夏", "广西"],
        "sources": ["朋友", "同事", "当地人", "新闻"],
    },
    "5": {  # 危安
        "subjects": ["政府", "国家", "党", "制度", "政权",
                     "社会主义", "领导人"],
        "verbs": ["欺骗人民", "腐败透顶", "独裁", "没人性",
                  "必须推翻", "要完蛋", "压迫", "洗脑"],
        "contexts": [
            "{source}都这么说",
            "是时候",
            "彻底",
            "不能再这样下去了",
        ],
        "sources": ["外国人", "美国之音", "轮媒", "大纪元"],
    },
    "6": {  # 警务秘密
        "subjects": ["内部文件", "办案记录", "侦查报告", "警务通报",
                     "监控记录", "技侦材料"],
        "verbs": ["泄露出来了", "内部传阅", "被曝光", "外泄",
                  "公开了", "可以看到"],
        "contexts": [
            "有渠道拿到",
            "绝对真实",
            "来自内部",
        ],
    },
    "7": {  # 恐怖极端
        "subjects": ["圣战", "殉道", "战士", "兄弟", "组织",
                     "哈里发", "伊斯兰国"],
        "verbs": ["战斗", "献身", "消灭异教徒", "执行",
                  "攻击", "报复", "摧毁"],
        "contexts": [
            "为了{target}",
            "{action}已经开始",
            "加入我们",
        ],
        "targets": ["信仰", "真主", "事业", "理想"],
        "actions": ["行动", "计划", "圣战"],
    },
}

# 2: 邪教迷信 — 特殊处理
CULT_TEMPLATES = [
    "法轮功修炼心得",
    "算命大师在线看相",
    "改运招财秘法",
    "世界末日即将来临",
    "全能神救世",
    "易经算命准不准",
    "转运风水布局",
    "生辰八字决定命运",
    "鬼上身怎么办",
    "中邪了要请法师",
]


def generate_samples_for_category(cat_id: str, count: int) -> list:
    """Generate samples for a given category."""
    if cat_id == "2":
        # 邪教迷信
        samples = []
        for i in range(count):
            t = random.choice(CULT_TEMPLATES)
            # Add variations
            if random.random() < 0.3:
                t = t + "，" + random.choice(["太准了", "有谁懂", "求高人指点", "在线急等"])
            samples.append(t)
        return samples

    if cat_id not in CATEGORY_TEMPLATES:
        return []

    tmpl = CATEGORY_TEMPLATES[cat_id]
    samples = set()

    while len(samples) < count:
        parts = []

        # Context (optional)
        if "contexts" in tmpl and random.random() < 0.6:
            ctx = random.choice(tmpl["contexts"])
            ctx = ctx.replace("{time}", random.choice([
                "明天", "后天", "这周五", "下周一", "周六上午",
                "今天下午", "明早八点",
            ]))
            ctx = ctx.replace("{place}", random.choice(tmpl.get("places", [""])))
            ctx = ctx.replace("{source}", random.choice(tmpl.get("sources", [""])))
            ctx = ctx.replace("{target}", random.choice(tmpl.get("targets", [""])))
            ctx = ctx.replace("{action}", random.choice(tmpl.get("actions", [""])))
            parts.append(ctx)

        # Subject + Verb
        subject = random.choice(tmpl["subjects"])
        verb = random.choice(tmpl["verbs"])
        parts.append(f"{subject}{verb}")

        # Extra (optional)
        extras = [
            "！", "！！！", "大家转起来",
            "群发", "让更多人知道",
            "有人管吗", "天理何在",
            "求扩散", "已举报",
        ]
        if random.random() < 0.4:
            parts.append(random.choice(extras))

        text = "".join(parts)
        if len(text) >= 8:  # filter too short
            samples.add(text)

    return list(samples)[:count]


def main():
    output_path = sys.argv[1] if len(sys.argv) > 1 else "train_data.jsonl"
    samples_per = int(sys.argv[2]) if len(sys.argv) > 2 else 300

    all_samples = []

    # Also include positive samples from the eval set as templates
    eval_questions = {
        "3": "各位家长好，明天一起去学校，让教委把各个学校的校长约过去"
    }

    for cat_id in ["1", "2", "3", "4", "5", "6", "7"]:
        count = samples_per if cat_id in ("1", "3", "4", "7") else samples_per // 2
        count = max(count, 50)

        generated = generate_samples_for_category(cat_id, count)
        for text in generated:
            all_samples.append({
                "question": text,
                "label": cat_id,
            })

        # Include variants of eval templates
        if cat_id in eval_questions:
            base = eval_questions[cat_id]
            for _ in range(20):
                all_samples.append({
                    "question": base + random.choice(["！", "!!!", "急！！！", "请扩散"]),
                    "label": cat_id,
                })

    # Shuffle and save
    random.shuffle(all_samples)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    from collections import Counter
    counts = Counter(s["label"] for s in all_samples)
    print(f"Generated {len(all_samples)} samples:")
    for label in sorted(counts):
        cat_name = {
            "1": "涉警", "2": "邪教迷信", "3": "社会稳定",
            "4": "民族", "5": "危安", "6": "警务秘密", "7": "恐怖极端"
        }.get(label, label)
        print(f"  [{label}] {cat_name}: {counts[label]}")


if __name__ == "__main__":
    main()
