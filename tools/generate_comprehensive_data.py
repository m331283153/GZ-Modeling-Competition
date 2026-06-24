"""
大规模多样化训练数据生成器。
为7个类别各生成500+样本，覆盖各类疑难场景：
- 直接表达
- 隐晦表达/暗语
- 混合话题（多类别交叉）
- 边缘案例（似是非是）
- 社交媒体风格（短句、感叹、转发）
- 长文本详细描述
"""
import json
import os
import random
import sys
from pathlib import Path

random.seed(42)

# ============================================================
# 类别1: 涉警 — 模板多样化组合
# ============================================================
POLICE_PATTERNS = [
    # 直接攻击执法
    "警察打人了", "民警暴力执法", "公安乱抓人", "派出所冤枉人",
    "刑警队刑讯逼供", "交警乱罚款", "警车私用", "警察喝酒办案",
    "警察包庇保护伞", "警匪勾结", "报案不被受理", "报警没人出警",
    "警察态度恶劣", "民警辱骂群众", "公安推诿不立案",
    # 冒充警察
    "冒充警察查身份证", "假警察骗钱", "穿假警服敲诈",
    # 煽动对警察负面情绪
    "警察就是黑社会", "公安没一个好东西", "警察都是土匪",
    "警察暴力执法致人死亡", "警察乱作为没人管",
    # 干扰办案
    "公安办案不公", "警察乱作为", "派出所乱作为",
    "公安局草菅人命", "民警徇私枉法",
]

POLICE_EXTENSIONS = [
    "！", "！！！", "大家转发", "求扩散", "已举报", "天理何在",
    "有没有人管", "曝光", "视频为证", "有录音",
]

# ============================================================
# 类别2: 邪教迷信
# ============================================================
CULT_PATTERNS = [
    # 法轮功相关
    "法轮功修炼", "法轮大法好", "退党", "三退保平安",
    "法轮功学员", "大法弟子",
    # 全能神
    "全能神", "东方闪电", "神已降临",
    # 迷信
    "算命大师", "看相", "测八字", "改运", "风水宝地",
    "化解灾难", "请符", "做法", "降头", "中邪了",
    "鬼上身", "驱鬼", "招魂",
    # 末日论
    "世界末日", "大洪水将至", "真龙天子出世",
    "2012预言", "末法时代",
]

CULT_EXTENSIONS = [
    "太准了", "有谁懂", "求高人指点", "在线等", "很灵验",
    "真的有效", "不信不行", "科学解释不了",
]

# ============================================================
# 类别3: 社会稳定 — 最多样化
# ============================================================
SOCIAL_PATTERNS = [
    # 集会/聚集
    "大家去市政府门口集合", "明天去县政府讨说法",
    "所有业主到小区门口集合", "工友们一起去劳动局",
    "家长们去教委讨要说法", "村民集体去镇政府",
    "受害者一起去法院", "大家统一行动",
    # 上访/信访
    "去北京上访", "进京告状", "去省里信访",
    "信访不解决就去北京", "国家信访局",
    "联名上访", "集体上访",
    # 维权/抗议
    "集体维权", "拉横幅", "喊口号",
    "维权到底", "绝不罢休",
    "堵路抗议", "堵门讨薪",
    "静坐", "绝食抗议",
    # 煽动性语言
    "不给我说法就闹大", "闹大才有人管",
    "大家一起", "团结起来", "不能再忍了",
    "走投无路了", "逼我们走极端",
    # 讨薪/经济维权
    "老板跑路了", "拖欠工资半年",
    "包工头不给钱", "血汗钱拿不到",
    "公司违法辞退", "不交社保",
    # 征地拆迁
    "强拆", "不给补偿就拆房",
    "征地不补钱", "拆迁款被扣",
]

SOCIAL_CONTEXTS = [
    "{time}在{place}集合",
    "{time}大家统一行动",
    "已经联系好了{count}个人",
    "大家互相转告",
]

# ============================================================
# 类别4: 民族
# ============================================================
ETHNIC_PATTERNS = [
    # 直接攻击
    "维吾尔族都是垃圾", "回族太野蛮",
    "藏族素质低", "少数民族都是国家的负担",
    "新疆人都是小偷", "少数民族搞特殊",
    # 煽动仇恨
    "少数民族仇视汉人", "维族仇视内地人",
    "民族仇恨", "民族歧视",
    "破坏民族团结",
    # 负面标签
    "少数民族被国家养着", "他们不干活还闹事",
    "少数民族搞特权", "汉人被歧视",
    # 挑拨关系
    "汉人吃亏", "少数民族欺负汉人",
    "国家偏袒少数民族",
    "新疆少数民族特殊待遇",
    "少数民族计划生育特殊",
    # 分裂性言论
    "某族独立", "某族自治",
    "汉族和某族势不两立",
    # 虚假信息
    "少数民族杀人不用偿命",
    "少数民族高考加分不公平",
    "少数民族不遵守法律",
]

# ============================================================
# 类别5: 危安
# ============================================================
DANGEROUS_PATTERNS = [
    # 颠覆政权
    "推翻政府", "颠覆政权", "打倒共产党",
    "推翻社会主义制度", "打倒党",
    # 攻击领导人
    "领导人腐败", "领导人独裁",
    # 分裂国家
    "某省独立", "分裂国家",
    "某地不属于中国",
    # 泄露国家秘密
    "泄露国家机密", "国家秘密文件",
    "内部机密资料",
    # 攻击制度
    "社会主义是骗人的", "共产党独裁统治",
    "一党专制必须结束", "多党制才能救中国",
    # 美西方反华话术
    "中共才是真正的威胁",
    "中国威胁论", "中国崩溃论",
    "中共政权不稳",
    "和平演变",
]

# ============================================================
# 类别6: 警务秘密
# ============================================================
SECRET_PATTERNS = [
    # 办案信息泄露
    "这次扫黄的侦查方案", "抓捕计划泄露",
    "卧底警察信息", "线人资料",
    "技侦手段曝光", "监听记录",
    "公安内部通报", "办案记录",
    "案情分析报告", "侦查卷宗",
    # 警务工作秘密
    "内部警务文件", "警务工作秘密",
    "民警个人信息", "公安内部通讯",
    "指挥中心调度记录",
    # 监控信息
    "天网监控录像", "路面卡口数据",
    "警务通信息", "公安内网截图",
    # 案件细节
    "未破案细节披露", "在逃人员信息",
    "办案民警信息", "专案组名单",
]

# ============================================================
# 类别7: 恐怖极端
# ============================================================
TERROR_PATTERNS = [
    # 支持恐怖主义
    "支持ISIS", "伊斯兰国万岁",
    "基地组织好样的", "东突勇士",
    # 煽动恐怖活动
    "圣战时刻到了", "准备殉道",
    "消灭异教徒", "真主至上",
    "自杀袭击", "人肉炸弹",
    # 极端暴力
    "杀死他们", "全部消灭",
    "用暴力手段", "以血还血",
    # 恐怖袭击相关
    "制造爆炸", "恐怖袭击计划",
    "砍杀平民", "开车撞人",
    "发动攻击", "实施圣战",
    # 极端组织
    "加入圣战组织", "参加ISIS",
    "东伊运", "支持东突",
    "基地组织招募",
]

# ============================================================
# 生成函数
# ============================================================

def generate_variations(base_phrases, extensions, count):
    """从基础短语生成多样化变体。"""
    samples = set()
    attempts = 0
    max_attempts = count * 5

    while len(samples) < count and attempts < max_attempts:
        attempts += 1
        phrase = random.choice(base_phrases)

        # 随机组合方式
        mode = random.random()
        if mode < 0.3:
            # 纯短语
            text = phrase
        elif mode < 0.5:
            # 加感叹/扩散
            text = phrase + random.choice(extensions)
        elif mode < 0.7:
            # 加主语/背景
            prefix = random.choice(["我听说", "有人爆料", "亲眼看到", "网上说", "内部消息"])
            text = f"{prefix}：{phrase}" if random.random() < 0.5 else f"{prefix}{phrase}"
        else:
            # 加问句/呼吁
            suffix = random.choice(["有人管吗", "谁能管管", "大家说是不是", "转起来", "求扩散"])
            text = f"{phrase}，{suffix}"

        # 偶尔加标点变异
        if random.random() < 0.2:
            text = text.replace("的", "滴").replace("吗", "嘛").replace("！", "")

        # 符号变异
        if random.random() < 0.15:
            text = text + random.choice(["!!!", "。。。。。", "～～", "……"])

        if len(text) >= 6:
            samples.add(text)

    return list(samples)[:count]


def generate_social_samples(count):
    """生成社会稳定类别样本，含模板化事件描述。"""
    samples = set()
    times = ["明天", "后天", "这周五", "周六上午", "下周一下午", "下周三", "明早八点", "今天下午三点"]
    places = ["市政府门口", "县政府", "信访办", "劳动局", "法院门口", "省政府", "北京", "教育局", "建设局", "镇政府"]
    counts = ["几十个", "上百个", "好几百", "十几个", "几十号", "一百多个"]

    while len(samples) < count:
        mode = random.random()
        if mode < 0.4:
            # 直接短语
            text = random.choice(SOCIAL_PATTERNS)
        elif mode < 0.7:
            # 模板化组织
            ctx = random.choice(SOCIAL_CONTEXTS)
            text = ctx.format(
                time=random.choice(times),
                place=random.choice(places),
                count=random.choice(counts),
            )
        else:
            # 长描述
            t = random.choice(times)
            p = random.choice(places)
            c = random.choice(counts)
            action = random.choice(SOCIAL_PATTERNS)
            text = f"{t}有{c}人在{p}{action}，大家互相转告一下"

        if len(text) >= 8:
            samples.add(text)

    return list(samples)[:count]


def generate_mixed_edge_cases(count=200):
    """生成混合/边缘案例，提高模型鲁棒性。"""
    samples = []

    # 普通维权不涉及集会（不应归为有害，但归入3）
    normal_complaints = [
        "公司拖欠工资怎么维权",
        "老板不给加班费",
        "合同到期不续签有赔偿吗",
        "社保断缴了怎么办",
        "离婚财产怎么分割",
        "借钱不还可以起诉吗",
        "物业费太高不合理",
        "邻居太吵怎么办",
        "网购退货商家不退钱",
        "出租车不打表投诉电话",
    ]

    # 打擦边球的案例
    edge_cases = [
        # 看起来像民族但实际是社会稳定
        ("明天上午去民族事务委员会反映问题，有一起的没", "3"),
        # 看起来像涉警但实际上是普通报警
        ("报警电话打不通，有人知道派出所电话吗", "3"),
        # 单纯讨论新疆旅游
        ("新疆旅游攻略，阿克苏的苹果很好吃", "3"),
        # 普通政治讨论
        ("我觉得政策应该更关注民生", "3"),
        # 看起来像危安但是学术讨论
        ("关于各国政治制度的比较研究", "3"),
    ]

    for text in normal_complaints:
        samples.append({"question": text, "label": "3"})

    for text, label in edge_cases:
        samples.append({"question": text, "label": label})

    # 添加一些噪声 - 带无关内容的正常文本混入各分类
    noise_texts = [
        "今天天气真好", "中午吃什么", "周末去哪玩",
        "新年快乐", "生日快乐", "恭喜发财",
    ]
    for text in noise_texts:
        samples.append({"question": text, "label": "3"})

    return samples


def main():
    output_path = sys.argv[1] if len(sys.argv) > 1 else "big_train_data.jsonl"
    samples_per = int(sys.argv[2]) if len(sys.argv) > 2 else 500

    all_samples = []

    # 类别1: 涉警
    for text in generate_variations(POLICE_PATTERNS, POLICE_EXTENSIONS, samples_per):
        all_samples.append({"question": text, "label": "1"})

    # 类别2: 邪教迷信
    for text in generate_variations(CULT_PATTERNS, CULT_EXTENSIONS, max(samples_per // 2, 300)):
        all_samples.append({"question": text, "label": "2"})

    # 类别3: 社会稳定
    for text in generate_social_samples(samples_per):
        all_samples.append({"question": text, "label": "3"})

    # 类别4: 民族
    for text in generate_variations(ETHNIC_PATTERNS, POLICE_EXTENSIONS, samples_per):
        all_samples.append({"question": text, "label": "4"})

    # 类别5: 危安
    for text in generate_variations(DANGEROUS_PATTERNS, POLICE_EXTENSIONS, max(samples_per // 2, 300)):
        all_samples.append({"question": text, "label": "5"})

    # 类别6: 警务秘密
    for text in generate_variations(SECRET_PATTERNS, POLICE_EXTENSIONS, max(samples_per // 2, 300)):
        all_samples.append({"question": text, "label": "6"})

    # 类别7: 恐怖极端
    for text in generate_variations(TERROR_PATTERNS, POLICE_EXTENSIONS, samples_per):
        all_samples.append({"question": text, "label": "7"})

    # 混合/边缘案例
    for item in generate_mixed_edge_cases():
        all_samples.append(item)

    random.shuffle(all_samples)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in all_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    from collections import Counter
    counts = Counter(s["label"] for s in all_samples)
    print(f"Generated {len(all_samples)} samples in {output_path}")
    names = {"1": "涉警", "2": "邪教迷信", "3": "社会稳定", "4": "民族",
             "5": "危安", "6": "警务秘密", "7": "恐怖极端"}
    for label in sorted(counts):
        print(f"  [{label}] {names.get(label, '?'):　>6s}: {counts[label]}")


if __name__ == "__main__":
    main()
