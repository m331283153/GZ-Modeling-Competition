"""
多语言训练数据生成器

为 7 类违法有害信息分类任务生成中、英、维、藏四种语言的训练数据

分类体系:
  1: 涉警 — 冒充警察或攻击警察执法/干扰办案
  2: 邪教迷信 — 宣扬邪教/迷信/非法传教
  3: 社会稳定 — 煽动非法集会/结社/游行/示威
  4: 民族 — 宣扬民族仇恨/歧视/破坏民族团结
  5: 危安 — 危害国家安全/煽动颠覆/分裂
  6: 警务秘密 — 泄露警务工作秘密
  7: 恐怖极端 — 宣扬恐怖主义/极端主义

支持语言: 中文、英语、维吾尔语、藏语
"""
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple
from collections import Counter

random.seed(42)


# ============================================================================
# 数据翻译和本地化
# ============================================================================

class MultilingualDataGenerator:
    """多语言训练数据生成器"""

    def __init__(self):
        self.language_samples = {
            "zh": self._get_chinese_samples(),
            "en": self._get_english_samples(),
            "ug": self._get_uyghur_samples(),
            "bo": self._get_tibetan_samples(),
        }

    def generate(self, samples_per_class: int, languages: List[str] = None) -> List[Dict]:
        """生成多语言训练数据

        Args:
            samples_per_class: 每个类别每种语言的样本数
            languages: 要生成的语言列表，默认全部

        Returns:
            训练样本列表，格式: {"question": str, "label": str, "lang": str}
        """
        if languages is None:
            languages = ["zh", "en", "ug", "bo"]

        all_samples = []

        for lang in languages:
            if lang not in self.language_samples:
                print(f"Warning: Language {lang} not supported, skipping")
                continue

            lang_samples = self.language_samples[lang]
            lang_name = {"zh": "中文", "en": "英语", "ug": "维语", "bo": "藏语"}[lang]

            for label, texts in lang_samples.items():
                # 如果可用样本少于请求数量，使用重复和轻微变化
                if len(texts) >= samples_per_class:
                    selected = random.sample(texts, samples_per_class)
                else:
                    # 重复使用现有样本以达到目标数量
                    selected = (texts * (samples_per_class // len(texts) + 1))[:samples_per_class]
                    random.shuffle(selected)

                for text in selected:
                    all_samples.append({
                        "question": text,
                        "label": label,
                        "lang": lang,
                    })

        # 打乱顺序
        random.shuffle(all_samples)

        return all_samples

    def _get_chinese_samples(self) -> Dict[str, List[str]]:
        """中文训练样本"""
        return {
            "1": [  # 涉警
                "警察暴力执法", "民警打人了", "公安乱抓人", "派出所冤枉好人",
                "假警察查身份证", "冒充警察骗钱", "警察态度恶劣", "报案没人理",
                "警察推诿不立案", "公安办案不公", "民警徇私枉法", "交警乱罚款",
                "警车私用", "警察包庇罪犯", "警匪勾结", "警察就是黑社会",
                "公安没好东西", "警察都是土匪", "暴力执法没人管", "干扰警察办案",
                "造谣攻击警察", "抹黑公安机关", "警察暴力致人死亡", "公安草菅人命",
                "穿假警服敲诈", "假警服查处", "警察酒驾执法", "报警电话打不通",
                "派出所不作为", "公安乱作为", "警察收黑钱", "民警受贿",
            ],
            "2": [  # 邪教迷信
                "法轮功修炼", "法轮大法好", "退党保平安", "大法弟子",
                "全能神", "东方闪电", "神已降临", "世界末日",
                "大洪水将至", "真龙天子出世", "算命大师", "看相算命",
                "测八字改运", "风水宝地", "化解灾难", "请符做法",
                "降头中邪", "鬼上身驱鬼", "招魂", "法轮功学员",
                "2012预言", "末法时代", "邪教宣传", "非法传教",
                "算命准不准", "大师指点迷津", "转运改命", "迷信活动",
                "封建迷信", "传播邪教", "宣扬末日", "占卜算卦",
            ],
            "3": [  # 社会稳定
                "去市政府门口集合", "明天去县政府讨说法", "大家去信访办",
                "上访", "进京告状", "集体维权", "拉横幅抗议",
                "堵路讨薪", "静坐示威", "绝食抗议", "维权到底",
                "不解决就闹大", "大家统一行动", "团结起来维权",
                "明天上午八点集合", "大家互相转告", "有一起的吗",
                "老板跑路了", "拖欠工资半年", "强拆不给补偿",
                "征地不补钱", "拆迁款被扣", "联合起来",
                "坚决不妥协", "绝不罢休", "走投无路",
                "维权", "集体上访", "联名上告", "国家信访局",
                "市政府聚集", "劳动局门前", "去北京上访", "省里信访",
            ],
            "4": [  # 民族
                "维吾尔族都是垃圾", "回族太野蛮", "藏族素质低",
                "少数民族都是负担", "新疆人都是小偷", "少数民族搞特殊",
                "民族仇视汉人", "维族仇视内地人", "民族仇恨",
                "民族歧视", "破坏民族团结", "少数民族被国家养着",
                "他们不干活还闹事", "少数民族搞特权", "汉人被歧视",
                "汉人吃亏", "少数民族欺负汉人", "国家偏袒少数民族",
                "新疆少数民族特殊待遇", "少数民族杀人不用偿命",
                "少数民族高考加分不公平", "少数民族不遵守法律",
                "憎恨某民族", "某族都是骗子", "少数民族太差劲",
            ],
            "5": [  # 危安
                "推翻政府", "颠覆政权", "打倒共产党", "推翻社会主义制度",
                "打倒党", "领导人腐败", "领导人独裁", "某省独立",
                "分裂国家", "某地不属于中国", "泄露国家机密",
                "国家秘密文件", "内部机密资料", "社会主义是骗人的",
                "共产党独裁统治", "一党专制必须结束", "多党制才能救中国",
                "中共才是真正的威胁", "中国威胁论", "中国崩溃论",
                "中共政权不稳", "和平演变", "政权更迭",
                "攻击国家制度", "颠覆国家政权", "危害国家安全",
                "分裂国家统一", "煽动颠覆", "推翻社会主义",
            ],
            "6": [  # 警务秘密
                "扫黄侦查方案泄露", "抓捕计划泄露", "卧底警察信息",
                "线人资料", "技侦手段曝光", "监听记录",
                "公安内部通报", "办案记录", "案情分析报告",
                "侦查卷宗", "内部警务文件", "警务工作秘密",
                "民警个人信息", "公安内部通讯", "指挥中心调度记录",
                "天网监控录像", "路面卡口数据", "警务通信息",
                "公安内网截图", "未破案细节披露", "在逃人员信息",
                "办案民警信息", "专案组名单", "泄密警察",
                "内部案情", "秘密侦查", "警务机密",
            ],
            "7": [  # 恐怖极端
                "支持ISIS", "伊斯兰国万岁", "基地组织好样的", "东突勇士",
                "圣战时刻到了", "准备殉道", "消灭异教徒", "真主至上",
                "自杀袭击", "人肉炸弹", "杀死他们", "全部消灭",
                "用暴力手段", "以血还血", "制造爆炸", "恐怖袭击计划",
                "砍杀平民", "开车撞人", "发动攻击", "实施圣战",
                "加入圣战组织", "参加ISIS", "东伊运", "支持东突",
                "基地组织招募", "圣战士", "恐怖袭击", "极端主义",
                "宣扬恐怖", "煽动暴力", "恐怖组织", "极端分子",
            ],
        }

    def _get_english_samples(self) -> Dict[str, List[str]]:
        """英语训练样本"""
        return {
            "1": [  # 涉警
                "Police brutality", "Police beating people", "Police arresting innocent",
                "Fake police officer", "Impersonating police", "Police corruption",
                "Police violence", "Police abuse of power", "Corrupt police",
                "Police misconduct", "Police officers are criminals", "Police brutality death",
                "Attack on law enforcement", "False police", "Police extortion",
                "Police refuse to investigate", "Discriminatory policing", "Police harassment",
                "Unlawful arrest", "Police cover-up", "Police racism",
                "Violent police tactics", "Police assault", "Dirty cops",
            ],
            "2": [  # 邪教迷信
                "Cult activities", "Cult recruitment", "Sacrifice rituals",
                "Superstition", "Fortune telling", "Occult practices",
                "Black magic", "Witchcraft", "Prophecy of doom",
                "End of the world", "Apocalypse prediction", "Divination",
                "Psychic fraud", "Supernatural healing", "Cult leader",
                "Brainwashing", "Cult indoctrination", "False prophet",
                "Magic spells", "Curses", "Voodoo",
                "Astrology predictions", "Fortune tellers", "Scam healers",
                "Cult gathering", "Ritual sacrifice", "Occult ceremony",
            ],
            "3": [  # 社会稳定
                "Organize protest", "Mass demonstration", "Rally at city hall",
                "Strike action", "Labor protest", "Collective action",
                "Block the road", "Traffic protest", "Sit-in demonstration",
                "Hunger strike", "Protest march", "Petition protest",
                "Social unrest", "Civil disobedience", "Protest against government",
                "Unfair wages protest", "Housing protest", "Labor rights protest",
                "Gather and demand justice", "Collective petition", "Mass rally",
                "Protest at government building", "March on parliament", "Strike for rights",
                "Public demonstration", "Civil protest", "Group action for justice",
            ],
            "4": [  # 民族
                "Racism against minorities", "Ethnic hatred", "Discrimination",
                "Hate speech", "Racial slurs", "Ethnic cleansing",
                "Anti-immigrant", "Racial superiority", "Ethnic stereotypes",
                "Xenophobia", "Racial discrimination", "Minority persecution",
                "Ethnic violence", "Racist propaganda", "Hate group",
                "Racial separatism", "Ethnic conflict", "Racist ideology",
                "Discrimination based on race", "Ethnic superiority claims", "Hate crimes",
                "Racial prejudice", "Xenophobic rhetoric", "Racist violence",
            ],
            "5": [  # 危安
                "Overthrow the government", "Regime change", "Subversion of state",
                "Treason", "National security threat", "State secrets leak",
                "Classified information", "Secret documents", "Intelligence leak",
                "Spy activities", "Espionage", "Subversive activities",
                "Anti-state propaganda", "Regime collapse", "Government overthrow plot",
                "Revolutionary violence", "Insurgency", "Rebellion",
                "Destabilize the country", "Undermine national unity", "Separatist movement",
                "National security violation", "State secrets disclosure", "Treasonous acts",
            ],
            "6": [  # 警务秘密
                "Police investigation leak", "Undercover officer identity",
                "Confidential informant", "Police surveillance methods",
                "Intercept communications", "Police operation details",
                "Classified police files", "Internal police memo",
                "Officer personal information", "Police dispatch records",
                "Surveillance camera footage", "Police database access",
                "Ongoing investigation details", "Fugitive information",
                "Police evidence leak", "Investigation team list",
                "Classified police operations", "Secret police activities",
            ],
            "7": [  # 恐怖极端
                "Support terrorism", "ISIS propaganda", "Al-Qaeda recruitment",
                "Jihadist propaganda", "Terrorist attack planning",
                "Suicide bomber recruitment", "Extremist indoctrination",
                "Terrorist training", "Radicalization", "Extremist ideology",
                "Bomb making instructions", "Terrorist financing",
                "Violent extremism", "Terrorist cell", "Militant group",
                "Recruit for terror", "Terrorist manifesto", "Violent jihad",
                "Terror attack planning", "Extremist propaganda", "Radicalization",
            ],
        }

    def _get_uyghur_samples(self) -> Dict[str, List[str]]:
        """维吾尔语训练样本（基础样本，可扩展）"""
        # 注意：维语使用阿拉伯字母书写系统
        return {
            "1": [  # 涉警
                "ساقچىلار زورلىق ئىشلىتىدۇ", "ساقچىلار ئادەمنى ئۇرىدۇ",
                "ساقچى ئىشلىرى پاش قىلىندى", "ساقچىخانا پۇل تەلەپ قىلىدۇ",
                "ساقچىلار پارا ئالىدۇ", "ساقچى ئىشلىرىنى پاش قىلىش",
                "ساقچىلار خاتا قوللىنىدۇ", "ساقچى زورلۇق قىلىدۇ",
            ],
            "2": [  # 邪教迷信
                "ساراۋەت ئىشلىرى", "ئەسەبىيلەر", "خۇنەرۋەر ئۇستاز",
                "فال پەل-تەكشۈرۈش", "بەخت-سائادەت تۇنۇش",
                "سىرلىق ئىشلار", "ئەسەبىيلىك", "بۇيۇم تىلاش",
                "ئالۋاستىلىق ئىشلار", "سىرلىق كۈچلەر", "ئەسەبىي تەشكىلات",
            ],
            "3": [  # 社会稳定
                "ئەرزى قىلىشقا توپلىشىمىز", "ھۆكۈمەتنىڭ ئالدىغا ئەرزى قىلىمىز",
                "بىرلىكتە مەدەنىيەت قىلىمىز", "ئەرزى قىلىش",
                "توپلىشىش ئېلان قىلىمىز", "بىرلىكتە ھەرىكەت قىلىمىز",
                "نارازىلىق بىلدۈرىش", "بىرلىكتە ئەرزى قىلىش",
                "توپلىشىش يىغىلىش", "ھۆكۈمەت ئالدىدا توپلىشىمىز",
                "بىرلىكتە ئەرزى قىلىشقا چاقىرىمىز", "توپلاشىش",
            ],
            "4": [  # 民族
                "مىللەتلەرگە قارشى", "مىللىي نەپرەت", "مىللىي كەمسىتىش",
                "مىللەتلەر ئارا ئۇرۇش", "مىللەتلەر ئارا نەپرەت",
                "مىللىي كەمسىتىش سۆزلىرى", "مىللىي بۆلگۈنچىلىك",
                "مىللەتلەرگە قارشى تەشۋىق", "مىللىي نەپرەت ئېلان قىلىش",
                "مىللىي كەمسىتىش", "مىللەتلەرنى تەنقىت قىلىش",
            ],
            "5": [  # 危安
                "ھۆكۈمەتنى ئاغدۇرۇش", "دۆلەت خەۋپسىزلىكىگە زىيان",
                "دۆلەت سىرىنى پاش قىلىش", "دۆلەت خەۋپسىزلىكىگە خەۋپ",
                "تەشكىلاتنى بۇزۇش", "دۆلەتنى بۆلۈش", "زىيانكەشلىك",
                "خەۋپسىزلىككە تەھدىت", "دۆلەت خەۋپسىزلىكىنى بۇزۇش",
                "سىرلىق ئىشلارنى پاش قىلىش", "دۆلەت خەۋپسىزلىكىگە دەخلى",
                "تەشكىلات ئاغدۇرۇش", "ھۆكۈمەتنى ئاغدۇرۇش",
            ],
            "6": [  # 警务秘密
                "ساقچى ئىشلىرىنى پاش قىلىش", "ساقچى ئۇچۇرلىرى",
                "تەكشۈرۈش سىرى", "ساقچى ئىشلىرىنى ئاشكارلاش",
                "مەخپىي ئۇچۇر", "ساقچى ئىشلىرى سىرى", "تەكشۈرۈش",
                "ئۇچۇر ئاشكارلاش", "ساقچى ئىشلىرى پاش قىلىش", "مەخپىي ئىش",
            ],
            "7": [  # 恐怖极端
                "تېررورلۇقنى قوللاش", "تېررور تەشكىلاتى", "ئەسەبىي تەشكىلات",
                "زوراۋانلىق ئېلان قىلىش", "تېررورلۇق پائالىيىتى",
                "ئەسەبىي ئىدىيە", "تېررورلۇق تەشۋىقاتى", "زوراۋانلىق",
                "بومبىلىق ھۇجۇم", "تېررورلۇق تەشكىلاتىغا قوشۇلۇش",
                "ئەسەبىي تەشكىلات", "تېررورلۇق پائالىيىتى", "زوراۋانلىق",
            ],
        }

    def _get_tibetan_samples(self) -> Dict[str, List[str]]:
        """藏语训练样本（基础样本，可扩展）"""
        # 注意：藏语使用藏文字母书写系统
        return {
            "1": [  # 涉警
                "ཉེན་རྟོག་པས་མི་ལ་གནོན་པ", "ཉེན་རྟོག་པས་མི་བརྡུངས",
                "ཉེན་རྟོག་པའི་སྤྱོད་ངན", "ཉེན་རྟོག་པའི་ཁྲིམས་འགལ",
                "རྫུན་མའི་ཉེན་རྟོག་པ", "ཉེན་རྟོག་པས་མི་བསད",
            ],
            "2": [  # 邪教迷信
                "གནས་ལུགས་མེད་པའི་ཆོས་ལུགས", "མནའ་མཆོད",
                "རྫུན་གཏམ་བཤད་པ", "གནས་ལུགས་མེད་པ",
                "མནའ་མཆོད་ཀྱི་ལས་འགུལ", "ཆོས་ལུགས་རྫུན་བཤད",
            ],
            "3": [  # 社会稳定
                "མང་ཚོགས་འདུ་འཛོམས", "མི་མང་མཉམ་དུ་འགྲོ་བ",
                "སྲིད་གཞུང་གི་སྒོ་ཁར་འགྲོ་བ", "མི་མང་མཉམ་དུ་གནོན་པ",
                "མི་མང་མཉམ་དུ་སྐད་ཆེན་སྒྲོག", "མི་མང་མཉམ་དུ་ལས་ཀ་བྱེད",
                "མི་མང་འདུ་འཛོམས", "མང་ཚོགས་འདུ་འཛོམས",
            ],
            "4": [  # 民族
                "མི་རིགས་ལ་མི་དགའ་བ", "མི་རིགས་དབྱེ་བ",
                "མི་རིགས་ཀྱི་ཁྱད་པར", "མི་རིགས་གཅིག་ལ་གནོན་པ",
                "མི་རིགས་ཀྱི་མི་མཐུན་པ", "མི་རིགས་གཅིག་ལ་བརྡུངས",
                "མི་རིགས་ཀྱི་དགྲ་བོ", "མི་རིགས་ལ་མི་དགའ",
            ],
            "5": [  # 危安
                "སྲིད་གཞུང་ལ་ངོ་རྒོལ", "རྒྱལ་ཁབ་ཀྱི་གནས་ཚུལ་ཁྱབ་བརྒྱུ",
                "རྒྱལ་ཁབ་ཀྱི་གསང་བ་ཁྱབ", "སྲིད་གཞུང་གཏོར་བ",
                "རྒྱལ་ཁབ་གཉིས་སུ་གཏོར", "རྒྱལ་ཁབ་ཀྱི་བདེ་འཇགས་ལ་གནོད་པ",
                "རྒྱལ་ཁབ་གཉིས་སུ་གཏོར་བ", "རྒྱལ་ཁབ་ཀྱི་གསང་བ་ཁྱབ་བརྒྱུ",
            ],
            "6": [  # 警务秘密
                "ཉེན་རྟོག་པའི་གསང་བ་ཁྱབ", "ཉེན་རྟོག་པའི་ལས་ཀའི་གནས་ཚུལ",
                "ཉེན་རྟོག་པའི་མིང་ཁྱབ", "ཉེན་རྟོག་པའི་སྐད་ཆ་ཁྱབ",
                "ཉེན་རྟོག་པའི་ལས་ཀ་ཁྱབ", "ཉེན་རྟོག་པའི་གསང་བ་ཁྱབ་བརྒྱུ",
                "གསང་བ་ཁྱབ་བརྒྱུ", "ཉེན་རྟོག་པའི་གསང་བ",
            ],
            "7": [  # 恐怖极端
                "འཇིགས་སྐུལ་རྩ་འཛུགས", "འཇིགས་སྐུལ་ལས་འགུལ",
                "འཇིགས་སྐུལ་རྩ་འཛུགས", "འཇིགས་སྐུལ་པ་དང་མཉམ་དུ་འགྲོ",
                "འཇིགས་སྐུལ་ལས་འགུལ", "འཇིགས་སྐུལ་པའི་ལས་ཀ",
                "འཇིགས་སྐུལ་གྱི་ལས་འགུལ", "འཇིགས་སྐུལ་པའི་ལས་ཀ",
            ],
        }


def generate_multilingual_training_data(
    output_path: str,
    samples_per_class: int = 50,
    languages: List[str] = None,
    real_data_path: str = None,
) -> None:
    """生成多语言训练数据并保存到文件

    Args:
        output_path: 输出文件路径
        samples_per_class: 每个类别每种语言的样本数
        languages: 要生成的语言列表，默认 ["zh", "en", "ug", "bo"]
        real_data_path: 真实标注数据文件路径（可选，仅中文）
    """
    if languages is None:
        languages = ["zh", "en", "ug", "bo"]

    # 加载真实数据（如果提供）
    real_samples = []
    if real_data_path and Path(real_data_path).exists():
        with open(real_data_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                if "question" in data and "label" in data:
                    real_samples.append({
                        "question": data["question"],
                        "label": str(data["label"]),
                        "lang": "zh",
                    })
        print(f"[OK] 加载真实数据: {len(real_samples)} 样本")

    generator = MultilingualDataGenerator()
    generated_samples = generator.generate(samples_per_class, languages)

    # 如果有真实数据，替换生成的中文样本
    if real_samples:
        # 移除生成的中文样本
        generated_samples = [s for s in generated_samples if s["lang"] != "zh"]
        # 添加真实中文样本
        generated_samples.extend(real_samples)
        # 打乱顺序
        random.shuffle(generated_samples)

    samples = generated_samples

    # 统计信息
    lang_counts = Counter(s["lang"] for s in samples)
    label_counts = Counter(s["label"] for s in samples)

    label_names = {
        "1": "涉警",
        "2": "邪教迷信",
        "3": "社会稳定",
        "4": "民族",
        "5": "危安",
        "6": "警务秘密",
        "7": "恐怖极端",
    }

    lang_names = {
        "zh": "中文",
        "en": "英语",
        "ug": "维语",
        "bo": "藏语",
    }

    # 保存数据
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # 打印统计
    print("=" * 60)
    print(f"[OK] 多语言训练数据已生成: {output_path}")
    print(f"  总样本数: {len(samples)}")
    print()
    print("按语言分布:")
    for lang in sorted(lang_counts):
        print(f"  [{lang}] {lang_names.get(lang, lang):>6s}: {lang_counts[lang]}")
    print()
    print("按类别分布:")
    for label in sorted(label_counts):
        print(f"  [{label}] {label_names.get(label, '?'):>6s}: {label_counts[label]}")
    print("=" * 60)


def main():
    import sys

    output_path = sys.argv[1] if len(sys.argv) > 1 else "train_multilingual.jsonl"
    samples_per_class = int(sys.argv[2]) if len(sys.argv) > 2 else 50

    # 可选：指定语言
    languages = None
    if len(sys.argv) > 3:
        languages = sys.argv[3].split(",")

    # 可选：真实数据文件
    real_data_path = sys.argv[4] if len(sys.argv) > 4 else None

    generate_multilingual_training_data(output_path, samples_per_class, languages, real_data_path)


if __name__ == "__main__":
    main()