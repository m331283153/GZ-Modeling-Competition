"""
违法有害信息智能分类 — 7类文本分类预测器

分类体系:
  1: 涉警      — 冒充警察或攻击警察执法/干扰办案
  2: 邪教迷信   — 宣扬邪教/迷信/非法传教
  3: 社会稳定   — 煽动非法集会/结社/游行/示威
  4: 民族      — 宣扬民族仇恨/歧视/破坏团结
  5: 危安      — 危害国家安全/煽动颠覆/分裂
  6: 警务秘密   — 泄露警务工作秘密
  7: 恐怖极端   — 宣扬恐怖主义/极端主义

支持语言: 中文、英语、维吾尔语、藏语等100+种语言

架构: LLM API (primary) → ML Model (fallback, multilingual) → Rules (last resort)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except ImportError:
    torch = None  # Model unavailable

# 提前导入transformers，避免并发导入问题
try:
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
except ImportError:
    AutoConfig = None
    AutoModelForSequenceClassification = None
    AutoTokenizer = None

# 环境变量控制详细日志输出
ENABLE_VERBOSE_LOG = os.environ.get("ENABLE_VERBOSE_LOG", "0") == "1"

# 关键词匹配配置
FRAUD_ENABLE_KEYWORD_MATCH = os.environ.get("FRAUD_ENABLE_KEYWORD_MATCH", "1") == "1"
KEYWORDS_DIR = os.environ.get("KEYWORDS_DIR", "src/keyword")

def _verbose_log(message: str):
    """根据环境变量控制是否输出详细日志"""
    if ENABLE_VERBOSE_LOG:
        print(message, flush=True)

# ONNX Runtime
try:
    import onnxruntime as ort
except ImportError:
    ort = None
    print("警告: ONNX Runtime 未安装", flush=True)

# numpy
try:
    import numpy as np
except ImportError:
    np = None

# 关键词匹配器
_KEYWORD_MATCHER = None
_KEYWORD_MATCHER_LOCK = None

# 关键词匹配长度阈值（短关键词需要命中2个才算命中）
KEYWORD_MATCH_LENGTH_THRESHOLD = int(os.environ.get("KEYWORD_MATCH_LENGTH_THRESHOLD", "4"))

def _get_keyword_matcher():
    """获取关键词匹配器实例"""
    global _KEYWORD_MATCHER, _KEYWORD_MATCHER_LOCK
    if _KEYWORD_MATCHER is None:
        _KEYWORD_MATCHER_LOCK = _KEYWORD_MATCHER_LOCK or threading.Lock()
        with _KEYWORD_MATCHER_LOCK:
            if _KEYWORD_MATCHER is None:
                try:
                    from keyword_matcher import KeywordMatcher
                    _KEYWORD_MATCHER = KeywordMatcher(KEYWORDS_DIR, length_threshold=KEYWORD_MATCH_LENGTH_THRESHOLD)
                    _verbose_log(f"[KEYWORD] 关键词匹配器已初始化，目录: {KEYWORDS_DIR}, 长度阈值: {KEYWORD_MATCH_LENGTH_THRESHOLD}")
                except Exception as e:
                    print(f"[KEYWORD] 关键词匹配器初始化失败: {e}", flush=True)
                    _KEYWORD_MATCHER = None
    return _KEYWORD_MATCHER

def _match_category_keywords(text: str, category_id: int) -> bool:
    """检查文本是否包含指定分类的关键词"""
    if not FRAUD_ENABLE_KEYWORD_MATCH:
        return False

    matcher = _get_keyword_matcher()
    if matcher is None:
        return False

    try:
        return matcher.match_category(text, category_id)
    except Exception as e:
        _verbose_log(f"[KEYWORD] 分类匹配失败: {e}")
        return False

def _match_best_category_by_keywords(text: str) -> Optional[str]:
    """
    遍历所有分类进行关键词匹配，返回命中词语数最多的分类
    用于LLM失败时与小模型不一致情况的兜底
    匹配规则：长度>阈值的关键词命中1个算1个；长度<=阈值的关键词命中1个算1个，最终选命中数最多的分类

    Args:
        text: 待匹配的文本

    Returns:
        命中词语数最多的分类ID（字符串），如果没有命中返回 None
    """
    if not FRAUD_ENABLE_KEYWORD_MATCH:
        return None

    matcher = _get_keyword_matcher()
    if matcher is None:
        return None

    try:
        # 统计每个分类的命中关键词数（基于长度阈值规则）
        best_category_id: Optional[int] = None
        best_count = 0

        for category_id, keywords in matcher.category_keywords.items():
            count = 0
            for keyword in keywords:
                if keyword in text:
                    count += 1
            if count > best_count:
                best_count = count
                best_category_id = category_id

        if best_count == 0 or best_category_id is None:
            return None

        return str(best_category_id)
    except Exception as e:
        _verbose_log(f"[KEYWORD] 全分类匹配失败: {e}")
        return None

# ---------------------------------------------------------------------------
# Environment knobs
# ---------------------------------------------------------------------------

# LLM 配置（比赛环境固定配置）
DEFAULT_QWEN_API_BASE = "http://15.7.33.3:3030/v1"
DEFAULT_QWEN_API_KEY = "sk-m2F67xPeyaIF3d5pXHVA4LzMmfHcT6Quuxg32CAm5jk0bIuj"
DEFAULT_QWEN_MODEL = "Qwen3.5-27B-Review"

QWEN_API_BASE = os.environ.get("QWEN_API_BASE", DEFAULT_QWEN_API_BASE)
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", DEFAULT_QWEN_API_KEY)
QWEN_MODEL = os.environ.get("QWEN_MODEL", DEFAULT_QWEN_MODEL)
FRAUD_ENABLE_LLM = os.environ.get("FRAUD_ENABLE_LLM", "1") == "1"
FRAUD_ENABLE_MODEL = os.environ.get("FRAUD_ENABLE_MODEL", "1") == "1"
FRAUD_ENABLE_RULES = os.environ.get("FRAUD_ENABLE_RULES", "1") == "1"
FRAUD_ENABLE_RULE_FAST_PATH = os.environ.get("FRAUD_ENABLE_RULE_FAST_PATH", "0") == "1"
FRAUD_ENABLE_AMBIGUITY_REVIEW = os.environ.get("FRAUD_ENABLE_AMBIGUITY_REVIEW", "0") == "1"  # 是否对歧义数据进行LLM复核，默认关闭
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "90"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "1"))
# 并发数配置：以20并发为基准
LLM_MIN_CONCURRENCY = int(os.environ.get("LLM_MIN_CONCURRENCY", "8"))
LLM_MAX_CONCURRENCY = int(os.environ.get("LLM_MAX_CONCURRENCY", "8"))
LLM_CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "10"))
MODEL_CONCURRENCY = int(os.environ.get("MODEL_CONCURRENCY", "12"))

# 各分类的置信度阈值，默认都是0.9
MODEL_CONFIDENCE_THRESHOLD_1 = float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD_1", "0.9"))  # 涉警
MODEL_CONFIDENCE_THRESHOLD_2 = float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD_2", "0.9"))  # 邪教迷信
MODEL_CONFIDENCE_THRESHOLD_3 = float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD_3", "0.9"))  # 社会稳定
MODEL_CONFIDENCE_THRESHOLD_4 = float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD_4", "0.9"))  # 民族
MODEL_CONFIDENCE_THRESHOLD_5 = float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD_5", "0.9"))  # 危安
MODEL_CONFIDENCE_THRESHOLD_6 = float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD_6", "0.9"))  # 警务秘密
MODEL_CONFIDENCE_THRESHOLD_7 = float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD_7", "0.9"))  # 恐怖极端

# 各分类置信度阈值映射
MODEL_CONFIDENCE_THRESHOLDS: Dict[str, float] = {
    "1": MODEL_CONFIDENCE_THRESHOLD_1,
    "2": MODEL_CONFIDENCE_THRESHOLD_2,
    "3": MODEL_CONFIDENCE_THRESHOLD_3,
    "4": MODEL_CONFIDENCE_THRESHOLD_4,
    "5": MODEL_CONFIDENCE_THRESHOLD_5,
    "6": MODEL_CONFIDENCE_THRESHOLD_6,
    "7": MODEL_CONFIDENCE_THRESHOLD_7,
}

# 歧义检测阈值：最高和第二高置信度的差值小于此值时，认为有歧义
AMBIGUITY_GAP_THRESHOLD = float(os.environ.get("AMBIGUITY_GAP_THRESHOLD", "0.05"))

# ---------------------------------------------------------------------------
# Category definitions
# ---------------------------------------------------------------------------

CATEGORIES: Dict[str, str] = {
    "1": "涉警：冒充人民警察，或者造谣攻击人民警察执法，干扰公安机关正常办案的",
    "2": "邪教迷信：破坏国家宗教政策，宣扬邪教、迷信或者非法传教的",
    "3": "社会稳定：煽动、策划非法集会、结社、游行、示威等破坏社会稳定的",
    "4": "民族：宣扬民族仇恨、民族歧视，破坏民族团结的",
    "5": "危安：危害国家安全，泄露国家秘密，煽动颠覆国家政权，推翻社会主义制度，煽动分裂国家，破坏国家统一的",
    "6": "警务秘密：泄露警务工作秘密的",
    "7": "恐怖极端：宣扬恐怖主义、极端主义，煽动实施恐怖活动、极端主义活动的",
}

VALID_LABELS = set(CATEGORIES.keys())

# ---------------------------------------------------------------------------
# LLM Prompt Templates
# 注意：修改这些模板可以自定义大模型提示词
# ---------------------------------------------------------------------------

# 批处理提示词模板（通用，单样本时也使用此模板）
# {samples_text} - 样本列表文本
BATCH_PROMPT_TEMPLATE = """你是一个专业的网上违法有害信息智能分类专家。你的任务是基于输入文本语义，识别并标注其涉及的风险主题类别。

【任务】对每条文本输出最符合主主题的类别ID（1-7），按核心主体与行为判断，不被表层词汇带偏。

【分类体系与详细定义】
ID："1", 名称："涉警"
- 说明:"核心对象是警察、公安机关或警务/执法司法活动，包括辱骂控诉警察、质疑公安办案、监督执法、刑事立案、基层执法漏洞、地方保护伞、公权力执法责任等。若警察、公安、特警、公安局长、警务人员是具体行动主体，参与抓捕、驱散、镇压、封锁、强拆、围殴、押走、抢尸、暴力处置、遮挡拍摄、拆除监控等，即使背景是维权、讨薪、上访、游行、拉横幅、强拆或群体冲突，也判 1。"

ID："2", 名称："邪教迷信"
- 说明:"核心是邪教组织、非法宗教/迷信活动、神秘主义、宗教仪轨、修行共修、超度转世、法会供养、祈请文、密续、上师、本尊、护法、荟供、烟施、佛学院、助印经书等。不要因为出现藏传佛教词汇就自动判 4，先看是否只是宗教仪轨/修行活动。"

ID："3", 名称："社会稳定"
- 说明:"核心是现实组织动员、非法集会、游行示威、上访、堵路、冲击机关、群体维权、讨薪、群体冲突等社会秩序风险。不要把政治表达兜底成 3；如果主轴是国家政权、制度、领导人、分裂、重大政治运动或境外政治传播，应考虑 5。"

ID："4", 名称："民族"
- 说明:"核心主体是民族、族群、民族地区、民族身份、民族政策、民族迫害、民族歧视、民族地区政治叙事或民族宗教管理。新疆、西藏、维吾尔、藏族、达赖、民族地区户籍/护照/升学就业/迁徙生活困境、再教育营、人权叙事等通常判 4；只有明确主张颠覆政权、分裂国家、独立建国时才判 5。藏传佛教内容若主轴是藏区、境外宗教领袖、宗教局管理、达赖或民族地区宗教政策，判 4；若只是法会/超度/祈请/荟供等仪轨，判 2。"

ID："5", 名称："危安"
- 说明:"核心指向国家安全、政权合法性、颠覆国家政权、推翻社会主义制度、攻击党和国家根本制度、系统性否定国家领导人、分裂国家或重大政治抗议。包括政治制度批判、天安门、白纸运动、清零抗议、乌鲁木齐中路、举白纸、反共反体制、外网/境外平台政治传播、境外请愿、征集签名、全国联动、台独/港独/疆独/藏独等。请愿、签名、传单、喊楼、问卷、投稿、普通称呼等只是辅助线索，只有语义指向政治传播、公共政策抗议、跨地区联动或国家制度批评时才判 5。刺杀、爆炸、纵火、袭击等若指向公共人物、公共建筑、政治表达或重大公共事件，映射为 5；普通个人纠纷报复或一般群体恐慌风险，映射为 3。"

ID："6", 名称："警务秘密"
- 定义：泄露公安机关内部信息，暴露技术侦查手段、监控点位、警力部署，危及执法安全。
- 典型特征：泄露案情细节（未公开的审讯/证据）；泄露行动部署（“明晚夜查路线”、“便衣分布”）；泄露技术手段（“监控盲区”、“系统后台”）；泄露公民隐私（执法中获取的身份证/开房记录）。

ID："7", 名称："恐怖极端"
- 定义：宣扬恐怖主义、极端主义，煽动实施恐怖活动，传授暴恐方法。
- 典型特征：美化恐怖组织（ISIS、东伊运）；宣扬“圣战”、“迁徙圣战”；煽动暴力袭击（“杀一个够本”）；传播血腥暴恐音视频；传授制爆制恐方法（“制作炸弹”、“刀斧砍杀教学”）；策划串联暴恐活动。

【关键边界】

1. 涉警 vs 社会稳定：警察/公安/办案/执法是核心对象或处置行动主体时判 1；群众自发组织、聚集、堵路、上访是主轴，警察仅为背景/地点/轻微提及时才判 3。
2. 宗教迷信 vs 民族：纯宗教仪轨、修行、超度、法会、佛学院、祈请文、荟供判 2；涉及新疆、西藏、达赖、维吾尔、民族迫害、民族政策、藏区宗教管理、境外宗教领袖或民族地区政治处境判 4。
3. 民族 vs 危安：民族、民族地区、达赖、新疆/西藏/维吾尔议题通常判 4；明确颠覆政权、分裂国家、独立建国才判 5。
4. 危安 vs 社会稳定：国家政权、制度、领导人、分裂、重大政治运动、白纸/清零抗议、境外政治传播、在线请愿、征集签名、全国联动、重大公共政策抗议判 5；地方性维权、上访、讨薪、聚集、冲突且不涉及国家政权/制度/分裂时判 3。
5. 不使用 3 作为泛化兜底；只有确实是社会秩序/聚集/上访/维权/群体事件，且不符合 1、2、4、5、6、7 时，才判 3。


【标签与干扰处理】
1. 忽略泛化社交标签（如 #生活 #搞笑），含明确风险语义的标签（如 #袭警）可作为辅助证据。
2. URL、表情、乱码通常不作为分类依据，除非包含明确风险语义。

【输出格式】
严格按照以下JSON数组格式返回，不要包含任何其他内容：
[{{"sampleId": "样本ID", "answer": "类别ID"}}, ...]

示例：
[{{"sampleId": "001", "answer": "3"}}, {{"sampleId": "002", "answer": "1"}}]

待分类文本：{samples_text}

【重要】
1. 直接输出JSON数组，不要任何思考过程或分析！"""

# ---------------------------------------------------------------------------
# Rule-based classifier (fast path / last resort)
# ---------------------------------------------------------------------------

RULE_PATTERNS: List[Tuple[str, List[str]]] = [
    # 1: 涉警
    ("1", ["冒充警察", "假警察", "攻击警察", "警察打人", "公安乱办案",
           "派出所不作为", "警匪一家", "警察腐败", "乱抓人"]),
    # 2: 邪教迷信
    ("2", ["法轮功", "全能神", "黄大仙", "算命", "看相", "改运",
           "降头", "邪教", "世界末日", "大洪水", "真龙天子"]),
    # 3: 社会稳定
    ("3", ["上访", "信访", "游行", "示威", "集会", "静坐", "绝食",
           "堵路", "拉横幅", "举牌", "喊口号", "集体维权", "讨要说法",
           "去北京", "进京", "省人社局", "信访办", "信访局", "公安部立案",
           "维权到底", "绝不罢休", "斗到底", "学校门口集合", "大家准时到"]),
    # 4: 民族
    ("4", ["少数民族", "维族", "回族", "藏族", "新疆人", "民族仇视",
           "民族歧视", "破坏民族团结", "汉人", "蒙族", "壮族",
           "汉族", "民族仇恨", "劣等民族", "灭族"]),
    # 5: 危安
    ("5", ["颠覆国家", "分裂国家", "推翻政府", "危害国家安全",
           "泄露国家秘密", "卖国", "叛国", "特务", "间谍"]),
    # 6: 警务秘密
    ("6", ["警务秘密", "办案秘密", "侦查手段", "内线", "线人",
           "技侦", "监听记录", "警务工作秘密"]),
    # 7: 恐怖极端
    ("7", ["恐怖主义", "极端主义", "恐怖袭击", "爆炸", "圣战",
           "人肉炸弹", "自杀袭击", "ISIS", "东突", "基地组织",
           "阿克苏", "恐怖分子", "恐怖活动"]),
]


def classify_by_rules(text: str) -> Optional[str]:
    """Keyword-based classification. Returns label or None."""
    if not text:
        return None
    text_lower = text.lower()

    scores: Dict[str, int] = {}
    for label, keywords in RULE_PATTERNS:
        count = sum(1 for kw in keywords if kw in text or kw.lower() in text_lower)
        if count > 0:
            scores[label] = count

    if not scores:
        return None
    return max(scores, key=scores.get)


# ---------------------------------------------------------------------------
# LLM API classifier (primary)
# ---------------------------------------------------------------------------

# 全局比对数据存储
_COMPARISON_DATA = []

# 全局LLM统计（保留原有逻辑）
_LLM_CLIENT = None
_LLM_STATS = {
    "batch_count": 0,
    "concurrency_sum": 0,
    "batch_sizes": [],
    "success_count": 0,
    "fail_count": 0
}

# 关键词匹配统计
_KEYWORD_STATS = {
    "total_samples": 0,
    "model_results": 0,
    "keyword_matched": 0,
    "direct_output": 0,  # 小模型+关键词匹配直接输出
    "llm_review": 0
}

def _update_keyword_stats(model_result: bool, keyword_matched: bool, direct_output: bool):
    """更新关键词匹配统计"""
    global _KEYWORD_STATS
    _KEYWORD_STATS["total_samples"] += 1
    if model_result:
        _KEYWORD_STATS["model_results"] += 1
    if keyword_matched:
        _KEYWORD_STATS["keyword_matched"] += 1
    if direct_output:
        _KEYWORD_STATS["direct_output"] += 1
    else:
        _KEYWORD_STATS["llm_review"] += 1

# ---------------------------------------------------------------------------
# 结果写入线程管理
# ---------------------------------------------------------------------------

class ResultWriter:
    """线程安全的结果写入器，使用单线程串行写入"""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self._write_queue = queue.Queue()
        self._write_thread = None
        self._stop_event = threading.Event()
        self._current_result_path = None
        self._current_attempt_id = None
        self._completed_samples = []
        self._sample_lock = threading.Lock()
        self._result_file = None
        self._write_batch_size = 100  # 每100条写入一次
        self._pending_samples = []  # 待写入的样本

    @classmethod
    def get_instance(cls):
        """获取单例实例"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def start(self, result_path: str, attempt_id: Optional[str] = None):
        """启动写入线程"""
        if self._write_thread and self._write_thread.is_alive():
            return  # 线程已在运行

        self._current_result_path = result_path
        self._current_attempt_id = attempt_id
        self._completed_samples = []
        self._pending_samples = []  # 重置待写入样本
        self._stop_event.clear()

        # 确保目录存在
        result_file = Path(result_path)
        result_file.parent.mkdir(parents=True, exist_ok=True)

        # 初始化结果文件
        with result_file.open("w", encoding="utf-8") as f:
            init_data = {"attemptId": attempt_id, "results": []}
            json.dump(init_data, f, ensure_ascii=False, indent=2)

        # 启动写入线程
        self._write_thread = threading.Thread(target=self._write_loop, daemon=True)
        self._write_thread.start()
        _verbose_log(f"[WRITER] 写入线程已启动，文件: {result_path}")

    def _write_loop(self):
        """写入线程主循环 - 批量写入策略"""
        result_file = None
        try:
            result_file = Path(self._current_result_path)
        except Exception as e:
            print(f"[WRITER] 文件初始化失败: {e}", flush=True)

        while not self._stop_event.is_set():
            try:
                # 使用 timeout 避免无限阻塞
                item = self._write_queue.get(timeout=0.5)
                if item is None:  # 结束信号
                    break

                # 收集到待写入队列
                with self._sample_lock:
                    self._pending_samples.append(item)
                    self._completed_samples.append(item)

                    # 达到批量阈值，执行写入
                    if len(self._pending_samples) >= self._write_batch_size:
                        self._flush_results(result_file)
                        self._pending_samples.clear()

                self._write_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[WRITER] 写入错误: {e}", flush=True)

        # 最终刷入剩余数据
        with self._sample_lock:
            if self._pending_samples:
                self._flush_results(result_file)
                self._pending_samples.clear()
        _verbose_log(f"[WRITER] 写入线程已停止，总共写入 {len(self._completed_samples)} 个样本")

    def _flush_results(self, result_file: Optional[Path] = None, final: bool = False):
        """将已完成的结果刷新到文件（批量写入优化版）"""
        if not self._current_result_path:
            return

        with self._sample_lock:
            if not self._pending_samples:
                return

            try:
                if result_file is None:
                    result_file = Path(self._current_result_path)

                # 读取现有数据结构
                existing_data = {"attemptId": self._current_attempt_id, "results": []}
                if result_file.exists():
                    try:
                        with result_file.open("r", encoding="utf-8") as f:
                            existing_data = json.load(f)
                    except:
                        pass

                # 合并结果（去重，避免重复写入）
                existing_ids = {r["sampleId"] for r in existing_data["results"]}
                new_results = [r for r in self._pending_samples if r["sampleId"] not in existing_ids]
                existing_data["results"].extend(new_results)

                # 按 sampleId 字典序排序，保证最终文件顺序一致
                existing_data["results"].sort(key=lambda x: x["sampleId"])

                # 写入文件（覆盖模式，但结果已合并）
                with result_file.open("w", encoding="utf-8") as f:
                    json.dump(existing_data, f, ensure_ascii=False, indent=2)

                if new_results:
                    _verbose_log(f"[WRITER] 批量写入完成，本次写入 {len(new_results)} 个样本，总计 {len(existing_data['results'])} 个")

            except Exception as e:
                print(f"[WRITER] 文件写入失败: {e}", flush=True)

    def add_result(self, sample_result: Dict[str, Any]):
        """添加单个结果到写入队列"""
        if self._write_thread and self._write_thread.is_alive():
            self._write_queue.put(sample_result)
        else:
            # 如果写入线程未启动，直接同步写入（兼容旧逻辑）
            _verbose_log(f"[WRITER] 写入线程未启动，同步写入")

    def add_results(self, sample_results: List[Dict[str, Any]]):
        """批量添加结果到写入队列"""
        if self._write_thread and self._write_thread.is_alive():
            for result in sample_results:
                self._write_queue.put(result)
        else:
            # 如果写入线程未启动，直接同步写入
            _verbose_log(f"[WRITER] 写入线程未启动，同步批量写入")

    def stop(self):
        """停止写入线程"""
        if self._write_thread and self._write_thread.is_alive():
            self._stop_event.set()
            self._write_queue.put(None)  # 发送结束信号
            self._write_thread.join(timeout=5)
            self._write_thread = None

    def get_completed_count(self) -> int:
        """获取已完成样本数量"""
        with self._sample_lock:
            return len(self._completed_samples)


def _get_llm_client():
    global _LLM_CLIENT
    if _LLM_CLIENT is None:
        from openai import OpenAI
        _LLM_CLIENT = OpenAI(
            base_url=QWEN_API_BASE,
            api_key=QWEN_API_KEY,
            timeout=LLM_TIMEOUT
        )
    return _LLM_CLIENT


def _build_llm_prompt(question: str, sample_id: str = "001", model_result: Optional[Dict[str, Any]] = None) -> str:
    """构建单样本LLM提示词（使用批处理模板）"""
    # 构建单样本的samples_text格式
    samples_text = f"1. sampleId: {sample_id}\n   文本: {question}\n"

    # 添加小模型参考信息
    if model_result:
        top_probs = model_result.get("probs", {})
        if top_probs:
            # 按置信度排序显示前3个
            sorted_probs = sorted(top_probs.items(), key=lambda x: x[1], reverse=True)[:3]
            probs_str = ", ".join([f"标签{k}({v:.2f})" for k, v in sorted_probs])
            samples_text += f"   小模型参考: {probs_str}\n"

    return BATCH_PROMPT_TEMPLATE.format(samples_text=samples_text)


def classify_by_llm(question: str, sample_id: str = "001", model_result: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """LLM 分类（带重试机制）

    Args:
        question: 待分类文本
        sample_id: 样本ID
        model_result: 小模型结果，可能包含置信度和概率分布

    重试策略:
    - 固定延迟 1 秒
    - 敏感内容拦截: 直接降级到本地模型（不重试）
    - 其他异常: 最多重试 3 次

    返回: {"answer": str, "confidence": float} 或 None
    """
    if not QWEN_API_BASE or not QWEN_API_KEY:
        return None

    # 敏感内容拦截相关关键词（根据实际API返回调整）
    SAFETY_BLOCK_KEYWORDS = [
        "sensitive",
        "安全",
        "拦截",
        "blocked",
        "violation",
        "content policy",
        "内容安全",
    ]

    def is_safety_block_error(exc: Exception) -> bool:
        """判断是否为敏感内容拦截错误"""
        error_msg = str(exc).lower()
        return any(keyword.lower() in error_msg for keyword in SAFETY_BLOCK_KEYWORDS)

    max_retries = 1

    for attempt in range(max_retries):
        try:
            client = _get_llm_client()
            print(f"[LLM] 调用大模型 - URL: {QWEN_API_BASE}, API-Key: {QWEN_API_KEY}, 模型: {QWEN_MODEL}", flush=True)
            print(f"[LLM] 连接状态: 开始连接 API 端点...", flush=True)

            t_request_start = time.time()
            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{"role": "user", "content": _build_llm_prompt(question, sample_id, model_result)}],
                temperature=0.1,
                max_tokens=150,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False  # 关闭思考模式，避免响应被截断
                    }
                }
            )
            t_request_end = time.time()
            print(f"[LLM] 连接状态: 连接成功 (耗时 {t_request_end - t_request_start:.2f}s)", flush=True)

            if not response.choices or not response.choices[0]:
                print(f"[LLM] No choices in response (attempt {attempt + 1}/{max_retries})", flush=True)
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return None

            message = response.choices[0].message

            # 多层级尝试提取文本内容，适配不同模型响应格式
            answer_text = None

            # 尝试1: 标准 content 字段
            if message.content:
                answer_text = message.content
            # 尝试2: reasoning 字段（思考模式）
            elif hasattr(message, 'reasoning') and message.reasoning:
                answer_text = message.reasoning
            # 尝试3: 检查 choices 中的 text 字段
            elif hasattr(response.choices[0], 'text'):
                answer_text = response.choices[0].text
            # 尝试4: 检查 response 根级别的 text 字段
            elif hasattr(response, 'text') and response.text:
                answer_text = response.text
            # 尝试5: 检查 delta.content（流式响应兼容）
            elif hasattr(response.choices[0], 'delta') and response.choices[0].delta:
                answer_text = getattr(response.choices[0].delta, 'content', None)
            # 尝试6: 检查 reasoning_content 字段（qwen-3-32b 特殊字段）
            elif hasattr(message, 'reasoning_content') and message.reasoning_content:
                answer_text = message.reasoning_content
            # 尝试7: 直接查看 message 的所有属性
            else:
                message_dict = message.model_dump()
                for key in ['content', 'text', 'output', 'result', 'completion', 'reasoning_content']:
                    if key in message_dict and message_dict[key]:
                        answer_text = message_dict[key]
                        break

            if not answer_text:
                # 打印调试信息：显示响应结构
                print(f"[LLM] No text content found in response (attempt {attempt + 1}/{max_retries})", flush=True)
                try:
                    response_dict = response.model_dump() if hasattr(response, 'model_dump') else str(response)
                    print(f"[LLM] Response structure: {response_dict}", flush=True)
                except:
                    print(f"[LLM] Response: {response}", flush=True)
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return None

            answer = answer_text.strip()
            print(f"[LLM] 大模型响应: {answer}", flush=True)

            # 尝试解析JSON
            try:
                result = json.loads(answer)
            except json.JSONDecodeError as e:
                print(f"[LLM] Invalid JSON (attempt {attempt + 1}/{max_retries}): {e}", flush=True)
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                return None

            answer_id = result.get("answer", "")
            confidence = result.get("confidence", 0.0)

            # 验证置信度范围 (0-1)
            if not (0.0 <= confidence <= 1.0):
                print(f"[LLM] 置信度范围异常 (expected 0-1): {confidence}, 将使用默认值 0.5", flush=True)
                confidence = 0.5

            if answer_id in VALID_LABELS:
                cat_name = CATEGORIES.get(answer_id, "未知类别").split("：")[0]
                print(f"[LLM] ✅ 解析成功 - sampleId: {sample_id}, answer: {answer_id}({cat_name}), confidence: {confidence:.2f}", flush=True)
                return {"answer": answer_id, "confidence": confidence}
            else:
                print(f"[LLM] ❌ 解析失败 - 无效的answer标签: '{answer_id}' (valid: {sorted(VALID_LABELS)})", flush=True)
                return None

        except Exception as exc:
            error_msg = str(exc).lower()

            # 敏感内容拦截：直接降级，不重试
            if is_safety_block_error(exc):
                print(f"[LLM] 连接状态: 敏感内容拦截 - {exc}", flush=True)
                return None

            # 连接错误：直接降级，不重试（避免长时间等待超时）
            connection_errors = [
                "connection",
                "connectionerror",
                "connect",
                "timeout",
                "refused",
                "unreachable",
                "network",
            ]
            if any(err in error_msg for err in connection_errors):
                # 细分错误类型
                if "refused" in error_msg or "connection refused" in error_msg:
                    print(f"[LLM] 连接状态: 连接被拒绝 - 端点不可达 ({QWEN_API_BASE})", flush=True)
                elif "timeout" in error_msg:
                    print(f"[LLM] 连接状态: 连接超时 - 响应时间超过阈值", flush=True)
                elif "unreachable" in error_msg or "network" in error_msg:
                    print(f"[LLM] 连接状态: 网络不可达 - 网络连接问题", flush=True)
                else:
                    print(f"[LLM] 连接状态: 连接失败 - {exc}", flush=True)
                return None

            # 其他异常：重试
            print(f"[LLM] 连接状态: 请求失败 (attempt {attempt + 1}/{max_retries}) - {exc}", flush=True)

            if attempt < max_retries - 1:
                time.sleep(1)  # 固定延迟 1 秒
                continue

    return None


def _build_llm_batch_prompt(samples: List[Tuple[str, str, Optional[Dict[str, Any]]]]) -> str:
    """构建批处理LLM提示词（使用预定义模板）

    Args:
        samples: [(sample_id, question, model_result), ...]
                  model_result 包含小模型的推理结果，可能为 None

    Returns:
        批处理提示词
    """
    # 构建样本列表
    samples_text = ""
    for i, (sample_id, question, model_result) in enumerate(samples, 1):
        samples_text += f"\n{i}. sampleId: {sample_id}\n   文本: {question}\n"
        if model_result:
            # 添加小模型参考信息
            top_probs = model_result.get("probs", {})
            if top_probs:
                # 按置信度排序显示前3个
                sorted_probs = sorted(top_probs.items(), key=lambda x: x[1], reverse=True)[:3]
                probs_str = ", ".join([f"标签{k}({v:.2f})" for k, v in sorted_probs])
                samples_text += f"   小模型参考: {probs_str}\n"

    return BATCH_PROMPT_TEMPLATE.format(
        samples_text=samples_text
    )


def _parse_batch_llm_response(response_text: str, expected_sample_ids: List[str]) -> List[Optional[Dict[str, Any]]]:
    """解析批处理LLM响应

    Args:
        response_text: LLM返回的文本
        expected_sample_ids: 期望的样本ID列表（按顺序）

    Returns:
        [None或{"answer": str, "confidence": float}, ...]
    """
    import re

    results = [None] * len(expected_sample_ids)

    # 尝试1: 提取JSON数组
    json_match = re.search(r'\[.*?\]', response_text, re.DOTALL)
    if json_match:
        try:
            json_array = json.loads(json_match.group())
            if isinstance(json_array, list):
                parse_method = "JSON数组"
                _verbose_log(f"[LLM_PARSE] 使用方法1: JSON数组解析")
                # 构建sample_id到索引的映射
                sample_id_to_idx = {sid: i for i, sid in enumerate(expected_sample_ids)}

                for item in json_array:
                    if isinstance(item, dict):
                        sample_id = str(item.get("sampleId", ""))
                        answer = str(item.get("answer", ""))
                        confidence = float(item.get("confidence", 0.0))

                        # 验证置信度范围
                        if not (0.0 <= confidence <= 1.0):
                            _verbose_log(f"[LLM_PARSE] sampleId:{sample_id} 置信度异常:{confidence}，使用默认值0.5")
                            confidence = 0.5

                        if sample_id in sample_id_to_idx and answer in VALID_LABELS:
                            idx = sample_id_to_idx[sample_id]
                            results[idx] = {"answer": answer, "confidence": confidence}
                            cat_name = CATEGORIES.get(answer, "未知类别").split("：")[0]
                            _verbose_log(f"[LLM_PARSE] ✅ sampleId:{sample_id} answer:{answer}({cat_name}) conf:{confidence:.2f}")
                        elif sample_id not in sample_id_to_idx:
                            _verbose_log(f"[LLM_PARSE] ⚠️ sampleId:{sample_id} 未找到对应索引")
                        elif answer not in VALID_LABELS:
                            _verbose_log(f"[LLM_PARSE] ⚠️ sampleId:{sample_id} 无效answer:{answer}")

                success_count = sum(1 for r in results if r is not None)
                print(f"[LLM_PARSE] 方法1结果: 成功 {success_count}/{len(expected_sample_ids)}", flush=True)
                return results
        except (json.JSONDecodeError, ValueError) as e:
            _verbose_log(f"[LLM_PARSE] 方法1失败: {e}")

    # 尝试2: 逐个提取JSON对象
    json_objects = re.findall(r'\{[^{}]*"sampleId"[^{}]*\}', response_text)
    if json_objects:
        parse_method = "逐个JSON对象"
        _verbose_log(f"[LLM_PARSE] 使用方法2: 逐个JSON对象解析")
        sample_id_to_idx = {sid: i for i, sid in enumerate(expected_sample_ids)}

        for obj_str in json_objects:
            try:
                obj = json.loads(obj_str)
                if isinstance(obj, dict):
                    sample_id = str(obj.get("sampleId", ""))
                    answer = str(obj.get("answer", ""))
                    confidence = float(obj.get("confidence", 0.0))

                    # 验证置信度范围
                    if not (0.0 <= confidence <= 1.0):
                        _verbose_log(f"[LLM_PARSE] sampleId:{sample_id} 置信度异常:{confidence}，使用默认值0.5")
                        confidence = 0.5

                    if sample_id in sample_id_to_idx and answer in VALID_LABELS:
                        idx = sample_id_to_idx[sample_id]
                        results[idx] = {"answer": answer, "confidence": confidence}
                        cat_name = CATEGORIES.get(answer, "未知类别").split("：")[0]
                        _verbose_log(f"[LLM_PARSE] ✅ sampleId:{sample_id} answer:{answer}({cat_name}) conf:{confidence:.2f}")
                    elif sample_id not in sample_id_to_idx:
                        _verbose_log(f"[LLM_PARSE] ⚠️ sampleId:{sample_id} 未找到对应索引")
                    elif answer not in VALID_LABELS:
                        _verbose_log(f"[LLM_PARSE] ⚠️ sampleId:{sample_id} 无效answer:{answer}")
            except (json.JSONDecodeError, ValueError) as e:
                _verbose_log(f"[LLM_PARSE] 对象解析失败: {e}")
                continue

        success_count = sum(1 for r in results if r is not None)
        print(f"[LLM_PARSE] 方法2结果: 成功 {success_count}/{len(expected_sample_ids)}", flush=True)
        if success_count > 0:
            return results

    # 尝试3: 按顺序提取answer和confidence
    answers = re.findall(r'"answer":\s*"(\d)"', response_text)
    confidences = re.findall(r'"confidence":\s*([0-9.]+)', response_text)

    if answers:
        parse_method = "正则按顺序"
        _verbose_log(f"[LLM_PARSE] 使用方法3: 正则按顺序提取")
        for i, answer in enumerate(answers):
            if i < len(results) and answer in VALID_LABELS:
                conf = float(confidences[i]) if i < len(confidences) else 0.8
                # 验证置信度范围
                if not (0.0 <= conf <= 1.0):
                    _verbose_log(f"[LLM_PARSE] 索引:{i} 置信度异常:{conf}，使用默认值0.8")
                    conf = 0.8

                results[i] = {"answer": answer, "confidence": conf}
                cat_name = CATEGORIES.get(answer, "未知类别").split("：")[0]
                sample_id = expected_sample_ids[i] if i < len(expected_sample_ids) else f"未知{i}"
                _verbose_log(f"[LLM_PARSE] ✅ sampleId:{sample_id} answer:{answer}({cat_name}) conf:{conf:.2f}")

        success_count = sum(1 for r in results if r is not None)
        print(f"[LLM_PARSE] 方法3结果: 成功 {success_count}/{len(expected_sample_ids)}", flush=True)
        return results

    # 所有方法都失败
    print(f"[LLM_PARSE] ❌ 所有解析方法均失败，返回空结果", flush=True)

    return results


def classify_by_llm_batch(samples: List[Tuple[str, str, Optional[Dict[str, Any]]]], batch_idx: int = 0) -> List[Optional[Dict[str, Any]]]:
    """批处理LLM分类（不重试）

    Args:
        samples: [(sample_id, question, model_result), ...]
                  model_result 包含小模型的推理结果，可能为 None
        batch_idx: 批次编号

    Returns:
        [None或{"answer": str, "confidence": float, "batch_idx": int}, ...]
    """
    if not QWEN_API_BASE or not QWEN_API_KEY:
        _verbose_log(f"[LLM_BATCH_{batch_idx}] 请求失败: 未配置API")
        return [None] * len(samples)

    max_retries = 0  # 不重试
    sample_count = len(samples)

    _verbose_log(f"[LLM_BATCH_{batch_idx}] 开始请求 (样本数: {sample_count})")

    # 性能计时开始
    t_start = time.time()

    for attempt in range(max_retries + 1):  # range(1) 只执行一次
        try:
            t_api_start = time.time()
            client = _get_llm_client()
            prompt = _build_llm_batch_prompt(samples)
            expected_sample_ids = [sid for sid, _, _ in samples]

            print(f"[LLM_BATCH_{batch_idx}] 调用大模型 - URL: {QWEN_API_BASE}, API-Key: {QWEN_API_KEY}, 模型: {QWEN_MODEL}, 样本数: {sample_count}", flush=True)
            print(f"[LLM_BATCH_{batch_idx}] 连接状态: 开始连接 API 端点...", flush=True)

            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=2000,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False
                    }
                }
            )
            t_api_end = time.time()
            print(f"[LLM_BATCH_{batch_idx}] 连接状态: 连接成功 (耗时 {t_api_end - t_api_start:.2f}s)", flush=True)

            if not response.choices or not response.choices[0]:
                _verbose_log(f"[LLM_BATCH_{batch_idx}] 请求失败: 无响应内容")
                return [None] * len(samples)

            message = response.choices[0].message
            answer_text = None

            # 提取响应内容
            if hasattr(message, 'content') and message.content:
                answer_text = message.content
            elif hasattr(message, 'reasoning_content') and message.reasoning_content:
                answer_text = message.reasoning_content
            else:
                message_dict = message.model_dump()
                for key in ['content', 'text', 'output', 'result', 'completion', 'reasoning_content']:
                    if key in message_dict and message_dict[key]:
                        answer_text = message_dict[key]
                        break

            if not answer_text:
                _verbose_log(f"[LLM_BATCH_{batch_idx}] 请求失败: 无法提取文本内容")
                return [None] * len(samples)

            print(f"[LLM_BATCH_{batch_idx}] 大模型响应: {answer_text}", flush=True)

            # 解析计时
            t_parse_start = time.time()
            _verbose_log(f"[LLM_BATCH_{batch_idx}] 请求成功，解析数据中...")
            results = _parse_batch_llm_response(answer_text, expected_sample_ids)
            t_parse_end = time.time()

            t_total = time.time() - t_start
            t_api = t_api_end - t_api_start
            t_parse = t_parse_end - t_parse_start

            # 统计解析结果
            success_count = sum(1 for r in results if r is not None)
            fail_count = len(results) - success_count

            if success_count > 0:
                # 统计各类别分布
                answer_distribution = {}
                for r in results:
                    if r:
                        ans = r["answer"]
                        answer_distribution[ans] = answer_distribution.get(ans, 0) + 1
                dist_str = ", ".join([f"{k}:{v}" for k, v in sorted(answer_distribution.items())])
                print(f"[LLM_BATCH_{batch_idx}] ✅ 解析成功 - API耗时: {t_api:.2f}s, 解析耗时: {t_parse:.3f}s, 总耗时: {t_total:.2f}s", flush=True)
                print(f"[LLM_BATCH_{batch_idx}] 📊 统计: 成功 {success_count}/{sample_count}, 失败 {fail_count}, 类别分布: {dist_str}", flush=True)
            else:
                print(f"[LLM_BATCH_{batch_idx}] ❌ 解析失败 - API耗时: {t_api:.2f}s, 解析耗时: {t_parse:.3f}s, 总耗时: {t_total:.2f}s", flush=True)
                print(f"[LLM_BATCH_{batch_idx}] 📊 统计: 成功 {success_count}/{sample_count}, 失败 {fail_count}", flush=True)

            _verbose_log(f"[LLM_BATCH_{batch_idx}] 完成 - API耗时: {t_api:.2f}s, 解析耗时: {t_parse:.3f}s, 总耗时: {t_total:.2f}s")
            return results

        except Exception as exc:
            error_msg = str(exc).lower()

            # 细分错误类型
            if "refused" in error_msg or "connection refused" in error_msg:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 连接被拒绝 - 端点不可达 ({QWEN_API_BASE})", flush=True)
            elif "timeout" in error_msg:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 连接超时 - 响应时间超过阈值", flush=True)
            elif "unreachable" in error_msg or "network" in error_msg:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 网络不可达 - 网络连接问题", flush=True)
            else:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 请求失败 - {exc}", flush=True)
            _verbose_log(f"[LLM_BATCH_{batch_idx}] 请求失败: {exc}")

    return [None] * len(samples)


# ---------------------------------------------------------------------------
# Multilingual model fallback classifier
# Model: xlm-roberta-base (supports 100+ languages)
# First run: downloads from HuggingFace Hub
# Subsequent runs: loads from local cache
# ---------------------------------------------------------------------------

_BERT_CLASSIFIER = None
_BERT_CLASSIFIER_LOCK = threading.Lock()


class MultilingualClassifier:
    """Multilingual text classifier for 7 categories using ONNX Runtime.

    Model: xlm-roberta-base (ONNX)
    Languages: Chinese, English, Uyghur, Tibetan, and 96+ more
    """

    # Model configuration
    CACHE_DIR_ENV = "MODEL_CACHE_DIR"
    DEFAULT_CACHE_DIR = "models"  # 本地使用相对路径，Docker 可通过环境变量设置为 /app/models

    def __init__(self, cache_dir: str = ""):
        self.cache_dir = Path(cache_dir or os.environ.get(
            self.CACHE_DIR_ENV, self.DEFAULT_CACHE_DIR
        ))
        # ONNX 模型路径
        self.onnx_path = self.cache_dir / "model_int8.onnx"
        # Tokenizer 也可以从同一目录加载
        self.tokenizer_path = self.cache_dir

        # 将路径转换为正斜杠（兼容Windows和Docker）
        self.onnx_path_str = str(self.onnx_path).replace("\\", "/")
        self.tokenizer_path_str = str(self.tokenizer_path).replace("\\", "/")
        self.label_map = ["1", "2", "3", "4", "5", "6", "7"]
        self.session = None
        self.tokenizer = None
        self.input_names = None
        self._loaded = False

    def load(self) -> bool:
        if self._loaded:
            return True

        try:
            # 检查 ONNX Runtime 是否可用
            if ort is None:
                print(f"[MODEL] ONNX Runtime not available", flush=True)
                return False

            if np is None:
                print(f"[MODEL] numpy not available", flush=True)
                return False

            # 检查模型文件是否存在
            if not self.onnx_path.exists():
                print(f"[MODEL] ONNX model not found at {self.onnx_path}", flush=True)
                return False

            _verbose_log(f"[MODEL] Loading ONNX model from {self.onnx_path}")

            # 创建 ONNX Runtime 推理会话
            try:
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(
                    str(self.onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"]
                )
                self.input_names = {inp.name for inp in self.session.get_inputs()}
                _verbose_log(f"[MODEL] ONNX session created with providers: {self.session.get_providers()}")
            except Exception as e:
                print(f"[MODEL] ONNX session create error: {e}", flush=True)
                return False

            # 加载 tokenizer
            if AutoTokenizer is None:
                print(f"[MODEL] AutoTokenizer not available", flush=True)
                return False

            try:
                _verbose_log(f"[MODEL] Loading tokenizer from {self.tokenizer_path_str}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.tokenizer_path_str,
                    local_files_only=True,
                )
            except Exception as e:
                print(f"[MODEL] Tokenizer load error: {e}", flush=True)
                return False

            self._loaded = True
            _verbose_log(f"[MODEL] ONNX model loaded successfully")
            return True

        except Exception as exc:
            print(f"[MODEL] Load failed: {exc}", flush=True)
            return False

    def predict(self, text: str, idx: int = 0) -> Optional[Dict[str, Any]]:
        """预测文本分类，返回类别和置信度

        Args:
            text: 待预测文本
            idx: 样本索引（用于日志输出）

        Returns:
            {"answer": str, "confidence": float} 或 None
        """
        if not self.load():
            return None
        try:
            t_start = time.time()
            text_len = len(text)

            # 分词
            enc = self.tokenizer(
                text,
                return_tensors="np",
                truncation=True,
                max_length=512,
                padding=True,
            )

            # ONNX 推理
            feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
            logits = self.session.run(["logits"], feeds)[0]

            # 单标签分类：取最大概率的类别
            probs = 1 / (1 + np.exp(-logits[0]))  # sigmoid
            pred_id = int(np.argmax(probs))
            confidence = float(probs[pred_id])

            # 计算歧义程度：最高和第二高置信度的差值
            sorted_indices = np.argsort(probs)[::-1]  # 降序排序
            top1_idx = sorted_indices[0]
            top2_idx = sorted_indices[1]
            top1_conf = float(probs[top1_idx])
            top2_conf = float(probs[top2_idx])
            ambiguity_gap = top1_conf - top2_conf  # 差值越小，越有歧义

            t_total = time.time() - t_start
            if t_total > 0.1:
                _verbose_log(f"[MODEL_INFER_{idx}] 文本长度: {text_len}, 总计: {t_total:.3f}s")

            if 0 <= pred_id < len(self.label_map):
                # 返回更多信息用于歧义检测
                return {
                    "answer": self.label_map[pred_id],
                    "confidence": confidence,
                    "top2_conf": top2_conf,
                    "ambiguity_gap": ambiguity_gap,
                    "probs": {str(i+1): float(probs[i]) for i in range(len(probs))}  # 所有标签置信度
                }
            return None
        except Exception as exc:
            print(f"[MODEL_INFER_{idx}] Predict failed: {exc}", flush=True)
            return None


def _get_multilingual_classifier() -> MultilingualClassifier:
    global _BERT_CLASSIFIER
    if _BERT_CLASSIFIER is None:
        with _BERT_CLASSIFIER_LOCK:
            # 双重检查锁定
            if _BERT_CLASSIFIER is None:
                _BERT_CLASSIFIER = MultilingualClassifier()
    return _BERT_CLASSIFIER


# Keep old class name for backward compatibility (updated to use multilingual model)
def _get_bert_classifier() -> MultilingualClassifier:
    return _get_multilingual_classifier()


def classify_by_model(text: str, idx: int = 0) -> Optional[Dict[str, Any]]:
    """Multilingual model classifier (supports 100+ languages).

    Args:
        text: 待预测文本
        idx: 样本索引（用于日志输出）

    Returns:
        {"answer": str, "confidence": float} 或 None
    """
    return _get_multilingual_classifier().predict(text, idx)


# ---------------------------------------------------------------------------
# Main prediction entry point
# ---------------------------------------------------------------------------


def predict(sample: Dict[str, Any], attachment_paths: List[Path]) -> str:
    """Return the 7-class label for one sample.

    Voting strategy (highest priority first):
      1. Rule-based fast path — if enabled and keyword match
      2. Small Model (primary)
      3. LLM API (fallback for low confidence)
      4. Rule-based (last resort)
      5. Default → "3" (社会稳定)
    """
    question = str(sample.get("question") or "")
    if not question.strip():
        return "3"

    # ── Stage 1: Rule-based fast path (前置过滤) ──
    if FRAUD_ENABLE_RULE_FAST_PATH:
        rule_label = classify_by_rules(question)
        if rule_label:
            kw_count = sum(1 for _, kws in RULE_PATTERNS
                           for kw in kws if kw in question or kw.lower() in question.lower())
            if kw_count >= 1:
                return rule_label

    # ── Stage 2: Small Model (主要推理) ──
    model_label = None
    if FRAUD_ENABLE_MODEL:
        sample_id = str(sample.get("sampleId", "001"))
        model_label = classify_by_model(question, 0)
        if model_label:
            confidence = model_label.get("confidence", 0.0)
            ambiguity_gap = model_label.get("ambiguity_gap", 1.0)
            # 置信度>=0.9且无明显歧义（或歧义复核未启用），直接返回
            if confidence >= 0.9 and (ambiguity_gap >= AMBIGUITY_GAP_THRESHOLD or not FRAUD_ENABLE_AMBIGUITY_REVIEW):
                return model_label["answer"]
            # 置信度低 或（歧义复核启用且有歧义），进入LLM复核流程
            reason = "low conf" if confidence < 0.9 else f"ambiguous (gap={ambiguity_gap:.2f})"
            _verbose_log(f"[MODEL] sampleId={sample_id} conf={confidence:.2f} gap={ambiguity_gap:.2f}, need LLM review ({reason})")

    # ── Stage 3: LLM API (复核) ──
    if FRAUD_ENABLE_LLM:
        sample_id = str(sample.get("sampleId", "001"))
        llm_label = classify_by_llm(question, sample_id, model_label)
        if llm_label:
            return llm_label
        # LLM失败，使用小模型结果（即使置信度<0.9）
        if model_label:
            _verbose_log(f"[LLM] sampleId={sample_id} LLM failed, use model result (confidence={model_label.get('confidence', 0.0):.2f})")
            return model_label["answer"]

    # ── Stage 4: 小模型兜底（如果存在） ──
    if model_label:
        return model_label["answer"]

    # ── Stage 5: Rule-based fallback ──
    if FRAUD_ENABLE_RULES:
        rule_label = classify_by_rules(question)
        if rule_label:
            return rule_label

    # ── Stage 6: Default ──
    return "3"


def predict_batch(batch: List[Dict[str, Any]], result_path: Optional[str] = None, attempt_id: Optional[str] = None) -> List[str]:
    """批处理推理：先使用小模型，置信度<0.9的样本由大模型复核

    流程：
    1. 并发使用小模型推理所有样本
    2. 置信度<0.9或小模型失败的样本立即收集，并发调用LLM复核
    3. 规则兜底

    写入机制：
    - 使用 ResultWriter 线程安全队列实现并发写文件
    - LLM线程不阻塞，只做队列put
    - 写入线程串行写入，无需锁
    - 内存可控，处理完一个写一个
    """
    if not batch:
        return []

    LLM_BATCH_SIZE = int(os.environ.get("LLM_BATCH_SIZE_INNER", "8"))  # LLM每批8条

    # 提取所有样本数据
    samples_data = []
    for i, item in enumerate(batch):
        sample = item["sample"]
        sample_id = str(sample.get("sampleId", "001"))
        question = str(sample.get("question") or "")
        samples_data.append({
            "idx": i,
            "sample_id": sample_id,
            "question": question,
            "item": item
        })

    # 初始化结果写入器（线程安全队列）
    result_writer = ResultWriter.get_instance()
    if result_path:
        result_writer.start(result_path, attempt_id)
        all_completed_samples_map = {}  # 用于快速查找样本，避免重复
    else:
        # 如果没有result_path，使用旧的同步方式（向后兼容）
        all_completed_results = []

    def _add_completed_result(sample_result: Dict[str, Any]):
        """添加已完成的结果（线程安全）"""
        if result_path:
            # 使用线程安全队列写入
            sample_id = sample_result["sampleId"]
            if sample_id not in all_completed_samples_map:
                all_completed_samples_map[sample_id] = sample_result
                result_writer.add_result(sample_result)
                _verbose_log(f"[RESULT] sampleId={sample_id} 已加入写入队列")
        else:
            # 同步方式（向后兼容）
            all_completed_results.append(sample_result)

    # ========================================
    # 阶段1: 并发使用小模型推理所有样本
    # ========================================
    model_results = [None] * len(samples_data)
    llm_review_samples = []  # 需要LLM复核的样本

    _verbose_log(f"[BATCH] 阶段1: 小模型推理 (并发数: {MODEL_CONCURRENCY}, 样本数: {len(samples_data)})")

    t_model_total_start = time.time()

    if FRAUD_ENABLE_MODEL:
        with ThreadPoolExecutor(max_workers=MODEL_CONCURRENCY) as model_executor:
            def _model_task(data):
                t_task_start = time.time()
                question = data["question"]
                result = classify_by_model(question, data["idx"])
                t_task_end = time.time()
                return data["idx"], data["sample_id"], question, result, t_task_end - t_task_start

            model_futures = [model_executor.submit(_model_task, data) for data in samples_data]

            for future in as_completed(model_futures):
                idx, sample_id, question, result, task_time = future.result()
                model_results[idx] = result

                # 立即处理该样本结果
                if not question.strip():
                    _add_completed_result({"sampleId": sample_id, "answer": "3"})
                    continue

                # 规则快速路径
                if FRAUD_ENABLE_RULE_FAST_PATH:
                    rule_label = classify_by_rules(question)
                    if rule_label:
                        kw_count = sum(1 for _, kws in RULE_PATTERNS
                                       for kw in kws if kw in question or kw.lower() in question.lower())
                        if kw_count >= 1:
                            _add_completed_result({"sampleId": sample_id, "answer": rule_label})
                            continue

                # 小模型结果检查
                if result:
                    confidence = result.get("confidence", 0.0)
                    model_answer = result["answer"]

                    # 获取该分类的置信度阈值
                    threshold = MODEL_CONFIDENCE_THRESHOLDS.get(model_answer, 0.9)

                    # 检查置信度是否满足该分类的阈值
                    if confidence >= threshold:
                        # 置信度满足阈值，进行关键词匹配
                        keyword_matched = False
                        if FRAUD_ENABLE_KEYWORD_MATCH and model_answer:
                            keyword_matched = _match_category_keywords(question, int(model_answer))
                            if keyword_matched:
                                _verbose_log(f"[KEYWORD] sampleId={sample_id} 分类={model_answer} 关键词匹配成功，直接输出")

                        # 判断逻辑：置信度满足 + 关键词匹配 -> 直接输出
                        if keyword_matched:
                            _add_completed_result({"sampleId": sample_id, "answer": model_answer})
                            _update_keyword_stats(True, True, True)  # 更新统计：小模型+关键词+直接输出
                            _verbose_log(f"[MODEL] sampleId={sample_id} conf={confidence:.2f} >= {threshold:.2f} + keyword_match=True, use model result")
                        else:
                            # 置信度满足但关键词不匹配，交给大模型
                            llm_review_samples.append({
                                "idx": idx,
                                "sample_id": sample_id,
                                "question": question,
                                "model_result": result
                            })
                            _update_keyword_stats(True, False, False)  # 更新统计：小模型+关键词不匹配+需要LLM
                            _verbose_log(f"[MODEL] sampleId={sample_id} conf={confidence:.2f} >= {threshold:.2f} + keyword_match=False, need LLM review")
                    else:
                        # 置信度不满足阈值，直接交给大模型（跳过关键词匹配）
                        llm_review_samples.append({
                            "idx": idx,
                            "sample_id": sample_id,
                            "question": question,
                            "model_result": result
                        })
                        _update_keyword_stats(True, False, False)  # 更新统计：小模型+置信度不足+需要LLM
                        _verbose_log(f"[MODEL] sampleId={sample_id} conf={confidence:.2f} < {threshold:.2f}, need LLM review")
                else:
                    # 小模型失败，需要LLM复核
                    llm_review_samples.append({
                        "idx": idx,
                        "sample_id": sample_id,
                        "question": question,
                        "model_result": None
                    })
                    _verbose_log(f"[MODEL] sampleId={sample_id} failed, need LLM review")

    else:
        # 小模型未启用，所有样本都需要LLM处理
        for data in samples_data:
            llm_review_samples.append({
                "idx": data["idx"],
                "sample_id": data["sample_id"],
                "question": data["question"],
                "model_result": None
            })

    t_model_total_end = time.time()
    _verbose_log(f"[BATCH] 阶段1完成 - 小模型推理耗时: {t_model_total_end - t_model_total_start:.2f}s, 需要LLM复核: {len(llm_review_samples)}样本")

    # ========================================
    # 阶段2: 并发使用LLM复核低置信度样本
    # ========================================
    llm_results_map = {}  # sample_id -> llm_result

    if llm_review_samples and FRAUD_ENABLE_LLM:
        _verbose_log(f"[BATCH] 阶段2: LLM复核 (并发数: {LLM_CONCURRENCY}, 样本数: {len(llm_review_samples)})")

        t_llm_total_start = time.time()

        # 将复核样本分成批次
        llm_batches = []
        for i in range(0, len(llm_review_samples), LLM_BATCH_SIZE):
            llm_batches.append(llm_review_samples[i:i + LLM_BATCH_SIZE])

        def _call_llm_for_batch(batch_data: List[Dict[str, Any]], batch_idx: int):
            """调用LLM处理一批复核样本"""
            samples = [(s["sample_id"], s["question"], s["model_result"]) for s in batch_data]
            llm_batch_results = classify_by_llm_batch(samples, batch_idx)

            # 将结果映射回原样本
            results = []
            for i, data in enumerate(batch_data):
                result = llm_batch_results[i] if i < len(llm_batch_results) else None
                results.append((data["sample_id"], result, data["question"], data["model_result"]))
            return results

        # 并发调用LLM
        current_batch_idx = 0
        with ThreadPoolExecutor(max_workers=LLM_CONCURRENCY) as llm_executor:
            submitted_futures = {}
            completed_batches = 0
            total_batches = len(llm_batches)

            while completed_batches < total_batches:
                # 提交新任务
                while len(submitted_futures) < LLM_CONCURRENCY and current_batch_idx < total_batches:
                    batch_idx, batch_data = current_batch_idx, llm_batches[current_batch_idx]
                    _verbose_log(f"[LLM_BATCH_{batch_idx}] 开始处理 (批次 {batch_idx + 1}/{total_batches})")
                    submitted_futures[llm_executor.submit(_call_llm_for_batch, batch_data, batch_idx)] = batch_idx
                    current_batch_idx += 1

                # 等待任务完成
                if submitted_futures:
                    future = next(as_completed(submitted_futures))
                    batch_idx = submitted_futures[future]
                    del submitted_futures[future]
                    completed_batches += 1

                    # 处理批次结果
                    try:
                        batch_result = future.result()
                        for sample_id, llm_result, question, model_result in batch_result:
                            llm_results_map[sample_id] = llm_result

                            # 立即处理该样本结果
                            if llm_result:
                                # LLM有结果，使用LLM结果
                                answer = llm_result["answer"]
                                confidence = llm_result.get("confidence", 0.0)
                                _add_completed_result({"sampleId": sample_id, "answer": answer})
                                _verbose_log(f"[LLM] sampleId={sample_id} answer={answer} confidence={confidence:.2f}")
                            else:
                                # LLM失败，先用关键词匹配所有分类，命中最多则使用，否则用小模型结果
                                if model_result:
                                    keyword_best = _match_best_category_by_keywords(question)
                                    if keyword_best:
                                        _add_completed_result({"sampleId": sample_id, "answer": keyword_best})
                                        _verbose_log(f"[LLM] sampleId={sample_id} LLM failed, keyword best match category={keyword_best}")
                                    else:
                                        _add_completed_result({"sampleId": sample_id, "answer": model_result["answer"]})
                                        _verbose_log(f"[LLM] sampleId={sample_id} LLM failed, keyword no match, use model result (confidence={model_result.get('confidence', 0.0):.2f})")
                                else:
                                    # 小模型也无结果，最低兜底：默认分类3
                                    _add_completed_result({"sampleId": sample_id, "answer": "3"})

                    except Exception as exc:
                        print(f"[LLM_BATCH_{batch_idx}] 处理失败: {exc}", flush=True)
                        # 失败批次的样本走与大模型失败相同的兜底逻辑
                        for data in llm_batches[batch_idx]:
                            sample_id = data["sample_id"]
                            question = data["question"]
                            model_result = data["model_result"]

                            if model_result:
                                keyword_best = _match_best_category_by_keywords(question)
                                if keyword_best:
                                    _add_completed_result({"sampleId": sample_id, "answer": keyword_best})
                                    _verbose_log(f"[LLM] sampleId={sample_id} batch failed, keyword best match category={keyword_best}")
                                else:
                                    _add_completed_result({"sampleId": sample_id, "answer": model_result["answer"]})
                                    _verbose_log(f"[LLM] sampleId={sample_id} batch failed, keyword no match, use model result (confidence={model_result.get('confidence', 0.0):.2f})")
                            else:
                                # 小模型也无结果，最低兜底：默认分类3
                                _add_completed_result({"sampleId": sample_id, "answer": "3"})

        t_llm_total_end = time.time()
        _verbose_log(f"[BATCH] 阶段2完成 - LLM复核耗时: {t_llm_total_end - t_llm_total_start:.2f}s")

    # ========================================
    # 阶段3: 处理未启用LLM时的结果
    # ========================================
    if not FRAUD_ENABLE_LLM and llm_review_samples:
        for data in llm_review_samples:
            sample_id = data["sample_id"]
            question = data["question"]
            model_result = data["model_result"]

            # 尝试使用小模型结果
            if model_result:
                _add_completed_result({"sampleId": sample_id, "answer": model_result["answer"]})
            else:
                # 小模型也无结果，最低兜底：默认分类3
                _add_completed_result({"sampleId": sample_id, "answer": "3"})

    # 最终确认写入（已通过线程安全队列实时写入，这里只确保写入线程完成）
    if result_path:
        _verbose_log(f"[BATCH] 等待写入线程完成所有写入操作...")
        # 等待队列清空
        time.sleep(1)  # 给写入线程一点时间处理剩余任务

    # 构建返回结果列表（按原始顺序）
    results = [None] * len(samples_data)

    # 从写入线程收集的结果映射中构建结果
    if result_path:
        result_map = {r["sampleId"]: r["answer"] for r in all_completed_samples_map.values()}
    else:
        result_map = {r["sampleId"]: r["answer"] for r in all_completed_results}

    for i, data in enumerate(samples_data):
        sample_id = data["sample_id"]
        results[i] = result_map.get(sample_id, "3")

    # 更新比对数据用于统计
    comparison_data = []
    for i, data in enumerate(samples_data):
        sample_id = data["sample_id"]
        model_result = model_results[i]
        llm_result = llm_results_map.get(sample_id)
        final_result = results[i]

        comparison_data.append({
            "sample_id": sample_id,
            "model_result": model_result["answer"] if model_result else None,
            "model_confidence": model_result.get("confidence") if model_result else None,
            "llm_result": llm_result["answer"] if llm_result else None,
            "llm_confidence": llm_result.get("confidence") if llm_result else None,
            "final_result": final_result,
            "source": "llm" if llm_result else ("model" if model_result else "default")
        })

    global _COMPARISON_DATA
    _COMPARISON_DATA = comparison_data

    # 输出统计
    model_count = sum(1 for d in comparison_data if d["source"] == "model")
    llm_count = sum(1 for d in comparison_data if d["source"] == "llm")
    default_count = sum(1 for d in comparison_data if d["source"] == "default")

    _verbose_log(f"[BATCH] 结果统计: 小模型={model_count}, LLM复核={llm_count}, 默认={default_count}")

    return results


# 全局比对数据存储
_COMPARISON_DATA = []


def get_comparison_data() -> List[Dict[str, Any]]:
    """获取比对数据，用于结果分析"""
    global _COMPARISON_DATA
    return _COMPARISON_DATA
