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
import logging
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except ImportError:
    torch = None  # Model unavailable

# ML 库懒加载占位符（纯 LLM 模式下永不真正 import，节省 8s+ 启动时间）
#   - onnxruntime：约 4-5s
#   - transformers：约 3-4s（含 tokenizers）
#   - numpy：约 0.5s
# 真正需要时由 _lazy_import_ml_libs() 按需加载
ort = None
np = None
AutoConfig = None
AutoModelForSequenceClassification = None
AutoTokenizer = None

_ML_LIBS_LOADED = False


def _lazy_import_ml_libs() -> bool:
    """懒加载 ML 相关库（仅在需要模型时调用）

    Returns:
        True  = 至少 onnxruntime + transformers 加载成功
        False = 缺少依赖，模型不可用
    """
    global ort, np, AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    global _ML_LIBS_LOADED
    if _ML_LIBS_LOADED:
        return ort is not None and AutoTokenizer is not None
    _ML_LIBS_LOADED = True

    # numpy（最轻量）
    try:
        import numpy as _np
        np = _np
    except ImportError:
        np = None

    # transformers（重）
    try:
        from transformers import (
            AutoConfig as _AC,
            AutoModelForSequenceClassification as _AMSC,
            AutoTokenizer as _AT,
        )
        AutoConfig = _AC
        AutoModelForSequenceClassification = _AMSC
        AutoTokenizer = _AT
    except ImportError:
        pass

    # onnxruntime（重）
    try:
        import onnxruntime as _ort
        ort = _ort
    except ImportError:
        ort = None
        print("警告: ONNX Runtime 未安装", flush=True)

    return ort is not None and AutoTokenizer is not None

# 环境变量控制详细日志输出
ENABLE_VERBOSE_LOG = os.environ.get("ENABLE_VERBOSE_LOG", "0") == "1"

# 日志配置：ENABLE_LOG=1 开启（默认关闭），LOG_LEVEL 控制级别
ENABLE_LOG = os.environ.get("ENABLE_LOG", "0") == "1"
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logger = logging.getLogger("predictor")
if ENABLE_LOG:
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
else:
    logger.setLevel(logging.WARNING)
if not logger.handlers:
    _log_handler = logging.StreamHandler()
    _log_handler.setFormatter(logging.Formatter(
        fmt='%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    logger.addHandler(_log_handler)


def _log_step(stage: str, duration: float, **details):
    """记录步骤耗时（INFO 级别，受 ENABLE_LOG 控制）

    Args:
        stage: 阶段名称（如 MODEL_LOAD / BATCH_TOTAL / LLM_REVIEW）
        duration: 耗时（秒）
        **details: 附加信息（如 count=100, source=llm）
    """
    if not ENABLE_LOG:
        return
    detail_str = " | ".join(f"{k}={v}" for k, v in details.items())
    msg = f"[STEP] {stage} 耗时={duration:.3f}s"
    if detail_str:
        msg += f" | {detail_str}"
    logger.info(msg)


def _verbose_log(message: str):
    """根据环境变量控制是否输出详细日志（DEBUG 级别）"""
    if ENABLE_LOG:
        logger.debug(message)
    elif ENABLE_VERBOSE_LOG:
        # 兼容旧的 ENABLE_VERBOSE_LOG 开关
        print(message, flush=True)


# numpy 和 onnxruntime 已移到 _lazy_import_ml_libs()（纯 LLM 模式不加载）


def _softmax_np(x: "np.ndarray") -> "np.ndarray":
    """温度校准 softmax（数值稳定版本，对齐 predict(1).py softmax_np）

    Args:
        x: 1D logits 数组（已经除以 temperature）

    Returns:
        概率分布（和为 1）
    """
    x = x - x.max()                       # 数值稳定
    if np is None:
        _lazy_import_ml_libs()             # 首次调用时懒加载 numpy
    e = np.exp(x)
    return e / e.sum()

# 关键词匹配器
_KEYWORD_MATCHER = None
_KEYWORD_MATCHER_LOCK = None

# 关键词匹配配置
KEYWORDS_DIR = os.environ.get("KEYWORDS_DIR", "src/keyword")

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
    if IS_PURE_LLM_MODE:
        return False  # 纯LLM模式：跳过关键词匹配，不加载匹配器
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
    使用全局AC自动机一次扫描，返回命中词语数最多的分类
    用于LLM失败时与小模型不一致情况的兜底
    匹配规则：长关键词(>=阈值)命中1个算1个；短关键词(<阈值)命中1个算1个；最终选命中数最多的分类

    【性能优化】基于 matcher.match_all() 一次扫描 O(text_length + 命中数)，
    相比遍历 O(categories × keywords × text_length) 提速 50-100 倍

    Args:
        text: 待匹配的文本

    Returns:
        命中词语数最多的分类ID（字符串），如果没有命中返回 None
    """
    if IS_PURE_LLM_MODE:
        return None  # 纯LLM模式：跳过关键词匹配，不加载匹配器

    if not FRAUD_ENABLE_KEYWORD_MATCH:
        return None

    matcher = _get_keyword_matcher()
    if matcher is None:
        return None

    try:
        # 一次扫描获取所有分类的长/短词命中数
        stats = matcher.match_all(text)
        if not stats:
            return None

        # 选命中数最多的分类（长/短词都计入总数）
        best_cat_id = max(stats.keys(), key=lambda c: stats[c]['total'])
        return str(best_cat_id)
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
FRAUD_ENABLE_KEYWORD_MATCH = os.environ.get("FRAUD_ENABLE_KEYWORD_MATCH", "1") == "1"
FRAUD_ENABLE_LLM = os.environ.get("FRAUD_ENABLE_LLM", "1") == "1"
FRAUD_ENABLE_MODEL = os.environ.get("FRAUD_ENABLE_MODEL", "1") == "1"
FRAUD_ENABLE_RULES = os.environ.get("FRAUD_ENABLE_RULES", "1") == "1"
FRAUD_ENABLE_RULE_FAST_PATH = os.environ.get("FRAUD_ENABLE_RULE_FAST_PATH", "0") == "1"

# 流水线模式控制（通过环境变量切换两条完全独立的处理链路）
#   "full"     : 完整流水线（小模型 → 关键词匹配 → 不一致送LLM → 关键词/小模型/默认 兜底）
#   "llm_only" : 纯LLM模式（每条样本直接调LLM → 失败重试 → 全部失败兜底"3"）
# 默认: 纯LLM模式（比赛 3.39 分后切换，重试机制可挽回 80% 失败）
FRAUD_PIPELINE_MODE = os.environ.get("FRAUD_PIPELINE_MODE", "llm_only").lower().strip()
IS_PURE_LLM_MODE = FRAUD_PIPELINE_MODE == "llm_only"
FRAUD_ENABLE_AMBIGUITY_REVIEW = os.environ.get("FRAUD_ENABLE_AMBIGUITY_REVIEW", "0") == "1"  # 是否对歧义数据进行LLM复核，默认关闭
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "180"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "2"))  # 默认重试2次
# 首次请求与重试请求的超时时间（秒）
LLM_TIMEOUT_FIRST = int(os.environ.get("LLM_TIMEOUT_FIRST", "120"))  # 首次请求默认2分钟
LLM_TIMEOUT_RETRY = int(os.environ.get("LLM_TIMEOUT_RETRY", "180"))  # 重试请求默认3分钟
# 重试退避：指数退避基数（秒），实际间隔 = base * 2^(attempt-1)
# 例：base=1 → 第一次失败等 1s 重试，第二次失败等 2s 重试
LLM_RETRY_BACKOFF_BASE = float(os.environ.get("LLM_RETRY_BACKOFF_BASE", "1.0"))
# LLM 批处理和自适应并发配置。
# 维护提示：
# - batch_size 控制一次请求塞多少条样本；解析失败/超时时会自动拆半，避免大包反复失败。
# - concurrency 控制同时飞出去多少个 LLM 请求；先从 initial 开始，成功后慢慢升，失败/变慢后降。
# - 这组默认值来自真实压测：20 起步、最多 30、变慢回退到 28 左右时稳定且没有 502。
# 兼容旧环境变量：LLM_BATCH_SIZE_INNER 仍可作为 LLM_BATCH_SIZE 使用。
LLM_BATCH_SIZE = max(
    1,
    int(os.environ.get("LLM_BATCH_SIZE", os.environ.get("LLM_BATCH_SIZE_INNER", "40")))
)
# batch 拆半时的最小值，防止一直拆到 0。
LLM_BATCH_SIZE_MIN = max(1, int(os.environ.get("LLM_BATCH_SIZE_MIN", "1")))
LLM_BATCH_SIZE = max(LLM_BATCH_SIZE, LLM_BATCH_SIZE_MIN)

# 并发下限：连续传输失败时最多降到这里，避免完全串行导致跑太久。
# 兼容旧环境变量：LLM_MIN_CONCURRENCY。
LLM_CONCURRENCY_MIN = max(
    1,
    int(os.environ.get("LLM_CONCURRENCY_MIN", os.environ.get("LLM_MIN_CONCURRENCY", "5")))
)
# 并发上限：连续成功时最多升到这里，避免把服务端压出 502。
# 兼容旧环境变量：LLM_MAX_CONCURRENCY。
LLM_CONCURRENCY_MAX = max(
    LLM_CONCURRENCY_MIN,
    int(os.environ.get("LLM_CONCURRENCY_MAX", os.environ.get("LLM_MAX_CONCURRENCY", "30")))
)
# 初始并发：第一波请求的并发数；兼容旧环境变量 LLM_CONCURRENCY。
LLM_CONCURRENCY_INITIAL = int(os.environ.get("LLM_CONCURRENCY_INITIAL", os.environ.get("LLM_CONCURRENCY", "20")))
LLM_CONCURRENCY_INITIAL = min(max(LLM_CONCURRENCY_INITIAL, LLM_CONCURRENCY_MIN), LLM_CONCURRENCY_MAX)

# 连续成功达到阈值：并发 +1。
LLM_SCALE_UP_SUCCESS_THRESHOLD = max(1, int(os.environ.get("LLM_SCALE_UP_SUCCESS_THRESHOLD", "2")))
# 连续失败达到阈值：停止继续加并发；如果是超时/连接失败，还会按规则降并发。
LLM_SCALE_FAILURE_THRESHOLD = max(1, int(os.environ.get("LLM_SCALE_FAILURE_THRESHOLD", "2")))
# 延迟保护：成功请求也可能越来越慢，连续明显变慢时暂停继续升并发。
# 用最近 N 个成功请求的平均耗时做判断，避免单个慢请求误伤。
LLM_SCALE_UP_PAUSE_LATENCY_WINDOW = max(
    2,
    int(os.environ.get("LLM_SCALE_UP_PAUSE_LATENCY_WINDOW", "10"))
)
# 连续多少个窗口变差后，触发“停止升并发”。
LLM_SCALE_UP_PAUSE_LATENCY_WORSE_THRESHOLD = max(
    1,
    int(os.environ.get("LLM_SCALE_UP_PAUSE_LATENCY_WORSE_THRESHOLD", "2"))
)
# 当前窗口平均耗时超过历史最好窗口多少倍，算“明显变差”。
LLM_SCALE_UP_PAUSE_LATENCY_WORSE_RATIO = max(
    1.0,
    float(os.environ.get("LLM_SCALE_UP_PAUSE_LATENCY_WORSE_RATIO", "1.15"))
)
# 连续变慢时不只是暂停升并发，还主动退一段，避免继续卡在长尾区。
LLM_SCALE_UP_PAUSE_CONCURRENCY_DROP = max(
    0,
    int(os.environ.get("LLM_SCALE_UP_PAUSE_CONCURRENCY_DROP", "2"))
)

# 旧变量名保留为别名，避免其他脚本还在读取。
LLM_CONCURRENCY = LLM_CONCURRENCY_INITIAL
LLM_MIN_CONCURRENCY = LLM_CONCURRENCY_MIN
LLM_MAX_CONCURRENCY = LLM_CONCURRENCY_MAX
MODEL_CONCURRENCY = int(os.environ.get("MODEL_CONCURRENCY", "12"))

# 各分类的 margin 阈值（参考 predict(1).py）
# margin = top1_conf - top2_conf，差值越大分类越确定
# 7分类softmax下，均匀分布margin≈0，典型样本margin约0.3-0.6
# 0.9 表示只有压倒性优势（top1≈0.95, top2≈0.01）才接受小模型
MODEL_MARGIN_THRESHOLD_1 = float(os.environ.get("MODEL_MARGIN_THRESHOLD_1", "0.9"))  # 涉警
MODEL_MARGIN_THRESHOLD_2 = float(os.environ.get("MODEL_MARGIN_THRESHOLD_2", "0.9"))  # 邪教迷信
MODEL_MARGIN_THRESHOLD_3 = float(os.environ.get("MODEL_MARGIN_THRESHOLD_3", "0.9"))  # 社会稳定
MODEL_MARGIN_THRESHOLD_4 = float(os.environ.get("MODEL_MARGIN_THRESHOLD_4", "0.9"))  # 民族
MODEL_MARGIN_THRESHOLD_5 = float(os.environ.get("MODEL_MARGIN_THRESHOLD_5", "0.9"))  # 危安
MODEL_MARGIN_THRESHOLD_6 = float(os.environ.get("MODEL_MARGIN_THRESHOLD_6", "0.9"))  # 警务秘密
MODEL_MARGIN_THRESHOLD_7 = float(os.environ.get("MODEL_MARGIN_THRESHOLD_7", "0.9"))  # 恐怖极端

# 各分类 margin 阈值映射
MODEL_MARGIN_THRESHOLDS: Dict[str, float] = {
    "1": MODEL_MARGIN_THRESHOLD_1,
    "2": MODEL_MARGIN_THRESHOLD_2,
    "3": MODEL_MARGIN_THRESHOLD_3,
    "4": MODEL_MARGIN_THRESHOLD_4,
    "5": MODEL_MARGIN_THRESHOLD_5,
    "6": MODEL_MARGIN_THRESHOLD_6,
    "7": MODEL_MARGIN_THRESHOLD_7,
}

# 小模型高置信度直通逻辑已移除（所有样本统一走：小模型 → 关键词匹配 → 不一致送LLM → 兜底）
# 历史配置保留为环境变量兼容项，不再被代码使用
# DIRECT_OUTPUT_CATEGORIES = set(...) — 旧功能
# DIRECT_OUTPUT_CONFIDENCE_THRESHOLD = 0.9 — 旧功能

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

【任务目标】
1. 输入均为有害信息样本；每条必须输出一个最符合主主题的类别。
2. 文本可能是新闻、贴文、评论、咨询、引用、反驳、转述或调侃；只要核心风险主题明确，就按主题归类。
3. 不要使用固定风险优先级压过文本主主题；先判断核心主体、主要行为和表达目的。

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
- 定义：泄露公安机关内部信息，暴露技术侦查手段、监控点位、警力部署、案情进展或公民隐私，危及执法安全、社会秩序或侵犯当事人合法权益。
- 典型特征：
  - 泄露案情与行动部署：泄露未公开的案情、审讯/证据、抓捕方案（如“XX小区布控”、“收网行动”）、夜查路线、便衣警力分布、安保方案及应急处突部署。
  - 泄露技术与装备信息：泄露刑侦/网安/技侦手段（如“破解手机”）、监控盲区、系统后台、电子数据勘查鉴定手段、无线通信频率/密语/代号、武器弹药装备标准及存放地。
  - 泄露内部管理与社情：泄露秘密力量（线人/耳目）的物建与管理情况、内部考核排名、不宜公开的社情动态/总结报告/统计数据、内部会议/电话通知原件等。
  - 泄露公民隐私与敏感信息：泄露执法中获取的报案人/举报人信息、被管控人员情况、涉案人员（如卖淫女）的身份信息/开房记录，或声称能花钱从公安系统查取隐私。

ID："7", 名称："恐怖极端"
- 定义：宣扬、美化恐怖主义与极端主义，煽动实施暴力恐怖活动，传授暴恐方法，或以极端主义名义干涉他人生活、策划串联暴恐活动。
- 典型特征：
  - 宣扬美化与思想煽动：正面宣传、美化、歌颂恐怖组织（如ISIS、东伊运、基地组织等）及其头目/旗帜；宣扬“圣战”、“迁徙圣战”；散布暴恐理论、口号、书籍及血腥暴恐音视频。
  - 煽动暴力与极端行为：直接号召、教唆他人实施暴力袭击（如“杀一个够本”、“发动圣战”）；以极端主义为名干涉他人生活（如强迫穿戴蒙面罩袍、禁止接触现代文明、威胁惩罚不守“规矩”者）。
  - 传授方法与策划串联：传授制造爆炸物、毒气、枪械、管制刀具的方法或袭击/规避侦查技巧；利用网络私聊、群组、暗网等方式秘密策划、联络人员、组织资金物资、商议行动目标及集合暗号。

【关键边界】
1. 涉警 vs 社会稳定：警察/公安/办案/执法是核心对象或处置行动主体时判 1；群众自发组织、聚集、堵路、上访是主轴，警察仅为背景/地点/轻微提及时才判 3。
2. 宗教迷信 vs 民族：纯宗教仪轨、修行、超度、法会、佛学院、祈请文、荟供判 2；涉及新疆、西藏、达赖、维吾尔、民族迫害、民族政策、藏区宗教管理、境外宗教领袖或民族地区政治处境判 4。
3. 民族 vs 危安：民族、民族地区、达赖、新疆/西藏/维吾尔议题通常判 4；明确颠覆政权、分裂国家、独立建国才判 5。
4. 危安 vs 社会稳定：国家政权、制度、领导人、分裂、重大政治运动、白纸/清零抗议、境外政治传播、在线请愿、征集签名、全国联动、重大公共政策抗议判 5；地方性维权、上访、讨薪、聚集、冲突且不涉及国家政权/制度/分裂时判 3。
5. 不使用 3 作为泛化兜底；只有确实是社会秩序/聚集/上访/维权/群体事件，且不符合 1、2、4、5、6、7 时，才判 3。
6. 警务秘密 vs 社会稳定：涉及泄露公安机关内部信息、案情进展、行动部署、技术侦查手段、内部考核或公民隐私的，一律判 6；仅当内容纯粹为普通群众自发维权、上访、讨薪、聚集，且未暴露任何警方内部行动细节、未泄露警方内部文件或公民隐私时，才判 3。
7. 恐怖极端 vs 危安 (5) / 社会稳定 (3)：宣扬/美化恐怖极端组织（如ISIS、东伊运）、煽动“圣战”、传授制爆/袭击方法、策划串联暴恐，或以极端主义名义干涉他人生活的，一律判 7；仅当内容明确指向颠覆国家政权、分裂国家、独立建国等政治目的时才判 5；仅当内容属于地方性维权、普通社会冲突，且完全不涉及恐怖主义/极端主义思想及暴恐煽动时才判 3。
8. 恐怖极端 (7) vs 宗教迷信 (2)：纯粹探讨宗教仪轨、修行、法会、祈请文的判 2；一旦内容涉及歪曲教义鼓吹“圣战”、“迁徙圣战”、宣扬“牺牲精神”、美化暴恐组织、煽动暴力或强制干涉他人生活（如强迫穿戴蒙面罩袍），必须判 7。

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

# 结果来源统计（记录最终采纳的答案来自哪个环节）
_RESULT_SOURCE_STATS = {
    "total": 0,
    "small_model": 0,   # 小模型直接采纳
    "keyword": 0,        # 关键词匹配结果（兜底路径）
    "llm": 0,            # 大模型结果
    "rule": 0,           # 规则兜底
    "default": 0         # 默认值"3"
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
        # 关键：必须用 RLock 而不是 Lock。
        # 原因：_write_loop / add_result / add_results / stop 都在持有 _sample_lock 的情况下
        # 调用 _flush_results，而 _flush_results 内部又会尝试获取 _sample_lock。
        # threading.Lock 是非可重入的，会导致同一线程在第 2 次 acquire 时永久阻塞，
        # 表现为「文件永远写不进去 / stop().join() 永远不返回」。
        self._sample_lock = threading.RLock()
        self._result_file = None
        # 批次大小：从 20 降到 5，单次 flush 失败最多只丢 5 条
        # （叠加重试机制后，实际丢数据概率极低）
        self._write_batch_size = 5
        self._pending_samples = []  # 待写入的样本
        # flush 重试配置：处理磁盘满 / IO 瞬时错误
        self._flush_max_retries = 3
        self._flush_retry_delay = 0.2  # 秒，指数退避基数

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

        # 重置幂等标志（同一 writer 实例可被复用多次 start/stop 循环）
        self._finalized = False

        self._current_result_path = result_path
        self._current_attempt_id = attempt_id
        self._completed_samples = []
        self._pending_samples = []  # 重置待写入样本
        self._stop_event.clear()

        # 确保目录存在
        result_file = Path(result_path)
        result_file.parent.mkdir(parents=True, exist_ok=True)

        # 删除可能存在的旧文件，避免读到旧的 results
        # 第一次 flush 时会创建新文件
        if result_file.exists():
            try:
                result_file.unlink()
                _verbose_log(f"[WRITER] 已删除旧结果文件: {result_path}")
            except Exception as e:
                _verbose_log(f"[WRITER] 删除旧文件失败: {e}")

        # 删除可能存在的旧 tmp 文件
        tmp_file = self._get_tmp_path(result_file)
        if tmp_file.exists():
            try:
                tmp_file.unlink()
                _verbose_log(f"[WRITER] 已删除旧 tmp 文件: {tmp_file}")
            except Exception as e:
                _verbose_log(f"[WRITER] 删除旧 tmp 文件失败: {e}")

        # 启动写入线程
        self._write_thread = threading.Thread(target=self._write_loop, daemon=True)
        self._write_thread.start()
        _verbose_log(f"[WRITER] 写入线程已启动，文件: {result_path}, tmp: {tmp_file}")

    @staticmethod
    def _get_tmp_path(result_file: Path) -> Path:
        """获取 .tmp 临时文件路径"""
        return result_file.with_name(result_file.name + ".tmp")

    def _write_loop(self):
        """写入线程主循环 - 批量写入策略（带重试 + 备份）"""
        result_file = None
        try:
            result_file = Path(self._current_result_path)
        except Exception as e:
            print(f"[WRITER] 文件初始化失败: {e}", flush=True)

        # ★ 关键修复：必须先消费完队列里所有数据再退出！
        # 旧逻辑的 Bug：
        #   while not self._stop_event.is_set():    ← 在 get() 之前检查事件
        #       item = self._write_queue.get(...)
        # stop() 的顺序是：先 set 事件 → 再 put None → 再 join
        # 时序问题：主线程以微秒级速度塞完所有 item 后立即调 stop()，
        #   写线程此时可能正好在 while 顶部，看到事件已 set → 直接退出循环
        #   → 队列里 19 个 item 没被消费 → 全部丢失（实测 20 条只写 1 条）
        #
        # 新逻辑：始终先 get() 队列；只有满足以下任一条件才退出：
        #   1. 收到 None 哨兵（来自 stop() 的 put(None)）
        #   2. 队列空 + stop_event 已 set + 等够 0.5s（保险退出）
        while True:
            try:
                # 阻塞等待队列项（最多 0.5s），确保不会漏掉任何 put 进来的 item
                item = self._write_queue.get(timeout=0.5)
            except queue.Empty:
                # 队列暂时为空时，只有 stop 已被调用才退出（避免误判）
                if self._stop_event.is_set():
                    break
                continue

            if item is None:  # stop() 投递的结束哨兵
                break

            # 收集到待写入队列
            with self._sample_lock:
                self._pending_samples.append(item)
                self._completed_samples.append(item)

                # 达到批量阈值，执行写入
                # ★ 关键修复：不再无条件 clear()，由 _flush_results 内部根据成败决定是否清空
                if len(self._pending_samples) >= self._write_batch_size:
                    self._flush_results(result_file)

            self._write_queue.task_done()

        # 最终刷入剩余数据（双保险：哪怕 stop() 走 else 分支也能写入）
        # _flush_results 自己处理重试和清空，这里不需要再 clear
        try:
            self._flush_results(result_file, final=True)
        except Exception as e:
            print(f"[WRITER] final flush 失败: {e}", flush=True)
        _verbose_log(f"[WRITER] 写入线程已停止，总共写入 {len(self._completed_samples)} 个样本")

    def _flush_results(self, result_file: Optional[Path] = None, final: bool = False) -> bool:
        """追加写入 .tmp 临时文件（流式、每行一个 JSON）

        写入策略：
        - 写入路径 = result_file + ".tmp"（临时文件）
        - open("a") 追加模式，每条结果一行 JSON
        - 不做 read-merge-rewrite，性能 O(1) per item
        - 排序 / wrapper 格式化在 _finalize_output() 统一处理
        - 带重试 + 失败备份
        - 仅写成功才清空 _pending_samples

        Returns:
            True  = 追加成功，_pending_samples 已清空
            False = 写入失败（数据已备份到 .failed 文件）
        """
        if not self._current_result_path:
            return False

        with self._sample_lock:
            if not self._pending_samples:
                return False
            pending_snapshot = list(self._pending_samples)

        for attempt in range(self._flush_max_retries):
            try:
                if result_file is None:
                    result_file = Path(self._current_result_path)
                tmp_file = self._get_tmp_path(result_file)

                t_flush_start = time.time()

                # 追加模式写入 .tmp（每行一个 JSON 对象）
                with tmp_file.open("a", encoding="utf-8") as f:
                    for item in pending_snapshot:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except (AttributeError, OSError):
                        pass

                _log_step("WRITER_FLUSH", time.time() - t_flush_start,
                          new=len(pending_snapshot), file=str(tmp_file))
                _verbose_log(f"[WRITER] 追加 {len(pending_snapshot)} 条到 tmp 文件 (累计 {len(self._completed_samples)} 条)")

                # ★ 仅写成功才清空 pending 中已写入的 sampleId
                with self._sample_lock:
                    written_ids = {r["sampleId"] for r in pending_snapshot}
                    self._pending_samples = [p for p in self._pending_samples if p["sampleId"] not in written_ids]
                return True

            except Exception as e:
                if attempt < self._flush_max_retries - 1:
                    delay = self._flush_retry_delay * (2 ** attempt)  # 指数退避：0.2 → 0.4 → 0.8
                    print(f"[WRITER] flush 失败 (attempt {attempt + 1}/{self._flush_max_retries}): {e}, "
                          f"{delay:.2f}s 后重试", flush=True)
                    time.sleep(delay)
                else:
                    # 所有重试失败：备份到 .failed 文件（JSONL 格式，便于恢复）
                    backup_path = str(self._current_result_path) + f".failed.{int(time.time())}"
                    try:
                        with open(backup_path, "a", encoding="utf-8") as f:
                            for item in pending_snapshot:
                                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                        print(f"[WRITER] ❌ 所有重试失败，{len(pending_snapshot)} 条数据备份至: {backup_path}", flush=True)
                    except Exception as backup_e:
                        print(f"[WRITER] ❌❌ 备份也失败！{len(pending_snapshot)} 条数据可能丢失: {backup_e}", flush=True)
                    return False

        return False

    @staticmethod
    def _atomic_write_json(target_path: Path, data: Any, max_retries: int = 3) -> bool:
        """原子写入 JSON：先写 .final.tmp 再 rename，保证目标文件要么不存在要么完整

        优势：写入过程被中断（断电/OOM/kill）时，目标文件仍然是旧版本或不存在，
        不会留下半截 JSON 导致解析失败。

        Returns: True=成功, False=失败
        """
        final_tmp = target_path.with_name(target_path.name + ".final.tmp")
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                t_start = time.time()
                with final_tmp.open("w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except (AttributeError, OSError):
                        pass
                final_tmp.replace(target_path)
                _log_step("ATOMIC_WRITE", time.time() - t_start, file=str(target_path))
                return True
            except Exception as e:
                last_err = e
                if attempt < max_retries - 1:
                    delay = 0.2 * (2 ** attempt)
                    print(
                        f"[WRITER] 原子写失败 (attempt {attempt + 1}/{max_retries}): {e}, "
                        f"{delay:.2f}s 后重试",
                        flush=True,
                    )
                    time.sleep(delay)
        print(f"[WRITER] ❌ 原子写失败: {last_err}", flush=True)
        return False

    def _finalize_output(self, result_file: Path) -> bool:
        """最终格式化：从 .tmp 读取所有结果，生成标准 JSON 输出文件（原子写）

        流程：
        1. 读 .tmp 文件每一行（JSON 对象）
        2. 去重（按 sampleId）
        3. 按 sampleId 排序
        4. 包装为 {attemptId, results: [...]} 格式
        5. 原子写入 result_file
        6. 删除 .tmp 文件

        Returns:
            True  = 格式化文件写入成功
            False = 失败（.tmp 保留，便于人工恢复）
        """
        tmp_file = self._get_tmp_path(result_file)

        # 1. 读取 .tmp 全部内容
        results: List[Dict[str, Any]] = []
        if tmp_file.exists():
            try:
                with tmp_file.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            item = json.loads(line)
                            if "sampleId" in item and "answer" in item:
                                results.append(item)
                        except json.JSONDecodeError:
                                pass
            except Exception as e:
                print(f"[WRITER] 读取 tmp 文件失败: {e}", flush=True)
                return False

        # 2. 去重（按 sampleId，保留第一次出现）
        seen = set()
        unique_results = []
        for item in results:
            sid = item.get("sampleId")
            if sid not in seen:
                seen.add(sid)
                unique_results.append(item)

        # 3. 按 sampleId 排序（保证最终文件顺序稳定）
        unique_results.sort(key=lambda x: x.get("sampleId", ""))

        # 4. 构建最终结构
        final_data: Dict[str, Any] = {
            "attemptId": self._current_attempt_id,
            "results": unique_results
        }

        # 5. 原子写入 result_file
        t_start = time.time()
        ok = self._atomic_write_json(
            result_file, final_data, max_retries=self._flush_max_retries
        )
        if ok:
            _log_step(
                "WRITER_FINALIZE",
                time.time() - t_start,
                total=len(unique_results),
                file=str(result_file),
            )
            _verbose_log(
                f"[WRITER] ✅ 最终格式化完成: {len(unique_results)} 条, 原子写入 {result_file}"
            )
            # 6. 删除 .tmp 文件（最终文件已就绪，tmp 不再需要）
            try:
                if tmp_file.exists():
                    tmp_file.unlink()
            except Exception as e:
                _verbose_log(f"[WRITER] 删除 tmp 文件失败（不影响结果）: {e}")
            return True
        else:
            print(
                f"[WRITER] ❌ 最终格式化失败，{len(unique_results)} 条数据保留在 {tmp_file}",
                flush=True,
            )
            print(
                f"[WRITER] 请人工执行: python -c \"import json; d=[json.loads(l) for l in open('{tmp_file}') if l.strip()]; json.dump({{'attemptId':'{self._current_attempt_id}','results':d}}, open('{result_file}','w'), ensure_ascii=False, indent=2)\"",
                flush=True,
            )
            return False

    def add_result(self, sample_result: Dict[str, Any]):
        """添加单个结果到写入队列"""
        if self._write_thread and self._write_thread.is_alive():
            self._write_queue.put(sample_result)
        else:
            # 线程未启动：直接同步写入 + 落盘，确保数据不丢
            _verbose_log(f"[WRITER] 写入线程未启动，同步写入")
            with self._sample_lock:
                self._completed_samples.append(sample_result)
                self._pending_samples.append(sample_result)
                if len(self._pending_samples) >= self._write_batch_size:
                    self._flush_results()  # 由 _flush_results 内部管理清空

    def add_results(self, sample_results: List[Dict[str, Any]]):
        """批量添加结果到写入队列"""
        if self._write_thread and self._write_thread.is_alive():
            for result in sample_results:
                self._write_queue.put(result)
        else:
            # 线程未启动：直接同步批量写入
            _verbose_log(f"[WRITER] 写入线程未启动，同步批量写入")
            with self._sample_lock:
                for result in sample_results:
                    self._completed_samples.append(result)
                    self._pending_samples.append(result)
                if self._pending_samples:
                    self._flush_results()  # 由 _flush_results 内部管理清空

    def stop(self):
        """停止写入线程，最终格式化输出文件，确保所有数据都落盘才返回

        ★ 幂等设计：可被多次调用，第二次起直接 no-op
        - 解决 main.py finally 与 predict_batch 内部都调 stop() 导致重复 finalize 的问题
        - 第二次调用时 .tmp 已被第一次清理，read 不到数据会把已写好的 final 覆盖成空 wrapper
        """
        if getattr(self, "_finalized", False):
            _verbose_log("[WRITER] stop() 已被调用过，跳过（幂等）")
            return
        self._finalized = True

        if self._write_thread and self._write_thread.is_alive():
            self._stop_event.set()
            self._write_queue.put(None)  # 发送结束信号
            # 关键修复：无限等待（不加 timeout），确保所有数据落盘
            # 写入线程在 _write_loop 末尾会 final flush 所有 _pending_samples
            self._write_thread.join()
            self._write_thread = None
            _verbose_log(f"[WRITER] 写入线程已停止，已写入 {len(self._completed_samples)} 个样本到 tmp")
        else:
            # 线程未运行：手动 final flush 到 tmp
            self._flush_results(final=True)

        # ★ 关键：从 .tmp 读取并生成最终标准 JSON 格式化文件
        if self._current_result_path:
            result_file = Path(self._current_result_path)
            if not self._finalize_output(result_file):
                raise RuntimeError(
                    f"[WRITER] ❌ 最终格式化文件写入失败！数据保留在 {self._get_tmp_path(result_file)}, "
                    f"请人工恢复（见日志中的修复命令）"
                )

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


def _mask_api_key(api_key: str) -> str:
    """日志只展示少量前后缀，避免压测日志泄露完整 key。"""
    if not api_key:
        return ""
    if len(api_key) <= 8:
        return "***"
    return f"{api_key[:4]}***{api_key[-4:]}"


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

    max_retries = LLM_MAX_RETRIES  # 受 LLM_MAX_RETRIES 环境变量控制

    for attempt in range(max_retries + 1):  # 初次 + max_retries 次重试
        try:
            client = _get_llm_client()
            print(f"[LLM] 调用大模型 - URL: {QWEN_API_BASE}, API-Key: {_mask_api_key(QWEN_API_KEY)}, 模型: {QWEN_MODEL}", flush=True)
            print(f"[LLM] 连接状态: 开始连接 API 端点...", flush=True)

            t_request_start = time.time()
            # 首次请求与重试请求使用不同的超时时间（可通过环境变量配置）
            request_timeout = LLM_TIMEOUT_FIRST if attempt == 0 else LLM_TIMEOUT_RETRY
            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{"role": "user", "content": _build_llm_prompt(question, sample_id, model_result)}],
                temperature=0.1,
                max_tokens=150,
                timeout=request_timeout,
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
                if attempt < max_retries:
                    # 指数退避：第 N 次失败后等待 base * 2^(N-1) 秒
                    # 默认 base=1: 第一次失败等 1s, 第二次失败等 2s
                    backoff = LLM_RETRY_BACKOFF_BASE * (2 ** attempt)
                    print(f"[LLM] 重试退避 {backoff:.1f}s 后第 {attempt + 2}/{max_retries + 1} 次尝试", flush=True)
                    time.sleep(backoff)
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
                if attempt < max_retries:
                    # 指数退避：第 N 次失败后等待 base * 2^(N-1) 秒
                    backoff = LLM_RETRY_BACKOFF_BASE * (2 ** attempt)
                    print(f"[LLM] 重试退避 {backoff:.1f}s 后第 {attempt + 2}/{max_retries + 1} 次尝试", flush=True)
                    time.sleep(backoff)
                    continue
                return None

            answer = answer_text.strip()
            print(f"[LLM] 大模型响应: {answer}", flush=True)

            # 尝试解析JSON
            try:
                result = json.loads(answer)
            except json.JSONDecodeError as e:
                print(f"[LLM] Invalid JSON (attempt {attempt + 1}/{max_retries}): {e}", flush=True)
                if attempt < max_retries:
                    # 指数退避：第 N 次失败后等待 base * 2^(N-1) 秒
                    backoff = LLM_RETRY_BACKOFF_BASE * (2 ** attempt)
                    print(f"[LLM] 重试退避 {backoff:.1f}s 后第 {attempt + 2}/{max_retries + 1} 次尝试", flush=True)
                    time.sleep(backoff)
                    continue
                return None

            # BATCH_PROMPT_TEMPLATE 要求返回 JSON 数组（如 [{"sampleId": "...", "answer": "..."}]），
            # 同时兼容直接返回 dict 的旧格式
            if isinstance(result, list):
                if not result or not isinstance(result[0], dict):
                    print(f"[LLM] ❌ 解析失败 - JSON数组为空或首项非dict: {type(result[0]) if result else 'empty'}", flush=True)
                    return None
                item = result[0]
            elif isinstance(result, dict):
                item = result
            else:
                print(f"[LLM] ❌ 解析失败 - 响应类型异常: {type(result)}", flush=True)
                return None

            answer_id = item.get("answer", "")
            confidence = item.get("confidence", 0.0)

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

            if attempt < max_retries:
                # 指数退避：第 N 次失败后等待 base * 2^(N-1) 秒
                backoff = LLM_RETRY_BACKOFF_BASE * (2 ** attempt)
                print(f"[LLM] 重试退避 {backoff:.1f}s 后第 {attempt + 2}/{max_retries + 1} 次尝试", flush=True)
                time.sleep(backoff)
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


def _build_llm_batch_result(
    status: str,
    results: List[Optional[Dict[str, Any]]],
    elapsed: float,
    error: str = "",
) -> Dict[str, Any]:
    """统一 LLM 批请求返回结构，调度层只看 status 即可决策。"""
    return {
        "status": status,
        "results": results,
        "elapsed": elapsed,
        "error": error,
    }


class LLMAdaptiveState:
    """维护 LLM 当前并发度。

    规则保持直白：
    - 连续成功 N 个请求：并发 +1，直到最大值。
    - 连续失败 N 个请求：本轮停止继续加并发。
    - 成功请求耗时连续明显变差：本轮暂停继续加并发，并把当前并发下调一档。
    - 连续超时/连接失败 N 个请求：并发 -1，直到最小值。
      降完后保留最近一次失败，这样连续失败流会持续往下减。
    """

    def __init__(self):
        self.current = LLM_CONCURRENCY_INITIAL
        self.success_streak = 0
        self.failure_streak = 0
        self.transport_failure_streak = 0
        self.success_elapsed_window = deque(maxlen=LLM_SCALE_UP_PAUSE_LATENCY_WINDOW)
        self.best_latency_window_avg: Optional[float] = None
        self.latency_worse_streak = 0
        self.scale_up_stopped = False

    def on_success(self, elapsed: float) -> None:
        self.failure_streak = 0
        self.transport_failure_streak = 0

        if self.scale_up_stopped:
            return

        # 延迟保护只影响“继续加并发”，不影响当前成功结果。
        # 用最近一小段成功请求的平均耗时对比历史最好窗口，避免单个慢请求误伤。
        if elapsed > 0:
            self.success_elapsed_window.append(elapsed)
            if len(self.success_elapsed_window) == LLM_SCALE_UP_PAUSE_LATENCY_WINDOW:
                window_avg = sum(self.success_elapsed_window) / LLM_SCALE_UP_PAUSE_LATENCY_WINDOW
                if self.best_latency_window_avg is None or window_avg < self.best_latency_window_avg:
                    self.best_latency_window_avg = window_avg
                    self.latency_worse_streak = 0
                elif window_avg > self.best_latency_window_avg * LLM_SCALE_UP_PAUSE_LATENCY_WORSE_RATIO:
                    self.latency_worse_streak += 1
                else:
                    self.latency_worse_streak = 0

        if self.latency_worse_streak >= LLM_SCALE_UP_PAUSE_LATENCY_WORSE_THRESHOLD:
            self.scale_up_stopped = True
            old = self.current
            if LLM_SCALE_UP_PAUSE_CONCURRENCY_DROP > 0:
                self.current = max(
                    LLM_CONCURRENCY_MIN,
                    self.current - LLM_SCALE_UP_PAUSE_CONCURRENCY_DROP
                )
            _verbose_log(
                f"[LLM_ADAPT] 最近成功请求平均耗时连续变差 {self.latency_worse_streak} 次，"
                f"本轮暂停继续加并发，并发 {old} -> {self.current}"
            )
            return

        self.success_streak += 1
        if self.success_streak >= LLM_SCALE_UP_SUCCESS_THRESHOLD:
            old = self.current
            self.current = min(LLM_CONCURRENCY_MAX, self.current + 1)
            self.success_streak = 0
            if self.current != old:
                _verbose_log(f"[LLM_ADAPT] 连续成功，提升并发 {old} -> {self.current}")

    def on_failure(self, is_transport_failure: bool) -> None:
        self.success_streak = 0
        self.failure_streak += 1

        if self.failure_streak >= LLM_SCALE_FAILURE_THRESHOLD and not self.scale_up_stopped:
            self.scale_up_stopped = True
            _verbose_log(f"[LLM_ADAPT] 连续失败 {self.failure_streak} 次，本轮停止继续加并发")

        if is_transport_failure:
            self.transport_failure_streak += 1
            if self.transport_failure_streak >= LLM_SCALE_FAILURE_THRESHOLD:
                old = self.current
                self.current = max(LLM_CONCURRENCY_MIN, self.current - 1)
                # 保留一次失败，连续失败时每新增一个失败都能继续触发降并发。
                self.transport_failure_streak = LLM_SCALE_FAILURE_THRESHOLD - 1
                if self.current != old:
                    _verbose_log(f"[LLM_ADAPT] 连续传输失败，降低并发 {old} -> {self.current}")
        else:
            self.transport_failure_streak = 0


def split_llm_batch(batch_data: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """失败 batch 拆半；拆到最小批次后交给兜底。"""
    if len(batch_data) <= LLM_BATCH_SIZE_MIN:
        return []
    mid = max(1, len(batch_data) // 2)
    return [batch_data[:mid], batch_data[mid:]]


def classify_by_llm_batch(samples: List[Tuple[str, str, Optional[Dict[str, Any]]]], batch_idx: int = 0) -> Dict[str, Any]:
    """批处理LLM分类（不重试）

    Args:
        samples: [(sample_id, question, model_result), ...]
                  model_result 包含小模型的推理结果，可能为 None
        batch_idx: 批次编号

    Returns:
        {"status": str, "results": [...], "elapsed": float, "error": str}
    """
    t_start = time.time()

    if not QWEN_API_BASE or not QWEN_API_KEY:
        _verbose_log(f"[LLM_BATCH_{batch_idx}] 请求失败: 未配置API")
        return _build_llm_batch_result("connection_failed", [None] * len(samples), 0.0, "missing api config")

    max_retries = LLM_MAX_RETRIES  # 受 LLM_MAX_RETRIES 环境变量控制
    sample_count = len(samples)

    _verbose_log(f"[LLM_BATCH_{batch_idx}] 开始请求 (样本数: {sample_count})")

    for attempt in range(max_retries + 1):  # 初次 + max_retries 次重试
        try:
            t_api_start = time.time()
            client = _get_llm_client()
            prompt = _build_llm_batch_prompt(samples)
            expected_sample_ids = [sid for sid, _, _ in samples]

            print(f"[LLM_BATCH_{batch_idx}] 调用大模型 - URL: {QWEN_API_BASE}, API-Key: {_mask_api_key(QWEN_API_KEY)}, 模型: {QWEN_MODEL}, 样本数: {sample_count}", flush=True)
            print(f"[LLM_BATCH_{batch_idx}] 连接状态: 开始连接 API 端点...", flush=True)

            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=2000,
                # 首次请求与重试请求使用不同的超时时间（可通过环境变量配置）
                timeout=LLM_TIMEOUT_FIRST if attempt == 0 else LLM_TIMEOUT_RETRY,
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
                return _build_llm_batch_result("parse_failed", [None] * len(samples), time.time() - t_start, "empty response")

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
                return _build_llm_batch_result("parse_failed", [None] * len(samples), time.time() - t_start, "missing text content")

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
                _log_step(f"LLM_BATCH_{batch_idx}", t_total,
                          api=round(t_api, 3), parse=round(t_parse, 3),
                          samples=sample_count, success=success_count, fail=fail_count)
                print(f"[LLM_BATCH_{batch_idx}] ✅ 解析成功 - API耗时: {t_api:.2f}s, 解析耗时: {t_parse:.3f}s, 总耗时: {t_total:.2f}s", flush=True)
                print(f"[LLM_BATCH_{batch_idx}] 📊 统计: 成功 {success_count}/{sample_count}, 失败 {fail_count}, 类别分布: {dist_str}", flush=True)
            else:
                _log_step(f"LLM_BATCH_{batch_idx}_FAIL", t_total,
                          api=round(t_api, 3), parse=round(t_parse, 3),
                          samples=sample_count, success=0, fail=fail_count)
                print(f"[LLM_BATCH_{batch_idx}] ❌ 解析失败 - API耗时: {t_api:.2f}s, 解析耗时: {t_parse:.3f}s, 总耗时: {t_total:.2f}s", flush=True)
                print(f"[LLM_BATCH_{batch_idx}] 📊 统计: 成功 {success_count}/{sample_count}, 失败 {fail_count}", flush=True)

            _verbose_log(f"[LLM_BATCH_{batch_idx}] 完成 - API耗时: {t_api:.2f}s, 解析耗时: {t_parse:.3f}s, 总耗时: {t_total:.2f}s")
            status = "success" if success_count == len(results) else "parse_failed"
            return _build_llm_batch_result(status, results, t_total)

        except Exception as exc:
            error_msg = str(exc).lower()
            status = "connection_failed"

            # 细分错误类型
            if "refused" in error_msg or "connection refused" in error_msg:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 连接被拒绝 - 端点不可达 ({QWEN_API_BASE})", flush=True)
            elif "timeout" in error_msg:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 连接超时 - 响应时间超过阈值", flush=True)
                status = "timeout"
            elif "unreachable" in error_msg or "network" in error_msg:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 网络不可达 - 网络连接问题", flush=True)
            else:
                print(f"[LLM_BATCH_{batch_idx}] 连接状态: 请求失败 - {exc}", flush=True)
            _verbose_log(f"[LLM_BATCH_{batch_idx}] 请求失败: {exc}")
            return _build_llm_batch_result(status, [None] * len(samples), time.time() - t_start, str(exc))

    return _build_llm_batch_result("connection_failed", [None] * len(samples), time.time() - t_start, "unknown llm failure")


# ---------------------------------------------------------------------------
# Multilingual models fallback classifier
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
        # ONNX 模型路径（硬编码，不从 config.json 读取模型地址）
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
        # 推理超参数（默认值，会在 load() 中从 config.json 覆盖）
        self.temperature = 1.0
        self.max_length = 512
        self._loaded = False

    def load(self) -> bool:
        if self._loaded:
            return True

        # 懒加载 ML 库（onnxruntime + transformers + numpy）
        # 纯 LLM 模式下永不调用此方法，库不会被加载
        if not _lazy_import_ml_libs():
            print(f"[MODEL] ML 库加载失败（onnxruntime 或 transformers 缺失）", flush=True)
            return False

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
                print(f"[MODEL] ONNX models not found at {self.onnx_path}", flush=True)
                return False

            # 读取 config.json（仅训练超参，不读模型地址）
            # 模型路径已硬编码为 cache_dir / "model_int8.onnx"
            config_file = self.cache_dir / "config.json"
            saved_config: Dict[str, Any] = {}
            if config_file.exists():
                try:
                    with open(config_file, encoding="utf-8") as f:
                        saved_config = json.load(f)
                    _verbose_log(f"[MODEL] Loaded config from {config_file}")
                except Exception as e:
                    _verbose_log(f"[MODEL] Failed to read config.json: {e}, using defaults")

            # 推理超参：环境变量 > config.json > 默认值
            self.temperature = float(
                os.environ.get("MODEL_TEMPERATURE")
                or saved_config.get("temperature")
                or 1.0
            )
            self.max_length = int(
                os.environ.get("MODEL_MAX_LENGTH")
                or saved_config.get("max_length")
                or 512
            )
            _verbose_log(f"[MODEL] temperature={self.temperature}, max_length={self.max_length}")

            _verbose_log(f"[MODEL] Loading ONNX models from {self.onnx_path}")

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
            _verbose_log(f"[MODEL] ONNX models loaded successfully")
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
                max_length=self.max_length,
                padding=True,
            )

            # ONNX 推理
            feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
            logits = self.session.run(["logits"], feeds)[0]

            # 单标签推理（完全对齐 predict(1).py build_result_df）
            # 温度校准 softmax：只缩放分数，不改 argmax
            #   T<1 让分布更尖锐，T>1 让分布更平
            probs = _softmax_np(logits[0] / self.temperature)
            pred_id = int(np.argmax(probs))

            # 排序取 top1 / top2（predict(1).py 风格：升序 sort，取 [-1] 和 [-2]）
            sorted_probs = np.sort(probs)
            top1_conf = float(sorted_probs[-1])
            top2_conf = float(sorted_probs[-2]) if len(sorted_probs) > 1 else 0.0
            margin = top1_conf - top2_conf  # margin 越小越有歧义
            confidence = top1_conf

            t_total = time.time() - t_start
            if t_total > 0.1:
                _verbose_log(f"[MODEL_INFER_{idx}] 文本长度: {text_len}, 总计: {t_total:.3f}s")

            if 0 <= pred_id < len(self.label_map):
                # 返回结果（字段对齐 predict(1).py）
                return {
                    "answer": self.label_map[pred_id],
                    "confidence": confidence,         # 校准后 top1
                    "margin": margin,                 # top1 - top2（主判断阈值）
                    "top1_conf": top1_conf,
                    "top2_conf": top2_conf,
                    "ambiguity_gap": margin,          # 兼容旧字段
                    "probs": {str(i+1): float(probs[i]) for i in range(len(probs))}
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


# Keep old class name for backward compatibility (updated to use multilingual models)
def _get_bert_classifier() -> MultilingualClassifier:
    return _get_multilingual_classifier()


def classify_by_model(text: str, idx: int = 0) -> Optional[Dict[str, Any]]:
    """Multilingual models classifier (supports 100+ languages).

    Args:
        text: 待预测文本
        idx: 样本索引（用于日志输出）

    Returns:
        {"answer": str, "confidence": float} 或 None
    """
    if IS_PURE_LLM_MODE:
        # 纯LLM模式：不加载小模型，不进行推理
        return None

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

    Pipeline mode (env: FRAUD_PIPELINE_MODE):
      - "full"     : 默认完整流水线（如上 1→2→3→4→5）
      - "llm_only" : 纯LLM模式，直接走第3步，LLM失败兜底"3"
    """
    question = str(sample.get("question") or "")
    sample_id = str(sample.get("sampleId", "001"))
    if not question.strip():
        return "3"

    # ═══════ 纯LLM模式：跳过小模型/关键词/规则，直接调LLM ═══════
    if IS_PURE_LLM_MODE:
        if FRAUD_ENABLE_LLM:
            llm_label = classify_by_llm(question, sample_id, None)
            if llm_label:
                return llm_label["answer"]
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
            margin = model_label.get("margin", 0.0)
            model_answer = model_label["answer"]
            # 获取该分类的 margin 阈值（参考 predict(1).py）
            margin_threshold = MODEL_MARGIN_THRESHOLDS.get(model_answer, 0.3)

            # margin 满足阈值且无明显歧义（或歧义复核未启用）时，进行关键词匹配
            # 与 predict_batch 行为对齐：margin + 关键词双重确认才直接返回，否则送 LLM
            if margin >= margin_threshold and (margin >= AMBIGUITY_GAP_THRESHOLD or not FRAUD_ENABLE_AMBIGUITY_REVIEW):
                keyword_matched = _match_category_keywords(question, int(model_answer))
                if keyword_matched:
                    return model_answer
            # margin 低 / 关键词不匹配 / 歧义，进入LLM复核流程
            reason = "low margin" if margin < margin_threshold else f"ambiguous (margin={margin:.4f})"
            _verbose_log(f"[MODEL] sampleId={sample_id} margin={margin:.4f} (conf={confidence:.4f}) threshold={margin_threshold:.2f}, need LLM review ({reason})")

    # ── Stage 3: LLM API (复核) ──
    if FRAUD_ENABLE_LLM:
        sample_id = str(sample.get("sampleId", "001"))
        llm_label = classify_by_llm(question, sample_id, model_label)
        if llm_label:
            return llm_label["answer"]
        # LLM失败，使用小模型结果（即使置信度<0.9）
        if model_label:
            _verbose_log(f"[LLM] sampleId={sample_id} LLM failed, use models result (confidence={model_label.get('confidence', 0.0):.2f})")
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
        # 空数据集也要保证有输出文件
        # ★ 修复：不再调 stop()，由 main.py 的 try/finally 统一收尾
        if result_path:
            result_writer = ResultWriter.get_instance()
            result_writer.start(result_path, attempt_id)
        return []

    # 提取所有样本数据
    # 兼容两种输入：
    #   1) [{"sample": {"sampleId": "...", "question": "..."}}, ...]
    #   2) [{"sampleId": "...", "question": "..."}, ...]
    # 原逻辑直接 item["sample"]，当评测方传入第二种格式时会 KeyError，
    # 导致后续结果文件无法生成或样本数变少。
    samples_data = []
    seen_sample_ids = set()
    for i, item in enumerate(batch):
        sample = item.get("sample", item) if isinstance(item, dict) else {}
        sample_id = str(sample.get("sampleId") or sample.get("id") or f"{i + 1:03d}")
        # 防御重复 sampleId：正式结果按 sampleId 去重，重复 ID 会造成结果数量变少。
        # 这里保留原 ID 的可读性，同时附加序号保证唯一。
        if sample_id in seen_sample_ids:
            sample_id = f"{sample_id}__dup{i + 1}"
        seen_sample_ids.add(sample_id)
        question = str(sample.get("question") or sample.get("text") or "")
        samples_data.append({
            "idx": i,
            "sample_id": sample_id,
            "question": question,
            "item": item,
            "sample": sample,
        })

    # 初始化结果写入器（线程安全队列）
    result_writer = ResultWriter.get_instance()
    if result_path:
        result_writer.start(result_path, attempt_id)
        all_completed_samples_map = {}  # 用于快速查找样本，避免重复
    else:
        # 如果没有result_path，使用旧的同步方式（向后兼容）
        all_completed_results = []

    # 重置本次批次的结果来源统计（避免累计上次数据）
    global _RESULT_SOURCE_STATS
    _RESULT_SOURCE_STATS = {k: 0 for k in _RESULT_SOURCE_STATS}

    def _add_completed_result(sample_result: Dict[str, Any], source: str = "unknown"):
        """添加已完成的结果（线程安全）

        Args:
            sample_result: 包含 sampleId 和 answer 的结果字典
            source: 结果来源（small_model/keyword/llm/rule/default），用于统计
        """
        # 统计各来源结果数
        _RESULT_SOURCE_STATS["total"] += 1
        _RESULT_SOURCE_STATS[source] = _RESULT_SOURCE_STATS.get(source, 0) + 1
        _verbose_log(f"[SOURCE] sampleId={sample_result['sampleId']} 来源={source} answer={sample_result['answer']}")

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

    def _add_fallback_result(data: Dict[str, Any], reason: str):
        """LLM 无可用结果时，按当前流水线模式选择兜底结果。"""
        _LLM_STATS["fail_count"] += 1
        sample_id = data["sample_id"]
        question = data["question"]
        model_result = data["model_result"]

        if IS_PURE_LLM_MODE:
            _add_completed_result({"sampleId": sample_id, "answer": "3"}, source="default")
            _verbose_log(f"[LLM] sampleId={sample_id} 纯LLM模式 {reason} → 兜底3")
        elif model_result:
            keyword_best = _match_best_category_by_keywords(question)
            if keyword_best:
                _add_completed_result({"sampleId": sample_id, "answer": keyword_best}, source="keyword")
                _verbose_log(f"[LLM] sampleId={sample_id} {reason}, keyword best match category={keyword_best}")
            else:
                _add_completed_result({"sampleId": sample_id, "answer": model_result["answer"]}, source="small_model")
                _verbose_log(f"[LLM] sampleId={sample_id} {reason}, keyword no match, use model result (confidence={model_result.get('confidence', 0.0):.2f})")
        else:
            _add_completed_result({"sampleId": sample_id, "answer": "3"}, source="default")

    # ========================================
    # 阶段1: 并发使用小模型推理所有样本
    # ========================================
    model_results = [None] * len(samples_data)
    llm_review_samples = []  # 需要LLM复核的样本

    # 纯LLM模式：跳过小模型，所有样本直接送LLM
    if IS_PURE_LLM_MODE:
        _verbose_log(f"[BATCH] 阶段1(纯LLM模式): 跳过小模型，全部 {len(samples_data)} 条样本直接进LLM队列")
        for data in samples_data:
            llm_review_samples.append({
                "idx": data["idx"],
                "sample_id": data["sample_id"],
                "question": data["question"],
                "model_result": None,
            })
        t_model_total_start = time.time()
        t_model_total_end = time.time()
    else:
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
                        _add_completed_result({"sampleId": sample_id, "answer": "3"}, source="default")
                        continue

                    # 规则快速路径
                    if FRAUD_ENABLE_RULE_FAST_PATH:
                        rule_label = classify_by_rules(question)
                        if rule_label:
                            kw_count = sum(1 for _, kws in RULE_PATTERNS
                                           for kw in kws if kw in question or kw.lower() in question.lower())
                            if kw_count >= 1:
                                _add_completed_result({"sampleId": sample_id, "answer": rule_label}, source="rule")
                                continue

                    # 小模型结果检查
                    if result:
                        confidence = result.get("confidence", 0.0)
                        margin = result.get("margin", 0.0)  # top1 - top2，主判断阈值
                        model_answer = result["answer"]

                        # 获取该分类的 margin 阈值（参考 predict(1).py）
                        margin_threshold = MODEL_MARGIN_THRESHOLDS.get(model_answer, 0.3)

                        # 检查 margin 是否满足该分类的阈值
                        if margin >= margin_threshold:
                            # margin 满足阈值，进行关键词匹配
                            keyword_matched = False
                            if FRAUD_ENABLE_KEYWORD_MATCH and model_answer:
                                keyword_matched = _match_category_keywords(question, int(model_answer))
                                if keyword_matched:
                                    _verbose_log(f"[KEYWORD] sampleId={sample_id} 分类={model_answer} 关键词匹配成功，直接输出")

                            # 判断逻辑：margin 满足 + 关键词匹配 -> 直接输出
                            if keyword_matched:
                                _add_completed_result({"sampleId": sample_id, "answer": model_answer}, source="small_model")
                                _update_keyword_stats(True, True, True)  # 更新统计：小模型+关键词+直接输出
                                _verbose_log(f"[MODEL] sampleId={sample_id} margin={margin:.4f} >= {margin_threshold:.2f} (conf={confidence:.4f}) + keyword_match=True, use models result")
                            else:
                                # margin 满足但关键词不匹配，交给大模型
                                llm_review_samples.append({
                                    "idx": idx,
                                    "sample_id": sample_id,
                                    "question": question,
                                    "model_result": result
                                })
                                _update_keyword_stats(True, False, False)  # 更新统计：小模型+关键词不匹配+需要LLM
                                _verbose_log(f"[MODEL] sampleId={sample_id} margin={margin:.4f} >= {margin_threshold:.2f} (conf={confidence:.4f}) + keyword_match=False, need LLM review")
                        else:
                            # margin 不满足阈值，直接交给大模型（跳过关键词匹配）
                            llm_review_samples.append({
                                "idx": idx,
                                "sample_id": sample_id,
                                "question": question,
                                "model_result": result
                            })
                            _update_keyword_stats(True, False, False)  # 更新统计：小模型+margin不足+需要LLM
                            _verbose_log(f"[MODEL] sampleId={sample_id} margin={margin:.4f} < {margin_threshold:.2f} (conf={confidence:.4f}), need LLM review")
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
        _log_step("BATCH_STAGE1_MODEL_INFER", t_model_total_end - t_model_total_start,
                  total=len(samples_data), need_llm=len(llm_review_samples), concurrency=MODEL_CONCURRENCY)

    # ========================================
    # 阶段2: 并发使用LLM复核低置信度样本
    # ========================================
    llm_results_map = {}  # sample_id -> llm_result

    if llm_review_samples and FRAUD_ENABLE_LLM:
        _verbose_log(
            f"[BATCH] 阶段2: LLM复核 "
            f"(初始并发: {LLM_CONCURRENCY_INITIAL}, 最大并发: {LLM_CONCURRENCY_MAX}, "
            f"batch_size: {LLM_BATCH_SIZE}, 样本数: {len(llm_review_samples)})"
        )

        t_llm_total_start = time.time()

        # 将复核样本分成批次。后续如果大 batch 解析不完整，会动态减半并重切待处理队列。
        current_llm_batch_size = LLM_BATCH_SIZE
        llm_batches = deque()
        for i in range(0, len(llm_review_samples), current_llm_batch_size):
            llm_batches.append(llm_review_samples[i:i + current_llm_batch_size])

        def _call_llm_for_batch(batch_data: List[Dict[str, Any]], batch_idx: int):
            """调用LLM处理一批复核样本"""
            samples = [(s["sample_id"], s["question"], s["model_result"]) for s in batch_data]
            llm_batch_response = classify_by_llm_batch(samples, batch_idx)
            llm_batch_results = llm_batch_response.get("results", [])

            # 将结果映射回原样本
            mapped_results = []
            for i, data in enumerate(batch_data):
                result = llm_batch_results[i] if i < len(llm_batch_results) else None
                mapped_results.append((data, result))

            llm_batch_response["mapped_results"] = mapped_results
            llm_batch_response["batch_idx"] = batch_idx
            llm_batch_response["batch_size"] = len(batch_data)
            return llm_batch_response

        def _requeue_split_or_fallback(batch_data: List[Dict[str, Any]], reason: str):
            """解析失败/超时时拆半重试；拆不了的样本进入兜底。"""
            split_batches = split_llm_batch(batch_data)
            if split_batches:
                sizes = " + ".join(str(len(b)) for b in split_batches)
                _verbose_log(f"[LLM_BATCH] {reason}, split {len(batch_data)} -> {sizes}")
                for split_batch in reversed(split_batches):
                    llm_batches.appendleft(split_batch)
            else:
                _verbose_log(f"[LLM_BATCH] {reason}, batch_size={len(batch_data)} 已到最小，进入兜底")
                for data in batch_data:
                    _add_fallback_result(data, reason)

        def _reduce_future_batch_size(reason: str, failed_batch_size: int):
            """大 batch 解析不完整时，后续未提交的 batch 统一减半重切。"""
            nonlocal current_llm_batch_size, llm_batches

            if current_llm_batch_size <= LLM_BATCH_SIZE_MIN:
                return
            if failed_batch_size > current_llm_batch_size:
                _verbose_log(
                    f"[LLM_BATCH] {reason}, batch_size={failed_batch_size} 的降档已处理，"
                    f"当前后续 batch_size={current_llm_batch_size}"
                )
                return

            old_size = current_llm_batch_size
            current_llm_batch_size = max(LLM_BATCH_SIZE_MIN, current_llm_batch_size // 2)
            if current_llm_batch_size == old_size:
                return

            pending_samples = []
            while llm_batches:
                pending_samples.extend(llm_batches.popleft())

            for i in range(0, len(pending_samples), current_llm_batch_size):
                llm_batches.append(pending_samples[i:i + current_llm_batch_size])

            _verbose_log(
                f"[LLM_BATCH] {reason}, 后续 batch_size 降低 "
                f"{old_size} -> {current_llm_batch_size}, 待处理样本={len(pending_samples)}"
            )

        # 线程池容量使用最大并发，实际提交窗口由 LLMAdaptiveState 动态控制。
        adaptive_state = LLMAdaptiveState()
        next_batch_idx = 0
        completed_batches = 0

        with ThreadPoolExecutor(max_workers=LLM_CONCURRENCY_MAX) as llm_executor:
            running: Dict[Any, List[Dict[str, Any]]] = {}

            while llm_batches or running:
                while llm_batches and len(running) < adaptive_state.current:
                    batch_data = llm_batches.popleft()
                    batch_idx = next_batch_idx
                    next_batch_idx += 1
                    _verbose_log(
                        f"[LLM_BATCH_{batch_idx}] 提交处理 "
                        f"(batch_size={len(batch_data)}, 当前并发={adaptive_state.current}, 运行中={len(running) + 1})"
                    )
                    future = llm_executor.submit(_call_llm_for_batch, batch_data, batch_idx)
                    running[future] = batch_data

                if not running:
                    continue

                done_futures, _ = wait(running.keys(), return_when=FIRST_COMPLETED)

                for future in done_futures:
                    batch_data = running.pop(future)
                    completed_batches += 1

                    try:
                        batch_response = future.result()
                    except Exception as exc:
                        print(f"[LLM_BATCH] 处理失败: {exc}", flush=True)
                        adaptive_state.on_failure(is_transport_failure=True)
                        for data in batch_data:
                            _add_fallback_result(data, "batch exception")
                        continue

                    status = batch_response.get("status", "connection_failed")
                    mapped_results = batch_response.get("mapped_results", [])
                    elapsed = batch_response.get("elapsed", 0.0)
                    is_transport_failure = status in ("timeout", "connection_failed")

                    if status == "success":
                        adaptive_state.on_success(elapsed)
                    else:
                        adaptive_state.on_failure(is_transport_failure=is_transport_failure)

                    _LLM_STATS["batch_count"] += 1
                    _LLM_STATS["concurrency_sum"] += adaptive_state.current
                    _LLM_STATS["batch_sizes"].append(batch_response.get("batch_size", len(batch_data)))

                    failed_items = []
                    for data, llm_result in mapped_results:
                        sample_id = data["sample_id"]
                        llm_results_map[sample_id] = llm_result

                        if llm_result:
                            answer = llm_result["answer"]
                            confidence = llm_result.get("confidence", 0.0)
                            _add_completed_result({"sampleId": sample_id, "answer": answer}, source="llm")
                            _LLM_STATS["success_count"] += 1
                            _verbose_log(f"[LLM] sampleId={sample_id} answer={answer} confidence={confidence:.2f}")
                        else:
                            failed_items.append(data)

                    _verbose_log(
                        f"[LLM_BATCH_{batch_response.get('batch_idx')}] 完成 "
                        f"status={status}, elapsed={elapsed:.2f}s, "
                        f"success={len(mapped_results) - len(failed_items)}, failed={len(failed_items)}, "
                        f"current_concurrency={adaptive_state.current}"
                    )

                    if not failed_items:
                        continue

                    if status == "parse_failed":
                        # JSON 解析失败/漏样本通常和 batch 内容量有关：当前失败项处理掉，后续 batch 降一档。
                        _reduce_future_batch_size("parse_failed", len(batch_data))
                        _requeue_split_or_fallback(failed_items, "parse_failed")
                    elif status == "timeout":
                        # 超时既说明 batch 可能过大，也说明服务压力可能偏高。
                        _reduce_future_batch_size("timeout", len(batch_data))
                        _requeue_split_or_fallback(failed_items, "timeout")
                    else:
                        # 连接失败一般不是 batch 大小导致，保持简单：直接走兜底。
                        for data in failed_items:
                            _add_fallback_result(data, status)

        t_llm_total_end = time.time()
        _verbose_log(
            f"[BATCH] 阶段2完成 - LLM复核耗时: {t_llm_total_end - t_llm_total_start:.2f}s, "
            f"完成批次数: {completed_batches}, 最终并发: {adaptive_state.current}"
        )
        _log_step("BATCH_STAGE2_LLM_REVIEW", t_llm_total_end - t_llm_total_start,
                  reviewed=len(llm_review_samples),
                  success=sum(1 for r in llm_results_map.values() if r is not None),
                  concurrency=adaptive_state.current,
                  batch_size=LLM_BATCH_SIZE,
                  completed_batches=completed_batches)

    # ========================================
    # 阶段3: 处理未启用LLM时的结果
    # ========================================
    if not FRAUD_ENABLE_LLM and llm_review_samples:
        for data in llm_review_samples:
            sample_id = data["sample_id"]
            question = data["question"]
            model_result = data["model_result"]

            if IS_PURE_LLM_MODE:
                # 纯LLM模式：LLM未启用时直接兜底"3"
                _add_completed_result({"sampleId": sample_id, "answer": "3"}, source="default")
            elif model_result:
                # 尝试使用小模型结果
                _add_completed_result({"sampleId": sample_id, "answer": model_result["answer"]}, source="small_model")
            else:
                # 小模型也无结果，最低兜底：默认分类3
                _add_completed_result({"sampleId": sample_id, "answer": "3"}, source="default")

    # 最终确认写入（已通过线程安全队列实时写入）
    # ★ 修复：调用 stop() 让写入线程把所有结果刷盘（幂等，main.py finally 再调一次是 no-op）
    if result_path:
        _verbose_log(f"[BATCH] 等待写入线程完成所有写入操作...")
        result_writer.stop()

        # 最终验证：读取 results 数组长度
        try:
            result_file = Path(result_path)
            if result_file.exists():
                with result_file.open("r", encoding="utf-8") as f:
                    final_data = json.load(f)
                final_count = len(final_data.get("results", []))
                expected_count = len(samples_data)
                if final_count < expected_count:
                    print(f"[BATCH] ⚠️ 警告：文件只有 {final_count}/{expected_count} 条结果", flush=True)
                else:
                    print(f"[BATCH] ✅ 验证通过：文件包含 {final_count} 条结果", flush=True)
        except Exception as e:
            print(f"[BATCH] 验证结果文件失败: {e}", flush=True)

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
            "source": "llm" if llm_result else ("models" if model_result else "default")
        })

    global _COMPARISON_DATA
    _COMPARISON_DATA = comparison_data

    # 输出统计 - 基于 _RESULT_SOURCE_STATS 全局统计（更准确，包含关键词匹配/规则路径）
    total = _RESULT_SOURCE_STATS["total"]
    sm = _RESULT_SOURCE_STATS.get("small_model", 0)
    kw = _RESULT_SOURCE_STATS.get("keyword", 0)
    llm = _RESULT_SOURCE_STATS.get("llm", 0)
    rl = _RESULT_SOURCE_STATS.get("rule", 0)
    df = _RESULT_SOURCE_STATS.get("default", 0)

    # 计算占比
    def _pct(n):
        return f"{n/total*100:.1f}%" if total > 0 else "0.0%"

    print("=" * 60, flush=True)
    print(f"[STATS] 结果来源统计 (总计: {total})", flush=True)
    print(f"[STATS]   小模型采纳: {sm:>4} ({_pct(sm)})", flush=True)
    print(f"[STATS]   关键词匹配: {kw:>4} ({_pct(kw)})", flush=True)
    print(f"[STATS]   大模型采纳: {llm:>4} ({_pct(llm)})", flush=True)
    print(f"[STATS]   规则兜底:   {rl:>4} ({_pct(rl)})", flush=True)
    print(f"[STATS]   默认值\"3\": {df:>4} ({_pct(df)})", flush=True)
    print("=" * 60, flush=True)

    # 兼容旧版统计日志
    _verbose_log(f"[BATCH] 结果统计: 小模型={sm}, 关键词={kw}, LLM={llm}, 规则={rl}, 默认={df}")

    return results


# 全局比对数据存储
_COMPARISON_DATA = []


def get_comparison_data() -> List[Dict[str, Any]]:
    """获取比对数据，用于结果分析"""
    global _COMPARISON_DATA
    return _COMPARISON_DATA


# ---------------------------------------------------------------------------
# 模块加载自检：确保所有被引用的常量都已定义（防止漏定义导致运行时报错）
# ---------------------------------------------------------------------------
_REQUIRED_GLOBALS = [
    # 关键词匹配
    "KEYWORDS_DIR", "FRAUD_ENABLE_KEYWORD_MATCH", "KEYWORD_MATCH_LENGTH_THRESHOLD",
    # LLM 配置
    "QWEN_API_BASE", "QWEN_API_KEY", "QWEN_MODEL",
    "FRAUD_ENABLE_LLM", "LLM_TIMEOUT", "LLM_CONCURRENCY",
    # 流水线模式
    "FRAUD_PIPELINE_MODE", "IS_PURE_LLM_MODE",
    # 小模型 / 规则
    "FRAUD_ENABLE_MODEL", "FRAUD_ENABLE_RULES", "FRAUD_ENABLE_RULE_FAST_PATH",
    "FRAUD_ENABLE_AMBIGUITY_REVIEW", "MODEL_CONCURRENCY", "MODEL_MARGIN_THRESHOLDS",
    # 日志
    "ENABLE_LOG",
]


def _self_check() -> None:
    """模块加载时检查所有必需的常量是否已定义"""
    missing = [name for name in _REQUIRED_GLOBALS if name not in globals()]
    if missing:
        raise RuntimeError(
            f"[predictor.py] 模块自检失败：以下常量未定义: {missing}\n"
            f"通常是某次编辑误删了定义行，请检查 predictor.py 顶部 imports 附近。"
        )


_self_check()
