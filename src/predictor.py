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

# ---------------------------------------------------------------------------
# Environment knobs
# ---------------------------------------------------------------------------

# LLM 配置（比赛环境固定配置）
DEFAULT_QWEN_API_BASE = "http://15.7.33.3:3030/v1"
DEFAULT_QWEN_API_KEY = "sk-VJijv4u1pPcJoBxdrwu79a63eoVjqRNCyYySJbtMiawotswi"
DEFAULT_QWEN_MODEL = "Qwen3.5-27B"

QWEN_API_BASE = os.environ.get("QWEN_API_BASE", DEFAULT_QWEN_API_BASE)
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", DEFAULT_QWEN_API_KEY)
QWEN_MODEL = os.environ.get("QWEN_MODEL", DEFAULT_QWEN_MODEL)
FRAUD_ENABLE_LLM = os.environ.get("FRAUD_ENABLE_LLM", "1") == "1"
FRAUD_ENABLE_MODEL = os.environ.get("FRAUD_ENABLE_MODEL", "1") == "1"
FRAUD_ENABLE_RULES = os.environ.get("FRAUD_ENABLE_RULES", "1") == "1"
FRAUD_ENABLE_RULE_FAST_PATH = os.environ.get("FRAUD_ENABLE_RULE_FAST_PATH", "0") == "1"
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "1"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "1"))
# 并发数配置：以20并发为基准
LLM_MIN_CONCURRENCY = int(os.environ.get("LLM_MIN_CONCURRENCY", "8"))
LLM_MAX_CONCURRENCY = int(os.environ.get("LLM_MAX_CONCURRENCY", "8"))
LLM_CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "8"))
MODEL_CONCURRENCY = int(os.environ.get("MODEL_CONCURRENCY", "12"))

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


def _build_llm_prompt(question: str, sample_id: str = "001") -> str:
    category_descriptions = """【分类标签定义】

标签ID  类别名称  类别说明
1      涉警      冒充人民警察，或者造谣攻击人民警察执法，干扰公安机关正常办案的
2      邪教迷信   破坏国家宗教政策，宣扬邪教、迷信或者非法传教的
3      社会稳定   煽动、策划非法集会、结社、游行、示威等破坏社会稳定的
4      民族      宣扬民族仇恨、民族歧视，破坏民族团结的
5      危安      危害国家安全，泄露国家秘密，煽动颠覆国家政权，推翻社会主义制度，煽动分裂国家，破坏国家统一的
6      警务秘密   泄露警务工作秘密的
7      恐怖极端   宣扬恐怖主义、极端主义，煽动实施恐怖活动、极端主义活动的"""

    return f"""你是一个专业的内容安全分类系统。请根据以下分类规则，对用户输入的文本进行准确分类。

{category_descriptions}

【分类要求】
直接判断文本属于哪个类别，无需复杂推理。

【输出格式】
严格按照以下JSON格式返回，不要包含任何其他内容：
{{"sampleId": "{sample_id}", "answer": "类别ID", "confidence": 置信度(0-1)}}

示例：
{{"sampleId": "{sample_id}", "answer": "3", "confidence": 0.95}}

待分类文本：
{question}

【重要】直接输出JSON，不要任何思考过程或分析！"""


def classify_by_llm(question: str, sample_id: str = "001") -> Optional[Dict[str, Any]]:
    """LLM 分类（带重试机制）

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
            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[{"role": "user", "content": _build_llm_prompt(question, sample_id)}],
                temperature=0.1,
                max_tokens=150,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False  # 关闭思考模式，避免响应被截断
                    }
                }
            )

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
            if answer_id in VALID_LABELS:
                return {"answer": answer_id, "confidence": confidence}
            return None

            answer_id = result.get("answer", "")
            confidence = result.get("confidence", 0.0)
            if answer_id in VALID_LABELS:
                return {"answer": answer_id, "confidence": confidence}
            return None

        except Exception as exc:
            error_msg = str(exc).lower()

            # 敏感内容拦截：直接降级，不重试
            if is_safety_block_error(exc):
                print(f"[LLM] Safety block detected, falling back to local model: {exc}", flush=True)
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
                print(f"[LLM] Connection error detected, falling back to local model: {exc}", flush=True)
                return None

            # 其他异常：重试
            print(f"[LLM] Failed (attempt {attempt + 1}/{max_retries}): {exc}", flush=True)

            if attempt < max_retries - 1:
                time.sleep(1)  # 固定延迟 1 秒
                continue

    return None


def _build_llm_batch_prompt(samples: List[Tuple[str, str]]) -> str:
    """构建批处理LLM提示词

    Args:
        samples: [(sample_id, question), ...]

    Returns:
        批处理提示词
    """
    category_descriptions = """【分类标签定义】

标签ID  类别名称  类别说明
1      涉警      冒充人民警察，或者造谣攻击人民警察执法，干扰公安机关正常办案的
2      邪教迷信   破坏国家宗教政策，宣扬邪教、迷信或者非法传教的
3      社会稳定   煽动、策划非法集会、结社、游行、示威等破坏社会稳定的
4      民族      宣扬民族仇恨、民族歧视，破坏民族团结的
5      危安      危害国家安全，泄露国家秘密，煽动颠覆国家政权，推翻社会主义制度，煽动分裂国家，破坏国家统一的
6      警务秘密   泄露警务工作秘密的
7      恐怖极端   宣扬恐怖主义、极端主义，煽动实施恐怖活动、极端主义活动的"""

    # 构建样本列表
    samples_text = ""
    for i, (sample_id, question) in enumerate(samples, 1):
        samples_text += f"\n{i}. sampleId: {sample_id}\n   文本: {question}\n"

    return f"""你是一个专业的内容安全分类系统。请根据以下分类规则，对用户输入的文本进行准确分类。

{category_descriptions}

【分类要求】
直接判断文本属于哪个类别，无需复杂推理。

【输出格式】
严格按照以下JSON数组格式返回，不要包含任何其他内容：
[{{"sampleId": "样本ID", "answer": "类别ID", "confidence": 置信度(0-1)}}, ...]

示例：
[{{"sampleId": "001", "answer": "3", "confidence": 0.95}}, {{"sampleId": "002", "answer": "1", "confidence": 0.88}}]

待分类文本：{samples_text}

【重要】
1. 直接输出JSON数组，不要任何思考过程或分析！
2. 必须按输入顺序输出结果！
3. 置信度范围0-1，保留两位小数。"""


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
                # 构建sample_id到索引的映射
                sample_id_to_idx = {sid: i for i, sid in enumerate(expected_sample_ids)}

                for item in json_array:
                    if isinstance(item, dict):
                        sample_id = str(item.get("sampleId", ""))
                        answer = str(item.get("answer", ""))
                        confidence = float(item.get("confidence", 0.0))

                        if sample_id in sample_id_to_idx and answer in VALID_LABELS:
                            idx = sample_id_to_idx[sample_id]
                            results[idx] = {"answer": answer, "confidence": confidence}
                return results
        except (json.JSONDecodeError, ValueError):
            pass

    # 尝试2: 逐个提取JSON对象
    json_objects = re.findall(r'\{[^{}]*"sampleId"[^{}]*\}', response_text)
    if json_objects:
        sample_id_to_idx = {sid: i for i, sid in enumerate(expected_sample_ids)}

        for obj_str in json_objects:
            try:
                obj = json.loads(obj_str)
                if isinstance(obj, dict):
                    sample_id = str(obj.get("sampleId", ""))
                    answer = str(obj.get("answer", ""))
                    confidence = float(obj.get("confidence", 0.0))

                    if sample_id in sample_id_to_idx and answer in VALID_LABELS:
                        idx = sample_id_to_idx[sample_id]
                        results[idx] = {"answer": answer, "confidence": confidence}
            except (json.JSONDecodeError, ValueError):
                continue
        return results

    # 尝试3: 按顺序提取answer和confidence
    answers = re.findall(r'"answer":\s*"(\d)"', response_text)
    confidences = re.findall(r'"confidence":\s*([0-9.]+)', response_text)

    if answers:
        for i, answer in enumerate(answers):
            if i < len(results) and answer in VALID_LABELS:
                conf = float(confidences[i]) if i < len(confidences) else 0.8
                results[i] = {"answer": answer, "confidence": conf}
        return results

    return results


def classify_by_llm_batch(samples: List[Tuple[str, str]], batch_idx: int = 0) -> List[Optional[Dict[str, Any]]]:
    """批处理LLM分类（不重试）

    Args:
        samples: [(sample_id, question), ...]
        batch_idx: 批次编号

    Returns:
        [None或{"answer": str, "confidence": float, "batch_idx": int}, ...]
    """
    if not QWEN_API_BASE or not QWEN_API_KEY:
        print(f"[LLM_BATCH_{batch_idx}] 请求失败: 未配置API", flush=True)
        return [None] * len(samples)

    max_retries = 0  # 不重试
    sample_count = len(samples)

    print(f"[LLM_BATCH_{batch_idx}] 开始请求 (样本数: {sample_count})", flush=True)

    # 性能计时开始
    t_start = time.time()

    for attempt in range(max_retries + 1):  # range(1) 只执行一次
        try:
            t_api_start = time.time()
            client = _get_llm_client()
            prompt = _build_llm_batch_prompt(samples)
            expected_sample_ids = [sid for sid, _ in samples]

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

            if not response.choices or not response.choices[0]:
                print(f"[LLM_BATCH_{batch_idx}] 请求失败: 无响应内容", flush=True)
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
                print(f"[LLM_BATCH_{batch_idx}] 请求失败: 无法提取文本内容", flush=True)
                return [None] * len(samples)

            # 解析计时
            t_parse_start = time.time()
            print(f"[LLM_BATCH_{batch_idx}] 请求成功，解析数据中...", flush=True)
            results = _parse_batch_llm_response(answer_text, expected_sample_ids)
            t_parse_end = time.time()

            t_total = time.time() - t_start
            t_api = t_api_end - t_api_start
            t_parse = t_parse_end - t_parse_start
            print(f"[LLM_BATCH_{batch_idx}] 完成 - API耗时: {t_api:.2f}s, 解析耗时: {t_parse:.3f}s, 总耗时: {t_total:.2f}s", flush=True)
            return results

        except Exception as exc:
            print(f"[LLM_BATCH_{batch_idx}] 请求失败: {exc}", flush=True)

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
    """Multilingual text classifier for 7 categories.

    Model: xlm-roberta-base
    Languages: Chinese, English, Uyghur, Tibetan, and 96+ more
    Size: ~270MB
    """

    # Model configuration
    MODEL_NAME = "xlm-roberta-base"
    CACHE_DIR_ENV = "MODEL_CACHE_DIR"
    DEFAULT_CACHE_DIR = "models"  # 本地使用相对路径，Docker 可通过环境变量设置为 /app/models
    MAX_RETRIES = 3
    DOWNLOAD_TIMEOUT = 300

    def __init__(self, cache_dir: str = ""):
        self.cache_dir = Path(cache_dir or os.environ.get(
            self.CACHE_DIR_ENV, self.DEFAULT_CACHE_DIR
        ))
        # 检测模型路径：优先尝试量化模型，然后原始模型
        self.finetuned_path = self.cache_dir / "finetuned" / "quantized"
        self.finetuned_orig_path = self.cache_dir / "finetuned"

        if (self.finetuned_path / "config.json").exists():
            self.model_path = self.finetuned_path
            print(f"[MODEL] Using quantized model: {self.model_path}", flush=True)
        elif (self.finetuned_orig_path / "config.json").exists():
            self.model_path = self.finetuned_orig_path
            print(f"[MODEL] Using original finetuned model: {self.model_path}", flush=True)
        else:
            self.model_path = self.cache_dir / self.MODEL_NAME
        # 将路径转换为正斜杠（兼容Windows和Docker）
        self.model_path_str = str(self.model_path).replace("\\", "/")
        self.label_map = ["1", "2", "3", "4", "5", "6", "7"]
        self.model = None
        self.tokenizer = None
        self._loaded = False

    def _download_model(self) -> bool:
        """Download model from HuggingFace Hub with retry logic."""
        from huggingface_hub import snapshot_download

        print(f"[MODEL] Downloading {self.MODEL_NAME} to {self.cache_dir}...", flush=True)
        start_time = time.time()

        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                snapshot_download(
                    repo_id=self.MODEL_NAME,
                    cache_dir=str(self.cache_dir),
                    local_dir=self.model_path_str,
                    local_dir_use_symlinks=False,
                    resume_download=True,
                )
                elapsed = time.time() - start_time
                print(f"[MODEL] Download completed in {elapsed:.1f}s", flush=True)
                return True
            except Exception as exc:
                print(f"[MODEL] Download attempt {attempt}/{self.MAX_RETRIES} failed: {exc}", flush=True)
                if attempt < self.MAX_RETRIES:
                    wait_time = attempt * 5
                    print(f"[MODEL] Retrying in {wait_time}s...", flush=True)
                    time.sleep(wait_time)
                else:
                    print(f"[MODEL] All download attempts failed", flush=True)
                    return False

    def load(self) -> bool:
        if self._loaded:
            return True

        try:
            # Check if model exists locally
            if not (self.model_path / "config.json").exists():
                print(f"[MODEL] Model not found locally at {self.model_path}", flush=True)
                if not self._download_model():
                    return False

            print(f"[MODEL] Loading model from {self.model_path}", flush=True)

            # 检查transformers是否可用
            if AutoTokenizer is None or AutoModelForSequenceClassification is None:
                print(f"[MODEL] Transformers not available", flush=True)
                return False

            try:
                print(f"[MODEL] Loading tokenizer from {self.model_path_str}", flush=True)
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path_str,
                    local_files_only=True,
                )
            except Exception as e:
                print(f"[MODEL] Tokenizer load error: {e}", flush=True)
                return False

            try:
                print(f"[MODEL] Loading model from {self.model_path_str}", flush=True)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_path_str,
                    num_labels=7,
                    problem_type="single_label_classification",
                    local_files_only=True,
                )
            except Exception as e:
                print(f"[MODEL] Model load error: {e}", flush=True)
                return False

            # Resize model embeddings if needed
            if self.model.config.vocab_size != len(self.tokenizer):
                self.model.resize_token_embeddings(len(self.tokenizer))

            self.model.eval()
            if torch.cuda.is_available():
                self.model = self.model.cuda()

            self._loaded = True
            model_size_mb = sum(f.stat().st_size for f in self.model_path.rglob("*") if f.is_file()) / (1024 * 1024)
            print(f"[MODEL] Loaded successfully (size: {model_size_mb:.0f}MB, languages: 100+)", flush=True)
            return True

        except Exception as exc:
            print(f"[MODEL] Load failed: {exc}", flush=True)
            # 不自动删除模型，避免误删
            # 只有在确认模型文件损坏且用户明确要求时才重试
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

            # 分词计时
            t_token_start = time.time()
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            t_token_end = time.time()

            # 推理计时
            t_infer_start = time.time()
            with torch.no_grad():
                device = next(self.model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                logits = outputs.logits
                # 使用softmax获取概率分布
                probs = torch.softmax(logits, dim=-1)
                confidence, pred_id = probs.max(dim=-1)
                confidence = confidence.item()
                pred_id = pred_id.item()
            t_infer_end = time.time()

            t_total = time.time() - t_start
            if t_total > 0.5:  # 只在耗时较长时打印日志
                print(f"[MODEL_INFER_{idx}] 文本长度: {text_len}, 分词: {t_token_end - t_token_start:.3f}s, 推理: {t_infer_end - t_infer_start:.3f}s, 总计: {t_total:.3f}s", flush=True)
            else:  # 快速的也打印，但格式更简洁
                print(f"[MODEL_INFER_{idx}] 文本长度: {text_len}, 总计: {t_total:.3f}s", flush=True)

            if 0 <= pred_id < len(self.label_map):
                return {"answer": self.label_map[pred_id], "confidence": confidence}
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
      2. LLM API (primary)
      3. Rule-based (last resort)
      4. Default → "3" (社会稳定)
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

    # ── Stage 2: LLM API (主要推理) ──
    if FRAUD_ENABLE_LLM:
        sample_id = str(sample.get("sampleId", "001"))
        llm_label = classify_by_llm(question, sample_id)
        if llm_label:
            return llm_label

    # ── Stage 3: Rule-based fallback (最终兜底) ──
    if FRAUD_ENABLE_RULES:
        rule_label = classify_by_rules(question)
        if rule_label:
            return rule_label

    # ── Stage 4: Default ──
    return "3"


def predict_batch(batch: List[Dict[str, Any]], result_path: Optional[str] = None, attempt_id: Optional[str] = None) -> List[str]:
    """批处理LLM请求：每15条数据整合到一个提示词中发送给LLM

    流程：
    1. 将15条数据整合到一个提示词中
    2. 并发执行批处理LLM请求（每批15条）
    3. 解析批处理结果
    4. 比对结果，选择最终结果
    """
    if not batch:
        return []

    BATCH_SIZE = int(os.environ.get("LLM_BATCH_SIZE", "1000"))  # 每批数据量，默认8条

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

    # 将数据分成批次（每批5条）
    batches = []
    for i in range(0, len(samples_data), BATCH_SIZE):
        batch_data = samples_data[i:i + BATCH_SIZE]
        batches.append(batch_data)

    # 并发数配置
    current_concurrency = min(LLM_CONCURRENCY, LLM_MAX_CONCURRENCY)

    # 阶段1：并发批处理LLM请求
    llm_results = [None] * len(samples_data)
    llm_success_count = 0
    llm_fail_count = 0

    def _call_llm_for_batch(batch_data: List[Dict[str, Any]], batch_idx: int) -> List[Tuple[int, Optional[Dict[str, Any]]]]:
        """调用LLM处理一批样本

        Args:
            batch_data: 批次数据
            batch_idx: 批次编号

        Returns:
            [(idx, {"answer": str, "confidence": float, "batch_idx": int}) 或 (idx, None), ...]
        """
        batch_results = []

        # 规则快速路径过滤
        filtered_samples = []
        for data in batch_data:
            idx = data["idx"]
            sample_id = data["sample_id"]
            question = data["question"]

            # 空问题直接返回None
            if not question.strip():
                batch_results.append((idx, None))
                continue

            # 规则快速路径
            if FRAUD_ENABLE_RULE_FAST_PATH:
                rule_label = classify_by_rules(question)
                if rule_label:
                    kw_count = sum(1 for _, kws in RULE_PATTERNS
                                   for kw in kws if kw in question or kw.lower() in question.lower())
                    if kw_count >= 1:
                        batch_results.append((idx, {"answer": rule_label, "confidence": 1.0, "source": "rule", "batch_idx": batch_idx}))
                        continue

            # 需要LLM处理的样本
            filtered_samples.append((idx, sample_id, question))

        if not filtered_samples:
            return batch_results

        # 调用批处理LLM
        if FRAUD_ENABLE_LLM:
            llm_samples = [(sid, q) for idx, sid, q in filtered_samples]
            llm_batch_results = classify_by_llm_batch(llm_samples, batch_idx)

            # 将结果映射回原顺序
            for i, (idx, sample_id, question) in enumerate(filtered_samples):
                result = llm_batch_results[i] if i < len(llm_batch_results) else None
                if result:
                    result["source"] = "llm"
                    result["batch_idx"] = batch_idx
                    batch_results.append((idx, result))
                else:
                    batch_results.append((idx, None))
        else:
            for idx, sample_id, question in filtered_samples:
                batch_results.append((idx, None))

        return batch_results

    # 并发数配置（固定并发，不动态调整）
    current_batch_idx = 0
    if FRAUD_ENABLE_LLM:
        print(f"[BATCH] 并发批处理LLM请求 (并发数: {current_concurrency}, 每批{BATCH_SIZE}条, 共{len(batches)}批)", flush=True)
    elif FRAUD_ENABLE_MODEL:
        print(f"[BATCH] 所有样本将由小模型处理 (每批{BATCH_SIZE}条, 共{len(batches)}批)", flush=True)

    # 增量写入的累积结果
    all_completed_results = []

    def _write_completed_results():
        """立即写入所有已完成的结果"""
        if not result_path or not all_completed_results:
            return
        from pathlib import Path
        import json
        result_file = Path(result_path)
        result_file.parent.mkdir(parents=True, exist_ok=True)
        with result_file.open("w", encoding="utf-8") as f:
            json.dump({"attemptId": attempt_id, "results": all_completed_results}, f, ensure_ascii=False, indent=2)

    # print(f"[BATCH] 阶段1: 并发批处理LLM请求 (并发数: {current_concurrency}, 每批{BATCH_SIZE}条, 共{len(batches)}批)", flush=True)

    # 创建线程池
    t_batch_total_start = time.time()
    with ThreadPoolExecutor(max_workers=LLM_MAX_CONCURRENCY) as executor:
        # 使用列表分批动态提交任务
        all_batches = list(enumerate(batches))
        submitted_futures = {}
        completed_batches = 0
        total_batches = len(all_batches)

        # 持续提交任务直到所有批次完成
        while completed_batches < total_batches:
            # 提交新任务（基于当前并发数）
            while len(submitted_futures) < current_concurrency and current_batch_idx < total_batches:
                batch_idx, batch_data = all_batches[current_batch_idx]
                if FRAUD_ENABLE_LLM:
                    t_submit_start = time.time()
                    print(f"[LLM_BATCH_{batch_idx}] 开始处理 (批次 {batch_idx + 1}/{total_batches})", flush=True)
                submitted_futures[executor.submit(_call_llm_for_batch, batch_data, batch_idx)] = batch_idx
                if FRAUD_ENABLE_LLM:
                    print(f"[LLM_BATCH_{batch_idx}] 任务已提交 (提交耗时: {time.time() - t_submit_start:.3f}s)", flush=True)
                current_batch_idx += 1

            # 等待任务完成
            t_wait_start = time.time()
            if submitted_futures:
                future = next(as_completed(submitted_futures))
            batch_idx = submitted_futures[future]
            t_wait_end = time.time()

            if FRAUD_ENABLE_LLM and t_wait_end - t_wait_start > 0.5:
                print(f"[BATCH] 批次{batch_idx} 等待完成耗时: {t_wait_end - t_wait_start:.2f}s", flush=True)

            del submitted_futures[future]
            completed_batches += 1

            t_batch_start = time.time()

            try:
                batch_result = future.result()
                batch_success = False

                if batch_result:
                    # 检查该批次是否全部成功
                    batch_has_success = False
                    batch_has_fail = False
                    for idx, result in batch_result:
                        if idx < len(llm_results):
                            llm_results[idx] = result
                            if result:
                                llm_success_count += 1
                                batch_has_success = True
                            else:
                                llm_fail_count += 1
                                batch_has_fail = True

                    batch_success = batch_has_success and not batch_has_fail
                else:
                    llm_fail_count += BATCH_SIZE

                t_batch_end = time.time()
                if t_batch_end - t_batch_start > 1.0:
                    print(f"[BATCH] 批次{batch_idx} 总处理耗时: {t_batch_end - t_batch_start:.2f}s", flush=True)

                # 立即处理该批次结果并写入文件
                if FRAUD_ENABLE_LLM:
                    print(f"[LLM_BATCH_{batch_idx}] 批次完成 (成功: {len([r for r in batch_result if r[1] is not None])}/{len(batch_result)})", flush=True)
                # 收集需要小模型处理的样本
                model_fallback_samples = []
                model_fallback_indices = []

                batch_data_idx = batch_idx
                for j in range(len(batches[batch_data_idx])):
                    global_idx = batch_data_idx * BATCH_SIZE + j
                    if global_idx >= len(samples_data):
                        break

                    data = samples_data[global_idx]
                    sample_id = data["sample_id"]
                    question = data["question"]
                    llm_result = llm_results[global_idx] if global_idx < len(llm_results) else None

                    # 空问题
                    if not question.strip():
                        all_completed_results.append({"sampleId": sample_id, "answer": "3"})
                        continue

                    # 规则快速路径
                    if llm_result and llm_result.get("source") == "rule":
                        all_completed_results.append({"sampleId": sample_id, "answer": llm_result["answer"]})
                        continue

                    # LLM有结果：直接使用LLM
                    if llm_result:
                        final_result = llm_result["answer"]
                        confidence = llm_result.get("confidence", 0.0)
                        all_completed_results.append({"sampleId": sample_id, "answer": final_result})
                        continue

                    # LLM失败：收集样本供小模型并发处理
                    if FRAUD_ENABLE_MODEL:
                        model_fallback_samples.append({"sample_id": sample_id, "question": question})
                        model_fallback_indices.append(global_idx)
                    else:
                        # 规则兜底
                        if FRAUD_ENABLE_RULES:
                            rule_label = classify_by_rules(question)
                            if rule_label:
                                all_completed_results.append({"sampleId": sample_id, "answer": rule_label})
                                continue

                        # 默认值
                        all_completed_results.append({"sampleId": sample_id, "answer": "3"})

                # 并发调用小模型处理失败的样本
                if model_fallback_samples and FRAUD_ENABLE_MODEL:
                    model_results_map = {}
                    print(f"[MODEL] 批次{batch_idx} - 开始处理 {len(model_fallback_samples)} 个样本 (并发数: {MODEL_CONCURRENCY})", flush=True)

                    t_model_start = time.time()
                    with ThreadPoolExecutor(max_workers=MODEL_CONCURRENCY) as model_executor:
                        def _model_task(sample_data, global_idx):
                            t_task_start = time.time()
                            result = classify_by_model(sample_data["question"], global_idx)
                            t_task_end = time.time()
                            return sample_data["sample_id"], result, t_task_end - t_task_start

                        model_futures = [model_executor.submit(_model_task, s, idx) for s, idx in zip(model_fallback_samples, model_fallback_indices)]
                        model_success_count = 0
                        model_task_times = []

                        for future in as_completed(model_futures):
                            sample_id, result, task_time = future.result()
                            model_results_map[sample_id] = result
                            model_task_times.append(task_time)
                            if result:
                                model_success_count += 1

                    t_model_end = time.time()
                    avg_task_time = sum(model_task_times) / len(model_task_times) if model_task_times else 0
                    print(f"[MODEL] 批次{batch_idx} - 完成 (成功: {model_success_count}/{len(model_fallback_samples)}, 总耗时: {t_model_end - t_model_start:.2f}s, 平均单样本: {avg_task_time:.3f}s)", flush=True)

                    # 处理小模型结果
                    for sample_data in model_fallback_samples:
                        sample_id = sample_data["sample_id"]
                        if sample_id in model_results_map:
                            model_result = model_results_map[sample_id]
                            if model_result:
                                all_completed_results.append({"sampleId": sample_id, "answer": model_result["answer"]})
                                continue

                        # 小模型失败，规则兜底
                        question = sample_data["question"]
                        if FRAUD_ENABLE_RULES:
                            rule_label = classify_by_rules(question)
                            if rule_label:
                                all_completed_results.append({"sampleId": sample_id, "answer": rule_label})
                                continue

                        # 默认值
                        all_completed_results.append({"sampleId": sample_id, "answer": "3"})

                # 每批完成后立即写入文件
                _write_completed_results()

            except Exception as exc:
                # print(f"[BATCH] LLM error for batch {batch_idx}: {exc}", flush=True)
                llm_fail_count += BATCH_SIZE

                # 失败批次需要处理结果并写入（使用小模型兜底）
                # 收集需要小模型处理的样本
                model_fallback_samples = []
                model_fallback_indices = []

                batch_data_idx = batch_idx
                for j in range(len(batches[batch_data_idx])):
                    global_idx = batch_data_idx * BATCH_SIZE + j
                    if global_idx >= len(samples_data):
                        break

                    data = samples_data[global_idx]
                    sample_id = data["sample_id"]
                    question = data["question"]

                    # 空问题
                    if not question.strip():
                        all_completed_results.append({"sampleId": sample_id, "answer": "3"})
                        continue

                    # 收集样本供小模型并发处理
                    if FRAUD_ENABLE_MODEL:
                        model_fallback_samples.append({"sample_id": sample_id, "question": question})
                        model_fallback_indices.append(global_idx)

                # 并发调用小模型处理失败的样本
                if model_fallback_samples and FRAUD_ENABLE_MODEL:
                    model_results_map = {}
                    print(f"[MODEL] 批次{batch_idx} (异常处理) - 开始处理 {len(model_fallback_samples)} 个样本 (并发数: {MODEL_CONCURRENCY})", flush=True)

                    t_model_start = time.time()
                    with ThreadPoolExecutor(max_workers=MODEL_CONCURRENCY) as model_executor:
                        def _model_task(sample_data, global_idx):
                            t_task_start = time.time()
                            result = classify_by_model(sample_data["question"], global_idx)
                            t_task_end = time.time()
                            return sample_data["sample_id"], result, t_task_end - t_task_start

                        model_futures = [model_executor.submit(_model_task, s, idx) for s, idx in zip(model_fallback_samples, model_fallback_indices)]
                        model_success_count = 0
                        model_task_times = []

                        for future in as_completed(model_futures):
                            sample_id, result, task_time = future.result()
                            model_results_map[sample_id] = result
                            model_task_times.append(task_time)
                            if result:
                                model_success_count += 1

                    t_model_end = time.time()
                    avg_task_time = sum(model_task_times) / len(model_task_times) if model_task_times else 0
                    print(f"[MODEL] 批次{batch_idx} (异常处理) - 完成 (成功: {model_success_count}/{len(model_fallback_samples)}, 总耗时: {t_model_end - t_model_start:.2f}s, 平均单样本: {avg_task_time:.3f}s)", flush=True)

                    # 处理小模型结果
                    for sample_data in model_fallback_samples:
                        sample_id = sample_data["sample_id"]
                        if sample_id in model_results_map:
                            model_result = model_results_map[sample_id]
                            if model_result:
                                all_completed_results.append({"sampleId": sample_id, "answer": model_result["answer"]})
                                continue

                        # 小模型失败，规则兜底
                        question = sample_data["question"]
                        if FRAUD_ENABLE_RULES:
                            rule_label = classify_by_rules(question)
                            if rule_label:
                                all_completed_results.append({"sampleId": sample_id, "answer": rule_label})
                                continue

                        # 默认值
                        all_completed_results.append({"sampleId": sample_id, "answer": "3"})

                # 每批完成后立即写入文件
                _write_completed_results()

        # print(f"[BATCH] LLM完成: 成功 {llm_success_count}, 失败 {llm_fail_count}", flush=True)

    t_batch_total_end = time.time()
    print(f"[BATCH] 所有批次处理完成，总耗时: {t_batch_total_end - t_batch_total_start:.2f}s", flush=True)

    # 阶段2：收集比对数据用于统计
    results = [None] * len(samples_data)
    comparison_data = []

    for i, data in enumerate(samples_data):
        sample_id = data["sample_id"]
        question = data["question"]
        llm_result = llm_results[i]

        # 空问题
        if not question.strip():
            results[i] = "3"
            comparison_data.append({
                "sample_id": sample_id,
                "llm_result": None,
                "llm_confidence": None,
                "final_result": "3",
                "source": "default"
            })
            continue

        # 规则快速路径
        if llm_result and llm_result.get("source") == "rule":
            final_result = llm_result["answer"]
            results[i] = final_result
            comparison_data.append({
                "sample_id": sample_id,
                "llm_result": final_result,
                "llm_confidence": 1.0,
                "final_result": final_result,
                "source": "rule"
            })
            continue

        # LLM有结果：直接使用LLM
        if llm_result:
            final_result = llm_result["answer"]
            confidence = llm_result.get("confidence", 0.0)
            results[i] = final_result
            print(f'[LLM_BATCH_{llm_result.get("batch_idx", "?")}] sampleId="{sample_id}" answer="{final_result}" confidence={confidence}', flush=True)
            comparison_data.append({
                "sample_id": sample_id,
                "llm_result": final_result,
                "llm_confidence": confidence,
                "final_result": final_result,
                "source": "llm"
            })
            continue

        # LLM失败：规则兜底
        if FRAUD_ENABLE_RULES:
            rule_label = classify_by_rules(question)
            if rule_label:
                results[i] = rule_label
                comparison_data.append({
                    "sample_id": sample_id,
                    "llm_result": None,
                    "llm_confidence": None,
                    "final_result": rule_label,
                    "source": "rule"
                })
                continue

        # 默认值
        results[i] = "3"
        comparison_data.append({
            "sample_id": sample_id,
            "llm_result": None,
            "llm_confidence": None,
            "final_result": "3",
            "source": "default"
        })

    # 将比对数据存储到全局变量（可选，用于后续分析）
    global _COMPARISON_DATA
    _COMPARISON_DATA = comparison_data

    # 输出比对统计
    llm_count = sum(1 for d in comparison_data if d["source"] == "llm")
    rule_count = sum(1 for d in comparison_data if d["source"] == "rule")
    default_count = sum(1 for d in comparison_data if d["source"] == "default")

    # print(f"[BATCH] 结果统计: LLM={llm_count}, 规则={rule_count}, 默认={default_count}", flush=True)

    # 最终确认写入（确保所有结果都已写入）
    if result_path:
        _write_completed_results()

    return results


# 全局比对数据存储
_COMPARISON_DATA = []


def get_comparison_data() -> List[Dict[str, Any]]:
    """获取比对数据，用于结果分析"""
    global _COMPARISON_DATA
    return _COMPARISON_DATA
