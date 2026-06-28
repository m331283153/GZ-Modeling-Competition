import os
import re
import json
import argparse
from pathlib import Path
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# 部署形态为 ONNX INT8 + CPU：tokenizer 必需，AutoModel 仅 PyTorch 路径用。
from transformers import AutoTokenizer

try:
    import torch
    import torch.nn as nn
    from transformers import AutoModel
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

# ─── 工具函数 ─────────────────────────────────────────────────────────────────


def clean_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = text.replace("​", " ").replace("﻿", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


# ─── PyTorch 模型定义（非 ONNX 路径使用）────────────────────────────────────

if _TORCH_AVAILABLE:
    def mean_pooling(hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        summed = torch.sum(hidden_states * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    class AttentionPooling(nn.Module):
        def __init__(self, hidden_size: int):
            super().__init__()
            self.attention = nn.Sequential(
                nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1)
            )

        def forward(self, hidden_states, attention_mask):
            scores = self.attention(hidden_states).squeeze(-1)
            scores = scores.masked_fill(attention_mask == 0, -1e4)
            weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
            return torch.sum(hidden_states * weights, dim=1)

    class MultiHeadAttentionPooling(nn.Module):
        def __init__(self, hidden_size: int, num_heads: int = 4):
            super().__init__()
            self.num_heads = num_heads
            self.score = nn.Linear(hidden_size, num_heads)
            self.proj = nn.Linear(hidden_size * num_heads, hidden_size)

        def forward(self, hidden_states, attention_mask):
            scores = self.score(hidden_states)
            scores = scores.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)
            weights = torch.softmax(scores, dim=1)
            pooled = torch.einsum("btn,bth->bnh", weights, hidden_states)
            return self.proj(pooled.reshape(pooled.size(0), -1))

    class XLMRMultiLabelClassifier(nn.Module):
        def __init__(self, model_name: str, num_labels: int, pooling: str = "mean", dropout: float = 0.15,
                     attention_heads: int = 4):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
            hidden_size = self.encoder.config.hidden_size
            self.pooling = pooling
            if pooling == "attention":
                self.att_pool = AttentionPooling(hidden_size)
            elif pooling == "multihead_attention":
                self.att_pool = MultiHeadAttentionPooling(hidden_size, num_heads=attention_heads)
            elif pooling == "mean_attention":
                self.att_pool = AttentionPooling(hidden_size)
            elif pooling not in ["mean", "cls"]:
                raise ValueError("pooling 只能是 mean / attention / multihead_attention / mean_attention / cls")
            self.dropout = nn.Dropout(dropout)
            classifier_input_size = hidden_size * 2 if pooling == "mean_attention" else hidden_size
            self.classifier = nn.Linear(classifier_input_size, num_labels)

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            enc_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                enc_kwargs["token_type_ids"] = token_type_ids
            hidden = self.encoder(**enc_kwargs).last_hidden_state
            if self.pooling == "mean":
                pooled = mean_pooling(hidden, attention_mask)
            elif self.pooling in ("attention", "multihead_attention"):
                pooled = self.att_pool(hidden, attention_mask)
            elif self.pooling == "mean_attention":
                pooled = torch.cat(
                    [mean_pooling(hidden, attention_mask), self.att_pool(hidden, attention_mask)],
                    dim=-1,
                )
            else:
                pooled = hidden[:, 0]
            return self.classifier(self.dropout(pooled))


# ─── 加载 artifacts ───────────────────────────────────────────────────────────


def load_artifacts_pytorch(output_dir: Path, device):
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch 未安装，请安装 torch 或改用 --onnx 模式")
    with open(output_dir / "label_names.json", encoding="utf-8") as f:
        label_names = json.load(f)
    with open(output_dir / "config.json", encoding="utf-8") as f:
        saved_config = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(str(output_dir))
    # 单标签用 argmax 解码，不再依赖阈值；保留兼容旧产物（存在则读，不存在为 None）
    thr_path = output_dir / "best_thresholds.npy"
    thresholds = np.load(thr_path) if thr_path.exists() else None

    model = XLMRMultiLabelClassifier(
        saved_config["model_name"],
        len(label_names),
        saved_config.get("pooling", "mean"),
        saved_config.get("dropout", 0.15),
        attention_heads=saved_config.get("attention_heads", 4),
    ).to(device)
    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device))
    model.eval()
    print(f"使用 PyTorch 模型: {output_dir / 'best_model.pt'}  device={device}")
    return model, tokenizer, label_names, thresholds, saved_config


def load_artifacts_onnx(output_dir: Path, use_gpu: bool = False, num_workers: int = 1):
    with open(output_dir / "label_names.json", encoding="utf-8") as f:
        label_names = json.load(f)
    with open(output_dir / "config.json", encoding="utf-8") as f:
        saved_config = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(str(output_dir))
    # 单标签用 argmax 解码，不再依赖阈值；保留兼容旧产物（存在则读，不存在为 None）
    thr_path = output_dir / "best_thresholds.npy"
    thresholds = np.load(thr_path) if thr_path.exists() else None

    int8_path = output_dir / "model_int8.onnx"
    fp32_path = output_dir / "model_fp32.onnx"
    if int8_path.exists():
        onnx_path = int8_path
    elif fp32_path.exists():
        onnx_path = fp32_path
    else:
        raise FileNotFoundError(
            f"未找到 ONNX 模型，请先运行 export_onnx_int8.py。"
            f"期望路径: {int8_path} 或 {fp32_path}"
        )

    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("请先安装 onnxruntime: pip install onnxruntime")

    if use_gpu:
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            print("警告: 未检测到 CUDA，ONNX 回退到 CPU 推理")
            providers = ["CPUExecutionProvider"]
        # GPU 模式：单 session，让 ONNX Runtime 自行管理线程
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
        input_names = {inp.name for inp in sess.get_inputs()}
        print(f"使用 ONNX 模型: {onnx_path}  provider={sess.get_providers()[0]}")
        return [sess], input_names, tokenizer, label_names, thresholds, saved_config, 1
    else:
        providers = ["CPUExecutionProvider"]
        cpu_count = os.cpu_count() or 1
        # 每个 session 分配 cpu_count // num_workers 个 intra 线程，避免过度订阅
        threads_per_worker = max(1, cpu_count // num_workers)
        sessions = []
        for _ in range(num_workers):
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = threads_per_worker
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            s = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
            sessions.append(s)
        input_names = {inp.name for inp in sessions[0].get_inputs()}
        print(
            f"使用 ONNX 模型: {onnx_path}  provider=CPUExecutionProvider  "
            f"workers={num_workers}  threads_per_worker={threads_per_worker}"
        )
        return sessions, input_names, tokenizer, label_names, thresholds, saved_config, num_workers


# ─── 推理 ─────────────────────────────────────────────────────────────────────


def run_inference_pytorch(
    clean_texts: List[str],
    model,
    tokenizer,
    max_length: int,
    batch_size: int,
    device,
) -> np.ndarray:
    if not _TORCH_AVAILABLE:
        raise ImportError("PyTorch 未安装，请安装 torch 或改用 --onnx 模式")
    all_logits = []
    model.eval()
    with torch.no_grad():
        for start in tqdm(range(0, len(clean_texts), batch_size), desc="推理", leave=False):
            batch = clean_texts[start: start + batch_size]
            enc = tokenizer(
                batch,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc)
            all_logits.append(logits.detach().cpu().numpy())
    return np.vstack(all_logits)


def run_inference_onnx(
    clean_texts: List[str],
    sessions: list,
    input_names: set,
    tokenizer,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    num_workers = len(sessions)
    batches = [
        (idx, clean_texts[start: start + batch_size])
        for idx, start in enumerate(range(0, len(clean_texts), batch_size))
    ]
    results = [None] * len(batches)

    def infer_batch(batch_idx: int, batch: List[str], sess) -> np.ndarray:
        enc = tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="np",
        )
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in input_names}
        return sess.run(["logits"], feeds)[0]

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_idx = {
            executor.submit(infer_batch, batch_idx, batch, sessions[batch_idx % num_workers]): batch_idx
            for batch_idx, batch in batches
        }
        pbar = tqdm(total=len(batches), desc="推理", leave=False)
        for future in as_completed(future_to_idx):
            batch_idx = future_to_idx[future]
            results[batch_idx] = future.result()
            pbar.update(1)
        pbar.close()

    return np.vstack(results)


def build_result_df(
    clean_texts: List[str],
    logits: np.ndarray,
    label_names: List[str],
    temperature: float = 1.0,
    reject_threshold: float = 0.0,
) -> pd.DataFrame:
    """单标签：温度校准 softmax + argmax。

    输出预测类别、校准置信度、margin(top1-top2)、是否需复核、全类别概率。
    温度只缩放分数，不改 argmax。
    """
    probs = softmax_np(logits / temperature)
    preds = probs.argmax(axis=1)
    sorted_probs = np.sort(probs, axis=1)
    top1 = sorted_probs[:, -1]
    top2 = sorted_probs[:, -2] if probs.shape[1] > 1 else np.zeros(len(probs))
    rows = []
    for i, text in enumerate(clean_texts):
        c = int(preds[i])
        rows.append({
            "text": text,
            "pred_label": str(label_names[c]),
            "confidence": round(float(top1[i]), 4),
            "margin": round(float(top1[i] - top2[i]), 4),
            "needs_review": bool(top1[i] < reject_threshold),
            "all_scores": json.dumps(
                {str(label_names[j]): round(float(probs[i, j]), 4) for j in range(len(label_names))},
                ensure_ascii=False,
            ),
        })
    return pd.DataFrame(rows)


# ─── 得分分布分析 ─────────────────────────────────────────────────────────────


def analyze_score_distribution(
    result_df: pd.DataFrame,
    true_labels: List[str],
    label_names: List[str],
) -> None:
    """打印各分类正确/错误预测的置信度分布（Markdown 表格）及全局阈值扫描表。"""
    pred_labels = result_df["pred_label"].astype(str).tolist()
    confidences = result_df["confidence"].values
    true_labels_str = [str(t) for t in true_labels]
    is_correct = np.array([t == p for t, p in zip(true_labels_str, pred_labels)])

    n = len(true_labels_str)
    print(f"\n## 得分分布分析  N={n}  整体准确率={is_correct.mean():.4f}\n")

    # 全局阈值扫描
    print("### 全局拒识阈值扫描\n")
    print("| 阈值 | 覆盖率 | 拒识率 | 接受准确率 | 接受数 | 漏网错误数 |")
    print("|-----:|-------:|-------:|-----------:|-------:|-----------:|")
    for thr in np.arange(0.50, 0.985, 0.02):
        mask_accept = confidences >= thr
        n_accept = int(mask_accept.sum())
        if n_accept == 0:
            break
        accept_acc = is_correct[mask_accept].mean()
        n_escaped = int((~is_correct & mask_accept).sum())
        print(
            f"| {thr:.2f} | {n_accept/n:.4f} | {1-n_accept/n:.4f}"
            f" | {accept_acc:.4f} | {n_accept} | {n_escaped} |"
        )

    # 各分类分布
    print("\n### 各分类置信度分布\n")
    print("| 类别 | 名称 | 样本数 | 准确率 | 正确-min | 正确-p50 | 正确-p75 | 错误-min | 错误-p50 | 错误-p75 |")
    print("|-----:|------|-------:|-------:|---------:|---------:|---------:|---------:|---------:|---------:|")

    for label in label_names:
        label_str = str(label)
        label_display = LABEL_MAPPING.get(label_str, label_str)
        indices = np.array([i for i, t in enumerate(true_labels_str) if t == label_str])
        if len(indices) == 0:
            continue
        correct_mask = is_correct[indices]
        correct_conf = confidences[indices[correct_mask]]
        incorrect_conf = confidences[indices[~correct_mask]]
        n_this = len(indices)
        acc = correct_mask.mean()

        def _fmt(arr, fn):
            return f"{fn(arr):.3f}" if len(arr) > 0 else "-"

        print(
            f"| {label_str} | {label_display} | {n_this} | {acc:.4f}"
            f" | {_fmt(correct_conf, np.min)}"
            f" | {_fmt(correct_conf, np.median)}"
            f" | {_fmt(correct_conf, lambda x: np.percentile(x, 75))}"
            f" | {_fmt(incorrect_conf, np.min)}"
            f" | {_fmt(incorrect_conf, np.median)}"
            f" | {_fmt(incorrect_conf, lambda x: np.percentile(x, 75))}"
            f" |"
        )

    # 各分类捕捉阈值建议
    print("\n### 各分类错误捕捉阈值建议\n")
    print("| 类别 | 名称 | 错误数 | 捕捉80%错误阈值 | 误审正确数 | 捕捉90%错误阈值 | 误审正确数 | 捕捉95%错误阈值 | 误审正确数 |")
    print("|-----:|------|-------:|----------------:|-----------:|----------------:|-----------:|----------------:|-----------:|")

    for label in label_names:
        label_str = str(label)
        label_display = LABEL_MAPPING.get(label_str, label_str)
        indices = np.array([i for i, t in enumerate(true_labels_str) if t == label_str])
        if len(indices) == 0:
            continue
        correct_mask = is_correct[indices]
        correct_conf = confidences[indices[correct_mask]]
        incorrect_conf = confidences[indices[~correct_mask]]
        n_incorrect = len(incorrect_conf)
        if n_incorrect == 0:
            print(f"| {label_str} | {label_display} | 0 | - | - | - | - | - | - |")
            continue
        cols = []
        for pct in [80, 90, 95]:
            thr_val = float(np.percentile(incorrect_conf, pct))
            n_fp = int((correct_conf < thr_val).sum()) if len(correct_conf) > 0 else 0
            cols.append(f"{thr_val:.3f} | {n_fp}")
        print(f"| {label_str} | {label_display} | {n_incorrect} | {cols[0]} | {cols[1]} | {cols[2]} |")


# ─── 标签映射 ─────────────────────────────────────────────────────────────────

LABEL_MAPPING = {
    "1": "涉警",
    "2": "邪教迷信",
    "3": "社会稳定",
    "4": "民族",
    "5": "危安",
    "6": "警务秘密",
    "7": "恐怖极端",
}


def map_labels(pred_labels: str) -> str:
    if not pred_labels:
        return ""
    return ",".join(
        LABEL_MAPPING.get(lab.strip(), lab.strip())
        for lab in pred_labels.split(",")
        if lab.strip()
    )


# ─── 入口 ─────────────────────────────────────────────────────────────────────

def load_samples(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    raw = path.read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        records = json.loads(raw)
    else:
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    df = pd.DataFrame(records)
    if "question" not in df.columns:
        raise ValueError(f"输入文件缺少 'question' 字段，当前字段：{list(df.columns)}")
    if "sampleId" not in df.columns:
        raise ValueError(f"输入文件缺少 'sampleId' 字段，当前字段：{list(df.columns)}")
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="多标签分类推理脚本")
    parser.add_argument(
        "--output_dir",
        default="./outputs_xlmr_multilabel",
        help="train.py 保存的模型目录",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="待预测的输入文件（JSON Lines 或 JSON 数组，每条含 sampleId 和 question 字段）",
    )
    parser.add_argument(
        "--output",
        default="./predictions.jsonl",
        help="预测结果保存路径（JSON Lines 格式）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="推理 batch size",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="使用 GPU 推理（PyTorch 模式自动检测 CUDA；ONNX 模式需安装 onnxruntime-gpu）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="ONNX CPU 模式下的并发推理线程数（默认: CPU 核心数的一半，至少 1）",
    )
    parser.add_argument(
        "--onnx",
        action="store_true",
        default=False,
        help="使用 ONNX 模型推理（优先 model_int8.onnx，其次 model_fp32.onnx）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = Path(args.output_dir)

    print(f"加载模型: {output_dir}")

    if args.onnx:
        num_workers = args.workers if args.workers else max(1, (os.cpu_count() or 2) // 2)
        sessions, input_names, tokenizer, label_names, thresholds, saved_config, num_workers = \
            load_artifacts_onnx(output_dir, use_gpu=args.gpu, num_workers=num_workers)
    else:
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch 未安装，请安装 torch 或使用 --onnx 模式")
        device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
        if args.gpu and not torch.cuda.is_available():
            print("警告: 未检测到 CUDA，PyTorch 回退到 CPU 推理")
        model, tokenizer, label_names, thresholds, saved_config = load_artifacts_pytorch(output_dir, device)

    print(f"标签数: {len(label_names)}  标签: {label_names}")

    if args.input:
        df = load_samples(args.input)
        print(f"读取 {len(df)} 条样本，来自: {args.input}")
    else:
        df = pd.DataFrame([
            {"sampleId": "001", "question": "各位家长明天去学校门口集合，要求教委安排校长答辩"},
            {"sampleId": "002", "question": "This post insults a group and encourages violence."},
            {"sampleId": "003", "question": "今天天气真好，适合出去走走。"},
        ])
        print("未指定 --input，使用内置示例文本进行演示。")

    clean_texts = [clean_text(t) for t in df["question"].tolist()]

    if args.onnx:
        logits = run_inference_onnx(
            clean_texts, sessions, input_names, tokenizer, saved_config["max_length"], args.batch_size
        )
    else:
        logits = run_inference_pytorch(
            clean_texts, model, tokenizer, saved_config["max_length"], args.batch_size, device
        )

    # 置信度校准：从 config 读温度 T 与拒识阈值（缺省 T=1 / 不拒识）
    temperature = float(saved_config.get("temperature", 1.0) or 1.0)
    reject_threshold = float(saved_config.get("reject_threshold", 0.0) or 0.0)
    print(f"温度 T={temperature:.4f}  拒识阈值={reject_threshold}")

    result_df = build_result_df(
        clean_texts, logits, label_names,
        temperature=temperature, reject_threshold=reject_threshold,
    )

    out_records = []
    for i, row in result_df.iterrows():
        # 单标签：label 取 argmax 类，confidence 为温度校准后置信度，
        # needs_review=True 表示置信度低于拒识阈值，建议人工复核
        all_scores: dict = json.loads(row["all_scores"])
        out_records.append({
            "sampleId": df["sampleId"].iloc[i],
            "label": row["pred_label"],
            "confidence": row["confidence"],
            "margin": row["margin"],
            "needs_review": row["needs_review"],
            "scores": all_scores,
        })

    out_path = Path(args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.input:
        print(f"\n预测结果已保存至: {out_path}  (共 {len(out_records)} 条)")
    else:
        print(f"\n预测结果已保存至: {out_path}")
        for rec in out_records:
            print(json.dumps(rec, ensure_ascii=False))

    label_col = next((c for c in ("answer", "label", "labels", "true_label") if c in df.columns), None)
    if label_col:
        analyze_score_distribution(
            result_df,
            df[label_col].astype(str).tolist(),
            label_names,
        )
