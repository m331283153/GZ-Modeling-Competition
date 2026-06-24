"""
将训练好的 XLMRMultiLabelClassifier 导出为 ONNX，再做 INT8 动态量化。

用法：
    python export_onnx_int8.py --output_dir ./outputs_xlmr_multilabel

输出（写入 output_dir）：
    model_fp32.onnx      原始 FP32 ONNX 模型
    model_int8.onnx      INT8 动态量化后的模型
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


# ─── 从 predict.py 复用的组件 ────────────────────────────────────────────────


def mean_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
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

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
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

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(hidden_states)                              # [B, T, num_heads]
        scores = scores.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)
        weights = torch.softmax(scores, dim=1)                         # softmax over seq_len
        pooled = torch.einsum("btn,bth->bnh", weights, hidden_states)  # [B, num_heads, H]
        return self.proj(pooled.reshape(pooled.size(0), -1))


class XLMRMultiLabelClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, pooling: str = "mean", dropout: float = 0.15,
                 attention_heads: int = 4):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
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


# ─── 导出逻辑 ─────────────────────────────────────────────────────────────────


def load_artifacts(output_dir: Path):
    with open(output_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(output_dir / "label_names.json", encoding="utf-8") as f:
        label_names = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(str(output_dir))
    model = XLMRMultiLabelClassifier(
        cfg["model_name"],
        len(label_names),
        cfg.get("pooling", "mean"),
        cfg.get("dropout", 0.15),
        attention_heads=cfg.get("attention_heads", 4),
    )
    model.load_state_dict(
        torch.load(output_dir / "best_model.pt", map_location="cpu")
    )
    model.eval()
    return model, tokenizer, cfg, label_names


def make_dummy_inputs(tokenizer, max_length: int):
    enc = tokenizer(
        "dummy input for export",
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    # XLM-RoBERTa 没有 token_type_ids，只传两个输入
    return input_ids, attention_mask


def export_fp32_onnx(model, dummy_inputs, onnx_path: Path, max_length: int):
    input_ids, attention_mask = dummy_inputs
    print(f"导出 FP32 ONNX -> {onnx_path}")
    # dynamo=False 强制使用旧版 TorchScript exporter，生成的图 shape 标注
    # 与 onnxruntime 量化器完全兼容；新版 dynamo exporter 会产生 shape 冲突
    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids":      {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits":         {0: "batch_size"},
        },
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )
    print("  FP32 导出完成")


def quantize_int8(fp32_path: Path, int8_path: Path):
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType, quant_pre_process
    except ImportError:
        raise ImportError("请先安装 onnxruntime: pip install onnxruntime")

    # 量化前必须做 shape inference 预处理，否则量化器报 ShapeInferenceError
    preprocessed_path = fp32_path.with_suffix(".preprocessed.onnx")
    print(f"  shape inference 预处理 -> {preprocessed_path.name}")
    quant_pre_process(str(fp32_path), str(preprocessed_path), skip_symbolic_shape=True)

    print(f"INT8 动态量化 -> {int8_path}")
    quantize_dynamic(
        model_input=str(preprocessed_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
    )
    preprocessed_path.unlink(missing_ok=True)
    print("  INT8 量化完成")


def verify_outputs(fp32_path: Path, int8_path: Path, dummy_inputs, label_names):
    try:
        import onnxruntime as ort
    except ImportError:
        print("跳过验证（未安装 onnxruntime）")
        return

    input_ids, attention_mask = dummy_inputs
    feeds = {
        "input_ids":      input_ids.numpy(),
        "attention_mask": attention_mask.numpy(),
    }

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    logits_fp32 = sess_fp32.run(["logits"], feeds)[0]
    logits_int8 = sess_int8.run(["logits"], feeds)[0]

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    probs_fp32 = sigmoid(logits_fp32)
    probs_int8 = sigmoid(logits_int8)

    logit_max_diff = float(np.abs(logits_fp32 - logits_int8).max())
    prob_max_diff  = float(np.abs(probs_fp32 - probs_int8).max())

    print(f"\n验证 (dummy input):")
    print(f"  {'标签':<10} {'FP32 prob':>10} {'INT8 prob':>10} {'diff':>8}")
    for j, name in enumerate(label_names):
        print(f"  {str(name):<10} {probs_fp32[0,j]:>10.4f} {probs_int8[0,j]:>10.4f} {abs(probs_fp32[0,j]-probs_int8[0,j]):>8.4f}")
    print(f"\n  logit 最大误差: {logit_max_diff:.4f}  (logit 空间，仅供参考)")
    print(f"  概率 最大误差:  {prob_max_diff:.4f}  (sigmoid 后，决策相关)")
    # 概率差 < 0.05 对多标签分类影响极小
    if prob_max_diff < 0.05:
        print("  [OK] 量化误差在可接受范围内")
    elif prob_max_diff < 0.10:
        print("  [OK] 量化误差较小，实际预测影响可忽略")
    else:
        print("  [WARN] 概率误差超过 0.10，建议检查是否有异常层")


def print_size_comparison(fp32_path: Path, int8_path: Path):
    fp32_mb = fp32_path.stat().st_size / 1024 / 1024
    int8_mb = int8_path.stat().st_size / 1024 / 1024
    print(f"\n模型大小对比:")
    print(f"  FP32: {fp32_mb:.1f} MB")
    print(f"  INT8: {int8_mb:.1f} MB  (压缩比 {fp32_mb/int8_mb:.1f}x)")


# ─── 入口 ─────────────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(description="导出 ONNX + INT8 动态量化")
    parser.add_argument(
        "--output_dir",
        default="./outputs_xlmr_multilabel",
        help="train.py 保存的模型目录",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = Path(args.output_dir)

    print(f"加载模型: {output_dir}")
    model, tokenizer, cfg, label_names = load_artifacts(output_dir)
    print(f"标签数: {len(label_names)}, pooling: {cfg.get('pooling','mean')}, max_length: {cfg['max_length']}")

    dummy_inputs = make_dummy_inputs(tokenizer, cfg["max_length"])

    fp32_path = output_dir / "model_fp32.onnx"
    int8_path = output_dir / "model_int8.onnx"

    export_fp32_onnx(model, dummy_inputs, fp32_path, cfg["max_length"])
    quantize_int8(fp32_path, int8_path)
    verify_outputs(fp32_path, int8_path, dummy_inputs, label_names)
    print_size_comparison(fp32_path, int8_path)

    print(f"\n完成。文件位于 {output_dir}/")
