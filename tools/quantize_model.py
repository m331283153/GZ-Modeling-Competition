"""模型量化脚本 - 将 1.1GB 模型压缩到 ~500MB"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from safetensors.torch import save_file
import shutil
from pathlib import Path

def quantize_model_fp16(model_path: str, output_path: str):
    """
    FP16 半精度量化 - 减小 50% 体积
    - 1.1GB → ~550MB
    - 几乎不影响精度
    """
    print(f"[量化] 加载模型: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    print(f"[量化] 加载 tokenizer: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print(f"[量化] 转换为 FP16...")
    model = model.half()

    print(f"[量化] 保存到: {output_path}")
    model.save_pretrained(output_path, safe_serialization=True)

    # 直接复制 tokenizer 文件，避免格式不匹配
    tokenizer.save_pretrained(output_path)
    model_dir = Path(model_path)
    output_dir = Path(output_path)
    for file in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.models"]:
        src = model_dir / file
        if src.exists():
            dst = output_dir / file
            if dst.exists():
                dst.unlink()
            shutil.copy(src, dst)
            print(f"[量化] 复制 tokenizer 文件: {file}")

    print("[量化] FP16 量化完成")


def quantize_model_int8_dynamic(model_path: str, output_path: str):
    """
    INT8 动态量化 - 减小 50% 体积
    - 1.1GB → ~550MB
    - 运行时量化，速度更快
    """
    print(f"[量化] 加载模型: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    print(f"[量化] 应用 INT8 动态量化...")
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8
    )

    print(f"[量化] 保存到: {output_path}")
    quantized_model.save_pretrained(output_path)

    print("[量化] INT8 动态量化完成")


def quantize_model_int8_static(model_path: str, output_path: str, calibrate_file: str):
    """
    INT8 静态量化 - 减小 75% 体积
    - 1.1GB → ~280MB
    - 需要校准数据
    """
    print(f"[量化] 加载模型: {model_path}")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print(f"[量化] 准备校准数据: {calibrate_file}")
    # 加载校准数据
    calibrate_data = []
    with open(calibrate_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = eval(line)
            calibrate_data.append(data['question'])
            if len(calibrate_data) >= 100:  # 使用100条数据校准
                break

    print(f"[量化] 校准数据量: {len(calibrate_data)}")

    # 准备量化配置
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    model_prepared = torch.quantization.prepare(model, inplace=False)

    print(f"[量化] 运行校准...")
    with torch.no_grad():
        for text in calibrate_data:
            inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=512)
            model_prepared(**inputs)

    print(f"[量化] 转换为 INT8...")
    quantized_model = torch.quantization.convert(model_prepared, inplace=False)

    print(f"[量化] 保存到: {output_path}")
    quantized_model.save_pretrained(output_path)

    print("[量化] INT8 静态量化完成")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="模型量化")
    parser.add_argument("--models", type=str, default="models/finetuned", help="输入模型路径")
    parser.add_argument("--output", type=str, default="models/finetuned/quantized", help="输出模型路径")
    parser.add_argument("--method", type=str, default="fp16", choices=["fp16", "int8_dynamic", "int8_static"], help="量化方法")
    parser.add_argument("--calibrate", type=str, default="input/dataset.jsonl", help="校准数据文件（INT8静态量化需要）")

    args = parser.parse_args()

    if args.method == "fp16":
        quantize_model_fp16(args.model, args.output)
    elif args.method == "int8_dynamic":
        quantize_model_int8_dynamic(args.model, args.output)
    elif args.method == "int8_static":
        quantize_model_int8_static(args.model, args.output, args.calibrate)