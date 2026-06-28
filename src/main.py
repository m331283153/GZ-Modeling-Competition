import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List

from predictor import predict_batch


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a JSON object")
    return value


def iter_dataset_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"dataset line {line_no} must be a JSON object")
            if not value.get("sampleId"):
                raise ValueError(f"dataset line {line_no} missing sampleId")
            yield value


def resolve_attachment_paths(sample: Dict[str, Any], input_dir: Path) -> List[Path]:
    attachments = sample.get("attachments") or []
    if not isinstance(attachments, list):
        raise ValueError(f"sample {sample.get('sampleId')} attachments must be a list")

    paths: List[Path] = []
    for index, attachment in enumerate(attachments, start=1):
        if not isinstance(attachment, dict):
            raise ValueError(f"sample {sample.get('sampleId')} attachment {index} must be an object")

        relative_path = attachment.get("url") or attachment.get("path")
        if not relative_path:
            continue

        attachment_path = (input_dir / str(relative_path)).resolve()
        input_root = input_dir.resolve()
        if input_root not in attachment_path.parents and attachment_path != input_root:
            raise ValueError(f"attachment path escapes input dir: {relative_path}")

        if not attachment_path.exists():
            raise FileNotFoundError(f"attachment not found: {attachment_path}")

        paths.append(attachment_path)
    return paths


def resolve_result_path(task: Dict[str, Any]) -> Path:
    # 输出路径 = ARENA_OUTPUT_DIR + task.json.resultFileName
    output_dir = Path(os.environ.get("ARENA_OUTPUT_DIR", "/arena/output"))
    result_file_name = str(task.get("resultFileName") or "result.json").strip()
    if not result_file_name:
        result_file_name = "result.json"

    return output_dir / result_file_name


def main() -> int:
    # 读取环境变量，不存在时使用比赛环境默认路径
    input_dir = Path(os.environ.get("ARENA_INPUT_DIR", "/arena/input"))
    task_path = Path(os.environ.get("ARENA_TASK", "/arena/input/task.json"))
    dataset_path = Path(os.environ.get("ARENA_DATASET", "/arena/input/dataset.jsonl"))

    # 输出路径信息
    print("=" * 60)
    print("路径配置:")
    print(f"  任务文件: {task_path}")
    print(f"  数据集文件: {dataset_path}")
    print(f"  输入目录: {input_dir}")
    print("=" * 60)

    task = read_json(task_path)
    result_path = resolve_result_path(task)

    # 收集所有数据
    samples = []
    seen_sample_ids = set()

    for sample in iter_dataset_jsonl(dataset_path):
        sample_id = str(sample["sampleId"])
        if sample_id in seen_sample_ids:
            raise ValueError(f"duplicate sampleId in dataset: {sample_id}")
        seen_sample_ids.add(sample_id)

        attachment_paths = resolve_attachment_paths(sample, input_dir)
        samples.append({
            "sampleId": sample_id,
            "sample": sample,
            "attachment_paths": attachment_paths,
        })

    start_time = time.time()

    # 预加载小模型和关键词匹配器（不计入处理时间）
    model_load_time = 0.0
    try:
        if os.environ.get("FRAUD_ENABLE_MODEL", "1") == "1":
            load_start = time.time()
            from predictor import _get_multilingual_classifier, _log_step
            classifier = _get_multilingual_classifier()
            if classifier and not classifier._loaded:
                classifier.load()
            model_load_time = time.time() - load_start
            if model_load_time > 0:
                _log_step("MAIN_MODEL_LOAD", model_load_time, model="xlm-roberta-onnx")
                print(f"[MAIN] 小模型加载耗时: {model_load_time:.2f}秒", flush=True)
    except Exception as e:
        print(f"[MAIN] Warning: 小模型加载失败: {e}", flush=True)

    # 预加载关键词匹配器（不计入处理时间）
    keyword_load_time = 0.0
    try:
        if os.environ.get("FRAUD_ENABLE_KEYWORD_MATCH", "1") == "1":
            load_start = time.time()
            from predictor import _get_keyword_matcher, _log_step
            matcher = _get_keyword_matcher()
            if matcher:
                matcher.load_keywords()
            keyword_load_time = time.time() - load_start
            if keyword_load_time > 0:
                _log_step("MAIN_KEYWORD_LOAD", keyword_load_time, dir=os.environ.get("KEYWORDS_DIR", "src/keyword"))
                print(f"[MAIN] 关键词匹配器加载耗时: {keyword_load_time:.2f}秒", flush=True)
    except Exception as e:
        print(f"[MAIN] Warning: 关键词匹配器加载失败: {e}", flush=True)

    # 调用 predict_batch 处理所有数据（内部每批完成后增量写入）
    # ★ 需求3：try/finally 保证 stop() 一定执行 → 写入线程一定 join() → 所有结果一定落盘
    print(f"[MAIN] 开始处理 {len(samples)} 条数据...", flush=True)
    from predictor import _log_step, ResultWriter
    answers = None
    try:
        answers = predict_batch(samples, str(result_path), task.get("attemptId"))
    finally:
        # 异常路径也保证写入完成（join 内部无限等待）
        ResultWriter.get_instance().stop()

    end_time = time.time()
    process_time = end_time - start_time
    total_time = process_time + model_load_time + keyword_load_time

    _log_step("MAIN_TOTAL", total_time,
              samples=len(answers) if answers else 0,
              model_load=round(model_load_time, 3),
              keyword_load=round(keyword_load_time, 3),
              process=round(process_time, 3))
    print(f"wrote result: {result_path}")
    print(f"处理完成！")
    print(f"  处理数据: {len(answers)} 条")
    print(f"  小模型加载耗时: {model_load_time:.2f} 秒")
    print(f"  关键词加载耗时: {keyword_load_time:.2f} 秒")
    print(f"  数据处理耗时: {process_time:.2f} 秒")
    print(f"  总耗时: {total_time:.2f} 秒")

    # 输出 LLM 统计信息（如果有）
    try:
        from predictor import _LLM_STATS
        if _LLM_STATS and _LLM_STATS.get("batch_count", 0) > 0:
            batch_count = _LLM_STATS["batch_count"]
            avg_concurrency = _LLM_STATS["concurrency_sum"] / batch_count
            avg_batch_size = sum(_LLM_STATS["batch_sizes"]) / batch_count
            success_count = _LLM_STATS.get("success_count", 0)
            fail_count = _LLM_STATS.get("fail_count", 0)
            print(f"  [LLM统计] 批次数: {batch_count} | 平均并发: {avg_concurrency:.1f} | 平均批大小: {avg_batch_size:.1f} | 成功: {success_count} | 失败: {fail_count}")
    except (ImportError, ZeroDivisionError):
        pass

    # 输出关键词匹配统计信息（如果有）
    try:
        from predictor import _KEYWORD_STATS
        if _KEYWORD_STATS and _KEYWORD_STATS.get("total_samples", 0) > 0:
            total = _KEYWORD_STATS["total_samples"]
            model_results = _KEYWORD_STATS.get("model_results", 0)
            keyword_matched = _KEYWORD_STATS.get("keyword_matched", 0)
            direct_output = _KEYWORD_STATS.get("direct_output", 0)
            llm_review = _KEYWORD_STATS.get("llm_review", 0)
            print(f"  [关键词统计] 总样本: {total} | 小模型成功: {model_results} | 关键词匹配: {keyword_matched} | 直接输出: {direct_output} | LLM复核: {llm_review}")
    except (ImportError, ZeroDivisionError):
        pass

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)