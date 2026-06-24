#!/usr/bin/env python3
"""修改标注文件的sampleId并整合到测评文件"""

import json
from pathlib import Path

# 文件路径
annotated_file = Path("tools/output/dataset_annotated.jsonl")
dataset_file = Path("input/dataset.jsonl")
output_file = Path("input/dataset.jsonl")

# 读取测评文件的最后一个sampleId
with dataset_file.open("r", encoding="utf-8") as f:
    lines = f.readlines()
    last_line = json.loads(lines[-1]) if lines else None
    last_sample_id = int(last_line["sampleId"]) if last_line else 0

print(f"测评文件最后一个sampleId: {last_sample_id}")

# 读取并修改标注文件的sampleId
modified_lines = []
with annotated_file.open("r", encoding="utf-8") as f:
    for idx, line in enumerate(f):
        data = json.loads(line.strip())
        new_sample_id = last_sample_id + idx + 1
        data["sampleId"] = str(new_sample_id)
        modified_lines.append(json.dumps(data, ensure_ascii=False))

print(f"标注文件共 {len(modified_lines)} 条，新ID范围: {last_sample_id + 1} - {last_sample_id + len(modified_lines)}")

# 整合到测评文件
with output_file.open("a", encoding="utf-8") as f:
    for line in modified_lines:
        f.write(line + "\n")

print(f"整合完成！输出文件: {output_file}")
print(f"总数据量: {len(lines) + len(modified_lines)} 条")